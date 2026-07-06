#!/usr/bin/env python3
"""Build the epistasis-head label cache (self-contained; no dependency on the deleted
root analysis scripts).

train_val : ALL epistasis labels pooled into one set (9 antibodies; held-out split done later via CV) =
            (a) 6 antibodies w/ DESIGN CSVs (de-novo designs; VH-diff vs WT -> mutations),
                plus MULTI DMS (cache/dms_multi_labels.json) where available (Trastuzumab, Avelumab),
            (b) 2 MULTI-ONLY antibodies (no design CSVs): Pertuzumab, anti-GIPR, AND
            (c) Adalimumab landscape (multi-mutation, KD-based ΔΔG). Original TSV was deleted, so it is
                read from the surviving predictions CSV (figures/best/adali_landscape/data/...csv).
eval      : left empty — everything is pooled into train_val for later CV splitting.

Mutations are mapped to graph nodes via the verified VH/VL local-alignment machinery in
data_prep.dms_mapping (best_chain_map). Experimental ΔΔG = -RT*ln(RelAff). Sentinels:
-2 non-expression (drop), -1 non-binding (censored cap = max finite binder ΔΔG / antibody).

Output: cache/epistasis_labels.json. CPU-only.

  srun -p cpu -c 4 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_epistasis_labels.py
"""
from __future__ import annotations
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from data_prep.dms_mapping import _aligner, best_chain_map, chain_seqs_from_json, read_wt_vh_vl

OUT = C.CACHE_DIR / "epistasis_labels.json"
NON_ADALI = ["ABC101_Trastuzumab", "ABC110_Avelumab", "ABC111_Ipilimumab",
             "ABC117_Pembrolizumab", "ABC130_Bamlanivimab", "ABC149_anti-HIV-gp41"]
# Antibodies with MULTI DMS variants but NO de-novo design CSVs (multi-only).
MULTI_ONLY = ["ABC102_Pertuzumab", "ABC173_anti-GIPR"]
ADALI_AB, ADALI_CID = "ABC108_Adalimumab", "3wd5_HL_A"
FULLMOON = "/home/fullmoon/projects/Ab_MPNN/EF_MPNN/Ab_data/exp_data/csv_data"
# de-novo design CSVs (6 non-Adali); each is a heavy-chain CDR design.
DESIGN_FILES = [
    "ABC101_Trastuzumab/ABC101_H2_Design.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H2_Design_ProteinMPNN_p1-p4.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H2_Design_ProteinMPNN_p5-7_single.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H2_Design_very_first_OptimAb_p1-p4.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H2_Design_very_first_OptimAb_p5-p6.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H3_Design_Optimab.csv",
    "ABC101 Trastuzumab (Anti-HER2)/ABC101_H3_Design_ProteinMPNN.csv",
    "ABC110 Avelumab (Anti-PDL1)/ABC110_H2_Design_ProteinMPNN.csv",
    "ABC110 Avelumab (Anti-PDL1)/ABC110_H3_Design_OptimAb.csv",
    "ABC110 Avelumab (Anti-PDL1)/ABC110_H3_Design_ProteinMPNN.csv",
    "ABC111 Ipilimumab (Anti-CTLA4)/ABC111_H2_Design_ProteinMPNN.csv",
    "ABC111 Ipilimumab (Anti-CTLA4)/ABC111_H3_Design_OptimAb.csv",
    "ABC111 Ipilimumab (Anti-CTLA4)/ABC111_H3_Design_ProteinMPNN.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H1_H2_H3_Design_ProteinMPNN.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H2_Design_ProteinMPNN.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H2_Design_very_first_OptimAb.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H3_Design_OptimAb.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H3_Design_ProteinMPNN.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H3_Design_very_first_OptimAb.csv",
    "ABC117 Pembrolizumab (Anti-PD1)/ABC117_H1_H2_H3_Design_AbFlow_OptimAb_w_origin_struct.csv",
    "ABC130 Bamlanivimab (Anti-SARS-CoV2 Spike RBD)/ABC130_H1_Design_ProteinMPNN.csv",
    "ABC130 Bamlanivimab (Anti-SARS-CoV2 Spike RBD)/ABC130_H3_Design_OptimAb.csv",
    "ABC130 Bamlanivimab (Anti-SARS-CoV2 Spike RBD)/ABC130_H3_Design_ProteinMPNN.csv",
    "ABC149 (Anti-HIV-1 gp41)/ABC149_H3_Design_OptimAb.csv",
    "ABC149 (Anti-HIV-1 gp41)/ABC149_H3_Design_ProteinMPNN.csv",
]
ADALI_TSV_CANDIDATES = [
    C.HERE / "260203_Final_Adali_landscape_Analysis_Complete_v8__Main_Result_Merged_.tsv",
]
# Surviving Adali landscape predictions CSV (the original TSV above was deleted). It carries the
# experimental ΔΔG (ddg_exp) + binding flag we need; pred_* columns are model outputs (ignored).
ADALI_LANDSCAPE_CSV = C.HERE / "figures/best/adali_landscape/data/260203_Adali_landscape_ddg_predictions.csv"
_CODE2AB = {ab.split("_")[0]: ab for ab in NON_ADALI}


def _f(s):
    try:
        return float(str(s).strip())
    except Exception:
        return None


@lru_cache(maxsize=None)
def _graph(cid):
    return torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)


@lru_cache(maxsize=None)
def _mapper(ab, cid):
    """(node_of, node_aa, vh, hchain, qi2ls) for VH-diff -> node mapping."""
    g = _graph(cid)
    node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i for i in range(int(g["num_nodes"]))}
    vh, _vl = read_wt_vh_vl(ab)
    hchain, _ls, qi2ls = best_chain_map(_aligner(), vh, chain_seqs_from_json(cid))
    return node_of, list(g["node_aa"]), vh, hchain, qi2ls


def _map_toks(toks, ab, cid):
    """toks=[(wt,pos1based,mt)] (VH sequential) -> muts with node/aa/wt; None if any unmapped."""
    node_of, node_aa, vh, hchain, qi2ls = _mapper(ab, cid)
    muts = []
    for wt, pos, mt in toks:
        ls = qi2ls.get(pos - 1)
        node = node_of.get((hchain, ls)) if ls is not None else None
        if (node is None or not (0 <= pos - 1 < len(vh)) or vh[pos - 1] != wt
                or node_aa[node] != wt or C.aa_to_idx(mt) >= C.N_TARGETS):
            return None
        muts.append({"node_idx": int(node), "aa_idx": C.aa_to_idx(mt),
                     "wt_idx": C.aa_to_idx(wt), "mt_aa": mt})
    if len({m["node_idx"] for m in muts}) != len(muts):
        return None
    return muts


def parse_design(ab, cid):
    """Read this antibody's design CSVs, diff VH vs WT, dedup by signature -> variant records."""
    _node_of, _naa, vh, _hc, _q = _mapper(ab, cid)
    files = [f"{FULLMOON}/{p}" for p in DESIGN_FILES if _CODE2AB.get(p.split("/")[-1].split("_")[0]) == ab]
    groups = {}
    for f in files:
        if not Path(f).exists():
            continue
        rd = csv.DictReader(open(f)); hdr = None
        for row in rd:
            if hdr is None:
                hdr = {k.lower().strip(): k for k in row}
            rvh = (row.get(hdr.get("vh", "VH")) or "").strip()
            relc = hdr.get("relative affinity") or hdr.get("relative_affinity")
            rel = _f(row.get(relc)) if relc else None
            if rel is None or rel == -2 or not rvh or len(rvh) != len(vh):
                continue
            toks = tuple((a, i + 1, b) for i, (a, b) in enumerate(zip(vh, rvh)) if a != b)
            if not toks:
                continue
            g = groups.setdefault(toks, {"binder_rel": [], "nonbind": False})
            if rel == -1:
                g["nonbind"] = True
            elif rel > 0:
                g["binder_rel"].append(rel)
    binders, nonb = [], []
    for toks, g in groups.items():
        muts = _map_toks(list(toks), ab, cid)
        if muts is None:
            continue
        if g["binder_rel"]:
            rel = statistics.geometric_mean(g["binder_rel"])
            binders.append({"muts": muts, "n_mut": len(muts), "binding": 1,
                            "ddg_exp": -C.RT * math.log(rel)})
        elif g["nonbind"]:
            nonb.append({"muts": muts, "n_mut": len(muts), "binding": 0})
    cap = max((b["ddg_exp"] for b in binders), default=0.0)
    for nb in nonb:
        nb["ddg_exp"] = cap
    return binders + nonb


def parse_multi(cid):
    """dms_multi_labels.json variants for this cid (already mapped; all binders)."""
    p = C.CACHE_DIR / "dms_multi_labels.json"
    if not p.exists():
        return []
    naa = list(_graph(cid)["node_aa"])
    out = []
    for v in json.loads(p.read_text())["labels"]:
        if v["cid"] != cid or v.get("ddg") is None:
            continue
        muts = [{"node_idx": int(m["node_idx"]), "aa_idx": int(m["aa_idx"]),
                 "wt_idx": C.aa_to_idx(naa[int(m["node_idx"])]), "mt_aa": m["mt_aa"]}
                for m in v["muts"]]
        if len({m["node_idx"] for m in muts}) != len(muts):
            continue
        out.append({"muts": muts, "n_mut": int(v["n_mut"]), "binding": 1, "ddg_exp": float(v["ddg"])})
    return out


def parse_adali_eval():
    """Adali landscape TSV (KD-based ΔΔG). Empty if source missing (deleted)."""
    tsv = next((p for p in ADALI_TSV_CANDIDATES if p.exists()), None)
    if tsv is None:
        return [], "MISSING"
    import re
    MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    kd_wt = None; valid = []
    for r in rows:
        kd = _f(r["Calculated_KD"])
        if r["Mutation_Description"].strip() == "Parental":
            kd_wt = kd
        if r["Data_Quality"] == "Valid" and kd and math.isfinite(kd) and kd > 0:
            valid.append(kd)
    kd_cap = max(valid); out = []
    for r in rows:
        desc = r["Mutation_Description"].strip(); qual = r["Data_Quality"]
        if desc in ("Parental", "Reference", "nan", "") or qual not in ("Valid", "Valid (Non-binding)"):
            continue
        toks = []
        ok = True
        for t in desc.split("_"):
            m = MUT.match(t.strip())
            if not m:
                ok = False; break
            toks.append((m.group(1), int(m.group(2)), m.group(3)))
        if not ok or not toks:
            continue
        binding = qual == "Valid"
        kd = _f(r["Calculated_KD"])
        if binding:
            if not kd or not math.isfinite(kd) or kd <= 0:
                continue
        else:
            kd = kd_cap
        muts = _map_toks(toks, ADALI_AB, ADALI_CID)
        if muts is None:
            continue
        out.append({"muts": muts, "n_mut": len(toks), "binding": int(binding),
                    "ddg_exp": C.RT * math.log(kd / kd_wt)})
    return out, str(tsv)


def parse_adali_landscape():
    """Adali landscape variants from the surviving predictions CSV (original TSV deleted).
    Cols: mutation,n_mut,binding,kd_nM,ddg_exp,pred_add,pred_greedy — ddg_exp is experimental."""
    if not ADALI_LANDSCAPE_CSV.exists():
        return [], "MISSING"
    import re
    MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
    out = []
    for r in csv.DictReader(open(ADALI_LANDSCAPE_CSV)):
        toks = []
        ok = True
        for t in r["mutation"].split("_"):
            m = MUT.match(t.strip())
            if not m:
                ok = False; break
            toks.append((m.group(1), int(m.group(2)), m.group(3)))
        de = _f(r.get("ddg_exp"))
        if not ok or not toks or de is None:
            continue
        muts = _map_toks(toks, ADALI_AB, ADALI_CID)
        if muts is None:
            continue
        out.append({"muts": muts, "n_mut": len(muts), "binding": int(_f(r["binding"]) or 0),
                    "ddg_exp": de})
    return out, str(ADALI_LANDSCAPE_CSV)


def main():
    ab2cid = C.dms_antibody_cids()
    train_val = []
    for ab in NON_ADALI:
        cid = ab2cid[ab]
        dz = parse_design(ab, cid)
        mz = parse_multi(cid)
        for v in dz + mz:
            v["ab"] = ab; v["cid"] = cid
            v["src"] = "design" if v in dz else "multi"
            train_val.append(v)
        print(f"[epi] {ab:24s} cid={cid:10s} design={len(dz):5d} multi={len(mz):4d}", flush=True)

    for ab in MULTI_ONLY:
        cid = ab2cid[ab]
        mz = parse_multi(cid)
        for v in mz:
            v["ab"] = ab; v["cid"] = cid; v["src"] = "multi"
            train_val.append(v)
        print(f"[epi] {ab:24s} cid={cid:10s} design={0:5d} multi={len(mz):4d}", flush=True)

    # Adalimumab landscape -> pooled into train_val too (collect ALL labels; held-out split via CV later).
    # Original KD-based TSV deleted -> fall back to the surviving predictions CSV (experimental ddg_exp).
    adali, esrc = parse_adali_landscape()
    if not adali:
        adali, esrc = parse_adali_eval()
    for v in adali:
        v["ab"] = ADALI_AB; v["cid"] = ADALI_CID; v["src"] = "adali_landscape"
        train_val.append(v)
    print(f"[epi] {ADALI_AB:24s} cid={ADALI_CID:10s} design={0:5d} landscape={len(adali):5d}", flush=True)

    # SKEMPI multiple (built by data_prep/build_skempi_multi_labels.py) -> pooled as a TRAIN-ONLY
    # auxiliary source (never scored; the CV builder marks src=="skempi_multi" always-train).
    skempi_path = C.CACHE_DIR / "skempi_multi_labels.json"
    n_skempi = 0
    if skempi_path.exists():
        sk = json.loads(skempi_path.read_text())["labels"]
        for v in sk:
            v.setdefault("src", "skempi_multi")     # already tagged by the builder; ab="SKEMPI_<cid>"
            train_val.append(v)
        n_skempi = len(sk)
        print(f"[epi] {'SKEMPI_multiple':24s} {'(pooled)':10s} multi={n_skempi:5d}", flush=True)
    else:
        print(f"[epi] SKEMPI multiple cache absent ({skempi_path}); "
              "run data_prep/build_skempi_multi_labels.py first", flush=True)

    eval_set = []   # everything pooled into train_val; the held-out split is done later via CV

    def st(rows):
        return {"n": len(rows), "binders": sum(r["binding"] for r in rows),
                "by_src": dict(Counter(r.get("src", "?") for r in rows)),
                "by_ab": dict(Counter(r["ab"] for r in rows)),
                "by_nmut": dict(sorted(Counter(r["n_mut"] for r in rows).items()))}

    out = {"train_val": train_val, "eval": eval_set,
           "meta": {"train_val": st(train_val), "eval": st(eval_set), "adali_landscape_source": esrc}}
    OUT.write_text(json.dumps(out))
    print(f"\n[epi] train_val n={len(train_val)} binders={out['meta']['train_val']['binders']}")
    print(f"[epi] by_src={out['meta']['train_val']['by_src']}")
    print(f"[epi] adali landscape n={len(adali)} source={esrc}  skempi_multi n={n_skempi}")
    if esrc == "MISSING":
        print("[epi] WARNING: Adali landscape source NOT FOUND — Adalimumab omitted. "
              f"Expected {ADALI_LANDSCAPE_CSV} (or restore the original TSV).")
    print(f"[epi] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
