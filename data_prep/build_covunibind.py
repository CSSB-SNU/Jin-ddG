#!/usr/bin/env python3
"""Build CoV-UniBind (SARS-CoV-2 antibody–antigen SPR affinity vs. antigen variants) matched WT–variant
pairs into the collection. For a fixed antibody, SPR log10(Kd) is measured against the Wuhan/WT spike
(antigen_lineage 'B', no antigen mutations) AND against variant lineages (Delta/Omicron/...) whose
EPITOPE carries 1..K point substitutions (`epitope_mutations`). The matched pair gives a real
ANTIGEN-SIDE (escape) ΔΔG, attributed to the epitope mutations placed on the antigen chain.

GOTCHA (verified): the deposited co-crystal (pdb_id) is the VARIANT-bound state, NOT Wuhan WT — 0/341
epitope positions carry the Wuhan WT residue; 297/341 already carry the variant MT. So we use the
**REVERT framing**: the crystal residue (=variant MT) is the reference `wt_idx` (node_aa VERIFIED),
the mutation goes MT->Wuhan (`aa_idx`=Wuhan letter), and ΔΔG(variant->Wuhan) = RT*ln(10)*(log10Kd_WT
- log10Kd_variant). We keep ONLY variant rows whose crystal matches the variant MT at ALL epitope
positions (121 rows, 88 multi, 11 antibodies; partial-match rows = 0), and dedup identical epitope
node-sets (multiple lineages can share an epitope subset) to the median ΔΔG. interaction=abag,
label_kind=ddg, epistasis_side=antigen.

  srun -p cpu -c 8 --mem=24G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_covunibind.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct

PARQUET = D.RAW_DIR / "cov-unibind" / "data" / "spr_ab_affinity.parquet"
OUT = D.DDG_SOURCES_DIR / "labels" / "covunibind.json"
RCSB = "https://files.rcsb.org/download/{}.pdb"
RT = C.RT
LN10 = math.log(10.0)            # ΔΔG = RT*ln(Kd_var/Kd_wt) = RT*ln(10)*Δlog10Kd
KMAX = 8                         # max epitope point substitutions to keep a variant
_TOK = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def parse_epi(arr):
    """char-array epitope_mutations ['N','4','6','0','K',' ','K','4','1','7','N'] -> [(N,460,K),(K,417,N)]."""
    s = "".join(str(c) for c in arr)
    out = []
    for t in s.split():
        m = _TOK.match(t)
        if not m:
            return None
        out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out or None


def chains(s):
    return [c.strip() for c in str(s or "").split(",") if c.strip()]


def fetch(pdb):
    p = D.RAW_PDB_DIR / f"{pdb.upper()}.pdb"
    if not p.exists():
        try:
            urllib.request.urlretrieve(RCSB.format(pdb.upper()), p)
        except Exception:
            return None
    return p if p.exists() else None


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, D.RAW_PDB_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQUET)

    def nlen(x):
        try:
            return len(x)
        except Exception:
            return 0
    df = df.assign(n_all=df["mutations"].apply(nlen))

    records = []
    stat = Counter()
    built = 0
    for ab, sub in df.groupby("antibody_name"):
        wt = sub[sub["n_all"] == 0]
        var = sub[sub["n_all"] > 0]
        if wt.empty or var.empty:
            stat["no_wt_or_var"] += 1
            continue
        # WT reference: median log10Kd + modal structure/chains
        wt_log10 = float(wt["target_value"].median())
        w0 = wt.iloc[0]
        pdb = str(w0["pdb_id"]).strip()
        hch, lch = str(w0["antibody_heavy_chain_id"]).strip(), str(w0["antibody_light_chain_id"]).strip()
        ag_chs = chains(w0["antigen_chain_ids"])
        if not pdb or not ag_chs or not (hch or lch):
            stat["bad_meta"] += 1
            continue
        # parse variant epitope mutations
        parsed = []                        # (lineage, log10kd, [(wt,pos,mt)])
        for _, r in var.iterrows():
            muts = parse_epi(r["epitope_mutations"])
            if not muts or len(muts) > KMAX:
                stat["no_epi_or_toolong"] += 1
                continue
            try:
                v_log10 = float(r["target_value"])
            except Exception:
                stat["bad_val"] += 1
                continue
            parsed.append((str(r["antigen_lineage"]), v_log10, muts))
        if not parsed:
            stat["ab_no_variant"] += 1
            continue

        pp = fetch(pdb)
        if pp is None:
            stat["no_pdb"] += 1
            continue
        ab_chs = [c for c in (hch, lch) if c]
        side_of = {c: 0 for c in ab_chs}
        side_of.update({c: 1 for c in ag_chs})
        # force every candidate mutated antigen residue (any antigen chain) as a node
        mut_auth = {(ac, pos, "") for (_l, _v, muts) in parsed for (_w, pos, _m) in muts for ac in ag_chs}
        cid = f"covub_{pdb.lower()}_{''.join(ab_chs)}_{''.join(ag_chs)}"
        res = build_graph_and_struct(pp, side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"graph_{res['status'][:10]}"] += 1
            continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]
        built += 1

        # REVERT framing: keep rows whose crystal carries the variant MT at ALL epitope positions,
        # then represent MT(crystal)->Wuhan; dedup identical node-sets (lineages sharing an epitope
        # subset) to the median ΔΔG.
        bucket = {}                       # key -> {"muts": [...], "ddgs": [], "lineages": set()}
        for (lineage, v_log10, muts) in parsed:
            mapped = []
            ok = True
            for (w, pos, mt) in muts:
                node = None
                for ac in ag_chs:                     # crystal must carry the variant MT residue here
                    ls = auth2ls.get(ac, {}).get((pos, ""))
                    nd = node_of.get((ac, ls)) if ls is not None else None
                    if nd is not None and node_aa[nd] == mt:
                        node = nd
                        break
                wi = C.aa_to_idx(w)
                if node is None or wi >= C.N_TARGETS or mt == w:
                    ok = False
                    break
                mapped.append({"node_idx": int(node), "aa_idx": int(wi),         # -> Wuhan WT
                               "wt_idx": int(C.aa_to_idx(mt)), "mt_aa": w})       # from crystal (variant MT)
            if not ok or not mapped or len({m["node_idx"] for m in mapped}) != len(mapped):
                stat["map_fail_or_notallmatch"] += 1
                continue
            key = tuple(sorted((m["node_idx"], m["aa_idx"]) for m in mapped))
            b = bucket.setdefault(key, {"muts": mapped, "ddgs": [], "lineages": set()})
            b["ddgs"].append(RT * LN10 * (wt_log10 - v_log10))                    # ΔΔG(variant -> Wuhan)
            b["lineages"].add(lineage)
        if not bucket:
            continue
        kept_cid = 0
        for key, b in bucket.items():
            dd = sorted(b["ddgs"]); ddg = dd[len(dd) // 2]                        # median over lineages
            lin = "/".join(sorted(b["lineages"]))[:60]
            records.append({"cid": cid, "ab": f"COVUB_{ab}", "src": "covunibind",
                            "interaction": "abag", "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": f"SARS-CoV-2 spike ({lin})",
                            "antigen_seq_hash": None, "n_mut": len(b["muts"]), "binding": 1,
                            "epistasis_side": "antigen", "revert_to_wuhan": True,
                            "ddg_exp": float(ddg),
                            "assay_method": "SPR (CoV-UniBind)", "label_unit": "log10(Kd)",
                            "temperature_K": None, "raw_value": float(dd[len(dd) // 2]),
                            "raw_ref": float(wt_log10), "n_lineage": len(b["ddgs"]), "muts": b["muts"]})
            stat["kept"] += 1
            kept_cid += 1
        print(f"[covub] {cid} ({ab[:30]}): {kept_cid} unique node-sets from {len(parsed)} variant rows "
              f"(H={hch} L={lch} ag={ag_chs})", flush=True)

    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len({r["cid"] for r in records}),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2), "n_wt_structures": built,
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat)}}))
    print(f"[covub] kept {len(records)} records over {len({r['cid'] for r in records})} complexes "
          f"(multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    print(f"[covub] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
