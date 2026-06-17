#!/usr/bin/env python3
"""Build held-out TEST caches for the SBE designed-antibody DMS sets (UNSEEN targets:
SEZ6 / MSLN / CAD6 / ITGB6 / B7H3). These antibodies are NOT in SAbDab/FoldX and never
enter training; they are the leak-free generalization test when data.test_source=="sbe".

Per clone (raw structure + *_Single.csv DMS files under tmp/sbe_work/):
  1. WT VH/VL from <ID>_Info.csv; ab chains = structure chains matching VH/VL (local
     identity > 0.6), ag chains = the rest. Build the interface graph with the SAME
     node/edge rule as the FoldX pipeline (build_complex.build_from_cif).
  2. Map each single-point DMS mutation onto a graph node (best_chain_map + per-CDR
     cdr_offsets, structure-identity checked) -- mirrors build_dms_eval_graphs / sbe_eval.
  3. ddG = -RT*ln(relative_affinity) -> 3-class label (config.ddg_to_class).

Writes (same schema as the DMS eval caches, so eval_dms.evaluate(..., source="sbe")
and dataset.attach_esm(..., source="sbe") consume them directly):
  cache/sbe_graphs/<clone>.pt        interface eval graph
  cache/sbe_esm_graphs/<clone>.pt    {"esm_feat":[N,1280]} aligned to node order
  cache/sbe_labels.json              [{cid,node_idx,aa_idx,mt_aa,dms_class,antibody}]

ESM2 per-residue embeddings must already be in cache/esm2 (hashed by sequence) --
build them first with tmp/sbe_work/sbe_build_esm.py (protenix conda env).

  srun -p h100 --qos=cssb_h100 --gres=gpu:h100:1 -c 8 --mem=32G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_sbe_eval_graphs.py
"""
from __future__ import annotations

import csv as _csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import gemmi
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import build_from_cif, collect_chain
from data_prep.dms_mapping import _aligner, best_chain_map, cdr_offsets

DMS = C.SBE_WORK_DIR / "dms"

# clone dir (under dms/) -> chosen structure (relative to tmp/sbe_work/). One per clone;
# multi-variant structures (AF3/CDRFlow/_aligned) default to the primary -- see sbe_eval.py.
CLONES = {
    "SBE_SEZ6_GZR01T":  "struct/SBE_SEZ6/SEZ6_GZR01T.cif",
    "SBE_SEZ6_GZR20G":  "struct/SBE_SEZ6/SEZ6_GZR20G.cif",
    "SBE_MSLN_MSR01U":  "struct/SBE_MSLN/MSLN_MSR01U_AF3.cif",
    "SBE_MSLN_MSR08U":  "struct/SBE_MSLN/MSLN_MSR08U.pdb",
    "SBE_CAD6_GKR01I":  "struct/SBE_CAD6/CAD6_GKR01I.cif",
    "SBE_CAD6_GKR05U":  "struct/SBE_CAD6/CAD6_GKR05U.cif",
    "SBE_CAD6_GKR04U":  "struct/SBE_CAD6/CAD6_GKR04U_HCDR_aligned.cif",
    "SBE_ITGB6_GBR01G": "struct/SBE_ITGB6/ITGB6_GBR01G.cif",
    "SBE_B7H3_GZR78I":  "struct/SBE_B7H3/B7H3_GZR78I_LCDR_S51F.cif",
}

_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def read_info_vh_vl(clone_dir: Path):
    info = next((p for p in sorted(clone_dir.glob("*.csv")) if "info" in p.name.lower()), None)
    vh = vl = ""
    if info is None:
        return vh, vl
    for row in _csv.reader(open(info)):
        if not row or not row[0].strip():
            continue
        tag = row[0].split()[0].strip().upper()
        if tag not in ("VH", "VL"):
            continue
        seq = next((c.strip().upper() for c in row[1:] if c.strip()), "")
        if tag == "VH":
            vh = seq
        else:
            vl = seq
    return vh, vl


def parse_dms_rows(clone_dir: Path) -> pd.DataFrame:
    """All single-point variants for one clone -> DataFrame[chain,cdr,position,wt_aa,
    mt_aa,rel]. chain from CDR prefix (H*/L*); rel = 'Relative affinity' (>0 kept)."""
    rows = []
    for f in sorted(clone_dir.glob("*.csv")):
        if "info" in f.name.lower():
            continue
        df = pd.read_csv(f, dtype=str).fillna("")
        rel_col = next((c for c in df.columns if c.strip().lower() == "relative affinity"), None)
        cdr_col = next((c for c in df.columns if c.strip().lower() == "cdr"), None)
        var_col = next((c for c in df.columns if c.strip().lower() == "variant"), None)
        if rel_col is None or cdr_col is None or var_col is None:
            print(f"  [warn] {f.name}: missing required column -> skip", flush=True)
            continue
        for _, r in df.iterrows():
            cdr = str(r[cdr_col]).strip()
            var = str(r[var_col]).strip()
            m = _MUT_RE.match(var)
            if not m or not cdr:
                continue                      # WT row / multi-mutant / header noise
            wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
            ctype = "H" if cdr[0].upper() == "H" else "L" if cdr[0].upper() == "L" else ""
            if not ctype:
                continue
            try:
                rel = float(str(r[rel_col]).strip())
            except ValueError:
                continue
            rows.append({"chain": ctype, "cdr": cdr, "position": pos,
                         "wt_aa": wt, "mt_aa": mt, "rel": rel})
    return pd.DataFrame(rows)


def identify_chains(aligner, model, vh, vl):
    """-> (ab_chains, ag_chains, ab_seqs_dict, all_seqs_dict{ch:(seq,label_seqs)})."""
    seqs = {}
    for ch in model:
        res = collect_chain(model, ch.name)
        if res:
            seqs[ch.name] = ("".join(d["aa"] for d in res), [d["label_seq"] for d in res])

    def best(query):
        bid, bch = -1.0, None
        for ch, (s, _) in seqs.items():
            aln = aligner.align(s, query)[0]
            nid = sum(1 for (ts, te), (qs, _q) in zip(*aln.aligned)
                      for off in range(te - ts) if s[ts + off] == query[qs + off])
            frac = nid / max(1, len(query))
            if frac > bid:
                bid, bch = frac, ch
        return bch, bid

    h_ch, h_id = best(vh) if vh else (None, 0)
    l_ch, l_id = best(vl) if vl else (None, 0)
    ab = []
    if h_ch and h_id > 0.6:
        ab.append(h_ch)
    if l_ch and l_id > 0.6 and l_ch not in ab:
        ab.append(l_ch)
    ag = [c for c in seqs if c not in ab]
    return ab, ag, {c: seqs[c] for c in ab}, seqs


def esm_feat_from_cache(graph, all_seqs: dict):
    """esm_feat[N,1280] from cache/esm2: hash each node-chain's modeled seq, row=label_seq-1.
    Returns (feat, n_missing_nodes, per-chain hit dict)."""
    n = int(graph["num_nodes"])
    feat = torch.zeros(n, C.ESM_DIM, dtype=torch.float32)
    chain_emb, hits = {}, {}
    for ch in set(graph["node_chain"]):
        seq = all_seqs[ch][0]
        h = hashlib.sha256(seq.encode()).hexdigest()[:16]
        p = C.ESM_CACHE / f"{h}.pt"
        if p.exists():
            chain_emb[ch] = torch.load(p, map_location="cpu", weights_only=False).float()
            hits[ch] = True
        else:
            chain_emb[ch] = None
            hits[ch] = False
    miss = 0
    for j in range(n):
        ch = graph["node_chain"][j]
        ls = int(graph["node_label_seq"][j])
        emb = chain_emb[ch]
        if emb is not None and 0 <= ls - 1 < emb.shape[0]:
            feat[j] = emb[ls - 1]
        else:
            miss += 1
    return feat, miss, hits


def build_clone(aligner, clone, relpath):
    """-> dict(graph, esm_feat, labels[list], stats). Mirrors sbe_eval.build_clone but
    aggregates DMS replicates to a 3-class label and returns per-node ESM features."""
    cdir = DMS / clone
    vh, vl = read_info_vh_vl(cdir)
    sp = C.SBE_WORK_DIR / relpath
    model = gemmi.read_structure(str(sp))[0]
    ab, ag, ab_seqs, all_seqs = identify_chains(aligner, model, vh, vl)
    if not ab or not ag:
        raise RuntimeError(f"{clone}: ab={ab} ag={ag} (chain id failed)")
    graph = build_from_cif(model, ab, ag, clone)

    node_of = {(graph["node_chain"][i], int(graph["node_label_seq"][i])): i
               for i in range(int(graph["num_nodes"]))}
    node_aa = graph["node_aa"]
    h_map = best_chain_map(aligner, vh, ab_seqs) if vh else None
    l_map = best_chain_map(aligner, vl, ab_seqs) if vl else None

    dms = parse_dms_rows(cdir)
    offsets = cdr_offsets(dms, vh, vl)
    agg = defaultdict(list)
    stats = {"rows": len(dms), "no_dom": 0, "wt_mm": 0, "not_node": 0,
             "struct_mm": 0, "badrel": 0}
    for _, r in dms.iterrows():
        ct = r["chain"]
        dm = h_map if ct == "H" else l_map if ct == "L" else None
        if dm is None:
            stats["no_dom"] += 1; continue
        _ch, _ls, qi2ls = dm
        qseq = vh if ct == "H" else vl
        qi = int(r["position"]) - 1 + offsets.get((ct, r["cdr"]), 0)
        if qi < 0 or qi >= len(qseq) or qseq[qi] != r["wt_aa"]:
            stats["wt_mm"] += 1; continue
        ls = qi2ls.get(qi)
        if ls is None:
            stats["wt_mm"] += 1; continue
        node = node_of.get((_ch, ls))
        if node is None:
            stats["not_node"] += 1; continue
        if node_aa[node] != r["wt_aa"]:
            stats["struct_mm"] += 1; continue
        mt = r["mt_aa"]
        if C.aa_to_idx(mt) >= C.N_TARGETS:
            continue
        if r["rel"] is None or r["rel"] <= 0:
            stats["badrel"] += 1; continue
        agg[(node, mt)].append(float(r["rel"]))

    labels = []
    for (node, mt), rels in agg.items():
        rel = sum(rels) / len(rels)
        if rel <= 0:
            continue
        ddg = -C.RT * math.log(rel)
        labels.append({"cid": clone, "node_idx": int(node), "aa_idx": C.aa_to_idx(mt),
                       "mt_aa": mt, "dms_class": C.ddg_to_class(ddg), "ddg": ddg,
                       "antibody": clone})

    feat, miss, hits = esm_feat_from_cache(graph, all_seqs)
    return {"graph": graph, "esm_feat": feat, "labels": labels, "ab": ab, "ag": ag,
            "n_nodes": int(graph["num_nodes"]), "esm_miss": miss, "esm_hits": hits,
            "stats": stats}


def main() -> int:
    C.SBE_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    C.SBE_ESM_NODE_CACHE.mkdir(parents=True, exist_ok=True)
    aligner = _aligner()
    all_labels = []
    n_ok = 0
    for clone, relpath in CLONES.items():
        try:
            b = build_clone(aligner, clone, relpath)
        except Exception as e:
            print(f"[sbe] {clone:18s} BUILD FAILED -> {e}", flush=True)
            continue
        torch.save(b["graph"], C.sbe_graph_path(clone))
        torch.save({"esm_feat": b["esm_feat"]}, C.sbe_esm_node_path(clone))
        all_labels.extend(b["labels"])
        n_ok += 1
        cls = [0, 0, 0]
        for x in b["labels"]:
            cls[x["dms_class"]] += 1
        print(f"[sbe] {clone:18s} ab={b['ab']} ag={b['ag']} nodes={b['n_nodes']:3d} "
              f"labels={len(b['labels']):3d} class(s/n/d)={cls} "
              f"esm_miss={b['esm_miss']}/{b['n_nodes']} map_stats={b['stats']}", flush=True)

    C.SBE_LABELS_JSON.write_text(json.dumps({"labels": all_labels}, indent=1))
    tot = [0, 0, 0]
    for x in all_labels:
        tot[x["dms_class"]] += 1
    print(f"[sbe] done: {n_ok}/{len(CLONES)} clones, {len(all_labels)} labels "
          f"(stab/neutral/destab={tot}) -> {C.SBE_LABELS_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
