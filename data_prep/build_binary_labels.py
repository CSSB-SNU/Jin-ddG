#!/usr/bin/env python3
"""Build the BINARY (bin0) label caches: stabilizer = ΔΔG<0, destabilizer = ΔΔG>=0
(no neutral band). Used by data.label_mode=="bin0". The 3-class (ord3) caches are left
untouched -- binary labels go to separate paths (config.BIN_*).

Generates:
  cache/graphs_bin/<cid>.pt   FoldX train graphs, y in {0,1}. Coords/edges/nodes are
                              COPIED from the existing cache/graphs/<cid>.pt; only y is
                              recomputed from the raw FoldX ΔΔG (saturation TSV) with the
                              binary threshold. mask = measured non-WT entries (same rule
                              as prepare_graphs).
  cache/sbe_labels_bin.json   SBE test labels: dms_class re-derived from the stored 'ddg'.

DMS val labels (cache/dms_labels_bin.json) are built separately by
  python -m data_prep.dms_mapping --binary   (it owns the DMS->structure alignment).

  srun -p h100 --qos=cssb_h100 --gres=gpu:h100:1 -c 8 --mem=32G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_binary_labels.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.prepare_graphs import load_alanine, load_saturation


def relabel_foldx() -> None:
    sat = load_saturation() if C.DDG_SAT_TSV.exists() else load_alanine()
    src = sorted(C.GRAPH_CACHE.glob("*.pt"))
    C.BIN_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    tot = Counter()
    n_ok = 0
    for p in src:
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]
        n = int(d["num_nodes"])
        chains = list(d["node_chain"])
        lss = [int(x) for x in d["node_label_seq"]]
        aas = list(d["node_aa"])
        per_cid = sat.get(cid, {})
        y = np.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=np.int8)
        mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        for i in range(n):
            wt_i = C.aa_to_idx(aas[i])
            for aa_i, ddg in per_cid.get((chains[i], lss[i]), {}).items():
                if aa_i == wt_i:
                    continue
                y[i, aa_i] = C.ddg_to_class(ddg, binary=True)
                mask[i, aa_i] = 1.0
        if mask.sum() == 0:
            continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        torch.save(out, C.BIN_GRAPH_CACHE / f"{cid}.pt")
        n_ok += 1
        for c in y[mask.astype(bool)].tolist():
            tot[int(c)] += 1
    print(f"[bin] FoldX: {n_ok}/{len(src)} graphs -> {C.BIN_GRAPH_CACHE} "
          f"| class counts (stab/destab) = [{tot.get(0,0)}, {tot.get(1,0)}]", flush=True)


def relabel_foldx_reg() -> None:
    """reg mode: bake the CONTINUOUS FoldX ΔΔG into y (float) -> cache/graphs_reg/<cid>.pt,
    reusing each cache/graphs/<cid>.pt's nodes/edges. Cells with a measured class label but
    no raw saturation ΔΔG are masked out. Built once so reg training just loads it (no
    per-__getitem__ lookup / per-worker saturation reload)."""
    sat = load_saturation() if C.DDG_SAT_TSV.exists() else load_alanine()
    src = sorted(C.GRAPH_CACHE.glob("*.pt"))
    C.REG_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    n_ok = n_cells = 0
    for p in src:
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]; n = int(d["num_nodes"])
        chains = list(d["node_chain"]); lss = [int(x) for x in d["node_label_seq"]]
        aas = list(d["node_aa"])
        per_cid = sat.get(cid, {})
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        for r in range(n):                       # rebuild measured non-WT cells from sat
            wt_i = C.aa_to_idx(aas[r])           # (matches prepare_graphs / relabel_foldx)
            for aa, ddg in per_cid.get((chains[r], lss[r]), {}).items():
                if aa == wt_i:
                    continue                     # WT self-column never a mutation
                y[r, aa] = float(ddg)
                mask[r, aa] = 1.0
        if mask.sum() == 0:
            continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)           # float32 [N,20] continuous ΔΔG
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        torch.save(out, C.REG_GRAPH_CACHE / f"{cid}.pt")
        n_ok += 1; n_cells += int(mask.sum())
    print(f"[reg] FoldX: {n_ok}/{len(src)} graphs -> {C.REG_GRAPH_CACHE} "
          f"| {n_cells} continuous-ΔΔG cells", flush=True)


def relabel_sbe() -> None:
    if not C.SBE_LABELS_JSON.exists():
        print(f"[bin] SBE: {C.SBE_LABELS_JSON} missing -> skip (run build_sbe_eval_graphs)")
        return
    obj = json.loads(C.SBE_LABELS_JSON.read_text())
    labels = obj["labels"] if isinstance(obj, dict) else obj
    out = []
    cnt = Counter()
    for e in labels:
        if e.get("ddg") is None:
            continue
        b = dict(e)
        b["dms_class"] = C.ddg_to_class(float(e["ddg"]), binary=True)
        out.append(b)
        cnt[b["dms_class"]] += 1
    C.BIN_SBE_LABELS_JSON.write_text(json.dumps({"labels": out}, indent=1))
    print(f"[bin] SBE: {len(out)} labels -> {C.BIN_SBE_LABELS_JSON} "
          f"| class counts (stab/destab) = [{cnt.get(0,0)}, {cnt.get(1,0)}]", flush=True)


def relabel_sbe_dms_thresh() -> None:
    """ord3dms SBE labels: re-derive dms_class from the stored continuous 'ddg' at the
    DMS-scale 3-class cutoffs (stab<0, neutral[0,1), destab>=1) -> ORD3DMS_SBE_LABELS_JSON.
    Mirrors relabel_sbe but 3-class with DMS thresholds; does NOT touch any graph cache."""
    if not C.SBE_LABELS_JSON.exists():
        print(f"[ord3dms] SBE: {C.SBE_LABELS_JSON} missing -> skip (run build_sbe_eval_graphs)")
        return
    obj = json.loads(C.SBE_LABELS_JSON.read_text())
    labels = obj["labels"] if isinstance(obj, dict) else obj
    out, cnt = [], Counter()
    for e in labels:
        if e.get("ddg") is None:
            continue
        b = dict(e)
        b["dms_class"] = C.ddg_to_class(float(e["ddg"]), lo=C.DDG_LO_DMS, hi=C.DDG_HI_DMS)
        out.append(b)
        cnt[b["dms_class"]] += 1
    C.ORD3DMS_SBE_LABELS_JSON.write_text(json.dumps({"labels": out}, indent=1))
    print(f"[ord3dms] SBE: {len(out)} labels -> {C.ORD3DMS_SBE_LABELS_JSON} | class counts "
          f"(stab/neutral/destab) = [{cnt.get(0,0)}, {cnt.get(1,0)}, {cnt.get(2,0)}]", flush=True)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dms-thresh", action="store_true",
                    help="ord3dms mode: only re-bin SBE labels at DMS cutoffs (0/1.0); "
                         "does NOT relabel FoldX (FoldX reuses cache/graphs)")
    ap.add_argument("--reg", action="store_true",
                    help="reg mode: bake continuous FoldX ΔΔG into cache/graphs_reg (float y); "
                         "DMS labels via dms_mapping --reg, SBE test reuses sbe_labels.json")
    ap.add_argument("--source", choices=["sabdab", "general_protein"], default="sabdab",
                    help="general_protein: bake gp graphs/<cid>.pt + gp saturation -> gp graphs_reg")
    a = ap.parse_args()
    if a.source == "general_protein":   # redirect relabel_foldx_reg's C.X (read at call time)
        C.DDG_SAT_TSV, C.GRAPH_CACHE, C.REG_GRAPH_CACHE = (
            C.GP_DDG_SAT_TSV, C.GP_GRAPH_CACHE, C.GP_REG_GRAPH_CACHE)
        print(f"[reg] source=general_protein -> {C.GP_GRAPH_CACHE} -> {C.GP_REG_GRAPH_CACHE}", flush=True)
    if a.reg:
        relabel_foldx_reg()
        print("[reg] done. DMS val labels: run  python -m data_prep.dms_mapping --reg "
              "(SBE test reuses cache/sbe_labels.json)", flush=True)
        return 0
    if a.dms_thresh:
        relabel_sbe_dms_thresh()
        print("[ord3dms] done. DMS val labels: run  python -m data_prep.dms_mapping --dms-thresh",
              flush=True)
        return 0
    relabel_foldx()
    relabel_sbe()
    print("[bin] done. DMS val labels: run  python -m data_prep.dms_mapping --binary",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
