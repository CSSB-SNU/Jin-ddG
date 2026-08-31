#!/usr/bin/env python3
"""Bake the CONTINUOUS FoldX ΔΔG into the train graphs (reg/distribution label modes).

Generates:
  cache/graphs_reg/<cid>.pt   FoldX train graphs with y = float ΔΔG. Coords/edges/nodes are
                              COPIED from the existing cache/graphs/<cid>.pt; only y/mask are
                              recomputed from the raw saturation TSV. mask = measured non-WT
                              entries (same rule as prepare_graphs).
  --source general_protein    same, for the general-PPI graphs (cache/general_protein).

DMS val labels (cache/dms_labels_reg.json) are built separately by
  python -m jinddg.data_prep.dms_mapping --reg   (it owns the DMS->structure alignment).

  srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=32G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_binary_labels.py --reg
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.prepare_graphs import load_alanine, load_saturation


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
        # Only the TARGET rows may carry a label. In the context-shell generation the graph also
        # holds surrounding residues (rows >= n_core), and many of those DO have FoldX saturation
        # entries -- labelling them would silently turn context back into training targets, which
        # is the exact thing that generation exists to prevent.
        n_lab = int(d.get("n_core", n))
        for r in range(n_lab):                   # rebuild measured non-WT cells from sat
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


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg", action="store_true",
                    help="bake continuous FoldX ΔΔG into cache/graphs_reg (float y); "
                         "DMS labels via dms_mapping --reg")
    ap.add_argument("--source", choices=["sabdab", "general_protein"], default="sabdab",
                    help="general_protein: bake gp graphs/<cid>.pt + gp saturation -> gp graphs_reg")
    a = ap.parse_args()
    if a.source == "general_protein":   # redirect relabel_foldx_reg's C.X (read at call time)
        C.DDG_SAT_TSV, C.GRAPH_CACHE, C.REG_GRAPH_CACHE = (
            C.GP_DDG_SAT_TSV, C.GP_GRAPH_CACHE, C.GP_REG_GRAPH_CACHE)
        print(f"[reg] source=general_protein -> {C.GP_GRAPH_CACHE} -> {C.GP_REG_GRAPH_CACHE}", flush=True)
    if not a.reg:
        ap.error("--reg is the only mode (the bin0 / SBE label builders were removed)")
    relabel_foldx_reg()
    print("[reg] done. DMS val labels: run  python -m jinddg.data_prep.dms_mapping --reg", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
