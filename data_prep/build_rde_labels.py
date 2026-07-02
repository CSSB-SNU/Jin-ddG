#!/usr/bin/env python3
"""Build RDE-Network pseudo-label caches (cache/graphs_reg drop-ins whose y = RDE ΔΔG).

RDE only mutates the "ligand" partner per pass, so both-sides coverage = the default pass
(rde_foldx.s*.csv / rde_skempi.s*.csv) UNION the --swap pass (rde_foldx_ag.s*.csv /
rde_skempi_ag.s*.csv). Predictions are produced by `bench.predict_rde --rows {foldx_reg,skempi_reg}`.

  --which sabdab : src cache/graphs_reg          -> cache/graphs_rde          (mask = FoldX cells RDE
                   scored; unscored FoldX cells dropped). A FoldX->RDE label swap, drop-in for the mix.
  --which skempi : src cache/skempi/graphs_reg   -> cache/skempi/graphs_rde   (SATURATION: mask = every
                   non-WT cell RDE scored; densely RDE-labelled SKEMPI structures).

  srun -p cpu -c 8 --mem=32G -t 30 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_rde_labels.py --which sabdab
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def load_preds(globs: list[str]) -> tuple[dict, list[str]]:
    import pandas as pd
    files = []
    for g in globs:
        files += sorted(glob.glob(g))
    if not files:
        raise FileNotFoundError(f"no RDE csv matches {globs}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["ddg"])
    pred: dict = {}
    for cid, ni, aa, ddg in zip(df["cid"], df["node_idx"], df["aa_idx"], df["ddg"]):
        pred.setdefault(str(cid), {})[(int(ni), int(aa))] = float(ddg)   # both passes disjoint cells
    return pred, files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["sabdab", "skempi"], required=True)
    ap.add_argument("--csv", default="", help="override prediction csv glob(s), comma-separated")
    a = ap.parse_args()

    if a.which == "sabdab":
        src_dir, out_dir = C.REG_GRAPH_CACHE, C.RDE_GRAPH_CACHE
        globs = [str(C.CACHE_DIR / "rde_foldx.s*.csv"), str(C.CACHE_DIR / "rde_foldx_ag.s*.csv")]
        saturation = False                       # keep the FoldX mask, swap labels (drop unscored)
        tag = "rde"
    else:
        src_dir, out_dir = C.SKEMPI_REG_GRAPH_CACHE, C.RDE_SKEMPI_GRAPH_CACHE
        globs = [str(C.SKEMPI_DIR / "rde_skempi.s*.csv"), str(C.SKEMPI_DIR / "rde_skempi_ag.s*.csv"),
                 str(C.CACHE_DIR / "rde_skempi.s*.csv"), str(C.CACHE_DIR / "rde_skempi_ag.s*.csv")]
        saturation = True                        # mask = every cell RDE scored (saturation)
        tag = "rde_skempi"
    if a.csv:
        globs = a.csv.split(",")

    pred, files = load_preds(globs)
    print(f"[{tag}] loaded {sum(len(v) for v in pred.values())} preds over {len(pred)} cids "
          f"from {len(files)} file(s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    src = sorted(src_dir.glob("*.pt"))
    n_ok = n_cells = n_missing = 0
    skipped = []
    for p in src:
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]
        pc = pred.get(cid)
        if not pc:
            skipped.append(cid); continue
        n = int(d["num_nodes"])
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        if saturation:                           # mask defined by the scored cells
            mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
            for (i, aa), v in pc.items():
                if 0 <= i < n and 0 <= aa < C.N_TARGETS:
                    y[i, aa] = v; mask[i, aa] = 1.0
        else:                                    # keep the FoldX mask; fill RDE, drop unscored
            mask = d["mask"].numpy().copy()
            for i, aa in zip(*np.nonzero(mask > 0)):
                v = pc.get((int(i), int(aa)))
                if v is None:
                    mask[i, aa] = 0.0; n_missing += 1
                else:
                    y[i, aa] = v
        if mask.sum() == 0:
            skipped.append(cid); continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        out["label_source"] = tag
        torch.save(out, out_dir / f"{cid}.pt")
        n_ok += 1; n_cells += int(mask.sum())
    print(f"[{tag}] wrote {n_ok}/{len(src)} graphs -> {out_dir} | {n_cells} RDE cells, "
          f"{n_missing} dropped (no pred), {len(skipped)} cids skipped", flush=True)
    if skipped:
        print(f"[{tag}] skipped (no preds), e.g.: {skipped[:8]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
