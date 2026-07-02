#!/usr/bin/env python3
"""Build cache/graphs_baddg/<cid>.pt: a cache/graphs_reg drop-in whose y = BA-DDG predicted ΔΔG.

Reads BA-DDG predictions over graphs_reg's FoldX-labelled cells (cache/ba_ddg_foldx.csv, or a
shard glob, produced by `bench.predict_ba --rows foldx_reg`). For each cid it copies
cache/graphs_reg/<cid>.pt VERBATIM (nodes/edges/pos/aa_idx/side identical) and replaces only
y[N,20] with the BA-DDG ΔΔG at the FoldX mask cells. Cells that FoldX labelled but BA-DDG could
not score (residue absent from the parsed structure) are masked OUT (mask=0) so they never feed a
bogus 0 label. This is a clean FoldX-vs-BA-DDG label swap for the best model's reg training
(data.label_source=baddg).

  srun -p cpu -c 8 --mem=32G -t 60 /home/psh/mambaforge/envs/protenix/bin/python -u \
    /home/psh/MetaLearning/data_prep/build_baddg_labels.py --csv 'cache/ba_ddg_foldx.shard*.csv'
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def load_preds(csv_glob: str):
    files = sorted(glob.glob(csv_glob))
    if not files:
        raise FileNotFoundError(f"no BA-DDG csv matches {csv_glob}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["ddg"])
    pred: dict = {}
    for cid, ni, aa, ddg in zip(df["cid"], df["node_idx"], df["aa_idx"], df["ddg"]):
        pred.setdefault(str(cid), {})[(int(ni), int(aa))] = float(ddg)   # last wins (shards disjoint)
    return pred, files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(C.BADDG_SAT_CSV),
                    help="BA-DDG predictions csv or shard glob (e.g. 'cache/ba_ddg_foldx.shard*.csv')")
    a = ap.parse_args()

    pred, files = load_preds(a.csv)
    print(f"[baddg] loaded {sum(len(v) for v in pred.values())} preds over {len(pred)} cids "
          f"from {len(files)} file(s)", flush=True)

    C.BADDG_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    src = sorted(C.REG_GRAPH_CACHE.glob("*.pt"))
    n_ok = n_cells = n_missing = 0
    skipped = []
    for p in src:
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]
        pc = pred.get(cid)
        if not pc:
            skipped.append(cid)
            continue
        n = int(d["num_nodes"])
        mask = d["mask"].numpy().copy()
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        for i, aa in zip(*np.nonzero(mask > 0)):
            v = pc.get((int(i), int(aa)))
            if v is None:
                mask[i, aa] = 0.0           # FoldX-labelled but BA-DDG unscored -> drop
                n_missing += 1
            else:
                y[i, aa] = v
        if mask.sum() == 0:
            skipped.append(cid)
            continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)                       # float32 [N,20] BA-DDG ΔΔG
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        out["label_source"] = "baddg"
        torch.save(out, C.BADDG_GRAPH_CACHE / f"{cid}.pt")
        n_ok += 1
        n_cells += int(mask.sum())
    print(f"[baddg] wrote {n_ok}/{len(src)} graphs -> {C.BADDG_GRAPH_CACHE} | "
          f"{n_cells} BA-DDG cells, {n_missing} dropped (no pred), {len(skipped)} cids skipped",
          flush=True)
    if skipped:
        print(f"[baddg] skipped (no preds), e.g.: {skipped[:8]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
