#!/usr/bin/env python3
"""Aggregate the backbone-aligned epistasis-head CV folds into one leak-free OOF readout.

Reads runs/<run-glob>/oof.csv (written by train_epistasis.py) — each fold's held-out per-variant
predictions. Concatenated across folds, every antibody appears once (out-of-fold), so this covers
ALL design+multi(+Adali landscape). Reports the POOLED head Spearman vs additive-baseline Spearman
(binders), the per-fold and per-antibody breakdown, and head−additive lift.

  srun -p cpu -c 2 --mem=8G -t 10 /home/psh/mambaforge/envs/protenix/bin/python -u \
    /home/psh/MetaLearning/analyze_epistasis_cv.py [--run-glob 'epi_bbcv_f*'] [--all]
"""
from __future__ import annotations
import argparse
import csv
import glob
import sys

import numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-glob", default="epi_bbcv_f*", help="run-dir glob under runs/ with oof.csv")
    ap.add_argument("--all", action="store_true", help="include non-binders (censored-cap ddg)")
    a = ap.parse_args()

    rows = []
    files = sorted(glob.glob(str(C.RUNS_DIR / a.run_glob / "oof.csv")))
    if not files:
        raise FileNotFoundError(f"no oof.csv under runs/{a.run_glob}")
    for fp in files:
        fold = fp.split("/")[-2]
        for r in csv.DictReader(open(fp)):
            rows.append({"fold": fold, "ab": r["ab"], "n_mut": int(r["n_mut"]),
                         "binding": int(r["binding"]), "A": float(r["A"]),
                         "pred": float(r["pred"]), "exp": float(r["exp"])})
    if not a.all:
        rows = [r for r in rows if r["binding"] == 1]
    label = "all variants" if a.all else "binders"
    print(f"OOF rows ({label}): {len(rows)}  from {len(files)} folds")

    # ---- pooled (all antibodies together) ----
    pred = np.array([r["pred"] for r in rows]); add = np.array([r["A"] for r in rows])
    y = np.array([r["exp"] for r in rows])
    print(f"\n=== POOLED OOF ({label}) ===")
    print(f"head ρ={_rho(pred, y):+.3f} r={pearsonr(pred, y)[0]:+.3f}   |   "
          f"additive ρ={_rho(add, y):+.3f} r={pearsonr(add, y)[0]:+.3f}   |   "
          f"lift ρ={_rho(pred, y) - _rho(add, y):+.3f}  (n={len(rows)})")

    # ---- per antibody ----
    print(f"\n{'antibody':22s}{'fold':>8}{'n':>7}{'head_ρ':>9}{'add_ρ':>8}{'lift':>8}")
    print("-" * 62)
    abs_ = sorted({r["ab"] for r in rows})
    hs, ds = [], []
    for ab in abs_:
        g = [r for r in rows if r["ab"] == ab]
        x = np.array([r["pred"] for r in g]); xa = np.array([r["A"] for r in g]); yy = np.array([r["exp"] for r in g])
        h, d = _rho(x, yy), _rho(xa, yy)
        hs.append(h); ds.append(d)
        print(f"{ab:22s}{g[0]['fold'].replace('epi_bbcv_f',''):>8}{len(g):>7}{h:>9.3f}{d:>8.3f}{h - d:>+8.3f}")
    print("-" * 62)
    print(f"{'MACRO-AVG ('+str(len(abs_))+' abs)':22s}{'':>8}{'':>7}"
          f"{np.mean(hs):>9.3f}{np.mean(ds):>8.3f}{np.mean(hs) - np.mean(ds):>+8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
