#!/usr/bin/env python3
"""Per-model, per-target scatter plots on the DMS benchmark.

For each model, draw a grid of scatter panels (one per DMS target = antibody) with
  y-axis = experimental ΔΔG (exp_ddg = −RT·ln(rel_affinity))
  x-axis = predicted ΔΔG (pred_<model>)
Each panel annotates its Spearman ρ and n; supervised models mark leak-flagged targets red.

  python -m bench.scatter_per_target --pred bench/predictions.csv --outdir bench/summary/scatter
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bench.summarize import COLORS, LABELS, PLOT_ORDER, model_cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bench/predictions.csv")
    ap.add_argument("--outdir", default="bench/summary/scatter")
    ap.add_argument("--group", default="antibody", help="column defining a target")
    ap.add_argument("--min-muts", type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [m for m in PLOT_ORDER if m in model_cols(df)]
    targets = sorted(df[a.group].dropna().unique())
    print(f"[scatter] {len(present)} models x {len(targets)} targets (group={a.group})")
    Path(a.outdir).mkdir(parents=True, exist_ok=True)

    for m in present:
        col = f"pred_{m}"
        leakcol = f"leak_{m}"
        d = df[(df.exp_status == "measured") & df.exp_ddg.notna() & df[col].notna()].copy()
        # which targets have enough points for this model
        tg = [t for t in targets if (d[a.group] == t).sum() >= a.min_muts]
        ncol = 5
        nrow = math.ceil(len(tg) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.8 * nrow),
                                 squeeze=False)
        color = COLORS.get(m, "#3b78b0")
        npanel = 0
        for k, t in enumerate(tg):
            ax = axes[k // ncol][k % ncol]
            g = d[d[a.group] == t]
            x, y = g[col].values, g.exp_ddg.values
            rho = spearmanr(x, y).correlation if len(g) > 2 and np.std(x) > 0 else float("nan")
            is_leak = bool(g.get(leakcol, pd.Series([False])).any()) if leakcol in g else False
            ax.scatter(x, y, s=14, color=color, alpha=0.6, edgecolor="none")
            ax.axhline(0, color="gray", lw=0.5, ls=":")
            ax.axvline(0, color="gray", lw=0.5, ls=":")
            ttl = f"{t}  (n={len(g)})\nρ={rho:+.2f}" + ("  [leak]" if is_leak else "")
            ax.set_title(ttl, fontsize=8, color="#c0392b" if is_leak else "black")
            ax.tick_params(labelsize=6)
            npanel += 1
        for k in range(len(tg), nrow * ncol):       # hide empty panels
            axes[k // ncol][k % ncol].axis("off")
        fig.suptitle(f"{LABELS.get(m, m)} — per-target DMS ΔΔG  "
                     f"(y = experimental, x = predicted; {npanel} targets)",
                     fontsize=13, y=1.005)
        fig.supxlabel("predicted ΔΔG", fontsize=11)
        fig.supylabel("experimental ΔΔG", fontsize=11)
        fig.tight_layout(rect=[0.01, 0.01, 1, 0.99])
        out = Path(a.outdir) / f"scatter_{m}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"[scatter] {LABELS.get(m, m):12s} -> {out}  ({npanel} targets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
