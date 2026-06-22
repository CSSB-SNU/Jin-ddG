#!/usr/bin/env python3
"""SKEMPI AB/AG leak-free benchmark scatter: experimental ddG (y) vs predicted ddG (x),
for ours (esm_reg, SKEMPI-dedicated) and BA-ddG (held-out CV). Two panels.

  python -m bench.skempi_scatter --out bench/skempi/summary/scatter_ours_vs_baddg.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import config as C

MODELS = [("esm_reg", "esm_reg (ours, SKEMPI-dedicated)"), ("ba_ddg", "BA-ddG (held-out CV)")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/skempi/summary/scatter_ours_vs_baddg.png")
    a = ap.parse_args()
    rows = pd.read_csv("bench/skempi/rows.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, (m, title) in zip(axes, MODELS):
        pm = pd.read_csv(f"bench/skempi/per_model/{m}.csv")[["cid", "node_idx", "aa_idx", "ddg"]]
        d = rows.merge(pm, on=["cid", "node_idx", "aa_idx"])
        d = d[(d.exp_status == "measured") & d.ddg.notna()]
        x, y = d.ddg.values, d.exp_ddg.values
        rho = spearmanr(x, y).correlation
        r, p = pearsonr(x, y)
        ax.scatter(x, y, s=18, alpha=0.5, color="#1f77b4" if m == "esm_reg" else "#7f7f7f",
                   edgecolor="none")
        lo = min(x.min(), y.min()) - 0.5
        hi = max(x.max(), y.max()) + 0.5
        ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1, label="y=x")
        mfit, bfit = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, mfit * xs + bfit, "r-", lw=1.8, label="fit")
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.axvline(0, color="gray", lw=0.5, ls=":")
        ax.set_title(f"{title}\nrho={rho:+.3f}  r={r:+.3f}  n={len(d)}", fontsize=12)
        ax.set_xlabel("predicted ΔΔG  [kcal/mol]", fontsize=11)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
    axes[0].set_ylabel("experimental SKEMPI ΔΔG = RT·ln(Kd_mut/Kd_wt)  [kcal/mol]", fontsize=11)
    fig.suptitle("SKEMPI AB/AG leak-free benchmark (643 single-point) — experimental vs predicted",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[scatter] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
