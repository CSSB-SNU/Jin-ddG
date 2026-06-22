#!/usr/bin/env python3
"""Overlay the experimental ddG distributions of the DMS and SKEMPI benchmark sets as
normalized (fraction-per-bin) histograms on one plot, for direct shape comparison.

DMS ddG  = -RT ln(relative_affinity)   (measured rows, bench/lib/rows)
SKEMPI ddG = RT ln(Kd_mut/Kd_wt)        (measured rows, bench/skempi/rows.csv)
Both: higher = destabilizing, kcal/mol. Each histogram is normalized so its bars sum to 1
(a "ratio" histogram), making the two comparable despite very different sample sizes.

  python -m bench.ddg_dist_compare --out bench/summary/ddg_dist_dms_vs_skempi.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bench.lib.rows import build_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/summary/ddg_dist_dms_vs_skempi.png")
    ap.add_argument("--lo", type=float, default=-4.0)
    ap.add_argument("--hi", type=float, default=8.0)
    ap.add_argument("--bin", type=float, default=0.4)
    a = ap.parse_args()

    dms = build_rows()
    dms = dms[(dms.exp_status == "measured") & dms.exp_ddg.notna()].exp_ddg.values
    sk = pd.read_csv("bench/skempi/rows.csv")
    sk = sk[(sk.exp_status == "measured") & sk.exp_ddg.notna()].exp_ddg.values

    bins = np.arange(a.lo, a.hi + a.bin, a.bin)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for vals, color, label in [
        (dms, "#1f77b4", f"DMS (antibody affinity)  n={len(dms)}  "
                         f"mean={dms.mean():+.2f} sd={dms.std():.2f}"),
        (sk, "#d62728", f"SKEMPI AB/AG (leak-free)  n={len(sk)}  "
                        f"mean={sk.mean():+.2f} sd={sk.std():.2f}")]:
        w = np.ones_like(vals) / len(vals)            # -> bars sum to 1 (fraction per bin)
        ax.hist(vals, bins=bins, weights=w, alpha=0.5, color=color, label=label,
                edgecolor="white", linewidth=0.3)
        ax.hist(vals, bins=bins, weights=w, histtype="step", color=color, linewidth=1.6)
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("experimental ΔΔG  [kcal/mol]   (higher = destabilizing)", fontsize=11)
    ax.set_ylabel("fraction of mutations (per bin)", fontsize=11)
    ax.set_title("ΔΔG distribution: DMS vs SKEMPI AB/AG (normalized ratio histogram)",
                 fontsize=12)
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[ddg-dist] DMS n={len(dms)} (mean {dms.mean():+.2f}), "
          f"SKEMPI n={len(sk)} (mean {sk.mean():+.2f}) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
