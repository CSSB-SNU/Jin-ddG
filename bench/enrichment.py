#!/usr/bin/env python3
"""Enrichment of stabilizing DMS mutations (exp_ddg < THRESH, default -0.5) under model-guided filtering.

Pooled over the WHOLE DMS dataset (all antibodies together, not per-target). For each model we
rank every measured mutation by its predicted ddG (sign-aligned: higher = destabilizing, so the
most promising mutations have the LOWEST predicted ddG), keep the top `r%` ("filtering ratio"),
and report what fraction of the kept set are truly stabilizing (exp_ddg < THRESH).

  x-axis : filtering ratio r in {100, 80, 60, 40, 20, 10, 5}  (% of data retained; 100 = baseline)
  y-axis : fraction of retained mutations with exp_ddg < THRESH (default -0.5)

At r=100 nothing is filtered, so every model sits on the dataset base-rate (shared baseline).
A model that ranks well climbs as r shrinks. All models share one common row set (rows every
model scored) so the baseline is identical across curves.

  srun -p cpu -c 2 --mem=8g python -m bench.enrichment
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# display label + draw order (ours last, on top). esm_reg shows as plain "ours" per request.
LABELS = {"foldx": "FoldX", "proteinmpnn": "ProteinMPNN", "rde_linear": "RDE-linear",
          "ba_cycle": "BA-cycle", "rde_network": "RDE-network", "ba_ddg": "BA-ddG",
          "prompt_ddg": "Prompt-DDG", "esm_reg": "ours"}
PLOT_ORDER = ["foldx", "proteinmpnn", "rde_linear", "ba_cycle", "rde_network", "ba_ddg",
              "prompt_ddg", "esm_reg"]
# shared palette with the violin plot (bench.summarize.COLORS) so figures are consistent
from bench.summarize import COLORS
RATIOS = [100, 80, 60, 40, 20, 10, 5]


def model_cols(df):
    return [c[len("pred_"):] for c in df.columns if c.startswith("pred_")]


def enrichment_curve(pred, exp_ddg, ratios, thresh):
    """pred, exp_ddg: 1D arrays over the common library. Returns {r: fraction<thresh}."""
    order = np.argsort(pred, kind="stable")          # ascending pred ddG = most promising first
    exp_sorted = exp_ddg[order]
    n = len(pred)
    is_good = (exp_sorted < thresh).astype(float)
    out = {}
    for r in ratios:
        k = max(1, int(round(n * r / 100.0)))
        out[r] = float(is_good[:k].mean())
    return out


def plot(curves, base_per_model, n, thresh, path, ef, subtitle):
    """ef=True -> y is enrichment factor (curve / that model's baseline); else raw %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    xs = RATIOS                                       # 100 (left) -> 10 (right): more filtering →
    for i, m in enumerate(PLOT_ORDER):
        if m not in curves:
            continue
        if ef:
            b = base_per_model[m]
            ys = [curves[m][r] / b if b > 0 else float("nan") for r in RATIOS]
        else:
            ys = [100 * curves[m][r] for r in RATIOS]
        ours = (m == "esm_reg")
        ax.plot(xs, ys, marker="D" if ours else "o",
                color=COLORS.get(m, "#888888"),
                markeredgecolor="#333" if ours else "none", markeredgewidth=0.8 if ours else 0,
                lw=3.0 if ours else 1.8, ms=9 if ours else 6,
                zorder=10 if ours else 3, label=LABELS[m])
    if ef:
        ax.axhline(1.0, color="gray", ls="--", lw=1, label="baseline (no enrichment) = 1×")
        ax.set_ylabel(f"enrichment factor for exp_ddg < {thresh:g}  (× over baseline)")
    else:
        b0 = base_per_model.get("esm_reg", float("nan"))
        ax.axhline(100 * b0, color="gray", ls="--", lw=1,
                   label=f"baseline (no filter) = {100*b0:.1f}%")
        ax.set_ylabel(f"% of retained mutations with exp_ddg < {thresh:g} (stabilizing)")
    ax.invert_xaxis()                                 # 100 on the left, 10 on the right
    ax.set_xticks(RATIOS)
    ax.set_xlabel("filtering ratio (% of data retained, ranked by predicted ddG)")
    ax.set_title(f"Enrichment of stabilizing mutations (exp_ddg < {thresh:g})\n{subtitle}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"[enrichment] plot -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bench/predictions.csv")
    ap.add_argument("--thresh", type=float, default=-0.5)
    ap.add_argument("--out-png", default="bench/summary/enrichment_stabilizing.png")
    ap.add_argument("--out-csv", default="bench/summary/enrichment_stabilizing.csv")
    ap.add_argument("--ef", action="store_true",
                    help="plot enrichment FACTOR (curve / baseline) instead of raw %")
    ap.add_argument("--leak-free", action="store_true",
                    help="per-model drop leak-flagged rows (each model gets its own library/baseline)")
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    models = [m for m in PLOT_ORDER if f"pred_{m}" in df.columns]

    meas = df[(df.exp_status == "measured") & df.exp_ddg.notna()].copy()
    print(f"[enrichment] measured rows: {len(meas)}  thresh={a.thresh:g}  "
          f"ef={a.ef}  leak_free={a.leak_free}")

    curves, base_per_model = {}, {}
    if a.leak_free:
        for m in models:
            sub = meas[meas[f"pred_{m}"].notna()]
            sub = sub[sub.get(f"leak_{m}", False) != True]  # noqa: E712
            curves[m] = enrichment_curve(sub[f"pred_{m}"].values, sub.exp_ddg.values,
                                         RATIOS, a.thresh)
            base_per_model[m] = float((sub.exp_ddg < a.thresh).mean())
            print(f"  [{m:12s}] leak-free n={len(sub):5d}  baseline={100*base_per_model[m]:.2f}%")
        n = -1
        subtitle = "pooled DMS, LEAK-FREE (per-model library; supervised drop leaky antigens)"
    else:
        common = meas
        for m in models:
            common = common[common[f"pred_{m}"].notna()]
        n = len(common)
        shared = float((common.exp_ddg < a.thresh).mean())
        n_good = int((common.exp_ddg < a.thresh).sum())
        print(f"[enrichment] common library n={n}; ddg<{a.thresh:g}: {n_good} "
              f"({100*shared:.2f}% shared baseline)")
        for m in models:
            curves[m] = enrichment_curve(common[f"pred_{m}"].values, common.exp_ddg.values,
                                         RATIOS, a.thresh)
            base_per_model[m] = shared
        subtitle = f"pooled over whole DMS dataset, common library n={n}"

    if a.ef:
        tbl = pd.DataFrame({LABELS[m]: [curves[m][r] / base_per_model[m] if base_per_model[m] > 0
                                        else float("nan") for r in RATIOS] for m in models},
                           index=[f"{r}%" for r in RATIOS])
        hdr = f"=== enrichment factor for exp_ddg < {a.thresh:g} (x over baseline) ==="
    else:
        tbl = pd.DataFrame({LABELS[m]: [100 * curves[m][r] for r in RATIOS] for m in models},
                           index=[f"{r}%" for r in RATIOS])
        hdr = f"=== % retained with exp_ddg < {a.thresh:g} (rows=filter ratio) ==="
    tbl.index.name = "filter_ratio"
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    tbl.round(3).to_csv(a.out_csv)
    print("\n" + hdr)
    print(tbl.round(2).to_string())
    plot(curves, base_per_model, n, a.thresh, a.out_png, a.ef, subtitle)
    print(f"[enrichment] table -> {a.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
