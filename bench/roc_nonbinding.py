#!/usr/bin/env python3
"""ROC curve + AUROC bar for the non-binding vs binding classification task on the DMS set.

Task: per mutation, can a model's predicted ΔΔG flag a *binding-killer*?
  positive = non_binding rows (mutation abolishes binding; no finite ΔΔG)
  negative = binding rows     (exp_status == "measured"; has a finite ΔΔG)
  score    = pred_<model>  (higher = more destabilizing -> more likely non-binding)

Honest/leak-free: for supervised SKEMPI models we keep only rows where leak_<model> != True
(esm_reg is OOF so already leak-free; unsupervised models have leak=False everywhere).

  python -m bench.roc_nonbinding --pred bench/predictions.csv --outdir bench/summary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from bench.summarize import COLORS, LABELS, PLOT_ORDER, model_cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bench/predictions.csv")
    ap.add_argument("--outdir", default="bench/summary")
    ap.add_argument("--tag", default="", help="filename suffix, e.g. _pred for predicted struct")
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [m for m in PLOT_ORDER if m in model_cols(df)]
    curves = {}
    for m in present:
        p = df[f"pred_{m}"]
        leak = df.get(f"leak_{m}", pd.Series(False, index=df.index)) == True  # noqa: E712
        d = df[p.notna() & ~leak].copy()
        d["score"] = d[f"pred_{m}"]
        pos = d[d.exp_status == "non_binding"]
        neg = d[d.exp_status == "measured"]
        if len(pos) < 5 or len(neg) < 5:
            continue
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        s = np.r_[pos.score.values, neg.score.values]
        fpr, tpr, _ = roc_curve(y, s)
        curves[m] = (fpr, tpr, roc_auc_score(y, s), len(pos), len(neg))

    order = sorted(curves, key=lambda m: curves[m][2], reverse=True)

    # ---- Figure 1: ROC overlay ----
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for m in order:
        fpr, tpr, auc, npos, nneg = curves[m]
        ours = (m == "esm_reg")
        ax.plot(fpr, tpr, color=COLORS.get(m, "#888"), lw=3.0 if ours else 1.8,
                alpha=0.95 if ours else 0.85, zorder=5 if ours else 3,
                label=f"{LABELS.get(m, m)}  (AUROC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1.0, zorder=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate", fontsize=12)
    ax.set_ylabel("True positive rate", fontsize=12)
    npos = curves[order[0]][3]
    ax.set_title(f"Non-binding vs binding ROC (DMS{a.tag})\n"
                 f"positive = non-binding, negative = binding (measured)", fontsize=12)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    fig.tight_layout()
    out1 = Path(a.outdir) / f"roc_nonbinding{a.tag}.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    print(f"[roc] -> {out1}")

    # ---- Figure 2: AUROC bar ----
    fig2, ax2 = plt.subplots(figsize=(1.0 * len(order) + 2.0, 5.2))
    aucs = [curves[m][2] for m in order]
    cols = [COLORS.get(m, "#888") for m in order]
    bars = ax2.bar(range(len(order)), aucs, color=cols,
                   edgecolor=["#222" if m == "esm_reg" else "gray" for m in order],
                   linewidth=[2.0 if m == "esm_reg" else 0.8 for m in order])
    for i, (m, v) in enumerate(zip(order, aucs)):
        ax2.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold" if m == "esm_reg" else "normal")
    ax2.axhline(0.5, color="gray", ls="--", lw=1.0)
    ax2.set_ylim(0.45, min(1.0, max(aucs) + 0.06))
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels([LABELS.get(m, m) for m in order], rotation=30, ha="right", fontsize=10)
    for i, m in enumerate(order):
        if m == "esm_reg":
            ax2.get_xticklabels()[i].set_fontweight("bold")
    ax2.set_ylabel("AUROC (non-binding vs binding)", fontsize=12)
    ax2.set_title(f"Binding-killer detection AUROC (DMS{a.tag})", fontsize=12)
    fig2.tight_layout()
    out2 = Path(a.outdir) / f"auroc_nonbinding{a.tag}.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    print(f"[roc] -> {out2}")

    print("\nmodel            AUROC   n_pos  n_neg")
    for m in order:
        fpr, tpr, auc, npos, nneg = curves[m]
        print(f"{LABELS.get(m, m):14s}  {auc:.3f}   {npos:5d}  {nneg:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
