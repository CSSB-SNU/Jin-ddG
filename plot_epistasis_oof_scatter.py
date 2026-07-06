#!/usr/bin/env python3
"""Scatter plots of the neural epistasis head OOF result at e*, colored by #point-mutations (n_mut).

pred ΔΔG (= additive baseline A + epistasis residual ε, at the combined-OOF-selected epoch e*) vs
experimental ΔΔG, over the leak-free held-out binders. Two views:
  - POOLED  : all antibodies in one panel
  - PER-TARGET : one panel per antibody
Point color = n_mut (number of point mutations in the variant); shared colorbar.

Reads runs/<prefix>{0..k-1}/oof_by_epoch.json (train_epistasis.py --oof-epochs) and the e* from
runs/<prefix rstrip '_'>_oof_summary.json (analyze_epistasis_oof_epochs.py). No retraining.

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u plot_epistasis_oof_scatter.py --prefix epi_set_f
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

FIG_DIR = C.HERE / "figures" / "best" / "epistasis"


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def gather(prefix: str, k: int, estar: int):
    """Return per-binder arrays (ab, pred@e*, exp, n_mut) pooled across the k held-out folds."""
    ab, pred, exp, nmut = [], [], [], []
    for f in range(k):
        d = json.loads((C.RUNS_DIR / f"{prefix}{f}" / "oof_by_epoch.json").read_text())
        m = d["meta"]; pe = d["pred_by_epoch"][estar]
        for i in range(len(m["ab"])):
            if m["binding"][i] != 1:
                continue
            ab.append(m["ab"][i]); pred.append(pe[i]); exp.append(m["exp"][i]); nmut.append(m["n_mut"][i])
    return (np.array(ab), np.array(pred, float), np.array(exp, float), np.array(nmut, int))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="run-dir prefix, e.g. epi_set_f")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epoch", type=int, default=None, help="override e* (default: from *_oof_summary.json)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = a.prefix.rstrip("_")
    estar = a.epoch
    if estar is None:
        estar = int(json.loads((C.RUNS_DIR / f"{tag}_oof_summary.json").read_text())["estar"])
    ab, pred, exp, nmut = gather(a.prefix, a.k, estar)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # shared color scale for n_mut (clip top at the 98th pct so the long multi-mut tail stays readable)
    vmin, vmax = int(nmut.min()), int(max(nmut.min() + 1, np.percentile(nmut, 98)))
    lims = [min(pred.min(), exp.min()), max(pred.max(), exp.max())]
    abs_all = sorted(set(ab.tolist()))
    pooled_rho = _rho(pred, exp)
    avg_rho = float(np.nanmean([_rho(pred[ab == a_], exp[ab == a_]) for a_ in abs_all]))

    # ---- pooled ----  (x = pred, y = experimental)
    fig, axp = plt.subplots(figsize=(6.2, 5.4))
    sc = axp.scatter(pred, exp, c=nmut, cmap="viridis", vmin=vmin, vmax=vmax, s=10, alpha=0.55)
    axp.plot(lims, lims, "k--", lw=1, alpha=0.6)
    axp.set_xlabel("pred ΔΔG = A + ε  (e*=%d)" % estar); axp.set_ylabel("experimental ΔΔG")
    axp.set_title(f"{tag} pooled OOF (binders, n={len(exp)})\navg ρ={avg_rho:.3f}  pooled ρ={pooled_rho:.3f}")
    cb = fig.colorbar(sc, ax=axp); cb.set_label("n_mut (#point mutations)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_pooled_scatter_nmut_e{estar}.png", dpi=140); plt.close(fig)

    # ---- per-target ----
    nA = len(abs_all); ncol = 3; nrow = (nA + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.7 * nrow), squeeze=False)
    axes = axes.ravel()
    sc = None
    for j, a_ in enumerate(abs_all):
        mask = ab == a_
        ax = axes[j]
        sc = ax.scatter(pred[mask], exp[mask], c=nmut[mask], cmap="viridis", vmin=vmin, vmax=vmax, s=14, alpha=0.6)
        lo = min(exp[mask].min(), pred[mask].min()); hi = max(exp[mask].max(), pred[mask].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5)
        ax.set_title(f"{a_.split('_',1)[-1][:24]}\nρ={_rho(pred[mask], exp[mask]):.3f}  n={int(mask.sum())}", fontsize=9)
        ax.set_xlabel("pred ΔΔG"); ax.set_ylabel("exp ΔΔG")
    for j in range(nA, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{tag} per-target OOF @e*={estar}  (color = n_mut)", y=1.002, fontsize=11)
    fig.tight_layout()
    cb = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, pad=0.02); cb.set_label("n_mut (#point mutations)")
    fig.savefig(FIG_DIR / f"{tag}_perab_scatter_nmut_e{estar}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    print(f"[plot] {tag}: e*={estar}  binders={len(exp)}  n_mut range=[{nmut.min()},{nmut.max()}] "
          f"(color clip {vmin}..{vmax})  avg ρ={avg_rho:.3f} pooled ρ={pooled_rho:.3f}", flush=True)
    print(f"[plot] wrote {FIG_DIR}/{tag}_pooled_scatter_nmut_e{estar}.png", flush=True)
    print(f"[plot] wrote {FIG_DIR}/{tag}_perab_scatter_nmut_e{estar}.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
