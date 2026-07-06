#!/usr/bin/env python3
"""Simple-ADDITIVE baseline ddG scatter (no epistasis head): x = A = Σ model-predicted single ΔΔG,
y = experimental ΔΔG, colored by n_mut. Pooled + per-target, leak-free held-out binders.

A is the frozen default model's additive baseline (Σ grid[node,mt]); it is head-independent and
epoch-independent, so this is read from any oof_by_epoch.json meta (default: epi_set_f).

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u plot_additive_scatter.py \
      --prefix epi_set_f --outdir /home/psh/MetaLearning/figures/best_v2/epistasis/pred_add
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


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def gather(prefix, k):
    """binder-only (ab, A, exp, n_mut) pooled across folds; A = additive baseline (head-independent)."""
    ab, A, exp, nmut = [], [], [], []
    for f in range(k):
        d = json.loads((C.RUNS_DIR / f"{prefix}{f}" / "oof_by_epoch.json").read_text())
        m = d["meta"]
        for i in range(len(m["ab"])):
            if m["binding"][i] != 1:
                continue
            ab.append(m["ab"][i]); A.append(m["A"][i]); exp.append(m["exp"][i]); nmut.append(m["n_mut"][i])
    return np.array(ab), np.array(A, float), np.array(exp, float), np.array(nmut, int)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="epi_set_f", help="any run prefix with oof_by_epoch.json (A is head-independent)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--outdir", default=str(C.HERE / "figures" / "best_v2" / "epistasis" / "pred_add"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ab, A, exp, nmut = gather(a.prefix, a.k)
    vmin, vmax = int(nmut.min()), int(max(nmut.min() + 1, np.percentile(nmut, 98)))
    lims = [min(A.min(), exp.min()), max(A.max(), exp.max())]
    abs_all = sorted(set(ab.tolist()))
    pooled_rho = _rho(A, exp)
    avg_rho = float(np.nanmean([_rho(A[ab == q], exp[ab == q]) for q in abs_all]))

    # ---- pooled ----  (x = additive A, y = experimental)
    fig, axp = plt.subplots(figsize=(6.2, 5.4))
    sc = axp.scatter(A, exp, c=nmut, cmap="viridis", vmin=vmin, vmax=vmax, s=10, alpha=0.55)
    axp.plot(lims, lims, "k--", lw=1, alpha=0.6)
    axp.set_xlabel("additive ΔΔG = Σ predicted single ΔΔG  (A)"); axp.set_ylabel("experimental ΔΔG")
    axp.set_title(f"simple-additive baseline pooled OOF (binders, n={len(exp)})\n"
                  f"avg ρ={avg_rho:.3f}  pooled ρ={pooled_rho:.3f}")
    cb = fig.colorbar(sc, ax=axp); cb.set_label("n_mut (#point mutations)")
    fig.tight_layout(); fig.savefig(out / "additive_pooled_scatter_nmut.png", dpi=140); plt.close(fig)

    # ---- per-target ----
    nA = len(abs_all); ncol = 3; nrow = max(1, (nA + ncol - 1) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.7 * nrow), squeeze=False); axes = axes.ravel()
    sc = None
    for j, q in enumerate(abs_all):
        m = ab == q; ax = axes[j]
        sc = ax.scatter(A[m], exp[m], c=nmut[m], cmap="viridis", vmin=vmin, vmax=vmax, s=14, alpha=0.6)
        lo = min(A[m].min(), exp[m].min()); hi = max(A[m].max(), exp[m].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5)
        ax.set_title(f"{q.split('_',1)[-1][:24]}\nρ={_rho(A[m], exp[m]):.3f}  n={int(m.sum())}", fontsize=9)
        ax.set_xlabel("additive ΔΔG (A)"); ax.set_ylabel("exp ΔΔG")
    for j in range(nA, len(axes)):
        axes[j].axis("off")
    fig.suptitle("simple-additive baseline per-target OOF (color = n_mut)", y=1.002, fontsize=11)
    fig.tight_layout()
    if sc is not None:
        cb = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, pad=0.02); cb.set_label("n_mut")
    fig.savefig(out / "additive_perab_scatter_nmut.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    print(f"[additive] binders={len(exp)}  avg ρ={avg_rho:.3f}  pooled ρ={pooled_rho:.3f}", flush=True)
    print(f"[additive] wrote {out}/additive_pooled_scatter_nmut.png + additive_perab_scatter_nmut.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
