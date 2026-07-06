#!/usr/bin/env python3
"""Per-target ddG scatter WITH non-binding variants + binding/non-binding ROC-AUROC, from the OOF at e*.

Two analyses over the leak-free held-out OOF (train_epistasis.py --oof-epochs; e* from *_oof_summary.json):

1) RAW ddG scatter (x = pred ΔΔG = A+ε, y = experimental ΔΔG), per-target + pooled, colored by n_mut.
   NON-BINDING variants (binding==0, censored experimental ΔΔG) are drawn in a band ABOVE all binders
   on the experimental axis (triangles), so they read as "worse-than-everything / non-binding".

2) Binding-vs-non-binding classification ROC + AUROC per target: positive class = NON-BINDING,
   score = predicted ΔΔG (higher ⇒ more likely non-binding). The head score (pred = A+ε) is compared
   with the additive baseline A. Targets lacking either class are skipped.

Figures -> figures/best_v2/epistasis/w_nonbind/.

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u analyze_epistasis_binding.py --prefix epi_set_f
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

FIG_DIR = C.HERE / "figures" / "best_v2" / "epistasis" / "w_nonbind"


def auroc(score, pos):
    """P(score[pos] > score[neg]); pos = boolean non-binding. NaN if a class is empty."""
    npos = int(pos.sum()); nneg = int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(score)                       # ascending: higher score -> higher rank
    return (r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def roc_curve(score, pos):
    o = np.argsort(-score)                     # high score first
    y = pos[o].astype(float)
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    fpr = np.concatenate([[0.0], fp / max(N, 1)])
    tpr = np.concatenate([[0.0], tp / max(P, 1)])
    return fpr, tpr


def gather(prefix, k, estar):
    ab, nmut, binding, A, exp, pred = [], [], [], [], [], []
    for f in range(k):
        d = json.loads((C.RUNS_DIR / f"{prefix}{f}" / "oof_by_epoch.json").read_text())
        m = d["meta"]; pe = d["pred_by_epoch"][estar]
        ab += m["ab"]; nmut += m["n_mut"]; binding += m["binding"]; A += m["A"]; exp += m["exp"]; pred += list(pe)
    return (np.array(ab), np.array(nmut, int), np.array(binding, int),
            np.array(A, float), np.array(exp, float), np.array(pred, float))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--min-class", type=int, default=5, help="min per-class count to compute a target's ROC")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = a.prefix.rstrip("_")
    estar = a.epoch if a.epoch is not None else \
        int(json.loads((C.RUNS_DIR / f"{tag}_oof_summary.json").read_text())["estar"])
    ab, nmut, binding, A, exp, pred = gather(a.prefix, a.k, estar)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    abs_all = sorted(set(ab.tolist()))
    vmin, vmax = int(nmut.min()), int(max(nmut.min() + 1, np.percentile(nmut, 98)))

    # ================= 1) RAW ddG scatter with non-binding on top =================
    def scatter_panel(ax, mask):
        mb = mask & (binding == 1); nb = mask & (binding == 0)
        if mb.sum():
            ymax, ymin = exp[mb].max(), exp[mb].min()
        else:
            ymax, ymin = 1.0, 0.0
        rng = max(ymax - ymin, 1.0)
        band = ymax + 0.12 * rng                    # non-binding band ABOVE all binders
        sc = ax.scatter(pred[mb], exp[mb], c=nmut[mb], cmap="viridis", vmin=vmin, vmax=vmax,
                        s=14, alpha=0.55, marker="o")
        if nb.sum():
            rngen = np.random.default_rng(0)
            yb = band + rngen.uniform(-0.03, 0.03, int(nb.sum())) * rng
            ax.scatter(pred[nb], yb, c=nmut[nb], cmap="viridis", vmin=vmin, vmax=vmax,
                       s=26, alpha=0.75, marker="^", edgecolors="k", linewidths=0.3)
            ax.axhline(band - 0.06 * rng, color="crimson", ls="--", lw=0.8)
            ax.text(0.02, 0.97, f"△ non-binding (n={int(nb.sum())})", transform=ax.transAxes,
                    fontsize=8, va="top", color="crimson")
        lo = min(pred[mask].min(), ymin); hi = max(pred[mask].max(), band)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.4)
        return sc

    # pooled
    fig, axp = plt.subplots(figsize=(6.6, 5.6))
    sc = scatter_panel(axp, np.ones(len(ab), bool))
    axp.set_xlabel("pred ΔΔG = A + ε  (e*=%d)" % estar); axp.set_ylabel("experimental ΔΔG")
    axp.set_title(f"{tag} pooled ddG (binders + non-binding on top)")
    cb = fig.colorbar(sc, ax=axp); cb.set_label("n_mut (#point mutations)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_raw_pooled_nonbind_e{estar}.png", dpi=140); plt.close(fig)

    # per-target
    nA = len(abs_all); ncol = 3; nrow = max(1, (nA + ncol - 1) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.8 * nrow), squeeze=False); axes = axes.ravel()
    sc = None
    for j, q in enumerate(abs_all):
        m = ab == q; sc = scatter_panel(axes[j], m)
        nb = int((m & (binding == 0)).sum()); bd = int((m & (binding == 1)).sum())
        axes[j].set_title(f"{q.split('_',1)[-1][:22]}  (bind {bd}, non {nb})", fontsize=9)
        axes[j].set_xlabel("pred ΔΔG"); axes[j].set_ylabel("exp ΔΔG")
    for j in range(nA, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{tag} per-target ddG with non-binding on top (e*={estar}, color=n_mut)", y=1.002, fontsize=11)
    fig.tight_layout()
    if sc is not None:
        cb = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, pad=0.02); cb.set_label("n_mut")
    fig.savefig(FIG_DIR / f"{tag}_raw_perab_nonbind_e{estar}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # ================= 2) binding vs non-binding ROC / AUROC =================
    print(f"\n[roc] {tag} e*={estar}  (positive = NON-BINDING; score = pred ΔΔG; additive A for comparison)")
    print(f"{'target':26s}{'bind':>6}{'non':>6}{'AUROC_pred':>12}{'AUROC_add':>11}")
    roc_rows = {}
    for q in abs_all:
        m = ab == q; pos = (binding[m] == 0)
        nb, bd = int(pos.sum()), int((~pos).sum())
        if nb < a.min_class or bd < a.min_class:
            print(f"{q.split('_',1)[-1][:26]:26s}{bd:>6}{nb:>6}{'--':>12}{'--':>11}  (skip)")
            continue
        au_p = auroc(pred[m], pos); au_a = auroc(A[m], pos)
        roc_rows[q] = {"n_bind": bd, "n_non": nb, "auroc_pred": au_p, "auroc_add": au_a,
                       "roc_pred": roc_curve(pred[m], pos), "roc_add": roc_curve(A[m], pos)}
        print(f"{q.split('_',1)[-1][:26]:26s}{bd:>6}{nb:>6}{au_p:>12.3f}{au_a:>11.3f}")
    # pooled
    posP = (binding == 0)
    au_pP, au_aP = auroc(pred, posP), auroc(A, posP)
    print(f"{'POOLED':26s}{int((~posP).sum()):>6}{int(posP.sum()):>6}{au_pP:>12.3f}{au_aP:>11.3f}")
    if roc_rows:
        mp = float(np.mean([r['auroc_pred'] for r in roc_rows.values()]))
        ma = float(np.mean([r['auroc_add'] for r in roc_rows.values()]))
        print(f"{'MEAN(per-target)':26s}{'':>6}{'':>6}{mp:>12.3f}{ma:>11.3f}")

    # ROC grid
    keys = list(roc_rows)
    nR = len(keys); ncol = 3; nrow = max(1, (nR + ncol - 1) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.6 * nrow), squeeze=False); axes = axes.ravel()
    for j, q in enumerate(keys):
        r = roc_rows[q]; ax = axes[j]
        ax.plot(*r["roc_pred"], color="C0", lw=1.6, label=f"pred (AUROC {r['auroc_pred']:.2f})")
        ax.plot(*r["roc_add"], color="C1", lw=1.2, ls="--", label=f"additive (AUROC {r['auroc_add']:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"{q.split('_',1)[-1][:22]}  (b{r['n_bind']}/n{r['n_non']})", fontsize=9)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=7, loc="lower right")
    for j in range(nR, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{tag} binding-vs-nonbinding ROC per target (e*={estar}, positive=non-binding)", y=1.002, fontsize=11)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_roc_perab_e{estar}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    summary = {"prefix": tag, "estar": estar,
               "auroc_pooled_pred": au_pP, "auroc_pooled_add": au_aP,
               "per_target": {q: {k: v for k, v in r.items() if k in ("n_bind", "n_non", "auroc_pred", "auroc_add")}
                              for q, r in roc_rows.items()}}
    (C.RUNS_DIR / f"{tag}_binding_roc_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[w_nonbind] wrote figures -> {FIG_DIR}/{tag}_raw_perab_nonbind_e{estar}.png, "
          f"{tag}_roc_perab_e{estar}.png (+ pooled scatter); summary -> {tag}_binding_roc_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
