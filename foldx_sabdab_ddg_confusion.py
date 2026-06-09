#!/usr/bin/env python3
"""Pairwise ddG confusion matrix: FoldX ddG vs experimental (SAbDab) ddG, each binned
into equal-frequency tertiles -> {-1, 0, +1}.

For every unordered complex pair (a,b), canonical orientation a=lower index:
  FoldX ddG = dG_a - dG_b                       (kcal/mol)
  exp   ddG = RT * ln(Kd_a / Kd_b),  RT=0.593   (kcal/mol)
Sign convention: ddG < 0  => a binds tighter than b (both axes consistent).
-1 = a strongly tighter, 0 = similar, +1 = a strongly weaker.
Universe = 438 dedup affinity complexes (affinity_cluster_map.csv) with FoldX WT dG.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

FOLDX = Path("/home/psh/FoldX")
MAP = FOLDX / "data" / "affinity_cluster_map.csv"
RT = 0.593


def foldx_dg(cid: str):
    p = FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def tertile(vals: np.ndarray):
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    cat = np.zeros(len(vals), int)
    cat[vals > q1] = 1
    cat[vals > q2] = 2
    return cat, (q1, q2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_sabdab_ddg_confusion.png")
    a = ap.parse_args()

    kd, dg = [], []
    with open(MAP, newline="") as f:
        for r in csv.DictReader(f):
            d = foldx_dg(r["complex_id"])
            if d is None:
                continue
            kd.append(float(r["affinity_M"])); dg.append(d)
    kd = np.array(kd); dg = np.array(dg)
    lnkd = np.log(kd)
    print(f"[ddg-cm] complexes: {len(kd)}", flush=True)

    fx, ex = [], []
    for i, j in combinations(range(len(kd)), 2):
        fx.append(dg[i] - dg[j])
        ex.append(RT * (lnkd[i] - lnkd[j]))
    fx = np.array(fx); ex = np.array(ex)
    print(f"[ddg-cm] pairs: {len(fx):,}", flush=True)

    fx_cat, fxq = tertile(fx)
    ex_cat, exq = tertile(ex)
    print(f"[ddg-cm] FoldX ddG tertiles (kcal/mol): <{fxq[0]:.2f} | {fxq[0]:.2f}..{fxq[1]:.2f} | >{fxq[1]:.2f}", flush=True)
    print(f"[ddg-cm] exp   ddG tertiles (kcal/mol): <{exq[0]:.2f} | {exq[0]:.2f}..{exq[1]:.2f} | >{exq[1]:.2f}", flush=True)

    cm = np.zeros((3, 3), int)
    for t, p in zip(ex_cat, fx_cat):
        cm[t, p] += 1
    diag = int(np.trace(cm))
    off2 = int(cm[0, 2] + cm[2, 0])      # full sign-flip (strong<->strong opposite)
    print(f"[ddg-cm] matrix (rows=exp, cols=FoldX):\n{cm}", flush=True)
    print(f"[ddg-cm] exact agreement: {diag}/{len(fx)} = {diag/len(fx):.3f}", flush=True)
    print(f"[ddg-cm] opposite-extreme (-1<->+1): {off2} = {off2/len(fx):.3f}", flush=True)
    from scipy.stats import spearmanr
    rho = spearmanr(fx, ex).correlation
    print(f"[ddg-cm] Spearman(FoldX ddG, exp ddG) = {rho:+.3f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    tick = ["-1\n(a tighter)", "0\n(similar)", "+1\n(a weaker)"]
    for ax, mat, title, fmt in (
        (axes[0], cm, "counts", "d"),
        (axes[1], cm / cm.sum(1, keepdims=True), "row-normalized (recall)", ".2f"),
    ):
        im = ax.imshow(mat, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if v >= mat.max() * 0.6 else "black", fontsize=12)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(tick)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(tick)
        ax.set_xlabel("FoldX ddG tertile"); ax.set_ylabel("experimental (SAbDab) ddG tertile")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"FoldX ddG vs experimental ddG — equal-frequency tertile confusion "
                 f"({len(fx):,} pairs from {len(kd)} complexes)\n"
                 f"exact agreement={diag/len(fx):.3f}, opposite-extreme={off2/len(fx):.3f}, "
                 f"Spearman={rho:+.3f}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[ddg-cm] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
