#!/usr/bin/env python3
"""Confusion matrix between FoldX dG and SAbDab Kd, each binned into equal-frequency
tertiles -> {-1, 0, +1}.

-1 = strongest binder, +1 = weakest binder (for BOTH axes):
  FoldX dG : lowest (most negative) third -> -1
  SAbDab Kd: lowest Kd third             -> -1
Universe = 438 dedup affinity complexes (affinity_cluster_map.csv) with FoldX WT dG.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FOLDX = Path("/home/psh/FoldX")
MAP = FOLDX / "data" / "affinity_cluster_map.csv"


def foldx_dg(cid: str):
    p = FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def tertile(vals: np.ndarray) -> np.ndarray:
    """Equal-frequency 3-way bin -> 0,1,2 (low->high)."""
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    cat = np.zeros(len(vals), int)
    cat[vals > q1] = 1
    cat[vals > q2] = 2
    return cat, (q1, q2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_sabdab_confusion.png")
    a = ap.parse_args()

    kd, dg = [], []
    with open(MAP, newline="") as f:
        for r in csv.DictReader(f):
            d = foldx_dg(r["complex_id"])
            if d is None:
                continue
            kd.append(float(r["affinity_M"])); dg.append(d)
    kd = np.array(kd); dg = np.array(dg)
    print(f"[cm] complexes: {len(kd)}", flush=True)

    # low value = strong binder = -1 for both axes (dg low = tight; kd low = tight)
    dg_cat, dgq = tertile(dg)      # 0,1,2 (low dg -> 0 -> strongest)
    kd_cat, kdq = tertile(kd)
    labels = [-1, 0, 1]            # 0->-1, 1->0, 2->+1
    print(f"[cm] FoldX dG tertiles (kcal/mol): <{dgq[0]:.2f} | {dgq[0]:.2f}..{dgq[1]:.2f} | >{dgq[1]:.2f}", flush=True)
    print(f"[cm] SAbDab Kd tertiles (M): <{kdq[0]:.2e} | {kdq[0]:.2e}..{kdq[1]:.2e} | >{kdq[1]:.2e}", flush=True)

    # confusion: rows = SAbDab (true), cols = FoldX (pred)
    cm = np.zeros((3, 3), int)
    for t, p in zip(kd_cat, dg_cat):
        cm[t, p] += 1
    diag = int(np.trace(cm))
    print(f"[cm] matrix (rows=SAbDab, cols=FoldX):\n{cm}", flush=True)
    print(f"[cm] exact-agreement (diagonal): {diag}/{len(kd)} = {diag/len(kd):.3f}", flush=True)
    # Spearman of the underlying continuous values for context
    from scipy.stats import spearmanr
    rho = spearmanr(dg, kd).correlation
    print(f"[cm] Spearman(dg, kd) = {rho:+.3f}  (expected +: low dg <-> low kd)", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    tick = ["-1\n(strong)", "0\n(mid)", "+1\n(weak)"]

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
        ax.set_xlabel("FoldX dG tertile"); ax.set_ylabel("SAbDab Kd tertile")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"FoldX dG vs SAbDab Kd — equal-frequency tertile confusion (n={len(kd)})\n"
                 f"exact agreement={diag/len(kd):.3f}, Spearman={rho:+.3f}  "
                 f"(-1=strongest binder, +1=weakest)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[cm] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
