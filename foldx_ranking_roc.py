#!/usr/bin/env python3
"""Pairwise ranking ROC: can FoldX-predicted WT binding dG order two complexes by
their experimental SAbDab Kd?

Universe = the deduplicated affinity complexes in affinity_cluster_map.csv (same
population as the by-cluster figure) joined with FoldX WT dG (results/<cid>/foldx/wt_bind.json).
Pairs    = every unordered pair whose Kd differ by >=10x (max/min >= 10).
Truth    = the lower-Kd complex is the tighter binder.
FoldX    = predicts the lower (more negative) dG complex is the tighter binder.

ROC is built over directed pairs (both orientations of each unordered pair), so the
two classes are balanced and AUC == pairwise ranking accuracy (concordance).

  srun -p h100 --qos=cssb_h100 -c 2 --mem=8G \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u foldx_ranking_roc.py --out figures/foldx_ranking_roc.png
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import config as C

RATIO = 10.0


def affinity_by_HLpdb() -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    with open(C.FOLDX / "data" / "summary.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = (r["pdb"], r["Hchain"], r["Lchain"])
            if key in out:
                continue
            try:
                kd = float((r.get("affinity") or "").strip())
            except (TypeError, ValueError):
                continue
            if kd > 0:
                out[key] = kd
    return out


def cid_to_HLpdb() -> dict[str, tuple[str, str, str]]:
    out = {}
    with open(C.FOLDX / "data" / "selected_complexes.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["complex_id"]] = (r["pdb"], r["Hchain"], r["Lchain"])
    return out


def foldx_dg(cid: str):
    p = C.FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def roc(scores: np.ndarray, labels: np.ndarray):
    """Return (fpr, tpr, auc). labels in {0,1}."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    P, N = int(y.sum()), int((1 - y).sum())
    fpr, tpr = [0.0], [0.0]
    tp = fp = 0
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:        # consume ties together
            if y[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        tpr.append(tp / P); fpr.append(fp / N)
        i = j
    fpr, tpr = np.array(fpr), np.array(tpr)
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(trap(tpr, fpr))
    return fpr, tpr, auc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_ranking_roc.png")
    a = ap.parse_args()

    pts = []  # (cid, kd, dg)
    with open(C.FOLDX / "data" / "affinity_cluster_map.csv", newline="") as f:
        for r in csv.DictReader(f):
            dg = foldx_dg(r["complex_id"])
            if dg is None:
                continue
            pts.append((r["complex_id"], float(r["affinity_M"]), dg))
    print(f"[roc] dedup affinity complexes with FoldX dG: {len(pts)}", flush=True)

    kd = np.array([p[1] for p in pts])
    dg = np.array([p[2] for p in pts])

    scores, labels = [], []
    n_pairs = n_correct = n_tie = 0
    for i, j in combinations(range(len(pts)), 2):
        hi, lo = (kd[i], kd[j]) if kd[i] >= kd[j] else (kd[j], kd[i])
        if hi / lo < RATIO:
            continue
        n_pairs += 1
        # truth: tighter = lower Kd. FoldX vote for "i tighter" = dg[j]-dg[i] (i lower dg -> >0)
        # directed (i,j)
        scores.append(dg[j] - dg[i]); labels.append(1 if kd[i] < kd[j] else 0)
        # directed (j,i)
        scores.append(dg[i] - dg[j]); labels.append(1 if kd[j] < kd[i] else 0)
        # accuracy bookkeeping on the unordered pair
        d_dg = dg[i] - dg[j]
        if d_dg == 0:
            n_tie += 1
        elif (kd[i] < kd[j]) == (dg[i] < dg[j]):
            n_correct += 1
    scores = np.array(scores); labels = np.array(labels)

    acc = (n_correct + 0.5 * n_tie) / max(n_pairs, 1)
    fpr, tpr, auc = roc(scores, labels)
    print(f"[roc] pairs with >=10x Kd diff: {n_pairs}", flush=True)
    print(f"[roc] correctly ordered: {n_correct}  ties: {n_tie}  "
          f"ranking accuracy: {acc:.4f}", flush=True)
    print(f"[roc] AUC: {auc:.4f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    ax.plot(fpr, tpr, color="#c1272d", lw=2.2,
            label=f"FoldX dG  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="random (AUC=0.5)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("FoldX dG pairwise ranking of SAbDab Kd\n"
                 f"{len(pts)} complexes, {n_pairs} pairs (≥10x Kd diff), "
                 f"acc={acc:.3f}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[roc] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
