#!/usr/bin/env python3
"""FoldX dG pairwise-ranking AUC as a function of the Kd-difference threshold used to
form pairs, for 4 pair categories (all / same_ag / same_ab / diff_both).

For each threshold T, only pairs with max(Kd)/min(Kd) >= T are kept; AUC is the
directed-pair ranking concordance (signed FoldX dG difference as score). Universe =
the 438 dedup'd affinity complexes (affinity_cluster_map.csv) with FoldX WT dG.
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
THRESHOLDS = [10, 50, 100, 500, 1000]


def foldx_dg(cid: str):
    p = FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def auc_directed(dgdiff: np.ndarray, tighter_i: np.ndarray):
    """AUC of the symmetric directed-pair ROC.
    dgdiff = dg_i - dg_j ; tighter_i = True if i is the tighter binder (kd_i<kd_j).
    Directed (i,j): score=-dgdiff, label=tighter_i ; (j,i): score=+dgdiff, label=~tighter_i."""
    if len(dgdiff) == 0:
        return float("nan")
    scores = np.concatenate([-dgdiff, dgdiff])
    labels = np.concatenate([tighter_i.astype(int), (~tighter_i).astype(int)])
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    P, N = int(y.sum()), int((1 - y).sum())
    if P == 0 or N == 0:
        return float("nan")
    tp = fp = 0
    fpr = [0.0]; tpr = [0.0]
    i, n = 0, len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            if y[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        tpr.append(tp / P); fpr.append(fp / N); i = j
    return float(np.trapezoid(np.array(tpr), np.array(fpr)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_auc_vs_threshold.png")
    a = ap.parse_args()

    comps = []
    with open(MAP, newline="") as f:
        for r in csv.DictReader(f):
            dg = foldx_dg(r["complex_id"])
            if dg is None:
                continue
            ag = set(r["ag_cluster_seqid40"].split(";")) if r["ag_cluster_seqid40"] != "NA" else set()
            comps.append((float(r["affinity_M"]), dg, ag, r["ab_cluster_cdr90"]))
    print(f"[auc-thr] complexes: {len(comps)}", flush=True)

    # precompute every pair once: (ratio, cat, dgdiff, tighter_i)
    ratio, dgd, tight, c_ag, c_ab, c_diff = [], [], [], [], [], []
    for i, j in combinations(range(len(comps)), 2):
        kdi, dgi, agi, abi = comps[i]
        kdj, dgj, agj, abj = comps[j]
        hi, lo = (kdi, kdj) if kdi >= kdj else (kdj, kdi)
        ratio.append(hi / lo)
        dgd.append(dgi - dgj)
        tight.append(kdi < kdj)
        sag = bool(agi & agj); sab = (abi == abj and abi != "NA")
        c_ag.append(sag); c_ab.append(sab); c_diff.append((not sag) and (not sab))
    ratio = np.array(ratio); dgd = np.array(dgd); tight = np.array(tight, bool)
    c_ag = np.array(c_ag, bool); c_ab = np.array(c_ab, bool); c_diff = np.array(c_diff, bool)
    print(f"[auc-thr] total pairs: {len(ratio):,}", flush=True)

    cats = {"all": np.ones(len(ratio), bool), "same_ag": c_ag,
            "same_ab": c_ab, "diff_both": c_diff}
    res = {k: {"auc": [], "acc": [], "n": []} for k in cats}
    for T in THRESHOLDS:
        keep_T = ratio >= T
        for k, mask in cats.items():
            m = keep_T & mask
            n = int(m.sum())
            res[k]["n"].append(n)
            res[k]["auc"].append(auc_directed(dgd[m], tight[m]))
            # sign accuracy: FoldX says i tighter iff dg_i<dg_j (dgdiff<0); truth = tight
            if n:
                dd = dgd[m]; tt = tight[m]
                correct = ((dd < 0) == tt) & (dd != 0)
                acc = (correct.sum() + 0.5 * (dd == 0).sum()) / n
            else:
                acc = float("nan")
            res[k]["acc"].append(acc)
    for k in cats:
        line = "  ".join(f"{T:g}:auc{au:.3f}/acc{ac:.3f}(n{nn})" for T, au, ac, nn
                          in zip(THRESHOLDS, res[k]["auc"], res[k]["acc"], res[k]["n"]))
        print(f"[auc-thr] {k:10s} {line}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"all": "#444444", "same_ag": "#2b8cbe", "same_ab": "#e6550d", "diff_both": "#31a354"}
    labels = {"all": "all pairs", "same_ag": "same antigen cluster",
              "same_ab": "same antibody cluster", "diff_both": "different ag & ab cluster"}
    # per-category vertical offset (in points) for the n annotation, to avoid overlap
    voff = {"all": 9, "diff_both": -14, "same_ag": 9, "same_ab": -14}

    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(10, 6.8))
    thr = np.array(THRESHOLDS)
    for k in ("all", "same_ag", "same_ab", "diff_both"):
        au = np.array(res[k]["auc"]); ac = np.array(res[k]["acc"]); nn = np.array(res[k]["n"])
        ok = nn >= 5                                   # hide where too few pairs
        ax.plot(thr[ok], au[ok], "-o", ms=5, color=colors[k])          # AUC: solid
        ax.plot(thr[ok], ac[ok], "--s", ms=4, color=colors[k], alpha=0.85)  # accuracy: dashed
        for T, a_, n_ in zip(thr[ok], au[ok], nn[ok]):
            ax.annotate(f"n={n_}", (T, a_), color=colors[k], fontsize=7,
                        ha="center", textcoords="offset points", xytext=(0, voff[k]))
    ax.axhline(0.5, ls=":", c="k", alpha=0.5, lw=1)
    ax.set_xlabel("Kd-difference threshold  (fold,  max/min)  — pairs kept only if Kd differ by >= threshold")
    ax.set_ylabel("ranking AUC / accuracy"); ax.set_ylim(0.28, 0.80)
    ax.set_xscale("log")
    ax.set_xticks(THRESHOLDS); ax.set_xticklabels([f"{t:g}" for t in THRESHOLDS])
    ax.minorticks_off()
    ax.set_title("FoldX dG ranking AUC & accuracy vs Kd-difference threshold for pairing\n"
                 "(438 dedup complexes; n = # pairs per category at each threshold)")
    cat_handles = [Line2D([0], [0], color=colors[k], marker="o", lw=2, label=labels[k])
                   for k in ("all", "same_ag", "same_ab", "diff_both")]
    style_handles = [Line2D([0], [0], color="k", ls="-", marker="o", label="AUC"),
                     Line2D([0], [0], color="k", ls="--", marker="s", label="accuracy")]
    leg1 = ax.legend(handles=cat_handles, loc="upper left", fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=style_handles, loc="lower right", fontsize=9, title="line style")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[auc-thr] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
