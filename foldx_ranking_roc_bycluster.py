#!/usr/bin/env python3
"""FoldX dG pairwise-ranking ROC, split by the cluster relationship of each pair.

Universe = affinity_cluster_map.csv (439 dedup'd affinity complexes) joined with the
FoldX WT dG (results/<cid>/foldx/wt_bind.json). Pairs = Kd ratio >= 10x. Three subsets:
  same_ag   : the two complexes share a 40% antigen cluster
  same_ab   : the two complexes share a CDR-90 antibody cluster
  diff_both : different antigen cluster AND different antibody cluster
For each subset a ROC is built over directed pairs (balanced; AUC == ranking concordance
using the signed FoldX dG difference as score).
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
RATIO = 10.0


def foldx_dg(cid: str):
    p = FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def roc(scores: np.ndarray, labels: np.ndarray):
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    P, N = int(y.sum()), int((1 - y).sum())
    if P == 0 or N == 0:
        return np.array([0, 1.0]), np.array([0, 1.0]), float("nan")
    fpr, tpr = [0.0], [0.0]
    tp = fp = 0
    i, n = 0, len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            if y[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        tpr.append(tp / P); fpr.append(fp / N)
        i = j
    fpr, tpr = np.array(fpr), np.array(tpr)
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return fpr, tpr, float(trap(tpr, fpr))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_ranking_roc_bycluster.png")
    a = ap.parse_args()

    comps = []  # (cid, kd, dg, ag_set, ab)
    n_nodg = 0
    with open(MAP, newline="") as f:
        for r in csv.DictReader(f):
            dg = foldx_dg(r["complex_id"])
            if dg is None:
                n_nodg += 1
                continue
            ag = set(r["ag_cluster_seqid40"].split(";")) if r["ag_cluster_seqid40"] != "NA" else set()
            comps.append((r["complex_id"], float(r["affinity_M"]), dg, ag, r["ab_cluster_cdr90"]))
    print(f"[roc] complexes with cluster info + FoldX dG: {len(comps)} (no dG: {n_nodg})", flush=True)

    subsets = {"all": ([], []), "same_ag": ([], []), "same_ab": ([], []), "diff_both": ([], [])}
    stat = {k: {"pairs": 0, "correct": 0, "tie": 0} for k in subsets}

    for i, j in combinations(range(len(comps)), 2):
        _, kdi, dgi, agi, abi = comps[i]
        _, kdj, dgj, agj, abj = comps[j]
        hi, lo = (kdi, kdj) if kdi >= kdj else (kdj, kdi)
        if hi / lo < RATIO:
            continue
        same_ag = bool(agi & agj)
        same_ab = (abi == abj and abi != "NA")
        targets = ["all"]
        if same_ag:
            targets.append("same_ag")
        if same_ab:
            targets.append("same_ab")
        if (not same_ag) and (not same_ab):
            targets.append("diff_both")
        for key in targets:
            sc, lb = subsets[key]
            sc.append(dgj - dgi); lb.append(1 if kdi < kdj else 0)
            sc.append(dgi - dgj); lb.append(1 if kdj < kdi else 0)
            st = stat[key]; st["pairs"] += 1
            if dgi == dgj:
                st["tie"] += 1
            elif (kdi < kdj) == (dgi < dgj):
                st["correct"] += 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"all": "#444444", "same_ag": "#2b8cbe", "same_ab": "#e6550d", "diff_both": "#31a354"}
    titles = {"all": "all pairs",
              "same_ag": "same antigen cluster",
              "same_ab": "same antibody cluster",
              "diff_both": "different ag & ab cluster"}

    fig, ax = plt.subplots(figsize=(7.0, 6.8))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    for key in ("all", "same_ag", "same_ab", "diff_both"):
        sc, lb = subsets[key]
        st = stat[key]
        acc = (st["correct"] + 0.5 * st["tie"]) / max(st["pairs"], 1)
        fpr, tpr, auc = roc(np.array(sc), np.array(lb))
        ax.plot(fpr, tpr, color=colors[key], lw=2.2,
                label=f"{titles[key]}: AUC={auc:.3f}, acc={acc:.3f} (n={st['pairs']})")
        print(f"[roc] {key:10s} pairs={st['pairs']:6d}  acc={acc:.4f}  AUC={auc:.4f}", flush=True)

    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("FoldX dG pairwise ranking of SAbDab Kd, by pair cluster relationship\n"
                 "(≥10x Kd difference)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3); ax.set_aspect("equal")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[roc] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
