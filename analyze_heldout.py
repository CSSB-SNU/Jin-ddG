#!/usr/bin/env python3
"""Summarize the held-out CV folds (cluster + sample distribution) for ddG and dG.

Uses the SAME antigen-cluster grouped K-fold as train.py (group_kfold_by_cluster on
ag_cluster), so the per-fold breakdown matches what the runs hold out.
  pixi run python analyze_heldout.py [--folds 5]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import config as C
from eval_dms import load_dms_labels
from train import group_kfold_by_cluster


def kd_bin(kd_M: float) -> str:
    if kd_M < 0.9e-9:
        return "strong(<0.9nM)"
    if kd_M < 12e-9:
        return "mid(0.9-12nM)"
    return "weak(>12nM)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    K = a.folds

    # ---- dG (affinity) held-out ----
    aff = json.loads(C.DG_VAL_AFFINITY_JSON.read_text())     # cid -> {kd_M, ag_cluster, ab_cluster}
    cid2ag = {c: v["ag_cluster"] for c, v in aff.items()}
    fold = group_kfold_by_cluster(cid2ag, K)

    print("=" * 78)
    print(f"dG (affinity) held-out — {len(aff)} complexes, "
          f"{len(set(cid2ag.values()))} antigen-40 clusters, "
          f"{len({(v['ab_cluster'], v['ag_cluster']) for v in aff.values()})} (ab,ag) groups")
    # antigen-cluster size distribution (complexes per antigen cluster)
    agsize = Counter(cid2ag.values())
    sizehist = Counter(agsize.values())
    print("  antigen-cluster size histogram {cluster_size: n_clusters}: "
          f"{dict(sorted(sizehist.items()))}  (max cluster = "
          f"{max(agsize.values())} complexes)")
    print(f"  {'fold':>4} {'cplx':>5} {'ag_clu':>7} {'abag_grp':>8}   "
          f"{'strong':>7} {'mid':>5} {'weak':>5}")
    for f in range(K):
        cs = [c for c in aff if fold[c] == f]
        ags = {cid2ag[c] for c in cs}
        grps = {(aff[c]["ab_cluster"], aff[c]["ag_cluster"]) for c in cs}
        b = Counter(kd_bin(aff[c]["kd_M"]) for c in cs)
        print(f"  {f:>4} {len(cs):>5} {len(ags):>7} {len(grps):>8}   "
              f"{b['strong(<0.9nM)']:>7} {b['mid(0.9-12nM)']:>5} {b['weak(>12nM)']:>5}")
    # cross-fold antigen-cluster overlap check (must be 0 -> antigen-disjoint)
    ag_by_fold = {f: {cid2ag[c] for c in aff if fold[c] == f} for f in range(K)}
    overlap = sum(len(ag_by_fold[i] & ag_by_fold[j])
                  for i in range(K) for j in range(i + 1, K))
    print(f"  antigen clusters shared across any two folds: {overlap}  "
          f"(0 = fully antigen-disjoint)")

    # ---- ddG (DMS) held-out ----
    by_cid = load_dms_labels() if C.DMS_LABELS_JSON.exists() else {}
    dms_ag = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    val_cids = json.loads(C.SPLIT_JSON.read_text()).get("val", [])
    labeled = [c for c in val_cids if by_cid.get(c)]
    cid2ag_dms = {c: dms_ag.get(c, f"local:{c}") for c in labeled}
    dfold = group_kfold_by_cluster(cid2ag_dms, K)
    cid2ab = {v: k for k, v in C.dms_antibody_cids().items()}   # cid -> antibody dir
    print("=" * 78)
    print(f"ddG (DMS) held-out — {len(labeled)} complexes, "
          f"{len(set(cid2ag_dms.values()))} antigen clusters")
    for f in range(K):
        cs = sorted(c for c in labeled if dfold[c] == f)
        tgts = sorted({C.DMS_TARGET.get(cid2ab.get(c, ''), '?') for c in cs})
        print(f"  fold {f}: n={len(cs)}  targets={tgts}")
        for c in cs:
            ab = cid2ab.get(c, "?")
            print(f"      {c:14s} {C.DMS_TARGET.get(ab,'?'):10s} {ab}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
