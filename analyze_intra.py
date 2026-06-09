#!/usr/bin/env python3
"""How many intra-(antigen)-cluster pairs per cluster to sample for a 1:1 intra:inter ratio.

Reps = one complex per (ab,ag) group (dedup redundant structures).
  inter pair  = two reps from DIFFERENT antigen clusters (current scheme, ~G/2 / epoch)
  intra pair  = two reps within the SAME antigen cluster (different antibodies vs same antigen)
Both require >= 10x affinity gap (train: |Δ FoldX dG| >= RT*ln10; val: |Δ log10 Kd| >= 1).

For an intra-per-cluster cap K, N_intra(K) = sum_c min(K, available_intra_pairs_c).
We report the K where N_intra(K) ~ N_inter.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import config as C


def analyze(meta_value: dict, group_of: dict, ag_of: dict, gap: float, tag: str):
    # groups -> member cids ; group representative value = mean over members
    groups = defaultdict(list)
    for cid, g in group_of.items():
        groups[g].append(cid)
    gmean = {g: float(np.mean([meta_value[c] for c in cs])) for g, cs in groups.items()}
    G = len(groups)

    # N_inter: one rep/group, split-half match across the affinity distribution
    rng = np.random.default_rng(0)
    reps = {g: cs[int(rng.integers(len(cs)))] for g, cs in groups.items()}
    order = sorted(reps, key=lambda g: meta_value[reps[g]])
    n = len(order); h = n // 2
    N_inter = sum(1 for k in range(h)
                  if abs(meta_value[reps[order[k]]] - meta_value[reps[order[k + h]]]) >= gap)

    # intra availability per antigen cluster (count group-pairs >= gap, using group means)
    ag2groups = defaultdict(list)
    for g in groups:
        ag2groups[ag_of[g]].append(g)
    p = []
    for ag, gs in ag2groups.items():
        if len(gs) < 2:
            continue
        vs = sorted(gmean[g] for g in gs)
        cnt = sum(1 for i in range(len(vs)) for j in range(i + 1, len(vs))
                  if vs[j] - vs[i] >= gap)
        if cnt:
            p.append(cnt)
    p = np.array(sorted(p, reverse=True))
    total_intra = int(p.sum())
    n_clusters = len(p)

    def Nintra(K):
        return int(np.minimum(p, K).sum())

    print(f"\n=== {tag} ===")
    print(f"  (ab,ag) groups (=reps/epoch): {G}")
    print(f"  N_inter per epoch (cross-antigen, >= gap): ~{N_inter}")
    print(f"  antigen clusters able to form intra pairs: {n_clusters}")
    print(f"  total intra pairs available (all, >= gap): {total_intra}")
    print(f"  N_intra(K) for caps: "
          + ", ".join(f"K={K}:{Nintra(K)}" for K in (1, 2, 3, 4, 5, 8, 10, 15, 20)))
    if total_intra < N_inter:
        print(f"  -> even K=inf gives only {total_intra} < N_inter {N_inter}; "
              f"1:1 impossible -> use ALL intra and DOWNSAMPLE inter to {total_intra}.")
    else:
        K = 1
        while Nintra(K) < N_inter:
            K += 1
        print(f"  -> 1:1 ratio at per-cluster cap K = {K}  (N_intra={Nintra(K)} ~ N_inter={N_inter})")


def main() -> int:
    # TRAIN (FoldX dG)
    meta = json.loads(C.DG_TRAIN_META_JSON.read_text())
    val = {c: float(m["dg"]) for c, m in meta.items()}
    group_of = {c: (m["ab_cluster"], m["ag_cluster"]) for c, m in meta.items()}
    ag_of = {(m["ab_cluster"], m["ag_cluster"]): m["ag_cluster"] for m in meta.values()}
    analyze(val, group_of, ag_of, C.dg_pair_min_gap(10.0, in_log10kd=False), "TRAIN (FoldX dG)")

    # VAL (experimental Kd)
    aff = json.loads(C.DG_VAL_AFFINITY_JSON.read_text())
    valv = {c: float(np.log10(m["kd_M"])) for c, m in aff.items()}
    group_of = {c: (m["ab_cluster"], m["ag_cluster"]) for c, m in aff.items()}
    ag_of = {(m["ab_cluster"], m["ag_cluster"]): m["ag_cluster"] for m in aff.values()}
    analyze(valv, group_of, ag_of, C.dg_pair_min_gap(10.0, in_log10kd=True), "VAL (experimental Kd)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
