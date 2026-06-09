#!/usr/bin/env python3
"""Count complex pairs from affinity_cluster_map.csv that share a cluster AND differ
in affinity (Kd) by >=10x.

  same ag_cluster  : the two complexes' 40% antigen-cluster rep sets intersect
  same ab_cluster  : identical CDR-90 cluster id
  affinity ratio   : max(Kd)/min(Kd) >= 10
"""
from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

CSV = Path("/home/psh/FoldX/data/affinity_cluster_map.csv")
RATIO = 10.0


def main() -> int:
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "cid": r["complex_id"],
                "kd": float(r["affinity_M"]),
                "ag": set(r["ag_cluster_seqid40"].split(";")) if r["ag_cluster_seqid40"] != "NA" else set(),
                "ab": r["ab_cluster_cdr90"],
            })
    n = len(rows)

    def ratio_ok(a, b):
        lo, hi = sorted((a["kd"], b["kd"]))
        return lo > 0 and hi / lo >= RATIO

    # ---- ag: group by each rep, pair within group, dedup pairs (multi-cluster overlap) ----
    by_ag: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        for rep in r["ag"]:
            by_ag.setdefault(rep, []).append(i)
    ag_same = set()      # all unordered pairs sharing >=1 ag cluster
    ag_pairs = set()     # ... that also pass the 10x ratio
    for members in by_ag.values():
        for i, j in combinations(members, 2):
            key = (i, j)
            ag_same.add(key)
            if ratio_ok(rows[i], rows[j]):
                ag_pairs.add(key)

    # ---- ab: group by exact cluster id ----
    by_ab: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["ab"] != "NA":
            by_ab.setdefault(r["ab"], []).append(i)
    ab_same = ab_pairs = 0
    for members in by_ab.values():
        for i, j in combinations(members, 2):
            ab_same += 1
            if ratio_ok(rows[i], rows[j]):
                ab_pairs += 1

    print(f"complexes: {n}")
    print(f"[ag] same-cluster pairs total: {len(ag_same):,} | with >=10x affinity: {len(ag_pairs):,}")
    print(f"[ab] same-cluster pairs total: {ab_same:,} | with >=10x affinity: {ab_pairs:,}")
    # how many pairs satisfy BOTH conditions (same ag AND same ab AND >=10x)
    both = sum(1 for (i, j) in ag_pairs if rows[i]["ab"] == rows[j]["ab"] and rows[i]["ab"] != "NA")
    print(f"[both ag&ab] pairs with >=10x affinity: {both:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
