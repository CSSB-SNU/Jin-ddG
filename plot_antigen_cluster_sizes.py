#!/usr/bin/env python3
"""Antigen 40%-identity cluster-size distribution over ALL FoldX-predicted ab-ag
complexes (the results/ set).

cluster size = number of FoldX complexes whose antigen falls in that 40% cluster
(a complex with a multi-chain antigen spanning >1 cluster contributes to each).

  srun -p h100 --qos=cssb_h100 -c 2 --mem=8G \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u plot_antigen_cluster_sizes.py \
      --out figures/antigen40_cluster_sizes.png
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

D = Path("/home/psh/FoldX/data")
RESULTS = Path("/home/psh/FoldX/results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/antigen40_cluster_sizes.png")
    a = ap.parse_args()

    foldx_cids = {p.name for p in RESULTS.iterdir() if p.is_dir()}
    print(f"[ag-size] FoldX-predicted complexes: {len(foldx_cids)}", flush=True)

    # complex_id -> antigen seq_hash(es)
    ag_hashes: dict[str, list[str]] = {}
    with open(D / "seqs" / "antigen_index.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ag_hashes.setdefault(r["complex_id"], []).append(r["seq_hash"])

    # member_hash -> 40% rep_hash
    hash2rep: dict[str, str] = {}
    with open(D / "seqs" / "antigen40_cluster.tsv", newline="") as f:
        for rep, mem in (ln.rstrip("\n").split("\t") for ln in f):
            hash2rep[mem] = rep

    # count complexes per antigen cluster
    size = Counter()
    n_mapped = n_unmapped = 0
    for cid in foldx_cids:
        reps = {hash2rep[h] for h in ag_hashes.get(cid, []) if h in hash2rep}
        if not reps:
            n_unmapped += 1
            continue
        n_mapped += 1
        for rep in reps:
            size[rep] += 1

    sizes = np.array(sorted(size.values(), reverse=True))
    print(f"[ag-size] complexes mapped to a cluster: {n_mapped} (unmapped {n_unmapped})", flush=True)
    print(f"[ag-size] antigen-40 clusters: {len(sizes)}", flush=True)
    print(f"[ag-size] size: min={sizes.min()} median={int(np.median(sizes))} "
          f"mean={sizes.mean():.2f} max={sizes.max()}", flush=True)
    n_singleton = int((sizes == 1).sum())
    print(f"[ag-size] singletons: {n_singleton} ({100*n_singleton/len(sizes):.1f}% of clusters)", flush=True)
    for k in (1, 2, 3, 5, 10, 20, 50):
        print(f"[ag-size]   clusters with size>={k}: {int((sizes>=k).sum())}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # (A) histogram of cluster sizes, log-binned, log y
    ax = axes[0]
    maxs = int(sizes.max())
    bins = np.unique(np.geomspace(1, maxs, 30).astype(int))
    ax.hist(sizes, bins=bins, color="#2b8cbe", edgecolor="white")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("antigen 40% cluster size  (# FoldX complexes)")
    ax.set_ylabel("# clusters")
    ax.set_title(f"Cluster-size histogram (log-log)\n{len(sizes)} clusters, "
                 f"{n_mapped} complexes")
    ax.grid(alpha=0.3, which="both")

    # (B) rank-size (sorted descending), log-log
    ax = axes[1]
    ax.plot(np.arange(1, len(sizes) + 1), sizes, color="#e6550d", lw=1.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("cluster rank (largest -> smallest)")
    ax.set_ylabel("cluster size  (# FoldX complexes)")
    ax.set_title(f"Rank-size curve\nmax={sizes.max()}, median={int(np.median(sizes))}, "
                 f"singletons={n_singleton}")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Antigen 40%-identity cluster sizes over all FoldX-predicted ab-ag complexes",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[ag-size] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
