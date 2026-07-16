#!/usr/bin/env python3
"""Bake per-cid sparse TRIPLE-mutation (n_mut==3) FoldX labels for the composed multi-mut path of
the DoubleMutModel. Reads config.FOLDX_MULTI_LABELS_JSONL, keeps only ``n_mut == 3`` records,
groups by cid, and writes one tensor file per complex to config.TRIPLE_MUT_CACHE::

    <cid>.pt = {
        "cid":   str,
        "nodes": LongTensor[T, 3],   # the 3 mutated nodes (graphs_reg node order)
        "aas":   LongTensor[T, 3],   # target AA of each mutation (index into config.AA_ORDER, 0..19)
        "wts":   LongTensor[T, 3],   # WT AA of each mutation (sanity/debug)
        "ddg":   FloatTensor[T],     # FoldX triple-mutant binding ΔΔG (kcal/mol)
    }

node_idx indexes the SAME node order as graphs_reg (the training crop) and is already mapped in the
input file (identical convention to build_double_mut_cache.py). The composed multi-mut path enumerates
the C(3,2)=3 pairs of each triple for its pairwise-residual sum.

    srun -p cpu -c 4 --mem=48G -t 90 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -m data_prep.build_foldx_triple_cache
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(C.FOLDX_MULTI_LABELS_JSONL),
                    help="input jsonl of FoldX multi-mutation labels")
    ap.add_argument("--out", default=str(C.TRIPLE_MUT_CACHE),
                    help="output dir for per-cid .pt caches")
    ap.add_argument("--n-mut", type=int, default=3, help="keep only records with this n_mut")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: dict[str, list] = defaultdict(list)              # cid -> list of (nodes[3], aas[3], wts[3], ddg)
    n_read = n_kept = n_skip_nmut = n_skip_bad = n_skip_ddg = 0
    with open(args.src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_read += 1
            r = json.loads(line)
            if int(r.get("n_mut", 0)) != args.n_mut:
                n_skip_nmut += 1
                continue
            muts = r.get("muts", [])
            if len(muts) != args.n_mut:
                n_skip_bad += 1
                continue
            if r.get("ddg") is None:                        # FoldX failed on this combo -> skip
                n_skip_ddg += 1
                continue
            rows[r["cid"]].append((
                [int(m["node_idx"]) for m in muts],
                [int(m["aa_idx"]) for m in muts],
                [int(m["wt_idx"]) for m in muts],
                float(r["ddg"]),
            ))
            n_kept += 1
            if n_read % 1_000_000 == 0:
                print(f"[read {n_read:,}] kept {n_kept:,} | cids {len(rows):,}", flush=True)

    print(f"total read {n_read:,} | kept(n_mut={args.n_mut}) {n_kept:,} | "
          f"skip_nmut {n_skip_nmut:,} | skip_bad {n_skip_bad:,} | skip_ddg_none {n_skip_ddg:,} | "
          f"cids {len(rows):,}", flush=True)

    n_written = 0
    for cid, recs in rows.items():
        nodes = torch.tensor([r[0] for r in recs], dtype=torch.long)       # [T,3]
        aas = torch.tensor([r[1] for r in recs], dtype=torch.long)         # [T,3]
        wts = torch.tensor([r[2] for r in recs], dtype=torch.long)         # [T,3]
        ddg = torch.tensor([r[3] for r in recs], dtype=torch.float32)      # [T]
        torch.save({"cid": cid, "nodes": nodes, "aas": aas, "wts": wts, "ddg": ddg},
                   out_dir / f"{cid}.pt")
        n_written += 1
    print(f"wrote {n_written:,} per-cid caches -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
