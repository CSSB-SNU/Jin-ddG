#!/usr/bin/env python3
"""Bake per-cid sparse DOUBLE-mutation FoldX labels for the DoubleMutModel pair head.

Reads the FoldX double-mutation label file (config.FOLDX_DOUBLE_LABELS_JSONL), keeps only
``n_mut == 2`` records (the pair head predicts DOUBLE mutations), groups them by cid, and
writes one small tensor file per complex to config.DOUBLE_MUT_CACHE::

    <cid>.pt = {
        "cid": str,
        "idx_i": LongTensor[M],   # first mutated node  (graphs_reg node order)
        "idx_j": LongTensor[M],   # second mutated node
        "aa_i":  LongTensor[M],   # target AA of node i (index into config.AA_ORDER, 0..19)
        "aa_j":  LongTensor[M],   # target AA of node j
        "wt_i":  LongTensor[M],   # WT AA of node i (sanity/debug)
        "wt_j":  LongTensor[M],
        "ddg":   FloatTensor[M],  # FoldX double-mutant binding ΔΔG (kcal/mol)
    }

Node indices index into the SAME node order as graphs_reg (the training crop), so the loader
gathers the pair head's target cells [i, j, aa_i*20+aa_j] directly. Same schema as the earlier
Pairformer BA-DDG cache (data_prep/build_pairformer_multi_cache.py); only the ΔΔG source differs.

Run on a compute node (streams the whole file once, holds the grouped index in memory):

    srun -p cpu -c 4 --mem=32G -t 60 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -m data_prep.build_double_mut_cache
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
    ap.add_argument("--src", default=str(C.FOLDX_DOUBLE_LABELS_JSONL),
                    help="input jsonl of FoldX multi-mutation labels")
    ap.add_argument("--out", default=str(C.DOUBLE_MUT_CACHE),
                    help="output dir for per-cid .pt caches")
    ap.add_argument("--n-mut", type=int, default=2, help="keep only records with this n_mut")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # cid -> lists of (i, j, aa_i, aa_j, wt_i, wt_j, ddg)
    rows: dict[str, list] = defaultdict(list)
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
            if len(muts) != 2:
                n_skip_bad += 1
                continue
            if r.get("ddg") is None:                       # FoldX failed on this combo -> skip
                n_skip_ddg += 1
                continue
            m0, m1 = muts[0], muts[1]
            rows[r["cid"]].append((
                int(m0["node_idx"]), int(m1["node_idx"]),
                int(m0["aa_idx"]), int(m1["aa_idx"]),
                int(m0["wt_idx"]), int(m1["wt_idx"]),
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
        cols = list(zip(*recs))                            # 7 tuples, each len M
        torch.save({"cid": cid,
                    "idx_i": torch.tensor(cols[0], dtype=torch.long),
                    "idx_j": torch.tensor(cols[1], dtype=torch.long),
                    "aa_i": torch.tensor(cols[2], dtype=torch.long),
                    "aa_j": torch.tensor(cols[3], dtype=torch.long),
                    "wt_i": torch.tensor(cols[4], dtype=torch.long),
                    "wt_j": torch.tensor(cols[5], dtype=torch.long),
                    "ddg": torch.tensor(cols[6], dtype=torch.float32)},
                   out_dir / f"{cid}.pt")
        n_written += 1
    print(f"wrote {n_written:,} per-cid caches -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
