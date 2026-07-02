#!/usr/bin/env python3
"""Bake BA-cycle ddG predictions into cache/bacycle/<cid>.pt -- an IF-logit-style input-FEATURE
cache (mirrors cache/if_logits/<cid>.pt + dataset.attach_if).

Reads the BA-cycle predictions over ALL graph nodes (cache/ba_cycle_allnode.s*.csv for SAbDab +
cache/ba_cycle_dms_allnode.csv for DMS, produced by `bench.predict_ba --mode ba_cycle --rows
{foldx_all,dms_all}`) and, per cid, builds:

  ddg[L,20]  : ddg[res, mt] = BA-cycle ΔΔG of mutating residue `res` (its WT) -> AA_ORDER[mt].
               The WT self-column (mt == WT) and any unscored (res, mt) stay 0 (no WT->WT mutation;
               BA-cycle ΔΔG of WT->WT is 0 by definition). Same convention slot as if_logits.
  seq_map    : {(chain, label_seq): row_idx} so dataset.attach_bacycle maps graph nodes -> rows
               (identical mechanism to attach_if). L = number of distinct (chain, label_seq) residues
               scored for the cid.

A cid present in BOTH the SAbDab (foldx_all) and DMS (dms_all) CSVs is merged: the UNION of its
(chain, label_seq) residues, so one cache serves both the graphs_reg and dms_graphs node sets. The
ΔΔG at a given (chain, label_seq, mt) is structure-only (same resolve_pdb), so the two sources agree.

  srun -p cpu -c 8 --mem=32G -t 60 /home/psh/mambaforge/envs/protenix/bin/python -u \
    /home/psh/MetaLearning/data_prep/build_bacycle_feat.py \
    --csv 'cache/ba_cycle_allnode.s*.csv' 'cache/ba_cycle_dms_allnode.csv'
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def load_preds(csv_globs: list[str]) -> pd.DataFrame:
    files: list[str] = []
    for g in csv_globs:
        files.extend(sorted(glob.glob(g)))
    files = sorted(dict.fromkeys(files))             # dedup, keep order
    if not files:
        raise FileNotFoundError(f"no BA-cycle csv matches {csv_globs}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["ddg"])
    df["cid"] = df["cid"].astype(str)
    df["chain"] = df["chain"].astype(str)
    df["label_seq"] = df["label_seq"].astype(int)
    df["aa_idx"] = df["aa_idx"].astype(int)
    df["ddg"] = df["ddg"].astype(float)
    print(f"[bacycle_feat] loaded {len(df)} preds over {df.cid.nunique()} cids "
          f"from {len(files)} file(s)", flush=True)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+",
                    default=["cache/ba_cycle_allnode.s*.csv", "cache/ba_cycle_dms_allnode.csv"],
                    help="BA-cycle prediction csv globs (SAbDab foldx_all shards + DMS dms_all)")
    ap.add_argument("--out", default=str(C.BACYCLE_CACHE),
                    help="output cache dir (default cache/bacycle)")
    a = ap.parse_args()

    df = load_preds(a.csv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cids = n_cells = 0
    Ls = []
    for cid, grp in df.groupby("cid"):
        # union of residues -> deterministic row order
        residues = sorted({(c, int(s)) for c, s in zip(grp["chain"], grp["label_seq"])})
        seq_map = {key: i for i, key in enumerate(residues)}
        L = len(residues)
        ddg = np.zeros((L, C.N_TARGETS), dtype=np.float32)
        for c, s, aa, v in zip(grp["chain"], grp["label_seq"], grp["aa_idx"], grp["ddg"]):
            ddg[seq_map[(c, int(s))], int(aa)] = float(v)   # WT col / unscored stay 0
        torch.save({"ddg": torch.from_numpy(ddg), "seq_map": seq_map},
                   out_dir / f"{cid}.pt")
        n_cids += 1
        n_cells += int(grp.shape[0])
        Ls.append(L)
    print(f"[bacycle_feat] wrote {n_cids} caches -> {out_dir} | {n_cells} scored cells, "
          f"mean L={np.mean(Ls):.1f} (min {min(Ls)}, max {max(Ls)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
