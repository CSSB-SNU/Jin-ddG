#!/usr/bin/env python3
"""Merge every per-model prediction into the master DMS benchmark table.

Base = the canonical row universe (bench.lib.rows). Each bench/per_model/<model>.csv
(cols: cid,node_idx,aa_idx,ddg,leak,ckpt) is joined on (cid,node_idx,aa_idx) and contributes
pred_<model>, leak_<model>, ckpt_<model>. Output: bench/predictions.csv (one row per DMS
mutation, all models side by side).

  python -m bench.assemble
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as C
from bench.lib.rows import build_rows

PER_MODEL = C.HERE / "bench" / "per_model"
# display order
ORDER = ["esm_reg", "foldx", "proteinmpnn", "rde_linear", "rde_network",
         "ba_cycle", "ba_ddg", "prompt_ddg", "abrank"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/predictions.csv")
    a = ap.parse_args()
    df = build_rows()
    files = sorted(PER_MODEL.glob("*.csv"))
    present = [f.stem for f in files]
    models = [m for m in ORDER if m in present] + [m for m in present if m not in ORDER]
    for m in models:
        p = PER_MODEL / f"{m}.csv"
        pm = pd.read_csv(p)[["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]]
        pm = pm.rename(columns={"ddg": f"pred_{m}", "leak": f"leak_{m}", "ckpt": f"ckpt_{m}"})
        df = df.merge(pm, on=["cid", "node_idx", "aa_idx"], how="left")
        cov = df[f"pred_{m}"].notna().sum()
        print(f"[assemble] {m}: {cov}/{len(df)} rows covered")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[assemble] wrote master table {df.shape} -> {a.out}  (models: {models})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
