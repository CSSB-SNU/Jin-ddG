#!/usr/bin/env python3
"""Merge predicted-structure per-model predictions into a master table (mirrors skempi_assemble).
Base = bench/pred/rows.csv (DMS mutations mapped to protenix top1 predicted structures).

  python -m bench.pred_assemble
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as C
from bench.assemble import ORDER

PER = C.HERE / "bench" / "pred" / "per_model"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/pred/predictions.csv")
    a = ap.parse_args()
    df = pd.read_csv("bench/pred/rows.csv")
    df["antibody"] = df["cid"]
    present = [f.stem for f in sorted(PER.glob("*.csv"))]
    models = [m for m in ORDER if m in present] + [m for m in present if m not in ORDER]
    for m in models:
        pm = pd.read_csv(PER / f"{m}.csv")[["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]]
        pm = pm.rename(columns={"ddg": f"pred_{m}", "leak": f"leak_{m}", "ckpt": f"ckpt_{m}"})
        df = df.merge(pm, on=["cid", "node_idx", "aa_idx"], how="left")
        print(f"[pred-assemble] {m}: {df[f'pred_{m}'].notna().sum()}/{len(df)} covered")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[pred-assemble] wrote {df.shape} -> {a.out}  (models: {models})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
