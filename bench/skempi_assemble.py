#!/usr/bin/env python3
"""Merge SKEMPI per-model predictions into a master table (mirrors bench.assemble).

Base = bench/skempi/rows.csv (643 AB/AG leak-free single-point mutation labels; continuous ddG
where measured, exp_status flags rows without a finite ddG).
Each bench/skempi/per_model/<model>.csv contributes pred_<model>/leak_<model>/ckpt_<model>,
joined on (cid, node_idx, aa_idx). Adds antibody=cid so bench.summarize groups per complex.

  python -m bench.skempi_assemble
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as C
from bench.assemble import ORDER

PER = C.HERE / "bench" / "skempi" / "per_model"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/skempi/predictions.csv")
    a = ap.parse_args()
    df = pd.read_csv("bench/skempi/rows.csv")
    df["antibody"] = df["cid"]                  # per-complex grouping in summarize
    present = [f.stem for f in sorted(PER.glob("*.csv"))]
    models = [m for m in ORDER if m in present] + [m for m in present if m not in ORDER]
    for m in models:
        pm = pd.read_csv(PER / f"{m}.csv")[["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]]
        pm = pm.rename(columns={"ddg": f"pred_{m}", "leak": f"leak_{m}", "ckpt": f"ckpt_{m}"})
        df = df.merge(pm, on=["cid", "node_idx", "aa_idx"], how="left")
        print(f"[skempi-assemble] {m}: {df[f'pred_{m}'].notna().sum()}/{len(df)} covered")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[skempi-assemble] wrote {df.shape} -> {a.out}  (models: {models})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
