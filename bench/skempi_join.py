#!/usr/bin/env python3
"""Join a native SKEMPI CV-eval CSV (complex, mutstr, ddG_pred [, ddG]) to the benchmark
rows (bench/skempi/rows.csv) by (cid, mutstr), writing bench/skempi/per_model/<model>.csv.

Native evals (RDE-network, RDE-linear, BA-ddG, BA-cycle, Prompt-DDG) predict every SKEMPI
mutation with its held-out CV fold -> leak-free w.r.t. SKEMPI training. We keep only the
643 AB/AG DMS-leak-free single-point rows. leak=False for all (held-out by construction;
the set is DMS-leak-free). Also reports coverage + pooled correlation, and (if a true-ddG
column is present) cross-checks our recomputed exp_ddg against the repo's ddG.

  python -m bench.skempi_join --native <csv> --model rde_network [--pred-col ddG_pred]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr

import config as C

OUT_DIR = C.HERE / "bench" / "skempi" / "per_model"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pred-col", default="ddG_pred")
    ap.add_argument("--rows", default="bench/skempi/rows.csv")
    a = ap.parse_args()
    rows = pd.read_csv(a.rows)
    nat = pd.read_csv(a.native)
    ccol = "complex" if "complex" in nat.columns else "cid"
    nat = nat.rename(columns={ccol: "cid"})
    keep = ["cid", "mutstr", a.pred_col] + (["ddG"] if "ddG" in nat.columns else [])
    nat = nat[keep].drop_duplicates(["cid", "mutstr"])
    m = rows.merge(nat, on=["cid", "mutstr"], how="left")
    cov = int(m[a.pred_col].notna().sum())
    out = pd.DataFrame({"cid": m.cid, "node_idx": m.node_idx, "aa_idx": m.aa_idx,
                        "ddg": m[a.pred_col], "leak": False, "ckpt": f"{a.model}_heldout"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / f"{a.model}.csv", index=False)
    mm = m[(m.exp_status == "measured") & m[a.pred_col].notna()]
    print(f"[{a.model}] joined {cov}/{len(rows)} rows; measured n={len(mm)}  "
          f"Spearman={spearmanr(mm[a.pred_col], mm.exp_ddg).correlation:+.3f}  "
          f"Pearson={pearsonr(mm[a.pred_col], mm.exp_ddg)[0]:+.3f}")
    if "ddG" in m.columns:
        c = m[(m.exp_status == "measured") & m.ddG.notna()]
        if len(c) > 3:
            print(f"[{a.model}] exp_ddg vs repo ddG cross-check: "
                  f"r={pearsonr(c.exp_ddg, c.ddG)[0]:+.3f} (should be ~1.0), n={len(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
