#!/usr/bin/env python3
"""FoldX-predicted ddG per DMS mutation (unsupervised; already computed by FoldX).

Reuses foldx_vs_dms.load_foldx_sat: the FoldX saturation ΔΔG keyed (cid, chain, label_seq,
aa_idx) -- the same join prepare_graphs uses for training labels. Each benchmark row
(cid, chain, label_seq, aa_idx) looks up its FoldX ΔΔG directly (the row's chain/label_seq
== the DMS-eval graph node meta). leak=False (no training set).

  python -m bench.predict_foldx --out bench/per_model/foldx.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as C
from bench.lib.rows import build_rows
from foldx_vs_dms import load_foldx_sat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/per_model/foldx.csv")
    a = ap.parse_args()

    df = build_rows()
    sat = load_foldx_sat(set(df.cid.unique()))
    rows = []
    n_hit = 0
    for r in df.itertuples(index=False):
        fx = sat.get(r.cid, {}).get((r.chain, int(r.label_seq)), {}).get(int(r.aa_idx))
        rows.append({
            "cid": r.cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
            "ddg": (float(fx) if fx is not None else float("nan")),
            "leak": False, "ckpt": "foldx_saturation",
        })
        n_hit += fx is not None
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[foldx] wrote {len(out)} rows ({n_hit} with a FoldX value, "
          f"{len(out)-n_hit} missing) -> {a.out}")

    # pooled sanity vs exp (measured)
    from scipy.stats import spearmanr, pearsonr
    m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[foldx] pooled (measured n={len(meas)}): "
          f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
          f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
