#!/usr/bin/env python3
"""Canonical DMS single-point-mutation row universe for the SOTA benchmark.

ONE row per mapped DMS mutation (`cache/dms_labels.json`, 11,868 rows over 22 cids).
Every per-model prediction file joins back to this table on (cid, node_idx, aa_idx).

Experimental ddG = -RT*ln(mean relative_affinity) (RT=config.RT), computed exactly
like foldx_vs_dms.dms_mutation_value (keyed by (antibody, position, mt_aa)). Rows with
no finite measured affinity carry exp_ddg=NaN and exp_status in {non_binding, no_rel}.

The label's (chain, label_seq) == the DMS-eval graph node meta (verified), and the
FoldX-cleaned PDB (config.complex_pdb_path) is written in *label_seq* numbering on the
*cleaned* chain ids, so external models address a mutation by (chain, label_seq, wt, mt).
NOTE: use `label_seq` (structure node), NOT `position` (DMS-reported), for structures.
"""
from __future__ import annotations

import json
import math
import os

import pandas as pd

import config as C
from foldx_vs_dms import dms_mutation_value

CANON_COLS = [
    "cid", "antibody", "target", "chain", "label_seq", "position",
    "wt_aa", "mt_aa", "node_idx", "aa_idx", "dms_class",
    "exp_ddg", "exp_status",
]


def build_rows() -> pd.DataFrame:
    """Return the canonical benchmark row table (one row per mapped DMS mutation)."""
    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    avals = dms_mutation_value(pd.read_csv(C.DMS_CSV, dtype=str).fillna(""))
    rows = []
    for e in labels:
        ab = e["antibody"]
        mt = e.get("mt_aa", "A")
        rel, nb = avals.get((ab, int(e["position"]), mt), (None, False))
        if rel is not None and rel > 0:
            exp_ddg, status = -C.RT * math.log(rel), "measured"
        elif nb:
            exp_ddg, status = float("nan"), "non_binding"
        else:
            exp_ddg, status = float("nan"), "no_rel"
        rows.append({
            "cid": e["cid"], "antibody": ab,
            "target": C.DMS_TARGET.get(ab, "?"),
            "chain": e["chain"], "label_seq": int(e["label_seq"]),
            "position": int(e["position"]), "wt_aa": e["wt_aa"], "mt_aa": mt,
            "node_idx": int(e["node_idx"]), "aa_idx": int(e["aa_idx"]),
            "dms_class": int(e["dms_class"]),
            "exp_ddg": exp_ddg, "exp_status": status,
        })
    df = pd.DataFrame(rows, columns=CANON_COLS)
    only = os.environ.get("BENCH_ONLY_CID")          # timing pass: restrict to one target
    if only:
        df = df[df.cid == only].reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_rows()
    print(f"rows: {len(df)}  cids: {df.cid.nunique()}  antibodies: {df.antibody.nunique()}")
    print(df.exp_status.value_counts().to_dict())
    print(df.head(3).to_string())
