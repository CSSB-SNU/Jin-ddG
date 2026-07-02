#!/usr/bin/env python3
"""Canonical DMS single-point-mutation row universe for the SOTA benchmark.

ONE row per mapped DMS mutation (`cache/dms_labels.json`, 11,868 rows over 22 cids).
Every per-model prediction file joins back to this table on (cid, node_idx, aa_idx).

Experimental ddG GROUND TRUTH is taken DIRECTLY from `cache/dms_labels_reg.json`
(config.REG_DMS_LABELS_JSON) -- the chain-aware, CDR-offset-corrected, identity-verified
DMS mapping built by `data_prep/dms_mapping.py --reg`. A row is `measured` (with a finite
exp_ddg) iff its (cid, chain, label_seq, mt_aa) key is present there.

DO NOT recompute exp_ddg by keying DMS affinity on (antibody, position, mt) alone: the same
DMS position number recurs across the H and L chains (and across CDRs) for DIFFERENT physical
residues, so a chain-blind key averages chemically unrelated mutations (e.g. Pertuzumab pos32:
Tyr32 in HCDR1 vs Gly32 in LCDR1) and CONTAMINATES the truth. reg.json already resolves this.

Non-measured rows carry exp_ddg=NaN and exp_status in {non_binding, no_rel}, determined by a
chain-aware (antibody, position, wt_aa, mt_aa) lookup (wt_aa disambiguates the chain/CDR).

The label's (chain, label_seq) == the DMS-eval graph node meta (verified), and the
FoldX-cleaned PDB (config.complex_pdb_path) is written in *label_seq* numbering on the
*cleaned* chain ids, so external models address a mutation by (chain, label_seq, wt, mt).
NOTE: use `label_seq` (structure node), NOT `position` (DMS-reported), for structures.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import pandas as pd

import config as C

CANON_COLS = [
    "cid", "antibody", "target", "chain", "label_seq", "position",
    "wt_aa", "mt_aa", "node_idx", "aa_idx", "dms_class",
    "exp_ddg", "exp_status",
]


def _reg_truth() -> dict:
    """(cid, chain, label_seq, mt_aa) -> continuous ΔΔG, from the chain-aware reg labels."""
    labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = labs["labels"] if isinstance(labs, dict) else labs
    return {(e["cid"], e["chain"], int(e["label_seq"]), e["mt_aa"]): float(e["ddg"])
            for e in labs}


def _chain_aware_nb(df: pd.DataFrame) -> dict:
    """(antibody, position, wt_aa, mt_aa) -> non_binding flag. wt_aa disambiguates the
    chain/CDR so an H-chain non_binding is not confused with an L-chain measurement at the
    same DMS position number. Used ONLY for the status of non-measured rows."""
    df = df[df["mt_aa"] != df["wt_aa"]]
    nb: dict = defaultdict(bool)
    for _, r in df.iterrows():
        if not str(r["position"]).isdigit():
            continue
        if r["binding_status"] == "non_binding":
            nb[(r["antibody_dir"], int(r["position"]), r["wt_aa"], r["mt_aa"])] = True
    return nb


def build_rows() -> pd.DataFrame:
    """Return the canonical benchmark row table (one row per mapped DMS mutation).

    exp_ddg/exp_status come from reg.json (chain-aware measured truth); non-measured rows
    get non_binding/no_rel from a chain-aware DMS lookup. Model predictions are joined
    separately (see bench/assemble.py) -- this table only carries the ground truth + meta.
    """
    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    reg = _reg_truth()
    nb = _chain_aware_nb(pd.read_csv(C.DMS_CSV, dtype=str).fillna(""))
    rows = []
    for e in labels:
        mt = e.get("mt_aa", "A")
        key = (e["cid"], e["chain"], int(e["label_seq"]), mt)
        if key in reg:
            exp_ddg, status = reg[key], "measured"
        elif nb.get((e["antibody"], int(e["position"]), e["wt_aa"], mt)):
            exp_ddg, status = float("nan"), "non_binding"
        else:
            exp_ddg, status = float("nan"), "no_rel"
        rows.append({
            "cid": e["cid"], "antibody": e["antibody"],
            "target": C.DMS_TARGET.get(e["antibody"], "?"),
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
