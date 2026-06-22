#!/usr/bin/env python3
"""Predicted-structure benchmark I/O: rows + top1 predicted PDBs (label_seq, chains A/B+C).

Shared by the external-model --pred runners so the predicted-structure benchmark reuses the
exact same scoring code as the crystal benchmark, only swapping the structure source.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config as C

PRED_DIR = C.HERE / "bench" / "pred" / "inputs"
ROWS = C.HERE / "bench" / "pred" / "rows.csv"


def pred_rows() -> pd.DataFrame:
    return pd.read_csv(ROWS)


def pred_pdb(cid: str) -> Path:
    return PRED_DIR / f"{cid}.pdb"


def pred_ab_ag(cid: str, df) -> tuple:
    """(antibody_chains, antigen_chains): antibody = chains carrying DMS mutations (rows),
    antigen = the remaining chains present in the predicted PDB."""
    ab = sorted(df[df.cid == cid].chain.unique().tolist())
    chains = set()
    for ln in pred_pdb(cid).read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            chains.add(ln[21])
    ag = [c for c in sorted(chains) if c not in set(ab)]
    return ab, ag
