#!/usr/bin/env python3
"""DMS row -> structure-addressable mutation spec for external ddG predictors.

The FoldX-cleaned complex PDB (config.complex_pdb_path) is in *label_seq* numbering on
*cleaned* chain ids (A/B/C...), with NO insertion codes. So a benchmark row addresses a
mutation by (chain=row.chain, resseq=row.label_seq, wt=row.wt_aa, mt=row.mt_aa).

Helpers here emit the common per-repo mutation tokens and let a caller validate that the
PDB residue at (chain, label_seq) really is the wild type (the dms_mapping was built by
identity, so this should always hold; we assert to fail loud if a structure drifts).
"""
from __future__ import annotations

from functools import lru_cache

import config as C

THREE_TO_ONE = C.THREE_TO_ONE


def mut_token(row, wt_chain_mt: bool = True) -> str:
    """RDE/BA/FoldX-style single-mutation token, e.g. 'WA50R' (wt, chain, resseq, mt)."""
    if wt_chain_mt:
        return f"{row.wt_aa}{row.chain}{int(row.label_seq)}{row.mt_aa}"
    # chain-prefixed variant some tools want: 'A:W50R'
    return f"{row.chain}:{row.wt_aa}{int(row.label_seq)}{row.mt_aa}"


@lru_cache(maxsize=64)
def pdb_residues(cid: str) -> dict:
    """{(chain, resseq): one_letter} for every CA-bearing residue of the resolved PDB."""
    from bench.lib.build_extra_pdb import resolve_pdb
    out = {}
    p = resolve_pdb(cid)
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            ch = line[21]
            resseq = int(line[22:26])
            res3 = line[17:20].strip()
            out[(ch, resseq)] = THREE_TO_ONE.get(res3, "X")
    return out


def assert_wt(row) -> None:
    """Fail loud if the cleaned PDB residue at (chain,label_seq) != row.wt_aa."""
    res = pdb_residues(row.cid)
    got = res.get((row.chain, int(row.label_seq)))
    if got != row.wt_aa:
        raise ValueError(
            f"{row.cid} {row.chain}{row.label_seq}: PDB has {got!r} but DMS WT is "
            f"{row.wt_aa!r} (mut {row.mt_aa})"
        )
