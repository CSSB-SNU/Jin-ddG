#!/usr/bin/env python3
"""Antibody / antigen chain split + antigen sequences per DMS complex.

External ddG models need to know which chains are the mutated partner (antibody, where
all DMS mutations sit) vs the binding partner (antigen, the receptor context). We derive:
  antibody chains = the complex JSON's authoritative ab_chains (restricted to chains present in the resolved PDB)
  antigen  chains = the complex JSON's authoritative ag_chains (restricted to chains present in the resolved PDB)
Antigen sequences (for the 40% leak clustering against SKEMPI/AbRank training antigens)
are read straight from the resolved PDB (label_seq numbering), reusing mut_spec.pdb_residues.
"""
from __future__ import annotations

import json
from collections import defaultdict

import config as C
from bench.lib.build_extra_pdb import resolve_pdb
from bench.lib.mut_spec import pdb_residues


def pdb_chain_residues(cid: str) -> dict:
    """{chain: [(resseq, aa1), ...] in ascending resseq} for the resolved complex PDB."""
    res = pdb_residues(cid)                      # {(chain,resseq): aa1} for the resolved PDB
    by_chain = defaultdict(list)
    for (ch, rs), aa in res.items():
        by_chain[ch].append((rs, aa))
    for ch in by_chain:
        by_chain[ch].sort()
    return dict(by_chain)


def ab_ag_chains(cid: str, df=None) -> tuple:
    """(antibody_chains, antigen_chains) for cid from the complex JSON's authoritative
    ab_chains/ag_chains (cleaned ids for FoldX complexes, original ids for the locally-built
    extras -- both match the resolved PDB's chain ids). NOT inferred from which chains carry
    mutations (DMS often scans only the heavy chain, which would mis-label the light chain
    as antigen). Restricted to chains actually present in the resolved PDB."""
    d = json.loads(C.complex_json_path(cid).read_text())
    present = set(pdb_chain_residues(cid).keys())
    ab = [c for c in d["ab_chains"] if c in present]
    ag = [c for c in d["ag_chains"] if c in present]
    return ab, ag


def antigen_seqs(cid: str, df) -> dict:
    """{chain: one_letter_seq} for the antigen chains of cid (for leak clustering)."""
    _ab, ag = ab_ag_chains(cid, df)
    cr = pdb_chain_residues(cid)
    return {c: "".join(aa for _rs, aa in cr[c]) for c in ag}
