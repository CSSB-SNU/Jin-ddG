#!/usr/bin/env python3
"""FoldX-target row universe for BA-DDG pseudo-labelling.

One row per (cid, node, aa_idx) cell that FoldX labelled in cache/graphs_reg — i.e. exactly the
cells the best model trains on in reg mode. Each row is addressed by (chain, label_seq, wt_aa,
mt_aa) like the DMS benchmark rows, so bench.predict_ba can score it with the SAME inference
engine (just a different row universe). Columns mirror bench.lib.rows.build_rows() minus exp_*.

foldx_ab_ag(cid) derives antibody/antigen chains from the graph's node_side (always present in
the cache), so BA-DDG can be run over ANY FoldX complex without relying on the complex JSON.
"""
from __future__ import annotations

import pandas as pd
import torch

import config as C

COLS = ["cid", "chain", "label_seq", "wt_aa", "mt_aa", "node_idx", "aa_idx"]


def _load(p):
    """torch.load robust to the BA-DDG env's torch version (weights_only kwarg may be absent)."""
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(p, map_location="cpu")


def foldx_reg_cids() -> list[str]:
    """All reg-train cids (cache/graphs_reg/*.pt), minus the excluded buggy scFv complexes."""
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    return sorted(p.stem for p in C.REG_GRAPH_CACHE.glob("*.pt") if p.stem not in excl)


def foldx_ab_ag(cid: str) -> tuple[list[str], list[str]]:
    """(antibody_chains, antigen_chains) from the graph's per-node side labels ('ab' vs other).
    Order-preserving, deduplicated. Restricted to chains present as graph nodes."""
    d = _load(C.REG_GRAPH_CACHE / f"{cid}.pt")
    ab, ag = [], []
    for ch, side in zip(d["node_chain"], d["node_side"]):
        tgt = ab if str(side) == "ab" else ag
        if ch not in tgt:
            tgt.append(ch)
    return ab, ag


def build_foldx_reg_rows(cids: list[str] | None = None) -> pd.DataFrame:
    """One row per FoldX-labelled cell (mask>0) in cache/graphs_reg over `cids` (default: all)."""
    if cids is None:
        cids = foldx_reg_cids()
    rows = []
    for cid in cids:
        p = C.REG_GRAPH_CACHE / f"{cid}.pt"
        if not p.exists():
            continue
        d = _load(p)
        mask = d["mask"]
        chains, lss, aas = d["node_chain"], d["node_label_seq"], d["node_aa"]
        for i, aa in (mask > 0).nonzero(as_tuple=False).tolist():
            rows.append({"cid": cid, "chain": chains[i], "label_seq": int(lss[i]),
                         "wt_aa": aas[i], "mt_aa": C.AA_ORDER[aa],
                         "node_idx": int(i), "aa_idx": int(aa)})
    return pd.DataFrame(rows, columns=COLS)


if __name__ == "__main__":
    cids = foldx_reg_cids()
    df = build_foldx_reg_rows(cids[:20])
    print(f"reg cids: {len(cids)}  rows(first 20 cids): {len(df)}")
    print(df.head(5).to_string())
    if len(cids):
        print("ab/ag example:", cids[0], foldx_ab_ag(cids[0]))
