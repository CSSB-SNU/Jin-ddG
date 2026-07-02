#!/usr/bin/env python3
"""ALL-NODE row universe for BA-cycle input-FEATURE computation.

Unlike bench.lib.rows_foldx (which emits only FoldX-labelled cells, mask>0), this emits ONE row
per (cid, node, mt_aa) for EVERY graph node and EVERY non-WT amino acid -- the full per-residue
saturation needed to build a [N,20] input feature (BA-cycle ddG) over a graph cache. Generic over
the cache dir so it serves both the SAbDab train graphs (cache/graphs_reg) and the DMS eval graphs
(cache/dms_graphs). Each row is addressed by (chain, label_seq, wt_aa, mt_aa) -- the SAME schema as
rows_foldx / the DMS benchmark -- so bench.predict_ba scores it with the identical inference engine.

allnode_ab_ag(cid, cache_dir) generalizes rows_foldx.foldx_ab_ag (which hardcoded graphs_reg): it
derives antibody/antigen chains from the graph's per-node `node_side`, working over ANY graph cache.
"""
from __future__ import annotations

from pathlib import Path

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


def foldx_all_cids() -> list[str]:
    """All SAbDab reg-train cids (cache/graphs_reg/*.pt), minus the excluded buggy scFv complexes."""
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    return sorted(p.stem for p in C.REG_GRAPH_CACHE.glob("*.pt") if p.stem not in excl)


def dms_all_cids() -> list[str]:
    """All DMS eval-graph cids (cache/dms_graphs/*.pt)."""
    return sorted(p.stem for p in C.DMS_GRAPH_CACHE.glob("*.pt"))


def allnode_ab_ag(cid: str, cache_dir: Path) -> tuple[list[str], list[str]]:
    """(antibody_chains, antigen_chains) from the graph's per-node side labels ('ab' vs other).
    Order-preserving, deduplicated. Restricted to chains present as graph nodes. Generic over the
    graph cache dir (cache/graphs_reg for SAbDab, cache/dms_graphs for DMS)."""
    d = _load(Path(cache_dir) / f"{cid}.pt")
    ab, ag = [], []
    for ch, side in zip(d["node_chain"], d["node_side"]):
        tgt = ab if str(side) == "ab" else ag
        if ch not in tgt:
            tgt.append(ch)
    return ab, ag


def build_allnode_rows(cids: list[str], cache_dir: Path) -> pd.DataFrame:
    """One row per (node, non-WT aa) cell over `cids` in `cache_dir` -- the full per-residue
    saturation (vs rows_foldx's mask>0 subset). The WT self-column (AA_ORDER[aa] == node_aa) is
    skipped (no WT->WT mutation; the BA-cycle engine drops it anyway)."""
    cache_dir = Path(cache_dir)
    rows = []
    for cid in cids:
        p = cache_dir / f"{cid}.pt"
        if not p.exists():
            continue
        d = _load(p)
        n = int(d["num_nodes"])
        chains, lss, aas = d["node_chain"], d["node_label_seq"], d["node_aa"]
        for i in range(n):
            wt = aas[i]
            for aa in range(C.N_TARGETS):
                if C.AA_ORDER[aa] == wt:           # skip WT self-column (no WT->WT mutation)
                    continue
                rows.append({"cid": cid, "chain": chains[i], "label_seq": int(lss[i]),
                             "wt_aa": wt, "mt_aa": C.AA_ORDER[aa],
                             "node_idx": int(i), "aa_idx": int(aa)})
    return pd.DataFrame(rows, columns=COLS)


if __name__ == "__main__":
    fc = foldx_all_cids()
    dc = dms_all_cids()
    print(f"foldx_all cids: {len(fc)}  dms_all cids: {len(dc)}")
    df = build_allnode_rows(fc[:5], C.REG_GRAPH_CACHE)
    print(f"foldx_all rows (first 5 cids): {len(df)}")
    print(df.head(5).to_string())
    if dc:
        dd = build_allnode_rows(dc[:1], C.DMS_GRAPH_CACHE)
        print(f"dms_all rows (first 1 cid): {len(dd)}")
        print("ab/ag example:", dc[0], allnode_ab_ag(dc[0], C.DMS_GRAPH_CACHE))
