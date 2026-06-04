#!/usr/bin/env python3
"""DMS evaluation funnel at the RESIDUE level: of all residues DMS scanned, how
many map to the structure, how many are interface graph nodes (predictable), how
many are CDR-but-non-interface (no node), and how many fail position numbering.
Also the mutation-level counts (all-AA vs alanine at interface positions)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from data_prep.dms_mapping import (_aligner, best_chain_map, chain_seqs_from_json,
                                   read_wt_vh_vl)

USABLE = {"measured", "non_binding"}


def main() -> int:
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    ab2cid = C.dms_antibody_cids()
    df = df[df["antibody_dir"].isin(ab2cid)]
    aligner = _aligner()

    print("=== raw DMS rows (22 mapped antibodies) ===")
    print("total mutation rows:", len(df),
          " | by status:", df["binding_status"].value_counts().to_dict())

    # residue-level (unique position) classification
    pos_total = set()        # (ab, chain, pos)
    pos_numbering_off = set()
    pos_nonnode = set()      # maps to a structure residue but NOT an interface node
    pos_iface = set()        # interface graph node (predictable)
    mut_iface_all = 0        # usable mutations (all AAs) at interface positions
    mut_iface_ala = 0

    for ab, cid in ab2cid.items():
        g = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = g["node_aa"]
        vh, vl = read_wt_vh_vl(ab)
        chains = chain_seqs_from_json(cid)
        hb = best_chain_map(aligner, vh, chains) if vh else None
        lb = best_chain_map(aligner, vl, chains) if vl else None
        rows = df[df["antibody_dir"] == ab]
        for _, r in rows.iterrows():
            try:
                pos = int(r["position"])
            except ValueError:
                continue
            key = (ab, r["chain"], pos)
            pos_total.add(key)
            dm = hb if r["chain"] == "H" else lb if r["chain"] == "L" else None
            qseq = vh if r["chain"] == "H" else vl
            if dm is None or qseq == "" or not (0 <= pos - 1 < len(qseq)) \
                    or qseq[pos - 1] != r["wt_aa"]:
                pos_numbering_off.add(key)
                continue
            ch, _ls_list, qi2ls = dm
            ls = qi2ls.get(pos - 1)
            if ls is None:
                pos_numbering_off.add(key)
                continue
            node = node_of.get((ch, ls))
            if node is None or node_aa[node] != r["wt_aa"]:
                pos_nonnode.add(key)
                continue
            pos_iface.add(key)
            if r["binding_status"] in USABLE:
                mut_iface_all += 1
                if r["mt_aa"] == "A":
                    mut_iface_ala += 1

    # numbering_off / nonnode are per-position but a position may appear in
    # multiple rows; ensure mutual exclusivity by priority iface > nonnode > numbering
    pos_nonnode -= pos_iface
    pos_numbering_off -= (pos_iface | pos_nonnode)

    print("\n=== RESIDUE-level funnel (unique DMS positions) ===")
    print(f"DMS scanned residues (unique positions)      : {len(pos_total)}")
    print(f"  -> interface graph node (PREDICTABLE)      : {len(pos_iface)}   <= current eval is ~this")
    print(f"  -> CDR but NON-interface (no graph node)   : {len(pos_nonnode)}")
    print(f"  -> position-numbering mismatch (Kabat etc.): {len(pos_numbering_off)}")

    print("\n=== MUTATION-level (at interface positions) ===")
    print(f"usable mutations, ALL amino acids            : {mut_iface_all}")
    print(f"  of which alanine (current eval set)        : {mut_iface_ala}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
