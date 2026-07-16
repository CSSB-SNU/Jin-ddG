#!/usr/bin/env python3
"""Shared graph + ProteinMPNN-struct builder for the generic epistasis-DB source pipeline.

Reuses the EXACT SKEMPI helpers so node ordering / label_seq / backbone extraction match the
existing pipeline (attach_mpnn / attach_if / the frozen backbone all key nodes by (chain, label_seq)):
  * collect_chain (build_complex)        -> ordered residues w/ auth (num,icode), label_seq, ca, atoms
  * _build_edges  (build_skempi_graphs)  -> non-H atom pair <=4.5A edges + [dist, is_inter]
  * collect_chain_bb, reset_residue_idx  (build_mpnn_struct_skempi) -> N/CA/C/O + residue_idx

Interface rule = SKEMPI's: cross-side CA<=10A OR non-H atom<=6A, UNION every mutated residue.
Graph y/mask are PLACEHOLDERS (IGNORE/0) — the epistasis head uses the frozen backbone's own head +
per-variant ddG labels from JSON, so no baked node-AA labels are needed here.
"""
from __future__ import annotations

import numpy as np
import torch
import gemmi
from scipy.spatial import cKDTree

import config as C
from data_prep.build_complex import collect_chain
from data_prep.build_skempi_graphs import _build_edges
from data_prep.build_mpnn_struct_skempi import collect_chain_bb, reset_residue_idx


def _interface_sel(p1: list[dict], p2: list[dict]) -> dict:
    """{(chain,label_seq): res(+side)} for cross-side CA<=10A OR non-H atom<=6A (SKEMPI rule)."""
    sel: dict[tuple, dict] = {}
    if not p1 or not p2:
        return sel
    ca1 = np.array([r["ca"] for r in p1]); ca2 = np.array([r["ca"] for r in p2])
    hit1, hit2 = set(), set()
    for i, nbrs in enumerate(cKDTree(ca2).query_ball_point(ca1, r=10.0)):
        if nbrs:
            hit1.add(i); hit2.update(nbrs)
    at1 = np.vstack([r["atoms"] for r in p1]); at2 = np.vstack([r["atoms"] for r in p2])
    own1 = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(p1)])
    own2 = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(p2)])
    for k, nbrs in enumerate(cKDTree(at2).query_ball_point(at1, r=6.0)):
        if nbrs:
            hit1.add(int(own1[k])); hit2.update(int(own2[j]) for j in nbrs)
    for i in hit1:
        r = p1[i]; sel[(r["chain"], r["label_seq"])] = {**r, "side": 0}
    for i in hit2:
        r = p2[i]; sel[(r["chain"], r["label_seq"])] = {**r, "side": 1}
    return sel


def build_graph_and_struct(pdb_path, side_of: dict, mut_auth: set, cid: str):
    """pdb_path, side_of={chain:0/1}, mut_auth={(chain,auth_num,auth_icode)} -> dict result:
       {status, graph, mpnn, auth2ls, node_of, node_aa, n_nodes, n_mut_mapped, n_mut_unmapped}.
    graph = SKEMPI-schema graph dict (placeholder y/mask). mpnn = build_mpnn_struct_skempi schema.
    auth2ls[chain][(num,icode)] -> label_seq ; node_of[(chain,label_seq)] -> node index."""
    try:
        model = gemmi.read_structure(str(pdb_path))[0]
    except Exception as e:  # noqa: BLE001
        return {"status": f"read_err:{e}"}

    res_by_chain: dict[str, list[dict]] = {}
    for ch in side_of:
        rl = collect_chain(model, ch)
        if rl:
            res_by_chain[ch] = rl
    p1 = [r for ch in side_of if side_of[ch] == 0 for r in res_by_chain.get(ch, [])]
    p2 = [r for ch in side_of if side_of[ch] == 1 for r in res_by_chain.get(ch, [])]
    if not p1 or not p2:
        return {"status": "empty_partner"}

    auth2ls: dict[str, dict] = {}
    for ch, rl in res_by_chain.items():
        auth2ls[ch] = {(r["auth_num"], r["auth_icode"]): r["label_seq"] for r in rl}

    sel = _interface_sel(p1, p2)
    # UNION every mutated residue (so mutation nodes always present even if not at the interface)
    n_mut_unmapped = 0
    ls_by_chain = {ch: {r["label_seq"]: r for r in rl} for ch, rl in res_by_chain.items()}
    for (ch, num, icode) in mut_auth:
        ls = auth2ls.get(ch, {}).get((num, icode))
        if ls is None:
            n_mut_unmapped += 1
            continue
        if (ch, ls) not in sel:
            r = ls_by_chain[ch][ls]
            sel[(ch, ls)] = {**r, "side": side_of[ch]}
    if not sel:
        return {"status": "no_nodes"}

    keys = sorted(sel.keys(), key=lambda k: (sel[k]["side"], k[0], k[1]))
    node_of = {k: i for i, k in enumerate(keys)}
    nodes = [sel[k] for k in keys]
    n = len(nodes)
    edge_index, edge_attr = _build_edges(nodes)

    y = np.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=np.int8)      # placeholders
    mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
    graph = {
        "cid": cid, "num_nodes": n, "label_version": 2,
        "aa_idx": torch.tensor([C.aa_to_idx(nd["aa"]) for nd in nodes], dtype=torch.long),
        "side": torch.tensor([nd["side"] for nd in nodes], dtype=torch.long),
        "pos": torch.tensor(np.array([nd["ca"] for nd in nodes]), dtype=torch.float32),
        "edge_index": edge_index, "edge_attr": edge_attr,
        "y": torch.from_numpy(y), "mask": torch.from_numpy(mask),
        "node_chain": [nd["chain"] for nd in nodes],
        "node_label_seq": [int(nd["label_seq"]) for nd in nodes],
        "node_side": ["ab" if nd["side"] == 0 else "ag" for nd in nodes],
        "node_aa": [nd["aa"] for nd in nodes],
    }

    # ProteinMPNN backbone struct (same iteration as build_mpnn_struct_skempi.build_one)
    Xs, res_nb, chain_enc, seq_map = [], [], [], {}
    row = 0
    for ci, ch in enumerate(side_of):
        rl = collect_chain_bb(model, ch)
        for k, r in enumerate(rl):
            Xs.append(r["X"]); res_nb.append(k + 1); chain_enc.append(ci + 1)
            seq_map[(ch, r["label_seq"])] = row; row += 1
    mpnn = None
    if Xs:
        X = torch.from_numpy(np.stack(Xs))
        mpnn = {"cid": cid, "X": X,
                "residue_idx": reset_residue_idx(torch.tensor(res_nb, dtype=torch.long)).long(),
                "chain_enc": torch.tensor(chain_enc, dtype=torch.long),
                "mask": torch.ones(X.shape[0], dtype=torch.float32), "seq_map": seq_map}

    residue_map = {ch: [[r["label_seq"], r["auth_num"], r["auth_icode"], r["resname"]] for r in rl]
                   for ch, rl in res_by_chain.items()}
    return {"status": "ok", "graph": graph, "mpnn": mpnn, "auth2ls": auth2ls,
            "node_of": node_of, "node_aa": graph["node_aa"], "residue_map": residue_map,
            "n_nodes": n, "n_mut_unmapped": n_mut_unmapped}
