#!/usr/bin/env python3
"""Build EXPANDED evaluation graphs for the DMS complexes.

Node set = the original interface nodes (antibody + antigen, from cache/graphs)
PLUS every antibody CDR residue that DMS scanned (mapped to the structure), even
if it is not at the interface. Edges are recomputed with the standard rule
(non-H atom-atom <= 4.5 A). Coordinates/atoms come from the cleaned complex PDB
(FoldX complexes) or the mmCIF (locally-built 6oge/5tru). Output ->
cache/dms_graphs/<cid>.pt. Labels are left empty (mask=0): DMS eval supplies the
labels via cache/dms_labels.json (indexed into THESE graphs).

Training is untouched (it keeps using the interface-only cache/graphs); only the
DMS validation/evaluation uses these expanded graphs.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=16G \
    .pixi/envs/default/bin/python -m jinddg.data_prep.build_dms_eval_graphs
"""
from __future__ import annotations

import sys
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.build_complex import MSE_FIX, TARGETS, collect_chain, download_cif
from jinddg.data_prep.dms_mapping import (_aligner, best_chain_map, cdr_offsets,
                                   chain_seqs_from_json, read_wt_vh_vl)

EDGE_CUTOFF = 4.5


def structure_residues(cid: str) -> dict:
    """{(chain, label_seq): (ca_xyz[3], nonH_atoms[Mx3], aa1)} for a complex."""
    out = {}
    pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if pdb.exists():
        model = gemmi.read_structure(str(pdb))[0]
        for ch in model:
            for res in ch:
                name = MSE_FIX.get(res.name, res.name)
                if name not in C.THREE_TO_ONE:
                    continue
                atoms = [[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()]
                if not atoms:
                    continue
                ca = next((a for a in res if a.name == "CA"), None)
                ca_xyz = ([ca.pos.x, ca.pos.y, ca.pos.z] if ca is not None
                          else list(np.mean(atoms, axis=0)))
                out[(ch.name, res.seqid.num)] = (
                    np.asarray(ca_xyz, float), np.asarray(atoms, float),
                    C.THREE_TO_ONE[name])
        return out
    # locally-built complex (6oge/5tru): rebuild from CIF + chain spec
    spec = next((t for t in TARGETS if t["cid"] == cid), None)
    if spec is None:
        return out
    model = gemmi.read_structure(str(download_cif(spec["pdb"])))[0]
    for ch in [c for c in (spec["ab_h"], spec["ab_l"]) if c] + list(spec["ag"]):
        for r in collect_chain(model, ch):
            out[(r["chain"], r["label_seq"])] = (r["ca"], r["atoms"], r["aa"])
    return out


def dms_scanned_residues(ab: str, cid: str, aligner) -> set:
    """Antibody (chain, label_seq) residues that DMS scanned and that map to the
    structure (identity match), regardless of interface membership."""
    vh, vl = read_wt_vh_vl(ab)
    chains = chain_seqs_from_json(cid)
    hb = best_chain_map(aligner, vh, chains) if vh else None
    lb = best_chain_map(aligner, vl, chains) if vl else None
    import pandas as pd
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    df = df[df["antibody_dir"] == ab]
    offsets = cdr_offsets(df, vh, vl)            # same per-CDR correction as labels
    out = set()
    for _, r in df.iterrows():
        dm = hb if r["chain"] == "H" else lb if r["chain"] == "L" else None
        qseq = vh if r["chain"] == "H" else vl
        try:
            qi = int(r["position"]) - 1 + offsets.get((r["chain"], r["cdr"]), 0)
        except ValueError:
            continue
        if dm is None or not qseq or not (0 <= qi < len(qseq)) or qseq[qi] != r["wt_aa"]:
            continue
        ch, _ls_list, qi2ls = dm
        ls = qi2ls.get(qi)
        if ls is not None:
            out.add((ch, ls))
    return out


def build_one(ab: str, cid: str, aligner) -> dict:
    base = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
    struct = structure_residues(cid)

    # node list: original interface nodes (keep side), then NEW dms-scanned ab residues
    nodes = []                       # (chain, label_seq, side)
    seen = set()
    for i in range(int(base["num_nodes"])):
        key = (base["node_chain"][i], int(base["node_label_seq"][i]))
        if key in struct and key not in seen:
            nodes.append((key[0], key[1], base["node_side"][i])); seen.add(key)
    n_iface = len(nodes)
    for (ch, ls) in sorted(dms_scanned_residues(ab, cid, aligner)):
        if (ch, ls) not in seen and (ch, ls) in struct:
            nodes.append((ch, ls, "ab")); seen.add((ch, ls))
    n = len(nodes)

    pos = np.array([struct[(c, l)][0] for c, l, _ in nodes], dtype=np.float32)
    aa_idx = np.array([C.aa_to_idx(struct[(c, l)][2]) for c, l, _ in nodes], dtype=np.int64)
    side = np.array([0 if s == "ab" else 1 for _, _, s in nodes], dtype=np.int64)

    # edges: non-H atom pair <= 4.5 A among all nodes
    atom_xyz, owner = [], []
    for ni, (c, l, _) in enumerate(nodes):
        for xyz in struct[(c, l)][1]:
            atom_xyz.append(xyz); owner.append(ni)
    atom_xyz = np.asarray(atom_xyz); owner = np.asarray(owner)
    best = {}
    pairs = cKDTree(atom_xyz).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pairs.size:
        oa, ob = owner[pairs[:, 0]], owner[pairs[:, 1]]
        m = oa != ob
        d = np.linalg.norm(atom_xyz[pairs[m, 0]] - atom_xyz[pairs[m, 1]], axis=1)
        for u, v, dist in zip(oa[m], ob[m], d):
            lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
            if (lo, hi) not in best or dist < best[(lo, hi)]:
                best[(lo, hi)] = float(dist)
    e_idx, e_dist, e_inter = [], [], []
    for (lo, hi), dist in best.items():
        e_idx.append((lo, hi)); e_dist.append(dist)
        e_inter.append(1.0 if side[lo] != side[hi] else 0.0)
    if e_idx:
        ei = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
        ea = torch.tensor([[e_dist[k], e_inter[k]] for k in range(len(e_idx))], dtype=torch.float32)
        edge_index = torch.cat([ei, ei.flip(0)], dim=1)
        edge_attr = torch.cat([ea, ea], dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    C.DMS_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    data = {
        "cid": cid, "num_nodes": n, "label_version": 2,
        "aa_idx": torch.from_numpy(aa_idx), "side": torch.from_numpy(side),
        "pos": torch.from_numpy(pos), "edge_index": edge_index, "edge_attr": edge_attr,
        # eval-only graph: labels come from cache/dms_labels.json (DMS), so [n,20] placeholders
        "y": torch.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=torch.int8),
        "mask": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),
        "node_chain": [c for c, _, _ in nodes],
        "node_label_seq": [l for _, l, _ in nodes],
        "node_side": [s for _, _, s in nodes],
        "node_aa": [struct[(c, l)][2] for c, l, _ in nodes],
    }
    torch.save(data, C.DMS_GRAPH_CACHE / f"{cid}.pt")
    return {"cid": cid, "n_iface": n_iface, "n_total": n,
            "n_added": n - n_iface, "n_edges": len(e_idx)}


def main() -> int:
    aligner = _aligner()
    ab2cid = C.dms_antibody_cids()
    tot_add = 0
    for ab, cid in sorted(ab2cid.items()):
        try:
            r = build_one(ab, cid, aligner)
            tot_add += r["n_added"]
            print(f"[dmsg] {ab:24s} {cid:14s} iface={r['n_iface']:3d} "
                  f"+dms={r['n_added']:3d} -> {r['n_total']:3d} nodes, {r['n_edges']} edges",
                  flush=True)
        except Exception as e:
            print(f"[dmsg] {ab} {cid} FAILED: {e}")
    print(f"[dmsg] done: {len(ab2cid)} expanded graphs, +{tot_add} CDR nodes added total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
