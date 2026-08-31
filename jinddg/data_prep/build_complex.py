#!/usr/bin/env python3
"""Build interface graphs for DMS antibody-antigen complexes that are NOT in the
SAbDab/FoldX cache: 6oge (Trastuzumab + Pertuzumab + HER2) and 5tru (Ipilimumab
+ CTLA-4). Self-contained -- no FoldX pipeline dependency.

Per target it: downloads the mmCIF, keeps the specified antibody/antigen chains,
strips waters / hetero / hydrogens (MSE->MET), renumbers each chain to a gap-free
1..n label_seq, builds the interface graph with the SAME rule as FoldX
12_cache_graphs (node: cross-type CA<=10A OR non-H<=6A; edge: non-H<=4.5A), and
attaches the EGNN inputs (CA coords + aa/side features, bidirectional edges).
Output: cache/graphs/<cid>.pt (labels masked -- DMS provides eval labels) and
cache/extra/<cid>.json (residue_map for dms_mapping).

  # confirm chains (prints per-chain length + identity to the antibody VH/VL):
  srun ... pixi run python -m jinddg.data_prep.build_complex --inspect 5tru ABC111_Ipilimumab
  # build all three:
  srun ... pixi run python -m jinddg.data_prep.build_complex --build
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.dms_mapping import _aligner, read_wt_vh_vl

RCSB_CIF = "https://files.rcsb.org/download/{}.cif"
MSE_FIX = {"MSE": "MET"}

# cid -> build spec. ag = antigen chain id(s).
TARGETS = [
    {"cid": "6oge_BC_A", "pdb": "6oge", "ab_h": "B", "ab_l": "C", "ag": ["A"],
     "antibody": "ABC102_Pertuzumab"},
    {"cid": "6oge_DE_A", "pdb": "6oge", "ab_h": "D", "ab_l": "E", "ag": ["A"],
     "antibody": "ABC101_Trastuzumab"},
    {"cid": "5tru_HL_C", "pdb": "5tru", "ab_h": "H", "ab_l": "L", "ag": ["C"],
     "antibody": "ABC111_Ipilimumab"},
]


def download_cif(pdb: str) -> Path:
    C.ensure_extra_dirs()
    out = C.EXTRA_CIF / f"{pdb.lower()}.cif"
    if not out.exists():
        url = RCSB_CIF.format(pdb.upper())
        print(f"[build] downloading {url}")
        urllib.request.urlretrieve(url, out)
    return out


def collect_chain(model, chain_id: str):
    """Ordered standard-AA residues of one chain -> list of dicts with a gap-free
    1..n label_seq, identity, CA xyz, and non-H atom coords."""
    res_out = []
    ch = next((c for c in model if c.name == chain_id), None)
    if ch is None:
        return res_out
    label = 0
    for res in ch:
        name = MSE_FIX.get(res.name, res.name)
        if name not in C.THREE_TO_ONE:           # skip waters / ligands / glycans
            continue
        label += 1
        atoms = [a for a in res if not a.is_hydrogen()]
        if not atoms:
            continue
        ca = next((a for a in res if a.name == "CA"), None)
        ca_xyz = ([ca.pos.x, ca.pos.y, ca.pos.z] if ca is not None
                  else list(np.mean([[a.pos.x, a.pos.y, a.pos.z]
                                     for a in atoms], axis=0)))
        res_out.append({
            "chain": chain_id, "label_seq": label,
            "auth_num": res.seqid.num, "auth_icode": res.seqid.icode.strip(),
            "resname": name, "aa": C.THREE_TO_ONE[name],
            "ca": np.asarray(ca_xyz, float),
            "atoms": np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in atoms],
                                float),
        })
    return res_out


def chain_seq(model, chain_id: str) -> str:
    return "".join(r["aa"] for r in collect_chain(model, chain_id))


def build_from_cif(model, ab_chains: list, ag_chains: list, cid: str) -> dict:
    """Build an interface graph dict from an ALREADY-LOADED gemmi model + explicit
    ab/ag chain ids. Same node/edge logic as build_one (cross-type CA<=10A OR non-H<=6A
    nodes; non-H<=4.5A edges; edge_attr=[min_nonH_dist, is_inter]) but no download/save.
    y/mask are placeholders (no per-residue labels for a locally built complex)."""
    ab_res, ag_res = [], []
    for c in ab_chains:
        ab_res += collect_chain(model, c)
    for c in ag_chains:
        ag_res += collect_chain(model, c)
    if not ab_res or not ag_res:
        raise RuntimeError(f"{cid}: empty ab/ag ({len(ab_res)}/{len(ag_res)})")

    ab_hit, ag_hit = set(), set()
    ab_ca = np.array([r["ca"] for r in ab_res]); ag_ca = np.array([r["ca"] for r in ag_res])
    for ai, nbrs in enumerate(cKDTree(ag_ca).query_ball_point(ab_ca, r=10.0)):
        if nbrs:
            ab_hit.add(ai); ag_hit.update(nbrs)
    ab_at = np.vstack([r["atoms"] for r in ab_res])
    ag_at = np.vstack([r["atoms"] for r in ag_res])
    ab_own = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(ab_res)])
    ag_own = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(ag_res)])
    for k, nbrs in enumerate(cKDTree(ag_at).query_ball_point(ab_at, r=6.0)):
        if nbrs:
            ab_hit.add(int(ab_own[k])); ag_hit.update(int(ag_own[j]) for j in nbrs)
    if not ab_hit or not ag_hit:
        raise RuntimeError(f"{cid}: no interface nodes")

    ab_sel = sorted(ab_hit, key=lambda i: (ab_res[i]["chain"], ab_res[i]["label_seq"]))
    ag_sel = sorted(ag_hit, key=lambda i: (ag_res[i]["chain"], ag_res[i]["label_seq"]))
    nodes = [{**ab_res[i], "side": "ab"} for i in ab_sel] + \
            [{**ag_res[i], "side": "ag"} for i in ag_sel]
    n = len(nodes)

    atom_xyz, owner = [], []
    for ni, nd in enumerate(nodes):
        for xyz in nd["atoms"]:
            atom_xyz.append(xyz); owner.append(ni)
    atom_xyz = np.asarray(atom_xyz); owner = np.asarray(owner)
    pairs = cKDTree(atom_xyz).query_pairs(r=4.5, output_type="ndarray")
    best = {}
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
        e_inter.append(1.0 if nodes[lo]["side"] != nodes[hi]["side"] else 0.0)
    if e_idx:
        ei = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
        ea = torch.tensor([[e_dist[k], e_inter[k]] for k in range(len(e_idx))],
                          dtype=torch.float32)
        edge_index = torch.cat([ei, ei.flip(0)], dim=1)
        edge_attr = torch.cat([ea, ea], dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    pos = torch.tensor(np.array([nd["ca"] for nd in nodes]), dtype=torch.float32)
    return {
        "cid": cid, "num_nodes": n,
        "aa_idx": torch.tensor([C.aa_to_idx(nd["aa"]) for nd in nodes], dtype=torch.long),
        "side": torch.tensor([0 if nd["side"] == "ab" else 1 for nd in nodes], dtype=torch.long),
        "pos": pos, "edge_index": edge_index, "edge_attr": edge_attr,
        "y": torch.full((n,), C.IGNORE_INDEX, dtype=torch.long),
        "mask": torch.zeros(n, dtype=torch.float32),
        "node_chain": [nd["chain"] for nd in nodes],
        "node_label_seq": [nd["label_seq"] for nd in nodes],
        "node_side": [nd["side"] for nd in nodes],
        "node_aa": [nd["aa"] for nd in nodes],
        "n_ab": len(ab_sel), "n_ag": len(ag_sel), "n_inter": int(sum(e_inter)),
    }


def build_one(spec: dict) -> dict:
    cif = download_cif(spec["pdb"])
    model = gemmi.read_structure(str(cif))[0]
    ab_chains = [c for c in (spec["ab_h"], spec["ab_l"]) if c]
    ag_chains = list(spec["ag"])

    ab_res, ag_res = [], []
    for c in ab_chains:
        ab_res += collect_chain(model, c)
    for c in ag_chains:
        ag_res += collect_chain(model, c)
    if not ab_res or not ag_res:
        raise RuntimeError(f"{spec['cid']}: empty ab/ag ({len(ab_res)}/{len(ag_res)})")

    # ---- node selection: cross-type CA<=10A OR non-H<=6A (mirror 12_cache_graphs)
    ab_hit, ag_hit = set(), set()
    ab_ca = np.array([r["ca"] for r in ab_res]); ag_ca = np.array([r["ca"] for r in ag_res])
    for ai, nbrs in enumerate(cKDTree(ag_ca).query_ball_point(ab_ca, r=10.0)):
        if nbrs:
            ab_hit.add(ai); ag_hit.update(nbrs)
    ab_at = np.vstack([r["atoms"] for r in ab_res])
    ag_at = np.vstack([r["atoms"] for r in ag_res])
    ab_own = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(ab_res)])
    ag_own = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(ag_res)])
    for k, nbrs in enumerate(cKDTree(ag_at).query_ball_point(ab_at, r=6.0)):
        if nbrs:
            ab_hit.add(int(ab_own[k])); ag_hit.update(int(ag_own[j]) for j in nbrs)
    if not ab_hit or not ag_hit:
        raise RuntimeError(f"{spec['cid']}: no interface nodes")

    ab_sel = sorted(ab_hit, key=lambda i: (ab_res[i]["chain"], ab_res[i]["label_seq"]))
    ag_sel = sorted(ag_hit, key=lambda i: (ag_res[i]["chain"], ag_res[i]["label_seq"]))
    nodes = [{**ab_res[i], "side": "ab"} for i in ab_sel] + \
            [{**ag_res[i], "side": "ag"} for i in ag_sel]
    n = len(nodes)

    # ---- edges: non-H atom pair <= 4.5A among selected nodes
    atom_xyz, owner = [], []
    for ni, nd in enumerate(nodes):
        for xyz in nd["atoms"]:
            atom_xyz.append(xyz); owner.append(ni)
    atom_xyz = np.asarray(atom_xyz); owner = np.asarray(owner)
    pairs = cKDTree(atom_xyz).query_pairs(r=4.5, output_type="ndarray")
    best = {}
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
        e_inter.append(1.0 if nodes[lo]["side"] != nodes[hi]["side"] else 0.0)

    if e_idx:
        ei = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
        ea = torch.tensor([[e_dist[k], e_inter[k]] for k in range(len(e_idx))],
                          dtype=torch.float32)
        edge_index = torch.cat([ei, ei.flip(0)], dim=1)
        edge_attr = torch.cat([ea, ea], dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    pos = torch.tensor(np.array([nd["ca"] for nd in nodes]), dtype=torch.float32)
    data = {
        "cid": spec["cid"], "num_nodes": n,
        "aa_idx": torch.tensor([C.aa_to_idx(nd["aa"]) for nd in nodes], dtype=torch.long),
        "side": torch.tensor([0 if nd["side"] == "ab" else 1 for nd in nodes], dtype=torch.long),
        "pos": pos, "edge_index": edge_index, "edge_attr": edge_attr,
        "y": torch.full((n,), C.IGNORE_INDEX, dtype=torch.long),   # no FoldX labels
        "mask": torch.zeros(n, dtype=torch.float32),               # eval-only complex
        "node_chain": [nd["chain"] for nd in nodes],
        "node_label_seq": [nd["label_seq"] for nd in nodes],
        "node_side": [nd["side"] for nd in nodes],
        "node_aa": [nd["aa"] for nd in nodes],
    }
    C.ensure_dirs(); C.ensure_extra_dirs()
    torch.save(data, C.GRAPH_CACHE / f"{spec['cid']}.pt")

    # residue_map (ALL kept residues, for dms_mapping alignment) + JSON contract
    residue_map = {}
    for c in ab_chains + ag_chains:
        residue_map[c] = [[r["label_seq"], r["auth_num"], r["auth_icode"], r["resname"]]
                          for r in collect_chain(model, c)]
    meta = {"cid": spec["cid"], "status": "ok", "numbering": "label_seq",
            "ab_chains": ab_chains, "ag_chains": ag_chains, "scfv": False,
            "residue_map": residue_map}
    (C.EXTRA_DIR / f"{spec['cid']}.json").write_text(json.dumps(meta))
    n_inter = int(sum(e_inter))
    return {"cid": spec["cid"], "n_nodes": n, "n_ab": len(ab_sel),
            "n_ag": len(ag_sel), "n_edges": len(e_idx), "n_inter": n_inter}


def inspect(pdb: str, antibody: str) -> None:
    cif = download_cif(pdb)
    model = gemmi.read_structure(str(cif))[0]
    vh, vl = read_wt_vh_vl(antibody)
    aligner = _aligner()

    def ident(target, query):
        if not target or not query:
            return 0.0
        aln = aligner.align(target, query)[0]
        nid = sum(1 for (ts, te), (qs, _qe) in zip(*aln.aligned)
                  for off in range(te - ts) if target[ts + off] == query[qs + off])
        return nid / len(query)

    print(f"[inspect] {pdb} vs {antibody}  (VH len {len(vh)}, VL len {len(vl)})")
    for ch in model:
        seq = chain_seq(model, ch.name)
        if not seq:
            continue
        print(f"  chain {ch.name:2s} len={len(seq):4d}  "
              f"VHid={ident(seq, vh):.2f}  VLid={ident(seq, vl):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", nargs=2, metavar=("PDB", "ANTIBODY"))
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.inspect:
        inspect(a.inspect[0], a.inspect[1])
        return 0
    if a.build:
        for spec in TARGETS:
            try:
                r = build_one(spec)
                print(f"[build] {r['cid']}: nodes {r['n_nodes']} "
                      f"(ab {r['n_ab']}/ag {r['n_ag']}), edges {r['n_edges']} "
                      f"(inter {r['n_inter']})  antibody={spec['antibody']}")
            except Exception as e:
                print(f"[build] {spec['cid']}: FAILED -> {e}")
        return 0
    ap.error("use --inspect PDB ANTIBODY  or  --build")


if __name__ == "__main__":
    raise SystemExit(main())
