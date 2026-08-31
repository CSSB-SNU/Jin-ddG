#!/usr/bin/env python3
"""Featurise a NEW complex of an external benchmark (`data_prep/build_ext_bench.py`) for OUR model:
residue graph + ProteinMPNN encoder inputs + inverse-folding logits.

The flu cids already carry all three from the ddg_sources collection, so in practice this runs for
the HER2 complex only. Everything is derived from the universe's own PDB, so the node addressing
(chain, label_seq) is the SAME one the external arms use -- no re-mapping anywhere.

  graph        cache/ext_graphs/<cid>.pt   nodes = interface residues (non-H pair <= 6 A OR CA-CA
                                           <= 10 A across the ab/ag boundary -- the TRAINING rule)
                                           UNION every position mutated
                                           by the benchmark; edges = the standard 4.5 A rule; y/mask
                                           are empty placeholders (labels come from the universe).
  mpnn_struct  cache/ext_mpnn_struct/<cid>.pt   X[L,4,3] N/CA/C/O + residue_idx/chain_enc/mask/seq_map
  if_logits    cache/ext_if_logits/<cid>.pt     bound + unbound[L,20] (2-block ab/ag split)

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G -t 40 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_ext_ours_feats.py --name her2
"""
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from bench.lib.ext_multi import load_ext_universe

EDGE_CUTOFF = 4.5          # EDGE rule (unchanged)
NODE_HEAVY, NODE_CA = 6.0, 10.0   # NODE rule, matches training (heavy<=6 OR CA-CA<=10)
BB = ("N", "CA", "C", "O")
EXT_GRAPHS = C.CACHE_DIR / f"ext_graphs{C.GRAPH_NS}"
EXT_MPNN = C.CACHE_DIR / "ext_mpnn_struct"
EXT_IF = C.CACHE_DIR / "ext_if_logits"


def read_pdb(pdb: Path):
    """-> OrderedDict {(chain, resseq): {"aa":one-letter, "atoms":[(name, xyz)]}} in file order.
    Only the 20 standard residues survive; altloc keeps the first occurrence of each atom name."""
    res = OrderedDict()
    for ln in open(pdb):
        if not ln.startswith("ATOM"):
            continue
        aa = C.THREE_TO_ONE.get(ln[17:20].strip())
        if aa is None:
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        key = (ln[21], int(ln[22:26]))
        e = res.setdefault(key, {"aa": aa, "atoms": OrderedDict()})
        name = ln[12:16].strip()
        if ln[76:78].strip() == "H" or name.startswith("H"):
            continue
        e["atoms"].setdefault(name, (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return res


def build_graph(cid, pdb, ab, ag, mut_sites, context_radius=None):
    if context_radius is None:
        context_radius = 6.0 if C.GRAPH_NS == "_ctx6" else 0.0
    res = read_pdb(Path(pdb))
    side_of = {k: ("ab" if k[0] in ab else "ag" if k[0] in ag else None) for k in res}
    keys = [k for k in res if side_of[k] is not None and "CA" in res[k]["atoms"]]

    def cross_within(cut, ca_only):
        """Residues on BOTH sides with a cross-boundary contact inside `cut`."""
        xyz, owner = [], []
        for i, k in enumerate(keys):
            for v in ([res[k]["atoms"]["CA"]] if ca_only else res[k]["atoms"].values()):
                xyz.append(v); owner.append(i)
        xyz = np.asarray(xyz, float); owner = np.asarray(owner)
        pairs = cKDTree(xyz).query_pairs(r=cut, output_type="ndarray")
        oa, ob = owner[pairs[:, 0]], owner[pairs[:, 1]]
        m = oa != ob
        out = set()
        for u, v in zip(oa[m], ob[m]):
            if side_of[keys[u]] != side_of[keys[v]]:
                out.add(keys[u]); out.add(keys[v])
        return out

    # NODE rule = the TRAINING rule, verified to reproduce cache/graphs node sets exactly on 8
    # cids: heavy-atom <= 6 A OR CA-CA <= 10 A across the ab/ag boundary. It is deliberately
    # WIDER than the 4.5 A EDGE rule -- this file previously reused EDGE_CUTOFF for both, which
    # cut ~40% of the interface nodes and made every external/PD-L1 graph narrower than training.
    iface = cross_within(NODE_HEAVY, False) | cross_within(NODE_CA, True)
    core = [k for k in keys if k in iface or k in mut_sites]
    missing = sorted(s for s in mut_sites if s not in set(core))
    if missing:
        raise ValueError(f"{cid}: mutated sites absent from the structure: {missing[:5]}")

    # CONTEXT SHELL (context_radius > 0, the ctx6 generation): the nodes above stay the TARGETS in
    # their original order, and every other residue within `context_radius` (heavy atom) of one is
    # APPENDED with no label. Built in-memory here for structures that have no cached graph (the
    # PD-L1 de-novo designs), matching -m jinddg.data_prep.build_context_graphs for the cached ones -- if
    # this is skipped, a de-novo design is scored on a graph narrower than the model was trained on.
    nodes = list(core)
    if context_radius and context_radius > 0:
        core_set = set(core)
        cxyz, cown = [], []
        for i, k in enumerate(keys):
            for v in res[k]["atoms"].values():
                cxyz.append(v); cown.append(i)
        cxyz = np.asarray(cxyz, float); cown = np.asarray(cown)
        tgt = np.concatenate([np.asarray(list(res[k]["atoms"].values()), float) for k in core])
        hit = cKDTree(cxyz).query_ball_point(tgt, context_radius)
        near = {int(i) for h in hit for i in cown[np.asarray(h, dtype=int)]} if len(hit) else set()
        nodes += sorted(k for k in (keys[i] for i in near)
                        if k not in core_set and all(b in res[k]["atoms"] for b in BB))
    n_core = len(core)
    pos_of = {k: i for i, k in enumerate(nodes)}

    # edges among the SELECTED nodes only (recompute; the full-structure pass above was for the
    # interface test and mixes in residues that are not nodes)
    xyz2, own2 = [], []
    for i, k in enumerate(nodes):
        for v in res[k]["atoms"].values():
            xyz2.append(v); own2.append(i)
    xyz2 = np.asarray(xyz2, float); own2 = np.asarray(own2)
    best = {}
    pr = cKDTree(xyz2).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pr.size:
        a2, b2 = own2[pr[:, 0]], own2[pr[:, 1]]
        mm = a2 != b2
        d = np.linalg.norm(xyz2[pr[mm, 0]] - xyz2[pr[mm, 1]], axis=1)
        for u, v, dist in zip(a2[mm], b2[mm], d):
            lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
            if (lo, hi) not in best or dist < best[(lo, hi)]:
                best[(lo, hi)] = float(dist)
    side = np.array([0 if side_of[k] == "ab" else 1 for k in nodes], dtype=np.int64)
    ei = torch.tensor([[lo, hi] for lo, hi in best], dtype=torch.long).t().contiguous()
    ea = torch.tensor([[dist, 1.0 if side[lo] != side[hi] else 0.0]
                       for (lo, hi), dist in best.items()], dtype=torch.float32)
    n = len(nodes)
    d = {"cid": cid, "num_nodes": n, "label_version": 2, "n_core": n_core,
         "aa_idx": torch.tensor([C.aa_to_idx(res[k]["aa"]) for k in nodes], dtype=torch.long),
         "side": torch.from_numpy(side),
         "pos": torch.tensor([res[k]["atoms"]["CA"] for k in nodes], dtype=torch.float32),
         "edge_index": torch.cat([ei, ei.flip(0)], 1), "edge_attr": torch.cat([ea, ea], 0),
         "y": torch.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=torch.int8),
         "mask": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),
         "node_chain": [k[0] for k in nodes], "node_label_seq": [k[1] for k in nodes],
         "node_side": [side_of[k] for k in nodes], "node_aa": [res[k]["aa"] for k in nodes]}
    return d, len(iface), len(best), pos_of


def build_mpnn_struct(cid, pdb, ab, ag):
    """ProteinMPNN encoder inputs over the ab chains then the ag chains (the cid's own chain order),
    residue_idx numbered sequentially with the standard +100 gap between chains.

    Structure-level, not graph-level: it covers the WHOLE complex, so it is unaffected by the
    context shell and serves both generations."""
    res = read_pdb(Path(pdb))
    order = list(ab) + list(ag)
    by_chain = defaultdict(list)
    for k in res:
        if k[0] in order and all(b in res[k]["atoms"] for b in BB):
            by_chain[k[0]].append(k)
    X, aa, ridx, cenc, seq_map = [], [], [], [], {}
    off, row = 0, 0
    for ci, ch in enumerate(order):
        for j, k in enumerate(sorted(by_chain[ch], key=lambda t: t[1])):
            X.append([res[k]["atoms"][b] for b in BB])
            aa.append(C.aa_to_idx(res[k]["aa"]))
            ridx.append(off + j); cenc.append(ci + 1)
            seq_map[k] = row; row += 1
        off += len(by_chain[ch]) + 100
    return {"cid": cid, "X": torch.tensor(X, dtype=torch.float32),
            "aa": torch.tensor(aa, dtype=torch.long),
            "residue_idx": torch.tensor(ridx, dtype=torch.long),
            "chain_enc": torch.tensor(cenc, dtype=torch.long),
            "mask": torch.ones(len(aa), dtype=torch.float32), "seq_map": seq_map}


def build_if(struct, ab, ag, dev):
    """bound + 2-block unbound log-probs, mirroring data_prep/build_if_logits.py."""
    from jinddg.data_prep.build_if_logits import build_model, logp
    model = build_model(dev)
    X = struct["X"].to(dev); mask = struct["mask"].to(dev)
    ridx = struct["residue_idx"].to(dev); cenc = struct["chain_enc"].to(dev)
    bound = logp(model, X, mask, ridx, cenc)
    inv = {row: ch for (ch, _ls), row in struct["seq_map"].items()}
    chain_of = [inv[i] for i in range(X.shape[0])]
    unbound = torch.zeros(X.shape[0], 20, dtype=torch.float32)
    for grp in (set(ab), set(ag)):
        sel = torch.tensor([c in grp for c in chain_of], dtype=torch.bool, device=X.device)
        if sel.sum():
            unbound[sel.nonzero(as_tuple=True)[0].cpu()] = logp(
                model, X[sel], mask[sel], ridx[sel], cenc[sel])
    return {"cid": struct["cid"], "bound": bound, "unbound": unbound,
            "seq_map": struct["seq_map"], "feat_version": 1,
            "n_chains": int(cenc.max()), "unbound_mode": "2block"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    by_cid, cids, name = load_ext_universe(a.name)
    for d in (EXT_GRAPHS, EXT_MPNN, EXT_IF):
        d.mkdir(parents=True, exist_ok=True)

    for cid, spec in cids.items():
        if spec.get("graph") and not a.force:
            print(f"[extfeat] {cid}: already featurised by ddg_sources, skipping", flush=True)
            continue
        sites = {(m["chain"], int(m["label_seq"])) for c in by_cid[cid] for m in c["muts"]}
        g, n_iface, n_edge, _ = build_graph(cid, spec["pdb"], spec["ab"], spec["ag"], sites)
        torch.save(g, EXT_GRAPHS / f"{cid}.pt")
        st = build_mpnn_struct(cid, spec["pdb"], spec["ab"], spec["ag"])
        torch.save(st, EXT_MPNN / f"{cid}.pt")
        torch.save(build_if(st, spec["ab"], spec["ag"], dev), EXT_IF / f"{cid}.pt")
        print(f"[extfeat] {cid}: {g['num_nodes']} nodes ({n_iface} interface, "
              f"{len(sites)} mutated sites), {n_edge} edges, L={st['X'].shape[0]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
