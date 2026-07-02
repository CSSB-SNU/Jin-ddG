#!/usr/bin/env python3
"""Build COMPANION atom-level graphs for the hierarchical (GatorAffinity-style)
HierEGNN. For each residue graph we emit a parallel file whose atoms are aligned
to THAT graph's exact node order, so `atom_to_residue` indexes straight into it.

Two caches, because train and eval use different node sets for the same cid:
  cache/graphs/<cid>.pt      -> cache/atom_graphs/<cid>.pt
  cache/dms_graphs/<cid>.pt  -> cache/atom_dms_graphs/<cid>.pt

Per node residue we keep its non-H atoms (node = atom element), connect any two
atoms within ATOM_EDGE_CUTOFF (5 A), and tag each edge ab-ag inter vs intra.
Atom coords/elements come from the cleaned complex PDB (FoldX complexes) or the
mmCIF (locally-built 6oge/5tru) using the SAME residue selection + (chain,
label_seq) keying as data_prep/build_dms_eval_graphs.structure_residues, so the
keys match the residue graph's node_chain/node_label_seq exactly.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G -t 180 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_atom_graphs.py --which both --procs 8
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import MSE_FIX, TARGETS, download_cif


def _eidx(atom) -> int:
    return C.ELEMENT_TO_IDX.get(atom.element.name, C.ELEMENT_TO_IDX["X"])


def _residue_atoms(cid: str) -> dict:
    """{(chain, label_seq): (rows, aa1)} where rows = [(x, y, z, elem_idx), ...] of
    non-H atoms. Mirrors structure_residues' KEY scheme exactly: FoldX PDB keyed by
    res.seqid.num; override CIF keyed by collect_chain's gap-free running label."""
    out: dict = {}
    pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if pdb.exists():
        model = gemmi.read_structure(str(pdb))[0]
        for ch in model:
            for res in ch:
                name = MSE_FIX.get(res.name, res.name)
                if name not in C.THREE_TO_ONE:
                    continue
                rows = [(a.pos.x, a.pos.y, a.pos.z, _eidx(a))
                        for a in res if not a.is_hydrogen()]
                if not rows:
                    continue
                out[(ch.name, res.seqid.num)] = (rows, C.THREE_TO_ONE[name])
        return out
    # locally-built complex (6oge/5tru): no PDB on disk -> rebuild from CIF + chain
    # spec, replicating collect_chain's running-label numbering (build_dms_eval_graphs
    # keys override nodes by that same label).
    spec = next((t for t in TARGETS if t["cid"] == cid), None)
    if spec is None:
        return out
    model = gemmi.read_structure(str(download_cif(spec["pdb"])))[0]
    for chain_id in [c for c in (spec["ab_h"], spec["ab_l"]) if c] + list(spec["ag"]):
        ch = next((c for c in model if c.name == chain_id), None)
        if ch is None:
            continue
        label = 0
        for res in ch:
            name = MSE_FIX.get(res.name, res.name)
            if name not in C.THREE_TO_ONE:
                continue
            label += 1                                   # increment even if atom-less
            rows = [(a.pos.x, a.pos.y, a.pos.z, _eidx(a))
                    for a in res if not a.is_hydrogen()]
            if not rows:
                continue
            out[(chain_id, label)] = (rows, C.THREE_TO_ONE[name])
    return out


def build_one(cid: str, base_path: Path, out_path: Path) -> dict:
    g = torch.load(base_path, weights_only=False)
    n = int(g["num_nodes"])
    side = np.asarray(g["side"].tolist(), dtype=np.int64)            # [N] 0=ab,1=ag
    node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i for i in range(n)}
    res_atoms = _residue_atoms(cid)

    xyz, elem, a2r = [], [], []
    covered, aa_mismatch = set(), 0
    for (ch, ls), i in node_of.items():
        entry = res_atoms.get((ch, ls))
        if entry is None:
            continue                                                # node has no atoms in struct
        rows, aa1 = entry
        if aa1 != g["node_aa"][i]:                                  # numbering drift -> wrong mapping
            aa_mismatch += 1
            continue
        covered.add(i)
        for (x, y, z, ei) in rows:
            xyz.append((x, y, z)); elem.append(ei); a2r.append(i)

    missing = sorted(set(range(n)) - covered)
    if aa_mismatch > 0:
        raise ValueError(f"{cid}: {aa_mismatch} node AA mismatches (atom<->residue "
                         f"misalignment); refusing to write")
    if len(missing) > max(2, int(0.1 * n)):
        raise ValueError(f"{cid}: {len(missing)}/{n} nodes have NO atoms "
                         f"(likely numbering drift); missing nodes {missing[:10]}...")

    A = len(xyz)
    atom_pos = (torch.tensor(xyz, dtype=torch.float32) if A
                else torch.zeros((0, 3), dtype=torch.float32))
    atom_elem = (torch.tensor(elem, dtype=torch.long) if A
                 else torch.zeros((0,), dtype=torch.long))
    atom_to_residue = (torch.tensor(a2r, dtype=torch.long) if A
                       else torch.zeros((0,), dtype=torch.long))
    if A:
        assert int(atom_to_residue.max()) < n, f"{cid}: atom_to_residue OOB"

    # atom edges: any two atoms within ATOM_EDGE_CUTOFF (bidirectional); attr = [dist, is_inter].
    pairs = (cKDTree(atom_pos.numpy()).query_pairs(r=C.ATOM_EDGE_CUTOFF,
                                                   output_type="ndarray")
             if A else np.zeros((0, 2), dtype=int))
    if pairs.size:
        u, v = pairs[:, 0], pairs[:, 1]
        pos_np = atom_pos.numpy()
        a2r_np = atom_to_residue.numpy()
        dist = np.linalg.norm(pos_np[u] - pos_np[v], axis=1).astype(np.float32)
        inter = (side[a2r_np[u]] != side[a2r_np[v]]).astype(np.float32)   # ab<->ag edge
        ei = torch.tensor(np.stack([u, v]), dtype=torch.long)
        ea = torch.tensor(np.stack([dist, inter], axis=1), dtype=torch.float32)
        atom_edge_index = torch.cat([ei, ei.flip(0)], dim=1)        # bidirectional
        atom_edge_attr = torch.cat([ea, ea], dim=0)
    else:
        atom_edge_index = torch.zeros((2, 0), dtype=torch.long)
        atom_edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cid": cid, "num_atoms": A, "atom_graph_version": C.ATOM_GRAPH_VERSION,
                "atom_pos": atom_pos, "atom_elem": atom_elem,
                "atom_to_residue": atom_to_residue,
                "atom_edge_index": atom_edge_index, "atom_edge_attr": atom_edge_attr},
               out_path)
    return {"cid": cid, "num_nodes": n, "num_atoms": A,
            "num_edges": int(atom_edge_index.shape[1]), "n_missing": len(missing)}


def _worker(args):
    cid, which, force = args
    base = (C.GRAPH_CACHE if which == "train" else C.DMS_GRAPH_CACHE) / f"{cid}.pt"
    out = (C.ATOM_GRAPH_CACHE if which == "train" else C.ATOM_DMS_GRAPH_CACHE) / f"{cid}.pt"
    if out.exists() and not force:
        return {"cid": cid, "skipped": True}
    try:
        r = build_one(cid, base, out)
        r["which"] = which
        return r
    except Exception as e:
        return {"cid": cid, "which": which, "error": str(e)}


def _cids_for(which: str) -> list[str]:
    src = C.GRAPH_CACHE if which == "train" else C.DMS_GRAPH_CACHE
    cids = sorted(p.stem for p in src.glob("*.pt"))
    if which == "train":
        cids = [c for c in cids if c not in C.EXCLUDE_CIDS]
    return cids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["train", "dms", "both"], default="both")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only first N cids (debug)")
    ap.add_argument("--force", action="store_true", help="rebuild existing")
    a = ap.parse_args()

    whiches = ["train", "dms"] if a.which == "both" else [a.which]
    jobs = []
    for w in whiches:
        cids = _cids_for(w)
        if a.limit:
            cids = cids[:a.limit]
        jobs += [(c, w, a.force) for c in cids]
    print(f"[atomg] {len(jobs)} jobs over {whiches}; procs={a.procs} "
          f"cutoff={C.ATOM_EDGE_CUTOFF}A elements={C.ELEMENT_VOCAB}", flush=True)

    results = []
    if a.procs > 1:
        with Pool(a.procs) as pool:
            for r in pool.imap_unordered(_worker, jobs, chunksize=8):
                results.append(r)
    else:
        results = [_worker(j) for j in jobs]

    ok = [r for r in results if "error" not in r and not r.get("skipped")]
    skipped = [r for r in results if r.get("skipped")]
    failed = [r for r in results if "error" in r]
    # atoms-per-node histogram + missing-node tally
    apn = [r["num_atoms"] / max(r["num_nodes"], 1) for r in ok]
    miss = sum(r.get("n_missing", 0) for r in ok)
    if apn:
        apn = np.array(apn)
        print(f"[atomg] built {len(ok)} (skipped {len(skipped)}). atoms/node "
              f"mean={apn.mean():.1f} min={apn.min():.1f} max={apn.max():.1f}; "
              f"nodes-with-0-atoms total={miss}", flush=True)
    for r in failed:
        print(f"[atomg] FAILED {r['which']} {r['cid']}: {r['error']}", flush=True)
    if failed:
        print(f"[atomg] {len(failed)} FAILED -- investigate before training", flush=True)
        return 1
    print("[atomg] done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
