#!/usr/bin/env python3
"""Build cache/mpnn_struct/<cid>.pt: FULL-complex backbone inputs for the ProteinMPNN encoder.

The MPNNDist backbone (egnn/mpnn.py) needs each complex's WHOLE structure (not just the
interface/CDR graph nodes) so ProteinMPNN's kNN inverse-folding context is faithful. We parse
`resolve_pdb(cid)` with BA-DDG's `parse_biopython_structure` -- the SAME parser bench.predict_ba
uses to score these exact PDBs, so it is proven on this data -- and store, per cid:

    X[L,4,3]       backbone N/CA/C/O (from select_atom 'backbone+CB' -> pos_atoms[:, :4])
    aa[L]          residue type (BA-DDG AA enum; encoder is structure-only so this is unused,
                   kept only for reference / a possible future decoder)
    residue_idx[L] per-chain renumbering with a +100 gap between chains (reset_residue_idx)
    chain_enc[L]   chain index + 1 (ProteinMPNN chain_encoding_all)
    mask[L]        all ones (every parsed residue is valid)
    seq_map        {(chain_id, label_seq): full_row}  -- dataset.attach_mpnn maps each graph
                   node (node_chain, node_label_seq) -> its full-structure row via this.

One cache serves BOTH the FoldX train graphs (graphs_reg) and the DMS-eval graphs, since
node_to_full is recomputed per graph from node_chain/node_label_seq at load time.

MUST run in the BA-DDG conda env (the parser needs biopython + common_utils). Output is plain
tensors, loaded by the pixi training env. Heavy parse -> compute node:

  srun -p cpu -c 16 --mem=32G /home/psh/mambaforge/envs/BA-DDG/bin/python \
    -m data_prep.build_mpnn_struct [--force] [--shard i/N]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root importable when run by path
import config as C

# BA-DDG training package (parser + transforms) -- same path bench.predict_ba uses.
_REPO = C.HERE / "bench" / "repos" / "BA-DDG" / "training"
sys.path.insert(0, str(_REPO))
from Bio.PDB.PDBParser import PDBParser                              # noqa: E402
import Bio.PDB.Polypeptide as _pp                                    # noqa: E402
if not hasattr(_pp, "three_to_one"):        # Biopython>=1.80 removed it; BA-DDG parsers still import it
    _pp.three_to_one = lambda r: _pp.protein_letters_3to1[r]         # KeyError on non-standard (caller catches)
from common_utils.protein.parsers import parse_biopython_structure  # noqa: E402
from common_utils.transforms import get_transform                   # noqa: E402

from bench.lib.build_extra_pdb import resolve_pdb                    # noqa: E402

_TFM = get_transform([{"type": "select_atom", "resolution": "backbone+CB"}])


def reset_residue_idx(res_nb: torch.Tensor) -> torch.Tensor:
    """Per-chain residue index with a +100 gap between chains (mirrors BA-DDG
    dataset.reset_residue_idx). Chain starts are marked by res_nb == 1."""
    reset_points = (res_nb == 1).nonzero(as_tuple=True)[0][1:]
    offsets = torch.zeros_like(res_nb)
    offsets[reset_points] = 100 + res_nb[reset_points - 1]
    offsets = torch.cumsum(offsets, dim=0)
    return res_nb + offsets


def target_cids() -> list[str]:
    """Union of every cid we may train/eval the MPNNDist on:
    FoldX train graphs (graphs_reg) + DMS finetune graphs (dms_graphs_reg) + DMS eval (split val)
    + DMS antibody cids. EXCLUDE_CIDS (buggy scFv) dropped."""
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    cids: set[str] = set()
    cids |= {p.stem for p in C.REG_GRAPH_CACHE.glob("*.pt")}
    if C.DMS_REG_GRAPH_CACHE.exists():
        cids |= {p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt")}
    if C.SPLIT_JSON.exists():
        import json
        cids |= set(json.loads(C.SPLIT_JSON.read_text()).get("val", []))
    cids |= set(C.dms_antibody_cids().values())
    return sorted(c for c in cids if c not in excl)


def build_one(cid: str, gp_pdb_dir=None) -> dict | None:
    # general_protein: read GP_COMPLEX_DIR/<cid>.pdb directly (resolve_pdb only knows SAbDab/FoldX cids)
    pdb = (gp_pdb_dir / f"{cid}.pdb") if gp_pdb_dir is not None else resolve_pdb(cid)
    model = PDBParser(QUIET=True).get_structure(cid, str(pdb))[0]
    data, seq_map = parse_biopython_structure(model)       # ALL chains -> full complex context
    if data is None:
        return None
    d = _TFM(data)                                         # adds pos_atoms (backbone+CB)
    X = d["pos_atoms"][..., :4, :].contiguous().float()    # [L,4,3] N,CA,C,O
    chain_enc = (data["chain_nb"] + 1).long()
    residue_idx = reset_residue_idx(data["res_nb"]).long()
    mask = torch.ones(X.shape[0], dtype=torch.float32)
    return {"cid": cid, "X": X, "aa": data["aa"].long(),
            "residue_idx": residue_idx, "chain_enc": chain_enc, "mask": mask,
            "seq_map": seq_map}


def _worker(arg: tuple) -> tuple:
    """Pool worker: build+save one cid (skip if present). Returns (cid, status, info).
    torch threads pinned to 1 -- we parallelise at the PROCESS level (one parse per core)."""
    cid, force, gp_pdb_dir = arg
    torch.set_num_threads(1)
    out = C.mpnn_struct_path(cid)
    if out.exists() and not force:
        return (cid, "skip", "")
    try:
        rec = build_one(cid, gp_pdb_dir)
        if rec is None:
            return (cid, "fail", "parser returned None")
        torch.save(rec, out)
        return (cid, "ok", f"L={rec['X'].shape[0]} chains={int(rec['chain_enc'].max())}")
    except Exception as e:                                  # one bad PDB must not kill the pool
        return (cid, "fail", repr(e))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if the output exists")
    ap.add_argument("--shard", default=None, help="'i/N': build cids[i::N] (multi-process)")
    ap.add_argument("--procs", type=int, default=1,
                    help=">1: parse cids in parallel with a multiprocessing pool of N workers")
    ap.add_argument("--source", choices=["sabdab", "general_protein"], default="sabdab",
                    help="general_protein: build the 41k gp dimers from GP_COMPLEX_DIR pdbs "
                         "(cids from GP_GRAPH_CACHE), written to the same MPNN_STRUCT_CACHE (cids disjoint)")
    a = ap.parse_args()

    C.MPNN_STRUCT_CACHE.mkdir(parents=True, exist_ok=True)
    if a.source == "general_protein":
        cids = sorted(p.stem for p in C.GP_GRAPH_CACHE.glob("*.pt"))
        gp_pdb_dir = C.GP_COMPLEX_DIR
    else:
        cids = target_cids()
        gp_pdb_dir = None
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        cids = cids[i::n]
    print(f"[mpnn-struct] source={a.source} {len(cids)} cids -> {C.MPNN_STRUCT_CACHE}"
          f"{f' (shard {a.shard})' if a.shard else ''} | procs={a.procs}", flush=True)

    n_done = n_skip = n_fail = 0
    args = [(cid, a.force, gp_pdb_dir) for cid in cids]
    if a.procs > 1:
        with mp.Pool(a.procs) as pool:
            for k, (cid, status, info) in enumerate(pool.imap_unordered(_worker, args, chunksize=4)):
                if status == "ok":
                    n_done += 1
                elif status == "skip":
                    n_skip += 1
                else:
                    n_fail += 1
                    print(f"[mpnn-struct] {cid}: FAILED ({info})", flush=True)
                if (n_done + n_fail) and (n_done + n_fail) % 200 == 0 and status == "ok":
                    print(f"[mpnn-struct] built {n_done} (skip {n_skip}, fail {n_fail}) ... "
                          f"{cid}: {info}", flush=True)
    else:
        for k, cid in enumerate(cids):
            cid_, status, info = _worker((cid, a.force, gp_pdb_dir))
            if status == "ok":
                n_done += 1
                if n_done % 100 == 0:
                    print(f"[mpnn-struct] built {n_done} ... {cid}: {info}", flush=True)
            elif status == "skip":
                n_skip += 1
            else:
                n_fail += 1
                print(f"[mpnn-struct] {cid}: FAILED ({info})", flush=True)
    print(f"[mpnn-struct] done: built {n_done}, skipped {n_skip}, failed {n_fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
