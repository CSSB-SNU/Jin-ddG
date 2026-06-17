#!/usr/bin/env python3
"""Build per-NODE antibody-PLM features aligned to each residue graph's node order,
from the chain embeddings in cache/ab_plm/<model>/ (<sha16>.pt = Tensor[L_vdom, D]) +
manifest.json ({cid:{"units":[{heavy:{hash,length,label_seq,chain}, light:{...}}]}}).

Antibody VARIABLE-DOMAIN nodes get the ab-PLM embedding; every other node (antigen +
antibody constant-domain residues outside the V-domain) gets `ab_mask=False` and a zero
ab_feat row -> at train time the model uses ESM2 (attach_esm) for those nodes instead.

Mapping (per manifest, identical to the ESM2 node join): graph node
(node_chain[j], node_label_seq[j]) -> the V-domain row i where
manifest[cid].units[*][role]['label_seq'][i] == node_label_seq[j] AND ['chain']==node_chain[j].

Output (one subtree per model; train and DMS-eval graphs have different node sets):
  cache/graphs/<cid>.pt      -> cache/ab_plm_node/<model>/train/<cid>.pt
  cache/dms_graphs/<cid>.pt  -> cache/ab_plm_node/<model>/dms/<cid>.pt
  each = {cid, num_nodes, ab_plm_node_version, ab_feat[N,D] float32, ab_mask[N] bool}

  srun -p h100 --qos=cssb_h100 -c 8 --mem=32G -t 120 \
    /home/psh/.conda/envs/abplm/bin/python \
    /home/psh/MetaLearning/data_prep/build_ab_plm_node_feats.py --models igt5 --which both --procs 8
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

import config as C

_MAN: dict = {}


def _manifest(model: str) -> dict:
    if model not in _MAN:
        _MAN[model] = json.loads(C.ab_plm_manifest_path(model).read_text())["manifest"]
    return _MAN[model]


def build_one(model: str, cid: str, base_path: Path, out_path: Path) -> dict:
    g = torch.load(base_path, map_location="cpu", weights_only=False)
    n = int(g["num_nodes"])
    dim = C.AB_PLM_DIM[model]
    man = _manifest(model)

    # (chain, label_seq) -> (embedding tensor, row index)  for every V-domain residue.
    # A cid with no ANARCI antibody domain (not in manifest) -> empty `pos` -> all-False
    # mask + zero ab_feat, so the model uses ESM2 for all its nodes (correct fallback).
    emb_cache: dict = {}            # hash -> Tensor[L,D]
    pos: dict = {}                  # (chain, label_seq) -> (hash, row)
    for u in man.get(cid, {}).get("units", []):
        for role in ("heavy", "light"):
            e = u[role]
            if not e or e.get("hash") is None:     # missing / over-length-skipped chain
                continue
            h = e["hash"]; ch = e["chain"]
            for i, ls in enumerate(e["label_seq"]):
                pos[(str(ch), int(ls))] = (h, i)

    feat = torch.zeros((n, dim), dtype=torch.float32)
    mask = torch.zeros((n,), dtype=torch.bool)
    n_ab = 0
    for j in range(n):
        key = (str(g["node_chain"][j]), int(g["node_label_seq"][j]))
        hit = pos.get(key)
        if hit is None:
            continue                                # antigen / ab-constant node -> ESM fallback
        h, i = hit
        if h not in emb_cache:
            emb_cache[h] = torch.load(C.ab_plm_chain_path(model, h),
                                      map_location="cpu", weights_only=False)
        emb = emb_cache[h]
        if i >= emb.shape[0]:
            raise ValueError(f"{cid}: row {i} >= emb {tuple(emb.shape)} for {key}")
        feat[j] = emb[i]
        mask[j] = True
        n_ab += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cid": cid, "num_nodes": n, "ab_plm_node_version": C.AB_PLM_NODE_VERSION,
                "ab_feat": feat, "ab_mask": mask}, out_path)
    return {"cid": cid, "num_nodes": n, "n_ab_nodes": n_ab}


def _worker(args, model: str, force: bool):
    cid, which = args
    base = (C.GRAPH_CACHE if which == "train" else C.DMS_GRAPH_CACHE) / f"{cid}.pt"
    out = C.ab_plm_node_path(model, cid, dms=(which == "dms"))
    if out.exists() and not force:
        return {"cid": cid, "which": which, "skipped": True}
    try:
        r = build_one(model, cid, base, out); r["which"] = which
        return r
    except Exception as e:  # noqa: BLE001
        return {"cid": cid, "which": which, "error": str(e)}


def _cids_for(which: str) -> list[str]:
    src = C.GRAPH_CACHE if which == "train" else C.DMS_GRAPH_CACHE
    cids = sorted(p.stem for p in src.glob("*.pt"))
    if which == "train":
        cids = [c for c in cids if c not in C.EXCLUDE_CIDS]
    return cids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(C.AB_PLM_DIM),
                    help="comma list from " + ",".join(C.AB_PLM_DIM))
    ap.add_argument("--which", choices=["train", "dms", "both"], default="both")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    whiches = ["train", "dms"] if a.which == "both" else [a.which]
    rc = 0
    for model in models:
        _manifest(model)            # warm cache; cids not in manifest get an all-ESM (no-ab) file
        jobs = []
        for w in whiches:
            cids = _cids_for(w)
            if a.limit:
                cids = cids[:a.limit]
            jobs += [(c, w) for c in cids]
        print(f"[{model}] {len(jobs)} jobs over {whiches}; procs={a.procs} dim={C.AB_PLM_DIM[model]}",
              flush=True)
        worker = partial(_worker, model=model, force=a.force)
        if a.procs > 1:
            with Pool(a.procs) as pool:
                results = list(pool.imap_unordered(worker, jobs, chunksize=8))
        else:
            results = [worker(j) for j in jobs]
        ok = [r for r in results if "error" not in r and not r.get("skipped")]
        skipped = [r for r in results if r.get("skipped")]
        failed = [r for r in results if "error" in r]
        nab = sum(r.get("n_ab_nodes", 0) for r in ok)
        print(f"[{model}] built {len(ok)} (skipped {len(skipped)}); ab-nodes filled={nab}",
              flush=True)
        for r in failed[:20]:
            print(f"[{model}] FAILED {r['which']} {r['cid']}: {r['error']}", flush=True)
        if failed:
            print(f"[{model}] {len(failed)} FAILED", flush=True)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
