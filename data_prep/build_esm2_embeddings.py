#!/usr/bin/env python3
"""Pre-compute ESM-2 per-residue embeddings for every chain of every complex used
in training and validation.

For each cid in the split (train ∪ val ∪ test), the complex .json ``residue_map``
gives, per chain, the resolved residues sorted by label_seq. We build the chain's
one-letter sequence and label_seq list, hash the sequence, and encode each *unique*
sequence with ESM-2 (650M). Output layout:

  <out-root>/<sha16>.pt       torch.Tensor[L, 1280] float32 (one per unique chain seq)
  <out-root>/manifest.json    {cid: {chain: {hash, length, label_seq}}} + summary

The manifest's per-(cid,chain) label_seq list is what maps an embedding row back onto a
graph node: embedding row i ↔ label_seq[i] ↔ the graph node whose node_label_seq == that.

Mirrors /home/psh/ab_distillation/scripts/ppb_affinity/precompute_esm2_embeddings.py
(1022-token chunking, multi-GPU mp.spawn, resumable skip-existing). ESM-2 weights are
read from the torch-hub cache (~/.cache/torch/hub/checkpoints/), so no download is needed.

Must run under a python with ``fair-esm`` installed (NOT the MetaLearning pixi env):
    srun -p h100 --qos=normal_h100 --gres=gpu:h100:4 -c 16 --mem=64G -t 240 \
      /home/psh/.conda/envs/protenix/bin/python \
      /home/psh/MetaLearning/data_prep/build_esm2_embeddings.py \
      --out-root /public_data02/psh/affinity_cache/esm2 --world-size 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

ESM_MAX_CHUNK = 1022  # ESM-2 max input is 1024 incl. BOS/EOS.
ESM_DIM = C.ESM_DIM  # 1280, esm2_t33_650M_UR50D


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()[:16]


def collect_cids() -> List[str]:
    d = json.loads(C.SPLIT_JSON.read_text())
    cids = set(d.get("train", [])) | set(d.get("val", [])) | set(d.get("test", []))
    return sorted(cids)


def build_manifest(cids: List[str], json_fn=None) -> Tuple[dict, Dict[str, str]]:
    """-> (manifest {cid: {chain: {hash,length,label_seq}}}, unique {hash: seq}).

    Reads every chain in the complex residue_map (antibody + antigen). Rows are
    [label_seq, auth_num, auth_icode, resname]; non-standard residues -> 'X'.
    json_fn(cid)->Path locates each complex's residue_map JSON (default: the FoldX/DMS
    complex JSON; SKEMPI passes its own SKEMPI_EXTRA_DIR resolver).
    """
    json_fn = json_fn or C.complex_json_path
    manifest: dict = {}
    unique: Dict[str, str] = {}
    n_missing = 0
    for cid in tqdm(cids, desc="manifest", mininterval=2.0):
        jp = json_fn(cid)
        if not jp.exists():
            n_missing += 1
            continue
        meta = json.loads(jp.read_text())
        rmap = meta.get("residue_map", {})
        chains: dict = {}
        for ch, rows in rmap.items():
            rows = sorted(rows, key=lambda r: r[0])              # by label_seq
            if not rows:
                continue
            seq = "".join(C.THREE_TO_ONE.get(r[3], "X") for r in rows)
            label_seq = [int(r[0]) for r in rows]
            h = seq_hash(seq)
            chains[ch] = {"hash": h, "length": len(seq), "label_seq": label_seq}
            unique.setdefault(h, seq)
        if chains:
            manifest[cid] = chains
    if n_missing:
        print(f"[manifest] WARNING: {n_missing} cids had no complex .json (skipped)",
              flush=True)
    print(f"[manifest] {len(manifest)} cids, {len(unique)} unique chain sequences",
          flush=True)
    return manifest, unique


@torch.no_grad()
def _esm_encode(model, batch_converter, repr_layer: int, device: str, seq: str) -> torch.Tensor:
    """Encode one chain sequence in 1022-token chunks, concat along residues -> (L,1280)."""
    if not seq:
        return torch.zeros(0, ESM_DIM, dtype=torch.float32)
    parts: List[torch.Tensor] = []
    for start in range(0, len(seq), ESM_MAX_CHUNK):
        piece = seq[start:start + ESM_MAX_CHUNK]
        _, _, tokens = batch_converter([("x", piece)])
        tokens = tokens.to(device)
        r = model(tokens, repr_layers=[repr_layer])
        reps = r["representations"][repr_layer][0]
        reps = reps[1: 1 + len(piece)]                           # strip BOS/EOS
        parts.append(reps.detach().to("cpu", torch.float32))
    return torch.cat(parts, dim=0).contiguous()


def worker(rank: int, world_size: int, items: List[Tuple[str, str]], out_root: str,
           overwrite: bool) -> None:
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    print(f"[rank {rank}] loading esm2_t33_650M_UR50D on {device}", flush=True)

    import esm
    esm_model, esm_alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model.eval().to(device)
    esm_bc = esm_alphabet.get_batch_converter()
    esm_layer = esm_model.num_layers

    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)

    # Length-desc so the long-tail compute lands first; modulo shard across ranks.
    sorted_items = sorted(items, key=lambda hs: -len(hs[1]))
    shard = [(h, s) for i, (h, s) in enumerate(sorted_items) if i % world_size == rank]
    print(f"[rank {rank}] shard={len(shard)} chains", flush=True)

    bar = tqdm(shard, desc=f"r{rank}", position=rank, leave=False, mininterval=2.0)
    n_ok = n_skip = n_err = 0
    for h, seq in bar:
        p = out / f"{h}.pt"
        if p.exists() and not overwrite:
            n_skip += 1
            continue
        try:
            emb = _esm_encode(esm_model, esm_bc, esm_layer, device, seq)
        except Exception as exc:  # noqa: BLE001
            print(f"[rank {rank}] {h} len={len(seq)} ERR: {exc}", flush=True)
            n_err += 1
            continue
        tmp = out / f"{h}.pt.tmp.{rank}"
        torch.save(emb, tmp)
        tmp.replace(p)
        n_ok += 1
    print(f"[rank {rank}] done ok={n_ok} skip={n_skip} err={n_err}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(C.ESM_CACHE),
                    help="Output dir for shared chain embeddings; <out-root>/<sha16>.pt")
    ap.add_argument("--source", choices=["split", "skempi", "general_protein"], default="split",
                    help="split = FoldX/DMS cids from split.json (manifest -> <out-root>/"
                         "manifest.json); skempi = SKEMPI cids (manifest -> SKEMPI_ESM_MANIFEST); "
                         "general_protein = gp graph_residue cids, gp complexes/<cid>.json residue_maps "
                         "(use --out-root cache/general_protein/esm2)")
    ap.add_argument("--world-size", type=int, default=torch.cuda.device_count() or 1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="cap #cids (smoke/testing)")
    args = ap.parse_args()

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)

    # SKEMPI shares the hashed embedding store (out-root) but uses its own cid list,
    # residue_map JSONs, and a separate manifest path (so it doesn't clobber split's).
    if args.source == "skempi":
        cids = [ln.strip() for ln in C.SKEMPI_MANIFEST.read_text().splitlines() if ln.strip()]
        json_fn = lambda c: C.SKEMPI_EXTRA_DIR / f"{c}.json"   # noqa: E731
        manifest_path = C.SKEMPI_ESM_MANIFEST
        print(f"[load] {len(cids)} SKEMPI cids from {C.SKEMPI_MANIFEST}", flush=True)
    elif args.source == "general_protein":
        cids = sorted(p.stem for p in C.GP_GRAPH_DIR.glob("*.pt"))
        json_fn = lambda c: C.GP_COMPLEX_DIR / f"{c}.json"     # noqa: E731
        manifest_path = out / "manifest.json"                  # out = --out-root (gp esm2)
        print(f"[load] {len(cids)} general_protein cids from {C.GP_GRAPH_DIR}", flush=True)
    else:
        cids = collect_cids()
        json_fn = None
        manifest_path = out / "manifest.json"
        print(f"[load] {len(cids)} cids from {C.SPLIT_JSON}", flush=True)

    if args.limit:
        cids = cids[:args.limit]
        print(f"[load] --limit {args.limit} -> {len(cids)} cids", flush=True)
    manifest, unique = build_manifest(cids, json_fn=json_fn)
    if not unique:
        raise SystemExit("no chain sequences extracted")

    # Write manifest up front (also valid for resumed runs); finalize summary after.
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"n_cids": len(manifest), "n_unique": len(unique),
               "model": "esm2_t33_650M_UR50D", "dim": ESM_DIM}
    manifest_path.write_text(json.dumps({"summary": summary, "manifest": manifest}))
    print(f"[manifest] wrote {manifest_path}", flush=True)

    items = list(unique.items())
    if args.world_size <= 1:
        worker(0, 1, items, args.out_root, args.overwrite)
    else:
        mp.set_start_method("spawn", force=True)
        mp.spawn(worker, args=(args.world_size, items, args.out_root, args.overwrite),
                 nprocs=args.world_size, join=True)

    n_files = len(list(out.glob("*.pt")))
    print(f"[done] {n_files} embedding files in {out} ({len(unique)} unique expected)",
          flush=True)


if __name__ == "__main__":
    main()
