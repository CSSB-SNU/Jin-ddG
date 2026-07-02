#!/usr/bin/env python3
"""Build per-NODE ESM2 features aligned to each residue graph's node order, from the
chain-hash embeddings in cache/esm2/ (<sha16>.pt = Tensor[L,1280]) + manifest.json
({cid:{chain:{hash,length,label_seq}}}, written by build_esm2_embeddings.py).

Mapping (per the manifest): graph node (node_chain[j], node_label_seq[j]) -> the row i
where manifest[cid][chain]['label_seq'][i] == node_label_seq[j] -> chain_emb[i].

Two companion caches (train and eval residue graphs have different node sets per cid):
  cache/graphs/<cid>.pt      -> cache/esm_graphs/<cid>.pt      {esm_feat[N,1280]}
  cache/dms_graphs/<cid>.pt  -> cache/esm_dms_graphs/<cid>.pt

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G -t 180 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_esm_node_feats.py --which both --procs 8
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

import config as C

_MAN = None
_MAN_PATH = C.ESM_CACHE / "manifest.json"   # set per --which in main()


def _manifest() -> dict:
    global _MAN
    if _MAN is None:
        _MAN = json.loads(Path(_MAN_PATH).read_text())["manifest"]
    return _MAN


def build_one(cid: str, base_path: Path, out_path: Path) -> dict:
    g = torch.load(base_path, weights_only=False)
    n = int(g["num_nodes"])
    man = _manifest()
    if cid not in man:
        raise ValueError(f"{cid}: not in ESM manifest")
    chains = man[cid]
    emb_cache: dict = {}      # chain -> Tensor[L,1280]
    row_cache: dict = {}      # chain -> {label_seq: row_idx}

    def _chain(ch):
        if ch not in emb_cache:
            info = chains.get(ch)
            if info is None:
                raise ValueError(f"{cid}: chain {ch!r} not in manifest")
            emb_cache[ch] = torch.load(C.ESM_CACHE / f"{info['hash']}.pt",
                                       map_location="cpu", weights_only=False)
            row_cache[ch] = {int(ls): i for i, ls in enumerate(info["label_seq"])}
        return emb_cache[ch], row_cache[ch]

    feat = torch.zeros((n, C.ESM_DIM), dtype=torch.float32)
    miss = 0
    for j in range(n):
        ch = g["node_chain"][j]
        ls = int(g["node_label_seq"][j])
        emb, r2i = _chain(ch)
        i = r2i.get(ls)
        if i is None or i >= emb.shape[0]:
            miss += 1
            continue
        feat[j] = emb[i]
    if miss:
        raise ValueError(f"{cid}: {miss}/{n} nodes had no ESM row (manifest/label_seq mismatch)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cid": cid, "num_nodes": n, "esm_node_version": C.ESM_NODE_VERSION,
                "esm_feat": feat}, out_path)
    return {"cid": cid, "num_nodes": n}


_BASE_DIR = {"train": C.GRAPH_CACHE, "dms": C.DMS_GRAPH_CACHE,
             "skempi": C.SKEMPI_GRAPH_CACHE, "general_protein": C.GP_GRAPH_CACHE}
_OUT_DIR = {"train": C.ESM_NODE_CACHE, "dms": C.ESM_NODE_DMS_CACHE,
            "skempi": C.SKEMPI_ESM_NODE_CACHE, "general_protein": C.GP_ESM_NODE_CACHE}
# train/dms share cache/esm2/manifest.json; skempi + general_protein use their own.
_MANIFEST_FOR = {"train": C.ESM_CACHE / "manifest.json",
                 "dms": C.ESM_CACHE / "manifest.json",
                 "skempi": C.SKEMPI_ESM_MANIFEST,
                 "general_protein": C.GP_ESM_CACHE / "manifest.json"}


def _worker(args):
    cid, which, force = args
    base = _BASE_DIR[which] / f"{cid}.pt"
    out = _OUT_DIR[which] / f"{cid}.pt"
    if out.exists() and not force:
        return {"cid": cid, "skipped": True}
    try:
        r = build_one(cid, base, out); r["which"] = which
        return r
    except Exception as e:
        return {"cid": cid, "which": which, "error": str(e)}


def _cids_for(which: str) -> list[str]:
    cids = sorted(p.stem for p in _BASE_DIR[which].glob("*.pt"))
    if which == "train":
        cids = [c for c in cids if c not in C.EXCLUDE_CIDS]
    return cids


def main() -> int:
    global _MAN_PATH, _MAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["train", "dms", "both", "skempi", "general_protein"],
                    default="both")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    whiches = ["train", "dms"] if a.which == "both" else [a.which]
    if a.which == "general_protein":
        # build_one reads the chain-hash .pt from C.ESM_CACHE at call time (workers fork after
        # this) -> point it at the gp store so the hashes resolve there, not in cache/esm2.
        C.ESM_CACHE = C.GP_ESM_CACHE
    # all selected whiches must share one manifest (worker reads the module global)
    man_paths = {str(_MANIFEST_FOR[w]) for w in whiches}
    assert len(man_paths) == 1, f"mixed manifests {man_paths}; run skempi separately"
    _MAN_PATH = man_paths.pop(); _MAN = None
    jobs = []
    for w in whiches:
        cids = _cids_for(w)
        if a.limit:
            cids = cids[:a.limit]
        jobs += [(c, w, a.force) for c in cids]
    print(f"[esmn] {len(jobs)} jobs over {whiches}; procs={a.procs} dim={C.ESM_DIM}", flush=True)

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
    print(f"[esmn] built {len(ok)} (skipped {len(skipped)})", flush=True)
    for r in failed:
        print(f"[esmn] FAILED {r['which']} {r['cid']}: {r['error']}", flush=True)
    if failed:
        print(f"[esmn] {len(failed)} FAILED -- investigate before training", flush=True)
        return 1
    print("[esmn] done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
