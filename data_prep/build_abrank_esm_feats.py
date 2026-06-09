#!/usr/bin/env python3
"""Per-node ESM2 features for abrank interface graphs, from the Dualis chain embeddings
(<ABRANK_ESM2_DIR>/{ab_heavy,ab_light,ag}/esm2/<hash>.pt = Tensor[L,1280] on the cleaned
sequence; verified to align 1:1 with the cif residues). Mapping: cif chain A=ab_heavy,
B=ab_light, C+=antigen subchains in order; node row = node_label_seq-1 (+ subchain offset
for multi-chain antigens). Writes cache/abrank_esm_graphs/<cid>.pt {esm_feat[N,1280]}.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 16 --mem=48G -t 300 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_abrank_esm_feats.py --procs 16
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

AA = set("ACDEFGHIKLMNPQRSTVWY")


def _clean(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("l", "I").upper()
    for i, c in enumerate(s):
        if c not in AA:
            return s[:i]
    return s


def build_cid_info() -> dict:
    """cid -> (ab_heavy_hash, ab_light_hash, ag_hash, [ag_subchain_clean_lengths])."""
    df = pd.read_csv(C.ABRANK_DS_CSV, sep="\t",
                     usecols=["Ab_heavy_chain_seq", "Ab_light_chain_seq", "Ag_seq",
                              "Ab_heavy_seq_hash", "Ab_light_seq_hash", "Ag_seq_hash"],
                     dtype=str).fillna("")
    info = {}
    for r in df.itertuples(index=False):
        h = _clean(r.Ab_heavy_chain_seq); l = _clean(r.Ab_light_chain_seq)
        subs = ([_clean(p) for p in r.Ag_seq.split(":")] if ":" in r.Ag_seq
                else [_clean(r.Ag_seq)])
        agc = ":".join(subs)
        if not h or not l or not agc.replace(":", ""):
            continue
        cid = "complex_" + hashlib.sha1(f"{h}|{l}|{agc}".encode()).hexdigest()[:16]
        info.setdefault(cid, (r.Ab_heavy_seq_hash, r.Ab_light_seq_hash, r.Ag_seq_hash,
                              [len(x) for x in subs]))
    return info


_INFO = None


def _init(info):
    global _INFO
    _INFO = info


def _emb(kind, h):
    return torch.load(C.abrank_esm2_chain_path(kind, h), map_location="cpu", weights_only=False)


def build_one(cid: str, force: bool) -> dict:
    out = C.abrank_esm_node_path(cid)
    if out.exists() and not force:
        return {"cid": cid, "skipped": True}
    if cid not in _INFO:
        return {"cid": cid, "error": "no CSV info"}
    ab_h_hash, ab_l_hash, ag_hash, ag_sub_lens = _INFO[cid]
    g = torch.load(C.abrank_graph_path(cid), weights_only=False)
    n = int(g["num_nodes"])
    try:
        H = _emb("ab_heavy", ab_h_hash); L = _emb("ab_light", ab_l_hash); A = _emb("ag", ag_hash)
    except Exception as e:
        return {"cid": cid, "error": f"emb load: {e}"}

    ab_chains = sorted({g["node_chain"][i] for i in range(n) if g["node_side"][i] == "ab"})
    heavy = ab_chains[0] if ab_chains else None
    light = ab_chains[1] if len(ab_chains) > 1 else None
    ag_off = np.cumsum([0] + list(ag_sub_lens))             # offset per subchain index
    feat = torch.zeros((n, C.ESM_DIM), dtype=torch.float32)
    bad = 0
    for i in range(n):
        ch = g["node_chain"][i]; ls = int(g["node_label_seq"][i]); side = g["node_side"][i]
        if side == "ab":
            if ch == heavy and ls - 1 < H.shape[0]:
                feat[i] = H[ls - 1]
            elif ch == light and ls - 1 < L.shape[0]:
                feat[i] = L[ls - 1]
            else:
                bad += 1
        else:                                              # antigen
            if len(ag_sub_lens) == 1:
                row = ls - 1
            else:
                si = ord(ch) - ord("C")                    # A=heavy,B=light,C=sub0,D=sub1,...
                row = int(ag_off[si]) + ls - 1 if 0 <= si < len(ag_sub_lens) else -1
            if 0 <= row < A.shape[0]:
                feat[i] = A[row]
            else:
                bad += 1
    if bad:
        return {"cid": cid, "error": f"{bad}/{n} unmapped nodes"}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cid": cid, "num_nodes": n, "esm_feat": feat}, out)
    return {"cid": cid, "n": n}


def _worker(args):
    cid, force = args
    try:
        return build_one(cid, force)
    except Exception as e:
        return {"cid": cid, "error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    print("[esmn-ab] building cid->hashes ...", flush=True)
    info = build_cid_info()
    print(f"[esmn-ab] cid info: {len(info)}", flush=True)
    cids = sorted(p.stem for p in C.ABRANK_GRAPH_CACHE.glob("*.pt"))
    if a.limit:
        cids = cids[:a.limit]
    jobs = [(c, a.force) for c in cids]
    print(f"[esmn-ab] building ESM feats for {len(cids)} graphs, procs={a.procs}", flush=True)
    res = []
    if a.procs > 1:
        with Pool(a.procs, initializer=_init, initargs=(info,)) as pool:
            for r in pool.imap_unordered(_worker, jobs, chunksize=16):
                res.append(r)
    else:
        _init(info); res = [_worker(j) for j in jobs]

    ok = [r for r in res if "error" not in r and not r.get("skipped")]
    sk = [r for r in res if r.get("skipped")]
    fail = [r for r in res if "error" in r]
    print(f"[esmn-ab] built {len(ok)} (skipped {len(sk)})", flush=True)
    ec = Counter(r["error"].split(":")[0] for r in fail)
    for r in fail[:15]:
        print(f"[esmn-ab] FAIL {r['cid']}: {r['error']}", flush=True)
    print(f"[esmn-ab] failures: {len(fail)} / {len(cids)} ; types {dict(ec)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
