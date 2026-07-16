#!/usr/bin/env python3
"""IF-logit (ProteinMPNN inverse-folding) bound+unbound log-probs for the epistasis-DB SOURCE cids.

Same featurizer as data_prep/build_if_logits.py (reuses build_model + logp) but reads the SOURCE
mpnn-struct cache (cache/ddg_sources/mpnn_struct) and writes cache/ddg_sources/if_logits. The generic
source cids carry a source PREFIX (e.g. gb1_1fcc_C_AB, cr9114_h1) so the pdb_<grp1>_<grp2> cid parsing
used by build_if_logits does NOT apply; instead the two partner chain groups (ab-block / ag-block) are
read from the companion graph's node_chain + node_side (ab/ag). bound = whole-complex context;
unbound = each partner block run with its own chains, other partner removed (bound coords reused).

  srun -p gpu --gres=gpu:1 -c 8 --mem=36G -t 90 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_if_logits_src.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_if_logits import build_model, logp


def chain_sides(cid: str) -> dict:
    """{chain: 'ab'|'ag'} from the companion source graph (node_chain + node_side)."""
    g = torch.load(D.src_graph_path(cid), map_location="cpu", weights_only=False)
    out = {}
    for ch, sd in zip(g["node_chain"], g["node_side"]):
        out[ch] = sd
    return out


@torch.no_grad()
def unbound_2block(model, X, mask, ridx, cenc, seq_map, sides) -> torch.Tensor:
    """Split into ab-block / ag-block by `sides` (chain->ab/ag); each block keeps its own chains."""
    L = X.shape[0]
    inv = {int(row): ch for (ch, ls), row in seq_map.items()}
    chain_of = [inv.get(i) for i in range(L)]
    out = torch.zeros(L, 20, dtype=torch.float32)
    for side in ("ab", "ag"):
        sel = torch.tensor([sides.get(c) == side for c in chain_of], dtype=torch.bool, device=X.device)
        if sel.sum() == 0:
            continue
        idx = sel.nonzero(as_tuple=True)[0]
        ub = logp(model, X[sel], mask[sel], ridx[sel], cenc[sel])
        out[idx.cpu()] = ub
    return out


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        print("[if-src] WARNING: no CUDA -> running on CPU", flush=True)
    model = build_model(dev)
    D.SRC_IF_DIR.mkdir(parents=True, exist_ok=True)
    src = sorted(D.SRC_MPNN_DIR.glob("*.pt"))
    n_ok = n_done = n_skip = 0
    for p in src:
        cid = p.stem
        out = D.src_if_path(cid)
        if out.exists() and not a.force:
            n_ok += 1; n_skip += 1; continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        X = d["X"].float().to(dev); mask = d["mask"].float().to(dev)
        ridx = d["residue_idx"].long().to(dev); cenc = d["chain_enc"].long().to(dev)
        L = X.shape[0]
        bound = logp(model, X, mask, ridx, cenc)
        try:
            sides = chain_sides(cid)
            unbound = unbound_2block(model, X, mask, ridx, cenc, d["seq_map"], sides)
            umode = "2block"
        except Exception as e:  # noqa: BLE001
            unbound = torch.zeros(L, 20, dtype=torch.float32); umode = f"fallback:{e}"
        torch.save({"cid": cid, "bound": bound, "unbound": unbound, "seq_map": d["seq_map"],
                    "feat_version": 1, "n_chains": int(cenc.max()), "unbound_mode": umode}, out)
        n_ok += 1; n_done += 1
        print(f"[if-src] {cid}: L={L} chains={int(cenc.max())} mode={umode}", flush=True)
    print(f"[if-src] done: {n_ok}/{len(src)} present ({n_done} computed, {n_skip} existed) -> {D.SRC_IF_DIR}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
