#!/usr/bin/env python3
"""Build cache/if_logits/<cid>.pt: ProteinMPNN inverse-folding per-residue log-probs.

Reuses the full-complex backbone in cache/mpnn_struct/<cid>.pt and runs the pretrained
ProteinMPNN (soluble v_48_020) `unconditional_probs` -- structure-only, sequence- AND
decoding-order-INDEPENDENT -- to get per-residue log P(aa | structure) over the 20 standard
amino acids:

  bound[L,20]    : whole complex as context (all chains together -> partner context included)
  unbound[L,20]  : the complex split into TWO partner blocks (antibody-block + antigen-block)
                   from the cid chain groups (pdb_<grp1>_<grp2>); each block is run with its OWN
                   multi-chain context intact (intra-partner chains e.g. VH+VL stay together),
                   removing ONLY the other partner. Bound backbone coords are REUSED (partners just
                   dropped from the kNN graph -- NO refolding); block results scattered back to the
                   full [L,20]. cids not in pdb_<grp1>_<grp2> form fall back to per-chain isolation.

ΔLLR (bound - unbound) later isolates the BINDING contribution of a mutation. ProteinMPNN's
alphabet first 20 letters 'ACDEFGHIKLMNPQRSTVWY' == config.AA_ORDER, so column j of the stored
[L,20] == log P(AA_ORDER[j] | structure); no reindexing needed at attach time. The 21st letter
'X' is dropped (its normaliser is shared, so it cancels in any LLR difference). Leak-free fixed
featurizer (no labels) -> built ONCE, shared across all CV folds (like ESM2 / mpnn_struct).

  srun -p gpu --gres=gpu:A5000:1 -c 8 --mem=36G -t 90 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_if_logits.py [--force] [--shard i/N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C

_MPNN_REPO = C.HERE / "bench" / "repos" / "ProteinMPNN"
sys.path.insert(0, str(_MPNN_REPO))
from protein_mpnn_utils import ProteinMPNN  # noqa: E402


def build_model(dev: str) -> ProteinMPNN:
    ck = torch.load(C.MPNN_WEIGHTS, map_location=dev, weights_only=False)
    k = int(ck["num_edges"])
    m = ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                    num_encoder_layers=3, num_decoder_layers=3, k_neighbors=k, augment_eps=0.0)
    m.load_state_dict(ck["model_state_dict"])
    m.to(dev).eval()
    print(f"[if] ProteinMPNN v_48_020 loaded (k={k}, augment_eps->0, "
          f"train noise was {ck.get('noise_level')})", flush=True)
    return m


@torch.no_grad()
def logp(model: ProteinMPNN, X, mask, residue_idx, chain_enc) -> torch.Tensor:
    """[L,4,3] structure -> [L,20] log P(aa|structure) (first 20 ProteinMPNN letters)."""
    lp = model.unconditional_probs(X[None], mask[None], residue_idx[None], chain_enc[None])
    return lp[0, :, :20].float().cpu()


@torch.no_grad()
def unbound_2block(model, X, mask, ridx, cenc, cid, seq_map):
    """Unbound log-probs splitting the complex into TWO partner blocks from the cid chain groups
    (pdb_<group1>_<group2>): antibody-block + antigen-block (an antigen multimer is kept as ONE
    block). Each block is run with its OWN multi-chain context intact (intra-partner chains stay
    together, e.g. VH+VL), removing ONLY the other partner. Returns [L,20] or None if the cid has
    no 2-group form."""
    L = X.shape[0]
    parts = str(cid).split("_")
    if len(parts) < 3:
        return None
    inv = {int(row): ch for (ch, ls), row in seq_map.items()}
    chain_of = [inv.get(i) for i in range(L)]
    out = torch.zeros(L, 20, dtype=torch.float32)
    for grp in (set(parts[1]), set(parts[2])):              # block1 (antibody), block2 (antigen)
        sel = torch.tensor([c in grp for c in chain_of], dtype=torch.bool, device=X.device)
        if sel.sum() == 0:
            continue
        idx = sel.nonzero(as_tuple=True)[0]
        ub = logp(model, X[sel], mask[sel], ridx[sel], cenc[sel])   # block keeps original chain ids
        out[idx.cpu()] = ub
    return out


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute even if output exists")
    ap.add_argument("--shard", default="", help="i/N -> process the strided slice src[i::N]")
    ap.add_argument("--unbound-only", action="store_true",
                    help="keep existing bound; recompute ONLY unbound with the 2-block (ab/ag) split")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(dev)

    outdir = C.IF_LOGITS_CACHE
    outdir.mkdir(parents=True, exist_ok=True)
    src = sorted(C.MPNN_STRUCT_CACHE.glob("*.pt"))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        src = src[i::n]
        print(f"[if] shard {i}/{n}: {len(src)} of complex set", flush=True)
    n_ok = n_done = n_skip = n_fallback = 0
    for p in src:
        out = outdir / p.name
        if a.unbound_only:
            if not out.exists():                       # no bound yet -> nothing to update
                n_skip += 1; continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            X = d["X"].float().to(dev); mask = d["mask"].float().to(dev)
            ridx = d["residue_idx"].long().to(dev); cenc = d["chain_enc"].long().to(dev)
            ub = unbound_2block(model, X, mask, ridx, cenc, d["cid"], d["seq_map"])
            if ub is None:
                n_fallback += 1; continue              # leave per-chain unbound (rare non-2group cid)
            rec = torch.load(out, map_location="cpu", weights_only=False)   # keep existing bound
            rec["unbound"] = ub; rec["unbound_mode"] = "2block"
            torch.save(rec, out)
            n_ok += 1; n_done += 1
            if n_done % 500 == 0:
                print(f"[if] unbound-only: {n_done} recomputed", flush=True)
            continue
        if out.exists() and not a.force:
            n_skip += 1; n_ok += 1; continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        X = d["X"].float().to(dev)
        mask = d["mask"].float().to(dev)
        ridx = d["residue_idx"].long().to(dev)
        cenc = d["chain_enc"].long().to(dev)
        L = X.shape[0]
        bound = logp(model, X, mask, ridx, cenc)                      # [L,20] complex context
        unbound = unbound_2block(model, X, mask, ridx, cenc, d["cid"], d["seq_map"])  # ab/ag 2-block
        unbound_mode = "2block"
        if unbound is None:                                           # rare: cid not pdb_<a>_<b>
            unbound = torch.zeros(L, 20, dtype=torch.float32)
            for c in cenc.unique().tolist():
                sel = cenc == c
                ub = logp(model, X[sel], mask[sel], ridx[sel], torch.ones_like(cenc[sel]))
                unbound[sel.nonzero(as_tuple=True)[0].cpu()] = ub
            unbound_mode = "perchain"; n_fallback += 1
        torch.save({"cid": d["cid"], "bound": bound, "unbound": unbound,
                    "seq_map": d["seq_map"], "feat_version": 1,
                    "n_chains": int(cenc.max()), "unbound_mode": unbound_mode}, out)
        n_ok += 1; n_done += 1
        if n_done % 500 == 0:
            print(f"[if] {n_done} computed ({n_ok}/{len(src)} present)", flush=True)
    if n_fallback:
        print(f"[if] {n_fallback} cids used per-chain fallback (cid not pdb_<grp1>_<grp2>)", flush=True)
    print(f"[if] done: {n_ok}/{len(src)} present ({n_done} computed, {n_skip} already there) "
          f"-> {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
