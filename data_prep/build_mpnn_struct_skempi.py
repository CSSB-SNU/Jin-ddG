#!/usr/bin/env python3
"""Build cache/mpnn_struct/<cid>.pt for the leak-free SKEMPI pool (metaval manifest), so
data_prep/build_if_logits.py can produce inverse-folding log-probs for the SKEMPI complexes
that train_source=dms+skempi trains on (Phase-I-style + IF).

The SKEMPI graphs (build_skempi_graphs.py) key nodes by collect_chain's (chain, label_seq).
We replicate collect_chain's EXACT residue iteration (so label_seq aligns) and additionally
extract the N/CA/C/O backbone -> X[L,4,3], matching the ProteinMPNN mpnn_struct schema, with
seq_map{(chain, label_seq): row}. residue_idx uses a fresh contiguous per-chain 1..n then
reset_residue_idx's +100 inter-chain gap (positional encoding only; seq_map keeps the true
label_seq for graph<->struct matching). Output goes to the SAME cache/mpnn_struct dir (SKEMPI
cids like '1CSE_E_I' don't collide with SAbDab); then re-run build_if_logits.py (it skips the
already-built SAbDab outputs and fills only these new SKEMPI ones).

  srun -p cpu -c 8 --mem=24G -t 60 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_mpnn_struct_skempi.py [--force] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import gemmi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_skempi_graphs import split_partners
from data_prep.build_complex import MSE_FIX

_BB = ("N", "CA", "C", "O")


def reset_residue_idx(res_nb: torch.Tensor) -> torch.Tensor:
    """Per-chain residue index with a +100 gap between chains (inlined from
    data_prep.build_mpnn_struct to avoid its BA-DDG parser import). Chain starts = res_nb == 1."""
    reset_points = (res_nb == 1).nonzero(as_tuple=True)[0][1:]
    offsets = torch.zeros_like(res_nb)
    offsets[reset_points] = 100 + res_nb[reset_points - 1]
    offsets = torch.cumsum(offsets, dim=0)
    return res_nb + offsets


def collect_chain_bb(model, chain_id: str) -> list[dict]:
    """Mirror data_prep.build_complex.collect_chain's label_seq iteration EXACTLY, additionally
    returning the N/CA/C/O backbone per residue (missing atom -> CA fallback)."""
    out: list[dict] = []
    ch = next((c for c in model if c.name == chain_id), None)
    if ch is None:
        return out
    label = 0
    for res in ch:
        name = MSE_FIX.get(res.name, res.name)
        if name not in C.THREE_TO_ONE:               # skip waters / ligands / glycans (no label++)
            continue
        label += 1
        atoms = [a for a in res if not a.is_hydrogen()]
        if not atoms:                                # label already advanced (matches collect_chain)
            continue
        byname = {a.name: a for a in res}
        ca = byname.get("CA")
        ca_xyz = ([ca.pos.x, ca.pos.y, ca.pos.z] if ca is not None
                  else list(np.mean([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], axis=0)))
        bb = [[byname[nm].pos.x, byname[nm].pos.y, byname[nm].pos.z] if nm in byname else ca_xyz
              for nm in _BB]
        out.append({"chain": chain_id, "label_seq": label,
                    "X": np.asarray(bb, dtype=np.float32)})     # [4,3]
    return out


def build_one(cid: str):
    pdbid, side_of = split_partners(cid)
    pdb_path = C.SKEMPI_PDB_DIR / f"{pdbid}.pdb"
    if not pdb_path.exists():
        return None, "no_pdb"
    model = gemmi.read_structure(str(pdb_path))[0]
    Xs, res_nb, chain_enc, seq_map = [], [], [], {}
    row = 0
    for ci, ch in enumerate(side_of):
        rl = collect_chain_bb(model, ch)
        for k, r in enumerate(rl):
            Xs.append(r["X"])
            res_nb.append(k + 1)                       # contiguous per-chain 1..n_emitted
            chain_enc.append(ci + 1)
            seq_map[(ch, r["label_seq"])] = row        # TRUE label_seq -> graph matching
            row += 1
    if not Xs:
        return None, "empty"
    X = torch.from_numpy(np.stack(Xs))                 # [L,4,3]
    residue_idx = reset_residue_idx(torch.tensor(res_nb, dtype=torch.long))
    rec = {"cid": cid, "X": X, "residue_idx": residue_idx.long(),
           "chain_enc": torch.tensor(chain_enc, dtype=torch.long),
           "mask": torch.ones(X.shape[0], dtype=torch.float32),
           "seq_map": seq_map}
    return rec, "ok"


def alignment_check(cid: str, rec: dict) -> tuple[int, int]:
    """How many SKEMPI graph nodes map into the new seq_map (0 misses = perfect alignment)."""
    gp = C.skempi_graph_path(cid)
    if not gp.exists():
        return -1, -1
    g = torch.load(gp, map_location="cpu", weights_only=False)
    n = int(g["num_nodes"])
    miss = sum(1 for i in range(n)
               if (g["node_chain"][i], int(g["node_label_seq"][i])) not in rec["seq_map"])
    return miss, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="only run the graph<->struct alignment check")
    ap.add_argument("--cids", default="",
                    help="comma-separated cids to build (default: SKEMPI metaval manifest). Use to "
                         "extend the struct cache to eval-only complexes not in the leak-free pool.")
    a = ap.parse_args()
    if a.cids:
        cids = [c for c in a.cids.split(",") if c]
    else:
        cids = [l.strip() for l in C.SKEMPI_METAVAL_MANIFEST.read_text().splitlines() if l.strip()]
    outdir = C.MPNN_STRUCT_CACHE
    outdir.mkdir(parents=True, exist_ok=True)
    n_ok = n_skip = 0
    bad, miss_tot, node_tot, miss_cids = [], 0, 0, []
    for cid in cids:
        out = outdir / f"{cid}.pt"
        if out.exists() and not a.force and not a.check:
            n_ok += 1; n_skip += 1; continue
        rec, st = build_one(cid)
        if rec is None:
            bad.append((cid, st)); continue
        miss, n = alignment_check(cid, rec)
        if n > 0:
            miss_tot += miss; node_tot += n
            if miss > 0:
                miss_cids.append((cid, miss, n))
        if not a.check:
            torch.save(rec, out)
        n_ok += 1
    print(f"[skempi-mpnn] {n_ok}/{len(cids)} ok ({n_skip} existed); bad={len(bad)}: {bad[:5]}",
          flush=True)
    print(f"[skempi-mpnn] alignment: {miss_tot}/{node_tot} graph nodes miss seq_map "
          f"({100.0 * miss_tot / max(node_tot,1):.3f}%); {len(miss_cids)} cids with misses "
          f"(e.g. {miss_cids[:5]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
