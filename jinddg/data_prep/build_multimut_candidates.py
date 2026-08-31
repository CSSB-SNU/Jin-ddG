#!/usr/bin/env python3
"""Enumerate double/triple point-mutation candidate combos on SAbDab structures (the SHARED
mutation list scored later by BOTH BA-DDG and Prompt-DDG).

Scheme (user-confirmed 2026-07-03):
  * center residue  = ONLY antibody-chain interface graph nodes (node_side=='ab') in cache/graphs_reg.
  * neighbor pool   = ONLY antibody interface graph nodes within 8A (side-chain heavy-atom min dist)
                      of the center. antigen / framework / non-node residues are excluded.
  * substitutions   = per mutated residue, target AAs with BLOSUM62(wt, mt) >= 0 (mt != wt).
  * combos          = center (always mutated) + 1 neighbor (double) or + 2 neighbors (triple).
  * per-center cap  = <= 50 UNIQUE combos, balanced ~25 double / ~25 triple with neighbor coverage.
  * dedup           = PER COMPLEX. In pool A every neighbor is itself a center, so the same combo is
                      generated from multiple centers (double x2, triangle triple x3; 37.3% overall).
                      A per-cid `seen` set of frozenset{(node_idx, mt_aa)} signatures drops duplicates
                      and each center is filled to 50 with fresh unique combos.

Output: cache/multimut_candidates.jsonl  (one JSON object per cid; pure JSON so both the BA-DDG and
Prompt-DDG conda envs can read it):
  {"cid": ..., "combos": [{"combo_id": "<cid>#<k>", "n_mut": 2|3, "center_node": <node_idx>,
                           "muts": [{"chain","label_seq","node_idx","aa_idx","wt_idx","mt_aa"}, ...]}, ...]}

  srun -p cpu -c 48 --mem=64G -t 60 env PYTHONPATH=/home/psh/MetaLearning OMP_NUM_THREADS=1 \
    /home/psh/mambaforge/envs/protenix/bin/python -u -m jinddg.data_prep.build_multimut_candidates \
    --procs 48 --out /public_data02/psh/affinity_cache/multimut_candidates.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.training.metaval_refshift import blosum62_matrix

# --- BLOSUM62 >= 0 substitution table: aa_char -> [mt_char, ...] (mt != wt) ------------------
_M = blosum62_matrix()  # [20,20] indexed by AA_ORDER, row=wt, col=candidate
SUBS = {C.AA_ORDER[i]: [C.AA_ORDER[j] for j in range(20) if j != i and _M[i, j] >= 0]
        for i in range(20)}

BACKBONE = {"N", "CA", "C", "O", "OXT"}
CUT = 8.0          # side-chain heavy-atom min distance cutoff (A)
COARSE = 20.0      # CA prefilter (side chains span < ~6A, so 8A contact => CA-CA < ~20A)
CAP = 50           # max unique combos per center

_FORCE = False


def _seed(cid: str, center: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{cid}#{center}".encode(), digest_size=8).digest(),
                          "little")


def sidechains(pdb: Path):
    """{(chain, label_seq): (sc_atoms [M,3], ca [3])} from the label_seq-renumbered complex PDB.
    sc_atoms = heavy side-chain atoms (falls back to CA for Gly / missing side chain)."""
    st = gemmi.read_structure(str(pdb))
    d = {}
    for ch in st[0]:
        for res in ch:
            atoms = []
            ca = None
            for a in res:
                if a.is_hydrogen():
                    continue
                p = (a.pos.x, a.pos.y, a.pos.z)
                if a.name == "CA":
                    ca = p
                if a.name not in BACKBONE:
                    atoms.append(p)
            if ca is None and atoms:
                ca = atoms[0]
            if ca is None:
                continue
            d[(ch.name, res.seqid.num)] = (np.asarray(atoms if atoms else [ca], dtype=np.float32),
                                           np.asarray(ca, dtype=np.float32))
    return d


def _mindist(a, b) -> float:
    diff = a[:, None, :] - b[None, :, :]
    return float(np.sqrt((diff * diff).sum(-1)).min())


def process_one(cid: str):
    """Return the cid's combo record dict (or None if no combos)."""
    pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if not pdb.exists():
        return None
    try:
        sc = sidechains(pdb)
    except Exception:
        return None
    g = torch.load(C.REG_GRAPH_CACHE / f"{cid}.pt", map_location="cpu", weights_only=False)
    n = int(g["num_nodes"])
    chain, lseq, naa, side = g["node_chain"], g["node_label_seq"], g["node_aa"], g["node_side"]

    # antibody interface graph nodes that have a side chain in the structure
    ab = [i for i in range(n) if str(side[i]) == "ab" and (chain[i], int(lseq[i])) in sc]
    if len(ab) < 2:
        return None
    keys = [(chain[i], int(lseq[i])) for i in ab]           # local idx -> structure key
    subs_local = {p: SUBS.get(naa[ab[p]], []) for p in range(len(ab))}  # local idx -> [mt chars]
    scl = [sc[k] for k in keys]
    ca = np.stack([s[1] for s in scl])

    # 8A adjacency among the antibody interface nodes (local indices)
    adj = [set() for _ in range(len(ab))]
    for u in range(len(ab)):
        near = np.where(np.linalg.norm(ca - ca[u], axis=1) <= COARSE)[0]
        for v in near:
            if v <= u:
                continue
            if _mindist(scl[u][0], scl[v][0]) <= CUT:
                adj[u].add(int(v)); adj[v].add(int(u))

    seen = set()          # per-cid: frozenset{(global_node_idx, mt_char)} already emitted
    combos = []

    def emit(center_local, muts_local):
        """muts_local: list of (local_idx, mt_char). Returns True if accepted (new)."""
        sig = frozenset((ab[li], mt) for li, mt in muts_local)
        if sig in seen:
            return False
        seen.add(sig)
        muts = []
        for li, mt in muts_local:
            gi = ab[li]
            muts.append({"chain": chain[gi], "label_seq": int(lseq[gi]),
                         "node_idx": int(gi), "aa_idx": C.aa_to_idx(mt),
                         "wt_idx": C.aa_to_idx(naa[gi]), "mt_aa": mt})
        combos.append({"n_mut": len(muts), "center_node": int(ab[center_local]), "muts": muts})
        return True

    for u in range(len(ab)):
        Sc = subs_local[u]
        nbrs = [j for j in adj[u] if subs_local[j]]
        if not Sc or not nbrs:
            continue
        rng = np.random.default_rng(_seed(cid, ab[u]))
        n_before = len(combos)
        half = CAP // 2

        # ---- doubles: coverage (one per neighbor) then random extras, up to `half` ----
        order = list(nbrs); rng.shuffle(order)
        for j in order:
            if len(combos) - n_before >= half:
                break
            x = Sc[rng.integers(len(Sc))]; y = subs_local[j][rng.integers(len(subs_local[j]))]
            emit(u, [(u, x), (j, y)])
        att = 0
        while len(combos) - n_before < half and att < 300:
            j = order[rng.integers(len(order))]
            x = Sc[rng.integers(len(Sc))]; y = subs_local[j][rng.integers(len(subs_local[j]))]
            emit(u, [(u, x), (j, y)]); att += 1

        # ---- triples: coverage over neighbor pairs then random, fill remaining cap ----
        if len(nbrs) >= 2:
            npair = len(nbrs) * (len(nbrs) - 1) // 2
            if npair <= 400:                     # enumerate + shuffle all pairs (good coverage)
                pairs = [(nbrs[a], nbrs[b]) for a in range(len(nbrs)) for b in range(a + 1, len(nbrs))]
                rng.shuffle(pairs)
                pair_iter = iter(pairs)
            else:
                pair_iter = None
            att = 0
            while len(combos) - n_before < CAP and att < 600:
                if pair_iter is not None:
                    pr = next(pair_iter, None)
                    if pr is None:                       # all pairs covered once; keep going random
                        pair_iter = None
                        att += 1
                        continue
                    j1, j2 = pr
                else:
                    a, b = rng.choice(len(nbrs), size=2, replace=False)
                    j1, j2 = nbrs[int(a)], nbrs[int(b)]
                x = Sc[rng.integers(len(Sc))]
                y1 = subs_local[j1][rng.integers(len(subs_local[j1]))]
                y2 = subs_local[j2][rng.integers(len(subs_local[j2]))]
                emit(u, [(u, x), (j1, y1), (j2, y2)]); att += 1

        # ---- fill any remaining slots with extra unique doubles ----
        att = 0
        while len(combos) - n_before < CAP and att < 400:
            j = order[rng.integers(len(order))]
            x = Sc[rng.integers(len(Sc))]; y = subs_local[j][rng.integers(len(subs_local[j]))]
            emit(u, [(u, x), (j, y)]); att += 1

    if not combos:
        return None
    for k, c in enumerate(combos):
        c["combo_id"] = f"{cid}#{k}"
    return {"cid": cid, "combos": combos}


def main() -> int:
    global _FORCE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.CACHE_DIR / "multimut_candidates.jsonl"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--cids", help="comma-separated subset (testing)")
    ap.add_argument("--limit", type=int, default=0, help="process only first N cids (testing)")
    ap.add_argument("--force", action="store_true", help="overwrite existing --out")
    a = ap.parse_args()

    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    if a.cids:
        cids = [c for c in a.cids.split(",") if c]
    else:
        cids = sorted(p[:-3].rsplit("/", 1)[-1]
                      for p in glob.glob(str(C.REG_GRAPH_CACHE / "*.pt")))
        cids = [c for c in cids if c not in excl]
    if a.limit:
        cids = cids[:a.limit]

    outp = Path(a.out)
    if outp.exists() and not a.force:
        raise FileExistsError(f"{outp} exists (use --force to overwrite)")
    outp.parent.mkdir(parents=True, exist_ok=True)
    print(f"[multimut] {len(cids)} cids, procs={a.procs} -> {outp}", flush=True)

    n_cid = n_combo = n_dbl = n_trp = 0
    with open(outp, "w") as fh, Pool(a.procs) as pool:
        for rec in pool.imap_unordered(process_one, cids, chunksize=8):
            if rec is None:
                continue
            fh.write(json.dumps(rec) + "\n")
            n_cid += 1
            n_combo += len(rec["combos"])
            n_dbl += sum(1 for c in rec["combos"] if c["n_mut"] == 2)
            n_trp += sum(1 for c in rec["combos"] if c["n_mut"] == 3)
            if n_cid % 500 == 0:
                print(f"  ...{n_cid} cids, {n_combo:,} combos", flush=True)

    print(f"[multimut] DONE: {n_cid} cids, {n_combo:,} combos "
          f"(double {n_dbl:,} / triple {n_trp:,}) -> {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
