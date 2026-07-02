#!/usr/bin/env python3
"""Build per-NODE TORSION-ANGLE features aligned to each residue graph's node order.

For every graph node (a residue keyed by node_chain[j], node_label_seq[j]) we compute
the backbone dihedrals phi/psi/omega and the sidechain dihedrals chi1..chi4 from the
full-atom structure, and store them as sin/cos pairs -> tors_feat[N, 14]:
  [sin phi, cos phi, sin psi, cos psi, sin omega, cos omega,
   sin chi1, cos chi1, ..., sin chi4, cos chi4]
Undefined angles (chain termini / peptide-bond breaks / a residue lacking a given chi's
atoms) are encoded as (sin, cos) = (0, 0) -- distinguishable from a real angle (whose
sin^2+cos^2 = 1).

Atoms come from the cleaned complex PDB (FoldX complexes, keyed by res.seqid.num) or the
mmCIF (locally-built 6oge/5tru, keyed by collect_chain's gap-free running label) -- the
SAME residue key scheme as build_atom_graphs / build_dms_eval_graphs, so node_chain/
node_label_seq line up exactly. Adjacency for backbone torsions uses label_seq +/-1 in the
same chain, gated by a C(i-1)-N(i) peptide-bond distance check (<2.0 A) to skip real breaks.

Two companion caches (train and eval residue graphs differ per cid):
  cache/graphs/<cid>.pt      -> cache/torsion_graphs/<cid>.pt      {tors_feat[N,14]}
  cache/dms_graphs/<cid>.pt  -> cache/torsion_dms_graphs/<cid>.pt

  srun -p h100 --qos=cssb_h100 -c 8 --mem=32G -t 120 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_torsion_node_feats.py --which both --procs 8
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import MSE_FIX, TARGETS, download_cif

# Sidechain chi atom 4-tuples per residue (1-letter). Each entry is the ordered list of
# chi angles; each chi is the 4 atom names defining the dihedral. Standard definitions
# (heavy atoms). Residues absent here (G, A) have no chi.
CHI_ATOMS: dict[str, list[tuple[str, str, str, str]]] = {
    "R": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
          ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "N": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "D": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "C": [("N", "CA", "CB", "SG")],
    "Q": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "E": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "H": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "I": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "L": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "K": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
          ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "M": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")],
    "F": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "P": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "S": [("N", "CA", "CB", "OG")],
    "T": [("N", "CA", "CB", "OG1")],
    "W": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "Y": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "V": [("N", "CA", "CB", "CG1")],
}
# common alternative atom names (some structures use CD for ILE's CD1)
_ALT = {"CD1": ("CD1", "CD"), "CG1": ("CG1", "CG"), "OG1": ("OG1", "OG"),
        "ND1": ("ND1", "ND")}


def _dihedral(p0, p1, p2, p3) -> float | None:
    """IUPAC dihedral angle (radians) for 4 points, or None if any is missing/degenerate.
    Canonical projection form (matches gemmi.calculate_dihedral): trans peptide -> +/-pi."""
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = np.linalg.norm(b1)
    if b1n < 1e-6:
        return None
    b1u = b1 / b1n
    v = b0 - np.dot(b0, b1u) * b1u          # component of b0 perpendicular to the bond
    w = b2 - np.dot(b2, b1u) * b1u          # component of b2 perpendicular to the bond
    if np.linalg.norm(v) < 1e-6 or np.linalg.norm(w) < 1e-6:
        return None
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1u, v), w))
    return float(np.arctan2(y, x))


def _get(res_atoms: dict, name: str):
    """Atom coord (np[3]) for a name, trying common alternative spellings; else None."""
    for nm in _ALT.get(name, (name,)):
        if nm in res_atoms:
            return res_atoms[nm]
    return None


def residue_named_atoms(cid: str) -> dict:
    """{(chain, label_seq): ({atom_name: np[3]}, aa1)}. FoldX PDB keyed by res.seqid.num;
    override CIF keyed by collect_chain's gap-free running label. Mirrors build_atom_graphs.
    Keeps heavy atoms only; first altloc wins."""
    out: dict = {}
    pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if pdb.exists():
        model = gemmi.read_structure(str(pdb))[0]
        for ch in model:
            for res in ch:
                name = MSE_FIX.get(res.name, res.name)
                if name not in C.THREE_TO_ONE:
                    continue
                atoms = {}
                for a in res:
                    if a.is_hydrogen() or a.name in atoms:
                        continue
                    atoms[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z])
                out[(ch.name, res.seqid.num)] = (atoms, C.THREE_TO_ONE[name])
        return out
    # locally-built complex (6oge/5tru): rebuild from CIF + chain spec (running label)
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
            label += 1
            atoms = {}
            for a in res:
                if a.is_hydrogen() or a.name in atoms:
                    continue
                atoms[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z])
            out[(chain_id, label)] = (atoms, C.THREE_TO_ONE[name])
    return out


def _node_torsions(ch: str, ls: int, by_key: dict) -> list[float]:
    """14-vector [sin,cos] x (phi,psi,omega,chi1..chi4) for one residue; (0,0) if undefined."""
    cur = by_key.get((ch, ls))
    prev = by_key.get((ch, ls - 1))
    nxt = by_key.get((ch, ls + 1))
    cur_a = cur[0] if cur else {}
    prev_a = prev[0] if prev else {}
    nxt_a = nxt[0] if nxt else {}

    N, CA, Cc = _get(cur_a, "N"), _get(cur_a, "CA"), _get(cur_a, "C")
    Cp = _get(prev_a, "C")
    Np = None if nxt is None else _get(nxt_a, "N")
    CAp, Ccp = _get(prev_a, "CA"), _get(prev_a, "C")

    # peptide-bond gates: only treat prev/next as bonded if C(i-1)-N(i) / C(i)-N(i+1) < 2.0A
    bonded_prev = (Cp is not None and N is not None
                   and float(np.linalg.norm(Cp - N)) < 2.0)
    bonded_next = (Cc is not None and Np is not None
                   and float(np.linalg.norm(Cc - Np)) < 2.0)

    phi = _dihedral(Cp, N, CA, Cc) if bonded_prev else None
    psi = _dihedral(N, CA, Cc, Np) if bonded_next else None
    omega = _dihedral(CAp, Ccp, N, CA) if bonded_prev else None

    angles = [phi, psi, omega]
    aa1 = cur[1] if cur else "X"
    chis = CHI_ATOMS.get(aa1, [])
    for k in range(4):
        if k < len(chis):
            a, b, c, d = chis[k]
            angles.append(_dihedral(_get(cur_a, a), _get(cur_a, b),
                                    _get(cur_a, c), _get(cur_a, d)))
        else:
            angles.append(None)

    feat: list[float] = []
    for ang in angles:                                   # 7 angles -> 14 dims
        if ang is None:
            feat += [0.0, 0.0]
        else:
            feat += [float(np.sin(ang)), float(np.cos(ang))]
    return feat


def build_one(cid: str, base_path: Path, out_path: Path) -> dict:
    g = torch.load(base_path, weights_only=False)
    n = int(g["num_nodes"])
    by_key = residue_named_atoms(cid)
    if not by_key:
        raise ValueError(f"{cid}: no structure atoms (PDB/CIF) found")
    feat = torch.zeros((n, C.TORSION_DIM), dtype=torch.float32)
    aa_mismatch = miss = 0
    for j in range(n):
        ch = g["node_chain"][j]
        ls = int(g["node_label_seq"][j])
        entry = by_key.get((ch, ls))
        if entry is None:
            miss += 1
            continue                                     # node residue absent -> all zeros
        if entry[1] != g["node_aa"][j]:                  # numbering drift -> wrong mapping
            aa_mismatch += 1
            continue
        feat[j] = torch.tensor(_node_torsions(ch, ls, by_key), dtype=torch.float32)
    if aa_mismatch:
        raise ValueError(f"{cid}: {aa_mismatch} node AA mismatches (residue<->graph "
                         f"misalignment); refusing to write")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cid": cid, "num_nodes": n,
                "torsion_node_version": C.TORSION_NODE_VERSION, "tors_feat": feat}, out_path)
    return {"cid": cid, "num_nodes": n, "missing_nodes": miss}


_BASE_DIR = {"train": C.GRAPH_CACHE, "dms": C.DMS_GRAPH_CACHE}
_OUT_DIR = {"train": C.TORSION_NODE_CACHE, "dms": C.TORSION_NODE_DMS_CACHE}


def _worker(args):
    cid, which, force = args
    base = _BASE_DIR[which] / f"{cid}.pt"
    out = _OUT_DIR[which] / f"{cid}.pt"
    if out.exists() and not force:
        return {"cid": cid, "which": which, "skipped": True}
    try:
        r = build_one(cid, base, out); r["which"] = which
        return r
    except Exception as e:                                # noqa: BLE001
        return {"cid": cid, "which": which, "error": str(e)}


def _cids_for(which: str) -> list[str]:
    cids = sorted(p.stem for p in _BASE_DIR[which].glob("*.pt"))
    if which == "train":
        cids = [c for c in cids if c not in C.EXCLUDE_CIDS]
    return cids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["train", "dms", "both"], default="both")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    whiches = ["train", "dms"] if a.which == "both" else [a.which]
    jobs = []
    for w in whiches:
        cids = _cids_for(w)
        if a.limit:
            cids = cids[:a.limit]
        jobs += [(c, w, a.force) for c in cids]
    print(f"[tors] {len(jobs)} jobs over {whiches}; procs={a.procs} dim={C.TORSION_DIM}",
          flush=True)

    if a.procs > 1:
        with Pool(a.procs) as pool:
            results = list(pool.imap_unordered(_worker, jobs, chunksize=8))
    else:
        results = [_worker(j) for j in jobs]

    ok = [r for r in results if "error" not in r and not r.get("skipped")]
    skipped = [r for r in results if r.get("skipped")]
    failed = [r for r in results if "error" in r]
    tot_missing = sum(r.get("missing_nodes", 0) for r in ok)
    print(f"[tors] built {len(ok)} (skipped {len(skipped)}); total residues with no "
          f"structure atoms (->zero torsion): {tot_missing}", flush=True)
    for r in failed:
        print(f"[tors] FAILED {r['which']} {r['cid']}: {r['error']}", flush=True)
    if failed:
        print(f"[tors] {len(failed)} FAILED -- investigate before training", flush=True)
        return 1
    print("[tors] done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
