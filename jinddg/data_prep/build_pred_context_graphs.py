#!/usr/bin/env python3
"""Rebuild the PREDICTED-structure DMS graphs with a 6 A context shell.

cache/pred_multi_graphs/<key>.pt holds one graph per predicted structure (AF3/ESMFold/... seeds and
samples), each carrying the source PDB in `src` and its interface DockQ. The structures do not need
re-predicting -- only the GRAPH does, so that `pred_input` is scored on graphs built the same way
the model was trained.

Same rule as data_prep/build_context_graphs.py: the reference cache's nodes stay the TARGETS, in
their original order, and every residue within --radius (heavy atom) of one is APPENDED with
y=IGNORE / mask=0. Context nodes are additionally required to be in the structure's mpnn seq_map,
so attach_mpnn/attach_if can featurise them.

  sbatch --array=0-15 scripts/sbatch_ctx6_predgraphs.sh
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.build_context_graphs import BB, EDGE_CUTOFF, _residues

# Every cache of graphs built over ALREADY-PREDICTED structures. None of them needs the structures
# re-predicted -- each entry carries its source file in `src` -- only the GRAPH redone under the
# ctx6 node rule. `--cache` picks which one.
CACHES = {
    "pred_multi": ("pred_multi_graphs", "pred_multi_if"),   # AF3/ESMFold DMS structure samples
    "stage": ("stage_graphs", None),                        # staged-refold intermediates (.cif)
    "pred_dms": ("pred_dms_graphs", None),                  # one predicted structure per DMS antibody
}
SRC = C.CACHE_DIR / "pred_multi_graphs"
DST = C.CACHE_DIR / "pred_multi_graphs_ctx6"
IF_DIR = C.CACHE_DIR / "pred_multi_if"


def seq_map_of(key: str):
    """The predicted structure's own mpnn seq_map, if it was built."""
    for d in (C.CACHE_DIR / "pred_multi_mpnn", IF_DIR):
        p = d / f"{key}.pt"
        if p.exists():
            try:
                return torch.load(p, map_location="cpu", weights_only=False).get("seq_map")
            except Exception:
                return None
    return None


def structure_path(key: str, ref: dict):
    """Where this graph's structure lives. Most caches record it in `src`; pred_dms_graphs does
    not, so fall back to the predicted-structure roots by antibody name. gemmi reads .cif and .pdb
    alike, so the extension does not matter -- only that the file exists."""
    s = ref.get("src")
    if s and Path(s).exists():
        return Path(s)
    ab = ref.get("antibody") or key
    # pred_dms_graphs was built from the TOP-1 protenix model of each antibody, which lives outside
    # the cache under the prediction root; the graph does not record the path, so reconstruct it.
    prot = Path("/home/psh/casp17/dms/protenix_v1") / ab / "submit" / "model_1.pdb"
    if prot.exists():
        return prot
    for root, pat in ((C.CACHE_DIR / "stage_structs_wt", f"{ab}*"),
                      (C.CACHE_DIR / "stage_structs", f"{key}*")):
        if not root.is_dir():
            continue
        for d in sorted(root.glob(pat)):
            for f in (list(d.glob("*.cif")) + list(d.glob("*.pdb")) if d.is_dir() else [d]):
                if f.is_file():
                    return f
    return None


def expand(key: str, radius: float, force: bool) -> dict:
    try:
        return _expand(key, radius, force)
    except Exception as e:                       # noqa: BLE001 - reported, never aborts the pool
        return {"key": key, "status": "error", "detail": f"{type(e).__name__}: {e}"}


def _expand(key: str, radius: float, force: bool) -> dict:
    outp = DST / f"{key}.pt"
    if outp.exists() and not force:
        return {"key": key, "status": "cached"}
    ref = torch.load(SRC / f"{key}.pt", map_location="cpu", weights_only=False)
    pdb = structure_path(key, ref)
    if pdb is None:
        return {"key": key, "status": "no_structure",
                "detail": f"src={ref.get('src', '<absent>')}"}

    struct = _residues(pdb)
    core = [(c, int(l)) for c, l in zip(ref["node_chain"], ref["node_label_seq"])]
    missing = [k for k in core if k not in struct]
    if missing:
        return {"key": key, "status": "core_not_in_structure", "detail": missing[:3]}

    keys = list(struct)
    xyz, owner = [], []
    for i, k in enumerate(keys):
        for v in struct[k][1]:
            xyz.append(v); owner.append(i)
    xyz = np.asarray(xyz, float); owner = np.asarray(owner)
    hit = cKDTree(xyz).query_ball_point(np.concatenate([struct[k][1] for k in core]), radius)
    near = {int(i) for h in hit for i in owner[np.asarray(h, dtype=int)]} if len(hit) else set()

    sm = seq_map_of(key)
    core_set = set(core)
    ctx = sorted(k for k in (keys[i] for i in near)
                 if k not in core_set and all(b in struct[k][3] for b in BB)
                 and (sm is None or k in sm))
    nodes = core + ctx
    n, n_core = len(nodes), len(core)

    chain_side = {k[0]: s for k, s in zip(core, ref["node_side"])}
    unknown = sorted({k[0] for k in ctx} - set(chain_side))
    if unknown:
        # A context chain the CORE never touches has no side from the reference graph. That is
        # routine for a multi-chain antigen (3wd5's TNF trimer A1/A2/A3): a stage graph whose
        # interface only reaches A1 and A3 still pulls A2 into the 6 A shell. The graph has
        # exactly two sides, and the antibody chains are enumerated on the reference, so any
        # chain that is not one of them is antigen. Only bail out when that list is absent.
        ab_chains = set(ref.get("ab_chain_seqs") or {}) | {
            c for c, s in chain_side.items() if s == "ab"}
        if not (ref.get("ab_chain_seqs") or {}):
            return {"key": key, "status": "context_chain_without_side", "detail": unknown[:3]}
        for c in unknown:
            chain_side[c] = "ab" if c in ab_chains else "ag"
    side_of = {k: s for k, s in zip(core, ref["node_side"])}
    for k in ctx:
        side_of[k] = chain_side[k[0]]
    side = np.array([0 if side_of[k] == "ab" else 1 for k in nodes], dtype=np.int64)

    xyz2, own2 = [], []
    for i, k in enumerate(nodes):
        for v in struct[k][1]:
            xyz2.append(v); own2.append(i)
    xyz2 = np.asarray(xyz2, float); own2 = np.asarray(own2)
    best: dict = {}
    pr = cKDTree(xyz2).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pr.size:
        a2, b2 = own2[pr[:, 0]], own2[pr[:, 1]]
        mm = a2 != b2
        d = np.linalg.norm(xyz2[pr[mm, 0]] - xyz2[pr[mm, 1]], axis=1)
        for u, v, dist in zip(a2[mm], b2[mm], d):
            lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
            if (lo, hi) not in best or dist < best[(lo, hi)]:
                best[(lo, hi)] = float(dist)
    if best:
        ei = torch.tensor(list(best), dtype=torch.long).t().contiguous()
        ea = torch.tensor([[dist, 1.0 if side[lo] != side[hi] else 0.0]
                           for (lo, hi), dist in best.items()], dtype=torch.float32)
        edge_index = torch.cat([ei, ei.flip(0)], 1); edge_attr = torch.cat([ea, ea], 0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    T = ref["y"].shape[1] if ref["y"].dim() == 2 else C.N_TARGETS
    y = torch.full((n, T), C.IGNORE_INDEX, dtype=ref["y"].dtype if ref["y"].dim() == 2
                   else torch.int8)
    mask = torch.zeros((n, T), dtype=torch.float32)
    if ref["y"].dim() == 2:
        y[:n_core] = ref["y"]; mask[:n_core] = ref["mask"].float()

    out = dict(ref)
    out.update({
        "num_nodes": n, "n_core": n_core, "context_radius": float(radius),
        "aa_idx": torch.tensor([C.aa_to_idx(struct[k][2]) for k in nodes], dtype=torch.long),
        "side": torch.from_numpy(side),
        "pos": torch.tensor(np.stack([struct[k][0] for k in nodes]), dtype=torch.float32),
        "edge_index": edge_index, "edge_attr": edge_attr, "y": y, "mask": mask,
        "node_chain": [k[0] for k in nodes], "node_label_seq": [k[1] for k in nodes],
        "node_side": [side_of[k] for k in nodes], "node_aa": [struct[k][2] for k in nodes],
        "node_is_core": [True] * n_core + [False] * len(ctx),
    })
    DST.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".pt.tmp")
    torch.save(out, tmp); tmp.replace(outp)
    return {"key": key, "status": "ok", "n_core": n_core, "n_ctx": len(ctx)}


def main() -> int:
    global SRC, DST, IF_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="pred_multi", choices=sorted(CACHES))
    ap.add_argument("--radius", type=float, default=6.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    _src, _if = CACHES[a.cache]
    SRC = C.CACHE_DIR / _src
    DST = C.CACHE_DIR / f"{_src}_ctx6"
    IF_DIR = (C.CACHE_DIR / _if) if _if else DST
    if not DST.name.endswith("_ctx6"):
        raise SystemExit(f"refusing to write to {DST}")

    keys = sorted(p.stem for p in SRC.glob("*.pt"))[a.shard::a.nshards]
    print(f"[predctx] shard {a.shard}/{a.nshards}: {len(keys)} structures -> {DST}", flush=True)
    fn = partial(expand, radius=a.radius, force=a.force)
    with Pool(processes=a.procs) as pool:
        res = pool.map(fn, keys, chunksize=8)
    for k, v in Counter(r["status"] for r in res).most_common():
        print(f"  status {k}: {v}")
    for r in [x for x in res if x["status"] not in ("ok", "cached")][:8]:
        print(f"  FAIL {r['key']}: {r['status']} {r.get('detail', '')}")
    ok = [r for r in res if r["status"] == "ok"]
    if ok:
        nc = sum(r["n_core"] for r in ok); nx = sum(r["n_ctx"] for r in ok)
        print(f"[predctx] {len(ok)} built: {nc:,} target + {nx:,} context (x{(nc+nx)/max(nc,1):.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
