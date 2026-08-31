#!/usr/bin/env python3
"""Build the CONTEXT-SHELL generation of a graph cache: same targets, plus their surroundings.

Until now a graph's nodes WERE its prediction targets, so a target residue sitting at the edge of
the graph had to be predicted with most of its neighbourhood missing (measured over the 22 DMS
complexes: 10.9 % of target nodes had <=3 neighbours at 4.5 A, and 4 were fully isolated).

This builder writes a NEW cache in which

  nodes  = TARGET nodes, in their ORIGINAL ORDER          (indices 0 .. n_core-1)
        ++ CONTEXT nodes, every other residue with a heavy atom within --radius of a target
  edges  = the standard 4.5 A rule recomputed over the whole expanded set
  y/mask = copied verbatim for the target rows; ALL-ZERO for the context rows

so context residues feed message passing but can never reach the loss (every loss is a boolean
select over `mask`, model/losses.py:24-31) nor the DMS eval (which scatters by `node_idx`).

Nothing is read-modify-written: nodes, coordinates and edges are re-derived from the STRUCTURE.
`--src` is opened read-only, for two things only -- (a) to assert the re-derived target set matches
it element-for-element AND in order, which is what keeps every stored `node_idx` valid, and (b) to
copy the y/mask rows so no label is re-joined and no label can drift.

  srun -p cpu -c 16 --mem=64G -t 240 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_context_graphs.py \
      --pdb-source complex --procs 16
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

EDGE_CUTOFF = 4.5          # unchanged edge rule
CTX_RADIUS = 6.0           # heavy-atom shell around the target nodes
BB = ("N", "CA", "C", "O")

# --src / --dst per structure source. `src` is the CURRENT-generation cache (read-only reference),
# `dst` its _ctx6 twin. Both are resolved through config, so they follow MLGRAPH_NS automatically
# only where that is wanted -- here we spell them out because this script must see BOTH generations.
BASE = C.CACHE_DIR
SOURCES = {
    "complex":  (BASE / "graphs",                       BASE / "graphs_ctx6"),
    "extra":    (BASE / "dms_graphs",                   BASE / "dms_graphs_ctx6"),
    "gp":       (C.GENERAL_PROTEIN_DIR / "graphs",      C.GENERAL_PROTEIN_DIR / "graphs_ctx6"),
    "skempi":   (BASE / "skempi" / "graphs",            BASE / "skempi" / "graphs_ctx6"),
    # SKEMPI EVAL graphs are a DIFFERENT node set from the SKEMPI train graphs (whole-complex,
    # 343 cids, and they carry node_auth_num because the BA-DDG entry set addresses residues by
    # author numbering). Same structures + same residue_map as "skempi", so everything below
    # treats it as skempi via _skempi_like().
    "skempi_eval": (BASE / "skempi" / "eval_graphs",    BASE / "skempi" / "eval_graphs_ctx6"),
    "src":      (BASE / "ddg_sources" / "graphs",       BASE / "ddg_sources" / "graphs_ctx6"),
    "ext":      (BASE / "ext_graphs",                   BASE / "ext_graphs_ctx6"),
}


def _skempi_like(source: str) -> bool:
    """The SKEMPI train and eval caches share structures, residue_maps and chain conventions."""
    return source in ("skempi", "skempi_eval")


_EXT_SPEC: dict[str, dict] | None = None    # cid -> spec, pooled over the bench_ext_*.json manifests


def _ext_specs() -> dict[str, dict]:
    """The external benchmark graphs are not in any complex dir -- each universe manifest carries
    its own structure path AND its ab/ag chain lists. Pool them so one lookup serves every
    universe (flu / her2 / sbe / ...). The chain lists matter: an ext cid like
    `SBEM_CAD6_GKR01I` has no `<pdb>_<ab>_<ag>` structure to parse sides out of."""
    global _EXT_SPEC
    if _EXT_SPEC is None:
        import json
        _EXT_SPEC = {}
        for p in sorted(C.CACHE_DIR.glob("bench_ext_*.json")):
            try:
                u = json.loads(p.read_text())
            except Exception:
                continue
            for cid, spec in u.get("cids", {}).items():
                _EXT_SPEC.setdefault(cid, spec)
    return _EXT_SPEC


def pdb_candidates(cid: str, source: str) -> list[Path]:
    """Every structure file this cid's graph could have been built from, best guess first.

    `ddg_sources` pools entries from many upstream collections and the same PDB id can exist BOTH
    as a raw RCSB download and as an RDE-cleaned SKEMPI structure, with different residue
    numbering. Rather than pick one and hope, hand the caller all of them -- it can keep whichever
    resolves every target node, which is a decisive test."""
    if source != "src":
        p = pdb_path(cid, source)
        return [p] if p is not None else []
    from jinddg.data_prep.ddg_sources import SRC_EXTRA_DIR
    parts = cid.split("_")
    # The PDB id sits in a different field depending on the upstream collection
    # ("abbind_1bj1_HL_VW", "1AO7_ABC_DE", "bpti_bt_2r9p", "flab_d44_1mlc"), so try EVERY field,
    # most-likely first: the one before the two partner-chain fields, then the last, then the rest.
    order = ([parts[-3]] if len(parts) >= 3 else []) + [parts[-1], parts[0]] + parts
    if "hm" in parts:
        # AB-Bind homology models are filed as HM_<id>.pdb, and only the "*_hm_*" cids want them --
        # aliasing HM_<id> onto <id> globally would hand the MODEL to the crystal cid as well.
        order = [f"hm_{s}" for s in order] + order
    idx = _pdb_index()
    out = [SRC_EXTRA_DIR / f"{cid}.pdb"]
    for s in order:
        out += idx.get(s.lower(), [])
    q = _ext_specs().get(cid, {}).get("pdb")
    if q:
        out.append(Path(q))
    seen, uniq = set(), []
    for p in out:
        if p.exists() and str(p) not in seen:
            seen.add(str(p)); uniq.append(p)
    return uniq


_PDB_INDEX: dict | None = None


def _pdb_index() -> dict:
    """{lowercased stem: [pdb paths]} over every root that holds ddg_sources structures.

    Ordered so a collection's OWN cleaned structure beats the plain RCSB download of the same id
    -- AB-Bind and the SKEMPI/RDE set both renumber, and the graphs follow their own copy. Built
    once (a bounded, one-level listing; no recursive walk)."""
    global _PDB_INDEX
    if _PDB_INDEX is not None:
        return _PDB_INDEX
    from jinddg.data_prep.ddg_sources import RAW_DIR, RAW_PDB_DIR, SRC_EXTRA_DIR
    roots = [SRC_EXTRA_DIR, RAW_DIR / "AB-Bind-Database", C.SKEMPI_PDB_DIR, RAW_PDB_DIR]
    if RAW_DIR.exists():
        for d in sorted(x for x in RAW_DIR.iterdir() if x.is_dir() and x.name != "pdb"):
            # two levels: collections file their structures either flat or one dir down
            # (igdesign/examples/5ngv.pdb)
            roots.append(d)
            roots += sorted(x for x in d.iterdir() if x.is_dir() and not x.name.startswith("."))
    _PDB_INDEX = {}
    for r in roots:
        if not r.is_dir():
            continue
        for p in r.glob("*.pdb"):
            _PDB_INDEX.setdefault(p.stem.lower(), []).append(p)
    return _PDB_INDEX


def pdb_path(cid: str, source: str) -> Path | None:
    """Locate the structure a cache's graphs were built from."""
    if source == "gp":
        p = C.GP_COMPLEX_DIR / f"{cid}.pdb"
    elif _skempi_like(source):
        p = C.SKEMPI_PDB_DIR / f"{cid.split('_')[0]}.pdb"
    elif source == "src":
        # ddg_sources cids are "<PDBID>_<part1>_<part2>" (e.g. 1AHW_AB_C) or "<src>_<PDBID>_...".
        # Structures are filed by bare PDB id and split across three roots: the source's own
        # `extra` dir, the raw download dir, and -- for the 320 SKEMPI-style unprefixed cids --
        # the cleaned SKEMPI PDB dir.
        from jinddg.data_prep.ddg_sources import RAW_PDB_DIR, SRC_EXTRA_DIR
        parts = cid.split("_")
        # the PDB id is the field just before the two partner-chain fields
        stems = [parts[-3]] if len(parts) >= 3 else [parts[0]]
        cands = [SRC_EXTRA_DIR / f"{cid}.pdb"]
        for s in stems:
            for v in (s, s.upper(), s.lower()):
                cands += [RAW_PDB_DIR / f"{v}.pdb", C.SKEMPI_PDB_DIR / f"{v}.pdb"]
        for cand in cands:
            if cand.exists():
                return cand
        q = _ext_specs().get(cid, {}).get("pdb")     # flu cids live in a universe manifest
        return Path(q) if q and Path(q).exists() else None
    elif source == "ext":
        q = _ext_specs().get(cid, {}).get("pdb")
        return Path(q) if q and Path(q).exists() else None
    else:                       # complex / extra -> FoldX complexes, then locally built
        p = C.COMPLEX_DIR / f"{cid}.pdb"
        if not p.exists():
            p = C.EXTRA_DIR / f"{cid}.pdb"
    return p if p.exists() else None


def chain_sides(cid: str, struct: dict, core: list, core_sides: list,
                source: str) -> dict | None:
    """chain -> 'ab'/'ag' for EVERY chain in the structure.

    Target nodes pin the sides of the chains they occupy, but a chain can legitimately hold no
    target and still sit within the context radius (e.g. 2NY7_HL_G: only H contacts the antigen,
    yet L is right behind it). Those chains need a side from somewhere else, and there are three
    possible sources that DISAGREE with each other:

      manifest    the external universes state `ab`/`ag` chain lists outright -- authoritative
      positional  the FoldX complexes RE-LETTER chains A,B,C.. in partner1-then-partner2 order,
                  so the cid's letters are meaningless there and only the ORDER carries the split
      literal     SKEMPI/ddg_sources PDBs keep author chain ids, so the cid's `<pdb>_<p1>_<p2>`
                  letters are the real ones

    Rather than guess which convention a cache follows, try each and keep the first that agrees
    with every side the target nodes already pinned. Returns None if none of them agrees -- that
    is a real inconsistency and must not be papered over with a default."""
    observed = {k[0]: s for k, s in zip(core, core_sides)}
    chains = sorted({k[0] for k in struct})
    cands: list[dict] = []

    spec = _ext_specs().get(cid) if source in ("ext", "src") else None
    if spec and spec.get("ab") and spec.get("ag"):
        ab, ag = set(spec["ab"]), set(spec["ag"])
        cands.append({c: ("ab" if c in ab else "ag") for c in chains if c in ab | ag})

    parts = cid.split("_")
    if len(parts) >= 3:
        # The partner spec is the LAST TWO fields: ddg_sources cids carry a source prefix
        # ("abbind_2jel_HL_P"), so parts[1]/parts[2] would read "2jel"/"HL" and invert the split.
        ab_f, ag_f = parts[-2], parts[-1]
        n_ag = len(ag_f)
        cands.append({c: ("ab" if i < len(chains) - n_ag else "ag")     # positional
                      for i, c in enumerate(chains)})
        ab_spec, ag_spec = set(ab_f), set(ag_f)
        cands.append({c: ("ab" if c in ab_spec else "ag") for c in chains   # literal
                      if c in ab_spec | ag_spec})

    for guess in cands:
        if all(observed.get(c, s) == s for c, s in guess.items()):
            out = dict(guess)
            out.update(observed)            # observed always wins
            return out
    return observed if not cands else None


def expand(cid: str, src_dir: Path, dst_dir: Path, source: str, radius: float,
           force: bool) -> dict:
    """Re-derive one graph from its structure with a context shell appended.

    Never raises: one malformed cid out of 41,050 must not abort the pool and lose the rest."""
    try:
        return _expand(cid, src_dir, dst_dir, source, radius, force)
    except Exception as e:                              # noqa: BLE001 - reported, not swallowed
        return {"cid": cid, "status": "error", "detail": f"{type(e).__name__}: {e}"}


def _expand(cid: str, src_dir: Path, dst_dir: Path, source: str, radius: float,
            force: bool) -> dict:
    outp = dst_dir / f"{cid}.pt"
    if outp.exists() and not force:
        return {"cid": cid, "status": "cached"}
    ref = torch.load(src_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
    if ref["y"].dim() != 2 or ref["mask"].dim() != 2:
        # A few eval-only complexes (the locally-built 6oge/5tru/7fae DMS overrides) still carry a
        # legacy 1-D placeholder grid. They hold NO FoldX labels at all (mask.sum()==0) and are
        # excluded from split.train, so an all-zero [N,20] grid is the faithful conversion -- their
        # real supervision comes from dms_labels.json against the dms_graphs cache.
        if float(ref["mask"].sum()) != 0.0:
            return {"cid": cid, "status": "legacy_1d_with_labels",
                    "detail": f"y{tuple(ref['y'].shape)} mask sum {float(ref['mask'].sum())}"}
        n0 = int(ref["num_nodes"])
        ref = dict(ref)
        ref["y"] = torch.full((n0, C.N_TARGETS), C.IGNORE_INDEX, dtype=torch.int8)
        ref["mask"] = torch.zeros((n0, C.N_TARGETS), dtype=torch.float32)
    core = [(c, int(l)) for c, l in zip(ref["node_chain"], ref["node_label_seq"])]

    cands = pdb_candidates(cid, source)
    if not cands:
        return {"cid": cid, "status": "no_pdb"}
    rmaps = residue_maps(cid, source)
    # Pick the (structure, numbering) pair that resolves EVERY target node. A cid can have several
    # plausible structures (raw RCSB vs RDE-cleaned) under two numbering systems (author vs
    # label_seq); "contains all target nodes" is the decisive test, and anything less means we are
    # not looking at the graph's own structure.
    struct = pdb = None
    struct_auth = None      # node key -> AUTHOR seqid, only when a residue_map re-keyed the struct
    best = None
    ref_aa = list(ref["node_aa"])
    for p in cands:
        plain = _residues(p)
        iced = _residues(p, with_icode=True) if any(r is not None for r in rmaps) else None
        for rm in rmaps:
            s = plain if rm is None else {(k[0], rm[k]): v for k, v in iced.items() if k in rm}
            # Keep the AUTHOR numbering alongside: caches that address residues by author seqid
            # (the SKEMPI eval graphs, whose consumers look mutations up by mut["resseq"]) must
            # keep node_auth_num, and after the re-key the author number is no longer in the key.
            auth = None if rm is None else {(k[0], rm[k]): k[1] for k in iced if k in rm}
            miss = [k for k in core if k not in s]
            # Resolving every key is NOT enough: two different entries can share a numbering and
            # still be different molecules. Require the RESIDUE IDENTITIES to match too -- without
            # this, abdesign_1xgp picked a structure whose node 0 is Q where the graph says S.
            mism = ([] if miss else
                    [k for k, a in zip(core, ref_aa) if s[k][2] != a])
            score = (len(miss), len(mism))
            if score == (0, 0):
                struct, pdb, struct_auth = s, p, auth
                break
            if best is None or score < best[0]:
                best = (score, p.name, miss[:3], [(k, a, s[k][2]) for k, a in
                                                 zip(core, ref_aa) if k in s and s[k][2] != a][:3])
        if struct is not None:
            break
    if struct is None:
        (nmiss, nmis), name, ex_miss, ex_mism = best
        return {"cid": cid,
                "status": "core_not_in_structure" if nmiss else "core_aa_mismatch",
                "detail": f"{name}: {nmiss} absent {ex_miss} / {nmis} wrong-aa {ex_mism} "
                          f"of {len(core)}; tried {len(cands)} pdb x {len(rmaps)} numbering"}

    # --- context shell: residues with a heavy atom within `radius` of ANY target residue -------
    keys = list(struct)
    xyz, owner = [], []
    for i, k in enumerate(keys):
        for v in struct[k][1]:
            xyz.append(v); owner.append(i)
    xyz = np.asarray(xyz, float); owner = np.asarray(owner)
    core_xyz = np.concatenate([struct[k][1] for k in core])
    hit = cKDTree(xyz).query_ball_point(core_xyz, radius)
    near = {int(i) for h in hit for i in owner[np.asarray(h, dtype=int)]} if len(hit) else set()
    core_set = set(core)
    # Context residues MUST be featurisable. attach_mpnn/attach_if gather by (chain,label_seq)
    # through the mpnn_struct seq_map, and attach_mpnn RAISES once >2 % of nodes are missing from
    # it (dataset.py:143). A backbone check is not sufficient -- that cache was built by a
    # different parse, so require actual seq_map membership when the cache exists. A context node
    # absent from it could only ever contribute a zero feature row anyway.
    sm = _seq_map(cid)
    ctx = sorted(k for k in (keys[i] for i in near)
                 if k not in core_set and all(b in struct[k][3] for b in BB)
                 and (sm is None or k in sm))
    nodes = core + ctx
    n, n_core = len(nodes), len(core)

    # A context residue takes the side of its own chain (every chain belongs wholly to one partner).
    chain_side = chain_sides(cid, struct, core, ref["node_side"], source)
    if chain_side is None:
        return {"cid": cid, "status": "chain_side_conflict"}
    unknown = sorted({k[0] for k in ctx} - set(chain_side))
    if unknown:
        return {"cid": cid, "status": "context_chain_without_side", "detail": unknown[:3]}
    side_of = {k: s for k, s in zip(core, ref["node_side"])}
    for k in ctx:
        side_of[k] = chain_side[k[0]]
    side = np.array([0 if side_of[k] == "ab" else 1 for k in nodes], dtype=np.int64)

    # --- edges: the standard 4.5 A rule over the EXPANDED node set ----------------------------
    xyz2, own2 = [], []
    for i, k in enumerate(nodes):
        for v in struct[k][1]:
            xyz2.append(v); own2.append(i)
    xyz2 = np.asarray(xyz2, float); own2 = np.asarray(own2)
    best: dict[tuple[int, int], float] = {}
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
        edge_index = torch.cat([ei, ei.flip(0)], 1)
        edge_attr = torch.cat([ea, ea], 0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    # --- labels: target rows copied verbatim, context rows zero -------------------------------
    T = ref["y"].shape[1]
    y = torch.full((n, T), C.IGNORE_INDEX, dtype=ref["y"].dtype)
    mask = torch.zeros((n, T), dtype=torch.float32)
    y[:n_core] = ref["y"]
    mask[:n_core] = ref["mask"].float()

    data = {
        "cid": cid, "num_nodes": n, "label_version": 2,
        "n_core": n_core,                      # rows [0, n_core) are the prediction targets
        "context_radius": float(radius),
        "aa_idx": torch.tensor([C.aa_to_idx(struct[k][2]) for k in nodes], dtype=torch.long),
        "side": torch.from_numpy(side),
        "pos": torch.tensor(np.stack([struct[k][0] for k in nodes]), dtype=torch.float32),
        "edge_index": edge_index, "edge_attr": edge_attr,
        "y": y, "mask": mask,
        "node_chain": [k[0] for k in nodes],
        "node_label_seq": [k[1] for k in nodes],
        "node_side": [side_of[k] for k in nodes],
        "node_aa": [struct[k][2] for k in nodes],
        "node_is_core": [True] * n_core + [False] * len(ctx),
    }
    if "node_auth_num" in ref:
        # Carry the author numbering forward for EVERY node (targets and context alike), and
        # verify the target rows reproduce the reference exactly -- a silently shifted auth number
        # would make every downstream mutation lookup miss and still exit 0.
        auth_num = [(k[1] if struct_auth is None else struct_auth[k]) for k in nodes]
        want = [int(x) for x in ref["node_auth_num"]]
        if [int(x) for x in auth_num[:n_core]] != want:
            return {"cid": cid, "status": "auth_num_mismatch",
                    "detail": f"{sum(int(a) != b for a, b in zip(auth_num[:n_core], want))}"
                              f"/{n_core} target nodes disagree with the reference numbering"}
        data["node_auth_num"] = auth_num
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(outp)
    return {"cid": cid, "status": "ok", "n_core": n_core, "n_ctx": len(ctx),
            "n_edges": len(best)}


def _seq_map(cid: str):
    """The mpnn_struct seq_map {(chain,label_seq): row}, or None if that cache is absent."""
    p = C.mpnn_struct_path(cid)
    if not p.exists():
        from jinddg.data_prep.ddg_sources import SRC_MPNN_DIR
        p = SRC_MPNN_DIR / f"{cid}.pt"
        if not p.exists():
            return None
    try:
        return torch.load(p, map_location="cpu", weights_only=False)["seq_map"]
    except Exception:
        return None


def residue_maps(cid: str, source: str) -> list:
    """Numbering candidates to try, as {(chain, author seqid): label_seq} maps. `None` means
    'the structure is already in the cache's numbering' and is always tried."""
    rm = residue_map(cid, source)
    return [rm, None] if rm is not None else [None]


def residue_map(cid: str, source: str) -> dict | None:
    """{(chain, AUTHOR seqid): label_seq} for caches numbered by label_seq.

    The ddg_sources and SKEMPI graphs address residues by label_seq, but the PDBs on disk are in
    AUTHOR numbering -- looking a label_seq key up in the parsed structure silently misses (it was
    114 'core_not_in_structure' failures). Each of those caches ships a residue_map json giving
    the correspondence; without it the two numbering systems cannot be reconciled."""
    import json
    from jinddg.data_prep.ddg_sources import SRC_EXTRA_DIR
    if source == "src":
        # ddg_sources pools two naming conventions: source-prefixed cids ("abbind_1bj1_HL_VW")
        # carry their own residue_map, while the 320 UNPREFIXED ones ("1AO7_ABC_DE") are the
        # SKEMPI set and their map lives in the SKEMPI extra dir.
        cands = [SRC_EXTRA_DIR / f"{cid}.json", C.SKEMPI_EXTRA_DIR / f"{cid}.json"]
    elif _skempi_like(source):
        cands = [C.SKEMPI_EXTRA_DIR / f"{cid}.json"]
    else:
        return None
    p = next((q for q in cands if q.exists()), None)
    if p is None:
        return None
    j = json.loads(p.read_text())
    if j.get("numbering") != "label_seq":
        return None
    out = {}
    for ch, rows in j.get("residue_map", {}).items():
        for r in rows:
            # row = [label_seq, auth_seq, icode, resname]
            out[(ch, int(r[1]), (r[2] or "").strip())] = int(r[0])
    return out or None


def _residues(pdb: Path, with_icode: bool = False) -> dict:
    """{key: (ca_xyz[3], heavy_atoms[Mx3], aa1, {atom names})}, key (chain, resseq) or, with
    `with_icode`, (chain, resseq, icode).

    Antibody structures number CDR insertions as 100/100A/100B, all sharing one resseq. Keying by
    resseq alone collapses them onto one entry and loses the rest -- that is what left 19
    abdesign_* graphs short at exactly H52 / H104 / H105. The residue_map jsons carry the icode,
    so the icode-aware key is what lets those be matched."""
    import gemmi
    out = {}
    for ch in gemmi.read_structure(str(pdb))[0]:
        for res in ch:
            name = {"MSE": "MET"}.get(res.name, res.name)
            if name not in C.THREE_TO_ONE:
                continue
            atoms, names = [], set()
            for a in res:
                if a.is_hydrogen():
                    continue
                atoms.append([a.pos.x, a.pos.y, a.pos.z]); names.add(a.name)
            if not atoms:
                continue
            ca = next((a for a in res if a.name == "CA"), None)
            ca_xyz = ([ca.pos.x, ca.pos.y, ca.pos.z] if ca is not None
                      else list(np.mean(atoms, axis=0)))
            ic = (res.seqid.icode or " ").strip()
            key = (ch.name, res.seqid.num, ic) if with_icode else (ch.name, res.seqid.num)
            if key in out and not with_icode and ic:
                continue                    # keep the un-inserted residue for the plain key
            out[key] = (np.asarray(ca_xyz, float), np.asarray(atoms, float),
                        C.THREE_TO_ONE[name], names)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--radius", type=float, default=CTX_RADIUS)
    ap.add_argument("--cids", help="comma-separated subset")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="rewrite existing _ctx6 files")
    a = ap.parse_args()

    src_dir, dst_dir = SOURCES[a.pdb_source]
    # HARD RULE (user 2026-08-17): never write into the existing generation.
    if not dst_dir.name.endswith("_ctx6"):
        raise SystemExit(f"refusing to write to {dst_dir}: destination must end in _ctx6")
    if dst_dir.resolve() == src_dir.resolve():
        raise SystemExit(f"refusing: --src and --dst are the same directory ({src_dir})")
    if not src_dir.exists():
        raise SystemExit(f"reference cache missing: {src_dir}")

    cids = ([c for c in a.cids.split(",") if c] if a.cids
            else sorted(p.stem for p in src_dir.glob("*.pt")))
    cids = cids[a.shard::a.nshards]
    print(f"[ctx] {a.pdb_source}: {src_dir} -> {dst_dir}", flush=True)
    print(f"[ctx] shard {a.shard}/{a.nshards}: {len(cids)} cids, radius {a.radius} A, "
          f"procs {a.procs}", flush=True)

    fn = partial(expand, src_dir=src_dir, dst_dir=dst_dir, source=a.pdb_source,
                 radius=a.radius, force=a.force)
    if a.procs > 1 and len(cids) > 1:
        with Pool(processes=a.procs) as pool:
            res = pool.map(fn, cids, chunksize=8)
    else:
        res = [fn(c) for c in cids]

    for k, v in Counter(r["status"] for r in res).most_common():
        print(f"  status {k}: {v}")
    bad = [r for r in res if r["status"] not in ("ok", "cached")]
    for r in bad[:10]:
        print(f"  FAIL {r['cid']}: {r['status']} {r.get('detail', '')}")
    ok = [r for r in res if r["status"] == "ok"]
    if ok:
        nc = sum(r["n_core"] for r in ok); nx = sum(r["n_ctx"] for r in ok)
        print(f"[ctx] {len(ok)} built: {nc:,} target + {nx:,} context nodes "
              f"(x{(nc + nx) / max(nc, 1):.2f}), {sum(r['n_edges'] for r in ok):,} edges")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
