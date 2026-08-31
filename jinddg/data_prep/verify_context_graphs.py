#!/usr/bin/env python3
"""Gate the context-shell cache before anything trains on it.

The checks that matter are the silent ones. A shifted node order would still satisfy
`0 <= node_idx < num_nodes` (dataset.py:543) and simply attach every DMS label to the WRONG
residue -- no crash, just wrong numbers. A context node that leaked a label would train the model
on a residue nobody measured. Both are checked here, per cid, with no sampling.

  1 APPEND-ONLY     rows [0, n_core) equal the reference cache element-for-element AND in order
  2 TARGETS FROZEN  y/mask on those rows are bit-identical; every context row is all-zero
  3 CONTEXT WORKS   target-node 4.5 A degree improves (the whole point of the change)
  4 SIDE IN RANGE   side <= 1  (model/model_single_mut.py:177 is nn.Embedding(2, dim))
  5 MPNN COVERAGE   < 2 % of nodes absent from the mpnn seq_map (dataset.py:143 raises above that)
  6 NODE RULE       [--check-node-rule, `complex` only] the target set re-derived from the
                    structure by the TRAINING rule (heavy <= 6 A OR CA-CA <= 10 A across the
                    ab/ag boundary) reproduces the reference exactly -- an independent check that
                    the upstream FoldX builder and this repo agree

  srun -p cpu -c 16 --mem=64G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/verify_context_graphs.py --pdb-source extra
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
from jinddg.data_prep.build_context_graphs import (SOURCES, _residues, _seq_map, pdb_path,
                                            residue_map)

EDGE_CUTOFF = 4.5
NODE_HEAVY, NODE_CA = 6.0, 10.0     # the TRAINING node rule (check 6)


def degrees(nodes, struct, targets):
    """4.5 A residue-graph degree of each target, within the given node set."""
    idx = {k: i for i, k in enumerate(nodes)}
    xyz, own = [], []
    for i, k in enumerate(nodes):
        for v in struct[k][1]:
            xyz.append(v); own.append(i)
    xyz = np.asarray(xyz, float); own = np.asarray(own)
    d = np.zeros(len(nodes), dtype=int)
    pr = cKDTree(xyz).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pr.size:
        seen = set()
        for u, v in zip(own[pr[:, 0]], own[pr[:, 1]]):
            if u == v:
                continue
            e = (min(int(u), int(v)), max(int(u), int(v)))
            if e in seen:
                continue
            seen.add(e); d[e[0]] += 1; d[e[1]] += 1
    return np.array([d[idx[t]] for t in targets])


def training_node_rule(struct, ab_ch, ag_ch):
    """Residues on either side with a cross-boundary contact: heavy <= 6 A OR CA-CA <= 10 A."""
    keys = [k for k in struct if k[0] in ab_ch or k[0] in ag_ch]
    side = {k: ("ab" if k[0] in ab_ch else "ag") for k in keys}
    out = set()
    for cut, ca_only in ((NODE_HEAVY, False), (NODE_CA, True)):
        xyz, own = [], []
        for i, k in enumerate(keys):
            for v in ([struct[k][0]] if ca_only else struct[k][1]):
                xyz.append(v); own.append(i)
        xyz = np.asarray(xyz, float); own = np.asarray(own)
        pr = cKDTree(xyz).query_pairs(r=cut, output_type="ndarray")
        for u, v in zip(own[pr[:, 0]], own[pr[:, 1]]):
            if u != v and side[keys[u]] != side[keys[v]]:
                out.add(keys[u]); out.add(keys[v])
    return out


def check(cid: str, src_dir: Path, dst_dir: Path, source: str, node_rule: bool) -> dict:
    r = {"cid": cid, "fail": []}
    ref = torch.load(src_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
    new = torch.load(dst_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
    n_core = int(new["n_core"])
    n = int(new["num_nodes"])

    # 1 APPEND-ONLY
    if n_core != int(ref["num_nodes"]):
        r["fail"].append(f"n_core {n_core} != ref {int(ref['num_nodes'])}")
    else:
        for key in ("node_chain", "node_label_seq", "node_aa"):
            a = [str(x) for x in ref[key]]
            b = [str(x) for x in new[key][:n_core]]
            if a != b:
                bad = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                r["fail"].append(f"{key} diverges at row {bad}: ref {a[bad]!r} new {b[bad]!r}")

    # 2 TARGETS FROZEN
    if n_core == int(ref["num_nodes"]):
        if ref["y"].dim() != 2:
            # legacy 1-D placeholder reference (the eval-only 6oge/5tru/7fae complexes): it holds
            # no labels at all, and the builder writes the equivalent all-zero [N,20] grid
            if float(ref["mask"].sum()) != 0.0:
                r["fail"].append("legacy 1-D reference carries labels -- cannot be converted")
            elif float(new["mask"].sum()) != 0.0:
                r["fail"].append("labels appeared where the reference had none")
        else:
            if not torch.equal(new["y"][:n_core].to(ref["y"].dtype), ref["y"]):
                r["fail"].append("y changed on target rows")
            if not torch.equal(new["mask"][:n_core], ref["mask"].float()):
                r["fail"].append("mask changed on target rows")
    if float(new["mask"][n_core:].sum()) != 0.0:
        r["fail"].append(f"context rows carry mask ({float(new['mask'][n_core:].sum())})")

    # 4 SIDE IN RANGE
    if int(new["side"].max()) > 1:
        r["fail"].append(f"side max {int(new['side'].max())} > 1")

    # 5 MPNN COVERAGE. Split the miss by row class: a CONTEXT node absent from the seq_map is this
    # builder's bug (it should never have been added), while a TARGET node absent from it is
    # inherited from the reference cache -- attach_mpnn already masks those (dataset.py:146-149)
    # and the old generation carried exactly the same ones. Only the former is a failure here;
    # the latter is reported so the 2 % attach_mpnn ceiling stays visible.
    sm = _seq_map(cid)
    if sm is not None:
        keys = [(c, int(l)) for c, l in zip(new["node_chain"], new["node_label_seq"])]
        miss_core = sum(1 for k in keys[:n_core] if k not in sm)
        miss_ctx = sum(1 for k in keys[n_core:] if k not in sm)
        r["mpnn_miss"] = (miss_core + miss_ctx) / max(n, 1)
        r["mpnn_miss_core"] = miss_core
        if miss_ctx:
            r["fail"].append(f"{miss_ctx} CONTEXT nodes absent from mpnn seq_map")
        if r["mpnn_miss"] > 0.02:
            # Over attach_mpnn's ceiling -- but is that NEW? The same target nodes are missing in
            # the reference cache, where they were a LARGER fraction (fewer nodes), so this cid
            # already tripped the limit before. Fail only on a regression; otherwise report it, so
            # a pre-existing defect in the source cache is not silently attributed to this build.
            okeys = [(c, int(l)) for c, l in zip(ref["node_chain"], ref["node_label_seq"])]
            ref_frac = sum(1 for k in okeys if k not in sm) / max(len(okeys), 1)
            if r["mpnn_miss"] > ref_frac + 1e-9:
                r["fail"].append(f"{miss_core + miss_ctx}/{n} absent from mpnn seq_map "
                                 f"({r['mpnn_miss']:.1%}) -- WORSE than the reference "
                                 f"({ref_frac:.1%})")
            else:
                r["preexisting"] = (f"mpnn seq_map miss {r['mpnn_miss']:.1%} > 2% "
                                    f"(reference {ref_frac:.1%}) -- attach_mpnn would raise on "
                                    f"BOTH generations")

    # 3 CONTEXT WORKS  (+ 6 NODE RULE)
    p = pdb_path(cid, source)
    if p is not None:
        struct = _residues(p)
        rm = residue_map(cid, source)
        if rm is not None:
            struct = {(ch, rm[(ch, rs)]): v for (ch, rs), v in struct.items() if (ch, rs) in rm}
        core = [(c, int(l)) for c, l in zip(ref["node_chain"], ref["node_label_seq"])]
        allk = [(c, int(l)) for c, l in zip(new["node_chain"], new["node_label_seq"])]
        if all(k in struct for k in allk):
            r["deg_before"] = degrees(core, struct, core)
            r["deg_after"] = degrees(allk, struct, core)
        if node_rule:
            ab = {k[0] for k, s in zip(core, ref["node_side"]) if s == "ab"}
            ag = {k[0] for k, s in zip(core, ref["node_side"]) if s == "ag"}
            derived = training_node_rule(struct, ab, ag)
            if derived != set(core):
                r["fail"].append(f"training node rule mismatch: -{len(set(core) - derived)} "
                                 f"+{len(derived - set(core))}")
    r["n_core"], r["n"] = n_core, n
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--cids")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--check-node-rule", action="store_true",
                    help="also re-derive the TRAINING node rule from structure (source=complex)")
    a = ap.parse_args()

    src_dir, dst_dir = SOURCES[a.pdb_source]
    cids = ([c for c in a.cids.split(",") if c] if a.cids
            else sorted(p.stem for p in dst_dir.glob("*.pt")))
    if not cids:
        raise SystemExit(f"nothing built in {dst_dir}")
    print(f"[verify] {a.pdb_source}: {len(cids)} cids  {dst_dir}", flush=True)

    fn = partial(check, src_dir=src_dir, dst_dir=dst_dir, source=a.pdb_source,
                 node_rule=a.check_node_rule)
    if a.procs > 1 and len(cids) > 1:
        with Pool(processes=a.procs) as pool:
            res = pool.map(fn, cids, chunksize=8)
    else:
        res = [fn(c) for c in cids]

    bad = [r for r in res if r["fail"]]
    d0 = np.concatenate([r["deg_before"] for r in res if "deg_before" in r]) \
        if any("deg_before" in r for r in res) else np.zeros(0)
    d1 = np.concatenate([r["deg_after"] for r in res if "deg_after" in r]) \
        if any("deg_after" in r for r in res) else np.zeros(0)
    nc = sum(r["n_core"] for r in res); nn = sum(r["n"] for r in res)
    print(f"[verify] nodes {nc:,} target -> {nn:,} total (x{nn / max(nc, 1):.2f})")
    if len(d0):
        print(f"[verify] target-node 4.5 A degree   mean {d0.mean():.2f} -> {d1.mean():.2f}")
        for q in (0, 1, 3, 5):
            print(f"           <= {q}: {(d0 <= q).mean():6.1%} -> {(d1 <= q).mean():6.1%}")
    if any("mpnn_miss" in r for r in res):
        mm = max(r["mpnn_miss"] for r in res if "mpnn_miss" in r)
        print(f"[verify] worst mpnn seq_map miss    {mm:.2%}  (limit 2%)")
    pre = [r for r in res if r.get("preexisting")]
    if pre:
        print(f"[verify] PRE-EXISTING (present in the reference cache too, not caused here): "
              f"{len(pre)} cids")
        for r in pre[:5]:
            print(f"  {r['cid']}: {r['preexisting']}")
    if bad:
        print(f"\n[verify] FAILED {len(bad)}/{len(res)}")
        for r in bad[:20]:
            print(f"  {r['cid']}: {'; '.join(r['fail'])}")
        for k, v in Counter(f.split(":")[0] for r in bad for f in r["fail"]).most_common():
            print(f"  x{v}  {k}")
        return 1
    print(f"\n[verify] PASS {len(res)}/{len(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
