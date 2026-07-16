#!/usr/bin/env python3
"""Build EGNN EVAL graphs for the FULL BA-DDG SKEMPI v2 benchmark (all 343 complexes).

Ground truth = BA-DDG's own preprocessed entry list
(bench/repos/BA-DDG/data/SKEMPI_v2_cache/entries.pkl), so we evaluate on EXACTLY the set
BA-DDG reports (single + multi mutations; pdbcode!=1KBH, PDB exists, finite ddG). Unlike
data_prep/build_skempi_graphs.py this keeps EVERY complex (incl. multi-mutation-only ones,
which that builder drops because they carry no single-point label cell) and stores per-node
AUTHOR numbering so a BA-DDG mutation (chain, resseq=author) maps straight to a graph node.

Nodes = interface residues (cross-side CA<=10A OR non-H<=6A; same rule as build_skempi_graphs)
UNION every residue mutated by any entry of the complex (single AND multi), mapped by
(chain, author_resseq) with a WT-AA identity check. node_label_seq uses collect_chain's EXACT
label_seq so cache/if_logits (built via build_mpnn_struct_skempi, same collect_chain iteration)
aligns at attach_if time. No labels needed (eval-only): y/mask are zero placeholders.

Output: cache/skempi/eval_graphs/<#Pdb>.pt   (build_skempi_graphs schema + node_auth_num)
        cache/skempi/eval_graphs_manifest.json  {n_complexes, n_entries, per-complex mapping stats}

  srun -p cpu -c 16 --mem=32G -t 40 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m data_prep.build_skempi_eval_graphs --procs 16
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import collect_chain
from data_prep.build_skempi_graphs import split_partners, _build_edges

BA_DDG_ENTRIES = C.HERE / "bench" / "repos" / "BA-DDG" / "data" / "SKEMPI_v2_cache" / "entries.pkl"
EVAL_GRAPH_DIR = C.SKEMPI_DIR / "eval_graphs"
MANIFEST = C.SKEMPI_DIR / "eval_graphs_manifest.json"

# globals set by main() before Pool forks
_MUTS_BY_CID: dict = {}          # cid -> set[(chain, resseq, wt)] every probed residue (single+multi)


def load_entries() -> list[dict]:
    with open(BA_DDG_ENTRIES, "rb") as f:
        return pickle.load(f)


def process_one(cid: str) -> dict:
    """Build one complex's eval graph. Mirrors build_skempi_graphs.process_one node/edge
    construction but keeps the complex regardless of labels and records node_auth_num."""
    probed = _MUTS_BY_CID[cid]                          # set[(chain, resseq, wt)]
    outp = EVAL_GRAPH_DIR / f"{cid}.pt"
    pdbid, side_of = split_partners(cid)
    pdb_path = C.SKEMPI_PDB_DIR / f"{pdbid}.pdb"
    if not pdb_path.exists():
        return {"cid": cid, "status": "no_pdb"}
    try:
        model = gemmi.read_structure(str(pdb_path))[0]
    except Exception as e:  # noqa: BLE001
        return {"cid": cid, "status": "read_err", "err": str(e)}

    # full partner chains (label_seq/auth_num/aa/ca/atoms per residue)
    res_by_chain: dict[str, list[dict]] = {}
    for ch in side_of:
        rl = collect_chain(model, ch)
        if rl:
            res_by_chain[ch] = rl
    p1 = [r for ch in side_of if side_of[ch] == 0 for r in res_by_chain.get(ch, [])]
    p2 = [r for ch in side_of if side_of[ch] == 1 for r in res_by_chain.get(ch, [])]
    if not p1 or not p2:
        return {"cid": cid, "status": "empty_partner"}

    # interface residues: cross-side CA<=10A OR non-H<=6A
    from scipy.spatial import cKDTree
    sel: dict[tuple, dict] = {}
    ca1 = np.array([r["ca"] for r in p1]); ca2 = np.array([r["ca"] for r in p2])
    hit1, hit2 = set(), set()
    for i, nbrs in enumerate(cKDTree(ca2).query_ball_point(ca1, r=10.0)):
        if nbrs:
            hit1.add(i); hit2.update(nbrs)
    at1 = np.vstack([r["atoms"] for r in p1]); at2 = np.vstack([r["atoms"] for r in p2])
    own1 = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(p1)])
    own2 = np.concatenate([[i] * len(r["atoms"]) for i, r in enumerate(p2)])
    for k, nbrs in enumerate(cKDTree(at2).query_ball_point(at1, r=6.0)):
        if nbrs:
            hit1.add(int(own1[k])); hit2.update(int(own2[j]) for j in nbrs)
    for i in hit1:
        r = p1[i]; sel[(r["chain"], r["label_seq"])] = {**r, "side": 0}
    for i in hit2:
        r = p2[i]; sel[(r["chain"], r["label_seq"])] = {**r, "side": 1}

    # author-num index per chain: (chain, auth_num) -> residue (prefer empty icode; BA-DDG maps
    # by (chain, int(resseq)) and ignores insertion codes).
    auth_idx: dict[str, dict[int, dict]] = defaultdict(dict)
    for ch, rl in res_by_chain.items():
        for r in rl:
            an = int(r["auth_num"]); ic = (r["auth_icode"] or "").strip()
            if an not in auth_idx[ch] or ic == "":
                auth_idx[ch][an] = r

    # union every probed (mutated) residue as a node, WT-identity checked
    n_probe_unmapped = n_probe_wtmis = n_probe_ok = 0
    for (chain, resseq, wt) in probed:
        r = auth_idx.get(chain, {}).get(int(resseq))
        if r is None:
            n_probe_unmapped += 1; continue
        if r["aa"] != wt:
            n_probe_wtmis += 1; continue
        key = (chain, r["label_seq"])
        if key not in sel:
            sel[key] = {**r, "side": side_of[chain]}
        n_probe_ok += 1

    if not sel:
        return {"cid": cid, "status": "no_nodes"}

    keys = sorted(sel.keys(), key=lambda k: (sel[k]["side"], k[0], k[1]))
    nodes = [sel[k] for k in keys]
    n = len(nodes)
    edge_index, edge_attr = _build_edges(nodes)

    data = {
        "cid": cid, "num_nodes": n, "label_version": 2,
        "aa_idx": torch.tensor([C.aa_to_idx(nd["aa"]) for nd in nodes], dtype=torch.long),
        "side": torch.tensor([nd["side"] for nd in nodes], dtype=torch.long),
        "pos": torch.tensor(np.array([nd["ca"] for nd in nodes]), dtype=torch.float32),
        "edge_index": edge_index, "edge_attr": edge_attr,
        "y": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),      # eval-only placeholder
        "mask": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),
        "node_chain": [nd["chain"] for nd in nodes],
        "node_label_seq": [int(nd["label_seq"]) for nd in nodes],
        "node_auth_num": [int(nd["auth_num"]) for nd in nodes],
        "node_side": ["ab" if nd["side"] == 0 else "ag" for nd in nodes],
        "node_aa": [nd["aa"] for nd in nodes],
    }
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".pt.tmp")
    torch.save(data, tmp); tmp.replace(outp)
    return {"cid": cid, "status": "ok", "n_nodes": n, "n_probe_ok": n_probe_ok,
            "n_probe_unmapped": n_probe_unmapped, "n_probe_wtmis": n_probe_wtmis}


def main() -> int:
    global _MUTS_BY_CID
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    entries = load_entries()
    muts_by_cid: dict[str, set] = defaultdict(set)
    n_entries_by_cid: Counter = Counter()
    for e in entries:
        cid = e["complex"]
        n_entries_by_cid[cid] += 1
        for m in e["mutations"]:
            muts_by_cid[cid].add((m["chain"], int(m["resseq"]), m["wt"]))
    _MUTS_BY_CID = {k: v for k, v in muts_by_cid.items()}
    cids = sorted(_MUTS_BY_CID)
    print(f"[eval-graphs] BA-DDG entries: {len(entries)}  complexes: {len(cids)}  "
          f"(single {sum(1 for e in entries if e['num_muts']==1)} / "
          f"multi {sum(1 for e in entries if e['num_muts']>1)})", flush=True)

    EVAL_GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    todo = cids if a.force else [c for c in cids if not (EVAL_GRAPH_DIR / f"{c}.pt").exists()]
    print(f"[eval-graphs] {len(todo)} to build (procs={a.procs})", flush=True)

    if a.procs > 1 and len(todo) > 1:
        with Pool(a.procs) as pool:
            results = list(pool.imap_unordered(process_one, todo, chunksize=2))
    else:
        results = [process_one(c) for c in todo]

    for k, v in Counter(r["status"] for r in results).most_common():
        print(f"  status {k}: {v}")
    ok = [r for r in results if r["status"] == "ok"]
    tot = Counter()
    for r in ok:
        for k in ("n_probe_ok", "n_probe_unmapped", "n_probe_wtmis"):
            tot[k] += r[k]
    print(f"[eval-graphs] built {len(ok)} graphs | probed-residue mapping: ok={tot['n_probe_ok']} "
          f"unmapped={tot['n_probe_unmapped']} wt_mismatch={tot['n_probe_wtmis']}", flush=True)

    built = sorted(p.stem for p in EVAL_GRAPH_DIR.glob("*.pt"))
    MANIFEST.write_text(json.dumps({
        "n_complexes_expected": len(cids), "n_complexes_built": len(built),
        "n_entries": len(entries), "cids": built,
        "missing": sorted(set(cids) - set(built))}, indent=1))
    print(f"[eval-graphs] manifest -> {MANIFEST} ({len(built)}/{len(cids)} complexes)", flush=True)
    if set(cids) - set(built):
        print(f"[eval-graphs] MISSING: {sorted(set(cids) - set(built))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
