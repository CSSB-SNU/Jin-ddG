#!/usr/bin/env python3
"""Build SKEMPI v2 training graphs for fine-tuning the v5+ESM2 residue ddG-class model.

Group skempi_v2.csv rows by the chain-resolved #Pdb (e.g. 1CSE_E_I). For each complex:
  - read PDBs/<pdbid>.pdb. These are RDE-CLEANED structures: their author numbering
    matches the `Mutation(s)_cleaned` column (verified: 1CSE chain I author 38 == LEU
    == `LI38G` WT), NOT `Mutation(s)_PDB`. So mutations are mapped via the cleaned token.
  - split chains into partner1 (side 0) / partner2 (side 1) from the #Pdb chain groups,
  - nodes = interface residues (cross-side CA<=10A OR non-H<=6A; same rule as
    build_complex/FoldX 12_cache_graphs) UNION every SKEMPI-mutated residue for this
    complex (single AND multi point), mapped (chain, cleaned pos[,icode]) -> residue with
    a WT-AA identity check (mismatches skipped + counted),
  - edges = non-H atom pair <=4.5A, edge_attr=[min_nonH_dist, is_inter],
  - LABELS: SINGLE-point mutations only (multi-point can't be one (node,AA) cell).
    ddG = RT*ln(Aff_mut/Aff_wt), RT = R*Temperature (R=1.987e-3; fallback 298 K).
    y[node, mut_aa] = ddg_to_class(ddG), mask=1. Duplicate (node,mut_aa) -> mean ddG.

Output (FoldX-graph schema, label_version=2):
  cache/skempi/graphs/<#Pdb>.pt   ready-to-train graph dict
  cache/skempi/extra/<#Pdb>.json  {residue_map: {chain: [[label_seq,auth_num,icode,resname]]}}
                                  (full partner chains -> feeds the ESM2 manifest)
  cache/skempi/manifest.txt       kept #Pdb cids, one per line

  srun ... pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m data_prep.build_skempi_graphs --procs 16
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import collect_chain

R_KCAL = 1.987204e-3                  # gas constant, kcal/(mol*K)
EMPTY = {"", "none", "na", "nan", "n/a"}
# cleaned mutation token: <wtAA><chain><resnum><icode?><mutAA>, e.g. LI38G, YH100AR
_MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Z])$")

# globals set by main() before Pool forks
_ROWS_BY_CID: dict = {}               # cid -> list[row dict]


def parse_temperature(s: str) -> float:
    """SKEMPI Temperature like '294', '298(assumed)', '' -> Kelvin (fallback 298)."""
    m = re.match(r"\s*(\d+(?:\.\d+)?)", s or "")
    return float(m.group(1)) if m else 298.0


def parse_float(s: str) -> float | None:
    s = (s or "").strip()
    if s.lower() in EMPTY:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if v > 0 else None


def parse_mut(tok: str):
    """'LI38G' -> (wt='L', chain='I', pos=38, icode='', mut='G') or None."""
    m = _MUT_RE.match(tok.strip())
    if not m:
        return None
    wt, chain, num, icode, mut = m.groups()
    return wt, chain, int(num), icode, mut


def split_partners(cid: str):
    """'1CSE_E_I' -> (pdbid='1CSE', side_of={'E':0,'I':1})."""
    parts = cid.split("_")
    pdbid, p1, p2 = parts[0], parts[1], parts[2]
    side = {ch: 0 for ch in p1}
    side.update({ch: 1 for ch in p2})
    return pdbid, side


def _build_edges(nodes: list[dict]):
    """nodes: list of dicts with 'atoms'[K,3] and 'side'(0/1). -> (edge_index, edge_attr)
    non-H atom pair <=4.5A; edge_attr=[min_nonH_dist, is_inter]; bidirectional."""
    atom_xyz, owner = [], []
    for ni, nd in enumerate(nodes):
        for xyz in nd["atoms"]:
            atom_xyz.append(xyz); owner.append(ni)
    atom_xyz = np.asarray(atom_xyz); owner = np.asarray(owner)
    best: dict = {}
    if len(atom_xyz):
        pairs = cKDTree(atom_xyz).query_pairs(r=4.5, output_type="ndarray")
        if pairs.size:
            oa, ob = owner[pairs[:, 0]], owner[pairs[:, 1]]
            m = oa != ob
            d = np.linalg.norm(atom_xyz[pairs[m, 0]] - atom_xyz[pairs[m, 1]], axis=1)
            for u, v, dist in zip(oa[m], ob[m], d):
                lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
                if (lo, hi) not in best or dist < best[(lo, hi)]:
                    best[(lo, hi)] = float(dist)
    e_idx, e_dist, e_inter = [], [], []
    for (lo, hi), dist in best.items():
        e_idx.append((lo, hi)); e_dist.append(dist)
        e_inter.append(1.0 if nodes[lo]["side"] != nodes[hi]["side"] else 0.0)
    if e_idx:
        ei = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
        ea = torch.tensor([[e_dist[k], e_inter[k]] for k in range(len(e_idx))],
                          dtype=torch.float32)
        return torch.cat([ei, ei.flip(0)], dim=1), torch.cat([ea, ea], dim=0)
    return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2), dtype=torch.float32)


def process_one(cid: str) -> dict:
    rows = _ROWS_BY_CID[cid]
    outp = C.skempi_graph_path(cid)
    pdbid, side_of = split_partners(cid)
    pdb_path = C.SKEMPI_PDB_DIR / f"{pdbid}.pdb"
    if not pdb_path.exists():
        return {"cid": cid, "status": "no_pdb"}

    try:
        model = gemmi.read_structure(str(pdb_path))[0]
    except Exception as e:  # noqa: BLE001
        return {"cid": cid, "status": "read_err", "err": str(e)}

    # --- collect full partner chains (keeps auth_num/icode/label_seq/aa/ca/atoms) ----
    res_by_chain: dict[str, list[dict]] = {}
    for ch in side_of:
        rl = collect_chain(model, ch)
        if rl:
            res_by_chain[ch] = rl
    p1 = [r for ch in side_of if side_of[ch] == 0 for r in res_by_chain.get(ch, [])]
    p2 = [r for ch in side_of if side_of[ch] == 1 for r in res_by_chain.get(ch, [])]
    if not p1 or not p2:
        return {"cid": cid, "status": "empty_partner"}

    # --- interface residues: cross-side CA<=10A OR non-H<=6A -------------------------
    sel: dict[tuple, dict] = {}     # (chain,label_seq) -> residue dict (+side)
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

    # --- auth (cleaned pos, icode) -> residue, per chain (for mutation mapping) -------
    auth_idx: dict[str, dict[tuple, dict]] = {}
    for ch, rl in res_by_chain.items():
        auth_idx[ch] = {(r["auth_num"], r["auth_icode"]): r for r in rl}

    # --- gather mutations: all probed residues (single+multi) + single-point labels ---
    # labels_acc: (chain,label_seq,mut_aa_idx) -> [ddG, ...]   (single-point only)
    labels_acc: dict[tuple, list[float]] = defaultdict(list)
    n_wt_mismatch = n_unmapped = n_bad_tok = n_no_aff = n_multi = 0
    for row in rows:
        cleaned = (row.get("Mutation(s)_cleaned") or "").strip()
        toks = [t for t in cleaned.split(",") if t]
        if not toks:
            continue
        parsed = [parse_mut(t) for t in toks]
        if any(p is None for p in parsed):
            n_bad_tok += 1
            continue
        # add every probed residue as a node (regardless of single/multi)
        mapped = []                       # (chain,label_seq,wt,mut) for residues that map
        ok = True
        for (wt, chain, pos, icode, mut) in parsed:
            r = auth_idx.get(chain, {}).get((pos, icode))
            if r is None:
                n_unmapped += 1; ok = False; continue
            if r["aa"] != wt:
                n_wt_mismatch += 1; ok = False; continue
            key = (chain, r["label_seq"])
            if key not in sel:
                sel[key] = {**r, "side": side_of[chain]}
            mapped.append((chain, r["label_seq"], wt, mut))
        # labels: single-point rows only, fully-mapped, with usable affinities
        if len(parsed) > 1:
            n_multi += 1
            continue
        if not ok or len(mapped) != 1:
            continue
        wt_kd = parse_float(row.get("Affinity_wt_parsed"))
        mut_kd = parse_float(row.get("Affinity_mut_parsed"))
        if wt_kd is None or mut_kd is None:
            n_no_aff += 1
            continue
        rt = R_KCAL * parse_temperature(row.get("Temperature"))
        ddg = rt * math.log(mut_kd / wt_kd)
        chain, ls, wt, mut = mapped[0]
        aa_i = C.aa_to_idx(mut)
        if aa_i >= C.N_TARGETS or mut == wt:        # X target / self-mutation
            continue
        labels_acc[(chain, ls, aa_i)].append(ddg)

    if not sel:
        return {"cid": cid, "status": "no_nodes"}

    # --- order nodes (side, chain, label_seq) and build tensors ----------------------
    keys = sorted(sel.keys(), key=lambda k: (sel[k]["side"], k[0], k[1]))
    key2node = {k: i for i, k in enumerate(keys)}
    nodes = [sel[k] for k in keys]
    n = len(nodes)
    edge_index, edge_attr = _build_edges(nodes)

    y = np.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=np.int8)
    mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
    n_lab = 0
    for (chain, ls, aa_i), ddgs in labels_acc.items():
        node = key2node.get((chain, ls))
        if node is None:                  # residue mapped but not selected (shouldn't happen)
            continue
        y[node, aa_i] = C.ddg_to_class(float(np.mean(ddgs)))
        mask[node, aa_i] = 1.0
        n_lab += 1
    if n_lab == 0:
        return {"cid": cid, "status": "no_labels", "n_nodes": n}

    data = {
        "cid": cid, "num_nodes": n, "label_version": 2,
        "aa_idx": torch.tensor([C.aa_to_idx(nd["aa"]) for nd in nodes], dtype=torch.long),
        "side": torch.tensor([nd["side"] for nd in nodes], dtype=torch.long),
        "pos": torch.tensor(np.array([nd["ca"] for nd in nodes]), dtype=torch.float32),
        "edge_index": edge_index, "edge_attr": edge_attr,
        "y": torch.from_numpy(y), "mask": torch.from_numpy(mask),
        "node_chain": [nd["chain"] for nd in nodes],
        "node_label_seq": [int(nd["label_seq"]) for nd in nodes],
        "node_side": ["ab" if nd["side"] == 0 else "ag" for nd in nodes],
        "node_aa": [nd["aa"] for nd in nodes],
    }
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".pt.tmp")
    torch.save(data, tmp); tmp.replace(outp)

    # residue_map JSON over FULL partner chains (for the ESM2 manifest)
    residue_map = {ch: [[r["label_seq"], r["auth_num"], r["auth_icode"], r["resname"]]
                       for r in rl] for ch, rl in res_by_chain.items()}
    C.SKEMPI_EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    (C.SKEMPI_EXTRA_DIR / f"{cid}.json").write_text(json.dumps(
        {"cid": cid, "status": "ok", "numbering": "label_seq", "residue_map": residue_map}))

    cnt = Counter(int(c) for c in y[mask.astype(bool)])
    return {"cid": cid, "status": "ok", "n_nodes": n, "n_labeled": n_lab,
            "n_wt_mismatch": n_wt_mismatch, "n_unmapped": n_unmapped,
            "n_bad_tok": n_bad_tok, "n_no_aff": n_no_aff, "n_multi": n_multi,
            "y0": cnt.get(0, 0), "y1": cnt.get(1, 0), "y2": cnt.get(2, 0)}


def load_rows() -> dict:
    by_cid: dict[str, list[dict]] = defaultdict(list)
    with open(C.SKEMPI_CSV, newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            cid = (row.get("#Pdb") or "").strip()
            if cid.count("_") == 2:
                by_cid[cid].append(row)
    return by_cid


def main() -> int:
    global _ROWS_BY_CID
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--cids", help="comma-separated #Pdb cids (debug subset)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    C.SKEMPI_GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    C.SKEMPI_EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    _ROWS_BY_CID = load_rows()
    cids = sorted(_ROWS_BY_CID)
    if a.cids:
        want = set(a.cids.split(","))
        cids = [c for c in cids if c in want]
    if not a.force:
        cids = [c for c in cids if not C.skempi_graph_path(c).exists()]
    print(f"[skempi] {len(_ROWS_BY_CID)} #Pdb complexes; {len(cids)} to build; "
          f"procs={a.procs}", flush=True)

    if a.procs > 1 and len(cids) > 1:
        with Pool(a.procs) as pool:
            results = list(pool.imap_unordered(process_one, cids, chunksize=4))
    else:
        results = [process_one(c) for c in cids]

    for k, v in Counter(r["status"] for r in results).most_common():
        print(f"  status {k}: {v}")
    ok = [r for r in results if r["status"] == "ok"]
    if ok:
        tot = Counter()
        for r in ok:
            for k in ("y0", "y1", "y2", "n_labeled", "n_wt_mismatch", "n_unmapped",
                      "n_bad_tok", "n_no_aff", "n_multi"):
                tot[k] += r[k]
        s = tot["y0"] + tot["y1"] + tot["y2"]
        print(f"[skempi] ok graphs: {len(ok)}  single-point labels (node x AA): {tot['n_labeled']}",
              flush=True)
        if s:
            print(f"[skempi] class dist  stab {tot['y0']} ({100*tot['y0']/s:.1f}%)  "
                  f"neutral {tot['y1']} ({100*tot['y1']/s:.1f}%)  "
                  f"destab {tot['y2']} ({100*tot['y2']/s:.1f}%)")
        print(f"[skempi] dropped rows: wt_mismatch={tot['n_wt_mismatch']} "
              f"unmapped={tot['n_unmapped']} bad_token={tot['n_bad_tok']} "
              f"no_affinity={tot['n_no_aff']} multi_point={tot['n_multi']}")

    # write manifest of kept cids (graphs that exist on disk)
    kept = sorted(p.stem for p in C.SKEMPI_GRAPH_CACHE.glob("*.pt"))
    C.SKEMPI_MANIFEST.write_text("\n".join(kept) + ("\n" if kept else ""))
    print(f"[skempi] manifest -> {C.SKEMPI_MANIFEST} ({len(kept)} cids)", flush=True)

    # end-to-end sanity: 1CSE_E_I LI38G should be destabilizing (class 2)
    sp = C.skempi_graph_path("1CSE_E_I")
    if sp.exists():
        g = torch.load(sp, map_location="cpu", weights_only=False)
        idx = [i for i, (c, l) in enumerate(zip(g["node_chain"], g["node_label_seq"]))
               if c == "I" and int(l) == 38]
        if idx:
            j = idx[0]; gly = C.AA_TO_IDX["G"]
            print(f"[skempi] CHECK 1CSE_E_I I38 (WT={g['node_aa'][j]}) ->G : "
                  f"y={int(g['y'][j, gly])} mask={float(g['mask'][j, gly])} "
                  f"(expect WT=L, class=2 destab)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
