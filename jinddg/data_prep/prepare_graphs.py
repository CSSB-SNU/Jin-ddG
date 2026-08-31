#!/usr/bin/env python3
"""Augment each cached interface graph with the inputs the EGNN needs:
CA coordinates, node features (aa_idx + side), bidirectional edges, and the
per-node x 20-target-AA 3-class ddG label grid + loss mask.

Input  : config.GRAPH_DIR/<cid>.pt           (identity + edges, no coords/labels)
         config.COMPLEX_DIR/<cid>.pdb         (label_seq-numbered -> CA coords)
         config.DDG_SAT_TSV                    (FoldX full-saturation ddG -> labels,
                                                default when present)
         config.DDG_TSV                        (FoldX alanine-only ddG, --no-sat fallback)
Output : config.GRAPH_CACHE/<cid>.pt          (ready-to-train graph dict)

The label join key is (complex_id, chain, label_seq, target_aa_idx); a node/AA
cell with no FoldX ddG gets mask=0 and y=IGNORE_INDEX (excluded from the loss).
Graphs that are empty / have zero labeled cells are skipped.

CLI mirrors FoldX scripts/12_cache_graphs.py so the same SLURM array harness drives it:
  pixi run python -m jinddg.data_prep.prepare_graphs --procs 8
  pixi run python -m jinddg.data_prep.prepare_graphs --cids 1bj1_HL_W,1a14_HL_N --procs 1
  pixi run python -m jinddg.data_prep.prepare_graphs --manifest todo.txt --shard 0 --nshards 36 --procs 8
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C

# globals set by main() before the Pool forks (inherited by workers)
_FORCE = False
# {complex_id: {(chain, label_seq): {aa_idx: ddG}}}  aa_idx over AA_ORDER (0='A')
_SAT: dict = {}


def load_alanine() -> dict:
    """alanine-only ddG -> {cid: {(chain,ls): {0: ddG}}} (aa_idx 0 == 'A')."""
    import pandas as pd
    df = pd.read_csv(C.DDG_TSV, sep="\t",
                     usecols=["complex_id", "chain", "label_seq", "ddG"])
    df["ddG"] = pd.to_numeric(df["ddG"], errors="coerce")
    df = df.dropna(subset=["ddG"])
    out: dict = {}
    for cid, chain, ls, ddg in zip(df["complex_id"], df["chain"],
                                   df["label_seq"], df["ddG"]):
        out.setdefault(str(cid), {}).setdefault((str(chain), int(ls)), {})[0] = float(ddg)
    return out


def load_saturation() -> dict:
    """full saturation ddG -> {cid: {(chain,ls): {aa_idx: ddG}}} over all 20 AAs."""
    import pandas as pd
    df = pd.read_csv(C.DDG_SAT_TSV, sep="\t",
                     usecols=["complex_id", "chain", "label_seq", "mut_aa", "ddG"])
    df["ddG"] = pd.to_numeric(df["ddG"], errors="coerce")
    df = df.dropna(subset=["ddG"])
    out: dict = {}
    for cid, chain, ls, mt, ddg in zip(df["complex_id"], df["chain"],
                                       df["label_seq"], df["mut_aa"], df["ddG"]):
        aa_i = C.aa_to_idx(str(mt))
        if aa_i >= C.N_TARGETS:          # X / non-standard target -> skip
            continue
        out.setdefault(str(cid), {}).setdefault(
            (str(chain), int(ls)), {})[aa_i] = float(ddg)
    return out


def ca_coords_from_pdb(pdb_path: Path) -> dict[tuple[str, int], np.ndarray]:
    """{(chain, seqid.num): CA xyz}; falls back to non-H centroid if no CA.
    The complex PDB is renumbered to label_seq, so seqid.num == node_label_seq."""
    st = gemmi.read_structure(str(pdb_path))
    model = st[0]
    coords: dict[tuple[str, int], np.ndarray] = {}
    for ch in model:
        for res in ch:
            ca = next((a for a in res if a.name == "CA"), None)
            if ca is not None:
                xyz = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float32)
            else:
                pts = [[a.pos.x, a.pos.y, a.pos.z] for a in res
                       if not a.is_hydrogen()]
                if not pts:
                    continue
                xyz = np.asarray(pts, dtype=np.float32).mean(0)
            coords[(ch.name, res.seqid.num)] = xyz
    return coords


def process_one(cid: str) -> dict:
    outp = C.GRAPH_CACHE / f"{cid}.pt"
    if outp.exists() and not _FORCE:
        return {"cid": cid, "status": "cached"}

    gpath = C.GRAPH_DIR / f"{cid}.pt"
    ppath = C.COMPLEX_DIR / f"{cid}.pdb"
    if not (gpath.exists() and ppath.exists()):
        return {"cid": cid, "status": "missing_input"}

    g = torch.load(gpath, map_location="cpu", weights_only=False)
    if g.get("status") != "ok" or int(g.get("num_nodes", 0)) == 0:
        return {"cid": cid, "status": "empty_or_bad"}

    n = int(g["num_nodes"])
    chains = g["node_chain"]
    label_seqs = [int(x) for x in g["node_label_seq"]]
    aas = g["node_aa"]
    sides = g["node_side"]

    # --- coordinates ---------------------------------------------------------
    coords = ca_coords_from_pdb(ppath)
    pos = np.zeros((n, 3), dtype=np.float32)
    missing = 0
    for i in range(n):
        xyz = coords.get((chains[i], label_seqs[i]))
        if xyz is None:
            missing += 1
        else:
            pos[i] = xyz
    if missing == n:
        return {"cid": cid, "status": "no_coords"}

    # --- node features -------------------------------------------------------
    aa_idx = np.array([C.aa_to_idx(a) for a in aas], dtype=np.int64)
    side = np.array([0 if s == "ab" else 1 for s in sides], dtype=np.int64)

    # --- bidirectional edges -------------------------------------------------
    ei = g["edge_index"]
    ea = g["edge_attr"]
    if ei.numel() == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, ea.shape[1] if ea.ndim == 2 else 2),
                                dtype=torch.float32)
    else:
        edge_index = torch.cat([ei, ei.flip(0)], dim=1).long()
        edge_attr = torch.cat([ea, ea], dim=0).float()

    # --- labels + mask : per node x 20 target amino acids --------------------
    # y[i, aa] = ddG class of mutating residue i -> AA_ORDER[aa]; mask=1 if measured.
    # The WT self-mutation column (aa == wt_idx) is always masked (no such mutation).
    T = C.N_TARGETS
    sat_map = _SAT.get(cid, {})
    y = np.full((n, T), C.IGNORE_INDEX, dtype=np.int8)
    mask = np.zeros((n, T), dtype=np.float32)
    for i in range(n):
        wt_i = C.aa_to_idx(aas[i])
        per = sat_map.get((chains[i], label_seqs[i]), {})
        for aa_i, ddg in per.items():
            if aa_i == wt_i:                 # WT self-mutation -> masked
                continue
            y[i, aa_i] = C.ddg_to_class(ddg)
            mask[i, aa_i] = 1.0
    n_lab = int(mask.sum())
    if n_lab == 0:
        return {"cid": cid, "status": "no_labels"}

    data = {
        "cid": cid,
        "num_nodes": n,
        "label_version": 2,                  # [N,20] labels (fail loud on stale cache)
        "aa_idx": torch.from_numpy(aa_idx),
        "side": torch.from_numpy(side),
        "pos": torch.from_numpy(pos),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "y": torch.from_numpy(y),            # int8 [N,20]
        "mask": torch.from_numpy(mask),      # float32 [N,20]
        # kept for DMS position->node mapping / auditing
        "node_chain": list(chains),
        "node_label_seq": label_seqs,
        "node_side": list(sides),
        "node_aa": list(aas),
    }
    tmp = outp.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(outp)
    cnt = Counter(int(c) for c in y[mask.astype(bool)])     # over all 20-AA grid
    ala = C.AA_TO_IDX["A"]
    n_ala = int(mask[:, ala].sum())
    return {"cid": cid, "status": "ok", "n_nodes": n, "n_labeled": n_lab,
            "n_ala": n_ala, "missing_coords": missing, "y0": cnt.get(0, 0),
            "y1": cnt.get(1, 0), "y2": cnt.get(2, 0)}


def discover_cids() -> list[str]:
    return sorted(p.stem for p in C.GRAPH_DIR.glob("*.pt"))


def main() -> int:
    global _FORCE, _SAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cids", help="comma-separated complex ids")
    ap.add_argument("--manifest", help="file with one complex_id per line")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sat", dest="sat", action="store_true", default=None,
                    help="force using ddg_saturation.tsv (all 20 AA)")
    ap.add_argument("--no-sat", dest="sat", action="store_false",
                    help="force alanine-only (ddg_results.tsv); fills column 0")
    ap.add_argument("--write-manifest", metavar="PATH",
                    help="write not-yet-prepared cids to PATH and exit")
    ap.add_argument("--source", choices=["sabdab", "general_protein"], default="sabdab",
                    help="general_protein: read/write the dedicated cache/general_protein dirs")
    a = ap.parse_args()
    C.ensure_dirs()
    if a.source == "general_protein":   # redirect every C.X consumer (read at call time) to gp dirs
        C.GRAPH_DIR, C.COMPLEX_DIR = C.GP_GRAPH_DIR, C.GP_COMPLEX_DIR
        C.DDG_SAT_TSV, C.GRAPH_CACHE = C.GP_DDG_SAT_TSV, C.GP_GRAPH_CACHE
        C.GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
        print(f"[prep] source=general_protein -> graphs {C.GP_GRAPH_DIR} / out {C.GP_GRAPH_CACHE}", flush=True)
    _FORCE = a.force

    if a.write_manifest:
        todo = [c for c in discover_cids()
                if not (C.GRAPH_CACHE / f"{c}.pt").exists()]
        Path(a.write_manifest).write_text("\n".join(todo) + ("\n" if todo else ""))
        print(f"[prep] wrote {len(todo):,} cids -> {a.write_manifest}")
        return 0

    if a.cids:
        units = [u for u in a.cids.split(",") if u]
    elif a.manifest:
        allu = [ln.split("\t")[0].strip() for ln in open(a.manifest) if ln.strip()]
        units = allu[a.shard::a.nshards]
    else:
        units = discover_cids()[a.shard::a.nshards]

    todo = units if a.force else [c for c in units
                                  if not (C.GRAPH_CACHE / f"{c}.pt").exists()]
    print(f"[prep] shard {a.shard}/{a.nshards}: {len(units)} assigned, "
          f"{len(todo)} to build, procs={a.procs}", flush=True)

    # choose label source: saturation (all 20 AA) if available/requested, else alanine
    use_sat = a.sat if a.sat is not None else C.DDG_SAT_TSV.exists()
    if use_sat and not C.DDG_SAT_TSV.exists():
        raise FileNotFoundError(f"--sat requested but {C.DDG_SAT_TSV} missing "
                                "(run FoldX scripts/11_aggregate_sat.py first)")
    print(f"[prep] loading FoldX {'saturation (all 20 AA)' if use_sat else 'alanine-only'} "
          f"labels ...", flush=True)
    _SAT = load_saturation() if use_sat else load_alanine()
    print(f"[prep] ddG complexes: {len(_SAT):,}", flush=True)

    if a.procs > 1 and len(todo) > 1:
        with Pool(processes=a.procs) as pool:
            results = pool.map(process_one, todo, chunksize=8)
    else:
        results = [process_one(c) for c in todo]

    for k, v in Counter(r["status"] for r in results).most_common():
        print(f"  status {k}: {v}")
    ok = [r for r in results if r["status"] == "ok"]
    if ok:
        tot = Counter()
        n_ala = 0
        for r in ok:
            tot["y0"] += r["y0"]; tot["y1"] += r["y1"]; tot["y2"] += r["y2"]
            n_ala += r.get("n_ala", 0)
        s = tot["y0"] + tot["y1"] + tot["y2"]
        print(f"[prep] ok graphs: {len(ok):,}  labeled (node x AA): {s:,}  "
              f"(alanine column: {n_ala:,})")
        if s:
            print(f"[prep] class dist  stab {tot['y0']} ({100*tot['y0']/s:.1f}%)  "
                  f"neutral {tot['y1']} ({100*tot['y1']/s:.1f}%)  "
                  f"destab {tot['y2']} ({100*tot['y2']/s:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
