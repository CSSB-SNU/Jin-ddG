#!/usr/bin/env python3
"""Build (and first ANALYZE) a SKEMPI-derived META-VALIDATION set for L2RW meta-learning.

New setup: pre-train on FoldX, but reweight FoldX train examples by the loss on a
SKEMPI meta-val set (instead of DMS). DMS stays the held-out test, so the SKEMPI
meta-val must NOT leak into DMS: drop every SKEMPI complex whose chain is >=40%
seq-id to a DMS antigen (the skempi_members in cache/skempi/dms_exclude.json).

`--analyze` : report the per-complex single-point label-count distribution + class
              balance over the DMS-leak-free pool (decide per-complex caps from this).
`--build`   : sample a diverse, class-balanced meta-val set and write
              cache/skempi/metaval_labels.json (same record shape as dms_labels.json:
              {cid, node_idx, aa_idx, dms_class, ...}) + manifest of used cids.

  srun ... pixi run python -m data_prep.build_skempi_metaval --analyze
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_skempi_graphs import (R_KCAL, parse_float, parse_mut,
                                           parse_temperature)

CLS = ["stab", "neutral", "destab"]


def auth_index(cid: str) -> dict:
    """{chain: {(auth_num, auth_icode): (label_seq, aa1)}} from the SKEMPI residue_map JSON."""
    j = json.loads((C.SKEMPI_EXTRA_DIR / f"{cid}.json").read_text())
    idx: dict = defaultdict(dict)
    for ch, rl in j["residue_map"].items():
        for label_seq, auth_num, icode, resname in rl:
            idx[ch][(int(auth_num), (icode or "").strip())] = (
                int(label_seq), C.THREE_TO_ONE.get(resname, "X"))
    return idx


def ddg_by_cell(cid: str, df_cid) -> dict:
    """{(chain, label_seq, aa_idx): mean continuous ΔΔG} for single-point mapped rows,
    recomputed exactly like data_prep.build_skempi_graphs (RT*ln(Kd_mut/Kd_wt))."""
    idx = auth_index(cid)
    acc: dict = defaultdict(list)
    for _, row in df_cid.iterrows():
        toks = [t for t in (row.get("Mutation(s)_cleaned") or "").strip().split(",") if t]
        if len(toks) != 1:                      # single-point only (matches the label grid)
            continue
        p = parse_mut(toks[0])
        if p is None:
            continue
        wt, chain, pos, icode, mut = p
        r = idx.get(chain, {}).get((pos, (icode or "").strip()))
        if r is None or r[1] != wt:
            continue
        wt_kd = parse_float(row.get("Affinity_wt_parsed"))
        mut_kd = parse_float(row.get("Affinity_mut_parsed"))
        if wt_kd is None or mut_kd is None:
            continue
        aa_i = C.aa_to_idx(mut)
        if aa_i >= C.N_TARGETS or mut == wt:
            continue
        rt = R_KCAL * parse_temperature(row.get("Temperature"))
        acc[(chain, r[0], aa_i)].append(rt * math.log(mut_kd / wt_kd))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def cid_hold_out_type() -> dict[str, str]:
    """Map chain-resolved #Pdb cid (e.g. 1CSE_E_I) -> SKEMPI Hold_out_type (first row's
    value for that cid; the categorisation is per-complex). AB/AG complexes have
    Hold_out_type 'AB/AG' (and a couple 'AB/AG,Pr/PI')."""
    hot: dict[str, str] = {}
    with open(C.SKEMPI_CSV, newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            cid = (row.get("#Pdb") or "").strip()
            if cid.count("_") == 2 and cid not in hot:
                hot[cid] = (row.get("Hold_out_type") or "").strip()
    return hot


def abag_cids() -> set[str]:
    """cids whose Hold_out_type contains 'AB/AG' (antibody-antigen, incl. AB/AG,Pr/PI)."""
    return {c for c, t in cid_hold_out_type().items() if "AB/AG" in t}


def leaky_pdbs() -> set[str]:
    """4-char PDB ids of SKEMPI complexes that leak into DMS (antigen >=40% to a DMS
    antigen) -- from the skempi_members recorded in dms_exclude.json."""
    if not C.SKEMPI_DMS_EXCLUDE_JSON.exists():
        raise FileNotFoundError(f"{C.SKEMPI_DMS_EXCLUDE_JSON} missing; run "
                                "data_prep/build_skempi_dms_exclude.py first")
    detail = json.loads(C.SKEMPI_DMS_EXCLUDE_JSON.read_text())["detail"]
    pdbs = set()
    for d in detail:
        for m in d["skempi_members"]:           # e.g. "3MZW|A"
            pdbs.add(m.split("|")[0].upper())
    return pdbs


def per_complex_stats(abag_only: bool = False) -> list[dict]:
    """For each cached SKEMPI graph: cid, pdb, n single-point labels, per-class counts,
    leak flag. Class read off y[mask] (already the consumed single-point grid).
    abag_only -> keep only antibody-antigen (Hold_out_type contains 'AB/AG')."""
    bad = leaky_pdbs()
    keep = abag_cids() if abag_only else None
    out = []
    for p in sorted(C.SKEMPI_GRAPH_CACHE.glob("*.pt")):
        g = torch.load(p, map_location="cpu", weights_only=False)
        if keep is not None and g["cid"] not in keep:
            continue
        m = g["mask"].bool()
        ys = g["y"][m].tolist()
        cnt = Counter(int(c) for c in ys)
        pdb = g["cid"].split("_")[0].upper()
        out.append({"cid": g["cid"], "pdb": pdb, "n": len(ys),
                    "c0": cnt.get(0, 0), "c1": cnt.get(1, 0), "c2": cnt.get(2, 0),
                    "leak": pdb in bad})
    return out


def analyze(abag_only: bool = False) -> None:
    tag = "AB/AG-only" if abag_only else "all-types"
    print(f"[metaval] === analyze ({tag}) ===", flush=True)
    stats = per_complex_stats(abag_only)
    pool = [s for s in stats if not s["leak"]]
    leaked = [s for s in stats if s["leak"]]
    print(f"[metaval] SKEMPI graphs: {len(stats)}  | DMS-leak-free: {len(pool)}  "
          f"| dropped (DMS leak): {len(leaked)} "
          f"{sorted({s['pdb'] for s in leaked})}", flush=True)

    ns = sorted(s["n"] for s in pool)
    arr = np.array(ns)
    tot = int(arr.sum())
    print(f"\n[metaval] leak-free per-complex single-point label counts (n={len(ns)} complexes,"
          f" total labels={tot}):")
    print(f"  min={arr.min()}  p25={int(np.percentile(arr,25))}  median={int(np.median(arr))}"
          f"  mean={arr.mean():.1f}  p75={int(np.percentile(arr,75))}  "
          f"p90={int(np.percentile(arr,90))}  max={arr.max()}")
    bins = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 50), (51, 100), (101, 10**9)]
    print("  histogram (labels-per-complex bucket -> #complexes, sum labels):")
    for lo, hi in bins:
        sel = [s for s in pool if lo <= s["n"] <= hi]
        if sel:
            lbl = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
            print(f"    {lbl:>8s}: {len(sel):3d} complexes, {sum(s['n'] for s in sel):5d} labels")

    c = Counter()
    for s in pool:
        c["c0"] += s["c0"]; c["c1"] += s["c1"]; c["c2"] += s["c2"]
    t = c["c0"] + c["c1"] + c["c2"]
    print(f"\n[metaval] leak-free class balance: stab {c['c0']} ({100*c['c0']/t:.1f}%)  "
          f"neutral {c['c1']} ({100*c['c1']/t:.1f}%)  destab {c['c2']} ({100*c['c2']/t:.1f}%)")
    # how many complexes actually contain a stabilizing label (rarest class)?
    n_with_stab = sum(1 for s in pool if s["c0"] > 0)
    print(f"[metaval] complexes with >=1 stabilizing label: {n_with_stab}/{len(pool)}")
    print(f"[metaval] complexes with >=4 labels: "
          f"{sum(1 for s in pool if s['n']>=4)} ; >=8: {sum(1 for s in pool if s['n']>=8)}")
    # per-complex per-class max (does any complex hold a big block of one class?)
    for ci, name in enumerate(CLS):
        ck = f"c{ci}"
        vals = sorted((s[ck] for s in pool if s[ck] > 0), reverse=True)
        nge = lambda k: sum(1 for s in pool if s[ck] >= k)  # noqa: E731
        print(f"[metaval] per-complex {name:6s}: max={vals[0] if vals else 0}  "
              f"complexes>=4:{nge(4)}  >=8:{nge(8)}  >=10:{nge(10)}  top5={vals[:5]}")


def build(abag_only: bool = False) -> None:
    """Write the DMS-leak-free SKEMPI label pool as a meta-val source:
    dms_labels-shaped records over the leak-free single-point labels + a manifest of cids.

    abag_only=False -> FULL leak-free pool (all PPI types) -> metaval_labels.json /
                       metaval_manifest.txt (the EXP2 / metalearn_skempi source).
    abag_only=True  -> antibody-antigen subset only (Hold_out_type contains 'AB/AG') ->
                       metaval_abag_labels.json / metaval_abag_manifest.txt (the
                       dms+skempi union source). Separate files so neither clobbers the other.

    The per-complex round-robin BALANCING + cap (K) is NOT applied here -- under
    meta_val_source=skempi it is done fresh EVERY TRAIN STEP by the sampler in train.py;
    under dms+skempi the AB/AG pool is used with a full mask (minority augmentation)."""
    bad = leaky_pdbs()
    keep = abag_cids() if abag_only else None
    labels_name = "metaval_abag_labels.json" if abag_only else "metaval_labels.json"
    manifest_name = "metaval_abag_manifest.txt" if abag_only else "metaval_manifest.txt"
    df = pd.read_csv(C.SKEMPI_CSV, sep=";", dtype=str).fillna("")
    df["pdbid"] = df["#Pdb"].astype(str)
    labels = []
    used_cids = []
    cls_tot = Counter()
    n_ddg = n_no_ddg = 0
    for p in sorted(C.SKEMPI_GRAPH_CACHE.glob("*.pt")):
        g = torch.load(p, map_location="cpu", weights_only=False)
        cid = g["cid"]
        if cid.split("_")[0].upper() in bad:
            continue
        if keep is not None and cid not in keep:
            continue
        m = g["mask"].bool()
        nz = m.nonzero(as_tuple=False).tolist()             # [[node, aa], ...]
        if not nz:
            continue
        nchain = list(g["node_chain"]); nls = [int(x) for x in g["node_label_seq"]]
        cell_ddg = ddg_by_cell(cid, df[df["pdbid"] == cid])  # continuous ΔΔG per (chain,ls,aa)
        used_cids.append(cid)
        for node, aa in nz:
            c = int(g["y"][node, aa]); cls_tot[c] += 1
            ddg = cell_ddg.get((nchain[node], nls[node], aa))
            n_ddg += ddg is not None; n_no_ddg += ddg is None
            labels.append({"cid": cid, "antibody": cid, "node_idx": int(node),
                           "aa_idx": int(aa), "mt_aa": C.AA_ORDER[int(aa)],
                           "dms_class": int(c),
                           "ddg": (float(ddg) if ddg is not None else None)})
    C.SKEMPI_DIR.mkdir(parents=True, exist_ok=True)
    (C.SKEMPI_DIR / labels_name).write_text(
        json.dumps({"summary": {"n_complexes": len(used_cids), "n_labels": len(labels),
                                "abag_only": abag_only,
                                "class": {CLS[i]: cls_tot[i] for i in range(3)}},
                    "labels": labels}))
    (C.SKEMPI_DIR / manifest_name).write_text("\n".join(used_cids) + "\n")
    t = sum(cls_tot.values())
    tag = "AB/AG-only" if abag_only else "full"
    print(f"[metaval] BUILD ({tag} leak-free pool): {len(used_cids)} complexes, "
          f"{len(labels)} labels  (continuous ΔΔG: {n_ddg} cells; {n_no_ddg} unmapped -> ddg=null)",
          flush=True)
    if t:
        print(f"[metaval] class balance: stab {cls_tot[0]} ({100*cls_tot[0]/t:.1f}%)  "
              f"neutral {cls_tot[1]} ({100*cls_tot[1]/t:.1f}%)  "
              f"destab {cls_tot[2]} ({100*cls_tot[2]/t:.1f}%)")
    print(f"[metaval] -> {C.SKEMPI_DIR / labels_name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--ab-ag-only", action="store_true",
                    help="keep only antibody-antigen complexes (Hold_out_type contains "
                         "'AB/AG'); writes metaval_abag_{labels.json,manifest.txt}")
    a = ap.parse_args()
    if a.analyze:
        analyze(abag_only=a.ab_ag_only)
    if a.build:
        build(abag_only=a.ab_ag_only)
    if not (a.analyze or a.build):
        ap.error("use --analyze and/or --build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
