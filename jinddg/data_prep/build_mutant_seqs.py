#!/usr/bin/env python3
"""Turn DMS variants into ESMFold2 folding jobs, and fix the mutation coordinate system.

Node indices are NOT a usable identity across structures: a crystal graph skips unresolved
residues, a predicted structure has all of them, and the interface node set is recomputed per
structure.  So every mutation is carried as

    (folding chain in {H, L},  0-based index into that chain's WT sequence,  mt_aa)

which is invariant across stages because the protocol only ever substitutes (no indels), and
which maps onto a predicted structure trivially: ESMFold2 folds exactly the sequence given, so
index i in the VH string is residue label_seq i+1 of chain H.

The WT VH/VL and the antigen sequences are read from the ESMFold2 WT complexes that the DockQ
gate table was measured on (`iu/.../structures/scale20_wt/<T>/<T>__WT.cif`), NOT rebuilt from
the info CSVs -- that guarantees the mutant folds differ from the gated WT folds in exactly the
substituted residues and nothing else (antigen crops and the ABC108 TNF trimer included).

    srun -p cpu -c 8 --mem=32G -t 30 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u -m jinddg.data_prep.build_mutant_seqs --mode wt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.dms_mapping import _aligner, best_chain_map, chain_seqs_from_json
from jinddg.evaluation.eval_double_mut import load_dms_multi

IU_WT = (C.HERE / "iu" / "esmfold2_antibody_export_2026-07-30"
         / "structures" / "scale20_wt")
OUT = C.CACHE_DIR / "stage_worklists"

# cid -> (iu target id, antibody label, ESMFold2 WT DockQ vs crystal)
TARGET_OF_CID = {
    "3wd5_HL_A": ("ABC108", "ABC108_Adalimumab", 0.8083),
    "5tru_HL_C": ("ABC111", "ABC111_Ipilimumab", 0.8418),
    "5ggs_CD_Y": ("ABC117", "ABC117_Pembrolizumab", 0.7204),
    "7kmg_AB_C": ("ABC130", "ABC130_Bamlanivimab", 0.6283),
    "5grj_HL_A": ("ABC110", "ABC110_Avelumab", 0.5899),
}
MSE_FIX = {"MSE": "MET"}


# --------------------------------------------------------------------------- #
def iu_wt_seqs(target: str) -> dict:
    """{'H': vh, 'L': vl, 'A': [antigen copies]} exactly as ESMFold2 folded the gated WT."""
    path = IU_WT / target / f"{target}__WT.cif"
    if not path.exists():
        raise FileNotFoundError(path)
    model = gemmi.read_structure(str(path))[0]
    seqs = {}
    for ch in model:
        s = "".join(C.THREE_TO_ONE[MSE_FIX.get(r.name, r.name)] for r in ch
                    if MSE_FIX.get(r.name, r.name) in C.THREE_TO_ONE)
        seqs[ch.name] = s
    ag = [seqs[k] for k in sorted(k for k in seqs if k.startswith("A"))]
    return {"H": seqs["H"], "L": seqs["L"], "A": ag}


def node_coords(cid: str, vh: str, vl: str):
    """crystal node_idx -> (folding chain 'H'|'L', 0-based index into that WT sequence).

    The DMS eval graph is indexed by (node_chain, node_label_seq) in CRYSTAL numbering; the
    aligner maps each WT VH/VL position onto a crystal label_seq, and inverting that gives the
    bridge between the two coordinate systems.
    """
    g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
    chains = chain_seqs_from_json(cid)
    al = _aligner()
    ls2qi = {}
    for fold_ch, q in (("H", vh), ("L", vl)):
        hit = best_chain_map(al, q, chains)
        if hit is None:
            raise RuntimeError(f"{cid}: {fold_ch} did not align to any antibody chain")
        cryst_ch, _labels, qi2ls = hit
        for qi, ls in qi2ls.items():
            ls2qi[(cryst_ch, int(ls))] = (fold_ch, int(qi))

    out = {}
    stat = {"n_nodes": int(g["num_nodes"]), "n_ab": 0, "unmapped_ab": 0, "aa_mismatch": 0}
    for i in range(stat["n_nodes"]):
        is_ab = g["node_side"][i] == "ab"
        stat["n_ab"] += int(is_ab)
        hit = ls2qi.get((g["node_chain"][i], int(g["node_label_seq"][i])))
        if hit is None:
            # antigen nodes have no VH/VL coordinate by construction; an ANTIBODY node that
            # fails to map is a real alignment problem
            stat["unmapped_ab"] += int(is_ab)
            continue
        fold_ch, qi = hit
        seq = vh if fold_ch == "H" else vl
        # the graph's own residue identity must agree with the folded WT sequence, else the two
        # coordinate systems are misaligned and every mutation would land on the wrong site
        if seq[qi] != g["node_aa"][i]:
            stat["aa_mismatch"] += 1
            continue
        out[i] = (fold_ch, qi, g["node_aa"][i])
    return out, stat


def apply_muts(vh: str, vl: str, muts) -> tuple[str, str]:
    """muts = [(chain, qi, wt_aa, mt_aa)] -> the substituted (VH, VL)."""
    h, l = list(vh), list(vl)
    for ch, qi, wt, mt in muts:
        tgt = h if ch == "H" else l
        if tgt[qi] != wt:
            raise ValueError(f"background mismatch at {ch}{qi}: have {tgt[qi]}, expected {wt}")
        tgt[qi] = mt
    return "".join(h), "".join(l)


def struct_key(cid: str, muts) -> str:
    """Cache key = the SET of mutations introduced, so structures dedup across variants."""
    s = ";".join(f"{ch}{qi}{mt}" for ch, qi, _wt, mt in sorted(muts))
    return f"{cid}__{hashlib.sha1(s.encode()).hexdigest()[:12]}"


def make_job(cid: str, target: str, wt: dict, muts) -> dict:
    vh, vl = apply_muts(wt["H"], wt["L"], muts)
    return {"key": struct_key(cid, muts), "cid": cid, "target": target,
            "vh": vh, "vl": vl, "antigen": wt["A"], "n_mut": len(muts),
            "muts": [f"{ch}{qi}{wt_}>{mt}" for ch, qi, wt_, mt in sorted(muts)]}


# --------------------------------------------------------------------------- #
def mode_wt(a):
    """The 5 gated WT complexes, refolded with the protocol's exact knobs.

    Their DockQ against the crystal must reproduce the gate table; if it does not, the chain
    construction or the inference settings are wrong and nothing downstream is interpretable.
    """
    dm = load_dms_multi(min_nmut=a.min_nmut, binders_only=True)
    jobs = []
    for cid, (target, ab, dockq) in sorted(TARGET_OF_CID.items()):
        wt = iu_wt_seqs(target)
        cmap, st = node_coords(cid, wt["H"], wt["L"])
        # the number that actually matters: can every mutated site be addressed?
        recs = dm.get(cid, [])
        sites = {n for r in recs for n in r[1]}
        bad = sorted(sites - set(cmap))
        drop = sum(1 for r in recs if any(n not in cmap for n in r[1]))
        print(f"{target:8s} {ab:22s} cid={cid}  VH={len(wt['H'])} VL={len(wt['L'])} "
              f"AG={[len(x) for x in wt['A']]}  gate DockQ={dockq}")
        print(f"         nodes {st['n_nodes']} ({st['n_ab']} ab) -> mapped {len(cmap)}; "
              f"unmapped ab {st['unmapped_ab']}, aa mismatch {st['aa_mismatch']}")
        print(f"         mutated sites {len(sites)}, unaddressable {len(bad)}{bad[:8]}; "
              f"variants dropped {drop}/{len(recs)}")
        jobs.append(make_job(cid, target, wt, []))
    return jobs


def mode_stages(a):
    """One folding job per DISTINCT stage structure across the sampled variants."""
    from bench.predict_staged_multi import stage_partition

    edg_of = torch.load(C.CACHE_DIR / "ens_singles_oof.pt", weights_only=False)
    dm = load_dms_multi(min_nmut=a.min_nmut, binders_only=True)
    rng = np.random.default_rng(a.seed)
    jobs, seen = [], set()
    plan = defaultdict(list)

    for cid, (target, ab, _dq) in sorted(TARGET_OF_CID.items()):
        if cid not in dm or cid not in edg_of:
            continue
        wt = iu_wt_seqs(target)
        cmap, _st = node_coords(cid, wt["H"], wt["L"])
        edg = edg_of[cid]
        recs = [r for r in dm[cid] if all(n in cmap for n in r[1])]
        if a.per_ab and len(recs) > a.per_ab:                # n_mut-stratified subsample
            by_n = defaultdict(list)
            for i, r in enumerate(recs):
                by_n[len(r[1])].append(i)
            take, per = [], max(1, a.per_ab // max(1, len(by_n)))
            for n in sorted(by_n):
                idx = by_n[n]
                take += list(rng.choice(idx, min(per, len(idx)), replace=False))
            recs = [recs[i] for i in sorted(take)]

        n_struct = 0
        for (_ab, ns, aas, y) in recs:
            muts = list(zip(ns, aas))
            stages = stage_partition(muts, edg, a.chunk, a.style, a.order, rng)
            intro, chain = [], []
            for st in stages[:-1]:                # the last chunk needs no new structure
                intro += [(cmap[n][0], cmap[n][1], cmap[n][2], C.AA_ORDER[aa]) for n, aa in st]
                key = struct_key(cid, intro)
                chain.append(key)
                if key not in seen:
                    seen.add(key)
                    jobs.append(make_job(cid, target, wt, list(intro)))
                    n_struct += 1
            plan[cid].append({
                "combo_key": ";".join(f"{int(n)}:{int(aa)}" for n, aa in sorted(muts)),
                "ddg_exp": float(y), "n_mut": len(muts),
                "stages": [[[int(n), int(aa)] for n, aa in st] for st in stages],
                "structs": chain})
        print(f"{target:8s} {ab:22s} {len(recs):5d} variants -> {n_struct} new structures")

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"plan_c{a.chunk}_{a.style}_{a.order}.json"
    p.write_text(json.dumps(dict(chunk=a.chunk, style=a.style, order=a.order,
                                 min_nmut=a.min_nmut, per_ab=a.per_ab, seed=a.seed,
                                 plan=plan), indent=1))
    print(f"[plan] -> {p}")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wt", "stages"], default="wt")
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--style", default="greedy", choices=["greedy", "balanced"])
    ap.add_argument("--order", default="minabs", choices=["minabs", "rand", "largest"])
    ap.add_argument("--min-nmut", type=int, default=6)
    ap.add_argument("--per-ab", type=int, default=0, help="0 = every variant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    jobs = mode_wt(a) if a.mode == "wt" else mode_stages(a)
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.out or (f"wt.jsonl" if a.mode == "wt"
                     else f"stages_c{a.chunk}_{a.style}_{a.order}.jsonl")
    p = OUT / name
    with open(p, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    tot = sum(len(j["vh"]) + len(j["vl"]) + sum(len(x) for x in j["antigen"]) for j in jobs)
    print(f"\n[done] {len(jobs)} folding jobs -> {p}"
          f"  (mean complex length {tot / max(1, len(jobs)):.0f})")


if __name__ == "__main__":
    main()
