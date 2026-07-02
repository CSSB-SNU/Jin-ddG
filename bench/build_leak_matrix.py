#!/usr/bin/env python3
"""Per-(supervised-model, DMS-cid) data-leakage matrix via 40% antigen-identity clustering.

A supervised ddG model's prediction for a DMS complex is "leak-suspect" if the model was
trained on a complex whose chain is >=40% sequence-identical to the DMS antigen. We:

  1. Reproduce each model's SKEMPI training partition. RDE-Network uses its own 3-fold CV
     (rde/datasets/skempi.py, seed 2022); BA-DDG and Prompt-DDG share a DIFFERENT 3-fold split
     (seed 3745754758): read the RAW skempi_v2.csv (sep=';'), compute
     ddG=(R T) ln(Aff), keep entries whose PDB exists + ddG finite + pdbcode not in {1KBH};
     complex_list = sorted unique '#Pdb'; random.Random(2022).shuffle; 3 contiguous chunks.
     Fold f's MODEL trains on the OTHER chunks, so it is leak-free ONLY for complexes in
     chunk f. (BA-DDG handled separately if its split differs.)
  2. Cluster DMS antigen chains UNION all SKEMPI complex chains at 40% (mmseqs easy-cluster).
  3. leaking_complexes(cid) = SKEMPI '#Pdb' with any chain co-clustered with cid's antigen.
     safe_folds(cid) = folds f s.t. EVERY leaking complex sits in chunk f (i.e. model[f]
     never trained on it). safe non-empty -> leak=False, predict with those folds only;
     empty + leaking non-empty -> leak=True, predict with all folds; leaking empty -> no
     SKEMPI overlap -> leak=False, all folds.

Output: bench/leakage/{dms_antigens.fasta, skempi_chains.fasta, clust_cluster.tsv,
leak_matrix.json}. leak_matrix.json = {model: {cid: {leak, safe_folds, leaking_complexes}}}.

  srun -p cpu -c 8 --mem=16g python -m bench.build_leak_matrix
"""
from __future__ import annotations

import argparse
import math
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from bench.lib.chains import antigen_seqs
from bench.lib.rows import build_rows

MMSEQS = "/opt/ohpc/pub/apps/anaconda3/bin/mmseqs"
LEAK_DIR = C.HERE / "bench" / "leakage"
BLOCK = {"1KBH"}
NFOLDS = 3
RDE_SEED = 2022                 # rde/datasets/skempi.py
BAP_SEED = 3745754758           # BA-DDG + Prompt-DDG (shared split seed)
THREE_TO_ONE = C.THREE_TO_ONE


# --------------------------------------------------------------------------- #
# SKEMPI: included complexes, their chains/seqs, and the RDE/Prompt 3-fold map
# --------------------------------------------------------------------------- #
def skempi_complexes() -> list:
    """sorted unique '#Pdb' passing RDE's filters (PDB exists, finite ddG, not blocklisted)."""
    df = pd.read_csv(C.SKEMPI_CSV, sep=";")
    aff_w = pd.to_numeric(df["Affinity_wt_parsed"], errors="coerce")
    aff_m = pd.to_numeric(df["Affinity_mut_parsed"], errors="coerce")
    rt = (8.314 / 4184) * (273.15 + 25.0)
    ddg = rt * (np.log(aff_m) - np.log(aff_w))
    keep = set()
    for pdb_field, dg in zip(df["#Pdb"], ddg):
        if not np.isfinite(dg):
            continue
        pdbcode = str(pdb_field).split("_")[0]
        if pdbcode in BLOCK:
            continue
        if not (C.SKEMPI_PDB_DIR / f"{pdbcode.upper()}.pdb").exists():
            continue
        keep.add(str(pdb_field))
    return sorted(keep)


def fold_map(complex_list: list, seed: int, nfolds: int = NFOLDS) -> dict:
    """{#Pdb: fold} reproducing skempi.py's k-fold split (sorted complex_list, seeded
    shuffle, contiguous chunks). RDE uses seed 2022; BA-DDG/Prompt-DDG use 3745754758."""
    cl = list(complex_list)
    random.Random(seed).shuffle(cl)
    size = math.ceil(len(cl) / nfolds)
    fold = {}
    for f in range(nfolds):
        for cx in cl[f * size:(f + 1) * size]:
            fold[cx] = f
    return fold


def pdb_chain_seqs(pdb_path: Path) -> dict:
    """{chain: one_letter_seq} over CA residues of a PDB (any chain present)."""
    by = defaultdict(list)
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            by[ln[21]].append((int(ln[22:26]), THREE_TO_ONE.get(ln[17:20].strip(), "X")))
    return {c: "".join(a for _r, a in sorted(v)) for c, v in by.items()}


def skempi_chain_records(complex_list: list) -> list:
    """[(id, seq)] for every (complex, chain). id = 'SK::{#Pdb}::{chain}'. Chains of a
    complex '#Pdb=pdb_grp1_grp2' are list(grp1)+list(grp2)."""
    recs = []
    seq_cache = {}
    for cx in complex_list:
        parts = cx.split("_")
        pdbcode, groups = parts[0], parts[1:]
        if pdbcode not in seq_cache:
            seq_cache[pdbcode] = pdb_chain_seqs(C.SKEMPI_PDB_DIR / f"{pdbcode.upper()}.pdb")
        cseq = seq_cache[pdbcode]
        for grp in groups:
            for ch in grp:
                s = cseq.get(ch)
                if s and len(s) >= 10:
                    recs.append((f"SK::{cx}::{ch}", s))
    return recs


# --------------------------------------------------------------------------- #
def write_fasta(path: Path, records) -> None:
    with open(path, "w") as fh:
        for rid, seq in records:
            fh.write(f">{rid}\n{seq}\n")


def run_mmseqs(combined: Path, out_prefix: Path, tmp: Path) -> Path:
    cmd = [MMSEQS, "easy-cluster", str(combined), str(out_prefix), str(tmp),
           "--min-seq-id", "0.4", "-c", "0.8", "--threads", "8"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return Path(f"{out_prefix}_cluster.tsv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seq-id", default="0.4")
    args = ap.parse_args()
    LEAK_DIR.mkdir(parents=True, exist_ok=True)
    df = build_rows()
    dms_cids = sorted(df.cid.unique())

    # 1. SKEMPI complexes + fold maps (RDE seed vs BA-DDG/Prompt-DDG seed)
    complex_list = skempi_complexes()
    rde_fold = fold_map(complex_list, RDE_SEED)
    bap_fold = fold_map(complex_list, BAP_SEED)
    print(f"[leak] SKEMPI complexes: {len(complex_list)}  rde fold sizes: "
          f"{[sum(1 for v in rde_fold.values() if v == f) for f in range(NFOLDS)]}")

    # 2. fastas
    dms_recs = []
    for cid in dms_cids:
        for ch, seq in antigen_seqs(cid, df).items():
            if seq and len(seq) >= 10:
                dms_recs.append((f"DMS::{cid}::{ch}", seq))
    sk_recs = skempi_chain_records(complex_list)
    write_fasta(LEAK_DIR / "dms_antigens.fasta", dms_recs)
    write_fasta(LEAK_DIR / "skempi_chains.fasta", sk_recs)
    combined = LEAK_DIR / "combined.fasta"
    write_fasta(combined, dms_recs + sk_recs)
    print(f"[leak] DMS antigen chains: {len(dms_recs)}  SKEMPI chains: {len(sk_recs)}")

    # 3. cluster
    clust_tsv = run_mmseqs(combined, LEAK_DIR / "clust", LEAK_DIR / "tmp")
    members = defaultdict(list)
    for ln in clust_tsv.read_text().splitlines():
        if "\t" in ln:
            rep, mem = ln.split("\t", 1)
            members[rep.strip()].append(mem.strip())
    id2cluster = {m: rep for rep, mems in members.items() for m in mems}

    # 4. leaking complexes per cid (DMS antigen co-clusters with a SKEMPI chain)
    cluster_members = defaultdict(list)
    for mid, rep in id2cluster.items():
        cluster_members[rep].append(mid)
    leaking = defaultdict(set)            # cid -> set(#Pdb)
    for cid in dms_cids:
        for ch in antigen_seqs(cid, df):
            did = f"DMS::{cid}::{ch}"
            rep = id2cluster.get(did)
            if rep is None:
                continue
            for mid in cluster_members[rep]:
                if mid.startswith("SK::"):
                    leaking[cid].add(mid.split("::")[1])      # #Pdb

    # 5. safe folds per model
    def safe_for(cid, fold_map, nfolds):
        lk = leaking.get(cid, set())
        if not lk:
            return list(range(nfolds)), False                 # no overlap
        folds_hit = {fold_map[x] for x in lk if x in fold_map}
        if len(folds_hit) == 1:
            return [next(iter(folds_hit))], False              # one clean fold exists
        return [], True                                        # spans folds -> no safe fold

    matrix = {}
    for model, fmap, nf in [("rde_network", rde_fold, NFOLDS),
                            ("ba_ddg", bap_fold, NFOLDS),
                            ("prompt_ddg", bap_fold, NFOLDS)]:
        matrix[model] = {}
        for cid in dms_cids:
            safe, is_leak = safe_for(cid, fmap, nf)
            matrix[model][cid] = {
                "leak": bool(is_leak), "safe_folds": safe,
                "leaking_complexes": sorted(leaking.get(cid, set())),
            }

    import json
    (LEAK_DIR / "leak_matrix.json").write_text(json.dumps(matrix, indent=2))
    n_leak = sum(1 for c in dms_cids if matrix["rde_network"][c]["leak"])
    n_overlap = sum(1 for c in dms_cids if leaking.get(c))
    print(f"[leak] DMS cids with ANY SKEMPI 40% overlap: {n_overlap}/{len(dms_cids)}")
    print(f"[leak] rde_network: {n_leak} cids flagged leak (no clean fold); "
          f"{len(dms_cids)-n_leak} predictable leak-free")
    for cid in dms_cids:
        info = matrix["rde_network"][cid]
        tag = "LEAK" if info["leak"] else (f"fold{info['safe_folds']}" if leaking.get(cid)
                                           else "no-overlap")
        print(f"  {cid:12s} {df[df.cid==cid].antibody.iloc[0]:24s} "
              f"{tag:10s} ({len(info['leaking_complexes'])} skempi matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
