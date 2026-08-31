#!/usr/bin/env python3
"""Re-derive the DMS CV split from ANTIGEN SEQUENCE IDENTITY ONLY (coverage-robust).

Why this exists (user 2026-08-14)
---------------------------------
The shipped `cache/dms_antigen_cluster.json` is the FoldX `antigen40_cluster.tsv` mmseqs
clustering (plus `local:<hash>` singletons for the 3 locally-built complexes). That clustering
uses a BIDIRECTIONAL coverage constraint, so two structures of the SAME antigen land in
DIFFERENT clusters whenever one crystal resolves a WIDER slice of the chain:

    PD-L1  Atezolizumab 5xxy_HL_A  ag chain = IgV+IgC (~220 aa)   -> own cluster
    PD-L1  Durvalumab   5xj4_HL_A  ag chain = IgV     (~115 aa)   -> shared cluster
    PD-L1  Avelumab     5grj_HL_A  ag chain = IgV     (~115 aa)   -> shared cluster

That is a structure-coverage artefact, not antigen dissimilarity, and it leaks PD-L1 across
folds. Same failure for the two locally-built 6oge Fabs (both bound to the SAME HER2 chain A)
which the FoldX index does not contain at all.

This builder therefore:
  1. reads the FULL antigen chain sequence of every DMS complex straight off the on-disk
     complex PDB (chain tokens translated through the complex `chain_map`, so it works for the
     locally-built complexes too),
  2. aligns all pairs with a local (Smith-Waterman) BLOSUM62 alignment, and scores identity as

         seqid = n_identical / min(len_a, len_b)

     i.e. normalised by the SHORTER antigen. A domain fully contained in a longer construct
     scores ~1.0 regardless of how much extra the other structure resolved -> coverage can no
     longer split an antigen,
  3. union-finds the >=40% edges (SEQUENCE ONLY -- the iAlign IS-score >=0.4 interface
     condition of `analysis/dms_cluster_ialign.py` is deliberately NOT applied here),
  4. writes {cid: cluster} in the same schema as `cache/dms_antigen_cluster.json` so the
     trainer can swap it in with a single path change, and prints the split table.

mmseqs `easy-search --cov-mode 1 -c 0.8` is run as an independent cross-check of the edge set.

Run:
  srun -p cpu -c 4 --mem=8G -t 20 /home/psh/mambaforge/envs/protenix/bin/python -u \
    -m jinddg.data_prep.build_dms_antigen_seqid_clusters
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C  # noqa: E402

OUT_JSON = C.CACHE_DIR / "dms_antigen_cluster_seqid.json"
PAIRS_TSV = C.CACHE_DIR / "dms_antigen_seqid_pairs.tsv"
REPORT_JSON = C.CACHE_DIR / "dms_antigen_cluster_seqid_report.json"
SEQID_MIN = 0.40
KFOLD = 5


# --------------------------------------------------------------------------- #
# antigen sequences
# --------------------------------------------------------------------------- #
def chain2side(cid: str) -> dict[str, str]:
    """ab/ag chain ids of the ON-DISK complex PDB (cid tokens translated via chain_map)."""
    parts = cid.split("_")
    jp = C.complex_json_path(cid)
    cmap = json.loads(jp.read_text()).get("chain_map", {}) if jp.exists() else {}
    out = {cmap.get(c, c): "ab" for c in parts[1]}
    out.update({cmap.get(c, c): "ag" for c in parts[-1]})
    return out


def antigen_seq(cid: str) -> tuple[str, list[str]]:
    """FULL antigen chain sequence(s) from the complex PDB + the on-disk chain ids used."""
    import gemmi
    c2s = chain2side(cid)
    seq, used = "", []
    for ch in gemmi.read_structure(str(C.complex_pdb_path(cid)))[0]:
        if c2s.get(ch.name) != "ag":
            continue
        used.append(ch.name)
        for res in ch:
            if any(at.name == "CA" for at in res):
                seq += C.THREE_TO_ONE.get(res.name, "X")
    return seq, used


# --------------------------------------------------------------------------- #
# pairwise identity, normalised by the SHORTER antigen (coverage-robust)
# --------------------------------------------------------------------------- #
def make_aligner():
    from Bio.Align import PairwiseAligner, substitution_matrices
    al = PairwiseAligner()
    al.mode = "local"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11.0          # BLAST protein defaults
    al.extend_gap_score = -1.0
    return al


def pair_identity(al, s1: str, s2: str) -> dict:
    """Local alignment of s1/s2 -> identity counts and both coverage normalisations."""
    aln = al.align(s1, s2)[0]
    ba, bb = aln.aligned
    n_ident, aln_cols = 0, 0
    prev_a = prev_b = None
    for (a0, a1), (b0, b1) in zip(ba, bb):
        if prev_a is not None:                       # gap columns between blocks
            aln_cols += (a0 - prev_a) + (b0 - prev_b)
        for i, j in zip(range(a0, a1), range(b0, b1)):
            # X/X (unknown residue) never counts as an identity
            if s1[i] == s2[j] and s1[i] != "X":
                n_ident += 1
        aln_cols += a1 - a0
        prev_a, prev_b = a1, b1
    lo, hi = min(len(s1), len(s2)), max(len(s1), len(s2))
    n_ident, aln_cols = int(n_ident), int(aln_cols)     # aln.aligned yields numpy ints
    return {"n_ident": n_ident, "aln_cols": aln_cols,
            "seqid_short": n_ident / lo if lo else 0.0,      # <- clustering criterion
            "seqid_long": n_ident / hi if hi else 0.0,       # what a bidirectional-coverage
            "seqid_aln": n_ident / aln_cols if aln_cols else 0.0,
            "cov_short": aln_cols / lo if lo else 0.0,
            "cov_long": aln_cols / hi if hi else 0.0}


def mmseqs_edges(seqs: dict[str, str], cov_mode: str, cov: str) -> set[tuple[str, str]]:
    """Independent cross-check: all-vs-all easy-search at >=40% id with a one-sided coverage."""
    with tempfile.TemporaryDirectory(dir=str(C.CACHE_DIR)) as td:
        tmp = Path(td)
        fa = tmp / "ag.fasta"
        fa.write_text("".join(f">{c}\n{s}\n" for c, s in seqs.items()))
        m8 = tmp / "hits.m8"
        subprocess.run(["mmseqs", "easy-search", str(fa), str(fa), str(m8), str(tmp / "t"),
                        "--min-seq-id", str(SEQID_MIN), "-c", cov, "--cov-mode", cov_mode,
                        "-s", "7.5", "--max-seqs", "1000", "-v", "1"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out = set()
        for ln in m8.read_text().splitlines():
            f = ln.split("\t")
            if len(f) >= 3 and f[0] != f[1]:
                out.add(tuple(sorted((f[0], f[1]))))
    return out


def components(nodes, edges) -> dict[str, str]:
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    return {n: find(n) for n in nodes}


def group_kfold_by_cluster(cid2cluster: dict[str, str], k: int) -> dict[str, int]:
    """VERBATIM copy of train.py:161 (kept local so this builder needs no torch import) --
    greedily pack clusters, largest first, into the currently-smallest fold."""
    clusters: dict[str, list[str]] = {}
    for cid, cl in cid2cluster.items():
        clusters.setdefault(cl, []).append(cid)
    fold_sizes = [0] * k
    out: dict[str, int] = {}
    for cl in sorted(clusters, key=lambda c: (-len(clusters[c]), c)):
        f = min(range(k), key=lambda i: (fold_sizes[i], i))
        for cid in clusters[cl]:
            out[cid] = f
        fold_sizes[f] += len(clusters[cl])
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqid-min", type=float, default=SEQID_MIN)
    ap.add_argument("--k", type=int, default=KFOLD)
    ap.add_argument("--write", action="store_true",
                    help="write cache/dms_antigen_cluster_seqid.json (default: dry-run print only)")
    a = ap.parse_args()

    cid2ab = {cid: ab for ab, cid in C.dms_antibody_cids().items()}
    cids = sorted(cid2ab)
    tgt = {c: C.DMS_TARGET.get(cid2ab[c], "?") for c in cids}
    print(f"[dms] {len(cids)} complexes", flush=True)

    seqs, chains = {}, {}
    for c in cids:
        seqs[c], chains[c] = antigen_seq(c)
        print(f"[ag-seq] {c:12s} {cid2ab[c]:24s} {tgt[c]:10s} "
              f"chains={','.join(chains[c]):6s} {len(seqs[c]):4d} aa", flush=True)

    al = make_aligner()
    rows = []
    for c1, c2 in itertools.combinations(cids, 2):
        d = pair_identity(al, seqs[c1], seqs[c2])
        d.update({"cid1": c1, "cid2": c2, "ab1": cid2ab[c1], "ab2": cid2ab[c2],
                  "target1": tgt[c1], "target2": tgt[c2],
                  "len1": len(seqs[c1]), "len2": len(seqs[c2])})
        rows.append(d)

    edges = [(d["cid1"], d["cid2"]) for d in rows if d["seqid_short"] >= a.seqid_min]
    lab = components(cids, edges)
    clusters: dict[str, list[str]] = {}
    for c in cids:
        clusters.setdefault(lab[c], []).append(c)
    # stable, readable cluster id = smallest member cid
    rep = {k: f"agseq{int(a.seqid_min * 100)}:{sorted(v)[0]}" for k, v in clusters.items()}
    cid2clu = {c: rep[lab[c]] for c in cids}

    # ---- cross-check: mmseqs one-sided coverage vs the bidirectional one that caused the bug
    try:
        mm1 = mmseqs_edges(seqs, "1", "0.8")     # coverage of TARGET  -> coverage-robust
        mm0 = mmseqs_edges(seqs, "0", "0.8")     # coverage of BOTH    -> the old behaviour
    except Exception as e:                       # mmseqs missing -> report-only, not fatal
        mm1 = mm0 = None
        print(f"[warn] mmseqs cross-check skipped: {e}", flush=True)
    ours = {tuple(sorted(e)) for e in edges}

    # ---- old (shipped) clustering for the diff
    old = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    old_lab = {c: old.get(c, f"missing:{c}") for c in cids}
    old_groups: dict[str, list[str]] = {}
    for c in cids:
        old_groups.setdefault(old_lab[c], []).append(c)

    new_fold = group_kfold_by_cluster(cid2clu, a.k)
    old_fold = group_kfold_by_cluster(old_lab, a.k)

    # ---------------------------- report ----------------------------------- #
    W = 118
    print("\n" + "=" * W)
    print(f"NEW SPLIT  --  antigen sequence identity ONLY, >= {a.seqid_min:.0%} of the SHORTER antigen")
    print("=" * W)
    print(f"{'antibody':24s}{'cid':12s}{'target':11s}{'ag_aa':>6}  "
          f"{'new_cluster':22s}{'nf':>3}  {'old_cluster':20s}{'of':>3}  chg")
    print("-" * W)
    for c in sorted(cids, key=lambda x: (tgt[x], cid2ab[x])):
        chg = "" if _same_partition(c, cids, cid2clu, old_lab) else "  <<"
        print(f"{cid2ab[c]:24s}{c:12s}{tgt[c]:11s}{len(seqs[c]):>6}  "
              f"{cid2clu[c]:22s}{new_fold[c]:>3}  {str(old_lab[c])[:20]:20s}{old_fold[c]:>3}{chg}")

    print(f"\n--- clusters (n={len(clusters)}; multi-member first) ---")
    for grp in sorted(clusters.values(), key=lambda v: (-len(v), v[0])):
        tg = sorted({tgt[c] for c in grp})
        print(f"  [{rep[lab[grp[0]]]:22s}] n={len(grp)}  target={'/'.join(tg)}")
        for c in sorted(grp):
            print(f"      {c:12s}  {cid2ab[c]:24s}{len(seqs[c]):>5} aa")

    print(f"\n--- pairs MERGED by this split that the shipped file kept apart ---")
    n_fix = 0
    for d in sorted(rows, key=lambda x: -x["seqid_short"]):
        if d["seqid_short"] < a.seqid_min:
            continue
        if old_lab[d["cid1"]] == old_lab[d["cid2"]]:
            continue
        n_fix += 1
        print(f"  {d['ab1']:24s} x {d['ab2']:24s} {d['target1']}/{d['target2']:10s} "
              f"len {d['len1']:4d}/{d['len2']:4d}  id/short={d['seqid_short']:.3f} "
              f"id/long={d['seqid_long']:.3f}  cov/long={d['cov_long']:.2f}")
    if not n_fix:
        print("  (none)")

    print(f"\n--- pairs the shipped file merged that this split SEPARATES ---")
    n_split = 0
    for d in rows:
        if d["seqid_short"] >= a.seqid_min:
            continue
        if old_lab[d["cid1"]] != old_lab[d["cid2"]]:
            continue
        n_split += 1
        print(f"  {d['ab1']:24s} x {d['ab2']:24s} {d['target1']}/{d['target2']:10s} "
              f"id/short={d['seqid_short']:.3f}")
    if not n_split:
        print("  (none)")

    print(f"\n--- near-threshold pairs (0.20 <= id/short < 0.60) ---")
    near = [d for d in rows if 0.20 <= d["seqid_short"] < 0.60]
    for d in sorted(near, key=lambda x: -x["seqid_short"]):
        print(f"  {d['ab1']:24s} x {d['ab2']:24s} {d['target1']}/{d['target2']:10s} "
              f"id/short={d['seqid_short']:.3f}  {'MERGE' if d['seqid_short'] >= a.seqid_min else 'split'}")
    if not near:
        print("  (none)")

    if mm1 is not None:
        print(f"\n--- mmseqs cross-check (>=40% id) ---")
        print(f"  aligner edges (id/short>=0.4)      : {len(ours)}")
        print(f"  mmseqs --cov-mode 1 -c 0.8 (target): {len(mm1)}   agree={len(ours & mm1)}"
              f"  only-aligner={sorted(ours - mm1)}  only-mmseqs={sorted(mm1 - ours)}")
        print(f"  mmseqs --cov-mode 0 -c 0.8 (both)  : {len(mm0)}   "
              f"lost-by-bidirectional-coverage={sorted(ours - mm0)}")

    print(f"\n--- threshold sensitivity (multi-member clusters only) ---")
    for thr in (0.30, 0.40, 0.50, 0.60, 0.90):
        lb = components(cids, [(d["cid1"], d["cid2"]) for d in rows if d["seqid_short"] >= thr])
        gr: dict[str, list[str]] = {}
        for c in cids:
            gr.setdefault(lb[c], []).append(c)
        multi = sorted((v for v in gr.values() if len(v) > 1), key=lambda v: (-len(v), v[0]))
        desc = "  ".join("{" + "+".join(sorted({tgt[c] for c in g})) + f":n={len(g)}" + "}"
                         for g in multi)
        mark = "  <-- criterion" if abs(thr - a.seqid_min) < 1e-9 else ""
        print(f"  id/short >= {thr:.2f} : {len(gr):2d} clusters   {desc}{mark}")

    print(f"\n--- {a.k}-fold assignment (group_kfold_by_cluster, train.py:161) ---")
    for f in range(a.k):
        mem = sorted([c for c in cids if new_fold[c] == f], key=lambda x: cid2ab[x])
        print(f"  fold {f}  n={len(mem)}  targets={'/'.join(sorted({tgt[c] for c in mem}))}")
        for c in mem:
            print(f"      {c:12s}  {cid2ab[c]}")

    with open(PAIRS_TSV, "w") as fh:
        keys = ["cid1", "cid2", "ab1", "ab2", "target1", "target2", "len1", "len2",
                "n_ident", "aln_cols", "seqid_short", "seqid_long", "seqid_aln",
                "cov_short", "cov_long"]
        fh.write("\t".join(keys) + "\n")
        for d in rows:
            fh.write("\t".join(str(d[k]) for k in keys) + "\n")
    REPORT_JSON.write_text(json.dumps(
        {"criterion": {"antigen_seqid_min": a.seqid_min,
                       "normalisation": "n_identical / min(len_a, len_b)  (local BLOSUM62 SW)",
                       "interface_condition": "NONE (sequence only)"},
         "cid2ab": cid2ab, "target": tgt,
         "ag_len": {c: len(seqs[c]) for c in cids},
         "clusters": [sorted(v) for v in sorted(clusters.values(), key=lambda v: (-len(v), v[0]))],
         "cid2cluster": cid2clu, "fold": new_fold, "k": a.k,
         "old_cid2cluster": old_lab, "old_fold": old_fold,
         "pairs": rows}, indent=1))
    print(f"\n[out] {PAIRS_TSV}\n[out] {REPORT_JSON}")

    if a.write:
        OUT_JSON.write_text(json.dumps(cid2clu, indent=1))
        print(f"[out] {OUT_JSON}")
    else:
        print(f"[dry-run] not written: {OUT_JSON}   (re-run with --write)")
    return 0


def _same_partition(c, cids, new, old) -> bool:
    """True iff c's co-cluster set is identical under the new and old labellings."""
    return {x for x in cids if new[x] == new[c]} == {x for x in cids if old[x] == old[c]}


if __name__ == "__main__":
    raise SystemExit(main())
