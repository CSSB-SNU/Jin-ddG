#!/usr/bin/env python3
"""For every SAbDab complex with a mapped affinity, emit pdb id + antigen cluster
(40% seq id) + antibody cluster (CDR 90% seq id) to a CSV.

Sources (all under /home/psh/FoldX/data):
  summary.tsv            affinity (post SKEMPI enrichment); complex_id = pdb_<H><L>_<ag chains>
  seqs/antigen_index.tsv complex_id, antigen_chain, seq_hash  (one row per antigen chain)
  seqs/antigen40_cluster.tsv  rep_hash \t member_hash  (mmseqs 40% id, antigens)
  cdr_cluster.tsv        complex_id, cluster_rep, cluster_size  (mmseqs 90% id, concat CDRs)

Antigen cluster id = the 40% rep_hash(es) of the complex's antigen chain(s) (";"-joined if
multi-chain antigen spans >1 cluster). Antibody cluster id = the CDR-90% cluster_rep.
Cells left "NA" when the complex is outside the clustered candidate set (e.g. non-protein
antigen, NMR, >3.5A, or build-excluded).
"""
from __future__ import annotations

import csv
from pathlib import Path

D = Path("/home/psh/FoldX/data")
OUT = D / "affinity_cluster_map.csv"
EMPTY = {"None", "", "NA", "nan", "n/a"}


def main() -> int:
    # antigen chain seq_hash(es) per complex_id
    ag_hashes: dict[str, list[str]] = {}
    with open(D / "seqs" / "antigen_index.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ag_hashes.setdefault(r["complex_id"], []).append(r["seq_hash"])

    # member_hash -> 40% rep_hash
    hash2rep: dict[str, str] = {}
    with open(D / "seqs" / "antigen40_cluster.tsv", newline="") as f:
        for rep, mem in (line.rstrip("\n").split("\t") for line in f):
            hash2rep[mem] = rep

    # complex_id -> (cdr cluster_rep, cluster_size)
    cdr: dict[str, tuple[str, str]] = {}
    with open(D / "cdr_cluster.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            cdr[r["complex_id"]] = (r["cluster_rep"], r["cluster_size"])

    # complex_id -> (affinity, antigen_type) for affinity-mapped rows (dedup copies via complex_id)
    aff: dict[str, tuple[str, str]] = {}
    with open(D / "summary.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["affinity"].strip() in EMPTY:
                continue
            hc, lc = r["Hchain"], r["Lchain"]
            if hc == "NA":
                hc = ""
            if lc == "NA":
                lc = ""
            ag = "".join(ch for ch in r["antigen_chain"] if ch.isalnum())
            aff[f"{r['pdb']}_{hc}{lc}_{ag}"] = (r["affinity"], r["antigen_type"])

    # master list = deduplicated complexes (cdr_cluster), keep those with affinity
    recs = []
    n_ag = n_ab = 0
    for cid, (ab_cluster, _full_size) in cdr.items():     # full-set size is discarded
        if cid not in aff:
            continue
        affinity, ag_type = aff[cid]
        pdb = cid.split("_", 1)[0]
        reps = []
        for h in ag_hashes.get(cid, []):
            rep = hash2rep.get(h)
            if rep and rep not in reps:
                reps.append(rep)
        ag_cluster = ";".join(reps) if reps else "NA"
        if ag_cluster != "NA":
            n_ag += 1
        n_ab += 1
        recs.append({"cid": cid, "pdb": pdb, "aff": affinity, "agtype": ag_type,
                     "ag": ag_cluster, "ab": ab_cluster})
    n_aff = len(recs)

    # cluster sizes computed WITHIN this affinity subset only.
    # ab: count complexes per CDR-90 cluster. ag: count complexes per 40% antigen
    # cluster (a multi-chain antigen spanning >1 cluster contributes to each).
    ab_count: dict[str, int] = {}
    ag_count: dict[str, int] = {}
    for r in recs:
        if r["ab"] != "NA":
            ab_count[r["ab"]] = ab_count.get(r["ab"], 0) + 1
        for rep in (r["ag"].split(";") if r["ag"] != "NA" else []):
            ag_count[rep] = ag_count.get(rep, 0) + 1

    def ag_size(ag: str) -> int:
        if ag == "NA":
            return 0
        return max(ag_count[rep] for rep in ag.split(";"))

    rows_out = [[r["cid"], r["pdb"], r["aff"], r["agtype"],
                 r["ag"], ag_size(r["ag"]),
                 r["ab"], ab_count.get(r["ab"], 0)] for r in recs]
    rows_out.sort(key=lambda x: x[0])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["complex_id", "pdb", "affinity_M", "antigen_type",
                    "ag_cluster_seqid40", "ag_cluster_size",
                    "ab_cluster_cdr90", "ab_cluster_size"])
        w.writerows(rows_out)

    ag_set = set(); [ag_set.update(x[4].split(";")) for x in rows_out if x[4] != "NA"]
    ab_set = {x[6] for x in rows_out if x[6] != "NA"}      # x[6] = ab_cluster_cdr90
    print(f"[map] affinity-mapped dedup complexes: {n_aff}")
    print(f"[map] with antigen-40 cluster: {n_ag}  -> distinct antigen clusters: {len(ag_set)}")
    print(f"[map] with CDR-90 cluster:     {n_ab}  -> distinct antibody clusters: {len(ab_set)}")
    print(f"[map] distinct PDBs: {len({x[1] for x in rows_out})}")
    print(f"[map] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
