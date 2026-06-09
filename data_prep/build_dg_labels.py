#!/usr/bin/env python3
"""Precompute the graph-level dG head's ranking inputs + antigen-cluster maps (after splits).

The dG head is a SCALAR score trained by margin ranking on cross-cluster pairs, so we
cache each complex's continuous affinity value plus its (ab_cluster, ag_cluster):

  cache/dg_train_meta.json   {cid: {dg, ag_cluster, ab_cluster}}
      TRAIN samples. dg = FoldX WT complex binding dG (results/<cid>/foldx/wt_bind.json
      -> "wt_bind_dG", kcal/mol; higher = weaker binding = larger Kd). ab_cluster = CDR
      90% cluster (cdr_cluster.tsv); ag_cluster = antigen 40% cluster (antigen_index +
      antigen40_cluster). Train cids without a wt_bind.json are skipped.

  cache/dg_val_affinity.json {cid: {kd_M, ag_cluster, ab_cluster}}
      VAL/TEST samples. kd_M = real SAbDab affinity Kd (Molar) from
      data/affinity_cluster_map.csv. Restricted to cids with a graph in cache/graphs/
      and a non-NA antigen cluster (needed for antigen-grouped CV folds).

  cache/dms_antigen_cluster.json   {cid: ag_cluster}
      Antigen 40% cluster per DMS (ddG) eval complex, for antigen-disjoint ddG CV folds.
      The locally-built overrides (6oge_*) are absent from antigen_index; fall back to a
      deterministic hash of their antigen-residue sequence from the cached graph.

Login-node safe (no GPU). torch is imported lazily only for the override fallback.
  pixi run python -m data_prep.build_dg_labels
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

_EMPTY = {"None", "", "NA", "nan", "n/a"}


def load_antigen_cluster_lookup() -> tuple[dict[str, list[str]], dict[str, str]]:
    """Return (ag_hashes: complex_id->[seq_hash], hash2rep: member_hash->40% rep_hash)."""
    ag_hashes: dict[str, list[str]] = {}
    with open(C.ANTIGEN_INDEX, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ag_hashes.setdefault(r["complex_id"], []).append(r["seq_hash"])
    hash2rep: dict[str, str] = {}
    with open(C.ANTIGEN40_CLUSTER, newline="") as f:
        for rep, mem in (line.rstrip("\n").split("\t") for line in f):
            hash2rep[mem] = rep
    return ag_hashes, hash2rep


def load_cdr_clusters() -> dict[str, str]:
    """complex_id -> CDR-90% cluster_rep (antibody cluster)."""
    out: dict[str, str] = {}
    with open(C.CDR_CLUSTER, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["complex_id"]] = r["cluster_rep"]
    return out


def antigen_cluster_for(cid: str, ag_hashes, hash2rep) -> str:
    """Antigen 40% cluster id (";"-joined reps if multi-chain antigen). Falls back to a
    hash of the antigen-residue sequence from the cached graph when the complex is absent
    from antigen_index (locally-built overrides)."""
    reps: list[str] = []
    for h in ag_hashes.get(cid, []):
        rep = hash2rep.get(h)
        if rep and rep not in reps:
            reps.append(rep)
    if reps:
        return ";".join(reps)
    return _local_antigen_cluster(cid)


def _local_antigen_cluster(cid: str) -> str:
    import torch
    p = C.GRAPH_CACHE / f"{cid}.pt"
    if not p.exists():
        return f"local:{cid}"
    d = torch.load(p, map_location="cpu", weights_only=False)
    rows = sorted(
        (str(ch), int(ls), str(aa))
        for ch, ls, sd, aa in zip(d["node_chain"], d["node_label_seq"],
                                  d["node_side"], d["node_aa"])
        if sd == "ag")
    seq = "".join(aa for _, _, aa in rows)
    return f"local:{cid}" if not seq else "local:" + hashlib.sha1(seq.encode()).hexdigest()[:16]


def build_train_meta(train_cids, ag_hashes, hash2rep, cdr) -> dict[str, dict]:
    out: dict[str, dict] = {}
    n_missing = 0
    for cid in train_cids:
        p = C.FOLDX / "results" / cid / "foldx" / "wt_bind.json"
        if not p.exists():
            n_missing += 1
            continue
        try:
            dg = float(json.loads(p.read_text())["wt_bind_dG"])
        except (ValueError, KeyError, json.JSONDecodeError):
            n_missing += 1
            continue
        out[cid] = {"dg": dg,
                    "ag_cluster": antigen_cluster_for(cid, ag_hashes, hash2rep),
                    "ab_cluster": cdr.get(cid, cid)}
    n_ag = len({v["ag_cluster"] for v in out.values()})
    n_ab = len({v["ab_cluster"] for v in out.values()})
    n_grp = len({(v["ag_cluster"], v["ab_cluster"]) for v in out.values()})
    dgs = [v["dg"] for v in out.values()]
    print(f"[dg] train meta: {len(out)} cids with wt_bind_dG ({n_missing} missing/skipped)")
    print(f"[dg] train dG range [{min(dgs):.2f}, {max(dgs):.2f}] kcal/mol; "
          f"{n_ag} antigen clusters, {n_ab} antibody clusters, {n_grp} (ag,ab) groups")
    return out


def build_val_affinity(ag_hashes, hash2rep) -> dict[str, dict]:
    if not C.AFFINITY_CLUSTER_MAP.exists():
        raise FileNotFoundError(
            f"{C.AFFINITY_CLUSTER_MAP} missing; run build_affinity_cluster_map.py first")
    out: dict[str, dict] = {}
    n_nograph = n_noag = n_badaff = 0
    with open(C.AFFINITY_CLUSTER_MAP, newline="") as f:
        for r in csv.DictReader(f):
            cid = r["complex_id"]
            if not (C.GRAPH_CACHE / f"{cid}.pt").exists():
                n_nograph += 1
                continue
            aff = (r.get("affinity_M") or "").strip()
            try:
                kd = float(aff)
            except ValueError:
                n_badaff += 1
                continue
            if kd <= 0:
                n_badaff += 1
                continue
            ag = (r.get("ag_cluster_seqid40") or "NA").strip()
            if ag in _EMPTY:                      # need antigen cluster for CV folds
                n_noag += 1
                continue
            out[cid] = {"kd_M": kd, "ag_cluster": ag,
                        "ab_cluster": (r.get("ab_cluster_cdr90") or "NA").strip()}
    n_ag = len({v["ag_cluster"] for v in out.values()})
    n_grp = len({(v["ag_cluster"], v["ab_cluster"]) for v in out.values()})
    kds = [v["kd_M"] for v in out.values()]
    print(f"[dg] val affinity: {len(out)} cids "
          f"(no graph: {n_nograph}, no antigen cluster: {n_noag}, bad affinity: {n_badaff})")
    print(f"[dg] val Kd range [{min(kds):.2e}, {max(kds):.2e}] M; "
          f"{n_ag} antigen clusters, {n_grp} (ag,ab) groups")
    return out


def build_dms_antigen_clusters(ag_hashes, hash2rep) -> dict[str, str]:
    out = {cid: antigen_cluster_for(cid, ag_hashes, hash2rep)
           for cid in C.dms_antibody_cids().values()}
    n_local = sum(1 for v in out.values() if v.startswith("local:"))
    print(f"[dg] DMS antigen clusters: {len(out)} complexes "
          f"({len(set(out.values()))} distinct; {n_local} via local fallback)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-only", action="store_true",
                    help="report but do not write the cache JSONs")
    a = ap.parse_args()
    C.ensure_dirs()

    if not C.SPLIT_JSON.exists():
        raise FileNotFoundError(f"{C.SPLIT_JSON} missing; run data_prep.splits first")
    train_cids = json.loads(C.SPLIT_JSON.read_text())["train"]

    ag_hashes, hash2rep = load_antigen_cluster_lookup()
    cdr = load_cdr_clusters()
    train_meta = build_train_meta(train_cids, ag_hashes, hash2rep, cdr)
    val_affinity = build_val_affinity(ag_hashes, hash2rep)
    dms_ag = build_dms_antigen_clusters(ag_hashes, hash2rep)

    if not a.print_only:
        C.DG_TRAIN_META_JSON.write_text(json.dumps(train_meta, indent=2))
        C.DG_VAL_AFFINITY_JSON.write_text(json.dumps(val_affinity, indent=2))
        C.DMS_ANTIGEN_CLUSTER_JSON.write_text(json.dumps(dms_ag, indent=2))
        print(f"[dg] wrote {C.DG_TRAIN_META_JSON}")
        print(f"[dg] wrote {C.DG_VAL_AFFINITY_JSON}")
        print(f"[dg] wrote {C.DMS_ANTIGEN_CLUSTER_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
