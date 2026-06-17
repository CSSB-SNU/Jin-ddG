#!/usr/bin/env python3
"""Compute the DMS complexes to DROP from validation when fine-tuning on SKEMPI v2.

Leak control: a DMS sample whose antigen is >=40% sequence identity to ANY SKEMPI
antigen would leak (we train on that antigen via SKEMPI). The 40% clustering was
already produced in /home/psh/skempi_overlap_check by
  mmseqs easy-cluster combined.fasta clust_out --min-seq-id 0.4 -c 0.8
where combined.fasta = DMS antigens (ids in dms_ids.txt, e.g. "HER2|6oge_A") UNION
SKEMPI chains (e.g. "1CSE|E"). clust_out_cluster.tsv is `rep<TAB>member`.

A DMS antigen is LEAKED iff its cluster also contains a SKEMPI chain (a member NOT in
the DMS-id set). Each leaked DMS id -> its PDB (2nd field before '_') -> every DMS val
complex on that PDB (6oge holds both Trastuzumab & Pertuzumab, so both are dropped).

Output: cache/skempi/dms_exclude.json
  {"exclude_cids": [...], "detail": [{dms_id, pdb, cids, skempi_members:[...]}, ...]}

  srun ... pixi run python -m data_prep.build_skempi_dms_exclude
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def main() -> int:
    dms_ids = {ln.strip() for ln in C.SKEMPI_DMS_IDS_TXT.read_text().splitlines() if ln.strip()}

    # group cluster members by representative
    members: dict[str, list[str]] = defaultdict(list)
    for ln in C.SKEMPI_CLUSTER_TSV.read_text().splitlines():
        if "\t" not in ln:
            continue
        rep, mem = ln.split("\t", 1)
        members[rep.strip()].append(mem.strip())

    # DMS id is leaked iff its cluster has a SKEMPI member (a non-DMS-id member)
    leaked: dict[str, list[str]] = {}     # dms_id -> [skempi members it clustered with]
    for rep, mems in members.items():
        dms_here = [m for m in mems if m in dms_ids]
        skempi_here = [m for m in mems if m not in dms_ids]
        if dms_here and skempi_here:
            for d in dms_here:
                leaked.setdefault(d, []).extend(skempi_here)

    # map leaked DMS id -> PDB -> DMS val complex_ids (cid prefix == pdb)
    ab_cids = C.dms_antibody_cids()                       # {antibody: cid}
    by_pdb: dict[str, list[str]] = defaultdict(list)
    for cid in set(ab_cids.values()):
        by_pdb[cid.split("_")[0].lower()].append(cid)

    detail, exclude = [], set()
    for dms_id, skempi_members in sorted(leaked.items()):
        # dms_id = "ANTIGEN|<pdb>_<chain>"  -> pdb = chars before '_' in field 2
        pdb = dms_id.split("|", 1)[1].split("_")[0].lower() if "|" in dms_id else ""
        cids = sorted(by_pdb.get(pdb, []))
        exclude.update(cids)
        detail.append({"dms_id": dms_id, "pdb": pdb, "cids": cids,
                       "skempi_members": sorted(set(skempi_members))})

    out = {"exclude_cids": sorted(exclude), "detail": detail}
    C.SKEMPI_DIR.mkdir(parents=True, exist_ok=True)
    C.SKEMPI_DMS_EXCLUDE_JSON.write_text(json.dumps(out, indent=2))

    print(f"[exclude] leaked DMS antigens: {len(leaked)}", flush=True)
    for d in detail:
        print(f"  {d['dms_id']:24s} pdb={d['pdb']:5s} -> cids={d['cids']}  "
              f"(clusters with {d['skempi_members'][:4]}{'...' if len(d['skempi_members'])>4 else ''})",
              flush=True)
    print(f"[exclude] {len(exclude)} DMS val cids dropped -> {C.SKEMPI_DMS_EXCLUDE_JSON}",
          flush=True)
    no_map = [d["dms_id"] for d in detail if not d["cids"]]
    if no_map:
        print(f"[exclude] WARNING: leaked DMS ids with no resolved val cid (no prepared "
              f"graph?): {no_map}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
