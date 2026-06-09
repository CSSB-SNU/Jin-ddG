#!/usr/bin/env python3
"""Enrich the SAbDab summary `affinity` column with SKEMPI WT affinities.

For every SKEMPI antibody-antigen complex (Hold_out_type contains "AB") that has a
wild-type affinity (Affinity_wt_parsed, in M), fill that Kd into the SAbDab summary
rows of the SAME PDB whose `affinity` is currently "None"/empty. Existing SAbDab
affinities are NOT overwritten. When SKEMPI lists several WT Kd for one PDB (different
references), the geometric mean of the distinct values is used.

Matching is PDB-level: every SKEMPI AB PDB maps to exactly one chain-resolved complex
(verified), and SAbDab/SKEMPI use different chain labels, so PDB id is the reliable key.

Writes:
  - summary.tsv.skempi_bak           (backup of the original, once)
  - summary.tsv                      (in place, affinity column enriched)
  - skempi_affinity_changelog.tsv    (pdb, n_skempi_wt, wt_values, geomean_Kd, rows_filled)
"""
from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

SKEMPI = Path("/home/psh/skempi_v2.csv")
SUMMARY = Path("/home/psh/FoldX/data/summary.tsv")
BACKUP = Path("/home/psh/FoldX/data/summary.tsv.skempi_bak")
CHANGELOG = Path("/home/psh/FoldX/data/skempi_affinity_changelog.tsv")

EMPTY = {"None", "", "NA", "nan", "n/a"}


def skempi_wt_by_pdb() -> dict[str, list[float]]:
    out: dict[str, set[float]] = {}
    with open(SKEMPI, newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if "AB" not in (r["Hold_out_type"] or ""):
                continue
            v = (r["Affinity_wt_parsed"] or "").strip()
            try:
                kd = float(v)
            except ValueError:
                continue
            if kd <= 0:
                continue
            pdb = r["#Pdb"][:4].lower()
            out.setdefault(pdb, set()).add(kd)
    return {p: sorted(vs) for p, vs in out.items()}


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fmt(kd: float) -> str:
    return f"{kd:.3g}"            # e.g. 3.4e-09, matches existing column style


def main() -> int:
    wt = skempi_wt_by_pdb()
    print(f"[fill] SKEMPI antibody PDBs with WT affinity: {len(wt)}", flush=True)

    with open(SUMMARY, newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header, data = rows[0], rows[1:]
    pdb_i = header.index("pdb")
    aff_i = header.index("affinity")

    if not BACKUP.exists():
        shutil.copy2(SUMMARY, BACKUP)
        print(f"[fill] backup -> {BACKUP}", flush=True)

    filled_per_pdb: dict[str, int] = {}
    n_filled = 0
    for row in data:
        pdb = row[pdb_i].lower()
        if pdb not in wt:
            continue
        if row[aff_i].strip() not in EMPTY:
            continue                                   # keep SAbDab's own value
        row[aff_i] = fmt(geomean(wt[pdb]))
        filled_per_pdb[pdb] = filled_per_pdb.get(pdb, 0) + 1
        n_filled += 1

    with open(SUMMARY, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(data)

    with open(CHANGELOG, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["pdb", "n_skempi_wt", "wt_values_M", "geomean_Kd_M", "rows_filled"])
        for pdb in sorted(wt):
            vals = wt[pdb]
            w.writerow([pdb, len(vals), ",".join(fmt(v) for v in vals),
                        fmt(geomean(vals)), filled_per_pdb.get(pdb, 0)])

    pdbs_touched = sum(1 for p in filled_per_pdb)
    pdbs_already = sum(1 for p in wt if filled_per_pdb.get(p, 0) == 0)
    print(f"[fill] rows filled: {n_filled}  across {pdbs_touched} PDBs", flush=True)
    print(f"[fill] SKEMPI PDBs with no None row to fill (already had affinity / absent): "
          f"{pdbs_already}", flush=True)
    print(f"[fill] changelog -> {CHANGELOG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
