#!/usr/bin/env python3
"""Sequence-identity train/eval leakage scan.

The CDR-cluster exclusion in splits.py only covers DMS antibodies that exist in
FoldX's cdr_cluster.tsv (the SAbDab-cached ones). The locally-built DMS structures
(6oge, 5tru) are NOT in that table, so a near-identical antibody could still sit in
the training set (e.g. Trastuzumab's SAbDab structure 1n8z). This scan flags ANY
training complex whose antibody (VH AND VL) matches a DMS antibody at high identity,
so splits.py can exclude it. Robust for all 22 DMS antibodies (also double-checks
the cluster-based exclusion).

Writes cache/leaky_cids.json: {cid: [[antibody, vh_id, vl_id], ...]}.

  srun -p h100 --qos=cssb_h100 -c 4 --mem=12G pixi run python data_prep/leakage_scan.py --procs 4
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from Bio.Align import PairwiseAligner, substitution_matrices

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.dms_mapping import read_wt_vh_vl

THRESH = 0.90          # VH AND VL identity >= THRESH -> same/near-identical antibody
VH_PREFILTER = 0.85    # skip the VL alignment unless VH already looks similar

_ALN = None
_DMS: list[tuple[str, str, str]] = []   # (antibody, vh, vl), set before Pool


def aligner():
    global _ALN
    if _ALN is None:
        a = PairwiseAligner()
        a.mode = "local"
        a.substitution_matrix = substitution_matrices.load("BLOSUM62")
        a.open_gap_score = -11
        a.extend_gap_score = -1
        _ALN = a
    return _ALN


def identity(target: str, query: str) -> float:
    if not target or not query:
        return 0.0
    aln = aligner().align(target, query)[0]
    nid = sum(1 for (ts, te), (qs, _qe) in zip(*aln.aligned)
              for off in range(te - ts) if target[ts + off] == query[qs + off])
    return nid / len(query)


def ab_seq(cid: str) -> str:
    """Concatenated antibody-chain sequence of a complex (from residue_map)."""
    p = C.complex_json_path(cid)
    if not p.exists():
        return ""
    meta = json.loads(p.read_text())
    rm = meta.get("residue_map", {})
    seq = ""
    for ch in meta.get("ab_chains", []):
        rows = sorted(rm.get(ch, []), key=lambda r: r[0])
        seq += "".join(C.THREE_TO_ONE.get(r[3], "X") for r in rows)
    return seq


def scan_one(cid: str):
    seq = ab_seq(cid)
    if not seq:
        return None
    hits = []
    for ab, vh, vl in _DMS:
        vhid = identity(seq, vh) if vh else 0.0
        if vhid < VH_PREFILTER:
            continue
        vlid = identity(seq, vl) if vl else 0.0
        if vhid >= THRESH and vlid >= THRESH:
            hits.append([ab, round(vhid, 3), round(vlid, 3)])
    return (cid, hits) if hits else None


def main() -> int:
    global _DMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    C.ensure_dirs()

    ab2cid = C.dms_antibody_cids()
    dms_cids = set(ab2cid.values())
    _DMS = [(ab, *read_wt_vh_vl(ab)) for ab in ab2cid]
    print(f"[leak] DMS antibodies: {len(_DMS)}  threshold VH&VL>={THRESH}")

    # training candidates = all FoldX complexes (skip the DMS complexes themselves)
    cids = sorted(p.stem for p in C.COMPLEX_DIR.glob("*.json")
                  if p.stem not in dms_cids)
    print(f"[leak] scanning {len(cids):,} training-candidate complexes "
          f"(procs={a.procs}) ...", flush=True)

    with Pool(processes=a.procs) as pool:
        results = [r for r in pool.map(scan_one, cids, chunksize=16) if r]

    leaky = {cid: hits for cid, hits in results}
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (C.CACHE_DIR / "leaky_cids.json").write_text(json.dumps(leaky, indent=2))
    print(f"[leak] flagged {len(leaky)} leaky training complexes -> "
          f"cache/leaky_cids.json")
    # group by which DMS antibody they leak
    by_ab = {}
    for cid, hits in leaky.items():
        for ab, vh, vl in hits:
            by_ab.setdefault(ab, []).append(f"{cid}(VH{vh}/VL{vl})")
    for ab in sorted(by_ab):
        print(f"  {ab:24s}: {', '.join(by_ab[ab])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
