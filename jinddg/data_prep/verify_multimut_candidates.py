#!/usr/bin/env python3
"""GATE: does the REGENERATED multimut_candidates.jsonl reproduce the combo_id universe that the
teacher score files were actually computed on?

The candidate list was lost; the scores (cache/foldx_multi.sALL.csv and the BA-DDG / BA-cycle /
Prompt-DDG shard CSVs) survive but carry only `cid,combo_id,n_mut,ddg`. Regeneration is expected to
be exact -- `build_multimut_candidates._seed()` derives every per-center RNG from
blake2b(f"{cid}#{center}"), so there is no wall-clock or global-RNG state -- but "expected" is not
"verified", and a silently mismatched mapping would train the epistasis head on the WRONG mutations
while every downstream job still exits 0.

Matching aggregate counts are NOT sufficient: a permutation of the `#k` numbering inside a cid
preserves every count while destroying the mapping. So this compares, per cid, an ORDER-INSENSITIVE
fingerprint of the (combo_id, n_mut) pairs: XOR of blake2b digests. Set equality of the fingerprints
plus equal counts means the two universes are identical as sets.

Streams both sides; never holds 8.2M ids in memory.

    srun -p cpu -c 4 --mem=16G -t 40 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u -m jinddg.data_prep.verify_multimut_candidates
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C


def _digest(combo_id: str, n_mut: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{combo_id}|{n_mut}".encode(), digest_size=16).digest(),
                          "big")


def fingerprint_jsonl(path: Path):
    fp, cnt = defaultdict(int), defaultdict(int)
    with open(path) as fh:
        for line in fh:
            j = json.loads(line)
            cid = j["cid"]
            for c in j["combos"]:
                fp[cid] ^= _digest(c["combo_id"], int(c["n_mut"]))
                cnt[cid] += 1
    return fp, cnt


def fingerprint_csv(path: Path):
    fp, cnt = defaultdict(int), defaultdict(int)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            cid = r["cid"]
            fp[cid] ^= _digest(r["combo_id"], int(r["n_mut"]))
            cnt[cid] += 1
    return fp, cnt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=str(C.CACHE_DIR / "multimut_candidates.jsonl"))
    ap.add_argument("--scores", default=str(C.CACHE_DIR / "foldx_multi.sALL.csv"),
                    help="any teacher score file; they share the combo_id universe")
    a = ap.parse_args()

    print(f"[verify] candidates {a.cands}", flush=True)
    fp_c, n_c = fingerprint_jsonl(Path(a.cands))
    print(f"[verify]   {len(fp_c)} cids, {sum(n_c.values())} combos", flush=True)
    print(f"[verify] scores     {a.scores}", flush=True)
    fp_s, n_s = fingerprint_csv(Path(a.scores))
    print(f"[verify]   {len(fp_s)} cids, {sum(n_s.values())} scored rows", flush=True)

    only_c = sorted(set(fp_c) - set(fp_s))
    only_s = sorted(set(fp_s) - set(fp_c))
    shared = sorted(set(fp_c) & set(fp_s))
    bad_fp = [c for c in shared if fp_c[c] != fp_s[c]]
    bad_n = [c for c in shared if n_c[c] != n_s[c]]

    print()
    print(f"  cids only in candidates : {len(only_c)}  {only_c[:5]}")
    print(f"  cids only in scores     : {len(only_s)}  {only_s[:5]}")
    print(f"  shared cids             : {len(shared)}")
    print(f"  count mismatches        : {len(bad_n)}  {bad_n[:5]}")
    print(f"  FINGERPRINT mismatches  : {len(bad_fp)}  {bad_fp[:5]}")
    print()

    ok = not (only_c or only_s or bad_fp or bad_n)
    print("[verify] PASS - regenerated candidate list reproduces the scored combo_id universe exactly"
          if ok else "[verify] FAIL - the mapping does NOT match; do not train on it")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
