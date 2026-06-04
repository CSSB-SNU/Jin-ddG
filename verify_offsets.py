#!/usr/bin/env python3
"""Verify DMS position numbering against the WT VH/VL for EVERY antibody/chain.

For each (antibody, chain) we find the offset delta that best aligns the DMS
(position, wt_aa) pairs to the WT sequence (seq[pos-1+delta]==wt_aa). If the best
delta is 0 and covers all positions, the current mapping (which assumes delta=0)
is exactly correct. If the best delta != 0, then any position that happened to
match at delta=0 is a COINCIDENTAL mis-map (right amino-acid type, wrong residue).
No torch needed."""
from __future__ import annotations

import csv
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def read_wt_vh_vl(antibody_dir: str):
    d = C.DMS_EXP_DIR / antibody_dir
    info = next((p for p in sorted(d.glob("*.csv")) if "info" in p.name.lower()), None)
    vh = vl = ""
    if info is not None:
        for row in csv.reader(open(info)):
            if not row or not row[0].strip():
                continue
            tag = row[0].split()[0].strip().upper()
            if tag not in ("VH", "VL"):
                continue
            seq = next((c.strip().upper() for c in row[1:] if c.strip()), "")
            if tag == "VH":
                vh = seq
            else:
                vl = seq
    return vh, vl


def main() -> int:
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    abs_ = sorted(C.dms_antibody_cids())
    bad_total = 0
    clean = 0
    print(f"{'antibody':24s} {'ch':2s} {'npos':>4s} {'bestδ':>5s} "
          f"{'match@best':>10s} {'match@0':>7s}  verdict")
    for ab in abs_:
        vh, vl = read_wt_vh_vl(ab)
        rows = df[df["antibody_dir"] == ab]
        for chain, seq in (("H", vh), ("L", vl)):
            sub = rows[rows["chain"] == chain]
            pos = sorted({(int(r["position"]), r["wt_aa"]) for _, r in sub.iterrows()
                          if r["position"].isdigit()})
            if not pos or not seq:
                continue
            scores = {}
            for delta in range(-12, 13):
                scores[delta] = sum(1 for p, wt in pos
                                    if 0 <= p - 1 + delta < len(seq)
                                    and seq[p - 1 + delta] == wt)
            best = max(scores, key=lambda d: (scores[d], -abs(d)))
            m_best, m0 = scores[best], scores[0]
            if best == 0 and m0 == len(pos):
                verdict = "OK (all match @0)"
                clean += 1
            elif best == 0:
                verdict = f"mostly @0 ({m0}/{len(pos)}); {len(pos)-m0} drop (numbering)"
                clean += 1
            else:
                coincid = m0  # accepted at delta=0 but true offset is != 0
                bad_total += coincid
                verdict = (f"TRUE OFFSET {best:+d}!  {m0} delta-0 matches are "
                           f"COINCIDENTAL/WRONG")
            print(f"{ab:24s} {chain:2s} {len(pos):4d} {best:+5d} "
                  f"{m_best:10d} {m0:7d}  {verdict}")
    print(f"\nclean chains: {clean}")
    print(f"COINCIDENTAL (wrong) labels currently accepted: {bad_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
