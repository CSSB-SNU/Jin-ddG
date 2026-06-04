#!/usr/bin/env python3
"""Comprehensive contamination scan: how many graphs have duplicate-coordinate
nodes (the scFv duplicate-chain signature), and how the scFv flag / case-variant
antibody-chain pattern is distributed across ALL prepared complexes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def main() -> int:
    prepared = sorted(p.stem for p in C.GRAPH_CACHE.glob("*.pt"))
    contaminated, case_variant = [], []
    n_true = n_false = n_nojson = 0

    for cid in prepared:
        d = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
        pos, n = d["pos"], int(d["num_nodes"])
        if n >= 2:
            uniq = int(torch.unique(pos, dim=0).shape[0])
            if uniq < n:
                contaminated.append((cid, n, n - uniq, "".join(sorted(set(d["node_chain"])))))
        jp = C.complex_json_path(cid)
        scfv = None
        if jp.exists():
            scfv = bool(json.loads(jp.read_text()).get("scfv"))
            n_true += int(scfv); n_false += int(not scfv)
        else:
            n_nojson += 1
        ab = cid.split("_")[1] if len(cid.split("_")) >= 2 else ""
        if any(c.isalpha() and c.swapcase() in ab for c in ab):   # has a case-variant pair
            case_variant.append((cid, ab, scfv))

    print(f"prepared graphs            : {len(prepared)}")
    print(f"scfv flag  true={n_true}  false={n_false}  (no json={n_nojson})")
    print(f"cids with case-variant ab pair (scFv-style id): {len(case_variant)}")
    md = [c for c in case_variant if c[2] is False]
    tv = [c for c in case_variant if c[2] is True]
    print(f"   -> scfv=True  (correctly handled): {len(tv)}")
    print(f"   -> scfv=False (possibly mis-detected): {len(md)}")
    for c in md[:40]:
        print("        ", c)

    print(f"\n*** CONTAMINATED graphs (duplicate-coordinate nodes): {len(contaminated)} ***")
    for c in contaminated:
        print("   ", c)
    # are all contaminated ones case-variant+scfv=False?
    cset = {c[0] for c in contaminated}
    mdset = {c[0] for c in md}
    print(f"\ncontaminated ⊆ (case-variant & scfv=False)? "
          f"{cset.issubset(mdset)}  | contaminated not in that set: {sorted(cset - mdset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
