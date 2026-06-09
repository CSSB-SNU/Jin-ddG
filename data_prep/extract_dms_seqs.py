#!/usr/bin/env python3
"""Extract per-chain (VH / VL / antigen) sequences for every DMS WT complex from the
SAME crystal structure the v5 graph was built from, so a protenix re-prediction is
directly comparable (identical chains -> identical DMS node mapping). cid encodes the
chains as <pdb>_<ab_chain_ids>_<ag_chain_ids>. FoldX complexes -> COMPLEX_DIR/<cid>.pdb;
the 3 locally-built overrides -> EXTRA cif (select the named chains). Writes
cache/dms_protenix_seqs.json (one record per antibody)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def chain_seqs(path: Path) -> dict[str, str]:
    """chain-name -> one-letter polymer sequence (first model). FoldX complex PDBs
    re-letter chains A,B,C... in ab-then-ag order; overrides keep real cif names."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    model = st[0]
    out: dict[str, str] = {}
    for ch in model:
        poly = ch.get_polymer()
        seq = poly.make_one_letter_sequence() if len(poly) else ""
        seq = seq.replace("-", "").replace("(", "").replace(")", "")  # strip gaps/UNK markers
        if seq:
            out[ch.name] = seq
    return out


def chain_sides(cid: str) -> dict[str, str]:
    """renamed-chain-letter -> 'ab'/'ag', read from the cached graph (ground truth for
    which chains are antibody vs antigen, after the FoldX re-lettering)."""
    g = torch.load(C.dms_graph_path(cid), weights_only=False)
    sides: dict[str, str] = {}
    for ch, sd in zip(g["node_chain"], g["node_side"]):
        sides[ch] = sd
    return sides


def resolve_struct(cid: str, ab: str) -> Path:
    """Structure file holding this cid's chains."""
    cid_pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if cid_pdb.exists():
        return cid_pdb
    # locally-built overrides: full cif under EXTRA_CIF named by the raw PDB id
    pdb = cid.split("_")[0]
    for cand in (C.EXTRA_CIF / f"{pdb}.cif", C.EXTRA_DIR / f"{cid}.pdb"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no structure for {cid}")


def main() -> int:
    cids = C.dms_antibody_cids()                       # FoldX-cached
    for ab, cid in C.DMS_CID_OVERRIDE.items():         # + 3 overrides
        cids.setdefault(ab, cid)
    records = {}
    problems = []
    for ab in sorted(cids):
        cid = cids[ab]
        pdb, ab_ids, ag_ids = cid.split("_")
        try:
            path = resolve_struct(cid, ab_ids)
            seqs = chain_seqs(path)
            sides = chain_sides(cid)
        except Exception as e:
            problems.append(f"{ab} ({cid}): {e}")
            continue
        # classify every polymer chain in the structure by the graph's ab/ag label
        ab_seqs = {c: s for c, s in seqs.items() if sides.get(c) == "ab"}
        ag_seqs = {c: s for c, s in seqs.items() if sides.get(c) == "ag"}
        unknown = {c: s for c, s in seqs.items() if c not in sides}
        miss = []
        if not ab_seqs:
            miss.append("no-ab")
        if not ag_seqs:
            miss.append("no-ag")
        if unknown:
            miss.append(f"unclassified={list(unknown)}")
        rec = {"antibody": ab, "cid": cid, "pdb": pdb, "source": str(path),
               "ab_chains": ab_seqs, "ag_chains": ag_seqs, "unknown_chains": unknown,
               "target": C.DMS_TARGET.get(ab, "?")}
        records[ab] = rec
        flag = f"  CHECK {miss}" if miss else ""
        ab_lens = "/".join(f"{c}:{len(s)}" for c, s in ab_seqs.items())
        ag_lens = "/".join(f"{c}:{len(s)}" for c, s in ag_seqs.items())
        print(f"{ab:24s} {cid:14s} ab[{ab_lens:14s}] ag[{ag_lens:10s}] "
              f"({rec['target']}){flag}", flush=True)

    out = C.CACHE_DIR / "dms_protenix_seqs.json"
    out.write_text(json.dumps(records, indent=2))
    print(f"\n[seqs] wrote {len(records)} records -> {out}", flush=True)
    if problems:
        print(f"[seqs] PROBLEMS ({len(problems)}):", flush=True)
        for p in problems:
            print("   ", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
