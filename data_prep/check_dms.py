#!/usr/bin/env python3
"""Verify every DMS antibody's wild-type structure.

For each antibody in config.DMS_PDB it checks:
  - is the mapped PDB cached as a built complex / graph?  (else NOT_CACHED / NO_PDB)
  - does the complex PDB load with gemmi?                  (chains, residues)
  - is the graph prepared?                                 (#nodes, #labeled)
  - does the antibody IN the structure match the DMS WT?   (VH/VL % identity)

The VH/VL identity is the key correctness check: a high value (>~0.95) means the
cached structure really is the DMS antibody's wild type; a low value means the
wrong/different structure was mapped.

  srun -p h100 --qos=cssb_h100 -c 4 --mem=16G pixi run python -m data_prep.check_dms
"""
from __future__ import annotations

import sys
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.dms_mapping import _aligner, chain_seqs_from_json, read_wt_vh_vl


def identity(aligner, target: str, query: str) -> float:
    """Fraction of the query that aligns identically into target (local)."""
    if not target or not query:
        return 0.0
    aln = aligner.align(target, query)[0]
    tb, qb = aln.aligned
    nid = 0
    for (ts, te), (qs, _qe) in zip(tb, qb):
        for off in range(te - ts):
            if target[ts + off] == query[qs + off]:
                nid += 1
    return nid / len(query)


def best_identity(aligner, query: str, chains: dict):
    best = (-1.0, None)
    for ch, (seq, _ls) in chains.items():
        idf = identity(aligner, seq, query)
        if idf > best[0]:
            best = (idf, ch)
    return best


def main() -> int:
    aligner = _aligner()
    rows = []
    for ab, pdb in C.DMS_PDB.items():
        r = {"ab": ab, "pdb": pdb, "target": C.DMS_TARGET.get(ab, "?"),
             "status": "", "cid": None, "n_nodes": None, "n_lab": None,
             "vh_id": None, "vl_id": None, "vh_ch": None, "vl_ch": None}
        if pdb is None:
            r["status"] = "NO_PDB"
            rows.append(r); continue
        cid = C.DMS_CID_OVERRIDE.get(ab)
        if cid is None:
            try:
                cid = C.resolve_cid(pdb)
            except Exception:
                cid = None
        if cid is None:
            r["status"] = "NOT_CACHED"
            rows.append(r); continue
        r["cid"] = cid
        pdbp = C.complex_pdb_path(cid)
        gp = C.GRAPH_CACHE / f"{cid}.pt"
        if pdbp.exists():
            try:
                st = gemmi.read_structure(str(pdbp))
            except Exception as e:
                r["status"] = f"GEMMI_FAIL:{e}"
                rows.append(r); continue
        elif not C.complex_json_path(cid).exists():
            r["status"] = "NO_STRUCT"
            rows.append(r); continue
        # (locally-built complexes have JSON+graph but no PDB; identity below uses JSON)
        if gp.exists():
            g = torch.load(gp, weights_only=False)
            r["n_nodes"] = int(g["num_nodes"])
            r["n_lab"] = int(g["mask"].sum())
        vh, vl = read_wt_vh_vl(ab)
        chains = chain_seqs_from_json(cid)
        if vh:
            r["vh_id"], r["vh_ch"] = best_identity(aligner, vh, chains)
        if vl:
            r["vl_id"], r["vl_ch"] = best_identity(aligner, vl, chains)
        r["status"] = "LOADED"
        rows.append(r)

    # ---- report ----
    print(f"{'antibody':24s} {'pdb':5s} {'cid':14s} {'status':11s} "
          f"{'nodes/lab':9s} {'VHid':>5s} {'VLid':>5s}  note")
    suspect, loaded, notcached, nopdb = [], 0, [], []
    for r in rows:
        vh = f"{r['vh_id']:.2f}" if r["vh_id"] is not None else "  - "
        vl = f"{r['vl_id']:.2f}" if r["vl_id"] is not None else "  - "
        nl = (f"{r['n_nodes']}/{r['n_lab']}" if r["n_nodes"] is not None else "-")
        note = ""
        if r["status"] == "LOADED":
            loaded += 1
            lo = min([x for x in (r["vh_id"], r["vl_id"]) if x is not None] or [1])
            if lo < 0.90:
                note = f"LOW IDENTITY (min {lo:.2f}) -> check structure/chains"
                suspect.append(r)
        elif r["status"] == "NOT_CACHED":
            notcached.append(r); note = "not built (step 8)"
        elif r["status"] == "NO_PDB":
            nopdb.append(r); note = "no structure"
        print(f"{r['ab']:24s} {str(r['pdb']):5s} {str(r['cid']):14s} "
              f"{r['status']:11s} {nl:9s} {vh:>5s} {vl:>5s}  {note}")

    print(f"\nSUMMARY: loaded={loaded}  not_cached={len(notcached)}  "
          f"no_pdb={len(nopdb)}  low_identity={len(suspect)}")
    if notcached:
        print("  NOT loaded (PDB mapped but structure not built): " +
              ", ".join(f"{r['ab']}({r['pdb']})" for r in notcached))
    if nopdb:
        print("  NO PDB: " + ", ".join(r["ab"] for r in nopdb))
    if suspect:
        print("  LOW-IDENTITY (structure may not be the DMS antibody): " +
              ", ".join(f"{r['ab']}(VH={r['vh_id']},VL={r['vl_id']})"
                        for r in suspect))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
