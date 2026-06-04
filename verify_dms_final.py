#!/usr/bin/env python3
"""Final DMS-mapping verification:
(1) every label in dms_labels.json points at a graph node whose chain/label_seq/aa
    match the recorded values (node identity consistency);
(2) residue_map (the numbering dms_mapping aligns to) matches the actual PDB/CIF
    residue names at each (chain, label_seq) -- i.e. the renumbering is consistent
    so graph coordinates correspond to the intended residues."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from data_prep.build_complex import MSE_FIX, TARGETS, collect_chain, download_cif


def struct_resname(cid: str) -> dict:
    out = {}
    pdb = C.COMPLEX_DIR / f"{cid}.pdb"
    if pdb.exists():
        for ch in gemmi.read_structure(str(pdb))[0]:
            for res in ch:
                out[(ch.name, res.seqid.num)] = MSE_FIX.get(res.name, res.name)
        return out
    spec = next((t for t in TARGETS if t["cid"] == cid), None)
    if spec:
        model = gemmi.read_structure(str(download_cif(spec["pdb"])))[0]
        for c in [x for x in (spec["ab_h"], spec["ab_l"]) if x] + list(spec["ag"]):
            for r in collect_chain(model, c):
                out[(r["chain"], r["label_seq"])] = r["resname"]
    return out


def main() -> int:
    obj = json.loads(C.DMS_LABELS_JSON.read_text())
    labels = obj["labels"]
    gcache = {}
    bad_label = 0
    for x in labels:
        cid = x["cid"]
        if cid not in gcache:
            gcache[cid] = torch.load(C.dms_graph_path(cid), weights_only=False)
        g = gcache[cid]
        ni = x["node_idx"]
        if (ni >= int(g["num_nodes"]) or g["node_aa"][ni] != x["wt_aa"]
                or g["node_chain"][ni] != x["chain"]
                or int(g["node_label_seq"][ni]) != x["label_seq"]):
            bad_label += 1
    print(f"(1) label/node identity: {len(labels)} labels, {bad_label} inconsistent")

    print("(2) residue_map vs structure (renumbering) per DMS complex:")
    total_mism = 0
    for ab, cid in sorted(C.dms_antibody_cids().items()):
        meta = json.loads(C.complex_json_path(cid).read_text())
        rmap = {(ch, ls): rn for ch, rows in meta["residue_map"].items()
                for ls, an, ic, rn in rows}
        struct = struct_resname(cid)
        checked = mism = 0
        for (ch, ls), rn in rmap.items():
            if (ch, ls) in struct:
                checked += 1
                if struct[(ch, ls)] != rn:
                    mism += 1
        total_mism += mism
        flag = "" if mism == 0 else f"   <-- {mism} MISMATCH"
        print(f"    {cid:14s} checked={checked:4d} mismatch={mism}{flag}")
    print(f"\nTOTAL residue_map/structure mismatches: {total_mism}")
    ok = (bad_label == 0 and total_mism == 0)
    print(f"\n=== {'PASSED' if ok else 'FAILED'} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
