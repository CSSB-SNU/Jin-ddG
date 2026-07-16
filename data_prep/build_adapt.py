#!/usr/bin/env python3
"""Build the ADAPT A26.8 anti-C.difficile-toxin-A single-domain (VHH) affinity-maturation set
(Baardsnes/Vivcharuk et al., PMC5797146, Table 3) into the collection. SPR-measured KD for WT + 5
point-mutant variants (single/double/triple) -> real ΔΔG = RT*ln(KD_var/KD_wt). Structure PDB 4NC0
(A26.8H6 VHH chain B + TcdA-A2 toxin chain A). interaction=abag, label_kind=ddg.

  srun -p cpu -c 4 --mem=16G -t 15 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_adapt.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct

PDB = D.RAW_PDB_DIR / "4NC0.pdb"
OUT = D.DDG_SOURCES_DIR / "labels" / "adapt.json"
CID = "adapt_4nc0_B_A"
VHH, TOXIN = "B", "A"
WT_KD = 18.7                                   # nM (SPR), Table 3
RT = C.RT
# Table 3 variants: (mutations [(wt,pos,mt)], KD nM)
VARIANTS = [
    ([("T", 103, "R")], 5.3),
    ([("T", 56, "R")], 6.2),
    ([("Q", 101, "K")], 7.6),
    ([("T", 56, "R"), ("T", 103, "R")], 2.3),
    ([("T", 56, "R"), ("Q", 101, "K"), ("T", 103, "R")], 2.0),
]


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    mut_auth = {(VHH, pos, "") for muts, _ in VARIANTS for (_wt, pos, _mt) in muts}
    side_of = {VHH: 0, TOXIN: 1}
    res = build_graph_and_struct(PDB, side_of, mut_auth, CID)
    if res["status"] != "ok":
        print(f"[adapt] graph {res['status']}", flush=True); return 1
    torch.save(res["graph"], D.src_graph_path(CID))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(CID))
    D.src_extra_path(CID).write_text(json.dumps(
        {"cid": CID, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]

    records = []
    stat = Counter()
    for (muts_spec, kd) in VARIANTS:
        muts = []
        ok = True
        for (wt, pos, mt) in muts_spec:
            ls = auth2ls.get(VHH, {}).get((pos, ""))
            node = node_of.get((VHH, ls)) if ls is not None else None
            if node is None or node_aa[node] != wt:
                ok = False; stat["unmapped_or_wtmis"] += 1; break
            muts.append({"node_idx": int(node), "aa_idx": int(C.aa_to_idx(mt)),
                         "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
        if not ok:
            continue
        records.append({"cid": CID, "ab": "ADAPT_A26.8", "src": "adapt",
                        "interaction": "abag", "label_kind": "ddg",
                        "structure_source": "experimental", "antigen": "C.difficile_TcdA",
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(RT * math.log(kd / WT_KD)),
                        "assay_method": "SPR (ADAPT, Baardsnes2018)", "label_unit": "Kd [nM]",
                        "temperature_K": None, "raw_value": float(kd), "raw_ref": float(WT_KD),
                        "muts": muts})
        stat["kept"] += 1
    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat)}}))
    print(f"[adapt] kept {len(records)} (multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    print(f"[adapt] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
