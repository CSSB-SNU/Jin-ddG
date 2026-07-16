#!/usr/bin/env python3
"""Build the Starr et al. 2020 (Cell; jbloomlab/SARS-CoV-2-RBD_DMS) SARS-CoV-2 RBD - ACE2 binding DMS.
Yeast-display Tite-Seq measures each single RBD mutation's Δlog10(Ka) for ACE2 binding (`bind_avg`,
relative to Wuhan WT). This is a HIGH-QUALITY quantitative single-mutation ΔΔG landscape for a
receptor-ligand PPI (general-PPI, in-scope for the generic pairwise-epistasis head via its single/backbone
term). Structure 6M0J (RBD chain E + ACE2 chain A); mutation site numbering = SARS-CoV-2 spike auth
numbering on chain E. ΔΔG_bind = -RT*ln(Ka_mut/Ka_wt) = -RT*ln10*Δlog10Ka = -LN10_RT*bind_avg
(bind_avg<0 = weaker binding = ΔΔG>0). Single mutations only (n_mut=1). interaction=ppi.

  srun -p cpu -c 8 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_starr_rbd.py
"""
from __future__ import annotations

import csv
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

CSVP = D.RAW_DIR / "starr_rbd" / "single_mut_effects.csv"
PDB = D.RAW_PDB_DIR / "6M0J.pdb"
OUT = D.DDG_SOURCES_DIR / "labels" / "starr_rbd.json"
CID = "starr_6m0j_E_A"
RBD, ACE2 = "E", "A"
LN10_RT = C.RT * math.log(10.0)


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CSVP)))
    # parse + floor detection
    parsed = []                                  # (site, wt, mt, bind_avg)
    binds = []
    for r in rows:
        wt, mt = r["wildtype"].strip(), r["mutant"].strip()
        if not wt or not mt or mt == "*" or mt == wt:
            continue
        try:
            site = int(r["site_SARS2"])
            ba = float(r["bind_avg"])
        except (ValueError, KeyError):
            continue
        if C.aa_to_idx(mt) >= C.N_TARGETS:
            continue
        parsed.append((site, wt, mt, ba))
        binds.append(ba)
    floor = min(binds)
    print(f"[starr] {len(parsed)} single muts; bind_avg floor={floor:.3f}", flush=True)

    mut_auth = {(RBD, site, "") for (site, _w, _m, _b) in parsed}
    side_of = {RBD: 0, ACE2: 1}
    res = build_graph_and_struct(PDB, side_of, mut_auth, CID)
    if res["status"] != "ok":
        print(f"[starr] graph {res['status']}", flush=True); return 1
    torch.save(res["graph"], D.src_graph_path(CID))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(CID))
    D.src_extra_path(CID).write_text(json.dumps(
        {"cid": CID, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]

    records = []
    stat = Counter()
    for (site, wt, mt, ba) in parsed:
        ls = auth2ls.get(RBD, {}).get((site, ""))
        node = node_of.get((RBD, ls)) if ls is not None else None
        if node is None:
            stat["not_in_structure"] += 1; continue
        if node_aa[node] != wt:
            stat["wt_mismatch"] += 1; continue
        censored = abs(ba - floor) < 0.01
        records.append({"cid": CID, "ab": "SARS2_RBD", "src": "starr_rbd",
                        "interaction": "ppi", "label_kind": "ddg",
                        "structure_source": "experimental", "antigen": "human ACE2",
                        "antigen_seq_hash": None, "n_mut": 1, "binding": 0 if censored else 1,
                        "ddg_exp": float(-LN10_RT * ba),
                        "assay_method": "Tite-Seq (yeast-display titration, Starr2020)",
                        "label_unit": "Δlog10(Ka) [1/M]", "temperature_K": None,
                        "raw_value": float(ba), "raw_ref": 0.0,
                        "muts": [{"node_idx": int(node), "aa_idx": int(C.aa_to_idx(mt)),
                                  "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt}]})
        stat["kept"] += 1
    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": 1, "n_multi": 0,
        "n_nonbinder": sum(1 for r in records if r["binding"] == 0), "stats": dict(stat)}}))
    print(f"[starr] kept {len(records)} single ΔΔG (censored "
          f"{sum(1 for r in records if r['binding']==0)}); stats {dict(stat)}", flush=True)
    print(f"[starr] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
