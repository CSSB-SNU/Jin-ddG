#!/usr/bin/env python3
"""Build GB1 : IgG-Fc (Olson, Wu & Sun 2014) — the complete pairwise-epistasis binding landscape
(~535k doubles + ~1045 singles) — into the source pipeline. Highest-leverage general-PPI |M|>=2 set.

Input : cache/ddg_sources_raw/ProteinGFourMutants/doc/{SMutList,DMutList}  (in-hand; Wu 2016 repo
        ships the full Olson 2014 read counts). SMutList col Mut='T15R' (+Pos); DMutList Mut='K30R-T52K'.
        Count cols: DNA,NoT,Sel1..3,SelAll,+ *-WT constants. Binding fitness relative to WT:
            W = (SelAll/NoT) / (SelAll_WT/NoT_WT)     (WT -> W=1)
        ddG = -RT*ln(W)  (RT=config.RT ; W<1 weaker binding -> ddG>0). label_kind=enrichment.
Struct: 1FCC chain C = GB1 domain (B2, ~88% id to Olson B1) side 0 ; Fc chains A,B side 1. Olson B1
        positions mapped onto chain C by BLOSUM local alignment (map_query_to_target); WT seq recovered
        from SMutList. All chain-C residues forced as nodes.
Output: cache/ddg_sources/{graphs,mpnn_struct,extra}/gb1_1fcc_C_AB.pt ; labels/gb1_olson.json.

  srun -p cpu -c 8 --mem=48G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_gb1.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct
from data_prep.dms_mapping import _aligner, map_query_to_target

DOC = D.RAW_DIR / "ProteinGFourMutants" / "doc"
SMUT = DOC / "SMutList"
DMUT = DOC / "DMutList"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "gb1_olson.json"
PDB = D.RAW_PDB_DIR / "1FCC.pdb"
CID = "gb1_1fcc_C_AB"
_M = re.compile(r"^([A-Z])(\d+)([A-Z])$")
MIN_INPUT = 10       # drop variants with NoT (input) count below this (noisy enrichment)


def _fit(row, w_ref):
    """binding fitness W = (SelAll/NoT)/(SelAll_WT/NoT_WT); None if uncomputable/low-count."""
    try:
        sel = float(row["SelAll"]); not_ = float(row["NoT"])
    except Exception:
        return None
    if not_ < MIN_INPUT or sel <= 0:
        return None
    return (sel / not_) / w_ref


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)

    srows = list(csv.DictReader(open(SMUT), delimiter="\t"))
    if not srows:
        print("[gb1] SMutList empty", flush=True); return 1
    w_ref = float(srows[0]["SelAll-WT"]) / float(srows[0]["NoT-WT"])   # WT (SelAll/NoT)
    print(f"[gb1] WT SelAll/NoT = {w_ref:.4f} (defines W=1 -> ddG=0)", flush=True)

    # WT sequence from singles (Mut[0] @ Pos)
    wt_by_pos: dict[int, str] = {}
    for r in srows:
        m = _M.match(r["Mut"].strip())
        if m:
            wt_by_pos[int(m.group(2))] = m.group(1)
    maxpos = max(wt_by_pos)
    query = "".join(wt_by_pos.get(i, "X") for i in range(1, maxpos + 1))
    print(f"[gb1] recovered WT positions {sum(1 for i in range(1,maxpos+1) if i in wt_by_pos)}/{maxpos}", flush=True)

    # ---- graph: GB1 domain chain C (all residues) + Fc A,B ; align WT -> chain C ----
    side_of = {"C": 0, "A": 1, "B": 1}
    mut_auth = {("C", n, "") for n in range(1, 60)}
    res = build_graph_and_struct(PDB, side_of, mut_auth, CID)
    if res["status"] != "ok":
        print(f"[gb1] graph build failed: {res['status']}", flush=True); return 1
    torch.save(res["graph"], D.src_graph_path(CID))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(CID))
    D.src_extra_path(CID).write_text(json.dumps(
        {"cid": CID, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    node_of, graph = res["node_of"], res["graph"]
    c_nodes = sorted(((graph["node_label_seq"][i], graph["node_aa"][i])
                      for i in range(graph["num_nodes"]) if graph["node_chain"][i] == "C"),
                     key=lambda x: x[0])
    c_seq = "".join(a for _, a in c_nodes); c_ls = [ls for ls, _ in c_nodes]
    al_score, qmap = map_query_to_target(_aligner(), c_seq, query)
    pos2node = {}
    for qi, ti in qmap.items():
        if 0 <= ti < len(c_ls):
            node = node_of.get(("C", c_ls[ti]))
            if node is not None:
                pos2node[qi + 1] = node
    print(f"[gb1] aligned {len(pos2node)}/{maxpos} positions to chain C (score {al_score:.0f}); "
          f"C domain n={len(c_seq)}", flush=True)

    RT = C.RT
    stat = Counter()
    records = []

    def emit(mut_codes, row):
        muts = []
        for code in mut_codes:
            m = _M.match(code)
            if not m:
                stat["bad_tok"] += 1; return
            wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
            node = pos2node.get(pos)
            if node is None:
                stat["drop_unmapped"] += 1; return
            mi = C.aa_to_idx(mt)
            if mi >= C.N_TARGETS or mt == wt:
                stat["drop_bad_target"] += 1; return
            muts.append({"node_idx": int(node), "aa_idx": int(mi),
                         "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
        if len({m["node_idx"] for m in muts}) != len(muts):
            stat["drop_dup_pos"] += 1; return
        W = _fit(row, w_ref)
        if W is None:
            stat["drop_lowcount"] += 1; return
        ddg = -RT * math.log(W)
        records.append({"cid": CID, "ab": "GB1_Olson", "src": "gb1_olson",
                        "interaction": "ppi", "label_kind": "enrichment",
                        "structure_source": "experimental", "antigen": "IgG_Fc",
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(ddg),
                        "assay_method": "mRNA-display binding enrichment (Olson2014)",
                        "label_unit": "binding fitness (W, rel WT)", "temperature_K": None,
                        "raw_value": float(W), "raw_ref": 1.0, "score_raw": float(W), "muts": muts})
        stat["kept"] += 1

    for r in srows:
        emit([r["Mut"].strip()], r)
    for r in csv.DictReader(open(DMUT), delimiter="\t"):
        emit(r["Mut"].strip().split("-"), r)

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())),
        "align_score": al_score, "n_pos_mapped": len(pos2node), "w_ref": w_ref,
        "min_input": MIN_INPUT, "stats": dict(stat)}}))
    print(f"[gb1] kept {len(records)} records; multi={sum(1 for r in records if r['n_mut']>=2)} "
          f"single={sum(1 for r in records if r['n_mut']==1)}", flush=True)
    print(f"[gb1] stats: {dict(stat)}", flush=True)
    print(f"[gb1] wrote {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
