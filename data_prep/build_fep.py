#!/usr/bin/env python3
"""Build the Protein-FEP-benchmark antibody add-on (Schrodinger 2024) NEW SPR single mutants into the
source pipeline: 3SKJ (1C1-EphA2, 18) + 5L6Y (tralokinumab-IL13, 6). Real ΔΔG kcal/mol, sign matches.
1DVF/1VFB in the same repo overlap AB-Bind -> skipped here (collect once; dedup deferred to split).

Input : cache/ddg_sources_raw/protein_fep_benchmark/experimental_data/{3SKJ_HL,5L6Y_HL}_expt.csv
        (cols variant, expt_ddG ; variant = "<chain>-<WT><pos><icode?><MT>"). WT PDBs in .../pdb/.
Output: cache/ddg_sources/{graphs,mpnn_struct,extra}/fep_<pdb>_HL_<ag>.pt ; labels/fep.json.

  srun -p cpu -c 4 --mem=16G -t 20 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_fep.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct

FEP_DIR = D.RAW_DIR / "protein_fep_benchmark" / "experimental_data"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "fep.json"
_MUT = re.compile(r"^([A-Z])(-?\d+)([A-Za-z]?)([A-Z])$")
# (pdb, side0 chains, side1/antigen chains, antigen name)
SYSTEMS = [("3SKJ", ["H", "L"], ["E", "F"], "EphA2"),
           ("5L6Y", ["H", "L"], ["C"], "IL13")]


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    records = []
    stat = Counter()
    for pdbid, ab_ch, ag_ch, antigen in SYSTEMS:
        csv_path = FEP_DIR / f"{pdbid}_HL_expt.csv"
        pp = D.RAW_PDB_DIR / f"{pdbid}.pdb"
        if not csv_path.exists() or not pp.exists():
            stat[f"skip_missing_{pdbid}"] += 1
            continue
        rows = list(csv.DictReader(open(csv_path)))
        parsed = []
        mut_auth = set()
        for r in rows:
            v = (r["variant"] or "").strip()
            if "-" not in v:
                stat["drop_bad_tok"] += 1; continue
            ch, rest = v.split("-", 1)
            m = _MUT.match(rest)
            if not m:
                stat["drop_bad_tok"] += 1; continue
            wt, pos, icode, mt = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            try:
                ddg = float(r["expt_ddG"])
            except Exception:
                stat["drop_no_ddg"] += 1; continue
            parsed.append((ch, wt, pos, icode, mt, ddg))
            mut_auth.add((ch, pos, icode))
        if not parsed:
            continue
        side_of = {c: 0 for c in ab_ch}
        side_of.update({c: 1 for c in ag_ch})
        cid = f"fep_{pdbid.lower()}_{''.join(ab_ch)}_{''.join(ag_ch)}"
        res = build_graph_and_struct(pp, side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"graph_{res['status'][:12]}"] += 1
            continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]
        for (ch, wt, pos, icode, mt, ddg) in parsed:
            ls = auth2ls.get(ch, {}).get((pos, icode))
            node = node_of.get((ch, ls)) if ls is not None else None
            if node is None:
                stat["drop_unmapped"] += 1; continue
            if node_aa[node] != wt:
                stat["drop_wt_mismatch"] += 1; continue
            mi = C.aa_to_idx(mt)
            if mi >= C.N_TARGETS or mt == wt:
                stat["drop_bad_target"] += 1; continue
            records.append({
                "cid": cid, "ab": f"FEP_{pdbid.upper()}", "src": "fep",
                "interaction": "abag", "label_kind": "ddg", "structure_source": "experimental",
                "antigen": antigen, "antigen_seq_hash": None,
                "n_mut": 1, "binding": 1, "ddg_exp": float(ddg),
                "assay_method": "SPR (Protein-FEP+ benchmark)", "label_unit": "kcal/mol (ddG)",
                "temperature_K": None, "raw_value": float(ddg), "raw_ref": None,
                "muts": [{"node_idx": int(node), "aa_idx": int(mi),
                          "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt}]})
            stat["kept"] += 1
    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "stats": dict(stat)}}))
    print(f"[fep] kept {len(records)} single-mut records; stats: {dict(stat)}", flush=True)
    print(f"[fep] wrote {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
