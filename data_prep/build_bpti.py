#!/usr/bin/env python3
"""Build BPTI-protease combinatorial ΔΔG_bind landscapes (Shifman lab, JACS 2021, PMC8532158) into
the source pipeline: BPTI vs alpha-chymotrypsin (1CBW), bovine trypsin (2R9P), mesotrypsin (3OTJ).
Real enrichment-calibrated ΔΔG_bind (kcal/mol) at 12 BPTI interface positions; singles + ~14k doubles
per complex. label_kind=ddg (sign already ΔΔG_bind: +weaker).

Input : cache/ddg_sources_raw/bpti/ja1c08707_si_001.xlsx  (sheets 'single mutations',' double mutants';
        col A = mutation 'T11A' / 'T11A_G12A'; ddGbind columns for ChT(B), BT(E), MT(H)).
Struct: BPTI chain (58-res, seq RPDFC...) auto-detected -> side 0; protease chains -> side 1.
Output: cache/ddg_sources/{graphs,mpnn_struct,extra}/bpti_{cht_1cbw,bt_2r9p,mt_3otj}.pt ; labels/bpti.json.

  srun -p cpu -c 4 --mem=16G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_bpti.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import gemmi
import openpyxl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct

XLSX = D.RAW_DIR / "bpti" / "ja1c08707_si_001.xlsx"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "bpti.json"
_M = re.compile(r"^([A-Z])(\d+)([A-Z])$")
# (pdb, ddGbind column index in the sheet, antigen, cid)
SYSTEMS = [("1CBW", 1, "chymotrypsin", "bpti_cht_1cbw"),
           ("2R9P", 4, "trypsin", "bpti_bt_2r9p"),
           ("3OTJ", 7, "mesotrypsin", "bpti_mt_3otj")]
BPTI_PREFIX = "RPDFC"


def parse_muts(s):
    out = []
    for tok in str(s).strip().split("_"):
        m = _M.match(tok.strip())
        if not m:
            return None
        out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out or None


def load_rows():
    """-> list of (mutation_str, [ddg_cht, ddg_bt, ddg_mt]) from single + double sheets."""
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    rows = []
    for sh in wb.sheetnames:
        ws = wb[sh]
        for r in ws.iter_rows(values_only=True):
            mut = r[0]
            if not mut or not isinstance(mut, str) or not _M.match(mut.split("_")[0].strip()):
                continue
            def fval(idx):
                try:
                    return float(r[idx])
                except Exception:
                    return None
            rows.append((mut.strip(), [fval(1), fval(4), fval(7)]))
    wb.close()
    return rows


def build_system(pdbid, col, antigen, cid, rows):
    pdbp = D.RAW_PDB_DIR / f"{pdbid}.pdb"
    m = gemmi.read_structure(str(pdbp))[0]
    bpti_ch = None
    for c in m:
        rl = collect_chain(m, c.name)
        if rl and "".join(r["aa"] for r in rl).startswith(BPTI_PREFIX):
            bpti_ch = c.name; break
    if bpti_ch is None:
        print(f"[bpti] {cid}: no BPTI chain found", flush=True); return []
    # protease = non-BPTI, non-other-BPTI chains
    other = set()
    for c in m:
        rl = collect_chain(m, c.name)
        if rl and "".join(r["aa"] for r in rl).startswith(BPTI_PREFIX):
            other.add(c.name)
    prot_chains = [c.name for c in m if c.name not in other and collect_chain(m, c.name)]
    if not prot_chains:
        print(f"[bpti] {cid}: no protease chain", flush=True); return []
    side_of = {bpti_ch: 0}
    side_of.update({c: 1 for c in prot_chains})
    mut_auth = {(bpti_ch, r["auth_num"], r["auth_icode"]) for r in collect_chain(m, bpti_ch)}
    res = build_graph_and_struct(pdbp, side_of, mut_auth, cid)
    if res["status"] != "ok":
        print(f"[bpti] {cid}: graph {res['status']}", flush=True); return []
    torch.save(res["graph"], D.src_graph_path(cid))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(cid))
    D.src_extra_path(cid).write_text(json.dumps(
        {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]

    records = []
    stat = Counter()
    for mut_str, ddgs in rows:
        ddg = ddgs[{1: 0, 4: 1, 7: 2}[col]]
        if ddg is None:
            stat["na_ddg"] += 1; continue
        parsed = parse_muts(mut_str)
        if parsed is None:
            stat["bad_tok"] += 1; continue
        muts = []
        ok = True
        for (wt, pos, mt) in parsed:
            ls = auth2ls.get(bpti_ch, {}).get((pos, ""))
            node = node_of.get((bpti_ch, ls)) if ls is not None else None
            if node is None:
                ok = False; stat["unmapped"] += 1; break
            if node_aa[node] != wt:
                ok = False; stat["wt_mismatch"] += 1; break
            mi = C.aa_to_idx(mt)
            if mi >= C.N_TARGETS or mt == wt:
                ok = False; stat["bad_target"] += 1; break
            muts.append({"node_idx": int(node), "aa_idx": int(mi),
                         "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
        if not ok or not muts:
            continue
        if len({mm["node_idx"] for mm in muts}) != len(muts):
            stat["dup_pos"] += 1; continue
        records.append({"cid": cid, "ab": cid.upper(), "src": "bpti",
                        "interaction": "ppi", "label_kind": "ddg",
                        "structure_source": "experimental", "antigen": antigen,
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(ddg),
                        "assay_method": "deep-seq enrichment-calibrated ddG_bind (Shifman2021)",
                        "label_unit": "kcal/mol (ddG_bind)", "temperature_K": None,
                        "raw_value": float(ddg), "raw_ref": None, "muts": muts})
        stat["kept"] += 1
    print(f"[bpti] {cid}: BPTI chain {bpti_ch}, protease {prot_chains}; kept {stat['kept']} "
          f"(multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    return records


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    print(f"[bpti] loaded {len(rows)} mutation rows from xlsx", flush=True)
    records = []
    for pdbid, col, antigen, cid in SYSTEMS:
        records += build_system(pdbid, col, antigen, cid, rows)
    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_cid": dict(Counter(r["cid"] for r in records)),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items()))}}))
    print(f"[bpti] TOTAL {len(records)} (multi {sum(1 for r in records if r['n_mut']>=2)}) -> {OUT_LABELS}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
