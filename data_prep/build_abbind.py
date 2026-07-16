#!/usr/bin/env python3
"""Build AB-Bind (Sirin 2016) into the epistasis-DB source pipeline: interface graphs + ProteinMPNN
struct + unified collection labels (single AND multi). COLLECTION stage — gather ALL rows incl the
non-antibody / Fc systems; leakage/dedup deferred to the CV-split stage (see plan principle 2).

Input : cache/ddg_sources_raw/abbind_experimental_data.csv  (cols #PDB, Partners(A_B), Protein-1,
        Protein-2, Mutation, ddG(kcal/mol), ...); WT PDBs in .../AB-Bind-Database/<PDB>.pdb (repo)
        with .../pdb/<PDB>.pdb (RCSB) fallback. Mutation = "chain:WTposMT" (multi = comma list).
Output: cache/ddg_sources/{graphs,mpnn_struct,extra}/abbind_<pdb>_<p1>_<p2>.pt/.json
        cache/ddg_sources/labels/abbind.json  {records:[unified schema], meta:{...}}
Sign   : ddG kcal/mol as-is (AB-Bind convention already = project's ΔΔG>0 weaker). |ddG|>=8 -> binding=0.

  srun -p cpu -c 8 --mem=24G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_abbind.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct

CSV = D.RAW_DIR / "abbind_experimental_data.csv"
REPO_PDB = D.RAW_DIR / "AB-Bind-Database"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "abbind.json"
_MUT = re.compile(r"^([^:]):([A-Z])(-?\d+)([A-Za-z]?)([A-Z])$")   # chain:WT pos icode? MT
NONBIND_CAP = 8.0
# AB-Bind is a MIXED DB: interaction is tagged PER COMPLEX, not per-source. These PDBs are NOT
# Fab-antigen (non-antibody PPIs 1AK4/1FFW/1JTG/1KTZ/3K2M + Fc-FcgR 1T83/3WJJ) -> interaction=ppi;
# every other AB-Bind complex is a true antibody-antigen -> abag.
NON_ABAG_PDBS = {"1ak4", "1ffw", "1jtg", "1ktz", "3k2m", "1t83", "3wjj"}


def parse_mut(tok: str):
    """'D:A488G' -> (chain, wt, pos, icode, mt) or None."""
    m = _MUT.match(tok.strip())
    if not m:
        return None
    ch, wt, num, icode, mt = m.groups()
    return ch, wt, int(num), icode, mt


def pdb_path(pdbid: str) -> Path | None:
    for p in (REPO_PDB / f"{pdbid}.pdb", REPO_PDB / f"{pdbid.upper()}.pdb",
              D.RAW_PDB_DIR / f"{pdbid.upper()}.pdb", D.RAW_PDB_DIR / f"{pdbid}.pdb"):
        if p.exists():
            return p
    return None


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(CSV, encoding="latin-1")))
    by_cx: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        pdbid = (r["#PDB"] or "").strip()
        partners = (r["Partners(A_B)"] or "").strip()
        if not pdbid or "_" not in partners:
            continue
        by_cx[(pdbid, partners)].append(r)

    records = []
    stat = Counter()
    per_cx = Counter()
    for (pdbid, partners), crows in sorted(by_cx.items()):
        p1s, p2s = partners.split("_", 1)
        side_of = {c: 0 for c in p1s}
        side_of.update({c: 1 for c in p2s})
        cid = f"abbind_{pdbid.lower()}_{p1s}_{p2s}"
        pp = pdb_path(pdbid)
        if pp is None:
            stat["skip_no_pdb"] += 1
            continue

        # gather all mutated residues (auth) across the complex's rows -> graph node union
        parsed_rows = []
        mut_auth = set()
        for r in crows:
            toks = [t for t in (r["Mutation"] or "").split(",") if t.strip()]
            pl = [parse_mut(t) for t in toks]
            if not toks or any(x is None for x in pl):
                stat["drop_bad_tok"] += 1
                continue
            for (ch, wt, pos, icode, mt) in pl:
                mut_auth.add((ch, pos, icode))
            parsed_rows.append((r, pl))
        if not parsed_rows:
            continue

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

        antigen = f"{(crows[0].get('Protein-1') or '').strip()}|{(crows[0].get('Protein-2') or '').strip()}"
        interaction = "ppi" if pdbid.lower() in NON_ABAG_PDBS else "abag"   # per-complex, not per-DB
        for (r, pl) in parsed_rows:
            ddg = r.get("ddG(kcal/mol)")
            try:
                ddg = float(str(ddg).strip())
            except Exception:
                stat["drop_no_ddg"] += 1
                continue
            muts = []
            ok = True
            for (ch, wt, pos, icode, mt) in pl:
                ls = auth2ls.get(ch, {}).get((pos, icode))
                node = node_of.get((ch, ls)) if ls is not None else None
                if node is None:
                    ok = False; stat["drop_unmapped"] += 1; break
                if node_aa[node] != wt:
                    ok = False; stat["drop_wt_mismatch"] += 1; break
                mi = C.aa_to_idx(mt)
                if mi >= C.N_TARGETS or mt == wt:
                    ok = False; stat["drop_bad_target"] += 1; break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
            if not ok:
                continue
            if len({m["node_idx"] for m in muts}) != len(muts):
                stat["drop_dup_pos"] += 1
                continue
            try:
                tC = float(str(r.get("Assay Temp (Celcius)")).strip()); tempK = tC + 273.15
            except Exception:
                tempK = None
            records.append({
                "cid": cid, "ab": f"ABBIND_{pdbid.upper()}", "src": "abbind",
                "interaction": interaction, "label_kind": "ddg", "structure_source": "experimental",
                "antigen": antigen, "antigen_seq_hash": None,
                "n_mut": len(muts), "binding": 0 if abs(ddg) >= NONBIND_CAP else 1,
                "ddg_exp": float(ddg),
                "assay_method": (r.get("Assay Name") or "").strip() or "unknown",
                "label_unit": "kcal/mol (ddG)", "temperature_K": tempK,
                "raw_value": float(ddg), "raw_ref": None, "muts": muts,
            })
            per_cx[cid] += 1
            stat["kept"] += 1

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len(per_cx),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "n_nonbinder": sum(1 for r in records if r["binding"] == 0),
        "stats": dict(stat)}}))
    print(f"[abbind] kept {len(records)} records ({stat['kept']}) over {len(per_cx)} complexes; "
          f"multi={sum(1 for r in records if r['n_mut']>=2)} single={sum(1 for r in records if r['n_mut']==1)}",
          flush=True)
    print(f"[abbind] by n_mut: {dict(sorted(Counter(r['n_mut'] for r in records).items()))}", flush=True)
    print(f"[abbind] stats: {dict(stat)}", flush=True)
    print(f"[abbind] wrote {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
