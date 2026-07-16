#!/usr/bin/env python3
"""Integrate PPB-Affinity (Nature Sci Data 2024, Zenodo 13054646) into the collection. PPB-Affinity
aggregates SKEMPI v2.0 + SAbDab + PDBbind v2020 + Affinity Benchmark v5.5 + ATLAS(TCR-pMHC) into one
ABSOLUTE-affinity table (KD/ΔG per complex). So integrating its NON-SKEMPI portion also covers the
"omitted mixed DBs" (PDBbind, Affinity Benchmark, ATLAS, SAbDab). SKEMPI rows are DROPPED (already
integrated via build_skempi_collection -> no double-count).

Two outputs:
  1. cache/ppb_affinity_labels.json  — COMPANION ABSOLUTE-AFFINITY table: every non-SKEMPI row with
     {pdb, source, interaction(per-complex), ligand/receptor chains, mutations, kd_M, dg_kcal, label_kind,
      subgroup}. dg = RT*ln(KD). This is a different quantity than mutational ΔΔG (complex-level ΔG),
      kept separate from the epistasis ΔΔG store. interaction tagged PER COMPLEX from Source/Subgroup.
  2. cache/ddg_sources/labels/ppb_atlas.json — ATLAS TCR-pMHC MUTATIONAL ΔΔG reconstructed by pairing
     each mutant row with the same-PDB WT row (ΔΔG = RT*ln(KD_mut/KD_wt)); graphs+struct built from the
     fetched ATLAS PDBs. This is the net-new MUTATIONAL content (SKEMPI already had general-PPI/AbAg).

  srun -p cpu -c 8 --mem=24G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ppb.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.source_graph_common import build_graph_and_struct

XLSX = D.RAW_DIR / "ppb" / "PPB-Affinity.xlsx"
COMPANION = C.CACHE_DIR / "ppb_affinity_labels.json"
ATLAS_LABELS = D.DDG_SOURCES_DIR / "labels" / "ppb_atlas.json"
RCSB = "https://files.rcsb.org/download/{}.pdb"
SRC_INTER = {"SAbDab": "abag", "ATLAS": "tcr_pmhc", "PDBbind v2020": "ppi",
             "Affinity Benchmark v5.5": "ppi"}
_ATL = re.compile(r"^([A-Za-z0-9])_([A-Z])(-?\d+)([A-Za-z]?)([A-Z])$")   # C_G2L
RT = C.RT


def chains(s):
    return [c.strip() for c in str(s or "").split(",") if c.strip()]


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, D.RAW_PDB_DIR, ATLAS_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    ws = wb["Sheet1"]; it = ws.iter_rows(values_only=True); hdr = list(next(it)); I = {h: i for i, h in enumerate(hdr)}

    def g(r, n):
        return r[I[n]]

    companion = []
    atlas_by_pdb = defaultdict(lambda: {"wt": [], "mut": []})
    srcC = Counter()
    for r in it:
        src = str(g(r, "Source Data Set"))
        if src == "SKEMPI v2.0":
            continue                                  # dedup: already integrated
        pdb = str(g(r, "PDB")).strip().upper()
        muts = g(r, "Mutations"); muts = str(muts).strip() if muts is not None else ""
        is_mut = bool(muts) and muts.lower() not in ("none", "nan", "wt", "")
        kd = g(r, "KD(M)")
        try:
            kd = float(kd)
        except Exception:
            kd = None
        inter = SRC_INTER.get(src, "ppi")
        lig = chains(g(r, "Ligand Chains")); rec = chains(g(r, "Receptor Chains"))
        dg = RT * math.log(kd) if (kd and kd > 0) else None
        meth = str(g(r, "Affinity Method") or "").strip() or "unknown"
        try:
            tK = float(str(g(r, "Temperature(K)")).strip())
        except Exception:
            tK = None
        companion.append({"pdb": pdb, "source": src, "interaction": inter,
                          "ligand_chains": lig, "receptor_chains": rec,
                          "mutations": muts if is_mut else "", "kd_M": kd, "dg_kcal": dg,
                          "label_kind": "mutant_absolute_dg" if is_mut else "absolute_dg",
                          "assay_method": meth, "temperature_K": tK,
                          "subgroup": str(g(r, "Subgroup") or "")})
        srcC[src] += 1
        if src == "ATLAS":
            atlas_by_pdb[pdb]["mut" if is_mut else "wt"].append((muts, kd, lig, rec, meth, tK))
    wb.close()
    COMPANION.write_text(json.dumps({"records": companion, "meta": {
        "n": len(companion), "by_source": dict(srcC),
        "by_interaction": dict(Counter(c["interaction"] for c in companion)),
        "by_label_kind": dict(Counter(c["label_kind"] for c in companion)),
        "note": "PPB-Affinity non-SKEMPI ABSOLUTE affinities (KD/ΔG). Companion to the mutational ddG "
                "collection; SKEMPI dropped (already integrated). Graph/feature build deferred (large)."}}))
    print(f"[ppb] companion absolute-affinity: {len(companion)} rows, by_source={dict(srcC)}", flush=True)
    print(f"[ppb]   by_interaction={dict(Counter(c['interaction'] for c in companion))}", flush=True)

    # ---- ATLAS mutational ΔΔG: pair mutant vs same-PDB WT, build graphs ----
    import urllib.request
    records = []
    stat = Counter()
    for pdb, d in sorted(atlas_by_pdb.items()):
        if not d["mut"] or not d["wt"]:
            stat["no_pair"] += 1; continue
        wt_kd = next((k for (_m, k, _l, _r, _me, _t) in d["wt"] if k and k > 0), None)
        if wt_kd is None:
            stat["no_wt_kd"] += 1; continue
        lig, rec = d["mut"][0][2], d["mut"][0][3]
        pdbp = D.RAW_PDB_DIR / f"{pdb}.pdb"
        if not pdbp.exists():
            try:
                urllib.request.urlretrieve(RCSB.format(pdb), pdbp)
            except Exception:
                stat["no_pdb"] += 1; continue
        # collect mutated residues across this pdb's mutant rows
        mut_auth = set()
        parsed_rows = []
        for (mstr, kd, _l, _r, meth, tK) in d["mut"]:
            if not kd or kd <= 0:
                continue
            toks = [t.strip() for t in mstr.split(",") if t.strip()]
            pl = [_ATL.match(t) for t in toks]
            if any(p is None for p in pl):
                stat["bad_tok"] += 1; continue
            pl = [(m.group(1), m.group(2), int(m.group(3)), m.group(4), m.group(5)) for m in pl]
            for (ch, wt, pos, ic, mt) in pl:
                mut_auth.add((ch, pos, ic))
            parsed_rows.append((pl, kd, meth, tK))
        if not parsed_rows:
            continue
        cid = f"ppbatlas_{pdb.lower()}_{''.join(lig)}_{''.join(rec)}"
        side_of = {c: 0 for c in lig}; side_of.update({c: 1 for c in rec})
        res = build_graph_and_struct(pdbp, side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"graph_{res['status'][:10]}"] += 1; continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        auth2ls, node_of, node_aa = res["auth2ls"], res["node_of"], res["node_aa"]
        for (pl, kd, meth, tK) in parsed_rows:
            muts = []
            ok = True
            for (ch, wt, pos, ic, mt) in pl:
                ls = auth2ls.get(ch, {}).get((pos, ic or ""))
                node = node_of.get((ch, ls)) if ls is not None else None
                if node is None or node_aa[node] != wt:
                    ok = False; stat["unmapped_or_wtmis"] += 1; break
                mi = C.aa_to_idx(mt)
                if mi >= C.N_TARGETS or mt == wt:
                    ok = False; break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
            if not ok or not muts or len({m["node_idx"] for m in muts}) != len(muts):
                continue
            records.append({"cid": cid, "ab": f"PPBATLAS_{pdb}", "src": "ppb_atlas",
                            "interaction": "tcr_pmhc", "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": "pMHC",
                            "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                            "ddg_exp": float(RT * math.log(kd / wt_kd)),
                            "assay_method": meth, "label_unit": "Kd [M]", "temperature_K": tK,
                            "raw_value": float(kd), "raw_ref": float(wt_kd), "muts": muts})
            stat["kept"] += 1
    ATLAS_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat)}}))
    print(f"[ppb] ATLAS mutational ΔΔG: {len(records)} records "
          f"(multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    print(f"[ppb] wrote {COMPANION} + {ATLAS_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
