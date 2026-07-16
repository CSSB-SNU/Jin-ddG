#!/usr/bin/env python3
"""Build the Hie et al. 2023 (Nat Biotechnol; PMC10869273) MONOVALENT Fab affinity-maturation subset.
Supplementary Data 1 (MOESM3.xlsx) reports per-round BLI dissociation constants; sheets whose Kd column
is 'Kd avg (nM)' (NOT 'IgG Kd avg (nM)') are the MONOVALENT Fab measurements (the paper screened variants
whose IgG dissociation was undetectable by monovalent Fab). We take the MATURE antibodies that have both
Fab data AND an experimental parent complex: S309 (6WPS), mAb114 (5FHC), REGN10987 (6XDG). Each row's
'Design' encodes point substitutions (HC muts '/' LC muts, '-' within a chain), sequential 1-indexed on
VH/VL (verified vs FLAb consensus WT). ΔΔG = -RT*ln(Fold Change) [Fold Change = Kd_WT/Kd_variant, so
>1 = tighter = negative ΔΔG]. Sequences (numbering reference) come from the in-hand FLAb per-variant
heavy/light columns (consensus = WT); positions are aligned onto the parent structure (WT-identity
verified). interaction=abag, label_kind=ddg, epistasis_side=antibody, fab=True.

Deferred (no clean single-antigen Fab-multi + structure): MEDI8852 (multi-HA antigens, Fab singles only),
MEDI8852-UCA / mAb114-UCA / C143 (IgG sheets and/or germline UCA without experimental structure).

  srun -p cpu -c 8 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_hie.py
"""
from __future__ import annotations

import csv
import json
import math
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
from data_prep.dms_mapping import _aligner, map_query_to_target

MOESM3 = D.RAW_DIR / "hie" / "supp" / "MOESM3.xlsx"
FLABDIR = D.RAW_DIR / "FLAb" / "data" / "binding"
OUT = D.DDG_SOURCES_DIR / "labels" / "hie.json"
RT = C.RT
TOK = re.compile(r"^([A-Z])(\d+)([A-Z])$")

SYSTEMS = [
    {"name": "S309", "flab": "hie2023efficient_CoV2_S309_Kd.csv",
     "sheets": ["S309 Round alpha", "S309 Round beta"],
     "pdb": "6WPS", "heavy": "H", "light": "L", "antigen": ["A"], "antigen_name": "SARS-CoV-2 RBD"},
    {"name": "mAb114", "flab": "hie2023efficient_ebola_mab114_Kd.csv",
     "sheets": ["mAb114 Round alpha", "mAb114 Round beta"],
     "pdb": "5FHC", "heavy": "H", "light": "L", "antigen": ["K"], "antigen_name": "EBOV GP"},
    {"name": "REGN10987", "flab": "hie2023efficient_CoV2Beta_REGN10987_Kd.csv",
     "sheets": ["REGN10987 Round alpha", "REGN10987 Round beta"],
     "pdb": "6XDG", "heavy": "C", "light": "A", "antigen": ["E"], "antigen_name": "SARS-CoV-2 RBD"},
]


def consensus(seqs):
    n = min(len(s) for s in seqs)
    return "".join(Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(n))


def parse_design(design, chain_mutated, wtH, wtL):
    """'HCmuts/LCmuts' ('-'-joined per chain) -> [(chain 'H'/'L', wt, pos, mt)] or None."""
    parts = str(design).split("/")
    if len(parts) == 2:
        groups = [("H", parts[0]), ("L", parts[1])]
    else:
        cm = str(chain_mutated or "").upper()
        ch = "H" if "HC" in cm else ("L" if "LC" in cm else None)
        groups = [(ch, parts[0])]
    out = []
    for (ch, grp) in groups:
        for tok in re.split(r"[-,;+ ]+", grp.strip()):
            if not tok:
                continue
            m = TOK.match(tok)
            if not m:
                return None
            wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
            c = ch
            if c is None:                          # disambiguate chain by WT-residue match
                inH = pos - 1 < len(wtH) and wtH[pos - 1] == wt
                inL = pos - 1 < len(wtL) and wtL[pos - 1] == wt
                c = "H" if inH else ("L" if inL else None)
            if c is None:
                return None
            out.append((c, wt, pos, mt))
    return out or None


def chain_arrays(model, ch):
    rl = collect_chain(model, ch)
    return ("".join(r["aa"] for r in rl), [r["label_seq"] for r in rl],
            [(r["auth_num"], r["auth_icode"]) for r in rl])


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(MOESM3, read_only=True, data_only=True)
    aln = _aligner()
    records = []
    stat = Counter()

    for sysd in SYSTEMS:
        rows_flab = list(csv.DictReader(open(FLABDIR / sysd["flab"])))
        wtH = consensus([r["heavy"] for r in rows_flab])
        wtL = consensus([r["light"] for r in rows_flab])
        model = gemmi.read_structure(str(D.RAW_PDB_DIR / f"{sysd['pdb']}.pdb"))[0]
        hseq, hls, hau = chain_arrays(model, sysd["heavy"])
        lseq, lls, lau = chain_arrays(model, sysd["light"])
        _sh, qH = map_query_to_target(aln, hseq, wtH)       # wtH_idx -> heavy struct idx
        _sl, qL = map_query_to_target(aln, lseq, wtL)
        arr = {"H": (hseq, hls, hau, qH), "L": (lseq, lls, lau, qL)}

        # pass 1: parse rows, resolve each mut to (chain, struct_idx); collect mut_auth
        parsed = []                                          # (mutlist[(chain,struct_idx,wt,mt)], ddg)
        for sheet in sysd["sheets"]:
            ws = wb[sheet]
            grows = list(ws.iter_rows(values_only=True))
            hdr = [str(x) for x in grows[0]]
            I = {h: i for i, h in enumerate(hdr)}
            kc = I.get("Kd avg (nM)")
            fc = I.get("Fold Change", I.get("Fold change"))
            dc = I.get("Design")
            cc = I.get("Chain mutated")
            if kc is None or fc is None or dc is None:
                stat[f"{sysd['name']}_{sheet[-5:]}_nocol"] += 1
                continue
            for r in grows[1:]:
                design = r[dc]
                if design is None or str(design).strip() in ("", "WT", "UCA", "None"):
                    continue
                if r[kc] in (None, "") or r[fc] in (None, ""):
                    stat["no_kd_or_fold"] += 1
                    continue
                try:
                    fold = float(r[fc])
                    kd = float(r[kc])
                except Exception:
                    stat["bad_num"] += 1
                    continue
                if fold <= 0:
                    stat["bad_fold"] += 1
                    continue
                muts = parse_design(design, r[cc] if cc is not None else None, wtH, wtL)
                if not muts:
                    stat["design_unparsed"] += 1
                    continue
                resolved = []
                ok = True
                for (ch, wt, pos, mt) in muts:
                    seq, ls, au, qmap = arr[ch]
                    si = qmap.get(pos - 1)
                    if si is None or not (0 <= si < len(seq)) or seq[si] != wt:
                        ok = False
                        break
                    resolved.append((ch, si, wt, mt))
                if not ok:
                    stat["map_wtmiss"] += 1
                    continue
                ddg = -RT * math.log(fold)
                parsed.append((resolved, ddg, kd, fold))

        if not parsed:
            stat[f"{sysd['name']}_empty"] += 1
            continue
        mut_auth = set()
        for (resolved, _dd, _kd, _f) in parsed:
            for (ch, si, _wt, _mt) in resolved:
                _seq, _ls, au, _q = arr[ch]
                mut_auth.add((sysd[{"H": "heavy", "L": "light"}[ch]], au[si][0], au[si][1]))

        side_of = {sysd["heavy"]: 0, sysd["light"]: 0}
        side_of.update({a: 1 for a in sysd["antigen"]})
        cid = f"hie_{sysd['pdb'].lower()}_{sysd['heavy']}{sysd['light']}_{''.join(sysd['antigen'])}"
        res = build_graph_and_struct(D.RAW_PDB_DIR / f"{sysd['pdb']}.pdb", side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"{sysd['name']}_graph_{res['status'][:10]}"] += 1
            continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        node_of, node_aa = res["node_of"], res["node_aa"]

        # pass 2: build records (dedup identical mut-sets -> median ΔΔG)
        bucket = {}
        for (resolved, ddg, kd, fold) in parsed:
            muts = []
            ok = True
            for (ch, si, wt, mt) in resolved:
                _seq, ls, _au, _q = arr[ch]
                node = node_of.get((sysd[{"H": "heavy", "L": "light"}[ch]], ls[si]))
                mi = C.aa_to_idx(mt)
                if node is None or node_aa[node] != wt or mi >= C.N_TARGETS or mt == wt:
                    ok = False
                    break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
            if not ok or not muts or len({m["node_idx"] for m in muts}) != len(muts):
                stat["node_map_fail"] += 1
                continue
            key = tuple(sorted((m["node_idx"], m["aa_idx"]) for m in muts))
            b = bucket.setdefault(key, {"muts": muts, "ddgs": [], "kds": [], "folds": []})
            b["ddgs"].append(ddg); b["kds"].append(kd); b["folds"].append(fold)

        kept = 0
        for key, b in bucket.items():
            dd = sorted(b["ddgs"]); mid = len(dd) // 2
            records.append({"cid": cid, "ab": f"HIE_{sysd['name']}", "src": "hie",
                            "interaction": "abag", "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": sysd["antigen_name"],
                            "antigen_seq_hash": None, "n_mut": len(b["muts"]), "binding": 1,
                            "epistasis_side": "antibody", "fab": True,
                            "ddg_exp": float(dd[mid]),
                            "assay_method": "BLI (monovalent Fab, Hie2023)", "label_unit": "Kd [nM]",
                            "temperature_K": None, "raw_value": float(sorted(b["kds"])[len(b["kds"]) // 2]),
                            "raw_ref": float(sorted(b["folds"])[len(b["folds"]) // 2]), "muts": b["muts"]})
            kept += 1
        print(f"[hie] {cid} ({sysd['name']}): {kept} unique Fab variants "
              f"(multi {sum(1 for k in bucket if len(k) >= 2)}) from {len(parsed)} rows", flush=True)
        stat["kept"] += kept

    wb.close()
    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len({r["cid"] for r in records}),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat),
        "deferred": ["MEDI8852 (multi-HA, Fab singles)", "MEDI8852-UCA/mAb114-UCA/C143 (IgG or no exp structure)"]}}))
    print(f"[hie] kept {len(records)} monovalent-Fab records over {len({r['cid'] for r in records})} "
          f"complexes (multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    print(f"[hie] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
