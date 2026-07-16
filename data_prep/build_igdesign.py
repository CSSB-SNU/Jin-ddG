#!/usr/bin/env python3
"""Build IgDesign (AbSci; Shanehsazzadeh 2023) numeric SPR rows into the collection. Each system CSV has
a "Positive Control" row = the reference therapeutic antibody (HCDR1/2/3 seqs + measured KD nM) plus
generated designs that redesign HCDR3 (or HCDR123). Binder designs carry a measured KD (nM). A design
that keeps EVERY HCDR at the SAME LENGTH as the positive control is a (high-order) set of point
substitutions placed on the parent complex heavy-chain CDR residues -> real ΔΔG = RT*ln(KD_design/KD_PC).

Only systems with an EXPERIMENTAL parent Ab-antigen complex structure are built (user: experimental
structure required, else deferred). In-hand: Bimagrumab-ACVR2B (5NGV, chains H/L/A from the repo config).
The other 6 systems (Afasevikumab/Eculizumab/Osocimab/Spesolimab/Tezepelumab/Utomilumab; ~290 same-length
binder designs) were designed against PREDICTED structures and have no in-hand experimental co-crystal ->
deferred. CDR residues are located by EXACT substring match of the PC HCDR sequence in the heavy chain
(numbering-agnostic); design mutations mapped position-wise with WT-identity verification.

  srun -p cpu -c 8 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_igdesign.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct

IGDIR = D.RAW_DIR / "igdesign"
OUT = D.DDG_SOURCES_DIR / "labels" / "igdesign.json"
RT = C.RT
CDRS = ("HCDR1", "HCDR2", "HCDR3")

# systems with an EXPERIMENTAL parent complex (pdb, heavy, light, antigen chains). Extend as parents
# are confirmed for the deferred 6 systems.
SYSTEMS = [
    {"name": "Bimagrumab-ACVR2B", "pdb": IGDIR / "examples" / "5ngv.pdb",
     "heavy": "H", "light": "L", "antigen": ["A"], "antigen_name": "ACVR2B"},
]


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    records = []
    stat = Counter()
    for sysd in SYSTEMS:
        csvp = IGDIR / "data" / f"{sysd['name']}.csv"
        rows = list(csv.DictReader(open(csvp)))
        pc = next((r for r in rows if r["Method"] == "Positive Control"), None)
        if pc is None:
            stat["no_pc"] += 1
            continue
        try:
            kd_pc = float(pc["KD (nM)"])
        except Exception:
            stat["no_pc_kd"] += 1
            continue
        pc_cdr = {c: pc[c].strip() for c in CDRS}

        model = gemmi.read_structure(str(sysd["pdb"]))[0]
        hrl = collect_chain(model, sysd["heavy"])
        hseq = "".join(r["aa"] for r in hrl)
        # locate each PC HCDR by exact substring in the heavy chain
        starts = {}
        ok_sys = True
        for c in CDRS:
            i = hseq.find(pc_cdr[c])
            if i < 0:
                stat[f"{sysd['name']}_cdr_notfound_{c}"] += 1
                ok_sys = False
                break
            starts[c] = i
        if not ok_sys:
            continue

        # collect all candidate CDR residues (auth) to force as nodes
        cdr_res = {}                       # (cdr, offset) -> (label_seq, auth_num, auth_icode, wt_aa)
        for c in CDRS:
            for j in range(len(pc_cdr[c])):
                r = hrl[starts[c] + j]
                cdr_res[(c, j)] = (r["label_seq"], r["auth_num"], r["auth_icode"], r["aa"])
        mut_auth = {(sysd["heavy"], au, ic) for (_ls, au, ic, _aa) in cdr_res.values()}

        side_of = {sysd["heavy"]: 0, sysd["light"]: 0}
        side_of.update({a: 1 for a in sysd["antigen"]})
        cid = f"igdesign_{sysd['pdb'].stem.lower()}_{sysd['heavy']}{sysd['light']}_{''.join(sysd['antigen'])}"
        res = build_graph_and_struct(sysd["pdb"], side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"{sysd['name']}_graph_{res['status'][:10]}"] += 1
            continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        node_of, node_aa = res["node_of"], res["node_aa"]

        kept_cid = 0
        for r in rows:
            if r["Method"] == "Positive Control":
                continue
            kd = r.get("KD (nM)", "").strip()
            if kd in ("", "nan"):
                continue                                   # non-binder / no numeric SPR
            try:
                kd = float(kd)
            except Exception:
                stat["bad_kd"] += 1
                continue
            if kd <= 0:
                stat["bad_kd"] += 1
                continue
            # same-length check + position-wise diff
            muts = []
            same_len = True
            for c in CDRS:
                v = r[c].strip()
                if len(v) != len(pc_cdr[c]):
                    same_len = False
                    break
                for j, (a, b) in enumerate(zip(v, pc_cdr[c])):
                    if a != b:
                        ls, au, ic, wt = cdr_res[(c, j)]
                        node = node_of.get((sysd["heavy"], ls))
                        mi = C.aa_to_idx(a)
                        if node is None or node_aa[node] != wt or mi >= C.N_TARGETS or a == wt:
                            same_len = False
                            break
                        muts.append({"node_idx": int(node), "aa_idx": int(mi),
                                     "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": a})
                if not same_len:
                    break
            if not same_len or not muts or len({m["node_idx"] for m in muts}) != len(muts):
                stat["skip_len_or_map"] += 1
                continue
            records.append({"cid": cid, "ab": f"IGDESIGN_{sysd['name']}", "src": "igdesign",
                            "interaction": "abag", "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": sysd["antigen_name"],
                            "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                            "epistasis_side": "antibody",
                            "ddg_exp": float(RT * math.log(kd / kd_pc)),
                            "assay_method": "SPR (IgDesign)", "label_unit": "Kd [nM]",
                            "temperature_K": None, "raw_value": float(kd), "raw_ref": float(kd_pc),
                            "muts": muts})
            stat["kept"] += 1
            kept_cid += 1
        print(f"[igdesign] {cid} ({sysd['name']}): {kept_cid} same-length binder designs "
              f"(PC KD={kd_pc}nM, HCDR starts={starts})", flush=True)

    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len({r["cid"] for r in records}),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat),
        "deferred_systems": ["Afasevikumab-IL17A", "Eculizumab-C5", "Osocimab-FXI", "Spesolimab-IL36R",
                             "Tezepelumab-TSLP", "Utomilumab-TNFRSF9",
                             "(no in-hand experimental parent complex; designed vs predicted structures)"]}}))
    print(f"[igdesign] kept {len(records)} over {len({r['cid'] for r in records})} complexes "
          f"(multi {sum(1 for r in records if r['n_mut']>=2)}); stats {dict(stat)}", flush=True)
    print(f"[igdesign] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
