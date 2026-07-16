#!/usr/bin/env python3
"""Build FLAb antibody single-mutant affinity scans (Warszawski 2019 D44.1/lysozyme; Koenig 2017
G6.31/VEGF) into the source pipeline. Adds antibody-antigen SINGLE-mut diversity (2 new antigens with
experimental structures). Labels are display-enrichment-derived apparent Kd (label_kind=apparent_kd,
proxy). Variants are given as full VH/VL sequences -> consensus WT per column, diff -> mutations,
BLOSUM-align WT VH/VL to structure chains.

  srun -p cpu -c 4 --mem=16G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_flab.py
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
from data_prep.dms_mapping import _aligner, map_query_to_target

BIND = D.RAW_DIR / "FLAb" / "data" / "binding"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "flab.json"
LN10_RT = C.RT * math.log(10)
# system: (csv, pdb, heavy_chain, light_chain, ag_chains, pkd_col, antigen, cid)
SYSTEMS = [
    ("warszawski2019_d44_Kd.csv", "1MLC", "B", "A", ["E"], "-log10 (KD (M) )", "lysozyme", "flab_d44_1mlc"),
    ("koenig2017mutational_kd_g6.csv", "2FJG", "H", "L", ["V"], "-log( KD (M) )", "VEGF", "flab_g6_2fjg"),
]


def consensus(seqs):
    L = len(seqs[0])
    if any(len(s) != L for s in seqs):
        return None
    return "".join(Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(L))


def align_pos2node(wt_seq, chain, node_of, graph):
    nodes = sorted(((graph["node_label_seq"][i], graph["node_aa"][i])
                    for i in range(graph["num_nodes"]) if graph["node_chain"][i] == chain),
                   key=lambda x: x[0])
    seq = "".join(a for _, a in nodes); ls = [x for x, _ in nodes]
    _, qmap = map_query_to_target(_aligner(), seq, wt_seq)
    return {qi: node_of.get((chain, ls[ti])) for qi, ti in qmap.items() if 0 <= ti < len(ls)}


def build_system(csv_name, pdbid, hch, lch, ag_chains, pkd_col, antigen, cid):
    csvp = BIND / csv_name
    pdbp = D.RAW_PDB_DIR / f"{pdbid}.pdb"
    if not csvp.exists() or not pdbp.exists():
        print(f"[flab] {cid}: missing csv/pdb", flush=True); return []
    rows = list(csv.DictReader(open(csvp)))
    heavies = [r["heavy"].strip() for r in rows if r.get("heavy")]
    lights = [r["light"].strip() for r in rows if r.get("light")]
    wt_h, wt_l = consensus(heavies), consensus(lights)
    if wt_h is None or wt_l is None:
        print(f"[flab] {cid}: variable-length seqs (indels) -> skip (needs alignment per variant)", flush=True)
        return []

    # force all Fab (H,L) residues as nodes so every scanned position maps
    m = gemmi.read_structure(str(pdbp))[0]
    mut_auth = set()
    for ch in (hch, lch):
        for r in collect_chain(m, ch):
            mut_auth.add((ch, r["auth_num"], r["auth_icode"]))
    side_of = {hch: 0, lch: 0}
    side_of.update({c: 1 for c in ag_chains})
    res = build_graph_and_struct(pdbp, side_of, mut_auth, cid)
    if res["status"] != "ok":
        print(f"[flab] {cid}: graph {res['status']}", flush=True); return []
    torch.save(res["graph"], D.src_graph_path(cid))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(cid))
    D.src_extra_path(cid).write_text(json.dumps(
        {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    p2n_h = align_pos2node(wt_h, hch, res["node_of"], res["graph"])
    p2n_l = align_pos2node(wt_l, lch, res["node_of"], res["graph"])

    # WT reference pKd = variant equal to consensus (0 mut); else median of the closest set
    def pkd(r):
        try:
            return float(r[pkd_col])
        except Exception:
            return None
    ref = None
    for r in rows:
        if r["heavy"].strip() == wt_h and r["light"].strip() == wt_l:
            ref = pkd(r); break
    if ref is None:
        vals = [pkd(r) for r in rows if pkd(r) is not None]
        ref = sorted(vals)[len(vals)//2] if vals else None
        print(f"[flab] {cid}: no exact-WT row; ref=median pKd={ref}", flush=True)

    records = []
    stat = Counter()
    for r in rows:
        pk = pkd(r)
        if pk is None or ref is None:
            stat["no_pkd"] += 1; continue
        muts = []
        ok = True
        for seq, wt, p2n, ch in ((r["heavy"].strip(), wt_h, p2n_h, hch),
                                 (r["light"].strip(), wt_l, p2n_l, lch)):
            if len(seq) != len(wt):
                ok = False; break
            for i, (a, b) in enumerate(zip(wt, seq)):
                if a == b:
                    continue
                node = p2n.get(i)
                mi = C.aa_to_idx(b)
                if node is None or mi >= C.N_TARGETS:
                    ok = False; break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(a)), "mt_aa": b})
            if not ok:
                break
        if not ok:
            stat["drop_unmapped_or_indel"] += 1; continue
        if not muts:
            stat["wt_row"] += 1; continue
        if len({mm["node_idx"] for mm in muts}) != len(muts):
            stat["dup_pos"] += 1; continue
        assay = "yeast-display sort-seq (Warszawski2019 D44.1)" if "d44" in cid \
            else "phage-display enrichment (Koenig2017 G6.31)"
        records.append({"cid": cid, "ab": cid.upper(), "src": "flab",
                        "interaction": "abag", "label_kind": "apparent_kd",
                        "structure_source": "experimental", "antigen": antigen,
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(-LN10_RT * (pk - ref)),
                        "assay_method": assay, "label_unit": "-log10(Kd) [M] (pKd)",
                        "temperature_K": None, "raw_value": float(pk), "raw_ref": float(ref),
                        "pkd": float(pk), "muts": muts})
        stat["kept"] += 1
    print(f"[flab] {cid}: kept {stat['kept']} (multi {sum(1 for r in records if r['n_mut']>=2)}) "
          f"ref_pKd={ref}; stats {dict(stat)}", flush=True)
    return records


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    records = []
    for args in SYSTEMS:
        records += build_system(*args)
    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_cid": dict(Counter(r["cid"] for r in records)),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items()))}}))
    print(f"[flab] TOTAL {len(records)} records -> {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
