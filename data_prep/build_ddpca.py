#!/usr/bin/env python3
"""Build Lehner-lab ddPCA/bindingPCA double-mutant BINDING landscapes (Faure et al. Nature 2022,
doubledeepms) into the source pipeline: GRB2-SH3 : GAB2 peptide (2VWF) and PSD95-PDZ3 : CRIPT peptide
(1BE9). Real per-DOUBLE BindingPCA phenotype (NOT the additive MoCHI ddG) -> genuine pairwise epistasis.

Input : cache/ddg_sources_raw/ddpca/*_bindingPCA_*_fitness_replicates.RData (extracted from the
        doubledeepms Dropbox Data.zip). Objects: all_variants (aa_seq, Nham_aa, WT, STOP, indel,
        fitness, sigma), wildtype (WT aa_seq). Mutations recovered by diffing aa_seq vs WT.
Label : label_kind=enrichment. DiMSum fitness (WT=0, higher=stronger binding) -> ddG = -RT*fitness.
Struct: 2VWF (A=GRB2 SH3C, B=GAB2) / 1BE9 (A=PDZ3, B=CRIPT). Domain = side 0, peptide = side 1.
Output: cache/ddg_sources/{graphs,mpnn_struct,extra}/{grb2_2vwf_A_B,psd95_1be9_A_B}.pt ; labels/ddpca.json.

  srun -p cpu -c 4 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ddpca.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import gemmi
import pyreadr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct
from data_prep.dms_mapping import _aligner, map_query_to_target

DDPCA = D.RAW_DIR / "ddpca"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "ddpca.json"
# (rdata, pdb, domain_chain, peptide_chain, antigen, cid)
SYSTEMS = [
    ("JD_GRB2_epPCA_bindingPCA_dimsum128_fitness_replicates.RData", "2VWF", "A", "B",
     "GAB2_peptide", "grb2_2vwf_A_B"),
    ("JD_PDZ_NM2_bindingPCA_dimsum128_filtered_fitness_replicates.RData", "1BE9", "A", "B",
     "CRIPT_peptide", "psd95_1be9_A_B"),
]


def build_system(rdata, pdbid, dom_ch, pep_ch, antigen, cid):
    r = pyreadr.read_r(str(DDPCA / rdata))
    av = r["all_variants"]; wt = r["wildtype"]
    wt_seq = str(wt["aa_seq"].iloc[0]).rstrip("*")
    pdbp = D.RAW_PDB_DIR / f"{pdbid}.pdb"

    # force all domain-chain residues as nodes; peptide chain = antigen side
    m = gemmi.read_structure(str(pdbp))[0]
    mut_auth = {(dom_ch, r0["auth_num"], r0["auth_icode"]) for r0 in collect_chain(m, dom_ch)}
    side_of = {dom_ch: 0, pep_ch: 1}
    res = build_graph_and_struct(pdbp, side_of, mut_auth, cid)
    if res["status"] != "ok":
        print(f"[ddpca] {cid}: graph {res['status']}", flush=True); return []
    torch.save(res["graph"], D.src_graph_path(cid))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(cid))
    D.src_extra_path(cid).write_text(json.dumps(
        {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    graph, node_of = res["graph"], res["node_of"]
    nodes = sorted(((graph["node_label_seq"][i], graph["node_aa"][i])
                    for i in range(graph["num_nodes"]) if graph["node_chain"][i] == dom_ch),
                   key=lambda x: x[0])
    dseq = "".join(a for _, a in nodes); dls = [x for x, _ in nodes]
    _, qmap = map_query_to_target(_aligner(), dseq, wt_seq)     # wt_pos(0-based) -> dom_seq_idx
    pos2node = {qi: node_of.get((dom_ch, dls[ti])) for qi, ti in qmap.items() if 0 <= ti < len(dls)}
    print(f"[ddpca] {cid}: WT len {len(wt_seq)}; aligned {sum(1 for v in pos2node.values() if v is not None)}"
          f"/{len(wt_seq)} to chain {dom_ch}", flush=True)

    RT = C.RT
    records = []
    stat = Counter()
    for _, row in av.iterrows():
        try:
            nham = int(row["Nham_aa"])
        except Exception:
            continue
        if nham < 1 or nham > 2:
            stat["skip_order"] += 1; continue
        if str(row.get("WT")) == "True" or bool(row.get("STOP")) or bool(row.get("indel")):
            stat["skip_wt_stop_indel"] += 1; continue
        seq = str(row["aa_seq"]).rstrip("*")
        if len(seq) != len(wt_seq):
            stat["len_mismatch"] += 1; continue
        try:
            fit = float(row["fitness"])
        except Exception:
            stat["no_fit"] += 1; continue
        if fit != fit:
            stat["no_fit"] += 1; continue
        muts = []
        ok = True
        for i, (a, b) in enumerate(zip(wt_seq, seq)):
            if a == b:
                continue
            node = pos2node.get(i)
            mi = C.aa_to_idx(b)
            if node is None or mi >= C.N_TARGETS:
                ok = False; break
            muts.append({"node_idx": int(node), "aa_idx": int(mi),
                         "wt_idx": int(C.aa_to_idx(a)), "mt_aa": b})
        if not ok or len(muts) != nham:
            stat["drop_unmapped_or_count"] += 1; continue
        if len({mm["node_idx"] for mm in muts}) != len(muts):
            stat["dup_pos"] += 1; continue
        records.append({"cid": cid, "ab": cid.upper(), "src": "ddpca",
                        "interaction": "ppi", "label_kind": "enrichment",
                        "structure_source": "experimental", "antigen": antigen,
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(-RT * fit),
                        "assay_method": "BindingPCA (DiMSum fitness, Faure2022)",
                        "label_unit": "binding fitness (rel WT=0)", "temperature_K": None,
                        "raw_value": float(fit), "raw_ref": 0.0, "fitness_raw": float(fit), "muts": muts})
        stat["kept"] += 1
    print(f"[ddpca] {cid}: kept {stat['kept']} (multi {sum(1 for r in records if r['n_mut']>=2)}); "
          f"stats {dict(stat)}", flush=True)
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
    print(f"[ddpca] TOTAL {len(records)} (multi {sum(1 for r in records if r['n_mut']>=2)}) -> {OUT_LABELS}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
