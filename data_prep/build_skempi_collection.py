#!/usr/bin/env python3
"""Integrate SKEMPI 2.0 into the unified epistasis-DB collection (cache/ddg_sources_labels via
build_ddg_collection). Emits SINGLE + MULTI mutation records in the unified schema with an `interaction`
tag from Hold_out_type (AB/AG->abag, Pr/PI->ppi, TCR/pMHC->tcr_pmhc, blank->ppi). Reuses the already-
built SKEMPI graphs (cache/skempi/graphs) + mpnn_struct + if_logits (main cache); those are SYMLINKED
into cache/ddg_sources/{graphs,mpnn_struct,if_logits} so every collection cid resolves in one place.

ddG = RT*ln(Aff_mut/Aff_wt), RT = R_kcal*Temperature (same as build_skempi_graphs). Mutations mapped
onto graph nodes via the extra residue_map (auth (num,icode) -> label_seq) + WT-identity check.

  srun -p cpu -c 4 --mem=16G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_skempi_collection.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_skempi_graphs import R_KCAL, load_rows, parse_float, parse_mut, parse_temperature
from data_prep.build_skempi_multi_labels import _auth2ls

OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "skempi.json"
INTER = {"AB/AG": "abag", "AB/AG,Pr/PI": "abag", "Pr/PI": "ppi", "TCR/pMHC": "tcr_pmhc", "": "ppi"}


def hold_out_col(csv_path):
    with open(csv_path, newline="") as f:
        hdr = next(csv.reader(f, delimiter=";"))
    return hdr.index("Hold_out_type")


def symlink(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        pass


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_MPNN_DIR, D.SRC_IF_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    rows_by_cid = load_rows()
    records = []
    stat = Counter()
    per_cid = Counter()
    used_cids = set()
    for cid in sorted(rows_by_cid):
        gp = C.skempi_graph_path(cid)
        if not (gp.exists() and C.if_logits_path(cid).exists() and C.mpnn_struct_path(cid).exists()):
            stat["skip_no_graph_or_feats"] += 1
            continue
        a2l = _auth2ls(cid)
        if a2l is None:
            stat["skip_no_extra"] += 1
            continue
        g = torch.load(gp, map_location="cpu", weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i for i in range(int(g["num_nodes"]))}
        node_aa = list(g["node_aa"])
        for row in rows_by_cid[cid]:
            cleaned = (row.get("Mutation(s)_cleaned") or "").strip()
            toks = [t for t in cleaned.split(",") if t]
            if not toks:
                continue
            parsed = [parse_mut(t) for t in toks]
            if any(p is None for p in parsed):
                stat["drop_bad_tok"] += 1
                continue
            muts = []
            ok = True
            for (wt, chain, pos, icode, mut) in parsed:
                ls = a2l.get(chain, {}).get((pos, icode or ""))
                node = node_of.get((chain, ls)) if ls is not None else None
                if node is None:
                    ok = False; stat["drop_unmapped"] += 1; break
                if node_aa[node] != wt:
                    ok = False; stat["drop_wt_mismatch"] += 1; break
                mi = C.aa_to_idx(mut)
                if mi >= C.N_TARGETS or mut == wt:
                    ok = False; stat["drop_bad_target"] += 1; break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mut})
            if not ok:
                continue
            if len({m["node_idx"] for m in muts}) != len(muts):
                stat["drop_dup_pos"] += 1
                continue
            wt_kd = parse_float(row.get("Affinity_wt_parsed"))
            mut_kd = parse_float(row.get("Affinity_mut_parsed"))
            if wt_kd is None or mut_kd is None:
                stat["drop_no_aff"] += 1
                continue
            tempK = parse_temperature(row.get("Temperature"))
            ddg = (R_KCAL * tempK) * math.log(mut_kd / wt_kd)
            interaction = INTER.get((row.get("Hold_out_type") or "").strip(), "ppi")
            records.append({"cid": cid, "ab": "SKEMPI_" + cid, "src": "skempi",
                            "interaction": interaction, "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": cid.split("_", 1)[-1],
                            "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                            "ddg_exp": float(ddg),
                            "assay_method": (row.get("Method") or "").strip() or "unknown",
                            "label_unit": "Kd [M]", "temperature_K": float(tempK),
                            "raw_value": float(mut_kd), "raw_ref": float(wt_kd), "muts": muts})
            per_cid[cid] += 1
            used_cids.add(cid)
            stat["kept"] += 1

    # symlink graph/mpnn/if for labeled cids into the SRC dirs (uniform resolution)
    for cid in used_cids:
        symlink(C.skempi_graph_path(cid), D.src_graph_path(cid))
        symlink(C.mpnn_struct_path(cid), D.src_mpnn_path(cid))
        symlink(C.if_logits_path(cid), D.src_if_path(cid))

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len(per_cid),
        "by_interaction": dict(Counter(r["interaction"] for r in records)),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2), "stats": dict(stat)}}))
    print(f"[skempi] kept {len(records)} records over {len(per_cid)} complexes "
          f"(single {sum(1 for r in records if r['n_mut']==1)} + multi {sum(1 for r in records if r['n_mut']>=2)})",
          flush=True)
    print(f"[skempi] by interaction: {dict(Counter(r['interaction'] for r in records))}", flush=True)
    print(f"[skempi] stats: {dict(stat)}", flush=True)
    print(f"[skempi] symlinked {len(used_cids)} cids' graph/mpnn/if into SRC dirs", flush=True)
    print(f"[skempi] wrote {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
