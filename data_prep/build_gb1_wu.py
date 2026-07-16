#!/usr/bin/env python3
"""Build GB1 four-site combinatorial landscape (Wu, Dai, Olson, Sun 2016) — higher-order (triples,
quads) binding epistasis at GB1 positions 39,40,41,54 (WT combo 'VDGV') binding IgG-Fc. Complements
GB1-Olson (doubles-only) with |M|=3,4. Reuses the existing gb1_1fcc_C_AB graph/struct/IF.

Input : cache/ddg_sources_raw/ProteinGFourMutants/result/Mutfit  (cols mut,HD,Input,IGG10,IGG20,IGG90,
        ...,I20fit). I20fit = fitness at medium IgG, relative to WT (VDGV -> 1). ddG = -RT*ln(I20fit).
Struct: reuse gb1_1fcc_C_AB (1FCC chain C GB1 + Fc); positions 39/40/41/54 mapped via WT-seq alignment.
Output: cache/ddg_sources/labels/gb1_wu.json  (cid = gb1_1fcc_C_AB, src = gb1_wu).

  srun -p cpu -c 4 --mem=16G -t 20 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_gb1_wu.py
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
from data_prep.dms_mapping import _aligner, map_query_to_target

MUTFIT = D.RAW_DIR / "ProteinGFourMutants" / "result" / "Mutfit"
SMUT = D.RAW_DIR / "ProteinGFourMutants" / "doc" / "SMutList"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "gb1_wu.json"
CID = "gb1_1fcc_C_AB"
POS4 = [39, 40, 41, 54]          # GB1 positions of the 4-letter combo
WT4 = "VDGV"
_M = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def main() -> int:
    if not D.src_graph_path(CID).exists():
        print(f"[gb1_wu] graph {CID} missing -- run build_gb1.py first", flush=True); return 1
    g = torch.load(D.src_graph_path(CID), map_location="cpu", weights_only=False)
    node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i for i in range(g["num_nodes"])}
    c_nodes = sorted(((g["node_label_seq"][i], g["node_aa"][i])
                      for i in range(g["num_nodes"]) if g["node_chain"][i] == "C"), key=lambda x: x[0])
    c_seq = "".join(a for _, a in c_nodes); c_ls = [ls for ls, _ in c_nodes]

    # recover GB1 WT seq from Olson SMutList to align positions -> chain C
    wt_by_pos = {}
    for r in csv.DictReader(open(SMUT), delimiter="\t"):
        m = _M.match(r["Mut"].strip())
        if m:
            wt_by_pos[int(m.group(2))] = m.group(1)
    maxpos = max(wt_by_pos)
    query = "".join(wt_by_pos.get(i, "X") for i in range(1, maxpos + 1))
    _, qmap = map_query_to_target(_aligner(), c_seq, query)
    pos2node = {}
    for qi, ti in qmap.items():
        if 0 <= ti < len(c_ls):
            node = node_of.get(("C", c_ls[ti]))
            if node is not None:
                pos2node[qi + 1] = node
    # DERIVE the 4 combo positions in the recovered (Olson) WT numbering: 'VDG' is consecutive; the
    # 4th (V) is 15 apart (Wu positions 39,40,41,54 -> gaps 0,1,2,15). Anchor to the WT seq, verify AAs.
    i = query.find(WT4[:3])
    if i < 0:
        print(f"[gb1_wu] 'VDG' anchor not found in WT seq", flush=True); return 1
    pos4 = [i + 1, i + 2, i + 3, i + 1 + (54 - 39)]     # 1-based Olson positions
    for p, wt in zip(pos4, WT4):
        if wt_by_pos.get(p) != wt:
            print(f"[gb1_wu] ABORT pos {p}: WT-seq {wt_by_pos.get(p)} != combo WT {wt}", flush=True); return 1
    if any(p not in pos2node for p in pos4):
        print(f"[gb1_wu] not all 4 positions mapped: {[p for p in pos4 if p in pos2node]}", flush=True); return 1
    print(f"[gb1_wu] combo positions (Olson numbering) -> {pos4} (WT {WT4})", flush=True)
    globals()["POS4"] = pos4

    RT = C.RT
    records = []
    stat = Counter()
    for r in csv.DictReader(open(MUTFIT), delimiter="\t"):
        combo = r["mut"].strip()
        if len(combo) != 4 or set(combo) - set("ACDEFGHIKLMNPQRSTVWY"):
            stat["bad_combo"] += 1; continue
        try:
            fit = float(r["I20fit"])
        except Exception:
            stat["na_fit"] += 1; continue
        if fit <= 0:
            stat["nonbinder_or_zero"] += 1; continue        # non-binder / uncomputable ddG
        muts = []
        for p, wt, mt in zip(POS4, WT4, combo):
            if mt == wt:
                continue
            mi = C.aa_to_idx(mt)
            if mi >= C.N_TARGETS:
                muts = None; break
            muts.append({"node_idx": int(pos2node[p]), "aa_idx": int(mi),
                         "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt})
        if not muts:
            stat["wt_or_bad"] += 1; continue
        records.append({"cid": CID, "ab": "GB1_Wu4", "src": "gb1_wu",
                        "interaction": "ppi", "label_kind": "enrichment",
                        "structure_source": "experimental", "antigen": "IgG_Fc",
                        "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                        "ddg_exp": float(-RT * math.log(fit)),
                        "assay_method": "mRNA-display binding enrichment (Wu2016, 4-site)",
                        "label_unit": "binding fitness (I20fit, rel WT)", "temperature_K": None,
                        "raw_value": float(fit), "raw_ref": 1.0, "score_raw": float(fit), "muts": muts})
        stat["kept"] += 1

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat)}}))
    print(f"[gb1_wu] kept {len(records)} (multi {sum(1 for r in records if r['n_mut']>=2)}); "
          f"by n_mut {dict(sorted(Counter(r['n_mut'] for r in records).items()))}; stats {dict(stat)}", flush=True)
    print(f"[gb1_wu] wrote {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
