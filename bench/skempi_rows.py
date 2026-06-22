#!/usr/bin/env python3
"""Canonical SKEMPI v2 antibody (AB/AG) single-point benchmark rows, DMS-leak-free.

Set = the repo's already-built AB/AG meta-val pool (cache/skempi/metaval_abag_labels.json):
SKEMPI complexes with Hold_out_type 'AB/AG', single-point mutations, EXCLUDING any complex
whose chain is >=40% seq-id to a DMS antigen (so it does not leak into our DMS-tuned model).
42 complexes, 643 single-point mutations.

Continuous ground-truth ddG is recomputed exactly like data_prep.build_skempi_graphs:
  ddG = R_KCAL * Temperature * ln(Aff_mut/Aff_wt), keyed (chain, label_seq, aa_idx), mean
over duplicate measurements. Higher = destabilizing (matches the convention used everywhere).

Output: bench/skempi/rows.csv  (cid, node_idx, aa_idx, chain, label_seq, wt_aa, mt_aa,
dms_class, exp_ddg, exp_status). exp_status=measured when a finite ddG exists.

  srun -p cpu -c 2 --mem=8g python -m bench.skempi_rows
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

import config as C
from data_prep.build_skempi_graphs import (R_KCAL, parse_float, parse_mut,
                                           parse_temperature, split_partners)

OUT = C.HERE / "bench" / "skempi" / "rows.csv"


def auth_index(cid: str):
    """{chain: {(auth_num, auth_icode): (label_seq, aa1)}} from the SKEMPI residue_map."""
    j = json.loads((C.SKEMPI_EXTRA_DIR / f"{cid}.json").read_text())
    idx = defaultdict(dict)
    for ch, rl in j["residue_map"].items():
        for label_seq, auth_num, icode, resname in rl:
            idx[ch][(int(auth_num), (icode or "").strip())] = (
                int(label_seq), C.THREE_TO_ONE.get(resname, "X"))
    return idx


def ddg_by_cell(cid: str, df_cid) -> dict:
    """{(chain, label_seq, aa_idx): mean ddG} for single-point mapped rows (build_skempi_graphs)."""
    idx = auth_index(cid)
    acc = defaultdict(list)
    for _, row in df_cid.iterrows():
        cleaned = (row.get("Mutation(s)_cleaned") or "").strip()
        toks = [t for t in cleaned.split(",") if t]
        if len(toks) != 1:                      # single-point only
            continue
        p = parse_mut(toks[0])
        if p is None:
            continue
        wt, chain, pos, icode, mut = p
        r = idx.get(chain, {}).get((pos, (icode or "").strip()))
        if r is None or r[1] != wt:
            continue
        ls = r[0]
        wt_kd = parse_float(row.get("Affinity_wt_parsed"))
        mut_kd = parse_float(row.get("Affinity_mut_parsed"))
        if wt_kd is None or mut_kd is None:
            continue
        aa_i = C.aa_to_idx(mut)
        if aa_i >= C.N_TARGETS or mut == wt:
            continue
        rt = R_KCAL * parse_temperature(row.get("Temperature"))
        acc[(chain, ls, aa_i)].append(rt * math.log(mut_kd / wt_kd))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def main() -> int:
    labels = json.loads(C.SKEMPI_METAVAL_ABAG_LABELS.read_text())["labels"]
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)
    df = pd.read_csv(C.SKEMPI_CSV, sep=";", dtype=str).fillna("")
    df["pdbid"] = df["#Pdb"].astype(str)

    rows = []
    for cid, labs in by_cid.items():
        g = torch.load(C.skempi_graph_path(cid), map_location="cpu", weights_only=False)
        nchain = list(g["node_chain"]); nls = [int(x) for x in g["node_label_seq"]]
        naa = list(g["node_aa"])
        cell = ddg_by_cell(cid, df[df["pdbid"] == cid])
        for e in labs:
            ni, aa = int(e["node_idx"]), int(e["aa_idx"])
            ch, ls, wt = nchain[ni], nls[ni], naa[ni]
            ddg = cell.get((ch, ls, aa))
            rows.append({
                "cid": cid, "node_idx": ni, "aa_idx": aa, "chain": ch, "label_seq": ls,
                "wt_aa": wt, "mt_aa": e["mt_aa"], "dms_class": int(e["dms_class"]),
                "exp_ddg": (float(ddg) if ddg is not None else float("nan")),
                "exp_status": ("measured" if ddg is not None else "no_ddg"),
            })
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    meas = out[out.exp_status == "measured"]
    print(f"[skempi-rows] {len(out)} labels, {out.cid.nunique()} complexes, "
          f"{len(meas)} with continuous ddG -> {OUT}")
    # sanity: dms_class 2 (destab) should have higher ddG than class 0 (stab)
    for c in (0, 1, 2):
        s = meas[meas.dms_class == c].exp_ddg
        if len(s):
            print(f"  class {c}: n={len(s)} mean ddG={s.mean():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
