#!/usr/bin/env python3
"""Build SKEMPI v2 MULTI-point ΔΔG variant labels for the epistasis head (train-only auxiliary).

Single-point SKEMPI mutations are already the base model's labels (build_skempi_graphs.py); here we
emit ONLY MULTI-point (n_mut>=2) variants — the epistasis signal — in the SAME schema as
cache/epistasis_labels.json so they pool directly (Step 3). Mutations are mapped onto the
ALREADY-BUILT SKEMPI graph nodes (cache/skempi/graphs/<cid>.pt) using the residue_map
(auth (num,icode) -> label_seq) in cache/skempi/extra/<cid>.json, then (chain,label_seq) -> node.
WT-identity, dup-position, and X/self-mutation checks mirror the single-point builder. Experimental
ΔΔG = RT*ln(Aff_mut/Aff_wt), RT = R_kcal*Temperature — SAME sign convention as the antibody sources
(higher ΔΔG = weaker binding). Only complexes with BOTH a built graph AND an IF-logit cache are kept
(the frozen backbone needs the graph for the additive baseline A and the IF logits for head features);
complexes that are MULTI-only have no built graph (build_skempi_graphs drops n_lab==0) and are skipped.

Output: cache/skempi_multi_labels.json  {"labels":[...], "meta":{...}}. CPU-only.

  srun -p cpu -c 4 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_skempi_multi_labels.py
"""
from __future__ import annotations
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_skempi_graphs import (R_KCAL, load_rows, parse_float, parse_mut,
                                           parse_temperature)

OUT = C.CACHE_DIR / "skempi_multi_labels.json"


def _auth2ls(cid: str):
    """{chain: {(auth_num, auth_icode): label_seq}} from the extra residue_map JSON, or None."""
    p = C.SKEMPI_EXTRA_DIR / f"{cid}.json"
    if not p.exists():
        return None
    rm = json.loads(p.read_text()).get("residue_map", {})
    out = {}
    for ch, rows in rm.items():
        out[ch] = {(int(auth_num), auth_icode or ""): int(ls)
                   for ls, auth_num, auth_icode, _resname in rows}
    return out


def build_records():
    rows_by_cid = load_rows()
    labels = []
    stat = Counter()
    per_cid = Counter()
    for cid in sorted(rows_by_cid):
        if not C.skempi_graph_path(cid).exists():
            stat["skip_no_graph"] += 1
            continue
        if not C.if_logits_path(cid).exists():
            stat["skip_no_if"] += 1
            continue
        a2l = _auth2ls(cid)
        if a2l is None:
            stat["skip_no_extra"] += 1
            continue
        g = torch.load(C.skempi_graph_path(cid), map_location="cpu", weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = list(g["node_aa"])
        for row in rows_by_cid[cid]:
            cleaned = (row.get("Mutation(s)_cleaned") or "").strip()
            toks = [t for t in cleaned.split(",") if t]
            if len(toks) < 2:                         # MULTI-point only (singles already labeled)
                continue
            stat["multi_rows"] += 1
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
            rt = R_KCAL * parse_temperature(row.get("Temperature"))
            ddg = rt * math.log(mut_kd / wt_kd)
            labels.append({"cid": cid, "ab": "SKEMPI_" + cid, "src": "skempi_multi",
                           "n_mut": len(muts), "binding": 1, "ddg_exp": float(ddg),
                           "muts": muts})
            per_cid[cid] += 1
            stat["kept"] += 1
    return labels, stat, per_cid


def main() -> int:
    labels, stat, per_cid = build_records()
    meta = {"n_labels": len(labels), "n_complexes": len(per_cid),
            "by_nmut": dict(sorted(Counter(v["n_mut"] for v in labels).items())),
            "stats": dict(stat)}
    OUT.write_text(json.dumps({"labels": labels, "meta": meta}))
    print(f"[skempi-multi] kept {len(labels)} multi-point variants over {len(per_cid)} complexes", flush=True)
    print(f"[skempi-multi] by n_mut: {meta['by_nmut']}", flush=True)
    print(f"[skempi-multi] stats: {dict(stat)}", flush=True)
    print(f"[skempi-multi] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
