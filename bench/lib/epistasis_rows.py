#!/usr/bin/env python3
"""Turn the experimental epistasis label cache (cache/epistasis_labels.json) into per-complex
multi-mutation combo lists that BA-DDG / Prompt-DDG can score directly.

The label cache addresses mutations by DMS-graph node (node_idx). External structure models address
by (chain, label_seq), so here we convert each mutation node_idx -> (chain, label_seq) via the SAME
DMS graph the labels were built from (data_prep.build_epistasis_labels uses C.dms_graph_path), so the
key matches the seq_map that parse_biopython_structure(resolve_pdb(cid)) produces.

Only the THREE experimental eval sources are emitted (never the SKEMPI / synthetic-multimut train-only
auxiliaries): adali_landscape, multi (DMS multi-mutation), design (de-novo CDR designs).

  combo = {"combo_id","cid","ab","src","n_mut","binding","ddg_exp",
           "muts":[{"chain","label_seq","node_idx","aa_idx","wt_idx","mt_aa"}, ...]}

Env-safe: imports only torch + config (present in every scoring env).
"""
from __future__ import annotations

import json
from functools import lru_cache

import torch

import config as C

EVAL_SRC = ("adali_landscape", "multi", "design")
DEFAULT_PATH = C.CACHE_DIR / "epistasis_labels.json"


@lru_cache(maxsize=None)
def _dms_graph(cid):
    return torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)


def build_epistasis_combos(epi_path=None, srcs=EVAL_SRC):
    """Return {cid: [combo, ...]} for the requested experimental eval sources.

    Skips any variant whose mutation node_idx does not resolve to a graph node whose WT matches
    (defensive; the validated cache maps cleanly) and any combo where two muts land on one residue."""
    path = str(epi_path) if epi_path else str(DEFAULT_PATH)
    rows = json.loads(open(path).read())["train_val"]
    srcs = set(srcs)
    by_cid = {}
    counters = {}
    n_drop = 0
    for r in rows:
        src = r.get("src")
        if src not in srcs:
            continue
        cid = r["cid"]
        g = _dms_graph(cid)
        nchain, nls, naa = g["node_chain"], g["node_label_seq"], list(g["node_aa"])
        N = int(g["num_nodes"])
        muts = []
        ok = True
        for m in r["muts"]:
            ni = int(m["node_idx"])
            if not (0 <= ni < N) or naa[ni] != C.AA_ORDER[int(m["wt_idx"])]:
                ok = False
                break
            muts.append({"chain": str(nchain[ni]), "label_seq": int(nls[ni]),
                         "node_idx": ni, "aa_idx": int(m["aa_idx"]),
                         "wt_idx": int(m["wt_idx"]), "mt_aa": m["mt_aa"]})
        if not ok or len({(mm["chain"], mm["label_seq"]) for mm in muts}) != len(muts):
            n_drop += 1
            continue
        k = counters.get(cid, 0)
        counters[cid] = k + 1
        by_cid.setdefault(cid, []).append(
            {"combo_id": f"{cid}#{src}#{k}", "cid": cid, "ab": r.get("ab", "?"), "src": src,
             "n_mut": int(r["n_mut"]), "binding": int(r.get("binding", 1)),
             "ddg_exp": float(r["ddg_exp"]), "muts": muts})
    return by_cid, n_drop
