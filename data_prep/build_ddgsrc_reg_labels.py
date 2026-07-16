#!/usr/bin/env python3
"""Build cache/ddgsrc_graphs_reg/<cid>.pt: the integrated-DB (ddg_sources) SINGLE-mutation TRAIN cache
for backbone single-mut fine-tuning (train_source=dms+ddgsrc + cont label_mode).

Mirror of build_dms_reg_labels.py, but:
  - structure copied VERBATIM from cache/ddg_sources/graphs/<cid>.pt (node order == the store's node_idx),
  - labels read from cache/ddg_sources_labels.json (records[], SINGLES only, n_mut==1),
  - TWO label channels per graph (mutually exclusive cells):
      * ddg-kind (label_kind=="ddg")         -> y[ni,aa]=ddg_exp, mask[ni,aa]=1   (distogram-CE path)
      * ranking-kind (apparent_kd/enrichment/proxy_ratio) -> y[ni,aa]=ddg_exp (RT-converted proxy),
        rank_mask[ni,aa]=1, binding[ni,aa]=record.binding, mask stays 0   (within-complex ranking path)
Sign convention ΔΔG>0 = weaker binding (same as DMS reg.json). label_kind is per-source (cids are
source-prefixed) so a cid is effectively one kind, but the two-channel logic is robust to mixing.

Drop rules: OOB (node_idx>=n or aa_idx>=20) cells skipped; a ranking-kind cid with < MIN_RANK ranking
cells is dropped entirely (within-complex ranking needs >=2 variants); a cid with no usable cell skipped.
Duplicate singles at the same (node_idx,aa_idx) are averaged (binding -> min = conservative non-binder).

  srun -p cpu -c 4 --mem=16G -t 20 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m data_prep.build_ddgsrc_reg_labels
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D

RANK_KINDS = {"apparent_kd", "enrichment", "proxy_ratio"}
MIN_RANK = 2                # within-complex ranking needs >=2 ranking cells per complex


def main() -> int:
    store = json.loads(D.DDG_LABELS_JSON.read_text())
    recs = store["records"] if isinstance(store, dict) else store
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if (r.get("n_mut") if r.get("n_mut") is not None else len(r.get("muts", []))) == 1:
            by_cid[r["cid"]].append(r)

    out_dir = C.DDGSRC_REG_GRAPH_CACHE
    out_dir.mkdir(parents=True, exist_ok=True)
    T = C.N_TARGETS
    n_ok = n_ddg_cells = n_rank_cells = n_oob = 0
    n_ddg_cid = n_rank_cid = 0
    skipped_nograph, skipped_empty, dropped_rank_small = [], [], []
    for cid, rs in by_cid.items():
        gp = D.src_graph_path(cid)
        if not gp.exists():
            skipped_nograph.append(cid)
            continue
        d = torch.load(gp, map_location="cpu", weights_only=False)
        n = int(d["num_nodes"])
        ddg_sum = np.zeros((n, T), dtype=np.float64); ddg_cnt = np.zeros((n, T), dtype=np.int32)
        rnk_sum = np.zeros((n, T), dtype=np.float64); rnk_cnt = np.zeros((n, T), dtype=np.int32)
        bind_min = np.ones((n, T), dtype=np.float32)
        for r in rs:
            m = r["muts"][0]
            ni, aa = int(m["node_idx"]), int(m["aa_idx"])
            if not (0 <= ni < n and 0 <= aa < T):
                n_oob += 1
                continue
            ddg = r.get("ddg_exp")
            if ddg is None:
                continue
            if r.get("label_kind") in RANK_KINDS:
                rnk_sum[ni, aa] += float(ddg); rnk_cnt[ni, aa] += 1
                bind_min[ni, aa] = min(bind_min[ni, aa], float(r.get("binding", 1)))
            else:                                                # ddg-kind (absolute)
                ddg_sum[ni, aa] += float(ddg); ddg_cnt[ni, aa] += 1

        y = np.zeros((n, T), dtype=np.float32)
        mask = np.zeros((n, T), dtype=np.float32)
        rank_mask = np.zeros((n, T), dtype=np.float32)
        binding = np.ones((n, T), dtype=np.float32)
        dm = ddg_cnt > 0
        y[dm] = (ddg_sum[dm] / ddg_cnt[dm]).astype(np.float32); mask[dm] = 1.0
        rm = (rnk_cnt > 0) & (~dm)                              # ddg cell wins if somehow both
        y[rm] = (rnk_sum[rm] / rnk_cnt[rm]).astype(np.float32); rank_mask[rm] = 1.0
        binding[rm] = bind_min[rm]

        if rank_mask.sum() and rank_mask.sum() < MIN_RANK:      # too few ranking cells -> drop that channel
            rank_mask[:] = 0.0
            if mask.sum() == 0:
                dropped_rank_small.append(cid)
                continue
        if mask.sum() == 0 and rank_mask.sum() == 0:
            skipped_empty.append(cid)
            continue

        out = dict(d)
        out["y"] = torch.from_numpy(y)
        out["mask"] = torch.from_numpy(mask)
        out["rank_mask"] = torch.from_numpy(rank_mask)
        out["binding"] = torch.from_numpy(binding)
        out["label_version"] = 2
        out["label_source"] = "ddgsrc_reg"
        out["label_kind"] = ("ranking" if rank_mask.sum() else "ddg")
        out["interaction"] = rs[0].get("interaction", "?")
        out["src"] = rs[0].get("src", "?")
        torch.save(out, out_dir / f"{cid}.pt")
        n_ok += 1
        n_ddg_cells += int(mask.sum()); n_rank_cells += int(rank_mask.sum())
        n_ddg_cid += int(mask.sum() > 0); n_rank_cid += int(rank_mask.sum() > 0)

    print(f"[ddgsrc-reg] wrote {n_ok}/{len(by_cid)} DB graphs -> {out_dir}", flush=True)
    print(f"[ddgsrc-reg] cells: ddg(CE)={n_ddg_cells} rank={n_rank_cells} | "
          f"cids: ddg={n_ddg_cid} ranking={n_rank_cid} | oob={n_oob}", flush=True)
    print(f"[ddgsrc-reg] skipped: no-graph={len(skipped_nograph)} empty={len(skipped_empty)} "
          f"rank<{MIN_RANK}={len(dropped_rank_small)}", flush=True)
    if skipped_nograph:
        print(f"[ddgsrc-reg] no-graph cids: {sorted(skipped_nograph)[:20]}", flush=True)
    if dropped_rank_small:
        print(f"[ddgsrc-reg] dropped (rank<{MIN_RANK}): {sorted(dropped_rank_small)[:40]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
