#!/usr/bin/env python3
"""Build cache/skempi/graphs_reg/<cid>.pt: a continuous-ΔΔG, DMS-leak-free SKEMPI TRAIN cache so
the distribution/reg head can be fine-tuned on SKEMPI (train_source=skempi + cont label_mode).

Source of truth = cache/skempi/metaval_labels.json (the FULL leak-free SKEMPI meta-val pool, which
now carries a continuous `ddg` per (cid, node_idx, aa_idx) — built by build_skempi_metaval.py). For
each cid we copy cache/skempi/graphs/<cid>.pt VERBATIM (nodes/edges/pos/ESM-alignment identical) and
replace ONLY y[N,20] (= continuous ΔΔG at the labeled cells) and mask (1 where ddg is present). Same
schema as cache/graphs_reg (continuous y baked in) so GraphDataset loads it with reg_target=False and
attach_esm(source="skempi") aligns to SKEMPI_ESM_NODE_CACHE.

cids = the metaval (leak-free) manifest -> the SKEMPI TRAIN set is leak-free by construction, so DMS
stays full at val/selection time.

  srun -p cpu -c 4 --mem=16G -t 30 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m data_prep.build_skempi_reg_labels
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


def main() -> int:
    pool = json.loads(C.SKEMPI_METAVAL_LABELS.read_text())["labels"]   # full leak-free pool (continuous ddg)
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for e in pool:
        by_cid[e["cid"]].append(e)

    out_dir = C.SKEMPI_REG_GRAPH_CACHE
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ok = n_cells = n_skip_noddg = 0
    skipped_cids = []
    for cid, labs in by_cid.items():
        gp = C.skempi_graph_path(cid)
        if not gp.exists():
            skipped_cids.append(cid)
            continue
        d = torch.load(gp, map_location="cpu", weights_only=False)
        n = int(d["num_nodes"])
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        for e in labs:
            ddg = e.get("ddg")
            if ddg is None:
                n_skip_noddg += 1
                continue
            ni, aa = int(e["node_idx"]), int(e["aa_idx"])
            if 0 <= ni < n and 0 <= aa < C.N_TARGETS:
                y[ni, aa] = float(ddg)
                mask[ni, aa] = 1.0
        if mask.sum() == 0:
            skipped_cids.append(cid)
            continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)            # float32 [N,20] continuous ΔΔG
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        out["label_source"] = "skempi_reg"
        torch.save(out, out_dir / f"{cid}.pt")
        n_ok += 1
        n_cells += int(mask.sum())
    print(f"[skempi-reg] wrote {n_ok}/{len(by_cid)} leak-free SKEMPI graphs -> {out_dir} | "
          f"{n_cells} continuous-ΔΔG cells; {n_skip_noddg} cells skipped (ddg=null); "
          f"{len(skipped_cids)} cids skipped (no graph / no labeled cell)", flush=True)
    if skipped_cids:
        print(f"[skempi-reg] skipped cids (e.g.): {sorted(skipped_cids)[:8]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
