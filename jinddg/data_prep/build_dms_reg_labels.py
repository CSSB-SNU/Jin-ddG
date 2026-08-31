#!/usr/bin/env python3
"""Build cache/dms_graphs_reg/<cid>.pt: a continuous-ΔΔG DMS TRAIN cache so the distribution/reg
head can be FINE-TUNED on DMS (train_source=dms + cont label_mode), under antigen-cluster CV.

For each DMS complex we copy cache/dms_graphs/<cid>.pt VERBATIM (nodes/edges/ESM-alignment identical
to the eval graph) and replace ONLY y[N,20] (= continuous DMS ΔΔG at the scanned cells) and mask
(1 where reg.json has a finite ddg). Same schema as cache/graphs_reg (continuous y baked in) so
GraphDataset loads it with reg_target=False and attach_esm(dms=True) aligns to esm_node_dms cache.
DMS = the held-out eval set, so train_source=dms is ONLY ever used inside a CV fold (train on the
non-held-out folds, select+eval on the held-out fold) -- never train+test the same DMS.

  srun -p cpu -c 4 --mem=16G -t 20 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m jinddg.data_prep.build_dms_reg_labels
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C


def main() -> int:
    labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = labs["labels"] if isinstance(labs, dict) else labs
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for e in labs:
        by_cid[e["cid"]].append(e)

    out_dir = C.DMS_REG_GRAPH_CACHE
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ok = n_cells = n_oob = 0
    skipped = []
    for cid, es in by_cid.items():
        gp = C.dms_graph_path(cid)
        if not gp.exists():
            skipped.append(cid)
            continue
        d = torch.load(gp, map_location="cpu", weights_only=False)
        n = int(d["num_nodes"])
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        mask = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        for e in es:
            ddg = e.get("ddg")
            if ddg is None:
                continue
            ni, aa = int(e["node_idx"]), int(e["aa_idx"])
            if 0 <= ni < n and 0 <= aa < C.N_TARGETS:
                y[ni, aa] = float(ddg); mask[ni, aa] = 1.0
            else:
                n_oob += 1
        if mask.sum() == 0:
            skipped.append(cid)
            continue
        out = dict(d)
        out["y"] = torch.from_numpy(y)
        out["mask"] = torch.from_numpy(mask)
        out["label_version"] = 2
        out["label_source"] = "dms_reg"
        torch.save(out, out_dir / f"{cid}.pt")
        n_ok += 1
        n_cells += int(mask.sum())
    print(f"[dms-reg] wrote {n_ok}/{len(by_cid)} DMS graphs -> {out_dir} | {n_cells} continuous-ΔΔG "
          f"cells; {n_oob} out-of-range skipped; {len(skipped)} cids skipped (no graph / no cell)",
          flush=True)
    if skipped:
        print(f"[dms-reg] skipped: {sorted(skipped)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
