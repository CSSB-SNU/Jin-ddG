#!/usr/bin/env python3
"""Leak-free out-of-fold (OOF) ddG predictions for the in-house best model `esm_reg`.

esm_reg is evaluated by antigen-cluster 5-fold CV (configs/default.yaml). For a leak-free
benchmark number, each DMS complex must be scored by the fold checkpoint that held its
antigen cluster OUT of training. We reproduce the exact training partition
(train.group_kfold_by_cluster over cache/dms_antigen_cluster.json, with a `local:<cid>`
fallback -- identical to train.py's val-side antigen-cluster CV partition), then for each fold load
runs/esm_reg_cv_f{f}_*/best.pt once and score only that fold's held-out complexes.

The reg head emits [N,20,1]; predicted ddG = out.reshape(N,20)[node_idx, aa_idx]
(NO softmax, NO sign flip). Higher = more destabilizing (matches exp).

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    python -m bench.predict_esm_reg --out bench/per_model/esm_reg.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import json
from collections import defaultdict

import pandas as pd
import torch

import config as C
from dataset import attach_ab_plm, attach_atoms, attach_esm, collate, to_device
from egnn import build_model
from train import group_kfold_by_cluster


def fold_assignment(cids, k: int) -> dict:
    """cid -> fold 0..k-1, reproducing train.py's antigen-cluster grouped CV partition."""
    ag = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    cid2ag = {c: ag.get(c, f"local:{c}") for c in cids}
    return group_kfold_by_cluster(cid2ag, k)


def ckpt_for_fold(f: int) -> str:
    hits = sorted(glob.glob(f"runs/esm_reg_cv_f{f}_*/best.pt"))
    if not hits:
        raise FileNotFoundError(f"no checkpoint runs/esm_reg_cv_f{f}_*/best.pt")
    return hits[-1]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/per_model/esm_reg.csv")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    k = cfg.train.cv_folds
    mode = cfg.data.mutation_mode

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)
    cids = sorted(by_cid)
    folds = fold_assignment(cids, k)
    sizes = [sum(1 for v in folds.values() if v == i) for i in range(k)]
    print(f"[esm_reg] {len(cids)} cids, {k}-fold antigen-cluster CV (sizes {sizes})")

    only = os.environ.get("BENCH_ONLY_CID")          # timing pass: score one target only
    import time as _time
    _score_sec = 0.0                                 # inference-only (per-cid forward), excl. load
    rows = []
    for f in range(k):
        fold_cids = [c for c in cids if folds[c] == f and (not only or c == only)]
        if not fold_cids:
            continue
        ckpt_path = ckpt_for_fold(f)
        ckpt = torch.load(ckpt_path, map_location=a.device, weights_only=False)
        assert ckpt["model_kwargs"].get("n_classes") == 1, "esm_reg must be n_classes=1 (reg)"
        model = build_model(ckpt["model_kwargs"]).to(a.device).eval()
        model.load_state_dict(ckpt["model_state"])
        want_atoms = hasattr(model, "elem_embed")
        want_esm = hasattr(model, "esm_proj")
        want_ab_plm = hasattr(model, "ab_proj")
        want_torsion = hasattr(model, "tors_proj")
        print(f"[esm_reg] fold {f}: {len(fold_cids)} held-out cids  ckpt={ckpt_path}")
        _t0 = _time.time()
        for cid in fold_cids:
            g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
            if want_atoms:
                attach_atoms(g, cid, dms=True, required=True)
            if want_esm:
                attach_esm(g, cid, dms=True, required=True)
            if want_ab_plm:
                attach_ab_plm(g, cid, model.ab_plm_model, dms=True, required=True)
            if want_torsion:
                from dataset import attach_torsion
                attach_torsion(g, cid, dms=True, required=True)
            b = to_device(collate([g]), a.device)
            out = model(b).cpu()
            pred = out.reshape(out.shape[0], out.shape[1])  # [N,20] continuous ddG
            for e in by_cid[cid]:
                rows.append({
                    "cid": cid, "node_idx": int(e["node_idx"]), "aa_idx": int(e["aa_idx"]),
                    "ddg": float(pred[e["node_idx"], e["aa_idx"]]),
                    "leak": False, "fold": f, "ckpt": ckpt_path,
                })
        _score_sec += _time.time() - _t0
    print(f"[SCORE_SEC] esm_reg {_score_sec:.4f}", flush=True)
    df = pd.DataFrame(rows)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[esm_reg] wrote {len(df)} predictions -> {a.out}")

    # quick pooled OOF Spearman sanity vs exp (measured only)
    try:
        from bench.lib.rows import build_rows
        from scipy.stats import spearmanr, pearsonr
        m = build_rows().merge(df, on=["cid", "node_idx", "aa_idx"], how="left")
        meas = m[(m.exp_status == "measured") & m.ddg.notna()]
        sr = spearmanr(meas.ddg, meas.exp_ddg).correlation
        pr = pearsonr(meas.ddg, meas.exp_ddg)[0]
        print(f"[esm_reg] pooled OOF (measured n={len(meas)}): "
              f"Spearman={sr:+.3f}  Pearson={pr:+.3f}")
    except Exception as ex:  # noqa: BLE001
        print(f"[esm_reg] sanity skipped: {ex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
