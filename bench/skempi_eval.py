#!/usr/bin/env python3
"""In-training evaluation of a model on the leak-free SKEMPI AB/AG benchmark (643 single-point).

Used by train.py when train.select_skempi=true: returns the pooled Spearman of the model's
predicted ΔΔG vs the experimental SKEMPI ΔΔG over the measured rows, so the best checkpoint is
chosen on the SKEMPI evaluation set itself. SKEMPI graphs are loaded once and cached across
epochs (the ESM node cache is re-read from disk each epoch by attach_esm).
"""
from __future__ import annotations

import torch
from scipy.stats import spearmanr

import config as C
from dataset import attach_esm, collate, to_device

_CACHE = {}


def _load():
    import pandas as pd
    rows = pd.read_csv(C.HERE / "bench" / "skempi" / "rows.csv")
    by_cid = {}
    for r in rows.itertuples(index=False):
        by_cid.setdefault(r.cid, []).append((int(r.node_idx), int(r.aa_idx),
                                             float(r.exp_ddg), r.exp_status))
    graphs = {}
    for cid in by_cid:
        g = torch.load(C.skempi_graph_path(cid), map_location="cpu", weights_only=False)
        graphs[cid] = g
    return by_cid, graphs


@torch.no_grad()
def skempi_pooled_spearman(model, device, want_esm=True) -> float:
    """Pooled Spearman(pred ΔΔG, exp ΔΔG) over the 643 measured SKEMPI rows. Single model
    (no ensemble) -- the checkpoint being selected during training."""
    if "data" not in _CACHE:
        _CACHE["data"] = _load()
    by_cid, graphs = _CACHE["data"]
    was_training = model.training
    model.eval()
    preds, ys = [], []
    for cid, items in by_cid.items():
        g = graphs[cid]
        if want_esm:
            attach_esm(g, cid, dms=False, required=True, source="skempi")
        b = to_device(collate([g]), device)
        out = model(b).cpu()
        grid = out.reshape(out.shape[0], out.shape[1])      # [N,20] continuous ΔΔG
        for ni, aa, exp, status in items:
            if status == "measured" and exp == exp:          # finite
                preds.append(float(grid[ni, aa])); ys.append(exp)
    if was_training:
        model.train()
    if len(preds) < 3:
        return float("nan")
    return float(spearmanr(preds, ys).correlation)
