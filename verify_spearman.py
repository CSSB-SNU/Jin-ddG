#!/usr/bin/env python3
"""Sanity-check the Spearman/Pearson between model alanine-scan score and DMS ddG:
scipy vs manual rank-Pearson, permutation null, bootstrap 95% CI, and pooled vs
mean-per-antibody. Confirms the ~0.4 is real and correctly computed."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata, spearmanr

import config as C
from dataset import collate, to_device
from egnn import EGNN


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = EGNN(**ckpt["model_kwargs"]).to(a.device).eval()
    model.load_state_dict(ckpt["model_state"])

    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    ala = df[df["mt_aa"] == "A"]
    rel = defaultdict(list)
    for _, r in ala.iterrows():
        if r["binding_status"] == "measured" and r["relative_affinity"] and str(r["position"]).isdigit():
            try:
                rel[(r["antibody_dir"], int(r["position"]))].append(float(r["relative_affinity"]))
            except ValueError:
                pass
    relm = {k: sum(v) / len(v) for k, v in rel.items()}

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)
    xs, ys, abs_ = [], [], []
    for cid, labs in by_cid.items():
        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        probs = F.softmax(model(to_device(collate([g]), a.device)), dim=-1).cpu()
        for e in labs:
            r = relm.get((e["antibody"], e["position"]))
            if r and r > 0:
                xs.append(float(probs[e["node_idx"], 2] - probs[e["node_idx"], 0]))
                ys.append(-C.RT * math.log(r))
                abs_.append(e["antibody"])
    x = np.array(xs); y = np.array(ys)
    n = len(x)
    print(f"n = {n}")

    sr = spearmanr(x, y).correlation
    pr = pearsonr(x, y)[0]
    # manual Spearman = Pearson of ranks
    sr_manual = pearsonr(rankdata(x), rankdata(y))[0]
    print(f"\nscipy Spearman = {sr:+.4f}   | manual rank-Pearson = {sr_manual:+.4f}  "
          f"(match: {abs(sr - sr_manual) < 1e-9})")
    print(f"Pearson        = {pr:+.4f}   | r^2 = {pr**2:.3f} (explains "
          f"{pr**2*100:.0f}% of variance)")

    # permutation null (shuffle y)
    rng = np.random.default_rng(0)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(2000)])
    p_perm = (np.abs(null) >= abs(sr)).mean()
    print(f"\npermutation null Spearman: mean={null.mean():+.4f} std={null.std():.4f} "
          f"max|null|={np.abs(null).max():.3f}")
    print(f"observed {sr:+.3f} vs null -> permutation p = {p_perm:.4g} "
          f"({'REAL signal' if p_perm < 0.001 else 'weak'})")

    # bootstrap CI
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        boot.append(spearmanr(x[idx], y[idx]).correlation)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"bootstrap 95% CI for Spearman: [{lo:+.3f}, {hi:+.3f}]")

    # pooled vs mean per-antibody
    per = defaultdict(list)
    for xi, yi, ab in zip(x, y, abs_):
        per[ab].append((xi, yi))
    rhos = [spearmanr([p[0] for p in v], [p[1] for p in v]).correlation
            for v in per.values() if len(v) >= 4]
    print(f"\npooled Spearman = {sr:+.3f}  |  mean per-antibody = {np.mean(rhos):+.3f} "
          f"(n_ab={len(rhos)})  -> consistent: {abs(sr-np.mean(rhos))<0.1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
