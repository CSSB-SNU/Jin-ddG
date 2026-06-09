#!/usr/bin/env python3
"""Pooled antigen-disjoint CV scatter for the graph-level dG head (scalar ranking score).

Each affinity complex is held out in exactly one antigen-cluster fold; we predict it with
THAT fold's best.pt (the model whose training/val never saw its antigen), then scatter the
experimental affinity (Kd) against the dG head's scalar score (higher = weaker binding).
Pooled Spearman/Pearson of (score, log10 Kd) printed.

  srun ... python dg_heldout_scatter.py --runs-glob 'runs/pdg_f{f}_*' --out runs/dg_heldout_scatter.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

import config as C
from dataset import GraphDataset, collate, to_device
from egnn import build_model
from train import group_kfold_by_cluster


def latest_best(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(C.HERE / pattern / "best.pt")))
    return Path(hits[-1]) if hits else None


def kd_by_cid() -> dict[str, float]:
    out = {}
    with open(C.AFFINITY_CLUSTER_MAP, newline="") as f:
        for r in csv.DictReader(f):
            v = (r.get("affinity_M") or "").strip()
            try:
                kd = float(v)
            except ValueError:
                continue
            if kd > 0:
                out[r["complex_id"]] = kd
    return out


@torch.no_grad()
def predict_scores(model, cids, device, batch_size=32):
    ds = GraphDataset(cids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    out = {}
    for batch in loader:
        b = to_device(batch, device)
        _, s = model(b, return_dg=True)                  # [B] scalar score
        for c, v in zip(b["cids"], s.cpu().numpy()):
            out[c] = float(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-glob", default="pdg_f{f}_*",
                    help="run-dir glob with {f} for the fold index (best.pt inside)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="runs/dg_heldout_scatter.png")
    ap.add_argument("--zscore", action="store_true",
                    help="standardize each fold's held-out scores (mean0/std1) before "
                         "pooling, to remove the per-model score-scale mismatch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    aff = json.loads(C.DG_VAL_AFFINITY_JSON.read_text())     # cid -> {kd_M, ag_cluster, ab_cluster}
    kd = kd_by_cid()
    cid2ag = {c: v["ag_cluster"] for c, v in aff.items()}
    fold_of = group_kfold_by_cluster(cid2ag, a.folds)        # SAME assignment as train.py

    rows = []   # (cid, kd_nM, score, fold)
    for f in range(a.folds):
        ck = latest_best(a.runs_glob.format(f=f))
        if ck is None:
            print(f"[scatter] WARNING: no best.pt for fold {f} ({a.runs_glob.format(f=f)})")
            continue
        ckpt = torch.load(ck, map_location=a.device, weights_only=False)
        model = build_model(ckpt["model_kwargs"]).to(a.device).eval()
        model.load_state_dict(ckpt["model_state"])
        heldout = [c for c, fo in fold_of.items() if fo == f and c in kd]
        scores = predict_scores(model, heldout, a.device)
        for c in heldout:
            if c in scores:
                rows.append((c, kd[c] * 1e9, scores[c], f))
        print(f"[scatter] fold {f}: {len(heldout)} held-out complexes  ({ck})")

    if not rows:
        print("[scatter] no rows; abort"); return 1
    kd_nM = np.array([r[1] for r in rows])
    score = np.array([r[2] for r in rows], dtype=float)
    folds_arr = np.array([r[3] for r in rows])
    if a.zscore:                       # per-fold standardize so 5 models' scales align
        for f in range(a.folds):
            m = folds_arr == f
            if m.sum() > 1:
                score[m] = (score[m] - score[m].mean()) / (score[m].std() + 1e-9)
        print("[scatter] per-fold z-scored the scores before pooling")
    logkd = np.log10(kd_nM)
    pr, pp = pearsonr(logkd, score)
    sr, sp = spearmanr(logkd, score)
    print(f"[scatter] pooled held-out complexes: {len(rows)}")
    print(f"[scatter] score vs log10(Kd): n={len(rows)}  "
          f"Pearson={pr:+.3f} (p={pp:.1e})  Spearman={sr:+.3f} (p={sp:.1e})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 6))
    # colour points by the 0.9/12 nM affinity tertiles (viz only; model is pure ranking)
    cuts = [(kd_nM < 0.9, "#2c7fb8", "strong (<0.9nM)"),
            ((kd_nM >= 0.9) & (kd_nM < 12), "#7fbf7b", "mid (0.9-12nM)"),
            (kd_nM >= 12, "#d95f02", "weak (>12nM)")]
    for m, col, lab in cuts:
        ax.scatter(kd_nM[m], score[m], s=24, alpha=0.7, c=col,
                   label=f"{lab} (n={int(m.sum())})", edgecolors="none")
    ax.set_xscale("log")
    ax.axvline(0.9, ls="--", c="grey", lw=1); ax.axvline(12, ls="--", c="grey", lw=1)
    ax.set_xlabel("experimental Kd (nM, log)")
    ax.set_ylabel("dG head score" + (" (per-fold z-scored)" if a.zscore else "")
                  + "  (higher → weaker binding)")
    ax.set_title(f"dG head — antigen-disjoint CV held-out (n={len(rows)})\n"
                 f"Spearman(score, log Kd) = {sr:+.3f}   Pearson = {pr:+.3f}")
    ax.legend(fontsize=9, loc="best"); ax.grid(alpha=0.25)
    fig.tight_layout()
    out = Path(a.out)
    if not out.is_absolute():
        out = C.HERE / out
    fig.savefig(out, dpi=150)
    print(f"[scatter] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
