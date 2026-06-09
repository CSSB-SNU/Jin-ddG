#!/usr/bin/env python3
"""CV-pooled ddG correlation: model alanine/mutation score vs DMS dDG, where each DMS
antibody is scored by the antigen-cluster fold model that HELD IT OUT (leak-consistent
with the dG held-out scatter). Produces the per-antibody (sample) grid and the pooled
scatter, reusing eval_correlation's plotters.

  srun ... python ddg_cv_correlation.py --runs-glob 'runs/pdgml_f{f}_*' \
      --plot runs/ddg_cv_per_antibody.png --plot-total runs/ddg_cv_pooled.png
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

import config as C
from dataset import collate, to_device
from egnn import build_model
from eval_correlation import dms_mutation_value, plot_per_antibody, plot_pooled, report
from train import group_kfold_by_cluster


def latest_best(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(C.HERE / pattern / "best.pt")))
    return Path(hits[-1]) if hits else None


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-glob", default="runs/pdgml_f{f}_*")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--mode", default="all", choices=["ala", "all"])
    ap.add_argument("--plot", default="runs/ddg_cv_per_antibody.png")
    ap.add_argument("--plot-total", default="runs/ddg_cv_pooled.png")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    if a.mode == "ala":
        labels = [x for x in labels if x.get("mt_aa", "A") == "A"]
    avals = dms_mutation_value(pd.read_csv(C.DMS_CSV, dtype=str).fillna(""))
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)

    # antigen-cluster folds over the labeled DMS complexes (same assignment as train.py)
    dms_ag = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    cids = [c for c in by_cid]
    cid2ag = {c: dms_ag.get(c, f"local:{c}") for c in cids}
    fold_of = group_kfold_by_cluster(cid2ag, a.folds)

    rows = []
    n_nb = n_norel = 0
    for f in range(a.folds):
        ck = latest_best(a.runs_glob.format(f=f))
        if ck is None:
            print(f"[ddg-cv] WARNING: no best.pt for fold {f}")
            continue
        ckpt = torch.load(ck, map_location=a.device, weights_only=False)
        model = build_model(ckpt["model_kwargs"]).to(a.device).eval()
        model.load_state_dict(ckpt["model_state"])
        held = [c for c in cids if fold_of[c] == f]
        for cid in held:
            g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
            b = to_device(collate([g]), a.device)
            probs = F.softmax(model(b).cpu(), dim=-1)             # [N,20,3]
            for e in by_cid[cid]:
                ni, aa = e["node_idx"], e.get("aa_idx", 0)
                pr = probs[ni, aa] if probs.dim() == 3 else probs[ni]
                s_prob = float(-pr[0] + pr[2])
                rel, nb = avals.get((e["antibody"], e["position"], e.get("mt_aa", "A")),
                                    (None, False))
                if rel is not None and rel > 0:
                    ddg = -C.RT * math.log(rel)
                elif nb:
                    n_nb += 1; ddg = None
                else:
                    n_norel += 1; ddg = None
                rows.append({"ab": e["antibody"], "s_prob": s_prob, "ddg": ddg})
        print(f"[ddg-cv] fold {f}: {len(held)} held-out DMS complexes  ({ck})")

    meas = [r for r in rows if r["ddg"] is not None]
    print(f"[ddg-cv] labeled residues: {len(rows)}  measured(finite dDG): {len(meas)}  "
          f"non_binding: {n_nb}  no-rel: {n_norel}")
    print("\n=== POOLED CV-heldout correlation (model score vs DMS dDG) ===")
    report("prob-score", [r["s_prob"] for r in meas], [r["ddg"] for r in meas])
    per = defaultdict(list)
    for r in meas:
        per[r["ab"]].append(r)
    rhos = []
    for ab in sorted(per):
        v = per[ab]
        if len(v) < 4 or np.std([r["s_prob"] for r in v]) == 0:
            continue
        rhos.append(spearmanr([r["s_prob"] for r in v], [r["ddg"] for r in v]).correlation)
    if rhos:
        print(f"mean per-antibody Spearman: {np.mean(rhos):+.3f} (over {len(rhos)} antibodies)")

    plot_per_antibody(meas, a.plot)
    plot_pooled(meas, a.plot_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
