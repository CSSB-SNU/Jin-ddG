#!/usr/bin/env python3
"""Best-model (esm_reg) 5-fold CV ENSEMBLE pseudo-labels over the FoldX target cells.

For each cache/graphs_reg/<cid>.pt: run a forward through each of the 5 esm_reg_cv fold checkpoints
(runs/esm_reg_cv_f{0..4}_*/best.pt), average the predicted grid[N,20] ΔΔG, and write a graphs_reg
drop-in cache/graphs_modelpred/<cid>.pt where y = ensemble ΔΔG at the SAME FoldX mask cells (mask
unchanged). This is the third reg TRAIN label source (data.label_source=modelpred) alongside
foldx / baddg. Default = 5-fold ENSEMBLE mean (one EGNN forward x5 folds per complex). With --fold n,
instead uses ONLY best-model fold_n (one forward) as a LEAK-FREE self-label -> cache/graphs_modelpred_f{n}
(label_source=modelpred_self).

  srun -p gpu -w gpu02 --gres=gpu:1 -c 8 --mem=36G -t 240 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_modelpred_labels.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from egnn import build_model
from dataset import attach_esm, collate, to_device

N_FOLDS = 5


def load_models(dev, folds=None):
    models = []
    for f in (range(N_FOLDS) if folds is None else folds):
        gs = sorted(glob.glob(str(C.RUNS_DIR / f"esm_reg_cv_f{f}_*/best.pt")))
        if not gs:
            raise FileNotFoundError(f"no checkpoint for fold {f} (runs/esm_reg_cv_f{f}_*/best.pt)")
        ck = torch.load(gs[-1], map_location=dev, weights_only=False)
        m = build_model(ck["model_kwargs"]).to(dev).eval()
        m.load_state_dict(ck["model_state"])
        for p in m.parameters():
            p.requires_grad = False
        models.append(m)
        print(f"[modelpred] fold {f}: {gs[-1]}  (score={ck.get('score')})", flush=True)
    return models


@torch.no_grad()
def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None,
                    help=">=0: use ONLY best-model fold_n (leak-free self-label) -> "
                         "cache/graphs_modelpred_f{n}; default None = 5-fold ENSEMBLE -> graphs_modelpred")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    if a.fold is not None:
        models = load_models(dev, [a.fold])
        outdir = C.modelpred_self_cache(a.fold)
        src_tag = f"modelpred_self_f{a.fold}"
    else:
        models = load_models(dev)
        outdir = C.MODELPRED_GRAPH_CACHE
        src_tag = "modelpred_ens5"
    outdir.mkdir(parents=True, exist_ok=True)
    src = [p for p in sorted(C.REG_GRAPH_CACHE.glob("*.pt")) if p.stem not in excl]
    n_ok = n_cells = n_skip = 0
    for p in src:
        out = outdir / p.name
        if out.exists():                          # resume
            n_ok += 1
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]; n = int(d["num_nodes"])
        try:
            attach_esm(d, cid, dms=False, required=True, source="foldx")
        except Exception as e:
            print(f"[modelpred] {cid}: ESM attach failed ({e}); skip", flush=True)
            n_skip += 1
            continue
        b = to_device(collate([d]), dev)
        grids = [m(b).reshape(n, C.N_TARGETS).detach().float().cpu().numpy() for m in models]
        grid = np.mean(grids, axis=0)             # 5-fold ensemble mean ΔΔG
        mask = d["mask"].numpy()
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        y[mask > 0] = grid[mask > 0]
        o = {k: v for k, v in d.items() if k != "esm_feat"}   # keep graphs_reg schema (drop attached ESM)
        o["y"] = torch.from_numpy(y)
        o["mask"] = d["mask"]
        o["label_version"] = 2
        o["label_source"] = src_tag
        torch.save(o, out)
        n_ok += 1; n_cells += int(mask.sum())
        if n_ok % 200 == 0:
            print(f"[modelpred] {n_ok}/{len(src)} graphs written", flush=True)
    print(f"[modelpred] done ({src_tag}): {n_ok}/{len(src)} graphs -> {outdir} | "
          f"{n_cells} cells this run, {n_skip} skipped (ESM missing)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
