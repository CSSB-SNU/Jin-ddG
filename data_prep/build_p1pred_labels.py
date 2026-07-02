#!/usr/bin/env python3
"""Phase-I (DMS+SKEMPI distribution model) per-fold LEAK-FREE pseudo-labels over the FoldX cells.

For fold n: load p1_dms_skempi_cv_f{n}/ep28.pt (the OOF-selected Phase-I checkpoint), run a forward
through every cache/graphs_reg/<cid>.pt, reduce the [N,20,d] distogram logits to expected ΔΔG
(softmax·bin_centers), and write a graphs_reg drop-in cache/graphs_p1pred_f{n}/<cid>.pt with
y = Phase-I-fold-n expected ΔΔG at the SAME FoldX mask cells (mask unchanged). fold_n never saw
fold_n's held-out antigen DMS, so this self-label is leak-free per fold -> a 4th pseudo-label source
for the mix (data.label_source=foldx+baddg+promptddg+p1pred, fold-matched per cv_fold).

  for f in 0 1 2 3 4; do
    srun -p gpu -w gpu02 --gres=gpu:A5000:1 -c 8 --mem=36G -t 60 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u /home/psh/MetaLearning/data_prep/build_p1pred_labels.py --fold $f ; done
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from egnn import build_model, expected_ddg_from_logits
from dataset import attach_esm, collate, to_device


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="Phase-I fold n (0..4); leak-free self-label")
    ap.add_argument("--ckpt-glob", default="p1_dms_skempi_cv_f{f}_*/ep28.pt",
                    help="checkpoint glob under runs/ ({f}=fold)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])

    gs = sorted(glob.glob(str(C.RUNS_DIR / a.ckpt_glob.format(f=a.fold))))
    if not gs:
        raise FileNotFoundError(f"no Phase-I checkpoint for fold {a.fold} "
                                f"(runs/{a.ckpt_glob.format(f=a.fold)})")
    ck = torch.load(gs[-1], map_location=dev, weights_only=False)
    dcfg = (ck.get("config") or {}).get("data", {})
    lo, hi = float(dcfg.get("dist_lo", -4.0)), float(dcfg.get("dist_hi", 8.0))
    model = build_model(ck["model_kwargs"]).to(dev).eval()
    model.load_state_dict(ck["model_state"])
    print(f"[p1pred] fold {a.fold}: {gs[-1]}  (epoch={ck.get('epoch')}, dist=[{lo},{hi}])", flush=True)

    outdir = C.p1pred_self_cache(a.fold)
    outdir.mkdir(parents=True, exist_ok=True)
    src = [p for p in sorted(C.REG_GRAPH_CACHE.glob("*.pt")) if p.stem not in excl]
    n_ok = n_cells = n_skip = 0
    for p in src:
        out = outdir / p.name
        if out.exists():                              # resume
            n_ok += 1; continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        cid = d["cid"]; n = int(d["num_nodes"])
        try:
            attach_esm(d, cid, dms=False, required=True, source="foldx")
        except Exception as e:
            print(f"[p1pred] {cid}: ESM attach failed ({e}); skip", flush=True); n_skip += 1; continue
        b = to_device(collate([d]), dev)
        logits = model(b)                              # [N,20,d] distogram logits
        grid = expected_ddg_from_logits(logits, lo, hi).reshape(n, C.N_TARGETS).float().cpu().numpy()
        mask = d["mask"].numpy()
        y = np.zeros((n, C.N_TARGETS), dtype=np.float32)
        y[mask > 0] = grid[mask > 0]
        o = {k: v for k, v in d.items() if k != "esm_feat"}   # keep graphs_reg schema (drop ESM)
        o["y"] = torch.from_numpy(y)
        o["mask"] = d["mask"]
        o["label_version"] = 2
        o["label_source"] = f"p1pred_self_f{a.fold}"
        torch.save(o, out)
        n_ok += 1; n_cells += int(mask.sum())
        if n_ok % 500 == 0:
            print(f"[p1pred] f{a.fold}: {n_ok}/{len(src)} written", flush=True)
    print(f"[p1pred] done fold {a.fold}: {n_ok}/{len(src)} graphs -> {outdir} | "
          f"{n_cells} cells, {n_skip} skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
