#!/usr/bin/env python3
"""esm_reg (ours) predictions on the SKEMPI AB/AG leak-free benchmark.

esm_reg trains on FoldX and meta-validates on DMS only — it never sees SKEMPI, and the
benchmark set is DMS-leak-free (no antigen >=40% to a DMS antigen). So SKEMPI is fully
external: we score with the 5-fold ENSEMBLE (mean of the antigen-cluster CV checkpoints);
no leakage either way. Reads the SKEMPI-aligned graph + ESM node cache (source='skempi').

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    python -m bench.predict_esm_reg_skempi --out bench/skempi/per_model/esm_reg.csv
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd
import torch

import config as C
from dataset import attach_esm, collate, to_device
from egnn import build_model


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="bench/skempi/rows.csv")
    ap.add_argument("--out", default="bench/skempi/per_model/esm_reg.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default="",
                    help="single checkpoint (e.g. the SKEMPI-dedicated best.pt); "
                         "default '' -> 5-fold CV ensemble")
    a = ap.parse_args()
    rows = pd.read_csv(a.rows)
    ckpts = [a.ckpt] if a.ckpt else [sorted(glob.glob(f"runs/esm_reg_cv_f{f}_*/best.pt"))[-1]
                                     for f in range(5)]
    models = []
    for cp in ckpts:
        ck = torch.load(cp, map_location=a.device, weights_only=False)
        assert ck["model_kwargs"].get("n_classes") == 1
        m = build_model(ck["model_kwargs"]).to(a.device).eval()
        m.load_state_dict(ck["model_state"])
        models.append(m)
    want_esm = hasattr(models[0], "esm_proj")
    print(f"[esm_reg-skempi] {len(models)} fold ensemble; want_esm={want_esm}", flush=True)

    out_rows = []
    for cid, grp in rows.groupby("cid"):
        g = torch.load(C.skempi_graph_path(cid), map_location="cpu", weights_only=False)
        if want_esm:
            attach_esm(g, cid, dms=False, required=True, source="skempi")
        b = to_device(collate([g]), a.device)
        preds = []
        for m in models:
            out = m(b).cpu()
            preds.append(out.reshape(out.shape[0], out.shape[1]))   # [N,20]
        pred = sum(preds) / len(preds)
        for r in grp.itertuples(index=False):
            out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                             "ddg": float(pred[int(r.node_idx), int(r.aa_idx)]),
                             "leak": False,
                             "ckpt": ("esm_reg_skempi_dedicated" if a.ckpt
                                      else "esm_reg_5fold_ensemble")})
        print(f"[esm_reg-skempi] {cid}: {len(grp)} muts", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    from scipy.stats import spearmanr, pearsonr
    m = rows.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[esm_reg-skempi] wrote {len(out)} -> {a.out}")
    print(f"[esm_reg-skempi] pooled n={len(meas)} Spearman="
          f"{spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f} "
          f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
