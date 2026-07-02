#!/usr/bin/env python3
"""Phase-I (DMS+SKEMPI distribution model) ΔΔG predictions on the DMS and SKEMPI benchmarks.

p1pred is the 4th pseudo-label source of the default 4-mixed model (label_source=...+p1pred).
This scores the SAME Phase-I checkpoints (runs/p1_dms_skempi_cv_f{f}_*/ep28.pt, distribution head,
n_classes=32, dist=[-4,8]) over the benchmark mutations that carry a REAL ΔΔG, so we can measure
p1pred's error alongside foldx / ba_ddg / prompt_ddg for the label-error-independence analysis.

  --mode dms   : leak-free OOF. Each DMS complex scored by the fold checkpoint that held its
                 antigen cluster OUT (same antigen-cluster 5-fold partition as esm_reg / Phase-I
                 training -> reproduces build_p1pred_labels.py's per-fold leak-free contract).
                 -> bench/per_model/p1pred.csv (leak=False)
  --mode skempi: Phase-I was TRAINED on the SKEMPI pool, so SKEMPI is LEAKY. We score with the
                 5-fold ensemble (mean expected ΔΔG) and flag leak=True. -> bench/skempi/per_model/p1pred.csv

Distribution logits [N,20,32] -> expected ΔΔG via egnn.expected_ddg_from_logits (softmax·bin_centers),
identical to build_p1pred_labels.py. Higher = more destabilizing (matches exp_ddg sign).

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m bench.predict_p1pred --mode dms
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

import config as C
from dataset import attach_esm, collate, to_device
from egnn import build_model, expected_ddg_from_logits
from bench.predict_esm_reg import fold_assignment


CKPT_GLOB = "runs/p1_dms_skempi_cv_f{f}_*/ep28.pt"


def ckpt_for_fold(f: int) -> str:
    hits = sorted(glob.glob(CKPT_GLOB.format(f=f)))
    if not hits:
        raise FileNotFoundError(f"no Phase-I checkpoint {CKPT_GLOB.format(f=f)}")
    return hits[-1]


def _load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    dcfg = (ck.get("config") or {}).get("data", {})
    lo, hi = float(dcfg.get("dist_lo", -4.0)), float(dcfg.get("dist_hi", 8.0))
    model = build_model(ck["model_kwargs"]).to(device).eval()
    model.load_state_dict(ck["model_state"])
    return model, lo, hi, ck


def _attach(model, g, cid, dms: bool, source: str):
    if hasattr(model, "esm_proj"):
        attach_esm(g, cid, dms=dms, required=True, source=source)
    if hasattr(model, "if_proj"):
        from dataset import attach_if
        attach_if(g, cid, dms=dms, required=True)
    if hasattr(model, "elem_embed"):
        from dataset import attach_atoms
        attach_atoms(g, cid, dms=dms, required=True)


@torch.no_grad()
def _grid_expected(model, g, lo, hi, device):
    b = to_device(collate([g]), device)
    logits = model(b)                                       # [N,20,d]
    n = logits.shape[0]
    return expected_ddg_from_logits(logits, lo, hi).reshape(n, C.N_TARGETS).float().cpu()


@torch.no_grad()
def run_dms(device: str, out: str) -> None:
    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)
    cids = sorted(by_cid)
    folds = fold_assignment(cids, 5)
    sizes = [sum(1 for v in folds.values() if v == i) for i in range(5)]
    print(f"[p1pred-dms] {len(cids)} cids, 5-fold antigen-cluster OOF (sizes {sizes})", flush=True)

    rows = []
    for f in range(5):
        fold_cids = [c for c in cids if folds[c] == f]
        if not fold_cids:
            continue
        cp = ckpt_for_fold(f)
        model, lo, hi, _ = _load_model(cp, device)
        print(f"[p1pred-dms] fold {f}: {len(fold_cids)} held-out cids  ckpt={cp}  dist=[{lo},{hi}]",
              flush=True)
        for cid in fold_cids:
            g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
            _attach(model, g, cid, dms=True, source="foldx")
            pred = _grid_expected(model, g, lo, hi, device)
            for e in by_cid[cid]:
                rows.append({"cid": cid, "node_idx": int(e["node_idx"]), "aa_idx": int(e["aa_idx"]),
                             "ddg": float(pred[e["node_idx"], e["aa_idx"]]),
                             "leak": False, "fold": f, "ckpt": cp})
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[p1pred-dms] wrote {len(df)} predictions -> {out}", flush=True)
    _sanity_dms(df)


def _sanity_dms(df: pd.DataFrame) -> None:
    try:
        from bench.lib.rows import build_rows
        from scipy.stats import spearmanr, pearsonr
        m = build_rows().merge(df, on=["cid", "node_idx", "aa_idx"], how="left")
        meas = m[(m.exp_status == "measured") & m.ddg.notna()]
        print(f"[p1pred-dms] pooled OOF (measured n={len(meas)}): "
              f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f} "
              f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"[p1pred-dms] sanity skipped: {ex}", flush=True)


@torch.no_grad()
def run_skempi(device: str, rows_csv: str, out: str) -> None:
    rows = pd.read_csv(rows_csv)
    models = []
    lo = hi = None
    for f in range(5):
        cp = ckpt_for_fold(f)
        model, lo, hi, _ = _load_model(cp, device)
        models.append(model)
    print(f"[p1pred-skempi] {len(models)}-fold ensemble (LEAKY: Phase-I saw SKEMPI); dist=[{lo},{hi}]",
          flush=True)
    out_rows = []
    for cid, grp in rows.groupby("cid"):
        g = torch.load(C.skempi_graph_path(cid), map_location="cpu", weights_only=False)
        # attach once for the first model's requirements (all folds share architecture)
        _attach(models[0], g, cid, dms=False, source="skempi")
        preds = [_grid_expected(m, g, lo, hi, device) for m in models]
        pred = sum(preds) / len(preds)
        for r in grp.itertuples(index=False):
            out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                             "ddg": float(pred[int(r.node_idx), int(r.aa_idx)]),
                             "leak": True, "ckpt": "p1pred_5fold_ensemble[LEAKY]"})
        print(f"[p1pred-skempi] {cid}: {len(grp)} muts", flush=True)
    df = pd.DataFrame(out_rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[p1pred-skempi] wrote {len(df)} -> {out}", flush=True)
    try:
        from scipy.stats import spearmanr, pearsonr
        m = rows.merge(df, on=["cid", "node_idx", "aa_idx"])
        meas = m[(m.exp_status == "measured") & m.ddg.notna()]
        print(f"[p1pred-skempi] pooled n={len(meas)} Spearman="
              f"{spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f} "
              f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"[p1pred-skempi] sanity skipped: {ex}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dms", "skempi"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--rows", default="bench/skempi/rows.csv")
    a = ap.parse_args()
    if a.mode == "dms":
        run_dms(a.device, a.out or "bench/per_model/p1pred.csv")
    else:
        run_skempi(a.device, a.rows, a.out or "bench/skempi/per_model/p1pred.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
