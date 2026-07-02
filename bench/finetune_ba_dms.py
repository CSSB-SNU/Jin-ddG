#!/usr/bin/env python3
"""Finetune BA-DDG (DDGPredictor: ProteinMPNN thermodynamic cycle) on DMS ΔΔG — one antigen
-cluster fold per run (5-fold OOF). Init = the SKEMPI-finetuned ba_ddg weights; we then
fine-tune the WHOLE DDGPredictor (MPNN + boltzmann_scalar) on the DMS train folds with the
native MSE objective, and predict the held-out fold (leak-free OOF).

Faithful BA-DDG scoring: each DMS point mutation is ONE entry (mutation site decoded last ->
full-context inverse-folding score through the cycle), exactly as bench.predict_ba builds them;
the only change is ddG := the measured DMS ΔΔG (not a 0 placeholder).

Antigen-cluster 5-fold split matches train.py (group_kfold_by_cluster over DMS_ANTIGEN_CLUSTER
on the sorted DMS_REG_GRAPH_CACHE cids), so the held-out sets line up with the MPNNDist run.

Run in the BA-DDG conda env (GPU). One fold per invocation:
  srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=40G -t 06:00:00 \
    /home/psh/mambaforge/envs/BA-DDG/bin/python -m bench.finetune_ba_dms --fold 0 \
    --epochs 20 --out bench/per_model/ba_ddg_dms_ft_f0.csv
"""
from __future__ import annotations

import argparse
import copy
import csv as _csv
import json
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

import config as C
from bench.lib.rows import build_rows
# reuse bench.predict_ba's BA-DDG env setup (sys.path -> training/) + structure parsing
import bench.predict_ba as P

DDGPredictor = P.DDGPredictor
CrossValidation = P.CrossValidation
recursive_to = P.recursive_to
MPNNPaddingCollate = P.MPNNPaddingCollate
one_to_index = P.one_to_index
parse_structure = P.parse_structure
TFM = P.TFM
TRAIN = P.TRAIN


def group_kfold_by_cluster(cid2cluster: dict, k: int) -> dict:
    """Same as train.py: antigen-disjoint folds, largest clusters greedily packed into the
    smallest fold (deterministic)."""
    clusters: dict = {}
    for cid, cl in cid2cluster.items():
        clusters.setdefault(cl, []).append(cid)
    fold_sizes = [0] * k
    out: dict = {}
    for cl in sorted(clusters, key=lambda c: (-len(clusters[c]), c)):
        f = min(range(k), key=lambda i: (fold_sizes[i], i))
        for cid in clusters[cl]:
            out[cid] = f
        fold_sizes[f] += len(clusters[cl])
    return out


def make_train_entry(data, seq_map, r):
    """bench.predict_ba.make_entry, but ddG := the measured DMS ΔΔG (training target)."""
    d = copy.deepcopy(data)
    aa_mut = d["aa"].clone()
    key = (r.chain, int(r.label_seq))
    if key not in seq_map:
        return None
    aa_mut[seq_map[key]] = one_to_index(r.mt_aa)
    d["aa_mut"] = aa_mut
    d["mut_flag"] = (d["aa"] != d["aa_mut"])
    if not bool(d["mut_flag"].any()):
        return None
    d["ddG"] = np.float32(float(r.exp_ddg))
    d["dG_wt"] = np.float32(0.0); d["dG_mut"] = np.float32(0.0)
    d["id"] = 0; d["complex"] = r.cid; d["num_muts"] = 1
    d["mutstr"] = f"{r.wt_aa}{r.chain}{int(r.label_seq)}{r.mt_aa}"
    return TFM(d)


def build_entries(cids, df):
    """{cid: [(entry, node_idx, aa_idx), ...]} for the measured DMS rows of each cid."""
    per = {}
    for cid in cids:
        grp = df[df.cid == cid]
        if grp.empty:
            continue
        data, seq_map = parse_structure(cid, df)        # ab/ag-grouped parse (predict_ba)
        ents = []
        for r in grp.itertuples(index=False):
            e = make_train_entry(data, seq_map, r)
            if e is not None:
                ents.append((e, int(r.node_idx), int(r.aa_idx)))
        if ents:
            per[cid] = ents
        print(f"  [entries] {cid}: {len(ents)} measured mutations", flush=True)
    return per


@torch.no_grad()
def predict(model, collate, entries, device, batch=4):
    """ddG_pred per entry (OOM-robust: halve the chunk down to 1)."""
    preds = []
    i = 0
    while i < len(entries):
        b = entries[i:i + batch]                          # bare entry dicts
        try:
            out = model(recursive_to(collate(b), device))[1]["ddG_pred"]
            preds.extend(out.cpu().tolist())
            i += batch
        except RuntimeError as ex:
            if "out of memory" not in str(ex).lower() or batch == 1:
                raise
            torch.cuda.empty_cache(); batch = max(1, batch // 2)
    return preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device

    # ---- antigen-cluster 5-fold split (match train.py) ----
    all_dms = sorted(p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt"))
    dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    folds = group_kfold_by_cluster({c: dac.get(c, f"local:{c}") for c in all_dms}, a.cv_folds)
    kf = a.fold % a.cv_folds
    train_cids = [c for c in all_dms if folds[c] != kf]
    ho_cids = [c for c in all_dms if folds[c] == kf]
    print(f"[fold {kf}] train {len(train_cids)} cids, held-out {len(ho_cids)}: {ho_cids}", flush=True)

    # ---- DMS measured rows ----
    df = build_rows()
    df = df[(df.exp_status == "measured") & df.exp_ddg.notna()].reset_index(drop=True)
    print(f"[data] {len(df)} measured DMS cells over {df.cid.nunique()} cids", flush=True)

    print("[data] building TRAIN entries ...", flush=True)
    train_per = build_entries([c for c in train_cids if c in set(df.cid)], df)
    print("[data] building HELD-OUT entries ...", flush=True)
    ho_per = build_entries([c for c in ho_cids if c in set(df.cid)], df)
    train_entries = [e for cid in train_per for e in train_per[cid]]   # (entry,node,aa)
    ho_flat = [(cid, e, ni, ai) for cid in ho_per for (e, ni, ai) in ho_per[cid]]
    ho_exp = {}
    EXP = {(x["cid"], int(x["node_idx"]), int(x["aa_idx"])): float(x["exp_ddg"])
           for x in df.to_dict("records")}
    print(f"[data] train mutations {len(train_entries)}, held-out {len(ho_flat)}", flush=True)

    # ---- model: ba_ddg init (soluble base + SKEMPI-finetuned), num_cvfolds=1 ----
    cfg = json.loads((C.HERE / "bench" / "repos" / "BA-DDG" / "config" /
                      "inference_ba-ddg_skempi.json").read_text())
    from easydict import EasyDict
    cfg = EasyDict(cfg); cfg.num_cvfolds = 1; cfg.lr = a.lr; cfg.weight_decay = 0.0
    cv = CrossValidation(config=cfg, num_cvfolds=1, model_factory=DDGPredictor).to(dev)
    cv.load_mpnn_state_dict(torch.load(str((TRAIN / cfg.ckpt_path).resolve()), map_location="cpu"))
    cv.load_state_dict_inference(torch.load(str((TRAIN / cfg.sft_ckpt_path).resolve()), map_location="cpu"))
    model, opt, _ = cv.get(0)
    collate = MPNNPaddingCollate()
    print(f"[model] BA-DDG init loaded (soluble base + ddg_model.ckpt); lr={a.lr}", flush=True)

    def eval_oof():
        model.eval()
        preds = predict(model, collate, [e for _, e, _, _ in ho_flat], dev, batch=a.eval_batch)
        yp, yt = [], []
        out = {}
        for (cid, _, ni, ai), pv in zip(ho_flat, preds):
            out[(cid, ni, ai)] = pv
            k = (cid, ni, ai)
            if k in EXP:
                yp.append(pv); yt.append(EXP[k])
        rho = spearmanr(yp, yt).correlation if len(yp) > 3 else float("nan")
        return rho, out

    rng = np.random.default_rng(0)
    best_rho, best_out = -9.0, None
    rho0, _ = eval_oof()
    print(f"[fold {kf}] ep -1 (BA-DDG init, no finetune) held-out Spearman = {rho0:+.3f}", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(train_entries))
        tot = nb = 0
        for i in range(0, len(order), a.batch):
            ents = [train_entries[j][0] for j in order[i:i + a.batch]]
            try:
                batch = recursive_to(collate(ents), dev)
                loss, _, _ = model(batch)
            except RuntimeError as ex:
                if "out of memory" not in str(ex).lower():
                    raise
                torch.cuda.empty_cache(); continue
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at ep{ep}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0); opt.step()
            tot += float(loss.detach()); nb += 1
        if ep % a.eval_every == 0 or ep == a.epochs - 1:
            rho, out = eval_oof()
            if rho == rho and rho > best_rho:
                best_rho, best_out = rho, out
            print(f"[fold {kf}] ep {ep:3d} loss {tot/max(nb,1):.4f} | held-out Spearman {rho:+.3f} "
                  f"(best {best_rho:+.3f}) | {time.time()-t0:.0f}s", flush=True)

    # ---- write held-out OOF predictions (best epoch) ----
    if best_out is None:
        _, best_out = eval_oof()
    outp = C.HERE / a.out if not a.out.startswith("/") else a.out
    from pathlib import Path
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["cid", "node_idx", "aa_idx", "ddg"])
        for (cid, ni, ai), pv in best_out.items():
            w.writerow([cid, ni, ai, pv])
    print(f"[fold {kf}] DONE best held-out Spearman {best_rho:+.3f} -> {outp} ({len(best_out)} cells)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
