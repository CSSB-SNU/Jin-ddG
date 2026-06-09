#!/usr/bin/env python3
"""Evaluate the model on DMS alanine mutations (residue-wise, 3-class).

Compares the model's per-node prediction to the DMS-derived class at every mapped
(cid, node_idx) in config.DMS_LABELS_JSON. Used both standalone and inside
train.py (DMS-val early stopping). Reports overall accuracy, macro-F1, per-class
precision/recall, confusion matrix, and binary AUROCs (destabilizing-vs-rest and
stabilizing-vs-rest).

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 4 --mem=16G \
    pixi run python eval_dms.py --ckpt runs/<run>/best.pt --split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

import config as C
from dataset import attach_atoms, attach_esm, collate, to_device
from egnn import build_model


def load_dms_labels(path=C.DMS_LABELS_JSON) -> dict[str, list[dict]]:
    obj = json.loads(path.read_text())
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for x in obj["labels"]:
        by_cid[x["cid"]].append(x)
    return by_cid


def _auroc(y_true, score) -> float | None:
    y = np.asarray(y_true)
    if y.min() == y.max():            # only one class present -> undefined
        return None
    return float(roc_auc_score(y, np.asarray(score)))


def compute_metrics(y_true, y_pred, probs) -> dict:
    if not y_true:
        return {"n": 0}
    yt = np.asarray(y_true); yp = np.asarray(y_pred); pr = np.asarray(probs)
    labels = list(range(C.N_CLASSES))
    p, r, f, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    return {
        "n": int(len(yt)),
        "accuracy": float((yt == yp).mean()),
        "ordinal_mae": float(np.abs(yt - yp).mean()),   # off-by-2 worse than off-by-1
        "macro_f1": float(f.mean()),
        "per_class": {C.CLASS_NAMES[c]: {
            "precision": float(p[c]), "recall": float(r[c]),
            "f1": float(f[c]), "support": int(sup[c])} for c in labels},
        "confusion_matrix": cm.tolist(),       # rows=true, cols=pred (0,1,2)
        "auroc_destab_vs_rest": _auroc((yt == 2).astype(int), pr[:, 2]),
        "auroc_stab_vs_rest": _auroc((yt == 0).astype(int), pr[:, 0]),
    }


@torch.no_grad()
def evaluate(model, cids, by_cid, device, cache_dir=C.GRAPH_CACHE,
             mode: str = "all") -> dict:
    """Per-(node, target-AA) DMS evaluation. Model output is [N,20,3]; each DMS
    label carries node_idx + aa_idx (target AA). mode='ala' uses only alanine labels."""
    model.eval()
    want_atoms = hasattr(model, "elem_embed")        # HierEGNN -> needs atom inputs
    want_esm = hasattr(model, "esm_proj")            # EGNN(use_esm) -> needs esm_feat
    y_true, y_pred, probs = [], [], []
    per_ab = defaultdict(lambda: {"t": [], "p": []})
    per_tgt = defaultdict(lambda: {"t": [], "p": []})
    used_cids = []
    for cid in cids:
        labs = by_cid.get(cid)
        if not labs:
            continue
        used_cids.append(cid)
        d = torch.load(C.dms_graph_path(cid), map_location="cpu",
                       weights_only=False)
        if want_atoms:
            attach_atoms(d, cid, dms=True, required=True)
        if want_esm:
            attach_esm(d, cid, dms=True, required=True)
        batch = to_device(collate([d]), device)
        prob = F.softmax(model(batch), dim=-1).cpu()        # [N,20,3]
        for e in labs:
            mt = e.get("mt_aa", "A")
            if mode == "ala" and mt != "A":
                continue
            aa = e.get("aa_idx", C.AA_TO_IDX.get(mt, 0))
            pv = prob[e["node_idx"], aa] if prob.dim() == 3 else prob[e["node_idx"]]
            pred = int(pv.argmax())
            y_true.append(int(e["dms_class"]))
            y_pred.append(pred)
            probs.append(pv.tolist())
            per_ab[e["antibody"]]["t"].append(int(e["dms_class"]))
            per_ab[e["antibody"]]["p"].append(pred)
            per_tgt[mt]["t"].append(int(e["dms_class"]))
            per_tgt[mt]["p"].append(pred)
    m = compute_metrics(y_true, y_pred, probs)
    m["cids"] = used_cids
    m["per_antibody"] = {
        ab: {"n": len(v["t"]),
             "accuracy": float(np.mean(np.array(v["t"]) == np.array(v["p"])))
             if v["t"] else 0.0}
        for ab, v in sorted(per_ab.items())}
    m["per_target"] = {
        mt: {"n": len(v["t"]),
             "accuracy": float(np.mean(np.array(v["t"]) == np.array(v["p"])))
             if v["t"] else 0.0}
        for mt, v in sorted(per_tgt.items())}
    return m


def print_metrics(tag: str, m: dict) -> None:
    if m.get("n", 0) == 0:
        print(f"[{tag}] no labels"); return
    print(f"[{tag}] n={m['n']}  acc={m['accuracy']:.3f}  "
          f"ordMAE={m['ordinal_mae']:.3f}  macroF1={m['macro_f1']:.3f}  "
          f"AUROC(destab)={m['auroc_destab_vs_rest']}  "
          f"AUROC(stab)={m['auroc_stab_vs_rest']}")
    for c in C.CLASS_NAMES:
        pc = m["per_class"][c]
        print(f"    {c:13s} P={pc['precision']:.3f} R={pc['recall']:.3f} "
              f"F1={pc['f1']:.3f} (n={pc['support']})")
    print(f"    confusion (rows=true {C.CLASS_NAMES}, cols=pred): "
          f"{m['confusion_matrix']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--split", choices=["val", "test", "both"], default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    mode = cfg.data.mutation_mode
    split_sel = a.split or cfg.eval.split

    split = json.loads(C.SPLIT_JSON.read_text())
    by_cid = load_dms_labels()
    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = build_model(ckpt["model_kwargs"]).to(a.device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[eval] mutation_mode={mode}")

    for name in (["val", "test"] if split_sel == "both" else [split_sel]):
        m = evaluate(model, split[name], by_cid, a.device, mode=mode)
        print_metrics(name, m)
        for ab, s in m["per_antibody"].items():
            print(f"      {ab:24s} n={s['n']:3d} acc={s['accuracy']:.3f}")
        if mode == "all" and m.get("per_target"):
            print("    per-target-AA acc:")
            for mt, s in m["per_target"].items():
                print(f"      {mt} n={s['n']:4d} acc={s['accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
