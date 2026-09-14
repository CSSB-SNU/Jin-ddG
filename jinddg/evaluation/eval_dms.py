#!/usr/bin/env python3
"""Evaluate the model on DMS mutations (residue-wise, per (node, target-AA)).

Compares the model's per-node prediction to the DMS-derived label at every mapped
(cid, node_idx) in config.DMS_LABELS_JSON. Handles classification (3-class ord3 / binary),
regression, and distribution (expected-ΔΔG) heads; mutation_mode='ala' restricts to alanine,
else all measured target AAs are scored (evaluate() defaults to mode='all'). Used both
standalone and inside -m jinddg.train.train_model_single_mut (DMS-val early stopping / per-epoch EF+Spearman tracking).
Reports accuracy, macro-F1, per-class precision/recall, confusion matrix, binary AUROCs, and
(reg/dist) Spearman/Pearson + stab-enrichment EF@ratio%.

  srun -p gpu --gres=gpu:1 -c 4 --mem=16G \
    pixi run python -m jinddg.evaluation.eval_dms --ckpt runs/<run>/best.pt --split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

from jinddg import config as C
from jinddg.dataset import attach_if, attach_mpnn, collate, to_device
from jinddg.model import build_model, expected_ddg_from_logits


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
    n_cls = C.N_CLASSES                      # 3-class ordinal band
    labels = list(range(n_cls))
    names = C.CLASS_NAMES
    destab = n_cls - 1                       # most-destabilizing class index
    p, r, f, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    return {
        "n": int(len(yt)),
        "accuracy": float((yt == yp).mean()),
        "ordinal_mae": float(np.abs(yt - yp).mean()),   # off-by-2 worse than off-by-1
        "macro_f1": float(f.mean()),
        "per_class": {names[c]: {
            "precision": float(p[c]), "recall": float(r[c]),
            "f1": float(f[c]), "support": int(sup[c])} for c in labels},
        "confusion_matrix": cm.tolist(),       # rows=true, cols=pred
        "auroc_destab_vs_rest": _auroc((yt == destab).astype(int), pr[:, destab]),
        "auroc_stab_vs_rest": _auroc((yt == 0).astype(int), pr[:, 0]),
    }


@torch.no_grad()
def evaluate(model, cids, by_cid, device, cache_dir=C.GRAPH_CACHE,
             mode: str = "all", source: str = "dms", reg: bool = False,
             dist: tuple | None = None,
             enrich_thresh: float = -0.5, enrich_ratio: float = 10.0) -> dict:
    """Per-(node, target-AA) evaluation. Classification: model output [N,20,C]; each label
    carries node_idx + aa_idx + dms_class. reg=True: regression head [N,20,1] -> predicted
    ΔΔG; each label needs a continuous 'ddg'. dist=(lo,hi): distribution mode -- reduce the
    [N,20,d] bin logits to expected ΔΔG = softmax·bin_centers, then score exactly like reg.
    mode='ala' uses only alanine labels. source selects the graph/ESM cache: 'skempi'
    (meta-val), else DMS."""
    model.eval()
    reg = reg or (dist is not None)                  # distribution -> continuous (reg) scoring path
    skempi = (source == "skempi")
    want_torsion = hasattr(model, "tors_proj")       # EGNN(use_torsion) -> needs tors_feat
    want_bpf = hasattr(model, "bpf_proj")            # EGNN(use_bpf) -> needs bpf_feat
    want_mpnn = False   # the MPNNDist backbone was removed 2026-08-31
    want_if = hasattr(model, "if_proj")              # EGNN(use_if) -> needs IF log-probs
    y_true, y_pred, probs = [], [], []               # classification (+ binned, for reg)
    reg_pred, reg_true = [], []                       # continuous (reg only)
    cls_score, cls_ddg = [], []                       # ord3: P[destab]-P[stab] vs continuous ΔΔG
    per_ab = defaultdict(lambda: {"t": [], "p": []})
    per_ab_cont = defaultdict(lambda: {"p": [], "t": []})   # reg/dist: per-antibody continuous (pred,true) ΔΔG
    per_tgt = defaultdict(lambda: {"t": [], "p": []})
    # dist-only: per-target (per-cid) stab-enrichment inputs -- true ΔΔG + FULL ΔΔG bin distribution
    # (so EF@ratio% can be computed at MULTIPLE tail thresholds, e.g. -0.5 and -1.0, from one pass)
    enrich_per_cid = defaultdict(lambda: {"ddg": [], "prob": []})
    centers = None                                   # ΔΔG bin centers (set once; for tail-mass EF)
    used_cids = []
    for cid in cids:
        labs = by_cid.get(cid)
        if not labs:
            continue
        used_cids.append(cid)
        gp = C.skempi_graph_path(cid) if skempi else C.dms_graph_path(cid)
        d = torch.load(gp, map_location="cpu", weights_only=False)
        if want_torsion:
            from jinddg.dataset import attach_torsion
            attach_torsion(d, cid, dms=not skempi, required=True)
        if want_bpf:
            from jinddg.dataset import attach_bpf
            attach_bpf(d, cid, dms=not skempi, required=True)
        if want_mpnn:
            attach_mpnn(d, cid, dms=not skempi, required=True)
        if want_if:
            attach_if(d, cid, dms=not skempi, required=True,
                      want_unbound=getattr(model, "if_unbound", False))
        batch = to_device(collate([d]), device)
        out = model(batch)
        dist_prob = None
        if dist is not None:                         # [N,20,d] bin logits -> expected ΔΔG [N,20]
            dist_prob = F.softmax(out, dim=-1).cpu()  # keep full bin distribution for tail-mass
            _cen = dist[2] if len(dist) > 2 else None    # non-uniform bin centers (per-bin means) or None
            if centers is None:                          # NON-UNIFORM: use given centers; else uniform grid
                nb = dist_prob.shape[-1]
                centers = (np.asarray(_cen, dtype=float) if _cen is not None
                           else dist[0] + (np.arange(nb) + 0.5) * (dist[1] - dist[0]) / nb)
            out = expected_ddg_from_logits(out, dist[0], dist[1], centers=_cen)
        grid = out.reshape(out.shape[0], out.shape[1]).cpu() if reg else None   # [N,20] ddG
        prob = None if reg else F.softmax(out, dim=-1).cpu()                     # [N,20,C]
        for e in labs:
            mt = e.get("mt_aa", "A")
            if mode == "ala" and mt != "A":
                continue
            aa = e.get("aa_idx", C.AA_TO_IDX.get(mt, 0))
            if reg:
                if e.get("ddg") is None:
                    continue
                pv = float(grid[e["node_idx"], aa])      # predicted ΔΔG
                tv = float(e["ddg"])                     # measured ΔΔG
                # bin BOTH at the DMS-scale cutoffs for the 3-class report
                tcls = C.ddg_to_class(tv, lo=C.DDG_LO_DMS, hi=C.DDG_HI_DMS)
                pcls = C.ddg_to_class(pv, lo=C.DDG_LO_DMS, hi=C.DDG_HI_DMS)
                reg_pred.append(pv); reg_true.append(tv)
                y_true.append(tcls); y_pred.append(pcls)
                per_ab_cont[e["antibody"]]["p"].append(pv); per_ab_cont[e["antibody"]]["t"].append(tv)
                per_ab[e["antibody"]]["t"].append(tcls); per_ab[e["antibody"]]["p"].append(pcls)
                per_tgt[mt]["t"].append(tcls); per_tgt[mt]["p"].append(pcls)
                if dist_prob is not None:            # full ΔΔG bin distribution -> multi-threshold tail-mass EF
                    enrich_per_cid[cid]["ddg"].append(tv)
                    enrich_per_cid[cid]["prob"].append(dist_prob[e["node_idx"], aa].numpy())
            else:
                pv = prob[e["node_idx"], aa] if prob.dim() == 3 else prob[e["node_idx"]]
                pred = int(pv.argmax())
                y_true.append(int(e["dms_class"])); y_pred.append(pred)
                probs.append(pv.tolist())
                # ord3 stabilizer-ranking score = P[destab]-P[stab]; pooled Spearman vs continuous
                # DMS ΔΔG (when reg.json labels carry 'ddg'). higher score <-> more destabilizing.
                dd = e.get("ddg")
                if dd is not None:
                    cls_score.append(float(pv[-1] - pv[0])); cls_ddg.append(float(dd))
                per_ab[e["antibody"]]["t"].append(int(e["dms_class"]))
                per_ab[e["antibody"]]["p"].append(pred)
                per_tgt[mt]["t"].append(int(e["dms_class"])); per_tgt[mt]["p"].append(pred)
    if reg:
        m = _reg_metrics(reg_true, reg_pred, y_true, y_pred)
    else:
        m = compute_metrics(y_true, y_pred, probs)
        if cls_ddg:                                  # pooled Spearman(P[destab]-P[stab], DMS ΔΔG)
            from scipy.stats import spearmanr
            sp = (spearmanr(cls_score, cls_ddg).correlation
                  if len(cls_ddg) > 2 and np.std(cls_score) > 0 else float("nan"))
            m["spearman"] = float(sp) if sp == sp else float("nan")
    # AVG per-antibody Spearman (reg/dist): mean over antibodies of spearman(pred ΔΔG, true ΔΔG)
    # [[judge-by-average-spearman]]. Complements the pooled m["spearman"]; nan if <2 valid antibodies.
    if per_ab_cont:
        from scipy.stats import spearmanr as _spr
        # The INDIVIDUAL values are kept too (per_ab_spearman), not just their mean: pooling folds
        # into a leak-free OOF number and running the paired per-antibody Wilcoxon both need them,
        # and having them in the per-epoch history means an OOF epoch curve costs no extra forward
        # pass and no per-epoch checkpoint. Same filter/NaN handling as before, so avg_spearman is
        # bit-identical to the previous expression.
        _per: dict[str, float] = {}
        for _ab, v in per_ab_cont.items():
            if len(v["t"]) >= 4 and np.std(v["p"]) > 0:
                _r = _spr(v["p"], v["t"]).correlation
                if _r == _r:
                    _per[str(_ab)] = float(_r)
        m["per_ab_spearman"] = _per
        m["avg_spearman"] = float(np.mean(list(_per.values()))) if _per else float("nan")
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
    if dist is not None:                             # per-target MEAN stab-enrichment EF@ratio%
        # rank each target's cells by the tail-mass P[ΔΔG<T] for THAT threshold, take the top
        # ratio%, and report enrichment vs the target's base rate; mean over VALID targets.
        def _ef_at(T: float) -> dict:
            lt = centers < T
            # The tail mass is QUANTISED: no bin centre below T means the score is 0 for every
            # cell, argsort returns the input order and the EF is a meaningless constant. Under
            # g15 (lowest centre -0.39) that is true of -0.5, -0.55 and -1.0 alike. Report
            # nothing rather than a number that looks like a measurement.
            if not lt.any():
                return {}
            # one EF per VALID target (>=1 cell true<T), KEYED BY cid: enrichment is always reported
            # per antibody ([[enrichment-per-antibody-only]]), and keeping the individual values lets
            # a caller pool them across folds / put them in the per-epoch history.
            efs: dict = {}
            for c, d_ in enrich_per_cid.items():
                ddg = np.asarray(d_["ddg"])
                if not len(ddg):
                    continue
                base = float((ddg < T).mean())
                if base <= 0:
                    continue
                tail = np.asarray(d_["prob"])[:, lt].sum(1)   # P[ΔΔG < T]
                k = max(1, int(round(len(ddg) * enrich_ratio / 100.0)))
                order = np.argsort(-tail, kind="stable")      # most-stabilizing tail-mass first
                efs[str(c)] = float((ddg[order][:k] < T).mean() / base)
            return efs
        # Tracked every epoch. These three are nu15-era thresholds (-0.55 was its bin-0 edge) and
        # are kept for comparability with that generation's history; under g15 none of them selects
        # a bin, so all three come back NaN rather than a constant.
        for T, key in ((-0.5, "05"), (-1.0, "10"), (-0.55, "055")):
            efs = _ef_at(T)
            m[f"enrich_ef10_{key}"] = float(np.mean(list(efs.values()))) if efs else float("nan")
            m[f"enrich_n_{key}"] = len(efs)
            m[f"enrich_per_cid_{key}"] = efs          # per-antibody EFs behind the mean
        # back-compat: enrich_ef10 = EF at the passed enrich_thresh (default -0.5, = select metric)
        ef_def = _ef_at(enrich_thresh)
        m["enrich_ef10"] = float(np.mean(list(ef_def.values()))) if ef_def else float("nan")
        m["enrich_n_targets"] = len(ef_def)
    return m


def _reg_metrics(true_ddg, pred_ddg, y_true_cls, y_pred_cls) -> dict:
    """Regression metrics (Spearman/Pearson/MAE of predicted vs measured ΔΔG) PLUS the
    3-class report from binning both at the DMS cutoffs. AUROC scores use the continuous
    prediction: stab one-vs-rest uses -ΔΔG (low = stabilizing), destab uses +ΔΔG."""
    from scipy.stats import spearmanr, pearsonr
    if not pred_ddg:
        return {"n": 0, "spearman": float("nan"), "macro_f1": 0.0, "accuracy": 0.0}
    P = np.asarray(pred_ddg); T = np.asarray(true_ddg)
    yt = np.asarray(y_true_cls); yp = np.asarray(y_pred_cls)
    labels = [0, 1, 2]
    p, r, f, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    spear = spearmanr(P, T).correlation if len(P) > 2 and P.std() > 0 else float("nan")
    pears = pearsonr(P, T)[0] if len(P) > 2 and P.std() > 0 else float("nan")
    names = C.CLASS_NAMES
    return {
        "n": int(len(P)),
        "accuracy": float((yt == yp).mean()),
        "ordinal_mae": float(np.abs(P - T).mean()),     # continuous MAE (kcal/mol)
        "macro_f1": float(f.mean()),
        "spearman": float(spear) if spear == spear else float("nan"),
        "pearson": float(pears) if pears == pears else float("nan"),
        "per_class": {names[c]: {"precision": float(p[c]), "recall": float(r[c]),
                                 "f1": float(f[c]), "support": int(sup[c])} for c in labels},
        "confusion_matrix": cm.tolist(),
        "auroc_destab_vs_rest": _auroc((yt == 2).astype(int), P),
        "auroc_stab_vs_rest": _auroc((yt == 0).astype(int), -P),
    }


def print_metrics(tag: str, m: dict) -> None:
    if m.get("n", 0) == 0:
        print(f"[{tag}] no labels"); return
    print(f"[{tag}] n={m['n']}  acc={m['accuracy']:.3f}  "
          f"ordMAE={m['ordinal_mae']:.3f}  macroF1={m['macro_f1']:.3f}  "
          f"AUROC(destab)={m['auroc_destab_vs_rest']}  "
          f"AUROC(stab)={m['auroc_stab_vs_rest']}")
    names = list(m["per_class"].keys())      # the 3 ordinal classes
    for c in names:
        pc = m["per_class"][c]
        print(f"    {c:13s} P={pc['precision']:.3f} R={pc['recall']:.3f} "
              f"F1={pc['f1']:.3f} (n={pc['support']})")
    print(f"    confusion (rows=true {names}, cols=pred): "
          f"{m['confusion_matrix']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--split", choices=["val", "test", "both"], default=None,
                    help="which split to report (val == test; default both)")
    ap.add_argument("--exclude-json", default=None,
                    help="JSON with {'exclude_cids':[...]} (e.g. cache/skempi/dms_exclude.json) "
                         "-- drop those cids so base/finetuned are scored on the SAME DMS set")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    mode = cfg.data.mutation_mode
    # The scoring path must match the head, exactly as the trainer sets it up: a distribution head
    # emits [N,20,n_bins] and is reduced to an expected ΔΔG with the SCHEME'S OWN bin centers
    # (nu15 is non-uniform, so a uniform grid would bias every score). Without reg/dist the 15 bin
    # logits were read as 3 ordinal classes -- argmax returned a bin index compared against
    # dms_class, which is why this reported acc~0.03 and AUROC<0.5 on a good checkpoint.
    label_mode = cfg.data.label_mode
    reg_mode = label_mode == "reg"
    distribution_mode = label_mode == "distribution"
    _, dist_centers = (C.dist_bins(cfg.data.bin_scheme, cfg.data.dist_lo, cfg.data.dist_hi,
                                   cfg.model.n_classes) if distribution_mode else (None, None))
    dist_lh = (cfg.data.dist_lo, cfg.data.dist_hi, dist_centers) if distribution_mode else None
    # val and test are the SAME set (splits.py assigns every DMS complex to both -- there is no
    # holdout; the leak-free split is the antigen-cluster CV, not this one), so "both" reports the
    # identical numbers twice. Kept as a CLI flag only; the eval config section it used to read was
    # a single knob with no other effect and was removed.
    split_sel = a.split or "both"

    split = json.loads(C.SPLIT_JSON.read_text())
    if a.exclude_json:
        excl = set(json.loads(Path(a.exclude_json).read_text())["exclude_cids"])
        for k in ("val", "test"):
            if k in split:
                split[k] = [c for c in split[k] if c not in excl]
        print(f"[eval] excluded {len(excl)} cids from {a.exclude_json}; "
              f"val={len(split.get('val', []))} test={len(split.get('test', []))}")
    # A continuous head (reg / distribution) is scored against MEASURED ΔΔG, so it needs the
    # continuous label cache -- the 3-class file carries no 'ddg' and every label would be
    # skipped ("no labels"). Same rule the trainer applies before calling evaluate().
    cont_mode = reg_mode or distribution_mode
    dms_labels_path = C.REG_DMS_LABELS_JSON if cont_mode else C.DMS_LABELS_JSON
    if not dms_labels_path.exists():
        raise FileNotFoundError(
            f"{dms_labels_path} missing -- label_mode={label_mode} needs the continuous DMS "
            f"labels (jinddg/data/dms_mapping.py --reg)")
    by_cid = load_dms_labels(dms_labels_path)
    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = build_model(ckpt["model_kwargs"]).to(a.device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[eval] mutation_mode={mode}  labels={dms_labels_path.name}  "
          f"scoring={'continuous' if cont_mode else 'ord3'}")

    for name in (["val", "test"] if split_sel == "both" else [split_sel]):
        m = evaluate(model, split[name], by_cid, a.device, mode=mode,
                     reg=reg_mode, dist=dist_lh)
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
