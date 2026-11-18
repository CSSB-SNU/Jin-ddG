#!/usr/bin/env python3
"""Evaluate the single-mutation model on DMS mutations (per (node, target-AA) cell).

The head predicts a ΔΔG DISTRIBUTION, so every cell is reduced two ways and both are reported:
  * E[ΔΔG] = softmax . bin_centers -> Spearman / Pearson / MAE against the measured DMS ΔΔG,
    pooled and as the AVERAGE over per-antibody Spearmans (the headline bulk metric);
  * the stabilizing partial expectation E[ΔΔG < T] -> per-antibody enrichment EF@ratio%.

Used standalone and inside `-m jinddg.train.train_model_single_mut`, which calls evaluate() every
epoch for the per-epoch history. Nothing here selects a checkpoint: the trainer runs a fixed
schedule and the deployed epoch is chosen afterwards from the OOF curves.

  srun -p gpu --gres=gpu:1 -c 4 --mem=16G \
    pixi run python -m jinddg.evaluation.eval_dms --ckpt runs/<run>/ep5.pt --split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jinddg import config as C
from jinddg.dataset import attach_if, collate, to_device
from jinddg.model import build_model, expected_ddg_from_logits


def load_dms_labels(path=C.REG_DMS_LABELS_JSON) -> dict[str, list[dict]]:
    obj = json.loads(path.read_text())
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for x in obj["labels"]:
        by_cid[x["cid"]].append(x)
    return by_cid


@torch.no_grad()
def evaluate(model, cids, by_cid, device, dist,
             enrich_thresh: float = -0.5, enrich_ratio: float = 10.0) -> dict:
    """Per-(node, target-AA) evaluation of the distogram head.

    `dist` = (lo, hi, centers) -- the active bin scheme, exactly as the trainer built it. Each
    label needs a continuous 'ddg'; labels without one are skipped."""
    model.eval()
    want_if = hasattr(model, "if_proj")              # EGNN(use_if) -> needs IF log-probs
    pred, true = [], []                              # pooled continuous (pred, measured) ΔΔG
    per_ab = defaultdict(lambda: {"p": [], "t": []})         # per-antibody continuous pairs
    # per-cid stab-enrichment inputs: measured ΔΔG + the FULL bin distribution, so EF can be
    # computed at several tail thresholds from one pass
    enrich_per_cid = defaultdict(lambda: {"ddg": [], "prob": []})
    centers = np.asarray(dist[2], dtype=float)
    used_cids = []
    for cid in cids:
        labs = by_cid.get(cid)
        if not labs:
            continue
        used_cids.append(cid)
        d = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        if want_if:
            attach_if(d, cid, dms=True, required=True,
                      want_unbound=getattr(model, "if_unbound", False))
        batch = to_device(collate([d]), device)
        out = model(batch)                           # [N,20,n_bins]
        prob = F.softmax(out, dim=-1).cpu()          # keep the full distribution for tail mass
        grid = expected_ddg_from_logits(out, dist[0], dist[1], centers=dist[2]).cpu()  # [N,20]
        for e in labs:
            if e.get("ddg") is None:
                continue
            aa = e.get("aa_idx", C.AA_TO_IDX.get(e.get("mt_aa", "A"), 0))
            pv = float(grid[e["node_idx"], aa])      # predicted ΔΔG
            tv = float(e["ddg"])                     # measured ΔΔG
            pred.append(pv); true.append(tv)
            per_ab[e["antibody"]]["p"].append(pv); per_ab[e["antibody"]]["t"].append(tv)
            enrich_per_cid[cid]["ddg"].append(tv)
            enrich_per_cid[cid]["prob"].append(prob[e["node_idx"], aa].numpy())

    m = _cont_metrics(true, pred)
    # AVG per-antibody Spearman: the headline bulk metric -- the mean over antibodies of
    # spearman(pred ΔΔG, measured ΔΔG). The INDIVIDUAL values are kept too, not just their mean:
    # pooling folds into a leak-free OOF number and running the paired per-antibody Wilcoxon both
    # need them, and having them in the per-epoch history means an OOF epoch curve costs no extra
    # forward pass and no per-epoch checkpoint.
    from scipy.stats import spearmanr as _spr
    _per: dict[str, float] = {}
    for _ab, v in per_ab.items():
        if len(v["t"]) >= 4 and np.std(v["p"]) > 0:
            _r = _spr(v["p"], v["t"]).correlation
            if _r == _r:
                _per[str(_ab)] = float(_r)
    m["per_ab_spearman"] = _per
    m["avg_spearman"] = float(np.mean(list(_per.values()))) if _per else float("nan")
    m["cids"] = used_cids

    # per-antibody MEAN stab-enrichment EF@ratio%: rank each antibody's cells by the tail mass
    # P[ΔΔG<T] for THAT threshold, take the top ratio%, report enrichment over its base rate.
    def _ef_at(T: float) -> dict:
        lt = centers < T
        # The tail mass is QUANTISED: no bin centre below T means the score is 0 for every cell,
        # argsort returns the input order and the EF is a meaningless constant. Under ddg15 (lowest
        # centre -0.39) that is true of both -0.5 and -1.0. Report nothing rather than a number
        # that looks like a measurement.
        if not lt.any():
            return {}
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
            order = np.argsort(-tail, kind="stable")      # most-stabilizing tail mass first
            efs[str(c)] = float((ddg[order][:k] < T).mean() / base)
        return efs

    for T, key in ((-0.5, "05"), (-1.0, "10")):
        efs = _ef_at(T)
        m[f"enrich_ef10_{key}"] = float(np.mean(list(efs.values()))) if efs else float("nan")
        m[f"enrich_n_{key}"] = len(efs)
        m[f"enrich_per_cid_{key}"] = efs              # the per-antibody EFs behind the mean
    ef_def = _ef_at(enrich_thresh)                    # EF at the selection threshold
    m["enrich_ef10"] = float(np.mean(list(ef_def.values()))) if ef_def else float("nan")
    m["enrich_n_targets"] = len(ef_def)
    return m


def _cont_metrics(true_ddg, pred_ddg) -> dict:
    """Spearman / Pearson / MAE of predicted vs measured ΔΔG (kcal/mol), pooled over all cells."""
    from scipy.stats import pearsonr, spearmanr
    if not pred_ddg:
        return {"n": 0, "spearman": float("nan"), "pearson": float("nan"), "mae": float("nan")}
    P = np.asarray(pred_ddg); T = np.asarray(true_ddg)
    ok = len(P) > 2 and P.std() > 0
    spear = spearmanr(P, T).correlation if ok else float("nan")
    pears = pearsonr(P, T)[0] if ok else float("nan")
    return {
        "n": int(len(P)),
        "mae": float(np.abs(P - T).mean()),
        "spearman": float(spear) if spear == spear else float("nan"),
        "pearson": float(pears) if pears == pears else float("nan"),
    }


def _f(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.3f}"


def print_metrics(tag: str, m: dict) -> None:
    if m.get("n", 0) == 0:
        print(f"[{tag}] no labels"); return
    print(f"[{tag}] n={m['n']}  pooled rho={_f(m.get('spearman'))}  "
          f"avg per-ab rho={_f(m.get('avg_spearman'))}  "
          f"pearson={_f(m.get('pearson'))}  MAE={_f(m.get('mae'))}")
    print(f"    EF@10% [ddG<-0.5] {_f(m.get('enrich_ef10_05'))} (n={m.get('enrich_n_05')})  "
          f"[ddG<-1] {_f(m.get('enrich_ef10_10'))} (n={m.get('enrich_n_10')})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--split", choices=["val", "test", "both"], default=None,
                    help="which split to report (val == test; default both)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    # The head is reduced to an expected ΔΔG with the SCHEME'S OWN bin centers -- the bins are
    # non-uniform, so a uniform grid would bias every score.
    _, dist_centers = C.dist_bins(cfg.data.bin_scheme, cfg.data.dist_lo, cfg.data.dist_hi,
                                  cfg.model.n_classes)
    dist_lh = (cfg.data.dist_lo, cfg.data.dist_hi, dist_centers)
    # val and test are the SAME set (splits.py assigns every DMS complex to both -- there is no
    # holdout; the leak-free split is the antigen-cluster CV, not this one), so "both" reports the
    # identical numbers twice.
    split_sel = a.split or "both"

    split = json.loads(C.SPLIT_JSON.read_text())
    if not C.REG_DMS_LABELS_JSON.exists():
        raise FileNotFoundError(
            f"{C.REG_DMS_LABELS_JSON} missing -- the distogram head is scored against MEASURED "
            f"ΔΔG, so it needs the continuous DMS labels (jinddg/data/dms_mapping.py --reg)")
    by_cid = load_dms_labels(C.REG_DMS_LABELS_JSON)
    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = build_model(ckpt["model_kwargs"]).to(a.device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[eval] labels={C.REG_DMS_LABELS_JSON.name}  bin_scheme={cfg.data.bin_scheme}")

    for name in (["val", "test"] if split_sel == "both" else [split_sel]):
        m = evaluate(model, split[name], by_cid, a.device, dist_lh)
        print_metrics(name, m)
        for ab, rho in sorted(m["per_ab_spearman"].items()):
            print(f"      {ab:24s} rho={rho:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
