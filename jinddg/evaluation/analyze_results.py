#!/usr/bin/env python3
"""Thorough analysis of the model on DMS.

Per residue we have: model mutation score s_prob = P[destab]-P[stab] (higher
=> more destabilizing) and the experimental ddG = -RT ln(relative_affinity).
A STABILIZER is a residue whose mutation has ddG < 0 (mutation tightens binding).
The model's 'stabilizing score' is -s_prob = P[stab]-P[destab] (higher => more stabilizing).
(In mutation_mode='all' the score/ddG are at the measured mutant AA column, not alanine.)

Reports, PER ANTIBODY and OVERALL (and per antigen target):
  - Spearman / Pearson (s_prob vs ddG)
  - stabilizer base rate, AUROC & AUPRC for stabilizer detection
  - Enrichment Factor EF@k% = (stabilizer precision in top-k% by stabilizing score)
    / base rate;  plus top-K precision/recall at K = #stabilizers
  - AUROC for strong destabilizer (ddG>=0.85)
  - 3-class accuracy / macro-F1 / ordinal-MAE on the measured residues
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from jinddg import config as C
from jinddg.dataset import attach_atoms, attach_esm, collate, to_device
from jinddg.egnn import build_model


def dms_mutation_rel(df):
    df = df[df["mt_aa"] != df["wt_aa"]]
    agg = defaultdict(lambda: {"rels": [], "nb": False})
    for _, r in df.iterrows():
        if not str(r["position"]).isdigit():
            continue
        k = (r["antibody_dir"], int(r["position"]), r["mt_aa"])
        if r["binding_status"] == "non_binding":
            agg[k]["nb"] = True
        elif r["binding_status"] == "measured" and r["relative_affinity"]:
            try:
                agg[k]["rels"].append(float(r["relative_affinity"]))
            except ValueError:
                pass
    return {k: ((sum(v["rels"]) / len(v["rels"])) if v["rels"] else None, v["nb"])
            for k, v in agg.items()}


def ef_topk(stab, stab_score, frac):
    """Enrichment factor and precision among the top-frac by stabilizing score."""
    n = len(stab)
    k = max(1, int(round(frac * n)))
    order = np.argsort(-stab_score)          # most-stabilizing predicted first
    prec = stab[order[:k]].mean()
    base = stab.mean()
    return (prec / base if base > 0 else float("nan")), prec, k


def block(rows):
    """All metrics for a set of residues (list of dicts s_prob/ddg/pred/true)."""
    n = len(rows)
    y = np.array([r["ddg"] for r in rows])
    sp = np.array([r["s_prob"] for r in rows])       # destabilizing direction
    stab = (y < 0).astype(int)                        # ddG<0 = stabilizer
    base = stab.mean() if n else float("nan")
    m = {"n": n, "n_stab": int(stab.sum()), "base_rate": base,
         "tgt": rows[0].get("tgt", "-") if rows else "-"}
    if n >= 4:
        m["spearman"] = spearmanr(sp, y).correlation
        m["pearson"] = pearsonr(sp, y)[0]
    sscore = -sp                                       # stabilizing direction
    if 0 < stab.sum() < n:
        m["auroc_stab"] = roc_auc_score(stab, sscore)
        m["auprc_stab"] = average_precision_score(stab, sscore)
    dest = (y >= 0.85).astype(int)
    if 0 < dest.sum() < n:
        m["auroc_destab"] = roc_auc_score(dest, sp)
    if n >= 5 and stab.sum() > 0:
        for fr in (0.25, 0.5):
            ef, prec, k = ef_topk(stab, sscore, fr)
            m[f"EF@{int(fr*100)}"] = ef
            m[f"prec@{int(fr*100)}"] = prec
        # K = number of stabilizers (ideal cut)
        K = int(stab.sum())
        order = np.argsort(-sscore)
        m["prec@Kstab"] = stab[order[:K]].mean()
        m["recall@Kstab"] = stab[order[:K]].sum() / K
        m["EF@Kstab"] = m["prec@Kstab"] / base if base > 0 else float("nan")
    # 3-class on measured (using model argmax pred vs true class from ddG bins)
    pred = np.array([r["pred"] for r in rows])
    true = np.array([C.ddg_to_class(d) for d in y])
    m["acc"] = float((pred == true).mean())
    m["ord_mae"] = float(np.abs(pred - true).mean())
    m["macro_f1"] = float(f1_score(true, pred, labels=[0, 1, 2],
                                   average="macro", zero_division=0))
    return m


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    mode = cfg.data.mutation_mode
    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = build_model(ckpt["model_kwargs"]).to(a.device).eval()
    model.load_state_dict(ckpt["model_state"])
    want_atoms = hasattr(model, "elem_embed")        # HierEGNN -> needs atom inputs
    want_esm = hasattr(model, "esm_proj")            # EGNN(use_esm) -> needs esm_feat

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    if mode == "ala":
        labels = [x for x in labels if x.get("mt_aa", "A") == "A"]
    avals = dms_mutation_rel(pd.read_csv(C.DMS_CSV, dtype=str).fillna(""))
    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)

    rows = []
    for cid, labs in by_cid.items():
        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        if want_atoms:
            attach_atoms(g, cid, dms=True, required=True)
        if want_esm:
            attach_esm(g, cid, dms=True, required=True)
        b = to_device(collate([g]), a.device)
        logits = model(b).cpu()
        probs = F.softmax(logits, dim=-1)
        for e in labs:
            ni = e["node_idx"]
            aa = e.get("aa_idx", 0)
            pv = probs[ni, aa] if probs.dim() == 3 else probs[ni]
            rel, nb = avals.get((e["antibody"], e["position"], e.get("mt_aa", "A")),
                                (None, False))
            if rel is None or rel <= 0:
                continue                                # need finite ddG
            rows.append({"ab": e["antibody"], "tgt": C.DMS_TARGET.get(e["antibody"], "?"),
                         "s_prob": float(pv[2] - pv[0]),
                         "ddg": -C.RT * math.log(rel),
                         "pred": int(pv.argmax())})

    def show(tag, m):
        def g(k, f="{:+.3f}"):
            return f.format(m[k]) if k in m and m[k] == m[k] else "  -  "
        # tab-separated so it pastes cleanly into a table
        print("\t".join([tag, m.get("tgt", "-"), f"{m['n']}", f"{m['n_stab']}",
                         f"{m['base_rate']*100:.1f}", g('spearman'), g('pearson'),
                         g('auroc_stab'), g('auroc_destab'), g('auprc_stab'),
                         g('EF@25', '{:.2f}'), g('EF@50', '{:.2f}'),
                         g('recall@Kstab', '{:.2f}'), g('acc', '{:.3f}'),
                         g('ord_mae', '{:.3f}'), g('macro_f1', '{:.3f}')]))

    print(f"checkpoint: {a.ckpt}\n")
    header = ["antibody", "target", "n", "n_stab", "stab%", "Spearman", "Pearson",
              "AUROCstab", "AUROCdestab", "AUPRCstab", "EF@25", "EF@50", "recall@K",
              "acc", "ordMAE", "macroF1"]
    print("\t".join(header))
    show("ALL", block(rows))
    byab = defaultdict(list)
    for r in rows:
        byab[r["ab"]].append(r)
    sps, ef25, ef50 = [], [], []
    for ab in sorted(byab, key=lambda a: (C.DMS_TARGET.get(a, "?"), a)):
        mb = block(byab[ab])
        show(ab, mb)
        if mb.get("spearman") == mb.get("spearman") and "spearman" in mb:
            sps.append(mb["spearman"])
        if "EF@25" in mb and mb["EF@25"] == mb["EF@25"]:
            ef25.append(mb["EF@25"])
        if "EF@50" in mb and mb["EF@50"] == mb["EF@50"]:
            ef50.append(mb["EF@50"])
    print(f"\nmean per-antibody: Spearman={np.mean(sps):+.3f}  "
          f"EF@25%={np.mean(ef25):.2f}  EF@50%={np.mean(ef50):.2f}  "
          f"(over {len(sps)} antibodies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
