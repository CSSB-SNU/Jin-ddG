#!/usr/bin/env python3
"""Correlate the model's per-residue mutation score with the actual DMS continuous value.

Classification/ordinal head: score (per residue) = -1*out[0] + 1*out[2] (out[0]=stabilizing,
out[2]=destabilizing), from raw LOGITS and, separately, softmax PROBABILITIES. In distribution
mode the score is instead the expected ΔΔG = softmax·bin_centers (s_logit==s_prob). Only when
mutation_mode='ala' is scoring restricted to alanine; otherwise every measured mt_aa is scored.
The experimental value is the mutation's ddG = -RT*ln(relative_affinity); non_binding has no finite ddG
and is excluded from Pearson (counted separately). Reports Pearson & Spearman,
pooled across all residues and averaged per-antibody.

  srun ... python eval_correlation.py --ckpt runs/v3_.../best.pt
"""
from __future__ import annotations

import argparse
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
from dataset import attach_ab_plm, attach_atoms, attach_esm, collate, to_device
from egnn import build_model, expected_ddg_from_logits


def dms_mutation_value(df):
    """(antibody, position, wt_aa, mt_aa) -> (mean_relative_affinity | None, non_binding).

    wt_aa is part of the key on purpose: a DMS *position* number recurs across the H and L
    chains (and CDRs) for DIFFERENT physical residues, so keying on (antibody, position, mt)
    alone is chain-BLIND and merges chemically unrelated mutations. The measured ΔΔG ground
    truth is taken from reg.json (see reg_dms_truth); this map is used only for the
    non_binding flag of non-measured cells."""
    df = df[df["mt_aa"] != df["wt_aa"]]
    agg = defaultdict(lambda: {"rels": [], "nb": False})
    for _, r in df.iterrows():
        if not str(r["position"]).isdigit():
            continue
        key = (r["antibody_dir"], int(r["position"]), r["wt_aa"], r["mt_aa"])
        if r["binding_status"] == "non_binding":
            agg[key]["nb"] = True
        elif r["binding_status"] == "measured" and r["relative_affinity"]:
            try:
                agg[key]["rels"].append(float(r["relative_affinity"]))
            except ValueError:
                pass
    out = {}
    for k, v in agg.items():
        rel = (sum(v["rels"]) / len(v["rels"])) if v["rels"] else None
        out[k] = (rel, v["nb"])
    return out


def reg_dms_truth():
    """(cid, chain, label_seq, mt_aa) -> measured DMS ΔΔG, from the chain-aware, identity-
    verified reg labels (config.REG_DMS_LABELS_JSON / data_prep.dms_mapping --reg). This is
    the authoritative ground truth; do NOT recompute it chain-blind from DMS_CSV."""
    labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = labs["labels"] if isinstance(labs, dict) else labs
    return {(e["cid"], e["chain"], int(e["label_seq"]), e["mt_aa"]): float(e["ddg"])
            for e in labs}


def report(tag, x, y):
    if len(x) < 3:
        print(f"  [{tag}] n={len(x)} (too few)"); return
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    print(f"  [{tag}] n={len(x)}  Pearson r={pr:+.3f} (p={pp:.1e})  "
          f"Spearman rho={sr:+.3f} (p={sp:.1e})")


def plot_per_antibody(meas, path, score_key="s_prob"):
    """Per-antibody (per-sample) scatter grid: model score vs DMS ddG. `meas` = list of
    {ab, <score_key>, ddg}. One subplot per antibody, ordered by antigen target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    per_ab = defaultdict(list)
    for r in meas:
        per_ab[r["ab"]].append(r)
    abs_sorted = sorted(per_ab, key=lambda ab: (C.DMS_TARGET.get(ab, "?"), ab))
    ncol = 5
    nrow = math.ceil(len(abs_sorted) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.1 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for i, ab in enumerate(abs_sorted):
        v = per_ab[ab]
        x = np.array([r[score_key] for r in v])
        y = np.array([r["ddg"] for r in v])
        ax = axes[i]
        ax.scatter(x, y, s=14, alpha=0.55, color="#2b6cb0", edgecolor="none")
        tgt = C.DMS_TARGET.get(ab, "?")
        name = ab.split("_", 1)[-1][:16]
        if len(v) >= 4 and x.std() > 0:
            sr = spearmanr(x, y).correlation
            pr = pearsonr(x, y)[0]
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, m * xs + b, "r-", lw=1.3)
            ax.set_title(f"{name} [{tgt}]\nrho={sr:+.2f} r={pr:+.2f} n={len(v)}", fontsize=8)
        else:
            ax.set_title(f"{name} [{tgt}] n={len(v)}", fontsize=8)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.tick_params(labelsize=6)
    for j in range(len(abs_sorted), len(axes)):
        axes[j].axis("off")
    px = np.array([r[score_key] for r in meas]); py = np.array([r["ddg"] for r in meas])
    fig.suptitle("Per-antibody: model score (-P[stab]+P[destab]) vs DMS dDG   |   pooled "
                 f"Pearson r={pearsonr(px, py)[0]:+.3f}, Spearman rho="
                 f"{spearmanr(px, py).correlation:+.3f}", fontsize=11)
    fig.supxlabel("model score")
    fig.supylabel("DMS dDG = -RT ln(rel. affinity)  [kcal/mol]")
    fig.tight_layout(rect=[0.01, 0.01, 1, 0.97])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    print(f"[plot] saved per-antibody grid ({len(abs_sorted)} subplots) -> {path}")


def plot_pooled(meas, path, score_key="s_prob"):
    """Single pooled scatter (all residues), coloured by antigen target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    x = np.array([r[score_key] for r in meas])
    y = np.array([r["ddg"] for r in meas])
    targets = sorted({C.DMS_TARGET.get(r["ab"], "?") for r in meas})
    cmap = plt.cm.get_cmap("tab20", len(targets))
    tcol = {t: cmap(i) for i, t in enumerate(targets)}
    pr, pp = pearsonr(x, y); sr, sp = spearmanr(x, y)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for t in targets:
        idx = [i for i, r in enumerate(meas) if C.DMS_TARGET.get(r["ab"], "?") == t]
        ax.scatter(x[idx], y[idx], s=20, alpha=0.6, color=tcol[t],
                   edgecolor="none", label=f"{t} (n={len(idx)})")
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, m * xs + b, "k-", lw=2,
            label=f"fit: Pearson r={pr:+.3f} (p={pp:.1e})\nSpearman rho={sr:+.3f}")
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.axvline(0, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("model score  (-P[stab] + P[destab])")
    ax.set_ylabel("DMS experimental dDG = -RT ln(rel. affinity)  [kcal/mol]")
    ax.set_title(f"All DMS residues (n={len(meas)}): model score vs DMS dDG")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[plot] saved pooled scatter -> {path}")


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--plot", default=None,
                    help="save the per-antibody subplot grid PNG to this path")
    ap.add_argument("--plot-total", default=None,
                    help="save a single pooled scatter (all residues) PNG to this path")
    ap.add_argument("--exclude-json", default=None,
                    help="JSON with {'exclude_cids':[...]} (e.g. cache/skempi/dms_exclude.json) "
                         "-- drop those DMS complexes (leakage-free SKEMPI eval)")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    mode = cfg.data.mutation_mode

    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = build_model(ckpt["model_kwargs"]).to(a.device).eval()
    model.load_state_dict(ckpt["model_state"])
    # distribution mode: score = expected ΔΔG (softmax·bin_centers), a continuous value
    # directly comparable to DMS ΔΔG (so s_logit==s_prob==pred ΔΔG, NOT P[destab]-P[stab]).
    is_dist = cfg.data.label_mode == "distribution"
    d_lo, d_hi = float(cfg.data.dist_lo), float(cfg.data.dist_hi)
    want_atoms = hasattr(model, "elem_embed")        # HierEGNN -> needs atom inputs
    want_esm = hasattr(model, "esm_proj")            # EGNN(use_esm) -> needs esm_feat
    want_ab_plm = hasattr(model, "ab_proj")          # EGNN(use_ab_plm) -> needs ab_feat/ab_mask
    want_torsion = hasattr(model, "tors_proj")       # EGNN(use_torsion) -> needs tors_feat

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    if mode == "ala":
        labels = [x for x in labels if x.get("mt_aa", "A") == "A"]
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    avals = dms_mutation_value(df)     # chain-aware; used only for the non_binding flag
    reg = reg_dms_truth()              # authoritative measured ΔΔG (chain-aware, identity-verified)
    print(f"[corr] mutation_mode={mode}  labels={len(labels)}")

    by_cid = defaultdict(list)
    for x in labels:
        by_cid[x["cid"]].append(x)

    if a.exclude_json:
        excl = set(json.loads(Path(a.exclude_json).read_text())["exclude_cids"])
        dropped = [c for c in by_cid if c in excl]
        for c in dropped:
            del by_cid[c]
        print(f"[corr] excluded {len(dropped)} DMS complexes {sorted(dropped)} "
              f"({a.exclude_json}); {len(by_cid)} complexes remain", flush=True)

    rows = []   # dict per labeled residue
    n_nb = n_norel = 0
    for cid, labs in by_cid.items():
        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        if want_atoms:
            attach_atoms(g, cid, dms=True, required=True)
        if want_esm:
            attach_esm(g, cid, dms=True, required=True)
        if want_ab_plm:
            attach_ab_plm(g, cid, model.ab_plm_model, dms=True, required=True)
        if want_torsion:
            from dataset import attach_torsion
            attach_torsion(g, cid, dms=True, required=True)
        b = to_device(collate([g]), a.device)
        logits = model(b).cpu()
        exp_grid = expected_ddg_from_logits(logits, d_lo, d_hi) if is_dist else None  # [N,20]
        probs = None if is_dist else F.softmax(logits, dim=-1)
        for e in labs:
            ni = e["node_idx"]
            aa = e.get("aa_idx", 0)
            if is_dist:                                  # score = predicted (expected) ΔΔG
                s_logit = s_prob = float(exp_grid[ni, aa])
            else:
                lg = logits[ni, aa] if logits.dim() == 3 else logits[ni]
                pr = probs[ni, aa] if probs.dim() == 3 else probs[ni]
                s_logit = float(-lg[0] + lg[2])
                s_prob = float(-pr[0] + pr[2])
            # measured ΔΔG from reg.json (chain-aware); avals only for the non_binding flag
            ddg = reg.get((e["cid"], e["chain"], int(e["label_seq"]), e.get("mt_aa", "A")))
            _, nb = avals.get((e["antibody"], int(e["position"]), e["wt_aa"], e.get("mt_aa", "A")),
                              (None, False))
            if ddg is None:
                if nb:
                    n_nb += 1
                else:
                    n_norel += 1
            rows.append({"ab": e["antibody"], "s_logit": s_logit,
                         "s_prob": s_prob, "ddg": ddg, "nb": nb})

    meas = [r for r in rows if r["ddg"] is not None]
    print(f"checkpoint: {a.ckpt}")
    print(f"labeled residues: {len(rows)}  | with finite ddG (measured): {len(meas)}"
          f"  | non_binding (excluded): {n_nb}  | no-rel: {n_norel}")

    print("\n=== POOLED correlation (model alanine-score vs DMS ddG) ===")
    report("logit-score", [r["s_logit"] for r in meas], [r["ddg"] for r in meas])
    report("prob-score ", [r["s_prob"] for r in meas], [r["ddg"] for r in meas])

    # per-antibody Spearman (controls for antibody-level offset), then mean
    per = defaultdict(list)
    for r in meas:
        per[r["ab"]].append(r)
    rhos_l, rhos_p = [], []
    print("\n=== per-antibody Spearman (logit-score) ===")
    for ab in sorted(per):
        v = per[ab]
        if len(v) < 4:
            print(f"  {ab:24s} n={len(v)} (skip)"); continue
        rl = spearmanr([r["s_logit"] for r in v], [r["ddg"] for r in v]).correlation
        rp = spearmanr([r["s_prob"] for r in v], [r["ddg"] for r in v]).correlation
        rhos_l.append(rl); rhos_p.append(rp)
        print(f"  {ab:24s} n={len(v):3d}  rho={rl:+.3f}")
    if rhos_l:
        print(f"\nmean per-antibody Spearman: logit={np.mean(rhos_l):+.3f}  "
              f"prob={np.mean(rhos_p):+.3f}  (over {len(rhos_l)} antibodies)")

    if a.plot:
        plot_per_antibody(meas, a.plot)
    if a.plot_total:
        plot_pooled(meas, a.plot_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
