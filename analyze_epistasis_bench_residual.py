#!/usr/bin/env python3
"""Correlate each external ddG predictor's PREDICTED epistasis residual with the TRUE (experimental)
epistasis residual, for BA-DDG / BA-cycle / Prompt-DDG.

For every multi-point-mutation combo (adali_landscape / DMS-multi / de-novo design):

  ε_model = ΔΔG_multi^model  −  A_model ,   A_model = Σ_i ΔΔG_single_i^model
            ΔΔG_multi^model  = the model's DIRECT multi-mutation prediction   (bench/per_model/epi_{model}.csv)
            ΔΔG_single_i^model = the model's stored single-point prediction    (bench/per_model/{model}.csv,
                                 keyed by (cid,node_idx,aa_idx); SAME leak-aware folds as the multi run)

  ε_true  = ΔΔG_multi^exp  −  A_exp ,        A_exp = Σ_i ΔΔG_single_i^exp   (DMS singles, dms_labels_reg.json)
            RULE (mirrors analyze_epistasis_true_residual.py): if ANY constituent single is NON-BINDING
            the additive A_exp is treated as NON-BINDING = per-antibody censoring cap (max ΔΔG over that
            antibody's binders). If any constituent single is UNMEASURED (absent from DMS singles), OR any
            constituent lacks a stored model single prediction, ε is undefined -> skip.

Categories:  A = every constituent single is a measured binder (A_exp = Σ single, clean sum on both sides);
             B = >=1 constituent non-binding (A_exp = non-binding cap);   C/missing = skipped.

Standing rules honoured:
  * scatter axes = X predicted (ε_model), Y experimental (ε_true)  [scatter-axis-convention]
  * binders only: multi combos with binding==0 excluded entirely     [exclude-unbound-default]
  * leak-aware: multi predictions that leak into SKEMPI CV excluded from ρ (greyed)  [epistasis-bench-leak-aware]
  * per-target grid = FIXED canonical antibody placement (config.EPISTASIS_AB_ORDER) [epistasis-3x3-fixed-ab-order]

Writes, per model, to figures/best_v2/epistasis/bench/{ba_ddg,ba_cycle,prompt-ddg}/:
  epistasis_residual_pooled.png   pooled ε_model vs ε_true, coloured by n_mut (B ringed red)
  epistasis_residual_perab.png    per-antibody 3x3 canonical grid, datasets merged per antibody

  srun -p cpu -c 2 --mem=8G -t 15 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u analyze_epistasis_bench_residual.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

OUT_ROOT = C.HERE / "figures" / "best_v2" / "epistasis" / "bench"
# (csv key, display title, output subdir, single-pred CSV, epistasis multi CSV)
ENGINES = [
    ("ba_ddg", "BA-DDG", "ba_ddg",
     C.HERE / "bench/per_model/ba_ddg.csv", C.HERE / "bench/per_model/epi_ba_ddg.csv"),
    ("ba_cycle", "BA-cycle", "ba_cycle",
     C.HERE / "bench/per_model/ba_cycle.csv", C.HERE / "bench/per_model/epi_ba_cycle.csv"),
    ("prompt_ddg", "Prompt-DDG", "prompt-ddg",
     C.HERE / "bench/per_model/prompt_ddg.csv", C.HERE / "bench/per_model/epi_prompt_ddg.csv"),
]
SRC_DISP = {"multi": "DMS_multi", "design": "DMS_design", "adali_landscape": "Adali"}


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def _stats(x, y):
    if len(x) < 4:
        return float("nan"), float("nan"), len(x)
    return spearmanr(x, y).correlation, pearsonr(x, y)[0], len(x)


def single_status_maps():
    """(binder_ddg{(cid,node,aa):ddg}, nonbinding_set{(cid,node,aa)}) from the DMS single labels."""
    reg = json.loads(C.REG_DMS_LABELS_JSON.read_text())["labels"]
    binder = {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])): float(r["ddg"]) for r in reg}
    dms = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    nonbind = {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])) for r in dms} - set(binder)
    return binder, nonbind


def load_single_preds(path):
    """{(cid,node_idx,aa_idx): model single ΔΔG}."""
    df = pd.read_csv(path)
    return {(str(r.cid), int(r.node_idx), int(r.aa_idx)): float(r.ddg)
            for r in df.itertuples(index=False) if not math.isnan(r.ddg)}


def build_records(engine_key, single_csv, epi_csv, combos_by_cid, binder, nonbind, cap):
    """Return DataFrame [ab, src, n_mut, binding, leak, eps_model, eps_true, category]."""
    S = load_single_preds(single_csv)
    epi = pd.read_csv(epi_csv).dropna(subset=["ddg"])
    multi_pred = {str(r.combo_id): (float(r.ddg), bool(r.leak)) for r in epi.itertuples(index=False)}

    recs = []
    cov = defaultdict(int)
    for cid, combos in combos_by_cid.items():
        for c in combos:
            if c["n_mut"] < 2:
                continue
            if int(c.get("binding", 1)) != 1:                     # exclude unbound multis (standing)
                cov["unbound_multi"] += 1
                continue
            hit = multi_pred.get(c["combo_id"])
            if hit is None:                                       # model didn't score this combo
                cov["no_multi_pred"] += 1
                continue
            model_multi, leak = hit
            cons = [(cid, int(m["node_idx"]), int(m["aa_idx"])) for m in c["muts"]]
            if any(k not in S for k in cons):                     # model missing a constituent single
                cov["model_missing_const"] += 1
                continue
            a_model = float(sum(S[k] for k in cons))
            # experimental additive
            if any((k not in binder) and (k not in nonbind) for k in cons):
                cov["C_unmeasured"] += 1
                continue
            if any(k in nonbind for k in cons):
                a_exp = cap[c["ab"]]; category = "B"              # additive is non-binding -> cap
            else:
                a_exp = float(sum(binder[k] for k in cons)); category = "A"
            eps_model = model_multi - a_model
            eps_true = float(c["ddg_exp"]) - a_exp
            recs.append((c["ab"], c["src"], int(c["n_mut"]), int(c.get("binding", 1)),
                         bool(leak), eps_model, eps_true, category))
            cov[category] += 1
    df = pd.DataFrame(recs, columns=["ab", "src", "n_mut", "binding", "leak",
                                     "eps_model", "eps_true", "category"])
    return df, cov


def _diag(ax, lims):
    ax.plot(lims, lims, ls="--", lw=0.8, color="0.5", zorder=0)
    ax.axhline(0, c="0.75", lw=0.6, zorder=0); ax.axvline(0, c="0.75", lw=0.6, zorder=0)


def _sym_lims(x, y):
    v = np.concatenate([x, y])
    lo, hi = np.nanpercentile(v, 1), np.nanpercentile(v, 99)
    pad = 0.06 * (hi - lo + 1e-9)
    return [lo - pad, hi + pad]


def plot_pooled(df, title, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lf = df[~df.leak]                                             # leak-free binders (ρ subset)
    lk = df[df.leak]
    if not len(lf):
        print(f"[{title}] pooled: no leak-free records, skip", flush=True)
        return
    x, y = lf.eps_model.values, lf.eps_true.values
    lims = _sym_lims(np.concatenate([x, lk.eps_model.values]) if len(lk) else x,
                     np.concatenate([y, lk.eps_true.values]) if len(lk) else y)
    vmax = max(2, int(np.nanpercentile(df.n_mut, 98)))

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    _diag(ax, lims)
    if len(lk):
        ax.scatter(lk.eps_model, lk.eps_true, s=10, marker="x", color="0.72", lw=0.6,
                   label=f"leaking (excl. from ρ, n={len(lk)})", zorder=1)
    sc = ax.scatter(x, y, c=lf.n_mut.values, cmap="viridis", vmin=1, vmax=vmax,
                    s=16, alpha=0.8, linewidths=0, zorder=3)
    b = lf.category.values == "B"
    if b.any():
        ax.scatter(x[b], y[b], facecolors="none", edgecolors="red", s=30, lw=0.6, zorder=4,
                   label=f"non-binding additive (B, n={int(b.sum())})")
    rho, r, n = _stats(x, y)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("predicted epistasis residual   ε_model = ΔΔG_multi − Σ single (model)")
    ax.set_ylabel("experimental epistasis residual   ε_true = ΔΔG_multi − Σ single (exp)")
    ax.set_title(f"{title} — epistasis residual (pooled, binders, leak-free)", fontsize=11)
    txt = (f"A+B: ρ={rho:+.3f}  r={r:+.3f}  n={n}"
           if b.any() else f"ρ={rho:+.3f}  r={r:+.3f}  n={n}")
    if b.any():
        rA, _, nA = _stats(x[~b], y[~b])
        txt += f"\nA only: ρ={rA:+.3f}  n={nA}"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    if len(lk) or b.any():
        ax.legend(loc="lower right", fontsize=7, framealpha=0.85)
    fig.colorbar(sc, ax=ax, label="n_mut (# point mutations)", fraction=0.046, pad=0.04)
    fig.tight_layout()
    p = outdir / "epistasis_residual_pooled.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"[{title}] pooled: ρ={rho:+.3f} r={r:+.3f} n={n} "
          f"({'A+B' if b.any() else 'A only'}, leaking excl {len(lk)}) -> {p}", flush=True)


def plot_perab(df, title, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    present = set(df.ab.unique())
    order = C.EPISTASIS_AB_ORDER + [ab for ab in sorted(present) if ab not in C.EPISTASIS_AB_ORDER]
    vmax = max(2, int(np.nanpercentile(df.n_mut, 98)))
    norm = Normalize(vmin=1, vmax=vmax); cmap = plt.cm.viridis
    lims = _sym_lims(df.eps_model.values, df.eps_true.values)

    ncol = 3; nrow = math.ceil(len(order) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 4.0 * nrow), squeeze=False)
    axes = axes.flatten()
    for i, ab in enumerate(order):
        ax = axes[i]
        if ab not in present:
            ax.axis("off"); continue
        da = df[df.ab == ab]
        tgt = C.DMS_TARGET.get(ab, "?"); name = ab.split("_", 1)[-1][:16]
        srcs = "+".join(SRC_DISP.get(s, s) for s in sorted(da.src.unique()))
        _diag(ax, lims)
        if bool(da.leak.all()):
            ax.scatter(da.eps_model, da.eps_true, s=12, marker="x", color="0.72", lw=0.6)
            lab = "LEAKING (excl.)"
        else:
            lk = da[da.leak]; bind = da[~da.leak]
            if len(lk):
                ax.scatter(lk.eps_model, lk.eps_true, s=9, marker="x", color="0.8", lw=0.5)
            ax.scatter(bind.eps_model, bind.eps_true, c=bind.n_mut, cmap=cmap, norm=norm,
                       s=15, alpha=0.8, linewidths=0)
            b = bind.category.values == "B"
            if b.any():
                ax.scatter(bind.eps_model.values[b], bind.eps_true.values[b], facecolors="none",
                           edgecolors="red", s=26, lw=0.5)
            rho, r, nn = _stats(bind.eps_model.values, bind.eps_true.values)
            lab = f"ρ={rho:+.3f} r={r:+.3f} n={nn}"
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal", "box")
        ax.set_title(f"{name} [{tgt}]  [{srcs}]\n{lab}", fontsize=8.5)
        ax.tick_params(labelsize=6)
    for j in range(len(order), len(axes)):
        axes[j].axis("off")
    b_note = "; B (non-binding additive) ringed red" if (df.category == "B").any() else \
             "; measured-binder additive only (non-binding excluded)"
    fig.suptitle(f"{title} — epistasis residual per antibody (datasets merged)\n"
                 f"X = predicted ε (ΔΔG_multi − Σ single),  Y = experimental ε; binders, leaking greyed"
                 f"{b_note}", fontsize=12)
    fig.supxlabel("predicted epistasis residual  ε_model")
    fig.supylabel("experimental epistasis residual  ε_true")
    fig.tight_layout(rect=[0.01, 0.02, 0.92, 0.94])
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cax = fig.add_axes([0.94, 0.15, 0.012, 0.7])
    cb = fig.colorbar(sm, cax=cax, extend="max"); cb.set_label("n_mut (# point mutations)", fontsize=9)
    p = outdir / "epistasis_residual_perab.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"[{title}] per-antibody grid ({len(present)} abs) -> {p}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epi-labels", default=str(C.CACHE_DIR / "epistasis_labels.json"))
    ap.add_argument("--only", default=None, help="restrict to one engine key (ba_ddg/ba_cycle/prompt_ddg)")
    ap.add_argument("--keep-nonbinding", action="store_true",
                    help="also plot category B (>=1 constituent single non-binding, exp additive=cap); "
                         "default EXCLUDES them so both additives are clean measured-binder sums")
    a = ap.parse_args()

    from bench.lib.epistasis_rows import build_epistasis_combos
    combos_by_cid, n_drop = build_epistasis_combos(a.epi_labels)
    n_combo = sum(len(v) for v in combos_by_cid.values())
    print(f"[resid] epistasis universe: {len(combos_by_cid)} cids, {n_combo} combos "
          f"({n_drop} dropped unmappable)", flush=True)

    binder, nonbind = single_status_maps()
    # per-antibody non-binding cap = max experimental ΔΔG over that antibody's binder variants
    cap = defaultdict(float)
    for combos in combos_by_cid.values():
        for c in combos:
            if int(c.get("binding", 1)) == 1:
                cap[c["ab"]] = max(cap[c["ab"]], float(c["ddg_exp"]))

    for key, title, subdir, single_csv, epi_csv in ENGINES:
        if a.only and key != a.only:
            continue
        if not Path(epi_csv).exists() or not Path(single_csv).exists():
            print(f"[{title}] missing CSV ({epi_csv} / {single_csv}); skip", flush=True)
            continue
        df, cov = build_records(key, single_csv, epi_csv, combos_by_cid, binder, nonbind, cap)
        print(f"\n== {title} ==  usable A={cov['A']} B={cov['B']}  "
              f"skipped: C_unmeasured={cov['C_unmeasured']} model_missing_const={cov['model_missing_const']} "
              f"no_multi_pred={cov['no_multi_pred']} unbound_multi={cov['unbound_multi']}", flush=True)
        if not a.keep_nonbinding:
            df = df[df.category == "A"].reset_index(drop=True)   # clean measured-binder sums only
            print(f"[{title}] non-binding (B) excluded -> A only, n={len(df)}", flush=True)
        if not len(df):
            print(f"[{title}] no usable records; skip", flush=True)
            continue
        outdir = OUT_ROOT / subdir
        outdir.mkdir(parents=True, exist_ok=True)
        plot_pooled(df, title, outdir)
        plot_perab(df, title, outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
