#!/usr/bin/env python3
"""Benchmark summary metrics from the master prediction table.

Per model, over the DMS rows it scored:
  - pooled  Spearman rho + Pearson r vs exp_ddg (measured rows only)
  - mean per-antibody Spearman (controls antibody-level offset)
  - leak-free pooled Spearman: same but restricted to leak_<model>==False rows
    (the honest number for supervised models; == pooled for unsupervised/FoldX)
  - non_binding AUROC: pred_<model> as a score to separate non_binding (positive) from
    measured-stabilizing (exp_ddg<0) mutations -- "does it flag binding-killers?"
Writes bench/summary/metrics.csv and metrics.md.

  python -m bench.summarize
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

import config as C

# internal model name -> display label + order (top = best/our model last)
LABELS = {"foldx": "FoldX", "proteinmpnn": "ProteinMPNN", "rde_linear": "RDE-linear",
          "ba_cycle": "BA-cycle", "rde_network": "RDE-network", "ba_ddg": "BA-ddG",
          "prompt_ddg": "Prompt-DDG", "cath_ddg": "CATH-ddG", "usp_ddg": "USP-ddG",
          "cath_ddg_cv": "CATH-ddG(CV)", "usp_ddg_cv": "USP-ddG(CV)",
          "ba_ddg_cath": "BA-ddG(CATH)", "abrank": "AbRank", "esm_reg": "ours"}
PLOT_ORDER = ["foldx", "proteinmpnn", "rde_linear", "ba_cycle", "rde_network", "ba_ddg",
              "ba_ddg_cath", "prompt_ddg", "cath_ddg", "cath_ddg_cv", "usp_ddg", "usp_ddg_cv",
              "abrank", "esm_reg"]
# baselines: soft, distinguishable (ColorBrewer Set3-ish); ours: bold accent that pops
COLORS = {"foldx": "#9db0c8", "proteinmpnn": "#fdb462", "rde_linear": "#8dd3c7",
          "ba_cycle": "#bebada", "rde_network": "#d9b38c", "ba_ddg": "#fb8072",
          "prompt_ddg": "#b3de69", "cath_ddg": "#80b1d3", "usp_ddg": "#ffed6f",
          "cath_ddg_cv": "#4a95c2", "usp_ddg_cv": "#d2b048",
          "ba_ddg_cath": "#fccde5", "abrank": "#bc80bd", "esm_reg": "#2c7fb8"}


def model_cols(df):
    return [c[len("pred_"):] for c in df.columns if c.startswith("pred_")]


def per_antibody_rhos(sub, min_muts=8):
    """list of per-DMS-target (antibody) Spearman rhos over measured rows (>=min_muts each)."""
    rhos = []
    for _ab, g in sub.groupby("antibody"):
        g = g.dropna(subset=["p", "exp_ddg"])
        if len(g) >= min_muts and g["p"].std() > 0:
            rhos.append(float(spearmanr(g["p"], g["exp_ddg"]).correlation))
    return rhos


def per_antibody_mean_rho(sub):
    rhos = per_antibody_rhos(sub, min_muts=4)
    return (float(np.mean(rhos)) if rhos else float("nan")), len(rhos)


def violin_plot(per_model_rhos, path, min_muts, pooled_rhos=None, target_word="DMS-target"):
    """Per-model violin of per-target Spearman distribution. The headline number annotated on
    top of each violin is the POOLED Spearman (all mutations together); the points/violin show
    the per-target spread, and the black line marks the pooled value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pooled_rhos = pooled_rhos or {}
    models = [m for m in PLOT_ORDER if per_model_rhos.get(m)]
    data = [per_model_rhos[m] for m in models]
    colors = [COLORS.get(m, "#bbbbbb") for m in models]
    n = len(models)
    fig, (ax, tax) = plt.subplots(2, 1, figsize=(1.7 * n + 2.5, 7.4),
                                  gridspec_kw={"height_ratios": [9, 1.1], "hspace": 0.08})
    parts = ax.violinplot(data, showmeans=False, showextrema=False, widths=0.85)
    for i, (pc, m) in enumerate(zip(parts["bodies"], models)):
        ours = (m == "esm_reg")
        pc.set_facecolor(colors[i]); pc.set_edgecolor("#444" if ours else "gray")
        pc.set_alpha(0.75 if ours else 0.55); pc.set_linewidth(1.6 if ours else 0.8)
    rng = np.random.default_rng(0)
    for i, (m, vals) in enumerate(zip(models, data)):
        ours = (m == "esm_reg")
        x = rng.normal(i + 1, 0.05, size=len(vals))
        ax.scatter(x, vals, s=40 if ours else 30, color=colors[i],
                   edgecolor="black", linewidth=0.5, zorder=3)
        pooled = pooled_rhos.get(m, float(np.mean(vals)))     # solid black line = POOLED Spearman
        ax.hlines(pooled, i + 1 - 0.42, i + 1 + 0.42, color="black", lw=2.4 if ours else 1.8,
                  zorder=4)
        avg = float(np.mean(vals)) if len(vals) else float("nan")   # diamond = AVG per-target Spearman
        ax.plot(i + 1, avg, marker="D", ms=9 if ours else 7, mfc="white", mec="black",
                mew=1.8 if ours else 1.3, zorder=6)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlim(0.5, n + 0.5)
    ax.set_xticks([])
    ax.set_ylabel(f"per-{target_word} Spearman (points)\nblack line = pooled ρ · ◇ = avg per-{target_word} ρ",
                  fontsize=10)
    ax.set_title(f"Ranking correlation by model — pooled ρ (line) & avg per-{target_word} ρ (◇); "
                 f"both in table below (min {min_muts} mut/{target_word})", fontsize=11)
    # --- table below the plot: BOTH pooled and avg per-target Spearman per model ---
    tax.axis("off")
    cols = [f"{LABELS.get(m, m)}  (n={len(per_model_rhos[m])})" for m in models]
    pooled_row = [f"{pooled_rhos.get(m, float('nan')):+.3f}" for m in models]
    avg_row = [f"{np.mean(per_model_rhos[m]):+.3f}" if per_model_rhos.get(m) else "  n/a"
               for m in models]
    tbl = tax.table(cellText=[pooled_row, avg_row], rowLabels=["pooled ρ", "avg per-ab ρ"],
                    colLabels=cols, cellLoc="center", rowLoc="center", loc="center",
                    bbox=[0.0, 0.0, 1.0, 1.0])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (rr, cc), cell in tbl.get_celld().items():
        cell.set_height(0.34)                             # 3 rows (header + pooled + avg)
        if rr == 0 and cc >= 0:                           # header row: smaller font (model + n fits)
            cell.set_text_props(fontsize=8)
    for j, m in enumerate(models):                        # color header + bold ours (both value rows)
        tbl[0, j].set_facecolor(colors[j]); tbl[0, j].set_alpha(0.45)
        if m == "esm_reg":
            tbl[1, j].set_text_props(fontweight="bold")
            tbl[2, j].set_text_props(fontweight="bold")
    fig.tight_layout()
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[summary] violin plot (table below) -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bench/predictions.csv")
    ap.add_argument("--out-csv", default="bench/summary/metrics.csv")
    ap.add_argument("--out-md", default="bench/summary/metrics.md")
    ap.add_argument("--violin", default="bench/summary/per_target_spearman_violin.png")
    ap.add_argument("--min-muts", type=int, default=8)
    ap.add_argument("--target-word", default="DMS-target")
    ap.add_argument("--exclude-cids", default="",
                    help="comma-separated cids to drop (e.g. SKEMPI-leaked DMS targets)")
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    if a.exclude_cids:
        drop = set(a.exclude_cids.split(","))
        n0 = df.cid.nunique()
        df = df[~df.cid.isin(drop)]
        print(f"[summary] excluded {len(drop)} cids -> {df.cid.nunique()}/{n0} targets remain")
    rows = []
    per_model_rhos = {}
    pooled_rhos = {}
    for m in model_cols(df):
        d = df.assign(p=df[f"pred_{m}"], leak=df.get(f"leak_{m}", False))
        meas = d[(d.exp_status == "measured") & d["p"].notna()].copy()
        per_model_rhos[m] = per_antibody_rhos(meas, min_muts=a.min_muts)
        n = len(meas)
        pooled_rho = spearmanr(meas.p, meas.exp_ddg).correlation if n > 3 else np.nan
        pooled_r = pearsonr(meas.p, meas.exp_ddg)[0] if n > 3 else np.nan
        pooled_rhos[m] = pooled_rho
        mean_rho, n_ab = per_antibody_mean_rho(meas)
        # leak-free pooled (rows where this model is not leak-flagged)
        lf = meas[meas["leak"] != True]  # noqa: E712
        lf_rho = spearmanr(lf.p, lf.exp_ddg).correlation if len(lf) > 3 else np.nan
        n_leak_cid = d[d["leak"] == True].cid.nunique()  # noqa: E712
        # non_binding AUROC: positives = non_binding, negatives = measured-stabilizing(exp<0)
        pos = d[(d.exp_status == "non_binding") & d["p"].notna()]
        neg = d[(d.exp_status == "measured") & (d.exp_ddg < 0) & d["p"].notna()]
        auroc = np.nan
        if len(pos) > 5 and len(neg) > 5:
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            s = np.r_[pos.p.values, neg.p.values]
            auroc = roc_auc_score(y, s)
        rows.append({"model": m, "n_meas": n, "pooled_rho": pooled_rho, "pooled_r": pooled_r,
                     "mean_ab_rho": mean_rho, "n_ab": n_ab, "leakfree_rho": lf_rho,
                     "n_leak_cid": n_leak_cid, "nonbind_auroc": auroc})
    out = pd.DataFrame(rows).sort_values("pooled_rho", ascending=False)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out_csv, index=False)

    def f(x):
        return "  n/a" if pd.isna(x) else f"{x:+.3f}"
    lines = ["# DMS single-point ddG benchmark — model comparison", "",
             "Scored vs exp_ddg = −RT·ln(relative_affinity) (measured rows). Higher ρ = better.",
             "leakfree_rho = pooled Spearman over rows the model is NOT leakage-flagged.", "",
             "| model | n | pooled ρ | pooled r | mean per-ab ρ | leak-free ρ | leak cids | non-bind AUROC |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out.itertuples(index=False):
        lines.append(f"| {r.model} | {r.n_meas} | {f(r.pooled_rho)} | {f(r.pooled_r)} | "
                     f"{f(r.mean_ab_rho)} ({r.n_ab}) | {f(r.leakfree_rho)} | {r.n_leak_cid} | "
                     f"{f(r.nonbind_auroc)} |")
    Path(a.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[summary] -> {a.out_csv}, {a.out_md}")
    if a.violin:
        violin_plot(per_model_rhos, a.violin, a.min_muts, pooled_rhos=pooled_rhos,
                    target_word=a.target_word)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
