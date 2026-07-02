#!/usr/bin/env python3
"""Memorization / position-blindness probe across benchmarked models.

A model "memorizes" the substitution lookup table if its ddG for a given WT->MUT type is the
same regardless of structural position. We quantify position-blindness two ways, pooled over
the whole DMS dataset (measured rows, common library scored by every model):

  eta2  = variance of the quantity explained by substitution identity (wt_aa->mt_aa) alone,
          eta2 = SS_between / SS_total over the observed substitution groups (<=380 = 20x19
          possible wt->mut types). Higher = more
          position-blind = more lookup-table-like (more "memorization"). The TRUTH (exp_ddg)
          sets the reference: a faithful model should sit near truth, not far above it.
  spread-r = Pearson r between each substitution's within-group positional std (normalized by
          global std) for the MODEL vs the TRUTH. Higher = the model knows WHICH substitutions
          are position-sensitive (captures real positional structure).

Variance/std based, so sign alignment is irrelevant. Mirrors figures/best/memorization/*.

  srun -p cpu -c 2 --mem=8g python -m bench.memorization
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

LABELS = {"foldx": "FoldX", "proteinmpnn": "ProteinMPNN", "rde_linear": "RDE-linear",
          "ba_cycle": "BA-cycle", "rde_network": "RDE-network", "ba_ddg": "BA-ddG",
          "prompt_ddg": "Prompt-DDG", "esm_reg": "ours"}
PLOT_ORDER = ["foldx", "proteinmpnn", "rde_linear", "ba_cycle", "rde_network", "ba_ddg",
              "prompt_ddg", "esm_reg"]


def eta_squared(x, groups):
    """fraction of var(x) explained by the categorical `groups` (one-way eta^2)."""
    x = np.asarray(x, float)
    grand = x.mean()
    ss_total = float(((x - grand) ** 2).sum())
    if ss_total == 0:
        return float("nan")
    ss_between = 0.0
    for _g, idx in pd.Series(range(len(x))).groupby(groups.values).groups.items():
        xi = x[list(idx)]
        ss_between += len(xi) * (xi.mean() - grand) ** 2
    return ss_between / ss_total


def per_sub_spread(values, sub, min_pos):
    """{substitution: within-group std / global std} for groups with >=min_pos members."""
    v = np.asarray(values, float)
    gstd = v.std()
    out = {}
    for g, idx in pd.Series(range(len(v))).groupby(sub.values).groups.items():
        xi = v[list(idx)]
        if len(xi) >= min_pos and gstd > 0:
            out[g] = xi.std() / gstd
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bench/predictions.csv")
    ap.add_argument("--min-pos", type=int, default=5,
                    help="min positions per substitution to enter the spread scatter")
    ap.add_argument("--out-png", default="bench/summary/memorization_eta2.png")
    ap.add_argument("--out-panel", default="bench/summary/memorization_spread_panel.png")
    ap.add_argument("--out-csv", default="bench/summary/memorization.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.pred)
    models = [m for m in PLOT_ORDER if f"pred_{m}" in df.columns]

    meas = df[(df.exp_status == "measured") & df.exp_ddg.notna()].copy()
    for m in models:
        meas = meas[meas[f"pred_{m}"].notna()]
    meas["subt"] = meas.wt_aa.astype(str) + ">" + meas.mt_aa.astype(str)
    n = len(meas)
    n_sub = meas["subt"].nunique()
    print(f"[mem] common library n={n}, substitutions={n_sub}")

    eta_truth = eta_squared(meas.exp_ddg.values, meas["subt"])
    spread_truth = per_sub_spread(meas.exp_ddg.values, meas["subt"], a.min_pos)
    print(f"[mem] truth eta2 = {eta_truth:.3f}  (reference; higher model = more position-blind)")

    rows, spreads = [], {}
    for m in models:
        p = meas[f"pred_{m}"].values
        eta = eta_squared(p, meas["subt"])
        sp = per_sub_spread(p, meas["subt"], a.min_pos)
        common = sorted(set(sp) & set(spread_truth))
        xs = np.array([spread_truth[g] for g in common])
        ys = np.array([sp[g] for g in common])
        r = pearsonr(xs, ys)[0] if len(common) > 3 else float("nan")
        below = float(np.mean(ys < xs)) if len(common) else float("nan")  # frac position-blind
        spreads[m] = (xs, ys, [g for g in common])
        rows.append({"model": m, "eta2": eta, "eta2_minus_truth": eta - eta_truth,
                     "spread_pearson_r": r, "frac_below_diag": below, "n_subs": len(common)})
        print(f"  {LABELS[m]:12s} eta2={eta:.3f}  (truth+{eta-eta_truth:+.3f})  "
              f"spread-r={r:+.3f}  below-diag={below:.2f}")

    out = pd.DataFrame(rows).sort_values("eta2")
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(a.out_csv, index=False)

    # ---- bar chart: eta2 per model + truth reference ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.cm.get_cmap("tab10", len(PLOT_ORDER))
    fig, ax = plt.subplots(figsize=(9, 6))
    xs = range(len(models))
    bars = [eta_squared(meas[f"pred_{m}"].values, meas["subt"]) for m in models]
    colors = ["#d62728" if m == "esm_reg" else cmap(i) for i, m in enumerate(models)]
    ax.bar(xs, bars, color=colors, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(bars):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(eta_truth, color="black", ls="--", lw=1.5,
               label=f"truth exp_ddg = {eta_truth:.3f} (target)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABELS[m] for m in models], rotation=20, ha="right")
    ax.set_ylabel("η²  = variance explained by substitution identity (wt→mut)")
    ax.set_title("Memorization / position-blindness by model\n"
                 "higher η² = more lookup-table-like (substitution-determined); "
                 f"target = truth ({eta_truth:.3f}), common DMS n={n}")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out_png, dpi=150)
    print(f"[mem] eta2 bar -> {a.out_png}")

    # ---- panel: per-substitution spread scatter (one subplot per model) ----
    ncol = 4
    nrow = int(np.ceil(len(models) / ncol))
    fig2, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow), squeeze=False)
    for k, m in enumerate(models):
        ax = axes[k // ncol][k % ncol]
        xs_, ys_, gs = spreads[m]
        r = rows[k]["spread_pearson_r"] if rows[k]["model"] == m else np.nan
        ax.scatter(xs_, ys_, s=18, alpha=0.5,
                   color="#d62728" if m == "esm_reg" else "#1f77b4")
        lim = max(2.0, float(np.nanmax([xs_.max() if len(xs_) else 0,
                                        ys_.max() if len(ys_) else 0])) + 0.1)
        ax.plot([0, lim], [0, lim], color="gray", lw=0.8)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(f"{LABELS[m]}  r={r:+.3f}", fontsize=10)
        ax.set_xlabel("truth within-sub std / global", fontsize=8)
        ax.set_ylabel("model within-sub std / global", fontsize=8)
    for k in range(len(models), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig2.suptitle("Per-substitution positional spread (lower-left of diagonal = position-blind)",
                  fontsize=12)
    fig2.tight_layout()
    fig2.savefig(a.out_panel, dpi=150)
    print(f"[mem] spread panel -> {a.out_panel}")

    # ---- 2D: memorization (eta2) vs positional fidelity (spread-r) ----
    fig3, ax3 = plt.subplots(figsize=(8.5, 6.5))
    for i, m in enumerate(models):
        rr = next(x for x in rows if x["model"] == m)
        ours = (m == "esm_reg")
        ax3.scatter(rr["eta2"], rr["spread_pearson_r"], s=180 if ours else 110,
                    color="#d62728" if ours else cmap(i), edgecolor="black",
                    zorder=5, marker="D" if ours else "o")
        ax3.annotate(LABELS[m], (rr["eta2"], rr["spread_pearson_r"]),
                     textcoords="offset points", xytext=(8, 5),
                     fontsize=10, fontweight="bold" if ours else "normal")
    ax3.axvline(eta_truth, color="black", ls="--", lw=1.2, label=f"truth η²={eta_truth:.3f}")
    ax3.set_xlabel("η²  — memorization / position-blindness  (→ more lookup-table-like)")
    ax3.set_ylabel("spread-r — positional fidelity vs truth  (↑ tracks real position effects)")
    ax3.set_title("Memorization vs positional fidelity\n"
                  "top-left = position-aware & faithful; right = memorizing; "
                  "bottom = positional spread is noise")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower right")
    fig3.tight_layout()
    out_2d = str(Path(a.out_png).with_name("memorization_2d.png"))
    fig3.savefig(out_2d, dpi=150)
    print(f"[mem] 2D plot -> {out_2d}")

    print("\n=== memorization summary (sorted by eta2; truth={:.3f}) ===".format(eta_truth))
    print(out[["model", "eta2", "eta2_minus_truth", "spread_pearson_r", "frac_below_diag"]]
          .round(3).to_string(index=False))
    print(f"[mem] table -> {a.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
