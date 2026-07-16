#!/usr/bin/env python3
"""SKEMPI MULTIPLE-mutation (num_muts>=2) ΔΔG comparison on the BA-ddg-CV-LEAK-CLEAN subset.

Leak-clean subset = the 68 SKEMPI complexes with a leakage-free BA-ddg held-out fold
(C.SKEMPI_DIR/baddg_cv_clean_cids.json, from bench/skempi_baddg_cv_leak.py). IMPORTANT: all 68 are
GENERAL-PROTEIN complexes (0 antibody-antigen) — the antibody-antigen complexes are all
homology-leaked across BA-ddg's folds and excluded. So this bench is 100% general protein, and our
antibody-trained default is fully zero-shot / out-of-domain here.

Each method's full-343 SKEMPI CSV carries both the experimental `ddG` and its `ddG_pred`; we filter to
clean complexes + num_muts>1 and score Spearman (pooled + per-complex avg). ours = l2rwsr_l3 ADDITIVE
Σ single; BA-ddg / BA-cycle / RDE-network / RDE-linear = their native DIRECT multi.

    srun --export=ALL,CONDA_OVERRIDE_CUDA=12.0 -p cpu -c 4 --mem=8G -t 15 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u analyze_skempi_multi_bench.py --out figures/skempi_full/skempi_multi_leakclean_bench.png
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import re
import numpy as np
from scipy.stats import spearmanr


def _num(x):
    """Parse a numeric cell that may be wrapped like 'tensor(1)' / 'tensor(2.3)'."""
    s = str(x)
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if m is None:
        raise ValueError(s)
    return float(m.group())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

INK, GRID = "#20242b", "#dfe3e8"
R = "/home/psh/MetaLearning"
# (display name, csv path, kind)
METHODS = [
    ("default (Σs)", f"{R}/bench/skempi/full/l2rwsr_l3.csv", "additive"),
    ("BA-ddg", f"{R}/bench/repos/BA-DDG/results/2026-06-22 11-04-37-704/results.csv", "direct"),
    ("BA-cycle", f"{R}/bench/repos/BA-DDG/results/2026-06-22 11-20-35-710/results.csv", "direct"),
    ("RDE-network", f"{R}/bench/skempi/raw/rde_network_skempi.csv", "direct"),
    ("RDE-linear", f"{R}/bench/skempi/raw/rde_linear_out/results.csv", "direct"),
    ("FoldX", f"{R}/bench/skempi/full/FoldX.csv", "direct"),
    ("ProteinMPNN", f"{R}/bench/skempi/full/ProteinMPNN.csv", "additive"),
    ("Prompt-ddG", f"{R}/bench/skempi/full/Prompt-ddG.csv", "direct"),
]


def load(path, clean):
    """-> {complex: [(pred, exp)]} for clean complexes with num_muts>1."""
    p = Path(path)
    if not p.exists():
        return None
    by = defaultdict(list)
    with open(p) as fh:
        for r in csv.DictReader(fh):
            cx = r.get("complex")
            if cx not in clean:
                continue
            try:
                if int(_num(r["num_muts"])) <= 1:
                    continue
                pred, exp = _num(r["ddG_pred"]), _num(r["ddG"])
            except (ValueError, KeyError, TypeError):
                continue
            if pred != pred or exp != exp:
                continue
            by[cx].append((pred, exp))
    return by


def score(by):
    pp = [p for v in by.values() for (p, _e) in v]
    pe = [e for v in by.values() for (_p, e) in v]
    perc = [spearmanr([p for p, _ in v], [e for _, e in v]).correlation
            for v in by.values() if len(v) >= 3]
    perc = [x for x in perc if x == x]
    return {
        "pooled": float(spearmanr(pp, pe).correlation) if len(pp) > 2 else float("nan"),
        "perC": float(np.mean(perc)) if perc else float("nan"),
        "n": len(pp), "n_cx": len(by), "n_cx_scored": len(perc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/skempi_full/skempi_multi_leakclean_bench.png")
    ap.add_argument("--json", default="figures/skempi_full/skempi_multi_leakclean_bench.json")
    ap.add_argument("--per-complex-min", type=int, default=0,
                    help=">0 = also write a per-complex Spearman HEATMAP for complexes with >= this many "
                         "multi entries (reliable within-complex ranking; e.g. 20).")
    ap.add_argument("--pc-out", default="figures/skempi_full/skempi_multi_percomplex.png")
    a = ap.parse_args()
    cc = json.loads((C.SKEMPI_DIR / "baddg_cv_clean_cids.json").read_text())
    clean = set(cc["clean"])
    print(f"[skempi-multi] BA-ddg-clean complexes={len(clean)} (leaked={len(cc.get('leaked', []))})", flush=True)

    res = {}; bys = {}
    for name, path, kind in METHODS:
        by = load(path, clean)
        if by is None:
            print(f"[skip] {name}: missing {path}", flush=True); continue
        bys[name] = by
        res[name] = {"kind": kind, **score(by)}

    order = sorted(res, key=lambda k: -(res[k]["pooled"] if res[k]["pooled"] == res[k]["pooled"] else -9))
    print(f"\nSKEMPI multi (num_muts>=2), BA-ddg-CV-clean = 68 general-protein complexes (0 ab-ag), 289 entries")
    print(f"{'method':16s} {'kind':9s} {'pooled ρ':>9s} {'perC ρ':>8s} {'n':>5s} {'n_cx':>5s} {'n_cx≥3':>7s}")
    for k in order:
        r = res[k]
        print(f"{k:16s} {r['kind']:9s} {r['pooled']:>9.4f} {r['perC']:>8.4f} {r['n']:>5d} "
              f"{r['n_cx']:>5d} {r['n_cx_scored']:>7d}", flush=True)
    Path(a.json if a.json.startswith("/") else R + "/" + a.json).write_text(json.dumps(res, indent=1))

    # figure: pooled + perC bars
    labels = order
    y = np.arange(len(labels))[::-1]
    col = {"additive": "#4c78a8", "direct": "#e45756"}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 0.6 * len(labels) + 2.4), constrained_layout=True)
    for ax, key, title in ((ax0, "pooled", "(A) pooled Spearman ρ"),
                           (ax1, "perC", "(B) per-complex avg Spearman ρ")):
        vals = [res[k][key] for k in labels]
        ax.barh(y, vals, color=[col[res[k]["kind"]] for k in labels], zorder=3)
        for yi, v in zip(y, vals):
            if v == v:
                ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=9)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=11.5, weight="bold", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax0.legend(handles=[Patch(color=col["additive"], label="additive Σ-single (ours)"),
                        Patch(color=col["direct"], label="native direct multi")],
               loc="lower right", fontsize=8.5, frameon=False)
    fig.suptitle("SKEMPI multi-mutation ΔΔG — BA-ddg-CV-leak-clean subset (68 complexes, ALL general "
                 "protein, 289 multi entries)", fontsize=12.5, weight="bold", color=INK)
    outp = Path(a.out if a.out.startswith("/") else R + "/" + a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=160, facecolor="white")
    print(f"\nwrote {outp}", flush=True)

    # ---- per-complex heatmap for well-sampled complexes (>= per_complex_min multi entries) ----
    if a.per_complex_min > 0:
        ref = bys.get("default (Σs)") or next(iter(bys.values()))     # full-coverage method for counts
        big = sorted([cx for cx, v in ref.items() if len(v) >= a.per_complex_min],
                     key=lambda cx: -len(ref[cx]))
        methods = [m for m in order if m in bys]
        M = np.full((len(methods), len(big)), np.nan)
        for i, m in enumerate(methods):
            for j, cx in enumerate(big):
                v = bys[m].get(cx, [])
                if len(v) >= 3:
                    r = spearmanr([p for p, _ in v], [e for _, e in v]).correlation
                    if r == r:
                        M[i, j] = r
        mean_r = np.nanmean(M, axis=1)
        idx = np.argsort(-np.where(np.isnan(mean_r), -9, mean_r))
        methods = [methods[k] for k in idx]; M = M[idx]; mean_r = mean_r[idx]
        fig2, ax = plt.subplots(figsize=(1.6 * len(big) + 5, 0.62 * len(methods) + 2.2),
                                constrained_layout=True)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        ax.set_xticks(range(len(big)))
        ax.set_xticklabels([f"{cx}\n(n={len(ref[cx])})" for cx in big], fontsize=9)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([f"{m}  (μ={mean_r[i]:+.2f})" for i, m in enumerate(methods)], fontsize=9.5)
        for i in range(len(methods)):
            for j in range(len(big)):
                if M[i, j] == M[i, j]:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(M[i, j]) > 0.45 else INK)
        fig2.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="within-complex Spearman ρ")
        ax.set_title(f"SKEMPI multi per-complex Spearman ρ — complexes with ≥{a.per_complex_min} multi entries "
                     f"({len(big)} complexes, all general protein)\nrows = methods sorted by mean ρ (μ); "
                     f"cells = within-complex rank correlation vs experimental", fontsize=11, weight="bold", color=INK)
        pcout = Path(a.pc_out if a.pc_out.startswith("/") else R + "/" + a.pc_out)
        fig2.savefig(pcout, dpi=160, facecolor="white")
        print(f"\n[per-complex ≥{a.per_complex_min}] {len(big)} complexes: {big}")
        for i, m in enumerate(methods):
            print(f"  {m:16s} μρ={mean_r[i]:+.3f}  " +
                  " ".join(f"{cx.split('_')[0]}={M[i,j]:+.2f}" for j, cx in enumerate(big)))
        print(f"wrote {pcout}", flush=True)


if __name__ == "__main__":
    main()
