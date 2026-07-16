#!/usr/bin/env python3
"""Compare ΔΔG predictors on the DMS MULTIPLE-mutation set (n>=2), leak-safe.

For every method a multi-variant score is formed as the ADDITIVE Σ of its per-single ΔΔG over the
variant's constituent point mutations (the strictly apples-to-apples contest, incl. the default model's
addition). Methods that also have a DIRECT multi predictor (BA-ddg, Prompt-ddG, BA-cycle) get an extra
row using their native multi output. Leakage is minimized per method: a variant is scored by a method
only if that method is leak-safe for the variant's antibody (single CSVs carry per-row `leak` from the
leak-aware fold selection; direct-multi CSVs carry `leak`/`folds`). Judge = AVERAGE per-antibody Spearman
(pooled secondary), vs experimental DMS ΔΔG (binders only).

    srun --export=ALL,CONDA_OVERRIDE_CUDA=12.0 -p cpu -c 4 --mem=8G -t 20 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u analyze_multi_method_bench.py --out figures/pfepi_oof/multi_method_bench.png
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from bench.lib.epistasis_rows import build_epistasis_combos

PM = Path("/home/psh/MetaLearning/bench/per_model")
INK, GRID = "#20242b", "#dfe3e8"

# display name -> single CSV stem (additive Σ-single)
SINGLE = {
    "FoldX": "foldx", "ProteinMPNN": "proteinmpnn", "RDE-linear": "rde_linear",
    "BA-cycle": "ba_cycle", "RDE-network": "rde_network", "BA-ddg": "ba_ddg",
    "Prompt-ddG": "prompt_ddg", "default (Σs)": "default_single",
}
DIRECT = {"BA-ddg [direct]": "epi_ba_ddg", "Prompt-ddG [direct]": "epi_prompt_ddg",
          "BA-cycle [direct]": "epi_ba_cycle"}


def load_single(stem):
    p = PM / f"{stem}.csv"
    if not p.exists():
        return None
    d = {}
    with open(p) as fh:
        for r in csv.DictReader(fh):
            leak = str(r.get("leak", "")).lower() in ("true", "1")
            d[(r["cid"], int(r["node_idx"]), int(r["aa_idx"]))] = (float(r["ddg"]), leak)
    return d


def load_direct(stem):
    p = PM / f"{stem}.csv"
    if not p.exists():
        return None
    d = {}
    with open(p) as fh:
        for r in csv.DictReader(fh):
            if r.get("ddg", "") in ("", "nan"):
                continue
            leak = str(r.get("leak", "")).lower() in ("true", "1")
            d[r["combo_id"]] = (float(r["ddg"]), leak)
    return d


def score(recs):
    """recs = list of (ab, pred, exp, n_mut). -> dict of avg/pooled per n-bucket (all n>=2, n=2, n>=3)."""
    out = {}
    for tag, sel in (("all", lambda n: n >= 2), ("double", lambda n: n == 2), ("multi", lambda n: n >= 3)):
        per = defaultdict(lambda: ([], []))
        pp, pe = [], []
        for ab, pr, ex, n in recs:
            if not sel(n):
                continue
            per[ab][0].append(pr); per[ab][1].append(ex); pp.append(pr); pe.append(ex)
        rs = [spearmanr(p, e).correlation for p, e in per.values() if len(p) > 2]
        rs = [r for r in rs if r == r]
        out[tag] = {
            "avg": float(np.mean(rs)) if rs else float("nan"),
            "pooled": float(spearmanr(pp, pe).correlation) if len(pp) > 2 else float("nan"),
            "n_ab": len(rs), "n": len(pp),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/pfepi_oof/multi_method_bench.png")
    ap.add_argument("--json", default="figures/pfepi_oof/multi_method_bench.json")
    a = ap.parse_args()
    by_cid, _drop = build_epistasis_combos()           # returns ({cid:[combo]}, n_drop)
    combos = [c for cs in by_cid.values() for c in cs if int(c.get("binding", 1)) == 1]
    print(f"[bench] {len(combos)} binder combos (n>=2), {_drop} dropped", flush=True)

    results = {}
    # ---- additive Σ-single ----
    for name, stem in SINGLE.items():
        S = load_single(stem)
        if S is None:
            print(f"[skip] {name}: no {stem}.csv", flush=True); continue
        recs, miss, leaked = [], 0, 0
        for c in combos:
            keys = [(c["cid"], int(m["node_idx"]), int(m["aa_idx"])) for m in c["muts"]]
            if any(k not in S for k in keys):
                miss += 1; continue
            if any(S[k][1] for k in keys):            # method leaks on this antibody -> drop
                leaked += 1; continue
            pred = sum(S[k][0] for k in keys)
            recs.append((c["ab"], pred, float(c["ddg_exp"]), int(c["n_mut"])))
        results[name] = {"kind": "additive", **score(recs), "miss": miss, "leaked": leaked}

    # ---- direct multi (native, where available) ----
    for name, stem in DIRECT.items():
        D = load_direct(stem)
        if D is None:
            print(f"[skip] {name}: no {stem}.csv", flush=True); continue
        recs, miss, leaked = [], 0, 0
        for c in combos:
            v = D.get(c["combo_id"])
            if v is None:
                miss += 1; continue
            if v[1]:
                leaked += 1; continue
            recs.append((c["ab"], v[0], float(c["ddg_exp"]), int(c["n_mut"])))
        results[name] = {"kind": "direct", **score(recs), "miss": miss, "leaked": leaked}

    # ---- table ----
    order = sorted(results, key=lambda k: -(results[k]["all"]["avg"] if results[k]["all"]["avg"] == results[k]["all"]["avg"] else -9))
    print(f"\n{'method':20s} {'kind':9s} {'avg(n>=2)':>10s} {'pool(n>=2)':>11s} "
          f"{'avg(n=2)':>9s} {'avg(n>=3)':>10s} {'n_ab':>5s} {'n':>6s} {'leaked':>7s}")
    for k in order:
        r = results[k]
        print(f"{k:20s} {r['kind']:9s} {r['all']['avg']:>10.4f} {r['all']['pooled']:>11.4f} "
              f"{r['double']['avg']:>9.4f} {r['multi']['avg']:>10.4f} {r['all']['n_ab']:>5d} "
              f"{r['all']['n']:>6d} {r['leaked']:>7d}", flush=True)
    Path(a.json if a.json.startswith("/") else "/home/psh/MetaLearning/" + a.json).write_text(
        json.dumps(results, indent=1))

    # ---- figure: avg per-ab ρ (n>=2) with n=2 / n>=3 split ----
    labels = order
    y = np.arange(len(labels))[::-1]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 0.5 * len(labels) + 2.2), constrained_layout=True)
    col = {"additive": "#4c78a8", "direct": "#e45756"}
    for ax, tag, title in ((ax0, "all", "(A) avg per-antibody Spearman ρ  (all n≥2)"),
                           (ax1, "multi", "(B) avg per-antibody ρ  (n≥3 only)")):
        vals = [results[k][tag]["avg"] for k in labels]
        ax.barh(y, vals, color=[col[results[k]["kind"]] for k in labels], zorder=3)
        for yi, k, v in zip(y, labels, vals):
            if v == v:
                ax.text(v + 0.004 * np.sign(v or 1), yi, f"{v:.3f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color=INK, lw=0.8)
        dv = results.get("default (Σs)", {}).get(tag, {}).get("avg")
        if dv == dv and dv is not None:
            ax.axvline(dv, color="#333", lw=1.2, ls="--", label=f"default Σs {dv:.3f}")
            ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=11, weight="bold", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax0.legend(handles=[Patch(color=col["additive"], label="additive Σ-single"),
                        Patch(color=col["direct"], label="direct multi")],
               loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("DMS multi-mutation ΔΔG: predictor comparison (leak-safe, binders, vs experimental)",
                 fontsize=13, weight="bold", color=INK)
    outp = Path(a.out if a.out.startswith("/") else "/home/psh/MetaLearning/" + a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=160, facecolor="white")
    print(f"\nwrote {outp}", flush=True)


if __name__ == "__main__":
    main()
