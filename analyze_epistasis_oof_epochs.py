#!/usr/bin/env python3
"""Combined SAME-EPOCH out-of-fold (OOF) selection for the neural epistasis head.

Instead of a per-fold best checkpoint, this picks ONE epoch e* that maximises the combined OOF
AVERAGE (mean per-antibody) Spearman: at each epoch e it concatenates every fold's held-out
predictions AT e (each antibody appears in exactly one held-out fold), computes per-antibody Spearman
(binders), and averages across antibodies. e* = argmax_e avg. Reports at e* the avg & pooled head
Spearman vs the frozen additive baseline (A), the per-antibody head-vs-additive lift, writes the
per-epoch curve + a combined OOF csv, pooled & per-antibody scatters, and prunes per-fold ep{e}.pt to
keep only ep{e*}.pt.

Reads runs/<prefix>{0..k-1}/oof_by_epoch.json (train_epistasis.py --oof-epochs).

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u analyze_epistasis_oof_epochs.py --prefix epi_pair_f
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

FIG_DIR = C.HERE / "figures" / "best" / "epistasis"


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def load_folds(prefix: str, k: int):
    folds = []
    for f in range(k):
        p = C.RUNS_DIR / f"{prefix}{f}" / "oof_by_epoch.json"
        if not p.exists():
            raise FileNotFoundError(f"missing {p} (run train_epistasis.py --oof-epochs for fold {f})")
        d = json.loads(p.read_text())
        m = d["meta"]
        n = len(m["ab"])
        ab = np.array(m["ab"]); exp = np.array(m["exp"], float)
        binding = np.array(m["binding"], int); A = np.array(m["A"], float)
        preds = [np.array(pe, float) for pe in d["pred_by_epoch"]]
        # per-antibody binder index groups (each ab lives in exactly one fold)
        groups = {}
        for a in sorted(set(m["ab"])):
            idx = np.array([i for i in range(n) if m["ab"][i] == a and binding[i] == 1])
            if len(idx) >= 4:
                groups[a] = idx
        folds.append({"f": f, "ab": ab, "exp": exp, "A": A, "binding": binding,
                      "preds": preds, "groups": groups, "n_epochs": len(preds)})
    return folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="run-dir prefix, e.g. epi_pair_f (folds appended)")
    ap.add_argument("--k", type=int, default=4, help="number of folds")
    ap.add_argument("--no-prune", action="store_true", help="keep all per-epoch ep{e}.pt (default: prune to e*)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    folds = load_folds(a.prefix, a.k)
    E = min(fo["n_epochs"] for fo in folds)
    all_abs = sorted({ab for fo in folds for ab in fo["groups"]})
    print(f"[oof] prefix={a.prefix}  k={a.k}  common_epochs={E}  antibodies={len(all_abs)}", flush=True)

    # additive baseline (epoch-independent): per-antibody + pooled
    add_perab = {}
    pooled_add_pred, pooled_add_exp = [], []
    for fo in folds:
        for ab, idx in fo["groups"].items():
            add_perab[ab] = _rho(fo["A"][idx], fo["exp"][idx])
            pooled_add_pred.extend(fo["A"][idx]); pooled_add_exp.extend(fo["exp"][idx])
    avg_add = float(np.nanmean(list(add_perab.values())))
    pooled_add = _rho(np.array(pooled_add_pred), np.array(pooled_add_exp))

    # per-epoch combined OOF avg & pooled head Spearman
    avg_curve, pooled_curve = [], []
    for e in range(E):
        perab = []
        pool_p, pool_y = [], []
        for fo in folds:
            pe = fo["preds"][e]
            for ab, idx in fo["groups"].items():
                perab.append(_rho(pe[idx], fo["exp"][idx]))
                pool_p.extend(pe[idx]); pool_y.extend(fo["exp"][idx])
        avg_curve.append(float(np.nanmean(perab)))
        pooled_curve.append(_rho(np.array(pool_p), np.array(pool_y)))
    avg_curve = np.array(avg_curve); pooled_curve = np.array(pooled_curve)
    estar = int(np.nanargmax(avg_curve))
    print(f"[oof] additive baseline: avg ρ={avg_add:+.4f}  pooled ρ={pooled_add:+.4f}", flush=True)
    print(f"[oof] e* (max combined avg head Spearman) = {estar}  "
          f"avg ρ={avg_curve[estar]:+.4f} (lift {avg_curve[estar]-avg_add:+.4f})  "
          f"pooled ρ={pooled_curve[estar]:+.4f} (lift {pooled_curve[estar]-pooled_add:+.4f})", flush=True)

    # per-antibody head-vs-additive at e*
    head_perab = {}
    rows = []                                   # combined OOF at e*
    for fo in folds:
        pe = fo["preds"][estar]
        for ab, idx in fo["groups"].items():
            head_perab[ab] = _rho(pe[idx], fo["exp"][idx])
        for i in range(len(fo["ab"])):
            rows.append([fo["ab"][i], int(fo["binding"][i]), float(fo["A"][i]),
                         float(pe[i]), float(fo["exp"][i]), fo["f"]])
    print(f"\n{'antibody':26s}{'n':>5}{'head ρ':>9}{'add ρ':>9}{'lift':>9}")
    for ab in all_abs:
        n = len(next(fo["groups"][ab] for fo in folds if ab in fo["groups"]))
        h, ad = head_perab.get(ab, float('nan')), add_perab.get(ab, float('nan'))
        print(f"{ab.split('_',1)[-1][:26]:26s}{n:>5}{h:>+9.3f}{ad:>+9.3f}{h-ad:>+9.3f}")

    # write combined OOF csv at e*
    out_csv = C.RUNS_DIR / f"{a.prefix.rstrip('_')}_oof_e{estar}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ab", "binding", "A", "pred", "exp", "fold"])
        w.writerows(rows)
    summary = {"prefix": a.prefix, "k": a.k, "common_epochs": E, "estar": estar,
               "avg_head": float(avg_curve[estar]), "pooled_head": float(pooled_curve[estar]),
               "avg_add": avg_add, "pooled_add": pooled_add,
               "avg_curve": [float(x) for x in avg_curve], "pooled_curve": [float(x) for x in pooled_curve],
               "per_ab": {ab: {"head": head_perab.get(ab), "add": add_perab.get(ab)} for ab in all_abs}}
    (C.RUNS_DIR / f"{a.prefix.rstrip('_')}_oof_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[oof] wrote {out_csv} and {a.prefix.rstrip('_')}_oof_summary.json", flush=True)

    if not a.no_plot:
        _plots(a.prefix, folds, estar, avg_curve, pooled_curve, avg_add, pooled_add, all_abs, head_perab)

    # prune per-fold ep{e}.pt to keep only ep{e*}.pt (head is tiny; keeps disk clean)
    if not a.no_prune:
        removed = 0
        for f in range(a.k):
            rd = C.RUNS_DIR / f"{a.prefix}{f}"
            for p in rd.glob("ep*.pt"):
                if p.name != f"ep{estar}.pt":
                    p.unlink(); removed += 1
        print(f"[oof] pruned {removed} per-epoch ckpts (kept ep{estar}.pt per fold)", flush=True)
    return 0


def _plots(prefix, folds, estar, avg_curve, pooled_curve, avg_add, pooled_add, all_abs, head_perab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tag = prefix.rstrip("_")

    # 1) per-epoch curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ep = np.arange(len(avg_curve))
    ax.plot(ep, avg_curve, "-o", ms=3, label="combined OOF avg (per-ab) ρ")
    ax.plot(ep, pooled_curve, "-s", ms=3, alpha=0.7, label="combined OOF pooled ρ")
    ax.axhline(avg_add, ls="--", c="C0", alpha=0.6, label=f"additive avg ρ={avg_add:.3f}")
    ax.axhline(pooled_add, ls="--", c="C1", alpha=0.6, label=f"additive pooled ρ={pooled_add:.3f}")
    ax.axvline(estar, c="k", ls=":", alpha=0.7, label=f"e*={estar}")
    ax.set_xlabel("epoch"); ax.set_ylabel("Spearman ρ (binders)")
    ax.set_title(f"{tag}: combined same-epoch OOF selection"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_oof_curve.png", dpi=130); plt.close(fig)

    # 2) pooled scatter at e*
    pp, py = [], []
    for fo in folds:
        pe = fo["preds"][estar]
        for ab, idx in fo["groups"].items():
            pp.extend(pe[idx]); py.extend(fo["exp"][idx])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pp, py, s=6, alpha=0.3)
    ax.set_xlabel("pred ΔΔG = A + ε (e*)"); ax.set_ylabel("exp ΔΔG")
    ax.set_title(f"{tag} pooled OOF @e*={estar}  ρ={_rho(np.array(pp), np.array(py)):.3f}")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_pooled_scatter_e{estar}.png", dpi=130); plt.close(fig)

    # 3) per-antibody scatter grid at e*
    nA = len(all_abs); ncol = 3; nrow = (nA + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    ab2fold = {ab: fo for fo in folds for ab in fo["groups"]}
    for j, ab in enumerate(all_abs):
        fo = ab2fold[ab]; idx = fo["groups"][ab]; pe = fo["preds"][estar]
        ax = axes[j]
        ax.scatter(pe[idx], fo["exp"][idx], s=8, alpha=0.4)
        ax.set_title(f"{ab.split('_',1)[-1][:22]}\nhead ρ={head_perab.get(ab, float('nan')):.3f}", fontsize=9)
        ax.set_xlabel("pred"); ax.set_ylabel("exp")
    for j in range(nA, len(axes)):
        axes[j].axis("off")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_perab_scatter_e{estar}.png", dpi=120); plt.close(fig)
    print(f"[oof] wrote figures -> {FIG_DIR}/{tag}_oof_curve.png (+ pooled/per-ab scatter @e{estar})", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
