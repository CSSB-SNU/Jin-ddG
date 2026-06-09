#!/usr/bin/env python3
"""FoldX-predicted WT binding dG vs experimental binding dG over ALL SAbDab/FoldX
complexes that have an experimental affinity in the SAbDab summary.

  FoldX dG = results/<cid>/foldx/wt_bind.json["wt_bind_dG"]  (AnalyseComplex
             Interaction Energy of the repaired WT complex, kcal/mol).
  Exp.  dG = RT * ln(Kd),  Kd from summary.tsv `affinity` column (M), RT=0.593.

Complex <-> SAbDab affinity matched on (pdb, Hchain, Lchain) via selected_complexes.tsv.
Writes a CSV of every matched point and a scatter PNG with Spearman/Pearson.

  srun -p h100 -c 2 --mem=8G \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/foldx_dg_vs_affinity.py \
      --plot /home/psh/MetaLearning/figures/foldx_dg_vs_affinity.png \
      --csv  /home/psh/MetaLearning/figures/foldx_dg_vs_affinity.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

import config as C


def affinity_by_HLpdb() -> dict[tuple[str, str, str], float]:
    """{(pdb,Hchain,Lchain): Kd_M} first finite affinity seen per Fab."""
    out: dict[tuple[str, str, str], float] = {}
    with open(C.FOLDX / "data" / "summary.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = (r["pdb"], r["Hchain"], r["Lchain"])
            if key in out:
                continue
            v = (r.get("affinity") or "").strip()
            try:
                kd = float(v)
            except (TypeError, ValueError):
                continue
            if kd > 0:
                out[key] = kd
    return out


def cid_to_HLpdb() -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    with open(C.FOLDX / "data" / "selected_complexes.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["complex_id"]] = (r["pdb"], r["Hchain"], r["Lchain"])
    return out


def foldx_wt_dg(cid: str) -> float | None:
    p = C.FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default="figures/foldx_dg_vs_affinity.png")
    ap.add_argument("--csv", default="figures/foldx_dg_vs_affinity.csv")
    a = ap.parse_args()

    aff = affinity_by_HLpdb()
    sel = cid_to_HLpdb()
    results_dir = C.FOLDX / "results"
    cids = sorted(p.name for p in results_dir.iterdir() if p.is_dir())
    print(f"[fx-aff] FoldX-run complexes: {len(cids)}", flush=True)
    print(f"[fx-aff] SAbDab Fabs with affinity: {len(aff)}", flush=True)

    rows = []  # (cid, pdb, kd_nM, foldx_dg, exp_dg)
    n_noaff = n_nofx = 0
    for cid in cids:
        hl = sel.get(cid)
        if hl is None:
            continue
        kd = aff.get(hl)
        if kd is None:
            n_noaff += 1
            continue
        fx = foldx_wt_dg(cid)
        if fx is None:
            n_nofx += 1
            continue
        exp_dg = C.RT * math.log(kd)            # kcal/mol (negative; kd in M)
        rows.append((cid, hl[0], kd * 1e9, fx, exp_dg))

    print(f"[fx-aff] matched points: {len(rows)}  "
          f"(no-affinity {n_noaff}, has-aff-but-no-foldx-json {n_nofx})", flush=True)

    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["complex_id", "pdb", "kd_nM", "foldx_dG", "exp_dG"])
        for cid, pdb, kd_nM, fx, ed in sorted(rows, key=lambda r: r[4]):
            w.writerow([cid, pdb, f"{kd_nM:.4g}", f"{fx:.4f}", f"{ed:.4f}"])
    print(f"[fx-aff] wrote {a.csv}", flush=True)

    fx = np.array([r[3] for r in rows])
    ed = np.array([r[4] for r in rows])
    pr = pearsonr(fx, ed)[0] if len(rows) >= 3 else float("nan")
    sr = spearmanr(fx, ed).correlation if len(rows) >= 3 else float("nan")
    print(f"[fx-aff] n={len(rows)}  Pearson r={pr:+.3f}  Spearman rho={sr:+.3f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.scatter(fx, ed, s=28, color="#2b5db0", alpha=0.55, edgecolor="white",
               linewidth=0.4, zorder=3)
    if len(rows) >= 2:
        m, b = np.polyfit(fx, ed, 1)
        xs = np.linspace(fx.min(), fx.max(), 50)
        ax.plot(xs, m * xs + b, "k--", lw=1.3, zorder=2)
    ax.set_xlabel("FoldX-predicted WT binding dG  [kcal/mol]")
    ax.set_ylabel("Experimental binding dG = RT·ln(Kd)  [kcal/mol]")
    ax.set_title(f"FoldX predicted vs experimental binding dG  (n={len(rows)} SAbDab complexes)\n"
                 f"Pearson r={pr:+.3f}   Spearman rho={sr:+.3f}", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=150)
    print(f"[fx-aff] saved -> {a.plot}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
