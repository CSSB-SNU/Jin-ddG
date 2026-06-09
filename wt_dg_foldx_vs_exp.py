#!/usr/bin/env python3
"""FoldX-predicted WT binding dG vs experimental WT dG, one point per DMS complex.

FoldX WT dG  = results/<cid>/foldx/wt_bind.json["wt_bind_dG"]  (AnalyseComplex
               Interaction Energy of the repaired WT complex, kcal/mol).
Exp.  WT dG  = RT * ln(Kd),  Kd = wt_kd_nM * 1e-9 M,  RT = 0.593 kcal/mol.

One marker per validation (DMS) antibody. The 3 locally-built override complexes
(Trastuzumab/Pertuzumab/Ipilimumab) have no FoldX run -> skipped.

  srun -p h100 -c 2 --mem=8G python wt_dg_foldx_vs_exp.py --plot figures/wt_dg_foldx_vs_exp.png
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


def exp_wt_kd_per_antibody() -> dict[str, float]:
    """{antibody_dir: wt_kd_nM} (first finite value seen)."""
    out: dict[str, float] = {}
    with open(C.DMS_CSV, newline="") as f:
        for r in csv.DictReader(f):
            ab = r["antibody_dir"]
            if ab in out:
                continue
            v = r.get("wt_kd_nM", "").strip()
            try:
                kd = float(v)
            except (TypeError, ValueError):
                continue
            if kd > 0:
                out[ab] = kd
    return out


def resolve_cid(ab: str) -> str | None:
    if ab in C.DMS_CID_OVERRIDE:
        return C.DMS_CID_OVERRIDE[ab]
    pdb = C.DMS_PDB.get(ab)
    return C.resolve_cid(pdb) if pdb else None


def foldx_wt_dg(cid: str) -> float | None:
    p = C.FOLDX / "results" / cid / "foldx" / "wt_bind.json"
    if not p.exists():
        return None
    return float(json.loads(p.read_text())["wt_bind_dG"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default="figures/wt_dg_foldx_vs_exp.png")
    a = ap.parse_args()

    kds = exp_wt_kd_per_antibody()
    rows = []  # (ab, name, target, foldx_dg, exp_dg)
    skipped = []
    for ab in C.DMS_PDB:
        cid = resolve_cid(ab)
        kd = kds.get(ab)
        fx = foldx_wt_dg(cid) if cid else None
        if cid is None:
            skipped.append((ab, "no PDB"))
            continue
        if fx is None:
            skipped.append((ab, f"no FoldX run ({cid})"))
            continue
        if kd is None:
            skipped.append((ab, "no exp wt_kd_nM"))
            continue
        exp_dg = C.RT * math.log(kd * 1e-9)            # kcal/mol (negative)
        name = ab.split("_", 1)[-1]
        rows.append((ab, name, C.DMS_TARGET.get(ab, "?"), fx, exp_dg))

    rows.sort(key=lambda r: r[4])
    print(f"[wt-dG] complexes plotted = {len(rows)}")
    print(f"{'antibody':26s} {'cid-target':14s} {'FoldX_dG':>10s} {'exp_dG':>10s}  wt_kd_nM")
    kd_lookup = kds
    for ab, name, tgt, fx, ed in rows:
        print(f"{name:26s} {tgt:14s} {fx:10.3f} {ed:10.3f}  {kd_lookup.get(ab)}")
    if skipped:
        print("\n[wt-dG] skipped:")
        for ab, why in skipped:
            print(f"  {ab:26s} {why}")

    fx = np.array([r[3] for r in rows])
    ed = np.array([r[4] for r in rows])
    pr = pearsonr(fx, ed)[0] if len(rows) >= 3 else float("nan")
    sr = spearmanr(fx, ed).correlation if len(rows) >= 3 else float("nan")
    print(f"\n[wt-dG] n={len(rows)}  Pearson r={pr:+.3f}  Spearman rho={sr:+.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.scatter(fx, ed, s=55, color="#2b5db0", alpha=0.8, edgecolor="white", zorder=3)
    for ab, name, tgt, x, y in rows:
        ax.annotate(name, (x, y), fontsize=7, xytext=(4, 3),
                    textcoords="offset points", color="#333")
    if len(rows) >= 2:
        m, b = np.polyfit(fx, ed, 1)
        xs = np.linspace(fx.min(), fx.max(), 50)
        ax.plot(xs, m * xs + b, "k--", lw=1.2, zorder=2)
    ax.set_xlabel("FoldX-predicted WT binding dG  [kcal/mol]")
    ax.set_ylabel("Experimental WT dG = RT·ln(Kd)  [kcal/mol]")
    ax.set_title(f"WT binding dG: FoldX vs experiment  (n={len(rows)})\n"
                 f"Pearson r={pr:+.3f}   Spearman rho={sr:+.3f}", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=150)
    print(f"[wt-dG] saved -> {a.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
