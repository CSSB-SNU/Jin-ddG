#!/usr/bin/env python3
"""Correlate the head's PREDICTED epistasis residual with the TRUE (experimental) epistasis residual.

  ε_pred  = pred − A            (head output at the combined-OOF epoch e*; pred=A+ε from oof_by_epoch.json)
  ε_true  = ΔΔG_multi^exp − A_exp
            A_exp = Σ_i ΔΔG_single_i^exp   using DMS single-point mutations (dms_labels_reg.json).
            RULE: if ANY constituent single is NON-BINDING, the additive A_exp is treated as NON-BINDING
                  = the per-antibody censoring cap (max ΔΔG over that antibody's binders).
            If any constituent single is UNMEASURED (absent from DMS singles), ε_true is undefined → skip.

Single-mutation status (per (cid,node_idx,aa_idx)):
  binder      -> in dms_labels_reg.json           (finite experimental ΔΔG)
  non-binding -> in dms_labels.json but NOT reg    (measured non_binding; all dms_class==2)
  unmeasured  -> in neither

Categories:  A = every single is a measured binder (A_exp = Σ single, clean);
             B = >=1 single non-binding (A_exp = non-binding cap);  C = >=1 unmeasured (skipped).

Reports Spearman/Pearson (ε_pred vs ε_true) pooled + per-antibody for A-only (clean) and A+B (full rule),
and writes ε_pred-vs-ε_true scatters (x=pred, y=true) colored by n_mut, pooled + per-antibody.
Held-out (leak-free) multi variants only. Adalimumab has no DMS singles -> excluded (all C).

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u analyze_epistasis_true_residual.py --prefix epi_set_f
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

LABELS = C.CACHE_DIR / "epistasis_labels.json"
FOLDS = C.CACHE_DIR / "epistasis_cv_bb_folds.json"
FIG_DIR = C.HERE / "figures" / "best_v2" / "epistasis" / "residual"
ADALI_AB = "ABC108_Adalimumab"
ADALI_TRAIN_NMUT = {2, 3, 4}


def _rho(x, y):
    return spearmanr(x, y).correlation if len(x) > 3 else float("nan")


def single_status_maps():
    """(binder_ddg{(cid,node,aa):ddg}, nonbinding_set{(cid,node,aa)})."""
    reg = json.loads(C.REG_DMS_LABELS_JSON.read_text())["labels"]
    binder = {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])): float(r["ddg"]) for r in reg}
    dms = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    nonbind = {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])) for r in dms} - set(binder)
    return binder, nonbind


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="run-dir prefix, e.g. epi_set_f / epi_pair_f")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epoch", type=int, default=None, help="override e* (default: from *_oof_summary.json)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    tag = a.prefix.rstrip("_")
    estar = a.epoch if a.epoch is not None else \
        int(json.loads((C.RUNS_DIR / f"{tag}_oof_summary.json").read_text())["estar"])

    data = json.loads(LABELS.read_text())["train_val"]
    folds = json.loads(FOLDS.read_text())
    binder, nonbind = single_status_maps()

    # per-antibody non-binding cap = max ΔΔG over that antibody's binder variants (dataset censoring convention)
    cap = defaultdict(lambda: 0.0)
    for v in data:
        if v.get("binding") == 1:
            cap[v["ab"]] = max(cap[v["ab"]], float(v["ddg_exp"]))

    def _is_sk(v):
        return v.get("src") == "skempi_multi"

    recs = []   # (ab, n_mut, eps_pred, eps_true, category)
    cov = defaultdict(int)
    for f in range(a.k):
        fi = folds["folds"][f]
        tc = set(fi["test_cids"])
        test_rows = [v for v in data if (v["cid"] in tc) and not _is_sk(v)]   # SAME order as training test_recs
        d = json.loads((C.RUNS_DIR / f"{a.prefix}{f}" / "oof_by_epoch.json").read_text())
        m = d["meta"]; pe = d["pred_by_epoch"][estar]
        assert len(test_rows) == len(m["ab"]), f"fold {f} length mismatch {len(test_rows)} vs {len(m['ab'])}"
        for i, v in enumerate(test_rows):
            # alignment guard: exp ΔΔG must match the dumped meta exactly
            assert abs(float(v["ddg_exp"]) - float(m["exp"][i])) < 1e-6, f"fold {f} order mismatch at {i}"
            if v["n_mut"] < 2:
                continue
            eps_pred = float(pe[i]) - float(m["A"][i])          # head residual ε
            # experimental additive from DMS singles
            singles = [(v["cid"], int(mm["node_idx"]), int(mm["aa_idx"])) for mm in v["muts"]]
            if any((s not in binder) and (s not in nonbind) for s in singles):
                cov["C_unmeasured"] += 1
                continue
            if any(s in nonbind for s in singles):
                a_exp = cap[v["ab"]]; category = "B"           # additive is non-binding -> cap
            else:
                a_exp = float(sum(binder[s] for s in singles)); category = "A"
            eps_true = float(v["ddg_exp"]) - a_exp
            recs.append((v["ab"], v["n_mut"], eps_pred, eps_true, category))
            cov[category] += 1

    if not recs:
        print(f"[true-resid] no variants with computable experimental epistasis residual for {tag}")
        return 0
    ab = np.array([r[0] for r in recs]); nmut = np.array([r[1] for r in recs])
    ep = np.array([r[2] for r in recs], float); et = np.array([r[3] for r in recs], float)
    cat = np.array([r[4] for r in recs])
    print(f"[true-resid] {tag}  e*={estar}  coverage: A(all-binder)={cov['A']}  B(nonbinding-additive)={cov['B']}  "
          f"C(unmeasured,skipped)={cov['C_unmeasured']}", flush=True)

    def report(mask, name):
        x, y, g = ep[mask], et[mask], ab[mask]
        if len(x) < 4:
            print(f"  [{name}] n={len(x)} (too few)"); return
        abs_ = sorted(set(g))
        per = [(_rho(x[g == q], y[g == q]), q, int((g == q).sum())) for q in abs_]
        per_ok = [(rho, q, n) for rho, q, n in per if n >= 4 and not np.isnan(rho)]
        avg = float(np.nanmean([r[0] for r in per_ok])) if per_ok else float("nan")
        print(f"  [{name}] n={len(x)}  pooled Spearman={_rho(x, y):+.3f}  Pearson={pearsonr(x, y)[0]:+.3f}  "
              f"avg(per-ab)={avg:+.3f}")
        for rho, q, n in sorted(per_ok, key=lambda z: -z[0]):
            print(f"      {q.split('_',1)[-1][:24]:24s} ρ={rho:+.3f}  n={n}")

    print("\n== ε_pred vs ε_true ==")
    report(np.ones(len(ep), bool), "A+B (full rule)")
    report(cat == "A", "A only (clean binder-additive)")

    out = {"prefix": tag, "estar": estar, "coverage": dict(cov),
           "pooled_AB": _rho(ep, et), "pooled_A": _rho(ep[cat == "A"], et[cat == "A"]),
           "n_AB": len(ep), "n_A": int((cat == "A").sum())}
    (C.RUNS_DIR / f"{tag}_trueresid_summary.json").write_text(json.dumps(out, indent=2))

    if not a.no_plot:
        _plots(tag, estar, ab, nmut, ep, et, cat)
    print(f"[true-resid] wrote {tag}_trueresid_summary.json", flush=True)
    return 0


def _plots(tag, estar, ab, nmut, ep, et, cat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vmin, vmax = int(nmut.min()), int(max(nmut.min() + 1, np.percentile(nmut, 98)))
    lims = [min(ep.min(), et.min()), max(ep.max(), et.max())]

    # pooled (x = pred residual, y = true residual); B points ringed
    fig, axp = plt.subplots(figsize=(6.4, 5.6))
    sc = axp.scatter(ep, et, c=nmut, cmap="viridis", vmin=vmin, vmax=vmax, s=14, alpha=0.6)
    b = cat == "B"
    if b.any():
        axp.scatter(ep[b], et[b], facecolors="none", edgecolors="red", s=26, lw=0.6,
                    label=f"non-binding additive (B, n={int(b.sum())})")
        axp.legend(fontsize=8, loc="upper left")
    axp.plot(lims, lims, "k--", lw=1, alpha=0.5)
    axp.axhline(0, c="grey", lw=0.6); axp.axvline(0, c="grey", lw=0.6)
    axp.set_xlabel("predicted epistasis residual  ε_pred = pred − A")
    axp.set_ylabel("true epistasis residual  ε_true = ΔΔG_multi − Σ single")
    axp.set_title(f"{tag} epistasis residual (e*={estar})\n"
                  f"pooled ρ(A+B)={_rho(ep, et):.3f}  ρ(A)={_rho(ep[cat=='A'], et[cat=='A']):.3f}")
    cb = fig.colorbar(sc, ax=axp); cb.set_label("n_mut (#point mutations)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_trueresid_pooled_e{estar}.png", dpi=140); plt.close(fig)

    # per-antibody
    abs_ = [q for q in sorted(set(ab)) if (ab == q).sum() >= 4]
    nA = len(abs_); ncol = 3; nrow = max(1, (nA + ncol - 1) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.7 * nrow), squeeze=False)
    axes = axes.ravel(); sc = None
    for j, q in enumerate(abs_):
        mk = ab == q; ax = axes[j]
        sc = ax.scatter(ep[mk], et[mk], c=nmut[mk], cmap="viridis", vmin=vmin, vmax=vmax, s=16, alpha=0.65)
        lo = min(ep[mk].min(), et[mk].min()); hi = max(ep[mk].max(), et[mk].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5)
        ax.axhline(0, c="grey", lw=0.5); ax.axvline(0, c="grey", lw=0.5)
        ax.set_title(f"{q.split('_',1)[-1][:22]}\nρ={_rho(ep[mk], et[mk]):.3f}  n={int(mk.sum())}", fontsize=9)
        ax.set_xlabel("ε_pred"); ax.set_ylabel("ε_true")
    for j in range(nA, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{tag} epistasis residual per-target @e*={estar}  (color=n_mut)", y=1.002, fontsize=11)
    fig.tight_layout()
    if sc is not None:
        cb = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, pad=0.02); cb.set_label("n_mut")
    fig.savefig(FIG_DIR / f"{tag}_trueresid_perab_e{estar}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[true-resid] wrote figures -> {FIG_DIR}/{tag}_trueresid_pooled_e{estar}.png (+ per-ab)", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
