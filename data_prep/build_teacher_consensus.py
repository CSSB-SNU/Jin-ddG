#!/usr/bin/env python3
"""Teacher-CONSENSUS pseudo-label caches (Stage 0 of the crowd-layer study).

The 4 teachers {FoldX, BA-ddG, prompt-ddG, P1pred(fold)} predict continuous ΔΔG over the SAME
graphs_reg cells (identical nodes/edges/mask; verified). They differ ~4x in SCALE (mean|y|: prompt
~0.25 < baddg ~0.5 < foldx/p1pred ~0.9) so a naive raw mean is dominated by the large-scale teacher.
We therefore SCALE-ALIGN every teacher to a common ΔΔG frame (default: FoldX train moments) before
combining, so the consensus stays in genuine ΔΔG units (stab_thresh=-0.85 meaningful).

Per fold f, per cid, per cell we produce ONE combined target y*:
  aligned value  ỹ_t = (y_t - μ_t)/σ_t * σ_ref + μ_ref     (μ_t,σ_t = teacher t train-cell moments)
  mean    : y* = mean_t ỹ_t                    (equal weight)
  gls     : y* = Σ_t w_t ỹ_t / Σ_t w_t,  w_t = ρ_t²/(1-ρ_t²)   (ρ_t = leak-free DMS pearson)
  rawmean : y* = mean_t y_t                    (NO alignment; naive baseline)
and bake  disagreement[N,20] = population std over aligned teacher values at each cell (Stage-2).

Output: graphs_{mode}_f{f}/<cid>.pt (graphs_reg drop-in: same nodes/edges/mask, y replaced,
`disagreement` added). P1pred is per-fold so these are per-fold.

  srun -p cpu -c 4 --mem=16G -t 40 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_teacher_consensus.py \
    --folds 0,1,2,3,4 --modes mean,gls
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

# leak-free DMS pearson-vs-truth per teacher (figures/pseudo_label_error_indep/report.json
# DMS_leakfree.per_source.*.pearson_vs_truth). Used for GLS reliability weights ρ²/(1-ρ²).
PEARSON = {"foldx": 0.2722772648242954, "baddg": 0.3607981234553931,
           "prompt": 0.2659935360902622, "p1pred": 0.5134554238379678}
TEACHERS = ["foldx", "baddg", "prompt", "p1pred"]


def teacher_cache(teacher: str, fold: int) -> Path:
    return {"foldx": C.REG_GRAPH_CACHE, "baddg": C.BADDG_GRAPH_CACHE,
            "prompt": C.PROMPTDDG_GRAPH_CACHE, "p1pred": C.p1pred_self_cache(fold)}[teacher]


def load_y_mask(teacher: str, fold: int, cid: str):
    """Return (y[N,20] float32, mask[N,20] bool) for a teacher/cid, or None if no file."""
    p = teacher_cache(teacher, fold) / f"{cid}.pt"
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d["y"].float().numpy(), d["mask"].numpy() > 0


def compute_moments(teacher: str, fold: int, cids: list[str], cache: dict) -> tuple[float, float]:
    """Masked mean/std of a teacher's ΔΔG over all train cells (cached; foldx/baddg/prompt are
    fold-independent so keyed without fold)."""
    key = teacher if teacher != "p1pred" else f"p1pred_f{fold}"
    if key in cache:
        return cache[key]
    s = ss = n = 0.0
    for cid in cids:
        ym = load_y_mask(teacher, fold, cid)
        if ym is None:
            continue
        y, m = ym
        v = y[m]
        s += float(v.sum()); ss += float((v * v).sum()); n += v.size
    mu = s / max(n, 1.0)
    var = max(ss / max(n, 1.0) - mu * mu, 1e-12)
    cache[key] = (mu, float(np.sqrt(var)))
    print(f"[moments] {key}: n={int(n)} mu={mu:.4f} sd={cache[key][1]:.4f}", flush=True)
    return cache[key]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--modes", default="mean,gls", help="subset of mean,gls,rawmean")
    ap.add_argument("--ref", default="foldx", help="alignment reference teacher (its ΔΔG frame)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N cids (0=all)")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",") if x != ""]
    modes = [m for m in a.modes.split(",") if m != ""]
    assert set(modes) <= {"mean", "gls", "rawmean"}, modes

    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    all_cids = [p.stem for p in sorted(C.REG_GRAPH_CACHE.glob("*.pt")) if p.stem not in excl]
    if a.limit:
        all_cids = all_cids[:a.limit]
    print(f"[consensus] {len(all_cids)} base (FoldX) cids; folds={folds} modes={modes} ref={a.ref}", flush=True)

    w_gls = {t: (PEARSON[t] ** 2) / (1.0 - PEARSON[t] ** 2) for t in TEACHERS}
    print(f"[consensus] GLS weights (ρ²/(1-ρ²)): "
          + ", ".join(f"{t}={w_gls[t]:.3f}" for t in TEACHERS), flush=True)

    mom_cache: dict = {}
    for fold in folds:
        # per-teacher train-cell moments for alignment (foldx/baddg/prompt reused across folds)
        mom = {t: compute_moments(t, fold, all_cids, mom_cache) for t in TEACHERS}
        mu_ref, sd_ref = mom[a.ref]
        outdirs = {m: C.consensus_cache(m, fold) for m in modes}
        for d in outdirs.values():
            d.mkdir(parents=True, exist_ok=True)
        n_ok = n_only1 = 0
        for cid in all_cids:
            # base graph (FoldX) defines schema/mask; all teachers share this mask
            base = torch.load(C.REG_GRAPH_CACHE / f"{cid}.pt", map_location="cpu", weights_only=False)
            base_mask = base["mask"].numpy() > 0
            N = int(base["num_nodes"])
            aligned, raw, avail = [], [], []
            for t in TEACHERS:
                ym = load_y_mask(t, fold, cid)
                if ym is None:
                    continue
                y, m = ym
                assert y.shape == base_mask.shape and bool((m == base_mask).all()), \
                    f"{cid}/{t}: mask mismatch (expected identical to graphs_reg)"
                mu_t, sd_t = mom[t]
                aligned.append((y - mu_t) / sd_t * sd_ref + mu_ref)
                raw.append(y)
                avail.append(t)
            if len(avail) == 1:
                n_only1 += 1
            A = np.stack(aligned, axis=0)          # [K,N,20] aligned teacher values
            R = np.stack(raw, axis=0)              # [K,N,20] raw teacher values
            # disagreement = population std across aligned teachers (0 where single teacher)
            disagree = A.std(axis=0) if A.shape[0] > 1 else np.zeros_like(A[0])
            disagree = (disagree * base_mask).astype(np.float32)
            for m in modes:
                out = outdirs[m] / f"{cid}.pt"
                if out.exists() and not a.force:
                    continue
                if m == "mean":
                    ystar = A.mean(axis=0)
                elif m == "rawmean":
                    ystar = R.mean(axis=0)
                else:  # gls
                    wv = np.array([w_gls[t] for t in avail], dtype=np.float32)[:, None, None]
                    ystar = (A * wv).sum(axis=0) / wv.sum()
                y_out = np.zeros((N, C.N_TARGETS), dtype=np.float32)
                y_out[base_mask] = ystar[base_mask]
                o = {k: v for k, v in base.items() if k != "esm_feat"}
                o["y"] = torch.from_numpy(y_out)
                o["mask"] = base["mask"]
                o["disagreement"] = torch.from_numpy(disagree)
                o["label_version"] = 2
                o["label_source"] = f"{m}_f{fold}"
                torch.save(o, out)
            n_ok += 1
            if n_ok % 500 == 0:
                print(f"[consensus] fold {fold}: {n_ok}/{len(all_cids)}", flush=True)
        print(f"[consensus] done fold {fold}: {n_ok} cids -> "
              f"{[str(outdirs[m]) for m in modes]} ({n_only1} single-teacher)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
