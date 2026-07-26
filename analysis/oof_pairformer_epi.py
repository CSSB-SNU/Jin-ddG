#!/usr/bin/env python3
"""Leak-free OOF for PairformerEpi across the k=4 epistasis CV folds, with a SHARED fixed epoch.

Each antibody is held out in exactly one fold. For a candidate epoch e, load every fold's ep{e}.pt,
predict on that fold's held-out antibodies, and pool across folds. Select ONE shared epoch e* by the
POOLED Spearman over double+multi variants COMBINED (STANDING user 2026-07-16; single pool, not the
mean of per-category avg-ρ), then report the MODEL (Σs + Σ gated ε) vs the ADDITIVE baseline
(Σs, ε=0; epoch-independent) with a paired per-antibody Wilcoxon. Reporting still shows both avg
per-antibody and pooled ρ per category.

    srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G -t 90 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u analysis/oof_pairformer_epi.py --run-glob 'runs/pfepi_f{f}_*'
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from egnn.pairformer_epi import PairformerEpi
from eval_double_mut import build_combo_arrays, load_dms_double, load_dms_multi
from eval_pairformer_epi import _additive, load_complex

FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"


def load_dms_singles():
    """cid -> [(antibody, node_idx, aa_idx, ddg)] experimental SINGLE-mut DMS ΔΔG (dms_labels_reg.json)."""
    d = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = d["labels"] if isinstance(d, dict) else d
    out = defaultdict(list)
    for r in labs:
        out[r["cid"]].append((r.get("antibody", r["cid"]), int(r["node_idx"]), int(r["aa_idx"]),
                              float(r["ddg"])))
    return out


def preload(cids, device, with_single=False):
    """cid -> (d, b, cb, {'double':[(ab,i,j,ai,aj,ddg)], 'multi':[(ab,nodes,aas,ddg)],
    'single':[(ab,node,aa,ddg)]}) once."""
    dd, dm = load_dms_double(), load_dms_multi()
    ds = load_dms_singles() if with_single else {}
    cache = {}
    for cid in sorted((set(dd) | set(dm)) & set(cids)):
        try:
            got = load_complex(cid, device)
        except Exception:
            got = None
        if got is None:
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        dbl = [(ab, i, j, ai, aj, g) for (ab, i, j, ai, aj, g) in dd.get(cid, [])
               if 0 <= i < L and 0 <= j < L and 0 <= ai < 20 and 0 <= aj < 20]
        mlt = [(ab, ns, aa, g) for (ab, ns, aa, g) in dm.get(cid, [])
               if all(0 <= n < L for n in ns) and all(0 <= x < 20 for x in aa)]
        sgl = [(ab, n, aa, g) for (ab, n, aa, g) in ds.get(cid, [])
               if 0 <= n < L and 0 <= aa < 20]
        cache[cid] = (d, b, cb, {"double": dbl, "multi": mlt, "single": sgl})
    return cache


@torch.no_grad()
def fold_preds(model, device, cache):
    """-> {'double':{ab:(pred,exp,add)}, 'multi':{...}, 'single':{ab:(pred,exp,pred)}} for one fold's
    cached held-out complexes. single = s[node,aa] (the decoded conditional mean) vs exp single ΔΔG;
    the 'add' slot is unused for single (single IS the base)."""
    out = {k: defaultdict(lambda: ([], [], [])) for k in ("double", "multi", "single")}
    for cid, (d, b, cb, recs) in cache.items():
        wt = b["aa_idx"]
        h, s = model.encode_single(b)
        if recs["double"] or recs["multi"]:
            z = model.pair_reps(h, d, wt, b["side"], device)
            for kind in ("double", "multi"):
                rs = recs[kind]
                if not rs:
                    continue
                if kind == "double":
                    combos = [([i, j], [ai, aj]) for (_ab, i, j, ai, aj, _g) in rs]
                else:
                    combos = [(list(ns), list(aa)) for (_ab, ns, aa, _g) in rs]
                arr, _ = build_combo_arrays(combos, 0, device)
                mo = model.composed_ddg(s, z, wt, cb, arr).cpu().numpy()
                ad = _additive(s, arr).cpu().numpy()
                abs_c = [r[0] for r in rs]; ddgs = [r[-1] for r in rs]
                for ab, ddg, pv, av in zip(abs_c, ddgs, mo, ad):
                    p, e, a = out[kind][ab]
                    p.append(float(pv)); e.append(ddg); a.append(float(av))
        sgl = recs.get("single", [])
        if sgl:
            sn = torch.tensor([r[1] for r in sgl], device=device, dtype=torch.long)
            sa = torch.tensor([r[2] for r in sgl], device=device, dtype=torch.long)
            sp = s[sn, sa].cpu().numpy()
            for (ab, _n, _a, g), pv in zip(sgl, sp):
                p, e, a = out["single"][ab]
                p.append(float(pv)); e.append(g); a.append(float(pv))
    return out


def _avg_ab_model(merged_kind):
    rs = [spearmanr(p, e).correlation for (p, e, _a) in merged_kind.values() if len(p) > 2]
    rs = [r for r in rs if r == r]
    return float(np.mean(rs)) if rs else float("nan")


def _combined_ab_rhos(preds, which=0):
    """PER-ANTIBODY Spearman over that antibody's double+multi variants COMBINED. preds =
    kind->{ab:(pred,exp,add)} (fold_preds or merge output). which=0 -> model pred, which=2 -> additive.
    -> {ab: rho}. (Selection metric = mean of these; STANDING user 2026-07-16 -- within-ab pool of
    double+multi, averaged across antibodies, NOT pooled across antibodies.)"""
    ab_pe = defaultdict(lambda: ([], []))
    for kind in ("double", "multi"):
        for ab, tup in preds.get(kind, {}).items():
            ab_pe[ab][0].extend(tup[which]); ab_pe[ab][1].extend(tup[1])
    out = {}
    for ab, (p, e) in ab_pe.items():
        if len(p) > 2:
            r = spearmanr(p, e).correlation
            if r == r:
                out[ab] = float(r)
    return out


def _avg_combined(preds):
    rs = list(_combined_ab_rhos(preds).values())
    return float(np.mean(rs)) if rs else float("nan")


def merge(per_fold_list):
    m = {k: defaultdict(lambda: ([], [], [])) for k in ("double", "multi", "single")}
    for got in per_fold_list:
        for kind in ("double", "multi", "single"):
            for ab, (p, e, a) in got.get(kind, {}).items():
                P, E, A = m[kind][ab]; P += p; E += e; A += a
    return m


def report_single(merged_single, tag):
    """avg per-antibody + pooled Spearman of s[node,aa] vs exp single ΔΔG (no additive/Wilcoxon --
    single has no additive baseline). -> dict."""
    ab_rs, pp, pe, rows = [], [], [], []
    for ab, (p, e, _a) in sorted(merged_single.items()):
        if len(p) > 2:
            r = spearmanr(p, e).correlation
            if r == r:
                ab_rs.append(r); rows.append((ab, len(p), r))
        pp += p; pe += e
    avg = float(np.mean(ab_rs)) if ab_rs else float("nan")
    pooled = float(spearmanr(pp, pe).correlation) if len(pp) > 2 else float("nan")
    print(f"\n=== {tag} SINGLE (n=1) OOF ===")
    print(f"  avg per-ab ρ {avg:.4f} | pooled ρ {pooled:.4f} (n={len(pp)}, n_ab={len(ab_rs)})")
    for ab, n, r in rows:
        print(f"    {ab:26s} n={n:5d}  ρ {r:+.3f}")
    return {"avg": avg, "pooled": pooled, "n_ab": len(ab_rs), "n": len(pp),
            "per_ab": {ab: {"n": n, "rho": r} for ab, n, r in rows}}


def report(merged, tag):
    mo_ab, ad_ab, pp, pe, pa, rows = [], [], [], [], [], []
    for ab, (p, e, a) in sorted(merged.items()):
        if len(p) > 2:
            rm, ra = spearmanr(p, e).correlation, spearmanr(a, e).correlation
            if rm == rm and ra == ra:
                mo_ab.append(rm); ad_ab.append(ra); rows.append((ab, len(p), rm, ra))
        pp += p; pe += e; pa += a
    avg_m = float(np.mean(mo_ab)) if mo_ab else float("nan")
    avg_a = float(np.mean(ad_ab)) if ad_ab else float("nan")
    pw = float("nan")
    if len(mo_ab) >= 2 and any(abs(m - a) > 1e-9 for m, a in zip(mo_ab, ad_ab)):
        try:
            pw = float(wilcoxon(mo_ab, ad_ab).pvalue)
        except ValueError:
            pw = float("nan")
    print(f"\n=== {tag} OOF ===")
    print(f"  avg per-ab ρ: MODEL {avg_m:.4f} vs ADD {avg_a:.4f} (Δ{avg_m-avg_a:+.4f}, "
          f"Wilcoxon p={pw:.4g}, n_ab={len(mo_ab)})")
    print(f"  pooled ρ:     MODEL {spearmanr(pp,pe).correlation:.4f} vs ADD "
          f"{spearmanr(pa,pe).correlation:.4f} (n={len(pp)})")
    for ab, n, rm, ra in rows:
        print(f"    {ab:26s} n={n:5d}  model {rm:+.3f}  add {ra:+.3f}  Δ{rm-ra:+.3f}")
    return {"avg_model": avg_m, "avg_add": avg_a,
            "pooled_model": float(spearmanr(pp, pe).correlation) if len(pp) > 2 else float("nan"),
            "pooled_add": float(spearmanr(pa, pe).correlation) if len(pa) > 2 else float("nan"),
            "wilcoxon_p": pw, "n_ab": len(mo_ab), "n": len(pp),
            "per_ab": {ab: {"n": n, "model": rm, "add": ra} for ab, n, rm, ra in rows}}


def report_combined(merged, tag):
    """Per-antibody Spearman over each antibody's double+multi variants COMBINED (THE selection
    metric), MODEL vs ADDITIVE + paired Wilcoxon; logs every antibody's ρ. -> dict."""
    mo = _combined_ab_rhos(merged, which=0)
    ad = _combined_ab_rhos(merged, which=2)
    abs_ = sorted(set(mo) & set(ad))
    mo_ab = [mo[x] for x in abs_]; ad_ab = [ad[x] for x in abs_]
    avg_m = float(np.mean(mo_ab)) if mo_ab else float("nan")
    avg_a = float(np.mean(ad_ab)) if ad_ab else float("nan")
    pw = float("nan")
    if len(mo_ab) >= 2 and any(abs(x - y) > 1e-9 for x, y in zip(mo_ab, ad_ab)):
        try:
            pw = float(wilcoxon(mo_ab, ad_ab).pvalue)
        except ValueError:
            pw = float("nan")
    print(f"\n=== {tag} DOUBLE+MULTI per-antibody (SELECTION metric) ===")
    print(f"  avg per-ab ρ: MODEL {avg_m:.4f} vs ADD {avg_a:.4f} (Δ{avg_m-avg_a:+.4f}, "
          f"Wilcoxon p={pw:.4g}, n_ab={len(abs_)})")
    for x in abs_:
        print(f"    {x:26s} model {mo[x]:+.3f}  add {ad[x]:+.3f}  Δ{mo[x]-ad[x]:+.3f}")
    return {"avg_model": avg_m, "avg_add": avg_a, "wilcoxon_p": pw, "n_ab": len(abs_),
            "per_ab": {x: {"model": mo[x], "add": ad[x]} for x in abs_}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-glob", default="runs/pfepi_f{f}_*")
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    ap.add_argument("--out", default="figures/pfepi_oof/oof_report.json")
    ap.add_argument("--prune", type=int, default=0, help="1 = delete non-selected ep*.pt after")
    ap.add_argument("--with-single", type=int, default=0,
                    help="1 = also report held-out SINGLE-mut (n=1) Spearman for the joint model's single "
                         "track vs a fold-matched FROZEN l2rwsr_l3 reference (did unfreezing help single "
                         "generalization?).")
    ap.add_argument("--frozen-ref-glob", default="ckpt/l2rwsr_l3_cv_f{f}_*/ep5.pt",
                    help="glob for the fold-matched frozen single-track reference checkpoint.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    folds = json.loads(open(a.folds).read())
    dev = a.device

    # resolve run dir + available epochs + preloaded held-out complexes per fold
    fold_dir, fold_eps, fold_cache = {}, {}, {}
    for f in range(folds["k"]):
        cand = sorted(glob.glob(a.run_glob.format(f=f)))
        if not cand:
            print(f"[oof] fold {f}: NO run dir -- skipped", flush=True); continue
        rd = cand[-1]; fold_dir[f] = rd
        eps = sorted(int(re.search(r"ep(\d+)\.pt$", p).group(1))
                     for p in glob.glob(rd + "/ep*.pt"))
        fold_eps[f] = set(eps)
        fold_cache[f] = preload(set(folds["folds"][f]["test_cids"]), dev,
                                with_single=bool(a.with_single))
        print(f"[oof] fold {f}: {rd.split('/')[-1]}  epochs={len(eps)}  cids={list(fold_cache[f])}", flush=True)
    used = sorted(fold_dir)
    if not used:
        raise RuntimeError("no fold run dirs found")
    common = sorted(set.intersection(*(fold_eps[f] for f in used)))
    if not common:
        raise RuntimeError("no common epoch across folds; train with --save-epoch-ckpts")

    def load_model_ep(f, e):
        ck = torch.load(f"{fold_dir[f]}/ep{e}.pt", map_location=dev, weights_only=False)
        model = PairformerEpi(**ck["model_kwargs"]).to(dev)
        model.load_state_dict(ck["model_state"]); model.eval()
        return model

    # sweep every epoch: merged (for shared e*) + PER-FOLD scores (for per-fold best-epoch)
    curve = []
    fold_curve = {f: [] for f in used}          # f -> [{epoch, double_avg, multi_avg, combined}]
    for e in common:
        per_fold = []
        for f in used:
            got = fold_preds(load_model_ep(f, e), dev, fold_cache[f])
            per_fold.append(got)
            fda, fma = _avg_ab_model(got["double"]), _avg_ab_model(got["multi"])
            fold_curve[f].append({"epoch": e, "double_avg": fda, "multi_avg": fma,
                                  "dm_avg": _avg_combined(got)})
        m = merge(per_fold)
        da, ma = _avg_ab_model(m["double"]), _avg_ab_model(m["multi"])
        dm_avg = _avg_combined(m)
        curve.append({"epoch": e, "double_avg": da, "multi_avg": ma, "dm_avg": dm_avg})
        print(f"[oof] ep{e:03d}  double_avg {da:.4f}  multi_avg {ma:.4f}  "
              f"AVG(d+m per-ab) {dm_avg:.4f}", flush=True)

    def argmax_combined(rows):   # STANDING (user 2026-07-16): select by AVG per-antibody double+multi ρ
        return max(rows, key=lambda r: (r["dm_avg"] if r["dm_avg"] == r["dm_avg"] else -1e9))["epoch"]

    # (1) SHARED best epoch (leak-free: one e* for all folds)
    estar = argmax_combined(curve)
    print(f"\n[oof] ===== (1) SHARED best epoch e* = {estar} (leak-free) =====", flush=True)
    m_shared = merge([fold_preds(load_model_ep(f, estar), dev, fold_cache[f]) for f in used])
    shared = {"e_star": estar,
              "combined": report_combined(m_shared, f"[SHARED e*={estar}]"),
              "double": report(m_shared["double"], f"[SHARED e*={estar}] DOUBLE (n=2)"),
              "multi": report(m_shared["multi"], f"[SHARED e*={estar}] MULTI (n>=3)")}

    # (2) PER-FOLD best epoch (optimistic; per-fold epoch cherry-pick = mild leak, for comparison)
    efstar = {f: argmax_combined(fold_curve[f]) for f in used}
    print(f"\n[oof] ===== (2) PER-FOLD best epochs = "
          f"{ {f: efstar[f] for f in used} } (optimistic) =====", flush=True)
    m_pf = merge([fold_preds(load_model_ep(f, efstar[f]), dev, fold_cache[f]) for f in used])
    perfold = {"e_per_fold": {str(f): efstar[f] for f in used},
               "combined": report_combined(m_pf, "[PER-FOLD best]"),
               "double": report(m_pf["double"], "[PER-FOLD best] DOUBLE (n=2)"),
               "multi": report(m_pf["multi"], "[PER-FOLD best] MULTI (n>=3)")}

    # (3) held-out SINGLE (n=1): joint single track (at e* and per-fold) vs fold-matched FROZEN l2rwsr_l3
    single_block = None
    if a.with_single:
        print(f"\n[oof] ===== (3) held-out SINGLE (n=1) generalization =====", flush=True)
        js_shared = report_single(m_shared["single"], f"[JOINT e*={estar}]")
        js_pf = report_single(m_pf["single"], "[JOINT per-fold]")
        mk = torch.load(f"{fold_dir[used[0]]}/ep{estar}.pt", map_location=dev,
                        weights_only=False)["model_kwargs"]
        ref_folds = []
        for f in used:
            cand = sorted(glob.glob(a.frozen_ref_glob.format(f=f)))
            if not cand:
                print(f"[oof] fold {f}: no frozen-ref ckpt ({a.frozen_ref_glob.format(f=f)})", flush=True)
                continue
            ref = PairformerEpi(**mk).to(dev)
            rck = torch.load(cand[-1], map_location=dev, weights_only=False)
            ref.egnn.load_state_dict(rck["model_state"], strict=False); ref.eval()
            ref_folds.append(fold_preds(ref, dev, fold_cache[f]))
        rs_ref = report_single(merge(ref_folds)["single"], "[FROZEN-REF l2rwsr_l3]") if ref_folds else None
        single_block = {"joint_shared": js_shared, "joint_per_fold": js_pf, "frozen_ref": rs_ref}

    rep = {"shared_best": shared, "per_fold_best": perfold, "single": single_block,
           "curve": curve, "fold_curve": fold_curve}
    outp = Path(a.out) if a.out.startswith("/") else Path("/home/psh/MetaLearning") / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rep, indent=1))
    print(f"\n[oof] wrote {outp}", flush=True)

    if a.prune:
        keep = {estar} | set(efstar.values())
        for f in used:
            for p in glob.glob(f"{fold_dir[f]}/ep*.pt"):
                if int(re.search(r"ep(\d+)\.pt$", p).group(1)) not in keep:
                    Path(p).unlink()
        print(f"[oof] pruned per-epoch ckpts (kept {sorted(keep)})", flush=True)


if __name__ == "__main__":
    main()
