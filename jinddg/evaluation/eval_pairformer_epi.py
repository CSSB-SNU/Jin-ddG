#!/usr/bin/env python3
"""Evaluate PairformerEpi on DMS ground truth + shared per-complex loader.

Prediction for a variant M:  ΔΔG(M) = Σ_i s(i,a_i) + Σ_{i<j} g(d_ij)·ε(i,a_i;j,a_j)
  * double (n=2)  -> DMS double ΔΔG (epistasis_labels, src design/multi/adali, binders)
  * multi  (n>=3) -> DMS multi  ΔΔG (same src, binders)

Reports per-antibody + pooled Spearman for the MODEL vs the ADDITIVE baseline (Σ s only, ε=0),
so the epistasis head's contribution is isolated. Reuses multi_mut_data's DMS label loaders and
build_combo_arrays. Per-complex (Pairformer is intra-complex); the EGNN + Pairformer forward run
exactly once per complex and every variant gathers from the cached (s, z).

    srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G -t 60 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u -m jinddg.evaluation.eval_pairformer_epi --ckpt runs/<name>/best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for bench/ and analysis/
from jinddg import config as C
from jinddg.dataset import attach_if, attach_mpnn, collate, to_device
from jinddg.model.model_multiple_mut import PairformerEpi, N_AA
from jinddg.evaluation.multi_mut_data import (attach_geom, load_dms_double, load_dms_multi,
                             build_combo_arrays)


# --------------------------------------------------------------------------- #
# per-complex loader (shared with the trainer)                                #
# --------------------------------------------------------------------------- #
def load_complex(cid: str, device):
    """DMS eval graph (dms_graph_path) + if/mpnn/geom. Returns (d_cpu, b_dev, cb_dev) or None.
      d_cpu : raw graph dict (build_pair_features moves its mpnn fields to device itself)
      b_dev : collated 1-graph batch on device (for egnn.encode)
      cb_dev: virtual-CB coords [L,3] on device (soft-gate distance)"""
    p = C.dms_graph_path(cid)
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=True, required=True)
    attach_if(d, cid, dms=True, required=True, want_unbound=True)
    attach_geom(d)
    b = to_device(collate([d]), device)
    cb = d["cb_pos"].to(device).float()
    return d, b, cb


def _additive(s: torch.Tensor, combo: dict) -> torch.Tensor:
    """Σ s(i,a_i) per combo (ε=0 additive baseline) -> [Q]."""
    Q = int(combo["n_combo"])
    if Q == 0:
        return s.new_zeros(0)
    sv = s[combo["combo_single_node"], combo["combo_single_aa"]]
    return s.new_zeros(Q).index_add(0, combo["combo_single_gid"], sv)


def _rho(p, e):
    return float(spearmanr(p, e).correlation) if len(p) > 2 else float("nan")


def _avg_ab(per):
    rs = [spearmanr(pp, ee).correlation for pp, ee in per.values() if len(pp) > 2]
    rs = [r for r in rs if r == r]
    return (float(np.mean(rs)) if rs else float("nan")), len(rs)


@torch.no_grad()
def evaluate(model: PairformerEpi, device, only_cids: set | None = None,
             verbose: bool = True, multi: bool = True) -> dict:
    model.eval()
    dd = load_dms_double()
    dm = load_dms_multi() if multi else {}
    cids = sorted(set(dd) | set(dm))
    if only_cids is not None:
        cids = [c for c in cids if c in only_cids]

    # model (mo) & additive (ad) collectors, pooled + per-antibody, for double (d) and multi (m)
    d_mo_pool, d_ad_pool, d_e_pool = [], [], []
    d_mo_ab, d_ad_ab = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    m_mo_pool, m_ad_pool, m_e_pool = [], [], []
    m_mo_ab, m_ad_ab = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    n_skip = 0

    for cid in cids:
        try:
            got = load_complex(cid, device)
        except Exception:
            got = None
        if got is None:
            n_skip += 1
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        h, s = model.encode_single(b)
        z = model.pair_reps(h, d, b["aa_idx"], b["side"], device)
        wt = b["aa_idx"]

        def run(records, kind):
            """records for a cid; kind='double' -> (ab,i,j,ai,aj,ddg); 'multi' -> (ab,nodes,aas,ddg)."""
            combos, abs_c, ddgs = [], [], []
            for r in records:
                if kind == "double":
                    ab, i, j, ai, aj, ddg = r
                    if not (0 <= i < L and 0 <= j < L and 0 <= ai < N_AA and 0 <= aj < N_AA):
                        continue
                    combos.append(([i, j], [ai, aj]))
                else:
                    ab, nodes, aas, ddg = r
                    if not (all(0 <= n < L for n in nodes) and all(0 <= a < N_AA for a in aas)):
                        continue
                    combos.append((list(nodes), list(aas)))
                abs_c.append(ab); ddgs.append(ddg)
            if not combos:
                return None
            arr, _ = build_combo_arrays(combos, 0, device)
            mo = model.composed_ddg(s, z, wt, cb, arr).cpu().numpy()
            ad = _additive(s, arr).cpu().numpy()
            return abs_c, ddgs, mo, ad

        if cid in dd:
            out = run(dd[cid], "double")
            if out:
                abs_c, ddgs, mo, ad = out
                for ab, ddg, pv, av in zip(abs_c, ddgs, mo, ad):
                    d_mo_pool.append(float(pv)); d_ad_pool.append(float(av)); d_e_pool.append(ddg)
                    d_mo_ab[ab][0].append(float(pv)); d_mo_ab[ab][1].append(ddg)
                    d_ad_ab[ab][0].append(float(av)); d_ad_ab[ab][1].append(ddg)
        if multi and cid in dm:
            out = run(dm[cid], "multi")
            if out:
                abs_c, ddgs, mo, ad = out
                for ab, ddg, pv, av in zip(abs_c, ddgs, mo, ad):
                    m_mo_pool.append(float(pv)); m_ad_pool.append(float(av)); m_e_pool.append(ddg)
                    m_mo_ab[ab][0].append(float(pv)); m_mo_ab[ab][1].append(ddg)
                    m_ad_ab[ab][0].append(float(av)); m_ad_ab[ab][1].append(ddg)

    d_avg, d_nab = _avg_ab(d_mo_ab); da_avg, _ = _avg_ab(d_ad_ab)
    m_avg, m_nab = _avg_ab(m_mo_ab); ma_avg, _ = _avg_ab(m_ad_ab)
    # checkpoint-selection metric (STANDING user 2026-07-16): PER-ANTIBODY Spearman over that
    # antibody's double+multi variants COMBINED, then AVERAGED across antibodies (NOT pooled across
    # antibodies). Also expose per-antibody rho (model & additive) for logging.
    a_mo_ab = defaultdict(lambda: ([], [])); a_ad_ab = defaultdict(lambda: ([], []))
    for ab, (pp, ee) in list(d_mo_ab.items()) + list(m_mo_ab.items()):
        a_mo_ab[ab][0].extend(pp); a_mo_ab[ab][1].extend(ee)
    for ab, (pp, ee) in list(d_ad_ab.items()) + list(m_ad_ab.items()):
        a_ad_ab[ab][0].extend(pp); a_ad_ab[ab][1].extend(ee)
    a_avg, a_nab = _avg_ab(a_mo_ab); aa_avg, _ = _avg_ab(a_ad_ab)
    all_ab_rho = {ab: _rho(pp, ee) for ab, (pp, ee) in sorted(a_mo_ab.items()) if len(pp) > 2}
    all_ab_rho = {ab: r for ab, r in all_ab_rho.items() if r == r}
    all_ab_add = {ab: _rho(pp, ee) for ab, (pp, ee) in sorted(a_ad_ab.items()) if len(pp) > 2}
    all_ab_add = {ab: r for ab, r in all_ab_add.items() if r == r}
    res = {
        "double_avg": d_avg, "double_pooled": _rho(d_mo_pool, d_e_pool),
        "double_add_avg": da_avg, "double_add_pooled": _rho(d_ad_pool, d_e_pool),
        "double_n": len(d_e_pool), "double_nab": d_nab,
        "multi_avg": m_avg, "multi_pooled": _rho(m_mo_pool, m_e_pool),
        "multi_add_avg": ma_avg, "multi_add_pooled": _rho(m_ad_pool, m_e_pool),
        "multi_n": len(m_e_pool), "multi_nab": m_nab, "n_skip_cid": n_skip,
        # all = double+multi combined WITHIN antibody, averaged over antibodies:
        "all_avg": a_avg, "all_add_avg": aa_avg, "all_nab": a_nab,
        "all_pooled": _rho(d_mo_pool + m_mo_pool, d_e_pool + m_e_pool),   # cross-ab pool (reference)
        "all_ab_rho": all_ab_rho, "all_ab_add": all_ab_add,
    }
    if verbose:
        print(f"[eval] DOUBLE avg ρ {res['double_avg']:.4f} (add {res['double_add_avg']:.4f}) | "
              f"pooled {res['double_pooled']:.4f} (add {res['double_add_pooled']:.4f}) "
              f"n={res['double_n']} {d_nab}ab")
        print(f"[eval] MULTI  avg ρ {res['multi_avg']:.4f} (add {res['multi_add_avg']:.4f}) | "
              f"pooled {res['multi_pooled']:.4f} (add {res['multi_add_pooled']:.4f}) "
              f"n={res['multi_n']} {m_nab}ab | skipped {n_skip}")
        print(f"[eval] ALL(d+m within-ab) AVG ρ {res['all_avg']:.4f} (add {res['all_add_avg']:.4f}) "
              f"{a_nab}ab")
        for ab in sorted(all_ab_rho):
            print(f"         {ab:26s} model {all_ab_rho[ab]:+.3f}  add {all_ab_add.get(ab, float('nan')):+.3f}")
    return res


@torch.no_grad()
def evaluate_generic(model: PairformerEpi, device, labels: dict, loader, max_l: int = 0,
                     unit: str = "complex", verbose: bool = False) -> dict:
    """evaluate() for a NON-DMS label set (e.g. SKEMPI), grouped by complex instead of antibody.

      labels : {cid: [(nodes[list], aas[list], ddg_exp)]}   -- n_mut>=2, already node-mapped
      loader : cid -> (d, b, cb) or None                    -- e.g. the trainer's load_skempi_complex

    Returns the SAME keys as evaluate() so the training loop's selection code is unchanged:
    'double' = n_mut==2, 'multi' = n_mut>=3, 'all' = both combined WITHIN a complex then averaged
    over complexes. The per-unit dicts are keyed by cid."""
    model.eval()
    d_mo_pool, d_ad_pool, d_e_pool = [], [], []
    m_mo_pool, m_ad_pool, m_e_pool = [], [], []
    d_mo_u, d_ad_u = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    m_mo_u, m_ad_u = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    n_skip = 0

    for cid in sorted(labels):
        try:
            got = loader(cid)
        except Exception:  # noqa: BLE001
            got = None
        if got is None:
            n_skip += 1
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        if max_l and L > max_l:
            n_skip += 1
            continue
        h, s = model.encode_single(b)
        z = model.pair_reps(h, d, b["aa_idx"], b["side"], device)
        wt = b["aa_idx"]
        for kind, sel in (("double", lambda n: n == 2), ("multi", lambda n: n >= 3)):
            combos, ddgs = [], []
            for nodes, aas, ddg in labels[cid]:
                if not sel(len(nodes)):
                    continue
                if not (all(0 <= n < L for n in nodes) and all(0 <= x < N_AA for x in aas)):
                    continue
                combos.append((list(nodes), list(aas))); ddgs.append(float(ddg))
            if not combos:
                continue
            arr, _ = build_combo_arrays(combos, 0, device)
            mo = model.composed_ddg(s, z, wt, cb, arr).cpu().numpy()
            ad = _additive(s, arr).cpu().numpy()
            mp, ap_, ep = ((d_mo_pool, d_ad_pool, d_e_pool) if kind == "double"
                           else (m_mo_pool, m_ad_pool, m_e_pool))
            mu, au = (d_mo_u, d_ad_u) if kind == "double" else (m_mo_u, m_ad_u)
            for ddg, pv, av in zip(ddgs, mo, ad):
                mp.append(float(pv)); ap_.append(float(av)); ep.append(ddg)
                mu[cid][0].append(float(pv)); mu[cid][1].append(ddg)
                au[cid][0].append(float(av)); au[cid][1].append(ddg)

    d_avg, d_nu = _avg_ab(d_mo_u); da_avg, _ = _avg_ab(d_ad_u)
    m_avg, m_nu = _avg_ab(m_mo_u); ma_avg, _ = _avg_ab(m_ad_u)
    a_mo_u = defaultdict(lambda: ([], [])); a_ad_u = defaultdict(lambda: ([], []))
    for u, (pp, ee) in list(d_mo_u.items()) + list(m_mo_u.items()):
        a_mo_u[u][0].extend(pp); a_mo_u[u][1].extend(ee)
    for u, (pp, ee) in list(d_ad_u.items()) + list(m_ad_u.items()):
        a_ad_u[u][0].extend(pp); a_ad_u[u][1].extend(ee)
    a_avg, a_nu = _avg_ab(a_mo_u); aa_avg, _ = _avg_ab(a_ad_u)
    all_u_rho = {u: _rho(pp, ee) for u, (pp, ee) in sorted(a_mo_u.items()) if len(pp) > 2}
    all_u_rho = {u: r for u, r in all_u_rho.items() if r == r}
    all_u_add = {u: _rho(pp, ee) for u, (pp, ee) in sorted(a_ad_u.items()) if len(pp) > 2}
    all_u_add = {u: r for u, r in all_u_add.items() if r == r}
    res = {
        "double_avg": d_avg, "double_pooled": _rho(d_mo_pool, d_e_pool),
        "double_add_avg": da_avg, "double_add_pooled": _rho(d_ad_pool, d_e_pool),
        "double_n": len(d_e_pool), "double_nab": d_nu,
        "multi_avg": m_avg, "multi_pooled": _rho(m_mo_pool, m_e_pool),
        "multi_add_avg": ma_avg, "multi_add_pooled": _rho(m_ad_pool, m_e_pool),
        "multi_n": len(m_e_pool), "multi_nab": m_nu, "n_skip_cid": n_skip,
        "all_avg": a_avg, "all_add_avg": aa_avg, "all_nab": a_nu,
        "all_pooled": _rho(d_mo_pool + m_mo_pool, d_e_pool + m_e_pool),
        "all_add_pooled": _rho(d_ad_pool + m_ad_pool, d_e_pool + m_e_pool),
        "all_ab_rho": all_u_rho, "all_ab_add": all_u_add,
    }
    if verbose:
        print(f"[eval:{unit}] DOUBLE avg ρ {res['double_avg']:.4f} (add {res['double_add_avg']:.4f}) "
              f"pooled {res['double_pooled']:.4f} (add {res['double_add_pooled']:.4f}) n={res['double_n']}")
        print(f"[eval:{unit}] MULTI  avg ρ {res['multi_avg']:.4f} (add {res['multi_add_avg']:.4f}) "
              f"pooled {res['multi_pooled']:.4f} (add {res['multi_add_pooled']:.4f}) n={res['multi_n']}")
        print(f"[eval:{unit}] ALL avg ρ {res['all_avg']:.4f} (add {res['all_add_avg']:.4f}) "
              f"pooled {res['all_pooled']:.4f} (add {res['all_add_pooled']:.4f}) "
              f"{a_nu} {unit}s | skipped {n_skip}")
    return res


def load_model(ckpt: str, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = PairformerEpi(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model_state"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model = load_model(args.ckpt, args.device)
    evaluate(model, args.device, verbose=True)


if __name__ == "__main__":
    main()
