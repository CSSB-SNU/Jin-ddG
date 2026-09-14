#!/usr/bin/env python3
"""Train PairformerEpi: a pairwise-epistasis-residual head over a FROZEN additive EGNN backbone,
SUPERVISED directly on experimental DMS multiple mutations.

    ΔΔG(M) = Σ_i s(i,a_i) + Σ_{i<j} g(d_ij)·ε(i,a_i;j,a_j)          (s = frozen EGNN, ε = Pairformer)

Loss = magnitude-reweighted Huber on the COMPOSED variant ΔΔG vs the experimental DMS ΔΔG, over
ALL |M|>=2 (double n=2 AND n>=3). NO single loss (single ΔΔG is the frozen EGNN's job). Per-complex:
the EGNN + Pairformer forward run exactly once per complex per step; every variant's loss gathers
from the cached (s, z).

Leak-free protocol (epistasis_cv_bb_folds.json, k=4 backbone-aligned folds):
  * held-out fold = folds[fold]['test_cids'] (the DMS antibodies of the held-out antigen clusters)
    -> the eval probe. TRAIN = DMS multi of the NON-held-out antibodies.
  * frozen backbone = the FOLD-MATCHED single-mutation checkpoint (--init-ckpt) whose training and
    meta-val did NOT see the held-out fold's antigens.

Use scripts/sbatch_ctx6_pfepi.sh rather than the line below -- it pins MLGRAPH_NS and reads the
member's selected epoch instead of hardcoding one. Shown here only to name the arguments:

    MLGRAPH_NS=_ctx6 srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=48G -t 12:00:00 \
      pixi run --manifest-path "$PWD/pixi.toml" \
      python -u -m jinddg.train.train_model_multi_mut --fold 0 \
        --init-ckpt 'runs/ctx6/l2rwsr_default_nu15_cv_f0_*/ep7.pt' \
        --run-name ctx6/pfepiDIST_default_nu15_f0 --epi-output distogram --epi-reweight 3
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for bench/ and analysis/
from jinddg import config as C
from collections import defaultdict
from jinddg.dataset import attach_if, attach_mpnn, collate, to_device
from jinddg.train.losses import (masked_distribution_ce_loss, within_complex_rank_loss,
                         composed_tailmass_rank_loss)
from jinddg.model.model_multi_mut import PairformerEpi, N_AA
from jinddg.evaluation.multi_mut_data import attach_geom, build_combo_arrays, load_dms_double, load_dms_multi
from jinddg.evaluation.eval_pairformer_epi import evaluate, evaluate_generic, load_complex

RUNS = C.RUNS_DIR
FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"
# label_kind -> loss family. ddg = real ΔΔG (magnitude Huber); the proxies keep only within-complex
# ORDER (assay-specific/compressed absolute scale) -> per-complex ranking loss.
HUBER_KINDS = {"ddg"}
RANK_KINDS = {"apparent_kd", "enrichment", "proxy_ratio", "specificity"}
GAP_BY_KIND = {"apparent_kd": 0.25, "enrichment": 0.3, "proxy_ratio": 0.5, "specificity": 0.5}

# --- composed tail-mass aux: A[q,k,t] = F_base^q(T_t − c_k), the FROZEN single-conv CDF at (T − res_center).
#     m[q,t] = softmax(res_logits[q]) · A[q,:,t] = P[ΔΔG(M)<T_t]. Frozen backbone -> memoize per variant. ---
_CTAIL_A_CACHE: dict = {}


def _base_cdf(lg_soft, nodes, aas, s_centers, dx=0.2):
    """CDF of the convolution of the constituent single distograms (frozen). Returns (grid, cdf)."""
    lo = float(np.min(s_centers))
    gidx = np.clip(np.round((np.asarray(s_centers) - lo) / dx).astype(int), 0, None)
    G = int(gidx.max()) + 1
    conv = None
    start = 0.0
    for n, a in zip(nodes, aas):
        h = np.zeros(G)
        np.add.at(h, gidx, lg_soft[int(n), int(a)])
        conv = h if conv is None else np.convolve(conv, h)
        start += lo
    conv = conv / max(conv.sum(), 1e-12)
    grid = start + np.arange(len(conv)) * dx
    return grid, np.cumsum(conv)


def _ctail_A(cid, lg_soft, nodes, aas, s_centers, res_centers, thresholds, dx=0.2):
    """A[k,t] = P[base_conv < (T_t − res_center_k)] (no-grad, cached per frozen variant)."""
    key = (cid, tuple(sorted(zip(map(int, nodes), map(int, aas)))))
    hit = _CTAIL_A_CACHE.get(key)
    if hit is not None:
        return hit
    grid, cdf = _base_cdf(lg_soft, nodes, aas, s_centers, dx)
    rc = np.asarray(res_centers, float)
    A = np.zeros((len(rc), len(thresholds)), np.float32)
    for t, T in enumerate(thresholds):
        idx = np.searchsorted(grid, T - rc, side="left") - 1
        A[:, t] = np.where(idx < 0, 0.0, cdf[np.clip(idx, 0, len(cdf) - 1)])
    _CTAIL_A_CACHE[key] = A
    return A


def gather_variants(cid: str, L: int, max_nmut: int = 0):
    """All experimental variants of a cid as (nodes[list], aas[list], ddg), doubles + n>=3,
    validity-checked against the graph node count L. Uses multi_mut_data's DMS loaders.
    max_nmut>0 drops variants above that mutation count."""
    out = []
    for r in load_dms_double().get(cid, []):
        _ab, i, j, ai, aj, ddg = r
        if 0 <= i < L and 0 <= j < L and 0 <= ai < N_AA and 0 <= aj < N_AA:
            out.append(([i, j], [ai, aj], ddg))
    for r in load_dms_multi().get(cid, []):
        _ab, nodes, aas, ddg = r
        if max_nmut and len(nodes) > max_nmut:
            continue
        if all(0 <= n < L for n in nodes) and all(0 <= a < N_AA for a in aas):
            out.append((list(nodes), list(aas), ddg))
    return out


_REG_SINGLES = None


def dms_single_by_cid():
    """{cid: [(node_idx, aa_idx, ddg)]} experimental SINGLE-mutation DMS ΔΔG, from the chain-aware,
    identity-verified reg labels (dms_labels_reg.json). Node/aa indices share the dms-graph node
    order used by load_complex/gather_variants, so s[node,aa] gathers the matching prediction."""
    global _REG_SINGLES
    if _REG_SINGLES is None:
        d = json.loads(C.REG_DMS_LABELS_JSON.read_text())
        labs = d["labels"] if isinstance(d, dict) else d
        m = defaultdict(list)
        for r in labs:
            m[r["cid"]].append((int(r["node_idx"]), int(r["aa_idx"]), float(r["ddg"])))
        _REG_SINGLES = m
    return _REG_SINGLES


def leakfree_single_cids(test_cids):
    """single-bearing DMS cids whose ANTIGEN CLUSTER is not shared with any held-out test_cid
    (cluster granularity, cache/dms_antigen_cluster.json -- the same key group_kfold_by_cluster used,
    so Trastuzumab/Pertuzumab count as distinct clusters). test_cids empty (=no-split overfit) => ALL
    single-bearing cids. A cid is used iff it has a known cluster, that cluster isn't held out, and it
    is not itself a held-out test cid."""
    clu = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    singles = dms_single_by_cid()
    held = {clu[c] for c in test_cids if c in clu}
    return [cid for cid in singles
            if cid in clu and clu[cid] not in held and cid not in set(test_cids)]


def load_skempi_multi(max_nmut: int = 0):
    """cid -> [(nodes, aas, ddg_exp)] for SKEMPI multi (src=skempi_multi, n>=2; general PPI + ab-ag).
    max_nmut>0 additionally drops variants with n_mut above it (same filter must be used at eval)."""
    d = json.loads((C.CACHE_DIR / "epistasis_labels.json").read_text())
    out = defaultdict(list)
    for r in d.get("train_val", []) + d.get("eval", []):
        if r.get("src") != "skempi_multi" or int(r["n_mut"]) < 2:
            continue
        if max_nmut and int(r["n_mut"]) > max_nmut:
            continue
        nodes = [int(m["node_idx"]) for m in r["muts"]]
        aas = [int(m["aa_idx"]) for m in r["muts"]]
        out[r["cid"]].append((nodes, aas, float(r["ddg_exp"])))
    return out


def load_skempi_aug_multi(path):
    """cid -> [(nodes, aas, ddg_exp)] for the Prompt-DDG SKEMPI_v2_aug MULTI labels
    (src=skempi_aug, n>=2; the cache must be present -- its builder is no longer shipped). Node/aa indices already
    map onto the SKEMPI graph nodes, so the loader mirrors load_skempi_multi -- same schema, different
    file. ddg_exp is a Prompt-DDG PSEUDO-label (distillation target), not experimental."""
    d = json.loads(Path(path).read_text())
    out = defaultdict(list)
    for r in d.get("labels", []):
        if int(r["n_mut"]) < 2:
            continue
        nodes = [int(m["node_idx"]) for m in r["muts"]]
        aas = [int(m["aa_idx"]) for m in r["muts"]]
        out[r["cid"]].append((nodes, aas, float(r["ddg_exp"])))
    return out


def load_foldx_multi_labels(path, max_per_cid=0):
    """cid -> [(nodes, aas, ddg)] for the FoldX double/triple DISTILLATION set.

    Source = -m jinddg.data.build_multimut_labels over cache/foldx_multi.sALL.csv joined to
    cache/multimut_candidates.jsonl (8.28M combos over 4967 SAbDab complexes; ~50/50 double/triple).
    `ddg` is a FoldX PSEUDO-label, never an experimental measurement -- which is exactly why this
    source needs no antigen fold split (STANDING: leakage-experimental-only-and-deferred).

    node_idx is indexed against the BASE cache/graphs_reg the candidates were enumerated on. That
    stays valid under MLGRAPH_NS=_ctx6: the ctx6 shell APPENDS context nodes, leaving the core nodes
    as a prefix with identical (chain, label_seq, aa) -- verified on 60/60 complexes before this
    loader was written. If that ever changes, every combo silently moves to the wrong residue.
    """
    out = defaultdict(list)
    n = 0
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            cid = r["cid"]
            if max_per_cid and len(out[cid]) >= max_per_cid:
                continue
            out[cid].append(([int(m["node_idx"]) for m in r["muts"]],
                             [int(m["aa_idx"]) for m in r["muts"]],
                             float(r["ddg"])))
            n += 1
    print(f"[pfepi] foldx-multi labels: {n:,} variants over {len(out)} complexes "
          f"(cap/cid={max_per_cid or 'none'})", flush=True)
    return out


def load_foldx_complex(cid: str, device):
    """TRAIN-graph twin of eval_pairformer_epi.load_complex, for the FoldX distillation complexes.

    load_complex() reads the DMS EVAL graph (C.dms_graph_path + attach_*(dms=True)); these 4967
    complexes are the FoldX training set, so the graph and its mpnn/if companions come from the
    train-side caches instead (C.REG_GRAPH_CACHE, dms=False). Everything downstream -- collate,
    virtual-CB gate, node indexing -- is identical.
    """
    p = C.REG_GRAPH_CACHE / f"{cid}.pt"
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=False, required=True)
    attach_if(d, cid, dms=False, required=True, want_unbound=True)
    attach_geom(d)
    b = to_device(collate([d]), device)
    cb = d["cb_pos"].to(device).float()
    return d, b, cb


def epi_reweight_step(model, base, eps_var, probe, res_edges_t, opt, meta_lr: float,
                      clip: float = 5.0):
    """L2RW (Ren et al. 2018) for the ε head: reweight PSEUDO-LABELLED variants by how much each one
    helps the loss on a REAL-DMS probe complex (user 2026-09-08).

    Why this exists. The single-mut trainer has L2RW; this one never did. The pseudo-label sources
    (FoldX multi, or the ε head's own predictions) carry no experimental signal at all, so nothing in
    the old recipe could tell a useful pseudo-label from a misleading one. The DMS multi-mutation
    labels — the set the supervised ε head was trained on — become the meta-val PROBE instead, and
    the meta-gradient decides per variant how much the pseudo-label is worth.

    `base` is the per-variant loss vector [Q] of the TRAIN complex, grad-carrying and NOT yet reduced;
    one weight per variant ('entry' granularity in the single-mut sense). Thousands of variants per
    complex make Ren's all-zero collapse effectively impossible, which is why there is no per-complex
    option here.

    `probe` = (bundle, res_target) for ONE DMS complex, where bundle is what PairformerEpi.forward
    consumes — that method exists precisely so torch.func.functional_call can run the virtual step;
    see its docstring. In distogram mode forward returns (res_logits, sum_s), so the probe loss is the
    SAME residual CE as training, measured on real ΔΔG.

    Returns (loss_value, w_mean, w_frac_zero) or None when the step is degenerate.
    """
    from torch.func import functional_call
    if base.numel() == 0:
        return None
    params = dict(model.named_parameters())
    tr = [n for n, p in params.items() if p.requires_grad]
    if not tr:
        return None

    l_f = (eps_var * base).sum()                       # value 0; the graph carries d/d eps
    grads = torch.autograd.grad(l_f, [params[n] for n in tr], create_graph=True, allow_unused=True)
    gmap = dict(zip(tr, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}

    bundle_v, tgt_v = probe
    was = model.training
    model.eval()
    try:
        out_v = functional_call(model, theta_hat, (bundle_v,))
        res_logits_v, sum_s_v = out_v
        if res_logits_v.numel() == 0:
            return None
        # residual target recomputed from THIS forward's own sum_s, not cached: the additive base
        # moves as the trunk moves, and a stale `add` would make the probe measure the wrong residual.
        res_t_v = tgt_v - sum_s_v.detach()
        l_val = masked_distribution_ce_loss(
            res_logits_v.unsqueeze(1), res_t_v.unsqueeze(1),
            torch.ones_like(res_t_v).unsqueeze(1), edges=res_edges_t, reduction="mean")
    finally:
        if was:
            model.train()

    grad_eps = torch.autograd.grad(l_val, eps_var, retain_graph=True)[0]
    w_tilde = (-grad_eps).clamp(min=0.0)                        # Ren Eq. 7-9 hard clamp
    den = w_tilde.sum()
    if float(den) <= 0.0:
        # DEGENERATE: every variant's gradient points AWAY from reducing the probe loss, so the
        # clamp zeroes all of them. metalearn.reweight_step's contract for an unusable meta step is
        # to return None and let the caller "fall back to the standard step" -- the same contract is
        # extended here, because the alternative is what fold 3 actually did: l_hat = 0, a zero
        # gradient, and opt.step() called anyway. AdamW applies WEIGHT DECAY on a zero gradient, so
        # 3,914 consecutive degenerate steps decayed the head toward zero while learning nothing
        # (loss 0.0133 vs 0.65-0.90 on the other folds, w=0 frac 1.00).
        return None
    w = w_tilde / den

    l_hat = (w.detach() * base).sum()
    if not torch.isfinite(l_hat):
        raise RuntimeError(f"[pfepi-l2rw] non-finite reweighted loss ({float(l_hat)})")
    opt.zero_grad()
    l_hat.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], clip)
    opt.step()
    return float(l_hat.detach()), float(w.mean()), float((w == 0).float().mean())


def _stratify_by_n(variants, cap, rng):
    """Sample `cap` variants spread as evenly as possible across the distinct n_mut orders present
    (remainder to LOWER orders first), then uniformly within each order. Prevents a complex dominated
    by one order (e.g. adali_landscape ~ all n=5-6) from swamping its own low-order (n=2,3) signal in
    a single step. Returns <= cap variants."""
    by_n = defaultdict(list)
    for v in variants:
        by_n[len(v[0])].append(v)
    ns = sorted(by_n)
    q, r = divmod(cap, len(ns))
    out = []
    for i, n in enumerate(ns):
        quota = q + (1 if i < r else 0)
        grp = by_n[n]
        out += grp if len(grp) <= quota else rng.sample(grp, quota)
    return out


def load_skempi_complex(cid: str, device):
    """SKEMPI graph (skempi_graph_path) + if/mpnn/geom -> (d_cpu, b_dev, cb_dev) or None."""
    p = C.skempi_graph_path(cid)
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=False, required=True)
    attach_if(d, cid, dms=False, required=True, want_unbound=True)
    attach_geom(d)
    b = to_device(collate([d]), device)
    cb = d["cb_pos"].to(device).float()
    return d, b, cb


# RESTORED 2026-09-08. Commit 1258a56 ("dataset.py stands alone") deleted these two with the dead
# `ddgsrc` train_source branches, on the correct observation that the TRAINER no longer reached
# them. It missed that they are also the ddg_sources loaders FIVE external drivers import from this
# module: bench/predict_ours_skempi_full.py and analysis/{skempi_abag_multi_eval,
# skempi_abag_single_eval,augdb_epi_transfer,flu_landscape_diag}.py. Every one of them has been
# dying on ImportError since; it surfaced when the g15 rebuild ran STAGE 2 task 3 (SKEMPI multi,
# our arm) and the job failed at import. Verbatim from 1258a56^ apart from the package move
# jinddg.data_prep.ddg_sources -> jinddg.data.ddg_sources. They are NOT wired back into the
# trainer -- the dead branches stay dead; these are importable helpers only.
def load_ddg_sources_multi(kinds, drop_nonbinders=True, max_load=0, rng=None, include_skempi=False,
                           interactions=("abag", "ppi")):
    """bare cid -> {'kind': label_kind, 'variants': [(nodes, aas, ddg_exp, binding)]} for the
    ddg_sources MULTI subset (n_mut>=2) whose interaction is in `interactions`. By default EXCLUDES
    src=skempi (handled by --use-skempi in the supervised trainer to avoid double-count); pass
    include_skempi=True to KEEP the DB's skempi records (the meta trainer includes ALL DBs and has no
    separate SKEMPI path). Asserts ONE label_kind per cid. For HUBER_KINDS, censored non-binders
    (binding==0, lower-bound ddg) are dropped when drop_nonbinders; for proxy kinds they are kept
    (binder/non-binder order is informative). max_load caps variants/complex (dense apparent_kd/enrichment)."""
    import jinddg.data.ddg_sources as D
    raw = json.loads(D.DDG_LABELS_JSON.read_text())
    recs = raw["records"] if isinstance(raw, dict) and "records" in raw else raw
    out, seen_kind = {}, {}
    for r in recs:
        if r.get("interaction") not in interactions or int(r["n_mut"]) < 2:
            continue
        if r.get("src") == "skempi" and not include_skempi:
            continue
        lk = r.get("label_kind", "ddg")
        if lk not in kinds:
            continue
        b = int(r.get("binding", 1))
        if drop_nonbinders and lk in HUBER_KINDS and b == 0:
            continue
        cid = r["cid"]
        if cid in seen_kind and seen_kind[cid] != lk:
            raise ValueError(f"{cid}: mixed label_kind {seen_kind[cid]} vs {lk}")
        seen_kind[cid] = lk
        nodes = [int(m["node_idx"]) for m in r["muts"]]
        aas = [int(m["aa_idx"]) for m in r["muts"]]
        out.setdefault(cid, {"kind": lk, "variants": []})["variants"].append(
            (nodes, aas, float(r["ddg_exp"]), b))
    if max_load:
        for cid, e in out.items():
            if len(e["variants"]) > max_load:
                e["variants"] = rng.sample(e["variants"], max_load)
    return out


def load_ddg_sources_complex(cid, device):
    """ddg_sources src graph + mpnn/if(bound+unbound)/geom from D.src_* paths -> (d,b,cb) or None.
    Mirrors load_skempi_complex but reads the ddg_sources namespace via attach_*(path=...)."""
    import jinddg.data.ddg_sources as D
    p = D.src_graph_path(cid)
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=False, required=True, path=D.src_mpnn_path(cid))
    attach_if(d, cid, dms=False, required=True, want_unbound=True, path=D.src_if_path(cid))
    attach_geom(d)
    b = to_device(collate([d]), device)
    cb = d["cb_pos"].to(device).float()
    return d, b, cb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="held-out CV fold (0..k-1); ignored if --no-split")
    ap.add_argument("--no-split", type=int, default=0,
                    help="1 = OVERFITTING check: train on ALL DMS multi and eval on the SAME ALL DMS "
                         "(no held-out). Leakage intended -- measures fitting capacity, not generalization.")
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    # ---- FoldX double/triple DISTILLATION pre-training (build_multimut_labels.py) ----
    ap.add_argument("--use-foldx-multi", type=int, default=0,
                    help="1 = add the FoldX multi-mutation PSEUDO-label set as a training source.")
    ap.add_argument("--foldx-multi-only", type=int, default=0,
                    help="1 = train on FoldX multi ONLY (no DMS multi in train) and validate on ALL "
                         "DMS multi. Legitimate without a fold split because no experimental label "
                         "is ever trained on (STANDING: leakage-experimental-only-and-deferred); "
                         "DMS is still the CHECKPOINT-SELECTION probe, so quote the selected epoch "
                         "as tuned-on-DMS, not as untouched held-out.")
    # NOTE: --select-metric all_pooled = POOLED Spearman over the held-out fold's variants (all
    # complexes pooled, doubles+multi together). Use it with --skempi-cv (user 2026-08-26).
    ap.add_argument("--foldx-multi-path", default=str(C.CACHE_DIR / "foldx_multi_labels.jsonl"))
    ap.add_argument("--foldx-max-per-cid", type=int, default=0,
                    help="cap variants kept per complex (0 = all ~1666); --max-var still subsamples "
                         "per step, so this only bounds host RAM.")
    ap.add_argument("--foldx-max-cids", type=int, default=0,
                    help="cap complexes loaded (0 = all 4967). Use for a smoke run.")
    # ---- SKEMPI-only CV: train AND evaluate on SKEMPI, split by SKEMPI complex folds ----
    ap.add_argument("--skempi-cv", default="",
                    help="path to a SKEMPI complex-fold split (e.g. cache/skempi/cv_folds_mmseqs40.json, "
                         "the leak-free mmseqs-40%% 3-fold). When set: train on the SKEMPI multi of the "
                         "OTHER folds and validate on --fold's held-out SKEMPI complexes. NO DMS is "
                         "trained on or evaluated. Complexes missing from the split's fold_of are "
                         "DROPPED from both sides (never silently trained on an unassigned complex).")
    ap.add_argument("--max-nmut", type=int, default=C.MULTI_MAX_NMUT,
                    help="0 = off; else keep only variants with n_mut <= this in BOTH train and eval.")
    ap.add_argument("--select-metric", default="mean_double_multi",
                    choices=["mean_double_multi", "all_avg", "all_pooled"],
                    help="best.pt criterion. mean_double_multi (legacy default) = mean of the "
                         "double-only and multi-only per-antibody averages, which weights n=2 and "
                         "n>=3 equally regardless of how many variants each holds. all_avg = "
                         "per-antibody Spearman over that antibody's double+multi COMBINED, then "
                         "averaged over antibodies -- the metric -m jinddg.evaluation.eval_pairformer_epi documents "
                         "as standing (user 2026-07-16) and the one to use when validating on ALL "
                         "DMS multiple mutations.")
    ap.add_argument("--init-ckpt", required=True,
                    help="FOLD-MATCHED l2rwsr_l3 ckpt (glob ok); frozen EGNN backbone + single head")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-accum", type=int, default=1, help="complexes per optimizer step")
    ap.add_argument("--max-var", type=int, default=2048, help="variants sampled per complex per step")
    ap.add_argument("--stratify-nmut", type=int, default=1,
                    help="1 = sample a complex's max_var variants EVENLY across its n_mut orders "
                         "(handles the adali_landscape n=5-6 skew); 0 = uniform sampling")
    ap.add_argument("--dms-repeat", type=int, default=1,
                    help="repeat each DMS complex this many times per epoch (oversample) so DMS is not "
                         "diluted by the ~116 SKEMPI complexes; ~16 balances DMS vs SKEMPI update counts.")
    ap.add_argument("--use-skempi", type=int, default=0,
                    help="1 = add SKEMPI multi (general PPI + ab-ag) to training, excluding SKEMPI "
                         "complexes whose antigen overlaps this fold's held-out DMS antigens (leak-safe).")
    # ---- Prompt-DDG SKEMPI_v2_aug distillation ----
    ap.add_argument("--use-skempi-aug", type=int, default=0,
                    help="1 = train on the Prompt-DDG SKEMPI_v2_aug MULTI labels (skempi_aug_path). "
                         "Reuses the SKEMPI graph/if/mpnn caches; DMS-homologous PDBs already excluded "
                         "at build time.")
    ap.add_argument("--skempi-aug-path", default=str(C.CACHE_DIR / "skempi_aug_labels.json"),
                    help="path to the aug MULTI label cache (prebuilt; no builder ships with this).")
    ap.add_argument("--skempi-aug-only", type=int, default=0,
                    help="1 = train ONLY on SKEMPI-aug (skip DMS train complexes) and eval on ALL 9 DMS "
                         "(validation==eval, no CV). The SKEMPI-aug distillation experiment.")
    ap.add_argument("--rank-gap", type=float, default=0.25,
                    help="default target-gap δ for the within-complex rank loss (per-kind override via GAP_BY_KIND).")
    ap.add_argument("--rank-tau", type=float, default=1.0, help="logistic temperature on Δpred in the rank loss.")
    ap.add_argument("--rank-gap-cap", type=float, default=2.0, help="cap on the |Δy| pair weight in the rank loss.")
    ap.add_argument("--nonbinder-cap", type=int, default=128,
                    help="max non-binders kept per complex before pairing (avoid binder/non-binder swamp).")
    ap.add_argument("--rank-max-var", type=int, default=512,
                    help="variants subsampled per RANK_KINDS complex per step (separate from --max-var).")
    ap.add_argument("--max-l", type=int, default=400,
                    help="skip complexes with > max_l nodes (Pairformer triangle-attn is O(L^3); a few "
                         "SKEMPI complexes are huge, e.g. 1KBH L=2012, and would OOM).")
    ap.add_argument("--unfreeze-egnn", type=int, default=0,
                    help="1 = train the EGNN single track jointly: the double-track (pairwise/composed) "
                         "gradient flows into the EGNN via h and s, instead of a frozen backbone. Add "
                         "--single-loss-weight so the single track keeps learning single mutations.")
    ap.add_argument("--egnn-lr", type=float, default=1e-4,
                    help="lr for the (pretrained) EGNN backbone when --unfreeze-egnn (smaller than "
                         "--lr so the SOTA single model is fine-tuned, not overwritten).")
    ap.add_argument("--single-loss-weight", type=float, default=0.0,
                    help=">0 = add a nu15 distribution-CE single-mutation loss on the single head logits "
                         "(target = experimental DMS single ΔΔG, dms_labels_reg.json, hard-binned on the "
                         "nu15 edges), so the unfrozen single track keeps predicting the single ΔΔG "
                         "distribution while the pairwise head learns epistasis. Needs --unfreeze-egnn.")
    ap.add_argument("--ens-singles", default="",
                    help="path to a torch-saved {cid: ndarray[N,20]} of OOF ENSEMBLE single expected-ΔΔG "
                         "(analysis/dump_ensemble_singles.py). If set, it REPLACES the frozen backbone's "
                         "single conditional-mean s as the ADDITIVE BASE in composed_ddg AND in the "
                         "epi-reweight residual -> ε learns r=ΔΔG-Σŝ_ensemble (aligned with the ensemble "
                         "stack deployment). ε path (via h/z) is unchanged.")
    ap.add_argument("--epi-reweight", type=float, default=1.0,
                    help="Huber weight = 1 + w·|ddg - Σs| (mean-normalised); upweights epistatic "
                         "variants to fight the ε≈0 collapse. 0 = plain Huber.")
    ap.add_argument("--huber-beta", type=float, default=1.0)
    ap.add_argument("--epi-output", default="scalar", choices=["scalar", "distogram"],
                    help="ε head: 'scalar' Huber (default) or 'distogram' = residual DISTRIBUTION over "
                         "n_bins residual bins, CE-trained (target = exp − Σŝ, magnitude-reweighted). "
                         "Enables a COMPOSED distribution -> stabilizer tail-mass EF (user 2026-07-21).")
    ap.add_argument("--res-lo", type=float, default=-6.0, help="residual-distogram lower edge (distogram mode)")
    ap.add_argument("--res-hi", type=float, default=6.0, help="residual-distogram upper edge (distogram mode)")
    # composed tail-mass rank aux (distogram mode): directly optimize the eval statistic P[ΔΔG(M)<T]
    ap.add_argument("--ctail-rank-weight", type=float, default=0.0,
                    help="weight of the composed-tail-mass pairwise-margin aux (distogram mode). Pushes the "
                         "COMPOSED stab tail-mass of true stabilizers above non-stab; closes the "
                         "train(res-CE)/eval(tail-mass-rank) mismatch. 0 = off (pure res-CE baseline).")
    ap.add_argument("--ctail-thresh", default="-0.5,-1.0,-2.0", help="stab thresholds T for the tail-mass aux")
    ap.add_argument("--ctail-margin", type=float, default=0.1)
    ap.add_argument("--ctail-neg-cap", type=int, default=20)
    ap.add_argument("--ctail-min-n", type=int, default=3, help="apply the aux only to n_mut>=this (doubles hurt)")
    # model hyperparams
    ap.add_argument("--d-single", type=int, default=384)
    ap.add_argument("--d-pair", type=int, default=128)
    ap.add_argument("--n-block", type=int, default=4)
    ap.add_argument("--relpos-k", type=int, default=32)
    ap.add_argument("--rbf-k", type=int, default=16)
    ap.add_argument("--rbf-max", type=float, default=22.0)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--single-to-pair", type=int, default=1)
    ap.add_argument("--use-gate", type=int, default=1)
    ap.add_argument("--gate-thresh", type=float, default=10.0)
    ap.add_argument("--eps-init-scale", type=float, default=0.1,
                    help="scale of the ε-head last layer init. <1 => ε starts near-additive (a "
                         "strong stable init since additive is a good baseline, esp. for n>=3 where "
                         "Σ over C(k,2) pairs amplifies per-pair noise). NEVER 0 (blocks gradient).")
    ap.add_argument("--use-pair-rep", type=int, default=1,
                    help="0 = ε from AA+distance only (no Pairformer z_ij) -- a maximally-transferable "
                         "ε=g(d)·MLP(aa embeds); tests whether the high-capacity z_ij is the overfit source.")
    ap.add_argument("--rank-weight", type=float, default=0.0,
                    help=">0 = add a WITHIN-antibody pairwise-ranking aux loss on the composed ΔΔG "
                         "(softplus(-sign(Δtgt)·Δpred)). Since Σs is frozen this optimizes ε to reorder "
                         "a complex's variants = the eval metric, ignoring the monotone global component.")
    ap.add_argument("--rank-min-n", type=int, default=2,
                    help="only include variants with n_mut>=this in the ranking aux loss.")
    ap.add_argument("--eps-l2", type=float, default=0.0,
                    help=">0 = L2 shrinkage penalty on the per-pair gated ε magnitude, so ε stays additive "
                         "except where strongly supported (transferable pair corrections survive).")
    ap.add_argument("--moment-head", type=int, default=0,
                    help="1 = add a per-variant correction MLP on the single-effect MULTISET moments "
                         "[Σs,mean,std,max,min,n] -- a structure-free UNIVERSAL non-monotone reorder term. "
                         "Test with --use-pair-rep 0 to isolate it from the pairwise ε.")
    ap.add_argument("--bin-scheme", default="auto",
                    help="bin layout used to DECODE the frozen backbone's single distogram into the "
                         "scalar Σs the residual is defined against. 'auto' (default) INHERITS it from "
                         "--init-ckpt's own config, which is the only value that can be right: the "
                         "centers are the backbone's, not this head's. An explicit scheme is checked "
                         "against the checkpoint and raises on disagreement. WHY: this used to default "
                         "to a literal 'nu15' and the ctx6_nogipr_leakfree heads were trained decoding "
                         "g15 backbones with nu15 centers -- a silent +0.32 kcal/mol per-mutation "
                         "offset in the residual target, which the deployed read-out (g15 singles) "
                         "then carried as a +0.32*n_mut bias. Never reintroduce a literal default.")
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--dist-lo", type=float, default=-4.0)
    ap.add_argument("--dist-hi", type=float, default=8.0)
    ap.add_argument("--val-every", type=int, default=1)
    # --- L2RW metalearning on pseudo-labels, DMS multi as the probe (user 2026-09-08) ---
    ap.add_argument("--metalearn", type=int, default=0,
                    help="1 = reweight each pseudo-labelled variant by its meta-gradient on a REAL-DMS "
                         "probe complex (Ren 2018). Requires --epi-output distogram. Does its own "
                         "zero_grad/step, so --grad-accum is ignored while it is on.")
    ap.add_argument("--meta-lr", type=float, default=0.001, help="virtual SGD step size for L2RW")
    ap.add_argument("--meta-probe-cap", type=int, default=256,
                    help="max DMS variants per probe complex (the meta-val batch)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early-stop after this many consecutive EVALS with no improvement in the best "
                         "score (0 = off, run all epochs). Best ckpt is still the best-scoring epoch.")
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    run_name = a.run_name or f"pfepi_f{a.fold}"

    # optional: OOF ENSEMBLE singles as the additive base (ε learns the ensemble residual)
    ens_s_map = None
    if a.ens_singles:
        raw = torch.load(a.ens_singles, weights_only=False)
        ens_s_map = {c: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev) for c, v in raw.items()}
        print(f"[pfepi] ens-singles additive base ON: {len(ens_s_map)} antibodies from {a.ens_singles}", flush=True)

    # ---- fold / leak-free cid partition ----
    folds = json.loads(Path(a.folds).read_text())
    fold = folds["folds"][a.fold % folds["k"]]
    dms_cids = sorted(set(load_dms_double()) | set(load_dms_multi()))
    if a.skempi_cv:
        test_cids = set()                                    # no DMS on either side
        train_cids = []
        _spl = json.loads(Path(a.skempi_cv).read_text())
        sk_fold_of = _spl["fold_of"]; sk_k = int(_spl["k"])
        if not (0 <= a.fold < sk_k):
            raise ValueError(f"--fold {a.fold} out of range 0..{sk_k-1} for {a.skempi_cv}")
        print(f"[pfepi] SKEMPI-CV: split={a.skempi_cv} k={sk_k} held-out fold={a.fold}; "
              f"DMS is used for NOTHING (no train, no val). max_nmut={a.max_nmut or 'off'}", flush=True)
    elif a.foldx_multi_only:
        test_cids = set()                                    # eval on ALL DMS (only_cids=None below)
        train_cids = []                                      # no DMS train complexes
        print(f"[pfepi] FOLDX-MULTI-ONLY: train on FoldX multi PSEUDO-labels only; validate on ALL "
              f"{len(dms_cids)} DMS complexes. No fold split: nothing experimental is trained on. "
              f"(--fold {a.fold} is ignored except for the run tag.)", flush=True)
    elif a.skempi_aug_only:
        test_cids = set()                                    # eval on ALL DMS (only_cids=None below)
        train_cids = []                                      # no DMS train complexes
        print(f"[pfepi] SKEMPI-AUG-ONLY: train on SKEMPI-aug labels only; eval on ALL {len(dms_cids)} "
              f"DMS complexes (validation==eval, no CV)", flush=True)
    elif a.no_split:
        test_cids = set()                                    # nothing held out (overfitting check)
        train_cids = dms_cids
        print(f"[pfepi] NO-SPLIT overfitting check: train==eval on ALL {len(dms_cids)} DMS complexes "
              f"(no held-out)", flush=True)
    else:
        if not (0 <= a.fold < folds["k"]):
            raise ValueError(f"--fold {a.fold} out of range 0..{folds['k']-1}")
        test_cids = set(fold["test_cids"])
        train_cids = [c for c in dms_cids if c not in test_cids]
        print(f"[pfepi] fold {a.fold}/{folds['k']}  held-out antigens={fold.get('test_antigens')}  "
              f"test_cids={sorted(test_cids)}  train complexes={len(train_cids)}", flush=True)

    # ---- warm-start ckpt FIRST, because the single bin scheme belongs to IT, not to this head ----
    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    _bb = (ck.get("config") or {}).get("data", {})
    _bb_scheme = _bb.get("bin_scheme")
    _bb_ncls = int(ck["model_kwargs"].get("n_classes", a.n_bins))
    if a.bin_scheme == "auto":
        if not _bb_scheme:
            raise SystemExit(
                f"[pfepi] --bin-scheme auto but {ck_path} carries no config.data.bin_scheme. "
                f"Pass the backbone's scheme explicitly instead of letting a default decide it.")
        a.bin_scheme = _bb_scheme
        print(f"[pfepi] bin_scheme INHERITED from backbone: {a.bin_scheme}", flush=True)
    elif _bb_scheme and a.bin_scheme != _bb_scheme:
        raise SystemExit(
            f"[pfepi] bin_scheme MISMATCH: --bin-scheme {a.bin_scheme} but the backbone "
            f"{ck_path} was trained with {_bb_scheme}. Decoding its distogram with the other "
            f"scheme's centers silently biases the residual target (nu15 vs g15 differ by "
            f"~0.32 kcal/mol per mutation). Drop the flag to inherit, or fix the value.")
    if _bb_ncls != a.n_bins:
        raise SystemExit(f"[pfepi] --n-bins {a.n_bins} != backbone n_classes {_bb_ncls} ({ck_path})")
    # ---- bins (backbone single centers + edges for the single distribution-CE loss) ----
    edges, centers = C.dist_bins(a.bin_scheme, a.dist_lo, a.dist_hi, a.n_bins)
    # residual-distogram bins (distogram mode): UNIFORM over [res_lo, res_hi], n_bins bins
    res_edges = res_centers = res_edges_t = None
    if a.epi_output == "distogram":
        _re = np.linspace(a.res_lo, a.res_hi, a.n_bins + 1)
        res_edges = _re.tolist(); res_centers = (0.5 * (_re[:-1] + _re[1:])).tolist()
        res_edges_t = torch.tensor(res_edges, dtype=torch.float32, device=dev)
        print(f"[pfepi] epi_output=DISTOGRAM: residual n_bins={a.n_bins} over [{a.res_lo},{a.res_hi}] "
              f"(CE-trained, magnitude-reweighted)", flush=True)
    ctail_thresh = [float(x) for x in a.ctail_thresh.split(",") if x.strip()]
    model = PairformerEpi(
        egnn_kwargs=ck["model_kwargs"], centers=centers, n_bins=a.n_bins,
        d_single=a.d_single, d_pair=a.d_pair, n_block=a.n_block, p_drop=a.p_drop,
        relpos_k=a.relpos_k, rbf_k=a.rbf_k, rbf_max=a.rbf_max,
        single_to_pair=bool(a.single_to_pair), use_gate=bool(a.use_gate),
        gate_thresh=a.gate_thresh, eps_init_scale=a.eps_init_scale,
        use_pair_rep=bool(a.use_pair_rep), moment_head=bool(a.moment_head),
        epi_output=a.epi_output, res_centers=res_centers, res_edges=res_edges).to(dev)
    missing, unexpected = model.egnn.load_state_dict(ck["model_state"], strict=False)
    if a.unfreeze_egnn:                      # joint training: double-track grad flows into single track
        for p in model.egnn.parameters():
            p.requires_grad_(True)
        egnn_params = [p for p in model.egnn.parameters()]
        other = [p for n, p in model.named_parameters() if not n.startswith("egnn.")]
        opt = torch.optim.AdamW([{"params": other, "lr": a.lr},
                                 {"params": egnn_params, "lr": a.egnn_lr}],
                                weight_decay=a.weight_decay)
        print(f"[pfepi] UNFREEZE EGNN: single track trainable (egnn_lr={a.egnn_lr}); pairwise/composed "
              f"gradient flows into the EGNN via h & s. single_loss_weight={a.single_loss_weight}", flush=True)
    else:
        for p in model.egnn.parameters():    # freeze the additive backbone (EGNN + single head)
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=a.lr, weight_decay=a.weight_decay)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[pfepi] warm-start egnn from {ck_path} (missing={len(missing)} unexpected={len(unexpected)}); "
          f"params={n_par/1e6:.2f}M trainable={n_tr/1e6:.2f}M", flush=True)

    # ---- preload multi (double + n>=3) training complexes + their variants once ----
    cache = {}
    kind_of = {}                              # cache-key -> label_kind (default "ddg"); routes step_loss
    for cid in train_cids:
        try:
            got = load_complex(cid, dev)
        except Exception as e:  # noqa: BLE001
            print(f"[skip-load] {cid}: {e}", flush=True); got = None
        if got is None:
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        if L > a.max_l:
            print(f"[skip-large] {cid}: L={L} > max_l={a.max_l}", flush=True); continue
        variants = gather_variants(cid, L, a.max_nmut)
        if variants:
            cache[cid] = (d, b, cb, variants)

    # ---- single-mutation set: ALL DMS complexes whose antigen CLUSTER is leak-free vs the held-out
    #      fold (cluster granularity). Needs an UNFROZEN single track (s is detached otherwise, so the
    #      single loss could not train it). single-only complexes (no n>=2 variants) are loaded too and
    #      trained by the single loss alone. ----
    single_cache = {}                         # cid -> (nodes[T], aas[T], ddg[T]) DMS single labels
    do_single = a.single_loss_weight > 0 and a.unfreeze_egnn
    if a.single_loss_weight > 0 and not a.unfreeze_egnn:
        print("[pfepi] WARN: --single-loss-weight>0 ignored without --unfreeze-egnn (s is detached)", flush=True)
    if do_single:
        singles_by_cid = dms_single_by_cid()
        lf = leakfree_single_cids(test_cids)
        n_single_lab = n_so = 0
        for cid in lf:
            if cid not in cache:              # single-only complex: load graph, no multi variants
                try:
                    got = load_complex(cid, dev)
                except Exception as e:  # noqa: BLE001
                    print(f"[skip-load-single] {cid}: {e}", flush=True); got = None
                if got is None:
                    continue
                d, b, cb = got
                if int(b["num_nodes"]) > a.max_l:
                    print(f"[skip-large-single] {cid}: L>{a.max_l}", flush=True); continue
                cache[cid] = (d, b, cb, [])   # empty variants -> single loss only
                n_so += 1
            L = int(cache[cid][1]["num_nodes"])
            sg = [(n, aa, g) for (n, aa, g) in singles_by_cid.get(cid, [])
                  if 0 <= n < L and 0 <= aa < N_AA]
            if sg:
                single_cache[cid] = (
                    torch.tensor([x[0] for x in sg], device=dev, dtype=torch.long),
                    torch.tensor([x[1] for x in sg], device=dev, dtype=torch.long),
                    torch.tensor([x[2] for x in sg], device=dev, dtype=torch.float32))
                n_single_lab += len(sg)
        print(f"[pfepi] single loss ON (w={a.single_loss_weight}): {len(single_cache)} leak-free "
              f"complexes ({n_so} single-only) with {n_single_lab} DMS single labels "
              f"(held-out clusters excluded)", flush=True)
    # ---- SKEMPI-CV: SKEMPI on BOTH sides, partitioned by the SKEMPI complex folds ----
    sk_test_cache: dict = {}                  # cid -> (d, b, cb) for the held-out fold (preloaded once)
    sk_test_labels: dict = {}                 # cid -> [(nodes, aas, ddg)] held-out variants
    if a.skempi_cv:
        sk = load_skempi_multi(a.max_nmut)
        n_c = n_v = n_nofold = n_v_nofold = 0
        for cid in sorted(sk):
            f = sk_fold_of.get(cid)
            if f is None:                     # not in the split's 343 complexes -> drop, loudly
                n_nofold += 1; n_v_nofold += len(sk[cid]); continue
            try:
                got = load_skempi_complex(cid, dev)
            except Exception as e:  # noqa: BLE001
                print(f"[skip-load] SKEMPI {cid}: {e}", flush=True); got = None
            if got is None:
                print(f"[skip-load] SKEMPI {cid}: no graph", flush=True); continue
            d, b, cb = got
            L = int(b["num_nodes"])
            if L > a.max_l:
                print(f"[skip-large] SKEMPI {cid}: L={L} > max_l={a.max_l} (fold {f})", flush=True)
                continue
            variants = [(ns, ax, g) for (ns, ax, g) in sk[cid]
                        if all(0 <= n < L for n in ns) and all(0 <= x < N_AA for x in ax)]
            if not variants:
                continue
            if int(f) == a.fold:
                sk_test_cache[cid] = (d, b, cb); sk_test_labels[cid] = variants
            else:
                cache[f"SK:{cid}"] = (d, b, cb, variants); n_c += 1; n_v += len(variants)
        print(f"[pfepi] SKEMPI-CV train: {n_c} complexes / {n_v} variants (folds != {a.fold}) | "
              f"held-out fold {a.fold}: {len(sk_test_labels)} complexes / "
              f"{sum(len(v) for v in sk_test_labels.values())} variants | "
              f"dropped {n_nofold} complexes ({n_v_nofold} variants) absent from fold_of", flush=True)
        if not sk_test_labels:
            raise SystemExit(f"[pfepi] SKEMPI-CV: held-out fold {a.fold} is empty")
    if a.use_skempi:
        sk = load_skempi_multi(a.max_nmut)
        excl = {x.upper() for x in fold.get("skempi_train_exclude_pdbs", [])}
        n_sk_c = n_sk_v = 0
        for cid in sorted(sk):
            if cid.split("_")[0].upper() in excl:
                continue
            try:
                got = load_skempi_complex(cid, dev)
            except Exception:  # noqa: BLE001
                got = None
            if got is None:
                continue
            d, b, cb = got
            L = int(b["num_nodes"])
            if L > a.max_l:
                print(f"[skip-large] SKEMPI {cid}: L={L} > max_l={a.max_l}", flush=True); continue
            variants = [(ns, ax, g) for (ns, ax, g) in sk[cid]
                        if all(0 <= n < L for n in ns) and all(0 <= x < N_AA for x in ax)]
            if variants:
                cache[f"SK:{cid}"] = (d, b, cb, variants); n_sk_c += 1; n_sk_v += len(variants)
        print(f"[pfepi] + SKEMPI: {n_sk_c} complexes, {n_sk_v} variants "
              f"(excluded {len(excl)} leaky PDB(s) for this fold)", flush=True)
    if a.use_foldx_multi or a.foldx_multi_only:
        fx = load_foldx_multi_labels(a.foldx_multi_path, a.foldx_max_per_cid)
        fx_cids = sorted(fx)
        if a.foldx_max_cids:
            fx_cids = fx_cids[:a.foldx_max_cids]
        n_fx_c = n_fx_v = n_fx_skip = 0
        for i, cid in enumerate(fx_cids):
            try:
                # HOST-resident on purpose -- see the note in step_loss. Keeping these on the GPU
                # allocates ~45 GB across 4967 complexes and OOMs before the first optimizer step.
                got = load_foldx_complex(cid, "cpu")
            except Exception as e:  # noqa: BLE001
                print(f"[skip-load-foldx] {cid}: {e}", flush=True); got = None
            if got is None:
                n_fx_skip += 1; continue
            d, b, cb = got
            L = int(b["num_nodes"])
            if L > a.max_l:
                n_fx_skip += 1; continue
            variants = [(ns, ax, g) for (ns, ax, g) in fx[cid]
                        if all(0 <= n < L for n in ns) and all(0 <= x < N_AA for x in ax)]
            if variants:
                cache[f"FX:{cid}"] = (d, b, cb, variants); n_fx_c += 1; n_fx_v += len(variants)
            if (i + 1) % 500 == 0:
                print(f"[pfepi]   ...foldx {i+1}/{len(fx_cids)} loaded "
                      f"({n_fx_c} kept, {n_fx_v:,} variants)", flush=True)
        print(f"[pfepi] + FoldX-multi: {n_fx_c} complexes, {n_fx_v:,} variants "
              f"({n_fx_skip} skipped: missing graph / L>{a.max_l})", flush=True)
        if not n_fx_c:
            raise SystemExit("[pfepi] --use-foldx-multi requested but no FoldX complex loaded")
    if a.use_skempi_aug:
        sa = load_skempi_aug_multi(a.skempi_aug_path)
        n_sa_c = n_sa_v = 0
        for cid in sorted(sa):
            try:
                got = load_skempi_complex(cid, dev)
            except Exception:  # noqa: BLE001
                got = None
            if got is None:
                continue
            d, b, cb = got
            L = int(b["num_nodes"])
            if L > a.max_l:
                print(f"[skip-large] SKEMPI-AUG {cid}: L={L} > max_l={a.max_l}", flush=True); continue
            variants = [(ns, ax, g) for (ns, ax, g) in sa[cid]
                        if all(0 <= n < L for n in ns) and all(0 <= x < N_AA for x in ax)]
            if variants:
                cache[f"SA:{cid}"] = (d, b, cb, variants); n_sa_c += 1; n_sa_v += len(variants)
        print(f"[pfepi] + SKEMPI-AUG: {n_sa_c} complexes, {n_sa_v} variants "
              f"(from {a.skempi_aug_path})", flush=True)

    sa_keys = [k for k in cache if str(k).startswith("SA:")]
    sk_keys = [k for k in cache if str(k).startswith("SK:")]
    multi_keys = [k for k in cache if not str(k).startswith(("SK:", "SA:")) and cache[k][3]]
    so_keys = [k for k in cache if not str(k).startswith(("SK:", "SA:")) and not cache[k][3]]  # single-only
    use_cids = (multi_keys * max(1, a.dms_repeat) + so_keys + sk_keys + sa_keys)
    n_var = sum(len(cache[k][3]) for k in cache)
    print(f"[pfepi] complexes: {len(multi_keys)} DMS-multi (x{max(1,a.dms_repeat)}) + {len(so_keys)} "
          f"single-only + {len(sk_keys)} SKEMPI + {len(sa_keys)} SKEMPI-AUG "
          f"=> {len(use_cids)} update-steps/epoch | "
          f"total variants(n>=2)={n_var}", flush=True)
    if not use_cids:
        raise RuntimeError("no usable training complexes for this fold")

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # record the GRAPH GENERATION (env MLGRAPH_NS): a checkpoint is only meaningful on the
    # generation it saw, and without this the run cannot be audited after the fact.
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(a), "init_ckpt_resolved": ck_path, "graph_ns": C.GRAPH_NS}, indent=1))
    history = []; best = -1e9; best_ep = -1; bad = 0

    @torch.no_grad()
    def eval_singles():
        """avg (per-complex) & pooled Spearman of s[node,aa] vs DMS single ΔΔG over single_cache cids.
        NOTE: single_cache = the leak-free TRAINING complexes, so this is a TRAIN-set single ρ (a
        fitting monitor), NOT held-out generalization. Held-out single ρ is measured separately in
        analysis/oof_pairformer_epi.py --with-single (on the fold's test_cids). NaN if single loss off."""
        if not single_cache:
            return float("nan"), float("nan")
        model.eval(); per, pp, pe = [], [], []
        for cid in single_cache:
            d, b, cb, _ = cache[cid]
            _, s = model.encode_single(b, grad=False)
            sn, sa, sgt = single_cache[cid]
            pr = s[sn, sa].cpu().numpy(); ex = sgt.cpu().numpy()
            pp += pr.tolist(); pe += ex.tolist()
            if len(pr) > 2:
                r = spearmanr(pr, ex).correlation
                if r == r:
                    per.append(r)
        avg = float(np.mean(per)) if per else float("nan")
        pooled = float(spearmanr(pp, pe).correlation) if len(pp) > 2 else float("nan")
        return avg, pooled

    # step_loss returns a SCALAR, but L2RW has to weight the variants individually, so the
    # pre-reduction [Q] vector is handed back through this box. Cleared by the caller each step;
    # left empty for every loss family except the distogram ddg one, which is the only path
    # metalearning supports.
    _hold: dict = {}

    # --- L2RW probe pool: REAL DMS multi-mutation complexes -----------------------------------
    # The probe is the experimental set the supervised ε head was trained on. It is used here as the
    # meta-val signal ONLY -- no DMS gradient enters the model directly -- so a run whose training
    # source is pseudo-labels stays pseudo-label-trained; DMS just decides which pseudo-labels count.
    # HONEST CAVEAT to carry into any write-up: DMS is therefore no longer an untouched held-out set
    # for this arm, exactly as scripts/sbatch_pfepi_foldx_pretrain.sh already warns about its own
    # DMS-selected epoch.
    probe_pool = []
    if a.metalearn:
        if a.epi_output != "distogram":
            raise SystemExit("[pfepi-l2rw] --metalearn requires --epi-output distogram")
        # L2RW differentiates the virtual step, so every op on the path needs a DOUBLE backward.
        # The Pairformer attention goes through F.scaled_dot_product_attention, whose flash and
        # mem-efficient kernels have no double-backward: the meta step dies with
        #   "derivative for aten::_scaled_dot_product_efficient_attention_backward is not implemented".
        # The MATH backend does support it. It materialises the [L,L] attention matrix, which is why
        # it is not the default -- but L is capped at --max-l 400 here, so that is 160k entries per
        # head and the extra memory is negligible next to the Pairformer's pair track.
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            print("[pfepi] SDPA forced to the MATH backend (flash/mem-efficient have no "
                  "double-backward, which L2RW requires)", flush=True)
        # min_nmut=2 so the probe spans DOUBLES as well as n>=3: the ε head's own selection metric
        # (`all_avg`) is per-antibody Spearman over double+multi COMBINED, so a probe that saw only
        # n>=3 would steer the weights by a different objective than the one the checkpoint is chosen
        # on. load_dms_multi yields (ab, nodes, aas, ddg) -- index 0 is the ANTIBODY NAME, not nodes.
        # LEAK-FREE, FOLD-MATCHED (user 2026-09-08). Fold f is EVALUATED on the epistasis antibodies
        # cache/epistasis_cv_bb_folds.json assigns to fold f, so those must not enter fold f's probe
        # -- a meta-gradient taken on them would tune the weights on the eval set. The file is
        # `backbone_aligned` with cid_fold == cid_backbone_fold for all 8 cids (verified), which is
        # what makes "fold f's holdout" the same set for the backbone, the supervised ε head and this
        # probe. Fold f keeps the other 6-7 complexes.
        _bbf = json.loads(Path(a.folds).read_text())
        _ho = {c for c, ff in _bbf["cid_fold"].items() if int(ff) == int(a.fold)}
        dmulti = load_dms_multi(min_nmut=2)
        skipped_ho = sorted(set(dmulti) & _ho)
        for pc in sorted(dmulti):
            if pc in _ho:
                continue
            got = load_complex(pc, dev)
            if got is None:
                continue
            pd_, pb, pcb = got
            # Filter FIRST, then STRATIFY BY n_mut -- never a head slice. The probe source spans
            # n_mut 2..9 (C.MULTI_MAX_NMUT bounds it), but a plain `[:cap]` takes whatever order the
            # label file happens to list first: measured, 3wd5_HL_A's 8,489 variants gave a probe of
            # only n=2 and n=3, and 6oge_BC_A's gave n=2 alone. The meta-gradient would then reward
            # pseudo-labels that help LOW-order variants and say nothing about high-order ones --
            # the exact failure _stratify_by_n exists to prevent on the training side.
            L_p = int(pd_["num_nodes"])
            cand = [(list(v[1]), list(v[2]), float(v[3])) for v in dmulti[pc]
                    if v[1] and max(v[1]) < L_p and min(v[1]) >= 0
                    and all(0 <= x < C.N_AA for x in v[2])]
            if len(cand) < 2:
                continue
            pv = (_stratify_by_n(cand, a.meta_probe_cap, rng)
                  if len(cand) > a.meta_probe_cap else cand)
            pn = [v[0] for v in pv]; pa = [v[1] for v in pv]
            ptgt = torch.tensor([v[2] for v in pv], device=dev, dtype=torch.float32)
            pcombo, _ = build_combo_arrays(list(zip(pn, pa)), 0, dev)
            probe_pool.append(((pb, pd_, pcb, pcombo, dev), ptgt))
        if not probe_pool:
            raise SystemExit("[pfepi-l2rw] --metalearn but the DMS multi probe pool is empty")
        print(f"[pfepi] L2RW ON: {len(probe_pool)} DMS probe complexes (fold {a.fold} holdout "
              f"EXCLUDED: {skipped_ho}), meta_lr={a.meta_lr}, cap={a.meta_probe_cap}/complex "
              f"stratified by n_mut", flush=True)

    def step_loss(cid):
        d, b, cb, variants = cache[cid]
        # FoldX-multi entries are held on the HOST (see the merge block): 4967 complexes x ~9 MB of
        # graph + mpnn + IF tensors is 45 GB and OOMs a 48 GB A6000 before the first backward. They
        # are staged to the GPU one step at a time; ~9 MB over PCIe is noise next to the forward.
        # DMS/SKEMPI entries are already resident, so this is a no-op for them.
        if cb.device.type != torch.device(dev).type:        # `dev` may be a str
            b, cb = to_device(b, dev), cb.to(dev)
        model.egnn.eval()                                   # deterministic backbone (no dropout/BN drift)
        h, s, lg = model.encode_single(b, grad=bool(a.unfreeze_egnn), return_logits=True)
        if ens_s_map is not None and cid in ens_s_map and ens_s_map[cid].shape == s.shape:
            s = ens_s_map[cid]                              # additive base = OOF ensemble singles (ε learns r_ens)
        loss = s.sum() * 0.0                                # grad-carrying zero base (variants may be empty)
        if variants:                                        # multi/double composed loss (skip single-only)
            lk = kind_of.get(cid, "ddg")                    # label_kind routes the loss family
            cap = a.rank_max_var if lk in RANK_KINDS else a.max_var
            z = model.pair_reps(h, d, b["aa_idx"], b["side"], dev)
            if a.stratify_nmut and len(variants) > cap:
                vs = _stratify_by_n(variants, cap, rng)
            else:
                vs = variants if len(variants) <= cap else rng.sample(variants, cap)
            combos = [(v[0], v[1]) for v in vs]             # (nodes, aas); v may be 3- or 4-tuple
            tgt = torch.tensor([v[2] for v in vs], device=dev, dtype=torch.float32)
            nmut = torch.tensor([len(v[0]) for v in vs], device=dev)
            bind = torch.tensor([int(v[3]) if len(v) > 3 else 1 for v in vs], device=dev)
            arr, _ = build_combo_arrays(combos, 0, dev)
            pred, eps_raw = model.composed_ddg(s, z, b["aa_idx"], cb, arr, return_eps=True)   # [Q],[P]
            if lk in RANK_KINDS:
                # PROXY (apparent_kd/enrichment/proxy_ratio): absolute scale untrustworthy -> the PRIMARY
                # loss is within-complex ranking on the composed ΔΔG (Σs frozen -> grad flows only to ε).
                keep = nmut >= a.rank_min_n
                if int(keep.sum()) >= 3:
                    loss = loss + a.rank_weight_proxy * within_complex_rank_loss(
                        pred[keep], tgt[keep], bind[keep], tau=a.rank_tau,
                        gap=GAP_BY_KIND.get(lk, a.rank_gap), gap_cap=a.rank_gap_cap,
                        nonbinder_cap=a.nonbinder_cap)
            else:
                # ddg (real ΔΔG): magnitude-reweighted Huber, upweight by epistasis size |ddg - Σs|
                sv = s[arr["combo_single_node"], arr["combo_single_aa"]]
                add = s.new_zeros(int(arr["n_combo"])).index_add(0, arr["combo_single_gid"], sv).detach()
                w = 1.0 + a.epi_reweight * (tgt - add).abs()
                w = w / w.mean().clamp_min(1e-6)
                if a.epi_output == "distogram":
                    # ε = residual DISTRIBUTION: CE on res_logits (=eps_raw [Q,n_bins]) vs binned residual
                    # (exp − Σŝ), magnitude-reweighted. Enables a composed distribution for tail-mass EF.
                    res_t = (tgt - add)
                    ce = masked_distribution_ce_loss(
                        eps_raw.unsqueeze(1), res_t.unsqueeze(1),
                        torch.ones_like(res_t).unsqueeze(1), edges=res_edges_t,
                        reduction="none").reshape(-1)
                    _base_vec = w * ce                      # [Q] per-variant, PRE-reduction
                    _hold["base"] = _base_vec               # L2RW weights these; None when off
                    loss = loss + _base_vec.mean()
                    # composed tail-mass rank AUX: directly optimize P[ΔΔG(M)<T] ordering (n>=ctail_min_n)
                    if a.ctail_rank_weight > 0:
                        n3 = (nmut >= a.ctail_min_n)
                        if int(n3.sum()) >= 2:
                            lg_soft = F.softmax(lg, dim=-1).detach().cpu().numpy()   # [L,20,n_bins] frozen
                            keep = [qi for qi in range(len(vs)) if int(nmut[qi]) >= a.ctail_min_n]
                            A_np = np.stack([_ctail_A(cid, lg_soft, combos[qi][0], combos[qi][1],
                                                      model.centers, model.res_centers, ctail_thresh)
                                             for qi in keep])                        # [Q3, n_bins, Tn]
                            kidx = torch.tensor(keep, device=dev, dtype=torch.long)
                            A_t = torch.tensor(A_np, dtype=torch.float32, device=dev)
                            loss = loss + a.ctail_rank_weight * composed_tailmass_rank_loss(
                                eps_raw[kidx], A_t, tgt[kidx], ctail_thresh,
                                margin=a.ctail_margin, neg_cap=a.ctail_neg_cap)
                else:
                    loss = loss + (w * F.smooth_l1_loss(pred, tgt, beta=a.huber_beta, reduction="none")).mean()
                if a.rank_weight > 0:                        # optional within-antibody rank AUX (DMS/ddg)
                    keep = nmut >= a.rank_min_n
                    if int(keep.sum()) >= 3:
                        loss = loss + a.rank_weight * within_complex_rank_loss(
                            pred[keep], tgt[keep], bind[keep], tau=a.rank_tau,
                            gap=a.rank_gap, gap_cap=a.rank_gap_cap, nonbinder_cap=a.nonbinder_cap)
            # ε-magnitude shrinkage (keep only strongly-supported, transferable pair corrections)
            if a.eps_l2 > 0 and eps_raw.numel():
                loss = loss + a.eps_l2 * eps_raw.pow(2).mean()
        # single-mutation loss: nu15 distribution-CE on the single head logits (the single track keeps
        # predicting the full ΔΔG DISTRIBUTION, as l2rwsr_l3 was trained; target = exp single ΔΔG
        # hard-binned on the nu15 edges), NOT a Huber on the decoded mean.
        if a.single_loss_weight > 0 and cid in single_cache:
            sn, sa, sgt = single_cache[cid]
            site_logits = lg[sn, sa]                                # [T, n_bins] nu15 distogram logits
            m = torch.ones(site_logits.shape[0], device=dev)
            single_ce = masked_distribution_ce_loss(site_logits, sgt, m, edges=edges)
            loss = loss + a.single_loss_weight * single_ce
        return loss

    for ep in range(a.epochs):
        model.train()
        random.Random(a.seed + ep).shuffle(use_cids)
        t0 = time.time(); sum_l = 0.0; nb = 0; n_meta = 0; w0 = 0.0
        opt.zero_grad()
        for i, cid in enumerate(use_cids):
            _hold.clear()
            loss = step_loss(cid)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at {cid}: {float(loss)}")
            base_vec = _hold.get("base")
            if a.metalearn and base_vec is not None and probe_pool:
                # L2RW: this complex's variants are PSEUDO-labelled; a real-DMS probe decides how much
                # each one counts. epi_reweight_step owns zero_grad/backward/step, so skip the normal
                # accumulation entirely rather than double-stepping.
                eps_var = torch.zeros(base_vec.numel(), device=dev, requires_grad=True)
                out = epi_reweight_step(model, base_vec, eps_var,
                                        probe_pool[i % len(probe_pool)], res_edges_t, opt, a.meta_lr)
                if out is not None:
                    sum_l += out[0]; nb += 1; n_meta += 1; w0 += out[2]
                    continue
                opt.zero_grad()          # the meta step bailed; fall back to a clean standard step
            (loss / a.grad_accum).backward()
            sum_l += float(loss.detach()); nb += 1
            if (i + 1) % a.grad_accum == 0 or (i + 1) == len(use_cids):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad()
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": sum_l / max(nb, 1)}
        if a.metalearn and n_meta:
            rec["meta_steps"] = n_meta; rec["w_frac_zero"] = w0 / n_meta
        line = f"[ep {ep:03d}] loss {rec['loss']:.4f} ({dt:.0f}s)"
        if a.metalearn and n_meta:
            line += f" [L2RW {n_meta} steps, w=0 frac {w0 / n_meta:.2f}]"
        if ep % a.val_every == 0 or ep == a.epochs - 1:
            if a.skempi_cv:
                # held-out SKEMPI fold; complexes preloaded once, so the loader is a dict lookup
                res = evaluate_generic(model, dev, sk_test_labels, sk_test_cache.get,
                                       unit="complex", verbose=False)
            else:
                res = evaluate(model, dev,
                               only_cids=(None if (a.no_split or a.skempi_aug_only or a.foldx_multi_only)
                                          else test_cids),
                               verbose=False, multi=True)
            rec.update(res)
            if a.select_metric == "all_pooled":
                # POOLED Spearman over the held-out fold (all complexes pooled, n=2 and n>=3
                # together) -- the criterion the SKEMPI-CV runs select on (user 2026-08-26).
                score = res.get("all_pooled", float("nan"))
                score = float(score) if score == score else float("-inf")
            elif a.select_metric == "all_avg":
                # per-antibody ρ over that antibody's double+multi COMBINED, averaged over
                # antibodies -- what eval_pairformer_epi documents as the standing selection metric
                score = res.get("all_avg", float("nan"))
                score = float(score) if score == score else float("-inf")
            else:
                scores = [res[k] for k in ("double_avg", "multi_avg") if res.get(k) == res.get(k)]
                score = float(np.mean(scores)) if scores else float("-inf")
            rec["score"] = score
            line += (f" | held-out double ρ {res['double_avg']:.4f} (add {res['double_add_avg']:.4f}) "
                     f"multi ρ {res['multi_avg']:.4f} (add {res['multi_add_avg']:.4f}) score {score:.4f}")
            if a.skempi_cv:
                line += (f" | POOLED ρ {res['all_pooled']:.4f} (add {res['all_add_pooled']:.4f}) "
                         f"avg/complex {res['all_avg']:.4f} (add {res['all_add_avg']:.4f})")
            if a.single_loss_weight > 0:
                s_avg, s_pooled = eval_singles()
                rec["single_avg"] = s_avg; rec["single_pooled"] = s_pooled
                line += f" | TRAIN single ρ avg {s_avg:.4f} pooled {s_pooled:.4f}"
            if score > best:
                best = score; best_ep = ep; bad = 0
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
                line += "  *BEST*"
            else:
                bad += 1
        if a.save_epoch_ckpts:
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        if a.patience > 0 and bad >= a.patience:
            print(f"[pfepi] early-stop at ep{ep}: no score improvement for {bad} evals "
                  f"(best {best:.4f} @ ep{best_ep})", flush=True)
            break

    print(f"[pfepi] done. best score {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
