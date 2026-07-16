#!/usr/bin/env python3
"""Train the DoubleMutModel (single + double ΔΔG-distribution heads) jointly on FoldX, with
full-joint L2RW meta-learning. One antigen-CV fold of the existing multi_mut split.

Leak-free protocol (see also the module docstring of egnn/double_mut.py):
  * held-out fold = epistasis_cv_bb_folds.json['folds'][fold]['test_cids'] -> the DMS probe.
  * TRAIN = SAbDab FoldX single (graphs_reg) + FoldX double (double_mut_foldx), EXCLUDING the
    held-out fold's antibody cids from BOTH heads (a held-out antibody's own FoldX singles AND
    doubles are removed -- stricter than the single-head convention, because FoldX-double and
    DMS-double for the same (i,j,a,b) combo correlate and would inflate the double probe).
  * L2RW meta-val = DMS single (dms_labels_reg) UNION DMS double (epistasis_labels, n_mut==2,
    binders), for NON-held-out antibodies only -> single & double heads never see the held-out
    antibody, so there is no single<->double cross-task leak.
  * warm-start (--init-ckpt) = the l2rwsr_l3 fold that held out this fold's antigen cluster.
  * --freeze-default 1 (DEFAULT): FREEZE the default model (EGNN backbone + single head); train ONLY
    the new pair (epistasis) head with DOUBLE-only losses (base = FoldX double CE reweighted by
    double-only L2RW on a DMS-double meta-val + double stab-rank aux; single CE / single stab-rank /
    single meta-val are all OFF). --freeze-default 0 = the original joint mode (all params trainable,
    single+double losses, joint_reweight_step).

    srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=48G -t 20:00:00 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u train_double_mut.py --fold 0 \
        --init-ckpt ckpt/l2rwsr_l3_cv_f<k>_*/ep5.pt --run-name dblmut_f0
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from dataset import attach_if, attach_mpnn, mode_mask, to_device
from egnn.double_mut import DoubleMutModel, N_AA
from egnn.losses import masked_distribution_ce_loss, masked_stab_rank_loss
from metalearn import joint_reweight_step, pair_reweight_step, joint_multi_reweight_step
from eval_double_mut import (attach_geom, collate_geom, move_extra, evaluate,
                             load_dms_single, load_dms_double, load_dms_multi, build_combo_arrays)

RUNS = C.RUNS_DIR
FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"


# --------------------------------------------------------------------------- #
# multi (pair) stab-tail ranking aux -- pair-cell analogue of masked_stab_rank_loss
# --------------------------------------------------------------------------- #
def pair_stab_rank_loss(logits: torch.Tensor, y: torch.Tensor, gid: torch.Tensor, centers,
                        thresh: float = -0.5, margin: float = 0.1, neg_cap: int = 20):
    """Per-complex pairwise-margin loss pushing the tail-mass P[ΔΔG<thresh] of TRUE strong-stab
    doubles (y<thresh) above non-stab doubles. logits [P,d] gathered pair-cells, y [P], gid [P]."""
    d = logits.shape[-1]
    cen = torch.as_tensor(centers, device=logits.device, dtype=logits.dtype)
    lt = cen < thresh
    if int(lt.sum()) == 0 or logits.shape[0] == 0:
        return logits.sum() * 0.0
    s = F.softmax(logits, dim=-1)[..., lt].sum(-1)                 # [P] tail-mass
    terms = []
    for g in torch.unique(gid):
        sel = gid == g
        yg, sg = y[sel], s[sel]
        pos = yg < thresh
        if int(pos.sum()) == 0 or int((~pos).sum()) == 0:
            continue
        s_pos, s_neg = sg[pos], sg[~pos]
        if s_neg.numel() > neg_cap:
            s_neg = torch.topk(s_neg, neg_cap).values
        diff = margin - (s_pos.unsqueeze(1) - s_neg.unsqueeze(0))
        terms.append(F.softplus(diff).mean())
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


# --------------------------------------------------------------------------- #
# graph loading / batch building                                              #
# --------------------------------------------------------------------------- #
def load_train_graph(cid: str, want_triple: bool = False):
    """graphs_reg single-mut graph (continuous ΔΔG y[N,20] + mask) + if/mpnn + geometry, the FoldX
    double-mut sparse labels, and (optionally) the FoldX TRIPLE (n==3) sparse labels -- all in the
    same graphs_reg node order."""
    d = torch.load(C.REG_GRAPH_CACHE / f"{cid}.pt", map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=False, required=True)
    attach_if(d, cid, dms=False, required=True, want_unbound=True)
    attach_geom(d)
    m = torch.load(C.double_mut_path(cid), map_location="cpu", weights_only=False)
    tri = None
    if want_triple:
        tp = C.triple_mut_path(cid)
        tri = torch.load(tp, map_location="cpu", weights_only=False) if tp.exists() else None
    return d, m, tri


def _triples_for_items(items, triples, offsets, samples, rng, device):
    """Concatenate sampled FoldX TRIPLE (n==3) combos across the batch into the combo arrays consumed
    by DoubleMutModel.multi_composed_logits (each triple -> 3 singles + C(3,2)=3 pairs), offsetting
    node idx by each graph's node base and running combo ids globally. Returns the combo dict +
    combo_ddg (empty -> None)."""
    keys = ["combo_single_node", "combo_single_aa", "combo_single_gid",
            "combo_pair_i", "combo_pair_j", "combo_pair_ai", "combo_pair_aj", "combo_pair_gid"]
    merged = {k: [] for k in keys}; ddgs = []; graph_ids = []; gid = 0
    for k, tri in enumerate(triples):
        if tri is None:
            continue
        T = int(tri["ddg"].shape[0])
        if T == 0:
            continue
        sel = rng.sample(range(T), samples) if (samples and T > samples) else list(range(T))
        combos = [(tri["nodes"][t].tolist(), tri["aas"][t].tolist()) for t in sel]
        prev = gid
        arr, gid = build_combo_arrays(combos, offsets[k], device, gid_start=gid)
        for kk in keys:
            merged[kk].append(arr[kk])
        ddgs += [float(tri["ddg"][t]) for t in sel]
        graph_ids += [k] * (gid - prev)                              # per-combo complex id (matches b["batch"])
    if gid == 0:
        return None
    out = {kk: torch.cat(merged[kk]) for kk in keys}
    out["n_combo"] = gid
    out["combo_ddg"] = torch.tensor(ddgs, dtype=torch.float32, device=device)
    out["combo_graph_id"] = torch.tensor(graph_ids, dtype=torch.long, device=device)
    return out


def _pairs_for_items(items, doubles, offsets, multi_samples, rng, device):
    """Concatenate sampled double-mut pairs across the batch, offsetting node idx by each
    graph's node base. Returns pair index/target tensors (empty if none)."""
    pi, pj, pai, paj, pddg = [], [], [], [], []
    for k, m in enumerate(doubles):
        M = int(m["ddg"].shape[0])
        if M == 0:
            continue
        sel = (torch.tensor(rng.sample(range(M), multi_samples))
               if multi_samples and M > multi_samples else torch.arange(M))
        base = offsets[k]
        pi.append(m["idx_i"][sel] + base); pj.append(m["idx_j"][sel] + base)
        pai.append(m["aa_i"][sel]); paj.append(m["aa_j"][sel]); pddg.append(m["ddg"][sel])
    if not pi:
        return None
    cat = lambda xs, t: torch.cat(xs).to(device=device, dtype=t)
    return {"pair_idx_i": cat(pi, torch.long), "pair_idx_j": cat(pj, torch.long),
            "pair_aa_i": cat(pai, torch.long), "pair_aa_j": cat(paj, torch.long),
            "pair_ddg": cat(pddg, torch.float32)}


def build_train_batch(cids_chunk, device, multi_samples, rng, use_triple=False, tri_samples=0):
    """Collate a chunk of train complexes into a joint batch (single graph fields + geometry +
    sampled FoldX double-mut pair arrays + optionally FoldX triple combo arrays)."""
    items, doubles, triples = [], [], []
    for cid in cids_chunk:
        d, m, tri = load_train_graph(cid, want_triple=use_triple)
        items.append(d); doubles.append(m); triples.append(tri)
    b = to_device(collate_geom(items), device)
    b = move_extra(b, device)
    offsets, off = [], 0
    for d in items:
        offsets.append(off); off += int(d["num_nodes"])
    pairs = _pairs_for_items(items, doubles, offsets, multi_samples, rng, device)
    if pairs:
        b.update(pairs)
    if use_triple:
        combo = _triples_for_items(items, triples, offsets, tri_samples, rng, device)
        if combo:
            b.update(combo)
    return b


def _stratify_by_n(valid, cap, rng, n_min=3, n_max=12):
    """valid = list of (nodes, aas, ddg). Keep n_mut in [n_min, n_max] (low-order focused), then
    allocate `cap` combos ACROSS the distinct n present as evenly as possible (remainder to LOWER n
    first -> 저차수 우선), sampling within each n. So every retained n order is represented rather
    than swamped by the modal order. Returns the selected list (<= cap)."""
    by_n = defaultdict(list)
    for v in valid:
        k = len(v[0])
        if n_min <= k <= n_max:
            by_n[k].append(v)
    if not by_n:
        return []
    ns = sorted(by_n)                                  # ascending -> remainder favors low n
    q, r = divmod(cap, len(ns))
    out = []
    for idx, k in enumerate(ns):
        quota = q + (1 if idx < r else 0)
        grp = by_n[k]
        out += grp if len(grp) <= quota else rng.sample(grp, quota)
    return out


def build_dms_meta_batch(cids, device, use_multi=False, multi_cap=200):
    """One collated DMS meta-val batch: single y/mask (continuous ΔΔG, dms_labels_reg) + double pair
    arrays (epistasis_labels n=2, binders) + optionally composed multi combos (epistasis_labels n>=3,
    binders, subsampled to <=multi_cap per antibody to bound the [P,400,15] pair materialisation in
    the double-backward L2RW meta step). `cids` must EXCLUDE the held-out fold (leak-free)."""
    sing, doub = load_dms_single(), load_dms_double()
    mult = load_dms_multi() if use_multi else {}
    mrng = random.Random(0)
    keep = [c for c in cids if (c in sing or c in doub or c in mult) and C.dms_graph_path(c).exists()]
    items = []
    pi, pj, pai, paj, pddg = [], [], [], [], []
    ckeys = ["combo_single_node", "combo_single_aa", "combo_single_gid",
             "combo_pair_i", "combo_pair_j", "combo_pair_ai", "combo_pair_aj", "combo_pair_gid"]
    cmerged = {k: [] for k in ckeys}; cddg = []; cgraph = []; gid = 0
    off = 0
    for cid in keep:
        d = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        attach_mpnn(d, cid, dms=True, required=True)
        attach_if(d, cid, dms=True, required=True, want_unbound=True)
        attach_geom(d)
        N = int(d["num_nodes"])
        y = torch.zeros(N, C.N_TARGETS); msk = torch.zeros(N, C.N_TARGETS)
        for node, aa, ddg in sing.get(cid, []):
            if 0 <= node < N and 0 <= aa < N_AA:
                y[node, aa] = ddg; msk[node, aa] = 1.0
        d["y"] = y; d["mask"] = msk
        items.append(d)
        for _ab, i, j, ai, aj, ddg in doub.get(cid, []):
            if 0 <= i < N and 0 <= j < N and 0 <= ai < N_AA and 0 <= aj < N_AA:
                pi.append(i + off); pj.append(j + off)
                pai.append(ai); paj.append(aj); pddg.append(ddg)
        if use_multi:
            valid = [(nodes, aas, ddg) for (_ab, nodes, aas, ddg) in mult.get(cid, [])
                     if all(0 <= n < N for n in nodes) and all(0 <= a < N_AA for a in aas)]
            # low-order-focused (n<=12), even per-n allocation up to multi_cap (저차수 우선 remainder)
            valid = _stratify_by_n(valid, multi_cap, mrng, n_min=3, n_max=12)
            if valid:
                gi = len(items) - 1                         # this cid's graph index (matches b["batch"])
                prev = gid
                arr, gid = build_combo_arrays([(n, a) for n, a, _ in valid], off, device, gid_start=gid)
                for kk in ckeys:
                    cmerged[kk].append(arr[kk])
                cddg += [ddg for _, _, ddg in valid]
                cgraph += [gi] * (gid - prev)
        off += N
    b = to_device(collate_geom(items), device)
    b = move_extra(b, device)
    if pi:
        b["pair_idx_i"] = torch.tensor(pi, device=device)
        b["pair_idx_j"] = torch.tensor(pj, device=device)
        b["pair_aa_i"] = torch.tensor(pai, device=device)
        b["pair_aa_j"] = torch.tensor(paj, device=device)
        b["pair_ddg"] = torch.tensor(pddg, device=device, dtype=torch.float32)
    n_multi = gid
    if use_multi and gid > 0:
        for kk in ckeys:
            b[kk] = torch.cat(cmerged[kk])
        b["n_combo"] = gid
        b["combo_ddg"] = torch.tensor(cddg, device=device, dtype=torch.float32)
        b["combo_graph_id"] = torch.tensor(cgraph, device=device, dtype=torch.long)
    return b, b["mask"], len(keep), len(pi), n_multi


def build_dms_train_batch(cids, device):
    """SUPERVISED training batch: collate the given DMS antibody graphs (dms_graph_path + if/mpnn/geom)
    into ONE fixed batch, and return ALL their experimental multi-mut labels as flat arrays for
    mini-batching -- doubles (n=2) separate, and n>=3 combos as a list (ALL orders, no cap). Node
    indices are offset by each graph's flat node base; a per-double/per-combo graph id (matching
    b['batch']) is kept for per-complex stab-rank grouping. `cids` = NON-held-out antibodies (leak-free)."""
    doub, mult = load_dms_double(), load_dms_multi(min_nmut=3)
    keep = [c for c in cids if (c in doub or c in mult) and C.dms_graph_path(c).exists()]
    items = []
    pi, pj, pai, paj, pddg, dgid = [], [], [], [], [], []
    combos = []                                            # (nodes_offset[list], aas[list], ddg, graph_id)
    off = 0
    for gi, cid in enumerate(keep):
        d = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        attach_mpnn(d, cid, dms=True, required=True)
        attach_if(d, cid, dms=True, required=True, want_unbound=True)
        attach_geom(d)
        N = int(d["num_nodes"]); items.append(d)
        for _ab, i, j, ai, aj, ddg in doub.get(cid, []):
            if 0 <= i < N and 0 <= j < N and 0 <= ai < N_AA and 0 <= aj < N_AA:
                pi.append(i + off); pj.append(j + off); pai.append(ai); paj.append(aj)
                pddg.append(ddg); dgid.append(gi)
        for _ab, nodes, aas, ddg in mult.get(cid, []):
            if all(0 <= n < N for n in nodes) and all(0 <= x < N_AA for x in aas):
                combos.append(([n + off for n in nodes], list(aas), ddg, gi))
        off += N
    b = to_device(collate_geom(items), device); b = move_extra(b, device)
    L = lambda x, t: torch.tensor(x, device=device, dtype=t)
    doubles = {"pi": L(pi, torch.long), "pj": L(pj, torch.long), "pai": L(pai, torch.long),
               "paj": L(paj, torch.long), "pddg": L(pddg, torch.float32), "gid": L(dgid, torch.long)}
    return b, doubles, combos, len(keep)


def collect_train_cids(exclude: set, max_cids: int = 0):
    """SAbDab cids with a FoldX double cache + graphs_reg + if + mpnn features, minus `exclude`
    and the scFv-bug EXCLUDE_CIDS."""
    cids = []
    for p in sorted(glob.glob(str(C.DOUBLE_MUT_CACHE / "*.pt"))):
        cid = Path(p).stem
        if cid in exclude or cid in C.EXCLUDE_CIDS:
            continue
        if not ((C.REG_GRAPH_CACHE / f"{cid}.pt").exists()
                and C.if_logits_path(cid).exists() and C.mpnn_struct_path(cid).exists()):
            continue
        cids.append(cid)
        if max_cids and len(cids) >= max_cids:
            break
    return cids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="held-out CV fold (0..k-1) from --folds")
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    ap.add_argument("--init-ckpt", required=True,
                    help="warm-start l2rwsr_l3 fold ckpt (glob ok); egnn state loaded, then trained")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=41)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16, help="complexes per L2RW step")
    ap.add_argument("--multi-samples", type=int, default=256,
                    help="max double-mut labels scored per complex per step (0=all)")
    ap.add_argument("--use-multi", type=int, default=0,
                    help="1=add composed triple/multi path (FoldX triple base + DMS n>=3 meta-val); "
                         "requires --freeze-default 0. Uses joint_multi_reweight_step.")
    ap.add_argument("--metalearn", type=int, default=1,
                    help="1=L2RW meta-learning (FoldX train + DMS meta-val). 0=plain SUPERVISED "
                         "finetuning (no meta); see --sup-source; pairs with --freeze-default 1.")
    ap.add_argument("--sup-source", default="dms", choices=["dms", "foldx"],
                    help="supervised (--metalearn 0) training data: 'dms'=DMS experimental multi "
                         "(leak-free CV, existing) | 'foldx'=FoldX double+triple pseudo-labels, single "
                         "model (NO CV), CE only (no stab-rank), eval on ALL DMS multi (pre-training).")
    ap.add_argument("--sup-combo-batch", type=int, default=512, help="supervised: n>=3 combos per step")
    ap.add_argument("--sup-double-batch", type=int, default=4096, help="supervised: n=2 pairs per step")
    ap.add_argument("--multi-samples-tri", type=int, default=64,
                    help="max FoldX triple combos scored per complex per step (0=all)")
    ap.add_argument("--meta-multi-cap", type=int, default=200,
                    help="DMS multi combos per antibody in the L2RW meta-val, allocated evenly across "
                         "n in [3,12] (low-order focused, 저차수 우선). Bounds the pair memory/compute.")
    ap.add_argument("--lam-multi", type=float, default=3.0, help="double-CE scale in the L2RW base")
    ap.add_argument("--lam-triple", type=float, default=3.0, help="composed-multi CE scale in the L2RW base")
    ap.add_argument("--stab-rank-weight", type=float, default=3.0, help="single stab-rank aux λ")
    ap.add_argument("--stab-rank-double-weight", type=float, default=3.0, help="double stab-rank aux λ")
    ap.add_argument("--stab-rank-triple-weight", type=float, default=3.0, help="composed-multi stab-rank aux λ")
    ap.add_argument("--stab-rank-thresh", type=float, default=-0.5)
    ap.add_argument("--stab-rank-margin", type=float, default=0.1)
    ap.add_argument("--stab-rank-neg-cap", type=int, default=20)
    ap.add_argument("--meta-lr", type=float, default=1e-3)
    ap.add_argument("--bin-scheme", default="nu15", help="SINGLE-head bin scheme (default nu15)")
    ap.add_argument("--double-bin-scheme", default="",
                    help="DOUBLE-head bin scheme (e.g. dnu15 = double-fit 5:10). ''=use the single "
                         "scheme. The single head always keeps --bin-scheme; only the pair head's "
                         "logits/anchor/CE/stab-rank move to these bins.")
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--dist-lo", type=float, default=-4.0)
    ap.add_argument("--dist-hi", type=float, default=8.0)
    ap.add_argument("--opm-c", type=int, default=32)
    ap.add_argument("--d-pair", type=int, default=128)
    ap.add_argument("--relpos-k", type=int, default=32)
    ap.add_argument("--cb-bins", type=int, default=16)
    ap.add_argument("--additive-anchor", type=int, default=1,
                    help="1=Gaussian additive skip-anchor on the pair logits (v2); 0=off (v1)")
    ap.add_argument("--inject-single", type=int, default=1,
                    help="1=concat single-head E_i,E_j into pair features (v2); 0=off (v1)")
    ap.add_argument("--anchor-mode", default="gaussian",
                    help="additive anchor init: 'gaussian' (v2, Gaussian of E_i+E_j) | "
                         "'sum_dist' (v3, normalize(single_i + single_j) distribution)")
    ap.add_argument("--resid-cutoff", type=float, default=20.0,
                    help="composed multi: only add pairwise residual ε for pairs with CA distance < "
                         "this (Å); far pairs stay purely additive. 0=no cutoff (all pairs).")
    ap.add_argument("--freeze-default", type=int, default=1,
                    help="1=FREEZE the default model (EGNN backbone + single head); train ONLY the "
                         "pair head with DOUBLE-only losses (pair_reweight_step). 0=joint (all "
                         "trainable, single+double losses, joint_reweight_step)")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--patience", type=int, default=1000)
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--max-cids", type=int, default=0, help="debug: cap #train complexes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    run_name = a.run_name or f"dblmut_f{a.fold}"

    # ---- fold / leak-free cid partition ----
    folds = json.loads(Path(a.folds).read_text())
    if not (0 <= a.fold < folds["k"]):
        raise ValueError(f"--fold {a.fold} out of range 0..{folds['k']-1}")
    fold = folds["folds"][a.fold]
    test_cids = set(fold["test_cids"])
    print(f"[dblmut] fold {a.fold}/{folds['k']}  held-out antigens={fold['test_antigens']}  "
          f"test_cids={sorted(test_cids)}", flush=True)

    train_cids = collect_train_cids(exclude=test_cids, max_cids=a.max_cids)
    print(f"[dblmut] train complexes={len(train_cids)} (excluded held-out + scFv-bug)", flush=True)

    # ---- bins: single head uses --bin-scheme (nu15); double head uses --double-bin-scheme (dnu15) ----
    edges, centers = C.dist_bins(a.bin_scheme, a.dist_lo, a.dist_hi, a.n_bins)
    if a.double_bin_scheme:
        dbl_edges, dbl_centers = C.dist_bins(a.double_bin_scheme, a.dist_lo, a.dist_hi, a.n_bins)
    else:
        dbl_edges, dbl_centers = edges, centers
    single_loss_fn = partial(masked_distribution_ce_loss, lo=a.dist_lo, hi=a.dist_hi, edges=edges)

    def double_ce_fn(logits, batch):
        tgt = batch["pair_ddg"]                                          # double head lives on dbl_edges
        return masked_distribution_ce_loss(logits, tgt, torch.ones_like(tgt),
                                           lo=a.dist_lo, hi=a.dist_hi, edges=dbl_edges, reduction="none")

    def _double_stab_rank(multi_f, b):
        if multi_f is None or multi_f.shape[0] == 0:
            return None
        gid = b["batch"][b["pair_idx_i"]]
        return a.stab_rank_double_weight * pair_stab_rank_loss(
            multi_f, b["pair_ddg"], gid, dbl_centers,                    # double head bins (dnu15)
            thresh=a.stab_rank_thresh, margin=a.stab_rank_margin, neg_cap=a.stab_rank_neg_cap)

    def aux_fn(single_f, multi_f, b):
        """JOINT aux (single + double stab-rank), for the non-frozen path."""
        aux = a.stab_rank_weight * masked_stab_rank_loss(
            single_f, b["y"], b["mask"], b["batch"], centers,
            thresh=a.stab_rank_thresh, margin=a.stab_rank_margin, neg_cap=a.stab_rank_neg_cap)
        d = _double_stab_rank(multi_f, b)
        return aux + d if d is not None else aux

    def pair_aux_fn(multi_f, b):
        """DOUBLE-ONLY aux (default frozen): pair stab-rank only; single head is frozen (no single aux).
        pair_reweight_step only calls this when multi_f has pairs, so _double_stab_rank returns a tensor."""
        return _double_stab_rank(multi_f, b)

    def multi_ce_fn(logits, batch):
        """Per-combo composed-multi CE on the DOUBLE (dnu15) bins (target = batch['combo_ddg'])."""
        tgt = batch["combo_ddg"]
        return masked_distribution_ce_loss(logits, tgt, torch.ones_like(tgt),
                                           lo=a.dist_lo, hi=a.dist_hi, edges=dbl_edges, reduction="none")

    def _triple_stab_rank(combo_f, b):
        if combo_f is None or combo_f.shape[0] == 0:
            return None
        return a.stab_rank_triple_weight * pair_stab_rank_loss(
            combo_f, b["combo_ddg"], b["combo_graph_id"], dbl_centers,     # composed logits, per-complex group
            thresh=a.stab_rank_thresh, margin=a.stab_rank_margin, neg_cap=a.stab_rank_neg_cap)

    def aux_multi_fn(single_f, multi_f, combo_f, b):
        """JOINT-MULTI aux = single stab-rank + double stab-rank + composed-multi stab-rank."""
        aux = a.stab_rank_weight * masked_stab_rank_loss(
            single_f, b["y"], b["mask"], b["batch"], centers,
            thresh=a.stab_rank_thresh, margin=a.stab_rank_margin, neg_cap=a.stab_rank_neg_cap)
        d = _double_stab_rank(multi_f, b)
        if d is not None:
            aux = aux + d
        t = _triple_stab_rank(combo_f, b)
        if t is not None:
            aux = aux + t
        return aux

    # ---- model: warm-start EGNN backbone + single head from l2rwsr_l3, add pair head ----
    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = DoubleMutModel(egnn_kwargs=ck["model_kwargs"], centers=centers, n_bins=a.n_bins,
                           opm_c=a.opm_c, d_pair=a.d_pair, relpos_k=a.relpos_k, cb_bins=a.cb_bins,
                           additive_anchor=bool(a.additive_anchor),
                           inject_single=bool(a.inject_single), anchor_mode=a.anchor_mode,
                           double_bin_scheme=a.double_bin_scheme, resid_cutoff=a.resid_cutoff).to(dev)
    missing, unexpected = model.egnn.load_state_dict(ck["model_state"], strict=False)
    print(f"[dblmut] warm-start egnn from {ck_path}  (missing={len(missing)} unexpected={len(unexpected)})",
          flush=True)
    if a.freeze_default:
        for p in model.egnn.parameters():        # freeze EGNN backbone + single head (the default model)
            p.requires_grad_(False)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[dblmut] params={n_par/1e6:.2f}M  trainable={n_tr/1e6:.2f}M "
          f"({'FROZEN default -> pair head only' if a.freeze_default else 'all -> no freeze'})", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    cfg = SimpleNamespace(train=SimpleNamespace(gamma=0.0, meta_lr=a.meta_lr,
                                                meta_weight_mode="l2rw", meta_temp=1.0))

    # ============ SUPERVISED (no-meta) finetuning DIRECTLY on DMS experimental multi ============
    if not a.metalearn and a.sup_source == "foldx":
        # ===== FoldX double+triple PRE-TRAINING: single track frozen, plain CE (no meta, no stab-rank),
        #       single model (no CV), validation+evaluation on ALL DMS multi. =====
        pt_cids = collect_train_cids(exclude=set(), max_cids=a.max_cids)   # ALL FoldX (no fold split)
        print(f"[dblmut] FoldX PRE-TRAIN: {len(pt_cids)} complexes (double+triple pseudo-labels), "
              f"single track FROZEN, no-meta, no-stabrank; eval on ALL DMS multi", flush=True)
        ts = time.strftime("%Y%m%d_%H%M%S"); run_dir = RUNS / f"{run_name}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path}, indent=1))
        history = []; best = -1e9; best_ep = -1
        for ep in range(a.epochs):
            model.train()
            if a.freeze_default:
                model.egnn.eval()
            random.Random(a.seed + ep).shuffle(pt_cids)
            t0 = time.time(); sum_l = 0.0; nb = 0; nd = nm = 0
            for i in range(0, len(pt_cids), a.batch):
                chunk = pt_cids[i:i + a.batch]
                try:
                    b = build_train_batch(chunk, dev, a.multi_samples, rng,
                                          use_triple=True, tri_samples=a.multi_samples_tri)
                except Exception as e:  # noqa: BLE001
                    print(f"[skip] {chunk[:3]}...: {e}", flush=True)
                    continue
                single_f, multi_f, combo_f = model(b)
                terms = []
                if multi_f is not None and multi_f.shape[0] > 0:       # n=2 direct double head CE
                    dt_ = b["pair_ddg"]
                    terms.append(a.lam_multi * masked_distribution_ce_loss(
                        multi_f, dt_, torch.ones_like(dt_), lo=a.dist_lo, hi=a.dist_hi, edges=dbl_edges))
                    nd += int(multi_f.shape[0])
                if combo_f is not None and combo_f.shape[0] > 0:       # n=3 composed triple CE
                    ct_ = b["combo_ddg"]
                    terms.append(a.lam_triple * masked_distribution_ce_loss(
                        combo_f, ct_, torch.ones_like(ct_), lo=a.dist_lo, hi=a.dist_hi, edges=dbl_edges))
                    nm += int(combo_f.shape[0])
                if not terms:
                    continue
                loss = sum(terms)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite FoldX pre-train loss {float(loss)}; cids {chunk[:5]}")
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                opt.step(); sum_l += float(loss.detach()); nb += 1
            dt = time.time() - t0
            res = evaluate(model, dev, centers, only_cids=None, verbose=False, multi=True)   # ALL DMS
            rec = {"epoch": ep, "loss": sum_l / max(nb, 1), "n_double": nd, "n_multi": nm, **res}
            score = res["multi_avg"] if res["multi_avg"] == res["multi_avg"] else res["double_avg"]
            rec["score"] = score
            line = (f"[ep {ep:02d}] loss {rec['loss']:.4f} double {nd} multi {nm} ({dt:.0f}s) | DMS "
                    f"double ρ {res['double_avg']:.4f} multi ρ {res.get('multi_avg', float('nan')):.4f} "
                    f"(pool d {res['double_pooled']:.4f} m {res.get('multi_pooled', float('nan')):.4f})")
            if score > best:
                best = score; best_ep = ep
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "centers": centers, "bin_scheme": a.bin_scheme, "dist_lo": a.dist_lo,
                            "dist_hi": a.dist_hi, "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
                line += "  *BEST*"
            if a.save_epoch_ckpts:
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "centers": centers, "bin_scheme": a.bin_scheme, "dist_lo": a.dist_lo,
                            "dist_hi": a.dist_hi, "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
            print(line, flush=True)
            history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        print(f"[dblmut] FoldX pre-train done. best DMS multi-ρ {best:.4f} @ ep{best_ep} "
              f"-> {run_dir/'best.pt'}", flush=True)
        return

    if not a.metalearn:
        tb, doubles, combos, n_tr_ab = build_dms_train_batch(
            sorted(c for c in (set(load_dms_double()) | set(load_dms_multi())) if c not in test_cids), dev)
        n_dbl = int(doubles["pddg"].numel()); n_combo = len(combos)
        print(f"[dblmut] SUPERVISED DMS finetune: {n_tr_ab} train antibodies, {n_dbl} double pairs, "
              f"{n_combo} n>=3 combos (held-out excluded); single track FROZEN, no meta", flush=True)
        ts = time.strftime("%Y%m%d_%H%M%S"); run_dir = RUNS / f"{run_name}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path}, indent=1))
        history = []; best = -1e9; best_ep = -1
        Bc, Bd = a.sup_combo_batch, a.sup_double_batch
        for ep in range(a.epochs):
            model.train()
            if a.freeze_default:
                model.egnn.eval()
            with torch.no_grad():
                h = model.encode(tb)                       # frozen backbone -> constant; pair head reads it
            t0 = time.time(); sum_l = 0.0; nb = 0
            corder = torch.randperm(n_combo, device=dev) if n_combo else torch.zeros(0, dtype=torch.long, device=dev)
            dperm = torch.randperm(n_dbl, device=dev) if n_dbl else None
            nsteps = max(1, (n_combo + Bc - 1) // Bc) if n_combo else max(1, (n_dbl + Bd - 1) // Bd)
            for s in range(nsteps):
                loss = h.new_zeros(())
                if n_combo:                                # n>=3 composed (Σ single + Σ pairwise residual)
                    sub = [combos[k] for k in corder[s * Bc:(s + 1) * Bc].tolist()]
                    if sub:
                        arr, _ = build_combo_arrays([(n, aa) for n, aa, _, _ in sub], 0, dev)
                        bc = dict(tb); bc.update(arr)
                        bc["combo_ddg"] = torch.tensor([c[2] for c in sub], device=dev, dtype=torch.float32)
                        bc["combo_graph_id"] = torch.tensor([c[3] for c in sub], device=dev, dtype=torch.long)
                        comp = model.multi_composed_logits(h, bc)
                        loss = loss + a.lam_triple * multi_ce_fn(comp, bc).mean()
                        tsr = _triple_stab_rank(comp, bc)
                        if tsr is not None:
                            loss = loss + tsr
                if n_dbl:                                  # n=2 direct double head
                    o = (s * Bd) % n_dbl
                    di = dperm[o:o + Bd]
                    dcell = model.multi_cell_logits(h, tb, doubles["pi"][di], doubles["pj"][di],
                                                    doubles["pai"][di], doubles["paj"][di])
                    dtgt = doubles["pddg"][di]
                    loss = loss + a.lam_multi * masked_distribution_ce_loss(
                        dcell, dtgt, torch.ones_like(dtgt), lo=a.dist_lo, hi=a.dist_hi, edges=dbl_edges)
                    loss = loss + a.stab_rank_double_weight * pair_stab_rank_loss(
                        dcell, dtgt, doubles["gid"][di], dbl_centers,
                        thresh=a.stab_rank_thresh, margin=a.stab_rank_margin, neg_cap=a.stab_rank_neg_cap)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite supervised loss {float(loss)}")
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                opt.step(); sum_l += float(loss.detach()); nb += 1
            dt = time.time() - t0
            res = evaluate(model, dev, centers, only_cids=test_cids, verbose=False, multi=True)
            rec = {"epoch": ep, "loss": sum_l / max(nb, 1), **res}
            for key in ("multi_avg", "double_avg"):
                if res.get(key) == res.get(key):
                    score = res[key]; break
            else:
                score = float("-inf")
            rec["score"] = score
            line = (f"[ep {ep:02d}] loss {rec['loss']:.4f} ({dt:.0f}s) | held-out double ρ "
                    f"{res['double_avg']:.4f} multi ρ {res.get('multi_avg', float('nan')):.4f} "
                    f"(pool d {res['double_pooled']:.4f} m {res.get('multi_pooled', float('nan')):.4f})")
            if score > best:
                best = score; best_ep = ep
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "centers": centers, "bin_scheme": a.bin_scheme, "dist_lo": a.dist_lo,
                            "dist_hi": a.dist_hi, "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
                line += "  *BEST*"
            if a.save_epoch_ckpts:
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "centers": centers, "bin_scheme": a.bin_scheme, "dist_lo": a.dist_lo,
                            "dist_hi": a.dist_hi, "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
            print(line, flush=True)
            history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        print(f"[dblmut] supervised done. best multi-ρ {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)
        return

    # ---- DMS meta-val (single + double [+ multi], NON-held-out) built once ----
    all_dms = set(load_dms_single()) | set(load_dms_double())
    if a.use_multi:
        all_dms |= set(load_dms_multi())
    meta_cids = sorted(c for c in all_dms if c not in test_cids)
    meta_batch, meta_mask, n_meta_c, n_meta_dbl, n_meta_multi = build_dms_meta_batch(
        meta_cids, dev, use_multi=bool(a.use_multi), multi_cap=a.meta_multi_cap)
    print(f"[dblmut] meta-val: {n_meta_c} DMS complexes, {n_meta_dbl} double pairs, "
          f"{n_meta_multi} multi(n>=3) combos (held-out excluded)", flush=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path}, indent=1))
    history = []
    best = -1e9; best_ep = -1

    for ep in range(a.epochs):
        model.train()
        if a.freeze_default:
            model.egnn.eval()               # frozen default -> deterministic backbone/single-head features
        random.Random(a.seed + ep).shuffle(train_cids)
        t0 = time.time(); sum_l = 0.0; nb = 0; ns = nd = nm = 0
        for i in range(0, len(train_cids), a.batch):
            chunk = train_cids[i:i + a.batch]
            try:
                b = build_train_batch(chunk, dev, a.multi_samples, rng,
                                      use_triple=bool(a.use_multi), tri_samples=a.multi_samples_tri)
            except Exception as e:  # noqa: BLE001
                print(f"[skip] {chunk[:3]}...: {e}", flush=True)
                continue
            n_multi = 0
            if a.use_multi:                 # JOINT + composed triple/multi (single+double+triple L2RW)
                eff_mask = mode_mask(b["mask"], "all")
                out = joint_multi_reweight_step(model, b, eff_mask, meta_batch, meta_mask,
                                                single_loss_fn, double_ce_fn, multi_ce_fn, opt, cfg,
                                                alpha=None, lam_double=a.lam_multi, lam_multi=a.lam_triple,
                                                aux_fn=aux_multi_fn)
                if out is None:
                    continue
                l_val, w_mean, w_fz, n_single, n_double, n_multi = out
            elif a.freeze_default:          # DOUBLE-only L2RW: pair head trains, single losses off
                out = pair_reweight_step(model, b, meta_batch, double_ce_fn, opt, cfg, aux_fn=pair_aux_fn)
                if out is None:
                    continue
                l_val, w_mean, w_fz, n_double = out; n_single = 0
            else:                            # JOINT: all trainable, single+double losses
                eff_mask = mode_mask(b["mask"], "all")
                out = joint_reweight_step(model, b, eff_mask, meta_batch, meta_mask,
                                          single_loss_fn, double_ce_fn, opt, cfg, alpha=None,
                                          lam_multi=a.lam_multi, aux_fn=aux_fn)
                if out is None:
                    continue
                l_val, w_mean, w_fz, n_single, n_double = out
            sum_l += l_val; nb += 1; ns += n_single; nd += n_double; nm += n_multi
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": sum_l / max(nb, 1), "n_single": ns, "n_double": nd, "n_multi": nm}
        line = (f"[ep {ep:02d}] loss {rec['loss']:.4f} single {ns} double {nd} multi {nm} ({dt:.0f}s)")

        if ep % a.val_every == 0 or ep == a.epochs - 1:
            res = evaluate(model, dev, centers, only_cids=test_cids, verbose=False, multi=bool(a.use_multi))
            rec.update(res)
            # selection: multi avg-ρ if composed-multi is on, else double, else single (all NaN-guarded)
            for key in (("multi_avg", "double_avg", "single_avg") if a.use_multi else ("double_avg", "single_avg")):
                if res.get(key) == res.get(key):        # not NaN
                    score = res[key]; break
            else:
                score = float("-inf")
            rec["score"] = score
            line += (f" | held-out single ρ {res['single_avg']:.4f} double ρ {res['double_avg']:.4f} "
                     f"multi ρ {res.get('multi_avg', float('nan')):.4f} "
                     f"(pool s {res['single_pooled']:.4f} d {res['double_pooled']:.4f} "
                     f"m {res.get('multi_pooled', float('nan')):.4f})")
            if score > best:
                best = score; best_ep = ep
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "centers": centers, "bin_scheme": a.bin_scheme,
                            "dist_lo": a.dist_lo, "dist_hi": a.dist_hi,
                            "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
                line += "  *BEST*"
        if a.save_epoch_ckpts:
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "centers": centers, "bin_scheme": a.bin_scheme, "dist_lo": a.dist_lo,
                        "dist_hi": a.dist_hi, "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec)
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        if best_ep >= 0 and (ep - best_ep) >= a.patience:
            print(f"[dblmut] early stop at ep{ep} (best ep{best_ep})", flush=True); break

    print(f"[dblmut] done. best selection-ρ {best:.4f} @ ep{best_ep} "
          f"({'multi' if a.use_multi else 'double'}-centric) -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
