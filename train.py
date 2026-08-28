#!/usr/bin/env python3
"""Train the EGNN residue-wise ddG-class model.

Training labels = continuous FoldX (and pseudo-label) ΔΔG; loss is selected by
train.loss (default Huber regression for label_mode=reg; masked_emd/focal for the
class modes). Model selection / early stopping = DMS-val select_metric
(eval_dms.evaluate); configs/default.yaml uses spearman. Best checkpoint ->
runs/<run>/best.pt.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G \
    pixi run python train.py --config configs/default.yaml --run-name v1 --set train.epochs=60
  # tiny overfit sanity:
  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 4 --mem=16G \
    pixi run python train.py --config configs/default.yaml --run-name overfit \
    --set train.max_graphs=20 --set train.epochs=50
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Sampler

import config as C
from dataset import (GraphDataset, build_dms_val_items, class_counts, collate,
                     mode_mask, to_device)
from egnn import (build_model, masked_emd_loss, masked_focal_loss, masked_huber_loss,
                  masked_distribution_ce_loss, masked_distribution_ce_soft,
                  masked_distribution_emd_loss,
                  expected_ddg_from_logits, masked_sgn_nll_loss,
                  listwise_ranking_loss, listnet_ranking_loss, listnet_ranking_loss_per_complex,
                  masked_stab_rank_loss, masked_within_complex_rank_loss,
                  within_position_pair_loss)
from egnn.losses import (inverse_freq_alpha, effective_number_alpha,
                         soft_bin_target, masked_distribution_ce_target)
from eval_dms import evaluate, load_dms_labels, print_metrics
from metalearn import (BalancedCellSampler, StabBalancedSampler, MetaWeightNet,
                       mwnet_step, reweight_step, ieg_step)
from metaval_refshift import RefShiftSampler, TrainRefShiftSampler, load_or_build_spec

GRAD_CLIP_NORM = 5.0   # max grad-norm for clip_grad_norm_, shared by every optimizer-step path


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


class ClusterEpochSampler(Sampler):
    """CDR-90% cluster epoch sampling: each __iter__ (== each epoch) draws ONE random
    member index per cluster, then shuffles them. Re-randomized per epoch via set_epoch
    so over-represented antibody families contribute exactly one graph per epoch (and
    rotate members across epochs). clusters: list[list[int]] of dataset indices."""

    def __init__(self, clusters: list[list[int]], seed: int = 0):
        self.clusters = clusters
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def __len__(self) -> int:
        return len(self.clusters)

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch)
        idx = [int(rng.choice(m)) for m in self.clusters]
        rng.shuffle(idx)
        return iter(idx)


def stab_subsample_mask(y, mask, batch, target_p: float, thresh: float, rng) -> "torch.Tensor":
    """Per-COMPLEX stab subsampling. Within each graph (batch id), keep ALL strongly-stabilizing
    labeled cells (y < thresh); if their fraction of the graph's labeled cells is below target_p,
    randomly DROP (mask out) non-stab labeled cells until stab cells reach target_p. If a graph is
    already at/above target_p (or has 0 stab / 0 non-stab cells) it is left untouched. y,mask are
    [N,20]; batch is [N]; rng is a numpy Generator (re-seeded per epoch -> different drop each epoch).
    Returns a new mask (same shape/dtype); cells with mask>0 are the retained labels."""
    m = mask.bool()
    node_idx, aa_idx = torch.nonzero(m, as_tuple=True)
    if node_idx.numel() == 0:
        return mask
    ni = node_idx.detach().cpu().numpy()
    ai = aa_idx.detach().cpu().numpy()
    yv = y[node_idx, aa_idx].detach().cpu().numpy()
    g = batch.detach().cpu().numpy()[ni]                 # graph id per labeled cell
    is_stab = yv < thresh
    drop_n, drop_a = [], []
    for gid in np.unique(g):
        sel = g == gid
        S = int(is_stab[sel].sum()); Nn = int(sel.sum()) - S
        if S == 0 or Nn == 0:
            continue
        if S / (S + Nn) >= target_p:                     # already enriched enough
            continue
        keep_nonstab = int(np.floor(S * (1.0 - target_p) / target_p))
        if keep_nonstab >= Nn:
            continue
        nonstab_pos = np.where(sel & (~is_stab))[0]      # positions into the labeled-cell arrays
        drop = rng.choice(nonstab_pos, size=Nn - keep_nonstab, replace=False)
        drop_n.append(ni[drop]); drop_a.append(ai[drop])
    if not drop_n:
        return mask
    new_m = m.clone()
    dn = torch.from_numpy(np.concatenate(drop_n)).to(new_m.device)
    da = torch.from_numpy(np.concatenate(drop_a)).to(new_m.device)
    new_m[dn, da] = False
    return new_m.to(mask.dtype)


@torch.no_grad()
def foldx_metrics(model, loader, device, mode: str = "all", reg: bool = False,
                  dist: tuple | None = None) -> dict:
    """Train-set metrics on FoldX masked labels (sanity / overfit check). reg=True: the
    head is regression [N,20,1] -> report train Spearman/MAE of predicted vs FoldX ΔΔG
    (both slots 'acc'/'macro_f1' hold the Spearman so the standard log line stays valid).
    dist=(lo,hi): distribution mode -- reduce [N,20,d] logits to expected ΔΔG, then report
    Spearman/MAE exactly like reg (the continuous target b['y'] stays continuous)."""
    model.eval()
    reg = reg or (dist is not None)                    # distribution -> continuous compare path
    yt, yp = [], []
    for batch in loader:
        b = to_device(batch, device)
        out = model(b)
        if dist is not None:
            out = expected_ddg_from_logits(out, dist[0], dist[1],       # [N,20,d] -> [N,20]
                                           centers=(dist[2] if len(dist) > 2 else None))
        m = mode_mask(b["mask"], mode).bool()          # [N,20]
        if m.any():
            if reg:
                yp.append(out.reshape(out.shape[0], out.shape[1])[m].cpu().numpy())  # pred ΔΔG
            else:
                yp.append(out[m].argmax(-1).cpu().numpy())   # [M,C] -> [M]
            yt.append(b["y"][m].cpu().numpy())
    if not yt:
        return {"acc": 0.0, "macro_f1": 0.0}
    yt = np.concatenate(yt); yp = np.concatenate(yp)
    if reg:
        from scipy.stats import spearmanr
        rho = (float(spearmanr(yp, yt).correlation)
               if len(yp) > 2 and yp.std() > 0 else 0.0)
        rho = rho if rho == rho else 0.0                # NaN-safe
        return {"acc": rho, "macro_f1": rho, "spearman": rho,
                "mae": float(np.abs(yp - yt).mean())}
    return {"acc": float((yt == yp).mean()),
            "macro_f1": float(f1_score(yt, yp, labels=[0, 1, 2],
                                       average="macro", zero_division=0))}


def group_kfold_by_cluster(cid2cluster: dict[str, str], k: int) -> dict[str, int]:
    """Assign each cid to a fold 0..k-1 so that all cids sharing an antigen cluster land
    in the SAME fold (antigen-disjoint folds: an antigen never spans val/test). Clusters
    are greedily packed into the currently-smallest fold (largest clusters first) for
    roughly balanced fold sizes. Deterministic given (cid2cluster, k)."""
    clusters: dict[str, list[str]] = {}
    for cid, cl in cid2cluster.items():
        clusters.setdefault(cl, []).append(cid)
    fold_sizes = [0] * k
    out: dict[str, int] = {}
    for cl in sorted(clusters, key=lambda c: (-len(clusters[c]), c)):
        f = min(range(k), key=lambda i: (fold_sizes[i], i))    # smallest fold (ties by index)
        for cid in clusters[cl]:
            out[cid] = f
        fold_sizes[f] += len(clusters[cl])
    return out


def _keep_dms_clusters(cids: list[str], dac: dict[str, str], keep_csv: str,
                       holdout_cids: list[str], where: str) -> list[str]:
    """EXPERIMENTAL-DMS data-size ablation (train.dms_keep_clusters): shrink a list of DMS cids to
    the antigen clusters named in `keep_csv`. Called at BOTH sites that consume real DMS ddG -- the
    train_source=dms finetune set and the L2RW meta-val probe -- so ONE knob shrinks either recipe
    identically and the two are comparable arm-for-arm.

    Fails loud on an unknown cluster id, on a cluster that belongs to THIS fold's held-out set (that
    would be a leak), and on an empty result. A silently-ignored knob is the dangerous failure here:
    it produces a FULL-data run filed under an ablation name, and exits 0."""
    keep = [s for s in keep_csv.split(",") if s]
    if not keep:
        raise ValueError("train.dms_keep_clusters is set but parses to an empty list")
    unknown = sorted({c for c in keep if c not in set(dac.values())})
    if unknown:
        raise ValueError(f"train.dms_keep_clusters: unknown antigen cluster(s) {unknown} -- not a "
                         f"value of {C.DMS_ANTIGEN_CLUSTER_JSON}")
    held = {dac[c] for c in holdout_cids if c in dac}
    leaked = sorted(set(keep) & held)
    if leaked:
        raise ValueError(f"train.dms_keep_clusters: cluster(s) {leaked} are HELD-OUT for this fold "
                         f"-- keeping them would leak the test set")
    out = [c for c in cids if dac.get(c) in set(keep)]
    if not out:
        raise ValueError(f"train.dms_keep_clusters left an EMPTY {where} set ({len(keep)} clusters "
                         f"kept, none of them among the {len(cids)} candidates)")
    print(f"[train] DMS CLUSTER ABLATION ({where}): keep {len(keep)} clusters -> "
          f"{len(out)}/{len(cids)} complexes: {sorted(out)}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# Graph-level dG head = scalar score trained by margin ranking on cross-cluster pairs.
# Pairs are formed between (ab,ag) groups (one representative per group per epoch) that
# differ by >= dg_pair_min_fold in affinity; the score is learned to INCREASE with the
# value (FoldX dG for train, log10 Kd for val), so it aligns with weaker binding.
# --------------------------------------------------------------------------- #
def _split_half_pairs(reps: dict, value: dict, min_gap: float):
    """One matching pass over current reps {group: cid}: sort by value, pair group k with
    group k+h (h=n//2). Keep a pair only if |Δvalue| >= min_gap. Returns (pairs, matched)
    where pairs are (cidA, cidB) and matched is the set of groups used."""
    order = sorted(reps, key=lambda g: value[reps[g]])
    n = len(order); h = n // 2
    pairs, matched = [], set()
    for k in range(h):
        ga, gb = order[k], order[k + h]
        if abs(value[reps[ga]] - value[reps[gb]]) >= min_gap:
            pairs.append((reps[ga], reps[gb]))
            matched.add(ga); matched.add(gb)
    return pairs, matched


def match_pairs(group_cids: dict, value: dict, min_gap: float, rounds: int, rng,
                group_ag: dict | None = None):
    """Build INTER-cluster ranking pairs so each (ab,ag) group appears ~once: pick one
    random rep per group, match (split-half, >= min_gap), then RE-DRAW reps for the
    still-unmatched groups and retry, up to `rounds` times. Leftover groups are dropped.
    If `group_ag` (group -> antigen cluster) is given, same-antigen pairs are dropped so
    inter is strictly cross-antigen (disjoint from the intra pass)."""
    pairs, remaining = [], list(group_cids)
    for _ in range(max(rounds, 1)):
        if len(remaining) < 2:
            break
        reps = {g: group_cids[g][int(rng.integers(len(group_cids[g])))] for g in remaining}
        pr, matched = _split_half_pairs(reps, value, min_gap)
        if not pr:
            break
        if group_ag is not None:
            cid2g = {reps[g]: g for g in remaining}
            pr = [(a, b) for a, b in pr if group_ag[cid2g[a]] != group_ag[cid2g[b]]]
        pairs += pr
        remaining = [g for g in remaining if g not in matched]
    return pairs


def match_intra_pairs(group_cids: dict, group_ag: dict, value: dict, min_gap: float,
                      cap_k: int, rng):
    """Build INTRA-antigen-cluster ranking pairs: within each antigen cluster, pick one
    rep per (ab,ag) group (so different antibodies vs the same antigen), enumerate rep
    pairs >= min_gap apart, and sample up to `cap_k` of them. K=10 gives ~1:1 with the
    inter pairs on the FoldX-dG train set."""
    if cap_k <= 0:
        return []
    by_ag: dict = {}
    for g in group_cids:
        by_ag.setdefault(group_ag[g], []).append(g)
    pairs = []
    for ag, gs in by_ag.items():
        if len(gs) < 2:
            continue
        reps = {g: group_cids[g][int(rng.integers(len(group_cids[g])))] for g in gs}
        cand = [(reps[gs[i]], reps[gs[j]])
                for i in range(len(gs)) for j in range(i + 1, len(gs))
                if abs(value[reps[gs[i]]] - value[reps[gs[j]]]) >= min_gap]
        if not cand:
            continue
        if len(cand) > cap_k:
            cand = [cand[k] for k in rng.choice(len(cand), cap_k, replace=False)]
        pairs += cand
    return pairs


@torch.no_grad()
def score_complexes(model, cids, device, batch_size, with_atoms, with_esm) -> dict:
    """Per-graph scalar dG score for each cid (model in eval mode)."""
    model.eval()
    ds = GraphDataset(cids, with_atoms=with_atoms, with_esm=with_esm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    out = {}
    for batch in loader:
        b = to_device(batch, device)
        _, s = model(b, return_dg=True)                  # [B]
        for c, v in zip(b["cids"], s.cpu().numpy()):
            out[c] = float(v)
    return out


@torch.no_grad()
def dg_rank_eval(model, groups, value, device, rng, *, min_gap, rounds,
                 batch_size, with_atoms, with_esm):
    """Spearman(score, value) over one rep per (ab,ag) group + pairwise ranking accuracy
    on the matched cross-cluster pairs. `value` maps cid -> affinity value (log10 Kd).
    Scores ALL complexes in `groups` so any rep that match_pairs re-draws is covered."""
    if len(groups) < 3:
        return {"spearman": float("nan"), "rank_acc": float("nan"), "n": len(groups), "n_pairs": 0}
    all_cids = sorted({c for cids in groups.values() for c in cids})
    scores = score_complexes(model, all_cids, device, batch_size, with_atoms, with_esm)
    reps = {g: cids[int(rng.integers(len(cids)))] for g, cids in groups.items()}
    xs = [value[reps[g]] for g in reps]
    ys = [scores[reps[g]] for g in reps]
    sr = float(spearmanr(xs, ys).correlation)
    group_ag = {g: g[1] for g in groups}

    def acc(pairs):
        return (sum(1 for a, b in pairs if (scores[a] - scores[b]) * (value[a] - value[b]) > 0)
                / len(pairs)) if pairs else float("nan")

    inter = match_pairs(groups, value, min_gap, rounds, rng, group_ag=group_ag)
    intra = match_intra_pairs(groups, group_ag, value, min_gap, 10 ** 9, rng)  # all intra pairs
    return {"spearman": sr, "rank_acc": acc(inter), "rank_acc_intra": acc(intra),
            "n": len(reps), "n_pairs": len(inter), "n_pairs_intra": len(intra)}


def dg_ranking_pass(model, pairs, value, device, opt, *, margin, batch_pairs,
                    with_atoms, with_esm, epoch, weight=1.0):
    """One epoch of margin-ranking on `pairs` (list of (cidA, cidB)). Target sign = the
    order of `value` (score should increase with value). Updates the shared model in place.
    Returns mean loss. Fail-fast on non-finite loss (matching the ddG pass)."""
    if not pairs:
        return 0.0
    mrl = nn.MarginRankingLoss(margin=margin)
    model.train()
    tot, nb = 0.0, 0
    for i in range(0, len(pairs), batch_pairs):
        chunk = pairs[i:i + batch_pairs]
        cids = [c for pr in chunk for c in pr]               # 2P graphs (A0,B0,A1,B1,...)
        graphs = [torch.load(C.GRAPH_CACHE / f"{c}.pt", map_location="cpu",
                             weights_only=False) for c in cids]
        if with_atoms or with_esm:
            from dataset import attach_atoms, attach_esm
            for g in graphs:
                if with_atoms:
                    attach_atoms(g, g["cid"], dms=False, required=True)
                if with_esm:
                    attach_esm(g, g["cid"], dms=False, required=True)
        b = to_device(collate(graphs), device)
        _, s = model(b, return_dg=True)                      # [2P]
        ai = torch.arange(0, 2 * len(chunk), 2, device=device)
        bi = ai + 1
        y = torch.tensor([1.0 if value[a] > value[bb] else -1.0 for a, bb in chunk],
                         device=device)
        loss = weight * mrl(s[ai], s[bi], y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite dG ranking loss ({float(loss)}) at epoch "
                               f"{epoch}; aborting (pair cids: {chunk[:4]})")
        opt.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        opt.step()
        tot += float(loss.detach()); nb += 1
    return tot / max(nb, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="override config, e.g. --set train.epochs=80 --set data.mutation_mode=all")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    device = a.device
    mode = cfg.data.mutation_mode
    C.ensure_dirs()
    set_seed(cfg.train.seed)

    # Unique run directory: runs/<run_name>_<timestamp>/ -- every artifact (config,
    # train.log, best.pt, history.json) is saved here so runs never overwrite.
    run_id = (f"{a.run_name}_{time.strftime('%Y%m%d_%H%M%S')}" if a.run_name
              else time.strftime("run_%Y%m%d_%H%M%S"))
    run_dir = C.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    class _Tee:                       # mirror console output into run_dir/train.log
        def __init__(self, *streams):
            self.streams = streams
        def write(self, s):
            for st in self.streams:
                st.write(s)
        def flush(self):
            for st in self.streams:
                st.flush()
    _logf = open(run_dir / "train.log", "a", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, _logf)
    sys.stderr = _Tee(sys.__stderr__, _logf)
    cfg_dict = C.config_to_dict(cfg)
    # Which GRAPH GENERATION this run was trained on (env MLGRAPH_NS; see config.py). It is not a
    # config field -- it selects the cache directories at import time -- so record it explicitly:
    # a checkpoint is only meaningful on the generation it saw, and the init_ckpt check below
    # refuses to warm-start across generations.
    cfg_dict["graph_ns"] = C.GRAPH_NS
    (run_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    print(f"[train] run dir: {run_dir}  | mutation_mode={mode} | "
          f"graph_ns={C.GRAPH_NS or '(base)'} | graphs={C.GRAPH_CACHE}", flush=True)

    split = json.loads(C.SPLIT_JSON.read_text())
    # TRAIN source: "foldx" (default, FoldX graphs from split.json) or "skempi"
    # (fine-tune on SKEMPI v2 graphs from SKEMPI_MANIFEST). val/eval is ALWAYS DMS.
    train_source = cfg.data.train_source
    label_mode = cfg.data.label_mode            # {"ord3","ord3dms","reg","distribution"}
    dms_thresh_mode = label_mode == "ord3dms"    # 3-class, DMS labels at DMS cutoffs (0/1)
    reg_mode = label_mode == "reg"               # CONTINUOUS-ΔΔG regression (Huber)
    distribution_mode = label_mode == "distribution"  # ΔΔG DISTRIBUTION over n_classes bins (CE)
    # continuous-ΔΔG target modes share the reg data path (graphs_reg + REG_DMS_LABELS_JSON);
    # distribution bins that continuous ΔΔG in the loss, reg uses it directly (Huber).
    cont_mode = reg_mode or distribution_mode
    # distribution mode: bin layout (uniform or a non-uniform equal-frequency scheme, data.bin_scheme).
    # dist_edges = None -> uniform floor-binning in the loss; else a d+1 edge list (bucketize path).
    # dist_centers = per-bin ΔΔG representative (midpoint for uniform; per-bin data MEAN for nu*), used
    # to reduce (N,20,d) logits -> expected ΔΔG at eval AND as the ΔΔG metric for the EMD loss.
    dist_edges, dist_centers = (C.dist_bins(cfg.data.bin_scheme, cfg.data.dist_lo, cfg.data.dist_hi,
                                            cfg.model.n_classes) if distribution_mode else (None, None))
    # eval reduce carries centers as a 3rd element so non-uniform bins map to the right ΔΔG.
    dist_lh = (cfg.data.dist_lo, cfg.data.dist_hi, dist_centers) if distribution_mode else None
    use_sgn = bool(cfg.train.use_sgn)            # SGN robust regression (heteroscedastic NLL + EMA correction)
    subsample_frac = float(cfg.train.stab_subsample_frac)   # per-complex stab subsampling target (0 = off)
    subsample_on = subsample_frac > 0.0
    if subsample_on and not cont_mode:
        raise ValueError("train.stab_subsample_frac>0 requires a continuous-ΔΔG label_mode (reg or distribution)")
    if subsample_on:
        print(f"[train] STAB-SUBSAMPLE ON: per-complex keep ΔΔG<{cfg.train.stab_subsample_thresh} cells, "
              f"randomly drop non-stab labels to reach >={subsample_frac:.0%} stab (reseed each epoch)",
              flush=True)
    # per-complex ranking loss -- needs the continuous ΔΔG (reg/distribution). Two modes:
    #   ranking_main_ratio>0  -> ranking is the MAIN loss (ListNet), distribution_ce is a
    #                            dynamically-scaled auxiliary (value ratio ranking:CE = ratio:1).
    #   else ranking_loss_weight>0 -> the OLD additive auxiliary (weighted, added to the mean loss).
    ranking_ce_free = bool(cfg.train.ranking_ce_free)
    ranking_main_on = float(cfg.train.ranking_main_ratio) > 0.0 or ranking_ce_free
    ranking_on = float(cfg.train.ranking_loss_weight) > 0.0 or ranking_main_on
    if ranking_on and not cont_mode:
        raise ValueError("ranking loss requires a continuous-ΔΔG label_mode (reg or distribution)")
    if ranking_main_on:
        # ListNet is the MAIN objective. Two flavours: ranking_ce_free (ListNet alone) or
        # ranking_main_ratio>0 (ListNet MAIN + distribution_ce AUX at dynamic value ratio). Both run
        # in the standard step AND under L2RW metalearn (per-complex ListNet base + ListNet DMS meta-val;
        # the CE aux, when present, is added AFTER reweighting and dynamically rescaled to the ratio).
        if cfg.train.ranking_loss_type != "listnet":
            raise ValueError("ranking-main (ranking_ce_free / ranking_main_ratio>0) requires "
                             "train.ranking_loss_type=listnet")
        if cfg.model.use_sgn_head or cfg.model.use_dg_head:
            raise ValueError("ranking-main is incompatible with sgn_head / dg_head")
        if cfg.train.use_metalearn and cfg.train.meta_method != "l2rw":
            raise ValueError("ranking-main + metalearn is wired for L2RW only (meta_method=l2rw)")
        if not ranking_ce_free and (not distribution_mode or cfg.train.loss != "distribution_ce"):
            raise ValueError("ranking_main_ratio>0 (ListNet + CE aux) needs the distribution head "
                             "(label_mode=distribution, loss=distribution_ce)")
    # reduce the head output to a scalar predicted ΔΔG [N,T]: distribution -> expected value over bins,
    # reg -> the single regression channel. (Built once; used by the per-step ranking terms below.)
    if ranking_on:
        if distribution_mode:
            _lo, _hi, _cen = cfg.data.dist_lo, cfg.data.dist_hi, dist_centers
            pred_ddg_fn = lambda logits: expected_ddg_from_logits(logits, _lo, _hi, centers=_cen)
        else:  # reg
            pred_ddg_fn = lambda logits: logits.reshape(logits.shape[0], cfg.model.n_targets)
        # ListNet closures (built once): mean over complexes (standard step / meta-val) and the
        # per-complex vector [B] (the L2RW reweighting base). tau/min_list from config.
        _tp, _tt, _ml = (cfg.train.listnet_tau_pred, cfg.train.listnet_tau_true,
                         cfg.train.ranking_min_list)
        listnet_mean_fn = lambda logits, bb, m: listnet_ranking_loss(
            pred_ddg_fn(logits), bb["y"], m, bb["batch"], tau_pred=_tp, tau_true=_tt, min_list=_ml)
        listnet_base_fn = lambda logits, bb, m: listnet_ranking_loss_per_complex(
            pred_ddg_fn(logits), bb["y"], m, bb["batch"], len(bb["cids"]),
            tau_pred=_tp, tau_true=_tt, min_list=_ml)
        if ranking_ce_free:
            _mldesc = ("ON (L2RW: per-complex ListNet base + ListNet DMS meta-val)"
                       if cfg.train.use_metalearn else "off (mean ListNet)")
            print(f"[train] RANKING-ONLY (ListNet full-list, NO CE; tau_pred={_tp}, tau_true={_tt}, "
                  f"min_list={_ml}); metalearn={_mldesc}", flush=True)
        elif ranking_main_on:
            _mldesc = ("ON (L2RW: per-complex ListNet base + ListNet DMS meta-val; CE aux added "
                       "after reweighting)" if cfg.train.use_metalearn else "off")
            print(f"[train] RANKING IS MAIN (ListNet full-list, tau_pred={_tp}, tau_true={_tt}, "
                  f"min_list={_ml}) + distribution_ce AUX at dynamic value ratio "
                  f"ListNet:CE = {cfg.train.ranking_main_ratio}:1; metalearn={_mldesc}", flush=True)
        else:
            print(f"[train] AUX RANKING LOSS ON (ListMLE, weight={cfg.train.ranking_loss_weight}): per-complex "
                  f"{cfg.train.ranking_n_lists} lists/step, anchor ΔΔG<{cfg.train.ranking_anchor_thresh} "
                  f"(fallback <{cfg.train.ranking_anchor_fallback}), gap>={cfg.train.ranking_gap}, "
                  f"size<={cfg.train.ranking_list_size} (min {cfg.train.ranking_min_list})", flush=True)
    # STAB-TAIL ranking aux (masked_stab_rank_loss): EF-focused margin term, distribution mode only.
    stab_rank_on = float(cfg.train.stab_rank_weight) > 0.0
    if stab_rank_on:
        if not (distribution_mode and dist_centers is not None):
            raise ValueError("train.stab_rank_weight>0 requires the distribution head "
                             "(label_mode=distribution) with bin centers")
        print(f"[train] STAB-TAIL RANK LOSS ON (weight={cfg.train.stab_rank_weight}, "
              f"thresh={cfg.train.stab_rank_thresh}, margin={cfg.train.stab_rank_margin}, "
              f"neg_cap={cfg.train.stab_rank_neg_cap}): per-complex pairwise margin pushing true "
              f"stabilizers' P[ΔΔG<{cfg.train.stab_rank_thresh}] above hard negatives", flush=True)
    # WITHIN-POSITION pairwise-difference aux (within_position_pair_loss): teaches the 20-AA ordering at
    # each residue on the dense FoldX saturation grid (= the eval metric). distribution mode only.
    wpp_on = float(cfg.train.wpp_weight) > 0.0
    if wpp_on:
        if not (distribution_mode and dist_centers is not None):
            raise ValueError("train.wpp_weight>0 requires the distribution head (label_mode=distribution)")
        print(f"[train] WITHIN-POSITION PAIR LOSS ON (weight={cfg.train.wpp_weight}, "
              f"beta={cfg.train.wpp_beta}): Huber on predicted-vs-FoldX E[ΔΔG] differences between "
              f"measured AAs at each residue (dense saturation within-position ranking)", flush=True)
    # DDGSRC within-complex ranking (ranking-kind DB single cells; train_source in {dms+ddgsrc, ddgsrc}).
    ddgsrc_rank_on = (train_source in ("dms+ddgsrc", "ddgsrc") and float(cfg.train.ddgsrc_rank_weight) > 0.0)
    if ddgsrc_rank_on:
        if not (distribution_mode and dist_centers is not None):
            raise ValueError("train_source=dms+ddgsrc/ddgsrc ranking needs the distribution head "
                             "(label_mode=distribution) with bin centers")
        _dsl, _dsh, _dsc = cfg.data.dist_lo, cfg.data.dist_hi, dist_centers
        ddgsrc_pred_ddg_fn = lambda logits: expected_ddg_from_logits(logits, _dsl, _dsh, centers=_dsc)
        print(f"[train] DDGSRC WITHIN-COMPLEX RANK LOSS ON (weight={cfg.train.ddgsrc_rank_weight}, "
              f"tau={cfg.train.ddgsrc_rank_tau}, gap={cfg.train.ddgsrc_rank_gap}, "
              f"min_var={cfg.train.ddgsrc_rank_min_variants}): ranking-kind DB cells", flush=True)
    if dms_thresh_mode and cfg.model.n_classes != 3:
        raise ValueError("data.label_mode=ord3dms requires model.n_classes=3")
    if reg_mode and (cfg.model.n_classes != 1 or cfg.train.loss != "huber"):
        raise ValueError("data.label_mode=reg requires model.n_classes=1 and train.loss=huber")
    if distribution_mode and (cfg.model.n_classes < 2
                              or cfg.train.loss not in ("distribution_ce", "distribution_emd")):
        raise ValueError("data.label_mode=distribution requires model.n_classes>=2 (= #bins) "
                         "and train.loss in {distribution_ce, distribution_emd}")
    if cfg.model.use_mpnn and not (distribution_mode and cfg.model.use_esm):
        raise ValueError("model.use_mpnn requires data.label_mode=distribution and model.use_esm=true "
                         "(MPNNDist = pretrained ProteinMPNN encoder + ESM2 fusion -> distribution head)")
    if cont_mode and cfg.train.meta_val_source not in ("dms", "skempi", "dms+skempi"):
        raise ValueError(f"data.label_mode={label_mode} is only wired for meta_val_source in "
                         "{dms, skempi, dms+skempi} (the SKEMPI meta-val pools now carry continuous ΔΔG)")
    if dms_thresh_mode and train_source in ("skempi", "dms"):
        raise ValueError(f"data.label_mode={label_mode} is only wired for train_source=foldx")
    if cont_mode and train_source == "skempi" and not C.SKEMPI_REG_GRAPH_CACHE.exists():
        raise FileNotFoundError(f"cont label_mode + train_source=skempi needs the continuous leak-free "
                                f"SKEMPI cache {C.SKEMPI_REG_GRAPH_CACHE} (run data_prep.build_skempi_reg_labels)")
    if cont_mode and train_source == "dms" and not C.DMS_REG_GRAPH_CACHE.exists():
        raise FileNotFoundError(f"cont label_mode + train_source=dms needs the DMS continuous cache "
                                f"{C.DMS_REG_GRAPH_CACHE} (run data_prep.build_dms_reg_labels)")
    if train_source == "dms" and cfg.train.cv_folds <= 0:
        raise ValueError("train_source=dms requires cv_folds>0 (DMS finetune is leak-free OOF only)")
    if cfg.train.dms_keep_clusters:                # EXPERIMENTAL-DMS data-size ablation
        if cfg.train.cv_folds <= 0:
            raise ValueError("train.dms_keep_clusters requires cv_folds>0 -- the held-out clusters "
                             "it must refuse to keep only exist under antigen-cluster CV")
        if train_source not in ("foldx", "dms"):
            raise NotImplementedError(
                f"train.dms_keep_clusters is wired for train_source in {{foldx, dms}} only (the "
                f"L2RW meta-val probe and the DMS finetune set); got {train_source!r}, whose DMS "
                f"subset is built in its own branch -- the knob would shrink only part of the "
                f"experimental data and the run would still exit 0")
    if use_sgn and not (reg_mode and cfg.model.use_sgn_head and not cfg.train.use_metalearn):
        raise ValueError("train.use_sgn requires data.label_mode=reg + model.use_sgn_head=true + "
                         "train.use_metalearn=false (SGN and L2RW reweighting are mutually exclusive)")
    if cfg.train.use_metalearn and cfg.train.meta_method == "ieg" and not (
            distribution_mode and cfg.train.loss == "distribution_ce"):
        raise ValueError("meta_method=ieg (IEG re-weight+re-label) requires the distribution head "
                         "(data.label_mode=distribution, train.loss=distribution_ce)")
    # ord3dms REUSES the ord3 FoldX train cache (GRAPH_CACHE, kept at -0.85/0.85); only the
    # DMS val labels are re-binned at the DMS scale. reg uses the precomputed
    # continuous-ΔΔG FoldX cache (graphs_reg) so loading is as cheap as the class caches.
    # reg label source: foldx -> graphs_reg (FoldX ΔΔG, default); baddg -> graphs_baddg
    # (BA-DDG pseudo-label ΔΔG, identical nodes/mask). Controlled FoldX-vs-BA-DDG label swap.
    label_source = getattr(cfg.data, "label_source", "foldx")
    if label_source not in ("foldx", "foldx+gp") and not cont_mode:
        raise ValueError(f"data.label_source={label_source} requires a continuous-ΔΔG "
                         f"label_mode (reg or distribution)")
    if label_source == "modelpred_self":
        # leak-free self-distillation: fold_n trains on best-model fold_n's OWN labels
        reg_cache = C.modelpred_self_cache(cfg.train.cv_fold)
    elif label_source == "selfdistill":
        # leak-free SELF-DISTILLATION from the CURRENT DEFAULT (l2rwsr_l3): fold_n trains on the
        # default fold_n's OWN expected-ΔΔG over the FoldX cells (graphs_selfdistill_f{cv_fold}),
        # REPLACING the FoldX labels entirely. fold_n's teacher never saw fold_n's held-out DMS, so
        # OOF on fold_n stays leak-free. Combined with L2RW meta (meta_val_source=dms) as usual.
        reg_cache = C.selfdistill_self_cache(cfg.train.cv_fold)
        if not reg_cache.exists():
            raise FileNotFoundError(
                f"label_source=selfdistill needs {reg_cache} (run "
                f"data_prep/build_selfdistill_labels.py --fold {cfg.train.cv_fold}) -- it is PER-FOLD")
    elif label_source in ("mean", "gls"):
        # Stage-0 teacher-CONSENSUS (build_teacher_consensus.py): the 4 teachers scale-aligned and
        # combined per cell into ONE target (mean=equal / gls=reliability-weighted). Per-fold (P1pred
        # is per-fold) so leak-free like p1pred_self. Single cache, NO per-epoch mixing.
        reg_cache = C.consensus_cache(label_source, cfg.train.cv_fold)
        if not reg_cache.exists():
            raise FileNotFoundError(f"label_source={label_source} needs {reg_cache} "
                                    f"(run data_prep/build_teacher_consensus.py --folds {cfg.train.cv_fold})")
    else:
        reg_cache = {"baddg": C.BADDG_GRAPH_CACHE, "promptddg": C.PROMPTDDG_GRAPH_CACHE,
                     "modelpred": C.MODELPRED_GRAPH_CACHE}.get(
            label_source, C.REG_GRAPH_CACHE)
    # DIAGNOSTIC density control: swap the FoldX train graphs for a mask-SPARSIFIED copy (same nodes/y,
    # fewer supervised cells) to test whether the ddgsrc<FoldX gap is caused by coverage DENSITY.
    _fx_override = getattr(cfg.data, "foldx_cache_override", "")
    if _fx_override and label_source == "foldx" and cont_mode:
        from pathlib import Path as _Path
        reg_cache = _Path(_fx_override)
        if not reg_cache.exists():
            raise FileNotFoundError(f"data.foldx_cache_override={reg_cache} does not exist "
                                    "(run data_prep/build_foldx_sparsified.py)")
        print(f"[train] FoldX cache OVERRIDE (density diagnostic): {reg_cache}", flush=True)
    train_cache_dir = reg_cache if cont_mode else C.GRAPH_CACHE
    if cont_mode:
        print(f"[train] {label_mode} TRAIN label source = {label_source} ({train_cache_dir})",
              flush=True)
    cache_map = esm_source_map = src_route_map = None  # set for foldx+gp / dms+ddgsrc unions (else None)
    if train_source == "skempi":
        if cont_mode:
            # continuous-ΔΔG, DMS-leak-free SKEMPI train set (graphs_reg cache + metaval manifest)
            manifest = C.SKEMPI_METAVAL_MANIFEST
            train_cache_dir = C.SKEMPI_REG_GRAPH_CACHE
        else:
            manifest = C.SKEMPI_MANIFEST
            train_cache_dir = C.SKEMPI_GRAPH_CACHE
        train_cids = [ln.strip() for ln in manifest.read_text().splitlines() if ln.strip()]
        print(f"[train] TRAIN source = SKEMPI v2 ({'leak-free continuous' if cont_mode else 'all class'}): "
              f"{len(train_cids)} complexes from {manifest}", flush=True)
    elif train_source == "dms":
        # DMS finetune under antigen-cluster CV: TRAIN on the non-held-out folds; the held-out
        # fold (cv_fold) is set aside for selection+eval (select_on=test). Deterministic group_kfold
        # over the SAME (cid -> antigen-cluster) map as the val-side CV -> identical fold assignment.
        all_dms = sorted(p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt"))
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        train_cids = [c for c in all_dms if folds[c] != kf]
        if cfg.train.dms_keep_clusters:            # data-size ablation: shrink the FT TRAIN set
            train_cids = _keep_dms_clusters(train_cids, _dac, cfg.train.dms_keep_clusters,
                                            [c for c in all_dms if folds[c] == kf], "dms-train")
        train_cache_dir = C.DMS_REG_GRAPH_CACHE
        print(f"[train] TRAIN source = DMS finetune (CV {cfg.train.cv_folds}-fold, held-out fold {kf} "
              f"excluded): {len(train_cids)} train complexes from {train_cache_dir}", flush=True)
    elif train_source == "dms+skempi":
        # Phase-I DIRECT supervision on REAL ΔΔG: in-fold DMS (antigen-cluster CV, held-out fold
        # EXCLUDED -> leak-free) UNION the leak-free SKEMPI pool (already DMS-40%-clustered out, so it
        # never leaks into ANY held-out DMS fold). Each cid routes to its OWN continuous-ΔΔG graph
        # cache + ESM source via cache_map/esm_source_map (same mechanism as label_source=foldx+gp).
        if not cont_mode:
            raise ValueError("train_source=dms+skempi requires a continuous-ΔΔG label_mode "
                             "(distribution or reg)")
        if cfg.train.cv_folds <= 0:
            raise ValueError("train_source=dms+skempi requires cv_folds>0 (DMS is leak-free OOF only)")
        if not (C.DMS_REG_GRAPH_CACHE.exists() and C.SKEMPI_REG_GRAPH_CACHE.exists()):
            raise FileNotFoundError("train_source=dms+skempi needs BOTH continuous-ΔΔG caches "
                                    f"{C.DMS_REG_GRAPH_CACHE} (build_dms_reg_labels) and "
                                    f"{C.SKEMPI_REG_GRAPH_CACHE} (build_skempi_reg_labels)")
        from itertools import zip_longest
        all_dms = sorted(p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt"))
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        dms_train_cids = [c for c in all_dms if folds[c] != kf]
        # leak-free SKEMPI: AB/AG-only subset if meta_val_skempi_abag else the full all-PPI pool
        sk_manifest = (C.SKEMPI_METAVAL_ABAG_MANIFEST if cfg.train.meta_val_skempi_abag
                       else C.SKEMPI_METAVAL_MANIFEST)
        sk_train_cids = [ln.strip() for ln in sk_manifest.read_text().splitlines() if ln.strip()]
        sab_cache, gp_cache = C.DMS_REG_GRAPH_CACHE, C.SKEMPI_REG_GRAPH_CACHE
        cache_map = {c: sab_cache for c in dms_train_cids}
        cache_map.update({c: gp_cache for c in sk_train_cids})
        esm_source_map = {c: "dms" for c in dms_train_cids}
        esm_source_map.update({c: "skempi" for c in sk_train_cids})
        # interleave so a max_graphs smoke cap spans both sources (loader shuffles anyway)
        train_cids = [c for pair in zip_longest(dms_train_cids, sk_train_cids) for c in pair if c]
        train_cache_dir = C.DMS_REG_GRAPH_CACHE     # default; cache_map overrides per cid
        print(f"[train] TRAIN source = DMS+SKEMPI direct real-ΔΔG ({label_mode}, CV "
              f"{cfg.train.cv_folds}-fold, held-out fold {kf} EXCLUDED): {len(dms_train_cids)} "
              f"in-fold DMS + {len(sk_train_cids)} leak-free SKEMPI "
              f"({'AB/AG' if cfg.train.meta_val_skempi_abag else 'all-PPI'}) = "
              f"{len(train_cids)} graphs", flush=True)
    elif train_source == "dms+ddgsrc":
        # Single-mut fine-tune on REAL ΔΔG: in-fold DMS (mmseqs antigen-cluster CV, held-out fold
        # EXCLUDED) UNION the integrated-DB (ddg_sources) SINGLES. DMS split = existing mmseqs
        # DMS_ANTIGEN_CLUSTER_JSON (UNCHANGED -> comparable). DB is train-only; a DB cid is dropped for
        # THIS fold iff it leaks a held-out DMS antigen (iAlign+seqid ialign_dms_exclude if built, else
        # the mmseqs ddgsrc_dms_exclude bootstrap). Each cid routes to its own graph cache (cache_map) +
        # IF/mpnn namespace (src_route_map). ddg-kind DB cells -> CE (mask); ranking-kind -> within-
        # complex ranking (rank_mask). No ESM.
        if not cont_mode:
            raise ValueError("train_source=dms+ddgsrc requires a continuous-ΔΔG label_mode "
                             "(distribution or reg)")
        if cfg.train.cv_folds <= 0:
            raise ValueError("train_source=dms+ddgsrc requires cv_folds>0 (DMS is leak-free OOF only)")
        if not (C.DMS_REG_GRAPH_CACHE.exists() and C.DDGSRC_REG_GRAPH_CACHE.exists()):
            raise FileNotFoundError("train_source=dms+ddgsrc needs BOTH continuous-ΔΔG caches "
                                    f"{C.DMS_REG_GRAPH_CACHE} (build_dms_reg_labels) and "
                                    f"{C.DDGSRC_REG_GRAPH_CACHE} (build_ddgsrc_reg_labels)")
        from itertools import zip_longest
        all_dms = sorted(p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt"))
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        dms_train_cids = [c for c in all_dms if folds[c] != kf]
        held_dms = [c for c in all_dms if folds[c] == kf]
        # held-out DMS antigen NAMES (leak map is name-keyed, same as build_ddgsrc_dms_exclude)
        _ab_by_cid = {cid: ab for ab, cid in C.dms_antibody_cids().items()}
        held_names = {C.DMS_TARGET.get(_ab_by_cid.get(c, ""), _ab_by_cid.get(c, c)) for c in held_dms}
        # DB augmented SINGLES: drop cids leaking a held-out antigen (iAlign+seqid if built, else mmseqs)
        all_db = sorted(p.stem for p in C.DDGSRC_REG_GRAPH_CACHE.glob("*.pt"))
        leak_path = (C.IALIGN_DMS_EXCLUDE_JSON if C.IALIGN_DMS_EXCLUDE_JSON.exists()
                     else C.DDGSRC_DMS_EXCLUDE_JSON)
        leak = json.loads(leak_path.read_text()).get("leak", {}) if leak_path.exists() else {}
        db_train_cids = [c for c in all_db if not (set(leak.get(c, [])) & held_names)]
        n_db_excl = len(all_db) - len(db_train_cids)
        cache_map = {c: C.DMS_REG_GRAPH_CACHE for c in dms_train_cids}
        cache_map.update({c: C.DDGSRC_REG_GRAPH_CACHE for c in db_train_cids})
        src_route_map = {c: "sabdab" for c in dms_train_cids}
        src_route_map.update({c: "ddgsrc" for c in db_train_cids})
        # optional FoldX replay (anti-forgetting): add a fraction of SAbDab FoldX saturation graphs
        fx_sel: list = []
        if float(cfg.train.foldx_replay_frac) > 0.0 and C.REG_GRAPH_CACHE.exists():
            fx = sorted(p.stem for p in C.REG_GRAPH_CACHE.glob("*.pt"))
            k_fx = int(len(fx) * float(cfg.train.foldx_replay_frac))
            if k_fx:
                fx_sel = [str(c) for c in np.random.default_rng(cfg.train.seed)
                          .choice(fx, size=k_fx, replace=False)]
                cache_map.update({c: C.REG_GRAPH_CACHE for c in fx_sel})
                src_route_map.update({c: "sabdab" for c in fx_sel})
        train_cids = [c for tup in zip_longest(dms_train_cids, db_train_cids, fx_sel)
                      for c in tup if c]
        train_cache_dir = C.DMS_REG_GRAPH_CACHE     # default; cache_map overrides per cid
        print(f"[train] TRAIN source = DMS+ddgsrc single-mut FT ({label_mode}, CV "
              f"{cfg.train.cv_folds}-fold, held-out fold {kf} EXCLUDED): {len(dms_train_cids)} in-fold "
              f"DMS + {len(db_train_cids)} DB singles (dropped {n_db_excl} leaking; {leak_path.name}) "
              f"+ {len(fx_sel)} FoldX replay = {len(train_cids)} graphs", flush=True)
    elif train_source == "ddgsrc":
        # L2RW TRAIN set = the integrated-DB (ddg_sources) EXPERIMENTAL SINGLES ONLY -- NO DMS, NO FoldX
        # in the training loop. DMS is the L2RW meta-val PROBE (meta_val_source=dms) + the held-out OOF
        # eval (both built below, independent of train_cids). Leak-free: a DB cid is dropped for THIS
        # fold iff it leaks a held-out DMS antigen (epitope-aware iAlign IS-score>=0.3 AND seqid>=40% if
        # ddgsrc_dms_exclude_ialign built, else the mmseqs seqid-only bootstrap). data.ddgsrc_interactions
        # selects {all | abag_tcr}: 'abag_tcr' keeps ONLY abag + tcr_pmhc complexes (drops general PPI --
        # but abag/tcr SKEMPI complexes STAY); 'all' keeps every source incl. SKEMPI PPI. ddg-kind DB
        # cells -> distribution-CE (mask, L2RW-reweighted); ranking-kind (apparent_kd/enrichment/
        # proxy_ratio) -> within-complex ranking (rank_mask, ddgsrc_rank_weight). No ESM.
        if not cont_mode:
            raise ValueError("train_source=ddgsrc requires a continuous-ΔΔG label_mode "
                             "(distribution or reg)")
        if cfg.train.cv_folds <= 0:
            raise ValueError("train_source=ddgsrc requires cv_folds>0 (DMS is the leak-free OOF probe/eval)")
        if not (C.DDGSRC_REG_GRAPH_CACHE.exists() and C.DMS_REG_GRAPH_CACHE.exists()):
            raise FileNotFoundError("train_source=ddgsrc needs the DB singles cache "
                                    f"{C.DDGSRC_REG_GRAPH_CACHE} (build_ddgsrc_reg_labels) and the DMS "
                                    f"cont cache {C.DMS_REG_GRAPH_CACHE} (build_dms_reg_labels) for the "
                                    "held-out antigen fold map")
        # held-out DMS antigen NAMES for THIS fold (SAME antigen-cluster CV as the OOF eval below, so the
        # train-drop and the eval hold-out agree; identical construction to the dms+ddgsrc branch)
        all_dms = sorted(p.stem for p in C.DMS_REG_GRAPH_CACHE.glob("*.pt"))
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        held_dms = [c for c in all_dms if folds[c] == kf]
        _ab_by_cid = {cid: ab for ab, cid in C.dms_antibody_cids().items()}
        held_names = {C.DMS_TARGET.get(_ab_by_cid.get(c, ""), _ab_by_cid.get(c, c)) for c in held_dms}
        # DB augmented SINGLES, optional interaction filter (variant B = abag_tcr)
        all_db = sorted(p.stem for p in C.DDGSRC_REG_GRAPH_CACHE.glob("*.pt"))
        want = cfg.data.ddgsrc_interactions
        n_all_db = len(all_db)
        if want == "abag_tcr":
            if not C.DDGSRC_INTERACTIONS_JSON.exists():
                raise FileNotFoundError("data.ddgsrc_interactions=abag_tcr needs "
                                        f"{C.DDGSRC_INTERACTIONS_JSON} (build_ddgsrc_reg_labels)")
            inter_map = json.loads(C.DDGSRC_INTERACTIONS_JSON.read_text())
            all_db = [c for c in all_db if inter_map.get(c) in ("abag", "tcr_pmhc")]
        # drop cids leaking a held-out antigen (iAlign+seqid if built, else mmseqs bootstrap)
        leak_path = (C.IALIGN_DMS_EXCLUDE_JSON if C.IALIGN_DMS_EXCLUDE_JSON.exists()
                     else C.DDGSRC_DMS_EXCLUDE_JSON)
        leak = json.loads(leak_path.read_text()).get("leak", {}) if leak_path.exists() else {}
        db_train_cids = [c for c in all_db if not (set(leak.get(c, [])) & held_names)]
        n_db_excl = len(all_db) - len(db_train_cids)
        cache_map = {c: C.DDGSRC_REG_GRAPH_CACHE for c in db_train_cids}
        src_route_map = {c: "ddgsrc" for c in db_train_cids}
        # optional FoldX UNION (anti-forgetting / joint train): add a fraction of the CANONICAL SAbDab
        # FoldX saturation train set (split['train'], the same set the l2rwsr_l3 default trains on).
        # frac=1.0 -> full FoldX ∪ ddgsrc (the joint-training experiment). FoldX are PSEUDO-labels so
        # no per-fold DMS-leak drop ([[leakage-experimental-only-and-deferred]]); only the ddgsrc
        # EXPERIMENTAL cids above are leak-filtered. cids route to graphs_reg + "sabdab" IF namespace.
        fx_sel: list = []
        if float(cfg.train.foldx_replay_frac) > 0.0 and C.REG_GRAPH_CACHE.exists():
            fx = [c for c in split["train"] if (C.REG_GRAPH_CACHE / f"{c}.pt").exists()]
            k_fx = int(len(fx) * float(cfg.train.foldx_replay_frac))
            if k_fx:
                fx_sel = [str(c) for c in np.random.default_rng(cfg.train.seed)
                          .choice(fx, size=k_fx, replace=False)]
                cache_map.update({c: C.REG_GRAPH_CACHE for c in fx_sel})
                src_route_map.update({c: "sabdab" for c in fx_sel})
        # interleave DB singles with FoldX so a shuffle/max_graphs cap spans both sources
        from itertools import zip_longest
        train_cids = [c for tup in zip_longest(db_train_cids, fx_sel) for c in tup if c]
        train_cache_dir = C.DDGSRC_REG_GRAPH_CACHE     # default; cache_map overrides per cid
        print(f"[train] TRAIN source = ddgsrc DB SINGLES{' + FoldX UNION' if fx_sel else ''} (interactions={want} "
              f"[{len(all_db)}/{n_all_db} cids], {label_mode}, CV {cfg.train.cv_folds}-fold, held-out "
              f"DMS fold {kf} EXCLUDED): {len(db_train_cids)} DB singles (dropped {n_db_excl} leaking "
              f"held-out {sorted(held_names)}; {leak_path.name}) + {len(fx_sel)} FoldX replay "
              f"= {len(train_cids)} graphs", flush=True)
    else:
        train_cids = list(split["train"])
        if label_source in ("foldx+gp", "foldx+gp+proteinmpnn+bacycle"):
            # UNION: SAbDab + general_protein FoldX pseudo-labels (dedicated caches). cids disjoint;
            # route each cid's graph + ESM to its own cache. Interleave so a train.max_graphs cap
            # (smoke) spans both sources (the loader shuffles anyway). cont_mode -> continuous-ΔΔG
            # graphs_reg caches; ord3/class mode -> the 3-class graphs caches (kept at -0.85/0.85).
            from itertools import zip_longest
            sab_cache = C.REG_GRAPH_CACHE if cont_mode else C.GRAPH_CACHE
            gp_cache = C.GP_REG_GRAPH_CACHE if cont_mode else C.GP_GRAPH_CACHE
            gp_cids = sorted(p.stem for p in gp_cache.glob("*.pt"))
            cache_map = {c: sab_cache for c in train_cids}
            cache_map.update({c: gp_cache for c in gp_cids})
            esm_source_map = {c: "foldx" for c in train_cids}
            esm_source_map.update({c: "general_protein" for c in gp_cids})
            train_cids = [c for pair in zip_longest(train_cids, gp_cids) for c in pair if c]
            print(f"[train] label_source=foldx+gp ({'reg' if cont_mode else 'ord3/class'} caches): "
                  f"{len(split['train'])} SAbDab + {len(gp_cids)} gp = {len(train_cids)} train graphs",
                  flush=True)
    if cfg.train.max_graphs:
        train_cids = train_cids[:cfg.train.max_graphs]
    val_cids = split.get("val", [])
    # 40% leak control: drop DMS complexes whose antigen is >=40% seq-id to a SKEMPI
    # antigen. Only for the CLASS SKEMPI train set (all complexes incl. leaky). For cont_mode
    # the SKEMPI train cache is ALREADY leak-free (metaval pool) -> keep FULL DMS for selection.
    if train_source == "skempi" and not cont_mode and C.SKEMPI_DMS_EXCLUDE_JSON.exists():
        excl = set(json.loads(C.SKEMPI_DMS_EXCLUDE_JSON.read_text())["exclude_cids"])
        dropped = [c for c in val_cids if c in excl]
        val_cids = [c for c in val_cids if c not in excl]
        print(f"[train] DMS val 40%-leak exclusion: dropped {len(dropped)} cids "
              f"{sorted(dropped)}; {len(val_cids)} DMS val complexes remain", flush=True)

    with_esm = cfg.model.use_esm or cfg.model.esm_only   # esm_only needs esm_feat attached too
    with_torsion = cfg.model.use_torsion                 # per-node torsion-angle features
    with_bpf = cfg.model.use_bpf                         # per-node biophysical features
    with_mpnn = cfg.model.use_mpnn                       # MPNNDist: full-complex backbone struct
    with_if = cfg.model.use_if                           # inverse-folding log-prob node feature
    if_unbound = cfg.model.if_unbound                    # also feed chain-alone (unbound) log-probs
    # foldx+baddg: per-(epoch,cid) random FoldX-vs-BA-DDG label mix. train_cache_dir stays FoldX
    # (graphs_reg) so ds.paths is one FoldX path per cid (cluster_sample/OOF unaffected); the BA-DDG
    # cache is the alt source the dataset swaps to per epoch for cids that have it.
    mix_cache, mix_prob, mix_seed, mix_caches = None, 0.0, cfg.train.seed, None
    if label_source == "foldx+baddg":
        mix_cache = C.BADDG_GRAPH_CACHE
        mix_prob = float(cfg.data.mix_prob)
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+baddg: per-(epoch,cid) mix FoldX vs BA-DDG "
              f"(p={mix_prob}, seed={mix_seed}); foldx={train_cache_dir} baddg={mix_cache}", flush=True)
    elif label_source == "foldx+baddg+promptddg":
        # 3-source UNIFORM pseudo-label mix (NO SKEMPI/DMS): per (epoch,cid) pick uniformly among
        # {FoldX (base graphs_reg), BA-ddG (graphs_baddg), prompt-ddG (graphs_promptddg)} -- whatever
        # alt caches that cid has. Base stays graphs_reg; re-drawn every epoch (stochastic label aug).
        if not (C.BADDG_GRAPH_CACHE.exists() and C.PROMPTDDG_GRAPH_CACHE.exists()):
            raise FileNotFoundError("label_source=foldx+baddg+promptddg needs graphs_baddg "
                                    f"({C.BADDG_GRAPH_CACHE}) and graphs_promptddg "
                                    f"({C.PROMPTDDG_GRAPH_CACHE}); build them first")
        mix_caches = [C.BADDG_GRAPH_CACHE, C.PROMPTDDG_GRAPH_CACHE]
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+baddg+promptddg: per-(epoch,cid) UNIFORM mix over "
              f"{{FoldX, BA-ddG, prompt-ddG}} (seed={mix_seed}); base={train_cache_dir} "
              f"alts={[str(c) for c in mix_caches]}", flush=True)
    elif label_source == "foldx+baddg+promptddg+p1pred":
        # 4-source UNIFORM pseudo-label mix: {FoldX, BA-ddG, prompt-ddG, Phase-I-pred}. The 4th source
        # is the PER-FOLD leak-free Phase-I (DMS+SKEMPI) self-label (graphs_p1pred_f{cv_fold}); fold n
        # never saw fold n's held-out DMS, so it stays leak-free. NO SKEMPI/DMS in the loss.
        p1c = C.p1pred_self_cache(cfg.train.cv_fold)
        if not (C.BADDG_GRAPH_CACHE.exists() and C.PROMPTDDG_GRAPH_CACHE.exists() and p1c.exists()):
            raise FileNotFoundError("label_source=foldx+baddg+promptddg+p1pred needs graphs_baddg, "
                                    f"graphs_promptddg, and {p1c} (run build_p1pred_labels.py --fold "
                                    f"{cfg.train.cv_fold}) -- the p1pred cache is PER-FOLD")
        mix_caches = [C.BADDG_GRAPH_CACHE, C.PROMPTDDG_GRAPH_CACHE, p1c]
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+baddg+promptddg+p1pred: per-(epoch,cid) UNIFORM mix over "
              f"{{FoldX, BA-ddG, prompt-ddG, P1pred(fold {cfg.train.cv_fold})}} (seed={mix_seed}); "
              f"base={train_cache_dir} alts={[str(c) for c in mix_caches]}", flush=True)
    elif label_source == "foldx+baddg+promptddg+p1pred+rde":
        # 5-source UNIFORM pseudo-label mix: {FoldX, BA-ddG, prompt-ddG, Phase-I-pred(EGNN), RDE-Network}.
        # = the 4-way mix + RDE-Network ΔΔG (cache/graphs_rde, both partners). p1pred is PER-FOLD
        # leak-free; RDE is a fixed featurizer (no DMS). NO SKEMPI/DMS in the loss.
        p1c = C.p1pred_self_cache(cfg.train.cv_fold)
        if not (C.BADDG_GRAPH_CACHE.exists() and C.PROMPTDDG_GRAPH_CACHE.exists()
                and p1c.exists() and C.RDE_GRAPH_CACHE.exists()):
            raise FileNotFoundError("label_source=foldx+baddg+promptddg+p1pred+rde needs graphs_baddg, "
                                    f"graphs_promptddg, {p1c}, and {C.RDE_GRAPH_CACHE} "
                                    f"(run build_rde_labels.py --which sabdab)")
        mix_caches = [C.BADDG_GRAPH_CACHE, C.PROMPTDDG_GRAPH_CACHE, p1c, C.RDE_GRAPH_CACHE]
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+baddg+promptddg+p1pred+rde: per-(epoch,cid) UNIFORM mix over "
              f"{{FoldX, BA-ddG, prompt-ddG, P1pred(fold {cfg.train.cv_fold}), RDE-Net}} (seed={mix_seed}); "
              f"base={train_cache_dir} alts={[str(c) for c in mix_caches]}", flush=True)
    elif label_source == "foldx+proteinmpnn+bacycle":
        # 3-TEACHER mix (user request): {FoldX saturation, ProteinMPNN IF ΔΔG, BA-cycle ΔΔG}. The 2 alts are
        # UNSUPERVISED, RT-scaled from the cached bound/unbound IF logits (build_mpnn_bacycle_teachers.py);
        # SAME node order + FoldX mask, only y replaced. Per (epoch,cid) ONE teacher is drawn UNIFORMLY -> a
        # complex's cells that epoch come ENTIRELY from the chosen teacher. Structurally-different teachers
        # complement FoldX where it fails (fx_rho collapse on hard antibodies). NO DMS/SKEMPI in the loss.
        if not (C.MPNN_TEACHER_CACHE.exists() and C.BACYCLE_TEACHER_CACHE.exists()):
            raise FileNotFoundError("label_source=foldx+proteinmpnn+bacycle needs graphs_mpnn + graphs_bacycle "
                                    "(run data_prep.build_mpnn_bacycle_teachers --source sabdab)")
        mix_caches = [C.MPNN_TEACHER_CACHE, C.BACYCLE_TEACHER_CACHE]
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+proteinmpnn+bacycle: per-(epoch,cid) UNIFORM 3-teacher mix over "
              f"{{FoldX, ProteinMPNN, BA-cycle}} (seed={mix_seed}); base={train_cache_dir} "
              f"alts={[str(c) for c in mix_caches]}", flush=True)
    elif label_source == "foldx+gp+proteinmpnn+bacycle":
        # SAME 3-teacher mix, but over the SAbDab+general_protein UNION (cache_map set above) -- for the
        # WARM-START pretrain. base FoldX per cid via cache_map; MPNN/BA-cycle caches cover BOTH datasets.
        if not (C.MPNN_TEACHER_CACHE.exists() and C.BACYCLE_TEACHER_CACHE.exists()):
            raise FileNotFoundError("label_source=foldx+gp+proteinmpnn+bacycle needs graphs_mpnn + "
                                    "graphs_bacycle for SAbDab AND gp (build_mpnn_bacycle_teachers --source both)")
        mix_caches = [C.MPNN_TEACHER_CACHE, C.BACYCLE_TEACHER_CACHE]
        mix_seed = cfg.train.seed if cfg.data.mix_seed < 0 else cfg.data.mix_seed
        print(f"[train] label_source=foldx+gp+proteinmpnn+bacycle: per-(epoch,cid) UNIFORM 3-teacher mix over "
              f"{{FoldX, ProteinMPNN, BA-cycle}} on the SAbDab+gp UNION (seed={mix_seed})", flush=True)
    # crowd layer: replace per-epoch SWITCHING with simultaneous multi-teacher supervision. The 4
    # teacher caches [base FoldX, BA-ddG, prompt-ddG, P1pred(fold)] are ALL loaded per cid (stacked
    # [N,K,20]); mix_caches switching is disabled. Same 4 sources as the default mix, just consumed
    # together through the per-teacher affine instead of one-at-a-time.
    crowd_teachers = None
    if cfg.model.use_crowd_layer or cfg.train.teacher_mixture:
        # crowd layer AND teacher_mixture both consume ALL teachers per cell (stacked [N,K,20]) instead
        # of per-(epoch,cid) switching -> reuse the same loader; disable mix_caches switching.
        crowd_teachers = [train_cache_dir] + list(mix_caches)   # mix_caches = [baddg, promptddg, p1c]
        mix_caches = None
        if cfg.model.use_crowd_layer:
            print(f"[train] crowd layer ON ({cfg.model.crowd_transform}, "
                  f"pertarget={cfg.model.crowd_pertarget}): K={len(crowd_teachers)} teachers "
                  f"{[str(c) for c in crowd_teachers]} supervise every cell via per-teacher affine", flush=True)
    if cfg.model.use_atom_graph:            # atom tower: keep only cids with a built atom graph
        _n0 = len(train_cids)
        train_cids = [c for c in train_cids if C.atom_graph_path(c).exists()]
        if len(train_cids) < _n0:
            print(f"[train] atom-graph filter: {_n0} -> {len(train_cids)} train cids "
                  f"({_n0 - len(train_cids)} lack atom graphs)", flush=True)
    ds = GraphDataset(train_cids, cache_dir=train_cache_dir, source=train_source,
                      with_atoms=cfg.model.use_atom_graph,
                      with_esm=with_esm,
                      with_torsion=with_torsion, with_bpf=with_bpf, with_mpnn=with_mpnn,
                      with_if=with_if, if_unbound=if_unbound,
                      cache_map=cache_map, esm_source_map=esm_source_map,  # foldx+gp union (else None)
                      src_route_map=src_route_map,  # dms+ddgsrc: route IF/mpnn per cid (else None)
                      mix_cache=mix_cache, mix_prob=mix_prob, mix_seed=mix_seed,  # foldx+baddg (else off)
                      mix_caches=mix_caches,  # foldx+baddg+promptddg 3-source uniform mix (else None)
                      crowd_teachers=crowd_teachers)  # crowd layer: all teachers per cell (else None)
    train_sampler = None
    if cfg.train.cluster_sample:
        # CDR-90% cluster epoch sampling: one random member per cluster per epoch (re-drawn
        # each epoch) to de-bias antibody-family over-representation in the FoldX train set.
        if not cont_mode:
            raise ValueError("train.cluster_sample is continuous-ΔΔG only (reg or distribution)")
        tsv = Path(cfg.train.cluster_tsv) if cfg.train.cluster_tsv else C.CDR_CLUSTER90_FOLDX
        if not tsv.exists():
            raise FileNotFoundError(f"cluster_sample on but cluster TSV missing: {tsv}")
        rep_of: dict[str, str] = {}                       # cid -> cluster_rep (skip header)
        for line in tsv.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            cid, rep = line.split("\t")[:2]
            rep_of[cid] = rep
        # ⚠️ index from ds.paths stems (GraphDataset drops missing .pt), NOT train_cids
        ds_cids = [p.stem for p in ds.paths]
        clusters: dict[str, list[int]] = {}
        for i, c in enumerate(ds_cids):
            clusters.setdefault(rep_of.get(c, c), []).append(i)   # missing cid -> singleton
        cluster_members = list(clusters.values())
        train_sampler = ClusterEpochSampler(cluster_members, seed=cfg.train.seed)
        loader = DataLoader(ds, batch_size=cfg.train.batch_size, sampler=train_sampler,
                            collate_fn=collate, num_workers=cfg.train.num_workers,
                            drop_last=False)
        print(f"[train] cluster-sample ON: {len(cluster_members)} clusters "
              f"(1 random member/epoch) from {len(ds_cids)} train graphs; tsv={tsv.name}",
              flush=True)
    else:
        loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                            collate_fn=collate, num_workers=cfg.train.num_workers,
                            drop_last=False)
    eval_loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=cfg.train.num_workers)
    if label_source == "foldx+baddg" or mix_caches is not None:
        # per-epoch coin needs workers recreated each epoch so they re-read ds.epoch (persistent
        # workers would freeze the mix at epoch 0). Default is False; assert in case it ever changes.
        assert not getattr(loader, "persistent_workers", False), \
            f"{label_source} requires persistent_workers=False (workers must re-read ds.epoch each epoch)"
    print(f"[train] train graphs: {len(ds)}  device: {device}")

    if cont_mode:
        counts = None
        alpha = None
        if reg_mode:
            print(f"[train] regression (Huber, delta={cfg.train.huber_delta}): continuous ΔΔG "
                  f"target -- no class counts / alpha", flush=True)
        else:
            print(f"[train] distribution (CE over {cfg.model.n_classes} bins on "
                  f"[{cfg.data.dist_lo},{cfg.data.dist_hi}]): continuous ΔΔG binned in loss "
                  f"-- no class counts / alpha", flush=True)
    else:
        counts = class_counts(train_cids, n_classes=cfg.model.n_classes,
                              cache_dir=train_cache_dir, mode=mode, cache_map=cache_map)
        print(f"[train] class counts (stab/neutral/destab) [{mode}]: {counts}")
        alpha = (inverse_freq_alpha(counts, cfg.model.n_classes, device,
                                    power=cfg.train.alpha_power) if cfg.train.alpha else None)
    if alpha is not None:
        print(f"[train] class weights (alpha, power={cfg.train.alpha_power}): "
              f"{[round(x, 3) for x in alpha.tolist()]}")
    # Decoupled phase-2 (cRT/LWS): per-ΔΔG-bin class-balanced alpha (Cui 2019) over the train set.
    if distribution_mode and cfg.train.classbalance_beta > 0:
        _lo, _hi, _d = cfg.data.dist_lo, cfg.data.dist_hi, cfg.model.n_classes
        # bin the train ΔΔG the SAME way the loss does: uniform floor OR np.digitize on non-uniform
        # edges (matches egnn.losses._bin_index bucketize right=True), so alpha indexes the right bins.
        _internal = np.asarray(dist_edges[1:-1]) if dist_edges is not None else None
        _bc = [0] * _d
        for _c in train_cids:
            _p = (cache_map.get(_c, train_cache_dir) if cache_map else train_cache_dir) / f"{_c}.pt"
            if not _p.exists():
                continue
            _g = torch.load(_p, map_location="cpu", weights_only=False)
            _m = mode_mask(_g["mask"], mode).bool()
            if not bool(_m.any()):
                continue
            _y = _g["y"][_m].numpy()
            _idx = (np.clip(np.digitize(_y, _internal), 0, _d - 1) if _internal is not None
                    else np.clip(np.floor((_y - _lo) / (_hi - _lo) * _d).astype(int), 0, _d - 1))
            for _i in _idx:
                _bc[int(_i)] += 1
        alpha = effective_number_alpha(_bc, beta=cfg.train.classbalance_beta, device=device)
        _nz = sum(1 for x in _bc if x > 0)
        print(f"[train] CLASS-BALANCED bins (Cui2019 beta={cfg.train.classbalance_beta}): "
              f"{_nz}/{_d} non-empty; counts[:6]={_bc[:6]} counts[-3:]={_bc[-3:]}; "
              f"alpha nonempty min/max={float(alpha[alpha > 0].min()):.2f}/{float(alpha.max()):.2f}",
              flush=True)
    if cfg.train.select_skempi:
        _seldesc = "leak-free SKEMPI AB/AG pooled Spearman"
    elif cfg.model.use_dg_head:
        _seldesc = "dG-affinity VAL macro_f1"
    elif cfg.train.select_on == "test":
        _seldesc = f"held-out-test {cfg.train.select_metric}"
    else:
        _seldesc = f"DMS-val {cfg.train.select_metric}"
    print(f"[train] best checkpoint (top1) selected by: {_seldesc}")

    model_kwargs = dict(dim=cfg.model.dim, n_layers=cfg.model.layers,
                        edge_dim=cfg.model.edge_dim,
                        update_coords=cfg.model.update_coords, dropout=cfg.model.dropout,
                        n_targets=cfg.model.n_targets, n_classes=cfg.model.n_classes,
                        target_aware_head=cfg.model.target_aware_head,
                        use_atom_graph=cfg.model.use_atom_graph)
    if cfg.model.use_atom_graph:            # atom-tower hyperparams (HierEGNN); round-trips in ckpt
        model_kwargs.update(d_atom=cfg.model.d_atom, atom_layers=cfg.model.atom_layers,
                            atom_edge_dim=cfg.model.atom_edge_dim, att_dim=cfg.model.att_dim,
                            atom_pool=cfg.model.atom_pool, n_elements=cfg.model.n_elements)
    if cfg.model.use_esm:                   # ESM2 node features (EGNN.esm_proj); round-trips in ckpt
        model_kwargs.update(use_esm=True, esm_dim=cfg.model.esm_dim)
    if cfg.model.use_torsion:               # torsion node features (EGNN.tors_proj); round-trips in ckpt
        model_kwargs.update(use_torsion=True, torsion_dim=cfg.model.torsion_dim)
    if cfg.model.use_bpf:                    # biophysical node features (EGNN.bpf_proj); round-trips in ckpt
        model_kwargs.update(use_bpf=True, bpf_groups=cfg.model.bpf_groups, bpf_dim=cfg.model.bpf_dim)
    if cfg.model.use_if:                     # inverse-folding log-prob node features (EGNN.if_proj)
        model_kwargs.update(use_if=True, if_unbound=cfg.model.if_unbound)
        if cfg.model.use_ifddg:              # eq.(8) IF ΔΔG feature; round-trips in ckpt model_kwargs
            model_kwargs.update(use_ifddg=True)
    elif cfg.model.use_ifddg:               # guard: ifddg needs base bound+unbound IF logits
        raise ValueError("model.use_ifddg requires model.use_if=true and model.if_unbound=true")
    if cfg.model.use_lora:                   # LoRA adapters (build_model injects); round-trips in ckpt
        if not cfg.train.init_ckpt:
            raise ValueError("model.use_lora requires train.init_ckpt (LoRA fine-tunes a warm-started base)")
        model_kwargs.update(use_lora=True, lora_rank=cfg.model.lora_rank,
                            lora_alpha=cfg.model.lora_alpha, lora_dropout=cfg.model.lora_dropout,
                            lora_targets=cfg.model.lora_targets)
    if cfg.model.esm_only:                  # structure-free MLP on the WT ESM2 embedding (ESMOnly)
        if cfg.model.use_atom_graph or cfg.model.use_dg_head:
            raise ValueError("model.esm_only is the structure-free ESM2 MLP baseline; it is "
                             "incompatible with use_atom_graph / use_dg_head.")
        model_kwargs.update(esm_only=True, esm_dim=cfg.model.esm_dim,
                            esm_hidden=cfg.model.esm_hidden, esm_layers=cfg.model.esm_layers)
    if cfg.model.use_dg_head:               # graph-level dG head (EGNN only); round-trips in ckpt
        if cfg.model.use_atom_graph:
            raise ValueError("model.use_dg_head is only supported on the plain EGNN "
                             "(use_atom_graph=false); HierEGNN dG head is out of scope.")
        model_kwargs.update(use_dg_head=True, dg_pool=cfg.model.dg_pool,
                            dg_att_dim=cfg.model.dg_att_dim)
    if cfg.model.pool_readout:              # pooled readout (EGNN only); round-trips in ckpt
        if cfg.model.use_atom_graph or cfg.model.esm_only:
            raise ValueError("model.pool_readout is only supported on the plain EGNN "
                             "(use_atom_graph=false, esm_only=false).")
        model_kwargs.update(pool_readout=True, pool_readout_pool=cfg.model.pool_readout_pool)
    if cfg.model.use_sgn_head:              # SGN per-cell log-variance head (round-trips in ckpt)
        model_kwargs.update(use_sgn_head=True)
    if cfg.model.use_crowd_layer:           # crowd-layer per-teacher affine params (round-trips in ckpt)
        if label_source != "foldx+baddg+promptddg+p1pred":
            raise ValueError("model.use_crowd_layer requires data.label_source=foldx+baddg+promptddg+p1pred")
        if not cont_mode:
            raise ValueError("model.use_crowd_layer requires a continuous-ΔΔG label_mode (distribution)")
        model_kwargs.update(use_crowd_layer=True, crowd_transform=cfg.model.crowd_transform,
                            crowd_pertarget=cfg.model.crowd_pertarget, num_teachers=4)
    if cfg.model.use_mpnn:                  # ProteinMPNN-encoder backbone (MPNNDist); round-trips in ckpt
        model_kwargs.update(use_mpnn=True, mpnn_hidden=cfg.model.mpnn_hidden,
                            mpnn_layers=cfg.model.mpnn_layers, mpnn_k=cfg.model.mpnn_k,
                            mpnn_noise=cfg.model.mpnn_noise, mpnn_weights=cfg.model.mpnn_weights,
                            mpnn_freeze=cfg.model.mpnn_freeze)
    if cfg.model.lws:                       # LWS per-ΔΔG-bin logit scale (decoupled phase-2)
        model_kwargs.update(lws=True)
    model = build_model(model_kwargs).to(device)
    # SGN: an EMA (weight-averaged) teacher used for label correction (Δ=t−μ_EMA) and as the
    # eval/test network (generalises better, per Englesson & Azizpour 2024). Init = a copy of model.
    ema_model = None
    if use_sgn:
        ema_model = build_model(model_kwargs).to(device)
        ema_model.load_state_dict(model.state_dict())
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_model.eval()
        print(f"[train] SGN ON: heteroscedastic NLL (var head) + EMA label correction "
              f"(decay={cfg.train.sgn_ema_decay}, alpha={cfg.train.sgn_alpha}); eval uses EMA net",
              flush=True)
    # Fine-tune init: load weights from a prior best.pt (e.g. the full-data esm_noml base).
    # Requires identical architecture (same model_kwargs); load fails loud on mismatch.
    if cfg.train.init_ckpt:
        # A warm start only transfers if the base saw the SAME graph generation: the context-shell
        # graphs change every node's neighbourhood (and so its in-degree normalisation), so a
        # base trained on the other generation is a silently worse init, not an error torch
        # would catch. The generation is recorded next to the ckpt by the block above.
        _ic = Path(cfg.train.init_ckpt).resolve().parent / "config.json"
        _base_ns = (json.loads(_ic.read_text()).get("graph_ns", "") if _ic.exists() else None)
        if _base_ns is not None and _base_ns != C.GRAPH_NS:
            raise ValueError(
                f"init_ckpt graph generation mismatch: base was trained with graph_ns="
                f"{_base_ns!r} ({_ic}), this run has MLGRAPH_NS={C.GRAPH_NS!r}. Warm-start from a "
                f"base built on the same generation, or clear train.init_ckpt.")
        if _base_ns is None:
            print(f"[train] WARNING: {_ic} absent -- cannot verify the init_ckpt graph "
                  f"generation matches MLGRAPH_NS={C.GRAPH_NS!r}", flush=True)
        ck = torch.load(cfg.train.init_ckpt, map_location=device, weights_only=False)
        prev_kw = ck.get("model_kwargs", {})
        if cfg.train.freeze_encoder or cfg.model.use_lora or cfg.train.init_ckpt_partial:
            # decoupled phase-2 OR LoRA OR partial (super-set arch, e.g. +ESM esm_proj): the base ckpt
            # lacks the new params, so load matching weights by NAME (new params keep their init) and skip
            # the strict kwargs check. For LoRA the base weight/bias load in; missing = only the new params.
            miss, unexp = model.load_state_dict(ck["model_state"], strict=False)
            _tag = ("LoRA base" if cfg.model.use_lora
                    else "partial-warmstart" if cfg.train.init_ckpt_partial else "decouple")
            print(f"[train] {_tag} init from {cfg.train.init_ckpt} (strict=False; "
                  f"missing={len(miss)} unexpected={len(unexp)}; epoch {ck.get('epoch')}, "
                  f"score {ck.get('score')})", flush=True)
        else:
            if prev_kw and prev_kw != model_kwargs:
                raise ValueError(
                    f"init_ckpt model_kwargs != current:\n  ckpt={prev_kw}\n  cur ={model_kwargs}")
            model.load_state_dict(ck["model_state"])
            print(f"[train] fine-tune from {cfg.train.init_ckpt} "
                  f"(epoch {ck.get('epoch')}, score {ck.get('score')})", flush=True)
    # Decoupled phase-2 freeze: train ONLY the final head Linear (cRT) or model.lws_scale (LWS);
    # the rest of the network (the phase-1 bulk representation) is frozen.
    if cfg.train.freeze_encoder:
        if not cfg.train.init_ckpt:
            raise ValueError("train.freeze_encoder requires train.init_ckpt (a phase-1 ckpt)")
        for p in model.parameters():
            p.requires_grad_(False)
        if cfg.model.lws:
            model.lws_scale.requires_grad_(True)
            _trainable_desc = "lws_scale (LWS)"
        else:
            for p in model.head[-1].parameters():     # final classifier Linear (cRT)
                p.requires_grad_(True)
            _trainable_desc = "head final Linear (cRT)"
        _ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[train] DECOUPLE phase-2: frozen encoder; training {_trainable_desc} "
              f"= {_ntr:,} params", flush=True)
    if cfg.model.use_lora:
        # LoRA fine-tune: freeze ALL base params (incl. head, norms, embeddings); train ONLY the
        # low-rank adapters -> pretrained representation preserved (catastrophic-forgetting mitigation).
        for p in model.parameters():
            p.requires_grad_(False)
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        _ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _ntot = sum(p.numel() for p in model.parameters())
        print(f"[train] LoRA fine-tune: base FROZEN; training only lora_A/lora_B = {_ntr:,} / "
              f"{_ntot:,} params ({100*_ntr/max(_ntot,1):.2f}%)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    arch = ("MPNNDist" if cfg.model.use_mpnn
            else "ESMOnly" if cfg.model.esm_only
            else "HierEGNN" if cfg.model.use_atom_graph else "EGNN")
    print(f"[train] {arch} params: {n_params:,}  head: ({cfg.model.n_targets},{cfg.model.n_classes})"
          + (f"  atom(d={cfg.model.d_atom},L={cfg.model.atom_layers},pool={cfg.model.atom_pool})"
             if cfg.model.use_atom_graph else "")
          + (f"  MLP(esm{cfg.model.esm_dim}->h{cfg.model.esm_hidden}x{cfg.model.esm_layers})"
             if cfg.model.esm_only else
             f"  +ESM({cfg.model.esm_dim})" if cfg.model.use_esm else ""))

    if cfg.train.loss == "huber":
        loss_fn = functools.partial(masked_huber_loss, delta=cfg.train.huber_delta,
                                    tail_weight=cfg.train.huber_tail_weight,
                                    tail_thresh=cfg.train.huber_tail_thresh,
                                    stab_weight=cfg.train.huber_stab_weight,
                                    stab_thresh=cfg.train.huber_stab_thresh)
        _tw = (f"  TAIL-WEIGHTED (w=1+{cfg.train.huber_tail_weight}*relu({cfg.train.huber_tail_thresh}-ΔΔG))"
               if cfg.train.huber_tail_weight > 0 else "")
        _sw = (f"  STAB-UPWEIGHT (x{cfg.train.huber_stab_weight} for ΔΔG<{cfg.train.huber_stab_thresh})"
               if cfg.train.huber_stab_weight != 1.0 else "")
        print(f"[train] loss: huber (delta={cfg.train.huber_delta}) -- continuous ΔΔG regression{_tw}{_sw}")
    elif cfg.train.loss == "distribution_ce":
        loss_fn = functools.partial(masked_distribution_ce_loss,
                                    lo=cfg.data.dist_lo, hi=cfg.data.dist_hi,
                                    stab_weight=cfg.train.huber_stab_weight,
                                    stab_thresh=cfg.train.huber_stab_thresh,
                                    edges=dist_edges)
        _sw = (f"  STAB-UPWEIGHT (x{cfg.train.huber_stab_weight} for ΔΔG<{cfg.train.huber_stab_thresh})"
               if cfg.train.huber_stab_weight != 1.0 else "")
        print(f"[train] loss: distribution_ce ({cfg.model.n_classes} bins, scheme={cfg.data.bin_scheme}, "
              f"gamma={cfg.train.gamma}, alpha={'on' if alpha is not None else 'off'}) "
              f"-- distogram-style ΔΔG CE{_sw}")
    elif cfg.train.loss == "distribution_emd":
        if dist_edges is None:
            # uniform scheme -> materialise edges so the EMD binning path is well-defined
            dist_edges = list(np.linspace(cfg.data.dist_lo, cfg.data.dist_hi, cfg.model.n_classes + 1))
        loss_fn = functools.partial(masked_distribution_emd_loss,
                                    edges=dist_edges, centers=dist_centers,
                                    stab_weight=cfg.train.huber_stab_weight,
                                    stab_thresh=cfg.train.huber_stab_thresh)
        _sw = (f"  STAB-UPWEIGHT (x{cfg.train.huber_stab_weight} for ΔΔG<{cfg.train.huber_stab_thresh})"
               if cfg.train.huber_stab_weight != 1.0 else "")
        print(f"[train] loss: distribution_emd ({cfg.model.n_classes} bins, scheme={cfg.data.bin_scheme}, "
              f"gamma={cfg.train.gamma}) -- center-aware ΔΔG-metric squared-EMD{_sw}")
    else:
        loss_fn = masked_emd_loss if cfg.train.loss == "emd" else masked_focal_loss
        print(f"[train] loss: {cfg.train.loss} (gamma={cfg.train.gamma}, "
              f"alpha={'on' if alpha is not None else 'off'})")

    # crowd layer: soft-bin distogram CE (differentiable in the affine-corrected target) applied
    # per teacher and averaged. Reuses the distribution_ce lo/hi/stab settings.
    crowd_on = bool(cfg.model.use_crowd_layer)
    crowd_ce_fn = None
    if crowd_on:
        if cfg.train.loss != "distribution_ce":
            raise ValueError("model.use_crowd_layer currently requires train.loss=distribution_ce")
        crowd_ce_fn = functools.partial(masked_distribution_ce_soft,
                                        lo=cfg.data.dist_lo, hi=cfg.data.dist_hi,
                                        stab_weight=cfg.train.huber_stab_weight,
                                        stab_thresh=cfg.train.huber_stab_thresh)

    # teacher_mixture: de-randomise the 4-mix SWITCHING into ONE combined label per cell = MEAN over the
    # 4 teachers' soft-bin distograms (scale-aligned to FoldX frame if mixture_align). For CE this is the
    # EXACT expectation of the stochastic switching (E_t[CE(p,softbin(y_t))] = CE(p, mean_t softbin(y_t))),
    # so it isolates whether the per-step stochasticity (vs its mean target) matters. One forward ->
    # distogram logits, CE against the combined target (masked_distribution_ce_target). Same 4 teachers,
    # same distribution head/eval as the default; only the label construction differs.
    mixture_on = bool(cfg.train.teacher_mixture)
    mix_align_t = None
    if mixture_on:
        if crowd_on:
            raise ValueError("train.teacher_mixture and model.use_crowd_layer are mutually exclusive")
        if not (distribution_mode and cfg.train.loss == "distribution_ce"):
            raise ValueError("train.teacher_mixture requires label_mode=distribution + train.loss=distribution_ce")
        if cfg.data.label_source != "foldx+baddg+promptddg+p1pred":
            raise ValueError("train.teacher_mixture requires data.label_source=foldx+baddg+promptddg+p1pred")
        if cfg.train.use_metalearn:
            raise ValueError("train.teacher_mixture requires train.use_metalearn=false")
        if crowd_teachers is None:
            raise RuntimeError("teacher_mixture: crowd_teachers not set (bug)")
        # per-teacher align moments (masked mean/std over train cells); FoldX (index 0) = reference frame.
        # Cached in teacher_align_moments.json keyed by cache-dir name (foldx/baddg/prompt fold-independent;
        # p1pred per-fold). Precompute with data_prep/build_teacher_align_moments.py so array folds don't race.
        mom_path = C.CACHE_DIR / "teacher_align_moments.json"
        momn = json.loads(mom_path.read_text()) if mom_path.exists() else {}
        mus, sds, changed = [], [], False
        for cd in crowd_teachers:
            key = cd.name
            if key not in momn:
                s = ss = nn_ = 0.0
                for cid in train_cids:
                    p = cd / f"{cid}.pt"
                    if not p.exists():
                        continue
                    g = torch.load(p, map_location="cpu", weights_only=False)
                    v = g["y"].float()[g["mask"] > 0]
                    s += float(v.sum()); ss += float((v * v).sum()); nn_ += v.numel()
                mu = s / max(nn_, 1.0); sd = float(max(ss / max(nn_, 1.0) - mu * mu, 1e-12) ** 0.5)
                momn[key] = [mu, sd]; changed = True
                print(f"[mixture] moments {key}: n={int(nn_)} mu={mu:.4f} sd={sd:.4f}", flush=True)
            mus.append(momn[key][0]); sds.append(momn[key][1])
        if changed:
            mom_path.write_text(json.dumps(momn, indent=2))
        if cfg.train.mixture_align:
            ref_mu, ref_sd = mus[0], sds[0]                    # FoldX frame
        else:
            mus = [0.0] * len(mus); sds = [1.0] * len(sds); ref_mu, ref_sd = 0.0, 1.0   # raw (identity)
        mix_align_t = (torch.tensor(mus, dtype=torch.float32, device=device),
                       torch.tensor(sds, dtype=torch.float32, device=device), float(ref_mu), float(ref_sd))
        print(f"[train] teacher_mixture ON (align={cfg.train.mixture_align}): ONE combined label = mean of "
              f"K={len(crowd_teachers)} teachers' soft-bin distograms per cell; "
              f"masked_distribution_ce_target. moments={[momn[c.name] for c in crowd_teachers]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)

    # ord3 selected by pooled Spearman needs continuous DMS ΔΔG -> use reg.json (carries BOTH
    # dms_class for the class metrics AND a continuous 'ddg' for Spearman(P[destab]-P[stab], ΔΔG)).
    dms_labels_path = (C.ORD3DMS_DMS_LABELS_JSON if dms_thresh_mode
                       else C.REG_DMS_LABELS_JSON if (cont_mode or cfg.train.select_metric == "spearman")
                       else C.DMS_LABELS_JSON)
    by_cid = load_dms_labels(dms_labels_path) if dms_labels_path.exists() else {}
    use_dms_val = bool(val_cids and by_cid)

    # --- L2RW meta-val REWEIGHTING target: DMS (default) or SKEMPI v2 --------------- #
    # IMPORTANT: validation (checkpoint selection) and evaluation ALWAYS stay on DMS
    # (val_cids/by_cid below). When meta_val_source="skempi", SKEMPI is used ONLY as the
    # L2RW reweighting target -- a DMS-leak-free set whose per-complex, class-balanced
    # subset (cap K) is RE-SAMPLED every step (BalancedCellSampler). So one run still
    # validates+evaluates on DMS; only the reweighting signal comes from SKEMPI.
    meta_source = cfg.train.meta_val_source
    sk_by_cid: dict[str, list[dict]] = {}
    sk_cids: list[str] = []
    if meta_source in ("skempi", "dms+skempi"):
        # full leak-free pool (all PPI types incl. general protein-protein) vs antibody-antigen
        # subset. BOTH skempi and dms+skempi honor train.meta_val_skempi_abag: default False ->
        # the FULL pool (all PPI types); True -> the AB/AG-only leak-free subset.
        abag = cfg.train.meta_val_skempi_abag
        labels_p = C.SKEMPI_METAVAL_ABAG_LABELS if abag else C.SKEMPI_METAVAL_LABELS
        manifest_p = C.SKEMPI_METAVAL_ABAG_MANIFEST if abag else C.SKEMPI_METAVAL_MANIFEST
        sk = json.loads(labels_p.read_text())["labels"]
        for x in sk:
            sk_by_cid.setdefault(x["cid"], []).append(x)
        sk_cids = [ln.strip() for ln in manifest_p.read_text().splitlines() if ln.strip()]
        pool_tag = "AB/AG-only" if abag else "all-types"
        if meta_source == "dms+skempi":
            print(f"[train] L2RW meta-val = DMS meta folds UNION SKEMPI {pool_tag} leak-free: "
                  f"+{len(sk_cids)} SKEMPI complexes, {len(sk)} candidate labels "
                  f"(full mask, minority augmentation); validation/evaluation stay on DMS",
                  flush=True)
        else:  # skempi-only reweighting target (balancing reported by the 'metalearn ON' line)
            print(f"[train] L2RW meta-val (reweighting target) = SKEMPI v2 leak-free {pool_tag}: "
                  f"{len(sk_cids)} complexes, {len(sk)} candidate labels; "
                  f"validation + evaluation stay on DMS", flush=True)

    # --- graph-level dG head (scalar, margin ranking) + antigen-cluster CV setup ----- #
    use_dg_head = bool(cfg.model.use_dg_head)
    dg_train_groups: dict[tuple, list[str]] = {}  # (ab,ag) -> [cid]  FoldX-dG train pool
    dg_train_value: dict[str, float] = {}         # cid -> FoldX WT dG (kcal/mol)
    dg_val_value: dict[str, float] = {}           # cid -> log10(Kd)  (val/test)
    dg_val_groups: dict[tuple, list[str]] = {}    # (ab,ag) -> [cid]  VAL fold (selection)
    dg_test_groups: dict[tuple, list[str]] = {}   # (ab,ag) -> [cid]  held-out TEST fold
    dg_train_gap = C.dg_pair_min_gap(cfg.train.dg_pair_min_fold, in_log10kd=False)  # kcal/mol
    dg_val_gap = C.dg_pair_min_gap(cfg.train.dg_pair_min_fold, in_log10kd=True)     # log10 Kd
    dms_antigen_cluster: dict[str, str] = {}
    if cfg.train.cv_folds > 0:
        if not C.DMS_ANTIGEN_CLUSTER_JSON.exists():
            raise FileNotFoundError(
                f"{C.DMS_ANTIGEN_CLUSTER_JSON} missing (cv_folds>0); run "
                f"`python -m data_prep.build_dg_labels` first.")
        dms_antigen_cluster = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    if use_dg_head:
        if not (C.DG_TRAIN_META_JSON.exists() and C.DG_VAL_AFFINITY_JSON.exists()):
            raise FileNotFoundError(
                "dG-head data missing; run `python -m data_prep.build_dg_labels` first.")
        train_meta = json.loads(C.DG_TRAIN_META_JSON.read_text())
        for cid, m in train_meta.items():
            dg_train_value[cid] = float(m["dg"])
            dg_train_groups.setdefault((m["ab_cluster"], m["ag_cluster"]), []).append(cid)
        val_aff = json.loads(C.DG_VAL_AFFINITY_JSON.read_text())
        dg_val_value = {c: float(np.log10(v["kd_M"])) for c, v in val_aff.items()}
        print(f"[train] dG head ON (scalar ranking, pool={cfg.model.dg_pool}, "
              f"margin={cfg.train.dg_margin}, >={cfg.train.dg_pair_min_fold}x, "
              f"w={cfg.train.dg_loss_weight}): {len(dg_train_value)} FoldX-dG train "
              f"complexes / {len(dg_train_groups)} (ab,ag) groups, "
              f"{len(dg_val_value)} affinity val complexes", flush=True)

    # Held-out TEST set: pull complexes OUT of the meta-loop AND model selection entirely
    # (leak-free generalization test). They remain in FoldX training (same as baseline).
    # With cv_folds>0 the partition is antigen-cluster grouped (an antigen never spans
    # val/test); else falls back to the legacy random meta_n_folds/meta_holdout_n.
    holdout_cids: list[str] = []
    meta_cids = list(val_cids)
    if use_dms_val and cfg.train.cv_folds > 0:
        labeled = [c for c in val_cids if by_cid.get(c)]
        cid2ag = {c: dms_antigen_cluster.get(c, f"local:{c}") for c in labeled}
        folds = group_kfold_by_cluster(cid2ag, cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        holdout_cids = sorted(c for c in labeled if folds[c] == kf)
        meta_cids = [c for c in val_cids if c not in holdout_cids]
        sizes = [sum(1 for v in folds.values() if v == i) for i in range(cfg.train.cv_folds)]
        print(f"[train] ddG antigen-cluster CV {cfg.train.cv_folds}-fold (sizes {sizes}); "
              f"fold {kf} = held-out TEST ({len(holdout_cids)}): {holdout_cids}", flush=True)
    elif use_dms_val and (cfg.train.meta_n_folds > 0 or cfg.train.meta_holdout_n > 0):
        labeled = [c for c in val_cids if by_cid.get(c)]
        if cfg.train.meta_n_folds > 0:
            # deterministic K-fold partition (FIXED seed 0 so every fold shares ONE
            # partition); np.array_split(22, 5) -> sizes [5,5,4,4,4]. fold meta_fold = TEST.
            order = np.random.default_rng(0).permutation(len(labeled))
            shuffled = [labeled[i] for i in order]
            rfolds = [list(f) for f in np.array_split(shuffled, cfg.train.meta_n_folds)]
            kf = cfg.train.meta_fold % cfg.train.meta_n_folds
            holdout_cids = sorted(str(c) for c in rfolds[kf])
            print(f"[train] CV {cfg.train.meta_n_folds}-fold (sizes "
                  f"{[len(f) for f in rfolds]}); fold {kf} = TEST", flush=True)
        else:
            k = min(cfg.train.meta_holdout_n, max(0, len(labeled) - 1))
            holdout_cids = sorted(np.random.default_rng(cfg.train.seed)
                                  .choice(labeled, size=k, replace=False).tolist())
        meta_cids = [c for c in val_cids if c not in holdout_cids]
        print(f"[train] HELD-OUT test ({len(holdout_cids)} complexes, excluded from "
              f"meta-loop & selection): {holdout_cids}", flush=True)
        print(f"[train] meta/selection DMS complexes: {len(meta_cids)}", flush=True)

    # EXPERIMENTAL-DMS data-size ablation: shrink the L2RW meta-val PROBE (and, with it, the val
    # metrics -- so history's val_* reflects only the data this arm actually has, which is what the
    # "honest" epoch-selection protocol reads). select_on=test means the champion checkpoints are
    # unaffected, so this isolates the reweighting signal.
    if cfg.train.dms_keep_clusters:
        meta_cids = _keep_dms_clusters(meta_cids, dms_antigen_cluster,
                                       cfg.train.dms_keep_clusters, holdout_cids, "meta-val")

    # Held-out TEST set (watched each epoch) = the antigen-cluster CV holdout fold, scored
    # against DMS by_cid.
    test_cids = holdout_cids
    test_by_cid = by_cid
    test_eval_src = "dms"

    # dG: antigen-cluster grouped K-fold over the affinity complexes (independent of ddG).
    # fold cv_fold = held-out TEST; rest = VAL (drives selection). Complexes are bucketed
    # by (ab,ag) group so eval/pairing uses one structure per cluster pair.
    if use_dg_head:
        val_aff = json.loads(C.DG_VAL_AFFINITY_JSON.read_text())
        if cfg.train.cv_folds > 0:
            cid2ag = {c: v["ag_cluster"] for c, v in val_aff.items()}
            dgf = group_kfold_by_cluster(cid2ag, cfg.train.cv_folds)
            kf = cfg.train.cv_fold % cfg.train.cv_folds
            for c, v in val_aff.items():
                grp = (v["ab_cluster"], v["ag_cluster"])
                (dg_test_groups if dgf[c] == kf else dg_val_groups).setdefault(grp, []).append(c)
            dgsz = [sum(1 for x in dgf.values() if x == i) for i in range(cfg.train.cv_folds)]
            print(f"[train] dG antigen-cluster CV {cfg.train.cv_folds}-fold (sizes {dgsz}); "
                  f"fold {kf} = held-out TEST; VAL (ab,ag) groups={len(dg_val_groups)}, "
                  f"TEST groups={len(dg_test_groups)}", flush=True)
        else:
            for c, v in val_aff.items():
                dg_val_groups.setdefault((v["ab_cluster"], v["ag_cluster"]), []).append(c)
            print(f"[train] dG no CV: {len(dg_val_groups)} (ab,ag) VAL groups", flush=True)

    # Meta-learning example reweighting (Ren et al. 2018): build the DMS-validation
    # supervision once. With meta_val_batch<=0 the full DMS set is the (cached) val
    # batch every step; otherwise we sample K complexes per step.
    use_metalearn = bool(cfg.train.use_metalearn and use_dms_val)
    meta_val_items = None
    meta_val_full = None
    meta_cell_sampler = None              # (skempi) per-step balanced cell re-sampler
    refshift_sampler = None               # per-step DMS meta-val reference-shift augmentation
    if use_metalearn:
        _bd = dict(mode=mode, with_atoms=cfg.model.use_atom_graph, with_esm=with_esm,
                   with_torsion=with_torsion, with_bpf=with_bpf, with_mpnn=with_mpnn,
                   with_if=with_if, if_unbound=if_unbound,
                   reg=cont_mode)  # reg/distribution: y = continuous ΔΔG
        if meta_source == "dms+skempi":
            # UNION: DMS meta folds (full mask) + SKEMPI leak-free pool (full mask; AB/AG or
            # all-PPI per meta_val_skempi_abag). Built in two calls (different graph/ESM caches),
            # then concatenated; collate just stacks items so one batch carries both.
            dms_items = build_dms_val_items(meta_cids, by_cid, source="dms", **_bd)
            sk_items = build_dms_val_items(sk_cids, sk_by_cid, source="skempi", **_bd)
            meta_val_items = dms_items + sk_items
            print(f"[train] meta-val UNION: {len(dms_items)} DMS + {len(sk_items)} "
                  f"SKEMPI {pool_tag} = {len(meta_val_items)} complexes", flush=True)
        else:
            mv_cids, mv_by_cid = ((sk_cids, sk_by_cid) if meta_source == "skempi"
                                  else (meta_cids, by_cid))
            meta_val_items = build_dms_val_items(mv_cids, mv_by_cid, source=meta_source, **_bd)
        if not meta_val_items:
            print("[train] use_metalearn=true but no val items built; "
                  "falling back to standard training", flush=True)
            use_metalearn = False
        elif meta_source == "skempi":
            # SKEMPI: collate ALL leak-free complexes ONCE (fixed forward); re-sample the
            # balanced loss mask (per-complex round-robin, cap K) every step.
            vb = to_device(collate(meta_val_items), device)
            full_mask = mode_mask(vb["mask"], mode)
            meta_val_full = (vb, full_mask)        # fallback mask / full-mask (no-balance) source
            if cfg.train.meta_val_balance:
                # per-step class-balanced (rarest-class-first, cap K). cont_mode: bin continuous
                # ΔΔG at ±0.5 to a 3-class view for balancing; the loss keeps the continuous y.
                if cont_mode:
                    vy = vb["y"]
                    samp_y = torch.where(vy < -0.5, vy.new_tensor(0),
                                         torch.where(vy >= 0.5, vy.new_tensor(2), vy.new_tensor(1))).long()
                else:
                    samp_y = vb["y"]
                meta_cell_sampler = BalancedCellSampler(vb["batch"], samp_y, full_mask,
                                                        cap=cfg.train.meta_val_cap)
                print(f"[train] metalearn ON (SKEMPI reweighting meta-val, per-step balanced "
                      f"cap K={cfg.train.meta_val_cap}): {len(meta_val_items)} complexes / "
                      f"{vb['num_nodes']} nodes / {meta_cell_sampler.n_cells} candidate cells, "
                      f"meta_lr={cfg.train.meta_lr}", flush=True)
            else:
                # NO class balancing: FULL leak-free SKEMPI mask every step (destab-heavy).
                print(f"[train] metalearn ON (SKEMPI reweighting meta-val, FULL mask, NO class "
                      f"balancing): {len(meta_val_items)} complexes / {vb['num_nodes']} nodes / "
                      f"{int(full_mask.sum())} cells, meta_lr={cfg.train.meta_lr}", flush=True)
        elif cfg.train.meta_val_batch <= 0:
            vb = to_device(collate(meta_val_items), device)
            full_mask = mode_mask(vb["mask"], mode)
            meta_val_full = (vb, full_mask)
            _src = "DMS+SKEMPI" if meta_source == "dms+skempi" else "DMS"
            if cfg.train.metaval_refshift:
                if not cont_mode:
                    raise ValueError("metaval_refshift requires a continuous meta-val "
                                     "(reg/distribution label_mode)")
                _spec = load_or_build_spec(cfg.train.metaval_refshift_spec,
                                           mult=cfg.train.metaval_refshift_mult,
                                           cap=cfg.train.metaval_refshift_cap,
                                           kd_max=cfg.train.metaval_refshift_kdmax)
                refshift_sampler = RefShiftSampler(vb, full_mask, _spec, device,
                                                   temp=cfg.train.metaval_refshift_temp)
                print(f"[train] meta-val REFSHIFT ON (cap={cfg.train.metaval_refshift_cap}, "
                      f"mult={cfg.train.metaval_refshift_mult}x, kd<{cfg.train.metaval_refshift_kdmax}nM, "
                      f"T={cfg.train.metaval_refshift_temp}): {refshift_sampler.K} re-referenced "
                      f"residues / {_spec['n_nodes']} in spec ({refshift_sampler.n_skipped} skipped); "
                      f"fresh draw each step", flush=True)
            if cfg.train.meta_val_stab_balance:
                # per-complex 1:1: all stabilizer (class 0) cells + fresh equal-count random
                # destabilizer (class n-1) subset each step. Re-drawn per step in the loop.
                meta_cell_sampler = StabBalancedSampler(
                    vb["batch"], vb["y"], full_mask, stab_cls=0,
                    other_cls=cfg.model.n_classes - 1)
                print(f"[train] metalearn ON ({_src} meta-val, per-step STAB-BALANCED: all "
                      f"stab + equal random destab per complex): {meta_cell_sampler.n_stab} "
                      f"stab cells over {meta_cell_sampler.n_graphs_with_stab} complexes, "
                      f"{len(meta_val_items)} total, meta_lr={cfg.train.meta_lr}", flush=True)
            else:
                print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): full "
                      f"{_src} val batch = {len(meta_val_items)} complexes / {vb['num_nodes']} "
                      f"nodes, meta_lr={cfg.train.meta_lr}", flush=True)
        else:
            print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): sampling "
                  f"{cfg.train.meta_val_batch} DMS complexes/step, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)

    # Class-balance the META-VAL (reweighting target) loss. The DMS val set is imbalanced
    # (~18% stabilizer at the ΔΔG=0 cut), so a plain MEAN meta-loss is majority-dominated -> the L2RW
    # weights get biased toward the destabilizer majority, re-starving the stabilizer signal
    # even when TRAIN is balanced. inverse-freq alpha from the VAL distribution makes both
    # classes contribute equally to the reweighting target (TRAIN alpha stays separate/off).
    meta_val_alpha_vec = None
    if (use_metalearn and cfg.train.meta_val_alpha and not cfg.train.meta_val_stab_balance
            and not cont_mode):                      # reg/distribution: continuous y, no class weighting
        if meta_val_full is not None:
            _vy, _vm = meta_val_full[0]["y"], meta_val_full[1].bool()
        else:                                  # sampled case: count over the full item set
            _vb = to_device(collate(meta_val_items), device)
            _vy, _vm = _vb["y"], mode_mask(_vb["mask"], mode).bool()
        _vc = [int((_vy[_vm] == k).sum()) for k in range(cfg.model.n_classes)]
        # FULL inverse-freq (power=1.0) -> equal per-class contribution to the meta target,
        # fully counteracting the ~82% destabilizer majority (the point of this balancing).
        meta_val_alpha_vec = inverse_freq_alpha(_vc, cfg.model.n_classes, device, power=1.0)
        print(f"[train] meta-val class balancing ON (meta_val_alpha): val counts {_vc} -> "
              f"alpha {[round(x, 3) for x in meta_val_alpha_vec.tolist()]}", flush=True)

    # Meta-Weight-Net (Shu et al. 2019): persistent loss->weight MLP + its own optimizer.
    wnet = opt_w = None
    if use_metalearn and cfg.train.meta_method == "mwnet":
        wnet = MetaWeightNet(cfg.train.meta_wnet_hidden).to(device)
        opt_w = torch.optim.Adam(wnet.parameters(), lr=cfg.train.meta_wnet_lr)
        print(f"[train] meta_method=MW-Net (Shu 2019): hidden={cfg.train.meta_wnet_hidden}, "
              f"wnet_lr={cfg.train.meta_wnet_lr}, alpha(meta_lr)={cfg.train.meta_lr}", flush=True)
    elif use_metalearn and cfg.train.meta_method == "ieg":
        print(f"[train] meta_method=IEG (Zhang 2020): re-weight+re-label, warmup={cfg.train.ieg_warmup_epochs}, "
              f"n_aug={cfg.train.ieg_n_aug}, temp={cfg.train.ieg_temp}, lambda0={cfg.train.ieg_lambda_init}, "
              f"mixup={cfg.train.ieg_use_mixup}", flush=True)
    elif use_metalearn:
        print(f"[train] meta_method=L2RW (Ren 2018)", flush=True)

    # Weights & Biases (per-step + per-epoch loss/metrics tracking)
    wb = None
    if cfg.wandb.enabled:
        try:
            import wandb
            wb = wandb.init(project=cfg.wandb.project, name=run_id,
                            mode=cfg.wandb.mode, dir=str(run_dir),
                            config={**cfg_dict, "run_id": run_id,
                                    "n_train": len(ds), "class_counts": counts,
                                    "n_params": n_params})
            wandb.define_metric("step")
            wandb.define_metric("train/step_loss", step_metric="step")
            wandb.define_metric("epoch")
            wandb.define_metric("*", step_metric="epoch")
            print(f"[train] wandb: {wb.url if hasattr(wb, 'url') else cfg.wandb.mode}",
                  flush=True)
        except Exception as e:
            print(f"[train] wandb init failed ({e}); continuing without", flush=True)
            wb = None

    history = []
    best_score, best_epoch, since = -1.0, -1, 0
    # companion tracker: when selecting by a non-spearman metric, ALSO keep the spearman-best
    # checkpoint from the SAME trajectory (best_spearman.pt) so the two are comparable.
    save_companion_sp = (use_dms_val and not use_dg_head and not cfg.train.select_skempi
                         and cfg.train.select_metric != "spearman")
    best_sp_score, best_sp_epoch = -1e9, -1
    # ALWAYS-ON champions (distribution/reg mode): the epoch that peaks val AVG per-antibody Spearman
    # and the epoch that peaks val AVG EF@10% at ΔΔG<-0.55 -> best_avg_spearman.pt / best_ef.pt.
    # Tracked on the SAME source as selection (held-out test if select_on=test, else meta/val).
    best_avgsp_score, best_avgsp_epoch = -1e9, -1
    best_ef_score, best_ef_epoch = -1e9, -1
    gstep = 0
    eval_model = ema_model if use_sgn else model   # SGN: evaluate/select on the EMA teacher net

    # per-step reference-shift of the FoldX TRAIN batch (independent of metalearn; applies in every
    # step path). Selected antibody residues' ddGs/aa_idx are re-referenced to a fresh top-ddG +
    # BLOSUM-weighted ref each step (TrainRefShiftSampler), mirroring the meta-val augmentation.
    train_refshift_sampler = None
    if cfg.train.train_refshift:
        if not cont_mode:
            raise ValueError("train_refshift requires a continuous label_mode (reg/distribution)")
        _tspec = cfg.train.train_refshift_spec or str(C.CACHE_DIR / "train_shift_spec.json")
        train_refshift_sampler = TrainRefShiftSampler(
            _tspec, device, temp=cfg.train.metaval_refshift_temp,
            top_frac=cfg.train.train_refshift_top_frac)
        print(f"[train] TRAIN REFSHIFT ON (spec={_tspec}, {train_refshift_sampler.n_cid} complexes, "
              f"top_frac={cfg.train.train_refshift_top_frac}, T={cfg.train.metaval_refshift_temp}): "
              f"fresh top-ddG+BLOSUM ref each step on the FoldX train batch", flush=True)

    for epoch in range(cfg.train.epochs):
        model.train()
        if train_sampler is not None:          # re-draw 1 member/cluster for this epoch
            train_sampler.set_epoch(epoch)
        ds.set_epoch(epoch)                    # re-draw per-cid label-source choice this epoch
        ds._mixing = ((label_source == "foldx+baddg") or (mix_caches is not None)
                      or (crowd_teachers is not None))  # mix/crowd-multi ONLY in train loop
        if label_source == "foldx+baddg":      # sanity: realized split this epoch (no graph loads)
            _nb = sum(1 for c, ok in ds.mix_avail.items() if ok and ds._coin(c) < ds.mix_prob)
            _na = sum(1 for ok in ds.mix_avail.values() if ok)
            print(f"[mix] epoch {epoch}: {_nb}/{_na} avail -> BA-DDG, {_na - _nb} -> FoldX; "
                  f"{len(ds.paths) - _na} no-baddg always-FoldX", flush=True)
        elif mix_caches is not None and epoch == 0:  # sanity: realized multi-source split (generic)
            from collections import Counter
            _cnt = Counter()
            for c, av in ds.mix_avail_multi.items():
                k = min(int(ds._coin(c) * len(av)), len(av) - 1) if av else 0
                _cnt[av[k].parent.name] += 1
            print(f"[mix3] epoch 0 realized split by source cache: {dict(_cnt)}", flush=True)
        sub_rng = np.random.default_rng(cfg.train.seed * 7919 + epoch) if subsample_on else None
        tot, nb = 0.0, 0
        w_sum, wz_sum, w_n = 0.0, 0.0, 0     # L2RW/MW-Net per-epoch weight stats (collapse watch)
        for batch in loader:
            b = to_device(batch, device)
            if train_refshift_sampler is not None:
                # fresh per-step reference-shift of the FoldX train batch (input aa_idx + label)
                ts_rng = np.random.default_rng(cfg.train.seed * 40_503_103 + gstep)
                _y, _aa, _m = train_refshift_sampler.apply(b, ts_rng)
                b = {**b, "y": _y, "aa_idx": _aa, "mask": _m}
            eff_mask = mode_mask(b["mask"], mode)
            if subsample_on:                       # per-complex stab subsampling (re-drawn each epoch)
                _dbg = epoch == 0 and nb == 0
                _pre = int(eff_mask.sum().item()) if _dbg else 0
                eff_mask = stab_subsample_mask(b["y"], eff_mask, b["batch"], subsample_frac,
                                               cfg.train.stab_subsample_thresh, sub_rng)
                if _dbg:
                    _post = int(eff_mask.sum().item())
                    _stab = int(((b["y"] < cfg.train.stab_subsample_thresh) & (eff_mask > 0)).sum().item())
                    print(f"[subsample] ep0 batch0: labeled {_pre} -> {_post} cells "
                          f"({_stab} stab = {100*_stab/max(_post,1):.1f}%)", flush=True)
            # per-step auxiliary ranking-loss closure: maps a forward's head output -> the
            # weighted ListMLE term on THIS batch's labelled cells. Re-seeded per step (fresh
            # lists) and reused by whichever step path runs (standard/L2RW/MW-Net/SGN). None = off.
            aux_loss_fn = None
            if ranking_on and not ranking_main_on:      # OLD additive ListMLE auxiliary only
                rk_rng = np.random.default_rng(cfg.train.seed * 6_700_417 + gstep)
                def aux_loss_fn(logits, bb, _mask=eff_mask, _rng=rk_rng):
                    return cfg.train.ranking_loss_weight * listwise_ranking_loss(
                        pred_ddg_fn(logits), bb["y"], _mask, bb["batch"],
                        n_lists=cfg.train.ranking_n_lists, list_size=cfg.train.ranking_list_size,
                        min_list=cfg.train.ranking_min_list, gap=cfg.train.ranking_gap,
                        anchor_thresh=cfg.train.ranking_anchor_thresh,
                        anchor_fallback=cfg.train.ranking_anchor_fallback, rng=_rng)
            if stab_rank_on:                            # STAB-TAIL ranking aux (composes with any above)
                _prev_aux = aux_loss_fn
                def aux_loss_fn(logits, bb, _mask=eff_mask, _prev=_prev_aux):
                    srl = cfg.train.stab_rank_weight * masked_stab_rank_loss(
                        logits, bb["y"], _mask, bb["batch"], centers=dist_centers,
                        thresh=cfg.train.stab_rank_thresh, margin=cfg.train.stab_rank_margin,
                        neg_cap=cfg.train.stab_rank_neg_cap)
                    return srl if _prev is None else _prev(logits, bb) + srl
            if wpp_on:                                  # WITHIN-POSITION pairwise-diff aux (composes with above)
                _prev_aux_wpp = aux_loss_fn
                def aux_loss_fn(logits, bb, _mask=eff_mask, _prev=_prev_aux_wpp):
                    wl = cfg.train.wpp_weight * within_position_pair_loss(
                        logits, bb["y"], _mask, centers=dist_centers,
                        lo=cfg.data.dist_lo, hi=cfg.data.dist_hi, beta=cfg.train.wpp_beta)
                    return wl if _prev is None else _prev(logits, bb) + wl
            if ddgsrc_rank_on:                          # DDGSRC within-complex ranking (composes with above)
                _prev_aux_ds = aux_loss_fn
                def aux_loss_fn(logits, bb, _prev=_prev_aux_ds):
                    if "rank_mask" not in bb:
                        return _prev(logits, bb) if _prev is not None else logits.sum() * 0.0
                    rl = cfg.train.ddgsrc_rank_weight * masked_within_complex_rank_loss(
                        ddgsrc_pred_ddg_fn(logits), bb["y"], bb["rank_mask"], bb.get("binding"),
                        bb["batch"], tau=cfg.train.ddgsrc_rank_tau, gap=cfg.train.ddgsrc_rank_gap,
                        gap_cap=cfg.train.ddgsrc_rank_gap_cap,
                        nonbinder_cap=cfg.train.ddgsrc_rank_nonbinder_cap,
                        min_variants=cfg.train.ddgsrc_rank_min_variants)
                    return rl if _prev is None else _prev(logits, bb) + rl
            wstats = None
            out = None
            if use_metalearn:
                if meta_cell_sampler is not None:
                    # SKEMPI: fixed batch, fresh per-step balanced loss mask
                    vb = meta_val_full[0]
                    rng_mv = np.random.default_rng(cfg.train.seed * 1_000_003 + gstep)
                    vmask = meta_cell_sampler.sample(rng_mv)
                elif cfg.train.meta_val_batch <= 0:
                    vb, vmask = meta_val_full
                    if refshift_sampler is not None:
                        # fresh per-step reference-shift: re-reference <=cap residues/CDR. Consistent
                        # (input+label): the node's native residue (aa_idx) becomes the drawn ref AND
                        # the ddG target shifts by -ddG(ref). IF logits (backbone) / coords (CA) unchanged.
                        rs_rng = np.random.default_rng(cfg.train.seed * 2_654_435_761 + gstep)
                        y_s, vmask, aaidx_s = refshift_sampler.apply(rs_rng)
                        vb = {**vb, "y": y_s, "aa_idx": aaidx_s}
                else:
                    k = min(cfg.train.meta_val_batch, len(meta_val_items))
                    sel = [meta_val_items[i] for i in
                           np.random.choice(len(meta_val_items), k, replace=False)]
                    vb = to_device(collate(sel), device)
                    vmask = mode_mask(vb["mask"], mode)
                if subsample_on and meta_cell_sampler is None:
                    # apply the SAME per-complex stab subsampling to the meta-VAL mask (on DMS ΔΔG)
                    # so L2RW's meta-objective is stab-focused too (upweight is already in loss_fn).
                    vmask = stab_subsample_mask(vb["y"], vmask, vb["batch"], subsample_frac,
                                                cfg.train.stab_subsample_thresh, sub_rng)
                if cfg.train.meta_method == "ieg":
                    # IEG (Zhang 2020): re-weight + re-label with CA-jitter consistency pseudo-labels.
                    # First ieg_warmup_epochs run the standard step (out stays None) so g(x) is sane.
                    if epoch >= cfg.train.ieg_warmup_epochs:
                        # v2 manifold mixup: sample a small probe subset (leak-free -- meta_val_items =
                        # DMS meta_cids + leak-free SKEMPI) to pool with the train batch in embedding space.
                        mixup_probe = None
                        if cfg.train.ieg_use_mixup and int(cfg.train.ieg_mixup_probe_k) > 0:
                            rng_mx = np.random.default_rng(cfg.train.seed * 20_000_003 + gstep)
                            kmx = min(int(cfg.train.ieg_mixup_probe_k), len(meta_val_items))
                            sel = [meta_val_items[i] for i in
                                   rng_mx.choice(len(meta_val_items), kmx, replace=False)]
                            b_p = to_device(collate(sel), device)
                            mixup_probe = (b_p, mode_mask(b_p["mask"], mode))
                        out = ieg_step(model, b, eff_mask, vb, vmask, loss_fn,
                                       opt, cfg, alpha, val_alpha=meta_val_alpha_vec,
                                       mixup_probe=mixup_probe)
                elif cfg.train.meta_method == "mwnet":
                    out = mwnet_step(model, wnet, b, eff_mask, vb, vmask, loss_fn,
                                     opt, opt_w, cfg, alpha, aux_loss_fn=aux_loss_fn)
                elif ranking_main_on:
                    # ListNet is the MAIN objective under L2RW: per-complex ListNet is the reweighted
                    # base and the clean DMS meta-val is ListNet too. If NOT ce_free, a distribution_ce
                    # anchor is added AFTER reweighting, dynamically rescaled to value ListNet:CE=ratio:1.
                    _ce_aux = None if ranking_ce_free else (
                        lambda lg, bb, m: loss_fn(lg, bb["y"], m, gamma=cfg.train.gamma, alpha=alpha))
                    out = reweight_step(model, b, eff_mask, vb, vmask, loss_fn,
                                        opt, cfg, alpha,
                                        base_fn=listnet_base_fn, val_loss_override=listnet_mean_fn,
                                        ce_aux_fn=_ce_aux, ce_ratio=float(cfg.train.ranking_main_ratio))
                else:
                    out = reweight_step(model, b, eff_mask, vb, vmask, loss_fn,
                                        opt, cfg, alpha,   # None if batch has no labels
                                        # val-distribution alpha (class-balances the imbalanced
                                        # meta-val target); None when meta_val_alpha is off.
                                        val_alpha=meta_val_alpha_vec, aux_loss_fn=aux_loss_fn)
            if out is not None:
                lv, wmean, wzero = out
                wstats = (wmean, wzero)
                w_sum += wmean; wz_sum += wzero; w_n += 1     # accumulate for per-epoch weight report
            elif use_sgn:
                # SGN step: heteroscedastic Gaussian NLL on the EMA-shifted FoldX target.
                mu, logvar = model(b, return_var=True)        # [N,20,1], [N,20]
                with torch.no_grad():
                    mu_ema = ema_model(b).reshape(b["y"].shape)   # [N,20] teacher mean
                t = b["y"]
                w = 1.0 - cfg.train.sgn_alpha ** epoch        # 0 at epoch 0 -> grows toward 1
                t_shift = t - w * (t - mu_ema)                # = α^e·t + (1-α^e)·μ_EMA
                loss = masked_sgn_nll_loss(mu, logvar, t_shift, eff_mask,
                                           logvar_min=cfg.train.sgn_logvar_min,
                                           logvar_max=cfg.train.sgn_logvar_max)
                if aux_loss_fn is not None:      # aux ranking term on the SGN mean head (mu = E[ΔΔG])
                    loss = loss + aux_loss_fn(mu, b)
                if not torch.isfinite(loss):     # fail fast -- do NOT silently skip
                    raise RuntimeError(
                        f"non-finite SGN loss ({loss.item()}) at epoch {epoch} step "
                        f"{gstep+1}; aborting (cids in batch: {batch['cids'][:8]})")
                opt.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                opt.step()
                with torch.no_grad():            # EMA weight update (teacher tracks student)
                    d = cfg.train.sgn_ema_decay
                    for ep_, p in zip(ema_model.parameters(), model.parameters()):
                        ep_.mul_(d).add_(p.detach(), alpha=1.0 - d)
                lv = float(loss.item())
            elif mixture_on:
                # teacher_mixture step: one forward -> distogram logits; the target is ONE combined
                # distribution per cell = availability-weighted MEAN of the 4 teachers' (scale-aligned)
                # soft-bin distograms. CE against that fixed mixture (= de-randomised 4-mix switching).
                logits = model(b)                                     # [N,20,d]
                ym, mm = b["y_multi"], b["mask_multi"]                # [N,K,20]
                mus, sds, ref_mu, ref_sd = mix_align_t
                base_mask = eff_mask                                  # [N,20] (FoldX mask, post mode/subsample)
                valid = base_mask.reshape(-1).bool()                  # [N*20]
                dd = logits.shape[-1]
                qbar = wsum = None
                for t in range(ym.shape[1]):
                    yt = (ym[:, t, :] - mus[t]) / sds[t] * ref_sd + ref_mu          # aligned [N,20]
                    dist_t = soft_bin_target(yt, base_mask, lo=cfg.data.dist_lo,
                                             hi=cfg.data.dist_hi, d=dd)             # [M,d] (base-valid order)
                    at = mm[:, t, :].reshape(-1)[valid].unsqueeze(1)               # [M,1] teacher availability
                    qbar = at * dist_t if qbar is None else qbar + at * dist_t
                    wsum = at.clone() if wsum is None else wsum + at
                qbar = qbar / wsum.clamp(min=1.0)                     # per-cell mean over present teachers
                loss = masked_distribution_ce_target(logits, qbar, base_mask)
                if not torch.isfinite(loss):     # fail fast -- do NOT silently skip
                    raise RuntimeError(
                        f"non-finite mixture loss ({loss.item()}) at epoch {epoch} step "
                        f"{gstep+1}; aborting (cids in batch: {batch['cids'][:8]})")
                opt.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                opt.step()
                lv = float(loss.item())
            elif crowd_on:
                # Crowd-layer step: one forward -> distogram logits; every teacher supervises the
                # SAME logits through its affine-corrected label (soft-bin CE), averaged over the
                # teachers present in this batch. z (=logits) is the shared debiased bottleneck.
                logits = model(b)                                     # [N,20,d]
                ym, mm = b["y_multi"], b["mask_multi"]                # [N,K,20]
                K = ym.shape[1]
                terms, present = [], 0
                for t in range(K):
                    if float(mm[:, t, :].sum()) == 0.0:               # teacher absent from this batch
                        continue
                    yc = model.crowd_correct(ym[:, t, :], t)          # affine-corrected target [N,20]
                    terms.append(crowd_ce_fn(logits, yc, mm[:, t, :], gamma=cfg.train.gamma, alpha=alpha))
                    present += 1
                loss = torch.stack(terms).mean() if terms else logits.sum() * 0.0
                if not torch.isfinite(loss):     # fail fast -- do NOT silently skip
                    raise RuntimeError(
                        f"non-finite crowd loss ({loss.item()}) at epoch {epoch} step "
                        f"{gstep+1}; aborting (cids in batch: {batch['cids'][:8]})")
                opt.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                opt.step()
                lv = float(loss.item())
            else:
                # standard ddG mean-loss step (baseline path, and meta empty-batch fallback)
                pred = model(b)
                if ranking_ce_free:
                    # ListNet is the SOLE loss (no CE at all): mean ListNet over the batch's complexes.
                    loss = listnet_mean_fn(pred, b, eff_mask)
                elif ranking_main_on:
                    # ListNet is MAIN; distribution_ce is AUX, rescaled EVERY step from the two
                    # losses' DETACHED magnitudes so the ACTUAL contributed values are exactly
                    # ratio:1 (ListNet:CE). w_ce = (1/ratio)·|L_listnet| / |L_ce|.
                    l_ce = loss_fn(pred, b["y"], eff_mask, gamma=cfg.train.gamma, alpha=alpha)
                    l_ln = listnet_ranking_loss(
                        pred_ddg_fn(pred), b["y"], eff_mask, b["batch"],
                        tau_pred=cfg.train.listnet_tau_pred,
                        tau_true=cfg.train.listnet_tau_true,
                        min_list=cfg.train.ranking_min_list)
                    w_ce = (l_ln.detach() / (float(cfg.train.ranking_main_ratio)
                                             * (l_ce.detach() + 1e-8)))
                    loss = l_ln + w_ce * l_ce
                    if epoch == 0 and nb == 0:   # sanity: confirm realized value ratio == ratio:1
                        _c_ln, _c_ce = float(l_ln), float(w_ce * l_ce)
                        print(f"[ranking-main] ep0 b0: L_listnet={float(l_ln):.4f} L_ce={float(l_ce):.4f} "
                              f"w_ce={float(w_ce):.4f} -> contrib ListNet={_c_ln:.4f} : CE={_c_ce:.4f} "
                              f"(ratio {_c_ln/max(_c_ce,1e-8):.2f}:1)", flush=True)
                else:
                    loss = loss_fn(pred, b["y"], eff_mask,
                                   gamma=cfg.train.gamma, alpha=alpha)
                    if aux_loss_fn is not None:  # aux ranking term reuses this forward's output
                        loss = loss + aux_loss_fn(pred, b)
                if not torch.isfinite(loss):     # fail fast -- do NOT silently skip
                    raise RuntimeError(
                        f"non-finite loss ({loss.item()}) at epoch {epoch} step "
                        f"{gstep+1}; aborting (cids in batch: {batch['cids'][:8]})")
                opt.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                opt.step()
                lv = float(loss.item())
            tot += lv; nb += 1
            gstep += 1
            if wb is not None:                       # per-STEP loss
                wlog = {"step": gstep, "train/step_loss": lv,
                        "train/lr": sched.get_last_lr()[0], "epoch": epoch}
                if wstats is not None:               # learned-weight distribution (Fig.3)
                    wlog["train/w_mean"], wlog["train/w_frac_zero"] = wstats
                wb.log(wlog)

        # dG ranking pass: build cross-cluster pairs (one rep / (ab,ag) group, re-drawn
        # over rounds), then margin-rank them so the scalar score tracks binding strength.
        dg_train_loss_val = None
        if use_dg_head:
            rng_tr = np.random.default_rng(cfg.train.seed * 7919 + epoch)
            group_ag = {g: g[1] for g in dg_train_groups}     # (ab,ag) -> ag_cluster
            inter = match_pairs(dg_train_groups, dg_train_value, dg_train_gap,
                                cfg.train.dg_match_rounds, rng_tr, group_ag=group_ag)
            intra = match_intra_pairs(dg_train_groups, group_ag, dg_train_value, dg_train_gap,
                                      cfg.train.dg_intra_per_cluster, rng_tr)
            if epoch == 0:
                print(f"[train] dG pairs/epoch: inter(cross-antigen)={len(inter)} "
                      f"intra(within-antigen, <=K={cfg.train.dg_intra_per_cluster})={len(intra)}",
                      flush=True)
            pairs = inter + intra
            rng_tr.shuffle(pairs)
            if cfg.train.dg_max_pairs:
                pairs = pairs[:cfg.train.dg_max_pairs]
            dg_train_loss_val = dg_ranking_pass(
                model, pairs, dg_train_value, device, opt,
                margin=cfg.train.dg_margin, batch_pairs=cfg.train.dg_batch_pairs,
                with_atoms=cfg.model.use_atom_graph, with_esm=cfg.model.use_esm,
                epoch=epoch, weight=cfg.train.dg_loss_weight)
        sched.step()

        ds._mixing = False                     # eval_loader shares ds: freeze train-metric to FoldX
        tr = foldx_metrics(eval_model, eval_loader, device, mode=mode, reg=reg_mode, dist=dist_lh)
        rec = {"epoch": epoch, "loss": tot / max(nb, 1),
               "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"]}
        hm = None
        dgv = dgt = None
        if use_dms_val:
            vm = evaluate(eval_model, meta_cids, by_cid, device, mode=mode, reg=reg_mode, dist=dist_lh)
            ad = vm.get("auroc_destab_vs_rest")
            asb = vm.get("auroc_stab_vs_rest")
            rec.update(val_macro_f1=vm["macro_f1"], val_acc=vm["accuracy"],
                       val_auroc_destab=ad, val_auroc_stab=asb, val_spearman=vm.get("spearman"),
                       val_enrich=vm.get("enrich_ef10"), val_enrich_n=vm.get("enrich_n_targets"),
                       val_ef10_05=vm.get("enrich_ef10_05"), val_ef10_10=vm.get("enrich_ef10_10"),
                       # PER-ANTIBODY values, not just their means: with these in history.json a
                       # leak-free OOF epoch curve (avg per-ab Spearman + per-ab EF, pooled over the
                       # 5 folds) is a pure post-hoc read of the logs -- no per-epoch checkpoints and
                       # no second forward pass. `val_*` is the reduced meta-val the arm actually
                       # owns, so it also supplies the honest (own-data) epoch-selection protocol.
                       val_avg_spearman=vm.get("avg_spearman"),
                       val_per_ab_spearman=vm.get("per_ab_spearman"))
            if test_cids:                          # leak-free held-out TEST, watched each epoch
                hm = evaluate(eval_model, test_cids, test_by_cid, device, mode=mode,
                              source=test_eval_src, reg=reg_mode, dist=dist_lh)
                rec.update(test_macro_f1=hm["macro_f1"], test_acc=hm["accuracy"],
                           test_auroc_destab=hm.get("auroc_destab_vs_rest"),
                           test_auroc_stab=hm.get("auroc_stab_vs_rest"),
                           test_spearman=hm.get("spearman"),
                           test_enrich=hm.get("enrich_ef10"),
                           test_ef10_05=hm.get("enrich_ef10_05"),
                           test_ef10_10=hm.get("enrich_ef10_10"),
                           # the held-out fold's PER-ANTIBODY values -> the OOF curve (see the
                           # val_per_ab_spearman note above)
                           test_avg_spearman=hm.get("avg_spearman"),
                           test_per_ab_spearman=hm.get("per_ab_spearman"),
                           test_ef_per_cid_05=hm.get("enrich_per_cid_05"),
                           test_ef_per_cid_10=hm.get("enrich_per_cid_10"))
        if use_dg_head:
            # dG eval: Spearman(score, log Kd) over one rep / (ab,ag) group + pairwise
            # ranking accuracy on the matched cross-cluster pairs (re-sampled each epoch).
            rng = np.random.default_rng(cfg.train.seed * 100003 + epoch)
            dgv = dg_rank_eval(model, dg_val_groups, dg_val_value, device, rng,
                               min_gap=dg_val_gap, rounds=cfg.train.dg_match_rounds,
                               batch_size=cfg.train.batch_size,
                               with_atoms=cfg.model.use_atom_graph, with_esm=cfg.model.use_esm)
            rec.update(val_dg_spearman=dgv["spearman"], val_dg_rank_acc=dgv["rank_acc"],
                       val_dg_rank_acc_intra=dgv["rank_acc_intra"], val_dg_n=dgv["n"])
            if dg_test_groups:                     # leak-free held-out dG, watched each epoch
                dgt = dg_rank_eval(model, dg_test_groups, dg_val_value, device, rng,
                                   min_gap=dg_val_gap, rounds=cfg.train.dg_match_rounds,
                                   batch_size=cfg.train.batch_size,
                                   with_atoms=cfg.model.use_atom_graph, with_esm=cfg.model.use_esm)
                rec.update(test_dg_spearman=dgt["spearman"], test_dg_rank_acc=dgt["rank_acc"],
                           test_dg_rank_acc_intra=dgt["rank_acc_intra"])
        skempi_rho = None
        if cfg.train.select_skempi:                # eval on the leak-free SKEMPI AB/AG set (643)
            from bench.skempi_eval import skempi_pooled_spearman
            skempi_rho = skempi_pooled_spearman(model, device, want_esm=cfg.model.use_esm)
            rec.update(skempi_spearman=skempi_rho)
        # checkpoint-selection score (also drives early-stop): dG-affinity Spearman when the
        # dG head is on -- held-out TEST fold if select_on=="test" (else VAL fold); else the
        # DMS ddG selection (meta-val by default, held-out if select_on=="test").
        if cfg.train.select_skempi:                # SKEMPI pooled Spearman drives selection
            score = skempi_rho if (skempi_rho is not None and skempi_rho == skempi_rho) else -1.0
        elif use_dg_head:
            dgsel = dgt if (cfg.train.select_on == "test" and dgt is not None) else dgv
            score = dgsel["spearman"] if dgsel["spearman"] == dgsel["spearman"] else -1.0  # NaN-safe
        elif use_dms_val:
            src = hm if (cfg.train.select_on == "test" and hm is not None) else vm
            sad = src.get("auroc_destab_vs_rest")
            sas = src.get("auroc_stab_vs_rest")
            saur = [x for x in (sad, sas) if x is not None]
            _sp = src.get("spearman")
            _en = src.get("enrich_ef10")
            sel = {"macro_f1": src["macro_f1"], "acc": src["accuracy"],
                   "auroc_destab": sad if sad is not None else 0.0,
                   "auroc_stab": sas if sas is not None else 0.0,
                   "mean_auroc": (sum(saur) / len(saur)) if saur else 0.0,
                   "spearman": _sp if (_sp is not None and _sp == _sp) else -1.0,
                   # per-target MEAN stab-enrichment EF@10% (exp ΔΔG<-0.5); NaN -> -1
                   "enrich": _en if (_en is not None and _en == _en) else -1.0}  # NaN-safe
            score = sel[cfg.train.select_metric]
        else:
            score = tr["macro_f1"]
        history.append(rec)

        def _f(x):
            return f"{x:.3f}" if x is not None else "n/a"
        msg = (f"[train] ep {epoch:3d} loss {rec['loss']:.4f} "
               f"trainF1 {tr['macro_f1']:.3f} acc {tr['acc']:.3f}")
        if w_n > 0:                          # L2RW/MW-Net weight health (w0=frac-zero; ->1 = collapse)
            rec["w_mean"] = w_sum / w_n
            if cfg.train.meta_method == "ieg":   # IEG: 2nd stat is lambda keep-fraction (1=keep orig label)
                rec["ieg_lambda_keep"] = wz_sum / w_n
                msg += f" [Lw mean={w_sum/w_n:.3f} keep={wz_sum/w_n:.2f}]"
            else:
                rec["w_frac_zero"] = wz_sum / w_n
                msg += f" [Lw mean={w_sum/w_n:.3f} w0={wz_sum/w_n:.2f}]"
        if use_dms_val:
            msg += (f" | valAcc {vm['accuracy']:.3f} valF1 {vm['macro_f1']:.3f} "
                    f"AUROCdestab {_f(ad)} AUROCstab {_f(asb)}")
            if cont_mode:
                msg += f" valRho {_f(vm.get('spearman'))} valMAE {_f(vm.get('ordinal_mae'))}"
            if vm.get("enrich_ef10_05") is not None:    # per-epoch EF@10% at the stab thresholds
                msg += (f" valEF@10[<-.5 {_f(vm.get('enrich_ef10_05'))} <-.55 "
                        f"{_f(vm.get('enrich_ef10_055'))} <-1 {_f(vm.get('enrich_ef10_10'))}]")
            if hm is not None:
                msg += (f" || TESTf1 {hm['macro_f1']:.3f} TESTacc {hm['accuracy']:.3f} "
                        f"TESTaurocD {_f(hm.get('auroc_destab_vs_rest'))}")
                if cont_mode:
                    msg += (f" TESTaurocS {_f(hm.get('auroc_stab_vs_rest'))} "
                            f"TESTrho {_f(hm.get('spearman'))}")
                if hm.get("enrich_ef10_05") is not None:   # tracked every epoch: EF@10% at -0.5 and -1.0
                    msg += (f" TESTEF@10[<-.5 {_f(hm.get('enrich_ef10_05'))}(nT{hm.get('enrich_n_05')}) "
                            f"<-1 {_f(hm.get('enrich_ef10_10'))}(nT{hm.get('enrich_n_10')})]")
        if dgv is not None:
            msg += (f" | dGtrLoss {dg_train_loss_val:.3f} dGvalRho {_f(dgv['spearman'])} "
                    f"rankAcc(inter/intra) {_f(dgv['rank_acc'])}/{_f(dgv['rank_acc_intra'])}")
            if dgt is not None:
                msg += (f" || dG-TESTrho {_f(dgt['spearman'])} "
                        f"rankAcc(inter/intra) {_f(dgt['rank_acc'])}/{_f(dgt['rank_acc_intra'])}")
        if skempi_rho is not None:
            msg += f" || SKEMPIrho {_f(skempi_rho)}"
        print(msg, flush=True)

        if wb is not None:                           # per-EPOCH metrics
            wlog = {"epoch": epoch, "train/epoch_loss": rec["loss"],
                    "train/macro_f1": tr["macro_f1"], "train/acc": tr["acc"]}
            if use_dms_val:
                wlog.update({"val/macro_f1": vm["macro_f1"],
                             "val/acc": vm["accuracy"],
                             "val/ordinal_mae": vm["ordinal_mae"]})
                if vm.get("spearman") is not None:
                    wlog["val/spearman"] = vm["spearman"]
                for k, kk in [("enrich_ef10_05", "val/ef10_lt05"),
                              ("enrich_ef10_10", "val/ef10_lt10")]:
                    if vm.get(k) is not None:
                        wlog[kk] = vm[k]
                for k, kk in [("auroc_destab_vs_rest", "val/auroc_destab"),
                              ("auroc_stab_vs_rest", "val/auroc_stab")]:
                    if vm.get(k) is not None:
                        wlog[kk] = vm[k]
                for cn in vm["per_class"]:        # the 3 ordinal classes
                    wlog[f"val/recall_{cn}"] = vm["per_class"][cn]["recall"]
                    wlog[f"val/precision_{cn}"] = vm["per_class"][cn]["precision"]
                if hm is not None:                   # held-out test curve (leak-free)
                    wlog.update({"test/macro_f1": hm["macro_f1"],
                                 "test/acc": hm["accuracy"],
                                 "test/ordinal_mae": hm["ordinal_mae"]})
                    if hm.get("spearman") is not None:
                        wlog["test/spearman"] = hm["spearman"]
                    for k, kk in [("auroc_destab_vs_rest", "test/auroc_destab"),
                                  ("auroc_stab_vs_rest", "test/auroc_stab"),
                                  ("enrich_ef10_05", "test/ef10_lt05"),
                                  ("enrich_ef10_10", "test/ef10_lt10")]:
                        if hm.get(k) is not None:
                            wlog[kk] = hm[k]
            if dgv is not None:
                wlog.update({"dg/train_loss": dg_train_loss_val,
                             "dg_val/spearman": dgv["spearman"],
                             "dg_val/rank_acc": dgv["rank_acc"],
                             "dg_val/rank_acc_intra": dgv["rank_acc_intra"]})
                if dgt is not None:
                    wlog.update({"dg_test/spearman": dgt["spearman"],
                                 "dg_test/rank_acc": dgt["rank_acc"],
                                 "dg_test/rank_acc_intra": dgt["rank_acc_intra"]})
            wb.log(wlog)

        if cfg.train.save_epoch_ckpts:                # per-epoch snapshot for fixed-epoch OOF analysis
            torch.save({"model_state": eval_model.state_dict(), "model_kwargs": model_kwargs,
                        "epoch": epoch, "config": cfg_dict}, run_dir / f"ep{epoch}.pt")
        # champions tracked on the SAME source as selection (held-out test if select_on=test, else val)
        _sp_src = hm if (cfg.train.select_on == "test" and hm is not None) else vm
        if save_companion_sp:                         # pooled-spearman-best companion (non-spearman select)
            _spn = _sp_src.get("spearman") if _sp_src is not None else None
            if _spn is not None and _spn == _spn and _spn > best_sp_score:
                best_sp_score, best_sp_epoch = float(_spn), epoch
                torch.save({"model_state": eval_model.state_dict(),
                            "model_kwargs": model_kwargs, "epoch": epoch,
                            "score": float(_spn), "select_metric": "spearman",
                            "config": cfg_dict}, run_dir / "best_spearman.pt")
        # ALWAYS-ON champions: epoch peaking val AVG per-antibody Spearman -> best_avg_spearman.pt,
        # and epoch peaking val AVG EF@10% (ΔΔG<-0.55) -> best_ef.pt (distribution/reg mode only).
        if _sp_src is not None:
            _avgsp = _sp_src.get("avg_spearman")
            if _avgsp is not None and _avgsp == _avgsp and _avgsp > best_avgsp_score:
                best_avgsp_score, best_avgsp_epoch = float(_avgsp), epoch
                torch.save({"model_state": eval_model.state_dict(), "model_kwargs": model_kwargs,
                            "epoch": epoch, "score": float(_avgsp), "select_metric": "avg_spearman",
                            "config": cfg_dict}, run_dir / "best_avg_spearman.pt")
            _ef = _sp_src.get("enrich_ef10_055")
            if _ef is not None and _ef == _ef and _ef > best_ef_score:
                best_ef_score, best_ef_epoch = float(_ef), epoch
                torch.save({"model_state": eval_model.state_dict(), "model_kwargs": model_kwargs,
                            "epoch": epoch, "score": float(_ef), "select_metric": "enrich_ef10_055",
                            "config": cfg_dict}, run_dir / "best_ef.pt")
        if score > best_score:
            best_score, best_epoch, since = score, epoch, 0
            # SGN: persist the EMA teacher (the eval/test net); else the trained model.
            torch.save({"model_state": eval_model.state_dict(),
                        "model_kwargs": model_kwargs, "epoch": epoch,
                        "score": score, "config": cfg_dict}, run_dir / "best.pt")
        else:
            since += 1
            if since >= cfg.train.patience:
                print(f"[train] early stop at epoch {epoch} "
                      f"(best {best_score:.3f} @ {best_epoch})")
                break

    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    if use_dg_head:
        sel_name = (f"dG-affinity {'held-out-TEST' if cfg.train.select_on == 'test' else 'VAL'} "
                    f"Spearman")
    elif use_dms_val:
        sel_name = (f"held-out-test {cfg.train.select_metric}"
                    if cfg.train.select_on == "test"
                    else f"DMS-val {cfg.train.select_metric}")
    else:
        sel_name = "trainF1"
    print(f"[train] best {sel_name} {best_score:.3f} @ epoch {best_epoch} "
          f"-> {run_dir/'best.pt'}")

    if use_dms_val or use_dg_head:
        ckpt = torch.load(run_dir / "best.pt", map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    vbest = None
    if use_dms_val:
        print("\n=== best model on DMS (ddG) ===")
        vbest = evaluate(model, meta_cids, by_cid, device, mode=mode, reg=reg_mode, dist=dist_lh)
        print_metrics("val(meta)" if test_cids else "val", vbest)
        if test_cids:
            hbest = evaluate(model, test_cids, test_by_cid, device, mode=mode,
                             source=test_eval_src, reg=reg_mode, dist=dist_lh)
            tag = "HELDOUT-test"
            print(f"[{tag}] complexes: {test_cids}")
            print_metrics(tag, hbest)
        else:
            tbest = (evaluate(model, split["test"], by_cid, device, mode=mode, reg=reg_mode, dist=dist_lh)
                     if split.get("test") else None)
            if tbest:
                print_metrics("test", tbest)
        # leak-free DMS report (drop complexes whose antigen >=40% to a SKEMPI antigen),
        # so the SKEMPI-reweighted run is comparable to the leak-free fine-tune eval.
        if meta_source == "skempi" and C.SKEMPI_DMS_EXCLUDE_JSON.exists():
            excl = set(json.loads(C.SKEMPI_DMS_EXCLUDE_JSON.read_text())["exclude_cids"])
            lf = [c for c in meta_cids if c not in excl]
            print(f"\n[DMS leak-free] {len(lf)} complexes (dropped {len(meta_cids)-len(lf)})")
            print_metrics("DMS-leakfree", evaluate(model, lf, by_cid, device, mode=mode))
    dgv = None
    if use_dg_head:
        rng = np.random.default_rng(cfg.train.seed)
        dgv = dg_rank_eval(model, dg_val_groups, dg_val_value, device, rng,
                           min_gap=dg_val_gap, rounds=cfg.train.dg_match_rounds,
                           batch_size=cfg.train.batch_size,
                           with_atoms=cfg.model.use_atom_graph, with_esm=cfg.model.use_esm)
        print(f"\n=== best model on dG (affinity ranking) ===\n[dG val]  "
              f"Spearman {dgv['spearman']:+.3f}  rankAcc inter {dgv['rank_acc']:.3f} "
              f"(p={dgv['n_pairs']}) / intra {dgv['rank_acc_intra']:.3f} "
              f"(p={dgv['n_pairs_intra']})  n {dgv['n']}", flush=True)
        if dg_test_groups:
            dgt = dg_rank_eval(model, dg_test_groups, dg_val_value, device, rng,
                               min_gap=dg_val_gap, rounds=cfg.train.dg_match_rounds,
                               batch_size=cfg.train.batch_size,
                               with_atoms=cfg.model.use_atom_graph, with_esm=cfg.model.use_esm)
            print(f"[dG HELDOUT-test]  Spearman {dgt['spearman']:+.3f}  "
                  f"rankAcc inter {dgt['rank_acc']:.3f} (p={dgt['n_pairs']}) / "
                  f"intra {dgt['rank_acc_intra']:.3f} (p={dgt['n_pairs_intra']})  "
                  f"n {dgt['n']}", flush=True)

    if wb is not None:
        summ = {"best/epoch": best_epoch}
        if vbest is not None:
            summ.update({"best/val_macro_f1": vbest["macro_f1"],
                         "best/val_acc": vbest["accuracy"],
                         "best/val_ordinal_mae": vbest["ordinal_mae"]})
            for k, kk in [("auroc_destab_vs_rest", "best/val_auroc_destab"),
                          ("auroc_stab_vs_rest", "best/val_auroc_stab")]:
                if vbest.get(k) is not None:
                    summ[kk] = vbest[k]
        if use_dg_head and dgv is not None:
            summ["best/dg_val_spearman"] = dgv["spearman"]
        wb.summary.update(summ)
        wb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
