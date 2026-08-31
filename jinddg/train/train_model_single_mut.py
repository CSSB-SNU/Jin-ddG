#!/usr/bin/env python3
"""Train the EGNN residue-wise ddG-class model.

Training labels = continuous FoldX (and pseudo-label) ΔΔG; loss is selected by
train.loss (default Huber regression for label_mode=reg; masked_emd/focal for the
class modes). Model selection / early stopping = DMS-val select_metric
(eval_dms.evaluate); configs/default.yaml uses spearman. Best checkpoint ->
runs/<run>/best.pt.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G \
    pixi run python -m jinddg.train.train_model_single_mut --config configs/default.yaml --run-name v1 --set train.epochs=60
  # tiny overfit sanity:
  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 4 --mem=16G \
    pixi run python -m jinddg.train.train_model_single_mut --config configs/default.yaml --run-name overfit \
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
from torch.utils.data import DataLoader

from jinddg import config as C
from jinddg.dataset import (GraphDataset, build_dms_val_items, class_counts, collate,
                     mode_mask, to_device)
from jinddg.model import (build_model, masked_distribution_ce_loss,
                  masked_distribution_emd_loss, expected_ddg_from_logits,
                  masked_stab_rank_loss, masked_within_complex_rank_loss)
from jinddg.model.losses import inverse_freq_alpha
from jinddg.evaluation.eval_dms import evaluate, load_dms_labels, print_metrics
from jinddg.train.metalearn import BalancedCellSampler, reweight_step

GRAD_CLIP_NORM = 5.0   # max grad-norm for clip_grad_norm_, shared by every optimizer-step path


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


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
def score_complexes(model, cids, device, batch_size) -> dict:
    """Per-graph scalar dG score for each cid (model in eval mode)."""
    model.eval()
    ds = GraphDataset(cids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    out = {}
    for batch in loader:
        b = to_device(batch, device)
        _, s = model(b, return_dg=True)                  # [B]
        for c, v in zip(b["cids"], s.cpu().numpy()):
            out[c] = float(v)
    return out


@torch.no_grad()
def dg_ranking_pass(model, pairs, value, device, opt, *, margin, batch_pairs,
                    epoch, weight=1.0):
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
    if distribution_mode and (cfg.model.n_classes < 2
                              or cfg.train.loss not in ("distribution_ce", "distribution_emd")):
        raise ValueError("data.label_mode=distribution requires model.n_classes>=2 (= #bins) "
                         "and train.loss in {distribution_ce, distribution_emd}")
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
                f"-m jinddg.data_prep.build_selfdistill_labels --fold {cfg.train.cv_fold}) -- it is PER-FOLD")
    elif label_source in ("mean", "gls"):
        # Stage-0 teacher-CONSENSUS (build_teacher_consensus.py): the 4 teachers scale-aligned and
        # combined per cell into ONE target (mean=equal / gls=reliability-weighted). Per-fold (P1pred
        # is per-fold) so leak-free like p1pred_self. Single cache, NO per-epoch mixing.
        reg_cache = C.consensus_cache(label_source, cfg.train.cv_fold)
        if not reg_cache.exists():
            raise FileNotFoundError(f"label_source={label_source} needs {reg_cache} "
                                    f"(run -m jinddg.data_prep.build_teacher_consensus --folds {cfg.train.cv_fold})")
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
    cache_map = source_map = src_route_map = None  # set for foldx+gp / dms+ddgsrc unions (else None)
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
        all_dms = C.dms_reg_cids()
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
        # cache source via cache_map/source_map (same mechanism as label_source=foldx+gp).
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
        all_dms = C.dms_reg_cids()
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        dms_train_cids = [c for c in all_dms if folds[c] != kf]
        # leak-free SKEMPI: AB/AG-only subset if meta_val_skempi_abag else the full all-PPI pool
        sk_manifest = C.SKEMPI_METAVAL_MANIFEST
        sk_train_cids = [ln.strip() for ln in sk_manifest.read_text().splitlines() if ln.strip()]
        sab_cache, gp_cache = C.DMS_REG_GRAPH_CACHE, C.SKEMPI_REG_GRAPH_CACHE
        cache_map = {c: sab_cache for c in dms_train_cids}
        cache_map.update({c: gp_cache for c in sk_train_cids})
        source_map = {c: "dms" for c in dms_train_cids}
        source_map.update({c: "skempi" for c in sk_train_cids})
        # interleave so a max_graphs smoke cap spans both sources (loader shuffles anyway)
        train_cids = [c for pair in zip_longest(dms_train_cids, sk_train_cids) for c in pair if c]
        train_cache_dir = C.DMS_REG_GRAPH_CACHE     # default; cache_map overrides per cid
        print(f"[train] TRAIN source = DMS+SKEMPI direct real-ΔΔG ({label_mode}, CV "
              f"{cfg.train.cv_folds}-fold, held-out fold {kf} EXCLUDED): {len(dms_train_cids)} "
              f"in-fold DMS + {len(sk_train_cids)} leak-free SKEMPI "
              f"{len(train_cids)} graphs", flush=True)
    elif train_source == "dms+ddgsrc":
        # Single-mut fine-tune on REAL ΔΔG: in-fold DMS (mmseqs antigen-cluster CV, held-out fold
        # EXCLUDED) UNION the integrated-DB (ddg_sources) SINGLES. DMS split = existing mmseqs
        # DMS_ANTIGEN_CLUSTER_JSON (UNCHANGED -> comparable). DB is train-only; a DB cid is dropped for
        # THIS fold iff it leaks a held-out DMS antigen (iAlign+seqid ialign_dms_exclude if built, else
        # the mmseqs ddgsrc_dms_exclude bootstrap). Each cid routes to its own graph cache (cache_map) +
        # IF/mpnn namespace (src_route_map). ddg-kind DB cells -> CE (mask); ranking-kind -> within-
        # complex ranking (rank_mask).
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
        all_dms = C.dms_reg_cids()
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
        # proxy_ratio) -> within-complex ranking (rank_mask, ddgsrc_rank_weight).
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
        all_dms = C.dms_reg_cids()
        _dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
        folds = group_kfold_by_cluster({c: _dac.get(c, f"local:{c}") for c in all_dms},
                                       cfg.train.cv_folds)
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        held_dms = [c for c in all_dms if folds[c] == kf]
        _ab_by_cid = {cid: ab for ab, cid in C.dms_antibody_cids().items()}
        held_names = {C.DMS_TARGET.get(_ab_by_cid.get(c, ""), _ab_by_cid.get(c, c)) for c in held_dms}
        # DB augmented SINGLES, optional interaction filter (variant B = abag_tcr)
        all_db = sorted(p.stem for p in C.DDGSRC_REG_GRAPH_CACHE.glob("*.pt"))
        n_all_db = len(all_db)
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
        # interleave DB singles with FoldX so a shuffle/max_graphs cap spans both sources
        from itertools import zip_longest
        train_cids = [c for tup in zip_longest(db_train_cids, fx_sel) for c in tup if c]
        train_cache_dir = C.DDGSRC_REG_GRAPH_CACHE     # default; cache_map overrides per cid
        print(f"[train] TRAIN source = ddgsrc DB SINGLES{' + FoldX UNION' if fx_sel else ''} ("
              f"[{len(all_db)}/{n_all_db} cids], {label_mode}, CV {cfg.train.cv_folds}-fold, held-out "
              f"DMS fold {kf} EXCLUDED): {len(db_train_cids)} DB singles (dropped {n_db_excl} leaking "
              f"held-out {sorted(held_names)}; {leak_path.name}) + {len(fx_sel)} FoldX replay "
              f"= {len(train_cids)} graphs", flush=True)
    else:
        train_cids = list(split["train"])
        if label_source in ("foldx+gp", "foldx+gp+proteinmpnn+bacycle"):
            # UNION: SAbDab + general_protein FoldX pseudo-labels (dedicated caches). cids disjoint;
            # route each cid's graph to its own cache. Interleave so a train.max_graphs cap
            # (smoke) spans both sources (the loader shuffles anyway). cont_mode -> continuous-ΔΔG
            # graphs_reg caches; ord3/class mode -> the 3-class graphs caches (kept at -0.85/0.85).
            from itertools import zip_longest
            sab_cache = C.REG_GRAPH_CACHE if cont_mode else C.GRAPH_CACHE
            gp_cache = C.GP_REG_GRAPH_CACHE if cont_mode else C.GP_GRAPH_CACHE
            gp_cids = sorted(p.stem for p in gp_cache.glob("*.pt"))
            cache_map = {c: sab_cache for c in train_cids}
            cache_map.update({c: gp_cache for c in gp_cids})
            source_map = {c: "foldx" for c in train_cids}
            source_map.update({c: "general_protein" for c in gp_cids})
            train_cids = [c for pair in zip_longest(train_cids, gp_cids) for c in pair if c]
            print(f"[train] label_source=foldx+gp ({'reg' if cont_mode else 'ord3/class'} caches): "
                  f"{len(split['train'])} SAbDab + {len(gp_cids)} gp = {len(train_cids)} train graphs",
                  flush=True)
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

    with_mpnn = False   # MPNNDist backbone removed 2026-08-31; attach_mpnn stays for the eps head
    with_if = cfg.model.use_if                           # inverse-folding log-prob node feature
    if_unbound = cfg.model.if_unbound                    # also feed chain-alone (unbound) log-probs
    ds = GraphDataset(train_cids, cache_dir=train_cache_dir, source=train_source,
                      with_mpnn=with_mpnn,
                      with_if=with_if, if_unbound=if_unbound,
                      cache_map=cache_map, source_map=source_map,  # foldx+gp union (else None)
                      src_route_map=src_route_map)  # dms+ddgsrc: route IF/mpnn per cid (else None)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=cfg.train.num_workers,
                        drop_last=False)
    eval_loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=cfg.train.num_workers)

    if cont_mode:
        counts = None
        alpha = None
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
    if cfg.train.select_on == "test":
        _seldesc = f"held-out-test {cfg.train.select_metric}"
    else:
        _seldesc = f"DMS-val {cfg.train.select_metric}"
    print(f"[train] best checkpoint (top1) selected by: {_seldesc}")

    model_kwargs = dict(dim=cfg.model.dim, n_layers=cfg.model.layers,
                        edge_dim=cfg.model.edge_dim,
                        update_coords=cfg.model.update_coords, dropout=cfg.model.dropout,
                        n_targets=cfg.model.n_targets, n_classes=cfg.model.n_classes)
    if cfg.model.use_if:                     # inverse-folding log-prob node features (EGNN.if_proj)
        model_kwargs.update(use_if=True, if_unbound=cfg.model.if_unbound)
    if cfg.model.pool_readout:              # pooled readout (EGNN only); round-trips in ckpt
        model_kwargs.update(pool_readout=True, pool_readout_pool=cfg.model.pool_readout_pool)
    model = build_model(model_kwargs).to(device)
    # SGN: an EMA (weight-averaged) teacher used for label correction (Δ=t−μ_EMA) and as the
    # eval/test network (generalises better, per Englesson & Azizpour 2024). Init = a copy of model.
    # Fine-tune init: load weights from a prior best.pt (e.g. the full-data no-meta base).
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
        if cfg.train.init_ckpt_partial:
            # SUPER-SET architecture (e.g. an extra node-feature projection): the base ckpt lacks the
            # new params, so load matching weights by NAME (new params keep their init) and skip the
            # strict kwargs check.
            miss, unexp = model.load_state_dict(ck["model_state"], strict=False)
            print(f"[train] partial-warmstart init from {cfg.train.init_ckpt} (strict=False; "
                  f"missing={len(miss)} unexpected={len(unexp)}; epoch {ck.get('epoch')}, "
                  f"score {ck.get('score')})", flush=True)
        else:
            # Raw comparison is correct again: analysis/migrate_drop_legacy_kwargs.py removed
            # use_atom_graph / target_aware_head from every checkpoint under runs/ctx6_nogipr, so a
            # pretrain's kwargs and a new run's kwargs contain the same key set. A checkpoint from
            # OUTSIDE that tree (an unmigrated older generation) will fail here -- correctly: it
            # would also fail to rebuild.
            if prev_kw and prev_kw != model_kwargs:
                raise ValueError(
                    f"init_ckpt model_kwargs != current:\n  ckpt={prev_kw}\n  cur ={model_kwargs}")
            model.load_state_dict(ck["model_state"])
            print(f"[train] fine-tune from {cfg.train.init_ckpt} "
                  f"(epoch {ck.get('epoch')}, score {ck.get('score')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] EGNN params: {n_params:,}  head: ({cfg.model.n_targets},{cfg.model.n_classes})",
          flush=True)

    if cfg.train.loss == "distribution_ce":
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
        abag = False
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

    # --- antigen-cluster CV setup ------------------------------------------------- #
    dms_antigen_cluster: dict[str, str] = {}
    if cfg.train.cv_folds > 0:
        if not C.DMS_ANTIGEN_CLUSTER_JSON.exists():
            raise FileNotFoundError(
                f"{C.DMS_ANTIGEN_CLUSTER_JSON} missing (cv_folds>0); run "
                f"`python -m jinddg.data_prep.build_dg_labels` first.")
        dms_antigen_cluster = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())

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

    # Meta-learning example reweighting (Ren et al. 2018): build the DMS-validation
    # supervision once. With meta_val_batch<=0 the full DMS set is the (cached) val
    # batch every step; otherwise we sample K complexes per step.
    use_metalearn = bool(cfg.train.use_metalearn and use_dms_val)
    meta_val_items = None
    meta_val_full = None
    meta_cell_sampler = None              # (skempi) per-step balanced cell re-sampler
    if use_metalearn:
        _bd = dict(mode=mode, with_mpnn=with_mpnn,
                   with_if=with_if, if_unbound=if_unbound,
                   reg=cont_mode)  # reg/distribution: y = continuous ΔΔG
        if meta_source == "dms+skempi":
            # UNION: DMS meta folds (full mask) + SKEMPI leak-free pool (full mask; AB/AG or
            # all-PPI per meta_val_skempi_abag). Built in two calls (different graph caches),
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
    if use_metalearn and cfg.train.meta_val_alpha and not cont_mode:                      # reg/distribution: continuous y, no class weighting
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

    if use_metalearn:
        print("[train] meta_method=L2RW (Ren 2018)", flush=True)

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
    save_companion_sp = use_dms_val and cfg.train.select_metric != "spearman"
    best_sp_score, best_sp_epoch = -1e9, -1
    # ALWAYS-ON champions (distribution/reg mode): the epoch that peaks val AVG per-antibody Spearman
    # and the epoch that peaks val AVG EF@10% at ΔΔG<-0.55 -> best_avg_spearman.pt / best_ef.pt.
    # Tracked on the SAME source as selection (held-out test if select_on=test, else meta/val).
    best_avgsp_score, best_avgsp_epoch = -1e9, -1
    best_ef_score, best_ef_epoch = -1e9, -1
    gstep = 0
    eval_model = model

    for epoch in range(cfg.train.epochs):
        model.train()
        ds.set_epoch(epoch)
        ds._mixing = False
        sub_rng = None
        tot, nb = 0.0, 0
        w_sum, wz_sum, w_n = 0.0, 0.0, 0     # L2RW/MW-Net per-epoch weight stats (collapse watch)
        for batch in loader:
            b = to_device(batch, device)
            eff_mask = mode_mask(b["mask"], mode)
            # per-step auxiliary ranking-loss closure: maps a forward's head output -> the
            # weighted ListMLE term on THIS batch's labelled cells. Re-seeded per step (fresh
            # lists) and reused by whichever step path runs (standard/L2RW/MW-Net/SGN). None = off.
            aux_loss_fn = None
            if stab_rank_on:                            # STAB-TAIL ranking aux (composes with any above)
                _prev_aux = aux_loss_fn
                def aux_loss_fn(logits, bb, _mask=eff_mask, _prev=_prev_aux):
                    srl = cfg.train.stab_rank_weight * masked_stab_rank_loss(
                        logits, bb["y"], _mask, bb["batch"], centers=dist_centers,
                        thresh=cfg.train.stab_rank_thresh, margin=cfg.train.stab_rank_margin,
                        neg_cap=cfg.train.stab_rank_neg_cap)
                    return srl if _prev is None else _prev(logits, bb) + srl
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
                else:
                    k = min(cfg.train.meta_val_batch, len(meta_val_items))
                    sel = [meta_val_items[i] for i in
                           np.random.choice(len(meta_val_items), k, replace=False)]
                    vb = to_device(collate(sel), device)
                    vmask = mode_mask(vb["mask"], mode)
                out = reweight_step(model, b, eff_mask, vb, vmask, loss_fn,
                                    opt, cfg, alpha,   # None if batch has no labels
                                    # val-distribution alpha (class-balances the imbalanced
                                    # meta-val target); None when meta_val_alpha is off.
                                    val_alpha=meta_val_alpha_vec, aux_loss_fn=aux_loss_fn)
            if out is not None:
                lv, wmean, wzero = out
                wstats = (wmean, wzero)
                w_sum += wmean; wz_sum += wzero; w_n += 1     # accumulate for per-epoch weight report
            else:
                # standard ddG mean-loss step (baseline path, and meta empty-batch fallback)
                pred = model(b)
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

        sched.step()

        ds._mixing = False                     # eval_loader shares ds: freeze train-metric to FoldX
        tr = foldx_metrics(eval_model, eval_loader, device, mode=mode, reg=reg_mode, dist=dist_lh)
        rec = {"epoch": epoch, "loss": tot / max(nb, 1),
               "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"]}
        hm = None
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
        skempi_rho = None
        # checkpoint-selection score (also drives early-stop): dG-affinity Spearman when the
        # DMS ddG selection (meta-val by default, held-out if select_on=="test").
        if use_dms_val:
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
    if use_dms_val:
        sel_name = (f"held-out-test {cfg.train.select_metric}"
                    if cfg.train.select_on == "test"
                    else f"DMS-val {cfg.train.select_metric}")
    else:
        sel_name = "trainF1"
    print(f"[train] best {sel_name} {best_score:.3f} @ epoch {best_epoch} "
          f"-> {run_dir/'best.pt'}")

    if use_dms_val:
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
if __name__ == "__main__":
    raise SystemExit(main())
