#!/usr/bin/env python3
"""Train the EGNN residue-wise ddG-class model.

Training labels = FoldX ALA ddG (masked focal loss over labeled interface nodes).
Model selection / early stopping = DMS-val macro-F1 (eval_dms.evaluate). Best
checkpoint -> runs/<run>/best.pt.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G \
    pixi run python train.py --run-name v1 --epochs 60
  # tiny overfit sanity:
  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 4 --mem=16G \
    pixi run python train.py --run-name overfit --max-graphs 20 --epochs 50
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

import config as C
from dataset import (GraphDataset, build_dms_val_items, class_counts, collate,
                     mode_mask, to_device)
from egnn import build_model, masked_emd_loss, masked_focal_loss, masked_huber_loss
from egnn.losses import inverse_freq_alpha
from eval_dms import evaluate, load_dms_labels, print_metrics
from metalearn import (BalancedCellSampler, StabBalancedSampler, MetaWeightNet,
                       mwnet_step, reweight_step)


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


@torch.no_grad()
def foldx_metrics(model, loader, device, mode: str = "all", reg: bool = False) -> dict:
    """Train-set metrics on FoldX masked labels (sanity / overfit check). reg=True: the
    head is regression [N,20,1] -> report train Spearman/MAE of predicted vs FoldX ΔΔG
    (both slots 'acc'/'macro_f1' hold the Spearman so the standard log line stays valid)."""
    model.eval()
    yt, yp = [], []
    for batch in loader:
        b = to_device(batch, device)
        out = model(b)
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
        clip_grad_norm_(model.parameters(), 5.0)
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
    (run_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    print(f"[train] run dir: {run_dir}  | mutation_mode={mode}", flush=True)

    split = json.loads(C.SPLIT_JSON.read_text())
    # TRAIN source: "foldx" (default, FoldX graphs from split.json) or "skempi"
    # (fine-tune on SKEMPI v2 graphs from SKEMPI_MANIFEST). val/eval is ALWAYS DMS.
    train_source = cfg.data.train_source
    label_mode = cfg.data.label_mode            # {"ord3","bin0","ord3dms","reg"}
    binmode = label_mode == "bin0"               # binary stab/destab labels at ΔΔG=0
    dms_thresh_mode = label_mode == "ord3dms"    # 3-class, DMS/SBE labels at DMS cutoffs (0/1)
    reg_mode = label_mode == "reg"               # CONTINUOUS-ΔΔG regression (Huber)
    if binmode and cfg.model.n_classes != 2:
        raise ValueError("data.label_mode=bin0 requires model.n_classes=2")
    if dms_thresh_mode and cfg.model.n_classes != 3:
        raise ValueError("data.label_mode=ord3dms requires model.n_classes=3")
    if reg_mode and (cfg.model.n_classes != 1 or cfg.train.loss != "huber"):
        raise ValueError("data.label_mode=reg requires model.n_classes=1 and train.loss=huber")
    if reg_mode and cfg.train.meta_val_source != "dms":
        raise ValueError("data.label_mode=reg is only wired for meta_val_source=dms")
    if (binmode or dms_thresh_mode or reg_mode) and train_source == "skempi":
        raise ValueError(f"data.label_mode={label_mode} is only wired for train_source=foldx")
    # ord3dms REUSES the ord3 FoldX train cache (GRAPH_CACHE, kept at -0.85/0.85); only the
    # DMS val + SBE test labels are re-binned at the DMS scale. reg uses the precomputed
    # continuous-ΔΔG FoldX cache (graphs_reg) so loading is as cheap as the class caches.
    train_cache_dir = (C.BIN_GRAPH_CACHE if binmode
                       else C.REG_GRAPH_CACHE if reg_mode
                       else C.GRAPH_CACHE)
    if train_source == "skempi":
        train_cids = [ln.strip() for ln in
                      C.SKEMPI_MANIFEST.read_text().splitlines() if ln.strip()]
        train_cache_dir = C.SKEMPI_GRAPH_CACHE
        print(f"[train] TRAIN source = SKEMPI v2: {len(train_cids)} complexes "
              f"from {C.SKEMPI_MANIFEST}", flush=True)
    else:
        train_cids = split["train"]
    if cfg.train.max_graphs:
        train_cids = train_cids[:cfg.train.max_graphs]
    val_cids = split.get("val", [])
    # 40% leak control: drop DMS complexes whose antigen is >=40% seq-id to a SKEMPI
    # antigen (built by data_prep/build_skempi_dms_exclude.py). Only when training on SKEMPI.
    if train_source == "skempi" and C.SKEMPI_DMS_EXCLUDE_JSON.exists():
        excl = set(json.loads(C.SKEMPI_DMS_EXCLUDE_JSON.read_text())["exclude_cids"])
        dropped = [c for c in val_cids if c in excl]
        val_cids = [c for c in val_cids if c not in excl]
        print(f"[train] DMS val 40%-leak exclusion: dropped {len(dropped)} cids "
              f"{sorted(dropped)}; {len(val_cids)} DMS val complexes remain", flush=True)

    with_esm = cfg.model.use_esm or cfg.model.esm_only   # esm_only needs esm_feat attached too
    with_ab_plm = cfg.model.use_ab_plm                   # ab V-dom nodes use the ab-PLM
    ab_plm_model = cfg.model.ab_plm_model
    with_torsion = cfg.model.use_torsion                 # per-node torsion-angle features
    ds = GraphDataset(train_cids, cache_dir=train_cache_dir, source=train_source,
                      with_atoms=cfg.model.use_atom_graph,
                      with_esm=with_esm, with_ab_plm=with_ab_plm, ab_plm_model=ab_plm_model,
                      with_torsion=with_torsion)   # reg: graphs_reg has y baked in (no override)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=cfg.train.num_workers,
                        drop_last=False)
    eval_loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=cfg.train.num_workers)
    print(f"[train] train graphs: {len(ds)}  device: {device}")

    if reg_mode:
        counts = None
        alpha = None
        print(f"[train] regression (Huber, delta={cfg.train.huber_delta}): continuous ΔΔG "
              f"target -- no class counts / alpha", flush=True)
    else:
        counts = class_counts(train_cids, n_classes=cfg.model.n_classes,
                              cache_dir=train_cache_dir, mode=mode)
        _cls_lbl = "stab/destab" if binmode else "stab/neutral/destab"
        print(f"[train] class counts ({_cls_lbl}) [{mode}]: {counts}")
        alpha = (inverse_freq_alpha(counts, cfg.model.n_classes, device,
                                    power=cfg.train.alpha_power) if cfg.train.alpha else None)
    if alpha is not None:
        print(f"[train] class weights (alpha, power={cfg.train.alpha_power}): "
              f"{[round(x, 3) for x in alpha.tolist()]}")
    if cfg.train.select_skempi:
        _seldesc = "leak-free SKEMPI AB/AG pooled Spearman"
    elif cfg.model.use_dg_head:
        _seldesc = "dG-affinity VAL macro_f1"
    elif cfg.train.select_on == "test":
        _seldesc = (f"{'SBE' if cfg.data.test_source == 'sbe' else 'held-out'}-test "
                    f"{cfg.train.select_metric}")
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
    if cfg.model.use_ab_plm:                # ab-PLM node features on ab V-dom nodes (EGNN.ab_proj)
        if not cfg.model.use_ab_plm or not ab_plm_model:
            raise ValueError("use_ab_plm requires model.ab_plm_model set")
        dim_ab = cfg.model.ab_plm_dim or C.AB_PLM_DIM[ab_plm_model]
        model_kwargs.update(use_ab_plm=True, ab_plm_dim=dim_ab, ab_plm_model=ab_plm_model)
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
    model = build_model(model_kwargs).to(device)
    # Fine-tune init: load weights from a prior best.pt (e.g. the full-data esm_noml base).
    # Requires identical architecture (same model_kwargs); load fails loud on mismatch.
    if cfg.train.init_ckpt:
        ck = torch.load(cfg.train.init_ckpt, map_location=device, weights_only=False)
        prev_kw = ck.get("model_kwargs", {})
        if prev_kw and prev_kw != model_kwargs:
            raise ValueError(
                f"init_ckpt model_kwargs != current:\n  ckpt={prev_kw}\n  cur ={model_kwargs}")
        model.load_state_dict(ck["model_state"])
        print(f"[train] fine-tune from {cfg.train.init_ckpt} "
              f"(epoch {ck.get('epoch')}, score {ck.get('score')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    arch = ("ESMOnly" if cfg.model.esm_only
            else "HierEGNN" if cfg.model.use_atom_graph else "EGNN")
    print(f"[train] {arch} params: {n_params:,}  head: ({cfg.model.n_targets},{cfg.model.n_classes})"
          + (f"  atom(d={cfg.model.d_atom},L={cfg.model.atom_layers},pool={cfg.model.atom_pool})"
             if cfg.model.use_atom_graph else "")
          + (f"  MLP(esm{cfg.model.esm_dim}->h{cfg.model.esm_hidden}x{cfg.model.esm_layers})"
             if cfg.model.esm_only else
             f"  +ESM({cfg.model.esm_dim})" if cfg.model.use_esm else ""))

    if cfg.train.loss == "huber":
        loss_fn = functools.partial(masked_huber_loss, delta=cfg.train.huber_delta)
        print(f"[train] loss: huber (delta={cfg.train.huber_delta}) -- continuous ΔΔG regression")
    else:
        loss_fn = masked_emd_loss if cfg.train.loss == "emd" else masked_focal_loss
        print(f"[train] loss: {cfg.train.loss} (gamma={cfg.train.gamma}, "
              f"alpha={'on' if alpha is not None else 'off'})")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)

    dms_labels_path = (C.BIN_DMS_LABELS_JSON if binmode
                       else C.ORD3DMS_DMS_LABELS_JSON if dms_thresh_mode
                       else C.REG_DMS_LABELS_JSON if reg_mode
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
        # full leak-free pool (skempi) vs antibody-antigen subset (dms+skempi)
        abag = meta_source == "dms+skempi"
        labels_p = C.SKEMPI_METAVAL_ABAG_LABELS if abag else C.SKEMPI_METAVAL_LABELS
        manifest_p = C.SKEMPI_METAVAL_ABAG_MANIFEST if abag else C.SKEMPI_METAVAL_MANIFEST
        sk = json.loads(labels_p.read_text())["labels"]
        for x in sk:
            sk_by_cid.setdefault(x["cid"], []).append(x)
        sk_cids = [ln.strip() for ln in manifest_p.read_text().splitlines() if ln.strip()]
        if abag:
            print(f"[train] L2RW meta-val = DMS meta folds UNION SKEMPI AB/AG leak-free: "
                  f"+{len(sk_cids)} SKEMPI AB/AG complexes, {len(sk)} candidate labels "
                  f"(full mask, minority augmentation); validation/evaluation stay on DMS",
                  flush=True)
        else:
            print(f"[train] L2RW meta-val (reweighting target) = SKEMPI v2 leak-free: "
                  f"{len(sk_cids)} complexes, {len(sk)} candidate labels, per-step balanced "
                  f"cap K={cfg.train.meta_val_cap}; validation + evaluation stay on DMS",
                  flush=True)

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

    # Held-out TEST set (watched each epoch). Default "dms": the antigen-cluster CV holdout
    # fold scored against DMS by_cid. "sbe": the SBE designed-antibody DMS sets (UNSEEN
    # targets, never in training) -> ALL DMS stays in the val/meta loop (so set cv_folds=0).
    test_cids = holdout_cids                  # default: the DMS holdout fold
    test_by_cid = by_cid
    test_eval_src = "dms"
    if cfg.data.test_source == "sbe":
        sbe_labels_path = (C.BIN_SBE_LABELS_JSON if binmode
                           else C.ORD3DMS_SBE_LABELS_JSON if dms_thresh_mode
                           else C.SBE_LABELS_JSON)
        if not sbe_labels_path.exists():
            raise FileNotFoundError(
                f"data.test_source=sbe but {sbe_labels_path} missing; run "
                f"data_prep/build_sbe_eval_graphs.py (+ build_binary_labels.py "
                f"--dms-thresh for ord3dms / no-flag for bin0) first")
        test_by_cid = load_dms_labels(sbe_labels_path)
        test_eval_src = "sbe"
        test_cids = sorted(test_by_cid.keys())
        if holdout_cids:
            print(f"[train] WARNING: test_source=sbe but CV held out {len(holdout_cids)} "
                  f"DMS complexes; set train.cv_folds=0 to keep ALL DMS in the val/meta loop",
                  flush=True)
        print(f"[train] held-out TEST = SBE unseen-target clones ({len(test_cids)}): "
              f"{test_cids}", flush=True)
        print(f"[train] val/meta loop uses ALL {len(meta_cids)} DMS complexes "
              f"(checkpoint selection: select_on={cfg.train.select_on})", flush=True)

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
    if use_metalearn:
        _bd = dict(mode=mode, with_atoms=cfg.model.use_atom_graph, with_esm=with_esm,
                   with_ab_plm=with_ab_plm, ab_plm_model=ab_plm_model,
                   with_torsion=with_torsion, reg=reg_mode)   # reg: y = continuous ΔΔG
        if meta_source == "dms+skempi":
            # UNION: DMS meta folds (full mask) + SKEMPI AB/AG leak-free (full mask).
            # Built in two calls (different graph/ESM caches), then concatenated; collate
            # just stacks items so one batch carries both. SKEMPI is a minority augmentation.
            dms_items = build_dms_val_items(meta_cids, by_cid, source="dms", **_bd)
            sk_items = build_dms_val_items(sk_cids, sk_by_cid, source="skempi", **_bd)
            meta_val_items = dms_items + sk_items
            print(f"[train] meta-val UNION: {len(dms_items)} DMS + {len(sk_items)} "
                  f"SKEMPI AB/AG = {len(meta_val_items)} complexes", flush=True)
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
            meta_cell_sampler = BalancedCellSampler(vb["batch"], vb["y"], full_mask,
                                                    cap=cfg.train.meta_val_cap)
            meta_val_full = (vb, full_mask)        # fallback mask if a step draws nothing
            print(f"[train] metalearn ON (SKEMPI reweighting meta-val, per-step balanced "
                  f"cap K={cfg.train.meta_val_cap}): {len(meta_val_items)} complexes / "
                  f"{vb['num_nodes']} nodes / {meta_cell_sampler.n_cells} candidate cells, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)
        elif cfg.train.meta_val_batch <= 0:
            vb = to_device(collate(meta_val_items), device)
            full_mask = mode_mask(vb["mask"], mode)
            meta_val_full = (vb, full_mask)
            _src = "DMS+SKEMPI" if meta_source == "dms+skempi" else "DMS"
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
    # (~18% stabilizer in bin0), so a plain MEAN meta-loss is majority-dominated -> the L2RW
    # weights get biased toward the destabilizer majority, re-starving the stabilizer signal
    # even when TRAIN is balanced. inverse-freq alpha from the VAL distribution makes both
    # classes contribute equally to the reweighting target (TRAIN alpha stays separate/off).
    meta_val_alpha_vec = None
    if (use_metalearn and cfg.train.meta_val_alpha and not cfg.train.meta_val_stab_balance
            and not reg_mode):                       # reg: no class weighting (continuous y)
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
    gstep = 0

    for epoch in range(cfg.train.epochs):
        model.train()
        tot, nb = 0.0, 0
        for batch in loader:
            b = to_device(batch, device)
            eff_mask = mode_mask(b["mask"], mode)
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
                if cfg.train.meta_method == "mwnet":
                    out = mwnet_step(model, wnet, b, eff_mask, vb, vmask, loss_fn,
                                     opt, opt_w, cfg, alpha)
                else:
                    out = reweight_step(model, b, eff_mask, vb, vmask, loss_fn,
                                        opt, cfg, alpha,   # None if batch has no labels
                                        # val-distribution alpha (class-balances the imbalanced
                                        # meta-val target); None when meta_val_alpha is off.
                                        val_alpha=meta_val_alpha_vec)
            if out is not None:
                lv, wmean, wzero = out
                wstats = (wmean, wzero)
            else:
                # standard ddG mean-loss step (baseline path, and meta empty-batch fallback)
                loss = loss_fn(model(b), b["y"], eff_mask,
                               gamma=cfg.train.gamma, alpha=alpha)
                if not torch.isfinite(loss):     # fail fast -- do NOT silently skip
                    raise RuntimeError(
                        f"non-finite loss ({loss.item()}) at epoch {epoch} step "
                        f"{gstep+1}; aborting (cids in batch: {batch['cids'][:8]})")
                opt.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), 5.0)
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

        tr = foldx_metrics(model, eval_loader, device, mode=mode, reg=reg_mode)
        rec = {"epoch": epoch, "loss": tot / max(nb, 1),
               "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"]}
        hm = None
        dgv = dgt = None
        if use_dms_val:
            vm = evaluate(model, meta_cids, by_cid, device, mode=mode, reg=reg_mode)
            ad = vm.get("auroc_destab_vs_rest")
            asb = vm.get("auroc_stab_vs_rest")
            rec.update(val_macro_f1=vm["macro_f1"], val_acc=vm["accuracy"],
                       val_auroc_destab=ad, val_auroc_stab=asb, val_spearman=vm.get("spearman"))
            if test_cids:                          # leak-free held-out TEST, watched each epoch
                hm = evaluate(model, test_cids, test_by_cid, device, mode=mode,
                              source=test_eval_src, reg=reg_mode)
                rec.update(test_macro_f1=hm["macro_f1"], test_acc=hm["accuracy"],
                           test_auroc_destab=hm.get("auroc_destab_vs_rest"),
                           test_auroc_stab=hm.get("auroc_stab_vs_rest"),
                           test_spearman=hm.get("spearman"))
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
            sel = {"macro_f1": src["macro_f1"], "acc": src["accuracy"],
                   "auroc_destab": sad if sad is not None else 0.0,
                   "auroc_stab": sas if sas is not None else 0.0,
                   "mean_auroc": (sum(saur) / len(saur)) if saur else 0.0,
                   "spearman": _sp if (_sp is not None and _sp == _sp) else -1.0}  # NaN-safe
            score = sel[cfg.train.select_metric]
        else:
            score = tr["macro_f1"]
        history.append(rec)

        def _f(x):
            return f"{x:.3f}" if x is not None else "n/a"
        msg = (f"[train] ep {epoch:3d} loss {rec['loss']:.4f} "
               f"trainF1 {tr['macro_f1']:.3f} acc {tr['acc']:.3f}")
        if use_dms_val:
            msg += (f" | valAcc {vm['accuracy']:.3f} valF1 {vm['macro_f1']:.3f} "
                    f"AUROCdestab {_f(ad)} AUROCstab {_f(asb)}")
            if reg_mode:
                msg += f" valRho {_f(vm.get('spearman'))} valMAE {_f(vm.get('ordinal_mae'))}"
            if hm is not None:
                msg += (f" || TESTf1 {hm['macro_f1']:.3f} TESTacc {hm['accuracy']:.3f} "
                        f"TESTaurocD {_f(hm.get('auroc_destab_vs_rest'))}")
                if reg_mode:
                    msg += (f" TESTaurocS {_f(hm.get('auroc_stab_vs_rest'))} "
                            f"TESTrho {_f(hm.get('spearman'))}")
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
                for k, kk in [("auroc_destab_vs_rest", "val/auroc_destab"),
                              ("auroc_stab_vs_rest", "val/auroc_stab")]:
                    if vm.get(k) is not None:
                        wlog[kk] = vm[k]
                for cn in vm["per_class"]:        # 2 or 3 classes (bin0 vs ord3)
                    wlog[f"val/recall_{cn}"] = vm["per_class"][cn]["recall"]
                    wlog[f"val/precision_{cn}"] = vm["per_class"][cn]["precision"]
                if hm is not None:                   # held-out test curve (leak-free)
                    wlog.update({"test/macro_f1": hm["macro_f1"],
                                 "test/acc": hm["accuracy"],
                                 "test/ordinal_mae": hm["ordinal_mae"]})
                    for k, kk in [("auroc_destab_vs_rest", "test/auroc_destab"),
                                  ("auroc_stab_vs_rest", "test/auroc_stab")]:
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

        if score > best_score:
            best_score, best_epoch, since = score, epoch, 0
            torch.save({"model_state": model.state_dict(),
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
        sel_name = ((f"{'SBE' if cfg.data.test_source == 'sbe' else 'held-out'}-test "
                     f"{cfg.train.select_metric}") if cfg.train.select_on == "test"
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
        vbest = evaluate(model, meta_cids, by_cid, device, mode=mode, reg=reg_mode)
        print_metrics("val(meta)" if test_cids else "val", vbest)
        if test_cids:
            hbest = evaluate(model, test_cids, test_by_cid, device, mode=mode,
                             source=test_eval_src, reg=reg_mode)
            tag = "SBE-test" if test_eval_src == "sbe" else "HELDOUT-test"
            print(f"[{tag}] complexes: {test_cids}")
            print_metrics(tag, hbest)
        else:
            tbest = (evaluate(model, split["test"], by_cid, device, mode=mode, reg=reg_mode)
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
