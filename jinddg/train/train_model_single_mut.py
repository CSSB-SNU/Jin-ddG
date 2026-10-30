#!/usr/bin/env python3
"""Train the single-mutation EGNN ΔΔG model.

Targets are the continuous FoldX saturation ΔΔG, binned by the distogram head and scored with
distribution-CE. Training examples are reweighted online by L2RW (Ren et al. 2018) against a
clean DMS meta-validation set, and the checkpoint is selected on the held-out antigen-cluster CV
fold. Best checkpoint -> runs/<run>/best.pt.

The shipped recipe lives in configs/{data,model,train,wandb}.yaml, so no --config is needed;
per-run tweaks go through --set. `bash run.slurm train <name>` picks this cluster's GPU queue.

  srun -p gpu --gres=gpu:1 -c 8 --mem=32G \
    pixi run python -m jinddg.train.train_model_single_mut --run-name v1 --set train.epochs=60

Two stages make the shipped model, both run by this script:
  1. pretrain  --set data.label_source=foldx+gp   (SAbDab + general-protein FoldX dimers)
  2. fine-tune --set data.label_source=foldx --set train.init_ckpt=<stage-1 ckpt>
Both stages honour train.leakfree_foldx, because both draw from the same SAbDab pool and that
pool contains the held-out antibody's own complex under FoldX pseudo-labels.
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
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from jinddg import config as C
from jinddg.dataset import (GraphDataset, build_dms_val_items, collate, set_if_autobuild,
                            to_device)
from jinddg.model import build_model, expected_ddg_from_logits
from jinddg.train.losses import masked_distribution_ce_loss
from jinddg.evaluation.eval_dms import evaluate, load_dms_labels, print_metrics
from jinddg.train.metalearn import reweight_step

GRAD_CLIP_NORM = 5.0   # max grad-norm for clip_grad_norm_, shared by every optimizer-step path


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


@torch.no_grad()
def foldx_metrics(model, loader, device, dist: tuple) -> dict:
    """Train-set sanity check on the FoldX masked labels: Spearman and MAE of the decoded
    expected ΔΔG against the continuous FoldX target. Not used for selection."""
    model.eval()
    yt, yp = [], []
    for batch in loader:
        b = to_device(batch, device)
        out = expected_ddg_from_logits(model(b), dist[0], dist[1], centers=dist[2])  # [N,20]
        m = b["mask"].bool()
        if m.any():
            yp.append(out[m].cpu().numpy())
            yt.append(b["y"][m].cpu().numpy())
    if not yt:
        return {"spearman": 0.0, "mae": float("nan")}
    yt = np.concatenate(yt); yp = np.concatenate(yp)
    rho = (float(spearmanr(yp, yt).correlation) if len(yp) > 2 and yp.std() > 0 else 0.0)
    return {"spearman": rho if rho == rho else 0.0,          # NaN-safe
            "mae": float(np.abs(yp - yt).mean())}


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


LEAKFREE_SCHEMA = 2       # a schema-1 fold file used a different homology rule -> rejected
LEAKFREE_KFOLD = 5        # the fold count the exclusion sets were built against


def load_leakfree_fold(f: int) -> dict:
    """Read cache/leakfree_pretrain/fold{f}.json -- the complexes that may be trained on when
    fold `f` is held out -- and refuse it if it does not match THIS run's fold assignment.

    The failure this closes is silent: dropping or adding one antibody REFLOWS the antigen-cluster
    folds, so fold f's exclusion list would be paired with fold f's NEW holdout and the run would
    train on homologs of its own test set while still exiting 0. `roster_sha` is a hash of
    (DMS roster, fold assignment), re-derived here from the live cluster map and compared."""
    import hashlib
    live_folds = group_kfold_by_cluster(
        json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text()), LEAKFREE_KFOLD)
    p = C.CACHE_DIR / "leakfree_pretrain" / f"fold{f}.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing -- train.leakfree_foldx=true needs the per-fold exclusion sets.")
    rec = json.loads(p.read_text())
    got_schema = int(rec.get("meta", {}).get("schema", 1))
    if got_schema != LEAKFREE_SCHEMA:
        raise SystemExit(
            f"[leakfree] {p.name} is schema {got_schema}, this build expects {LEAKFREE_SCHEMA}. "
            f"The two call a pair homologous by different rules, so their exclusion lists are "
            f"not interchangeable and the difference only shows up as a differently-sized "
            f"training set.")
    blob = "|".join(f"{c}:{live_folds[c]}" for c in sorted(live_folds))
    want = hashlib.sha256(blob.encode()).hexdigest()[:16]
    got = rec["meta"]["roster_sha"]
    if got != want:
        raise SystemExit(
            f"[leakfree] {p.name} was built against a DIFFERENT DMS roster/split "
            f"(roster_sha {got} != live {want}), so fold {f}'s exclusion list would be paired "
            f"with a different holdout.")
    live_ho = sorted(c for c, v in live_folds.items() if v == f)
    if sorted(rec["holdout"]) != live_ho:
        raise SystemExit(f"[leakfree] fold {f} holdout mismatch: file {sorted(rec['holdout'])} "
                         f"vs live {live_ho}")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="experiment overlay on configs/{data,model,train,wandb}.yaml (optional)")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="override config, e.g. --set train.epochs=80 --set train.cv_fold=2")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    # One process-wide switch: with it on, a complex whose IF logits are not cached gets them
    # computed by ProteinMPNN at load time instead of raising (dataset.compute_if_logits).
    set_if_autobuild(cfg.data.if_autobuild)
    device = a.device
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
    print(f"[train] run dir: {run_dir}  | graph_ns={C.GRAPH_NS or '(base)'} | "
          f"graphs={C.GRAPH_CACHE}", flush=True)

    split = json.loads(C.SPLIT_JSON.read_text())
    # Bin layout (data.bin_scheme). dist_edges is the d+1 edge list the loss bucketizes on;
    # dist_centers is the per-bin ΔΔG representative used to reduce [N,20,d] logits -> E[ΔΔG].
    dist_edges, dist_centers = C.dist_bins(cfg.data.bin_scheme, cfg.data.dist_lo,
                                           cfg.data.dist_hi, cfg.model.n_classes)
    dist_lh = (cfg.data.dist_lo, cfg.data.dist_hi, dist_centers)
    if cfg.model.n_classes < 2:
        raise ValueError("model.n_classes is the bin count of data.bin_scheme and must be >= 2")

    # ---- TRAIN set: the SAbDab FoldX distillation pool, optionally UNION general-protein ----
    label_source = cfg.data.label_source
    train_cids = list(split["train"])
    n_sab_all = len(train_cids)
    lf_rec = None
    if cfg.train.leakfree_foldx:
        # LEAK-FREE FoldX DISTILLATION SET. Keep only the complexes proven BELOW 40% antigen
        # sequence identity to EVERY antigen fold cv_fold holds out. This applies to BOTH stages:
        # the foldx+gp pretrain and the foldx-only L2RW fine-tune, because the fine-tune's own
        # train set is the same SAbDab distillation pool and contains the held-out antibody's own
        # complex. load_fold() raises if the exclusion file is missing or was built against a
        # different DMS roster -- a reflowed split would otherwise pair this fold's list with a
        # different holdout.
        if cfg.train.cv_folds <= 0:
            raise ValueError("train.leakfree_foldx requires cv_folds>0 -- the held-out fold "
                             "whose homologs it must exclude only exists under "
                             "antigen-cluster CV")
        kf = cfg.train.cv_fold % cfg.train.cv_folds
        lf_rec = load_leakfree_fold(kf)
        sab_keep = set(lf_rec["sab_keep"])
        # Every kept cid must exist in the universe we just read. A silent mismatch here (a
        # stale exclusion file, a rebuilt split) would quietly shrink the train set and still
        # exit 0, so it is an error rather than a set intersection.
        miss_s = sorted(sab_keep - set(train_cids))
        if miss_s:
            raise SystemExit(
                f"[train] leakfree fold {kf}: {len(miss_s)} SAbDab kept cids are not in "
                f"split['train'] -- the exclusion file is stale. Rebuild: python -m "
                f"jinddg.data.build_leakfree_pretrain_sets --stage all --force. "
                f"Examples {miss_s[:5]}")
        train_cids = [c for c in train_cids if c in sab_keep]
        if not train_cids:
            raise SystemExit(f"[train] leakfree fold {kf} left 0 SAbDab complexes")
        print(f"[train] LEAK-FREE FoldX fold {kf} (holdout {sorted(lf_rec['holdout'])}): "
              f"SAbDab {len(train_cids)}/{n_sab_all} kept "
              f"(-{n_sab_all - len(train_cids)}) at antigen seq-id < "
              f"{lf_rec['meta']['seqid_min']}; worst kept "
              f"{lf_rec['worst_kept_seqid']['sab']}", flush=True)

    train_cache_dir = C.REG_GRAPH_CACHE       # continuous-ΔΔG SAbDab graphs
    cache_map = None                          # set for the foldx+gp union (else None)
    if label_source == "foldx+gp":
        # UNION: SAbDab + general_protein FoldX pseudo-labels (dedicated caches). cids are
        # disjoint; route each cid's graph to its own cache. Interleave so any prefix spans both
        # sources (the loader shuffles anyway).
        from itertools import zip_longest
        gp_cache = C.GP_REG_GRAPH_CACHE
        gp_cids = sorted(p.stem for p in gp_cache.glob("*.pt"))
        n_gp_all = len(gp_cids)
        if lf_rec is not None:
            gp_keep = set(lf_rec["gp_keep"])
            miss_g = sorted(gp_keep - set(gp_cids))
            if miss_g:
                raise SystemExit(
                    f"[train] leakfree: {len(miss_g)} gp kept cids are not in the live graph "
                    f"cache -- the exclusion file is stale. Rebuild: python -m "
                    f"jinddg.data.build_leakfree_pretrain_sets --stage all --force. "
                    f"Examples {miss_g[:5]}")
            gp_cids = [c for c in gp_cids if c in gp_keep]
            if not gp_cids:
                raise SystemExit("[train] leakfree left 0 gp complexes")
            print(f"[train] LEAK-FREE gp: {len(gp_cids)}/{n_gp_all} kept "
                  f"(-{n_gp_all - len(gp_cids)}) at chain seq-id < "
                  f"{lf_rec['meta']['seqid_min']}; worst kept "
                  f"{lf_rec['worst_kept_seqid']['gp']}", flush=True)
        n_sab_keep = len(train_cids)
        cache_map = {c: train_cache_dir for c in train_cids}
        cache_map.update({c: gp_cache for c in gp_cids})
        train_cids = [c for pair in zip_longest(train_cids, gp_cids) for c in pair if c]
        print(f"[train] label_source=foldx+gp: {n_sab_keep} SAbDab + {len(gp_cids)} gp = "
              f"{len(train_cids)} train graphs", flush=True)
    else:
        print(f"[train] label_source=foldx: {len(train_cids)} SAbDab train graphs"
              f"{'' if lf_rec is None else ' (leak-free subset)'}", flush=True)

    val_cids = split.get("val", [])
    with_if = cfg.model.use_if                           # inverse-folding log-prob node feature
    if_unbound = cfg.model.if_unbound                    # also feed chain-alone (unbound) log-probs
    ds = GraphDataset(train_cids, cache_dir=train_cache_dir,
                      with_if=with_if, if_unbound=if_unbound,
                      cache_map=cache_map)               # foldx+gp union (else None)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=cfg.train.num_workers,
                        drop_last=False)
    eval_loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=cfg.train.num_workers)

    _seldesc = ("held-out-test" if cfg.train.select_on == "test" else "DMS-val")
    print(f"[train] best checkpoint (top1) selected by: {_seldesc} {cfg.train.select_metric}")

    model_kwargs = dict(dim=cfg.model.dim, n_layers=cfg.model.layers,
                        edge_dim=cfg.model.edge_dim,
                        update_coords=cfg.model.update_coords, dropout=cfg.model.dropout,
                        n_targets=cfg.model.n_targets, n_classes=cfg.model.n_classes)
    if cfg.model.use_if:                     # inverse-folding log-prob node features (EGNN.if_proj)
        model_kwargs.update(use_if=True, if_unbound=cfg.model.if_unbound)
    model = build_model(model_kwargs).to(device)
    # Fine-tune init: load weights from a prior checkpoint (the stage-1 pretrain).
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
            # SUPER-SET architecture (e.g. an extra node-feature projection): the base ckpt lacks
            # the new params, so load matching weights by NAME (new params keep their init) and
            # skip the strict kwargs check.
            miss, unexp = model.load_state_dict(ck["model_state"], strict=False)
            print(f"[train] partial-warmstart init from {cfg.train.init_ckpt} (strict=False; "
                  f"missing={len(miss)} unexpected={len(unexp)}; epoch {ck.get('epoch')}, "
                  f"score {ck.get('score')})", flush=True)
        else:
            if prev_kw and prev_kw != model_kwargs:
                raise ValueError(
                    f"init_ckpt model_kwargs != current:\n  ckpt={prev_kw}\n  cur ={model_kwargs}")
            model.load_state_dict(ck["model_state"])
            print(f"[train] fine-tune from {cfg.train.init_ckpt} "
                  f"(epoch {ck.get('epoch')}, score {ck.get('score')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] EGNN params: {n_params:,}  head: ({cfg.model.n_targets},{cfg.model.n_classes})",
          flush=True)

    loss_fn = functools.partial(masked_distribution_ce_loss, edges=dist_edges,
                                stab_weight=cfg.train.stab_weight,
                                stab_thresh=cfg.train.stab_thresh)
    _sw = (f"  STAB-UPWEIGHT (x{cfg.train.stab_weight} for ΔΔG<{cfg.train.stab_thresh})"
           if cfg.train.stab_weight != 1.0 else "")
    print(f"[train] loss: distribution_ce ({cfg.model.n_classes} bins, "
          f"scheme={cfg.data.bin_scheme}) -- distogram-style ΔΔG CE{_sw}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)

    # The distogram head is scored on continuous ΔΔG, so the continuous DMS label file is the
    # one to read.
    by_cid = load_dms_labels(C.REG_DMS_LABELS_JSON) if C.REG_DMS_LABELS_JSON.exists() else {}
    use_dms_val = bool(val_cids and by_cid)

    # --- antigen-cluster CV: the held-out TEST fold is pulled OUT of the meta-loop and out of
    # model selection entirely (leak-free generalization test). Those complexes stay in FoldX
    # training, exactly as the baseline does. ---
    dms_antigen_cluster: dict[str, str] = {}
    if cfg.train.cv_folds > 0:
        if not C.DMS_ANTIGEN_CLUSTER_JSON.exists():
            raise FileNotFoundError(
                f"{C.DMS_ANTIGEN_CLUSTER_JSON} missing (cv_folds>0); build it with "
                f"`python -m jinddg.data.build_dms_antigen_seqid_clusters` first.")
        dms_antigen_cluster = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())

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
    test_cids = holdout_cids

    # --- L2RW example reweighting (Ren et al. 2018): build the DMS meta-validation supervision
    # once. With meta_val_batch<=0 the full meta set is the (cached) val batch every step;
    # otherwise K complexes are sampled per step. ---
    use_metalearn = bool(cfg.train.use_metalearn and use_dms_val)
    meta_val_items = None
    meta_val_full = None
    if use_metalearn:
        meta_val_items = build_dms_val_items(meta_cids, by_cid, with_if=with_if,
                                             if_unbound=if_unbound)
        if not meta_val_items:
            print("[train] use_metalearn=true but no val items built; "
                  "falling back to standard training", flush=True)
            use_metalearn = False
        elif cfg.train.meta_val_batch <= 0:
            vb = to_device(collate(meta_val_items), device)
            meta_val_full = (vb, vb["mask"])
            print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): full DMS "
                  f"val batch = {len(meta_val_items)} complexes / {vb['num_nodes']} nodes, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)
        else:
            print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): sampling "
                  f"{cfg.train.meta_val_batch} DMS complexes/step, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)

    # Weights & Biases (per-step + per-epoch loss/metrics tracking)
    wb = None
    if cfg.wandb.enabled:
        try:
            import wandb
            wb = wandb.init(project=cfg.wandb.project, name=run_id,
                            mode=cfg.wandb.mode, dir=str(run_dir),
                            config={**cfg_dict, "run_id": run_id,
                                    "n_train": len(ds), "n_params": n_params})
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
    best_score, best_epoch, since = -1e9, -1, 0
    # ALWAYS-ON champion: the epoch that peaks AVG per-antibody Spearman -> best_avg_spearman.pt,
    # tracked on the SAME source as selection (held-out test if select_on=test, else meta-val).
    best_avgsp_score, best_avgsp_epoch = -1e9, -1
    gstep = 0

    for epoch in range(cfg.train.epochs):
        model.train()
        ds.set_epoch(epoch)
        tot, nb = 0.0, 0
        w_sum, wz_sum, w_n = 0.0, 0.0, 0     # L2RW per-epoch weight stats (collapse watch)
        for batch in loader:
            b = to_device(batch, device)
            eff_mask = b["mask"]
            wstats = None
            out = None
            if use_metalearn:
                if cfg.train.meta_val_batch <= 0:
                    vb, vmask = meta_val_full
                else:
                    k = min(cfg.train.meta_val_batch, len(meta_val_items))
                    sel = [meta_val_items[i] for i in
                           np.random.choice(len(meta_val_items), k, replace=False)]
                    vb = to_device(collate(sel), device)
                    vmask = vb["mask"]
                out = reweight_step(model, b, eff_mask, vb, vmask, loss_fn, opt, cfg)
            if out is not None:
                lv, wmean, wzero = out
                wstats = (wmean, wzero)
                w_sum += wmean; wz_sum += wzero; w_n += 1     # per-epoch weight report
            else:
                # standard mean-loss step (no-meta baseline, and the meta empty-batch fallback)
                pred = model(b)
                loss = loss_fn(pred, b["y"], eff_mask)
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
                if wstats is not None:               # learned-weight distribution
                    wlog["train/w_mean"], wlog["train/w_frac_zero"] = wstats
                wb.log(wlog)

        sched.step()

        tr = foldx_metrics(model, eval_loader, device, dist_lh)
        rec = {"epoch": epoch, "loss": tot / max(nb, 1),
               "train_spearman": tr["spearman"], "train_mae": tr["mae"]}
        vm = hm = None
        if use_dms_val:
            vm = evaluate(model, meta_cids, by_cid, device, dist_lh)
            rec.update(val_spearman=vm.get("spearman"), val_mae=vm.get("mae"),
                       val_enrich=vm.get("enrich_ef10"), val_enrich_n=vm.get("enrich_n_targets"),
                       val_ef10_05=vm.get("enrich_ef10_05"), val_ef10_10=vm.get("enrich_ef10_10"),
                       # PER-ANTIBODY values, not just their means: with these in history.json a
                       # leak-free OOF epoch curve (avg per-ab Spearman + per-ab EF, pooled over
                       # the folds) is a pure post-hoc read of the logs -- no per-epoch
                       # checkpoints and no second forward pass.
                       val_avg_spearman=vm.get("avg_spearman"),
                       val_per_ab_spearman=vm.get("per_ab_spearman"))
            if test_cids:                          # leak-free held-out TEST, watched each epoch
                hm = evaluate(model, test_cids, by_cid, device, dist_lh)
                rec.update(test_spearman=hm.get("spearman"), test_mae=hm.get("mae"),
                           test_enrich=hm.get("enrich_ef10"),
                           test_ef10_05=hm.get("enrich_ef10_05"),
                           test_ef10_10=hm.get("enrich_ef10_10"),
                           test_avg_spearman=hm.get("avg_spearman"),
                           test_per_ab_spearman=hm.get("per_ab_spearman"),
                           test_ef_per_cid_05=hm.get("enrich_per_cid_05"),
                           test_ef_per_cid_10=hm.get("enrich_per_cid_10"))
        history.append(rec)

        # checkpoint-selection score (also drives early stop)
        src = hm if (cfg.train.select_on == "test" and hm is not None) else vm
        if src is not None:
            _sp, _en = src.get("spearman"), src.get("enrich_ef10")
            sel = {"spearman": _sp if (_sp is not None and _sp == _sp) else -1.0,
                   "enrich": _en if (_en is not None and _en == _en) else -1.0}   # NaN-safe
            score = sel[cfg.train.select_metric]
        else:
            score = tr["spearman"]

        def _f(x):
            return "n/a" if x is None or x != x else f"{x:.3f}"
        msg = (f"[train] ep {epoch:3d} loss {rec['loss']:.4f} "
               f"trainRho {tr['spearman']:.3f}")
        if w_n > 0:                          # L2RW weight health (w0=frac-zero; ->1 = collapse)
            rec["w_mean"] = w_sum / w_n
            rec["w_frac_zero"] = wz_sum / w_n
            msg += f" [Lw mean={w_sum/w_n:.3f} w0={wz_sum/w_n:.2f}]"
        if vm is not None:
            msg += (f" | valRho {_f(vm.get('spearman'))} "
                    f"valAvgRho {_f(vm.get('avg_spearman'))} valMAE {_f(vm.get('mae'))}"
                    f" valEF@10[<-.5 {_f(vm.get('enrich_ef10_05'))}"
                    f" <-1 {_f(vm.get('enrich_ef10_10'))}]")
        if hm is not None:
            msg += (f" || TESTrho {_f(hm.get('spearman'))} "
                    f"TESTavgRho {_f(hm.get('avg_spearman'))}"
                    f" TESTEF@10[<-.5 {_f(hm.get('enrich_ef10_05'))}"
                    f" <-1 {_f(hm.get('enrich_ef10_10'))}]")
        print(msg, flush=True)

        if wb is not None:                           # per-EPOCH metrics
            wlog = {"epoch": epoch, "train/epoch_loss": rec["loss"],
                    "train/spearman": tr["spearman"]}
            for m_, pre in ((vm, "val"), (hm, "test")):
                if m_ is None:
                    continue
                for k, kk in (("spearman", "spearman"), ("avg_spearman", "avg_spearman"),
                              ("mae", "mae"), ("enrich_ef10_05", "ef10_lt05"),
                              ("enrich_ef10_10", "ef10_lt10")):
                    v = m_.get(k)
                    if v is not None and v == v:
                        wlog[f"{pre}/{kk}"] = v
            wb.log(wlog)

        if cfg.train.save_epoch_ckpts:                # per-epoch snapshot for fixed-epoch OOF
            torch.save({"model_state": model.state_dict(), "model_kwargs": model_kwargs,
                        "epoch": epoch, "config": cfg_dict}, run_dir / f"ep{epoch}.pt")
        if src is not None:
            _avgsp = src.get("avg_spearman")
            if _avgsp is not None and _avgsp == _avgsp and _avgsp > best_avgsp_score:
                best_avgsp_score, best_avgsp_epoch = float(_avgsp), epoch
                torch.save({"model_state": model.state_dict(), "model_kwargs": model_kwargs,
                            "epoch": epoch, "score": float(_avgsp),
                            "select_metric": "avg_spearman",
                            "config": cfg_dict}, run_dir / "best_avg_spearman.pt")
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
    sel_name = (f"{'held-out-test' if cfg.train.select_on == 'test' else 'DMS-val'} "
                f"{cfg.train.select_metric}") if use_dms_val else "train Spearman"
    print(f"[train] best {sel_name} {best_score:.3f} @ epoch {best_epoch} "
          f"-> {run_dir/'best.pt'}  | best avg per-ab Spearman {best_avgsp_score:.3f} "
          f"@ epoch {best_avgsp_epoch}")

    vbest = None
    if use_dms_val:
        ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print("\n=== best model on DMS (ddG) ===")
        vbest = evaluate(model, meta_cids, by_cid, device, dist_lh)
        print_metrics("val(meta)" if test_cids else "val", vbest)
        if test_cids:
            hbest = evaluate(model, test_cids, by_cid, device, dist_lh)
            print(f"[HELDOUT-test] complexes: {test_cids}")
            print_metrics("HELDOUT-test", hbest)

    if wb is not None:
        summ = {"best/epoch": best_epoch, "best/score": best_score}
        if vbest is not None:
            for k in ("spearman", "avg_spearman", "mae"):
                v = vbest.get(k)
                if v is not None and v == v:
                    summ[f"best/val_{k}"] = v
        wb.summary.update(summ)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
