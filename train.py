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
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

import config as C
from dataset import (GraphDataset, build_dms_val_items, class_counts, collate,
                     mode_mask, to_device)
from egnn import EGNN, masked_emd_loss, masked_focal_loss
from egnn.losses import inverse_freq_alpha
from eval_dms import evaluate, load_dms_labels, print_metrics
from metalearn import MetaWeightNet, mwnet_step, reweight_step


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


@torch.no_grad()
def foldx_metrics(model, loader, device, mode: str = "all") -> dict:
    """Train-set metrics on FoldX masked labels (sanity / overfit check)."""
    model.eval()
    yt, yp = [], []
    for batch in loader:
        b = to_device(batch, device)
        logits = model(b)                              # [N,20,3]
        m = mode_mask(b["mask"], mode).bool()          # [N,20]
        if m.any():
            yp.append(logits[m].argmax(-1).cpu().numpy())   # [M,3] -> [M]
            yt.append(b["y"][m].cpu().numpy())
    if not yt:
        return {"acc": 0.0, "macro_f1": 0.0}
    yt = np.concatenate(yt); yp = np.concatenate(yp)
    return {"acc": float((yt == yp).mean()),
            "macro_f1": float(f1_score(yt, yp, labels=[0, 1, 2],
                                       average="macro", zero_division=0))}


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
    train_cids = split["train"]
    if cfg.train.max_graphs:
        train_cids = train_cids[:cfg.train.max_graphs]
    val_cids = split.get("val", [])

    ds = GraphDataset(train_cids)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=cfg.train.num_workers,
                        drop_last=False)
    eval_loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=cfg.train.num_workers)
    print(f"[train] train graphs: {len(ds)}  device: {device}")

    counts = class_counts(train_cids, mode=mode)
    print(f"[train] class counts (stab/neutral/destab) [{mode}]: {counts}")
    alpha = (inverse_freq_alpha(counts, C.N_CLASSES, device, power=cfg.train.alpha_power)
             if cfg.train.alpha else None)
    if alpha is not None:
        print(f"[train] class weights (alpha, power={cfg.train.alpha_power}): "
              f"{[round(x, 3) for x in alpha.tolist()]}")
    print(f"[train] best checkpoint (top1) selected by DMS-val: {cfg.train.select_metric}")

    model_kwargs = dict(dim=cfg.model.dim, n_layers=cfg.model.layers,
                        edge_dim=cfg.model.edge_dim,
                        update_coords=cfg.model.update_coords, dropout=cfg.model.dropout,
                        n_targets=cfg.model.n_targets, n_classes=cfg.model.n_classes,
                        target_aware_head=cfg.model.target_aware_head)
    model = EGNN(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] EGNN params: {n_params:,}  head: ({cfg.model.n_targets},{cfg.model.n_classes})")

    loss_fn = masked_emd_loss if cfg.train.loss == "emd" else masked_focal_loss
    print(f"[train] loss: {cfg.train.loss} (gamma={cfg.train.gamma}, "
          f"alpha={'on' if alpha is not None else 'off'})")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)

    by_cid = load_dms_labels() if C.DMS_LABELS_JSON.exists() else {}
    use_dms_val = bool(val_cids and by_cid)

    # Held-out DMS test set: pull K complexes OUT of the meta-loop AND model selection
    # entirely, so the metalearn reweighting never sees their DMS labels -> a true
    # leakage-free generalization test. They remain in FoldX training (same as baseline),
    # and are scored only at the end (+ logged each epoch to watch for divergence).
    holdout_cids: list[str] = []
    meta_cids = list(val_cids)
    if use_dms_val and (cfg.train.meta_n_folds > 0 or cfg.train.meta_holdout_n > 0):
        labeled = [c for c in val_cids if by_cid.get(c)]
        if cfg.train.meta_n_folds > 0:
            # deterministic K-fold partition (FIXED seed 0 so every fold shares ONE
            # partition); np.array_split(22, 5) -> sizes [5,5,4,4,4]. fold meta_fold = TEST.
            order = np.random.default_rng(0).permutation(len(labeled))
            shuffled = [labeled[i] for i in order]
            folds = [list(f) for f in np.array_split(shuffled, cfg.train.meta_n_folds)]
            kf = cfg.train.meta_fold % cfg.train.meta_n_folds
            holdout_cids = sorted(str(c) for c in folds[kf])
            print(f"[train] CV {cfg.train.meta_n_folds}-fold (sizes "
                  f"{[len(f) for f in folds]}); fold {kf} = TEST", flush=True)
        else:
            k = min(cfg.train.meta_holdout_n, max(0, len(labeled) - 1))
            holdout_cids = sorted(np.random.default_rng(cfg.train.seed)
                                  .choice(labeled, size=k, replace=False).tolist())
        meta_cids = [c for c in val_cids if c not in holdout_cids]
        print(f"[train] HELD-OUT test ({len(holdout_cids)} complexes, excluded from "
              f"meta-loop & selection): {holdout_cids}", flush=True)
        print(f"[train] meta/selection DMS complexes: {len(meta_cids)}", flush=True)

    # Meta-learning example reweighting (Ren et al. 2018): build the DMS-validation
    # supervision once. With meta_val_batch<=0 the full DMS set is the (cached) val
    # batch every step; otherwise we sample K complexes per step.
    use_metalearn = bool(cfg.train.use_metalearn and use_dms_val)
    meta_val_items = None
    meta_val_full = None
    if use_metalearn:
        meta_val_items = build_dms_val_items(meta_cids, by_cid, mode=mode)
        if not meta_val_items:
            print("[train] use_metalearn=true but no DMS val items built; "
                  "falling back to standard training", flush=True)
            use_metalearn = False
        elif cfg.train.meta_val_batch <= 0:
            vb = to_device(collate(meta_val_items), device)
            meta_val_full = (vb, mode_mask(vb["mask"], mode))
            print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): full DMS val batch "
                  f"= {len(meta_val_items)} complexes / {vb['num_nodes']} nodes, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)
        else:
            print(f"[train] metalearn ON ({cfg.train.meta_weight_unit}-unit weights): sampling "
                  f"{cfg.train.meta_val_batch} DMS complexes/step, "
                  f"meta_lr={cfg.train.meta_lr}", flush=True)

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
                if cfg.train.meta_val_batch <= 0:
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
                                        opt, cfg, alpha)   # None if batch has no labels
            if out is not None:
                lv, wmean, wzero = out
                wstats = (wmean, wzero)
            else:
                # standard mean-loss step (baseline path, and meta empty-batch fallback)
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
        sched.step()

        tr = foldx_metrics(model, eval_loader, device, mode=mode)
        rec = {"epoch": epoch, "loss": tot / max(nb, 1),
               "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"]}
        hm = None
        if use_dms_val:
            vm = evaluate(model, meta_cids, by_cid, device, mode=mode)
            ad = vm.get("auroc_destab_vs_rest")
            asb = vm.get("auroc_stab_vs_rest")
            rec.update(val_macro_f1=vm["macro_f1"], val_acc=vm["accuracy"],
                       val_auroc_destab=ad, val_auroc_stab=asb)
            if holdout_cids:                       # leak-free held-out, watched each epoch
                hm = evaluate(model, holdout_cids, by_cid, device, mode=mode)
                rec.update(test_macro_f1=hm["macro_f1"], test_acc=hm["accuracy"],
                           test_auroc_destab=hm.get("auroc_destab_vs_rest"))
            # checkpoint-selection score: meta-val by default; held-out if select_on=="test"
            src = hm if (cfg.train.select_on == "test" and hm is not None) else vm
            sad = src.get("auroc_destab_vs_rest")
            sas = src.get("auroc_stab_vs_rest")
            saur = [x for x in (sad, sas) if x is not None]
            sel = {"macro_f1": src["macro_f1"], "acc": src["accuracy"],
                   "auroc_destab": sad if sad is not None else 0.0,
                   "mean_auroc": (sum(saur) / len(saur)) if saur else 0.0}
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
            if hm is not None:
                msg += (f" || TESTf1 {hm['macro_f1']:.3f} TESTacc {hm['accuracy']:.3f} "
                        f"TESTaurocD {_f(hm.get('auroc_destab_vs_rest'))}")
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
                for cn in C.CLASS_NAMES:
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
    print(f"[train] best DMS-val {cfg.train.select_metric if use_dms_val else 'trainF1'} "
          f"{best_score:.3f} @ epoch {best_epoch} -> {run_dir/'best.pt'}")

    if use_dms_val:
        ckpt = torch.load(run_dir / "best.pt", map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print("\n=== best model on DMS ===")
        vbest = evaluate(model, meta_cids, by_cid, device, mode=mode)
        print_metrics("val(meta)" if holdout_cids else "val", vbest)
        if holdout_cids:
            hbest = evaluate(model, holdout_cids, by_cid, device, mode=mode)
            print(f"[heldout] complexes: {holdout_cids}")
            print_metrics("HELDOUT-test", hbest)
        else:
            tbest = (evaluate(model, split["test"], by_cid, device, mode=mode)
                     if split.get("test") else None)
            if tbest:
                print_metrics("test", tbest)
        if wb is not None:
            summ = {"best/epoch": best_epoch, "best/val_macro_f1": vbest["macro_f1"],
                    "best/val_acc": vbest["accuracy"],
                    "best/val_ordinal_mae": vbest["ordinal_mae"]}
            for k, kk in [("auroc_destab_vs_rest", "best/val_auroc_destab"),
                          ("auroc_stab_vs_rest", "best/val_auroc_stab")]:
                if vbest.get(k) is not None:
                    summ[kk] = vbest[k]
            wb.summary.update(summ)
    if wb is not None:
        wb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
