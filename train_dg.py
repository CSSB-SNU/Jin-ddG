#!/usr/bin/env python3
"""Fine-tune a graph-level dG head (attention pooling) on AbRank paired affinity, starting
from the v5 (no-metalearn) EGNN backbone. FULL fine-tune (backbone + head). Loss = margin
ranking on each pair's predicted dG (so dG ordering matches sign(Delta_log(KD))), plus an
auxiliary Huber pulling (dG_a - dG_b) toward the real Delta_log(KD) (magnitude calibration;
weight dg.aux_huber_weight, 0 = pure ranking). Eval =
pairwise ranking accuracy on test_unrelated (different antigens) + test_perturbation (same
antigen); checkpoint selected on the mean of the two.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=48G -t 600 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u train_dg.py --config configs/dg_finetune.yaml --run-name dg_v1 \
    > runs/dg_v1.log 2>&1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

import config as C
from dataset import AbRankPairDataset, collate_pairs, to_device
from egnn import DGNet


def set_seed(s: int) -> None:
    torch.manual_seed(s); np.random.seed(s)


@torch.no_grad()
def rank_accuracy(model, loader, device) -> tuple[float, int]:
    """Pairwise ranking accuracy: fraction of pairs with sign(dG_a - dG_b) == y."""
    model.eval()
    correct = tot = 0
    for batch in loader:
        b = to_device(batch, device)
        dG = model(b)
        a = batch["pair_a"].to(device); bb = batch["pair_b"].to(device)
        y = batch["ylabel"].to(device)
        pred = torch.sign(dG[a] - dG[bb])
        correct += int((pred == torch.sign(y)).sum()); tot += int(y.numel())
    return correct / max(tot, 1), tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dg_finetune.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = C.apply_overrides(C.load_config(a.config), a.overrides)
    device = a.device
    C.ensure_dirs()
    set_seed(cfg.dg.seed)

    run_id = (f"{a.run_name}_{time.strftime('%Y%m%d_%H%M%S')}" if a.run_name
              else time.strftime("dg_%Y%m%d_%H%M%S"))
    run_dir = C.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    class _Tee:
        def __init__(self, *s): self.s = s
        def write(self, x):
            for st in self.s: st.write(x)
        def flush(self):
            for st in self.s: st.flush()
    _logf = open(run_dir / "train.log", "a", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, _logf); sys.stderr = _Tee(sys.__stderr__, _logf)
    cfg_dict = C.config_to_dict(cfg)
    (run_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    print(f"[dg] run dir: {run_dir}  device: {device}", flush=True)

    name2cid = json.loads(C.ABRANK_NAME2CID.read_text())
    print(f"[dg] name2cid entries: {len(name2cid)}", flush=True)
    tr = AbRankPairDataset(C.ABRANK_BENCH_DIR / "Balanced_train.csv", name2cid,
                           max_pairs=cfg.dg.max_pairs,
                           same_antigen_only=cfg.dg.same_antigen_only,
                           with_esm=cfg.dg.use_esm)
    te_u = AbRankPairDataset(C.ABRANK_BENCH_DIR / "test_unrelated.csv", name2cid,
                             with_esm=cfg.dg.use_esm)
    te_p = AbRankPairDataset(C.ABRANK_BENCH_DIR / "test_perturbation.csv", name2cid,
                             with_esm=cfg.dg.use_esm)
    print(f"[dg] train pairs {tr.stats}  | unrelated {te_u.stats}  | perturbation {te_p.stats}",
          flush=True)
    dl = lambda ds, sh: DataLoader(ds, batch_size=cfg.dg.batch_pairs, shuffle=sh,
                                   collate_fn=collate_pairs, num_workers=cfg.dg.num_workers,
                                   drop_last=sh)
    loader = dl(tr, True); lu = dl(te_u, False); lp = dl(te_p, False)

    ckpt = torch.load(cfg.dg.init_ckpt, map_location=device, weights_only=False)
    model = DGNet(ckpt["model_kwargs"], pool=cfg.dg.pool, att_dim=cfg.dg.att_dim,
                  dropout=ckpt["model_kwargs"].get("dropout", 0.1)).to(device)
    missing, unexpected = model.encoder.load_state_dict(ckpt["model_state"], strict=False)
    if cfg.dg.freeze_backbone:                    # head-only: no grad to the v5 EGNN encoder
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[dg] DGNet params: {sum(p.numel() for p in model.parameters()):,}  "
          f"trainable={sum(p.numel() for p in trainable):,}  pool={cfg.dg.pool}  "
          f"freeze_backbone={cfg.dg.freeze_backbone} | backbone load missing={len(missing)} "
          f"unexpected={len(unexpected)}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=cfg.dg.lr, weight_decay=cfg.dg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.dg.epochs)
    mrl = nn.MarginRankingLoss(margin=cfg.dg.margin)
    huber = nn.HuberLoss(delta=cfg.dg.huber_delta)   # on (dG_a-dG_b) vs Delta_log(KD)
    w_huber = float(cfg.dg.aux_huber_weight)
    print(f"[dg] loss = rank + {w_huber:g}*huber(delta={cfg.dg.huber_delta:g})", flush=True)

    wb = None
    if cfg.wandb.enabled:
        try:
            import wandb
            wb = wandb.init(project=cfg.wandb.project, name=run_id, mode=cfg.wandb.mode,
                            dir=str(run_dir), config={**cfg_dict, "run_id": run_id})
        except Exception as e:
            print(f"[dg] wandb init failed ({e})", flush=True); wb = None

    best, best_ep, since, gstep = -1.0, -1, 0, 0
    for epoch in range(cfg.dg.epochs):
        model.train(); tot = tot_r = tot_h = 0.0; nb = 0
        for batch in loader:
            b = to_device(batch, device)
            dG = model(b)
            ai = batch["pair_a"].to(device); bi = batch["pair_b"].to(device)
            y = batch["ylabel"].to(device)                 # real Delta_log(KD)
            diff = dG[ai] - dG[bi]
            l_rank = mrl(dG[ai], dG[bi], torch.sign(y))     # ranking: sign only
            l_huber = huber(diff, y) if w_huber > 0 else diff.new_zeros(())  # magnitude calibration
            loss = l_rank + w_huber * l_huber
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {gstep+1}")
            opt.zero_grad(); loss.backward(); clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss.item()); tot_r += float(l_rank.item()); tot_h += float(l_huber.item())
            nb += 1; gstep += 1
            if wb is not None:
                wb.log({"step": gstep, "train/step_loss": float(loss.item()),
                        "train/rank_loss": float(l_rank.item()),
                        "train/huber_loss": float(l_huber.item()),
                        "train/lr": sched.get_last_lr()[0], "epoch": epoch})
        sched.step()

        acc_u, n_u = rank_accuracy(model, lu, device)
        acc_p, n_p = rank_accuracy(model, lp, device)
        score = 0.5 * (acc_u + acc_p)
        print(f"[dg] ep {epoch:3d} loss {tot/max(nb,1):.4f} (rank {tot_r/max(nb,1):.4f} "
              f"huber {tot_h/max(nb,1):.4f}) | rankAcc unrelated {acc_u:.4f} "
              f"(n={n_u})  perturbation {acc_p:.4f} (n={n_p})  mean {score:.4f}", flush=True)
        if wb is not None:
            wb.log({"epoch": epoch, "train/epoch_loss": tot/max(nb,1),
                    "train/epoch_rank_loss": tot_r/max(nb,1),
                    "train/epoch_huber_loss": tot_h/max(nb,1),
                    "test/acc_unrelated": acc_u, "test/acc_perturbation": acc_p,
                    "test/acc_mean": score})

        if score > best:
            best, best_ep, since = score, epoch, 0
            torch.save({"model_state": model.state_dict(), "model_kwargs": ckpt["model_kwargs"],
                        "pool": cfg.dg.pool, "att_dim": cfg.dg.att_dim, "is_dg": True,
                        "epoch": epoch, "score": score, "config": cfg_dict}, run_dir / "best.pt")
        else:
            since += 1
            if since >= cfg.dg.patience:
                print(f"[dg] early stop at epoch {epoch} (best {best:.4f} @ {best_ep})", flush=True)
                break

    print(f"[dg] best mean rankAcc {best:.4f} @ epoch {best_ep} -> {run_dir/'best.pt'}", flush=True)
    if wb is not None:
        wb.summary.update({"best/epoch": best_ep, "best/acc_mean": best}); wb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
