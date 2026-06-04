#!/usr/bin/env python3
"""Pinpoint where NaN first appears during ACTUAL training (batched + optimizer).
Runs a mini training loop and checks finiteness of logits -> loss -> grads ->
params at every step, reporting the first failure and its location. Tests with
coordinate updates ON and OFF to isolate the cause. Default CPU (fast)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import GraphDataset, class_counts, collate, to_device
from egnn import EGNN, inverse_freq_alpha, masked_emd_loss


def run(update_coords: bool, device: str, n_graphs: int, max_steps: int):
    print(f"\n===== coord_update={update_coords} device={device} =====", flush=True)
    split = json.loads(C.SPLIT_JSON.read_text())
    train = split["train"][:n_graphs]
    ds = GraphDataset(train)
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate)
    alpha = inverse_freq_alpha(class_counts(train), C.N_CLASSES, device)
    torch.manual_seed(0)
    model = EGNN(update_coords=update_coords).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    step = 0
    for epoch in range(10):
        for batch in loader:
            step += 1
            if step > max_steps:
                print(f"  reached {max_steps} steps, no NaN. last loss ok."); return
            b = to_device(batch, device)
            logits = model(b)
            lamax = float(logits.abs().max())
            if not torch.isfinite(logits).all():
                print(f"  !! NaN/Inf in LOGITS at step {step} (|logit|max prev grew to {lamax})")
                return
            loss = masked_emd_loss(logits, b["y"], b["mask"], gamma=2.0, alpha=alpha)
            if not torch.isfinite(loss):
                print(f"  !! NaN/Inf in LOSS at step {step}")
                return
            opt.zero_grad()
            loss.backward()
            gbad = [n for n, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()]
            if gbad:
                gn = float(sum(p.grad.norm()**2 for _, p in model.named_parameters()
                               if p.grad is not None and torch.isfinite(p.grad).all())**0.5)
                print(f"  !! NaN/Inf in GRAD at step {step}: {gbad[:6]} (finite-grad-norm={gn:.2e})")
                return
            clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            pbad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
            if pbad:
                print(f"  !! NaN/Inf in PARAM after step {step}: {pbad[:6]}")
                return
            if step % 10 == 0:
                print(f"  step {step:4d} loss {float(loss):.4f} |logit|max {lamax:.2f}",
                      flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-graphs", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=400)
    a = ap.parse_args()
    run(update_coords=True, device=a.device, n_graphs=a.n_graphs, max_steps=a.max_steps)
    run(update_coords=False, device=a.device, n_graphs=a.n_graphs, max_steps=a.max_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
