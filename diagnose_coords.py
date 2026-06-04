#!/usr/bin/env python3
"""(1) Find the data trigger for the NaN: nodes with pos==0 (missing CA) and
edges connecting coincident nodes (dist2==0). (2) Verify the fixed model
(coord-update ON) trains without NaN gradients. Runs on GPU."""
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


def scan_coords():
    split = json.loads(C.SPLIT_JSON.read_text())
    cids = split["train"] + split["val"]
    n_zero = 0
    graphs_with_zero = 0
    coincident = []
    for cid in cids:
        d = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
        pos, ei = d["pos"], d["edge_index"]
        zero = (pos.abs().sum(1) == 0)
        nz = int(zero.sum())
        n_zero += nz
        graphs_with_zero += int(nz > 0)
        if ei.numel():
            rel = pos[ei[0]] - pos[ei[1]]
            d2 = (rel * rel).sum(1)
            z = (d2 < 1e-10).nonzero().flatten()
            for k in z[:2]:
                i, j = int(ei[0, k]), int(ei[1, k])
                coincident.append(
                    (cid, f"{d['node_chain'][i]}{d['node_label_seq'][i]}",
                     f"{d['node_chain'][j]}{d['node_label_seq'][j]}",
                     "pos0" if bool(zero[i]) else "real", pos[i].tolist()))
    print(f"[scan] nodes with pos==0 (missing CA): {n_zero} "
          f"across {graphs_with_zero} graphs")
    print(f"[scan] coincident-connected (dist2==0) edge examples: {len(coincident)}")
    for c in coincident[:15]:
        print("   ", c)


def verify_fixed(device, max_steps):
    print(f"\n[verify] fixed model, coord_update=ON, device={device}", flush=True)
    split = json.loads(C.SPLIT_JSON.read_text())
    train = split["train"][:512]
    ds = GraphDataset(train)
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate)
    alpha = inverse_freq_alpha(class_counts(train), C.N_CLASSES, device)
    torch.manual_seed(0)
    model = EGNN(update_coords=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    step = 0
    for _ in range(20):
        for batch in loader:
            step += 1
            if step > max_steps:
                print(f"[verify] OK -- {max_steps} steps, no NaN (fix works)")
                return
            b = to_device(batch, device)
            loss = masked_emd_loss(model(b), b["y"], b["mask"], gamma=2.0, alpha=alpha)
            opt.zero_grad()
            loss.backward()
            gbad = [n for n, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()]
            if gbad or not torch.isfinite(loss):
                print(f"[verify] STILL NaN at step {step}: loss_finite="
                      f"{bool(torch.isfinite(loss))}, bad_grads={gbad[:4]}")
                return
            clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 25 == 0:
                print(f"[verify] step {step} loss {float(loss):.4f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=250)
    a = ap.parse_args()
    scan_coords()
    verify_fixed(a.device, a.max_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
