#!/usr/bin/env python3
"""Phase-A pretraining: freeze the single track (EGNN), train the PairformerEpi ε-head on FoldX
PSEUDO-LABEL double + triple mutations. NO meta-learning, NO CV fold (single model). Validation and
evaluation run on ALL DMS multiple mutations (double n=2 + n>=3), every epoch.

    ΔΔG_pred(M) = Σ_i s(i,a_i) + Σ_{i<j} g(d_ij)·ε(i,a_i;j,a_j)      (s = frozen EGNN single mean)

Trained by magnitude-reweighted Huber of ΔΔG_pred vs FoldX double/triple ΔΔG, per complex (EGNN +
Pairformer forward ONCE per complex). The ε-head never sees DMS -> its DMS eval is leak-free w.r.t.
the head; the frozen backbone s carries the usual (pre-existing) DMS-meta-val touch, which cancels in
the model-vs-additive delta.

    srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=96G -t 12:00:00 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u train_pairformer_epi_foldx.py --run-name pfepi_foldx \
        > runs/pfepi_foldx.log 2>&1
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

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from dataset import attach_if, attach_mpnn, collate, to_device
from egnn.pairformer_epi import PairformerEpi, N_AA
from eval_double_mut import attach_geom, build_combo_arrays
from eval_pairformer_epi import evaluate

RUNS = C.RUNS_DIR


def collect_foldx_cids(max_cids: int = 0):
    """SAbDab cids with a FoldX double cache + graphs_reg + if + mpnn, minus scFv-bug EXCLUDE_CIDS."""
    excl = set(getattr(C, "EXCLUDE_CIDS", set()))
    cids = []
    for p in sorted(glob.glob(str(C.DOUBLE_MUT_CACHE / "*.pt"))):
        cid = Path(p).stem
        if cid in excl:
            continue
        if not ((C.REG_GRAPH_CACHE / f"{cid}.pt").exists()
                and C.if_logits_path(cid).exists() and C.mpnn_struct_path(cid).exists()):
            continue
        cids.append(cid)
        if max_cids and len(cids) >= max_cids:
            break
    return cids


def load_foldx_complex(cid: str):
    """graphs_reg graph (+mpnn/if/geom, CPU) + FoldX double & triple variants as (nodes,aas,ddg,nmut)."""
    d = torch.load(C.REG_GRAPH_CACHE / f"{cid}.pt", map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=False, required=True)
    attach_if(d, cid, dms=False, required=True, want_unbound=True)
    attach_geom(d)
    L = int(d["num_nodes"])
    variants = []
    m = torch.load(C.double_mut_path(cid), map_location="cpu", weights_only=False)
    ii, jj = m["idx_i"].tolist(), m["idx_j"].tolist()
    ai, aj, dg = m["aa_i"].tolist(), m["aa_j"].tolist(), m["ddg"].tolist()
    for i, j, a, b, g in zip(ii, jj, ai, aj, dg):
        if 0 <= i < L and 0 <= j < L and 0 <= a < N_AA and 0 <= b < N_AA:
            variants.append(([i, j], [a, b], float(g), 2))
    tp = C.triple_mut_path(cid)
    if tp.exists():
        t = torch.load(tp, map_location="cpu", weights_only=False)
        nodes, aas, dg = t["nodes"].tolist(), t["aas"].tolist(), t["ddg"].tolist()
        for ns, ax, g in zip(nodes, aas, dg):
            if all(0 <= n < L for n in ns) and all(0 <= x < N_AA for x in ax):
                variants.append((list(ns), list(ax), float(g), len(ns)))
    return d, variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", default="/home/psh/MetaLearning/ckpt/l2rwsr_l3_cv_f0_*/ep5.pt",
                    help="frozen EGNN backbone (single track). No fold here -> any fold is fine.")
    ap.add_argument("--run-name", default="pfepi_foldx")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-accum", type=int, default=8, help="complexes per optimizer step")
    ap.add_argument("--n-complexes", type=int, default=2000,
                    help="preloaded FoldX complexes to train on (0 = all ~4967; needs more RAM/time)")
    ap.add_argument("--max-var", type=int, default=512, help="FoldX variants sampled per complex per step")
    ap.add_argument("--epi-reweight", type=float, default=1.0,
                    help="Huber weight = 1 + w·|ddg - Σs| (mean-normalised); 0 = plain Huber")
    ap.add_argument("--huber-beta", type=float, default=1.0)
    ap.add_argument("--d-single", type=int, default=384)
    ap.add_argument("--d-pair", type=int, default=128)
    ap.add_argument("--n-block", type=int, default=4)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--use-gate", type=int, default=1)
    ap.add_argument("--eps-init-scale", type=float, default=0.1)
    ap.add_argument("--bin-scheme", default="nu15")
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--dist-lo", type=float, default=-4.0)
    ap.add_argument("--dist-hi", type=float, default=8.0)
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    _, centers = C.dist_bins(a.bin_scheme, a.dist_lo, a.dist_hi, a.n_bins)

    # ---- model: frozen EGNN backbone + trainable Pairformer ε-head ----
    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = PairformerEpi(egnn_kwargs=ck["model_kwargs"], centers=centers, n_bins=a.n_bins,
                          d_single=a.d_single, d_pair=a.d_pair, n_block=a.n_block, p_drop=a.p_drop,
                          use_gate=bool(a.use_gate), eps_init_scale=a.eps_init_scale).to(dev)
    model.egnn.load_state_dict(ck["model_state"], strict=False)
    for p in model.egnn.parameters():
        p.requires_grad_(False)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[pfx] frozen backbone {ck_path} | trainable {n_tr/1e6:.2f}M (Pairformer+ε head+gate)", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)

    # ---- preload FoldX complexes (no fold; single model) ----
    all_cids = collect_foldx_cids()
    if a.n_complexes and len(all_cids) > a.n_complexes:
        all_cids = random.Random(a.seed).sample(all_cids, a.n_complexes)
    cache = {}
    n_var = 0
    for k, cid in enumerate(all_cids):
        try:
            d, variants = load_foldx_complex(cid)
        except Exception as e:  # noqa: BLE001
            continue
        if variants:
            cache[cid] = (d, variants); n_var += len(variants)
        if (k + 1) % 500 == 0:
            print(f"[pfx] preloaded {k+1}/{len(all_cids)} ...", flush=True)
    cids = list(cache)
    print(f"[pfx] FoldX train: {len(cids)} complexes (of {len(all_cids)} sampled), "
          f"{n_var} double+triple variants; NO fold, NO meta. Eval on ALL DMS multi.", flush=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / f"{a.run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path,
                                                     "n_train_complexes": len(cids)}, indent=1))
    history = []; best = -1e9; best_ep = -1

    def step_loss(cid):
        d, variants = cache[cid]
        b = to_device(collate([d]), dev)
        cb = d["cb_pos"].to(dev).float()
        model.egnn.eval()
        h, s = model.encode_single(b)
        z = model.pair_reps(h, d, b["aa_idx"], b["side"], dev)
        vs = variants if len(variants) <= a.max_var else rng.sample(variants, a.max_var)
        arr, _ = build_combo_arrays([(v[0], v[1]) for v in vs], 0, dev)
        tgt = torch.tensor([v[2] for v in vs], device=dev, dtype=torch.float32)
        pred = model.composed_ddg(s, z, b["aa_idx"], cb, arr)
        sv = s[arr["combo_single_node"], arr["combo_single_aa"]]
        add = s.new_zeros(int(arr["n_combo"])).index_add(0, arr["combo_single_gid"], sv).detach()
        w = 1.0 + a.epi_reweight * (tgt - add).abs()
        w = w / w.mean().clamp_min(1e-6)
        return (w * F.smooth_l1_loss(pred, tgt, beta=a.huber_beta, reduction="none")).mean()

    for ep in range(a.epochs):
        model.train(); model.egnn.eval()
        random.Random(a.seed + ep).shuffle(cids)
        t0 = time.time(); sum_l = 0.0; nb = 0
        opt.zero_grad()
        for i, cid in enumerate(cids):
            loss = step_loss(cid)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at {cid}: {float(loss)}")
            (loss / a.grad_accum).backward()
            sum_l += float(loss.detach()); nb += 1
            if (i + 1) % a.grad_accum == 0 or (i + 1) == len(cids):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad()
        dt = time.time() - t0
        res = evaluate(model, dev, only_cids=None, verbose=False, multi=True)   # ALL DMS
        scores = [res[k] for k in ("double_avg", "multi_avg") if res.get(k) == res.get(k)]
        score = float(np.mean(scores)) if scores else float("-inf")
        rec = {"epoch": ep, "loss": sum_l / max(nb, 1), "score": score, **res}
        line = (f"[ep {ep:03d}] loss {rec['loss']:.4f} ({dt:.0f}s) | DMS double ρ {res['double_avg']:.4f} "
                f"(add {res['double_add_avg']:.4f}) multi ρ {res['multi_avg']:.4f} "
                f"(add {res['multi_add_avg']:.4f}) score {score:.4f}")
        if score > best:
            best = score; best_ep = ep
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "epoch": ep, "eval": res}, run_dir / "best.pt")
            line += "  *BEST*"
        if a.save_epoch_ckpts:
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "epoch": ep}, run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))

    print(f"[pfx] done. best DMS score {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
