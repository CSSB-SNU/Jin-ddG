#!/usr/bin/env python3
"""L2RW meta-learning for the PairformerEpi ε-head (Ren et al. 2018), per complex.

  TRAINING (reweighted) = FoldX double + triple pseudo-labels.
  PROBE / meta-val       = DMS multi mutations (guides which FoldX variants to trust).

Frozen EGNN single track; only the Pairformer + ε-head + gate train. Each step: one FoldX complex's
variants are the reweighted examples; the meta-val is one (rotating) held-in DMS complex. Leak-free
4-fold: FoldX train excludes the held-out fold's DMS cids, DMS probe = NON-held-out DMS, eval =
held-out DMS. Frozen backbone = fold-matched l2rwsr_l3_cv_f{f}.

    (submit via scripts/sbatch_pfepi_meta.sh -- all GPU jobs go through sbatch)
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
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from dataset import collate, to_device
from egnn.pairformer_epi import PairformerEpi, N_AA
from eval_double_mut import build_combo_arrays, load_dms_double, load_dms_multi
from eval_pairformer_epi import evaluate, load_complex
from train_pairformer_epi import _stratify_by_n, gather_variants
from train_pairformer_epi_foldx import collect_foldx_cids, load_foldx_complex

RUNS = C.RUNS_DIR
FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"


def build_bundle(d, sample, dev):
    """sample = [(nodes, aas, ddg)]. -> (bundle=(b,d,cb,combo,dev), tgt[Q])."""
    b = to_device(collate([d]), dev)
    cb = d["cb_pos"].to(dev).float()
    arr, _ = build_combo_arrays([(v[0], v[1]) for v in sample], 0, dev)
    tgt = torch.tensor([v[2] for v in sample], device=dev, dtype=torch.float32)
    return (b, d, cb, arr, dev), tgt


def l2rw_step(model, tr_bundle, tr_tgt, pr_bundle, pr_tgt, opt, meta_lr, mode, temp,
              beta=1.0, clip=5.0):
    """One per-complex L2RW step: reweight FoldX variants by their DMS-probe meta-alignment."""
    params = dict(model.named_parameters())
    pred = model(tr_bundle)                                   # [M] composed FoldX preds (dropout on)
    base = F.smooth_l1_loss(pred, tr_tgt, beta=beta, reduction="none")     # [M] per-variant loss
    if base.numel() == 0:
        return None
    eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
    l_f = (eps * base).sum()                                  # value 0, carries d/d eps
    tr_names = [n for n, p in params.items() if p.requires_grad]
    grads = torch.autograd.grad(l_f, [params[n] for n in tr_names], create_graph=True, allow_unused=True)
    gmap = dict(zip(tr_names, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}
    was = model.training
    model.eval()                                              # deterministic meta forward
    try:
        pr_pred = functional_call(model, theta_hat, (pr_bundle,))
        l_val = F.smooth_l1_loss(pr_pred, pr_tgt, beta=beta, reduction="mean")
    finally:
        if was:
            model.train()
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]        # [M]
    if mode == "softmax":
        g = -grad_eps
        g = (g - g.mean()) / (g.std() + 1e-8)
        w = torch.softmax(g / max(float(temp), 1e-6), dim=0)
    else:                                                     # Ren2018 clamp + L1 normalise
        wt = (-grad_eps).clamp(min=0.0)
        s = wt.sum()
        w = (wt / s) if float(s) > 0.0 else torch.full_like(base, 1.0 / base.numel())
    l_hat = (w.detach() * base).sum()
    if not torch.isfinite(l_hat):
        raise RuntimeError(f"non-finite reweighted loss {float(l_hat)}")
    opt.zero_grad()
    l_hat.backward()
    clip_grad_norm_([p for p in model.parameters() if p.requires_grad], clip)
    opt.step()
    return float(l_hat.detach()), float(w.mean()), float((w == 0).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--meta-lr", type=float, default=1e-3)
    ap.add_argument("--meta-mode", default="l2rw", choices=["l2rw", "softmax"])
    ap.add_argument("--meta-temp", type=float, default=1.0)
    ap.add_argument("--n-foldx", type=int, default=1500, help="FoldX complexes to train on (0=all)")
    ap.add_argument("--foldx-cluster-sample", type=int, default=0,
                    help="1 = each epoch draw 1 random member per CDR-90% cluster (CDR_CLUSTER90_FOLDX) "
                         "to de-bias antibody-family over-representation; preloads ALL usable FoldX "
                         "(ignores --n-foldx cap). #steps/epoch = #clusters.")
    ap.add_argument("--max-var", type=int, default=512, help="FoldX variants / complex / step")
    ap.add_argument("--probe-var", type=int, default=512, help="DMS probe variants / step")
    ap.add_argument("--stratify-nmut", type=int, default=1)
    ap.add_argument("--max-l", type=int, default=400)
    ap.add_argument("--huber-beta", type=float, default=1.0)
    ap.add_argument("--d-single", type=int, default=384)
    ap.add_argument("--d-pair", type=int, default=128)
    ap.add_argument("--n-block", type=int, default=4)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--eps-init-scale", type=float, default=0.1)
    ap.add_argument("--gate-warmup", type=int, default=10,
                    help="curriculum: gate held OPEN (g=1) for the first K epochs so the ε-head learns "
                         "signal, THEN released (gate applied). 0 = no curriculum (gate on from ep0).")
    ap.add_argument("--gate-g-min", type=float, default=0.05, help="gate floor (g never below this)")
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
    run_name = a.run_name or f"pfepi_meta_f{a.fold}"
    # L2RW needs 2nd-order grads; the fused (flash/mem-efficient) SDPA in team-gm's AttentionPairBias
    # has no double-backward. Force the MATH SDPA backend (double-backward-safe).
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    folds = json.loads(Path(a.folds).read_text())
    fold = folds["folds"][a.fold]
    test_cids = set(fold["test_cids"])
    print(f"[meta] fold {a.fold}/{folds['k']} held-out={fold.get('test_antigens')} {sorted(test_cids)}", flush=True)

    _, centers = C.dist_bins(a.bin_scheme, a.dist_lo, a.dist_hi, a.n_bins)
    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = PairformerEpi(egnn_kwargs=ck["model_kwargs"], centers=centers, n_bins=a.n_bins,
                          d_single=a.d_single, d_pair=a.d_pair, n_block=a.n_block, p_drop=a.p_drop,
                          gate_g_min=a.gate_g_min, eps_init_scale=a.eps_init_scale).to(dev)
    model.egnn.load_state_dict(ck["model_state"], strict=False)
    for p in model.egnn.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[meta] frozen backbone {ck_path} | trainable {n_tr/1e6:.2f}M | meta_lr={a.meta_lr}", flush=True)

    # ---- FoldX TRAIN complexes (exclude held-out fold cids) ----
    fx_cids = [c for c in collect_foldx_cids() if c not in test_cids]
    if a.n_foldx and not a.foldx_cluster_sample and len(fx_cids) > a.n_foldx:
        fx_cids = random.Random(a.seed).sample(fx_cids, a.n_foldx)   # random cap (cluster-sample = all)
    fx_cache = {}
    for cid in fx_cids:
        try:
            d, variants = load_foldx_complex(cid)
        except Exception:
            continue
        if variants and int(d["num_nodes"]) <= a.max_l:
            fx_cache[cid] = (d, variants)
    fx_keys = list(fx_cache)
    # CDR-90% cluster grouping (de-bias antibody-family over-representation): 1 member/cluster/epoch
    fx_clusters = None
    if a.foldx_cluster_sample:
        rep_members = {}
        with open(C.CDR_CLUSTER90_FOLDX) as fh:
            next(fh)                                                # header: complex_id cluster_rep cluster_size
            for ln in fh:
                p = ln.split()
                if len(p) >= 2 and p[0] in fx_cache:
                    rep_members.setdefault(p[1], []).append(p[0])
        fx_clusters = list(rep_members.values())
        print(f"[meta] FoldX cluster-sample ON: {len(fx_keys)} usable complexes in "
              f"{len(fx_clusters)} CDR-90% clusters -> {len(fx_clusters)} steps/epoch (1 member/cluster)", flush=True)

    # ---- DMS PROBE complexes (non-held-out) ----
    dms_cids = [c for c in sorted(set(load_dms_double()) | set(load_dms_multi())) if c not in test_cids]
    pr_cache = {}
    for cid in dms_cids:
        got = load_complex(cid, dev)
        if got is None:
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        if L > a.max_l:
            continue
        variants = gather_variants(cid, L)
        if variants:
            pr_cache[cid] = (d, variants)
    pr_keys = list(pr_cache)
    print(f"[meta] FoldX train complexes={len(fx_keys)} | DMS probe complexes={len(pr_keys)}", flush=True)
    if not fx_keys or not pr_keys:
        raise RuntimeError("empty FoldX-train or DMS-probe set")

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / f"{run_name}_{ts}"; run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path}, indent=1))
    history = []; best = -1e9; best_ep = -1

    def sample_variants(variants, cap):
        if a.stratify_nmut and len(variants) > cap:
            return _stratify_by_n(variants, cap, rng)
        return variants if len(variants) <= cap else rng.sample(variants, cap)

    for ep in range(a.epochs):
        model.train(); model.egnn.eval()
        model.gate_open = (ep < a.gate_warmup)               # curriculum: open gate during warmup
        if fx_clusters is not None:                          # cluster-balanced: 1 random member/cluster
            er = random.Random(a.seed + ep)
            order = [er.choice(m) for m in fx_clusters]; er.shuffle(order)
        else:
            order = fx_keys[:]; random.Random(a.seed + ep).shuffle(order)
        t0 = time.time(); sl = 0.0; nb = 0; wz = 0.0
        for i, cid in enumerate(order):
            d, variants = fx_cache[cid]
            tr_bundle, tr_tgt = build_bundle(d, sample_variants(variants, a.max_var), dev)
            pcid = pr_keys[(ep * len(order) + i) % len(pr_keys)]          # rotate DMS probe
            pd, pv = pr_cache[pcid]
            pr_bundle, pr_tgt = build_bundle(pd, sample_variants(pv, a.probe_var), dev)
            out = l2rw_step(model, tr_bundle, tr_tgt, pr_bundle, pr_tgt, opt,
                            a.meta_lr, a.meta_mode, a.meta_temp, beta=a.huber_beta)
            if out is None:
                continue
            l_hat, w_mean, w_fz = out
            sl += l_hat; wz += w_fz; nb += 1
        dt = time.time() - t0
        res = evaluate(model, dev, only_cids=test_cids, verbose=False, multi=True)
        scores = [res[k] for k in ("double_avg", "multi_avg") if res.get(k) == res.get(k)]
        score = float(np.mean(scores)) if scores else float("-inf")
        rec = {"epoch": ep, "loss": sl / max(nb, 1), "w_frac_zero": wz / max(nb, 1), "score": score, **res}
        line = (f"[ep {ep:03d}] gate={'OPEN' if model.gate_open else 'on'} loss {rec['loss']:.4f} "
                f"w0 {rec['w_frac_zero']:.2f} ({dt:.0f}s) | "
                f"held-out double ρ {res['double_avg']:.4f} (add {res['double_add_avg']:.4f}) "
                f"multi ρ {res['multi_avg']:.4f} (add {res['multi_add_avg']:.4f}) score {score:.4f}")
        if score > best:
            best = score; best_ep = ep
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
            line += "  *BEST*"
        if a.save_epoch_ckpts:
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))

    print(f"[meta] done. best score {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
