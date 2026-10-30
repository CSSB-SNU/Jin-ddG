#!/usr/bin/env python3
"""Train PairformerEpi: a pairwise-epistasis-residual head over a FROZEN additive EGNN backbone,
SUPERVISED directly on experimental DMS multiple mutations.

    ΔΔG(M) = Σ_i s(i,a_i) + E[r_M]       (s = the frozen EGNN single mean, r_M = the Pairformer
                                          residual distribution over `res_centers`)

Loss = magnitude-reweighted cross-entropy on the BINNED RESIDUAL (exp − Σŝ) over ALL |M|>=2
(double n=2 AND n>=3). NO single loss -- the single ΔΔG is the frozen EGNN's job. Per-complex: the
EGNN + Pairformer forward run exactly once per complex per step and every variant's loss gathers
from the cached (s, z).

Leak-free protocol (epistasis_cv_bb_folds.json, k=5 backbone-aligned folds):
  * held-out fold = folds[fold]['test_cids'] (the DMS antibodies of the held-out antigen clusters)
    -> the eval probe. TRAIN = DMS multi of the NON-held-out antibodies.
  * frozen backbone = the FOLD-MATCHED single-mutation checkpoint (--init-ckpt) whose training and
    meta-val did NOT see the held-out fold's antigens.

Prefer the launcher in scripts/ over the line below: it pins MLGRAPH_NS and reads the backbone's
selected epoch instead of hardcoding one. Shown here only to name the arguments:

    MLGRAPH_NS=_ctx6 srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=48G -t 12:00:00 \
      pixi run --manifest-path "$PWD/pixi.toml" \
      python -u -m jinddg.train.train_model_multi_mut --fold 0 \
        --init-ckpt 'runs/<single-mut run>_cv_f0_*/ep<E>.pt' \
        --run-name <epsilon run>_f0 --epi-output distogram --epi-reweight 3 \
        --save-epoch-ckpts --max-l 900
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for bench/ and analysis/
from jinddg import config as C
from jinddg.train.losses import masked_distribution_ce_loss
from jinddg.model.model_multi_mut import PairformerEpi, N_AA
from jinddg.evaluation.multi_mut_data import build_combo_arrays, load_dms_double, load_dms_multi
from jinddg.evaluation.eval_pairformer_epi import evaluate, load_complex

RUNS = C.RUNS_DIR
FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"


def gather_variants(cid: str, L: int, max_nmut: int = 0):
    """All experimental variants of a cid as (nodes[list], aas[list], ddg), doubles + n>=3,
    validity-checked against the graph node count L. Uses multi_mut_data's DMS loaders.
    max_nmut>0 drops variants above that mutation count."""
    out = []
    for r in load_dms_double().get(cid, []):
        _ab, i, j, ai, aj, ddg = r
        if 0 <= i < L and 0 <= j < L and 0 <= ai < N_AA and 0 <= aj < N_AA:
            out.append(([i, j], [ai, aj], ddg))
    for r in load_dms_multi().get(cid, []):
        _ab, nodes, aas, ddg = r
        if max_nmut and len(nodes) > max_nmut:
            continue
        if all(0 <= n < L for n in nodes) and all(0 <= a < N_AA for a in aas):
            out.append((list(nodes), list(aas), ddg))
    return out


def _stratify_by_n(variants, cap, rng):
    """Sample `cap` variants spread as evenly as possible across the distinct n_mut orders present
    (remainder to LOWER orders first), then uniformly within each order. Prevents a complex dominated
    by one order (e.g. adali_landscape ~ all n=5-6) from swamping its own low-order (n=2,3) signal in
    a single step. Returns <= cap variants."""
    by_n = defaultdict(list)
    for v in variants:
        by_n[len(v[0])].append(v)
    ns = sorted(by_n)
    q, r = divmod(cap, len(ns))
    out = []
    for i, n in enumerate(ns):
        quota = q + (1 if i < r else 0)
        grp = by_n[n]
        out += grp if len(grp) <= quota else rng.sample(grp, quota)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="held-out CV fold (0..k-1)")
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    ap.add_argument("--max-nmut", type=int, default=C.MULTI_MAX_NMUT,
                    help="0 = off; else keep only variants with n_mut <= this in BOTH train and eval.")
    ap.add_argument("--select-metric", default="mean_double_multi",
                    choices=["mean_double_multi", "all_avg"],
                    help="best.pt criterion. mean_double_multi (legacy default) = mean of the "
                         "double-only and multi-only per-antibody averages, which weights n=2 and "
                         "n>=3 equally regardless of how many variants each holds. all_avg = "
                         "per-antibody Spearman over that antibody's double+multi COMBINED, then "
                         "averaged over antibodies -- the metric jinddg.evaluation.eval_pairformer_epi "
                         "documents as standing (user 2026-07-16). NOTE the DEPLOYED epoch is not "
                         "best.pt: it is picked across folds by analysis/oof_pairformer_epi.py from "
                         "the per-epoch checkpoints (--save-epoch-ckpts).")
    ap.add_argument("--init-ckpt", required=True,
                    help="FOLD-MATCHED single-mutation ckpt (glob ok); frozen EGNN backbone + single head")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-accum", type=int, default=1, help="complexes per optimizer step")
    ap.add_argument("--max-var", type=int, default=2048, help="variants sampled per complex per step")
    ap.add_argument("--stratify-nmut", type=int, default=1,
                    help="1 = sample a complex's max_var variants EVENLY across its n_mut orders "
                         "(handles the adali_landscape n=5-6 skew); 0 = uniform sampling")
    ap.add_argument("--max-l", type=int, default=400,
                    help="skip complexes with > max_l nodes (Pairformer triangle-attn is O(L^3), so a "
                         "large complex would OOM). The deployed runs use 900.")
    ap.add_argument("--epi-reweight", type=float, default=1.0,
                    help="CE weight = 1 + w·|ddg - Σs| (mean-normalised); upweights epistatic "
                         "variants to fight the r_M≈0 collapse. 0 = plain CE.")
    ap.add_argument("--epi-output", default="distogram", choices=["distogram"],
                    help="ε head output. The residual DISTRIBUTION over n_bins residual bins, "
                         "CE-trained (target = exp − Σŝ, magnitude-reweighted) -- the only head that "
                         "ships. Kept as a flag so the launch scripts read the same as the runs.")
    ap.add_argument("--res-lo", type=float, default=-6.0, help="residual-distogram lower edge")
    ap.add_argument("--res-hi", type=float, default=6.0, help="residual-distogram upper edge")
    # model hyperparams
    ap.add_argument("--d-single", type=int, default=384)
    ap.add_argument("--d-pair", type=int, default=128)
    ap.add_argument("--n-block", type=int, default=4)
    ap.add_argument("--relpos-k", type=int, default=32)
    ap.add_argument("--rbf-k", type=int, default=16)
    ap.add_argument("--rbf-max", type=float, default=22.0)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--single-to-pair", type=int, default=1)
    ap.add_argument("--use-gate", type=int, default=1)
    ap.add_argument("--gate-thresh", type=float, default=10.0)
    ap.add_argument("--eps-init-scale", type=float, default=0.1,
                    help="scale of the residual-head last-layer init. <1 => the head starts "
                         "near-additive (a strong stable init since additive is a good baseline, esp. "
                         "for n>=3 where Σ over C(k,2) pairs amplifies per-pair noise). NEVER 0 "
                         "(it is the sole residual path, so 0 blocks all upstream gradient).")
    ap.add_argument("--bin-scheme", default="auto",
                    help="bin layout used to DECODE the frozen backbone's single distogram into the "
                         "scalar Σs the residual is defined against. 'auto' (default) INHERITS it from "
                         "--init-ckpt's own config, which is the only value that can be right: the "
                         "centers are the backbone's, not this head's. An explicit scheme is checked "
                         "against the checkpoint and raises on disagreement. WHY IT IS NOT A LITERAL "
                         "DEFAULT: decoding a backbone with another scheme's centers shifts Σs by a "
                         "per-mutation constant, so the residual is trained against a biased target "
                         "and the composed read-out carries that bias times n_mut -- silently. "
                         "Never give this a hardcoded default.")
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--patience", type=int, default=0,
                    help="early-stop after this many consecutive EVALS with no improvement in the best "
                         "score (0 = off, run all epochs). Best ckpt is still the best-scoring epoch.")
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    run_name = a.run_name or f"pfepi_f{a.fold}"

    # ---- fold / leak-free cid partition ----
    folds = json.loads(Path(a.folds).read_text())
    dms_cids = sorted(set(load_dms_double()) | set(load_dms_multi()))
    if not (0 <= a.fold < folds["k"]):
        raise ValueError(f"--fold {a.fold} out of range 0..{folds['k']-1}")
    fold = folds["folds"][a.fold]
    test_cids = set(fold["test_cids"])
    train_cids = [c for c in dms_cids if c not in test_cids]
    print(f"[pfepi] fold {a.fold}/{folds['k']}  held-out antigens={fold.get('test_antigens')}  "
          f"test_cids={sorted(test_cids)}  train complexes={len(train_cids)}", flush=True)

    # ---- warm-start ckpt FIRST, because the single bin scheme belongs to IT, not to this head ----
    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    _bb = (ck.get("config") or {}).get("data", {})
    _bb_scheme = _bb.get("bin_scheme")
    _bb_ncls = int(ck["model_kwargs"].get("n_classes", a.n_bins))
    if a.bin_scheme == "auto":
        if not _bb_scheme:
            raise SystemExit(
                f"[pfepi] --bin-scheme auto but {ck_path} carries no config.data.bin_scheme. "
                f"Pass the backbone's scheme explicitly instead of letting a default decide it.")
        a.bin_scheme = _bb_scheme
        print(f"[pfepi] bin_scheme INHERITED from backbone: {a.bin_scheme}", flush=True)
    elif _bb_scheme and a.bin_scheme != _bb_scheme:
        raise SystemExit(
            f"[pfepi] bin_scheme MISMATCH: --bin-scheme {a.bin_scheme} but the backbone "
            f"{ck_path} was trained with {_bb_scheme}. Decoding its distogram with the other "
            f"scheme's centers silently biases the residual target -- two schemes' centers can "
            f"differ by ~0.3 kcal/mol per mutation. Drop the flag to inherit, or fix the value.")
    if _bb_ncls != a.n_bins:
        raise SystemExit(f"[pfepi] --n-bins {a.n_bins} != backbone n_classes {_bb_ncls} ({ck_path})")
    # ---- bins. The backbone's single centers decode Σŝ; a named scheme carries its own edges, so
    #      dist_bins' lo/hi arguments are inert (see config.dist_bins). ----
    _edges, centers = C.dist_bins(a.bin_scheme, -4.0, 8.0, a.n_bins)
    # residual bins: UNIFORM over [res_lo, res_hi], n_bins bins
    _re = np.linspace(a.res_lo, a.res_hi, a.n_bins + 1)
    res_edges = _re.tolist(); res_centers = (0.5 * (_re[:-1] + _re[1:])).tolist()
    res_edges_t = torch.tensor(res_edges, dtype=torch.float32, device=dev)
    print(f"[pfepi] residual distogram: n_bins={a.n_bins} over [{a.res_lo},{a.res_hi}] "
          f"(CE-trained, magnitude-reweighted)", flush=True)
    model = PairformerEpi(
        egnn_kwargs=ck["model_kwargs"], centers=centers, n_bins=a.n_bins,
        d_single=a.d_single, d_pair=a.d_pair, n_block=a.n_block, p_drop=a.p_drop,
        relpos_k=a.relpos_k, rbf_k=a.rbf_k, rbf_max=a.rbf_max,
        single_to_pair=bool(a.single_to_pair), use_gate=bool(a.use_gate),
        gate_thresh=a.gate_thresh, eps_init_scale=a.eps_init_scale,
        epi_output=a.epi_output, res_centers=res_centers, res_edges=res_edges).to(dev)
    missing, unexpected = model.egnn.load_state_dict(ck["model_state"], strict=False)
    for p in model.egnn.parameters():    # freeze the additive backbone (EGNN + single head)
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[pfepi] warm-start egnn from {ck_path} (missing={len(missing)} unexpected={len(unexpected)}); "
          f"params={n_par/1e6:.2f}M trainable={n_tr/1e6:.2f}M", flush=True)

    # ---- preload multi (double + n>=3) training complexes + their variants once ----
    cache = {}
    for cid in train_cids:
        try:
            got = load_complex(cid, dev)
        except Exception as e:  # noqa: BLE001
            print(f"[skip-load] {cid}: {e}", flush=True); got = None
        if got is None:
            continue
        d, b, cb = got
        L = int(b["num_nodes"])
        if L > a.max_l:
            print(f"[skip-large] {cid}: L={L} > max_l={a.max_l}", flush=True); continue
        variants = gather_variants(cid, L, a.max_nmut)
        if variants:
            cache[cid] = (d, b, cb, variants)

    use_cids = list(cache)
    n_var = sum(len(cache[k][3]) for k in cache)
    print(f"[pfepi] complexes: {len(use_cids)} DMS-multi => {len(use_cids)} update-steps/epoch | "
          f"total variants(n>=2)={n_var}", flush=True)
    if not use_cids:
        raise RuntimeError("no usable training complexes for this fold")

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # record the GRAPH GENERATION (env MLGRAPH_NS): a checkpoint is only meaningful on the
    # generation it saw, and without this the run cannot be audited after the fact.
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(a), "init_ckpt_resolved": ck_path, "graph_ns": C.GRAPH_NS}, indent=1))
    history = []; best = -1e9; best_ep = -1; bad = 0

    def step_loss(cid):
        d, b, cb, variants = cache[cid]
        model.egnn.eval()                                   # deterministic backbone (no dropout drift)
        h, s = model.encode_single(b)
        z = model.pair_reps(h, d, b["aa_idx"], b["side"], dev)
        if a.stratify_nmut and len(variants) > a.max_var:
            vs = _stratify_by_n(variants, a.max_var, rng)
        else:
            vs = variants if len(variants) <= a.max_var else rng.sample(variants, a.max_var)
        combos = [(v[0], v[1]) for v in vs]                 # (nodes, aas)
        tgt = torch.tensor([v[2] for v in vs], device=dev, dtype=torch.float32)
        arr, _ = build_combo_arrays(combos, 0, dev)
        res_logits, add = model.residual_logits(s, z, b["aa_idx"], cb, arr)   # [Q,n_bins], [Q]
        add = add.detach()
        # magnitude-reweighted CE on the binned residual (exp − Σŝ): upweight by epistasis size.
        w = 1.0 + a.epi_reweight * (tgt - add).abs()
        w = w / w.mean().clamp_min(1e-6)
        res_t = tgt - add
        ce = masked_distribution_ce_loss(
            res_logits.unsqueeze(1), res_t.unsqueeze(1),
            torch.ones_like(res_t).unsqueeze(1), edges=res_edges_t,
            reduction="none").reshape(-1)
        return (w * ce).mean()

    for ep in range(a.epochs):
        model.train()
        random.Random(a.seed + ep).shuffle(use_cids)
        t0 = time.time(); sum_l = 0.0; nb = 0
        opt.zero_grad()
        for i, cid in enumerate(use_cids):
            loss = step_loss(cid)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at {cid}: {float(loss)}")
            (loss / a.grad_accum).backward()
            sum_l += float(loss.detach()); nb += 1
            if (i + 1) % a.grad_accum == 0 or (i + 1) == len(use_cids):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad()
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": sum_l / max(nb, 1)}
        line = f"[ep {ep:03d}] loss {rec['loss']:.4f} ({dt:.0f}s)"
        if ep % a.val_every == 0 or ep == a.epochs - 1:
            res = evaluate(model, dev, only_cids=test_cids, verbose=False, multi=True)
            rec.update(res)
            if a.select_metric == "all_avg":
                # per-antibody ρ over that antibody's double+multi COMBINED, averaged over
                # antibodies -- what eval_pairformer_epi documents as the standing selection metric
                score = res.get("all_avg", float("nan"))
                score = float(score) if score == score else float("-inf")
            else:
                scores = [res[k] for k in ("double_avg", "multi_avg") if res.get(k) == res.get(k)]
                score = float(np.mean(scores)) if scores else float("-inf")
            rec["score"] = score
            line += (f" | held-out double ρ {res['double_avg']:.4f} (add {res['double_add_avg']:.4f}) "
                     f"multi ρ {res['multi_avg']:.4f} (add {res['multi_add_avg']:.4f}) score {score:.4f}")
            if score > best:
                best = score; best_ep = ep; bad = 0
                torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                            "fold": a.fold, "epoch": ep, "eval": res}, run_dir / "best.pt")
                line += "  *BEST*"
            else:
                bad += 1
        if a.save_epoch_ckpts:
            torch.save({"model_state": model.state_dict(), "model_kwargs": model.kwargs(),
                        "fold": a.fold, "epoch": ep}, run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        if a.patience > 0 and bad >= a.patience:
            print(f"[pfepi] early-stop at ep{ep}: no score improvement for {bad} evals "
                  f"(best {best:.4f} @ ep{best_ep})", flush=True)
            break

    print(f"[pfepi] done. best score {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
