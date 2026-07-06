#!/usr/bin/env python3
"""Train the epistasis pairwise-residual head, one antigen-CV fold, on a MATCHING frozen backbone.

Variant ΔΔG = frozen additive baseline A (Σ grid[m,mt_m]) + Σ_{i<j} ε_ij(head).
Head learns the residual r = ddG_exp − A. The pooled (9-antibody) labels are split by
cache/epistasis_cv_bb_folds.json into 4 backbone-aligned folds: for --fold f the held-out fold is
the validation/CV TEST set, and the backbone is the matching esm_reg_cv_f{f} (--backbone match)
that ALSO held those antigens out. Adalimumab is just one held-out fold (not a special eval).
--all-nmut uses every n_mut for every antibody; otherwise Adalimumab TRAIN is restricted to
n_mut in {2,3,4}. The held-out fold (TEST) always uses all n_mut. Selection = held-out pooled
head Spearman (binders). Per-variant OOF predictions are saved to runs/<name>/oof.csv.

Backbone is frozen: per cid ONE forward (encode->h[N,128], forward->grid[N,20]) + dense
(distance, is_edge); only the head trains.

  srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=48G -t 300 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u train_epistasis.py --fold 0 --backbone match --all-nmut
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from dataset import attach_esm, attach_if, collate, to_device
from egnn import build_model, expected_ddg_from_logits
from egnn.epistasis import (EpistasisPairHead, EpistasisSetHead, pair_geometry, build_pairs)

LABELS = C.CACHE_DIR / "epistasis_labels.json"
FOLDS = C.CACHE_DIR / "epistasis_cv_bb_folds.json"
ADALI_AB = "ABC108_Adalimumab"
ADALI_TRAIN_NMUT = {2, 3, 4}            # Adalimumab kept only at these n_mut when in TRAINING (unless --all-nmut)
PEMBRO_CID = "5ggs_CD_Y"                # Pembrolizumab (per-epoch subsampled when in TRAIN, via --pembro-cap)


def resolve_backbone(spec: str) -> str:
    """A glob -> latest match; else a literal checkpoint path. ('match' is resolved per-fold in main.)"""
    if "*" in spec:
        g = sorted(glob.glob(spec))
        if not g:
            raise FileNotFoundError(f"no checkpoint matches glob {spec}")
        return g[-1]
    return spec


def dms_single_lookup():
    """{(cid, node_idx, aa_idx): experimental single-mutation ddg} from dms_labels_reg.json."""
    d = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    return {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])): float(r["ddg"]) for r in d["labels"]}


def attach_resid_weights(train, cap, rng):
    """Per-sample loss weight = inverse density of the DMS-additivity residual
    (Σ exp-single ΔΔG − ddg_exp), so RARE residuals are up-weighted. Residual is defined only for
    binder n_mut>=2 variants whose every single is measured; all others get the average weight.
    Weights are mean-normalised to 1 and clipped to [1/cap, cap]. Returns #weighted."""
    lut = dms_single_lookup()
    resids = []
    for r in train:
        r["_resid"] = None
        if r["binding"] == 1 and r["n_mut"] >= 2:
            vals = [lut.get((r["cid"], m["node_idx"], m["aa_idx"])) for m in r["muts"]]
            if all(v is not None for v in vals):
                r["_resid"] = float(sum(vals)) - r["ddg_exp"]
                resids.append(r["_resid"])
    if len(resids) < 10:
        for r in train:
            r["w"] = 1.0
        return 0
    hist, edges = np.histogram(resids, bins=40)

    def wof(x):
        b = int(min(max(np.digitize(x, edges) - 1, 0), len(hist) - 1))
        return 1.0 / (hist[b] + 1.0)
    raw = [wof(r["_resid"]) if r["_resid"] is not None else None for r in train]
    fill = float(np.mean([x for x in raw if x is not None]))
    w = np.array([x if x is not None else fill for x in raw], dtype=float)
    w /= w.mean()
    w = np.clip(w, 1.0 / cap, cap)
    w /= w.mean()
    for r, wi in zip(train, w):
        r["w"] = float(wi)
    return len(resids)


@torch.no_grad()
def backbone_cache(cids, ckpt, dev, skempi_cids=frozenset()):
    """{cid: (h[N,128], grid[N,20], if_bound[N,20]|None, if_unbound[N,20]|None, side[N], dist[N,N], isedge[N,N])}
    from the frozen backbone. Feature attach auto-detected from the model: ESM (esm_reg legacy) and/or the
    ProteinMPNN IF logit (default fbpp_ifbu_noesm). SKEMPI cids route to the SKEMPI graph cache."""
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model = build_model(ck["model_kwargs"]).to(dev).eval()
    model.load_state_dict(ck["model_state"])
    for p in model.parameters():
        p.requires_grad = False
    want_esm = hasattr(model, "esm_proj")
    want_if = hasattr(model, "if_proj")
    if_unbound = bool(getattr(model, "if_unbound", False))
    # grid = per-(node,AA) single ΔΔG. The default model is a 32-bin DISTRIBUTION head, so the scalar
    # ΔΔG is the expected value E[ΔΔG]=softmax·bin_centers (dist_lo/dist_hi from the run's config.json);
    # legacy scalar/reg heads (n_classes==1) reshape directly.
    ncls = int(ck["model_kwargs"].get("n_classes", 1))
    cfgp = Path(ckpt).parent / "config.json"
    is_dist, d_lo, d_hi = False, -4.0, 8.0
    if cfgp.exists():
        cd = json.loads(cfgp.read_text()).get("data", {})
        is_dist = cd.get("label_mode") == "distribution"
        d_lo = float(cd.get("dist_lo", -4.0)); d_hi = float(cd.get("dist_hi", 8.0))
    else:
        is_dist = ncls > 3
    print(f"[epi] backbone label_mode={'distribution' if is_dist else 'scalar'} n_classes={ncls} "
          f"dist=[{d_lo},{d_hi}] want_if={want_if} if_unbound={if_unbound} want_esm={want_esm}", flush=True)
    cache = {}
    for cid in cids:
        is_sk = cid in skempi_cids
        gp = C.skempi_graph_path(cid) if is_sk else C.dms_graph_path(cid)
        g = torch.load(gp, map_location="cpu", weights_only=False)
        if want_esm:
            attach_esm(g, cid, dms=not is_sk, required=True, source=("skempi" if is_sk else "foldx"))
        if want_if:
            attach_if(g, cid, dms=not is_sk, required=True, want_unbound=if_unbound)
        b = to_device(collate([g]), dev)
        h = model.encode(b).detach()
        n_nodes = int(g["num_nodes"])
        out = model(b)
        if is_dist:
            grid = expected_ddg_from_logits(out.reshape(n_nodes, C.N_TARGETS, ncls), d_lo, d_hi).detach()
        else:
            grid = out.reshape(n_nodes, C.N_TARGETS).detach()
        ifb = b["if_bound"].detach() if want_if else None
        ifu = b["if_unbound"].detach() if (want_if and if_unbound) else None
        side = b["side"].long().detach()
        dist, isedge = pair_geometry(b["pos"], b["edge_index"], b["edge_attr"])
        cache[cid] = (h, grid, ifb, ifu, side, dist.detach(), isedge.detach())
    return cache, ck["model_kwargs"]


def precompute(variants, cache, dev):
    """Attach additive baseline A and target residual r to each variant; gather pair indices."""
    out = []
    for v in variants:
        h, grid, ifb, ifu, side, dist, isedge = cache[v["cid"]]
        muts = v["muts"]
        ni = torch.tensor([m["node_idx"] for m in muts], device=dev)
        aa = torch.tensor([m["aa_idx"] for m in muts], device=dev)
        A = float(grid[ni, aa].sum())
        rec = {"cid": v["cid"], "ab": v["ab"], "n_mut": v["n_mut"],
               "binding": v["binding"], "ddg_exp": v["ddg_exp"], "muts": muts,
               "A": A, "r": v["ddg_exp"] - A}
        out.append(rec)
    return out


def _if_feat(ifb, ifu, nodes, mt, wt, dev):
    """[P,4] MPNN IF logits gathered at (node, mt) and (node, wt): [bound_mt, bound_wt, unbound_mt, unbound_wt].
    Zeros where a channel is absent (legacy no-IF backbone or bound-only)."""
    n = nodes.shape[0]
    if ifb is None:
        return torch.zeros(n, 4, device=dev)
    z = torch.zeros(n, device=dev)
    cols = [ifb[nodes, mt], ifb[nodes, wt],
            (ifu[nodes, mt] if ifu is not None else z),
            (ifu[nodes, wt] if ifu is not None else z)]
    return torch.stack(cols, dim=-1)


def assemble(batch, cache, dev):
    """Concatenate all pairs of a variant minibatch -> pair head inputs + segment ids (NO ddG grid)."""
    H_i, H_j, WI, MI, WJ, MJ, IFI, IFJ, SI, SJ, D, IE, seg = ([] for _ in range(13))
    for s, v in enumerate(batch):
        muts = v["muts"]
        if len(muts) < 2:
            continue
        h, grid, ifb, ifu, side, dist, isedge = cache[v["cid"]]
        ia, ib = build_pairs(muts)
        ni = torch.tensor([muts[a]["node_idx"] for a in ia], device=dev)
        nj = torch.tensor([muts[b]["node_idx"] for b in ib], device=dev)
        wi = torch.tensor([muts[a]["wt_idx"] for a in ia], device=dev)
        mi = torch.tensor([muts[a]["aa_idx"] for a in ia], device=dev)
        wj = torch.tensor([muts[b]["wt_idx"] for b in ib], device=dev)
        mj = torch.tensor([muts[b]["aa_idx"] for b in ib], device=dev)
        H_i.append(h[ni]); H_j.append(h[nj])
        WI.append(wi); MI.append(mi); WJ.append(wj); MJ.append(mj)
        IFI.append(_if_feat(ifb, ifu, ni, mi, wi, dev)); IFJ.append(_if_feat(ifb, ifu, nj, mj, wj, dev))
        SI.append(side[ni]); SJ.append(side[nj])
        D.append(dist[ni, nj]); IE.append(isedge[ni, nj])
        seg.append(torch.full((len(ia),), s, device=dev, dtype=torch.long))
    if not seg:
        return None
    cat = lambda xs: torch.cat(xs, 0)
    return (cat(H_i), cat(H_j), cat(WI), cat(MI), cat(WJ), cat(MJ),
            cat(IFI), cat(IFJ), cat(SI), cat(SJ), cat(D), cat(IE), cat(seg))


def assemble_nodes(batch, cache, dev):
    """Per unique mutated node across the batch -> node-term inputs + variant segment ids (NO ddG grid).
    Used for the pair head's learned per-node ΔΔG term in DIRECT mode."""
    H, WI, MI, IFF, SI, seg = ([] for _ in range(6))
    for s, v in enumerate(batch):
        muts = v["muts"]
        h, grid, ifb, ifu, side, dist, isedge = cache[v["cid"]]
        ni = torch.tensor([m["node_idx"] for m in muts], device=dev)
        wi = torch.tensor([m["wt_idx"] for m in muts], device=dev)
        mi = torch.tensor([m["aa_idx"] for m in muts], device=dev)
        H.append(h[ni]); WI.append(wi); MI.append(mi)
        IFF.append(_if_feat(ifb, ifu, ni, mi, wi, dev)); SI.append(side[ni])
        seg.append(torch.full((len(muts),), s, device=dev, dtype=torch.long))
    cat = lambda xs: torch.cat(xs, 0)
    return cat(H), cat(WI), cat(MI), cat(IFF), cat(SI), cat(seg)


def assemble_sets(batch, cache, dev):
    """Variable-k mutation sets padded to kmax over the batch (for EpistasisSetHead; NO ddG grid).
    Returns h[B,K,D], wt[B,K], mt[B,K], iff[B,K,4], side[B,K], dist[B,K,K], isedge[B,K,K], mask[B,K]."""
    B = len(batch)
    K = max(len(v["muts"]) for v in batch)
    D = cache[batch[0]["cid"]][0].shape[1]
    H = torch.zeros(B, K, D, device=dev)
    WT = torch.zeros(B, K, dtype=torch.long, device=dev)
    MT = torch.zeros(B, K, dtype=torch.long, device=dev)
    IFF = torch.zeros(B, K, 4, device=dev)
    SIDE = torch.zeros(B, K, dtype=torch.long, device=dev)
    DIST = torch.zeros(B, K, K, device=dev)
    IE = torch.zeros(B, K, K, device=dev)
    MASK = torch.zeros(B, K, device=dev)
    for b, v in enumerate(batch):
        h, grid, ifb, ifu, side, dist, isedge = cache[v["cid"]]
        muts = v["muts"]; k = len(muts)
        ni = torch.tensor([m["node_idx"] for m in muts], device=dev)
        mt = torch.tensor([m["aa_idx"] for m in muts], device=dev)
        wt = torch.tensor([m["wt_idx"] for m in muts], device=dev)
        H[b, :k] = h[ni]; WT[b, :k] = wt; MT[b, :k] = mt
        IFF[b, :k] = _if_feat(ifb, ifu, ni, mt, wt, dev); SIDE[b, :k] = side[ni]
        DIST[b, :k, :k] = dist[ni][:, ni]; IE[b, :k, :k] = isedge[ni][:, ni]; MASK[b, :k] = 1.0
    return H, WT, MT, IFF, SIDE, DIST, IE, MASK


def predict(head, batch, cache, dev, direct=False):
    """Per-variant head output [B].
      residual mode -> ε (SetHead: pooled ε_total; PairHead: Σ_{i<j} ε_ij; add A outside).
      direct   mode -> full ΔΔG (SetHead: pooled scalar; PairHead: bias + Σ_i node(i) + Σ_{i<j} ε_ij)."""
    B = len(batch)
    if isinstance(head, EpistasisSetHead):
        return head(*assemble_sets(batch, cache, dev))       # scalar per variant (ε or full ΔΔG per training)
    out = torch.zeros(B, device=dev)
    packed = assemble(batch, cache, dev)
    if packed is not None:
        h_i, h_j, wi, mi, wj, mj, ifi, ifj, si, sj, d, ie, seg = packed
        eps = head(h_i, h_j, wi, mi, wj, mj, ifi, ifj, si, sj, d, ie)
        out = out.scatter_add(0, seg, eps)
    if direct:                                                # + learned per-node term + bias -> full ΔΔG
        Hn, WIn, MIn, IFn, SIn, segn = assemble_nodes(batch, cache, dev)
        node = head.node_scalar(Hn, WIn, MIn, IFn, SIn)
        out = out + torch.zeros(B, device=dev).scatter_add(0, segn, node) + head.bias
    return out


@torch.no_grad()
def evaluate(head, recs, cache, dev, binders_only=True, direct=False):
    """Spearman/Pearson of head prediction vs ddG_exp, and additive-only baseline, pooled + per-ab.
    direct: pred = head output; residual: pred = A + head output."""
    head.eval()
    sel = [r for r in recs if (r["binding"] == 1 or not binders_only)]
    if len(sel) < 4:
        return {}
    bs = 512
    preds = []
    for i in range(0, len(sel), bs):
        chunk = sel[i:i + bs]
        res = predict(head, chunk, cache, dev, direct).cpu().numpy()
        for r, e in zip(chunk, res):
            pv = float(e) if direct else (r["A"] + float(e))
            preds.append((pv, r["A"], r["ddg_exp"], r["ab"], r["n_mut"]))
    pred = np.array([p[0] for p in preds]); add = np.array([p[1] for p in preds])
    y = np.array([p[2] for p in preds])
    out = {"n": len(y),
           "head_spearman": float(spearmanr(pred, y).correlation),
           "head_pearson": float(pearsonr(pred, y)[0]),
           "add_spearman": float(spearmanr(add, y).correlation),
           "add_pearson": float(pearsonr(add, y)[0]), "per_ab": {}}
    abs_ = sorted(set(p[3] for p in preds))
    for ab in abs_:
        m = [p for p in preds if p[3] == ab]
        if len(m) < 4:
            continue
        pv = np.array([p[0] for p in m]); av = np.array([p[1] for p in m]); yv = np.array([p[2] for p in m])
        out["per_ab"][ab] = {"n": len(m),
                             "head": float(spearmanr(pv, yv).correlation),
                             "add": float(spearmanr(av, yv).correlation)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=None, help="default: epi_bbcv_f<fold>")
    ap.add_argument("--fold", type=int, required=True, help="held-out CV fold (0..k-1) from --folds")
    ap.add_argument("--folds", default=str(FOLDS), help="backbone-aligned CV folds json")
    ap.add_argument("--backbone", default="match",
                    help="'match' (per-fold esm_reg_cv backbone from --folds) | glob | path")
    ap.add_argument("--head", choices=["pair", "set"], default="pair",
                    help="'pair' = Σ_{i<j} ε_ij (EpistasisPairHead); 'set' = single pooled ε_total (EpistasisSetHead)")
    ap.add_argument("--attn-layers", type=int, default=2, help="set head: # self-attention layers")
    ap.add_argument("--attn-heads", type=int, default=4, help="set head: # attention heads")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--d-aa", type=int, default=32)
    ap.add_argument("--d-h", type=int, default=128)
    ap.add_argument("--rbf-k", type=int, default=16)
    ap.add_argument("--r-cut", type=float, default=16.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--l2-eps", type=float, default=1e-3, help="L2 penalty on Σε (keep epistasis small)")
    ap.add_argument("--lowmut-w", type=float, default=1.0, help="extra weight on n_mut in {2,3} (0 = equal weight per sample)")
    ap.add_argument("--all-nmut", action="store_true",
                    help="no mutation-count bound: all n_mut for every antibody (disable Adalimumab train-filter)")
    ap.add_argument("--resid-weight", action="store_true",
                    help="loss weight = inverse density of the DMS-additivity residual (rare residual -> higher weight); overrides --lowmut-w")
    ap.add_argument("--resid-weight-cap", type=float, default=10.0, help="clip per-sample residual weight to [1/cap, cap]")
    ap.add_argument("--pembro-cap", type=int, default=0,
                    help=">0: subsample Pembrolizumab TRAIN variants to this many per epoch (0 = off)")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--direct", action="store_true",
                    help="head predicts the FULL multi-mutation ΔΔG directly (target=ddg_exp, pred=head output), "
                         "instead of a residual on the frozen additive baseline A (so frozen single-ΔΔG errors "
                         "can be corrected). PairHead adds a learned per-node term + bias.")
    ap.add_argument("--oof-epochs", action="store_true",
                    help="dump per-epoch held-out OOF preds (oof_by_epoch.json) + per-epoch head ckpts "
                         "and run ALL epochs (no early stop), for combined same-epoch e* selection across folds "
                         "(analyze_epistasis_oof_epochs.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    rng = random.Random(a.seed)

    run_name = a.run_name or f"epi_{'set' if a.head == 'set' else 'bbcv'}_f{a.fold}"
    folds = json.loads(Path(a.folds).read_text())
    if not (0 <= a.fold < folds["k"]):
        raise ValueError(f"--fold {a.fold} out of range 0..{folds['k'] - 1}")
    fold_info = folds["folds"][a.fold]
    test_cids = set(fold_info["test_cids"])

    data = json.loads(LABELS.read_text())["train_val"]
    skempi_cids = {v["cid"] for v in data if v.get("src") == "skempi_multi"}
    skempi_excl = set(fold_info.get("skempi_train_exclude_pdbs", []))

    def _is_sk(v):
        return v.get("src") == "skempi_multi"

    def _pdb(cid):
        return cid.split("_")[0].upper()

    # held-out fold = TEST: antibody variants only (SKEMPI is a train-only auxiliary, never scored).
    test_rows = [v for v in data if (v["cid"] in test_cids) and not _is_sk(v)]

    # TRAIN: antibodies not in held-out (Adali n_mut-filtered unless --all-nmut) + SKEMPI always-train
    # minus this fold's antigen-cluster-excluded PDBs.
    def _in_train(v):
        if _is_sk(v):
            return _pdb(v["cid"]) not in skempi_excl
        if v["cid"] in test_cids:
            return False
        if (not a.all_nmut) and v["ab"] == ADALI_AB and v["n_mut"] not in ADALI_TRAIN_NMUT:
            return False
        return True

    train_rows = [v for v in data if _in_train(v)]
    used_cids = sorted({v["cid"] for v in (train_rows + test_rows)})
    n_sk_train = sum(_is_sk(v) for v in train_rows)

    if a.backbone == "match":
        if "backbone_glob" not in fold_info:
            raise ValueError("--backbone match needs a backbone-aligned folds file (fold has no 'backbone_glob')")
        ckpt = resolve_backbone(fold_info["backbone_glob"])
    else:
        ckpt = resolve_backbone(a.backbone)
    print(f"[epi] fold {a.fold}/{folds['k']}  backbone={ckpt}", flush=True)
    print(f"[epi] held-out antigens={fold_info['test_antigens']}  test_cids={sorted(test_cids)}", flush=True)
    print(f"[epi] SKEMPI train-excluded PDBs (this fold): {sorted(skempi_excl)}", flush=True)
    cache, _ = backbone_cache(used_cids, ckpt, dev, skempi_cids=skempi_cids)

    train = precompute(train_rows, cache, dev)
    test_recs = precompute(test_rows, cache, dev)
    val = test_recs               # validation == the held-out fold (select & evaluate on held-out)
    print(f"[epi] train={len(train)} (skempi={n_sk_train}) val==test(held-out f{a.fold})={len(test_recs)}", flush=True)

    # per-sample loss weight: inverse density of the DMS-additivity residual (--resid-weight), else lowmut
    if a.resid_weight:
        n_w = attach_resid_weights(train, a.resid_weight_cap, rng)
        print(f"[epi] residual-density weighting on {n_w}/{len(train)} train samples (rest = avg weight); "
              f"cap={a.resid_weight_cap}", flush=True)
    else:
        for c in train:
            c["w"] = 1.0 + (a.lowmut_w if c["n_mut"] in (2, 3) else 0.0)

    # Pembrolizumab per-epoch subsampling (only when it is in TRAIN, i.e. not the held-out fold)
    pembro = [c for c in train if c["cid"] == PEMBRO_CID]
    other = [c for c in train if c["cid"] != PEMBRO_CID]
    do_pembro = a.pembro_cap > 0 and len(pembro) > a.pembro_cap
    if do_pembro:
        print(f"[epi] Pembrolizumab subsample {a.pembro_cap}/{len(pembro)} per epoch (fresh seed each epoch)", flush=True)

    d_in = cache[used_cids[0]][0].shape[1]
    if a.head == "set":
        head = EpistasisSetHead(d_in=d_in, d_aa=a.d_aa, d_h=a.d_h, n_layers=a.attn_layers,
                                n_heads=a.attn_heads, rbf_k=a.rbf_k, dropout=a.dropout).to(dev)
    else:
        head = EpistasisPairHead(d_in=d_in, d_aa=a.d_aa, d_h=a.d_h,
                                 rbf_k=a.rbf_k, dropout=a.dropout, r_cut=a.r_cut).to(dev)
    print(f"[epi] head={a.head}  params={sum(p.numel() for p in head.parameters())}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    huber = nn.HuberLoss(delta=a.huber_delta, reduction="none")

    run_dir = C.RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # per-epoch held-out OOF (for combined same-epoch e* selection across folds); meta stored once.
    oof_meta = {"ab": [c["ab"] for c in test_recs], "n_mut": [c["n_mut"] for c in test_recs],
                "binding": [c["binding"] for c in test_recs], "A": [c["A"] for c in test_recs],
                "exp": [c["ddg_exp"] for c in test_recs]}
    pred_by_epoch = []
    best = -1e9; best_state = None; since = 0
    for ep in range(a.epochs):
        head.train()
        if do_pembro:
            ep_rng = random.Random(a.seed * 100003 + ep)         # fresh Pembrolizumab subsample each epoch
            epoch_train = other + ep_rng.sample(pembro, a.pembro_cap)
        else:
            epoch_train = list(train)
        rng.shuffle(epoch_train)
        tot = 0.0; nb = 0
        for i in range(0, len(epoch_train), a.batch):
            chunk = epoch_train[i:i + a.batch]
            res = predict(head, chunk, cache, dev, a.direct)
            tgt = torch.tensor([(c["ddg_exp"] if a.direct else c["r"]) for c in chunk], device=dev)
            w = torch.tensor([c["w"] for c in chunk], device=dev)
            loss = (w * huber(res, tgt)).mean()
            if not a.direct:                              # keep epistasis residual small (residual mode only)
                loss = loss + a.l2_eps * (res ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step()
            tot += float(loss); nb += 1
        vm = evaluate(head, val, cache, dev, direct=a.direct)
        score = vm.get("head_spearman", -1e9)
        msg = (f"[epi] ep{ep:02d} loss={tot/max(nb,1):.4f} "
               f"val ρ_head={vm.get('head_spearman', float('nan')):+.3f} "
               f"ρ_add={vm.get('add_spearman', float('nan')):+.3f} (n={vm.get('n')})")
        if score > best:
            best = score; since = 0
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            torch.save({"head_state": best_state, "args": vars(a), "val_metrics": vm,
                        "backbone_ckpt": ckpt}, run_dir / "best.pt")
            msg += "  *"
        else:
            since += 1
        # per-epoch held-out predictions + tiny per-epoch head ckpt (for cross-fold same-epoch e* selection)
        if a.oof_epochs:
            head.eval()
            with torch.no_grad():
                preds_e = []
                for i in range(0, len(test_recs), 512):
                    chunk = test_recs[i:i + 512]
                    ev = predict(head, chunk, cache, dev, a.direct).cpu().numpy()
                    preds_e.extend((float(e) if a.direct else float(c["A"] + float(e))) for c, e in zip(chunk, ev))
            pred_by_epoch.append(preds_e)
            torch.save({"head_state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                        "epoch": ep, "args": vars(a), "backbone_ckpt": ckpt}, run_dir / f"ep{ep}.pt")
        print(msg, flush=True)
        if (not a.oof_epochs) and since >= a.patience:
            print(f"[epi] early stop at ep{ep}", flush=True); break

    if a.oof_epochs:
        (run_dir / "oof_by_epoch.json").write_text(json.dumps(
            {"fold": a.fold, "head": a.head, "backbone_ckpt": ckpt,
             "meta": oof_meta, "pred_by_epoch": pred_by_epoch}))
        print(f"[epi] wrote {run_dir}/oof_by_epoch.json ({len(pred_by_epoch)} epochs x {len(test_recs)} variants)", flush=True)

    # final report: checkpoint selected on the held-out fold's pooled head Spearman (binders);
    # the SAME held-out fold is the CV metric. Save per-variant OOF predictions for aggregation.
    if best_state:
        head.load_state_dict(best_state)
    test_b = evaluate(head, test_recs, cache, dev, binders_only=True, direct=a.direct)
    test_a = evaluate(head, test_recs, cache, dev, binders_only=False, direct=a.direct)
    with torch.no_grad():
        oof = []
        for i in range(0, len(test_recs), 512):
            chunk = test_recs[i:i + 512]
            e = predict(head, chunk, cache, dev, a.direct).cpu().numpy()
            for c, ev in zip(chunk, e):
                pv = float(ev) if a.direct else (c["A"] + float(ev))
                oof.append([c["ab"], c["n_mut"], c["binding"], c["A"], pv, c["ddg_exp"]])
    with open(run_dir / "oof.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["ab", "n_mut", "binding", "A", "pred", "exp"]); w.writerows(oof)
    summary = {"fold": a.fold, "k": folds["k"], "backbone": ckpt, "head": a.head, "direct": a.direct,
               "all_nmut": a.all_nmut, "lowmut_w": a.lowmut_w,
               "resid_weight": a.resid_weight, "resid_weight_cap": a.resid_weight_cap,
               "pembro_cap": a.pembro_cap,
               "held_out_antigens": fold_info["test_antigens"], "test_cids": sorted(test_cids),
               "n_train": len(train), "n_test": len(test_recs),
               "best_select_spearman": best, "test_binders": test_b, "test_all": test_a}
    print(f"\n[epi] fold {a.fold} BEST held-out POOLED ρ_head={test_b.get('head_spearman', float('nan')):+.3f} "
          f"(add ρ={test_b.get('add_spearman', float('nan')):+.3f}) n={test_b.get('n')}  [binders]")
    for ab, m in test_b.get("per_ab", {}).items():
        print(f"    {ab.split('_',1)[-1]:22s} head ρ={m['head']:+.3f}  add ρ={m['add']:+.3f}  n={m['n']}")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[epi] wrote {run_dir}/best.pt, summary.json, oof.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
