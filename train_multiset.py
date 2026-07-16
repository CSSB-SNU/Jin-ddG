#!/usr/bin/env python3
"""Train the attention SET-HEAD (egnn/epistasis.MultiSetHead) for multi-mutation ΔΔG-distribution
prediction. The single track (l2rwsr_l3 EGNN + head) is FROZEN; only the set-head trains. For each
multi-mutant (n>=2) the set of {mutated nodes} ∪ {1-hop graph neighbours} is pooled by distance-biased
self-attention into an mnu20 distogram, with a single-addition Gaussian anchor (E starts at Σ E[single]).
Supervised distribution-CE on DMS multi (design/multi/adali), leak-free antigen 4-fold CV.

Backbone frozen => per-antibody h / E[single] / IF are computed ONCE; combos store only token node
indices and are gathered per batch (fast).

  srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=40G -t 8:00:00 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u train_multiset.py --fold 0 --init-ckpt ckpt/l2rwsr_l3_cv_f0_*/ep5.pt --run-name multiset_f0
"""
from __future__ import annotations
import argparse, glob, json, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from egnn import build_model, expected_ddg_from_logits
from egnn.epistasis import MultiSetHead
from egnn.losses import masked_distribution_ce_loss
from dataset import attach_if, attach_mpnn, collate, to_device
from eval_double_mut import load_dms_double, load_dms_multi, attach_geom, collate_geom, move_extra

RUNS = C.RUNS_DIR
FOLDS_JSON = C.CACHE_DIR / "epistasis_cv_bb_folds.json"
N_AA = 20


def load_dms_multi_all():
    """cid -> list of (ab, nodes[list], aas[list], ddg) for ALL n>=2 (double n=2 + multi n>=3)."""
    out = defaultdict(list)
    for cid, recs in load_dms_double().items():          # n==2: (ab,i,j,ai,aj,ddg)
        for ab, i, j, ai, aj, ddg in recs:
            out[cid].append((ab, [i, j], [ai, aj], ddg))
    for cid, recs in load_dms_multi().items():           # n>=3: (ab, nodes, aas, ddg)
        for ab, nodes, aas, ddg in recs:
            out[cid].append((ab, list(nodes), list(aas), ddg))
    return out


@torch.no_grad()
def precompute(cid, egnn, centers_single, dev):
    """Frozen per-antibody tensors: h, E[single][N,20], if_bound/unbound[N,20], side[N], aatype[N],
    pos[N,3], neighbours (adjacency list). None if the graph/features are missing."""
    from eval_double_mut import load_eval_graph
    b = load_eval_graph(cid, dev)                        # dms graph + if(b+u) + mpnn + geom, 1-graph batch
    if b is None:
        return None
    N = int(b["num_nodes"])
    h = egnn.encode(b)                                   # [N, dim]
    sl = egnn.head(h).view(N, C.N_TARGETS, -1)           # single logits [N,20,15]
    if getattr(egnn, "lws", False):
        sl = sl * egnn.lws_scale
    e_single = expected_ddg_from_logits(sl, centers=centers_single)   # [N,20]
    ei = b["edge_index"]                                 # [2,E] (bidirectional)
    nbr = [[] for _ in range(N)]
    r, c = ei[0].tolist(), ei[1].tolist()
    for s, t in zip(r, c):
        if s != t:
            nbr[s].append(t)
    return {"h": h, "e_single": e_single, "if_b": b["if_bound"], "if_u": b["if_unbound"],
            "side": b["side"].long(), "aa": b["aa_idx"].long(), "pos": b["pos"], "nbr": nbr, "N": N}


def build_batch(combos, pre_by_cid, kmax, edges, dev):
    """combos = list of (cid, nodes, aas, ddg). Returns (batch, keep_idx): padded [B,K,...] token
    tensors + [B,K,K] dist/isedge + mask[B,K] + add[B] + ddg[B]; keep_idx = indices of `combos`
    actually included (so callers can align per-combo metadata). None if nothing valid."""
    H, WT, MT, IFF, SIDE, MUT, POSL = [], [], [], [], [], [], []
    ADD, DDG, KS, keep = [], [], [], []
    for ci, (cid, nodes, aas, ddg) in enumerate(combos):
        pre = pre_by_cid.get(cid)
        if pre is None:
            continue
        N = pre["N"]
        valid = [(n, a) for n, a in zip(nodes, aas) if 0 <= n < N and 0 <= a < N_AA]
        if not valid:
            continue
        mut_nodes = [n for n, _ in valid]; mut_aa = {n: a for n, a in valid}
        nbrs = set()
        for n in mut_nodes:
            nbrs.update(pre["nbr"][n])
        nbrs.difference_update(mut_nodes); nbrs = sorted(nbrs)
        if len(mut_nodes) + len(nbrs) > kmax and nbrs:
            pos = pre["pos"]
            dmin = torch.cdist(pos[torch.tensor(nbrs, device=dev)], pos[torch.tensor(mut_nodes, device=dev)]).min(1).values
            keep = torch.topk(-dmin, max(0, kmax - len(mut_nodes))).indices.tolist()
            nbrs = [nbrs[i] for i in keep]
        toks = mut_nodes + nbrs
        ti = torch.tensor(toks, device=dev)
        wt = pre["aa"][ti]                                                # [K]
        mt = wt.clone()
        for m, n in enumerate(mut_nodes):
            mt[m] = mut_aa[n]                                             # mutated nodes -> target AA
        mutated = torch.zeros(len(toks), dtype=torch.long, device=dev); mutated[:len(mut_nodes)] = 1
        iff = torch.stack([pre["if_b"][ti, mt], pre["if_b"][ti, wt],
                           pre["if_u"][ti, mt], pre["if_u"][ti, wt]], dim=-1)  # [K,4]
        add = sum(float(pre["e_single"][n, a]) for n, a in valid)
        H.append(pre["h"][ti]); WT.append(wt); MT.append(mt); IFF.append(iff)
        SIDE.append(pre["side"][ti]); MUT.append(mutated); POSL.append(pre["pos"][ti])
        ADD.append(add); DDG.append(ddg); KS.append(len(toks)); keep.append(ci)
    if not H:
        return None
    B = len(H); K = max(KS); d = H[0].shape[-1]
    hb = torch.zeros(B, K, d, device=dev); wtb = torch.zeros(B, K, dtype=torch.long, device=dev)
    mtb = torch.zeros(B, K, dtype=torch.long, device=dev); iffb = torch.zeros(B, K, 4, device=dev)
    sideb = torch.zeros(B, K, dtype=torch.long, device=dev); mutb = torch.zeros(B, K, dtype=torch.long, device=dev)
    mask = torch.zeros(B, K, device=dev); dist = torch.zeros(B, K, K, device=dev)
    for i in range(B):
        k = KS[i]
        hb[i, :k] = H[i]; wtb[i, :k] = WT[i]; mtb[i, :k] = MT[i]; iffb[i, :k] = IFF[i]
        sideb[i, :k] = SIDE[i]; mutb[i, :k] = MUT[i]; mask[i, :k] = 1.0
        dist[i, :k, :k] = torch.cdist(POSL[i], POSL[i])
    isedge = (dist > 0) & (dist < 8.0)                                    # coarse contact proxy for dist-bias
    batch = {"h": hb, "wt": wtb, "mt": mtb, "if": iffb, "side": sideb, "mutated": mutb,
             "dist": dist, "isedge": isedge.float(), "mask": mask,
             "add": torch.tensor(ADD, device=dev), "ddg": torch.tensor(DDG, device=dev, dtype=torch.float32)}
    return batch, keep


@torch.no_grad()
def evaluate_multi(head, combos, pre_by_cid, kmax, edges, centers_m, dev, batch=256):
    """Per-antibody + pooled Spearman on E[dist], and tail-mass EF@10%(<-0.5), over `combos`."""
    head.eval()
    per = defaultdict(lambda: ([], [], []))              # ab -> (pred_E, exp, tailmass<-0.5)
    cen = torch.as_tensor(centers_m, device=dev, dtype=torch.float32)
    lt05 = cen < -0.5
    for i in range(0, len(combos), batch):
        chunk = combos[i:i + batch]
        out = build_batch([(c[0], c[1], c[2], c[3]) for c in chunk], pre_by_cid, kmax, edges, dev)
        if out is None:
            continue
        b, keep = out
        logit = head(b["h"], b["wt"], b["mt"], b["if"], b["side"], b["mutated"],
                     b["dist"], b["isedge"], b["mask"], b["add"])
        p = F.softmax(logit, dim=-1)
        e = (p * cen).sum(-1).cpu().numpy(); tm = p[:, lt05].sum(-1).cpu().numpy()
        for j, ci in enumerate(keep):                    # keep aligns outputs to the kept combos
            ab = chunk[ci][4]; ddg = chunk[ci][3]
            per[ab][0].append(float(e[j])); per[ab][1].append(ddg); per[ab][2].append(float(tm[j]))
    allp, alle = [], []
    rs, efs = [], []
    for ab, (pe, ex, tm) in per.items():
        allp += pe; alle += ex
        if len(pe) > 3 and np.std(pe) > 0:
            r = spearmanr(pe, ex).correlation
            if r == r:
                rs.append(r)
        ex = np.array(ex); tm = np.array(tm); base = (ex < -0.5).mean()
        if len(ex) >= 5 and base > 0:
            k = max(1, int(round(len(ex) * 0.10)))
            efs.append((ex[np.argsort(-tm)][:k] < -0.5).mean() / base)
    pooled = spearmanr(allp, alle).correlation if len(allp) > 2 else float("nan")
    return {"multi_avg": float(np.mean(rs)) if rs else float("nan"),
            "multi_pooled": float(pooled), "multi_ef": float(np.mean(efs)) if efs else float("nan"),
            "n": len(allp), "nab": len(rs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", default=str(FOLDS_JSON))
    ap.add_argument("--init-ckpt", required=True, help="l2rwsr_l3 fold ckpt (frozen single track / EGNN)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128, help="combos per step")
    ap.add_argument("--kmax", type=int, default=96, help="max tokens per combo (mutated + neighbours)")
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--additive-anchor", type=int, default=1)
    ap.add_argument("--anchor-tau", type=float, default=1.0)
    ap.add_argument("--multi-bin-scheme", default="mnu20")
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = random.Random(a.seed)
    dev = a.device
    run_name = a.run_name or f"multiset_f{a.fold}"

    folds = json.loads(Path(a.folds).read_text())
    fold = folds["folds"][a.fold]; test_cids = set(fold["test_cids"])
    print(f"[multiset] fold {a.fold}/{folds['k']}  held-out={fold['test_antigens']} {sorted(test_cids)}", flush=True)

    edges_s, centers_s = C.dist_bins("nu15", -4.0, 8.0, 15)
    edges_m, centers_m = C.dist_bins(a.multi_bin_scheme, -8.0, 12.0, 20)

    ck_path = sorted(glob.glob(a.init_ckpt))[-1] if "*" in a.init_ckpt else a.init_ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    egnn = build_model(ck["model_kwargs"]).to(dev).eval()
    egnn.load_state_dict(ck["model_state"])
    for p in egnn.parameters():
        p.requires_grad_(False)
    dim = int(ck["model_kwargs"].get("dim", 128))
    head = MultiSetHead(d_in=dim, n_layers=a.n_layers, n_heads=a.n_heads, n_bins=20,
                        centers=centers_m, anchor_tau=a.anchor_tau,
                        additive_anchor=bool(a.additive_anchor)).to(dev)
    n_tr = sum(p.numel() for p in head.parameters())
    print(f"[multiset] set-head params={n_tr/1e6:.2f}M (EGNN frozen); anchor={a.additive_anchor}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    data = load_dms_multi_all()
    cids = [c for c in data if C.dms_graph_path(c).exists()]
    pre_by_cid = {}
    for cid in cids:
        try:
            pre = precompute(cid, egnn, centers_s, dev)
        except Exception as e:  # noqa: BLE001
            pre = None
        if pre is not None:
            pre_by_cid[cid] = pre
    train_combos, eval_combos = [], []
    for cid in pre_by_cid:
        for (ab, nodes, aas, ddg) in data[cid]:
            rec = (cid, nodes, aas, ddg, ab)
            (eval_combos if cid in test_cids else train_combos).append(rec)
    print(f"[multiset] train combos={len(train_combos)} eval(held-out) combos={len(eval_combos)} "
          f"({len(pre_by_cid)} antibodies precomputed)", flush=True)

    ts = time.strftime("%Y%m%d_%H%M%S"); run_dir = RUNS / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(a), "init_ckpt_resolved": ck_path}, indent=1))
    history = []; best = -1e9; best_ep = -1
    for ep in range(a.epochs):
        head.train()
        random.Random(a.seed + ep).shuffle(train_combos)
        t0 = time.time(); sum_l = 0.0; nb = 0
        for i in range(0, len(train_combos), a.batch):
            chunk = train_combos[i:i + a.batch]
            out = build_batch([(c[0], c[1], c[2], c[3]) for c in chunk], pre_by_cid, a.kmax, edges_m, dev)
            if out is None:
                continue
            b, _ = out
            logit = head(b["h"], b["wt"], b["mt"], b["if"], b["side"], b["mutated"],
                         b["dist"], b["isedge"], b["mask"], b["add"])
            tgt = b["ddg"]
            loss = masked_distribution_ce_loss(logit, tgt, torch.ones_like(tgt),
                                               lo=-8.0, hi=12.0, edges=edges_m)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite CE {float(loss)}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step(); sum_l += float(loss.detach()); nb += 1
        dt = time.time() - t0
        res = evaluate_multi(head, eval_combos, pre_by_cid, a.kmax, edges_m, centers_m, dev)
        rec = {"epoch": ep, "loss": sum_l / max(nb, 1), **res}
        score = res["multi_avg"] if res["multi_avg"] == res["multi_avg"] else -9
        line = (f"[ep {ep:02d}] loss {rec['loss']:.4f} ({dt:.0f}s) | held-out MULTI avg-ρ {res['multi_avg']:.4f} "
                f"pooled {res['multi_pooled']:.4f} EF@10 {res['multi_ef']:.2f} (n={res['n']},{res['nab']}ab)")
        if score > best:
            best = score; best_ep = ep
            torch.save({"head_state": head.state_dict(), "head_kwargs": {
                "d_in": dim, "n_layers": a.n_layers, "n_heads": a.n_heads, "n_bins": 20,
                "centers": centers_m, "anchor_tau": a.anchor_tau, "additive_anchor": bool(a.additive_anchor)},
                "init_ckpt": ck_path, "fold": a.fold, "epoch": ep, "multi_bin_scheme": a.multi_bin_scheme,
                "eval": res}, run_dir / "best.pt")
            line += "  *BEST*"
        if a.save_epoch_ckpts:
            torch.save({"head_state": head.state_dict(), "head_kwargs": {
                "d_in": dim, "n_layers": a.n_layers, "n_heads": a.n_heads, "n_bins": 20,
                "centers": centers_m, "anchor_tau": a.anchor_tau, "additive_anchor": bool(a.additive_anchor)},
                "init_ckpt": ck_path, "fold": a.fold, "epoch": ep, "multi_bin_scheme": a.multi_bin_scheme},
                run_dir / f"ep{ep}.pt")
        print(line, flush=True)
        history.append(rec); (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"[multiset] done. best held-out MULTI avg-ρ {best:.4f} @ ep{best_ep} -> {run_dir/'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
