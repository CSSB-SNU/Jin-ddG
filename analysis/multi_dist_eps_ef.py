#!/usr/bin/env python3
"""User's idea (2026-07-21): give the multi ε a DISTRIBUTION, then filter by the stabilizing tail.
Composed distribution = conv(constituent single distograms) ⊛ (residual ε distogram). Tail-mass
P[ΔΔG(M) < T] from THAT full distribution. Compares multi stabilizer EF@10% for three rankings:
  mean-rank    : Σ single conditional means (expected ΔΔG)          [current additive]
  single-tail  : tail-mass of conv(single distograms) only          [no ε; the distribution baseline]
  composed-tail: tail-mass of conv(singles) ⊛ residual-ε-dist        [ε AS A DISTRIBUTION -- the idea]
Leak-free: distogram-ε PairformerEpi fold-matched (epistasis 4-fold), given epoch.

    srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=32G -t 40 --exclude=gpu01 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u analysis/multi_dist_eps_ef.py --pfepi-glob 'runs/pfepiDIST_f{f}_*' --epoch 0
"""
from __future__ import annotations
import argparse, glob, json, sys
from collections import defaultdict
import numpy as np, torch
sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from eval_double_mut import load_dms_double, load_dms_multi, build_combo_arrays
from eval_pairformer_epi import load_complex
from egnn.pairformer_epi import PairformerEpi

FOLDS = json.loads((C.CACHE_DIR / "epistasis_cv_bb_folds.json").read_text())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THRESH = [-0.5, -1.0, -2.0]
RATIO = 10
DX = 0.2


def to_grid(prob, centers, lo, dx=DX, G=None):
    idx = np.clip(np.round((np.asarray(centers) - lo) / dx).astype(int), 0, None)
    n = (int(idx.max()) + 1) if G is None else G
    h = np.zeros(n); np.add.at(h, idx, prob); return h


def conv_dists(dists):
    """dists = list of (prob[b], centers[b]); returns (grid, conv) of the SUM distribution."""
    conv = None; start = 0.0
    for prob, cen in dists:
        lo = float(np.min(cen))
        h = to_grid(prob, cen, lo)
        conv = h if conv is None else np.convolve(conv, h)
        start += lo
    conv = conv / max(conv.sum(), 1e-12)
    grid = start + np.arange(len(conv)) * DX
    return grid, conv


def tailmass(dists, thresholds):
    grid, conv = conv_dists(dists)
    return {T: float(conv[grid < T].sum()) for T in thresholds}


def ef(score_desc, truth, T):
    base = float((truth < T).mean())
    if base <= 0:
        return None
    k = max(1, int(round(len(truth) * RATIO / 100.0)))
    order = np.argsort(-score_desc, kind="stable")
    return float((truth[order][:k] < T).mean()) / base


@torch.no_grad()
def collect(glob_tmpl, epoch):
    dd, dm = load_dms_double(), load_dms_multi()
    per = {"double": defaultdict(lambda: {"mean": [], "stail": defaultdict(list), "ctail": defaultdict(list), "y": []}),
           "multi": defaultdict(lambda: {"mean": [], "stail": defaultdict(list), "ctail": defaultdict(list), "y": []})}
    for f in range(FOLDS["k"]):
        cand = sorted(glob.glob(str(C.HERE / glob_tmpl.format(f=f))))
        if not cand:
            print(f"[fold {f}] no run dir", flush=True); continue
        ck = torch.load(f"{cand[-1]}/ep{epoch}.pt", map_location=DEV, weights_only=False)
        model = PairformerEpi(**ck["model_kwargs"]).to(DEV)
        model.load_state_dict(ck["model_state"], strict=False); model.eval()
        cen_s = np.asarray(model.centers, float)
        cen_r = np.asarray(model.res_centers, float) if model.res_centers is not None else None
        for cid in FOLDS["folds"][f]["test_cids"]:
            try:
                d, b, cb = load_complex(cid, DEV)
            except Exception:
                continue
            L = int(b["num_nodes"]); wt = b["aa_idx"]
            h, s, lg = model.encode_single(b, return_logits=True)
            prob_s = torch.softmax(lg, dim=-1).cpu().numpy()          # [L,20,nb]
            s_np = s.cpu().numpy()
            z = model.pair_reps(h, d, wt, b["side"], DEV)
            recs = {"double": [(r[0], [r[1], r[2]], [r[3], r[4]], r[5]) for r in dd.get(cid, [])
                               if 0 <= r[1] < L and 0 <= r[2] < L],
                    "multi": [(r[0], list(r[1]), list(r[2]), r[3]) for r in dm.get(cid, [])
                              if all(0 <= n < L for n in r[1])]}
            for kind in ("double", "multi"):
                rs = recs[kind]
                if not rs:
                    continue
                combos = [(ns, aa) for (_ab, ns, aa, _g) in rs]
                arr, _ = build_combo_arrays(combos, 0, DEV)
                res_logits, _sum_s = model.residual_logits(s, z, wt, cb, arr)   # [Q,nb]
                prob_r = torch.softmax(res_logits, dim=-1).cpu().numpy() if (cen_r is not None and res_logits.numel()) else None
                for qi, (ab, ns, aa, g) in enumerate(rs):
                    sd = [(prob_s[n, a], cen_s) for n, a in zip(ns, aa)]
                    mean = float(sum(s_np[n, a] for n, a in zip(ns, aa)))
                    stail = tailmass(sd, THRESH)
                    if prob_r is not None:
                        ctail = tailmass(sd + [(prob_r[qi], cen_r)], THRESH)
                    else:
                        ctail = stail
                    P = per[kind][ab]
                    P["mean"].append(mean); P["y"].append(g)
                    for T in THRESH:
                        P["stail"][T].append(stail[T]); P["ctail"][T].append(ctail[T])
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pfepi-glob", default="runs/pfepiDIST_f{f}_*")
    ap.add_argument("--epoch", type=int, default=0)
    a = ap.parse_args()
    per = collect(a.pfepi_glob, a.epoch)
    print(f"\n===== MULTI-MUT STABILIZER EF@{RATIO}%: distribution ε (composed-tail) vs single-tail vs mean =====")
    print(f"glob={a.pfepi_glob} epoch={a.epoch}")
    for kind in ("double", "multi"):
        print(f"\n===== {kind.upper()} =====")
        pa = per[kind]
        for T in THRESH:
            em, es, ec = [], [], []
            for ab, d in pa.items():
                y = np.array(d["y"])
                if len(y) < 10 or (y < T).sum() < 1:
                    continue
                r_m = ef(-np.array(d["mean"]), y, T)
                r_s = ef(np.array(d["stail"][T]), y, T)
                r_c = ef(np.array(d["ctail"][T]), y, T)
                if None not in (r_m, r_s, r_c):
                    em.append(r_m); es.append(r_s); ec.append(r_c)
            if em:
                em, es, ec = map(np.array, (em, es, ec))
                print(f"  avg-ab T<{T:+.1f}: mean {em.mean():.3f} | single-tail {es.mean():.3f} | "
                      f"composed-tail {ec.mean():.3f}  (ε-dist Δ vs single-tail {ec.mean()-es.mean():+.3f}, "
                      f"vs mean {ec.mean()-em.mean():+.3f}; n_ab={len(em)}, ε-wins {int((ec>es).sum())}/{len(em)})")
        # POOLED across antibodies (rank the WHOLE variant pool together; robust when #targets is small)
        Yp = np.array([g for d in pa.values() for g in d["y"]])
        Mp = np.array([m for d in pa.values() for m in d["mean"]])
        for T in THRESH:
            if Yp.size == 0 or (Yp < T).sum() < 1:
                continue
            Sp = np.array([v for d in pa.values() for v in d["stail"][T]])
            Cp = np.array([v for d in pa.values() for v in d["ctail"][T]])
            rm, rs, rc = ef(-Mp, Yp, T), ef(Sp, Yp, T), ef(Cp, Yp, T)
            if None in (rm, rs, rc):
                continue
            print(f"  POOLED  T<{T:+.1f}: mean {rm:.3f} | single-tail {rs:.3f} | composed-tail {rc:.3f}  "
                  f"(ε-dist Δ vs single-tail {rc-rs:+.3f}, vs mean {rc-rm:+.3f}; "
                  f"n={len(Yp)}, n_stab={int((Yp<T).sum())})")
    print("\n[done] composed-distribution (ε-as-distribution) tail-mass EF")


if __name__ == "__main__":
    main()
