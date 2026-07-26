#!/usr/bin/env python3
"""ε-HEAD ENSEMBLE: does composing PER-MEMBER (each member's singles ⊛ its OWN ε head) and averaging beat
the CURRENT default (ensemble-mean singles ⊛ ONE default ε head)?

CURRENT default (multi_dist_ens_ef): composed = conv(mean_m member singles) ⊛ (default_nu15 ε).  The ε is
trained only on the default backbone, then applied on top of the ensemble-mean singles (a mismatch).
NEW proposal (user 2026-07-22): train an ε head on EACH of the 4 ensemble backbones; per member compose
its OWN singles ⊛ its OWN ε, then AVERAGE the 4 composed distributions. Because tail-mass is linear in the
PMF, mean_m P[composed_m<T] == P[mean_m composed_m < T] -> ε-ensemble tail = mean of per-member composed tails.

Leak-free: member singles = 5-fold OOF (each antibody by the fold that held its antigen out); each member ε
= epistasis-4-fold-matched (f↔f aligned). Judge on DMS MULTI(n≥3): tail-mass EF@10% (avg per-ab + pooled)
and BULK Spearman (avg + pooled), composed-mean & tail-rank. Compares additive Σŝ_ens / CURRENT / NEW.

    srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G -t 90 --exclude=gpu01 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u analysis/multi_epi_ens_ef.py --epoch 2
"""
from __future__ import annotations
import argparse, glob, sys
from collections import defaultdict
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from egnn import build_model
from dataset import attach_esm, attach_if, collate, to_device
from eval_double_mut import load_dms_double, load_dms_multi, build_combo_arrays
from eval_pairformer_epi import load_complex
from egnn.pairformer_epi import PairformerEpi
from analysis.ensemble_oof import MODELS, centers_of, heldout
from analysis.multi_dist_eps_ef import tailmass, ef, THRESH, RATIO, FOLDS, DEV

ENS = ["default_nu15", "d128L12", "d256L12", "d384L12"]
MEMBER_EP = {"default_nu15": 5, "d128L12": 3, "d256L12": 0, "d384L12": 0}  # SINGLE (backbone) OOF epoch
# each member's ε-head run glob; built in main() from --eps-prefix (pfepiDIST = the k=4 default heads,
# pfepiDIST9 = the 9-fold leave-one-antibody-out heads).
EPS_GLOB = {}
_EP_OF = None          # callable(member, fold) -> ε epoch (from --mode + OOF jsons)


def _build_eps_glob(prefix):
    g = {"default_nu15": str(C.HERE / f"runs/{prefix}_f{{f}}_*")}
    for mn in ("d128L12", "d256L12", "d384L12"):
        g[mn] = str(C.HERE / f"runs/{prefix}_{mn}_f{{f}}_*")
    return g


@torch.no_grad()
def per_member_singles():
    """{member: {cid: prob[N,20,nbins]}} leak-free 5-fold OOF single distograms, + nu15 centers."""
    per_member, cen_ref = {}, None
    for name in ENS:
        tmpl, _ = MODELS[name]; e = MEMBER_EP[name]
        d = {}
        for f in range(5):
            rd = sorted(glob.glob(str(C.HERE / tmpl.format(f=f))))[-1]
            ck = torch.load(f"{rd}/ep{e}.pt", map_location=DEV, weights_only=False)
            mkw = ck["model_kwargs"]; cen = centers_of(ck); cen_ref = cen
            wif = bool(mkw.get("use_if")); ifu = bool(mkw.get("if_unbound")); wes = bool(mkw.get("use_esm"))
            model = build_model(mkw).to(DEV).eval(); model.load_state_dict(ck["model_state"])
            for cid in heldout(f):
                try:
                    g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
                    if wes: attach_esm(g, cid, dms=True, required=True)
                    if wif: attach_if(g, cid, dms=True, required=True, want_unbound=ifu)
                except Exception:
                    continue
                b = to_device(collate([g]), DEV); N = int(g["num_nodes"])
                d[cid] = torch.softmax(model(b), -1).reshape(N, C.N_TARGETS, len(cen)).cpu().numpy()
        per_member[name] = d
        print(f"  [singles] {name} ep{e}: {len(d)} cids", flush=True)
    return per_member, np.asarray(cen_ref, float)


def eps_at(member, fold, epoch):
    cand = sorted(glob.glob(EPS_GLOB[member].format(f=fold)))
    if not cand:
        return None
    ck = torch.load(f"{cand[-1]}/ep{epoch}.pt", map_location=DEV, weights_only=False)
    m = PairformerEpi(**ck["model_kwargs"]).to(DEV); m.load_state_dict(ck["model_state"], strict=False); m.eval()
    return m, np.asarray(m.res_centers, float)


@torch.no_grad()
def collect(epoch):
    dd, dm = load_dms_double(), load_dms_multi()
    per_member, sc = per_member_singles()
    memE = {n: {cid: (per_member[n][cid] * sc).sum(-1) for cid in per_member[n]} for n in ENS}
    cids = set.intersection(*[set(per_member[n]) for n in ENS])
    ensP = {cid: np.mean([per_member[n][cid] for n in ENS], axis=0) for cid in cids}
    ensE = {cid: (ensP[cid] * sc).sum(-1) for cid in cids}

    per = {k: defaultdict(lambda: {"add": [], "y": [], "n": [],
                                   "cur_c": defaultdict(list), "cur_cm": [],
                                   "new_c": defaultdict(list), "new_cm": [],
                                   "new2_c": defaultdict(list), "new2_cm": []})
           for k in ("double", "multi")}
    for f in range(FOLDS["k"]):
        # per-member ε epoch from the resolver (_EP_OF: shared-e* or per-fold-best, per member)
        eps = {m: eps_at(m, f, _EP_OF(m, f)) for m in ENS}
        if eps["default_nu15"] is None:
            continue
        for cid in FOLDS["folds"][f]["test_cids"]:
            if cid not in ensP:
                continue
            try:
                d, b, cb = load_complex(cid, DEV)
            except Exception:
                continue
            L = int(b["num_nodes"]); wt = b["aa_idx"]
            Nmax = min(L, ensP[cid].shape[0])
            recs = {"double": [(r[0], [r[1], r[2]], [r[3], r[4]], r[5]) for r in dd.get(cid, [])
                               if r[1] < Nmax and r[2] < Nmax],
                    "multi": [(r[0], list(r[1]), list(r[2]), r[3]) for r in dm.get(cid, [])
                              if all(n < Nmax for n in r[1])]}
            # per-member residuals for every variant (member EGNN lives inside its ε head)
            mem_pr = {}   # member -> (pr[Q,nbins_res], rc)  per kind
            for kind in ("double", "multi"):
                combos = [(ns, aa) for (_ab, ns, aa, _g) in recs[kind]]
                if not combos:
                    continue
                arr, _ = build_combo_arrays(combos, 0, DEV)
                for m in ENS:
                    if eps[m] is None:
                        continue
                    mm, rc = eps[m]
                    h, s, _ = mm.encode_single(b, return_logits=True)
                    z = mm.pair_reps(h, d, wt, b["side"], DEV)
                    rl, _ = mm.residual_logits(s, z, wt, cb, arr)
                    pr = torch.softmax(rl, -1).cpu().numpy() if rl.numel() else None
                    mem_pr[(kind, m)] = (pr, rc)
            for kind in ("double", "multi"):
                rs = recs[kind]
                if not rs or (kind, "default_nu15") not in mem_pr:
                    continue
                for qi, (ab, ns, aa, g) in enumerate(rs):
                    P = per[kind][ab]
                    add_ens = float(sum(ensE[cid][n, a] for n, a in zip(ns, aa)))
                    P["add"].append(add_ens); P["y"].append(g); P["n"].append(len(ns))
                    # CURRENT: ensemble-mean singles ⊛ default ε
                    pr_d, rc_d = mem_pr[(kind, "default_nu15")]
                    dists_ens = [(ensP[cid][n, a], sc) for n, a in zip(ns, aa)]
                    cur_t = tailmass(dists_ens + ([(pr_d[qi], rc_d)] if pr_d is not None else []), THRESH)
                    cur_res = float((pr_d[qi] * rc_d).sum()) if pr_d is not None else 0.0
                    for T in THRESH:
                        P["cur_c"][T].append(cur_t[T])
                    P["cur_cm"].append(add_ens + cur_res)
                    # NEW: per-member (own singles ⊛ own ε), then average composed
                    m_tails = {T: [] for T in THRESH}; m_cms = []
                    for m in ENS:
                        if (kind, m) not in mem_pr:
                            continue
                        pr_m, rc_m = mem_pr[(kind, m)]
                        dists_m = [(per_member[m][cid][n, a], sc) for n, a in zip(ns, aa)]
                        t_m = tailmass(dists_m + ([(pr_m[qi], rc_m)] if pr_m is not None else []), THRESH)
                        for T in THRESH:
                            m_tails[T].append(t_m[T])
                        add_m = float(sum(memE[m][cid][n, a] for n, a in zip(ns, aa)))
                        res_m = float((pr_m[qi] * rc_m).sum()) if pr_m is not None else 0.0
                        m_cms.append(add_m + res_m)
                    for T in THRESH:
                        P["new_c"][T].append(float(np.mean(m_tails[T])))
                    P["new_cm"].append(float(np.mean(m_cms)))
                    # NEW2 (ε-head ensemble on SHARED ensemble singles): ens singles ⊛ each member ε, avg composed
                    m_t2 = {T: [] for T in THRESH}; m_cm2 = []
                    for m in ENS:
                        if (kind, m) not in mem_pr:
                            continue
                        pr_m, rc_m = mem_pr[(kind, m)]
                        t_m2 = tailmass(dists_ens + ([(pr_m[qi], rc_m)] if pr_m is not None else []), THRESH)
                        for T in THRESH:
                            m_t2[T].append(t_m2[T])
                        res_m = float((pr_m[qi] * rc_m).sum()) if pr_m is not None else 0.0
                        m_cm2.append(add_ens + res_m)
                    for T in THRESH:
                        P["new2_c"][T].append(float(np.mean(m_t2[T])))
                    P["new2_cm"].append(float(np.mean(m_cm2)))
    return per


def report(per, tag):
    print(f"\n===== {tag} =====")
    for kind in ("double", "multi"):
        pa = per[kind]
        print(f"  -- {kind} --  (NEW=per-member-singles⊛ε avg ; NEW2=ENS-singles⊛ε avg [ε-head ensemble])")
        for T in THRESH:
            ea, ecur, enew, enew2 = [], [], [], []
            pa_m, pa_cur, pa_new, pa_new2, pa_y = [], [], [], [], []
            for ab, dct in pa.items():
                y = np.array(dct["y"])
                pa_m += list(-np.array(dct["add"])); pa_cur += list(dct["cur_c"][T])
                pa_new += list(dct["new_c"][T]); pa_new2 += list(dct["new2_c"][T]); pa_y += list(y)
                if len(y) < 10 or (y < T).sum() < 1:
                    continue
                ra = ef(-np.array(dct["add"]), y, T); rcur = ef(np.array(dct["cur_c"][T]), y, T)
                rnew = ef(np.array(dct["new_c"][T]), y, T); rnew2 = ef(np.array(dct["new2_c"][T]), y, T)
                if None not in (ra, rcur, rnew, rnew2):
                    ea.append(ra); ecur.append(rcur); enew.append(rnew); enew2.append(rnew2)
            py = np.array(pa_y)
            pm = ef(np.array(pa_m), py, T); pcur = ef(np.array(pa_cur), py, T)
            pnew = ef(np.array(pa_new), py, T); pnew2 = ef(np.array(pa_new2), py, T)
            if ea:
                ea, ecur, enew, enew2 = map(np.array, (ea, ecur, enew, enew2))
                print(f"    T<{T:+.1f} AVG : add {ea.mean():.3f} | CUR {ecur.mean():.3f} | NEW {enew.mean():.3f} | "
                      f"NEW2 {enew2.mean():.3f}  (Δ NEW2−CUR {enew2.mean()-ecur.mean():+.3f}; n_ab={len(ea)})")
            if pnew2 is not None:
                print(f"    T<{T:+.1f} POOL: add {pm:.3f} | CUR {pcur:.3f} | NEW {pnew:.3f} | NEW2 {pnew2:.3f}"
                      f"  (Δ NEW2−CUR {pnew2-pcur:+.3f}; n={len(py)}, base={float((py<T).mean()):.3f})")
        # BULK Spearman
        rows, pool_add, pool_cur, pool_new, pool_new2, pool_y = [], [], [], [], [], []
        for ab, dct in pa.items():
            y = np.array(dct["y"]); add = np.array(dct["add"]); cur = np.array(dct["cur_cm"])
            new = np.array(dct["new_cm"]); new2 = np.array(dct["new2_cm"])
            pool_add += list(add); pool_cur += list(cur); pool_new += list(new); pool_new2 += list(new2); pool_y += list(y)
            if len(y) >= 8 and np.std(add) > 0:
                rows.append((spearmanr(add, y).correlation, spearmanr(cur, y).correlation,
                             spearmanr(new, y).correlation, spearmanr(new2, y).correlation))
        if rows:
            ar = np.array(rows); yy = np.array(pool_y)
            pr_ = lambda x: spearmanr(np.array(x), yy).correlation
            print(f"    BULK ρ AVG : add {np.nanmean(ar[:,0]):+.3f} | CUR {np.nanmean(ar[:,1]):+.3f} | "
                  f"NEW {np.nanmean(ar[:,2]):+.3f} | NEW2 {np.nanmean(ar[:,3]):+.3f}  (n_ab={len(ar)})")
            print(f"    BULK ρ POOL: add {pr_(pool_add):+.3f} | CUR {pr_(pool_cur):+.3f} | "
                  f"NEW {pr_(pool_new):+.3f} | NEW2 {pr_(pool_new2):+.3f}  (n={len(yy)})")


def plot_per_ab(per, epoch, kind="multi", out=None):
    """per-antibody scatter (FIXED 3x3, config.EPISTASIS_AB_ORDER; empty cell if absent) of the ε-HEAD
    ENSEMBLE composed-mean E[ΔΔG] (x) vs experimental ΔΔG (y). red = exp<−0.5 (stabilizer)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pa = per[kind]
    order = C.EPISTASIS_AB_ORDER
    fig, axs = plt.subplots(3, 3, figsize=(13.2, 12.4)); axs = axs.ravel()
    for i, ab in enumerate(order):
        ax = axs[i]; dct = pa.get(ab)
        if dct is None or len(dct["y"]) < 3:
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, ab, ha="center", va="center", fontsize=9, color="0.65", transform=ax.transAxes)
            for s in ax.spines.values():
                s.set_color("0.85")
            continue
        p = np.array(dct["new2_cm"]); y = np.array(dct["y"]); rd = y < -0.5
        rho = spearmanr(p, y).correlation if np.std(p) > 0 else float("nan")
        ax.scatter(p[~rd], y[~rd], s=16, c="0.6", alpha=0.5, linewidths=0)
        ax.scatter(p[rd], y[rd], s=22, c="crimson", alpha=0.85, linewidths=0)
        lim = [min(p.min(), y.min()), max(p.max(), y.max())]
        ax.plot(lim, lim, "k--", lw=0.7); ax.axhline(-0.5, color="crimson", ls=":", lw=0.6, alpha=0.5)
        ax.set_title(f"{ab}  n={len(y)}\nSpearman {rho:.3f}", fontsize=9)
        ax.set_xlabel("predicted composed E[ΔΔG]"); ax.set_ylabel("experimental ΔΔG"); ax.grid(alpha=0.3)
    fig.suptitle(f"DMS {kind} per-antibody (3×3 fixed) — ε-HEAD ENSEMBLE DEFAULT (ep{epoch}): "
                 f"composed E[ΔΔG] vs exp (red=exp<−0.5)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, dpi=140); print(f"-> {out}", flush=True)


def plot_per_ab_nmut(per, epoch, score_key="new2_cm", xlabel="predicted composed E[ΔΔG]",
                     tag="ε-HEAD ENSEMBLE composed", out=None):
    """per-antibody scatter (FIXED 3x3) of a prediction score (x) vs experimental ΔΔG (y), colored by
    n_mut, over ALL n≥2 variants (double+multi merged). score_key: 'new2_cm' (ε-ensemble) or 'add' (Σŝ)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    merged = defaultdict(lambda: {"s": [], "y": [], "n": []})
    for kind in ("double", "multi"):
        for ab, dct in per[kind].items():
            merged[ab]["s"] += list(dct[score_key]); merged[ab]["y"] += list(dct["y"]); merged[ab]["n"] += list(dct["n"])
    order = C.EPISTASIS_AB_ORDER
    present = [merged[ab]["n"] for ab in order if ab in merged and len(merged[ab]["y"]) >= 3]
    if not present:
        print("  [plot] no antibody with >=3 n>=2 variants", flush=True); return
    alln = np.concatenate([np.array(x) for x in present])
    nmin, nmax = int(alln.min()), int(alln.max())
    fig, axs = plt.subplots(3, 3, figsize=(13.6, 12.6), constrained_layout=True); axs = axs.ravel(); sc = None
    for i, ab in enumerate(order):
        ax = axs[i]; d = merged.get(ab)
        if d is None or len(d["y"]) < 3:
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, ab, ha="center", va="center", fontsize=9, color="0.65", transform=ax.transAxes)
            for s in ax.spines.values():
                s.set_color("0.85")
            continue
        p = np.array(d["s"]); y = np.array(d["y"]); nm = np.array(d["n"])
        rho = spearmanr(p, y).correlation if np.std(p) > 0 else float("nan")
        sc = ax.scatter(p, y, c=nm, cmap="viridis", vmin=nmin, vmax=nmax, s=26, alpha=0.85, linewidths=0)
        lim = [min(p.min(), y.min()), max(p.max(), y.max())]
        ax.plot(lim, lim, "k--", lw=0.7); ax.axhline(-0.5, color="crimson", ls=":", lw=0.6, alpha=0.4)
        ax.set_title(f"{ab}  n={len(y)}\nSpearman {rho:.3f}", fontsize=9)
        ax.set_xlabel(xlabel); ax.set_ylabel("experimental ΔΔG"); ax.grid(alpha=0.3)
    if sc is not None:
        cb = fig.colorbar(sc, ax=axs.tolist(), shrink=0.55, aspect=30, label="# mutations (n_mut)")
        if nmax - nmin <= 12:
            cb.set_ticks(list(range(nmin, nmax + 1)))
    fig.suptitle(f"DMS n≥2 per-antibody (3×3 fixed) — {tag} (ep{epoch}) vs exp, colored by mutation count",
                 fontsize=13)
    fig.savefig(out, dpi=140); print(f"-> {out}", flush=True)


def plot_residual_scatter(per, epoch, out=None):
    """POOLED scatter over ALL DMS n>=2 variants (double+multi merged): x = single ADDITION Σŝ (default
    ensemble singles), y = default multi-mut prediction MINUS single addition = ε-ensemble composed-mean
    residual (new2_cm − add). Colored by n_mut. Shows how the epistasis head moves the prediction off the
    additive baseline as a function of the additive score."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    add, res, nm = [], [], []
    for kind in ("double", "multi"):
        for ab, dct in per[kind].items():
            a = np.array(dct["add"]); cm = np.array(dct["new2_cm"]); n = np.array(dct["n"])
            add += list(a); res += list(cm - a); nm += list(n)
    add, res, nm = np.array(add), np.array(res), np.array(nm)
    if not len(add):
        print("  [plot] no n>=2 variants for residual scatter", flush=True); return
    rho = spearmanr(add, res).correlation
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    scpl = ax.scatter(add, res, c=nm, cmap="viridis", s=22, alpha=0.8, linewidths=0,
                      vmin=int(nm.min()), vmax=int(nm.max()))
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.7)
    cb = fig.colorbar(scpl, ax=ax, shrink=0.85, aspect=30, label="# mutations (n_mut)")
    if int(nm.max()) - int(nm.min()) <= 12:
        cb.set_ticks(list(range(int(nm.min()), int(nm.max()) + 1)))
    ax.set_xlabel("single addition prediction  Σŝ  (default ensemble singles)")
    ax.set_ylabel("multi-mut prediction − single addition\n(ε-ensemble composed E[ΔΔG] − Σŝ)")
    ax.set_title(f"DMS multiple mutations (n≥2, N={len(add)}) — epistasis residual vs additive baseline\n"
                 f"ε-HEAD ENSEMBLE default (ep{epoch});  Spearman(Σŝ, residual) = {rho:.3f}", fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); print(f"-> {out}  (N={len(add)})", flush=True)


def plot_resid_vs_resid(per, epoch, out=None, npz_out=None):
    """POOLED scatter over ALL DMS n>=2 variants (double+multi merged): x = PREDICTED residual
    (default multi-mut pred − single addition = new2_cm − add), y = ACTUAL residual (experimental ΔΔG −
    single addition = y − add). Diagonal = perfect epistasis-residual prediction. Colored by n_mut.
    (axis convention: X=predicted, Y=experimental, per scatter-axis-convention)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pred, act, nm = [], [], []
    for kind in ("double", "multi"):
        for ab, dct in per[kind].items():
            a = np.array(dct["add"]); cm = np.array(dct["new2_cm"]); y = np.array(dct["y"]); n = np.array(dct["n"])
            pred += list(cm - a); act += list(y - a); nm += list(n)
    pred, act, nm = np.array(pred), np.array(act), np.array(nm)
    if npz_out is not None:
        np.savez(npz_out, pred_resid=pred, act_resid=act, n_mut=nm)
        print(f"-> {npz_out}", flush=True)
    if not len(pred):
        print("  [plot] no n>=2 variants for resid-vs-resid scatter", flush=True); return
    rho = spearmanr(pred, act).correlation
    from scipy.stats import pearsonr
    r = pearsonr(pred, act)[0]
    fig, ax = plt.subplots(figsize=(8.4, 7.6))
    scpl = ax.scatter(pred, act, c=nm, cmap="viridis", s=18, alpha=0.7, linewidths=0,
                      vmin=int(nm.min()), vmax=int(nm.max()))
    lim = [min(pred.min(), act.min()), max(pred.max(), act.max())]
    ax.plot(lim, lim, "k--", lw=0.8, alpha=0.7, label="y = x (perfect)")
    ax.axhline(0, color="0.5", lw=0.6, ls=":"); ax.axvline(0, color="0.5", lw=0.6, ls=":")
    cb = fig.colorbar(scpl, ax=ax, shrink=0.85, aspect=30, label="# mutations (n_mut)")
    if int(nm.max()) - int(nm.min()) <= 12:
        cb.set_ticks(list(range(int(nm.min()), int(nm.max()) + 1)))
    ax.set_xlabel("PREDICTED residual  (ε-ensemble composed E[ΔΔG] − Σŝ)")
    ax.set_ylabel("ACTUAL residual  (experimental ΔΔG − Σŝ)")
    ax.set_title(f"DMS multiple mutations (n≥2, N={len(pred)}) — predicted vs actual epistasis residual\n"
                 f"ε-HEAD ENSEMBLE default (ep{epoch});  Spearman {rho:.3f}, Pearson {r:.3f}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); print(f"-> {out}  (N={len(pred)})", flush=True)


def plot_ab_compare(per, epoch, out=None):
    """per-antibody bar comparison of within-ab Spearman ρ: single addition Σŝ vs epi head (ε-ensemble
    composed-mean), over ALL n≥2 variants (double+multi merged). Antibodies in fixed EPISTASIS_AB_ORDER."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    merged = defaultdict(lambda: {"add": [], "epi": [], "y": []})
    for kind in ("double", "multi"):
        for ab, dct in per[kind].items():
            merged[ab]["add"] += list(dct["add"]); merged[ab]["epi"] += list(dct["new2_cm"]); merged[ab]["y"] += list(dct["y"])
    labels, r_add, r_epi = [], [], []
    for ab in C.EPISTASIS_AB_ORDER:
        d = merged.get(ab)
        if d and len(d["y"]) >= 3 and np.std(d["add"]) > 0 and np.std(d["epi"]) > 0:
            labels.append(ab)
            r_add.append(spearmanr(d["add"], d["y"]).correlation)
            r_epi.append(spearmanr(d["epi"], d["y"]).correlation)
    if not labels:
        print("  [plot] no antibody for compare", flush=True); return
    r_add, r_epi = np.array(r_add), np.array(r_epi)
    yy = np.arange(len(labels)); h = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 0.72 * len(labels) + 1.8))
    b1 = ax.barh(yy + h / 2, r_add, height=h, color="#9AA7B3", label="single addition  Σŝ")
    b2 = ax.barh(yy - h / 2, r_epi, height=h, color="#1F7A76", label="epi head (ε-ensemble)")
    for bars, vals in ((b1, r_add), (b2, r_epi)):
        for bar, v in zip(bars, vals):
            ax.text(v + (0.012 if v >= 0 else -0.012), bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5,
                    color="#333" if bars is b1 else "#134f4c")
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=10); ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("within-antibody Spearman ρ  (n≥2, vs experimental ΔΔG)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"Per-antibody within-ab ρ (n≥2) — single addition vs epi head ε-ensemble (ep{epoch})\n"
                 f"avg: addition {r_add.mean():.3f}  vs  epi head {r_epi.mean():.3f}  "
                 f"(Δ{r_epi.mean()-r_add.mean():+.3f}, epi>add {int((r_epi>r_add).sum())}/{len(labels)})",
                 fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=150); print(f"-> {out}", flush=True)


def plot_ab_compare_ef(per, epoch, T=-0.5, out=None):
    """per-antibody STABILIZER ENRICHMENT (EF@10%, threshold T) bar comparison: single addition Σŝ
    (ranked by −Σŝ) vs epi head ε-ensemble (ranked by composed tail-mass P[ΔΔG<T]). n≥2 merged."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    merged = defaultdict(lambda: {"add": [], "tail": [], "y": []})
    for kind in ("double", "multi"):
        for ab, dct in per[kind].items():
            merged[ab]["add"] += list(dct["add"]); merged[ab]["tail"] += list(dct["new2_c"][T]); merged[ab]["y"] += list(dct["y"])
    labels, ef_add, ef_epi = [], [], []
    for ab in C.EPISTASIS_AB_ORDER:
        d = merged.get(ab)
        if not d or len(d["y"]) < 10:
            continue
        y = np.array(d["y"])
        if (y < T).sum() < 1:
            continue
        ra = ef(-np.array(d["add"]), y, T); re = ef(np.array(d["tail"]), y, T)
        if ra is None or re is None:
            continue
        labels.append(ab); ef_add.append(ra); ef_epi.append(re)
    if not labels:
        print(f"  [plot] no antibody for EF compare T<{T}", flush=True); return
    ef_add, ef_epi = np.array(ef_add), np.array(ef_epi)
    yy = np.arange(len(labels)); h = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 0.72 * len(labels) + 1.9))
    b1 = ax.barh(yy + h / 2, ef_add, height=h, color="#9AA7B3", label="single addition  Σŝ")
    b2 = ax.barh(yy - h / 2, ef_epi, height=h, color="#1F7A76", label="epi head (ε-ensemble, tail-mass)")
    for bars, vals in ((b1, ef_add), (b2, ef_epi)):
        for bar, v in zip(bars, vals):
            ax.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", ha="left",
                    fontsize=8.5, color="#333" if bars is b1 else "#134f4c")
    ax.axvline(1.0, color="crimson", ls="--", lw=0.9, alpha=0.7, label="random (EF=1)")
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=10); ax.invert_yaxis()
    ax.set_xlabel(f"stabilizer EF@10%  (ΔΔG<{T}, n≥2)"); ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"Per-antibody stabilizer EF@10% (ΔΔG<{T}) — single addition vs epi head ε-ensemble (ep{epoch})\n"
                 f"avg: addition {ef_add.mean():.2f}  vs  epi head {ef_epi.mean():.2f}  "
                 f"(Δ{ef_epi.mean()-ef_add.mean():+.2f}, epi>add {int((ef_epi>ef_add).sum())}/{len(labels)})",
                 fontsize=12)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out, dpi=150); print(f"-> {out}", flush=True)


def main():
    global EPS_GLOB, _EP_OF, FOLDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps-prefix", default="pfepiDIST",
                    help="ε-head run prefix: pfepiDIST (the k=4 default ε-ensemble heads) or "
                         "pfepiDIST9 (the 9-fold leave-one-antibody-out ε heads).")
    ap.add_argument("--folds", default=None,
                    help="override the CV fold JSON (default = the k=4 epistasis_cv_bb_folds.json "
                         "imported from multi_dist_eps_ef). Pass cache/epistasis_cv_bb_folds_k9.json for "
                         "the 9-fold leave-one-antibody-out eval. Backbone SINGLES stay 5-fold OOF "
                         "(per-cid, leak-free) regardless; only the ε-head fold loop uses this.")
    ap.add_argument("--mode", default="shared", choices=["shared", "perfold"],
                    help="ε epoch selection: shared (one e* per member across folds) or perfold (each fold's best).")
    ap.add_argument("--oof-tag", default=None,
                    help="read ε epochs from figures/pfepi_oof/oof_{tag}[_{member}].json (e.g. k9, written "
                         "by analysis/oof_pairformer_epi.py). If omitted, falls back to the fixed "
                         "default-ε ep2 + --epoch for the other members.")
    ap.add_argument("--epoch", type=int, default=1, help="fallback ε epoch for non-default members when no --oof-tag.")
    ap.add_argument("--default-ep", type=int, default=2, help="fallback default_nu15 ε epoch when no --oof-tag.")
    ap.add_argument("--plot", action="store_true", help="draw ε-ensemble (NEW2) per-antibody scatter")
    ap.add_argument("--plot-residual", action="store_true",
                    help="draw ONLY the pooled residual scatter: x=Σŝ, y=multi-mut pred − Σŝ, all n>=2")
    ap.add_argument("--plot-subdir", default="",
                    help="write plots under figures/epi_ens/<subdir> (keeps shared vs perfold / k9 runs "
                         "from overwriting each other; empty = figures/epi_ens as before).")
    a = ap.parse_args()

    if a.folds:
        import json
        FOLDS = json.loads(open(a.folds).read())
        print(f"[epi-ens] fold override: {a.folds}  k={FOLDS['k']}", flush=True)

    EPS_GLOB = _build_eps_glob(a.eps_prefix)
    if a.oof_tag:
        import json
        ood = C.HERE / "figures" / "pfepi_oof"
        oj = {}
        for m in ENS:
            p = ood / (f"oof_{a.oof_tag}.json" if m == "default_nu15" else f"oof_{a.oof_tag}_{m}.json")
            oj[m] = json.loads(p.read_text())
        if a.mode == "shared":
            sm = {m: int(oj[m]["shared_best"]["e_star"]) for m in ENS}
            _EP_OF = lambda m, f: sm[m]
            print(f"[epi-ens] SHARED e* per member: {sm}", flush=True)
        else:
            pf = {m: {int(k): int(v) for k, v in oj[m]["per_fold_best"]["e_per_fold"].items()} for m in ENS}
            _EP_OF = lambda m, f: pf[m][f]
            print(f"[epi-ens] PER-FOLD best per member: {pf}", flush=True)
    else:
        _EP_OF = lambda m, f: (a.default_ep if m == "default_nu15" else a.epoch)

    per = collect(a.epoch)
    report(per, f"ε-head ENSEMBLE [{a.eps_prefix}, mode={a.mode}, oof-tag={a.oof_tag}]  "
                f"(composed-tail EF@{RATIO}% + BULK ρ)")
    if a.plot_residual:
        OUT = C.HERE / "figures" / "epi_ens" / a.plot_subdir; OUT.mkdir(parents=True, exist_ok=True)
        print(f"[epi-ens] plotting residual scatter to {OUT}", flush=True)
        plot_residual_scatter(per, a.epoch, out=OUT / f"residual_vs_add_scatter_ep{a.epoch}.png")
        plot_resid_vs_resid(per, a.epoch, out=OUT / f"resid_pred_vs_actual_ep{a.epoch}.png",
                            npz_out=OUT / f"resid_arrays_ep{a.epoch}.npz")
    if a.plot:
        OUT = C.HERE / "figures" / "epi_ens" / a.plot_subdir; OUT.mkdir(parents=True, exist_ok=True)
        print(f"[epi-ens] plotting to {OUT}", flush=True)
        for kind in ("multi", "double"):
            plot_per_ab(per, a.epoch, kind, out=OUT / f"per_ab_scatter_epsens_{kind}_ep{a.epoch}.png")
        plot_per_ab_nmut(per, a.epoch, score_key="new2_cm", xlabel="predicted composed E[ΔΔG]",
                         tag="ε-HEAD ENSEMBLE composed E[ΔΔG]", out=OUT / f"per_ab_scatter_epsens_nmut_ep{a.epoch}.png")
        plot_per_ab_nmut(per, a.epoch, score_key="add", xlabel="predicted additive Σŝ",
                         tag="single ADDITION Σŝ", out=OUT / f"per_ab_scatter_add_nmut_ep{a.epoch}.png")
        plot_ab_compare(per, a.epoch, out=OUT / f"per_ab_compare_add_vs_epi_ep{a.epoch}.png")
        for T in (-0.5, -1.0):
            plot_ab_compare_ef(per, a.epoch, T=T,
                               out=OUT / f"per_ab_compare_EF_add_vs_epi_T{T}_ep{a.epoch}.png")
    print("\n[done] multi_epi_ens_ef")


if __name__ == "__main__":
    main()
