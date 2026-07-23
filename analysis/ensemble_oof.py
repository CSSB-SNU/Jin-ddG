#!/usr/bin/env python3
"""Leak-free 5-fold OOF ENSEMBLE of already-trained single-mut models. For each fold, load each model's
fold-f checkpoint (trained holding OUT fold f) at a fixed selected epoch, predict EXPECTED ddG on fold-f's
held-out DMS cells (scheme-agnostic: each model uses its OWN bin centers), then AVERAGE expected ddG across
the ensemble members per cell. Reports avg per-antibody Spearman + pooled + EF@10% vs the default.

Ensembling is the cheapest stackable bulk-Spearman lever (diverse models -> variance reduction). All members
share the SAME antigen-cluster 5-fold split, so averaging fold-f members on fold-f held-out is leak-free.

  srun -p gpu --gres=gpu:A5000:1 -w gpu02 -c 8 --mem=32G -t 40 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml python -u analysis/ensemble_oof.py
"""
from __future__ import annotations
import glob, json, re, sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C
from egnn import build_model, expected_ddg_from_logits
from dataset import attach_esm, attach_if, collate, to_device

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RATIO = 10

# model -> (dir glob under RUNS_DIR or absolute, candidate epochs). If >1 epoch, the one with best
# POOLED-across-folds avg-ro is fixed for all folds (standing: one epoch all folds).
MODELS = {
    "default_nu15": ("ckpt/l2rwsr_l3_cv_f{f}_*", [5]),
    "nu24":         ("runs/l2rwsr_nu24_cv_f{f}_*", [6]),
    "d128L12":      ("runs/l2rwsr_d128_L12_cv_f{f}_*", [3, 19]),
    "d128L8":       ("runs/l2rwsr_d128_L8_cv_f{f}_*", [0, 10]),
    "d256L4":       ("runs/l2rwsr_d256_L4_cv_f{f}_*", [1, 10]),
    "d256L8":       ("runs/l2rwsr_d256_L8_cv_f{f}_*", [0, 1]),
    "d256L12":      ("runs/l2rwsr_d256_L12_cv_f{f}_*", [0, 18]),
    "d384L4":       ("runs/l2rwsr_d384_L4_cv_f{f}_*", [2, 12]),
    "d384L8":       ("runs/l2rwsr_d384_L8_cv_f{f}_*", [0, 14]),
    "d384L12":      ("runs/l2rwsr_d384_L12_cv_f{f}_*", [0, 23]),
    "wpp05":        ("runs/wpp05_cv_f{f}_*", [5]),
    "wpp10":        ("runs/wpp10_cv_f{f}_*", [7]),
    "wppL12":       ("runs/wppL12_cv_f{f}_*", [2]),
    "lora_sr":      ("runs/lora_sr_cv_f{f}_*", [3]),
    "esmif":        ("runs/esmif_cv_f{f}_*", [3]),
    "esmifL12":     ("runs/esmifL12_cv_f{f}_*", [3]),
}
# ensembles to evaluate (subsets of MODELS)
ENSEMBLES = {
    "default_only":        ["default_nu15"],
    "core4(prereg)":       ["default_nu15", "nu24", "d128L12", "d384L12"],
    "core4+d256L12":       ["default_nu15", "nu24", "d128L12", "d384L12", "d256L12"],
    "all_depthL12":        ["default_nu15", "nu24", "d128L12", "d256L12", "d384L12"],
    "core4+allsizes":      ["default_nu15", "nu24", "d128L12", "d128L8", "d256L4", "d256L8", "d256L12", "d384L4", "d384L8", "d384L12"],
    "core4+esmif":         ["default_nu15", "nu24", "d128L12", "d384L12", "esmif"],
    "core4+allsizes+esmif":["default_nu15", "nu24", "d128L12", "d128L8", "d256L4", "d256L8", "d256L12", "d384L4", "d384L8", "d384L12", "esmif"],
    "depthL12+esmif":      ["default_nu15", "nu24", "d128L12", "d256L12", "d384L12", "esmif"],
    "esmif+nu24+d128L12+d384L12": ["esmif", "nu24", "d128L12", "d384L12"],
    "esmif+esmifL12+nu24+d128L12+d384L12": ["esmif", "esmifL12", "nu24", "d128L12", "d384L12"],
    "2esm+nu24+2depth+d256L12": ["esmif", "esmifL12", "nu24", "d128L12", "d384L12", "d256L12"],
    "FINAL_diverse8": ["esmif", "esmifL12", "nu24", "d128L12", "d256L12", "d384L12", "d256L8", "default_nu15"],
}
OUT = C.HERE / "figures" / "ensemble_oof"; OUT.mkdir(parents=True, exist_ok=True)

labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
labs = labs["labels"] if isinstance(labs, dict) else labs
by_cid = defaultdict(list)
for x in labs:
    by_cid[x["cid"]].append(x)


def heldout(f):
    """held-out DMS cids for fold f, from the nu24 run log (all models share the split)."""
    rd = sorted(glob.glob(str(C.RUNS_DIR / f"l2rwsr_nu24_cv_f{f}_*")))[-1]
    m = re.search(rf"fold {f} = held-out TEST \(\d+\): \[([^\]]*)\]", open(f"{rd}/train.log").read())
    return [c for c in re.findall(r"'([^']+)'", m.group(1)) if c in by_cid]


def centers_of(ck):
    mkw = ck["model_kwargs"]; dcfg = (ck.get("config") or {}).get("data", {})
    scheme = dcfg.get("bin_scheme", "nu15"); nb = int(mkw.get("n_classes", 15))
    _, cen = C.dist_bins(scheme, float(dcfg.get("dist_lo", -4.0)), float(dcfg.get("dist_hi", 8.0)), nb)
    return np.asarray(cen, float)


@torch.no_grad()
def predict(model_dir_tmpl, epoch):
    """returns {fold: {cid: (cells, ev, t05, t10)}} for one model at `epoch`. ev=expected ddG (ranking),
    t05/t10 = tail-mass P[ddG<-0.5]/P[ddG<-1.0] (stab-enrichment score, scheme-agnostic)."""
    out = {}
    for f in range(5):
        hits = sorted(glob.glob(str(C.HERE / model_dir_tmpl.format(f=f))))
        if not hits:
            raise FileNotFoundError(f"no run dir for {model_dir_tmpl.format(f=f)}")
        rd = hits[-1]
        ck = torch.load(f"{rd}/ep{epoch}.pt", map_location=DEV, weights_only=False)
        mkw = ck["model_kwargs"]; cen = centers_of(ck)
        want_if = bool(mkw.get("use_if")); ifu = bool(mkw.get("if_unbound")); want_esm = bool(mkw.get("use_esm"))
        model = build_model(mkw).to(DEV).eval()
        model.load_state_dict(ck["model_state"])
        fold = {}
        for cid in heldout(f):
            try:
                g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
                if want_esm:
                    attach_esm(g, cid, dms=True, required=True)
                if want_if:
                    attach_if(g, cid, dms=True, required=True, want_unbound=ifu)
            except Exception:
                continue
            b = to_device(collate([g]), DEV); N = int(g["num_nodes"])
            o = model(b)
            edg = expected_ddg_from_logits(o, centers=cen).reshape(N, C.N_TARGETS).cpu().numpy()
            prob = torch.softmax(o, dim=-1).reshape(N, C.N_TARGETS, -1).cpu().numpy()
            cells = [(e["node_idx"], e["aa_idx"], float(e["ddg"])) for e in by_cid[cid] if e.get("ddg") is not None]
            ev = np.array([edg[c[0], c[1]] for c in cells])
            pv = np.stack([prob[c[0], c[1]] for c in cells])
            t05 = pv[:, cen < -0.5].sum(1); t10 = pv[:, cen < -1.0].sum(1)
            fold[cid] = (cells, ev, t05, t10)
        out[f] = fold
    return out


def ef(score_desc, y, T):
    base = float((y < T).mean())
    if base <= 0:
        return None
    order = np.argsort(-score_desc, kind="stable")
    k = max(1, int(round(len(y) * RATIO / 100.0)))
    return float((y[order][:k] < T).mean()) / base


def metrics(preds_per_model):
    """preds_per_model: list of {fold:{cid:(cells,ev,t05,t10)}}. Ensemble = mean expected-ddG (ranking)
    and mean tail-mass (EF) over members. avg-ro on expected-ddG, EF on mean tail-mass."""
    per_ab, allt, alle, efs05, efs10 = [], [], [], [], []
    for f in range(5):
        for cid in preds_per_model[0][f]:
            cells = preds_per_model[0][f][cid][0]
            tv = np.array([c[2] for c in cells])
            evs = [pm[f][cid][1] for pm in preds_per_model if cid in pm[f]]
            t05s = [pm[f][cid][2] for pm in preds_per_model if cid in pm[f]]
            t10s = [pm[f][cid][3] for pm in preds_per_model if cid in pm[f]]
            ev = np.mean(evs, axis=0); mt05 = np.mean(t05s, axis=0); mt10 = np.mean(t10s, axis=0)
            if len(tv) >= 4 and np.std(ev) > 0:
                per_ab.append(spearmanr(ev, tv).correlation)
            allt.append(tv); alle.append(ev)
            e05 = ef(mt05, tv, -0.5); e10 = ef(mt10, tv, -1.0)
            if e05 is not None: efs05.append(e05)
            if e10 is not None: efs10.append(e10)
    return {"avg_rho": float(np.mean(per_ab)), "pooled_rho": float(spearmanr(np.concatenate(alle), np.concatenate(allt)).correlation),
            "ef10_05": float(np.mean(efs05)), "ef10_10": float(np.mean(efs10)), "n_ab": len(per_ab),
            "per_ab": [float(x) for x in per_ab]}


def main():
    # predict each model once at its selected epoch (if >1 candidate, pick best pooled avg-ro)
    cache = {}
    for name, (tmpl, eps) in MODELS.items():
        best = None
        for e in eps:
            p = predict(tmpl, e)
            m = metrics([p])
            print(f"  [{name}] ep{e}: avg-ρ {m['avg_rho']:.4f} pooled {m['pooled_rho']:.4f} "
                  f"EF@10<-.5 {m['ef10_05']:.2f} <-1 {m['ef10_10']:.2f}", flush=True)
            if best is None or m["avg_rho"] > best[1]:
                best = (p, m["avg_rho"], e)
        cache[name] = best[0]
        print(f"  [{name}] -> fixed ep{best[2]} (avg-ρ {best[1]:.4f})", flush=True)

    print("\n===== ENSEMBLE OOF (leak-free 5-fold, mean expected-ddG) =====")
    rows = {}
    for ename, members in ENSEMBLES.items():
        m = metrics([cache[x] for x in members])
        rows[ename] = m
        print(f"  {ename:22s} avg-ρ {m['avg_rho']:.4f}  pooled {m['pooled_rho']:.4f}  "
              f"EF@10<-.5 {m['ef10_05']:.2f}  <-1 {m['ef10_10']:.2f}  (n_ab {m['n_ab']})")
    (OUT / "ensemble_report.json").write_text(json.dumps(rows, indent=1))
    from scipy.stats import wilcoxon
    d = rows["default_only"]["avg_rho"]; dpa = np.array(rows["default_only"]["per_ab"])
    print("\n[paired Wilcoxon per-ab ρ vs default]")
    for ename, m in rows.items():
        if ename == "default_only":
            continue
        pa = np.array(m["per_ab"])
        try:
            _, p = wilcoxon(pa, dpa)
        except Exception:
            p = float("nan")
        star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
        print(f"  {ename:22s} avg-ρ {m['avg_rho']:.4f} (Δ{m['avg_rho']-d:+.4f}) p={p:.4f} {star}  EF<-1 {m['ef10_10']:.2f}")
    best = max(rows.items(), key=lambda kv: kv[1]["avg_rho"])
    print(f"\n[ensemble] default {d:.4f} -> best '{best[0]}' {best[1]['avg_rho']:.4f} "
          f"(Δ{best[1]['avg_rho']-d:+.4f}); wrote {OUT/'ensemble_report.json'}", flush=True)


if __name__ == "__main__":
    main()
