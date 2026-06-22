#!/usr/bin/env python3
"""Predicted-structure DMS benchmark: build the canonical pred rows AND score esm_reg (OOF).

Structures = protenix top1 (ipae) predictions, baked into cache/pred_dms_graphs/<antibody>.pt
(interface ∪ DMS-scanned CDR residues, ESM2 attached). Each DMS mutation is mapped to a
predicted-structure node via VH/VL alignment + per-CDR offset (data_prep.dms_mapping), exactly
as tmp/pred_dms_scatter_expanded.py. We emit:
  bench/pred/rows.csv            cid(=antibody),node_idx,aa_idx,chain,label_seq,wt_aa,mt_aa,exp_ddg,exp_status
  bench/pred/per_model/esm_reg.csv   cid,node_idx,aa_idx,ddg,leak,ckpt   (esm_reg OOF: each
        antibody scored by the 5-fold-CV model that held its antigen cluster out -- leak-free)
Also reports esm_reg inference wall-time (for the speed benchmark).

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    python -m bench.predict_esm_reg_pred
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

import config as C
from dataset import collate, to_device
from egnn import build_model
from eval_dms import load_dms_labels
from data_prep.dms_mapping import _aligner, best_chain_map, cdr_offsets, read_wt_vh_vl
from train import group_kfold_by_cluster

PRED_DMS = C.CACHE_DIR / "pred_dms_graphs"


def fold_of_cid(n_folds=5):
    split = json.loads(C.SPLIT_JSON.read_text()); by = load_dms_labels()
    labeled = [c for c in split["val"] if by.get(c)]
    dms_ag = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())
    return group_kfold_by_cluster({c: dms_ag.get(c, f"local:{c}") for c in labeled}, n_folds)


def latest_ckpt(prefix, k):
    g = sorted(glob.glob(str(C.RUNS_DIR / f"{prefix}_f{k}_2026*/best.pt")))
    return g[-1] if g else None


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="esm_reg_cv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    aligner = _aligner()
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    ab2cid = C.dms_antibody_cids()
    fcid = fold_of_cid()
    models = {}

    def get_model(k):
        if k not in models:
            ck = torch.load(latest_ckpt(a.prefix, k), map_location=a.device, weights_only=False)
            m = build_model(ck["model_kwargs"]).to(a.device).eval()
            m.load_state_dict(ck["model_state"])
            models[k] = m
        return models[k]

    rows, preds = [], []
    infer_s, n_complex = 0.0, 0
    for gp in sorted(PRED_DMS.glob("*.pt")):
        ab = gp.stem
        cid = ab2cid.get(ab)
        if cid is None or cid not in fcid:
            continue
        g = torch.load(gp, map_location="cpu", weights_only=False)
        m = get_model(fcid[cid])
        b = to_device(collate([g]), a.device)
        if a.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = m(b)
        if a.device == "cuda":
            torch.cuda.synchronize()
        infer_s += time.perf_counter() - t0; n_complex += 1
        grid = out.reshape(out.shape[0], out.shape[1]).cpu()
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = g["node_aa"]
        chains = {c: tuple(v) for c, v in g["ab_chain_seqs"].items()}
        vh, vl = read_wt_vh_vl(ab)
        h_map = best_chain_map(aligner, vh, chains) if vh else None
        l_map = best_chain_map(aligner, vl, chains) if vl else None
        arows = df[df["antibody_dir"] == ab]
        offsets = cdr_offsets(arows, vh, vl)
        agg = defaultdict(lambda: {"rels": [], "nb": False})
        cellmeta = {}
        for _, r in arows.iterrows():
            ct = r["chain"]; dm = h_map if ct == "H" else l_map if ct == "L" else None
            if dm is None:
                continue
            _ch, _ls, qi2ls = dm
            try:
                qi = int(r["position"]) - 1 + offsets.get((ct, r["cdr"]), 0)
            except ValueError:
                continue
            qseq = vh if ct == "H" else vl
            if qi < 0 or qi >= len(qseq) or qseq[qi] != r["wt_aa"]:
                continue
            ls = qi2ls.get(qi)
            if ls is None:
                continue
            node = node_of.get((_ch, ls))
            if node is None or node_aa[node] != r["wt_aa"]:
                continue
            mt = r["mt_aa"]
            if C.aa_to_idx(mt) >= C.N_TARGETS or mt == r["wt_aa"]:
                continue
            key = (node, mt)
            cellmeta[key] = (_ch, int(ls), r["wt_aa"])
            if r["binding_status"] == "non_binding":
                agg[key]["nb"] = True
            elif r["binding_status"] == "measured" and r["relative_affinity"]:
                try:
                    agg[key]["rels"].append(float(r["relative_affinity"]))
                except ValueError:
                    pass
        for (node, mt), v in agg.items():
            aa = C.aa_to_idx(mt)
            _ch, _ls, wt = cellmeta[(node, mt)]
            rel = (sum(v["rels"]) / len(v["rels"])) if v["rels"] else None
            if rel is not None and rel > 0:
                exp, status = -C.RT * math.log(rel), "measured"
            elif v["nb"]:
                exp, status = float("nan"), "non_binding"
            else:
                exp, status = float("nan"), "no_rel"
            rows.append({"cid": ab, "node_idx": node, "aa_idx": aa, "chain": _ch,
                         "label_seq": _ls, "wt_aa": wt, "mt_aa": mt,
                         "exp_ddg": exp, "exp_status": status})
            preds.append({"cid": ab, "node_idx": node, "aa_idx": aa,
                          "ddg": float(grid[node, aa]), "leak": False,
                          "ckpt": f"esm_reg_cv_f{fcid[cid]}_oof"})
        print(f"[pred] {ab:24s} fold{fcid[cid]} nodes={g['num_nodes']:3d} "
              f"mapped={sum(1 for r in rows if r['cid']==ab)}", flush=True)

    Path("bench/pred/per_model").mkdir(parents=True, exist_ok=True)
    rdf = pd.DataFrame(rows); rdf.to_csv("bench/pred/rows.csv", index=False)
    pdf = pd.DataFrame(preds); pdf.to_csv("bench/pred/per_model/esm_reg.csv", index=False)
    meas = rdf[rdf.exp_status == "measured"]
    print(f"[pred] rows: {len(rdf)} ({len(meas)} measured), {rdf.cid.nunique()} antibodies")
    from scipy.stats import spearmanr, pearsonr
    m = rdf.merge(pdf, on=["cid", "node_idx", "aa_idx"])
    mm = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[pred] esm_reg OOF pooled n={len(mm)}: "
          f"Spearman={spearmanr(mm.ddg, mm.exp_ddg).correlation:+.3f} "
          f"Pearson={pearsonr(mm.ddg, mm.exp_ddg)[0]:+.3f}")
    print(f"[speed] esm_reg: {n_complex} complexes, {infer_s*1000:.1f} ms total fwd, "
          f"{infer_s*1000/n_complex:.2f} ms/complex (GPU forward only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
