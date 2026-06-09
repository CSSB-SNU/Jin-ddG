#!/usr/bin/env python3
"""ddG confusion matrix on the DMS evaluation set: FoldX-predicted ddG vs DMS
experimental ddG, both categorized with the project's FIXED 3-class thresholds
(NOT tertiles):
    ddG < -0.85  -> -1  stabilizing
    [-0.85, 0.85)->  0  neutral
    ddG >= 0.85  -> +1  destabilizing

Per-mutation join is identical to foldx_vs_dms.py: each DMS point mutation -> the
FoldX saturation ddG of the SAME mutation on the SAME mapped structure node
(cid, chain, label_seq, mut_aa). DMS ddG = -RT ln(relative_affinity).

  srun -p h100 --qos=cssb_h100 -c 4 --mem=16G \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u foldx_dms_ddg_confusion.py --out figures/foldx_dms_ddg_confusion.png
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import config as C

LO, HI = C.DDG_LO, C.DDG_HI       # -0.85, 0.85


def cls(ddg: float) -> int:
    """-1 stabilizing / 0 neutral / +1 destabilizing (fixed thresholds)."""
    if ddg < LO:
        return -1
    if ddg >= HI:
        return 1
    return 0


def dms_mutation_value(df):
    df = df[df["mt_aa"] != df["wt_aa"]]
    agg = defaultdict(lambda: {"rels": [], "nb": False})
    for _, r in df.iterrows():
        if not str(r["position"]).isdigit():
            continue
        key = (r["antibody_dir"], int(r["position"]), r["mt_aa"])
        if r["binding_status"] == "non_binding":
            agg[key]["nb"] = True
        elif r["binding_status"] == "measured" and r["relative_affinity"]:
            try:
                agg[key]["rels"].append(float(r["relative_affinity"]))
            except ValueError:
                pass
    return {k: ((sum(v["rels"]) / len(v["rels"])) if v["rels"] else None, v["nb"])
            for k, v in agg.items()}


def load_foldx_sat(cids: set) -> dict:
    df = pd.read_csv(C.DDG_SAT_TSV, sep="\t",
                     usecols=["complex_id", "chain", "label_seq", "mut_aa", "ddG"])
    df = df[df["complex_id"].astype(str).isin(cids)]
    df["ddG"] = pd.to_numeric(df["ddG"], errors="coerce")
    df = df.dropna(subset=["ddG"])
    out: dict = {}
    for cid, chain, ls, mt, ddg in zip(df["complex_id"], df["chain"],
                                       df["label_seq"], df["mut_aa"], df["ddG"]):
        aa_i = C.aa_to_idx(str(mt))
        if aa_i >= C.N_TARGETS:
            continue
        out.setdefault(str(cid), {}).setdefault((str(chain), int(ls)), {})[aa_i] = float(ddg)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/foldx_dms_ddg_confusion.png")
    a = ap.parse_args()

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    avals = dms_mutation_value(pd.read_csv(C.DMS_CSV, dtype=str).fillna(""))
    cids = {x["cid"] for x in labels}
    sat = load_foldx_sat(cids)

    node_meta = {}
    for cid in cids:
        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        node_meta[cid] = (list(g["node_chain"]), [int(x) for x in g["node_label_seq"]])

    fx_v, dms_v = [], []
    for e in labels:
        ab, cid, ni = e["antibody"], e["cid"], e["node_idx"]
        mt = e.get("mt_aa", "A")
        aa = e.get("aa_idx", C.aa_to_idx(mt))
        rel, nb = avals.get((ab, e["position"], mt), (None, False))
        if rel is None or rel <= 0:
            continue
        chains, lseqs = node_meta[cid]
        fx = sat.get(cid, {}).get((chains[ni], lseqs[ni]), {}).get(aa)
        if fx is None:
            continue
        fx_v.append(fx)
        dms_v.append(-C.RT * math.log(rel))
    fx_v = np.array(fx_v); dms_v = np.array(dms_v)
    n = len(fx_v)
    print(f"[dms-cm] FoldX-matched DMS mutations: {n}", flush=True)

    fx_c = np.array([cls(v) for v in fx_v])
    dms_c = np.array([cls(v) for v in dms_v])
    idx = {-1: 0, 0: 1, 1: 2}
    cm = np.zeros((3, 3), int)
    for t, p in zip(dms_c, fx_c):
        cm[idx[t], idx[p]] += 1
    diag = int(np.trace(cm))
    rho = spearmanr(fx_v, dms_v).correlation
    print(f"[dms-cm] DMS class counts (-1/0/+1): {[int((dms_c==k).sum()) for k in (-1,0,1)]}", flush=True)
    print(f"[dms-cm] FoldX class counts (-1/0/+1): {[int((fx_c==k).sum()) for k in (-1,0,1)]}", flush=True)
    print(f"[dms-cm] matrix (rows=DMS, cols=FoldX):\n{cm}", flush=True)
    print(f"[dms-cm] exact agreement: {diag}/{n} = {diag/n:.3f}", flush=True)
    print(f"[dms-cm] Spearman(FoldX ddG, DMS ddG) = {rho:+.3f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    tick = ["-1\nstabilizing", "0\nneutral", "+1\ndestabilizing"]
    for ax, mat, title, fmt in (
        (axes[0], cm, "counts", "d"),
        (axes[1], cm / np.maximum(cm.sum(1, keepdims=True), 1), "row-normalized (recall)", ".2f"),
    ):
        im = ax.imshow(mat, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if v >= mat.max() * 0.6 else "black", fontsize=12)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(tick)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(tick)
        ax.set_xlabel("FoldX ddG class"); ax.set_ylabel("DMS experimental ddG class")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"FoldX vs DMS ddG — fixed 3-class confusion (thresholds ±0.85 kcal/mol, n={n})\n"
                 f"exact agreement={diag/n:.3f}, Spearman={rho:+.3f}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[dms-cm] saved -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
