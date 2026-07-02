#!/usr/bin/env python3
"""FoldX-predicted ddG vs DMS experimental ddG, per antibody (no model involved).

For every DMS point mutation we look up the FoldX saturation ddG of the SAME
mutation on the SAME mapped structure node, keyed (cid, chain, label_seq, mut_aa)
-- exactly the join prepare_graphs.py uses to build training labels. The y value
is the DMS experimental ddG = -RT ln(relative_affinity). Per-antibody subplots are
laid out sorted by (antigen target, antibody), over antibodies that have >=1 finite
DMS ddG. Antibodies whose mapped structure has no FoldX prediction get an EMPTY subplot.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=16G python foldx_vs_dms.py \
      --plot figures/foldx_vs_dms_per_antibody.png
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

import config as C


def dms_mutation_value(df):
    """(antibody, position, wt_aa, mt_aa) -> (mean_relative_affinity | None, non_binding).

    wt_aa is in the key on purpose: a DMS position number recurs across the H and L chains
    (and CDRs) for DIFFERENT residues, so (antibody, position, mt) alone is chain-BLIND and
    merges unrelated mutations. Measured ΔΔG ground truth now comes from reg_dms_truth()."""
    df = df[df["mt_aa"] != df["wt_aa"]]
    agg = defaultdict(lambda: {"rels": [], "nb": False})
    for _, r in df.iterrows():
        if not str(r["position"]).isdigit():
            continue
        key = (r["antibody_dir"], int(r["position"]), r["wt_aa"], r["mt_aa"])
        if r["binding_status"] == "non_binding":
            agg[key]["nb"] = True
        elif r["binding_status"] == "measured" and r["relative_affinity"]:
            try:
                agg[key]["rels"].append(float(r["relative_affinity"]))
            except ValueError:
                pass
    return {k: ((sum(v["rels"]) / len(v["rels"])) if v["rels"] else None, v["nb"])
            for k, v in agg.items()}


def reg_dms_truth():
    """(cid, chain, label_seq, mt_aa) -> measured DMS ΔΔG from the chain-aware, identity-
    verified reg labels (config.REG_DMS_LABELS_JSON). Authoritative; not chain-blind."""
    labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = labs["labels"] if isinstance(labs, dict) else labs
    return {(e["cid"], e["chain"], int(e["label_seq"]), e["mt_aa"]): float(e["ddg"])
            for e in labs}


def load_foldx_sat(cids: set) -> dict:
    """{cid: {(chain, label_seq): {aa_idx: ddG}}} restricted to the given cids."""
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
        out.setdefault(str(cid), {}).setdefault(
            (str(chain), int(ls)), {})[aa_i] = float(ddg)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default="figures/foldx_vs_dms_per_antibody.png")
    ap.add_argument("--plot-total", default=None,
                    help="also save a single POOLED scatter (all mutations) PNG here")
    ap.add_argument("--xlim", default=None, help="pooled scatter x-range 'lo,hi'")
    ap.add_argument("--ylim", default=None, help="pooled scatter y-range 'lo,hi'")
    a = ap.parse_args()

    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]
    reg = reg_dms_truth()              # authoritative measured ΔΔG (chain-aware, identity-verified)
    cids = {x["cid"] for x in labels}
    sat = load_foldx_sat(cids)
    print(f"[fx] DMS labels={len(labels)}  cids={len(cids)}  "
          f"cids with FoldX sat={len(sat)}")

    # node (chain,label_seq) per DMS graph node, per cid
    node_meta = {}
    for cid in cids:
        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        node_meta[cid] = (list(g["node_chain"]), [int(x) for x in g["node_label_seq"]])

    # collect per-antibody pairs; track which abs have any finite DMS ddG (= appear
    # in the per-antibody correlation grid) vs which actually have a FoldX prediction.
    pairs = defaultdict(list)          # ab -> [(foldx_ddg, dms_ddg), ...]
    has_dms = defaultdict(bool)        # ab -> has >=1 finite DMS ddG (graph order set)
    n_no_fx_cid = n_no_fx_node = 0
    for e in labels:
        ab, cid, ni = e["antibody"], e["cid"], e["node_idx"]
        mt = e.get("mt_aa", "A")
        aa = e.get("aa_idx", C.aa_to_idx(mt))
        dms_ddg = reg.get((cid, e["chain"], int(e["label_seq"]), mt))  # chain-aware measured ΔΔG
        if dms_ddg is None:
            continue                                       # need finite DMS ddG
        has_dms[ab] = True
        chains, lseqs = node_meta[cid]
        fx = sat.get(cid, {}).get((chains[ni], lseqs[ni]), {}).get(aa)
        if fx is None:
            if cid not in sat:
                n_no_fx_cid += 1
            else:
                n_no_fx_node += 1
            continue
        pairs[ab].append((fx, dms_ddg))

    # antibody order identical to the per-antibody correlation grid
    abs_sorted = sorted(has_dms, key=lambda ab: (C.DMS_TARGET.get(ab, "?"), ab))
    matched = sum(len(v) for v in pairs.values())
    print(f"[fx] antibodies (with DMS ddG)={len(abs_sorted)}  "
          f"FoldX-matched mutations={matched}  "
          f"(missing: cid-not-in-FoldX={n_no_fx_cid}, node/mut-not-scanned={n_no_fx_node})")

    px = np.array([v[0] for ab in pairs for v in pairs[ab]])
    py = np.array([v[1] for ab in pairs for v in pairs[ab]])
    if len(px) >= 3:
        print(f"[fx] POOLED  n={len(px)}  Pearson r={pearsonr(px, py)[0]:+.3f}  "
              f"Spearman rho={spearmanr(px, py).correlation:+.3f}")
    for ab in abs_sorted:
        v = pairs.get(ab, [])
        if len(v) >= 4:
            x = np.array([t[0] for t in v]); y = np.array([t[1] for t in v])
            print(f"  {ab:24s} n={len(v):4d}  "
                  f"rho={spearmanr(x, y).correlation:+.3f}  r={pearsonr(x, y)[0]:+.3f}")
        else:
            print(f"  {ab:24s} n={len(v):4d}  (no FoldX prediction)"
                  if not v else f"  {ab:24s} n={len(v):4d}  (too few)")

    # --- plot: same grid/order as the per-antibody correlation grid --------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    ncol = 5
    nrow = math.ceil(len(abs_sorted) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.1 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for i, ab in enumerate(abs_sorted):
        ax = axes[i]
        v = pairs.get(ab, [])
        tgt = C.DMS_TARGET.get(ab, "?")
        name = ab.split("_", 1)[-1][:16]
        if not v:                                          # FoldX missing -> empty
            ax.set_title(f"{name} [{tgt}]\n(no FoldX) n=0", fontsize=8)
            ax.tick_params(labelsize=6)
            ax.axhline(0, color="gray", lw=0.5, ls="--")
            ax.axvline(0, color="gray", lw=0.5, ls="--")
            continue
        x = np.array([t[0] for t in v]); y = np.array([t[1] for t in v])
        ax.scatter(x, y, s=14, alpha=0.55, color="#b02b2b", edgecolor="none")
        if len(v) >= 4:
            sr = spearmanr(x, y).correlation
            pr = pearsonr(x, y)[0]
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, m * xs + b, "k-", lw=1.3)
            ax.set_title(f"{name} [{tgt}]\nrho={sr:+.2f} r={pr:+.2f} n={len(v)}",
                         fontsize=8)
        else:
            ax.set_title(f"{name} [{tgt}] n={len(v)}", fontsize=8)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.axvline(0, color="gray", lw=0.5, ls="--")
        ax.tick_params(labelsize=6)
    for j in range(len(abs_sorted), len(axes)):
        axes[j].axis("off")
    sub = (f"pooled Pearson r={pearsonr(px, py)[0]:+.3f}, "
           f"Spearman rho={spearmanr(px, py).correlation:+.3f}" if len(px) >= 3 else "")
    fig.suptitle("Per-antibody: FoldX-predicted ddG vs DMS experimental ddG   |   " + sub,
                 fontsize=11)
    fig.supxlabel("FoldX predicted ddG  [kcal/mol]")
    fig.supylabel("DMS experimental ddG = -RT ln(rel. affinity)  [kcal/mol]")
    fig.tight_layout(rect=[0.01, 0.01, 1, 0.97])
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=140)
    print(f"[fx] saved per-antibody grid ({len(abs_sorted)} subplots) -> {a.plot}")

    # --- pooled single scatter (all mutations), coloured by antigen target ----------
    if a.plot_total and len(px) >= 3:
        flat = [(ab, fx, dms) for ab in pairs for (fx, dms) in pairs[ab]]
        tgts = sorted({C.DMS_TARGET.get(ab, "?") for ab, _, _ in flat})
        cmap = plt.cm.get_cmap("tab20", len(tgts))
        tcol = {t: cmap(i) for i, t in enumerate(tgts)}
        pr, pp = pearsonr(px, py); sr, sp = spearmanr(px, py)
        fig2, ax = plt.subplots(figsize=(7.5, 6.5))
        for t in tgts:
            xs = [fx for ab, fx, _ in flat if C.DMS_TARGET.get(ab, "?") == t]
            ys = [dms for ab, _, dms in flat if C.DMS_TARGET.get(ab, "?") == t]
            ax.scatter(xs, ys, s=16, alpha=0.5, color=tcol[t], edgecolor="none",
                       label=f"{t} (n={len(xs)})")
        m, b = np.polyfit(px, py, 1)
        gx = np.linspace(px.min(), px.max(), 100)
        ax.plot(gx, m * gx + b, "k-", lw=2,
                label=f"fit: Pearson r={pr:+.3f} (p={pp:.1e})\nSpearman rho={sr:+.3f}")
        ax.axhline(0, color="gray", lw=0.6, ls="--"); ax.axvline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("FoldX predicted ddG  [kcal/mol]")
        ax.set_ylabel("DMS experimental ddG = -RT ln(rel. affinity)  [kcal/mol]")
        title = f"All DMS mutations (n={len(px)}): FoldX ddG vs DMS ddG"
        if a.xlim:
            ax.set_xlim(*[float(x) for x in a.xlim.split(",")])
        if a.ylim:
            ax.set_ylim(*[float(x) for x in a.ylim.split(",")])
        if a.xlim or a.ylim:
            title += "  (zoom; fit/stats from full data)"
        ax.set_title(title)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
        fig2.tight_layout()
        Path(a.plot_total).parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(a.plot_total, dpi=150, bbox_inches="tight")
        print(f"[fx] saved pooled scatter -> {a.plot_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
