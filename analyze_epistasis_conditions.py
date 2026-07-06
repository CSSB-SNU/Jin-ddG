#!/usr/bin/env python3
"""When does epistasis happen? — condition the EXPERIMENTAL pairwise epistasis effect on
structural / chemical properties of the two mutated residues, for DMS_multi & Adali_landscape.

Unit = a clean DOUBLE mutant (n_mut==2) where BOTH constituent single mutations have a measured
       (binder) experimental ΔΔG — the classic double-mutant cycle. Pairwise conditions (distance,
       H-bond, pi-pi) are only well-defined for a residue PAIR, so higher-order variants are excluded.

Epistasis effect (signed):
    eps = ΔΔG_double(observed)  −  [ΔΔG_i + ΔΔG_j]  (sum of the two experimental single ΔΔG)
  ΔΔG sign: POSITIVE = destabilizing (weaker binding).  Hence
    eps > 0  -> observed binding WEAKER than additive  (synergistic destabilization / diminishing-returns)
    eps < 0  -> observed binding STRONGER than additive (cooperative / super-additive stabilization)

Single ΔΔG source:
  DMS_multi antibodies (Trastuzumab / Pertuzumab / Avelumab): dms_labels_reg.json (DMS single scan).
  Adalimumab landscape: the landscape's OWN single mutants (n_mut==1 binders) — it's a combinatorial
                        library over a fixed set of singles, so its doubles decompose exactly.

Conditions compared (signed eps):
  (1) residue-residue distance   — min heavy-atom distance (+ CA-CA), from the WT complex PDB
  (2) hydrogen bond              — any N/O(i)–N/O(j) heavy-atom pair <= 3.5 A in the WT structure
  (3) pi-pi interaction          — both WT residues aromatic (F/Y/W/H) & ring-centroid <= 6.0 A
  (4) substitution type          — charge / aromatic / proline / large-volume altering (per pair)

Structure = the WT complex (only WT geometry is available), so features describe the PRE-EXISTING
context of the two positions. Outputs -> figures/epi_condition/ (+ epi_condition_summary.json).

  srun -p cpu -c 4 --mem=16G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u analyze_epistasis_conditions.py
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/psh/MetaLearning")
import config as C

from Bio.PDB import PDBParser
from Bio.Align import substitution_matrices
from scipy.stats import spearmanr, mannwhitneyu

LABELS = C.CACHE_DIR / "epistasis_labels.json"
OUTDIR = C.HERE / "figures" / "epi_condition"
BLOSUM = substitution_matrices.load("BLOSUM62")

# dataset grouping of the pooled epistasis_labels.json sources
DMS_MULTI_SRC = {"multi"}
ADALI_SRC = {"adali_landscape"}

# --- amino-acid property tables -------------------------------------------------------------
CHARGE = {"D": -1, "E": -1, "K": +1, "R": +1, "H": +1}            # approx net charge at pH 7
AROMATIC = set("FYWH")
KD_HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
            "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
            "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
          "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
          "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
# aromatic ring atoms per residue (6-membered where present; imidazole for His)
RING_ATOMS = {
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
}


def charge(aa):
    return CHARGE.get(aa, 0)


# --- graph / structure loaders --------------------------------------------------------------
@lru_cache(maxsize=None)
def _graph(cid):
    return torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)


@lru_cache(maxsize=None)
def _pdb_residues(cid):
    """(chain,label_seq)->Bio.PDB residue for the WT complex PDB (label_seq numbering)."""
    st = PDBParser(QUIET=True).get_structure(cid, str(C.complex_pdb_path(cid)))
    rmap = {}
    for ch in st[0]:
        for res in ch:
            if res.id[0] == " ":
                rmap[(ch.id, res.id[1])] = res
    return rmap


def _node_residue(cid, node_idx):
    g = _graph(cid)
    key = (g["node_chain"][node_idx], int(g["node_label_seq"][node_idx]))
    return _pdb_residues(cid).get(key)


def _heavy_atoms(res, kinds=None):
    """list of (name, coord) heavy atoms; kinds filters element (e.g. {'N','O'})."""
    out = []
    for a in res:
        el = a.element if a.element else a.name[0]
        if el == "H":
            continue
        if kinds is None or el in kinds:
            out.append((a.name, np.asarray(a.coord, float)))
    return out


def pair_features(cid, node_i, node_j):
    """Structural features of the WT residue pair (i,j). None if either residue missing."""
    ri, rj = _node_residue(cid, node_i), _node_residue(cid, node_j)
    if ri is None or rj is None:
        return None
    ai = _heavy_atoms(ri); aj = _heavy_atoms(rj)
    if not ai or not aj:
        return None
    Xi = np.array([c for _, c in ai]); Xj = np.array([c for _, c in aj])
    dmat = np.linalg.norm(Xi[:, None, :] - Xj[None, :, :], axis=-1)
    d_min = float(dmat.min())
    # CA-CA and CB-CB (CB falls back to CA for Gly / missing) -> position proximity for a
    # MUTANT-introduced interaction (mutant side chains are not modelled; CB anchors the position).
    ni_a = dict(ai); nj_a = dict(aj)
    ci = ni_a.get("CA"); cj = nj_a.get("CA")
    d_ca = float(np.linalg.norm(ci - cj)) if ci is not None and cj is not None else np.nan
    bi = ni_a.get("CB", ci); bj = nj_a.get("CB", cj)
    d_cb = float(np.linalg.norm(bi - bj)) if bi is not None and bj is not None else d_ca

    # H-bond: any N/O(i)-N/O(j) <= 3.5 A (heavy-atom donor/acceptor proxy). Also a side-chain-
    # involving flag (>=1 atom is NOT a backbone N or O).
    noi = _heavy_atoms(ri, {"N", "O"}); noj = _heavy_atoms(rj, {"N", "O"})
    hbond = False; hbond_sc = False; d_no = np.nan
    if noi and noj:
        Ni = np.array([c for _, c in noi]); Nj = np.array([c for _, c in noj])
        nm = np.linalg.norm(Ni[:, None, :] - Nj[None, :, :], axis=-1)
        d_no = float(nm.min())
        hb = np.argwhere(nm <= 3.5)
        hbond = len(hb) > 0
        for a, b in hb:
            na = noi[a][0]; nb = noj[b][0]
            if na not in ("N", "O") or nb not in ("N", "O"):   # backbone atoms are exactly 'N'/'O'
                hbond_sc = True
                break

    def ring(res):
        """ring centroid + normal (SVD) for an aromatic residue; (None,None) otherwise."""
        if res.resname not in RING_ATOMS:
            return None, None
        cs = [np.asarray(res[n].coord, float) for n in RING_ATOMS[res.resname] if n in res]
        if len(cs) < 3:
            return None, None
        cs = np.array(cs); cen = cs.mean(0)
        _, _, vt = np.linalg.svd(cs - cen)               # ring normal = smallest singular vector
        return cen, vt[2]

    # pi-pi: both aromatic (F/Y/W/H) & ring-centroid distance <= 6.0 A
    pipi = False; ring_d = np.nan; ring_ang = np.nan
    both_aromatic = ri.resname in RING_ATOMS and rj.resname in RING_ATOMS
    if both_aromatic:
        cen_i, nrm_i = ring(ri); cen_j, nrm_j = ring(rj)
        if cen_i is not None and cen_j is not None:
            ring_d = float(np.linalg.norm(cen_i - cen_j))
            cosang = abs(float(np.dot(nrm_i, nrm_j)))
            ring_ang = float(np.degrees(np.arccos(min(1.0, cosang))))
            pipi = ring_d <= 6.0

    # pi-cation: aromatic ring (F/Y/W) face + cationic group (Lys-NZ / Arg-NE,NH1,NH2) <= 6.0 A.
    # Cation N-atom nearest the ring centroid; flag if within 6 A (classic pi-cation range 3-6 A).
    AROM3 = ("PHE", "TYR", "TRP"); CATION_N = {"LYS": ["NZ"], "ARG": ["NE", "NH1", "NH2"]}
    picat = False; picat_d = np.nan
    arom_cat_pair = ((ri.resname in AROM3 and rj.resname in CATION_N) or
                     (rj.resname in AROM3 and ri.resname in CATION_N))
    for a_res, c_res in [(ri, rj), (rj, ri)]:
        if a_res.resname in AROM3 and c_res.resname in CATION_N:
            cen, _ = ring(a_res)
            if cen is None:
                continue
            dcs = [float(np.linalg.norm(np.asarray(c_res[n].coord, float) - cen))
                   for n in CATION_N[c_res.resname] if n in c_res]
            if dcs:
                dd = min(dcs)
                picat_d = dd if not np.isfinite(picat_d) else min(picat_d, dd)
                if dd <= 6.0:
                    picat = True

    return dict(d_min=d_min, d_ca=d_ca, d_cb=d_cb, d_no=d_no, hbond=hbond, hbond_sc=hbond_sc,
                pipi=pipi, ring_d=ring_d, ring_ang=ring_ang, both_aromatic=both_aromatic,
                picat=picat, picat_d=picat_d, arom_cat_pair=arom_cat_pair)


def sub_flags(muts):
    """Pair-level substitution-type indicators from the two (wt,mt) single mutations."""
    aas = [(C.AA_ORDER[m["wt_idx"]], m["mt_aa"]) for m in muts]
    charge_alt = sum(1 for wt, mt in aas if charge(wt) != charge(mt))
    arom_alt = sum(1 for wt, mt in aas if (wt in AROMATIC) != (mt in AROMATIC))
    pro = sum(1 for wt, mt in aas if "P" in (wt, mt))
    gly = sum(1 for wt, mt in aas if "G" in (wt, mt))
    dvol = [abs(VOLUME[mt] - VOLUME[wt]) for wt, mt in aas]
    dhyd = [abs(KD_HYDRO[mt] - KD_HYDRO[wt]) for wt, mt in aas]
    blos = 0
    for wt, mt in aas:
        try:
            blos += int(BLOSUM[wt, mt])
        except Exception:
            pass
    return dict(charge_alt=charge_alt, arom_alt=arom_alt, pro=pro, gly=gly,
                max_dvol=max(dvol), sum_dvol=sum(dvol), max_dhyd=max(dhyd),
                blosum_sum=blos, big_vol=int(max(dvol) > 60.0))


# --- build the clean-double record set ------------------------------------------------------
def build_records():
    data = json.loads(LABELS.read_text())["train_val"]

    # DMS single binders from reg.json
    reg = json.loads(C.REG_DMS_LABELS_JSON.read_text())["labels"]
    dms_binder = {(r["cid"], int(r["node_idx"]), int(r["aa_idx"])): float(r["ddg"]) for r in reg}

    # Adali singles: from the landscape's own n_mut==1 binders (keyed by node,aa; single cid)
    adali_binder = {}
    for v in data:
        if v.get("src") in ADALI_SRC and v["n_mut"] == 1 and v["binding"] == 1:
            m = v["muts"][0]
            adali_binder[(v["cid"], int(m["node_idx"]), int(m["aa_idx"]))] = float(v["ddg_exp"])

    recs = []
    skip = defaultdict(int)
    for v in data:
        if v.get("src") not in (DMS_MULTI_SRC | ADALI_SRC):
            continue
        if v["n_mut"] != 2 or v["binding"] != 1:
            skip["not_clean_double"] += 1
            continue
        cid = v["cid"]; muts = v["muts"]
        ds = "Adali" if v.get("src") in ADALI_SRC else "DMS_multi"
        book = adali_binder if ds == "Adali" else dms_binder
        keys = [(cid, int(m["node_idx"]), int(m["aa_idx"])) for m in muts]
        if any(k not in book for k in keys):        # need BOTH singles measured as binders
            skip["single_unmeasured"] += 1
            continue
        add = float(book[keys[0]] + book[keys[1]])
        eps = float(v["ddg_exp"]) - add
        feats = pair_features(cid, int(muts[0]["node_idx"]), int(muts[1]["node_idx"]))
        if feats is None:
            skip["no_struct"] += 1
            continue
        rec = dict(ab=v["ab"], cid=cid, dataset=ds, eps=eps, obs=float(v["ddg_exp"]), add=add)
        rec.update(feats)
        rec.update(sub_flags(muts))
        # MUTANT-INTRODUCED π interactions: the two mutant AAs could form a NEW π–π / π–cation if
        # the positions are close (CB-CB ≤ 8 Å; mutant rotamers unmodelled so CB anchors position).
        mt_i, mt_j = muts[0]["mt_aa"], muts[1]["mt_aa"]
        arom = set("FYWH"); cat = set("KR")
        prox = feats["d_cb"] if np.isfinite(feats["d_cb"]) else feats["d_ca"]
        close_pos = np.isfinite(prox) and prox <= 8.0
        rec["mt_arom_pair"] = int(mt_i in arom and mt_j in arom)
        rec["mt_aromcat_pair"] = int((mt_i in arom and mt_j in cat) or (mt_j in arom and mt_i in cat))
        rec["mt_pipi_cand"] = int(rec["mt_arom_pair"] and close_pos)
        rec["mt_pication_cand"] = int(rec["mt_aromcat_pair"] and close_pos)
        recs.append(rec)
    return recs, dict(skip)


# --- plotting helpers -----------------------------------------------------------------------
DS_COLOR = {"DMS_multi": "#1f77b4", "Adali": "#d62728"}


def _mean_sem(x):
    x = np.asarray(x, float)
    n = len(x)
    return (float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0, n)


def group_bars(ax, groups, title, ylab="epistasis effect  eps (kcal/mol)"):
    """groups = list of (label, values-array). Draws mean+/-sem bars with n annotations."""
    labels, means, sems, ns = [], [], [], []
    for lab, vals in groups:
        m, s, n = _mean_sem(vals)
        labels.append(lab); means.append(m); sems.append(s); ns.append(n)
    xs = np.arange(len(labels))
    cols = ["#4c78a8" if m <= 0 else "#e45756" for m in means]
    ax.bar(xs, means, yerr=sems, color=cols, alpha=0.85, capsize=3, edgecolor="k", lw=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    for x, m, n in zip(xs, means, ns):
        ax.annotate(f"n={n}\n{m:+.2f}", (x, m), textcoords="offset points",
                    xytext=(0, 6 if m >= 0 else -16), ha="center", fontsize=7)
    ax.set_ylabel(ylab, fontsize=9); ax.set_title(title, fontsize=10)


def _scatter_trend(ax, x, eps, ds, edges, xlab, title, log_bins=False):
    """eps-vs-x scatter (colored by dataset) + pooled binned mean±sem + Spearman ρ."""
    fin = np.isfinite(x)
    for d in ["DMS_multi", "Adali"]:
        m = (ds == d) & fin
        if m.any():
            ax.scatter(x[m], eps[m], s=15, alpha=0.45, color=DS_COLOR[d], label=f"{d} (n={int(m.sum())})")
    cents, bmean, bsem = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (x >= lo) & (x < hi) & fin
        if mask.sum() >= 4:
            mu, se, _ = _mean_sem(eps[mask])
            cents.append((lo + hi) / 2 if hi < 1e3 else lo + 1.5); bmean.append(mu); bsem.append(se)
    ax.errorbar(cents, bmean, yerr=bsem, color="k", marker="o", lw=2, capsize=4,
                label="pooled binned mean±sem", zorder=5)
    ax.axhline(0, color="grey", lw=0.8)
    rho = spearmanr(x[fin], eps[fin]).correlation
    ax.set_xlabel(xlab); ax.set_ylabel("epistasis effect  eps (kcal/mol)")
    ax.set_title(f"{title}   Spearman ρ={rho:+.3f}", fontsize=10)
    ax.legend(fontsize=8)
    return float(rho)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    recs, skip = build_records()
    print(f"[epi-cond] clean doubles = {len(recs)}   skipped={skip}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def col(k, dtype=float):
        return np.array([r[k] for r in recs], dtype)

    eps = col("eps"); add = col("add"); obs = col("obs")
    dmin = col("d_min"); dca = col("d_ca")
    ds = col("dataset", object)
    hb = col("hbond", bool); pp = col("pipi", bool)
    picat = col("picat", bool); arom_cat = col("arom_cat_pair", bool)
    both_arom = col("both_aromatic", bool)
    charge_alt = col("charge_alt"); arom_alt = col("arom_alt")
    pro = col("pro"); big_vol = col("big_vol"); blos = col("blosum_sum")
    DSETS = ["DMS_multi", "Adali"]

    summary = {"n_doubles": len(recs), "skipped": skip, "sign_convention":
               "eps = ΔΔG_double(obs) - (ΔΔG_i + ΔΔG_j) ; +ΔΔG = destabilizing (weaker binding). "
               "eps>0 => observed LESS stable than additive (sub-additive / diminishing-returns); "
               "eps<0 => observed MORE stable than additive (cooperative / super-additive)."}
    summary["global"] = {"eps_mean_sem_n": _mean_sem(eps),
                         "frac_positive": float((eps > 0).mean()),
                         "frac_negative": float((eps < 0).mean())}
    for d in DSETS:
        m = ds == d
        summary["global"][d] = {"eps": _mean_sem(eps[m]), "frac_pos": float((eps[m] > 0).mean())}
        print(f"  {d:10s} n={int(m.sum()):4d}  eps={np.mean(eps[m]):+.3f}  frac(eps>0)={np.mean(eps[m]>0):.2f}",
              flush=True)

    # ===== (0) GLOBAL / NON-SPECIFIC EPISTASIS =============================================
    # The dominant "when": epistasis tracks the ADDITIVE magnitude A (diminishing returns),
    # largely independent of the specific structural pair. obs-vs-A compression + eps-vs-A trend.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    lims = [min(add.min(), obs.min()), max(add.max(), obs.max())]
    for d in DSETS:
        m = ds == d
        axes[0].scatter(add[m], obs[m], s=16, alpha=0.45, color=DS_COLOR[d], label=f"{d} (n={int(m.sum())})")
    axes[0].plot(lims, lims, "k--", lw=1, alpha=0.6, label="additive (y=x)")
    axes[0].set_xlabel("additive prediction  A = ΔΔG_i + ΔΔG_j  (kcal/mol)")
    axes[0].set_ylabel("observed double ΔΔG  (kcal/mol)")
    axes[0].set_title("observed vs additive  (points below y=x = more stable than additive)", fontsize=10)
    axes[0].legend(fontsize=8)
    edges = np.quantile(add, np.linspace(0, 1, 9)); edges = np.unique(edges)
    rho_a = _scatter_trend(axes[1], add, eps, ds, edges,
                           "additive prediction  A (kcal/mol)", "eps vs additive magnitude A")
    fig.suptitle("Global (non-specific) epistasis: eps tracks the total additive effect A\n"
                 "eps>0: weaker than additive · eps<0: stronger (more stable) than additive", fontsize=11)
    fig.tight_layout(); fig.savefig(OUTDIR / "0_global_epistasis.png", dpi=140); plt.close(fig)
    summary["spearman_eps_vs_additive_A"] = rho_a
    summary["spearman_eps_vs_absA"] = float(spearmanr(np.abs(add), eps).correlation)

    # ===== (1) DISTANCE (pooled + per-dataset facets) ======================================
    dist_edges = np.array([0, 4, 6, 8, 10, 12, 16, 1e4])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True)
    summary["distance"] = {}
    r = _scatter_trend(axes[0], dmin, eps, ds, dist_edges,
                       "min heavy-atom distance (Å)", "POOLED: eps vs min-atom distance")
    summary["distance"]["pooled_spearman_dmin"] = r
    summary["distance"]["pooled_spearman_dca"] = float(spearmanr(dca[np.isfinite(dca)], eps[np.isfinite(dca)]).correlation)
    for ax, d in zip(axes[1:], DSETS):
        m = ds == d
        rr = _scatter_trend(ax, dmin[m], eps[m], ds[m], dist_edges,
                            "min heavy-atom distance (Å)", f"{d}: eps vs min-atom distance")
        summary["distance"][f"{d}_spearman_dmin"] = rr
    fig.suptitle("Epistasis effect vs residue–residue distance (clean double mutants)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUTDIR / "1_distance_vs_epistasis.png", dpi=140); plt.close(fig)

    # ===== (2) H-BOND ======================================================================
    close = dmin <= 6.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    g = [("pooled\nno-HB", eps[~hb]), ("pooled\nH-bond", eps[hb])]
    for d in DSETS:
        m = ds == d
        g += [(f"{d}\nno-HB", eps[m & ~hb]), (f"{d}\nH-bond", eps[m & hb])]
    group_bars(axes[0], [(l, v) for l, v in g if len(v) >= 3], "eps by WT H-bond (N/O–N/O ≤3.5Å)")
    gm = [("close·no-HB", eps[close & ~hb]), ("close·H-bond", eps[close & hb])]
    group_bars(axes[1], [(l, v) for l, v in gm if len(v) >= 3],
               "within CLOSE pairs (d_min≤6Å): H-bond net of proximity")
    fig.suptitle("Hydrogen bond vs epistasis effect", fontsize=11)
    fig.tight_layout(); fig.savefig(OUTDIR / "2_hbond_vs_epistasis.png", dpi=140); plt.close(fig)
    if hb.sum() >= 3 and (~hb).sum() >= 3:
        summary["hbond"] = {"eps_hbond": _mean_sem(eps[hb]), "eps_no_hbond": _mean_sem(eps[~hb]),
                            "n_hbond": int(hb.sum()),
                            "mannwhitney_p": float(mannwhitneyu(eps[hb], eps[~hb])[1])}

    # ===== (3) PI-PI  &  PI-CATION =========================================================
    # WT-based: interaction between the two ORIGINAL residues (near-absent in mutated pairs).
    # MT-based: the two MUTANT residues could form a NEW π–π / π–cation if positions are close.
    n_pipi = int(pp.sum()); n_picat = int(picat.sum())
    mt_pipi = col("mt_pipi_cand", bool); mt_pic = col("mt_pication_cand", bool)
    n_mtpipi = int(mt_pipi.sum()); n_mtpic = int(mt_pic.sum())
    print(f"  [π] WT both-aromatic={int(both_arom.sum())} WT π-π={n_pipi} WT arom+cat={int(arom_cat.sum())} "
          f"WT π-cat={n_picat} | MT arom-pair={int(col('mt_arom_pair',bool).sum())} MT π-π-cand={n_mtpipi} "
          f"MT aromcat-pair={int(col('mt_aromcat_pair',bool).sum())} MT π-cat-cand={n_mtpic}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    # π-cation: WT-based (if present) else MT-introduced candidate
    gpc = [("no π-cation\n(other pairs)", eps[~picat & ~mt_pic])]
    if n_picat >= 3:
        gpc.append(("WT π-cation", eps[picat]))
    if n_mtpic >= 3:
        gpc.append(("MT-introduced\nπ-cation cand\n(arom+K/R, CB≤8Å)", eps[mt_pic]))
    group_bars(axes[0], [(l, v) for l, v in gpc if len(v) >= 3],
               f"π–cation vs eps   (WT π-cat n={n_picat}, MT-introduced cand n={n_mtpic})")
    if n_mtpic < 3 and n_picat < 3:
        axes[0].text(0.5, 0.9, "π–cation essentially ABSENT among mutated pairs", ha="center",
                     fontsize=9, color="firebrick", transform=axes[0].transAxes)
    # π-π: WT-based (if present) else MT-introduced candidate
    gpp = [("no π-π\n(other pairs)", eps[~pp & ~mt_pipi])]
    if n_pipi >= 3:
        gpp.append(("WT π-π", eps[pp]))
    if n_mtpipi >= 3:
        gpp.append(("MT-introduced\nπ-π cand\n(F/Y/W+F/Y/W, CB≤8Å)", eps[mt_pipi]))
    gpp = [(l, v) for l, v in gpp if len(v) >= 3]
    if len(gpp) >= 2:
        group_bars(axes[1], gpp, f"π–π vs eps   (WT π-π n={n_pipi}, MT-introduced cand n={n_mtpipi})")
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, f"π–π NOT testable\nWT both-aromatic pairs: n={int(both_arom.sum())}\n"
                     f"WT π-π stacked: n={n_pipi}\nMT-introduced π-π cand: n={n_mtpipi}\n"
                     f"(mutated CDR pairs almost\nnever put two aromatics adjacent)",
                     ha="center", va="center", fontsize=11, transform=axes[1].transAxes)
    fig.suptitle("π–cation and π–π interactions vs epistasis effect\n"
                 "WT = between original residues · MT-introduced = mutant residues could form a new contact", fontsize=11)
    fig.tight_layout(); fig.savefig(OUTDIR / "3_pipi_pication_vs_epistasis.png", dpi=140); plt.close(fig)
    summary["pipi"] = {"n_wt_pipi": n_pipi, "n_wt_both_aromatic": int(both_arom.sum()),
                       "n_mt_pipi_cand": n_mtpipi}
    if n_mtpipi >= 3:
        summary["pipi"]["eps_mt_pipi_cand"] = _mean_sem(eps[mt_pipi]); summary["pipi"]["eps_other"] = _mean_sem(eps[~mt_pipi])
        summary["pipi"]["mannwhitney_p"] = float(mannwhitneyu(eps[mt_pipi], eps[~mt_pipi])[1])
    summary["pication"] = {"n_wt_picat": n_picat, "n_wt_arom_cation_pair": int(arom_cat.sum()),
                           "n_mt_pication_cand": n_mtpic}
    if n_mtpic >= 3:
        summary["pication"]["eps_mt_pication_cand"] = _mean_sem(eps[mt_pic]); summary["pication"]["eps_other"] = _mean_sem(eps[~mt_pic])
        summary["pication"]["mannwhitney_p"] = float(mannwhitneyu(eps[mt_pic], eps[~mt_pic])[1])

    # ===== (4) SUBSTITUTION TYPE ===========================================================
    props = [("charge-altering", charge_alt >= 1), ("aromatic-altering", arom_alt >= 1),
             ("proline-involving", pro >= 1), ("large ΔVol>60", big_vol >= 1)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    g = []
    for name, mask in props:
        if mask.sum() >= 3:
            g.append((f"{name}\n(yes)", eps[mask]))
        if (~mask).sum() >= 3:
            g.append((f"{name}\n(no)", eps[~mask]))
    group_bars(axes[0], g, "eps by substitution property (pair has ≥1 such mutation)")
    for name, mask in props:
        if mask.sum() >= 3 and (~mask).sum() >= 3:
            summary[f"sub_{name}"] = {"yes": _mean_sem(eps[mask]), "no": _mean_sem(eps[~mask]),
                                      "mannwhitney_p": float(mannwhitneyu(eps[mask], eps[~mask])[1])}
    # big-volume effect per dataset (the strongest signal)
    gv = []
    bigm = big_vol >= 1
    for d in DSETS:
        m = ds == d
        gv += [(f"{d}\nΔVol≤60", eps[m & ~bigm]), (f"{d}\nΔVol>60", eps[m & bigm])]
    group_bars(axes[1], [(l, v) for l, v in gv if len(v) >= 3], "large-volume-change effect per dataset")
    # eps vs BLOSUM62 sum (chemical conservativeness of the pair)
    bedges = np.unique(np.quantile(blos, np.linspace(0, 1, 6)))
    if len(bedges) >= 3:
        bedges[-1] += 1e-6
        rho_b = _scatter_trend(axes[2], blos, eps, ds, bedges,
                               "Σ BLOSUM62 of the two substitutions (higher=conservative)", "eps vs conservativeness")
        summary["spearman_eps_vs_blosum_sum"] = rho_b
    fig.suptitle("Substitution type vs epistasis effect", fontsize=11)
    fig.tight_layout(); fig.savefig(OUTDIR / "4_substitution_type_vs_epistasis.png", dpi=140); plt.close(fig)
    summary["spearman_eps_vs_sum_dvol"] = float(spearmanr(col("sum_dvol"), eps).correlation)

    (OUTDIR / "epi_condition_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n[epi-cond] SUMMARY")
    print(json.dumps(summary, indent=2, default=float))
    print(f"\n[epi-cond] figures + summary -> {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
