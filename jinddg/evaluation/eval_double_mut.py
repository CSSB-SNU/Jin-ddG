#!/usr/bin/env python3
"""Evaluate the DoubleMutModel on DMS ground truth + shared graph/label/batch helpers.

single -> DMS single-mutation ΔΔG (dms_labels_reg.json)
double -> DMS double-mutation ΔΔG (epistasis_labels.json, n_mut==2, src in
          {design, multi, adali_landscape}; skempi_multi excluded; binders only)

Both index the DMS eval graph node order (config.dms_graph_path). Reports pooled +
per-antibody Spearman for each head. Also exposes the graph/label/collate helpers the
trainer reuses (attach_geom, collate_geom, load loaders), so train and eval agree exactly.

    srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G -t 60 \
      pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
      python -u -m jinddg.evaluation.eval_double_mut --ckpt runs/<name>/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for bench/ and analysis/
from jinddg import config as C
from jinddg.dataset import attach_if, attach_mpnn, collate, to_device
from jinddg.egnn.losses import expected_ddg_from_logits
from jinddg.egnn.double_mut import DoubleMutModel, N_AA, virtual_cb

DOUBLE_SRC = {"design", "multi", "adali_landscape"}


# --------------------------------------------------------------------------- #
# label loaders                                                               #
# --------------------------------------------------------------------------- #
def load_dms_single() -> dict:
    """cid -> list of (node_idx, aa_idx, ddg) from dms_labels_reg.json (measured only)."""
    d = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    out: dict[str, list] = defaultdict(list)
    for r in d["labels"]:
        out[r["cid"]].append((int(r["node_idx"]), int(r["aa_idx"]), float(r["ddg"])))
    return out


def load_dms_double(binders_only: bool = True) -> dict:
    """cid -> list of (ab, i, j, aa_i, aa_j, ddg_exp) for binder n_mut==2 eval records.

    `binders_only=False` keeps the NON-BINDERS too and appends the binary `binding` flag as a
    7th tuple element (the existing 6 stay in place, so every current caller is unaffected). Their
    `ddg_exp` is a capped sentinel, NOT a measurement -- only the flag is usable.
    """
    d = json.loads((C.CACHE_DIR / "epistasis_labels.json").read_text())
    out: dict[str, list] = defaultdict(list)
    for r in d.get("train_val", []) + d.get("eval", []):
        if int(r["n_mut"]) != 2 or r["src"] not in DOUBLE_SRC:
            continue
        bind = int(r.get("binding", 1))
        if binders_only and bind != 1:                    # binders only (standing rule)
            continue
        m0, m1 = r["muts"][0], r["muts"][1]
        rec = (r["ab"], int(m0["node_idx"]), int(m1["node_idx"]),
               int(m0["aa_idx"]), int(m1["aa_idx"]), float(r["ddg_exp"]))
        out[r["cid"]].append(rec if binders_only else rec + (bind,))
    return out


def load_dms_multi(min_nmut: int = 3, binders_only: bool = True,
                   max_nmut: int | None = -1) -> dict:
    """cid -> list of (ab, nodes[list], aas[list], ddg_exp) for binder n_mut>=min_nmut eval records
    (composed multi-mut path). src in DOUBLE_SRC (design/multi/adali_landscape), binders only.

    `max_nmut` is INCLUSIVE and defaults to config.MULTI_MAX_NMUT (user 2026-08-29: multi-mutation
    training AND evaluation are bounded at 9). This is the single choke point -- the trainer
    (train_pairformer_epi.gather_variants), the deployed evaluator (analysis/multi_epi_ens_ef) and
    eval_pairformer_epi all come through here, so the bound cannot hold in one path and not another.
    Pass `max_nmut=None` to opt out explicitly; the sentinel -1 means "use the config default".

    `binders_only=False`: see load_dms_double -- non-binders kept, `binding` appended as a 5th
    tuple element."""
    if max_nmut == -1:
        max_nmut = C.MULTI_MAX_NMUT
    d = json.loads((C.CACHE_DIR / "epistasis_labels.json").read_text())
    out: dict[str, list] = defaultdict(list)
    for r in d.get("train_val", []) + d.get("eval", []):
        n = int(r["n_mut"])
        if n < min_nmut or (max_nmut is not None and n > max_nmut):
            continue
        if r["src"] not in DOUBLE_SRC:
            continue
        bind = int(r.get("binding", 1))
        if binders_only and bind != 1:                    # binders only (standing rule)
            continue
        nodes = [int(m["node_idx"]) for m in r["muts"]]
        aas = [int(m["aa_idx"]) for m in r["muts"]]
        rec = (r["ab"], nodes, aas, float(r["ddg_exp"]))
        out[r["cid"]].append(rec if binders_only else rec + (bind,))
    return out


def build_combo_arrays(combos, offset: int, device, gid_start: int = 0):
    """Flatten multi-mut combos of ONE graph into the batch arrays consumed by
    DoubleMutModel.multi_composed_logits. `combos` = list of (nodes[list], aas[list]); node indices
    are offset by `offset` (flat node base) and combo ids run from `gid_start`. C(k,2) pairs per combo.
    Returns (dict-of-tensors, next_gid). Empty combos -> zero-length arrays with n_combo=next_gid-gid_start."""
    sn, sa, sg = [], [], []
    pi, pj, pai, paj, pg = [], [], [], [], []
    gid = gid_start
    for nodes, aas in combos:
        k = len(nodes)
        for m in range(k):
            sn.append(nodes[m] + offset); sa.append(aas[m]); sg.append(gid)
        for m in range(k):
            for n in range(m + 1, k):
                pi.append(nodes[m] + offset); pj.append(nodes[n] + offset)
                pai.append(aas[m]); paj.append(aas[n]); pg.append(gid)
        gid += 1
    L = lambda xs: torch.tensor(xs, dtype=torch.long, device=device)
    return {"combo_single_node": L(sn), "combo_single_aa": L(sa), "combo_single_gid": L(sg),
            "combo_pair_i": L(pi), "combo_pair_j": L(pj), "combo_pair_ai": L(pai),
            "combo_pair_aj": L(paj), "combo_pair_gid": L(pg), "n_combo": gid - gid_start}, gid


# --------------------------------------------------------------------------- #
# graph / geometry / collate helpers (shared with the trainer)                #
# --------------------------------------------------------------------------- #
def attach_geom(d: dict) -> dict:
    """Add per-node pair-head geometry from the attached mpnn struct (IN PLACE):
      cb_pos[L,3]  virtual CB (N/CA/C), res_idx[L], chain_id[L]  (node-order aligned)."""
    n2f = d["mpnn_node_to_full"].long()
    X = d["mpnn_X"].float()[n2f]                        # [L,4,3] backbone N/CA/C/O
    d["cb_pos"] = virtual_cb(X)                         # [L,3]
    d["res_idx"] = d["mpnn_residue_idx"].long()[n2f]    # [L]
    d["chain_id"] = d["mpnn_chain_enc"].long()[n2f]     # [L]
    return d


_GEOM_KEYS = ("cb_pos", "res_idx", "chain_id")
_PAIR_KEYS = ("pair_idx_i", "pair_idx_j", "pair_aa_i", "pair_aa_j", "pair_ddg")


def collate_geom(items: list[dict]) -> dict:
    """dataset.collate + concatenated per-node geometry (same node order as collate)."""
    b = collate(items)
    b["cb_pos"] = torch.cat([d["cb_pos"] for d in items], 0).float()
    b["res_idx"] = torch.cat([d["res_idx"] for d in items], 0).long()
    b["chain_id"] = torch.cat([d["chain_id"] for d in items], 0).long()
    return b


def move_extra(b: dict, device) -> dict:
    """Move geometry + pair tensors (not covered by dataset.to_device) to device."""
    for k in _GEOM_KEYS + _PAIR_KEYS:
        if k in b and torch.is_tensor(b[k]):
            b[k] = b[k].to(device, non_blocking=True)
    return b


def load_eval_graph(cid: str, device):
    """DMS eval graph (dms_graph_path) + if/mpnn features + geometry, as a 1-graph batch."""
    p = C.dms_graph_path(cid)
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    attach_mpnn(d, cid, dms=True, required=True)
    attach_if(d, cid, dms=True, required=True, want_unbound=True)
    attach_geom(d)
    b = to_device(collate_geom([d]), device)
    return move_extra(b, device)


@torch.no_grad()
def evaluate(model: DoubleMutModel, device, centers, only_cids: set | None = None,
             verbose: bool = True, multi: bool = True) -> dict:
    """Pooled + per-antibody Spearman for single, double (n=2 direct) & multi (n>=3 composed) heads
    over the DMS probe. only_cids restricts to a held-out fold's complexes (leak-free OOF); None=all.
    multi=False skips the composed n>=3 track (pure-double runs)."""
    model.eval()
    # double head may live on a different bin scheme (e.g. dnu15) than the single head (centers)
    dbl_centers = getattr(model, "double_centers", None) or centers
    single_lbl = load_dms_single()
    double_lbl = load_dms_double()
    multi_lbl = load_dms_multi() if multi else {}
    cids = sorted(set(single_lbl) | set(double_lbl) | set(multi_lbl))
    if only_cids is not None:
        cids = [c for c in cids if c in only_cids]

    s_pool_p, s_pool_e = [], []
    s_per_ab: dict[str, tuple] = defaultdict(lambda: ([], []))
    d_pool_p, d_pool_e = [], []
    d_per_ab: dict[str, tuple] = defaultdict(lambda: ([], []))
    m_pool_p, m_pool_e = [], []
    m_per_ab: dict[str, tuple] = defaultdict(lambda: ([], []))
    n_skip = 0

    for cid in cids:
        try:
            b = load_eval_graph(cid, device)
        except Exception:                                  # missing mpnn/if features for this cid
            b = None
        if b is None:
            n_skip += 1
            continue
        L = int(b["num_nodes"])
        h = model.encode(b)
        # ---- single ----
        if cid in single_lbl:
            e_single = expected_ddg_from_logits(model.single_logits(h), centers=centers)  # [L,20]
            for node, aa, ddg in single_lbl[cid]:
                if 0 <= node < L and 0 <= aa < N_AA:
                    s_pool_p.append(float(e_single[node, aa])); s_pool_e.append(ddg)
                    pp, ee = s_per_ab[cid]; pp.append(float(e_single[node, aa])); ee.append(ddg)
        # ---- double ----
        if cid in double_lbl:
            recs = [(ab, i, j, ai, aj, ddg) for (ab, i, j, ai, aj, ddg) in double_lbl[cid]
                    if 0 <= i < L and 0 <= j < L and 0 <= ai < N_AA and 0 <= aj < N_AA]
            if recs:
                ii = torch.tensor([r[1] for r in recs], device=device)
                jj = torch.tensor([r[2] for r in recs], device=device)
                ai = torch.tensor([r[3] for r in recs], device=device)
                aj = torch.tensor([r[4] for r in recs], device=device)
                cell = model.multi_cell_logits(h, b, ii, jj, ai, aj)                # [P,d]
                e_double = expected_ddg_from_logits(cell, centers=dbl_centers).cpu().numpy()
                for (ab, i, j, a, c, ddg), pv in zip(recs, e_double):
                    d_pool_p.append(float(pv)); d_pool_e.append(ddg)
                    pp, ee = d_per_ab[ab]; pp.append(float(pv)); ee.append(ddg)
        # ---- multi (n>=3 composed: Σ single + Σ pairwise residual) ----
        if multi and cid in multi_lbl:
            combos, abs_c, ddgs = [], [], []
            for (ab, nodes, aas, ddg) in multi_lbl[cid]:
                if all(0 <= n < L for n in nodes) and all(0 <= a < N_AA for a in aas):
                    combos.append((nodes, aas)); abs_c.append(ab); ddgs.append(ddg)
            if combos:
                arr, _ = build_combo_arrays(combos, 0, device)
                bc = dict(b); bc.update(arr)
                comp = model.multi_composed_logits(h, bc)                          # [Q, dnu15]
                e_multi = expected_ddg_from_logits(comp, centers=dbl_centers).cpu().numpy()
                for ab, ddg, pv in zip(abs_c, ddgs, e_multi):
                    m_pool_p.append(float(pv)); m_pool_e.append(ddg)
                    pp, ee = m_per_ab[ab]; pp.append(float(pv)); ee.append(ddg)

    def pooled(p, e):
        return float(spearmanr(p, e).correlation) if len(p) > 2 else float("nan")

    def mean_per_ab(per):
        rs = [spearmanr(pp, ee).correlation for pp, ee in per.values() if len(pp) > 2]
        rs = [r for r in rs if r == r]
        return (float(np.mean(rs)) if rs else float("nan")), len(rs)

    s_avg, s_nab = mean_per_ab(s_per_ab)
    d_avg, d_nab = mean_per_ab(d_per_ab)
    m_avg, m_nab = mean_per_ab(m_per_ab)
    res = {"single_pooled": pooled(s_pool_p, s_pool_e), "single_avg": s_avg,
           "single_n": len(s_pool_p), "single_nab": s_nab,
           "double_pooled": pooled(d_pool_p, d_pool_e), "double_avg": d_avg,
           "double_n": len(d_pool_p), "double_nab": d_nab,
           "multi_pooled": pooled(m_pool_p, m_pool_e), "multi_avg": m_avg,
           "multi_n": len(m_pool_p), "multi_nab": m_nab, "n_skip_cid": n_skip}
    if verbose:
        print(f"[eval] SINGLE pooled ρ {res['single_pooled']:.4f} | avg ρ {res['single_avg']:.4f} "
              f"(n={res['single_n']}, {s_nab} ab)")
        print(f"[eval] DOUBLE pooled ρ {res['double_pooled']:.4f} | avg ρ {res['double_avg']:.4f} "
              f"(n={res['double_n']}, {d_nab} ab)")
        print(f"[eval] MULTI  pooled ρ {res['multi_pooled']:.4f} | avg ρ {res['multi_avg']:.4f} "
              f"(n={res['multi_n']}, {m_nab} ab) | skipped {n_skip} cid(s)")
    return res


def load_model(ckpt: str, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = DoubleMutModel(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model_state"])
    centers = ck.get("centers")
    if centers is None:
        _, centers = C.dist_bins(ck.get("bin_scheme", "nu15"),
                                 ck.get("dist_lo", -4.0), ck.get("dist_hi", 8.0), model.n_bins)
    return model, centers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model, centers = load_model(args.ckpt, args.device)
    evaluate(model, args.device, centers, verbose=True)


if __name__ == "__main__":
    main()
