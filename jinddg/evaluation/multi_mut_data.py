"""The shared multi-mutation DATA layer: DMS label loaders, combo flattening, graph geometry.

This module used to live at the top of `jinddg/evaluation/eval_double_mut.py`, alongside the
evaluator for `DoubleMutModel`. That model was superseded by the PairformerEpi epsilon head and both
it and its evaluator were deleted on 2026-08-31 -- but the loaders below were never
DoubleMutModel-specific. They are what the DEPLOYED multi-mutation path reads:

    jinddg/training/train_pairformer_epi.py    trains the epsilon head
    jinddg/evaluation/eval_pairformer_epi.py   evaluates it
    analysis/multi_epi_ens_ef.py               produces the manuscript's multi-mutation numbers
    jinddg/data_prep/build_mutant_seqs.py      materialises the variant sequences

so they were moved here rather than deleted with the model that happened to share their file.

WHY THIS IS ONE MODULE. `load_dms_multi` is the SINGLE choke point for the n_mut <= 9 bound
(user 2026-08-29): the trainer, the evaluator and the deployed scorer all read their variants
through it, so the bound cannot hold in one path and silently not in another. Splitting these
loaders across call sites is exactly how that guarantee would rot.

ONE THING DELIBERATELY NOT CARRIED OVER: eval_double_mut.py ran `sys.path.insert(0, <repo root>)` at
import, which every one of its importers inherited. It was unreachable dead weight -- importing
`jinddg.evaluation.anything` already requires the repo root to be on sys.path, and every caller
inserts it itself before the import line -- so the statement could only ever re-add a path that was
already there. Dropped rather than copied forward.

That argument rests on a premise worth writing down, because it is not local to this file: `jinddg`
is NEVER installed into the pixi environment (no pypi/editable entry in pixi.toml, nothing under
site-packages), so `import jinddg` succeeding IMPLIES the repo root is on sys.path, which in turn
makes `bench.*` and `analysis.*` importable. If jinddg is ever added to pixi.toml as a dependency,
that implication breaks: a caller that reached `bench.*`/`analysis.*` only via the old insert would
then fail at import, and this side effect would have to come back.
"""
from __future__ import annotations

import json
from collections import defaultdict

import torch

from jinddg import config as C
from jinddg.dataset import attach_if, attach_mpnn, collate, to_device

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
    """Flatten multi-mut combos of ONE graph into the flat batch arrays the composition consumes.
    `combos` = list of (nodes[list], aas[list]); node indices are offset by `offset` (flat node base)
    and combo ids run from `gid_start`. C(k,2) pairs per combo.
    Returns (dict-of-tensors, next_gid). Empty combos -> zero-length arrays with n_combo=next_gid-gid_start.

    The `combo_pair_*` arrays are what PairformerEpi queries its epsilon on: the pair track is never
    materialised as [L,L,*], only gathered at these indices."""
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
def virtual_cb(X: torch.Tensor) -> torch.Tensor:
    """Ideal-geometry virtual CB from backbone atoms X[...,4,3] = (N, CA, C, O) -> [...,3].
    The ProteinMPNN constants.

    Moved here from egnn/double_mut.py when DoubleMutModel was deleted: it is pure backbone
    geometry with no dependence on that model, and attach_geom below is its only caller.
    Its old docstring pointed at "egnn/mpnn.py" for the same formula; that module went away with
    the MPNNDist backbone on 2026-08-31, and this is now the repo's ONLY virtual-CB implementation
    -- so it had to be carried over, not dropped as a duplicate."""
    b = X[..., 1, :] - X[..., 0, :]         # CA - N
    c = X[..., 2, :] - X[..., 1, :]         # C  - CA
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[..., 1, :]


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
