"""Graph dataset + flat-batch collate (no torch_geometric).

A batch concatenates the nodes of several graphs into one big graph: edge indices
are offset per graph and a `batch` vector records each node's graph id. The EGNN
operates on this flat graph directly; the per-node loss mask handles variable
labeling. Conceptually the per-graph view is (B, L, *); the flat view is (sum L, *).
"""
from __future__ import annotations

import os
import random
import zlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

from jinddg import config as C




def attach_mpnn(d: dict, cid: str, dms: bool, required: bool = False, path=None) -> dict:
    """Merge the FULL-complex ProteinMPNN encoder inputs (built by data_prep/build_mpnn_struct.py)
    into a residue-graph dict IN PLACE, as PER-GRAPH (not flattened/padded) tensors:
      mpnn_X[L,4,3] (N/CA/C/O), mpnn_residue_idx[L], mpnn_chain_enc[L], mpnn_mask[L],
      mpnn_node_to_full[N]  -- each graph node's row in the full structure, via
      seq_map[(node_chain, node_label_seq)].
    `dms` is accepted for signature symmetry: the struct cache is graph-order-agnostic
    (node_to_full is recomputed from THIS graph's node_chain/node_label_seq), so one cache
    serves both train and DMS-eval graph node sets. `path` overrides the cache location
    (default C.mpnn_struct_path(cid)) can be overridden."""
    p = path if path is not None else C.mpnn_struct_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"mpnn struct missing for {cid}: {p}; run data_prep/build_mpnn_struct.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    seq_map = a["seq_map"]                          # {(chain, label_seq): full_idx}
    n = int(d["num_nodes"])
    n2f = torch.empty(n, dtype=torch.long)
    miss_idx = []
    for i in range(n):
        key = (d["node_chain"][i], int(d["node_label_seq"][i]))
        j = seq_map.get(key, -1)
        n2f[i] = j if j >= 0 else 0                 # unmapped -> row 0 (safe); its labels masked below
        if j < 0:
            miss_idx.append(i)
    if miss_idx:
        # A handful of graph residues can be absent from the parsed structure (parser drops
        # nonstandard residues / residues lacking N/CA/C). They cannot be featurised, so MASK
        # their labels (excluded from loss/eval). A LARGE fraction instead signals a real
        # chain/numbering mismatch -> fail loud.
        frac = len(miss_idx) / max(n, 1)
        ex = [(d["node_chain"][i], int(d["node_label_seq"][i])) for i in miss_idx[:3]]
        if frac > 0.02:
            raise ValueError(f"{cid}: {len(miss_idx)}/{n} graph nodes not in mpnn struct seq_map "
                             f"(dms={dms}); too many -> likely a chain/numbering mismatch; e.g. {ex}")
        if "mask" in d and torch.is_tensor(d["mask"]) and d["mask"].dim() == 2:
            m = d["mask"].clone()
            m[miss_idx] = 0.0
            d["mask"] = m
        print(f"[attach_mpnn] {cid}: {len(miss_idx)}/{n} node(s) absent from struct "
              f"-> labels masked (e.g. {ex})", flush=True)
    d["mpnn_X"] = a["X"].float()
    d["mpnn_residue_idx"] = a["residue_idx"].long()
    d["mpnn_chain_enc"] = a["chain_enc"].long()
    d["mpnn_mask"] = a["mask"].float()
    d["mpnn_node_to_full"] = n2f
    return d


# --------------------------------------------------------------------------- #
# ProteinMPNN inverse-folding, on demand                                       #
#                                                                              #
# The IF log-probs are the one node feature the shipped model cannot do without, and they come from
# a pretrained ProteinMPNN rather than from anything in this repo. Someone who received this package
# has two situations, and both are served here:
#
#   * the logits are already cached  -> attach_if reads cache/if_logits/<cid>.pt, as before
#   * they are not                   -> with if_autobuild on, ProteinMPNN is run HERE, the result is
#                                       written to that same cache, and every later epoch/fold reads
#                                       the cache. It is a fixed featuriser with no labels in it, so
#                                       computing it at load time is identical to precomputing it.
#
# Autobuild is OFF by default. It loads a ~1.7M-parameter network and runs one forward per complex,
# which is cheap but not free, and silently doing it would hide a missing cache that on this machine
# means something is wrong. `data.if_autobuild=true` (or JINDDG_IF_AUTOBUILD=1) turns it on.
# --------------------------------------------------------------------------- #
_MPNN_MODEL = None                      # lazily built, reused across every complex in a process
IF_AUTOBUILD = os.environ.get("JINDDG_IF_AUTOBUILD", "") not in ("", "0", "false", "False")
_IF_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_if_autobuild(on: bool, device: "str | None" = None) -> None:
    """Turn on-the-fly ProteinMPNN inference on/off for this process (config.data.if_autobuild).

    A process-level switch rather than a threaded argument because attach_if is called from ~9
    places, most of which have no view of the config; the trainer sets it once at startup and a
    standalone inference script can just call this."""
    global IF_AUTOBUILD, _IF_DEVICE
    IF_AUTOBUILD = bool(on)
    if device:
        _IF_DEVICE = device


def _mpnn_model(device: str = "cpu"):
    """The pretrained soluble ProteinMPNN (v_48_020), loaded once per process.

    The weights are NOT part of this package -- they ship with the ProteinMPNN repo. C.MPNN_REPO
    points at a clone and is overridable via JINDDG_MPNN_REPO, so a deployed user can put it
    wherever they like; the error below says exactly what to do when it is missing."""
    global _MPNN_MODEL
    if _MPNN_MODEL is not None:
        return _MPNN_MODEL
    if not C.MPNN_WEIGHTS.exists():
        raise FileNotFoundError(
            f"ProteinMPNN weights not found at {C.MPNN_WEIGHTS}. The inverse-folding node feature "
            f"needs them. Clone https://github.com/dauparas/ProteinMPNN and either put it at "
            f"{C.MPNN_REPO} or set JINDDG_MPNN_REPO to your clone.")
    import sys
    if str(C.MPNN_REPO) not in sys.path:
        sys.path.insert(0, str(C.MPNN_REPO))
    from protein_mpnn_utils import ProteinMPNN
    ck = torch.load(C.MPNN_WEIGHTS, map_location=device, weights_only=False)
    m = ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                    num_encoder_layers=3, num_decoder_layers=3,
                    k_neighbors=int(ck["num_edges"]), augment_eps=0.0)
    m.load_state_dict(ck["model_state_dict"])
    m.to(device).eval()
    print(f"[if] ProteinMPNN v_48_020 loaded on {device} (k={int(ck['num_edges'])}, "
          f"augment_eps=0)", flush=True)
    _MPNN_MODEL = m
    return m


@torch.no_grad()
def _mpnn_logp(model, X, mask, ridx, cenc) -> torch.Tensor:
    """[L,4,3] backbone -> [L,20] log P(aa | structure).

    `unconditional_probs` is structure-only: no sequence, no decoding order, so the result is
    deterministic and needs no order averaging. ProteinMPNN's first 20 letters are exactly
    config.AA_ORDER, so column j is log P(AA_ORDER[j]) with no reindexing. The 21st letter (X) is
    dropped -- it shares the normaliser, so it cancels in any log-ratio."""
    lp = model.unconditional_probs(X[None], mask[None], ridx[None], cenc[None])
    return lp[0, :, :20].float().cpu()


@torch.no_grad()
def compute_if_logits(cid: str, device: str = "cpu", save: bool = True) -> dict:
    """Run ProteinMPNN for one complex -> {"bound":[L,20], "unbound":[L,20], "seq_map":...}.

    bound   = the whole complex as context, so partner context is included.
    unbound = the complex split into its TWO partner blocks from the cid's chain groups
              (pdb_<grp1>_<grp2>): each block keeps its OWN multi-chain context (VH+VL stay
              together) and only the other partner is removed. The bound backbone coordinates are
              reused -- partners are dropped from the kNN graph, nothing is refolded. A cid without
              the 2-group form gets bound copied into unbound, which makes their difference zero
              rather than wrong.

    (bound - unbound) is what isolates the BINDING contribution of a mutation, which is why both
    are needed. Ported from data_prep/build_if_logits.py so this module can produce the feature
    itself instead of only reading someone else's cache."""
    sp = C.mpnn_struct_path(cid)
    if not sp.exists():
        raise FileNotFoundError(
            f"cannot run ProteinMPNN for {cid}: the full-complex backbone {sp} is missing. "
            f"It is built together with the graphs (build_context_graphs), so build the graph "
            f"cache for this complex first.")
    a = torch.load(sp, map_location="cpu", weights_only=False)
    model = _mpnn_model(device)
    X = a["X"].float().to(device); mask = a["mask"].float().to(device)
    ridx = a["residue_idx"].long().to(device); cenc = a["chain_enc"].long().to(device)

    bound = _mpnn_logp(model, X, mask, ridx, cenc)                       # [L,20]
    L = X.shape[0]
    parts = str(cid).split("_")
    unbound = bound.clone()                                              # non-2group fallback
    if len(parts) >= 3:
        inv = {int(row): ch for (ch, _ls), row in a["seq_map"].items()}
        chain_of = [inv.get(i) for i in range(L)]
        unbound = torch.zeros(L, 20, dtype=torch.float32)
        for grp in (set(parts[1]), set(parts[2])):                       # antibody block, antigen block
            sel = torch.tensor([c in grp for c in chain_of], dtype=torch.bool, device=X.device)
            if not bool(sel.any()):
                continue
            idx = sel.nonzero(as_tuple=True)[0]
            unbound[idx.cpu()] = _mpnn_logp(model, X[sel], mask[sel], ridx[sel], cenc[sel])
    rec = {"cid": cid, "bound": bound, "unbound": unbound, "seq_map": a["seq_map"],
           "unbound_mode": "2block" if len(parts) >= 3 else "bound_copy"}
    if save:
        out = C.if_logits_path(cid)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pt.tmp")             # atomic: a killed job cannot leave a torn cache
        torch.save(rec, tmp)
        tmp.replace(out)
    return rec


def attach_if(d: dict, cid: str, dms: bool, required: bool = False,
              want_unbound: bool = True, path=None, autobuild: "bool | None" = None) -> dict:
    """Merge ProteinMPNN inverse-folding per-residue log-probs (data_prep/build_if_logits.py)
    into a residue-graph dict IN PLACE, gathered to GRAPH-NODE order:
      if_bound[N,20]    log P(aa | full-complex structure)  (partner context included)
      if_unbound[N,20]  log P(aa | chain-alone structure)   (optional; want_unbound)
    Column j == log P(AA_ORDER[j]) (ProteinMPNN's first 20 letters == config.AA_ORDER). Nodes
    absent from the structure seq_map keep a zero row (their labels are masked elsewhere, same
    as attach_mpnn). One cache serves both train and DMS-eval graph node sets. `path` overrides
    the cache location (default C.if_logits_path(cid)).

    `autobuild`: when the cache is missing, run ProteinMPNN here and write it (see
    compute_if_logits). None -> the process default, which config/env sets via set_if_autobuild."""
    p = path if path is not None else C.if_logits_path(cid)
    auto = IF_AUTOBUILD if autobuild is None else bool(autobuild)
    if not p.exists() and auto and path is None:
        a = compute_if_logits(cid, device=_IF_DEVICE)
    elif not p.exists():
        if required:
            raise FileNotFoundError(
                f"if_logits missing for {cid}: {p}. Either build the cache, or enable on-the-fly "
                f"ProteinMPNN inference with data.if_autobuild=true (env JINDDG_IF_AUTOBUILD=1).")
        return d
    else:
        a = torch.load(p, map_location="cpu", weights_only=False)
    seq_map = a["seq_map"]
    n = int(d["num_nodes"])
    bound = torch.zeros(n, 20, dtype=torch.float32)
    unbound = torch.zeros(n, 20, dtype=torch.float32) if want_unbound else None
    for i in range(n):
        j = seq_map.get((d["node_chain"][i], int(d["node_label_seq"][i])), -1)
        if j >= 0:
            bound[i] = a["bound"][j]
            if want_unbound:
                unbound[i] = a["unbound"][j]
    d["if_bound"] = bound
    if want_unbound:
        d["if_unbound"] = unbound
    return d


_SAT_REG: dict | None = None            # lazily-loaded FoldX saturation ΔΔG map (reg targets)


def _load_foldx_ddg() -> dict:
    """{cid: {(chain,label_seq): {aa_idx: ddG}}} read straight from the FoldX ΔΔG TSV.

    Prefers the 20-AA saturation table; falls back to the alanine-only one, where every entry lands
    in aa_idx 0 ('A'). Non-standard target residues (X) are skipped -- they have no column on the
    20-wide mutation axis.

    Inlined from data_prep/prepare_graphs.py on 2026-08-31: this was dataset.py's last dependency on
    the data-prep package, and it is 25 lines of TSV parsing. Keeping it here is what lets training
    and inference run from this module alone, with data_prep excluded from the deployed package."""
    import pandas as pd
    sat = C.DDG_SAT_TSV.exists()
    cols = ["complex_id", "chain", "label_seq", "ddG"] + (["mut_aa"] if sat else [])
    df = pd.read_csv(C.DDG_SAT_TSV if sat else C.DDG_TSV, sep="\t", usecols=cols)
    df["ddG"] = pd.to_numeric(df["ddG"], errors="coerce")
    df = df.dropna(subset=["ddG"])
    muts = df["mut_aa"] if sat else ["A"] * len(df)
    out: dict = {}
    for cid, chain, ls, mt, ddg in zip(df["complex_id"], df["chain"], df["label_seq"], muts,
                                       df["ddG"]):
        aa_i = C.aa_to_idx(str(mt))
        if aa_i >= C.N_TARGETS:                  # X / non-standard target -> no column for it
            continue
        out.setdefault(str(cid), {}).setdefault((str(chain), int(ls)), {})[aa_i] = float(ddg)
    return out


def _sat_reg_map() -> dict:
    """The FoldX ΔΔG map, loaded once. Continuous regression targets aligned to GRAPH_CACHE nodes."""
    global _SAT_REG
    if _SAT_REG is None:
        _SAT_REG = _load_foldx_ddg()
    return _SAT_REG


class GraphDataset(Dataset):
    def __init__(self, cids: list[str], cache_dir: Path = C.GRAPH_CACHE,
                 source_map: "dict | None" = None,
                 source: str = "foldx",
                 reg_target: bool = False, with_mpnn: bool = False,
                 with_if: bool = False, if_unbound: bool = False,
                 cache_map: "dict | None" = None):
        # cache_map (cid -> graph dir) overrides the single cache_dir, so a UNION of graph
        # sources (e.g. SAbDab graphs_reg + general_protein graphs_reg) can be loaded; cids are
        # disjoint. source_map (cid -> "foldx"/"gp"/"dms"/"skempi") routes the PER-CID cache for the
        # union. It was called esm_source_map, but ESM was never its only consumer -- the IF-logit
        # path reads it too, to decide whether a cid's logits come from the DMS cache. ESM went away
        # on 2026-08-31; this did not.
        if cache_map is not None:
            self.paths = [cache_map[c] / f"{c}.pt" for c in cids
                          if (cache_map[c] / f"{c}.pt").exists()]
        else:
            self.paths = [cache_dir / f"{c}.pt" for c in cids]
            self.paths = [p for p in self.paths if p.exists()]
        self._mixing = False              # retained: callers still set it; no alt label cache exists
        self.source_map = source_map
        self.with_mpnn = with_mpnn      # ProteinMPNN-encoder backbone: attach full-complex struct
        self.with_if = with_if          # ProteinMPNN inverse-folding log-prob node feature
        self.if_unbound = if_unbound    # also attach chain-alone (unbound) log-probs
        self.source = source            # "foldx" | "skempi" -> which ESM node cache
        self.reg_target = reg_target    # regression: replace class y with continuous ΔΔG

    def __len__(self) -> int:
        return len(self.paths)

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)


    def __getitem__(self, i: int) -> dict:
        path = self.paths[i]
        d = torch.load(path, map_location="cpu", weights_only=False)
        if self.reg_target:             # swap class y -> continuous FoldX ΔΔG (same mask/nodes)
            n, T = int(d["num_nodes"]), C.N_TARGETS
            yc = torch.zeros((n, T), dtype=torch.float32)
            m = d["mask"].clone().float()
            sc = _sat_reg_map().get(d["cid"], {})
            for r in range(n):
                per = sc.get((d["node_chain"][r], int(d["node_label_seq"][r])), {})
                for aa in range(T):
                    if d["mask"][r, aa] > 0:
                        if aa in per:
                            yc[r, aa] = per[aa]
                        else:
                            m[r, aa] = 0.0        # measured class entry but no raw ddG -> mask
            d = dict(d); d["y"] = yc; d["mask"] = m
        if self.with_mpnn:
            attach_mpnn(d, d["cid"], dms=False, required=True)
        if self.with_if:
            src = (self.source_map.get(d["cid"], self.source)
                   if self.source_map else self.source)
            attach_if(d, d["cid"], dms=(src == "dms"), required=True,
                      want_unbound=self.if_unbound)
        return d


def collate(items: list[dict]) -> dict:
    aa, side, pos, y, mask, batch = [], [], [], [], [], []
    eis, eas, cids = [], [], []
    has_mpnn = len(items) > 0 and all("mpnn_X" in d for d in items)
    has_if = len(items) > 0 and all("if_bound" in d for d in items)
    has_if_unbound = has_if and all("if_unbound" in d for d in items)
    has_multi = len(items) > 0 and all("y_multi" in d for d in items)   # crowd layer per-teacher labels
    has_rank = len(items) > 0 and any("rank_mask" in d for d in items)  # ddgsrc within-complex ranking cells
    y_multi, mask_multi = [], []
    rmask, bind = [], []
    if_b, if_u = [], []
    # ProteinMPNN encoder inputs stay PER-GRAPH lists (kNN is intra-structure; node_to_full
    # indexes into each graph's OWN full structure, so no flat offsetting). The model loops
    # graphs in this same order, so gathered features align with the flat node arrays.
    m_X, m_ridx, m_cenc, m_mask, m_n2f = [], [], [], [], []
    off = 0
    for k, d in enumerate(items):
        n = int(d["num_nodes"])
        aa.append(d["aa_idx"]); side.append(d["side"]); pos.append(d["pos"])
        y.append(d["y"]); mask.append(d["mask"])
        if d["edge_index"].numel():
            eis.append(d["edge_index"] + off)
        eas.append(d["edge_attr"])
        batch.append(torch.full((n,), k, dtype=torch.long))
        cids.append(d["cid"])
        if has_if:
            if_b.append(d["if_bound"])
            if has_if_unbound:
                if_u.append(d["if_unbound"])
        if has_multi:
            y_multi.append(d["y_multi"]); mask_multi.append(d["mask_multi"])
        if has_rank:                                 # items without ranking cells -> zero rank_mask / binder
            rmask.append(d["rank_mask"] if "rank_mask" in d else torch.zeros((n, C.N_TARGETS)))
            bind.append(d["binding"] if "binding" in d else torch.ones((n, C.N_TARGETS)))
        if has_mpnn:
            m_X.append(d["mpnn_X"]); m_ridx.append(d["mpnn_residue_idx"])
            m_cenc.append(d["mpnn_chain_enc"]); m_mask.append(d["mpnn_mask"])
            m_n2f.append(d["mpnn_node_to_full"])
        off += n                                                  # residue base for next graph
    out = {
        "aa_idx": torch.cat(aa),
        "side": torch.cat(side),
        "pos": torch.cat(pos).float(),
        "y": torch.cat(y),
        "mask": torch.cat(mask).float(),
        "edge_index": torch.cat(eis, dim=1) if eis
        else torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.cat(eas, dim=0).float() if eas
        else torch.zeros((0, 2), dtype=torch.float32),
        "batch": torch.cat(batch),
        "cids": cids,
        "num_nodes": off,
    }
    if has_multi:                                    # [Ntot, K, 20] per-teacher labels/masks (crowd)
        out["y_multi"] = torch.cat(y_multi, dim=0).float()
        out["mask_multi"] = torch.cat(mask_multi, dim=0).float()
    if has_rank:                                     # ddgsrc: within-complex ranking cells + binding [Ntot,20]
        out["rank_mask"] = torch.cat(rmask, dim=0).float()
        out["binding"] = torch.cat(bind, dim=0).float()
    if has_if:
        out["if_bound"] = (torch.cat(if_b).float() if if_b
                           else torch.zeros((0, 20), dtype=torch.float32))
        if has_if_unbound:
            out["if_unbound"] = (torch.cat(if_u).float() if if_u
                                 else torch.zeros((0, 20), dtype=torch.float32))
    if has_mpnn:                                  # per-graph lists (NOT concatenated)
        out["mpnn_X"] = m_X
        out["mpnn_residue_idx"] = m_ridx
        out["mpnn_chain_enc"] = m_cenc
        out["mpnn_mask"] = m_mask
        out["mpnn_node_to_full"] = m_n2f
    return out


_TENSOR_KEYS = ("aa_idx", "side", "pos", "y", "mask", "edge_index",
                "edge_attr", "batch",
"if_bound", "if_unbound", "y_multi", "mask_multi",
                "rank_mask", "binding")
# ProteinMPNN encoder inputs are PER-GRAPH lists of tensors (see collate) -> moved element-wise.
_LIST_TENSOR_KEYS = ("mpnn_X", "mpnn_residue_idx", "mpnn_chain_enc", "mpnn_mask",
                     "mpnn_node_to_full")


def to_device(batch: dict, device) -> dict:
    out = dict(batch)
    for k in _TENSOR_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)
    for k in _LIST_TENSOR_KEYS:
        if k in out and isinstance(out[k], list):
            out[k] = [t.to(device, non_blocking=True) for t in out[k]]
    return out


def mode_mask(mask: torch.Tensor, mode: str = "all") -> torch.Tensor:
    """Restrict the per-(residue, target-AA) mask [.,20] to the active mutation mode.
    'ala' keeps only the alanine column (AA_TO_IDX['A']==0); 'all' keeps everything.
    A 1-D mask (legacy [N]) is returned unchanged."""
    if mode == "ala" and mask.dim() == 2:
        out = torch.zeros_like(mask)
        a = C.AA_TO_IDX["A"]
        out[:, a] = mask[:, a]
        return out
    return mask


def build_dms_val_items(val_cids: list[str], by_cid: dict[str, list[dict]],
                        mode: str = "all", n_targets: int = C.N_TARGETS,
                        verbose: bool = True,
                        with_mpnn: bool = False, with_if: bool = False, if_unbound: bool = False,
                        source: str = "dms", reg: bool = False) -> list[dict]:
    """Build DMS-validation graph items whose y/mask carry the DMS-derived labels (so the
    meta-learner can compute a DMS *loss*, not just metrics). reg=True writes y = continuous
    ΔΔG (float) from each label's 'ddg' field (labels without 'ddg' are skipped); otherwise
    y = the integer dms_class.

    DMS labels live in `dms_labels.json` (load_dms_labels -> by_cid), NOT in the
    graph tensors. For each complex we load the same graph eval_dms uses
    (`C.dms_graph_path`), zero out y/mask, then scatter dms_class at (node_idx, aa_idx)
    for every label. mode='ala' keeps only alanine (mt_aa=='A') labels, matching
    eval_dms. Labels whose node_idx/aa_idx fall outside the loaded graph are skipped
    and counted -- a non-zero out-of-range count signals a graph<->label mismatch
    (e.g. `cache/dms_graphs/` missing so dms_graph_path fell back to the interface
    graph)."""
    items: list[dict] = []
    n_used_labels = n_oob = n_complex = 0
    skempi = (source == "skempi")
    for cid in val_cids:
        labs = by_cid.get(cid)
        if not labs:
            continue
        gp = C.skempi_graph_path(cid) if skempi else C.dms_graph_path(cid)
        d = torch.load(gp, map_location="cpu", weights_only=False)
        n = int(d["num_nodes"])
        y_dms = torch.zeros((n, n_targets), dtype=torch.float32 if reg else torch.long)
        mask_dms = torch.zeros((n, n_targets), dtype=torch.float32)
        used = 0
        for e in labs:
            mt = e.get("mt_aa", "A")
            if mode == "ala" and mt != "A":
                continue
            if reg and e.get("ddg") is None:     # regression needs a continuous target
                continue
            node = int(e["node_idx"])
            aa = int(e.get("aa_idx", C.AA_TO_IDX.get(mt, 0)))
            if not (0 <= node < n and 0 <= aa < n_targets):
                n_oob += 1
                continue
            y_dms[node, aa] = float(e["ddg"]) if reg else int(e["dms_class"])
            mask_dms[node, aa] = 1.0
            used += 1
        if used == 0:
            continue
        item = dict(d)                 # shallow copy; replace supervision only
        item["y"] = y_dms
        item["mask"] = mask_dms
        if with_mpnn:                  # full-complex struct (the eps head still asks for it)
            attach_mpnn(item, cid, dms=not skempi, required=True)
        if with_if:                    # IF log-probs needed by EGNN(use_if)
            attach_if(item, cid, dms=not skempi, required=True, want_unbound=if_unbound)
        items.append(item)
        n_used_labels += used
        n_complex += 1
    if verbose:
        print(f"[metalearn] DMS val: {n_complex} complexes, {n_used_labels} labels"
              f" (mode={mode}); out-of-range labels skipped: {n_oob}", flush=True)
        if n_oob:
            print("[metalearn] WARNING: out-of-range DMS labels -> likely a "
                  "graph<->label mismatch (cache/dms_graphs/ missing?). Verify "
                  "before trusting DMS-val.", flush=True)
    return items


def class_counts(cids: list[str], n_classes: int = C.N_CLASSES,
                 cache_dir: Path = C.GRAPH_CACHE, mode: str = "all",
                 cache_map: "dict | None" = None) -> list[int]:
    """Count labels per class over the active-mode masked grid (for focal-loss alpha).
    cache_map (cid -> graph dir) routes per-cid for a UNION train set (label_source=foldx+gp);
    None -> every cid loads from the single cache_dir."""
    counts = [0] * n_classes
    for c in cids:
        p = (cache_map.get(c, cache_dir) if cache_map else cache_dir) / f"{c}.pt"
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        m = mode_mask(d["mask"], mode).bool()
        for cls in d["y"][m].tolist():
            if 0 <= cls < n_classes:
                counts[cls] += 1
    return counts
