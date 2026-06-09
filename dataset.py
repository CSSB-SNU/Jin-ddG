"""Graph dataset + flat-batch collate (no torch_geometric).

A batch concatenates the nodes of several graphs into one big graph: edge indices
are offset per graph and a `batch` vector records each node's graph id. The EGNN
operates on this flat graph directly; the per-node loss mask handles variable
labeling. Conceptually the per-graph view is (B, L, *); the flat view is (sum L, *).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

import config as C


def attach_atoms(d: dict, cid: str, dms: bool, required: bool = False) -> dict:
    """Merge the companion atom graph (built by data_prep/build_atom_graphs.py) into a
    residue-graph dict IN PLACE. No-op if the atom cache is missing, unless `required`.
    The atom file is aligned to the residue graph's node order, so atom_to_residue
    indexes straight into it."""
    p = C.atom_dms_graph_path(cid) if dms else C.atom_graph_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"atom graph missing for {cid} (dms={dms}): {p}; run "
                f"data_prep/build_atom_graphs.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    na = int(a["num_atoms"])
    assert na == int(a["atom_to_residue"].numel()), f"{cid}: atom count mismatch"
    if na:
        assert int(a["atom_to_residue"].max()) < int(d["num_nodes"]), (
            f"{cid}: atom graph misaligned with residue graph (dms={dms})")
    for k in ("atom_pos", "atom_elem", "atom_to_residue",
              "atom_edge_index", "atom_edge_attr", "num_atoms"):
        d[k] = a[k]
    return d


def attach_esm(d: dict, cid: str, dms: bool, required: bool = False) -> dict:
    """Merge per-node ESM2 features (built by data_prep/build_esm_node_feats.py) into a
    residue-graph dict IN PLACE as `esm_feat[N, esm_dim]`, aligned to node order."""
    p = C.esm_node_dms_path(cid) if dms else C.esm_node_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"ESM node features missing for {cid} (dms={dms}): {p}; run "
                f"data_prep/build_esm_node_feats.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert int(a["esm_feat"].shape[0]) == int(d["num_nodes"]), (
        f"{cid}: ESM feat rows {a['esm_feat'].shape[0]} != num_nodes {d['num_nodes']} "
        f"(dms={dms})")
    d["esm_feat"] = a["esm_feat"]
    return d


class GraphDataset(Dataset):
    def __init__(self, cids: list[str], cache_dir: Path = C.GRAPH_CACHE,
                 with_atoms: bool = False, with_esm: bool = False):
        self.paths = [cache_dir / f"{c}.pt" for c in cids]
        self.paths = [p for p in self.paths if p.exists()]
        self.with_atoms = with_atoms
        self.with_esm = with_esm

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        d = torch.load(self.paths[i], map_location="cpu", weights_only=False)
        if self.with_atoms:
            attach_atoms(d, d["cid"], dms=False, required=True)
        if self.with_esm:
            attach_esm(d, d["cid"], dms=False, required=True)
        return d


def collate(items: list[dict]) -> dict:
    aa, side, pos, y, mask, batch = [], [], [], [], [], []
    eis, eas, cids = [], [], []
    # atom-level graph is optional and all-or-nothing within a batch (with_atoms is a
    # per-run global, so this is always uniform in practice).
    has_atoms = len(items) > 0 and all("atom_pos" in d for d in items)
    has_esm = len(items) > 0 and all("esm_feat" in d for d in items)
    a_pos, a_elem, a_eis, a_eas, a2r, a_batch = [], [], [], [], [], []
    esm = []
    off = atom_off = 0
    for k, d in enumerate(items):
        n = int(d["num_nodes"])
        aa.append(d["aa_idx"]); side.append(d["side"]); pos.append(d["pos"])
        y.append(d["y"]); mask.append(d["mask"])
        if d["edge_index"].numel():
            eis.append(d["edge_index"] + off)
        eas.append(d["edge_attr"])
        batch.append(torch.full((n,), k, dtype=torch.long))
        cids.append(d["cid"])
        if has_atoms:
            na = int(d["num_atoms"])
            a_pos.append(d["atom_pos"]); a_elem.append(d["atom_elem"])
            if d["atom_edge_index"].numel():
                a_eis.append(d["atom_edge_index"] + atom_off)     # offset atom node ids
            a_eas.append(d["atom_edge_attr"])
            a2r.append(d["atom_to_residue"] + off)                # offset by residue base
            a_batch.append(torch.full((na,), k, dtype=torch.long))
            atom_off += na
        if has_esm:
            esm.append(d["esm_feat"])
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
    if has_atoms:
        out.update(
            atom_pos=torch.cat(a_pos).float() if a_pos
            else torch.zeros((0, 3), dtype=torch.float32),
            atom_elem=torch.cat(a_elem) if a_elem
            else torch.zeros((0,), dtype=torch.long),
            atom_edge_index=torch.cat(a_eis, dim=1) if a_eis
            else torch.zeros((2, 0), dtype=torch.long),
            atom_edge_attr=torch.cat(a_eas, dim=0).float() if a_eas
            else torch.zeros((0, 2), dtype=torch.float32),
            atom_to_residue=torch.cat(a2r) if a2r
            else torch.zeros((0,), dtype=torch.long),
            atom_batch=torch.cat(a_batch) if a_batch
            else torch.zeros((0,), dtype=torch.long),
            num_atoms=atom_off,
        )
    if has_esm:
        out["esm_feat"] = (torch.cat(esm).float() if esm
                           else torch.zeros((0, C.ESM_DIM), dtype=torch.float32))
    return out


_TENSOR_KEYS = ("aa_idx", "side", "pos", "y", "mask", "edge_index",
                "edge_attr", "batch",
                "atom_pos", "atom_elem", "atom_edge_index", "atom_edge_attr",
                "atom_to_residue", "atom_batch", "esm_feat")


def to_device(batch: dict, device) -> dict:
    out = dict(batch)
    for k in _TENSOR_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)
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
                        verbose: bool = True, with_atoms: bool = False,
                        with_esm: bool = False) -> list[dict]:
    """Build DMS-validation graph items whose y/mask carry the DMS-derived 3-class
    labels (so the meta-learner can compute a DMS *loss*, not just metrics).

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
    for cid in val_cids:
        labs = by_cid.get(cid)
        if not labs:
            continue
        d = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        n = int(d["num_nodes"])
        y_dms = torch.zeros((n, n_targets), dtype=torch.long)
        mask_dms = torch.zeros((n, n_targets), dtype=torch.float32)
        used = 0
        for e in labs:
            mt = e.get("mt_aa", "A")
            if mode == "ala" and mt != "A":
                continue
            node = int(e["node_idx"])
            aa = int(e.get("aa_idx", C.AA_TO_IDX.get(mt, 0)))
            if not (0 <= node < n and 0 <= aa < n_targets):
                n_oob += 1
                continue
            y_dms[node, aa] = int(e["dms_class"])
            mask_dms[node, aa] = 1.0
            used += 1
        if used == 0:
            continue
        item = dict(d)                 # shallow copy; replace supervision only
        item["y"] = y_dms
        item["mask"] = mask_dms
        if with_atoms:                 # atoms needed by HierEGNN under functional_call
            attach_atoms(item, cid, dms=True, required=True)
        if with_esm:                   # ESM feats needed by EGNN(use_esm) under functional_call
            attach_esm(item, cid, dms=True, required=True)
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


class AbRankPairDataset(Dataset):
    """AbRank paired-affinity dataset for dG margin-ranking. Each CSV row pairs two
    complexes with Delta_log(KD)=log10(KD1)-log10(KD2). We keep rows where BOTH complexes
    resolve (name2cid) to a cached interface graph and Delta_log(KD)!=0. __getitem__ ->
    (graphA, graphB, y), y=Delta_log(KD) (real-valued; dG ~ log KD, higher = weaker binding).
    The trainer uses sign(y) for the margin-ranking loss and the magnitude for an optional
    auxiliary Huber regressing (dG_a - dG_b) toward y."""

    def __init__(self, csv_path, name2cid: dict, max_pairs: int = 0,
                 same_antigen_only: bool = False, with_esm: bool = False):
        import pandas as pd
        self.with_esm = with_esm
        df = pd.read_csv(csv_path, sep="\t", dtype=str).fillna("")
        self.pairs: list[tuple] = []
        n_unres = n_nograph = n_zero = n_diffag = 0
        for ab1, ag1, ab2, ag2, d in zip(df["Abname1"], df["Agname1"], df["Abname2"],
                                         df["Agname2"], df["Delta_log(KD)"]):
            if same_antigen_only and ag1 != ag2:
                n_diffag += 1; continue
            cidA = name2cid.get(f"{ab1}\t{ag1}"); cidB = name2cid.get(f"{ab2}\t{ag2}")
            if cidA is None or cidB is None:
                n_unres += 1; continue
            try:
                dv = float(d)
            except ValueError:
                continue
            if dv == 0.0:
                n_zero += 1; continue
            if not (C.abrank_graph_path(cidA).exists() and C.abrank_graph_path(cidB).exists()):
                n_nograph += 1; continue
            if with_esm and not (C.abrank_esm_node_path(cidA).exists()
                                 and C.abrank_esm_node_path(cidB).exists()):
                n_nograph += 1; continue
            self.pairs.append((cidA, cidB, dv))   # real Delta_log(KD); sign used for ranking
            if max_pairs and len(self.pairs) >= max_pairs:
                break
        self.stats = dict(kept=len(self.pairs), unresolved=n_unres,
                          no_graph=n_nograph, zero=n_zero, diff_antigen=n_diffag)

    def __len__(self) -> int:
        return len(self.pairs)

    def _load(self, cid):
        g = torch.load(C.abrank_graph_path(cid), map_location="cpu", weights_only=False)
        if self.with_esm:
            g["esm_feat"] = torch.load(C.abrank_esm_node_path(cid), map_location="cpu",
                                       weights_only=False)["esm_feat"]
        return g

    def __getitem__(self, i: int):
        cidA, cidB, y = self.pairs[i]
        return self._load(cidA), self._load(cidB), y


def collate_pairs(items: list) -> dict:
    """items: list of (gA, gB, y). Flatten the 2P graphs with the standard `collate`
    (so DGNet pools per-graph dG[2P]); record pair indices a/b and labels."""
    graphs, ys = [], []
    for gA, gB, y in items:
        graphs.append(gA); graphs.append(gB); ys.append(y)
    batch = collate(graphs)                       # 2P graphs, pair p at positions 2p, 2p+1
    P = len(items)
    batch["pair_a"] = torch.arange(0, 2 * P, 2, dtype=torch.long)
    batch["pair_b"] = torch.arange(1, 2 * P, 2, dtype=torch.long)
    batch["ylabel"] = torch.tensor(ys, dtype=torch.float32)   # real Delta_log(KD); sign() for ranking
    return batch


def class_counts(cids: list[str], n_classes: int = C.N_CLASSES,
                 cache_dir: Path = C.GRAPH_CACHE, mode: str = "all") -> list[int]:
    """Count labels per class over the active-mode masked grid (for focal-loss alpha)."""
    counts = [0] * n_classes
    for c in cids:
        p = cache_dir / f"{c}.pt"
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        m = mode_mask(d["mask"], mode).bool()
        for cls in d["y"][m].tolist():
            if 0 <= cls < n_classes:
                counts[cls] += 1
    return counts
