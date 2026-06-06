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


class GraphDataset(Dataset):
    def __init__(self, cids: list[str], cache_dir: Path = C.GRAPH_CACHE):
        self.paths = [cache_dir / f"{c}.pt" for c in cids]
        self.paths = [p for p in self.paths if p.exists()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        return torch.load(self.paths[i], map_location="cpu", weights_only=False)


def collate(items: list[dict]) -> dict:
    aa, side, pos, y, mask, batch = [], [], [], [], [], []
    eis, eas, cids = [], [], []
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
        off += n
    return {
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


_TENSOR_KEYS = ("aa_idx", "side", "pos", "y", "mask", "edge_index",
                "edge_attr", "batch")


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
                        verbose: bool = True) -> list[dict]:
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
