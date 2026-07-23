"""Graph dataset + flat-batch collate (no torch_geometric).

A batch concatenates the nodes of several graphs into one big graph: edge indices
are offset per graph and a `batch` vector records each node's graph id. The EGNN
operates on this flat graph directly; the per-node loss mask handles variable
labeling. Conceptually the per-graph view is (B, L, *); the flat view is (sum L, *).
"""
from __future__ import annotations

import random
import zlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

import config as C
import data_prep.ddg_sources as D    # src_*_path: route IF/mpnn to the ddg_sources namespace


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


def attach_esm(d: dict, cid: str, dms: bool, required: bool = False,
               source: str = "foldx") -> dict:
    """Merge per-node ESM2 features (built by data_prep/build_esm_node_feats.py) into a
    residue-graph dict IN PLACE as `esm_feat[N, esm_dim]`, aligned to node order.
    source='skempi' reads the SKEMPI-aligned cache (cache/skempi/esm_graphs); source='sbe'
    reads the SBE eval cache (cache/sbe_esm_graphs); source='general_protein' reads the
    general-PPI cache (cache/general_protein/esm_graphs); default/'dms' -> the train/DMS-eval
    node caches."""
    if source == "skempi":
        p = C.skempi_esm_node_path(cid)
    elif source == "sbe":
        p = C.sbe_esm_node_path(cid)
    elif source == "general_protein":
        p = C.gp_esm_node_path(cid)
    else:
        p = C.esm_node_dms_path(cid) if dms else C.esm_node_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"ESM node features missing for {cid} (dms={dms}, source={source}): {p}; "
                f"run data_prep/build_esm_node_feats.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert int(a["esm_feat"].shape[0]) == int(d["num_nodes"]), (
        f"{cid}: ESM feat rows {a['esm_feat'].shape[0]} != num_nodes {d['num_nodes']} "
        f"(dms={dms})")
    d["esm_feat"] = a["esm_feat"]
    return d


def attach_torsion(d: dict, cid: str, dms: bool, required: bool = False) -> dict:
    """Merge per-node torsion-angle features (build_torsion_node_feats.py) into a
    residue-graph dict IN PLACE as `tors_feat[N, 14]` (sin/cos of phi/psi/omega/chi1..chi4),
    aligned to node order."""
    p = C.torsion_node_dms_path(cid) if dms else C.torsion_node_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"torsion node features missing for {cid} (dms={dms}): {p}; "
                f"run data_prep/build_torsion_node_feats.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert int(a["tors_feat"].shape[0]) == int(d["num_nodes"]), (
        f"{cid}: torsion feat rows {a['tors_feat'].shape[0]} != num_nodes {d['num_nodes']} "
        f"(dms={dms})")
    d["tors_feat"] = a["tors_feat"]
    return d


def attach_bpf(d: dict, cid: str, dms: bool, required: bool = False) -> dict:
    """Merge per-node BIOPHYSICAL features (build_bpf_node_feats.py) into a residue-graph dict
    IN PLACE as `bpf_feat[N, 16]` (SASA/contacts/SSE/packing/physchem, fixed channel order =
    config.BPF_CHANNELS), aligned to node order. The model slices the active columns per bpf_groups."""
    p = C.bpf_node_dms_path(cid) if dms else C.bpf_node_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"bpf node features missing for {cid} (dms={dms}): {p}; "
                f"run data_prep/build_bpf_node_feats.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert int(a["bpf_feat"].shape[0]) == int(d["num_nodes"]), (
        f"{cid}: bpf feat rows {a['bpf_feat'].shape[0]} != num_nodes {d['num_nodes']} (dms={dms})")
    d["bpf_feat"] = a["bpf_feat"]
    return d


def attach_ab_plm(d: dict, cid: str, model: str, dms: bool, required: bool = False) -> dict:
    """Merge per-node antibody-PLM features (build_ab_plm_node_feats.py) IN PLACE as
    `ab_feat[N, D_model]` + `ab_mask[N]` (bool: True on antibody variable-domain nodes,
    which use the ab-PLM; False elsewhere -> the model uses esm_feat there)."""
    p = C.ab_plm_node_path(model, cid, dms)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"ab-PLM node features missing for {cid} (model={model}, dms={dms}): {p}; "
                f"run data_prep/build_ab_plm_node_feats.py")
        return d
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert int(a["ab_feat"].shape[0]) == int(d["num_nodes"]), (
        f"{cid}: ab_feat rows {a['ab_feat'].shape[0]} != num_nodes {d['num_nodes']} (dms={dms})")
    d["ab_feat"] = a["ab_feat"]
    d["ab_mask"] = a["ab_mask"]
    return d


def attach_mpnn(d: dict, cid: str, dms: bool, required: bool = False, path=None) -> dict:
    """Merge the FULL-complex ProteinMPNN encoder inputs (built by data_prep/build_mpnn_struct.py)
    into a residue-graph dict IN PLACE, as PER-GRAPH (not flattened/padded) tensors:
      mpnn_X[L,4,3] (N/CA/C/O), mpnn_residue_idx[L], mpnn_chain_enc[L], mpnn_mask[L],
      mpnn_node_to_full[N]  -- each graph node's row in the full structure, via
      seq_map[(node_chain, node_label_seq)].
    `dms` is accepted for signature symmetry: the struct cache is graph-order-agnostic
    (node_to_full is recomputed from THIS graph's node_chain/node_label_seq), so one cache
    serves both train and DMS-eval graph node sets. `path` overrides the cache location
    (default C.mpnn_struct_path(cid)) so a separate namespace (e.g. ddg_sources) can be read."""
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


def attach_if(d: dict, cid: str, dms: bool, required: bool = False,
              want_unbound: bool = True, path=None) -> dict:
    """Merge ProteinMPNN inverse-folding per-residue log-probs (data_prep/build_if_logits.py)
    into a residue-graph dict IN PLACE, gathered to GRAPH-NODE order like esm_feat:
      if_bound[N,20]    log P(aa | full-complex structure)  (partner context included)
      if_unbound[N,20]  log P(aa | chain-alone structure)   (optional; want_unbound)
    Column j == log P(AA_ORDER[j]) (ProteinMPNN's first 20 letters == config.AA_ORDER). Nodes
    absent from the structure seq_map keep a zero row (their labels are masked elsewhere, same
    as attach_mpnn). One cache serves both train and DMS-eval graph node sets. `path` overrides
    the cache location (default C.if_logits_path(cid)) for a separate namespace (e.g. ddg_sources)."""
    p = path if path is not None else C.if_logits_path(cid)
    if not p.exists():
        if required:
            raise FileNotFoundError(
                f"if_logits missing for {cid}: {p}; run data_prep/build_if_logits.py")
        return d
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


def attach_voxel(d: dict, cid: str, dms: bool, required: bool = False,
                 voxel_ch: int = 5, voxel_d: int = 16) -> dict:
    """Merge the local-environment voxel grids (data_prep/build_voxel_grids.py) into a residue-graph dict
    IN PLACE, gathered to GRAPH-NODE order: voxel[N, voxel_ch, D, D, D]. Cache is a dict
    {(chain, resseq): float16 grid}; one cache serves both train and DMS-eval node sets. Nodes absent from
    the cache keep a zero grid (their labels are masked elsewhere)."""
    p = C.CACHE_DIR / "voxel_grids" / f"{cid}.pt"
    if not p.exists():
        if required:
            raise FileNotFoundError(f"voxel grids missing for {cid}: {p}; run data_prep/build_voxel_grids.py")
        return d
    grids = torch.load(p, map_location="cpu", weights_only=False)
    n = int(d["num_nodes"])
    vox = torch.zeros(n, voxel_ch, voxel_d, voxel_d, voxel_d, dtype=torch.float16)
    for i in range(n):
        g = grids.get((d["node_chain"][i], int(d["node_label_seq"][i])))
        if g is not None:
            vox[i] = g
    d["voxel"] = vox
    return d


_SAT_REG: dict | None = None            # lazily-loaded FoldX saturation ΔΔG map (reg targets)


def _sat_reg_map() -> dict:
    """{cid: {(chain,label_seq): {aa_idx: ddG}}} from the FoldX saturation TSV, loaded once.
    Provides the continuous ΔΔG regression targets aligned to GRAPH_CACHE nodes."""
    global _SAT_REG
    if _SAT_REG is None:
        from data_prep.prepare_graphs import load_saturation, load_alanine
        _SAT_REG = load_saturation() if C.DDG_SAT_TSV.exists() else load_alanine()
    return _SAT_REG


class GraphDataset(Dataset):
    def __init__(self, cids: list[str], cache_dir: Path = C.GRAPH_CACHE,
                 with_atoms: bool = False, with_esm: bool = False,
                 with_ab_plm: bool = False, ab_plm_model: str = "",
                 with_torsion: bool = False, with_bpf: bool = False, source: str = "foldx",
                 reg_target: bool = False, with_mpnn: bool = False,
                 with_if: bool = False, if_unbound: bool = False,
                 with_voxel: bool = False,
                 cache_map: "dict | None" = None,
                 esm_source_map: "dict | None" = None,
                 mix_cache: "Path | None" = None, mix_prob: float = 0.0, mix_seed: int = 0,
                 mix_caches: "list | None" = None, crowd_teachers: "list | None" = None,
                 src_route_map: "dict | None" = None):
        # cache_map (cid -> graph dir) overrides the single cache_dir, so a UNION of graph
        # sources (e.g. SAbDab graphs_reg + general_protein graphs_reg) can be loaded; cids are
        # disjoint. esm_source_map (cid -> attach_esm source) routes ESM per cid for the union.
        if cache_map is not None:
            self.paths = [cache_map[c] / f"{c}.pt" for c in cids
                          if (cache_map[c] / f"{c}.pt").exists()]
        else:
            self.paths = [cache_dir / f"{c}.pt" for c in cids]
            self.paths = [p for p in self.paths if p.exists()]
        # foldx+baddg: alternate label cache (structurally identical, y/mask differ). When _mixing,
        # __getitem__ picks BA-DDG vs FoldX per (mix_seed, epoch, cid) deterministically (worker-safe).
        self.mix_cache = mix_cache
        self.mix_prob = float(mix_prob)
        self.mix_seed = int(mix_seed)
        self.epoch = 0
        self._mixing = False              # gate: only the TRAIN pass mixes; eval pass stays FoldX
        self.mix_avail: dict[str, bool] = {}
        if mix_cache is not None and self.mix_prob > 0.0:
            self.mix_avail = {p.stem: (mix_cache / f"{p.stem}.pt").exists() for p in self.paths}
        # multi-source UNIFORM mix (label_source=foldx+baddg+promptddg): per (epoch,cid) pick
        # uniformly among [base FoldX] + each available alt pseudo-label cache. Availability is
        # precomputed ONCE here (not per __getitem__) to avoid per-step filesystem stat storms.
        self.mix_caches = mix_caches
        self.mix_avail_multi: dict[str, list] = {}
        if mix_caches:
            for p in self.paths:
                cid = p.stem
                av = [p] + [mc / f"{cid}.pt" for mc in mix_caches if (mc / f"{cid}.pt").exists()]
                self.mix_avail_multi[cid] = av
        # crowd layer: ordered list of teacher cache dirs [base(FoldX), baddg, promptddg, p1pred].
        # When _mixing, __getitem__ loads ALL available teachers' y/mask (stacked [N,K,20]) instead
        # of switching to ONE -- every teacher supervises every cell (via the per-teacher affine).
        # Availability precomputed ONCE (file existence per teacher per cid) to avoid per-step stats.
        self.crowd_teachers = crowd_teachers
        self.crowd_avail: dict[str, list] = {}
        if crowd_teachers:
            for p in self.paths:
                cid = p.stem
                self.crowd_avail[cid] = [(cd / f"{cid}.pt").exists() for cd in crowd_teachers]
        self.with_atoms = with_atoms
        self.with_esm = with_esm
        self.with_ab_plm = with_ab_plm
        self.ab_plm_model = ab_plm_model
        self.with_torsion = with_torsion
        self.with_bpf = with_bpf        # per-node biophysical features (EGNN.bpf_proj)
        self.with_mpnn = with_mpnn      # ProteinMPNN-encoder backbone: attach full-complex struct
        self.with_if = with_if          # ProteinMPNN inverse-folding log-prob node feature
        self.if_unbound = if_unbound    # also attach chain-alone (unbound) log-probs
        self.with_voxel = with_voxel    # local-environment voxel grids (voxel 3D-CNN arm)
        self.source = source            # "foldx" | "skempi" -> which ESM node cache
        self.esm_source_map = esm_source_map   # cid -> source (union); None -> use self.source
        self.src_route_map = src_route_map     # cid -> "ddgsrc" routes IF/mpnn to the ddg_sources namespace
        self.reg_target = reg_target    # regression: replace class y with continuous ΔΔG

    def __len__(self) -> int:
        return len(self.paths)

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def _coin(self, cid: str) -> float:
        # deterministic, process/worker-independent (zlib.crc32 + random.Random(int) are NOT
        # affected by PYTHONHASHSEED, unlike builtin hash); re-draws per (mix_seed, epoch, cid).
        key = f"{self.mix_seed}|{self.epoch}|{cid}".encode("utf-8")
        return random.Random(zlib.crc32(key)).random()

    def __getitem__(self, i: int) -> dict:
        path = self.paths[i]
        if self._mixing and self.mix_caches:
            cid = path.stem                        # foldx+baddg+promptddg: per-epoch per-cid UNIFORM pick
            av = self.mix_avail_multi.get(cid)     # [base] + available alt caches (>=1)
            if av and len(av) > 1:
                path = av[min(int(self._coin(cid) * len(av)), len(av) - 1)]
        elif self._mixing and self.mix_cache is not None and self.mix_prob > 0.0:
            cid = path.stem                        # foldx+baddg: per-epoch per-cid label-source coin
            if self.mix_avail.get(cid, False) and self._coin(cid) < self.mix_prob:
                path = self.mix_cache / f"{cid}.pt"   # use BA-DDG labels (same structure, y/mask differ)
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
        if self._mixing and self.crowd_teachers:
            # crowd layer: stack ALL available teachers' (y, mask) -> [N,K,20]; missing teacher -> mask 0.
            # Masks are bit-identical across teachers (verified), so mask_multi[:,k] = that teacher's mask
            # if its file exists else all-zero (no gradient). Loaded only in the train pass (_mixing).
            n, T = int(d["num_nodes"]), C.N_TARGETS
            av = self.crowd_avail.get(d["cid"], [])
            K = len(self.crowd_teachers)
            ym = torch.zeros((n, K, T), dtype=torch.float32)
            mm = torch.zeros((n, K, T), dtype=torch.float32)
            for k, cd in enumerate(self.crowd_teachers):
                if k < len(av) and av[k]:
                    g = torch.load(cd / f"{d['cid']}.pt", map_location="cpu", weights_only=False)
                    ym[:, k, :] = g["y"].float()
                    mm[:, k, :] = g["mask"].float()
            d = dict(d); d["y_multi"] = ym; d["mask_multi"] = mm
        if self.with_atoms:
            attach_atoms(d, d["cid"], dms=False, required=True)
        if self.with_esm:
            src = (self.esm_source_map.get(d["cid"], self.source)
                   if self.esm_source_map else self.source)
            attach_esm(d, d["cid"], dms=(src == "dms"), required=True, source=src)
        if self.with_ab_plm:
            attach_ab_plm(d, d["cid"], self.ab_plm_model, dms=False, required=True)
        if self.with_torsion:
            attach_torsion(d, d["cid"], dms=False, required=True)
        if self.with_bpf:
            attach_bpf(d, d["cid"], dms=False, required=True)
        route = self.src_route_map.get(d["cid"]) if self.src_route_map else None
        if self.with_mpnn:
            mp = D.src_mpnn_path(d["cid"]) if route == "ddgsrc" else None
            attach_mpnn(d, d["cid"], dms=False, required=True, path=mp)
        if self.with_if:
            src = (self.esm_source_map.get(d["cid"], self.source)
                   if self.esm_source_map else self.source)
            ip = D.src_if_path(d["cid"]) if route == "ddgsrc" else None
            attach_if(d, d["cid"], dms=(src == "dms"), required=True,
                      want_unbound=self.if_unbound, path=ip)
        if self.with_voxel:
            attach_voxel(d, d["cid"], dms=(self.source == "dms"), required=True)
        return d


def collate(items: list[dict]) -> dict:
    aa, side, pos, y, mask, batch = [], [], [], [], [], []
    eis, eas, cids = [], [], []
    # atom-level graph is optional and all-or-nothing within a batch (with_atoms is a
    # per-run global, so this is always uniform in practice).
    has_atoms = len(items) > 0 and all("atom_pos" in d for d in items)
    has_esm = len(items) > 0 and all("esm_feat" in d for d in items)
    has_ab_plm = len(items) > 0 and all("ab_feat" in d for d in items)
    has_torsion = len(items) > 0 and all("tors_feat" in d for d in items)
    has_bpf = len(items) > 0 and all("bpf_feat" in d for d in items)
    has_mpnn = len(items) > 0 and all("mpnn_X" in d for d in items)
    has_if = len(items) > 0 and all("if_bound" in d for d in items)
    has_if_unbound = has_if and all("if_unbound" in d for d in items)
    has_voxel = len(items) > 0 and all("voxel" in d for d in items)      # voxel 3D-CNN arm
    has_multi = len(items) > 0 and all("y_multi" in d for d in items)   # crowd layer per-teacher labels
    has_rank = len(items) > 0 and any("rank_mask" in d for d in items)  # ddgsrc within-complex ranking cells
    y_multi, mask_multi = [], []
    rmask, bind = [], []
    a_pos, a_elem, a_eis, a_eas, a2r, a_batch = [], [], [], [], [], []
    esm = []
    ab_feat, ab_mask = [], []
    tors = []
    bpf = []
    if_b, if_u = [], []
    vox = []
    # ProteinMPNN encoder inputs stay PER-GRAPH lists (kNN is intra-structure; node_to_full
    # indexes into each graph's OWN full structure, so no flat offsetting). The model loops
    # graphs in this same order, so gathered features align with the flat node arrays.
    m_X, m_ridx, m_cenc, m_mask, m_n2f = [], [], [], [], []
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
        if has_ab_plm:
            ab_feat.append(d["ab_feat"]); ab_mask.append(d["ab_mask"])
        if has_torsion:
            tors.append(d["tors_feat"])
        if has_bpf:
            bpf.append(d["bpf_feat"])
        if has_if:
            if_b.append(d["if_bound"])
            if has_if_unbound:
                if_u.append(d["if_unbound"])
        if has_voxel:
            vox.append(d["voxel"])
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
    if has_ab_plm:
        out["ab_feat"] = torch.cat(ab_feat).float()
        out["ab_mask"] = torch.cat(ab_mask).bool()
    if has_torsion:
        out["tors_feat"] = (torch.cat(tors).float() if tors
                            else torch.zeros((0, C.TORSION_DIM), dtype=torch.float32))
    if has_bpf:
        out["bpf_feat"] = (torch.cat(bpf).float() if bpf
                           else torch.zeros((0, C.BPF_DIM), dtype=torch.float32))
    if has_if:
        out["if_bound"] = (torch.cat(if_b).float() if if_b
                           else torch.zeros((0, 20), dtype=torch.float32))
        if has_if_unbound:
            out["if_unbound"] = (torch.cat(if_u).float() if if_u
                                 else torch.zeros((0, 20), dtype=torch.float32))
    if has_voxel:
        out["voxel"] = torch.cat(vox)             # [Ntot, C, D, D, D] float16
    if has_mpnn:                                  # per-graph lists (NOT concatenated)
        out["mpnn_X"] = m_X
        out["mpnn_residue_idx"] = m_ridx
        out["mpnn_chain_enc"] = m_cenc
        out["mpnn_mask"] = m_mask
        out["mpnn_node_to_full"] = m_n2f
    return out


_TENSOR_KEYS = ("aa_idx", "side", "pos", "y", "mask", "edge_index",
                "edge_attr", "batch",
                "atom_pos", "atom_elem", "atom_edge_index", "atom_edge_attr",
                "atom_to_residue", "atom_batch", "esm_feat", "ab_feat", "ab_mask",
                "tors_feat", "bpf_feat", "if_bound", "if_unbound", "voxel", "y_multi", "mask_multi",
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
                        verbose: bool = True, with_atoms: bool = False,
                        with_esm: bool = False, with_ab_plm: bool = False,
                        ab_plm_model: str = "", with_torsion: bool = False,
                        with_bpf: bool = False,
                        with_mpnn: bool = False, with_if: bool = False, if_unbound: bool = False,
                        with_voxel: bool = False,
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
        if with_atoms:                 # atoms needed by HierEGNN under functional_call
            attach_atoms(item, cid, dms=True, required=True)
        if with_esm:                   # ESM feats needed by EGNN(use_esm) under functional_call
            attach_esm(item, cid, dms=not skempi, required=True,
                       source="skempi" if skempi else "foldx")
        if with_ab_plm:                # ab-PLM feats needed by EGNN(use_ab_plm)
            attach_ab_plm(item, cid, ab_plm_model, dms=True, required=True)
        if with_torsion:               # torsion feats needed by EGNN(use_torsion)
            attach_torsion(item, cid, dms=not skempi, required=True)
        if with_bpf:                   # biophysical feats needed by EGNN(use_bpf)
            attach_bpf(item, cid, dms=not skempi, required=True)
        if with_mpnn:                  # full-complex struct needed by MPNNDist
            attach_mpnn(item, cid, dms=not skempi, required=True)
        if with_if:                    # IF log-probs needed by EGNN(use_if)
            attach_if(item, cid, dms=not skempi, required=True, want_unbound=if_unbound)
        if with_voxel:                 # local-environment grids needed by VoxelCNN
            attach_voxel(item, cid, dms=not skempi, required=True)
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
