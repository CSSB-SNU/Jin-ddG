"""Pure-PyTorch E(n)-equivariant GNN (Satorras et al., 2021) for residue-wise,
per-target-AA ddG prediction (n_classes selects ord3=3 / reg=1 / distogram=32). No
torch_geometric / torch_scatter dependency --
message aggregation uses Tensor.index_add_, so a flat (concatenated) batch with
offset edge indices works out of the box.

Input is one (batched) interface graph:
  aa_idx    [N]        amino-acid index 0..20 (X=20)        -> embedding
  side      [N]        0=antibody, 1=antigen                -> embedding
  pos       [N, 3]     CA coordinates (Angstrom)
  edge_index[2, E]     bidirectional edges (row=src, col=dst)
  edge_attr [E, 2]     [min_nonH_dist (A), is_inter (0/1)]
Output:
  logits    [N, n_targets, n_classes]   per-residue, per-target-AA logits
                                        (n_targets=20 = the AA_ORDER axis, WT slot masked;
                                         n_classes=3 ord3 / 1 reg / 32 distogram)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


class LoRALinear(nn.Linear):
    """nn.Linear + a trainable low-rank adapter (Hu et al. 2021). Subclasses nn.Linear so the base
    `weight`/`bias` keep their ORIGINAL state-dict names -> a pretrained (non-LoRA) checkpoint loads
    straight in by name (strict=False), and the adapter (lora_A/lora_B) starts as a no-op (B=0 ->
    Δ=0) so the warm-started model == the base at step 0. Only lora_A/lora_B are trained; the base
    weight/bias are frozen -> the pretrained representation is preserved (catastrophic-forgetting
    mitigation). Δ = (dropout(x) @ A^T) @ B^T * (alpha/r)."""

    @classmethod
    def from_linear(cls, lin: nn.Linear, r: int, alpha: float, dropout: float = 0.0) -> "LoRALinear":
        obj = cls(lin.in_features, lin.out_features, bias=lin.bias is not None)
        obj.weight = lin.weight                          # REUSE base params (loaded from ckpt) ...
        obj.bias = lin.bias
        obj.weight.requires_grad_(False)                 # ... and freeze them
        if obj.bias is not None:
            obj.bias.requires_grad_(False)
        obj.r = int(r)
        obj.scaling = float(alpha) / float(r)
        obj.lora_A = nn.Parameter(torch.zeros(r, lin.in_features))
        obj.lora_B = nn.Parameter(torch.zeros(lin.out_features, r))
        nn.init.kaiming_uniform_(obj.lora_A, a=5 ** 0.5)  # A random, B zero -> Δ starts exactly 0
        obj.lora_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        delta = (self.lora_drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base + delta * self.scaling


def inject_lora(model: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                targets: str = "all") -> int:
    """Replace targeted nn.Linear submodules of `model` with LoRALinear IN PLACE. `targets`:
    'all' (every nn.Linear), or a comma list of module-name prefixes to match ('layers','head',
    'if_proj', ...). Returns the number of layers adapted."""
    want = None if targets == "all" else [t.strip() for t in targets.split(",") if t.strip()]

    def match(qualified: str) -> bool:
        return want is None or any(qualified == w or qualified.startswith(w + ".") for w in want)

    n = 0
    for mod_name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                qualified = f"{mod_name}.{child_name}" if mod_name else child_name
                if match(qualified):
                    setattr(module, child_name, LoRALinear.from_linear(child, r, alpha, dropout))
                    n += 1
    return n


def _mlp(sizes: list[int], act=nn.SiLU, last_act=False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class EGNNLayer(nn.Module):
    """One EGNN message-passing layer. Updates node features h and (optionally)
    coordinates x; both are E(3)-invariant / equivariant respectively because the
    only geometric input is the squared inter-node distance."""

    def __init__(self, dim: int, edge_dim: int, update_coords: bool = True,
                 dist_scale: float = 0.1):
        super().__init__()
        self.update_coords = update_coords
        self.dist_scale = dist_scale  # scales squared distance into a sane range
        # edge MLP input: [h_i, h_j, scaled_dist2, edge_attr]
        self.edge_mlp = _mlp([2 * dim + 1 + edge_dim, dim, dim], last_act=True)
        self.node_mlp = _mlp([2 * dim, dim, dim])
        if update_coords:
            # last linear initialised small -> coordinate updates start near 0
            self.coord_mlp = _mlp([dim, dim, 1])
            nn.init.zeros_(self.coord_mlp[-1].weight)
            nn.init.zeros_(self.coord_mlp[-1].bias)

    def forward(self, h, x, edge_index, edge_attr, batch=None):
        row, col = edge_index[0], edge_index[1]          # src, dst
        rel = x[row] - x[col]                             # [E,3]
        dist2 = (rel * rel).sum(-1, keepdim=True)         # [E,1]
        edge_in = torch.cat(
            [h[row], h[col], dist2 * self.dist_scale, edge_attr], dim=-1)
        m = self.edge_mlp(edge_in)                        # [E,dim] messages

        # aggregate messages onto destination nodes (sum).
        # NOTE: out-of-place index_add (no trailing underscore) -- numerically
        # IDENTICAL to the in-place scatter-add, but keeps the double-backward graph
        # clean for the meta-learning reweighter (Ren et al. 2018, create_graph=True).
        # Do NOT revert to index_add_ (in-place can break second-order autograd).
        agg = torch.zeros_like(h).index_add(0, col, m)
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))

        if self.update_coords:
            w = self.coord_mlp(m)                         # [E,1]
            # normalise relative vector so far-apart CA pairs don't dominate.
            # NOTE: sqrt(dist2+1), NOT sqrt(dist2)+1 -- the latter has an INFINITE
            # gradient at dist2=0 (coincident nodes) and produces NaN grads. Adding
            # the 1 INSIDE the sqrt keeps the argument >=1 so the backward is bounded.
            trans = (rel / (dist2 + 1.0).sqrt()) * w      # [E,3]
            # out-of-place scatter-add (see note above) for clean double-backward
            x_agg = torch.zeros_like(x).index_add(0, col, trans)
            # mean over in-degree for stability
            deg = h.new_zeros(h.shape[0]).index_add(
                0, col, torch.ones_like(col, dtype=h.dtype)).clamp(min=1.0)
            x = x + x_agg / deg.unsqueeze(-1)
        return h, x


class EGNN(nn.Module):
    """Per-residue ddG-class predictor. The head emits one 3-class distribution per
    target amino acid: output [N, n_targets, n_classes]. With n_targets=20 the axis
    is the fixed AA_ORDER; column 0 = alanine. (n_targets=1 reduces to the old
    alanine-only [N,1,3] head.)"""

    def __init__(self, dim: int = 128, n_layers: int = 4, edge_dim: int = 2,
                 update_coords: bool = True, dropout: float = 0.1,
                 gnn_type: str = "egnn",
                 n_targets: int = C.N_TARGETS, n_classes: int = C.N_CLASSES,
                 target_aware_head: bool = False,
                 use_esm: bool = False, esm_dim: int = C.ESM_DIM,
                 use_ab_plm: bool = False, ab_plm_dim: int = 0, ab_plm_model: str = "",
                 use_torsion: bool = False, torsion_dim: int = C.TORSION_DIM,
                 use_bpf: bool = False, bpf_groups: str = "all", bpf_dim: int = C.BPF_DIM,
                 use_if: bool = False, if_unbound: bool = False,
                 use_ifddg: bool = False,
                 use_dg_head: bool = False, dg_pool: str = "attn",
                 dg_att_dim: int = 64,
                 pool_readout: bool = False, pool_readout_pool: str = "mean",
                 use_sgn_head: bool = False, lws: bool = False,
                 use_crowd_layer: bool = False, crowd_transform: str = "SB",
                 crowd_pertarget: bool = False, num_teachers: int = 4):
        super().__init__()
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.lws = lws                                # LWS (Kang 2020): per-bin logit scale
        self.target_aware_head = target_aware_head    # reserved; plain head for now
        self.use_esm = use_esm
        self.use_torsion = use_torsion
        self.use_bpf = use_bpf
        self.bpf_groups = bpf_groups                  # which BPF channel groups (eval-time metadata)
        self.use_ab_plm = use_ab_plm
        self.use_if = use_if                          # ProteinMPNN inverse-folding log-prob node feat
        self.if_unbound = if_unbound                  # also concat chain-alone (unbound) log-probs
        self.use_ifddg = use_ifddg                    # eq.(8) IF-derived binding ΔΔG [N,20] node feat
        self.ab_plm_model = ab_plm_model              # which ab-PLM cache to load (eval-time metadata)
        self.use_dg_head = use_dg_head
        self.dg_pool = dg_pool
        self.pool_readout = pool_readout
        self.pool_readout_pool = pool_readout_pool
        self.use_sgn_head = use_sgn_head
        self.aa_embed = nn.Embedding(C.N_AA, dim)
        self.side_embed = nn.Embedding(2, dim)
        if use_esm:                                   # ESM2 per-residue features -> node init
            self.esm_proj = nn.Linear(esm_dim, dim)
        if use_ab_plm:                                # antibody-LM features on ab V-domain nodes
            if not use_esm:
                raise ValueError("use_ab_plm requires use_esm (antigen nodes use ESM2)")
            self.ab_proj = nn.Linear(ab_plm_dim, dim)
        if use_torsion:                               # per-node backbone+sidechain torsion feats
            self.tors_proj = nn.Linear(torsion_dim, dim)
        if use_bpf:                                   # per-node biophysical feats, sliced to bpf_groups
            cols = C.bpf_select_cols(bpf_groups)      # channel indices into the 16-wide bpf_feat cache
            # buffer (moves with .to(device), persistent=False -> derived from bpf_groups, not in state_dict)
            self.register_buffer("bpf_cols", torch.tensor(cols, dtype=torch.long), persistent=False)
            self.bpf_proj = nn.Linear(len(cols), dim)
            # zero-init -> the added feature contributes 0 at step 0, so a warm-started model is
            # IDENTICAL to the baseline at init and learns the bpf residual from there (same trick as
            # coord_mlp / var_head / LoRA-B here). Gradients still flow (dL/dW = dL/dh . bpf^T != 0).
            nn.init.zeros_(self.bpf_proj.weight)
            nn.init.zeros_(self.bpf_proj.bias)
        if use_if:                                    # IF log-probs [N,20] (+[N,20] unbound) -> node
            self.if_proj = nn.Linear(20 * (2 if if_unbound else 1), dim)
        if use_ifddg:                                 # eq.(8) IF-derived ΔΔG [N,20] -> node (own proj)
            if not (use_if and if_unbound):
                raise ValueError("use_ifddg requires use_if and if_unbound (needs bound & unbound logits)")
            self.ddg_proj = nn.Linear(20, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.gnn_type = gnn_type
        if gnn_type == "egnn":
            self.layers = nn.ModuleList(
                EGNNLayer(dim, edge_dim, update_coords=update_coords)
                for _ in range(n_layers))
        else:                                          # GIN/GCN/GAT: coordinate-invariant (x unchanged)
            from .gnn_variants import LAYERS
            if gnn_type not in LAYERS:
                raise ValueError(f"unknown gnn_type={gnn_type!r} (egnn|{'|'.join(LAYERS)})")
            self.layers = nn.ModuleList(LAYERS[gnn_type](dim, edge_dim) for _ in range(n_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, n_targets * n_classes),     # plain multi-head
        )
        if lws:                                        # decoupled phase-2: per-ΔΔG-bin logit scale
            self.lws_scale = nn.Parameter(torch.ones(n_classes))
        # graph-level dG head: pool node embeddings -> one SCALAR binding-strength score
        # per graph (trained by margin ranking; higher = weaker binding / larger Kd).
        # Pooling mirrors DGNet (segment-softmax attention, double-backward-safe).
        if use_dg_head:
            if dg_pool == "attn":
                self.dg_att_gate = nn.Sequential(nn.Linear(dim, dg_att_dim), nn.Tanh(),
                                                 nn.Linear(dg_att_dim, 1))
                self.dg_att_val = nn.Linear(dim, dim)
            self.dg_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(dim, 1),                     # [B] scalar dG score
            )
        # pooled readout: each mutation predicted from the graph-pooled vector g (broadcast
        # to its node) concatenated with the pre-EGNN per-residue identity h0 -> [N,20,3].
        # Same head shape as `head` but 2*dim input. Separate attn params (ro_*) so the
        # readout pool never collides with the dG head's pool.
        if pool_readout:
            if pool_readout_pool == "attn":
                self.ro_att_gate = nn.Sequential(nn.Linear(dim, dg_att_dim), nn.Tanh(),
                                                 nn.Linear(dg_att_dim, 1))
                self.ro_att_val = nn.Linear(dim, dim)
            self.pool_head = nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(dim, n_targets * n_classes),
            )
        # SGN heteroscedastic head: per-cell log-variance [N, n_targets] for the Gaussian-NLL
        # loss reweighting (Englesson & Azizpour 2024). Final layer zero-init so logσ²≈0 (σ²≈1)
        # initially -> early NLL ≈ ½·L2 (attenuation off), then learns to down-weight noisy cells.
        if use_sgn_head:
            self.var_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(dim, n_targets),
            )
            nn.init.zeros_(self.var_head[-1].weight)
            nn.init.zeros_(self.var_head[-1].bias)
        # Crowd layer (Rodrigues & Pereira, AAAI-18), regression variant, LABEL-side form: per-teacher
        # affine f_t(z)=s_t·z+b_t is applied by INVERTING on each teacher's label at loss time
        # (y_corrected_t = (y_t - b_t)/s_t) so the shared bottleneck z (distogram) is scored against a
        # scale/shift-aligned target. Identity init (s=1 via log_scale=0, b=0) -> at start reduces to
        # scoring z against every raw teacher label. Test-time uses z directly (crowd layer removed).
        # transform: "S"=scale only, "B"=bias only (paper's best for regression), "SB"=both. Scalar per
        # teacher by default (paper warns over-parametrization); per-target -> 20-vector per teacher.
        self.use_crowd_layer = use_crowd_layer
        if use_crowd_layer:
            assert crowd_transform in ("S", "B", "SB"), crowd_transform
            self.crowd_transform = crowd_transform
            self.num_teachers = int(num_teachers)
            P = n_targets if crowd_pertarget else 1
            self.crowd_log_scale = nn.Parameter(torch.zeros(self.num_teachers, P))  # s_t = exp(·), init 1
            self.crowd_bias = nn.Parameter(torch.zeros(self.num_teachers, P))       # b_t, init 0

    def crowd_correct(self, y: torch.Tensor, t: int) -> torch.Tensor:
        """Affine-invert teacher t's label [N,20] to the shared frame: (y - b_t)/s_t. Broadcasts a
        scalar (P=1) or per-target (P=20) parameter over the 20-AA axis. s_t clamped positive."""
        b = self.crowd_bias[t]                                   # [P]
        s = self.crowd_log_scale[t].clamp(-4.0, 4.0).exp()       # [P] positive scale
        if self.crowd_transform == "B":
            return y - b
        if self.crowd_transform == "S":
            return y / s
        return (y - b) / s

    def _node_init(self, batch: dict) -> torch.Tensor:
        """Pre-EGNN per-node encoding [N, dim]: aa/side embedding + optional ESM/ab-PLM/torsion
        features, layer-normed. This is the per-residue identity (no message passing yet)."""
        h = self.aa_embed(batch["aa_idx"]) + self.side_embed(batch["side"])
        if self.use_ab_plm:
            # ab V-domain nodes -> antibody-LM projection; all other nodes -> ESM2.
            esm_c = self.esm_proj(batch["esm_feat"])
            ab_c = self.ab_proj(batch["ab_feat"])
            h = h + torch.where(batch["ab_mask"].unsqueeze(-1), ab_c, esm_c)
        elif self.use_esm:
            h = h + self.esm_proj(batch["esm_feat"])
        if self.use_torsion:                          # additive torsion-angle node features
            h = h + self.tors_proj(batch["tors_feat"])
        if self.use_bpf:                              # additive biophysical node features (sliced cols)
            h = h + self.bpf_proj(batch["bpf_feat"].index_select(1, self.bpf_cols))
        if self.use_if:                               # additive inverse-folding log-prob features
            if_feat = (torch.cat([batch["if_bound"], batch["if_unbound"]], dim=-1)
                       if self.if_unbound else batch["if_bound"])
            h = h + self.if_proj(if_feat)
        if self.use_ifddg:                            # eq.(8) IF-derived binding ΔΔG [N,20]
            dllr = batch["if_bound"] - batch["if_unbound"]     # per-AA binding log-LR
            wt = batch["aa_idx"].clamp(0, 19).unsqueeze(-1)    # WT col (X->clamp; label masked)
            ddg = -C.RT * (dllr - dllr.gather(1, wt))          # [N,20]; WT col == 0
            h = h + self.ddg_proj(ddg)
        return self.in_norm(h)

    def encode(self, batch: dict, return_init: bool = False):
        """Per-node embeddings [N, dim] (everything up to, but not including, the head).
        Used by DGNet to pool node embeddings into a graph-level dG. With return_init=True
        also returns the pre-EGNN node encoding h0 (for the pooled readout)."""
        h0 = self._node_init(batch)
        h = h0
        x = batch["pos"]
        ei = batch["edge_index"]
        ea = batch["edge_attr"]
        bidx = batch.get("batch")                        # per-node graph id (transformer needs it)
        for layer in self.layers:
            h, x = layer(h, x, ei, ea, batch=bidx)
        return (h, h0) if return_init else h

    def _pool_nodes(self, h: torch.Tensor, batch: dict, pool: str,
                    gate: nn.Module | None = None, val: nn.Module | None = None) -> torch.Tensor:
        """Pool per-node embeddings h[N,dim] -> per-graph vector g[B,dim]. Out-of-place
        segment ops (double-backward-safe). b = batch["batch"] is the per-node graph id;
        B = len(batch["cids"]). pool="attn" uses the given gate/val modules."""
        b = batch["batch"]
        B = len(batch["cids"])
        if pool == "attn":
            z = gate(h).squeeze(-1)                    # [N] attention logit
            zmax = z.new_full((B,), float("-inf")).scatter_reduce(
                0, b, z, reduce="amax", include_self=False)        # [B] per-graph max
            ez = (z - zmax[b]).exp()                   # [N] stable softmax numerator
            den = ez.new_zeros(B).index_add(0, b, ez)              # [B] per-graph sum
            a = ez / den[b].clamp_min(1e-9)            # [N] attention weights (sum 1/graph)
            v = val(h)                                 # [N, dim]
            return v.new_zeros(B, v.shape[1]).index_add(0, b, a.unsqueeze(-1) * v)  # [B,dim]
        g = h.new_zeros(B, h.shape[1]).index_add(0, b, h)          # sum
        if pool == "mean":
            deg = h.new_zeros(B).index_add(0, b, torch.ones(h.shape[0], device=h.device))
            g = g / deg.clamp_min(1.0).unsqueeze(-1)
        return g

    def pool_graph(self, h: torch.Tensor, batch: dict) -> torch.Tensor:
        """Pool node embeddings -> per-graph dG vector g[B,dim], using the dG head's pool."""
        return self._pool_nodes(h, batch, self.dg_pool,
                                getattr(self, "dg_att_gate", None),
                                getattr(self, "dg_att_val", None))

    def forward(self, batch: dict, return_dg: bool = False, return_var: bool = False):
        if self.pool_readout:
            h, h0 = self.encode(batch, return_init=True)
            g = self._pool_nodes(h, batch, self.pool_readout_pool,
                                 getattr(self, "ro_att_gate", None),
                                 getattr(self, "ro_att_val", None))
            g_node = g[batch["batch"]]                  # [N, dim] broadcast g back to its nodes
            ddg = self.pool_head(torch.cat([g_node, h0], dim=-1)) \
                      .view(-1, self.n_targets, self.n_classes)    # [N,20,3] -- same as v5
            return ddg
        h = self.encode(batch)
        ddg = self.head(h).view(-1, self.n_targets, self.n_classes)  # [N,T,C]
        if self.lws:                                    # LWS: scale each ΔΔG-bin logit
            ddg = ddg * self.lws_scale
        if return_var and self.use_sgn_head:            # SGN: also emit per-cell log-variance [N,T]
            return ddg, self.var_head(h)
        if return_dg and self.use_dg_head:
            dg = self.dg_head(self.pool_graph(h, batch)).squeeze(-1)  # [B] scalar score
            return ddg, dg
        return ddg


class HierEGNN(nn.Module):
    """Hierarchical atom->residue EGNN (GatorAffinity-style). An atom-level GNN runs
    message passing over a per-complex atom graph (node=element, edge=atoms within
    5 A, attr=[dist, ab-ag inter/intra]); atom features are pooled into the residue
    nodes (cross-attention, GatorAffinity Eq.2) and fused with the residue aa/side
    embedding; then the existing residue EGNN + head produce [N, n_targets, n_classes].

    Every op is OUT-OF-PLACE (index_add, exp, tanh, divide) so the whole forward is
    double-backward-safe under torch.func.functional_call + create_graph=True, as the
    L2RW meta-reweighter (metalearn.reweight_step) requires. The atom tower uses
    update_coords=False, so EGNNLayer builds no coord_mlp (no unused params)."""

    def __init__(self, dim: int = 128, n_layers: int = 4, edge_dim: int = 2,
                 update_coords: bool = True, dropout: float = 0.1,
                 n_targets: int = C.N_TARGETS, n_classes: int = C.N_CLASSES,
                 target_aware_head: bool = False,
                 d_atom: int = 64, atom_layers: int = 2, atom_edge_dim: int = 2,
                 att_dim: int = 32, atom_pool: str = "attn",
                 n_elements: int = C.N_ELEMENTS,
                 use_if: bool = False, if_unbound: bool = False):
        super().__init__()
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.target_aware_head = target_aware_head
        self.atom_pool = atom_pool
        self.use_if = use_if                       # ProteinMPNN IF log-prob node feat (= default signal)
        self.if_unbound = if_unbound
        self.att_scale = 5.0                       # bounds attention logits -> safe exp()

        # --- atom tower ---
        self.elem_embed = nn.Embedding(n_elements, d_atom)
        self.atom_in_norm = nn.LayerNorm(d_atom)
        self.atom_layers = nn.ModuleList(
            EGNNLayer(d_atom, atom_edge_dim, update_coords=False)
            for _ in range(atom_layers))
        if atom_pool == "attn":
            self.att_q = nn.Linear(dim, att_dim)
            self.att_k = nn.Linear(d_atom, att_dim)
            self.att_v = nn.Parameter(torch.zeros(att_dim))   # 0-init -> starts ~uniform (=mean)
        self.atom_proj = nn.Linear(d_atom, dim)

        # --- residue tower (identical to EGNN) ---
        self.aa_embed = nn.Embedding(C.N_AA, dim)
        self.side_embed = nn.Embedding(2, dim)
        if use_if:                                 # IF log-probs -> node (same as EGNN.if_proj)
            self.if_proj = nn.Linear(20 * (2 if if_unbound else 1), dim)
        self.in_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            EGNNLayer(dim, edge_dim, update_coords=update_coords)
            for _ in range(n_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, n_targets * n_classes),
        )

    def _pool(self, ha: torch.Tensor, a2r: torch.Tensor, q: torch.Tensor,
              n: int) -> torch.Tensor:
        """Pool atom features ha[A,d_atom] into residue features [N,d_atom].
        Out-of-place segment ops (double-backward-safe)."""
        d = ha.shape[1]
        if self.atom_pool == "attn":
            # additive attention: residue token q[r] over its atoms; tanh-bounded logits
            score = (self.att_v * torch.tanh(self.att_k(ha) + self.att_q(q)[a2r])).sum(-1)
            e = self.att_scale * torch.tanh(score)               # [A] in [-scale, scale]
            ex = e.exp()                                         # bounded -> finite
            den = ex.new_zeros(n).index_add(0, a2r, ex)          # [N] segment-sum
            w = ex / den[a2r].clamp(min=1e-9)                    # [A] segment-softmax
            return ha.new_zeros(n, d).index_add(0, a2r, w.unsqueeze(-1) * ha)
        # mean pool
        s = ha.new_zeros(n, d).index_add(0, a2r, ha)
        deg = ha.new_zeros(n).index_add(0, a2r, torch.ones_like(a2r, dtype=ha.dtype))
        return s / deg.clamp(min=1.0).unsqueeze(-1)

    def forward(self, batch: dict) -> torch.Tensor:
        n = int(batch["num_nodes"])
        # atom tower (coords fixed; update_coords=False so xa is returned unchanged)
        ha = self.atom_in_norm(self.elem_embed(batch["atom_elem"]))
        xa = batch["atom_pos"]
        aei, aea = batch["atom_edge_index"], batch["atom_edge_attr"]
        for layer in self.atom_layers:
            ha, xa = layer(ha, xa, aei, aea)
        # residue query token, then pool atoms -> residues and fuse
        q = self.aa_embed(batch["aa_idx"]) + self.side_embed(batch["side"])
        pooled = self._pool(ha, batch["atom_to_residue"], q, n)
        h = q + self.atom_proj(pooled)
        if self.use_if:                            # additive IF log-prob feature (default's core signal)
            if_feat = (torch.cat([batch["if_bound"], batch["if_unbound"]], dim=-1)
                       if self.if_unbound else batch["if_bound"])
            h = h + self.if_proj(if_feat)
        h = self.in_norm(h)
        x = batch["pos"]
        ei, ea = batch["edge_index"], batch["edge_attr"]
        for layer in self.layers:
            h, x = layer(h, x, ei, ea)
        return self.head(h).view(-1, self.n_targets, self.n_classes)  # [N, T, C]


class ESMOnly(nn.Module):
    """Sequence-only baseline: a plain MLP on the WT ESM2 per-residue embedding, with NO
    structure (no coords, edges, or EGNN message passing). Maps esm_feat[N, esm_dim] ->
    [N, n_targets, n_classes], trained with the SAME masked ordinal objective as EGNN, so
    it isolates "how much of the ddG signal is in the ESM2 embedding alone?".

    Carries `esm_proj` (the input layer) so eval scripts that auto-attach esm_feat via
    `hasattr(model, 'esm_proj')` work unchanged. `hidden` is the MLP width and `n_layers`
    its depth (>=1; n_layers=1 = a bare linear probe on the embedding)."""

    def __init__(self, esm_dim: int = C.ESM_DIM, hidden: int = 512, n_layers: int = 2,
                 dropout: float = 0.1, n_targets: int = C.N_TARGETS,
                 n_classes: int = C.N_CLASSES):
        super().__init__()
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.esm_proj = nn.Linear(esm_dim, hidden)          # input layer (name -> eval detect)
        body: list[nn.Module] = []
        for _ in range(max(n_layers - 1, 0)):
            body += [nn.SiLU(), nn.Dropout(dropout), nn.LayerNorm(hidden),
                     nn.Linear(hidden, hidden)]
        self.body = nn.Sequential(*body)
        self.head = nn.Sequential(
            nn.SiLU(), nn.Dropout(dropout), nn.LayerNorm(hidden),
            nn.Linear(hidden, n_targets * n_classes),
        )

    def forward(self, batch: dict, return_dg: bool = False) -> torch.Tensor:
        h = self.body(self.esm_proj(batch["esm_feat"]))     # [N, hidden]
        return self.head(h).view(-1, self.n_targets, self.n_classes)  # [N, T, C]


_ATOM_ONLY_KWARGS = ("d_atom", "atom_layers", "atom_edge_dim", "att_dim",
                     "atom_pool", "n_elements")
_ESM_ONLY_KWARGS = ("use_esm", "esm_dim", "use_ab_plm", "ab_plm_dim", "ab_plm_model")
_TORSION_KWARGS = ("use_torsion", "torsion_dim")    # EGNN-only (plain-EGNN node feature)
_BPF_KWARGS = ("use_bpf", "bpf_groups", "bpf_dim")  # EGNN-only (plain-EGNN biophysical node feature)
_DG_ONLY_KWARGS = ("use_dg_head", "dg_pool", "dg_att_dim")   # EGNN-only (graph-level dG head)
_POOL_RO_KWARGS = ("pool_readout", "pool_readout_pool")     # EGNN-only (pooled readout)
_ESMONLY_KWARGS = ("esm_dim", "esm_hidden", "esm_layers", "dropout",
                   "n_targets", "n_classes")


def build_model(model_kwargs: dict) -> nn.Module:
    """Dispatch the architecture from a (checkpoint) model_kwargs dict. `use_mpnn` ->
    ProteinMPNN-encoder backbone (MPNNDist); `esm_only` -> structure-free MLP on the WT
    ESM2 embedding; `use_atom_graph` -> HierEGNN; otherwise plain EGNN (optionally with
    use_esm / dG head / LoRA adapters). Keeps eval scripts architecture-agnostic via the
    saved model_kwargs."""
    kw = dict(model_kwargs)
    if kw.pop("use_mpnn", False):                # ProteinMPNN-encoder backbone (MPNNDist)
        from .mpnn import MPNNDist                # local import (avoids any import-order issues)
        return MPNNDist(
            dim=kw.get("dim", 128), n_targets=kw.get("n_targets", C.N_TARGETS),
            n_classes=kw.get("n_classes", 32), dropout=kw.get("dropout", 0.1),
            esm_dim=kw.get("esm_dim", C.ESM_DIM),
            mpnn_hidden=kw.get("mpnn_hidden", 128), mpnn_layers=kw.get("mpnn_layers", 3),
            mpnn_k=kw.get("mpnn_k", 48), mpnn_noise=kw.get("mpnn_noise", 0.0),
            mpnn_weights=kw.get("mpnn_weights", "") or str(C.MPNN_WEIGHTS),
            mpnn_freeze=kw.get("mpnn_freeze", False))
    if kw.pop("esm_only", False):                # sequence-only MLP: ignore all structural kwargs
        return ESMOnly(esm_dim=kw.get("esm_dim", C.ESM_DIM),
                       hidden=kw.get("esm_hidden", 512),
                       n_layers=kw.get("esm_layers", 2),
                       dropout=kw.get("dropout", 0.1),
                       n_targets=kw.get("n_targets", C.N_TARGETS),
                       n_classes=kw.get("n_classes", C.N_CLASSES))
    if kw.pop("use_voxel", False):               # voxel 3D-CNN arm (dense atomic-density conv, per-residue)
        from .voxel_cnn import VoxelCNN
        return VoxelCNN(dim=kw.get("dim", 128), voxel_ch=kw.get("voxel_ch", 5),
                        voxel_d=kw.get("voxel_d", 16), n_targets=kw.get("n_targets", C.N_TARGETS),
                        n_classes=kw.get("n_classes", C.N_CLASSES), dropout=kw.get("dropout", 0.1),
                        use_if=kw.get("use_if", False), if_unbound=kw.get("if_unbound", False))
    if kw.pop("use_atom_graph", False):
        for k in _ESM_ONLY_KWARGS + _DG_ONLY_KWARGS + _TORSION_KWARGS + _BPF_KWARGS + _POOL_RO_KWARGS:  # HierEGNN takes none
            kw.pop(k, None)
        for k in ("lws", "use_ifddg", "use_sgn_head", "use_lora",       # HierEGNN doesn't accept these
                  "lora_rank", "lora_alpha", "lora_dropout", "lora_targets",
                  "use_crowd_layer", "crowd_transform", "crowd_pertarget", "num_teachers"):
            kw.pop(k, None)
        return HierEGNN(**kw)                         # keeps use_if/if_unbound -> HierEGNN(use_if=...)
    for k in _ATOM_ONLY_KWARGS:                  # tolerate atom keys on a plain-EGNN ckpt
        kw.pop(k, None)
    # LoRA adapters (Hu et al. 2021): pop the lora kwargs (not EGNN.__init__ args) and, if enabled,
    # inject after construction. Round-trips via model_kwargs so eval rebuilds the LoRA model too.
    _lora = kw.pop("use_lora", False)
    _lr, _la = kw.pop("lora_rank", 8), kw.pop("lora_alpha", 16.0)
    _ld, _lt = kw.pop("lora_dropout", 0.0), kw.pop("lora_targets", "all")
    m = EGNN(**kw)
    if _lora:
        n = inject_lora(m, r=_lr, alpha=_la, dropout=_ld, targets=_lt)
        print(f"[lora] injected {n} LoRALinear (r={_lr}, alpha={_la}, targets={_lt})", flush=True)
    return m


class DGNet(nn.Module):
    """Graph-level dG regressor for AbRank fine-tuning. Reuses an EGNN encoder
    (per-node embeddings via .encode()), pools nodes -> a graph vector with ATTENTION
    pooling (per-graph softmax over learned node logits, gated value), then an MLP head
    -> one scalar dG per graph. Trained by margin ranking on paired complexes with the
    whole network (backbone + head) finetuned. pool='attn' default; 'sum'/'mean' = ablations.

    Backbone is loaded from the v5 ckpt: `dgnet.encoder.load_state_dict(ckpt['model_state'])`."""

    def __init__(self, model_kwargs: dict, pool: str = "attn", att_dim: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = build_model(dict(model_kwargs))   # EGNN (v5 backbone); head unused
        dim = int(model_kwargs["dim"])
        self.pool = pool
        if pool == "attn":
            self.att_gate = nn.Sequential(nn.Linear(dim, att_dim), nn.Tanh(),
                                          nn.Linear(att_dim, 1))   # per-node attention logit
            self.att_val = nn.Linear(dim, dim)                     # gated value
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        h = self.encoder.encode(batch)               # [N, dim] node embeddings
        b = batch["batch"]                           # [N] graph id per node
        B = len(batch["cids"])
        if self.pool == "attn":
            z = self.att_gate(h).squeeze(-1)         # [N] attention logit
            zmax = z.new_full((B,), float("-inf")).scatter_reduce(
                0, b, z, reduce="amax", include_self=False)        # [B] per-graph max
            ez = (z - zmax[b]).exp()                 # [N] stable softmax numerator
            den = ez.new_zeros(B).index_add(0, b, ez)              # [B] per-graph sum
            a = ez / den[b].clamp_min(1e-9)          # [N] attention weights (sum to 1 / graph)
            v = self.att_val(h)                      # [N, dim]
            g = v.new_zeros(B, v.shape[1]).index_add(0, b, a.unsqueeze(-1) * v)   # [B, dim]
        else:                                        # sum / mean pooling (ablation)
            g = h.new_zeros(B, h.shape[1]).index_add(0, b, h)
            if self.pool == "mean":
                deg = h.new_zeros(B).index_add(0, b, torch.ones(h.shape[0], device=h.device))
                g = g / deg.clamp_min(1.0).unsqueeze(-1)
        return self.head(g).squeeze(-1)              # [B] dG (one scalar per graph)
