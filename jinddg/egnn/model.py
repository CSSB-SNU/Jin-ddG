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

from jinddg import config as C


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
                 n_targets: int = C.N_TARGETS, n_classes: int = C.N_CLASSES,
                 target_aware_head: bool = False,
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
        self.use_torsion = use_torsion
        self.use_bpf = use_bpf
        self.bpf_groups = bpf_groups                  # which BPF channel groups (eval-time metadata)
        self.use_if = use_if                          # ProteinMPNN inverse-folding log-prob node feat
        self.if_unbound = if_unbound                  # also concat chain-alone (unbound) log-probs
        self.use_ifddg = use_ifddg                    # eq.(8) IF-derived binding ΔΔG [N,20] node feat
        self.use_dg_head = use_dg_head
        self.dg_pool = dg_pool
        self.pool_readout = pool_readout
        self.pool_readout_pool = pool_readout_pool
        self.use_sgn_head = use_sgn_head
        self.aa_embed = nn.Embedding(C.N_AA, dim)
        self.side_embed = nn.Embedding(2, dim)
        if use_torsion:                             # per-node backbone+sidechain torsion feats
            self.tors_proj = nn.Linear(torsion_dim, dim)
        if use_bpf:                                   # per-node biophysical feats, sliced to bpf_groups
            cols = C.bpf_select_cols(bpf_groups)      # channel indices into the 16-wide bpf_feat cache
            # buffer (moves with .to(device), persistent=False -> derived from bpf_groups, not in state_dict)
            self.register_buffer("bpf_cols", torch.tensor(cols, dtype=torch.long), persistent=False)
            self.bpf_proj = nn.Linear(len(cols), dim)
            # zero-init -> the added feature contributes 0 at step 0, so a warm-started model is
            # IDENTICAL to the baseline at init and learns the bpf residual from there (same trick as
            # coord_mlp / var_head here). Gradients still flow (dL/dW = dL/dh . bpf^T != 0).
            nn.init.zeros_(self.bpf_proj.weight)
            nn.init.zeros_(self.bpf_proj.bias)
        if use_if:                                    # IF log-probs [N,20] (+[N,20] unbound) -> node
            self.if_proj = nn.Linear(20 * (2 if if_unbound else 1), dim)
        if use_ifddg:                                 # eq.(8) IF-derived ΔΔG [N,20] -> node (own proj)
            if not (use_if and if_unbound):
                raise ValueError("use_ifddg requires use_if and if_unbound (needs bound & unbound logits)")
            self.ddg_proj = nn.Linear(20, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            EGNNLayer(dim, edge_dim, update_coords=update_coords)
            for _ in range(n_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, n_targets * n_classes),     # plain multi-head
        )
        if lws:                                        # decoupled phase-2: per-ΔΔG-bin logit scale
            self.lws_scale = nn.Parameter(torch.ones(n_classes))
        # graph-level dG head: pool node embeddings -> one SCALAR binding-strength score
        # per graph (trained by margin ranking; higher = weaker binding / larger Kd).
        # Pooling = segment-softmax attention (double-backward-safe).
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
        """Pre-EGNN per-node encoding [N, dim]: aa/side embedding + optional torsion
        features, layer-normed. This is the per-residue identity (no message passing yet)."""
        h = self.aa_embed(batch["aa_idx"]) + self.side_embed(batch["side"])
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
        Used to pool node embeddings into a graph-level vector. With return_init=True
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


# kwargs of REMOVED options that old checkpoints may still carry in model_kwargs. A FALSY value is
# dropped silently so a pre-cleanup ckpt still rebuilds; a TRUTHY one raises, because that
# checkpoint genuinely needs a class this tree no longer has.
#   ab-PLM node features                            (removed earlier)
#   ESM2 node features + the ESMOnly baseline       (2026-08-31; shipped recipe no-ESM since 07-09)
#   HierEGNN atom tower + LoRA adapters             (2026-08-31; see _ATOM_LORA_KWARGS below)
_DROPPED_KWARGS = ("use_ab_plm", "ab_plm_dim", "ab_plm_model",
                   "use_esm", "esm_dim", "esm_only", "esm_hidden", "esm_layers",
                   "use_atom_graph", "use_lora")
# Hyperparameters of those two removed arms. Unlike the switches above these are dropped
# unconditionally: they carry a value (d_atom=64, lora_rank=8) even when the arm is off, so
# raising on truthiness would reject a perfectly ordinary plain-EGNN checkpoint. The switch in
# _DROPPED_KWARGS is what decides whether the checkpoint is rebuildable.
_ATOM_LORA_KWARGS = ("d_atom", "atom_layers", "atom_edge_dim", "att_dim", "atom_pool",
                     "n_elements", "lora_rank", "lora_alpha", "lora_dropout", "lora_targets")


def strip_removed_kwargs(model_kwargs: dict) -> dict:
    """model_kwargs with every removed-option key dropped, raising if one is actually ON.

    Used by build_model AND by the trainer's warm-start equality check. Both must agree: every
    checkpoint in runs/ was written with `use_atom_graph: False` in its model_kwargs, so a new run
    whose model_kwargs no longer has that key would fail a raw `prev_kw != model_kwargs` comparison
    and refuse to warm-start -- from checkpoints that are architecturally identical. Compare the
    stripped dicts instead."""
    kw = dict(model_kwargs)
    for k in _DROPPED_KWARGS:                    # tolerate removed options on an old ckpt
        if kw.pop(k, None):
            raise ValueError(f"checkpoint sets removed option {k!r}; that feature was deleted "
                             "from this tree -- the checkpoint can no longer be rebuilt")
    for k in _ATOM_LORA_KWARGS:                  # their switch is off; the values are inert
        kw.pop(k, None)
    return kw


def build_model(model_kwargs: dict) -> nn.Module:
    """Build the EGNN from a (checkpoint) model_kwargs dict, tolerating keys left behind by removed
    options. There is one architecture now; the dispatch that used to pick HierEGNN is gone. Keeps
    eval scripts architecture-agnostic via the saved model_kwargs.

    NOTE `use_atom_graph` is present in EVERY shipped checkpoint (train.py always wrote it), always
    as False -- so it must keep being accepted here. It is only rejected when True, which no
    checkpoint in the repo is."""
    return EGNN(**strip_removed_kwargs(model_kwargs))
