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
                 use_if: bool = False, if_unbound: bool = False,
                 pool_readout: bool = False, pool_readout_pool: str = "mean"):
        super().__init__()
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.use_if = use_if                          # ProteinMPNN inverse-folding log-prob node feat
        self.if_unbound = if_unbound                  # also concat chain-alone (unbound) log-probs
        self.pool_readout = pool_readout
        self.pool_readout_pool = pool_readout_pool
        self.aa_embed = nn.Embedding(C.N_AA, dim)
        self.side_embed = nn.Embedding(2, dim)
        if use_if:                                    # IF log-probs [N,20] (+[N,20] unbound) -> node
            self.if_proj = nn.Linear(20 * (2 if if_unbound else 1), dim)
        self.in_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            EGNNLayer(dim, edge_dim, update_coords=update_coords)
            for _ in range(n_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, n_targets * n_classes),     # plain multi-head
        )
        # pooled readout: each mutation predicted from the graph-pooled vector g (broadcast
        # to its node) concatenated with the pre-EGNN per-residue identity h0 -> [N,20,3].
        # Same head shape as `head` but 2*dim input.
        if pool_readout:
            if pool_readout_pool == "attn":
                _att = 64          # was model.dg_att_dim; the dG head that shared it is gone
                self.ro_att_gate = nn.Sequential(nn.Linear(dim, _att), nn.Tanh(),
                                                 nn.Linear(_att, 1))
                self.ro_att_val = nn.Linear(dim, dim)
            self.pool_head = nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(dim, n_targets * n_classes),
            )

    def _node_init(self, batch: dict) -> torch.Tensor:
        """Pre-EGNN per-node encoding [N, dim]: aa/side embedding + optional IF
        features, layer-normed. This is the per-residue identity (no message passing yet)."""
        h = self.aa_embed(batch["aa_idx"]) + self.side_embed(batch["side"])
        if self.use_if:                               # additive inverse-folding log-prob features
            if_feat = (torch.cat([batch["if_bound"], batch["if_unbound"]], dim=-1)
                       if self.if_unbound else batch["if_bound"])
            h = h + self.if_proj(if_feat)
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

    def forward(self, batch: dict):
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
        return ddg


def build_model(model_kwargs: dict) -> nn.Module:
    """Build the EGNN from a (checkpoint) model_kwargs dict.

    A thin alias for EGNN(**kwargs) now that there is one architecture -- it used to dispatch to
    HierEGNN and to strip keys for removed options. Kept because ~40 eval/bench drivers call it,
    and it is the one place a future architecture split would go back in.

    It is only this thin because the checkpoints were MIGRATED: analysis/migrate_drop_legacy_kwargs.py
    dropped use_atom_graph / target_aware_head from every model_kwargs under runs/ctx6_nogipr, so
    nothing needs stripping at construction time any more."""
    return EGNN(**model_kwargs)

# Decoding the head, not a loss: the distogram -> a scalar expected ddG. It lives with the
# model because the multi-mutation head calls it to turn this model's frozen output into the
# per-mutation term it composes, and 57 drivers read it the same way. The losses moved to
# jinddg/train/losses.py on 2026-08-31; this went the other way.
def expected_ddg_from_logits(logits: torch.Tensor, lo: float = -4.0,
                             hi: float = 8.0, centers=None) -> torch.Tensor:
    """Reduce ΔΔG-distribution logits [..., d] to a scalar expected ΔΔG [...]:
    E[ΔΔG] = sum_i softmax(logits)_i * center_i.

    Uniform bins: center_i = lo + (i+0.5)*(hi-lo)/d (from lo/hi). NON-UNIFORM bins: pass `centers`
    (len d, e.g. per-bin data means) -- lo/hi are ignored and these are used verbatim. Using the
    per-bin MEAN ΔΔG (not the geometric midpoint) keeps E[ΔΔG] unbiased on wide/uneven bins."""
    d = logits.shape[-1]
    if centers is not None:
        cen = torch.as_tensor(centers, device=logits.device, dtype=logits.dtype)
        assert cen.numel() == d, f"centers len {cen.numel()} != n_bins {d}"
    else:
        width = (hi - lo) / d
        cen = lo + (torch.arange(d, device=logits.device, dtype=logits.dtype) + 0.5) * width
    p = torch.softmax(logits, dim=-1)
    return (p * cen).sum(dim=-1)


