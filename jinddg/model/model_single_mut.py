"""Pure-PyTorch E(n)-equivariant GNN (Satorras et al., 2021) for residue-wise,
per-target-AA ddG prediction. No torch_geometric / torch_scatter dependency --
message aggregation uses Tensor.index_add_, so a flat (concatenated) batch with
offset edge indices works out of the box.

Input is one (batched) interface graph:
  aa_idx    [N]        amino-acid index 0..20 (X=20)        -> embedding
  side      [N]        0=antibody, 1=antigen                -> embedding
  pos       [N, 3]     CA coordinates (Angstrom)
  edge_index[2, E]     bidirectional edges (row=src, col=dst)
  edge_attr [E, 2]     [min_nonH_dist (A), is_inter (0/1)]
Output:
  logits    [N, n_targets, n_classes]   per-residue, per-target-AA bin logits
                                        (n_targets=20 = the AA_ORDER axis, WT slot masked;
                                         n_classes = the bin count of data.bin_scheme, 15 for ddg15)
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
    """Per-residue ddG predictor. The head emits one ΔΔG bin distribution per target amino
    acid: output [N, n_targets, n_classes]. With n_targets=20 the axis is the fixed AA_ORDER;
    column 0 = alanine."""

    def __init__(self, dim: int = 128, n_layers: int = 4, edge_dim: int = 2,
                 update_coords: bool = True, dropout: float = 0.1,
                 n_targets: int = C.N_TARGETS, n_classes: int = C.N_BINS,
                 use_if: bool = False, if_unbound: bool = False):
        super().__init__()
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.use_if = use_if                          # ProteinMPNN inverse-folding log-prob node feat
        self.if_unbound = if_unbound                  # also concat chain-alone (unbound) log-probs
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
        The multi-mutation head reads these as its frozen feature extractor. With
        return_init=True also returns the pre-EGNN node encoding h0."""
        h0 = self._node_init(batch)
        h = h0
        x = batch["pos"]
        ei = batch["edge_index"]
        ea = batch["edge_attr"]
        bidx = batch.get("batch")                        # per-node graph id
        for layer in self.layers:
            h, x = layer(h, x, ei, ea, batch=bidx)
        return (h, h0) if return_init else h

    def forward(self, batch: dict):
        h = self.encode(batch)
        ddg = self.head(h).view(-1, self.n_targets, self.n_classes)  # [N,T,C]
        return ddg


def build_model(model_kwargs: dict) -> nn.Module:
    """Build the EGNN from a (checkpoint) model_kwargs dict.

    A thin alias for EGNN(**kwargs) now that there is one architecture. Kept because every
    trainer, evaluator and score.py reaches a checkpoint through this one function, so a future
    architecture split has somewhere to go."""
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


