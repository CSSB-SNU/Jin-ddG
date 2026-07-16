"""Epistasis pairwise-residual head on top of a FROZEN best model (esm_reg EGNN).

Per mutated-pair (i,j) it predicts a symmetric scalar epistatic residual ε_ij; a variant's
total ΔΔG = frozen additive baseline A (Σ grid[m, mt_m]) + Σ_{i<j∈M} ε_ij.

Inputs per pair (all derived from ONE frozen forward on the WT graph):
  - frozen per-node embeddings h_i, h_j  (encode(batch) -> [N, D])
  - distance (d_ij, is_edge): if i–j is a graph edge use its min-nonH edge distance, else CA-CA
  - WT/mutant amino acids of both nodes
  - frozen single-ΔΔG grid[i, mt_i], grid[j, mt_j]  (additive per-node anchor)

Symmetry ε_ij == ε_ji is guaranteed: a shared Siamese node encoder + symmetric pooling
(sum / |diff| / product) + symmetric distance.
"""
from __future__ import annotations
import torch
import torch.nn as nn


def pair_geometry(pos: torch.Tensor, edge_index: torch.Tensor,
                  edge_attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense [N,N] (distance, is_edge) for a single graph.
    distance = edge_attr min-nonH dist where an edge exists, else CA-CA Euclidean.
    edge_attr[:,0] = min non-H atom distance (Å); edge_index columns are directed (both ways).
    """
    n = pos.shape[0]
    dca = torch.cdist(pos, pos)                              # [N,N] CA-CA
    isedge = torch.zeros(n, n, dtype=torch.bool, device=pos.device)
    edist = dca.clone()
    r, c = edge_index[0], edge_index[1]
    isedge[r, c] = True
    edist[r, c] = edge_attr[:, 0].to(edist.dtype)            # min non-H distance
    dist = torch.where(isedge, edist, dca)
    return dist, isedge.float()


class EpistasisPairHead(nn.Module):
    def __init__(self, d_in: int = 128, d_aa: int = 32, d_h: int = 128, rbf_k: int = 16,
                 rbf_max: float = 22.0, dropout: float = 0.1, r_cut: float = 16.0,
                 n_if: int = 4, d_side: int = 8):
        super().__init__()
        self.aa_embed = nn.Embedding(21, d_aa)               # idx 20 = X
        self.side_embed = nn.Embedding(2, d_side)            # antibody(0)/antigen(1) chain side
        self.n_if = n_if                                     # MPNN IF logits: [bound_mt, bound_wt, unbound_mt, unbound_wt]
        self.h_norm = nn.LayerNorm(d_in)
        self.node_mlp = nn.Sequential(                        # NO frozen ddG-grid input (removed)
            nn.Linear(d_in + 2 * d_aa + n_if + d_side, d_h), nn.SiLU(),
            nn.LayerNorm(d_h), nn.Linear(d_h, d_h), nn.SiLU(),
        )
        self.register_buffer("rbf_centers", torch.linspace(0.0, rbf_max, rbf_k))
        self.rbf_width = rbf_max / rbf_k
        self.rbf_max = rbf_max
        dist_dim = rbf_k + 2                                  # RBF + d/σ + is_edge
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(3 * d_h + dist_dim),
            nn.Linear(3 * d_h + dist_dim, d_h), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_h, d_h // 2), nn.SiLU(),
            nn.Linear(d_h // 2, 1),
        )
        # learnable smooth distance cutoff envelope
        self.r_cut = nn.Parameter(torch.tensor(float(r_cut)))
        self.k_gate = nn.Parameter(torch.tensor(1.0))
        # DIRECT mode: learned per-node ΔΔG term + global bias, so a variant's FULL ΔΔG =
        # bias + Σ_i node(i) + Σ_{i<j} ε_ij. The node term is LEARNED (not the frozen single-ΔΔG
        # grid), so the frozen model's single-mutation errors can be corrected. (Unused in residual mode.)
        self.node_out = nn.Sequential(nn.Linear(d_h, d_h // 2), nn.SiLU(), nn.Linear(d_h // 2, 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def _rbf(self, d: torch.Tensor) -> torch.Tensor:
        z = (d.unsqueeze(-1) - self.rbf_centers) / self.rbf_width
        return torch.exp(-z * z)

    def _node(self, h, wt, mt, iff, side):
        """Siamese per-node encoding u [P, d_h]. iff [P, n_if] = MPNN IF logits at mt/wt (bound & unbound); side [P].
        NOTE: the frozen model's ddG-grid value is intentionally NOT an input."""
        x = torch.cat([self.h_norm(h), self.aa_embed(wt), self.aa_embed(mt),
                       iff, self.side_embed(side)], dim=-1)
        return self.node_mlp(x)

    def node_scalar(self, h, wt, mt, iff, side):
        """Learned per-node ΔΔG contribution (DIRECT mode): node_out(Siamese encoding) [P]."""
        return self.node_out(self._node(h, wt, mt, iff, side)).squeeze(-1)

    def forward(self, h_i, h_j, wt_i, mt_i, wt_j, mt_j,
                if_i, if_j, side_i, side_j, d, is_edge):
        """All args batched over P pairs. Returns ε [P] (symmetric in i<->j)."""
        u_i = self._node(h_i, wt_i, mt_i, if_i, side_i)
        u_j = self._node(h_j, wt_j, mt_j, if_j, side_j)
        dist_feat = torch.cat([self._rbf(d), (d / self.rbf_max).unsqueeze(-1),
                               is_edge.unsqueeze(-1)], dim=-1)
        pair = torch.cat([u_i + u_j, (u_i - u_j).abs(), u_i * u_j, dist_feat], dim=-1)
        raw = self.pair_mlp(pair).squeeze(-1)                # [P]
        gate = torch.sigmoid(self.k_gate * (self.r_cut - d))  # far pairs -> ~0
        return gate * raw


class _SetAttnLayer(nn.Module):
    """One distance-biased multi-head self-attention block (pre-LN) + FFN, with key-padding mask."""

    def __init__(self, d_h: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_h % n_heads == 0
        self.n_heads, self.dh = n_heads, d_h // n_heads
        self.q = nn.Linear(d_h, d_h); self.k = nn.Linear(d_h, d_h); self.v = nn.Linear(d_h, d_h)
        self.o = nn.Linear(d_h, d_h)
        self.n1 = nn.LayerNorm(d_h); self.n2 = nn.LayerNorm(d_h)
        self.ff = nn.Sequential(nn.Linear(d_h, 2 * d_h), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * d_h, d_h))
        self.drop = nn.Dropout(dropout)

    def forward(self, u, bias, key_pad):
        # u [B,K,D]; bias [B,heads,K,K] (distance bias on attention logits); key_pad [B,K] (True = padded)
        B, K, D = u.shape
        z = self.n1(u)
        q = self.q(z).view(B, K, self.n_heads, self.dh).transpose(1, 2)
        k = self.k(z).view(B, K, self.n_heads, self.dh).transpose(1, 2)
        v = self.v(z).view(B, K, self.n_heads, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5) + bias
        att = att.masked_fill(key_pad[:, None, None, :], float("-inf"))
        att = torch.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, K, D)
        u = u + self.drop(self.o(out))
        u = u + self.ff(self.n2(u))
        return u


class EpistasisSetHead(nn.Module):
    """Predicts a variant's epistasis residual ε_total in ONE forward over the SET of mutated nodes
    (NO pairwise-sum accumulation): per-node encode -> L distance-biased self-attention layers ->
    masked MEAN-pool (+ set features) -> MLP -> single scalar. Variant ΔΔG = A + ε_total.

    Because the output comes from a normalised (mean) pool + MLP, its magnitude does not grow with
    the number of mutations k (unlike Σ_{i<j} ε_ij which scales as C(k,2)); n_mut is an explicit
    input feature so the head can learn n_mut-dependent (e.g. saturating) behaviour."""

    def __init__(self, d_in: int = 128, d_aa: int = 32, d_h: int = 128, n_layers: int = 2,
                 n_heads: int = 4, rbf_k: int = 16, rbf_max: float = 22.0, dropout: float = 0.1,
                 n_if: int = 4, d_side: int = 8):
        super().__init__()
        self.aa_embed = nn.Embedding(21, d_aa)
        self.side_embed = nn.Embedding(2, d_side)            # antibody(0)/antigen(1) chain side
        self.n_if = n_if                                     # MPNN IF logits: [bound_mt, bound_wt, unbound_mt, unbound_wt]
        self.h_norm = nn.LayerNorm(d_in)
        self.node_mlp = nn.Sequential(                        # NO frozen ddG-grid input (removed)
            nn.Linear(d_in + 2 * d_aa + n_if + d_side, d_h), nn.SiLU(),
            nn.LayerNorm(d_h), nn.Linear(d_h, d_h), nn.SiLU())
        self.register_buffer("rbf_centers", torch.linspace(0.0, rbf_max, rbf_k))
        self.rbf_width = rbf_max / rbf_k
        self.rbf_max = rbf_max
        self.dist_bias = nn.Linear(rbf_k + 1, n_heads)        # [RBF(d_ij) | is_edge] -> per-head bias
        self.layers = nn.ModuleList([_SetAttnLayer(d_h, n_heads, dropout) for _ in range(n_layers)])
        self.out = nn.Sequential(                              # [mean(d_h) | n_mut, mean-dist]  (no ddG-grid A)
            nn.LayerNorm(d_h + 2),
            nn.Linear(d_h + 2, d_h), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_h, d_h // 2), nn.SiLU(), nn.Linear(d_h // 2, 1))

    def _rbf(self, d):
        z = (d.unsqueeze(-1) - self.rbf_centers) / self.rbf_width
        return torch.exp(-z * z)

    def forward(self, h, wt, mt, if_feat, side, dist, isedge, mask):
        """h [B,K,D]; wt/mt/side [B,K]; if_feat [B,K,n_if]; dist/isedge [B,K,K]; mask [B,K] (1=real).
        Returns a per-variant scalar [B] (residual ε in residual mode, or the FULL ΔΔG in direct mode).
        NOTE: the frozen ddG-grid (and its Σ = A) is intentionally NOT an input."""
        x = torch.cat([self.h_norm(h), self.aa_embed(wt), self.aa_embed(mt),
                       if_feat, self.side_embed(side)], dim=-1)
        u = self.node_mlp(x)                                                       # [B,K,d_h]
        bias = self.dist_bias(torch.cat([self._rbf(dist), isedge.unsqueeze(-1)], dim=-1))  # [B,K,K,heads]
        bias = bias.permute(0, 3, 1, 2)                                            # [B,heads,K,K]
        key_pad = mask < 0.5
        for layer in self.layers:
            u = layer(u, bias, key_pad)
        m = mask.unsqueeze(-1)
        mean = (u * m).sum(1) / m.sum(1).clamp(min=1.0)                            # [B,d_h] masked mean-pool
        nmut = mask.sum(1)                                                         # [B]
        pm = mask.unsqueeze(1) * mask.unsqueeze(2)
        pm = pm * (1.0 - torch.eye(mask.shape[1], device=mask.device))             # real off-diagonal pairs
        dmean = (dist * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1.0)            # [B] mean pairwise dist
        v = torch.cat([mean, torch.stack([nmut, dmean], dim=-1)], dim=-1)
        return self.out(v).squeeze(-1)                                             # [B]


class MultiSetHead(nn.Module):
    """Predicts a multi-mutant's ΔΔG DISTRIBUTION (n_bins distogram) in ONE attention-pool forward over
    the SET of {mutated nodes} ∪ {their 1-hop graph neighbours} — n-invariant, NO pairwise-sum
    accumulation. Per-token feature: frozen EGNN embedding h ⊕ WT-AA ⊕ (mt-AA: mutated node=mt, neighbour
    =WT) ⊕ IF logits ⊕ side ⊕ mutated-flag. L distance-biased self-attention layers → masked mean-pool
    (+ n_mut, mean-dist) → MLP → n_bins logits.

    SINGLE-ADDITION ANCHOR (additive_anchor=True): a Gaussian bias centred on the additive scalar
    A = Σ_m E[single_m] is added to the logits over the bin CENTERS; with the last layer zero-init the
    predicted distribution starts EXACTLY at the additive baseline (E≈A), and the attention head learns
    only the epistatic correction on top."""

    def __init__(self, d_in: int = 128, d_aa: int = 32, d_h: int = 128, n_layers: int = 2,
                 n_heads: int = 4, rbf_k: int = 16, rbf_max: float = 22.0, dropout: float = 0.1,
                 n_if: int = 4, d_side: int = 8, d_flag: int = 8, n_bins: int = 20, centers=None,
                 anchor_tau: float = 1.0, additive_anchor: bool = True):
        super().__init__()
        self.aa_embed = nn.Embedding(21, d_aa)
        self.side_embed = nn.Embedding(2, d_side)             # antibody(0)/antigen(1)
        self.flag_embed = nn.Embedding(2, d_flag)             # neighbour(0)/mutated(1)
        self.n_if = n_if
        self.h_norm = nn.LayerNorm(d_in)
        self.node_mlp = nn.Sequential(
            nn.Linear(d_in + 2 * d_aa + n_if + d_side + d_flag, d_h), nn.SiLU(),
            nn.LayerNorm(d_h), nn.Linear(d_h, d_h), nn.SiLU())
        self.register_buffer("rbf_centers", torch.linspace(0.0, rbf_max, rbf_k))
        self.rbf_width = rbf_max / rbf_k
        self.rbf_max = rbf_max
        self.dist_bias = nn.Linear(rbf_k + 1, n_heads)
        self.layers = nn.ModuleList([_SetAttnLayer(d_h, n_heads, dropout) for _ in range(n_layers)])
        self.n_bins = int(n_bins)
        self.out = nn.Sequential(
            nn.LayerNorm(d_h + 2),
            nn.Linear(d_h + 2, d_h), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_h, d_h // 2), nn.SiLU(), nn.Linear(d_h // 2, self.n_bins))
        self.additive_anchor = bool(additive_anchor)
        self.anchor_tau = float(anchor_tau)
        cen = [float(c) for c in centers] if centers is not None else [0.0] * self.n_bins
        self.register_buffer("bin_centers", torch.tensor(cen, dtype=torch.float32))
        if self.additive_anchor:                              # start at the additive baseline
            nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def _rbf(self, d):
        z = (d.unsqueeze(-1) - self.rbf_centers) / self.rbf_width
        return torch.exp(-z * z)

    def forward(self, h, wt, mt, if_feat, side, mutated, dist, isedge, mask, add):
        """h[B,K,D]; wt/mt/side/mutated[B,K](long); if_feat[B,K,n_if]; dist/isedge[B,K,K]; mask[B,K]
        (1=real token); add[B] = Σ_m E[single_m] (additive scalar). Returns logits [B, n_bins]."""
        x = torch.cat([self.h_norm(h), self.aa_embed(wt), self.aa_embed(mt), if_feat,
                       self.side_embed(side), self.flag_embed(mutated)], dim=-1)
        u = self.node_mlp(x)                                                       # [B,K,d_h]
        bias = self.dist_bias(torch.cat([self._rbf(dist), isedge.unsqueeze(-1)], dim=-1))
        bias = bias.permute(0, 3, 1, 2)                                            # [B,heads,K,K]
        key_pad = mask < 0.5
        for layer in self.layers:
            u = layer(u, bias, key_pad)
        m = mask.unsqueeze(-1)
        mean = (u * m).sum(1) / m.sum(1).clamp(min=1.0)                            # [B,d_h]
        nmut = (mutated.float() * mask).sum(1)                                     # [B] # mutated nodes
        pm = mask.unsqueeze(1) * mask.unsqueeze(2)
        pm = pm * (1.0 - torch.eye(mask.shape[1], device=mask.device))
        dmean = (dist * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1.0)            # [B] mean pairwise dist
        logits = self.out(torch.cat([mean, torch.stack([nmut, dmean], dim=-1)], dim=-1))  # [B,n_bins]
        if self.additive_anchor:                                                   # Gaussian anchor on A
            cen = self.bin_centers.view(1, -1)
            logits = logits + (-((cen - add.unsqueeze(-1)) ** 2) / (2.0 * self.anchor_tau ** 2))
        return logits


def build_pairs(muts: list[dict]):
    """All unordered pairs (a<b) of a variant's mutated nodes -> index lists."""
    k = len(muts)
    ia, ib = [], []
    for a in range(k):
        for b in range(a + 1, k):
            ia.append(a); ib.append(b)
    return ia, ib


def variant_residual(head: EpistasisPairHead, h, grid, dist_mat, isedge_mat,
                     muts: list[dict], device) -> torch.Tensor:
    """Σ_{i<j} ε_ij for one variant (scalar tensor). 0 if n_mut < 2."""
    if len(muts) < 2:
        return h.new_zeros(())
    ia, ib = build_pairs(muts)
    ni = torch.tensor([muts[a]["node_idx"] for a in ia], device=device)
    nj = torch.tensor([muts[b]["node_idx"] for b in ib], device=device)
    wt_i = torch.tensor([muts[a]["wt_idx"] for a in ia], device=device)
    mt_i = torch.tensor([muts[a]["aa_idx"] for a in ia], device=device)
    wt_j = torch.tensor([muts[b]["wt_idx"] for b in ib], device=device)
    mt_j = torch.tensor([muts[b]["aa_idx"] for b in ib], device=device)
    gi = grid[ni, mt_i]
    gj = grid[nj, mt_j]
    d = dist_mat[ni, nj]
    ie = isedge_mat[ni, nj]
    eps = head(h[ni], h[nj], gi, gj, wt_i, mt_i, wt_j, mt_j, d, ie)
    return eps.sum()


def additive_baseline(grid, muts: list[dict], device) -> torch.Tensor:
    """A = Σ_m grid[node_m, mt_m] (frozen single-ΔΔG sum)."""
    if not muts:
        return grid.new_zeros(())
    ni = torch.tensor([m["node_idx"] for m in muts], device=device)
    aa = torch.tensor([m["aa_idx"] for m in muts], device=device)
    return grid[ni, aa].sum()
