"""Pairformer-based epistasis ΔΔG model.

A single model that, from a cropped antibody-antigen residue set (= the cached
graph node set), predicts:

  * single_ddg_head  -> [L, 20, 32]  per-(residue, target-AA) ΔΔG DISTRIBUTION
    (32 uniform bins over [dist_lo, dist_hi]; reuses egnn.losses distogram utils).
  * multi_ddg_head   -> [L, L, 400]  per-(residue-i, residue-j, aa_i x aa_j)
    DOUBLE-mutation ΔΔG SCALAR (symmetric: M[i,j,a,b] == M[j,i,b,a]).

Backbone = team-gm's Pairformer (NOT a GNN). Inputs:
  single [L, d_single] : WT one-hot(21) + side one-hot(2) + IF logits (bound 20, unbound 20)
  pair   [L, L, d_pair]: relative-position encoding (+ inter-chain bit) + backbone-atom
                          (N/CA/C) pairwise RBF distance maps.

Only the Pairformer is imported from the submodule; the featuriser and heads live here.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jinddg import config as C
from jinddg.egnn._teamgm_import import ImplementationType, OuterProduct, PairformerBlock

N_AA = 20                       # target-AA axis (config.AA_ORDER[:20]); X (idx 20) is WT-only
N_AA_IN = 21                    # WT one-hot includes X


# --------------------------------------------------------------------------- #
# Featurisation (single graph, no batch dim)                                  #
# --------------------------------------------------------------------------- #
def _rbf(dist: torch.Tensor, centers: torch.Tensor, width: float) -> torch.Tensor:
    """Gaussian RBF expansion. dist[...] -> [..., K]."""
    z = (dist.unsqueeze(-1) - centers) / width
    return torch.exp(-z * z)


# backbone-atom index in mpnn_X[L,4,3] (N, CA, C, O); we use N/CA/C
_BB_ATOMS = (0, 1, 2)
_N_ATOM_PAIRS = len(_BB_ATOMS) * len(_BB_ATOMS)     # 9 ordered (a,b) maps


def single_input_dim() -> int:
    return N_AA_IN + 2 + 20 + 20                     # WT one-hot + side one-hot + if_bound + if_unbound


def pair_input_dim(relpos_k: int, rbf_k: int) -> int:
    return (2 * relpos_k + 1 + 1) + _N_ATOM_PAIRS * rbf_k   # relpos one-hot (+inter-chain) + RBF maps


def build_single_features(d: dict, device) -> torch.Tensor:
    """[L, single_input_dim] from a graph dict with aa_idx, side, if_bound, if_unbound."""
    aa = d["aa_idx"].to(device).long().clamp(0, N_AA_IN - 1)     # X=20 kept
    onehot = F.one_hot(aa, num_classes=N_AA_IN).float()
    side = d["side"].to(device).long().clamp(0, 1)
    side_oh = F.one_hot(side, num_classes=2).float()
    if_b = d["if_bound"].to(device).float()
    if_u = d.get("if_unbound")
    if_u = if_u.to(device).float() if if_u is not None else torch.zeros_like(if_b)
    return torch.cat([onehot, side_oh, if_b, if_u], dim=-1)      # [L, 63]


def build_pair_features(d: dict, device, relpos_k: int, rbf_k: int,
                        rbf_max: float) -> torch.Tensor:
    """[L, L, pair_input_dim] relpos + backbone-atom RBF distance maps.

    Uses mpnn_X (N/CA/C/O) gathered to graph-node order via mpnn_node_to_full, and
    mpnn_residue_idx / mpnn_chain_enc for the relative-position encoding."""
    n = int(d["num_nodes"])
    n2f = d["mpnn_node_to_full"].to(device).long()
    X = d["mpnn_X"].to(device).float()[n2f]                      # [L, 4, 3] per graph node
    resid = d["mpnn_residue_idx"].to(device).long()[n2f]         # [L]
    chain = d["mpnn_chain_enc"].to(device).long()[n2f]           # [L]

    # ---- relative position encoding (AF2-style) + inter-chain bit ----
    diff = (resid[:, None] - resid[None, :]).clamp(-relpos_k, relpos_k) + relpos_k   # [L,L] in 0..2k
    same_chain = (chain[:, None] == chain[None, :])                                  # [L,L]
    n_relbins = 2 * relpos_k + 1
    relpos = F.one_hot(diff, num_classes=n_relbins).float()                          # [L,L,2k+1]
    relpos = relpos * same_chain.unsqueeze(-1).float()                               # zero out cross-chain
    inter = (~same_chain).float().unsqueeze(-1)                                      # [L,L,1]
    relpos = torch.cat([relpos, inter], dim=-1)                                      # [L,L,2k+2]

    # ---- backbone-atom pairwise RBF distance maps ----
    centers = torch.linspace(0.0, rbf_max, rbf_k, device=device)
    width = rbf_max / rbf_k
    maps = []
    for a in _BB_ATOMS:
        xa = X[:, a, :]                                                             # [L,3]
        for b in _BB_ATOMS:
            xb = X[:, b, :]
            dist = torch.cdist(xa, xb)                                              # [L,L]
            maps.append(_rbf(dist, centers, width))                                 # [L,L,K]
    rbf = torch.cat(maps, dim=-1)                                                   # [L,L,9K]
    return torch.cat([relpos, rbf], dim=-1)                                         # [L,L,pair_in]


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #
class PairformerEpistasis(nn.Module):
    def __init__(self, d_single: int = 384, d_pair: int = 128, n_block: int = 4,
                 n_head_attention: int = 16, n_head_tri_attention: int = 4,
                 p_drop: float = 0.1, relpos_k: int = 32, rbf_k: int = 16,
                 rbf_max: float = 22.0, n_bins: int = 32, d_head: int = 128,
                 single_to_pair: bool = True, opm_hidden: int = 32):
        super().__init__()
        self.relpos_k = relpos_k
        self.rbf_k = rbf_k
        self.rbf_max = rbf_max
        self.n_bins = n_bins
        self.n_block = n_block
        self.d_single = d_single
        self.d_pair = d_pair
        self.n_head_attention = n_head_attention
        self.n_head_tri_attention = n_head_tri_attention
        self.single_to_pair = single_to_pair

        self.single_in = nn.Linear(single_input_dim(), d_single)
        self.pair_in = nn.Linear(pair_input_dim(relpos_k, rbf_k), d_pair)
        self.single_ln = nn.LayerNorm(d_single)
        self.pair_ln = nn.LayerNorm(d_pair)

        # Custom Pairformer stack so we can inject single->pair communication
        # (OuterProduct, zero-init output => starts as a no-op residual) BEFORE each
        # block. The stock team-gm Pairformer only does pair->single (attention pair
        # bias); without this the multi head's pair track never sees WT/IF/side and
        # multi_loss gradients never reach the single track.
        self.blocks = nn.ModuleList([
            PairformerBlock(
                d_single=d_single, d_pair=d_pair,
                n_head_tri_attention=n_head_tri_attention,
                n_head_attention=n_head_attention, p_drop=p_drop,
                implementation=ImplementationType.PYTORCH)
            for _ in range(n_block)])
        self.opm = nn.ModuleList([
            OuterProduct(d_single=d_single, d_pair=d_pair, d_hidden=opm_hidden)
            for _ in range(n_block)]) if single_to_pair else None

        # single head: per-node -> [20, n_bins] distribution logits
        self.single_head = nn.Sequential(
            nn.LayerNorm(d_single), nn.Linear(d_single, d_head), nn.SiLU(),
            nn.Linear(d_head, N_AA * n_bins))
        # multi head: per-pair -> [400] scalar (20x20 target-AA combos)
        self.multi_head = nn.Sequential(
            nn.LayerNorm(d_pair), nn.Linear(d_pair, d_head), nn.SiLU(),
            nn.Linear(d_head, d_head), nn.SiLU(), nn.Linear(d_head, N_AA * N_AA))

    def featurize(self, d: dict, device):
        s = build_single_features(d, device)                                    # [L, 63]
        p = build_pair_features(d, device, self.relpos_k, self.rbf_k, self.rbf_max)  # [L,L,pin]
        return s, p

    def forward(self, d: dict, device):
        """Returns single_logits [L,20,n_bins], multi_ddg [L,L,400] (symmetric)."""
        s_feat, p_feat = self.featurize(d, device)
        L = s_feat.shape[0]
        single = self.single_ln(self.single_in(s_feat)).unsqueeze(0)            # [1,L,ds]
        pair = self.pair_ln(self.pair_in(p_feat)).unsqueeze(0)                  # [1,L,L,dp]
        mask = torch.ones(1, L, dtype=torch.bool, device=device)
        for i, block in enumerate(self.blocks):
            if self.opm is not None:
                pair = pair + self.opm[i](single)          # single -> pair communication
            pair, single = block(pair, single, mask)
        single = single.squeeze(0)                                             # [L,ds]
        pair = pair.squeeze(0)                                                 # [L,L,dp]

        single_logits = self.single_head(single).view(L, N_AA, self.n_bins)    # [L,20,32]

        raw = self.multi_head(pair).view(L, L, N_AA, N_AA)                      # [L,L,20,20]
        # enforce M[i,j,a,b] == M[j,i,b,a]
        multi = 0.5 * (raw + raw.permute(1, 0, 3, 2))
        multi = multi.reshape(L, L, N_AA * N_AA)                                # [L,L,400]
        return single_logits, multi

    # convenience: model hyperparams for checkpointing
    def kwargs(self) -> dict:
        return {"d_single": self.d_single, "d_pair": self.d_pair, "n_block": self.n_block,
                "n_head_attention": self.n_head_attention,
                "n_head_tri_attention": self.n_head_tri_attention,
                "relpos_k": self.relpos_k, "rbf_k": self.rbf_k,
                "rbf_max": self.rbf_max, "n_bins": self.n_bins,
                "single_to_pair": self.single_to_pair}
