"""ProteinMPNN encoder backbone + ΔΔG-distribution head (MPNNDist).

A drop-in alternative to the EGNN backbone: instead of the pure-PyTorch EGNN over an
interface CA graph, this runs the **pretrained ProteinMPNN encoder** (soluble v_48_020)
over the FULL complex backbone (N/CA/C/O), gathers the per-residue structural features at
the labelled graph nodes, fuses them with the per-node ESM2 embedding, and predicts a
ΔΔG DISTRIBUTION over n_classes uniform bins for each of n_targets target amino acids:
output [N, n_targets, n_classes] (= [N, 20, 32]).

Why the MPNN encoder: BA-cycle's strong stabilizing-tail ranking comes from ProteinMPNN's
inverse-folding prior. We import that prior directly (encoder weights) and fine-tune it on
the FoldX/DMS ΔΔG signal, keeping the distribution-mode loss/eval/CV/finetune pipeline.

The encoder code (ProteinFeatures / EncLayer / PositionalEncodings / gather utils) is
vendored verbatim from `bench/repos/BA-DDG/training/protein_mpnn_utils.py` (itself adapted
from Dauparas et al. 2022 / Ingraham et al. 2019). Submodule names are kept IDENTICAL
(`features`, `W_e`, `encoder_layers`) so the pretrained ProteinMPNN state-dict keys map in
directly (decoder / W_s / W_out keys are simply ignored on a strict=False load).

NOTE the ENCODER is sequence-agnostic: the WT amino-acid identity enters ONLY the
ProteinMPNN decoder, which we do not use. So h_V[L,128] is a purely structural feature;
the WT identity is supplied via the fused ESM2 embedding (esm_proj), matching the user's
design decision.

All ops are out-of-place (cat / Linear / GELU / LayerNorm / sum / gather), so the forward
is double-backward-safe should L2RW meta-learning ever be enabled (this line runs it OFF).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from jinddg import config as C


# --------------------------------------------------------------------------- #
# Vendored ProteinMPNN graph utilities (gather / featurization / encoder layer)
# --------------------------------------------------------------------------- #
def gather_edges(edges, neighbor_idx):
    # Features [B,N,N,C] at Neighbor indices [B,N,K] => Neighbor features [B,N,K,C]
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


def gather_nodes(nodes, neighbor_idx):
    # Features [B,N,C] at Neighbor indices [B,N,K] => [B,N,K,C]
    neighbors_flat = neighbor_idx.view((neighbor_idx.shape[0], -1))
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.view(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(h_nodes, h_neighbors, E_idx):
    h_nodes = gather_nodes(h_nodes, E_idx)
    return torch.cat([h_neighbors, h_nodes], -1)


class PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings, max_relative_feature=32):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 1 + 1, num_embeddings)

    def forward(self, offset, mask):
        d = torch.clip(offset + self.max_relative_feature, 0, 2 * self.max_relative_feature) * mask \
            + (1 - mask) * (2 * self.max_relative_feature + 1)
        d_onehot = torch.nn.functional.one_hot(d, 2 * self.max_relative_feature + 1 + 1)
        return self.linear(d_onehot.float())


class ProteinFeatures(nn.Module):
    """Backbone-only featurizer: 25 inter-atom RBF distance sets (N/CA/C/O/Cb pairs) over the
    kNN graph + relative-position encoding -> edge features [B,L,K,edge_features]."""

    def __init__(self, edge_features, node_features, num_positional_embeddings=16,
                 num_rbf=16, top_k=30, augment_eps=0.0, num_chain_embeddings=16):
        super().__init__()
        self.edge_features = edge_features
        self.node_features = node_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.embeddings = PositionalEncodings(num_positional_embeddings)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X, mask, eps=1e-6):
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1.0 - mask_2D) * D_max
        D_neighbors, E_idx = torch.topk(D_adjust, np.minimum(self.top_k, X.shape[1]),
                                        dim=-1, largest=False)
        return D_neighbors, E_idx

    def _rbf(self, D):
        device = D.device
        D_min, D_max, D_count = 2.0, 22.0, self.num_rbf
        D_mu = torch.linspace(D_min, D_max, D_count, device=device).view([1, 1, 1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1)
        return torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)

    def _get_rbf(self, A, B, E_idx):
        D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        D_A_B_neighbors = gather_edges(D_A_B[:, :, :, None], E_idx)[:, :, :, 0]
        return self._rbf(D_A_B_neighbors)

    def forward(self, X, mask, residue_idx, chain_labels):
        if self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)
        b = X[:, :, 1, :] - X[:, :, 0, :]
        c = X[:, :, 2, :] - X[:, :, 1, :]
        a = torch.cross(b, c, dim=-1)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
        Ca = X[:, :, 1, :]
        N = X[:, :, 0, :]
        Co = X[:, :, 2, :]
        O = X[:, :, 3, :]
        D_neighbors, E_idx = self._dist(Ca, mask)
        RBF_all = [self._rbf(D_neighbors)]                       # Ca-Ca
        for A, B in [(N, N), (Co, Co), (O, O), (Cb, Cb), (Ca, N), (Ca, Co), (Ca, O),
                     (Ca, Cb), (N, Co), (N, O), (N, Cb), (Cb, Co), (Cb, O), (O, Co),
                     (N, Ca), (Co, Ca), (O, Ca), (Cb, Ca), (Co, N), (O, N), (Cb, N),
                     (Co, Cb), (O, Cb), (Co, O)]:
            RBF_all.append(self._get_rbf(A, B, E_idx))
        RBF_all = torch.cat(tuple(RBF_all), dim=-1)
        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]
        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long(), E_chains)
        E = torch.cat((E_positional, RBF_all), -1)
        E = self.edge_embedding(E)
        E = self.norm_edges(E)
        return E, E_idx


class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden, num_ff):
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = torch.nn.GELU()

    def forward(self, h_V):
        return self.W_out(self.act(self.W_in(h_V)))


class EncLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1, scale=30):
        super().__init__()
        self.num_hidden = num_hidden
        self.num_in = num_in
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W13 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = torch.nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        h_E = self.norm3(h_E + self.dropout3(h_message))
        return h_V, h_E


class MPNNEncoder(nn.Module):
    """Structure-only ProteinMPNN encoder: featurize backbone -> kNN edges -> L message-passing
    layers -> per-residue h_V[B,L,hidden]. Submodule names (`features`, `W_e`, `encoder_layers`)
    match ProteinMPNN so the pretrained state-dict loads directly."""

    def __init__(self, hidden_dim=128, num_layers=3, k_neighbors=48, augment_eps=0.0,
                 dropout=0.1, grad_checkpoint=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.grad_checkpoint = grad_checkpoint   # checkpoint enc layers in training (memory: full
                                                 # complexes are large + a whole batch is held for
                                                 # backward through the per-graph loop)
        self.features = ProteinFeatures(hidden_dim, hidden_dim, top_k=k_neighbors,
                                        augment_eps=augment_eps)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.encoder_layers = nn.ModuleList(
            EncLayer(hidden_dim, hidden_dim * 2, dropout=dropout) for _ in range(num_layers))

    def forward(self, X, mask, residue_idx, chain_enc):
        E, E_idx = self.features(X, mask, residue_idx, chain_enc)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = self.W_e(E)
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for layer in self.encoder_layers:
            if ckpt:
                h_V, h_E = torch.utils.checkpoint.checkpoint(
                    layer, h_V, h_E, E_idx, mask, mask_attend, use_reentrant=False)
            else:
                h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)
        return h_V                                              # [B, L, hidden]


def _load_mpnn_encoder_weights(encoder: MPNNEncoder, path: str) -> tuple[int, int, list[str]]:
    """Load the encoder subset (features/W_e/encoder_layers) from a ProteinMPNN checkpoint.
    Handles a {'model_state_dict': ...} wrapper. Returns (matched, total_encoder_params, missing_keys)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    own = encoder.state_dict()
    take = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in take]
    encoder.load_state_dict(take, strict=False)
    return len(take), len(own), missing


class MPNNDist(nn.Module):
    """ProteinMPNN-encoder backbone + ESM2 fusion + ΔΔG-distribution head -> [N, n_targets, n_classes].

    forward(batch) loops over the graphs in the (flat) batch: each graph's FULL-complex backbone
    is encoded, the per-residue features at the labelled nodes are gathered via node_to_full, then
    concatenated in graph order (so they align with the flat esm_feat/y/mask). The structural
    feature and the projected ESM2 embedding are EACH LayerNormed (scale-safe) then concatenated,
    and the head emits per-(node, target-AA) bin logits.

    Carries `esm_proj` (so eval auto-attaches esm_feat) and `mpnn` (so eval auto-attaches the
    mpnn struct cache)."""

    def __init__(self, dim: int = 128, n_targets: int = C.N_TARGETS, n_classes: int = 32,
                 dropout: float = 0.1, esm_dim: int = C.ESM_DIM,
                 mpnn_hidden: int = 128, mpnn_layers: int = 3, mpnn_k: int = 48,
                 mpnn_noise: float = 0.0, mpnn_weights: str = "", mpnn_freeze: bool = False):
        super().__init__()
        if mpnn_hidden != dim:
            raise ValueError(f"MPNNDist expects dim==mpnn_hidden (got dim={dim}, "
                             f"mpnn_hidden={mpnn_hidden}); fusion is additive at {dim}-d")
        self.n_targets = n_targets
        self.n_classes = n_classes
        self.mpnn_weights = mpnn_weights
        self.mpnn_freeze = mpnn_freeze
        self.mpnn = MPNNEncoder(hidden_dim=mpnn_hidden, num_layers=mpnn_layers,
                                k_neighbors=mpnn_k, augment_eps=mpnn_noise, dropout=dropout)
        if mpnn_weights and Path(mpnn_weights).exists():
            n_take, n_own, missing = _load_mpnn_encoder_weights(self.mpnn, mpnn_weights)
            print(f"[mpnn] loaded encoder weights from {mpnn_weights}: "
                  f"{n_take}/{n_own} params matched"
                  + (f"; {len(missing)} not in ckpt (e.g. {missing[:3]})" if missing else ""),
                  flush=True)
        elif mpnn_weights:
            # tolerated at eval-from-ckpt (model_state is loaded right after and overwrites these);
            # only a problem if a fresh TRAIN run points at a missing file.
            print(f"[mpnn] WARNING: pretrained weights not found at {mpnn_weights}; "
                  f"using random encoder init (fine if a trained model_state is loaded next)",
                  flush=True)
        if mpnn_freeze:
            for p in self.mpnn.parameters():
                p.requires_grad_(False)
            print("[mpnn] encoder FROZEN (head-only training)", flush=True)
        self.esm_proj = nn.Linear(esm_dim, dim)                 # WT identity via ESM2 fusion
        # SCALE-SAFE fusion: the structural feature (LayerNormed inside the encoder, with its own
        # affine) and the projected ESM2 feature (raw 1280-d projection) live on DIFFERENT scales.
        # Adding them before a single norm lets the larger-magnitude stream dominate, so we instead
        # LayerNorm EACH stream to unit scale and CONCAT -> the head learns its own per-stream
        # weighting (no implicit/uncontrolled equal weighting).
        self.struct_norm = nn.LayerNorm(dim)
        self.esm_norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, n_targets * n_classes),
        )

    def _encode_nodes(self, batch: dict) -> torch.Tensor:
        """Run the encoder per graph over its full complex, gather labelled-node features ->
        [N, dim] in flat (collate) node order."""
        Xs = batch["mpnn_X"]
        ridx = batch["mpnn_residue_idx"]
        cenc = batch["mpnn_chain_enc"]
        msk = batch["mpnn_mask"]
        n2f = batch["mpnn_node_to_full"]
        out = []
        for k in range(len(Xs)):
            hV = self.mpnn(Xs[k].unsqueeze(0), msk[k].unsqueeze(0),
                           ridx[k].unsqueeze(0), cenc[k].unsqueeze(0))[0]   # [L,dim]
            out.append(hV.index_select(0, n2f[k]))                          # [N_k,dim]
        return torch.cat(out, dim=0)                                        # [N,dim]

    def forward(self, batch: dict) -> torch.Tensor:
        h_struct = self._encode_nodes(batch)                   # [N, dim] structural
        h = torch.cat([self.struct_norm(h_struct),             # scale-safe: per-stream LayerNorm
                       self.esm_norm(self.esm_proj(batch["esm_feat"]))], dim=-1)  # [N, 2*dim]
        return self.head(h).view(-1, self.n_targets, self.n_classes)        # [N, T, C]
