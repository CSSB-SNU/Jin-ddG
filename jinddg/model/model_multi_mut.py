"""Pairformer pairwise-epistasis-residual model on a FROZEN additive EGNN backbone.

    ΔΔG(M) = Σ_i s(i, a_i)  +  Σ_{i<j} g(d_ij) · ε(i, a_i; j, a_j)

  * s   = the frozen default EGNN (l2rwsr_l3) single-mut ΔΔG CONDITIONAL MEAN (nu15 distogram
          decoded to a scalar). Frozen feature extractor + single source; NO single head/loss here.
  * z_ij = team-gm Pairformer pair representation. single track = [EGNN embedding ⊕ WT one-hot ⊕
           side one-hot]; pair init = relpos ⊕ backbone-atom RBF (build_pair_features); single->pair
           OuterProduct injected before each block (team-gm block only does pair->single).
  * ε   = MLP([z_ij, emb(WT_i), emb(a_i), emb(WT_j), emb(a_j)]) -> SCALAR, symmetrised, then
          multiplied by a learned SOFT distance gate g(d_ij) (Cβ-Cβ distance; strong-decay init).
          ε is a DIRECT scalar regression output (no distogram/CE -> avoids central-bin collapse).

The full [L,L,400] grid is NEVER materialised: ε is evaluated only for the pairs that actually
appear in a variant (or contacting pairs). Composition sums the frozen single means over a
variant's residues plus the gated pairwise residuals over its C(k,2) pairs. Per COMPLEX only
(the Pairformer's [L,L,d_pair] triangle ops are intra-complex); the EGNN + Pairformer forward run
exactly once per complex and every loss term gathers from the cached (s, z).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jinddg import config as C
from jinddg.model.model_single_mut import build_model
from jinddg.model.model_single_mut import expected_ddg_from_logits
from jinddg.model._teamgm_import import ImplementationType, OuterProduct, PairformerBlock

N_AA = 20          # target-AA axis = config.AA_ORDER[:20]  -- NOT config.N_AA, which is 21
N_AA_IN = 21       # WT one-hot incl. X (=20)


# --------------------------------------------------------------------------- #
# Pair featurisation                                                          #
#                                                                             #
# Merged in from model/pairformer_epistasis.py on 2026-08-31. That module also  #
# carried a PairformerEpistasis model predicting the full [L,L,400] double     #
# grid directly; it was superseded by the residual PairformerEpi below, had no #
# importer left, and its train/eval drivers were already gone from disk -- so  #
# only its featuriser survives, and it now lives next to its one caller.       #
# --------------------------------------------------------------------------- #
def _rbf(dist: torch.Tensor, centers: torch.Tensor, width: float) -> torch.Tensor:
    """Gaussian RBF expansion. dist[...] -> [..., K]."""
    z = (dist.unsqueeze(-1) - centers) / width
    return torch.exp(-z * z)


# backbone-atom index in mpnn_X[L,4,3] (N, CA, C, O); we use N/CA/C
_BB_ATOMS = (0, 1, 2)
_N_ATOM_PAIRS = len(_BB_ATOMS) * len(_BB_ATOMS)     # 9 ordered (a,b) maps


def pair_input_dim(relpos_k: int, rbf_k: int) -> int:
    return (2 * relpos_k + 1 + 1) + _N_ATOM_PAIRS * rbf_k   # relpos one-hot (+inter-chain) + RBF maps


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


class SoftGate(nn.Module):
    """g(d) = sigmoid( scale·(thresh − d) ) in (0,1): a SINGLE learnable soft distance cutoff, monotone
    decreasing in the Cβ-Cβ distance d (≈1 for d<thresh, ≈0 for d>thresh), so distant residue pairs
    contribute ~0 epistasis and capacity focuses on contacting pairs. The distance attenuation is
    applied EXACTLY ONCE -- an earlier version added an MLP on distance features (rbf(d), contact) on
    top of this term, i.e. gated distance TWICE; that MLP is removed."""

    def __init__(self, thresh0: float = 10.0, scale0: float = 1.0, g_min: float = 0.05):
        super().__init__()
        self.thresh = nn.Parameter(torch.tensor(float(thresh0)))
        self.scale = nn.Parameter(torch.tensor(float(scale0)))
        self.g_min = float(g_min)                            # floor: g never fully closes (keeps grad)

    def forward(self, d: torch.Tensor) -> torch.Tensor:      # d [P] Cβ-Cβ distance (Å)
        g = torch.sigmoid(self.scale * (self.thresh - d))
        return self.g_min + (1.0 - self.g_min) * g


class PairformerEpi(nn.Module):
    def __init__(self, egnn_kwargs: dict, centers, n_bins: int = 15,
                 d_single: int = 384, d_pair: int = 128, n_block: int = 4,
                 n_head_attention: int = 16, n_head_tri_attention: int = 4, p_drop: float = 0.1,
                 relpos_k: int = 32, rbf_k: int = 16, rbf_max: float = 22.0, opm_hidden: int = 32,
                 single_to_pair: bool = True, d_head: int = 128, d_aa: int = 32,
                 use_gate: bool = True, gate_thresh: float = 10.0, gate_scale: float = 1.0,
                 gate_g_min: float = 0.05, eps_init_scale: float = 1.0, use_pair_rep: bool = True,
                 moment_head: bool = False, moment_hidden: int = 32,
                 epi_output: str = "scalar", res_centers=None, res_edges=None, **legacy):
        super().__init__()
        # Checkpoints written while a since-removed experimental arm existed carry its kwarg in
        # model_kwargs. Tolerate such keys ONLY at their no-op value (so the default heads keep
        # loading); refuse to silently ignore a ckpt that actually asks for the removed behaviour.
        for _k, _v in legacy.items():
            if _k == "pair_source" and str(_v) == "dist":      # DCI pair-feature arm (archived 2026-07-26);
                continue                                      # "dist" == the default distance-map path
            raise TypeError(f"PairformerEpi: unsupported ckpt kwarg {_k}={_v!r} -- it belongs to an "
                            f"experimental arm that was removed 2026-07-26 (the DCI pair-feature "
                            f"family). The checkpoint predates the current head; retrain it.")
        kw = dict(egnn_kwargs)
        kw["n_classes"] = n_bins                              # single head emits the nu15 distribution
        self.egnn = build_model(kw)                           # frozen EGNN backbone + single head
        self.egnn_kwargs = dict(egnn_kwargs)
        dim = int(kw.get("dim", 128))
        self.dim = dim
        self.n_bins = int(n_bins)
        self.n_targets = int(kw.get("n_targets", C.N_TARGETS))
        self.relpos_k = int(relpos_k); self.rbf_k = int(rbf_k); self.rbf_max = float(rbf_max)
        self.d_single = int(d_single); self.d_pair = int(d_pair); self.n_block = int(n_block)
        self.n_head_attention = int(n_head_attention); self.n_head_tri_attention = int(n_head_tri_attention)
        self.opm_hidden = int(opm_hidden); self.single_to_pair = bool(single_to_pair)
        self.d_head = int(d_head); self.d_aa = int(d_aa); self.use_gate = bool(use_gate)
        self.gate_thresh = float(gate_thresh); self.gate_scale = float(gate_scale)
        self.gate_g_min = float(gate_g_min)
        self.gate_open = False                                # curriculum: if True, ε uses g=1 (gate off)
        self.eps_init_scale = float(eps_init_scale)
        self.use_pair_rep = bool(use_pair_rep)                # False -> ε from AA+distance only (no z_ij)
        self.moment_head = bool(moment_head)                  # per-variant correction on single-effect moments
        self.moment_hidden = int(moment_hidden)
        self.centers = [float(x) for x in centers]            # nu15 single-head bin centers
        self.register_buffer("bin_centers", torch.tensor(self.centers, dtype=torch.float32))
        # epi head output mode: "scalar" (Huber ε) or "distogram" (residual distribution over rnu15 bins,
        # decoded to a scalar E[residual] at composition; CE-trained).
        self.epi_output = str(epi_output)
        self.res_centers = [float(x) for x in res_centers] if res_centers is not None else None
        self.res_edges = [float(x) for x in res_edges] if res_edges is not None else None
        if self.res_centers is not None:
            self.register_buffer("res_bin_centers", torch.tensor(self.res_centers, dtype=torch.float32))

        # projections
        self.single_in = nn.Linear(dim + N_AA_IN + 2, d_single)
        self.pair_in = nn.Linear(pair_input_dim(relpos_k, rbf_k), d_pair)
        self.single_ln = nn.LayerNorm(d_single)
        self.pair_ln = nn.LayerNorm(d_pair)

        self.blocks = nn.ModuleList([
            PairformerBlock(d_single=d_single, d_pair=d_pair,
                            n_head_tri_attention=n_head_tri_attention,
                            n_head_attention=n_head_attention, p_drop=p_drop,
                            implementation=ImplementationType.PYTORCH)
            for _ in range(n_block)])
        self.opm = nn.ModuleList([
            OuterProduct(d_single=d_single, d_pair=d_pair, d_hidden=opm_hidden)
            for _ in range(n_block)]) if single_to_pair else None

        self.aa_emb = nn.Embedding(C.N_AA, d_aa)              # WT + target AA (X=20 allowed), shared
        if self.epi_output == "distogram":
            # per-pair feature φ([z_ij, aa embeds]) -> d_head; SUM-pooled over a variant's gated pairs
            # (sum, not mean -> pooled magnitude grows with #pairs, needed because the residual scales
            # with n_mut), then res_head -> n_bins residual-distogram logits (CE on rnu15 residual bins).
            self.pair_feat = nn.Sequential(
                nn.LayerNorm(d_pair + 4 * d_aa),
                nn.Linear(d_pair + 4 * d_aa, d_head), nn.SiLU(), nn.Dropout(p_drop),
                nn.Linear(d_head, d_head), nn.SiLU())
            # NO leading LayerNorm: it would normalise away the SUM-pool magnitude (= the k-scaling
            # info that motivated sum-pool). Operate on the raw pooled sum so #pairs carries through.
            self.res_head = nn.Sequential(
                nn.Linear(d_head, d_head), nn.SiLU(),
                nn.Linear(d_head, self.n_bins))
            nn.init.zeros_(self.res_head[-1].bias)            # scale DOWN (not zero) the sole path
            if eps_init_scale != 1.0:
                self.res_head[-1].weight.data.mul_(eps_init_scale)
        else:
            self.eps_head = nn.Sequential(
                nn.LayerNorm(d_pair + 4 * d_aa),
                nn.Linear(d_pair + 4 * d_aa, d_head), nn.SiLU(), nn.Dropout(p_drop),
                nn.Linear(d_head, d_head), nn.SiLU(),
                nn.Linear(d_head, 1))
            # Scale DOWN (not zero) the last layer so ε starts small (~additive) while gradient still
            # flows to the Pairformer/gate/embeddings. EXACT zero would block all upstream gradient
            # (the last layer is the sole ε path -- no residual carries it), so never zero it.
            nn.init.zeros_(self.eps_head[-1].bias)
            if eps_init_scale != 1.0:
                self.eps_head[-1].weight.data.mul_(eps_init_scale)
        self.gate = (SoftGate(thresh0=gate_thresh, scale0=gate_scale, g_min=gate_g_min)
                     if use_gate else None)
        # per-variant correction on the single-effect MULTISET moments [Σs, mean, std, max, min, n_mut]:
        # a UNIVERSAL (structure-free) non-monotone reorder term (variants with equal Σs but different
        # single-effect distribution shape get different corrections). Last layer scaled down -> starts ~0.
        if self.moment_head:
            self.moment_mlp = nn.Sequential(
                nn.LayerNorm(6), nn.Linear(6, moment_hidden), nn.SiLU(),
                nn.Linear(moment_hidden, 1))
            nn.init.zeros_(self.moment_mlp[-1].bias)
            self.moment_mlp[-1].weight.data.mul_(0.1)

    # ---- additive backbone (feature extractor + single ΔΔG source) ----
    def encode_single(self, b: dict, grad: bool = False, return_logits: bool = False):
        """b = collated single-graph batch (on device). -> (h [L,dim], s [L,20]) or, with
        return_logits, (h, s, lg [L,20,n_bins]) where lg are the RAW nu15 distogram logits (the single
        loss takes distribution-CE on these, so the single head keeps predicting the full ΔΔG
        distribution rather than only the decoded mean).
        grad=False (default): FROZEN path, detached -- no autograd through the EGNN (the standard
          residual-head regime; also what forward()/the L2RW meta step use).
        grad=True: keep autograd so BOTH the single loss AND the pairwise/composed loss can update
          the EGNN backbone -- the double-track gradient reaches the single track via h (into
          pair_reps) and via s (into the composition). torch.enable_grad() overrides an enclosing
          no_grad, so callers must pass grad=True only inside a training step."""
        with (torch.enable_grad() if grad else torch.no_grad()):
            h = self.egnn.encode(b)                                          # [L,dim]
            lg = self.egnn.head(h).view(-1, self.n_targets, self.n_bins)     # [L,20,n_bins]
            if getattr(self.egnn, "lws", False):
                lg = lg * self.egnn.lws_scale
            s = expected_ddg_from_logits(lg, centers=self.centers)           # [L,20] conditional mean
        if not grad:
            h, s, lg = h.detach(), s.detach(), lg.detach()
        return (h, s, lg) if return_logits else (h, s)

    # ---- Pairformer pair representation (trainable), 1 forward per complex ----
    def pair_reps(self, h: torch.Tensor, d: dict, aa_idx: torch.Tensor, side: torch.Tensor,
                  device) -> torch.Tensor:
        L = h.shape[0]
        if not self.use_pair_rep:                            # ablation: ε = g(d)·MLP(aa embeds), no z_ij
            return h.new_zeros(L, L, self.d_pair)            # (skips the whole Pairformer forward)
        onehot_aa = F.one_hot(aa_idx.clamp(0, N_AA_IN - 1), N_AA_IN).float()
        onehot_side = F.one_hot(side.clamp(0, 1), 2).float()
        s_feat = torch.cat([h, onehot_aa, onehot_side], dim=-1)          # [L, dim+23]
        single = self.single_ln(self.single_in(s_feat)).unsqueeze(0)     # [1,L,ds]
        p_feat = build_pair_features(d, device, self.relpos_k, self.rbf_k, self.rbf_max)  # [L,L,pin]
        pair = self.pair_ln(self.pair_in(p_feat)).unsqueeze(0)           # [1,L,L,dp]
        mask = torch.ones(1, L, dtype=torch.bool, device=device)
        for i, blk in enumerate(self.blocks):
            if self.opm is not None:
                pair = pair + self.opm[i](single)                        # single -> pair
            pair, single = blk(pair, single, mask)                       # block: pair -> single
        return pair.squeeze(0)                                           # [L,L,dp]

    # ---- pairwise epistasis residual ε (scalar), gated ----
    def eps_for_pairs(self, z: torch.Tensor, wt: torch.Tensor, cb_pos: torch.Tensor,
                      pi, pj, pai, paj) -> torch.Tensor:
        if pi.numel() == 0:
            return z.new_zeros(0)

        def head(zc, wi, ai, wj, aj):
            feat = torch.cat([zc, self.aa_emb(wi), self.aa_emb(ai),
                              self.aa_emb(wj), self.aa_emb(aj)], dim=-1)
            return self.eps_head(feat).squeeze(-1)                       # [P]

        wt_i = wt[pi].clamp(0, C.N_AA - 1)
        wt_j = wt[pj].clamp(0, C.N_AA - 1)
        pai = pai.clamp(0, C.N_AA - 1)
        paj = paj.clamp(0, C.N_AA - 1)
        eps = 0.5 * (head(z[pi, pj], wt_i, pai, wt_j, paj)               # symmetrise (i,j)<->(j,i)
                     + head(z[pj, pi], wt_j, paj, wt_i, pai))
        if self.gate is not None and not self.gate_open:                # gate_open (curriculum) -> g=1
            dca = (cb_pos[pi] - cb_pos[pj]).norm(dim=-1)                 # Cβ-Cβ distance
            eps = self.gate(dca) * eps
        return eps                                                       # [P]

    # ---- pairwise FEATURE (distogram mode), symmetrised + gated -> [P, d_head] ----
    def pair_feats(self, z: torch.Tensor, wt: torch.Tensor, cb_pos: torch.Tensor,
                   pi, pj, pai, paj) -> torch.Tensor:
        if pi.numel() == 0:
            return z.new_zeros(0, self.d_head)

        def feat(zc, wi, ai, wj, aj):
            x = torch.cat([zc, self.aa_emb(wi), self.aa_emb(ai),
                           self.aa_emb(wj), self.aa_emb(aj)], dim=-1)
            return self.pair_feat(x)                                     # [P, d_head]

        wt_i = wt[pi].clamp(0, C.N_AA - 1)
        wt_j = wt[pj].clamp(0, C.N_AA - 1)
        pai = pai.clamp(0, C.N_AA - 1)
        paj = paj.clamp(0, C.N_AA - 1)
        f = 0.5 * (feat(z[pi, pj], wt_i, pai, wt_j, paj)                 # symmetrise (i,j)<->(j,i)
                   + feat(z[pj, pi], wt_j, paj, wt_i, pai))              # [P, d_head]
        if self.gate is not None and not self.gate_open:
            dca = (cb_pos[pi] - cb_pos[pj]).norm(dim=-1)
            f = self.gate(dca).unsqueeze(-1) * f                         # gate scalar per pair × feature
        return f                                                        # [P, d_head]

    # ---- residual DISTOGRAM logits per variant (distogram mode): SUM-pool gated pair feats -> res_head ----
    def residual_logits(self, s: torch.Tensor, z: torch.Tensor, wt: torch.Tensor,
                        cb_pos: torch.Tensor, combo: dict):
        """-> (res_logits [Q, n_bins], sum_s [Q]).  res_logits = res_head( Σ_pairs g(d)·φ(z_ij,aa) )
        (sum-pool over a variant's C(k,2) pairs); sum_s = Σ frozen single conditional means. The CE
        loss (train) uses res_logits vs the binned residual (exp − sum_s); composition/eval decodes
        E[res_logits] and adds sum_s."""
        Q = int(combo["n_combo"])
        if Q == 0:
            return z.new_zeros(0, self.n_bins), s.new_zeros(0)
        s_val = s[combo["combo_single_node"], combo["combo_single_aa"]]              # [S]
        sum_s = s.new_zeros(Q).index_add(0, combo["combo_single_gid"], s_val)        # [Q]
        f = self.pair_feats(z, wt, cb_pos, combo["combo_pair_i"], combo["combo_pair_j"],
                            combo["combo_pair_ai"], combo["combo_pair_aj"])          # [P, d_head]
        pooled = z.new_zeros(Q, self.d_head)
        if f.numel():
            pooled = pooled.index_add(0, combo["combo_pair_gid"], f)                 # SUM-pool [Q, d_head]
        res_logits = self.res_head(pooled)                                          # [Q, n_bins]
        return res_logits, sum_s

    # ---- composed variant ΔΔG = Σ s + Σ gated ε (memory-safe: only queried pairs) ----
    def composed_ddg(self, s: torch.Tensor, z: torch.Tensor, wt: torch.Tensor,
                     cb_pos: torch.Tensor, combo: dict, return_eps: bool = False):
        """combo = build_combo_arrays output (offset 0, per-complex). -> [Q] variant ΔΔG.
        return_eps=True also returns the raw per-pair gated ε [P] (for an ε-magnitude shrinkage penalty).
        Default False keeps every existing caller (eval/OOF/forward) unchanged."""
        if self.epi_output == "distogram":                                           # residual distogram
            res_logits, sum_s = self.residual_logits(s, z, wt, cb_pos, combo)
            e_res = (expected_ddg_from_logits(res_logits, centers=self.res_centers)
                     if res_logits.numel() else sum_s.new_zeros(sum_s.shape[0]))
            out = sum_s + e_res                                                       # [Q] scalar ΔΔG
            return (out, res_logits) if return_eps else out
        Q = int(combo["n_combo"])
        if Q == 0:
            return (s.new_zeros(0), s.new_zeros(0)) if return_eps else s.new_zeros(0)
        s_val = s[combo["combo_single_node"], combo["combo_single_aa"]]              # [S]
        sum_s = s.new_zeros(Q).index_add(0, combo["combo_single_gid"], s_val)        # [Q]
        eps = self.eps_for_pairs(z, wt, cb_pos, combo["combo_pair_i"], combo["combo_pair_j"],
                                 combo["combo_pair_ai"], combo["combo_pair_aj"])     # [P]
        if eps.numel():
            sum_eps = s.new_zeros(Q).index_add(0, combo["combo_pair_gid"], eps)      # [Q]
        else:
            sum_eps = s.new_zeros(Q)
        out = sum_s + sum_eps                                                        # [Q]
        if self.moment_head:                                                         # universal moment reorder
            gid = combo["combo_single_gid"]
            cnt = s.new_zeros(Q).index_add(0, gid, torch.ones_like(s_val))
            cc = cnt.clamp_min(1.0)
            mean = sum_s / cc
            ss2 = s.new_zeros(Q).index_add(0, gid, s_val * s_val)
            std = (ss2 / cc - mean * mean).clamp_min(0).sqrt()
            mx = s.new_full((Q,), -1e4).scatter_reduce(0, gid, s_val, reduce="amax", include_self=True)
            mn = s.new_full((Q,), 1e4).scatter_reduce(0, gid, s_val, reduce="amin", include_self=True)
            feats = torch.stack([sum_s, mean, std, mx, mn, cnt], dim=-1)             # [Q,6]
            out = out + self.moment_mlp(feats).squeeze(-1)
        return (out, eps) if return_eps else out

    def forward(self, bundle):
        """For torch.func.functional_call in the L2RW meta step. bundle = (b, d, cb, combo, device);
        returns composed variant ΔΔG [Q]. s/h come from the frozen EGNN (no grad); the Pairformer ε
        path carries gradient w.r.t. the (virtually-updated) trainable params."""
        b, d, cb, combo, device = bundle
        h, s = self.encode_single(b)
        z = self.pair_reps(h, d, b["aa_idx"], b["side"], device)
        if self.epi_output == "distogram":                        # (res_logits [Q,n_bins], sum_s [Q])
            return self.residual_logits(s, z, b["aa_idx"], cb, combo)
        return self.composed_ddg(s, z, b["aa_idx"], cb, combo)    # [Q] scalar

    def kwargs(self) -> dict:
        return {"egnn_kwargs": dict(self.egnn_kwargs), "centers": list(self.centers),
                "n_bins": self.n_bins, "d_single": self.d_single, "d_pair": self.d_pair,
                "n_block": self.n_block, "n_head_attention": self.n_head_attention,
                "n_head_tri_attention": self.n_head_tri_attention, "relpos_k": self.relpos_k,
                "rbf_k": self.rbf_k, "rbf_max": self.rbf_max, "opm_hidden": self.opm_hidden,
                "single_to_pair": self.single_to_pair, "d_head": self.d_head, "d_aa": self.d_aa,
                "use_gate": self.use_gate, "gate_thresh": self.gate_thresh,
                "gate_scale": self.gate_scale, "gate_g_min": self.gate_g_min,
                "eps_init_scale": self.eps_init_scale, "use_pair_rep": self.use_pair_rep,
                "moment_head": self.moment_head, "moment_hidden": self.moment_hidden,
                "epi_output": self.epi_output, "res_centers": self.res_centers,
                "res_edges": self.res_edges}
