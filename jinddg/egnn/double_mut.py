"""Double-mutation ΔΔG-distribution model on top of the default EGNN backbone.

ONE model, two heads, jointly trained (backbone NOT frozen):

  * single head : the default EGNN head -> [L, 20, n_bins] per-(residue, target-AA) ΔΔG
                  DISTRIBUTION (nu15 distogram; identical to the l2rwsr_l3 default).
  * pair  head  : per residue-pair (i, j) a DOUBLE-mutation ΔΔG distribution
                  [., 20, 20, n_bins] (400 target-AA combos x n_bins), DIRECT full ΔΔG,
                  symmetric M[i,j,a,b] == M[j,i,b,a].

The pair track predicts the FULL double ΔΔG (direct, not a residual) but is ANCHORED on the
single head's additive prediction so it starts at (and never underperforms) the additive baseline:

  logits_pair[a,b,:] = pair_MLP(pairfeat)[a,b,:] + log( softbin( E_i[a] + E_j[b] ) )

where E_i[a] = E[single ΔΔG(i->a)] from the single head. The pair-MLP's last layer is ZERO-init,
so at start logits == log(additive soft-bin) => the model reproduces the additive baseline, and
training only learns the epistatic correction on top. The additive per-AA vectors E_i, E_j are also
INJECTED as pair features (so the correction MLP can condition on the additive magnitudes).

Pair representation inputs from the EGNN node embeddings h[L,d]:
  OuterProductMean(h) + relpos + CB distogram (virtual CB) + pairwise WT-aatype + additive (E_i,E_j).
Only labelled/queried (i,j) pairs are gathered (`multi_logits_for_pairs`) -- the full
[L,L,400,n_bins] tensor is NEVER materialised.

Batch layout: EGNN runs on a FLAT batch (dataset.collate). The pair head consumes FLAT per-node
arrays the caller adds: cb_pos[Ntot,3], res_idx[Ntot], chain_id[Ntot]. Pair indices are FLAT node
indices; a double mutation is intra-complex so a pair never crosses graphs. ALL params trainable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jinddg import config as C
from jinddg.egnn.model import build_model

N_AA = 20                       # target-AA axis = config.AA_ORDER[:20]


def virtual_cb(X: torch.Tensor) -> torch.Tensor:
    """Ideal-geometry virtual CB from backbone atoms X[...,4,3] = (N, CA, C, O).
    Same formula as egnn/mpnn.py (ProteinMPNN). Returns [...,3]."""
    b = X[..., 1, :] - X[..., 0, :]         # CA - N
    c = X[..., 2, :] - X[..., 1, :]         # C  - CA
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[..., 1, :]


class DoubleMutModel(nn.Module):
    def __init__(self, egnn_kwargs: dict, centers, n_bins: int = 15,
                 opm_c: int = 32, d_pair: int = 128, relpos_k: int = 32,
                 cb_bins: int = 16, cb_max: float = 22.0, d_aa: int = 32,
                 d_head: int = 128, dropout: float = 0.1, additive_anchor: bool = True,
                 anchor_tau: float = 1.0, inject_single: bool = True,
                 anchor_mode: str = "gaussian", double_bin_scheme: str = "",
                 resid_cutoff: float = 0.0):
        super().__init__()
        kw = dict(egnn_kwargs)
        kw["n_classes"] = n_bins                        # single head emits the ΔΔG distribution
        self.egnn = build_model(kw)                     # EGNN backbone + single head (self.egnn.head)
        self.egnn_kwargs = dict(kw)
        dim = int(kw.get("dim", 128))
        self.dim = dim
        self.n_bins = int(n_bins)
        self.n_targets = int(kw.get("n_targets", C.N_TARGETS))
        self.relpos_k = int(relpos_k)
        self.cb_bins = int(cb_bins)
        self.cb_max = float(cb_max)
        self.opm_c = int(opm_c)
        self.d_pair = int(d_pair)
        self.d_aa = int(d_aa)
        self.additive_anchor = bool(additive_anchor)
        self.anchor_tau = float(anchor_tau)
        self.anchor_mode = str(anchor_mode)              # "gaussian" (v2) | "sum_dist" (v3)
        self.inject_single = bool(inject_single)         # concat single-head E_i,E_j into pair feat
        self.resid_cutoff = float(resid_cutoff)           # composed multi: only add ε for pairs with CA dist < this (0=all)
        self.centers = [float(x) for x in centers]       # SINGLE-head bins (nu15): E_i/E_j + single decode
        # DOUBLE-head bins: dnu15 (double-fit) if given, else = single bins. The double head's logits,
        # anchor, and E/tail-mass decode all live on these bins; the single head stays on `centers`.
        self.double_bin_scheme = str(double_bin_scheme)
        if self.double_bin_scheme:
            dedges, dcenters = C.dist_bins(self.double_bin_scheme, -6.0, 8.0, self.n_bins)
        else:
            dedges, dcenters = None, list(self.centers)
        self.double_centers = [float(x) for x in dcenters]
        self.double_edges = [float(x) for x in dedges] if dedges is not None else None

        # OuterProductMean: h -> a,b (opm_c) -> flatten(a_i (x) b_j) -> d_pair
        self.opm_a = nn.Linear(dim, opm_c)
        self.opm_b = nn.Linear(dim, opm_c)
        self.opm_out = nn.Linear(opm_c * opm_c, d_pair)

        n_rel = 2 * relpos_k + 1
        self.pair_aa_embed = nn.Embedding(C.N_AA, d_aa)  # WT aatype (X=20 allowed)
        # + 2*n_targets = single-head additive per-AA expected-ΔΔG vectors (E_i[20], E_j[20]) if injected
        pair_in = d_pair + (n_rel + 1) + cb_bins + 2 * d_aa + (2 * self.n_targets if self.inject_single else 0)
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_in),
            nn.Linear(pair_in, d_head), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_head, d_head), nn.SiLU(),
            nn.Linear(d_head, N_AA * N_AA * n_bins),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)         # zero-init -> start at the additive anchor
        nn.init.zeros_(self.pair_mlp[-1].bias)
        self.register_buffer("cb_edges", torch.linspace(0.0, cb_max, cb_bins + 1)[1:-1].contiguous())
        self.register_buffer("bin_centers", torch.tensor(self.centers, dtype=torch.float32))
        self.register_buffer("dbl_centers", torch.tensor(self.double_centers, dtype=torch.float32))
        # single->double bin remap [n_single, n_double]: nu15 bin j -> the dnu15 bin containing its
        # center. Used by the sum_dist anchor to express the single-bin additive mixture on the double
        # bins. Identity when the double scheme == single scheme.
        if self.double_edges is not None:
            de = torch.tensor(self.double_edges)
            k = torch.bucketize(self.bin_centers, de[1:-1].contiguous(), right=True).clamp(0, self.n_bins - 1)
            s2d = torch.zeros(self.n_bins, self.n_bins)
            s2d[torch.arange(self.n_bins), k] = 1.0
        else:
            s2d = torch.eye(self.n_bins)
        self.register_buffer("s2d", s2d)

    # ---- backbone / single head ---------------------------------------------------------
    def encode(self, batch: dict) -> torch.Tensor:
        return self.egnn.encode(batch)                  # [Ntot, dim]

    def single_logits(self, h: torch.Tensor) -> torch.Tensor:
        lg = self.egnn.head(h).view(-1, self.n_targets, self.n_bins)   # [Ntot, 20, n_bins]
        if getattr(self.egnn, "lws", False):
            lg = lg * self.egnn.lws_scale
        return lg

    def _e_single(self, h: torch.Tensor) -> torch.Tensor:
        """Per-node per-AA expected single-mut ΔΔG [Ntot, 20] from the single head."""
        p = F.softmax(self.single_logits(h), dim=-1)                   # [N,20,d]
        return (p * self.bin_centers).sum(-1)                          # [N,20]

    def _anchor_bias(self, add: torch.Tensor) -> torch.Tensor:
        """SMOOTH additive prior in logit space: bias[..., bin] = -(center_bin - add)^2 / (2 tau^2)
        for the additive ΔΔG `add` [...]. Added to the pair logits -> at raw==0 the distribution is a
        Gaussian (width tau, kcal/mol) centred on the additive value, so E[ΔΔG] ≈ additive; the
        pair-MLP correction shifts it. No hard bin cliffs (unlike a soft-bin delta) -> stable CE.
        Out-of-place / arithmetic-only (double-backward-safe); differentiable in `add`."""
        cen = self.dbl_centers.view(*([1] * add.dim()), -1)            # [1..,d] DOUBLE bins
        return -((cen - add.unsqueeze(-1)) ** 2) / (2.0 * self.anchor_tau ** 2)

    # ---- pair track ----------------------------------------------------------------------
    def _relpos(self, res_i, res_j, same_chain) -> torch.Tensor:
        k = self.relpos_k
        diff = (res_i - res_j).clamp(-k, k) + k
        oh = F.one_hot(diff, num_classes=2 * k + 1).float()
        oh = oh * same_chain.unsqueeze(-1).float()
        inter = (~same_chain).float().unsqueeze(-1)
        return torch.cat([oh, inter], dim=-1)

    def _cb_distogram(self, cb_i, cb_j) -> torch.Tensor:
        d = (cb_i - cb_j).norm(dim=-1)
        idx = torch.bucketize(d, self.cb_edges)
        return F.one_hot(idx.clamp(0, self.cb_bins - 1), num_classes=self.cb_bins).float()

    def _pair_feat(self, h, batch, idx_i, idx_j, e_single) -> torch.Tensor:
        """Ordered pair feature [P, pair_in] for (idx_i -> node i, idx_j -> node j)."""
        a = self.opm_a(h)[idx_i]
        b = self.opm_b(h)[idx_j]
        opm = self.opm_out((a.unsqueeze(2) * b.unsqueeze(1)).reshape(a.shape[0], -1))
        res = batch["res_idx"]; ch = batch["chain_id"]
        relpos = self._relpos(res[idx_i], res[idx_j], ch[idx_i] == ch[idx_j])
        cb = batch["cb_pos"]
        cbd = self._cb_distogram(cb[idx_i], cb[idx_j])
        aa = batch["aa_idx"]
        aa_i = self.pair_aa_embed(aa[idx_i].clamp(0, C.N_AA - 1))
        aa_j = self.pair_aa_embed(aa[idx_j].clamp(0, C.N_AA - 1))
        feats = [opm, relpos, cbd, aa_i, aa_j]
        if self.inject_single:
            feats += [e_single[idx_i], e_single[idx_j]]
        return torch.cat(feats, dim=-1)

    def multi_logits_for_pairs(self, h, batch, idx_i, idx_j) -> torch.Tensor:
        """Symmetric double-mut distribution logits for P pairs: [P, 20, 20, n_bins].
        DIRECT full ΔΔG, anchored on the single-head additive distribution (zero-init pair MLP)."""
        P = idx_i.shape[0]
        if P == 0:
            return h.new_zeros(0, N_AA, N_AA, self.n_bins)
        # DETACH: the single-head additive prediction is a FIXED reference for the anchor + feature
        # injection. Without detach the double loss backprops into the single head (via e_single) and
        # corrupts it (fits FoldX doubles, destroys the DMS-good warm-start -> single ρ collapses).
        # The single head still trains via its OWN loss; EGNN + pair head still get double gradient
        # through the OPM path (opm_a/opm_b on h) -- no track is frozen. Computed only when used
        # (anchor or feature injection); v1 (both off) skips it.
        if self.inject_single or self.additive_anchor:
            p_single = F.softmax(self.single_logits(h), dim=-1).detach()   # [N,20,d] single-mut dists
            e_single = (p_single * self.bin_centers).sum(-1)               # [N,20] expected ΔΔG
        else:
            p_single = None
            e_single = h.new_zeros(h.shape[0], self.n_targets)
        feat = torch.cat([self._pair_feat(h, batch, idx_i, idx_j, e_single),
                          self._pair_feat(h, batch, idx_j, idx_i, e_single)], dim=0)
        raw = self.pair_mlp(feat).view(2 * P, N_AA, N_AA, self.n_bins)
        raw = 0.5 * (raw[:P] + raw[P:].permute(0, 2, 1, 3))            # symmetrise
        if self.additive_anchor:
            if self.anchor_mode == "sum_dist":
                # v3 anchor: initial distribution = normalize(single_i + single_j) (sum of the two
                # single-mut ΔΔG distributions). zero-init pair MLP -> softmax(logits) == this mixture.
                # The single dists live on the SINGLE (nu15) bins; remap (@s2d) onto the DOUBLE bins.
                si = p_single[idx_i].unsqueeze(2)                     # [P,20,1,d_single]
                sj = p_single[idx_j].unsqueeze(1)                     # [P,1,20,d_single]
                anchor = (si + sj)                                   # [P,20,20,d_single]
                anchor = anchor / anchor.sum(-1, keepdim=True).clamp_min(1e-8)
                anchor = anchor @ self.s2d                           # -> [P,20,20,d_double]
                anchor = anchor / anchor.sum(-1, keepdim=True).clamp_min(1e-8)
                raw = raw + anchor.clamp_min(1e-8).log()             # log-anchor (smooth mixture, double bins)
            else:                                                     # v2 anchor: Gaussian of E_i+E_j
                ei = e_single[idx_i]; ej = e_single[idx_j]           # [P,20]
                add = ei.unsqueeze(2) + ej.unsqueeze(1)              # [P,20,20] additive ΔΔG(a,b)
                raw = raw + self._anchor_bias(add)
        return raw

    def multi_cell_logits(self, h, batch, idx_i, idx_j, aa_i, aa_j) -> torch.Tensor:
        """Labelled (aa_i, aa_j) cell logits of each pair -> [P, n_bins]. EFFICIENT: gathers only the
        needed rows of the pair-MLP's last layer (n_bins per cell) instead of materialising the full
        [P, 20, 20, n_bins] grid + softmax -- the last Linear (d_head -> 400*n_bins) is by far the
        dominant cost. Mathematically identical to gathering from multi_logits_for_pairs for the
        gaussian/no anchor (linear last layer + linear symmetrise + additive Gaussian bias). The
        sum_dist anchor (v3) needs the full single-dist mixture, so it falls back to the full path.
        (Dropout in the MLP body is off in eval; in train the two feat halves draw independent masks,
        statistically equivalent to the full path's single mask.)"""
        if self.additive_anchor and self.anchor_mode == "sum_dist":
            m = self.multi_logits_for_pairs(h, batch, idx_i, idx_j)
            p = torch.arange(m.shape[0], device=m.device)
            return m[p, aa_i, aa_j]
        P = idx_i.shape[0]
        if P == 0:
            return h.new_zeros(0, self.n_bins)
        if self.inject_single or self.additive_anchor:
            e_single = (F.softmax(self.single_logits(h), dim=-1) * self.bin_centers).sum(-1).detach()
        else:
            e_single = h.new_zeros(h.shape[0], self.n_targets)
        feat_ij = self._pair_feat(h, batch, idx_i, idx_j, e_single)
        feat_ji = self._pair_feat(h, batch, idx_j, idx_i, e_single)
        z_ij = self.pair_mlp[:-1](feat_ij)                              # [P, d_head] (all but last Linear)
        z_ji = self.pair_mlp[:-1](feat_ji)
        last = self.pair_mlp[-1]; nb = self.n_bins
        base = torch.arange(nb, device=h.device)
        cell_ij = (aa_i * N_AA + aa_j).unsqueeze(1) * nb + base          # [P, nb] rows for (aa_i,aa_j)
        cell_ji = (aa_j * N_AA + aa_i).unsqueeze(1) * nb + base          # [P, nb] rows for (aa_j,aa_i)
        raw_ij = (last.weight[cell_ij] * z_ij.unsqueeze(1)).sum(-1) + last.bias[cell_ij]   # [P, nb]
        raw_ji = (last.weight[cell_ji] * z_ji.unsqueeze(1)).sum(-1) + last.bias[cell_ji]   # [P, nb]
        raw = 0.5 * (raw_ij + raw_ji)                                   # symmetrise at the cell
        if self.additive_anchor:                                        # gaussian anchor at the cell
            add = e_single[idx_i, aa_i] + e_single[idx_j, aa_j]         # [P]
            raw = raw + self._anchor_bias(add)
        return raw

    def multi_composed_logits(self, h, batch) -> torch.Tensor:
        """Composed k-mut ΔΔG DISTRIBUTION [Q, n_bins] via pairwise-residual truncation (Q combos):

          ΔΔG(combo) = Σ_m E_single_m  +  Σ_{m<n} (E_double_mn − E_single_m − E_single_n)

        All E_single terms are DETACHED (the single head is trained only by its own CE; the composed
        loss trains the PAIR head via E_double). Zero-init pair MLP => ε≈0 => ΔΔG≈Σ singles (additive)
        at start. The scalar is turned into a distribution via the model's Gaussian anchor over the
        DOUBLE (dnu15) bins (_anchor_bias). Memory-safe: only the combos' singles + their C(k,2) pairs
        are gathered. Uses out-of-place index_add (double-backward-safe for the L2RW meta step).

        Batch keys (flat, node-offset applied by the caller): combo_single_node[S], combo_single_aa[S],
        combo_single_gid[S]; combo_pair_i[P], combo_pair_j[P], combo_pair_ai[P], combo_pair_aj[P],
        combo_pair_gid[P]; n_combo (=Q)."""
        ddg = self.multi_composed_ddg(h, batch)                                       # [Q] UNBOUNDED scalar
        if ddg.shape[0] == 0:
            return h.new_zeros(0, self.n_bins)
        return self._anchor_bias(ddg)                                                # [Q, n_bins] Gaussian

    def multi_composed_ddg(self, h, batch) -> torch.Tensor:
        """The composed k-mut ΔΔG as a RAW SCALAR [Q] (UNBOUNDED): Σ_m E_single_m + Σ_{m<n} ε_mn.
        This is the value the Gaussian anchor is centred on; using it directly as the prediction
        removes the [min,max dnu15 center] saturation that E[softmax·centers] imposes. E_single
        DETACHED (composed loss trains the pair head via E_double)."""
        Q = int(batch["n_combo"])
        if Q == 0:
            return h.new_zeros(0)
        e_single = self._e_single(h).detach()                              # [Ntot, 20] FIXED reference
        s_val = e_single[batch["combo_single_node"], batch["combo_single_aa"]]        # [S]
        sum_s = h.new_zeros(Q).index_add(0, batch["combo_single_gid"], s_val)         # [Q]
        pi, pj = batch["combo_pair_i"], batch["combo_pair_j"]
        cell = self.multi_cell_logits(h, batch, pi, pj, batch["combo_pair_ai"], batch["combo_pair_aj"])
        e_dbl = (F.softmax(cell, dim=-1) * self.dbl_centers).sum(-1)                  # [P] E[double]
        eps = e_dbl - e_single[pi, batch["combo_pair_ai"]] - e_single[pj, batch["combo_pair_aj"]]  # [P]
        if self.resid_cutoff > 0.0:                     # only add ε for spatially-local pairs (CA dist < cutoff)
            ca = batch["pos"]                           # [Ntot,3] CA coords (egnn/model.py)
            dca = (ca[pi] - ca[pj]).norm(dim=-1)        # [P] CA-CA distance (Å)
            eps = eps * (dca < self.resid_cutoff).to(eps.dtype)   # far pairs -> ε=0 (pure additive there)
        sum_eps = h.new_zeros(Q).index_add(0, batch["combo_pair_gid"], eps)          # [Q]
        return sum_s + sum_eps                                                        # [Q] composed ΔΔG (unbounded)

    def forward(self, batch: dict):
        """-> (single_logits [Ntot,20,n_bins], multi_cell_logits [P,n_bins] | None,
               multi_composed_logits [Q,n_bins] | None). The 2nd fires when pair_idx_i present, the
        3rd when combo keys present (composed triple/multi path)."""
        h = self.encode(batch)
        single = self.single_logits(h)
        multi = None
        if "pair_idx_i" in batch and batch["pair_idx_i"].numel() > 0:
            multi = self.multi_cell_logits(h, batch, batch["pair_idx_i"], batch["pair_idx_j"],
                                           batch["pair_aa_i"], batch["pair_aa_j"])
        combo = None
        if "combo_single_gid" in batch and int(batch.get("n_combo", 0)) > 0:
            combo = self.multi_composed_logits(h, batch)
        return single, multi, combo

    def kwargs(self) -> dict:
        return {"egnn_kwargs": dict(self.egnn_kwargs), "centers": list(self.centers),
                "n_bins": self.n_bins, "opm_c": self.opm_c, "d_pair": self.d_pair,
                "relpos_k": self.relpos_k, "cb_bins": self.cb_bins, "cb_max": self.cb_max,
                "d_aa": self.d_aa, "additive_anchor": self.additive_anchor,
                "anchor_tau": self.anchor_tau, "inject_single": self.inject_single,
                "anchor_mode": self.anchor_mode, "double_bin_scheme": self.double_bin_scheme,
                "resid_cutoff": self.resid_cutoff}
