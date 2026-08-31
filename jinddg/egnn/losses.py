"""Masked losses for the imbalanced, ORDINAL ddG-class problem.

The three classes are ordered: stabilizing(0) < neutral(1) < destabilizing(2).
Plain cross-entropy / focal loss are order-blind -- they penalise a destab->neutral
mistake (off by 1) exactly as hard as destab->stabilizing (off by 2). The
preferred loss here is `masked_emd_loss`: the squared Earth-Mover's Distance
between the predicted softmax and the one-hot target over the *ordered* classes
(Hou et al., 2016). Because it compares cumulative distributions, an error grows
with the ordinal distance, so being off by 2 costs more than being off by 1 --
while keeping the same (B, L, 3) softmax head.

Both losses support:
  - a per-class weight `alpha` (imbalance: rare 'stabilizing' upweighted), and
  - an optional focal modulator (1-p_true)^gamma (down-weight easy nodes).
Only nodes with mask==1 (a measured FoldX ddG) contribute; the rest are skipped.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _flatten(logits, target, mask):
    """Accept either [N,C]/[N]/[N] (single target) or [N,T,C]/[N,T]/[N,T]
    (per-residue x T amino-acid targets); flatten the leading dims to [M,C]/[M]/[M]
    so the masked-loss logic below is shared."""
    if logits.dim() == 3:
        return (logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1), mask.reshape(-1))
    return logits, target, mask





def _bin_index(yv: torch.Tensor, d: int, lo: float, hi: float, edges=None) -> torch.Tensor:
    """Continuous ΔΔG -> bin index 0..d-1. Uniform (edges=None): floor((y-lo)/(hi-lo)*d).
    NON-UNIFORM: torch.bucketize on the d+1 edge tensor (left-closed [e_k, e_{k+1}); values below
    edges[0] -> bin 0, at/above edges[-1] -> bin d-1). 0 sits exactly on an edge so y<0 and y>=0
    never share a bin."""
    if edges is not None:
        e = torch.as_tensor(edges, device=yv.device, dtype=yv.dtype)
        return torch.bucketize(yv, e[1:-1].contiguous(), right=True).clamp(0, d - 1)
    return (((yv - lo) / (hi - lo)) * d).floor().long().clamp(0, d - 1)


def masked_distribution_ce_loss(logits: torch.Tensor, y_cont: torch.Tensor,
                                mask: torch.Tensor, lo: float = -4.0, hi: float = 8.0,
                                gamma: float = 0.0, alpha: torch.Tensor | None = None,
                                stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                edges=None, reduction: str = "mean") -> torch.Tensor:
    """ΔΔG-distribution cross-entropy (distogram-style). logits [N,T,d] are per-cell bin
    logits; y_cont [N,T] is the CONTINUOUS target ΔΔG, binned on the fly into class indices
    0..d-1 (values outside the range clamp to the edge bins). Only mask==1 cells contribute.

    Bins: UNIFORM over [lo,hi] (edges=None) OR arbitrary NON-UNIFORM `edges` (d+1 tensor). gamma/alpha
    are accepted for a drop-in signature: alpha[d] optional per-bin weight; gamma>0 focal (1-p_true)^gamma.
    lo/hi/edges are bound via functools.partial in train.py. reduction='none' returns the per-masked-entry
    vector [M] (for the L2RW meta reweighter); 'mean' returns the scalar mean."""
    logits, y_cont, mask = _flatten(logits, y_cont, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        if reduction == "none":
            return logits.new_zeros(0)
        return logits.sum() * 0.0
    lv = logits[valid]                                          # [M,d]
    d = lv.shape[-1]
    yv = y_cont[valid].to(lv.dtype)                             # [M] continuous ΔΔG
    idx = _bin_index(yv, d, lo, hi, edges)                      # [M] bin index
    logp = F.log_softmax(lv, dim=-1)                            # [M,d]
    logpt = logp.gather(1, idx.unsqueeze(1)).squeeze(1)         # [M]
    loss = -logpt
    if gamma > 0:
        pt = logpt.exp().clamp(max=1.0)
        loss = ((1.0 - pt) ** gamma) * loss
    if alpha is not None:
        loss = alpha.to(lv.device)[idx] * loss
    if stab_weight != 1.0:                       # flat upweight: cells with ΔΔG < stab_thresh
        loss = loss * torch.where(yv < stab_thresh, yv.new_tensor(stab_weight), yv.new_tensor(1.0))
    return loss if reduction == "none" else loss.mean()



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
    p = F.softmax(logits, dim=-1)
    return (p * cen).sum(dim=-1)


def masked_distribution_emd_loss(logits: torch.Tensor, y_cont: torch.Tensor, mask: torch.Tensor,
                                 edges, centers, gamma: float = 0.0,
                                 alpha: torch.Tensor | None = None,
                                 stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                 reduction: str = "mean") -> torch.Tensor:
    """ORDINAL squared-EMD loss for the ΔΔG-distribution head, in ΔΔG UNITS (center-aware).

    Like masked_emd_loss (Hou et al. 2016, squared cumulative-CDF distance) but (a) the target is the
    CONTINUOUS ΔΔG binned on the fly (hard bin via `edges`, identical to the CE binning so CE vs EMD
    differ ONLY in the loss), and (b) each cumulative-difference term is weighted by the ΔΔG gap between
    adjacent bin CENTERS -- so the penalty is the Cramér/1-Wasserstein² distance measured in kcal/mol,
    NOT in (meaningless-for-non-uniform-bins) bin-index units:
        EMD = sum_{k=0}^{d-2} ( CDF_p(k) - CDF_t(k) )^2 * (center_{k+1} - center_k).
    For uniform bins the gaps are constant, so this is the classic squared-EMD scaled by the bin width.
    gamma>0 focal; alpha[d] per-bin weight at the target bin; reduction='none'->[M] for the reweighter."""
    logits, y_cont, mask = _flatten(logits, y_cont, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        return logits.new_zeros(0) if reduction == "none" else logits.sum() * 0.0
    lv = logits[valid]                                          # [M,d]
    d = lv.shape[-1]
    yv = y_cont[valid].to(lv.dtype)                             # [M] continuous ΔΔG
    idx = _bin_index(yv, d, -4.0, 8.0, edges)                   # [M] target bin (edges required here)
    p = F.softmax(lv, dim=-1)                                   # [M,d]
    cdf_p = torch.cumsum(p, dim=-1)                             # [M,d]
    ks = torch.arange(d, device=p.device).unsqueeze(0)         # [1,d]
    cdf_t = (ks >= idx.unsqueeze(1)).to(p.dtype)               # [M,d] step CDF of the one-hot target
    cen = torch.as_tensor(centers, device=p.device, dtype=p.dtype)   # [d] bin centers (ΔΔG)
    gap = torch.zeros(d, device=p.device, dtype=p.dtype)
    gap[:-1] = cen[1:] - cen[:-1]                              # [d]; last term weight 0 (CDF=1 both)
    loss = ((cdf_p - cdf_t) ** 2 * gap.unsqueeze(0)).sum(dim=-1)   # [M] ΔΔG-metric squared-EMD
    if gamma > 0:
        pt = p.gather(1, idx.unsqueeze(1)).squeeze(1).clamp(max=1.0)
        loss = ((1.0 - pt) ** gamma) * loss
    if alpha is not None:
        loss = alpha.to(lv.device)[idx] * loss
    if stab_weight != 1.0:
        loss = loss * torch.where(yv < stab_thresh, yv.new_tensor(stab_weight), yv.new_tensor(1.0))
    return loss if reduction == "none" else loss.mean()


# --- IEG (Zhang et al. 2020) helpers on the distribution head ---------------------------




def inverse_freq_alpha(counts, n_classes: int, device=None,
                       normalize: bool = True, power: float = 1.0) -> torch.Tensor:
    """Per-class alpha = (1/freq)**power (optionally renormalised to mean 1).

    power=1.0 -> full inverse-frequency (strong up-weighting of rare classes);
    power<1.0 -> RELAXED weighting (0.5 = sqrt, milder); power=0 -> uniform.
    `counts` is a length-`n_classes` sequence of label counts."""
    c = torch.tensor([max(int(x), 1) for x in counts], dtype=torch.float)
    w = (c.sum() / (n_classes * c)) ** power            # inverse frequency, dampened
    if normalize:
        w = w / w.mean()
    return w.to(device) if device is not None else w



def masked_stab_rank_loss(logits: torch.Tensor, y_cont: torch.Tensor, mask: torch.Tensor,
                          batch_ids: torch.Tensor, centers, thresh: float = -0.5,
                          margin: float = 0.1, neg_cap: int = 20) -> torch.Tensor:
    """PER-COMPLEX pairwise-margin loss that pushes the stabilizing-tail score of TRUE strong-stabilizers
    (y_cont < thresh) ABOVE that of non-stabilizers (y_cont >= thresh) -- directly targets EF@top-p%.

    Per-cell stab-score s = P[ΔΔG < thresh] = sum of softmax over bins whose CENTER < thresh (exactly the
    tail-mass EF ranks by). Per graph: mean over (positive, hard-negative) pairs of
    softplus(margin - (s_pos - s_neg)); the neg_cap HARDEST negatives (highest s -- the ones that would
    displace true stabilizers from the top-p%) are used. Only the stab/non-stab BOUNDARY is penalised
    (not full-list order), so bulk ranking is left largely intact. Graphs with 0 positives OR 0 negatives
    contribute nothing; returns the scalar mean over contributing graphs (0 if none).
    logits [N,T,d], y_cont/mask [N,T], batch_ids [N]; centers len d (per-bin ΔΔG, same as eval)."""
    N, T, d = logits.shape
    cen = torch.as_tensor(centers, device=logits.device, dtype=logits.dtype)
    lt = cen < thresh                                            # [d] stabilizing-tail bins
    if int(lt.sum()) == 0:
        return logits.sum() * 0.0
    s = F.softmax(logits, dim=-1)[..., lt].sum(-1).reshape(-1)   # [N*T] tail-mass per cell
    y = y_cont.reshape(-1)
    valid = mask.reshape(-1).bool()
    gid = batch_ids.view(N, 1).expand(N, T).reshape(-1)
    terms: list[torch.Tensor] = []
    for g in range(int(batch_ids.max().item()) + 1):
        sel = valid & (gid == g)
        if int(sel.sum()) < 2:
            continue
        yg = y[sel]
        sg = s[sel]
        pos = yg < thresh
        if int(pos.sum()) == 0 or int((~pos).sum()) == 0:
            continue
        s_pos = sg[pos]
        s_neg = sg[~pos]
        if s_neg.numel() > neg_cap:                             # hardest negatives (highest tail-mass)
            s_neg = torch.topk(s_neg, neg_cap).values
        diff = margin - (s_pos.unsqueeze(1) - s_neg.unsqueeze(0))   # [|pos|, |neg|]
        terms.append(F.softplus(diff).mean())
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


def composed_tailmass_rank_loss(res_logits: torch.Tensor, A: torch.Tensor, y_cont: torch.Tensor,
                                thresholds, margin: float = 0.1, neg_cap: int = 20) -> torch.Tensor:
    """PER-COMPLEX pairwise-margin on the COMPOSED multi-mut tail-mass, for the distogram-ε head.

    The composed stab tail-mass of variant q at threshold T is a DIFFERENTIABLE linear functional of the
    residual-ε softmax:  m[q,t] = P[ΔΔG(M)<T_t] = Σ_k softmax(res_logits[q])_k · A[q,k,t],  where
    A[q,k,t] = F_base^q(T_t − c_k) is the (frozen, no-grad) CDF of the single-mutant convolution evaluated
    at T minus each residual-bin center c_k. This is EXACTLY the statistic analysis/multi_dist_eps_ef.py
    ranks held-out variants by -> training it closes the train(residual-CE)/eval(tail-mass-rank) mismatch.

    Loss = mean over thresholds (with both classes present) of the masked_stab_rank_loss margin form:
    push m of TRUE strong-stabilizers (y_cont<T) above non-stabilizers; the neg_cap HARDEST negatives
    (highest m -- would displace true stabilizers from the top-p%) are used. Gradient flows ONLY through
    res_logits (A detached). res_logits [Q,d], A [Q,d,Tn], y_cont [Q], thresholds len Tn.
    """
    if res_logits.numel() == 0:
        return res_logits.sum() * 0.0
    p = F.softmax(res_logits, dim=-1)                              # [Q,d]
    m = torch.einsum("qd,qdt->qt", p, A.detach())                 # [Q,Tn] composed tail-mass
    terms: list[torch.Tensor] = []
    for t, T in enumerate(thresholds):
        pos = y_cont < T
        if int(pos.sum()) == 0 or int((~pos).sum()) == 0:
            continue
        mt = m[:, t]
        s_pos = mt[pos]
        s_neg = mt[~pos]
        if s_neg.numel() > neg_cap:                               # hardest negatives (highest tail-mass)
            s_neg = torch.topk(s_neg, neg_cap).values
        terms.append(F.softplus(margin - (s_pos.unsqueeze(1) - s_neg.unsqueeze(0))).mean())
    if not terms:
        return res_logits.sum() * 0.0
    return torch.stack(terms).mean()



def within_complex_rank_loss(pred: torch.Tensor, y: torch.Tensor,
                             binding: torch.Tensor | None = None, *, tau: float = 1.0,
                             gap: float = 0.25, weight_by_gap: bool = True, gap_cap: float = 2.0,
                             nonbinder_cap: int | None = 128) -> torch.Tensor:
    """WITHIN-COMPLEX pairwise RankNet-logistic ranking loss on the COMPOSED ΔΔG of ONE complex's
    variants (used for PROXY label_kinds apparent_kd/enrichment/proxy_ratio, whose absolute ΔΔG scale
    is assay-specific/compressed but whose within-complex ORDER is meaningful).

    For all pairs (i,j): Δp=pred_i-pred_j, Δy=y_i-y_j (y>0 = weaker binding). Keep pairs with
    |Δy| >= gap (drops near-tie noise AND censored non-binder ties). Per-pair convex discordance
    surrogate softplus(-sign(Δy)*Δp/tau) (want pred to follow the y order); weighted by min(|Δy|,gap_cap)
    if weight_by_gap; weighted MEAN over kept pairs -> O(1) per complex regardless of variant count.
    Minimizing it maximizes concordant pairs = Kendall τ (monotone in Spearman = the eval metric).
    Under the frozen backbone the additive Σs cancels in every Δp, so gradient reaches ε ONLY on
    mis-ordered / small-margin pairs (exactly the epistatic pairs the pairwise head models).

    binding [q] 0/1 (0 = censored non-binder at floor/cap): non-binder↔non-binder pairs (Δy=0) drop
    via the gap filter; binder↔non-binder pairs are KEPT (their sign is valid). If nonbinder_cap is set,
    non-binders are subsampled to that many before pairing (keep all binders) so they don't swamp the
    within-binder order on dense landscapes. Returns a scalar; pred.sum()*0 (grad-connected zero) if no
    kept pair (matches the module's masked-loss convention)."""
    q = int(pred.numel())
    if q < 2:
        return pred.sum() * 0.0
    if binding is not None and nonbinder_cap is not None:
        nb = binding == 0
        if int(nb.sum()) > nonbinder_cap:
            nb_idx = torch.nonzero(nb, as_tuple=False).flatten()
            perm = torch.randperm(nb_idx.numel(), device=pred.device)[:nonbinder_cap]
            keep_mask = ~nb
            keep_mask[nb_idx[perm]] = True
            pred = pred[keep_mask]; y = y[keep_mask]
            q = int(pred.numel())
            if q < 2:
                return pred.sum() * 0.0
    iu, ju = torch.triu_indices(q, q, offset=1, device=pred.device)
    dp = pred[iu] - pred[ju]
    dy = y[iu] - y[ju]
    keep = dy.abs() >= gap
    if int(keep.sum()) == 0:
        return pred.sum() * 0.0
    dp = dp[keep]; dy = dy[keep]
    per = F.softplus(-torch.sign(dy) * dp / tau)                # [P] logistic discordance surrogate
    if weight_by_gap:
        w = dy.abs().clamp(max=gap_cap)
        return (w * per).sum() / w.sum().clamp_min(1e-6)
    return per.mean()


def masked_within_complex_rank_loss(pred_ddg: torch.Tensor, y: torch.Tensor, rank_mask: torch.Tensor,
                                    binding: torch.Tensor | None, batch_ids: torch.Tensor, *,
                                    tau: float = 1.0, gap: float = 0.25, gap_cap: float = 2.0,
                                    nonbinder_cap: int | None = 128, min_variants: int = 2) -> torch.Tensor:
    """Per-COMPLEX within_complex_rank_loss over the ranking-kind cells of a flat batch (ddgsrc single
    fine-tune). Mirrors masked_stab_rank_loss's per-graph batch_ids grouping. `pred_ddg`/`y`/`rank_mask`/
    `binding` are [N,T] (pred_ddg = expected ΔΔG from the distribution head), `batch_ids` [N]. For each
    graph g, gather cells with rank_mask==1 (>= min_variants) and apply within_complex_rank_loss on the
    predicted vs label ΔΔG order; mean over contributing complexes. pred_ddg.sum()*0 (grad-connected
    zero) if none contributes (matches the module's masked-loss convention)."""
    N, T = pred_ddg.shape
    if batch_ids.numel() == 0:
        return pred_ddg.sum() * 0.0
    p = pred_ddg.reshape(-1)
    yv = y.reshape(-1)
    rm = rank_mask.reshape(-1).bool()
    bd = binding.reshape(-1) if binding is not None else None
    gid = batch_ids.view(N, 1).expand(N, T).reshape(-1)
    terms: list[torch.Tensor] = []
    for g in range(int(batch_ids.max().item()) + 1):
        sel = rm & (gid == g)
        if int(sel.sum()) < min_variants:
            continue
        terms.append(within_complex_rank_loss(
            p[sel], yv[sel], (bd[sel] if bd is not None else None),
            tau=tau, gap=gap, weight_by_gap=True, gap_cap=gap_cap, nonbinder_cap=nonbinder_cap))
    if not terms:
        return pred_ddg.sum() * 0.0
    return torch.stack(terms).mean()
