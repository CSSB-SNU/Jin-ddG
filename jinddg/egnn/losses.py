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


def masked_focal_loss(logits: torch.Tensor, target: torch.Tensor,
                      mask: torch.Tensor, gamma: float = 2.0,
                      alpha: torch.Tensor | None = None,
                      reduction: str = "mean") -> torch.Tensor:
    """logits [N,C] or [N,T,C]; target/mask matching. alpha [C] optional per-class
    weight. reduction='mean' returns the scalar mean over masked entries (default,
    used by training/eval); reduction='none' returns the per-masked-entry vector [M]
    (alpha/gamma already applied) -- consumed by the meta-learning reweighter."""
    logits, target, mask = _flatten(logits, target, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        if reduction == "none":
            return logits.new_zeros(0)
        return logits.sum() * 0.0          # keeps graph connected, contributes 0
    logits_v = logits[valid]
    target_v = target[valid].long()

    logp = F.log_softmax(logits_v, dim=-1)              # [M,C]
    logpt = logp.gather(1, target_v.unsqueeze(1)).squeeze(1)   # [M]
    pt = logpt.exp().clamp(max=1.0)
    loss = -((1.0 - pt) ** gamma) * logpt               # [M]
    if alpha is not None:
        loss = alpha.to(logits.device)[target_v] * loss
    return loss if reduction == "none" else loss.mean()


def masked_emd_loss(logits: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor, gamma: float = 0.0,
                    alpha: torch.Tensor | None = None,
                    reduction: str = "mean") -> torch.Tensor:
    """Ordinal squared-EMD loss over masked nodes.

    EMD_i = sum_k ( CDF[softmax(logits_i)]_k - CDF[onehot(target_i)]_k )^2.
    For an ordered label space this penalises predictions by how far (in class
    order) their mass sits from the true class: e.g. true=destab(2), predicting
    stabilizing(0) costs ~2 while predicting neutral(1) costs ~1.

    gamma>0 applies a focal modulator (1-p_true)^gamma; alpha[C] is a per-class
    weight (use for imbalance). Accepts [N,C] or [N,T,C]. reduction='mean' (default)
    returns the scalar mean over masked entries; reduction='none' returns the
    per-masked-entry vector [M] (alpha/gamma applied) for the meta-learning reweighter.
    """
    logits, target, mask = _flatten(logits, target, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        if reduction == "none":
            return logits.new_zeros(0)
        return logits.sum() * 0.0
    lv = logits[valid]
    tv = target[valid].long()
    p = F.softmax(lv, dim=-1)                                   # [M,C]
    n_cls = p.shape[1]
    cdf_p = torch.cumsum(p, dim=-1)                             # [M,C]
    ks = torch.arange(n_cls, device=p.device).unsqueeze(0)     # [1,C]
    cdf_t = (ks >= tv.unsqueeze(1)).to(p.dtype)                 # [M,C] step CDF
    loss = ((cdf_p - cdf_t) ** 2).sum(dim=-1)                  # [M]
    if gamma > 0:
        pt = p.gather(1, tv.unsqueeze(1)).squeeze(1).clamp(max=1.0)
        loss = ((1.0 - pt) ** gamma) * loss
    if alpha is not None:
        loss = alpha.to(logits.device)[tv] * loss
    return loss if reduction == "none" else loss.mean()


def masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                      delta: float = 1.0, gamma: float = 0.0,
                      alpha: torch.Tensor | None = None,
                      tail_weight: float = 0.0, tail_thresh: float = 0.0,
                      stab_weight: float = 1.0, stab_thresh: float = -0.85,
                      reduction: str = "mean") -> torch.Tensor:
    """Masked Huber (smooth-L1) regression loss on the CONTINUOUS ΔΔG. pred is the
    regression head output [N,T,1] (or [N,T]); target/mask are [N,T] with target the raw
    ΔΔG. gamma/alpha are accepted for a drop-in signature with the classification losses
    but IGNORED (regression has no class weighting). reduction='none' returns the
    per-masked-entry vector [M] (for the L2RW meta reweighter); 'mean' returns the scalar.

    tail_weight>0 turns on TAIL-WEIGHTED (asymmetric) regression: each cell's loss is scaled
    by w = 1 + tail_weight * relu(tail_thresh - target), so STABILIZING cells (target below
    tail_thresh; more negative -> larger weight) dominate the gradient. Counteracts Huber's
    shrinkage of the rare stabilizing tail (the model otherwise floors predictions near 0 and
    mis-ranks stabilizers). Destabilizing cells (target >= tail_thresh) keep weight 1.

    stab_weight!=1 turns on a FLAT stabilizer upweight: every cell with target < stab_thresh
    gets its loss multiplied by stab_weight (a constant, regardless of depth); cells at/above
    stab_thresh keep weight 1. Unlike the ramp this treats the whole <thresh group uniformly
    (matches 'up-weight all ΔΔG<-0.85 samples'). The two are independent and compose."""
    p = pred.reshape(-1)
    t = target.reshape(-1).to(p.dtype)
    m = mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return p.new_zeros(0) if reduction == "none" else p.sum() * 0.0
    tm = t[m]
    per = F.huber_loss(p[m], tm, delta=delta, reduction="none")     # [M]
    if tail_weight > 0:
        per = per * (1.0 + tail_weight * (tail_thresh - tm).clamp(min=0.0))
    if stab_weight != 1.0:
        per = per * torch.where(tm < stab_thresh, tm.new_tensor(stab_weight), tm.new_tensor(1.0))
    return per if reduction == "none" else per.mean()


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


def masked_distribution_ce_soft(logits: torch.Tensor, y_cont: torch.Tensor,
                                mask: torch.Tensor, lo: float = -4.0, hi: float = 8.0,
                                gamma: float = 0.0, alpha: torch.Tensor | None = None,
                                stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                reduction: str = "mean") -> torch.Tensor:
    """SOFT-target distogram CE: same as masked_distribution_ce_loss but the continuous target
    y_cont is placed on the bin axis with LINEAR interpolation across its two neighbouring bins
    (mass 1-frac / frac) instead of a hard floor. This makes the loss DIFFERENTIABLE w.r.t. y_cont,
    which the crowd layer needs (y_cont = affine-corrected teacher label (y_t-b_t)/s_t, so gradients
    reach the per-teacher scale/bias params). Only mask==1 cells contribute."""
    logits, y_cont, mask = _flatten(logits, y_cont, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        if reduction == "none":
            return logits.new_zeros(0)
        return logits.sum() * 0.0
    lv = logits[valid]                                          # [M,d]
    d = lv.shape[-1]
    yv = y_cont[valid].to(lv.dtype)                             # [M] continuous ΔΔG (corrected)
    pos = (((yv - lo) / (hi - lo)) * d).clamp(0.0, d - 1.0 - 1e-4)   # [M] continuous bin position
    b0 = pos.floor().long().clamp(0, d - 1)                     # lower bin
    b1 = (b0 + 1).clamp(0, d - 1)                               # upper bin
    frac = (pos - b0.to(pos.dtype))                             # [M] interp weight on upper bin
    logp = F.log_softmax(lv, dim=-1)                            # [M,d]
    lp0 = logp.gather(1, b0.unsqueeze(1)).squeeze(1)
    lp1 = logp.gather(1, b1.unsqueeze(1)).squeeze(1)
    logpt = (1.0 - frac) * lp0 + frac * lp1                     # soft-target log-likelihood
    loss = -logpt
    if gamma > 0:
        pt = logpt.exp().clamp(max=1.0)
        loss = ((1.0 - pt) ** gamma) * loss
    if alpha is not None:                                       # per-bin weight at the nearest bin
        nb = torch.where(frac < 0.5, b0, b1)
        loss = alpha.to(lv.device)[nb] * loss
    if stab_weight != 1.0:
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
def soft_bin_target(y_cont: torch.Tensor, mask: torch.Tensor, lo: float = -4.0,
                    hi: float = 8.0, d: int = 32, centers=None) -> torch.Tensor:
    """Continuous ΔΔG -> soft-bin probability distribution over d bins, linear interpolation across the
    two neighbouring bins (mass 1-frac / frac). Returns [M, d] for the mask==1 cells, in the SAME
    flattened order as `logits.reshape(-1, d)[mask.reshape(-1).bool()]`.

    UNIFORM (centers=None): position (y-lo)/(hi-lo)*d, mirrors masked_distribution_ce_soft.
    NON-UNIFORM (centers = d bin centers, sorted): interpolate on the two neighbouring CENTERS so the
    distribution's expected value ≈ y (consistent with expected_ddg_from_logits centers); y outside
    [centers[0], centers[-1]] clamps to the edge bin. REQUIRED for non-uniform schemes so the IEG
    re-label soft target lives on the SAME bins the head predicts over."""
    if y_cont.dim() == 2:
        y_cont = y_cont.reshape(-1)
        mask = mask.reshape(-1)
    valid = mask.bool()
    yv = y_cont[valid].float()                                       # [M]
    m = yv.numel()
    out = yv.new_zeros(m, d)
    if m == 0:
        return out
    if centers is not None:                                          # non-uniform: interpolate on centers
        cen = torch.as_tensor(centers, device=yv.device, dtype=yv.dtype)   # [d] sorted
        yc = yv.clamp(float(cen[0]), float(cen[-1]))
        k = (torch.searchsorted(cen, yc, right=True) - 1).clamp(0, d - 2)  # left center index
        c0 = cen[k]; c1 = cen[k + 1]
        frac = ((yc - c0) / (c1 - c0).clamp(min=1e-6)).clamp(0.0, 1.0)      # mass on k+1
        out.scatter_(1, k.unsqueeze(1), (1.0 - frac).unsqueeze(1))
        out.scatter_add_(1, (k + 1).unsqueeze(1), frac.unsqueeze(1))
        return out
    pos = (((yv - lo) / (hi - lo)) * d).clamp(0.0, d - 1.0 - 1e-4)   # [M] continuous bin position
    b0 = pos.floor().long().clamp(0, d - 1)                          # lower bin
    b1 = (b0 + 1).clamp(0, d - 1)                                    # upper bin
    frac = pos - b0.to(pos.dtype)                                    # [M] mass on upper bin
    out.scatter_(1, b0.unsqueeze(1), (1.0 - frac).unsqueeze(1))
    out.scatter_add_(1, b1.unsqueeze(1), frac.unsqueeze(1))          # b0==b1 edge -> sums to 1
    return out


def masked_distribution_ce_target(logits: torch.Tensor, target_dist: torch.Tensor,
                                  mask: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy of the per-cell predicted bin distribution against an ARBITRARY soft target
    distribution: -sum_bins target * log_softmax(logits), over mask==1 cells only. `target_dist`
    is [M, d] aligned to the valid (mask==1) cells (e.g. from soft_bin_target or a pseudo-label).
    reduction='none' -> [M] per-cell vector (for IEG's per-unit weighting); 'mean' -> scalar mean."""
    if logits.dim() == 3:
        logits = logits.reshape(-1, logits.shape[-1])
        mask = mask.reshape(-1)
    valid = mask.bool()
    if valid.sum() == 0:
        return logits.new_zeros(0) if reduction == "none" else logits.sum() * 0.0
    logp = F.log_softmax(logits[valid], dim=-1)                      # [M,d]
    loss = -(target_dist * logp).sum(dim=-1)                         # [M]
    return loss if reduction == "none" else loss.mean()


def sharpen(p: torch.Tensor, temp: float = 0.5, dim: int = -1) -> torch.Tensor:
    """Temperature sharpening of a probability distribution (IEG eq.3 / MixMatch): p^(1/temp)
    renormalised along `dim`. temp<1 sharpens, temp==1 is identity."""
    if temp == 1.0:
        return p
    pt = p.clamp_min(1e-8).pow(1.0 / temp)
    return pt / pt.sum(dim=dim, keepdim=True).clamp_min(1e-8)


def scatter_valid_to_dense(target_valid: torch.Tensor, mask: torch.Tensor, d: int) -> torch.Tensor:
    """Scatter a per-VALID-cell target distribution `target_valid` [M, d] (in the flattened
    `mask.reshape(-1).bool()` order) back to a DENSE per-node tensor Y [N, T, d] (zeros where
    mask==0). Used by IEG v2 manifold mixup, which mixes node embeddings and must carry each node's
    full [T,d] soft-bin target so the mixed prediction can be scored per cell."""
    n, t = mask.shape
    valid = mask.reshape(-1).bool()                                  # [N*T]
    Y = target_valid.new_zeros(n * t, d)
    Y[valid] = target_valid
    return Y.view(n, t, d)


def masked_sgn_nll_loss(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor,
                        mask: torch.Tensor, logvar_min: float = -7.0, logvar_max: float = 7.0,
                        reduction: str = "mean") -> torch.Tensor:
    """Heteroscedastic Gaussian NLL on the CONTINUOUS ΔΔG (Englesson & Azizpour 2024, SGN
    loss-reweighting half). mu [N,T,1] or [N,T] = predicted mean ΔΔG; logvar [N,T] = predicted
    log-variance (per-cell, from EGNN.var_head); target [N,T] = the (possibly EMA-shifted) ΔΔG;
    mask [N,T]. Per masked cell: 0.5*exp(-logvar)*(target-mu)^2 + 0.5*logvar (const dropped).
    Learning logvar attenuates noisy cells (high σ² -> low weight); logvar is clamped for
    numerical stability. reduction='none' returns the per-masked-entry vector [M]."""
    p = mu.reshape(-1)
    lv = logvar.reshape(-1).clamp(logvar_min, logvar_max)
    t = target.reshape(-1).to(p.dtype)
    m = mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return p.new_zeros(0) if reduction == "none" else p.sum() * 0.0
    pm, lvm, tm = p[m], lv[m], t[m]
    per = 0.5 * torch.exp(-lvm) * (tm - pm) ** 2 + 0.5 * lvm     # [M]
    return per if reduction == "none" else per.mean()


def effective_number_alpha(counts, beta: float = 0.999, device=None,
                           normalize: bool = True) -> torch.Tensor:
    """Class-balanced weights via the EFFECTIVE NUMBER of samples (Cui et al. 2019):
    w_c = (1 - beta) / (1 - beta**n_c), optionally renormalised to mean 1.

    beta in [0,1): beta=0 -> uniform; beta->1 -> approaches full inverse-frequency. Gentler than
    raw inverse-freq for rare classes (the rare ΔΔG bins), so re-balancing the classifier does not
    blow up like a flat large up-weight. `counts` = per-class (per-bin) sample counts."""
    c = torch.tensor([max(int(x), 0) for x in counts], dtype=torch.float)
    eff = 1.0 - torch.pow(torch.tensor(float(beta)), c)         # 1 - beta**n_c
    w = (1.0 - float(beta)) / eff.clamp(min=1e-8)
    w[c == 0] = 0.0                                             # empty bins contribute nothing
    if normalize:
        nz = w[w > 0]
        if nz.numel():
            w = w / nz.mean()
    return w.to(device) if device is not None else w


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


def _sample_ranking_list(sel: np.ndarray, yv: np.ndarray, rng, list_size: int,
                         min_list: int, gap: float, anchor_thresh: float,
                         anchor_fallback: float):
    """Build ONE intra-complex ranking list from the labelled cells of a complex.

    `sel` = flat cell indices of this complex's labelled cells; `yv` = their CONTINUOUS
    true ΔΔG (aligned with `sel`). Returns the flat indices of the chosen cells ordered
    by ascending ΔΔG (the most stabilizing anchor first), or None if no valid list.

    Rule (user spec): pick a random ANCHOR with ΔΔG < anchor_thresh (fall back to
    ΔΔG < anchor_fallback if none; give up if none). Then RANDOM upward walk -- each
    further pick is drawn uniformly from cells whose ΔΔG >= last_pick + gap, up to
    list_size total. The walk is monotone increasing so the chain is already sorted.
    Needs >= min_list cells, else None (a single anchor cannot be ranked)."""
    anchor_mask = yv < anchor_thresh
    if not anchor_mask.any():
        anchor_mask = yv < anchor_fallback
    if not anchor_mask.any():
        return None
    chosen = [int(rng.choice(np.flatnonzero(anchor_mask)))]
    last = yv[chosen[0]]
    while len(chosen) < list_size:
        cand = np.flatnonzero(yv >= last + gap)        # strictly above last -> never reselects
        if cand.size == 0:
            break
        nxt = int(rng.choice(cand))
        chosen.append(nxt)
        last = yv[nxt]
    if len(chosen) < min_list:
        return None
    return sel[np.asarray(chosen, dtype=np.int64)]     # already ascending ΔΔG


def listwise_ranking_loss(pred_ddg: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                          batch_ids: torch.Tensor, *, n_lists: int = 10, list_size: int = 5,
                          min_list: int = 2, gap: float = 0.5, anchor_thresh: float = -0.5,
                          anchor_fallback: float = 0.0, rng=None) -> torch.Tensor:
    """Auxiliary intra-complex LISTWISE (ListMLE) ranking loss on CONTINUOUS ΔΔG.

    Counters the model's weak grasp of the rare STABILIZING tail (the absolute-fit
    Huber/CE loss mis-ranks strong stabilizers). For each complex it samples `n_lists`
    short lists, each anchored on a random stabilizing cell and extended by a random
    >= gap upward walk (see `_sample_ranking_list`), then applies the ListMLE negative
    log-likelihood of the ground-truth order (Xia et al. 2008) so the predicted ΔΔG
    ordering matches the measured one.

    Args:
      pred_ddg [N,T]: predicted ΔΔG per (node, target-AA). reg head -> logits.squeeze(-1);
                      distribution head -> expected_ddg_from_logits(logits). KEEPS grad.
      y [N,T]:        continuous true ΔΔG (constant; only used to build the lists).
      mask [N,T]:     1 for labelled (rankable) cells.
      batch_ids [N]:  per-node graph id (batch['batch']) -> groups cells by complex.
      rng:            numpy Generator (seed per step for reproducibility); default fresh.

    Score s = -pred_ddg (lower ΔΔG = stronger binding = higher rank). Returns the mean
    ListMLE over all sampled lists, or pred_ddg.sum()*0 (graph-connected 0) if none -- so
    a batch with no stabilizers contributes nothing, matching the masked-loss convention."""
    n, t = pred_ddg.shape
    pred_flat = pred_ddg.reshape(-1)                              # [N*T] grad-carrying
    valid_flat = mask.reshape(-1).bool()
    if int(valid_flat.sum()) == 0:
        return pred_ddg.sum() * 0.0
    if rng is None:
        rng = np.random.default_rng()

    # sampling runs on the CONSTANT true ΔΔG (no grad): build flat-index lists on CPU.
    y_np = y.reshape(-1).detach().cpu().numpy()
    valid_np = valid_flat.cpu().numpy()
    gid_np = (batch_ids.view(n, 1).expand(n, t).reshape(-1)).cpu().numpy()   # cell -> graph id

    lists: list[np.ndarray] = []
    for g in np.unique(gid_np[valid_np]):
        sel = np.flatnonzero(valid_np & (gid_np == g))           # this complex's labelled cells
        if sel.size < min_list:
            continue
        yv = y_np[sel]
        for _ in range(n_lists):
            lst = _sample_ranking_list(sel, yv, rng, list_size, min_list, gap,
                                       anchor_thresh, anchor_fallback)
            if lst is not None:
                lists.append(lst)
    if not lists:
        return pred_ddg.sum() * 0.0

    # vectorised ListMLE: pad lists to list_size, mask pad scores to -inf (no contribution).
    nL = len(lists)
    idx_mat = np.zeros((nL, list_size), dtype=np.int64)
    lens = np.empty(nL, dtype=np.int64)
    for i, arr in enumerate(lists):
        idx_mat[i, :arr.size] = arr
        lens[i] = arr.size
    dev = pred_flat.device
    idx_t = torch.as_tensor(idx_mat, device=dev)                 # [L,K]
    valid = (torch.arange(list_size, device=dev).unsqueeze(0)
             < torch.as_tensor(lens, device=dev).unsqueeze(1))   # [L,K] bool
    s = (-pred_flat[idx_t.reshape(-1)]).reshape(nL, list_size)   # [L,K] best (low ΔΔG) first
    s = s.masked_fill(~valid, float("-inf"))                     # pad -> drop from logsumexp
    # reverse-cumulative logsumexp along the list: lcse[:,i] = logsumexp(s[:,i:])
    lcse = torch.flip(torch.logcumsumexp(torch.flip(s, dims=[1]), dim=1), dims=[1])
    term = (s - lcse).masked_fill(~valid, 0.0)                   # pad terms (-inf - -inf) -> 0
    return (-term.sum(dim=1)).mean()                             # sum within list, mean over lists


def listnet_ranking_loss(pred_ddg: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                         batch_ids: torch.Tensor, *, tau_pred: float = 1.0,
                         tau_true: float = 1.0, min_list: int = 2) -> torch.Tensor:
    """FULL-list intra-complex LISTNET (top-1 Plackett-Luce) ranking loss on CONTINUOUS ΔΔG.

    For each complex, over ALL its labelled (residue, target-AA) cells AT ONCE:
        score  s = -pred_ddg / tau_pred            (lower ΔΔG = more stabilizing = ranked first)
        P_true   = softmax(-y / tau_true)          (constant label-derived "top-1" distribution)
        loss     = CE(P_true, P_pred) = -Σ_i P_true_i · log_softmax(s)_i
    i.e. push the predicted top-1 distribution over the WHOLE complex toward the label one
    (Cao et al. 2007, ListNet). Ranks EVERY mutation of a complex jointly (unlike the short
    anchored ListMLE chains in `listwise_ranking_loss`). `tau_true` sharpens/flattens the target:
    tau_true<1 concentrates mass on the strongest stabilizers (top-heavy -> enrichment), large
    tau_true matches the full ΔΔG gradation (global order / Spearman).

    Args:
      pred_ddg [N,T]: predicted ΔΔG per (node, target-AA). distribution head ->
                      expected_ddg_from_logits(logits); reg -> logits.squeeze(-1). KEEPS grad.
      y [N,T]:        continuous true ΔΔG (constant; builds the target distribution).
      mask [N,T]:     1 for labelled (rankable) cells.
      batch_ids [N]:  per-node graph id (batch['batch']) -> groups cells by complex.

    Returns the mean ListNet CE over complexes with >= min_list labelled cells, or pred_ddg.sum()*0
    (graph-connected 0) if none -- matching the masked-loss convention."""
    n, t = pred_ddg.shape
    pred_flat = pred_ddg.reshape(-1)                              # [N*T] grad-carrying
    y_flat = y.reshape(-1)
    valid = mask.reshape(-1).bool()
    if int(valid.sum()) == 0:
        return pred_ddg.sum() * 0.0
    gid = batch_ids.view(n, 1).expand(n, t).reshape(-1)          # cell -> graph id
    terms: list[torch.Tensor] = []
    for g in torch.unique(gid[valid]):
        sel = valid & (gid == g)                                 # this complex's labelled cells
        if int(sel.sum()) < min_list:
            continue
        s = -pred_flat[sel] / tau_pred                           # [m] grad-carrying scores
        with torch.no_grad():                                    # target is constant (no grad)
            p_true = torch.softmax(-y_flat[sel] / tau_true, dim=0)
        terms.append(-(p_true * torch.log_softmax(s, dim=0)).sum())
    if not terms:
        return pred_ddg.sum() * 0.0
    return torch.stack(terms).mean()                             # mean ListNet CE over complexes


def listnet_ranking_loss_per_complex(pred_ddg: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                                     batch_ids: torch.Tensor, n_graphs: int, *,
                                     tau_pred: float = 1.0, tau_true: float = 1.0,
                                     min_list: int = 2) -> torch.Tensor:
    """PER-COMPLEX ListNet CE as a grad-carrying vector [n_graphs] (0 for complexes with < min_list
    labelled cells). Same top-1 Plackett-Luce CE as `listnet_ranking_loss` but NOT averaged -> one
    scalar per complex, aligned to graph id (batch_ids value 0..n_graphs-1). This is the per-complex
    `base` L2RW reweights (metalearn already weights one unit per antibody-antigen graph, so a listwise
    ranking loss slots straight in)."""
    n, t = pred_ddg.shape
    pred_flat = pred_ddg.reshape(-1)
    y_flat = y.reshape(-1)
    valid = mask.reshape(-1).bool()
    gid = batch_ids.view(n, 1).expand(n, t).reshape(-1)
    idxs: list[int] = []
    vals: list[torch.Tensor] = []
    for g in range(n_graphs):
        sel = valid & (gid == g)
        if int(sel.sum()) < min_list:
            continue
        s = -pred_flat[sel] / tau_pred
        with torch.no_grad():
            p_true = torch.softmax(-y_flat[sel] / tau_true, dim=0)
        idxs.append(g)
        vals.append(-(p_true * torch.log_softmax(s, dim=0)).sum())
    out = pred_ddg.new_zeros(n_graphs)
    if vals:                                                     # out-of-place index_put keeps grad
        out = out.index_put((torch.as_tensor(idxs, device=pred_ddg.device),), torch.stack(vals))
    return out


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


def within_position_pair_loss(logits: torch.Tensor, y_cont: torch.Tensor, mask: torch.Tensor,
                              centers, lo: float = -4.0, hi: float = 8.0,
                              beta: float = 1.0) -> torch.Tensor:
    """WITHIN-POSITION pairwise-difference loss on the dense saturation grid (Stability-Oracle-style
    "Thermodynamic Permutations"). For each residue, match the predicted expected-ΔΔG DIFFERENCE between
    every ordered pair of MEASURED target AAs to the FoldX target difference, via Huber. Directly teaches
    the within-position 20-AA ORDERING -- exactly the quantity the avg-per-antibody-Spearman metric scores
    -- exploiting FoldX's UNIQUE dense per-position (all-20-AA) saturation (verified density lever). Every
    (a,b) AND (b,a) pair is included, so the pair set is balanced (counters FoldX's destab skew -> EF-safe).
    logits [N,T,d], y_cont/mask [N,T] (continuous ΔΔG + FoldX mask), centers len d. Scalar mean Huber over
    measured within-row pairs (0 if none)."""
    N, T, d = logits.shape
    E = expected_ddg_from_logits(logits, lo=lo, hi=hi, centers=centers)   # [N,T] predicted expected ΔΔG
    Ediff = E.unsqueeze(2) - E.unsqueeze(1)                               # [N,T,T] predicted a-b
    ydiff = y_cont.unsqueeze(2) - y_cont.unsqueeze(1)                     # [N,T,T] target a-b
    pm = mask.unsqueeze(2) * mask.unsqueeze(1)                            # [N,T,T] both measured
    eye = torch.eye(T, device=mask.device, dtype=pm.dtype)
    pm = pm * (1.0 - eye)                                                 # drop the a==b diagonal
    denom = pm.sum()
    if float(denom) < 1.0:
        return logits.sum() * 0.0
    huber = F.smooth_l1_loss(Ediff, ydiff, reduction="none", beta=beta)  # [N,T,T]
    return (huber * pm).sum() / denom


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
