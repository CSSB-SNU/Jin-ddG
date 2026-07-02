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


def masked_distribution_ce_loss(logits: torch.Tensor, y_cont: torch.Tensor,
                                mask: torch.Tensor, lo: float = -4.0, hi: float = 8.0,
                                gamma: float = 0.0, alpha: torch.Tensor | None = None,
                                stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                reduction: str = "mean") -> torch.Tensor:
    """ΔΔG-distribution cross-entropy (distogram-style). logits [N,T,d] are per-cell bin
    logits over the ΔΔG range [lo, hi] split into d UNIFORM bins; y_cont [N,T] is the
    CONTINUOUS target ΔΔG, binned on the fly into class indices 0..d-1 (values outside
    [lo, hi] clamp to the edge bins). Only mask==1 cells contribute.

    gamma/alpha are accepted for a drop-in signature with the other losses: alpha[d] is an
    optional per-bin weight; gamma>0 applies a focal modulator (1-p_true)^gamma. lo/hi are
    bound via functools.partial in train.py. reduction='none' returns the per-masked-entry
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
    idx = (((yv - lo) / (hi - lo)) * d).floor().long().clamp(0, d - 1)   # [M] bin index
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
                             hi: float = 8.0) -> torch.Tensor:
    """Reduce ΔΔG-distribution logits [..., d] to a scalar expected ΔΔG [...]:
    E[ΔΔG] = sum_i softmax(logits)_i * center_i, center_i = lo + (i+0.5)*(hi-lo)/d.
    Used at eval/inference to turn the predicted bin distribution into a continuous ΔΔG."""
    d = logits.shape[-1]
    width = (hi - lo) / d
    centers = lo + (torch.arange(d, device=logits.device, dtype=logits.dtype) + 0.5) * width
    p = F.softmax(logits, dim=-1)
    return (p * centers).sum(dim=-1)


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
