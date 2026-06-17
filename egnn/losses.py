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
                      reduction: str = "mean") -> torch.Tensor:
    """Masked Huber (smooth-L1) regression loss on the CONTINUOUS ΔΔG. pred is the
    regression head output [N,T,1] (or [N,T]); target/mask are [N,T] with target the raw
    ΔΔG. gamma/alpha are accepted for a drop-in signature with the classification losses
    but IGNORED (regression has no class weighting). reduction='none' returns the
    per-masked-entry vector [M] (for the L2RW meta reweighter); 'mean' returns the scalar."""
    p = pred.reshape(-1)
    t = target.reshape(-1).to(p.dtype)
    m = mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return p.new_zeros(0) if reduction == "none" else p.sum() * 0.0
    per = F.huber_loss(p[m], t[m], delta=delta, reduction="none")     # [M]
    return per if reduction == "none" else per.mean()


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
