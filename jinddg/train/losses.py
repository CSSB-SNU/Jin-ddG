"""The masked distribution-CE loss for the ΔΔG distogram head.

The head predicts a DISTRIBUTION over ΔΔG bins per (residue, target-AA) cell, not a class and
not a point estimate, so the loss is a cross-entropy against the bin the measured/continuous
ΔΔG falls into. Only cells with mask==1 (a measured ΔΔG) contribute; the rest are skipped.

`masked_distribution_ce_loss` is the whole training objective of every shipped checkpoint: there
is no auxiliary term and no second loss to configure.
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


def _bin_index(yv: torch.Tensor, d: int, edges) -> torch.Tensor:
    """Continuous ΔΔG -> bin index 0..d-1 by torch.bucketize on the d+1 edge tensor
    (left-closed [e_k, e_{k+1}); values below edges[0] -> bin 0, at/above edges[-1] -> bin d-1,
    i.e. the two outer bins are open). 0 sits exactly on an interior edge in every shipped
    scheme, so y<0 and y>=0 never share a bin."""
    e = torch.as_tensor(edges, device=yv.device, dtype=yv.dtype)
    return torch.bucketize(yv, e[1:-1].contiguous(), right=True).clamp(0, d - 1)


def masked_distribution_ce_loss(logits: torch.Tensor, y_cont: torch.Tensor,
                                mask: torch.Tensor, edges,
                                stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                reduction: str = "mean") -> torch.Tensor:
    """ΔΔG-distribution cross-entropy (distogram-style). logits [N,T,d] are per-cell bin
    logits; y_cont [N,T] is the CONTINUOUS target ΔΔG, binned on the fly into class indices
    0..d-1 (values outside the range clamp to the edge bins). Only mask==1 cells contribute.

    `edges` is the d+1 edge list of the active bin scheme; it is bound via functools.partial
    by the trainer. stab_weight>1 flatly upweights cells with ΔΔG < stab_thresh.
    reduction='none' returns the per-masked-entry vector [M] (for the L2RW meta reweighter);
    'mean' returns the scalar mean."""
    logits, y_cont, mask = _flatten(logits, y_cont, mask)
    valid = mask.bool()
    if valid.sum() == 0:
        if reduction == "none":
            return logits.new_zeros(0)
        return logits.sum() * 0.0
    lv = logits[valid]                                          # [M,d]
    d = lv.shape[-1]
    yv = y_cont[valid].to(lv.dtype)                             # [M] continuous ΔΔG
    idx = _bin_index(yv, d, edges)                              # [M] bin index
    logp = F.log_softmax(lv, dim=-1)                            # [M,d]
    logpt = logp.gather(1, idx.unsqueeze(1)).squeeze(1)         # [M]
    loss = -logpt
    if stab_weight != 1.0:                       # flat upweight: cells with ΔΔG < stab_thresh
        loss = loss * torch.where(yv < stab_thresh, yv.new_tensor(stab_weight), yv.new_tensor(1.0))
    return loss if reduction == "none" else loss.mean()
