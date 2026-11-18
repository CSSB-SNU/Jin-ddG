"""

"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _flatten(logits, target, mask):
    if logits.dim() == 3:
        return (logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1), mask.reshape(-1))
    return logits, target, mask


def _bin_index(yv: torch.Tensor, d: int, edges) -> torch.Tensor:
    e = torch.as_tensor(edges, device=yv.device, dtype=yv.dtype)
    return torch.bucketize(yv, e[1:-1].contiguous(), right=True).clamp(0, d - 1)


def masked_distribution_ce_loss(logits: torch.Tensor, y_cont: torch.Tensor,
                                mask: torch.Tensor, edges,
                                stab_weight: float = 1.0, stab_thresh: float = -0.85,
                                reduction: str = "mean") -> torch.Tensor:
    """The masked distribution-CE loss for the ΔΔG distogram head.
    The head predicts a DISTRIBUTION over ΔΔG bins per (residue, target-AA) cell, not a class and
    not a point estimate, so the loss is a cross-entropy against the bin the measured/continuous
    ΔΔG falls into. Only cells with mask==1 (a measured ΔΔG) contribute; the rest are skipped."""
                                    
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
