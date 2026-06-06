"""Online example reweighting (Ren et al., 2018, *Learning to Reweight Examples
for Robust Deep Learning*) for the FoldX->DMS EGNN.

Plain training minimises the mean FoldX loss, treating every FoldX-labelled sample
equally. But FoldX (the training signal) is a biased/noisy proxy for the DMS
measurements we actually care about. This module implements the paper's Algorithm 1:
at every step we take a *virtual* SGD step on per-sample weights, measure the loss
on a clean validation set (here: DMS), and use the second-order (backward-on-backward)
gradient of that validation loss w.r.t. the weights to decide how much to trust each
training sample. Samples whose gradient aligns with the DMS-validation gradient are
up-weighted; those that point away are driven to zero.

Design choices (per user):
  * weight granularity = **per complex** (one weight per antibody-antigen graph in the
    batch), so the per-entry FoldX loss is averaged within each complex first.
  * validation = the **full DMS set every step** (built once by the caller).
  * class-imbalance `alpha` is applied **inside** the per-sample loss (combined with the
    learned weights), matching the existing training loss.

The virtual step uses plain SGD (`theta - meta_lr * grad`) exactly as the paper; the
real parameter update still uses the caller's AdamW optimiser.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_


class MetaWeightNet(nn.Module):
    """Shu et al. 2019 Meta-Weight-Net: an explicit weighting function V(loss; Theta),
    a 1-hidden-layer MLP (ReLU) mapping a per-sample loss scalar -> weight in (0,1)
    (sigmoid). Persistent params Theta are meta-learned on the clean validation set.
    Unlike L2RW (which re-solves per-batch weights with no function and L1-normalizes),
    MW-Net learns a reusable loss->weight curve and does NOT normalize."""

    def __init__(self, hidden: int = 100):
        super().__init__()
        self.l1 = nn.Linear(1, hidden)
        self.l2 = nn.Linear(hidden, 1)

    def forward(self, loss: torch.Tensor) -> torch.Tensor:
        # loss [M] -> weight [M] in (0,1). Loss is an input FEATURE (detached): the
        # weight acts as a coefficient on grad_w, so V depends on Theta, not on w.
        h = F.relu(self.l1(loss.detach().view(-1, 1)))
        return torch.sigmoid(self.l2(h)).view(-1)


def mwnet_step(model, wnet, b, eff_mask, val_batch, val_mask, loss_fn, opt, opt_w,
               cfg, alpha, clip: float = 5.0):
    """One Meta-Weight-Net training step (Shu et al. 2019, Algorithm 1) at per-entry
    granularity. Updates BOTH the model (opt) and the weight-net Theta (opt_w) in place.
    Returns (loss_value, w_mean, w_frac_low) or None if the batch has no labels."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    a_lr = cfg.train.meta_lr                          # virtual classifier step size alpha

    # per-entry train loss
    logits_f = model(b)
    c_f = loss_fn(logits_f, b["y"], eff_mask, gamma=gamma, alpha=alpha, reduction="none")
    if c_f.numel() == 0:
        return None

    # 1) virtual weighted classifier step: theta_hat(Theta) = w - a_lr*grad_w[mean(V(C)*C)]
    v = wnet(c_f)                                      # [M], differentiable in Theta
    l_weighted = (v * c_f).mean()
    grads = torch.autograd.grad(l_weighted, params.values(), create_graph=True,
                                allow_unused=True)
    theta_hat = {n: (p if g is None else p - a_lr * g)
                 for (n, p), g in zip(params.items(), grads)}

    # 2) clean DMS-validation loss at theta_hat -> meta-gradient on Theta (dropout off)
    was = model.training
    model.eval()
    try:
        l_meta = loss_fn(functional_call(model, theta_hat, (val_batch,)),
                         val_batch["y"], val_mask, gamma=gamma, alpha=alpha)
    finally:
        if was:
            model.train()
    gw = torch.autograd.grad(l_meta, tuple(wnet.parameters()), retain_graph=True)
    opt_w.zero_grad()
    for p, g in zip(wnet.parameters(), gw):
        p.grad = g
    opt_w.step()

    # 3) real classifier step with the UPDATED Theta (weights detached, reuse c_f graph)
    with torch.no_grad():
        w = wnet(c_f.detach())
    l_real = (w * c_f).mean()
    if not torch.isfinite(l_real):
        raise RuntimeError(f"non-finite MW-Net loss ({float(l_real)}); "
                           f"cids {b['cids'][:8]}")
    opt.zero_grad()
    l_real.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return float(l_real.detach()), float(w.mean()), float((w < 0.05).float().mean())


def entry_graph_ids(eff_mask: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
    """Graph id for each masked (residue, target-AA) loss entry, aligned with the
    order `masked_*_loss(..., reduction="none")` returns its [M] vector.

    The losses flatten [N,T] -> [N*T] (row/node-major) then select `mask==1`. We build
    the matching [N*T] graph-id vector from the per-node `batch` vector and select the
    same entries, so `ids[k]` is the complex of the k-th element of the loss vector."""
    if eff_mask.dim() == 2:
        n, t = eff_mask.shape
        valid_flat = eff_mask.reshape(-1).bool()                       # [N*T]
        gid = batch_vec.view(n, 1).expand(n, t).reshape(-1)            # [N*T]
        return gid[valid_flat]                                         # [M]
    valid = eff_mask.bool()
    return batch_vec[valid]


def _per_graph_mean(loss_vec: torch.Tensor, gid: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """Mean of per-entry losses within each graph -> [n_graphs] (0 for empty graphs).
    Out-of-place index_add keeps the second-order graph clean."""
    sums = loss_vec.new_zeros(n_graphs).index_add(0, gid, loss_vec)
    cnts = loss_vec.new_zeros(n_graphs).index_add(0, gid, torch.ones_like(loss_vec))
    return sums / cnts.clamp(min=1.0)


def reweight_step(model, b, eff_mask, val_batch, val_mask, loss_fn, opt, cfg, alpha,
                  clip: float = 5.0):
    """One meta-reweighted training step (Algorithm 1). Performs the real AdamW update
    in place and returns `(loss_value, w_mean, w_frac_zero)`, or None if the train batch
    has no labelled entries (caller should fall back to the standard step).

    Raises on non-finite reweighted loss (fail-fast, matching train.py)."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    meta_lr = cfg.train.meta_lr

    # 1) train forward + per-entry FoldX loss (alpha applied inside)
    logits_f = model(b)
    c_f = loss_fn(logits_f, b["y"], eff_mask, gamma=gamma, alpha=alpha, reduction="none")
    if c_f.numel() == 0:
        return None                                   # nothing to weight this step

    # 2) choose weighting granularity, init per-unit weights eps=0
    #    'entry'  -> one weight per masked (residue, target-AA) loss entry (vector [M]);
    #               with thousands of weights the all-zero collapse is ~impossible.
    #    'complex'-> one weight per antibody-antigen graph (per-complex mean loss [B]).
    if getattr(cfg.train, "meta_weight_unit", "complex") == "entry":
        base = c_f                                    # [M] per-entry losses
    else:
        gid = entry_graph_ids(eff_mask, b["batch"])
        base = _per_graph_mean(c_f, gid, len(b["cids"]))   # [B] per-complex mean loss
    eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
    l_f = (eps * base).sum()                          # value 0, but graph carries d/d eps

    # 3) virtual SGD step on the model params (theta_hat depends on eps).
    #    allow_unused: the LAST layer's coord_mlp only updates coordinates x, which the
    #    head never reads (output = head(h)), so those params have no path to the loss
    #    -> grad None -> keep them unchanged in theta_hat.
    grads = torch.autograd.grad(l_f, params.values(), create_graph=True,
                                allow_unused=True)
    theta_hat = {n: (p if g is None else p - meta_lr * g)
                 for (n, p), g in zip(params.items(), grads)}

    # 4) clean DMS-validation loss under the virtual params (dropout off)
    was_training = model.training
    model.eval()
    try:
        logits_v = functional_call(model, theta_hat, (val_batch,))
        l_val = loss_fn(logits_v, val_batch["y"], val_mask, gamma=gamma, alpha=alpha)
    finally:
        if was_training:
            model.train()

    # 5) meta-gradient w.r.t. eps -> non-negative, batch-normalised weights (Eq. 7-9).
    #    retain_graph=True so the base -> params subgraph survives the real backward.
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]   # [M] or [B]
    w_tilde = (-grad_eps).clamp(min=0.0)
    denom = w_tilde.sum()
    w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde          # delta(.) degenerate case

    # 6) real reweighted update with AdamW (reuse the train forward's loss graph)
    l_hat = (w.detach() * base).sum()
    if not torch.isfinite(l_hat):
        raise RuntimeError(
            f"non-finite reweighted loss ({float(l_hat)}); aborting "
            f"(cids in batch: {b['cids'][:8]})")
    opt.zero_grad()
    l_hat.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()

    w_mean = float(w.mean())
    w_frac_zero = float((w == 0).float().mean())
    return float(l_hat.detach()), w_mean, w_frac_zero
