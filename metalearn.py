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
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_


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

    # 5) meta-gradient w.r.t. eps -> per-sample weights.
    #    retain_graph=True so the base -> params subgraph survives the real backward.
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]   # [M] or [B]
    if getattr(cfg.train, "meta_weight_mode", "l2rw") == "softmax":
        # Softer alternative to the hard clamp: every sample keeps a (small) positive
        # weight; samples whose -grad_eps is larger (more aligned with reducing the DMS
        # val loss) get more weight, smoothly. Standardise -grad_eps so the temperature
        # is scale-invariant across steps; softmax sums to 1 like the L1-normalised clamp.
        g = -grad_eps
        g = (g - g.mean()) / (g.std() + 1e-8)
        w = torch.softmax(g / max(float(cfg.train.meta_temp), 1e-6), dim=0)
    else:
        # Ren et al. 2018 (Eq. 7-9): w = max(-grad_eps, 0) / sum (hard clamp -> ~half 0).
        w_tilde = (-grad_eps).clamp(min=0.0)
        denom = w_tilde.sum()
        w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde      # delta(.) degenerate case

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
