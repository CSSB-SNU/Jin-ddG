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

Design choices:
  * weight granularity is `cfg.train.meta_weight_unit` ({"complex","entry"}):
    "complex" = one weight per antibody-antigen graph (per-entry FoldX loss averaged within
    each complex first); "entry" = one weight per masked (residue, target-AA) cell, i.e.
    **per mutation**. The shipped recipe is "entry", because the Ren2018 hard clamp (step 5)
    zeros ~half the weights and the few-units-per-batch "complex" granularity can collapse to
    all-zero, whereas thousands of per-entry weights ~cannot.
  * validation = the **full DMS meta set every step** (built once by the caller, with the
    held-out CV fold excluded).

The virtual step uses plain SGD (`theta - meta_lr * grad`) exactly as the paper; the
real parameter update still uses the caller's AdamW optimiser.
"""
from __future__ import annotations

import torch
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_


def entry_graph_ids(eff_mask: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
    """Graph id for each masked (residue, target-AA) loss entry, aligned with the
    order `masked_distribution_ce_loss(..., reduction="none")` returns its [M] vector.

    The loss flattens [N,T] -> [N*T] (row/node-major) then selects `mask==1`. We build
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


def reweight_step(model, b, eff_mask, val_batch, val_mask, loss_fn, opt, cfg,
                  clip: float = 5.0):
    """One meta-reweighted training step (Algorithm 1). Performs the real AdamW update
    in place and returns `(loss_value, w_mean, w_frac_zero)`, or None if the train batch
    has no labelled entries (caller should fall back to the standard step).

    Raises on non-finite reweighted loss (fail-fast, matching the trainer)."""
    params = dict(model.named_parameters())
    meta_lr = cfg.train.meta_lr

    # 1) train forward + the per-UNIT base loss the L2RW weights multiply.
    logits_f = model(b)
    c_f = loss_fn(logits_f, b["y"], eff_mask, reduction="none")
    if c_f.numel() == 0:
        return None                               # nothing to weight this step
    # 2) choose weighting granularity, init per-unit weights eps=0
    #    'entry'  -> one weight per masked (residue, target-AA) loss entry (vector [M]);
    #               with thousands of weights the all-zero collapse is ~impossible.
    #    'complex'-> one weight per antibody-antigen graph (per-complex mean loss [B]).
    if cfg.train.meta_weight_unit == "entry":
        base = c_f                                # [M] per-entry losses
    else:
        gid = entry_graph_ids(eff_mask, b["batch"])
        base = _per_graph_mean(c_f, gid, len(b["cids"]))   # [B] per-complex mean loss
    eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
    l_f = (eps * base).sum()                          # value 0, but graph carries d/d eps

    # 3) virtual SGD step on the model params (theta_hat depends on eps).
    #    allow_unused: the LAST layer's coord_mlp only updates coordinates x, which the
    #    head never reads (output = head(h)), so those params have no path to the loss
    #    -> grad None -> keep them unchanged in theta_hat.
    tr_names = [n for n, p in params.items() if p.requires_grad]
    grads = torch.autograd.grad(l_f, [params[n] for n in tr_names], create_graph=True,
                                allow_unused=True)
    gmap = dict(zip(tr_names, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}

    # 4) clean DMS-validation loss under the virtual params (dropout off)
    was_training = model.training
    model.eval()
    try:
        logits_v = functional_call(model, theta_hat, (val_batch,))
        l_val = loss_fn(logits_v, val_batch["y"], val_mask)
    finally:
        if was_training:
            model.train()

    # 5) meta-gradient w.r.t. eps -> per-sample weights.
    #    retain_graph=True so the base -> params subgraph survives the real backward.
    #    Ren et al. 2018 (Eq. 7-9): w = max(-grad_eps, 0) / sum (hard clamp -> ~half 0).
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]   # [M] or [B]
    w_tilde = (-grad_eps).clamp(min=0.0)
    denom = w_tilde.sum()
    if float(denom) <= 0.0:
        # DEGENERATE: the clamp zeroed EVERY weight, i.e. no sample's gradient points toward
        # reducing the meta-val loss. Returning None routes the caller to its standard
        # mean-loss step, the same contract this function already uses for an empty batch.
        #
        # It used to fall through with w = all-zeros, which makes l_hat exactly 0, and then
        # still ran opt.zero_grad/backward/step. AdamW applies WEIGHT DECAY on a zero gradient,
        # so a degenerate step does not merely waste time, it decays the model while learning
        # nothing. Measured in a port of this algorithm to the multi-mutation head: one fold hit
        # w_frac_zero = 1.00 for all 3,914 steps of an epoch and its loss read 0.0133 against
        # 0.65-0.90 on the folds that were learning.
        #
        # NOT a fix to any shipped checkpoint. Every deployed single-mut run was audited over
        # 20 runs x 30 epochs: w_frac_zero stayed in 0.53-0.77 and never once reached 0.99, so
        # this branch never fired there. `meta_weight_unit=entry` is why -- thousands of
        # per-cell weights make an all-zero draw ~impossible. This closes the latent path, it
        # does not change history.
        return None
    w = w_tilde / denom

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
