"""Online example reweighting (Ren et al., 2018, *Learning to Reweight Examples
for Robust Deep Learning*) for the FoldX-> SPID DMS EGNN.
"""
from __future__ import annotations

import torch
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_


def entry_graph_ids(eff_mask: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
    if eff_mask.dim() == 2:
        n, t = eff_mask.shape
        valid_flat = eff_mask.reshape(-1).bool()                       # [N*T]
        gid = batch_vec.view(n, 1).expand(n, t).reshape(-1)            # [N*T]
        return gid[valid_flat]                                         # [M]
    valid = eff_mask.bool()
    return batch_vec[valid]


def _per_graph_mean(loss_vec: torch.Tensor, gid: torch.Tensor, n_graphs: int) -> torch.Tensor:
    sums = loss_vec.new_zeros(n_graphs).index_add(0, gid, loss_vec)
    cnts = loss_vec.new_zeros(n_graphs).index_add(0, gid, torch.ones_like(loss_vec))
    return sums / cnts.clamp(min=1.0)


def reweight_step(model, b, eff_mask, val_batch, val_mask, loss_fn, opt, cfg,
                  clip: float = 5.0):
    """One meta-reweighted training step. Performs the real AdamW update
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

    # 5) meta-gradient
    #    Ren et al. 2018 (Eq. 7-9): w = max(-grad_eps, 0) / sum (hard clamp -> ~half 0).
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]   # [M] or [B]
    w_tilde = (-grad_eps).clamp(min=0.0)
    denom = w_tilde.sum()
    if float(denom) <= 0.0:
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
