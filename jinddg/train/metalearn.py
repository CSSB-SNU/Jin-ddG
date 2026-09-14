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
  * weight granularity is configurable via `cfg.train.meta_weight_unit` ({"complex","entry"}):
    "complex" = one weight per antibody-antigen graph (per-entry FoldX loss averaged within
    each complex first); "entry" = one weight per masked (residue, target-AA) cell, i.e.
    **per mutation**. The dataclass default is "complex", but every shipped metalearn config
    (and all phase-2 metalearn runs) set "entry" -- it is the effective default, because the
    Ren2018 hard clamp (step 5) zeros ~half the weights and the few-units-per-batch "complex"
    granularity can collapse to all-zero, whereas thousands of per-entry weights ~cannot.
  * validation = the **full DMS set every step** (built once by the caller).
  * class-imbalance `alpha` is applied **inside** the per-sample loss (combined with the
    learned weights), matching the existing training loss.

The virtual step uses plain SGD (`theta - meta_lr * grad`) exactly as the paper; the
real parameter update still uses the caller's AdamW optimiser.
"""
from __future__ import annotations

import torch
from collections import defaultdict
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_



class BalancedCellSampler:
    """Per-step, class-balanced re-sampling of which (node, target-AA) cells of a FIXED
    collated meta-val batch contribute to the meta loss. Used for the SKEMPI meta-val:
    the graphs (and so the forward pass) are fixed, but every step we re-draw, PER GRAPH,
    a round-robin (rarest-class-first) subset capped at `cap` cells -- so each leak-free
    complex contributes a fresh, class-balanced handful (<=cap) every step and no complex
    is dominated by one class. Forward cost is unchanged (same batch); only the loss mask
    changes.

    Precomputes per (graph, class) the flat indices (node*T + aa) into the [N, T] grid
    from the batch's full mask. sample(rng) -> float mask [N, T] on `device`."""

    def __init__(self, batch_ids: torch.Tensor, y: torch.Tensor, full_mask: torch.Tensor,
                 cap: int = 10, order=(0, 2, 1)):
        self.N, self.T = full_mask.shape
        self.cap = int(cap)
        self.order = tuple(order)                 # rarest-class-first: stab, destab, neutral
        self.device = full_mask.device
        bids = batch_ids.tolist()
        yy = y
        self.by_graph: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        nz = full_mask.bool().nonzero(as_tuple=False).tolist()    # [[node, aa], ...]
        for node, aa in nz:
            g = int(bids[node]); c = int(yy[node, aa])
            self.by_graph[g][c].append(node * self.T + aa)
        self.n_cells = len(nz)

    def sample(self, rng) -> torch.Tensor:
        chosen: list[int] = []
        for cls_cells in self.by_graph.values():
            pools = {c: list(v) for c, v in cls_cells.items()}
            for c in pools:
                rng.shuffle(pools[c])
            picked = 0
            while picked < self.cap and any(pools.get(c) for c in self.order):
                for c in self.order:
                    if pools.get(c) and picked < self.cap:
                        chosen.append(pools[c].pop()); picked += 1
        flat = torch.zeros(self.N * self.T, device=self.device)
        if chosen:
            flat[torch.tensor(chosen, device=self.device, dtype=torch.long)] = 1.0
        return flat.view(self.N, self.T)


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
                  clip: float = 5.0, val_alpha="train", aux_loss_fn=None,
                  base_fn=None, val_loss_override=None, ce_aux_fn=None, ce_ratio: float = 4.0):
    """One meta-reweighted training step (Algorithm 1). Performs the real AdamW update
    in place and returns `(loss_value, w_mean, w_frac_zero)`, or None if the train batch
    has no labelled entries (caller should fall back to the standard step).

    aux_loss_fn(logits_f, b) -> scalar: optional auxiliary term (e.g. the ListMLE ranking
    loss) added to the FINAL reweighted loss. It is NOT meta-reweighted -- it is computed
    AFTER the meta-gradient (so it never perturbs the L2RW weights) and reuses the train
    forward's output (logits_f), so it costs no extra forward pass.

    Raises on non-finite reweighted loss (fail-fast, matching train.py)."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    meta_lr = cfg.train.meta_lr
    if val_alpha == "train":            # default: meta-val uses the same class alpha as train
        val_alpha = alpha

    # 1) train forward + the per-UNIT base loss the L2RW weights multiply.
    logits_f = model(b)
    if base_fn is not None:
        # ranking (ListNet) as the sole training loss: base = per-complex ranking CE [B]. Reuses the
        # exact per-complex L2RW machinery (metalearn already weights one unit per antibody-antigen
        # graph), so no CE/Huber is computed at all.
        base = base_fn(logits_f, b, eff_mask)         # [B] per-complex loss (grad-carrying)
        if base.numel() == 0 or float(base.detach().abs().sum()) == 0.0:
            return None                               # no rankable complex this step
    else:
        c_f = loss_fn(logits_f, b["y"], eff_mask, gamma=gamma, alpha=alpha, reduction="none")
        if c_f.numel() == 0:
            return None                               # nothing to weight this step
        # 2) choose weighting granularity, init per-unit weights eps=0
        #    'entry'  -> one weight per masked (residue, target-AA) loss entry (vector [M]);
        #               with thousands of weights the all-zero collapse is ~impossible.
        #    'complex'-> one weight per antibody-antigen graph (per-complex mean loss [B]).
        if getattr(cfg.train, "meta_weight_unit", "complex") == "entry":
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
    # differentiate ONLY trainable params: under decoupled phase-2 (freeze_encoder) the frozen
    # encoder params have requires_grad=False and are NOT valid autograd.grad inputs; they stay
    # unchanged in theta_hat. With no freezing this is identical to differentiating all params.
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
        if val_loss_override is not None:             # ranking meta-val (ListNet on clean DMS)
            l_val = val_loss_override(logits_v, val_batch, val_mask)
        else:
            l_val = loss_fn(logits_v, val_batch["y"], val_mask, gamma=gamma, alpha=val_alpha)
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
        if float(denom) <= 0.0:
            # DEGENERATE: the clamp zeroed EVERY weight, i.e. no sample's gradient points toward
            # reducing the meta-val loss. Returning None routes the caller to its standard
            # mean-loss step, the same contract this function already uses for an empty batch.
            #
            # It used to fall through with w = all-zeros, which makes l_hat the aux terms alone --
            # exactly 0 when there are none -- and then still ran opt.zero_grad/backward/step. AdamW
            # applies WEIGHT DECAY on a zero gradient, so a degenerate step does not merely waste
            # time, it decays the model while learning nothing. Measured in the multi-mut port of
            # this algorithm (train_model_multi_mut.epi_reweight_step), where the aux cushion does
            # not exist: one fold hit w_frac_zero = 1.00 for all 3,914 steps of an epoch and its
            # loss read 0.0133 against 0.65-0.90 on the folds that were learning.
            #
            # NOT a fix to any shipped checkpoint. Every deployed ctx6_nogipr_leakfree single-mut run
            # was audited over 20 runs x 30 epochs: w_frac_zero stayed in 0.53-0.77 and never once
            # reached 0.99, so this branch never fired there. `meta_weight_unit=entry` is why --
            # thousands of per-cell weights make an all-zero draw ~impossible. This closes the
            # latent path, it does not change history.
            return None
        w = w_tilde / denom

    # 6) real reweighted update with AdamW (reuse the train forward's loss graph)
    l_hat = (w.detach() * base).sum()
    if ce_aux_fn is not None:                          # dynamic-ratio CE anchor (NOT reweighted):
        # rescale so value(weighted base):value(CE) = ce_ratio:1 (phase-1 4:1, but base=ListNet here).
        l_ce = ce_aux_fn(logits_f, b, eff_mask)
        w_ce = l_hat.detach() / (ce_ratio * (l_ce.detach() + 1e-8))
        l_hat = l_hat + w_ce * l_ce
    if aux_loss_fn is not None:                        # auxiliary ranking term (added, NOT reweighted)
        l_hat = l_hat + aux_loss_fn(logits_f, b)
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


