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
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from torch.func import functional_call
from torch.nn.utils import clip_grad_norm_

from jinddg.egnn.losses import (soft_bin_target, masked_distribution_ce_target, sharpen,
                         scatter_valid_to_dense)
from jinddg import config as C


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


class StabBalancedSampler:
    """Per-step meta-val mask that counters the validation imbalance by SUBSAMPLING the
    majority, PER COMPLEX. For each graph: keep ALL stabilizer cells (class `stab_cls`,
    ΔΔG<0) and draw a FRESH random EQUAL-COUNT subset of the other class (`other_cls`,
    ΔΔG>=0) every step -> a 1:1 stab:destab meta target per complex, re-sampled each step.

    Unlike loss-weighting (meta_val_alpha), this changes WHICH cells enter the meta loss,
    so the L2RW reweighting signal sees equal stabilizer/destabilizer mass without any
    per-class weight. Graphs with 0 stabilizer cells contribute nothing. Forward cost is
    unchanged (same fixed batch); only the loss mask changes. sample(rng)->mask[N,T]."""

    def __init__(self, batch_ids: torch.Tensor, y: torch.Tensor, full_mask: torch.Tensor,
                 stab_cls: int = 0, other_cls: int = 1):
        self.N, self.T = full_mask.shape
        self.device = full_mask.device
        self.stab_cls, self.other_cls = int(stab_cls), int(other_cls)
        bids = batch_ids.tolist()
        self.stab_by_graph: dict[int, list[int]] = defaultdict(list)
        self.other_by_graph: dict[int, list[int]] = defaultdict(list)
        for node, aa in full_mask.bool().nonzero(as_tuple=False).tolist():
            g = int(bids[node]); c = int(y[node, aa]); flat = node * self.T + aa
            if c == self.stab_cls:
                self.stab_by_graph[g].append(flat)
            elif c == self.other_cls:
                self.other_by_graph[g].append(flat)
        self.n_stab = sum(len(v) for v in self.stab_by_graph.values())
        self.n_graphs_with_stab = len(self.stab_by_graph)

    def sample(self, rng) -> torch.Tensor:
        chosen: list[int] = []
        for g, stab_cells in self.stab_by_graph.items():
            chosen.extend(stab_cells)                          # ALL stabilizer cells
            others = self.other_by_graph.get(g, [])
            k = min(len(stab_cells), len(others))              # equal count (1:1)
            if k > 0:
                pick = rng.choice(len(others), size=k, replace=False)
                chosen.extend(others[int(i)] for i in pick)
        flat = torch.zeros(self.N * self.T, device=self.device)
        if chosen:
            flat[torch.tensor(chosen, device=self.device, dtype=torch.long)] = 1.0
        return flat.view(self.N, self.T)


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
               cfg, alpha, clip: float = 5.0, aux_loss_fn=None):
    """One Meta-Weight-Net training step (Shu et al. 2019, Algorithm 1) at per-entry
    granularity. Updates BOTH the model (opt) and the weight-net Theta (opt_w) in place.
    Returns (loss_value, w_mean, w_frac_low) or None if the batch has no labels.

    aux_loss_fn(logits_f, b) -> scalar: optional auxiliary term added to the final real
    loss (computed after the Theta update, so it does not affect the weight-net), reusing
    the train forward output (logits_f)."""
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
    if aux_loss_fn is not None:                        # auxiliary ranking term (added, not weighted)
        l_real = l_real + aux_loss_fn(logits_f, b)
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
        w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde      # delta(.) degenerate case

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


def joint_reweight_step(model, b, single_eff_mask, val, val_single_mask, single_loss_fn,
                        double_ce_fn, opt, cfg, alpha, lam_multi: float, aux_fn=None,
                        clip: float = 5.0, val_alpha="train"):
    """FULL-JOINT L2RW step for the DoubleMutModel (egnn/double_mut.py): one meta-reweighting
    step whose per-cell weights span BOTH the FoldX single-mut cells AND the FoldX double-mut
    pair-cells, so the virtual (meta) step moves and reweights the EGNN backbone, single head,
    AND pair head together -- gradient flows to all three tracks in both the lookahead and the
    real update (no freezing).

    Contract (train batch `b` and meta-val batch `val` share layout):
      * model(batch) -> (single_logits [Ntot,20,d], multi_cell_logits [P,d] | None), where the
        pair track is driven by batch['pair_idx_i'/'pair_idx_j'/'pair_aa_i'/'pair_aa_j'].
      * single_loss_fn(logits, y, mask, gamma, alpha, reduction) -> per-cell CE (nu15 distogram).
      * double_ce_fn(multi_logits, batch) -> per-PAIR CE [P] (uses batch['pair_ddg'] target).
      * aux_fn(single_logits, multi_logits, b) -> scalar: stab-rank aux (single + λ·double), added
        to the real loss AFTER the meta step (NOT reweighted), exactly like reweight_step's aux.

    base (the vector L2RW weights multiply) = concat(single per-cell CE [Ms], lam_multi * double
    per-pair CE [Md]). meta-val loss = DMS single CE + lam_multi * DMS double CE under theta_hat.
    Returns (loss, w_mean, w_frac_zero, n_single, n_double) or None if the batch has nothing."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    meta_lr = cfg.train.meta_lr
    if val_alpha == "train":
        val_alpha = alpha

    # 1) train forward + combined per-unit base loss (single cells (+) double pair-cells)
    single_f, multi_f, _ = model(b)
    c_single = single_loss_fn(single_f, b["y"], single_eff_mask, gamma=gamma, alpha=alpha,
                              reduction="none")                              # [Ms]
    parts = [c_single] if c_single.numel() else []
    n_single = int(c_single.numel())
    n_double = 0
    if multi_f is not None and multi_f.shape[0] > 0:
        c_double = double_ce_fn(multi_f, b)                                  # [Md] per-pair CE
        n_double = int(c_double.numel())
        if n_double:
            parts.append(lam_multi * c_double)
    if not parts:
        return None
    base = torch.cat(parts, dim=0)                                          # [Ms + Md]
    eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
    l_f = (eps * base).sum()                                                # value 0, carries d/d eps

    # 2) virtual SGD step over ALL trainable params (EGNN + single head + pair head)
    tr_names = [n for n, p in params.items() if p.requires_grad]
    grads = torch.autograd.grad(l_f, [params[n] for n in tr_names], create_graph=True,
                                allow_unused=True)
    gmap = dict(zip(tr_names, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}

    # 3) clean DMS meta-val (single (+) double) under the virtual params (dropout off)
    was_training = model.training
    model.eval()
    try:
        single_v, multi_v, _ = functional_call(model, theta_hat, (val,))
        l_val = single_loss_fn(single_v, val["y"], val_single_mask, gamma=gamma, alpha=val_alpha)
        if multi_v is not None and multi_v.shape[0] > 0:
            l_val = l_val + lam_multi * double_ce_fn(multi_v, val).mean()
    finally:
        if was_training:
            model.train()

    # 4) meta-gradient w.r.t. eps -> per-unit weights (Ren2018 clamp+L1, or softmax mode)
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]        # [Ms+Md]
    if getattr(cfg.train, "meta_weight_mode", "l2rw") == "softmax":
        g = -grad_eps
        g = (g - g.mean()) / (g.std() + 1e-8)
        w = torch.softmax(g / max(float(cfg.train.meta_temp), 1e-6), dim=0)
    else:
        w_tilde = (-grad_eps).clamp(min=0.0)
        denom = w_tilde.sum()
        w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde

    # 5) real reweighted update (reuse the train forward graph) + aux stab-rank (NOT reweighted)
    l_hat = (w.detach() * base).sum()
    if aux_fn is not None:
        l_hat = l_hat + aux_fn(single_f, multi_f, b)
    if not torch.isfinite(l_hat):
        raise RuntimeError(f"non-finite joint reweighted loss ({float(l_hat)}); "
                           f"cids {b['cids'][:8]}")
    opt.zero_grad()
    l_hat.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return (float(l_hat.detach()), float(w.mean()), float((w == 0).float().mean()),
            n_single, n_double)


def joint_multi_reweight_step(model, b, single_eff_mask, val, val_single_mask, single_loss_fn,
                              double_ce_fn, multi_ce_fn, opt, cfg, alpha, lam_double, lam_multi,
                              aux_fn=None, clip: float = 5.0, val_alpha="train"):
    """FULL-JOINT L2RW for the DoubleMutModel EXTENDED with the composed TRIPLE/MULTI path. The
    per-example weights span single cells + double pair-cells + composed multi-mut combos, so the
    virtual (meta) step reweights and moves EGNN + single + pair heads together. base = FoldX
    (single CE, lam_double·double CE, lam_multi·composed-multi CE); meta-val = DMS (single CE +
    lam_double·double CE + lam_multi·composed-multi CE) under theta_hat. aux (stab-rank single +
    double + multi) is added to the real loss AFTER the meta step (NOT reweighted).

      base multi CE = multi_ce_fn(combo_logits, b)  (per-combo CE on combo_ddg, dnu15 edges)
      model(b) -> (single_logits, multi_cell_logits|None, multi_composed_logits|None)

    Returns (loss, w_mean, w_frac_zero, n_single, n_double, n_multi) or None if nothing to train."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    meta_lr = cfg.train.meta_lr
    if val_alpha == "train":
        val_alpha = alpha

    # 1) train forward + combined per-unit base loss (single (+) double (+) composed-multi)
    single_f, multi_f, combo_f = model(b)
    c_single = single_loss_fn(single_f, b["y"], single_eff_mask, gamma=gamma, alpha=alpha,
                              reduction="none")                              # [Ms]
    parts = [c_single] if c_single.numel() else []
    n_single = int(c_single.numel()); n_double = n_multi = 0
    if multi_f is not None and multi_f.shape[0] > 0:
        c_double = double_ce_fn(multi_f, b)                                  # [Md]
        n_double = int(c_double.numel())
        if n_double:
            parts.append(lam_double * c_double)
    if combo_f is not None and combo_f.shape[0] > 0:
        c_multi = multi_ce_fn(combo_f, b)                                    # [Mt] per-combo composed CE
        n_multi = int(c_multi.numel())
        if n_multi:
            parts.append(lam_multi * c_multi)
    if not parts:
        return None
    base = torch.cat(parts, dim=0)                                          # [Ms + Md + Mt]
    eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
    l_f = (eps * base).sum()

    # 2) virtual SGD step over ALL trainable params
    tr_names = [n for n, p in params.items() if p.requires_grad]
    grads = torch.autograd.grad(l_f, [params[n] for n in tr_names], create_graph=True,
                                allow_unused=True)
    gmap = dict(zip(tr_names, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}

    # 3) clean DMS meta-val (single (+) double (+) composed-multi) under the virtual params
    was_training = model.training
    model.eval()
    try:
        single_v, multi_v, combo_v = functional_call(model, theta_hat, (val,))
        l_val = single_loss_fn(single_v, val["y"], val_single_mask, gamma=gamma, alpha=val_alpha)
        if multi_v is not None and multi_v.shape[0] > 0:
            l_val = l_val + lam_double * double_ce_fn(multi_v, val).mean()
        if combo_v is not None and combo_v.shape[0] > 0:
            l_val = l_val + lam_multi * multi_ce_fn(combo_v, val).mean()
    finally:
        if was_training:
            model.train()

    # 4) meta-gradient w.r.t. eps -> per-unit weights
    grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]        # [Ms+Md+Mt]
    if getattr(cfg.train, "meta_weight_mode", "l2rw") == "softmax":
        g = -grad_eps
        g = (g - g.mean()) / (g.std() + 1e-8)
        w = torch.softmax(g / max(float(cfg.train.meta_temp), 1e-6), dim=0)
    else:
        w_tilde = (-grad_eps).clamp(min=0.0)
        denom = w_tilde.sum()
        w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde

    # 5) real reweighted update + aux stab-rank (single + double + multi; NOT reweighted)
    l_hat = (w.detach() * base).sum()
    if aux_fn is not None:
        l_hat = l_hat + aux_fn(single_f, multi_f, combo_f, b)
    if not torch.isfinite(l_hat):
        raise RuntimeError(f"non-finite joint-multi reweighted loss ({float(l_hat)}); "
                           f"cids {b['cids'][:8]}")
    opt.zero_grad()
    l_hat.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return (float(l_hat.detach()), float(w.mean()), float((w == 0).float().mean()),
            n_single, n_double, n_multi)


def pair_reweight_step(model, b, val, double_ce_fn, opt, cfg, aux_fn=None, clip: float = 5.0):
    """DOUBLE-ONLY L2RW step for the DoubleMutModel when the default (EGNN backbone + single head)
    is FROZEN and ONLY the pair (epistasis) head trains. All single-side losses are OFF: the base
    the L2RW weights multiply is just the per-pair FoldX double CE, and the meta-val is DMS double
    CE (single CE + single stab-rank are not computed at all). The virtual step differentiates only
    the trainable pair params (the frozen backbone/single stay fixed in theta_hat), so this reweights
    WHICH FoldX double cells to trust by their DMS-double meta-val alignment.

    Contract: model(batch) -> (single_logits, multi_cell_logits [P,d] | None); double_ce_fn(multi,
    batch) -> per-pair CE [P]; aux_fn(multi_logits, b) -> scalar double stab-rank aux, added to the
    real loss AFTER the meta step (NOT reweighted). If the meta-val batch has no double pairs the
    reweighting degenerates to a uniform mean double CE (+aux).
    Returns (loss, w_mean, w_frac_zero, n_double) or None if the train batch has no double pairs."""
    params = dict(model.named_parameters())
    meta_lr = cfg.train.meta_lr

    # 1) train forward -> per-pair double CE base (single head output ignored)
    _, multi_f, _ = model(b)
    if multi_f is None or multi_f.shape[0] == 0:
        return None
    base = double_ce_fn(multi_f, b)                                        # [Md] per-pair CE
    if base.numel() == 0:
        return None
    n_double = int(base.numel())

    has_meta = ("pair_idx_i" in val and val["pair_idx_i"].numel() > 0)
    if has_meta:
        eps = torch.zeros(base.numel(), device=base.device, requires_grad=True)
        l_f = (eps * base).sum()                                           # value 0, carries d/d eps
        # 2) virtual SGD step over trainable (pair) params only; frozen params unchanged in theta_hat
        tr_names = [n for n, p in params.items() if p.requires_grad]
        grads = torch.autograd.grad(l_f, [params[n] for n in tr_names], create_graph=True,
                                    allow_unused=True)
        gmap = dict(zip(tr_names, grads))
        theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                     for n, p in params.items()}
        # 3) clean DMS double meta-val under the virtual params (dropout off)
        was_training = model.training
        model.eval()
        try:
            _, multi_v, _ = functional_call(model, theta_hat, (val,))
            l_val = double_ce_fn(multi_v, val).mean()
        finally:
            if was_training:
                model.train()
        # 4) meta-gradient w.r.t. eps -> per-pair weights (Ren2018 clamp+L1, or softmax mode)
        grad_eps = torch.autograd.grad(l_val, eps, retain_graph=True)[0]    # [Md]
        if getattr(cfg.train, "meta_weight_mode", "l2rw") == "softmax":
            g = -grad_eps
            g = (g - g.mean()) / (g.std() + 1e-8)
            w = torch.softmax(g / max(float(cfg.train.meta_temp), 1e-6), dim=0)
        else:
            w_tilde = (-grad_eps).clamp(min=0.0)
            denom = w_tilde.sum()
            w = (w_tilde / denom) if float(denom) > 0.0 else w_tilde
    else:
        w = torch.full_like(base, 1.0 / base.numel())                      # no double meta-val -> uniform

    # 5) real reweighted update (reuse the train forward graph) + double stab-rank aux (NOT reweighted)
    l_hat = (w.detach() * base).sum()
    if aux_fn is not None:
        l_hat = l_hat + aux_fn(multi_f, b)
    if not torch.isfinite(l_hat):
        raise RuntimeError(f"non-finite pair reweighted loss ({float(l_hat)}); cids {b['cids'][:8]}")
    opt.zero_grad()
    l_hat.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return (float(l_hat.detach()), float(w.mean()), float((w == 0).float().mean()), n_double)


# ============================================================================================
# IEG (Zhang et al. CVPR 2020, "Distilling Effective Supervision from Severe Label Noise")
# ============================================================================================
def ieg_augment_batch(b: dict, sigma: float) -> dict:
    """Return a shallow copy of the batch with CA coordinates (`pos`) Gaussian-jittered by `sigma`
    (Angstrom). Everything else (edge_index, edge_attr, if_bound/if_unbound, aa_idx, side, ...) is
    shared unchanged -- the EGNN recomputes per-edge dist2 from `pos` each forward, so jittering pos
    alone perturbs the messages (a stochastic augmentation) WITHOUT rebuilding the graph or re-running
    the MPNN inverse-folding features. sigma<=0 returns the batch unchanged (no-op)."""
    if sigma <= 0.0:
        return b
    aug = dict(b)
    aug["pos"] = b["pos"] + sigma * torch.randn_like(b["pos"])
    return aug


def _cell_unit_ids(unit: str, eff_mask: torch.Tensor, batch_vec: torch.Tensor):
    """Per-valid-cell unit id [M] and unit count U, for granularity {entry, node, complex}, in the
    SAME flattened valid order as entry_graph_ids / the masked losses. "entry" = one unit per
    (residue,target-AA) cell; "node" = per residue; "complex" = per antibody-antigen graph."""
    if unit == "complex":
        return entry_graph_ids(eff_mask, batch_vec), int(batch_vec.max().item()) + 1
    if eff_mask.dim() == 2:
        n, t = eff_mask.shape
        valid = eff_mask.reshape(-1).bool()
        if unit == "node":
            nid = torch.arange(n, device=eff_mask.device).view(n, 1).expand(n, t).reshape(-1)[valid]
            return nid, n
        m = int(valid.sum().item())                                     # entry
        return torch.arange(m, device=eff_mask.device), m
    valid = eff_mask.bool()                                             # 1-D mask fallback
    if unit == "node":
        return torch.arange(eff_mask.numel(), device=eff_mask.device)[valid], eff_mask.numel()
    m = int(valid.sum().item())
    return torch.arange(m, device=eff_mask.device), m


def _ieg_head_logits(model, h):
    """Apply the model head to node embeddings h -> [N, n_targets, n_classes], matching the standard
    (non pool_readout) EGNN.forward path. Used by v2 manifold mixup, which mixes h then re-heads."""
    lg = model.head(h).view(-1, model.n_targets, model.n_classes)
    if getattr(model, "lws", False):
        lg = lg * model.lws_scale
    return lg


def ieg_step(model, b, eff_mask, val_batch, val_mask, loss_fn, opt, cfg, alpha,
             clip: float = 5.0, val_alpha="train", mixup_probe=None):
    """One IEG training step on the DISTRIBUTION head: meta re-WEIGHT (omega) + meta re-LABEL
    (lambda) with augmentation-consistency pseudo-labels. Generalises reweight_step by adding a
    second meta-variable lambda that, per unit, chooses between the original (4-mix) soft-bin label
    and the model's own augmentation-averaged pseudo-label g(x) -- so noisy cells are RE-LABELED
    (kept, corrected toward the clean DMS+SKEMPI probe) instead of only zero-weighted.

    Performs the real AdamW update in place; returns (loss_value, w_mean, lambda_keep_frac) or None
    if the train batch has no labelled cells. Requires label_mode=distribution (distribution_ce loss,
    so `loss_fn` and `model` output per-cell bin logits [N,T,d]). Raises on non-finite loss.

    Key correctness note vs reweight_step's eps=0 trick: omega is initialised to 1/U_w (NONZERO) so
    the virtual update depends on lambda (via the mixed label) and lambda gets a meta-gradient; with
    omega==0 the lookahead update would be 0 and d L_p / d lambda would vanish."""
    params = dict(model.named_parameters())
    gamma = cfg.train.gamma
    meta_lr = cfg.train.meta_lr
    lo, hi = float(cfg.data.dist_lo), float(cfg.data.dist_hi)
    # non-uniform bin scheme: the IEG soft-bin re-label targets must live on the SAME bins the head
    # predicts over (else uniform soft-bin mismatches the nu24/nu15 head). None -> uniform (unchanged).
    _edges, _centers = C.dist_bins(cfg.data.bin_scheme, lo, hi, int(cfg.model.n_classes))
    sbt_cen = _centers if _edges is not None else None
    lam0 = float(cfg.train.ieg_lambda_init)
    if val_alpha == "train":
        val_alpha = alpha

    mixup_on = bool(cfg.train.ieg_use_mixup)
    if mixup_on and getattr(model, "pool_readout", None):
        raise ValueError("IEG manifold mixup is not supported with model.pool_readout")

    valid_flat = eff_mask.reshape(-1).bool()
    if int(valid_flat.sum()) == 0:
        return None                                                     # nothing labelled this step

    # 0) forwards: clean (grad) + K augmentation views (grad kept for KL). softmax over d bins.
    #    When mixup is on, split encode/head so the node embeddings h_t can be re-used for manifold mixup.
    if mixup_on:
        h_t = model.encode(b)                                           # [Nt, dim]
        logits_f = _ieg_head_logits(model, h_t)                         # == model(b) (standard head path)
    else:
        h_t = None
        logits_f = model(b)                                             # [N,T,d]
    d = logits_f.shape[-1]
    n_aug = int(cfg.train.ieg_n_aug)
    aug_logits = [model(ieg_augment_batch(b, float(cfg.train.ieg_aug_coord_sigma)))
                  for _ in range(n_aug)]

    def _valid_probs(lg):
        return F.softmax(lg.reshape(-1, d)[valid_flat], dim=-1)         # [M,d] valid-cell softmax
    p_clean = _valid_probs(logits_f)                                    # [M,d] (grad; also KL ref)
    p_views = [p_clean] + [_valid_probs(a) for a in aug_logits]
    g = sharpen(torch.stack(p_views, 0).mean(0), float(cfg.train.ieg_temp)).detach()   # [M,d] g(x)
    y_dist = soft_bin_target(b["y"], eff_mask, lo, hi, d, centers=sbt_cen).detach()       # [M,d] label

    # 1) meta variables: omega0 = 1/U_w (NONZERO), lambda0 (lean to original label). Build mixed
    #    label P(lambda) and its per-cell CE, then the per-omega-unit mean -> lookahead loss.
    w_uid, U_w = _cell_unit_ids(cfg.train.meta_weight_unit, eff_mask, b["batch"])
    l_uid, U_l = _cell_unit_ids(cfg.train.ieg_relabel_unit, eff_mask, b["batch"])
    w = torch.full((U_w,), 1.0 / U_w, device=logits_f.device, requires_grad=True)
    lam = torch.full((U_l,), lam0, device=logits_f.device, requires_grad=True)
    lam_cell = lam[l_uid].unsqueeze(1)                                  # [M,1]
    P = lam_cell * y_dist + (1.0 - lam_cell) * g                        # mixed label P(lambda) [M,d]
    c = masked_distribution_ce_target(logits_f, P, eff_mask, reduction="none")   # [M] per-cell CE
    base_w = _per_graph_mean(c, w_uid, U_w)                             # [U_w] per-omega-unit mean CE
    lookahead = (w * base_w).sum()                                      # depends on BOTH omega & lambda

    # 2) virtual SGD step on trainable params (create_graph for the second-order term)
    tr_names = [n for n, p in params.items() if p.requires_grad]
    grads = torch.autograd.grad(lookahead, [params[n] for n in tr_names],
                                create_graph=True, allow_unused=True)
    gmap = dict(zip(tr_names, grads))
    theta_hat = {n: (p - meta_lr * gmap[n] if gmap.get(n) is not None else p)
                 for n, p in params.items()}

    # 3) clean probe loss (DMS+SKEMPI) under the virtual params (dropout off)
    was_training = model.training
    model.eval()
    try:
        logits_v = functional_call(model, theta_hat, (val_batch,))
        l_val = loss_fn(logits_v, val_batch["y"], val_mask, gamma=gamma, alpha=val_alpha)
    finally:
        if was_training:
            model.train()

    # 4) meta-gradients -> omega* (re-weight) and lambda* (re-label; rectified sign -> binary)
    g_w, g_lam = torch.autograd.grad(l_val, [w, lam], retain_graph=True)
    if getattr(cfg.train, "meta_weight_mode", "l2rw") == "softmax":
        gg = -g_w
        gg = (gg - gg.mean()) / (gg.std() + 1e-8)
        w_star = torch.softmax(gg / max(float(cfg.train.meta_temp), 1e-6), dim=0)
    else:                                                              # Ren2018: clamp(omega0 - grad)+L1
        w_tilde = (1.0 / U_w - g_w).clamp(min=0.0)
        denom = w_tilde.sum()
        w_star = (w_tilde / denom) if float(denom) > 0.0 else w_tilde
    lam_star = (-g_lam > 0).float()                                    # [U_l] 1=keep original, 0=relabel

    # 5) supervised losses on the REAL params (reuse logits_f; all targets/weights detached).
    #    L_lam*: uniform weight omega0 with the CORRECTED label y*  (eq.8 first term).
    #    L_w*:   meta weight omega* with the lambda0-mixed label P0  (eq.8 second term).
    lam_star_cell = lam_star[l_uid].unsqueeze(1).detach()              # [M,1] binary
    y_star = (lam_star_cell * y_dist + (1.0 - lam_star_cell) * g).detach()          # [M,d]
    P0 = (lam0 * y_dist + (1.0 - lam0) * g).detach()                                # [M,d]
    c_lam = masked_distribution_ce_target(logits_f, y_star, eff_mask, reduction="none")   # [M]
    c_w = masked_distribution_ce_target(logits_f, P0, eff_mask, reduction="none")         # [M]
    base_lam = _per_graph_mean(c_lam, w_uid, U_w)                       # [U_w]
    base_0 = _per_graph_mean(c_w, w_uid, U_w)                           # [U_w]
    L_lam = base_lam.mean()                                             # omega0=1/U_w uniform -> mean
    L_w = (w_star.detach() * base_0).sum()                             # omega* sums to 1 -> weighted mean
    net = 0.5 * (L_lam + L_w)

    # 6) KL augmentation-consistency (eq.4): KL(stopgrad p_clean || p_aug), mean over aug views
    kl = logits_f.new_zeros(())
    k_cons = float(cfg.train.ieg_consistency_weight)
    if aug_logits and k_cons > 0.0:
        p_ref = p_clean.detach()                                       # [M,d]
        logp_ref = p_ref.clamp_min(1e-8).log()
        for a in aug_logits:
            logp_a = F.log_softmax(a.reshape(-1, d)[valid_flat], dim=-1)
            kl = kl + (p_ref * (logp_ref - logp_a)).sum(-1).mean()
        kl = kl / len(aug_logits)
    loss = net + k_cons * kl

    # 7) v2 (eq.9) protein-safe MANIFOLD mixup: interpolate node embeddings h (NOT raw coords/seq), pooled
    #    probe(clean)+train, convex-combo-of-losses CE. Train nodes carry the RE-LABELED target y*; probe
    #    nodes carry the real-ΔΔG soft-bin target. All targets detached (grad flows via head(H_mix)->encode).
    if mixup_on:
        Y = scatter_valid_to_dense(y_star, eff_mask, d)                 # [Nt,T,d] re-labeled train target
        H, M = h_t, eff_mask
        if mixup_probe is not None and int(cfg.train.ieg_mixup_probe_k) > 0:
            b_p, mask_p = mixup_probe
            h_p = model.encode(b_p)                                     # [Np, dim]
            yp = soft_bin_target(b_p["y"], mask_p, lo, hi, d, centers=sbt_cen).detach()  # [Mp,d] real-ΔΔG soft-bin
            Y = torch.cat([Y, scatter_valid_to_dense(yp, mask_p, d)], 0)
            H = torch.cat([h_t, h_p], 0)
            M = torch.cat([eff_mask, mask_p], 0)
        a_mix = max(float(cfg.train.ieg_mixup_alpha), 1e-3)
        lam_mix = float(torch.distributions.Beta(torch.tensor(a_mix), torch.tensor(a_mix)).sample())
        perm = torch.randperm(H.shape[0], device=H.device)
        logits_mix = _ieg_head_logits(model, lam_mix * H + (1.0 - lam_mix) * H[perm])   # [N,T,d]
        mb = M.reshape(-1).bool()
        mpb = M[perm].reshape(-1).bool()
        l_mix = (lam_mix * masked_distribution_ce_target(logits_mix, Y.reshape(-1, d)[mb], M)
                 + (1.0 - lam_mix) * masked_distribution_ce_target(
                     logits_mix, Y[perm].reshape(-1, d)[mpb], M[perm]))
        loss = loss + float(cfg.train.ieg_mixup_weight) * l_mix

    if not torch.isfinite(loss):
        raise RuntimeError(
            f"non-finite IEG loss ({float(loss)}); aborting (cids in batch: {b['cids'][:8]})")
    opt.zero_grad()
    loss.backward()
    clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return float(loss.detach()), float(w_star.mean()), float(lam_star.mean())
