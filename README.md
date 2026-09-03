# Jin-ddG

## Introduction

Jin-ddG predicts the change in antibody–antigen binding free energy (**ΔΔG**) caused by mutating
the antibody. Given one complex structure it scores every substitution at every interface residue
in a single forward pass — a full saturation scan — and it scores whole multi-mutation variants.

Each cell is predicted as a **distribution** over ΔΔG (15 bins, with a hard edge at zero) rather
than a point estimate, which gives two read-outs from the same prediction: the mean `E[ΔΔG]` for
ranking substitutions, and the tail mass `P[ΔΔG < T]` for picking stabilizers, which a mean over a
skewed distribution washes out. For a variant, the per-mutation distributions are **convolved**
with a learned pairwise residual ε, so the prediction is the distribution of the sum rather than a
sum of point estimates.

The model is an EGNN over the interface residue graph, with ProteinMPNN inverse-folding logits
(bound and unbound) as node features. It is trained by distillation on FoldX ΔΔG over SAbDab
complexes and meta-learned against experimental deep mutational scanning (DMS), then evaluated on
DMS over 21 antibodies under an antigen-clustered 5-fold split that never lets an antibody's
antigen be seen in training.

## Getting started

1. Clone this repo. The Pairformer blocks are a submodule, so clone recursively:

```bash
git clone --recurse-submodules https://github.com/shp2001/Jin-ddG.git
# in an existing clone
git submodule update --init --recursive
```

2. Navigate to the repo directory:

```bash
cd Jin-ddG
```

3. Install dependencies. The environment is managed by [pixi](https://pixi.sh) and pinned by
   `pixi.lock`:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
CONDA_OVERRIDE_CUDA=12.0 pixi install
```

`CONDA_OVERRIDE_CUDA` forces CUDA-enabled PyTorch even when the solver runs on a machine with no
visible GPU (a login node, for instance).

**Install onto local disk, not a shared network home.** `pixi install` is bound by per-file
metadata operations rather than by bandwidth — it hardlinks from a package cache, so what costs
time is *extracting* ~40k files. Measured on the same lockfile with a cold cache:

| target filesystem | cold `pixi install` |
|---|---|
| local disk (xfs, 1 GB/s) | **2 min 59 s** |
| RAM disk (tmpfs), for reference | 2 min 21 s |
| shared network home (NFS) | 5 min 15 s |
| shared network home, before the dependency trim (234 pkgs / 57k files) | 29 min |

Re-installing on a machine whose package cache is already warm takes **36 s**, because pixi then
only has to place hardlinks.

If the checkout has to live on a network filesystem, put the package cache on local disk
(`export PIXI_CACHE_DIR=/local/scratch/rattler`): the extract then happens on the fast disk and
only the hardlinks land on the slow one.

4. Get the ProteinMPNN weights, which supply the inverse-folding node feature. They are not
   redistributed here:

```bash
git clone https://github.com/dauparas/ProteinMPNN
export JINDDG_MPNN_REPO=$PWD/ProteinMPNN
```

5. Model checkpoints will be uploaded to this repository. Until then, point
   `--single_ddG_weights` (and optionally `--multi_ddG_weights`) at checkpoints of your own.

## Scoring

```bash
score.py --pdbfile <path_to_complex_pdb> --ab_chains <chain_ids> --ag_chains <chain_ids> \
    --single_ddG_weights <path_to_weights> [additional_arguments]
```

`score.py` goes from a PDB file to a table of predicted ΔΔG end to end: it derives the interface
residue graph with the same rule the model was trained on (a residue is an interface node when its
CA is within 10 Å of the other side's CA, or any heavy atom is within 6 Å), runs ProteinMPNN for
the node features, and decodes the distogram head.

Arguments:

- `--pdbfile` — the antibody–antigen complex. Only the 20 standard residues are read; hydrogens,
  and alternate locations beyond the first, are ignored.
- `--ab_chains` / `--ag_chains` — chain ids on each side, e.g. `--ab_chains H,L --ag_chains A`.
  Chains named in neither are ignored, and the run reports which.
- `--single_ddG_weights` — one or more single-mutation checkpoints; globs are accepted. Passing
  every ensemble member is the shipped read-out: the member *distributions* are averaged, not
  their decoded means.
- `--multi_ddG_weights` — the ε-head checkpoint. Used only together with `--multi_mut`.
- `--multi_mut` — a variant to score, repeatable (see below).
- `--out` — the per-substitution table (default `ddg.csv`).
- `--multi_out` — the per-variant table (default `<out stem>_multi.csv`).
- `--tail` — thresholds `T` for the reported `P[ΔΔG < T]` (default `-0.5 -1.0`).
- `--antibody_only` — score only antibody-side residues; by default both sides of the interface
  are scored.
- `--device` — defaults to `cuda` when available.

The per-substitution table carries one row per (residue, target amino acid), with the wild-type
self-column omitted:

```
chain,position,wt_aa,mt_aa,pred_ddg,side,p_ddg_lt_-0.5,p_ddg_lt_-1
H,31,S,A,0.1469,ab,0.0337,0.0337
H,31,S,C,0.1464,ab,0.0426,0.0426
```

A full scan takes about 3 s on an A6000 — 65 interface residues give 1,235 substitutions — and the
wall time is dominated by interpreter start-up rather than by the forward pass.

### Multiple mutations

Pass a variant as `<WT><position><MT>` tokens joined by `_`. Add `--multi_ddG_weights` to include
the learned epistasis term; without it a variant is scored as the convolution of its independent
mutations.

```bash
score.py --pdbfile complex.pdb --ab_chains H,L --ag_chains A \
    --single_ddG_weights weights/single/*.pt \
    --multi_ddG_weights weights/epsilon.pt \
    --multi_mut G50A_E51R_P100G
```

Qualify a position with its chain when the same number appears on more than one chain
(`--multi_mut H:S31A_H:Y32A_H:T33A`). The wild-type letter in each token is checked against the
structure, so a spec written against a different numbering fails loudly instead of scoring the
wrong residue.

The per-variant table reports the additive baseline beside the composed prediction, so the size of
the epistasis term is visible rather than assumed:

```
variant,n_mut,additive_ddg,pred_ddg,p_ddg_lt_-0.5,p_ddg_lt_-1
H:S31A_H:Y32A_H:T33A,3,0.9856,0.5462,0.4382,0.3938
```

One caveat on the tail columns: the 15-bin layout has a single bin below −0.5, so for a *single*
substitution every threshold at or below that edge returns the same mass. The columns separate
only for a variant, where the convolution spreads mass continuously.
