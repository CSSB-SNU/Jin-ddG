# Jin-ddG

## Introduction

Jin-ddG predicts the change in antibody–antigen binding free energy (**ΔΔG**) caused by mutating
the antibody. From one complex structure it scores every substitution at every interface residue
in a single forward pass — a full saturation scan — and it scores whole multi-mutation variants.

Every prediction is a **distribution** over ΔΔG rather than a point estimate, which gives two
read-outs: `E[ΔΔG]` for ranking substitutions, and `P[ΔΔG < T]` for picking stabilizers. A
variant's per-mutation distributions are convolved with a learned epistasis term, so its
prediction is the distribution of the sum, not a sum of point estimates.

## Getting started

1. Clone this repo. The Pairformer blocks are a submodule, so clone recursively:

```bash
git clone --recurse-submodules https://github.com/shp2001/Jin-ddG.git
```

2. Navigate to the repo directory:

```bash
cd Jin-ddG
```

3. Install dependencies with [pixi](https://pixi.sh):

```bash
export PATH="$HOME/.pixi/bin:$PATH"
CONDA_OVERRIDE_CUDA=12.0 pixi install   # CUDA build even on a GPU-less login node
```

Install onto local disk if you can. `pixi install` is bound by per-file metadata operations, so a
cold install is ~3 min on local disk and ~5 min on an NFS home; if the checkout itself must live
on NFS, point `PIXI_CACHE_DIR` at a local path.

4. Get the ProteinMPNN weights, which supply the inverse-folding node feature. They are not
   redistributed here:

```bash
git clone https://github.com/dauparas/ProteinMPNN
export JINDDG_MPNN_REPO=$PWD/ProteinMPNN
```

5. Model checkpoints will be released here. Until then, pass your own to `--single_ddG_weights`
   and `--multi_ddG_weights`.

## Scoring

```bash
python score.py --pdbfile <path_to_complex_pdb> --ab_chains <chain_ids> --ag_chains <chain_ids> \
    --single_ddG_weights <path_to_weights> [additional_arguments]
```

One command goes from a PDB file to a ΔΔG table: it builds the interface residue graph, runs
ProteinMPNN for the node features, and decodes the head. A full scan takes ~3 s on an A6000.

Arguments:

- `--pdbfile` — the antibody–antigen complex.
- `--ab_chains` / `--ag_chains` — chain ids on each side, e.g. `H,L` and `A`.
- `--single_ddG_weights` — one or more checkpoints; globs accepted. Pass every ensemble member for
  the shipped read-out.
- `--multi_ddG_weights` — the epistasis-head checkpoint, used only with `--multi_mut`.
- `--multi_mut` — a variant to score, repeatable.
- `--out` — per-substitution table (default `ddg.csv`).
- `--multi_out` — per-variant table (default `<out>_multi.csv`).
- `--tail` — thresholds for the reported `P[ΔΔG < T]` (default `-0.5 -1.0`).
- `--antibody_only` — score antibody-side residues only.
- `--device` — defaults to `cuda` when available.

Output, one row per (residue, target amino acid):

```
chain,position,wt_aa,mt_aa,pred_ddg,side,p_ddg_lt_-0.5,p_ddg_lt_-1
H,31,S,A,0.1469,ab,0.0337,0.0337
H,31,S,C,0.1464,ab,0.0426,0.0426
```

### Multiple mutations

Give a variant as `<WT><position><MT>` tokens joined by `_`, chain-qualified when a position is
ambiguous. Without `--multi_ddG_weights` the variant is scored as independent mutations.

```bash
python score.py --pdbfile complex.pdb --ab_chains H,L --ag_chains A \
    --single_ddG_weights weights/single/*.pt \
    --multi_ddG_weights weights/epsilon.pt \
    --multi_mut G50A_E51R_P100G
```

`additive_ddg` is reported beside `pred_ddg`, so the size of the epistasis term is visible:

```
variant,n_mut,additive_ddg,pred_ddg,p_ddg_lt_-0.5,p_ddg_lt_-1
H:S31A_H:Y32A_H:T33A,3,0.9856,0.5462,0.4382,0.3938
```

The wild-type letter in each token is checked against the structure, so a mis-numbered spec fails
instead of scoring the wrong residue. The bin layout has one bin below −0.5, so the two tail
columns coincide for a single substitution and separate only for a variant.
