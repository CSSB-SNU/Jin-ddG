# Jin-ddG

## Introduction

Jin-ddG predicts the change in antibody–antigen binding free energy (**ΔΔG**) caused by mutating
the antibody. From one complex structure it scores every substitution at every interface residue
in a single forward pass — a full saturation scan — and it scores whole multi-mutation variants.

Every prediction is a **distribution** over ΔΔG rather than a point estimate, which gives two
read-outs: `E[ΔΔG]` for ranking substitutions, and the stabilizing partial expectation
`E[ΔΔG < T]` for picking stabilizers. A
variant's per-mutation distributions are convolved with a learned epistasis term, so its
prediction is the distribution of the sum, not a sum of point estimates.

## Getting started

1. Clone this repo. The Pairformer blocks are a submodule, so clone recursively:

```bash
git clone --recurse-submodules git@github.com:CSSB-SNU/Jin-ddG.git
cd Jin-ddG
```

2. Install dependencies with [pixi](https://pixi.sh):

```bash
export PATH="$HOME/.pixi/bin:$PATH"
CONDA_OVERRIDE_CUDA=12.0 pixi install   # CUDA build even on a GPU-less login node
```

Install onto local disk if you can. `pixi install` is bound by per-file metadata operations, so a
cold install is ~3 min on local disk and ~5 min on an NFS home; if the checkout itself must live
on NFS, point `PIXI_CACHE_DIR` at a local path.

3. Get the ProteinMPNN weights, which supply the inverse-folding node feature. They are not
   redistributed here:

```bash
git clone https://github.com/dauparas/ProteinMPNN
export JINDDG_MPNN_REPO=$PWD/ProteinMPNN
```

4. Download the model weights. They are ~600 MB, so they are a release asset rather than part of
   the repository. The repository is private, so this needs the GitHub CLI signed in
   (`gh auth login`) with CSSB-SNU access:

```bash
gh release download -R CSSB-SNU/Jin-ddG --pattern jinddg-weights.tar.gz
tar xzf jinddg-weights.tar.gz        # unpacks into ckpt/
```

That gives you:

- `ckpt/single_mut/<member>/fold{0..4}.pt` — the single-mutation ensemble: 4 members × 5 folds,
  one fixed epoch each. Scoring averages all 20 of their predicted distributions. The members are
  named after their architecture — `d128L4` (the smallest, and the one the multi-mutation path
  uses on its own), `d128L12`, `d256L12`, `d384L12`.
- `ckpt/multi_mut/fold{0..4}.pt` — the epsilon (epistasis) head, used only with `--multi_mut`.
- `ckpt/MANIFEST.json` — the epoch, byte size and sha256 of every file. It is tracked in git, so
  you can verify the download against it with `sha256sum`.

## Scoring

```bash
python score.py --pdbfile <path_to_complex_pdb> --ab_chains <chain_ids> --ag_chains <chain_ids>
```

One command goes from a PDB file to a ΔΔG table: it builds the interface residue graph, runs
ProteinMPNN for the node features, and decodes the head. A full scan takes a few seconds on an
A6000.

A worked example you can run as-is — PDB 1A2Y is the HyHEL-10 Fv bound to lysozyme, with chains
A and B the antibody and chain C the antigen:

```bash
curl -O https://files.rcsb.org/download/1A2Y.pdb
python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C --out ddg.csv
```

```
[if] ProteinMPNN v_48_020 loaded on cuda (k=48, augment_eps=0)
[score] 1A2Y: 57 interface targets (+84 context), 591 edges, 57 residues at the interface
[score] single member: d128L12/fold0.pt
...                                      (one line per checkpoint, 20 in all)
[score] 20 checkpoints averaged; bin scheme ddg15 (15 bins)
[score] wrote ddg.csv  (1083 substitutions over 57 residues)
```

Arguments:

- `--pdbfile` — the antibody–antigen complex.
- `--ab_chains` / `--ag_chains` — chain ids on each side, e.g. `H,L` and `A`.
- `--single_ddG_weights` — checkpoints; globs accepted. Defaults to every shipped member, which is
  the read-out: the mean of their predicted distributions.
- `--multi_ddG_weights` — the epistasis-head checkpoint, used only with `--multi_mut`.
- `--multi_single_weights` — the single-mutation checkpoints a *variant* is composed from.
  Defaults to the `d128L4` member's five folds; see **Multiple mutations**.
- `--multi_mut` — a variant to score, repeatable.
- `--out` — per-substitution table (default `ddg.csv`).
- `--multi_out` — per-variant table (default `<out>_multi.csv`).
- `--stab_thresh` — stabilizer thresholds `T` for the reported `E[ΔΔG < T]`. Default `-0.1`, the
  threshold the model's stabilizer selection was evaluated at.
- `--antibody_only` — score antibody-side residues only.
- `--device` — defaults to `cuda` when available.

Output, one row per (residue, target amino acid):

```
chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
A,30,H,C,0.6457,ab,-0.0358
A,30,H,D,0.8710,ab,-0.0323
```

Both columns are kcal/mol, and more negative is more stabilizing. `pred_ddg` is `E[ΔΔG]`, the
mean of the whole predicted distribution. `e_ddg_lt_*` is the **partial** expectation
`E[ΔΔG < T] = Σ_{c < T} p·c` over the bins below `T` — the stabilizer score. It is **not** a
probability: it falls as either more mass moves below `T` or that mass sits further below it.

### A note on the stabilizer thresholds

The sum runs over bins whose *centre* is below `T`, so it steps at the centres rather than
varying continuously: under the shipped scheme (centres −0.39, −0.18, −0.05 on the stabilizing
side) any `T` in `(−0.39, −0.18]` selects one bin, and any `T` at or below −0.39 selects none and
reports 0 for every cell. `score.py` warns in both cases. Thresholds separate more finely for a
variant, where the convolution spreads mass across a fine grid.

### Multiple mutations

Give a variant as `<WT><position><MT>` tokens joined by `_`, chain-qualified when a position is
ambiguous. Without `--multi_ddG_weights` the variant is scored as independent mutations.

```bash
python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C \
    --multi_ddG_weights ckpt/multi_mut/fold0.pt \
    --multi_mut A:H30A_A:Y32A_A:Y50A
```

`additive_ddg` is reported beside `pred_ddg`, so the size of the epistasis term is visible:

```
variant,n_mut,additive_ddg,pred_ddg,e_ddg_lt_-0.1
A:H30A_A:Y32A_A:Y50A,3,3.2357,2.8535,-0.5071
```

Three things about this table are easy to misread:

- **It is a different model from the table above.** The multi-mutation read-out is the `d128L4`
  member alone, end to end: the singles a variant is composed from and the epsilon that composes
  them both come from that one member, whereas the per-substitution table is the 20-checkpoint
  ensemble. So `additive_ddg` is **not** the sum of the variant's rows in `ddg.csv`. That is the
  deployed decomposition — pristine backbone singles ⊛ the epsilon residual — and it is what the
  reported multi-mutation numbers were measured with. `--multi_single_weights` overrides it.
- **The epsilon head is for |M| ≥ 2**, and it only improves on the additive baseline at n ≥ 3; at
  n = 2 it ties. For a single substitution, drop `--multi_ddG_weights` and read the
  per-substitution table instead — `score.py` warns if you do not.
- **`e_ddg_lt_*` is much larger here than for a single substitution.** The epsilon residual lives
  on a coarse uniform grid over [−6, 6], so convolving it broadens the variant's distribution.
  The mean is barely moved; the stabilizing partial expectation is. Compare the two tables only
  within a table.

The wild-type letter in each token is checked against the structure, so a mis-numbered spec fails
instead of scoring the wrong residue:

```
B:30 is T in the structure, not H -- check the numbering of your mutation spec.
```

A chain-qualified site is also forced into the scored target set even if it sits just outside the
interface, so naming one can add a residue (and its 19 substitutions) to the per-substitution
table.

## Training

The shipped recipe lives in `configs/{data,model,train,wandb}.yaml`, so a plain run needs no
`--config`; per-run tweaks go through `--set`. Both trainers run as modules from the repository
root.

The single-mutation model is trained in two stages, with the held-out antigen-cluster CV fold
given by `train.cv_fold`:

```bash
# 1. pretrain on SAbDab + general-protein FoldX saturation
python -m jinddg.train.train_model_single_mut --run-name pretrain_f0 \
    --set data.label_source=foldx+gp --set train.cv_fold=0

# 2. fine-tune on SAbDab alone, L2RW-reweighted against DMS
python -m jinddg.train.train_model_single_mut --run-name single_f0 \
    --set train.cv_fold=0 --set train.init_ckpt=runs/pretrain_f0_<ts>/ep1.pt
```

The multi-mutation epsilon head trains on a **frozen** single-mutation backbone:

```bash
python -m jinddg.train.train_model_multi_mut --fold 0 \
    --init-ckpt runs/single_f0_<ts>/ep5.pt --run-name epsilon_f0 \
    --epi-output distogram --epi-reweight 3 --save-epoch-ckpts --max-l 900
```

Evaluate a checkpoint against the DMS measurements with
`python -m jinddg.evaluation.eval_dms --ckpt runs/<run>/best.pt`.

> **Training needs prepared caches that are not in this repository yet.** Both trainers read
> finished caches (`cache/graphs_reg`, `cache/dms_graphs`, `cache/dms_labels_reg.json`,
> `cache/split.json`, `cache/if_logits`, `cache/dms_antigen_cluster.json`,
> `cache/leakfree_pretrain/fold*.json`). The code that builds them from raw FoldX/DMS input, and
> the caches themselves, will be released after publication. Inference with `score.py` needs none
> of it — it featurises a PDB file on its own.

Point the package at your data roots with environment variables or a gitignored
`configs/local.yaml`; the package itself carries no absolute paths. The relevant ones are
`MLDDG_CACHE` (the prepared caches), `MLDDG_FOLDX` (the raw FoldX tree) and `JINDDG_MPNN_REPO`.

Set `MLGRAPH_NS=_ctx6` for anything that touches the caches — it namespaces every cache directory,
and the shipped model was trained on that generation.

## Repository layout

```
score.py                            PDB -> ΔΔG table, self-contained inference
configs/                            the shipped recipe, one file per domain
jinddg/config.py                    paths, namespaces, the YAML loader and its schema
jinddg/dataset.py                   graph loading, collation, ProteinMPNN features
jinddg/model/model_single_mut.py    the EGNN (single mutations)
jinddg/model/model_multi_mut.py     the PairformerEpi epsilon head (multi mutations)
jinddg/train/                       the two trainers, the loss, the L2RW reweighter
jinddg/evaluation/                  the DMS evaluators and the multi-mutation data layer
ckpt/MANIFEST.json                  epoch, size and sha256 of the released weights
```

## Model summary

| | single mutation | multiple mutations |
|---|---|---|
| architecture | EGNN over the interface residue graph + a 6 Å context shell | PairformerEpi residual on a frozen EGNN backbone |
| node features | AA identity, side, ProteinMPNN inverse-folding log-probs (bound **and** unbound) | inherited from the backbone |
| head | 15-bin ΔΔG distogram per (residue, target AA) | 15-bin residual distogram per variant |
| training signal | FoldX saturation ΔΔG, L2RW-reweighted against DMS | DMS variants with \|M\| ≥ 2 |
| read-out | mean of 4 members × 5 folds | the `d128L4` member alone, end to end |

Bins are `ddg15`: 15 rule-based widths growing geometrically outward from a hard ΔΔG = 0 edge, so
nothing in the output discretisation is fitted to the data the model is scored on.

## Citation

<!-- Fill in once the paper is out. -->
