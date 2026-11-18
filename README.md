# Jin-ddG

[![python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

**Per-residue prediction of antibody–antigen binding free energy change (ΔΔG).**

From one complex structure, Jin-ddG scores every substitution at every interface residue in a
single forward pass — a full saturation scan — and scores whole multi-mutation variants. Each
prediction is a *distribution* over ΔΔG rather than a point estimate, which gives two read-outs:
`E[ΔΔG]` for ranking by expected effect, and the stabilizing partial expectation `E[ΔΔG < T]` for
picking stabilizers. A variant's per-mutation distributions are convolved with a learned
epistasis term, so its prediction is the distribution of the sum.

# System requirements

- Linux, Python 3.11, and [pixi](https://pixi.sh) for the environment.
- An NVIDIA GPU is recommended but optional: a scan takes ~4 s on a GPU and ~7 s on CPU.
- ~10 GB of disk for the environment, plus ~600 MB for the model weights.

# Installation

### Step 0 - Clone and set up the environment

```
git clone --recurse-submodules git@github.com:CSSB-SNU/Jin-ddG.git
cd Jin-ddG
pixi install
```

The environment is ~9.7 GB and takes ~5 minutes the first time. If you install it on a machine
with no GPU, such as a login node, add `CONDA_OVERRIDE_CUDA=12.0` so the solver still picks the
CUDA build. `--recurse-submodules` is needed only for the multi-mutation head; single-mutation
scoring works without it.

### Step 1 - Get the ProteinMPNN weights

They supply the inverse-folding node feature and are read on every run, not just at setup. Cloned
here, inside the repository, they are found automatically.

```
git clone https://github.com/dauparas/ProteinMPNN
```

To keep the clone elsewhere, point `JINDDG_MPNN_REPO` at it in every shell and batch job.

### Step 2 - Download the model weights

The weights are ~600 MB and are published on Zenodo, not in this repository. Unpack the archive
in the repository root so it fills `ckpt/`, then check the download.

<!-- Zenodo DOI and download URL: fill in at release. -->

```
tar xzf jinddg-weights.tar.gz
pixi run python score.py --verify_weights
```

The last command should report `25/25 checkpoints match`; anything else means a broken download.
`JINDDG_CKPT_DIR` points the weights somewhere else, so a lab can share one unpacked copy.

# Inference

Every command runs inside the pixi environment — prefix with `pixi run`, or enter it once with
`pixi shell`.

```
curl -O https://files.rcsb.org/download/1A2Y.pdb
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C --out ddg.csv
```

1A2Y is the D1.3 Fv bound to lysozyme: chains A and B are the antibody, C the antigen. Use
`grep ^COMPND file.pdb` to find the chain ids in an unfamiliar file. A correct install reproduces
this, with the last digit free to drift (CUDA `index_add_` is non-deterministic):

```
[score] 1A2Y: 57 interface targets (+84 context), 591 edges, 57 residues at the interface
[score] 20 checkpoints averaged; bin scheme ddg15 (15 bins)
[score] wrote ddg.csv  (1083 substitutions over 57 residues)

chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
```

Both score columns are kcal/mol and more negative is more stabilizing. `pred_ddg` is `E[ΔΔG]`,
the mean of the predicted distribution. `e_ddg_lt_-0.1` is the partial expectation over the bins
below the threshold — not a probability — and **it is the column to rank by**, because it is the
score the model's own stabilizer evaluation uses. The two orderings disagree, so choose one
deliberately.

```
(head -1 ddg.csv; tail -n +2 ddg.csv | sort -t, -k7,7g) | head -20
```

`side` is `ab` or `ag`. The table covers both sides, but only antibody mutations were validated,
so pass `--antibody_only` or filter `side == "ab"` for design.

### Multiple mutations

Tokens `<WT><pos><MT>` joined by `_`, chain-qualified when a position is ambiguous.

```
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C \
    --multi_ddG_weights ckpt/multi_mut/fold0.pt --multi_mut A:H30A_A:Y32A_A:Y50A
```

```
variant,n_mut,additive_ddg,pred_ddg,e_ddg_lt_-0.1
A:H30A_A:Y32A_A:Y50A,3,3.2357,2.8535,-0.5071
```

This is a **different model** from the table above — the `d128L4` member alone, end to end — so
`additive_ddg` is not the sum of that variant's rows in `ddg.csv`. The epsilon head covers
2 ≤ |M| ≤ 9 and only beats the additive baseline at |M| ≥ 3. And `e_ddg_lt_*` is much larger
here, because convolving the epsilon residual broadens the distribution, so compare values only
within one table.

### Options

`--out` (default `ddg.csv`), `--antibody_only`, `--device` (`cuda`, `cuda:N` or `cpu`),
`--stab_thresh` (default `-0.1`; one output column per threshold), `--verify_weights`, and
`--single_ddG_weights` / `--multi_single_weights` to override which checkpoints are used. On a
Slurm cluster, `bash run.slurm score <flags>` picks the GPU queue and passes the flags through.

### Not supported

Insertions and deletions; non-antibody complexes; per-prediction uncertainty; batch mode (one
process scores one structure, so a pipeline runs a job array with its own `--out` each). Input
must be PDB with single-character chain ids and **no insertion codes** — Kabat and Chothia
numbering use them in CDR-H3, and `score.py` refuses such a file rather than merging residues;
renumber with `pdb_reres` first. `HETATM` is skipped, so convert MSE to MET. Only interface
residues are scored (heavy atom within 6 Å, or Cα within 10 Å); name a residue in `--multi_mut`
to force it into the scan. Every failure exits non-zero with a message.

# Training

```
# 1. pretrain on SAbDab + general-protein FoldX
pixi run python -m jinddg.train.train_model_single_mut --run-name pretrain_f0 \
    --set data.label_source=foldx+gp --set train.cv_fold=0

# 2. fine-tune on SAbDab, L2RW-reweighted against DMS
pixi run python -m jinddg.train.train_model_single_mut --run-name single_f0 \
    --set train.cv_fold=0 --set train.init_ckpt=runs/pretrain_f0_<ts>/ep1.pt

# 3. the epsilon head, on a frozen backbone
pixi run python -m jinddg.train.train_model_multi_mut --fold 0 \
    --init-ckpt runs/single_f0_<ts>/ep5.pt --run-name epsilon_f0 \
    --epi-output distogram --epi-reweight 3 --save-epoch-ckpts --max-l 900
```

Both trainers run a fixed 30-epoch schedule and select nothing — no `best.pt`, no early stopping.
Every epoch is written to `ep{e}.pt`; the deployed epoch is chosen afterwards from the leak-free
out-of-fold curves. Those epochs differ per member and are recorded in `member_epochs`
(`configs/train.yaml`): `d128L4` ships at fine-tune epoch 5 after warm-starting from pretrain
epoch 1, while `d128L12`, `d256L12` and `d384L12` ship at epoch 1 from pretrain epoch 0, as does
the epsilon head.

Training also needs prepared caches that are not in this repository yet — the builders and the
caches will be released after publication. Inference needs none of it: `score.py` featurises a
PDB on its own, which is why it works from a plain release checkout.

# Model

|  | single mutation | multiple mutations |
|---|---|---|
| architecture | EGNN over the interface graph + a 6 Å context shell | PairformerEpi residual on a frozen backbone |
| node features | AA identity, side, ProteinMPNN log-probs (bound **and** unbound) | inherited |
| head | 15-bin ΔΔG distogram per (residue, target AA) | 15-bin residual distogram per variant |
| training signal | FoldX saturation ΔΔG, L2RW-reweighted against DMS | DMS variants with \|M\| ≥ 2 |
| read-out | mean of 4 members × 5 folds | the `d128L4` member alone, end to end |

Bins (`ddg15`) grow geometrically outward from a hard ΔΔG = 0 edge — ×1.6 over three stabilizing
bins, ×1.2 over twelve destabilizing ones, from 0.10 kcal/mol each side — so the output
discretisation is not fitted to the data the model is scored on.

# Disclaimer

For research use. Not validated for clinical or diagnostic use.

# Acknowledgements

Inverse-folding features come from [ProteinMPNN](https://github.com/dauparas/ProteinMPNN).
The Pairformer blocks of the epsilon head are built on the `team-gm` framework.

# Citation

<!-- Fill in once the paper is out. -->
