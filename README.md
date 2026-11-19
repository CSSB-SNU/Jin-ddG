# Jin-ddG

[![python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

**Per-residue prediction of antibody–antigen binding free energy change (ΔΔG).**

From one complex structure, Jin-ddG scores every substitution at every interface residue in a
single forward pass — a full saturation scan — and scores whole multi-mutation variants. Each
prediction is a *distribution* over ΔΔG rather than a point estimate, which gives two read-outs:
`E[ΔΔG]` for ranking by expected effect, and the stabilizing partial expectation `E[ΔΔG < T]` for
picking stabilizers.

# System requirements

- Linux, Python 3.11, and [pixi](https://pixi.sh) for the environment.
- ~10 GB of disk for the environment, plus ~600 MB for the model weights.

# Installation

### Step 0 - Clone and set up the environment

```
git clone --recurse-submodules git@github.com:CSSB-SNU/Jin-ddG.git
cd Jin-ddG
pixi install
```

The environment is ~9.7 GB and takes ~5 minutes the first time. 

### Step 1 - Get the ProteinMPNN weights

```
git clone https://github.com/dauparas/ProteinMPNN
```

To keep the clone elsewhere, point `JINDDG_MPNN_REPO` at it in every shell and batch job.

### Step 2 - Download the model weights

```
tar xzf jinddg-weights.tar.gz
pixi run python score.py --verify_weights
```

The last command should report `25/25 checkpoints match`; anything else means a broken download.

# Inference

Every command runs inside the pixi environment — prefix with `pixi run`, or enter it once with
`pixi shell`.

```
curl -O https://files.rcsb.org/download/1A2Y.pdb
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C --out ddg.csv
```


```
[score] 1A2Y: 57 interface targets (+84 context), 591 edges, 57 residues at the interface
[score] 20 checkpoints averaged; bin scheme ddg15 (15 bins)
[score] wrote ddg.csv  (1083 substitutions over 57 residues)

chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
```

Both score columns are kcal/mol and more negative is more stabilizing. `pred_ddg` is `E[ΔΔG]`,
the mean of the predicted distribution. `e_ddg_lt_-0.1` is the partial expectation over the bins
below the threshold.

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
2 ≤ |M| ≤ 9. 


# Training

```
# 1. pretrain on SAbDab + general-protein FoldX
pixi run python -m jinddg.train.train_model_single_mut --run-name pretrain_f0 \
    --set data.label_source=foldx+gp --set train.cv_fold=0 --set train.epochs=2

# 2. fine-tune on SAbDab, L2RW-reweighted against DMS
pixi run python -m jinddg.train.train_model_single_mut --run-name single_f0 \
    --set train.cv_fold=0 --set train.epochs=6 \
    --set train.init_ckpt=runs/pretrain_f0_<ts>/ep1.pt

# 3. the epsilon head, on a frozen backbone
pixi run python -m jinddg.train.train_model_multi_mut --fold 0 --epochs 2 \
    --init-ckpt runs/single_f0_<ts>/ep5.pt --run-name epsilon_f0 \
    --epi-reweight 3 --max-l 900
```

A run trains for `epochs` and ships that last epoch — one checkpoint, `ep<epochs-1>.pt`, no
selection. The epochs above reproduce the default `d128L4` member; `released_epochs` in
`configs/train.yaml` has them per member, and they differ by model size.

Training also needs prepared caches that are not in this repository — the builders and the
caches will be released after publication. Inference needs none of it: `score.py` featurises a
PDB on its own, which is why it works from a plain release checkout.

# Model

|  | single mutation | multiple mutations |
|---|---|---|
| architecture | EGNN over the interface graph + a 6 Å context shell | PairformerEpi residual on a frozen backbone |
| node features | AA identity, side, ProteinMPNN log-probs (bound **and** unbound) | inherited |
| head | 15-bin ΔΔG distogram per (residue, target AA) | 15-bin residual distogram per variant |
| training | FoldX saturation ΔΔG, L2RW-reweighted against DMS | DMS variants with \|M\| ≥ 2 |
| ensemble | mean of 4 members × 5 folds | the `d128L4` member alone, end to end |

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
