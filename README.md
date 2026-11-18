# Jin-ddG

Predicts the change in antibody–antigen binding free energy (**ΔΔG**) when the antibody is
mutated. One complex structure in, a full saturation scan out — every substitution at every
interface residue in a single forward pass — plus whole multi-mutation variants.

Each prediction is a **distribution** over ΔΔG, read out two ways (both kcal/mol, more negative =
more stabilizing):

| column | what it is | use it for |
|---|---|---|
| `pred_ddg` | `E[ΔΔG]`, the mean | ranking by expected effect |
| `e_ddg_lt_-0.1` | `E[ΔΔG < T]`, the partial expectation below `T` | **picking stabilizers** |

## Install

```bash
export PATH="$HOME/.pixi/bin:$PATH"            # if pixi is not already on PATH
git clone --recurse-submodules git@github.com:CSSB-SNU/Jin-ddG.git && cd Jin-ddG
CONDA_OVERRIDE_CUDA=12.0 pixi install          # ~9.7 GB, ~5 min the first time
git clone https://github.com/dauparas/ProteinMPNN && export JINDDG_MPNN_REPO=$PWD/ProteinMPNN
```

The model weights are ~600 MB and live on Zenodo, not in this repository. Download the archive
and unpack it next to `score.py`, then check it:

<!-- Zenodo DOI and download URL: fill in at release. -->

```bash
tar xzf jinddg-weights.tar.gz                  # -> ckpt/single_mut/, ckpt/multi_mut/
pixi run python score.py --verify_weights      # expect: 25/25 checkpoints match
```

`JINDDG_CKPT_DIR` points the weights somewhere else, so a lab can share one unpacked copy.
`JINDDG_MPNN_REPO` must be set in every shell and batch job, not just at install time.

Every command below runs inside the pixi environment — prefix with `pixi run`, or enter it once
with `pixi shell`. The environment is read-only while scoring, so one shared checkout can serve
everyone: call `.pixi/envs/default/bin/python` directly.

## Scoring

```bash
curl -O https://files.rcsb.org/download/1A2Y.pdb
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C --out ddg.csv
```

1A2Y is the D1.3 Fv bound to lysozyme: chains A and B are the antibody, C the antigen. A correct
install reproduces this (expect the last digit to drift — CUDA `index_add_` is non-deterministic):

```
[score] 1A2Y: 57 interface targets (+84 context), 591 edges, 57 residues at the interface
[score] 20 checkpoints averaged; bin scheme ddg15 (15 bins)
[score] wrote ddg.csv  (1083 substitutions over 57 residues)

chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
```

A scan takes ~4 s on a GPU, ~7 s on CPU. To find the chain ids in an unfamiliar file:

```bash
grep ^COMPND file.pdb      # what each chain is
```

**To rank candidates, sort ascending on `e_ddg_lt_-0.1`** — that is the score the model's own
stabilizer evaluation uses. `pred_ddg` is the correlation read-out, and the two orderings disagree,
so pick one deliberately.

```bash
(head -1 ddg.csv; tail -n +2 ddg.csv | sort -t, -k7,7g) | head -20
```

`side` is `ab` or `ag`; the table covers both sides by default, but only antibody mutations were
validated, so pass `--antibody_only` or filter `side == "ab"` for design.

### Multiple mutations

Tokens `<WT><pos><MT>` joined by `_`, chain-qualified when a position is ambiguous.

```bash
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C \
    --multi_ddG_weights ckpt/multi_mut/fold0.pt --multi_mut A:H30A_A:Y32A_A:Y50A
```

```
variant,n_mut,additive_ddg,pred_ddg,e_ddg_lt_-0.1
A:H30A_A:Y32A_A:Y50A,3,3.2357,2.8535,-0.5071
```

Three things to know. This is a **different model** from the table above — the `d128L4` member
alone, end to end — so `additive_ddg` is not the sum of that variant's rows in `ddg.csv`. The
epsilon head is for |M| between 2 and 9 and only beats the additive baseline at n ≥ 3. And
`e_ddg_lt_*` is much larger here, because convolving the epsilon residual broadens the
distribution, so compare values only within one table.

### Options

| flag | default | meaning |
|---|---|---|
| `--pdbfile`, `--ab_chains`, `--ag_chains` | required | the complex and its two sides |
| `--out` | `ddg.csv` | per-substitution table |
| `--antibody_only` | off | antibody-side rows only |
| `--stab_thresh` | `-0.1` | thresholds `T` for `E[ΔΔG < T]`; one column each |
| `--device` | `cuda` if available | `cuda`, `cuda:N` or `cpu` |
| `--verify_weights` | off | sha256 the checkpoints and exit |
| `--multi_mut` | — | a variant to score, repeatable |
| `--multi_ddG_weights` | — | the epsilon head; enables the epistasis term |
| `--single_ddG_weights` / `--multi_single_weights` | all 20 / `d128L4` × 5 | checkpoints to use |

### Notes

- **Input must be PDB** with single-character chain ids and **no insertion codes** — Kabat and
  Chothia numbering use them in CDR-H3, and `score.py` refuses such a file rather than merging
  residues. Renumber first (`pdb_reres`). `HETATM` is skipped, so convert MSE to MET.
- **Only interface residues are scored** (heavy atom within 6 Å, or Cα within 10 Å). A CDR residue
  that does not contact the antigen is absent; name it in `--multi_mut` to force it in.
- Not supported: insertions/deletions, non-antibody complexes, per-prediction uncertainty, and
  batch mode — one process scores one structure, so a pipeline runs a job array with its own
  `--out` per structure.
- Every failure exits non-zero with a message, so `set -e` is enough for a wrapper.

## On a cluster

```bash
bash run.slurm score --pdbfile complex.pdb --ab_chains H,L --ag_chains A --out ddg.csv
```

It picks the GPU queue and passes the flags through. One GPU and 16 GB is enough. In an sbatch
script use absolute paths and export `JINDDG_MPNN_REPO` — the job shell inherits neither.

## Training

```bash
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

**Both trainers run a fixed 30-epoch schedule and select nothing** — no `best.pt`, no early
stopping. Every epoch is written to `ep{e}.pt` and the metrics to `history.json`; the deployed
epoch is chosen afterwards from the leak-free out-of-fold curves. Those epochs differ per member
and are recorded in `member_epochs` (`configs/train.yaml`):

| member | dim | layers | pretrain | fine-tune |
|---|---|---|---|---|
| `d128L4` (default) | 128 | 4 | ep1 | **ep5** |
| `d128L12` | 128 | 12 | ep0 | ep1 |
| `d256L12` | 256 | 12 | ep0 | ep1 |
| `d384L12` | 384 | 12 | ep0 | ep1 |
| epsilon head | — | — | — | ep1 |

> **Training needs prepared caches that are not in this repository yet.** Both trainers read
> finished caches (`cache/graphs_reg`, `cache/dms_graphs`, `cache/if_logits`, …); the builders and
> the caches will be released after publication. Scoring needs none of it — `score.py` featurises
> a PDB on its own, which is why it is the only part that works from a plain release checkout.

## Repository layout

```
score.py                            PDB -> ΔΔG table, self-contained inference
run.slurm                           scheduler wrapper: score | smoke | train | eval
configs/                            the shipped recipe, one file per domain
jinddg/model/                       the EGNN and the PairformerEpi epsilon head
jinddg/train/                       the two trainers, the loss, the L2RW reweighter
jinddg/evaluation/                  the DMS evaluators
ckpt/MANIFEST.json                  epoch, size and sha256 of the released weights
```

## Model summary

| | single mutation | multiple mutations |
|---|---|---|
| architecture | EGNN over the interface graph + a 6 Å context shell | PairformerEpi residual on a frozen backbone |
| node features | AA identity, side, ProteinMPNN log-probs (bound **and** unbound) | inherited |
| head | 15-bin ΔΔG distogram per (residue, target AA) | 15-bin residual distogram per variant |
| training signal | FoldX saturation ΔΔG, L2RW-reweighted against DMS | DMS variants with \|M\| ≥ 2 |
| read-out | mean of 4 members × 5 folds | the `d128L4` member alone, end to end |

Bins (`ddg15`) grow geometrically outward from a hard ΔΔG = 0 edge — ×1.6 over three stabilizing
bins, ×1.2 over twelve destabilizing ones, from 0.10 kcal/mol each side — so the output
discretisation is not fitted to the data the model is scored on.

## Citation

<!-- Fill in once the paper is out. -->
