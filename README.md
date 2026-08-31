# EGNN residue-wise ΔΔG-class model

Predict, per interface residue, the 3-class effect of an **alanine** substitution
on antibody–antigen binding, from a complex's interface graph. Trained on FoldX
alanine-scan ΔΔG over SAbDab complexes; evaluated on real **DMS** data.

```
ΔΔG < -0.85  -> stabilizing   (class 0)
-0.85..0.85  -> neutral       (class 1)
ΔΔG >= 0.85  -> destabilizing  (class 2)
```
The classes are **ordinal** (0 < 1 < 2), so the loss is order-aware (see below).

## Layout
| path | role |
|------|------|
| `config.py` | FoldX data paths, thresholds, DMS→PDB map / target map, AA vocab |
| `data_prep/prepare_graphs.py` | attach CA coords + node features + label + loss-mask → `cache/graphs/<cid>.pt` |
| `data_prep/splits.py` | train/val/test split + **CDR-cluster leakage exclusion** → `cache/split.json` |
| `data_prep/dms_mapping.py` | align DMS VH/VL → structure → graph node; ΔΔG-class labels → `cache/dms_labels.json` |
| `egnn/model.py` | pure-PyTorch EGNN (no torch_geometric) + (D→3) head |
| `egnn/losses.py` | `masked_emd_loss` (ordinal, default), `masked_focal_loss` (baseline) |
| `dataset.py` | graph dataset + flat-batch collate |
| `train.py` | training loop, DMS-val early stopping, checkpoints |
| `eval_dms.py` | residue-wise DMS metrics (acc, ordinal-MAE, macro-F1, per-class, AUROC) |
| `run.slurm` | SLURM launchers |

## Environment (pixi)
```bash
export PATH=/home/psh/.pixi/bin:$PATH
CONDA_OVERRIDE_CUDA=12.0 pixi install      # ON THE LOGIN NODE (needs internet)
```
The login node has **no GPU**, so `CONDA_OVERRIDE_CUDA=12.0` forces CUDA-enabled
pytorch builds. Compute nodes have **no internet**, so install once on the login
node; everything else runs through SLURM. Bare `python` is blocked on the login
node — always wrap in `srun`/`sbatch`.

## Run
```bash
# 1. augment graphs (CA coords + features + labels + mask)  [~5 min, 16 procs]
srun -p h100 --qos=cssb_h100 -c 16 --mem=32G pixi run python -m jinddg.data_prep.prepare_graphs --procs 16
# 2. split with CDR-cluster leakage control, and DMS node labels
srun -p h100 --qos=cssb_h100 -c 4 --mem=16G pixi run python -m jinddg.data_prep.splits
srun -p h100 --qos=cssb_h100 -c 4 --mem=16G pixi run python -m jinddg.data_prep.dms_mapping --verbose
# 3. train (GPU) then evaluate on DMS test
srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G pixi run python -m jinddg.training.train --run-name v1
srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.evaluation.eval_dms --ckpt runs/v1/best.pt --split test
```
`run.slurm` wraps these: `bash run.slurm {prepare|splits|dmsmap|overfit|train <name>|eval <name>}`.

## Design notes
- **Inputs** come from `/home/psh/FoldX`. The graph cache (`data/graph_residue`) has
  only node identity + edges; coordinates are read from `data/complexes/<cid>.pdb`
  (renumbered to `label_seq`, so `(chain,label_seq)` joins exactly).
- **Ordinal loss** (`masked_emd_loss`, default): squared Earth-Mover's Distance
  between the predicted softmax and the one-hot target over the *ordered* classes.
  An error grows with ordinal distance, so destab→stabilizing (off by 2) costs more
  than destab→neutral (off by 1) — unlike plain CE/focal. Class imbalance
  (stabilizing ≈3.9%) is handled with inverse-frequency `alpha`; an optional focal
  modulator `(1-p_true)^gamma` down-weights easy nodes. `--loss focal` switches to
  the order-blind baseline for comparison.
- **Loss mask**: interface nodes without a FoldX ΔΔG are excluded from the loss.
- **Leakage control**: DMS complexes *and every training complex sharing their CDR
  cluster* are removed from training (`splits.py` asserts disjointness).
- **DMS eval** compares the model's per-node prediction to the DMS **alanine**
  mutation (`mt_aa=='A'`) at each mapped position; experimental class from
  ΔΔG = −RT·ln(relative_affinity), same ±0.85 bins; `non_binding`→destab.
  Positions in CDRs numbered non-sequentially (Kabat) are conservatively skipped,
  so a few antibodies (e.g. Tixagevimab) are under-covered rather than mislabeled.
