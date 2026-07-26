#!/bin/bash
#SBATCH --job-name=pfepi9oof
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu01
#SBATCH --chdir=/home/psh/MetaLearning
#SBATCH --array=0-3
#SBATCH --output=/home/psh/MetaLearning/runs/pfepi9oof_%a.log
# Per-member leak-free OOF epoch selection over the 9-fold LOO ε heads. For each member, sweep every
# common epoch, pick ONE SHARED best epoch e* across all 9 folds (통일된 best epoch) + record the
# per-fold best epoch, then PRUNE each run to keep only {e*} ∪ {per-fold best}. Writes
# figures/pfepi_oof/oof_k9[_{member}].json, consumed by multi_epi_ens_ef.py --oof-tag k9.
FOLDS=/home/psh/MetaLearning/cache/epistasis_cv_bb_folds_k9.json
MEMNAME=(default_nu15 d128L12 d256L12 d384L12)
m=$SLURM_ARRAY_TASK_ID
mn=${MEMNAME[$m]}
if [ "$m" -eq 0 ]; then glob="runs/pfepiDIST9_f{f}_*"; out="figures/pfepi_oof/oof_k9.json";
else glob="runs/pfepiDIST9_${mn}_f{f}_*"; out="figures/pfepi_oof/oof_k9_${mn}.json"; fi
echo "OOF member $mn  glob=$glob  out=$out"
srun pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
  python -u /home/psh/MetaLearning/analysis/oof_pairformer_epi.py \
    --run-glob "$glob" --folds "$FOLDS" --out "$out" --prune 1
