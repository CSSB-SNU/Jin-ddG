#!/bin/bash
#SBATCH --job-name=pfepiENS
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=gpu01
#SBATCH --chdir=/home/psh/MetaLearning
#SBATCH --array=0-11%6
#SBATCH --output=/home/psh/MetaLearning/runs/pfepiENS_%a.log
MEMPATH=(d128_L12 d256_L12 d384_L12)
MEMNAME=(d128L12 d256L12 d384L12)
MEMEP=(3 0 0)
i=$SLURM_ARRAY_TASK_ID
m=$((i/4)); f=$((i%4))
mp=${MEMPATH[$m]}; mn=${MEMNAME[$m]}; ep=${MEMEP[$m]}
echo "task $i -> member $mn (backbone runs/l2rwsr_${mp}_cv_f${f}_*/ep${ep}.pt) fold $f"
srun pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
  python -u /home/psh/MetaLearning/train_pairformer_epi.py --fold $f \
    --init-ckpt "runs/l2rwsr_${mp}_cv_f${f}_*/ep${ep}.pt" \
    --run-name "pfepiDIST_${mn}_f${f}" \
    --epi-output distogram --epi-reweight 3 --save-epoch-ckpts
