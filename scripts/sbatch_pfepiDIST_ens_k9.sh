#!/bin/bash
#SBATCH --job-name=pfepiENS9
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=gpu01
#SBATCH --chdir=/home/psh/MetaLearning
#SBATCH --array=0-35%10
#SBATCH --output=/home/psh/MetaLearning/runs/pfepiENS9_%a.log
# 9-fold leave-one-antibody-out ε-ENSEMBLE: 4 backbone members x 9 folds = 36 tasks.
#   task i -> member m = i/9, fold f = i%9.
# Each fold's frozen backbone = that MEMBER's single 5-fold OOF ckpt for the fold that held the
# held-out antibody's antigen out. BBFOLD mirrors build_epistasis_cv_folds_k9.py (sorted (bb,cid)).
FOLDS=/home/psh/MetaLearning/cache/epistasis_cv_bb_folds_k9.json
BBFOLD=(0 0 1 1 2 2 2 3 3)
MEMNAME=(default_nu15 d128L12 d256L12 d384L12)
MEMCKPT=("ckpt/l2rwsr_l3_cv_f%d_*/ep5.pt" \
         "runs/l2rwsr_d128_L12_cv_f%d_*/ep3.pt" \
         "runs/l2rwsr_d256_L12_cv_f%d_*/ep0.pt" \
         "runs/l2rwsr_d384_L12_cv_f%d_*/ep0.pt")
i=$SLURM_ARRAY_TASK_ID
m=$((i/9)); f=$((i%9)); bb=${BBFOLD[$f]}
mn=${MEMNAME[$m]}
ckpt=$(printf "${MEMCKPT[$m]}" "$bb")
if [ "$m" -eq 0 ]; then rn="pfepiDIST9_f${f}"; else rn="pfepiDIST9_${mn}_f${f}"; fi
echo "task $i -> member $mn  fold $f  backbone_fold $bb  ckpt=$ckpt  run=$rn"
srun pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
  python -u /home/psh/MetaLearning/train_pairformer_epi.py --fold $f \
    --folds $FOLDS \
    --init-ckpt "$ckpt" \
    --run-name "$rn" \
    --epi-output distogram --epi-reweight 3 --epochs 12 --save-epoch-ckpts
