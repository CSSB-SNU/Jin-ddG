#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 05:00:00
#SBATCH -J l2rwsr
# GOAL: meta-learning that IMPROVES bulk Spearman WITHOUT suppressing strong-stab enrichment (ideally
# helps it). L2RW meta (Ren 2018) normally lifts bulk but SUPPRESSES EF (metalearn-suppresses-enrichment);
# we add the STAB-TAIL RANKING aux (masked_stab_rank_loss) which L2RW applies to the real loss AFTER
# reweighting (metalearn.l2rw_step aux_loss_fn) -> tests whether it preserves/raises EF while L2RW keeps
# the bulk gain. nu15 no-ESM + IF b+u, distribution CE, warm-start gp_foldx ep1, SAbDab FoldX train,
# DMS leak-free 5-fold probe (meta_val_source=dms). λ=0 (idx//5==0) is the pure-L2RW baseline.
# 2D array: idx -> λ=LAMBDAS[idx//5], fold=idx%5.
#   sbatch --array=0-14 -o runs/l2rwsr_%a.log scripts/sbatch_l2rwsr.sh
export PATH=/home/psh/.pixi/bin:$PATH
export CONDA_OVERRIDE_CUDA=12.0
LAMBDAS=(0 1 3)
TAGS=(l0 l1 l3)
i=$SLURM_ARRAY_TASK_ID
li=$(( i / 5 )); f=$(( i % 5 ))
echo "[sbatch] L2RW+stab-rank  λ=${LAMBDAS[$li]}  fold=$f  (warm-start gp-ep1, SAbDab FoldX, DMS 5-fold probe)"
pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
  python -u /home/psh/MetaLearning/train.py \
  --config /home/psh/MetaLearning/configs/phase2_foldx_ml.yaml \
  --set data.label_source=foldx \
  --set model.use_esm=false --set model.use_if=true --set model.if_unbound=true \
  --set data.label_mode=distribution --set data.bin_scheme=nu15 --set model.n_classes=15 \
  --set train.loss=distribution_ce \
  --set train.use_metalearn=true --set train.meta_method=l2rw --set train.meta_val_source=dms \
  --set train.stab_rank_weight=${LAMBDAS[$li]} --set train.stab_rank_thresh=-0.5 \
  --set train.stab_rank_margin=0.1 --set train.stab_rank_neg_cap=20 \
  --set train.init_ckpt=/home/psh/MetaLearning/runs/gpnu15_ce_20260708_141527/ep1.pt \
  --set train.cv_folds=5 --set train.cv_fold=$f --set train.epochs=41 \
  --set train.save_epoch_ckpts=true --set wandb.enabled=false \
  --run-name l2rwsr_${TAGS[$li]}_cv_f$f
