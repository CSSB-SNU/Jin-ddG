#!/usr/bin/env bash
# Convenience launchers for Jin-ddG (always go through SLURM).
# Env is managed by pixi; `pixi run` activates .pixi/envs/default.
#
#   bash run.slurm smoke          # 1-epoch sanity run (does the data path still work?)
#   bash run.slurm train v1       # full single-mutation training run named "v1"
#   bash run.slurm eval  v1 test  # evaluate runs/v1/best.pt on the test split
#
# Extra --set overrides are passed through, e.g.
#   bash run.slurm train pretrain_f0 --set data.label_source=foldx+gp --set train.cv_fold=0
#
# There are no prepare/splits/dmsmap targets: the cache builders are not part of this package
# yet (see the Training section of README.md).
set -euo pipefail
# pixi is expected on PATH (or set PIXI_HOME); hardcoding an install prefix breaks on any other
# machine, which is the same reason the package carries no absolute paths.
command -v pixi >/dev/null || export PATH="${PIXI_HOME:-$HOME/.pixi}/bin:$PATH"
cd "$(dirname "$0")"
# The caches are namespaced by graph generation; the shipped model was trained on _ctx6, and a run
# without this reads a different (probably absent) cache tree.
export MLGRAPH_NS="${MLGRAPH_NS:-_ctx6}"
# The GPU queue differs per machine (h100 on one login node, gpu/A6000 on the other), so pick the
# one this cluster actually has instead of hardcoding either; JINDDG_SLURM_Q overrides.
if [ -n "$(sinfo -h -p h100 -o '%P' 2>/dev/null)" ]; then
  Q="-p h100 --qos=cssb_h100"
else
  Q="-p gpu"
fi
Q="${JINDDG_SLURM_Q:-$Q}"
cmd="${1:-}"; shift || true
case "$cmd" in
  # Every knob goes through --set (the trainer takes only --config/--set/--run-name/--device).
  smoke)   srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -u -m jinddg.train.train_model_single_mut \
             --run-name smoke --set train.epochs=1 --set train.save_epoch_ckpts=false \
             --set wandb.enabled=false ;;
  train)   srun $Q --gres=gpu:1 -c 8 --mem=32G pixi run python -u -m jinddg.train.train_model_single_mut \
             --run-name "${1:-v1}" "${@:2}" ;;
  eval)    srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -u -m jinddg.evaluation.eval_dms \
             --ckpt "runs/${1:-v1}/best.pt" --split "${2:-both}" ;;
  *) echo "usage: bash run.slurm {smoke|train|eval} ..."; exit 1 ;;
esac
