#!/usr/bin/env bash
# Convenience launchers for Jin-ddG (always go through SLURM).
# Env is managed by pixi; `pixi run` activates .pixi/envs/default.
#
#   bash run.slurm overfit      # short sanity run (50 epochs, alpha off)
#   bash run.slurm train v1     # full GPU training run named "v1"
#   bash run.slurm eval v1 test # evaluate runs/v1/best.pt on the test split
#
# There are no prepare/splits/dmsmap targets: the cache builders (jinddg/data/) are not part of
# the shipped package -- jinddg/dataset.py reads the FoldX tree and builds its own features.
set -euo pipefail
# pixi is expected on PATH (or set PIXI_HOME); hardcoding an install prefix breaks on any other
# machine, which is the same reason the package carries no absolute paths.
command -v pixi >/dev/null || export PATH="${PIXI_HOME:-$HOME/.pixi}/bin:$PATH"
cd "$(dirname "$0")"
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
  # Every knob goes through --set (the trainer takes only --config/--set/--run-name/--device);
  # the old --max-graphs/--epochs/--no-alpha flags were never parsed, and train.max_graphs no
  # longer exists, so this is a short full-data run rather than a 20-graph one.
  overfit) srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.train.train_model_single_mut \
             --run-name overfit --set train.epochs=50 --set train.alpha=false \
             --set wandb.enabled=false ;;
  train)   srun $Q --gres=gpu:1 -c 8 --mem=32G pixi run python -m jinddg.train.train_model_single_mut \
             --run-name "${1:-v1}" "${@:2}" ;;
  eval)    srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.evaluation.eval_dms \
             --ckpt "runs/${1:-v1}/best.pt" --split "${2:-both}" ;;
  *) echo "usage: bash run.slurm {overfit|train|eval} ..."; exit 1 ;;
esac
