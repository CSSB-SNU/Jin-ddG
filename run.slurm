#!/usr/bin/env bash
# Convenience launchers for Jin-ddG (always go through SLURM).
# Env is managed by pixi; `pixi run` activates .pixi/envs/default.
#
#   bash run.slurm overfit      # tiny GPU overfit sanity run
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
Q="-p h100 --qos=cssb_h100"
cmd="${1:-}"; shift || true
case "$cmd" in
  overfit) srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.train.train_model_single_mut \
             --run-name overfit --max-graphs 20 --epochs 50 --no-alpha ;;
  train)   srun $Q --gres=gpu:1 -c 8 --mem=32G pixi run python -m jinddg.train.train_model_single_mut \
             --run-name "${1:-v1}" "${@:2}" ;;
  eval)    srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.evaluation.eval_dms \
             --ckpt "runs/${1:-v1}/best.pt" --split "${2:-both}" ;;
  *) echo "usage: bash run.slurm {overfit|train|eval} ..."; exit 1 ;;
esac
