#!/usr/bin/env bash
# Convenience launchers for the EGNN pipeline (always go through SLURM).
# Env is managed by pixi; `pixi run` activates .pixi/envs/default.
#
#   bash run.slurm prepare      # augment all graphs (CPU array-ish, single node)
#   bash run.slurm splits       # build train/val/test split (login-node light)
#   bash run.slurm dmsmap       # build DMS node labels (login-node light)
#   bash run.slurm overfit      # tiny GPU overfit sanity run
#   bash run.slurm train v1     # full GPU training run named "v1"
#   bash run.slurm eval v1 test # evaluate runs/v1/best.pt on the test split
set -euo pipefail
# pixi is expected on PATH (or set PIXI_HOME); hardcoding an install prefix breaks on any other
# machine, which is the same reason the package carries no absolute paths.
command -v pixi >/dev/null || export PATH="${PIXI_HOME:-$HOME/.pixi}/bin:$PATH"
cd "$(dirname "$0")"
Q="-p h100 --qos=cssb_h100"
cmd="${1:-}"; shift || true
case "$cmd" in
  prepare) srun $Q -c 16 --mem=32G pixi run python -m jinddg.data_prep.prepare_graphs --procs 16 ;;
  splits)  pixi run python -m jinddg.data_prep.splits ;;
  dmsmap)  srun $Q -c 4 --mem=16G pixi run python -m jinddg.data_prep.dms_mapping --verbose ;;
  overfit) srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.training.train \
             --run-name overfit --max-graphs 20 --epochs 50 --no-alpha ;;
  train)   srun $Q --gres=gpu:1 -c 8 --mem=32G pixi run python -m jinddg.training.train \
             --run-name "${1:-v1}" "${@:2}" ;;
  eval)    srun $Q --gres=gpu:1 -c 4 --mem=16G pixi run python -m jinddg.evaluation.eval_dms \
             --ckpt "runs/${1:-v1}/best.pt" --split "${2:-both}" ;;
  *) echo "usage: bash run.slurm {prepare|splits|dmsmap|overfit|train|eval} ..."; exit 1 ;;
esac
