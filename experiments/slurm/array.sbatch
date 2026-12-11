#!/bin/bash
#SBATCH --job-name=prefshort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%A_%a.out

set -euo pipefail
source "${ENV_SCRIPT:-experiments/slurm/env.sh}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python experiments/run.py --grid "${GRID}:${SLURM_ARRAY_TASK_ID}" ${RUN_ARGS:-}
