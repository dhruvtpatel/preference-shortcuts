#!/bin/bash
set -euo pipefail
grid=$1
shift
n=$(grep -cv '^\s*\(#\|$\)' "$grid")
mkdir -p logs
sbatch --array=1-"$n"%"${MAX_PARALLEL:-16}" --export=ALL,GRID="$grid" "$@" experiments/slurm/array.sbatch
