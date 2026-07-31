#!/usr/bin/env bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH --time=01:00:00
#SBATCH --gres=lscratch:20
#SBATCH --job-name=ib4mask-verify

set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to the staged ib4mask repository}"
cd "$PROJECT_ROOT"
module load singularity

bash -n hpc/slurm/*.sh hpc/biowulf/*.sh containers/*.sh environments/*.sh
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-${PROJECT_ROOT}/.singularity-cache}"
mkdir -p "$SINGULARITY_CACHEDIR"

wheel="${PROJECT_ROOT}/dist/ib4mask-0.3.0.dev0-py3-none-any.whl"
if [[ ! -f "$wheel" ]]; then
  printf 'Required wheel is missing: %s\n' "$wheel" >&2
  printf '%s\n' 'Build it before staging: python -m build' >&2
  exit 2
fi

image="${IB4MASK_SIF:-${PROJECT_ROOT}/ib4mask-0.3.0.dev0.sif}"
singularity build "$image" containers/Apptainer.def

module unload singularity
module load apptainer
# shellcheck disable=SC1091
source /usr/local/current/apptainer/app_conf/sing_binds
IB4MASK_SIF="$image" containers/verify_container.sh
