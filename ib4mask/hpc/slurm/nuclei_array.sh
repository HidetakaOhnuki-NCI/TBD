#!/usr/bin/env bash
set -euo pipefail

: "${MANIFEST:?Set MANIFEST to the portable manifest.json}"
: "${IB4MASK_IMAGE:?Set IB4MASK_IMAGE to the Apptainer image}"
: "${SLURM_ARRAY_TASK_ID:?}"
: "${SLURM_JOB_ID:?SLURM_JOB_ID is required}"

module load apptainer
# shellcheck disable=SC1091
source /usr/local/current/apptainer/app_conf/sing_binds

scratch_root="${SCRATCH_ROOT:-${TMPDIR:-/tmp}}"
scratch="${scratch_root}/ib4mask-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$scratch"

apptainer exec --bind "$(dirname "$MANIFEST")" "$IB4MASK_IMAGE" \
  ib4-mask nuclei-worker "$MANIFEST" \
  --index "$SLURM_ARRAY_TASK_ID" --scratch-dir "$scratch"
