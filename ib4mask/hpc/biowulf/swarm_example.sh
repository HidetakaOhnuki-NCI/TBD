#!/usr/bin/env bash
set -euo pipefail

# Example-only alternative to the Slurm array launcher. The array workflow is canonical.
: "${RUN_DIR:?Set RUN_DIR to the portable nucleus run directory}"
: "${IB4MASK_IMAGE:?Set IB4MASK_IMAGE to the Apptainer image}"

# shellcheck disable=SC1091
source /usr/local/current/apptainer/app_conf/sing_binds

manifest="${RUN_DIR}/manifest.json"
task_count="$(
  apptainer exec --bind "$(dirname "$manifest")" "$IB4MASK_IMAGE" \
    ib4-mask manifest-info --manifest "$manifest" --field task_count
)"
if [[ ! "$task_count" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid task count: $task_count" >&2
  exit 2
fi

commands="${RUN_DIR}/swarm-nuclei.commands"
: > "$commands"
for ((index = 0; index < task_count; index++)); do
  printf 'apptainer exec --bind %q %q ib4-mask nuclei-worker %q --index %q --scratch-dir "${TMPDIR:-/tmp}/ib4mask-${SLURM_JOB_ID:-swarm}-%s"\n' \
    "$(dirname "$manifest")" "$IB4MASK_IMAGE" "$manifest" "$index" "$index" >> "$commands"
done

swarm -f "$commands" -g 12 -t 2 --gres=lscratch:40 --time=06:00:00
printf '%s\n' 'After every swarm task succeeds, submit hpc/slurm/nuclei_finalize.sh separately.'
