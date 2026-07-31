#!/usr/bin/env bash
set -euo pipefail

: "${RUN_DIR:?Set RUN_DIR to the portable nucleus run directory}"
: "${IB4MASK_IMAGE:?Set IB4MASK_IMAGE to the Apptainer image}"

# Biowulf's supported Apptainer bind configuration.
# shellcheck disable=SC1091
source /usr/local/current/apptainer/app_conf/sing_binds

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
manifest="$(readlink -f "${RUN_DIR}/manifest.json")"
MANIFEST="$manifest"
export MANIFEST IB4MASK_IMAGE
LOG_DIR="${LOG_DIR:-${RUN_DIR}/logs}"
mkdir -p "$LOG_DIR"

task_count="$(
  python3 - "$manifest" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    manifest = json.load(handle)
tasks = manifest.get("tasks")
if not isinstance(tasks, list):
    raise SystemExit("Manifest tasks must be a list")
print(len(tasks))
PY
)"
if [[ ! "$task_count" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid task count: $task_count" >&2
  exit 2
fi

array_job="$(
  sbatch --parsable \
    --array="0-$((task_count - 1))%10" \
    --cpus-per-task=2 --mem=12g --gres=lscratch:40 --time=06:00:00 \
    --output="${LOG_DIR}/nuclei-array-%A_%a.out" \
    --error="${LOG_DIR}/nuclei-array-%A_%a.err" \
    --export=ALL,MANIFEST="$MANIFEST",IB4MASK_IMAGE="$IB4MASK_IMAGE" \
    "$script_dir/../slurm/nuclei_array.sh"
)"

finalize_job="$(
  sbatch --parsable \
    --dependency="afterany:${array_job}" \
    --cpus-per-task=1 --mem=4g --time=01:00:00 \
    --output="${LOG_DIR}/nuclei-finalize-%j.out" \
    --error="${LOG_DIR}/nuclei-finalize-%j.err" \
    --export=ALL,MANIFEST="$MANIFEST",IB4MASK_IMAGE="$IB4MASK_IMAGE" \
    "$script_dir/../slurm/nuclei_finalize.sh"
)"

printf 'Submitted array job %s and finalize job %s\n' "$array_job" "$finalize_job"
printf '%s\n' 'Monitor no more often than every 120 seconds:'
printf '%s\n' 'while squeue -u "$USER"; do sleep 120; done'
