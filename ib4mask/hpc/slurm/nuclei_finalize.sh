#!/usr/bin/env bash
set -euo pipefail

: "${MANIFEST:?Set MANIFEST to the portable manifest.json}"
: "${IB4MASK_IMAGE:?Set IB4MASK_IMAGE to the Apptainer image}"

module load apptainer
# shellcheck disable=SC1091
source /usr/local/current/apptainer/app_conf/sing_binds

apptainer exec --bind "$(dirname "$MANIFEST")" "$IB4MASK_IMAGE" \
  ib4-mask nuclei-finalize --manifest "$MANIFEST"
