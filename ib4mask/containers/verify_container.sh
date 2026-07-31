#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
image="${IB4MASK_SIF:-ib4mask-0.3.0.dev0.sif}"
apptainer exec "$image" ib4-mask self-check
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
apptainer exec --bind "$root:$root","$work:$work" "$image" \
  python "$root/examples/synthetic_retina/generate.py" "$work/synthetic"
apptainer exec --bind "$work:$work" "$image" ib4-mask nuclei-plan \
  --input "$work/synthetic/images" \
  --metadata "$work/synthetic/metadata" \
  --project-inputs "$work/synthetic/project_inputs" \
  --run-dir "$work/run"
apptainer exec --bind "$work:$work" "$image" ib4-mask nuclei-run-local \
  --manifest "$work/run/manifest.json" --workers 1
apptainer exec --bind "$work:$work" "$image" ib4-mask nuclei-bundle-check \
  "$work/run/final/endothelial_nuclei"
sha256sum "$image"
