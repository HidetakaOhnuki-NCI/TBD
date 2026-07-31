#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -m build
apptainer build "${IB4MASK_SIF:-ib4mask-0.3.0.dev0.sif}" containers/Apptainer.def
