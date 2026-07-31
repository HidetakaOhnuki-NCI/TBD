#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_name="${IB4MASK_CONDA_ENV:-ib4mask-paper}"
conda env create --name "$env_name" --file "$root/environments/environment.yml"
conda run --name "$env_name" python -m pip install --require-hashes \
  -r "$root/environments/requirements-linux-py312.lock.txt"
conda run --name "$env_name" python -m pip install --no-deps \
  "$root/dist/ib4mask-0.3.0.dev0-py3-none-any.whl"
conda run --name "$env_name" ib4-mask self-check
