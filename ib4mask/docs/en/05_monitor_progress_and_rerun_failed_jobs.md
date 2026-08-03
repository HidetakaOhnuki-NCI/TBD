# 05 Monitor Progress and Rerun Failed Jobs

## Monitor progress

```bash
squeue -u "$USER"
# Wait at least 120 seconds before the next status check.
```

The main Slurm states are `PD` (pending), `R` (running), and `CG` (completing). Use `sacct` for accounting and root-cause investigation after completion, but not for high-frequency polling.

A Retina task is valid only when `run/tasks/<retina_id>/READY` is present. If finalization fails, resubmit only the failed `index` values reported in the error message.

```bash
export MANIFEST="${PROJECT_ROOT}/run/manifest.json"
export IB4MASK_IMAGE="${PROJECT_ROOT}/ib4mask-0.3.0.dev0.sif"
sbatch --array=<FAILED_INDEX_LIST> \
  --cpus-per-task=2 --mem=12g --gres=lscratch:40 --time=06:00:00 \
  --export=ALL,MANIFEST="$MANIFEST",IB4MASK_IMAGE="$IB4MASK_IMAGE" \
  hpc/slurm/nuclei_array.sh
```

Completed tasks are normally skipped. Use `ib4-mask nuclei-worker "$MANIFEST" --index <INDEX> --force` only when intentionally replacing a damaged task.

For `OUT_OF_MEMORY` or OOM failures, review the image dimensions and log for that Retina, then increase `--mem` incrementally. For `TIMEOUT`, increase the walltime (`--time`). Do not rerun every Retina unconditionally; record the cause, changed value, and rerun indexes. After rerunning workers, rebuild the bundle with `ib4-mask nuclei-finalize --manifest "$MANIFEST" --force` and confirm `ready` status with `ib4-mask nuclei-bundle-check`.
