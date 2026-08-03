# 04 Submit Slurm Jobs

First, create only the plan on the login node. Image processing has not started at this point.

```bash
export PROJECT_ROOT="$(pwd)"
export IB4MASK_IMAGE="${PROJECT_ROOT}/ib4mask-0.3.0.dev0.sif"
ib4-mask nuclei-plan \
  --input "${PROJECT_ROOT}/transfer/images" \
  --metadata "${PROJECT_ROOT}/transfer/metadata" \
  --project-inputs "${PROJECT_ROOT}/transfer/project_inputs" \
  --run-dir "${PROJECT_ROOT}/run"
ib4-mask manifest-info --manifest "${PROJECT_ROOT}/run/manifest.json" --field task_count
```

The Biowulf example is run by passing environment variables.

Before building the Apptainer image, run `python -m build` locally and stage `dist/ib4mask-0.3.0.dev0-py3-none-any.whl` together with the source. `verify_release_job.sh` fails explicitly without starting any processing if the wheel is absent.

```bash
export RUN_DIR="${PROJECT_ROOT}/run"
bash hpc/biowulf/submit_example.sh
```

The script submits a per-Retina Slurm array (default concurrency 10; 2 CPUs, 12 GB, 40 GB lscratch, and 6 hours per task), followed by a finalize job with an `afterany` dependency. `afterany` ensures that the validator runs even when a worker fails and explicitly identifies missing indexes. Adjust `--mem`, `--time`, and concurrency for the real dataset size, and record the job IDs and settings in the analysis record.

Use `squeue` to check status and do not poll more often than once every 120 seconds. Do not run the image-analysis workload directly on a login node.
