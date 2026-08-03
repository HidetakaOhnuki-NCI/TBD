# 02 Smoke Test with Synthetic Data

Before transferring real data, verify the complete workflow with a small, non-biological synthetic dataset.

```bash
export PROJECT_ROOT="$(pwd)"
python examples/synthetic_retina/generate.py "${PROJECT_ROOT}/synthetic_project"
ib4-mask nuclei-plan \
  --input "${PROJECT_ROOT}/synthetic_project/images" \
  --metadata "${PROJECT_ROOT}/synthetic_project/metadata" \
  --project-inputs "${PROJECT_ROOT}/synthetic_project/project_inputs" \
  --run-dir "${PROJECT_ROOT}/synthetic_run"
ib4-mask nuclei-run-local --manifest "${PROJECT_ROOT}/synthetic_run/manifest.json" --workers 2
ib4-mask nuclei-bundle-check "${PROJECT_ROOT}/synthetic_run/final/endothelial_nuclei"
```

If the final JSON ends with `"state": "ready"`, the planner, worker, finalizer, and readiness validation have all passed. Do not use synthetic data to assess scientific performance or justify threshold validity.
