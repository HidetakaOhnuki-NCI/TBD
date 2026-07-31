from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from ib4mask.nucleus_finalize import finalize_nucleus_run
from ib4mask.nucleus_plan import create_nucleus_plan
from ib4mask.nucleus_readiness import inspect_nucleus_bundle
from ib4mask.nucleus_worker import run_nucleus_task


def test_generator_is_deterministic(tmp_path):
    from examples.synthetic_retina.generate import generate_synthetic_project

    first = generate_synthetic_project(tmp_path / "first")
    second = generate_synthetic_project(tmp_path / "second")
    first_files = sorted(path.relative_to(first.root) for path in first.root.rglob("*") if path.is_file())
    second_files = sorted(path.relative_to(second.root) for path in second.root.rglob("*") if path.is_file())
    assert first_files == second_files
    for relative in first_files:
        left, right = first.root / relative, second.root / relative
        if left.suffix.lower() == ".tif":
            assert np.array_equal(tifffile.imread(left), tifffile.imread(right))
        else:
            assert left.read_bytes() == right.read_bytes()

    expected = json.loads(Path("examples/synthetic_retina/expected/invariants.json").read_text(encoding="utf-8"))
    assert json.loads(first.invariants.read_text(encoding="utf-8")) == expected
    forbidden = (
        "control", "drug", "treatment", "vehicle", "foxo1", "cc90009", "cc-90009", "2026", "ohnuki"
    )
    assert not any(token in path.as_posix().lower() for path in first_files for token in forbidden)


def _normalized_bundle(bundle: Path) -> tuple[list[dict[str, str]], dict[str, object]]:
    with (bundle / "candidates" / "nuclei_features.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    project = json.loads((bundle / "project.json").read_text(encoding="utf-8"))
    return rows, project


def test_synthetic_plan_worker_finalize_is_order_independent(tmp_path):
    from examples.synthetic_retina.generate import generate_synthetic_project

    paths = generate_synthetic_project(tmp_path / "synthetic")
    bundles = []
    for run_name, order in (("run-a", (1, 0)), ("run-b", (0, 1))):
        manifest = create_nucleus_plan(
            input_dir=paths.images,
            metadata_dir=paths.metadata,
            project_inputs_dir=paths.project_inputs,
            run_dir=tmp_path / run_name,
        )
        for index in order:
            run_nucleus_task(manifest, index)
        result = finalize_nucleus_run(manifest)
        assert inspect_nucleus_bundle(result.output_dir).state == "ready"
        assert result.retina_count == 2
        assert result.nucleus_count >= 2
        bundles.append(_normalized_bundle(result.output_dir))
    assert bundles[0] == bundles[1]
