from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from ib4mask.nucleus_finalize import TaskValidation
from ib4mask.nucleus_worker import WorkerResult


def _install_fake_manifest(monkeypatch, module, tmp_path: Path, count: int = 4):
    tasks = tuple(SimpleNamespace(index=index, retina_id=f"retina_{index:03d}") for index in range(count))
    manifest = SimpleNamespace(tasks=tasks, run_dir=".", config_hash="config-hash")
    monkeypatch.setattr(module, "load_manifest", lambda _path: manifest)
    monkeypatch.setattr(module, "resolve_run_path", lambda _path, _relative: tmp_path)
    monkeypatch.setattr(
        module,
        "validate_task_output",
        lambda task_dir, loaded, task: TaskValidation(task.index, task.retina_id, "missing", ()),
    )
    monkeypatch.setattr(module, "ProcessPoolExecutor", ThreadPoolExecutor)
    return manifest


def test_local_run_bounds_concurrency_and_sorts_results(monkeypatch, tmp_path):
    from ib4mask import nucleus_local as local

    _install_fake_manifest(monkeypatch, local, tmp_path)
    lock = threading.Lock()
    active = 0
    maximum = 0

    def worker(_manifest, index, *, force=False, scratch_dir=None):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.02 * (4 - index))
        with lock:
            active -= 1
        return WorkerResult(index, f"retina_{index:03d}", "processed", tmp_path / str(index), index)

    finalized = object()
    monkeypatch.setattr(local, "run_nucleus_task", worker)
    monkeypatch.setattr(local, "finalize_nucleus_run", lambda manifest, force=False: finalized)

    result = local.run_nucleus_tasks_local(tmp_path / "manifest.json", workers=2)

    assert maximum == 2
    assert [item.task_index for item in result.worker_results] == [0, 1, 2, 3]
    assert result.finalized is finalized


def test_local_run_failure_prevents_finalize(monkeypatch, tmp_path):
    from ib4mask import nucleus_local as local

    _install_fake_manifest(monkeypatch, local, tmp_path, count=3)
    finalized = []

    def worker(_manifest, index, *, force=False, scratch_dir=None):
        if index == 1:
            raise RuntimeError("boom")
        return WorkerResult(index, f"retina_{index:03d}", "processed", tmp_path / str(index), index)

    monkeypatch.setattr(local, "run_nucleus_task", worker)
    monkeypatch.setattr(local, "finalize_nucleus_run", lambda *args, **kwargs: finalized.append(True))

    with pytest.raises(local.LocalRunError) as captured:
        local.run_nucleus_tasks_local(tmp_path / "manifest.json", workers=2)

    assert captured.value.failed_indices == (1,)
    assert finalized == []


def test_local_run_skips_valid_tasks_and_can_suppress_finalize(monkeypatch, tmp_path):
    from ib4mask import nucleus_local as local

    manifest = _install_fake_manifest(monkeypatch, local, tmp_path, count=3)
    monkeypatch.setattr(
        local,
        "validate_task_output",
        lambda task_dir, loaded, task: TaskValidation(
            task.index,
            task.retina_id,
            "valid" if task.index == 1 else "missing",
            (),
        ),
    )
    called = []
    monkeypatch.setattr(
        local,
        "run_nucleus_task",
        lambda _manifest, index, **kwargs: (
            called.append(index)
            or WorkerResult(index, manifest.tasks[index].retina_id, "processed", tmp_path / str(index), 0)
        ),
    )
    monkeypatch.setattr(local, "finalize_nucleus_run", lambda *args, **kwargs: pytest.fail("finalized"))

    result = local.run_nucleus_tasks_local(
        tmp_path / "manifest.json",
        workers=1,
        finalize=False,
    )

    assert called == [0, 2]
    assert result.finalized is None


@pytest.mark.parametrize("workers", [0, -1, True])
def test_local_run_rejects_invalid_worker_count(monkeypatch, tmp_path, workers):
    from ib4mask import nucleus_local as local

    with pytest.raises(ValueError, match="workers"):
        local.run_nucleus_tasks_local(tmp_path / "manifest.json", workers=workers)


def test_manifest_info_prints_exact_requested_scalar(monkeypatch, capsys):
    from ib4mask import cli

    manifest = SimpleNamespace(tasks=(object(), object()), config_hash="cfg")
    monkeypatch.setattr(cli, "load_manifest", lambda _path: manifest)
    monkeypatch.setattr(cli, "manifest_hash", lambda _manifest: "manifest")

    assert cli._run_manual(["manifest-info", "--manifest", "manifest.json", "--field", "task_count"]) == 0
    assert capsys.readouterr().out == "2\n"


def test_self_check_returns_json_ok(capsys):
    from ib4mask import cli

    assert cli._run_manual(["self-check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
