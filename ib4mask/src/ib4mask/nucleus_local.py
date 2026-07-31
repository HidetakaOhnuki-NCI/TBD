from __future__ import annotations

from concurrent.futures import CancelledError, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .nucleus_finalize import FinalizeResult, finalize_nucleus_run, validate_task_output
from .nucleus_manifest import load_manifest, resolve_run_path
from .nucleus_worker import WorkerResult, run_nucleus_task


@dataclass(frozen=True)
class LocalRunResult:
    worker_results: tuple[WorkerResult, ...]
    finalized: FinalizeResult | None


class LocalRunError(RuntimeError):
    def __init__(self, failed_indices: tuple[int, ...], worker_results: tuple[WorkerResult, ...]):
        self.failed_indices = failed_indices
        self.worker_results = worker_results
        indices = ",".join(str(index) for index in failed_indices)
        super().__init__(f"nucleus worker task(s) failed: {indices}")


def run_nucleus_tasks_local(
    manifest_path: Path | str,
    workers: int = 1,
    force: bool = False,
    finalize: bool = True,
) -> LocalRunResult:
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")

    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    run_dir = resolve_run_path(manifest_path, manifest.run_dir)
    pending = []
    for task in sorted(manifest.tasks, key=lambda item: item.index):
        validation = validate_task_output(run_dir / "tasks" / task.retina_id, manifest, task)
        if force or validation.state != "valid":
            pending.append(task)

    results: list[WorkerResult] = []
    failures: set[int] = set()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_nucleus_task, manifest_path, task.index, force=force): task.index
            for task in pending
        }
        for future in as_completed(futures):
            index = futures[future]
            if future.cancelled():
                continue
            try:
                results.append(future.result())
            except CancelledError:
                continue
            except Exception:
                failures.add(index)
                for other in futures:
                    if not other.done():
                        other.cancel()

    ordered = tuple(sorted(results, key=lambda item: item.task_index))
    if failures:
        raise LocalRunError(tuple(sorted(failures)), ordered)
    finalized = finalize_nucleus_run(manifest_path, force=force) if finalize else None
    return LocalRunResult(worker_results=ordered, finalized=finalized)
