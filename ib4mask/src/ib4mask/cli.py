from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
from typing import Sequence
from uuid import uuid4
import webbrowser

from . import __version__
from .config import MaskConfig, validate_config
from .pipeline import run_batch
from .manual_pipeline import run_per_retina_analysis
from .nucleus_pipeline import prepare_nucleus_candidates
from .nucleus_manifest import load_manifest, manifest_hash, resolve_run_path
from .nucleus_finalize import finalize_nucleus_run
from .nucleus_local import LocalRunError, run_nucleus_tasks_local
from .nucleus_readiness import inspect_nucleus_bundle
from .nucleus_plan import create_nucleus_plan
from .nucleus_worker import run_nucleus_task
from .foxo1 import run_foxo1_project
from .foxo1_rolling_ball_project import run_foxo1_rolling_ball_project
from .project import create_or_load_project, load_project
from .qc import write_run_config
from .webapp import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create conservative ImageJ IB4 masks from ch02 TIFF files.",
    )
    parser.add_argument("input", nargs="?", default=".", help="Input directory or one ch02 TIFF")
    parser.add_argument("--output", help="Output directory (default: INPUT/IB4_mask_output)")
    parser.add_argument("--workers", type=int, default=2, help="Maximum image worker processes")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    parser.add_argument("--pixel-size-um", type=float, default=0.361103)
    parser.add_argument("--preview-target-um", type=float, default=1.45)
    parser.add_argument("--tile-size", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=192)
    parser.add_argument("--gmm-fit-sample-size", type=int, default=500_000)
    parser.add_argument("--gmm-clip-low", type=float, default=0.1)
    parser.add_argument("--gmm-clip-high", type=float, default=99.9)
    parser.add_argument("--gmm-min-posterior", type=float, default=0.60)
    parser.add_argument("--gmm-random-state", type=int, default=17)
    log_group = parser.add_mutually_exclusive_group()
    log_group.add_argument("--log", dest="gmm_use_log", action="store_true", help="Enable log1p before GMM")
    log_group.add_argument("--no-log", dest="gmm_use_log", action="store_false", help="Disable log1p before GMM (default)")
    parser.set_defaults(gmm_use_log=False)
    parser.add_argument("--debris-min-radius-um", type=float, default=12.0)
    parser.add_argument("--debris-min-area-um2", type=float, default=250.0)
    parser.add_argument("--peripheral-band-um", type=float, default=120.0)
    parser.add_argument("--optic-disc-protection-um", type=float, default=180.0)
    return parser


def build_manual_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manually annotate retina/debris and run one GMM per retina image.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-check", help="Verify the scientific Python runtime")

    bundle_check = commands.add_parser(
        "nuclei-bundle-check",
        help="Validate a finalized endothelial_nuclei review bundle",
    )
    bundle_check.add_argument("path", help="Finalized endothelial_nuclei directory")

    manifest_info = commands.add_parser("manifest-info", help="Print one validated manifest scalar")
    manifest_info.add_argument("--manifest", required=True, help="Portable nucleus manifest")
    manifest_info.add_argument(
        "--field",
        required=True,
        choices=("task_count", "manifest_hash", "config_hash"),
    )
    annotate = commands.add_parser("annotate", help="Open the local browser annotation app")
    annotate.add_argument("input", nargs="?", default=".")
    annotate.add_argument("--project", help="Project directory (default: INPUT/IB4_manual_project)")
    annotate.add_argument("--host", default="127.0.0.1")
    annotate.add_argument("--port", type=int, default=8765)
    annotate.add_argument("--no-browser", action="store_true")
    annotate.add_argument("--workers", type=int, default=2)
    annotate.add_argument("--tile-size", type=int, default=2048)
    annotate.add_argument("--normalization-samples", type=int, default=500_000)
    annotate.add_argument("--gmm-samples-per-image", type=int, default=200_000)
    annotate.add_argument("--gmm-components", type=int, default=3)
    annotate.add_argument("--overwrite", action="store_true")

    analyze = commands.add_parser("analyze", help="Analyze a completed annotation project")
    analyze.add_argument("project")
    analyze.add_argument("--workers", type=int, default=2)
    analyze.add_argument("--tile-size", type=int, default=2048)
    analyze.add_argument("--normalization-samples", type=int, default=500_000)
    analyze.add_argument("--gmm-samples-per-image", type=int, default=200_000)
    analyze.add_argument("--gmm-components", type=int, default=3)
    analyze.add_argument("--overwrite", action="store_true")

    nuclei = commands.add_parser(
        "nuclei-prepare",
        help="Prepare smoothed IB4 and DAPI nuclear candidates without changing annotations",
    )
    nuclei.add_argument("project")
    nuclei.add_argument("--input", help="ch00/ch01/ch02 TIFF directory (default: project input)")
    nuclei.add_argument("--metadata", help="Leica metadata directory (default: INPUT/MetaData)")

    plan = commands.add_parser(
        "nuclei-plan",
        help="Plan portable per-Retina nucleus tasks without processing images",
    )
    plan.add_argument("--input", required=True, help="ch00/ch01/ch02 TIFF directory")
    plan.add_argument("--metadata", required=True, help="Leica metadata directory")
    plan.add_argument(
        "--project-inputs",
        required=True,
        help="Portable project.json, annotations, results, and GMM summary directory",
    )
    plan.add_argument("--run-dir", required=True, help="Destination for portable plan files")

    worker = commands.add_parser(
        "nuclei-worker",
        help="Run one resumable nucleus task, validate its temporary output, and finalize the result",
    )
    worker.add_argument("manifest", help="Portable nucleus manifest")
    worker.add_argument("--index", required=True, type=int, help="Manifest task index")
    worker.add_argument(
        "--force",
        action="store_true",
        help="Replace a valid, corrupt, or incomplete existing task",
    )
    worker.add_argument("--scratch-dir", help="Optional task-local scratch root")

    finalize = commands.add_parser(
        "nuclei-finalize",
        help="Validate every nucleus task, then create the final review bundle from validated results",
    )
    finalize.add_argument("--manifest", required=True, help="Portable nucleus manifest")
    finalize.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing finalized endothelial_nuclei bundle",
    )

    local = commands.add_parser(
        "nuclei-run-local",
        help="Run portable nucleus tasks with bounded local processes",
    )
    local.add_argument("--manifest", required=True, help="Portable nucleus manifest")
    local.add_argument("--workers", type=int, default=1, help="Maximum worker processes")
    local.add_argument("--force", action="store_true", help="Reprocess all tasks and replace final output")
    local.add_argument("--no-finalize", action="store_true", help="Do not create the final review bundle")

    foxo1 = commands.add_parser(
        "foxo1-quantify",
        help="Quantify ch01 after explicit endothelial-nucleus model approval",
    )
    foxo1.add_argument("project")
    foxo1.add_argument("--input", help="ch00/ch01/ch02 TIFF directory (default: project input)")
    foxo1.add_argument("--metadata", help="Leica metadata directory (default: INPUT/MetaData)")
    return parser


def _manual_config(args: argparse.Namespace) -> MaskConfig:
    return validate_config(
        MaskConfig(
            max_workers=args.workers,
            tile_size=args.tile_size,
            overlap=min(192, max(0, args.tile_size // 8)),
            normalization_fit_sample_size=args.normalization_samples,
            global_samples_per_image=args.gmm_samples_per_image,
            global_gmm_components=args.gmm_components,
            gmm_use_log=True,
        )
    )


def _self_check() -> dict[str, object]:
    import numpy as np
    import scipy
    import skimage
    import sklearn
    from PIL import Image
    from sklearn.mixture import GaussianMixture
    import tifffile

    samples = np.asarray([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2], [10.0], [10.1], [10.2]])
    model = GaussianMixture(n_components=3, random_state=0, n_init=1).fit(samples)
    image = np.arange(16, dtype=np.uint16).reshape(4, 4)
    with tempfile.TemporaryDirectory(prefix="ib4mask-self-check-") as directory:
        path = Path(directory) / "smoke.tif"
        tifffile.imwrite(path, image)
        restored = tifffile.imread(path)
        if not np.array_equal(restored, image):
            raise RuntimeError("TIFF round-trip mismatch")
        Image.fromarray(restored).load()

    return {
        "status": "ok",
        "version": __version__,
        "gmm_components": int(model.means_.shape[0]),
        "dependencies": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "skimage": skimage.__version__,
            "sklearn": sklearn.__version__,
            "tifffile": tifffile.__version__,
        },
    }


def _run_manual(arguments: Sequence[str]) -> int:
    args = build_manual_parser().parse_args(list(arguments))
    if args.command == "self-check":
        print(json.dumps(_self_check(), sort_keys=True))
        return 0
    if args.command == "nuclei-bundle-check":
        readiness = inspect_nucleus_bundle(args.path)
        print(json.dumps(asdict(readiness), ensure_ascii=False, sort_keys=True))
        return 0 if readiness.state == "ready" else 1
    if args.command == "manifest-info":
        manifest = load_manifest(args.manifest)
        values = {
            "task_count": len(manifest.tasks),
            "manifest_hash": manifest_hash(manifest),
            "config_hash": manifest.config_hash,
        }
        print(values[args.field])
        return 0
    if args.command == "nuclei-run-local":
        try:
            result = run_nucleus_tasks_local(
                args.manifest,
                workers=args.workers,
                force=args.force,
                finalize=not args.no_finalize,
            )
        except LocalRunError as error:
            indices = ",".join(str(index) for index in error.failed_indices)
            print(f"Nucleus local run failed: failed_indices={indices}", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"Nucleus local run failed: {_exception_summary(error)}", file=sys.stderr)
            return 1
        output = "none" if result.finalized is None else str(result.finalized.output_dir)
        print(f"Nucleus local run complete: workers={len(result.worker_results)}; final={output}")
        return 0
    if args.command == "nuclei-finalize":
        try:
            result = finalize_nucleus_run(args.manifest, force=args.force)
        except Exception as error:
            print(f"Nucleus finalize failed: {_exception_summary(error)}", file=sys.stderr)
            return 1
        print(
            f"Nucleus bundle ready: retinas={result.retina_count}; "
            f"nuclei={result.nucleus_count}; output={result.output_dir}"
        )
        return 0
    if args.command == "nuclei-worker":
        try:
            result = run_nucleus_task(
                args.manifest,
                args.index,
                force=args.force,
                scratch_dir=args.scratch_dir,
            )
        except Exception as error:
            try:
                error_path = getattr(error, "error_path", None)
            except Exception:
                error_path = None
            if error_path is None:
                try:
                    error_path = _record_cli_worker_error(args.manifest, args.index, error)
                except Exception:
                    error_path = None
            display_path = "unavailable" if error_path is None else _one_line(str(error_path))
            original = _exception_summary(error)
            print(
                f"Nucleus task failed: error={display_path}; original={original}",
                file=sys.stderr,
            )
            return 1
        print(
            f"Nucleus task complete: index={result.task_index}; retina={result.retina_id}; "
            f"status={result.status}"
        )
        return 0
    if args.command == "nuclei-plan":
        manifest_path = create_nucleus_plan(
            input_dir=args.input,
            metadata_dir=args.metadata,
            project_inputs_dir=args.project_inputs,
            run_dir=args.run_dir,
        )
        task_count = len(load_manifest(manifest_path).tasks)
        print(f"Nucleus plan ready: tasks={task_count}; manifest={manifest_path.resolve()}")
        return 0
    if args.command == "nuclei-prepare":
        project = load_project(args.project)
        input_dir = Path(args.input or project.input_dir).resolve()
        metadata_dir = Path(args.metadata).resolve() if args.metadata else input_dir / "MetaData"
        result = prepare_nucleus_candidates(project, input_dir, metadata_dir)
        print(
            f"Nucleus candidates ready: retinas={result.retina_count}; "
            f"nuclei={result.nucleus_count}; output={result.output_dir}"
        )
        return 0
    if args.command == "foxo1-quantify":
        project = load_project(args.project)
        input_dir = Path(args.input or project.input_dir).resolve()
        metadata_dir = Path(args.metadata).resolve() if args.metadata else input_dir / "MetaData"
        result = run_foxo1_project(project, input_dir, metadata_dir)
        print(f"FOXO1 quantification ready: retinas={result.retina_count}; output={result.output_dir}")
        return 0
    config = _manual_config(args)
    if args.command == "analyze":
        project = load_project(args.project)
        result = run_per_retina_analysis(project, config, overwrite=args.overwrite)
        print(
            f"Per-retina analysis finished: successful={result.successful_images}; "
            f"failed={result.failed_images}; results={result.result_dir}"
        )
        return 0 if result.successful_images and not result.failed_images else 1

    input_dir = Path(args.input).resolve()
    project_dir = Path(args.project).resolve() if args.project else input_dir / "IB4_manual_project"
    project = create_or_load_project(input_dir, project_dir)

    def analyze_callback(progress_callback) -> None:
        result = run_per_retina_analysis(
            project,
            config,
            overwrite=args.overwrite,
            progress_callback=progress_callback,
        )
        if result.failed_images:
            raise RuntimeError(f"IB4 analysis failed for {result.failed_images} Retina image(s)")

    def foxo1_union_callback(progress_callback, overwrite: bool) -> None:
        source = Path(project.input_dir).resolve()
        run_foxo1_rolling_ball_project(
            project,
            source,
            source / "MetaData",
            overwrite=overwrite,
            progress_callback=progress_callback,
        )

    server = create_server(
        project,
        host=args.host,
        port=args.port,
        analysis_callback=analyze_callback,
        foxo1_union_callback=foxo1_union_callback,
    )
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"IB4 annotation app: {url}")
    print(f"Project: {project_dir}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _worker_fallback_error_path(manifest_path: Path | str, index: int) -> Path:
    path = Path(manifest_path).resolve()
    try:
        manifest = load_manifest(path)
        run_dir = resolve_run_path(path, manifest.run_dir)
        matches = [task for task in manifest.tasks if task.index == index]
        task_name = matches[0].retina_id if len(matches) == 1 else f"task-{index}"
        return run_dir / "tasks" / f"{task_name}.failed" / "error.json"
    except Exception:
        return path.parent / "tasks" / f"task-{index}.failed" / "error.json"


def _record_cli_worker_error(
    manifest_path: Path | str, index: int, error: Exception
) -> Path | None:
    payload = json.dumps(
        {
            "type": type(error).__name__,
            "message": str(error),
            "notes": list(getattr(error, "__notes__", ())),
        },
        sort_keys=True,
    ) + "\n"
    destinations: list[Path] = []
    try:
        destinations.append(_worker_fallback_error_path(manifest_path, index))
    except Exception:
        pass
    try:
        destinations.append(
            Path(tempfile.gettempdir())
            / "ib4mask-errors"
            / f"nuclei-worker-{index}-{uuid4().hex}.error.json"
        )
    except Exception:
        pass
    for destination in destinations:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(payload, encoding="utf-8")
            return destination.resolve()
        except Exception:
            continue
    return None


def _one_line(value: str) -> str:
    return value.replace("\r", r"\r").replace("\n", r"\n")


def _exception_summary(error: Exception) -> str:
    try:
        message = _one_line(str(error))
    except Exception:
        message = "<unprintable>"
    return f"{type(error).__name__}: {message}"


def _legacy_main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(arguments)
    input_path = Path(args.input)
    default_root = input_path.parent if input_path.is_file() else input_path
    output_dir = Path(args.output) if args.output else default_root / "IB4_mask_output"
    config = validate_config(
        MaskConfig(
            pixel_size_um=args.pixel_size_um,
            preview_target_um=args.preview_target_um,
            tile_size=args.tile_size,
            overlap=args.overlap,
            max_workers=args.workers,
            gmm_clip_low_percentile=args.gmm_clip_low,
            gmm_clip_high_percentile=args.gmm_clip_high,
            gmm_use_log=args.gmm_use_log,
            gmm_fit_sample_size=args.gmm_fit_sample_size,
            gmm_random_state=args.gmm_random_state,
            gmm_min_posterior=args.gmm_min_posterior,
            debris_min_radius_um=args.debris_min_radius_um,
            debris_min_area_um2=args.debris_min_area_um2,
            peripheral_band_um=args.peripheral_band_um,
            optic_disc_protection_um=args.optic_disc_protection_um,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(output_dir / "run_config.json", config, arguments, default_root, output_dir)
    rows = run_batch(input_path, output_dir, config, overwrite=args.overwrite)
    if not rows:
        print("No ch02 TIFF files found.", file=sys.stderr)
        return 1
    successes = sum(not bool(row.get("error")) for row in rows)
    reviews = sum(bool(row.get("needs_review")) for row in rows)
    print(f"Processed {len(rows)} image(s); successful={successes}; needs_review={reviews}")
    return 0 if successes else 1


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments and arguments[0] == "legacy-auto":
        return _legacy_main(arguments[1:])
    return _run_manual(arguments)
