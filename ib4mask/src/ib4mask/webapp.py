from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile

from .annotations import (
    AnnotationDocument,
    Stroke,
    annotation_paths,
    load_annotation,
    rasterize_annotation,
    save_annotation,
)
from .preview_cache import generate_preview
from .nucleus_labels import NucleusLabelEvent, clear_label, load_current_labels, save_label
from .nucleus_model import predict_nuclei, train_nucleus_model
from .nucleus_readiness import inspect_project_nucleus_bundle
from .foxo1_rolling_ball_project import inspect_foxo1_rolling_ball_run
from .project import (
    AnnotationProject,
    all_selected_complete,
    save_project,
    set_annotation_status,
    set_selection,
)


def analysis_allowed(project: AnnotationProject) -> bool:
    return all_selected_complete(project)


def _ib4_results_ready(project: AnnotationProject) -> bool:
    root = Path(project.project_dir)
    if not (root / "per_retina_GMM_summary.csv").is_file():
        return False
    if not (root / "normalization_summary.csv").is_file():
        return False
    selected = [item for item in project.images if item.selected]
    if not selected:
        return False
    for item in selected:
        stem = item.name[: -len("_ch02.tif")] if item.name.lower().endswith("_ch02.tif") else Path(item.name).stem
        if not (root / "results" / f"{stem}_IB4_mask.tif").is_file():
            return False
        if not annotation_paths(item.name, root / "annotations").valid_roi.is_file():
            return False
    return True


def project_payload(project: AnnotationProject) -> dict[str, Any]:
    histograms = []
    for item in project.images:
        histogram = _histogram_path(project, item.image_id)
        if histogram.exists():
            histograms.append(
                {
                    "image_id": item.image_id,
                    "name": item.name,
                    "url": f"/histograms/{item.image_id}.png",
                }
            )
    ib4_ready = _ib4_results_ready(project)
    nuclei = inspect_project_nucleus_bundle(project.project_dir)
    foxo1_union = inspect_foxo1_rolling_ball_run(project.project_dir)
    return {
        "schema_version": project.schema_version,
        "analysis_allowed": analysis_allowed(project),
        "ib4_results_ready": ib4_ready,
        "nuclei_status": nuclei.state,
        "nuclei_status_detail": nuclei.detail,
        "nuclei_candidates_ready": nuclei.state == "ready",
        "foxo1_union_ready": foxo1_union.get("state") == "complete",
        "foxo1_union_status": foxo1_union.get("state", "not_started"),
        "foxo1_union_detail": foxo1_union.get("detail", "Not started"),
        "foxo1_union_output_dir": foxo1_union.get("output_dir"),
        "histograms": histograms,
        "images": [
            {
                "image_id": item.image_id,
                "name": item.name,
                "width": item.width,
                "height": item.height,
                "source_dtype": item.source_dtype,
                "selected": item.selected,
                "annotation_status": item.annotation_status,
                "preview_url": f"/preview/{item.image_id}.png",
            }
            for item in project.images
        ],
    }


def _histogram_path(project: AnnotationProject, image_id: str) -> Path:
    item = project.image(image_id)
    suffix = "_ch02.tif"
    stem = item.name[: -len(suffix)] if item.name.lower().endswith(suffix) else Path(item.name).stem
    return Path(project.project_dir) / "results" / "histograms" / f"{stem}_IB4_intensity_histogram.png"


def static_asset(name: str) -> bytes:
    if name not in {"index.html", "app.js", "style.css", "gallery.css", "nuclei.html", "nuclei.js", "nuclei.css"}:
        raise FileNotFoundError(name)
    return files("ib4mask").joinpath("static", name).read_bytes()


def _annotation_dir(project: AnnotationProject) -> Path:
    path = Path(project.project_dir) / "annotations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _candidate_rows(project: AnnotationProject) -> list[dict[str, Any]]:
    root = Path(project.project_dir) / "endothelial_nuclei"
    feature_path = root / "candidates" / "nuclei_features.csv"
    if not feature_path.exists():
        return []
    with feature_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = load_current_labels(project.project_dir)
    predictions: dict[str, dict[str, str]] = {}
    prediction_path = root / "candidates" / "nuclei_predictions.csv"
    if prediction_path.exists():
        with prediction_path.open(encoding="utf-8-sig", newline="") as stream:
            predictions = {
                f"{row['retina_id']}:{int(row['nucleus_id'])}": row for row in csv.DictReader(stream)
            }
    plane_counts: dict[str, int] = {}
    topology_required: dict[str, bool] = {}
    state_path = root / "project.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        plane_counts = {r["stack_id"]: len(r.get("planes", [])) for r in state.get("retinas", [])}
        topology_required = {
            r["stack_id"]: any(bool(p.get("ib4_qc_required")) for p in r.get("planes", []))
            for r in state.get("retinas", [])
        }
    approval_path = root / "topology_approvals.json"
    approved_topology = set()
    if approval_path.exists():
        approved_topology = set(json.loads(approval_path.read_text(encoding="utf-8")).get("approved_retinas", []))
    output = []
    for row in rows:
        retina_id, nucleus_id = row["retina_id"], int(row["nucleus_id"])
        key = f"{retina_id}:{nucleus_id}"
        prediction = predictions.get(key)
        heuristic = float(row.get("ib4_contact_fraction", 0.5) or 0.5)
        event = labels.get(key)
        output.append(
            {
                **row,
                "nucleus_id": nucleus_id,
                "plane_count": plane_counts.get(retina_id, 1),
                "topology_qc_required": topology_required.get(retina_id, False),
                "topology_approved": retina_id in approved_topology,
                "probability_endothelial": float(prediction["probability_endothelial"]) if prediction else heuristic,
                "prediction_source": prediction.get("source", "heuristic") if prediction else "heuristic",
                "predicted_label": prediction.get("predicted_label") if prediction else None,
                "label": event.label if event else None,
            }
        )
    return output


def _model_feature_rows(project: AnnotationProject) -> list[dict[str, Any]]:
    path = Path(project.project_dir) / "endothelial_nuclei" / "candidates" / "nuclei_features.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        {
            name: (value if name == "retina_id" else int(value) if name == "nucleus_id" else float(value))
            for name, value in row.items()
        }
        for row in rows
    ]


def _write_prediction_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(rows[0]) if rows else ["retina_id", "nucleus_id"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _review_preview_bytes(
    project: AnnotationProject,
    retina_id: str,
    view: str,
    z: int,
    selected_id: int | None,
) -> bytes:
    root = Path(project.project_dir) / "endothelial_nuclei"
    base_name = f"{retina_id}_nuclei_projection.png" if view == "projection" else f"{retina_id}_nuclei_z{z:02d}.png"
    base_path = root / "qc" / retina_id / base_name
    if not base_path.exists():
        raise FileNotFoundError("nucleus QC preview is not available")
    labels = tifffile.imread(root / "masks" / retina_id / f"{retina_id}_nuclei_labels.tif")
    label_plane = np.max(labels, axis=0) if view == "projection" else labels[z]
    rgb = np.asarray(Image.open(base_path).convert("RGB"), dtype=np.float32).copy()
    candidates = [row for row in _candidate_rows(project) if row["retina_id"] == retina_id]
    colors = {
        "Endothelial": np.array([40, 235, 105]),
        "Not endothelial": np.array([245, 65, 80]),
        "Uncertain": np.array([255, 210, 45]),
        None: np.array([30, 210, 235]),
    }
    for row in candidates:
        nucleus_id = int(row["nucleus_id"])
        mask = label_plane == nucleus_id
        if not np.any(mask):
            continue
        boundary = mask & ~ndi.binary_erosion(mask)
        label = row.get("label") or row.get("predicted_label")
        color = colors.get(label, colors[None])
        rgb[boundary] = rgb[boundary] * 0.15 + color * 0.85
        if selected_id == nucleus_id:
            selected = ndi.binary_dilation(boundary, iterations=2)
            rgb[selected] = rgb[selected] * 0.05 + np.array([255, 255, 255]) * 0.95
    from io import BytesIO

    buffer = BytesIO()
    Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _preview_path(project: AnnotationProject, image_id: str) -> Path:
    item = project.image(image_id)
    source = Path(item.path)
    suffix = "_ch02.tif"
    if not source.name.lower().endswith(suffix):
        raise ValueError(f"cannot resolve overlay for {source.name}: expected an _ch02.tif name")
    overlay = source.with_name(source.name[: -len(suffix)] + "_overlay.tif")
    if not overlay.is_file():
        raise ValueError(f"annotation overlay {overlay.name} was not found")
    try:
        with tifffile.TiffFile(overlay) as tif:
            shape = tif.series[0].shape
    except Exception as exc:
        raise ValueError(f"cannot read annotation overlay {overlay.name}: {exc}") from exc
    if len(shape) != 3 or shape[2] not in (3, 4):
        raise ValueError(
            f"annotation overlay {overlay.name} must be RGB or RGBA; got shape {shape}"
        )
    if tuple(shape[:2]) != (item.height, item.width):
        raise ValueError(
            f"annotation overlay {overlay.name} dimensions {shape[:2]} do not match "
            f"{source.name} dimensions {(item.height, item.width)}"
        )

    preview_dir = Path(project.project_dir) / "previews"
    path = preview_dir / f"{image_id}_overlay.png"
    metadata_path = preview_dir / f"{image_id}_overlay.json"
    stat = overlay.stat()
    fingerprint = {
        "source": str(overlay.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    cached_fingerprint = None
    if metadata_path.exists():
        try:
            cached_fingerprint = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if not path.exists() or cached_fingerprint != fingerprint:
        generate_preview(overlay, path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = metadata_path.with_suffix(".tmp.json")
        temporary.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
        temporary.replace(metadata_path)
    return path


def _document_from_payload(payload: dict[str, Any]) -> AnnotationDocument:
    data = dict(payload)
    data["input_mtime_ns"] = int(data["input_mtime_ns"])
    data["strokes"] = [Stroke(**stroke) for stroke in data.get("strokes", [])]
    return AnnotationDocument(**data)


def _document_payload(document: AnnotationDocument) -> dict[str, Any]:
    payload = asdict(document)
    # JavaScript Number cannot exactly represent Windows nanosecond timestamps.
    # Keep this identity field as decimal text across the browser boundary.
    payload["input_mtime_ns"] = str(document.input_mtime_ns)
    return payload


def _clamp_document_points(document: AnnotationDocument) -> None:
    for stroke in document.strokes:
        stroke.points = [
            [
                float(min(max(point[0], 0.0), document.image_width)),
                float(min(max(point[1], 0.0), document.image_height)),
            ]
            for point in stroke.points
        ]


def create_server(
    project: AnnotationProject,
    host: str = "127.0.0.1",
    port: int = 0,
    analysis_callback: Any | None = None,
    foxo1_union_callback: Any | None = None,
) -> ThreadingHTTPServer:
    analysis_state: dict[str, Any] = {
        "state": "idle",
        "stage": "Waiting to start",
        "progress": 0,
        "detail": "Complete all selected annotations to enable analysis.",
        "error": "",
    }
    analysis_lock = threading.Lock()
    persisted_union = inspect_foxo1_rolling_ball_run(project.project_dir)
    union_state: dict[str, Any] = {
        "state": persisted_union.get("state", "not_started"),
        "stage": "FOXO1 union results ready" if persisted_union.get("state") == "complete" else "Waiting to start",
        "progress": int(persisted_union.get("progress", 0)),
        "detail": persisted_union.get("detail", "Run after the per-Retina IB4 analysis is complete."),
        "error": "",
        "output_dir": persisted_union.get("output_dir", str(Path(project.project_dir) / "foxo1_rolling_ball_gmm_quantification")),
        "failed_retinas": persisted_union.get("failed_retinas", {}),
    }
    union_lock = threading.Lock()
    annotation_jobs: dict[str, dict[str, Any]] = {}
    annotation_lock = threading.Lock()

    def annotation_status(image_id: str) -> dict[str, Any]:
        with annotation_lock:
            return dict(
                annotation_jobs.get(
                    image_id,
                    {
                        "state": "idle",
                        "stage": "Waiting for completion",
                        "progress": 0,
                        "detail": "",
                        "error": "",
                    },
                )
            )

    def update_annotation_job(image_id: str, **changes: Any) -> None:
        with annotation_lock:
            current = annotation_jobs.setdefault(image_id, {})
            current.update(changes)

    def queue_annotation_job(image_id: str) -> bool:
        """Reserve one completion job, even if requests arrive simultaneously."""
        with annotation_lock:
            current = annotation_jobs.get(image_id, {})
            if current.get("state") in {"queued", "running"}:
                return False
            annotation_jobs[image_id] = {
                "state": "queued",
                "stage": "Annotation saved",
                "progress": 0,
                "detail": "Starting full-resolution mask generation.",
                "error": "",
            }
            return True

    def run_annotation_completion(
        image_id: str,
        document: AnnotationDocument,
        source_name: str,
    ) -> None:
        try:
            update_annotation_job(
                image_id,
                state="running",
                stage="Preparing full-resolution masks",
                progress=1,
                detail="The annotation is saved. Do not click Complete again.",
                error="",
            )

            def report(stage: str, completed: int, total: int) -> None:
                progress = min(95, max(1, int(round(completed * 95 / max(total, 1)))))
                update_annotation_job(
                    image_id,
                    state="running",
                    stage=stage,
                    progress=progress,
                    detail=f"Processed {completed} of {total} mask tiles.",
                )

            paths = rasterize_annotation(
                document,
                _annotation_dir(project),
                source_name,
                progress_callback=report,
            )
            update_annotation_job(
                image_id,
                state="running",
                stage="Validating effective retina ROI",
                progress=98,
                detail="Checking that the retina ROI contains analyzable pixels.",
            )
            valid = tifffile.memmap(paths.valid_roi)
            try:
                has_valid_pixels = bool(valid.any())
            finally:
                mmap = getattr(valid, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            if not has_valid_pixels:
                raise ValueError("completed annotation requires a nonempty valid retina ROI")
            set_annotation_status(project, image_id, "complete")
            save_project(project)
            update_annotation_job(
                image_id,
                state="complete",
                stage="Completed",
                progress=100,
                detail="All annotation masks were saved. Opening the next image.",
                error="",
            )
        except Exception as exc:
            update_annotation_job(
                image_id,
                state="failed",
                stage="Failed",
                detail="Mask generation did not complete. The saved strokes are retained.",
                error=f"{type(exc).__name__}: {exc}",
            )

    def run_analysis() -> None:
        try:
            def report(stage: str, completed: int, total: int, detail: str) -> None:
                percent = int(round(100 * completed / max(total, 1)))
                with analysis_lock:
                    previous = int(analysis_state.get("progress", 0))
                    analysis_state.update(
                        state="running",
                        stage=stage,
                        progress=max(previous, min(percent, 99)),
                        detail=detail,
                        error="",
                    )

            if analysis_callback is not None:
                analysis_callback(report)
            with analysis_lock:
                analysis_state.update(
                    state="complete",
                    stage="Analysis complete",
                    progress=100,
                    detail="All per-retina GMM outputs are ready.",
                    error="",
                )
        except Exception as exc:
            with analysis_lock:
                analysis_state.update(
                    state="failed",
                    stage="Analysis failed",
                    detail="The analysis stopped before all outputs were generated.",
                    error=f"{type(exc).__name__}: {exc}",
                )

    def run_foxo1_union(overwrite: bool) -> None:
        try:
            def report(stage: str, completed: int, total: int, detail: str) -> None:
                with union_lock:
                    previous = int(union_state.get("progress", 0))
                    percent = min(99, max(1, int(round(100 * completed / max(total, 1)))))
                    union_state.update(
                        state="running",
                        stage=stage,
                        progress=max(previous, percent),
                        detail=detail,
                        error="",
                    )

            if foxo1_union_callback is None:
                raise RuntimeError("FOXO1 union quantification callback is not configured")
            foxo1_union_callback(report, overwrite)
            with union_lock:
                union_state.update(
                    state="complete",
                    stage="FOXO1 union quantification complete",
                    progress=100,
                    detail="All selected Retina outputs and aggregate results are ready.",
                    error="",
                )
        except Exception as exc:
            persisted = inspect_foxo1_rolling_ball_run(project.project_dir)
            with union_lock:
                union_state.update(
                    state="failed",
                    stage="FOXO1 union quantification failed",
                    detail="Successful Retina outputs were retained and can be resumed.",
                    error=f"{type(exc).__name__}: {exc}",
                    failed_retinas=persisted.get("failed_retinas", {}),
                )
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(
                status,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in {"/", "/index.html"}:
                    self._send(200, static_asset("index.html"), "text/html; charset=utf-8")
                elif path == "/nuclei.html":
                    self._send(200, static_asset("nuclei.html"), "text/html; charset=utf-8")
                elif path in {"/app.js", "/style.css", "/gallery.css", "/nuclei.js", "/nuclei.css"}:
                    content_type = "text/javascript" if path.endswith(".js") else "text/css"
                    self._send(200, static_asset(path[1:]), content_type + "; charset=utf-8")
                elif path == "/api/project":
                    self._json(200, project_payload(project))
                elif path == "/api/analysis-status":
                    with analysis_lock:
                        self._json(200, dict(analysis_state))
                elif path == "/api/foxo1-union-status":
                    with union_lock:
                        self._json(200, dict(union_state))
                elif path == "/api/foxo1-union-results":
                    root = Path(project.project_dir) / "foxo1_rolling_ball_gmm_quantification"
                    summary = root / "retina_summary.csv"
                    if not summary.is_file():
                        self._json(404, {"error": "FOXO1 union results are not available"})
                    else:
                        with summary.open(encoding="utf-8-sig", newline="") as stream:
                            rows = list(csv.DictReader(stream))
                        for row in rows:
                            row["qc_url"] = f"/foxo1-union/qc/{row['retina_id']}.png"
                            row["histogram_url"] = f"/foxo1-union/histogram/{row['retina_id']}.png"
                        self._json(200, {"rows": rows, "output_dir": str(root.resolve())})
                elif path.startswith("/foxo1-union/qc/") and path.endswith(".png"):
                    retina_id = unquote(Path(path).stem)
                    root = Path(project.project_dir) / "foxo1_rolling_ball_gmm_quantification"
                    summary = root / "retina_summary.csv"
                    if not summary.is_file():
                        raise ValueError("FOXO1 union results are not available")
                    with summary.open(encoding="utf-8-sig", newline="") as stream:
                        valid_ids = {row["retina_id"] for row in csv.DictReader(stream)}
                    if retina_id not in valid_ids:
                        raise ValueError("unknown Retina id")
                    qc_path = root / "retinas" / retina_id / f"{retina_id}_FOXO1_IB4_union_QC.png"
                    if not qc_path.is_file():
                        raise FileNotFoundError("Retina QC image is not available")
                    self._send(200, qc_path.read_bytes(), "image/png")
                elif path.startswith("/foxo1-union/histogram/") and path.endswith(".png"):
                    retina_id = unquote(Path(path).stem)
                    root = Path(project.project_dir) / "foxo1_rolling_ball_gmm_quantification"
                    summary = root / "retina_summary.csv"
                    if not summary.is_file():
                        raise ValueError("FOXO1 union results are not available")
                    with summary.open(encoding="utf-8-sig", newline="") as stream:
                        valid_ids = {row["retina_id"] for row in csv.DictReader(stream)}
                    if retina_id not in valid_ids:
                        raise ValueError("unknown Retina id")
                    histogram_path = root / "retinas" / retina_id / f"{retina_id}_FOXO1_GMM_histogram.png"
                    if not histogram_path.is_file():
                        raise FileNotFoundError("Retina FOXO1 histogram is not available")
                    self._send(200, histogram_path.read_bytes(), "image/png")
                elif path == "/api/nuclei-status":
                    self._json(200, asdict(inspect_project_nucleus_bundle(project.project_dir)))
                elif path.startswith("/api/annotation-status/"):
                    image_id = path.rsplit("/", 1)[-1]
                    project.image(image_id)
                    self._json(200, annotation_status(image_id))
                elif path.startswith("/histograms/") and path.endswith(".png"):
                    image_id = Path(path).stem
                    histogram = _histogram_path(project, image_id)
                    if not histogram.exists():
                        self._json(404, {"error": "retina histogram is not available"})
                    else:
                        self._send(200, histogram.read_bytes(), "image/png")
                elif path.startswith("/preview/") and path.endswith(".png"):
                    image_id = Path(path).stem
                    self._send(200, _preview_path(project, image_id).read_bytes(), "image/png")
                elif path == "/api/nuclei/candidates":
                    model_dir = Path(project.project_dir) / "endothelial_nuclei" / "models"
                    versions = sorted(model_dir.glob("model_v*.json")) if model_dir.exists() else []
                    model_metadata = json.loads(versions[-1].read_text(encoding="utf-8")) if versions else None
                    self._json(
                        200,
                        {
                            "candidates": _candidate_rows(project),
                            "latest_model_version": versions[-1].stem if versions else None,
                            "model_metadata": model_metadata,
                        },
                    )
                elif path.startswith("/api/nuclei/preview/"):
                    retina_id = unquote(path.removeprefix("/api/nuclei/preview/"))
                    allowed = {str(row["retina_id"]) for row in _candidate_rows(project)}
                    if retina_id not in allowed:
                        raise ValueError("unknown Retina id")
                    query = parse_qs(parsed.query)
                    view = query.get("view", ["projection"])[0]
                    if view == "projection":
                        z = 0
                    else:
                        z = int(query.get("z", ["0"])[0])
                        if z < 0 or z > 999:
                            raise ValueError("invalid z index")
                    selected = query.get("nucleus_id", [None])[0]
                    selected_id = int(selected) if selected is not None else None
                    self._send(
                        200,
                        _review_preview_bytes(project, retina_id, view, z, selected_id),
                        "image/png",
                    )
                elif path.startswith("/api/annotation/"):
                    image_id = path.rsplit("/", 1)[-1]
                    item = project.image(image_id)
                    annotation = annotation_paths(item.name, _annotation_dir(project)).annotation_json
                    if annotation.exists():
                        self._json(200, _document_payload(load_annotation(annotation)))
                    else:
                        self._json(
                            200,
                            _document_payload(
                                AnnotationDocument(
                                    image_id=image_id,
                                    image_width=item.width,
                                    image_height=item.height,
                                    input_size=item.size,
                                    input_mtime_ns=item.mtime_ns,
                                    strokes=[],
                                )
                            ),
                        )
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:
                self._json(400, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
                if path == "/api/selection":
                    set_selection(project, payload["image_id"], bool(payload["selected"]))
                    save_project(project)
                    self._json(200, project_payload(project))
                elif path.startswith("/api/annotation/"):
                    image_id = path.rsplit("/", 1)[-1]
                    item = project.image(image_id)
                    document = _document_from_payload(payload)
                    if document.image_id != image_id:
                        raise ValueError("annotation image_id does not match URL")
                    expected_shape_and_size = (item.width, item.height, item.size)
                    actual_shape_and_size = (
                        document.image_width,
                        document.image_height,
                        document.input_size,
                    )
                    timestamp_delta = abs(document.input_mtime_ns - item.mtime_ns)
                    if actual_shape_and_size != expected_shape_and_size or timestamp_delta > 1024:
                        raise ValueError("annotation input identity does not match project")
                    # Canonicalize an old page's safely tolerated JS rounding.
                    document.input_mtime_ns = item.mtime_ns
                    _clamp_document_points(document)
                    if not document.complete:
                        raise ValueError("only Complete and next can save annotations")
                    paths = annotation_paths(item.name, _annotation_dir(project))
                    save_annotation(paths.annotation_json, document)
                    if not queue_annotation_job(image_id):
                        self._json(
                            HTTPStatus.CONFLICT,
                            {"error": "annotation mask generation is already running"},
                        )
                        return
                    set_annotation_status(project, image_id, "draft")
                    save_project(project)
                    threading.Thread(
                        target=run_annotation_completion,
                        args=(image_id, document, item.name),
                        daemon=True,
                    ).start()
                    self._json(
                        202,
                        {
                            "started": True,
                            "image_id": image_id,
                            "state": "queued",
                            "status_url": f"/api/annotation-status/{image_id}",
                        },
                    )
                    return
                elif path == "/api/analyze":
                    if not analysis_allowed(project):
                        self._json(HTTPStatus.CONFLICT, {"error": "all selected images must be complete"})
                    else:
                        with analysis_lock:
                            if analysis_state["state"] == "running":
                                self._json(HTTPStatus.CONFLICT, {"error": "analysis is already running"})
                                return
                            analysis_state.update(
                                state="running",
                                stage="Starting analysis",
                                progress=0,
                                detail="Preparing the per-retina GMM workflow.",
                                error="",
                            )
                        threading.Thread(target=run_analysis, daemon=True).start()
                        self._json(202, {"started": True})
                elif path == "/api/foxo1-union":
                    if not _ib4_results_ready(project):
                        self._json(HTTPStatus.CONFLICT, {"error": "completed IB4 analysis results are required"})
                        return
                    overwrite = payload.get("overwrite", False)
                    if type(overwrite) is not bool:
                        raise ValueError("overwrite must be Boolean")
                    with union_lock:
                        if union_state["state"] in {"queued", "running"}:
                            self._json(HTTPStatus.CONFLICT, {"error": "FOXO1 union quantification is already running"})
                            return
                        union_state.update(
                            state="queued",
                            stage="Starting FOXO1 union quantification",
                            progress=0,
                            detail="Validating selected Retina inputs.",
                            error="",
                        )
                    threading.Thread(target=run_foxo1_union, args=(overwrite,), daemon=True).start()
                    self._json(202, {"started": True, "status_url": "/api/foxo1-union-status"})
                elif path == "/api/nuclei/label":
                    event = NucleusLabelEvent(
                        retina_id=str(payload["retina_id"]),
                        nucleus_id=int(payload["nucleus_id"]),
                        label=payload["label"],
                        source="user",
                        timestamp=datetime.now(timezone.utc).isoformat(),
                    )
                    valid_keys = {f"{row['retina_id']}:{row['nucleus_id']}" for row in _candidate_rows(project)}
                    if event.key not in valid_keys:
                        raise ValueError("unknown nucleus id")
                    save_label(project.project_dir, event)
                    self._json(200, {"saved": True, "key": event.key, "label": event.label})
                elif path == "/api/nuclei/unlabel":
                    retina_id = str(payload["retina_id"])
                    nucleus_id = int(payload["nucleus_id"])
                    clear_label(
                        project.project_dir,
                        retina_id,
                        nucleus_id,
                        datetime.now(timezone.utc).isoformat(),
                    )
                    self._json(200, {"cleared": True, "key": f"{retina_id}:{nucleus_id}"})
                elif path == "/api/nuclei/train":
                    features = _model_feature_rows(project)
                    labels = load_current_labels(project.project_dir)
                    root = Path(project.project_dir) / "endothelial_nuclei"
                    artifact = train_nucleus_model(features, labels, root / "models")
                    predictions = predict_nuclei(artifact, features, labels)
                    _write_prediction_csv(root / "candidates" / "nuclei_predictions.csv", predictions)
                    self._json(200, {"trained": True, "model_version": artifact.version})
                elif path == "/api/nuclei/approve":
                    version = str(payload["model_version"])
                    if not re.fullmatch(r"model_v\d{3,}", version):
                        raise ValueError("invalid model version")
                    root = Path(project.project_dir) / "endothelial_nuclei"
                    if not (root / "models" / f"{version}.joblib").exists():
                        raise ValueError("model version does not exist")
                    destination = root / "approved_model.json"
                    temporary = destination.with_suffix(".json.tmp")
                    temporary.write_text(
                        json.dumps(
                            {"model_version": version, "approved_at": datetime.now(timezone.utc).isoformat()},
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    temporary.replace(destination)
                    self._json(200, {"approved": True, "model_version": version})
                elif path == "/api/nuclei/approve-topology":
                    retina_id = str(payload["retina_id"])
                    valid = {str(row["retina_id"]) for row in _candidate_rows(project)}
                    if retina_id not in valid:
                        raise ValueError("unknown Retina id")
                    destination = Path(project.project_dir) / "endothelial_nuclei" / "topology_approvals.json"
                    approved = set()
                    if destination.exists():
                        approved = set(json.loads(destination.read_text(encoding="utf-8")).get("approved_retinas", []))
                    approved.add(retina_id)
                    temporary = destination.with_suffix(".json.tmp")
                    temporary.write_text(
                        json.dumps({"approved_retinas": sorted(approved)}, indent=2), encoding="utf-8"
                    )
                    temporary.replace(destination)
                    self._json(200, {"approved": True, "retina_id": retina_id})
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)
