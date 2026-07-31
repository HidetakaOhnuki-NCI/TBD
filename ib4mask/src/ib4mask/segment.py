from __future__ import annotations

import numpy as np

from .artifacts import DEBRIS, IRIS, UNCERTAIN
from .config import MaskConfig
from .gmm import DEBRIS_CANDIDATE, VESSEL, GmmModel, classify_pixels_with_gmm


def combine_gmm_and_artifacts(
    gmm_classes: np.ndarray,
    artifact_labels: np.ndarray,
) -> np.ndarray:
    if gmm_classes.shape != artifact_labels.shape:
        raise ValueError("GMM classes and artifact labels must have equal shapes")
    middle = gmm_classes == VESSEL
    high = gmm_classes == DEBRIS_CANDIDATE
    protected_or_uncertain_high = high & (
        (artifact_labels == 0) | (artifact_labels == UNCERTAIN)
    )
    accepted = middle | protected_or_uncertain_high
    confirmed_artifact = (artifact_labels == DEBRIS) | (artifact_labels == IRIS)
    return accepted & ~confirmed_artifact


def artifact_block(
    preview_labels: np.ndarray,
    scale: int,
    bounds: tuple[int, int, int, int],
) -> np.ndarray:
    y0, y1, x0, x1 = bounds
    yy = np.minimum(np.arange(y0, y1) // scale, preview_labels.shape[0] - 1)
    xx = np.minimum(np.arange(x0, x1) // scale, preview_labels.shape[1] - 1)
    return preview_labels[np.ix_(yy, xx)]


def segment_tile_with_gmm(
    tile: np.ndarray,
    fitted: GmmModel,
    artifact_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    classes, confidence = classify_pixels_with_gmm(tile, fitted)
    return combine_gmm_and_artifacts(classes, artifact_labels), confidence


def segment_full_image(
    image: np.ndarray,
    fitted: GmmModel,
    preview_artifacts: np.ndarray,
    preview_scale: int,
    config: MaskConfig,
    mask_output: np.ndarray,
    artifact_output: np.ndarray,
) -> dict[str, float | int]:
    if mask_output.shape != image.shape or artifact_output.shape != image.shape:
        raise ValueError("output arrays must match the source image shape")
    low_confidence_pixels = 0
    for y0 in range(0, image.shape[0], config.tile_size):
        y1 = min(image.shape[0], y0 + config.tile_size)
        for x0 in range(0, image.shape[1], config.tile_size):
            x1 = min(image.shape[1], x0 + config.tile_size)
            bounds = (y0, y1, x0, x1)
            artifacts = artifact_block(preview_artifacts, preview_scale, bounds)
            mask, confidence = segment_tile_with_gmm(
                np.asarray(image[y0:y1, x0:x1]),
                fitted,
                artifacts,
            )
            mask_output[y0:y1, x0:x1] = mask
            artifact_output[y0:y1, x0:x1] = artifacts
            low_confidence_pixels += int(
                np.count_nonzero(confidence < config.gmm_min_posterior)
            )
    return {
        "mask_pixels": int(np.count_nonzero(mask_output)),
        "low_confidence_pixels": low_confidence_pixels,
        "debris_pixels": int(np.count_nonzero(artifact_output == DEBRIS)),
        "iris_pixels": int(np.count_nonzero(artifact_output == IRIS)),
        "uncertain_pixels": int(np.count_nonzero(artifact_output == UNCERTAIN)),
    }
