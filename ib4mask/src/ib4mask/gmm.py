from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture

from .config import MaskConfig, validate_config

BACKGROUND = np.uint8(0)
VESSEL = np.uint8(1)
DEBRIS_CANDIDATE = np.uint8(2)


@dataclass(frozen=True)
class GmmDiagnostics:
    transformed_means: tuple[float, float, float]
    transformed_variances: tuple[float, float, float]
    weights: tuple[float, float, float]
    class_by_component: tuple[int, int, int]
    converged: bool
    n_iter: int
    background_has_largest_weight: bool
    minimum_adjacent_mean_separation: float
    mean_fit_posterior: float
    fit_pixel_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GmmModel:
    model: GaussianMixture
    class_by_component: np.ndarray
    clip_low: float
    clip_high: float
    use_log: bool
    diagnostics: GmmDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_low": self.clip_low,
            "clip_high": self.clip_high,
            "use_log": self.use_log,
            "diagnostics": self.diagnostics.to_dict(),
        }


@dataclass(frozen=True)
class GlobalGmmModel:
    model: GaussianMixture
    background_component: int
    positive_components: tuple[int, ...]
    ordered_components: tuple[int, ...]
    sample_counts: dict[str, int]
    total_fit_samples: int
    bic: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_components": int(self.model.n_components),
            "means": [float(v) for v in self.model.means_.reshape(-1)],
            "variances": [float(v) for v in self.model.covariances_.reshape(-1)],
            "weights": [float(v) for v in self.model.weights_],
            "background_component": self.background_component,
            "positive_components": list(self.positive_components),
            "ordered_components": list(self.ordered_components),
            "sample_counts": dict(self.sample_counts),
            "total_fit_samples": self.total_fit_samples,
            "bic": self.bic,
            "converged": bool(self.model.converged_),
            "n_iter": int(self.model.n_iter_),
        }


@dataclass(frozen=True)
class PerImageGmmModel:
    image_name: str
    model: GaussianMixture
    ordered_components: tuple[int, int, int]
    background_component: int
    middle_component: int
    strong_component: int
    fit_sample_count: int
    bic: float

    def to_dict(self) -> dict[str, Any]:
        means = self.model.means_.reshape(-1)
        variances = self.model.covariances_.reshape(-1)
        roles = ("background", "weak_ib4_positive", "strong_ib4_positive")
        return {
            "image_name": self.image_name,
            "n_components": 3,
            "components": [
                {
                    "component": int(component),
                    "role": role,
                    "mean": float(means[component]),
                    "variance": float(variances[component]),
                    "weight": float(self.model.weights_[component]),
                }
                for component, role in zip(self.ordered_components, roles, strict=True)
            ],
            "ordered_components": list(self.ordered_components),
            "background_component": self.background_component,
            "middle_component": self.middle_component,
            "strong_component": self.strong_component,
            "fit_sample_count": self.fit_sample_count,
            "bic": self.bic,
            "converged": bool(self.model.converged_),
            "n_iter": int(self.model.n_iter_),
        }


def _stable_seed(name: str, random_state: int) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "little") + random_state) % (2**32)


def fit_global_gmm(
    samples_by_image: dict[str, np.ndarray],
    n_components: int = 3,
    per_image_cap: int = 200_000,
    random_state: int = 17,
) -> GlobalGmmModel:
    if n_components < 2:
        raise ValueError("global GMM requires at least two components")
    if per_image_cap < n_components:
        raise ValueError("per_image_cap must be at least n_components")
    if not samples_by_image:
        raise ValueError("global GMM requires at least one image sample")

    balanced: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for name in sorted(samples_by_image):
        values = np.asarray(samples_by_image[name], dtype=np.float64).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size < n_components:
            raise ValueError(f"not enough normalized samples for {name}")
        if values.size > per_image_cap:
            rng = np.random.default_rng(_stable_seed(name, random_state))
            indices = rng.choice(values.size, per_image_cap, replace=False)
            values = values[indices]
        counts[name] = int(values.size)
        balanced.append(values)
    sample = np.concatenate(balanced).reshape(-1, 1)
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=5,
        max_iter=500,
        reg_covar=1e-6,
        random_state=random_state,
    )
    model.fit(sample)
    order = np.argsort(model.means_.reshape(-1))
    background = int(order[0])
    # Manual debris exclusion removes known artifacts first.  The two brightest
    # ordered components represent weak/strong IB4; additional lower components
    # remain background-like until explicitly reassigned in QC.
    positives = tuple(int(v) for v in order[-2:])
    return GlobalGmmModel(
        model=model,
        background_component=background,
        positive_components=positives,
        ordered_components=tuple(int(v) for v in order),
        sample_counts=counts,
        total_fit_samples=int(sample.shape[0]),
        bic=float(model.bic(sample)),
    )


def predict_global_ib4(
    normalized_values: np.ndarray,
    fitted: GlobalGmmModel,
) -> tuple[np.ndarray, np.ndarray]:
    shape = np.asarray(normalized_values).shape
    values = np.asarray(normalized_values, dtype=np.float64).reshape(-1, 1)
    probabilities = fitted.model.predict_proba(values)
    components = np.argmax(probabilities, axis=1)
    positive = np.isin(components, fitted.positive_components)
    confidence = np.max(probabilities, axis=1).astype(np.float32)
    return positive.reshape(shape), confidence.reshape(shape)


def fit_per_image_gmm(
    normalized_values: np.ndarray,
    image_name: str,
    sample_cap: int = 200_000,
    random_state: int = 17,
) -> PerImageGmmModel:
    values = np.asarray(normalized_values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if sample_cap < 3:
        raise ValueError("sample_cap must be at least 3")
    if values.size < 3:
        raise ValueError(f"not enough normalized samples for {image_name}")
    if values.size > sample_cap:
        rng = np.random.default_rng(_stable_seed(image_name, random_state))
        values = values[rng.choice(values.size, sample_cap, replace=False)]
    sample = values.reshape(-1, 1)
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=5,
        max_iter=500,
        reg_covar=1e-6,
        random_state=random_state,
    )
    model.fit(sample)
    order = tuple(int(value) for value in np.argsort(model.means_.reshape(-1)))
    return PerImageGmmModel(
        image_name=image_name,
        model=model,
        ordered_components=order,
        background_component=order[0],
        middle_component=order[1],
        strong_component=order[2],
        fit_sample_count=int(sample.shape[0]),
        bic=float(model.bic(sample)),
    )


def predict_strong_ib4(
    normalized_values: np.ndarray,
    fitted: PerImageGmmModel,
) -> tuple[np.ndarray, np.ndarray]:
    shape = np.asarray(normalized_values).shape
    values = np.asarray(normalized_values, dtype=np.float64).reshape(-1, 1)
    probabilities = fitted.model.predict_proba(values)
    components = np.argmax(probabilities, axis=1)
    positive = components == fitted.strong_component
    confidence = np.max(probabilities, axis=1).astype(np.float32)
    return positive.reshape(shape), confidence.reshape(shape)


def middle_to_strong_threshold(
    fitted: PerImageGmmModel,
    low: float,
    high: float,
) -> float:
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("threshold range must contain two finite increasing values")
    grid = np.linspace(float(low), float(high), 16_385)
    predicted = fitted.model.predict(grid.reshape(-1, 1))
    transitions = np.flatnonzero(
        (predicted[:-1] == fitted.middle_component)
        & (predicted[1:] == fitted.strong_component)
    )
    if transitions.size == 0:
        raise ValueError(
            f"per-image GMM has no middle-to-strong decision boundary for {fitted.image_name}"
        )
    left = float(grid[int(transitions[-1])])
    right = float(grid[int(transitions[-1]) + 1])
    for _ in range(60):
        midpoint = (left + right) / 2
        component = int(fitted.model.predict(np.array([[midpoint]]))[0])
        if component == fitted.strong_component:
            right = midpoint
        else:
            left = midpoint
    return (left + right) / 2


def _transform(values: np.ndarray, fitted: GmmModel) -> np.ndarray:
    transformed = np.clip(values, fitted.clip_low, fitted.clip_high).astype(
        np.float64,
        copy=False,
    )
    if fitted.use_log:
        transformed = np.log1p(transformed)
    return transformed


def fit_ib4_gmm(
    image: np.ndarray,
    config: MaskConfig | None = None,
    fit_mask: np.ndarray | None = None,
) -> GmmModel:
    config = validate_config(config or MaskConfig())
    if image.ndim != 2:
        raise ValueError("fit_ib4_gmm expects one 2D image")
    array = np.asarray(image)
    valid = np.isfinite(array)
    if fit_mask is not None:
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.shape != array.shape:
            raise ValueError("fit_mask must match the 2D image shape")
        valid &= fit_mask
    finite = array[valid]
    if finite.size < 300:
        raise ValueError("GMM fitting requires at least 300 finite pixels")

    clip_low, clip_high = (
        float(v)
        for v in np.percentile(
            finite,
            (config.gmm_clip_low_percentile, config.gmm_clip_high_percentile),
        )
    )
    if clip_high <= clip_low:
        raise ValueError("image does not contain enough intensity variation for a GMM")

    clipped = np.clip(finite, clip_low, clip_high).astype(np.float64, copy=False)
    if config.gmm_use_log:
        clipped = np.log1p(clipped)

    rng = np.random.default_rng(config.gmm_random_state)
    if clipped.size > config.gmm_fit_sample_size:
        indices = rng.choice(
            clipped.size,
            size=config.gmm_fit_sample_size,
            replace=False,
        )
        sample = clipped[indices]
    else:
        sample = clipped

    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=3,
        max_iter=300,
        reg_covar=1e-6,
        random_state=config.gmm_random_state,
    )
    model.fit(sample.reshape(-1, 1))

    means = model.means_.reshape(-1)
    order = np.argsort(means)
    class_by_component = np.empty(3, dtype=np.uint8)
    class_by_component[order] = np.array(
        [BACKGROUND, VESSEL, DEBRIS_CANDIDATE],
        dtype=np.uint8,
    )
    probabilities = model.predict_proba(sample.reshape(-1, 1))
    variances = model.covariances_.reshape(3)
    sorted_means = means[order]
    background_component = int(order[0])
    diagnostics = GmmDiagnostics(
        transformed_means=tuple(float(v) for v in means),
        transformed_variances=tuple(float(v) for v in variances),
        weights=tuple(float(v) for v in model.weights_),
        class_by_component=tuple(int(v) for v in class_by_component),
        converged=bool(model.converged_),
        n_iter=int(model.n_iter_),
        background_has_largest_weight=(
            background_component == int(np.argmax(model.weights_))
        ),
        minimum_adjacent_mean_separation=float(np.min(np.diff(sorted_means))),
        mean_fit_posterior=float(np.mean(np.max(probabilities, axis=1))),
        fit_pixel_count=int(finite.size),
    )
    return GmmModel(
        model=model,
        class_by_component=class_by_component,
        clip_low=clip_low,
        clip_high=clip_high,
        use_log=config.gmm_use_log,
        diagnostics=diagnostics,
    )


def classify_pixels_with_gmm(
    image: np.ndarray,
    fitted: GmmModel,
    chunk_size: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim != 2:
        raise ValueError("classify_pixels_with_gmm expects one 2D image")
    flat = np.asarray(image).reshape(-1)
    labels = np.empty(flat.size, dtype=np.uint8)
    confidence = np.empty(flat.size, dtype=np.float32)
    for start in range(0, flat.size, chunk_size):
        stop = min(flat.size, start + chunk_size)
        values = _transform(flat[start:stop], fitted).reshape(-1, 1)
        probabilities = fitted.model.predict_proba(values)
        components = np.argmax(probabilities, axis=1)
        labels[start:stop] = fitted.class_by_component[components]
        confidence[start:stop] = np.max(probabilities, axis=1).astype(np.float32)
    return labels.reshape(image.shape), confidence.reshape(image.shape)


def segment_ib4_with_gmm(
    image_array: np.ndarray,
    config: MaskConfig | None = None,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray:
    config = validate_config(config or MaskConfig())
    image = np.asarray(image_array)
    if image.ndim == 2:
        fitted = fit_ib4_gmm(image, config, fit_mask=fit_mask)
        labels, _ = classify_pixels_with_gmm(image, fitted)
        return labels == VESSEL
    if image.ndim == 3:
        if fit_mask is not None and np.asarray(fit_mask).shape != image.shape:
            raise ValueError("3D fit_mask must match the z-stack shape")
        result = np.empty(image.shape, dtype=bool)
        for z in range(image.shape[0]):
            plane_mask = None if fit_mask is None else np.asarray(fit_mask)[z]
            fitted = fit_ib4_gmm(image[z], config, fit_mask=plane_mask)
            labels, _ = classify_pixels_with_gmm(image[z], fitted)
            result[z] = labels == VESSEL
        return result
    raise ValueError("segment_ib4_with_gmm expects a 2D image or 3D z-stack")
