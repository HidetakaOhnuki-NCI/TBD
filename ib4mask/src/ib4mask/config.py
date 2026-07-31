from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MaskConfig:
    pixel_size_um: float = 0.361103
    preview_target_um: float = 1.45
    tile_size: int = 2048
    overlap: int = 192
    background_sigma_um: float = 8.0
    local_window_um: float = 35.0
    min_object_um2: float = 8.0
    debris_min_radius_um: float = 12.0
    debris_radius_factor: float = 3.0
    debris_min_area_um2: float = 250.0
    peripheral_band_um: float = 120.0
    optic_disc_protection_um: float = 180.0
    max_auto_artifact_fraction: float = 0.10
    max_workers: int = 2
    gmm_clip_low_percentile: float = 0.1
    gmm_clip_high_percentile: float = 99.9
    gmm_use_log: bool = False
    gmm_fit_sample_size: int = 500_000
    gmm_random_state: int = 17
    gmm_min_posterior: float = 0.60
    sauvola_k: float = 0.12
    signal_floor: float = 0.035
    preview_max_dimension: int = 4096
    normalization_fit_sample_size: int = 500_000
    global_samples_per_image: int = 200_000
    global_gmm_components: int = 3

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def validate_config(config: MaskConfig) -> MaskConfig:
    if config.pixel_size_um <= 0 or config.preview_target_um <= 0:
        raise ValueError("pixel sizes must be positive")
    if config.tile_size < 64:
        raise ValueError("tile_size must be at least 64")
    if config.overlap < 0 or config.overlap >= config.tile_size:
        raise ValueError("overlap must be nonnegative and smaller than tile_size")
    if config.max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if not (
        0 <= config.gmm_clip_low_percentile
        < config.gmm_clip_high_percentile
        <= 100
    ):
        raise ValueError("GMM clip percentiles must satisfy 0 <= low < high <= 100")
    if config.gmm_fit_sample_size < 300:
        raise ValueError("gmm_fit_sample_size must be at least 300")
    if not 0 < config.gmm_min_posterior <= 1:
        raise ValueError("gmm_min_posterior must be in (0, 1]")
    if not 0 < config.max_auto_artifact_fraction < 1:
        raise ValueError("max_auto_artifact_fraction must be in (0, 1)")
    if not 0 <= config.sauvola_k <= 1:
        raise ValueError("sauvola_k must be between 0 and 1")
    if not 0 <= config.signal_floor < 1:
        raise ValueError("signal_floor must be between 0 and 1")
    if config.preview_max_dimension < 512:
        raise ValueError("preview_max_dimension must be at least 512")
    if config.normalization_fit_sample_size < 300:
        raise ValueError("normalization_fit_sample_size must be at least 300")
    if config.global_samples_per_image < 300:
        raise ValueError("global_samples_per_image must be at least 300")
    if config.global_gmm_components < 2:
        raise ValueError("global_gmm_components must be at least 2")
    return config
