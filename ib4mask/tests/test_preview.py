import numpy as np
from skimage.draw import disk

from ib4mask.config import MaskConfig
from ib4mask.preview import estimate_tissue_mask, make_preview


def test_make_preview_preserves_shape_mapping() -> None:
    image = np.arange(120 * 100, dtype=np.uint16).reshape(120, 100)

    preview = make_preview(
        image,
        pixel_size_um=0.5,
        config=MaskConfig(preview_target_um=2.0),
    )

    assert preview.scale == 4
    assert preview.image.shape == (30, 25)
    assert preview.image.dtype == image.dtype
    assert preview.clip_low < preview.clip_high
    assert 0.0 <= preview.display.min()
    assert preview.display.max() <= 1.0


def test_preview_keeps_raw_classification_intensities() -> None:
    image = np.array([[0, 100], [1000, 5000]], dtype=np.uint16)

    preview = make_preview(image, pixel_size_um=1.45, config=MaskConfig())

    assert np.array_equal(preview.image, image)
    assert preview.image[1, 1] == 5000


def test_tissue_mask_excludes_black_background_and_keeps_retina() -> None:
    image = np.zeros((240, 240), dtype=np.uint16)
    rr, cc = disk((120, 120), 80, shape=image.shape)
    image[rr, cc] = 800
    image[115:125, 45:195] = 4000

    preview = make_preview(image, pixel_size_um=1.45, config=MaskConfig())
    tissue = estimate_tissue_mask(preview)

    assert tissue[120, 120]
    assert tissue[70, 120]
    assert not tissue[0, 0]
    assert tissue.dtype == np.bool_


def test_tissue_mask_keeps_multiple_large_lobes() -> None:
    image = np.zeros((300, 300), dtype=np.uint16)
    rr1, cc1 = disk((100, 100), 55, shape=image.shape)
    rr2, cc2 = disk((210, 210), 55, shape=image.shape)
    image[rr1, cc1] = 1000
    image[rr2, cc2] = 1000

    tissue = estimate_tissue_mask(
        make_preview(image, pixel_size_um=1.45, config=MaskConfig())
    )

    assert tissue[100, 100]
    assert tissue[210, 210]
