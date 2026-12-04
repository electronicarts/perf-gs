# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fine-detail metrics: a blurred render keeps less detail and matches the edges worse."""
from __future__ import annotations

import numpy as np

from trainer.common.metrics import detail_kept, gmsd, psnr


def _blur(image: np.ndarray) -> np.ndarray:
    return (image + np.roll(image, 1, 0) + np.roll(image, 1, 1) + np.roll(image, (1, 1), (0, 1))) / 4


def test_identical_images_are_perfect() -> None:
    image = np.random.default_rng(0).random((48, 64, 3)).astype(np.float32)
    assert detail_kept(image, image) == 1.0 and gmsd(image, image) == 0.0


def test_blur_loses_detail_and_edge_match() -> None:
    image = np.random.default_rng(1).random((48, 64, 3)).astype(np.float32)
    soft, softer = _blur(image), _blur(_blur(image))
    assert detail_kept(softer, image) < detail_kept(soft, image) < 1.0
    assert gmsd(softer, image) > gmsd(soft, image) > 0.0


def test_flat_photo_does_not_divide_by_zero() -> None:
    flat = np.full((8, 8, 3), 0.5, np.float32)
    assert detail_kept(flat, flat) == 1.0
    assert np.isfinite(psnr(flat * 0.9, flat))
