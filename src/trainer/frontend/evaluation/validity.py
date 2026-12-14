# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Validity masks attached to reprojected views."""

import numpy as np

from trainer.data.validity import VALIDITY_ALPHA_THRESHOLD


def view_validity(entry, target: np.ndarray) -> np.ndarray | None:
    """Return the training validity mask, or None for an unmasked view."""
    remap = getattr(entry, 'remap', None)
    if remap is None or remap.valid_mask is None:
        return None
    if target.ndim != 3 or target.shape[-1] < 4:
        raise ValueError(f"masked view {entry.image_name!r} has no validity channel")
    return target[..., 3] >= VALIDITY_ALPHA_THRESHOLD
