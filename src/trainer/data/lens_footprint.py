# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Conservative detection of a stable elliptical fisheye image boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LensFootprint:
    """Ellipse in normalized source-image coordinates (each axis scaled by image size)."""

    center_x: float
    center_y: float
    axis_x: float
    axis_y: float
    angle: float
    source_validity: np.ndarray | None = field(default=None, repr=False, compare=False)

    def contains(self, map_x: np.ndarray, map_y: np.ndarray, width: int, height: int) -> np.ndarray:
        x = (map_x + 0.5) / width - self.center_x
        y = (map_y + 0.5) / height - self.center_y
        c, s = np.cos(self.angle), np.sin(self.angle)
        u, v = c * x + s * y, -s * x + c * y
        valid = (u / self.axis_x) ** 2 + (v / self.axis_y) ** 2 <= 1.0
        if self.source_validity is not None:
            h, w = self.source_validity.shape
            sample_x = np.atleast_2d(((map_x + 0.5) * w / width - 0.5).astype(np.float32))
            sample_y = np.atleast_2d(((map_y + 0.5) * h / height - 0.5).astype(np.float32))
            support = cv2.remap(self.source_validity, sample_x, sample_y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE).reshape(valid.shape)
            valid &= support == 255
        return valid


def detect_lens_footprint(paths: Sequence[Path]) -> LensFootprint | None:
    """Fit a circular image boundary only when several frames support it.

    A stable dark border is only evidence of a lens footprint when it has four
    corner arcs and fits a centered ellipse. Ambiguous images are left alone.
    No pixel is excluded solely because it is dark in an individual image.
    """
    if len(paths) < 3:
        return None
    n = 1024
    peak = np.zeros((n, n), dtype=np.uint8)
    indices = np.linspace(0, len(paths) - 1, min(5, len(paths)), dtype=int)
    for i in indices:
        with Image.open(paths[int(i)]) as image:
            # Ignore EXIF orientation, matching COLMAP image decoding.
            image = image.convert('RGB').resize((n, n), Image.Resampling.BOX)
            peak = np.maximum(peak, np.asarray(image).max(axis=2))
    bright = peak > 8
    patch = n // 16
    corners = [bright[y:y + patch, x:x + patch].mean()
               for x, y in ((0, 0), (n - patch, 0), (0, n - patch), (n - patch, n - patch))]
    if max(corners) > 0.2 or bright[n//2-patch:n//2+patch, n//2-patch:n//2+patch].mean() < 0.8:
        return None
    edge_patches = (bright[:patch, n//2-patch:n//2+patch], bright[-patch:, n//2-patch:n//2+patch],
                    bright[n//2-patch:n//2+patch, :patch], bright[n//2-patch:n//2+patch, -patch:])
    if any(p.mean() < 0.6 for p in edge_patches):
        return None
    contours, _ = cv2.findContours(bright.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    points = max(contours, key=cv2.contourArea)[:, 0, :]
    points = points[(points[:, 0] > 3) & (points[:, 0] < n - 4)
                    & (points[:, 1] > 3) & (points[:, 1] < n - 4)].astype(np.float32)
    if len(points) < n // 2:
        return None
    (cx, cy), (diam_x, diam_y), angle_deg = cv2.fitEllipse(points)
    if (abs(cx - n / 2) > n * .1 or abs(cy - n / 2) > n * .1
            or min(diam_x, diam_y) < n * .8 or max(diam_x, diam_y) > n * 1.4
            or max(diam_x, diam_y) > min(diam_x, diam_y) * 1.2):
        return None
    angle = float(np.deg2rad(angle_deg))
    x, y = points[:, 0] - cx, points[:, 1] - cy
    c, s = np.cos(angle), np.sin(angle)
    radius = np.sqrt(((c*x + s*y) / (diam_x / 2))**2 + ((-s*x + c*y) / (diam_y / 2))**2)
    if float(np.quantile(np.abs(radius - 1), .95)) > .03:
        return None
    # Retain the shape of the stable dark border; an ellipse alone can leak
    # pixels where the physical boundary deviates from the fitted curve.
    dark = (peak <= 20).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    edge_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    outside = np.isin(labels, edge_labels[edge_labels != 0]).astype(np.uint8)
    outside = cv2.dilate(outside, np.ones((5, 5), np.uint8))
    # A dark region connected to an image edge can also be scene content.
    # If it reaches the central part of the image, the refinement is ambiguous.
    source_validity = None
    if not outside[n//4:3*n//4, n//4:3*n//4].any():
        source_validity = (1 - outside) * np.uint8(255)
    # Leave a small margin for the optical fringe and bilinear interpolation.
    return LensFootprint((cx + .5) / n, (cy + .5) / n,
                         (diam_x / 2 - 4) / n, (diam_y / 2 - 4) / n,
                         angle, source_validity)
