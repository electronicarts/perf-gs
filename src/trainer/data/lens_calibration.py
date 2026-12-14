# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fit cos^4 strength from training tracks. For learned per-camera vignetting, see
Deutsch et al., PPISP (2026), sec. 4.2, https://arxiv.org/abs/2601.18336.
"""
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np

from trainer.data.camera_models import CAMERA_MODELS_BY_NAME, DEFAULT_CAMERA_ADAPTERS, _extract_focal_pp, _perspective_dist_coeffs
from trainer.data.colmap import _find_sparse_dir, _parse_cameras_bin, _parse_images_bin


def _sample_tracks(features, intrinsics, image):
    xy, ids = features["xy"], features["id"]
    size = np.array([intrinsics["width"], intrinsics["height"]])
    center = [intrinsics["cx"], intrinsics["cy"]]
    focal = [intrinsics["fx"], intrinsics["fy"]]
    rays = (xy - center) / focal
    log_gain = (-2 / 2.2) * np.log1p(np.sum(rays * rays, axis=1))
    height, width = image.shape[:2]
    pixels = (xy * [width, height] / size - .5).astype(np.float32)
    radius = max(1., width / 720)
    inside = (np.minimum(pixels, [width - 1, height - 1] - pixels) > radius + 2).all(axis=1)
    active = np.flatnonzero(inside)
    if not len(active):
        return ids[:0], log_gain[:0], np.empty(0)
    offsets = np.array(list(product((-1, 0, 1), repeat=2)), np.float32) * radius
    kernel = np.array([1, 2, 1, 2, 4, 2, 1, 2, 1], np.float32)
    luma = np.array([.2126, .7152, .0722], np.float32)
    intensities = []
    # OpenCV remap addresses fewer than 32767 output rows at a time.
    for indices in np.array_split(active, (len(active) + 15999) // 16000):
        uv = pixels[indices, None, :] + offsets
        rgb = cv2.remap(image, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR)
        intensities.append(((rgb[..., :3] @ luma) @ kernel) / 16)
    intensity = np.concatenate(intensities)
    good = (intensity > .06) & (intensity < .93)
    kept = active[good]
    order = np.argsort(ids[kept])
    return ids[kept][order], log_gain[kept][order], np.log(intensity[good])[order]


def _contrasts(first, second, rng):
    # Each pair of shared landmarks cancels both exposures and the landmarks' reflectances.
    _, i, j = np.intersect1d(first[0], second[0], return_indices=True)
    if len(i) < 12:
        return None
    radii = first[1][i] - second[1][j]
    values = first[2][i] - second[2][j]
    order = np.argsort(radii)
    half = len(order) // 2
    count = min(half, 32)
    low = rng.choice(order[:half], count, replace=False)
    high = rng.choice(order[-half:], count, replace=False)
    x = radii[high] - radii[low]
    usable = x > .035
    return x[usable], (values[high] - values[low])[usable]


def fit_lens_strength(scene_dir: Path, train_images: dict[str, int], targets) -> tuple[float, int]:
    """Return the dimensionless strength and fit support, using native float sRGB targets."""
    sparse, fmt = _find_sparse_dir(scene_dir)
    if fmt != "bin" or not (sparse / "images.bin").is_file():
        return 0., 0
    names = sorted(train_images)
    samples = [names[i] for i in np.linspace(0, len(names) - 1, min(len(names), 28), dtype=int)]
    records = _parse_images_bin(sparse / "images.bin", set(samples))
    sensors = {r["camera_id"] for r in records if r["name"] in train_images}
    cameras = _parse_cameras_bin(sparse / "cameras.bin")
    if len(cameras) != 1 or sensors != cameras.keys():
        return 0., 0
    cam = cameras[sensors.pop()]
    if CAMERA_MODELS_BY_NAME[cam.model_name].family not in ("pinhole", "perspective_distorted"):
        return 0., 0
    if not cam.is_pinhole:
        # Map raw COLMAP tracks into the rectified target coordinates used for training.
        views = []
        tracks = {r["name"]: r["tracks"] for r in records if "tracks" in r}
        fx, fy, cx, cy = _extract_focal_pp(cam)
        K = np.array([[fx, 0, cx - .5], [0, fy, cy - .5], [0, 0, 1]], dtype=np.float64)
        dist = _perspective_dist_coeffs(cam)
        for name in samples:
            if name not in tracks:
                continue
            image = targets[train_images[name]]
            height, width = image.shape[:2]
            downsample = max(1, round(cam.width / width))
            spec = DEFAULT_CAMERA_ADAPTERS.expand_camera(cam, downsample=downsample)[0]
            xy = tracks[name]["xy"]
            rays = cv2.undistortPoints((xy - .5).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
            sx, sy = width / spec.width, height / spec.height
            rectified = np.column_stack(((rays[:, 0] * spec.fx + spec.cx) * sx,
                                         (rays[:, 1] * spec.fy + spec.cy) * sy))
            intrinsics = {"width": width, "height": height, "fx": spec.fx * sx,
                          "fy": spec.fy * sy, "cx": spec.cx * sx, "cy": spec.cy * sy}
            views.append(_sample_tracks({"xy": rectified, "id": tracks[name]["id"]}, intrinsics, image))
    else:
        views = None
    fx = cam.params[0]
    fy = cam.params[0] if cam.model_name == "SIMPLE_PINHOLE" else cam.params[1]
    cx, cy = (cam.params[1], cam.params[2]) if cam.model_name == "SIMPLE_PINHOLE" else (cam.params[2], cam.params[3])
    intrinsics = {"width": cam.width, "height": cam.height, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    tracks = {r["name"]: r["tracks"] for r in records if "tracks" in r}
    if views is None:
        views = [_sample_tracks(tracks[n], intrinsics, targets[train_images[n]]) for n in samples if n in tracks]
    rng = np.random.default_rng(872)
    pairs = [pair for a, b in combinations(views, 2) if (pair := _contrasts(a, b, rng)) is not None]
    if not pairs:
        return 0., 0
    x = np.concatenate([p[0] for p in pairs])
    y = np.concatenate([p[1] for p in pairs])
    if len(x) < 60 or np.sum(x * x) < .1:
        return 0., len(x)
    strength = 0.
    for _ in range(8):
        weight = np.minimum(1., .05 / np.maximum(abs(y - x * strength), 1e-8))
        strength = np.clip((x @ (y * weight)) / (x @ (x * weight)), 0., 2.)
    return float(strength), len(x)
