# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Shared geometry math matching shaders/geometry/common.slang:
octahedral unit-normal codec, pinhole intrinsics, 5x5 Gaussian/Farid-Simoncelli
depth derivatives, and camera-space normal derivation."""

from __future__ import annotations

import cv2
import numpy as np

OCT_INVALID_SENTINEL = 2.0
GEOM_KERNEL_RADIUS = 2

# Must match GAUSS_S5 / GAUSS_D5 in shaders/geometry/common.slang.
GAUSS_S5 = np.array(
    [0.054488685, 0.244201342, 0.402619947, 0.244201342, 0.054488685],
    dtype=np.float32,
)
GAUSS_D5 = np.array(
    [-0.117899301, -0.264197914, 0.0, 0.264197914, 0.117899301],
    dtype=np.float32,
)

# Must match FARID_P5 / FARID_D5 in shaders/geometry/common.slang.
FARID_P5 = np.array(
    [0.037659, 0.249153, 0.426375, 0.249153, 0.037659],
    dtype=np.float32,
)
FARID_D5 = np.array(
    [-0.109604, -0.276691, 0.0, 0.276691, 0.109604],
    dtype=np.float32,
)


def camera_intrinsics(proj_matrix: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    """Return pixel-space ``(fx, fy, cx, cy)`` matching ``cameraIntrinsics`` in Slang."""
    fx = float(proj_matrix[0, 0]) * (0.5 * width)
    fy = float(proj_matrix[1, 1]) * (0.5 * height)
    cx = (1.0 + float(proj_matrix[0, 2])) * (0.5 * width)
    cy = (1.0 + float(proj_matrix[1, 2])) * (0.5 * height)
    return fx, fy, cx, cy


def oct_encode(normals: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Encode ``(..., 3)`` unit normals onto ``[-1, 1]^2``; invalid slots receive ``OCT_INVALID_SENTINEL``."""
    n = np.asarray(normals, dtype=np.float32)
    nx = n[..., 0]
    ny = n[..., 1]
    nz = n[..., 2]
    good = (nx * nx + ny * ny + nz * nz) > 1e-12
    if valid_mask is not None:
        good = good & np.asarray(valid_mask, dtype=bool)
    if not np.any(good):
        return np.full((*n.shape[:-1], 2), OCT_INVALID_SENTINEL, dtype=np.float32)

    inv_l1 = 1.0 / np.maximum(np.abs(nx) + np.abs(ny) + np.abs(nz), 1e-12)
    px = nx * inv_l1
    py = ny * inv_l1
    neg = nz < 0.0
    ox = np.where(neg, (1.0 - np.abs(py)) * np.where(px >= 0.0, 1.0, -1.0), px)
    oy = np.where(neg, (1.0 - np.abs(px)) * np.where(py >= 0.0, 1.0, -1.0), py)

    out = np.empty((*n.shape[:-1], 2), dtype=np.float32)
    out[..., 0] = np.where(good, ox, OCT_INVALID_SENTINEL)
    out[..., 1] = np.where(good, oy, OCT_INVALID_SENTINEL)
    return out


def oct_decode(encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode ``(..., 2)`` octahedral normals to ``(normals (..., 3), valid_mask (...))``."""
    e = np.asarray(encoded, dtype=np.float32)
    valid = (np.abs(e[..., 0]) <= 1.05) & (np.abs(e[..., 1]) <= 1.05)
    v = np.zeros((*e.shape[:-1], 3), dtype=np.float32)
    v[..., 0] = np.where(valid, e[..., 0], 0.0)
    v[..., 1] = np.where(valid, e[..., 1], 0.0)
    v[..., 2] = 1.0 - np.abs(v[..., 0]) - np.abs(v[..., 1])
    neg = valid & (v[..., 2] < 0.0)
    if np.any(neg):
        sign_xy = np.where(v[neg, :2] >= 0.0, 1.0, -1.0).astype(np.float32)
        v[neg, :2] = (1.0 - np.abs(v[neg, 1::-1])) * sign_xy
    norms = np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    v = np.where(valid[..., None], v / norms, 0.0)
    return v.astype(np.float32), valid


def normals_from_depth(
    depth: np.ndarray,
    proj_matrix: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    max_jump_ratio: float = 1.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute camera-space outward unit normals from a 2D depth map ``(H, W)`` using
    the exact 5x5 Gaussian derivative kernel and pinhole intrinsics of the GPU shader.

    Masks the 2-pixel frame border, invalid depth taps, and occlusion cliffs where
    ``max_tap / min_tap > max_jump_ratio`` so foreground/background steps do not invent
    spurious slanted normal bridges.
    """
    d = np.ascontiguousarray(depth, dtype=np.float32)
    h, w = d.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)
    mask_in = (d > 1e-5) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & (d > 1e-5))
    r = GEOM_KERNEL_RADIUS
    if h <= 2 * r or w <= 2 * r:
        return normals, np.zeros((h, w), dtype=bool)

    k5 = np.ones((2 * r + 1, 2 * r + 1), dtype=np.uint8)
    du_full = cv2.sepFilter2D(d, cv2.CV_32F, GAUSS_D5, GAUSS_S5, borderType=cv2.BORDER_CONSTANT)
    dv_full = cv2.sepFilter2D(d, cv2.CV_32F, GAUSS_S5, GAUSS_D5, borderType=cv2.BORDER_CONSTANT)
    valid_full = cv2.erode(mask_in.astype(np.uint8), k5, iterations=1, borderType=cv2.BORDER_CONSTANT).astype(bool)

    interior = (slice(r, h - r), slice(r, w - r))
    du = du_full[interior]
    dv = dv_full[interior]
    patch_valid = valid_full[interior]

    if max_jump_ratio > 0.0:
        d_min = cv2.erode(d, k5, iterations=1)[interior]
        d_max = cv2.dilate(d, k5, iterations=1)[interior]
        patch_valid = patch_valid & (d_max <= max_jump_ratio * np.maximum(d_min, 1e-5))

    fx, fy, cx, cy = camera_intrinsics(proj_matrix, w, h)
    ys_col = (np.arange(r, h - r, dtype=np.float32) + 0.5)[:, None]
    xs_row = (np.arange(r, w - r, dtype=np.float32) + 0.5)[None, :]
    d_center = d[r : h - r, r : w - r]
    nx = fx * du
    ny = fy * dv
    nz = -(d_center + (xs_row - cx) * du + (ys_col - cy) * dv)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)

    out_valid = np.zeros((h, w), dtype=bool)
    out_valid[r : h - r, r : w - r] = patch_valid
    normals[r : h - r, r : w - r, 0] = np.where(patch_valid, nx * inv_len, 0.0)
    normals[r : h - r, r : w - r, 1] = np.where(patch_valid, ny * inv_len, 0.0)
    normals[r : h - r, r : w - r, 2] = np.where(patch_valid, nz * inv_len, 0.0)
    return normals, out_valid


def sobel_edge_confidence(rgb_srgb: np.ndarray, *, floor: float = 0.05) -> np.ndarray:
    """DRGSplat Sobel gradient confidence ``1 - ||grad(I)|| / p99`` in ``[floor, 1]``.

    Downweights monocular predictions near sharp image edges where depth bleeding occurs.
    """
    rgb = np.asarray(rgb_srgb[..., :3], dtype=np.float32)
    luma = np.ascontiguousarray(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag = cv2.magnitude(gx, gy)
    scale = float(np.percentile(mag[::4, ::4] if mag.size >= 4096 else mag, 99.0))
    if scale <= 1e-6:
        return np.ones_like(luma, dtype=np.float32)
    norm_grad = np.clip(mag * (1.0 / scale), 0.0, 1.0)
    return np.clip(1.0 - norm_grad, floor, 1.0).astype(np.float32)


def pack_geometry_target(
    *,
    width: int,
    height: int,
    proj_matrix: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    normal: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    normal_valid_mask: np.ndarray | None = None,
    derive_normals_from_depth: bool = True,
    max_jump_ratio: float = 1.15,
) -> np.ndarray:
    """Pack ``(H, W, 4)`` float32 geometry target: ``(depth, confidence, oct_n.x, oct_n.y)``."""
    packed = np.zeros((height, width, 4), dtype=np.float32)
    packed[..., 2:] = OCT_INVALID_SENTINEL

    valid_d = np.zeros((height, width), dtype=bool)
    if depth is not None:
        d = np.asarray(depth, dtype=np.float32)
        assert d.shape == (height, width), f"depth shape {d.shape} != ({height}, {width})"
        valid_d = np.isfinite(d) & (d > 1e-5)
        packed[..., 0] = np.where(valid_d, d, 0.0)

    if confidence is not None:
        c = np.asarray(confidence, dtype=np.float32)
        assert c.shape == (height, width), f"confidence shape {c.shape} != ({height}, {width})"
        c = np.clip(np.where(np.isfinite(c), c, 0.0), 0.0, 1.0)
    else:
        c = np.ones((height, width), dtype=np.float32)

    if depth is not None:
        packed[..., 1] = np.where(valid_d, c, 0.0)
    else:
        packed[..., 1] = c

    if normal is not None:
        n = np.asarray(normal, dtype=np.float32)
        assert n.shape == (height, width, 3), f"normal shape {n.shape} != ({height}, {width}, 3)"
        n_valid = np.isfinite(n).all(axis=-1) & (np.linalg.norm(n, axis=-1) > 1e-4)
        if normal_valid_mask is not None:
            n_valid &= np.asarray(normal_valid_mask, dtype=bool)
        packed[..., 2:] = oct_encode(n, valid_mask=n_valid)
        if depth is None:
            packed[..., 1] = np.where(n_valid, c, 0.0)
    elif depth is not None and derive_normals_from_depth and proj_matrix is not None:
        derived_n, derived_valid = normals_from_depth(
            packed[..., 0], proj_matrix, valid_mask=valid_d & (packed[..., 1] > 0.0),
            max_jump_ratio=max_jump_ratio,
        )
        packed[..., 2:] = oct_encode(derived_n, valid_mask=derived_valid)

    return np.ascontiguousarray(packed, dtype=np.float32)
