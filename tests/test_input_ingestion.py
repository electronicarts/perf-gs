# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for flexible image ingestion: formats, distorted/fisheye COLMAP models,
360-degree equirectangular panoramas, group-aware holdout splits, panoramic rig SfM,
and safe archive extraction.
"""

from __future__ import annotations

import json
import struct
import tarfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from trainer.data.camera_models import (
    CAMERA_MODELS_BY_NAME,
    _project_fisheye_normalized,
)
from trainer.data.colmap import (
    _find_sparse_dir,
    load_colmap,
    load_colmap_image,
)
from trainer.data.image_io import iter_image_files, read_image_float32
from trainer.data.lens_calibration import fit_lens_strength
from trainer.data.panorama import (
    PanoramaConfig,
    PanoramaLayout,
    build_colmap_rig_config,
    compute_voronoi_masks,
    detect_panorama_folder,
    rotmat_to_quat_wxyz,
    virtual_views_for_panorama,
)
from trainer.data.targets import TargetDataset
from trainer.frontend.reconstruction import pipeline as recon_pl
from trainer.frontend.reconstruction.tools import ReconTools
from trainer.frontend.scene import holdout_split


# ---------------------------------------------------------------------------
# Helpers for synthetic ground-truth camera & panorama verification
# ---------------------------------------------------------------------------

def _ray_color(rays: np.ndarray) -> np.ndarray:
    """Smooth injective color encoding of unit rays (..., 3) in [0.1, 0.9]."""
    norm = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    return (0.5 + 0.4 * norm).astype(np.float32)


def _pinhole_camera_rays(proj: np.ndarray, width: int, height: int) -> np.ndarray:
    """Unit camera-frame rays for pixel centers of a pinhole Camera projection matrix."""
    fx = float(proj[0, 0]) * width * 0.5
    fy = float(proj[1, 1]) * height * 0.5
    cx = (float(proj[0, 2]) + 1.0) * width * 0.5
    cy = (float(proj[1, 2]) + 1.0) * height * 0.5
    xs = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    ys = (np.arange(height, dtype=np.float64) + 0.5 - cy) / fy
    gx, gy = np.meshgrid(xs, ys)
    rays = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays


def _write_colmap_scene_generic(
    root: Path,
    *,
    cameras: list[tuple[int, str, int, int, tuple[float, ...]]],
    images: list[tuple[int, tuple[float, float, float, float], tuple[float, float, float], int, str, np.ndarray]],
    binary: bool = False,
) -> Path:
    """Write a complete COLMAP text or binary scene with arbitrary camera models."""
    sparse = root / "sparse" / "0"
    img_dir = root / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    for _iid, _q, _t, _cid, name, rgb_f32 in images:
        out_path = img_dir / name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        u8 = np.clip(np.rint(rgb_f32 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_path)

    pts = [
        (1, 0.0, 0.0, 4.0, 200, 120, 80),
        (2, 1.0, 0.0, 4.0, 80, 200, 120),
        (3, 0.0, 1.0, 4.0, 120, 80, 200),
        (4, -1.0, -1.0, 5.0, 180, 180, 180),
    ]

    if not binary:
        cam_lines = [
            f"{cid} {model} {w} {h} " + " ".join(repr(float(p)) for p in params)
            for cid, model, w, h, params in cameras
        ]
        (sparse / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

        img_lines: list[str] = []
        for iid, (qw, qx, qy, qz), (tx, ty, tz), cid, name, _arr in images:
            img_lines.append(f"{iid} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {cid} {name}")
            img_lines.append("")
        (sparse / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

        pt_lines = [f"{pid} {x} {y} {z} {r} {g} {b} 0.0" for pid, x, y, z, r, g, b in pts]
        (sparse / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    else:
        with (sparse / "cameras.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(cameras)))
            for cid, model, w, h, params in cameras:
                spec = CAMERA_MODELS_BY_NAME[model]
                f.write(struct.pack("<iIQQ", cid, spec.model_id, w, h))
                f.write(struct.pack(f"<{len(params)}d", *params))
        with (sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(images)))
            for iid, (qw, qx, qy, qz), (tx, ty, tz), cid, name, _arr in images:
                f.write(struct.pack("<i4d3di", iid, qw, qx, qy, qz, tx, ty, tz, cid))
                f.write(name.encode("utf-8") + b"\x00")
                f.write(struct.pack("<Q", 0))
        with (sparse / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(pts)))
            rec = struct.Struct("<Q3d3BdQ")
            for pid, x, y, z, r, g, b in pts:
                f.write(rec.pack(pid, x, y, z, r, g, b, 0.0, 0))
    return root


def _synthesize_perspective_distorted_image(
    width: int, height: int, fx: float, fy: float, cx: float, cy: float, dist: np.ndarray
) -> np.ndarray:
    """Render an exact distorted perspective image encoding each pixel's true unit ray color."""
    K_cv = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pts, K_cv, dist).reshape(height, width, 2)
    rays = np.concatenate([undist, np.ones((height, width, 1), dtype=np.float64)], axis=-1)
    return _ray_color(rays)


def _synthesize_fisheye_image(
    model_name: str, width: int, height: int, fx: float, fy: float, cx: float, cy: float, extra: tuple[float, ...]
) -> np.ndarray:
    """Render an exact distorted fisheye/FOV image by Newton-inverting COLMAP's ImgFromCam."""
    xs = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    ys = (np.arange(height, dtype=np.float64) + 0.5 - cy) / fy
    xd_t, yd_t = np.meshgrid(xs, ys)
    # Fixed-point / damped Newton solve for normalized pinhole (u, v) s.t. ImgFromCam(u, v) = (xd_t, yd_t).
    u = xd_t.copy()
    v = yd_t.copy()
    eps = 1e-5
    for _ in range(12):
        px, py, _ = _project_fisheye_normalized(model_name, extra, u, v)
        ex = px - xd_t
        ey = py - yd_t
        px_u, py_u, _ = _project_fisheye_normalized(model_name, extra, u + eps, v)
        px_v, py_v, _ = _project_fisheye_normalized(model_name, extra, u, v + eps)
        j00 = (px_u - px) / eps
        j10 = (py_u - py) / eps
        j01 = (px_v - px) / eps
        j11 = (py_v - py) / eps
        det = j00 * j11 - j01 * j10
        safe = np.abs(det) > 1e-10
        inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)
        du = (j11 * ex - j01 * ey) * inv_det
        dv = (-j10 * ex + j00 * ey) * inv_det
        step = np.hypot(du, dv)
        clamp = np.where(step > 0.25, 0.25 / np.maximum(step, 1e-12), 1.0)
        u = np.clip(u - du * clamp, -4.0, 4.0)
        v = np.clip(v - dv * clamp, -4.0, 4.0)
    rays = np.stack([u, v, np.ones_like(u)], axis=-1)
    return _ray_color(rays)


def _synthesize_equirectangular_image(width: int, height: int) -> np.ndarray:
    """Render an exact 2:1 equirectangular image encoding each spherical ray's color."""
    xs = (np.arange(width, dtype=np.float64) + 0.5) / width
    ys = (np.arange(height, dtype=np.float64) + 0.5) / height
    u, v = np.meshgrid(xs, ys)
    theta = (2.0 * u - 1.0) * np.pi
    phi = (0.5 - v) * np.pi
    cos_p = np.cos(phi)
    rays = np.stack([cos_p * np.sin(theta), -np.sin(phi), cos_p * np.cos(theta)], axis=-1)
    return _ray_color(rays)


# ---------------------------------------------------------------------------
# Image I/O: formats, nested subfolders, decoders
# ---------------------------------------------------------------------------

def test_image_io_discovers_nested_and_modern_formats(tmp_path) -> None:
    (tmp_path / "collection_a").mkdir()
    (tmp_path / "collection_b" / "sub").mkdir(parents=True)
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "_recon_work").mkdir()

    arr = np.full((16, 24, 3), 180, dtype=np.uint8)
    for rel in ("collection_a/a.jpg", "collection_a/b.webp", "collection_b/c.bmp", "collection_b/sub/d.tiff", "e.png"):
        Image.fromarray(arr).save(tmp_path / rel)
    Image.fromarray(arr).save(tmp_path / ".hidden" / "skip.jpg")
    Image.fromarray(arr).save(tmp_path / "_recon_work" / "skip.png")
    (tmp_path / "notes.txt").write_text("ignore")

    found = [p.relative_to(tmp_path).as_posix() for p in iter_image_files(tmp_path)]
    assert found == ["collection_a/a.jpg", "collection_a/b.webp", "collection_b/c.bmp", "collection_b/sub/d.tiff", "e.png"]

    for rel in found:
        decoded = read_image_float32(tmp_path / rel)
        assert decoded.shape == (16, 24, 3)
        assert decoded.dtype == np.float32
        assert np.allclose(decoded, 180.0 / 255.0, atol=0.03)


def test_image_io_handles_palette_grayscale_and_rgba(tmp_path) -> None:
    pal = Image.fromarray(np.full((12, 16, 3), 128, dtype=np.uint8)).convert("P")
    pal.save(tmp_path / "palette.png")
    gray = Image.fromarray(np.full((12, 16), 200, dtype=np.uint8), mode="L")
    gray.save(tmp_path / "gray.png")
    rgba = Image.fromarray(np.full((12, 16, 4), [100, 150, 200, 128], dtype=np.uint8), mode="RGBA")
    rgba.save(tmp_path / "alpha.png")

    assert read_image_float32(tmp_path / "palette.png").shape == (12, 16, 3)
    assert read_image_float32(tmp_path / "gray.png").shape == (12, 16, 3)
    assert read_image_float32(tmp_path / "alpha.png", load_alpha=False).shape == (12, 16, 3)
    with_a = read_image_float32(tmp_path / "alpha.png", load_alpha=True)
    assert with_a.shape == (12, 16, 4)
    assert with_a[..., 3].mean() == pytest.approx(128.0 / 255.0, abs=0.01)


# ---------------------------------------------------------------------------
# Distorted & fisheye COLMAP camera models (text + binary + sub-pixel math)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    "model_name, params, dist_vec",
    [
        ("SIMPLE_RADIAL", (120.0, 80.0, 60.0, -0.18), np.array([-0.18, 0.0, 0.0, 0.0])),
        ("RADIAL", (120.0, 80.0, 60.0, -0.15, 0.04), np.array([-0.15, 0.04, 0.0, 0.0])),
        ("OPENCV", (120.0, 118.0, 79.0, 61.0, -0.14, 0.03, 0.002, -0.001),
         np.array([-0.14, 0.03, 0.002, -0.001])),
        ("FULL_OPENCV", (120.0, 120.0, 80.0, 60.0, -0.12, 0.02, 0.001, -0.001, 0.005, 0.01, 0.0, 0.0),
         np.array([-0.12, 0.02, 0.001, -0.001, 0.005, 0.01, 0.0, 0.0])),
    ],
)
def test_perspective_distorted_models_undistort_accurately(
    tmp_path, binary: bool, model_name: str, params: tuple[float, ...], dist_vec: np.ndarray
) -> None:
    w, h = 160, 120
    fx = params[0]
    fy = params[0] if model_name in ("SIMPLE_RADIAL", "RADIAL") else params[1]
    cx, cy = (params[1], params[2]) if model_name in ("SIMPLE_RADIAL", "RADIAL") else (params[2], params[3])
    distorted = _synthesize_perspective_distorted_image(w, h, fx, fy, cx, cy, dist_vec)

    scene = _write_colmap_scene_generic(
        tmp_path / f"{model_name}_{binary}",
        cameras=[(1, model_name, w, h, params)],
        images=[(1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "view0.png", distorted)],
        binary=binary,
    )
    ds = load_colmap(scene, downsample=1)
    assert ds.camera_models == (model_name,)
    entry = ds.images[0]
    assert entry.remap is not None
    uw, uh = entry.camera.image_size
    assert uw >= 64 and uh >= 48

    undistorted = load_colmap_image(entry, ds.image_dir, uw, uh)
    expected = _ray_color(_pinhole_camera_rays(entry.camera.proj_matrix, uw, uh))
    # Interior pixels must match exact pinhole rays to <1% (8-bit quantization + bilinear error).
    mae = float(np.abs(undistorted[2:-2, 2:-2] - expected[2:-2, 2:-2]).mean())
    assert mae < 0.01, f"{model_name} undistortion MAE too high: {mae}"


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    "model_name, params",
    [
        ("SIMPLE_FISHEYE", (95.0, 80.0, 60.0)),
        ("FISHEYE", (95.0, 93.0, 80.0, 60.0)),
        ("SIMPLE_RADIAL_FISHEYE", (95.0, 80.0, 60.0, -0.05)),
        ("RADIAL_FISHEYE", (95.0, 80.0, 60.0, -0.05, 0.01)),
        ("OPENCV_FISHEYE", (95.0, 94.0, 79.0, 61.0, -0.04, 0.01, -0.002, 0.0005)),
        ("FOV", (105.0, 105.0, 80.0, 60.0, 0.85)),
        ("THIN_PRISM_FISHEYE", (95.0, 95.0, 80.0, 60.0, -0.03, 0.01, 0.001, -0.001, 0.0, 0.0, 0.001, -0.001)),
    ],
)
def test_fisheye_and_fov_models_undistort_accurately(
    tmp_path, binary: bool, model_name: str, params: tuple[float, ...]
) -> None:
    w, h = 160, 120
    fx = params[0]
    fy = params[0] if model_name in ("SIMPLE_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE") else params[1]
    cx, cy = (
        (params[1], params[2])
        if model_name in ("SIMPLE_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE")
        else (params[2], params[3])
    )
    extra_start = 3 if model_name in ("SIMPLE_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE") else 4
    fisheye_img = _synthesize_fisheye_image(model_name, w, h, fx, fy, cx, cy, params[extra_start:])

    scene = _write_colmap_scene_generic(
        tmp_path / f"{model_name}_{binary}",
        cameras=[(1, model_name, w, h, params)],
        images=[(1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "fish0.png", fisheye_img)],
        binary=binary,
    )
    ds = load_colmap(scene, downsample=1)
    assert ds.camera_models == (model_name,)
    entry = ds.images[0]
    assert entry.remap is not None
    uw, uh = entry.camera.image_size
    assert uw >= 64 and uh >= 48

    undistorted = load_colmap_image(entry, ds.image_dir, uw, uh)
    expected = _ray_color(_pinhole_camera_rays(entry.camera.proj_matrix, uw, uh))
    mae = float(np.abs(undistorted[2:-2, 2:-2] - expected[2:-2, 2:-2]).mean())
    assert mae < 0.015, f"{model_name} undistortion MAE too high: {mae}"


def test_lens_calibration_skips_non_pinhole_binary_models(tmp_path) -> None:
    img = np.full((64, 128, 3), 0.5, dtype=np.float32)
    scene = _write_colmap_scene_generic(
        tmp_path / "equirect_bin",
        cameras=[(1, "EQUIRECTANGULAR", 128, 64, (128.0, 64.0))],
        images=[(1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "pano.png", img)],
        binary=True,
    )
    strength, count = fit_lens_strength(scene, {"pano.png": 0}, [img])
    assert strength == 0.0 and count == 0


# ---------------------------------------------------------------------------
# 360-degree equirectangular panorama ingestion, seam wrap & group holdout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    "layout, expected_faces",
    [
        (PanoramaLayout.CUBEMAP, 6),
        (PanoramaLayout.NO_NADIR, 5),
        (PanoramaLayout.HORIZON, 4),
        (PanoramaLayout.RINGS, 12),
    ],
)
def test_equirectangular_colmap_expands_with_exact_spherical_projection(
    tmp_path, binary: bool, layout: PanoramaLayout, expected_faces: int
) -> None:
    pw, ph = 512, 256
    pano = _synthesize_equirectangular_image(pw, ph)

    # Rotate panorama in world space by 37 degrees about Y to test view_matrix composition too.
    theta = np.deg2rad(37.0)
    qw, qy = float(np.cos(theta * 0.5)), float(np.sin(theta * 0.5))
    t_world = (1.5, -0.4, 2.2)

    scene = _write_colmap_scene_generic(
        tmp_path / f"pano_{layout}_{binary}",
        cameras=[(1, "EQUIRECTANGULAR", pw, ph, (float(pw), float(ph)))],
        images=[(1, (qw, 0.0, qy, 0.0), t_world, 1, "frame_000.png", pano)],
        binary=binary,
    )

    ds = load_colmap(scene, downsample=None, pano_layout=layout, pano_fov=90.0)
    assert ds.downsample == 1  # Equirectangular defaults to 1 so virtual faces keep crisp resolution.
    assert ds.camera_models == ("EQUIRECTANGULAR",)
    assert len(ds.images) == expected_faces

    # World-to-pano rotation from the original quaternion.
    R_pano_from_world = np.array([
        [np.cos(theta), 0.0, np.sin(theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(theta), 0.0, np.cos(theta)],
    ], dtype=np.float64)

    targets = TargetDataset(ds, *ds.max_image_size, use_alpha=False)
    assert len(targets.srgb) == expected_faces

    for entry, rendered in zip(ds.images, targets.srgb):
        assert entry.source_name == "frame_000.png"
        assert entry.source_group == "frame_000.png"
        w, h = entry.camera.image_size
        assert rendered.shape == (h, w, 3)

        # Rays in virtual camera frame -> rotate back to panorama frame via R_pano_from_world @ R_view.T.
        rays_cam = _pinhole_camera_rays(entry.camera.proj_matrix, w, h)
        R_view = entry.camera.view_matrix[:3, :3].astype(np.float64)
        R_cam_from_pano = R_view @ R_pano_from_world.T
        rays_pano = rays_cam @ R_cam_from_pano
        expected = _ray_color(rays_pano)

        # Even across the 360-degree seam (back face) and poles (up/down faces), MAE must be tiny.
        mae = float(np.abs(rendered - expected).mean())
        assert mae < 0.01, f"{layout}/{entry.image_name} spherical projection MAE too high: {mae}"


def test_group_aware_holdout_split_keeps_panorama_faces_together() -> None:
    groups = [f"pano_{p:02d}.jpg" for p in range(16) for _ in range(6)]
    test_idx, train_idx = holdout_split(len(groups), stride=8, holdout=True, groups=groups)
    test_groups = {groups[i] for i in test_idx}
    train_groups = {groups[i] for i in train_idx}
    # Zero panorama leakage between train and test.
    assert test_groups.isdisjoint(train_groups)
    assert test_groups == {"pano_00.jpg", "pano_08.jpg"}
    assert len(test_idx) == 12
    assert len(train_idx) == 14 * 6


def test_detect_panorama_folder_distinguishes_equirect_from_perspective(tmp_path) -> None:
    pano_dir = tmp_path / "panos"
    pano_dir.mkdir()
    Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(pano_dir / "p0.jpg")
    Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(pano_dir / "p1.jpg")
    assert detect_panorama_folder(pano_dir) is True

    persp_dir = tmp_path / "persp"
    persp_dir.mkdir()
    Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8)).save(persp_dir / "c0.jpg")
    assert detect_panorama_folder(persp_dir) is False


def test_rig_config_and_voronoi_masks_are_geometrically_valid() -> None:
    views = virtual_views_for_panorama(1024, 512, PanoramaConfig(PanoramaLayout.RINGS, 90.0))
    assert len(views) == 12
    rig = build_colmap_rig_config(views)
    cameras = rig[0]["cameras"]
    assert len(cameras) == 12
    assert cameras[0]["ref_sensor"] is True
    assert "cam_from_rig_rotation" not in cameras[0]
    for cam in cameras[1:]:
        assert "ref_sensor" not in cam
        q = np.array(cam["cam_from_rig_rotation"], dtype=np.float64)
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-9)
        assert cam["cam_from_rig_translation"] == [0.0, 0.0, 0.0]

    masks = compute_voronoi_masks(views)
    assert len(masks) == 12
    assert all(m.dtype == np.uint8 and (m == 255).any() for m in masks)


def test_rotmat_to_quat_roundtrips_arbitrary_orientations() -> None:
    rng = np.random.default_rng(7)
    for _ in range(20):
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        qw, qx, qy, qz = rotmat_to_quat_wxyz(Q)
        from trainer.data.colmap import _quat_wxyz_to_rotmat
        Q_back = _quat_wxyz_to_rotmat(np.array([qw, qx, qy, qz]))
        assert np.allclose(Q, Q_back, atol=1e-10)


# ---------------------------------------------------------------------------
# Mixed resolutions & aspect ratios (portrait + landscape)
# ---------------------------------------------------------------------------

def test_mixed_portrait_and_landscape_cameras_keep_native_aspect_ratios(tmp_path) -> None:
    portrait = np.full((120, 80, 3), [0.8, 0.2, 0.2], dtype=np.float32)
    landscape = np.full((72, 128, 3), [0.2, 0.8, 0.2], dtype=np.float32)
    scene = _write_colmap_scene_generic(
        tmp_path / "mixed_orient",
        cameras=[
            (1, "PINHOLE", 80, 120, (90.0, 90.0, 40.0, 60.0)),
            (2, "PINHOLE", 128, 72, (110.0, 110.0, 64.0, 36.0)),
        ],
        images=[
            (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "cam_p/001.png", portrait),
            (2, (1.0, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0), 2, "cam_l/002.webp", landscape),
        ],
        binary=True,
    )
    ds = load_colmap(scene, downsample=1)
    assert not ds.uniform_resolution
    assert ds.max_image_size == (128, 120)
    targets = TargetDataset(ds, *ds.max_image_size, use_alpha=False)
    by_name = {e.image_name: (e.camera.image_size, img.shape) for e, img in zip(ds.images, targets.srgb)}
    assert by_name["cam_l/002.webp"] == ((128, 72), (72, 128, 3))
    assert by_name["cam_p/001.png"] == ((80, 120), (120, 80, 3))


# ---------------------------------------------------------------------------
# Panoramic rig reconstruction pipeline (mocked COLMAP 4 CLI)
# ---------------------------------------------------------------------------

def test_reconstruct_auto_detects_360_panoramas_and_runs_rig_sfm(tmp_path, monkeypatch) -> None:
    pano_dir = tmp_path / "panos" / "images"
    pano_dir.mkdir(parents=True)
    pano = (_synthesize_equirectangular_image(512, 256) * 255).astype(np.uint8)
    Image.fromarray(pano).save(pano_dir / "0000.jpg")
    Image.fromarray(pano).save(pano_dir / "0001.jpg")

    fake_colmap = tmp_path / "colmap.exe"
    fake_colmap.write_text("")
    tools = ReconTools(colmap_bin=str(fake_colmap), tools_dir=tmp_path / "tools")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], _progress) -> int:
        calls.append(cmd)
        verb = cmd[1]
        if verb == "global_mapper":
            model = Path(cmd[cmd.index("--output_path") + 1]) / "0"
            model.mkdir(parents=True, exist_ok=True)
            (model / "cameras.bin").write_bytes(b"cam")
            (model / "images.bin").write_bytes(b"img")
            (model / "points3D.bin").write_bytes(b"pts")
        return 0

    monkeypatch.setattr(recon_pl, "_run", fake_run)
    monkeypatch.setattr(recon_pl, "gpu_flag", lambda _exe, _verb: "--FeatureExtraction.use_gpu")
    monkeypatch.setattr(recon_pl, "_supports_command", lambda _exe, verb: verb in ("rig_configurator", "global_mapper"))
    monkeypatch.setattr(recon_pl, "_supports_flag", lambda _exe, _verb, _flag: True)

    out = tmp_path / "recon_out"
    stages: list[str] = []
    res = recon_pl.reconstruct(
        tools, tmp_path / "panos", out,
        matcher="sequential",
        progress=lambda m: stages.append(m) if m.startswith("[stage]") else None,
        pano_layout="horizon",
        max_pano_face_size=128,
    )
    assert res == out
    assert [c[1] for c in calls] == [
        "feature_extractor", "rig_configurator", "sequential_matcher", "global_mapper"
    ]
    assert "--ImageReader.single_camera_per_folder" in calls[0]
    assert "--ImageReader.mask_path" in calls[0]
    assert "--FeatureMatching.rig_verification" in calls[2]
    assert "--GlobalMapper.refine_sensor_from_rig" in calls[3]
    assert stages == ["[stage] start", "[stage] panorama", "[stage] features",
                      "[stage] matching", "[stage] mapping", "[stage] arrange", "[stage] done"]
    # Nested virtual camera folders must be preserved in out/images/.
    assert (out / "images" / "pano_camera0" / "0000.jpg").is_file()
    assert (out / "images" / "pano_camera3" / "0001.jpg").is_file()
    assert _find_sparse_dir(out)[0] == out / "sparse" / "0"


def test_colmap_subprocess_limits_blas_and_worker_threads(monkeypatch) -> None:
    env = recon_pl._subprocess_env()
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"

    monkeypatch.setattr(recon_pl.os, "cpu_count", lambda: 64)
    assert recon_pl._colmap_num_threads() <= 16

    monkeypatch.setattr(
        recon_pl,
        "_probe_help",
        lambda _exe, _verb: (
            "  --FeatureMatching.num_threads arg (=-1)\n"
            "  --SequentialMatching.num_threads arg (=-1)\n"
        ),
    )
    assert recon_pl._thread_flags("fake_colmap", "sequential_matcher") == [
        "--FeatureMatching.num_threads", "16",
        "--SequentialMatching.num_threads", "16",
    ]


def test_panorama_reconstruct_falls_back_to_cpu_once_when_cuda_absent(tmp_path, monkeypatch) -> None:
    pano_dir = tmp_path / "panos"
    pano_dir.mkdir()
    pano = (_synthesize_equirectangular_image(512, 256) * 255).astype(np.uint8)
    Image.fromarray(pano).save(pano_dir / "0000.jpg")

    fake_colmap = tmp_path / "colmap.exe"
    fake_colmap.write_text("")
    tools = ReconTools(colmap_bin=str(fake_colmap), recon_cuda=True, tools_dir=tmp_path / "tools")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], _progress) -> int:
        calls.append(cmd)
        verb = cmd[1]
        # Simulate AMD / no-CUDA host: use_gpu=1 fails, use_gpu=0 succeeds.
        if "--FeatureExtraction.use_gpu" in cmd and cmd[cmd.index("--FeatureExtraction.use_gpu") + 1] == "1":
            return 1
        if verb == "global_mapper":
            model = Path(cmd[cmd.index("--output_path") + 1]) / "0"
            model.mkdir(parents=True, exist_ok=True)
            (model / "cameras.bin").write_bytes(b"cam")
        return 0

    monkeypatch.setattr(recon_pl, "_run", fake_run)
    monkeypatch.setattr(
        recon_pl,
        "gpu_flag",
        lambda _exe, verb: "--FeatureExtraction.use_gpu" if verb == "feature_extractor" else "--FeatureMatching.use_gpu",
    )
    monkeypatch.setattr(recon_pl, "_supports_command", lambda _exe, verb: verb in ("rig_configurator", "global_mapper"))
    monkeypatch.setattr(recon_pl, "_supports_flag", lambda _exe, _verb, _flag: True)
    monkeypatch.setattr(recon_pl, "_thread_flags", lambda _exe, verb: [f"--{verb}.num_threads", "16"])

    # Output inside source folder (exactly what the hub does: source / "reconstruction").
    out = pano_dir / "reconstruction"
    assert recon_pl.reconstruct(tools, pano_dir, out, matcher="exhaustive", pano_layout="horizon", max_pano_face_size=64) == out

    match_calls = [c for c in calls if c[1] == "exhaustive_matcher"]
    assert len(match_calls) == 1
    assert match_calls[0][-2:] == ["--FeatureMatching.use_gpu", "0"]
    assert "--exhaustive_matcher.num_threads" in match_calls[0]

    gm_calls = [c for c in calls if c[1] == "global_mapper"]
    assert len(gm_calls) == 1
    assert "--GlobalMapper.gp_use_gpu" in gm_calls[0]
    assert "--GlobalMapper.ba_ceres_use_gpu" in gm_calls[0]


def test_image_discovery_skips_nested_colmap_reconstruction_outputs(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    pano = np.zeros((256, 512, 3), dtype=np.uint8)
    Image.fromarray(pano).save(images / "0000.jpg")
    Image.fromarray(pano).save(images / "0001.jpg")

    # Simulate a completed hub reconstruction inside images/reconstruction/.
    recon_imgs = images / "reconstruction" / "images" / "pano_camera0"
    recon_imgs.mkdir(parents=True)
    (images / "reconstruction" / "sparse" / "0").mkdir(parents=True)
    Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8)).save(recon_imgs / "0000.jpg")

    found = [p.relative_to(images).as_posix() for p in iter_image_files(images)]
    assert found == ["0000.jpg", "0001.jpg"]
    assert detect_panorama_folder(images) is True


def test_reconstructed_pano_rig_defaults_to_downsample_1_and_groups_by_frame(tmp_path) -> None:
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    scene = _write_colmap_scene_generic(
        tmp_path / "pano_rig_recon",
        cameras=[
            (1, "SIMPLE_PINHOLE", 64, 64, (32.0, 32.0, 32.0)),
            (2, "SIMPLE_PINHOLE", 64, 64, (32.0, 32.0, 32.0)),
        ],
        images=[
            (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "pano_camera0/0000.jpg", img),
            (2, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2, "pano_camera1/0000.jpg", img),
            (3, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1, "pano_camera0/0001.jpg", img),
            (4, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2, "pano_camera1/0001.jpg", img),
        ],
        binary=True,
    )
    ds = load_colmap(scene, downsample=None)
    assert ds.downsample == 1
    assert ds.max_image_size == (64, 64)
    groups = [e.source_group for e in ds.images]
    test_idx, train_idx = holdout_split(len(ds.images), stride=2, holdout=True, groups=groups)
    assert {groups[i] for i in test_idx} == {"0000.jpg"}
    assert {groups[i] for i in train_idx} == {"0001.jpg"}


# ---------------------------------------------------------------------------
# Fetcher security & TartanAir COLMAP conversion
# ---------------------------------------------------------------------------

def test_extract_tar_safely_rejects_path_escape_and_symlinks(tmp_path) -> None:
    import sys
    scripts_data = str(Path(__file__).resolve().parents[1] / "scripts" / "data")
    if scripts_data not in sys.path:
        sys.path.insert(0, scripts_data)
    from _dataset_fetch import extract_tar_safely

    bad_escape = tmp_path / "escape.tar"
    with tarfile.open(bad_escape, "w") as tf:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 3
        tf.addfile(info, BytesIO(b"bad"))
    with pytest.raises(RuntimeError, match="escape"):
        extract_tar_safely(bad_escape, tmp_path / "stage1")

    bad_link = tmp_path / "link.tar"
    with tarfile.open(bad_link, "w") as tf:
        info = tarfile.TarInfo("sym")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(RuntimeError, match="unsafe tar entry"):
        extract_tar_safely(bad_link, tmp_path / "stage2")


def test_tartanair_converter_builds_loadable_equirectangular_colmap(tmp_path) -> None:
    import sys
    scripts_data = str(Path(__file__).resolve().parents[1] / "scripts" / "data")
    if scripts_data not in sys.path:
        sys.path.insert(0, scripts_data)
    from download_tartanair_pano import build_colmap_equirectangular_sparse

    scene = tmp_path / "tiny_pano"
    (scene / "images").mkdir(parents=True)
    (scene / "depth").mkdir(parents=True)
    pano = (_synthesize_equirectangular_image(256, 128) * 255).astype(np.uint8)
    depth = np.full((64, 128), 32, dtype=np.uint16)  # 32 / 8.0 = 4.0 m
    for i in range(2):
        Image.fromarray(pano).save(scene / "images" / f"{i:06d}.jpg")
        Image.fromarray(depth).save(scene / "depth" / f"{i:06d}.png")
    (scene / "poses.txt").write_text(
        "0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "1 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n",
        encoding="ascii",
    )
    (scene / "scene.json").write_text(json.dumps({
        "image_size": [256, 128],
        "depth_scale": 8.0,
        "frames": [
            {"source_frame": 0, "image_name": "000000.jpg", "depth_name": "000000.png"},
            {"source_frame": 1, "image_name": "000001.jpg", "depth_name": "000001.png"},
        ],
    }), encoding="utf-8")

    n_img, n_pts = build_colmap_equirectangular_sparse(scene, max_init_points=200)
    assert n_img == 2 and n_pts == 200
    ds = load_colmap(scene, downsample=1, pano_layout="horizon")
    assert ds.camera_models == ("EQUIRECTANGULAR",)
    assert len(ds.images) == 8
    assert ds.initial_points["means"].shape == (200, 3)


def test_thin_prism_five_views_mask_and_pose(tmp_path):
    from trainer.data.camera_models import ColmapCameraModel, five_fisheye_views

    model = ColmapCameraModel(1, 10, 'THIN_PRISM_FISHEYE', 200, 200,
                              (60., 60., 100., 100., 0., 0., 0., 0., 0., 0., 0., 0.))
    views = five_fisheye_views(model, 1, (None, None), None)
    assert [v.suffix for v in views[:5]] == ['_front', '_right', '_left', '_up', '_down']
    assert len(views) in (5, 6)
    for view in views:
        np.testing.assert_allclose(view.cam_from_source_R @ view.cam_from_source_R.T, np.eye(3), atol=1e-12)
        w, h = view.width, view.height
        x, y = w // 2, h // 2
        ray_view = np.array([(x + .5 - view.cx) / view.fx, (y + .5 - view.cy) / view.fy, 1.])
        ray = view.cam_from_source_R.T @ ray_view
        theta = np.arctan2(np.hypot(ray[0], ray[1]), ray[2])
        expected = ray[:2] * theta / np.hypot(ray[0], ray[1])
        np.testing.assert_allclose([view.remap.map_x[y, x], view.remap.map_y[y, x]],
                                   60 * expected + 99.5, atol=1e-5)
        image = view.remap.apply(np.ones((200, 200, 3), np.float32))
        np.testing.assert_array_equal(image[..., 3], view.remap.valid_mask)
    assert any(np.any(~v.remap.valid_mask) for v in views)


def test_text_images_preserve_empty_points_records(tmp_path):
    image = np.full((32, 32, 3), .5, dtype=np.float32)
    scene = _write_colmap_scene_generic(
        tmp_path / 'scene', cameras=[(1, 'PINHOLE', 32, 32, (24., 24., 16., 16.))],
        images=[(1, (1., 0., 0., 0.), (0., 0., 0.), 1, 'first.png', image),
                (2, (1., 0., 0., 0.), (1., 0., 0.), 1, 'second.png', image)],
        binary=False)
    dataset = load_colmap(scene, downsample=1)
    assert [entry.image_name for entry in dataset.images] == ['first.png', 'second.png']


def test_virtual_views_resize_each_source_only_once(tmp_path, monkeypatch):
    from trainer.data import image_io

    width, height = 256, 128
    pano = _synthesize_equirectangular_image(width, height)
    scene = _write_colmap_scene_generic(
        tmp_path / "pano_resize", cameras=[(1, "EQUIRECTANGULAR", width, height,
                                            (float(width), float(height)))],
        images=[(1, (1., 0., 0., 0.), (0., 0., 0.), 1, "frame.png", pano)], binary=False)
    dataset = load_colmap(scene, downsample=2, pano_layout="cubemap")
    expected = [load_colmap_image(entry, dataset.image_dir, *entry.camera.image_size)
                for entry in dataset.images]
    resize = image_io.resize_image_float32
    calls = []

    def counted(image, width, height):
        calls.append((width, height))
        return resize(image, width, height)

    monkeypatch.setattr(image_io, "resize_image_float32", counted)
    targets = TargetDataset(dataset, *dataset.max_image_size, use_alpha=False)
    assert calls == [(width // 2, height // 2)]
    for actual, reference in zip(targets.srgb, expected):
        np.testing.assert_array_equal(actual, reference)


def test_fisheye_ingestion_groups_paired_sources_in_the_holdout_split(tmp_path):
    image = np.full((32, 32, 3), .5, dtype=np.float32)
    params = (10., 10., 16., 16., 0., 0., 0., 0.)
    sources = []
    for sensor in (1, 2):
        for frame in range(4):
            sources.append((len(sources) + 1, (1., 0., 0., 0.),
                            (float(frame) + .1 * (sensor - 1), 0., 0.), sensor,
                            f'camera{sensor}/frame_{frame:04d}_lens{sensor}.png', image))
    scene = _write_colmap_scene_generic(
        tmp_path / 'scene', cameras=[(1, 'OPENCV_FISHEYE', 32, 32, params),
                                     (2, 'OPENCV_FISHEYE', 32, 32, params)],
        images=sources, binary=False)
    ds = load_colmap(scene, fisheye_layout='five', fisheye_auto_mask=False)
    groups = [entry.source_group for entry in ds.images]
    test, train = holdout_split(len(groups), 2, True, groups=groups)
    test_sources = {ds.images[i].disk_name for i in test}
    train_sources = {ds.images[i].disk_name for i in train}
    assert len(test_sources) == len(train_sources) == 4
    for frame in range(4):
        a, b = (f'camera{sensor}/frame_{frame:04d}_lens{sensor}.png' for sensor in (1, 2))
        assert (a in test_sources) == (b in test_sources)
