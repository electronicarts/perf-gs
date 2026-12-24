# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from trainer.data.colmap import (
    _parse_cameras,
    _parse_cameras_bin,
    load_colmap,
    load_colmap_image,
)
from trainer.data.lens_calibration import fit_lens_strength


def _write_cameras_txt(path: Path, rows: list[tuple[int, str, int, int, tuple[float, ...]]]) -> None:
    with path.open("w") as f:
        for cam_id, model, w, h, params in rows:
            param_str = " ".join(repr(p) for p in params)
            f.write(f"{cam_id} {model} {w} {h} {param_str}\n")


def _write_cameras_bin(path: Path, rows: list[tuple[int, int, int, int, tuple[float, ...]]]) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(rows)))
        for cam_id, model_id, w, h, params in rows:
            f.write(struct.pack("<iIQQ", cam_id, model_id, w, h))
            f.write(struct.pack(f"<{len(params)}d", *params))


def _write_images_bin(
    path: Path,
    views: list[tuple[int, tuple[float, float, float, float], tuple[float, float, float], int, str, np.ndarray, np.ndarray]],
) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(views)))
        for image_id, quat, trans, cam_id, name, xy, pt_ids in views:
            f.write(struct.pack("<i4d3di", image_id, *quat, *trans, cam_id))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", len(xy)))
            for (px, py), pt_id in zip(xy, pt_ids, strict=True):
                f.write(struct.pack("<2dq", float(px), float(py), int(pt_id)))


def _write_points3d_bin(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for idx, ((x, y, z), (r, g, b)) in enumerate(zip(points, colors, strict=True), start=1):
            f.write(struct.pack("<Q3d3BdQ", idx, float(x), float(y), float(z), int(r), int(g), int(b), 0.0, 0))


def _project_clip_to_pixel(points_xyz: np.ndarray, view: np.ndarray, proj: np.ndarray, width: int, height: int) -> np.ndarray:
    hom = np.concatenate([points_xyz, np.ones((len(points_xyz), 1), dtype=np.float64)], axis=1)
    clip = hom @ (proj.astype(np.float64) @ view.astype(np.float64)).T
    ndc = clip[:, :2] / clip[:, 3:4]
    u = (ndc[:, 0] + 1.0) * 0.5 * width
    v = (ndc[:, 1] + 1.0) * 0.5 * height
    return np.stack([u, v], axis=1)


def _distort_points_colmap(
    points_xyz: np.ndarray,
    model_kind: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist_coeffs: tuple[float, ...],
) -> np.ndarray:
    K = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array(dist_coeffs, dtype=np.float64)
    pts = points_xyz.reshape(-1, 1, 3).astype(np.float64)
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.zeros(3, dtype=np.float64)
    if model_kind == "fisheye":
        proj, _ = cv2.fisheye.projectPoints(pts, rvec, tvec, K, dist)
    else:
        proj, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
    return proj.reshape(-1, 2) + 0.5


@pytest.mark.parametrize(
    ("model_id", "model_name", "params", "expected_distortion", "expected_coeffs"),
    [
        (0, "SIMPLE_PINHOLE", (500.0, 320.0, 240.0), None, ()),
        (1, "PINHOLE", (500.0, 510.0, 320.0, 240.0), None, ()),
        (2, "SIMPLE_RADIAL", (520.0, 315.0, 242.0, -0.15), "opencv", (-0.15, 0.0, 0.0, 0.0)),
        (3, "RADIAL", (520.0, 315.0, 242.0, -0.15, 0.03), "opencv", (-0.15, 0.03, 0.0, 0.0)),
        (4, "OPENCV", (520.0, 525.0, 315.0, 242.0, -0.15, 0.03, 0.001, -0.002), "opencv", (-0.15, 0.03, 0.001, -0.002)),
        (5, "OPENCV_FISHEYE", (420.0, 425.0, 318.0, 244.0, -0.04, 0.01, -0.002, 0.0005), "fisheye", (-0.04, 0.01, -0.002, 0.0005)),
        (6, "FULL_OPENCV", (520.0, 525.0, 315.0, 242.0, -0.15, 0.03, 0.001, -0.002, 0.005, -0.01, 0.02, -0.004), "opencv", (-0.15, 0.03, 0.001, -0.002, 0.005, -0.01, 0.02, -0.004)),
        (8, "SIMPLE_RADIAL_FISHEYE", (420.0, 320.0, 240.0, -0.03), "fisheye", (-0.03, 0.0, 0.0, 0.0)),
        (9, "RADIAL_FISHEYE", (420.0, 320.0, 240.0, -0.03, 0.005), "fisheye", (-0.03, 0.005, 0.0, 0.0)),
    ],
)
def test_parse_all_supported_camera_models_text_and_binary(
    tmp_path: Path,
    model_id: int,
    model_name: str,
    params: tuple[float, ...],
    expected_distortion: str | None,
    expected_coeffs: tuple[float, ...],
) -> None:
    txt_path = tmp_path / "cameras.txt"
    bin_path = tmp_path / "cameras.bin"
    _write_cameras_txt(txt_path, [(1, model_name, 640, 480, params)])
    _write_cameras_bin(bin_path, [(1, model_id, 640, 480, params)])

    txt_cams = _parse_cameras(txt_path)
    bin_cams = _parse_cameras_bin(bin_path)

    for parsed in (txt_cams, bin_cams):
        cam = parsed[1]
        assert cam["model"] == model_name
        assert cam["width"] == 640 and cam["height"] == 480
        assert cam["fx"] == pytest.approx(params[0])
        assert cam["cx"] == pytest.approx(params[1] if len(params) == 3 or model_name in {"SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"} else params[2])
        assert cam["distortion"] == expected_distortion
        assert cam["dist_coeffs"] == pytest.approx(expected_coeffs)
    assert txt_cams == bin_cams


def test_unsupported_models_fail_cleanly_without_binary_stream_desync(tmp_path: Path) -> None:
    txt_path = tmp_path / "cameras.txt"
    _write_cameras_txt(txt_path, [(1, "FOV", 640, 480, (500.0, 500.0, 320.0, 240.0, 0.5))])
    with pytest.raises(ValueError, match="unsupported COLMAP camera model FOV"):
        _parse_cameras(txt_path)

    # Known unsupported model (FOV=7, 5 params) skipped safely without corrupting camera 2.
    bin_path = tmp_path / "cameras.bin"
    _write_cameras_bin(bin_path, [
        (1, 7, 640, 480, (500.0, 500.0, 320.0, 240.0, 0.5)),
        (2, 2, 800, 600, (600.0, 400.0, 300.0, -0.1)),
    ])
    parsed = _parse_cameras_bin(bin_path)
    assert list(parsed.keys()) == [2]
    assert parsed[2]["model"] == "SIMPLE_RADIAL"

    # Unknown model ID must error instead of guessing parameter byte count.
    unknown_bin = tmp_path / "unknown_cameras.bin"
    _write_cameras_bin(unknown_bin, [(1, 99, 640, 480, (1.0, 2.0, 3.0, 4.0))])
    with pytest.raises(ValueError, match="unsupported COLMAP camera model id 99"):
        _parse_cameras_bin(unknown_bin)

    # Referencing the skipped unsupported camera id when loading fails clearly.
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    _write_cameras_bin(sparse / "cameras.bin", [(1, 7, 640, 480, (500.0, 500.0, 320.0, 240.0, 0.5))])
    _write_images_bin(sparse / "images.bin", [
        (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "view.png", np.zeros((0, 2)), np.zeros(0, dtype=np.int64)),
    ])
    _write_points3d_bin(sparse / "points3D.bin", np.array([[0.0, 0.0, 2.0]]), np.array([[255, 255, 255]]))
    cv2.imwrite(str(scene / "images" / "view.png"), np.zeros((480, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="unsupported COLMAP camera id 1"):
        load_colmap(scene)


def test_pinhole_and_zero_distortion_share_fast_path_and_reuse_maps(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(scene / "images" / name), np.full((120, 160, 3), 128, dtype=np.uint8))
    _write_points3d_bin(sparse / "points3D.bin", np.array([[0.0, 0.0, 2.0]]), np.array([[255, 255, 255]]))
    _write_images_bin(sparse / "images.bin", [
        (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "a.png", np.zeros((0, 2)), np.zeros(0, dtype=np.int64)),
        (2, (1.0, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0), 1, "b.png", np.zeros((0, 2)), np.zeros(0, dtype=np.int64)),
    ])

    # Zero-coeff SIMPLE_RADIAL bypasses remap completely.
    _write_cameras_bin(sparse / "cameras.bin", [(1, 2, 160, 120, (140.0, 80.0, 60.0, 0.0))])
    zero_ds = load_colmap(scene)
    assert all(entry.undistort_maps is None for entry in zero_ds.images)

    # Nonzero SIMPLE_RADIAL allocates one map pair shared across views and independent proj copies.
    _write_cameras_bin(sparse / "cameras.bin", [(1, 2, 160, 120, (140.0, 80.0, 60.0, -0.15))])
    dist_ds = load_colmap(scene)
    e0, e1 = dist_ds.images
    assert e0.undistort_maps is not None
    assert e0.undistort_maps[0] is e1.undistort_maps[0]
    assert e0.undistort_maps[1] is e1.undistort_maps[1]
    assert e0.camera.proj_matrix is not e1.camera.proj_matrix
    assert np.array_equal(e0.camera.proj_matrix, e1.camera.proj_matrix)


@pytest.mark.parametrize(
    ("model_id", "model_kind", "w", "h", "params", "dist_coeffs", "downsample"),
    [
        (4, "opencv", 320, 240, (260.0, 265.0, 155.0, 125.0, -0.22, 0.05, 0.002, -0.001), (-0.22, 0.05, 0.002, -0.001), 1),
        (2, "opencv", 320, 240, (250.0, 160.0, 120.0, 0.18), (0.18, 0.0, 0.0, 0.0), 2),
        (5, "fisheye", 320, 240, (190.0, 190.0, 158.0, 122.0, -0.04, 0.008, -0.002, 0.0004), (-0.04, 0.008, -0.002, 0.0004), 1),
    ],
)
def test_undistort_on_load_aligns_image_blobs_with_projected_3d_points(
    tmp_path: Path,
    model_id: int,
    model_kind: str,
    w: int,
    h: int,
    params: tuple[float, ...],
    dist_coeffs: tuple[float, ...],
    downsample: int,
) -> None:
    fx = params[0]
    fy = params[0] if model_id == 2 else params[1]
    cx = params[1] if model_id == 2 else params[2]
    cy = params[2] if model_id == 2 else params[3]

    # Off-axis 3D points so radial and tangential distortion strongly shift pixels.
    pts_3d = np.array([
        [0.0, 0.0, 3.0],
        [-0.9, -0.5, 3.0],
        [0.85, -0.55, 3.0],
        [-0.8, 0.6, 3.0],
        [0.9, 0.55, 3.0],
    ], dtype=np.float64)
    dist_colmap = _distort_points_colmap(pts_3d, model_kind, fx, fy, cx, cy, dist_coeffs)
    dist_cv = dist_colmap - 0.5

    # Render sharp Gaussian spots onto a distorted RGBA PNG.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    canvas = np.zeros((h, w, 4), dtype=np.float64)
    canvas[..., 3] = 200.0
    sigma2 = 2.0 ** 2
    for px, py in dist_cv:
        canvas[..., :3] += 255.0 * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * sigma2))[..., None]
    rgba_u8 = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    cv2.imwrite(str(scene / "images" / "frame.png"), cv2.cvtColor(rgba_u8, cv2.COLOR_RGBA2BGRA))
    _write_cameras_bin(sparse / "cameras.bin", [(1, model_id, w, h, params)])
    _write_images_bin(sparse / "images.bin", [
        (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1, "frame.png", np.zeros((0, 2)), np.zeros(0, dtype=np.int64)),
    ])
    _write_points3d_bin(sparse / "points3D.bin", pts_3d, np.full((len(pts_3d), 3), 200))

    dataset = load_colmap(scene, downsample=downsample)
    entry = dataset.images[0]
    tw, th = entry.camera.image_size
    assert (tw, th) == (w // downsample, h // downsample)

    undist_img = load_colmap_image(entry, dataset.image_dir, tw, th, load_alpha=True)
    assert undist_img.shape == (th, tw, 4)
    assert undist_img.dtype == np.float32
    assert undist_img.flags.c_contiguous
    assert np.mean(undist_img[..., 3]) == pytest.approx(200.0 / 255.0, abs=0.01)

    proj_colmap = _project_clip_to_pixel(pts_3d, entry.camera.view_matrix, entry.camera.proj_matrix, tw, th)
    proj_cv = proj_colmap - 0.5
    luma = undist_img[..., :3].mean(axis=2)

    for px, py in proj_cv:
        ix, iy = round(px), round(py)
        assert 3 <= ix < tw - 3 and 3 <= iy < th - 3
        patch = luma[iy - 3:iy + 4, ix - 3:ix + 4]
        py_grid, px_grid = np.mgrid[iy - 3:iy + 4, ix - 3:ix + 4]
        weights = np.clip(patch - patch.min(), 0.0, None)
        cx_obs = float((px_grid * weights).sum() / weights.sum())
        cy_obs = float((py_grid * weights).sum() / weights.sum())
        assert np.hypot(cx_obs - px, cy_obs - py) < 0.25

    # Explicit load at an off-size target still returns exact requested dimensions.
    half = load_colmap_image(entry, dataset.image_dir, tw // 2, th // 2)
    assert half.shape == (th // 2, tw // 2, 3)


def test_auto_lens_recovers_vignetting_on_distorted_binary_scene(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w, h = 240, 180
    fx = fy = 195.0
    cx, cy = 120.0, 90.0
    dist_coeffs = (-0.25, 0.0, 0.0, 0.0)
    beta = 0.72

    # Build planar textured world in z=0 and camera views orbiting it.
    K = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array(dist_coeffs, dtype=np.float64)

    world_landmarks = np.column_stack([
        rng.uniform(-1.6, 1.6, 400),
        rng.uniform(-1.2, 1.2, 400),
        np.zeros(400),
    ])

    scene = tmp_path / "distorted_lens"
    (scene / "images").mkdir(parents=True)
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    _write_cameras_bin(sparse / "cameras.bin", [(1, 2, w, h, (fx, cx, cy, -0.25))])

    # Distorted normalized rays at each raw image pixel center determine physical cos^4 vignetting.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    raw_pixels_cv = np.stack([xx, yy], axis=-1).reshape(-1, 1, 2)
    raw_rays = cv2.undistortPoints(raw_pixels_cv, K, dist).reshape(h, w, 2)
    raw_gain = (1.0 + np.sum(raw_rays * raw_rays, axis=-1)) ** (-beta * 2.0 / 2.2)

    images_records = []
    train_images: dict[str, int] = {}
    xs = np.linspace(-0.7, 0.7, 6)
    ys = np.linspace(-0.4, 0.4, 2)
    views = [(vx, vy) for vy in ys for vx in xs]
    for idx, (vx, vy) in enumerate(views):
        # View translates camera to (vx, vy, -2.5), looking along +Z (R = I, t = (-vx, -vy, 2.5)).
        tx, ty, tz = -vx, -vy, 2.5
        cam_pts = world_landmarks + np.array([tx, ty, tz])
        proj_cv, _ = cv2.projectPoints(cam_pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        proj_cv = proj_cv.reshape(-1, 2)
        proj_colmap = proj_cv + 0.5

        inside = (proj_cv[:, 0] > 4) & (proj_cv[:, 0] < w - 5) & (proj_cv[:, 1] > 4) & (proj_cv[:, 1] < h - 5)
        kept_ids = np.flatnonzero(inside)

        # Sample continuous distorted rays to render exact vignetted sensor image.
        world_x = raw_rays[..., 0] * tz - tx
        world_y = raw_rays[..., 1] * tz - ty
        pattern = 0.55 + 0.25 * np.sin(3.5 * world_x + 1.1) * np.cos(3.0 * world_y - 0.4)
        exposure = 0.88 + 0.04 * (idx % 3)
        img_f = np.clip(pattern * exposure * raw_gain, 0.0, 1.0)
        img_u8 = np.clip(np.rint(img_f * 255.0), 0, 255).astype(np.uint8)
        rgb_u8 = np.repeat(img_u8[..., None], 3, axis=2)

        name = f"view_{idx:02d}.png"
        cv2.imwrite(str(scene / "images" / name), rgb_u8)
        images_records.append((idx + 1, (1.0, 0.0, 0.0, 0.0), (tx, ty, tz), 1, name, proj_colmap[kept_ids], kept_ids))
        train_images[name] = idx

    _write_images_bin(sparse / "images.bin", images_records)
    _write_points3d_bin(sparse / "points3D.bin", world_landmarks[:16], np.full((16, 3), 180))

    dataset = load_colmap(scene)
    targets = [load_colmap_image(entry, dataset.image_dir, w, h) for entry in dataset.images]
    fitted_beta, contrasts = fit_lens_strength(scene, train_images, targets)
    assert contrasts > 0
    assert fitted_beta == pytest.approx(beta, abs=0.05)


def test_parse_colmap_bin_rejects_oversized_counts(tmp_path: Path) -> None:
    import struct
    from trainer.data.colmap import _parse_images_bin, _parse_points3d_bin

    bad_images = tmp_path / "images.bin"
    with bad_images.open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<i4d3di", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
        f.write(b"a.png\x00")
        f.write(struct.pack("<Q", 10_000_000_000))
    with pytest.raises(ValueError, match="truncated COLMAP binary file"):
        _parse_images_bin(bad_images)

    bad_points = tmp_path / "points3D.bin"
    with bad_points.open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<Q3d3BdQ", 1, 0.0, 0.0, 1.0, 128, 128, 128, 0.1, 10_000_000_000))
    with pytest.raises(ValueError, match="truncated COLMAP binary file"):
        _parse_points3d_bin(bad_points)


def test_map_ordered_chunked_raises_on_failing_item() -> None:
    from trainer.data.parallel import map_ordered

    def flaky(x: int) -> int:
        if x == 4:
            raise RuntimeError("boom-4")
        return x * 10

    got: list[int] = []
    with pytest.raises(RuntimeError, match="boom-4"):
        for value in map_ordered(flaky, (i for i in range(8)), workers=2, chunk_size=3):
            got.append(value)
    assert got == [0, 10, 20, 30]
