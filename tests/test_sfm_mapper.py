# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit and synthetic GPU tests for Slang Global SfM Mapper."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm import (
    CameraModelId,
    RotationAverager,
    RotationAveragingBuffers,
    RotationAveragingConfig,
    SfMCamera,
    SfMImage,
    SfMPair,
    SlangGlobalMapper,
    SlangSfMConfig,
    TrackSet,
    TwoViewConfig,
    calibrate_view_graph,
    colmap_project_points,
    complete_tracks,
    compute_relative_rotation_errors_deg,
    encode_pair_id,
    establish_tracks,
    estimate_relative_poses,
    filter_inlier_ratio,
    filter_tracks_by_angle,
    filter_tracks_by_reprojection_normalized,
    filter_tracks_triangulation_angle,
    prune_weakly_connected_images,
    quat_wxyz_to_rotmat,
    read_colmap_database,
    read_colmap_sparse,
    rotmat_to_quat_wxyz,
    triangulate_tracks_midpoint,
    undistort_keypoints,
    update_image_pairs_config,
    write_colmap_sparse,
)
from trainer.data.colmap import (
    _parse_cameras,
    _parse_cameras_bin,
    _parse_images,
    _parse_images_bin,
    _parse_points3d,
    _parse_points3d_bin,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Synthetic geometry & COLMAP SQLite database builders
# ---------------------------------------------------------------------------


def _look_at_rotation(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    rot = np.stack([right, down, fwd], axis=0)
    if np.linalg.det(rot) < 0.0:
        rot[0] = -rot[0]
    return rot


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + _skew(omega)
    k = _skew(omega / theta)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    s0 = src - mu_s
    d0 = dst - mu_d
    cov = (d0.T @ s0) / src.shape[0]
    u, sv, vt = np.linalg.svd(cov)
    d_sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        d_sign[2, 2] = -1.0
    r = u @ d_sign @ vt
    var_s = float(np.mean(np.sum(s0 * s0, axis=1)))
    scale = float(np.sum(sv * np.diag(d_sign))) / max(var_s, 1e-15)
    t = mu_d - scale * (r @ mu_s)
    return scale, r, t


def _align_global_rotations(est_rots: np.ndarray, gt_rots: np.ndarray) -> np.ndarray:
    """Right-multiply est_rots by optimal global SO(3) gauge R_g minimizing ||R_est R_g - R_gt||_F."""
    m = np.einsum("nji,njk->ik", est_rots, gt_rots)
    u, _, vt = np.linalg.svd(m)
    d = np.eye(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        d[2, 2] = -1.0
    r_g = u @ d @ vt
    return np.einsum("nij,jk->nik", est_rots, r_g)


def _create_colmap_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE cameras (
            camera_id INTEGER PRIMARY KEY,
            model INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            params BLOB NOT NULL,
            prior_focal_length INTEGER NOT NULL
        );
        CREATE TABLE images (
            image_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            camera_id INTEGER NOT NULL
        );
        CREATE TABLE keypoints (
            image_id INTEGER PRIMARY KEY,
            rows INTEGER NOT NULL,
            cols INTEGER NOT NULL,
            data BLOB
        );
        CREATE TABLE matches (
            pair_id INTEGER PRIMARY KEY,
            rows INTEGER NOT NULL,
            cols INTEGER NOT NULL,
            data BLOB
        );
        CREATE TABLE two_view_geometries (
            pair_id INTEGER PRIMARY KEY,
            rows INTEGER NOT NULL,
            cols INTEGER NOT NULL,
            data BLOB,
            config INTEGER NOT NULL,
            F BLOB,
            E BLOB,
            H BLOB,
            qvec BLOB,
            tvec BLOB
        );
        """
    )


def _build_synthetic_sfm_database(
    db_path: Path,
    *,
    num_views: int = 10,
    num_points: int = 140,
    noise_px: float = 0.25,
    outlier_pair_fraction: float = 0.10,
    seed: int = 1234,
) -> dict:
    """Create a synthetic COLMAP database.db with shuffled IDs, unknown focal, and outlier pairs."""
    rng = np.random.default_rng(seed)
    width, height = 1280, 960
    true_params = np.array([820.0, 640.0, 480.0, -0.055], dtype=np.float64)
    db_init_params = np.array([1120.0, 640.0, 480.0, 0.0], dtype=np.float64)

    pts_world = rng.uniform(-1.1, 1.1, size=(num_points, 3))
    centers = np.zeros((num_views, 3), dtype=np.float64)
    rots = np.zeros((num_views, 3, 3), dtype=np.float64)
    trans = np.zeros((num_views, 3), dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for i in range(num_views):
        az = 2.0 * np.pi * i / num_views
        elev = 0.45 * np.sin(2.0 * az + 0.3)
        radius = 3.8 + 0.65 * np.cos(1.5 * az + 0.2)
        eye = np.array(
            [radius * np.cos(az), radius * np.sin(elev) * 0.9 + 0.25 * (i % 3), radius * np.sin(az)],
            dtype=np.float64,
        )
        target = np.array(
            [0.35 * np.cos(1.3 * i), 0.25 * np.sin(0.9 * i), -0.3 * np.cos(0.7 * i)],
            dtype=np.float64,
        )
        roll = _so3_exp(np.array([0.0, 0.0, 0.28 * np.sin(1.7 * i + 0.4)], dtype=np.float64))
        r_i = roll @ _look_at_rotation(eye, target, up)
        centers[i] = eye
        rots[i] = r_i
        trans[i] = -r_i @ eye

    # Shuffled non-contiguous SQLite IDs to exercise remapping.
    orig_cam_id = 37
    shuffled_img_ids = (np.arange(num_views, dtype=np.int64) * 7 + 13).tolist()
    rng.shuffle(shuffled_img_ids)

    keypoints_per_view: list[np.ndarray] = []
    pt_to_feat_per_view: list[np.ndarray] = []

    for i in range(num_views):
        p_cam = (rots[i] @ pts_world.T).T + trans[i]
        px = colmap_project_points(p_cam, CameraModelId.SIMPLE_RADIAL, true_params)
        px_noisy = px + rng.normal(0.0, noise_px, size=px.shape)
        vis = (
            (p_cam[:, 2] > 0.5)
            & (px_noisy[:, 0] >= 16.0)
            & (px_noisy[:, 0] <= width - 16.0)
            & (px_noisy[:, 1] >= 16.0)
            & (px_noisy[:, 1] <= height - 16.0)
        )
        vis_pts = np.flatnonzero(vis)
        # Shuffle feature order inside each image and append distractors.
        perm = rng.permutation(vis_pts.shape[0])
        vis_pts = vis_pts[perm]
        kp_true = px_noisy[vis_pts]
        distractors = np.column_stack(
            [
                rng.uniform(20.0, width - 20.0, size=20),
                rng.uniform(20.0, height - 20.0, size=20),
            ]
        )
        kp_all = np.vstack([kp_true, distractors])
        pt_to_feat = np.full(num_points, -1, dtype=np.int32)
        for feat_idx, pt_idx in enumerate(vis_pts.tolist()):
            pt_to_feat[pt_idx] = feat_idx
        keypoints_per_view.append(kp_all)
        pt_to_feat_per_view.append(pt_to_feat)

    # Sort views by orig_image_id ascending to know exact contiguous order read_colmap_database produces.
    con = sqlite3.connect(str(db_path))
    try:
        _create_colmap_schema(con)
        con.execute(
            "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
            (
                orig_cam_id,
                int(CameraModelId.SIMPLE_RADIAL),
                width,
                height,
                db_init_params.astype("<f8").tobytes(),
                0,
            ),
        )
        for i in range(num_views):
            img_id = int(shuffled_img_ids[i])
            con.execute(
                "INSERT INTO images VALUES (?, ?, ?)",
                (img_id, f"frame_{i:03d}.png", orig_cam_id),
            )
            kp32 = keypoints_per_view[i].astype("<f4")
            con.execute(
                "INSERT INTO keypoints VALUES (?, ?, ?, ?)",
                (img_id, kp32.shape[0], 2, kp32.tobytes()),
            )

        all_pairs: list[tuple[int, int]] = []
        for i in range(num_views):
            for j in range(i + 1, num_views):
                all_pairs.append((i, j))

        num_outliers = int(round(outlier_pair_fraction * len(all_pairs)))
        outlier_indices = set(rng.choice(len(all_pairs), size=num_outliers, replace=False).tolist())

        for p_idx, (i, j) in enumerate(all_pairs):
            id_i, id_j = int(shuffled_img_ids[i]), int(shuffled_img_ids[j])
            f_i, f_j = pt_to_feat_per_view[i], pt_to_feat_per_view[j]
            shared = np.flatnonzero((f_i >= 0) & (f_j >= 0))
            if shared.shape[0] < 35:
                continue

            if id_i < id_j:
                col0, col1 = f_i[shared], f_j[shared]
            else:
                col0, col1 = f_j[shared], f_i[shared]

            if p_idx in outlier_indices:
                # Corrupt matches into random gross-outlier correspondences (wrong two-view geometry).
                n_m = int(col0.shape[0])
                max0 = keypoints_per_view[i if id_i < id_j else j].shape[0]
                max1 = keypoints_per_view[j if id_i < id_j else i].shape[0]
                bad_m = np.column_stack(
                    [
                        rng.choice(max0, size=min(n_m, 45), replace=False),
                        rng.choice(max1, size=min(n_m, 45), replace=False),
                    ]
                ).astype("<u4")
                pid = encode_pair_id(id_i, id_j)
                con.execute(
                    "INSERT INTO matches VALUES (?, ?, ?, ?)",
                    (pid, bad_m.shape[0], 2, bad_m.tobytes()),
                )
                con.execute(
                    "INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        pid,
                        bad_m.shape[0],
                        2,
                        bad_m.tobytes(),
                        int(TwoViewConfig.UNCALIBRATED),
                        None,
                        None,
                        None,
                        None,
                        None,
                    ),
                )
            else:
                good_m = np.column_stack([col0, col1]).astype("<u4")
                pid = encode_pair_id(id_i, id_j)
                con.execute(
                    "INSERT INTO matches VALUES (?, ?, ?, ?)",
                    (pid, good_m.shape[0], 2, good_m.tobytes()),
                )
                con.execute(
                    "INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        pid,
                        good_m.shape[0],
                        2,
                        good_m.tobytes(),
                        int(TwoViewConfig.UNCALIBRATED),
                        None,
                        None,
                        None,
                        None,
                        None,
                    ),
                )
        con.commit()
    finally:
        con.close()

    # Map expected ground truth to ascending orig_image_id order used by read_colmap_database.
    db_order = np.argsort(np.asarray(shuffled_img_ids, dtype=np.int64))
    return {
        "true_params": true_params,
        "cam_centers": centers[db_order],
        "cam_rotations": rots[db_order],
        "cam_translations": trans[db_order],
        "pt_positions": pts_world,
        "orig_image_ids": [int(shuffled_img_ids[k]) for k in db_order],
    }


# ---------------------------------------------------------------------------
# CPU Unit Tests
# ---------------------------------------------------------------------------


def test_m3_conventions_architecture_and_strict_ascii() -> None:
    assert issubclass(RotationAverager, ComputePass)
    assert len(RotationAverager.KERNELS) == 9
    assert hasattr(RotationAveragingBuffers, "__dataclass_fields__")

    checked_paths = [
        *sorted((ROOT / "shaders" / "sfm").glob("*.slang")),
        *sorted((ROOT / "src" / "trainer" / "backend" / "sfm").glob("*.py")),
        Path(__file__).resolve(),
    ]
    assert len(checked_paths) >= 12
    for path in checked_paths:
        content = path.read_text(encoding="utf-8")
        assert content.isascii(), f"Non-ASCII character found in {path}"

    ra_shader = (ROOT / "shaders" / "sfm" / "rotation_averaging.slang").read_text(encoding="utf-8")
    assert "double" not in ra_shader
    assert "Interlocked" not in ra_shader


def test_colmap_database_io_and_sparse_binary_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "test_database.db"
    con = sqlite3.connect(str(db_path))
    try:
        _create_colmap_schema(con)
        p_pinhole = np.array([600.0, 610.0, 320.0, 240.0], dtype="<f8")
        con.execute(
            "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
            (10, int(CameraModelId.PINHOLE), 640, 480, p_pinhole.tobytes(), 1),
        )
        for img_id, name in ((7, "view_a.png"), (23, "view_b.png"), (105, "view_c.png")):
            con.execute("INSERT INTO images VALUES (?, ?, ?)", (img_id, name, 10))
            kp = (np.arange(80, dtype="<f4").reshape(40, 2) + float(img_id % 5))
            con.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (img_id, 40, 2, kp.tobytes()))

        m35 = np.column_stack([np.arange(35, dtype="<u4"), np.arange(35, dtype="<u4")])
        # Pair (7, 23): valid CALIBRATED in two_view_geometries.
        con.execute(
            "INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                encode_pair_id(7, 23),
                35,
                2,
                m35.tobytes(),
                int(TwoViewConfig.CALIBRATED),
                None,
                None,
                None,
                None,
                None,
            ),
        )
        # Pair (23, 105): fallback to raw matches table when two_view_geometries is absent.
        raw_order = m35[::-1].copy()
        raw = np.concatenate((raw_order[:1], raw_order, [[999, 0]])).astype("<u4")
        con.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?)",
            (encode_pair_id(23, 105), len(raw), 2, raw.tobytes()),
        )
        # Pair (7, 105): WATERMARK (7) invalid config -> must be skipped!
        con.execute(
            "INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                encode_pair_id(7, 105),
                35,
                2,
                m35.tobytes(),
                int(TwoViewConfig.WATERMARK),
                None,
                None,
                None,
                None,
                None,
            ),
        )
        con.commit()
    finally:
        con.close()

    data = read_colmap_database(db_path, min_num_inliers=30)
    assert len(data.cameras) == 1 and data.cameras[0].orig_camera_id == 10
    assert [im.orig_image_id for im in data.images] == [7, 23, 105]
    assert [(p.idx1, p.idx2) for p in data.pairs] == [(0, 1), (1, 2)]
    np.testing.assert_array_equal(data.pairs[1].raw_matches, raw_order)
    np.testing.assert_array_equal(data.pairs[1].inliers, raw_order)

    # Verify unsupported camera model raises ValueError cleanly.
    bad_db = tmp_path / "bad.db"
    con = sqlite3.connect(str(bad_db))
    try:
        _create_colmap_schema(con)
        con.execute(
            "INSERT INTO cameras VALUES (1, 9, 640, 480, ?, 0)",
            (np.zeros(4, dtype="<f8").tobytes(),),
        )
        con.execute("INSERT INTO images VALUES (1, 'a.png', 1)")
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="unsupported COLMAP camera model"):
        read_colmap_database(bad_db)

    # Test write_colmap_sparse (default gray colors + sampled RGB colors + binary/text parsers).
    quats = rotmat_to_quat_wxyz(np.repeat(np.eye(3, dtype=np.float64)[None], 3, axis=0))
    trans = np.array([[0.0, 0.0, 3.0], [-0.5, 0.0, 3.0], [0.5, 0.0, 3.0]], dtype=np.float64)
    pts3d = np.array([[0.1, -0.1, 0.0], [-0.2, 0.2, 0.3]], dtype=np.float64)
    offsets = np.array([0, 3, 6], dtype=np.int64)
    t_imgs = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    t_feats = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    reg = np.array([True, True, True], dtype=bool)

    sparse_gray = write_colmap_sparse(
        tmp_path / "sparse_gray",
        cameras=data.cameras,
        images=data.images,
        keypoints=data.keypoints,
        registered_mask=reg,
        cam_quats=quats,
        cam_translations=trans,
        pt_positions=pts3d,
        track_offsets=offsets,
        track_img_idxs=t_imgs,
        track_feat_idxs=t_feats,
        image_dir=None,
        export_txt=True,
    )
    _, colors_gray = _parse_points3d_bin(sparse_gray / "points3D.bin")
    np.testing.assert_allclose(colors_gray, np.full((2, 3), 128.0 / 255.0), atol=1e-6)

    # Now create synthetic colored images and verify sampled RGB and trainer.data.colmap compatibility.
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name, bgr in (
        ("view_a.png", (20, 80, 220)),
        ("view_b.png", (20, 80, 220)),
        ("view_c.png", (20, 80, 220)),
    ):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:, :] = bgr
        cv2.imwrite(str(img_dir / name), canvas)

    sparse_col = write_colmap_sparse(
        tmp_path / "sparse_col",
        cameras=data.cameras,
        images=data.images,
        keypoints=data.keypoints,
        registered_mask=reg,
        cam_quats=quats,
        cam_translations=trans,
        pt_positions=pts3d,
        track_offsets=offsets,
        track_img_idxs=t_imgs,
        track_feat_idxs=t_feats,
        image_dir=img_dir,
        export_txt=True,
    )

    cams_bin = _parse_cameras_bin(sparse_col / "cameras.bin")
    imgs_bin = _parse_images_bin(sparse_col / "images.bin")
    pts_bin, rgb_bin = _parse_points3d_bin(sparse_col / "points3D.bin")

    cams_txt = _parse_cameras(sparse_col / "cameras.txt")
    imgs_txt = _parse_images(sparse_col / "images.txt")
    pts_txt, rgb_txt = _parse_points3d(sparse_col / "points3D.txt")

    assert cams_bin == cams_txt
    assert len(imgs_bin) == len(imgs_txt) == 3
    np.testing.assert_allclose(pts_bin, pts3d.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(pts_txt, pts3d.astype(np.float32), atol=1e-5)
    np.testing.assert_allclose(rgb_bin, np.tile([220 / 255.0, 80 / 255.0, 20 / 255.0], (2, 1)), atol=1e-5)
    np.testing.assert_allclose(rgb_txt, rgb_bin, atol=1e-5)

    model_read = read_colmap_sparse(sparse_col)
    assert len(model_read.cameras) == 1 and len(model_read.images) == 3 and len(model_read.points3d) == 2


def test_fetzer_view_graph_focal_self_calibration_and_undistort() -> None:
    # 1. Verify undistort_keypoints inverts colmap_project_points across all 5 camera models.
    rng = np.random.default_rng(77)
    p_cam = np.column_stack(
        [
            rng.uniform(-0.45, 0.45, size=60),
            rng.uniform(-0.35, 0.35, size=60),
            rng.uniform(1.5, 4.5, size=60),
        ]
    )
    true_uv = p_cam[:, :2] / p_cam[:, 2:3]

    model_specs = [
        (CameraModelId.SIMPLE_PINHOLE, np.array([750.0, 640.0, 480.0])),
        (CameraModelId.PINHOLE, np.array([750.0, 770.0, 640.0, 480.0])),
        (CameraModelId.SIMPLE_RADIAL, np.array([780.0, 640.0, 480.0, -0.07])),
        (CameraModelId.RADIAL, np.array([780.0, 640.0, 480.0, -0.06, 0.015])),
        (CameraModelId.OPENCV, np.array([780.0, 800.0, 640.0, 480.0, -0.06, 0.012, 0.002, -0.0015])),
    ]
    for mid, params in model_specs:
        px = colmap_project_points(p_cam, mid, params)
        uv_est, rays = undistort_keypoints(mid, params, px)
        np.testing.assert_allclose(uv_est, true_uv, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-12)

    # Fit two unknown focals from verified pair geometry with one outlier.
    true_focals = [760.0, 940.0]
    perturbed_focals = [1180.0, 590.0]
    cameras = [
        SfMCamera(
            camera_idx=0,
            orig_camera_id=1,
            model_id=CameraModelId.SIMPLE_PINHOLE,
            width=1280,
            height=960,
            params=np.array([perturbed_focals[0], 640.0, 480.0], dtype=np.float64),
            has_prior_focal_length=False,
        ),
        SfMCamera(
            camera_idx=1,
            orig_camera_id=2,
            model_id=CameraModelId.SIMPLE_PINHOLE,
            width=1280,
            height=960,
            params=np.array([perturbed_focals[1], 640.0, 480.0], dtype=np.float64),
            has_prior_focal_length=False,
        ),
    ]

    num_imgs = 8
    images = [
        SfMImage(image_idx=i, orig_image_id=i + 1, name=f"im_{i}.png", camera_idx=i % 2)
        for i in range(num_imgs)
    ]
    keypoints = [np.zeros((40, 2), dtype=np.float64) for _ in range(num_imgs)]

    true_k = [
        np.array([[f_val, 0.0, 640.0], [0.0, f_val, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        for f_val in true_focals
    ]
    rots = []
    trans = []
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for i in range(num_imgs):
        ang = 2.0 * np.pi * i / num_imgs
        eye = np.array([3.5 * np.cos(ang), 0.9 * np.sin(2.0 * ang) + 0.3 * (i % 3), 3.2 * np.sin(ang)])
        roll = _so3_exp(np.array([0.0, 0.0, 0.25 * np.sin(1.7 * i + 0.4)], dtype=np.float64))
        target = np.array([0.4 * np.cos(1.3 * i), 0.3 * np.sin(0.9 * i), -0.3 * np.cos(0.7 * i)])
        r_i = roll @ _look_at_rotation(eye, target, up)
        rots.append(r_i)
        trans.append(-r_i @ eye)

    dummy_inliers = np.column_stack([np.arange(35, dtype=np.int32), np.arange(35, dtype=np.int32)])
    pairs: list[SfMPair] = []
    for i in range(num_imgs):
        for j in range(i + 1, num_imgs):
            r_ij = rots[j] @ rots[i].T
            t_ij = trans[j] - r_ij @ trans[i]
            e_ij = _skew(t_ij) @ r_ij
            k_i = true_k[images[i].camera_idx]
            k_j = true_k[images[j].camera_idx]
            f_ij = np.linalg.inv(k_j).T @ e_ij @ np.linalg.inv(k_i)
            pairs.append(
                SfMPair(
                    idx1=i,
                    idx2=j,
                    matches=dummy_inliers,
                    inliers=dummy_inliers,
                    config=int(TwoViewConfig.UNCALIBRATED),
                    F=f_ij,
                    has_verified_geometry=True,
                )
            )

    # Corrupt one pair with an incompatible rank-2 matrix so pose estimation will reverify it.
    bad_k = np.array([[220.0, 0.0, 640.0], [0.0, 220.0, 480.0], [0.0, 0.0, 1.0]])
    r01 = rots[1] @ rots[0].T
    t01 = trans[1] - r01 @ trans[0]
    pairs[0].F = np.linalg.inv(bad_k).T @ (_skew(t01) @ r01) @ np.linalg.inv(bad_k)

    update_image_pairs_config(cameras, images, pairs)
    stats = calibrate_view_graph(cameras, images, keypoints, pairs)
    assert stats["calibrated_cameras"] == 2
    assert stats["pairs_to_reverify"] == 1
    assert pairs[0].valid
    assert not pairs[0].has_verified_geometry
    assert pairs[0].F is None
    np.testing.assert_allclose(cameras[0].focal_length, true_focals[0], rtol=1e-2)
    np.testing.assert_allclose(cameras[1].focal_length, true_focals[1], rtol=1e-2)


@pytest.mark.parametrize(
    ("num_cameras", "connected", "anchored"),
    [(2, False, False), (258, False, False), (258, True, False), (258, True, True)],
)
def test_rectified_focal_calibration_respects_scale_observability(
    num_cameras, connected, anchored,
):
    initial = np.resize([700.0, 900.0], num_cameras)
    if connected:
        initial[:] = 800.0
        if anchored:
            initial[1:] = 780.0
    cameras = [
        SfMCamera(i, i + 1, CameraModelId.SIMPLE_PINHOLE, 800, 600,
                  np.array([focal, 400, 300.0]), anchored and i == 0)
        for i, focal in enumerate(initial)
    ]
    images = [SfMImage(i, i + 1, f"frame{i}.png", i) for i in range(len(cameras))]
    known = np.array([[800.0, 0, 400], [0, 800.0, 300], [0, 0, 1]])
    inv_known = np.linalg.inv(known)
    fund = inv_known.T @ _skew(np.array([1.0, 0, 0])) @ inv_known
    corr = np.column_stack((np.arange(30), np.arange(30)))
    pairs = [
        SfMPair(
            idx1=i, idx2=i + 1, matches=corr, inliers=corr,
            config=int(TwoViewConfig.UNCALIBRATED), F=fund, has_verified_geometry=True,
        )
        for i in range(0, num_cameras - 1, 1 if connected else 2)
    ]

    stats = calibrate_view_graph(cameras, images, [np.zeros((30, 2))] * num_cameras, pairs)

    assert all(pair.valid for pair in pairs)
    if anchored:
        assert stats["calibrated_cameras"] == num_cameras - 1
        np.testing.assert_allclose([cam.fx for cam in cameras], 800.0, rtol=2e-3)
    else:
        assert stats["calibrated_cameras"] == 0
        np.testing.assert_array_equal([cam.fx for cam in cameras], initial)


@pytest.mark.parametrize("retry_also_fails", [False, True])
def test_relative_pose_recovers_other_edges_after_solvepoly_failure(monkeypatch, retry_also_fails):
    rng = np.random.default_rng(42)
    xyz = np.column_stack((rng.uniform(-1, 1, (100, 2)), rng.uniform(2, 4, 100)))
    camera = SfMCamera(
        0, 1, CameraModelId.SIMPLE_PINHOLE, 800, 600, np.array([512.0, 400.0, 300.0]), True,
    )
    images = [SfMImage(i, i + 1, f"frame{i}.png", 0) for i in range(3)]
    p1 = colmap_project_points(xyz, camera.model_id, camera.params)
    p3 = colmap_project_points(xyz + [0.6, 0, 0], camera.model_id, camera.params)
    indices = np.arange(len(xyz), dtype=np.int32)
    matches = np.column_stack((indices, indices))
    pairs = [SfMPair(0, 1, matches, matches), SfMPair(0, 2, matches, matches)]
    original = cv2.findEssentialMat
    retry_methods = []

    def fail_on_degenerate_pair(a, b, k, *, method, **kwargs):
        if np.array_equal(a, b):
            retry_methods.append(method)
            if method == cv2.RANSAC or retry_also_fails:
                err = cv2.error("degenerate polynomial")
                err.code = cv2.Error.StsAssert
                err.func = "solvePoly"
                raise err
        return original(a, b, k, method=method, **kwargs)

    monkeypatch.setattr(cv2, "findEssentialMat", fail_on_degenerate_pair)
    logs = []
    estimate_relative_poses([camera], images, [p1, p1.copy(), p3], pairs, progress=logs.append)

    assert retry_methods == [cv2.RANSAC, cv2.USAC_DEFAULT]
    assert pairs[0].valid and pairs[0].is_pure_rotation
    assert pairs[0].rel_translation is None
    assert pairs[1].valid and pairs[1].rel_translation is not None
    assert any("retried 1 pairs after OpenCV solvePoly degeneracy" in line for line in logs)


def test_relative_pose_validates_stored_essential_before_reuse(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    xyz = np.column_stack((rng.uniform(-1, 1, (100, 2)), rng.uniform(2, 4, 100)))
    camera = SfMCamera(
        0, 1, CameraModelId.SIMPLE_PINHOLE, 800, 600, np.array([512.0, 400.0, 300.0]), True,
    )
    images = [SfMImage(i, i + 1, f"frame{i}.png", 0) for i in range(3)]
    keypoints = [colmap_project_points(xyz + t, camera.model_id, camera.params)
                 for t in ([0, 0, 0], [0.6, 0, 0], [0, 0.6, 0])]
    idx = np.arange(len(xyz), dtype=np.int32)
    matches = np.column_stack((idx, idx))
    essential = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    pairs = [
        SfMPair(0, i, matches, matches, config=TwoViewConfig.CALIBRATED,
                E=essential.copy(), has_verified_geometry=True)
        for i in (1, 2)
    ]
    original = cv2.findEssentialMat
    estimated = []

    def count_estimate(*args, **kwargs):
        estimated.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "findEssentialMat", count_estimate)
    estimate_relative_poses([camera], images, keypoints, pairs, max_workers=1)
    assert len(estimated) == 1
    for pair, direction in zip(pairs, ([1, 0, 0], [0, 1, 0]), strict=True):
        assert pair.valid and len(pair.inliers) == len(matches)
        np.testing.assert_allclose(pair.rel_translation, direction, atol=1e-6)


def test_track_establishment_deduplication_inconsistency_and_filters() -> None:
    # 4 views with 3 keypoints each:
    # - Track A: (0,0)-(1,0)-(2,0)-(2,1) where kp[2][0] and kp[2][1] are 2 px apart (consistent -> deduplicate)
    # - Track B: (0,1)-(1,1)-(3,0)-(3,1) where kp[3][0] and kp[3][1] are 25 px apart (inconsistent -> drop view 3 -> length 2 < 3 -> dropped!)
    # - Track C: (0,2)-(1,2)-(2,2)-(3,2) clean 4-view track.
    kp0 = np.array([[100.0, 100.0], [200.0, 200.0], [300.0, 300.0]], dtype=np.float64)
    kp1 = np.array([[102.0, 100.0], [202.0, 200.0], [302.0, 300.0]], dtype=np.float64)
    kp2 = np.array([[104.0, 100.0], [105.5, 100.5], [304.0, 300.0]], dtype=np.float64)
    kp3 = np.array([[210.0, 200.0], [240.0, 200.0], [306.0, 300.0]], dtype=np.float64)
    keypoints = [kp0, kp1, kp2, kp3]

    def mk_pair(i1: int, i2: int, rows: list[tuple[int, int]]) -> SfMPair:
        arr = np.array(rows, dtype=np.int32)
        return SfMPair(idx1=i1, idx2=i2, matches=arr, inliers=arr, valid=True)

    pairs = [
        mk_pair(0, 1, [(0, 0), (1, 1), (2, 2)]),
        mk_pair(1, 2, [(0, 0), (2, 2)]),
        mk_pair(0, 2, [(0, 1), (2, 2)]),  # merges (2, 0) and (2, 1) within 2 px
        mk_pair(1, 3, [(1, 0), (2, 2)]),
        mk_pair(0, 3, [(1, 1), (2, 2)]),  # merges (3, 0) and (3, 1) 30 px apart -> rejected!
    ]
    reg = np.ones(4, dtype=bool)
    tracks = establish_tracks(
        keypoints,
        pairs,
        reg,
        thres_inconsistency_px=10.0,
        min_num_view_per_track=3,
    )
    # Only Track A (3 unique views: 0, 1, 2) and Track C (4 unique views: 0, 1, 2, 3) survive!
    assert tracks.num_tracks == 2
    lengths = sorted(np.diff(tracks.offsets).tolist())
    assert lengths == [3, 4]
    for p in range(tracks.num_tracks):
        s, e = int(tracks.offsets[p]), int(tracks.offsets[p + 1])
        imgs = tracks.image_indices[s:e]
        assert len(set(imgs.tolist())) == len(imgs)

    # Verify filter_tracks_by_reprojection_normalized returns exact count of rejected observations.
    rots = np.repeat(np.eye(3, dtype=np.float64)[None], 4, axis=0)
    centers = np.array(
        [[-1.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [1.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    trans = -centers
    pts = np.array([[0.0, 0.2, 4.0], [0.1, -0.2, 4.0]], dtype=np.float64)
    t_set = TrackSet(
        offsets=np.array([0, 4, 8], dtype=np.int64),
        image_indices=np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32),
        feature_indices=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
    )
    norm_xy = []
    for i in range(4):
        p_c = pts + trans[i]
        uv = p_c[:, :2] / p_c[:, 2:3]
        norm_xy.append(uv)
    # Corrupt exactly 1 observation on track 0 (track 0 keeps 3 views) and 2 observations on track 1 (track 1 drops to 2 < 3 views).
    norm_xy[3][0] += np.array([0.08, 0.0])
    norm_xy[2][1] += np.array([0.09, 0.0])
    norm_xy[3][1] += np.array([0.0, -0.09])

    filtered_tracks, filtered_pts, n_rejected = filter_tracks_by_reprojection_normalized(
        t_set,
        rots,
        trans,
        pts,
        norm_xy,
        max_reprojection_error=1e-2,
        min_num_view_per_track=3,
    )
    assert n_rejected == 3
    assert filtered_tracks.num_tracks == 1
    assert filtered_tracks.num_observations == 3
    assert filtered_pts.shape == (1, 3)

    # Also exercise angle, triangulation angle, and weak-image pruning filters.
    rays_list = [
        np.column_stack([uv, np.ones(uv.shape[0])])
        / np.linalg.norm(np.column_stack([uv, np.ones(uv.shape[0])]), axis=1, keepdims=True)
        for uv in norm_xy
    ]
    all_midpoints, all_valid = triangulate_tracks_midpoint(t_set, rots, centers, rays_list)
    selected = np.array([True, False])
    midpoints, valid = triangulate_tracks_midpoint(
        t_set, rots, centers, rays_list, track_mask=selected,
    )
    np.testing.assert_array_equal(valid, all_valid & selected)
    assert valid[0]
    np.testing.assert_array_equal(midpoints[selected], all_midpoints[selected])

    t_ang, p_ang, n_ang = filter_tracks_by_angle(
        filtered_tracks, rots, centers, rays_list, filtered_pts, max_angle_error_deg=1.0
    )
    assert n_ang == 0 and t_ang.num_tracks == 1
    t_tri, p_tri, n_tri = filter_tracks_triangulation_angle(
        t_ang, centers, p_ang, min_triangulation_angle_deg=5.0
    )
    assert n_tri == 0 and t_tri.num_tracks == 1
    reg_after, t_pruned, p_pruned = prune_weakly_connected_images(
        4, np.ones(4, dtype=bool), t_tri, p_tri, min_num_observations=1
    )
    assert not reg_after[3] and int(np.sum(reg_after)) == 3
    assert t_pruned.num_tracks == 1 and p_pruned.shape == (1, 3)


def _synthetic_track_problem(
    seed: int, *, num_images: int = 30, num_points: int = 400, keypoints_per_image: int = 300,
    chimera_edges: int = 0,
):
    """Random ground-truth tracks with all-pairs correspondences and optional wrong edges."""
    rng = np.random.default_rng(seed)
    keypoints = [rng.uniform(0.0, 1000.0, (keypoints_per_image, 2)) for _ in range(num_images)]
    used = np.zeros((num_images, keypoints_per_image), dtype=bool)
    truth: list[list[tuple[int, int]]] = []
    for _ in range(num_points):
        members: list[tuple[int, int]] = []
        for image in rng.choice(num_images, rng.integers(2, 10), replace=False).tolist():
            feature = int(rng.integers(0, keypoints_per_image))
            if not used[image, feature]:
                used[image, feature] = True
                members.append((image, feature))
        truth.append(members)

    rows: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def link(a: tuple[int, int], b: tuple[int, int]) -> None:
        (i1, f1), (i2, f2) = sorted([a, b])
        rows.setdefault((i1, i2), []).append((f1, f2))

    for members in truth:
        for k, a in enumerate(members):
            for b in members[k + 1:]:
                link(a, b)
    for _ in range(chimera_edges):
        p, q = rng.integers(0, num_points, 2).tolist()
        if p != q and truth[p] and truth[q] and truth[p][0][0] != truth[q][-1][0]:
            link(truth[p][0], truth[q][-1])
    pairs = [
        SfMPair(i1, i2, np.array(r, dtype=np.int32), np.array(r, dtype=np.int32), valid=True)
        for (i1, i2), r in rows.items()
    ]
    return keypoints, pairs, truth


def _track_members(tracks: TrackSet) -> set[tuple[tuple[int, int], ...]]:
    return {
        tuple(sorted(zip(
            tracks.image_indices[s:e].tolist(), tracks.feature_indices[s:e].tolist(),
        )))
        for s, e in zip(tracks.offsets[:-1].tolist(), tracks.offsets[1:].tolist())
    }


def test_establish_tracks_recovers_conflict_free_ground_truth() -> None:
    keypoints, pairs, truth = _synthetic_track_problem(7)
    tracks = establish_tracks(
        keypoints, pairs, np.ones(len(keypoints), dtype=bool), min_num_view_per_track=3,
    )
    expected = {tuple(sorted(members)) for members in truth if len(members) >= 3}
    assert _track_members(tracks) == expected


def test_establish_tracks_truncates_long_tracks_instead_of_dropping_them() -> None:
    keypoints, pairs, truth = _synthetic_track_problem(11, num_points=60)
    tracks = establish_tracks(
        keypoints, pairs, np.ones(len(keypoints), dtype=bool),
        min_num_view_per_track=3, max_num_view_per_track=4,
    )
    long_truth = [m for m in truth if len(m) > 4]
    assert long_truth
    lengths = np.diff(tracks.offsets)
    assert lengths.max() == 4
    expected = {tuple(sorted(m)) for m in truth if len(m) >= 3}
    assert tracks.num_tracks == len(expected)
    for members in _track_members(tracks):
        assert any(set(members) <= set(full) for full in expected)


def test_establish_tracks_keeps_most_tracks_under_wrong_correspondences() -> None:
    keypoints, pairs, truth = _synthetic_track_problem(3, chimera_edges=40)
    tracks = establish_tracks(
        keypoints, pairs, np.ones(len(keypoints), dtype=bool), min_num_view_per_track=3,
    )
    expected = {tuple(sorted(members)) for members in truth if len(members) >= 3}
    recovered = _track_members(tracks) & expected
    assert len(recovered) >= int(0.85 * len(expected))
    for s, e in zip(tracks.offsets[:-1].tolist(), tracks.offsets[1:].tolist()):
        images = tracks.image_indices[s:e]
        assert len(set(images.tolist())) == len(images)


def test_complete_tracks_recovers_rejected_observations_and_removed_tracks() -> None:
    rng = np.random.default_rng(5)
    num_images, num_tracks = 5, 12
    centers = np.stack([np.linspace(-2.0, 2.0, num_images), np.zeros(num_images), np.zeros(num_images)], axis=1)
    rots = np.repeat(np.eye(3)[None], num_images, axis=0)
    trans = -centers
    pts = np.column_stack([
        rng.uniform(-1.0, 1.0, num_tracks), rng.uniform(-1.0, 1.0, num_tracks),
        rng.uniform(5.0, 8.0, num_tracks),
    ])
    pool = TrackSet(
        offsets=np.arange(num_tracks + 1, dtype=np.int64) * num_images,
        image_indices=np.tile(np.arange(num_images, dtype=np.int32), num_tracks),
        feature_indices=np.repeat(np.arange(num_tracks, dtype=np.int32), num_images),
    )
    p_cam = pts[pool.track_ids_per_observation()] + trans[pool.image_indices]
    norm_xy = p_cam[:, :2] / p_cam[:, 2:3]
    focal = np.full(num_images, 1000.0)

    # Survivors: tracks 0..7, each missing its observation in image 4. Tracks 8..11 were removed.
    keep = pool.track_ids_per_observation() < 8
    keep &= pool.image_indices != 4
    survivors = TrackSet(
        offsets=np.arange(9, dtype=np.int64) * 4,
        image_indices=pool.image_indices[keep],
        feature_indices=pool.feature_indices[keep],
    )
    # One observation of removed track 9 is an outlier (50 px off) and must stay rejected.
    norm_xy[9 * num_images + 2] += np.array([0.05, 0.0])

    completed, completed_pts = complete_tracks(
        pool, survivors, pts[:8], rots, trans, centers, np.ones(num_images, dtype=bool),
        norm_xy, focal, max_error_px=2.0, min_num_view_per_track=3,
    )
    assert completed.num_tracks == num_tracks
    lengths = np.diff(completed.offsets)
    assert lengths[:8].tolist() == [num_images] * 8
    assert sorted(lengths[8:].tolist()) == [4, 5, 5, 5]
    np.testing.assert_allclose(completed_pts[:8], pts[:8])
    np.testing.assert_allclose(completed_pts[8:], pts[8:], atol=1e-3)


def test_recover_essential_pose_keeps_far_points() -> None:
    from trainer.backend.sfm.view_graph import _recover_essential_pose

    rng = np.random.default_rng(1)
    depth = rng.uniform(5.0, 1000.0, 300)
    points = np.column_stack([
        rng.uniform(-0.3, 0.3, 300) * depth, rng.uniform(-0.3, 0.3, 300) * depth, depth,
    ])
    shifted = points + np.array([0.5, 0.0, 0.0])
    pts1 = points[:, :2] / points[:, 2:3]
    pts2 = shifted[:, :2] / shifted[:, 2:3]
    eye = np.eye(3)
    essential, _ = cv2.findEssentialMat(pts1, pts2, eye, cv2.RANSAC, 0.999, 1e-4)
    matches = np.column_stack([np.arange(300), np.arange(300)]).astype(np.int32)
    pose = _recover_essential_pose(
        essential, pts1, pts2, matches, np.ones(300, dtype=bool), eye,
    )
    assert pose is not None
    # Most of these points lie farther than 50 baselines away and must still count as inliers.
    assert len(pose[2]) == 300


def test_filter_inlier_ratio_uses_verified_correspondences() -> None:
    def make(verified: int, kept: int, raw: int) -> SfMPair:
        return SfMPair(
            0, 1,
            np.zeros((kept, 2), dtype=np.int32), np.zeros((kept, 2), dtype=np.int32),
            verified_matches=np.zeros((verified, 2), dtype=np.int32), raw_match_count=raw,
        )

    strong = make(verified=500, kept=450, raw=5000)
    weak = make(verified=500, kept=50, raw=600)
    raw_only = SfMPair(
        0, 1, np.zeros((40, 2), dtype=np.int32), np.zeros((40, 2), dtype=np.int32),
        raw_match_count=400,
    )
    assert filter_inlier_ratio([strong, weak, raw_only], min_inlier_ratio=0.25) == 2
    assert strong.valid and not weak.valid and not raw_only.valid


# ---------------------------------------------------------------------------
# Synthetic GPU Tests
# ---------------------------------------------------------------------------


def test_gpu_rotation_averager_recovers_rotations_with_gross_outliers(gpu_device) -> None:
    rng = np.random.default_rng(2026)
    num_views = 14
    gt_rots = np.zeros((num_views, 3, 3), dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for i in range(num_views):
        ang = 2.0 * np.pi * i / num_views
        eye = np.array([4.0 * np.cos(ang), 0.8 * np.sin(2.0 * ang), 4.0 * np.sin(ang)])
        gt_rots[i] = _look_at_rotation(eye, np.zeros(3), up)

    i1_list: list[int] = []
    i2_list: list[int] = []
    for i in range(num_views):
        for step in (1, 2, 3, 5):
            j = (i + step) % num_views
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in zip(i1_list, i2_list):
                i1_list.append(a)
                i2_list.append(b)

    pair_i1 = np.array(i1_list, dtype=np.int32)
    pair_i2 = np.array(i2_list, dtype=np.int32)
    num_edges = int(pair_i1.shape[0])

    rel_rots = np.zeros((num_edges, 3, 3), dtype=np.float64)
    weights = np.full(num_edges, 80.0, dtype=np.float64)
    num_outliers = max(1, int(round(0.15 * num_edges)))
    outlier_edges = set(rng.choice(num_edges, size=num_outliers, replace=False).tolist())

    for e in range(num_edges):
        u, v = int(pair_i1[e]), int(pair_i2[e])
        if e in outlier_edges:
            rand_axis = rng.normal(0.0, 1.0, size=3)
            rand_axis /= np.linalg.norm(rand_axis)
            rel_rots[e] = _so3_exp(rand_axis * rng.uniform(0.9, 2.6))
            weights[e] = 32.0
        else:
            noise_vec = np.deg2rad(0.45) * rng.normal(0.0, 1.0, size=3)
            rel_rots[e] = _so3_exp(noise_vec) @ (gt_rots[v] @ gt_rots[u].T)

    averager = RotationAverager.create(gpu_device, config=RotationAveragingConfig())
    res = averager.solve(
        num_views=num_views,
        pair_i1=pair_i1,
        pair_i2=pair_i2,
        rel_rotations=rel_rots,
        pair_weights=weights,
    )

    assert np.all(res.registered_mask)
    assert 0 < res.pcg_iterations < res.pcg_dispatched_iterations
    aligned = _align_global_rotations(res.cam_rotations, gt_rots)
    errs_deg = compute_relative_rotation_errors_deg(
        aligned,
        np.arange(num_views, dtype=np.int32),
        np.arange(num_views, dtype=np.int32),
        np.repeat(np.eye(3, dtype=np.float64)[None], num_views, axis=0),
    )
    # Direct geodesic angle between aligned[i] and gt_rots[i]:
    r_diff = np.einsum("nij,nkj->nik", aligned, gt_rots)
    traces = r_diff[:, 0, 0] + r_diff[:, 1, 1] + r_diff[:, 2, 2]
    geodesic_deg = np.degrees(np.arccos(np.clip(0.5 * (traces - 1.0), -1.0, 1.0)))

    assert np.all(np.isfinite(errs_deg))
    assert float(np.mean(geodesic_deg)) < 0.5
    assert float(np.max(geodesic_deg)) < 1.0


def test_gpu_slang_global_mapper_end_to_end_from_synthetic_database(
    gpu_device, tmp_path: Path
) -> None:
    db_path = tmp_path / "synthetic_scene.db"
    sparse_out = tmp_path / "sparse_out"
    gt = _build_synthetic_sfm_database(
        db_path,
        num_views=10,
        num_points=140,
        noise_px=0.25,
        outlier_pair_fraction=0.10,
        seed=4242,
    )

    progress_lines: list[str] = []
    mapper = SlangGlobalMapper(device=gpu_device, config=SlangSfMConfig())
    result = mapper.reconstruct(
        db_path,
        sparse_out,
        export_txt=True,
        progress=progress_lines.append,
    )

    assert np.all(result.registered_mask)
    assert result.output_dir == sparse_out / "0"
    assert any("[1/12] reading COLMAP database" in ln for ln in progress_lines)
    assert any("[12/12] wrote COLMAP sparse reconstruction" in ln for ln in progress_lines)
    assert any("BA round 1 prep=" in ln and "pcg_steps=" in ln for ln in progress_lines)

    # 1. Verify intrinsics self-calibration + BA refinement (unknown f + k1).
    est_params = result.cameras[0].params
    true_params = gt["true_params"]
    assert abs(est_params[0] - true_params[0]) / true_params[0] < 0.02
    assert abs(est_params[3] - true_params[3]) < 0.015

    # 2. Verify Sim(3)-aligned camera centers and rotations.
    scale, r_sim, t_sim = _umeyama_sim3(result.cam_centers, gt["cam_centers"])
    aligned_centers = scale * (result.cam_centers @ r_sim.T) + t_sim
    scene_radius = float(np.mean(np.linalg.norm(gt["cam_centers"], axis=1)))
    center_rmse = float(
        np.sqrt(np.mean(np.sum((aligned_centers - gt["cam_centers"]) ** 2, axis=1)))
    )
    assert center_rmse / scene_radius < 0.015

    aligned_rots = np.einsum("nij,kj->nik", result.cam_rotations, r_sim)
    r_diff = np.einsum("nij,nkj->nik", aligned_rots, gt["cam_rotations"])
    traces = r_diff[:, 0, 0] + r_diff[:, 1, 1] + r_diff[:, 2, 2]
    rot_err_deg = np.degrees(np.arccos(np.clip(0.5 * (traces - 1.0), -1.0, 1.0)))
    assert float(np.max(rot_err_deg)) < 1.0

    # 3. Verify 3D point cloud accuracy (nearest ground-truth landmark distance after Sim(3)).
    aligned_pts = scale * (result.pt_positions @ r_sim.T) + t_sim
    assert aligned_pts.shape[0] >= 90
    dists = np.linalg.norm(
        aligned_pts[:, None, :] - gt["pt_positions"][None, :, :],
        axis=-1,
    )
    min_dists = np.min(dists, axis=1)
    assert float(np.median(min_dists)) / scene_radius < 0.01

    # 4. Verify written COLMAP sparse binary files parse back identically.
    model = read_colmap_sparse(sparse_out)
    assert len(model.cameras) == 1
    assert len(model.images) == 10
    assert len(model.points3d) == result.pt_positions.shape[0]
    for im in model.images:
        q_rot = quat_wxyz_to_rotmat(im.quat_wxyz[None, :])[0]
        assert np.all(np.isfinite(q_rot)) and np.all(np.isfinite(im.trans))


def test_gpu_mapper_keeps_reconstructible_island_beside_larger_panorama(gpu_device, tmp_path):
    db_path = tmp_path / "mixed_components.db"
    _build_synthetic_sfm_database(
        db_path, num_views=6, num_points=100, noise_px=0.1, outlier_pair_fraction=0.0, seed=8484,
    )

    with sqlite3.connect(db_path) as db:
        last_id, camera_id = db.execute(
            "SELECT image_id, camera_id FROM images ORDER BY image_id DESC LIMIT 1"
        ).fetchone()
        rows, cols, blob = db.execute(
            "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (last_id,)
        ).fetchone()
        features = np.arange(rows, dtype="<u4")
        identity_matches = np.column_stack((features, features)).astype("<u4").tobytes()
        for i in range(last_id + 1, last_id + 9):
            db.execute("INSERT INTO images VALUES (?, ?, ?)", (i, f"panorama_{i}.png", camera_id))
            db.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (i, rows, cols, blob))
            if i > last_id + 1:
                db.execute(
                    "INSERT INTO two_view_geometries (pair_id, rows, cols, data, config) "
                    "VALUES (?, ?, 2, ?, ?)",
                    (encode_pair_id(i - 1, i), rows, identity_matches, int(TwoViewConfig.PANORAMIC)),
                )

    result = SlangGlobalMapper(device=gpu_device).reconstruct(db_path)

    registered = [image.name for image, ok in zip(result.images, result.registered_mask) if ok]
    assert len(registered) == 6
    assert all(name.startswith("frame_") for name in registered)
    assert result.tracks.num_tracks > 30
