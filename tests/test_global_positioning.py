# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit and synthetic GPU convergence tests for single-camera Global Positioning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm import (
    GlobalPositioner,
    GlobalPositioningBuffers,
    GlobalPositioningConfig,
    allocate_global_positioning_buffers,
    build_observation_csr,
    cam_rays_to_world_rays,
    denormalize_coordinates,
    make_shader_params,
    normalize_coordinates,
    world2cam_matrices,
    world2cam_translations,
)
from trainer.backend.sfm.buffers import (
    pack_vec3_as_float4,
    reduction_block_count,
    unpack_float4_vec3,
    unpack_float_1d,
    unpack_sym3x3,
    upload_problem_buffers,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Synthetic geometry & alignment helpers (strictly synthetic, no external data)
# ---------------------------------------------------------------------------


def _look_at_rotation(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build world-to-camera SO(3) rotation matrix looking from eye toward target."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up_ortho = np.cross(right, forward)
    rot = np.stack([right, up_ortho, forward], axis=0)
    if np.linalg.det(rot) < 0.0:
        rot[0] = -rot[0]
    return rot


def _make_synthetic_rig_scene(
    *,
    num_cameras: int = 16,
    num_points: int = 120,
    scene_scale: float = 1.0,
    scene_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    obs_keep_prob: float = 0.85,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a well-conditioned two-ring camera rig observing an interior 3D point cloud."""
    rng = np.random.default_rng(seed)
    offset = np.asarray(scene_offset, dtype=np.float64)

    pts = rng.uniform(-1.0, 1.0, size=(num_points, 3)) * (0.9 * scene_scale) + offset

    cams = np.zeros((num_cameras, 3), dtype=np.float64)
    rots = np.zeros((num_cameras, 3, 3), dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for i in range(num_cameras):
        theta = 2.0 * np.pi * (i / num_cameras)
        ring_z = 0.65 * np.sin(2.0 * theta) + (0.4 if (i % 2 == 0) else -0.4)
        radius = 2.8 * (1.0 + 0.15 * np.cos(3.0 * theta))
        eye = np.array([radius * np.cos(theta), radius * np.sin(theta), ring_z]) * scene_scale + offset
        jitter_target = offset + rng.normal(scale=0.1 * scene_scale, size=3)
        cams[i] = eye
        rots[i] = _look_at_rotation(eye, jitter_target, up)

    cam_idx_list = []
    pt_idx_list = []
    for p in range(num_points):
        chosen = [i for i in range(num_cameras) if rng.random() < obs_keep_prob]
        if len(chosen) < 4:
            chosen = list(rng.choice(num_cameras, size=min(4, num_cameras), replace=False))
        for i in chosen:
            cam_idx_list.append(i)
            pt_idx_list.append(p)

    # Shuffle observation order so CSR sorting and inverse permutation are exercised.
    num_obs = len(cam_idx_list)
    shuffle = rng.permutation(num_obs)
    cam_indices = np.asarray(cam_idx_list, dtype=np.int32)[shuffle]
    pt_indices = np.asarray(pt_idx_list, dtype=np.int32)[shuffle]

    vecs = pts[pt_indices] - cams[cam_indices]
    dists = np.linalg.norm(vecs, axis=1)
    world_rays = vecs / dists[:, None]
    cam_rays = np.einsum("kij,kj->ki", rots[cam_indices], world_rays)
    true_scales = 1.0 / dists

    return {
        "cam_centers": cams,
        "cam_rotations": rots,
        "pt_positions": pts,
        "cam_indices": cam_indices,
        "pt_indices": pt_indices,
        "world_rays": world_rays,
        "cam_rays": cam_rays,
        "true_scales": true_scales,
    }


def _umeyama_align(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_rotation: bool = True,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute similarity transform (s, R, t) minimizing ||s * R * src + t - dst||_F^2.

    Note: when camera rotations are fixed, global positioning has only a 4-DoF similarity
    gauge (global scale + 3D translation, with R = I); supporting both R = I and full Umeyama
    SO(3) lets tests verify orientation preservation as well.
    """
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    x = src - mu_src
    y = dst - mu_dst

    if with_rotation:
        cov = (y.T @ x) / src.shape[0]
        u, d, vt = np.linalg.svd(cov)
        sign = np.ones(3, dtype=np.float64)
        if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
            sign[2] = -1.0
        rot = u @ np.diag(sign) @ vt
        if with_scale:
            var_src = float(np.mean(np.sum(x * x, axis=1)))
            scale = float(np.sum(d * sign) / max(var_src, 1e-30))
        else:
            scale = 1.0
    else:
        rot = np.eye(3, dtype=np.float64)
        if with_scale:
            denom = float(np.sum(x * x))
            scale = float(np.sum(x * y) / max(denom, 1e-30))
        else:
            scale = 1.0

    trans = mu_dst - scale * (rot @ mu_src)
    return scale, rot, trans


def _apply_transform(pts: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return scale * (pts @ rot.T) + trans[None, :]


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def _reference_double_schur_float64(
    *,
    cam_centers: np.ndarray,
    pt_positions: np.ndarray,
    world_rays: np.ndarray,
    obs_weights: np.ndarray,
    obs_scales: np.ndarray,
    scale_fixed: np.ndarray,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
    anchor_cam: int,
    anchor_origin: np.ndarray,
    cfg: GlobalPositioningConfig,
    lam: float,
) -> dict[str, np.ndarray]:
    """Exact dense float64 reference for U, V, V^-1, W, b_p, b_schur, and S = U - W V^-1 W^T."""
    n_c = cam_centers.shape[0]
    n_p = pt_positions.shape[0]
    n_o = world_rays.shape[0]

    U = np.zeros((n_c, 3, 3), dtype=np.float64)
    V = np.zeros((n_p, 3, 3), dtype=np.float64)
    W = np.zeros((3 * n_c, 3 * n_p), dtype=np.float64)
    b_c = np.zeros((n_c, 3), dtype=np.float64)
    b_p = np.zeros((n_p, 3), dtype=np.float64)

    eye3 = np.eye(3, dtype=np.float64)
    for k in range(n_o):
        i = int(cam_indices[k])
        p = int(pt_indices[k])
        d_k = world_rays[k]
        gamma_k = float(obs_weights[k])
        s_k = float(obs_scales[k])
        v_k = pt_positions[p] - cam_centers[i]
        e_k = d_k - s_k * v_k
        r_k = gamma_k * e_k
        r_norm = float(np.linalg.norm(r_k))
        w_k = min(1.0, cfg.huber_delta / max(r_norm, 1e-12))
        alpha_sq = w_k * gamma_k * gamma_k
        a_k = alpha_sq * s_k * s_k
        g_s = alpha_sq * float(np.dot(v_k, e_k))

        active_lower = (s_k <= np.float32(cfg.min_scale)) and (g_s <= 0.0)
        active_upper = (s_k >= np.float32(cfg.max_scale)) and (g_s >= 0.0)
        if scale_fixed[k] or active_lower or active_upper:
            E_k = a_k * eye3
            b_k = (-alpha_sq * s_k) * e_k
        else:
            h_ss = alpha_sq * float(np.dot(v_k, v_k))
            mu_s = h_ss + lam * max(h_ss, cfg.diag_floor)
            u_k = (alpha_sq * s_k) * v_k
            q_k = u_k / np.sqrt(mu_s)
            E_k = a_k * eye3 - np.outer(q_k, q_k)
            b_k = (-alpha_sq * s_k) * e_k + (g_s / mu_s) * u_k

        U[i] += E_k
        V[p] += E_k
        W[3 * i : 3 * i + 3, 3 * p : 3 * p + 3] -= E_k
        b_c[i] += b_k
        b_p[p] -= b_k

    U[anchor_cam] += cfg.anchor_weight * eye3
    b_c[anchor_cam] -= cfg.anchor_weight * (cam_centers[anchor_cam] - anchor_origin)

    for i in range(n_c):
        d = np.diag(U[i]).copy()
        U[i, [0, 1, 2], [0, 1, 2]] = d + lam * np.maximum(d, cfg.diag_floor)
    for p in range(n_p):
        d = np.diag(V[p]).copy()
        V[p, [0, 1, 2], [0, 1, 2]] = d + lam * np.maximum(d, cfg.diag_floor)

    U_inv = np.linalg.inv(U)
    V_inv = np.linalg.inv(V)

    U_dense = np.zeros((3 * n_c, 3 * n_c), dtype=np.float64)
    for i in range(n_c):
        U_dense[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = U[i]

    V_inv_dense = np.zeros((3 * n_p, 3 * n_p), dtype=np.float64)
    for p in range(n_p):
        V_inv_dense[3 * p : 3 * p + 3, 3 * p : 3 * p + 3] = V_inv[p]

    S = U_dense - W @ V_inv_dense @ W.T
    b_schur = (b_c.reshape(-1) - W @ (V_inv_dense @ b_p.reshape(-1))).reshape(n_c, 3)

    return {
        "U": U,
        "U_inv": U_inv,
        "V": V,
        "V_inv": V_inv,
        "W": W,
        "b_p": b_p,
        "b_schur": b_schur,
        "S": S,
    }


# ---------------------------------------------------------------------------
# CPU tests (run under pytest -m "not gpu")
# ---------------------------------------------------------------------------


def test_sfm_conventions_and_strict_ascii() -> None:
    assert issubclass(GlobalPositioner, ComputePass)
    assert GlobalPositioner.KERNELS
    assert hasattr(GlobalPositioningBuffers, "__dataclass_fields__")
    assert hasattr(GlobalPositioningConfig, "__dataclass_fields__")

    sfm_files = [
        ROOT / "shaders" / "sfm" / "global_positioning_types.slang",
        ROOT / "shaders" / "sfm" / "global_positioning.slang",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "__init__.py",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "buffers.py",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "global_positioning.py",
        Path(__file__).resolve(),
    ]
    for path in sfm_files:
        text = path.read_text(encoding="utf-8")
        assert text.isascii(), f"Non-ASCII character found in {path}"


def test_observation_components_order_anchors_and_isolated_cameras() -> None:
    from trainer.backend.sfm.global_positioning import find_observation_components

    # Component A: cameras 0, 1 and points 0, 1 (camera 1 sees two points).
    # Component B: camera 3 and point 2. Camera 2 and point 3 are isolated.
    cam_indices = np.array([0, 1, 1, 3, 3, 3], dtype=np.int64)
    pt_indices = np.array([0, 0, 1, 2, 2, 2], dtype=np.int64)
    count, cam_comp, pt_comp, anchors = find_observation_components(
        4, 4, cam_indices, pt_indices,
    )
    assert count == 3
    # Component B has three camera observations, A has three: tie broken by lowest camera.
    assert cam_comp.tolist() == [0, 0, 2, 1]
    assert pt_comp.tolist() == [0, 0, 1, -1]
    assert anchors == [1, 3, 2]


def test_csr_builder_ordering_and_invariants() -> None:
    rng = np.random.default_rng(123)
    num_cameras = 7
    num_points = 11
    # Camera 4 and point 6 are intentionally left isolated (0 observations).
    active_cams = np.array([0, 1, 2, 3, 5, 6], dtype=np.int32)
    active_pts = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10], dtype=np.int32)

    cam_idx = rng.choice(active_cams, size=60)
    pt_idx = rng.choice(active_pts, size=60)
    # Give camera 3 the clear highest degree.
    cam_idx = np.concatenate([cam_idx, np.full(25, 3, dtype=np.int32)])
    pt_idx = np.concatenate([pt_idx, rng.choice(active_pts, size=25)])

    csr = build_observation_csr(num_cameras, num_points, cam_idx, pt_idx)
    n_obs = cam_idx.shape[0]

    assert csr.anchor_cam == 3
    assert csr.pt_offsets.shape == (num_points + 1,)
    assert csr.cam_offsets.shape == (num_cameras + 1,)
    assert int(csr.pt_offsets[0]) == 0 and int(csr.pt_offsets[-1]) == n_obs
    assert int(csr.cam_offsets[0]) == 0 and int(csr.cam_offsets[-1]) == n_obs
    assert np.all(np.diff(csr.pt_offsets.astype(np.int64)) >= 0)
    assert np.all(np.diff(csr.cam_offsets.astype(np.int64)) >= 0)

    # Isolated point 6 and isolated camera 4 have zero-length segments.
    assert csr.pt_offsets[6] == csr.pt_offsets[7]
    assert csr.cam_offsets[4] == csr.cam_offsets[5]

    # Point-sorted contiguous invariant and secondary cam_idx sort within each point.
    assert np.all(csr.pt_indices[:-1] <= csr.pt_indices[1:])
    for p in range(num_points):
        s, e = int(csr.pt_offsets[p]), int(csr.pt_offsets[p + 1])
        assert np.all(csr.pt_indices[s:e] == p)
        if e - s > 1:
            assert np.all(csr.cam_indices[s : e - 1] <= csr.cam_indices[s + 1 : e])

    # Camera CSR segment invariant and strictly increasing observation index k within each camera.
    assert sorted(csr.cam_obs_indices.tolist()) == list(range(n_obs))
    for i in range(num_cameras):
        s, e = int(csr.cam_offsets[i]), int(csr.cam_offsets[i + 1])
        obs_slice = csr.cam_obs_indices[s:e]
        assert np.all(csr.cam_indices[obs_slice] == i)
        if e - s > 1:
            assert np.all(obs_slice[:-1] < obs_slice[1:])

    # Permutation round-trip invariant.
    payload = rng.normal(size=n_obs)
    np.testing.assert_array_equal(payload[csr.perm][csr.inv_perm], payload)


def test_coordinate_normalization_round_trip_and_residual_invariance() -> None:
    scene = _make_synthetic_rig_scene(
        num_cameras=8,
        num_points=30,
        scene_scale=175.0,
        scene_offset=(-80.0, 240.0, 45.0),
        seed=7,
    )
    cams = scene["cam_centers"]
    pts = scene["pt_positions"]
    scales = scene["true_scales"] * 1.15
    n_obs = scales.shape[0]
    fixed = np.zeros(n_obs, dtype=bool)
    fixed[::3] = True
    # Put an extreme fixed scale value outside [min_scale, max_scale] after scaling to ensure
    # fixed priors are never altered by free-scale clamping.
    scales[0] = 1e-7
    fixed[0] = True

    norm_cams, norm_pts, norm_scales, norm = normalize_coordinates(
        cams,
        pts,
        n_obs,
        obs_scales=scales,
        scale_fixed=fixed,
        min_scale=1e-4,
        max_scale=1e4,
    )

    all_norm = np.concatenate([norm_cams, norm_pts], axis=0)
    med_rad = float(np.median(np.linalg.norm(all_norm, axis=1)))
    assert np.isclose(med_rad, 1.0, rtol=1e-12)

    # Residual invariance: d_k - s_k (X_p - c_i) == d_k - norm_s_k (norm_X_p - norm_c_i).
    ci = scene["cam_indices"]
    pi = scene["pt_indices"]
    rays = scene["world_rays"]
    res_world = rays - scales[:, None] * (pts[pi] - cams[ci])
    res_norm = rays - norm_scales[:, None] * (norm_pts[pi] - norm_cams[ci])
    np.testing.assert_allclose(res_norm, res_world, rtol=1e-12, atol=1e-12)

    rec_cams, rec_pts, rec_scales = denormalize_coordinates(
        norm_cams, norm_pts, norm_scales, norm
    )
    np.testing.assert_allclose(rec_cams, cams, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rec_pts, pts, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rec_scales, scales, rtol=1e-12, atol=1e-12)

    # All-zero degenerate initialization falls back to unit scale without NaN/ZeroDivisionError.
    z_cams = np.zeros((3, 3), dtype=np.float64)
    z_pts = np.zeros((4, 3), dtype=np.float64)
    nc, np_out, ns, z_norm = normalize_coordinates(z_cams, z_pts, 5)
    assert z_norm.scale == 1.0
    assert np.all(nc == 0.0) and np.all(np_out == 0.0) and np.all(ns == 1.0)


def test_world2cam_and_ray_conversions() -> None:
    scene = _make_synthetic_rig_scene(num_cameras=6, num_points=20, seed=19)
    rots = scene["cam_rotations"]
    cams = scene["cam_centers"]

    t = world2cam_translations(rots, cams)
    w2c = world2cam_matrices(rots, cams)
    assert t.shape == (6, 3)
    assert w2c.shape == (6, 4, 4)

    for i in range(6):
        np.testing.assert_allclose(t[i], -rots[i] @ cams[i], rtol=1e-13, atol=1e-13)
        hom_c = np.append(cams[i], 1.0)
        np.testing.assert_allclose(w2c[i] @ hom_c, np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-13)

    d_from_cam = cam_rays_to_world_rays(rots, scene["cam_indices"], scene["cam_rays"] * 3.7)
    np.testing.assert_allclose(d_from_cam, scene["world_rays"], rtol=1e-13, atol=1e-13)


def test_input_validation_errors() -> None:
    # Config validation
    with pytest.raises(ValueError, match="huber_delta"):
        GlobalPositioningConfig(huber_delta=0.0)
    with pytest.raises(ValueError, match="min_scale"):
        GlobalPositioningConfig(min_scale=10.0, max_scale=1.0)
    with pytest.raises(ValueError, match="pcg_check_interval"):
        GlobalPositioningConfig(pcg_check_interval=0)
    with pytest.raises(ValueError, match="step_tolerance"):
        GlobalPositioningConfig(step_tolerance=-1e-4)

    # CSR bounds and dtypes
    with pytest.raises(ValueError, match="num_cameras"):
        build_observation_csr(0, 3, np.array([0]), np.array([0]))
    with pytest.raises(ValueError, match="out of bounds"):
        build_observation_csr(2, 3, np.array([0, 2]), np.array([0, 1]))
    with pytest.raises(ValueError, match="out of bounds"):
        build_observation_csr(2, 3, np.array([0, -1]), np.array([0, 1]))
    with pytest.raises(ValueError, match="integer dtype"):
        build_observation_csr(2, 3, np.array([0.0, 1.0]), np.array([0, 1]))
    with pytest.raises(ValueError, match="not be empty"):
        world2cam_translations(np.zeros((0, 3, 3)), np.zeros((0, 3)))

    # Non-finite and non-SO(3) checks
    bad_rot = np.eye(3)[None, :, :].copy()
    bad_rot[0, 0, 0] = -1.0  # det = -1 reflection
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        world2cam_translations(bad_rot, np.zeros((1, 3)))

    non_ortho = np.eye(3)[None, :, :] * 2.0
    with pytest.raises(ValueError, match="orthogonal"):
        world2cam_translations(non_ortho, np.zeros((1, 3)))

    nan_centers = np.array([[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        world2cam_translations(np.eye(3)[None, :, :], nan_centers)

    # Degenerate zero ray
    with pytest.raises(ValueError, match="degenerate"):
        cam_rays_to_world_rays(
            np.eye(3)[None, :, :],
            np.array([0], dtype=np.int32),
            np.array([[0.0, 0.0, 0.0]]),
        )

    # Missing obs_scales when scale_fixed is set, or non-positive scales
    with pytest.raises(ValueError, match="init_obs_scales is required"):
        normalize_coordinates(
            np.zeros((2, 3)),
            np.ones((2, 3)),
            2,
            obs_scales=None,
            scale_fixed=np.array([True, False]),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        normalize_coordinates(
            np.zeros((2, 3)),
            np.ones((2, 3)),
            2,
            obs_scales=np.array([1.0, -0.5]),
        )

    # GlobalPositioner.solve() input validation branches (runs pure CPU before GPU upload)
    from types import SimpleNamespace

    fake_lib = SimpleNamespace(
        device=None,
        session=None,
        load=lambda specs: SimpleNamespace(**specs),
    )
    cpu_pos = GlobalPositioner(commands=None, kernels=fake_lib)  # type: ignore[arg-type]
    valid_rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], 2, axis=0)
    valid_cams = np.zeros((2, 3), dtype=np.float64)
    valid_pts = np.ones((2, 3), dtype=np.float64)
    valid_ci = np.array([0, 1], dtype=np.int32)
    valid_pi = np.array([0, 1], dtype=np.int32)
    valid_rays = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    with pytest.raises(ValueError, match="exactly one of world_rays or cam_rays"):
        cpu_pos.solve(
            cam_rotations=valid_rots,
            cam_indices=valid_ci,
            pt_indices=valid_pi,
            init_cam_centers=valid_cams,
            init_pt_positions=valid_pts,
        )
    with pytest.raises(ValueError, match="exactly one of world_rays or cam_rays"):
        cpu_pos.solve(
            cam_rotations=valid_rots,
            cam_indices=valid_ci,
            pt_indices=valid_pi,
            init_cam_centers=valid_cams,
            init_pt_positions=valid_pts,
            world_rays=valid_rays,
            cam_rays=valid_rays,
        )
    with pytest.raises(ValueError, match="obs_weights must be strictly positive"):
        cpu_pos.solve(
            cam_rotations=valid_rots,
            cam_indices=valid_ci,
            pt_indices=valid_pi,
            init_cam_centers=valid_cams,
            init_pt_positions=valid_pts,
            world_rays=valid_rays,
            obs_weights=np.array([1.0, 0.0]),
        )


# ---------------------------------------------------------------------------
# GPU tests (run on available backends via session-pooled gpu_device fixture)
# ---------------------------------------------------------------------------


def test_gpu_single_step_schur_matches_float64_reference(gpu_device) -> None:
    """Verify GPU Schur assembly (U, V^-1, b_p, b_schur, rz0) and S * p against float64 NumPy."""
    # Give each camera >256 observations (300 points, ~88% visibility -> ~264 obs/camera)
    # so the 256-lane workgroup loop in assembleCameras and pcgGatherCameraSp exercises
    # multiple strides per workgroup.
    scene = _make_synthetic_rig_scene(
        num_cameras=6,
        num_points=300,
        obs_keep_prob=0.9,
        seed=101,
    )
    rng = np.random.default_rng(102)
    n_c = 6
    n_p = 300
    n_o = scene["cam_indices"].shape[0]

    cams = scene["cam_centers"] + rng.normal(scale=0.35, size=(n_c, 3))
    pts = scene["pt_positions"] + rng.normal(scale=0.35, size=(n_p, 3))
    scales = scene["true_scales"] * rng.uniform(0.6, 1.5, size=n_o)
    weights = np.where(rng.random(n_o) < 0.4, 0.5, 1.0)
    fixed = rng.random(n_o) < 0.25

    cfg = GlobalPositioningConfig(huber_delta=0.1, anchor_weight=1.25, diag_floor=1e-6)
    lam = 0.05

    csr = build_observation_csr(n_c, n_p, scene["cam_indices"], scene["pt_indices"])
    sorted_rays = scene["world_rays"][csr.perm]
    sorted_weights = weights[csr.perm]
    sorted_scales = scales[csr.perm]
    sorted_fixed = fixed[csr.perm]
    # Deliberately offset anchor_origin from cams[anchor_cam] to test the anchor RHS force too.
    anchor_origin = cams[csr.anchor_cam] - np.array([0.2, -0.15, 0.3], dtype=np.float64)

    # Cast inputs through float32 first so the float64 reference starts from exact GPU inputs.
    cams32 = cams.astype(np.float32).astype(np.float64)
    pts32 = pts.astype(np.float32).astype(np.float64)
    rays32 = sorted_rays.astype(np.float32).astype(np.float64)
    weights32 = sorted_weights.astype(np.float32).astype(np.float64)
    scales32 = sorted_scales.astype(np.float32).astype(np.float64)
    anchor32 = anchor_origin.astype(np.float32).astype(np.float64)

    ref = _reference_double_schur_float64(
        cam_centers=cams32,
        pt_positions=pts32,
        world_rays=rays32,
        obs_weights=weights32,
        obs_scales=scales32,
        scale_fixed=sorted_fixed,
        cam_indices=csr.cam_indices,
        pt_indices=csr.pt_indices,
        anchor_cam=csr.anchor_cam,
        anchor_origin=anchor32,
        cfg=cfg,
        lam=lam,
    )

    positioner = GlobalPositioner.create(gpu_device, config=cfg)
    buffers = allocate_global_positioning_buffers(gpu_device, n_c, n_p, n_o)
    upload_problem_buffers(
        buffers,
        pt_offsets=csr.pt_offsets,
        cam_offsets=csr.cam_offsets,
        cam_obs_indices=csr.cam_obs_indices,
        sorted_cam_indices=csr.cam_indices,
        sorted_pt_indices=csr.pt_indices,
        sorted_scale_fixed=sorted_fixed.astype(np.uint32),
        sorted_world_rays=rays32,
        sorted_weights=weights32,
        norm_cam_centers=cams32,
        norm_pt_positions=pts32,
        sorted_norm_scales=scales32,
    )
    params = make_shader_params(
        num_cameras=n_c,
        num_points=n_p,
        num_observations=n_o,
        anchor_cam=csr.anchor_cam,
        anchor_origin=anchor32,
        config=cfg,
        lambda_val=lam,
    )
    cam_dot_blocks = reduction_block_count(n_c)
    tol_sq = float(cfg.pcg_tolerance ** 2)

    positioner._submit_and_wait(
        "test_assemble_schur",
        lambda: positioner.record_assemble_schur(buffers, params, cam_dot_blocks, tol_sq),
    )

    got_U = unpack_sym3x3(buffers.cam_U, n_c, buffers.sym_layout)
    got_U_inv = unpack_sym3x3(buffers.cam_U_inv, n_c, buffers.sym_layout)
    got_V_inv = unpack_sym3x3(buffers.pt_V_inv, n_p, buffers.sym_layout)
    got_bp = unpack_float4_vec3(buffers.pt_b, n_p)
    got_bschur = unpack_float4_vec3(buffers.cam_b_schur, n_c)
    got_rz, got_rz0 = positioner._read_pcg_rz(buffers)

    np.testing.assert_allclose(got_U, ref["U"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_U_inv, ref["U_inv"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_V_inv, ref["V_inv"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_bp, ref["b_p"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_bschur, ref["b_schur"], rtol=1e-4, atol=1e-5)

    ref_z0 = np.einsum("nij,nj->ni", ref["U_inv"], ref["b_schur"])
    ref_rz0 = float(np.sum(ref["b_schur"] * ref_z0))
    assert np.isclose(got_rz, ref_rz0, rtol=1e-4, atol=1e-5)
    assert np.isclose(got_rz0, ref_rz0, rtol=1e-4, atol=1e-5)

    # Test matrix-free pcgGatherCameraSp / S * p on an arbitrary probe vector p.
    probe_p = rng.normal(size=(n_c, 3)).astype(np.float32)
    buffers.pcg_p.copy_from_numpy(pack_vec3_as_float4(probe_p).reshape(-1))
    positioner._submit_and_wait(
        "test_apply_sp",
        lambda: positioner.record_apply_schur_operator(buffers),
    )
    got_sp = unpack_float4_vec3(buffers.pcg_q, n_c).reshape(-1)
    ref_sp = ref["S"] @ probe_p.astype(np.float64).reshape(-1)
    np.testing.assert_allclose(got_sp, ref_sp, rtol=1e-4, atol=1e-4)


def test_gpu_convergence_clean_calibrated_rays(gpu_device) -> None:
    """(a) Clean calibrated rays from completely random initialization."""
    scene = _make_synthetic_rig_scene(num_cameras=16, num_points=100, seed=201)
    rng = np.random.default_rng(202)

    init_cams = rng.normal(scale=1.0, size=scene["cam_centers"].shape)
    init_pts = rng.normal(scale=1.0, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(function_tolerance=1e-6, max_iterations=100),
    )
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        cam_rays=scene["cam_rays"],
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    assert res.final_cost < 1e-6
    assert res.accepted_steps >= 1
    s, rot, t = _umeyama_align(res.cam_centers, scene["cam_centers"])
    aligned_cams = _apply_transform(res.cam_centers, s, rot, t)
    aligned_pts = _apply_transform(res.pt_positions, s, rot, t)

    assert _rmse(aligned_cams, scene["cam_centers"]) < 1e-3
    assert _rmse(aligned_pts, scene["pt_positions"]) < 1e-3
    np.testing.assert_allclose(rot, np.eye(3), atol=1e-3)
    np.testing.assert_allclose(
        res.world2cam_t,
        world2cam_translations(scene["cam_rotations"], res.cam_centers),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gpu_convergence_mixed_calibrated_and_uncalibrated(gpu_device) -> None:
    """(b) Mix of calibrated (1.0) and uncalibrated (0.5) observation weights."""
    scene = _make_synthetic_rig_scene(num_cameras=16, num_points=100, seed=301)
    rng = np.random.default_rng(302)

    # Assign 0.5 weight to half the cameras (uncalibrated views) and 1.0 to calibrated views.
    obs_weights = np.where((scene["cam_indices"] % 2) == 0, 1.0, 0.5)
    init_cams = rng.uniform(-1.5, 1.5, size=scene["cam_centers"].shape)
    init_pts = rng.uniform(-1.5, 1.5, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(function_tolerance=1e-6, max_iterations=100),
    )
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        obs_weights=obs_weights,
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    assert res.final_cost < 1e-6
    s, rot, t = _umeyama_align(res.cam_centers, scene["cam_centers"])
    aligned_cams = _apply_transform(res.cam_centers, s, rot, t)
    aligned_pts = _apply_transform(res.pt_positions, s, rot, t)

    assert _rmse(aligned_cams, scene["cam_centers"]) < 1e-3
    assert _rmse(aligned_pts, scene["pt_positions"]) < 1e-3


def test_gpu_convergence_noisy_rays_with_severe_outliers(gpu_device) -> None:
    """(c) Noisy inlier rays + 15% gross random-direction outliers verifying Huber robustness."""
    scene = _make_synthetic_rig_scene(
        num_cameras=20,
        num_points=140,
        obs_keep_prob=0.9,
        seed=401,
    )
    rng = np.random.default_rng(402)
    n_o = scene["world_rays"].shape[0]

    # Add 0.003 rad (~1.5 px at f=500) Gaussian perturbation to all rays.
    corrupted_rays = scene["world_rays"] + rng.normal(scale=0.003, size=(n_o, 3))
    corrupted_rays /= np.linalg.norm(corrupted_rays, axis=1, keepdims=True)

    # Corrupt 15% of observations into uniform random unit sphere directions (including opposite hemisphere).
    num_outliers = int(0.15 * n_o)
    outlier_idx = rng.choice(n_o, size=num_outliers, replace=False)
    rand_dirs = rng.normal(size=(num_outliers, 3))
    rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    corrupted_rays[outlier_idx] = rand_dirs

    # Perturbed / noisy initialization (standard deviation 0.8 around true positions, wrong scale).
    init_cams = 0.5 * scene["cam_centers"] + rng.normal(scale=0.8, size=scene["cam_centers"].shape)
    init_pts = 0.5 * scene["pt_positions"] + rng.normal(scale=0.8, size=scene["pt_positions"].shape)

    huber_pos = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(huber_delta=0.1, max_iterations=100),
    )
    res_huber = huber_pos.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=corrupted_rays,
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    # Compare against non-robust L2 (huge huber_delta = 100.0) to prove Huber outlier rejection.
    l2_pos = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(huber_delta=100.0, max_iterations=100),
    )
    res_l2 = l2_pos.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=corrupted_rays,
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    s_h, r_h, t_h = _umeyama_align(res_huber.cam_centers, scene["cam_centers"])
    cam_rmse_huber = _rmse(_apply_transform(res_huber.cam_centers, s_h, r_h, t_h), scene["cam_centers"])
    pt_rmse_huber = _rmse(_apply_transform(res_huber.pt_positions, s_h, r_h, t_h), scene["pt_positions"])

    s_l2, r_l2, t_l2 = _umeyama_align(res_l2.cam_centers, scene["cam_centers"])
    cam_rmse_l2 = _rmse(_apply_transform(res_l2.cam_centers, s_l2, r_l2, t_l2), scene["cam_centers"])

    assert cam_rmse_huber < 2.5e-2
    assert pt_rmse_huber < 4.0e-2
    assert cam_rmse_huber < 0.25 * cam_rmse_l2


def test_gpu_convergence_fixed_depth_priors_recover_metric_scale(gpu_device) -> None:
    """(d) Fixed depth priors recover true metric scale despite arbitrary initial scale."""
    true_world_scale = 35.0
    scene = _make_synthetic_rig_scene(
        num_cameras=14,
        num_points=90,
        scene_scale=true_world_scale,
        scene_offset=(120.0, -50.0, 15.0),
        seed=501,
    )
    rng = np.random.default_rng(502)
    n_o = scene["true_scales"].shape[0]

    # Fix 25% of observation inverse depths to their ground-truth metric values; initialize
    # camera/point positions at a completely wrong world scale (~1.5 instead of 35.0!).
    scale_fixed = np.zeros(n_o, dtype=bool)
    scale_fixed[::4] = True
    init_scales = np.ones(n_o, dtype=np.float64) * 0.5
    init_scales[scale_fixed] = scene["true_scales"][scale_fixed]

    init_cams = rng.normal(scale=1.5, size=scene["cam_centers"].shape)
    init_pts = rng.normal(scale=1.5, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(function_tolerance=1e-6, max_iterations=100),
    )
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
        init_obs_scales=init_scales,
        scale_fixed=scale_fixed,
    )

    # Check fitted similarity scale is ~1.0 (true metric scale recovered without rescaling).
    fitted_scale, _, _ = _umeyama_align(
        res.cam_centers, scene["cam_centers"], with_rotation=False, with_scale=True
    )
    assert abs(fitted_scale - 1.0) < 2e-3

    # Pure translation alignment ONLY (scale=1, R=I) must match ground truth at metric scale.
    _, rot_id, trans_only = _umeyama_align(
        res.cam_centers, scene["cam_centers"], with_rotation=False, with_scale=False
    )
    metric_cams = _apply_transform(res.cam_centers, 1.0, rot_id, trans_only)
    metric_pts = _apply_transform(res.pt_positions, 1.0, rot_id, trans_only)

    assert _rmse(metric_cams, scene["cam_centers"]) / true_world_scale < 2e-3
    assert _rmse(metric_pts, scene["pt_positions"]) / true_world_scale < 2e-3
    np.testing.assert_allclose(
        res.obs_scales[scale_fixed],
        scene["true_scales"][scale_fixed],
        rtol=1e-12,
        atol=1e-12,
    )


def test_gpu_isolated_camera_and_point_produce_no_nans(gpu_device) -> None:
    """(e) Zero-observation camera and zero-observation 3D point converge cleanly without NaNs."""
    scene = _make_synthetic_rig_scene(num_cameras=10, num_points=50, seed=601)
    rng = np.random.default_rng(602)

    # Append 1 isolated camera (index 10) and 2 isolated 3D points (indices 50, 51).
    rots = np.concatenate([scene["cam_rotations"], np.eye(3, dtype=np.float64)[None, :, :]], axis=0)
    isolated_cam_init = np.array([[7.5, -3.25, 1.0]], dtype=np.float64)
    isolated_pts_init = np.array([[-4.0, 2.0, 9.0], [1.5, -6.0, -2.5]], dtype=np.float64)

    init_cams = np.concatenate(
        [scene["cam_centers"] + rng.normal(scale=0.6, size=(10, 3)), isolated_cam_init],
        axis=0,
    )
    init_pts = np.concatenate(
        [scene["pt_positions"] + rng.normal(scale=0.6, size=(50, 3)), isolated_pts_init],
        axis=0,
    )

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(function_tolerance=1e-6, max_iterations=100),
    )
    res = positioner.solve(
        cam_rotations=rots,
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    assert np.all(np.isfinite(res.cam_centers))
    assert np.all(np.isfinite(res.pt_positions))
    assert np.all(np.isfinite(res.obs_scales))
    assert np.all(np.isfinite(res.world2cam))
    assert np.isfinite(res.initial_cost) and np.isfinite(res.final_cost)

    # Isolated camera and points experienced zero step updates and remain at their initial coordinates.
    np.testing.assert_allclose(res.cam_centers[10:], isolated_cam_init, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res.pt_positions[50:], isolated_pts_init, rtol=1e-5, atol=1e-5)

    # Connected subset still converges accurately.
    s, rot, t = _umeyama_align(res.cam_centers[:10], scene["cam_centers"])
    assert _rmse(_apply_transform(res.cam_centers[:10], s, rot, t), scene["cam_centers"]) < 1e-3
    assert _rmse(_apply_transform(res.pt_positions[:50], s, rot, t), scene["pt_positions"]) < 1e-3


def test_gpu_multi_block_camera_reductions_converge(gpu_device) -> None:
    """Exercise >256 cameras so multi-block PCG dot reductions and multi-group camera updates run."""
    scene = _make_synthetic_rig_scene(
        num_cameras=270,
        num_points=80,
        obs_keep_prob=0.12,
        seed=701,
    )
    rng = np.random.default_rng(702)
    init_cams = scene["cam_centers"] + rng.normal(scale=0.5, size=scene["cam_centers"].shape)
    init_pts = scene["pt_positions"] + rng.normal(scale=0.5, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(function_tolerance=1e-6, max_iterations=100),
    )
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
    )

    s, rot, t = _umeyama_align(res.cam_centers, scene["cam_centers"])
    assert _rmse(_apply_transform(res.cam_centers, s, rot, t), scene["cam_centers"]) < 1e-3
    assert _rmse(_apply_transform(res.pt_positions, s, rot, t), scene["pt_positions"]) < 1e-3


def test_gpu_zero_reduced_camera_gradient_still_updates_points(gpu_device):
    positioner = GlobalPositioner.create(gpu_device)
    result = positioner.solve(
        cam_rotations=np.eye(3)[None],
        cam_indices=np.zeros(2, dtype=np.int32),
        pt_indices=np.arange(2, dtype=np.int32),
        world_rays=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        init_cam_centers=np.zeros((1, 3)),
        init_pt_positions=np.array([[-1.0, 0.0, 4.0], [1.0, 0.0, 4.0]]),
        init_obs_scales=np.full(2, 0.25),
        scale_fixed=np.ones(2, dtype=bool),
    )

    assert result.accepted_steps > 0
    assert result.final_cost < result.initial_cost * 1e-4
    np.testing.assert_allclose(result.pt_positions, [[0, 0, 4], [0, 0, 4]], atol=2e-3)


def test_gpu_tiny_nonzero_reduced_camera_gradient_updates_points_without_breakdown(gpu_device):
    """Tiny positive residuals (0 < rz0 <= 1e-30) must not trigger PCG breakdown in fused mode."""
    positioner = GlobalPositioner.create(gpu_device)
    result = positioner.solve(
        cam_rotations=np.eye(3)[None],
        cam_indices=np.zeros(3, dtype=np.int32),
        pt_indices=np.arange(3, dtype=np.int32),
        world_rays=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        init_cam_centers=np.zeros((1, 3)),
        init_pt_positions=np.array([[-1.0, 0.0, 4.0], [1.0, 0.0, 4.0], [0.0, 4e-12, 4.0]]),
        init_obs_scales=np.full(3, 0.25),
        scale_fixed=np.ones(3, dtype=bool),
    )

    assert not result.had_pcg_breakdown
    assert result.termination_reason != "pcg_breakdown"
    assert result.accepted_steps > 0
    assert result.final_cost < result.initial_cost * 1e-4
    np.testing.assert_allclose(result.pt_positions, [[0, 0, 4], [0, 0, 4], [0, 0, 4]], atol=2e-3)


def test_gpu_high_initial_damping_relaxes_instead_of_premature_convergence(gpu_device) -> None:
    """Heavily damped tiny accepted LM steps must not terminate early at iteration 1."""
    scene = _make_synthetic_rig_scene(num_cameras=10, num_points=60, seed=91)
    rng = np.random.default_rng(92)
    init_c = scene["cam_centers"] + rng.normal(scale=0.4, size=scene["cam_centers"].shape)
    init_p = scene["pt_positions"] + rng.normal(scale=0.4, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(
        gpu_device,
        config=GlobalPositioningConfig(initial_lambda=1e5, function_tolerance=5e-4, max_iterations=80),
    )
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        init_cam_centers=init_c,
        init_pt_positions=init_p,
    )

    assert res.accepted_steps > 5
    assert res.final_cost < res.initial_cost * 1e-3
    s, rot, t = _umeyama_align(res.cam_centers, scene["cam_centers"])
    assert _rmse(_apply_transform(res.cam_centers, s, rot, t), scene["cam_centers"]) < 1e-3


def test_gpu_active_scale_box_constraints_respected_in_schur_elimination(gpu_device) -> None:
    """Active min_scale/max_scale bounds skip Schur elimination while interior-pointing bounds release."""
    n_c, n_p, n_o = 2, 4, 8
    rng = np.random.default_rng(2022)
    cam_indices = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    pt_indices = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
    cams = np.array([[0.0, 0.0, 0.0], [2.0, 0.3, -0.2]], dtype=np.float64)
    cfg = GlobalPositioningConfig(
        min_scale=0.05, max_scale=0.20, huber_delta=1.0, anchor_weight=1.0, diag_floor=1e-6
    )
    pts = np.array(
        [[0.2, 0.1, 3.0], [1.5, -0.2, 3.5], [2.05, 0.3, -0.15], [1.0, 0.9, 4.0]],
        dtype=np.float64,
    )
    lam = 0.05

    csr = build_observation_csr(n_c, n_p, cam_indices, pt_indices)
    world_rays = np.zeros((n_o, 3), dtype=np.float64)
    scales = np.empty(n_o, dtype=np.float64)
    expected_eliminated = np.empty(n_o, dtype=bool)
    # Assign the four bound-activity regimes in CSR order using ray sign to fix g_s = d.v - s*||v||^2.
    for k in range(n_o):
        v_k = pts[csr.pt_indices[k]] - cams[csr.cam_indices[k]]
        d_dir = v_k / np.linalg.norm(v_k)
        regime = k % 4
        if regime == 0:
            # Active lower bound (s == min_scale, g_s < 0).
            world_rays[csr.perm[k]] = -d_dir
            scales[csr.perm[k]] = cfg.min_scale
            assert np.dot(v_k, -d_dir - cfg.min_scale * v_k) < 0.0
            expected_eliminated[k] = False
        elif regime == 1:
            # Inactive lower bound (s == min_scale, g_s > 0): step moves into interior.
            world_rays[csr.perm[k]] = d_dir
            scales[csr.perm[k]] = cfg.min_scale
            assert np.dot(v_k, d_dir - cfg.min_scale * v_k) > 0.0
            expected_eliminated[k] = True
        elif regime == 2:
            # Active upper bound (s == max_scale, g_s > 0, since ||v_k|| < 1 / max_scale).
            world_rays[csr.perm[k]] = d_dir
            scales[csr.perm[k]] = cfg.max_scale
            assert np.dot(v_k, d_dir - cfg.max_scale * v_k) > 0.0
            expected_eliminated[k] = False
        else:
            # Inactive upper bound (s == max_scale, g_s < 0): step moves into interior.
            world_rays[csr.perm[k]] = -d_dir
            scales[csr.perm[k]] = cfg.max_scale
            assert np.dot(v_k, -d_dir - cfg.max_scale * v_k) < 0.0
            expected_eliminated[k] = True

    sorted_rays = world_rays[csr.perm].astype(np.float32).astype(np.float64)
    sorted_scales = scales[csr.perm].astype(np.float32).astype(np.float64)
    weights = np.ones(n_o, dtype=np.float32).astype(np.float64)
    scale_fixed = np.zeros(n_o, dtype=bool)
    cams32 = cams.astype(np.float32).astype(np.float64)
    pts32 = pts.astype(np.float32).astype(np.float64)
    anchor32 = cams32[csr.anchor_cam]

    ref = _reference_double_schur_float64(
        cam_centers=cams32,
        pt_positions=pts32,
        world_rays=sorted_rays,
        obs_weights=weights,
        obs_scales=sorted_scales,
        scale_fixed=scale_fixed,
        cam_indices=csr.cam_indices,
        pt_indices=csr.pt_indices,
        anchor_cam=csr.anchor_cam,
        anchor_origin=anchor32,
        cfg=cfg,
        lam=lam,
    )

    positioner = GlobalPositioner.create(gpu_device, config=cfg)
    buffers = allocate_global_positioning_buffers(gpu_device, n_c, n_p, n_o)
    upload_problem_buffers(
        buffers,
        pt_offsets=csr.pt_offsets,
        cam_offsets=csr.cam_offsets,
        cam_obs_indices=csr.cam_obs_indices,
        sorted_cam_indices=csr.cam_indices,
        sorted_pt_indices=csr.pt_indices,
        sorted_scale_fixed=scale_fixed.astype(np.uint32),
        sorted_world_rays=sorted_rays,
        sorted_weights=weights,
        norm_cam_centers=cams32,
        norm_pt_positions=pts32,
        sorted_norm_scales=sorted_scales,
    )
    params = make_shader_params(
        num_cameras=n_c,
        num_points=n_p,
        num_observations=n_o,
        anchor_cam=csr.anchor_cam,
        anchor_origin=anchor32,
        config=cfg,
        lambda_val=lam,
    )
    positioner._submit_and_wait(
        "test_active_box_schur",
        lambda: positioner.record_assemble_schur(buffers, params, reduction_block_count(n_c), 1e-12),
    )

    got_elim = np.frombuffer(buffers.obs_elim.to_numpy().tobytes(), dtype=np.float32).reshape(n_o, 4)
    for k in range(n_o):
        if expected_eliminated[k]:
            assert np.linalg.norm(got_elim[k]) > 1e-4
        else:
            np.testing.assert_array_equal(got_elim[k], np.zeros(4, dtype=np.float32))

    got_U = unpack_sym3x3(buffers.cam_U, n_c, buffers.sym_layout)
    got_V_inv = unpack_sym3x3(buffers.pt_V_inv, n_p, buffers.sym_layout)
    got_bschur = unpack_float4_vec3(buffers.cam_b_schur, n_c)
    np.testing.assert_allclose(got_U, ref["U"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_V_inv, ref["V_inv"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_bschur, ref["b_schur"], rtol=1e-4, atol=1e-5)

    probe_p = rng.normal(size=(n_c, 3)).astype(np.float32)
    buffers.pcg_p.copy_from_numpy(pack_vec3_as_float4(probe_p).reshape(-1))
    positioner._submit_and_wait(
        "test_active_box_sp",
        lambda: positioner.record_apply_schur_operator(buffers),
    )
    got_sp = unpack_float4_vec3(buffers.pcg_q, n_c).reshape(-1)
    np.testing.assert_allclose(got_sp, ref["S"] @ probe_p.astype(np.float64).reshape(-1), rtol=1e-4, atol=1e-4)

    # Active-clamped scales must yield obs_elim == 0 -> trial_obs_scales unchanged by recover kernel.
    positioner._submit_and_wait(
        "test_active_box_recover",
        lambda: (
            positioner.record_assemble_schur(buffers, params, reduction_block_count(n_c), 1e-12),
            positioner.record_pcg_step(buffers, reduction_block_count(n_c), 1e-12),
            positioner.record_recover_and_evaluate_trial(
                buffers, params, reduction_block_count(n_o)
            ),
        ),
    )
    got_trial_s = unpack_float_1d(buffers.trial_obs_scales, n_o)
    np.testing.assert_array_equal(got_trial_s[~expected_eliminated], sorted_scales[~expected_eliminated])


def test_gpu_saturated_scale_bounds_converge_without_stalling(gpu_device) -> None:
    """Solves hitting tight [min_scale, max_scale] bounds remain well-conditioned."""
    scene = _make_synthetic_rig_scene(num_cameras=10, num_points=60, seed=412)
    rng = np.random.default_rng(413)
    n_o = scene["true_scales"].shape[0]
    true_med = float(np.median(scene["true_scales"]))
    # Force normalized scales to encounter both bounds during optimization, while keeping optimum feasible
    cfg = GlobalPositioningConfig(
        min_scale=0.15 * true_med,
        max_scale=2.5 * true_med,
        function_tolerance=1e-6,
        max_iterations=100,
    )
    init_scales = np.where(np.arange(n_o) % 2 == 0, cfg.min_scale, cfg.max_scale)
    init_cams = scene["cam_centers"] + rng.normal(scale=0.4, size=scene["cam_centers"].shape)
    init_pts = scene["pt_positions"] + rng.normal(scale=0.4, size=scene["pt_positions"].shape)

    positioner = GlobalPositioner.create(gpu_device, config=cfg)
    res = positioner.solve(
        cam_rotations=scene["cam_rotations"],
        cam_indices=scene["cam_indices"],
        pt_indices=scene["pt_indices"],
        world_rays=scene["world_rays"],
        init_cam_centers=init_cams,
        init_pt_positions=init_pts,
        init_obs_scales=init_scales,
    )

    assert not res.had_pcg_breakdown
    assert res.accepted_steps > 0
    assert res.final_cost < 1e-4
    s, rot, t = _umeyama_align(res.cam_centers, scene["cam_centers"])
    assert _rmse(_apply_transform(res.cam_centers, s, rot, t), scene["cam_centers"]) < 2e-3


def test_gp_rejects_nonfinite_predicted_reduction(gpu_device, monkeypatch) -> None:
    solver = GlobalPositioner.create(gpu_device, config=GlobalPositioningConfig(max_iterations=2))
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    points = np.array([[0.0, 0.0, 4.0], [1.0, 1.0, 5.0]])
    ci = np.array([0, 1, 0, 1], dtype=np.int32)
    pi = np.array([0, 0, 1, 1], dtype=np.int32)
    rays = points[pi] - centers[ci]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    original = solver._read_cost_pair
    calls = 0

    def read_cost(buffers):
        nonlocal calls
        cost, pred = original(buffers)
        calls += 1
        return cost, pred if calls == 1 else float("inf")

    monkeypatch.setattr(solver, "_read_cost_pair", read_cost)
    result = solver.solve(
        cam_rotations=np.repeat(np.eye(3)[None], 2, axis=0),
        cam_indices=ci,
        pt_indices=pi,
        init_cam_centers=centers,
        init_pt_positions=points + 0.1,
        world_rays=rays,
    )
    assert calls >= 2 and result.accepted_steps == 0
    assert result.final_cost == result.initial_cost


def test_gp_cancel_after_initial_cost_when_already_optimal(gpu_device) -> None:
    from threading import Event
    from trainer.backend.sfm.cancellation import ReconstructionCancelledError

    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    points = np.array([[0.0, 0.0, 4.0], [1.0, 1.0, 5.0]])
    ci = np.array([0, 1, 0, 1], dtype=np.int32)
    pi = np.array([0, 0, 1, 1], dtype=np.int32)
    rays = points[pi] - centers[ci]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    solver = GlobalPositioner.create(gpu_device)
    event = Event()
    original_wait = solver._commands.runtime.wait_for_submit

    def cancel_on_wait(*args, **kwargs):
        res = original_wait(*args, **kwargs)
        event.set()
        return res

    solver._commands.runtime.wait_for_submit = cancel_on_wait
    with pytest.raises(ReconstructionCancelledError):
        solver.solve(
            cam_rotations=np.repeat(np.eye(3)[None], 2, axis=0),
            cam_indices=ci,
            pt_indices=pi,
            init_cam_centers=centers,
            init_pt_positions=points,
            world_rays=rays,
            cancel_event=event,
        )
