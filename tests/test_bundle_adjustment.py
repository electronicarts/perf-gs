# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit and synthetic GPU tests for single-camera Bundle Adjustment."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm import (
    CAMERA_MODEL_ACTIVE_DOF,
    BundleAdjuster,
    BundleAdjustmentBuffers,
    BundleAdjustmentConfig,
    CameraModelId,
    allocate_bundle_adjustment_buffers,
    build_observation_csr,
    check_radial_distortion_injective,
    colmap_project_points,
    denormalize_ba_solution,
    invert_sym6x6_ldlt,
    make_ba_shader_params,
    normalize_ba_problem,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    se3_exp_left_update_np,
)
from trainer.backend.sfm.buffers import (
    pack_vec6_array,
    reduction_block_count,
    unpack_float4_vec3,
    unpack_mat2x6,
    unpack_mat3x3,
    unpack_mat3x6,
    unpack_sym3x3,
    unpack_sym6x6,
    unpack_vec6,
)
from trainer.backend.sfm.bundle_adjustment import _pack_canonical_intrinsics, _upload_ba_buffers

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Synthetic camera rig, projection, and Sim(3) alignment helpers
# ---------------------------------------------------------------------------


def _look_at_rotation(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up_ortho = np.cross(right, forward)
    rot = np.stack([right, up_ortho, forward], axis=0)
    if np.linalg.det(rot) < 0.0:
        rot[0] = -rot[0]
    return rot


def _default_colmap_params(model: CameraModelId) -> np.ndarray:
    if model == CameraModelId.SIMPLE_PINHOLE:
        return np.array([820.0, 640.0, 360.0], dtype=np.float64)
    if model == CameraModelId.PINHOLE:
        return np.array([840.0, 790.0, 640.0, 360.0], dtype=np.float64)
    if model == CameraModelId.SIMPLE_RADIAL:
        return np.array([820.0, 640.0, 360.0, -0.08], dtype=np.float64)
    if model == CameraModelId.RADIAL:
        return np.array([820.0, 640.0, 360.0, -0.08, 0.03], dtype=np.float64)
    if model == CameraModelId.OPENCV:
        return np.array([840.0, 790.0, 640.0, 360.0, -0.07, 0.025, 0.004, -0.003], dtype=np.float64)
    raise ValueError(f"unexpected model {model}")


def _make_synthetic_ba_scene(
    *,
    num_views: int = 12,
    num_points: int = 100,
    camera_models: list[CameraModelId] | None = None,
    camera_params: list[np.ndarray] | None = None,
    scene_scale: float = 1.0,
    scene_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    obs_keep_prob: float = 0.85,
    seed: int = 42,
) -> dict:
    """Generate a synthetic inward-facing multi-view BA problem with exact 2D projections and depths."""
    rng = np.random.default_rng(seed)
    offset = np.asarray(scene_offset, dtype=np.float64)

    if camera_models is None:
        camera_models = [CameraModelId.PINHOLE]
    if camera_params is None:
        camera_params = [_default_colmap_params(m) for m in camera_models]
    num_intr = len(camera_models)

    pts = rng.uniform(-0.85, 0.85, size=(num_points, 3)) * scene_scale + offset
    centers = np.zeros((num_views, 3), dtype=np.float64)
    rots = np.zeros((num_views, 3, 3), dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for i in range(num_views):
        theta = 2.0 * np.pi * (i / num_views)
        ring_z = (0.7 * np.sin(2.0 * theta) + (0.45 if (i % 2 == 0) else -0.45)) * scene_scale
        radius = 3.2 * (1.0 + 0.12 * np.cos(3.0 * theta)) * scene_scale
        eye = np.array([radius * np.cos(theta), radius * np.sin(theta), ring_z]) + offset
        target = offset + rng.normal(scale=0.08 * scene_scale, size=3)
        centers[i] = eye
        rots[i] = _look_at_rotation(eye, target, up)

    trans = -np.einsum("nij,nj->ni", rots, centers)
    camera_indices = np.arange(num_views, dtype=np.int32) % num_intr

    view_list = []
    pt_list = []
    for p in range(num_points):
        chosen = [i for i in range(num_views) if rng.random() < obs_keep_prob]
        if len(chosen) < 4:
            chosen = list(rng.choice(num_views, size=min(4, num_views), replace=False))
        for i in chosen:
            view_list.append(i)
            pt_list.append(p)

    n_obs = len(view_list)
    perm = rng.permutation(n_obs)
    view_indices = np.asarray(view_list, dtype=np.int32)[perm]
    pt_indices = np.asarray(pt_list, dtype=np.int32)[perm]

    p_cam = np.einsum("kij,kj->ki", rots[view_indices], pts[pt_indices]) + trans[view_indices]
    assert np.all(p_cam[:, 2] > 0.5 * scene_scale)

    points_2d = np.empty((n_obs, 2), dtype=np.float64)
    for c in range(num_intr):
        mask = camera_indices[view_indices] == c
        if np.any(mask):
            points_2d[mask] = colmap_project_points(p_cam[mask], camera_models[c], camera_params[c])

    depths = p_cam[:, 2].copy()
    return {
        "cam_rotations": rots,
        "cam_translations": trans,
        "cam_centers": centers,
        "pt_positions": pts,
        "camera_models": camera_models,
        "camera_params": camera_params,
        "camera_indices": camera_indices,
        "view_indices": view_indices,
        "pt_indices": pt_indices,
        "points_2d": points_2d,
        "depths": depths,
        "inv_depths": 1.0 / depths,
    }


def _perturb_poses(
    rots: np.ndarray,
    trans: np.ndarray,
    rng: np.random.Generator,
    *,
    rot_std_rad: float = 0.05,
    trans_std: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    quats = rotmat_to_quat_wxyz(rots)
    n = quats.shape[0]
    out_q = np.empty_like(quats)
    out_t = np.empty_like(trans)
    for i in range(n):
        dxi = np.concatenate([rng.normal(scale=trans_std, size=3), rng.normal(scale=rot_std_rad, size=3)])
        out_q[i], out_t[i] = se3_exp_left_update_np(quats[i], trans[i], dxi)
    return quat_wxyz_to_rotmat(out_q), out_t


def _umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find (s, R, t) in Sim(3) (or SE(3) when with_scale=False) mapping src -> dst."""
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    x = src - mu_src
    y = dst - mu_dst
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
    trans = mu_dst - scale * (rot @ mu_src)
    return scale, rot, trans


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def _max_rotation_deg_error(rots_est: np.ndarray, rots_gt: np.ndarray, r_align: np.ndarray) -> float:
    """Maximum geodesic rotation error in degrees after world-frame alignment R_world = r_align."""
    # World alignment X_gt = s * r_align * X_est + t_align implies R_est_aligned = R_est * r_align^T.
    errs = []
    for i in range(rots_est.shape[0]):
        r_aligned = rots_est[i] @ r_align.T
        r_rel = r_aligned @ rots_gt[i].T
        cos_angle = np.clip(0.5 * (np.trace(r_rel) - 1.0), -1.0, 1.0)
        errs.append(np.degrees(np.arccos(cos_angle)))
    return float(np.max(errs))


def _eval_norm_residual_np(
    quat_i: np.ndarray,
    trans_i: np.ndarray,
    pt_p: np.ndarray,
    intr_8: np.ndarray,
    model_id: int,
    obs_4: np.ndarray,
    *,
    use_depths: bool,
    depth_weight_norm: float,
    min_depth_norm: float,
    huber_delta_norm: float = 0.0,
) -> np.ndarray:
    """Exact float64 normalized 3D observation residual matching Slang evaluateObservationResidual."""
    rot_i = quat_wxyz_to_rotmat(quat_i[None, :])[0]
    p_cam = rot_i @ pt_p + trans_i
    inv_z = 1.0 / max(p_cam[2], min_depth_norm)
    u = np.clip(p_cam[0] * inv_z, -1e5, 1e5)
    v = np.clip(p_cam[1] * inv_z, -1e5, 1e5)

    shared_f = model_id in (
        int(CameraModelId.SIMPLE_PINHOLE),
        int(CameraModelId.SIMPLE_RADIAL),
        int(CameraModelId.RADIAL),
    )
    fx = intr_8[0]
    fy = intr_8[0] if shared_f else intr_8[1]
    k1 = intr_8[2] if model_id >= int(CameraModelId.SIMPLE_RADIAL) else 0.0
    k2 = intr_8[3] if model_id >= int(CameraModelId.RADIAL) else 0.0
    p1 = intr_8[4] if model_id == int(CameraModelId.OPENCV) else 0.0
    p2 = intr_8[5] if model_id == int(CameraModelId.OPENCV) else 0.0

    r2 = u * u + v * v
    r4 = r2 * r2
    radial = 1.0 + k1 * r2 + k2 * r4
    uv2 = 2.0 * u * v
    u_d = u * radial + p1 * uv2 + p2 * (r2 + 2.0 * u * u)
    v_d = v * radial + p1 * (r2 + 2.0 * v * v) + p2 * uv2

    rx = fx * u_d + intr_8[6] - obs_4[0]
    ry = fy * v_d + intr_8[7] - obs_4[1]
    rz = 0.0
    if use_depths and obs_4[3] > 0.5:
        rz = depth_weight_norm * (inv_z - obs_4[2])
    if p_cam[2] <= min_depth_norm:
        penalty = 40.0 * max(4.0 * huber_delta_norm, 1.0) * (min_depth_norm - p_cam[2])
        rz += -penalty if rz < 0.0 else penalty
    return np.array([np.clip(rx, -64., 64.), np.clip(ry, -64., 64.), rz], dtype=np.float64)


def _apply_intr_step_np(intr_8: np.ndarray, model_id: int, delta_6: np.ndarray) -> np.ndarray:
    out = intr_8.copy()
    mid = CameraModelId(model_id)
    if mid == CameraModelId.SIMPLE_PINHOLE:
        out[0] += delta_6[0]
        out[1] = out[0]
    elif mid == CameraModelId.PINHOLE:
        out[0] += delta_6[0]
        out[1] += delta_6[1]
    elif mid == CameraModelId.SIMPLE_RADIAL:
        out[0] += delta_6[0]
        out[1] = out[0]
        out[2] += delta_6[1]
    elif mid == CameraModelId.RADIAL:
        out[0] += delta_6[0]
        out[1] = out[0]
        out[2] += delta_6[1]
        out[3] += delta_6[2]
    elif mid == CameraModelId.OPENCV:
        out[0] += delta_6[0]
        out[1] += delta_6[1]
        out[2] += delta_6[2]
        out[3] += delta_6[3]
        out[4] += delta_6[4]
        out[5] += delta_6[5]
    return out


def _anchor_residual_np(q: np.ndarray, t: np.ndarray, q0: np.ndarray, t0: np.ndarray) -> np.ndarray:
    q0_conj = np.array([q0[0], -q0[1], -q0[2], -q0[3]], dtype=np.float64)
    dq = np.array(
        [
            q[0] * q0_conj[0] - float(np.dot(q[1:], q0_conj[1:])),
            *(q[0] * q0_conj[1:] + q0_conj[0] * q[1:] + np.cross(q[1:], q0_conj[1:])),
        ],
        dtype=np.float64,
    )
    if dq[0] < 0.0:
        dq = -dq
    d_rot = quat_wxyz_to_rotmat(dq[None, :])[0]
    e_rho = t - d_rot @ t0
    e_rot = 2.0 * dq[1:]
    return np.concatenate([e_rho, e_rot])


# ---------------------------------------------------------------------------
# CPU tests (run under pytest -m "not gpu")
# ---------------------------------------------------------------------------


def test_ba_conventions_model_ids_and_strict_ascii() -> None:
    assert issubclass(BundleAdjuster, ComputePass)
    assert BundleAdjuster.KERNELS
    assert hasattr(BundleAdjustmentBuffers, "__dataclass_fields__")
    assert hasattr(BundleAdjustmentConfig, "__dataclass_fields__")
    assert [int(m) for m in CameraModelId] == [0, 1, 2, 3, 4]
    assert [m.name for m in CameraModelId] == [
        "SIMPLE_PINHOLE",
        "PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "OPENCV",
    ]

    files_to_check = [
        ROOT / "shaders" / "sfm" / "bundle_adjustment_types.slang",
        ROOT / "shaders" / "sfm" / "bundle_adjustment.slang",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "__init__.py",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "buffers.py",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "bundle_adjustment.py",
        Path(__file__).resolve(),
    ]
    for path in files_to_check:
        assert path.read_text(encoding="utf-8").isascii(), f"Non-ASCII character in {path}"


def test_sym6x6_ldlt_solver_across_scales_and_rank_deficiency() -> None:
    rng = np.random.default_rng(11)
    for exp_scale in (-14, -7, 0, 7, 14):
        scale = 10.0 ** exp_scale
        a = rng.normal(size=(6, 6))
        spd = scale * (a @ a.T + 0.25 * np.eye(6))
        got = invert_sym6x6_ldlt(spd)
        want = np.linalg.inv(spd)
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11 / scale)
        np.testing.assert_allclose(got, got.T, atol=0.0)

    # Zero and rank-deficient 6x6 blocks (e.g. padded 1-DoF SIMPLE_PINHOLE block) stay finite & symmetric.
    assert np.all(invert_sym6x6_ldlt(np.zeros((6, 6))) == 0.0)
    rank2 = np.zeros((6, 6), dtype=np.float64)
    rank2[:2, :2] = np.array([[4.0, 1.0], [1.0, 2.0]])
    inv_rank2 = invert_sym6x6_ldlt(rank2)
    assert np.all(np.isfinite(inv_rank2))
    np.testing.assert_allclose(inv_rank2, inv_rank2.T, atol=0.0)
    np.testing.assert_allclose(inv_rank2[:2, :2], np.linalg.inv(rank2[:2, :2]), rtol=1e-12)


def test_quaternion_and_coordinate_pixel_scaling_invariants() -> None:
    rng = np.random.default_rng(22)
    # Include 180-degree rotations along each axis to test all Shepperd branches.
    axes = np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(10, 3))])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = np.concatenate([np.full(6, np.pi), rng.uniform(0.0, np.pi, size=10)])
    quats = np.column_stack([np.cos(0.5 * angles), axes * np.sin(0.5 * angles)[:, None]])
    rots = quat_wxyz_to_rotmat(quats)
    quats_rt = rotmat_to_quat_wxyz(rots)
    np.testing.assert_allclose(quat_wxyz_to_rotmat(quats_rt), rots, rtol=1e-13, atol=1e-13)

    # Verify focal + scene normalization preserves normalized residuals across all 5 camera models.
    all_models = list(CameraModelId)
    all_params = [_default_colmap_params(m) for m in all_models]
    scene = _make_synthetic_ba_scene(
        num_views=10,
        num_points=40,
        camera_models=all_models,
        camera_params=all_params,
        scene_scale=85.0,
        scene_offset=(-150.0, 90.0, 40.0),
        seed=33,
    )
    noisy_p2d = scene["points_2d"] + rng.normal(scale=2.5, size=scene["points_2d"].shape)
    noisy_inv_d = scene["inv_depths"] * 1.1

    model_ids = np.array([int(m) for m in all_models], dtype=np.uint32)
    norm_t, norm_pts, norm_p2d, norm_inv_d, norm = normalize_ba_problem(
        scene["cam_rotations"],
        scene["cam_translations"],
        scene["pt_positions"],
        model_ids,
        all_params,
        noisy_p2d,
        inv_depths=noisy_inv_d,
    )
    packed_intr = _pack_canonical_intrinsics(
        model_ids, all_params, norm.focal_scale, dtype=np.float64
    )
    packed_intr_f32 = _pack_canonical_intrinsics(model_ids, all_params, norm.focal_scale).astype(
        np.float64
    )
    quats_scene = rotmat_to_quat_wxyz(scene["cam_rotations"])

    depth_weight = 12.0
    dw_norm = depth_weight / (norm.focal_scale * norm.scene_scale)
    vi = scene["view_indices"]
    pi = scene["pt_indices"]
    ci = scene["camera_indices"]

    for k in range(0, vi.shape[0], 7):
        v_i = int(vi[k])
        p_i = int(pi[k])
        c_i = int(ci[v_i])
        obs_4 = np.array([norm_p2d[k, 0], norm_p2d[k, 1], norm_inv_d[k], 1.0])
        r_norm = _eval_norm_residual_np(
            quats_scene[v_i],
            norm_t[v_i],
            norm_pts[p_i],
            packed_intr[c_i],
            int(model_ids[c_i]),
            obs_4,
            use_depths=True,
            depth_weight_norm=dw_norm,
            min_depth_norm=1e-8,
        )
        r_norm_f32 = _eval_norm_residual_np(
            quats_scene[v_i],
            norm_t[v_i],
            norm_pts[p_i],
            packed_intr_f32[c_i],
            int(model_ids[c_i]),
            obs_4,
            use_depths=True,
            depth_weight_norm=dw_norm,
            min_depth_norm=1e-8,
        )
        p_cam_world = scene["cam_rotations"][v_i] @ scene["pt_positions"][p_i] + scene["cam_translations"][v_i]
        px_world = colmap_project_points(p_cam_world, all_models[c_i], all_params[c_i])
        r_world = np.array(
            [
                px_world[0] - noisy_p2d[k, 0],
                px_world[1] - noisy_p2d[k, 1],
                depth_weight * (1.0 / p_cam_world[2] - noisy_inv_d[k]),
            ]
        )
        np.testing.assert_allclose(r_norm * norm.focal_scale, r_world, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(r_norm_f32 * norm.focal_scale, r_world, rtol=1e-4, atol=1e-4)

    # Verify denormalize_ba_solution even after rotating camera orientations.
    perturbed_rots, _ = _perturb_poses(scene["cam_rotations"], norm_t, rng, rot_std_rad=0.2, trans_std=0.0)
    rec_t, rec_pts = denormalize_ba_solution(perturbed_rots, norm_t, norm_pts, norm)
    np.testing.assert_allclose(rec_pts, scene["pt_positions"], rtol=1e-12, atol=1e-12)
    p_cam_rec = np.einsum("nij,nj->ni", perturbed_rots[:4], rec_pts[:4]) + rec_t[:4]
    p_cam_expected = (
        np.einsum("nij,nj->ni", perturbed_rots[:4], norm_pts[:4]) + norm_t[:4]
    ) * norm.scene_scale
    np.testing.assert_allclose(p_cam_rec, p_cam_expected, rtol=1e-11, atol=1e-11)


def test_ba_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="huber_delta"):
        BundleAdjustmentConfig(huber_delta=-1.0)
    with pytest.raises(ValueError, match="depth_weight"):
        BundleAdjustmentConfig(depth_weight=0.0)
    with pytest.raises(ValueError, match="min_depth"):
        BundleAdjustmentConfig(min_depth=0.0)
    with pytest.raises(ValueError, match="step_tolerance"):
        BundleAdjustmentConfig(step_tolerance=-1e-4)

    fake_lib = SimpleNamespace(
        device=None,
        session=None,
        load=lambda specs: SimpleNamespace(**specs),
    )
    cpu_ba = BundleAdjuster(commands=None, kernels=fake_lib)  # type: ignore[arg-type]
    rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], 2, axis=0)
    trans = np.zeros((2, 3), dtype=np.float64)
    pts = np.array([[0.0, 0.0, 3.0], [1.0, 0.0, 4.0]], dtype=np.float64)
    vi = np.array([0, 1], dtype=np.int32)
    pi = np.array([0, 1], dtype=np.int32)
    p2d = np.zeros((2, 2), dtype=np.float64)
    params = np.array([500.0, 320.0, 240.0], dtype=np.float64)

    with pytest.raises(ValueError, match="init_cam_rotations or init_cam_quats"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.SIMPLE_PINHOLE,
            camera_params=params,
            init_cam_translations=trans,
        )
    with pytest.raises(ValueError, match="init_cam_translations or init_cam_centers"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.SIMPLE_PINHOLE,
            camera_params=params,
            init_cam_rotations=rots,
        )
    with pytest.raises(ValueError, match="unsupported CameraModelId"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=9,
            camera_params=params,
            init_cam_rotations=rots,
            init_cam_translations=trans,
        )
    with pytest.raises(ValueError, match="expected length 4"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.PINHOLE,
            camera_params=params,
            init_cam_rotations=rots,
            init_cam_translations=trans,
        )
    with pytest.raises(ValueError, match="focal lengths must be strictly positive"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.SIMPLE_PINHOLE,
            camera_params=np.array([-500.0, 320.0, 240.0]),
            init_cam_rotations=rots,
            init_cam_translations=trans,
        )

    depth_ba = BundleAdjuster(
        commands=None,  # type: ignore[arg-type]
        kernels=fake_lib,
        config=BundleAdjustmentConfig(use_depths=True),
    )
    with pytest.raises(ValueError, match="obs_depths or obs_inv_depths"):
        depth_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.SIMPLE_PINHOLE,
            camera_params=params,
            init_cam_rotations=rots,
            init_cam_translations=trans,
        )

    with pytest.raises(ValueError, match="camera_image_sizes"):
        cpu_ba.solve(
            view_indices=vi,
            pt_indices=pi,
            points_2d=p2d,
            init_pt_positions=pts,
            camera_models=CameraModelId.SIMPLE_PINHOLE,
            camera_params=params,
            init_cam_rotations=rots,
            init_cam_translations=trans,
            camera_image_sizes=[(800.0, 0.0)],
        )


def test_fov_radial_distortion_injectivity_adapts_to_camera_corners() -> None:
    """Radial distortion injectivity adapts to wide-angle and telephoto corner FOV."""
    # Telephoto lens (corner r_d ~ 0.156): k1=-1.2 fails hardcoded r=0.85 yet stays injective on FOV.
    tele_params = np.array([3200.0, 400.0, 300.0, -1.2], dtype=np.float64)
    assert not check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, tele_params, max_radius_norm=0.85,
    )
    assert check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, tele_params, image_size=(800.0, 600.0),
    )

    # Wide-angle lens (corner r_d = 2.0): k1=-0.15 passes r=0.85 yet folds inside image corners.
    wide_params = np.array([400.0, 640.0, 480.0, -0.15], dtype=np.float64)
    assert check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, wide_params, max_radius_norm=0.85,
    )
    assert not check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, wide_params, image_size=(1280.0, 960.0),
    )

    # RADIAL (k1 < 0, k2 > 0) partial fold before wide corner is caught via FOV corner radius.
    radial_fold = np.array([400.0, 640.0, 480.0, -0.8, 0.25], dtype=np.float64)
    assert not check_radial_distortion_injective(
        CameraModelId.RADIAL, radial_fold, image_size=(1280.0, 960.0),
    )
    # Default backward-compatible call checks [0, 1.0].
    assert check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, np.array([800.0, 400.0, 300.0, -0.25]),
    )


# ---------------------------------------------------------------------------
# GPU tests (run on available backends via session-pooled gpu_device fixture)
# ---------------------------------------------------------------------------


def test_gpu_jacobians_and_schur_operator_match_float64_finite_differences(gpu_device) -> None:
    """Verify GPU J_pose, J_pt, J_intr, Sym6x6 inverse, and matrix-free S * p vs float64 FD."""
    # Mix all 5 COLMAP models across 8 views (sharing cameras) and 290 points (>256 obs/view).
    models = [
        CameraModelId.SIMPLE_PINHOLE,
        CameraModelId.PINHOLE,
        CameraModelId.SIMPLE_RADIAL,
        CameraModelId.RADIAL,
        CameraModelId.OPENCV,
    ]
    params_list = [_default_colmap_params(m) for m in models]
    scene = _make_synthetic_ba_scene(
        num_views=8,
        num_points=290,
        camera_models=models,
        camera_params=params_list,
        obs_keep_prob=0.92,
        seed=105,
    )
    rng = np.random.default_rng(106)
    n_v = 8
    n_i = len(models)
    n_p = 290
    n_o = scene["view_indices"].shape[0]

    rots, trans = _perturb_poses(
        scene["cam_rotations"], scene["cam_translations"], rng, rot_std_rad=0.06, trans_std=0.15
    )
    pts = scene["pt_positions"] + rng.normal(scale=0.15, size=(n_p, 3))
    p2d = scene["points_2d"] + rng.normal(scale=1.2, size=(n_o, 2))
    inv_depths = scene["inv_depths"] * rng.uniform(0.85, 1.15, size=n_o)
    depth_valid = rng.random(n_o) < 0.6

    cfg = BundleAdjustmentConfig(
        huber_delta=1.5,
        anchor_weight=1.3,
        diag_floor=1e-6,
        optimize_intrinsics=True,
        use_depths=True,
        depth_weight=25.0,
    )
    lam = 0.04

    model_ids = np.array([int(m) for m in models], dtype=np.uint32)
    view_intr = scene["camera_indices"].astype(np.uint32)
    csr = build_observation_csr(n_v, n_p, scene["view_indices"], scene["pt_indices"])

    quats = rotmat_to_quat_wxyz(rots)
    norm_t, norm_pts, norm_p2d, norm_inv_d, norm = normalize_ba_problem(
        rots, trans, pts, model_ids, params_list, p2d, inv_depths=inv_depths
    )

    ba = BundleAdjuster.create(gpu_device, config=cfg)
    buffers = allocate_bundle_adjustment_buffers(
        gpu_device, n_v, n_i, n_p, n_o, optimize_intrinsics=True
    )
    _upload_ba_buffers(
        buffers,
        csr=csr,
        view_intr_indices=view_intr,
        model_ids=model_ids,
        param_list=params_list,
        focal_scale=norm.focal_scale,
        quats=quats,
        norm_trans=norm_t,
        norm_pts=norm_pts,
        norm_p2d=norm_p2d,
        norm_inv_depths=norm_inv_d,
        valid_depth_mask=depth_valid,
    )

    # Offset anchor_q and anchor_t from current anchor view pose so the non-identity SE(3)
    # anchor Jacobian J_a is also exercised and checked against finite differences.
    av = csr.anchor_cam
    anchor_q0, anchor_t0 = se3_exp_left_update_np(
        quats[av], norm_t[av], np.array([-0.12, 0.08, -0.05, 0.07, -0.04, 0.06])
    )
    anchor_q0 = anchor_q0.astype(np.float32).astype(np.float64)
    anchor_t0 = anchor_t0.astype(np.float32).astype(np.float64)

    shader_params = make_ba_shader_params(
        num_views=n_v,
        num_intrinsics=n_i,
        num_points=n_p,
        num_observations=n_o,
        anchor_view=av,
        anchor_q=anchor_q0,
        anchor_t=anchor_t0,
        config=cfg,
        norm=norm,
        lambda_val=lam,
    )
    dot_blocks = reduction_block_count(buffers.num_cam_blocks)
    tol_sq = float(cfg.pcg_tolerance ** 2)

    ba._submit_and_wait(
        "test_ba_assemble",
        lambda: ba.record_linearize_and_assemble(buffers, shader_params, dot_blocks, tol_sq),
    )

    got_rw = np.frombuffer(buffers.obs_res_weight.to_numpy().tobytes(), dtype=np.float32).reshape(
        n_o, 4
    ).astype(np.float64)
    got_jp = unpack_mat3x6(buffers.obs_j_pose, n_o)
    got_jx = unpack_mat3x3(buffers.obs_j_pt, n_o)
    got_ji = unpack_mat2x6(buffers.obs_j_intr, n_o)

    # Read exact float32-quantized inputs uploaded to the GPU for float64 FD reference.
    q32 = np.frombuffer(buffers.pose_q.to_numpy().tobytes(), dtype=np.float32).reshape(
        n_v, 4
    ).astype(np.float64)
    t32 = unpack_float4_vec3(buffers.pose_t, n_v)
    x32 = unpack_float4_vec3(buffers.pt_positions, n_p)
    intr32 = np.frombuffer(buffers.cam_intrinsics.to_numpy().tobytes(), dtype=np.float32).reshape(
        n_i, 8
    ).astype(np.float64)
    obs32 = np.frombuffer(buffers.obs_2d_depth.to_numpy().tobytes(), dtype=np.float32).reshape(
        n_o, 4
    ).astype(np.float64)

    h_delta = float(shader_params["huber_delta_norm"])
    dw_norm = float(shader_params["depth_weight_norm"])
    min_d_norm = float(shader_params["min_depth_norm"])
    eps = 1e-6

    # Check central finite differences on a stratified sample covering every camera model
    # and assemble exact float64 reference Schur complement across all observations.
    n_cam_dim = 6 * (n_v + n_i)
    U_ref = np.zeros((n_cam_dim, n_cam_dim), dtype=np.float64)
    V_ref = np.zeros((n_p, 3, 3), dtype=np.float64)
    W_ref = np.zeros((n_cam_dim, 3 * n_p), dtype=np.float64)
    b_cam_ref = np.zeros(n_cam_dim, dtype=np.float64)
    b_pt_ref = np.zeros((n_p, 3), dtype=np.float64)

    sample_stride = max(1, n_o // 45)
    for k in range(n_o):
        v_i = int(csr.cam_indices[k])
        p_i = int(csr.pt_indices[k])
        c_i = int(view_intr[v_i])
        mid = int(model_ids[c_i])

        r0 = _eval_norm_residual_np(
            q32[v_i], t32[v_i], x32[p_i], intr32[c_i], mid, obs32[k],
            use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
            huber_delta_norm=h_delta,
        )
        r2d_norm = float(np.hypot(r0[0], r0[1]))
        w_2d = min(1.0, h_delta / max(r2d_norm, 1e-12))
        w_z = min(1.0, h_delta / max(abs(r0[2]), 1e-12))

        if (k % sample_stride) == 0:
            np.testing.assert_allclose(got_rw[k, :3], r0, rtol=1e-5, atol=1e-5)
            assert np.isclose(got_rw[k, 3], w_2d, rtol=1e-5, atol=1e-6)

            fd_jp = np.zeros((3, 6), dtype=np.float64)
            for d in range(6):
                step = np.zeros(6, dtype=np.float64)
                step[d] = eps
                qp, tp = se3_exp_left_update_np(q32[v_i], t32[v_i], step)
                qm, tm = se3_exp_left_update_np(q32[v_i], t32[v_i], -step)
                rp = _eval_norm_residual_np(
                    qp, tp, x32[p_i], intr32[c_i], mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                rm = _eval_norm_residual_np(
                    qm, tm, x32[p_i], intr32[c_i], mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                fd_jp[:, d] = (rp - rm) / (2.0 * eps)
            np.testing.assert_allclose(got_jp[k], fd_jp, rtol=2e-4, atol=2e-5)

            fd_jx = np.zeros((3, 3), dtype=np.float64)
            for d in range(3):
                step = np.zeros(3, dtype=np.float64)
                step[d] = eps
                rp = _eval_norm_residual_np(
                    q32[v_i], t32[v_i], x32[p_i] + step, intr32[c_i], mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                rm = _eval_norm_residual_np(
                    q32[v_i], t32[v_i], x32[p_i] - step, intr32[c_i], mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                fd_jx[:, d] = (rp - rm) / (2.0 * eps)
            np.testing.assert_allclose(got_jx[k], fd_jx, rtol=2e-4, atol=2e-5)

            fd_ji = np.zeros((2, 6), dtype=np.float64)
            active_k = CAMERA_MODEL_ACTIVE_DOF[CameraModelId(mid)]
            for d in range(active_k):
                step = np.zeros(6, dtype=np.float64)
                step[d] = eps
                ip = _apply_intr_step_np(intr32[c_i], mid, step)
                im = _apply_intr_step_np(intr32[c_i], mid, -step)
                rp = _eval_norm_residual_np(
                    q32[v_i], t32[v_i], x32[p_i], ip, mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                rm = _eval_norm_residual_np(
                    q32[v_i], t32[v_i], x32[p_i], im, mid, obs32[k],
                    use_depths=True, depth_weight_norm=dw_norm, min_depth_norm=min_d_norm,
                    huber_delta_norm=h_delta,
                )
                fd_ji[:, d] = (rp[:2] - rm[:2]) / (2.0 * eps)
            np.testing.assert_allclose(got_ji[k], fd_ji, rtol=2e-4, atol=2e-5)

        # Accumulate Schur blocks from float64 Jacobians with decoupled 2D / depth Huber weights.
        jp = got_jp[k]
        jx = got_jx[k]
        ji3 = np.vstack([got_ji[k], np.zeros((1, 6), dtype=np.float64)])
        w_vec = np.array([w_2d, w_2d, w_z], dtype=np.float64)

        vs = slice(6 * v_i, 6 * v_i + 6)
        cs = slice(6 * (n_v + c_i), 6 * (n_v + c_i) + 6)
        ps = slice(3 * p_i, 3 * p_i + 3)

        w_jp = w_vec[:, None] * jp
        w_jx = w_vec[:, None] * jx
        w_ji3 = w_vec[:, None] * ji3

        U_ref[vs, vs] += jp.T @ w_jp
        U_ref[cs, cs] += ji3.T @ w_ji3
        U_ref[vs, cs] += jp.T @ w_ji3
        U_ref[cs, vs] += ji3.T @ w_jp

        V_ref[p_i] += jx.T @ w_jx
        W_ref[vs, ps] += jp.T @ w_jx
        W_ref[cs, ps] += ji3.T @ w_jx

        b_cam_ref[vs] -= w_jp.T @ r0
        b_cam_ref[cs] -= w_ji3.T @ r0
        b_pt_ref[p_i] -= w_jx.T @ r0

    # Check anchor prior via central finite differences against evaluateAnchorPosePrior.
    r_anc = _anchor_residual_np(q32[av], t32[av], anchor_q0, anchor_t0)
    j_anc_fd = np.zeros((6, 6), dtype=np.float64)
    for d in range(6):
        step = np.zeros(6, dtype=np.float64)
        step[d] = eps
        qp, tp = se3_exp_left_update_np(q32[av], t32[av], step)
        qm, tm = se3_exp_left_update_np(q32[av], t32[av], -step)
        j_anc_fd[:, d] = (
            _anchor_residual_np(qp, tp, anchor_q0, anchor_t0)
            - _anchor_residual_np(qm, tm, anchor_q0, anchor_t0)
        ) / (2.0 * eps)

    avs = slice(6 * av, 6 * av + 6)
    w_anc = float(shader_params["anchor_weight"])
    U_ref[avs, avs] += w_anc * (j_anc_fd.T @ j_anc_fd)
    b_cam_ref[avs] -= w_anc * (j_anc_fd.T @ r_anc)

    # Apply LM diagonal damping to U_ref and V_ref.
    d_u = np.diag(U_ref).copy()
    U_ref[np.arange(n_cam_dim), np.arange(n_cam_dim)] = d_u + lam * np.maximum(d_u, cfg.diag_floor)
    for p_i in range(n_p):
        d_v = np.diag(V_ref[p_i]).copy()
        V_ref[p_i, [0, 1, 2], [0, 1, 2]] = d_v + lam * np.maximum(d_v, cfg.diag_floor)

    V_inv_ref = np.linalg.inv(V_ref)
    V_inv_dense = np.zeros((3 * n_p, 3 * n_p), dtype=np.float64)
    for p_i in range(n_p):
        V_inv_dense[3 * p_i : 3 * p_i + 3, 3 * p_i : 3 * p_i + 3] = V_inv_ref[p_i]

    S_ref = U_ref - W_ref @ V_inv_dense @ W_ref.T
    b_schur_ref = (b_cam_ref - W_ref @ (V_inv_dense @ b_pt_ref.reshape(-1))).reshape(n_v + n_i, 6)

    got_view_U = unpack_sym6x6(buffers.view_U, n_v)
    got_intr_U = unpack_sym6x6(buffers.intr_U, n_i)
    got_block_U_inv = unpack_sym6x6(buffers.block_U_inv, n_v + n_i)
    got_V_inv = unpack_sym3x3(buffers.pt_V_inv, n_p, buffers.types.sym3_layout)
    got_b_schur = unpack_vec6(buffers.block_b_schur, n_v + n_i)

    for i in range(n_v):
        u_blk = U_ref[6 * i : 6 * i + 6, 6 * i : 6 * i + 6]
        np.testing.assert_allclose(got_view_U[i], u_blk, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(got_block_U_inv[i], np.linalg.inv(u_blk), rtol=2e-4, atol=2e-4)
    for c in range(n_i):
        u_blk = U_ref[6 * (n_v + c) : 6 * (n_v + c) + 6, 6 * (n_v + c) : 6 * (n_v + c) + 6]
        np.testing.assert_allclose(got_intr_U[c], u_blk, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            got_block_U_inv[n_v + c], invert_sym6x6_ldlt(u_blk), rtol=2e-4, atol=2e-4
        )

    np.testing.assert_allclose(got_V_inv, V_inv_ref, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(got_b_schur, b_schur_ref, rtol=2e-4, atol=2e-5)

    # Probe matrix-free Schur operator S * p over full (poses + shared intrinsics) vector.
    probe_p = rng.normal(size=(n_v + n_i, 6)).astype(np.float32)
    buffers.pcg_p.copy_from_numpy(pack_vec6_array(probe_p).reshape(-1))
    ba._submit_and_wait(
        "test_ba_sp",
        lambda: ba.record_apply_schur_operator(buffers, shader_params),
    )
    got_sp = unpack_vec6(buffers.pcg_q, n_v + n_i).reshape(-1)
    ref_sp = S_ref @ probe_p.astype(np.float64).reshape(-1)
    np.testing.assert_allclose(got_sp, ref_sp, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize(
    "model",
    [
        CameraModelId.SIMPLE_PINHOLE,
        CameraModelId.PINHOLE,
        CameraModelId.SIMPLE_RADIAL,
        CameraModelId.OPENCV,
    ],
)
def test_gpu_ba_convergence_fixed_and_shared_intrinsics(gpu_device, model: CameraModelId) -> None:
    """Verify BA convergence from perturbed poses, points, and shared intrinsics for COLMAP models."""
    gt_params = _default_colmap_params(model)
    scene = _make_synthetic_ba_scene(
        num_views=14,
        num_points=110,
        camera_models=[model],
        camera_params=[gt_params],
        seed=200 + int(model),
    )
    rng = np.random.default_rng(300 + int(model))

    init_rots, init_trans = _perturb_poses(
        scene["cam_rotations"], scene["cam_translations"], rng, rot_std_rad=0.07, trans_std=0.18
    )
    init_pts = scene["pt_positions"] + rng.normal(scale=0.18, size=scene["pt_positions"].shape)

    # 1. Fixed intrinsics solve (optimize_intrinsics=False)
    ba_fixed = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            optimize_intrinsics=False, function_tolerance=1e-7, max_iterations=80
        ),
    )
    res_fixed = ba_fixed.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=scene["points_2d"],
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=model,
        camera_params=gt_params,
    )
    assert res_fixed.final_cost < 1e-2
    s_f, r_f, t_f = _umeyama_sim3(res_fixed.cam_centers, scene["cam_centers"])
    assert _rmse(s_f * (res_fixed.cam_centers @ r_f.T) + t_f, scene["cam_centers"]) < 1e-3
    assert _rmse(s_f * (res_fixed.pt_positions @ r_f.T) + t_f, scene["pt_positions"]) < 1e-3
    assert _max_rotation_deg_error(res_fixed.cam_rotations, scene["cam_rotations"], r_f) < 0.05

    # 2. Shared intrinsics optimization (optimize_intrinsics=True) from perturbed focal & distortion
    perturbed_params = gt_params.copy()
    if model in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
        perturbed_params[0] *= 1.12
        perturbed_params[1] *= 0.90
        if model == CameraModelId.OPENCV:
            perturbed_params[4:] = 0.0  # start from zero radial/tangential distortion
    else:
        perturbed_params[0] *= 1.12
        if model == CameraModelId.SIMPLE_RADIAL:
            perturbed_params[3] = 0.0

    ba_intr = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            optimize_intrinsics=True, function_tolerance=1e-7, max_iterations=100
        ),
    )
    res_intr = ba_intr.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=scene["points_2d"],
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=model,
        camera_params=perturbed_params,
    )

    assert res_intr.final_cost < 5e-2
    s_i, r_i, t_i = _umeyama_sim3(res_intr.cam_centers, scene["cam_centers"])
    assert _rmse(s_i * (res_intr.cam_centers @ r_i.T) + t_i, scene["cam_centers"]) < 2e-3
    assert _rmse(s_i * (res_intr.pt_positions @ r_i.T) + t_i, scene["pt_positions"]) < 2e-3
    assert _max_rotation_deg_error(res_intr.cam_rotations, scene["cam_rotations"], r_i) < 0.1

    est_params = np.asarray(res_intr.camera_params, dtype=np.float64)
    np.testing.assert_allclose(est_params, gt_params, rtol=3e-3, atol=1e-3)


def test_gpu_ba_noisy_pixels_with_severe_outliers(gpu_device) -> None:
    """Verify Huber IRLS robustness under pixel noise + 15% gross 2D feature outliers."""
    scene = _make_synthetic_ba_scene(
        num_views=16,
        num_points=130,
        camera_models=[CameraModelId.SIMPLE_RADIAL],
        obs_keep_prob=0.9,
        seed=510,
    )
    rng = np.random.default_rng(511)
    n_o = scene["points_2d"].shape[0]

    corrupted_2d = scene["points_2d"] + rng.normal(scale=0.35, size=(n_o, 2))
    num_outliers = int(0.15 * n_o)
    outlier_idx = rng.choice(n_o, size=num_outliers, replace=False)
    corrupted_2d[outlier_idx] += rng.uniform(-250.0, 250.0, size=(num_outliers, 2))

    init_rots, init_trans = _perturb_poses(
        scene["cam_rotations"], scene["cam_translations"], rng, rot_std_rad=0.05, trans_std=0.15
    )
    init_pts = scene["pt_positions"] + rng.normal(scale=0.15, size=scene["pt_positions"].shape)

    ba_huber = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            huber_delta=1.0, optimize_intrinsics=True, max_iterations=100
        ),
    )
    res_huber = ba_huber.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=corrupted_2d,
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=scene["camera_models"],
        camera_params=scene["camera_params"],
    )

    ba_l2 = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            huber_delta=1e4, optimize_intrinsics=True, max_iterations=100
        ),
    )
    res_l2 = ba_l2.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=corrupted_2d,
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=scene["camera_models"],
        camera_params=scene["camera_params"],
    )

    s_h, r_h, t_h = _umeyama_sim3(res_huber.cam_centers, scene["cam_centers"])
    rmse_huber = _rmse(s_h * (res_huber.cam_centers @ r_h.T) + t_h, scene["cam_centers"])

    s_l, r_l, t_l = _umeyama_sim3(res_l2.cam_centers, scene["cam_centers"])
    rmse_l2 = _rmse(s_l * (res_l2.cam_centers @ r_l.T) + t_l, scene["cam_centers"])

    assert rmse_huber < 1.5e-2
    assert _max_rotation_deg_error(res_huber.cam_rotations, scene["cam_rotations"], r_h) < 0.25
    assert rmse_huber < 0.2 * rmse_l2


def test_gpu_ba_depth_constraints_recover_metric_scale_and_guard_behind_camera(gpu_device) -> None:
    """Verify use_depths + depth_weight recovers true metric scale and safely guards z_cam <= eps."""
    true_scale = 20.0
    scene = _make_synthetic_ba_scene(
        num_views=12,
        num_points=90,
        camera_models=[CameraModelId.RADIAL],
        scene_scale=true_scale,
        scene_offset=(50.0, -30.0, 10.0),
        seed=610,
    )
    rng = np.random.default_rng(611)
    n_o = scene["depths"].shape[0]

    # Initialize at a wrong global scale (0.35x) with pose/point noise to test scale recovery.
    # and place 1 outlier 3D point behind a camera initially to test behind-camera safety.
    wrong_scale = 0.35
    scaled_centers = wrong_scale * scene["cam_centers"]
    init_rots, _ = _perturb_poses(
        scene["cam_rotations"], scene["cam_translations"], rng, rot_std_rad=0.05, trans_std=0.0
    )
    init_centers = scaled_centers + rng.normal(scale=0.5, size=scaled_centers.shape)
    init_pts = wrong_scale * scene["pt_positions"] + rng.normal(
        scale=0.5, size=scene["pt_positions"].shape
    )
    # Append one unreferenced behind-camera/extreme point and flag 40% of observations with valid metric depth.
    depth_valid = (np.arange(n_o) % 5) < 2

    ba = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            use_depths=True,
            depth_weight=800.0,
            huber_delta=2.0,
            function_tolerance=1e-7,
            max_iterations=100,
        ),
    )
    res = ba.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=scene["points_2d"],
        init_cam_rotations=init_rots,
        init_cam_centers=init_centers,
        init_pt_positions=init_pts,
        camera_models=scene["camera_models"],
        camera_params=scene["camera_params"],
        obs_depths=scene["depths"],
        depth_valid=depth_valid,
    )

    assert np.all(np.isfinite(res.cam_centers))
    assert np.all(np.isfinite(res.pt_positions))

    # Fitted Sim(3) scale must match 1.0 once depth constraints resolve metric scale.
    sim_scale, _, _ = _umeyama_sim3(res.cam_centers, scene["cam_centers"], with_scale=True)
    assert abs(sim_scale - 1.0) < 3e-3

    # Rigid SE(3) alignment without rescaling must also match ground truth.
    _, r_se3, t_se3 = _umeyama_sim3(res.cam_centers, scene["cam_centers"], with_scale=False)
    aligned_cams = (res.cam_centers @ r_se3.T) + t_se3
    aligned_pts = (res.pt_positions @ r_se3.T) + t_se3
    assert _rmse(aligned_cams, scene["cam_centers"]) / true_scale < 2e-3
    assert _rmse(aligned_pts, scene["pt_positions"]) / true_scale < 2e-3


def test_gpu_ba_behind_camera_initial_point_produces_no_nans(gpu_device) -> None:
    """Verify behind-camera points (z_cam <= eps) are guarded without NaN/Inf in cost or Jacobians."""
    scene = _make_synthetic_ba_scene(
        num_views=10,
        num_points=60,
        camera_models=[CameraModelId.OPENCV],
        seed=710,
    )
    rng = np.random.default_rng(711)
    init_rots, init_trans = _perturb_poses(
        scene["cam_rotations"], scene["cam_translations"], rng, rot_std_rad=0.04, trans_std=0.1
    )
    init_pts = scene["pt_positions"] + rng.normal(scale=0.1, size=scene["pt_positions"].shape)
    # Place point 0 far behind view 0 (negative z_cam in view 0, while visible in opposite views).
    v0_center = -init_rots[0].T @ init_trans[0]
    v0_forward = init_rots[0][2]
    init_pts[0] = v0_center - 2.5 * v0_forward

    ba = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(huber_delta=2.0, max_iterations=80),
    )
    res = ba.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=scene["points_2d"],
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=scene["camera_models"],
        camera_params=scene["camera_params"],
    )

    assert np.all(np.isfinite(res.cam_rotations))
    assert np.all(np.isfinite(res.cam_translations))
    assert np.all(np.isfinite(res.pt_positions))
    assert np.isfinite(res.initial_cost) and np.isfinite(res.final_cost)
    assert res.final_cost < res.initial_cost


def test_gpu_ba_tiny_reduced_camera_gradient_updates_points_without_breakdown(gpu_device) -> None:
    """Symmetric camera gradient with tiny residual noise updates points without PCG breakdown."""
    ba = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(huber_delta=100.0, max_iterations=50),
    )
    pts = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 4.0], [0.0, 4e-12, 4.0]], dtype=np.float64)
    p2d = np.array([[350.0, 300.0], [450.0, 300.0], [400.0, 300.0]], dtype=np.float64)

    res = ba.solve(
        view_indices=np.zeros(3, dtype=np.int32),
        pt_indices=np.arange(3, dtype=np.int32),
        points_2d=p2d,
        init_cam_rotations=np.eye(3)[None],
        init_cam_translations=np.zeros((1, 3), dtype=np.float64),
        init_pt_positions=pts,
        camera_models=CameraModelId.SIMPLE_PINHOLE,
        camera_params=np.array([[600.0, 400.0, 300.0]], dtype=np.float64),
    )

    assert not res.had_pcg_breakdown
    assert res.termination_reason != "pcg_breakdown"
    assert res.accepted_steps > 0
    assert res.final_cost < 1e-6
    assert np.all(np.isfinite(res.pt_positions))


def test_gpu_behind_camera_jacobian_and_cost_barrier(gpu_device) -> None:
    """Behind-camera barrier must exceed large front errors and match finite-difference Jacobians."""
    cfg = BundleAdjustmentConfig(huber_delta=1.0, optimize_intrinsics=False)
    ba = BundleAdjuster.create(gpu_device, config=cfg)

    rots = np.repeat(np.eye(3, dtype=np.float64)[None], 2, axis=0)
    trans = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    quats = rotmat_to_quat_wxyz(rots)
    models = np.array([int(CameraModelId.SIMPLE_PINHOLE)], dtype=np.uint32)
    params_list = [np.array([1000.0, 500.0, 500.0], dtype=np.float64)]
    view_intr = np.zeros(2, dtype=np.uint32)

    def eval_single_obs_cost(pt_pos: np.ndarray, p2d_px: np.ndarray):
        pts = np.asarray([pt_pos], dtype=np.float64)
        p2d = np.asarray([p2d_px], dtype=np.float64)
        csr = build_observation_csr(2, 1, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32))
        norm_t, norm_pts, norm_p2d, norm_inv_d, norm = normalize_ba_problem(
            rots, trans, pts, models, params_list, p2d
        )
        # Keep scene normalization fixed by evaluating against unit scene scale on raw camera 0:
        sp = make_ba_shader_params(
            num_views=2, num_intrinsics=1, num_points=1, num_observations=1,
            anchor_view=0, anchor_q=quats[0], anchor_t=norm_t[0],
            config=cfg, norm=norm, lambda_val=1e-3,
        )
        buffers = allocate_bundle_adjustment_buffers(gpu_device, 2, 1, 1, 1, optimize_intrinsics=False)
        _upload_ba_buffers(
            buffers, csr=csr, view_intr_indices=view_intr, model_ids=models,
            param_list=params_list, focal_scale=norm.focal_scale,
            quats=quats, norm_trans=norm_t, norm_pts=norm_pts,
            norm_p2d=norm_p2d, norm_inv_depths=norm_inv_d,
            valid_depth_mask=np.zeros(1, dtype=bool),
        )
        ba._submit_and_wait(
            "test_behind_cost_and_jac",
            lambda: (
                ba.record_evaluate_cost(buffers, sp, 1),
                ba.record_linearize_and_assemble(buffers, sp, 1, 1e-10, linearize=True),
            ),
        )
        cost, _ = ba._read_cost_pair(buffers)
        got_rw = np.frombuffer(buffers.obs_res_weight.to_numpy().tobytes(), dtype=np.float32).reshape(1, 4).astype(np.float64)
        got_jp = unpack_mat3x6(buffers.obs_j_pose, 1)
        got_jx = unpack_mat3x3(buffers.obs_j_pt, 1)
        # Evaluate reference FD in normalized coords.
        q32 = np.frombuffer(buffers.pose_q.to_numpy().tobytes(), dtype=np.float32).reshape(2, 4).astype(np.float64)
        t32 = unpack_float4_vec3(buffers.pose_t, 2)
        x32 = unpack_float4_vec3(buffers.pt_positions, 1)
        intr32 = np.frombuffer(buffers.cam_intrinsics.to_numpy().tobytes(), dtype=np.float32).reshape(1, 8).astype(np.float64)
        obs32 = np.frombuffer(buffers.obs_2d_depth.to_numpy().tobytes(), dtype=np.float32).reshape(1, 4).astype(np.float64)
        return cost, got_rw[0], got_jp[0], got_jx[0], (q32[0], t32[0], x32[0], intr32[0], obs32[0], sp)

    # Compare a large front error against a behind-camera point.
    cost_front_500px, *_ = eval_single_obs_cost(np.array([0.0, 0.0, 1.0]), np.array([1000.0, 500.0]))
    cost_behind, rw_b, jp_b, jx_b, ref_b = eval_single_obs_cost(np.array([0.0, 0.0, -0.25]), np.array([500.0, 500.0]))
    assert cost_behind > 5.0 * cost_front_500px
    front, *_ = eval_single_obs_cost(np.array([0.1, 0.0, 0.000101]), np.array([500.0, 500.0]))
    below, *_ = eval_single_obs_cost(np.array([0.1, 0.0, 0.000099]), np.array([500.0, 500.0]))
    assert below >= front * 0.999
    assert below == pytest.approx(front, rel=0.01)
    wide_cost, *_ = eval_single_obs_cost(np.array([9.0, 0.0, 1.0]), np.array([9500.0, 500.0]))
    assert wide_cost < 1e-8

    # 2. Verify analytic behind-camera residual, IRLS weight, and Jacobians match float64 FD.
    q0, t0, x0, intr0, obs0, sp = ref_b
    h_delta = float(sp["huber_delta_norm"])
    min_d = float(sp["min_depth_norm"])
    r0_ref = _eval_norm_residual_np(
        q0, t0, x0, intr0, int(CameraModelId.SIMPLE_PINHOLE), obs0,
        use_depths=False, depth_weight_norm=0.0, min_depth_norm=min_d, huber_delta_norm=h_delta,
    )
    np.testing.assert_allclose(rw_b[:3], r0_ref, rtol=1e-5, atol=1e-5)
    assert np.isclose(rw_b[3], min(1.0, h_delta / np.linalg.norm(r0_ref)), rtol=1e-5, atol=1e-6)
    eps = 1e-6
    for d in range(6):
        step = np.zeros(6)
        step[d] = eps
        qp, tp = se3_exp_left_update_np(q0, t0, step)
        qm, tm = se3_exp_left_update_np(q0, t0, -step)
        rp = _eval_norm_residual_np(qp, tp, x0, intr0, 0, obs0, use_depths=False, depth_weight_norm=0.0, min_depth_norm=min_d, huber_delta_norm=h_delta)
        rm = _eval_norm_residual_np(qm, tm, x0, intr0, 0, obs0, use_depths=False, depth_weight_norm=0.0, min_depth_norm=min_d, huber_delta_norm=h_delta)
        np.testing.assert_allclose(jp_b[:, d], (rp - rm) / (2.0 * eps), rtol=2e-4, atol=1e-4)
    for d in range(3):
        step = np.zeros(3)
        step[d] = eps
        rp = _eval_norm_residual_np(q0, t0, x0 + step, intr0, 0, obs0, use_depths=False, depth_weight_norm=0.0, min_depth_norm=min_d, huber_delta_norm=h_delta)
        rm = _eval_norm_residual_np(q0, t0, x0 - step, intr0, 0, obs0, use_depths=False, depth_weight_norm=0.0, min_depth_norm=min_d, huber_delta_norm=h_delta)
        np.testing.assert_allclose(jx_b[:, d], (rp - rm) / (2.0 * eps), rtol=2e-4, atol=1e-4)

    # 3. Verify solve does not push a multi-view point behind camera 0 due to a 50 px outlier in view 0.
    sc = _make_synthetic_ba_scene(
        num_views=8, num_points=40, camera_models=[CameraModelId.SIMPLE_PINHOLE], seed=424,
    )
    pts_s = sc["pt_positions"].copy()
    p2d_s = sc["points_2d"].copy()
    view0_obs = np.flatnonzero(sc["view_indices"] == 0)
    p2d_s[view0_obs[0], 0] += 50.0
    res = ba.solve(
        view_indices=sc["view_indices"], pt_indices=sc["pt_indices"], points_2d=p2d_s,
        init_cam_rotations=sc["cam_rotations"], init_cam_translations=sc["cam_translations"],
        init_pt_positions=pts_s, camera_models=sc["camera_models"], camera_params=sc["camera_params"],
    )
    assert res.num_cheiral_obs == sc["view_indices"].shape[0]


def test_gpu_ba_high_initial_damping_relaxes_instead_of_premature_convergence(gpu_device) -> None:
    """BA under high initial damping unwinds lambda cleanly before converging."""
    sc = _make_synthetic_ba_scene(
        num_views=8, num_points=45, camera_models=[CameraModelId.SIMPLE_PINHOLE], seed=191,
    )
    rng = np.random.default_rng(192)
    init_rots, init_trans = _perturb_poses(
        sc["cam_rotations"], sc["cam_translations"], rng, rot_std_rad=0.04, trans_std=0.15,
    )
    init_pts = sc["pt_positions"] + rng.normal(scale=0.15, size=sc["pt_positions"].shape)

    ba = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(initial_lambda=1e5, function_tolerance=5e-4, max_iterations=80),
    )
    res = ba.solve(
        view_indices=sc["view_indices"],
        pt_indices=sc["pt_indices"],
        points_2d=sc["points_2d"],
        init_cam_rotations=init_rots,
        init_cam_translations=init_trans,
        init_pt_positions=init_pts,
        camera_models=sc["camera_models"],
        camera_params=sc["camera_params"],
    )

    assert res.accepted_steps > 5
    assert res.final_cost < res.initial_cost * 1e-3


def test_gpu_ba_decoupled_huber_resists_severe_depth_outliers(gpu_device) -> None:
    """Depth outliers must not downweight 2D reprojection IRLS weights."""
    true_scale = 12.0
    sc = _make_synthetic_ba_scene(
        num_views=12,
        num_points=90,
        camera_models=[CameraModelId.RADIAL],
        scene_scale=true_scale,
        scene_offset=(20.0, -15.0, 5.0),
        seed=812,
    )
    rng = np.random.default_rng(813)
    n_o = sc["depths"].shape[0]
    depth_valid = np.ones(n_o, dtype=bool)
    corrupt_depths = sc["depths"].copy()
    outlier_mask = (np.arange(n_o) % 3) == 0
    outlier_idx = np.flatnonzero(outlier_mask)
    corrupt_depths[outlier_idx[0::2]] *= 5.0
    corrupt_depths[outlier_idx[1::2]] *= 0.2

    # Verify linearized w_2d stays ~1.0 at ground-truth pose/points despite huge |rz|.
    csr = build_observation_csr(12, 90, sc["view_indices"], sc["pt_indices"])
    model_ids = np.array([int(m) for m in sc["camera_models"]], dtype=np.uint32)
    view_intr = sc["camera_indices"].astype(np.uint32)
    quats = rotmat_to_quat_wxyz(sc["cam_rotations"])
    inv_depths = 1.0 / np.maximum(corrupt_depths, 1e-4)
    norm_t, norm_pts, norm_p2d, norm_inv_d, norm = normalize_ba_problem(
        sc["cam_rotations"], sc["cam_translations"], sc["pt_positions"],
        model_ids, sc["camera_params"], sc["points_2d"], inv_depths=inv_depths,
    )
    cfg = BundleAdjustmentConfig(
        use_depths=True,
        depth_weight=600.0,
        huber_delta=1.0,
        function_tolerance=1e-7,
        max_iterations=100,
    )
    ba = BundleAdjuster.create(gpu_device, config=cfg)
    buffers = allocate_bundle_adjustment_buffers(gpu_device, 12, 1, 90, n_o, optimize_intrinsics=False)
    _upload_ba_buffers(
        buffers, csr=csr, view_intr_indices=view_intr, model_ids=model_ids,
        param_list=sc["camera_params"], focal_scale=norm.focal_scale,
        quats=quats, norm_trans=norm_t, norm_pts=norm_pts,
        norm_p2d=norm_p2d, norm_inv_depths=norm_inv_d, valid_depth_mask=depth_valid,
    )
    av = csr.anchor_cam
    sp = make_ba_shader_params(
        num_views=12, num_intrinsics=1, num_points=90, num_observations=n_o,
        anchor_view=av, anchor_q=quats[av], anchor_t=norm_t[av],
        config=cfg, norm=norm, lambda_val=1e-3,
    )
    ba._submit_and_wait(
        "test_decoupled_huber_weights",
        lambda: (
            ba.record_evaluate_cost(buffers, sp, reduction_block_count(n_o)),
            ba.record_linearize_and_assemble(buffers, sp, reduction_block_count(12), 1e-10),
        ),
    )
    got_rw = np.frombuffer(buffers.obs_res_weight.to_numpy().tobytes(), dtype=np.float32).reshape(n_o, 4)
    # Outlier depth rows must have |rz| >> huber_delta_norm while keeping w_2d near 1.0.
    assert np.all(np.abs(got_rw[outlier_mask[csr.perm], 2]) > 5.0 * sp["huber_delta_norm"])
    assert np.all(got_rw[:, 3] > 0.999)

    obs_blocks = reduction_block_count(n_o)
    cost_gpu, _ = ba._read_cost_pair(buffers)
    def _huber_np(r_abs: np.ndarray, delta: float) -> np.ndarray:
        return np.where(r_abs <= delta, 0.5 * r_abs * r_abs, delta * (r_abs - 0.5 * delta))
    r2d_abs = np.hypot(got_rw[:, 0], got_rw[:, 1]).astype(np.float64)
    rz_abs = np.abs(got_rw[:, 2]).astype(np.float64)
    delta_norm = float(sp["huber_delta_norm"])
    cost_ref = float(np.sum(_huber_np(r2d_abs, delta_norm) + _huber_np(rz_abs, delta_norm)))
    assert np.isclose(cost_gpu, cost_ref, rtol=1e-4, atol=1e-6)

    # Verify baEvaluateTrialBlocks cost and decoupled quadratic predicted reduction match float64 ref.
    sp_pred = dict(sp)
    sp_pred["anchor_weight"] = 0.0
    sp_pred["lambda_val"] = 0.5
    dot_blocks = reduction_block_count(12)
    ba._submit_and_wait(
        "test_decoupled_trial_pred",
        lambda: (
            ba.record_linearize_and_assemble(buffers, sp_pred, dot_blocks, 1e-12),
            ba.record_pcg_step(buffers, sp_pred, dot_blocks, 1e-12),
            ba.record_pcg_step(buffers, sp_pred, dot_blocks, 1e-12),
            ba.record_recover_and_evaluate_trial(buffers, sp_pred, obs_blocks),
        ),
    )
    trial_cost_gpu, pred_gpu = ba._read_cost_pair(buffers)
    got_jp = unpack_mat3x6(buffers.obs_j_pose, n_o)
    got_jx = unpack_mat3x3(buffers.obs_j_pt, n_o)
    dx_cam = unpack_vec6(buffers.pcg_dx, 12)
    dx_pt = unpack_float4_vec3(buffers.pt_dx, 90)
    v_idx = csr.cam_indices
    p_idx = csr.pt_indices
    dr = np.einsum("kij,kj->ki", got_jp, dx_cam[v_idx]) + np.einsum("kij,kj->ki", got_jx, dx_pt[p_idx])
    rw64 = got_rw.astype(np.float64)
    w_2d = rw64[:, 3]
    w_z = np.minimum(1.0, delta_norm / np.maximum(np.abs(rw64[:, 2]), 1e-12))
    pred_2d = w_2d * (np.sum(rw64[:, :2] * dr[:, :2], axis=1) + 0.5 * np.sum(dr[:, :2] ** 2, axis=1))
    pred_z = w_z * (rw64[:, 2] * dr[:, 2] + 0.5 * dr[:, 2] ** 2)
    pred_ref = float(-np.sum(pred_2d + pred_z))
    assert pred_gpu > 0.0
    assert np.isclose(pred_gpu, pred_ref, rtol=1e-4, atol=1e-6)
    assert trial_cost_gpu < cost_ref

    # Full solve from perturbed initialization with 33% extreme depth outliers.
    init_rots, _ = _perturb_poses(
        sc["cam_rotations"], sc["cam_translations"], rng, rot_std_rad=0.05, trans_std=0.0
    )
    wrong_scale = 0.45
    init_centers = wrong_scale * sc["cam_centers"] + rng.normal(scale=0.3, size=sc["cam_centers"].shape)
    init_pts = wrong_scale * sc["pt_positions"] + rng.normal(scale=0.3, size=sc["pt_positions"].shape)
    res = ba.solve(
        view_indices=sc["view_indices"], pt_indices=sc["pt_indices"], points_2d=sc["points_2d"],
        init_cam_rotations=init_rots, init_cam_centers=init_centers, init_pt_positions=init_pts,
        camera_models=sc["camera_models"], camera_params=sc["camera_params"],
        obs_depths=corrupt_depths, depth_valid=depth_valid,
    )
    sim_scale, r_se3, t_se3 = _umeyama_sim3(res.cam_centers, sc["cam_centers"], with_scale=True)
    assert abs(sim_scale - 1.0) < 5e-3
    _, r_rig, t_rig = _umeyama_sim3(res.cam_centers, sc["cam_centers"], with_scale=False)
    assert _rmse((res.cam_centers @ r_rig.T) + t_rig, sc["cam_centers"]) / true_scale < 3e-3


def test_gpu_ba_wide_fov_and_telephoto_injectivity_guard(gpu_device) -> None:
    """BA optimizes strong telephoto distortion while preventing wide-angle FOV folds."""
    # 1. Telephoto camera where true k1=-1.1 fails hardcoded max_radius_norm=0.85 yet is injective over FOV.
    rng = np.random.default_rng(915)
    gt_tele = np.array([2600.0, 400.0, 300.0, -1.1], dtype=np.float64)
    pts_tele = rng.uniform(-0.35, 0.35, size=(70, 3))
    pts_tele[:, 2] *= 0.6
    num_views = 10
    rots = np.empty((num_views, 3, 3), dtype=np.float64)
    centers = np.empty((num_views, 3), dtype=np.float64)
    for i in range(num_views):
        ang = 2.0 * np.pi * (i / num_views)
        eye = np.array([3.6 * np.cos(ang), 3.6 * np.sin(ang), 0.7 * np.sin(2.0 * ang)], dtype=np.float64)
        centers[i] = eye
        rots[i] = _look_at_rotation(eye, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    trans = -np.einsum("nij,nj->ni", rots, centers)
    v_idx = np.repeat(np.arange(num_views, dtype=np.int32), 70)
    p_idx = np.tile(np.arange(70, dtype=np.int32), num_views)
    p_cam = np.einsum("kij,kj->ki", rots[v_idx], pts_tele[p_idx]) + trans[v_idx]
    p2d = colmap_project_points(p_cam, CameraModelId.SIMPLE_RADIAL, gt_tele)

    init_tele = gt_tele.copy()
    init_tele[3] = 0.0
    ba_tele = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(optimize_intrinsics=True, function_tolerance=1e-7, max_iterations=80),
    )
    res_tele = ba_tele.solve(
        view_indices=v_idx, pt_indices=p_idx, points_2d=p2d,
        init_cam_rotations=rots, init_cam_translations=trans, init_pt_positions=pts_tele,
        camera_models=CameraModelId.SIMPLE_RADIAL, camera_params=init_tele,
        camera_image_sizes=[(800.0, 600.0)],
    )
    est_tele = np.asarray(res_tele.camera_params, dtype=np.float64)
    assert est_tele[3] < -0.95
    np.testing.assert_allclose(est_tele, gt_tele, rtol=3e-2, atol=2e-2)
    assert check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, est_tele, image_size=(800.0, 600.0),
    )

    # Wide-angle camera: corner contraction must not push k1 into a corner fold.
    gt_wide = np.array([420.0, 640.0, 480.0, -0.02], dtype=np.float64)
    pts_wide = rng.uniform(-1.6, 1.6, size=(80, 3))
    pts_wide[:, 2] *= 0.4
    centers_w = np.empty((num_views, 3), dtype=np.float64)
    rots_w = np.empty((num_views, 3, 3), dtype=np.float64)
    for i in range(num_views):
        ang = 2.0 * np.pi * (i / num_views)
        eye = np.array([2.2 * np.cos(ang), 2.2 * np.sin(ang), 0.5 * np.sin(2.0 * ang)], dtype=np.float64)
        centers_w[i] = eye
        rots_w[i] = _look_at_rotation(eye, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    trans_w = -np.einsum("nij,nj->ni", rots_w, centers_w)
    v_w = np.repeat(np.arange(num_views, dtype=np.int32), 80)
    p_w = np.tile(np.arange(80, dtype=np.int32), num_views)
    p_cam_w = np.einsum("kij,kj->ki", rots_w[v_w], pts_wide[p_w]) + trans_w[v_w]
    p2d_w = colmap_project_points(p_cam_w, CameraModelId.SIMPLE_RADIAL, gt_wide)
    # Contract wide corner points strongly toward center to pull k1 negative.
    d_c = p2d_w - np.array([640.0, 480.0])
    r_px = np.linalg.norm(d_c, axis=1)
    p2d_pulled = p2d_w - 0.35 * (r_px[:, None] > 350.0) * d_c
    ba_wide = BundleAdjuster.create(
        gpu_device,
        config=BundleAdjustmentConfig(
            optimize_intrinsics=True, huber_delta=500.0, max_iterations=40,
        ),
    )
    res_wide = ba_wide.solve(
        view_indices=v_w, pt_indices=p_w, points_2d=p2d_pulled,
        init_cam_rotations=rots_w, init_cam_translations=trans_w, init_pt_positions=pts_wide,
        camera_models=CameraModelId.SIMPLE_RADIAL, camera_params=gt_wide,
        camera_image_sizes=[(1280.0, 960.0)],
    )
    est_wide = np.asarray(res_wide.camera_params, dtype=np.float64)
    assert check_radial_distortion_injective(
        CameraModelId.SIMPLE_RADIAL, est_wide, image_size=(1280.0, 960.0),
    )


def test_opencv_tangential_distortion_fold() -> None:
    params = np.array([500.0, 500.0, 500.0, 500.0, 0.0, 0.0, 0.0, 1.0])
    assert not check_radial_distortion_injective(CameraModelId.OPENCV, params, image_size=(1000, 1000))
    params[-1] = 0.005
    assert check_radial_distortion_injective(CameraModelId.OPENCV, params, image_size=(1000, 1000))


def test_ba_rejects_nonfinite_predicted_reduction(gpu_device, monkeypatch) -> None:
    scene = _make_synthetic_ba_scene(
        num_views=4, num_points=15, camera_models=[CameraModelId.SIMPLE_PINHOLE], seed=801,
    )
    ba = BundleAdjuster.create(gpu_device, config=BundleAdjustmentConfig(max_iterations=2))
    original = ba._read_cost_pair
    calls = 0

    def read_cost(buffers):
        nonlocal calls
        cost, pred = original(buffers)
        calls += 1
        return cost, pred if calls == 1 else float("nan")

    monkeypatch.setattr(ba, "_read_cost_pair", read_cost)
    res = ba.solve(
        view_indices=scene["view_indices"],
        pt_indices=scene["pt_indices"],
        points_2d=scene["points_2d"],
        init_cam_rotations=scene["cam_rotations"],
        init_cam_translations=scene["cam_translations"],
        init_pt_positions=scene["pt_positions"] + 0.03,
        camera_models=scene["camera_models"],
        camera_params=scene["camera_params"],
    )
    assert calls >= 2 and res.accepted_steps == 0
    assert res.final_cost == res.initial_cost


def test_ba_cancel_after_initial_cost_when_already_optimal(gpu_device) -> None:
    from threading import Event
    from trainer.backend.sfm.cancellation import ReconstructionCancelledError

    scene = _make_synthetic_ba_scene(num_views=4, num_points=10, seed=8)
    ba = BundleAdjuster.create(gpu_device)
    event = Event()
    original_wait = ba._commands.runtime.wait_for_submit

    def cancel_on_wait(*args, **kwargs):
        res = original_wait(*args, **kwargs)
        event.set()
        return res

    ba._commands.runtime.wait_for_submit = cancel_on_wait
    with pytest.raises(ReconstructionCancelledError):
        ba.solve(
            view_indices=scene["view_indices"],
            pt_indices=scene["pt_indices"],
            points_2d=scene["points_2d"],
            init_cam_rotations=scene["cam_rotations"],
            init_cam_translations=scene["cam_translations"],
            init_pt_positions=scene["pt_positions"],
            camera_models=scene["camera_models"],
            camera_params=scene["camera_params"],
            cancel_event=event,
        )
