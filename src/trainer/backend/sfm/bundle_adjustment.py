# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Single-camera Bundle Adjustment via point-Schur LM and matrix-free PCG."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from threading import Event

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm.buffers import (
    BundleAdjustmentBuffers,
    allocate_bundle_adjustment_buffers,
    linear_thread_count_256,
    pack_vec3_as_float4,
    reduction_block_count,
    unpack_float4_vec3,
    unpack_vec6,
    workgroup_thread_count_256,
)
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.global_positioning import (
    ObservationCSR,
    _require_finite_array,
    _validate_index_array,
    _validate_rotations_so3,
    build_observation_csr,
    find_observation_components,
)

_LAMBDA_MIN = 1e-9
_LAMBDA_MAX = 1e10
_ZERO_COST_TOL = 1e-13
_LDL_PIVOT_REL_FLOOR = 1e-6
_SCALE_FLOOR = 1e-30


class CameraModelId(IntEnum):
    """Supported COLMAP single-camera model IDs (0..4)."""

    SIMPLE_PINHOLE = 0
    PINHOLE = 1
    SIMPLE_RADIAL = 2
    RADIAL = 3
    OPENCV = 4


CAMERA_MODEL_PARAM_COUNTS: dict[CameraModelId, int] = {
    CameraModelId.SIMPLE_PINHOLE: 3,  # f, cx, cy
    CameraModelId.PINHOLE: 4,         # fx, fy, cx, cy
    CameraModelId.SIMPLE_RADIAL: 4,   # f, cx, cy, k1
    CameraModelId.RADIAL: 5,          # f, cx, cy, k1, k2
    CameraModelId.OPENCV: 8,          # fx, fy, cx, cy, k1, k2, p1, p2
}

CAMERA_MODEL_ACTIVE_DOF: dict[CameraModelId, int] = {
    CameraModelId.SIMPLE_PINHOLE: 1,  # f
    CameraModelId.PINHOLE: 2,         # fx, fy
    CameraModelId.SIMPLE_RADIAL: 2,   # f, k1
    CameraModelId.RADIAL: 3,          # f, k1, k2
    CameraModelId.OPENCV: 6,          # fx, fy, k1, k2, p1, p2
}


@dataclass(frozen=True)
class BundleAdjustmentConfig:
    """Hyperparameters for single-camera Bundle Adjustment."""

    huber_delta: float = 1.0
    max_iterations: int = 100
    function_tolerance: float = 5e-4
    pcg_tolerance: float = 1e-5
    pcg_max_iterations: int = 128
    pcg_check_interval: int = 16
    pcg_inexact_lm: bool = True
    initial_lambda: float = 1e-3
    anchor_weight: float = 1.0
    diag_floor: float = 1e-6
    optimize_intrinsics: bool = False
    use_depths: bool = False
    depth_weight: float = 1.0
    min_depth: float = 1e-4
    step_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        if self.huber_delta <= 0.0 or not np.isfinite(self.huber_delta):
            raise ValueError("huber_delta must be finite and > 0")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be >= 0")
        if self.function_tolerance < 0.0 or not np.isfinite(self.function_tolerance):
            raise ValueError("function_tolerance must be finite and >= 0")
        if self.pcg_tolerance <= 0.0 or not np.isfinite(self.pcg_tolerance):
            raise ValueError("pcg_tolerance must be finite and > 0")
        if self.pcg_max_iterations < 1:
            raise ValueError("pcg_max_iterations must be >= 1")
        if self.pcg_check_interval < 1:
            raise ValueError("pcg_check_interval must be >= 1")
        if self.initial_lambda <= 0.0 or not np.isfinite(self.initial_lambda):
            raise ValueError("initial_lambda must be finite and > 0")
        if self.anchor_weight < 0.0 or not np.isfinite(self.anchor_weight):
            raise ValueError("anchor_weight must be finite and >= 0")
        if self.diag_floor <= 0.0 or not np.isfinite(self.diag_floor):
            raise ValueError("diag_floor must be finite and > 0")
        if self.depth_weight <= 0.0 or not np.isfinite(self.depth_weight):
            raise ValueError("depth_weight must be finite and > 0")
        if self.min_depth <= 0.0 or not np.isfinite(self.min_depth):
            raise ValueError("min_depth must be finite and > 0")
        if self.step_tolerance < 0.0 or not np.isfinite(self.step_tolerance):
            raise ValueError("step_tolerance must be finite and >= 0")


@dataclass(frozen=True)
class BundleAdjustmentNormalization:
    """Scene-coordinate and focal-length normalization factors for float32 conditioning."""

    scene_center: np.ndarray
    scene_scale: float
    focal_scale: float


@dataclass
class BundleAdjustmentResult:
    """Optimized extrinsics, 3D points, COLMAP intrinsics, and solver diagnostics."""

    cam_rotations: np.ndarray
    cam_quats: np.ndarray
    cam_translations: np.ndarray
    cam_centers: np.ndarray
    world2cam: np.ndarray
    pt_positions: np.ndarray
    camera_params: np.ndarray | list[np.ndarray]
    initial_cost: float
    final_cost: float
    iterations: int
    accepted_steps: int
    pcg_iterations: int
    converged: bool
    termination_reason: str = "converged"
    had_pcg_breakdown: bool = False
    num_components: int = 1
    num_cheiral_obs: int = 0
    num_behind_obs: int = 0
    pcg_dispatched_iterations: int = 0


def quat_wxyz_to_rotmat(quats: np.ndarray) -> np.ndarray:
    """Convert (..., 4) unit quaternions (w, x, y, z) to (..., 3, 3) rotation matrices."""
    q = _require_finite_array(quats, "quats", np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quats must have last dimension 4, got {q.shape}")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("quats contain zero-norm quaternion")
    q = q / norms
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def rotmat_to_quat_wxyz(rotations: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) SO(3) rotation matrices to canonical (w >= 0) unit quaternions (w, x, y, z)."""
    rot = _require_finite_array(rotations, "cam_rotations", np.float64)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3):
        raise ValueError(f"cam_rotations must have shape (N, 3, 3), got {rot.shape}")
    _validate_rotations_so3(rot)

    n = rot.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    for idx in range(n):
        r = rot[idx]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = 2.0 * np.sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (r[2, 1] - r[1, 2]) / s
            qy = (r[0, 2] - r[2, 0]) / s
            qz = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            qw = (r[2, 1] - r[1, 2]) / s
            qx = 0.25 * s
            qy = (r[1, 0] + r[0, 1]) / s
            qz = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            qw = (r[0, 2] - r[2, 0]) / s
            qx = (r[1, 0] + r[0, 1]) / s
            qy = 0.25 * s
            qz = (r[2, 1] + r[1, 2]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            qw = (r[1, 0] - r[0, 1]) / s
            qx = (r[0, 2] + r[2, 0]) / s
            qy = (r[2, 1] + r[1, 2]) / s
            qz = 0.25 * s
        qi = np.array([qw, qx, qy, qz], dtype=np.float64)
        qi /= np.linalg.norm(qi)
        if qi[0] < 0.0:
            qi = -qi
        q[idx] = qi
    return q


def se3_exp_left_update_np(
    quat_wxyz: np.ndarray,
    trans: np.ndarray,
    delta_xi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Left-perturbed SE(3) exponential update matching Slang se3ExpLeftUpdate."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    t = np.asarray(trans, dtype=np.float64)
    drho = np.asarray(delta_xi[:3], dtype=np.float64)
    dtheta = np.asarray(delta_xi[3:6], dtype=np.float64)

    theta_sq = float(np.dot(dtheta, dtheta))
    theta = float(np.sqrt(theta_sq))
    if theta < 1e-2:
        theta_4 = theta_sq * theta_sq
        half_sinc = 0.5 - theta_sq / 48.0 + theta_4 / 3840.0
        c_half = float(np.cos(0.5 * theta))
        a_coeff = 0.5 - theta_sq / 24.0 + theta_4 / 720.0
        b_coeff = (1.0 / 6.0) - theta_sq / 120.0 + theta_4 / 5040.0
    else:
        s_half = float(np.sin(0.5 * theta))
        half_sinc = s_half / theta
        c_half = float(np.cos(0.5 * theta))
        a_coeff = (2.0 * s_half * s_half) / theta_sq
        b_coeff = (theta - float(np.sin(theta))) / (theta_sq * theta)

    dq = np.array([c_half, *(dtheta * half_sinc)], dtype=np.float64)
    dq /= np.linalg.norm(dq)

    q_new = np.array(
        [
            dq[0] * q[0] - float(np.dot(dq[1:], q[1:])),
            *(dq[0] * q[1:] + q[0] * dq[1:] + np.cross(dq[1:], q[1:])),
        ],
        dtype=np.float64,
    )
    q_new /= np.linalg.norm(q_new)
    if q_new[0] < 0.0:
        q_new = -q_new

    d_rot = quat_wxyz_to_rotmat(dq[None, :])[0]
    w_cross_rho = np.cross(dtheta, drho)
    j_left_drho = drho + a_coeff * w_cross_rho + b_coeff * np.cross(dtheta, w_cross_rho)
    t_new = d_rot @ t + j_left_drho
    return q_new, t_new


def invert_sym6x6_ldlt(mat: np.ndarray, *, active_dof: int = 6) -> np.ndarray:
    """CPU reference mirroring Slang invertSym6x6Active truncated LDL^T symmetric inverter."""
    m = np.asarray(mat, dtype=np.float64)
    if m.shape != (6, 6):
        raise ValueError(f"expected (6, 6) matrix, got {m.shape}")
    if active_dof < 0 or active_dof > 6:
        raise ValueError(f"active_dof must be in [0, 6], got {active_dof}")
    if active_dof == 0:
        return np.zeros((6, 6), dtype=np.float64)

    m = 0.5 * (m + m.T)
    scale = float(np.max(np.abs(np.diag(m)[:active_dof])))
    if scale <= _SCALE_FLOOR or not np.isfinite(scale):
        return np.zeros((6, 6), dtype=np.float64)

    a = np.zeros((6, 6), dtype=np.float64)
    a[:active_dof, :active_dof] = m[:active_dof, :active_dof] / scale
    l_mat = np.eye(6, dtype=np.float64)
    d_vec = np.zeros(6, dtype=np.float64)
    inv_d = np.zeros(6, dtype=np.float64)

    for j in range(active_dof):
        dj = a[j, j] - float(np.sum((l_mat[j, :j] ** 2) * d_vec[:j]))
        if dj <= _LDL_PIVOT_REL_FLOOR or not np.isfinite(dj):
            d_vec[j] = 0.0
            inv_d[j] = 0.0
            l_mat[j + 1 :, j] = 0.0
        else:
            d_vec[j] = dj
            inv_d[j] = 1.0 / dj
            for i in range(j + 1, active_dof):
                s = a[i, j] - float(np.sum(l_mat[i, :j] * l_mat[j, :j] * d_vec[:j]))
                l_mat[i, j] = s / dj

    z_mat = np.eye(6, dtype=np.float64)
    for j in range(active_dof):
        for i in range(j + 1, active_dof):
            z_mat[i, j] = -float(np.sum(l_mat[i, j:i] * z_mat[j:i, j]))

    inv_a = (z_mat.T * inv_d[None, :]) @ z_mat
    out = np.zeros((6, 6), dtype=np.float64)
    out[:active_dof, :active_dof] = (
        0.5 * (inv_a[:active_dof, :active_dof] + inv_a[:active_dof, :active_dof].T) / scale
    )
    return out


def camera_fov_corner_radius_norm(
    model_id: int | CameraModelId,
    params: np.ndarray,
    *,
    image_size: tuple[float, float] | None = None,
    fallback_radius: float = 0.85,
) -> float:
    """Return normalized image-corner radius max sqrt(((x - cx)/fx)^2 + ((y - cy)/fy)^2)."""
    mid = CameraModelId(int(model_id))
    p = np.asarray(params, dtype=np.float64)
    if mid in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
        fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    else:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
    fx = max(fx, 1e-12)
    fy = max(fy, 1e-12)
    if image_size is not None:
        w_px, h_px = float(image_size[0]), float(image_size[1])
        if np.isfinite(w_px) and np.isfinite(h_px) and w_px > 0.0 and h_px > 0.0:
            dx = max(abs(cx), abs(w_px - cx))
            dy = max(abs(cy), abs(h_px - cy))
            return float(np.hypot(dx / fx, dy / fy))
    if np.isfinite(cx) and np.isfinite(cy) and (cx > 0.0 or cy > 0.0):
        return float(np.hypot(cx / fx, cy / fy))
    return float(fallback_radius)


def check_radial_distortion_injective(
    model_id: int | CameraModelId,
    params: np.ndarray,
    *,
    max_radius_norm: float | None = None,
    image_size: tuple[float, float] | None = None,
    min_derivative: float = 0.05,
) -> bool:
    """Check radial monotonicity and certify the full OPENCV distortion Jacobian.

    Checks ``dr_d/dr > min_derivative`` on ``[0, r_max]`` where ``r_max`` is ``max_radius_norm``
    if supplied, otherwise derived from ``image_size`` / principal-point corner FOV (or ``1.0``
    when neither is available).
    """
    mid = CameraModelId(int(model_id))
    if mid in (CameraModelId.SIMPLE_PINHOLE, CameraModelId.PINHOLE):
        return True
    p = np.asarray(params, dtype=np.float64)
    if mid == CameraModelId.SIMPLE_RADIAL:
        k1, k2 = float(p[3]), 0.0
    elif mid == CameraModelId.RADIAL:
        k1, k2 = float(p[3]), float(p[4])
    elif mid == CameraModelId.OPENCV:
        k1, k2 = float(p[4]), float(p[5])
    else:
        return False

    if max_radius_norm is not None:
        r_max = float(max(max_radius_norm, 0.0))
    elif image_size is not None:
        r_max = camera_fov_corner_radius_norm(mid, p, image_size=image_size)
    else:
        r_max = 1.0

    # Check dr_d/dr = 1 + 3*k1*x + 5*k2*x^2 > min_derivative over x = r^2 in [0, r_max^2].
    x_max = r_max * r_max
    candidates = [0.0, x_max]
    if abs(k2) > 1e-12:
        x_crit = -3.0 * k1 / (10.0 * k2)
        if 0.0 < x_crit < x_max:
            candidates.append(x_crit)
    for x in candidates:
        deriv = 1.0 + 3.0 * k1 * x + 5.0 * k2 * x * x
        if not np.isfinite(deriv) or deriv <= min_derivative:
            return False
    if mid == CameraModelId.OPENCV:
        # The full symmetric Jacobian is radial plus a tangential perturbation.
        # Its tangential spectral norm is bounded by 6*r*hypot(p1,p2).
        tangential = float(np.hypot(p[6], p[7]))
        radii = np.linspace(0.0, r_max, 65)
        for lo, hi in zip(radii[:-1], radii[1:]):
            for a, b in ((k1, k2), (3.0*k1, 5.0*k2)):
                xs = [lo*lo, hi*hi]
                if b != 0.0 and xs[0] < -a/(2.0*b) < xs[1]:
                    xs.append(-a/(2.0*b))
                lower = min(1.0 + a*x + b*x*x for x in xs) - 6.0*hi*tangential
                if not np.isfinite(lower) or lower <= min_derivative:
                    return False
    return True


def colmap_project_points(
    points_cam: np.ndarray,
    model_id: int | CameraModelId,
    params: np.ndarray,
) -> np.ndarray:
    """Project (N, 3) camera-frame 3D points (z > 0) to (N, 2) pixels using COLMAP model 0..4."""
    pts = np.asarray(points_cam, dtype=np.float64)
    p = np.asarray(params, dtype=np.float64)
    mid = CameraModelId(int(model_id))

    u = pts[..., 0] / pts[..., 2]
    v = pts[..., 1] / pts[..., 2]

    if mid == CameraModelId.SIMPLE_PINHOLE:
        fx, cx, cy = p[0], p[1], p[2]
        return np.stack([fx * u + cx, fx * v + cy], axis=-1)
    if mid == CameraModelId.PINHOLE:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.stack([fx * u + cx, fy * v + cy], axis=-1)
    if mid == CameraModelId.SIMPLE_RADIAL:
        f, cx, cy, k1 = p[0], p[1], p[2], p[3]
        fx, fy, k2, p1, p2 = f, f, 0.0, 0.0, 0.0
    elif mid == CameraModelId.RADIAL:
        f, cx, cy, k1, k2 = p[0], p[1], p[2], p[3], p[4]
        fx, fy, p1, p2 = f, f, 0.0, 0.0
    elif mid == CameraModelId.OPENCV:
        fx, fy, cx, cy, k1, k2, p1, p2 = p
    else:
        raise ValueError(f"unsupported CameraModelId {model_id}")

    r2 = u * u + v * v
    r4 = r2 * r2
    radial = 1.0 + k1 * r2 + k2 * r4
    uv2 = 2.0 * u * v
    u_d = u * radial + p1 * uv2 + p2 * (r2 + 2.0 * u * u)
    v_d = v * radial + p1 * (r2 + 2.0 * v * v) + p2 * uv2
    return np.stack([fx * u_d + cx, fy * v_d + cy], axis=-1)


def _parse_camera_models_and_params(
    camera_models: int | CameraModelId | Sequence[int | CameraModelId] | np.ndarray,
    camera_params: np.ndarray | Sequence[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], bool]:
    """Validate and canonicalize COLMAP camera models and parameter vectors."""
    input_is_ndarray = isinstance(camera_params, np.ndarray)
    if input_is_ndarray:
        arr = _require_finite_array(camera_params, "camera_params", np.float64)
        if arr.ndim == 1:
            param_list = [arr.copy()]
        elif arr.ndim == 2:
            param_list = [arr[i].copy() for i in range(arr.shape[0])]
        else:
            raise ValueError(f"camera_params ndarray must be 1D or 2D, got {arr.shape}")
    else:
        if len(camera_params) == 0:
            raise ValueError("camera_params must not be empty")
        param_list = [
            _require_finite_array(p, f"camera_params[{i}]", np.float64).reshape(-1).copy()
            for i, p in enumerate(camera_params)
        ]

    num_intr = len(param_list)
    if isinstance(camera_models, (int, np.integer, CameraModelId)):
        raw_models = np.full(num_intr, int(camera_models), dtype=np.int64)
    else:
        raw_models = np.asarray(camera_models)
        if raw_models.shape != (num_intr,):
            raise ValueError(
                f"camera_models shape {raw_models.shape} does not match {num_intr} camera(s)"
            )
        if not np.issubdtype(raw_models.dtype, np.integer):
            raise ValueError(f"camera_models must be integer IDs, got {raw_models.dtype}")
        raw_models = raw_models.astype(np.int64)

    model_ids = np.empty(num_intr, dtype=np.uint32)
    for c in range(num_intr):
        mid_int = int(raw_models[c])
        if mid_int not in (0, 1, 2, 3, 4):
            raise ValueError(f"unsupported CameraModelId {mid_int}; expected 0..4")
        mid = CameraModelId(mid_int)
        expected_len = CAMERA_MODEL_PARAM_COUNTS[mid]
        p = param_list[c]
        if p.shape != (expected_len,):
            raise ValueError(
                f"camera_params[{c}] for {mid.name} expected length {expected_len}, got {p.shape}"
            )
        focals = p[:2] if mid in (CameraModelId.PINHOLE, CameraModelId.OPENCV) else p[:1]
        if np.any(focals <= 0.0):
            raise ValueError(f"camera_params[{c}] focal lengths must be strictly positive")
        model_ids[c] = np.uint32(mid_int)

    return model_ids, param_list, (input_is_ndarray and np.asarray(camera_params).ndim == 2)


def _pack_canonical_intrinsics(
    model_ids: np.ndarray,
    param_list: list[np.ndarray],
    focal_scale: float,
    *,
    dtype=np.float32,
) -> np.ndarray:
    """Pack COLMAP parameter vectors into canonical CameraIntrinsics array (N_intr, 8)."""
    inv_f = 1.0 / focal_scale
    n = len(param_list)
    packed = np.zeros((n, 8), dtype=dtype)
    for c in range(n):
        mid = CameraModelId(int(model_ids[c]))
        p = param_list[c]
        if mid == CameraModelId.SIMPLE_PINHOLE:
            f0, f1, cx, cy, k1, k2, p1, p2 = p[0], p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0
        elif mid == CameraModelId.PINHOLE:
            f0, f1, cx, cy, k1, k2, p1, p2 = p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0
        elif mid == CameraModelId.SIMPLE_RADIAL:
            f0, f1, cx, cy, k1, k2, p1, p2 = p[0], p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0
        elif mid == CameraModelId.RADIAL:
            f0, f1, cx, cy, k1, k2, p1, p2 = p[0], p[0], p[1], p[2], p[3], p[4], 0.0, 0.0
        else:
            f0, f1, cx, cy, k1, k2, p1, p2 = p
        packed[c] = (
            f0 * inv_f,
            f1 * inv_f,
            k1,
            k2,
            p1,
            p2,
            cx * inv_f,
            cy * inv_f,
        )
    return packed


def _unpack_canonical_intrinsics(
    buf: spy.NDBuffer,
    model_ids: np.ndarray,
    orig_param_list: list[np.ndarray],
    focal_scale: float,
    optimize_intrinsics: bool,
) -> list[np.ndarray]:
    """Unpack GPU CameraIntrinsics back into COLMAP parameter vectors, keeping (cx, cy) exact."""
    if not optimize_intrinsics:
        return [p.copy() for p in orig_param_list]

    n = len(orig_param_list)
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)[: n * 8].reshape(n, 8)
    out: list[np.ndarray] = []
    for c in range(n):
        mid = CameraModelId(int(model_ids[c]))
        orig = orig_param_list[c]
        r = raw[c].astype(np.float64)
        f0 = r[0] * focal_scale
        f1 = r[1] * focal_scale
        k1, k2, p1, p2 = r[2], r[3], r[4], r[5]
        if mid == CameraModelId.SIMPLE_PINHOLE:
            out.append(np.array([f0, orig[1], orig[2]], dtype=np.float64))
        elif mid == CameraModelId.PINHOLE:
            out.append(np.array([f0, f1, orig[2], orig[3]], dtype=np.float64))
        elif mid == CameraModelId.SIMPLE_RADIAL:
            out.append(np.array([f0, orig[1], orig[2], k1], dtype=np.float64))
        elif mid == CameraModelId.RADIAL:
            out.append(np.array([f0, orig[1], orig[2], k1, k2], dtype=np.float64))
        else:
            out.append(
                np.array([f0, f1, orig[2], orig[3], k1, k2, p1, p2], dtype=np.float64)
            )
    return out


def normalize_ba_problem(
    cam_rotations: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    model_ids: np.ndarray,
    param_list: list[np.ndarray],
    points_2d: np.ndarray,
    *,
    inv_depths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, BundleAdjustmentNormalization]:
    """Normalize 3D scene geometry by median radius and 2D pixels/focals by median focal length."""
    cam_centers = -np.einsum("nji,nj->ni", cam_rotations, cam_translations)
    all_pos = np.concatenate([cam_centers, pt_positions], axis=0)
    scene_center = np.median(all_pos, axis=0)
    radii = np.linalg.norm(all_pos - scene_center[None, :], axis=1)
    med_rad = float(np.median(radii))
    if med_rad > 1e-6:
        scene_scale = med_rad
    else:
        rms_rad = float(np.sqrt(np.mean(radii * radii)))
        scene_scale = rms_rad if rms_rad > 1e-6 else 1.0

    focals: list[float] = []
    for c, p in enumerate(param_list):
        mid = CameraModelId(int(model_ids[c]))
        if mid in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            focals.extend([float(p[0]), float(p[1])])
        else:
            focals.append(float(p[0]))
    focal_scale = float(np.median(focals))
    if focal_scale <= 1e-6:
        focal_scale = 1.0

    norm_pts = (pt_positions - scene_center[None, :]) / scene_scale
    norm_trans = (np.einsum("nij,j->ni", cam_rotations, scene_center) + cam_translations) / scene_scale
    norm_points_2d = points_2d / focal_scale
    norm_inv_depths = None if inv_depths is None else (inv_depths * scene_scale)

    norm = BundleAdjustmentNormalization(
        scene_center=scene_center,
        scene_scale=scene_scale,
        focal_scale=focal_scale,
    )
    return norm_trans, norm_pts, norm_points_2d, norm_inv_depths, norm


def denormalize_ba_solution(
    opt_rotations: np.ndarray,
    norm_translations: np.ndarray,
    norm_pt_positions: np.ndarray,
    norm: BundleAdjustmentNormalization,
) -> tuple[np.ndarray, np.ndarray]:
    """Restore world-space translations t_i and 3D point positions X_p."""
    scale = norm.scene_scale
    center = norm.scene_center
    pt_positions = norm_pt_positions * scale + center[None, :]
    cam_translations = norm_translations * scale - np.einsum("nij,j->ni", opt_rotations, center)
    return cam_translations, pt_positions


def build_intrinsics_view_csr(num_intrinsics: int, view_intr_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR mapping each shared camera c in [0, num_intrinsics) to its view indices."""
    counts = np.bincount(view_intr_indices, minlength=num_intrinsics).astype(np.uint32)
    offsets = np.empty(num_intrinsics + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.uint32, out=offsets[1:])
    indices = np.argsort(view_intr_indices, kind="stable").astype(np.uint32)
    return offsets, indices


def make_ba_shader_params(
    *,
    num_views: int,
    num_intrinsics: int,
    num_points: int,
    num_observations: int,
    anchor_view: int,
    anchor_q: np.ndarray,
    anchor_t: np.ndarray,
    config: BundleAdjustmentConfig,
    norm: BundleAdjustmentNormalization,
    lambda_val: float,
) -> dict:
    """Build uniform BundleAdjustParams dictionary for kernel dispatch."""
    num_cam_blocks = num_views + (num_intrinsics if config.optimize_intrinsics else 0)
    return {
        "anchor_q": spy.float4(
            float(anchor_q[0]), float(anchor_q[1]), float(anchor_q[2]), float(anchor_q[3])
        ),
        "anchor_t": spy.float4(
            float(anchor_t[0]), float(anchor_t[1]), float(anchor_t[2]), 0.0
        ),
        "num_views": int(num_views),
        "num_intrinsics": int(num_intrinsics),
        "num_points": int(num_points),
        "num_observations": int(num_observations),
        "anchor_view": int(anchor_view),
        "optimize_intrinsics": int(bool(config.optimize_intrinsics)),
        "use_depths": int(bool(config.use_depths)),
        "num_cam_blocks": int(num_cam_blocks),
        "huber_delta_norm": float(config.huber_delta / norm.focal_scale),
        "lambda_val": float(lambda_val),
        "anchor_weight": float(config.anchor_weight),
        "diag_floor": float(config.diag_floor),
        "depth_weight_norm": float(config.depth_weight / (norm.focal_scale * norm.scene_scale)),
        "min_depth_norm": float(config.min_depth / norm.scene_scale),
        "pad0": 0.0,
        "pad1": 0.0,
    }


class BundleAdjuster(ComputePass):
    """Single-camera Bundle Adjustment compute pass on SlangPy."""

    KERNELS = {
        "evaluate_cost_blocks": ("sfm/bundle_adjustment.slang", "baEvaluateCostBlocks"),
        "reduce_cost_blocks": ("sfm/bundle_adjustment.slang", "baReduceCostBlocks"),
        "linearize_obs": ("sfm/bundle_adjustment.slang", "baLinearizeObservations"),
        "assemble_points": ("sfm/bundle_adjustment.slang", "baAssemblePoints"),
        "assemble_views": ("sfm/bundle_adjustment.slang", "baAssembleViews"),
        "assemble_intrinsics": ("sfm/bundle_adjustment.slang", "baAssembleIntrinsics"),
        "finish_init_precond": ("sfm/bundle_adjustment.slang", "baFinishInitPrecond"),
        "pcg_scatter_wtp": ("sfm/bundle_adjustment.slang", "baPcgScatterPointWtP"),
        "pcg_gather_view_sp": ("sfm/bundle_adjustment.slang", "baPcgGatherViewSp"),
        "pcg_gather_intr_sp": ("sfm/bundle_adjustment.slang", "baPcgGatherIntrinsicsSp"),
        "pcg_dot_blocks": ("sfm/bundle_adjustment.slang", "baPcgDotBlocks"),
        "pcg_reduce_scalar": ("sfm/bundle_adjustment.slang", "baPcgReduceScalar"),
        "pcg_dot_and_reduce_single": ("sfm/bundle_adjustment.slang", "baPcgDotAndReduceSingle"),
        "pcg_update_dx_rz": ("sfm/bundle_adjustment.slang", "baPcgUpdateDxRZ"),
        "pcg_update_dxr_stage1": ("sfm/bundle_adjustment.slang", "baPcgUpdateDxRPoseStage1"),
        "pcg_update_precond_intr_stage2": ("sfm/bundle_adjustment.slang", "baPcgUpdatePrecondIntrStage2"),
        "pcg_update_precond_pose_stage3": ("sfm/bundle_adjustment.slang", "baPcgUpdatePrecondPoseStage3"),
        "pcg_update_p": ("sfm/bundle_adjustment.slang", "baPcgUpdateP"),
        "apply_camera_steps": ("sfm/bundle_adjustment.slang", "baApplyCameraSteps"),
        "recover_points": ("sfm/bundle_adjustment.slang", "baRecoverPoints"),
        "evaluate_trial_blocks": ("sfm/bundle_adjustment.slang", "baEvaluateTrialBlocks"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        config: BundleAdjustmentConfig | None = None,
    ) -> None:
        super().__init__(commands, kernels)
        self._kernels_lib = kernels
        self.config = config if config is not None else BundleAdjustmentConfig()

    @classmethod
    def create(
        cls,
        device: spy.Device,
        config: BundleAdjustmentConfig | None = None,
        *,
        gpu_lock: contextlib.AbstractContextManager | None = None,
    ) -> BundleAdjuster:
        """Create a standalone BundleAdjuster bound to ``device``."""
        runtime = GpuRuntime(device, gpu_lock=gpu_lock)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device)
        return cls(commands, kernels, config=config)

    def record_evaluate_cost(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        obs_blocks: int,
    ) -> None:
        """Record deterministic Huber + anchor cost evaluation for the active iterate."""
        self._dispatch(
            self._k.evaluate_cost_blocks,
            "ba_eval_cost_blocks",
            thread_count=[obs_blocks * 256, 1, 1],
            pose_q=buffers.pose_q.storage,
            pose_t=buffers.pose_t.storage,
            cam_intrinsics=buffers.cam_intrinsics.storage,
            pt_positions=buffers.pt_positions.storage,
            obs_2d_depth=buffers.obs_2d_depth.storage,
            obs_meta=buffers.obs_meta.storage,
            cost_partials=buffers.cost_partials.storage,
            params=params,
            num_blocks=obs_blocks,
        )
        self._dispatch(
            self._k.reduce_cost_blocks,
            "ba_reduce_cost_blocks",
            thread_count=[256, 1, 1],
            cost_partials=buffers.cost_partials.storage,
            eval_pose_q=buffers.pose_q.storage,
            eval_pose_t=buffers.pose_t.storage,
            cur_pose_q=buffers.pose_q.storage,
            cur_pose_t=buffers.pose_t.storage,
            pcg_dx=buffers.pcg_dx.storage,
            extra_anchor_q=buffers.extra_anchor_q.storage,
            extra_anchor_t=buffers.extra_anchor_t.storage,
            cost_out=buffers.cost_out.storage,
            params=params,
            num_blocks=obs_blocks,
            include_pred=0,
        )

    def record_linearize_and_assemble(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        dot_reduce_blocks: int,
        tol_sq: float,
        *,
        linearize: bool = True,
    ) -> None:
        """Record Schur assembly and PCG init, optionally refreshing observation Jacobians."""
        if linearize:
            self._dispatch(
                self._k.linearize_obs,
                "ba_linearize_obs",
                thread_count=linear_thread_count_256(buffers.num_observations),
                pose_q=buffers.pose_q.storage,
                pose_t=buffers.pose_t.storage,
                cam_intrinsics=buffers.cam_intrinsics.storage,
                pt_positions=buffers.pt_positions.storage,
                obs_2d_depth=buffers.obs_2d_depth.storage,
                obs_meta=buffers.obs_meta.storage,
                obs_res_weight=buffers.obs_res_weight.storage,
                obs_j_pose=buffers.obs_j_pose.storage,
                obs_j_pt=buffers.obs_j_pt.storage,
                obs_j_intr=buffers.obs_j_intr.storage,
                params=params,
            )
        self._dispatch(
            self._k.assemble_points,
            "ba_assemble_points",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pt_b=buffers.pt_b.storage,
            pt_V_inv_b=buffers.pt_V_inv_b.storage,
            params=params,
        )
        self._dispatch(
            self._k.assemble_views,
            "ba_assemble_views",
            thread_count=workgroup_thread_count_256(buffers.num_views),
            view_offsets=buffers.view_offsets.storage,
            view_obs_indices=buffers.view_obs_indices.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pose=buffers.obs_j_pose.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            obs_j_intr=buffers.obs_j_intr.storage,
            pt_V_inv_b=buffers.pt_V_inv_b.storage,
            pose_q=buffers.pose_q.storage,
            pose_t=buffers.pose_t.storage,
            extra_anchor_q=buffers.extra_anchor_q.storage,
            extra_anchor_t=buffers.extra_anchor_t.storage,
            view_U=buffers.view_U.storage,
            block_U_inv=buffers.block_U_inv.storage,
            block_b_schur=buffers.block_b_schur.storage,
            view_C_pose_intr=buffers.view_C_pose_intr.storage,
            view_U_intr_part=buffers.view_U_intr_part.storage,
            view_b_intr_part=buffers.view_b_intr_part.storage,
            view_C_t_U_inv_C=buffers.view_C_t_U_inv_C.storage,
            view_q_intr_part=buffers.view_q_intr_part.storage,
            pcg_dx=buffers.pcg_dx.storage,
            pcg_r=buffers.pcg_r.storage,
            pcg_z=buffers.pcg_z.storage,
            pcg_p=buffers.pcg_p.storage,
            params=params,
        )
        if buffers.optimize_intrinsics:
            self._dispatch(
                self._k.assemble_intrinsics,
                "ba_assemble_intrinsics",
                thread_count=linear_thread_count_256(buffers.num_intrinsics),
                intr_view_offsets=buffers.intr_view_offsets.storage,
                intr_view_indices=buffers.intr_view_indices.storage,
                intr_model_ids=buffers.intr_model_ids.storage,
                view_U_intr_part=buffers.view_U_intr_part.storage,
                view_b_intr_part=buffers.view_b_intr_part.storage,
                view_C_t_U_inv_C=buffers.view_C_t_U_inv_C.storage,
                view_q_intr_part=buffers.view_q_intr_part.storage,
                intr_U=buffers.intr_U.storage,
                block_U_inv=buffers.block_U_inv.storage,
                intr_S_inv=buffers.intr_S_inv.storage,
                intr_schur_coupled=buffers.intr_schur_coupled.storage,
                block_b_schur=buffers.block_b_schur.storage,
                pcg_dx=buffers.pcg_dx.storage,
                pcg_r=buffers.pcg_r.storage,
                pcg_z=buffers.pcg_z.storage,
                pcg_p=buffers.pcg_p.storage,
                params=params,
            )
            self._dispatch(
                self._k.finish_init_precond,
                "ba_finish_init_precond",
                thread_count=linear_thread_count_256(buffers.num_views),
                view_intr_indices=buffers.view_intr_indices.storage,
                intr_schur_coupled=buffers.intr_schur_coupled.storage,
                block_U_inv=buffers.block_U_inv.storage,
                view_C_pose_intr=buffers.view_C_pose_intr.storage,
                pcg_z=buffers.pcg_z.storage,
                pcg_p=buffers.pcg_p.storage,
                params=params,
            )
        self._record_pcg_dot_and_scalar(
            buffers,
            buffers.pcg_r,
            buffers.pcg_z,
            dot_reduce_blocks,
            tol_sq,
            mode=0,
            tag_prefix="ba_pcg_init_rz",
        )

    def _record_pcg_dot_and_scalar(
        self,
        buffers: BundleAdjustmentBuffers,
        vec_a: spy.NDBuffer,
        vec_b: spy.NDBuffer,
        dot_reduce_blocks: int,
        tol_sq: float,
        *,
        mode: int,
        tag_prefix: str,
    ) -> None:
        """Record dot(vec_a, vec_b) and GPU PCG scalar update, fused for <= 1024 blocks."""
        work_tol_sq = -1.0 if mode == 0 else tol_sq
        if buffers.num_cam_blocks <= 1024:
            self._dispatch(
                self._k.pcg_dot_and_reduce_single,
                f"{tag_prefix}_single",
                thread_count=[256, 1, 1],
                vec_a=vec_a.storage,
                vec_b=vec_b.storage,
                dot_partials=buffers.dot_partials.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                tol_sq=work_tol_sq,
                num_cam_blocks=buffers.num_cam_blocks,
                mode=mode,
            )
            return
        self._dispatch(
            self._k.pcg_dot_blocks,
            f"{tag_prefix}_blocks",
            thread_count=[dot_reduce_blocks * 256, 1, 1],
            vec_a=vec_a.storage,
            vec_b=vec_b.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=work_tol_sq,
            dot_partials=buffers.dot_partials.storage,
            num_cam_blocks=buffers.num_cam_blocks,
            num_reduce_blocks=dot_reduce_blocks,
        )
        self._dispatch(
            self._k.pcg_reduce_scalar,
            f"{tag_prefix}_reduce",
            thread_count=[256, 1, 1],
            dot_partials=buffers.dot_partials.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            num_reduce_blocks=dot_reduce_blocks,
            mode=mode,
            tol_sq=tol_sq,
        )

    def record_apply_schur_operator(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        *,
        tol_sq: float = -1.0,
    ) -> None:
        """Record matrix-free multiplication pcg_q = S * pcg_p over poses (+ optional intrinsics)."""
        self._dispatch(
            self._k.pcg_scatter_wtp,
            "ba_pcg_scatter_wtp",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pose=buffers.obs_j_pose.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            obs_j_intr=buffers.obs_j_intr.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            pcg_p=buffers.pcg_p.storage,
            pt_temp=buffers.pt_temp.storage,
            params=params,
        )
        self._dispatch(
            self._k.pcg_gather_view_sp,
            "ba_pcg_gather_view_sp",
            thread_count=workgroup_thread_count_256(buffers.num_views),
            view_offsets=buffers.view_offsets.storage,
            view_obs_indices=buffers.view_obs_indices.storage,
            view_intr_indices=buffers.view_intr_indices.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pose=buffers.obs_j_pose.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            obs_j_intr=buffers.obs_j_intr.storage,
            view_U=buffers.view_U.storage,
            view_C_pose_intr=buffers.view_C_pose_intr.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            pcg_p=buffers.pcg_p.storage,
            pt_temp=buffers.pt_temp.storage,
            pcg_q=buffers.pcg_q.storage,
            view_q_intr_part=buffers.view_q_intr_part.storage,
            params=params,
        )
        if buffers.optimize_intrinsics:
            self._dispatch(
                self._k.pcg_gather_intr_sp,
                "ba_pcg_gather_intr_sp",
                thread_count=linear_thread_count_256(buffers.num_intrinsics),
                intr_view_offsets=buffers.intr_view_offsets.storage,
                intr_view_indices=buffers.intr_view_indices.storage,
                intr_U=buffers.intr_U.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                tol_sq=tol_sq,
                pcg_p=buffers.pcg_p.storage,
                view_q_intr_part=buffers.view_q_intr_part.storage,
                pcg_q=buffers.pcg_q.storage,
                params=params,
            )

    def record_pcg_step(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        dot_reduce_blocks: int,
        tol_sq: float,
    ) -> None:
        """Record one matrix-free Block-Jacobi PCG iteration."""
        block_threads = linear_thread_count_256(buffers.num_cam_blocks)
        self.record_apply_schur_operator(buffers, params, tol_sq=tol_sq)
        self._record_pcg_dot_and_scalar(
            buffers,
            buffers.pcg_p,
            buffers.pcg_q,
            dot_reduce_blocks,
            tol_sq,
            mode=1,
            tag_prefix="ba_pcg_pq",
        )
        if buffers.optimize_intrinsics:
            self._dispatch(
                self._k.pcg_update_dxr_stage1,
                "ba_pcg_update_dxr_stage1",
                thread_count=block_threads,
                view_intr_indices=buffers.view_intr_indices.storage,
                intr_schur_coupled=buffers.intr_schur_coupled.storage,
                block_U_inv=buffers.block_U_inv.storage,
                view_C_pose_intr=buffers.view_C_pose_intr.storage,
                pcg_p=buffers.pcg_p.storage,
                pcg_q=buffers.pcg_q.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                pcg_dx=buffers.pcg_dx.storage,
                pcg_r=buffers.pcg_r.storage,
                pcg_z=buffers.pcg_z.storage,
                view_q_intr_part=buffers.view_q_intr_part.storage,
                params=params,
            )
            self._dispatch(
                self._k.pcg_update_precond_intr_stage2,
                "ba_pcg_update_precond_intr_stage2",
                thread_count=linear_thread_count_256(buffers.num_intrinsics),
                intr_view_offsets=buffers.intr_view_offsets.storage,
                intr_view_indices=buffers.intr_view_indices.storage,
                intr_schur_coupled=buffers.intr_schur_coupled.storage,
                intr_S_inv=buffers.intr_S_inv.storage,
                pcg_r=buffers.pcg_r.storage,
                view_q_intr_part=buffers.view_q_intr_part.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                pcg_z=buffers.pcg_z.storage,
                params=params,
            )
            self._dispatch(
                self._k.pcg_update_precond_pose_stage3,
                "ba_pcg_update_precond_pose_stage3",
                thread_count=linear_thread_count_256(buffers.num_views),
                view_intr_indices=buffers.view_intr_indices.storage,
                intr_schur_coupled=buffers.intr_schur_coupled.storage,
                block_U_inv=buffers.block_U_inv.storage,
                view_C_pose_intr=buffers.view_C_pose_intr.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                pcg_z=buffers.pcg_z.storage,
                params=params,
            )
        else:
            self._dispatch(
                self._k.pcg_update_dx_rz,
                "ba_pcg_update_dxrz",
                thread_count=block_threads,
                block_U_inv=buffers.block_U_inv.storage,
                pcg_p=buffers.pcg_p.storage,
                pcg_q=buffers.pcg_q.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                pcg_dx=buffers.pcg_dx.storage,
                pcg_r=buffers.pcg_r.storage,
                pcg_z=buffers.pcg_z.storage,
                num_cam_blocks=buffers.num_cam_blocks,
            )
        self._record_pcg_dot_and_scalar(
            buffers,
            buffers.pcg_r,
            buffers.pcg_z,
            dot_reduce_blocks,
            tol_sq,
            mode=2,
            tag_prefix="ba_pcg_rz",
        )
        self._dispatch(
            self._k.pcg_update_p,
            "ba_pcg_update_p",
            thread_count=block_threads,
            pcg_z=buffers.pcg_z.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            pcg_p=buffers.pcg_p.storage,
            num_cam_blocks=buffers.num_cam_blocks,
            tol_sq=tol_sq,
        )

    def record_recover_and_evaluate_trial(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        obs_blocks: int,
    ) -> None:
        """Record SE(3) + intrinsics + point back-substitution and trial objective evaluation."""
        cam_apply_count = max(buffers.num_views, buffers.num_intrinsics)
        self._dispatch(
            self._k.apply_camera_steps,
            "ba_apply_camera_steps",
            thread_count=linear_thread_count_256(cam_apply_count),
            pose_q=buffers.pose_q.storage,
            pose_t=buffers.pose_t.storage,
            cam_intrinsics=buffers.cam_intrinsics.storage,
            intr_model_ids=buffers.intr_model_ids.storage,
            pcg_dx=buffers.pcg_dx.storage,
            trial_pose_q=buffers.trial_pose_q.storage,
            trial_pose_t=buffers.trial_pose_t.storage,
            trial_cam_intrinsics=buffers.trial_cam_intrinsics.storage,
            applied_intr_dx=buffers.applied_intr_dx.storage,
            params=params,
        )
        self._dispatch(
            self._k.recover_points,
            "ba_recover_points",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pose=buffers.obs_j_pose.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            obs_j_intr=buffers.obs_j_intr.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pt_b=buffers.pt_b.storage,
            pcg_dx=buffers.pcg_dx.storage,
            applied_intr_dx=buffers.applied_intr_dx.storage,
            pt_positions=buffers.pt_positions.storage,
            pt_dx=buffers.pt_dx.storage,
            trial_pt_positions=buffers.trial_pt_positions.storage,
            params=params,
        )
        self._dispatch(
            self._k.evaluate_trial_blocks,
            "ba_evaluate_trial_blocks",
            thread_count=[obs_blocks * 256, 1, 1],
            trial_pose_q=buffers.trial_pose_q.storage,
            trial_pose_t=buffers.trial_pose_t.storage,
            trial_cam_intrinsics=buffers.trial_cam_intrinsics.storage,
            trial_pt_positions=buffers.trial_pt_positions.storage,
            obs_2d_depth=buffers.obs_2d_depth.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_res_weight=buffers.obs_res_weight.storage,
            obs_j_pose=buffers.obs_j_pose.storage,
            obs_j_pt=buffers.obs_j_pt.storage,
            obs_j_intr=buffers.obs_j_intr.storage,
            pcg_dx=buffers.pcg_dx.storage,
            applied_intr_dx=buffers.applied_intr_dx.storage,
            pt_dx=buffers.pt_dx.storage,
            cost_partials=buffers.cost_partials.storage,
            params=params,
            num_blocks=obs_blocks,
        )
        self._dispatch(
            self._k.reduce_cost_blocks,
            "ba_reduce_trial_cost",
            thread_count=[256, 1, 1],
            cost_partials=buffers.cost_partials.storage,
            eval_pose_q=buffers.trial_pose_q.storage,
            eval_pose_t=buffers.trial_pose_t.storage,
            cur_pose_q=buffers.pose_q.storage,
            cur_pose_t=buffers.pose_t.storage,
            pcg_dx=buffers.pcg_dx.storage,
            extra_anchor_q=buffers.extra_anchor_q.storage,
            extra_anchor_t=buffers.extra_anchor_t.storage,
            cost_out=buffers.cost_out.storage,
            params=params,
            num_blocks=obs_blocks,
            include_pred=1,
        )

    def _submit_and_wait(self, label: str, fn) -> None:
        with self._commands.recording(label):
            fn()
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)

    def _read_cost_pair(self, buffers: BundleAdjustmentBuffers) -> tuple[float, float]:
        with self._commands.runtime.gpu_lock:
            vals = np.asarray(buffers.cost_out.to_numpy(), dtype=np.float32).ravel()
        return float(vals[0]), float(vals[1])

    def _read_pcg_rz(self, buffers: BundleAdjustmentBuffers) -> tuple[float, float]:
        rz, rz0, _, _ = self._read_pcg_state(buffers)
        return rz, rz0

    def _read_pcg_state(self, buffers: BundleAdjustmentBuffers) -> tuple[float, float, int, int]:
        with self._commands.runtime.gpu_lock:
            vals = np.asarray(buffers.pcg_scalars.to_numpy(), dtype=np.float32).ravel()
        status = int(round(float(vals[5]))) if np.isfinite(vals[5]) else 2
        return float(vals[0]), float(vals[1]), status, int(vals[6])

    def _run_pcg(
        self,
        buffers: BundleAdjustmentBuffers,
        params: dict,
        dot_reduce_blocks: int,
        tol_sq: float,
        cancel_event: Event | None,
        initial_state: tuple[float, float, int, int],
        *,
        initial_done: int = 0,
    ) -> tuple[int, int, int]:
        rz, rz0, status, steps = initial_state
        if status != 0:
            return steps, initial_done, status
        if rz0 <= 1e-30 or rz <= tol_sq * rz0:
            return steps, initial_done, 0

        cfg = self.config
        done = initial_done
        while done < cfg.pcg_max_iterations:
            check_cancelled(cancel_event)
            batch_iters = min(cfg.pcg_check_interval, cfg.pcg_max_iterations - done)

            def record_batch() -> None:
                with self._marker_group("ba_pcg_batch"):
                    for _ in range(batch_iters):
                        self.record_pcg_step(buffers, params, dot_reduce_blocks, tol_sq)

            self._submit_and_wait("ba_pcg", record_batch)
            done += batch_iters
            rz, rz0, status, steps = self._read_pcg_state(buffers)
            if not np.isfinite(rz):
                return steps, done, 2
            if status != 0 or rz <= 1e-30 or rz <= tol_sq * rz0:
                break
        return steps, done, status

    def solve(
        self,
        *,
        view_indices: np.ndarray,
        pt_indices: np.ndarray,
        points_2d: np.ndarray,
        init_pt_positions: np.ndarray,
        camera_models: int | CameraModelId | Sequence[int | CameraModelId] | np.ndarray,
        camera_params: np.ndarray | Sequence[np.ndarray],
        init_cam_rotations: np.ndarray | None = None,
        init_cam_quats: np.ndarray | None = None,
        init_cam_translations: np.ndarray | None = None,
        init_cam_centers: np.ndarray | None = None,
        camera_indices: np.ndarray | None = None,
        camera_image_sizes: Sequence[tuple[float, float]] | np.ndarray | None = None,
        obs_depths: np.ndarray | None = None,
        obs_inv_depths: np.ndarray | None = None,
        depth_valid: np.ndarray | None = None,
        cancel_event: Event | None = None,
    ) -> BundleAdjustmentResult:
        """Optimize view poses, 3D points, and optional shared COLMAP camera intrinsics."""
        check_cancelled(cancel_event)
        if (init_cam_rotations is None) == (init_cam_quats is None):
            raise ValueError("provide exactly one of init_cam_rotations or init_cam_quats")
        if (init_cam_translations is None) == (init_cam_centers is None):
            raise ValueError("provide exactly one of init_cam_translations or init_cam_centers")

        if init_cam_rotations is not None:
            quats_in = rotmat_to_quat_wxyz(init_cam_rotations)
            rots_in = quat_wxyz_to_rotmat(quats_in)
        else:
            q_raw = _require_finite_array(init_cam_quats, "init_cam_quats", np.float64)
            if q_raw.ndim != 2 or q_raw.shape[1] != 4 or q_raw.shape[0] < 1:
                raise ValueError(
                    f"init_cam_quats must have shape (N_v, 4) with N_v >= 1, got {q_raw.shape}"
                )
            rots_in = quat_wxyz_to_rotmat(q_raw)
            quats_in = rotmat_to_quat_wxyz(rots_in)

        num_views = int(quats_in.shape[0])
        if init_cam_translations is not None:
            trans_in = _require_finite_array(
                init_cam_translations, "init_cam_translations", np.float64
            )
            if trans_in.shape != (num_views, 3):
                raise ValueError(
                    f"init_cam_translations shape {trans_in.shape} != ({num_views}, 3)"
                )
        else:
            centers_in = _require_finite_array(init_cam_centers, "init_cam_centers", np.float64)
            if centers_in.shape != (num_views, 3):
                raise ValueError(f"init_cam_centers shape {centers_in.shape} != ({num_views}, 3)")
            trans_in = -np.einsum("nij,nj->ni", rots_in, centers_in)

        pts_in = _require_finite_array(init_pt_positions, "init_pt_positions", np.float64)
        if pts_in.ndim != 2 or pts_in.shape[1] != 3 or pts_in.shape[0] < 1:
            raise ValueError(
                f"init_pt_positions must have shape (N_p, 3) with N_p >= 1, got {pts_in.shape}"
            )
        num_points = int(pts_in.shape[0])

        model_ids, param_list, return_2d_params = _parse_camera_models_and_params(
            camera_models, camera_params
        )
        num_intrinsics = len(param_list)

        if camera_indices is None:
            if num_intrinsics == 1:
                view_intr = np.zeros(num_views, dtype=np.uint32)
            elif num_intrinsics == num_views:
                view_intr = np.arange(num_views, dtype=np.uint32)
            else:
                raise ValueError(
                    f"camera_indices is required when num_intrinsics ({num_intrinsics}) "
                    f"is neither 1 nor num_views ({num_views})"
                )
        else:
            view_intr = _validate_index_array(
                camera_indices, "camera_indices", num_intrinsics
            ).astype(np.uint32)
            if view_intr.shape != (num_views,):
                raise ValueError(f"camera_indices shape {view_intr.shape} != ({num_views},)")

        csr: ObservationCSR = build_observation_csr(num_views, num_points, view_indices, pt_indices)
        num_obs = csr.num_observations

        p2d = _require_finite_array(points_2d, "points_2d", np.float64)
        if p2d.shape != (num_obs, 2):
            raise ValueError(f"points_2d shape {p2d.shape} != ({num_obs}, 2)")

        image_sizes_arr: np.ndarray | None = None
        if camera_image_sizes is not None:
            raw_sizes = _require_finite_array(camera_image_sizes, "camera_image_sizes", np.float64)
            if raw_sizes.shape == (2,) and num_intrinsics == 1:
                raw_sizes = raw_sizes[None, :]
            if raw_sizes.shape != (num_intrinsics, 2):
                raise ValueError(
                    f"camera_image_sizes shape {raw_sizes.shape} != ({num_intrinsics}, 2)"
                )
            if np.any(raw_sizes <= 0.0):
                raise ValueError("camera_image_sizes must contain strictly positive (width, height)")
            image_sizes_arr = raw_sizes

        has_radial_cam = any(
            int(m) in (CameraModelId.SIMPLE_RADIAL, CameraModelId.RADIAL, CameraModelId.OPENCV)
            for m in model_ids
        )

        for c_idx, (mid, p) in enumerate(zip(model_ids, param_list)):
            size = None if image_sizes_arr is None else tuple(image_sizes_arr[c_idx])
            radius = camera_fov_corner_radius_norm(mid, p, image_size=size)
            if not check_radial_distortion_injective(mid, p, max_radius_norm=radius):
                raise ValueError(f"camera {c_idx} has non-injective distortion")

        cfg = self.config
        inv_depths_in, valid_depth_mask = _prepare_depth_inputs(
            cfg.use_depths, num_obs, obs_depths, obs_inv_depths, depth_valid
        )

        norm_trans, norm_pts, norm_p2d, norm_inv_depths, norm = normalize_ba_problem(
            rots_in,
            trans_in,
            pts_in,
            model_ids,
            param_list,
            p2d,
            inv_depths=inv_depths_in,
        )

        num_components, _, _, comp_anchors = find_observation_components(
            num_views, num_points, csr.cam_indices, csr.pt_indices
        )
        anchor_view = comp_anchors[0] if comp_anchors else csr.anchor_cam

        with self._commands.runtime.gpu_lock:
            buffers = allocate_bundle_adjustment_buffers(
                self._kernels_lib.device,
                num_views,
                num_intrinsics,
                num_points,
                num_obs,
                optimize_intrinsics=cfg.optimize_intrinsics,
                session=self._kernels_lib.session,
            )

        anchor_q = quats_in[anchor_view].copy()
        anchor_t = norm_trans[anchor_view].copy()

        obs_blocks = reduction_block_count(num_obs)
        dot_reduce_blocks = reduction_block_count(buffers.num_cam_blocks)
        tol_sq = float(cfg.pcg_tolerance * cfg.pcg_tolerance)

        lam = float(cfg.initial_lambda)
        nu = 2.0
        params = make_ba_shader_params(
            num_views=num_views,
            num_intrinsics=num_intrinsics,
            num_points=num_points,
            num_observations=num_obs,
            anchor_view=anchor_view,
            anchor_q=anchor_q,
            anchor_t=anchor_t,
            config=cfg,
            norm=norm,
            lambda_val=lam,
        )

        with self._commands.recording("ba_upload_and_initial_cost"):
            batch = self._commands.batch
            assert batch is not None
            _upload_ba_buffers(
                buffers,
                encoder=batch.encoder,
                csr=csr,
                view_intr_indices=view_intr,
                model_ids=model_ids,
                param_list=param_list,
                focal_scale=norm.focal_scale,
                quats=quats_in,
                norm_trans=norm_trans,
                norm_pts=norm_pts,
                norm_p2d=norm_p2d,
                norm_inv_depths=norm_inv_depths,
                valid_depth_mask=valid_depth_mask,
            )
            if len(comp_anchors) > 1:
                extra_flags = np.zeros(num_views, dtype=np.float32)
                for anc_idx in comp_anchors[1:]:
                    extra_flags[anc_idx] = 1.0
                batch.encoder.upload_buffer_data(
                    buffers.extra_anchor_q.storage, 0,
                    np.ascontiguousarray(quats_in, dtype=np.float32),
                )
                batch.encoder.upload_buffer_data(
                    buffers.extra_anchor_t.storage, 0,
                    pack_vec3_as_float4(norm_trans, extra_flags),
                )
            self.record_evaluate_cost(buffers, params, obs_blocks)
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        check_cancelled(cancel_event)
        initial_cost_norm, _ = self._read_cost_pair(buffers)
        current_cost_norm = initial_cost_norm

        iterations = 0
        accepted_steps = 0
        total_pcg_iters = 0
        total_dispatched_iters = 0
        consecutive_small = 0
        had_pcg_breakdown = False
        already_optimal = current_cost_norm <= _ZERO_COST_TOL
        converged = already_optimal
        termination_reason = "no_op_already_optimal" if already_optimal else "max_iters"
        linearize = True

        while iterations < cfg.max_iterations and not converged:
            check_cancelled(cancel_event)
            iterations += 1
            params["lambda_val"] = float(lam)
            if cfg.pcg_inexact_lm:
                rel_tol = max(cfg.pcg_tolerance, min(0.1, 0.25 / (1.0 + accepted_steps * accepted_steps)))
                iter_tol_sq = float(rel_tol * rel_tol)
            else:
                iter_tol_sq = tol_sq

            first_batch = min(8, cfg.pcg_check_interval, cfg.pcg_max_iterations)
            do_linearize = linearize

            def _assemble_and_first_pcg() -> None:
                self.record_linearize_and_assemble(
                    buffers, params, dot_reduce_blocks, iter_tol_sq, linearize=do_linearize,
                )
                with self._marker_group("ba_pcg_batch"):
                    for _ in range(first_batch):
                        self.record_pcg_step(buffers, params, dot_reduce_blocks, iter_tol_sq)

            self._submit_and_wait("ba_assemble_schur", _assemble_and_first_pcg)
            # A damping-only retry uses the same residuals and Jacobians.
            linearize = False
            pcg_state = self._read_pcg_state(buffers)
            _, rz0_init, init_status, _ = pcg_state
            if init_status == 2 or not np.isfinite(rz0_init):
                had_pcg_breakdown = True
                termination_reason = "nonfinite"
                break
            if init_status != 0 and pcg_state[3] == 0:
                had_pcg_breakdown = True
                termination_reason = "pcg_breakdown"
                break

            # A zero reduced camera gradient still permits a point update.
            pcg_iters, dispatched_iters, pcg_status = self._run_pcg(
                buffers, params, dot_reduce_blocks, iter_tol_sq, cancel_event, pcg_state,
                initial_done=first_batch,
            )
            total_pcg_iters += pcg_iters
            total_dispatched_iters += dispatched_iters
            if pcg_status != 0:
                had_pcg_breakdown = True
            if pcg_status == 2:
                termination_reason = "nonfinite"
                break

            self._submit_and_wait(
                "ba_trial_eval",
                lambda: self.record_recover_and_evaluate_trial(buffers, params, obs_blocks),
            )
            trial_cost_norm, pred_reduction = self._read_cost_pair(buffers)
            actual_reduction = current_cost_norm - trial_cost_norm
            if (
                pcg_status == 0 and rz0_init <= 1e-24
                and 0.0 <= pred_reduction <= _ZERO_COST_TOL
                and abs(actual_reduction) <= _ZERO_COST_TOL
            ):
                converged = True
                termination_reason = "converged" if accepted_steps else "no_op_already_optimal"
                break

            # Reject trial intrinsics steps that violate radial distortion monotonicity over
            # the camera's FOV-derived corner radius and observed points.
            trial_intr_ok = True
            if (
                cfg.optimize_intrinsics and has_radial_cam
                and np.isfinite(trial_cost_norm) and actual_reduction > 0.0
            ):
                with self._commands.runtime.gpu_lock:
                    cand_params = _unpack_canonical_intrinsics(
                        buffers.trial_cam_intrinsics,
                        model_ids,
                        param_list,
                        norm.focal_scale,
                        True,
                    )
                for c_idx in range(num_intrinsics):
                    mid_c = int(model_ids[c_idx])
                    p_c = cand_params[c_idx]
                    img_sz = (
                        (float(image_sizes_arr[c_idx, 0]), float(image_sizes_arr[c_idx, 1]))
                        if image_sizes_arr is not None else None
                    )
                    r_fov = camera_fov_corner_radius_norm(mid_c, p_c, image_size=img_sz)
                    if not check_radial_distortion_injective(mid_c, p_c, max_radius_norm=r_fov):
                        trial_intr_ok = False
                        break

            if np.isfinite([trial_cost_norm, current_cost_norm, pred_reduction]).all() and actual_reduction > 0.0 and trial_intr_ok:
                prev_cost = current_cost_norm
                buffers.swap_trial()
                linearize = True
                current_cost_norm = trial_cost_norm
                accepted_steps += 1

                if pred_reduction > 1e-20 and pcg_status == 0:
                    rho = actual_reduction / pred_reduction
                    factor = max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                else:
                    factor = 1.0 if pcg_status == 0 else 2.0
                lam_step = lam
                lam = float(np.clip(lam * factor, _LAMBDA_MIN, _LAMBDA_MAX))
                nu = 2.0

                if current_cost_norm <= _ZERO_COST_TOL:
                    converged = True
                    termination_reason = "converged"
                    break
                high_damping = lam_step > 1.0
                if (
                    pcg_status == 0
                    and actual_reduction <= cfg.function_tolerance * max(prev_cost, 1e-12)
                    and (not high_damping or factor >= 1.0)
                ):
                    consecutive_small += 1
                    with self._commands.runtime.gpu_lock:
                        dx_step = unpack_vec6(buffers.pcg_dx, buffers.num_cam_blocks)
                    max_dx = float(np.max(np.linalg.norm(dx_step, axis=1)))
                    if consecutive_small >= 2 or (not high_damping and max_dx <= cfg.step_tolerance):
                        converged = True
                        termination_reason = "converged"
                        break
                else:
                    consecutive_small = 0
            else:
                consecutive_small = 0
                next_lam = lam * nu
                nu *= 2.0
                if next_lam >= _LAMBDA_MAX:
                    termination_reason = (
                        "pcg_breakdown" if had_pcg_breakdown else "stalled"
                    )
                    break
                lam = float(next_lam)

        with self._commands.runtime.gpu_lock:
            raw_q = np.frombuffer(buffers.pose_q.to_numpy().tobytes(), dtype=np.float32)
            out_norm_trans = unpack_float4_vec3(buffers.pose_t, num_views)
            out_norm_pts = unpack_float4_vec3(buffers.pt_positions, num_points)
            out_param_list = _unpack_canonical_intrinsics(
                buffers.cam_intrinsics,
                model_ids,
                param_list,
                norm.focal_scale,
                cfg.optimize_intrinsics,
            )

        out_quats = raw_q[: num_views * 4].reshape(num_views, 4).astype(np.float64)
        out_quats /= np.linalg.norm(out_quats, axis=1, keepdims=True)
        neg_w = out_quats[:, 0] < 0.0
        out_quats[neg_w] = -out_quats[neg_w]
        out_rots = quat_wxyz_to_rotmat(out_quats)

        out_trans, out_pts = denormalize_ba_solution(out_rots, out_norm_trans, out_norm_pts, norm)
        out_centers = -np.einsum("nji,nj->ni", out_rots, out_trans)

        orig_vi = csr.cam_indices[csr.inv_perm]
        orig_pi = csr.pt_indices[csr.inv_perm]
        z_cam_final = (
            np.einsum("kij,kj->ki", out_rots[orig_vi], out_pts[orig_pi])[:, 2]
            + out_trans[orig_vi, 2]
        )
        num_cheiral = int(np.sum(z_cam_final > cfg.min_depth))
        num_behind = int(num_obs - num_cheiral)

        w2c = np.zeros((num_views, 4, 4), dtype=np.float64)
        w2c[:, :3, :3] = out_rots
        w2c[:, :3, 3] = out_trans
        w2c[:, 3, 3] = 1.0

        out_params: np.ndarray | list[np.ndarray]
        if return_2d_params:
            out_params = np.stack(out_param_list, axis=0)
        elif isinstance(camera_params, np.ndarray) and np.asarray(camera_params).ndim == 1:
            out_params = out_param_list[0]
        else:
            out_params = out_param_list

        check_cancelled(cancel_event)
        cost_scale = float(norm.focal_scale * norm.focal_scale)
        return BundleAdjustmentResult(
            cam_rotations=out_rots,
            cam_quats=out_quats,
            cam_translations=out_trans,
            cam_centers=out_centers,
            world2cam=w2c,
            pt_positions=out_pts,
            camera_params=out_params,
            initial_cost=initial_cost_norm * cost_scale,
            final_cost=current_cost_norm * cost_scale,
            iterations=iterations,
            accepted_steps=accepted_steps,
            pcg_iterations=total_pcg_iters,
            pcg_dispatched_iterations=total_dispatched_iters,
            converged=converged,
            termination_reason=termination_reason,
            had_pcg_breakdown=had_pcg_breakdown,
            num_components=num_components,
            num_cheiral_obs=num_cheiral,
            num_behind_obs=num_behind,
        )


def _prepare_depth_inputs(
    use_depths: bool,
    num_obs: int,
    obs_depths: np.ndarray | None,
    obs_inv_depths: np.ndarray | None,
    depth_valid: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    if not use_depths:
        return None, np.zeros(num_obs, dtype=bool)

    if (obs_depths is None) == (obs_inv_depths is None):
        raise ValueError(
            "when use_depths=True, provide exactly one of obs_depths or obs_inv_depths"
        )

    if depth_valid is None:
        if obs_depths is not None:
            d = np.asarray(obs_depths, dtype=np.float64)
            if d.shape != (num_obs,):
                raise ValueError(f"obs_depths shape {d.shape} != ({num_obs},)")
            valid = np.isfinite(d) & (d > 0.0)
        else:
            inv_d = np.asarray(obs_inv_depths, dtype=np.float64)
            if inv_d.shape != (num_obs,):
                raise ValueError(f"obs_inv_depths shape {inv_d.shape} != ({num_obs},)")
            valid = np.isfinite(inv_d) & (inv_d > 0.0)
    else:
        raw_v = np.asarray(depth_valid)
        if raw_v.shape != (num_obs,):
            raise ValueError(f"depth_valid shape {raw_v.shape} != ({num_obs},)")
        valid = raw_v.astype(bool)

    inv_out = np.zeros(num_obs, dtype=np.float64)
    if obs_depths is not None:
        d = np.asarray(obs_depths, dtype=np.float64)
        if d.shape != (num_obs,):
            raise ValueError(f"obs_depths shape {d.shape} != ({num_obs},)")
        if np.any(valid & (~np.isfinite(d) | (d <= 0.0))):
            raise ValueError("valid obs_depths entries must be finite and > 0")
        inv_out[valid] = 1.0 / d[valid]
    else:
        inv_d = np.asarray(obs_inv_depths, dtype=np.float64)
        if inv_d.shape != (num_obs,):
            raise ValueError(f"obs_inv_depths shape {inv_d.shape} != ({num_obs},)")
        if np.any(valid & (~np.isfinite(inv_d) | (inv_d <= 0.0))):
            raise ValueError("valid obs_inv_depths entries must be finite and > 0")
        inv_out[valid] = inv_d[valid]

    return inv_out, valid


def _upload_ba_buffers(
    buffers: BundleAdjustmentBuffers,
    *,
    encoder: spy.CommandEncoder | None = None,
    csr: ObservationCSR,
    view_intr_indices: np.ndarray,
    model_ids: np.ndarray,
    param_list: list[np.ndarray],
    focal_scale: float,
    quats: np.ndarray,
    norm_trans: np.ndarray,
    norm_pts: np.ndarray,
    norm_p2d: np.ndarray,
    norm_inv_depths: np.ndarray | None,
    valid_depth_mask: np.ndarray,
) -> None:
    n_obs = buffers.num_observations
    intr_view_offsets, intr_view_indices = build_intrinsics_view_csr(
        buffers.num_intrinsics, view_intr_indices
    )

    sorted_views = csr.cam_indices
    sorted_pts = csr.pt_indices
    sorted_intr = view_intr_indices[sorted_views]
    sorted_models = model_ids[sorted_intr]

    obs_meta = np.empty((n_obs, 4), dtype=np.uint32)
    obs_meta[:, 0] = sorted_views
    obs_meta[:, 1] = sorted_pts
    obs_meta[:, 2] = sorted_intr
    obs_meta[:, 3] = sorted_models

    obs_2d_depth = np.zeros((n_obs, 4), dtype=np.float32)
    obs_2d_depth[:, :2] = norm_p2d[csr.perm]
    if norm_inv_depths is not None:
        obs_2d_depth[:, 2] = norm_inv_depths[csr.perm]
        obs_2d_depth[:, 3] = valid_depth_mask[csr.perm].astype(np.float32)

    packed_intr = _pack_canonical_intrinsics(model_ids, param_list, focal_scale)
    pose_q_f32 = np.ascontiguousarray(quats, dtype=np.float32)
    pose_t_f4 = pack_vec3_as_float4(norm_trans)
    pts_f4 = pack_vec3_as_float4(norm_pts)

    def upload(buffer: spy.NDBuffer, data: np.ndarray) -> None:
        if encoder is None:
            buffer.storage.copy_from_numpy(data)
        else:
            encoder.upload_buffer_data(buffer.storage, 0, data)

    upload(buffers.pt_offsets, np.ascontiguousarray(csr.pt_offsets, dtype=np.uint32))
    upload(buffers.view_offsets, np.ascontiguousarray(csr.cam_offsets, dtype=np.uint32))
    upload(buffers.view_obs_indices, np.ascontiguousarray(csr.cam_obs_indices, dtype=np.uint32))
    upload(buffers.view_intr_indices, np.ascontiguousarray(view_intr_indices, dtype=np.uint32))
    upload(buffers.intr_view_offsets, intr_view_offsets)
    upload(buffers.intr_view_indices, intr_view_indices)
    upload(buffers.intr_model_ids, np.ascontiguousarray(model_ids, dtype=np.uint32))
    upload(buffers.obs_2d_depth, obs_2d_depth)
    upload(buffers.obs_meta, obs_meta)
    upload(buffers.pose_q, pose_q_f32)
    upload(buffers.pose_t, pose_t_f4)
    upload(buffers.cam_intrinsics, packed_intr)
    upload(buffers.pt_positions, pts_f4)
