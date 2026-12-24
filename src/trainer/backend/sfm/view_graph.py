# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""View-graph Gram-proportionality focal self-calibration, keypoint undistortion, and relative pose recovery.

Mathematical derivation for two-view focal self-calibration:
- Parameterize camera c with principal point (cx_c, cy_c), preserved prior focal aspect ratio
  rho_c = fy_c / fx_c (rho_c = 1 for single-focal models), and unknown scalar x-focal f_c > 0:
      K_c(f_c) = T_c * A_c * D(f_c),
  where T_c = [[1, 0, cx_c], [0, 1, cy_c], [0, 0, 1]], A_c = diag(1, rho_c, 1), and
  D(f) = diag(f, f, 1).
- Transforming a rank-2 fundamental matrix F into aspect-centered coordinates
  F_tilde = A_2^T * T_2^T * F * T_1 * A_1 yields E(f_1, f_2) = D(f_2) * F_tilde * D(f_1).
- Let F_tilde / ||F_tilde||_F = U * diag(s_1, s_2, 0) * V^T with U, V in SO(3) and s_1 >= s_2 > 0.
  Demazure's Essential-matrix conditions E * E^T = lambda * (I_3 - hat{t} * hat{t}^T) with left
  null-vector hat{t} ~ D(f_2)^-1 * u_3 are equivalent, after projecting Kruppa's dual conic
  identity onto U_2 = [u_1, u_2], to proportionality of two 2x2 symmetric PSD Gram matrices:
      G_1(f_1) = S_2 * V_2^T * D(f_1)^2 * V_2 * S_2 = f_1^2 * A_1 + B_1,
      G_2(f_2) = W_2^T * D(f_2)^2 * W_2             = f_2^2 * A_2 + B_2,
  where S_2 = diag(s_1, s_2), V_2 = [v_1, v_2], and W_2 = [u_3]_x^T * U_2 = [-u_2, u_1].
- Encoding each 2x2 symmetric Gram matrix as the isometric 3-vector
  v(G) = (G_00, G_11, sqrt(2) * G_01) (so ||v(G)||_2 == ||G||_F > 0 for all f > 0), proportionality
  G_1(f_1) ~ G_2(f_2) holds iff their unit Frobenius-normalized vectors coincide:
      r_e(f_1, f_2) = v_1(f_1) / ||v_1(f_1)||_2 - v_2(f_2) / ||v_2(f_2)||_2 = 0  in R^3.
- Unlike rational Kruppa polynomial quotients, ||v_k(f_k)||_2 > 0 everywhere on f_k > 0, so r_e
  is bounded, smooth, and completely free of 0/0 poles on rectified horizontal/vertical stereo
  or forward-translating pairs, with exact closed-form derivative:
      d(v / ||v||_2)/df = (2 * f / ||v||_2) * (a - (hat{v} . a) * hat{v}).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trainer.backend.sfm.view_graph_gpu import ViewGraphVerifier

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from trainer.backend.sfm.bundle_adjustment import CameraModelId, colmap_project_points
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import SfMCamera, SfMImage, SfMPair, TwoViewConfig
from trainer.backend.sfm.rotation_averaging import compute_relative_rotation_errors_deg
from trainer.data.parallel import map_ordered

_SQRT2 = float(np.sqrt(2.0))
_GRAM_NORM_FLOOR = 1e-15
_MIN_RANK2_RATIO = 1e-4
_MAX_RANK3_RATIO = 2e-2
_OBS_JAC_FLOOR = 1e-10
_DENSE_JAC_MAX_ELEMENTS = 200_000
_FOCAL_SEED_BATCH_SIZE = 4096
_RECOVER_POSE_NO_DISTANCE_CUTOFF = 1e12


def undistort_keypoints_with_validity(
    model_id: int | CameraModelId,
    params: np.ndarray,
    xy: np.ndarray,
    *,
    num_iters: int = 12,
    max_roundtrip_px: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Damped Newton-Raphson undistortion with forward-reprojection verification for models 0..4.

    Returns ``(norm_xy, unit_cam_rays, valid_mask)`` of shapes ``(N, 2)``, ``(N, 3)``, ``(N,)``.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"xy must have shape (N, 2), got {pts.shape}")
    if pts.shape[0] == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=bool),
        )

    p = np.asarray(params, dtype=np.float64)
    mid = CameraModelId(int(model_id))

    if mid == CameraModelId.SIMPLE_PINHOLE:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
        k1 = k2 = p1 = p2 = 0.0
    elif mid == CameraModelId.PINHOLE:
        fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        k1 = k2 = p1 = p2 = 0.0
    elif mid == CameraModelId.SIMPLE_RADIAL:
        fx = fy = float(p[0])
        cx, cy, k1 = float(p[1]), float(p[2]), float(p[3])
        k2 = p1 = p2 = 0.0
    elif mid == CameraModelId.RADIAL:
        fx = fy = float(p[0])
        cx, cy, k1, k2 = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        p1 = p2 = 0.0
    elif mid == CameraModelId.OPENCV:
        fx, fy, cx, cy, k1, k2, p1, p2 = (float(v) for v in p)
    else:
        raise ValueError(f"unsupported CameraModelId {model_id}")

    finite_in = np.all(np.isfinite(pts), axis=1) & np.isfinite(fx) & np.isfinite(fy) & (fx > 0.0) & (fy > 0.0)
    safe_pts = np.where(finite_in[:, None], pts, 0.0)

    u0 = (safe_pts[:, 0] - cx) / max(fx, 1e-12)
    v0 = (safe_pts[:, 1] - cy) / max(fy, 1e-12)
    u = u0.copy()
    v = v0.copy()

    has_dist = mid not in (CameraModelId.SIMPLE_PINHOLE, CameraModelId.PINHOLE) and (
        abs(k1) > 0.0 or abs(k2) > 0.0 or abs(p1) > 0.0 or abs(p2) > 0.0
    )
    if has_dist:
        def _distort_uv(u_in: np.ndarray, v_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            r2_loc = u_in * u_in + v_in * v_in
            r4_loc = r2_loc * r2_loc
            rad_loc = 1.0 + k1 * r2_loc + k2 * r4_loc
            uv2_loc = 2.0 * u_in * v_in
            ud_loc = u_in * rad_loc + p1 * uv2_loc + p2 * (r2_loc + 2.0 * u_in * u_in)
            vd_loc = v_in * rad_loc + p1 * (r2_loc + 2.0 * v_in * v_in) + p2 * uv2_loc
            return ud_loc, vd_loc

        for _ in range(num_iters):
            r2 = u * u + v * v
            r4 = r2 * r2
            radial = 1.0 + k1 * r2 + k2 * r4
            drad = k1 + 2.0 * k2 * r2
            uv2 = 2.0 * u * v

            u_d = u * radial + p1 * uv2 + p2 * (r2 + 2.0 * u * u)
            v_d = v * radial + p1 * (r2 + 2.0 * v * v) + p2 * uv2

            fx_err = u_d - u0
            fy_err = v_d - v0
            err_sq = fx_err * fx_err + fy_err * fy_err
            if float(np.max(err_sq)) <= 1e-24:
                break

            j00 = radial + 2.0 * u * u * drad + 2.0 * p1 * v + 6.0 * p2 * u
            j01 = uv2 * drad + 2.0 * p1 * u + 2.0 * p2 * v
            j11 = radial + 2.0 * v * v * drad + 6.0 * p1 * v + 2.0 * p2 * u

            det = j00 * j11 - j01 * j01
            well_cond = np.isfinite(det) & (det > 1e-8)
            safe_det = np.where(well_cond, det, 1.0)
            du = np.where(well_cond, (j11 * fx_err - j01 * fy_err) / safe_det, 0.0)
            dv = np.where(well_cond, (-j01 * fx_err + j00 * fy_err) / safe_det, 0.0)

            # Safeguarded backtracking line search on points where full Newton step overshoots.
            step_scale = np.ones_like(u)
            u_next = u - du
            v_next = v - dv
            for _bt in range(4):
                ud_t, vd_t = _distort_uv(u_next, v_next)
                err_t = (ud_t - u0) ** 2 + (vd_t - v0) ** 2
                worse = well_cond & (~np.isfinite(err_t) | (err_t > err_sq))
                if not np.any(worse):
                    break
                step_scale = np.where(worse, 0.5 * step_scale, step_scale)
                u_next = np.where(worse, u - step_scale * du, u_next)
                v_next = np.where(worse, v - step_scale * dv, v_next)
            ud_f, vd_f = _distort_uv(u_next, v_next)
            err_f = (ud_f - u0) ** 2 + (vd_f - v0) ** 2
            accept = well_cond & np.isfinite(err_f) & (err_f <= err_sq)
            u = np.where(accept, u_next, u)
            v = np.where(accept, v_next, v)

    norm_xy = np.column_stack([u, v])
    hom = np.column_stack([u, v, np.ones_like(u)])
    norms = np.linalg.norm(hom, axis=1, keepdims=True)
    rays = hom / np.maximum(norms, 1e-12)

    reproj_px = colmap_project_points(hom, mid, p)
    roundtrip_err = np.linalg.norm(reproj_px - safe_pts, axis=1)
    valid_mask = (
        finite_in
        & np.all(np.isfinite(norm_xy), axis=1)
        & np.isfinite(roundtrip_err)
        & (roundtrip_err <= max_roundtrip_px)
    )
    return norm_xy, rays, valid_mask


def undistort_keypoints(
    model_id: int | CameraModelId,
    params: np.ndarray,
    xy: np.ndarray,
    *,
    num_iters: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped Newton-Raphson undistortion matching colmap_project_points for models 0..4.

    Returns ``(norm_xy, unit_cam_rays)`` of shapes ``(N, 2)`` and ``(N, 3)``.
    """
    norm_xy, rays, _ = undistort_keypoints_with_validity(
        model_id, params, xy, num_iters=num_iters
    )
    return norm_xy, rays


def update_image_pairs_config(
    cameras: list[SfMCamera],
    images: list[SfMImage],
    pairs: list[SfMPair],
) -> None:
    """Mark UNCALIBRATED pairs as CALIBRATED only when both endpoint cameras carry focal priors."""
    for pair in pairs:
        if not pair.valid:
            continue
        if pair.config == int(TwoViewConfig.UNCALIBRATED):
            c1 = cameras[images[pair.idx1].camera_idx]
            c2 = cameras[images[pair.idx2].camera_idx]
            if c1.has_prior_focal_length and c2.has_prior_focal_length:
                pair.config = int(TwoViewConfig.CALIBRATED)


def extract_gram_coefficients(f_tilde: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Decompose aspect-centered 3x3 fundamental matrix F_tilde into 2x2 Gram basis vectors.

    Returns ``(a1, b1, a2, b2)`` in R^3 such that the isometric 2x2 Gram vectors are
    ``v_1(f_1) = f_1^2 * a1 + b1`` and ``v_2(f_2) = f_2^2 * a2 + b2``, or ``None`` if ``F_tilde``
    is degenerate or fails rank-2 conditioning.
    """
    if f_tilde is None or f_tilde.shape != (3, 3) or not np.all(np.isfinite(f_tilde)):
        return None
    f_norm = float(np.linalg.norm(f_tilde))
    if f_norm <= _GRAM_NORM_FLOOR:
        return None

    u_mat, s_vals, vt_mat = np.linalg.svd(f_tilde / f_norm)
    s1, s2, s3 = float(s_vals[0]), float(s_vals[1]), float(s_vals[2])
    if s1 <= _GRAM_NORM_FLOOR or (s2 / s1) < _MIN_RANK2_RATIO or (s3 / s1) > _MAX_RANK3_RATIO:
        return None

    if np.linalg.det(u_mat) < 0.0:
        u_mat = u_mat.copy()
        u_mat[:, 2] = -u_mat[:, 2]
    v_mat = vt_mat.T.copy()
    if np.linalg.det(v_mat) < 0.0:
        v_mat[:, 2] = -v_mat[:, 2]

    v1 = v_mat[:, 0]
    v2 = v_mat[:, 1]
    u1 = u_mat[:, 0]
    u2 = u_mat[:, 1]

    # G_1(f_1) = f_1^2 * A_1 + B_1 where V_2 = [v1, v2], S_2 = diag(s1, s2).
    a1 = np.array(
        [
            s1 * s1 * (v1[0] * v1[0] + v1[1] * v1[1]),
            s2 * s2 * (v2[0] * v2[0] + v2[1] * v2[1]),
            _SQRT2 * s1 * s2 * (v1[0] * v2[0] + v1[1] * v2[1]),
        ],
        dtype=np.float64,
    )
    b1 = np.array(
        [
            s1 * s1 * (v1[2] * v1[2]),
            s2 * s2 * (v2[2] * v2[2]),
            _SQRT2 * s1 * s2 * (v1[2] * v2[2]),
        ],
        dtype=np.float64,
    )

    # W_2 = [u_3]_x^T * [u_1, u_2] = [-u_2, u_1] for U in SO(3).
    w1 = -u2
    w2 = u1
    a2 = np.array(
        [
            w1[0] * w1[0] + w1[1] * w1[1],
            w2[0] * w2[0] + w2[1] * w2[1],
            _SQRT2 * (w1[0] * w2[0] + w1[1] * w2[1]),
        ],
        dtype=np.float64,
    )
    b2 = np.array(
        [
            w1[2] * w1[2],
            w2[2] * w2[2],
            _SQRT2 * (w1[2] * w2[2]),
        ],
        dtype=np.float64,
    )
    return a1, b1, a2, b2


def gram_proportionality_residuals_and_jacobians(
    f1: np.ndarray,
    f2: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D Frobenius-normalized Gram residuals and exact derivatives wrt f1 and f2.

    Args:
        f1, f2: Positive x-focal lengths of shape ``(M,)``.
        a1, b1, a2, b2: Gram basis arrays of shape ``(M, 3)``.

    Returns:
        ``(residuals, dr_df1, dr_df2)`` each of shape ``(M, 3)``.
    """
    f1_arr = np.asarray(f1, dtype=np.float64)
    f2_arr = np.asarray(f2, dtype=np.float64)

    v1 = (f1_arr * f1_arr)[:, None] * a1 + b1
    v2 = (f2_arr * f2_arr)[:, None] * a2 + b2

    n1 = np.maximum(np.linalg.norm(v1, axis=1, keepdims=True), _GRAM_NORM_FLOOR)
    n2 = np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), _GRAM_NORM_FLOOR)

    h1 = v1 / n1
    h2 = v2 / n2
    res = h1 - h2

    dot1 = np.sum(h1 * a1, axis=1, keepdims=True)
    dot2 = np.sum(h2 * a2, axis=1, keepdims=True)
    dr_df1 = (2.0 * f1_arr[:, None] / n1) * (a1 - dot1 * h1)
    dr_df2 = -(2.0 * f2_arr[:, None] / n2) * (a2 - dot2 * h2)
    return res, dr_df1, dr_df2


def _balance_gram_basis(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, initial_f2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Whiten both Gram matrices in a fixed basis for each pair.

    Normalizing unbalanced matrices can hide focal errors in the smaller
    eigenvalue. Congruence by the same invertible matrix preserves
    proportionality. Keeping it fixed preserves the analytic derivatives.
    """
    def matrix(v: np.ndarray) -> np.ndarray:
        off_diag = v[:, 2] / _SQRT2
        return np.stack((v[:, 0], off_diag, off_diag, v[:, 1]), axis=1).reshape(-1, 2, 2)

    ref = matrix(initial_f2[:, None] ** 2 * a2 + b2)
    eigvals, basis = np.linalg.eigh(ref)
    eigvals = np.maximum(eigvals, eigvals[:, -1:] * 1e-12)
    whitening = (basis * eigvals[:, None, :] ** -0.5) @ basis.transpose(0, 2, 1)

    def balance(v: np.ndarray) -> np.ndarray:
        transformed = whitening @ matrix(v) @ whitening
        return np.column_stack((
            transformed[:, 0, 0], transformed[:, 1, 1], _SQRT2 * transformed[:, 0, 1],
        ))

    return balance(a1), balance(b1), balance(a2), balance(b2)


def _aspect_centered_coordinates(cam: SfMCamera, kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map raw image keypoints to aspect-centered coordinates removing any known prior distortion."""
    if kp.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    if cam.has_nonzero_distortion:
        norm_xy, _, valid = undistort_keypoints_with_validity(cam.model_id, cam.params, kp)
        fx = cam.fx
        return norm_xy * fx, valid
    cx, cy = cam.principal_point
    rho = cam.aspect_ratio
    valid = np.all(np.isfinite(kp), axis=1)
    safe_kp = np.where(valid[:, None], kp, 0.0)
    out = np.column_stack([safe_kp[:, 0] - cx, (safe_kp[:, 1] - cy) / max(rho, 1e-12)])
    return out, valid


def _aspect_center_transform(cam: SfMCamera, *, inverse: bool = False) -> np.ndarray:
    cx, cy = cam.principal_point
    aspect = max(cam.aspect_ratio, 1e-12)
    if inverse:
        cx, cy, aspect = -cx, -cy / aspect, 1.0 / aspect
    return np.array([[1.0, 0.0, cx], [0.0, aspect, cy], [0.0, 0.0, 1.0]])


def _estimate_centered_fundamental(
    pts1_centered: np.ndarray,
    valid1: np.ndarray,
    pts2_centered: np.ndarray,
    valid2: np.ndarray,
    matches: np.ndarray,
) -> np.ndarray | None:
    if matches.shape[0] < 8:
        return None
    ok = valid1[matches[:, 0]] & valid2[matches[:, 1]]
    if int(np.sum(ok)) < 8:
        return None
    m_ok = matches[ok]
    if m_ok.shape[0] > 500:
        m_ok = m_ok[np.linspace(0, m_ok.shape[0] - 1, 500, dtype=np.int64)]
    p1 = np.ascontiguousarray(pts1_centered[m_ok[:, 0]], dtype=np.float64)
    p2 = np.ascontiguousarray(pts2_centered[m_ok[:, 1]], dtype=np.float64)
    f_mat, inl_mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 3.0, 0.99)
    if f_mat is None or f_mat.shape != (3, 3) or not np.all(np.isfinite(f_mat)):
        return None
    if inl_mask is not None and int(np.sum(inl_mask.reshape(-1) > 0)) < 8:
        return None
    return f_mat.astype(np.float64)


def _component_identifiable_dense(block: csc_matrix) -> np.ndarray:
    eigvals, modes = np.linalg.eigh(block.toarray())
    cutoff = max(float(eigvals[-1]) * 1e-10, _OBS_JAC_FLOOR)
    null_modes = modes[:, eigvals <= cutoff]
    return np.linalg.norm(null_modes, axis=1) < 1e-4


def _identifiable_focals(
    jac: csc_matrix | np.ndarray,
    focals: np.ndarray,
    cancel_event: Event | None,
) -> np.ndarray:
    """Test the log-focal normal matrix independently in each coupled component."""
    log_jac = csc_matrix(jac).multiply(focals).tocsc()
    normal = (log_jac.T @ log_jac).tocsr()
    normal.eliminate_zeros()
    _, labels = connected_components(normal, directed=False)
    column_order = np.argsort(labels, kind="stable")
    components = np.split(column_order, np.cumsum(np.bincount(labels))[:-1])
    identifiable = np.zeros(focals.size, dtype=bool)

    for indices in components:
        check_cancelled(cancel_event)
        block = normal[indices, :][:, indices]
        if indices.size <= 256:
            identifiable[indices] = _component_identifiable_dense(block)
            continue

        # Fast-path SPD certificate for well-constrained large components:
        # symmetric unpivoted elimination of H - cutoff * I with positive pivots
        # proves every eigenvalue of H exceeds cutoff.
        scale = float(np.max(np.asarray(abs(block).sum(axis=1))))
        cutoff = max(scale * 1e-10, _OBS_JAC_FLOOR)
        shifted = block.tocsc()
        shifted.setdiag(shifted.diagonal() - cutoff)
        all_identifiable = False
        try:
            factor = splu(
                shifted, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                options={"Equil": False, "SymmetricMode": True},
            )
            pivots = factor.U.diagonal()
            all_identifiable = (
                np.array_equal(factor.perm_r, factor.perm_c)
                and bool(np.all(np.isfinite(pivots) & (pivots > 0.0)))
            )
        except RuntimeError:
            all_identifiable = False

        if all_identifiable:
            identifiable[indices] = True
        elif indices.size <= 1024:
            identifiable[indices] = _component_identifiable_dense(block)
        else:
            # Sparse per-camera nullspace support estimate for huge rank-deficient components:
            # (cutoff * (H + cutoff * I)^-1)^3 suppresses identifiable eigenmodes while preserving ker(H).
            reg = block.tocsc()
            reg.setdiag(reg.diagonal() + cutoff)
            reg_factor = splu(reg)
            probes = np.random.default_rng(0).standard_normal((indices.size, 64))
            y = probes
            for _ in range(3):
                y = cutoff * reg_factor.solve(y)
            null_norm = np.sqrt(np.mean(y * y, axis=1))
            identifiable[indices] = null_norm < 1e-4

    return identifiable


def _seed_free_focals(
    cameras: list[SfMCamera],
    init_fx: np.ndarray,
    c1_all: np.ndarray,
    c2_all: np.ndarray,
    scaled_grams: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None],
    frefs: np.ndarray,
    *,
    min_focal_ratio: float,
    max_focal_ratio: float,
) -> np.ndarray:
    """Estimate initial focal lengths per free camera via dimensionless 1D Gram sweeps.

    Whitening raw Gram matrices around an overestimated prior (such as COLMAP's default
    1.2 * max_dim) creates a non-convex Cauchy landscape where individual cameras can get
    trapped at multi-thousand pixel focals before converging. Sweeping in image-dimension
    normalized coordinates gives scale-free initial seeds close to the global basin.
    """
    seed_fx = init_fx.copy()
    if c1_all.size == 0:
        return seed_fx

    prior_mask = np.array([cam.has_prior_focal_length for cam in cameras], dtype=bool)
    p1_prior = prior_mask[c1_all]
    p2_prior = prior_mask[c2_all]
    scaled_ok = np.array([g is not None for g in scaled_grams], dtype=bool)
    keep = (~(p1_prior & p2_prior)) & scaled_ok
    if not np.any(keep):
        return seed_fx

    keep_idx = np.flatnonzero(keep)
    sa1 = np.stack([scaled_grams[i][0] for i in keep_idx], axis=0)
    sb1 = np.stack([scaled_grams[i][1] for i in keep_idx], axis=0)
    sa2 = np.stack([scaled_grams[i][2] for i in keep_idx], axis=0)
    sb2 = np.stack([scaled_grams[i][3] for i in keep_idx], axis=0)

    ba1, bb1, ba2, bb2 = _balance_gram_basis(
        sa1, sb1, sa2, sb2, np.ones(keep_idx.size, dtype=np.float64)
    )
    k1 = c1_all[keep_idx]
    k2 = c2_all[keep_idx]
    fr = frefs[keep_idx]
    f1_p = p1_prior[keep_idx]
    f2_p = p2_prior[keep_idx]

    num_grid = 64
    s_grid = np.geomspace(0.15**2, 3.0**2, num_grid)[None, :, None]
    best_k = np.empty(keep_idx.size, dtype=np.int64)
    good = np.zeros(keep_idx.size, dtype=bool)
    for start in range(0, keep_idx.size, _FOCAL_SEED_BATCH_SIZE):
        sl = slice(start, start + _FOCAL_SEED_BATCH_SIZE)
        s1_grid = np.where(f1_p[sl, None, None], (init_fx[k1[sl]] / fr[sl])[:, None, None] ** 2, s_grid)
        s2_grid = np.where(f2_p[sl, None, None], (init_fx[k2[sl]] / fr[sl])[:, None, None] ** 2, s_grid)

        v1 = s1_grid * ba1[sl, None, :] + bb1[sl, None, :]
        v2 = s2_grid * ba2[sl, None, :] + bb2[sl, None, :]
        v1 /= np.maximum(np.linalg.norm(v1, axis=2, keepdims=True), _GRAM_NORM_FLOOR)
        v2 /= np.maximum(np.linalg.norm(v2, axis=2, keepdims=True), _GRAM_NORM_FLOOR)

        errs = np.sum((v1 - v2) ** 2, axis=2)
        best = np.argmin(errs, axis=1)
        best_err = errs[np.arange(errs.shape[0]), best]
        good[sl] = (
            (best_err < 0.05**2)
            & (np.ptp(errs, axis=1) > 1e-3)
            & (best > 0)
            & (best < (num_grid - 1))
        )
        best_k[sl] = best
    if not np.any(good):
        return seed_fx

    f_est = fr * np.sqrt(s_grid[0, best_k, 0])
    per_cam: list[list[float]] = [[] for _ in cameras]
    for m_i in np.flatnonzero(good):
        f_val = float(f_est[m_i])
        if not f1_p[m_i]:
            per_cam[int(k1[m_i])].append(f_val)
        if not f2_p[m_i]:
            per_cam[int(k2[m_i])].append(f_val)

    # Group cameras by connected component of all active pairs so low-degree cameras
    # fall back to their own camera-graph component median rather than distant sensors.
    num_cams = len(cameras)
    adj = csc_matrix(
        (np.ones(c1_all.size, dtype=np.float64), (c1_all, c2_all)),
        shape=(num_cams, num_cams),
    )
    _, comp_labels = connected_components(adj + adj.T, directed=False)
    comp_vals: dict[int, list[float]] = {}
    for m_i in np.flatnonzero(good):
        comp_id = int(comp_labels[int(k1[m_i])])
        comp_vals.setdefault(comp_id, []).append(float(f_est[m_i]))
    comp_med = {cid: float(np.median(vals)) for cid, vals in comp_vals.items()}

    lb_ratio = max(0.05, 0.5 * min_focal_ratio)
    ub_ratio = min(20.0, 2.0 * max_focal_ratio)
    for c_idx in range(num_cams):
        if prior_mask[c_idx]:
            continue
        est: float | None = None
        if len(per_cam[c_idx]) >= 3:
            est = float(np.median(per_cam[c_idx]))
        else:
            cid = int(comp_labels[c_idx])
            if cid in comp_med:
                est = comp_med[cid]
            elif per_cam[c_idx]:
                est = float(np.median(per_cam[c_idx]))
        if est is not None:
            lo = max(1.0, init_fx[c_idx] * lb_ratio)
            hi = init_fx[c_idx] * ub_ratio
            seed_fx[c_idx] = float(np.clip(est, lo, hi))
    return seed_fx


def calibrate_view_graph(
    cameras: list[SfMCamera],
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    pairs: list[SfMPair],
    *,
    thres_loss_function: float = 0.02,
    thres_two_view_error: float = 0.15,
    min_focal_ratio: float = 0.1,
    max_focal_ratio: float = 10.0,
    cancel_event: Event | None = None,
) -> dict[str, int]:
    """Self-calibrate unknown camera focal lengths via pole-free 2x2 Gram proportionality."""
    check_cancelled(cancel_event)
    if not np.isfinite(thres_loss_function) or thres_loss_function <= 0:
        raise ValueError("calibration loss scale must be finite and positive")
    if not np.isfinite(thres_two_view_error) or thres_two_view_error <= 0:
        raise ValueError("calibration error threshold must be finite and positive")
    valid_configs = {
        int(TwoViewConfig.CALIBRATED),
        int(TwoViewConfig.UNCALIBRATED),
    }

    free_cams = [c_idx for c_idx, cam in enumerate(cameras) if not cam.has_prior_focal_length]
    if not free_cams:
        # All cameras already have trusted prior intrinsics; leave pair verification to
        # estimate_relative_poses where full camera distortion is undistorted explicitly.
        for pair in pairs:
            if not pair.valid or pair.config not in valid_configs:
                continue
            c1 = cameras[images[pair.idx1].camera_idx]
            c2 = cameras[images[pair.idx2].camera_idx]
            if pair.F is not None and pair.F.shape == (3, 3) and np.all(np.isfinite(pair.F)):
                if not (c1.has_nonzero_distortion or c2.has_nonzero_distortion):
                    pair.E = _project_to_essential_manifold(
                        c2.intrinsic_matrix().T @ pair.F @ c1.intrinsic_matrix()
                    )
            pair.config = int(TwoViewConfig.CALIBRATED)
        return {"calibrated_cameras": 0, "pairs_to_reverify": 0}

    init_fx = np.array([max(cam.fx, 1.0) for cam in cameras], dtype=np.float64)
    centered_kps: list[np.ndarray] = []
    centered_valid: list[np.ndarray] = []
    for im_idx, im in enumerate(images):
        check_cancelled(cancel_event)
        c_xy, c_ok = _aspect_centered_coordinates(cameras[im.camera_idx], keypoints[im_idx])
        centered_kps.append(c_xy)
        centered_valid.append(c_ok)

    active_pairs: list[int] = []
    a1_list: list[np.ndarray] = []
    b1_list: list[np.ndarray] = []
    a2_list: list[np.ndarray] = []
    b2_list: list[np.ndarray] = []
    sa_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []
    fref_list: list[float] = []
    cam1_list: list[int] = []
    cam2_list: list[int] = []

    pending_f_indices: list[int] = []
    pre_grams: dict[int, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None, float]] = {}

    for p_idx, pair in enumerate(pairs):
        check_cancelled(cancel_event)
        if not pair.valid or pair.config not in valid_configs:
            continue
        c1_idx = images[pair.idx1].camera_idx
        c2_idx = images[pair.idx2].camera_idx
        cam1 = cameras[c1_idx]
        cam2 = cameras[c2_idx]

        distorted = cam1.has_nonzero_distortion or cam2.has_nonzero_distortion
        gram = None
        gram_scaled = None
        fref = float(max(cam1.width, cam1.height, cam2.width, cam2.height, 1))
        if (
            pair.has_verified_geometry and not distorted
            and pair.F is not None and pair.F.shape == (3, 3)
            and np.all(np.isfinite(pair.F))
        ):
            m1, m2 = _aspect_center_transform(cam1), _aspect_center_transform(cam2)
            f_tilde = m2.T @ pair.F @ m1
            gram = extract_gram_coefficients(f_tilde)
            if gram is not None:
                s_mat = np.diag([fref, fref, 1.0])
                gram_scaled = extract_gram_coefficients(s_mat @ f_tilde @ s_mat)

        if gram is not None:
            pre_grams[p_idx] = (gram, gram_scaled, fref)
        else:
            pending_f_indices.append(p_idx)

    if pending_f_indices:
        def _calib_f_worker(p_idx: int) -> tuple[
            int,
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
            float,
            np.ndarray | None,
        ]:
            check_cancelled(cancel_event)
            pair = pairs[p_idx]
            cam1 = cameras[images[pair.idx1].camera_idx]
            cam2 = cameras[images[pair.idx2].camera_idx]
            distorted = cam1.has_nonzero_distortion or cam2.has_nonzero_distortion
            fref = float(max(cam1.width, cam1.height, cam2.width, cam2.height, 1))
            corr = pair.inliers if pair.has_verified_geometry else pair.matches
            f_tilde = _estimate_centered_fundamental(
                centered_kps[pair.idx1],
                centered_valid[pair.idx1],
                centered_kps[pair.idx2],
                centered_valid[pair.idx2],
                corr,
            )
            if f_tilde is None:
                return p_idx, None, None, fref, None
            g_coef = extract_gram_coefficients(f_tilde)
            s_mat = np.diag([fref, fref, 1.0])
            g_scaled = extract_gram_coefficients(s_mat @ f_tilde @ s_mat) if g_coef is not None else None
            if g_coef is not None and not distorted:
                m1 = _aspect_center_transform(cam1, inverse=True)
                m2 = _aspect_center_transform(cam2, inverse=True)
                return p_idx, g_coef, g_scaled, fref, m2.T @ f_tilde @ m1
            return p_idx, g_coef, g_scaled, fref, None

        for p_idx, g_coef, g_scaled, fref, f_upd in map_ordered(
            _calib_f_worker, pending_f_indices, chunk_size=64
        ):
            if g_coef is not None:
                pre_grams[p_idx] = (g_coef, g_scaled, fref)
                if f_upd is not None:
                    pairs[p_idx].F = f_upd

    for p_idx in sorted(pre_grams):
        pair = pairs[p_idx]
        gram, gram_scaled, fref = pre_grams[p_idx]
        c1_idx = images[pair.idx1].camera_idx
        c2_idx = images[pair.idx2].camera_idx

        active_pairs.append(p_idx)
        a1_list.append(gram[0])
        b1_list.append(gram[1])
        a2_list.append(gram[2])
        b2_list.append(gram[3])
        sa_list.append(gram_scaled)
        fref_list.append(fref)
        cam1_list.append(c1_idx)
        cam2_list.append(c2_idx)

    if not active_pairs:
        return {"calibrated_cameras": 0, "pairs_to_reverify": 0}

    a1_all = np.stack(a1_list, axis=0)
    b1_all = np.stack(b1_list, axis=0)
    a2_all = np.stack(a2_list, axis=0)
    b2_all = np.stack(b2_list, axis=0)
    fref_all = np.asarray(fref_list, dtype=np.float64)
    c1_all = np.asarray(cam1_list, dtype=np.int64)
    c2_all = np.asarray(cam2_list, dtype=np.int64)

    seed_fx = _seed_free_focals(
        cameras,
        init_fx,
        c1_all,
        c2_all,
        sa_list,
        fref_all,
        min_focal_ratio=min_focal_ratio,
        max_focal_ratio=max_focal_ratio,
    )

    a1_all, b1_all, a2_all, b2_all = _balance_gram_basis(
        a1_all, b1_all, a2_all, b2_all, seed_fx[c2_all]
    )

    # Gate free cameras by Jacobian observability at the seeded focals so unobservable cameras
    # (e.g. pure forward Z translation or isolated priors) retain their initial focals.
    _, j1_init, j2_init = gram_proportionality_residuals_and_jacobians(
        seed_fx[c1_all], seed_fx[c2_all], a1_all, b1_all, a2_all, b2_all
    )
    cam_obs_energy = np.zeros(len(cameras), dtype=np.float64)
    for m_i in range(c1_all.shape[0]):
        if c1_all[m_i] == c2_all[m_i]:
            j_same = j1_init[m_i] + j2_init[m_i]
            cam_obs_energy[c1_all[m_i]] += float(np.dot(j_same, j_same)) * (seed_fx[c1_all[m_i]] ** 2)
        else:
            cam_obs_energy[c1_all[m_i]] += float(np.dot(j1_init[m_i], j1_init[m_i])) * (seed_fx[c1_all[m_i]] ** 2)
            cam_obs_energy[c2_all[m_i]] += float(np.dot(j2_init[m_i], j2_init[m_i])) * (seed_fx[c2_all[m_i]] ** 2)

    obs_free_cams = [c_idx for c_idx in free_cams if cam_obs_energy[c_idx] > _OBS_JAC_FLOOR]
    free_cam_map = np.full(len(cameras), -1, dtype=np.int64)
    for loc_i, c_idx in enumerate(obs_free_cams):
        free_cam_map[c_idx] = loc_i

    calibrated_cameras = 0
    if obs_free_cams:
        var1 = free_cam_map[c1_all]
        var2 = free_cam_map[c2_all]
        has_free = (var1 >= 0) | (var2 >= 0)
        if np.any(has_free):
            a1_opt = a1_all[has_free]
            b1_opt = b1_all[has_free]
            a2_opt = a2_all[has_free]
            b2_opt = b2_all[has_free]
            c1_opt = c1_all[has_free]
            c2_opt = c2_all[has_free]
            v1_opt = var1[has_free]
            v2_opt = var2[has_free]
            m_opt = int(a1_opt.shape[0])
            n_vars = len(obs_free_cams)
            use_dense = (3 * m_opt * n_vars) <= _DENSE_JAC_MAX_ELEMENTS

            def unpack_fx(x_free: np.ndarray) -> np.ndarray:
                fx_vec = seed_fx.copy()
                fx_vec[obs_free_cams] = x_free
                return fx_vec

            def fun(x_free: np.ndarray) -> np.ndarray:
                check_cancelled(cancel_event)
                fx_vec = unpack_fx(x_free)
                res, _, _ = gram_proportionality_residuals_and_jacobians(
                    fx_vec[c1_opt], fx_vec[c2_opt], a1_opt, b1_opt, a2_opt, b2_opt
                )
                return res.reshape(-1)

            def jac(x_free: np.ndarray) -> csc_matrix | np.ndarray:
                fx_vec = unpack_fx(x_free)
                _, dr1, dr2 = gram_proportionality_residuals_and_jacobians(
                    fx_vec[c1_opt], fx_vec[c2_opt], a1_opt, b1_opt, a2_opt, b2_opt
                )
                base_rows = 3 * np.arange(m_opt, dtype=np.int64)
                rows_list: list[np.ndarray] = []
                cols_list: list[np.ndarray] = []
                vals_list: list[np.ndarray] = []

                m1 = v1_opt >= 0
                if np.any(m1):
                    for ch in range(3):
                        rows_list.append(base_rows[m1] + ch)
                        cols_list.append(v1_opt[m1])
                        vals_list.append(dr1[m1, ch])
                m2 = v2_opt >= 0
                if np.any(m2):
                    for ch in range(3):
                        rows_list.append(base_rows[m2] + ch)
                        cols_list.append(v2_opt[m2])
                        vals_list.append(dr2[m2, ch])

                sp_jac = csc_matrix(
                    (
                        np.concatenate(vals_list),
                        (np.concatenate(rows_list), np.concatenate(cols_list)),
                    ),
                    shape=(3 * m_opt, n_vars),
                )
                return sp_jac.toarray() if use_dense else sp_jac

            orig_x0 = init_fx[obs_free_cams]
            lb = np.maximum(1.0, orig_x0 * max(0.05, 0.5 * min_focal_ratio))
            ub = orig_x0 * min(20.0, 2.0 * max_focal_ratio)
            x0 = np.clip(seed_fx[obs_free_cams], lb, ub)

            def robust_objective(r_flat: np.ndarray) -> float:
                s2_scale = max(thres_loss_function, 1e-6) ** 2
                return float(0.5 * s2_scale * np.sum(np.log1p((r_flat * r_flat) / s2_scale)))

            cost_init = robust_objective(fun(orig_x0))
            sol = least_squares(
                fun,
                x0,
                jac=jac,
                bounds=(lb, ub),
                loss="cauchy",
                f_scale=thres_loss_function,
                x_scale="jac",
                max_nfev=300,
            )
            cost_final = robust_objective(sol.fun)

            if np.all(np.isfinite(sol.x)) and cost_final <= cost_init:
                identifiable = _identifiable_focals(jac(sol.x), sol.x, cancel_event)
                ratios = sol.x / orig_x0
                accepted = identifiable & (ratios >= min_focal_ratio) & (ratios <= max_focal_ratio)
                candidate = np.where(accepted, sol.x, orig_x0)
                if robust_objective(fun(candidate)) <= cost_init:
                    for local_i in np.flatnonzero(accepted):
                        cameras[obs_free_cams[local_i]].scale_focal(float(ratios[local_i]))
                    calibrated_cameras = int(np.count_nonzero(accepted))

    # Evaluate post-calibration Gram consistency and update E = K2^T F K1 on valid pairs.
    cur_fx = np.array([max(cam.fx, 1.0) for cam in cameras], dtype=np.float64)
    res_post, _, _ = gram_proportionality_residuals_and_jacobians(
        cur_fx[c1_all], cur_fx[c2_all], a1_all, b1_all, a2_all, b2_all
    )
    err_norms = np.linalg.norm(res_post, axis=1)

    pairs_to_reverify = 0
    for local_m, p_idx in enumerate(active_pairs):
        pair = pairs[p_idx]
        c1 = cameras[cam1_list[local_m]]
        c2 = cameras[cam2_list[local_m]]
        if not np.isfinite(err_norms[local_m]) or err_norms[local_m] > thres_two_view_error:
            pair.F = pair.E = pair.H = None
            pair.has_verified_geometry = False
            pairs_to_reverify += 1
            continue
        if pair.F is not None and not (c1.has_nonzero_distortion or c2.has_nonzero_distortion):
            pair.E = _project_to_essential_manifold(
                c2.intrinsic_matrix().T @ pair.F @ c1.intrinsic_matrix()
            )
        pair.config = int(TwoViewConfig.CALIBRATED)

    return {
        "calibrated_cameras": calibrated_cameras,
        "pairs_to_reverify": pairs_to_reverify,
    }


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _project_to_essential_manifold(e_raw: np.ndarray | None) -> np.ndarray | None:
    if e_raw is None or e_raw.shape != (3, 3) or not np.all(np.isfinite(e_raw)):
        return None
    norm = float(np.linalg.norm(e_raw))
    if norm <= _GRAM_NORM_FLOOR:
        return None
    u_mat, s_vals, vt_mat = np.linalg.svd(e_raw / norm)
    if np.linalg.det(u_mat) < 0.0:
        u_mat[:, 2] = -u_mat[:, 2]
    if np.linalg.det(vt_mat) < 0.0:
        vt_mat[2, :] = -vt_mat[2, :]
    s_avg = 0.5 * float(s_vals[0] + s_vals[1])
    if s_avg <= _GRAM_NORM_FLOOR:
        return None
    return u_mat @ np.diag([s_avg, s_avg, 0.0]) @ vt_mat


def _project_to_so3(r_raw: np.ndarray) -> np.ndarray:
    u_mat, _, vt_mat = np.linalg.svd(r_raw)
    r_out = u_mat @ vt_mat
    if np.linalg.det(r_out) < 0.0:
        u_mat[:, 2] = -u_mat[:, 2]
        r_out = u_mat @ vt_mat
    return r_out


def _recover_homography_pose(
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: np.ndarray,
    thresh_norm: float,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool, np.ndarray | None]:
    """Recover normal-consistent planar pose (R, t_unit) or pure-rotation (R, None) from Homography."""
    eye3 = np.eye(3, dtype=np.float64)
    try:
        h_mat, h_mask = cv2.findHomography(pts1, pts2, cv2.USAC_DEFAULT, thresh_norm)
    except cv2.error:
        h_mat, h_mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, thresh_norm)
    if h_mat is None or h_mat.shape != (3, 3) or h_mask is None or not np.all(np.isfinite(h_mat)):
        return None, None, None, False, None

    inl = h_mask.reshape(-1) > 0
    n_inl = int(np.sum(inl))
    if n_inl < 8:
        return None, None, None, False, None

    num_sols, rots, trans, normals = cv2.decomposeHomographyMat(h_mat, eye3)
    if num_sols <= 0:
        return None, None, None, False, None

    p1_inl = pts1[inl]
    p2_inl = pts2[inl]
    b1 = np.column_stack([p1_inl, np.ones(n_inl, dtype=np.float64)])
    b1_unit = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    m_inl = matches[inl]

    # 1. Check pure-rotation / panoramic hypothesis first when baseline over plane depth is tiny.
    best_rot_cnt = 0
    best_rot_r: np.ndarray | None = None
    best_rot_matches: np.ndarray | None = None
    for r_cand, t_cand in zip(rots, trans):
        if not (np.all(np.isfinite(r_cand)) and np.all(np.isfinite(t_cand))):
            continue
        t_norm = float(np.linalg.norm(t_cand))
        if t_norm < 1e-3:
            r_so3 = _project_to_so3(np.asarray(r_cand, dtype=np.float64))
            b2_pred = (r_so3 @ b1.T).T
            front2 = b2_pred[:, 2] > 1e-4
            safe_z2 = np.where(front2, b2_pred[:, 2], 1.0)
            uv2_pred = b2_pred[:, :2] / safe_z2[:, None]
            ok = front2 & (np.linalg.norm(uv2_pred - p2_inl, axis=1) <= 1.5 * thresh_norm)
            cnt = int(np.sum(ok))
            if cnt > best_rot_cnt:
                best_rot_cnt = cnt
                best_rot_r = r_so3
                best_rot_matches = m_inl[ok]

    if best_rot_r is not None and best_rot_matches is not None and best_rot_cnt >= max(8, int(0.8 * n_inl)):
        return best_rot_r, None, best_rot_matches, True, h_mat.astype(np.float64)

    # 2. Evaluate planar baseline candidates with strict dual-view cheirality:
    #    In OpenCV decomposeHomographyMat, H ~ R + (t / d) * n^T with plane n^T X_1 = d > 0.
    #    For ray b_1 = (u_1, v_1, 1)^T, X_1 / d = b_1 / (n^T b_1) has positive depth in view 1
    #    iff n^T b_1 > 0, and X_2 / d = R (X_1 / d) + (t / d) has positive depth in view 2
    #    iff (X_2 / d)_z > 0.
    candidates: list[tuple[int, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for r_cand, t_cand, n_cand in zip(rots, trans, normals):
        if not (
            np.all(np.isfinite(r_cand))
            and np.all(np.isfinite(t_cand))
            and np.all(np.isfinite(n_cand))
        ):
            continue
        t_1d = np.asarray(t_cand, dtype=np.float64).reshape(3)
        n_1d = np.asarray(n_cand, dtype=np.float64).reshape(3)
        t_len = float(np.linalg.norm(t_1d))
        n_len = float(np.linalg.norm(n_1d))
        if t_len < 1e-6 or n_len < 0.5:
            continue
        n_unit = n_1d / n_len
        r_so3 = _project_to_so3(np.asarray(r_cand, dtype=np.float64))

        ndot_b1 = b1 @ n_unit
        front1 = ndot_b1 > 1e-4
        if not np.any(front1):
            continue
        safe_denom = np.where(front1, ndot_b1, 1.0)
        x1_scaled = b1 / safe_denom[:, None]
        x2_scaled = (r_so3 @ x1_scaled.T).T + t_1d[None, :]
        front2 = front1 & (x2_scaled[:, 2] > 1e-4)
        if not np.any(front2):
            continue

        safe_z2 = np.where(front2, x2_scaled[:, 2], 1.0)
        uv2_pred = x2_scaled[:, :2] / safe_z2[:, None]
        reproj_err = np.linalg.norm(uv2_pred - p2_inl, axis=1)
        cheiral_ok = front2 & np.isfinite(reproj_err) & (reproj_err <= 1.5 * thresh_norm)
        cnt = int(np.sum(cheiral_ok))
        if cnt < 8:
            continue

        # Secondary physical tie-breaker: fronto-parallel plane visibility cos(theta) = b1_hat . n
        # and negative mean reprojection error.
        mean_vis = float(np.mean(b1_unit[cheiral_ok] @ n_unit))
        neg_err = -float(np.mean(reproj_err[cheiral_ok]))
        t_unit = t_1d / t_len

        # Deduplicate near-identical (R, t) branches.
        duplicate = False
        for _, _, _, r_prev, t_prev, _ in candidates:
            cos_r = np.clip(0.5 * (np.trace(r_so3.T @ r_prev) - 1.0), -1.0, 1.0)
            if np.degrees(np.arccos(cos_r)) < 0.5 and float(np.dot(t_unit, t_prev)) > 0.999:
                duplicate = True
                break
        if not duplicate:
            candidates.append((cnt, mean_vis, neg_err, r_so3, t_unit, m_inl[cheiral_ok]))

    if not candidates:
        return None, None, None, False, None

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0]
    if len(candidates) >= 2:
        second = candidates[1]
        cos_r = np.clip(0.5 * (np.trace(best[3].T @ second[3]) - 1.0), -1.0, 1.0)
        rot_diff_deg = float(np.degrees(np.arccos(cos_r)))
        # Reject unresolved 2-fold planar normal ambiguity when two distinct branches have
        # indistinguishable cheiral support and plane-visibility margin.
        if (
            rot_diff_deg > 3.0
            and second[0] >= int(0.95 * best[0])
            and abs(best[1] - second[1]) < 0.02
        ):
            return None, None, None, False, None

    return best[3], best[4], best[5], False, h_mat.astype(np.float64)


def _estimate_essential(
    pts1: np.ndarray, pts2: np.ndarray, intrinsics: np.ndarray, threshold: float,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    try:
        essential, mask = cv2.findEssentialMat(
            pts1, pts2, intrinsics, method=cv2.USAC_DEFAULT, prob=0.999, threshold=threshold,
        )
        return essential, mask, False
    except cv2.error as exc:
        if exc.code != cv2.Error.StsAssert or exc.func != "solvePoly":
            raise

    # A degenerate minimal sample can abort an OpenCV five-point estimator.
    try:
        essential, mask = cv2.findEssentialMat(
            pts1, pts2, intrinsics, method=cv2.RANSAC, prob=0.999, threshold=threshold,
        )
    except cv2.error as exc:
        if exc.code != cv2.Error.StsAssert or exc.func != "solvePoly":
            raise
        return None, None, True
    return essential, mask, True


def _recover_essential_pose(
    essential: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: np.ndarray,
    inliers: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if np.count_nonzero(inliers) < 8:
        return None
    # The default overload silently discards points farther than 50 baselines. That removes
    # valid distant structure (and the pair itself in low-parallax scenes), so disable the
    # cutoff and keep the plain positive-depth test.
    n_cheiral, rotation, translation, pose_mask = cv2.recoverPose(
        essential, np.ascontiguousarray(pts1[inliers]), np.ascontiguousarray(pts2[inliers]),
        intrinsics, distanceThresh=_RECOVER_POSE_NO_DISTANCE_CUTOFF,
    )[:4]
    if n_cheiral < 8 or not (np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation))):
        return None
    direction = translation.reshape(3).astype(np.float64)
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        return None
    return (
        _project_to_so3(rotation.astype(np.float64)), direction / length,
        matches[inliers][pose_mask.reshape(-1) > 0],
    )


def _essential_inliers(
    essential: np.ndarray, pts1: np.ndarray, pts2: np.ndarray, threshold: float,
) -> np.ndarray:
    """Check Sampson error in normalized coordinates with current camera intrinsics."""
    x1 = np.column_stack((pts1, np.ones(len(pts1))))
    x2 = np.column_stack((pts2, np.ones(len(pts2))))
    lines2 = x1 @ essential.T
    lines1 = x2 @ essential
    error = np.einsum("ni,ni->n", x2, lines2)
    denom = np.sum(lines1[:, :2] ** 2 + lines2[:, :2] ** 2, axis=1)
    return (denom > 1e-15) & (error**2 <= threshold**2 * denom)


def _count_rotational_inliers(
    p1_inl: np.ndarray, p2_inl: np.ndarray, r_mat: np.ndarray, tol_sq: float,
) -> int:
    """Count normalized correspondences whose pure-rotation reprojection error is <= sqrt(tol_sq)."""
    p1_x = p1_inl[:, 0]
    p1_y = p1_inl[:, 1]
    z = r_mat[2, 0] * p1_x + r_mat[2, 1] * p1_y + r_mat[2, 2]
    front = z > 1e-4
    inv_z = 1.0 / np.where(front, z, 1.0)
    dx = (r_mat[0, 0] * p1_x + r_mat[0, 1] * p1_y + r_mat[0, 2]) * inv_z - p2_inl[:, 0]
    dy = (r_mat[1, 0] * p1_x + r_mat[1, 1] * p1_y + r_mat[1, 2]) * inv_z - p2_inl[:, 1]
    return int(np.count_nonzero(front & (dx * dx + dy * dy <= tol_sq)))


_TRIAD_K_IDS = np.arange(48, dtype=np.int64)


def _triad_rotation_prescreen(
    p1_inl: np.ndarray,
    p2_inl: np.ndarray,
    b1_u: np.ndarray,
    b2_u: np.ndarray,
    tol_sq: float,
    min_cnt: int,
) -> bool:
    """Bounded vectorized 2-ray SO(3) triad check for pure rotations with coherent outliers."""
    n = p1_inl.shape[0]
    if n < 8:
        return False
    # Deterministic strided index pairs avoid per-call RNG construction overhead.
    ia = (_TRIAD_K_IDS * 37) % n
    ib = (ia + 1 + (_TRIAD_K_IDS * 53) % (n - 1)) % n
    u1 = b1_u[ia]
    b1b = b1_u[ib]
    u2 = b2_u[ia]
    b2b = b2_u[ib]
    cos1 = (u1 * b1b).sum(axis=1)
    cos2 = (u2 * b2b).sum(axis=1)
    sin_sq1 = 1.0 - cos1 * cos1
    sin_sq2 = 1.0 - cos2 * cos2
    # |cos(a) - cos(b)| <= sin(theta) * |a - b| keeps angle gating tight across normal 3D views.
    ok = (
        (sin_sq1 >= 0.008)
        & (sin_sq2 >= 0.008)
        & ((cos1 - cos2) ** 2 <= 4.0 * tol_sq * np.maximum(sin_sq1, sin_sq2))
    )
    if int(np.count_nonzero(ok)) < 13:
        return False
    idx = np.flatnonzero(ok)[:8]

    u1 = u1[idx]
    b1b = b1b[idx]
    u2 = u2[idx]
    b2b = b2b[idx]
    # Explicit 3D cross products avoid np.cross dispatch overhead on small arrays.
    v1 = np.empty_like(u1)
    v1[:, 0] = u1[:, 1] * b1b[:, 2] - u1[:, 2] * b1b[:, 1]
    v1[:, 1] = u1[:, 2] * b1b[:, 0] - u1[:, 0] * b1b[:, 2]
    v1[:, 2] = u1[:, 0] * b1b[:, 1] - u1[:, 1] * b1b[:, 0]
    v2 = np.empty_like(u2)
    v2[:, 0] = u2[:, 1] * b2b[:, 2] - u2[:, 2] * b2b[:, 1]
    v2[:, 1] = u2[:, 2] * b2b[:, 0] - u2[:, 0] * b2b[:, 2]
    v2[:, 2] = u2[:, 0] * b2b[:, 1] - u2[:, 1] * b2b[:, 0]
    n1 = np.maximum(np.sqrt((v1 * v1).sum(axis=1)), 1e-12)
    n2 = np.maximum(np.sqrt((v2 * v2).sum(axis=1)), 1e-12)
    v1 = v1 / n1[:, None]
    v2 = v2 / n2[:, None]
    w1 = np.empty_like(u1)
    w1[:, 0] = u1[:, 1] * v1[:, 2] - u1[:, 2] * v1[:, 1]
    w1[:, 1] = u1[:, 2] * v1[:, 0] - u1[:, 0] * v1[:, 2]
    w1[:, 2] = u1[:, 0] * v1[:, 1] - u1[:, 1] * v1[:, 0]
    w2 = np.empty_like(u2)
    w2[:, 0] = u2[:, 1] * v2[:, 2] - u2[:, 2] * v2[:, 1]
    w2[:, 1] = u2[:, 2] * v2[:, 0] - u2[:, 0] * v2[:, 2]
    w2[:, 2] = u2[:, 0] * v2[:, 1] - u2[:, 1] * v2[:, 0]

    rots = (
        u2[:, :, None] * u1[:, None, :]
        + v2[:, :, None] * v1[:, None, :]
        + w2[:, :, None] * w1[:, None, :]
    )
    m = min(n, 24)
    sub = np.linspace(0, n - 1, m, dtype=np.int64)
    s1 = b1_u[sub]
    s2 = b2_u[sub]
    pred = np.einsum("kij,mj->kmi", rots, s1)
    err = ((pred - s2[None, :, :]) ** 2).sum(axis=2)
    sub_hits = (err <= 4.0 * tol_sq).sum(axis=1)
    need = max(4, int(np.ceil(0.45 * m)))
    for k in np.flatnonzero(sub_hits >= need).tolist():
        if _count_rotational_inliers(p1_inl, p2_inl, rots[k], tol_sq) >= min_cnt:
            return True
    return False


def _looks_like_pure_rotation(
    p1_inl: np.ndarray, p2_inl: np.ndarray, r_est: np.ndarray, thresh_norm: float,
) -> bool:
    """Fast pre-screen for zero-baseline / tiny-parallax pairs before expensive RANSAC homography."""
    n = p1_inl.shape[0]
    if n < 8:
        return True
    # _recover_homography_pose requires >= 80% inliers within 1.5 * thresh_norm to classify a pair
    # as panoramic; require >= 65% within 2.0 * thresh_norm here so distant backgrounds or minor
    # baseline parallax (< 2.5 deg) do not trigger redundant RANSAC homography checks.
    tol_sq = (2.0 * thresh_norm) ** 2
    min_cnt = max(8, int(np.ceil(0.65 * n)))
    if _count_rotational_inliers(p1_inl, p2_inl, r_est, tol_sq) >= min_cnt:
        return True
    inv_n1 = 1.0 / np.sqrt(1.0 + p1_inl[:, 0] ** 2 + p1_inl[:, 1] ** 2)
    inv_n2 = 1.0 / np.sqrt(1.0 + p2_inl[:, 0] ** 2 + p2_inl[:, 1] ** 2)
    b1_u = np.column_stack((p1_inl * inv_n1[:, None], inv_n1))
    b2_u = np.column_stack((p2_inl * inv_n2[:, None], inv_n2))
    r_svd = _project_to_so3(b2_u.T @ b1_u)
    if _count_rotational_inliers(p1_inl, p2_inl, r_svd, tol_sq) >= min_cnt:
        return True
    # One trimmed Procrustes step tolerates minor epipolar outliers if the median is tight.
    res_sq = np.sum((b2_u - b1_u @ r_svd.T) ** 2, axis=1)
    med_sq = float(np.median(res_sq))
    if med_sq <= 16.0 * tol_sq:
        trim = res_sq <= max(4.0 * tol_sq, 6.0 * med_sq)
        if np.count_nonzero(trim) >= min_cnt:
            r_trim = _project_to_so3(b2_u[trim].T @ b1_u[trim])
            if _count_rotational_inliers(p1_inl, p2_inl, r_trim, tol_sq) >= min_cnt:
                return True
    # Bounded 2-ray triad fallback recovers pure rotations with coherent outlier clusters
    # that bias the full-set Procrustes SVD past the trim gate.
    return _triad_rotation_prescreen(p1_inl, p2_inl, b1_u, b2_u, tol_sq, min_cnt)


def _recover_single_pair_pose(
    pair: SfMPair,
    norm_xy1: np.ndarray,
    valid1: np.ndarray,
    norm_xy2: np.ndarray,
    valid2: np.ndarray,
    thresh_norm: float,
    min_inlier_num: int,
    *,
    k1: np.ndarray | None = None,
    k2: np.ndarray | None = None,
    distorted: bool = False,
) -> tuple[
    np.ndarray | None, np.ndarray | None, np.ndarray | None, bool,
    np.ndarray | None, np.ndarray | None, str,
]:
    raw_corr = pair.inliers if pair.has_verified_geometry and pair.inliers.size else pair.matches
    if raw_corr.shape[0] < 8:
        return None, None, None, False, None, None, "estimated"

    ok_kp = valid1[raw_corr[:, 0]] & valid2[raw_corr[:, 1]]
    matches = raw_corr[ok_kp]
    if matches.shape[0] < 8:
        return None, None, None, False, None, None, "estimated"

    pts1 = np.ascontiguousarray(norm_xy1[matches[:, 0]], dtype=np.float64)
    pts2 = np.ascontiguousarray(norm_xy2[matches[:, 1]], dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)

    e_best_r: np.ndarray | None = None
    e_best_t: np.ndarray | None = None
    e_best_inl: np.ndarray | None = None
    e_best_mat: np.ndarray | None = None
    e_cnt = 0
    used_retry = False

    is_planar_cfg = pair.config in (
        int(TwoViewConfig.PLANAR),
        int(TwoViewConfig.PANORAMIC),
        int(TwoViewConfig.PLANAR_OR_PANORAMIC),
    )

    if pair.config != int(TwoViewConfig.PANORAMIC):
        if (
            pair.config in (int(TwoViewConfig.CALIBRATED), int(TwoViewConfig.UNCALIBRATED))
            and pair.has_verified_geometry
        ):
            e_raw = pair.E
            if (
                e_raw is None
                and pair.F is not None
                and pair.F.shape == (3, 3)
                and not distorted
                and k1 is not None
                and k2 is not None
                and np.all(np.isfinite(pair.F))
            ):
                e_raw = k2.T @ pair.F @ k1
            stored_essential = _project_to_essential_manifold(e_raw)
            if stored_essential is not None:
                # A stored model is useful only if it still explains nearly all verified matches.
                required = max(min_inlier_num, (9 * len(raw_corr) + 9) // 10)
                inlier_mask = _essential_inliers(stored_essential, pts1, pts2, thresh_norm)
                if np.count_nonzero(inlier_mask) >= required:
                    pose = _recover_essential_pose(
                        stored_essential, pts1, pts2, matches, inlier_mask, eye3,
                    )
                    if pose is not None and len(pose[2]) >= required:
                        rotation, direction, surviving = pose
                        if _looks_like_pure_rotation(
                            norm_xy1[surviving[:, 0]], norm_xy2[surviving[:, 1]], rotation, thresh_norm
                        ):
                            hr, _, hi, pure, hm = _recover_homography_pose(
                                pts1, pts2, matches, thresh_norm
                            )
                            if pure and hi is not None and len(hi) >= int(0.95 * len(surviving)):
                                return hr, None, hi, True, None, hm, "stored"
                        return (
                            rotation, direction, surviving, False, _skew(direction) @ rotation,
                            pair.H, "stored",
                        )

        e_mat, mask, used_retry = _estimate_essential(pts1, pts2, eye3, thresh_norm)
        if e_mat is not None and e_mat.shape == (3, 3) and mask is not None:
            e_proj = _project_to_essential_manifold(e_mat.astype(np.float64))
            if e_proj is not None:
                pose = _recover_essential_pose(e_proj, pts1, pts2, matches, mask.reshape(-1) > 0, eye3)
                if pose is not None:
                    e_best_r, e_best_t, e_best_inl = pose
                    e_best_mat = _skew(e_best_t) @ e_best_r
                    e_cnt = len(e_best_inl)

    source = "retry" if used_retry else "estimated"
    # Check homography when translation is weak, planar was flagged, or the pair
    # passes the fast pure-rotation / near-zero-parallax pre-screen.
    check_homography = (
        used_retry
        or is_planar_cfg
        or e_cnt < max(8, min_inlier_num)
        or (
            e_best_r is not None
            and e_best_inl is not None
            and _looks_like_pure_rotation(
                norm_xy1[e_best_inl[:, 0]], norm_xy2[e_best_inl[:, 1]], e_best_r, thresh_norm
            )
        )
    )
    if check_homography:
        h_r, h_t, h_inl, h_pure_rot, h_mat = _recover_homography_pose(
            pts1, pts2, matches, thresh_norm
        )
        h_cnt = 0 if h_inl is None else int(h_inl.shape[0])
        if h_r is not None and h_inl is not None:
            if h_pure_rot and (
                pair.config == int(TwoViewConfig.PANORAMIC)
                or h_cnt > e_cnt
                or (check_homography and h_cnt >= int(0.95 * e_cnt))
            ):
                return h_r, None, h_inl, True, None, h_mat, source
            if not h_pure_rot and h_t is not None and (
                e_best_r is None or h_cnt > max(e_cnt, int(1.15 * e_cnt) if not is_planar_cfg else e_cnt)
            ):
                return h_r, h_t, h_inl, False, _skew(h_t) @ h_r, h_mat, source

    if e_best_r is not None and e_best_inl is not None:
        return e_best_r, e_best_t, e_best_inl, False, e_best_mat, pair.H, source

    return None, None, None, False, None, None, source


def estimate_relative_poses(
    cameras: list[SfMCamera],
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    pairs: list[SfMPair],
    *,
    max_epipolar_error_px: float = 4.0,
    min_inlier_num: int = 30,
    min_inlier_ratio: float = 0.25,
    max_workers: int | None = None,
    return_undistorted_xy: bool = False,
    cancel_event: Event | None = None,
    progress: Callable[[str], None] | None = None,
    gpu_verifier: ViewGraphVerifier | None = None,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]:
    """Undistort keypoints with forward verification, recover relative poses, and filter weak edges."""
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be positive")
    undist_start = perf_counter()
    undist_xy: list[np.ndarray] = []
    undist_rays: list[np.ndarray] = []
    undist_valid: list[np.ndarray] = []
    def undistort_image(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        check_cancelled(cancel_event)
        img = images[i]
        cam = cameras[img.camera_idx]
        return undistort_keypoints_with_validity(
            cam.model_id, cam.params, keypoints[i]
        )

    for n_xy, rays, valid_kp in map_ordered(undistort_image, range(len(images)), workers=max_workers):
        undist_xy.append(n_xy)
        undist_rays.append(rays)
        undist_valid.append(valid_kp)

    if progress is not None:
        progress(f"[sfm] normalized keypoints for {len(images)} images in {perf_counter() - undist_start:.2f} s")
    valid_indices = [idx for idx, p in enumerate(pairs) if p.valid]

    def worker(p_idx: int):
        check_cancelled(cancel_event)
        pair = pairs[p_idx]
        c1 = cameras[images[pair.idx1].camera_idx]
        c2 = cameras[images[pair.idx2].camera_idx]
        min_f = min(c1.min_focal, c2.min_focal)
        thresh = max_epipolar_error_px / max(min_f, 1.0)
        res = _recover_single_pair_pose(
            pair,
            undist_xy[pair.idx1],
            undist_valid[pair.idx1],
            undist_xy[pair.idx2],
            undist_valid[pair.idx2],
            thresh,
            min_inlier_num,
            k1=c1.intrinsic_matrix(),
            k2=c2.intrinsic_matrix(),
            distorted=(c1.has_nonzero_distortion or c2.has_nonzero_distortion),
        )
        return p_idx, *res

    reused = retried = 0
    retry_example = None
    next_report = perf_counter() + 2.0
    gpu_resolved: set[int] = set()
    if gpu_verifier is not None and valid_indices:
        gpu_resolved = gpu_verifier.verify_stored_essential_pairs(
            cameras,
            images,
            pairs,
            valid_indices,
            undist_xy,
            undist_valid,
            max_epipolar_error_px=max_epipolar_error_px,
            min_inlier_num=min_inlier_num,
            cancel_event=cancel_event,
        )
        reused += len(gpu_resolved)

    remaining_indices = (
        [idx for idx in valid_indices if idx not in gpu_resolved]
        if gpu_resolved
        else valid_indices
    )
    results = map_ordered(worker, remaining_indices, workers=max_workers, chunk_size=64)
    done_offset = len(gpu_resolved)
    for done, result in enumerate(results, 1 + done_offset):
        p_idx, r_mat, t_vec, inl, is_pure_rot, e_mat, h_mat, source = result
        pair = pairs[p_idx]
        reused += source == "stored"
        if source == "retry":
            retried += 1
            if retry_example is None:
                retry_example = (images[pair.idx1].name, images[pair.idx2].name)
        now = perf_counter()
        if progress is not None and now >= next_report:
            progress(f"[sfm] estimated relative poses for {done}/{len(valid_indices)} pairs")
            next_report = now + 2.0
        if r_mat is None or inl is None:
            pair.valid = False
            continue
        pair.rel_rotation = r_mat
        pair.rel_translation = t_vec
        pair.is_pure_rotation = bool(is_pure_rot)
        pair.inliers = inl
        pair.has_verified_geometry = True
        pair.E = e_mat
        pair.H = h_mat
        if is_pure_rot:
            pair.config = int(TwoViewConfig.PANORAMIC)
        elif source == "stored":
            pair.config = int(TwoViewConfig.CALIBRATED)

    if progress is not None:
        progress(f"[sfm] relative poses reused validated essential matrices for {reused}/{len(valid_indices)} pairs")
    if progress is not None and retry_example is not None:
        progress(f"[sfm] retried {retried} pairs after OpenCV solvePoly degeneracy "
                 f"(first: {retry_example[0]!r}, {retry_example[1]!r})")
    filter_inlier_num(pairs, min_inlier_num=min_inlier_num)
    filter_inlier_ratio(pairs, min_inlier_ratio=min_inlier_ratio)
    if return_undistorted_xy:
        return undist_xy, undist_rays
    return undist_rays


def filter_inlier_num(pairs: list[SfMPair], *, min_inlier_num: int = 30) -> int:
    removed = 0
    for pair in pairs:
        if pair.valid and pair.inliers.shape[0] < min_inlier_num:
            pair.valid = False
            removed += 1
    return removed


def filter_inlier_ratio(pairs: list[SfMPair], *, min_inlier_ratio: float = 0.25) -> int:
    """Invalidate pairs whose pose keeps too small a fraction of the correspondences it started from.

    The reference set is the geometrically verified correspondences when the pair has them, so a
    strong pair is not penalized for the outliers in the (much larger) putative match set. Pairs
    without verified geometry fall back to the raw match count.
    """
    removed = 0
    for pair in pairs:
        if not pair.valid:
            continue
        verified = int(pair.verified_matches.shape[0])
        denom = verified if verified > 0 else max(
            int(pair.raw_match_count),
            int(pair.raw_matches.shape[0]),
            int(pair.matches.shape[0]),
            1,
        )
        if (pair.inliers.shape[0] / denom) < min_inlier_ratio:
            pair.valid = False
            removed += 1
    return removed


def filter_rotations(
    pairs: list[SfMPair],
    cam_rotations: np.ndarray,
    registered_mask: np.ndarray,
    *,
    max_angle_deg: float = 10.0,
) -> int:
    """Invalidate pairs whose relative rotation disagrees with global rotations by > max_angle_deg."""
    active_idx = [
        idx
        for idx, p in enumerate(pairs)
        if p.valid
        and p.rel_rotation is not None
        and registered_mask[p.idx1]
        and registered_mask[p.idx2]
    ]
    if not active_idx:
        return 0

    i1 = np.array([pairs[idx].idx1 for idx in active_idx], dtype=np.int64)
    i2 = np.array([pairs[idx].idx2 for idx in active_idx], dtype=np.int64)
    rels = np.stack([pairs[idx].rel_rotation for idx in active_idx], axis=0)
    errs = compute_relative_rotation_errors_deg(cam_rotations, i1, i2, rels)

    removed = 0
    for local_i, idx in enumerate(active_idx):
        if not np.isfinite(errs[local_i]) or errs[local_i] > max_angle_deg:
            pairs[idx].valid = False
            removed += 1
    return removed


def _view_graph_components(
    num_images: int, pairs: list[SfMPair], *, require_translation: bool = False,
) -> list[tuple[np.ndarray, list[SfMPair]]]:
    """Group valid pose edges and their views without changing the graph."""
    adj: list[list[int]] = [[] for _ in range(num_images)]
    active_pairs: list[SfMPair] = []
    for pair in pairs:
        if not pair.valid or pair.rel_rotation is None:
            continue
        if require_translation and (pair.is_pure_rotation or pair.rel_translation is None):
            continue
        adj[pair.idx1].append(pair.idx2)
        adj[pair.idx2].append(pair.idx1)
        active_pairs.append(pair)

    labels = np.full(num_images, -1, dtype=np.int64)
    components: list[tuple[np.ndarray, list[SfMPair]]] = []
    for start in range(num_images):
        if labels[start] >= 0 or not adj[start]:
            continue
        label = len(components)
        views = []
        queue = deque([start])
        labels[start] = label
        while queue:
            u = queue.popleft()
            views.append(u)
            for v in adj[u]:
                if labels[v] < 0:
                    labels[v] = label
                    queue.append(v)
        components.append((np.array(sorted(views), dtype=np.int64), []))

    for pair in active_pairs:
        components[labels[pair.idx1]][1].append(pair)
    return components


def keep_largest_connected_component(
    num_images: int,
    pairs: list[SfMPair],
    *,
    require_translation: bool = False,
) -> np.ndarray:
    """Keep only valid pairs inside the largest connected component."""
    components = _view_graph_components(num_images, pairs, require_translation=require_translation)
    reg_mask = np.zeros(num_images, dtype=bool)
    if components:
        views, _ = max(components, key=lambda group: group[0].size)
        reg_mask[views] = True
    for pair in pairs:
        if pair.valid and not (reg_mask[pair.idx1] and reg_mask[pair.idx2]):
            pair.valid = False
    return reg_mask
