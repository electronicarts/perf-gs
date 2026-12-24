# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Single-camera Global Positioning via double-Schur Levenberg-Marquardt and matrix-free PCG.

First-principles formulation and conditioning rationale:
- Given fixed camera orientations R_i in SO(3) and unit world bearing vectors
  d_k = R_{i_k}^T * (u_k / ||u_k||_2), each camera-landmark observation k models the
  chordal direction residual
      r_k(c_{i_k}, X_{p_k}, s_k) = gamma_k * (d_k - s_k * (X_{p_k} - c_{i_k})),
  where s_k > 0 is the inverse Euclidean camera-to-point range 1 / ||X_{p_k} - c_{i_k}||_2
  (related to axial camera depth z_k by s_k = u_{hat,k,z} / z_k).
- Under Huber IRLS weights w_k, the Gauss-Newton normal equations are separable across
  scalar free scales s_k and 3x3 point blocks X_p. We eliminate delta_s_k analytically
  per observation (producing rank-1 modified 3x3 isotropic blocks E_k = a_k I_3 - q_k q_k^T),
  then eliminate 3D points via SPD-preserving 3x3 truncated LDL^T point Schur complements,
  leaving a compact 3*N_c camera system solved matrix-free by Block-Jacobi PCG.
- Damping design: LM diagonal damping lambda * max(diag, diag_floor) is applied at each
  Schur elimination stage (post-scale elimination on V_p and U_i) so every eliminated block
  remains strictly well-conditioned in float32 even when rays are nearly collinear.
- Gauge and scale conditioning: each connected component of the bipartite camera-point
  visibility graph receives a 3D translation anchor on its highest-degree camera, and
  coordinates are centered and scaled to median unit radius for uniform float32 dynamic range.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from threading import Event

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm.buffers import (
    MAX_CSR_ELEMENTS,
    GlobalPositioningBuffers,
    allocate_global_positioning_buffers,
    linear_thread_count_256,
    pack_vec3_as_float4,
    reduction_block_count,
    unpack_float4_vec3,
    unpack_float_1d,
    upload_problem_buffers,
    workgroup_thread_count_256,
)
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.graph import bipartite_components

_LAMBDA_MIN = 1e-9
_LAMBDA_MAX = 1e10
_ZERO_COST_TOL = 1e-11
_RAY_NORM_MIN = 1e-8
_ROTATION_ORTHO_TOL = 1e-2


@dataclass(frozen=True)
class GlobalPositioningConfig:
    """Hyperparameters for single-camera Global Positioning."""

    huber_delta: float = 0.1
    max_iterations: int = 100
    function_tolerance: float = 5e-4
    pcg_tolerance: float = 1e-5
    pcg_max_iterations: int = 128
    pcg_check_interval: int = 8
    pcg_inexact_lm: bool = True
    initial_lambda: float = 1e-3
    anchor_weight: float = 1.0
    diag_floor: float = 1e-6
    min_scale: float = 1e-4
    max_scale: float = 1e4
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
        if self.anchor_weight <= 0.0 or not np.isfinite(self.anchor_weight):
            raise ValueError("anchor_weight must be finite and > 0")
        if self.diag_floor <= 0.0 or not np.isfinite(self.diag_floor):
            raise ValueError("diag_floor must be finite and > 0")
        if self.min_scale <= 0.0 or self.max_scale < self.min_scale:
            raise ValueError("require 0 < min_scale <= max_scale")
        if not (np.isfinite(self.min_scale) and np.isfinite(self.max_scale)):
            raise ValueError("min_scale and max_scale must be finite")
        if self.step_tolerance < 0.0 or not np.isfinite(self.step_tolerance):
            raise ValueError("step_tolerance must be finite and >= 0")


@dataclass(frozen=True)
class ObservationCSR:
    """Deterministic point-sorted observation layout and dual camera CSR index."""

    num_cameras: int
    num_points: int
    num_observations: int
    anchor_cam: int
    perm: np.ndarray
    inv_perm: np.ndarray
    cam_indices: np.ndarray
    pt_indices: np.ndarray
    pt_offsets: np.ndarray
    cam_offsets: np.ndarray
    cam_obs_indices: np.ndarray


@dataclass(frozen=True)
class CoordinateNormalization:
    """Similarity transform mapping world positions to centered O(1) solver coordinates."""

    center: np.ndarray
    scale: float


@dataclass
class GlobalPositioningResult:
    """Optimized world-space camera centers, 3D points, observation inverse scales, and poses."""

    cam_centers: np.ndarray
    pt_positions: np.ndarray
    obs_scales: np.ndarray
    world2cam_t: np.ndarray
    world2cam: np.ndarray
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
    pcg_dispatched_iterations: int = 0


def axial_depth_to_gp_inverse_range(cam_rays: np.ndarray, axial_depths: np.ndarray) -> np.ndarray:
    """Convert camera-frame axial depths z_k > 0 to GP inverse Euclidean ranges s_k = u_hat_z / z_k."""
    depths = _require_finite_array(axial_depths, "axial_depths", np.float64)
    if depths.ndim != 1:
        raise ValueError(f"axial_depths must be 1D, got {depths.shape}")
    if np.any(depths <= 0.0):
        raise ValueError("axial_depths must be strictly positive")
    u_hat = _normalize_rays(cam_rays, "cam_rays", depths.shape[0])
    if np.any(u_hat[:, 2] <= 1e-6):
        raise ValueError("cam_rays must have positive forward camera z components for axial depth conversion")
    return u_hat[:, 2] / depths


def gp_inverse_range_to_axial_inv_depth(cam_rays: np.ndarray, inv_ranges: np.ndarray) -> np.ndarray:
    """Convert GP inverse Euclidean ranges s_k = 1 / ||X - c|| to axial inverse depths 1 / z_k."""
    scales = _require_finite_array(inv_ranges, "inv_ranges", np.float64)
    if scales.ndim != 1:
        raise ValueError(f"inv_ranges must be 1D, got {scales.shape}")
    if np.any(scales <= 0.0):
        raise ValueError("inv_ranges must be strictly positive")
    u_hat = _normalize_rays(cam_rays, "cam_rays", scales.shape[0])
    if np.any(u_hat[:, 2] <= 1e-6):
        raise ValueError("cam_rays must have positive forward camera z components for axial depth conversion")
    return scales / u_hat[:, 2]


def find_observation_components(
    num_cameras: int,
    num_points: int,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, list[int]]:
    """Find connected components of the bipartite camera-point visibility graph.

    Returns ``(num_components, cam_comp, pt_comp, anchor_cams)`` where isolated 0-degree
    cameras receive ``cam_comp[i] == -1`` unless anchored individually, and ``anchor_cams``
    lists the highest-degree camera in each active observation component (plus each isolated
    camera so standalone solves have no unanchored gauge block).
    """
    cam_indices = np.asarray(cam_indices, dtype=np.int64)
    pt_indices = np.asarray(pt_indices, dtype=np.int64)
    cam_deg = np.bincount(cam_indices, minlength=num_cameras)
    pt_deg = np.bincount(pt_indices, minlength=num_points)
    _, cam_labels, pt_labels = bipartite_components(
        num_cameras, num_points, cam_indices, pt_indices,
    )

    # Order components by descending total camera observations, breaking ties by lowest
    # camera index. Every camera belongs to a component, isolated cameras included.
    labels, first_cam = np.unique(cam_labels, return_index=True)
    total_obs = np.bincount(cam_labels, weights=cam_deg)[labels]
    ranking = np.lexsort((first_cam, -total_obs))
    label_to_id = np.full(int(max(cam_labels.max(), pt_labels.max(initial=0))) + 1, -1, np.int32)
    label_to_id[labels[ranking]] = np.arange(labels.size, dtype=np.int32)
    cam_comp = label_to_id[cam_labels]
    pt_comp = np.where(pt_deg > 0, label_to_id[pt_labels], -1).astype(np.int32)

    # Anchor: highest-degree camera per component, lowest index on ties.
    by_comp = np.lexsort((np.arange(num_cameras), -cam_deg, cam_comp))
    first_in_comp = np.flatnonzero(np.concatenate(([True], np.diff(cam_comp[by_comp]) != 0)))
    anchors = by_comp[first_in_comp].tolist()
    return int(labels.size), cam_comp, pt_comp, anchors


def world2cam_translations(cam_rotations: np.ndarray, cam_centers: np.ndarray) -> np.ndarray:
    """Compute world-to-camera translations t_i = -R_i * c_i of shape (N_c, 3)."""
    rot = _require_finite_array(cam_rotations, "cam_rotations", np.float64)
    centers = _require_finite_array(cam_centers, "cam_centers", np.float64)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or rot.shape[0] < 1:
        raise ValueError(f"cam_rotations must have shape (N_c, 3, 3) with N_c >= 1, got {rot.shape}")
    if centers.shape != (rot.shape[0], 3):
        raise ValueError(f"cam_centers shape {centers.shape} does not match ({rot.shape[0]}, 3)")
    _validate_rotations_so3(rot)
    return -np.einsum("nij,nj->ni", rot, centers)


def world2cam_matrices(cam_rotations: np.ndarray, cam_centers: np.ndarray) -> np.ndarray:
    """Build (N_c, 4, 4) row-major world-to-camera extrinsics [[R_i, -R_i * c_i], [0, 0, 0, 1]]."""
    t = world2cam_translations(cam_rotations, cam_centers)
    rot = np.asarray(cam_rotations, dtype=np.float64)
    n = rot.shape[0]
    mats = np.zeros((n, 4, 4), dtype=np.float64)
    mats[:, :3, :3] = rot
    mats[:, :3, 3] = t
    mats[:, 3, 3] = 1.0
    return mats


def cam_rays_to_world_rays(
    cam_rotations: np.ndarray,
    cam_indices: np.ndarray,
    cam_rays: np.ndarray,
) -> np.ndarray:
    """Convert camera-frame bearing vectors u_k to unit world rays d_k = R_{i_k}^T * normalize(u_k)."""
    rot = _require_finite_array(cam_rotations, "cam_rotations", np.float64)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or rot.shape[0] < 1:
        raise ValueError(f"cam_rotations must have shape (N_c, 3, 3) with N_c >= 1, got {rot.shape}")
    _validate_rotations_so3(rot)

    idx = _validate_index_array(cam_indices, "cam_indices", rot.shape[0])
    u_hat = _normalize_rays(cam_rays, "cam_rays", idx.shape[0])
    d_world = np.einsum("kji,kj->ki", rot[idx], u_hat)
    return _normalize_rays(d_world, "world_rays", idx.shape[0])


def build_observation_csr(
    num_cameras: int,
    num_points: int,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
) -> ObservationCSR:
    """Sort observations deterministically by (pt_idx, cam_idx) and build point/camera CSR arrays."""
    if num_cameras < 1:
        raise ValueError(f"num_cameras must be >= 1, got {num_cameras}")
    if num_points < 1:
        raise ValueError(f"num_points must be >= 1, got {num_points}")

    cam_idx = _validate_index_array(cam_indices, "cam_indices", num_cameras)
    pt_idx = _validate_index_array(pt_indices, "pt_indices", num_points)
    if cam_idx.shape != pt_idx.shape:
        raise ValueError(f"cam_indices shape {cam_idx.shape} != pt_indices shape {pt_idx.shape}")

    num_obs = int(cam_idx.shape[0])
    if num_obs >= MAX_CSR_ELEMENTS:
        raise ValueError(f"num_observations ({num_obs}) exceeds uint32 CSR capacity {MAX_CSR_ELEMENTS}")
    orig_order = np.arange(num_obs, dtype=np.int64)
    perm = np.lexsort((orig_order, cam_idx, pt_idx))
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = orig_order

    sorted_cam = cam_idx[perm].astype(np.uint32, copy=False)
    sorted_pt = pt_idx[perm].astype(np.uint32, copy=False)

    pt_counts = np.bincount(sorted_pt, minlength=num_points).astype(np.uint32)
    pt_offsets = np.empty(num_points + 1, dtype=np.uint32)
    pt_offsets[0] = 0
    np.cumsum(pt_counts, dtype=np.uint32, out=pt_offsets[1:])

    cam_counts = np.bincount(sorted_cam, minlength=num_cameras).astype(np.uint32)
    cam_offsets = np.empty(num_cameras + 1, dtype=np.uint32)
    cam_offsets[0] = 0
    np.cumsum(cam_counts, dtype=np.uint32, out=cam_offsets[1:])

    cam_obs_indices = np.argsort(sorted_cam, kind="stable").astype(np.uint32)
    anchor_cam = int(np.argmax(cam_counts))

    return ObservationCSR(
        num_cameras=num_cameras,
        num_points=num_points,
        num_observations=num_obs,
        anchor_cam=anchor_cam,
        perm=perm,
        inv_perm=inv_perm,
        cam_indices=sorted_cam,
        pt_indices=sorted_pt,
        pt_offsets=pt_offsets,
        cam_offsets=cam_offsets,
        cam_obs_indices=cam_obs_indices,
    )


def normalize_coordinates(
    cam_centers: np.ndarray,
    pt_positions: np.ndarray,
    num_observations: int,
    *,
    obs_scales: np.ndarray | None = None,
    scale_fixed: np.ndarray | None = None,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CoordinateNormalization]:
    """Center initial positions and scale by median characteristic radius (rescaling inverse scales)."""
    cams = _require_finite_array(cam_centers, "cam_centers", np.float64)
    pts = _require_finite_array(pt_positions, "pt_positions", np.float64)
    if cams.ndim != 2 or cams.shape[1] != 3 or cams.shape[0] < 1:
        raise ValueError(f"cam_centers must have shape (N_c, 3) with N_c >= 1, got {cams.shape}")
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"pt_positions must have shape (N_p, 3) with N_p >= 1, got {pts.shape}")
    if num_observations < 1:
        raise ValueError(f"num_observations must be >= 1, got {num_observations}")

    fixed_mask = _validate_scale_fixed(scale_fixed, num_observations)
    if obs_scales is None and np.any(fixed_mask):
        raise ValueError("init_obs_scales is required when scale_fixed contains fixed entries")

    all_pos = np.concatenate([cams, pts], axis=0)
    center = np.median(all_pos, axis=0)
    radii = np.linalg.norm(all_pos - center[None, :], axis=1)
    med_radius = float(np.median(radii))
    if med_radius > 1e-6:
        scale = med_radius
    else:
        rms_radius = float(np.sqrt(np.mean(radii * radii)))
        scale = rms_radius if rms_radius > 1e-6 else 1.0

    norm_cams = (cams - center[None, :]) / scale
    norm_pts = (pts - center[None, :]) / scale

    if obs_scales is None:
        norm_scales = np.full(num_observations, np.clip(1.0, min_scale, max_scale), dtype=np.float64)
    else:
        raw_scales = _require_finite_array(obs_scales, "obs_scales", np.float64)
        if raw_scales.shape != (num_observations,):
            raise ValueError(
                f"obs_scales shape {raw_scales.shape} != ({num_observations},)"
            )
        if np.any(raw_scales <= 0.0):
            raise ValueError("obs_scales must be strictly positive")
        norm_scales = raw_scales * scale
        free_mask = ~fixed_mask
        if np.any(free_mask):
            norm_scales[free_mask] = np.clip(norm_scales[free_mask], min_scale, max_scale)

    return norm_cams, norm_pts, norm_scales, CoordinateNormalization(center=center, scale=scale)


def denormalize_coordinates(
    norm_cam_centers: np.ndarray,
    norm_pt_positions: np.ndarray,
    norm_obs_scales: np.ndarray,
    normalization: CoordinateNormalization,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restore world-space camera centers, 3D points, and inverse observation scales."""
    scale = normalization.scale
    center = normalization.center[None, :]
    cam_centers = np.asarray(norm_cam_centers, dtype=np.float64) * scale + center
    pt_positions = np.asarray(norm_pt_positions, dtype=np.float64) * scale + center
    obs_scales = np.asarray(norm_obs_scales, dtype=np.float64) / scale
    return cam_centers, pt_positions, obs_scales


def _require_finite_array(arr, name: str, dtype) -> np.ndarray:
    out = np.asarray(arr, dtype=dtype)
    if out.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return out


def _validate_index_array(indices, name: str, upper_bound: int) -> np.ndarray:
    raw = np.asarray(indices)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {raw.shape}")
    if not (np.issubdtype(raw.dtype, np.integer) or raw.dtype == np.bool_):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must have an integer dtype, not bool")
    idx = raw.astype(np.int64, copy=False)
    if int(idx.min()) < 0 or int(idx.max()) >= upper_bound:
        raise ValueError(f"{name} out of bounds [0, {upper_bound})")
    return idx


def _validate_scale_fixed(scale_fixed: np.ndarray | None, num_observations: int) -> np.ndarray:
    if scale_fixed is None:
        return np.zeros(num_observations, dtype=bool)
    raw = np.asarray(scale_fixed)
    if raw.shape != (num_observations,):
        raise ValueError(f"scale_fixed shape {raw.shape} != ({num_observations},)")
    if raw.dtype == np.bool_:
        return raw.copy()
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"scale_fixed must be bool or integer {{0, 1}}, got {raw.dtype}")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("scale_fixed integer entries must be 0 or 1")
    return raw.astype(bool)


def _validate_rotations_so3(rot: np.ndarray) -> None:
    rt_r = np.einsum("nji,njk->nik", rot, rot)
    ortho_err = float(np.max(np.abs(rt_r - np.eye(3, dtype=np.float64)[None, :, :])))
    if ortho_err > _ROTATION_ORTHO_TOL:
        raise ValueError(f"cam_rotations are not orthogonal (max |R^T R - I| = {ortho_err:.3e})")
    dets = np.linalg.det(rot)
    if np.any(dets <= 0.5):
        raise ValueError("cam_rotations must have determinant +1 in SO(3)")


def _normalize_rays(rays, name: str, expected_len: int) -> np.ndarray:
    arr = _require_finite_array(rays, name, np.float64)
    if arr.shape != (expected_len, 3):
        raise ValueError(f"{name} must have shape ({expected_len}, 3), got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= _RAY_NORM_MIN):
        raise ValueError(f"{name} contains zero or near-zero degenerate ray vectors")
    return arr / norms[:, None]


def make_shader_params(
    *,
    num_cameras: int,
    num_points: int,
    num_observations: int,
    anchor_cam: int,
    anchor_origin: np.ndarray,
    config: GlobalPositioningConfig,
    lambda_val: float,
) -> dict:
    """Build the uniform GlobalPosParams dictionary for kernel dispatch."""
    ax, ay, az = (float(anchor_origin[0]), float(anchor_origin[1]), float(anchor_origin[2]))
    return {
        "anchor_origin": spy.float4(ax, ay, az, 0.0),
        "num_cameras": int(num_cameras),
        "num_points": int(num_points),
        "num_observations": int(num_observations),
        "anchor_cam": int(anchor_cam),
        "huber_delta": float(config.huber_delta),
        "lambda_val": float(lambda_val),
        "anchor_weight": float(config.anchor_weight),
        "diag_floor": float(config.diag_floor),
        "min_scale": float(config.min_scale),
        "max_scale": float(config.max_scale),
        "pad0": 0.0,
        "pad1": 0.0,
    }


class GlobalPositioner(ComputePass):
    """Single-camera Global Positioning compute pass on SlangPy."""

    KERNELS = {
        "evaluate_cost_blocks": ("sfm/global_positioning.slang", "evaluateCostBlocks"),
        "reduce_cost_blocks": ("sfm/global_positioning.slang", "reduceCostBlocks"),
        "eliminate_scales": ("sfm/global_positioning.slang", "eliminateScales"),
        "assemble_points": ("sfm/global_positioning.slang", "assemblePoints"),
        "assemble_cameras": ("sfm/global_positioning.slang", "assembleCameras"),
        "pcg_scatter_wt_p": ("sfm/global_positioning.slang", "pcgScatterPointWtP"),
        "pcg_gather_sp": ("sfm/global_positioning.slang", "pcgGatherCameraSp"),
        "pcg_dot_blocks": ("sfm/global_positioning.slang", "pcgDotBlocks"),
        "pcg_reduce_scalar": ("sfm/global_positioning.slang", "pcgReduceScalar"),
        "pcg_dot_reduce_single": ("sfm/global_positioning.slang", "pcgDotAndReduceSingle"),
        "pcg_update_dc_rz": ("sfm/global_positioning.slang", "pcgUpdateDcRZ"),
        "pcg_update_p": ("sfm/global_positioning.slang", "pcgUpdateP"),
        "apply_camera_step": ("sfm/global_positioning.slang", "applyCameraStep"),
        "recover_points": ("sfm/global_positioning.slang", "recoverPoints"),
        "recover_scales_trial": (
            "sfm/global_positioning.slang",
            "recoverScalesAndEvaluateTrialBlocks",
        ),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        config: GlobalPositioningConfig | None = None,
    ) -> None:
        super().__init__(commands, kernels)
        self._kernels_lib = kernels
        self.config = config if config is not None else GlobalPositioningConfig()

    @classmethod
    def create(
        cls,
        device: spy.Device,
        config: GlobalPositioningConfig | None = None,
        *,
        gpu_lock: contextlib.AbstractContextManager | None = None,
    ) -> GlobalPositioner:
        """Create a standalone GlobalPositioner bound to ``device``."""
        runtime = GpuRuntime(device, gpu_lock=gpu_lock)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device)
        return cls(commands, kernels, config=config)

    def record_evaluate_cost(
        self,
        buffers: GlobalPositioningBuffers,
        params: dict,
        obs_blocks: int,
    ) -> None:
        """Record deterministic Huber + anchor cost evaluation for the active iterate."""
        self._dispatch(
            self._k.evaluate_cost_blocks,
            "gp_eval_cost_blocks",
            thread_count=[obs_blocks * 256, 1, 1],
            cam_centers=buffers.cam_centers.storage,
            pt_positions=buffers.pt_positions.storage,
            obs_dirs=buffers.obs_dirs.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_scales=buffers.obs_scales.storage,
            cost_partials=buffers.cost_partials.storage,
            params=params,
            num_blocks=obs_blocks,
        )
        self._dispatch(
            self._k.reduce_cost_blocks,
            "gp_reduce_cost_blocks",
            thread_count=[256, 1, 1],
            cost_partials=buffers.cost_partials.storage,
            eval_cam_centers=buffers.cam_centers.storage,
            cur_cam_centers=buffers.cam_centers.storage,
            pcg_dc=buffers.pcg_dc.storage,
            extra_anchors=buffers.extra_anchors.storage,
            cost_out=buffers.cost_out.storage,
            params=params,
            num_blocks=obs_blocks,
            include_pred=0,
        )

    def record_assemble_schur(
        self,
        buffers: GlobalPositioningBuffers,
        params: dict,
        cam_dot_blocks: int,
        tol_sq: float,
    ) -> None:
        """Record double Schur elimination (scales -> points -> cameras) and PCG initialization."""
        self._dispatch(
            self._k.eliminate_scales,
            "gp_eliminate_scales",
            thread_count=linear_thread_count_256(buffers.num_observations),
            cam_centers=buffers.cam_centers.storage,
            pt_positions=buffers.pt_positions.storage,
            obs_dirs=buffers.obs_dirs.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_scales=buffers.obs_scales.storage,
            obs_E=buffers.obs_E.storage,
            obs_b=buffers.obs_b.storage,
            obs_elim=buffers.obs_elim.storage,
            params=params,
        )
        self._dispatch(
            self._k.assemble_points,
            "gp_assemble_points",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_E=buffers.obs_E.storage,
            obs_b=buffers.obs_b.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pt_b=buffers.pt_b.storage,
            pt_V_inv_b=buffers.pt_V_inv_b.storage,
            params=params,
        )
        self._dispatch(
            self._k.assemble_cameras,
            "gp_assemble_cameras",
            thread_count=workgroup_thread_count_256(buffers.num_cameras),
            cam_offsets=buffers.cam_offsets.storage,
            cam_obs_indices=buffers.cam_obs_indices.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_E=buffers.obs_E.storage,
            obs_b=buffers.obs_b.storage,
            pt_V_inv_b=buffers.pt_V_inv_b.storage,
            cam_centers=buffers.cam_centers.storage,
            extra_anchors=buffers.extra_anchors.storage,
            cam_U=buffers.cam_U.storage,
            cam_U_inv=buffers.cam_U_inv.storage,
            cam_b_schur=buffers.cam_b_schur.storage,
            pcg_dc=buffers.pcg_dc.storage,
            pcg_r=buffers.pcg_r.storage,
            pcg_z=buffers.pcg_z.storage,
            pcg_p=buffers.pcg_p.storage,
            params=params,
        )
        self._record_pcg_dot_and_scalar(
            buffers, buffers.pcg_r, buffers.pcg_z, cam_dot_blocks, tol_sq, mode=0,
        )

    def _record_pcg_dot_and_scalar(
        self, buffers: GlobalPositioningBuffers, vec_a: spy.NDBuffer, vec_b: spy.NDBuffer,
        cam_dot_blocks: int, tol_sq: float, *, mode: int,
    ) -> None:
        dot_marker, reduce_marker = (
            ("gp_pcg_init_rz_blocks", "gp_pcg_init_rz_reduce"),
            ("gp_pcg_pq_blocks", "gp_pcg_alpha"),
            ("gp_pcg_rz_blocks", "gp_pcg_beta"),
        )[mode]
        if cam_dot_blocks == 1:
            self._dispatch(
                self._k.pcg_dot_reduce_single,
                f"{reduce_marker}_single",
                thread_count=[256, 1, 1],
                vec_a=vec_a.storage, vec_b=vec_b.storage,
                dot_partials=buffers.dot_partials.storage, pcg_scalars=buffers.pcg_scalars.storage,
                tol_sq=(-1.0 if mode == 0 else tol_sq), num_cameras=buffers.num_cameras,
                mode=mode,
            )
            return
        self._dispatch(
            self._k.pcg_dot_blocks, dot_marker,
            thread_count=[cam_dot_blocks * 256, 1, 1],
            vec_a=vec_a.storage, vec_b=vec_b.storage,
            pcg_scalars=buffers.pcg_scalars.storage, tol_sq=(-1.0 if mode == 0 else tol_sq),
            dot_partials=buffers.dot_partials.storage, num_cameras=buffers.num_cameras,
            num_blocks=cam_dot_blocks,
        )
        self._dispatch(
            self._k.pcg_reduce_scalar, reduce_marker,
            thread_count=[256, 1, 1], dot_partials=buffers.dot_partials.storage,
            pcg_scalars=buffers.pcg_scalars.storage, num_blocks=cam_dot_blocks,
            mode=mode, tol_sq=tol_sq,
        )

    def record_apply_schur_operator(
        self, buffers: GlobalPositioningBuffers, *, tol_sq: float = -1.0,
    ) -> None:
        """Record matrix-free multiplication pcg_q = S * pcg_p = U * p - W * V^-1 * W^T * p."""
        self._dispatch(
            self._k.pcg_scatter_wt_p,
            "gp_pcg_scatter_wtp",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_E=buffers.obs_E.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            pcg_p=buffers.pcg_p.storage,
            pt_temp=buffers.pt_temp.storage,
            num_points=buffers.num_points,
        )
        self._dispatch(
            self._k.pcg_gather_sp,
            "gp_pcg_gather_sp",
            thread_count=workgroup_thread_count_256(buffers.num_cameras),
            cam_offsets=buffers.cam_offsets.storage,
            cam_obs_indices=buffers.cam_obs_indices.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_E=buffers.obs_E.storage,
            cam_U=buffers.cam_U.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            pcg_p=buffers.pcg_p.storage,
            pt_temp=buffers.pt_temp.storage,
            pcg_q=buffers.pcg_q.storage,
            num_cameras=buffers.num_cameras,
        )

    def record_pcg_step(
        self,
        buffers: GlobalPositioningBuffers,
        cam_dot_blocks: int,
        tol_sq: float,
    ) -> None:
        """Record one matrix-free Block-Jacobi PCG iteration."""
        cam_threads = linear_thread_count_256(buffers.num_cameras)
        self.record_apply_schur_operator(buffers, tol_sq=tol_sq)
        self._record_pcg_dot_and_scalar(
            buffers, buffers.pcg_p, buffers.pcg_q, cam_dot_blocks, tol_sq, mode=1,
        )
        self._dispatch(
            self._k.pcg_update_dc_rz,
            "gp_pcg_update_dcrz",
            thread_count=cam_threads,
            cam_U_inv=buffers.cam_U_inv.storage,
            pcg_p=buffers.pcg_p.storage,
            pcg_q=buffers.pcg_q.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            pcg_dc=buffers.pcg_dc.storage,
            pcg_r=buffers.pcg_r.storage,
            pcg_z=buffers.pcg_z.storage,
            num_cameras=buffers.num_cameras,
        )
        self._record_pcg_dot_and_scalar(
            buffers, buffers.pcg_r, buffers.pcg_z, cam_dot_blocks, tol_sq, mode=2,
        )
        self._dispatch(
            self._k.pcg_update_p,
            "gp_pcg_update_p",
            thread_count=cam_threads,
            pcg_z=buffers.pcg_z.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            pcg_p=buffers.pcg_p.storage,
            num_cameras=buffers.num_cameras,
            tol_sq=tol_sq,
        )

    def record_recover_and_evaluate_trial(
        self,
        buffers: GlobalPositioningBuffers,
        params: dict,
        obs_blocks: int,
    ) -> None:
        """Record recovery of trial (c, X, s), trial Huber cost, and quadratic predicted reduction."""
        self._dispatch(
            self._k.apply_camera_step,
            "gp_apply_camera_step",
            thread_count=linear_thread_count_256(buffers.num_cameras),
            cam_centers=buffers.cam_centers.storage,
            pcg_dc=buffers.pcg_dc.storage,
            trial_cam_centers=buffers.trial_cam_centers.storage,
            num_cameras=buffers.num_cameras,
        )
        self._dispatch(
            self._k.recover_points,
            "gp_recover_points",
            thread_count=linear_thread_count_256(buffers.num_points),
            pt_offsets=buffers.pt_offsets.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_E=buffers.obs_E.storage,
            pt_V_inv=buffers.pt_V_inv.storage,
            pt_b=buffers.pt_b.storage,
            pcg_dc=buffers.pcg_dc.storage,
            pt_positions=buffers.pt_positions.storage,
            pt_dx=buffers.pt_dx.storage,
            trial_pt_positions=buffers.trial_pt_positions.storage,
            num_points=buffers.num_points,
        )
        self._dispatch(
            self._k.recover_scales_trial,
            "gp_recover_scales_trial",
            thread_count=[obs_blocks * 256, 1, 1],
            cam_centers=buffers.cam_centers.storage,
            trial_cam_centers=buffers.trial_cam_centers.storage,
            pcg_dc=buffers.pcg_dc.storage,
            pt_positions=buffers.pt_positions.storage,
            trial_pt_positions=buffers.trial_pt_positions.storage,
            pt_dx=buffers.pt_dx.storage,
            obs_dirs=buffers.obs_dirs.storage,
            obs_meta=buffers.obs_meta.storage,
            obs_scales=buffers.obs_scales.storage,
            obs_elim=buffers.obs_elim.storage,
            trial_obs_scales=buffers.trial_obs_scales.storage,
            cost_partials=buffers.cost_partials.storage,
            params=params,
            num_blocks=obs_blocks,
        )
        self._dispatch(
            self._k.reduce_cost_blocks,
            "gp_reduce_trial_cost",
            thread_count=[256, 1, 1],
            cost_partials=buffers.cost_partials.storage,
            eval_cam_centers=buffers.trial_cam_centers.storage,
            cur_cam_centers=buffers.cam_centers.storage,
            pcg_dc=buffers.pcg_dc.storage,
            extra_anchors=buffers.extra_anchors.storage,
            cost_out=buffers.cost_out.storage,
            params=params,
            num_blocks=obs_blocks,
            include_pred=1,
        )

    def _submit_and_wait(self, label: str, fn) -> None:
        with self._commands.recording(label):
            fn()
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)

    def _read_cost_pair(self, buffers: GlobalPositioningBuffers) -> tuple[float, float]:
        with self._commands.runtime.gpu_lock:
            vals = np.frombuffer(buffers.cost_out.to_numpy().tobytes(), dtype=np.float32)
        return float(vals[0]), float(vals[1])

    def _read_pcg_rz(self, buffers: GlobalPositioningBuffers) -> tuple[float, float]:
        rz, rz0, _, _ = self._read_pcg_state(buffers)
        return rz, rz0

    def _read_pcg_state(self, buffers: GlobalPositioningBuffers) -> tuple[float, float, int, int]:
        with self._commands.runtime.gpu_lock:
            vals = np.frombuffer(buffers.pcg_scalars.to_numpy().tobytes(), dtype=np.float32)
        status = int(round(float(vals[5]))) if np.isfinite(vals[5]) else 2
        return float(vals[0]), float(vals[1]), status, int(vals[6])

    def _run_pcg(
        self,
        buffers: GlobalPositioningBuffers,
        cam_dot_blocks: int,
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
                with self._marker_group("gp_pcg_batch"):
                    for _ in range(batch_iters):
                        self.record_pcg_step(buffers, cam_dot_blocks, tol_sq)

            self._submit_and_wait("gp_pcg", record_batch)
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
        cam_rotations: np.ndarray,
        cam_indices: np.ndarray,
        pt_indices: np.ndarray,
        init_cam_centers: np.ndarray,
        init_pt_positions: np.ndarray,
        world_rays: np.ndarray | None = None,
        cam_rays: np.ndarray | None = None,
        obs_weights: np.ndarray | None = None,
        init_obs_scales: np.ndarray | None = None,
        scale_fixed: np.ndarray | None = None,
        cancel_event: Event | None = None,
    ) -> GlobalPositioningResult:
        """Optimize camera centers, 3D points, and per-observation inverse scales on the GPU."""
        check_cancelled(cancel_event)
        if (world_rays is None) == (cam_rays is None):
            raise ValueError("provide exactly one of world_rays or cam_rays")

        rot = _require_finite_array(cam_rotations, "cam_rotations", np.float64)
        if rot.ndim != 3 or rot.shape[1:] != (3, 3) or rot.shape[0] < 1:
            raise ValueError(
                f"cam_rotations must have shape (N_c, 3, 3) with N_c >= 1, got {rot.shape}"
            )
        _validate_rotations_so3(rot)

        num_cameras = int(rot.shape[0])
        pts_in = _require_finite_array(init_pt_positions, "init_pt_positions", np.float64)
        if pts_in.ndim != 2 or pts_in.shape[1] != 3 or pts_in.shape[0] < 1:
            raise ValueError(
                f"init_pt_positions must have shape (N_p, 3) with N_p >= 1, got {pts_in.shape}"
            )
        num_points = int(pts_in.shape[0])

        cams_in = _require_finite_array(init_cam_centers, "init_cam_centers", np.float64)
        if cams_in.shape != (num_cameras, 3):
            raise ValueError(
                f"init_cam_centers shape {cams_in.shape} != ({num_cameras}, 3)"
            )

        csr = build_observation_csr(num_cameras, num_points, cam_indices, pt_indices)
        num_obs = csr.num_observations

        if world_rays is not None:
            unit_world_rays = _normalize_rays(world_rays, "world_rays", num_obs)
        else:
            unit_world_rays = cam_rays_to_world_rays(rot, cam_indices, cam_rays)

        if obs_weights is None:
            weights = np.ones(num_obs, dtype=np.float64)
        else:
            weights = _require_finite_array(obs_weights, "obs_weights", np.float64)
            if weights.shape != (num_obs,):
                raise ValueError(f"obs_weights shape {weights.shape} != ({num_obs},)")
            if np.any(weights <= 0.0):
                raise ValueError("obs_weights must be strictly positive")

        fixed_mask = _validate_scale_fixed(scale_fixed, num_obs)
        cfg = self.config

        # When fixed metric inverse-range priors are present and initial free positions differ
        # from the median metric range by >4x, pre-scale initial free coordinates around their
        # median center if doing so strictly lowers the initial residual energy. This keeps
        # normalized coordinates and fixed inverse ranges O(1) across 1..1000x depth mismatches
        # without perturbing an already metric-consistent initialization.
        cams_work = cams_in
        pts_work = pts_in
        if np.any(fixed_mask) and init_obs_scales is not None:
            raw_s = _require_finite_array(init_obs_scales, "init_obs_scales", np.float64)
            if raw_s.shape == (num_obs,) and np.all(raw_s > 0.0):
                metric_range = float(1.0 / np.median(raw_s[fixed_mask]))
                all_init = np.concatenate([cams_in, pts_in], axis=0)
                med_ctr = np.median(all_init, axis=0)
                med_rad = float(np.median(np.linalg.norm(all_init - med_ctr[None, :], axis=1)))
                if med_rad > 1e-6 and np.isfinite(metric_range) and metric_range > 1e-9:
                    ratio = metric_range / med_rad
                    if ratio < 0.25 or ratio > 4.0:
                        cand_cams = med_ctr[None, :] + ratio * (cams_in - med_ctr[None, :])
                        cand_pts = med_ctr[None, :] + ratio * (pts_in - med_ctr[None, :])
                        f_ci = csr.cam_indices[csr.inv_perm][fixed_mask]
                        f_pi = csr.pt_indices[csr.inv_perm][fixed_mask]
                        f_rays = unit_world_rays[fixed_mask]
                        f_s = raw_s[fixed_mask][:, None]
                        e_orig = float(np.sum((f_rays - f_s * (pts_in[f_pi] - cams_in[f_ci])) ** 2))
                        e_cand = float(
                            np.sum((f_rays - f_s * (cand_pts[f_pi] - cand_cams[f_ci])) ** 2)
                        )
                        if e_cand < e_orig:
                            cams_work = cand_cams
                            pts_work = cand_pts

        norm_cams, norm_pts, norm_scales, norm = normalize_coordinates(
            cams_work,
            pts_work,
            num_obs,
            obs_scales=init_obs_scales,
            scale_fixed=fixed_mask,
            min_scale=cfg.min_scale,
            max_scale=cfg.max_scale,
        )

        num_components, _, _, comp_anchors = find_observation_components(
            num_cameras, num_points, csr.cam_indices, csr.pt_indices
        )
        primary_anchor = comp_anchors[0] if comp_anchors else csr.anchor_cam

        with self._commands.runtime.gpu_lock:
            buffers = allocate_global_positioning_buffers(
                self._kernels_lib.device,
                num_cameras,
                num_points,
                num_obs,
                session=self._kernels_lib.session,
            )
            upload_problem_buffers(
                buffers,
                pt_offsets=csr.pt_offsets,
                cam_offsets=csr.cam_offsets,
                cam_obs_indices=csr.cam_obs_indices,
                sorted_cam_indices=csr.cam_indices,
                sorted_pt_indices=csr.pt_indices,
                sorted_scale_fixed=fixed_mask[csr.perm].astype(np.uint32),
                sorted_world_rays=unit_world_rays[csr.perm],
                sorted_weights=weights[csr.perm],
                norm_cam_centers=norm_cams,
                norm_pt_positions=norm_pts,
                sorted_norm_scales=norm_scales[csr.perm],
            )
            if len(comp_anchors) > 1:
                extra_flags = np.zeros(num_cameras, dtype=np.float32)
                for anc_idx in comp_anchors[1:]:
                    extra_flags[anc_idx] = 1.0
                extra_f4 = pack_vec3_as_float4(norm_cams, extra_flags)
                buffers.extra_anchors.copy_from_numpy(extra_f4.reshape(-1))

        anchor_origin = norm_cams[primary_anchor].copy()
        obs_blocks = reduction_block_count(num_obs)
        cam_dot_blocks = reduction_block_count(num_cameras)
        tol_sq = float(cfg.pcg_tolerance * cfg.pcg_tolerance)

        lam = float(cfg.initial_lambda)
        nu = 2.0
        params = make_shader_params(
            num_cameras=num_cameras,
            num_points=num_points,
            num_observations=num_obs,
            anchor_cam=primary_anchor,
            anchor_origin=anchor_origin,
            config=cfg,
            lambda_val=lam,
        )

        self._submit_and_wait(
            "gp_initial_cost",
            lambda: self.record_evaluate_cost(buffers, params, obs_blocks),
        )
        check_cancelled(cancel_event)
        initial_cost, _ = self._read_cost_pair(buffers)
        current_cost = initial_cost

        iterations = 0
        accepted_steps = 0
        total_pcg_iters = 0
        total_dispatched_iters = 0
        consecutive_small = 0
        had_pcg_breakdown = False
        already_optimal = current_cost <= _ZERO_COST_TOL
        converged = already_optimal
        termination_reason = "no_op_already_optimal" if already_optimal else "max_iters"

        while iterations < cfg.max_iterations and not converged:
            check_cancelled(cancel_event)
            iterations += 1
            params["lambda_val"] = float(lam)
            if cfg.pcg_inexact_lm:
                rel_tol = max(cfg.pcg_tolerance, min(0.1, 0.25 / (1.0 + accepted_steps * accepted_steps)))
                iter_tol_sq = float(rel_tol * rel_tol)
            else:
                iter_tol_sq = tol_sq

            first_batch = min(cfg.pcg_check_interval, cfg.pcg_max_iterations)

            def _assemble_and_first_pcg() -> None:
                self.record_assemble_schur(buffers, params, cam_dot_blocks, iter_tol_sq)
                with self._marker_group("gp_pcg_batch"):
                    for _ in range(first_batch):
                        self.record_pcg_step(buffers, cam_dot_blocks, iter_tol_sq)

            self._submit_and_wait("gp_assemble_schur", _assemble_and_first_pcg)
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
                buffers, cam_dot_blocks, iter_tol_sq, cancel_event, pcg_state,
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
                "gp_trial_eval",
                lambda: self.record_recover_and_evaluate_trial(buffers, params, obs_blocks),
            )
            trial_cost, pred_reduction = self._read_cost_pair(buffers)
            actual_reduction = current_cost - trial_cost
            if (
                pcg_status == 0 and rz0_init <= 1e-24
                and 0.0 <= pred_reduction <= _ZERO_COST_TOL
                and abs(actual_reduction) <= _ZERO_COST_TOL
            ):
                converged = True
                termination_reason = "converged" if accepted_steps else "no_op_already_optimal"
                break

            if np.isfinite([trial_cost, current_cost, pred_reduction]).all() and actual_reduction > 0.0:
                prev_cost = current_cost
                buffers.swap_trial()
                current_cost = trial_cost
                accepted_steps += 1

                if pred_reduction > 1e-20 and pcg_status == 0:
                    rho = actual_reduction / pred_reduction
                    factor = max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                else:
                    # Non-positive predicted reduction (e.g. active scale bound clamping
                    # or PCG breakdown): accept decrease but do not shrink damping.
                    factor = 1.0 if pcg_status == 0 else 2.0
                lam_step = lam
                lam = float(np.clip(lam * factor, _LAMBDA_MIN, _LAMBDA_MAX))
                nu = 2.0

                if current_cost <= _ZERO_COST_TOL:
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
                        dc_step = unpack_float4_vec3(buffers.pcg_dc, num_cameras)
                    max_dc = float(np.max(np.linalg.norm(dc_step, axis=1)))
                    if consecutive_small >= 2 or (not high_damping and max_dc <= cfg.step_tolerance):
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
            out_norm_cams = unpack_float4_vec3(buffers.cam_centers, num_cameras)
            out_norm_pts = unpack_float4_vec3(buffers.pt_positions, num_points)
            out_norm_scales_sorted = unpack_float_1d(buffers.obs_scales, num_obs)
        out_norm_scales = out_norm_scales_sorted[csr.inv_perm]

        out_cams, out_pts, out_scales = denormalize_coordinates(
            out_norm_cams, out_norm_pts, out_norm_scales, norm
        )
        if np.any(fixed_mask) and init_obs_scales is not None:
            out_scales[fixed_mask] = np.asarray(init_obs_scales, dtype=np.float64)[fixed_mask]

        orig_ci = csr.cam_indices[csr.inv_perm]
        orig_pi = csr.pt_indices[csr.inv_perm]
        chord = out_pts[orig_pi] - out_cams[orig_ci]
        cheiral_dots = np.sum(unit_world_rays * chord, axis=1)
        num_cheiral = int(np.sum(cheiral_dots > 0.0))

        check_cancelled(cancel_event)
        w2c_t = world2cam_translations(rot, out_cams)
        w2c_mats = world2cam_matrices(rot, out_cams)

        return GlobalPositioningResult(
            cam_centers=out_cams,
            pt_positions=out_pts,
            obs_scales=out_scales,
            world2cam_t=w2c_t,
            world2cam=w2c_mats,
            initial_cost=initial_cost,
            final_cost=current_cost,
            iterations=iterations,
            accepted_steps=accepted_steps,
            pcg_iterations=total_pcg_iters,
            pcg_dispatched_iterations=total_dispatched_iters,
            converged=converged,
            termination_reason=termination_reason,
            had_pcg_breakdown=had_pcg_breakdown,
            num_components=num_components,
            num_cheiral_obs=num_cheiral,
        )
