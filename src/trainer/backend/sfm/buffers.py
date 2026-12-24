# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU buffer allocations and host transfer helpers for single-camera Global Positioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.memory.buffers import _DEFAULT_BUFFER_USAGE, _make_labeled_ndbuffer
from trainer.backend.memory.layout import StructLayout

GP_GROUP_SIZE = 256
GP_MAX_REDUCE_BLOCKS = 256
GP_LINEAR_DISPATCH_WIDTH = 65535
MAX_CSR_ELEMENTS = (1 << 31) - 1


def _validate_dispatch_count(count: int, name: str) -> None:
    if count < 0 or count > MAX_CSR_ELEMENTS:
        raise ValueError(f"{name} must be in [0, {MAX_CSR_ELEMENTS}], got {count}")


def linear_thread_count_256(count: int) -> list[int]:
    """2D-tiled linear thread_count for [numthreads(256, 1, 1)] kernels using linearThreadIndex256."""
    _validate_dispatch_count(count, "count")
    groups = max(1, (count + GP_GROUP_SIZE - 1) // GP_GROUP_SIZE)
    groups_x = min(groups, GP_LINEAR_DISPATCH_WIDTH)
    groups_y = (groups + GP_LINEAR_DISPATCH_WIDTH - 1) // GP_LINEAR_DISPATCH_WIDTH
    return [groups_x * GP_GROUP_SIZE, groups_y, 1]


def workgroup_thread_count_256(num_groups: int) -> list[int]:
    """2D-tiled thread_count when launching one 256-lane workgroup per item (e.g. per camera)."""
    _validate_dispatch_count(num_groups, "num_groups")
    groups = max(1, num_groups)
    groups_x = min(groups, GP_LINEAR_DISPATCH_WIDTH)
    groups_y = (groups + GP_LINEAR_DISPATCH_WIDTH - 1) // GP_LINEAR_DISPATCH_WIDTH
    return [groups_x * GP_GROUP_SIZE, groups_y, 1]


def reduction_block_count(num_items: int) -> int:
    """Number of 256-lane workgroups (1..GP_MAX_REDUCE_BLOCKS) for deterministic grid-stride reductions."""
    groups = max(1, (num_items + GP_GROUP_SIZE - 1) // GP_GROUP_SIZE)
    return min(groups, GP_MAX_REDUCE_BLOCKS)


def pack_vec3_as_float4(vec3: np.ndarray, w: np.ndarray | float = 0.0) -> np.ndarray:
    """Pack an (N, 3) array and scalar/1D fourth channel into a contiguous (N, 4) float32 array."""
    n = vec3.shape[0]
    out = np.empty((n, 4), dtype=np.float32)
    out[:, :3] = vec3
    out[:, 3] = w
    return out


def unpack_float4_vec3(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back the .xyz columns of a float4 NDBuffer as (count, 3) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    return raw[: count * 4].reshape(count, 4)[:, :3].astype(np.float64, copy=True)


def unpack_float_1d(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a 1D float32 NDBuffer as (count,) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    return raw[:count].astype(np.float64, copy=True)


def unpack_sym3x3(buf: spy.NDBuffer, count: int, layout: StructLayout) -> np.ndarray:
    """Read back a Sym3x3 NDBuffer as dense (count, 3, 3) float64 symmetric matrices."""
    records = np.frombuffer(buf.to_numpy().tobytes(), dtype=layout.dtype)[:count]
    diag_m01 = records["diag_m01"].astype(np.float64)
    off_pad = records["off_pad"].astype(np.float64)
    mats = np.zeros((count, 3, 3), dtype=np.float64)
    mats[:, 0, 0] = diag_m01[:, 0]
    mats[:, 1, 1] = diag_m01[:, 1]
    mats[:, 2, 2] = diag_m01[:, 2]
    mats[:, 0, 1] = diag_m01[:, 3]
    mats[:, 1, 0] = diag_m01[:, 3]
    mats[:, 0, 2] = off_pad[:, 0]
    mats[:, 2, 0] = off_pad[:, 0]
    mats[:, 1, 2] = off_pad[:, 1]
    mats[:, 2, 1] = off_pad[:, 1]
    return mats


@dataclass
class GlobalPositioningBuffers:
    """GPU resource owner for single-camera Global Positioning."""

    num_cameras: int
    num_points: int
    num_observations: int
    sym_layout: StructLayout

    # Static CSR connectivity and observation rays/metadata
    pt_offsets: spy.NDBuffer
    cam_offsets: spy.NDBuffer
    cam_obs_indices: spy.NDBuffer
    obs_dirs: spy.NDBuffer
    obs_meta: spy.NDBuffer

    # Ping-pong state buffers (accepted LM steps swap references with zero GPU copies)
    cam_centers: spy.NDBuffer
    trial_cam_centers: spy.NDBuffer
    pt_positions: spy.NDBuffer
    trial_pt_positions: spy.NDBuffer
    obs_scales: spy.NDBuffer
    trial_obs_scales: spy.NDBuffer

    # Double-Schur intermediate blocks
    obs_E: spy.NDBuffer
    obs_b: spy.NDBuffer
    obs_elim: spy.NDBuffer
    pt_V_inv: spy.NDBuffer
    pt_b: spy.NDBuffer
    pt_V_inv_b: spy.NDBuffer
    pt_temp: spy.NDBuffer
    pt_dx: spy.NDBuffer
    cam_U: spy.NDBuffer
    cam_U_inv: spy.NDBuffer
    cam_b_schur: spy.NDBuffer

    # Matrix-free PCG vectors and scalar reduction scratch
    pcg_dc: spy.NDBuffer
    pcg_r: spy.NDBuffer
    pcg_z: spy.NDBuffer
    pcg_p: spy.NDBuffer
    pcg_q: spy.NDBuffer
    dot_partials: spy.NDBuffer
    pcg_scalars: spy.NDBuffer

    # Objective and predicted-reduction block scratch
    cost_partials: spy.NDBuffer
    cost_out: spy.NDBuffer
    extra_anchors: spy.NDBuffer

    def swap_trial(self) -> None:
        """Accept the trial iterate by swapping Python buffer references (zero GPU copies)."""
        self.cam_centers, self.trial_cam_centers = self.trial_cam_centers, self.cam_centers
        self.pt_positions, self.trial_pt_positions = self.trial_pt_positions, self.pt_positions
        self.obs_scales, self.trial_obs_scales = self.trial_obs_scales, self.obs_scales


def _reflect_sym3x3_type(device: spy.Device, session: spy.SlangSession | None = None):
    target = session if session is not None else device
    module = spy.Module.load_from_file(
        target, str(SHADERS_DIR / "sfm" / "global_positioning_types.slang")
    )
    sym_type = module.layout.find_type_by_name("Sym3x3")
    if sym_type is None:
        raise RuntimeError("global_positioning_types.slang does not expose Sym3x3")
    layout = StructLayout.of(sym_type)
    if layout.dtype.itemsize != 32:
        raise RuntimeError(
            f"Reflected Sym3x3 stride {layout.dtype.itemsize}B != expected 32B"
        )
    return sym_type, layout


def allocate_global_positioning_buffers(
    device: spy.Device,
    num_cameras: int,
    num_points: int,
    num_observations: int,
    *,
    session: spy.SlangSession | None = None,
) -> GlobalPositioningBuffers:
    """Allocate all GPU buffers required by GlobalPositioner for a given problem size."""
    if num_cameras < 1 or num_points < 1 or num_observations < 1:
        raise ValueError("num_cameras, num_points, and num_observations must all be >= 1")
    for name, val in (
        ("num_cameras", num_cameras),
        ("num_points", num_points),
        ("num_observations", num_observations),
    ):
        if val >= MAX_CSR_ELEMENTS:
            raise ValueError(f"{name} ({val}) exceeds uint32 CSR capacity {MAX_CSR_ELEMENTS}")

    sym_type, sym_layout = _reflect_sym3x3_type(device, session=session)

    def alloc(label: str, dtype, count: int) -> spy.NDBuffer:
        return _make_labeled_ndbuffer(
            device, dtype, (count,), f"sfm.gp.{label}", _DEFAULT_BUFFER_USAGE
        )

    extra_anchors = alloc("extra_anchors", "float4", num_cameras)
    extra_anchors.copy_from_numpy(np.zeros(num_cameras * 4, dtype=np.float32))

    return GlobalPositioningBuffers(
        num_cameras=num_cameras,
        num_points=num_points,
        num_observations=num_observations,
        sym_layout=sym_layout,
        pt_offsets=alloc("pt_offsets", "uint", num_points + 1),
        cam_offsets=alloc("cam_offsets", "uint", num_cameras + 1),
        cam_obs_indices=alloc("cam_obs_indices", "uint", num_observations),
        obs_dirs=alloc("obs_dirs", "float4", num_observations),
        obs_meta=alloc("obs_meta", "uint4", num_observations),
        cam_centers=alloc("cam_centers_a", "float4", num_cameras),
        trial_cam_centers=alloc("cam_centers_b", "float4", num_cameras),
        pt_positions=alloc("pt_positions_a", "float4", num_points),
        trial_pt_positions=alloc("pt_positions_b", "float4", num_points),
        obs_scales=alloc("obs_scales_a", "float", num_observations),
        trial_obs_scales=alloc("obs_scales_b", "float", num_observations),
        obs_E=alloc("obs_E", "float4", num_observations),
        obs_b=alloc("obs_b", "float4", num_observations),
        obs_elim=alloc("obs_elim", "float4", num_observations),
        pt_V_inv=alloc("pt_V_inv", sym_type, num_points),
        pt_b=alloc("pt_b", "float4", num_points),
        pt_V_inv_b=alloc("pt_V_inv_b", "float4", num_points),
        pt_temp=alloc("pt_temp", "float4", num_points),
        pt_dx=alloc("pt_dx", "float4", num_points),
        cam_U=alloc("cam_U", sym_type, num_cameras),
        cam_U_inv=alloc("cam_U_inv", sym_type, num_cameras),
        cam_b_schur=alloc("cam_b_schur", "float4", num_cameras),
        pcg_dc=alloc("pcg_dc", "float4", num_cameras),
        pcg_r=alloc("pcg_r", "float4", num_cameras),
        pcg_z=alloc("pcg_z", "float4", num_cameras),
        pcg_p=alloc("pcg_p", "float4", num_cameras),
        pcg_q=alloc("pcg_q", "float4", num_cameras),
        dot_partials=alloc("dot_partials", "float", GP_MAX_REDUCE_BLOCKS),
        pcg_scalars=alloc("pcg_scalars", "float", 8),
        cost_partials=alloc("cost_partials", "float2", GP_MAX_REDUCE_BLOCKS),
        cost_out=alloc("cost_out", "float2", 1),
        extra_anchors=extra_anchors,
    )


def upload_problem_buffers(
    buffers: GlobalPositioningBuffers,
    *,
    pt_offsets: np.ndarray,
    cam_offsets: np.ndarray,
    cam_obs_indices: np.ndarray,
    sorted_cam_indices: np.ndarray,
    sorted_pt_indices: np.ndarray,
    sorted_scale_fixed: np.ndarray,
    sorted_world_rays: np.ndarray,
    sorted_weights: np.ndarray,
    norm_cam_centers: np.ndarray,
    norm_pt_positions: np.ndarray,
    sorted_norm_scales: np.ndarray,
) -> None:
    """Upload static CSR arrays and initial normalized iterates to GPU buffers."""
    n_obs = buffers.num_observations
    obs_meta = np.zeros((n_obs, 4), dtype=np.uint32)
    obs_meta[:, 0] = sorted_cam_indices
    obs_meta[:, 1] = sorted_pt_indices
    obs_meta[:, 2] = sorted_scale_fixed

    obs_dirs = pack_vec3_as_float4(sorted_world_rays, sorted_weights)
    cams_f4 = pack_vec3_as_float4(norm_cam_centers)
    pts_f4 = pack_vec3_as_float4(norm_pt_positions)
    scales_f32 = np.ascontiguousarray(sorted_norm_scales, dtype=np.float32)

    buffers.pt_offsets.copy_from_numpy(np.ascontiguousarray(pt_offsets, dtype=np.uint32))
    buffers.cam_offsets.copy_from_numpy(np.ascontiguousarray(cam_offsets, dtype=np.uint32))
    buffers.cam_obs_indices.copy_from_numpy(np.ascontiguousarray(cam_obs_indices, dtype=np.uint32))
    buffers.obs_dirs.copy_from_numpy(obs_dirs.reshape(-1))
    buffers.obs_meta.copy_from_numpy(obs_meta.reshape(-1))
    buffers.cam_centers.copy_from_numpy(cams_f4.reshape(-1))
    buffers.pt_positions.copy_from_numpy(pts_f4.reshape(-1))
    buffers.obs_scales.copy_from_numpy(scales_f32)

# ---------------------------------------------------------------------------
# Bundle Adjustment GPU buffers and struct unpackers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BundleAdjustmentShaderTypes:
    """Reflected Slang types and numpy StructLayouts for Bundle Adjustment."""

    sym3_type: object
    vec6_type: object
    sym6_type: object
    mat6_type: object
    mat3x6_type: object
    mat2x6_type: object
    mat3x3_type: object
    intr_type: object
    sym3_layout: StructLayout
    vec6_layout: StructLayout
    sym6_layout: StructLayout
    mat6_layout: StructLayout
    mat3x6_layout: StructLayout
    mat2x6_layout: StructLayout
    mat3x3_layout: StructLayout
    intr_layout: StructLayout


def reflect_ba_shader_types(
    device: spy.Device,
    session: spy.SlangSession | None = None,
) -> BundleAdjustmentShaderTypes:
    """Reflect all structured buffer types from bundle_adjustment_types.slang."""
    target = session if session is not None else device
    module = spy.Module.load_from_file(
        target, str(SHADERS_DIR / "sfm" / "bundle_adjustment_types.slang")
    )

    def need(name: str):
        t = module.layout.find_type_by_name(name)
        if t is None:
            raise RuntimeError(f"bundle_adjustment_types.slang does not expose {name}")
        return t

    sym3 = need("Sym3x3")
    vec6 = need("Vec6")
    sym6 = need("Sym6x6")
    mat6 = need("Mat6x6")
    mat3x6 = need("Mat3x6")
    mat2x6 = need("Mat2x6")
    mat3x3 = need("Mat3x3")
    intr = need("CameraIntrinsics")
    out = BundleAdjustmentShaderTypes(
        sym3_type=sym3,
        vec6_type=vec6,
        sym6_type=sym6,
        mat6_type=mat6,
        mat3x6_type=mat3x6,
        mat2x6_type=mat2x6,
        mat3x3_type=mat3x3,
        intr_type=intr,
        sym3_layout=StructLayout.of(sym3),
        vec6_layout=StructLayout.of(vec6),
        sym6_layout=StructLayout.of(sym6),
        mat6_layout=StructLayout.of(mat6),
        mat3x6_layout=StructLayout.of(mat3x6),
        mat2x6_layout=StructLayout.of(mat2x6),
        mat3x3_layout=StructLayout.of(mat3x3),
        intr_layout=StructLayout.of(intr),
    )
    expected_strides = (
        ("Sym3x3", out.sym3_layout, 32),
        ("Vec6", out.vec6_layout, 32),
        ("Sym6x6", out.sym6_layout, 96),
        ("Mat6x6", out.mat6_layout, 144),
        ("Mat3x6", out.mat3x6_layout, 96),
        ("Mat2x6", out.mat2x6_layout, 64),
        ("Mat3x3", out.mat3x3_layout, 48),
        ("CameraIntrinsics", out.intr_layout, 32),
    )
    for type_name, layout, expected_bytes in expected_strides:
        if layout.dtype.itemsize != expected_bytes:
            raise RuntimeError(
                f"Reflected {type_name} stride {layout.dtype.itemsize}B != expected {expected_bytes}B"
            )
    return out


def pack_vec6_array(arr: np.ndarray) -> np.ndarray:
    """Pack an (N, 6) array into (N, 8) float32 matching Vec6 (lo=0..3, hi=4..5, pad=0)."""
    n = arr.shape[0]
    out = np.zeros((n, 8), dtype=np.float32)
    out[:, :6] = arr
    return out


def unpack_vec6(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Vec6 NDBuffer as (count, 6) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    return raw[: count * 8].reshape(count, 8)[:, :6].astype(np.float64, copy=True)


def unpack_sym6x6(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Sym6x6 NDBuffer as dense (count, 6, 6) float64 symmetric matrices."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    rows = raw[: count * 24].reshape(count, 6, 4).astype(np.float64)
    mats = np.zeros((count, 6, 6), dtype=np.float64)
    r0, r1, r2, r3, r4, r5 = (rows[:, i] for i in range(6))

    mats[:, 0, 0] = r0[:, 0]
    mats[:, 1, 1] = r0[:, 1]
    mats[:, 2, 2] = r0[:, 2]
    mats[:, 3, 3] = r0[:, 3]
    mats[:, 4, 4] = r1[:, 0]
    mats[:, 5, 5] = r1[:, 1]

    pairs = [
        (0, 1, r1[:, 2]), (0, 2, r1[:, 3]),
        (0, 3, r2[:, 0]), (0, 4, r2[:, 1]), (0, 5, r2[:, 2]), (1, 2, r2[:, 3]),
        (1, 3, r3[:, 0]), (1, 4, r3[:, 1]), (1, 5, r3[:, 2]), (2, 3, r3[:, 3]),
        (2, 4, r4[:, 0]), (2, 5, r4[:, 1]), (3, 4, r4[:, 2]), (3, 5, r4[:, 3]),
        (4, 5, r5[:, 0]),
    ]
    for a, b, val in pairs:
        mats[:, a, b] = val
        mats[:, b, a] = val
    return mats


def unpack_mat6x6(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Mat6x6 NDBuffer as dense (count, 6, 6) float64 matrices."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    return raw[: count * 36].reshape(count, 6, 6).astype(np.float64, copy=True)


def unpack_mat3x6(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Mat3x6 NDBuffer as (count, 3, 6) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    blocks = raw[: count * 24].reshape(count, 3, 8)
    return blocks[:, :, :6].astype(np.float64, copy=True)


def unpack_mat2x6(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Mat2x6 NDBuffer as (count, 2, 6) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    blocks = raw[: count * 16].reshape(count, 2, 8)
    return blocks[:, :, :6].astype(np.float64, copy=True)


def unpack_mat3x3(buf: spy.NDBuffer, count: int) -> np.ndarray:
    """Read back a Mat3x3 NDBuffer as (count, 3, 3) float64."""
    raw = np.frombuffer(buf.to_numpy().tobytes(), dtype=np.float32)
    blocks = raw[: count * 12].reshape(count, 3, 4)
    return blocks[:, :, :3].astype(np.float64, copy=True)


@dataclass
class BundleAdjustmentBuffers:
    """GPU resource owner for single-camera Bundle Adjustment."""

    num_views: int
    num_intrinsics: int
    num_points: int
    num_observations: int
    optimize_intrinsics: bool
    num_cam_blocks: int
    types: BundleAdjustmentShaderTypes

    # Static CSR connectivity and observations
    pt_offsets: spy.NDBuffer
    view_offsets: spy.NDBuffer
    view_obs_indices: spy.NDBuffer
    view_intr_indices: spy.NDBuffer
    intr_view_offsets: spy.NDBuffer
    intr_view_indices: spy.NDBuffer
    intr_model_ids: spy.NDBuffer
    obs_2d_depth: spy.NDBuffer
    obs_meta: spy.NDBuffer

    # Ping-pong state buffers (swapped on accepted LM steps with zero GPU copies)
    pose_q: spy.NDBuffer
    trial_pose_q: spy.NDBuffer
    pose_t: spy.NDBuffer
    trial_pose_t: spy.NDBuffer
    cam_intrinsics: spy.NDBuffer
    trial_cam_intrinsics: spy.NDBuffer
    pt_positions: spy.NDBuffer
    trial_pt_positions: spy.NDBuffer

    # Per-observation linearization buffers
    obs_res_weight: spy.NDBuffer
    obs_j_pose: spy.NDBuffer
    obs_j_pt: spy.NDBuffer
    obs_j_intr: spy.NDBuffer

    # Point Schur blocks
    pt_V_inv: spy.NDBuffer
    pt_b: spy.NDBuffer
    pt_V_inv_b: spy.NDBuffer
    pt_temp: spy.NDBuffer
    pt_dx: spy.NDBuffer

    # Camera / shared-intrinsics Schur blocks
    view_U: spy.NDBuffer
    intr_U: spy.NDBuffer
    block_U_inv: spy.NDBuffer
    intr_S_inv: spy.NDBuffer
    intr_schur_coupled: spy.NDBuffer
    block_b_schur: spy.NDBuffer
    view_C_pose_intr: spy.NDBuffer
    view_C_t_U_inv_C: spy.NDBuffer
    view_U_intr_part: spy.NDBuffer
    view_b_intr_part: spy.NDBuffer
    view_q_intr_part: spy.NDBuffer
    applied_intr_dx: spy.NDBuffer

    # Matrix-free PCG vectors and scalar reduction scratch
    pcg_dx: spy.NDBuffer
    pcg_r: spy.NDBuffer
    pcg_z: spy.NDBuffer
    pcg_p: spy.NDBuffer
    pcg_q: spy.NDBuffer
    dot_partials: spy.NDBuffer
    pcg_scalars: spy.NDBuffer

    # Objective and predicted-reduction block scratch
    cost_partials: spy.NDBuffer
    cost_out: spy.NDBuffer
    extra_anchor_q: spy.NDBuffer
    extra_anchor_t: spy.NDBuffer

    def swap_trial(self) -> None:
        """Accept the trial iterate by swapping Python buffer references (zero GPU copies)."""
        self.pose_q, self.trial_pose_q = self.trial_pose_q, self.pose_q
        self.pose_t, self.trial_pose_t = self.trial_pose_t, self.pose_t
        self.cam_intrinsics, self.trial_cam_intrinsics = (
            self.trial_cam_intrinsics,
            self.cam_intrinsics,
        )
        self.pt_positions, self.trial_pt_positions = self.trial_pt_positions, self.pt_positions


def allocate_bundle_adjustment_buffers(
    device: spy.Device,
    num_views: int,
    num_intrinsics: int,
    num_points: int,
    num_observations: int,
    *,
    optimize_intrinsics: bool = False,
    session: spy.SlangSession | None = None,
) -> BundleAdjustmentBuffers:
    """Allocate all GPU buffers required by BundleAdjuster for a given problem size."""
    if num_views < 1 or num_intrinsics < 1 or num_points < 1 or num_observations < 1:
        raise ValueError("num_views, num_intrinsics, num_points, and num_observations must be >= 1")
    for name, val in (
        ("num_views", num_views),
        ("num_intrinsics", num_intrinsics),
        ("num_points", num_points),
        ("num_observations", num_observations),
    ):
        if val >= MAX_CSR_ELEMENTS:
            raise ValueError(f"{name} ({val}) exceeds uint32 CSR capacity {MAX_CSR_ELEMENTS}")

    t = reflect_ba_shader_types(device, session=session)
    num_cam_blocks = num_views + (num_intrinsics if optimize_intrinsics else 0)
    if num_cam_blocks >= MAX_CSR_ELEMENTS:
        raise ValueError(f"num_cam_blocks ({num_cam_blocks}) exceeds uint32 capacity")
    intr_obs_cap = num_observations if optimize_intrinsics else 1
    intr_view_cap = num_views if optimize_intrinsics else 1
    intr_cap = num_intrinsics if optimize_intrinsics else 1

    def alloc(label: str, dtype, count: int) -> spy.NDBuffer:
        return _make_labeled_ndbuffer(
            device, dtype, (count,), f"sfm.ba.{label}", _DEFAULT_BUFFER_USAGE
        )

    extra_anchor_q = alloc("extra_anchor_q", "float4", num_views)
    extra_anchor_t = alloc("extra_anchor_t", "float4", num_views)
    q_ident = np.zeros((num_views, 4), dtype=np.float32)
    q_ident[:, 0] = 1.0
    extra_anchor_q.copy_from_numpy(q_ident.reshape(-1))
    extra_anchor_t.copy_from_numpy(np.zeros(num_views * 4, dtype=np.float32))

    return BundleAdjustmentBuffers(
        num_views=num_views,
        num_intrinsics=num_intrinsics,
        num_points=num_points,
        num_observations=num_observations,
        optimize_intrinsics=optimize_intrinsics,
        num_cam_blocks=num_cam_blocks,
        types=t,
        pt_offsets=alloc("pt_offsets", "uint", num_points + 1),
        view_offsets=alloc("view_offsets", "uint", num_views + 1),
        view_obs_indices=alloc("view_obs_indices", "uint", num_observations),
        view_intr_indices=alloc("view_intr_indices", "uint", num_views),
        intr_view_offsets=alloc("intr_view_offsets", "uint", num_intrinsics + 1),
        intr_view_indices=alloc("intr_view_indices", "uint", num_views),
        intr_model_ids=alloc("intr_model_ids", "uint", num_intrinsics),
        obs_2d_depth=alloc("obs_2d_depth", "float4", num_observations),
        obs_meta=alloc("obs_meta", "uint4", num_observations),
        pose_q=alloc("pose_q_a", "float4", num_views),
        trial_pose_q=alloc("pose_q_b", "float4", num_views),
        pose_t=alloc("pose_t_a", "float4", num_views),
        trial_pose_t=alloc("pose_t_b", "float4", num_views),
        cam_intrinsics=alloc("cam_intr_a", t.intr_type, num_intrinsics),
        trial_cam_intrinsics=alloc("cam_intr_b", t.intr_type, num_intrinsics),
        pt_positions=alloc("pt_positions_a", "float4", num_points),
        trial_pt_positions=alloc("pt_positions_b", "float4", num_points),
        obs_res_weight=alloc("obs_res_weight", "float4", num_observations),
        obs_j_pose=alloc("obs_j_pose", t.mat3x6_type, num_observations),
        obs_j_pt=alloc("obs_j_pt", t.mat3x3_type, num_observations),
        obs_j_intr=alloc("obs_j_intr", t.mat2x6_type, intr_obs_cap),
        pt_V_inv=alloc("pt_V_inv", t.sym3_type, num_points),
        pt_b=alloc("pt_b", "float4", num_points),
        pt_V_inv_b=alloc("pt_V_inv_b", "float4", num_points),
        pt_temp=alloc("pt_temp", "float4", num_points),
        pt_dx=alloc("pt_dx", "float4", num_points),
        view_U=alloc("view_U", t.sym6_type, num_views),
        intr_U=alloc("intr_U", t.sym6_type, intr_cap),
        block_U_inv=alloc("block_U_inv", t.sym6_type, num_cam_blocks),
        intr_S_inv=alloc("intr_S_inv", t.sym6_type, intr_cap),
        intr_schur_coupled=alloc("intr_schur_coupled", "uint", intr_cap),
        block_b_schur=alloc("block_b_schur", t.vec6_type, num_cam_blocks),
        view_C_pose_intr=alloc("view_C_pose_intr", t.mat6_type, intr_view_cap),
        view_C_t_U_inv_C=alloc("view_C_t_U_inv_C", t.sym6_type, intr_view_cap),
        view_U_intr_part=alloc("view_U_intr_part", t.sym6_type, intr_view_cap),
        view_b_intr_part=alloc("view_b_intr_part", t.vec6_type, intr_view_cap),
        view_q_intr_part=alloc("view_q_intr_part", t.vec6_type, intr_view_cap),
        applied_intr_dx=alloc("applied_intr_dx", t.vec6_type, num_intrinsics),
        pcg_dx=alloc("pcg_dx", t.vec6_type, num_cam_blocks),
        pcg_r=alloc("pcg_r", t.vec6_type, num_cam_blocks),
        pcg_z=alloc("pcg_z", t.vec6_type, num_cam_blocks),
        pcg_p=alloc("pcg_p", t.vec6_type, num_cam_blocks),
        pcg_q=alloc("pcg_q", t.vec6_type, num_cam_blocks),
        dot_partials=alloc("dot_partials", "float", GP_MAX_REDUCE_BLOCKS),
        pcg_scalars=alloc("pcg_scalars", "float", 8),
        cost_partials=alloc("cost_partials", "float2", GP_MAX_REDUCE_BLOCKS),
        cost_out=alloc("cost_out", "float2", 1),
        extra_anchor_q=extra_anchor_q,
        extra_anchor_t=extra_anchor_t,
    )
