# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""SlangPy compute acceleration for SfM track reprojection filtering and completion."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from threading import Event

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import _DEFAULT_BUFFER_USAGE, _make_labeled_ndbuffer
from trainer.backend.sfm.buffers import (
    linear_thread_count_256,
    pack_vec3_as_float4,
    reflect_ba_shader_types,
)
from trainer.backend.sfm.bundle_adjustment import rotmat_to_quat_wxyz
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import CameraModelId, SfMCamera


def _pack_pixel_intrinsics(cameras: Sequence[SfMCamera]) -> np.ndarray:
    """Pack COLMAP camera parameters in unnormalized pixel units into CameraIntrinsics float4 pairs."""
    arr = np.zeros((len(cameras), 8), dtype=np.float32)
    for idx, cam in enumerate(cameras):
        p = cam.params
        mid = CameraModelId(int(cam.model_id))
        if mid == CameraModelId.SIMPLE_PINHOLE:
            arr[idx] = [p[0], p[0], 0.0, 0.0, 0.0, 0.0, p[1], p[2]]
        elif mid == CameraModelId.PINHOLE:
            arr[idx] = [p[0], p[1], 0.0, 0.0, 0.0, 0.0, p[2], p[3]]
        elif mid == CameraModelId.SIMPLE_RADIAL:
            arr[idx] = [p[0], p[0], p[3], 0.0, 0.0, 0.0, p[1], p[2]]
        elif mid == CameraModelId.RADIAL:
            arr[idx] = [p[0], p[0], p[3], p[4], 0.0, 0.0, p[1], p[2]]
        elif mid == CameraModelId.OPENCV:
            arr[idx] = [p[0], p[1], p[4], p[5], p[6], p[7], p[2], p[3]]
        else:
            raise ValueError(f"unsupported CameraModelId {cam.model_id}")
    return arr


def _compute_world_origin(
    cam_rotations: np.ndarray,
    cam_translations: np.ndarray,
    registered_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift camera and point coordinates around median camera center for float32 accuracy."""
    finite_rot = np.all(np.isfinite(cam_rotations), axis=(1, 2))
    finite_trans = np.all(np.isfinite(cam_translations), axis=1)
    safe_rots = np.where(finite_rot[:, None, None], cam_rotations, np.eye(3, dtype=np.float64))
    safe_trans = np.where(finite_trans[:, None], cam_translations, 0.0)
    cam_centers = -np.einsum("nji,nj->ni", safe_rots, safe_trans)

    valid_mask = finite_rot & finite_trans
    if registered_mask is not None:
        valid_mask = valid_mask & np.asarray(registered_mask, dtype=bool)
    if np.any(valid_mask):
        origin = np.median(cam_centers[valid_mask], axis=0)
    else:
        origin = np.zeros(3, dtype=np.float64)

    quats = rotmat_to_quat_wxyz(safe_rots).astype(np.float32)
    trans_rel = (safe_trans + np.einsum("nij,j->ni", safe_rots, origin)).astype(np.float32)
    centers_rel = (cam_centers - origin[None, :]).astype(np.float32)
    return origin, quats, trans_rel, centers_rel


class TrackEvaluator(ComputePass):
    """Reusable GPU compute evaluator for track reprojection and midpoint completion."""

    KERNELS = {
        "eval_reproj_sq": ("sfm/tracks_eval.slang", "tracksEvaluateReprojSq"),
        "update_cauchy_weights": ("sfm/tracks_eval.slang", "tracksUpdateCauchyWeights"),
        "triangulate_midpoint": ("sfm/tracks_eval.slang", "tracksTriangulateMidpoint"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary) -> None:
        super().__init__(commands, kernels)
        self._ba_types = reflect_ba_shader_types(commands.runtime.device, session=kernels.session)
        self._cache: dict[str, tuple[int, spy.NDBuffer]] = {}

    @classmethod
    def create(
        cls,
        device: spy.Device,
        *,
        gpu_lock: contextlib.AbstractContextManager | None = None,
    ) -> TrackEvaluator:
        runtime = GpuRuntime(device, gpu_lock=gpu_lock)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device)
        return cls(commands, kernels)

    def _get_buffer(self, name: str, dtype, count: int) -> spy.NDBuffer:
        alloc_count = max(1, int(count))
        entry = self._cache.get(name)
        if entry is not None and entry[0] >= alloc_count:
            return entry[1]
        buf = _make_labeled_ndbuffer(
            self._commands.runtime.device,
            dtype,
            (alloc_count,),
            f"sfm.tracks.{name}",
            _DEFAULT_BUFFER_USAGE,
        )
        self._cache[name] = (alloc_count, buf)
        return buf

    def _upload(self, buf: spy.NDBuffer, data: np.ndarray) -> None:
        arr = np.ascontiguousarray(data)
        if arr.size > 0:
            batch = self._commands.batch
            assert batch is not None
            batch.encoder.upload_buffer_data(buf.storage, 0, arr)

    def evaluate_reprojection_sq(
        self,
        *,
        cam_rotations: np.ndarray,
        cam_translations: np.ndarray,
        pt_positions: np.ndarray,
        obs_image_indices: np.ndarray,
        obs_pt_indices: np.ndarray,
        obs_target_px: np.ndarray,
        cameras: Sequence[SfMCamera],
        image_camera_indices: np.ndarray,
        depth_floor: float,
        cancel_event: Event | None = None,
    ) -> np.ndarray:
        """Compute squared pixel reprojection errors on GPU; returns -1.0 where invalid/behind."""
        check_cancelled(cancel_event)
        n_obs = int(obs_image_indices.shape[0])
        if n_obs == 0:
            return np.zeros(0, dtype=np.float64)

        num_views = int(cam_rotations.shape[0])
        num_pts = int(pt_positions.shape[0])
        num_cams = len(cameras)

        origin, quats, trans_rel, _ = _compute_world_origin(cam_rotations, cam_translations)
        pts_finite = np.all(np.isfinite(pt_positions), axis=1)
        safe_pts = np.where(pts_finite[:, None], pt_positions - origin[None, :], 0.0)
        pts_f4 = pack_vec3_as_float4(safe_pts, pts_finite.astype(np.float32))
        trans_f4 = pack_vec3_as_float4(trans_rel, 0.0)

        intr_f32 = _pack_pixel_intrinsics(cameras)
        img_cams = np.asarray(image_camera_indices, dtype=np.uint32)
        cam_models = np.array([int(c.model_id) for c in cameras], dtype=np.uint32)
        obs_cam = img_cams[obs_image_indices]
        obs_meta = np.column_stack(
            (
                np.asarray(obs_image_indices, dtype=np.uint32),
                np.asarray(obs_pt_indices, dtype=np.uint32),
                obs_cam,
                cam_models[obs_cam],
            )
        )
        obs_px_f32 = np.ascontiguousarray(obs_target_px, dtype=np.float32)
        act_one = np.ones(1, dtype=np.uint32)

        with self._commands.runtime.gpu_lock:
            b_q = self._get_buffer("pose_q", "float4", num_views)
            b_t = self._get_buffer("pose_t", "float4", num_views)
            b_intr = self._get_buffer("cam_intr", self._ba_types.intr_type, num_cams)
            b_pts = self._get_buffer("pt_pos", "float4", num_pts)
            b_meta = self._get_buffer("obs_meta", "uint4", n_obs)
            b_px = self._get_buffer("obs_px", "float2", n_obs)
            b_act = self._get_buffer("track_active", "uint", 1)
            b_err = self._get_buffer("err_sq", "float", n_obs)

        with self._commands.recording("tracks_reproj_eval"):
            self._upload(b_q, quats)
            self._upload(b_t, trans_f4)
            self._upload(b_intr, intr_f32)
            self._upload(b_pts, pts_f4)
            self._upload(b_meta, obs_meta)
            self._upload(b_px, obs_px_f32)
            self._upload(b_act, act_one)
            self._dispatch(
                self._k.eval_reproj_sq,
                "tracks_eval_reproj_sq",
                thread_count=linear_thread_count_256(n_obs),
                pose_q=b_q.storage,
                pose_t=b_t.storage,
                cam_intrinsics=b_intr.storage,
                pt_positions=b_pts.storage,
                obs_meta=b_meta.storage,
                obs_target_px=b_px.storage,
                track_active=b_act.storage,
                out_err_sq=b_err.storage,
                num_observations=n_obs,
                filter_by_track_active=0,
                depth_floor=float(depth_floor),
            )
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        check_cancelled(cancel_event)

        with self._commands.runtime.gpu_lock:
            raw = np.frombuffer(b_err.to_numpy().tobytes(), dtype=np.float32)
            return raw[:n_obs].astype(np.float64, copy=True)

    def complete_tracks_gpu(
        self,
        *,
        pool_offsets: np.ndarray,
        pool_images: np.ndarray,
        pool_track_ids: np.ndarray,
        pool_px: np.ndarray,
        pool_world_rays: np.ndarray,
        obs_ok: np.ndarray,
        is_survivor: np.ndarray,
        init_points: np.ndarray,
        cam_rotations: np.ndarray,
        cam_translations: np.ndarray,
        registered_mask: np.ndarray,
        cameras: Sequence[SfMCamera],
        image_camera_indices: np.ndarray,
        max_error_px: float,
        retriangulation_rounds: int,
        cancel_event: Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run multi-round Cauchy midpoint triangulation and final pixel error evaluation on GPU."""
        check_cancelled(cancel_event)
        n_pool = int(is_survivor.shape[0])
        n_obs = int(pool_images.shape[0])
        num_views = int(cam_rotations.shape[0])
        num_cams = len(cameras)

        origin, quats, trans_rel, centers_rel = _compute_world_origin(
            cam_rotations, cam_translations, registered_mask=registered_mask,
        )
        safe_pts = np.where(is_survivor[:, None], init_points - origin[None, :], 0.0)
        pts_f4 = pack_vec3_as_float4(safe_pts, is_survivor.astype(np.float32))
        trans_f4 = pack_vec3_as_float4(trans_rel, 0.0)
        centers_f4 = pack_vec3_as_float4(centers_rel, 0.0)

        intr_f32 = _pack_pixel_intrinsics(cameras)
        img_cams = np.asarray(image_camera_indices, dtype=np.uint32)
        cam_models = np.array([int(c.model_id) for c in cameras], dtype=np.uint32)
        obs_cam = img_cams[pool_images]
        obs_meta = np.column_stack(
            (
                np.asarray(pool_images, dtype=np.uint32),
                np.asarray(pool_track_ids, dtype=np.uint32),
                obs_cam,
                cam_models[obs_cam],
            )
        )
        obs_px_f32 = np.ascontiguousarray(pool_px, dtype=np.float32)
        rays_f4 = pack_vec3_as_float4(
            np.where(obs_ok[:, None], pool_world_rays, 0.0),
            obs_ok.astype(np.float32),
        )
        weights_f32 = obs_ok.astype(np.float32)
        cand_u32 = (~is_survivor).astype(np.uint32)
        offsets_u32 = np.asarray(pool_offsets, dtype=np.uint32)
        inv_max_err_sq = float(1.0 / (max_error_px * max_error_px))

        with self._commands.runtime.gpu_lock:
            b_q = self._get_buffer("pose_q", "float4", num_views)
            b_t = self._get_buffer("pose_t", "float4", num_views)
            b_c = self._get_buffer("cam_centers", "float4", num_views)
            b_intr = self._get_buffer("cam_intr", self._ba_types.intr_type, num_cams)
            b_pts = self._get_buffer("pt_pos", "float4", n_pool)
            b_offsets = self._get_buffer("pt_offsets", "uint", n_pool + 1)
            b_act = self._get_buffer("track_active", "uint", n_pool)
            b_meta = self._get_buffer("obs_meta", "uint4", n_obs)
            b_px = self._get_buffer("obs_px", "float2", n_obs)
            b_rays = self._get_buffer("obs_rays", "float4", n_obs)
            b_w = self._get_buffer("obs_weights", "float", n_obs)
            b_err = self._get_buffer("err_sq", "float", n_obs)

        def record_triangulate() -> None:
            self._dispatch(
                self._k.triangulate_midpoint,
                "tracks_triangulate_midpoint",
                thread_count=linear_thread_count_256(n_pool),
                pt_offsets=b_offsets.storage,
                obs_meta=b_meta.storage,
                obs_world_rays=b_rays.storage,
                cam_centers=b_c.storage,
                obs_weights=b_w.storage,
                track_active=b_act.storage,
                out_points=b_pts.storage,
                num_tracks=n_pool,
                min_eig=1e-5,
                min_chord_dot=1e-5,
            )

        def record_reproj(filter_active: int) -> None:
            self._dispatch(
                self._k.eval_reproj_sq,
                "tracks_eval_reproj_sq",
                thread_count=linear_thread_count_256(n_obs),
                pose_q=b_q.storage,
                pose_t=b_t.storage,
                cam_intrinsics=b_intr.storage,
                pt_positions=b_pts.storage,
                obs_meta=b_meta.storage,
                obs_target_px=b_px.storage,
                track_active=b_act.storage,
                out_err_sq=b_err.storage,
                num_observations=n_obs,
                filter_by_track_active=filter_active,
                depth_floor=1e-9,
            )

        def record_weights() -> None:
            self._dispatch(
                self._k.update_cauchy_weights,
                "tracks_update_cauchy_weights",
                thread_count=linear_thread_count_256(n_obs),
                obs_meta=b_meta.storage,
                obs_world_rays=b_rays.storage,
                err_sq_in=b_err.storage,
                track_active=b_act.storage,
                obs_weights=b_w.storage,
                num_observations=n_obs,
                inv_max_err_sq=inv_max_err_sq,
            )

        has_candidates = bool(np.any(~is_survivor))
        with self._commands.recording("tracks_complete"):
            self._upload(b_q, quats)
            self._upload(b_t, trans_f4)
            self._upload(b_c, centers_f4)
            self._upload(b_intr, intr_f32)
            self._upload(b_pts, pts_f4)
            self._upload(b_offsets, offsets_u32)
            self._upload(b_act, cand_u32)
            self._upload(b_meta, obs_meta)
            self._upload(b_px, obs_px_f32)
            self._upload(b_rays, rays_f4)
            self._upload(b_w, weights_f32)

            if has_candidates:
                record_triangulate()
                for _ in range(retriangulation_rounds):
                    record_reproj(1)
                    record_weights()
                    record_triangulate()
            record_reproj(0)
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        check_cancelled(cancel_event)

        with self._commands.runtime.gpu_lock:
            raw_pts = np.frombuffer(b_pts.to_numpy().tobytes(), dtype=np.float32)
            raw_err = np.frombuffer(b_err.to_numpy().tobytes(), dtype=np.float32)

        pts_gpu = raw_pts[: n_pool * 4].reshape(n_pool, 4)
        cand_points = pts_gpu[:, :3].astype(np.float64) + origin[None, :]
        final_points = np.where(is_survivor[:, None], init_points, cand_points)
        err_sq = raw_err[:n_obs].astype(np.float64, copy=True)
        return final_points, err_sq
