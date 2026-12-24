# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Built-in COLMAP sparse model and image undistorter (CameraModelId 0..4 -> PINHOLE)."""

from __future__ import annotations

import os
import queue
import shutil
import struct
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Event, Lock

import cv2
import numpy as np
import slangpy as spy
from PIL import Image

from trainer.backend.compute.device import Backend, create_device
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.sfm.buffers import linear_thread_count_256

from trainer.backend.sfm.bundle_adjustment import CameraModelId, quat_wxyz_to_rotmat
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import (
    ColmapSparseModel,
    SparseCameraRecord,
    SparseImageRecord,
    SparsePoint3DRecord,
    read_colmap_sparse,
    safe_image_path,
)
from trainer.backend.sfm.view_graph import undistort_keypoints_with_validity

_ZERO_DIST_EPS = 1e-12


@dataclass(frozen=True)
class _CameraUndistortSpec:
    new_camera: SparseCameraRecord
    is_identity: bool
    k_cv: np.ndarray | None
    dist: np.ndarray | None
    k_new_cv: np.ndarray | None


@dataclass
class _UndistortGpuBuffers:
    """Reusable single-image RGBA8 GPU buffers for bounded-VRAM undistortion."""

    device: spy.Device
    src_pixels: spy.NDBuffer
    dst_pixels: spy.NDBuffer
    capacity: int


class GpuImageUndistorter(ComputePass):
    """Streaming GPU Brown-Conrady image undistorter using a single reusable image buffer pair."""

    KERNELS = {
        "undistort_rgba8": ("sfm/image_undistort.slang", "undistortRgba8"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary) -> None:
        super().__init__(commands, kernels)
        self._buffers: _UndistortGpuBuffers | None = None

    def _ensure_capacity(self, pixel_count: int) -> _UndistortGpuBuffers:
        if self._buffers is not None and self._buffers.capacity >= pixel_count:
            return self._buffers
        cap = max(1, int(pixel_count))
        device = self._commands.runtime.device
        src = spy.NDBuffer(device, dtype="uint", shape=(cap,))
        dst = spy.NDBuffer(device, dtype="uint", shape=(cap,))
        self._buffers = _UndistortGpuBuffers(
            device=device,
            src_pixels=src,
            dst_pixels=dst,
            capacity=cap,
        )
        return self._buffers

    def undistort_uint8(
        self, packed_bgra_u32: np.ndarray, spec: _CameraUndistortSpec, channels: int
    ) -> np.ndarray:
        """Undistort a packed (H, W) uint32 BGRA image in VRAM and return uint8 HxW or HxWxC."""
        assert spec.k_cv is not None and spec.dist is not None and spec.k_new_cv is not None
        h, w = int(packed_bgra_u32.shape[0]), int(packed_bgra_u32.shape[1])
        total = w * h
        flat_in = np.ascontiguousarray(packed_bgra_u32.reshape(-1), dtype=np.uint32)
        params = {
            "width": w,
            "height": h,
            "fx_old": float(spec.k_cv[0, 0]),
            "fy_old": float(spec.k_cv[1, 1]),
            "cx_old": float(spec.k_cv[0, 2]),
            "cy_old": float(spec.k_cv[1, 2]),
            "inv_fx_new": 1.0 / float(spec.k_new_cv[0, 0]),
            "inv_fy_new": 1.0 / float(spec.k_new_cv[1, 1]),
            "cx_new": float(spec.k_new_cv[0, 2]),
            "cy_new": float(spec.k_new_cv[1, 2]),
            "k1": float(spec.dist[0]),
            "k2": float(spec.dist[1]),
            "p1": float(spec.dist[2]),
            "p2": float(spec.dist[3]),
            "_pad0": 0,
            "_pad1": 0,
        }
        with self._commands.runtime.gpu_lock:
            bufs = self._ensure_capacity(total)
            if total == bufs.capacity:
                bufs.src_pixels.copy_from_numpy(flat_in)
            else:
                padded = np.zeros(bufs.capacity, dtype=np.uint32)
                padded[:total] = flat_in
                bufs.src_pixels.copy_from_numpy(padded)
        with self._commands.recording("sfm_image_undistort"):
            self._dispatch(
                self._k.undistort_rgba8,
                "sfm_image_undistort",
                thread_count=linear_thread_count_256(total),
                src_pixels=bufs.src_pixels.storage,
                dst_pixels=bufs.dst_pixels.storage,
                params=params,
            )
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        with self._commands.runtime.gpu_lock:
            raw_out = bufs.dst_pixels.to_numpy()[:total]
        bgra = raw_out.view(np.uint8).reshape(h, w, 4)
        if channels == 1:
            return bgra[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return bgra.copy()


def _pack_uint8_to_bgra_u32(raw: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Pack a uint8 1/3/4-channel image into a contiguous (H, W) uint32 view, or None if unsupported."""
    if raw.dtype != np.uint8:
        return None
    if raw.ndim == 2:
        bgra = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
        return bgra.view(np.uint32).reshape(raw.shape[0], raw.shape[1]), 1
    if raw.ndim == 3 and raw.shape[2] == 3:
        bgra = cv2.cvtColor(raw, cv2.COLOR_BGR2BGRA)
        return bgra.view(np.uint32).reshape(raw.shape[0], raw.shape[1]), 3
    if raw.ndim == 3 and raw.shape[2] == 4:
        bgra = np.ascontiguousarray(raw)
        return bgra.view(np.uint32).reshape(raw.shape[0], raw.shape[1]), 4
    return None


def _extract_pinhole_and_distortion(
    cam: SparseCameraRecord,
) -> tuple[float, float, float, float, np.ndarray]:
    """Return (fx, fy, cx, cy, [k1, k2, p1, p2]) from a supported COLMAP camera record."""
    p = np.asarray(cam.params, dtype=np.float64)
    mid = cam.model_id
    if mid == CameraModelId.SIMPLE_PINHOLE:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
        dist = np.zeros(4, dtype=np.float64)
    elif mid == CameraModelId.PINHOLE:
        fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        dist = np.zeros(4, dtype=np.float64)
    elif mid == CameraModelId.SIMPLE_RADIAL:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
        dist = np.array([float(p[3]), 0.0, 0.0, 0.0], dtype=np.float64)
    elif mid == CameraModelId.RADIAL:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
        dist = np.array([float(p[3]), float(p[4]), 0.0, 0.0], dtype=np.float64)
    elif mid == CameraModelId.OPENCV:
        fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        dist = np.array([float(p[4]), float(p[5]), float(p[6]), float(p[7])], dtype=np.float64)
    else:
        raise ValueError(f"unsupported CameraModelId {mid}")
    return fx, fy, cx, cy, dist


def _canonical_camera_key(cam: SparseCameraRecord, alpha: float) -> tuple:
    return (
        int(cam.model_id),
        int(cam.width),
        int(cam.height),
        tuple(np.round(np.asarray(cam.params, dtype=np.float64), 9).tolist()),
        round(float(alpha), 6),
    )


def _build_camera_spec(cam: SparseCameraRecord, *, alpha: float = 0.0) -> _CameraUndistortSpec:
    fx, fy, cx, cy, dist = _extract_pinhole_and_distortion(cam)
    w, h = int(cam.width), int(cam.height)
    if w <= 0 or h <= 0:
        raise ValueError(f"camera {cam.camera_id} has non-positive dimensions ({w}, {h})")
    if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0.0 and fy > 0.0):
        raise ValueError(f"camera {cam.camera_id} has invalid focal lengths ({fx}, {fy})")

    if float(np.max(np.abs(dist))) <= _ZERO_DIST_EPS:
        new_cam = SparseCameraRecord(
            camera_id=cam.camera_id,
            model_id=CameraModelId.PINHOLE,
            width=w,
            height=h,
            params=np.array([fx, fy, cx, cy], dtype=np.float64),
        )
        return _CameraUndistortSpec(
            new_camera=new_cam,
            is_identity=True,
            k_cv=None,
            dist=None,
            k_new_cv=None,
        )

    # COLMAP places top-left pixel center at (0.5, 0.5); OpenCV remap places it at (0.0, 0.0).
    k_cv = np.array(
        [[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    k_new_cv, _ = cv2.getOptimalNewCameraMatrix(
        k_cv,
        dist,
        (w, h),
        alpha=float(alpha),
        newImgSize=(w, h),
    )
    if (
        k_new_cv is None
        or not np.all(np.isfinite(k_new_cv))
        or float(k_new_cv[0, 0]) <= 1.0
        or float(k_new_cv[1, 1]) <= 1.0
    ):
        k_new_cv = k_cv.copy()

    new_params = np.array(
        [
            float(k_new_cv[0, 0]),
            float(k_new_cv[1, 1]),
            float(k_new_cv[0, 2]) + 0.5,
            float(k_new_cv[1, 2]) + 0.5,
        ],
        dtype=np.float64,
    )
    new_cam = SparseCameraRecord(
        camera_id=cam.camera_id,
        model_id=CameraModelId.PINHOLE,
        width=w,
        height=h,
        params=new_params,
    )
    return _CameraUndistortSpec(
        new_camera=new_cam,
        is_identity=False,
        k_cv=k_cv,
        dist=dist,
        k_new_cv=k_new_cv,
    )


def _materialize_remap_pair(spec: _CameraUndistortSpec) -> tuple[np.ndarray, np.ndarray]:
    assert spec.k_cv is not None and spec.dist is not None and spec.k_new_cv is not None
    w, h = spec.new_camera.width, spec.new_camera.height
    return cv2.initUndistortRectifyMap(
        spec.k_cv,
        spec.dist,
        None,
        spec.k_new_cv,
        (w, h),
        cv2.CV_32FC1,
    )


def _probe_image_dimensions(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"source image not found: {path}")
    try:
        with Image.open(path) as pil_im:
            return int(pil_im.width), int(pil_im.height)
    except (OSError, ValueError):
        arr = _read_image_any_path(path)
        return int(arr.shape[1]), int(arr.shape[0])


def _read_image_any_path(path: Path) -> np.ndarray:
    flags = cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_UNCHANGED
    arr = cv2.imread(str(path), flags)
    if arr is None and path.is_file():
        arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if arr is None:
        if not path.exists():
            raise FileNotFoundError(f"source image not found: {path}")
        raise OSError(f"failed to decode source image: {path}")
    return arr


def _write_image_any_path(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), arr):
        ext = path.suffix or ".png"
        ok, buf = cv2.imencode(ext, arr)
        if not ok:
            raise OSError(f"failed to encode undistorted image: {path}")
        buf.tofile(path)


def _transform_points2d_checked(
    old_cam: SparseCameraRecord,
    spec: _CameraUndistortSpec,
    xy: np.ndarray,
    point3d_ids: np.ndarray,
    *,
    precomputed: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Transform 2D keypoints to undistorted PINHOLE pixels and invalidate out-of-bounds/non-invertible entries.

    Returns ``(new_xy, new_point3d_ids, dropped_point2d_indices)``.
    """
    n_pts = int(xy.shape[0])
    if n_pts == 0:
        return xy.copy(), point3d_ids.copy(), set()

    w = float(spec.new_camera.width)
    h = float(spec.new_camera.height)
    new_ids = point3d_ids.copy()

    if spec.is_identity:
        out_xy = xy.copy()
        valid_2d = (
            np.all(np.isfinite(out_xy), axis=1)
            & (out_xy[:, 0] >= 0.0)
            & (out_xy[:, 0] <= w)
            & (out_xy[:, 1] >= 0.0)
            & (out_xy[:, 1] <= h)
        )
    else:
        if precomputed is None:
            norm_xy, _, valid_undist = undistort_keypoints_with_validity(
                old_cam.model_id, old_cam.params, xy, max_roundtrip_px=0.5
            )
        else:
            norm_xy, valid_undist = precomputed
        fx_new, fy_new, cx_new, cy_new = spec.new_camera.params
        out_xy = np.empty_like(xy, dtype=np.float64)
        out_xy[:, 0] = fx_new * norm_xy[:, 0] + cx_new
        out_xy[:, 1] = fy_new * norm_xy[:, 1] + cy_new
        valid_2d = (
            valid_undist
            & np.all(np.isfinite(out_xy), axis=1)
            & (out_xy[:, 0] >= 0.0)
            & (out_xy[:, 0] <= w)
            & (out_xy[:, 1] >= 0.0)
            & (out_xy[:, 1] <= h)
        )

    dropped: set[int] = set()
    bad_idxs = np.flatnonzero(~valid_2d)
    if bad_idxs.size > 0:
        out_xy[bad_idxs] = np.clip(
            np.nan_to_num(out_xy[bad_idxs], nan=0.0, posinf=w, neginf=0.0),
            [0.0, 0.0],
            [w, h],
        )
        for idx in bad_idxs.tolist():
            if int(new_ids[idx]) >= 0:
                dropped.add(int(idx))
            new_ids[idx] = -1
    return out_xy, new_ids, dropped


def _sample_rgb_from_raw(
    raw: np.ndarray, xy: np.ndarray, point3d_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample RGB uint8 colors from an already-decoded BGR/gray image at tracked 2D points."""
    tracked = np.flatnonzero(point3d_ids >= 0)
    if tracked.size == 0:
        return None
    h, w = int(raw.shape[0]), int(raw.shape[1])
    coords = np.rint(xy[tracked]).astype(np.int64)
    in_b = (
        (coords[:, 0] >= 0) & (coords[:, 0] < w)
        & (coords[:, 1] >= 0) & (coords[:, 1] < h)
    )
    if not np.any(in_b):
        return None
    tracked = tracked[in_b]
    px = coords[in_b, 0]
    py = coords[in_b, 1]
    if raw.ndim == 2:
        vals = raw[py, px]
        rgb = np.stack([vals, vals, vals], axis=1).astype(np.uint8, copy=False)
    elif raw.shape[2] >= 3:
        rgb = raw[py, px, 2::-1].astype(np.uint8, copy=True)
    else:
        vals = raw[py, px, 0]
        rgb = np.stack([vals, vals, vals], axis=1).astype(np.uint8, copy=False)
    return point3d_ids[tracked].astype(np.int64, copy=False), rgb


def _recompute_and_prune_points3d(
    cameras: dict[int, SparseCameraRecord],
    images: list[SparseImageRecord],
    points3d: list[SparsePoint3DRecord],
    dropped_by_image: dict[int, set[int]],
    *,
    sampled_rgb: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> list[SparsePoint3DRecord]:
    if not points3d:
        return []
    n_pts = len(points3d)
    if not images:
        return []

    sorted_imgs = sorted(images, key=lambda im: int(im.image_id))
    img_ids_sorted = np.array([int(im.image_id) for im in sorted_imgs], dtype=np.int64)
    n_imgs = len(sorted_imgs)
    rot_all = np.stack([quat_wxyz_to_rotmat(im.quat_wxyz[None, :])[0] for im in sorted_imgs], axis=0)
    trans_all = np.stack([im.trans for im in sorted_imgs], axis=0)
    cam_params_all = np.stack(
        [np.asarray(cameras[im.camera_id].params[:4], dtype=np.float64) for im in sorted_imgs],
        axis=0,
    )
    img_p2d_counts = np.array([int(im.points2d_xy.shape[0]) for im in sorted_imgs], dtype=np.int64)
    img_p2d_offsets = np.zeros(n_imgs + 1, dtype=np.int64)
    np.cumsum(img_p2d_counts, out=img_p2d_offsets[1:])
    total_p2d = int(img_p2d_offsets[-1])
    if total_p2d == 0:
        return []
    flat_p2d_xy = np.concatenate([im.points2d_xy for im in sorted_imgs], axis=0)
    flat_p3d_ids = np.concatenate([im.point3d_ids for im in sorted_imgs], axis=0)

    track_lens = np.array([int(pt.track_image_ids.shape[0]) for pt in points3d], dtype=np.int64)
    total_obs = int(np.sum(track_lens))
    if total_obs == 0:
        return []

    obs_img_ids = np.concatenate([pt.track_image_ids.astype(np.int64, copy=False) for pt in points3d])
    obs_p2d_idxs = np.concatenate([pt.track_point2d_idxs.astype(np.int64, copy=False) for pt in points3d])
    obs_pt_pos = np.repeat(np.arange(n_pts, dtype=np.int64), track_lens)
    pt_ids_arr = np.array([int(pt.point3d_id) for pt in points3d], dtype=np.int64)
    pt_xyz_arr = np.stack([pt.xyz for pt in points3d], axis=0)

    pos = np.searchsorted(img_ids_sorted, obs_img_ids)
    in_imgs = (pos < n_imgs) & (img_ids_sorted[np.minimum(pos, n_imgs - 1)] == obs_img_ids)
    safe_pos = np.where(in_imgs, pos, 0)
    in_bounds = in_imgs & (obs_p2d_idxs >= 0) & (obs_p2d_idxs < img_p2d_counts[safe_pos])
    flat_idx = img_p2d_offsets[safe_pos] + np.where(in_bounds, obs_p2d_idxs, 0)
    obs_keep = in_bounds & (flat_p3d_ids[np.minimum(flat_idx, max(total_p2d - 1, 0))] == pt_ids_arr[obs_pt_pos])
    if dropped_by_image and np.any(obs_keep):
        for k_idx in np.flatnonzero(obs_keep).tolist():
            d_set = dropped_by_image.get(int(obs_img_ids[k_idx]))
            if d_set and int(obs_p2d_idxs[k_idx]) in d_set:
                obs_keep[k_idx] = False

    kept_counts = np.bincount(obs_pt_pos[obs_keep], minlength=n_pts)
    lone_mask = obs_keep & (kept_counts[obs_pt_pos] == 1)
    if np.any(lone_mask):
        for k_idx in np.flatnonzero(lone_mask).tolist():
            sorted_imgs[int(safe_pos[k_idx])].point3d_ids[int(obs_p2d_idxs[k_idx])] = -1

    surv_pt_mask = kept_counts >= 2
    if not np.any(surv_pt_mask):
        return []

    final_obs_mask = obs_keep & surv_pt_mask[obs_pt_pos]
    k_img_pos = safe_pos[final_obs_mask]
    k_pt_pos = obs_pt_pos[final_obs_mask]
    k_flat_p2d = flat_idx[final_obs_mask]
    k_img_ids = obs_img_ids[final_obs_mask].astype(np.int32)
    k_p2d_idxs = obs_p2d_idxs[final_obs_mask].astype(np.int32)

    p_cam = np.einsum("kij,kj->ki", rot_all[k_img_pos], pt_xyz_arr[k_pt_pos]) + trans_all[k_img_pos]
    z_ok = p_cam[:, 2] > 1e-6
    safe_z = np.where(z_ok, p_cam[:, 2], 1.0)
    cp = cam_params_all[k_img_pos]
    pred_x = cp[:, 0] * (p_cam[:, 0] / safe_z) + cp[:, 2]
    pred_y = cp[:, 1] * (p_cam[:, 1] / safe_z) + cp[:, 3]
    obs_xy = flat_p2d_xy[k_flat_p2d]
    obs_err = np.where(z_ok, np.hypot(pred_x - obs_xy[:, 0], pred_y - obs_xy[:, 1]), 0.0)

    err_sum = np.bincount(k_pt_pos, weights=obs_err, minlength=n_pts)
    err_cnt = np.bincount(k_pt_pos, weights=z_ok.astype(np.float64), minlength=n_pts)

    surv_indices = np.flatnonzero(surv_pt_mask)
    surv_counts = kept_counts[surv_indices]
    split_pts = np.cumsum(surv_counts[:-1])
    img_slices = np.split(k_img_ids, split_pts)
    p2d_slices = np.split(k_p2d_idxs, split_pts)

    pt_rgb_override: np.ndarray | None = None
    if sampled_rgb is not None:
        valid_samples = [s for s in sampled_rgb if s is not None]
        if valid_samples:
            s_ids = np.concatenate([s[0] for s in valid_samples])
            s_cols = np.concatenate([s[1] for s in valid_samples], axis=0)
            s_pos = np.searchsorted(pt_ids_arr, s_ids)
            in_pts = (s_pos < n_pts) & (pt_ids_arr[np.minimum(s_pos, n_pts - 1)] == s_ids)
            if np.any(in_pts):
                s_pos = s_pos[in_pts]
                s_cols = s_cols[in_pts]
                rgb_cnt = np.bincount(s_pos, minlength=n_pts)
                rgb_sum = np.zeros((n_pts, 3), dtype=np.float64)
                for ch in range(3):
                    rgb_sum[:, ch] = np.bincount(
                        s_pos, weights=s_cols[:, ch].astype(np.float64), minlength=n_pts
                    )
                has_rgb = rgb_cnt > 0
                pt_rgb_override = np.full((n_pts, 3), 128, dtype=np.uint8)
                pt_rgb_override[has_rgb] = np.clip(
                    np.rint(rgb_sum[has_rgb] / rgb_cnt[has_rgb, None]), 0.0, 255.0
                ).astype(np.uint8)

    updated: list[SparsePoint3DRecord] = []
    for idx_out, pt_i in enumerate(surv_indices.tolist()):
        pt = points3d[pt_i]
        cnt = int(err_cnt[pt_i])
        mean_err = float(err_sum[pt_i] / cnt) if cnt > 0 else float(pt.error)
        rgb_val = pt_rgb_override[pt_i].copy() if pt_rgb_override is not None else pt.rgb.copy()
        updated.append(
            SparsePoint3DRecord(
                point3d_id=pt.point3d_id,
                xyz=pt.xyz.copy(),
                rgb=rgb_val,
                error=mean_err,
                track_image_ids=img_slices[idx_out],
                track_point2d_idxs=p2d_slices[idx_out],
            )
        )
    return updated


def _write_sparse_records_bin(sparse_out: Path, model: ColmapSparseModel) -> None:
    sparse_out.mkdir(parents=True, exist_ok=True)

    sorted_cam_ids = sorted(model.cameras)
    with (sparse_out / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(sorted_cam_ids)))
        for cid in sorted_cam_ids:
            cam = model.cameras[cid]
            p = np.asarray(cam.params, dtype=np.float64)
            f.write(
                struct.pack(
                    "<iIQQ",
                    int(cam.camera_id),
                    int(cam.model_id),
                    int(cam.width),
                    int(cam.height),
                )
            )
            f.write(struct.pack(f"<{p.size}d", *p.tolist()))

    pt2d_dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
    with (sparse_out / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(model.images)))
        for im in model.images:
            q = im.quat_wxyz
            t = im.trans
            f.write(struct.pack("<i", int(im.image_id)))
            f.write(struct.pack("<4d", float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            f.write(struct.pack("<3d", float(t[0]), float(t[1]), float(t[2])))
            f.write(struct.pack("<i", int(im.camera_id)))
            f.write(im.name.encode("utf-8") + b"\x00")
            n_p2d = int(im.points2d_xy.shape[0])
            f.write(struct.pack("<Q", n_p2d))
            if n_p2d > 0:
                recs = np.empty(n_p2d, dtype=pt2d_dtype)
                recs["xy"] = im.points2d_xy
                recs["id"] = im.point3d_ids
                f.write(recs.tobytes())

    pt_hdr = struct.Struct("<Q3d3BdQ")
    track_dtype = np.dtype([("img_id", "<i4"), ("pt2d_idx", "<i4")])
    with (sparse_out / "points3D.bin").open("wb", buffering=4 * 1024 * 1024) as f:
        f.write(struct.pack("<Q", len(model.points3d)))
        if model.points3d:
            track_lens = [int(pt.track_image_ids.shape[0]) for pt in model.points3d]
            total_tr = sum(track_lens)
            all_tr = np.empty(total_tr, dtype=track_dtype)
            if total_tr > 0:
                all_tr["img_id"] = np.concatenate(
                    [pt.track_image_ids.astype(np.int32, copy=False) for pt in model.points3d if pt.track_image_ids.shape[0] > 0]
                )
                all_tr["pt2d_idx"] = np.concatenate(
                    [pt.track_point2d_idxs.astype(np.int32, copy=False) for pt in model.points3d if pt.track_point2d_idxs.shape[0] > 0]
                )
            tr_bytes = memoryview(all_tr.view(np.uint8))
            tr_off = 0
            pack_hdr = pt_hdr.pack
            for pt, t_len in zip(model.points3d, track_lens):
                xyz = pt.xyz
                rgb = pt.rgb
                f.write(
                    pack_hdr(
                        int(pt.point3d_id),
                        float(xyz[0]),
                        float(xyz[1]),
                        float(xyz[2]),
                        int(rgb[0]),
                        int(rgb[1]),
                        int(rgb[2]),
                        float(pt.error),
                        t_len,
                    )
                )
                if t_len > 0:
                    nxt = tr_off + t_len * 8
                    f.write(tr_bytes[tr_off:nxt])
                    tr_off = nxt


def undistort_sparse_model(
    sparse_in_dir: str | Path,
    image_in_dir: str | Path,
    output_dir: str | Path,
    *,
    alpha: float = 0.0,
    num_workers: int | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_event: Event | None = None,
    src_model: ColmapSparseModel | None = None,
    sample_point_colors: bool = False,
    device: spy.Device | None = None,
    gpu_lock: Lock | None = None,
    backend: Backend | None = None,
) -> Path:
    """Undistort a COLMAP sparse model (models 0..4) and its images into PINHOLE format.

    Groups images by canonical camera geometry, bounds concurrently materialized remap
    grids by the worker count, validates raster dimensions, and prunes invalid 2D-3D links.
    """
    check_cancelled(cancel_event)
    if not np.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be finite in [0.0, 1.0], got {alpha}")

    log = progress if progress is not None else (lambda _m: None)
    img_root = Path(image_in_dir).resolve()
    out_root = Path(output_dir)
    out_sparse = out_root / "sparse" / "0"
    out_images = (out_root / "images").resolve()
    if out_images == img_root:
        raise ValueError("undistorted images must be written to a separate directory")
    out_sparse.mkdir(parents=True, exist_ok=True)
    out_images.mkdir(parents=True, exist_ok=True)

    if src_model is None:
        src_model = read_colmap_sparse(sparse_in_dir)
    specs: dict[int, _CameraUndistortSpec] = {
        cid: _build_camera_spec(cam, alpha=float(alpha))
        for cid, cam in src_model.cameras.items()
    }
    new_cameras: dict[int, SparseCameraRecord] = {
        cid: spec.new_camera for cid, spec in specs.items()
    }

    # Group images by canonical camera parameters so per-camera remap grids are built at most
    # once per unique optical geometry and released immediately after that group finishes.
    groups: dict[tuple, tuple[_CameraUndistortSpec, list[tuple[int, SparseImageRecord]]]] = {}
    for im_pos, im in enumerate(src_model.images):
        cam = src_model.cameras[im.camera_id]
        key = _canonical_camera_key(cam, float(alpha))
        if key not in groups:
            groups[key] = (specs[im.camera_id], [])
        groups[key][1].append((im_pos, im))

    total_imgs = len(src_model.images)
    total_units = total_imgs + 1
    done_imgs = 0
    sampled_rgb: list[tuple[np.ndarray, np.ndarray] | None] | None = (
        [None] * total_imgs if sample_point_colors else None
    )

    pool_workers = num_workers if num_workers is not None else min(8, os.cpu_count() or 4)
    parallel_singletons = sum(len(grp) == 1 for _, grp in groups.values()) > 1
    has_gpu_work = any(
        (not spec.is_identity) and (device is not None or (backend is not None and len(grp) >= 4))
        and (len(grp) > 1 or not parallel_singletons)
        for spec, grp in groups.values()
    )
    owned_device = False
    gpu_device = device
    if gpu_device is None and has_gpu_work and backend is not None:
        gpu_device = create_device(backend)
        owned_device = True

    gpu_undistorter: GpuImageUndistorter | None = None
    if gpu_device is not None and has_gpu_work:
        try:
            rt = GpuRuntime(gpu_device, gpu_lock=gpu_lock)
            gpu_undistorter = GpuImageUndistorter(CommandRecorder(rt), KernelLibrary(gpu_device))
        except BaseException:
            if owned_device:
                gpu_device.close()
            raise

    def process_cpu_image(
        item: tuple[int, SparseImageRecord],
        spec: _CameraUndistortSpec,
        maps: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        im_pos, im = item
        check_cancelled(cancel_event)
        src_path = safe_image_path(img_root, im.name)
        dst_path = safe_image_path(out_images, im.name)
        expected = (spec.new_camera.width, spec.new_camera.height)
        if spec.is_identity:
            if sampled_rgb is not None and np.any(im.point3d_ids >= 0):
                raw = _read_image_any_path(src_path)
                actual = (int(raw.shape[1]), int(raw.shape[0]))
                sampled_rgb[im_pos] = _sample_rgb_from_raw(raw, im.points2d_xy, im.point3d_ids)
            else:
                actual = _probe_image_dimensions(src_path)
            if actual != expected:
                raise ValueError(
                    f"image {im.name!r} dimensions ({actual[0]}x{actual[1]}) do not match "
                    f"camera {im.camera_id} metadata ({expected[0]}x{expected[1]})"
                )
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if src_path.resolve() != dst_path.resolve():
                shutil.copy2(src_path, dst_path)
            return

        raw = _read_image_any_path(src_path)
        actual = (int(raw.shape[1]), int(raw.shape[0]))
        if actual != expected:
            raise ValueError(
                f"image {im.name!r} dimensions ({actual[0]}x{actual[1]}) do not match "
                f"camera {im.camera_id} metadata ({expected[0]}x{expected[1]})"
            )
        if sampled_rgb is not None:
            sampled_rgb[im_pos] = _sample_rgb_from_raw(raw, im.points2d_xy, im.point3d_ids)
        assert maps is not None
        remapped = cv2.remap(raw, maps[0], maps[1], interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        _write_image_any_path(dst_path, remapped)

    try:
        # A scene with per-image intrinsics commonly has hundreds of one-image groups.
        # Each group used to create its own pool and decode/remap/encode serially.
        # Run those groups together, retaining at most one map per active worker.
        singleton_groups = (
            [(spec, items[0]) for spec, items in groups.values() if len(items) == 1]
            if parallel_singletons else []
        )
        if len(singleton_groups) > 1:
            def process_singleton(group: tuple[_CameraUndistortSpec, tuple[int, SparseImageRecord]]) -> None:
                spec, item = group
                check_cancelled(cancel_event)
                maps = None if spec.is_identity else _materialize_remap_pair(spec)
                process_cpu_image(item, spec, maps)

            largest_map_bytes = max(
                (int(spec.new_camera.width) * int(spec.new_camera.height) * 8
                 for spec, _ in singleton_groups if not spec.is_identity),
                default=1,
            )
            # Two float32 maps per image. Keep the aggregate maps bounded even
            # for very large images; one image may itself exceed this budget.
            singleton_workers = min(pool_workers, max(1, (256 * 1024 * 1024) // largest_map_bytes))
            prev_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            try:
                with ThreadPoolExecutor(max_workers=singleton_workers) as pool:
                    futures = [pool.submit(process_singleton, group) for group in singleton_groups]
                    for fut in as_completed(futures):
                        fut.result()
                        check_cancelled(cancel_event)
                        done_imgs += 1
                        log(f"[undistort] processed image [{done_imgs}/{total_units}]")
            finally:
                cv2.setNumThreads(prev_cv_threads)

        for spec, group_imgs in groups.values():
            check_cancelled(cancel_event)
            if len(singleton_groups) > 1 and len(group_imgs) == 1:
                continue
            expected_w, expected_h = spec.new_camera.width, spec.new_camera.height

            if gpu_undistorter is not None and not spec.is_identity:
                # Bounded-RAM producer-consumer: CPU decode -> single-slot GPU remap -> bounded write queue.
                max_write_q = max(4, min(16, pool_workers * 2))
                write_q: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue(maxsize=max_write_q)
                write_errors: list[BaseException] = []
                decode_sem = threading.BoundedSemaphore(max(4, min(8, pool_workers * 2)))
                abort_ev = threading.Event()

                def writer_loop() -> None:
                    while True:
                        item = write_q.get()
                        if item is None:
                            write_q.task_done()
                            break
                        dst_p, img_arr = item
                        try:
                            _write_image_any_path(dst_p, img_arr)
                        except BaseException as exc:  # noqa: BLE001
                            write_errors.append(exc)
                        finally:
                            del img_arr
                            write_q.task_done()

                def decode_one(
                    item: tuple[int, SparseImageRecord],
                    _ew: int = expected_w,
                    _eh: int = expected_h,
                ) -> tuple[Path, np.ndarray | None, tuple[np.ndarray, int] | None] | None:
                    im_pos, im = item
                    while not decode_sem.acquire(timeout=0.05):
                        if abort_ev.is_set() or (cancel_event is not None and cancel_event.is_set()):
                            return None
                    try:
                        if abort_ev.is_set():
                            decode_sem.release()
                            return None
                        check_cancelled(cancel_event)
                        src_path = safe_image_path(img_root, im.name)
                        dst_path = safe_image_path(out_images, im.name)
                        raw = _read_image_any_path(src_path)
                        actual_w, actual_h = int(raw.shape[1]), int(raw.shape[0])
                        if (actual_w, actual_h) != (_ew, _eh):
                            raise ValueError(
                                f"image {im.name!r} dimensions ({actual_w}x{actual_h}) do not match "
                                f"camera {im.camera_id} metadata ({_ew}x{_eh})"
                            )
                        if sampled_rgb is not None:
                            sampled_rgb[im_pos] = _sample_rgb_from_raw(
                                raw, im.points2d_xy, im.point3d_ids
                            )
                        packed = _pack_uint8_to_bgra_u32(raw)
                        if packed is not None:
                            return dst_path, None, packed
                        return dst_path, raw, None
                    except BaseException:
                        decode_sem.release()
                        raise

                prev_cv_threads = cv2.getNumThreads()
                cv2.setNumThreads(1)
                cpu_fallback_maps: tuple[np.ndarray, np.ndarray] | None = None
                decode_workers = min(4, pool_workers)
                try:
                    with (
                        ThreadPoolExecutor(max_workers=decode_workers) as decode_pool,
                        ThreadPoolExecutor(max_workers=pool_workers) as write_pool,
                    ):
                        writer_futs = [write_pool.submit(writer_loop) for _ in range(pool_workers)]
                        try:
                            pending_items = iter(group_imgs)
                            dec_futs = {
                                decode_pool.submit(decode_one, item)
                                for item in islice(pending_items, decode_workers)
                            }
                            while dec_futs:
                                done, dec_futs = wait(dec_futs, return_when=FIRST_COMPLETED)
                                while done:
                                    fut = done.pop()
                                    if write_errors:
                                        raise write_errors[0]
                                    decoded = fut.result()
                                    del fut
                                    next_item = next(pending_items, None)
                                    if next_item is not None:
                                        dec_futs.add(decode_pool.submit(decode_one, next_item))
                                    if decoded is None:
                                        check_cancelled(cancel_event)
                                        continue
                                    dst_path, raw_fallback, packed = decoded
                                    try:
                                        if packed is not None:
                                            packed_u32, ch = packed
                                            out_img = gpu_undistorter.undistort_uint8(
                                                packed_u32, spec, ch
                                            )
                                            del packed_u32
                                        else:
                                            assert raw_fallback is not None
                                            if cpu_fallback_maps is None:
                                                cpu_fallback_maps = _materialize_remap_pair(spec)
                                            out_img = cv2.remap(
                                                raw_fallback,
                                                cpu_fallback_maps[0],
                                                cpu_fallback_maps[1],
                                                interpolation=cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_CONSTANT,
                                            )
                                    finally:
                                        decode_sem.release()
                                    write_q.put((dst_path, out_img))
                                    del decoded, packed, raw_fallback, out_img
                                    check_cancelled(cancel_event)
                                    done_imgs += 1
                                    log(f"[undistort] processed image [{done_imgs}/{total_units}]")
                                del done
                        finally:
                            abort_ev.set()
                            for _ in range(pool_workers):
                                write_q.put(None)
                            for wf in writer_futs:
                                wf.result()
                        if write_errors:
                            raise write_errors[0]
                finally:
                    cv2.setNumThreads(prev_cv_threads)
                continue

            map_pair: tuple[np.ndarray, np.ndarray] | None = (
                None if spec.is_identity else _materialize_remap_pair(spec)
            )

            prev_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            try:
                with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                    futures = [pool.submit(process_cpu_image, im, spec, map_pair) for im in group_imgs]
                    for fut in as_completed(futures):
                        fut.result()
                        check_cancelled(cancel_event)
                        done_imgs += 1
                        log(f"[undistort] processed image [{done_imgs}/{total_units}]")
            finally:
                cv2.setNumThreads(prev_cv_threads)

            del map_pair
    finally:
        if owned_device and gpu_device is not None:
            gpu_device.close()

    # Batch keypoint undistortion once per non-identity camera across all its images.
    batched_undist_by_img: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    imgs_by_cam: dict[int, list[SparseImageRecord]] = {}
    for im in src_model.images:
        if not specs[im.camera_id].is_identity and im.points2d_xy.shape[0] > 0:
            imgs_by_cam.setdefault(im.camera_id, []).append(im)
    for cid, cam_imgs in imgs_by_cam.items():
        check_cancelled(cancel_event)
        old_cam = src_model.cameras[cid]
        all_xy = np.concatenate([im.points2d_xy for im in cam_imgs], axis=0)
        norm_xy_all, _, valid_all = undistort_keypoints_with_validity(
            old_cam.model_id, old_cam.params, all_xy, max_roundtrip_px=0.5
        )
        offset = 0
        for im in cam_imgs:
            n_im = int(im.points2d_xy.shape[0])
            batched_undist_by_img[im.image_id] = (
                norm_xy_all[offset : offset + n_im],
                valid_all[offset : offset + n_im],
            )
            offset += n_im

    new_images: list[SparseImageRecord] = []
    dropped_by_image: dict[int, set[int]] = {}
    for im in src_model.images:
        check_cancelled(cancel_event)
        old_cam = src_model.cameras[im.camera_id]
        spec = specs[im.camera_id]
        new_xy, new_ids, dropped = _transform_points2d_checked(
            old_cam,
            spec,
            im.points2d_xy,
            im.point3d_ids,
            precomputed=batched_undist_by_img.get(im.image_id),
        )
        if dropped:
            dropped_by_image[im.image_id] = dropped
        new_images.append(
            SparseImageRecord(
                image_id=im.image_id,
                quat_wxyz=im.quat_wxyz.copy(),
                trans=im.trans.copy(),
                camera_id=im.camera_id,
                name=im.name,
                points2d_xy=new_xy,
                point3d_ids=new_ids,
            )
        )

    new_points3d = _recompute_and_prune_points3d(
        new_cameras, new_images, src_model.points3d, dropped_by_image, sampled_rgb=sampled_rgb,
    )
    check_cancelled(cancel_event)
    _write_sparse_records_bin(
        out_sparse,
        ColmapSparseModel(
            cameras=new_cameras,
            images=new_images,
            points3d=new_points3d,
        ),
    )
    log(f"[undistort] wrote undistorted sparse model [{total_units}/{total_units}]")
    return out_root
