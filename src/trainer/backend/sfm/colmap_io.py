# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP SQLite database.db reader and binary/text sparse reconstruction reader/writer.

Implements the public COLMAP SQLite and sparse binary/text schemas with strict preflight
blob-size, keypoint-bounds, finiteness, and correspondence-provenance validation.
"""

from __future__ import annotations

import math
import os
import sqlite3
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path, PureWindowsPath
from threading import Event
from typing import BinaryIO

import cv2
import numpy as np

from trainer.backend.sfm.bundle_adjustment import (
    CAMERA_MODEL_PARAM_COUNTS,
    CameraModelId,
    colmap_project_points,
    quat_wxyz_to_rotmat,
)
from trainer.backend.sfm.cancellation import check_cancelled

COLMAP_MAX_IMAGE_ID = 2147483647
_DTYPE_U4 = np.dtype("<u4")
_DTYPE_F4 = np.dtype("<f4")
_DTYPE_F8 = np.dtype("<f8")
_INT32_MAX = np.iinfo(np.int32).max

_MODEL_ID_BY_NAME: dict[str, CameraModelId] = {
    "SIMPLE_PINHOLE": CameraModelId.SIMPLE_PINHOLE,
    "PINHOLE": CameraModelId.PINHOLE,
    "SIMPLE_RADIAL": CameraModelId.SIMPLE_RADIAL,
    "RADIAL": CameraModelId.RADIAL,
    "OPENCV": CameraModelId.OPENCV,
}


class TwoViewConfig(IntEnum):
    """Public COLMAP TwoViewGeometry::ConfigurationType integer codes."""

    UNDEFINED = 0
    DEGENERATE = 1
    CALIBRATED = 2
    UNCALIBRATED = 3
    PLANAR = 4
    PANORAMIC = 5
    PLANAR_OR_PANORAMIC = 6
    WATERMARK = 7
    MULTIPLE = 8


_INVALID_TWO_VIEW_CONFIGS = frozenset(
    {
        int(TwoViewConfig.UNDEFINED),
        int(TwoViewConfig.DEGENERATE),
        int(TwoViewConfig.WATERMARK),
        int(TwoViewConfig.MULTIPLE),
    }
)


def encode_pair_id(image_id1: int, image_id2: int) -> int:
    """Encode a COLMAP unordered image pair ID with smaller image_id first."""
    a, b = (int(image_id1), int(image_id2))
    if a < 0 or b < 0 or a >= COLMAP_MAX_IMAGE_ID or b >= COLMAP_MAX_IMAGE_ID:
        raise ValueError(f"image IDs ({a}, {b}) out of valid COLMAP range [0, {COLMAP_MAX_IMAGE_ID})")
    if a > b:
        a, b = b, a
    return a * COLMAP_MAX_IMAGE_ID + b


def decode_pair_id(pair_id: int) -> tuple[int, int]:
    """Decode a COLMAP pair_id into (image_id1, image_id2)."""
    pid = int(pair_id)
    if pid < 0:
        return -1, -1
    id1, id2 = divmod(pid, COLMAP_MAX_IMAGE_ID)
    return int(id1), int(id2)


@dataclass
class SfMCamera:
    """Contiguously indexed camera model loaded from COLMAP database.db."""

    camera_idx: int
    orig_camera_id: int
    model_id: CameraModelId
    width: int
    height: int
    params: np.ndarray
    has_prior_focal_length: bool

    @property
    def fx(self) -> float:
        return float(self.params[0])

    @property
    def fy(self) -> float:
        if self.model_id in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            return float(self.params[1])
        return float(self.params[0])

    @property
    def min_focal(self) -> float:
        return min(self.fx, self.fy)

    @property
    def aspect_ratio(self) -> float:
        return self.fy / max(self.fx, 1e-12)

    @property
    def focal_length(self) -> float:
        if self.model_id in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            return 0.5 * float(self.params[0] + self.params[1])
        return float(self.params[0])

    @property
    def principal_point(self) -> tuple[float, float]:
        if self.model_id in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            return float(self.params[2]), float(self.params[3])
        return float(self.params[1]), float(self.params[2])

    @property
    def has_nonzero_distortion(self) -> bool:
        if self.model_id in (CameraModelId.SIMPLE_PINHOLE, CameraModelId.PINHOLE):
            return False
        if self.model_id == CameraModelId.SIMPLE_RADIAL:
            return abs(float(self.params[3])) > 1e-12
        if self.model_id == CameraModelId.RADIAL:
            return max(abs(float(self.params[3])), abs(float(self.params[4]))) > 1e-12
        return float(np.max(np.abs(self.params[4:8]))) > 1e-12

    def scale_focal(self, factor: float) -> None:
        """Scale camera focal length(s) by ``factor`` while preserving prior fy / fx aspect ratio."""
        s = float(factor)
        if not np.isfinite(s) or s <= 0.0:
            raise ValueError(f"focal scale factor must be finite and > 0, got {factor}")
        if self.model_id in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            self.params[0] = float(self.params[0]) * s
            self.params[1] = float(self.params[1]) * s
        else:
            self.params[0] = float(self.params[0]) * s

    def set_uniform_focal(self, focal: float) -> None:
        if self.model_id in (CameraModelId.PINHOLE, CameraModelId.OPENCV):
            self.params[0] = float(focal)
            self.params[1] = float(focal)
        else:
            self.params[0] = float(focal)

    def intrinsic_matrix(self) -> np.ndarray:
        cx, cy = self.principal_point
        return np.array([[self.fx, 0.0, cx], [0.0, self.fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class SfMImage:
    """Contiguously indexed image entry loaded from COLMAP database.db."""

    image_idx: int
    orig_image_id: int
    name: str
    camera_idx: int


@dataclass
class SfMPair:
    """Matched two-view edge between contiguous image indices idx1 < idx2."""

    idx1: int
    idx2: int
    matches: np.ndarray
    inliers: np.ndarray
    config: int = int(TwoViewConfig.UNCALIBRATED)
    F: np.ndarray | None = None
    E: np.ndarray | None = None
    H: np.ndarray | None = None
    rel_rotation: np.ndarray | None = None
    rel_translation: np.ndarray | None = None
    valid: bool = True
    raw_matches: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    verified_matches: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    has_verified_geometry: bool = False
    is_pure_rotation: bool = False
    raw_match_count: int = 0


@dataclass
class ColmapDatabaseData:
    """In-memory view graph and keypoints read from a COLMAP SQLite database."""

    cameras: list[SfMCamera]
    images: list[SfMImage]
    keypoints: list[np.ndarray]
    pairs: list[SfMPair]


@dataclass
class SparseCameraRecord:
    camera_id: int
    model_id: CameraModelId
    width: int
    height: int
    params: np.ndarray


@dataclass
class SparseImageRecord:
    image_id: int
    quat_wxyz: np.ndarray
    trans: np.ndarray
    camera_id: int
    name: str
    points2d_xy: np.ndarray
    point3d_ids: np.ndarray


@dataclass
class SparsePoint3DRecord:
    point3d_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    track_image_ids: np.ndarray
    track_point2d_idxs: np.ndarray


@dataclass
class ColmapSparseModel:
    cameras: dict[int, SparseCameraRecord]
    images: list[SparseImageRecord]
    points3d: list[SparsePoint3DRecord]


def _blob_to_matrix_view(blob: bytes | None, rows: int, cols: int, dt: np.dtype) -> np.ndarray | None:
    if blob is None or rows <= 0 or cols <= 0:
        return None
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return None
    if len(blob) != int(rows) * int(cols) * int(dt.itemsize):
        return None
    return np.frombuffer(blob, dtype=dt).reshape(rows, cols)


def _sanitize_correspondences(
    corr: np.ndarray | None,
    n1: int,
    n2: int,
    finite1: np.ndarray | None,
    finite2: np.ndarray | None,
) -> np.ndarray:
    """Filter index pairs to in-bounds finite keypoints in both images and drop duplicate rows."""
    if corr is None or corr.ndim != 2 or corr.shape[1] != 2 or corr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    if n1 <= 0 or n2 <= 0:
        return np.zeros((0, 2), dtype=np.int32)
    if corr.dtype == _DTYPE_U4:
        in_bounds = (corr[:, 0] < n1) & (corr[:, 1] < n2)
    else:
        in_bounds = (corr[:, 0] >= 0) & (corr[:, 0] < n1) & (corr[:, 1] >= 0) & (corr[:, 1] < n2)
    sub = corr if bool(in_bounds.all()) else corr[in_bounds]
    if sub.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    if finite1 is not None or finite2 is not None:
        ok_fin = np.ones(sub.shape[0], dtype=bool)
        if finite1 is not None:
            ok_fin &= finite1[sub[:, 0]]
        if finite2 is not None:
            ok_fin &= finite2[sub[:, 1]]
        if not bool(ok_fin.all()):
            sub = sub[ok_fin]
    if sub.shape[0] > 1:
        first_col = sub[:, 0]
        # A unique first column suffices for one-to-one matcher output.
        if not bool((first_col[1:] > first_col[:-1]).all()):
            max_index = int(first_col.max())
            unique_first = (
                max_index < 4 * sub.shape[0]
                and np.count_nonzero(np.bincount(first_col)) == sub.shape[0]
            )
            if not unique_first:
                keys = (first_col.astype(np.uint64) << 32) | sub[:, 1].astype(np.uint64)
                _, first = np.unique(keys, return_index=True)
                if first.size < keys.size:
                    sub = sub[np.sort(first)]
    return np.ascontiguousarray(sub, dtype=np.int32)


def _sanitize_3x3(mat: np.ndarray | None) -> np.ndarray | None:
    if mat is None or mat.shape != (3, 3):
        return None
    sq_norm = float(np.einsum("ij,ij->", mat, mat))
    if not math.isfinite(sq_norm) or sq_norm <= 1e-30:
        return None
    return mat.copy()


def _connect_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def read_colmap_database(
    database_path: str | Path,
    *,
    min_num_inliers: int = 30,
    cancel_event: Event | None = None,
) -> ColmapDatabaseData:
    """Read cameras, images, keypoints, and validated two-view matches from a COLMAP database.db."""
    return _read_colmap_database(
        database_path, min_num_inliers=min_num_inliers, cancel_event=cancel_event,
        first_pair_only=False,
    )


def has_usable_colmap_pairs(
    database_path: str | Path, *, cancel_event: Event | None = None,
) -> bool:
    """Check for a usable pair without unpacking the rest of the match graph."""
    return bool(_read_colmap_database(
        database_path, min_num_inliers=30, cancel_event=cancel_event, first_pair_only=True,
    ).pairs)


def _read_colmap_database(
    database_path: str | Path, *, min_num_inliers: int, cancel_event: Event | None,
    first_pair_only: bool,
) -> ColmapDatabaseData:
    check_cancelled(cancel_event)
    db_path = Path(database_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"COLMAP database not found: {db_path}")

    con = _connect_sqlite_ro(db_path)
    try:
        con.execute("BEGIN")
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        required_tables = {"cameras", "images", "keypoints"}
        missing_tables = required_tables - tables
        if missing_tables:
            raise ValueError(
                f"COLMAP database {db_path} is missing required tables: {sorted(missing_tables)}"
            )

        cam_rows = con.execute(
            "SELECT camera_id, model, width, height, params, prior_focal_length "
            "FROM cameras ORDER BY camera_id"
        ).fetchall()
        if not cam_rows:
            raise ValueError(f"COLMAP database {db_path} contains no cameras")

        cameras: list[SfMCamera] = []
        cam_id_to_idx: dict[int, int] = {}
        for orig_cam_id, model_int, width, height, params_blob, prior_fl in cam_rows:
            if int(model_int) not in (0, 1, 2, 3, 4):
                raise ValueError(
                    f"unsupported COLMAP camera model ID {model_int}; "
                    f"expected 0..4 (SIMPLE_PINHOLE..OPENCV)"
                )
            mid = CameraModelId(int(model_int))
            expected_len = CAMERA_MODEL_PARAM_COUNTS[mid]
            if params_blob is None or len(params_blob) != 8 * expected_len:
                actual_len = 0 if params_blob is None else len(params_blob)
                raise ValueError(
                    f"camera {orig_cam_id} ({mid.name}) params blob size {actual_len}B "
                    f"!= expected {8 * expected_len}B"
                )
            params = np.frombuffer(params_blob, dtype="<f8").copy()
            w_int, h_int = int(width), int(height)
            if w_int <= 0 or h_int <= 0:
                raise ValueError(
                    f"camera {orig_cam_id} has non-positive dimensions ({w_int}, {h_int})"
                )

            non_focal_start = 2 if mid in (CameraModelId.PINHOLE, CameraModelId.OPENCV) else 1
            if not np.all(np.isfinite(params[non_focal_start:])):
                raise ValueError(
                    f"camera {orig_cam_id} contains non-finite principal point or distortion parameters"
                )

            has_prior = bool(prior_fl)
            if not np.isfinite(params[0]) or params[0] <= 0.0:
                params[0] = 1.2 * max(w_int, h_int)
                has_prior = False
            if mid in (CameraModelId.PINHOLE, CameraModelId.OPENCV) and (
                not np.isfinite(params[1]) or params[1] <= 0.0
            ):
                params[1] = params[0]
                has_prior = False

            idx = len(cameras)
            cam_id_to_idx[int(orig_cam_id)] = idx
            cameras.append(
                SfMCamera(
                    camera_idx=idx,
                    orig_camera_id=int(orig_cam_id),
                    model_id=mid,
                    width=w_int,
                    height=h_int,
                    params=params,
                    has_prior_focal_length=has_prior,
                )
            )

        img_rows = con.execute(
            "SELECT image_id, name, camera_id FROM images ORDER BY image_id"
        ).fetchall()
        if not img_rows:
            raise ValueError(f"COLMAP database {db_path} contains no images")

        images: list[SfMImage] = []
        img_id_to_idx: dict[int, int] = {}
        for orig_img_id, name, orig_cam_id in img_rows:
            if int(orig_cam_id) not in cam_id_to_idx:
                raise ValueError(f"image {orig_img_id} references unknown camera_id {orig_cam_id}")
            idx = len(images)
            img_id_to_idx[int(orig_img_id)] = idx
            images.append(
                SfMImage(
                    image_idx=idx,
                    orig_image_id=int(orig_img_id),
                    name=str(name),
                    camera_idx=cam_id_to_idx[int(orig_cam_id)],
                )
            )

        keypoints: list[np.ndarray] = [np.zeros((0, 2), dtype=np.float64) for _ in images]
        kp_finite: list[np.ndarray | None] = [None for _ in images]
        kp_counts: list[int] = [0 for _ in images]
        kp_loaded: list[bool] = [False for _ in images]

        def _load_image_keypoints(orig_img_id: int, r_int: int, c_int: int, data_blob: bytes | None) -> None:
            img_idx = img_id_to_idx.get(orig_img_id)
            if img_idx is None:
                return
            if r_int <= 0:
                kp_loaded[img_idx] = True
                return
            if c_int not in (2, 4, 6):
                raise ValueError(
                    f"keypoints row for image_id {orig_img_id} has invalid column count {c_int}; "
                    f"expected 2, 4, or 6"
                )
            mat = _blob_to_matrix_view(data_blob, r_int, c_int, _DTYPE_F4)
            if mat is None:
                raise ValueError(
                    f"keypoints blob for image_id {orig_img_id} does not match ({r_int}, {c_int}) float32"
                )
            xy = mat[:, :2].astype(np.float64)
            keypoints[img_idx] = xy
            kp_counts[img_idx] = r_int
            kp_loaded[img_idx] = True
            fin_mask = np.all(np.isfinite(xy), axis=1)
            kp_finite[img_idx] = None if bool(fin_mask.all()) else fin_mask

        if not first_pair_only:
            for orig_img_id, rows, cols, data_blob in con.execute(
                "SELECT image_id, rows, cols, data FROM keypoints"
            ):
                check_cancelled(cancel_event)
                _load_image_keypoints(
                    int(orig_img_id), 0 if rows is None else int(rows),
                    0 if cols is None else int(cols), data_blob,
                )

        def _ensure_kp_loaded(img_idx: int) -> None:
            if kp_loaded[img_idx]:
                return
            orig_id = images[img_idx].orig_image_id
            row = con.execute(
                "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (orig_id,)
            ).fetchone()
            if row is None:
                kp_loaded[img_idx] = True
                return
            _load_image_keypoints(
                orig_id, 0 if row[0] is None else int(row[0]),
                0 if row[1] is None else int(row[1]), row[2],
            )

        pairs: list[SfMPair] = []
        raw_counts: dict[int, int] = {}
        if "matches" in tables and not first_pair_only:
            for pid, rows in con.execute(
                "SELECT pair_id, rows FROM matches WHERE rows >= ? AND cols = 2",
                (min_num_inliers,),
            ):
                raw_counts[int(pid)] = int(rows)

        handled_pids: set[int] = set()
        if "two_view_geometries" in tables:
            tvg_sql = (
                "SELECT pair_id, rows, cols, data, config, F, E, H "
                "FROM two_view_geometries "
                "WHERE rows >= ? AND cols = 2 AND config NOT IN (0, 1, 7, 8)"
            )
            for pid, rows, cols, data_blob, cfg_val, f_blob, e_blob, h_blob in con.execute(
                tvg_sql, (min_num_inliers,)
            ):
                check_cancelled(cancel_event)
                pid_int = int(pid)
                orig_id1, orig_id2 = decode_pair_id(pid_int)
                idx1 = img_id_to_idx.get(orig_id1)
                idx2 = img_id_to_idx.get(orig_id2)
                if idx1 is None or idx2 is None or idx1 == idx2:
                    continue
                swapped = idx1 > idx2
                if swapped:
                    idx1, idx2 = idx2, idx1

                handled_pids.add(pid_int)
                tvg_u32 = _blob_to_matrix_view(data_blob, int(rows), int(cols), _DTYPE_U4)
                if tvg_u32 is None or int(tvg_u32.max()) > _INT32_MAX:
                    continue
                if swapped:
                    tvg_u32 = tvg_u32[:, ::-1]

                _ensure_kp_loaded(idx1)
                _ensure_kp_loaded(idx2)
                n1 = kp_counts[idx1]
                n2 = kp_counts[idx2]
                clean_tvg = _sanitize_correspondences(
                    tvg_u32, n1, n2, kp_finite[idx1], kp_finite[idx2]
                )
                if clean_tvg.shape[0] < min_num_inliers:
                    continue

                f_mat = _sanitize_3x3(_blob_to_matrix_view(f_blob, 3, 3, _DTYPE_F8))
                e_mat = _sanitize_3x3(_blob_to_matrix_view(e_blob, 3, 3, _DTYPE_F8))
                h_mat = _sanitize_3x3(_blob_to_matrix_view(h_blob, 3, 3, _DTYPE_F8))
                if swapped:
                    f_mat = None if f_mat is None else f_mat.T.copy()
                    e_mat = None if e_mat is None else e_mat.T.copy()
                    h_mat = None

                raw_cnt = max(raw_counts.get(pid_int, 0), clean_tvg.shape[0])
                pairs.append(
                    SfMPair(
                        idx1=idx1,
                        idx2=idx2,
                        matches=clean_tvg,
                        inliers=clean_tvg,
                        config=int(cfg_val),
                        F=f_mat,
                        E=e_mat,
                        H=h_mat,
                        rel_rotation=None,
                        rel_translation=None,
                        valid=True,
                        raw_matches=np.zeros((0, 2), dtype=np.int32),
                        verified_matches=clean_tvg,
                        has_verified_geometry=True,
                        is_pure_rotation=False,
                        raw_match_count=raw_cnt,
                    )
                )
                if first_pair_only:
                    break

        if "matches" in tables and not (first_pair_only and pairs):
            need_raw_fallback = first_pair_only or any(
                pid not in handled_pids for pid in raw_counts
            )
            if need_raw_fallback:
                invalid_tvg_pids: set[int] = set()
                if "two_view_geometries" in tables:
                    for (pid_bad,) in con.execute(
                        "SELECT pair_id FROM two_view_geometries "
                        "WHERE config IN (0, 1, 7, 8) OR rows IS NULL OR rows < ? OR cols != 2",
                        (min_num_inliers,),
                    ):
                        invalid_tvg_pids.add(int(pid_bad))
                for pid, rows, cols, data_blob in con.execute(
                    "SELECT pair_id, rows, cols, data FROM matches WHERE rows >= ? AND cols = 2",
                    (min_num_inliers,),
                ):
                    check_cancelled(cancel_event)
                    pid_int = int(pid)
                    if pid_int in handled_pids or pid_int in invalid_tvg_pids:
                        continue
                    orig_id1, orig_id2 = decode_pair_id(pid_int)
                    idx1 = img_id_to_idx.get(orig_id1)
                    idx2 = img_id_to_idx.get(orig_id2)
                    if idx1 is None or idx2 is None or idx1 == idx2:
                        continue
                    swapped = idx1 > idx2
                    if swapped:
                        idx1, idx2 = idx2, idx1

                    raw_u32 = _blob_to_matrix_view(data_blob, int(rows), int(cols), _DTYPE_U4)
                    if raw_u32 is None or int(raw_u32.max()) > _INT32_MAX:
                        continue
                    if swapped:
                        raw_u32 = raw_u32[:, ::-1]

                    _ensure_kp_loaded(idx1)
                    _ensure_kp_loaded(idx2)
                    clean_raw = _sanitize_correspondences(
                        raw_u32, kp_counts[idx1], kp_counts[idx2],
                        kp_finite[idx1], kp_finite[idx2],
                    )
                    if clean_raw.shape[0] < min_num_inliers:
                        continue

                    c1 = cameras[images[idx1].camera_idx]
                    c2 = cameras[images[idx2].camera_idx]
                    config = (
                        int(TwoViewConfig.CALIBRATED)
                        if (c1.has_prior_focal_length and c2.has_prior_focal_length)
                        else int(TwoViewConfig.UNCALIBRATED)
                    )
                    pairs.append(
                        SfMPair(
                            idx1=idx1,
                            idx2=idx2,
                            matches=clean_raw,
                            inliers=clean_raw,
                            config=config,
                            F=None,
                            E=None,
                            H=None,
                            rel_rotation=None,
                            rel_translation=None,
                            valid=True,
                            raw_matches=clean_raw,
                            verified_matches=np.zeros((0, 2), dtype=np.int32),
                            has_verified_geometry=False,
                            is_pure_rotation=False,
                            raw_match_count=int(clean_raw.shape[0]),
                        )
                    )
                    if first_pair_only:
                        break

        pairs.sort(key=lambda p: (p.idx1, p.idx2))
    finally:
        con.close()

    return ColmapDatabaseData(
        cameras=cameras,
        images=images,
        keypoints=keypoints,
        pairs=pairs,
    )


def _gather_keypoints_2d(
    keypoints: list[np.ndarray],
    image_indices: np.ndarray,
    feature_indices: np.ndarray,
) -> np.ndarray:
    n_obs = int(image_indices.shape[0])
    if n_obs == 0:
        return np.zeros((0, 2), dtype=np.float64)
    img_offsets = np.zeros(len(keypoints) + 1, dtype=np.int64)
    non_empty: list[np.ndarray] = []
    for idx, kp in enumerate(keypoints):
        n_rows = int(kp.shape[0])
        img_offsets[idx + 1] = img_offsets[idx] + n_rows
        if n_rows > 0:
            non_empty.append(np.asarray(kp[:, :2], dtype=np.float64))
    if not non_empty:
        return np.zeros((n_obs, 2), dtype=np.float64)
    flat = np.concatenate(non_empty, axis=0)
    return flat[img_offsets[image_indices] + feature_indices.astype(np.int64)]


def safe_image_path(root: Path | None, name: str) -> Path:
    if not name or not name.strip():
        raise ValueError(f"image path must be a relative file path: {name!r}")
    relative = Path(name)
    windows = PureWindowsPath(name)
    if (
        not relative.parts
        or not windows.parts
        or relative.is_absolute()
        or windows.drive
        or windows.root
        or ".." in windows.parts
        or ".." in relative.parts
    ):
        raise ValueError(f"image path escapes image root: {name}")
    if root is None:
        return relative
    root = root.resolve()
    path = root / relative
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"image path escapes image root: {name}")
    if resolved.is_dir():
        raise ValueError(f"image path must refer to a file, not a directory: {name}")
    return path


def _sample_point_colors(
    image_dir: Path | None,
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    registered_mask: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
) -> np.ndarray:
    """Sample mean RGB colors for 3D tracks from registered source images (or [128, 128, 128])."""
    num_points = int(track_offsets.shape[0] - 1)
    default_rgb = np.full((num_points, 3), 128, dtype=np.uint8)
    if image_dir is None or num_points == 0 or not image_dir.is_dir():
        return default_rgb

    pt_of_obs = np.repeat(np.arange(num_points, dtype=np.int64), np.diff(track_offsets))
    rgb_sum = np.zeros((num_points, 3), dtype=np.float64)
    rgb_cnt = np.zeros(num_points, dtype=np.int64)

    obs_by_img = np.argsort(track_img_idxs, kind="stable")
    sorted_imgs = track_img_idxs[obs_by_img]
    unique_imgs, starts, counts = np.unique(sorted_imgs, return_index=True, return_counts=True)

    flags = cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR
    for u_img, s_idx, cnt in zip(unique_imgs, starts, counts):
        img_idx = int(u_img)
        if not registered_mask[img_idx]:
            continue
        img_path = safe_image_path(image_dir, images[img_idx].name)
        bgr = cv2.imread(str(img_path), flags)
        if bgr is None and img_path.is_file():
            bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), flags)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        obs_slice = obs_by_img[s_idx : s_idx + cnt]
        feats = track_feat_idxs[obs_slice]
        xy = keypoints[img_idx][feats]
        px = np.clip(np.floor(xy[:, 0]).astype(np.int64), 0, max(w - 1, 0))
        py = np.clip(np.floor(xy[:, 1]).astype(np.int64), 0, max(h - 1, 0))
        sampled_bgr = bgr[py, px]
        sampled_rgb = sampled_bgr[:, ::-1].astype(np.float64)
        pts = pt_of_obs[obs_slice]
        np.add.at(rgb_sum, pts, sampled_rgb)
        np.add.at(rgb_cnt, pts, 1)

    out = default_rgb.copy()
    has_color = rgb_cnt > 0
    if np.any(has_color):
        out[has_color] = np.clip(
            np.rint(rgb_sum[has_color] / rgb_cnt[has_color, None]), 0, 255
        ).astype(np.uint8)
    return out


def _compute_mean_reproj_errors(
    cameras: list[SfMCamera],
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    cam_quats: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
) -> np.ndarray:
    num_points = int(track_offsets.shape[0] - 1)
    if num_points == 0:
        return np.zeros(0, dtype=np.float64)

    rots = quat_wxyz_to_rotmat(cam_quats)
    pt_of_obs = np.repeat(np.arange(num_points, dtype=np.int64), np.diff(track_offsets))
    p_cam = (
        np.einsum("kij,kj->ki", rots[track_img_idxs], pt_positions[pt_of_obs])
        + cam_translations[track_img_idxs]
    )
    p_cam[:, 2] = np.maximum(p_cam[:, 2], 1e-6)

    img_cam_lut = np.array([im.camera_idx for im in images], dtype=np.int64)
    cam_of_obs = img_cam_lut[track_img_idxs]
    proj = np.zeros((track_img_idxs.shape[0], 2), dtype=np.float64)
    for c_idx, cam in enumerate(cameras):
        mask = cam_of_obs == c_idx
        if np.any(mask):
            proj[mask] = colmap_project_points(p_cam[mask], cam.model_id, cam.params)

    gt_xy = _gather_keypoints_2d(keypoints, track_img_idxs, track_feat_idxs)
    errs = np.linalg.norm(proj - gt_xy, axis=1)
    err_sum = np.bincount(pt_of_obs, weights=errs, minlength=num_points)
    counts = np.maximum(np.diff(track_offsets), 1)
    return err_sum / counts


def _validate_and_filter_export_tracks(
    *,
    num_images: int,
    keypoints: list[np.ndarray],
    registered_mask: np.ndarray,
    pt_positions: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
    point_colors: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Enforce bidirectional referential integrity before writing COLMAP sparse files."""
    n_pts = int(pt_positions.shape[0])
    offsets = np.asarray(track_offsets, dtype=np.int64)
    if offsets.shape != (n_pts + 1,):
        raise ValueError(f"track_offsets shape {offsets.shape} != ({n_pts + 1},)")
    if n_pts > 0 and (int(offsets[0]) != 0 or np.any(np.diff(offsets) < 0)):
        raise ValueError("track_offsets must start at 0 and be monotonically non-decreasing")

    n_obs = int(offsets[-1]) if offsets.size > 0 else 0
    imgs = np.asarray(track_img_idxs, dtype=np.int32)
    feats = np.asarray(track_feat_idxs, dtype=np.int32)
    if imgs.shape != (n_obs,) or feats.shape != (n_obs,):
        raise ValueError("track_img_idxs and track_feat_idxs must have length track_offsets[-1]")
    if n_pts > 0 and not np.all(np.isfinite(pt_positions)):
        raise ValueError("pt_positions contains non-finite coordinates")

    if n_pts == 0 or n_obs == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            (None if point_colors is None else np.zeros((0, 3), dtype=np.uint8)),
        )

    if np.any(imgs < 0) or np.any(imgs >= num_images):
        raise ValueError(f"track_img_idxs out of bounds [0, {num_images})")
    kp_lens = np.array([kp.shape[0] for kp in keypoints], dtype=np.int64)
    if np.any(feats < 0) or np.any(feats >= kp_lens[imgs]):
        raise ValueError("track_feat_idxs out of bounds for image keypoints")

    # Drop any observation referencing an unregistered image and reject duplicate (img, feat) pairs.
    reg_obs = registered_mask[imgs]
    kp_offsets = np.zeros(num_images + 1, dtype=np.int64)
    np.cumsum(kp_lens, out=kp_offsets[1:])
    global_kp_id = kp_offsets[imgs] + feats.astype(np.int64)

    reg_global_ids = global_kp_id[reg_obs]
    if reg_global_ids.size != np.unique(reg_global_ids).size:
        raise ValueError("duplicate (image_idx, feature_idx) observation assigned to multiple tracks")

    if np.all(reg_obs):
        counts = np.diff(offsets)
        if np.all(counts >= 2):
            return pt_positions, offsets, imgs, feats, point_colors

    pt_of_obs = np.repeat(np.arange(n_pts, dtype=np.int64), np.diff(offsets))
    surviving_counts = np.bincount(pt_of_obs[reg_obs], minlength=n_pts)
    pt_keep = surviving_counts >= 2
    if not np.any(pt_keep):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            (None if point_colors is None else np.zeros((0, 3), dtype=np.uint8)),
        )

    obs_keep = reg_obs & pt_keep[pt_of_obs]
    new_counts = surviving_counts[pt_keep].astype(np.int64)
    new_offsets = np.empty(new_counts.shape[0] + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(new_counts, out=new_offsets[1:])
    new_colors = None if point_colors is None else np.asarray(point_colors, dtype=np.uint8)[pt_keep]
    return (
        pt_positions[pt_keep],
        new_offsets,
        imgs[obs_keep].copy(),
        feats[obs_keep].copy(),
        new_colors,
    )


def _validate_registered_image_paths(
    images: list[SfMImage],
    reg_mask: np.ndarray,
    image_dir: str | Path | None,
) -> None:
    if reg_mask.shape != (len(images),):
        return
    root = Path(image_dir) if image_dir is not None else None
    for idx, image in enumerate(images):
        if reg_mask[idx]:
            safe_image_path(root, image.name)


def build_colmap_sparse_model(
    *,
    cameras: list[SfMCamera],
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    registered_mask: np.ndarray,
    cam_quats: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
    point_colors: np.ndarray | None = None,
    image_dir: str | Path | None = None,
    sample_colors: bool = True,
) -> ColmapSparseModel:
    """Build a referentially-validated ColmapSparseModel in memory."""
    num_imgs = len(images)
    reg_mask = np.asarray(registered_mask, dtype=bool)
    _validate_registered_image_paths(images, reg_mask, image_dir)
    quats = np.asarray(cam_quats, dtype=np.float64)
    trans = np.asarray(cam_translations, dtype=np.float64)
    pts = np.asarray(pt_positions, dtype=np.float64)

    if len(keypoints) != num_imgs or reg_mask.shape != (num_imgs,):
        raise ValueError("images, keypoints, and registered_mask lengths must match")
    if quats.shape != (num_imgs, 4) or trans.shape != (num_imgs, 3):
        raise ValueError("cam_quats/cam_translations shape mismatch with images")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pt_positions must have shape (N_p, 3), got {pts.shape}")
    if np.any(reg_mask):
        if not (np.all(np.isfinite(quats[reg_mask])) and np.all(np.isfinite(trans[reg_mask]))):
            raise ValueError("registered camera poses contain non-finite values")

    pts, offsets, t_imgs, t_feats, point_colors = _validate_and_filter_export_tracks(
        num_images=num_imgs,
        keypoints=keypoints,
        registered_mask=reg_mask,
        pt_positions=pts,
        track_offsets=track_offsets,
        track_img_idxs=track_img_idxs,
        track_feat_idxs=track_feat_idxs,
        point_colors=point_colors,
    )

    num_points = int(pts.shape[0])
    if point_colors is not None:
        rgb = np.asarray(point_colors, dtype=np.uint8)
        if rgb.shape != (num_points, 3):
            raise ValueError(f"point_colors shape {rgb.shape} != ({num_points}, 3)")
    elif sample_colors and image_dir is not None:
        rgb = _sample_point_colors(
            Path(image_dir),
            images,
            keypoints,
            reg_mask,
            offsets,
            t_imgs,
            t_feats,
        )
    else:
        rgb = np.full((num_points, 3), 128, dtype=np.uint8)

    errors = (
        _compute_mean_reproj_errors(
            cameras,
            images,
            keypoints,
            quats,
            trans,
            pts,
            offsets,
            t_imgs,
            t_feats,
        )
        if sample_colors
        else np.zeros(num_points, dtype=np.float64)
    )

    per_img_pt3d: list[np.ndarray] = [
        np.full(kp.shape[0], -1, dtype=np.int64) for kp in keypoints
    ]
    if num_points > 0 and t_imgs.size > 0:
        pt3d_per_obs = np.repeat(
            np.arange(1, num_points + 1, dtype=np.int64), np.diff(offsets)
        )
        obs_by_img = np.argsort(t_imgs, kind="stable")
        sorted_im = t_imgs[obs_by_img]
        u_imgs, starts, counts = np.unique(sorted_im, return_index=True, return_counts=True)
        for im_id, s_i, cnt in zip(u_imgs.tolist(), starts.tolist(), counts.tolist()):
            sl = obs_by_img[s_i : s_i + cnt]
            per_img_pt3d[im_id][t_feats[sl]] = pt3d_per_obs[sl]

    reg_indices = [i for i in range(num_imgs) if bool(reg_mask[i])]
    used_cam_idxs = (
        sorted({images[i].camera_idx for i in reg_indices})
        if reg_indices
        else list(range(len(cameras)))
    )

    out_cameras: dict[int, SparseCameraRecord] = {}
    for c_idx in used_cam_idxs:
        cam = cameras[c_idx]
        out_cameras[int(cam.orig_camera_id)] = SparseCameraRecord(
            camera_id=int(cam.orig_camera_id),
            model_id=cam.model_id,
            width=int(cam.width),
            height=int(cam.height),
            params=np.asarray(cam.params, dtype=np.float64).copy(),
        )

    out_images: list[SparseImageRecord] = []
    for i in reg_indices:
        img = images[i]
        cam = cameras[img.camera_idx]
        out_images.append(
            SparseImageRecord(
                image_id=int(img.orig_image_id),
                quat_wxyz=np.asarray(quats[i], dtype=np.float64).copy(),
                trans=np.asarray(trans[i], dtype=np.float64).copy(),
                camera_id=int(cam.orig_camera_id),
                name=img.name,
                points2d_xy=np.asarray(keypoints[i], dtype=np.float64).copy(),
                point3d_ids=per_img_pt3d[i],
            )
        )

    orig_img_ids = np.array([im.orig_image_id for im in images], dtype=np.int32)
    out_points3d: list[SparsePoint3DRecord] = []
    for p_idx in range(num_points):
        s, e = int(offsets[p_idx]), int(offsets[p_idx + 1])
        out_points3d.append(
            SparsePoint3DRecord(
                point3d_id=p_idx + 1,
                xyz=np.asarray(pts[p_idx], dtype=np.float64).copy(),
                rgb=np.asarray(rgb[p_idx], dtype=np.uint8).copy(),
                error=float(errors[p_idx]),
                track_image_ids=orig_img_ids[t_imgs[s:e]].copy(),
                track_point2d_idxs=t_feats[s:e].astype(np.int32, copy=True),
            )
        )

    return ColmapSparseModel(cameras=out_cameras, images=out_images, points3d=out_points3d)


def write_colmap_sparse(
    output_dir: str | Path,
    *,
    cameras: list[SfMCamera],
    images: list[SfMImage],
    keypoints: list[np.ndarray],
    registered_mask: np.ndarray,
    cam_quats: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
    point_colors: np.ndarray | None = None,
    image_dir: str | Path | None = None,
    export_txt: bool = False,
) -> Path:
    """Write referentially-validated COLMAP binary (and optional text) sparse model files."""
    num_imgs = len(images)
    reg_mask = np.asarray(registered_mask, dtype=bool)
    _validate_registered_image_paths(images, reg_mask, image_dir)
    quats = np.asarray(cam_quats, dtype=np.float64)
    trans = np.asarray(cam_translations, dtype=np.float64)
    pts = np.asarray(pt_positions, dtype=np.float64)

    if len(keypoints) != num_imgs or reg_mask.shape != (num_imgs,):
        raise ValueError("images, keypoints, and registered_mask lengths must match")
    if quats.shape != (num_imgs, 4) or trans.shape != (num_imgs, 3):
        raise ValueError("cam_quats/cam_translations shape mismatch with images")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pt_positions must have shape (N_p, 3), got {pts.shape}")
    if np.any(reg_mask):
        if not (np.all(np.isfinite(quats[reg_mask])) and np.all(np.isfinite(trans[reg_mask]))):
            raise ValueError("registered camera poses contain non-finite values")

    pts, offsets, t_imgs, t_feats, point_colors = _validate_and_filter_export_tracks(
        num_images=num_imgs,
        keypoints=keypoints,
        registered_mask=reg_mask,
        pt_positions=pts,
        track_offsets=track_offsets,
        track_img_idxs=track_img_idxs,
        track_feat_idxs=track_feat_idxs,
        point_colors=point_colors,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    num_points = int(pts.shape[0])
    if point_colors is None:
        rgb = _sample_point_colors(
            None if image_dir is None else Path(image_dir),
            images,
            keypoints,
            reg_mask,
            offsets,
            t_imgs,
            t_feats,
        )
    else:
        rgb = np.asarray(point_colors, dtype=np.uint8)
        if rgb.shape != (num_points, 3):
            raise ValueError(f"point_colors shape {rgb.shape} != ({num_points}, 3)")

    errors = _compute_mean_reproj_errors(
        cameras,
        images,
        keypoints,
        quats,
        trans,
        pts,
        offsets,
        t_imgs,
        t_feats,
    )

    # Vectorized assignment of 1-based point3D_id per image keypoint.
    per_img_pt3d: list[np.ndarray] = [
        np.full(kp.shape[0], -1, dtype=np.int64) for kp in keypoints
    ]
    if num_points > 0 and t_imgs.size > 0:
        pt3d_per_obs = np.repeat(
            np.arange(1, num_points + 1, dtype=np.int64), np.diff(offsets)
        )
        obs_by_img = np.argsort(t_imgs, kind="stable")
        sorted_im = t_imgs[obs_by_img]
        u_imgs, starts, counts = np.unique(sorted_im, return_index=True, return_counts=True)
        for im_id, s_i, cnt in zip(u_imgs.tolist(), starts.tolist(), counts.tolist()):
            sl = obs_by_img[s_i : s_i + cnt]
            per_img_pt3d[im_id][t_feats[sl]] = pt3d_per_obs[sl]

    reg_indices = [i for i in range(num_imgs) if bool(reg_mask[i])]
    used_cam_idxs = (
        sorted({images[i].camera_idx for i in reg_indices})
        if reg_indices
        else list(range(len(cameras)))
    )

    # 1. cameras.bin
    with (out / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(used_cam_idxs)))
        for c_idx in used_cam_idxs:
            cam = cameras[c_idx]
            p = np.asarray(cam.params, dtype=np.float64)
            f.write(
                struct.pack(
                    "<iIQQ",
                    int(cam.orig_camera_id),
                    int(cam.model_id),
                    int(cam.width),
                    int(cam.height),
                )
            )
            f.write(struct.pack(f"<{p.size}d", *p.tolist()))

    # 2. images.bin
    pt2d_dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
    with (out / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(reg_indices)))
        for i in reg_indices:
            img = images[i]
            cam = cameras[img.camera_idx]
            q = quats[i]
            t = trans[i]
            kp = keypoints[i]
            ids = per_img_pt3d[i]

            f.write(struct.pack("<i", int(img.orig_image_id)))
            f.write(struct.pack("<4d", float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            f.write(struct.pack("<3d", float(t[0]), float(t[1]), float(t[2])))
            f.write(struct.pack("<i", int(cam.orig_camera_id)))
            f.write(img.name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", int(kp.shape[0])))
            if kp.shape[0] > 0:
                recs = np.empty(kp.shape[0], dtype=pt2d_dtype)
                recs["xy"] = kp
                recs["id"] = ids
                f.write(recs.tobytes())

    # 3. points3D.bin
    pt_hdr = struct.Struct("<Q3d3BdQ")
    track_elem_dtype = np.dtype([("img_id", "<i4"), ("pt2d_idx", "<i4")])
    orig_img_ids = np.array([im.orig_image_id for im in images], dtype=np.int32)
    with (out / "points3D.bin").open("wb", buffering=4 * 1024 * 1024) as f:
        f.write(struct.pack("<Q", num_points))
        all_elems = np.empty(t_imgs.size, dtype=track_elem_dtype)
        if t_imgs.size > 0:
            all_elems["img_id"] = orig_img_ids[t_imgs]
            all_elems["pt2d_idx"] = t_feats
        elem_bytes = memoryview(all_elems.view(np.uint8))
        pack_hdr = pt_hdr.pack
        for p_idx in range(num_points):
            s, e = int(offsets[p_idx]), int(offsets[p_idx + 1])
            t_len = e - s
            xyz = pts[p_idx]
            c_rgb = rgb[p_idx]
            f.write(
                pack_hdr(
                    p_idx + 1,
                    float(xyz[0]),
                    float(xyz[1]),
                    float(xyz[2]),
                    int(c_rgb[0]),
                    int(c_rgb[1]),
                    int(c_rgb[2]),
                    float(errors[p_idx]),
                    t_len,
                )
            )
            if t_len > 0:
                f.write(elem_bytes[s * 8 : e * 8])

    if export_txt:
        _write_colmap_text(
            out,
            cameras=[cameras[c] for c in used_cam_idxs],
            images=images,
            all_cameras=cameras,
            keypoints=keypoints,
            per_img_pt3d=per_img_pt3d,
            reg_indices=reg_indices,
            cam_quats=quats,
            cam_translations=trans,
            pt_positions=pts,
            rgb=rgb,
            errors=errors,
            track_offsets=offsets,
            track_img_idxs=t_imgs,
            track_feat_idxs=t_feats,
        )
    return out


def _write_colmap_text(
    out: Path,
    *,
    cameras: list[SfMCamera],
    images: list[SfMImage],
    all_cameras: list[SfMCamera],
    keypoints: list[np.ndarray],
    per_img_pt3d: list[np.ndarray],
    reg_indices: list[int],
    cam_quats: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    rgb: np.ndarray,
    errors: np.ndarray,
    track_offsets: np.ndarray,
    track_img_idxs: np.ndarray,
    track_feat_idxs: np.ndarray,
) -> None:
    with (out / "cameras.txt").open("w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        for cam in cameras:
            p_str = " ".join(f"{val:.12g}" for val in cam.params)
            f.write(
                f"{cam.orig_camera_id} {cam.model_id.name} {cam.width} {cam.height} {p_str}\n"
            )

    with (out / "images.txt").open("w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        for i in reg_indices:
            img = images[i]
            cam = all_cameras[img.camera_idx]
            q = cam_quats[i]
            t = cam_translations[i]
            f.write(
                f"{img.orig_image_id} {q[0]:.12g} {q[1]:.12g} {q[2]:.12g} {q[3]:.12g} "
                f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {cam.orig_camera_id} {img.name}\n"
            )
            kp = keypoints[i]
            ids = per_img_pt3d[i]
            pts_str = " ".join(
                f"{kp[m, 0]:.6f} {kp[m, 1]:.6f} {int(ids[m])}" for m in range(kp.shape[0])
            )
            f.write(pts_str + "\n")

    with (out / "points3D.txt").open("w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        for p_idx in range(pt_positions.shape[0]):
            s, e = int(track_offsets[p_idx]), int(track_offsets[p_idx + 1])
            xyz = pt_positions[p_idx]
            c_rgb = rgb[p_idx]
            track_str = " ".join(
                f"{images[int(track_img_idxs[k])].orig_image_id} {int(track_feat_idxs[k])}"
                for k in range(s, e)
            )
            f.write(
                f"{p_idx + 1} {xyz[0]:.12g} {xyz[1]:.12g} {xyz[2]:.12g} "
                f"{int(c_rgb[0])} {int(c_rgb[1])} {int(c_rgb[2])} {errors[p_idx]:.6f} "
                f"{track_str}\n"
            )


def _read_exact(f: BinaryIO, num_bytes: int, context: str) -> bytes:
    data = f.read(num_bytes)
    if len(data) != num_bytes:
        raise ValueError(
            f"truncated COLMAP binary file while reading {context}: "
            f"expected {num_bytes} bytes, got {len(data)}"
        )
    return data


def read_colmap_sparse(
    sparse_dir: str | Path, *, format: str | None = None,
) -> ColmapSparseModel:
    """Read COLMAP binary or text sparse model supporting CameraModelId 0..4."""
    base = Path(sparse_dir)
    if (base / "sparse" / "0").is_dir():
        base = base / "sparse" / "0"
    elif (base / "0").is_dir() and any((base / "0").glob("cameras.*")):
        base = base / "0"

    has_all_bin = all((base / f"{stem}.bin").is_file() for stem in ("cameras", "images", "points3D"))
    has_all_txt = all((base / f"{stem}.txt").is_file() for stem in ("cameras", "images", "points3D"))
    if format in (None, "bin") and has_all_bin:
        return _read_colmap_sparse_bin(base)
    if format in (None, "text") and has_all_txt:
        return _read_colmap_sparse_txt(base)
    raise FileNotFoundError(
        f"Incomplete or missing COLMAP sparse model in {base} "
        f"(require cameras, images, and points3D in .bin or .txt)"
    )


def _read_colmap_sparse_bin(base: Path) -> ColmapSparseModel:
    cameras: dict[int, SparseCameraRecord] = {}
    with (base / "cameras.bin").open("rb") as f:
        num_cams = struct.unpack("<Q", _read_exact(f, 8, "cameras.bin count"))[0]
        for _ in range(num_cams):
            cam_id, model_int, w, h = struct.unpack(
                "<iIQQ", _read_exact(f, 24, "cameras.bin header")
            )
            if model_int not in (0, 1, 2, 3, 4):
                raise ValueError(f"unsupported COLMAP camera model ID {model_int} in {base}")
            mid = CameraModelId(int(model_int))
            n_p = CAMERA_MODEL_PARAM_COUNTS[mid]
            params = np.array(
                struct.unpack(f"<{n_p}d", _read_exact(f, 8 * n_p, "cameras.bin params")),
                dtype=np.float64,
            )
            cameras[int(cam_id)] = SparseCameraRecord(
                camera_id=int(cam_id),
                model_id=mid,
                width=int(w),
                height=int(h),
                params=params,
            )

    pt2d_dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
    images: list[SparseImageRecord] = []
    with (base / "images.bin").open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        num_imgs = struct.unpack("<Q", _read_exact(f, 8, "images.bin count"))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", _read_exact(f, 4, "images.bin image_id"))[0]
            qvec = np.array(
                struct.unpack("<4d", _read_exact(f, 32, "images.bin qvec")), dtype=np.float64
            )
            tvec = np.array(
                struct.unpack("<3d", _read_exact(f, 24, "images.bin tvec")), dtype=np.float64
            )
            cam_id = struct.unpack("<i", _read_exact(f, 4, "images.bin camera_id"))[0]
            if int(cam_id) not in cameras:
                raise ValueError(f"image {img_id} references unknown camera_id {cam_id} in {base}")
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch:
                    raise ValueError(f"unterminated image name for image_id {img_id} in {base / 'images.bin'}")
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_p2d = struct.unpack("<Q", _read_exact(f, 8, "images.bin num_points2D"))[0]
            if num_p2d > (file_size - f.tell()) // pt2d_dtype.itemsize:
                raise ValueError(f"truncated points2D for image {img_id} in {base}")
            if num_p2d > 0:
                raw_p2d = _read_exact(f, int(num_p2d) * 24, "images.bin points2D")
                recs = np.frombuffer(raw_p2d, dtype=pt2d_dtype)
                xy = recs["xy"].astype(np.float64, copy=True)
                ids = recs["id"].astype(np.int64, copy=True)
            else:
                xy = np.zeros((0, 2), dtype=np.float64)
                ids = np.zeros(0, dtype=np.int64)
            images.append(
                SparseImageRecord(
                    image_id=int(img_id),
                    quat_wxyz=qvec,
                    trans=tvec,
                    camera_id=int(cam_id),
                    name=name,
                    points2d_xy=xy,
                    point3d_ids=ids,
                )
            )

    pt_hdr = struct.Struct("<Q3d3BdQ")
    track_dtype = np.dtype([("img_id", "<i4"), ("pt2d_idx", "<i4")])
    points3d: list[SparsePoint3DRecord] = []
    with (base / "points3D.bin").open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        num_pts = struct.unpack("<Q", _read_exact(f, 8, "points3D.bin count"))[0]
        for _ in range(num_pts):
            pid, x, y, z, r, g, b, err, t_len = pt_hdr.unpack(
                _read_exact(f, pt_hdr.size, "points3D.bin header")
            )
            if t_len > (file_size - f.tell()) // track_dtype.itemsize:
                raise ValueError(f"truncated track for point {pid} in {base}")
            if t_len > 0:
                raw_tr = _read_exact(f, int(t_len) * 8, "points3D.bin track")
                tr = np.frombuffer(raw_tr, dtype=track_dtype)
                t_imgs = tr["img_id"].astype(np.int32, copy=True)
                t_p2d = tr["pt2d_idx"].astype(np.int32, copy=True)
            else:
                t_imgs = np.zeros(0, dtype=np.int32)
                t_p2d = np.zeros(0, dtype=np.int32)
            points3d.append(
                SparsePoint3DRecord(
                    point3d_id=int(pid),
                    xyz=np.array([x, y, z], dtype=np.float64),
                    rgb=np.array([r, g, b], dtype=np.uint8),
                    error=float(err),
                    track_image_ids=t_imgs,
                    track_point2d_idxs=t_p2d,
                )
            )

    return ColmapSparseModel(cameras=cameras, images=images, points3d=points3d)


def _iter_colmap_image_line_pairs(raw_text: str) -> list[tuple[str, str]]:
    """Parse COLMAP images.txt 2-line-per-image grammar without dropping empty POINTS2D lines."""
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines()]
    pairs: list[tuple[str, str]] = []
    idx = 0
    n = len(lines)
    while idx < n:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        meta_line = stripped
        pts_line = ""
        if idx + 1 < n and not lines[idx + 1].lstrip().startswith("#"):
            pts_line = lines[idx + 1].strip()
            idx += 2
        else:
            idx += 1
        pairs.append((meta_line, pts_line))
    return pairs


def _read_colmap_sparse_txt(base: Path) -> ColmapSparseModel:
    cameras: dict[int, SparseCameraRecord] = {}
    for raw in (base / "cameras.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"malformed camera header in {base / 'cameras.txt'}: {line!r}")
        cam_id = int(parts[0])
        model_name = parts[1]
        if model_name not in _MODEL_ID_BY_NAME:
            raise ValueError(f"unsupported COLMAP camera model {model_name}")
        mid = _MODEL_ID_BY_NAME[model_name]
        w, h = int(parts[2]), int(parts[3])
        params = np.array([float(v) for v in parts[4:]], dtype=np.float64)
        expected_n = CAMERA_MODEL_PARAM_COUNTS[mid]
        if params.shape != (expected_n,):
            raise ValueError(
                f"camera {cam_id} ({model_name}) expected {expected_n} params, got {params.shape[0]}"
            )
        cameras[cam_id] = SparseCameraRecord(
            camera_id=cam_id, model_id=mid, width=w, height=h, params=params
        )

    images: list[SparseImageRecord] = []
    for meta_line, pts_line in _iter_colmap_image_line_pairs(
        (base / "images.txt").read_text(encoding="utf-8")
    ):
        meta = meta_line.split(maxsplit=9)
        if len(meta) < 10:
            raise ValueError(f"malformed image header line in {base / 'images.txt'}: {meta_line!r}")
        cam_id = int(meta[8])
        if cam_id not in cameras:
            raise ValueError(f"image {meta[0]} references unknown camera_id {cam_id}")
        pts_tokens = pts_line.split() if pts_line else []
        if len(pts_tokens) % 3 != 0:
            raise ValueError(f"malformed POINTS2D line for image {meta[0]} in {base / 'images.txt'}")
        n_p2d = len(pts_tokens) // 3
        if n_p2d > 0:
            xy = np.empty((n_p2d, 2), dtype=np.float64)
            ids = np.empty(n_p2d, dtype=np.int64)
            for k in range(n_p2d):
                xy[k, 0] = float(pts_tokens[3 * k])
                xy[k, 1] = float(pts_tokens[3 * k + 1])
                ids[k] = int(pts_tokens[3 * k + 2])
        else:
            xy = np.zeros((0, 2), dtype=np.float64)
            ids = np.zeros(0, dtype=np.int64)
        images.append(
            SparseImageRecord(
                image_id=int(meta[0]),
                quat_wxyz=np.array([float(v) for v in meta[1:5]], dtype=np.float64),
                trans=np.array([float(v) for v in meta[5:8]], dtype=np.float64),
                camera_id=cam_id,
                name=meta[9],
                points2d_xy=xy,
                point3d_ids=ids,
            )
        )

    points3d: list[SparsePoint3DRecord] = []
    for raw in (base / "points3D.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8 or (len(parts) - 8) % 2:
            raise ValueError(f"malformed point record in {base / 'points3D.txt'}: {line!r}")
        pid = int(parts[0])
        xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        rgb = np.array([int(parts[4]), int(parts[5]), int(parts[6])], dtype=np.uint8)
        err = float(parts[7])
        tr_tokens = parts[8:]
        t_len = len(tr_tokens) // 2
        if t_len > 0:
            tr_arr = np.array([int(v) for v in tr_tokens[: 2 * t_len]], dtype=np.int32).reshape(
                t_len, 2
            )
            t_imgs, t_p2d = tr_arr[:, 0].copy(), tr_arr[:, 1].copy()
        else:
            t_imgs = np.zeros(0, dtype=np.int32)
            t_p2d = np.zeros(0, dtype=np.int32)
        points3d.append(
            SparsePoint3DRecord(
                point3d_id=pid,
                xyz=xyz,
                rgb=rgb,
                error=err,
                track_image_ids=t_imgs,
                track_point2d_idxs=t_p2d,
            )
        )

    return ColmapSparseModel(cameras=cameras, images=images, points3d=points3d)
