# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Extensible monocular & precomputed geometry priors (ZipDepth, precomputed GT, custom plugins)
with COLMAP sparse-depth L1 scale-and-shift alignment (DRGSplat Sec. 3.1)."""

from __future__ import annotations

import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from trainer.common.geometry_math import (
    GAUSS_D5,
    GAUSS_S5,
    GEOM_KERNEL_RADIUS,
    OCT_INVALID_SENTINEL,
    camera_intrinsics,
    pack_geometry_target,
    sobel_edge_confidence,
)
from trainer.data.colmap import (
    ColmapDataset,
    _find_sparse_dir,
    _parse_cameras,
    _parse_cameras_bin,
    _parse_images_bin,
)
from trainer.data.dataset import Camera
from trainer.data.parallel import default_workers_numbers, map_ordered

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class GeometryPrediction:
    """Output of a geometry prior predictor for one view."""

    depth: np.ndarray | None
    # "disparity" (affine inverse depth, e.g. ZipDepth), "depth" (affine depth), or "exact" (metric GT).
    space: str = "disparity"
    normal: np.ndarray | None = None
    confidence: np.ndarray | None = None


@runtime_checkable
class GeometryPriorPredictor(Protocol):
    """Extensible interface for monocular or external depth/normal predictors."""

    name: str

    def predict(
        self,
        rgb_srgb: np.ndarray,
        *,
        image_name: str = "",
        camera: Camera | None = None,
    ) -> GeometryPrediction: ...


PredictorFactory = Callable[..., GeometryPriorPredictor]
_PREDICTOR_REGISTRY: dict[str, PredictorFactory] = {}


def register_geometry_predictor(name: str, factory: PredictorFactory) -> None:
    """Register a custom geometry prior predictor under ``name``."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Predictor name must not be empty.")
    _PREDICTOR_REGISTRY[key] = factory


def available_geometry_predictors() -> tuple[str, ...]:
    return tuple(_PREDICTOR_REGISTRY.keys())


def create_geometry_predictor(
    name: str,
    *,
    scene_dir: Path | str | None = None,
    model_path: str = "",
) -> GeometryPriorPredictor:
    key = name.strip().lower()
    factory = _PREDICTOR_REGISTRY.get(key)
    if factory is None:
        known = ", ".join(available_geometry_predictors())
        raise ValueError(f"Unknown geometry predictor {name!r}; registered: {known}")
    return factory(scene_dir=Path(scene_dir) if scene_dir is not None else None, model_path=model_path)


# ---------------------------------------------------------------------------
# Robust L1 Scale & Shift Alignment (DRGSplat Eq. 4)
# ---------------------------------------------------------------------------


def fit_scale_shift_l1(
    pred_values: np.ndarray,
    target_values: np.ndarray,
    *,
    iters: int = 15,
) -> tuple[float, float]:
    """Solve ``argmin_{s > 0, t} sum_i |s * pred_i + t - target_i|`` via median/MAD + IRLS."""
    x = np.asarray(pred_values, dtype=np.float64).reshape(-1)
    y = np.asarray(target_values, dtype=np.float64).reshape(-1)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 4:
        return 1.0, 0.0

    med_x = float(np.median(x))
    med_y = float(np.median(y))
    mad_x = float(np.median(np.abs(x - med_x)))
    mad_y = float(np.median(np.abs(y - med_y)))
    if mad_x < 1e-9:
        pos = x > 1e-8
        scale = float(np.median(y[pos] / x[pos])) if np.any(pos) else 1.0
        return max(scale, 1e-6), 0.0

    scale = max(mad_y / mad_x, 1e-6)
    shift = med_y - scale * med_x
    floor = max(1e-4 * max(mad_y, 1e-3), 1e-7)

    design = np.stack([x, np.ones_like(x)], axis=1)
    for _ in range(iters):
        residual = np.abs(scale * x + shift - y)
        weights = 1.0 / np.maximum(residual, floor)
        xw = design * weights[:, None]
        lhs = design.T @ xw
        rhs = design.T @ (weights * y)
        det = float(lhs[0, 0] * lhs[1, 1] - lhs[0, 1] * lhs[1, 0])
        if abs(det) <= 1e-14:
            break
        cand_s = float((lhs[1, 1] * rhs[0] - lhs[0, 1] * rhs[1]) / det)
        cand_t = float((-lhs[1, 0] * rhs[0] + lhs[0, 0] * rhs[1]) / det)
        if cand_s <= 1e-8 or not (np.isfinite(cand_s) and np.isfinite(cand_t)):
            break
        scale, shift = cand_s, cand_t

    if scale <= 1e-8:
        pos = (x > 1e-8) & (y > 1e-8)
        scale = float(np.median(y[pos] / x[pos])) if np.any(pos) else 1.0
        shift = 0.0
    return float(max(scale, 1e-6)), float(shift)


def align_monocular_depth(
    pred: np.ndarray,
    *,
    space: str,
    sparse_uv: np.ndarray,
    sparse_z: np.ndarray,
    scene_extent: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align raw prediction ``(H, W)`` to metric view-space depth using sparse COLMAP observations."""
    raw = np.asarray(pred, dtype=np.float32)
    h, w = raw.shape
    extent = max(float(scene_extent), 1e-2)
    z_min = max(1e-3 * extent, 1e-4)
    z_max = max(40.0 * extent, 20.0)

    mode = space.lower()
    if mode in ("exact", "metric"):
        valid = np.isfinite(raw) & (raw > 1e-5)
        return np.where(valid, raw, 0.0).astype(np.float32), valid

    if len(sparse_z) >= 4 and sparse_uv.shape == (len(sparse_z), 2):
        us = np.clip(np.rint(sparse_uv[:, 0]).astype(int), 0, w - 1)
        vs = np.clip(np.rint(sparse_uv[:, 1]).astype(int), 0, h - 1)
        sampled = raw[vs, us]
    else:
        sampled = np.empty(0, dtype=np.float32)

    if mode == "disparity":
        keep = np.isfinite(sampled) & (sampled > 1e-7) & (sparse_z > z_min)
        if np.count_nonzero(keep) >= 4:
            scale, shift = fit_scale_shift_l1(sampled[keep], 1.0 / sparse_z[keep])
        else:
            med_disp = float(np.median(raw[raw > 1e-7])) if np.any(raw > 1e-7) else 1.0
            scale, shift = (1.0 / max(extent * med_disp, 1e-6)), 0.0
        disp = np.float32(scale) * raw + np.float32(shift)
        min_disp = np.float32(1.0 / z_max)
        max_disp = np.float32(1.0 / z_min)
        valid = np.isfinite(raw) & (raw > 1e-7) & (disp > min_disp)
        aligned = np.where(valid, 1.0 / np.clip(disp, min_disp, max_disp), np.float32(0.0))
        return aligned.astype(np.float32, copy=False), valid

    if mode == "depth":
        keep = np.isfinite(sampled) & (sampled > 1e-7) & (sparse_z > z_min)
        if np.count_nonzero(keep) >= 4:
            scale, shift = fit_scale_shift_l1(sampled[keep], sparse_z[keep])
        else:
            med_d = float(np.median(raw[raw > 1e-7])) if np.any(raw > 1e-7) else 1.0
            scale, shift = extent / max(med_d, 1e-6), 0.0
        aligned = np.float32(scale) * raw + np.float32(shift)
        valid = np.isfinite(aligned) & (raw > 1e-7) & (aligned > z_min) & (aligned < z_max)
        return np.where(valid, aligned, np.float32(0.0)).astype(np.float32, copy=False), valid

    raise ValueError(f"Unsupported depth prediction space: {space!r}")


# ---------------------------------------------------------------------------
# COLMAP Visible Sparse Depth Extraction
# ---------------------------------------------------------------------------


def _parse_points3d_sorted_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = memoryview(path.read_bytes())
    header = struct.Struct("<Q3d3B8xQ")
    num_points = struct.unpack_from("<Q", data, 0)[0]
    pids = np.empty(num_points, dtype=np.int64)
    xyz = np.empty((num_points, 3), dtype=np.float64)
    offset = 8
    hdr_size = header.size
    unpack = header.unpack_from
    for i in range(num_points):
        pid, x, y, z, _r, _g, _b, track_len = unpack(data, offset)
        offset += hdr_size + track_len * 8
        pids[i] = pid
        xyz[i, 0] = x
        xyz[i, 1] = y
        xyz[i, 2] = z
    order = np.argsort(pids)
    return pids[order], xyz[order]


def _parse_points3d_sorted_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pids_list: list[int] = []
    xyz_list: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pids_list.append(int(parts[0]))
            xyz_list.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not pids_list:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64)
    pids = np.asarray(pids_list, dtype=np.int64)
    xyz = np.asarray(xyz_list, dtype=np.float64)
    order = np.argsort(pids)
    return pids[order], xyz[order]


def _parse_image_tracks_txt(path: Path, target_names: set[str]) -> dict[str, tuple[int, np.ndarray, np.ndarray]]:
    out: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    with path.open("r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    for meta, feat in zip(lines[0::2], lines[1::2]):
        parts = meta.split()
        name = parts[9]
        if name not in target_names:
            continue
        cam_id = int(parts[8])
        vals = feat.split()
        if len(vals) < 3:
            continue
        triples = np.array(vals[: (len(vals) // 3) * 3], dtype=object).reshape(-1, 3)
        pids = triples[:, 2].astype(np.int64)
        keep = pids >= 0
        if np.any(keep):
            xy = triples[keep, :2].astype(np.float64)
            out[name] = (cam_id, xy, pids[keep])
    return out


def _zbuffer_project_points(
    means_world: np.ndarray, camera: Camera, width: int, height: int, cell_px: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback sparse depth extraction via coarse-cell Z-buffering when 2D-3D tracks are absent."""
    if len(means_world) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
    R = camera.view_matrix[:3, :3].astype(np.float64)
    t = camera.view_matrix[:3, 3].astype(np.float64)
    p_cam = means_world.astype(np.float64) @ R.T + t
    in_front = p_cam[:, 2] > 1e-3
    if not np.any(in_front):
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
    p_cam = p_cam[in_front]

    fx, fy, cx, cy = camera_intrinsics(camera.proj_matrix, width, height)
    u = fx * (p_cam[:, 0] / p_cam[:, 2]) + cx - 0.5
    v = fy * (p_cam[:, 1] / p_cam[:, 2]) + cy - 0.5
    inside = (u >= 0.0) & (u < width - 1) & (v >= 0.0) & (v < height - 1)
    if not np.any(inside):
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
    u, v, z = u[inside], v[inside], p_cam[inside, 2]

    # Keep only the frontmost point per cell so occluded back-side points are rejected.
    grid_w = max(1, (width + cell_px - 1) // cell_px)
    cell_id = (v.astype(np.int64) // cell_px) * grid_w + (u.astype(np.int64) // cell_px)
    order = np.argsort(z)
    _, first_idx = np.unique(cell_id[order], return_index=True)
    chosen = order[first_idx]
    uv = np.stack([u[chosen], v[chosen]], axis=-1).astype(np.float32)
    return uv, z[chosen].astype(np.float32)


def extract_colmap_sparse_depths(
    scene_dir: Path | None,
    colmap_scene: ColmapDataset,
    camera_indices: Sequence[int],
    width: int,
    height: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return ``camera_index -> (uv_pixels (M, 2), z_view (M,))`` for visible COLMAP points."""
    target_names = {colmap_scene.images[i].image_name for i in camera_indices}
    tracks_by_name: dict[str, tuple[tuple[int, int], np.ndarray, np.ndarray]] = {}
    pids_sorted = np.empty(0, dtype=np.int64)
    xyz_sorted = np.empty((0, 3), dtype=np.float64)

    if scene_dir is not None:
        sparse, fmt = _find_sparse_dir(Path(scene_dir))
        if sparse is not None and fmt == "bin" and (sparse / "points3D.bin").is_file():
            cams = _parse_cameras_bin(sparse / "cameras.bin")
            pids_sorted, xyz_sorted = _parse_points3d_sorted_bin(sparse / "points3D.bin")
            for rec in _parse_images_bin(sparse / "images.bin", target_names):
                if "tracks" in rec and rec["camera_id"] in cams and len(rec["tracks"]):
                    c = cams[rec["camera_id"]]
                    tracks_by_name[rec["name"]] = (
                        (int(c["width"]), int(c["height"])),
                        rec["tracks"]["xy"],
                        rec["tracks"]["id"],
                    )
        elif sparse is not None and fmt == "text" and (sparse / "points3D.txt").is_file():
            cams = _parse_cameras(sparse / "cameras.txt")
            pids_sorted, xyz_sorted = _parse_points3d_sorted_txt(sparse / "points3D.txt")
            raw_txt = _parse_image_tracks_txt(sparse / "images.txt", target_names)
            for name, (cam_id, xy, pids) in raw_txt.items():
                if cam_id in cams:
                    c = cams[cam_id]
                    tracks_by_name[name] = ((int(c["width"]), int(c["height"])), xy, pids)

    n_pts = len(pids_sorted)
    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx in camera_indices:
        entry = colmap_scene.images[idx]
        cam = entry.camera
        uv_arr = np.zeros((0, 2), dtype=np.float32)
        z_arr = np.zeros(0, dtype=np.float32)

        if entry.image_name in tracks_by_name and n_pts > 0:
            (sensor_w, sensor_h), xy, pids = tracks_by_name[entry.image_name]
            pids_i64 = np.asarray(pids, dtype=np.int64)
            pos = np.searchsorted(pids_sorted, pids_i64)
            pos_clamped = np.minimum(pos, n_pts - 1)
            found = (pos < n_pts) & (pids_sorted[pos_clamped] == pids_i64)
            if np.count_nonzero(found) >= 8:
                pts_w = xyz_sorted[pos_clamped[found]]
                xy_sel = xy[found]
                r_z = cam.view_matrix[2, :3].astype(np.float64)
                t_z = float(cam.view_matrix[2, 3])
                z = pts_w @ r_z + t_z
                sx = width / max(sensor_w, 1)
                sy = height / max(sensor_h, 1)
                u = xy_sel[:, 0] * sx - 0.5
                v = xy_sel[:, 1] * sy - 0.5
                good = (z > 1e-3) & (u >= 0.0) & (u < width - 1) & (v >= 0.0) & (v < height - 1)
                if np.count_nonzero(good) >= 8:
                    uv_arr = np.stack([u[good], v[good]], axis=-1).astype(np.float32)
                    z_arr = z[good].astype(np.float32)

        if len(z_arr) < 8:
            uv_arr, z_arr = _zbuffer_project_points(
                colmap_scene.initial_points["means"], cam, width, height
            )
        result[idx] = (uv_arr, z_arr)
    return result


# ---------------------------------------------------------------------------
# Built-in Predictor 1: ZipDepth (Lightweight 6.1M Monocular Depth, ECCV 2026)
# ---------------------------------------------------------------------------


ZIPDEPTH_REPO = "fabiotosi92/ZipDepth"
ZIPDEPTH_BRANCH = "main"
ZIPDEPTH_ARCHIVE_URL = f"https://codeload.github.com/{ZIPDEPTH_REPO}/zip/refs/heads/{ZIPDEPTH_BRANCH}"
_DOWNLOAD_CHUNK = 1 << 20  # 1 MiB
_DOWNLOAD_TIMEOUT_S = 120


def _make_divisible(value: float, divisor: int = 32) -> int:
    return max(divisor, int(round(value / divisor) * divisor))


def default_zipdepth_dir() -> Path:
    """Default gitignored cache location for the auto-downloaded ZipDepth package and weights."""
    return REPO_ROOT / ".zipdepth" / "ZipDepth"


def _valid_zipdepth_root(root: Path) -> Path | None:
    if not (root / "zipdepth").is_dir():
        return None
    for ckpt_name in ("zipdepth_base.pth", "zipdepth_base_npu.pth"):
        ckpt = root / "checkpoints" / ckpt_name
        if ckpt.is_file():
            return ckpt
    return None


def download_zipdepth(
    dest_dir: Path | None = None,
    *,
    force: bool = False,
    archive_url: str | None = None,
    log: Callable[[str], None] = print,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[Path, Path]:
    """Fetch the MIT-licensed ZipDepth package and base checkpoint into ``.zipdepth/ZipDepth``."""
    dest = Path(dest_dir).expanduser().resolve() if dest_dir is not None else default_zipdepth_dir()
    existing_ckpt = _valid_zipdepth_root(dest)
    if existing_ckpt is not None and not force:
        return dest, existing_ckpt

    url = archive_url or ZIPDEPTH_ARCHIVE_URL
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"[zipdepth] downloading MIT-licensed model & weights from https://github.com/{ZIPDEPTH_REPO} ...")

    with TemporaryDirectory(dir=dest.parent, prefix=".zipdepth_fetch_") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "zipdepth.zip"
        request = urllib.request.Request(
            url, headers={"User-Agent": "perf-gs/zipdepth-fetch"}
        )
        try:
            with urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT_S) as response:
                status = getattr(response, "status", 200)
                if status and status != 200:
                    raise RuntimeError(f"HTTP {status} for {url}")
                total = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                next_log = _DOWNLOAD_CHUNK * 8
                with zip_path.open("wb") as out:
                    while chunk := response.read(_DOWNLOAD_CHUNK):
                        out.write(chunk)
                        downloaded += len(chunk)
                        if on_progress is not None:
                            on_progress(downloaded, total)
                        if downloaded >= next_log:
                            if total > 0:
                                log(f"[zipdepth]   {downloaded / (1 << 20):.1f} / {total / (1 << 20):.1f} MiB")
                            else:
                                log(f"[zipdepth]   {downloaded / (1 << 20):.1f} MiB downloaded")
                            next_log = downloaded + _DOWNLOAD_CHUNK * 8
        except urllib.error.URLError as exc:
            raise RuntimeError(f"failed to download ZipDepth from {url}: {exc}") from exc

        staging = tmp_path / "extracted"
        staging.mkdir(parents=True, exist_ok=True)
        staging_resolved = staging.resolve()

        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                parts = Path(member.filename).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                rel_posix = rel.as_posix()
                keep = (
                    parts[1] == "zipdepth"
                    or rel_posix in (
                        "checkpoints/zipdepth_base.pth",
                        "checkpoints/zipdepth_base_npu.pth",
                        "LICENSE",
                        "LICENSE.txt",
                        "README.md",
                    )
                )
                if not keep:
                    continue
                target = (staging / rel).resolve()
                if not target.is_relative_to(staging_resolved):
                    raise RuntimeError(f"Unsafe path in ZipDepth archive: {member.filename!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        staged_ckpt = _valid_zipdepth_root(staging)
        if staged_ckpt is None:
            raise RuntimeError(
                f"Downloaded archive from {url} did not contain zipdepth/ and checkpoints/zipdepth_base.pth"
            )

        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(staging), str(dest))

    ckpt_path = _valid_zipdepth_root(dest)
    assert ckpt_path is not None
    log(f"[zipdepth] cached at {dest}")
    return dest, ckpt_path


def resolve_zipdepth_paths(
    model_path: str = "",
    *,
    auto_download: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[Path, Path]:
    """Locate ``(repo_dir, checkpoint_path)`` for ZipDepth, optionally downloading if missing."""
    candidates: list[Path] = []
    if model_path:
        explicit = Path(model_path).expanduser().resolve()
        if explicit.is_file():
            return explicit.parent.parent, explicit
        ckpt = _valid_zipdepth_root(explicit)
        if ckpt is not None:
            return explicit, ckpt
        raise FileNotFoundError(
            f"ZipDepth repository/checkpoint not found at explicit path: {explicit}"
        )

    env_path = os.environ.get("ZIPDEPTH_PATH", "").strip()
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p.parent.parent, p
        ckpt = _valid_zipdepth_root(p)
        if ckpt is not None:
            return p, ckpt
        raise FileNotFoundError(
            f"ZipDepth repository/checkpoint not found at ZIPDEPTH_PATH={p}"
        )

    candidates.extend([
        default_zipdepth_dir(),
        REPO_ROOT / ".zipdepth",
        REPO_ROOT.parent / "ZipDepth",
        Path.home() / "Desktop" / "ZipDepth",
        Path.home() / "ZipDepth",
    ])

    for root in candidates:
        ckpt = _valid_zipdepth_root(root)
        if ckpt is not None:
            return root, ckpt

    if auto_download:
        return download_zipdepth(log=log)

    raise FileNotFoundError(
        "ZipDepth repository/checkpoint not found. Run `python scripts/data/download_zipdepth.py`, "
        f"clone https://github.com/{ZIPDEPTH_REPO} next to this workspace "
        f"({REPO_ROOT.parent / 'ZipDepth'}), or pass --depth-model-path <path>."
    )


_ZIPDEPTH_MODEL_CACHE: dict[tuple[str, str], object] = {}


class ZipDepthPredictor:
    """In-process fused ZipDepth-base predictor (~6.1M params, affine-invariant disparity)."""

    name = "zipdepth"

    def __init__(
        self,
        *,
        scene_dir: Path | None = None,
        model_path: str = "",
        input_size: int = 384,
        ensure_multiple_of: int = 32,
        device: str | None = None,
        auto_download: bool = True,
        log: Callable[[str], None] = print,
    ) -> None:
        del scene_dir  # scene-independent pretrained weights
        import torch

        repo_dir, ckpt_path = resolve_zipdepth_paths(
            model_path, auto_download=auto_download and not bool(model_path), log=log
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_half = self.device == "cuda"
        self.dtype = torch.float16 if self.use_half else torch.float32
        self.input_size = int(input_size)
        self.ensure_multiple_of = int(ensure_multiple_of)

        cache_key = (str(ckpt_path.resolve()), self.device)
        cached = _ZIPDEPTH_MODEL_CACHE.get(cache_key)
        if cached is None:
            repo_str = str(repo_dir)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

            from zipdepth.model.architecture import create_model
            from zipdepth.utils.model_utils import strip_state_dict_prefixes

            upsample_unfold = not ckpt_path.stem.endswith("_npu")
            model = create_model(variant="base", upsample_unfold=upsample_unfold)
            checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            sd = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(strip_state_dict_prefixes(sd), strict=False)
            model = model.to(self.device).eval()
            model.fuse_for_inference()
            if self.use_half:
                model = model.half()
            if self.device == "cuda":
                model = model.to(memory_format=torch.channels_last)
            _ZIPDEPTH_MODEL_CACHE[cache_key] = model
            cached = model
            print(
                f"[zipdepth] ready on {self.device} ({'fp16' if self.use_half else 'fp32'} fused, "
                f"ckpt={ckpt_path.name})",
                flush=True,
            )

        self._model = cached
        self._torch = torch

    def predict(
        self,
        rgb_srgb: np.ndarray,
        *,
        image_name: str = "",
        camera: Camera | None = None,
    ) -> GeometryPrediction:
        del image_name, camera
        torch = self._torch
        F = torch.nn.functional

        rgb = np.asarray(rgb_srgb[..., :3], dtype=np.float32)
        h, w = rgb.shape[:2]
        scale = self.input_size / min(h, w)
        new_h = _make_divisible(h * scale, self.ensure_multiple_of)
        new_w = _make_divisible(w * scale, self.ensure_multiple_of)

        # Match DepthInference.image2tensor: uint8 linear resize then [0, 1] RGB tensor.
        rgb_u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        resized_u8 = cv2.resize(rgb_u8, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        tensor = (
            torch.from_numpy(resized_u8)
            .to(device=self.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=self.dtype)
            .div_(255.0)
        )
        if self.device == "cuda":
            tensor = tensor.contiguous(memory_format=torch.channels_last)

        with torch.no_grad():
            pred = self._model(tensor)
            if pred.dim() == 2:
                pred = pred.unsqueeze(0).unsqueeze(0)
            elif pred.dim() == 3:
                pred = pred.unsqueeze(1)
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=True)
            disp = pred[0, 0].detach().cpu().float().numpy()

        return GeometryPrediction(depth=disp, space="disparity")


# ---------------------------------------------------------------------------
# Built-in Predictor 2: Precomputed / Ground-Truth Depth & Normals
# ---------------------------------------------------------------------------


def _find_stem_file(folder: Path, stem: str, suffixes: tuple[str, ...]) -> Path | None:
    if not folder.is_dir():
        return None
    for sfx in suffixes:
        candidate = folder / f"{stem}{sfx}"
        if candidate.is_file():
            return candidate
    return None


class PrecomputedGeometryPredictor:
    """Loads metric ground-truth or offline-predicted ``depths/`` and optional ``normals/`` maps."""

    name = "precomputed"

    def __init__(self, *, scene_dir: Path | None = None, model_path: str = "") -> None:
        root = Path(model_path).expanduser().resolve() if model_path else scene_dir
        if root is None:
            raise ValueError("PrecomputedGeometryPredictor requires scene_dir or --depth-model-path.")
        self.root = Path(root)
        self.depths_dir = self.root / "depths" if (self.root / "depths").is_dir() else self.root
        self.normals_dir = self.root / "normals"

    def predict(
        self,
        rgb_srgb: np.ndarray,
        *,
        image_name: str = "",
        camera: Camera | None = None,
    ) -> GeometryPrediction:
        del camera
        h, w = rgb_srgb.shape[:2]
        stem = Path(image_name).stem

        depth: np.ndarray | None = None
        d_file = _find_stem_file(self.depths_dir, stem, (".npy", ".png", ".tiff", ".tif"))
        if d_file is not None:
            if d_file.suffix.lower() == ".npy":
                depth = np.load(d_file).astype(np.float32)
            else:
                raw = cv2.imread(str(d_file), cv2.IMREAD_UNCHANGED)
                if raw is not None:
                    if raw.ndim == 3:
                        raw = raw[..., 0]
                    depth = (raw.astype(np.float32) / 1000.0 if raw.dtype == np.uint16
                             else raw.astype(np.float32))
            if depth is not None and depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)

        normal: np.ndarray | None = None
        n_file = _find_stem_file(self.normals_dir, stem, (".npy", ".png"))
        if n_file is not None:
            if n_file.suffix.lower() == ".npy":
                normal = np.load(n_file).astype(np.float32)
            else:
                raw_n = cv2.imread(str(n_file), cv2.IMREAD_UNCHANGED)
                if raw_n is not None and raw_n.ndim == 3:
                    rgb_n = cv2.cvtColor(raw_n, cv2.COLOR_BGR2RGB).astype(np.float32)
                    scale = 65535.0 if raw_n.dtype == np.uint16 else 255.0
                    ogl = (rgb_n / scale) * 2.0 - 1.0
                    # Convert OpenGL (+X right, +Y up, +Z toward viewer) -> our camera (+X right, +Y down, +Z into scene).
                    normal = np.stack([ogl[..., 0], -ogl[..., 1], -ogl[..., 2]], axis=-1)
            if normal is not None and normal.shape[:2] != (h, w):
                normal = cv2.resize(normal, (w, h), interpolation=cv2.INTER_LINEAR)
                lens = np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
                normal = (normal / lens).astype(np.float32)

        if depth is None and normal is None:
            raise FileNotFoundError(
                f"No precomputed depth or normal found for {image_name!r} under {self.root}"
            )
        return GeometryPrediction(
            depth=depth,
            space="exact",
            normal=normal,
            confidence=np.ones((h, w), dtype=np.float32),
        )


register_geometry_predictor("zipdepth", ZipDepthPredictor)
register_geometry_predictor("precomputed", PrecomputedGeometryPredictor)


# ---------------------------------------------------------------------------
# End-to-End Scene Geometry Target Preparation
# ---------------------------------------------------------------------------


def _prepare_zipdepth_targets_cuda(
    *,
    predictor: ZipDepthPredictor,
    colmap_scene: ColmapDataset,
    train_indices: Sequence[int],
    targets_srgb: Sequence[np.ndarray],
    sparse_by_cam: dict[int, tuple[np.ndarray, np.ndarray]],
    width: int,
    height: int,
    derive_normals: bool,
    progress: Callable[[int, int], None] | None,
) -> dict[int, np.ndarray]:
    """Batched CUDA pipeline for ZipDepth inference, L1 alignment, Sobel confidence, and normal packing."""
    torch = predictor._torch
    F = torch.nn.functional
    device = torch.device(predictor.device)
    total = len(train_indices)
    if total == 0:
        return {}

    scale_in = predictor.input_size / min(height, width)
    new_h = _make_divisible(height * scale_in, predictor.ensure_multiple_of)
    new_w = _make_divisible(width * scale_in, predictor.ensure_multiple_of)

    if progress is not None:
        progress(0, total)

    sobel_kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3)
    sobel_ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3)

    r = GEOM_KERNEL_RADIUS
    can_derive_normals = derive_normals and height > 2 * r and width > 2 * r
    if can_derive_normals:
        s5 = torch.tensor(GAUSS_S5, dtype=torch.float32, device=device)
        d5 = torch.tensor(GAUSS_D5, dtype=torch.float32, device=device)
        s5_h = s5.view(1, 1, 1, 5)
        s5_v = s5.view(1, 1, 5, 1)
        d5_h = d5.view(1, 1, 1, 5)
        d5_v = d5.view(1, 1, 5, 1)
        ys_col = (torch.arange(r, height - r, dtype=torch.float32, device=device) + 0.5).view(
            1, height - 2 * r, 1
        )
        xs_row = (torch.arange(r, width - r, dtype=torch.float32, device=device) + 0.5).view(
            1, 1, width - 2 * r
        )

    extent = max(float(colmap_scene.scene_extent), 1e-2)
    z_min = max(1e-3 * extent, 1e-4)
    z_max = max(40.0 * extent, 20.0)
    min_disp = 1.0 / z_max
    max_disp = 1.0 / z_min
    sx_low = (new_w - 1) / max(width - 1, 1)
    sy_low = (new_h - 1) / max(height - 1, 1)

    pixels = max(width * height, 1)
    batch_size = min(max(int(14_000_000 // pixels), 1), 16, total)
    rgb_pin = torch.empty((batch_size, height, width, 3), dtype=torch.float32, pin_memory=True)

    def _resize_for_zipdepth(cid: int) -> np.ndarray:
        small = cv2.resize(
            np.asarray(targets_srgb[cid][..., :3], dtype=np.float32),
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR,
        )
        return np.clip(np.rint(small * 255.0), 0.0, 255.0).astype(np.uint8)

    packed_by_cam: dict[int, np.ndarray] = {}
    try:
        with torch.no_grad():
            for b0 in range(0, total, batch_size):
                batch_ids = train_indices[b0 : b0 + batch_size]
                bsz = len(batch_ids)

                small_np = np.stack(
                    list(map_ordered(_resize_for_zipdepth, batch_ids, workers=min(bsz, 8))),
                    axis=0,
                )
                inp = (
                    torch.from_numpy(small_np)
                    .to(device=device, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .to(dtype=predictor.dtype)
                    .div_(255.0)
                    .contiguous(memory_format=torch.channels_last)
                )
                pred_low = predictor._model(inp)
                if pred_low.dim() == 2:
                    pred_low = pred_low.unsqueeze(0).unsqueeze(0)
                elif pred_low.dim() == 3:
                    pred_low = pred_low.unsqueeze(1)
                pred_low_f = pred_low.float()

                for bi, cid in enumerate(batch_ids):
                    src = targets_srgb[cid]
                    rgb_pin[bi].copy_(torch.from_numpy(src if src.shape[-1] == 3 else src[..., :3]))
                rgb_chw = rgb_pin[:bsz].to(device=device, non_blocking=True).permute(0, 3, 1, 2)

                # Single tiny readback per batch for sparse COLMAP alignment (avoids per-view CUDA stalls).
                pred_low_cpu = pred_low_f[:, 0].cpu().numpy()

                disp_full = F.interpolate(
                    pred_low_f, size=(height, width), mode="bilinear", align_corners=True
                )[:, 0]

                luma = (
                    0.2126 * rgb_chw[:, 0:1]
                    + 0.7152 * rgb_chw[:, 1:2]
                    + 0.0722 * rgb_chw[:, 2:3]
                )
                luma_pad = F.pad(luma, (1, 1, 1, 1), mode="replicate")
                gx = F.conv2d(luma_pad, sobel_kx)
                gy = F.conv2d(luma_pad, sobel_ky)
                mag = torch.sqrt(gx * gx + gy * gy).squeeze(1)
                mag_sample = mag[:, ::2, ::2] if pixels > 65536 else mag
                p99 = torch.quantile(mag_sample.reshape(bsz, -1), 0.99, dim=1).view(bsz, 1, 1)
                conf = torch.where(
                    p99 > 1e-6,
                    torch.clamp(
                        1.0 - torch.clamp(mag / torch.clamp(p99, min=1e-6), 0.0, 1.0),
                        0.05,
                        1.0,
                    ),
                    torch.ones_like(mag),
                )

                scales: list[float] = []
                shifts: list[float] = []
                fxs: list[float] = []
                fys: list[float] = []
                cxs: list[float] = []
                cys: list[float] = []
                for bi, cid in enumerate(batch_ids):
                    pl = pred_low_cpu[bi]
                    uv, z = sparse_by_cam[cid]
                    s_val: float | None = None
                    t_val = 0.0
                    if len(z) >= 4 and uv.shape == (len(z), 2):
                        us = np.clip(np.rint(uv[:, 0]), 0, width - 1) * sx_low
                        vs = np.clip(np.rint(uv[:, 1]), 0, height - 1) * sy_low
                        x0 = np.floor(us).astype(np.int64)
                        x1 = np.minimum(x0 + 1, new_w - 1)
                        y0 = np.floor(vs).astype(np.int64)
                        y1 = np.minimum(y0 + 1, new_h - 1)
                        wx_b = us - x0
                        wy_b = vs - y0
                        sampled = (
                            (1.0 - wy_b) * ((1.0 - wx_b) * pl[y0, x0] + wx_b * pl[y0, x1])
                            + wy_b * ((1.0 - wx_b) * pl[y1, x0] + wx_b * pl[y1, x1])
                        )
                        keep = np.isfinite(sampled) & (sampled > 1e-7) & (z > z_min)
                        if np.count_nonzero(keep) >= 4:
                            s_val, t_val = fit_scale_shift_l1(sampled[keep], 1.0 / z[keep])
                    if s_val is None:
                        pos = pl[pl > 1e-7]
                        med_disp = float(np.median(pos)) if pos.size > 0 else 1.0
                        s_val, t_val = (1.0 / max(extent * med_disp, 1e-6)), 0.0
                    scales.append(s_val)
                    shifts.append(t_val)
                    if can_derive_normals:
                        fx, fy, cx, cy = camera_intrinsics(
                            colmap_scene.images[cid].camera.proj_matrix, width, height
                        )
                        fxs.append(fx)
                        fys.append(fy)
                        cxs.append(cx)
                        cys.append(cy)

                s_t = torch.tensor(scales, dtype=torch.float32, device=device).view(bsz, 1, 1)
                sh_t = torch.tensor(shifts, dtype=torch.float32, device=device).view(bsz, 1, 1)
                disp_cal = s_t * disp_full + sh_t
                valid_d = (
                    torch.isfinite(disp_full)
                    & (disp_full > 1e-7)
                    & (disp_cal > min_disp)
                    & (disp_cal > 0.0)
                )
                aligned_d = torch.where(
                    valid_d,
                    1.0 / torch.clamp(disp_cal, min_disp, max_disp),
                    torch.zeros_like(disp_full),
                )
                valid_d = valid_d & (aligned_d > 1e-5)
                conf = torch.where(valid_d, conf, torch.zeros_like(conf))

                packed_gpu = torch.empty((bsz, height, width, 4), dtype=torch.float32, device=device)
                packed_gpu[..., 0] = aligned_d
                packed_gpu[..., 1] = conf
                packed_gpu[..., 2] = OCT_INVALID_SENTINEL
                packed_gpu[..., 3] = OCT_INVALID_SENTINEL

                if can_derive_normals:
                    d4 = aligned_d.unsqueeze(1)
                    du = F.conv2d(F.conv2d(d4, d5_h), s5_v)[:, 0]
                    dv = F.conv2d(F.conv2d(d4, s5_h), d5_v)[:, 0]
                    mask_in = (valid_d & (conf > 0.0)).float().unsqueeze(1)
                    all_valid = F.max_pool2d(1.0 - mask_in, kernel_size=5, stride=1)[:, 0] < 0.5
                    d_max = F.max_pool2d(d4, kernel_size=5, stride=1)[:, 0]
                    d_min = -F.max_pool2d(-d4, kernel_size=5, stride=1)[:, 0]
                    patch_valid = all_valid & (d_max <= 1.15 * torch.clamp(d_min, min=1e-5))

                    fx_t = torch.tensor(fxs, dtype=torch.float32, device=device).view(bsz, 1, 1)
                    fy_t = torch.tensor(fys, dtype=torch.float32, device=device).view(bsz, 1, 1)
                    cx_t = torch.tensor(cxs, dtype=torch.float32, device=device).view(bsz, 1, 1)
                    cy_t = torch.tensor(cys, dtype=torch.float32, device=device).view(bsz, 1, 1)
                    d_center = aligned_d[:, r : height - r, r : width - r]
                    nx = fx_t * du
                    ny = fy_t * dv
                    nz = -(d_center + (xs_row - cx_t) * du + (ys_col - cy_t) * dv)
                    len_sq = nx * nx + ny * ny + nz * nz
                    inv_len = torch.rsqrt(len_sq + 1e-12)
                    nx = nx * inv_len
                    ny = ny * inv_len
                    nz = nz * inv_len

                    good_n = patch_valid & (len_sq > 1e-12)
                    inv_l1 = 1.0 / torch.clamp(nx.abs() + ny.abs() + nz.abs(), min=1e-12)
                    px = nx * inv_l1
                    py = ny * inv_l1
                    neg = nz < 0.0
                    ox = torch.where(neg, (1.0 - py.abs()) * torch.where(px >= 0.0, 1.0, -1.0), px)
                    oy = torch.where(neg, (1.0 - px.abs()) * torch.where(py >= 0.0, 1.0, -1.0), py)
                    sentinel = torch.full_like(ox, OCT_INVALID_SENTINEL)
                    packed_gpu[:, r : height - r, r : width - r, 2] = torch.where(good_n, ox, sentinel)
                    packed_gpu[:, r : height - r, r : width - r, 3] = torch.where(good_n, oy, sentinel)

                packed_cpu = packed_gpu.cpu().numpy()
                for bi, cid in enumerate(batch_ids):
                    packed_by_cam[cid] = np.ascontiguousarray(packed_cpu[bi])

                if progress is not None:
                    progress(min(b0 + bsz, total), total)
    finally:
        del rgb_pin
        torch.cuda.empty_cache()

    return packed_by_cam


def prepare_scene_geometry_targets(
    *,
    scene_dir: Path | str | None,
    colmap_scene: ColmapDataset,
    train_indices: Sequence[int],
    targets_srgb: Sequence[np.ndarray],
    width: int,
    height: int,
    model_name: str = "zipdepth",
    model_path: str = "",
    derive_normals: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict[int, np.ndarray]:
    """Predict, align to COLMAP, and pack ``(H, W, 4)`` float32 geometry targets for all train views."""
    started = time.perf_counter()
    scene_path = Path(scene_dir) if scene_dir is not None else None
    predictor = create_geometry_predictor(model_name, scene_dir=scene_path, model_path=model_path)
    sparse_by_cam = extract_colmap_sparse_depths(
        scene_path, colmap_scene, train_indices, width, height
    )

    total = len(train_indices)
    if (
        isinstance(predictor, ZipDepthPredictor)
        and predictor.device.startswith("cuda")
        and all(targets_srgb[cid].shape[:2] == (height, width) for cid in train_indices)
    ):
        packed_by_cam = _prepare_zipdepth_targets_cuda(
            predictor=predictor,
            colmap_scene=colmap_scene,
            train_indices=train_indices,
            targets_srgb=targets_srgb,
            sparse_by_cam=sparse_by_cam,
            width=width,
            height=height,
            derive_normals=derive_normals,
            progress=progress,
        )
    else:
        packed_by_cam = {}
        for done, cam_idx in enumerate(train_indices, start=1):
            entry = colmap_scene.images[cam_idx]
            rgb = targets_srgb[cam_idx][..., :3]
            pred = predictor.predict(rgb, image_name=entry.image_name, camera=entry.camera)

            aligned_depth: np.ndarray | None = None
            valid_depth: np.ndarray | None = None
            if pred.depth is not None:
                uv, z = sparse_by_cam[cam_idx]
                aligned_depth, valid_depth = align_monocular_depth(
                    pred.depth,
                    space=pred.space,
                    sparse_uv=uv,
                    sparse_z=z,
                    scene_extent=colmap_scene.scene_extent,
                )

            if pred.confidence is not None:
                conf = pred.confidence
            elif pred.space.lower() in ("exact", "metric"):
                conf = np.ones((height, width), dtype=np.float32)
            else:
                conf = sobel_edge_confidence(rgb)

            if valid_depth is not None:
                conf = np.where(valid_depth, conf, 0.0).astype(np.float32)

            packed_by_cam[cam_idx] = pack_geometry_target(
                width=width,
                height=height,
                proj_matrix=entry.camera.proj_matrix,
                depth=aligned_depth,
                normal=pred.normal if derive_normals else None,
                confidence=conf,
                derive_normals_from_depth=derive_normals,
            )
            if progress is not None:
                progress(done, total)

    elapsed = time.perf_counter() - started
    print(
        f"[geometry] prepared {total} {predictor.name} targets at {width}x{height} in {elapsed:.2f}s",
        flush=True,
    )
    return packed_by_cam
