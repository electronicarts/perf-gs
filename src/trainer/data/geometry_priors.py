# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Extensible monocular & precomputed geometry priors (ZipDepth, precomputed GT, custom plugins)
with COLMAP sparse-depth L1 scale-and-shift alignment (DRGSplat Sec. 3.1)."""

from __future__ import annotations

import os
import struct
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from trainer.common.geometry_math import (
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
        disp = scale * raw.astype(np.float64) + shift
        min_disp = 1.0 / z_max
        max_disp = 1.0 / z_min
        valid = np.isfinite(raw) & (raw > 1e-7) & (disp > min_disp)
        aligned = np.where(valid, 1.0 / np.clip(disp, min_disp, max_disp), 0.0)
        return aligned.astype(np.float32), valid

    if mode == "depth":
        keep = np.isfinite(sampled) & (sampled > 1e-7) & (sparse_z > z_min)
        if np.count_nonzero(keep) >= 4:
            scale, shift = fit_scale_shift_l1(sampled[keep], sparse_z[keep])
        else:
            med_d = float(np.median(raw[raw > 1e-7])) if np.any(raw > 1e-7) else 1.0
            scale, shift = extent / max(med_d, 1e-6), 0.0
        aligned = scale * raw.astype(np.float64) + shift
        valid = np.isfinite(aligned) & (raw > 1e-7) & (aligned > z_min) & (aligned < z_max)
        return np.where(valid, aligned, 0.0).astype(np.float32), valid

    raise ValueError(f"Unsupported depth prediction space: {space!r}")


# ---------------------------------------------------------------------------
# COLMAP Visible Sparse Depth Extraction
# ---------------------------------------------------------------------------


def _parse_points3d_map_bin(path: Path) -> dict[int, np.ndarray]:
    header = struct.Struct("<Q3d3B8xQ")
    pts: dict[int, np.ndarray] = {}
    with path.open("rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            pid, x, y, z, _r, _g, _b, track_len = header.unpack(f.read(header.size))
            f.seek(track_len * 8, 1)
            pts[int(pid)] = np.array([x, y, z], dtype=np.float64)
    return pts


def _parse_points3d_map_txt(path: Path) -> dict[int, np.ndarray]:
    pts: dict[int, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pts[int(parts[0])] = np.array(
                [float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64
            )
    return pts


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
    pts_map: dict[int, np.ndarray] = {}

    if scene_dir is not None:
        sparse, fmt = _find_sparse_dir(Path(scene_dir))
        if sparse is not None and fmt == "bin" and (sparse / "points3D.bin").is_file():
            cams = _parse_cameras_bin(sparse / "cameras.bin")
            pts_map = _parse_points3d_map_bin(sparse / "points3D.bin")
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
            pts_map = _parse_points3d_map_txt(sparse / "points3D.txt")
            raw_txt = _parse_image_tracks_txt(sparse / "images.txt", target_names)
            for name, (cam_id, xy, pids) in raw_txt.items():
                if cam_id in cams:
                    c = cams[cam_id]
                    tracks_by_name[name] = ((int(c["width"]), int(c["height"])), xy, pids)

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx in camera_indices:
        entry = colmap_scene.images[idx]
        cam = entry.camera
        uv_arr = np.zeros((0, 2), dtype=np.float32)
        z_arr = np.zeros(0, dtype=np.float32)

        if entry.image_name in tracks_by_name and pts_map:
            (sensor_w, sensor_h), xy, pids = tracks_by_name[entry.image_name]
            valid_rows = [k for k, pid in enumerate(pids) if int(pid) in pts_map]
            if len(valid_rows) >= 8:
                pts_w = np.array([pts_map[int(pids[k])] for k in valid_rows], dtype=np.float64)
                xy_sel = xy[valid_rows]
                R = cam.view_matrix[:3, :3].astype(np.float64)
                t = cam.view_matrix[:3, 3].astype(np.float64)
                z = (pts_w @ R.T + t)[:, 2]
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


def _make_divisible(value: float, divisor: int = 32) -> int:
    return max(divisor, int(round(value / divisor) * divisor))


def resolve_zipdepth_paths(model_path: str = "") -> tuple[Path, Path]:
    """Locate ``(repo_dir, checkpoint_path)`` for ZipDepth."""
    candidates: list[Path] = []
    if model_path:
        explicit = Path(model_path).expanduser().resolve()
        if explicit.is_file():
            return explicit.parent.parent, explicit
        candidates.append(explicit)
    env_path = os.environ.get("ZIPDEPTH_PATH", "").strip()
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p.parent.parent, p
        candidates.append(p)

    candidates.extend([
        REPO_ROOT / ".zipdepth" / "ZipDepth",
        REPO_ROOT / ".zipdepth",
        REPO_ROOT.parent / "ZipDepth",
        Path.home() / "Desktop" / "ZipDepth",
        Path.home() / "ZipDepth",
    ])

    for root in candidates:
        ckpt = root / "checkpoints" / "zipdepth_base.pth"
        if (root / "zipdepth").is_dir() and ckpt.is_file():
            return root, ckpt
        ckpt_npu = root / "checkpoints" / "zipdepth_base_npu.pth"
        if (root / "zipdepth").is_dir() and ckpt_npu.is_file():
            return root, ckpt_npu

    raise FileNotFoundError(
        "ZipDepth repository/checkpoint not found. Clone https://github.com/fabiotosi92/ZipDepth "
        f"next to this workspace ({REPO_ROOT.parent / 'ZipDepth'}) or pass --depth-model-path <path>."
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
    ) -> None:
        del scene_dir  # scene-independent pretrained weights
        import torch

        repo_dir, ckpt_path = resolve_zipdepth_paths(model_path)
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

    packed_by_cam: dict[int, np.ndarray] = {}
    total = len(train_indices)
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
