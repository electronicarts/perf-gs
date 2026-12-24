# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trainer.data.dataset import Camera

_SH_C0 = 0.28209479177387814


@dataclass(frozen=True)
class _CameraModel:
    model_id: int
    name: str
    num_params: int
    isotropic: bool
    distortion: str | None  # None, "opencv", or "fisheye"


# COLMAP sensor_models.h IDs and parameter counts.
_CAMERA_MODELS = (
    _CameraModel(0, "SIMPLE_PINHOLE", 3, isotropic=True, distortion=None),
    _CameraModel(1, "PINHOLE", 4, isotropic=False, distortion=None),
    _CameraModel(2, "SIMPLE_RADIAL", 4, isotropic=True, distortion="opencv"),
    _CameraModel(3, "RADIAL", 5, isotropic=True, distortion="opencv"),
    _CameraModel(4, "OPENCV", 8, isotropic=False, distortion="opencv"),
    _CameraModel(5, "OPENCV_FISHEYE", 8, isotropic=False, distortion="fisheye"),
    _CameraModel(6, "FULL_OPENCV", 12, isotropic=False, distortion="opencv"),
    _CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4, isotropic=True, distortion="fisheye"),
    _CameraModel(9, "RADIAL_FISHEYE", 5, isotropic=True, distortion="fisheye"),
)
_MODELS_BY_ID = {spec.model_id: spec for spec in _CAMERA_MODELS}
_MODELS_BY_NAME = {spec.name: spec for spec in _CAMERA_MODELS}
# Known COLMAP models without OpenCV equivalents, with parameter counts so binary reads stay aligned.
_UNSUPPORTED_BIN_PARAMS = {7: ("FOV", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


@dataclass
class ColmapImageEntry:
    # image id starts at 1
    image_id: int
    image_name: str
    camera: Camera
    undistort_maps: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class ColmapDataset:
    images: list[ColmapImageEntry]
    image_dir: Path
    initial_points: dict[str, np.ndarray]
    scene_extent: float = 1.0              # bounding sphere radius
    downsample: int = 1


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _build_camera_record(
    spec: _CameraModel,
    width: int,
    height: int,
    params: Sequence[float] | tuple[float, ...],
) -> dict:
    if len(params) != spec.num_params:
        raise ValueError(
            f"COLMAP camera model {spec.name} expects {spec.num_params} params, got {len(params)}"
        )
    if spec.isotropic:
        f_, cx, cy = params[:3]
        fx = fy = float(f_)
        raw_dist = params[3:]
    else:
        fx, fy, cx, cy = (float(v) for v in params[:4])
        raw_dist = params[4:]
    if spec.distortion is None:
        dist_coeffs: tuple[float, ...] = ()
    else:
        # OpenCV and cv2.fisheye require at least 4 coeffs (k1, k2, p1/k3, p2/k4); FULL_OPENCV uses 8.
        dist_coeffs = tuple(float(c) for c in raw_dist) + (0.0,) * max(0, 4 - len(raw_dist))
    return {
        "model": spec.name,
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": float(cx),
        "cy": float(cy),
        "distortion": spec.distortion,
        "dist_coeffs": dist_coeffs,
    }


def _parse_cameras(path: Path) -> dict[int, dict]:
    """Return dict of camera_id -> {model, width, height, fx, fy, cx, cy, ...}."""
    cameras: dict[int, dict] = {}
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]
            spec = _MODELS_BY_NAME.get(model)
            if spec is None:
                raise ValueError(f"unsupported COLMAP camera model {model}")
            cameras[cam_id] = _build_camera_record(spec, width, height, params)
    return cameras


def _parse_images(path: Path) -> list[dict]:
    entries: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f]
    idx = 0
    n = len(raw_lines)
    while idx < n:
        stripped = raw_lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        parts = stripped.split(maxsplit=9)
        if len(parts) < 10:
            raise ValueError(f"malformed image header line in {path}: {stripped!r}")
        entries.append({
            "image_id": int(parts[0]),
            "qw": float(parts[1]), "qx": float(parts[2]),
            "qy": float(parts[3]), "qz": float(parts[4]),
            "tx": float(parts[5]), "ty": float(parts[6]), "tz": float(parts[7]),
            "camera_id": int(parts[8]),
            "name": parts[9],
        })
        # Advance past the mandatory POINTS2D line (even when empty for 0-feature views).
        if idx + 1 < n and not raw_lines[idx + 1].lstrip().startswith("#"):
            idx += 2
        else:
            idx += 1
    return entries


def _parse_points3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions (N,3) float32, colors (N,3) float32 in [0,1])."""
    pts: list[list[float]] = []
    colors: list[list[float]] = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            colors.append([int(parts[4]) / 255.0, int(parts[5]) / 255.0, int(parts[6]) / 255.0])
    positions = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)
    rgb = np.array(colors, dtype=np.float32) if colors else np.zeros((0, 3), dtype=np.float32)
    return positions, rgb


def _view_matrix(qw: float, qx: float, qy: float, qz: float,
                 tx: float, ty: float, tz: float) -> np.ndarray:
    R = _quat_wxyz_to_rotmat(np.array([qw, qx, qy, qz]))
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R
    M[:3, 3] = [tx, ty, tz]
    return M


def _projection_matrix(fx: float, fy: float, cx: float, cy: float,
                       width: int, height: int,
                       z_near: float = 0.01, z_far: float = 100.0) -> np.ndarray:
    M = np.zeros((4, 4), dtype=np.float32)
    M[0, 0] = 2.0 * fx / width
    M[1, 1] = 2.0 * fy / height
    M[0, 2] = 2.0 * cx / width - 1.0
    M[1, 2] = 2.0 * cy / height - 1.0
    M[2, 2] = z_far / (z_far - z_near)
    M[2, 3] = -z_far * z_near / (z_far - z_near)
    M[3, 2] = 1.0
    return M


def _srgb_colors_to_sh0(srgb: np.ndarray) -> np.ndarray:
    return ((srgb - 0.5) / _SH_C0).astype(np.float32)


def _has_complete_sparse_files(directory: Path, ext: str, min_size: int = 1, *, require_points3d: bool = True) -> bool:
    names = ("cameras", "images", "points3D") if require_points3d else ("cameras", "images")
    return all(
        (directory / f"{stem}.{ext}").is_file()
        and (directory / f"{stem}.{ext}").stat().st_size >= min_size
        for stem in names
    )


def _find_sparse_dir(scene_dir: Path, *, require_points3d: bool = True) -> tuple[Path | None, str]:
    """Tries complete sparse/0/text/*.txt, then sparse/0/*.txt, then sparse/0/*.bin."""
    d = scene_dir / "sparse" / "0" / "text"
    if _has_complete_sparse_files(d, "txt", min_size=1, require_points3d=require_points3d):
        return d, "text"
    d = scene_dir / "sparse" / "0"
    if _has_complete_sparse_files(d, "txt", min_size=1, require_points3d=require_points3d):
        return d, "text"
    if _has_complete_sparse_files(d, "bin", min_size=8, require_points3d=require_points3d):
        return d, "bin"
    return None, ""


def _read_exact_bin(f, num_bytes: int, path: Path) -> bytes:
    buf = f.read(num_bytes)
    if len(buf) != num_bytes:
        raise ValueError(
            f"truncated COLMAP binary file {path}: expected {num_bytes} bytes, got {len(buf)}"
        )
    return buf


def _parse_cameras_bin(path: Path) -> dict[int, dict]:
    cameras: dict[int, dict] = {}
    with path.open("rb") as f:
        num_cameras = struct.unpack("<Q", _read_exact_bin(f, 8, path))[0]
        for _ in range(num_cameras):
            cam_id, model_id, w, h = struct.unpack("<iIQQ", _read_exact_bin(f, 24, path))
            spec = _MODELS_BY_ID.get(model_id)
            if spec is not None:
                params = struct.unpack(
                    f"<{spec.num_params}d", _read_exact_bin(f, spec.num_params * 8, path),
                )
                cameras[cam_id] = _build_camera_record(spec, int(w), int(h), params)
            elif model_id in _UNSUPPORTED_BIN_PARAMS:
                _, num_params = _UNSUPPORTED_BIN_PARAMS[model_id]
                _read_exact_bin(f, num_params * 8, path)
            else:
                raise ValueError(f"unsupported COLMAP camera model id {model_id}")
    return cameras


def _has_distortion(cam: dict) -> bool:
    return cam.get("distortion") is not None and any(c != 0.0 for c in cam.get("dist_coeffs", ()))


def _scaled_cv_intrinsics(
    cam: dict, width: int, height: int,
) -> tuple[np.ndarray, float, float, float, float]:
    sx = width / cam["width"]
    sy = height / cam["height"]
    fx = cam["fx"] * sx
    fy = cam["fy"] * sy
    cx = cam["cx"] * sx
    cy = cam["cy"] * sy
    # COLMAP places pixel (0, 0) center at (0.5, 0.5); OpenCV places it at (0.0, 0.0).
    K = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, fx, fy, cx, cy


def _solve_undistortion(
    cam: dict, width: int, height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(K, dist, new_K)`` in OpenCV pixel coordinates, or ``None`` if pinhole."""
    if not _has_distortion(cam):
        return None
    import cv2

    K, _, _, _, _ = _scaled_cv_intrinsics(cam, width, height)
    dist = np.asarray(cam["dist_coeffs"], dtype=np.float64)
    size = (width, height)
    if cam["distortion"] == "fisheye":
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, dist, size, np.eye(3), balance=0.0,
        )
    else:
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, alpha=0.0, newImgSize=size)
    # Guard against degenerate inverse estimates on extreme wide-angle border samples.
    if not (np.isfinite(new_K).all() and new_K[0, 0] > 0.0 and new_K[1, 1] > 0.0):
        new_K = K.copy()
    return K, dist, new_K


def _calibrate_camera_view(
    cam: dict, width: int, height: int,
) -> tuple[float, float, float, float, tuple[np.ndarray, np.ndarray] | None]:
    """Return undistorted ``(fx, fy, cx, cy, remap_xy)`` at target ``(width, height)``."""
    solved = _solve_undistortion(cam, width, height)
    if solved is None:
        _, fx, fy, cx, cy = _scaled_cv_intrinsics(cam, width, height)
        return fx, fy, cx, cy, None

    import cv2

    K, dist, new_K = solved
    size = (width, height)
    if cam["distortion"] == "fisheye":
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, dist, np.eye(3), new_K, size, cv2.CV_32FC1,
        )
    else:
        map_x, map_y = cv2.initUndistortRectifyMap(K, dist, None, new_K, size, cv2.CV_32FC1)
    return (
        float(new_K[0, 0]),
        float(new_K[1, 1]),
        float(new_K[0, 2] + 0.5),
        float(new_K[1, 2] + 0.5),
        (map_x, map_y),
    )


def _undistort_points(
    xy: np.ndarray, cam: dict, width: int, height: int,
) -> tuple[np.ndarray, float, float, float, float]:
    """Map COLMAP 2D observations into the undistorted ``(width, height)`` view and intrinsics."""
    pts_raw = np.asarray(xy, dtype=np.float64)
    scale = np.array([width / cam["width"], height / cam["height"]], dtype=np.float64)
    pts_scaled = pts_raw * scale
    solved = _solve_undistortion(cam, width, height)
    if solved is None:
        _, fx, fy, cx, cy = _scaled_cv_intrinsics(cam, width, height)
        return pts_scaled, fx, fy, cx, cy

    K, dist, new_K = solved
    fx = float(new_K[0, 0])
    fy = float(new_K[1, 1])
    cx = float(new_K[0, 2] + 0.5)
    cy = float(new_K[1, 2] + 0.5)
    if len(pts_scaled) == 0:
        return pts_scaled, fx, fy, cx, cy

    import cv2

    pts_cv = (pts_scaled - 0.5).reshape(-1, 1, 2)
    if cam["distortion"] == "fisheye":
        undist = cv2.fisheye.undistortPoints(pts_cv, K, dist, P=new_K)
    else:
        undist = cv2.undistortPoints(pts_cv, K, dist, P=new_K)
    return undist.reshape(-1, 2) + 0.5, fx, fy, cx, cy


def _parse_images_bin(path: Path, track_names: set[str] | None = None) -> list[dict]:
    entries: list[dict] = []
    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        num_images = struct.unpack("<Q", _read_exact_bin(f, 8, path))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<i", _read_exact_bin(f, 4, path))[0]
            qw, qx, qy, qz = struct.unpack("<4d", _read_exact_bin(f, 32, path))
            tx, ty, tz = struct.unpack("<3d", _read_exact_bin(f, 24, path))
            camera_id = struct.unpack("<i", _read_exact_bin(f, 4, path))[0]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if not c:
                    raise ValueError(f"unterminated image name for image_id {image_id} in {path}")
                if c == b"\x00":
                    break
                name_bytes.extend(c)
            name = name_bytes.decode("utf-8")
            num_points2d = struct.unpack("<Q", _read_exact_bin(f, 8, path))[0]
            remaining = file_size - f.tell()
            if num_points2d > remaining // 24:
                raise ValueError(
                    f"truncated COLMAP binary file {path}: expected {int(num_points2d) * 24} bytes, got {remaining}"
                )
            byte_count = int(num_points2d) * 24
            tracks = {}
            if track_names is not None and name in track_names:
                dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
                features = np.frombuffer(_read_exact_bin(f, byte_count, path), dtype).copy()
                tracks["tracks"] = features[features["id"] >= 0]
            elif byte_count > 0:
                f.seek(byte_count, 1)
            entries.append({
                "image_id": image_id,
                "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                "tx": tx, "ty": ty, "tz": tz,
                "camera_id": camera_id,
                "name": name,
                **tracks,
            })
    return entries


def _parse_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    header = struct.Struct("<8x3d3B8xQ")  # skip the point ID and reprojection error
    pts: list[list[float]] = []
    colors: list[list[float]] = []
    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        num_points = struct.unpack("<Q", _read_exact_bin(f, 8, path))[0]
        for _ in range(num_points):
            x, y, z, r, g, b, track_length = header.unpack(
                _read_exact_bin(f, header.size, path)
            )
            remaining = file_size - f.tell()
            if track_length > remaining // 8:
                raise ValueError(
                    f"truncated COLMAP binary file {path}: expected {int(track_length) * 8} bytes, got {remaining}"
                )
            if track_length > 0:
                f.seek(int(track_length) * 8, 1)
            pts.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])
    positions = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)
    rgb = np.array(colors, dtype=np.float32) if colors else np.zeros((0, 3), dtype=np.float32)
    return positions, rgb


def load_colmap(
    scene_dir: Path | str,
    width: int | None = None,
    height: int | None = None,
    downsample: int | None = 1,
    init_opacity: float = 0.1,
) -> ColmapDataset:
    scene_dir = Path(scene_dir)
    if downsample is None:
        # The Mip-NeRF 360 benchmark uses half resolution indoors and quarter outdoors.
        downsample = 4
        path = scene_dir.resolve()
        if path.name.lower() in {"bonsai", "counter", "kitchen", "room"}:
            known_root = path.parent.name.lower() in {"360_v2", "mipnerf360", "mipnerf360_v2"}
            released_scene = (path / "poses_bounds.npy").is_file() and (path / "images_2").is_dir()
            if known_root or released_scene or all((path.parent / s).is_dir() for s in ("bicycle", "garden", "stump")):
                downsample = 2
    if downsample < 1:
        raise ValueError("--downsample must be at least 1")

    if downsample > 1 and (scene_dir / f"images_{downsample}").exists():
        img_dir = scene_dir / f"images_{downsample}"
    else:
        img_dir = scene_dir / "images"

    sparse_dir, fmt = _find_sparse_dir(scene_dir)
    if sparse_dir is None:
        raise FileNotFoundError(
            f"No COLMAP sparse reconstruction found in {scene_dir}/sparse/0/ "
            f"(tried text/*.txt, *.txt, *.bin)")

    if fmt == "text":
        cams = _parse_cameras(sparse_dir / "cameras.txt")
        imgs = _parse_images(sparse_dir / "images.txt")
        pts3d, pts_colors = _parse_points3d(sparse_dir / "points3D.txt")
    else:
        cams = _parse_cameras_bin(sparse_dir / "cameras.bin")
        imgs = _parse_images_bin(sparse_dir / "images.bin")
        pts3d, pts_colors = _parse_points3d_bin(sparse_dir / "points3D.bin")

    if not imgs:
        raise ValueError(f"COLMAP sparse reconstruction in {sparse_dir} contains zero images")
    imgs = sorted(imgs, key=lambda r: r["name"])

    size_counts: dict[tuple[int, int], int] = {}
    for rec in imgs:
        cam_id = rec["camera_id"]
        cam = cams.get(cam_id)
        if cam is None:
            raise ValueError(
                f"image {rec['name']} references unsupported COLMAP camera id {cam_id}"
            )
        key = (cam["width"], cam["height"])
        size_counts[key] = size_counts.get(key, 0) + 1
    # Ties break on pixel count, so the choice never depends on dict order.
    native_w, native_h = max(size_counts,
                             key=lambda s: (size_counts[s], s[0] * s[1]))
    uniform = len(size_counts) == 1
    if not uniform:
        spread = ", ".join(f"{w}x{h}x{n}" for (w, h), n in
                           sorted(size_counts.items(), key=lambda kv: -kv[1]))
        print(f"[colmap] {len(size_counts)} native camera sizes in this model "
              f"({spread}) - typical of an undistorted reconstruction. Rendering "
              f"at the most common size ({native_w}x{native_h}); the other "
              f"{len(imgs) - size_counts[(native_w, native_h)]} views are "
              f"resampled on load and keep their own intrinsics.")

    if width is None or height is None:
        # Prefer images_N's real size (the downsampler rounds); mixed-size models use the records.
        disk_w = disk_h = None
        if uniform and img_dir != scene_dir / "images":
            try:
                from PIL import Image
                sample = next(p for p in sorted(img_dir.iterdir())
                              if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
                disk_w, disk_h = Image.open(sample).size
            except (StopIteration, OSError):
                disk_w = disk_h = None
        if width is None:
            width = disk_w if disk_w is not None else native_w // downsample
        if height is None:
            height = disk_h if disk_h is not None else native_h // downsample

    # Precompute projection matrices and undistortion maps once per camera model record.
    calibrated: dict[int, tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]] = {}
    image_entries: list[ColmapImageEntry] = []
    for rec in imgs:
        cam_id = rec["camera_id"]
        cam = cams[cam_id]
        if cam_id not in calibrated:
            fx, fy, cx, cy, maps = _calibrate_camera_view(cam, width, height)
            proj = _projection_matrix(
                fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height,
            ).astype(np.float32)
            calibrated[cam_id] = (proj, maps)
        proj, maps = calibrated[cam_id]
        view = _view_matrix(
            rec["qw"], rec["qx"], rec["qy"], rec["qz"],
            rec["tx"], rec["ty"], rec["tz"],
        )
        camera = Camera(
            view_matrix=view.astype(np.float32),
            proj_matrix=proj.copy(),
            image_size=(width, height),
        )
        image_entries.append(ColmapImageEntry(
            image_id=rec["image_id"], image_name=rec["name"], camera=camera,
            undistort_maps=maps,
        ))

    n = pts3d.shape[0]

    # gsplat-style k-NN scale init: SfM point density varies too much for a uniform scale.
    from scipy.spatial import cKDTree
    k = 3
    if n >= k + 1:
        tree = cKDTree(pts3d)
        dists, _ = tree.query(pts3d, k=k + 1)   # (n, k+1), col 0 is self
        dist_sq = (dists[:, 1:k + 1] ** 2).mean(axis=-1).astype(np.float32)
        dist_sq = np.clip(dist_sq, 1e-7, None)
        knn_dist = np.sqrt(dist_sq)
    else:
        knn_dist = np.full(n, 0.01, dtype=np.float32)
    log_scale_per_point = np.log(knn_dist)

    initial_points = {
        "means": pts3d,
        "log_scales": np.repeat(log_scale_per_point[:, None], 3, axis=1).astype(np.float32),
        "rot_quats": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        # Probabilities; converted to logits on upload.
        "opacities": np.full(n, init_opacity, dtype=np.float32),
        # SH band-0 (DC) coefficients from the sRGB point colors, despite the key's name.
        "color_logits": _srgb_colors_to_sh0(pts_colors),
    }

    # Camera bounding-sphere radius * 1.1 (the 3DGS convention); scales densify thresholds.
    cam_positions = []
    for rec in imgs:
        R = _quat_wxyz_to_rotmat(np.array([rec["qw"], rec["qx"], rec["qy"], rec["qz"]]))
        t = np.array([rec["tx"], rec["ty"], rec["tz"]])
        cam_positions.append(-R.T @ t)
    cam_positions = np.array(cam_positions, dtype=np.float64)
    cam_centroid = cam_positions.mean(axis=0)
    scene_extent = float(np.linalg.norm(cam_positions - cam_centroid, axis=1).max()) * 1.1

    return ColmapDataset(
        images=image_entries,
        image_dir=img_dir,
        initial_points=initial_points,
        scene_extent=scene_extent,
        downsample=downsample,
    )


def _resize_image(array: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    if (array.shape[1], array.shape[0]) == (width, height):
        return array
    # INTER_AREA degenerates to nearest-neighbour when enlarging (off-size undistorted views).
    shrinking = width <= array.shape[1] and height <= array.shape[0]
    return cv2.resize(
        array, (width, height),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
    )


def load_colmap_image(entry: ColmapImageEntry, image_dir: Path, width: int, height: int,
               load_alpha: bool = False) -> np.ndarray:
    """Read a PNG/JPG as float32 sRGB in [0, 1] at (width, height).

    (H, W, 4) when ``load_alpha`` and the image has alpha, else (H, W, 3). EXIF
    orientation is ignored: rotating would disagree with the COLMAP intrinsics.
    """
    import cv2
    path = image_dir / entry.image_name
    # IMREAD_COLOR collapses grayscale/alpha sources to 3-channel 8-bit BGR.
    flags = cv2.IMREAD_IGNORE_ORIENTATION | (
        cv2.IMREAD_UNCHANGED if load_alpha else cv2.IMREAD_COLOR)
    array = cv2.imread(str(path), flags)
    if array is None and path.exists():
        # cv2.imread uses the ANSI file API on Windows; decode the bytes for non-code-page paths.
        array = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if array is None:
        if not path.exists():
            raise FileNotFoundError(f"image not found: {path}")
        raise OSError(f"failed to decode image: {path}")

    channels = 1 if array.ndim == 2 else array.shape[2]
    if load_alpha and channels == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGBA)
    elif channels == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
    elif channels == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    elif channels == 1:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    else:
        raise OSError(f"unsupported {channels}-channel image: {path}")

    maps = getattr(entry, "undistort_maps", None)
    remap_w, remap_h = (maps[0].shape[1], maps[0].shape[0]) if maps is not None else (width, height)
    array = _resize_image(array, remap_w, remap_h)
    # cv2.multiply frees the GIL numpy's cast holds; a bare scalar would only scale channel 0.
    if array.dtype.kind in "ui":
        scale = 1.0 / float(np.iinfo(array.dtype).max)
        array = cv2.multiply(array, (scale,) * 4, dtype=cv2.CV_32F)
    else:
        array = array.astype(np.float32)
    if maps is not None:
        array = cv2.remap(
            array, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        array = _resize_image(array, width, height)
    return np.ascontiguousarray(array)
