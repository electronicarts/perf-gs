# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trainer.data.dataset import Camera

_SH_C0 = 0.28209479177387814

@dataclass
class ColmapImageEntry:
    # image id starts at 1
    image_id: int
    image_name: str
    camera: Camera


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


def _parse_cameras(path: Path) -> dict[int, dict]:
    """Return dict of camera_id -> {model, width, height, fx, fy, cx, cy}."""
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
            if model == "SIMPLE_PINHOLE":
                f_, cx, cy = params
                fx = fy = f_
            elif model == "PINHOLE":
                fx, fy, cx, cy = params
            else:
                raise ValueError(f"unsupported COLMAP camera model {model}")
            cameras[cam_id] = {
                "model": model, "width": width, "height": height,
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            }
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


def _has_complete_sparse_files(directory: Path, ext: str, min_size: int = 1) -> bool:
    names = ("cameras", "images", "points3D")
    return all(
        (directory / f"{stem}.{ext}").is_file()
        and (directory / f"{stem}.{ext}").stat().st_size >= min_size
        for stem in names
    )


def _find_sparse_dir(scene_dir: Path) -> tuple[Path | None, str]:
    """Tries complete sparse/0/text/*.txt, then sparse/0/*.txt, then sparse/0/*.bin."""
    d = scene_dir / "sparse" / "0" / "text"
    if _has_complete_sparse_files(d, "txt", min_size=1):
        return d, "text"
    d = scene_dir / "sparse" / "0"
    if _has_complete_sparse_files(d, "txt", min_size=1):
        return d, "text"
    if _has_complete_sparse_files(d, "bin", min_size=8):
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
            if model_id == 0:
                params = struct.unpack("<3d", _read_exact_bin(f, 24, path))
                fx = fy = params[0]
                cx, cy = params[1], params[2]
                model = "SIMPLE_PINHOLE"
            elif model_id == 1:
                params = struct.unpack("<4d", _read_exact_bin(f, 32, path))
                fx, fy, cx, cy = params
                model = "PINHOLE"
            else:
                raise ValueError(
                    f"unsupported distorted COLMAP camera model ID {model_id} in {path}; "
                    f"undistort the reconstruction to PINHOLE/SIMPLE_PINHOLE before training"
                )
            cameras[cam_id] = {
                "model": model, "width": int(w), "height": int(h),
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            }
    return cameras


def _parse_images_bin(path: Path, track_names: set[str] | None = None) -> list[dict]:
    entries: list[dict] = []
    with path.open("rb") as f:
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
            byte_count = int(num_points2d) * 24
            tracks = {}
            if track_names is not None and name in track_names:
                dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
                features = np.frombuffer(_read_exact_bin(f, byte_count, path), dtype).copy()
                tracks["tracks"] = features[features["id"] >= 0]
            elif byte_count > 0:
                _read_exact_bin(f, byte_count, path)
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
        num_points = struct.unpack("<Q", _read_exact_bin(f, 8, path))[0]
        for _ in range(num_points):
            x, y, z, r, g, b, track_length = header.unpack(
                _read_exact_bin(f, header.size, path)
            )
            if track_length > 0:
                _read_exact_bin(f, int(track_length) * 8, path)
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
        if rec["camera_id"] not in cams:
            raise ValueError(
                f"image {rec['name']!r} references missing camera_id {rec['camera_id']} in {sparse_dir}"
            )
        cam = cams[rec["camera_id"]]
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

    image_entries: list[ColmapImageEntry] = []
    for rec in imgs:
        cam = cams[rec["camera_id"]]
        # Per-camera scale: load_colmap_image stretches each view to the target from its own size.
        sx = width / cam["width"]
        sy = height / cam["height"]
        view = _view_matrix(
            rec["qw"], rec["qx"], rec["qy"], rec["qz"],
            rec["tx"], rec["ty"], rec["tz"],
        )
        proj = _projection_matrix(
            fx=cam["fx"] * sx, fy=cam["fy"] * sy,
            cx=cam["cx"] * sx, cy=cam["cy"] * sy,
            width=width, height=height,
        )
        camera = Camera(
            view_matrix=view.astype(np.float32),
            proj_matrix=proj.astype(np.float32),
            image_size=(width, height),
        )
        image_entries.append(ColmapImageEntry(
            image_id=rec["image_id"], image_name=rec["name"], camera=camera,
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

    if (array.shape[1], array.shape[0]) != (width, height):
        # INTER_AREA degenerates to nearest-neighbour when enlarging (off-size undistorted views).
        shrinking = width <= array.shape[1] and height <= array.shape[0]
        array = cv2.resize(array, (width, height),
                           interpolation=cv2.INTER_AREA if shrinking
                           else cv2.INTER_LINEAR)
    # cv2.multiply frees the GIL numpy's cast holds; a bare scalar would only scale channel 0.
    if array.dtype.kind in "ui":
        scale = 1.0 / float(np.iinfo(array.dtype).max)
        array = cv2.multiply(array, (scale,) * 4, dtype=cv2.CV_32F)
    else:
        array = array.astype(np.float32)
    return np.ascontiguousarray(array)
