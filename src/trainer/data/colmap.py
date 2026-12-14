# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trainer.data.camera_models import (
    CAMERA_MODELS_BY_ID,
    CAMERA_MODELS_BY_NAME,
    DEFAULT_CAMERA_ADAPTERS,
    CameraAdapterRegistry,
    ColmapCameraModel,
    five_fisheye_views,
    RemapTransform,
)
from trainer.data.dataset import Camera
from trainer.data.image_io import (
    iter_image_files,
    probe_image_size,
    read_image_float32,
    resize_image_float32,
)
from trainer.data.panorama import PanoramaConfig, PanoramaLayout

_SH_C0 = 0.28209479177387814


@dataclass
class ColmapImageEntry:
    # image id starts at 1
    image_id: int
    image_name: str
    camera: Camera
    # Relative path of the source image on disk when different from image_name (e.g. expanded panorama views).
    source_name: str | None = None
    # Logical capture group for holdout splits (all virtual views of one panorama share one group).
    source_group: str | None = None
    # Optional camera-to-pinhole pixel remap (undistortion / spherical projection).
    remap: RemapTransform | None = None

    @property
    def disk_name(self) -> str:
        return self.source_name if self.source_name is not None else self.image_name


@dataclass
class ColmapDataset:
    images: list[ColmapImageEntry]
    image_dir: Path
    initial_points: dict[str, np.ndarray]
    scene_extent: float = 1.0              # bounding sphere radius
    downsample: int = 1
    camera_models: tuple[str, ...] = ()

    @property
    def max_image_size(self) -> tuple[int, int]:
        if not self.images:
            return (0, 0)
        return (
            max(e.camera.image_size[0] for e in self.images),
            max(e.camera.image_size[1] for e in self.images),
        )

    @property
    def uniform_resolution(self) -> bool:
        return len({e.camera.image_size for e in self.images}) <= 1


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _parse_cameras(path: Path) -> dict[int, ColmapCameraModel]:
    """Parse ``cameras.txt`` into typed :class:`ColmapCameraModel` records."""
    cameras: dict[int, ColmapCameraModel] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model_name = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = tuple(float(p) for p in parts[4:])
            spec = CAMERA_MODELS_BY_NAME.get(model_name)
            if spec is None:
                raise ValueError(f"unsupported COLMAP camera model {model_name}")
            if len(params) < spec.num_params:
                raise ValueError(
                    f"COLMAP camera {cam_id} ({model_name}) expected {spec.num_params} "
                    f"params, got {len(params)}"
                )
            cameras[cam_id] = ColmapCameraModel(
                camera_id=cam_id,
                model_id=spec.model_id,
                model_name=spec.name,
                width=width,
                height=height,
                params=params[: spec.num_params],
            )
    return cameras


def _parse_images(path: Path) -> list[dict]:
    entries: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        records = iter(f)
        for line in records:
            meta = line.strip()
            if not meta or meta.startswith("#"):
                continue
            parts = meta.split(maxsplit=9)
            if len(parts) != 10:
                raise ValueError(f"Invalid COLMAP image record in {path}: {meta!r}")
            entries.append({
                "image_id": int(parts[0]),
                "qw": float(parts[1]), "qx": float(parts[2]),
                "qy": float(parts[3]), "qz": float(parts[4]),
                "tx": float(parts[5]), "ty": float(parts[6]), "tz": float(parts[7]),
                "camera_id": int(parts[8]), "name": parts[9],
            })
            # COLMAP writes one points2D line per image, which may be empty.
            if next(records, None) is None:
                raise ValueError(f"Missing points2D line for image {parts[9]!r} in {path}")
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


def _find_sparse_dir(scene_dir: Path) -> tuple[Path | None, str]:
    """Tries sparse/0/text/*.txt, then sparse/0/*.txt, then sparse/0/*.bin."""
    d = scene_dir / "sparse" / "0" / "text"
    if (d / "cameras.txt").exists():
        return d, "text"
    d = scene_dir / "sparse" / "0"
    if (d / "cameras.txt").exists():
        return d, "text"
    if (d / "cameras.bin").exists():
        return d, "bin"
    return None, ""


def _parse_cameras_bin(path: Path) -> dict[int, ColmapCameraModel]:
    """Parse binary ``cameras.bin`` into typed :class:`ColmapCameraModel` records."""
    cameras: dict[int, ColmapCameraModel] = {}
    with path.open("rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, w, h = struct.unpack("<iIQQ", f.read(24))
            spec = CAMERA_MODELS_BY_ID.get(model_id)
            if spec is None:
                raise ValueError(f"unknown COLMAP binary camera model id {model_id}")
            params = struct.unpack(f"<{spec.num_params}d", f.read(spec.num_params * 8))
            cameras[cam_id] = ColmapCameraModel(
                camera_id=cam_id,
                model_id=spec.model_id,
                model_name=spec.name,
                width=int(w),
                height=int(h),
                params=params,
            )
    return cameras


def _parse_images_bin(path: Path, track_names: set[str] | None = None) -> list[dict]:
    entries: list[dict] = []
    with path.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<i", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            camera_id = struct.unpack("<i", f.read(4))[0]
            # Image name: null-terminated string.
            name_bytes = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_bytes += c
            name = name_bytes.decode("utf-8")
            # Only calibration needs registered observations, and only for its sampled train views.
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            tracks = {}
            if track_names is not None and name in track_names:
                dtype = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
                features = np.frombuffer(f.read(num_points2d * 24), dtype)
                tracks["tracks"] = features[features["id"] >= 0]
            else:
                f.seek(num_points2d * 24, 1)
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
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            x, y, z, r, g, b, track_length = header.unpack(f.read(header.size))
            f.seek(track_length * 8, 1)
            pts.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])
    positions = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)
    rgb = np.array(colors, dtype=np.float32) if colors else np.zeros((0, 3), dtype=np.float32)
    return positions, rgb


def _is_pano_rig_images(imgs: list[dict]) -> bool:
    """True when every image belongs to a rendered virtual panoramic rig (``pano_camera<k>/...``)."""
    return bool(imgs) and all(
        rec["name"].startswith("pano_camera") and "/" in rec["name"] for rec in imgs
    )


def _default_downsample(
    scene_dir: Path,
    cams: dict[int, ColmapCameraModel],
    imgs: list[dict],
) -> int:
    """Choose the benchmark default downsample factor when ``--downsample`` is omitted."""
    # Equirectangular 360 panoramas and reconstructed panoramic rigs already emit compact pinhole
    # faces (~512px), so default to full resolution unless an images_4/ pyramid exists.
    if not (scene_dir / "images_4").is_dir() and (
        (cams and all(c.is_spherical for c in cams.values())) or _is_pano_rig_images(imgs)
    ):
        return 1
    # The Mip-NeRF 360 benchmark uses half resolution indoors and quarter outdoors.
    path = scene_dir.resolve()
    if path.name.lower() in {"bonsai", "counter", "kitchen", "room"}:
        known_root = path.parent.name.lower() in {"360_v2", "mipnerf360", "mipnerf360_v2"}
        released_scene = (path / "poses_bounds.npy").is_file() and (path / "images_2").is_dir()
        if known_root or released_scene or all((path.parent / s).is_dir() for s in ("bicycle", "garden", "stump")):
            return 2
    return 4


def _probe_pyramid_sizes(
    img_dir: Path,
    imgs: list[dict],
    cams: dict[int, ColmapCameraModel],
    *,
    uniform_native: bool,
) -> dict[int, tuple[int, int] | None]:
    """Read actual disk image sizes from a pre-downsampled ``images_N/`` pyramid."""
    if uniform_native:
        sample = next(iter(iter_image_files(img_dir)), None)
        size = probe_image_size(sample) if sample is not None else None
        return dict.fromkeys(cams, size)
    sizes: dict[int, tuple[int, int] | None] = {}
    for rec in imgs:
        cid = rec["camera_id"]
        if cid in sizes:
            continue
        candidate = img_dir / rec["name"]
        sizes[cid] = probe_image_size(candidate) if candidate.is_file() else None
    return sizes


def _infer_synchronized_fisheye_groups(imgs: list[dict], cams: dict[int, ColmapCameraModel]) -> dict[str, str]:
    """Infer paired captures from unambiguous filenames and consistent relative poses.

    This is a conservative fallback for datasets without explicit rig frame metadata.
    Filename and pose agreement are evidence, not proof, of synchronization.
    """
    from itertools import combinations

    by_camera: dict[int, list[dict]] = {}
    for rec in imgs:
        if CAMERA_MODELS_BY_ID[cams[rec["camera_id"]].model_id].family == "fisheye":
            by_camera.setdefault(rec["camera_id"], []).append(rec)
    if len(by_camera) < 2:
        return {}

    def index(records, remove_suffix):
        mapping, suffixes = {}, set()
        for rec in records:
            stem = Path(rec["name"]).stem
            if remove_suffix:
                stem, sep, suffix = stem.rpartition('_')
                if not sep or not stem or not suffix:
                    return None, None
                suffixes.add(suffix)
            if stem in mapping:
                return None, None
            mapping[stem] = rec
        if remove_suffix and len(suffixes) != 1:
            return None, None
        return mapping, next(iter(suffixes), None)

    centers = []
    for records in by_camera.values():
        for rec in records:
            R = _quat_wxyz_to_rotmat(np.array([rec[k] for k in ("qw", "qx", "qy", "qz")]))
            t = np.array([rec[k] for k in ("tx", "ty", "tz")])
            centers.append(-R.T @ t)
    centers = np.asarray(centers)
    extent = float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
    translation_tolerance = max(0.02 * extent, 1e-8)
    parent = {rec["name"]: rec["name"] for records in by_camera.values() for rec in records}
    member_cameras = {rec["name"]: {rec["camera_id"]} for records in by_camera.values() for rec in records}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for left_id, right_id in combinations(sorted(by_camera), 2):
        left, right = by_camera[left_id], by_camera[right_id]
        if min(len(left), len(right)) < 3:
            continue
        best = []
        for remove_suffix in (False, True):
            a, suffix_a = index(left, remove_suffix)
            b, suffix_b = index(right, remove_suffix)
            if a is None or b is None or (remove_suffix and suffix_a == suffix_b):
                continue
            pairs = [(a[key], b[key]) for key in sorted(a.keys() & b.keys())]
            if len(pairs) > len(best):
                best = pairs
        if len(best) < 3 or len(best) < .8 * min(len(left), len(right)):
            continue
        rotations, translations = [], []
        for a, b in best:
            ra = _quat_wxyz_to_rotmat(np.array([a[k] for k in ("qw", "qx", "qy", "qz")]))
            rb = _quat_wxyz_to_rotmat(np.array([b[k] for k in ("qw", "qx", "qy", "qz")]))
            ta = np.array([a[k] for k in ("tx", "ty", "tz")])
            tb = np.array([b[k] for k in ("tx", "ty", "tz")])
            rel = rb @ ra.T
            rotations.append(rel)
            translations.append(tb - rel @ ta)
        rotations, translations = np.asarray(rotations), np.asarray(translations)
        u, _, vh = np.linalg.svd(np.median(rotations, axis=0))
        correction = np.diag((1., 1., np.linalg.det(u @ vh)))
        reference = u @ correction @ vh
        cosine = np.clip((np.trace(rotations @ reference.T, axis1=1, axis2=2) - 1) / 2, -1, 1)
        angle = np.arccos(cosine)
        offset = np.linalg.norm(translations - np.median(translations, axis=0), axis=1)
        consistent = (angle <= np.deg2rad(5)) & (offset <= translation_tolerance)
        if consistent.mean() < .9:
            continue
        for a, b in best:
            ra, rb = find(a["name"]), find(b["name"])
            if ra == rb or member_cameras[ra] & member_cameras[rb]:
                continue
            parent[rb] = ra
            member_cameras[ra] |= member_cameras[rb]
    result = {}
    for name in parent:
        root = find(name)
        if len(member_cameras[root]) > 1:
            result[name] = "\0sync:" + root
    if result:
        count = len(set(result.values()))
        print(f"[eval] inferred {count} synchronized fisheye capture groups from filenames and relative poses; "
              "verify synchronization for your dataset")
    else:
        print("[eval] no synchronized fisheye captures inferred; source images split independently")
    return result


def load_colmap(
    scene_dir: Path | str,
    width: int | None = None,
    height: int | None = None,
    downsample: int | None = 1,
    init_opacity: float = 0.1,
    *,
    pano_layout: PanoramaLayout | str = PanoramaLayout.CUBEMAP,
    pano_fov: float = 90.0,
    fisheye_layout: str = "single",
    fisheye_auto_mask: bool = True,
    adapters: CameraAdapterRegistry = DEFAULT_CAMERA_ADAPTERS,
) -> ColmapDataset:
    scene_dir = Path(scene_dir)
    if downsample is not None and downsample < 1:
        raise ValueError("--downsample must be at least 1")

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

    imgs = sorted(imgs, key=lambda r: r["name"])
    if not imgs:
        raise ValueError(f"COLMAP sparse reconstruction in {sparse_dir} has no registered images")

    if downsample is None:
        downsample = _default_downsample(scene_dir, cams, imgs)

    if downsample > 1 and (scene_dir / f"images_{downsample}").exists():
        img_dir = scene_dir / f"images_{downsample}"
    else:
        img_dir = scene_dir / "images"

    pano_rig = _is_pano_rig_images(imgs)
    pano_config = PanoramaConfig(
        layout=PanoramaLayout(pano_layout),
        fov_deg=float(pano_fov),
    )

    used_cam_ids = sorted({rec["camera_id"] for rec in imgs})
    native_sizes = {(cams[cid].width, cams[cid].height) for cid in used_cam_ids}
    uniform_native = len(native_sizes) == 1
    disk_sizes: dict[int, tuple[int, int] | None] = (
        _probe_pyramid_sizes(img_dir, imgs, cams, uniform_native=uniform_native)
        if img_dir != scene_dir / "images"
        else {}
    )

    footprints = {}
    if fisheye_layout == "five" and fisheye_auto_mask:
        from trainer.data.lens_footprint import detect_lens_footprint
        for cid in used_cam_ids:
            if CAMERA_MODELS_BY_ID[cams[cid].model_id].family != "fisheye":
                continue
            source_paths = [img_dir / rec["name"] for rec in imgs if rec["camera_id"] == cid]
            footprint = detect_lens_footprint(source_paths)
            if footprint is not None:
                footprints[cid] = footprint
                method = "refined" if footprint.source_validity is not None else "ellipse only"
                print(f"[fisheye] camera {cid}: detected image boundary from source frames ({method})")
            else:
                print(f"[fisheye] camera {cid}: no reliable lens boundary detected; "
                      "only projection validity will be masked")

    expanded_by_cam = {
        cid: (five_fisheye_views(cams[cid], downsample, (width, height), disk_sizes.get(cid),
                                  lens_footprint=footprints.get(cid))
              if fisheye_layout == "five" and CAMERA_MODELS_BY_ID[cams[cid].model_id].family == "fisheye"
              else adapters.expand_camera(
            cams[cid],
            downsample=downsample,
            forced_size=(width, height),
            disk_size=disk_sizes.get(cid),
            pano_config=pano_config,
        ))
        for cid in used_cam_ids
    }

    if fisheye_layout == "five":
        print("[fisheye] five views use an angular continuation past 90 degrees; "
              "verify the lens calibration in the periphery")

    synchronized = _infer_synchronized_fisheye_groups(imgs, cams)
    image_entries: list[ColmapImageEntry] = []
    for rec in imgs:
        specs = expanded_by_cam[rec["camera_id"]]
        R_world = _quat_wxyz_to_rotmat(np.array([rec["qw"], rec["qx"], rec["qy"], rec["qz"]]))
        t_world = np.array([rec["tx"], rec["ty"], rec["tz"]], dtype=np.float64)
        multi = len(specs) > 1
        stem = Path(rec["name"])
        for spec in specs:
            R_view = spec.cam_from_source_R @ R_world
            t_view = spec.cam_from_source_R @ t_world
            view = np.eye(4, dtype=np.float32)
            view[:3, :3] = R_view
            view[:3, 3] = t_view
            proj = _projection_matrix(
                fx=spec.fx, fy=spec.fy, cx=spec.cx, cy=spec.cy,
                width=spec.width, height=spec.height,
            )
            camera = Camera(
                view_matrix=view,
                proj_matrix=proj,
                image_size=(spec.width, spec.height),
            )
            if multi:
                virtual_name = f"{stem.with_suffix('').as_posix()}{spec.suffix}{stem.suffix}"
                image_entries.append(ColmapImageEntry(
                    image_id=rec["image_id"],
                    image_name=virtual_name,
                    camera=camera,
                    source_name=rec["name"],
                    source_group=synchronized.get(rec["name"], rec["name"]),
                    remap=spec.remap,
                ))
            else:
                # Reconstructed panoramic rig views share one logical frame suffix across pano_camera*/.
                rig_group = rec["name"].partition("/")[2] if pano_rig else None
                image_entries.append(ColmapImageEntry(
                    image_id=rec["image_id"],
                    image_name=rec["name"],
                    camera=camera,
                    source_group=synchronized.get(rec["name"], rig_group),
                    remap=spec.remap,
                ))

    camera_models = tuple(sorted({cams[cid].model_name for cid in used_cam_ids}))
    non_pinhole = [m for m in camera_models if m not in ("SIMPLE_PINHOLE", "PINHOLE")]
    if non_pinhole:
        detail = f" -> {len(image_entries)} virtual pinhole views ({pano_config.layout})" if "EQUIRECTANGULAR" in non_pinhole else " (undistorted on load)"
        print(f"[colmap] ingested camera models: {', '.join(camera_models)}{detail}")

    size_counts: dict[tuple[int, int], int] = {}
    for entry in image_entries:
        size_counts[entry.camera.image_size] = size_counts.get(entry.camera.image_size, 0) + 1
    if len(size_counts) > 1:
        max_w = max(w for w, _ in size_counts)
        max_h = max(h for _, h in size_counts)
        spread = ", ".join(
            f"{w}x{h}x{n}" for (w, h), n in sorted(size_counts.items(), key=lambda kv: -kv[1])[:6]
        )
        tail = f", +{len(size_counts) - 6} more" if len(size_counts) > 6 else ""
        print(f"[colmap] {len(size_counts)} per-view resolutions ({spread}{tail}); "
              f"each camera trains at its native resolution inside a {max_w}x{max_h} canvas.")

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
        camera_models=camera_models,
    )


def load_colmap_image(entry: ColmapImageEntry, image_dir: Path, width: int, height: int,
               load_alpha: bool = False) -> np.ndarray:
    """Read an ingested view as float32 sRGB in ``[0, 1]`` at ``(width, height)``.

    Applies the view's lens undistortion or equirectangular projection remap when present.
    Returns ``(H, W, 4)`` when ``load_alpha`` and the image has alpha, else ``(H, W, 3)``.
    EXIF orientation is ignored so pixels stay aligned with COLMAP intrinsics.
    """
    disk_name = getattr(entry, "source_name", None) or entry.image_name
    remap = getattr(entry, "remap", None)
    masked = remap is not None and remap.valid_mask is not None
    array = read_image_float32(image_dir / disk_name, load_alpha=load_alpha or masked)
    if remap is not None:
        array = remap.apply(array)
    if (array.shape[1], array.shape[0]) != (width, height):
        array = resize_image_float32(array, width, height)
    return np.ascontiguousarray(array)