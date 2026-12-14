# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""360-degree equirectangular panorama ingestion and virtual pinhole rig generation.

Follows COLMAP's spherical convention (``src/colmap/sensor/models/spherical.h``):
camera frame is ``+X`` right, ``+Y`` down, ``+Z`` forward; azimuth ``theta`` is
measured from ``+Z`` toward ``+X`` and elevation ``phi`` from the equator toward
``-Y`` (up).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from trainer.data.image_io import iter_image_files, probe_image_size, read_image_float32
from trainer.data.parallel import default_workers_numbers, map_ordered


class PanoramaLayout(StrEnum):
    """Virtual pinhole camera arrangement projected from a 360-degree panorama."""

    CUBEMAP = "cubemap"        # 6 faces (4 horizon + zenith + nadir): full 4*pi sphere
    NO_NADIR = "no_nadir"      # 5 faces (4 horizon + zenith): drops tripod/operator nadir
    HORIZON = "horizon"        # 4 faces around the equator
    RINGS = "rings"            # 12 overlapping faces (-35, 0, +35 deg): ideal for SfM


@dataclass(frozen=True)
class PanoramaConfig:
    layout: PanoramaLayout = PanoramaLayout.CUBEMAP
    fov_deg: float = 90.0

    def __post_init__(self) -> None:
        if not (20.0 <= self.fov_deg <= 135.0):
            raise ValueError(f"panorama virtual FOV must be in [20, 135] degrees, got {self.fov_deg}")


@dataclass(frozen=True)
class VirtualViewSpec:
    """One virtual pinhole camera sharing the optical center of its source panorama."""

    name: str
    cam_from_pano_R: np.ndarray  # (3, 3) float64, rotates rays from panorama -> virtual camera
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


def _rotation_x(radians: float) -> np.ndarray:
    c, s = float(np.cos(radians)), float(np.sin(radians))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rotation_y(radians: float) -> np.ndarray:
    c, s = float(np.cos(radians)), float(np.sin(radians))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _cam_from_pano_rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Rotation taking panorama-frame vectors into a virtual camera looking at ``(yaw, pitch)``.

    ``yaw_deg`` rotates right around ``+Y`` (down); ``pitch_deg`` pitches upward toward ``-Y``.
    Matches ``colmap/python/pycolmap/panorama.py::get_virtual_rotations``.
    """
    return _rotation_x(np.deg2rad(-pitch_deg)) @ _rotation_y(np.deg2rad(-yaw_deg))


def rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to unit quaternion ``(qw, qx, qy, qz)``."""
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def is_equirectangular_aspect(width: int, height: int, *, min_width: int = 512) -> bool:
    """True when ``(width, height)`` matches the 2:1 full-sphere equirectangular proportion."""
    return width >= min_width and height > 0 and abs((width / height) - 2.0) <= 0.02


def _has_gpano_equirect_xmp(path: Path) -> bool:
    """Quick header scan for Google Photo Sphere ``GPano:ProjectionType="equirectangular"``."""
    try:
        with path.open("rb") as f:
            head = f.read(65536)
    except OSError:
        return False
    lower = head.lower()
    return b"gpano" in lower and b"equirectangular" in lower


def detect_panorama_folder(
    images_dir: Path,
    *,
    sample_limit: int = 8,
    exclude: Iterable[Path] = (),
) -> bool:
    """Return True when the folder's images look like 360-degree equirectangular panoramas."""
    files = iter_image_files(images_dir, exclude=exclude)
    if not files:
        return False
    indices = np.linspace(0, len(files) - 1, min(len(files), sample_limit), dtype=int)
    sampled = [files[int(i)] for i in indices]
    sizes = [probe_image_size(p) for p in sampled]
    valid = [s for s in sizes if s is not None]
    if not valid:
        return False
    if any(_has_gpano_equirect_xmp(p) for p in sampled[:3]):
        return True
    return all(is_equirectangular_aspect(w, h) for w, h in valid)


def _layout_orientations(layout: PanoramaLayout) -> list[tuple[str, float, float]]:
    """Return ``(name, yaw_deg, pitch_deg)`` entries for the chosen layout."""
    if layout == PanoramaLayout.CUBEMAP:
        return [
            ("front", 0.0, 0.0),
            ("right", 90.0, 0.0),
            ("back", 180.0, 0.0),
            ("left", 270.0, 0.0),
            ("up", 0.0, 90.0),
            ("down", 0.0, -90.0),
        ]
    if layout == PanoramaLayout.NO_NADIR:
        return [
            ("front", 0.0, 0.0),
            ("right", 90.0, 0.0),
            ("back", 180.0, 0.0),
            ("left", 270.0, 0.0),
            ("up", 0.0, 90.0),
        ]
    if layout == PanoramaLayout.HORIZON:
        return [
            ("front", 0.0, 0.0),
            ("right", 90.0, 0.0),
            ("back", 180.0, 0.0),
            ("left", 270.0, 0.0),
        ]
    if layout == PanoramaLayout.RINGS:
        # Matches COLMAP's PERSPECTIVE_OVERLAPPING rig: 4 yaws x 3 pitch rings (-35, 0, +35).
        orientations: list[tuple[str, float, float]] = []
        idx = 0
        for pitch_deg in (-35.0, 0.0, 35.0):
            yaw_offset = 45.0 if pitch_deg > 0.0 else 0.0
            for step in range(4):
                yaw_deg = step * 90.0 + yaw_offset
                orientations.append((f"cam{idx:02d}", yaw_deg, pitch_deg))
                idx += 1
        return orientations
    raise ValueError(f"unsupported panorama layout: {layout}")


def virtual_views_for_panorama(
    pano_width: int,
    pano_height: int,
    config: PanoramaConfig = PanoramaConfig(),
    *,
    face_size: tuple[int, int] | None = None,
) -> list[VirtualViewSpec]:
    """Create the virtual pinhole views for an equirectangular panorama of ``(pano_width, pano_height)``."""
    if pano_width <= 0 or pano_height <= 0:
        raise ValueError(f"invalid panorama dimensions: {pano_width}x{pano_height}")
    if face_size is not None:
        w, h = int(face_size[0]), int(face_size[1])
    else:
        # Match equatorial pixel density of the source panorama.
        w = max(16, int(round(pano_width * config.fov_deg / 360.0)))
        h = max(16, int(round(pano_height * config.fov_deg / 180.0)))
    fx = w / (2.0 * float(np.tan(np.deg2rad(config.fov_deg) * 0.5)))
    fy = h / (2.0 * float(np.tan(np.deg2rad(config.fov_deg) * 0.5)))
    cx = 0.5 * w
    cy = 0.5 * h
    return [
        VirtualViewSpec(
            name=name,
            cam_from_pano_R=_cam_from_pano_rotation(yaw_deg, pitch_deg),
            width=w,
            height=h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )
        for name, yaw_deg, pitch_deg in _layout_orientations(config.layout)
    ]


def spherical_uv_from_rays(
    pano_width: int,
    pano_height: int,
    rays_in_pano: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project panorama-frame rays ``(..., 3)`` to COLMAP equirectangular pixel coordinates.

    Returns ``(x_colmap, y_colmap)`` with pixel centers at ``(i + 0.5, j + 0.5)``.
    """
    rx = rays_in_pano[..., 0]
    ry = rays_in_pano[..., 1]
    rz = rays_in_pano[..., 2]
    horiz = np.hypot(rx, rz)
    theta = np.arctan2(rx, rz)             # (-pi, pi], +Z -> 0, +X -> +pi/2
    phi = np.arctan2(-ry, horiz)           # [-pi/2, pi/2], -Y (up) -> +pi/2
    u = 0.5 + theta / (2.0 * np.pi)
    v = 0.5 - phi / np.pi
    return u * float(pano_width), v * float(pano_height)


def virtual_camera_rays(view: VirtualViewSpec) -> np.ndarray:
    """Unit camera-frame rays ``(H, W, 3)`` for pixel centers of ``view``."""
    xs = (np.arange(view.width, dtype=np.float64) + 0.5 - view.cx) / view.fx
    ys = (np.arange(view.height, dtype=np.float64) + 0.5 - view.cy) / view.fy
    gx, gy = np.meshgrid(xs, ys)
    rays = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays


def build_equirectangular_remap_arrays(
    pano_size: tuple[int, int],
    view: VirtualViewSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Build float32 OpenCV remap grids ``(map_x, map_y)`` for ``view`` from a panorama.

    ``map_x`` is expressed in the 1-pixel horizontally padded panorama coordinates
    ``[0, W + 1]`` (see :func:`remap_equirectangular`) so the 360-degree seam wraps
    smoothly while poles clamp cleanly without top-to-bottom bleeding.
    """
    pano_w, pano_h = pano_size
    rays_cam = virtual_camera_rays(view)
    # Row vectors: r_pano = R^T @ r_cam = r_cam @ R.
    rays_pano = rays_cam @ view.cam_from_pano_R
    x_colmap, y_colmap = spherical_uv_from_rays(pano_w, pano_h, rays_pano)
    # COLMAP -> OpenCV pixel center shift (-0.5), then +1 for the 1-px horizontal wrap pad.
    map_x = (np.mod(x_colmap - 0.5, float(pano_w)) + 1.0).astype(np.float32)
    map_y = np.clip(y_colmap - 0.5, 0.0, float(pano_h - 1)).astype(np.float32)
    return np.ascontiguousarray(map_x), np.ascontiguousarray(map_y)


def remap_equirectangular(
    pano_image: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """Sample a virtual perspective view from ``pano_image`` with seamless horizontal wrap."""
    padded = np.concatenate([pano_image[:, -1:, ...], pano_image, pano_image[:, :1, ...]], axis=1)
    out = cv2.remap(padded, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(out)


def compute_voronoi_masks(views: Sequence[VirtualViewSpec]) -> list[np.ndarray]:
    """Per-view uint8 masks assigning each spherical direction to its nearest virtual camera.

    Avoids duplicate SIFT features in overlapping regions of a panoramic SfM rig.
    """
    centers = np.stack([v.cam_from_pano_R[2] for v in views], axis=0)  # +Z optical axis in pano frame
    masks: list[np.ndarray] = []
    for idx, view in enumerate(views):
        rays_pano = virtual_camera_rays(view) @ view.cam_from_pano_R
        dots = rays_pano @ centers.T
        owner = np.argmax(dots, axis=-1)
        masks.append(np.where(owner == idx, np.uint8(255), np.uint8(0)))
    return masks


def build_colmap_rig_config(
    views: Sequence[VirtualViewSpec],
    *,
    ref_idx: int = 0,
    prefix_template: str = "pano_camera{idx}/",
) -> list[dict]:
    """Build a COLMAP 4 ``rig_config.json`` payload for the virtual camera rig."""
    if not views:
        raise ValueError("rig requires at least one virtual view")
    ref_R = views[ref_idx].cam_from_pano_R
    cameras: list[dict] = []
    for idx, view in enumerate(views):
        entry: dict = {
            "image_prefix": prefix_template.format(idx=idx, name=view.name),
            "camera_model_name": "SIMPLE_PINHOLE",
            "camera_params": [float(view.fx), float(view.cx), float(view.cy)],
        }
        if idx == ref_idx:
            entry["ref_sensor"] = True
        else:
            # All virtual cameras share the panorama center -> zero translation.
            cam_from_ref = view.cam_from_pano_R @ ref_R.T
            entry["cam_from_rig_rotation"] = list(rotmat_to_quat_wxyz(cam_from_ref))
            entry["cam_from_rig_translation"] = [0.0, 0.0, 0.0]
        cameras.append(entry)
    return [{"cameras": cameras}]


def render_panorama_rig(
    pano_dir: Path,
    out_images_dir: Path,
    out_masks_dir: Path,
    *,
    config: PanoramaConfig = PanoramaConfig(layout=PanoramaLayout.RINGS, fov_deg=90.0),
    max_face_size: int | None = None,
    jpeg_quality: int = 95,
    exclude: Iterable[Path] = (),
    progress=lambda _msg: None,
) -> tuple[list[dict], list[VirtualViewSpec], int]:
    """Render a directory of 360-degree panoramas into a COLMAP rig of pinhole views and masks.

    Returns ``(rig_config_json, virtual_views, rendered_image_count)``.
    """
    pano_files = iter_image_files(pano_dir, exclude=exclude)
    if not pano_files:
        raise FileNotFoundError(f"no panorama images found in {pano_dir}")

    first_size = probe_image_size(pano_files[0])
    if first_size is None:
        raise OSError(f"failed to read panorama header: {pano_files[0]}")
    pano_w, pano_h = first_size

    face_size: tuple[int, int] | None = None
    if max_face_size is not None and max_face_size > 0:
        default_w = max(16, int(round(pano_w * config.fov_deg / 360.0)))
        default_h = max(16, int(round(pano_h * config.fov_deg / 180.0)))
        scale = min(1.0, float(max_face_size) / float(max(default_w, default_h)))
        face_size = (max(16, int(round(default_w * scale))), max(16, int(round(default_h * scale))))

    views = virtual_views_for_panorama(pano_w, pano_h, config, face_size=face_size)
    remaps = [build_equirectangular_remap_arrays((pano_w, pano_h), v) for v in views]
    masks = compute_voronoi_masks(views)
    rig_config = build_colmap_rig_config(views)

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(len(views)):
        (out_images_dir / f"pano_camera{idx}").mkdir(parents=True, exist_ok=True)
        (out_masks_dir / f"pano_camera{idx}").mkdir(parents=True, exist_ok=True)

    # Save shared per-camera masks once per view (or per image as COLMAP expects <image>.png).
    total = len(pano_files)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    def process_one(pair: tuple[int, Path]) -> int:
        index, path = pair
        rel = path.relative_to(pano_dir)
        # Flatten nested rel paths safely inside each camera folder while preserving uniqueness.
        stem_rel = rel.with_suffix(".jpg")
        img_f32 = read_image_float32(path, load_alpha=False)
        if (img_f32.shape[1], img_f32.shape[0]) != (pano_w, pano_h):
            img_f32 = cv2.resize(img_f32, (pano_w, pano_h), interpolation=cv2.INTER_AREA)
        img_bgr_u8 = np.clip(np.rint(img_f32[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
        written = 0
        for cam_idx, ((mx, my), mask) in enumerate(zip(remaps, masks)):
            rendered = remap_equirectangular(img_bgr_u8, mx, my)
            dst_img = out_images_dir / f"pano_camera{cam_idx}" / stem_rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", rendered, encode_params)
            if not ok:
                raise OSError(f"failed to encode virtual panorama view: {dst_img}")
            dst_img.write_bytes(buf.tobytes())

            dst_mask = out_masks_dir / f"pano_camera{cam_idx}" / (stem_rel.as_posix() + ".png")
            dst_mask.parent.mkdir(parents=True, exist_ok=True)
            ok_m, buf_m = cv2.imencode(".png", mask)
            if not ok_m:
                raise OSError(f"failed to encode virtual panorama mask: {dst_mask}")
            dst_mask.write_bytes(buf_m.tobytes())
            written += 1
        progress(f"[pano] rendered [{index + 1}/{total}] {rel.as_posix()}")
        return written

    workers = default_workers_numbers(total)
    counts = map_ordered(process_one, enumerate(pano_files), workers=workers)
    return rig_config, views, sum(counts)
