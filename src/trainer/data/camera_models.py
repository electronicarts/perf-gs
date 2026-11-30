# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP camera model registry and extensible camera-to-pinhole ingestion adapters.

Every COLMAP camera model (pinhole, radial/OpenCV perspective, equidistant/FOV/thin-prism
fisheye, and 360-degree equirectangular) is represented uniformly as a :class:`ColmapCameraModel`
and expanded into one or more pinhole :class:`IngestedViewSpec` views with optional pixel
remapping. Keeping the lens/projection abstraction here allows native non-pinhole Slang
camera models to bypass ingest-time remapping cleanly in the future.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from trainer.data.image_io import resize_image_float32
from trainer.data.panorama import (
    PanoramaConfig,
    build_equirectangular_remap_arrays,
    remap_equirectangular,
    virtual_views_for_panorama,
)


@dataclass(frozen=True)
class CameraModelSpec:
    model_id: int
    name: str
    num_params: int
    family: str  # "pinhole" | "perspective_distorted" | "fisheye" | "spherical" | "other"


# Official COLMAP 4.1+ CameraModelId table (src/colmap/sensor/models/base.h).
_CAMERA_MODEL_SPECS: tuple[CameraModelSpec, ...] = (
    CameraModelSpec(0, "SIMPLE_PINHOLE", 3, "pinhole"),
    CameraModelSpec(1, "PINHOLE", 4, "pinhole"),
    CameraModelSpec(2, "SIMPLE_RADIAL", 4, "perspective_distorted"),
    CameraModelSpec(3, "RADIAL", 5, "perspective_distorted"),
    CameraModelSpec(4, "OPENCV", 8, "perspective_distorted"),
    CameraModelSpec(5, "OPENCV_FISHEYE", 8, "fisheye"),
    CameraModelSpec(6, "FULL_OPENCV", 12, "perspective_distorted"),
    CameraModelSpec(7, "FOV", 5, "fisheye"),
    CameraModelSpec(8, "SIMPLE_RADIAL_FISHEYE", 4, "fisheye"),
    CameraModelSpec(9, "RADIAL_FISHEYE", 5, "fisheye"),
    CameraModelSpec(10, "THIN_PRISM_FISHEYE", 12, "fisheye"),
    CameraModelSpec(11, "RAD_TAN_THIN_PRISM_FISHEYE", 16, "other"),
    CameraModelSpec(12, "SIMPLE_DIVISION", 4, "other"),
    CameraModelSpec(13, "DIVISION", 5, "other"),
    CameraModelSpec(14, "SIMPLE_FISHEYE", 3, "fisheye"),
    CameraModelSpec(15, "FISHEYE", 4, "fisheye"),
    CameraModelSpec(16, "EUCM", 6, "other"),
    CameraModelSpec(17, "EQUIRECTANGULAR", 2, "spherical"),
    CameraModelSpec(18, "SKEWED_PINHOLE", 5, "other"),
)

CAMERA_MODELS_BY_ID: dict[int, CameraModelSpec] = {s.model_id: s for s in _CAMERA_MODEL_SPECS}
CAMERA_MODELS_BY_NAME: dict[str, CameraModelSpec] = {s.name: s for s in _CAMERA_MODEL_SPECS}

# Maximum virtual pinhole FOV (degrees) when rectifying wide-angle fisheye lenses.
_MAX_FISHEYE_RECTIFIED_FOV_DEG = 125.0


@dataclass(frozen=True)
class ColmapCameraModel:
    """Raw COLMAP camera record prior to ingestion adaptation."""

    camera_id: int
    model_id: int
    model_name: str
    width: int
    height: int
    params: tuple[float, ...]

    @property
    def is_pinhole(self) -> bool:
        return self.model_name in ("SIMPLE_PINHOLE", "PINHOLE")

    @property
    def is_spherical(self) -> bool:
        return self.model_name == "EQUIRECTANGULAR"


@dataclass(frozen=True)
class RemapTransform:
    """Reusable per-camera/face pixel remap from ``source_size`` into a pinhole view."""

    source_size: tuple[int, int]   # (src_w, src_h) expected by map_x / map_y
    map_x: np.ndarray              # (out_h, out_w) float32
    map_y: np.ndarray              # (out_h, out_w) float32
    wrap_horizontal: bool = False  # True for 360-degree equirectangular seam wrap

    @property
    def output_size(self) -> tuple[int, int]:
        return int(self.map_x.shape[1]), int(self.map_x.shape[0])

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply this remap to a float32 ``(H, W, C)`` image (resizing source first if needed)."""
        src_w, src_h = self.source_size
        if (image.shape[1], image.shape[0]) != (src_w, src_h):
            image = resize_image_float32(image, src_w, src_h)
        if self.wrap_horizontal:
            return remap_equirectangular(image, self.map_x, self.map_y)
        remapped = cv2.remap(
            image, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return np.ascontiguousarray(remapped)


@dataclass(frozen=True)
class IngestedViewSpec:
    """One pinhole training view derived from a COLMAP camera record."""

    suffix: str                      # "" for 1:1 models, e.g. "_front" for 360 panoramas
    cam_from_source_R: np.ndarray    # (3, 3) float64 rotation from source camera -> this view
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    remap: RemapTransform | None = None


_IDENTITY_R = np.eye(3, dtype=np.float64)


def _scaled_source_size(
    cam: ColmapCameraModel,
    downsample: int,
    forced_size: tuple[int | None, int | None],
    disk_size: tuple[int, int] | None,
) -> tuple[int, int]:
    """Resolve the working source resolution for a non-spherical camera."""
    req_w, req_h = forced_size
    if disk_size is not None:
        base_w, base_h = disk_size
    else:
        base_w = max(1, cam.width // downsample)
        base_h = max(1, cam.height // downsample)
    out_w = req_w if req_w is not None else base_w
    out_h = req_h if req_h is not None else base_h
    return int(out_w), int(out_h)


def _largest_inscribed_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return ``(x0, y0, w, h)`` of the largest all-True axis-aligned rectangle in ``mask``."""
    h, w = mask.shape
    if bool(mask.all()):
        return 0, 0, w, h
    if not bool(mask.any()):
        return 0, 0, 0, 0

    # Downsample coarse search for speed on multi-megapixel images, then verify at full res.
    step = max(1, max(w, h) // 256)
    if step > 1:
        # Block-AND ensures every pixel inside a coarse True cell is valid at full resolution.
        ch, cw = h // step, w // step
        if ch > 0 and cw > 0:
            coarse = mask[: ch * step, : cw * step].reshape(ch, step, cw, step).all(axis=(1, 3))
            cx, cy, c_w, c_h = _largest_inscribed_rectangle(coarse)
            if c_w > 0 and c_h > 0:
                return cx * step, cy * step, c_w * step, c_h * step

    heights = np.zeros(w + 1, dtype=np.int32)
    best_area = 0
    best_rect = (0, 0, 0, 0)
    for y in range(h):
        row = mask[y]
        heights[:w] = np.where(row, heights[:w] + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            cur = int(heights[x])
            while stack and heights[stack[-1]] > cur:
                rect_h = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                rect_w = x - left
                area = rect_w * rect_h
                if area > best_area:
                    best_area = area
                    best_rect = (left, y - rect_h + 1, rect_w, rect_h)
            stack.append(x)
    return best_rect


def _extract_focal_pp(model: ColmapCameraModel) -> tuple[float, float, float, float]:
    """Extract ``(fx, fy, cx, cy)`` for any perspective/fisheye COLMAP camera model."""
    p = model.params
    if model.model_name in (
        "SIMPLE_PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "SIMPLE_FISHEYE",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
    ):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


def _perspective_dist_coeffs(model: ColmapCameraModel) -> np.ndarray:
    """Return OpenCV distortion vector ``[k1, k2, p1, p2(, k3, k4, k5, k6)]``."""
    p = model.params
    if model.model_name == "SIMPLE_RADIAL":
        return np.array([p[3], 0.0, 0.0, 0.0], dtype=np.float64)
    if model.model_name == "RADIAL":
        return np.array([p[3], p[4], 0.0, 0.0], dtype=np.float64)
    if model.model_name == "OPENCV":
        return np.array(p[4:8], dtype=np.float64)
    if model.model_name == "FULL_OPENCV":
        return np.array(p[4:12], dtype=np.float64)
    raise ValueError(f"not a perspective distortion model: {model.model_name}")


def _project_fisheye_normalized(
    model_name: str,
    extra: tuple[float, ...],
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact COLMAP ``ImgFromCam`` normalized mapping for fisheye / FOV models.

    Input ``(u, v)`` are pinhole normalized coordinates ``(X/Z, Y/Z)`` with ``Z > 0``.
    Returns ``(xd, yd, valid)`` in normalized sensor coordinates before ``(fx, fy, cx, cy)``.
    """
    r = np.hypot(u, v)
    safe_r = np.where(r > 1e-12, r, 1.0)

    if model_name == "FOV":
        omega = float(extra[0])
        if abs(omega) < 1e-8:
            return u.copy(), v.copy(), np.ones_like(u, dtype=bool)
        half_tan = np.tan(0.5 * omega)
        rd = np.arctan(2.0 * r * half_tan) / omega
        scale = np.where(r > 1e-12, rd / safe_r, 1.0)
        return u * scale, v * scale, np.isfinite(scale)

    # Equidistant fisheye base: theta = atan(r), (uu, vv) = (u, v) * (theta / r).
    theta = np.arctan(r)
    fish_scale = np.where(r > 1e-12, theta / safe_r, 1.0)
    uu = u * fish_scale
    vv = v * fish_scale

    if model_name in ("SIMPLE_FISHEYE", "FISHEYE"):
        return uu, vv, np.ones_like(u, dtype=bool)

    if model_name in ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "OPENCV_FISHEYE"):
        k1 = float(extra[0]) if len(extra) >= 1 else 0.0
        k2 = float(extra[1]) if len(extra) >= 2 else 0.0
        k3 = float(extra[2]) if len(extra) >= 3 else 0.0
        k4 = float(extra[3]) if len(extra) >= 4 else 0.0
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        poly = 1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8
        # Guard against polynomial fold-back outside the calibrated lens circle:
        # d(theta * poly)/d(theta) = 1 + 3*k1*t^2 + 5*k2*t^4 + 7*k3*t^6 + 9*k4*t^8 > 0.
        deriv = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        valid = (poly > 0.0) & (deriv > 0.05)
        return uu * poly, vv * poly, valid

    if model_name == "THIN_PRISM_FISHEYE":
        k1, k2, p1, p2, k3, k4, sx1, sy1 = (float(x) for x in extra[:8])
        r2 = uu * uu + vv * vv
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        radial = k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8
        uv = uu * vv
        du = uu * radial + 2.0 * p1 * uv + p2 * (r2 + 2.0 * uu * uu) + sx1 * r2
        dv = vv * radial + 2.0 * p2 * uv + p1 * (r2 + 2.0 * vv * vv) + sy1 * r2
        deriv = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r6 + 9.0 * k4 * r8
        valid = (1.0 + radial > 0.0) & (deriv > 0.05)
        return uu + du, vv + dv, valid

    raise ValueError(f"unsupported fisheye camera model: {model_name}")


class CameraIngestionAdapter(ABC):
    """Converts one :class:`ColmapCameraModel` into pinhole :class:`IngestedViewSpec` views."""

    @abstractmethod
    def expand(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int,
        forced_size: tuple[int | None, int | None],
        disk_size: tuple[int, int] | None,
        pano_config: PanoramaConfig,
    ) -> list[IngestedViewSpec]:
        """Return one or more pinhole views representing ``model``."""


class PinholeAdapter(CameraIngestionAdapter):
    """Identity adapter for distortion-free ``SIMPLE_PINHOLE`` and ``PINHOLE`` models."""

    def expand(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int,
        forced_size: tuple[int | None, int | None],
        disk_size: tuple[int, int] | None,
        pano_config: PanoramaConfig,
    ) -> list[IngestedViewSpec]:
        del pano_config
        out_w, out_h = _scaled_source_size(model, downsample, forced_size, disk_size)
        fx, fy, cx, cy = _extract_focal_pp(model)
        sx = out_w / model.width
        sy = out_h / model.height
        return [
            IngestedViewSpec(
                suffix="",
                cam_from_source_R=_IDENTITY_R,
                width=out_w,
                height=out_h,
                fx=fx * sx,
                fy=fy * sy,
                cx=cx * sx,
                cy=cy * sy,
                remap=None,
            )
        ]


class PerspectiveDistortionAdapter(CameraIngestionAdapter):
    """Undistorts ``SIMPLE_RADIAL``, ``RADIAL``, ``OPENCV``, and ``FULL_OPENCV`` to pinhole."""

    def expand(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int,
        forced_size: tuple[int | None, int | None],
        disk_size: tuple[int, int] | None,
        pano_config: PanoramaConfig,
    ) -> list[IngestedViewSpec]:
        del pano_config
        dist = _perspective_dist_coeffs(model)
        if float(np.max(np.abs(dist))) < 1e-12:
            return PinholeAdapter().expand(
                model,
                downsample=downsample,
                forced_size=forced_size,
                disk_size=disk_size,
                pano_config=PanoramaConfig(),
            )

        # Source resolution (before ROI crop) follows downsample or disk images_N size.
        src_w, src_h = _scaled_source_size(model, downsample, (None, None), disk_size)
        fx, fy, cx, cy = _extract_focal_pp(model)
        sx = src_w / model.width
        sy = src_h / model.height
        # OpenCV pixel centers are at integers; COLMAP pixel centers are at half-integers.
        K_cv = np.array(
            [[fx * sx, 0.0, cx * sx - 0.5], [0.0, fy * sy, cy * sy - 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        K_new, roi = cv2.getOptimalNewCameraMatrix(K_cv, dist, (src_w, src_h), alpha=0.0)
        rx, ry, rw, rh = (int(v) for v in roi)
        if rw < 8 or rh < 8 or not np.isfinite(K_new).all():
            K_new = K_cv.copy()
            rx, ry, rw, rh = 0, 0, src_w, src_h

        map_x, map_y = cv2.initUndistortRectifyMap(
            K_cv, dist, None, K_new, (src_w, src_h), cv2.CV_32FC1
        )
        map_x = map_x[ry : ry + rh, rx : rx + rw]
        map_y = map_y[ry : ry + rh, rx : rx + rw]

        # Guard against edge-pixel overshoot from OpenCV's boundary approximation.
        valid = (
            np.isfinite(map_x)
            & np.isfinite(map_y)
            & (map_x >= 0.0)
            & (map_x <= float(src_w - 1))
            & (map_y >= 0.0)
            & (map_y <= float(src_h - 1))
        )
        if not bool(valid.all()):
            ix, iy, iw, ih = _largest_inscribed_rectangle(valid)
            if iw >= 8 and ih >= 8:
                map_x = map_x[iy : iy + ih, ix : ix + iw]
                map_y = map_y[iy : iy + ih, ix : ix + iw]
                rx += ix
                ry += iy
                rw, rh = iw, ih

        fx_new = float(K_new[0, 0])
        fy_new = float(K_new[1, 1])
        cx_new = float(K_new[0, 2] - rx + 0.5)
        cy_new = float(K_new[1, 2] - ry + 0.5)

        # If caller forced explicit --width/--height, compose a single remap to that size.
        req_w, req_h = forced_size
        if req_w is not None or req_h is not None:
            out_w = int(req_w) if req_w is not None else rw
            out_h = int(req_h) if req_h is not None else rh
            if (out_w, out_h) != (rw, rh):
                scale_x = out_w / rw
                scale_y = out_h / rh
                fx_new *= scale_x
                fy_new *= scale_y
                cx_new *= scale_x
                cy_new *= scale_y
                K_final = np.array(
                    [[fx_new, 0.0, cx_new - 0.5], [0.0, fy_new, cy_new - 0.5], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                map_x, map_y = cv2.initUndistortRectifyMap(
                    K_cv, dist, None, K_final, (out_w, out_h), cv2.CV_32FC1
                )
                rw, rh = out_w, out_h

        remap = RemapTransform(
            source_size=(src_w, src_h),
            map_x=np.ascontiguousarray(map_x, dtype=np.float32),
            map_y=np.ascontiguousarray(map_y, dtype=np.float32),
            wrap_horizontal=False,
        )
        return [
            IngestedViewSpec(
                suffix="",
                cam_from_source_R=_IDENTITY_R,
                width=rw,
                height=rh,
                fx=fx_new,
                fy=fy_new,
                cx=cx_new,
                cy=cy_new,
                remap=remap,
            )
        ]


class FisheyeDistortionAdapter(CameraIngestionAdapter):
    """Undistorts COLMAP fisheye and FOV cameras into valid black-border-free pinhole views."""

    def expand(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int,
        forced_size: tuple[int | None, int | None],
        disk_size: tuple[int, int] | None,
        pano_config: PanoramaConfig,
    ) -> list[IngestedViewSpec]:
        del pano_config
        src_w, src_h = _scaled_source_size(model, downsample, (None, None), disk_size)
        fx, fy, cx, cy = _extract_focal_pp(model)
        sx = src_w / model.width
        sy = src_h / model.height
        fx_s, fy_s, cx_s, cy_s = fx * sx, fy * sy, cx * sx, cy * sy

        # Clamp virtual pinhole FOV so wide >160-deg fisheyes stay geometrically well-conditioned.
        max_half_tan = float(np.tan(np.deg2rad(_MAX_FISHEYE_RECTIFIED_FOV_DEG) * 0.5))
        fx_pin = max(fx_s, (0.5 * src_w) / max_half_tan)
        fy_pin = max(fy_s, (0.5 * src_h) / max_half_tan)
        cx_pin = 0.5 * src_w
        cy_pin = 0.5 * src_h

        extra_start = 3 if model.model_name in (
            "SIMPLE_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"
        ) else 4
        extra = model.params[extra_start:]

        xs = (np.arange(src_w, dtype=np.float64) + 0.5 - cx_pin) / fx_pin
        ys = (np.arange(src_h, dtype=np.float64) + 0.5 - cy_pin) / fy_pin
        u, v = np.meshgrid(xs, ys)
        xd, yd, mono_valid = _project_fisheye_normalized(model.model_name, extra, u, v)
        # COLMAP pixel coord -> OpenCV remap coord (-0.5).
        map_x = (fx_s * xd + cx_s - 0.5).astype(np.float32)
        map_y = (fy_s * yd + cy_s - 0.5).astype(np.float32)

        valid = (
            mono_valid
            & np.isfinite(map_x)
            & np.isfinite(map_y)
            & (map_x >= 0.0)
            & (map_x <= float(src_w - 1))
            & (map_y >= 0.0)
            & (map_y <= float(src_h - 1))
        )
        rx, ry, rw, rh = _largest_inscribed_rectangle(valid)
        if rw < 8 or rh < 8:
            rx, ry, rw, rh = 0, 0, src_w, src_h
        map_x = map_x[ry : ry + rh, rx : rx + rw]
        map_y = map_y[ry : ry + rh, rx : rx + rw]
        cx_new = cx_pin - rx
        cy_new = cy_pin - ry

        req_w, req_h = forced_size
        if req_w is not None or req_h is not None:
            out_w = int(req_w) if req_w is not None else rw
            out_h = int(req_h) if req_h is not None else rh
            if (out_w, out_h) != (rw, rh):
                scale_x = out_w / rw
                scale_y = out_h / rh
                fx_pin *= scale_x
                fy_pin *= scale_y
                cx_new *= scale_x
                cy_new *= scale_y
                xs_f = (np.arange(out_w, dtype=np.float64) + 0.5 - cx_new) / fx_pin
                ys_f = (np.arange(out_h, dtype=np.float64) + 0.5 - cy_new) / fy_pin
                uf, vf = np.meshgrid(xs_f, ys_f)
                xdf, ydf, _ = _project_fisheye_normalized(model.model_name, extra, uf, vf)
                map_x = (fx_s * xdf + cx_s - 0.5).astype(np.float32)
                map_y = (fy_s * ydf + cy_s - 0.5).astype(np.float32)
                rw, rh = out_w, out_h

        remap = RemapTransform(
            source_size=(src_w, src_h),
            map_x=np.ascontiguousarray(map_x, dtype=np.float32),
            map_y=np.ascontiguousarray(map_y, dtype=np.float32),
            wrap_horizontal=False,
        )
        return [
            IngestedViewSpec(
                suffix="",
                cam_from_source_R=_IDENTITY_R,
                width=rw,
                height=rh,
                fx=fx_pin,
                fy=fy_pin,
                cx=cx_new,
                cy=cy_new,
                remap=remap,
            )
        ]


class EquirectangularAdapter(CameraIngestionAdapter):
    """Projects a 360-degree ``EQUIRECTANGULAR`` panorama into virtual pinhole views."""

    def expand(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int,
        forced_size: tuple[int | None, int | None],
        disk_size: tuple[int, int] | None,
        pano_config: PanoramaConfig,
    ) -> list[IngestedViewSpec]:
        if disk_size is not None:
            pano_w, pano_h = disk_size
        else:
            pano_w = max(32, model.width // downsample)
            pano_h = max(16, model.height // downsample)

        req_w, req_h = forced_size
        face_size: tuple[int, int] | None = None
        if req_w is not None or req_h is not None:
            default_w = max(16, int(round(pano_w * pano_config.fov_deg / 360.0)))
            default_h = max(16, int(round(pano_h * pano_config.fov_deg / 180.0)))
            face_size = (
                int(req_w) if req_w is not None else default_w,
                int(req_h) if req_h is not None else default_h,
            )

        views = virtual_views_for_panorama(pano_w, pano_h, pano_config, face_size=face_size)
        specs: list[IngestedViewSpec] = []
        for view in views:
            map_x, map_y = build_equirectangular_remap_arrays((pano_w, pano_h), view)
            remap = RemapTransform(
                source_size=(pano_w, pano_h),
                map_x=map_x,
                map_y=map_y,
                wrap_horizontal=True,
            )
            specs.append(
                IngestedViewSpec(
                    suffix=f"_{view.name}",
                    cam_from_source_R=view.cam_from_pano_R,
                    width=view.width,
                    height=view.height,
                    fx=view.fx,
                    fy=view.fy,
                    cx=view.cx,
                    cy=view.cy,
                    remap=remap,
                )
            )
        return specs


class CameraAdapterRegistry:
    """Dispatches a COLMAP camera model family to its ingestion adapter."""

    def __init__(self) -> None:
        self._by_family: dict[str, CameraIngestionAdapter] = {
            "pinhole": PinholeAdapter(),
            "perspective_distorted": PerspectiveDistortionAdapter(),
            "fisheye": FisheyeDistortionAdapter(),
            "spherical": EquirectangularAdapter(),
        }

    def register(self, family: str, adapter: CameraIngestionAdapter) -> None:
        self._by_family[family] = adapter

    def adapter_for(self, model: ColmapCameraModel) -> CameraIngestionAdapter:
        spec = CAMERA_MODELS_BY_NAME.get(model.model_name)
        if spec is None or spec.family not in self._by_family:
            supported = ", ".join(
                s.name for s in _CAMERA_MODEL_SPECS if s.family in self._by_family
            )
            raise ValueError(
                f"unsupported COLMAP camera model {model.model_name!r} "
                f"(supported: {supported})"
            )
        return self._by_family[spec.family]

    def expand_camera(
        self,
        model: ColmapCameraModel,
        *,
        downsample: int = 1,
        forced_size: tuple[int | None, int | None] = (None, None),
        disk_size: tuple[int, int] | None = None,
        pano_config: PanoramaConfig = PanoramaConfig(),
    ) -> list[IngestedViewSpec]:
        return self.adapter_for(model).expand(
            model,
            downsample=downsample,
            forced_size=forced_size,
            disk_size=disk_size,
            pano_config=pano_config,
        )


DEFAULT_CAMERA_ADAPTERS = CameraAdapterRegistry()
