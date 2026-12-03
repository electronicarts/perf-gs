# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Analytical ray-traced synthetic 3D scene with exact Ground-Truth RGB, view-space
depth, and camera-space surface normals for verifying depth & normal supervision."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trainer.common.geometry_math import camera_intrinsics
from trainer.data.colmap import _srgb_colors_to_sh0
from trainer.data.dataset import Camera, simple_camera


@dataclass(frozen=True)
class SyntheticView:
    name: str
    camera: Camera
    rgb: np.ndarray          # (H, W, 3) float32 sRGB in [0, 1]
    depth: np.ndarray        # (H, W) float32 view-space z (> 0 where valid, 0 on background)
    normal_cam: np.ndarray   # (H, W, 3) float32 camera-space outward unit normal
    valid_mask: np.ndarray   # (H, W) bool


@dataclass(frozen=True)
class GeometryMetrics:
    rgb_psnr: float
    depth_l1: float
    depth_rmse: float
    normal_mean_deg: float
    normal_median_deg: float


@dataclass(frozen=True)
class _Sphere:
    center: tuple[float, float, float]
    radius: float
    albedo: tuple[float, float, float]


@dataclass(frozen=True)
class _Plane:
    point: tuple[float, float, float]
    normal: tuple[float, float, float]   # world outward normal
    albedo: tuple[float, float, float]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


DEFAULT_SPHERES: tuple[_Sphere, ...] = (
    _Sphere(center=(-0.32, -0.10, 2.75), radius=0.42, albedo=(0.82, 0.36, 0.30)),
    _Sphere(center=(0.36, 0.08, 2.95), radius=0.36, albedo=(0.30, 0.68, 0.78)),
)

DEFAULT_PLANES: tuple[_Plane, ...] = (
    # Smooth low-texture back wall (slanted in X and Y so normal supervision has a non-trivial target)
    _Plane(
        point=(0.0, 0.0, 3.55),
        normal=(0.18, 0.12, -0.9762),
        albedo=(0.74, 0.73, 0.70),
        bounds_min=(-2.5, -2.5, 1.5),
        bounds_max=(2.5, 2.5, 5.0),
    ),
    # Angled floor plane
    _Plane(
        point=(0.0, -0.56, 2.90),
        normal=(0.0, 0.9487, -0.3162),
        albedo=(0.58, 0.64, 0.52),
        bounds_min=(-2.5, -1.5, 1.4),
        bounds_max=(2.5, 0.5, 4.5),
    ),
)


def raytrace_synthetic_view(
    camera: Camera,
    *,
    name: str = "view",
    spheres: tuple[_Sphere, ...] = DEFAULT_SPHERES,
    planes: tuple[_Plane, ...] = DEFAULT_PLANES,
) -> SyntheticView:
    """Analytically ray-trace spheres + bounded planes for ``camera``."""
    w, h = camera.image_size
    fx, fy, cx, cy = camera_intrinsics(camera.proj_matrix, w, h)

    R = camera.view_matrix[:3, :3].astype(np.float64)
    t = camera.view_matrix[:3, 3].astype(np.float64)
    eye = -(R.T @ t)

    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float64) + 0.5,
        np.arange(w, dtype=np.float64) + 0.5,
        indexing="ij",
    )
    rays_cam = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1)
    rays_cam_len = np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    dirs_cam = rays_cam / rays_cam_len
    dirs_world = dirs_cam @ R  # row-vector: d_cam @ R == (R.T @ d_cam^T)^T

    best_t = np.full((h, w), np.inf, dtype=np.float64)
    best_n_world = np.zeros((h, w, 3), dtype=np.float64)
    best_albedo = np.full((h, w, 3), 0.08, dtype=np.float64)

    for sp in spheres:
        c = np.asarray(sp.center, dtype=np.float64)
        oc = eye - c
        b = np.sum(dirs_world * oc, axis=-1)
        c_term = float(np.dot(oc, oc) - sp.radius * sp.radius)
        disc = b * b - c_term
        hit = disc > 0.0
        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        t0 = -b - sqrt_d
        t1 = -b + sqrt_d
        t_cand = np.where(t0 > 1e-4, t0, t1)
        closer = hit & (t_cand > 1e-4) & (t_cand < best_t)
        if np.any(closer):
            best_t = np.where(closer, t_cand, best_t)
            p_hit = eye + best_t[..., None] * dirs_world
            n_w = (p_hit - c) / sp.radius
            best_n_world = np.where(closer[..., None], n_w, best_n_world)
            best_albedo = np.where(closer[..., None], np.asarray(sp.albedo, dtype=np.float64), best_albedo)

    for pl in planes:
        p0 = np.asarray(pl.point, dtype=np.float64)
        n_w = np.asarray(pl.normal, dtype=np.float64)
        n_w = n_w / np.linalg.norm(n_w)
        denom = np.sum(dirs_world * n_w, axis=-1)
        valid_denom = np.abs(denom) > 1e-7
        t_cand = np.sum((p0 - eye) * n_w) / np.where(valid_denom, denom, -1.0)
        p_hit = eye + t_cand[..., None] * dirs_world
        bmin = np.asarray(pl.bounds_min, dtype=np.float64)
        bmax = np.asarray(pl.bounds_max, dtype=np.float64)
        in_bounds = np.all((p_hit >= bmin) & (p_hit <= bmax), axis=-1)
        closer = valid_denom & (t_cand > 1e-4) & in_bounds & (t_cand < best_t)
        if np.any(closer):
            orient = np.where(denom < 0.0, 1.0, -1.0)[..., None]
            best_t = np.where(closer, t_cand, best_t)
            best_n_world = np.where(closer[..., None], n_w * orient, best_n_world)
            best_albedo = np.where(closer[..., None], np.asarray(pl.albedo, dtype=np.float64), best_albedo)

    valid = np.isfinite(best_t)
    p_world = eye + np.where(valid, best_t, 0.0)[..., None] * dirs_world
    p_cam = p_world @ R.T + t
    depth = np.where(valid, p_cam[..., 2], 0.0).astype(np.float32)

    n_cam = (best_n_world @ R.T).astype(np.float32)
    n_len = np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-12)
    n_cam = np.where(valid[..., None], n_cam / n_len, 0.0).astype(np.float32)

    # Smooth diffuse + soft fill shading (intentionally low-texture so RGB alone has depth ambiguity).
    light_dir = np.array([-0.35, 0.55, -0.757], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(np.sum(best_n_world * light_dir, axis=-1, keepdims=True), 0.0, 1.0)
    # Subtle low-amplitude spatial variation so photometric optimization has weak cues, not zero cues.
    subtle = 0.025 * np.sin(3.5 * p_world[..., 0:1]) * np.cos(3.5 * p_world[..., 1:2])
    rgb = np.clip((best_albedo + subtle) * (0.38 + 0.62 * ndotl), 0.0, 1.0)
    rgb = np.where(valid[..., None], rgb, 0.08).astype(np.float32)

    return SyntheticView(
        name=name,
        camera=camera,
        rgb=rgb,
        depth=depth,
        normal_cam=n_cam,
        valid_mask=valid,
    )


def build_synthetic_geometry_dataset(
    *,
    width: int = 64,
    height: int = 64,
    n_train: int = 6,
    n_test: int = 2,
    n_init_points: int = 160,
    init_Depth_noise: float = 0.28,
    seed: int = 7,
) -> tuple[list[SyntheticView], list[SyntheticView], dict[str, np.ndarray], float]:
    """Create train/test ray-traced views plus noisy initial Gaussian seeds.

    Cameras sit on a small frontal baseline where smooth walls & spheres suffer
    depth ambiguity under photometric loss alone, making geometry supervision decisive.
    """
    rng = np.random.default_rng(seed)
    train_views: list[SyntheticView] = []
    for i in range(n_train):
        angle = 2.0 * np.pi * i / max(n_train, 1)
        eye = (0.22 * float(np.cos(angle)), 0.16 * float(np.sin(angle)), 0.0)
        cam = simple_camera(
            width=width, height=height, eye=eye,
            target=(0.0, -0.05, 2.95), up=(0.0, 1.0, 0.0), fovy_degrees=52.0,
        )
        train_views.append(raytrace_synthetic_view(cam, name=f"train_{i:02d}.png"))

    test_views: list[SyntheticView] = []
    for i in range(n_test):
        angle = 2.0 * np.pi * (i + 0.5) / max(n_test, 1)
        eye = (0.14 * float(np.cos(angle)), -0.12 * float(np.sin(angle)), 0.05)
        cam = simple_camera(
            width=width, height=height, eye=eye,
            target=(0.0, -0.05, 2.95), up=(0.0, 1.0, 0.0), fovy_degrees=52.0,
        )
        test_views.append(raytrace_synthetic_view(cam, name=f"test_{i:02d}.png"))

    # Sample initial points by unprojecting random pixels of train_views[0] with noisy depths.
    ref = train_views[0]
    valid_yx = np.argwhere(ref.valid_mask)
    chosen = valid_yx[rng.choice(len(valid_yx), size=min(n_init_points, len(valid_yx)), replace=False)]
    fx, fy, cx, cy = camera_intrinsics(ref.camera.proj_matrix, width, height)
    R = ref.camera.view_matrix[:3, :3].astype(np.float64)
    t = ref.camera.view_matrix[:3, 3].astype(np.float64)

    ys = chosen[:, 0].astype(np.float64) + 0.5
    xs = chosen[:, 1].astype(np.float64) + 0.5
    true_z = ref.depth[chosen[:, 0], chosen[:, 1]].astype(np.float64)
    noisy_z = np.clip(true_z + rng.normal(0.0, init_Depth_noise, size=len(true_z)), 0.8, 6.0)
    p_cam = np.stack([(xs - cx) / fx * noisy_z, (ys - cy) / fy * noisy_z, noisy_z], axis=-1)
    means = ((p_cam - t) @ R).astype(np.float32)

    colors = ref.rgb[chosen[:, 0], chosen[:, 1]].astype(np.float32)
    count = len(means)
    init_state = {
        "means": means,
        "log_scales": np.full((count, 3), np.log(0.14), dtype=np.float32),
        "rot_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (count, 1)),
        "opacities": np.full(count, 0.45, dtype=np.float32),
        "color_logits": _srgb_colors_to_sh0(colors),
    }
    scene_extent = 2.0
    return train_views, test_views, init_state, scene_extent


def evaluate_geometry_reconstruction(
    *,
    rendered_rgb: np.ndarray,
    rendered_depth: np.ndarray,
    rendered_alpha: np.ndarray,
    rendered_normal_cam: np.ndarray,
    gt: SyntheticView,
    erode_border: int = 3,
) -> GeometryMetrics:
    """Compare rendered RGB, expected depth, and camera-space normals against analytical GT."""
    rgb_err = np.mean((np.clip(rendered_rgb[..., :3], 0.0, 1.0) - gt.rgb) ** 2)
    rgb_psnr = float(-10.0 * np.log10(max(float(rgb_err), 1e-10)))

    h, w = gt.depth.shape
    interior = np.zeros((h, w), dtype=bool)
    if h > 2 * erode_border and w > 2 * erode_border:
        interior[erode_border : h - erode_border, erode_border : w - erode_border] = True
    mask = gt.valid_mask & interior & (rendered_alpha > 0.1)
    if not np.any(mask):
        mask = gt.valid_mask

    # Uncovered valid GT pixels receive a penalty against z=0 so missing surfaces cannot game metrics.
    pred_d = np.where(rendered_alpha > 0.05, rendered_depth, 0.0)
    diff_d = np.abs(pred_d[gt.valid_mask & interior] - gt.depth[gt.valid_mask & interior])
    depth_l1 = float(np.mean(diff_d))
    depth_rmse = float(np.sqrt(np.mean(diff_d * diff_d)))

    n_pred = rendered_normal_cam[mask]
    n_gt = gt.normal_cam[mask]
    n_pred_len = np.linalg.norm(n_pred, axis=-1, keepdims=True)
    valid_n = (n_pred_len[..., 0] > 1e-4) & (np.linalg.norm(n_gt, axis=-1) > 1e-4)
    if np.any(valid_n):
        dots = np.sum((n_pred[valid_n] / n_pred_len[valid_n]) * n_gt[valid_n], axis=-1)
        angles_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
        mean_deg = float(np.mean(angles_deg))
        median_deg = float(np.median(angles_deg))
    else:
        mean_deg = 90.0
        median_deg = 90.0

    return GeometryMetrics(
        rgb_psnr=rgb_psnr,
        depth_l1=depth_l1,
        depth_rmse=depth_rmse,
        normal_mean_deg=mean_deg,
        normal_median_deg=median_deg,
    )


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert proper 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def write_synthetic_geometry_colmap_scene(
    scene_dir: Path,
    *,
    width: int = 64,
    height: int = 64,
    n_views: int = 8,
    n_init_points: int = 160,
    seed: int = 7,
) -> Path:
    """Write a complete COLMAP text model with ``images/``, ``depths/``, and ``normals/``."""
    scene_dir = Path(scene_dir)
    sparse = scene_dir / "sparse" / "0"
    images_dir = scene_dir / "images"
    depths_dir = scene_dir / "depths"
    normals_dir = scene_dir / "normals"
    for folder in (sparse, images_dir, depths_dir, normals_dir):
        folder.mkdir(parents=True, exist_ok=True)

    train_views, test_views, init_state, _ = build_synthetic_geometry_dataset(
        width=width, height=height, n_train=max(1, n_views - 1), n_test=1,
        n_init_points=n_init_points, seed=seed,
    )
    all_views = [test_views[0], *train_views]

    cam_lines = ["# Camera list with one line of data per camera:"]
    img_lines = ["# Image list with two lines of data per image:"]
    for idx, view in enumerate(all_views, start=1):
        w, h = view.camera.image_size
        fx, fy, cx, cy = camera_intrinsics(view.camera.proj_matrix, w, h)
        cam_lines.append(f"{idx} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}")

        R = view.camera.view_matrix[:3, :3].astype(np.float64)
        t = view.camera.view_matrix[:3, 3].astype(np.float64)
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        fname = f"frame_{idx:03d}.png"
        stem = f"frame_{idx:03d}"
        img_lines.append(
            f"{idx} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} {idx} {fname}"
        )
        img_lines.append("0.0 0.0 -1")

        bgr_u8 = np.clip(np.rint(view.rgb[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(images_dir / fname), bgr_u8)
        np.save(depths_dir / f"{stem}.npy", view.depth.astype(np.float32))
        np.save(normals_dir / f"{stem}.npy", view.normal_cam.astype(np.float32))

    (sparse / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
    (sparse / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    means = init_state["means"]
    srgb = np.clip(0.5 + 0.28209479177387814 * init_state["color_logits"], 0.0, 1.0)
    rgb_u8 = np.clip(np.rint(srgb * 255.0), 0, 255).astype(int)
    pt_lines = ["# 3D point list:"]
    for pid, (m, c) in enumerate(zip(means, rgb_u8), start=1):
        pt_lines.append(f"{pid} {m[0]:.6f} {m[1]:.6f} {m[2]:.6f} {c[0]} {c[1]} {c[2]} 0.1")
    (sparse / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    return scene_dir
