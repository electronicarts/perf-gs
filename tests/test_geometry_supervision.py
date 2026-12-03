# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for rendered-depth & surface-normal reconstruction, DRGSplat loss gradients
(finite-difference verified on Vulkan & D3D12), visualization modes, and multi-view
convergence on an analytical Ground-Truth synthetic scene."""

from __future__ import annotations

import numpy as np
import pytest
from _pipeline_testkit import TestPipeline

from trainer.common.geometry_math import (
    FARID_D5,
    FARID_P5,
    GAUSS_D5,
    GAUSS_S5,
    GEOM_KERNEL_RADIUS,
    camera_intrinsics,
    normals_from_depth,
    oct_decode,
    oct_encode,
)
from trainer.config.config import AdamLRs, GeometrySupervisionConfig, LossConfig
from trainer.config.config_types import VisualizationMode
from trainer.data.dataset import Camera, simple_camera
from trainer.data.synthetic_geometry import (
    _Plane,
    build_synthetic_geometry_dataset,
    evaluate_geometry_reconstruction,
    raytrace_synthetic_view,
)

PARAM_TABLE: list[tuple[str, str, int | None]] = [
    ("mean_x", "means", 0),
    ("mean_y", "means", 1),
    ("mean_z", "means", 2),
    ("log_scale_x", "log_scales", 0),
    ("log_scale_y", "log_scales", 1),
    ("log_scale_z", "log_scales", 2),
    ("rot_w", "rot_quats", 0),
    ("rot_x", "rot_quats", 1),
    ("rot_y", "rot_quats", 2),
    ("rot_z", "rot_quats", 3),
    ("opacity", "opacities", None),
]


def _fd_scene() -> dict[str, np.ndarray]:
    # Large smooth overlapping splats covering the full 16x16 frame (alpha > 0.2 everywhere)
    # so 5x5 normal/curvature windows stay smoothly inside the valid region without step flips.
    means = np.array(
        [
            [0.05, -0.04, 3.0],
            [-0.18, 0.12, 2.55],
            [0.16, -0.10, 2.15],
        ],
        dtype=np.float32,
    )
    log_scales = np.log(
        np.array(
            [
                [1.8, 1.8, 0.45],
                [1.25, 1.10, 0.35],
                [1.10, 1.25, 0.30],
            ],
            dtype=np.float32,
        )
    )
    rot_quats = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9659258, 0.0, 0.2588190, 0.0],
            [0.9238795, 0.15, 0.0, 0.3519],
        ],
        dtype=np.float32,
    )
    rot_quats /= np.linalg.norm(rot_quats, axis=-1, keepdims=True)
    opacities = np.array([0.88, 0.55, 0.62], dtype=np.float32)
    color_logits = np.array(
        [
            [0.5, -0.3, 0.1],
            [-0.4, 0.6, -0.2],
            [0.2, -0.5, 0.7],
        ],
        dtype=np.float32,
    )
    return {
        "means": means,
        "log_scales": log_scales,
        "rot_quats": rot_quats,
        "opacities": opacities,
        "color_logits": color_logits,
    }


def _cpu_geometry_loss(
    pipeline: TestPipeline,
    camera: Camera,
    cfg: GeometrySupervisionConfig,
) -> float:
    """Exact CPU mirror of shaders/losses/geometry_loss.slang on GPU-rendered depth."""
    rd = pipeline.buffers.geometry.rendered_depth.to_numpy()
    tg = pipeline.buffers.geometry.target_geometry.to_numpy()
    D = rd[..., 0].astype(np.float64)
    A = rd[..., 1].astype(np.float64)
    D_t = tg[..., 0].astype(np.float64)
    conf_d = tg[..., 1].astype(np.float64)
    n_pred, n_pred_valid = oct_decode(tg[..., 2:])
    n_pred = n_pred.astype(np.float64)

    inv_scale = 1.0 / max(float(cfg.depth_scale), 1e-4)
    total = 0.0

    if cfg.depth_weight > 0.0:
        valid = (A >= 1e-2) & (D_t > 1e-5) & (conf_d > 0.0)
        total += float(
            cfg.depth_weight * inv_scale * np.sum(conf_d[valid] * np.abs(D[valid] - D_t[valid]))
        )

    h, w = D.shape
    r = GEOM_KERNEL_RADIUS
    if (cfg.normal_weight > 0.0 or cfg.curvature_weight > 0.0) and h > 2 * r and w > 2 * r:
        wx = np.outer(GAUSS_S5, GAUSS_D5).astype(np.float64)
        wy = np.outer(GAUSS_D5, GAUSS_S5).astype(np.float64)
        fx_k = np.outer(FARID_P5, FARID_D5).astype(np.float64)
        fy_k = np.outer(FARID_D5, FARID_P5).astype(np.float64)
        fx_cam, fy_cam, cx_cam, cy_cam = camera_intrinsics(camera.proj_matrix, w, h)

        for py in range(r, h - r):
            for px in range(r, w - r):
                r_patch = D[py - r : py + r + 1, px - r : px + r + 1]
                a_patch = A[py - r : py + r + 1, px - r : px + r + 1]
                t_patch = D_t[py - r : py + r + 1, px - r : px + r + 1]
                c_patch = conf_d[py - r : py + r + 1, px - r : px + r + 1]
                if np.any(a_patch < 1e-2) or np.any(r_patch <= 1e-5):
                    continue

                if cfg.normal_weight > 0.0 and n_pred_valid[py, px] and conf_d[py, px] > 0.0:
                    du = float(np.sum(wx * r_patch))
                    dv = float(np.sum(wy * r_patch))
                    u_c = (px + 0.5) - cx_cam
                    v_c = (py + 0.5) - cy_cam
                    n_raw = np.array(
                        [fx_cam * du, fy_cam * dv, -(D[py, px] + u_c * du + v_c * dv)],
                        dtype=np.float64,
                    )
                    n_rend = n_raw / np.sqrt(np.dot(n_raw, n_raw) + 1e-12)
                    np_px = n_pred[py, px]
                    l1_term = np.sum(np.abs(n_rend - np_px))
                    cos_term = 1.0 - float(np.dot(n_rend, np_px))
                    total += float(cfg.normal_weight * conf_d[py, px] * 0.5 * (l1_term + cos_term))

                if cfg.curvature_weight > 0.0 and np.all(t_patch > 1e-5) and np.all(c_patch > 0.0):
                    fu_r = float(np.sum(fx_k * (r_patch * inv_scale)))
                    fv_r = float(np.sum(fy_k * (r_patch * inv_scale)))
                    fu_t = float(np.sum(fx_k * (t_patch * inv_scale)))
                    fv_t = float(np.sum(fy_k * (t_patch * inv_scale)))
                    var_p = (1.0 - np.clip(c_patch, 0.0, 1.0)) ** 2
                    var_u = float(np.sum((fx_k * fx_k) * var_p))
                    var_v = float(np.sum((fy_k * fy_k) * var_p))
                    g_r = np.sqrt(fu_r * fu_r + fv_r * fv_r + 1e-8)
                    g_t = np.sqrt(fu_t * fu_t + fv_t * fv_t + 1e-8)
                    c_r = 1.0 / (1.0 + g_r)
                    c_t = 1.0 / (1.0 + g_t)
                    sigma_g2 = (fu_t * fu_t * var_u + fv_t * fv_t * var_v) / (fu_t * fu_t + fv_t * fv_t + 1e-8)
                    conf_c = 1.0 / (1.0 + sigma_g2)
                    total += float(cfg.curvature_weight * conf_c * abs(c_r - c_t))

    return total


def _assert_geometry_gradients_match_fd(
    gpu_device,
    cfg: GeometrySupervisionConfig,
    *,
    per_bucket: bool = True,
    eps: float = 1e-3,
) -> None:
    w = h = 16
    camera = simple_camera(
        width=w, height=h, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
        up=(0.0, 1.0, 0.0), fovy_degrees=55.0,
    )
    # Zero DC color (0.5 + SH_C0 * sh0 == 0) + black target => exact zero dL_dC without subtraction noise.
    scene = _fd_scene()
    scene["color_logits"] = np.full_like(scene["color_logits"], -0.5 / 0.28209479177387814)
    rgb_target = np.zeros((h, w, 3), dtype=np.float32)

    geom_pipe = TestPipeline(
        device=gpu_device, width=w, height=h, max_splats=16,
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=0.0),
        geometry_config=cfg,
        use_flat_bucket_backward=per_bucket,
    )
    geom_pipe.targets.set_image(rgb_target)

    # Set non-knife-edge depth & normal targets (strictly away from rendered depth/normal/curvature).
    ys, xs = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    depth_target = (4.5 + 0.35 * xs - 0.25 * ys + 0.25 * (xs * xs + ys * ys)).astype(np.float32)
    n_target = np.stack(
        [np.full_like(xs, 0.42), np.full_like(ys, -0.31), np.full_like(xs, -0.8529)],
        axis=-1,
    ).astype(np.float32)
    n_target /= np.linalg.norm(n_target, axis=-1, keepdims=True)
    confidence = np.full((h, w), 0.8, dtype=np.float32)
    geom_pipe.geometry_targets.set_targets(
        camera=camera, depth=depth_target, normal=n_target, confidence=confidence,
    )

    geom_pipe.set_primitive_from_numpy(**scene)
    geom_pipe.forward_and_loss(camera)
    geom_pipe.optimizer.zero_grad()
    geom_pipe.run_backward()
    geom_pipe.runtime.wait_for_idle()
    total_grads = geom_pipe.read_gradients()

    # projection_backward must consume and reset every seed, including depth_vs.
    for seed_name, seed_buf in geom_pipe.buffers.gradients.seeds.items():
        raw_seed = seed_buf.to_numpy()
        assert not np.any(raw_seed), f"seed {seed_name} was not reset by projection_backward"

    mismatches: list[str] = []
    n_splats = scene["means"].shape[0]
    for grad_name, field_name, idx in PARAM_TABLE:
        analytic_geom = total_grads[grad_name]
        for gi in range(n_splats):
            scene_plus = {k: v.copy() for k, v in scene.items()}
            scene_minus = {k: v.copy() for k, v in scene.items()}
            if grad_name == "opacity":
                p = float(np.clip(scene[field_name][gi], 1e-5, 1.0 - 1e-5))
                logit = np.log(p / (1.0 - p))
                scene_plus[field_name][gi] = 1.0 / (1.0 + np.exp(-(logit + eps)))
                scene_minus[field_name][gi] = 1.0 / (1.0 + np.exp(-(logit - eps)))
            elif idx is None:
                scene_plus[field_name][gi] += eps
                scene_minus[field_name][gi] -= eps
            else:
                scene_plus[field_name][gi, idx] += eps
                scene_minus[field_name][gi, idx] -= eps

            geom_pipe.set_primitive_from_numpy(**scene_plus)
            geom_pipe.forward_and_loss(camera)
            geom_pipe.runtime.wait_for_idle()
            l_plus = _cpu_geometry_loss(geom_pipe, camera, cfg)

            geom_pipe.set_primitive_from_numpy(**scene_minus)
            geom_pipe.forward_and_loss(camera)
            geom_pipe.runtime.wait_for_idle()
            l_minus = _cpu_geometry_loss(geom_pipe, camera, cfg)

            numerical = (l_plus - l_minus) / (2.0 * eps)
            a_val = float(analytic_geom[gi])
            abs_diff = abs(a_val - numerical)
            denom = max(abs(numerical), abs(a_val), 1e-2)
            rel_err = abs_diff / denom
            if rel_err > 0.06 and abs_diff > 5e-3:
                mismatches.append(
                    f"{grad_name}[{gi}]: analytic={a_val:.6f} numerical={numerical:.6f} rel={rel_err:.3f}"
                )

    assert not mismatches, "Geometry gradient mismatches:\n" + "\n".join(mismatches)


def test_octahedral_codec_and_perspective_plane_normals_are_exact() -> None:
    rng = np.random.default_rng(123)
    dirs = rng.normal(size=(500, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    decoded, valid = oct_decode(oct_encode(dirs))
    assert np.all(valid)
    np.testing.assert_allclose(decoded, dirs, atol=1e-6)

    # Slanted plane: perspective-calibrated depth derivative must recover the true plane normal everywhere!
    cam = simple_camera(width=48, height=48, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), fovy_degrees=60.0)
    plane = _Plane(
        point=(0.0, 0.0, 3.0),
        normal=(0.35, -0.28, -0.8936),
        albedo=(0.7, 0.7, 0.7),
        bounds_min=(-10.0, -10.0, 0.5),
        bounds_max=(10.0, 10.0, 10.0),
    )
    gt = raytrace_synthetic_view(cam, spheres=(), planes=(plane,))
    est_n, est_valid = normals_from_depth(gt.depth, cam.proj_matrix, max_jump_ratio=0.0)
    assert np.all(est_valid[3:-3, 3:-3])
    dots = np.sum(est_n[3:-3, 3:-3] * gt.normal_cam[3:-3, 3:-3], axis=-1)
    angles_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    assert float(np.max(angles_deg)) < 0.05


@pytest.mark.parametrize("per_bucket", [True, False])
def test_depth_loss_gradients_match_finite_difference(gpu_device, per_bucket: bool) -> None:
    cfg = GeometrySupervisionConfig(depth_weight=1.0, normal_weight=0.0, curvature_weight=0.0, depth_scale=1.5)
    _assert_geometry_gradients_match_fd(gpu_device, cfg, per_bucket=per_bucket)


def test_normal_loss_gradients_match_finite_difference(gpu_device) -> None:
    cfg = GeometrySupervisionConfig(depth_weight=0.0, normal_weight=1.0, curvature_weight=0.0, depth_scale=1.0)
    _assert_geometry_gradients_match_fd(gpu_device, cfg, per_bucket=True)


def test_curvature_loss_gradients_match_finite_difference(gpu_device) -> None:
    cfg = GeometrySupervisionConfig(depth_weight=0.0, normal_weight=0.0, curvature_weight=1.0, depth_scale=1.2)
    _assert_geometry_gradients_match_fd(gpu_device, cfg, per_bucket=True)


def test_visualizer_renders_fixed_depth_and_screen_vs_world_normals(gpu_device) -> None:
    w = h = 32
    cam_front = simple_camera(width=w, height=h, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), fovy_degrees=55.0)
    # Rolled camera (up = +X) at the same eye looking along +Z at a 3D tilted splat grid z = 2.8 + 0.35 * y:
    # world normal is camera-orientation invariant, whereas screen-space normal rotates 90 deg with camera roll!
    cam_rolled = simple_camera(
        width=w, height=h, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
        up=(1.0, 0.0, 0.0), fovy_degrees=55.0,
    )

    xs, ys = np.meshgrid(np.linspace(-1.4, 1.4, 11), np.linspace(-1.4, 1.4, 11))
    plane_means = np.stack([xs.ravel(), ys.ravel(), 2.8 + 0.35 * ys.ravel()], axis=-1).astype(np.float32)
    n_plane = len(plane_means)
    plane_scales = np.log(np.tile(np.array([[0.18, 0.18, 0.02]], dtype=np.float32), (n_plane, 1)))
    plane_quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_plane, 1))
    plane_opacities = np.full(n_plane, 0.96, dtype=np.float32)
    plane_colors = np.tile(np.array([[0.2, 0.4, 0.6]], dtype=np.float32), (n_plane, 1))

    pipe = TestPipeline(device=gpu_device, width=w, height=h, max_splats=256, viewer_only=True)
    pipe.set_gaussians(
        means=plane_means,
        log_scales=plane_scales,
        rot_quats=plane_quats,
        opacities=plane_opacities,
        color_logits=plane_colors,
    )
    depth, alpha, _ = pipe.render_geometry(cam_front)
    assert float(alpha[h // 2, w // 2]) > 0.95
    assert abs(float(depth[h // 2, w // 2]) - 2.8) < 0.08

    vis = pipe.geometry_visualizer()

    def render_vis(cam: Camera, mode: VisualizationMode, near: float = 0.5, far: float = 10.0) -> np.ndarray:
        with pipe.commands.recording("vis"):
            pipe.rasterizer.record(cam, pipe._current_render_state())
            tex = vis.record(pipe.rasterizer, mode, depth_near=near, depth_far=far)
        pipe.runtime.wait_for_idle()
        return tex.to_numpy()

    # 1. Fixed depth range: adding a far background splat off-center does NOT shift the center pixel's depth color!
    depth_vis_1 = render_vis(cam_front, VisualizationMode.DEPTH, near=0.5, far=10.0)
    pipe.set_gaussians(
        means=np.vstack([plane_means, np.array([[2.2, 2.2, 8.5]], dtype=np.float32)]),
        log_scales=np.vstack([plane_scales, np.log(np.array([[0.4, 0.4, 0.05]], dtype=np.float32))]),
        rot_quats=np.vstack([plane_quats, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)]),
        opacities=np.concatenate([plane_opacities, np.array([0.99], dtype=np.float32)]),
        color_logits=np.vstack([plane_colors, np.array([[0.5, 0.2, 0.1]], dtype=np.float32)]),
    )
    depth_vis_2 = render_vis(cam_front, VisualizationMode.DEPTH, near=0.5, far=10.0)
    np.testing.assert_allclose(
        depth_vis_1[h // 2, w // 2, :3], depth_vis_2[h // 2, w // 2, :3], atol=1e-3
    )

    # 2. Screen-space vs World-space normals under 90-deg camera roll:
    # World-space normal is camera-orientation invariant, whereas screen-space normal rotates by 90 deg!
    pipe.set_gaussians(
        means=plane_means,
        log_scales=plane_scales,
        rot_quats=plane_quats,
        opacities=plane_opacities,
        color_logits=plane_colors,
    )
    world_front = render_vis(cam_front, VisualizationMode.NORMALS_WORLD)[h // 2, w // 2, :3]
    world_rolled = render_vis(cam_rolled, VisualizationMode.NORMALS_WORLD)[h // 2, w // 2, :3]
    screen_front = render_vis(cam_front, VisualizationMode.NORMALS_SCREEN)[h // 2, w // 2, :3]
    screen_rolled = render_vis(cam_rolled, VisualizationMode.NORMALS_SCREEN)[h // 2, w // 2, :3]

    np.testing.assert_allclose(world_front, world_rolled, atol=0.03)
    assert float(np.linalg.norm(screen_rolled - screen_front)) > 0.12


def test_synthetic_gt_depth_and_normal_supervision_improves_geometry(gpu_device) -> None:
    """End-to-end verification on multi-view analytical GT scene:
    1. Depth supervision dramatically improves reconstructed depth over RGB-only training.
    2. Adding surface-normal supervision further improves reconstructed surface normals."""
    if gpu_device.info.api_name.lower() != "vulkan":
        pytest.skip("Run multi-step convergence benchmark once on primary GPU backend.")

    train_views, test_views, init_state, extent = build_synthetic_geometry_dataset(
        width=48, height=48, n_train=5, n_test=2, n_init_points=180, seed=11,
    )
    lrs = AdamLRs(mean=2.5e-2, scale=1.5e-2, rot=5e-3, opacity=3e-2, color=1e-2)
    steps = 180

    def run_variant(geom_cfg: GeometrySupervisionConfig):
        pipe = TestPipeline(
            device=gpu_device,
            width=48,
            height=48,
            max_splats=256,
            loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0, l2_weight=0.0),
            geometry_config=geom_cfg,
        )
        pipe.set_primitive_from_numpy(**{k: v.copy() for k, v in init_state.items()})
        rgb_tex = [pipe.targets.create(v.rgb) for v in train_views]
        geom_tex = (
            [
                pipe.geometry_targets.upload(
                    pipe.geometry_targets.pack(
                        camera=v.camera,
                        depth=v.depth,
                        normal=v.normal_cam,
                        confidence=v.valid_mask.astype(np.float32),
                    )
                )
                for v in train_views
            ]
            if geom_cfg.enabled
            else None
        )

        for step in range(steps):
            vi = step % len(train_views)
            pipe.targets.select(rgb_tex[vi])
            if geom_tex is not None:
                pipe.geometry_targets.select(geom_tex[vi])
            pipe.train_step(train_views[vi].camera, lrs=lrs)

        metrics = []
        for tv in test_views:
            pipe.render(tv.camera)
            rgb = pipe.read_output_image()[..., :3]
            d, a, n_cam = pipe.render_geometry(tv.camera)
            metrics.append(
                evaluate_geometry_reconstruction(
                    rendered_rgb=rgb,
                    rendered_depth=d,
                    rendered_alpha=a,
                    rendered_normal_cam=n_cam,
                    gt=tv,
                )
            )
        return (
            float(np.mean([m.rgb_psnr for m in metrics])),
            float(np.mean([m.depth_l1 for m in metrics])),
            float(np.mean([m.normal_mean_deg for m in metrics])),
        )

    psnr_rgb, depth_rgb, norm_rgb = run_variant(GeometrySupervisionConfig())
    psnr_d, depth_d, norm_d = run_variant(
        GeometrySupervisionConfig(depth_weight=0.6, normal_weight=0.0, curvature_weight=0.0, depth_scale=extent)
    )
    psnr_dn, depth_dn, norm_dn = run_variant(
        GeometrySupervisionConfig(depth_weight=0.6, normal_weight=0.35, curvature_weight=0.05, depth_scale=extent)
    )

    print(
        f"\n[synthetic-gt] RGB-only:     PSNR={psnr_rgb:.2f} dB  depth_L1={depth_rgb:.4f}  normal_err={norm_rgb:.2f} deg"
        f"\n[synthetic-gt] +Depth:       PSNR={psnr_d:.2f} dB  depth_L1={depth_d:.4f}  normal_err={norm_d:.2f} deg"
        f"\n[synthetic-gt] +Depth+Norm:  PSNR={psnr_dn:.2f} dB  depth_L1={depth_dn:.4f}  normal_err={norm_dn:.2f} deg"
    )

    assert depth_d < depth_rgb * 0.65, f"Depth loss did not reduce depth L1 enough: {depth_d:.4f} vs {depth_rgb:.4f}"
    assert depth_dn < depth_rgb * 0.65, f"Depth+Normal loss did not reduce depth L1 enough: {depth_dn:.4f} vs {depth_rgb:.4f}"
    assert norm_dn < norm_rgb * 0.80, f"Normal loss did not improve surface normals: {norm_dn:.2f} vs {norm_rgb:.2f} deg"
    assert norm_dn < norm_d, f"Adding normal loss should improve normals over depth-only: {norm_dn:.2f} vs {norm_d:.2f} deg"


def test_disabled_mode_allocates_nothing_and_viewer_switches_modes(gpu_device) -> None:
    from trainer.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
    from trainer.config.resolve import shader_specialization
    from trainer.frontend.cli import parse_args
    from trainer.frontend.factory import shader_defines
    from trainer.frontend.viewer.viewer import Viewer

    off_spec = shader_specialization(parse_args(["--adam-moments", "fp32", "--extinction-hardness", "2"]))
    assert shader_defines(off_spec) is None
    on_spec = shader_specialization(
        parse_args(["--adam-moments", "fp32", "--extinction-hardness", "2", "--depth-supervision"])
    )
    assert shader_defines(on_spec) == {"GEOMETRY_SUPERVISION": "1"}

    pipe = TestPipeline(device=gpu_device, width=32, height=32, max_splats=32)
    assert pipe.geometry is None
    assert pipe.geometry_targets is None
    assert pipe.buffers.geometry is None
    assert "GEOMETRY_SUPERVISION" not in dict(pipe.slang_session.desc.compiler_options.defines)
    assert "depth_vs" not in pipe.buffers.gradients.seeds

    geom_pipe = TestPipeline(
        device=gpu_device, width=32, height=32, max_splats=32,
        geometry_config=GeometrySupervisionConfig(depth_weight=1.0),
    )
    assert dict(geom_pipe.slang_session.desc.compiler_options.defines).get("GEOMETRY_SUPERVISION") == "1"
    assert "depth_vs" in geom_pipe.buffers.gradients.seeds

    # A viewer_only pipeline strips GEOMETRY_SUPERVISION even if handed a trainer session.
    viewer_pipe = TrainingPipeline(
        device=gpu_device, width=32, height=32, max_splats=32,
        viewer_only=True, slang_session=geom_pipe.slang_session,
    )
    assert "GEOMETRY_SUPERVISION" not in dict(viewer_pipe.slang_session.desc.compiler_options.defines)

    off_bytes = estimate_pipeline_bytes(
        pipe.shared_data_module, max_splats=32, width=32, height=32,
        sh_degree=0, geometry_supervision=False, max_sort_pairs=pipe.max_sort_pairs,
    )
    on_bytes = estimate_pipeline_bytes(
        pipe.shared_data_module, max_splats=32, width=32, height=32,
        sh_degree=0, geometry_supervision=True, max_sort_pairs=pipe.max_sort_pairs,
    )
    assert on_bytes > off_bytes

    viewer = Viewer(gpu_device, width=32, height=32, max_splats=32)
    assert viewer.visualization_mode is VisualizationMode.RGB
    assert viewer.visualization_labels() == (
        "Color (RGB)",
        "Depth",
        "Normals (Screen Space)",
        "Normals (World Space)",
    )
    viewer._scene_dirty.clear()
    viewer.select_visualization_mode(1)
    assert viewer.visualization_mode is VisualizationMode.DEPTH
    assert viewer._scene_dirty.is_set()
    viewer.set_depth_range(0.4, 12.0)
    assert (viewer.depth_near, viewer.depth_far) == (0.4, 12.0)
    viewer.select_visualization_mode(2)
    assert viewer.visualization_mode is VisualizationMode.NORMALS_SCREEN
    viewer.select_visualization_mode(3)
    assert viewer.visualization_mode is VisualizationMode.NORMALS_WORLD


def test_training_application_end_to_end_with_zipdepth(tmp_path) -> None:
    from trainer.data.geometry_priors import resolve_zipdepth_paths
    from trainer.data.synthetic_geometry import write_synthetic_geometry_colmap_scene
    from trainer.frontend.app import TrainingApplication
    from trainer.frontend.cli import parse_args

    try:
        resolve_zipdepth_paths()
    except FileNotFoundError:
        pytest.skip("ZipDepth checkout not available on this machine.")

    scene_dir = write_synthetic_geometry_colmap_scene(
        tmp_path / "app_zip_scene", width=48, height=48, n_views=4, n_init_points=80,
    )
    args = parse_args([
        "--scene", str(scene_dir),
        "--downsample", "1",
        "--iters", "10",
        "--max-splats", "512",
        "--no-viewer",
        "--no-stereo-init",
        "--depth-supervision",
        "--normal-supervision",
        "--depth-model", "zipdepth",
        "--run-name", f"pytest_zipdepth_{tmp_path.name}",
    ])
    app = TrainingApplication(args)
    app.start_training()
    assert app.pipeline is not None
    assert app.pipeline.geometry is not None
    assert len(app.geometry_textures) == len(app.scene_context.train_indices)

