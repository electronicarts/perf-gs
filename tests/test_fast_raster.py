# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Parity tests for the fast back-to-front forward/backward rasterizers (Step 3)."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.config.config import (
    AppearanceConfig,
    DensificationProperties,
    IterationContextualVariables,
    LossConfig,
    RasterConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _scene_and_camera(width: int, height: int, count: int):
    rng = np.random.default_rng(7)
    means = np.column_stack([
        rng.uniform(-1.5, 1.5, count),
        rng.uniform(-1.0, 1.0, count),
        rng.uniform(2.0, 6.0, count),
    ]).astype(np.float32)
    log_scales = np.log(rng.uniform(0.08, 0.35, (count, 3))).astype(np.float32)
    quats = rng.normal(size=(count, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = rng.uniform(0.1, 0.995, count).astype(np.float32)
    color_logits = rng.uniform(-0.8, 0.8, (count, 3)).astype(np.float32)
    target = np.clip(rng.uniform(0.0, 1.0, (height, width, 4)), 0.0, 1.0).astype(np.float32)
    target[..., 3] = 1.0

    view = np.eye(4, dtype=np.float32)
    focal = 0.5 * width / np.tan(0.5 * np.deg2rad(60.0))
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 2.0 * focal / width
    proj[1, 1] = 2.0 * focal / height
    proj[2, 2] = 100.0 / (100.0 - 0.01)
    proj[2, 3] = -100.0 * 0.01 / (100.0 - 0.01)
    proj[3, 2] = 1.0
    cam = Camera(view_matrix=view, proj_matrix=proj, image_size=(width, height))
    return (means, log_scales, quats, opacities, color_logits), target, cam


def test_fast_forward_and_backward_match_reference_odd_dims() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(
        hardness_value=1.0,
        sh_degree=0,
        densification_variables=DensificationProperties(
            track_blend_weight=True,
            track_screen_grad=True,
        ),
    )

    outputs = {}
    fmt = fixed_point_format(dev)
    for fast in (False, True):
        pipeline = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(mip_enabled=False, fast_backward=fast, cluster_cull=False),
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
            appearance_config=AppearanceConfig(sh_degree=0),
            densify_mode=DensificationMode.NONE,
        )
        pipeline.set_gaussians(*params)
        packed = pipeline.targets.pack(target)
        pipeline.targets.upload(packed)
        pipeline.targets.select(packed)
        pipeline.optimizer.zero_grad()
        pipeline.densify_stats.clear()
        with pipeline.commands.recording("parity"):
            pipeline.record_forward(cam, ctx)
            pipeline.record_loss(ctx)
            pipeline.backward.record(ctx, pipeline._stbn_kwargs(ctx))
        pipeline.runtime.wait_for_idle()
        grads = {
            k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            for k, buf in pipeline.buffers.gradients.params.items()
        }
        grads["screen_x"] = (
            pipeline.buffers.gradients.screen_x.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        grads["screen_y"] = (
            pipeline.buffers.gradients.screen_y.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        grads["blend_w"] = (
            pipeline.buffers.densification.blend_weight.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        outputs[fast] = (
            pipeline.read_output_image(),
            pipeline.buffers.raster.gaussian_count_per_pixel.to_numpy()[:height, :width],
            grads,
        )

    img_ref, cnt_ref, grad_ref = outputs[False]
    img_fast, cnt_fast, grad_fast = outputs[True]
    # half2 exp2 in forward_fast adds ~5e-4 max error (~0.13 of an 8-bit code value).
    assert np.abs(img_ref - img_fast).max() < 1e-3, f"max_abs={np.abs(img_ref - img_fast).max()}"
    assert np.array_equal(cnt_ref, cnt_fast)
    for name, ref in grad_ref.items():
        got = grad_fast[name]
        rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
        cos = float(np.dot(ref, got) / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-12))
        assert cos > 0.9999, f"{name}: cos={cos}"
        assert rel_l2 < 1e-2, f"{name}: rel_l2={rel_l2}"


def test_fast_backward_specialized_variants_match_reference() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    fmt = fixed_point_format(dev)
    for track_sg in (True, False):
        ctx = IterationContextualVariables(
            hardness_value=1.0,
            sh_degree=0,
            densification_variables=DensificationProperties(
                track_blend_weight=False,
                track_screen_grad=track_sg,
            ),
        )
        outs = {}
        for fast in (False, True):
            pipeline = TrainingPipeline(
                dev, width, height, max_splats=64, max_sort_pairs=4096,
                raster_config=RasterConfig(mip_enabled=False, fast_backward=fast, cluster_cull=False),
                loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
                appearance_config=AppearanceConfig(sh_degree=0),
                densify_mode=DensificationMode.NONE,
            )
            pipeline.set_gaussians(*params)
            packed = pipeline.targets.pack(target)
            pipeline.targets.upload(packed)
            pipeline.targets.select(packed)
            pipeline.optimizer.zero_grad()
            pipeline.densify_stats.clear()
            with pipeline.commands.recording("parity_spec"):
                pipeline.record_forward(cam, ctx)
                pipeline.record_loss(ctx)
                pipeline.backward.record(ctx, pipeline._stbn_kwargs(ctx))
            pipeline.runtime.wait_for_idle()
            outs[fast] = {
                k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                for k, buf in pipeline.buffers.gradients.params.items()
            }
        for name, ref in outs[False].items():
            got = outs[True][name]
            rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
            cos = float(np.dot(ref, got) / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-12))
            assert cos > 0.9999, f"sg={track_sg} {name}: cos={cos}"
            assert rel_l2 < 1e-2, f"sg={track_sg} {name}: rel_l2={rel_l2}"


def test_fused_binning_and_fused_backward_adam_match_reference() -> None:
    from trainer.config.config import AdamLRs, OptimizerConfig

    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(
        hardness_value=1.0,
        sh_degree=0,
        densification_variables=DensificationProperties(
            track_blend_weight=False,
            track_screen_grad=True,
        ),
    )
    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2e-2, color=2.5e-3, sh_rest=1e-4)

    def run_steps(fast: bool, fused_adam: bool, fused_bin: bool, sparse_adam: bool):
        p = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(
                mip_enabled=False, fast_backward=fast,
                fused_backward_adam=fused_adam, fused_binning=fused_bin,
                fused_binning_depth_bits=12, cluster_cull=False,
            ),
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
            appearance_config=AppearanceConfig(sh_degree=0),
            optimizer_config=OptimizerConfig(sparse_adam=sparse_adam),
            densify_mode=DensificationMode.NONE,
        )
        p.set_gaussians(*params)
        packed = p.targets.pack(target)
        p.targets.upload(packed)
        p.targets.select(packed)
        p.train_step(cam, lrs=lrs, contextual=ctx)
        p.runtime.wait_for_idle()
        img = p.read_output_image().copy()
        g = p.buffers.primitive.values.to_numpy().view(np.float32).reshape(64, -1)[:count].copy()
        return img, g

    img_ref, g_ref = run_steps(False, False, False, False)
    img_fused, g_fused = run_steps(True, True, True, False)
    img_sparse, g_sparse = run_steps(True, True, True, True)

    assert np.abs(img_ref - img_fused).max() < 2e-3, f"img max_abs={np.abs(img_ref - img_fused).max()}"
    assert np.all(np.isfinite(g_fused))
    assert np.all(np.isfinite(g_sparse))
    # First Adam step with zero initial moments: updated splats match closely.
    rel = np.linalg.norm(g_ref - g_fused) / max(np.linalg.norm(g_ref), 1e-8)
    assert rel < 1e-3, f"fused step rel_l2={rel}"
    rel_s = np.linalg.norm(g_fused - g_sparse) / max(np.linalg.norm(g_fused), 1e-8)
    assert rel_s < 1e-3, f"sparse step rel_l2={rel_s}"


def test_coopmat_backward_matches_reference() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float)
            and dev.has_feature(spy.Feature.half)
            and dev.has_feature(spy.Feature.cooperative_matrix)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    fmt = fixed_point_format(dev)
    for track_sg, track_bw in ((True, True), (True, False), (False, False)):
        ctx = IterationContextualVariables(
            hardness_value=1.0,
            sh_degree=0,
            densification_variables=DensificationProperties(
                track_blend_weight=track_bw,
                track_screen_grad=track_sg,
            ),
        )
        outs = {}
        for coop in (False, True):
            p = TrainingPipeline(
                dev, width, height, max_splats=64, max_sort_pairs=4096,
                raster_config=RasterConfig(
                    mip_enabled=False, fast_backward=True,
                    coopmat_backward=coop, cluster_cull=False,
                ),
                loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
                appearance_config=AppearanceConfig(sh_degree=0),
                densify_mode=DensificationMode.NONE,
            )
            p.set_gaussians(*params)
            packed = p.targets.pack(target)
            p.targets.upload(packed)
            p.targets.select(packed)
            p.optimizer.zero_grad()
            p.densify_stats.clear()
            with p.commands.recording("parity_coop"):
                p.record_forward(cam, ctx)
                p.record_loss(ctx)
                p.backward.record(ctx, p._stbn_kwargs(ctx))
            p.runtime.wait_for_idle()
            d = {
                k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                for k, buf in p.buffers.gradients.params.items()
            }
            if track_sg:
                d["sx"] = p.buffers.gradients.screen_x.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                d["sy"] = p.buffers.gradients.screen_y.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            if track_bw:
                d["bw"] = p.buffers.densification.blend_weight.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            outs[coop] = d
        for name, ref in outs[False].items():
            got = outs[True][name]
            rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
            assert rel_l2 < 1e-4, f"sg={track_sg} bw={track_bw} {name}: rel_l2={rel_l2}"
