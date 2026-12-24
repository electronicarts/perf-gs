# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit tests for ema_tail.slang, accum_batch_grads.slang, and downsample_box.slang."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes, _module_for_reflection
from trainer.config.config import (
    AppearanceConfig,
    DensificationProperties,
    IterationContextualVariables,
    LossConfig,
    OptimizerConfig,
    RasterConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _make_camera(width: int, height: int, tx: float = 0.0) -> Camera:
    view = np.eye(4, dtype=np.float32)
    view[0, 3] = tx
    focal = 0.5 * width / np.tan(0.5 * np.deg2rad(60.0))
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 2.0 * focal / width
    proj[1, 1] = 2.0 * focal / height
    proj[2, 2] = 100.0 / (100.0 - 0.01)
    proj[2, 3] = -100.0 * 0.01 / (100.0 - 0.01)
    proj[3, 2] = 1.0
    return Camera(view_matrix=view, proj_matrix=proj, image_size=(width, height))


def _make_scene(count: int, seed: int = 11):
    rng = np.random.default_rng(seed)
    means = np.column_stack([
        rng.uniform(-1.2, 1.2, count),
        rng.uniform(-0.8, 0.8, count),
        rng.uniform(2.5, 5.5, count),
    ]).astype(np.float32)
    log_scales = np.log(rng.uniform(0.1, 0.3, (count, 3))).astype(np.float32)
    quats = rng.normal(size=(count, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = rng.uniform(0.2, 0.9, count).astype(np.float32)
    color_logits = rng.uniform(-0.5, 0.5, (count, 3)).astype(np.float32)
    rest = rng.uniform(-0.1, 0.1, (count, 9)).astype(np.float32)
    return means, log_scales, quats, opacities, color_logits, rest


def _gaussian_fields(pipeline: TrainingPipeline, count: int) -> dict[str, np.ndarray]:
    dt = pipeline.buffers.primitive.layout.dtype
    arr = pipeline.buffers.primitive.values.to_numpy().view(np.uint8).view(dt)[:count]
    return {name: arr[name].copy() for name in ("mean", "log_scale", "rot_quat", "opacity", "sh0")}


def _downsample_reference(src: np.ndarray, dst_w: int, dst_h: int, keep_alpha: bool) -> np.ndarray:
    src_h, src_w = src.shape[:2]
    sx, sy = src_w / dst_w, src_h / dst_h
    out = np.zeros((dst_h, dst_w, 4), dtype=np.float32)
    for py in range(dst_h):
        y0, y1 = py * sy, (py + 1) * sy
        iy0, iy1 = max(0, int(np.floor(y0))), min(src_h - 1, int(np.ceil(y1)) - 1)
        for px in range(dst_w):
            x0, x1 = px * sx, (px + 1) * sx
            ix0, ix1 = max(0, int(np.floor(x0))), min(src_w - 1, int(np.ceil(x1)) - 1)
            acc = np.zeros(4, dtype=np.float64)
            wsum = 0.0
            for y in range(iy0, iy1 + 1):
                wy = min(y + 1.0, y1) - max(float(y), y0)
                if wy <= 0.0:
                    continue
                for x in range(ix0, ix1 + 1):
                    wx = min(x + 1.0, x1) - max(float(x), x0)
                    if wx <= 0.0:
                        continue
                    w = wx * wy
                    acc += src[y, x] * w
                    wsum += w
            val = (acc / wsum).astype(np.float32) if wsum > 0.0 else np.zeros(4, dtype=np.float32)
            if not keep_alpha:
                val[3] = 1.0
            out[py, px] = val
    return out


def test_ema_tail_averages_opacity_and_log_scale_only() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    count = 32
    max_splats = 64
    module = _module_for_reflection(dev, dev.slang_session)
    base_bytes = estimate_pipeline_bytes(
        module, max_splats=max_splats, width=32, height=32, sh_degree=0, ema_tail=False)
    ema_bytes = estimate_pipeline_bytes(
        module, max_splats=max_splats, width=32, height=32, sh_degree=0, ema_tail=True)
    assert ema_bytes - base_bytes == max_splats * 16

    p = TrainingPipeline(
        dev, 32, 32, max_splats=max_splats, max_sort_pairs=4096,
        raster_config=RasterConfig(cluster_cull=False),
        optimizer_config=OptimizerConfig(ema_decay=0.8),
        densify_mode=DensificationMode.NONE,
    )
    assert p.buffers.ema_tail is not None
    assert p.buffers.ema_tail.storage.size == max_splats * 16

    means0, log_s0, quats0, op0, col0, _ = _make_scene(count, seed=3)
    p.set_gaussians(means0, log_s0, quats0, op0, col0)
    f0 = _gaussian_fields(p, count)

    with p.commands.recording("ema_init"):
        p.optimizer.record_ema_update(decay=0.8, init_only=True)
    p.runtime.wait_for_idle()

    means1 = means0 + 0.25
    log_s1 = log_s0 - 0.3
    quats1 = np.roll(quats0, 1, axis=1)
    op1 = np.clip(op0 * 0.6 + 0.2, 0.05, 0.95).astype(np.float32)
    col1 = col0 + 0.4
    p.set_gaussians(means1, log_s1, quats1, op1, col1)
    f1 = _gaussian_fields(p, count)

    with p.commands.recording("ema_update_commit"):
        p.optimizer.record_ema_update(decay=0.8, init_only=False)
        p.optimizer.record_ema_commit()
    p.runtime.wait_for_idle()

    got = _gaussian_fields(p, count)
    np.testing.assert_allclose(got["opacity"], 0.8 * f0["opacity"] + 0.2 * f1["opacity"], atol=1e-5)
    np.testing.assert_allclose(got["log_scale"], 0.8 * f0["log_scale"] + 0.2 * f1["log_scale"], atol=1e-5)
    np.testing.assert_allclose(got["mean"], f1["mean"], atol=1e-6)
    np.testing.assert_allclose(got["rot_quat"], f1["rot_quat"], atol=1e-6)
    np.testing.assert_allclose(got["sh0"], f1["sh0"], atol=1e-6)


def test_accum_batch_grads_sh_matches_sum_of_views_and_clears_stale() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 48, 36, 40
    means, log_s, quats, op, col, rest = _make_scene(count, seed=19)
    rng = np.random.default_rng(23)
    targets = []
    for _ in range(2):
        t = np.clip(rng.uniform(0.0, 1.0, (height, width, 4)), 0.0, 1.0).astype(np.float32)
        t[..., 3] = 1.0
        targets.append(t)
    cams = [_make_camera(width, height, tx=-0.15), _make_camera(width, height, tx=0.15)]
    ctx = IterationContextualVariables(
        hardness_value=1.0, sh_degree=1,
        densification_variables=DensificationProperties(track_blend_weight=False, track_screen_grad=True),
    )
    fmt = fixed_point_format(dev)

    def make_pipe(batch_accum: bool, fused_binning: bool) -> TrainingPipeline:
        p = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(
                mip_enabled=False, fast_backward=True,
                fused_binning=fused_binning, fused_binning_depth_bits=12, cluster_cull=False,
            ),
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
            appearance_config=AppearanceConfig(sh_degree=1),
            densify_mode=DensificationMode.NONE,
            batch_grad_accum=batch_accum,
        )
        p.load_snapshot(means, log_s, quats, op, col, features_rest=rest, active_sh_degree=1)
        return p

    def decode_rest_grad(p: TrainingPipeline) -> np.ndarray:
        fu = p.buffers.sh.feat_uints
        raw = p.buffers.sh.features_rest_grad.to_numpy().view(np.uint16).reshape(p.max_splats, fu * 2)
        return raw[:count, :p.buffers.sh.rest_floats].view(np.float16).astype(np.float32)

    p_ref = make_pipe(batch_accum=False, fused_binning=False)
    sum_params: dict[str, np.ndarray] = {}
    sum_rest = np.zeros((count, 9), dtype=np.float32)
    for cam, tgt in zip(cams, targets):
        packed = p_ref.targets.pack(tgt)
        p_ref.targets.upload(packed)
        p_ref.targets.select(packed)
        p_ref.optimizer.zero_grad()
        p_ref.densify_stats.clear()
        with p_ref.commands.recording("ref_view"):
            p_ref.record_forward(cam, ctx)
            p_ref.record_loss(ctx)
            p_ref.record_backward(ctx)
        p_ref.runtime.wait_for_idle()
        for k, buf in p_ref.buffers.gradients.params.items():
            arr = buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            sum_params[k] = sum_params.get(k, np.zeros(count, dtype=np.float64)) + arr
        sum_rest += decode_rest_grad(p_ref)

    p_batch = make_pipe(batch_accum=True, fused_binning=True)
    # Seed stale non-zero SH gradients; first_view=True must overwrite/clear even skipped splats.
    stale = np.full(p_batch.buffers.sh.features_rest_grad.shape[0], 0x3C003C00, dtype=np.uint32)
    p_batch.buffers.sh.features_rest_grad.copy_from_numpy(stale)
    p_batch.optimizer.zero_grad()
    p_batch.densify_stats.clear()
    for vi, (cam, tgt) in enumerate(zip(cams, targets)):
        packed = p_batch.targets.pack(tgt)
        p_batch.targets.upload(packed)
        p_batch.targets.select(packed)
        with p_batch.commands.recording("batch_view"):
            p_batch.record_forward(cam, ctx)
            p_batch.record_loss(ctx)
            p_batch.backward.record_blend_only(ctx, p_batch._stbn_kwargs(ctx))
            p_batch.optimizer.accum_batch_view(
                ctx.sh_degree,
                camera_buffer=p_batch.rasterizer.camera_buffer,
                filter_3d=p_batch.buffers.primitive.filter_3d,
                densification=p_batch.buffers.densification,
                raster_config=p_batch.raster_config,
                track_screen_grad=True,
                track_blend_weight=False,
                frame_dim=(width, height),
                first_view=(vi == 0),
                active_bits=p_batch.buffers.raster.tile_count_by_depth,
                use_active_bits=p_batch.rasterizer.last_used_fused_binning,
            )
    p_batch.runtime.wait_for_idle()

    for k, ref in sum_params.items():
        got = p_batch.buffers.gradients.params[k].to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
        rel = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
        assert rel < 1e-2, f"{k}: rel_l2={rel}"
    got_rest = decode_rest_grad(p_batch)
    rel_rest = np.linalg.norm(sum_rest - got_rest) / max(np.linalg.norm(sum_rest), 1e-8)
    assert rel_rest < 2e-2, f"sh_rest_grad: rel_l2={rel_rest}"
    # Dead slots beyond `count` weren't written during accum; live inactive slots must not keep stale 0x3C00.
    assert not np.any(np.isclose(got_rest, 1.0))


def test_downsample_box_odd_dims_matches_numpy() -> None:
    dev = create_device(backend="vulkan")
    p = TrainingPipeline(dev, 16, 16, max_splats=16, max_sort_pairs=1024, viewer_only=True)
    kernel = p.kernels.kernel("preprocess/downsample_box.slang", "downsampleBox")
    src_w, src_h = 15, 11
    dst_w, dst_h = 6, 5
    rng = np.random.default_rng(5)
    src = rng.uniform(0.0, 1.0, (src_h, src_w, 4)).astype(np.float32)

    src_tex = dev.create_texture(
        type=spy.TextureType.texture_2d, format=spy.Format.rgba32_float,
        width=src_w, height=src_h,
        usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
    )
    src_tex.copy_from_numpy(src)

    for keep_alpha in (False, True):
        dst_tex = dev.create_texture(
            type=spy.TextureType.texture_2d, format=spy.Format.rgba32_float,
            width=dst_w, height=dst_h,
            usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
        )
        with p.commands.recording("downsample_box"):
            p.commands.dispatch(
                kernel, "downsample_box",
                thread_count=[dst_w, dst_h, 1],
                src_tex=src_tex,
                dst_tex=dst_tex,
                src_dim=spy.uint2(src_w, src_h),
                dst_dim=spy.uint2(dst_w, dst_h),
                keep_alpha=1 if keep_alpha else 0,
            )
        p.runtime.wait_for_idle()
        got = dst_tex.to_numpy()
        ref = _downsample_reference(src, dst_w, dst_h, keep_alpha=keep_alpha)
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)
