# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Golden test for the SSIM loss gradient (losses/ssim_loss.slang).

The SSIM loss path had NO coverage before this file — test_gradients and
test_backward_persplat both set lambda_ssim=0. This pins the two-pass SSIM
gradient (ssimComputeMaps + ssimGradient) against an independent NumPy
reference that implements the SAME math with a naive 2D Gaussian convolution.

Purpose: lock the gradient of the separable (row-then-column) LDS-tiled
shader against the naive 121-tap 2D window. The separable form only
reassociates the zero-padded window sum, so agreement should be float-tight
(~1e-4 rel), not merely approximate.
"""
from __future__ import annotations

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from trainer.config.config import LossConfig
from trainer.data.dataset import simple_camera


WINDOW_RADIUS = 5
SIGMA = 1.5
C1 = 0.0001
C2 = 0.0009
LAMBDA_SSIM = 0.2
LAMBDA_L2 = 0.0
W_ALPHA = 0.0


def _gauss_1d() -> np.ndarray:
    d = np.arange(-WINDOW_RADIUS, WINDOW_RADIUS + 1, dtype=np.float64)
    return np.exp(-0.5 * (d * d) / (SIGMA * SIGMA))


def _zero_pad_conv2d(img: np.ndarray, k2d: np.ndarray) -> np.ndarray:
    """2D correlation with ZERO padding (texels outside the image contribute
    nothing; the window weight is not renormalized), as in 3DGS's F.conv2d.
    img: (H,W,C). Naive 2D — the reference."""
    H, W = img.shape[:2]
    R = WINDOW_RADIUS
    padded = np.pad(img, ((R, R), (R, R), (0, 0)))
    out = np.zeros_like(img)
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            out += k2d[di + R, dj + R] * padded[R + di:R + di + H, R + dj:R + dj + W]
    return out


def _ssim_grad_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """NumPy reference for dL_dC of the (1 - SSIM) term, sum-over-pixels
    convention. Mirrors ssim_loss.slang exactly (naive 2D window)."""
    g1 = _gauss_1d()
    k2d = np.outer(g1, g1)                       # unnormalized 2D Gaussian
    w_sum = k2d.sum()
    inv_w = 1.0 / w_sum

    mu_x = _zero_pad_conv2d(x, k2d) * inv_w
    mu_y = _zero_pad_conv2d(y, k2d) * inv_w
    Ex2 = _zero_pad_conv2d(x * x, k2d) * inv_w
    Ey2 = _zero_pad_conv2d(y * y, k2d) * inv_w
    Exy = _zero_pad_conv2d(x * y, k2d) * inv_w

    sigma_x2 = Ex2 - mu_x * mu_x
    sigma_y2 = Ey2 - mu_y * mu_y
    sigma_xy = Exy - mu_x * mu_y

    A = 2.0 * mu_x * mu_y + C1
    B = 2.0 * sigma_xy + C2
    Cc = mu_x * mu_x + mu_y * mu_y + C1
    D = sigma_x2 + sigma_y2 + C2

    dS_dmux = 2.0 * B * (mu_y * Cc - mu_x * A) / (Cc * Cc * D)
    dS_dsx2 = -A * B / (Cc * D * D)
    dS_dsxy = 2.0 * A / (Cc * D)

    m1 = (dS_dmux - 2.0 * mu_x * dS_dsx2 - mu_y * dS_dsxy) * inv_w
    m2 = (2.0 * dS_dsx2) * inv_w
    m3 = (dS_dsxy) * inv_w

    cm1 = _zero_pad_conv2d(m1, k2d)
    cm2 = _zero_pad_conv2d(m2, k2d)
    cm3 = _zero_pad_conv2d(m3, k2d)

    # loss = (1 - SSIM), so gradient negates the SSIM gradient.
    grad_ssim = -(cm1 + x * cm2 + y * cm3)
    grad_l1 = np.sign(x - y)
    grad = (1.0 - LAMBDA_SSIM) * grad_l1 + LAMBDA_SSIM * grad_ssim
    if LAMBDA_L2 > 0.0:
        grad += LAMBDA_L2 * 2.0 * (x - y)
    return grad


def _scene():
    means = np.array([
        [0.0, 0.0, 3.0], [0.2, 0.1, 2.5], [-0.15, -0.1, 2.0],
    ], dtype=np.float32)
    log_scales = np.log(np.array([
        [0.3, 0.3, 0.3], [0.2, 0.2, 0.2], [0.25, 0.25, 0.25],
    ], dtype=np.float32))
    rot_quats = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.9659, 0.0, 0.2588, 0.0],
        [0.9239, 0.0, 0.0, 0.3827],
    ], dtype=np.float32)
    opacities = np.array([0.8, 0.6, 0.7], dtype=np.float32)
    color_logits = np.array([
        [1.5, -1.5, -1.5], [-1.5, 1.5, -1.5], [-1.5, -1.5, 1.5],
    ], dtype=np.float32)
    return dict(means=means, log_scales=log_scales, rot_quats=rot_quats,
                opacities=opacities, color_logits=color_logits)


def _target(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h - 1, 1)
    xx /= max(w - 1, 1)
    return np.stack([xx, yy, (1.0 - xx) * yy], axis=-1).astype(np.float32)


@pytest.mark.parametrize("size", [(24, 24), (40, 23)], ids=["square", "partial_tiles"])
def test_ssim_grad_matches_reference(gpu_device, size: tuple[int, int]):
    W, H = size
    device = gpu_device

    pipeline = TestPipeline(
        device=device, width=W, height=H, max_splats=16,
        loss_config=LossConfig(
            ssim_weight=LAMBDA_SSIM,
            alpha_weight=W_ALPHA,
            l2_weight=LAMBDA_L2,
        ),
    )
    pipeline.set_primitive_from_numpy(**_scene())
    target = _target(H, W)
    pipeline.targets.set_image(target)
    camera = simple_camera(
        width=W, height=H, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
        up=(0.0, 1.0, 0.0), fovy_degrees=60.0,
    )

    pipeline.forward_and_loss(camera)
    device.wait_for_idle()

    # Rendered image the shader saw (sRGB in .rgb).
    x = pipeline.buffers.raster.output_image.to_numpy()[..., :3].astype(np.float64)
    # target_image is rgba8_unorm: the shader reads the uint8-quantized target
    # (round/255), so the reference uses that same quantized value.
    y = np.rint(target.astype(np.float64) * 255.0).clip(0, 255) / 255.0

    dL_dC_gpu = pipeline.buffers.loss.image_gradient.to_numpy()[..., :3].astype(np.float64)
    dL_dC_ref = _ssim_grad_reference(x, y)

    # SSIM stats blow up near flat regions (D -> C2), so use a rel tolerance
    # with an absolute floor. Float32 shader vs float64 reference.
    np.testing.assert_allclose(dL_dC_gpu, dL_dC_ref, rtol=2e-3, atol=2e-4)


def test_masked_ssim_zeroes_invalid_pixel_gradient(gpu_device):
    width, height = 24, 24
    from _gpu_testkit import get_slang_session

    pipeline = TestPipeline(
        device=gpu_device, width=width, height=height, max_splats=16,
        slang_session=get_slang_session(gpu_device, {"MASKING_ENABLED": "1"}),
        loss_config=LossConfig(ssim_weight=LAMBDA_SSIM, mask_mode="ignore"),
    )
    pipeline.set_primitive_from_numpy(**_scene())
    target = np.ones((height, width, 4), dtype=np.float32)
    target[..., :3] = _target(height, width)
    target[:, :width // 2, 3] = 0.0
    pipeline.targets.select(pipeline.targets.pack(target))
    camera = simple_camera(width, height, (0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))

    pipeline.forward_and_loss(camera)
    gpu_device.wait_for_idle()

    gradient = pipeline.buffers.loss.image_gradient.to_numpy()[..., :3]
    np.testing.assert_array_equal(gradient[:, :width // 2], 0.0)
    assert np.isfinite(gradient[:, width // 2:]).all()


def test_masked_ssim_gradient_matches_finite_difference(gpu_device):
    from types import SimpleNamespace
    import slangpy as spy
    from _gpu_testkit import get_slang_session
    from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
    from trainer.backend.compute.kernels import KernelLibrary
    from trainer.backend.render.losses import MaskedImageLoss
    from trainer.common.metrics import masked_ssim

    width, height = 24, 24
    usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
    def texture():
        return gpu_device.create_texture(type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float, width=width, height=height, usage=usage)

    rng = np.random.default_rng(42)
    rendered = rng.random((height, width, 4), dtype=np.float32)
    target = np.ones((height, width, 4), dtype=np.float32)
    target[..., :3] = _target(height, width)
    target[:, :width // 2, 3] = 0.0
    rendered_texture, target_texture = texture(), texture()
    rendered_texture.copy_from_numpy(rendered)
    target_texture.copy_from_numpy(target)
    resources = SimpleNamespace(image_gradient=texture(), ssim_m1=texture(),
                                ssim_m2=texture(), ssim_m3=texture())
    table = spy.NDBuffer(device=gpu_device, dtype="uint", shape=(1,),
                         usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
    session = get_slang_session(gpu_device, {"MASKING_ENABLED": "1"})
    recorder = CommandRecorder(GpuRuntime(gpu_device))
    loss = MaskedImageLoss(recorder, KernelLibrary(gpu_device, session), resources=resources,
                           width=width, height=height, targets=SimpleNamespace(mask_scale=1.0, segment_scale=1.0),
                           config=LossConfig(ssim_weight=1.0, mask_mode="ignore"))
    with recorder.recording("masked_loss"):
        loss.record(rendered=rendered_texture, target=target_texture, stbn_kwargs=dict(stbn_table=table.storage,
                    stbn_dims=spy.uint2(1, 1), stbn_slice=0, stbn_tile_pixels=64))
    gpu_device.wait_for_idle()
    gradient = resources.image_gradient.to_numpy()[..., :3]
    rendered = rendered[..., :3].astype(np.float64)
    mask = target[..., 3] >= 0.99
    scale = 3 * np.count_nonzero(mask)
    epsilon = 1e-4
    for y, x, channel in [(0, 12, 0), (12, 12, 1), (12, 18, 2), (23, 23, 0)]:
        positive, negative = rendered.copy(), rendered.copy()
        positive[y, x, channel] += epsilon
        negative[y, x, channel] -= epsilon
        expected = -(masked_ssim(positive, target[..., :3], mask) -
                     masked_ssim(negative, target[..., :3], mask)) * scale / (2 * epsilon)
        np.testing.assert_allclose(gradient[y, x, channel], expected, rtol=2e-2, atol=2e-3)
    np.testing.assert_array_equal(gradient[~mask], 0.0)


@pytest.mark.parametrize("ssim_weight", [0.0, 0.2])
def test_segmentation_gradient_has_its_own_scale(gpu_device, ssim_weight):
    from types import SimpleNamespace
    import slangpy as spy
    from _gpu_testkit import get_slang_session
    from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
    from trainer.backend.compute.kernels import KernelLibrary
    from trainer.backend.render.losses import MaskedImageLoss

    width, height = 16, 16
    usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
    def texture():
        return gpu_device.create_texture(type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float, width=width, height=height, usage=usage)

    rendered = np.full((height, width, 4), 0.8, dtype=np.float32)
    target = np.full((height, width, 4), 0.2, dtype=np.float32)
    target[..., 3] = 0.0
    target[:, :4, 3] = 1.0
    target[:, 4:12, 3] = 0.5
    output, reference = texture(), texture()
    output.copy_from_numpy(rendered)
    reference.copy_from_numpy(target)
    resources = SimpleNamespace(image_gradient=texture(), ssim_m1=texture(),
                                ssim_m2=texture(), ssim_m3=texture())
    table = spy.NDBuffer(device=gpu_device, dtype="uint", shape=(1,),
                         usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
    session = get_slang_session(gpu_device, {"MASKING_ENABLED": "1"})
    recorder = CommandRecorder(GpuRuntime(gpu_device))
    loss = MaskedImageLoss(recorder, KernelLibrary(gpu_device, session), resources=resources,
                           width=width, height=height, targets=SimpleNamespace(mask_scale=4.0, segment_scale=2.0),
                           config=LossConfig(ssim_weight=ssim_weight, alpha_weight=1.0, mask_mode="segment_and_ignore"))
    with recorder.recording("segment_loss"):
        loss.record(rendered=output, target=reference, stbn_kwargs=dict(stbn_table=table.storage, stbn_dims=spy.uint2(1, 1),
                                     stbn_slice=0, stbn_tile_pixels=64))
    gpu_device.wait_for_idle()
    gradient = resources.image_gradient.to_numpy()
    np.testing.assert_array_equal(gradient[:, :4, 3], 0.0)
    np.testing.assert_array_equal(gradient[:, 4:12, :3], 0.0)
    np.testing.assert_array_equal(gradient[:, 4:12, 3], 2.0)
    np.testing.assert_array_equal(gradient[:, 12:], 0.0)
    if ssim_weight == 0:
        np.testing.assert_array_equal(gradient[:, :4, :3], 4.0)


def test_unmasked_loss_matches_reference_without_rendering(gpu_device):
    from types import SimpleNamespace
    import slangpy as spy
    from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
    from trainer.backend.compute.kernels import KernelLibrary
    from trainer.backend.render.losses import ImageLoss

    width, height = 24, 24
    usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
    def texture():
        return gpu_device.create_texture(type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float, width=width, height=height, usage=usage)

    rng = np.random.default_rng(42)
    rendered = rng.random((height, width, 4), dtype=np.float32)
    target = np.ones((height, width, 4), dtype=np.float32)
    target[..., :3] = _target(height, width)
    output, reference = texture(), texture()
    output.copy_from_numpy(rendered)
    reference.copy_from_numpy(target)
    resources = SimpleNamespace(image_gradient=texture(), ssim_m1=texture(),
                                ssim_m2=texture(), ssim_m3=texture())
    table = spy.NDBuffer(device=gpu_device, dtype="uint", shape=(1,),
                         usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
    recorder = CommandRecorder(GpuRuntime(gpu_device))
    loss = ImageLoss(recorder, KernelLibrary(gpu_device), resources=resources,
                     width=width, height=height, config=LossConfig(ssim_weight=LAMBDA_SSIM))
    with recorder.recording("unmasked_loss"):
        loss.record(rendered=output, target=reference,
                    stbn_kwargs=dict(stbn_table=table.storage, stbn_dims=spy.uint2(1, 1),
                                     stbn_slice=0, stbn_tile_pixels=64))
    gpu_device.wait_for_idle()
    gradient = resources.image_gradient.to_numpy()[..., :3]
    expected = _ssim_grad_reference(rendered[..., :3].astype(np.float64),
                                    target[..., :3].astype(np.float64))
    np.testing.assert_allclose(gradient, expected, rtol=2e-3, atol=2e-4)
