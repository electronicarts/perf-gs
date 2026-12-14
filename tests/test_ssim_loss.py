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


@pytest.mark.parametrize('weight', [0.0, 0.2])
def test_masked_loss_ignores_invalid_pixels(gpu_device, weight):
    device = gpu_device
    width, height = 24, 24
    pipeline = TestPipeline(device=device, width=width, height=height, max_splats=16,
                            loss_config=LossConfig(ssim_weight=weight))
    pipeline.set_primitive_from_numpy(**_scene())
    camera = simple_camera(width=width, height=height, eye=(0., 0., 0.),
                           target=(0., 0., 1.), up=(0., 1., 0.), fovy_degrees=60.)
    mask = np.ones((height, width), np.float32)
    mask[5:18, :9] = 0
    rgba = np.dstack((_target(height, width), mask))
    gradients = []
    for value in (0., 1.):
        rgba[mask == 0, :3] = value
        pipeline.targets.select(pipeline.targets.create(rgba), masked=True)
        pipeline.forward_and_loss(camera)
        device.wait_for_idle()
        gradients.append(pipeline.buffers.loss.image_gradient.to_numpy().copy())
    np.testing.assert_allclose(gradients[0], gradients[1], atol=1e-6)
    np.testing.assert_array_equal(gradients[0][mask == 0], 0.)


def test_masked_loss_uses_rgba8_validity_threshold(gpu_device):
    pipeline = TestPipeline(device=gpu_device, width=24, height=24, max_splats=16,
                            loss_config=LossConfig(ssim_weight=0.0))
    pipeline.set_primitive_from_numpy(**_scene())
    camera = simple_camera(width=24, height=24, eye=(0., 0., 0.),
                           target=(0., 0., 1.), up=(0., 1., 0.), fovy_degrees=60.)
    rgba = np.zeros((24, 24, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[:, :12, 3] = 127
    rgba[:, 12:, 3] = 128
    pipeline.targets.select(pipeline.targets.create(rgba), masked=True)
    pipeline.forward_and_loss(camera)
    gpu_device.wait_for_idle()
    gradient = pipeline.buffers.loss.image_gradient.to_numpy()[..., :3]
    np.testing.assert_array_equal(gradient[:, :12], 0.0)
    assert np.any(gradient[:, 12:] != 0.0)


def _masked_ssim_components(x: np.ndarray, y: np.ndarray, mask: np.ndarray):
    weights = np.outer(_gauss_1d(), _gauss_1d())
    valid = mask[..., None].astype(np.float64)
    weight_sum = _zero_pad_conv2d(valid, weights)
    safe = np.maximum(weight_sum, 1e-12)
    mx = _zero_pad_conv2d(x * valid, weights) / safe
    my = _zero_pad_conv2d(y * valid, weights) / safe
    vx = _zero_pad_conv2d(x * x * valid, weights) / safe - mx * mx
    vy = _zero_pad_conv2d(y * y * valid, weights) / safe - my * my
    cov = _zero_pad_conv2d(x * y * valid, weights) / safe - mx * my
    a, b = 2 * mx * my + C1, 2 * cov + C2
    c, d = mx * mx + my * my + C1, vx + vy + C2
    return weights, valid, safe, mx, my, a, b, c, d


def _masked_ssim_objective(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    _, valid, _, _, _, a, b, c, d = _masked_ssim_components(x, y, mask)
    return float(np.sum((1.0 - a * b / (c * d)) * valid))


def _masked_ssim_gradient(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weights, valid, weight_sum, mx, my, a, b, c, d = _masked_ssim_components(x, y, mask)
    dm = 2 * b * (my * c - mx * a) / (c * c * d)
    dv = -a * b / (c * d * d)
    dc = 2 * a / (c * d)
    m1 = (dm - 2 * mx * dv - my * dc) / weight_sum * valid
    m2 = (2 * dv) / weight_sum * valid
    m3 = dc / weight_sum * valid
    return -( _zero_pad_conv2d(m1, weights) + x * _zero_pad_conv2d(m2, weights)
              + y * _zero_pad_conv2d(m3, weights)) * valid


def test_masked_ssim_reference_gradient_matches_finite_differences():
    rng = np.random.default_rng(2026)
    x = rng.uniform(.15, .85, (15, 17, 3))
    y = rng.uniform(.15, .85, (15, 17, 3))
    mask = np.ones((15, 17), dtype=bool)
    mask[:, :5] = False
    mask[5:9, 8:12] = False
    grad = _masked_ssim_gradient(x, y, mask)
    epsilon = 1e-5
    for row, col, channel in ((0, 5, 0), (6, 5, 1), (6, 7, 2), (7, 8, 0), (10, 14, 1)):
        plus, minus = x.copy(), x.copy()
        plus[row, col, channel] += epsilon
        minus[row, col, channel] -= epsilon
        numerical = (_masked_ssim_objective(plus, y, mask) - _masked_ssim_objective(minus, y, mask)) / (2 * epsilon)
        np.testing.assert_allclose(grad[row, col, channel], numerical, rtol=2e-5, atol=1e-6)
    np.testing.assert_array_equal(grad[~mask], 0.)


@pytest.mark.parametrize('mask_kind', ['boundary', 'single', 'empty', 'all'])
def test_masked_ssim_gradient_matches_valid_window_reference(gpu_device, mask_kind):
    device = gpu_device
    width, height = 24, 21
    pipeline = TestPipeline(device=device, width=width, height=height, max_splats=16,
                            loss_config=LossConfig(ssim_weight=1.0))
    pipeline.set_primitive_from_numpy(**_scene())
    camera = simple_camera(width=width, height=height, eye=(0., 0., 0.),
                           target=(0., 0., 1.), up=(0., 1., 0.))
    mask = np.ones((height, width), dtype=bool)
    if mask_kind == 'boundary':
        mask[:, :7] = False
        mask[8:13, 12:16] = False
    elif mask_kind == 'single':
        mask[:] = False
        mask[10, 12] = True
    elif mask_kind == 'empty':
        mask[:] = False
    target = _target(height, width)
    pipeline.targets.select(pipeline.targets.create(np.dstack((target, mask))), masked=True)
    pipeline.forward_and_loss(camera)
    device.wait_for_idle()
    x = pipeline.buffers.raster.output_image.to_numpy()[..., :3].astype(np.float64)
    # Upload quantizes in float32; promoting before multiplication changes
    # rounding at half-integer values (for example 0.3 * 255).
    y = np.clip(np.rint(target * np.float32(255.0)), 0, 255).astype(np.float64) / 255
    actual = pipeline.buffers.loss.image_gradient.to_numpy()[..., :3]
    expected = _masked_ssim_gradient(x, y, mask)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=5e-4)
