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
from trainer.config.config import LossConfig, StbnConfig, StbnVariables
from trainer.backend.render.stbn_table import StbnSpec, selected_volume
from trainer.data.dataset import simple_camera


SIGMA = 1.5
C1 = 0.0001
C2 = 0.0009
LAMBDA_SSIM = 0.2


def _gauss_1d(radius: int) -> np.ndarray:
    d = np.arange(-radius, radius + 1, dtype=np.float64)
    return np.exp(-0.5 * (d * d) / (SIGMA * SIGMA))


def _zero_pad_conv2d(img: np.ndarray, k2d: np.ndarray) -> np.ndarray:
    """2D correlation with ZERO padding (texels outside the image contribute
    nothing; the window weight is not renormalized), as in 3DGS's F.conv2d.
    img: (H,W,C). Naive 2D — the reference."""
    H, W = img.shape[:2]
    R = k2d.shape[0] // 2
    padded = np.pad(img, ((R, R), (R, R), (0, 0)))
    out = np.zeros_like(img)
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            out += k2d[di + R, dj + R] * padded[R + di:R + di + H, R + dj:R + dj + W]
    return out


def _ssim_grad_reference(x: np.ndarray, y: np.ndarray, radius: int, l2_weight: float) -> np.ndarray:
    """NumPy reference for dL_dC of the (1 - SSIM) term, sum-over-pixels
    convention. Mirrors ssim_loss.slang exactly (naive 2D window)."""
    g1 = _gauss_1d(radius)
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
    if l2_weight > 0.0:
        grad += l2_weight * 2.0 * (x - y)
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
@pytest.mark.parametrize("window", [11, 3])
@pytest.mark.parametrize("l2_weight,alpha_weight", [(0.0, 0.0), (0.6, 0.25)])
def test_ssim_grad_matches_reference(gpu_device, size: tuple[int, int], window: int,
                                     l2_weight: float, alpha_weight: float):
    W, H = size
    device = gpu_device

    pipeline = TestPipeline(
        device=device, width=W, height=H, max_splats=16,
        loss_config=LossConfig(
            ssim_weight=LAMBDA_SSIM,
            alpha_weight=alpha_weight,
            l2_weight=l2_weight,
            ssim_window=window,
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
    rendered = pipeline.buffers.raster.output_image.to_numpy().astype(np.float64)
    x = rendered[..., :3]
    # target_image is rgba8_unorm: the shader reads the uint8-quantized target
    # (round/255), so the reference uses that same quantized value.
    y = np.rint(target.astype(np.float64) * 255.0).clip(0, 255) / 255.0

    gradient = pipeline.buffers.loss.image_gradient.to_numpy().astype(np.float64)
    dL_dC_gpu = gradient[..., :3]
    dL_dC_ref = _ssim_grad_reference(x, y, window // 2, l2_weight)

    # SSIM stats blow up near flat regions (D -> C2), so use a rel tolerance
    # with an absolute floor. Float32 shader vs float64 reference.
    np.testing.assert_allclose(dL_dC_gpu, dL_dC_ref, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(gradient[..., 3], alpha_weight * np.sign(rendered[..., 3] - 1.0))
    assert (pipeline.buffers.loss.ssim_m1 is None) == (window == 3)


def test_fused_ssim_stbn_mask_and_weight(gpu_device):
    w, h = 24, 24
    config = StbnConfig(source="white", select_mode="tile_rank", pixel_fraction=0.5)
    pipeline = TestPipeline(device=gpu_device, width=w, height=h, max_splats=16,
                            loss_config=LossConfig(ssim_window=3), stbn_config=config)
    pipeline.set_primitive_from_numpy(**_scene())
    pipeline.targets.set_image(_target(h, w))
    camera = simple_camera(width=w, height=h, eye=(0, 0, 0), target=(0, 0, 1))
    pipeline.forward_and_loss(camera)
    pipeline.device.wait_for_idle()
    dense = pipeline.buffers.loss.image_gradient.to_numpy().copy()
    from trainer.backend.compute.execution import TILE_AREA
    half_tile = TILE_AREA // 2
    pipeline.forward_and_loss(camera, StbnVariables(slice_index=0, pixels_per_tile=half_tile))
    pipeline.device.wait_for_idle()
    sparse = pipeline.buffers.loss.image_gradient.to_numpy()
    mask = selected_volume(StbnSpec(source="white", select_mode="tile_rank", fraction=0.5), half_tile)[0, :h, :w]
    np.testing.assert_allclose(sparse, np.where(mask[..., None], dense * 2.0, 0.0), atol=1e-6)


def test_ssim_schedule_restores_full_window(gpu_device):
    w, h = 24, 23
    p = TestPipeline(device=gpu_device, width=w, height=h, max_splats=16,
                     loss_config=LossConfig(ssim_window=3, ssim_window_until=1))
    assert p.buffers.loss.ssim_m1 is not None
    p.set_primitive_from_numpy(**_scene())
    gt = _target(h, w)
    p.targets.set_image(gt)
    camera = simple_camera(width=w, height=h, eye=(0, 0, 0), target=(0, 0, 1))
    y = np.rint(gt.astype(np.float64) * 255.0) / 255.0
    for iteration, radius in ((0, 1), (1, 5)):
        p.optimizer.step_count = iteration
        p.forward_and_loss(camera)
        p.device.wait_for_idle()
        x = p.read_output_image()[..., :3].astype(np.float64)
        gradient = p.buffers.loss.image_gradient.to_numpy()[..., :3]
        np.testing.assert_allclose(gradient, _ssim_grad_reference(x, y, radius, 0.0),
                                   rtol=2e-3, atol=2e-4)
