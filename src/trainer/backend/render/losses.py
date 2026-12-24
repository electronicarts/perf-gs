# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric loss: writes dL/dC for the backward pass."""

from __future__ import annotations

import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import LossResources
from trainer.config.config import LossConfig


class ImageLoss(ComputePass):
    """SSIM + L1 (+ L2) when ``ssim_weight > 0``, otherwise L1 + L2.

    The STBN mask applies here: unsampled pixels get zero gradient, sampled ones are reweighted.
    """

    KERNELS = {
        "loss": ("losses/l1_l2_loss.slang", "computeLossGrad"),
        "ssim_maps": ("losses/ssim_loss.slang", "ssimComputeMaps"),
        "ssim_grad": ("losses/ssim_loss.slang", "ssimGradient"),
    }
    FUSED_SSIM = {"ssim_grad3": ("losses/ssim_loss3.slang", "ssimGradient3")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: LossResources, width: int, height: int,
                 config: LossConfig) -> None:
        super().__init__(commands, kernels,
                         extra_kernels=[self.FUSED_SSIM] if config.ssim_window == 3 else [])
        self._r = resources
        self._width = width
        self._height = height
        self.config = config

    @property
    def image_gradient(self) -> spy.Texture:
        return self._r.image_gradient

    def record(self, *, rendered: spy.Texture, target: spy.Texture, stbn_kwargs: dict,
               iteration: int = 0, image_size: tuple[int, int] | None = None) -> None:
        config, r = self.config, self._r
        width, height = image_size or (self._width, self._height)
        threads = [width, height, 1]
        dims = spy.uint2(width, height)
        fused = (config.ssim_window == 3 and
                 (not config.ssim_window_until or iteration < config.ssim_window_until))
        if config.ssim_weight > 0 and fused:
            with self._marker_group("ssim_grad3"):
                self._dispatch(self._k.ssim_grad3, "ssim_grad3",
                    thread_count=threads, output_image=rendered, target_image=target,
                    dL_dC=r.image_gradient, frame_dim=dims,
                    lambda_ssim=config.ssim_weight, w_alpha=config.alpha_weight,
                    lambda_l2=config.l2_weight, **stbn_kwargs)
        elif config.ssim_weight > 0:
            with self._marker_group("ssim_maps"):
                self._dispatch(self._k.ssim_maps, "ssim_maps",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    ssim_m1=r.ssim_m1,
                    ssim_m2=r.ssim_m2,
                    ssim_m3=r.ssim_m3,
                    frame_dim=dims)
            with self._marker_group("ssim_grad"):
                self._dispatch(self._k.ssim_grad, "ssim_grad",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    ssim_m1=r.ssim_m1,
                    ssim_m2=r.ssim_m2,
                    ssim_m3=r.ssim_m3,
                    dL_dC=r.image_gradient,
                    frame_dim=dims,
                    lambda_ssim=config.ssim_weight,
                    w_alpha=config.alpha_weight,
                    lambda_l2=config.l2_weight,
                    **stbn_kwargs)
        else:
            with self._marker_group("l1_l2_loss"):
                self._dispatch(self._k.loss, "loss",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    dL_dC=r.image_gradient,
                    frame_dim=dims,
                    w_alpha=config.alpha_weight,
                    lambda_l2=config.l2_weight,
                    **stbn_kwargs)
