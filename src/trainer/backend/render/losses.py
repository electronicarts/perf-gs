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

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: LossResources, width: int, height: int,
                 config: LossConfig) -> None:
        super().__init__(commands, kernels)
        self._kernels = kernels
        self._r = resources
        self._width = width
        self._height = height
        self.config = config

    @property
    def image_gradient(self) -> spy.Texture:
        return self._r.image_gradient

    def record(self, *, rendered: spy.Texture, target: spy.Texture, stbn_kwargs: dict,
               width: int | None = None, height: int | None = None, masked: bool = False) -> None:
        config, r = self.config, self._r
        w = self._width if width is None else int(width)
        h = self._height if height is None else int(height)
        threads = [w, h, 1]
        dims = spy.uint2(w, h)
        if config.ssim_weight > 0:
            maps_kernel = (self._kernels.kernel("losses/ssim_loss_masked.slang", "ssimComputeMaps")
                           if masked else self._k.ssim_maps)
            grad_kernel = (self._kernels.kernel("losses/ssim_loss_masked.slang", "ssimGradient")
                           if masked else self._k.ssim_grad)
            with self._marker_group("ssim_maps"):
                self._dispatch(maps_kernel, "ssim_maps",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    ssim_m1=r.ssim_m1,
                    ssim_m2=r.ssim_m2,
                    ssim_m3=r.ssim_m3,
                    frame_dim=dims)
            with self._marker_group("ssim_grad"):
                self._dispatch(grad_kernel, "ssim_grad",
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
            loss_kernel = (self._kernels.kernel("losses/l1_l2_loss_masked.slang", "computeLossGrad")
                           if masked else self._k.loss)
            with self._marker_group("l1_l2_loss"):
                self._dispatch(loss_kernel, "loss",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    dL_dC=r.image_gradient,
                    frame_dim=dims,
                    w_alpha=config.alpha_weight,
                    lambda_l2=config.l2_weight,
                    **stbn_kwargs)
