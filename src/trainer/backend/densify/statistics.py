# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-splat statistics a densification window accumulates."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    DensificationResources,
    GradientResources,
    PrimitiveStorage,
)


class DensifyStatistics(ComputePass):
    """Screen-gradient magnitude, visibility count and blend weight per splat."""

    KERNELS = {
        "clear": ("densify/clear_tracking.slang", "clearTracking"),
        "accumulate": ("densify/accumulate_iter.slang", "accumulateIter"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, resources: DensificationResources,
                 gradients: GradientResources, cluster_visible: spy.NDBuffer,
                 capacity: int, width: int, height: int) -> None:
        super().__init__(commands, kernels)
        self._fixed_point = fixed_point_format(kernels.session)
        self._primitive = primitive
        self.resources = resources
        self._gradients = gradients
        self._cluster_visible = cluster_visible
        self._capacity = capacity
        self._frame = spy.float2(width, height)

    def clear(self) -> None:
        """Start a new window (also required after any slot permutation)."""
        r = self.resources
        self._dispatch(self._k.clear, "clear_tracking",
            thread_count=[self._capacity, 1, 1],
            grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
            visibility_count_accum=r.visibility_count.storage,
            grad_2d_x_iter=self._gradients.screen_x.storage,
            grad_2d_y_iter=self._gradients.screen_y.storage,
            blend_weight_accum=r.blend_weight.storage,
            max_splats=self._capacity,
            clear_screen_xy=1 if int(self._gradients.screen_x.shape[0]) == self._capacity else 0)

    def accumulate(self, image_size: tuple[int, int] | None = None) -> None:
        """Fold this step's screen gradient into the window and reset it."""
        r = self.resources
        frame = self._frame if image_size is None else spy.float2(*image_size)
        scale = (self._frame.x * self._frame.y) / (frame.x * frame.y)
        self._dispatch(self._k.accumulate, "accumulate_iter",
            thread_count=[self._capacity, 1, 1],
            grad_2d_x_iter=self._gradients.screen_x.storage,
            grad_2d_y_iter=self._gradients.screen_y.storage,
            grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
            visibility_count_accum=r.visibility_count.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            cluster_visible=self._cluster_visible.storage,
            frame_dim=frame,
            pixel_scale=scale,
            max_splats=self._capacity)

    def read(self) -> dict[str, np.ndarray]:
        r = self.resources
        magnitude = np.frombuffer(r.grad_mean_2d_mag.to_numpy().tobytes(), dtype=self._fixed_point.dtype)
        visible = np.frombuffer(r.visibility_count.to_numpy().tobytes(), dtype=np.uint32)
        return {
            "grad_mean_2d_mag": magnitude.astype(np.float64) / self._fixed_point.scale,
            "visibility_count": visible.astype(np.int64),
        }
