# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Post-growth pruning by the squared RGB change when a single splat is removed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass

if TYPE_CHECKING:
    import slangpy as spy

    from trainer.backend.densify.densifier import Densifier
    from trainer.backend.memory.buffers import RasterResources
    from trainer.backend.memory.primitive_io import PrimitiveIO
    from trainer.backend.render.rasterizer import Rasterizer


class RemovalPruner(ComputePass):
    """Accumulates per-splat removal cost across sampled views and prunes the weakest tail."""

    KERNELS = {
        "accumulate": ("densify/removal_cost.slang", "accumulateRemovalCost"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        rasterizer: Rasterizer,
        raster: RasterResources,
        scores: spy.NDBuffer,
        primitives: PrimitiveIO,
        densifier: Densifier,
        capacity: int,
    ) -> None:
        super().__init__(commands, kernels)
        self._kernels = kernels
        self._fixed_point = fixed_point_format(kernels.session)
        self._rasterizer = rasterizer
        self._raster = raster
        self._scores = scores
        self._primitives = primitives
        self._densifier = densifier
        self._capacity = capacity

    def record(self, step: int, hardness: float, *, target=None, masked: bool = False) -> None:
        raster = self._raster
        kernel = (self._kernels.kernel("densify/removal_cost_masked.slang", "accumulateRemovalCost")
                  if masked else self._k.accumulate)
        extra = dict(target=target if target is not None else raster.output_image) if masked else {}
        self._dispatch(
            kernel, "removal_cost",
            thread_count=[(self._rasterizer.active_width + 3) // 4,
                          (self._rasterizer.active_height + 3) // 4, 1],
            camera=self._rasterizer.camera_buffer,
            blend_data=raster.blend_data.storage,
            tile_start=raster.tile_start.storage,
            sorted_ids=self._rasterizer.sorted_values.storage,
            processed=raster.gaussian_count_per_pixel,
            image=raster.output_image,
            **extra,
            scores=self._scores.storage,
            phase=(13 * step) % 16,
            hardness=hardness,
        )

    def prune(self, fraction: float) -> dict[str, int]:
        count = self._primitives.count()
        target = min(count, max(1, int(fraction * count)))
        scores = self._scores.storage.to_numpy().view(self._fixed_point.dtype).reshape(-1)[:count]
        # Zero denotes no measurement. A small or partially sampled scene can therefore
        # finish above its requested budget.
        observed = np.flatnonzero(scores > 0)
        remove = min(count - target, observed.size)
        if remove:
            lowest = np.argpartition(scores[observed], remove - 1)[:remove]
            mask = np.zeros(self._capacity, dtype=np.uint32)
            mask[:count] = 1
            mask[observed[lowest]] = 0
            self._densifier.compact_mask(mask)
        return {
            "pre_count": count,
            "target_count": target,
            "final_count": count - remove,
            "unobserved_count": count - observed.size,
        }
