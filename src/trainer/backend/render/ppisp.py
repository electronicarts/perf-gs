# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-view photometric compensation for the training loss."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import slangpy as spy

from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import PPISP_PARAMS, PpispResources

_START_STEP = 100
_WARMUP_STEPS = 100
EVAL_FIT_ITERS = 100
_BUFFER_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access


class Ppisp(ComputePass):
    """Fits the nuisance parameters of the sampled training view."""

    KERNELS = {
        "forward": ("losses/ppisp.slang", "ppispForward"),
        "backward": ("losses/ppisp.slang", "ppispBackward"),
        "adam": ("losses/ppisp.slang", "ppispAdamStep"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: PpispResources, width: int, height: int,
                 views: Sequence[int]) -> None:
        super().__init__(commands, kernels)
        self._r = resources
        self._gradient_dtype = fixed_point_format(kernels.session).dtype
        self._slots = {index: slot for slot, index in enumerate(views)}
        self._visits = [0] * len(views)
        self._threads = [width, height, 1]
        self._frame_dim = spy.uint2(width, height)
        self._inv_pixels = 1.0 / (width * height)
        # Allocated lazily so --eval-ppisp adds no buffers when unused.
        self._eval_params: spy.NDBuffer | None = None
        self._eval_moments: spy.NDBuffer | None = None

    def reset(self) -> None:
        r = self._r
        for buffer, dtype in ((r.params, np.float32), (r.moments, np.float32),
                              (r.gradients, self._gradient_dtype)):
            buffer.copy_from_numpy(np.zeros(tuple(buffer.shape), dtype=dtype))
        self._visits = [0] * len(self._slots)

    def _ensure_eval_buffers(self) -> tuple[spy.NDBuffer, spy.NDBuffer]:
        if self._eval_params is None or self._eval_moments is None:
            device = self.commands.runtime.device
            self._eval_params = spy.NDBuffer(
                device=device, dtype="float", shape=(2 * PPISP_PARAMS,), usage=_BUFFER_USAGE)
            self._eval_moments = spy.NDBuffer(
                device=device, dtype="float", shape=(PPISP_PARAMS * 2,), usage=_BUFFER_USAGE)
        return self._eval_params, self._eval_moments

    def reset_eval(self) -> None:
        params, moments = self._ensure_eval_buffers()
        params.copy_from_numpy(np.zeros(tuple(params.shape), dtype=np.float32))
        moments.copy_from_numpy(np.zeros(tuple(moments.shape), dtype=np.float32))
        self._r.gradients.copy_from_numpy(
            np.zeros(tuple(self._r.gradients.shape), dtype=self._gradient_dtype))

    def slot(self, view_index: int | None, step: int) -> int | None:
        slot = self._slots.get(view_index) if view_index is not None else None
        if slot is None:
            raise ValueError(f"PPISP requires a training view index, got {view_index}")
        return slot if step >= _START_STEP else None

    def record_forward(self, output: spy.Texture, slot: int) -> spy.Texture:
        r = self._r
        self._dispatch(self._k.forward, "ppisp_forward",
            thread_count=self._threads,
            output_image=output, ppisp_image=r.image, params=r.params.storage,
            frame_dim=self._frame_dim, view_slot=slot, num_views=len(self._slots))
        return r.image

    def record_backward(self, output: spy.Texture, gradient: spy.Texture, slot: int) -> None:
        r = self._r
        self._dispatch(self._k.backward, "ppisp_backward",
            thread_count=self._threads,
            output_image=output, image_gradient=gradient, params=r.params.storage,
            gradients=r.gradients.storage, frame_dim=self._frame_dim,
            view_slot=slot, num_views=len(self._slots))

    def record_step(self, slot: int, step: int, *, update: bool) -> None:
        r = self._r
        visits = self._visits[slot] + 1
        # Delay the ISP until the splats have begun to fit geometry and opacity.
        warmup = min(1.0, (step - _START_STEP + 1) / _WARMUP_STEPS) if update else 0.0
        self._dispatch(self._k.adam, "ppisp_adam",
            thread_count=[PPISP_PARAMS, 1, 1],
            params=r.params.storage, moments=r.moments.storage, gradients=r.gradients.storage,
            view_slot=slot, num_views=len(self._slots), inv_pixels=self._inv_pixels,
            lr_scale=warmup, visit=visits, anchor_mean=1)
        if update:
            def commit() -> None:
                self._visits[slot] = visits
            self.commands.after_submit(commit)

    def record_eval_forward(self, output: spy.Texture) -> spy.Texture:
        params, _ = self._ensure_eval_buffers()
        self._dispatch(self._k.forward, "ppisp_eval_forward",
            thread_count=self._threads,
            output_image=output, ppisp_image=self._r.image, params=params.storage,
            frame_dim=self._frame_dim, view_slot=0, num_views=1)
        return self._r.image

    def record_eval_backward(self, output: spy.Texture, gradient: spy.Texture) -> None:
        params, _ = self._ensure_eval_buffers()
        self._dispatch(self._k.backward, "ppisp_eval_backward",
            thread_count=self._threads,
            output_image=output, image_gradient=gradient, params=params.storage,
            gradients=self._r.gradients.storage, frame_dim=self._frame_dim,
            view_slot=0, num_views=1)

    def record_eval_step(self, visit: int, lr_scale: float) -> None:
        params, moments = self._ensure_eval_buffers()
        self._dispatch(self._k.adam, "ppisp_eval_adam",
            thread_count=[PPISP_PARAMS, 1, 1],
            params=params.storage, moments=moments.storage, gradients=self._r.gradients.storage,
            view_slot=0, num_views=1, inv_pixels=self._inv_pixels,
            lr_scale=float(lr_scale), visit=visit, anchor_mean=0)
