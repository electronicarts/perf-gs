# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trainer.backend.compute.execution import SEED_AOS_STRIDE
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    AdamResources,
    GradientResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from trainer.common.sh import sh_rest_coeffs

from trainer.config.config import OptimizerConfig

if TYPE_CHECKING:
    import slangpy as spy

    from trainer.config.config import AdamLRs


class AdamOptimizer(ComputePass):
    """Owns the Adam dispatches, the moments and the bias-correction step count."""

    KERNELS = {
        "prepare_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "adam": ("optimizers/adam.slang", "adamStep"),
        "adam_rest": ("optimizers/adam.slang", "adamStepRest"),
        "clear_state": ("optimizers/grad_utils.slang", "clearAdamState"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
        "fused_backward_adam": ("optimizers/fused_backward_adam.slang", "fusedBackwardStepAdam"),
        "fused_backward_adam_sh": ("optimizers/fused_backward_adam.slang", "fusedBackwardStepAdamSH"),
        "accum_batch_grads": ("optimizers/accum_batch_grads.slang", "accumBatchViewGrads"),
        "accum_batch_grads_sh": ("optimizers/accum_batch_grads.slang", "accumBatchViewGradsSH"),
    }

    EMA_KERNELS = {
        "ema_update": ("optimizers/ema_tail.slang", "emaUpdate"),
        "ema_commit": ("optimizers/ema_tail.slang", "emaCommit"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 gradients: GradientResources, sh: SphericalHarmonicsResources | None,
                 cluster_visible: spy.NDBuffer, capacity: int,
                 width: int, height: int,
                 config: OptimizerConfig | None = None,
                 ema_tail: spy.NDBuffer | None = None) -> None:
        extra = (self.EMA_KERNELS,) if ema_tail is not None else ()
        super().__init__(commands, kernels, extra_kernels=extra)
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._ema_tail = ema_tail
        self._capacity = capacity
        self._pixels = float(width * height)
        self.config = config or OptimizerConfig()
        self.step_count = 0

    def reset(self) -> None:
        self.step_count = 0

    def record(self, lrs: AdamLRs, sh_degree: int, *,
               pixels_per_step: float | None = None,
               opacity_entropy_weight: float | None = None,
               scale_reg_decoupled: float | None = None,
               cluster_visible_override=None) -> None:
        cfg = self.config
        pixels = self._pixels if pixels_per_step is None else pixels_per_step
        w_entropy = cfg.opacity_entropy if opacity_entropy_weight is None else opacity_entropy_weight
        w_scale = cfg.scale_reg_decoupled if scale_reg_decoupled is None else scale_reg_decoupled
        vis_buf = (cluster_visible_override.storage
                   if cluster_visible_override is not None
                   else self._cluster_visible.storage)
        self.step_count += 1
        bc1 = 1.0 - cfg.beta1 ** float(self.step_count)
        bc2 = 1.0 - cfg.beta2 ** float(self.step_count)
        count = self._primitive.active_count
        args = self._adam.dispatch_args

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.adam, "adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                **self._gradients.param_kwargs(),
                cluster_visible=vis_buf,
                cfg={
                    "lr_mean": lrs.mean,
                    "lr_scale": lrs.scale,
                    "lr_rot": lrs.rot,
                    "lr_opacity": lrs.opacity,
                    "lr_color": lrs.color,
                    "bias_correction1": bc1,
                    "bias_correction2": bc2,
                    "beta1": cfg.beta1,
                    "beta2": cfg.beta2,
                    "eps": cfg.eps,
                    "w_opacity_entropy": float(w_entropy),
                    "w_scale_decoupled": float(w_scale),
                    "step": self.step_count,
                },
                pixels_per_step=pixels)

        if self._sh is None:
            return
        rest_floats = self._sh.rest_floats
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        with self._marker_group("adam_rest"):
            self._dispatch_indirect(self._k.adam_rest, "adam_rest", args,
                features_rest=self._sh.features_rest.storage,
                features_rest_grad=self._sh.features_rest_grad.storage,
                adam_rest=self._sh.adam_rest.storage,
                num_gaussians_counter=count.storage,
                cluster_visible=vis_buf,
                lr_rest=lrs.sh_rest,
                bias_correction1=bc1,
                bias_correction2=bc2,
                beta1=cfg.beta1,
                beta2=cfg.beta2,
                eps=cfg.eps,
                pixels_per_step=pixels,
                rest_floats=rest_floats,
                active_rest_floats=active_rest,
                max_splats=self._capacity,
                step=self.step_count)

    def record_fused_backward_step(
        self, lrs: AdamLRs, sh_degree: int, *,
        camera_buffer, filter_3d, densification,
        raster_config, track_screen_grad: bool, track_blend_weight: bool,
        frame_dim: tuple[int, int],
        pixels_per_step: float,
        opacity_entropy_weight: float,
        scale_reg_decoupled: float,
        active_bits=None,
        use_active_bits: bool = False,
    ) -> None:
        """Fused projectionBackwardAoS + shBackward + accumulateIter + adamStep + adamStepRest."""
        assert self._gradients.seed_aos is not None
        cfg = self.config
        self.step_count += 1
        bc1 = 1.0 - cfg.beta1 ** float(self.step_count)
        bc2 = 1.0 - cfg.beta2 ** float(self.step_count)
        count = self._primitive.active_count
        args = self._adam.dispatch_args
        rest_floats = self._sh.rest_floats if self._sh is not None else 0
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if (self._sh is not None and sh_degree) else 0
        fw, fh = frame_dim
        base_pixels = float(self._pixels)
        pixel_scale = base_pixels / float(max(fw * fh, 1))

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)

        fused_cfg = {
            "lr_mean": lrs.mean,
            "lr_scale": lrs.scale,
            "lr_rot": lrs.rot,
            "lr_opacity": lrs.opacity,
            "lr_color": lrs.color,
            "lr_rest": lrs.sh_rest,
            "bias_correction1": bc1,
            "bias_correction2": bc2,
            "beta1": cfg.beta1,
            "beta2": cfg.beta2,
            "eps": cfg.eps,
            "w_opacity_entropy": float(opacity_entropy_weight),
            "w_scale_decoupled": float(scale_reg_decoupled),
            "pixels_per_step": float(pixels_per_step),
            "frame_dim": [float(fw), float(fh)],
            "pixel_scale": float(pixel_scale),
            "mip_enabled": 1 if raster_config.mip_enabled else 0,
            "kernel_size": float(raster_config.kernel_size),
            "track_screen_grad": 1 if track_screen_grad else 0,
            "track_blend_weight": 1 if track_blend_weight else 0,
            "active_sh_degree": int(sh_degree),
            "rest_floats": int(rest_floats),
            "active_rest_floats": int(active_rest),
            "max_splats": int(self._capacity),
            "step": int(self.step_count),
            "sparse_adam": 1 if cfg.sparse_adam else 0,
            "use_active_bits": 1 if (use_active_bits and cfg.sparse_adam and active_bits is not None) else 0,
        }
        common = dict(
            gaussians=self._primitive.values.storage,
            adam_state=self._adam.state.storage,
            num_gaussians_counter=count.storage,
            camera=camera_buffer,
            seed_aos=self._gradients.seed_aos.storage,
            filter_3D=filter_3d.storage,
            grad_mean_2d_mag_accum=densification.grad_mean_2d_mag.storage,
            visibility_count_accum=densification.visibility_count.storage,
            blend_weight_accum=densification.blend_weight.storage,
            cluster_visible=self._cluster_visible.storage,
            active_bits=(active_bits.storage if active_bits is not None else self._cluster_visible.storage),
            cfg=fused_cfg,
        )
        with self._marker_group("fused_backward_adam"):
            if self._sh is not None:
                self._dispatch_indirect(
                    self._k.fused_backward_adam_sh, "fused_backward_adam_sh", args,
                    features_rest=self._sh.features_rest.storage,
                    adam_rest=self._sh.adam_rest.storage,
                    **common)
            else:
                self._dispatch_indirect(
                    self._k.fused_backward_adam, "fused_backward_adam", args,
                    **common)

    def accum_batch_view(
        self, sh_degree: int, *,
        camera_buffer, filter_3d, densification,
        raster_config, track_screen_grad: bool, track_blend_weight: bool,
        frame_dim: tuple[int, int], first_view: bool,
        active_bits=None, use_active_bits: bool = False,
    ) -> None:
        """Accumulate one view's seed_aos into grad_params (+ features_rest_grad)."""
        assert self._gradients.seed_aos is not None
        count = self._primitive.active_count
        args = self._adam.dispatch_args
        fw, fh = frame_dim
        pixel_scale = float(self._pixels) / float(max(fw * fh, 1))
        self._dispatch(self._k.prepare_args, "accum_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        common = dict(
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=count.storage,
            camera=camera_buffer,
            seed_aos=self._gradients.seed_aos.storage,
            filter_3D=filter_3d.storage,
            grad_mean_2d_mag_accum=densification.grad_mean_2d_mag.storage,
            visibility_count_accum=densification.visibility_count.storage,
            blend_weight_accum=densification.blend_weight.storage,
            **self._gradients.param_kwargs(),
            cluster_visible=self._cluster_visible.storage,
            active_bits=(active_bits.storage if active_bits is not None else self._cluster_visible.storage),
            mip_enabled=1 if raster_config.mip_enabled else 0,
            kernel_size=float(raster_config.kernel_size),
            track_screen_grad=1 if track_screen_grad else 0,
            track_blend_weight=1 if track_blend_weight else 0,
            frame_dim=[float(fw), float(fh)],
            pixel_scale=float(pixel_scale),
            use_active_bits=1 if (use_active_bits and active_bits is not None) else 0,
            max_splats=int(self._capacity),
        )
        with self._marker_group("accum_batch_grads"):
            if self._sh is not None:
                self._dispatch_indirect(
                    self._k.accum_batch_grads_sh, "accum_batch_grads_sh", args,
                    features_rest=self._sh.features_rest.storage,
                    features_rest_grad=self._sh.features_rest_grad.storage,
                    active_sh_degree=int(sh_degree),
                    rest_floats=int(self._sh.rest_floats),
                    first_view=1 if first_view else 0,
                    **common)
            else:
                self._dispatch_indirect(
                    self._k.accum_batch_grads, "accum_batch_grads", args,
                    **common)

    def record_ema_update(self, *, decay: float, init_only: bool) -> None:
        """Update the post-densify EMA tail buffer for (opacity, log_scale)."""
        assert self._ema_tail is not None
        self._dispatch(
            self._k.ema_update, "ema_update",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            ema_buf=self._ema_tail.storage,
            decay=float(decay),
            init_only=1 if init_only else 0,
            max_splats=self._capacity,
        )

    def record_ema_commit(self) -> None:
        """Write averaged (opacity, log_scale) from the EMA tail buffer back to gaussians."""
        assert self._ema_tail is not None
        self._dispatch(
            self._k.ema_commit, "ema_commit",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            ema_buf=self._ema_tail.storage,
            max_splats=self._capacity,
        )

    def clear_state(self) -> None:
        """Zero every moment (after a wholesale parameter replacement)."""
        self._dispatch(self._k.clear_state, "clear_adam_state",
            thread_count=[self._capacity, 1, 1],
            adam_state=self._adam.state.storage,
            max_splats=self._capacity)
        if self._sh is not None:
            count = self._capacity * self._sh.moment_planes
            self._dispatch(self._k.clear_uint, "clear_adam_rest",
                thread_count=[count, 1, 1],
                buffer=self._sh.adam_rest.storage, count=count)

    def zero_grad(self) -> None:
        """Zero the parameter gradients and 2D seeds, for isolated forward/backward probes.

        Training steps never need it: projection and Adam reset what they consume.
        """
        for buffer in (*self._gradients.params.values(), *self._gradients.seeds.values()):
            buf_len = int(buffer.shape[0])
            self._dispatch(self._k.clear_grad, "grad_clear",
                thread_count=[buf_len, 1, 1],
                grad_buffer=buffer.storage,
                max_splats=buf_len)
        if self._gradients.seed_aos is not None:
            count = self._capacity * SEED_AOS_STRIDE
            self._dispatch(self._k.clear_uint, "seed_aos_clear",
                thread_count=[count, 1, 1],
                buffer=self._gradients.seed_aos.storage,
                count=count)
