# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training pipeline: composes the GPU components and records one training step."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.compute.execution import SEED_AOS_STRIDE
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.densify.morton import MortonReorder
from trainer.backend.densify.opacity import OpacityReset
from trainer.backend.densify.removal import RemovalPruner
from trainer.backend.densify.simple_densifier import SimpleDensifier
from trainer.backend.densify.statistics import DensifyStatistics
from trainer.backend.densify.structure_densifier import StructureDensifier
from trainer.backend.memory import buffers
from trainer.backend.memory.arena import ArenaCommitter
from trainer.backend.memory.primitive_io import PrimitiveIO, gaussian_records
from trainer.backend.optimize.adam import AdamOptimizer
from trainer.backend.optimize.regularization import Regularizer
from trainer.backend.render.backward import RasterBackward
from trainer.backend.render.losses import ImageLoss
from trainer.backend.render.mip_filter import MipFilter
from trainer.backend.render.ppisp import Ppisp
from trainer.backend.render.rasterizer import Rasterizer
from trainer.backend.render.stbn_mask import StbnMask
from trainer.backend.render.targets import TargetImages
from trainer.common.sh import sh_degree_from_rest_floats, sh_rest_coeffs
from trainer.config.config import (
    AdamLRs,
    AppearanceConfig,
    IterationContextualVariables,
    LossConfig,
    OptimizerConfig,
    RasterConfig,
    RegularizationConfig,
    StbnConfig,
    StructureConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _module_for_reflection(device: spy.Device,
                           session: spy.SlangSession | None = None) -> spy.Module:
    """The shared-layout module whose struct types size the buffers (bf16 Adam changes them)."""
    session = device.slang_session if session is None else session
    return spy.Module(session.load_module(str(SHADERS_DIR / "common" / "types.slang")))


def default_sort_pairs(max_splats: int, viewer_only: bool = False) -> int:
    """Sort-pair capacity for ``max_splats``; pairs past it are dropped (and counted)."""
    if viewer_only:
        return min(12_000_000, max(2_000_000, max_splats * 6))
    # A splat may overlap many tiles even when the population fits its growth budget.
    return max(buffers.DEFAULT_MAX_SORT_PAIRS, max_splats * 6)


def resolve_fast_modes(
    device: spy.Device,
    raster_config: RasterConfig,
    regularization_config: RegularizationConfig,
    stbn_config: StbnConfig,
    *,
    use_persplat_backward: bool = True,
    use_flat_bucket_backward: bool = True,
) -> tuple[bool, bool, bool]:
    """Return ``(fast_backward, coopmat_backward, fused_backward_adam)`` supported on ``device``."""
    fast_backward = (
        bool(raster_config.fast_backward)
        and use_persplat_backward
        and use_flat_bucket_backward
        and not stbn_config.enabled
        and device.has_feature(spy.Feature.atomic_float)
        and device.has_feature(spy.Feature.half)
    )
    coopmat_backward = (
        fast_backward
        and bool(raster_config.coopmat_backward)
        and device.has_feature(spy.Feature.cooperative_matrix)
    )
    fused_backward_adam = (
        fast_backward
        and bool(raster_config.fused_backward_adam)
        and regularization_config.opacity_weight == 0.0
        and regularization_config.scale_weight == 0.0
    )
    return fast_backward, coopmat_backward, fused_backward_adam


def estimate_pipeline_bytes(module: spy.Module, *, max_splats: int, width: int,
                            height: int, sh_degree: int, structure_aware: bool = False,
                            viewer_only: bool = False, max_sort_pairs: int | None = None,
                            ppisp_view_count: int = 0, ssim_window: int = 11,
                            structure_probes: bool = False,
                            fast_backward: bool = False,
                            fused_backward_adam: bool = False,
                            batch_grad_accum: bool = False,
                            ema_tail: bool = False) -> int:
    """Base GPU bytes a pipeline of this shape allocates (no GPU work)."""
    sizes = {"max_splats": max_splats, "width": width, "height": height,
             "max_sort_pairs": max_sort_pairs or default_sort_pairs(max_splats, viewer_only),
             "sh_rest_floats": sh_rest_coeffs(sh_degree) * 3}
    if not viewer_only:
        sizes["structure_aware"] = structure_aware
        sizes["ppisp_view_count"] = ppisp_view_count
        sizes["ssim_window"] = ssim_window
        sizes["structure_probes"] = structure_probes
        sizes["fast_backward"] = fast_backward
        sizes["fused_backward_adam"] = fused_backward_adam
        sizes["batch_grad_accum"] = batch_grad_accum
        sizes["ema_tail"] = ema_tail
    return buffers.estimate_allocation_bytes(module, viewer_only=viewer_only, **sizes)


class TrainingPipeline:
    """Owns the GPU resources and components of one scene at one resolution.

    ``viewer_only`` builds just the forward path, for the live viewer. ``slang_session``
    carries the shader specialization (default: the device's own).
    """

    def __init__(
        self,
        device: spy.Device,
        width: int,
        height: int,
        max_splats: int = 500_000,
        max_sort_pairs: int | None = None,
        gpu_lock: contextlib.AbstractContextManager | None = None,
        raster_config: RasterConfig | None = None,
        loss_config: LossConfig | None = None,
        regularization_config: RegularizationConfig | None = None,
        appearance_config: AppearanceConfig | None = None,
        stbn_config: StbnConfig | None = None,
        viewer_only: bool = False,
        initial_state: dict | None = None,
        use_persplat_backward: bool = True,
        use_flat_bucket_backward: bool = True,
        densify_mode: DensificationMode = DensificationMode.SIMPLE,
        slang_session: spy.SlangSession | None = None,
        ppisp_views: Sequence[int] = (),
        optimizer_config: OptimizerConfig | None = None,
        structure_config: StructureConfig | None = None,
        batch_grad_accum: bool = False,
    ) -> None:
        self.device = device
        self.slang_session = device.slang_session if slang_session is None else slang_session
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.runtime = GpuRuntime(device, self.gpu_lock)
        self.commands = CommandRecorder(self.runtime)
        self.kernels = KernelLibrary(device, self.slang_session)
        self.width = width
        self.height = height
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only)
        self.viewer_only = viewer_only
        self.shared_data_module = _module_for_reflection(device, self.slang_session)

        if raster_config is None and initial_state and "mip_kernel_size" in initial_state:
            raster_config = RasterConfig(mip_enabled=True, kernel_size=initial_state["mip_kernel_size"])
        raster_config = raster_config or RasterConfig()
        if viewer_only and raster_config.cluster_cull:
            raster_config = replace(raster_config, cluster_cull=False)
        self.raster_config = raster_config
        self.loss_config = loss_config or LossConfig()
        self.regularization_config = regularization_config or RegularizationConfig()
        self.optimizer_config = optimizer_config or OptimizerConfig()
        self.structure_config = structure_config or StructureConfig()
        rest = (initial_state or {}).get("features_rest")
        if appearance_config is None and rest is not None and "active_sh_degree" in initial_state:
            appearance_config = AppearanceConfig(sh_degree=sh_degree_from_rest_floats(rest.shape[1]))
        self.appearance_config = appearance_config or AppearanceConfig()
        self.stbn_config = stbn_config or StbnConfig()
        self.use_persplat_backward = use_persplat_backward
        self.use_flat_bucket_backward = use_flat_bucket_backward
        if not viewer_only and self.raster_config.fused_binning and not self.use_persplat_backward:
            raise ValueError(
                "fused_binning requires use_persplat_backward=True "
                "(per-pixel backward reads projected_2d which fused binning skips when write_structure_data=0)"
            )
        self._sh_rest_floats = sh_rest_coeffs(self.appearance_config.sh_degree) * 3
        self._structure_aware = densify_mode == DensificationMode.STRUCTURE_AWARE
        self._structure_probes = self._structure_aware and self.structure_config.probe_splitting
        if viewer_only:
            self._fast_backward = self._coopmat_backward = self._fused_backward_adam = False
        else:
            self._fast_backward, self._coopmat_backward, self._fused_backward_adam = resolve_fast_modes(
                device, self.raster_config, self.regularization_config, self.stbn_config,
                use_persplat_backward=self.use_persplat_backward,
                use_flat_bucket_backward=self.use_flat_bucket_backward,
            )
            if self.raster_config.fast_backward and not self._fast_backward:
                print("[fast-backward] unsupported for this run/device; falling back to per-bucket backward")
            if self.raster_config.coopmat_backward and not self._coopmat_backward:
                print("[coopmat-backward] unsupported for this run/device; using WaveActiveSum fast backward")
            if self.raster_config.fused_backward_adam and not self._fused_backward_adam:
                print("[fused-backward-adam] requires --fast-backward and zero opacity/scale reg; using separate passes")
        self._ppisp_views = () if viewer_only else tuple(ppisp_views)
        self._batch_grad_accum = bool(batch_grad_accum) and not viewer_only
        self._ema_tail = (self.optimizer_config.ema_decay > 0.0) and not viewer_only

        self.stbn = (StbnMask.disabled(device) if viewer_only
                     else StbnMask.for_config(device, self.stbn_config))
        self.buffers = self._allocate()
        self._build_components()

        # Render state of the last training step; renders outside one inherit it.
        self.active_sh_degree = 0
        self.extinction_hardness = 1.0

        if initial_state is not None:
            self.load_snapshot(**initial_state)
            if not self.viewer_only:
                self.optimizer.zero_grad()
                self.densify_stats.clear()
        elif self.ppisp is not None:
            self.ppisp.reset()
        if self.structure_densifier is not None:
            self.structure_densifier.clear_scores()
        if self._fast_backward and self.buffers.gradients.seed_aos is not None:
            count = self.max_splats * SEED_AOS_STRIDE
            with self.commands.recording("clear_seed_aos"):
                self.commands.dispatch(
                    self.kernels.kernel(*AdamOptimizer.KERNELS["clear_uint"]),
                    "clear_seed_aos",
                    thread_count=[count, 1, 1],
                    buffer=self.buffers.gradients.seed_aos.storage,
                    count=count,
                )
        self._all_visible = self.buffers.all_visible

    def _allocation_sizes(self) -> dict:
        sizes = dict(max_splats=self.max_splats, width=self.width, height=self.height,
                     max_sort_pairs=self.max_sort_pairs, sh_rest_floats=self._sh_rest_floats)
        if not self.viewer_only:
            sizes["structure_aware"] = self._structure_aware
            sizes["ppisp_view_count"] = len(self._ppisp_views)
            sizes["ssim_window"] = 11 if self.loss_config.needs_ssim_maps else 3
            sizes["structure_probes"] = self._structure_probes
            sizes["fast_backward"] = self._fast_backward
            sizes["fused_backward_adam"] = self._fused_backward_adam
            sizes["batch_grad_accum"] = self._batch_grad_accum
            sizes["ema_tail"] = self._ema_tail
        return sizes

    def _allocate(self) -> buffers.GaussianBuffers:
        sizes = self._allocation_sizes()
        planned = buffers.estimate_allocation_bytes(
            self.shared_data_module, viewer_only=self.viewer_only, **sizes)
        role = "viewer" if self.viewer_only else "trainer"
        print(f"[memory] {role} base GPU resources: {planned / 1024**3:.2f} GiB "
              "(sampler resources and driver overhead excluded)")
        allocate = buffers.allocate_viewer if self.viewer_only else buffers.allocate
        return allocate(device=self.device, shared_data_module=self.shared_data_module, **sizes)

    def _build_components(self) -> None:
        b, commands, kernels = self.buffers, self.commands, self.kernels
        capacity = self.max_splats
        self.scan = PrefixScan(commands, kernels, b.scan)
        self.sort = RadixSort(commands, kernels, b.sort)
        self.primitives = PrimitiveIO(commands, kernels, b.primitive, capacity, b.sh)
        self.rasterizer = Rasterizer(
            self.device, commands, kernels, primitive=b.primitive, raster=b.raster,
            sh=b.sh, scan=self.scan, sort=self.sort, config=self.raster_config,
            width=self.width, height=self.height, num_tiles_x=b.num_tiles_x,
            num_tiles_y=b.num_tiles_y, capacity=capacity,
            fast_forward=self._fast_backward)
        self.targets = self.loss = self.backward = self.regularizer = None
        self.optimizer = self.densify_stats = self.mip_filter = self.opacity_reset = None
        self.simple_densifier = self.structure_densifier = self.morton = None
        self.removal_pruner = None
        self.ppisp = None
        if self.viewer_only:
            return

        visible = b.raster.cluster_visible
        self.targets = TargetImages(self.device, commands, b.loss.target_image,
                                    self.width, self.height)
        self.loss = ImageLoss(commands, kernels, resources=b.loss, width=self.width,
                              height=self.height, config=self.loss_config)
        if b.ppisp is not None:
            self.ppisp = Ppisp(commands, kernels, resources=b.ppisp, width=self.width,
                              height=self.height, views=self._ppisp_views)
        self.backward = RasterBackward(
            commands, kernels, rasterizer=self.rasterizer, primitive=b.primitive,
            raster=b.raster, backward=b.backward, gradients=b.gradients,
            image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
            scan=self.scan, capacity=capacity, max_sort_pairs=self.max_sort_pairs,
            per_splat=self.use_persplat_backward, per_bucket=self.use_flat_bucket_backward,
            stbn_compacted=self.stbn_config.backward_compacted,
            fast_backward=self._fast_backward,
            coopmat_backward=self._coopmat_backward)
        self.regularizer = Regularizer(
            commands, kernels, primitive=b.primitive, gradients=b.gradients,
            cluster_visible=visible, config=self.regularization_config, capacity=capacity)
        self.optimizer = AdamOptimizer(
            commands, kernels, primitive=b.primitive, adam=b.adam, gradients=b.gradients,
            sh=b.sh, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height, config=self.optimizer_config,
            ema_tail=b.ema_tail)
        self.densify_stats = DensifyStatistics(
            commands, kernels, primitive=b.primitive, resources=b.densification,
            gradients=b.gradients, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height)
        self.mip_filter = MipFilter(self.device, commands, kernels, primitive=b.primitive,
                                    resources=b.mip, capacity=capacity)
        self.opacity_reset = OpacityReset(commands, kernels, primitive=b.primitive,
                                          adam=b.adam, capacity=capacity)
        arena = ArenaCommitter(commands, kernels, b.densification.scratch_arena, capacity)
        self.simple_densifier = SimpleDensifier(
            commands, kernels, primitive=b.primitive, adam=b.adam,
            resources=b.densification, eta=b.eta, sh=b.sh, scan=self.scan, arena=arena,
            width=self.width, height=self.height, capacity=capacity,
            structure=b.structure)
        if b.eta is not None:
            self.structure_densifier = StructureDensifier(
                commands, kernels, primitive=b.primitive, adam=b.adam,
                resources=b.densification, eta=b.eta, split=b.structure,
                gradients=b.gradients, raster=b.raster, sh=b.sh, scan=self.scan,
                arena=arena, opacity=self.opacity_reset, width=self.width,
                height=self.height, capacity=capacity,
                optimizer_beta2=self.optimizer_config.beta2)
        self.morton = MortonReorder(
            commands, kernels, primitive=b.primitive, adam=b.adam, eta=b.eta, sh=b.sh,
            sort=self.sort, scan=self.scan, arena=arena, capacity=capacity,
            structure=b.structure)
        self.removal_pruner = RemovalPruner(
            commands, kernels, rasterizer=self.rasterizer, raster=b.raster,
            scores=b.densification.blend_weight, primitives=self.primitives,
            densifier=self.simple_densifier, capacity=capacity)

    @property
    def last_submit_id(self) -> int:
        return self.commands.last_submit_id

    @property
    def iteration(self) -> int:
        """Adam step count; densification uses it as a decorrelation seed."""
        return self.optimizer.step_count if self.optimizer is not None else 0

    @property
    def stbn_slices(self) -> int:
        """Temporal period of the mask; per-camera visit counters wrap at it."""
        return self.stbn.slices

    def set_active_sh_degree(self, degree: int) -> None:
        self.active_sh_degree = max(0, min(int(degree), self.appearance_config.sh_degree))

    def set_extinction_hardness(self, hardness: float) -> None:
        self.extinction_hardness = float(hardness)

    def _current_render_state(self) -> IterationContextualVariables:
        return IterationContextualVariables(hardness_value=self.extinction_hardness,
                                            sh_degree=self.active_sh_degree)

    def _stbn_kwargs(self, contextual: IterationContextualVariables | None) -> dict:
        return self.stbn.step_kwargs(contextual.contextual_stbn if contextual is not None else None)

    def load_snapshot(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, features_rest: np.ndarray | None = None,
                      natural_vignetting: float = 0.0, filter_3d: np.ndarray | None = None,
                      mip_kernel_size: float | None = None, active_sh_degree: int | None = None,
                      opacity_logits: np.ndarray | None = None, *, reset_optimizer: bool = True) -> None:
        """Replace all primitives. Offline rendering can skip resetting unused optimizer buffers."""
        self.rasterizer.natural_vignetting = natural_vignetting
        if filter_3d is not None:
            self.buffers.primitive.filter_3d.storage.copy_from_numpy(np.ascontiguousarray(filter_3d))
        if active_sh_degree is not None:
            self.set_active_sh_degree(active_sh_degree)
        self.set_gaussians(means, log_scales, rot_quats, opacities, color_logits, opacity_logits)
        if not self.viewer_only and reset_optimizer:
            self.optimizer.clear_state()
            self.optimizer.reset()
            if self.ppisp is not None:
                self.ppisp.reset()
        if self.buffers.sh_enabled:
            if (not self.viewer_only and reset_optimizer) or features_rest is None:
                self.primitives.clear_features_rest()
            self.primitives.write_features_rest(features_rest)

    def set_gaussians(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, opacity_logits: np.ndarray | None = None) -> None:
        """Upload primitives without touching optimizer state (valid on the viewer)."""
        records = gaussian_records(
            self.primitives.dtype, means=means, log_scales=log_scales,
            rot_quats=rot_quats, opacities=opacities, color_logits=color_logits)
        if opacity_logits is not None:
            records["opacity"] = opacity_logits
        self.primitives.write(records)
        if hasattr(self, "rasterizer") and self.rasterizer is not None:
            self.rasterizer.invalidate_cluster_aabbs()

    def resize(self, max_splats: int, max_sort_pairs: int | None = None) -> None:
        """Re-allocate a render-only pipeline for ``max_splats``; contents are lost."""
        assert self.viewer_only, "resizing a training pipeline would drop its state"
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only=True)
        # Release the old set first so both never coexist in VRAM.
        self.buffers = self.scan = self.sort = self.primitives = self.rasterizer = None
        self.buffers = buffers.allocate_viewer(
            device=self.device, shared_data_module=self.shared_data_module,
            **self._allocation_sizes())
        self._build_components()

    def on_hot_reload(self) -> None:
        """Refresh the reflection module after ``device.reload_all_programs()``."""
        self.shared_data_module = _module_for_reflection(self.device, self.slang_session)

    def record_forward(self, camera: Camera, contextual: IterationContextualVariables) -> None:
        config = self.raster_config
        compact = config.compact_box_mult
        if config.compact_box_until and self.iteration >= config.compact_box_until:
            compact = 1.0
        emit_active_bits = (
            self._batch_grad_accum
            or (self._fused_backward_adam and self.optimizer_config.sparse_adam)
        )
        self.rasterizer.record(camera, contextual, compact_box_mult=compact,
                               emit_active_bits=emit_active_bits)

    def record_loss(self, contextual: IterationContextualVariables, *,
                    rendered: spy.Texture | None = None) -> None:
        self.targets.flush()
        self.loss.record(rendered=self.buffers.raster.output_image if rendered is None else rendered,
                         target=self.targets.active,
                         stbn_kwargs=self._stbn_kwargs(contextual), iteration=self.iteration,
                         image_size=(self.rasterizer.width, self.rasterizer.height))

    def _record_structure_accum(self, contextual: IterationContextualVariables,
                                *, use_seed_aos: bool = False) -> None:
        variables = contextual.densification_variables
        if variables is not None and variables.structure_tensor_texture is not None:
            structure = variables.structure_tensor_texture
            if not isinstance(structure, spy.Texture):
                structure = self.targets.structure_texture(structure)
            kwargs = dict(variables.structure_kwargs or {})
            if kwargs.get("pass_idx") is None:
                kwargs["pass_idx"] = self.iteration
            with self.commands.marker_group("structure_accum"):
                self.structure_densifier.accumulate_scores(
                    structure, self.rasterizer.camera_buffer,
                    loss_gradient=self.buffers.loss.image_gradient,
                    eta_high_threshold=self.structure_config.eta_high_threshold,
                    eta_low_threshold=self.structure_config.eta_low_threshold,
                    probe_radius=self.structure_config.probe_radius,
                    use_seed_aos=use_seed_aos,
                    **kwargs)

    def record_backward(self, contextual: IterationContextualVariables) -> None:
        self.backward.record(contextual, self._stbn_kwargs(contextual))
        self._record_structure_accum(contextual)
        if self.backward.tracks_screen_gradient(contextual):
            with self.commands.marker_group("accumulate_iter"):
                self.densify_stats.accumulate((self.rasterizer.width, self.rasterizer.height))

    def train_step(self, camera: Camera, *, lrs: AdamLRs,
                   contextual: IterationContextualVariables | None = None) -> None:
        """Forward, loss, backward, regularization and Adam in one submit."""
        if contextual is None:
            contextual = self._current_render_state()
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        step = self.iteration
        ppisp = self.ppisp
        slot = ppisp.slot(contextual.ppisp_view_index, step) if ppisp is not None else None
        pixels = camera.image_size[0] * camera.image_size[1]
        if slot is not None:
            ppisp.set_image_size(*camera.image_size)
        output = self.buffers.raster.output_image
        gradient = self.buffers.loss.image_gradient
        group = self.commands.marker_group
        with self.commands.recording("train_step"):
            with group("forward"):
                self.record_forward(camera, contextual)
            with group("loss"):
                rendered = ppisp.record_forward(output, slot) if slot is not None else output
                self.record_loss(contextual, rendered=rendered)
            if self._fused_backward_adam and slot is None:
                variables = contextual.densification_variables
                with group("backward"):
                    self.backward.record_blend_only(contextual, self._stbn_kwargs(contextual))
                    self._record_structure_accum(contextual, use_seed_aos=True)
                with group("adam"):
                    self.optimizer.record_fused_backward_step(
                        lrs, contextual.sh_degree,
                        camera_buffer=self.rasterizer.camera_buffer,
                        filter_3d=self.buffers.primitive.filter_3d,
                        densification=self.buffers.densification,
                        raster_config=self.raster_config,
                        track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                        track_blend_weight=(variables is not None and variables.track_blend_weight),
                        frame_dim=camera.image_size,
                        pixels_per_step=pixels,
                        opacity_entropy_weight=contextual.opacity_entropy_weight,
                        scale_reg_decoupled=contextual.scale_reg_decoupled,
                        active_bits=self.buffers.raster.tile_count_by_depth,
                        use_active_bits=(
                            self.optimizer_config.sparse_adam
                            and self.rasterizer.last_used_fused_binning
                        ),
                    )
            else:
                with group("backward"):
                    if slot is not None:
                        ppisp.record_backward(output, gradient, slot)
                    self.record_backward(contextual)
                with group("regularization"):
                    self.regularizer.record(scale=pixels / (self.width * self.height))
                with group("adam"):
                    self.optimizer.record(lrs, contextual.sh_degree, pixels_per_step=pixels,
                                          opacity_entropy_weight=contextual.opacity_entropy_weight,
                                          scale_reg_decoupled=contextual.scale_reg_decoupled)
                    if slot is not None:
                        ppisp.record_step(slot, step, update=lrs.color != 0.0)

    def train_step_batch_view(
        self, camera: Camera, *, lrs: AdamLRs,
        contextual: IterationContextualVariables,
        first_view: bool, last_view: bool, total_pixels: float,
    ) -> None:
        """One view of a multi-view batch: accumulate grads, run Adam on last_view."""
        assert self._batch_grad_accum and self._fast_backward and self._all_visible is not None
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        variables = contextual.densification_variables
        group = self.commands.marker_group
        with self.commands.recording("train_step_batch_view"):
            with group("forward"):
                self.record_forward(camera, contextual)
            with group("loss"):
                self.record_loss(contextual, rendered=self.buffers.raster.output_image)
            with group("backward"):
                self.backward.record_blend_only(contextual, self._stbn_kwargs(contextual))
                self._record_structure_accum(contextual, use_seed_aos=True)
            self.optimizer.accum_batch_view(
                contextual.sh_degree,
                camera_buffer=self.rasterizer.camera_buffer,
                filter_3d=self.buffers.primitive.filter_3d,
                densification=self.buffers.densification,
                raster_config=self.raster_config,
                track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                track_blend_weight=(variables is not None and variables.track_blend_weight),
                frame_dim=camera.image_size,
                first_view=first_view,
                active_bits=self.buffers.raster.tile_count_by_depth,
                use_active_bits=self.rasterizer.last_used_fused_binning,
            )
            if last_view:
                with group("adam"):
                    self.optimizer.record(
                        lrs, contextual.sh_degree,
                        pixels_per_step=total_pixels,
                        opacity_entropy_weight=contextual.opacity_entropy_weight,
                        scale_reg_decoupled=contextual.scale_reg_decoupled,
                        cluster_visible_override=self._all_visible,
                    )

    def rasterize(self, camera: Camera,
                  contextual: IterationContextualVariables | None = None) -> None:
        if contextual is None:
            contextual = self._current_render_state()
        self.rasterizer.record(camera, contextual)

    def render(self, camera: Camera) -> None:
        with self.commands.recording("render"):
            self.rasterize(camera)
        self.runtime.wait_for_idle()

    def read_output_image(self) -> np.ndarray:
        with self.gpu_lock:
            return self.buffers.raster.output_image.to_numpy()[:self.rasterizer.height, :self.rasterizer.width]

    def read_bin_debug(self) -> tuple[np.ndarray, np.ndarray, int, int]:
        r = self.buffers.raster
        with self.gpu_lock:
            starts = r.tile_start.to_numpy().view(np.uint32)
            ends = r.tile_end.to_numpy().view(np.uint32)
            overlap = r.gaussian_count_per_pixel.to_numpy().view(np.uint32)
        n = self.rasterizer.num_tiles
        tile_counts = np.clip(ends[:n].astype(np.int64) - starts[:n].astype(np.int64),
                              0, None).astype(np.uint32)
        return (tile_counts, overlap.reshape(self.height, self.width)[:self.rasterizer.height, :self.rasterizer.width],
                self.rasterizer.num_tiles_x, self.rasterizer.num_tiles_y)
