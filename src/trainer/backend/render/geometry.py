# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU compute passes for rendered expected-depth, surface-normal, and curvature
supervision (DRGSplat), plus live viewport visualization of rendered depth and normals."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.execution import TILE_AREA, TILE_HEIGHT, TILE_WIDTH
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    BackwardResources,
    GeometryResources,
    GradientResources,
    PrimitiveStorage,
    RasterResources,
)
from trainer.backend.render.rasterizer import Rasterizer
from trainer.common.geometry_math import pack_geometry_target
from trainer.config.config import GeometrySupervisionConfig
from trainer.config.config_types import VisualizationMode
from trainer.data.dataset import Camera

_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
_BUFFER_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access


class GeometryTargets:
    """Per-view ``(depth, confidence, oct_normal.x, oct_normal.y)`` float32 target texture.

    Supports both resident GPU textures (``upload``) and streamed host arrays (``select``/``flush``),
    matching :class:`~trainer.backend.render.targets.TargetImages`.
    """

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 owned: spy.Texture, width: int, height: int) -> None:
        self._device = device
        self._commands = commands
        self._owned = owned
        self.width = width
        self.height = height
        self.active: spy.Texture = owned
        self._pending: np.ndarray | None = None

    def pack(
        self,
        *,
        camera: Camera | None = None,
        depth: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        normal_valid_mask: np.ndarray | None = None,
        derive_normals_from_depth: bool = True,
        max_jump_ratio: float = 1.15,
    ) -> np.ndarray:
        proj = camera.proj_matrix if camera is not None else None
        return pack_geometry_target(
            width=self.width,
            height=self.height,
            proj_matrix=proj,
            depth=depth,
            normal=normal,
            confidence=confidence,
            normal_valid_mask=normal_valid_mask,
            derive_normals_from_depth=derive_normals_from_depth,
            max_jump_ratio=max_jump_ratio,
        )

    def set_targets(
        self,
        *,
        camera: Camera | None = None,
        depth: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        normal_valid_mask: np.ndarray | None = None,
        derive_normals_from_depth: bool = True,
        max_jump_ratio: float = 1.15,
    ) -> None:
        """Pack and immediately upload into the owned target texture."""
        packed = self.pack(
            camera=camera,
            depth=depth,
            normal=normal,
            confidence=confidence,
            normal_valid_mask=normal_valid_mask,
            derive_normals_from_depth=derive_normals_from_depth,
            max_jump_ratio=max_jump_ratio,
        )
        self._owned.copy_from_numpy(packed)
        self._pending = None
        self.active = self._owned

    def upload(self, packed: np.ndarray) -> spy.Texture:
        assert packed.shape == (self.height, self.width, 4) and packed.dtype == np.float32
        texture = self._device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float,
            width=self.width,
            height=self.height,
            usage=_TEXTURE_USAGE,
            label="target_geometry_cached",
        )
        texture.copy_from_numpy(np.ascontiguousarray(packed))
        return texture

    def select(self, target: spy.Texture | np.ndarray) -> None:
        if isinstance(target, np.ndarray):
            self._pending = np.ascontiguousarray(target, dtype=np.float32)
            self.active = self._owned
        else:
            self._pending = None
            self.active = target

    def flush(self) -> None:
        if self._pending is not None:
            self._commands.upload_texture(self._owned, self._pending)
            self._pending = None


class GeometrySupervision(ComputePass):
    """Differentiable expected-depth rasterization, DRGSplat loss, and splat depth backward."""

    KERNELS = {
        "depth_forward": ("geometry/depth_forward.slang", "depthForward"),
        "loss_maps": ("losses/geometry_loss.slang", "geometryLossMaps"),
        "loss_grad": ("losses/geometry_loss.slang", "geometryLossGrad"),
        "apply_depth_mean": ("geometry/depth_backward.slang", "applyDepthMeanGrad"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
    }
    PER_SPLAT_KERNELS = {
        "depth_backward_persplat": ("geometry/depth_backward.slang", "depthBackwardPerSplat"),
    }
    PER_BUCKET_KERNELS = {
        "depth_backward_perbucket": ("geometry/depth_backward.slang", "depthBackwardPerBucket"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        rasterizer: Rasterizer,
        primitive: PrimitiveStorage,
        raster: RasterResources,
        backward: BackwardResources,
        gradients: GradientResources,
        resources: GeometryResources,
        config: GeometrySupervisionConfig,
        width: int,
        height: int,
        capacity: int,
        per_splat: bool = True,
        per_bucket: bool = True,
    ) -> None:
        if not per_splat:
            raise RuntimeError("Geometry supervision requires use_persplat_backward=True.")
        variant = self.PER_BUCKET_KERNELS if per_bucket else self.PER_SPLAT_KERNELS
        super().__init__(commands, kernels, extra_kernels=(variant,))
        self._rasterizer = rasterizer
        self._primitive = primitive
        self._raster = raster
        self._backward = backward
        self._gradients = gradients
        self._r = resources
        self.config = config
        self._width = width
        self._height = height
        self._capacity = capacity
        self.per_bucket = per_bucket

    @property
    def resources(self) -> GeometryResources:
        return self._r

    def zero_grad(self) -> None:
        self._dispatch(
            self._k.clear_grad,
            "clear_grad_depth_vs",
            thread_count=[self._capacity, 1, 1],
            grad_buffer=self._r.grad_depth_vs.storage,
            max_splats=self._capacity,
        )

    def record_forward(self, hardness: float) -> None:
        if not self.config.enabled:
            return
        r = self._raster
        with self._marker_group("depth_forward"):
            self._dispatch(
                self._k.depth_forward,
                "depth_forward",
                thread_count=[
                    self._rasterizer.num_tiles_x * TILE_WIDTH,
                    (self._rasterizer.num_tiles_y + 1) // 2 * TILE_HEIGHT,
                    1,
                ],
                blend_data=r.blend_data.storage,
                projected_2d=r.projected_2d.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                sorted_gaussian_ids=self._rasterizer.sorted_values.storage,
                camera=self._rasterizer.camera_buffer,
                bucket_offsets=r.bucket_offsets.storage,
                depth_checkpoints=self._r.depth_checkpoints.storage,
                rendered_depth=self._r.rendered_depth,
                extinction_hardness=hardness,
            )

    def record_loss(self, *, target: spy.Texture, stbn_kwargs: dict) -> None:
        cfg = self.config
        if not cfg.enabled:
            return
        threads = [self._width, self._height, 1]
        dims = spy.uint2(self._width, self._height)
        inv_scale = 1.0 / max(float(cfg.depth_scale), 1e-4)
        with self._marker_group("geometry_loss"):
            if cfg.normal_weight > 0.0 or cfg.curvature_weight > 0.0:
                self._dispatch(
                    self._k.loss_maps,
                    "geometry_loss_maps",
                    thread_count=threads,
                    rendered_depth=self._r.rendered_depth,
                    target_geometry=target,
                    camera=self._rasterizer.camera_buffer,
                    geom_adjoint=self._r.geom_adjoint,
                    depth_gradient=self._r.depth_gradient,
                    frame_dim=dims,
                    lambda_normal=float(cfg.normal_weight),
                    lambda_curvature=float(cfg.curvature_weight),
                    inv_depth_scale=inv_scale,
                )
            else:
                # Zero direct-normal staging channel before Pass 2 reads it; Pass 2 itself rewrites every pixel.
                self._dispatch(
                    self._k.loss_maps,
                    "geometry_loss_maps",
                    thread_count=threads,
                    rendered_depth=self._r.rendered_depth,
                    target_geometry=target,
                    camera=self._rasterizer.camera_buffer,
                    geom_adjoint=self._r.geom_adjoint,
                    depth_gradient=self._r.depth_gradient,
                    frame_dim=dims,
                    lambda_normal=0.0,
                    lambda_curvature=0.0,
                    inv_depth_scale=inv_scale,
                )
            self._dispatch(
                self._k.loss_grad,
                "geometry_loss_grad",
                thread_count=threads,
                rendered_depth=self._r.rendered_depth,
                target_geometry=target,
                geom_adjoint=self._r.geom_adjoint,
                depth_gradient=self._r.depth_gradient,
                frame_dim=dims,
                lambda_depth=float(cfg.depth_weight),
                lambda_normal=float(cfg.normal_weight),
                lambda_curvature=float(cfg.curvature_weight),
                inv_depth_scale=inv_scale,
                **stbn_kwargs,
            )

    def _blend_kwargs(self) -> dict:
        r, grads = self._raster, self._gradients.params
        return dict(
            blend_data=r.blend_data.storage,
            projected_2d=r.projected_2d.storage,
            tile_start=r.tile_start.storage,
            tile_end=r.tile_end.storage,
            sorted_gaussian_ids=self._rasterizer.sorted_values.storage,
            bucket_offsets=r.bucket_offsets.storage,
            depth_checkpoints=self._r.depth_checkpoints.storage,
            camera=self._rasterizer.camera_buffer,
            rendered_depth=self._r.rendered_depth,
            gaussian_count_per_pixel=r.gaussian_count_per_pixel,
            depth_gradient=self._r.depth_gradient,
            grad_depth_vs=self._r.grad_depth_vs.storage,
            **self._gradients.seed_kwargs(),
            grad_opacity=grads["opacity"].storage,
        )

    def record_backward_blend(self, *, pixel_phase: int, backward_stbn: dict,
                              hardness: float) -> None:
        if not self.config.enabled:
            return
        with self._marker_group("depth_backward_blend"):
            if self.per_bucket:
                live = self._backward
                self._dispatch_indirect(
                    self._k.depth_backward_perbucket,
                    "depth_backward_perbucket",
                    args_buf=live.dispatch_args,
                    live_buckets=live.live_buckets.storage,
                    live_bucket_total=live.live_bucket_total.storage,
                    **self._blend_kwargs(),
                    pixel_phase=pixel_phase,
                    **backward_stbn,
                    extinction_hardness=hardness,
                )
            else:
                num_tiles = self._rasterizer.num_tiles
                self._dispatch(
                    self._k.depth_backward_persplat,
                    "depth_backward_persplat",
                    thread_count=[num_tiles * TILE_AREA, 1, 1],
                    **self._blend_kwargs(),
                    pixel_phase=pixel_phase,
                    **backward_stbn,
                    extinction_hardness=hardness,
                )

    def record_backward_mean(self) -> None:
        if not self.config.enabled:
            return
        grads = self._gradients.params
        with self._marker_group("depth_backward_mean"):
            self._dispatch(
                self._k.apply_depth_mean,
                "apply_depth_mean",
                thread_count=[self._capacity, 1, 1],
                num_gaussians_counter=self._primitive.active_count.storage,
                camera=self._rasterizer.camera_buffer,
                cluster_visible=self._raster.cluster_visible.storage,
                grad_depth_vs=self._r.grad_depth_vs.storage,
                grad_mean_x=grads["mean_x"].storage,
                grad_mean_y=grads["mean_y"].storage,
                grad_mean_z=grads["mean_z"].storage,
                max_splats=self._capacity,
            )


class GeometryVisualizer(ComputePass):
    """Render-only depth & surface-normal pass for the interactive viewer and evaluation."""

    KERNELS = {
        "depth_forward_vis": ("geometry/depth_forward.slang", "depthForwardVis"),
        "clear_depth_range": ("geometry/geometry_visualize.slang", "clearDepthRange"),
        "reduce_depth_range": ("geometry/geometry_visualize.slang", "reduceDepthRange"),
        "visualize_depth": ("geometry/geometry_visualize.slang", "visualizeDepth"),
        "visualize_normals": ("geometry/geometry_visualize.slang", "visualizeNormals"),
        "compute_normals": ("geometry/geometry_visualize.slang", "computeRenderedNormals"),
    }

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 kernels: KernelLibrary, *, width: int, height: int) -> None:
        super().__init__(commands, kernels)
        self.width = width
        self.height = height
        self.rendered_depth = device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float,
            width=width,
            height=height,
            usage=_TEXTURE_USAGE,
            label="viewer.rendered_depth",
        )
        self.vis_image = device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float,
            width=width,
            height=height,
            usage=_TEXTURE_USAGE,
            label="viewer.geometry_vis_image",
        )
        self._disp_range = spy.NDBuffer(device=device, dtype="uint", shape=(2,), usage=_BUFFER_USAGE)
        self._dummy_checkpoints = spy.NDBuffer(device=device, dtype="uint2", shape=(1,), usage=_BUFFER_USAGE)

    def _record_depth_forward(self, rasterizer: Rasterizer, hardness: float) -> None:
        r = rasterizer.raster
        self._dispatch(
            self._k.depth_forward_vis,
            "depth_forward_vis",
            thread_count=[
                rasterizer.num_tiles_x * TILE_WIDTH,
                (rasterizer.num_tiles_y + 1) // 2 * TILE_HEIGHT,
                1,
            ],
            blend_data=r.blend_data.storage,
            projected_2d=r.projected_2d.storage,
            tile_start=r.tile_start.storage,
            tile_end=r.tile_end.storage,
            sorted_gaussian_ids=rasterizer.sorted_values.storage,
            camera=rasterizer.camera_buffer,
            bucket_offsets=r.bucket_offsets.storage,
            depth_checkpoints=self._dummy_checkpoints.storage,
            rendered_depth=self.rendered_depth,
            extinction_hardness=hardness,
        )

    def record(self, rasterizer: Rasterizer, mode: VisualizationMode,
               hardness: float = 1.0) -> spy.Texture:
        """Record depth/normal visualization for the frame ``rasterizer`` just binned & rendered."""
        if mode is VisualizationMode.RGB:
            return rasterizer.raster.output_image
        self._record_depth_forward(rasterizer, hardness)
        threads = [self.width, self.height, 1]
        dims = spy.uint2(self.width, self.height)
        if mode is VisualizationMode.DEPTH:
            self._dispatch(
                self._k.clear_depth_range,
                "clear_depth_range",
                thread_count=[1, 1, 1],
                disp_range=self._disp_range.storage,
            )
            self._dispatch(
                self._k.reduce_depth_range,
                "reduce_depth_range",
                thread_count=threads,
                rendered_depth=self.rendered_depth,
                disp_range=self._disp_range.storage,
                frame_dim=dims,
            )
            self._dispatch(
                self._k.visualize_depth,
                "visualize_depth",
                thread_count=threads,
                rendered_depth=self.rendered_depth,
                disp_range=self._disp_range.storage,
                vis_image=self.vis_image,
                frame_dim=dims,
            )
        elif mode is VisualizationMode.NORMALS:
            self._dispatch(
                self._k.visualize_normals,
                "visualize_normals",
                thread_count=threads,
                rendered_depth=self.rendered_depth,
                camera=rasterizer.camera_buffer,
                vis_image=self.vis_image,
                frame_dim=dims,
            )
        return self.vis_image

    def record_raw_geometry(self, rasterizer: Rasterizer, hardness: float = 1.0) -> None:
        """Compute ``rendered_depth`` (D_exp, alpha) and raw camera-space unit normals in ``vis_image``."""
        self._record_depth_forward(rasterizer, hardness)
        self._dispatch(
            self._k.compute_normals,
            "compute_rendered_normals",
            thread_count=[self.width, self.height, 1],
            rendered_depth=self.rendered_depth,
            camera=rasterizer.camera_buffer,
            normal_out=self.vis_image,
            frame_dim=spy.uint2(self.width, self.height),
        )
