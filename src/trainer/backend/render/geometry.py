# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Image-space DRGSplat geometry loss (depth, normal, curvature) and viewport visualization.

Forward and backward splat depth compositing are fused into the main tile rasterizer via the
compile-time ``GEOMETRY_SUPERVISION`` shader specialization."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.execution import TILE_HEIGHT, TILE_WIDTH
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import GeometryResources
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


class GeometryLoss(ComputePass):
    """DRGSplat depth, depth-derived surface normal, and curvature loss: writes ``depth_gradient``."""

    KERNELS = {
        "loss_maps": ("losses/geometry_loss.slang", "geometryLossMaps"),
        "loss_grad": ("losses/geometry_loss.slang", "geometryLossGrad"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        resources: GeometryResources,
        width: int,
        height: int,
        config: GeometrySupervisionConfig,
    ) -> None:
        super().__init__(commands, kernels)
        self._r = resources
        self._width = width
        self._height = height
        self.config = config

    @property
    def depth_gradient(self) -> spy.Texture:
        return self._r.depth_gradient

    def record(self, *, target: spy.Texture, camera: spy.Buffer, stbn_kwargs: dict) -> None:
        cfg, r = self.config, self._r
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
                    rendered_depth=r.rendered_depth,
                    target_geometry=target,
                    camera=camera,
                    geom_adjoint=r.geom_adjoint,
                    depth_gradient=r.depth_gradient,
                    frame_dim=dims,
                    lambda_normal=float(cfg.normal_weight),
                    lambda_curvature=float(cfg.curvature_weight),
                    inv_depth_scale=inv_scale,
                )
            self._dispatch(
                self._k.loss_grad,
                "geometry_loss_grad",
                thread_count=threads,
                rendered_depth=r.rendered_depth,
                target_geometry=target,
                geom_adjoint=r.geom_adjoint,
                depth_gradient=r.depth_gradient,
                frame_dim=dims,
                lambda_depth=float(cfg.depth_weight),
                lambda_normal=float(cfg.normal_weight),
                lambda_curvature=float(cfg.curvature_weight),
                inv_depth_scale=inv_scale,
                **stbn_kwargs,
            )


class GeometryVisualizer(ComputePass):
    """Render-only depth & surface-normal pass for the interactive viewer and evaluation."""

    KERNELS = {
        "depth_forward_vis": ("geometry/geometry_visualize.slang", "depthForwardVis"),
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
            rendered_depth=self.rendered_depth,
            extinction_hardness=hardness,
        )

    def record(
        self,
        rasterizer: Rasterizer,
        mode: VisualizationMode,
        hardness: float = 1.0,
        *,
        depth_near: float = 0.2,
        depth_far: float = 20.0,
    ) -> spy.Texture:
        """Record depth/normal visualization for the frame ``rasterizer`` just binned & rendered."""
        if mode is VisualizationMode.RGB:
            return rasterizer.raster.output_image
        self._record_depth_forward(rasterizer, hardness)
        threads = [self.width, self.height, 1]
        dims = spy.uint2(self.width, self.height)
        if mode is VisualizationMode.DEPTH:
            near = max(float(depth_near), 1e-3)
            far = max(float(depth_far), near * 1.01)
            self._dispatch(
                self._k.visualize_depth,
                "visualize_depth",
                thread_count=threads,
                rendered_depth=self.rendered_depth,
                vis_image=self.vis_image,
                frame_dim=dims,
                depth_near=near,
                depth_far=far,
            )
        elif mode in (VisualizationMode.NORMALS_SCREEN, VisualizationMode.NORMALS_WORLD):
            self._dispatch(
                self._k.visualize_normals,
                "visualize_normals",
                thread_count=threads,
                rendered_depth=self.rendered_depth,
                camera=rasterizer.camera_buffer,
                vis_image=self.vis_image,
                frame_dim=dims,
                world_space=1 if mode is VisualizationMode.NORMALS_WORLD else 0,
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
