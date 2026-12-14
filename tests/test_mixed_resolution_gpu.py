# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU tests for native per-camera resolution rendering, streaming, structure tensors,
and training across mixed portrait/landscape/square views on Vulkan and D3D12.
"""

from __future__ import annotations

import numpy as np
import pytest

from trainer.backend.densify.structure_tensor import StructureTensor
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.config.config import (
    AdamLRs,
    DensificationProperties,
    IterationContextualVariables,
    LossConfig,
    RasterConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import simple_camera


def _initial_gaussians(count: int = 16) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    means = rng.uniform([-0.4, -0.4, -0.4], [0.4, 0.4, 0.4], size=(count, 3)).astype(np.float32)
    return {
        "means": means,
        "log_scales": np.full((count, 3), np.log(0.12), dtype=np.float32),
        "rot_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (count, 1)),
        "opacities": np.full(count, 0.6, dtype=np.float32),
        "color_logits": np.zeros((count, 3), dtype=np.float32),
    }


def test_mixed_resolution_render_train_and_structure_tensor(gpu_device) -> None:
    """Alternate portrait, landscape, and square cameras on one bounding canvas
    in both GPU-resident and streamed modes with structure-aware densification."""
    device = gpu_device
    canvas_w, canvas_h = 96, 96
    cameras = [
        simple_camera(64, 96, eye=(0.0, 0.0, -2.5), target=(0.0, 0.0, 0.0)),   # portrait
        simple_camera(96, 60, eye=(2.5, 0.0, 0.0), target=(0.0, 0.0, 0.0)),    # landscape
        simple_camera(72, 72, eye=(0.0, 0.2, 2.5), target=(0.0, 0.0, 0.0)),    # square
    ]
    colors = [
        np.array([0.85, 0.25, 0.20], dtype=np.float32),
        np.array([0.20, 0.80, 0.30], dtype=np.float32),
        np.array([0.25, 0.35, 0.85], dtype=np.float32),
    ]
    targets_rgb = [
        np.broadcast_to(color, (cam.image_size[1], cam.image_size[0], 3)).copy()
        for cam, color in zip(cameras, colors)
    ]

    pipeline = TrainingPipeline(
        device,
        width=canvas_w,
        height=canvas_h,
        max_splats=256,
        raster_config=RasterConfig(mip_enabled=True, cluster_cull=False),
        loss_config=LossConfig(ssim_weight=0.2),
        densify_mode=DensificationMode.STRUCTURE_AWARE,
        initial_state=_initial_gaussians(),
        ref_pixels=float(np.mean([c.image_size[0] * c.image_size[1] for c in cameras])),
    )
    pipeline.mip_filter.set_cameras(cameras)
    pipeline.mip_filter.compute()

    # Verify out-of-canvas camera is rejected cleanly.
    too_wide = simple_camera(canvas_w + 8, 64, eye=(0.0, 0.0, -2.5))
    with pytest.raises(ValueError, match="exceeds pipeline canvas"):
        pipeline.render(too_wide)

    # Verify per-camera output shapes match each camera's exact native resolution.
    for cam in cameras:
        pipeline.render(cam)
        out = pipeline.read_output_image()
        assert out.shape == (cam.image_size[1], cam.image_size[0], 4)
        assert np.isfinite(out).all()

    # Build GPU-resident textures + structure fields for mixed sizes.
    resident = {i: pipeline.targets.create(img) for i, img in enumerate(targets_rgb)}
    builder = StructureTensor(device, canvas_w, canvas_h,
                              commands=pipeline.commands, kernels=pipeline.kernels)
    fields = builder.build_textures(resident)
    for i, cam in enumerate(cameras):
        assert resident[i].width == cam.image_size[0]
        assert resident[i].height == cam.image_size[1]
        assert fields[i].width == cam.image_size[0]
        assert fields[i].height == cam.image_size[1]

    # Step through GPU-resident AND streamed targets across all 3 aspect ratios,
    # including structure-aware scoring on both resident and streamed fields.
    streamed = {i: pipeline.targets.pack(img) for i, img in enumerate(targets_rgb)}
    lrs = AdamLRs(mean=0.002, scale=0.005, rot=0.002, opacity=0.05, color=0.02, sh_rest=0.0)
    for step in range(6):
        idx = step % len(cameras)
        use_stream = step >= len(cameras)
        pipeline.targets.select(streamed[idx] if use_stream else resident[idx])
        densify_vars = DensificationProperties(
            track_screen_grad=True,
            track_blend_weight=False,
            structure_tensor_texture=builder if use_stream else fields[idx],
            structure_kwargs={"pass_idx": step},
        )
        ctx = IterationContextualVariables(
            hardness_value=1.0, sh_degree=0, densification_variables=densify_vars
        )
        pipeline.train_step(cameras[idx], lrs=lrs, contextual=ctx)
    pipeline.runtime.wait_for_idle()

    # Check renders remain finite and match exact native sizes after mixed-res Adam steps.
    for cam in cameras:
        pipeline.render(cam)
        out = pipeline.read_output_image()
        assert out.shape == (cam.image_size[1], cam.image_size[0], 4)
        assert np.isfinite(out).all()


def test_structure_tensor_subregion_matches_dedicated_instance(gpu_device) -> None:
    """Running StructureTensor on a smaller view inside a larger canvas must match
    a dedicated StructureTensor built for that exact resolution."""
    rng = np.random.default_rng(7)
    w, h = 48, 36
    img = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)

    dedicated = StructureTensor(gpu_device, w, h)
    expected = dedicated.compute(img)

    canvas = StructureTensor(gpu_device, 80, 64)
    rgba = np.zeros((64, 80, 4), dtype=np.float32)
    rgba[:h, :w, :3] = img
    canvas.image.copy_from_numpy(rgba)
    with canvas.commands.recording("st_subregion"):
        canvas.record(canvas.image, canvas.output, width=w, height=h)
    canvas.runtime.wait_for_idle()
    actual = canvas.output.to_numpy()[:h, :w, :3].astype(np.float32)

    assert np.allclose(actual, expected, atol=1e-5, rtol=1e-4)
