# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU cluster-frustum cull.

Verifies that the buildClusterAABB + cullClustersFrustum + bin_count
pipeline correctly identifies clusters fully outside the camera frustum
and zeroes their tile counts.

Scene layout: one cluster of gaussians INSIDE the frustum (in front of
the camera) and one cluster OUTSIDE (far behind the camera). After a
forward pass with cluster_cull enabled:
- cluster_visible[in_cluster]  == 1
- cluster_visible[out_cluster] == 0
- tile_count_per_gaussian == 0 for every splat in the out cluster
- tile_count_per_gaussian > 0 for at least one splat in the in cluster
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from trainer.backend.memory.buffers import CLUSTER_SIZE
from trainer.config.config import RasterConfig
from trainer.data.dataset import simple_camera


def _setup(gpu_device, max_splats: int, cluster_cull: bool) -> TestPipeline:
    return TestPipeline(
        device=gpu_device, width=128, height=128, max_splats=max_splats,
        raster_config=RasterConfig(cluster_cull=cluster_cull),
    )


def test_cluster_cull_kills_offscreen_cluster(gpu_device) -> None:
    # 2 clusters * 128 splats = 256 gaussians. Slots [0, 128) live at
    # z=+5 in front of the camera; slots [128, 256) live at z=-5 behind.
    n = 2 * CLUSTER_SIZE
    max_splats = 512  # round up so num_clusters = 4 (only first 2 are live)
    pipeline = _setup(gpu_device, max_splats=max_splats, cluster_cull=True)

    means = np.zeros((n, 3), dtype=np.float32)
    means[:CLUSTER_SIZE, 2] = 5.0    # in-frustum cluster
    means[CLUSTER_SIZE:, 2] = -5.0   # behind-camera cluster
    # Small jitter so each splat has a distinct projection.
    means[:, 0] = np.linspace(-0.05, 0.05, n)
    means[:, 1] = np.linspace(-0.05, 0.05, n)

    log_scales = np.log(np.full((n, 3), 0.05, dtype=np.float32))
    rot_quats = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1))
    opacities = np.full(n, 0.5, dtype=np.float32)
    color_logits = np.zeros((n, 3), dtype=np.float32)

    pipeline.set_primitive_from_numpy(
        means=means, log_scales=log_scales, rot_quats=rot_quats,
        opacities=opacities, color_logits=color_logits,
    )

    # Camera at origin looking down +z. In-cluster (z=5) is in front,
    # out-cluster (z=-5) is behind — a strict frustum cull.
    cam = simple_camera(width=128, height=128,
                        eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pipeline.rasterize(cam)
    pipeline.device.wait_for_idle()

    # Read cluster_visible.
    cv = pipeline.buffers.raster.cluster_visible.to_numpy().view(np.uint32)
    assert cv[0] == 1, f"in-frustum cluster wrongly culled: cv[0]={cv[0]}"
    assert cv[1] == 0, f"behind-camera cluster not culled: cv[1]={cv[1]}"

    # Read tile_count_per_gaussian.
    tc = pipeline.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32)
    # Behind-camera cluster: all 128 splats must have tile_count == 0.
    behind_counts = tc[CLUSTER_SIZE:2 * CLUSTER_SIZE]
    assert np.all(behind_counts == 0), (
        f"behind-camera splats emit tiles: max={behind_counts.max()}")
    # In-frustum cluster: at least one splat contributes tiles.
    in_counts = tc[:CLUSTER_SIZE]
    assert int(in_counts.sum()) > 0, (
        "in-frustum cluster produced zero tiles — cluster_cull may have "
        "over-culled or the scene is degenerate")


def test_compact_binning_is_training_only(gpu_device) -> None:
    pipeline = TestPipeline(
        device=gpu_device, width=128, height=96, max_splats=16,
        raster_config=RasterConfig(compact_box_mult=0.25, compact_box_until=1),
    )
    pipeline.set_primitive_from_numpy(
        means=np.array([[0, 0, 3], [0.2, 0.1, 4]], dtype=np.float32),
        log_scales=np.log(np.full((2, 3), 0.6, dtype=np.float32)),
        rot_quats=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (2, 1)),
        opacities=np.array([0.8, 0.6], dtype=np.float32),
        color_logits=np.zeros((2, 3), dtype=np.float32),
    )
    camera = simple_camera(width=128, height=96, eye=(0, 0, 0), target=(0, 0, 1))
    pipeline.render(camera)
    full_tiles, _, _, _ = pipeline.read_bin_debug()
    full = pipeline.read_output_image()

    with pipeline.commands.recording("compact_test"):
        pipeline.record_forward(camera, pipeline._current_render_state())
    pipeline.device.wait_for_idle()
    compact_tiles, _, _, _ = pipeline.read_bin_debug()
    counts = pipeline.buffers.raster.tile_count_per_gaussian.to_numpy().reshape(-1)
    assert 0 < compact_tiles.sum() < full_tiles.sum()
    assert compact_tiles.sum() == counts.sum()

    pipeline.render(camera)
    np.testing.assert_array_equal(pipeline.read_output_image(), full)
    pipeline.optimizer.step_count = 1
    with pipeline.commands.recording("full_test"):
        pipeline.record_forward(camera, pipeline._current_render_state())
    pipeline.device.wait_for_idle()
    np.testing.assert_array_equal(pipeline.read_output_image(), full)


@pytest.mark.parametrize("pair_capacity", [65536, 200])
def test_splat_emission_matches_pair_emission(gpu_device, pair_capacity):
    p = TestPipeline(device=gpu_device, width=113, height=77, max_splats=64,
                     max_sort_pairs=pair_capacity)
    rng = np.random.default_rng(42)
    means = rng.uniform(-0.9, 0.9, size=(48, 3)).astype(np.float32)
    means[:, 2] += 3.0
    p.set_primitive_from_numpy(
        means=means, log_scales=np.log(rng.uniform(0.06, 0.8, (48, 3)).astype(np.float32)),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (48, 1)),
        opacities=rng.uniform(0.3, 0.9, 48).astype(np.float32),
        color_logits=rng.uniform(-1, 1, (48, 3)).astype(np.float32),
    )
    camera = simple_camera(width=113, height=77, eye=(0, 0, 0), target=(0, 0, 1))
    p.render(camera)
    tiles, _, _, _ = p.read_bin_debug()
    count = int(tiles.sum())
    ids = p.rasterizer.sorted_values.to_numpy().reshape(-1)[:count].copy()
    image = p.read_output_image()
    p.rasterizer.config = replace(p.rasterizer.config, bin_emit_mode="splat")
    p.render(camera)
    test_tiles, _, _, _ = p.read_bin_debug()
    np.testing.assert_array_equal(test_tiles, tiles)
    np.testing.assert_array_equal(p.rasterizer.sorted_values.to_numpy().reshape(-1)[:count], ids)
    np.testing.assert_array_equal(p.read_output_image(), image)


def test_cluster_cull_off_is_noop(gpu_device) -> None:
    """With cluster_cull=False, cluster_visible stays all-ones (seeded at
    allocate) and bin_count treats every splat normally — a splat behind
    the camera still gets tile_count=0 via the near-plane cull, not the
    cluster gate. This test guards against accidental activation."""
    n = CLUSTER_SIZE
    pipeline = _setup(gpu_device, max_splats=256, cluster_cull=False)

    means = np.zeros((n, 3), dtype=np.float32)
    means[:, 2] = 5.0
    means[:, 0] = np.linspace(-0.05, 0.05, n)
    log_scales = np.log(np.full((n, 3), 0.05, dtype=np.float32))
    rot_quats = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1))
    opacities = np.full(n, 0.5, dtype=np.float32)
    color_logits = np.zeros((n, 3), dtype=np.float32)

    pipeline.set_primitive_from_numpy(
        means=means, log_scales=log_scales, rot_quats=rot_quats,
        opacities=opacities, color_logits=color_logits,
    )
    cam = simple_camera(width=128, height=128,
                        eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pipeline.rasterize(cam)
    pipeline.device.wait_for_idle()

    # cluster_visible must remain all-ones (never dispatched cull kernel).
    cv = pipeline.buffers.raster.cluster_visible.to_numpy().view(np.uint32)
    assert np.all(cv == 1), (
        f"cluster_cull=False but cluster_visible changed: unique={np.unique(cv)}")
