# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Storage-buffer 4 GiB range guards and device-aware sort-pair limits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from trainer.backend.compute.execution import RADIX_PART_SIZE, RASTER_BUCKET_SIZE, TILE_AREA
from trainer.backend.memory import buffers
from trainer.config.validation import ConfigError, validate_training_config
from trainer.frontend.cli import build_parser


def _fake_device(max_groups_x: int) -> SimpleNamespace:
    return SimpleNamespace(
        info=SimpleNamespace(
            limits=SimpleNamespace(max_compute_dispatch_thread_groups=(max_groups_x, 65_535, 65_535))
        )
    )


def test_storage_buffer_size_guard() -> None:
    buffers.check_storage_buffer_size("ok_exact", buffers.MAX_STORAGE_BUFFER_BYTES)
    with pytest.raises(ValueError, match="exceeding the 32-bit storage-buffer limit"):
        buffers.check_storage_buffer_size("sh.adam_rest", buffers.MAX_STORAGE_BUFFER_BYTES + 1)


def test_max_sort_pairs_limit_respects_dispatch_and_checkpoint_bounds() -> None:
    assert buffers.max_sort_pairs_limit(None) == 65_535 * RADIX_PART_SIZE
    assert buffers.max_sort_pairs_limit(_fake_device(65_535)) == 65_535 * RADIX_PART_SIZE

    # Huge dispatch width is capped by 4 GiB uint key buffers when frame size is omitted.
    assert buffers.max_sort_pairs_limit(_fake_device(2_147_483_647)) == (
        buffers.MAX_STORAGE_BUFFER_BYTES // 4
    )

    # With frame size provided, raster_checkpoints (TILE_AREA * 8 B/bucket) dominates.
    width, height = 1237, 822
    tiles_x, tiles_y = buffers._tile_grid(width, height)
    num_tiles = tiles_x * tiles_y
    max_buckets = buffers.MAX_STORAGE_BUFFER_BYTES // (TILE_AREA * 8)
    expected = (max_buckets - num_tiles) * RASTER_BUCKET_SIZE
    assert buffers.max_sort_pairs_limit(_fake_device(2_147_483_647), width=width, height=height) == expected
    assert buffers.max_raster_buckets(expected, num_tiles) * TILE_AREA * 8 <= buffers.MAX_STORAGE_BUFFER_BYTES
    assert buffers.max_raster_buckets(expected + 1, num_tiles) * TILE_AREA * 8 > buffers.MAX_STORAGE_BUFFER_BYTES

    # Smaller device dispatch width still wins over the checkpoint limit.
    assert buffers.max_sort_pairs_limit(_fake_device(65_535), width=width, height=height) == (
        65_535 * RADIX_PART_SIZE
    )

    # Degenerate huge tile count clamps safely to 0.
    assert buffers.max_sort_pairs_limit(_fake_device(2_147_483_647), width=65_536, height=65_536) == 0


def test_validate_training_config_accepts_explicit_cap() -> None:
    args = build_parser().parse_args(
        ["--scene", "unused", "--max-sort-pairs", "200000000"]
    )
    with pytest.raises(ConfigError, match="max-sort-pairs"):
        validate_training_config(args, n_cams=10, n_train=8, n_test=2)
    validate_training_config(
        args, n_cams=10, n_train=8, n_test=2, max_sort_pairs_cap=250_000_000
    )
    with pytest.raises(ConfigError, match="199,999,999"):
        validate_training_config(
            args, n_cams=10, n_train=8, n_test=2, max_sort_pairs_cap=199_999_999
        )


def test_make_labeled_ndbuffer_rejects_over_4gib_before_fallback(gpu_device) -> None:
    too_many_uints = buffers.MAX_STORAGE_BUFFER_BYTES // 4 + 1
    with pytest.raises(ValueError, match="exceeding the 32-bit storage-buffer limit"):
        buffers._make_labeled_ndbuffer(
            gpu_device, "uint", (too_many_uints,), "oversized",
            buffers._DEFAULT_BUFFER_USAGE,
        )


def test_allocate_rejects_sort_pairs_over_device_limit(gpu_device) -> None:
    limit = buffers.max_sort_pairs_limit(gpu_device, width=1237, height=822)
    assert limit >= 1
    with pytest.raises(ValueError, match="outside the supported range"):
        buffers.allocate(
            gpu_device, None, max_splats=128, width=1237, height=822,
            max_sort_pairs=limit + 1,
        )
    with pytest.raises(ValueError, match="outside the supported range"):
        buffers.allocate_viewer(
            gpu_device, None, max_splats=128, width=1237, height=822,
            max_sort_pairs=limit + 1,
        )
