# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Execution constants shared with ``shaders/common/execution.slang``."""

from trainer.common.execution import TILE_HEIGHT as TILE_HEIGHT, TILE_WIDTH as TILE_WIDTH
TILE_AREA = 64
CLUSTER_SIZE = 128
RADIX_DIGITS = 256
RADIX_KEYS_PER_THREAD = 8
RADIX_PASSES = 8
RADIX_PART_SIZE = 2048
RADIX_GLOBAL_HIST_SIZE = 2048
SCAN_BLOCK_SIZE = 1024
RASTER_BUCKET_SIZE = 32
