# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Thresholds for mask states encoded in the target alpha channel."""

# Target alpha stores ignored=0, segmented=0.5 and valid=1. After RGBA8
# quantization these are 0, 128/255 and 1; the thresholds separate the states.
MASK_VALID_THRESHOLD = 0.99
MASK_SEGMENT_THRESHOLD = 0.25

MASK_IGNORED = 0.0
MASK_SEGMENTED = 0.5
MASK_VALID = 1.0
SIDECAR_SEGMENT_MIN = 128.0 / 255.0
SIDECAR_VALID_MIN = 251.0 / 255.0


def is_valid_mask(alpha):
    return alpha >= MASK_VALID_THRESHOLD


def is_segment_mask(alpha):
    return (alpha >= MASK_SEGMENT_THRESHOLD) & (alpha < MASK_VALID_THRESHOLD)


def metric_mask(target, enabled):
    if not enabled:
        return None
    if target.ndim != 3 or target.shape[-1] < 4:
        raise ValueError("mask-enabled evaluation requires RGBA targets")
    return is_valid_mask(target[..., 3])
