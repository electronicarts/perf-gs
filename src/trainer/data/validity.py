# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Thresholds for binary validity and conservative resampled-alpha support."""

# Keep in sync with shaders/common/validity.slang. Training targets may be RGBA8.
VALIDITY_ALPHA_THRESHOLD = 0.5

# Require almost full support after interpolation to avoid sampling outside the source mask.
FULL_ALPHA_SUPPORT_THRESHOLD = 0.999
