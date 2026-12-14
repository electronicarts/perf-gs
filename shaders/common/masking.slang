// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_MASKING_SLANG
#define TRAINER_MASKING_SLANG

// Target alpha encodes ignored=0, segmented=0.5 and valid=1. RGBA8 storage
// quantizes 0.5 to 128/255; these thresholds separate the three states.
// Keep in sync with trainer.common.masking.
static const float MASK_VALID_THRESHOLD = 0.99;
static const float MASK_SEGMENT_THRESHOLD = 0.25;

bool isValidMask(float alpha) { return alpha >= MASK_VALID_THRESHOLD; }
bool isSegmentMask(float alpha)
{
    return alpha >= MASK_SEGMENT_THRESHOLD && alpha < MASK_VALID_THRESHOLD;
}

#endif
