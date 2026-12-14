// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef PERF_GS_VALIDITY_SLANG
#define PERF_GS_VALIDITY_SLANG

// Binary validity stored in the target alpha channel (including RGBA8 targets).
static const float VALIDITY_ALPHA_THRESHOLD = 0.5;

bool isValidAlpha(float alpha)
{
    return alpha >= VALIDITY_ALPHA_THRESHOLD;
}

bool isInvalidAlpha(float alpha)
{
    return alpha < VALIDITY_ALPHA_THRESHOLD;
}

#endif
