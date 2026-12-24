// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Shared constants for the fast back-to-front forward/backward rasterizers and AoS seed consumers.

#ifndef FAST_RASTER_COMMON_SLANG
#define FAST_RASTER_COMMON_SLANG

// 12 floats/splat AoS: [0..1] mean2d, [2..4] conic, [5] amp, [6..8] color, [9..10] abs, [11] bw.
static const uint SEED_AOS_STRIDE = 12u;

static const float ALPHA_MAX = 0.99;
static const float LOG2E = 1.4426950408889634;
static const float LN2 = 0.6931471805599453;
static const float NEG_HALF_LOG2E = -0.5 * LOG2E;
static const float NEG_TWO_LN2 = -2.0 * LN2;
static const float MIN_ALPHA_LOG2 = -7.9943534;   // log2(1/255)
static const float MAX_ALPHA_LOG2 = -0.01449957;  // log2(0.99)

// Keep T in [0.0128, 128] and dL/dC (typically O(1..12)) safely inside FP16 normals.
static const float T_HALF_SCALE = 128.0;
static const float GRAD_HALF_SCALE = 1.0 / 32.0;
static const float GRAD_UNSCALE = 1.0 / (T_HALF_SCALE * GRAD_HALF_SCALE);  // 0.25
static const float BW_UNSCALE = 1.0 / T_HALF_SCALE;

#endif
