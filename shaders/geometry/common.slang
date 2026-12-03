// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Shared geometry helpers for rendered-depth supervision and normal/depth visualization:
// octahedral unit-normal encoding, pinhole camera unprojection, 5x5 Gaussian derivative
// kernels (DRGSplat Sec. 3.2), and 5x5 Farid-Simoncelli kernels (DRGSplat Sec. 3.3).

#ifndef TRAINER_GEOMETRY_COMMON_SLANG
#define TRAINER_GEOMETRY_COMMON_SLANG

#include "../common/camera.slang"
#include "common/execution.slang"

// Minimum composited alpha (1 - T_final) for expected depth D = D_acc / A to be well-defined.
static const float DEPTH_MIN_ALPHA = 1e-4;

// Sentinel outside [-1, 1]^2 marking pixels without a valid target normal.
static const float OCT_INVALID_SENTINEL = 2.0;

// 5x5 Gaussian smoothing & first-derivative weights (sigma = 1.0, unit slope response).
static const int GEOM_KERNEL_RADIUS = 2;
static const int GEOM_KERNEL_SIZE = 5;

static const float GAUSS_S5[5] = {
    0.054488685, 0.244201342, 0.402619947, 0.244201342, 0.054488685
};
static const float GAUSS_D5[5] = {
    -0.117899301, -0.264197914, 0.0, 0.264197914, 0.117899301
};

// 5x5 Farid & Simoncelli (2004) separable differentiation filters for curvature (DRGSplat Sec. 3.3).
static const float FARID_P5[5] = {
    0.037659, 0.249153, 0.426375, 0.249153, 0.037659
};
static const float FARID_D5[5] = {
    -0.109604, -0.276691, 0.0, 0.276691, 0.109604
};

float gaussDerivWeightX(int dx, int dy)
{
    return GAUSS_D5[dx + GEOM_KERNEL_RADIUS] * GAUSS_S5[dy + GEOM_KERNEL_RADIUS];
}

float gaussDerivWeightY(int dx, int dy)
{
    return GAUSS_S5[dx + GEOM_KERNEL_RADIUS] * GAUSS_D5[dy + GEOM_KERNEL_RADIUS];
}

float faridDerivWeightX(int dx, int dy)
{
    return FARID_D5[dx + GEOM_KERNEL_RADIUS] * FARID_P5[dy + GEOM_KERNEL_RADIUS];
}

float faridDerivWeightY(int dx, int dy)
{
    return FARID_P5[dx + GEOM_KERNEL_RADIUS] * FARID_D5[dy + GEOM_KERNEL_RADIUS];
}

// Extract pixel-space focal lengths (fx, fy) and principal point (cx, cy) from CameraData.
void cameraIntrinsics(CameraData cam, out float2 focal, out float2 principal)
{
    focal = float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]) * (0.5 * cam.image_size);
    principal = (1.0 + float2(cam.proj_matrix[0][2], cam.proj_matrix[1][2])) * (0.5 * cam.image_size);
}

// Octahedral unit-vector encoding onto [-1, 1]^2 (exact to ~1e-7 rad in fp32).
float2 octEncode(float3 n)
{
    float inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-12);
    float3 p = n * inv_l1;
    if (p.z < 0.0)
    {
        float2 sign_xy = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        return (1.0 - abs(p.yx)) * sign_xy;
    }
    return p.xy;
}

bool octIsValid(float2 e)
{
    return abs(e.x) <= 1.05 && abs(e.y) <= 1.05;
}

float3 octDecode(float2 e)
{
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0)
    {
        float2 sign_xy = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * sign_xy;
    }
    return normalize(v);
}

// Differentiable perspective-exact outward surface normal in camera space (+X right, +Y down, +Z forward),
// pointing toward the camera (n.z <= 0 on visible front-facing surfaces).
[Differentiable]
[PreferRecompute(SideEffectBehavior.Allow)]
float3 surfaceNormalFromDepthGrad(
    float D,
    float Du,
    float Dv,
    no_diff float2 pixel_center,
    no_diff float2 focal,
    no_diff float2 principal)
{
    float2 offset = pixel_center - principal;
    float3 n_raw = float3(
        focal.x * Du,
        focal.y * Dv,
        -(D + offset.x * Du + offset.y * Dv)
    );
    float inv_len = rsqrt(dot(n_raw, n_raw) + 1e-12);
    return n_raw * inv_len;
}

// Full-precision fp32 depth checkpoint (T_bucket, D_acc_in_front) packed in uint2.
uint2 packDepthCheckpoint(float T, float D_acc)
{
    return uint2(asuint(T), asuint(D_acc));
}

void unpackDepthCheckpoint(uint2 e, out float T, out float D_acc)
{
    T = asfloat(e.x);
    D_acc = asfloat(e.y);
}

#endif // TRAINER_GEOMETRY_COMMON_SLANG
