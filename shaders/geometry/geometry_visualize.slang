// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Viewer visualization & raw readback kernels for rendered depth and camera-space surface normals.

#include "../common/types.slang"
#include "common.slang"

static const float3 VIEWER_BACKDROP = float3(0.055, 0.065, 0.080);
static const float VIS_MIN_ALPHA = 0.02;

// Polynomial Turbo colormap (Anton Mikhailov, 2019), t in [0, 1] -> perceptual sRGB.
float3 turboColormap(float x)
{
    x = saturate(x);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return saturate(float3(
        dot(v4, float4(0.13572138, 4.61539260, -42.66032258, 132.13108234))
            + dot(v2, float2(-152.94239396, 59.28637943)),
        dot(v4, float4(0.09140261, 2.19418839, 4.84296658, -14.18503333))
            + dot(v2, float2(4.27729857, 2.82956604)),
        dot(v4, float4(0.10667330, 12.64194608, -60.58204836, 110.36276771))
            + dot(v2, float2(-89.90310912, 27.34824973))
    ));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void clearDepthRange(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> disp_range)   // [min_disp_bits, max_disp_bits]
{
    if (dtid.x == 0u)
    {
        disp_range[0] = 0x7F7FFFFFu;   // +FLT_MAX
        disp_range[1] = 0u;            // 0.0
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void reduceDepthRange(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    RWStructuredBuffer<uint> disp_range,
    uniform uint2 frame_dim)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float4 da = rendered_depth[p];
    float D = da.x;
    float A = da.y;
    if (A < 0.1 || D <= 1e-5) return;

    float disp = 1.0 / D;
    uint bits = asuint(max(disp, 0.0));
    uint prev;
    InterlockedMin(disp_range[0], bits, prev);
    InterlockedMax(disp_range[1], bits, prev);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void visualizeDepth(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    StructuredBuffer<uint> disp_range,
    RWTexture2D<float4> vis_image,
    uniform uint2 frame_dim)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float4 da = rendered_depth[p];
    float D = da.x;
    float A = saturate(da.y);
    if (A < VIS_MIN_ALPHA || D <= 1e-5)
    {
        vis_image[p] = float4(VIEWER_BACKDROP, 1.0);
        return;
    }

    float d_min = asfloat(disp_range[0]);
    float d_max = asfloat(disp_range[1]);
    float span = max(d_max - d_min, 1e-6);
    float disp = 1.0 / D;
    float t = (d_max > d_min) ? saturate((disp - d_min) / span) : 0.5;
    float3 rgb = lerp(VIEWER_BACKDROP, turboColormap(t), A);
    vis_image[p] = float4(rgb, 1.0);
}

bool evalRenderedPixelNormal(
    uint2 p,
    uint2 frame_dim,
    RWTexture2D<float4> rendered_depth,
    CameraData cam,
    out float3 normal_cam,
    out float alpha_center)
{
    float4 center = rendered_depth[p];
    alpha_center = saturate(center.y);
    normal_cam = float3(0.0, 0.0, -1.0);
    if (alpha_center < VIS_MIN_ALPHA || center.x <= 1e-5)
        return false;

    int W = int(frame_dim.x);
    int H = int(frame_dim.y);
    float Du = 0.0;
    float Dv = 0.0;
    for (int dy = -GEOM_KERNEL_RADIUS; dy <= GEOM_KERNEL_RADIUS; ++dy)
    {
        int qy = clamp(int(p.y) + dy, 0, H - 1);
        for (int dx = -GEOM_KERNEL_RADIUS; dx <= GEOM_KERNEL_RADIUS; ++dx)
        {
            int qx = clamp(int(p.x) + dx, 0, W - 1);
            float4 tap = rendered_depth[uint2(uint(qx), uint(qy))];
            // Fall back to center depth on uncovered neighbors so silhouettes stay clean.
            float tap_d = (tap.y >= VIS_MIN_ALPHA && tap.x > 1e-5) ? tap.x : center.x;
            Du += gaussDerivWeightX(dx, dy) * tap_d;
            Dv += gaussDerivWeightY(dx, dy) * tap_d;
        }
    }

    float2 focal, principal;
    cameraIntrinsics(cam, focal, principal);
    normal_cam = surfaceNormalFromDepthGrad(
        center.x, Du, Dv, float2(p) + 0.5, focal, principal);
    return true;
}

// Raw float3 camera-space outward normal (+X right, +Y down, +Z forward; .w = 1 when valid else 0).
[shader("compute")]
[numthreads(16, 16, 1)]
void computeRenderedNormals(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> normal_out,
    uniform uint2 frame_dim)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float3 n_cam;
    float alpha;
    if (!evalRenderedPixelNormal(p, frame_dim, rendered_depth, camera[0], n_cam, alpha))
    {
        normal_out[p] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    normal_out[p] = float4(n_cam, 1.0);
}

// Standard OpenGL normal-map RGB display (+X right -> R, +Y up = -n.y -> G, +Z toward eye = -n.z -> B).
[shader("compute")]
[numthreads(16, 16, 1)]
void visualizeNormals(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> vis_image,
    uniform uint2 frame_dim)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float3 n_cam;
    float alpha;
    if (!evalRenderedPixelNormal(p, frame_dim, rendered_depth, camera[0], n_cam, alpha))
    {
        vis_image[p] = float4(VIEWER_BACKDROP, 1.0);
        return;
    }
    float3 display_n = float3(n_cam.x, -n_cam.y, -n_cam.z) * 0.5 + 0.5;
    float3 rgb = lerp(VIEWER_BACKDROP, saturate(display_n), alpha);
    vis_image[p] = float4(rgb, 1.0);
}
