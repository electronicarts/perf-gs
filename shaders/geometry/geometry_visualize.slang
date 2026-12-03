// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Viewer visualization & raw readback kernels for rendered depth and camera-space surface normals.

#include "../common/types.slang"
#include "../common/math.slang"
#include "../primitives/gaussian/eval.slang"
#include "../primitives/gaussian/blend.slang"
#include "../core/compositor.slang"
#include "../rasterize/tile_binned/blend_forward.slang"
#include "common.slang"

static const float3 VIEWER_BACKDROP = float3(0.055, 0.065, 0.080);
static const float VIS_MIN_ALPHA = 0.02;
static const uint VIS_PIXELS_PER_THREAD = 2u;
static const uint VIS_TILE_ROWS_PER_PASS = TILE_HEIGHT / VIS_PIXELS_PER_THREAD;
static const uint VIS_TILES_PER_GROUP = 2u;

// Render-only expected depth pass for the viewer (when switching visualization mode at runtime)
// and offline evaluation, without allocating or writing training checkpoints.
[shader("compute")]
[numthreads(TILE_WIDTH, VIS_TILE_ROWS_PER_PASS * VIS_TILES_PER_GROUP, 1)]
void depthForwardVis(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> rendered_depth,
    uniform float extinction_hardness)
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint2 tile = uint2(gid.x, gid.y * VIS_TILES_PER_GROUP + gtid.y / VIS_TILE_ROWS_PER_PASS);
    if (tile.y >= num_tiles.y) return;

    uint tile_idx = tile.y * num_tiles.x + tile.x;
    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;

    uint2 pixel[VIS_PIXELS_PER_THREAD];
    float2 pixel_center[VIS_PIXELS_PER_THREAD];
    bool valid_pixel[VIS_PIXELS_PER_THREAD];
    bool active[VIS_PIXELS_PER_THREAD];
    float D_acc[VIS_PIXELS_PER_THREAD];
    float T[VIS_PIXELS_PER_THREAD];

    [unroll]
    for (uint j = 0u; j < VIS_PIXELS_PER_THREAD; ++j)
    {
        uint2 in_tile = uint2(gtid.x, gtid.y % VIS_TILE_ROWS_PER_PASS + j * VIS_TILE_ROWS_PER_PASS);
        pixel[j] = tile * tile_dim + in_tile;
        pixel_center[j] = float2(pixel[j]) + 0.5;
        valid_pixel[j] = pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
        active[j] = valid_pixel[j];
        D_acc[j] = 0.0;
        T[j] = 1.0;
    }

    Compositor compositor;
    compositor.hardness = extinction_hardness;
    GaussianSource src;
    src.blend_data = blend_data;

    for (uint local_index = 0u; local_index < tile_count; ++local_index)
    {
        uint splat_id = sorted_gaussian_ids[t_start + local_index];
        let primitive = src.primitiveAt(splat_id);
        float d_i = projected_2d[splat_id].depth_vs;

        bool any_active = false;
        [unroll]
        for (uint j = 0u; j < VIS_PIXELS_PER_THREAD; ++j)
        {
            if (!active[j])
                continue;
            float alpha = min(primitive.coverage(pixel_center[j]), BLEND_ALPHA_MAX);
            if (alpha >= BLEND_ALPHA_MIN)
            {
                D_acc[j] += d_i * compositor.weight(alpha) * T[j];
                T[j] *= compositor.transmittance(alpha);
                active[j] = T[j] >= BLEND_T_EARLY_BREAK;
            }
            any_active = any_active || active[j];
        }
        if (!any_active)
            break;
    }

    [unroll]
    for (uint j = 0u; j < VIS_PIXELS_PER_THREAD; ++j)
    {
        if (!valid_pixel[j])
            continue;
        float A = 1.0 - T[j];
        float D_exp = (A > DEPTH_MIN_ALPHA) ? (D_acc[j] / A) : 0.0;
        rendered_depth[pixel[j]] = float4(D_exp, A, D_acc[j], 0.0);
    }
}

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

// Frame-independent log-depth visualization in [depth_near, depth_far] (near = warm/red, far = cool/blue).
[shader("compute")]
[numthreads(16, 16, 1)]
void visualizeDepth(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    RWTexture2D<float4> vis_image,
    uniform uint2 frame_dim,
    uniform float depth_near,
    uniform float depth_far)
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

    float z_near = max(depth_near, 1e-4);
    float z_far = max(depth_far, z_near * 1.01);
    float log_span = max(log(z_far / z_near), 1e-6);
    float u = saturate(log(max(D, z_near) / z_near) / log_span);
    float3 rgb = lerp(VIEWER_BACKDROP, turboColormap(1.0 - u), A);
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

// Screen-space (OpenGL +X right, +Y up, +Z toward eye) or world-space (R^T * n_cam) normal visualization.
[shader("compute")]
[numthreads(16, 16, 1)]
void visualizeNormals(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> vis_image,
    uniform uint2 frame_dim,
    uniform uint world_space)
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
    float3 display_n;
    if (world_space != 0u)
    {
        float3x3 R = float3x3(camera[0].view_matrix);
        float3 n_world = normalize(mul(transpose(R), n_cam));
        display_n = n_world * 0.5 + 0.5;
    }
    else
    {
        display_n = float3(n_cam.x, -n_cam.y, -n_cam.z) * 0.5 + 0.5;
    }
    float3 rgb = lerp(VIEWER_BACKDROP, saturate(display_n), alpha);
    vis_image[p] = float4(rgb, 1.0);
}
