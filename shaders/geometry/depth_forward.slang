// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Expected-depth forward rasterizer reusing the frame's sorted tile splat lists.
// Walks the exact front-to-back Compositor path of rasterize/tile_binned/forward.slang so
// per-pixel stop counts and transmittances agree bit-for-bit with the color forward.

#include "../common/types.slang"
#include "../common/math.slang"
#include "../primitives/gaussian/eval.slang"
#include "../primitives/gaussian/blend.slang"
#include "../core/compositor.slang"
#include "../rasterize/tile_binned/checkpoint.slang"
#include "../rasterize/tile_binned/blend_forward.slang"
#include "common.slang"

static const uint DEPTH_PIXELS_PER_THREAD = 2u;
static const uint DEPTH_TILE_ROWS_PER_PASS = TILE_HEIGHT / DEPTH_PIXELS_PER_THREAD;
static const uint DEPTH_TILES_PER_GROUP = 2u;

void blendDepthTile<let WRITE_CHECKPOINTS : int>(
    uint3 gid,
    uint3 gtid,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> depth_checkpoints,
    RWTexture2D<float4> rendered_depth,
    float extinction_hardness)
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint2 tile = uint2(gid.x, gid.y * DEPTH_TILES_PER_GROUP + gtid.y / DEPTH_TILE_ROWS_PER_PASS);
    if (tile.y >= num_tiles.y) return;

    uint tile_idx = tile.y * num_tiles.x + tile.x;
    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    uint tile_bucket_base = bucket_offsets[tile_idx];

    uint2 pixel[DEPTH_PIXELS_PER_THREAD];
    float2 pixel_center[DEPTH_PIXELS_PER_THREAD];
    bool valid_pixel[DEPTH_PIXELS_PER_THREAD];
    bool active[DEPTH_PIXELS_PER_THREAD];
    uint pixel_in_tile[DEPTH_PIXELS_PER_THREAD];
    float D_acc[DEPTH_PIXELS_PER_THREAD];
    float T[DEPTH_PIXELS_PER_THREAD];

    [unroll]
    for (uint j = 0u; j < DEPTH_PIXELS_PER_THREAD; ++j)
    {
        uint2 in_tile = uint2(gtid.x, gtid.y % DEPTH_TILE_ROWS_PER_PASS + j * DEPTH_TILE_ROWS_PER_PASS);
        pixel[j] = tile * tile_dim + in_tile;
        pixel_center[j] = float2(pixel[j]) + 0.5;
        valid_pixel[j] = pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
        active[j] = valid_pixel[j];
        pixel_in_tile[j] = in_tile.y * TILE_WIDTH + in_tile.x;
        D_acc[j] = 0.0;
        T[j] = 1.0;
    }

    Compositor compositor;
    compositor.hardness = extinction_hardness;

    GaussianSource src;
    src.blend_data = blend_data;

    for (uint local_index = 0u; local_index < tile_count; ++local_index)
    {
        bool bucket_start = (local_index % RASTER_BUCKET_SIZE) == 0u;
        uint bucket = tile_bucket_base + local_index / RASTER_BUCKET_SIZE;
        uint splat_id = sorted_gaussian_ids[t_start + local_index];
        let primitive = src.primitiveAt(splat_id);
        float d_i = projected_2d[splat_id].depth_vs;

        bool any_active = false;
        [unroll]
        for (uint j = 0u; j < DEPTH_PIXELS_PER_THREAD; ++j)
        {
            if (!active[j])
                continue;
            if (WRITE_CHECKPOINTS != 0 && bucket_start)
            {
                depth_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] =
                    packDepthCheckpoint(T[j], D_acc[j]);
            }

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
    for (uint j = 0u; j < DEPTH_PIXELS_PER_THREAD; ++j)
    {
        if (!valid_pixel[j])
            continue;
        float A = 1.0 - T[j];
        float D_exp = (A > DEPTH_MIN_ALPHA) ? (D_acc[j] / A) : 0.0;
        rendered_depth[pixel[j]] = float4(D_exp, A, D_acc[j], 0.0);
    }
}

[shader("compute")]
[numthreads(TILE_WIDTH, DEPTH_TILE_ROWS_PER_PASS * DEPTH_TILES_PER_GROUP, 1)]
void depthForward(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> depth_checkpoints,
    RWTexture2D<float4> rendered_depth,
    uniform float extinction_hardness)
{
    blendDepthTile<1>(
        gid, gtid, blend_data, projected_2d, tile_start, tile_end,
        sorted_gaussian_ids, camera, bucket_offsets, depth_checkpoints,
        rendered_depth, extinction_hardness);
}

// Render-only depth forward (viewer & evaluation): omits checkpoint writes and buffer allocation.
[shader("compute")]
[numthreads(TILE_WIDTH, DEPTH_TILE_ROWS_PER_PASS * DEPTH_TILES_PER_GROUP, 1)]
void depthForwardVis(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> depth_checkpoints,
    RWTexture2D<float4> rendered_depth,
    uniform float extinction_hardness)
{
    blendDepthTile<0>(
        gid, gtid, blend_data, projected_2d, tile_start, tile_end,
        sorted_gaussian_ids, camera, bucket_offsets, depth_checkpoints,
        rendered_depth, extinction_hardness);
}
