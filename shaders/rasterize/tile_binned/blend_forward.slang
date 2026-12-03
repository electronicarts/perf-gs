// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_BLEND_FORWARD_SLANG
#define TRAINER_BLEND_FORWARD_SLANG

#include "../../core/interfaces.slang"
#include "../../core/compositor.slang"
#include "checkpoint.slang"
#include "common/execution.slang"

static const float BLEND_T_EARLY_BREAK = 1e-4;
static const float BLEND_ALPHA_MAX = 0.99;
static const float BLEND_ALPHA_MIN = 1.0 / 255.0;

// Optional per-primitive depth source + bucket checkpoint sink for fused depth forward.
interface IDepthBlendSink
{
    float depthAt(uint primitive_id);
    void writeCheckpoint(uint cp_index, float D_acc);
}

struct NullDepthSink : IDepthBlendSink
{
    float depthAt(uint primitive_id) { return 0.0; }
    void writeCheckpoint(uint cp_index, float D_acc) {}
}

// Shared front-to-back tile blend (compositing, checkpoints, early-out) for any IPrimitiveSource, over
// N pixels of one tile that share each primitive load. When TRACK_DEPTH == 0, all depth branches fold out.
void blendForwardWithDepth<S : IPrimitiveSource, Sink : IDepthBlendSink, let N : int, let TRACK_DEPTH : int>(
    S src,
    Sink depth_sink,
    uint t_start,
    uint primitive_count,
    no_diff float2 pixel_center[N],
    bool valid_pixel[N],
    uint pixel_in_tile[N],
    uint tile_bucket_base,
    StructuredBuffer<uint> sorted_primitive_ids,
    RWStructuredBuffer<uint2> raster_checkpoints,
    float extinction_hardness,
    out float3 color[N],
    out float depth_acc[N],
    out float transmittance[N],
    out uint processed[N])
{
    Compositor compositor;
    compositor.hardness = extinction_hardness;

    // Pixels still blending: in the frame and not yet saturated.
    bool active[N];
    [unroll]
    for (int j = 0; j < N; ++j)
    {
        color[j] = float3(0.0);
        depth_acc[j] = 0.0;
        transmittance[j] = 1.0;
        processed[j] = 0u;
        active[j] = valid_pixel[j];
    }

    for (uint local_index = 0u; local_index < primitive_count; ++local_index)
    {
        bool bucket_start = (local_index % RASTER_BUCKET_SIZE) == 0u;
        uint bucket = tile_bucket_base + local_index / RASTER_BUCKET_SIZE;
        uint primitive_id = sorted_primitive_ids[t_start + local_index];
        let primitive = src.primitiveAt(primitive_id);
        float d_i = (TRACK_DEPTH != 0) ? depth_sink.depthAt(primitive_id) : 0.0;

        bool any_active = false;
        [unroll]
        for (int j = 0; j < N; ++j)
        {
            if (!active[j])
                continue;
            if (bucket_start)
            {
                uint cp_idx = checkpointIndex(bucket, pixel_in_tile[j]);
                raster_checkpoints[cp_idx] = packCheckpoint(transmittance[j], color[j]);
                if (TRACK_DEPTH != 0)
                    depth_sink.writeCheckpoint(cp_idx, depth_acc[j]);
            }

            float alpha = min(primitive.coverage(pixel_center[j]), BLEND_ALPHA_MAX);
            if (alpha >= BLEND_ALPHA_MIN)
            {
                float w_T = compositor.weight(alpha) * transmittance[j];
                color[j] += primitive.color() * w_T;
                if (TRACK_DEPTH != 0)
                    depth_acc[j] += d_i * w_T;
                transmittance[j] *= compositor.transmittance(alpha);
                processed[j] = local_index + 1u;
                active[j] = transmittance[j] >= BLEND_T_EARLY_BREAK;
            }
            any_active = any_active || active[j];
        }
        if (!any_active)
            break;
    }
}

void blendForward<S : IPrimitiveSource, let N : int>(
    S src,
    uint t_start,
    uint primitive_count,
    no_diff float2 pixel_center[N],
    bool valid_pixel[N],
    uint pixel_in_tile[N],
    uint tile_bucket_base,
    StructuredBuffer<uint> sorted_primitive_ids,
    RWStructuredBuffer<uint2> raster_checkpoints,
    float extinction_hardness,
    out float3 color[N],
    out float transmittance[N],
    out uint processed[N])
{
    NullDepthSink sink;
    float unused_depth[N];
    blendForwardWithDepth<S, NullDepthSink, N, 0>(
        src, sink, t_start, primitive_count, pixel_center, valid_pixel,
        pixel_in_tile, tile_bucket_base, sorted_primitive_ids,
        raster_checkpoints, extinction_hardness, color, unused_depth, transmittance, processed);
}

#endif // TRAINER_BLEND_FORWARD_SLANG
