// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Transposed per-splat / per-bucket backward for rendered expected depth:
// propagates depth_gradient = (dL/dD_acc, dL_geom/dA) into:
//   - grad_depth_vs (direct view-space z seed, converted to 3D mean grad by applyDepthMeanGrad)
//   - grad_mean2d_x/y, grad_conic_a/b/c, grad_amplitude, grad_opacity (coverage seeds, consumed
//     jointly with photometric seeds by projection_backward.slang).

#include "../common/types.slang"
#include "../common/math.slang"
#include "../primitives/gaussian/project.slang"
#include "../primitives/gaussian/eval.slang"
#include "../primitives/gaussian/blend.slang"
#include "../core/compositor.slang"
#include "../common/stbn.slang"
#include "../rasterize/tile_binned/checkpoint.slang"
#include "common.slang"

static const uint DEPTH_NUM_WARPS = TILE_AREA / RASTER_BUCKET_SIZE;
static const float DEPTH_ALPHA_MAX = 0.99;
static const float DEPTH_ALPHA_MIN_TRACK = 1.0 / 255.0;

uint depthBucketWaveLane(uint bucket_lane)
{
    return (WaveGetLaneIndex() & ~(RASTER_BUCKET_SIZE - 1u)) + bucket_lane;
}

void depthBlendPrefixExclusive<let N : int>(
    vector<float, N> T_step,
    vector<float, N> dLdD_weight,
    uint lane,
    out vector<float, N> T_prefix,
    out vector<float, N> dLdD_in_front_prefix)
{
    vector<float, N> a = T_step;
    vector<float, N> b = dLdD_weight;
    [unroll]
    for (uint d = 1u; d < RASTER_BUCKET_SIZE; d <<= 1u)
    {
        uint src = depthBucketWaveLane((lane >= d) ? (lane - d) : 0u);
        vector<float, N> a_lo = WaveReadLaneAt(a, src);
        vector<float, N> b_lo = WaveReadLaneAt(b, src);
        if (lane >= d)
        {
            b = b_lo + a_lo * b;
            a = a_lo * a;
        }
    }
#if COMPOSITOR_HARDNESS_ONE
    T_prefix = a / T_step;
    dLdD_in_front_prefix = b - T_prefix * dLdD_weight;
#else
    uint prev = depthBucketWaveLane((lane >= 1u) ? (lane - 1u) : 0u);
    vector<float, N> a_prev = WaveReadLaneAt(a, prev);
    vector<float, N> b_prev = WaveReadLaneAt(b, prev);
    T_prefix = (lane >= 1u) ? a_prev : vector<float, N>(1.0);
    dLdD_in_front_prefix = (lane >= 1u) ? b_prev : vector<float, N>(0.0);
#endif
}

void depthBlendPrefixExclusive(
    float T_step,
    float dLdD_weight,
    uint lane,
    out float T_prefix,
    out float dLdD_in_front_prefix)
{
    vector<float, 1> t, s;
    depthBlendPrefixExclusive<1>(vector<float, 1>(T_step), vector<float, 1>(dLdD_weight), lane, t, s);
    T_prefix = t.x;
    dLdD_in_front_prefix = s.x;
}

#ifndef BACKWARD_PIXEL_STRIDE
#define BACKWARD_PIXEL_STRIDE 1u
#endif

#if STBN_ENABLED
static const uint DEPTH_STBN_VISIT_CAPACITY = STBN_MAX_TILE_PIXELS;
groupshared uint gs_depth_stbn_visit[DEPTH_NUM_WARPS][DEPTH_STBN_VISIT_CAPACITY];
static const uint DEPTH_STAGED_PIXELS = DEPTH_STBN_VISIT_CAPACITY;
#else
static const uint DEPTH_STAGED_PIXELS = TILE_AREA / BACKWARD_PIXEL_STRIDE;
#endif

groupshared float2 gs_dLdD[TILE_AREA];       // .x = dL/dD_acc, .y = dL/dA
groupshared float  gs_depth_Tfinal[TILE_AREA];
groupshared float  gs_Dacc_total[TILE_AREA];
groupshared uint   gs_depth_processed[TILE_AREA];
groupshared uint   gs_depth_max_processed;
groupshared uint2  gs_depth_checkpoints[DEPTH_NUM_WARPS][DEPTH_STAGED_PIXELS];

static const int DEPTH_PIXELS_PER_STEP = 2;
typealias DepthStepVector = vector<float, DEPTH_PIXELS_PER_STEP>;

[shader("compute")]
[numthreads(TILE_AREA, 1, 1)]
void depthBackwardPerSplat(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> depth_checkpoints,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> rendered_depth,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> depth_gradient,
    RWStructuredBuffer<fixed_t> grad_depth_vs,
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,
    uniform uint pixel_phase,
#if STBN_ENABLED
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    uniform float extinction_hardness)
{
    uint tid = gtid.x;
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 num_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                      / uint2(TILE_WIDTH, TILE_HEIGHT);
    uint tile_idx = gid.x;
    uint tile_x = tile_idx % num_tiles.x;
    uint tile_y = tile_idx / num_tiles.x;
    if (tile_y >= num_tiles.y) return;

    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    if (tile_count == 0u) return;

    uint tile_bucket_base = bucket_offsets[tile_idx];
    uint tile_origin_x = tile_x * TILE_WIDTH;
    uint tile_origin_y = tile_y * TILE_HEIGHT;
    uint2 my_pixel = uint2(tile_origin_x + (tid % TILE_WIDTH),
                           tile_origin_y + (tid / TILE_WIDTH));
    bool my_pixel_valid = (my_pixel.x < frame_dim_px.x && my_pixel.y < frame_dim_px.y);

#if STBN_ENABLED
    uint stbn_base = stbnBlockBase(uint2(tile_origin_x, tile_origin_y), stbn_dims, stbn_slice);
    uint visit_count = stbnActive(stbn_tile_pixels)
        ? min(stbnTileCount(stbn_table, stbn_base), DEPTH_STBN_VISIT_CAPACITY)
        : TILE_AREA;
    if (tid < visit_count)
        gs_depth_stbn_visit[0][tid] = stbnPixelAtSlot(stbn_table, stbn_base, tid);
#else
    uint visit_count = TILE_AREA;
#endif

    if (my_pixel_valid)
    {
        float4 dg = depth_gradient[my_pixel];
        float4 rd = rendered_depth[my_pixel];
        gs_dLdD[tid] = dg.xy;
        gs_depth_Tfinal[tid] = 1.0 - rd.y;
        gs_Dacc_total[tid] = rd.z;
        gs_depth_processed[tid] = gaussian_count_per_pixel[my_pixel];
    }
    else
    {
        gs_dLdD[tid] = float2(0.0);
        gs_depth_Tfinal[tid] = 1.0;
        gs_Dacc_total[tid] = 0.0;
        gs_depth_processed[tid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) gs_depth_max_processed = 0u;
    GroupMemoryBarrierWithGroupSync();
#if STBN_ENABLED
    if (stbnSelected(stbn_table, my_pixel, stbn_dims, stbn_slice, stbn_tile_pixels))
        InterlockedMax(gs_depth_max_processed, gs_depth_processed[tid]);
#else
    InterlockedMax(gs_depth_max_processed, gs_depth_processed[tid]);
#endif
    GroupMemoryBarrierWithGroupSync();
    uint max_processed = gs_depth_max_processed;

    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = tid / RASTER_BUCKET_SIZE;
    uint num_buckets = (max_processed + RASTER_BUCKET_SIZE - 1u) / RASTER_BUCKET_SIZE;

    [loop]
    for (uint base_bucket = 0u; base_bucket < num_buckets; base_bucket += DEPTH_NUM_WARPS)
    {
        uint bucket = base_bucket + warp_idx;
        bool bucket_valid = (bucket < num_buckets);
        uint local_splat = bucket * RASTER_BUCKET_SIZE + lane;
        bool splat_valid = bucket_valid && (local_splat < tile_count);

        uint g_idx = 0u;
        BlendData blend_only_data;
        float d_i = 0.0;
        if (splat_valid)
        {
            g_idx = sorted_gaussian_ids[t_start + local_splat];
            blend_only_data = blend_data[g_idx];
            d_i = projected_2d[g_idx].depth_vs;
        }

        float2 acc_mean2d = float2(0.0);
        float3 acc_conic = float3(0.0);
        float  acc_amplitude = 0.0;
        float  acc_opacity = 0.0;
        float  acc_depth = 0.0;

        GaussianPrimitive prim = splat_valid ? GaussianPrimitive.make(blend_only_data)
                                             : GaussianPrimitive.none();
        uint cp_bucket = tile_bucket_base + bucket;
        uint bucket_first_splat = bucket * RASTER_BUCKET_SIZE;

        GroupMemoryBarrierWithGroupSync();
        if (bucket_valid)
        {
            uint cp_base = checkpointIndex(cp_bucket, 0u);
#if STBN_ENABLED
            for (uint k = lane; k < visit_count; k += RASTER_BUCKET_SIZE)
                gs_depth_checkpoints[warp_idx][k] =
                    depth_checkpoints[cp_base + gs_depth_stbn_visit[0][k]];
#else
            uint phase = pixel_phase % BACKWARD_PIXEL_STRIDE;
            for (uint k = lane; k < DEPTH_STAGED_PIXELS; k += RASTER_BUCKET_SIZE)
                gs_depth_checkpoints[warp_idx][k] =
                    depth_checkpoints[cp_base + phase + k * BACKWARD_PIXEL_STRIDE];
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        [loop]
        for (uint v = 0u; v < visit_count; ++v)
        {
#if STBN_ENABLED
            uint p = gs_depth_stbn_visit[0][v];
            uint checkpoint_slot = v;
#else
            uint p = v;
#endif
            uint processed = gs_depth_processed[p];
            if (processed <= bucket_first_splat)
                continue;

#if !STBN_ENABLED
            if (BACKWARD_PIXEL_STRIDE > 1u &&
                (p % BACKWARD_PIXEL_STRIDE) != (pixel_phase % BACKWARD_PIXEL_STRIDE))
                continue;
            uint checkpoint_slot = (p - (pixel_phase % BACKWARD_PIXEL_STRIDE))
                                   / BACKWARD_PIXEL_STRIDE;
#endif
            bool contributes = splat_valid && (local_splat < processed);

            float T_checkpoint, D_checkpoint;
            unpackDepthCheckpoint(gs_depth_checkpoints[warp_idx][checkpoint_slot],
                                  T_checkpoint, D_checkpoint);

            float2 pixel_center = float2(tile_origin_x + (p % TILE_WIDTH),
                                         tile_origin_y + (p / TILE_WIDTH)) + 0.5;

            float alpha = 0.0;
            float alpha_grad_scale = 0.0;
            if (contributes)
            {
                float alpha_raw = prim.coverage(pixel_center);
                alpha = min(alpha_raw, DEPTH_ALPHA_MAX);
                alpha_grad_scale = (alpha_raw <= DEPTH_ALPHA_MAX) ? 1.0 : 0.0;
                if (alpha < DEPTH_ALPHA_MIN_TRACK)
                {
                    alpha = 0.0;
                    alpha_grad_scale = 0.0;
                }
            }

            Compositor comp;
            comp.hardness = extinction_hardness;
            float T_step = comp.transmittance(alpha);

            float2 dLdDA = gs_dLdD[p];
            float g_D = dLdDA.x;
            float g_A = dLdDA.y;
            float dLdD_c = g_D * d_i;
            float dLdD_weight = dLdD_c * comp.weight(alpha);

            float T_prefix, dLdD_in_front_prefix;
            depthBlendPrefixExclusive(T_step, dLdD_weight, lane, T_prefix, dLdD_in_front_prefix);

            float T_i = T_checkpoint * T_prefix;
            float alpha_T = comp.weight(alpha) * T_i;
            float dLdD_contrib = dLdD_weight * T_i;
            float dLdD_in_front = g_D * D_checkpoint + T_checkpoint * dLdD_in_front_prefix;

            if (contributes)
            {
                float T_final = gs_depth_Tfinal[p];
                float D_total = gs_Dacc_total[p];

                acc_depth += g_D * alpha_T;

                float dLdD_behind = g_D * D_total - dLdD_in_front - dLdD_contrib;
                float dL_dalpha = comp.coverageGrad(
                    alpha, dLdD_c, T_i, dLdD_behind, g_A, T_final);

                var dp_prim = diffPair(prim);
                bwd_diff(primitiveCoverage<GaussianPrimitive>)(
                    dp_prim, pixel_center, dL_dalpha * alpha_grad_scale);

                acc_mean2d += dp_prim.d.mean;
                acc_conic += dp_prim.d.conic;
                acc_amplitude += dp_prim.d.amplitude;
                acc_opacity += dp_prim.d.opacity;
            }
        }

        if (splat_valid)
        {
            if (BACKWARD_PIXEL_STRIDE > 1u)
            {
                float s = float(BACKWARD_PIXEL_STRIDE);
                acc_mean2d *= s;
                acc_conic *= s;
                acc_amplitude *= s;
                acc_opacity *= s;
                acc_depth *= s;
            }
            InterlockedAdd(grad_depth_vs[g_idx], toFixed(acc_depth));
            InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
            InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
            InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
            InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
            InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
            InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude));
#if SPLAT_KERNEL == 3
            InterlockedAdd(grad_opacity[g_idx], toFixed(acc_opacity));
#endif
        }
    }
}

[shader("compute")]
[numthreads(TILE_AREA, 1, 1)]
void depthBackwardPerBucket(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,
    StructuredBuffer<uint> live_bucket_total,
    StructuredBuffer<uint2> depth_checkpoints,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> rendered_depth,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> depth_gradient,
    RWStructuredBuffer<fixed_t> grad_depth_vs,
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,
    uniform uint pixel_phase,
#if STBN_ENABLED
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    uniform float extinction_hardness)
{
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = tid / RASTER_BUCKET_SIZE;

    uint live_total = live_bucket_total[0];
    uint group = gid.x + gid.y * LINEAR_DISPATCH_WIDTH;
    if (live_total == 0u || group > (live_total - 1u) / DEPTH_NUM_WARPS) return;
    uint slot = group * DEPTH_NUM_WARPS + warp_idx;
    bool bucket_valid = (slot < live_total);

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 grid_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                       / uint2(TILE_WIDTH, TILE_HEIGHT);

    uint tile_idx = 0u, local_bucket = 0u;
    uint t_start = 0u, tile_count = 0u;
    uint tile_origin_x = 0u, tile_origin_y = 0u;
    uint cp_bucket = 0u, bucket_first_splat = 0u;
    if (bucket_valid)
    {
        uint2 lb = live_buckets[slot];
        tile_idx = lb.x;
        local_bucket = lb.y;
        uint tile_x = tile_idx % grid_tiles.x;
        uint tile_y = tile_idx / grid_tiles.x;
        tile_origin_x = tile_x * TILE_WIDTH;
        tile_origin_y = tile_y * TILE_HEIGHT;
        t_start = tile_start[tile_idx];
        uint t_end = tile_end[tile_idx];
        tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
        cp_bucket = bucket_offsets[tile_idx] + local_bucket;
        bucket_first_splat = local_bucket * RASTER_BUCKET_SIZE;
    }

    uint phase = pixel_phase % BACKWARD_PIXEL_STRIDE;
#if STBN_ENABLED
    uint visit_count = 0u;
    if (bucket_valid)
    {
        uint stbn_base = stbnBlockBase(uint2(tile_origin_x, tile_origin_y), stbn_dims, stbn_slice);
        visit_count = stbnActive(stbn_tile_pixels)
            ? min(stbnTileCount(stbn_table, stbn_base), DEPTH_STBN_VISIT_CAPACITY)
            : TILE_AREA;
        uint cp_base = checkpointIndex(cp_bucket, 0u);
        for (uint k = lane; k < visit_count; k += RASTER_BUCKET_SIZE)
        {
            uint p = stbnPixelAtSlot(stbn_table, stbn_base, k);
            gs_depth_stbn_visit[warp_idx][k] = p;
            gs_depth_checkpoints[warp_idx][k] = depth_checkpoints[cp_base + p];
        }
    }
#else
    uint visit_count = TILE_AREA;
    if (bucket_valid)
    {
        uint cp_base = checkpointIndex(cp_bucket, 0u);
        for (uint k = lane; k < DEPTH_STAGED_PIXELS; k += RASTER_BUCKET_SIZE)
            gs_depth_checkpoints[warp_idx][k] =
                depth_checkpoints[cp_base + phase + k * BACKWARD_PIXEL_STRIDE];
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (!bucket_valid) return;

    uint local_splat = local_bucket * RASTER_BUCKET_SIZE + lane;
    bool splat_valid = (local_splat < tile_count);
    uint g_idx = 0u;
    BlendData blend_only_data;
    float d_i = 0.0;
    if (splat_valid)
    {
        g_idx = sorted_gaussian_ids[t_start + local_splat];
        blend_only_data = blend_data[g_idx];
        d_i = projected_2d[g_idx].depth_vs;
    }

    float2 acc_mean2d = float2(0.0);
    float3 acc_conic = float3(0.0);
    float  acc_amplitude = 0.0;
    float  acc_opacity = 0.0;
    float  acc_depth = 0.0;

    GaussianPrimitive prim = splat_valid ? GaussianPrimitive.make(blend_only_data)
                                         : GaussianPrimitive.none();
    Compositor comp;
    comp.hardness = extinction_hardness;

#if STBN_ENABLED
    uint slot_count = visit_count;
#else
    uint slot_count = DEPTH_STAGED_PIXELS;
#endif

    [loop]
    for (uint v = 0u; v < slot_count; v += DEPTH_PIXELS_PER_STEP)
    {
        uint slot_arr[DEPTH_PIXELS_PER_STEP];
        uint2 pixel[DEPTH_PIXELS_PER_STEP];
        uint processed[DEPTH_PIXELS_PER_STEP];
        uint max_processed = 0u;
        [unroll]
        for (uint j = 0u; j < DEPTH_PIXELS_PER_STEP; ++j)
        {
            slot_arr[j] = min(v + j, slot_count - 1u);
#if STBN_ENABLED
            uint p = gs_depth_stbn_visit[warp_idx][slot_arr[j]];
#else
            uint p = phase + slot_arr[j] * BACKWARD_PIXEL_STRIDE;
#endif
            pixel[j] = uint2(tile_origin_x + (p % TILE_WIDTH), tile_origin_y + (p / TILE_WIDTH));
            bool visited = (v + j < slot_count)
                && pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
            processed[j] = visited ? gaussian_count_per_pixel[pixel[j]] : 0u;
            max_processed = max(max_processed, processed[j]);
            pixel[j] = min(pixel[j], frame_dim_px - 1u);
        }
        if (max_processed <= bucket_first_splat)
            continue;

        bool contributes[DEPTH_PIXELS_PER_STEP];
        float2 pixel_center[DEPTH_PIXELS_PER_STEP];
        float alpha[DEPTH_PIXELS_PER_STEP];
        bool alpha_unclamped[DEPTH_PIXELS_PER_STEP];
        float T_checkpoint[DEPTH_PIXELS_PER_STEP];
        float D_checkpoint[DEPTH_PIXELS_PER_STEP];
        float g_D[DEPTH_PIXELS_PER_STEP];
        float g_A[DEPTH_PIXELS_PER_STEP];
        float dLdD_c[DEPTH_PIXELS_PER_STEP];
        float T_final[DEPTH_PIXELS_PER_STEP];
        float D_total[DEPTH_PIXELS_PER_STEP];
        DepthStepVector T_step;
        DepthStepVector dLdD_weight;

        [unroll]
        for (uint j = 0u; j < DEPTH_PIXELS_PER_STEP; ++j)
        {
            contributes[j] = splat_valid && (local_splat < processed[j]);
            pixel_center[j] = float2(pixel[j]) + 0.5;
            unpackDepthCheckpoint(gs_depth_checkpoints[warp_idx][slot_arr[j]],
                                  T_checkpoint[j], D_checkpoint[j]);
            float4 dg = depth_gradient[pixel[j]];
            float4 rd = rendered_depth[pixel[j]];
            g_D[j] = dg.x;
            g_A[j] = dg.y;
            T_final[j] = 1.0 - rd.y;
            D_total[j] = rd.z;
            dLdD_c[j] = g_D[j] * d_i;

            alpha[j] = 0.0;
            alpha_unclamped[j] = false;
            if (contributes[j])
            {
                float alpha_raw = prim.coverage(pixel_center[j]);
                alpha[j] = min(alpha_raw, DEPTH_ALPHA_MAX);
                alpha_unclamped[j] = (alpha_raw <= DEPTH_ALPHA_MAX);
                if (alpha[j] < DEPTH_ALPHA_MIN_TRACK)
                {
                    alpha[j] = 0.0;
                    alpha_unclamped[j] = false;
                }
            }
            T_step[j] = comp.transmittance(alpha[j]);
            dLdD_weight[j] = dLdD_c[j] * comp.weight(alpha[j]);
        }

        DepthStepVector T_prefix, dLdD_in_front_prefix;
        depthBlendPrefixExclusive(T_step, dLdD_weight, lane, T_prefix, dLdD_in_front_prefix);

        [unroll]
        for (uint j = 0u; j < DEPTH_PIXELS_PER_STEP; ++j)
        {
            float T_i = T_checkpoint[j] * T_prefix[j];
            float alpha_T = comp.weight(alpha[j]) * T_i;
            float dLdD_contrib = dLdD_weight[j] * T_i;
            float dLdD_in_front = g_D[j] * D_checkpoint[j] + T_checkpoint[j] * dLdD_in_front_prefix[j];

            if (contributes[j])
            {
                acc_depth += g_D[j] * alpha_T;

                float dLdD_behind = g_D[j] * D_total[j] - dLdD_in_front - dLdD_contrib;
                float dL_dalpha = comp.coverageGrad(
                    alpha[j], dLdD_c[j], T_i, dLdD_behind, g_A[j], T_final[j]);

                var dp_prim = diffPair(prim);
                bwd_diff(primitiveCoverage<GaussianPrimitive>)(
                    dp_prim, pixel_center[j], alpha_unclamped[j] ? dL_dalpha : 0.0);

                acc_mean2d += dp_prim.d.mean;
                acc_conic += dp_prim.d.conic;
                acc_amplitude += dp_prim.d.amplitude;
                acc_opacity += dp_prim.d.opacity;
            }
        }
    }

    if (splat_valid)
    {
        if (BACKWARD_PIXEL_STRIDE > 1u)
        {
            float s = float(BACKWARD_PIXEL_STRIDE);
            acc_mean2d *= s;
            acc_conic *= s;
            acc_amplitude *= s;
            acc_opacity *= s;
            acc_depth *= s;
        }
        InterlockedAdd(grad_depth_vs[g_idx], toFixed(acc_depth));
        InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
        InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
        InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
        InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
        InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
        InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude));
#if SPLAT_KERNEL == 3
        InterlockedAdd(grad_opacity[g_idx], toFixed(acc_opacity));
#endif
    }
}

// Applies J^T for depth_vs = dot(view_matrix[2].xyz, mean) + view_matrix[2].w after projectionBackward,
// and resets grad_depth_vs for the next step.
[shader("compute")]
[numthreads(256, 1, 1)]
void applyDepthMeanGrad(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> cluster_visible,
    RWStructuredBuffer<fixed_t> grad_depth_vs,
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    fixed_t seed_d = grad_depth_vs[gid];
    if (seed_d == fixed_t(0)) return;
    grad_depth_vs[gid] = fixed_t(0);

    float gd = fromFixed(seed_d);
    float3 view_row_z = camera[0].view_matrix[2].xyz;
    float3 dm = gd * view_row_z;
    InterlockedAdd(grad_mean_x[gid], toFixed(dm.x));
    InterlockedAdd(grad_mean_y[gid], toFixed(dm.y));
    InterlockedAdd(grad_mean_z[gid], toFixed(dm.z));
}
