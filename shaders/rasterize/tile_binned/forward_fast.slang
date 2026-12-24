// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fast tile-binned forward rasterizer with groupshared cooperative splat loading.
// Specialized for hardness == 1 (alpha-over) and SPLAT_KERNEL == 0 (Gaussian):
//   - One 32-lane warp owns one full tile (2 pixels/lane on 8x8, 4 pixels/lane on 16x8).
//   - Warps cooperatively load 32-splat buckets into groupshared (32 B/splat), eliminating
//     redundant random global BlendData gathers.
//   - Evaluates coverage via conic_log2 FMA forward differences + exp2, with warp-wide skips
//     and exact checkpoint/early-break compatibility with both backward kernels.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "checkpoint.slang"
#include "common/execution.slang"
#include "fast_common.slang"

static const uint FWD_TILES_PER_GROUP = 4u;
static const uint FWD_PIXELS_PER_LANE = TILE_AREA / RASTER_BUCKET_SIZE;  // 2 on 8x8, 4 on 16x8
static const uint FWD_PAIRS_PER_LANE = FWD_PIXELS_PER_LANE / 2u;

static const float FWD_T_EARLY_BREAK = 1e-4;
static const float FWD_ALPHA_MIN = 1.0 / 255.0;

struct ForwardSlot
{
    float2 mean;
    float3 conic_log2;  // -(0.5 * log2(e)) * conic
    float  log2_amp;
    uint   rg;          // packHalf2(r, g)
    uint   b_pad;       // packHalf2(b, 0)
};

groupshared ForwardSlot gs_fwd[FWD_TILES_PER_GROUP][RASTER_BUCKET_SIZE];
groupshared uint gs_warp_active[FWD_TILES_PER_GROUP];

[shader("compute")]
[numthreads(RASTER_BUCKET_SIZE * FWD_TILES_PER_GROUP, 1, 1)]
void forwardRasterizeFast(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> raster_checkpoints,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel)
{
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = gtid.x / RASTER_BUCKET_SIZE;

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint total_tiles = num_tiles.x * num_tiles.y;

    uint tile_idx = gid.x * FWD_TILES_PER_GROUP + warp_idx;
    bool tile_valid = (tile_idx < total_tiles);

    uint tile_x = tile_valid ? (tile_idx % num_tiles.x) : 0u;
    uint tile_y = tile_valid ? (tile_idx / num_tiles.x) : 0u;
    uint tile_origin_x = tile_x * TILE_WIDTH;
    uint tile_origin_y = tile_y * TILE_HEIGHT;

    uint t_start = tile_valid ? tile_start[tile_idx] : 0u;
    uint t_end = tile_valid ? tile_end[tile_idx] : 0u;
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    uint tile_bucket_base = tile_valid ? bucket_offsets[tile_idx] : 0u;

    uint col = lane % TILE_WIDTH;
    uint row_group = lane / TILE_WIDTH;
    uint row_base = row_group * FWD_PIXELS_PER_LANE;
    uint px_x = tile_origin_x + col;
    float px_xf = float(px_x) + 0.5;
    float py0_f = float(tile_origin_y + row_base) + 0.5;

    float3 C[FWD_PIXELS_PER_LANE];
    float T[FWD_PIXELS_PER_LANE];
    uint processed[FWD_PIXELS_PER_LANE];
    bool valid[FWD_PIXELS_PER_LANE];
    bool active[FWD_PIXELS_PER_LANE];
    bool lane_active = false;

    [unroll]
    for (uint r = 0u; r < FWD_PIXELS_PER_LANE; ++r)
    {
        uint py = tile_origin_y + row_base + r;
        C[r] = float3(0.0);
        T[r] = 1.0;
        processed[r] = 0u;
        bool v = tile_valid && (px_x < frame_dim_px.x && py < frame_dim_px.y);
        valid[r] = v;
        active[r] = v;
        lane_active = lane_active || v;
    }

    uint num_buckets = (tile_count + RASTER_BUCKET_SIZE - 1u) / RASTER_BUCKET_SIZE;
    bool warp_active = tile_valid && (num_buckets > 0u) && WaveActiveAnyTrue(lane_active);
    uint b = 0u;
    while (true)
    {
        bool do_bucket = warp_active && (b < num_buckets);
        uint bucket_begin = b * RASTER_BUCKET_SIZE;
        uint b_count = do_bucket ? min(RASTER_BUCKET_SIZE, tile_count - bucket_begin) : 0u;
        uint cp_bucket = tile_bucket_base + b;

        if (do_bucket)
        {
            // Write checkpoints for all pixels still active entering this bucket (matches blendForward).
            [unroll]
            for (uint r = 0u; r < FWD_PIXELS_PER_LANE; ++r)
            {
                if (active[r])
                {
                    uint p_in_tile = (row_base + r) * TILE_WIDTH + col;
                    raster_checkpoints[checkpointIndex(cp_bucket, p_in_tile)] =
                        packCheckpoint(T[r], C[r]);
                }
            }

            // Cooperatively load this bucket's splats into LDS.
            if (lane < b_count)
            {
                uint g_idx = sorted_gaussian_ids[t_start + bucket_begin + lane];
                BlendData bd = blend_data[g_idx];
                ForwardSlot fs;
                fs.mean = bd.mean;
                fs.conic_log2 = bd.conic * NEG_HALF_LOG2E;
                float amp = bd.amplitude;
                fs.log2_amp = (amp > 0.0) ? log2(amp) : -100.0;
                fs.rg = packHalf2(bd.color.x, bd.color.y);
                fs.b_pad = packHalf2(bd.color.z, 0.0);
                gs_fwd[warp_idx][lane] = fs;
            }
        }
        if (lane == 0u)
            gs_warp_active[warp_idx] = do_bucket ? 1u : 0u;
        GroupMemoryBarrierWithGroupSync();

        if ((gs_warp_active[0] | gs_warp_active[1] | gs_warp_active[2] | gs_warp_active[3]) == 0u)
            break;

        if (do_bucket)
        {
            for (uint s = 0u; s < b_count; ++s)
            {
                ForwardSlot fs = gs_fwd[warp_idx][s];

                float dx = fs.mean.x - px_xf;
                float dy0 = fs.mean.y - py0_f;
                float H = fs.conic_log2.x * dx;
                float K = fs.conic_log2.y * dx;
                float Y = fs.conic_log2.z * dy0 + K;
                float power_cur = fma(dx, H, fma(dy0, Y + K, fs.log2_amp));
                float diff_cur = fma(-2.0, Y, fs.conic_log2.z);
                float two_c = 2.0 * fs.conic_log2.z;

                float pow_p[FWD_PIXELS_PER_LANE];
                bool any_hit = false;
                [unroll]
                for (uint r = 0u; r < FWD_PIXELS_PER_LANE; ++r)
                {
                    pow_p[r] = power_cur;
                    if (active[r] && power_cur >= MIN_ALPHA_LOG2)
                        any_hit = true;
                    power_cur += diff_cur;
                    diff_cur += two_c;
                }
                if (!WaveActiveAnyTrue(any_hit))
                    continue;

                float2 rg = unpackHalf2(fs.rg);
                float2 bp = unpackHalf2(fs.b_pad);
                float3 col_rgb = float3(rg.x, rg.y, bp.x);
                uint local_index = bucket_begin + s;

                bool new_lane_active = false;
                [unroll]
                for (uint p = 0u; p < FWD_PAIRS_PER_LANE; ++p)
                {
                    uint r0 = p * 2u;
                    uint r1 = r0 + 1u;
                    if (active[r0] && pow_p[r0] >= MIN_ALPHA_LOG2)
                    {
                        float alpha = (pow_p[r0] >= MAX_ALPHA_LOG2)
                            ? ALPHA_MAX : exp2(min(pow_p[r0], 0.0));
                        if (alpha >= FWD_ALPHA_MIN)
                        {
                            float w = alpha * T[r0];
                            C[r0] += col_rgb * w;
                            T[r0] *= (1.0 - alpha);
                            processed[r0] = local_index + 1u;
                            active[r0] = (T[r0] >= FWD_T_EARLY_BREAK);
                        }
                    }
                    if (active[r1] && pow_p[r1] >= MIN_ALPHA_LOG2)
                    {
                        float alpha = (pow_p[r1] >= MAX_ALPHA_LOG2)
                            ? ALPHA_MAX : exp2(min(pow_p[r1], 0.0));
                        if (alpha >= FWD_ALPHA_MIN)
                        {
                            float w = alpha * T[r1];
                            C[r1] += col_rgb * w;
                            T[r1] *= (1.0 - alpha);
                            processed[r1] = local_index + 1u;
                            active[r1] = (T[r1] >= FWD_T_EARLY_BREAK);
                        }
                    }
                    new_lane_active = new_lane_active || active[r0] || active[r1];
                }
                lane_active = new_lane_active;
                if (!WaveActiveAnyTrue(lane_active))
                {
                    warp_active = false;
                    break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        ++b;
    }

    if (!tile_valid) return;

    [unroll]
    for (uint r = 0u; r < FWD_PIXELS_PER_LANE; ++r)
    {
        if (!valid[r]) continue;
        uint2 px = uint2(px_x, tile_origin_y + row_base + r);
        output_image[px] = float4(C[r] * camera[0].lensGain(px), 1.0 - T[r]);
        gaussian_count_per_pixel[px] = processed[r];
    }
}
