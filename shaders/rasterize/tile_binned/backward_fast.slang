// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fast back-to-front tile-binned backward rasterizer for 8x8 or 16x8 tiles.
// Specialized for hardness == 1 (alpha-over), SPLAT_KERNEL == 0 (Gaussian), STBN off, stride == 1:
//   - One 32-lane warp covers the entire tile (1 vertical half2 pair/lane on 8x8, 2 pairs/lane on 16x8).
//   - Walks each live bucket back-to-front using rcp(1 - alpha) in half2, eliminating prefix scans.
//   - Reduces via WaveActiveSum (OpGroupNonUniformFAdd) + max_live skip + branchless half2 exp2.
//   - Accumulates into a single 48 B/splat AoS float atomic buffer (seed_aos).

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "checkpoint.slang"
#include "common/execution.slang"
#include "fast_common.slang"

// 2 warps/wg (64 threads) cuts workgroup barrier tail-stall and improves occupancy vs 4 warps/wg.
static const uint NUM_WARPS = 2u;
static const uint PAIRS_PER_LANE = TILE_AREA / (RASTER_BUCKET_SIZE * 2u);  // 1 on 8x8, 2 on 16x8
static const uint ROWS_PER_LANE = PAIRS_PER_LANE * 2u;

struct FastSlot
{
    float2 mean;
    float3 conic_log2;   // -(0.5 * log2(e)) * conic
    float  log2_amp;
    float  inv_amp;
    uint   gid;
    uint   rg;           // packed half2(r, g)
    uint   b_pad;        // packed half2(b, 0)
};

groupshared FastSlot gs_slots[NUM_WARPS][RASTER_BUCKET_SIZE];

void _backwardRasterizeFastImpl<let TRACK_SG : bool, let TRACK_BW : bool>(
    uint3 gid,
    uint3 gtid,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,
    StructuredBuffer<uint> live_bucket_total,
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> dL_dC_texture,
    // 12 floats/splat AoS: [0..1] mean2d, [2..4] conic, [5] amp, [6..8] color, [9..10] abs, [11] bw
    RWStructuredBuffer<float> seed_aos,
    uint track_blend_weight,
    float blend_weight_scale,
    uint track_screen_grad)
{
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = tid / RASTER_BUCKET_SIZE;

    uint live_total = live_bucket_total[0];
    uint group = gid.x + gid.y * LINEAR_DISPATCH_WIDTH;
    if (live_total == 0u || group > (live_total - 1u) / NUM_WARPS) return;
    uint slot_id = group * NUM_WARPS + warp_idx;
    bool bucket_valid = (slot_id < live_total);

    uint tile_idx = 0u, local_bucket = 0u;
    uint t_start = 0u, tile_count = 0u;
    uint tile_origin_x = 0u, tile_origin_y = 0u;
    uint cp_bucket = 0u, bucket_begin = 0u, bucket_end = 0u, bucket_count = 0u;

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 grid_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                       / uint2(TILE_WIDTH, TILE_HEIGHT);

    if (bucket_valid)
    {
        uint2 lb = live_buckets[slot_id];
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
        bucket_begin = local_bucket * RASTER_BUCKET_SIZE;
        bucket_end = min(bucket_begin + RASTER_BUCKET_SIZE, tile_count);
        bucket_count = (bucket_end > bucket_begin) ? (bucket_end - bucket_begin) : 0u;

        // Stage the bucket's splats in reverse (back-to-front) order.
        if (lane < bucket_count)
        {
            uint g_idx = sorted_gaussian_ids[t_start + bucket_end - 1u - lane];
            BlendData bd = blend_data[g_idx];
            FastSlot fs;
            fs.mean = bd.mean;
            fs.conic_log2 = bd.conic * NEG_HALF_LOG2E;
            float amp = bd.amplitude;
            fs.log2_amp = (amp > 0.0) ? log2(amp) : -100.0;
            fs.inv_amp = (amp > 0.0) ? (1.0 / amp) : 0.0;
            fs.gid = g_idx;
            fs.rg = packHalf2(bd.color.x, bd.color.y);
            fs.b_pad = packHalf2(bd.color.z, 0.0);
            gs_slots[warp_idx][lane] = fs;
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (!bucket_valid || bucket_count == 0u) return;

    uint col = lane % TILE_WIDTH;
    uint row_group = lane / TILE_WIDTH;
    uint row_base = row_group * ROWS_PER_LANE;
    uint px_x = tile_origin_x + col;
    uint py_base = tile_origin_y + row_base;

    float2 T_post[PAIRS_PER_LANE];
    half2 rec[PAIRS_PER_LANE];
    half2 dlp_r[PAIRS_PER_LANE];
    half2 dlp_g[PAIRS_PER_LANE];
    half2 dlp_b[PAIRS_PER_LANE];
    uint2 live_end[PAIRS_PER_LANE];
    uint lane_max_live = 0u;

    [unroll]
    for (uint p = 0u; p < PAIRS_PER_LANE; ++p)
    {
        float2 T_init = float2(0.0);
        float2 rec_init = float2(0.0);
        float2 dr = float2(0.0), dg = float2(0.0), db = float2(0.0);
        uint2 le = uint2(0u);
        [unroll]
        for (uint m = 0u; m < 2u; ++m)
        {
            uint local_row = row_base + p * 2u + m;
            uint py = tile_origin_y + local_row;
            if (px_x < frame_dim_px.x && py < frame_dim_px.y)
            {
                uint2 px = uint2(px_x, py);
                uint proc = gaussian_count_per_pixel[px];
                if (proc > bucket_begin)
                {
                    uint end_rel = min(proc - bucket_begin, bucket_count);
                    le[m] = end_rel;
                    lane_max_live = max(lane_max_live, end_rel);
                    float gain = camera[0].lensGain(px);
                    float4 dl = dL_dC_texture[px];
                    float3 dlr = dl.rgb * gain;
                    float4 out_px = output_image[px];
                    float T_final = 1.0 - out_px.a;
                    dr[m] = dlr.x * GRAD_HALF_SCALE;
                    dg[m] = dlr.y * GRAD_HALF_SCALE;
                    db[m] = dlr.z * GRAD_HALF_SCALE;
                    if (proc > bucket_end)
                    {
                        float T_end;
                        float3 C_end;
                        unpackCheckpoint(
                            raster_checkpoints[checkpointIndex(cp_bucket + 1u, local_row * TILE_WIDTH + col)],
                            T_end, C_end);
                        float3 C_behind = (out_px.rgb / gain) - C_end;
                        T_init[m] = T_end * T_HALF_SCALE;
                        rec_init[m] = ((dot(dlr, C_behind) - dl.a * T_final) / max(T_end, 1e-6)) * GRAD_HALF_SCALE;
                    }
                    else
                    {
                        T_init[m] = T_final * T_HALF_SCALE;
                        rec_init[m] = (-dl.a) * GRAD_HALF_SCALE;
                    }
                }
            }
        }
        T_post[p] = T_init;
        rec[p] = half2(rec_init);
        dlp_r[p] = half2(dr);
        dlp_g[p] = half2(dg);
        dlp_b[p] = half2(db);
        live_end[p] = le;
    }

    uint max_live = WaveActiveMax(lane_max_live);
    if (max_live == 0u) return;

    float px_xf = float(px_x) + 0.5;
    float py0_f = float(py_base) + 0.5;
    float fcol = float(col);
    float fcol2 = fcol * fcol;
    float tile_ox = float(tile_origin_x) + 0.5;
    float tile_oy = float(tile_origin_y) + 0.5;

    const half2 h_t_scale = half2(half(T_HALF_SCALE));

    for (uint s = bucket_count - max_live; s < bucket_count; ++s)
    {
        uint s_rev = bucket_count - 1u - s;
        FastSlot fs = gs_slots[warp_idx][s];

        float dx = fs.mean.x - px_xf;
        float dy0 = fs.mean.y - py0_f;
        float H = fs.conic_log2.x * dx;
        float K = fs.conic_log2.y * dx;
        float Y = fs.conic_log2.z * dy0 + K;
        float power_cur = fma(dx, H, fma(dy0, Y + K, fs.log2_amp));
        float diff_cur = fma(-2.0, Y, fs.conic_log2.z);
        float two_c = 2.0 * fs.conic_log2.z;

        float pow_p[PAIRS_PER_LANE * 2u];
        bool any_hit = false;
        [unroll]
        for (uint r = 0u; r < PAIRS_PER_LANE * 2u; ++r)
        {
            pow_p[r] = power_cur;
            uint pr = r >> 1u;
            uint mr = r & 1u;
            uint le = (mr == 0u) ? live_end[pr].x : live_end[pr].y;
            if (s_rev < le && power_cur >= MIN_ALPHA_LOG2)
                any_hit = true;
            power_cur += diff_cur;
            diff_cur += two_c;
        }
        if (!WaveActiveAnyTrue(any_hit))
            continue;

        float2 rg = unpackHalf2(fs.rg);
        float2 bp = unpackHalf2(fs.b_pad);
        half hr = half(rg.x), hg = half(rg.y), hb = half(bp.x);
        float3 conic = fs.conic_log2 * NEG_TWO_LN2;
        float dx_b = fs.mean.x - tile_ox;
        float dy_b = fs.mean.y - tile_oy;
        float dpx = fcol - dx_b;

        float w_sum = 0.0, w_y = 0.0, w_yy = 0.0;
        float cr_sum = 0.0, cg_sum = 0.0, cb_sum = 0.0;
        float ax_lane = 0.0, ay_lane = 0.0, bw_lane = 0.0;

        [unroll]
        for (uint p = 0u; p < PAIRS_PER_LANE; ++p)
        {
            float p0 = pow_p[p * 2u];
            float p1 = pow_p[p * 2u + 1u];
            bool v0 = (s_rev < live_end[p].x) && (p0 >= MIN_ALPHA_LOG2);
            bool v1 = (s_rev < live_end[p].y) && (p1 >= MIN_ALPHA_LOG2);
            bool unc0 = v0 && (p0 <= MAX_ALPHA_LOG2);
            bool unc1 = v1 && (p1 <= MAX_ALPHA_LOG2);
            float a0 = v0 ? (unc0 ? exp2(min(p0, 0.0)) : ALPHA_MAX) : 0.0;
            float a1 = v1 ? (unc1 ? exp2(min(p1, 0.0)) : ALPHA_MAX) : 0.0;
            float2 af = float2(a0, a1);
            float2 Tp_f = min(float2(T_HALF_SCALE), T_post[p] / (float2(1.0) - af));
            T_post[p] = Tp_f;
            half2 alpha = half2(af);
            half2 aT = half2(af * Tp_f);

            half2 delta = (hr * dlp_r[p] + hg * dlp_g[p] + hb * dlp_b[p]) - rec[p];
            rec[p] = alpha * delta + rec[p];
            half2 d_ln_a = aT * delta;

            float w0 = unc0 ? float(d_ln_a.x) : 0.0;
            float w1 = unc1 ? float(d_ln_a.y) : 0.0;
            float fr0 = float(row_base + p * 2u);
            float fr1 = fr0 + 1.0;

            w_sum += w0 + w1;
            w_y += w0 * fr0 + w1 * fr1;
            w_yy += w0 * (fr0 * fr0) + w1 * (fr1 * fr1);

            cr_sum += float(aT.x * dlp_r[p].x + aT.y * dlp_r[p].y);
            cg_sum += float(aT.x * dlp_g[p].x + aT.y * dlp_g[p].y);
            cb_sum += float(aT.x * dlp_b[p].x + aT.y * dlp_b[p].y);

            if (TRACK_SG && track_screen_grad != 0u)
            {
                float dpy0 = fr0 - dy_b;
                float dpy1 = fr1 - dy_b;
                ax_lane += abs(w0) * abs(conic.x * dpx + conic.y * dpy0)
                         + abs(w1) * abs(conic.x * dpx + conic.y * dpy1);
                ay_lane += abs(w0) * abs(conic.y * dpx + conic.z * dpy0)
                         + abs(w1) * abs(conic.y * dpx + conic.z * dpy1);
            }
            if (TRACK_BW && track_blend_weight != 0u)
                bw_lane += float(aT.x + aT.y);
        }

        float m00 = WaveActiveSum(w_sum);
        float m10 = WaveActiveSum(w_sum * fcol);
        float m20 = WaveActiveSum(w_sum * fcol2);
        float m01 = WaveActiveSum(w_y);
        float m11 = WaveActiveSum(w_y * fcol);
        float m02 = WaveActiveSum(w_yy);

        float sum_r = WaveActiveSum(cr_sum);
        float sum_g = WaveActiveSum(cg_sum);
        float sum_b = WaveActiveSum(cb_sum);
        float sum_ax = (TRACK_SG && track_screen_grad != 0u) ? WaveActiveSum(ax_lane) : 0.0;
        float sum_ay = (TRACK_SG && track_screen_grad != 0u) ? WaveActiveSum(ay_lane) : 0.0;
        float sum_bw = (TRACK_BW && track_blend_weight != 0u) ? WaveActiveSum(bw_lane) : 0.0;

        uint emit_lanes = (TRACK_BW ? 12u : (TRACK_SG ? 11u : 9u));
        if (lane < emit_lanes)
        {
            float s_dx = m10 - dx_b * m00;
            float s_dy = m01 - dy_b * m00;
            float out_val = 0.0;
            switch (lane)
            {
            case 0u:  out_val = (conic.x * s_dx + conic.y * s_dy) * GRAD_UNSCALE; break;
            case 1u:  out_val = (conic.y * s_dx + conic.z * s_dy) * GRAD_UNSCALE; break;
            case 2u:  out_val = (-0.5 * ((dx_b * dx_b) * m00 - 2.0 * dx_b * m10 + m20)) * GRAD_UNSCALE; break;
            case 3u:  out_val = (-((dx_b * dy_b) * m00 - dx_b * m01 - dy_b * m10 + m11)) * GRAD_UNSCALE; break;
            case 4u:  out_val = (-0.5 * ((dy_b * dy_b) * m00 - 2.0 * dy_b * m01 + m02)) * GRAD_UNSCALE; break;
            case 5u:  out_val = (m00 * fs.inv_amp) * GRAD_UNSCALE; break;
            case 6u:  out_val = sum_r * (SH_C0 * GRAD_UNSCALE); break;
            case 7u:  out_val = sum_g * (SH_C0 * GRAD_UNSCALE); break;
            case 8u:  out_val = sum_b * (SH_C0 * GRAD_UNSCALE); break;
            case 9u:  out_val = (TRACK_SG && track_screen_grad != 0u) ? (sum_ax * GRAD_UNSCALE) : 0.0; break;
            case 10u: out_val = (TRACK_SG && track_screen_grad != 0u) ? (sum_ay * GRAD_UNSCALE) : 0.0; break;
            case 11u: out_val = (TRACK_BW && track_blend_weight != 0u) ? (sum_bw * BW_UNSCALE * blend_weight_scale) : 0.0; break;
            }
            if (out_val != 0.0)
                InterlockedAdd(seed_aos[fs.gid * SEED_AOS_STRIDE + lane], out_val);
        }
    }
}

#define DEFINE_FAST_BWD_ENTRY(NAME, TSG, TBW)                                           \
[shader("compute")]                                                                     \
[numthreads(RASTER_BUCKET_SIZE * NUM_WARPS, 1, 1)]                                     \
void NAME(                                                                              \
    uint3 gid: SV_GroupID,                                                              \
    uint3 gtid: SV_GroupThreadID,                                                       \
    StructuredBuffer<BlendData> blend_data,                                             \
    StructuredBuffer<uint> tile_start,                                                  \
    StructuredBuffer<uint> tile_end,                                                    \
    StructuredBuffer<uint> sorted_gaussian_ids,                                         \
    StructuredBuffer<uint> bucket_offsets,                                              \
    StructuredBuffer<uint2> live_buckets,                                               \
    StructuredBuffer<uint> live_bucket_total,                                           \
    StructuredBuffer<uint2> raster_checkpoints,                                         \
    StructuredBuffer<CameraData> camera,                                                \
    RWTexture2D<float4> output_image,                                                   \
    RWTexture2D<uint> gaussian_count_per_pixel,                                         \
    RWTexture2D<float4> dL_dC_texture,                                                  \
    RWStructuredBuffer<float> seed_aos,                                                 \
    uniform uint track_blend_weight,                                                    \
    uniform float blend_weight_scale,                                                   \
    uniform uint track_screen_grad)                                                     \
{                                                                                       \
    _backwardRasterizeFastImpl<TSG, TBW>(                                               \
        gid, gtid, blend_data, tile_start, tile_end, sorted_gaussian_ids,               \
        bucket_offsets, live_buckets, live_bucket_total, raster_checkpoints,            \
        camera, output_image, gaussian_count_per_pixel, dL_dC_texture, seed_aos,        \
        track_blend_weight, blend_weight_scale, track_screen_grad);                     \
}

DEFINE_FAST_BWD_ENTRY(backwardRasterizeFast,        true,  true)
DEFINE_FAST_BWD_ENTRY(backwardRasterizeFastSG,      true,  false)
DEFINE_FAST_BWD_ENTRY(backwardRasterizeFastNoTrack, false, false)
