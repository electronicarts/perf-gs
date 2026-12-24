// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fused projection + optional SH eval + tile count + pair emit.
// Replaces: binCount + shForward + depthSort + gatherTileCounts + scanTileOffsets + binEmit.
// Emits packed 32-bit sort keys: (tile_id << depth_bits) | quantized_depth, so a single
// RadixSort pass orders pairs by (tile_id, front-to-back depth).

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "../../primitives/gaussian/sh.slang"
#include "splat_tiles.slang"
#include "common/execution.slang"

groupshared uint gs_warp_total[8];  // ceil(256 / 32)
groupshared uint gs_block_base;
groupshared uint gs_act_word[8];    // 256 splats = 8 contiguous uint32 bitmask words

uint reserveBlockPairs(uint tid, uint count, RWStructuredBuffer<uint> pair_total)
{
    uint w_lane = WaveGetLaneIndex();
    uint w_size = WaveGetLaneCount();
    uint w_id = tid / w_size;
    uint n_warps = 256u / w_size;

    uint w_excl = WavePrefixSum(count);
    uint w_sum = WaveActiveSum(count);
    if (w_lane == 0u)
        gs_warp_total[w_id] = w_sum;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u)
    {
        uint acc = 0u;
        for (uint w = 0u; w < n_warps; ++w)
        {
            uint t = gs_warp_total[w];
            gs_warp_total[w] = acc;
            acc += t;
        }
        uint base = 0u;
        if (acc > 0u)
            InterlockedAdd(pair_total[0], acc, base);
        gs_block_base = base;
    }
    GroupMemoryBarrierWithGroupSync();
    return gs_block_base + gs_warp_total[w_id] + w_excl;
}

uint encodeDepthKey(float depth, uint depth_bits, float depth_scale)
{
    uint levels = 1u << depth_bits;
    float q = depth / (depth + depth_scale);
    return min(uint(q * float(levels)), levels - 1u);
}

void emitSplatPairs(
    SplatTiles tiles,
    uint gid,
    uint off,
    uint count,
    float depth_vs,
    uint tiles_x,
    uint depth_bits,
    float depth_scale,
    uint max_sort_pairs,
    RWStructuredBuffer<uint> tile_keys,
    RWStructuredBuffer<uint> values)
{
    if (off >= max_sort_pairs) return;
    uint end = min(off + count, max_sort_pairs);
    uint pair = off;
    uint depth_q = encodeDepthKey(depth_vs, depth_bits, depth_scale);
    bool rows = tiles.row_major();
    uint first = rows ? tiles.tile_min.y : tiles.tile_min.x;
    uint last = rows ? tiles.tile_max.y : tiles.tile_max.x;
    for (uint strip = first; strip <= last && pair < end; ++strip)
    {
        uint lo, hi;
        if (!tiles.span(rows, strip, lo, hi)) continue;
        for (uint index = lo; index <= hi && pair < end; ++index)
        {
            uint tile_id = rows ? (strip * tiles_x + index) : (index * tiles_x + strip);
            tile_keys[pair] = (tile_id << depth_bits) | depth_q;
            values[pair] = gid;
            ++pair;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binProjectEmit(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<Projected2DGaussian> projected_2d,
    RWStructuredBuffer<BlendData> blend_data,
    RWStructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<uint> pair_total,
    RWStructuredBuffer<uint> tile_keys,
    RWStructuredBuffer<uint> values,
    RWStructuredBuffer<uint> active_bits,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<float> filter_3D,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform float z_near,
    uniform float compact_box_mult,
    uniform uint depth_bits,
    uniform float depth_scale,
    uniform uint write_structure_data,
    uniform uint emit_active_bits,
    uniform uint max_sort_pairs,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint tid = gtid.x;
    if (emit_active_bits != 0u && tid < 8u)
        gs_act_word[tid] = 0u;
    if (emit_active_bits != 0u)
        GroupMemoryBarrierWithGroupSync();
    uint live = min(num_gaussians_counter[0], max_splats);
    uint count = 0u;
    float depth_vs = 0.0;
    SplatTiles tiles;

    if (write_structure_data != 0u && gid < max_splats)
        tile_count_per_gaussian[gid] = 0u;

    if (gid < live && cluster_visible[gid / CLUSTER_SIZE] != 0u)
    {
        Gaussian3D g = gaussians[gid];
        float2 mean_2d; float3 cov2d; float cov2d_det; float comp;
        float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;

        GaussianModel model;
        model.mean = g.mean;
        model.log_scale = g.log_scale;
        model.rot_quat = g.rot_quat;
        model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);

        BlendData bd;
        bd.mean = mean_2d;
        bd.conic = conicFromCov(cov2d);
        bd.amplitude = splatAmplitude(g.opacity, comp);
        bd.color = shDC(g.sh0);
        bd.opacity = g.opacity;

        if (write_structure_data != 0u)
        {
            Projected2DGaussian proj;
            proj.mean = mean_2d;
            proj.cov2d = cov2d;
            proj.depth_vs = depth_vs;
            proj.opacity_compensation = comp;
            projected_2d[gid] = proj;
        }

        if (depth_vs >= z_near && SplatTiles.make(bd, camera[0].image_size, compact_box_mult, tiles))
        {
            uint2 unused_tile;
            count = tiles.walk(0xFFFFFFFFu, unused_tile);
            if (count > 0u)
                blend_data[gid] = bd;
            if (write_structure_data != 0u)
                tile_count_per_gaussian[gid] = count;
        }
    }

    if (emit_active_bits != 0u && count > 0u)
        InterlockedOr(gs_act_word[tid >> 5u], 1u << (tid & 31u));
    uint off = reserveBlockPairs(tid, count, pair_total);
    if (emit_active_bits != 0u && tid < 8u)
    {
        uint word_idx = ((gid - tid) >> 5u) + tid;
        uint bit_words = (max_splats + 31u) >> 5u;
        if (word_idx < bit_words)
            active_bits[word_idx] = gs_act_word[tid];
    }
    if (count == 0u) return;

    uint tiles_x = (uint(camera[0].image_size.x) + TILE_WIDTH - 1u) / TILE_WIDTH;
    emitSplatPairs(tiles, gid, off, count, depth_vs, tiles_x, depth_bits,
                   depth_scale, max_sort_pairs, tile_keys, values);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binProjectEmitSH(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> features_rest,
    RWStructuredBuffer<Projected2DGaussian> projected_2d,
    RWStructuredBuffer<BlendData> blend_data,
    RWStructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<uint> pair_total,
    RWStructuredBuffer<uint> tile_keys,
    RWStructuredBuffer<uint> values,
    RWStructuredBuffer<uint> active_bits,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<float> filter_3D,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform float z_near,
    uniform float compact_box_mult,
    uniform uint depth_bits,
    uniform float depth_scale,
    uniform uint write_structure_data,
    uniform uint emit_active_bits,
    uniform uint max_sort_pairs,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint tid = gtid.x;
    if (emit_active_bits != 0u && tid < 8u)
        gs_act_word[tid] = 0u;
    if (emit_active_bits != 0u)
        GroupMemoryBarrierWithGroupSync();
    uint live = min(num_gaussians_counter[0], max_splats);
    uint count = 0u;
    float depth_vs = 0.0;
    SplatTiles tiles;

    if (write_structure_data != 0u && gid < max_splats)
        tile_count_per_gaussian[gid] = 0u;

    if (gid < live && cluster_visible[gid / CLUSTER_SIZE] != 0u)
    {
        Gaussian3D g = gaussians[gid];
        float2 mean_2d; float3 cov2d; float cov2d_det; float comp;
        float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;

        GaussianModel model;
        model.mean = g.mean;
        model.log_scale = g.log_scale;
        model.rot_quat = g.rot_quat;
        model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);

        BlendData bd;
        bd.mean = mean_2d;
        bd.conic = conicFromCov(cov2d);
        bd.amplitude = splatAmplitude(g.opacity, comp);
        bd.color = shDC(g.sh0);
        bd.opacity = g.opacity;

        if (write_structure_data != 0u)
        {
            Projected2DGaussian proj;
            proj.mean = mean_2d;
            proj.cov2d = cov2d;
            proj.depth_vs = depth_vs;
            proj.opacity_compensation = comp;
            projected_2d[gid] = proj;
        }

        if (depth_vs >= z_near && SplatTiles.make(bd, camera[0].image_size, compact_box_mult, tiles))
        {
            uint2 unused_tile;
            count = tiles.walk(0xFFFFFFFFu, unused_tile);
            if (count > 0u)
            {
                if (active_sh_degree > 0u)
                {
                    float3 cam_center = cameraCenterWorld(camera[0].view_matrix);
                    uint active_coeffs = (active_sh_degree + 1u) * (active_sh_degree + 1u) - 1u;
                    float3 rest[SH_REST_COEFFS] = loadSHRestActive(
                        features_rest, gid, rest_floats, active_coeffs);
                    bd.color = max(shColorFromMean(g.sh0, rest, g.mean, cam_center,
                                                   int(active_sh_degree)), 0.0);
                }
                else
                {
                    bd.color = max(bd.color, 0.0);
                }
                blend_data[gid] = bd;
            }
            if (write_structure_data != 0u)
                tile_count_per_gaussian[gid] = count;
        }
    }

    if (emit_active_bits != 0u && count > 0u)
        InterlockedOr(gs_act_word[tid >> 5u], 1u << (tid & 31u));
    uint off = reserveBlockPairs(tid, count, pair_total);
    if (emit_active_bits != 0u && tid < 8u)
    {
        uint word_idx = ((gid - tid) >> 5u) + tid;
        uint bit_words = (max_splats + 31u) >> 5u;
        if (word_idx < bit_words)
            active_bits[word_idx] = gs_act_word[tid];
    }
    if (count == 0u) return;

    uint tiles_x = (uint(camera[0].image_size.x) + TILE_WIDTH - 1u) / TILE_WIDTH;
    emitSplatPairs(tiles, gid, off, count, depth_vs, tiles_x, depth_bits,
                   depth_scale, max_sort_pairs, tile_keys, values);
}
