// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fused gradient of a 3x3 Gaussian SSIM window (InstantGS, arXiv:2612.29510).
// The two convolutions need a two-pixel image halo. Derivative maps stay in LDS.
#include "../common/stbn.slang"

static const uint TILE = 16;
static const uint THREADS = TILE * TILE;
static const uint IMAGE_WIDTH = TILE + 4;
static const uint MAP_WIDTH = TILE + 2;
static const float W[3] = {0.307801329123, 0.384397341753, 0.307801329123};
static const float C1 = 0.0001;
static const float C2 = 0.0009;

groupshared float3 image_x[IMAGE_WIDTH * IMAGE_WIDTH];
groupshared float3 image_y[IMAGE_WIDTH * IMAGE_WIDTH];
groupshared float3 map1[MAP_WIDTH * MAP_WIDTH];
groupshared float3 map2[MAP_WIDTH * MAP_WIDTH];
groupshared float3 map3[MAP_WIDTH * MAP_WIDTH];

bool insideFrame(int2 p, uint2 dims)
{
    return all(p >= int2(0)) && all(p < int2(dims));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ssimGradient3(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> target_image,
    RWTexture2D<float4> dL_dC,
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
    uniform uint2 frame_dim,
    uniform float lambda_ssim,
    uniform float w_alpha,
    uniform float lambda_l2)
{
    uint lane = gtid.y * TILE + gtid.x;
    int2 origin = int2(gid.xy * TILE);
    for (uint i = lane; i < IMAGE_WIDTH * IMAGE_WIDTH; i += THREADS)
    {
        int2 p = origin + int2(i % IMAGE_WIDTH, i / IMAGE_WIDTH) - 2;
        float3 x = 0.0, y = 0.0;
        if (insideFrame(p, frame_dim))
        {
            x = output_image[uint2(p)].rgb;
            y = target_image[uint2(p)].rgb;
        }
        image_x[i] = x;
        image_y[i] = y;
    }
    GroupMemoryBarrierWithGroupSync();

    // A one-pixel apron of SSIM derivatives is needed by the second convolution.
    for (uint i = lane; i < MAP_WIDTH * MAP_WIDTH; i += THREADS)
    {
        uint2 q = uint2(i % MAP_WIDTH, i / MAP_WIDTH);
        float3 m1 = 0.0, m2 = 0.0, m3 = 0.0;
        if (insideFrame(origin + int2(q) - 1, frame_dim))
        {
            float3 mx = 0.0, my = 0.0, xx = 0.0, yy = 0.0, xy = 0.0;
            [unroll]
            for (uint dy = 0; dy < 3; ++dy)
            {
                [unroll]
                for (uint dx = 0; dx < 3; ++dx)
                {
                    uint j = (q.y + dy) * IMAGE_WIDTH + q.x + dx;
                    float3 x = image_x[j], y = image_y[j];
                    float w = W[dx] * W[dy];
                    mx += w * x;
                    my += w * y;
                    xx += w * x * x;
                    yy += w * y * y;
                    xy += w * x * y;
                }
            }
            float3 a = 2.0 * mx * my + C1;
            float3 b = 2.0 * (xy - mx * my) + C2;
            float3 c = mx * mx + my * my + C1;
            float3 d = (xx - mx * mx) + (yy - my * my) + C2;
            float3 inv_cd = 1.0 / (c * d);
            float3 ds_dmx = 2.0 * b * (my - mx * a / c) * inv_cd;
            float3 ds_dvar = -a * b * inv_cd / d;
            float3 ds_dcov = 2.0 * a * inv_cd;
            m1 = ds_dmx - 2.0 * mx * ds_dvar - my * ds_dcov;
            m2 = 2.0 * ds_dvar;
            m3 = ds_dcov;
        }
        map1[i] = m1;
        map2[i] = m2;
        map3[i] = m3;
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 p = gid.xy * TILE + gtid.xy;
    if (any(p >= frame_dim)) return;
    if (!stbnSelected(stbn_table, p, stbn_dims, stbn_slice, stbn_tile_pixels))
    {
        dL_dC[p] = float4(0.0);
        return;
    }

    float3 cm1 = 0.0, cm2 = 0.0, cm3 = 0.0;
    [unroll]
    for (uint dy = 0; dy < 3; ++dy)
    {
        [unroll]
        for (uint dx = 0; dx < 3; ++dx)
        {
            uint j = (gtid.y + dy) * MAP_WIDTH + gtid.x + dx;
            float w = W[dx] * W[dy];
            cm1 += w * map1[j];
            cm2 += w * map2[j];
            cm3 += w * map3[j];
        }
    }
    uint center = (gtid.y + 2u) * IMAGE_WIDTH + (gtid.x + 2u);
    float3 x_rgb = image_x[center];
    float3 y_rgb = image_y[center];
    float3 diff = x_rgb - y_rgb;
    float3 grad_ssim = -(cm1 + x_rgb * cm2 + y_rgb * cm3);
    float3 grad_rgb = lambda_ssim * grad_ssim + (1.0 - lambda_ssim) * sign(diff);
    if (lambda_l2 > 0.0) grad_rgb += 2.0 * lambda_l2 * diff;
    float grad_alpha = w_alpha > 0.0 ? w_alpha * sign(output_image[p].a - target_image[p].a) : 0.0;
    dL_dC[p] = float4(grad_rgb, grad_alpha) * stbnWeight(stbn_tile_pixels);
}
