// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "common/execution.slang"

struct ImageUndistortParams
{
    uint width;
    uint height;
    float fx_old;
    float fy_old;
    float cx_old;
    float cy_old;
    float inv_fx_new;
    float inv_fy_new;
    float cx_new;
    float cy_new;
    float k1;
    float k2;
    float p1;
    float p2;
    uint _pad0;
    uint _pad1;
};

float4 unpackRgba8(uint packed)
{
    return float4(
        float(packed & 0xffu),
        float((packed >> 8u) & 0xffu),
        float((packed >> 16u) & 0xffu),
        float((packed >> 24u) & 0xffu));
}

uint packRgba8(float4 rgba)
{
    uint r = min(255u, uint(max(0.0, rgba.x + 0.5)));
    uint g = min(255u, uint(max(0.0, rgba.y + 0.5)));
    uint b = min(255u, uint(max(0.0, rgba.z + 0.5)));
    uint a = min(255u, uint(max(0.0, rgba.w + 0.5)));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

float4 sampleBorderZero(
    StructuredBuffer<uint> src,
    int x,
    int y,
    int width,
    int height)
{
    if (x < 0 || x >= width || y < 0 || y >= height)
        return float4(0.0, 0.0, 0.0, 0.0);
    return unpackRgba8(src[uint(y) * uint(width) + uint(x)]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void undistortRgba8(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> src_pixels,
    RWStructuredBuffer<uint> dst_pixels,
    uniform ImageUndistortParams params)
{
    uint idx = linearThreadIndex256(dtid);
    uint total = params.width * params.height;
    if (idx >= total)
        return;

    uint oy = idx / params.width;
    uint ox = idx - oy * params.width;

    float x = (float(ox) - params.cx_new) * params.inv_fx_new;
    float y = (float(oy) - params.cy_new) * params.inv_fy_new;

    float r2 = x * x + y * y;
    float radial = 1.0 + (params.k1 + params.k2 * r2) * r2;
    float xy2 = 2.0 * x * y;
    float xd = x * radial + params.p1 * xy2 + params.p2 * (r2 + 2.0 * x * x);
    float yd = y * radial + params.p1 * (r2 + 2.0 * y * y) + params.p2 * xy2;

    float sx = params.fx_old * xd + params.cx_old;
    float sy = params.fy_old * yd + params.cy_old;

    int x0 = int(floor(sx));
    int y0 = int(floor(sy));
    float fx = sx - float(x0);
    float fy = sy - float(y0);

    int w = int(params.width);
    int h = int(params.height);
    float4 p00 = sampleBorderZero(src_pixels, x0, y0, w, h);
    float4 p10 = sampleBorderZero(src_pixels, x0 + 1, y0, w, h);
    float4 p01 = sampleBorderZero(src_pixels, x0, y0 + 1, w, h);
    float4 p11 = sampleBorderZero(src_pixels, x0 + 1, y0 + 1, w, h);

    float4 top = lerp(p00, p10, fx);
    float4 bot = lerp(p01, p11, fx);
    float4 val = lerp(top, bot, fy);

    dst_pixels[idx] = packRgba8(val);
}
