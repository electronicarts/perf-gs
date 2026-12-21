// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "optimizers/adam.slang"

// EV, red and blue chromaticity stops, then one response parameter per channel.
static const uint PPISP_PARAMS = 6;
static const uint PPISP_GRADIENT_SHARDS = 64;

[Differentiable]
float decodeSRGB(float x)
{
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

[Differentiable]
float encodeSRGB(float x)
{
    return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

[Differentiable]
float cameraResponse(float x, float offset)
{
    float slope = exp2(offset);
    // Extend by the endpoint tangents so out-of-gamut splat colors retain a gradient.
    if (x < 0.0) return x / slope;
    if (x > 1.0) return 1.0 + (x - 1.0) * slope;
    return x / (x + (1.0 - x) * slope);
}

[Differentiable]
float3 applyISP(float3 rgb, float3 exposure_wb, float3 response)
{
    // Unit geometric mean for the chromatic gains leaves the common gain in EV.
    float3 wb = float3(exposure_wb.y, -exposure_wb.y - exposure_wb.z, exposure_wb.z);
    float3 gain = exp2(exposure_wb.x + wb);
    float3 result;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
        result[c] = encodeSRGB(cameraResponse(decodeSRGB(rgb[c]) * gain[c], response[c]));
    return result;
}

float3 centeredParams(StructuredBuffer<float> params, uint view_slot, uint num_views, uint first)
{
    uint base = view_slot * PPISP_PARAMS + first;
    uint mean = num_views * PPISP_PARAMS + first;
    return float3(params[base] - params[mean],
                  params[base + 1u] - params[mean + 1u],
                  params[base + 2u] - params[mean + 2u]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ppispForward(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> ppisp_image,
    StructuredBuffer<float> params,
    uniform uint2 frame_dim,
    uniform uint view_slot,
    uniform uint num_views)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    // The rasterizer has already applied the fitted lens gain.
    float4 rgba = output_image[pixel];
    ppisp_image[pixel] = float4(applyISP(rgba.rgb, centeredParams(params, view_slot, num_views, 0u),
                                       centeredParams(params, view_slot, num_views, 3u)), rgba.a);
}

void accumulateGradient(RWStructuredBuffer<fixed_t> gradients, uint index, float value)
{
    if (!isfinite(value)) return;
#ifdef FIXED_POINT_INT32
    // Keep fp32 range and precision when int64 buffer atomics are unavailable.
    int current;
    InterlockedOr(gradients[index], 0, current);
    [allow_uav_condition]
    while (true)
    {
        int previous;
        InterlockedCompareExchange(gradients[index], current, asint(asfloat(current) + value), previous);
        if (previous == current) return;
        current = previous;
    }
#else
    InterlockedAdd(gradients[index], toFixed(value));
#endif
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ppispBackward(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> image_gradient,
    StructuredBuffer<float> params,
    RWStructuredBuffer<fixed_t> gradients,
    uniform uint2 frame_dim,
    uniform uint view_slot,
    uniform uint num_views)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    float4 seed = image_gradient[pixel];
    // The loss already zeros and reweights the STBN samples.
    if (all(seed.rgb == 0.0)) return;

    var rgb = diffPair(output_image[pixel].rgb);
    var exposure_wb = diffPair(centeredParams(params, view_slot, num_views, 0u));
    var response = diffPair(centeredParams(params, view_slot, num_views, 3u));
    bwd_diff(applyISP)(rgb, exposure_wb, response, seed.rgb);
    image_gradient[pixel] = float4(rgb.d, seed.a);

    float3 exposure_wb_sum = WaveActiveSum(exposure_wb.d);
    float3 response_sum = WaveActiveSum(response.d);
    if (WaveIsFirstLane())
    {
        uint tiles_x = (frame_dim.x + 7u) / 8u;
        uint shard = (gid.x + gid.y * tiles_x) % PPISP_GRADIENT_SHARDS;
        uint base = shard * PPISP_PARAMS;
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            if (exposure_wb_sum[c] != 0.0) accumulateGradient(gradients, base + c, exposure_wb_sum[c]);
            if (response_sum[c] != 0.0) accumulateGradient(gradients, base + c + 3u, response_sum[c]);
        }
    }
}

[shader("compute")]
[numthreads(PPISP_PARAMS, 1, 1)]
void ppispAdamStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> params,
    RWStructuredBuffer<float> moments,
    RWStructuredBuffer<fixed_t> gradients,
    uniform uint view_slot,
    uniform uint num_views,
    uniform float inv_pixels,
    uniform float lr_scale,
    uniform uint visit,
    uniform uint anchor_mean)
{
    uint c = dtid.x;
    float grad = 0.0;
    for (uint shard = 0u; shard < PPISP_GRADIENT_SHARDS; ++shard)
    {
        uint index = shard * PPISP_PARAMS + c;
#ifdef FIXED_POINT_INT32
        grad += asfloat(gradients[index]);
#else
        grad += fromFixed(gradients[index]);
#endif
        gradients[index] = fixed_t(0);
    }
    if (lr_scale == 0.0 || !isfinite(grad)) return;

    uint index = view_slot * PPISP_PARAMS + c;
    uint mean = num_views * PPISP_PARAMS + c;
    float p = params[index] - params[mean];
    float m = moments[2u * index], v = moments[2u * index + 1u];
    // Keep the response near sRGB when exposure and white balance explain the same error.
    float prior = c < 3u ? 0.002 : 0.05;
    float lr = c == 0u ? 0.04 : (c < 3u ? 0.02 : 0.002);
    float bc1 = 1.0 - pow(ADAM_BETA1, float(visit));
    float bc2 = 1.0 - pow(ADAM_BETA2, float(visit));
    float next = adam_scalar(p, grad * inv_pixels + prior * p, m, v,
                             lr * lr_scale, bc1, bc2);
    moments[2u * index] = m;
    moments[2u * index + 1u] = v;

    // Subtracting the running mean projects all views to zero mean after a sparse Adam update.
    float previous = params[index];
    float updated = previous + (next - p);
    params[index] = updated;
    if (anchor_mean != 0u)
        params[mean] += (updated - previous) / float(num_views);
}
