// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Lightweight post-densify EMA tail averaging for opacity and log_scale.
// Stores float4(opacity, log_scale.xyz) per splat (16 B/splat).

#include "../common/types.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdate(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<float4> ema_buf,
    uniform float decay,
    uniform uint init_only,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid >= live) return;
    Gaussian3D g = gaussians[gid];
    float4 cur = float4(g.opacity, g.log_scale);
    if (init_only != 0u)
    {
        ema_buf[gid] = cur;
        return;
    }
    ema_buf[gid] = ema_buf[gid] * decay + cur * (1.0 - decay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaCommit(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<float4> ema_buf,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid >= live) return;
    Gaussian3D g = gaussians[gid];
    float4 e = ema_buf[gid];
    g.opacity = e.x;
    g.log_scale = e.yzw;
    gaussians[gid] = g;
}
