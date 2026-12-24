// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Adam optimizer step
#include "../common/math.slang"
#include "../common/types.slang"

#include "common/execution.slang"
#include "adam_common.slang"

struct AdamConfig
{
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_opacity;
    float lr_color;
    float bias_correction1;
    float bias_correction2;
    float beta1;
    float beta2;
    float eps;
    float w_opacity_entropy;
    float w_scale_decoupled;
    uint step;  // seeds bf16 stochastic rounding
};

[shader("compute")]
[numthreads(256, 1, 1)]
void adamStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    RWStructuredBuffer<fixed_t> grad_log_scale_x,
    RWStructuredBuffer<fixed_t> grad_log_scale_y,
    RWStructuredBuffer<fixed_t> grad_log_scale_z,
    RWStructuredBuffer<fixed_t> grad_rot_w,
    RWStructuredBuffer<fixed_t> grad_rot_x,
    RWStructuredBuffer<fixed_t> grad_rot_y,
    RWStructuredBuffer<fixed_t> grad_rot_z,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    // Cluster-cull mask; all ones when culling is disabled.
    StructuredBuffer<uint> cluster_visible,
    uniform AdamConfig cfg,
    uniform float pixels_per_step)
{
    uint idx = dtid.x;
    if (idx >= num_gaussians_counter[0]) return;
    if (cluster_visible[idx / CLUSTER_SIZE] == 0u) return;

    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);

    float3 g_mean = float3(
        fromFixed(grad_mean_x[idx]), fromFixed(grad_mean_y[idx]), fromFixed(grad_mean_z[idx])
    ) * inv_pixels;

    float3 g_log_scale = float3(
        fromFixed(grad_log_scale_x[idx]), fromFixed(grad_log_scale_y[idx]), fromFixed(grad_log_scale_z[idx])
    ) * inv_pixels;

    float4 g_rot = float4(
        fromFixed(grad_rot_w[idx]), fromFixed(grad_rot_x[idx]),
        fromFixed(grad_rot_y[idx]), fromFixed(grad_rot_z[idx])
    ) * inv_pixels;

    float g_op = fromFixed(grad_opacity[idx]) * inv_pixels;

    float3 g_color = float3(
        fromFixed(grad_color_r[idx]), fromFixed(grad_color_g[idx]), fromFixed(grad_color_b[idx])
    ) * inv_pixels;

    bool any_bad = any(isnan(g_mean)) || any(isinf(g_mean))
                || any(isnan(g_log_scale)) || any(isinf(g_log_scale))
                || any(isnan(g_rot)) || any(isinf(g_rot))
                || isnan(g_op) || isinf(g_op)
                || any(isnan(g_color)) || any(isinf(g_color));
    if (any_bad) return;

    Gaussian3D g = gaussians[idx];
    AdamState old_state = adam_state[idx];
    AdamMoments s = loadAdamMoments(old_state);

    g.mean = adam_vec3(g.mean, g_mean, s.mean_m, s.mean_v,
                       cfg.lr_mean, cfg.bias_correction1, cfg.bias_correction2,
                       cfg.beta1, cfg.beta2, cfg.eps);

    float3 old_scale = g.log_scale;
    g.log_scale = adam_vec3(g.log_scale, g_log_scale, s.log_scale_m, s.log_scale_v,
                            cfg.lr_scale, cfg.bias_correction1, cfg.bias_correction2,
                            cfg.beta1, cfg.beta2, cfg.eps);
    if (cfg.w_scale_decoupled > 0.0)
    {
        g.log_scale.x = decoupled_penalty(g.log_scale.x, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.x), s.log_scale_v.x, cfg.bias_correction2, cfg.eps);
        g.log_scale.y = decoupled_penalty(g.log_scale.y, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.y), s.log_scale_v.y, cfg.bias_correction2, cfg.eps);
        g.log_scale.z = decoupled_penalty(g.log_scale.z, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.z), s.log_scale_v.z, cfg.bias_correction2, cfg.eps);
    }

    g.rot_quat = adam_vec4(g.rot_quat, g_rot, s.rot_m, s.rot_v,
                           cfg.lr_rot, cfg.bias_correction1, cfg.bias_correction2,
                           cfg.beta1, cfg.beta2, cfg.eps);

    normalizeGaussian3D(g);

    float old_opacity_raw = g.opacity;
    g.opacity = adam_scalar(g.opacity, g_op, s.opacity_m, s.opacity_v,
                            cfg.lr_opacity, cfg.bias_correction1, cfg.bias_correction2,
                            cfg.beta1, cfg.beta2, cfg.eps);
    if (cfg.w_opacity_entropy > 0.0)
    {
        float p = sigmoid(old_opacity_raw);
        if (p > ENTROPY_PROB_CUTOFF && p < 1.0 - ENTROPY_PROB_CUTOFF)
        {
            float inv_count = 1.0 / max(float(num_gaussians_counter[0]), 1.0);
            float entropy = cfg.w_opacity_entropy * inv_count * (p * (1.0 - p) * -old_opacity_raw);
            g.opacity = decoupled_penalty(g.opacity, cfg.lr_opacity,
                entropy, s.opacity_v, cfg.bias_correction2, cfg.eps);
        }
    }

    g.sh0 = adam_vec3(g.sh0, g_color, s.color_m, s.color_v,
                      cfg.lr_color, cfg.bias_correction1, cfg.bias_correction2,
                      cfg.beta1, cfg.beta2, cfg.eps);

    gaussians[idx] = g;
    AdamState next_state = storeAdamMoments(s, adamRoundingSeed(idx, cfg.step));
#ifdef TRACK_OPACITY_MOMENT_AGE
    next_state.opacity_age = old_state.opacity_age + 1u;
#endif
    adam_state[idx] = next_state;

    grad_mean_x[idx] = fixed_t(0); grad_mean_y[idx] = fixed_t(0); grad_mean_z[idx] = fixed_t(0);
    grad_log_scale_x[idx] = fixed_t(0); grad_log_scale_y[idx] = fixed_t(0); grad_log_scale_z[idx] = fixed_t(0);
    grad_rot_w[idx] = fixed_t(0); grad_rot_x[idx] = fixed_t(0); grad_rot_y[idx] = fixed_t(0); grad_rot_z[idx] = fixed_t(0);
    grad_opacity[idx] = fixed_t(0);
    grad_color_r[idx] = fixed_t(0); grad_color_g[idx] = fixed_t(0); grad_color_b[idx] = fixed_t(0);
}

#include "primitives/gaussian/sh_layout.slang"
#include "../common/half_pack.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void adamStepRest(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> features_rest,
    StructuredBuffer<uint> features_rest_grad,
    RWStructuredBuffer<uint> adam_rest,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<uint> cluster_visible,
    uniform float lr_rest,
    uniform float bias_correction1,
    uniform float bias_correction2,
    uniform float beta1,
    uniform float beta2,
    uniform float eps,
    uniform float pixels_per_step,
    uniform uint rest_floats,
    uniform uint active_rest_floats,
    uniform uint max_splats,
    uniform uint step)
{
    uint idx = dtid.x;
    if (idx >= num_gaussians_counter[0]) return;
    if (cluster_visible[idx / CLUSTER_SIZE] == 0u) return;

    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);
    uint rng = adamRoundingSeed(idx, step);
    uint active = min(active_rest_floats, rest_floats);
    uint fu = halfFeatUints(active);     // only the active coeff uints
    uint pbase = idx * halfFeatUints(rest_floats);  // packed features stride

    for (uint u = 0u; u < fu; ++u)
    {
        float2 g_pair = unpackHalf2x(features_rest_grad[pbase + u]);
        float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
        float p_out[2] = { p_pair.x, p_pair.y };
        [unroll]
        for (uint lane = 0u; lane < 2u; ++lane)
        {
            uint s = u * 2u + lane;
            if (s >= active) break;
            float g = ((lane == 0u) ? g_pair.x : g_pair.y) * inv_pixels;
            if (isnan(g) || isinf(g)) continue;
            float2 mv = loadRestMoments(adam_rest, s, idx, max_splats);
            float m = mv.x;
            float v = mv.y;
            p_out[lane] = adam_scalar((lane == 0u) ? p_pair.x : p_pair.y, g, m, v,
                                      lr_rest, bias_correction1, bias_correction2,
                                      beta1, beta2, eps);
            storeRestMoments(adam_rest, s, idx, max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
        }
        features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
    }
}


