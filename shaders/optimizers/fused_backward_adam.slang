// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fused per-gaussian backward + densify-stat fold + Adam step.
// Runs in place of:
//   projectionBackwardAoS -> shBackward -> accumulateIter -> adamStep -> adamStepRest
// eliminating all intermediate grad_params (291 MB), features_rest_grad (125-239 MB), and
// screen_x/y (42 MB) DRAM round-trips (~1.8 GB/step saved at 2.5M splats).

#include "../common/types.slang"
#include "../common/math.slang"
#include "../common/half_pack.slang"
#include "../primitives/gaussian/project.slang"
#include "../primitives/gaussian/eval.slang"
#include "../primitives/gaussian/sh.slang"
#include "common/execution.slang"
#include "adam_common.slang"
#include "../rasterize/tile_binned/fast_common.slang"

struct MainGrads
{
    float3 mean;
    float3 log_scale;
    float4 rot;
    float  opacity;
};

struct FusedAdamConfig
{
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_opacity;
    float lr_color;
    float lr_rest;
    float bias_correction1;
    float bias_correction2;
    float beta1;
    float beta2;
    float eps;
    float w_opacity_entropy;
    float w_scale_decoupled;
    float pixels_per_step;
    float2 frame_dim;
    float pixel_scale;
    uint  mip_enabled;
    float kernel_size;
    uint  track_screen_grad;
    uint  track_blend_weight;
    uint  active_sh_degree;
    uint  rest_floats;
    uint  active_rest_floats;
    uint  max_splats;
    uint  step;
    uint  sparse_adam;
    uint  use_active_bits;
};

float3[SH_REST_COEFFS] loadSHRestActiveRW(
    RWStructuredBuffer<uint> features_rest, uint gid, uint rest_floats, uint active_coeffs,
    out uint packed_raw[SH_FEAT_UINTS_MAX])
{
    float scalars[SH_REST_FLOATS];
    uint base = gid * halfFeatUints(rest_floats);
    uint active_scalars = min(active_coeffs * 3u, rest_floats);
    uint fu_act = halfFeatUints(active_scalars);
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        uint raw = (u < fu_act) ? features_rest[base + u] : 0u;
        packed_raw[u] = raw;
        float2 p = unpackHalf2x(raw);
        uint s0 = u * 2u;
        if (s0 < uint(SH_REST_FLOATS)) scalars[s0] = p.x;
        if (s0 + 1u < uint(SH_REST_FLOATS)) scalars[s0 + 1u] = p.y;
    }
    float3 rest[SH_REST_COEFFS];
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < active_coeffs && (k * 3u + 2u) < rest_floats)
            rest[k] = float3(scalars[k * 3u], scalars[k * 3u + 1u], scalars[k * 3u + 2u]);
        else
            rest[k] = float3(0.0);
    }
    return rest;
}

bool runFusedCore(
    uint gid,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    FusedAdamConfig cfg,
    out Gaussian3D g_loaded,
    out MainGrads grads,
    out float3 g_color_out,
    out bool any_color)
{
    uint base = gid * SEED_AOS_STRIDE;
    float s0 = seed_aos[base + 0u], s1 = seed_aos[base + 1u];
    float s2 = seed_aos[base + 2u], s3 = seed_aos[base + 3u];
    float s4 = seed_aos[base + 4u], s5 = seed_aos[base + 5u];
    float s6 = seed_aos[base + 6u], s7 = seed_aos[base + 7u];
    float s8 = seed_aos[base + 8u], s9 = seed_aos[base + 9u];
    float s10 = seed_aos[base + 10u], s11 = seed_aos[base + 11u];
    float4 sA = float4(s0, s1, s2, s3);
    float4 sB = float4(s4, s5, s6, s7);
    float4 sC = float4(s8, s9, s10, s11);

    bool any_geom = (s0 != 0.0 || s1 != 0.0 || s2 != 0.0 || s3 != 0.0 || s4 != 0.0 || s5 != 0.0);
    any_color = (s6 != 0.0 || s7 != 0.0 || s8 != 0.0);
    bool any_aux = any_color || (s9 != 0.0 || s10 != 0.0 || s11 != 0.0);

    if (any_geom || any_aux)
    {
        [unroll]
        for (uint k = 0u; k < SEED_AOS_STRIDE; ++k)
            seed_aos[base + k] = 0.0;
    }

    if (cfg.track_screen_grad != 0u && (sC.y != 0.0 || sC.z != 0.0))
    {
        float fx = sC.y * (cfg.frame_dim.x * 0.5);
        float fy = sC.z * (cfg.frame_dim.y * 0.5);
        float m = sqrt(fx * fx + fy * fy);
        grad_mean_2d_mag_accum[gid] = grad_mean_2d_mag_accum[gid] + toFixed(m * cfg.pixel_scale);
        visibility_count_accum[gid] = visibility_count_accum[gid] + 1u;
    }
    if (cfg.track_blend_weight != 0u && sC.w != 0.0)
        blend_weight_accum[gid] = blend_weight_accum[gid] + toFixed(sC.w);

    grads = (MainGrads)0;
    if (cfg.sparse_adam != 0u && !any_geom && !any_color)
    {
        g_loaded = (Gaussian3D)0;
        g_color_out = float3(0.0);
        return false;
    }

    Gaussian3D g = gaussians[gid];
    g_loaded = g;
    g_color_out = float3(sB.z, sB.w, sC.x);

    if (any_geom)
    {
        GaussianModel model;
        model.mean = g.mean;
        model.log_scale = g.log_scale;
        model.rot_quat = g.rot_quat;
        var dp_model = diffPair(model);

        float f3d = (cfg.mip_enabled != 0u) ? filter_3D[gid] : 0.0;
        float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
        model.projectInto(camera[0], f3d, cfg.kernel_size, cfg.mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);
        var dp_cov2d = diffPair(cov2d);
        bwd_diff(conicFromCov)(dp_cov2d, float3(sA.z, sA.w, sB.x));
        if (sB.y != 0.0)
        {
            var dp_logit = diffPair(g.opacity);
            var dp_comp = diffPair(comp);
            bwd_diff(splatAmplitude)(dp_logit, dp_comp, sB.y);
            grads.opacity = dp_logit.d;
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[0], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, dp_comp.d);
        }
        else
        {
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[0], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, 0.0);
        }
        grads.mean = dp_model.d.mean;
        grads.log_scale = dp_model.d.log_scale;
        grads.rot = dp_model.d.rot_quat;
    }

    return true;
}

bool hasBadMainGrad(MainGrads g, float3 g_color)
{
    return any(isnan(g.mean)) || any(isinf(g.mean))
        || any(isnan(g.log_scale)) || any(isinf(g.log_scale))
        || any(isnan(g.rot)) || any(isinf(g.rot))
        || isnan(g.opacity) || isinf(g.opacity)
        || any(isnan(g_color)) || any(isinf(g_color));
}

void finishAdamMain(
    uint gid,
    Gaussian3D g,
    MainGrads grads,
    float3 g_color,
    uint live_count,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    FusedAdamConfig cfg)
{
    AdamState old_state = adam_state[gid];
    AdamMoments s = loadAdamMoments(old_state);

    g.mean = adam_vec3(g.mean, grads.mean, s.mean_m, s.mean_v,
                       cfg.lr_mean, cfg.bias_correction1, cfg.bias_correction2,
                       cfg.beta1, cfg.beta2, cfg.eps);

    float3 old_scale = g.log_scale;
    g.log_scale = adam_vec3(g.log_scale, grads.log_scale, s.log_scale_m, s.log_scale_v,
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

    g.rot_quat = adam_vec4(g.rot_quat, grads.rot, s.rot_m, s.rot_v,
                           cfg.lr_rot, cfg.bias_correction1, cfg.bias_correction2,
                           cfg.beta1, cfg.beta2, cfg.eps);
    normalizeGaussian3D(g);

    float old_opacity_raw = g.opacity;
    g.opacity = adam_scalar(g.opacity, grads.opacity, s.opacity_m, s.opacity_v,
                            cfg.lr_opacity, cfg.bias_correction1, cfg.bias_correction2,
                            cfg.beta1, cfg.beta2, cfg.eps);
    if (cfg.w_opacity_entropy > 0.0)
    {
        float p = sigmoid(old_opacity_raw);
        if (p > ENTROPY_PROB_CUTOFF && p < 1.0 - ENTROPY_PROB_CUTOFF)
        {
            float inv_count = 1.0 / max(float(live_count), 1.0);
            float entropy = cfg.w_opacity_entropy * inv_count * (p * (1.0 - p) * -old_opacity_raw);
            g.opacity = decoupled_penalty(g.opacity, cfg.lr_opacity,
                entropy, s.opacity_v, cfg.bias_correction2, cfg.eps);
        }
    }

    g.sh0 = adam_vec3(g.sh0, g_color, s.color_m, s.color_v,
                      cfg.lr_color, cfg.bias_correction1, cfg.bias_correction2,
                      cfg.beta1, cfg.beta2, cfg.eps);

    gaussians[gid] = g;
    AdamState next_state = storeAdamMoments(s, adamRoundingSeed(gid, cfg.step));
#ifdef TRACK_OPACITY_MOMENT_AGE
    next_state.opacity_age = old_state.opacity_age + 1u;
#endif
    adam_state[gid] = next_state;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fusedBackwardStepAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform FusedAdamConfig cfg)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], cfg.max_splats);
    if (gid >= live) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;
    if (cfg.use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u) return;

    Gaussian3D g;
    MainGrads grads;
    float3 g_color;
    bool any_color;
    if (!runFusedCore(gid, gaussians, camera, seed_aos, filter_3D,
                      grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                      cfg, g, grads, g_color, any_color))
        return;
    float inv_pixels = 1.0 / max(cfg.pixels_per_step, 1.0);
    grads.mean *= inv_pixels;
    grads.log_scale *= inv_pixels;
    grads.rot *= inv_pixels;
    grads.opacity *= inv_pixels;
    g_color *= inv_pixels;
    if (hasBadMainGrad(grads, g_color)) return;
    finishAdamMain(gid, g, grads, g_color, live, gaussians, adam_state, cfg);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fusedBackwardStepAdamSH(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform FusedAdamConfig cfg)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], cfg.max_splats);
    if (gid >= live) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;
    if (cfg.use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u) return;

    Gaussian3D g;
    MainGrads grads;
    float3 g_color;
    bool any_color;
    if (!runFusedCore(gid, gaussians, camera, seed_aos, filter_3D,
                      grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                      cfg, g, grads, g_color, any_color))
        return;

    uint active = min(cfg.active_rest_floats, cfg.rest_floats);
    uint fu = halfFeatUints(active);
    uint pbase = gid * halfFeatUints(cfg.rest_floats);
    uint rng = adamRoundingSeed(gid, cfg.step);
    float inv_pixels = 1.0 / max(cfg.pixels_per_step, 1.0);

    if (any_color)
    {
        float3 cam = cameraCenterWorld(camera[0].view_matrix);
        int deg = int(cfg.active_sh_degree);
        uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
        uint packed_raw[SH_FEAT_UINTS_MAX];
        float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
        float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam, deg);
        float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                             rgb_raw.y > 0.0 ? 1.0 : 0.0,
                             rgb_raw.z > 0.0 ? 1.0 : 0.0);
        float3 seed = (g_color / SH_C0) * mask;
        var dp_rest = diffPair(rest);
        var dp_mean = diffPair(g.mean);
        if (deg > 0)
        {
            bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam, deg, seed);
            grads.mean += dp_mean.d;
        }
        g_color *= mask;

        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color *= inv_pixels;
        if (hasBadMainGrad(grads, g_color)) return;

        for (uint u = 0u; u < fu; ++u)
        {
            float2 p_pair = unpackHalf2x(packed_raw[u]);
            float p_out[2] = { p_pair.x, p_pair.y };
            [unroll]
            for (uint lane = 0u; lane < 2u; ++lane)
            {
                uint s = u * 2u + lane;
                if (s >= active) break;
                uint k = min(s / 3u, uint(SH_REST_COEFFS) - 1u);
                uint c = s % 3u;
                float3 vk = dp_rest.d[k];
                float raw_g = (c == 0u) ? vk.x : (c == 1u ? vk.y : vk.z);
                float gf = raw_g * inv_pixels;
                if (isnan(gf) || isinf(gf)) continue;
                float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
                float m = mv.x;
                float v = mv.y;
                p_out[lane] = adam_scalar((lane == 0u) ? p_pair.x : p_pair.y, gf, m, v,
                                          cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                          cfg.beta1, cfg.beta2, cfg.eps);
                storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
            }
            features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
        }
    }
    else
    {
        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color *= inv_pixels;
        if (hasBadMainGrad(grads, g_color)) return;

        if (cfg.sparse_adam == 0u && active > 0u)
        {
            // Still advance momentum decay (g = 0) to match adamStepRest.
            for (uint u = 0u; u < fu; ++u)
            {
                float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
                float p_out[2] = { p_pair.x, p_pair.y };
                [unroll]
                for (uint lane = 0u; lane < 2u; ++lane)
                {
                    uint s = u * 2u + lane;
                    if (s >= active) break;
                    float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
                    float m = mv.x;
                    float v = mv.y;
                    p_out[lane] = adam_scalar((lane == 0u) ? p_pair.x : p_pair.y, 0.0, m, v,
                                              cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                              cfg.beta1, cfg.beta2, cfg.eps);
                    storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
                }
                features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
            }
        }
    }

    finishAdamMain(gid, g, grads, g_color, live, gaussians, adam_state, cfg);
}
