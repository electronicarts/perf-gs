// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Per-view gradient accumulation into grad_params (+ features_rest_grad) for multi-view batching.
// Consumes and clears seed_aos written by backwardRasterizeFast / backwardCoopFast.
// Paired with standard adamStep / adamStepRest once per batch (using an all-visible cluster mask).

#include "../common/types.slang"
#include "../common/math.slang"
#include "../common/half_pack.slang"
#include "../primitives/gaussian/project.slang"
#include "../primitives/gaussian/sh.slang"
#include "../primitives/gaussian/eval.slang"
#include "common/execution.slang"
#include "../rasterize/tile_binned/fast_common.slang"

void _accumCore(
    uint gid,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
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
    uint mip_enabled,
    float kernel_size,
    uint track_screen_grad,
    uint track_blend_weight,
    float2 frame_dim,
    float pixel_scale,
    out bool any_color,
    out float3 g_color,
    out Gaussian3D g_loaded)
{
    uint base = gid * SEED_AOS_STRIDE;
    float s0 = seed_aos[base + 0u], s1 = seed_aos[base + 1u];
    float s2 = seed_aos[base + 2u], s3 = seed_aos[base + 3u];
    float s4 = seed_aos[base + 4u], s5 = seed_aos[base + 5u];
    float s6 = seed_aos[base + 6u], s7 = seed_aos[base + 7u];
    float s8 = seed_aos[base + 8u], s9 = seed_aos[base + 9u];
    float s10 = seed_aos[base + 10u], s11 = seed_aos[base + 11u];

    bool any_geom = (s0 != 0.0 || s1 != 0.0 || s2 != 0.0 || s3 != 0.0 || s4 != 0.0 || s5 != 0.0);
    any_color = (s6 != 0.0 || s7 != 0.0 || s8 != 0.0);
    bool any_aux = any_color || (s9 != 0.0 || s10 != 0.0 || s11 != 0.0);

    if (any_geom || any_aux)
    {
        [unroll]
        for (uint k = 0u; k < SEED_AOS_STRIDE; ++k)
            seed_aos[base + k] = 0.0;
    }

    if (track_screen_grad != 0u && (s9 != 0.0 || s10 != 0.0))
    {
        float fx = s9 * (frame_dim.x * 0.5);
        float fy = s10 * (frame_dim.y * 0.5);
        float m = sqrt(fx * fx + fy * fy);
        grad_mean_2d_mag_accum[gid] = grad_mean_2d_mag_accum[gid] + toFixed(m * pixel_scale);
        visibility_count_accum[gid] = visibility_count_accum[gid] + 1u;
    }
    if (track_blend_weight != 0u && s11 != 0.0)
        blend_weight_accum[gid] = blend_weight_accum[gid] + toFixed(s11);

    g_color = float3(s6, s7, s8);
    g_loaded = (Gaussian3D)0;
    if (!any_geom && !any_color) return;

    Gaussian3D g = gaussians[gid];
    g_loaded = g;

    if (any_geom)
    {
        GaussianModel model;
        model.mean = g.mean;
        model.log_scale = g.log_scale;
        model.rot_quat = g.rot_quat;
        var dp_model = diffPair(model);

        float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;
        float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
        model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);
        var dp_cov2d = diffPair(cov2d);
        bwd_diff(conicFromCov)(dp_cov2d, float3(s2, s3, s4));
        var dp_logit = diffPair(g.opacity);
        var dp_comp = diffPair(comp);
        if (s5 != 0.0)
        {
            bwd_diff(splatAmplitude)(dp_logit, dp_comp, s5);
            grad_opacity[gid] += toFixed(dp_logit.d);
        }
        bwd_diff(projectModel<GaussianModel>)(
            dp_model, camera[0], f3d, kernel_size, mip_enabled,
            float2(s0, s1), dp_cov2d.d, 0.0, 0.0, dp_comp.d);

        grad_mean_x[gid] += toFixed(dp_model.d.mean.x);
        grad_mean_y[gid] += toFixed(dp_model.d.mean.y);
        grad_mean_z[gid] += toFixed(dp_model.d.mean.z);
        grad_log_scale_x[gid] += toFixed(dp_model.d.log_scale.x);
        grad_log_scale_y[gid] += toFixed(dp_model.d.log_scale.y);
        grad_log_scale_z[gid] += toFixed(dp_model.d.log_scale.z);
        grad_rot_w[gid] += toFixed(dp_model.d.rot_quat.x);
        grad_rot_x[gid] += toFixed(dp_model.d.rot_quat.y);
        grad_rot_y[gid] += toFixed(dp_model.d.rot_quat.z);
        grad_rot_z[gid] += toFixed(dp_model.d.rot_quat.w);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void accumBatchViewGrads(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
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
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform uint track_screen_grad,
    uniform uint track_blend_weight,
    uniform float2 frame_dim,
    uniform float pixel_scale,
    uniform uint use_active_bits,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= min(num_gaussians_counter[0], max_splats)) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;
    if (use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u) return;

    bool any_color;
    float3 g_color;
    Gaussian3D g;
    _accumCore(gid, gaussians, camera, seed_aos, filter_3D,
               grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
               grad_mean_x, grad_mean_y, grad_mean_z,
               grad_log_scale_x, grad_log_scale_y, grad_log_scale_z,
               grad_rot_w, grad_rot_x, grad_rot_y, grad_rot_z,
               grad_opacity,
               mip_enabled, kernel_size, track_screen_grad, track_blend_weight,
               frame_dim, pixel_scale, any_color, g_color, g);
    if (any_color)
    {
        grad_color_r[gid] += toFixed(g_color.x);
        grad_color_g[gid] += toFixed(g_color.y);
        grad_color_b[gid] += toFixed(g_color.z);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void accumBatchViewGradsSH(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> features_rest_grad,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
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
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform uint track_screen_grad,
    uniform uint track_blend_weight,
    uniform float2 frame_dim,
    uniform float pixel_scale,
    uniform uint first_view,
    uniform uint use_active_bits,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= min(num_gaussians_counter[0], max_splats)) return;

    uint fu = halfFeatUints(rest_floats);
    uint gbase = gid * fu;

    if (cluster_visible[gid / CLUSTER_SIZE] == 0u
        || (use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u))
    {
        if (first_view != 0u)
        {
            for (uint u = 0u; u < fu; ++u)
                features_rest_grad[gbase + u] = 0u;
        }
        return;
    }

    bool any_color;
    float3 g_color;
    Gaussian3D g;
    _accumCore(gid, gaussians, camera, seed_aos, filter_3D,
               grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
               grad_mean_x, grad_mean_y, grad_mean_z,
               grad_log_scale_x, grad_log_scale_y, grad_log_scale_z,
               grad_rot_w, grad_rot_x, grad_rot_y, grad_rot_z,
               grad_opacity,
               mip_enabled, kernel_size, track_screen_grad, track_blend_weight,
               frame_dim, pixel_scale, any_color, g_color, g);

    if (!any_color)
    {
        if (first_view != 0u)
        {
            for (uint u = 0u; u < fu; ++u)
                features_rest_grad[gbase + u] = 0u;
        }
        return;
    }

    float3 cam = cameraCenterWorld(camera[0].view_matrix);
    int deg = int(active_sh_degree);
    uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
    float3 rest[SH_REST_COEFFS] = loadSHRestActive(features_rest, gid, rest_floats, active_coeffs);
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
        grad_mean_x[gid] += toFixed(dp_mean.d.x);
        grad_mean_y[gid] += toFixed(dp_mean.d.y);
        grad_mean_z[gid] += toFixed(dp_mean.d.z);
    }

    g_color *= mask;
    grad_color_r[gid] += toFixed(g_color.x);
    grad_color_g[gid] += toFixed(g_color.y);
    grad_color_b[gid] += toFixed(g_color.z);

    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        if (u >= fu) continue;
        uint s0 = u * 2u, s1 = s0 + 1u;
        uint k0 = s0 / 3u, c0 = s0 % 3u;
        float3 v0 = dp_rest.d[k0];
        float a = (c0 == 0u) ? v0.x : (c0 == 1u ? v0.y : v0.z);
        float b = 0.0;
        if (s1 < rest_floats)
        {
            uint k1 = min(s1 / 3u, uint(SH_REST_COEFFS) - 1u), c1 = s1 % 3u;
            float3 v1 = dp_rest.d[k1];
            b = (c1 == 0u) ? v1.x : (c1 == 1u ? v1.y : v1.z);
        }
        if (first_view != 0u)
        {
            features_rest_grad[gbase + u] = packHalf2x(a, b);
        }
        else
        {
            float2 prev = unpackHalf2x(features_rest_grad[gbase + u]);
            features_rest_grad[gbase + u] = packHalf2x(prev.x + a, prev.y + b);
        }
    }
}
