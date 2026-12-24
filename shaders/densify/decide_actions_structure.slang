// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../common/math.slang"
#include "blend_weight.slang"

static const uint ACTION_KEEP  = 0;
static const uint ACTION_SPLIT = 1;
static const uint ACTION_CLONE = 2;
static const uint ACTION_PRUNE = 3;

uint per_axis_split_factor(float eta_axis, float split_power, uint max_split_factor)
{
    float e = max(eta_axis, 0.0);
    float raw = ceil(pow(e, split_power));
    return clamp(uint(raw), 1u, max_split_factor);
}

// Propose each Gaussian's action and per-axis split factors before applying the slot budget.
[shader("compute")]
[numthreads(256, 1, 1)]
void decideActionsStructure(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<uint> eta_n_total,
    StructuredBuffer<uint> eta_n_high,
    StructuredBuffer<uint> eta_n_low,
    StructuredBuffer<uint> eta_max_x,
    StructuredBuffer<uint> eta_max_y,
    StructuredBuffer<uint> eta_max_z,
    StructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    StructuredBuffer<uint> visibility_count_accum,
    StructuredBuffer<fixed_t> blend_weight_accum,
    RWStructuredBuffer<uint> action,
    RWStructuredBuffer<uint> split_factor_x,
    RWStructuredBuffer<uint> split_factor_y,
    RWStructuredBuffer<uint> split_factor_z,
    RWStructuredBuffer<uint> densify_children_sum,  // atomic: total requested tail growth (for overbudget log)
    RWStructuredBuffer<uint> selected_parents,
    RWStructuredBuffer<uint> selected_count,
    uniform float tau_split, uniform float tau_prune,
    uniform float grad_threshold_internal,
    uniform float split_power, uniform uint max_split_factor,
    uniform float t_opacity, uniform float dense_scale,
    uniform float min_blend_weight,
    uniform uint max_splats)
{
    uint gaussian_idx = dtid.x;
    if (gaussian_idx >= max_splats) return;

    if (gaussian_idx >= num_gaussians_counter[0]) return;

    uint n_total_u = eta_n_total[gaussian_idx];
    bool seen = n_total_u > 0u;
    float inv_total = seen ? (1.0 / float(max(n_total_u, 1u))) : 0.0;

    float high_ratio = float(eta_n_high[gaussian_idx]) * inv_total;
    float low_ratio  = float(eta_n_low[gaussian_idx])  * inv_total;

    // Eta maxima are uint(eta*ETA_FIXED_SCALE): decode with a plain divide, not fromFixed (grad convention).
    float eta_x = float(eta_max_x[gaussian_idx]) / ETA_FIXED_SCALE;
    float eta_y = float(eta_max_y[gaussian_idx]) / ETA_FIXED_SCALE;
    float eta_z = float(eta_max_z[gaussian_idx]) / ETA_FIXED_SCALE;

    uint vis = visibility_count_accum[gaussian_idx];
    float avg_grad = 0.0;
    if (vis > 0u)
        avg_grad = fromFixed(grad_mean_2d_mag_accum[gaussian_idx]) / float(vis);
    bool is_grad_high = avg_grad >= grad_threshold_internal;

    Gaussian3D g = gaussians[gaussian_idx];
    float opacity = sigmoid(g.opacity);
    float3 scale = exp(g.log_scale);
    float max_scale = max(scale.x, max(scale.y, scale.z));

    uint out_action = ACTION_KEEP;
    uint nkx = 1u, nky = 1u, nkz = 1u;

    bool is_prune = ((low_ratio > tau_prune) && seen) || (opacity < t_opacity)
        || isUnderweight(blend_weight_accum[gaussian_idx], vis, min_blend_weight);
    bool triggered = (high_ratio > tau_split) && is_grad_high && seen;

    if (is_prune)
    {
        out_action = ACTION_PRUNE;
    }
    else if (triggered)
    {
        nkx = per_axis_split_factor(eta_x, split_power, max_split_factor);
        nky = per_axis_split_factor(eta_y, split_power, max_split_factor);
        nkz = per_axis_split_factor(eta_z, split_power, max_split_factor);
        uint prod = nkx * nky * nkz;

        bool is_small = (max_scale <= dense_scale);
        if (is_small || prod <= 1u)
        {
            out_action = ACTION_CLONE;
            nkx = 1u; nky = 1u; nkz = 1u;
        }
        else
        {
            out_action = ACTION_SPLIT;
        }
    }

    action[gaussian_idx] = out_action;
    split_factor_x[gaussian_idx] = nkx;
    split_factor_y[gaussian_idx] = nky;
    split_factor_z[gaussian_idx] = nkz;

    // One reservation per wave; only these parents need split workgroups.
    bool selected = out_action == ACTION_SPLIT || out_action == ACTION_CLONE;
    uint wave_count = WaveActiveCountBits(selected);
    uint offset = WavePrefixCountBits(selected);
    uint base = 0u;
    uint requested = out_action == ACTION_SPLIT ? nkx * nky * nkz - 1u
                   : (out_action == ACTION_CLONE ? 1u : 0u);
    uint wave_growth = WaveActiveSum(requested);
    if (WaveIsFirstLane() && wave_count > 0u)
    {
        InterlockedAdd(selected_count[0], wave_count, base);
        InterlockedAdd(densify_children_sum[0], wave_growth);
    }
    base = WaveReadLaneFirst(base);
    if (selected) selected_parents[base + offset] = gaussian_idx;
}

static const uint PROBE_CELLS = 27u;
static const uint ALL_PROBES_MASK = 0x7FFFFFFu;
static const uint INVALID_PROBE_SLOT = 0xFFFFFFFFu;

uint3 probeAxisPartition(uint n)
{
    return uint3(n >> 1u, n & 1u, n >> 1u);
}

uint keptChildCount(uint keep_bits, uint kx, uint ky, uint kz)
{
    uint3 px = probeAxisPartition(kx);
    uint3 py = probeAxisPartition(ky);
    uint3 pz = probeAxisPartition(kz);
    uint kept = 0u;
    [unroll]
    for (uint cx = 0u; cx < 3u; ++cx)
    {
        [unroll]
        for (uint cy = 0u; cy < 3u; ++cy)
        {
            [unroll]
            for (uint cz = 0u; cz < 3u; ++cz)
            {
                uint id = cx * 9u + cy * 3u + cz;
                if (((keep_bits >> id) & 1u) != 0u)
                    kept += px[cx] * py[cy] * pz[cz];
            }
        }
    }
    return kept;
}

uint computeProbeKeepBits(
    StructuredBuffer<uint> probe_seen_high,
    StructuredBuffer<float> probe_lossgrad,
    uint slot,
    float probe_split_ratio,
    float probe_loss_ratio)
{
    uint base = slot * PROBE_CELLS;
    float grad_sum = 0.0;
    float seen_cells = 0.0;
    [unroll]
    for (uint id = 0u; id < PROBE_CELLS; ++id)
    {
        uint seen = probe_seen_high[base + id] & 0xFFFFu;
        if (seen > 0u)
        {
            grad_sum += probe_lossgrad[base + id] / float(seen);
            seen_cells += 1.0;
        }
    }
    // Never probed during this window: fall back to keeping the full split grid.
    if (seen_cells == 0.0)
        return ALL_PROBES_MASK;

    float mean_grad = grad_sum / seen_cells;
    float inv_mean_grad = mean_grad > 1e-12 ? (1.0 / mean_grad) : 0.0;
    uint bits = 0u;
    [unroll]
    for (uint id = 0u; id < PROBE_CELLS; ++id)
    {
        uint packed = probe_seen_high[base + id];
        uint seen = packed & 0xFFFFu;
        uint high = packed >> 16u;
        if (seen == 0u) continue;
        float inv_seen = 1.0 / float(seen);
        bool freq_ok = float(high) * inv_seen > probe_split_ratio;
        float loss_rel = (mean_grad > 1e-12) ? (probe_lossgrad[base + id] * inv_seen * inv_mean_grad) : 1.0;
        if (freq_ok && loss_rel >= probe_loss_ratio)
            bits |= (1u << id);
    }
    return bits;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void decideActionsStructureProbes(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<uint> eta_n_total,
    StructuredBuffer<uint> eta_n_high,
    StructuredBuffer<uint> eta_n_low,
    StructuredBuffer<uint> eta_max_x,
    StructuredBuffer<uint> eta_max_y,
    StructuredBuffer<uint> eta_max_z,
    StructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    StructuredBuffer<uint> visibility_count_accum,
    StructuredBuffer<fixed_t> blend_weight_accum,
    StructuredBuffer<uint> probe_slot,
    StructuredBuffer<uint> probe_seen_high,
    StructuredBuffer<float> probe_lossgrad,
    RWStructuredBuffer<uint> probe_keep_bits,
    RWStructuredBuffer<uint> action,
    RWStructuredBuffer<uint> split_factor_x,
    RWStructuredBuffer<uint> split_factor_y,
    RWStructuredBuffer<uint> split_factor_z,
    RWStructuredBuffer<uint> densify_children_sum,
    RWStructuredBuffer<uint> selected_parents,
    RWStructuredBuffer<uint> selected_count,
    uniform float tau_split, uniform float tau_prune,
    uniform float grad_threshold_internal,
    uniform float split_power, uniform uint max_split_factor,
    uniform float t_opacity, uniform float dense_scale,
    uniform float min_blend_weight,
    uniform float probe_split_ratio,
    uniform float probe_loss_ratio,
    uniform uint max_splats)
{
    uint gaussian_idx = dtid.x;
    if (gaussian_idx >= max_splats) return;
    if (gaussian_idx >= num_gaussians_counter[0]) return;

    uint n_total_u = eta_n_total[gaussian_idx];
    bool seen = n_total_u > 0u;
    float inv_total = seen ? (1.0 / float(max(n_total_u, 1u))) : 0.0;
    float high_ratio = float(eta_n_high[gaussian_idx]) * inv_total;
    float low_ratio  = float(eta_n_low[gaussian_idx])  * inv_total;

    float eta_x = float(eta_max_x[gaussian_idx]) / ETA_FIXED_SCALE;
    float eta_y = float(eta_max_y[gaussian_idx]) / ETA_FIXED_SCALE;
    float eta_z = float(eta_max_z[gaussian_idx]) / ETA_FIXED_SCALE;

    uint vis = visibility_count_accum[gaussian_idx];
    float avg_grad = (vis > 0u) ? (fromFixed(grad_mean_2d_mag_accum[gaussian_idx]) / float(vis)) : 0.0;
    bool is_grad_high = avg_grad >= grad_threshold_internal;

    Gaussian3D g = gaussians[gaussian_idx];
    float opacity = sigmoid(g.opacity);
    float3 scale = exp(g.log_scale);
    float max_scale = max(scale.x, max(scale.y, scale.z));

    uint out_action = ACTION_KEEP;
    uint nkx = 1u, nky = 1u, nkz = 1u;
    uint keep_bits = ALL_PROBES_MASK;
    uint requested = 0u;

    bool is_prune = ((low_ratio > tau_prune) && seen) || (opacity < t_opacity)
        || isUnderweight(blend_weight_accum[gaussian_idx], vis, min_blend_weight);
    bool triggered = (high_ratio > tau_split) && is_grad_high && seen;

    if (is_prune)
    {
        out_action = ACTION_PRUNE;
    }
    else if (triggered)
    {
        nkx = per_axis_split_factor(eta_x, split_power, max_split_factor);
        nky = per_axis_split_factor(eta_y, split_power, max_split_factor);
        nkz = per_axis_split_factor(eta_z, split_power, max_split_factor);
        uint prod = nkx * nky * nkz;

        if (max_scale <= dense_scale || prod <= 1u)
        {
            out_action = ACTION_CLONE;
            nkx = 1u; nky = 1u; nkz = 1u;
            requested = 1u;
        }
        else
        {
            uint slot = probe_slot[gaussian_idx];
            keep_bits = (slot < max_splats)
                ? computeProbeKeepBits(probe_seen_high, probe_lossgrad, slot, probe_split_ratio, probe_loss_ratio)
                : ALL_PROBES_MASK;
            uint kept = keptChildCount(keep_bits, nkx, nky, nkz);
            if (kept == 0u)
            {
                // Preserve parent when every probed cell rejects splitting (InstantGS semantics).
                out_action = ACTION_KEEP;
                nkx = 1u; nky = 1u; nkz = 1u;
                requested = 0u;
            }
            else
            {
                out_action = ACTION_SPLIT;
                requested = kept - 1u;
            }
        }
    }

    action[gaussian_idx] = out_action;
    split_factor_x[gaussian_idx] = nkx;
    split_factor_y[gaussian_idx] = nky;
    split_factor_z[gaussian_idx] = nkz;
    probe_keep_bits[gaussian_idx] = keep_bits;

    bool selected = (out_action == ACTION_SPLIT || out_action == ACTION_CLONE);
    uint wave_count = WaveActiveCountBits(selected);
    uint offset = WavePrefixCountBits(selected);
    uint base = 0u;
    uint wave_growth = WaveActiveSum(requested);
    if (WaveIsFirstLane() && wave_count > 0u)
    {
        InterlockedAdd(selected_count[0], wave_count, base);
        InterlockedAdd(densify_children_sum[0], wave_growth);
    }
    base = WaveReadLaneFirst(base);
    if (selected) selected_parents[base + offset] = gaussian_idx;
}
