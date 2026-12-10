// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Compute kernels for single-camera Global Rotation Averaging:
// First-principles SO(3) right-perturbation signed-incidence formulation:
//   For directed edge e = (i1 -> i2) with measured relative world2cam rotation R_rel,
//   the geodesic residual under R_i <- R_i * Exp(-dw_i) linearizes around current R_i as
//     Log(R_2^T * R_rel * R_1) + (dw_2 - dw_1) ~= 0  <=>  (A * dw)_e - b_e ~= 0,
//   where (A * dw)_e = dw_2 - dw_1 and b_e = -Log(R_2^T * R_rel * R_1).
//   Because A acts identically on each Cartesian axis of R^3, A^T W A reduces to a
//   single scalar weighted Graph Laplacian solved across 3 RHS channels simultaneously
//   via Jacobi-PCG, used inside L1-ADMM initialization and Geman-McClure IRLS refinement.

#include "common/execution.slang"
#include "sfm/bundle_adjustment_types.slang"

struct RotAvgParams
{
    uint num_views;
    uint num_edges;
    uint fixed_view;
    uint mode; // 0 = L1-ADMM, 1 = Geman-McClure IRLS
    float admm_rho;
    float gm_sigma;
    float anchor_weight;
    float reg_floor;
};

groupshared float3 g_ra_lds_vec3[GP_GROUP_SIZE];
groupshared float3 g_ra_lds_stage2[16];

// Wave-size-agnostic 16x16 deterministic Neumaier workgroup reduction over 256 lanes.
// Every lane in the workgroup must reach this call (never early-return before it).
float3 raWorkgroupReduceVec3(uint lid, float3 val)
{
    g_ra_lds_vec3[lid] = val;
    GroupMemoryBarrierWithGroupSync();

    if (lid < 16u)
    {
        NeumaierVec3 row_acc;
        row_acc.init();
        uint base = lid * 16u;
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
            row_acc.add(g_ra_lds_vec3[base + j]);
        g_ra_lds_stage2[lid] = row_acc.result();
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid == 0u)
    {
        NeumaierVec3 col_acc;
        col_acc.init();
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
            col_acc.add(g_ra_lds_stage2[j]);
        g_ra_lds_stage2[0] = col_acc.result();
    }
    GroupMemoryBarrierWithGroupSync();
    float3 total = g_ra_lds_stage2[0];
    GroupMemoryBarrierWithGroupSync();
    return total;
}

// Singularity-free SO(3) logarithm from unit quaternion q = (w, x, y, z).
float3 so3LogFromQuat(float4 q_in)
{
    float4 q = normalize(q_in);
    if (q.x < 0.0f)
        q = -q;
    float v_norm = length(q.yzw);
    if (v_norm < 1e-6f)
        return (2.0f / max(q.x, 0.5f)) * q.yzw;
    float angle = 2.0f * atan2(v_norm, q.x);
    return (angle / v_norm) * q.yzw;
}

// SO(3) exponential map from tangent vector omega in R^3 to unit quaternion (w, x, y, z).
float4 so3ExpToQuat(float3 omega)
{
    float theta_sq = dot(omega, omega);
    float theta = sqrt(theta_sq);
    float half_sinc;
    float c_half;
    if (theta < 1e-2f)
    {
        float theta_4 = theta_sq * theta_sq;
        half_sinc = 0.5f - theta_sq * (1.0f / 48.0f) + theta_4 * (1.0f / 3840.0f);
        c_half = cos(0.5f * theta);
    }
    else
    {
        half_sinc = sin(0.5f * theta) / theta;
        c_half = cos(0.5f * theta);
    }
    float4 dq = normalize(float4(c_half, omega * half_sinc));
    if (dq.x < 0.0f)
        dq = -dq;
    return dq;
}

float3 softThreshold3(float3 v, float thresh)
{
    float3 mag = max(abs(v) - float3(thresh), float3(0.0f));
    return float3(
        (v.x >= 0.0f) ? mag.x : -mag.x,
        (v.y >= 0.0f) ? mag.y : -mag.y,
        (v.z >= 0.0f) ? mag.z : -mag.z
    );
}

// Recompute exact SO(3) tangent RHS b_e = -log(R_2^T * R_rel * R_1) and initialize
// either ADMM variables (mode == 0) or Geman-McClure IRLS weights (mode == 1).
// edge_pairs[e] = uint4(i1, i2, 0, 0).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raComputeEdgeResiduals(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint4> edge_pairs,
    StructuredBuffer<float4> edge_rel_q,
    StructuredBuffer<float> edge_prior_weights,
    StructuredBuffer<float4> view_q,
    RWStructuredBuffer<float4> edge_b,
    RWStructuredBuffer<float> edge_weights,
    RWStructuredBuffer<float4> edge_z,
    RWStructuredBuffer<float4> edge_u,
    uniform RotAvgParams params)
{
    uint e = linearThreadIndex256(dtid);
    if (e >= params.num_edges)
        return;

    uint4 pair = edge_pairs[e];
    float4 q1 = view_q[pair.x];
    float4 q2 = view_q[pair.y];
    float4 q_rel = edge_rel_q[e];
    float prior_w = max(edge_prior_weights[e], 1e-3f);

    float4 q_err = quatMul(quatConj(q2), quatMul(q_rel, q1));
    float3 eta = so3LogFromQuat(q_err);
    float3 b_e = -eta;
    edge_b[e] = float4(b_e, 0.0f);

    if (params.mode == 0u)
    {
        edge_weights[e] = params.admm_rho * prior_w;
        edge_z[e] = float4(-b_e, 0.0f);
        edge_u[e] = float4(0.0f);
    }
    else
    {
        float theta = length(eta);
        float ratio = theta / max(params.gm_sigma, 1e-6f);
        float denom = 1.0f + ratio * ratio;
        edge_weights[e] = prior_w / (denom * denom);
    }
}

// Assemble scalar Graph Laplacian diagonal, Jacobi inverse, and 3D RHS using 1 workgroup per view,
// and initialize PCG vectors at x = 0.
// adj_entries[m] = uint4(edge_idx, neighbor_view, is_i2, 0).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raAssembleLaplacian(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> adj_offsets,
    StructuredBuffer<uint4> adj_entries,
    StructuredBuffer<float4> edge_b,
    StructuredBuffer<float> edge_weights,
    StructuredBuffer<float4> edge_z,
    StructuredBuffer<float4> edge_u,
    RWStructuredBuffer<float2> view_diag_inv,
    RWStructuredBuffer<float4> pcg_x,
    RWStructuredBuffer<float4> pcg_r,
    RWStructuredBuffer<float4> pcg_z,
    RWStructuredBuffer<float4> pcg_p,
    uniform RotAvgParams params)
{
    uint view_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (view_idx >= params.num_views)
        return;

    uint start = adj_offsets[view_idx];
    uint end = adj_offsets[view_idx + 1u];

    NeumaierScalar acc_diag;
    acc_diag.init();
    NeumaierVec3 acc_rhs;
    acc_rhs.init();

    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint4 entry = adj_entries[idx];
        uint e = entry.x;
        float sgn = (entry.z != 0u) ? 1.0f : -1.0f;
        float w_e = edge_weights[e];

        float3 y_e = edge_b[e].xyz;
        if (params.mode == 0u)
            y_e += edge_z[e].xyz - edge_u[e].xyz;

        acc_diag.add(w_e);
        acc_rhs.add((sgn * w_e) * y_e);
    }

    float diag_sum = raWorkgroupReduceVec3(lid, float3(acc_diag.result(), 0.0f, 0.0f)).x;
    float3 rhs = raWorkgroupReduceVec3(lid, acc_rhs.result());

    if (lid == 0u)
    {
        // Scale reg_floor safely with vertex degree so float32 addition d = diag_sum + reg
        // never rounds away diagonal regularization on high-degree vertices.
        float reg = max(params.reg_floor, 1e-6f * diag_sum);
        float d = diag_sum + reg;
        if (view_idx == params.fixed_view)
            d += params.anchor_weight;
        float inv_d = (d > GP_SCALE_FLOOR) ? (1.0f / d) : 0.0f;
        float3 z0 = inv_d * rhs;

        view_diag_inv[view_idx] = float2(d, inv_d);
        pcg_x[view_idx] = float4(0.0f);
        pcg_r[view_idx] = float4(rhs, 0.0f);
        pcg_z[view_idx] = float4(z0, 0.0f);
        pcg_p[view_idx] = float4(z0, 0.0f);
    }
}

// Matrix-free Graph Laplacian multiply: (L * p)_i = D_i * p_i - sum_{e in N(i)} w_e * p_neighbor.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raPcgMatVec(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> adj_offsets,
    StructuredBuffer<uint4> adj_entries,
    StructuredBuffer<float> edge_weights,
    StructuredBuffer<float2> view_diag_inv,
    StructuredBuffer<float4> pcg_p,
    RWStructuredBuffer<float4> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_views)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint view_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (view_idx >= num_views)
        return;

    uint start = adj_offsets[view_idx];
    uint end = adj_offsets[view_idx + 1u];

    NeumaierVec3 acc_off;
    acc_off.init();
    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint4 entry = adj_entries[idx];
        float w_e = edge_weights[entry.x];
        acc_off.add(w_e * pcg_p[entry.y].xyz);
    }

    float3 off_sum = raWorkgroupReduceVec3(lid, acc_off.result());
    if (lid == 0u)
    {
        float d = view_diag_inv[view_idx].x;
        pcg_q[view_idx] = float4(d * pcg_p[view_idx].xyz - off_sum, 0.0f);
    }
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raPcgDotBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> vec_a,
    StructuredBuffer<float4> vec_b,
    RWStructuredBuffer<float> dot_partials,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_views,
    uniform uint num_blocks)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    NeumaierScalar acc;
    acc.init();
    uint stride = num_blocks * GP_GROUP_SIZE;
    for (uint i = gid.x * GP_GROUP_SIZE + lid; i < num_views; i += stride)
        acc.add(dot(vec_a[i].xyz, vec_b[i].xyz));

    float3 reduced = raWorkgroupReduceVec3(lid, float3(acc.result(), 0.0f, 0.0f));
    if (lid == 0u)
        dot_partials[gid.x] = reduced.x;
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raPcgReduceScalar(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float> dot_partials,
    RWStructuredBuffer<float> pcg_scalars,
    uniform uint num_blocks,
    uniform uint mode,
    uniform float tol_sq)
{
    float val = (lid < num_blocks) ? dot_partials[lid] : 0.0f;
    float total = raWorkgroupReduceVec3(lid, float3(val, 0.0f, 0.0f)).x;

    if (lid == 0u)
    {
        bool finite_total = !isnan(total) && !isinf(total);
        if (mode == 0u)
        {
            pcg_scalars[0] = total;
            pcg_scalars[1] = total;
            pcg_scalars[2] = 0.0f;
            pcg_scalars[3] = 0.0f;
            pcg_scalars[4] = 0.0f;
            pcg_scalars[5] = (!finite_total) ? 2.0f : ((total < 0.0f) ? 1.0f : 0.0f);
            pcg_scalars[6] = 0.0f;
        }
        else if (mode == 1u)
        {
            float rz = pcg_scalars[0];
            float rz0 = pcg_scalars[1];
            float status = pcg_scalars[5];
            pcg_scalars[2] = total;
            if (status != 0.0f)
            {
                pcg_scalars[3] = 0.0f;
            }
            else if (!finite_total || isnan(rz) || isinf(rz))
            {
                pcg_scalars[3] = 0.0f;
                pcg_scalars[5] = 2.0f;
            }
            else if (rz > tol_sq * rz0)
            {
                if (total > GP_SCALE_FLOOR)
                {
                    pcg_scalars[3] = rz / total;
                    pcg_scalars[6] += 1.0f;
                }
                else
                {
                    pcg_scalars[3] = 0.0f;
                    pcg_scalars[5] = 1.0f;
                }
            }
            else
            {
                pcg_scalars[3] = 0.0f;
            }
        }
        else
        {
            float rz_old = pcg_scalars[0];
            float rz0 = pcg_scalars[1];
            float status = pcg_scalars[5];
            if (status != 0.0f)
            {
                pcg_scalars[4] = 0.0f;
            }
            else if (!finite_total)
            {
                pcg_scalars[4] = 0.0f;
                pcg_scalars[5] = 2.0f;
            }
            else if (rz_old > tol_sq * rz0)
            {
                if (total < 0.0f)
                {
                    pcg_scalars[0] = 0.0f;
                    pcg_scalars[4] = 0.0f;
                    pcg_scalars[5] = 1.0f;
                }
                else
                {
                    pcg_scalars[0] = total;
                    bool active = (total > tol_sq * rz0) && (rz_old > GP_SCALE_FLOOR);
                    pcg_scalars[4] = active ? (total / rz_old) : 0.0f;
                }
            }
            else
            {
                pcg_scalars[4] = 0.0f;
            }
        }
    }
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raPcgUpdateXRZ(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float2> view_diag_inv,
    StructuredBuffer<float4> pcg_p,
    StructuredBuffer<float4> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<float4> pcg_x,
    RWStructuredBuffer<float4> pcg_r,
    RWStructuredBuffer<float4> pcg_z,
    uniform uint num_views)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_views)
        return;

    float alpha = pcg_scalars[3];
    if (alpha == 0.0f)
        return;

    float3 x_new = pcg_x[i].xyz + alpha * pcg_p[i].xyz;
    float3 r_new = pcg_r[i].xyz - alpha * pcg_q[i].xyz;
    float3 z_new = view_diag_inv[i].y * r_new;

    pcg_x[i] = float4(x_new, 0.0f);
    pcg_r[i] = float4(r_new, 0.0f);
    pcg_z[i] = float4(z_new, 0.0f);
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raPcgUpdateP(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pcg_z,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<float4> pcg_p,
    uniform uint num_views,
    uniform float tol_sq)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_views)
        return;

    float rz = pcg_scalars[0];
    float rz0 = pcg_scalars[1];
    if (pcg_scalars[5] != 0.0f || rz <= tol_sq * rz0)
        return;

    float beta = pcg_scalars[4];
    pcg_p[i] = float4(pcg_z[i].xyz + beta * pcg_p[i].xyz, 0.0f);
}

// ADMM shrinkage update for z (weighted by prior_w) and dual variable update for u,
// recording edge_z.w = ||ax - b - z|| (primal residual) and edge_u.w = rho * prior_w * ||z - z_old|| (dual step).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raAdmmUpdateZU(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint4> edge_pairs,
    StructuredBuffer<float4> edge_b,
    StructuredBuffer<float> edge_prior_weights,
    StructuredBuffer<float4> pcg_x,
    RWStructuredBuffer<float4> edge_z,
    RWStructuredBuffer<float4> edge_u,
    uniform RotAvgParams params)
{
    uint e = linearThreadIndex256(dtid);
    if (e >= params.num_edges)
        return;

    uint4 pair = edge_pairs[e];
    float3 ax_minus_b = (pcg_x[pair.y].xyz - pcg_x[pair.x].xyz) - edge_b[e].xyz;
    float3 z_old = edge_z[e].xyz;
    float3 u_old = edge_u[e].xyz;
    float prior_w = max(edge_prior_weights[e], 1e-3f);
    // Weighted L1 objective sum_e prior_w * ||z_e||_1 with penalty (rho * prior_w / 2) ||...||_2^2
    // has exact shrinkage threshold prior_w / (rho * prior_w) = 1 / rho.
    float thresh = 1.0f / max(params.admm_rho, 1e-6f);
    float3 z_new = softThreshold3(ax_minus_b + u_old, thresh);
    float3 r_primal = ax_minus_b - z_new;
    float3 u_new = u_old + r_primal;
    float primal_norm = length(r_primal);
    float dual_norm = (params.admm_rho * prior_w) * length(z_new - z_old);

    edge_z[e] = float4(z_new, primal_norm);
    edge_u[e] = float4(u_new, dual_norm);
}

// Right-perturbed SO(3) manifold update: R_i <- R_i * exp([-delta_omega_i]_x).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void raApplyRotationUpdate(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pcg_x,
    RWStructuredBuffer<float4> view_q,
    uniform uint num_views)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_views)
        return;

    float4 dq = so3ExpToQuat(-pcg_x[i].xyz);
    float4 q_new = normalize(quatMul(view_q[i], dq));
    if (q_new.x < 0.0f)
        q_new = -q_new;
    view_q[i] = q_new;
}
