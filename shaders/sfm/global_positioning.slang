// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Compute kernels for single-camera Global Positioning via double Schur reduction
// and matrix-free Block-Jacobi PCG inside Levenberg-Marquardt.

#include "common/execution.slang"
#include "sfm/global_positioning_types.slang"

groupshared float3 g_lds_vec3[GP_GROUP_SIZE];
groupshared float3 g_lds_stage2[16];

// Wave-size-agnostic 16x16 deterministic Neumaier workgroup reduction over 256 lanes.
// Every lane in the workgroup must reach this call (never early-return before it).
float3 workgroupReduceVec3(uint lid, float3 val)
{
    g_lds_vec3[lid] = val;
    GroupMemoryBarrierWithGroupSync();

    if (lid < 16u)
    {
        NeumaierVec3 row_acc;
        row_acc.init();
        uint base = lid * 16u;
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
            row_acc.add(g_lds_vec3[base + j]);
        g_lds_stage2[lid] = row_acc.result();
    }
    GroupMemoryBarrierWithGroupSync();

    float3 total = float3(0.0f);
    if (lid == 0u)
    {
        NeumaierVec3 col_acc;
        col_acc.init();
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
            col_acc.add(g_lds_stage2[j]);
        total = col_acc.result();
        g_lds_stage2[0] = total;
    }
    GroupMemoryBarrierWithGroupSync();
    total = g_lds_stage2[0];
    GroupMemoryBarrierWithGroupSync();
    return total;
}

// Grid-stride Huber cost evaluation over observations into per-block partials.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void evaluateCostBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<float4> obs_dirs,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float> obs_scales,
    RWStructuredBuffer<float2> cost_partials,
    uniform GlobalPosParams params,
    uniform uint num_blocks)
{
    NeumaierScalar acc_cost;
    acc_cost.init();

    uint stride = num_blocks * GP_GROUP_SIZE;
    for (uint k = gid.x * GP_GROUP_SIZE + lid; k < params.num_observations; k += stride)
    {
        uint4 meta = obs_meta[k];
        float4 dir_w = obs_dirs[k];
        float s_k = obs_scales[k];
        float3 v_k = pt_positions[meta.y].xyz - cam_centers[meta.x].xyz;
        float3 r_k = dir_w.w * (dir_w.xyz - s_k * v_k);
        acc_cost.add(huberLoss(length(r_k), params.huber_delta));
    }

    float3 reduced = workgroupReduceVec3(lid, float3(acc_cost.result(), 0.0f, 0.0f));
    if (lid == 0u)
        cost_partials[gid.x] = float2(reduced.x, 0.0f);
}

// Final single-workgroup reduction of block cost partials plus translation anchor term.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void reduceCostBlocks(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float2> cost_partials,
    StructuredBuffer<float4> eval_cam_centers,
    StructuredBuffer<float4> cur_cam_centers,
    StructuredBuffer<float4> pcg_dc,
    StructuredBuffer<float4> extra_anchors,
    RWStructuredBuffer<float2> cost_out,
    uniform GlobalPosParams params,
    uniform uint num_blocks,
    uniform uint include_pred)
{
    float2 val = (lid < num_blocks) ? cost_partials[lid] : float2(0.0f, 0.0f);

    NeumaierScalar extra_c;
    extra_c.init();
    NeumaierScalar extra_p;
    extra_p.init();
    for (uint i = lid; i < params.num_cameras; i += GP_GROUP_SIZE)
    {
        float4 anc = extra_anchors[i];
        if (i != params.anchor_cam && anc.w > 0.5f)
        {
            float3 diff_e = eval_cam_centers[i].xyz - anc.xyz;
            extra_c.add(0.5f * params.anchor_weight * dot(diff_e, diff_e));
            if (include_pred != 0u)
            {
                float3 r_a = cur_cam_centers[i].xyz - anc.xyz;
                float3 dc_a = pcg_dc[i].xyz;
                extra_p.add(-params.anchor_weight * (dot(r_a, dc_a) + 0.5f * dot(dc_a, dc_a)));
            }
        }
    }

    float3 reduced = workgroupReduceVec3(
        lid, float3(val.x + extra_c.result(), val.y + extra_p.result(), 0.0f)
    );

    if (lid == 0u)
    {
        float total_cost = reduced.x;
        float total_pred = reduced.y;

        if (params.anchor_cam < params.num_cameras)
        {
            float3 c0 = params.anchor_origin.xyz;
            float3 diff_eval = eval_cam_centers[params.anchor_cam].xyz - c0;
            total_cost += 0.5f * params.anchor_weight * dot(diff_eval, diff_eval);

            if (include_pred != 0u)
            {
                float3 r_a = cur_cam_centers[params.anchor_cam].xyz - c0;
                float3 dc_a = pcg_dc[params.anchor_cam].xyz;
                total_pred += -params.anchor_weight * (dot(r_a, dc_a) + 0.5f * dot(dc_a, dc_a));
            }
        }
        cost_out[0] = float2(total_cost, total_pred);
    }
}

// Step 1: Analytically eliminate per-observation scale step delta_s_k.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void eliminateScales(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<float4> obs_dirs,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float> obs_scales,
    RWStructuredBuffer<float4> obs_E,
    RWStructuredBuffer<float4> obs_b,
    RWStructuredBuffer<float4> obs_elim,
    uniform GlobalPosParams params)
{
    uint k = linearThreadIndex256(dtid);
    if (k >= params.num_observations)
        return;

    uint4 meta = obs_meta[k];
    float4 dir_w = obs_dirs[k];
    float3 d_k = dir_w.xyz;
    float gamma_k = dir_w.w;
    float s_k = obs_scales[k];

    float3 v_k = pt_positions[meta.y].xyz - cam_centers[meta.x].xyz;
    float3 e_k = d_k - s_k * v_k;
    float3 r_k = gamma_k * e_k;

    float w_k = huberIrlsWeight(length(r_k), params.huber_delta);
    float alpha_sq = w_k * gamma_k * gamma_k;
    float a_k = alpha_sq * s_k * s_k;

    float3 q_k = float3(0.0f);
    float3 u_over_mu = float3(0.0f);
    float g_over_mu = 0.0f;
    float3 b_k = (-alpha_sq * s_k) * e_k;

    if (meta.z == 0u)
    {
        float h_ss = alpha_sq * dot(v_k, v_k);
        float mu_s = h_ss + params.lambda_val * max(h_ss, params.diag_floor);
        float g_s = alpha_sq * dot(v_k, e_k);
        float3 u_k = (alpha_sq * s_k) * v_k;

        float inv_mu = (mu_s > GP_SCALE_FLOOR) ? (1.0f / mu_s) : 0.0f;
        q_k = u_k * sqrt(inv_mu);
        u_over_mu = u_k * inv_mu;
        g_over_mu = g_s * inv_mu;
        b_k += g_over_mu * u_k;
    }

    obs_E[k] = float4(a_k, q_k);
    obs_b[k] = float4(b_k, 0.0f);
    obs_elim[k] = float4(u_over_mu, g_over_mu);
}

// Step 2: Assemble V_p and b_p per 3D point over point-sorted CSR and invert V_p.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void assemblePoints(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<float4> obs_E,
    StructuredBuffer<float4> obs_b,
    RWStructuredBuffer<Sym3x3> pt_V_inv,
    RWStructuredBuffer<float4> pt_b,
    RWStructuredBuffer<float4> pt_V_inv_b,
    uniform GlobalPosParams params)
{
    uint p = linearThreadIndex256(dtid);
    if (p >= params.num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierSym3x3 acc_V;
    acc_V.init();
    NeumaierVec3 acc_b;
    acc_b.init();

    for (uint k = start; k < end; ++k)
    {
        acc_V.add(expandObsE(obs_E[k]));
        acc_b.add(obs_b[k].xyz);
    }

    Sym3x3 V_p = acc_V.result();
    float3 diag_raw = V_p.diag_m01.xyz;
    V_p.diag_m01.xyz = diag_raw + params.lambda_val * max(diag_raw, float3(params.diag_floor));

    float3 b_p = -acc_b.result();
    Sym3x3 V_inv = invertSym3x3(V_p);
    float3 vinv_bp = sym3x3MulVec(V_inv, b_p);

    pt_V_inv[p] = V_inv;
    pt_b[p] = float4(b_p, 0.0f);
    pt_V_inv_b[p] = float4(vinv_bp, 0.0f);
}

// Step 3a: Assemble U_i, U_i^-1, and b_schur_i using 1 workgroup of 256 threads per camera,
// and initialize PCG vectors at delta_c = 0.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void assembleCameras(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> cam_offsets,
    StructuredBuffer<uint> cam_obs_indices,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_E,
    StructuredBuffer<float4> obs_b,
    StructuredBuffer<float4> pt_V_inv_b,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float4> extra_anchors,
    RWStructuredBuffer<Sym3x3> cam_U,
    RWStructuredBuffer<Sym3x3> cam_U_inv,
    RWStructuredBuffer<float4> cam_b_schur,
    RWStructuredBuffer<float4> pcg_dc,
    RWStructuredBuffer<float4> pcg_r,
    RWStructuredBuffer<float4> pcg_z,
    RWStructuredBuffer<float4> pcg_p,
    uniform GlobalPosParams params)
{
    // SV_GroupID is workgroup-uniform, so trailing 2D-grid padding workgroups exit
    // across all 256 lanes uniformly before touching LDS or group barriers.
    uint cam_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (cam_idx >= params.num_cameras)
        return;

    uint start = cam_offsets[cam_idx];
    uint end = cam_offsets[cam_idx + 1u];

    NeumaierSym3x3 acc_U;
    acc_U.init();
    NeumaierVec3 acc_rhs;
    acc_rhs.init();

    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint k = cam_obs_indices[idx];
        float4 eq = obs_E[k];
        uint pt_idx = obs_meta[k].y;
        float3 b_k = obs_b[k].xyz;
        float3 vinv_bp = pt_V_inv_b[pt_idx].xyz;

        acc_U.add(expandObsE(eq));
        acc_rhs.add(b_k + applyObsE(eq, vinv_bp));
    }

    Sym3x3 U_part = acc_U.result();
    float3 U_diag = workgroupReduceVec3(lid, U_part.diag_m01.xyz);
    float3 U_off = workgroupReduceVec3(lid, float3(U_part.diag_m01.w, U_part.off_pad.xy));
    float3 b_schur = workgroupReduceVec3(lid, acc_rhs.result());

    if (lid == 0u)
    {
        if (cam_idx == params.anchor_cam)
        {
            U_diag += float3(params.anchor_weight);
            float3 diff_a = cam_centers[cam_idx].xyz - params.anchor_origin.xyz;
            b_schur -= params.anchor_weight * diff_a;
        }
        else
        {
            float4 anc = extra_anchors[cam_idx];
            if (anc.w > 0.5f)
            {
                U_diag += float3(params.anchor_weight);
                float3 diff_a = cam_centers[cam_idx].xyz - anc.xyz;
                b_schur -= params.anchor_weight * diff_a;
            }
        }

        float3 damped_diag = U_diag + params.lambda_val * max(U_diag, float3(params.diag_floor));
        Sym3x3 U_i;
        U_i.diag_m01 = float4(damped_diag, U_off.x);
        U_i.off_pad = float4(U_off.y, U_off.z, 0.0f, 0.0f);

        Sym3x3 U_inv = invertSym3x3(U_i);
        float3 z0 = sym3x3MulVec(U_inv, b_schur);

        cam_U[cam_idx] = U_i;
        cam_U_inv[cam_idx] = U_inv;
        cam_b_schur[cam_idx] = float4(b_schur, 0.0f);
        pcg_dc[cam_idx] = float4(0.0f);
        pcg_r[cam_idx] = float4(b_schur, 0.0f);
        pcg_z[cam_idx] = float4(z0, 0.0f);
        pcg_p[cam_idx] = float4(z0, 0.0f);
    }
}

// Step 3b: Compute pt_temp[p] = V_p^-1 * (W^T * p)_p = -V_p^-1 * sum_{k in O(p)} E_k * p_{i_k}.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void pcgScatterPointWtP(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_E,
    StructuredBuffer<Sym3x3> pt_V_inv,
    StructuredBuffer<float4> pcg_p,
    RWStructuredBuffer<float4> pt_temp,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_points)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint p = linearThreadIndex256(dtid);
    if (p >= num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierVec3 acc;
    acc.init();
    for (uint k = start; k < end; ++k)
    {
        uint cam_idx = obs_meta[k].x;
        acc.add(applyObsE(obs_E[k], pcg_p[cam_idx].xyz));
    }

    float3 wtp = -acc.result();
    float3 vinv_wtp = sym3x3MulVec(pt_V_inv[p], wtp);
    pt_temp[p] = float4(vinv_wtp, 0.0f);
}

// Step 3c: Compute (S * p)_i = U_i * p_i - (W * pt_temp)_i using 1 workgroup of 256 threads per camera.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void pcgGatherCameraSp(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> cam_offsets,
    StructuredBuffer<uint> cam_obs_indices,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_E,
    StructuredBuffer<Sym3x3> cam_U,
    StructuredBuffer<float4> pcg_p,
    StructuredBuffer<float4> pt_temp,
    RWStructuredBuffer<float4> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_cameras)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint cam_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (cam_idx >= num_cameras)
        return;

    uint start = cam_offsets[cam_idx];
    uint end = cam_offsets[cam_idx + 1u];

    NeumaierVec3 acc;
    acc.init();
    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint k = cam_obs_indices[idx];
        uint pt_idx = obs_meta[k].y;
        acc.add(applyObsE(obs_E[k], pt_temp[pt_idx].xyz));
    }

    // -(W * pt_temp)_i = +sum_{k in O(i)} E_k * pt_temp[p_k].
    float3 neg_wt = workgroupReduceVec3(lid, acc.result());
    if (lid == 0u)
    {
        float3 sp = sym3x3MulVec(cam_U[cam_idx], pcg_p[cam_idx].xyz) + neg_wt;
        pcg_q[cam_idx] = float4(sp, 0.0f);
    }
}

// Deterministic block dot-product over camera 3-vectors.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void pcgDotBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> vec_a,
    StructuredBuffer<float4> vec_b,
    RWStructuredBuffer<float> dot_partials,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_cameras,
    uniform uint num_blocks)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    NeumaierScalar acc;
    acc.init();

    uint stride = num_blocks * GP_GROUP_SIZE;
    for (uint i = gid.x * GP_GROUP_SIZE + lid; i < num_cameras; i += stride)
        acc.add(dot(vec_a[i].xyz, vec_b[i].xyz));

    float3 reduced = workgroupReduceVec3(lid, float3(acc.result(), 0.0f, 0.0f));
    if (lid == 0u)
        dot_partials[gid.x] = reduced.x;
}

// Single-workgroup final dot reduction and GPU-resident PCG scalar step update.
// pcg_scalars layout: [0]=rz, [1]=rz0, [2]=pq, [3]=alpha, [4]=beta,
//                     [5]=status (0=ok, 1=curvature_breakdown, 2=nonfinite), [6]=steps run.
// mode: 0 = initialize rz and rz0; 1 = compute alpha from pq; 2 = compute beta from new rz.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void pcgReduceScalar(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float> dot_partials,
    RWStructuredBuffer<float> pcg_scalars,
    uniform uint num_blocks,
    uniform uint mode,
    uniform float tol_sq)
{
    float val = (lid < num_blocks) ? dot_partials[lid] : 0.0f;
    float total = workgroupReduceVec3(lid, float3(val, 0.0f, 0.0f)).x;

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
void pcgUpdateDcRZ(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Sym3x3> cam_U_inv,
    StructuredBuffer<float4> pcg_p,
    StructuredBuffer<float4> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<float4> pcg_dc,
    RWStructuredBuffer<float4> pcg_r,
    RWStructuredBuffer<float4> pcg_z,
    uniform uint num_cameras)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_cameras)
        return;

    float alpha = pcg_scalars[3];
    if (alpha == 0.0f)
        return;

    float3 dc = pcg_dc[i].xyz + alpha * pcg_p[i].xyz;
    float3 r_new = pcg_r[i].xyz - alpha * pcg_q[i].xyz;
    float3 z_new = sym3x3MulVec(cam_U_inv[i], r_new);

    pcg_dc[i] = float4(dc, 0.0f);
    pcg_r[i] = float4(r_new, 0.0f);
    pcg_z[i] = float4(z_new, 0.0f);
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void pcgUpdateP(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pcg_z,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<float4> pcg_p,
    uniform uint num_cameras,
    uniform float tol_sq)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_cameras)
        return;

    float rz = pcg_scalars[0];
    float rz0 = pcg_scalars[1];
    if (pcg_scalars[5] != 0.0f || rz <= tol_sq * rz0)
        return;

    float beta = pcg_scalars[4];
    pcg_p[i] = float4(pcg_z[i].xyz + beta * pcg_p[i].xyz, 0.0f);
}

// Step 4a: Form trial camera centers c_i + delta_c_i.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void applyCameraStep(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float4> pcg_dc,
    RWStructuredBuffer<float4> trial_cam_centers,
    uniform uint num_cameras)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_cameras)
        return;

    trial_cam_centers[i] = float4(cam_centers[i].xyz + pcg_dc[i].xyz, 0.0f);
}

// Step 4b: Recover delta_X_p = V_p^-1 * (b_p - (W^T * delta_c)_p) and trial 3D points.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void recoverPoints(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_E,
    StructuredBuffer<Sym3x3> pt_V_inv,
    StructuredBuffer<float4> pt_b,
    StructuredBuffer<float4> pcg_dc,
    StructuredBuffer<float4> pt_positions,
    RWStructuredBuffer<float4> pt_dx,
    RWStructuredBuffer<float4> trial_pt_positions,
    uniform uint num_points)
{
    uint p = linearThreadIndex256(dtid);
    if (p >= num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierVec3 acc_ep;
    acc_ep.init();
    for (uint k = start; k < end; ++k)
    {
        uint cam_idx = obs_meta[k].x;
        acc_ep.add(applyObsE(obs_E[k], pcg_dc[cam_idx].xyz));
    }

    // (W^T * delta_c)_p = -sum_{k in O(p)} E_k * delta_c_{i_k},
    // so b_p - (W^T * delta_c)_p = b_p + sum_{k in O(p)} E_k * delta_c_{i_k}.
    float3 rhs_p = pt_b[p].xyz + acc_ep.result();
    float3 dx = sym3x3MulVec(pt_V_inv[p], rhs_p);

    pt_dx[p] = float4(dx, 0.0f);
    trial_pt_positions[p] = float4(pt_positions[p].xyz + dx, 0.0f);
}

// Step 4c: Recover and clamp trial free scales, evaluate trial Huber cost, and accumulate
// exact Gauss-Newton quadratic predicted reduction in one grid-stride pass.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void recoverScalesAndEvaluateTrialBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float4> trial_cam_centers,
    StructuredBuffer<float4> pcg_dc,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<float4> trial_pt_positions,
    StructuredBuffer<float4> pt_dx,
    StructuredBuffer<float4> obs_dirs,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float> obs_scales,
    StructuredBuffer<float4> obs_elim,
    RWStructuredBuffer<float> trial_obs_scales,
    RWStructuredBuffer<float2> cost_partials,
    uniform GlobalPosParams params,
    uniform uint num_blocks)
{
    NeumaierScalar acc_cost;
    acc_cost.init();
    NeumaierScalar acc_pred;
    acc_pred.init();

    uint stride = num_blocks * GP_GROUP_SIZE;
    for (uint k = gid.x * GP_GROUP_SIZE + lid; k < params.num_observations; k += stride)
    {
        uint4 meta = obs_meta[k];
        uint cam_idx = meta.x;
        uint pt_idx = meta.y;
        bool is_fixed = (meta.z != 0u);

        float4 dir_w = obs_dirs[k];
        float3 d_k = dir_w.xyz;
        float gamma_k = dir_w.w;
        float s_old = obs_scales[k];

        float3 c_old = cam_centers[cam_idx].xyz;
        float3 dc = pcg_dc[cam_idx].xyz;
        float3 X_old = pt_positions[pt_idx].xyz;
        float3 dx = pt_dx[pt_idx].xyz;

        float s_trial = s_old;
        if (!is_fixed)
        {
            float4 elim = obs_elim[k];
            float ds_raw = elim.w + dot(elim.xyz, dc - dx);
            s_trial = clamp(s_old + ds_raw, params.min_scale, params.max_scale);
        }
        trial_obs_scales[k] = s_trial;

        float3 v_trial = trial_pt_positions[pt_idx].xyz - trial_cam_centers[cam_idx].xyz;
        float3 r_trial = gamma_k * (d_k - s_trial * v_trial);
        acc_cost.add(huberLoss(length(r_trial), params.huber_delta));

        float3 v_old = X_old - c_old;
        float3 r_old = gamma_k * (d_k - s_old * v_old);
        float w_k = huberIrlsWeight(length(r_old), params.huber_delta);
        float ds_applied = s_trial - s_old;
        float3 dr_k = gamma_k * (s_old * (dc - dx) - v_old * ds_applied);
        acc_pred.add(-w_k * (dot(r_old, dr_k) + 0.5f * dot(dr_k, dr_k)));
    }

    float3 reduced = workgroupReduceVec3(lid, float3(acc_cost.result(), acc_pred.result(), 0.0f));
    if (lid == 0u)
        cost_partials[gid.x] = reduced.xy;
}
