// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Compute kernels for single-camera Bundle Adjustment via point Schur
// complement and matrix-free Block-Jacobi PCG inside Levenberg-Marquardt.

#include "common/execution.slang"
#include "sfm/bundle_adjustment_types.slang"

groupshared float3 g_ba_lds_vec3[GP_GROUP_SIZE];
groupshared float3 g_ba_lds_stage2[16];

// Wave-size-agnostic 16x16 deterministic Neumaier workgroup reduction over 256 lanes.
// Every lane in the workgroup must reach this call (never early-return before it).
float3 baWorkgroupReduceVec3(uint lid, float3 val)
{
    g_ba_lds_vec3[lid] = val;
    GroupMemoryBarrierWithGroupSync();

    // Keep these sums as loops. Inlining this reducer for every matrix
    // triplet in view assembly would otherwise duplicate all 16 additions.
    if (lid < 16u)
    {
        NeumaierVec3 row_acc;
        row_acc.init();
        uint base = lid * 16u;
        [loop]
        for (uint j = 0u; j < 16u; ++j)
            row_acc.add(g_ba_lds_vec3[base + j]);
        g_ba_lds_stage2[lid] = row_acc.result();
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid == 0u)
    {
        NeumaierVec3 col_acc;
        col_acc.init();
        [loop]
        for (uint j = 0u; j < 16u; ++j)
            col_acc.add(g_ba_lds_stage2[j]);
        g_ba_lds_stage2[0] = col_acc.result();
    }
    GroupMemoryBarrierWithGroupSync();
    float3 total = g_ba_lds_stage2[0];
    GroupMemoryBarrierWithGroupSync();
    return total;
}

Vec6 baWorkgroupReduceVec6(uint lid, Vec6 v)
{
    float3 lo3 = baWorkgroupReduceVec3(lid, v.lo.xyz);
    float3 hi3 = baWorkgroupReduceVec3(lid, float3(v.lo.w, v.hi.x, v.hi.y));
    Vec6 out_v;
    out_v.lo = float4(lo3, hi3.x);
    out_v.hi = float4(hi3.y, hi3.z, 0.0f, 0.0f);
    return out_v;
}

Sym6x6 baWorkgroupReduceSym6x6(uint lid, Sym6x6 S)
{
    float3 v0 = baWorkgroupReduceVec3(lid, S.r0.xyz);
    float3 v1 = baWorkgroupReduceVec3(lid, float3(S.r0.w, S.r1.x, S.r1.y));
    float3 v2 = baWorkgroupReduceVec3(lid, float3(S.r1.z, S.r1.w, S.r2.x));
    float3 v3 = baWorkgroupReduceVec3(lid, S.r2.yzw);
    float3 v4 = baWorkgroupReduceVec3(lid, S.r3.xyz);
    float3 v5 = baWorkgroupReduceVec3(lid, float3(S.r3.w, S.r4.x, S.r4.y));
    float3 v6 = baWorkgroupReduceVec3(lid, float3(S.r4.z, S.r4.w, S.r5.x));

    Sym6x6 out_s;
    out_s.r0 = float4(v0, v1.x);
    out_s.r1 = float4(v1.y, v1.z, v2.x, v2.y);
    out_s.r2 = float4(v2.z, v3);
    out_s.r3 = float4(v4, v5.x);
    out_s.r4 = float4(v5.y, v5.z, v6.x, v6.y);
    out_s.r5 = float4(v6.z, 0.0f, 0.0f, 0.0f);
    return out_s;
}

Mat6x6 baWorkgroupReduceMat6x6(uint lid, Mat6x6 M)
{
    float3 s0 = baWorkgroupReduceVec3(lid, M.b0.xyz);
    float3 s1 = baWorkgroupReduceVec3(lid, float3(M.b0.w, M.b1.xy));
    float3 s2 = baWorkgroupReduceVec3(lid, float3(M.b1.zw, M.b2.x));
    float3 s3 = baWorkgroupReduceVec3(lid, M.b2.yzw);
    float3 s4 = baWorkgroupReduceVec3(lid, M.b3.xyz);
    float3 s5 = baWorkgroupReduceVec3(lid, float3(M.b3.w, M.b4.xy));
    float3 s6 = baWorkgroupReduceVec3(lid, float3(M.b4.zw, M.b5.x));
    float3 s7 = baWorkgroupReduceVec3(lid, M.b5.yzw);
    float3 s8 = baWorkgroupReduceVec3(lid, M.b6.xyz);
    float3 s9 = baWorkgroupReduceVec3(lid, float3(M.b6.w, M.b7.xy));
    float3 s10 = baWorkgroupReduceVec3(lid, float3(M.b7.zw, M.b8.x));
    float3 s11 = baWorkgroupReduceVec3(lid, M.b8.yzw);

    Mat6x6 out_m;
    out_m.b0 = float4(s0, s1.x);
    out_m.b1 = float4(s1.yz, s2.xy);
    out_m.b2 = float4(s2.z, s3);
    out_m.b3 = float4(s4, s5.x);
    out_m.b4 = float4(s5.yz, s6.xy);
    out_m.b5 = float4(s6.z, s7);
    out_m.b6 = float4(s8, s9.x);
    out_m.b7 = float4(s9.yz, s10.xy);
    out_m.b8 = float4(s10.z, s11);
    return out_m;
}

// Grid-stride Huber cost evaluation over observations into per-block partials.
// obs_meta = (view_idx, pt_idx, intr_idx, model_id).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baEvaluateCostBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> pose_q,
    StructuredBuffer<float4> pose_t,
    StructuredBuffer<CameraIntrinsics> cam_intrinsics,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<float4> obs_2d_depth,
    StructuredBuffer<uint4> obs_meta,
    RWStructuredBuffer<float2> cost_partials,
    uniform BundleAdjustParams params,
    uniform uint num_blocks)
{
    NeumaierScalar acc_cost;
    acc_cost.init();

    uint stride = num_blocks * GP_GROUP_SIZE;
    for (uint k = gid.x * GP_GROUP_SIZE + lid; k < params.num_observations; k += stride)
    {
        uint4 meta = obs_meta[k];
        float3x3 R_i = quatToMat3x3(pose_q[meta.x]);
        float3 p_cam = mul(R_i, pt_positions[meta.y].xyz) + pose_t[meta.x].xyz;
        bool valid_front = false;
        float4 obs_d = obs_2d_depth[k];
        float3 r_k = evaluateObservationResidual(
            p_cam, cam_intrinsics[meta.z], meta.w, obs_d, params, valid_front
        );
        float cost_k = observationCost(r_k, params);
        acc_cost.add(cost_k);
    }

    float3 reduced = baWorkgroupReduceVec3(lid, float3(acc_cost.result(), 0.0f, 0.0f));
    if (lid == 0u)
        cost_partials[gid.x] = float2(reduced.x, 0.0f);
}

// Final single-workgroup reduction of block cost partials plus 6-DoF SE(3) anchor pose prior.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baReduceCostBlocks(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float2> cost_partials,
    StructuredBuffer<float4> eval_pose_q,
    StructuredBuffer<float4> eval_pose_t,
    StructuredBuffer<float4> cur_pose_q,
    StructuredBuffer<float4> cur_pose_t,
    StructuredBuffer<Vec6> pcg_dx,
    StructuredBuffer<float4> extra_anchor_q,
    StructuredBuffer<float4> extra_anchor_t,
    RWStructuredBuffer<float2> cost_out,
    uniform BundleAdjustParams params,
    uniform uint num_blocks,
    uniform uint include_pred)
{
    float2 val = (lid < num_blocks) ? cost_partials[lid] : float2(0.0f, 0.0f);

    NeumaierScalar extra_c;
    extra_c.init();
    NeumaierScalar extra_p;
    extra_p.init();
    if (params.anchor_weight > 0.0f)
    {
        for (uint v = lid; v < params.num_views; v += GP_GROUP_SIZE)
        {
            float4 anc_t = extra_anchor_t[v];
            if (v != params.anchor_view && anc_t.w > 0.5f)
            {
                float4 anc_q = extra_anchor_q[v];
                Vec6 r_e;
                float j_u[6][6];
                evaluateAnchorPosePrior(
                    eval_pose_q[v], eval_pose_t[v].xyz, anc_q, anc_t.xyz, r_e, j_u
                );
                extra_c.add(0.5f * params.anchor_weight * dotVec6(r_e, r_e));
                if (include_pred != 0u)
                {
                    Vec6 r_cur;
                    float j_cur[6][6];
                    evaluateAnchorPosePrior(
                        cur_pose_q[v], cur_pose_t[v].xyz, anc_q, anc_t.xyz, r_cur, j_cur
                    );
                    Vec6 j_dx = mat6x6MulVec(packMat6x6(j_cur), pcg_dx[v]);
                    extra_p.add(
                        -params.anchor_weight * (dotVec6(r_cur, j_dx) + 0.5f * dotVec6(j_dx, j_dx))
                    );
                }
            }
        }
    }

    float3 reduced = baWorkgroupReduceVec3(
        lid, float3(val.x + extra_c.result(), val.y + extra_p.result(), 0.0f)
    );

    if (lid == 0u)
    {
        float total_cost = reduced.x;
        float total_pred = reduced.y;

        if (params.anchor_view < params.num_views && params.anchor_weight > 0.0f)
        {
            uint av = params.anchor_view;
            Vec6 r_eval;
            float j_unused[6][6];
            evaluateAnchorPosePrior(
                eval_pose_q[av], eval_pose_t[av].xyz,
                params.anchor_q, params.anchor_t.xyz,
                r_eval, j_unused
            );
            total_cost += 0.5f * params.anchor_weight * dotVec6(r_eval, r_eval);

            if (include_pred != 0u)
            {
                Vec6 r_cur;
                float j_cur[6][6];
                evaluateAnchorPosePrior(
                    cur_pose_q[av], cur_pose_t[av].xyz,
                    params.anchor_q, params.anchor_t.xyz,
                    r_cur, j_cur
                );
                Vec6 j_dx = mat6x6MulVec(packMat6x6(j_cur), pcg_dx[av]);
                total_pred += -params.anchor_weight * (
                    dotVec6(r_cur, j_dx) + 0.5f * dotVec6(j_dx, j_dx)
                );
            }
        }
        cost_out[0] = float2(total_cost, total_pred);
    }
}

// Step 1: Per-observation projection, IRLS weighting, and exact analytic Jacobians.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baLinearizeObservations(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pose_q,
    StructuredBuffer<float4> pose_t,
    StructuredBuffer<CameraIntrinsics> cam_intrinsics,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<float4> obs_2d_depth,
    StructuredBuffer<uint4> obs_meta,
    RWStructuredBuffer<float4> obs_res_weight,
    RWStructuredBuffer<Mat3x6> obs_j_pose,
    RWStructuredBuffer<Mat3x3> obs_j_pt,
    RWStructuredBuffer<Mat2x6> obs_j_intr,
    uniform BundleAdjustParams params)
{
    uint k = linearThreadIndex256(dtid);
    if (k >= params.num_observations)
        return;

    uint4 meta = obs_meta[k];
    float3x3 R_i = quatToMat3x3(pose_q[meta.x]);
    float3 t_i = pose_t[meta.x].xyz;
    float3 X_p = pt_positions[meta.y].xyz;

    float3 res;
    float w_k;
    Mat3x6 jp;
    Mat3x3 jx;
    Mat2x6 ji;
    linearizeObservationModel(
        R_i, t_i, X_p, cam_intrinsics[meta.z], meta.w, obs_2d_depth[k], params,
        res, w_k, jp, jx, ji
    );

    obs_res_weight[k] = float4(res, w_k);
    obs_j_pose[k] = jp;
    obs_j_pt[k] = jx;
    if (params.optimize_intrinsics != 0u)
        obs_j_intr[k] = ji;
}

// Step 2: Assemble 3x3 point blocks V_p and b_p over point-sorted CSR and invert V_p.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baAssemblePoints(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x3> obs_j_pt,
    RWStructuredBuffer<Sym3x3> pt_V_inv,
    RWStructuredBuffer<float4> pt_b,
    RWStructuredBuffer<float4> pt_V_inv_b,
    uniform BundleAdjustParams params)
{
    uint p = linearThreadIndex256(dtid);
    if (p >= params.num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierSym3x3 acc_V;
    acc_V.init();
    NeumaierVec3 acc_g;
    acc_g.init();

    for (uint k = start; k < end; ++k)
    {
        float4 rw = obs_res_weight[k];
        float w_2d = rw.w;
        float w_z = depthIrlsWeight(rw, params);
        if (w_2d <= 0.0f && w_z <= 0.0f)
            continue;
        Mat3x3 jx = obs_j_pt[k];
        acc_V.add(outerMat3x3Weighted(w_2d, w_z, jx));
        acc_g.add(mat3x3TransMulVec(jx, float3(w_2d * rw.xy, w_z * rw.z)));
    }

    Sym3x3 V_p = acc_V.result();
    float3 diag_raw = V_p.diag_m01.xyz;
    V_p.diag_m01.xyz = diag_raw + params.lambda_val * max(diag_raw, float3(params.diag_floor));

    float3 b_p = -acc_g.result();
    Sym3x3 V_inv = invertSym3x3(V_p);
    float3 vinv_bp = sym3x3MulVec(V_inv, b_p);

    pt_V_inv[p] = V_inv;
    pt_b[p] = float4(b_p, 0.0f);
    pt_V_inv_b[p] = float4(vinv_bp, 0.0f);
}

// Step 3a: Assemble 6x6 view pose blocks U_pose_i, U_pose_i^-1, Schur RHS b_schur_pose_i,
// and optional per-view intrinsics blocks (C_i, U_intr_part_i, b_schur_intr_part_i) using
// 1 workgroup of 256 threads per view.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baAssembleViews(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> view_offsets,
    StructuredBuffer<uint> view_obs_indices,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x6> obs_j_pose,
    StructuredBuffer<Mat3x3> obs_j_pt,
    StructuredBuffer<Mat2x6> obs_j_intr,
    StructuredBuffer<float4> pt_V_inv_b,
    StructuredBuffer<float4> pose_q,
    StructuredBuffer<float4> pose_t,
    StructuredBuffer<float4> extra_anchor_q,
    StructuredBuffer<float4> extra_anchor_t,
    RWStructuredBuffer<Sym6x6> view_U,
    RWStructuredBuffer<Sym6x6> block_U_inv,
    RWStructuredBuffer<Vec6> block_b_schur,
    RWStructuredBuffer<Mat6x6> view_C_pose_intr,
    RWStructuredBuffer<Sym6x6> view_U_intr_part,
    RWStructuredBuffer<Vec6> view_b_intr_part,
    RWStructuredBuffer<Sym6x6> view_C_t_U_inv_C,
    RWStructuredBuffer<Vec6> view_q_intr_part,
    RWStructuredBuffer<Vec6> pcg_dx,
    RWStructuredBuffer<Vec6> pcg_r,
    RWStructuredBuffer<Vec6> pcg_z,
    RWStructuredBuffer<Vec6> pcg_p,
    uniform BundleAdjustParams params)
{
    uint view_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (view_idx >= params.num_views)
        return;

    uint start = view_offsets[view_idx];
    uint end = view_offsets[view_idx + 1u];

    NeumaierSym6x6 acc_U_pose;
    acc_U_pose.init();
    NeumaierVec6 acc_rhs_pose;
    acc_rhs_pose.init();

    NeumaierSym6x6 acc_U_intr;
    acc_U_intr.init();
    NeumaierVec6 acc_rhs_intr;
    acc_rhs_intr.init();

    float c_acc[6][6];
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        [unroll]
        for (uint b = 0u; b < 6u; ++b)
            c_acc[a][b] = 0.0f;
    }

    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint k = view_obs_indices[idx];
        float4 rw = obs_res_weight[k];
        float w_2d = rw.w;
        float w_z = depthIrlsWeight(rw, params);
        if (w_2d <= 0.0f && w_z <= 0.0f)
            continue;

        uint pt_idx = obs_meta[k].y;
        Mat3x6 jp = obs_j_pose[k];
        Mat3x3 jx = obs_j_pt[k];

        // Effective residual after Schur point elimination: r_k + J_pt * (V_p^-1 * b_p),
        // because b_schur = -sum J^T W r - sum J^T W J_pt (V_p^-1 b_p) = -sum J^T W (r + J_pt V_p^-1 b_p).
        float3 r_eff = rw.xyz + mat3x3MulVec(jx, pt_V_inv_b[pt_idx].xyz);
        float3 wr_eff = float3(w_2d * r_eff.xy, w_z * r_eff.z);

        acc_U_pose.add(outerMat3x6Weighted(w_2d, w_z, jp));
        acc_rhs_pose.add(mat3x6TransMulVec(jp, -wr_eff));

        if (params.optimize_intrinsics != 0u)
        {
            Mat2x6 ji = obs_j_intr[k];
            acc_U_intr.add(outerMat2x6(w_2d, ji));
            acc_rhs_intr.add(mat2x6TransMulVec2(ji, -wr_eff.xy));

            Mat6x6 ck = crossMat3x6Mat2x6(w_2d, jp, ji);
            float cm[6][6];
            unpackMat6x6(ck, cm);
            [unroll]
            for (uint a = 0u; a < 6u; ++a)
            {
                [unroll]
                for (uint b = 0u; b < 6u; ++b)
                    c_acc[a][b] += cm[a][b];
            }
        }
    }

    Sym6x6 U_pose_raw = baWorkgroupReduceSym6x6(lid, acc_U_pose.result());
    Vec6 b_pose_schur = baWorkgroupReduceVec6(lid, acc_rhs_pose.result());

    Sym6x6 U_intr_part = zeroSym6x6();
    Vec6 b_intr_part = zeroVec6();
    Mat6x6 C_view = zeroMat6x6();
    if (params.optimize_intrinsics != 0u)
    {
        U_intr_part = baWorkgroupReduceSym6x6(lid, acc_U_intr.result());
        b_intr_part = baWorkgroupReduceVec6(lid, acc_rhs_intr.result());
        C_view = baWorkgroupReduceMat6x6(lid, packMat6x6(c_acc));
    }

    if (lid == 0u)
    {
        bool is_primary_anchor = (view_idx == params.anchor_view);
        float4 extra_t = extra_anchor_t[view_idx];
        bool is_extra_anchor = (!is_primary_anchor) && (extra_t.w > 0.5f);
        if ((is_primary_anchor || is_extra_anchor) && params.anchor_weight > 0.0f)
        {
            float4 anc_q = is_primary_anchor ? params.anchor_q : extra_anchor_q[view_idx];
            float3 anc_t = is_primary_anchor ? params.anchor_t.xyz : extra_t.xyz;
            Vec6 r_a;
            float j_a[6][6];
            evaluateAnchorPosePrior(
                pose_q[view_idx], pose_t[view_idx].xyz,
                anc_q, anc_t,
                r_a, j_a
            );

            float u_m[6][6];
            unpackSym6x6(U_pose_raw, u_m);
            [unroll]
            for (uint a = 0u; a < 6u; ++a)
            {
                for (uint b = a; b < 6u; ++b)
                {
                    float acc = 0.0f;
                    [unroll]
                    for (uint r = 0u; r < 6u; ++r)
                        acc += j_a[r][a] * j_a[r][b];
                    float v = u_m[a][b] + params.anchor_weight * acc;
                    u_m[a][b] = v;
                    u_m[b][a] = v;
                }
            }
            U_pose_raw = packSym6x6(u_m);

            Vec6 jt_ra = mat6x6TransMulVec(packMat6x6(j_a), r_a);
            b_pose_schur = subVec6(b_pose_schur, scaleVec6(params.anchor_weight, jt_ra));
        }

        Sym6x6 U_pose = dampSym6x6(U_pose_raw, params.lambda_val, params.diag_floor);
        Sym6x6 U_pose_inv = invertSym6x6(U_pose);
        Vec6 z0 = sym6x6MulVec(U_pose_inv, b_pose_schur);

        view_U[view_idx] = U_pose;
        block_U_inv[view_idx] = U_pose_inv;
        block_b_schur[view_idx] = b_pose_schur;
        pcg_dx[view_idx] = zeroVec6();
        pcg_r[view_idx] = b_pose_schur;
        pcg_z[view_idx] = z0;
        pcg_p[view_idx] = z0;

        if (params.optimize_intrinsics != 0u)
        {
            view_C_pose_intr[view_idx] = C_view;
            view_U_intr_part[view_idx] = U_intr_part;
            view_b_intr_part[view_idx] = b_intr_part;
            view_C_t_U_inv_C[view_idx] = computeCtUinvC(C_view, U_pose_inv);
            view_q_intr_part[view_idx] = mat6x6TransMulVec(C_view, z0);
        }
    }
}

// Step 3b (when optimize_intrinsics != 0): Reduce per-view intrinsics blocks into shared cameras
// and build exact block-Schur intrinsics preconditioner S_intr = U_intr - sum C_v^T U_pose,v^-1 C_v.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baAssembleIntrinsics(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> intr_view_offsets,
    StructuredBuffer<uint> intr_view_indices,
    StructuredBuffer<uint> intr_model_ids,
    StructuredBuffer<Sym6x6> view_U_intr_part,
    StructuredBuffer<Vec6> view_b_intr_part,
    StructuredBuffer<Sym6x6> view_C_t_U_inv_C,
    StructuredBuffer<Vec6> view_q_intr_part,
    RWStructuredBuffer<Sym6x6> intr_U,
    RWStructuredBuffer<Sym6x6> block_U_inv,
    RWStructuredBuffer<Sym6x6> intr_S_inv,
    RWStructuredBuffer<uint> intr_schur_coupled,
    RWStructuredBuffer<Vec6> block_b_schur,
    RWStructuredBuffer<Vec6> pcg_dx,
    RWStructuredBuffer<Vec6> pcg_r,
    RWStructuredBuffer<Vec6> pcg_z,
    RWStructuredBuffer<Vec6> pcg_p,
    uniform BundleAdjustParams params)
{
    uint c = linearThreadIndex256(dtid);
    if (c >= params.num_intrinsics)
        return;

    uint start = intr_view_offsets[c];
    uint end = intr_view_offsets[c + 1u];

    NeumaierSym6x6 acc_U;
    acc_U.init();
    NeumaierVec6 acc_b;
    acc_b.init();
    NeumaierSym6x6 acc_CtUC;
    acc_CtUC.init();
    NeumaierVec6 acc_Ctz0;
    acc_Ctz0.init();

    for (uint idx = start; idx < end; ++idx)
    {
        uint v_idx = intr_view_indices[idx];
        acc_U.add(view_U_intr_part[v_idx]);
        acc_b.add(view_b_intr_part[v_idx]);
        acc_CtUC.add(view_C_t_U_inv_C[v_idx]);
        acc_Ctz0.add(view_q_intr_part[v_idx]);
    }

    uint active_dof = activeDofForCameraModel(intr_model_ids[c]);
    Sym6x6 U_c = dampSym6x6Active(acc_U.result(), params.lambda_val, params.diag_floor, active_dof);
    Sym6x6 U_c_inv = invertSym6x6Active(U_c, active_dof);
    Vec6 b_c = acc_b.result();

    float u_mat[6][6];
    unpackSym6x6(U_c, u_mat);
    float ref_scale = 0.0f;
    [unroll]
    for (uint d = 0u; d < 6u; ++d)
    {
        if (d < active_dof)
            ref_scale = max(ref_scale, abs(u_mat[d][d]));
    }

    Sym6x6 S_c = subSym6x6Active(U_c, acc_CtUC.result(), active_dof);
    bool spd_ok = false;
    Sym6x6 S_c_inv = invertSym6x6ActiveChecked(S_c, active_dof, ref_scale, spd_ok);

    Vec6 z0;
    if (spd_ok)
    {
        intr_schur_coupled[c] = 1u;
        intr_S_inv[c] = S_c_inv;
        z0 = sym6x6MulVec(S_c_inv, subVec6(b_c, acc_Ctz0.result()));
    }
    else
    {
        intr_schur_coupled[c] = 0u;
        intr_S_inv[c] = U_c_inv;
        z0 = sym6x6MulVec(U_c_inv, b_c);
    }

    uint slot = params.num_views + c;
    intr_U[c] = U_c;
    block_U_inv[slot] = U_c_inv;
    block_b_schur[slot] = b_c;
    pcg_dx[slot] = zeroVec6();
    pcg_r[slot] = b_c;
    pcg_z[slot] = z0;
    pcg_p[slot] = z0;
}

// Back-substitute z_pose_v = z0_pose_v - U_pose_v^-1 * (C_v * z_intr_c) at PCG init k = 0.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baFinishInitPrecond(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> view_intr_indices,
    StructuredBuffer<uint> intr_schur_coupled,
    StructuredBuffer<Sym6x6> block_U_inv,
    StructuredBuffer<Mat6x6> view_C_pose_intr,
    RWStructuredBuffer<Vec6> pcg_z,
    RWStructuredBuffer<Vec6> pcg_p,
    uniform BundleAdjustParams params)
{
    uint v = linearThreadIndex256(dtid);
    if (v >= params.num_views)
        return;

    uint c = view_intr_indices[v];
    if (intr_schur_coupled[c] == 0u)
        return;

    Vec6 corr = sym6x6MulVec(
        block_U_inv[v],
        mat6x6MulVec(view_C_pose_intr[v], pcg_z[params.num_views + c])
    );
    Vec6 z_v = subVec6(pcg_z[v], corr);
    pcg_z[v] = z_v;
    pcg_p[v] = z_v;
}

// Step 3c: Scatter camera search vector p onto 3D points: pt_temp[p] = V_p^-1 * (W^T * p)_p.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgScatterPointWtP(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x6> obs_j_pose,
    StructuredBuffer<Mat3x3> obs_j_pt,
    StructuredBuffer<Mat2x6> obs_j_intr,
    StructuredBuffer<Sym3x3> pt_V_inv,
    StructuredBuffer<Vec6> pcg_p,
    RWStructuredBuffer<float4> pt_temp,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform BundleAdjustParams params)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint p = linearThreadIndex256(dtid);
    if (p >= params.num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierVec3 acc;
    acc.init();
    for (uint k = start; k < end; ++k)
    {
        float4 rw = obs_res_weight[k];
        float w_2d = rw.w;
        float w_z = depthIrlsWeight(rw, params);
        if (w_2d <= 0.0f && w_z <= 0.0f)
            continue;
        uint4 meta = obs_meta[k];
        float3 dr = mat3x6MulVec(obs_j_pose[k], pcg_p[meta.x]);
        if (params.optimize_intrinsics != 0u)
            dr += mat2x6MulVec3(obs_j_intr[k], pcg_p[params.num_views + meta.z]);
        acc.add(mat3x3TransMulVec(obs_j_pt[k], float3(w_2d * dr.xy, w_z * dr.z)));
    }

    float3 vinv_wtp = sym3x3MulVec(pt_V_inv[p], acc.result());
    pt_temp[p] = float4(vinv_wtp, 0.0f);
}

// Step 3d: Gather (S * p)_pose_i = U_pose_i * p_i + C_i * p_intr - (W * pt_temp)_pose_i
// using 1 workgroup of 256 threads per view, plus per-view intrinsics partials.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgGatherViewSp(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> view_offsets,
    StructuredBuffer<uint> view_obs_indices,
    StructuredBuffer<uint> view_intr_indices,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x6> obs_j_pose,
    StructuredBuffer<Mat3x3> obs_j_pt,
    StructuredBuffer<Mat2x6> obs_j_intr,
    StructuredBuffer<Sym6x6> view_U,
    StructuredBuffer<Mat6x6> view_C_pose_intr,
    StructuredBuffer<Vec6> pcg_p,
    StructuredBuffer<float4> pt_temp,
    RWStructuredBuffer<Vec6> pcg_q,
    RWStructuredBuffer<Vec6> view_q_intr_part,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform BundleAdjustParams params)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint view_idx = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (view_idx >= params.num_views)
        return;

    uint start = view_offsets[view_idx];
    uint end = view_offsets[view_idx + 1u];

    NeumaierVec6 acc_wt_pose;
    acc_wt_pose.init();
    NeumaierVec6 acc_wt_intr;
    acc_wt_intr.init();

    for (uint idx = start + lid; idx < end; idx += GP_GROUP_SIZE)
    {
        uint k = view_obs_indices[idx];
        float4 rw = obs_res_weight[k];
        float w_2d = rw.w;
        float w_z = depthIrlsWeight(rw, params);
        if (w_2d <= 0.0f && w_z <= 0.0f)
            continue;
        uint pt_idx = obs_meta[k].y;
        float3 jx_t = mat3x3MulVec(obs_j_pt[k], pt_temp[pt_idx].xyz);
        float3 w_jx_t = float3(w_2d * jx_t.xy, w_z * jx_t.z);
        acc_wt_pose.add(mat3x6TransMulVec(obs_j_pose[k], w_jx_t));
        if (params.optimize_intrinsics != 0u)
            acc_wt_intr.add(mat2x6TransMulVec2(obs_j_intr[k], w_jx_t.xy));
    }

    Vec6 wt_pose = baWorkgroupReduceVec6(lid, acc_wt_pose.result());
    Vec6 wt_intr = zeroVec6();
    if (params.optimize_intrinsics != 0u)
        wt_intr = baWorkgroupReduceVec6(lid, acc_wt_intr.result());

    if (lid == 0u)
    {
        Vec6 p_pose = pcg_p[view_idx];
        Vec6 sp_pose = subVec6(sym6x6MulVec(view_U[view_idx], p_pose), wt_pose);
        if (params.optimize_intrinsics != 0u)
        {
            uint intr_idx = view_intr_indices[view_idx];
            Mat6x6 C_i = view_C_pose_intr[view_idx];
            sp_pose = addVec6(sp_pose, mat6x6MulVec(C_i, pcg_p[params.num_views + intr_idx]));
            view_q_intr_part[view_idx] = subVec6(mat6x6TransMulVec(C_i, p_pose), wt_intr);
        }
        pcg_q[view_idx] = sp_pose;
    }
}

// Step 3e (when optimize_intrinsics != 0): Gather shared intrinsics rows of S * p.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgGatherIntrinsicsSp(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> intr_view_offsets,
    StructuredBuffer<uint> intr_view_indices,
    StructuredBuffer<Sym6x6> intr_U,
    StructuredBuffer<Vec6> pcg_p,
    StructuredBuffer<Vec6> view_q_intr_part,
    RWStructuredBuffer<Vec6> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform BundleAdjustParams params)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    uint c = linearThreadIndex256(dtid);
    if (c >= params.num_intrinsics)
        return;

    uint start = intr_view_offsets[c];
    uint end = intr_view_offsets[c + 1u];

    NeumaierVec6 acc;
    acc.init();
    for (uint idx = start; idx < end; ++idx)
        acc.add(view_q_intr_part[intr_view_indices[idx]]);

    uint slot = params.num_views + c;
    pcg_q[slot] = addVec6(sym6x6MulVec(intr_U[c], pcg_p[slot]), acc.result());
}

// Deterministic block dot-product over 6D PCG vectors (poses + optional intrinsics).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgDotBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<Vec6> vec_a,
    StructuredBuffer<Vec6> vec_b,
    RWStructuredBuffer<float> dot_partials,
    StructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_cam_blocks,
    uniform uint num_reduce_blocks)
{
    if (!pcgWorkActive(pcg_scalars, tol_sq))
        return;

    NeumaierScalar acc;
    acc.init();

    uint stride = num_reduce_blocks * GP_GROUP_SIZE;
    for (uint i = gid.x * GP_GROUP_SIZE + lid; i < num_cam_blocks; i += stride)
        acc.add(dotVec6(vec_a[i], vec_b[i]));

    float3 reduced = baWorkgroupReduceVec3(lid, float3(acc.result(), 0.0f, 0.0f));
    if (lid == 0u)
        dot_partials[gid.x] = reduced.x;
}

// Single-workgroup final dot reduction and GPU-resident PCG scalar step update.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgReduceScalar(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float> dot_partials,
    RWStructuredBuffer<float> pcg_scalars,
    uniform uint num_reduce_blocks,
    uniform uint mode,
    uniform float tol_sq)
{
    float val = (lid < num_reduce_blocks) ? dot_partials[lid] : 0.0f;
    float total = baWorkgroupReduceVec3(lid, float3(val, 0.0f, 0.0f)).x;

    if (lid == 0u)
        updatePcgScalarState(pcg_scalars, total, mode, tol_sq);
}

// Single-workgroup dot product and scalar state update for up to 1024 camera blocks.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgDotAndReduceSingle(
    uint lid: SV_GroupIndex,
    StructuredBuffer<Vec6> vec_a,
    StructuredBuffer<Vec6> vec_b,
    RWStructuredBuffer<float> dot_partials,
    RWStructuredBuffer<float> pcg_scalars,
    uniform float tol_sq,
    uniform uint num_cam_blocks,
    uniform uint mode)
{
    bool active = tol_sq < 0.0f
        || (pcg_scalars[5] == 0.0f && pcg_scalars[0] > tol_sq * pcg_scalars[1] && pcg_scalars[0] > GP_SCALE_FLOOR);
    NeumaierScalar acc;
    acc.init();
    if (active)
    {
        for (uint i = lid; i < num_cam_blocks; i += GP_GROUP_SIZE)
            acc.add(dotVec6(vec_a[i], vec_b[i]));
    }
    float partial = baWorkgroupReduceVec3(lid, float3(acc.result(), 0.0f, 0.0f)).x;
    if (active && lid == 0u)
        dot_partials[0] = partial;
    float val = (lid == 0u) ? (active ? partial : dot_partials[0]) : 0.0f;
    float total = baWorkgroupReduceVec3(lid, float3(val, 0.0f, 0.0f)).x;
    if (lid == 0u)
        updatePcgScalarState(pcg_scalars, total, mode, tol_sq);
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgUpdateDxRZ(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Sym6x6> block_U_inv,
    StructuredBuffer<Vec6> pcg_p,
    StructuredBuffer<Vec6> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<Vec6> pcg_dx,
    RWStructuredBuffer<Vec6> pcg_r,
    RWStructuredBuffer<Vec6> pcg_z,
    uniform uint num_cam_blocks)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_cam_blocks)
        return;

    float alpha = pcg_scalars[3];
    if (alpha == 0.0f)
        return;

    Vec6 dx_new = addVec6(pcg_dx[i], scaleVec6(alpha, pcg_p[i]));
    Vec6 r_new = subVec6(pcg_r[i], scaleVec6(alpha, pcg_q[i]));
    Vec6 z_new = sym6x6MulVec(block_U_inv[i], r_new);

    pcg_dx[i] = dx_new;
    pcg_r[i] = r_new;
    pcg_z[i] = z_new;
}

// Coupled [pose, intrinsics] Schur preconditioner update:
// Stage 1: update dx, r for all blocks, pre-solve z0_pose = U_pose^-1 * r_pose and C_v^T * z0_pose.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgUpdateDxRPoseStage1(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> view_intr_indices,
    StructuredBuffer<uint> intr_schur_coupled,
    StructuredBuffer<Sym6x6> block_U_inv,
    StructuredBuffer<Mat6x6> view_C_pose_intr,
    StructuredBuffer<Vec6> pcg_p,
    StructuredBuffer<Vec6> pcg_q,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<Vec6> pcg_dx,
    RWStructuredBuffer<Vec6> pcg_r,
    RWStructuredBuffer<Vec6> pcg_z,
    RWStructuredBuffer<Vec6> view_q_intr_part,
    uniform BundleAdjustParams params)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= params.num_cam_blocks)
        return;

    float alpha = pcg_scalars[3];
    if (alpha == 0.0f)
        return;

    Vec6 dx_new = addVec6(pcg_dx[i], scaleVec6(alpha, pcg_p[i]));
    Vec6 r_new = subVec6(pcg_r[i], scaleVec6(alpha, pcg_q[i]));
    pcg_dx[i] = dx_new;
    pcg_r[i] = r_new;

    if (i < params.num_views)
    {
        Vec6 z0 = sym6x6MulVec(block_U_inv[i], r_new);
        pcg_z[i] = z0;
        uint c = view_intr_indices[i];
        if (intr_schur_coupled[c] != 0u)
            view_q_intr_part[i] = mat6x6TransMulVec(view_C_pose_intr[i], z0);
    }
}

// Stage 2: solve intrinsics Schur system z_intr = S_intr^-1 * (r_intr - sum C_v^T z0_pose_v).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgUpdatePrecondIntrStage2(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> intr_view_offsets,
    StructuredBuffer<uint> intr_view_indices,
    StructuredBuffer<uint> intr_schur_coupled,
    StructuredBuffer<Sym6x6> intr_S_inv,
    StructuredBuffer<Vec6> pcg_r,
    StructuredBuffer<Vec6> view_q_intr_part,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<Vec6> pcg_z,
    uniform BundleAdjustParams params)
{
    uint c = linearThreadIndex256(dtid);
    if (c >= params.num_intrinsics || pcg_scalars[3] == 0.0f)
        return;

    uint slot = params.num_views + c;
    Vec6 rhs = pcg_r[slot];
    if (intr_schur_coupled[c] != 0u)
    {
        uint start = intr_view_offsets[c];
        uint end = intr_view_offsets[c + 1u];
        NeumaierVec6 acc;
        acc.init();
        for (uint idx = start; idx < end; ++idx)
            acc.add(view_q_intr_part[intr_view_indices[idx]]);
        rhs = subVec6(rhs, acc.result());
    }
    pcg_z[slot] = sym6x6MulVec(intr_S_inv[c], rhs);
}

// Stage 3: back-substitute pose blocks z_pose = z0_pose - U_pose^-1 * (C_v * z_intr).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgUpdatePrecondPoseStage3(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> view_intr_indices,
    StructuredBuffer<uint> intr_schur_coupled,
    StructuredBuffer<Sym6x6> block_U_inv,
    StructuredBuffer<Mat6x6> view_C_pose_intr,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<Vec6> pcg_z,
    uniform BundleAdjustParams params)
{
    uint v = linearThreadIndex256(dtid);
    if (v >= params.num_views || pcg_scalars[3] == 0.0f)
        return;

    uint c = view_intr_indices[v];
    if (intr_schur_coupled[c] == 0u)
        return;

    Vec6 corr = sym6x6MulVec(
        block_U_inv[v],
        mat6x6MulVec(view_C_pose_intr[v], pcg_z[params.num_views + c])
    );
    pcg_z[v] = subVec6(pcg_z[v], corr);
}

[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baPcgUpdateP(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Vec6> pcg_z,
    StructuredBuffer<float> pcg_scalars,
    RWStructuredBuffer<Vec6> pcg_p,
    uniform uint num_cam_blocks,
    uniform float tol_sq)
{
    uint i = linearThreadIndex256(dtid);
    if (i >= num_cam_blocks)
        return;

    float rz = pcg_scalars[0];
    float rz0 = pcg_scalars[1];
    if (pcg_scalars[5] != 0.0f || rz <= tol_sq * rz0 || rz <= GP_SCALE_FLOOR)
        return;

    float beta = pcg_scalars[4];
    pcg_p[i] = addVec6(pcg_z[i], scaleVec6(beta, pcg_p[i]));
}

// Step 4a: Update trial SE(3) poses and trial shared camera intrinsics.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baApplyCameraSteps(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pose_q,
    StructuredBuffer<float4> pose_t,
    StructuredBuffer<CameraIntrinsics> cam_intrinsics,
    StructuredBuffer<uint> intr_model_ids,
    StructuredBuffer<Vec6> pcg_dx,
    RWStructuredBuffer<float4> trial_pose_q,
    RWStructuredBuffer<float4> trial_pose_t,
    RWStructuredBuffer<CameraIntrinsics> trial_cam_intrinsics,
    RWStructuredBuffer<Vec6> applied_intr_dx,
    uniform BundleAdjustParams params)
{
    uint idx = linearThreadIndex256(dtid);
    if (idx < params.num_views)
    {
        Vec6 dxi = pcg_dx[idx];
        float3 drho = dxi.lo.xyz;
        float3 dtheta = float3(dxi.lo.w, dxi.hi.xy);
        float4 q_new;
        float3 t_new;
        se3ExpLeftUpdate(pose_q[idx], pose_t[idx].xyz, drho, dtheta, q_new, t_new);
        trial_pose_q[idx] = q_new;
        trial_pose_t[idx] = float4(t_new, 0.0f);
    }

    if (idx < params.num_intrinsics)
    {
        if (params.optimize_intrinsics != 0u)
        {
            Vec6 app;
            trial_cam_intrinsics[idx] = applyIntrinsicsStep(
                cam_intrinsics[idx], intr_model_ids[idx], pcg_dx[params.num_views + idx], app
            );
            applied_intr_dx[idx] = app;
        }
        else
        {
            trial_cam_intrinsics[idx] = cam_intrinsics[idx];
            applied_intr_dx[idx] = zeroVec6();
        }
    }
}

// Step 4b: Back-substitute 3D point steps delta_X_p = V_p^-1 * (b_p - (W^T * delta_cam)_p).
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baRecoverPoints(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x6> obs_j_pose,
    StructuredBuffer<Mat3x3> obs_j_pt,
    StructuredBuffer<Mat2x6> obs_j_intr,
    StructuredBuffer<Sym3x3> pt_V_inv,
    StructuredBuffer<float4> pt_b,
    StructuredBuffer<Vec6> pcg_dx,
    StructuredBuffer<Vec6> applied_intr_dx,
    StructuredBuffer<float4> pt_positions,
    RWStructuredBuffer<float4> pt_dx,
    RWStructuredBuffer<float4> trial_pt_positions,
    uniform BundleAdjustParams params)
{
    uint p = linearThreadIndex256(dtid);
    if (p >= params.num_points)
        return;

    uint start = pt_offsets[p];
    uint end = pt_offsets[p + 1u];

    NeumaierVec3 acc_wt;
    acc_wt.init();
    for (uint k = start; k < end; ++k)
    {
        float4 rw = obs_res_weight[k];
        float w_2d = rw.w;
        float w_z = depthIrlsWeight(rw, params);
        if (w_2d <= 0.0f && w_z <= 0.0f)
            continue;
        uint4 meta = obs_meta[k];
        float3 dr = mat3x6MulVec(obs_j_pose[k], pcg_dx[meta.x]);
        if (params.optimize_intrinsics != 0u)
            dr += mat2x6MulVec3(obs_j_intr[k], applied_intr_dx[meta.z]);
        acc_wt.add(mat3x3TransMulVec(obs_j_pt[k], float3(w_2d * dr.xy, w_z * dr.z)));
    }

    float3 rhs_p = pt_b[p].xyz - acc_wt.result();
    float3 dx_p = sym3x3MulVec(pt_V_inv[p], rhs_p);

    pt_dx[p] = float4(dx_p, 0.0f);
    trial_pt_positions[p] = float4(pt_positions[p].xyz + dx_p, 0.0f);
}

// Step 4c: Evaluate trial Huber cost and exact Gauss-Newton quadratic predicted reduction.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void baEvaluateTrialBlocks(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> trial_pose_q,
    StructuredBuffer<float4> trial_pose_t,
    StructuredBuffer<CameraIntrinsics> trial_cam_intrinsics,
    StructuredBuffer<float4> trial_pt_positions,
    StructuredBuffer<float4> obs_2d_depth,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_res_weight,
    StructuredBuffer<Mat3x6> obs_j_pose,
    StructuredBuffer<Mat3x3> obs_j_pt,
    StructuredBuffer<Mat2x6> obs_j_intr,
    StructuredBuffer<Vec6> pcg_dx,
    StructuredBuffer<Vec6> applied_intr_dx,
    StructuredBuffer<float4> pt_dx,
    RWStructuredBuffer<float2> cost_partials,
    uniform BundleAdjustParams params,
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
        float3x3 R_trial = quatToMat3x3(trial_pose_q[meta.x]);
        float3 p_cam_trial = mul(R_trial, trial_pt_positions[meta.y].xyz) + trial_pose_t[meta.x].xyz;
        bool valid_front = false;
        float4 obs_d = obs_2d_depth[k];
        float3 r_trial = evaluateObservationResidual(
            p_cam_trial, trial_cam_intrinsics[meta.z], meta.w, obs_d, params, valid_front
        );
        float trial_cost_k = observationCost(r_trial, params);
        acc_cost.add(trial_cost_k);

        float4 rw_old = obs_res_weight[k];
        float w_2d = rw_old.w;
        float w_z = depthIrlsWeight(rw_old, params);
        if (w_2d > 0.0f || w_z > 0.0f)
        {
            float3 dr_k = mat3x6MulVec(obs_j_pose[k], pcg_dx[meta.x])
                        + mat3x3MulVec(obs_j_pt[k], pt_dx[meta.y].xyz);
            if (params.optimize_intrinsics != 0u)
                dr_k += mat2x6MulVec3(obs_j_intr[k], applied_intr_dx[meta.z]);
            float pred_2d = w_2d * (dot(rw_old.xy, dr_k.xy) + 0.5f * dot(dr_k.xy, dr_k.xy));
            float pred_z = w_z * (rw_old.z * dr_k.z + 0.5f * dr_k.z * dr_k.z);
            acc_pred.add(-(pred_2d + pred_z));
        }
    }

    float3 reduced = baWorkgroupReduceVec3(lid, float3(acc_cost.result(), acc_pred.result(), 0.0f));
    if (lid == 0u)
        cost_partials[gid.x] = reduced.xy;
}
