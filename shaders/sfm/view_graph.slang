// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// GPU compute kernel for two-view Essential matrix verification:
// evaluates normalized Sampson epipolar error and 4-branch triangulation cheirality
// across all candidate pairs in parallel (1 workgroup per pair).

#include "common/execution.slang"

groupshared uint4 g_vg_counts[128];

void evalCheiralBranchPair(
    float3 a,
    float3 x2,
    float3 t_pos,
    float bb,
    out bool pos_ok,
    out bool neg_ok)
{
    float aa = dot(a, a);
    float ab = -dot(a, x2);
    float det = aa * bb - ab * ab;
    if (det <= 1e-12f * aa * bb)
    {
        pos_ok = false;
        neg_ok = false;
        return;
    }

    float rhs0 = -dot(t_pos, a);
    float rhs1 = dot(t_pos, x2);
    float num_z1 = bb * rhs0 - ab * rhs1;
    float num_z2 = -ab * rhs0 + aa * rhs1;

    pos_ok = (num_z1 > 0.0f) && (num_z2 > 0.0f);
    neg_ok = (num_z1 < 0.0f) && (num_z2 < 0.0f);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void vgVerifyStoredEPairs(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<float4> pair_E_rows,
    StructuredBuffer<float4> pair_R0_rows,
    StructuredBuffer<float4> pair_R1_rows,
    StructuredBuffer<float4> pair_t_thresh,
    StructuredBuffer<uint> pair_offsets,
    StructuredBuffer<float4> match_uv12,
    RWStructuredBuffer<uint> match_branch_mask,
    RWStructuredBuffer<uint2> pair_best_result,
    uniform uint num_pairs)
{
    uint p = gid.y * LINEAR_DISPATCH_WIDTH + gid.x;
    if (p >= num_pairs)
        return;

    uint base3 = p * 3u;
    float3 e0 = pair_E_rows[base3 + 0u].xyz;
    float3 e1 = pair_E_rows[base3 + 1u].xyz;
    float3 e2 = pair_E_rows[base3 + 2u].xyz;

    float3 r0_0 = pair_R0_rows[base3 + 0u].xyz;
    float3 r0_1 = pair_R0_rows[base3 + 1u].xyz;
    float3 r0_2 = pair_R0_rows[base3 + 2u].xyz;

    float3 r1_0 = pair_R1_rows[base3 + 0u].xyz;
    float3 r1_1 = pair_R1_rows[base3 + 1u].xyz;
    float3 r1_2 = pair_R1_rows[base3 + 2u].xyz;

    float4 tt = pair_t_thresh[p];
    float3 t_pos = tt.xyz;
    float thresh_sq = tt.w;

    uint start = pair_offsets[p];
    uint end = pair_offsets[p + 1u];

    uint4 cnt = uint4(0u, 0u, 0u, 0u);
    for (uint k = start + lid; k < end; k += 128u)
    {
        float4 uv = match_uv12[k];
        float3 x1 = float3(uv.x, uv.y, 1.0f);
        float3 x2 = float3(uv.z, uv.w, 1.0f);

        float3 l2 = float3(dot(e0, x1), dot(e1, x1), dot(e2, x1));
        float3 l1 = float3(
            e0.x * x2.x + e1.x * x2.y + e2.x * x2.z,
            e0.y * x2.x + e1.y * x2.y + e2.y * x2.z,
            e0.z * x2.x + e1.z * x2.y + e2.z * x2.z
        );
        float err = dot(x2, l2);
        float denom = dot(l1.xy, l1.xy) + dot(l2.xy, l2.xy);
        if (denom <= 1e-15f || err * err > thresh_sq * denom)
        {
            match_branch_mask[k] = 0u;
            continue;
        }

        float bb = dot(x2, x2);
        float3 a0 = float3(dot(r0_0, x1), dot(r0_1, x1), dot(r0_2, x1));
        float3 a1 = float3(dot(r1_0, x1), dot(r1_1, x1), dot(r1_2, x1));

        bool b0_ok, b1_ok, b2_ok, b3_ok;
        evalCheiralBranchPair(a0, x2, t_pos, bb, b0_ok, b1_ok);
        evalCheiralBranchPair(a1, x2, t_pos, bb, b2_ok, b3_ok);

        uint mask = (b0_ok ? 1u : 0u)
                  | (b1_ok ? 2u : 0u)
                  | (b2_ok ? 4u : 0u)
                  | (b3_ok ? 8u : 0u);
        match_branch_mask[k] = mask;
        cnt += uint4(b0_ok ? 1u : 0u, b1_ok ? 1u : 0u, b2_ok ? 1u : 0u, b3_ok ? 1u : 0u);
    }

    g_vg_counts[lid] = cnt;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 64u; stride > 0u; stride >>= 1u)
    {
        if (lid < stride)
            g_vg_counts[lid] += g_vg_counts[lid + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u)
    {
        uint4 tot = g_vg_counts[0];
        uint best_b = 0u;
        uint best_c = tot.x;
        if (tot.y > best_c) { best_b = 1u; best_c = tot.y; }
        if (tot.z > best_c) { best_b = 2u; best_c = tot.z; }
        if (tot.w > best_c) { best_b = 3u; best_c = tot.w; }
        pair_best_result[p] = uint2(best_b, best_c);
    }
}
