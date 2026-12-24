// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// GPU compute kernels for distorted-pixel reprojection evaluation and Cauchy-weighted
// midpoint triangulation used during track filtering and post-BA track completion.

#include "common/execution.slang"
#include "sfm/bundle_adjustment_types.slang"

float sym3x3MinEigenvalue(Sym3x3 A)
{
    float a00 = A.diag_m01.x;
    float a11 = A.diag_m01.y;
    float a22 = A.diag_m01.z;
    float a01 = A.diag_m01.w;
    float a02 = A.off_pad.x;
    float a12 = A.off_pad.y;

    if (isnan(a00) || isnan(a11) || isnan(a22) || isnan(a01) || isnan(a02) || isnan(a12)
        || isinf(a00) || isinf(a11) || isinf(a22) || isinf(a01) || isinf(a02) || isinf(a12))
    {
        return -1.0f;
    }

    float q = (a00 + a11 + a22) * (1.0f / 3.0f);
    float d0 = a00 - q;
    float d1 = a11 - q;
    float d2 = a22 - q;
    float p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0f * (a01 * a01 + a02 * a02 + a12 * a12);
    float p = sqrt(max(p2, 0.0f) * (1.0f / 6.0f));
    if (p <= 1e-12f)
        return q;

    float inv_p = 1.0f / p;
    float b00 = d0 * inv_p;
    float b11 = d1 * inv_p;
    float b22 = d2 * inv_p;
    float b01 = a01 * inv_p;
    float b02 = a02 * inv_p;
    float b12 = a12 * inv_p;

    float det_b = b00 * (b11 * b22 - b12 * b12)
                - b01 * (b01 * b22 - b12 * b02)
                + b02 * (b01 * b12 - b11 * b02);
    float r = clamp(0.5f * det_b, -1.0f, 1.0f);
    float phi = acos(r) * (1.0f / 3.0f);
    // 2 * PI / 3 = 2.09439510239f
    return q + 2.0f * p * cos(phi + 2.09439510239f);
}

bool solveSym3x3Exact(Sym3x3 A, float3 b, out float3 x_out)
{
    x_out = float3(0.0f);
    float m00 = A.diag_m01.x;
    float m11 = A.diag_m01.y;
    float m22 = A.diag_m01.z;
    float m01 = A.diag_m01.w;
    float m02 = A.off_pad.x;
    float m12 = A.off_pad.y;

    float scale = max(max(abs(m00), abs(m11)), abs(m22));
    if (scale <= GP_SCALE_FLOOR || isnan(scale) || isinf(scale))
        return false;

    float inv_s = 1.0f / scale;
    float a00 = m00 * inv_s;
    float a11 = m11 * inv_s;
    float a22 = m22 * inv_s;
    float a01 = m01 * inv_s;
    float a02 = m02 * inv_s;
    float a12 = m12 * inv_s;

    float c00 = a11 * a22 - a12 * a12;
    float c01 = a02 * a12 - a01 * a22;
    float c02 = a01 * a12 - a02 * a11;
    float c11 = a00 * a22 - a02 * a02;
    float c12 = a02 * a01 - a00 * a12;
    float c22 = a00 * a11 - a01 * a01;

    float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (det <= GP_SCALE_FLOOR || isnan(det) || isinf(det))
        return false;

    float3 b_s = b * inv_s;
    float3 num = float3(
        c00 * b_s.x + c01 * b_s.y + c02 * b_s.z,
        c01 * b_s.x + c11 * b_s.y + c12 * b_s.z,
        c02 * b_s.x + c12 * b_s.y + c22 * b_s.z
    );
    x_out = num / det;
    return !any(isnan(x_out)) && !any(isinf(x_out));
}

// Evaluate distorted pixel squared reprojection errors across observations.
// Returns -1.0f when point is uninitialized (pt.w <= 0.5), inactive, behind camera, or non-finite.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void tracksEvaluateReprojSq(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> pose_q,
    StructuredBuffer<float4> pose_t,
    StructuredBuffer<CameraIntrinsics> cam_intrinsics,
    StructuredBuffer<float4> pt_positions,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float2> obs_target_px,
    StructuredBuffer<uint> track_active,
    RWStructuredBuffer<float> out_err_sq,
    uniform uint num_observations,
    uniform uint filter_by_track_active,
    uniform float depth_floor)
{
    uint k = linearThreadIndex256(dtid);
    if (k >= num_observations)
        return;

    uint4 meta = obs_meta[k];
    float4 pt4 = pt_positions[meta.y];
    if (pt4.w <= 0.5f || (filter_by_track_active != 0u && track_active[meta.y] == 0u))
    {
        out_err_sq[k] = -1.0f;
        return;
    }

    float3x3 R_i = quatToMat3x3(pose_q[meta.x]);
    float3 p_cam = mul(R_i, pt4.xyz) + pose_t[meta.x].xyz;
    if (any(isnan(p_cam)) || any(isinf(p_cam)) || p_cam.z <= depth_floor)
    {
        out_err_sq[k] = -1.0f;
        return;
    }

    float inv_z = 1.0f / p_cam.z;
    float u = p_cam.x * inv_z;
    float v = p_cam.y * inv_z;

    CameraIntrinsics intr = cam_intrinsics[meta.z];
    uint model_id = meta.w;
    bool shared_f = (model_id == BA_CAMERA_SIMPLE_PINHOLE)
                 || (model_id == BA_CAMERA_SIMPLE_RADIAL)
                 || (model_id == BA_CAMERA_RADIAL);
    float fx = intr.f_k.x;
    float fy = shared_f ? intr.f_k.x : intr.f_k.y;
    float k1 = (model_id >= BA_CAMERA_SIMPLE_RADIAL) ? intr.f_k.z : 0.0f;
    float k2 = (model_id >= BA_CAMERA_RADIAL) ? intr.f_k.w : 0.0f;
    float p1 = (model_id == BA_CAMERA_OPENCV) ? intr.p_c.x : 0.0f;
    float p2 = (model_id == BA_CAMERA_OPENCV) ? intr.p_c.y : 0.0f;

    float r2 = u * u + v * v;
    float r4 = r2 * r2;
    float radial = 1.0f + k1 * r2 + k2 * r4;
    float uv2 = 2.0f * u * v;
    float u_d = u * radial + p1 * uv2 + p2 * (r2 + 2.0f * u * u);
    float v_d = v * radial + p1 * (r2 + 2.0f * v * v) + p2 * uv2;

    float2 pred_px = float2(fx * u_d + intr.p_c.z, fy * v_d + intr.p_c.w);
    float2 diff = pred_px - obs_target_px[k];
    if (any(isnan(diff)) || any(isinf(diff)))
    {
        out_err_sq[k] = -1.0f;
        return;
    }
    out_err_sq[k] = dot(diff, diff);
}

// Update per-observation Cauchy weights from squared pixel reprojection errors.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void tracksUpdateCauchyWeights(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_world_rays,
    StructuredBuffer<float> err_sq_in,
    StructuredBuffer<uint> track_active,
    RWStructuredBuffer<float> obs_weights,
    uniform uint num_observations,
    uniform float inv_max_err_sq)
{
    uint k = linearThreadIndex256(dtid);
    if (k >= num_observations)
        return;

    uint pt_idx = obs_meta[k].y;
    if (track_active[pt_idx] == 0u)
        return;

    float err_sq = err_sq_in[k];
    bool ok = (obs_world_rays[k].w > 0.5f) && (err_sq >= 0.0f) && !isnan(err_sq) && !isinf(err_sq);
    obs_weights[k] = ok ? (1.0f / (1.0f + err_sq * inv_max_err_sq)) : 0.0f;
}

// Triangulate candidate tracks via weighted L2 ray midpoint over pool CSR offsets.
[shader("compute")]
[numthreads(GP_GROUP_SIZE, 1, 1)]
void tracksTriangulateMidpoint(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pt_offsets,
    StructuredBuffer<uint4> obs_meta,
    StructuredBuffer<float4> obs_world_rays,
    StructuredBuffer<float4> cam_centers,
    StructuredBuffer<float> obs_weights,
    StructuredBuffer<uint> track_active,
    RWStructuredBuffer<float4> out_points,
    uniform uint num_tracks,
    uniform float min_eig,
    uniform float min_chord_dot)
{
    uint t = linearThreadIndex256(dtid);
    if (t >= num_tracks || track_active[t] == 0u)
        return;

    uint start = pt_offsets[t];
    uint end = pt_offsets[t + 1u];

    NeumaierSym3x3 acc_A;
    acc_A.init();
    NeumaierVec3 acc_b;
    acc_b.init();

    for (uint k = start; k < end; ++k)
    {
        float4 ray = obs_world_rays[k];
        float w = obs_weights[k];
        if (ray.w <= 0.5f || w <= 1e-4f)
            continue;

        float3 d = ray.xyz;
        Sym3x3 P;
        P.diag_m01 = float4(w * (1.0f - d * d), -w * d.x * d.y);
        P.off_pad = float4(-w * d.x * d.z, -w * d.y * d.z, 0.0f, 0.0f);

        float3 c = cam_centers[obs_meta[k].x].xyz;
        acc_A.add(P);
        acc_b.add(sym3x3MulVec(P, c));
    }

    Sym3x3 A = acc_A.result();
    if (sym3x3MinEigenvalue(A) <= min_eig)
    {
        out_points[t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 X;
    if (!solveSym3x3Exact(A, acc_b.result(), X))
    {
        out_points[t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    uint num_positive = 0u;
    for (uint k = start; k < end; ++k)
    {
        float4 ray = obs_world_rays[k];
        float w = obs_weights[k];
        if (ray.w <= 0.5f || w <= 1e-4f)
            continue;
        float3 c = cam_centers[obs_meta[k].x].xyz;
        if (dot(X - c, ray.xyz) > min_chord_dot)
            ++num_positive;
    }

    if (num_positive >= 2u)
        out_points[t] = float4(X, 1.0f);
    else
        out_points[t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
