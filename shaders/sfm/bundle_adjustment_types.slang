// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Data structures, COLMAP single-camera projections, SE(3) manifold updates,
// Neumaier 6D accumulators, and rescaled 6x6 LDL^T inversion for Bundle Adjustment (M2).

#ifndef TRAINER_SFM_BUNDLE_ADJUSTMENT_TYPES_SLANG
#define TRAINER_SFM_BUNDLE_ADJUSTMENT_TYPES_SLANG

#include "sfm/global_positioning_types.slang"

// COLMAP single-camera model IDs.
static const uint BA_CAMERA_SIMPLE_PINHOLE = 0u;
static const uint BA_CAMERA_PINHOLE = 1u;
static const uint BA_CAMERA_SIMPLE_RADIAL = 2u;
static const uint BA_CAMERA_RADIAL = 3u;
static const uint BA_CAMERA_OPENCV = 4u;

static const float BA_LDL_PIVOT_REL_FLOOR = 1e-6f;
static const float BA_MIN_NORM_FOCAL = 1e-3f;
static const float BA_MAX_NORM_FOCAL = 1e3f;
static const float BA_MAX_RADIAL_DISTORTION = 5.0f;
static const float BA_MAX_TANGENTIAL_DISTORTION = 1.0f;
static const float BA_BEHIND_CAM_SLOPE_FACTOR = 40.0f;
// Limit extreme outlier residuals before forming float32 normal equations.
// The large coordinate limit keeps distortion polynomials representable.
static const float BA_MAX_PROJECTION_COORD = 1e5f;
static const float BA_MAX_REPROJECTION_RESIDUAL = 64.0f;

uint activeDofForCameraModel(uint model_id)
{
    if (model_id == BA_CAMERA_SIMPLE_PINHOLE)
        return 1u;
    if (model_id == BA_CAMERA_PINHOLE || model_id == BA_CAMERA_SIMPLE_RADIAL)
        return 2u;
    if (model_id == BA_CAMERA_RADIAL)
        return 3u;
    return 6u;
}

// 6D vector packed into two 16-byte float4 values (32 bytes):
// lo = (v0, v1, v2, v3), hi = (v4, v5, 0, 0).
struct Vec6
{
    float4 lo;
    float4 hi;
};

// Symmetric 6x6 matrix (21 upper-triangular entries packed into six float4s = 96 bytes):
// r0 = (m00, m11, m22, m33) -- diagonal[0..3]
// r1 = (m44, m55, m01, m02) -- diagonal[4..5], m01, m02
// r2 = (m03, m04, m05, m12)
// r3 = (m13, m14, m15, m23)
// r4 = (m24, m25, m34, m35)
// r5 = (m45, 0.0, 0.0, 0.0)
struct Sym6x6
{
    float4 r0;
    float4 r1;
    float4 r2;
    float4 r3;
    float4 r4;
    float4 r5;
};

// Dense 6x6 matrix packed row-major into nine float4s (36 floats = 144 bytes).
struct Mat6x6
{
    float4 b0;
    float4 b1;
    float4 b2;
    float4 b3;
    float4 b4;
    float4 b5;
    float4 b6;
    float4 b7;
    float4 b8;
};

// 3x6 Jacobian matrix stored as three 6D rows (six float4s = 96 bytes).
struct Mat3x6
{
    float4 r0_lo;
    float4 r0_hi;
    float4 r1_lo;
    float4 r1_hi;
    float4 r2_lo;
    float4 r2_hi;
};

// 2x6 intrinsics Jacobian matrix stored as two 6D rows (four float4s = 64 bytes; row 2 is 0).
struct Mat2x6
{
    float4 r0_lo;
    float4 r0_hi;
    float4 r1_lo;
    float4 r1_hi;
};

// 3x3 point Jacobian matrix stored as three float4 rows (.xyz used, 48 bytes).
struct Mat3x3
{
    float4 r0;
    float4 r1;
    float4 r2;
};

// Canonicalized normalized camera intrinsics (32 bytes):
// f_k  = (f0, f1, k1, k2) where f0, f1 are normalized by 1 / f_ref
// p_c  = (p1, p2, cx, cy) where cx, cy are fixed and normalized by 1 / f_ref
struct CameraIntrinsics
{
    float4 f_k;
    float4 p_c;
};

struct BundleAdjustParams
{
    float4 anchor_q;
    float4 anchor_t;
    uint num_views;
    uint num_intrinsics;
    uint num_points;
    uint num_observations;
    uint anchor_view;
    uint optimize_intrinsics;
    uint use_depths;
    uint num_cam_blocks;
    float huber_delta_norm;
    float lambda_val;
    float anchor_weight;
    float diag_floor;
    float depth_weight_norm;
    float min_depth_norm;
    float pad0;
    float pad1;
};

// Overflow-safe Euclidean norm in float32.
float safeLength2(float2 v)
{
    float m = max(abs(v.x), abs(v.y));
    if (m <= 0.0f)
        return 0.0f;
    float2 s = v / m;
    return m * sqrt(dot(s, s));
}

float safeLength3(float3 v)
{
    float m = max(max(abs(v.x), abs(v.y)), abs(v.z));
    if (m <= 0.0f)
        return 0.0f;
    float3 s = v / m;
    return m * sqrt(dot(s, s));
}

Vec6 zeroVec6()
{
    Vec6 v;
    v.lo = float4(0.0f);
    v.hi = float4(0.0f);
    return v;
}

Vec6 packVec6(float a[6])
{
    Vec6 v;
    v.lo = float4(a[0], a[1], a[2], a[3]);
    v.hi = float4(a[4], a[5], 0.0f, 0.0f);
    return v;
}

void unpackVec6(Vec6 v, out float a[6])
{
    a[0] = v.lo.x;
    a[1] = v.lo.y;
    a[2] = v.lo.z;
    a[3] = v.lo.w;
    a[4] = v.hi.x;
    a[5] = v.hi.y;
}

Vec6 addVec6(Vec6 a, Vec6 b)
{
    Vec6 out_v;
    out_v.lo = a.lo + b.lo;
    out_v.hi = float4(a.hi.xy + b.hi.xy, 0.0f, 0.0f);
    return out_v;
}

Vec6 subVec6(Vec6 a, Vec6 b)
{
    Vec6 out_v;
    out_v.lo = a.lo - b.lo;
    out_v.hi = float4(a.hi.xy - b.hi.xy, 0.0f, 0.0f);
    return out_v;
}

Vec6 scaleVec6(float s, Vec6 v)
{
    Vec6 out_v;
    out_v.lo = s * v.lo;
    out_v.hi = float4(s * v.hi.xy, 0.0f, 0.0f);
    return out_v;
}

float dotVec6(Vec6 a, Vec6 b)
{
    return dot(a.lo, b.lo) + dot(a.hi.xy, b.hi.xy);
}

Sym6x6 zeroSym6x6()
{
    Sym6x6 M;
    M.r0 = float4(0.0f);
    M.r1 = float4(0.0f);
    M.r2 = float4(0.0f);
    M.r3 = float4(0.0f);
    M.r4 = float4(0.0f);
    M.r5 = float4(0.0f);
    return M;
}

Mat6x6 zeroMat6x6()
{
    Mat6x6 M;
    M.b0 = float4(0.0f);
    M.b1 = float4(0.0f);
    M.b2 = float4(0.0f);
    M.b3 = float4(0.0f);
    M.b4 = float4(0.0f);
    M.b5 = float4(0.0f);
    M.b6 = float4(0.0f);
    M.b7 = float4(0.0f);
    M.b8 = float4(0.0f);
    return M;
}

void unpackSym6x6(Sym6x6 S, out float m[6][6])
{
    m[0][0] = S.r0.x; m[1][1] = S.r0.y; m[2][2] = S.r0.z; m[3][3] = S.r0.w;
    m[4][4] = S.r1.x; m[5][5] = S.r1.y;

    m[0][1] = S.r1.z; m[1][0] = S.r1.z;
    m[0][2] = S.r1.w; m[2][0] = S.r1.w;
    m[0][3] = S.r2.x; m[3][0] = S.r2.x;
    m[0][4] = S.r2.y; m[4][0] = S.r2.y;
    m[0][5] = S.r2.z; m[5][0] = S.r2.z;
    m[1][2] = S.r2.w; m[2][1] = S.r2.w;

    m[1][3] = S.r3.x; m[3][1] = S.r3.x;
    m[1][4] = S.r3.y; m[4][1] = S.r3.y;
    m[1][5] = S.r3.z; m[5][1] = S.r3.z;
    m[2][3] = S.r3.w; m[3][2] = S.r3.w;

    m[2][4] = S.r4.x; m[4][2] = S.r4.x;
    m[2][5] = S.r4.y; m[5][2] = S.r4.y;
    m[3][4] = S.r4.z; m[4][3] = S.r4.z;
    m[3][5] = S.r4.w; m[5][3] = S.r4.w;

    m[4][5] = S.r5.x; m[5][4] = S.r5.x;
}

Sym6x6 packSym6x6(float m[6][6])
{
    Sym6x6 S;
    S.r0 = float4(m[0][0], m[1][1], m[2][2], m[3][3]);
    S.r1 = float4(m[4][4], m[5][5], m[0][1], m[0][2]);
    S.r2 = float4(m[0][3], m[0][4], m[0][5], m[1][2]);
    S.r3 = float4(m[1][3], m[1][4], m[1][5], m[2][3]);
    S.r4 = float4(m[2][4], m[2][5], m[3][4], m[3][5]);
    S.r5 = float4(m[4][5], 0.0f, 0.0f, 0.0f);
    return S;
}

Sym6x6 dampSym6x6Active(Sym6x6 S, float lambda_val, float diag_floor, uint active_dof)
{
    float m[6][6];
    unpackSym6x6(S, m);
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        if (i < active_dof)
        {
            float d = m[i][i];
            m[i][i] = d + lambda_val * max(d, diag_floor);
        }
        else
        {
            [unroll]
            for (uint j = 0u; j < 6u; ++j)
            {
                m[i][j] = 0.0f;
                m[j][i] = 0.0f;
            }
        }
    }
    return packSym6x6(m);
}

Sym6x6 dampSym6x6(Sym6x6 S, float lambda_val, float diag_floor)
{
    return dampSym6x6Active(S, lambda_val, diag_floor, 6u);
}

Sym6x6 subSym6x6Active(Sym6x6 A, Sym6x6 B, uint active_dof)
{
    float ma[6][6];
    float mb[6][6];
    unpackSym6x6(A, ma);
    unpackSym6x6(B, mb);
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            ma[i][j] = (i < active_dof && j < active_dof) ? (ma[i][j] - mb[i][j]) : 0.0f;
    }
    return packSym6x6(ma);
}

Vec6 sym6x6MulVec(Sym6x6 S, Vec6 v)
{
    float m[6][6];
    float x[6];
    float y[6];
    unpackSym6x6(S, m);
    unpackVec6(v, x);
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        float acc = 0.0f;
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            acc += m[i][j] * x[j];
        y[i] = acc;
    }
    return packVec6(y);
}

// Rescaled SPD-preserving 6x6 truncated LDL^T symmetric matrix inverse with active-DOF masking.
// Inactive or ill-conditioned pivots receive inv_D[j] = 0.0 so unused camera parameters
// never produce spurious step directions and 0 <= M_trunc^+ <= M^+ holds in Loewner order.
Sym6x6 invertSym6x6Active(Sym6x6 S, uint active_dof)
{
    float m[6][6];
    unpackSym6x6(S, m);

    float scale = 0.0f;
    [unroll]
    for (uint d = 0u; d < 6u; ++d)
    {
        if (d < active_dof)
            scale = max(scale, abs(m[d][d]));
    }
    if (scale <= GP_SCALE_FLOOR || isnan(scale) || isinf(scale))
        return zeroSym6x6();

    float inv_s = 1.0f / scale;
    float a[6][6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            a[i][j] = (i < active_dof && j < active_dof) ? (m[i][j] * inv_s) : 0.0f;
    }

    float L[6][6];
    float D[6];
    float inv_D[6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        D[i] = 0.0f;
        inv_D[i] = 0.0f;
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            L[i][j] = (i == j) ? 1.0f : 0.0f;
    }

    [unroll]
    for (uint j = 0u; j < 6u; ++j)
    {
        if (j >= active_dof)
        {
            D[j] = 0.0f;
            inv_D[j] = 0.0f;
            for (uint i = j + 1u; i < 6u; ++i)
                L[i][j] = 0.0f;
        }
        else
        {
            float dj = a[j][j];
            for (uint k = 0u; k < j; ++k)
                dj -= L[j][k] * L[j][k] * D[k];

            bool bad_pivot = (dj <= BA_LDL_PIVOT_REL_FLOOR) || isnan(dj) || isinf(dj);
            if (bad_pivot)
            {
                D[j] = 0.0f;
                inv_D[j] = 0.0f;
                for (uint i = j + 1u; i < 6u; ++i)
                    L[i][j] = 0.0f;
            }
            else
            {
                D[j] = dj;
                float inv_dj = 1.0f / dj;
                inv_D[j] = inv_dj;
                for (uint i = j + 1u; i < 6u; ++i)
                {
                    if (i < active_dof)
                    {
                        float s = a[i][j];
                        for (uint k = 0u; k < j; ++k)
                            s -= L[i][k] * L[j][k] * D[k];
                        L[i][j] = s * inv_dj;
                    }
                    else
                    {
                        L[i][j] = 0.0f;
                    }
                }
            }
        }
    }

    // Z = L^-1 (unit lower-triangular).
    float Z[6][6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            Z[i][j] = (i == j) ? 1.0f : 0.0f;
    }

    [unroll]
    for (uint j = 0u; j < 6u; ++j)
    {
        for (uint i = j + 1u; i < 6u; ++i)
        {
            float s = 0.0f;
            for (uint k = j; k < i; ++k)
                s -= L[i][k] * Z[k][j];
            Z[i][j] = s;
        }
    }

    float inv_m[6][6];
    [unroll]
    for (uint r = 0u; r < 6u; ++r)
    {
        for (uint c = r; c < 6u; ++c)
        {
            float acc = 0.0f;
            for (uint k = c; k < 6u; ++k)
                acc += Z[k][r] * Z[k][c] * inv_D[k];
            float val = (r < active_dof && c < active_dof) ? (acc * inv_s) : 0.0f;
            inv_m[r][c] = val;
            inv_m[c][r] = val;
        }
    }
    return packSym6x6(inv_m);
}

Sym6x6 invertSym6x6(Sym6x6 S)
{
    return invertSym6x6Active(S, 6u);
}

Sym6x6 invertSym6x6ActiveChecked(Sym6x6 S, uint active_dof, float ref_scale, out bool ok)
{
    ok = false;
    if (active_dof == 0u || isnan(ref_scale) || isinf(ref_scale))
        return zeroSym6x6();

    float m[6][6];
    unpackSym6x6(S, m);

    float scale = 0.0f;
    [unroll]
    for (uint d = 0u; d < 6u; ++d)
    {
        if (d < active_dof)
        {
            float md = m[d][d];
            if (md <= 0.0f || isnan(md) || isinf(md))
                return zeroSym6x6();
            scale = max(scale, md);
        }
    }
    if (scale <= max(GP_SCALE_FLOOR, 1e-5f * ref_scale) || isnan(scale) || isinf(scale))
        return zeroSym6x6();

    float inv_s = 1.0f / scale;
    float a[6][6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            a[i][j] = (i < active_dof && j < active_dof) ? (m[i][j] * inv_s) : 0.0f;
    }

    float L[6][6];
    float D[6];
    float inv_D[6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        D[i] = 0.0f;
        inv_D[i] = 0.0f;
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            L[i][j] = (i == j) ? 1.0f : 0.0f;
    }

    [unroll]
    for (uint j = 0u; j < 6u; ++j)
    {
        if (j >= active_dof)
            continue;
        float dj = a[j][j];
        for (uint k = 0u; k < j; ++k)
            dj -= L[j][k] * L[j][k] * D[k];

        if (dj <= BA_LDL_PIVOT_REL_FLOOR || isnan(dj) || isinf(dj))
            return zeroSym6x6();

        D[j] = dj;
        float inv_dj = 1.0f / dj;
        inv_D[j] = inv_dj;
        for (uint i = j + 1u; i < 6u; ++i)
        {
            if (i < active_dof)
            {
                float s = a[i][j];
                for (uint k = 0u; k < j; ++k)
                    s -= L[i][k] * L[j][k] * D[k];
                L[i][j] = s * inv_dj;
            }
        }
    }

    float Z[6][6];
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            Z[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    [unroll]
    for (uint j = 0u; j < 6u; ++j)
    {
        for (uint i = j + 1u; i < 6u; ++i)
        {
            float s = 0.0f;
            for (uint k = j; k < i; ++k)
                s -= L[i][k] * Z[k][j];
            Z[i][j] = s;
        }
    }

    float inv_m[6][6];
    [unroll]
    for (uint r = 0u; r < 6u; ++r)
    {
        for (uint c = r; c < 6u; ++c)
        {
            float acc = 0.0f;
            for (uint k = c; k < 6u; ++k)
                acc += Z[k][r] * Z[k][c] * inv_D[k];
            float val = (r < active_dof && c < active_dof) ? (acc * inv_s) : 0.0f;
            if (isnan(val) || isinf(val))
                return zeroSym6x6();
            inv_m[r][c] = val;
            inv_m[c][r] = val;
        }
    }
    ok = true;
    return packSym6x6(inv_m);
}

Sym6x6 computeCtUinvC(Mat6x6 C, Sym6x6 U_inv)
{
    float c[6][6];
    float u[6][6];
    float v[6][6];
    unpackMat6x6(C, c);
    unpackSym6x6(U_inv, u);

    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
        {
            float acc = 0.0f;
            [unroll]
            for (uint k = 0u; k < 6u; ++k)
                acc += u[i][k] * c[k][j];
            v[i][j] = acc;
        }
    }

    float out_m[6][6];
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        for (uint b = a; b < 6u; ++b)
        {
            float acc = 0.0f;
            [unroll]
            for (uint i = 0u; i < 6u; ++i)
                acc += c[i][a] * v[i][b];
            out_m[a][b] = acc;
            out_m[b][a] = acc;
        }
    }
    return packSym6x6(out_m);
}

Mat6x6 packMat6x6(float m[6][6])
{
    Mat6x6 M;
    M.b0 = float4(m[0][0], m[0][1], m[0][2], m[0][3]);
    M.b1 = float4(m[0][4], m[0][5], m[1][0], m[1][1]);
    M.b2 = float4(m[1][2], m[1][3], m[1][4], m[1][5]);
    M.b3 = float4(m[2][0], m[2][1], m[2][2], m[2][3]);
    M.b4 = float4(m[2][4], m[2][5], m[3][0], m[3][1]);
    M.b5 = float4(m[3][2], m[3][3], m[3][4], m[3][5]);
    M.b6 = float4(m[4][0], m[4][1], m[4][2], m[4][3]);
    M.b7 = float4(m[4][4], m[4][5], m[5][0], m[5][1]);
    M.b8 = float4(m[5][2], m[5][3], m[5][4], m[5][5]);
    return M;
}

void unpackMat6x6(Mat6x6 M, out float m[6][6])
{
    m[0][0] = M.b0.x; m[0][1] = M.b0.y; m[0][2] = M.b0.z; m[0][3] = M.b0.w;
    m[0][4] = M.b1.x; m[0][5] = M.b1.y; m[1][0] = M.b1.z; m[1][1] = M.b1.w;
    m[1][2] = M.b2.x; m[1][3] = M.b2.y; m[1][4] = M.b2.z; m[1][5] = M.b2.w;
    m[2][0] = M.b3.x; m[2][1] = M.b3.y; m[2][2] = M.b3.z; m[2][3] = M.b3.w;
    m[2][4] = M.b4.x; m[2][5] = M.b4.y; m[3][0] = M.b4.z; m[3][1] = M.b4.w;
    m[3][2] = M.b5.x; m[3][3] = M.b5.y; m[3][4] = M.b5.z; m[3][5] = M.b5.w;
    m[4][0] = M.b6.x; m[4][1] = M.b6.y; m[4][2] = M.b6.z; m[4][3] = M.b6.w;
    m[4][4] = M.b7.x; m[4][5] = M.b7.y; m[5][0] = M.b7.z; m[5][1] = M.b7.w;
    m[5][2] = M.b8.x; m[5][3] = M.b8.y; m[5][4] = M.b8.z; m[5][5] = M.b8.w;
}

Vec6 mat6x6MulVec(Mat6x6 M, Vec6 v)
{
    float m[6][6];
    float x[6];
    float y[6];
    unpackMat6x6(M, m);
    unpackVec6(v, x);
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        float acc = 0.0f;
        [unroll]
        for (uint j = 0u; j < 6u; ++j)
            acc += m[i][j] * x[j];
        y[i] = acc;
    }
    return packVec6(y);
}

Vec6 mat6x6TransMulVec(Mat6x6 M, Vec6 v)
{
    float m[6][6];
    float x[6];
    float y[6];
    unpackMat6x6(M, m);
    unpackVec6(v, x);
    [unroll]
    for (uint j = 0u; j < 6u; ++j)
    {
        float acc = 0.0f;
        [unroll]
        for (uint i = 0u; i < 6u; ++i)
            acc += m[i][j] * x[i];
        y[j] = acc;
    }
    return packVec6(y);
}

float3 mat3x6MulVec(Mat3x6 J, Vec6 v)
{
    return float3(
        dot(J.r0_lo, v.lo) + dot(J.r0_hi.xy, v.hi.xy),
        dot(J.r1_lo, v.lo) + dot(J.r1_hi.xy, v.hi.xy),
        dot(J.r2_lo, v.lo) + dot(J.r2_hi.xy, v.hi.xy)
    );
}

Vec6 mat3x6TransMulVec(Mat3x6 J, float3 r)
{
    Vec6 out_v;
    out_v.lo = r.x * J.r0_lo + r.y * J.r1_lo + r.z * J.r2_lo;
    out_v.hi = float4(r.x * J.r0_hi.xy + r.y * J.r1_hi.xy + r.z * J.r2_hi.xy, 0.0f, 0.0f);
    return out_v;
}

float3 mat2x6MulVec3(Mat2x6 J, Vec6 v)
{
    return float3(
        dot(J.r0_lo, v.lo) + dot(J.r0_hi.xy, v.hi.xy),
        dot(J.r1_lo, v.lo) + dot(J.r1_hi.xy, v.hi.xy),
        0.0f
    );
}

Vec6 mat2x6TransMulVec2(Mat2x6 J, float2 r)
{
    Vec6 out_v;
    out_v.lo = r.x * J.r0_lo + r.y * J.r1_lo;
    out_v.hi = float4(r.x * J.r0_hi.xy + r.y * J.r1_hi.xy, 0.0f, 0.0f);
    return out_v;
}

float3 mat3x3MulVec(Mat3x3 J, float3 v)
{
    return float3(dot(J.r0.xyz, v), dot(J.r1.xyz, v), dot(J.r2.xyz, v));
}

float3 mat3x3TransMulVec(Mat3x3 J, float3 r)
{
    return r.x * J.r0.xyz + r.y * J.r1.xyz + r.z * J.r2.xyz;
}

Sym3x3 outerMat3x3Weighted(float w_2d, float w_z, Mat3x3 J)
{
    float3 r0 = J.r0.xyz;
    float3 r1 = J.r1.xyz;
    float3 r2 = J.r2.xyz;
    float3 diag = w_2d * (r0 * r0 + r1 * r1) + w_z * (r2 * r2);
    float m01 = w_2d * (r0.x * r0.y + r1.x * r1.y) + w_z * (r2.x * r2.y);
    float m02 = w_2d * (r0.x * r0.z + r1.x * r1.z) + w_z * (r2.x * r2.z);
    float m12 = w_2d * (r0.y * r0.z + r1.y * r1.z) + w_z * (r2.y * r2.z);
    Sym3x3 S;
    S.diag_m01 = float4(diag, m01);
    S.off_pad = float4(m02, m12, 0.0f, 0.0f);
    return S;
}

Sym3x3 outerMat3x3(float w, Mat3x3 J)
{
    return outerMat3x3Weighted(w, w, J);
}

Sym6x6 outerMat3x6Weighted(float w_2d, float w_z, Mat3x6 J)
{
    float r0[6] = { J.r0_lo.x, J.r0_lo.y, J.r0_lo.z, J.r0_lo.w, J.r0_hi.x, J.r0_hi.y };
    float r1[6] = { J.r1_lo.x, J.r1_lo.y, J.r1_lo.z, J.r1_lo.w, J.r1_hi.x, J.r1_hi.y };
    float r2[6] = { J.r2_lo.x, J.r2_lo.y, J.r2_lo.z, J.r2_lo.w, J.r2_hi.x, J.r2_hi.y };
    float m[6][6];
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        for (uint b = a; b < 6u; ++b)
        {
            float v = w_2d * (r0[a] * r0[b] + r1[a] * r1[b]) + w_z * (r2[a] * r2[b]);
            m[a][b] = v;
            m[b][a] = v;
        }
    }
    return packSym6x6(m);
}

Sym6x6 outerMat3x6(float w, Mat3x6 J)
{
    return outerMat3x6Weighted(w, w, J);
}

Sym6x6 outerMat2x6(float w, Mat2x6 J)
{
    float r0[6] = { J.r0_lo.x, J.r0_lo.y, J.r0_lo.z, J.r0_lo.w, J.r0_hi.x, J.r0_hi.y };
    float r1[6] = { J.r1_lo.x, J.r1_lo.y, J.r1_lo.z, J.r1_lo.w, J.r1_hi.x, J.r1_hi.y };
    float m[6][6];
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        for (uint b = a; b < 6u; ++b)
        {
            float v = w * (r0[a] * r0[b] + r1[a] * r1[b]);
            m[a][b] = v;
            m[b][a] = v;
        }
    }
    return packSym6x6(m);
}

Mat6x6 crossMat3x6Mat2x6(float w, Mat3x6 Jp, Mat2x6 Ji)
{
    float p0[6] = { Jp.r0_lo.x, Jp.r0_lo.y, Jp.r0_lo.z, Jp.r0_lo.w, Jp.r0_hi.x, Jp.r0_hi.y };
    float p1[6] = { Jp.r1_lo.x, Jp.r1_lo.y, Jp.r1_lo.z, Jp.r1_lo.w, Jp.r1_hi.x, Jp.r1_hi.y };
    float i0[6] = { Ji.r0_lo.x, Ji.r0_lo.y, Ji.r0_lo.z, Ji.r0_lo.w, Ji.r0_hi.x, Ji.r0_hi.y };
    float i1[6] = { Ji.r1_lo.x, Ji.r1_lo.y, Ji.r1_lo.z, Ji.r1_lo.w, Ji.r1_hi.x, Ji.r1_hi.y };
    float m[6][6];
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        [unroll]
        for (uint b = 0u; b < 6u; ++b)
            m[a][b] = w * (p0[a] * i0[b] + p1[a] * i1[b]);
    }
    return packMat6x6(m);
}

struct NeumaierVec6
{
    NeumaierVec3 lo3;
    NeumaierVec3 hi3;

    [mutating]
    void init()
    {
        lo3.init();
        hi3.init();
    }

    [mutating]
    void add(Vec6 v)
    {
        lo3.add(v.lo.xyz);
        hi3.add(float3(v.lo.w, v.hi.x, v.hi.y));
    }

    Vec6 result()
    {
        float3 a = lo3.result();
        float3 b = hi3.result();
        Vec6 out_v;
        out_v.lo = float4(a, b.x);
        out_v.hi = float4(b.y, b.z, 0.0f, 0.0f);
        return out_v;
    }
};

struct NeumaierSym6x6
{
    NeumaierVec3 c0;
    NeumaierVec3 c1;
    NeumaierVec3 c2;
    NeumaierVec3 c3;
    NeumaierVec3 c4;
    NeumaierVec3 c5;
    NeumaierVec3 c6;

    [mutating]
    void init()
    {
        c0.init(); c1.init(); c2.init(); c3.init(); c4.init(); c5.init(); c6.init();
    }

    [mutating]
    void add(Sym6x6 S)
    {
        c0.add(S.r0.xyz);
        c1.add(float3(S.r0.w, S.r1.x, S.r1.y));
        c2.add(float3(S.r1.z, S.r1.w, S.r2.x));
        c3.add(S.r2.yzw);
        c4.add(S.r3.xyz);
        c5.add(float3(S.r3.w, S.r4.x, S.r4.y));
        c6.add(float3(S.r4.z, S.r4.w, S.r5.x));
    }

    Sym6x6 result()
    {
        float3 v0 = c0.result();
        float3 v1 = c1.result();
        float3 v2 = c2.result();
        float3 v3 = c3.result();
        float3 v4 = c4.result();
        float3 v5 = c5.result();
        float3 v6 = c6.result();
        Sym6x6 S;
        S.r0 = float4(v0, v1.x);
        S.r1 = float4(v1.y, v1.z, v2.x, v2.y);
        S.r2 = float4(v2.z, v3);
        S.r3 = float4(v4, v5.x);
        S.r4 = float4(v5.y, v5.z, v6.x, v6.y);
        S.r5 = float4(v6.z, 0.0f, 0.0f, 0.0f);
        return S;
    }
};

// Quaternion (w, x, y, z) and SE(3) left-tangent helpers.
float3x3 quatToMat3x3(float4 q)
{
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return float3x3(
        1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz),        2.0f * (xz + wy),
        2.0f * (xy + wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx),
        2.0f * (xz - wy),        2.0f * (yz + wx),        1.0f - 2.0f * (xx + yy)
    );
}

float4 quatConj(float4 q)
{
    return float4(q.x, -q.yzw);
}

float4 quatMul(float4 a, float4 b)
{
    return float4(
        a.x * b.x - dot(a.yzw, b.yzw),
        a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw)
    );
}

void se3ExpLeftUpdate(
    float4 q,
    float3 t,
    float3 drho,
    float3 dtheta,
    out float4 q_new,
    out float3 t_new)
{
    float theta_sq = dot(dtheta, dtheta);
    float theta = sqrt(theta_sq);

    float half_sinc;
    float c_half;
    float a_coeff;
    float b_coeff;

    if (theta < 1e-2f)
    {
        float theta_4 = theta_sq * theta_sq;
        half_sinc = 0.5f - theta_sq * (1.0f / 48.0f) + theta_4 * (1.0f / 3840.0f);
        c_half = cos(0.5f * theta);
        a_coeff = 0.5f - theta_sq * (1.0f / 24.0f) + theta_4 * (1.0f / 720.0f);
        b_coeff = (1.0f / 6.0f) - theta_sq * (1.0f / 120.0f) + theta_4 * (1.0f / 5040.0f);
    }
    else
    {
        float half_theta = 0.5f * theta;
        float s_half = sin(half_theta);
        half_sinc = s_half / theta;
        c_half = cos(half_theta);
        float inv_theta_sq = 1.0f / theta_sq;
        // Use 1 - cos(theta) = 2 * sin^2(theta / 2) to eliminate small-angle cancellation.
        a_coeff = (2.0f * s_half * s_half) * inv_theta_sq;
        b_coeff = (theta - sin(theta)) * (inv_theta_sq / theta);
    }

    float4 dq = normalize(float4(c_half, dtheta * half_sinc));
    q_new = normalize(quatMul(dq, q));
    if (q_new.x < 0.0f)
        q_new = -q_new;

    float3x3 dR = quatToMat3x3(dq);
    float3 w_cross_rho = cross(dtheta, drho);
    float3 j_left_drho = drho + a_coeff * w_cross_rho + b_coeff * cross(dtheta, w_cross_rho);
    t_new = mul(dR, t) + j_left_drho;
}

// 6-DoF SE(3) gauge anchor residual r_a (without sqrt(w_a)) and exact Jacobian J_a = dr_a / dxi.
void evaluateAnchorPosePrior(
    float4 q,
    float3 t,
    float4 q0,
    float3 t0,
    out Vec6 r_a,
    out float j_a[6][6])
{
    float4 dq = quatMul(q, quatConj(q0));
    if (dq.x < 0.0f)
        dq = -dq;

    float3x3 dR = quatToMat3x3(dq);
    float3 e_rho = t - mul(dR, t0);
    float3 e_rot = 2.0f * dq.yzw;

    float ra_arr[6] = { e_rho.x, e_rho.y, e_rho.z, e_rot.x, e_rot.y, e_rot.z };
    r_a = packVec6(ra_arr);

    [unroll]
    for (uint r = 0u; r < 6u; ++r)
    {
        [unroll]
        for (uint c = 0u; c < 6u; ++c)
            j_a[r][c] = 0.0f;
    }

    // de_rho / ddrho = I_3, de_rho / ddtheta = -[e_rho]_x
    j_a[0][0] = 1.0f;  j_a[1][1] = 1.0f;  j_a[2][2] = 1.0f;
    j_a[0][4] = e_rho.z;  j_a[0][5] = -e_rho.y;
    j_a[1][3] = -e_rho.z; j_a[1][5] = e_rho.x;
    j_a[2][3] = e_rho.y;  j_a[2][4] = -e_rho.x;

    // d(2 * dq.xyz) / ddtheta = dq.w * I_3 - [dq.xyz]_x
    float w0 = dq.x;
    float3 v0 = dq.yzw;
    j_a[3][3] = w0;    j_a[3][4] = v0.z;  j_a[3][5] = -v0.y;
    j_a[4][3] = -v0.z; j_a[4][4] = w0;    j_a[4][5] = v0.x;
    j_a[5][3] = v0.y;  j_a[5][4] = -v0.x; j_a[5][5] = w0;
}

// Apply active intrinsics delta step d_intr to CameraIntrinsics according to COLMAP model_id,
// clamping normalized focal lengths to [min_focal, BA_MAX_NORM_FOCAL] and distortion magnitudes
// to physically bounded ranges while recording the exact applied step for predicted reduction.
CameraIntrinsics applyIntrinsicsStep(CameraIntrinsics intr, uint model_id, Vec6 delta, out Vec6 applied)
{
    CameraIntrinsics next = intr;
    float d[6];
    unpackVec6(delta, d);
    float app[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float min_fx = min(BA_MIN_NORM_FOCAL, max(1e-6f, 0.25f * intr.f_k.x));
    float min_fy = min(BA_MIN_NORM_FOCAL, max(1e-6f, 0.25f * intr.f_k.y));

    if (model_id == BA_CAMERA_SIMPLE_PINHOLE)
    {
        float f_new = clamp(intr.f_k.x + d[0], min_fx, BA_MAX_NORM_FOCAL);
        app[0] = f_new - intr.f_k.x;
        next.f_k.x = f_new;
        next.f_k.y = f_new;
    }
    else if (model_id == BA_CAMERA_PINHOLE)
    {
        float fx_new = clamp(intr.f_k.x + d[0], min_fx, BA_MAX_NORM_FOCAL);
        float fy_new = clamp(intr.f_k.y + d[1], min_fy, BA_MAX_NORM_FOCAL);
        app[0] = fx_new - intr.f_k.x;
        app[1] = fy_new - intr.f_k.y;
        next.f_k.x = fx_new;
        next.f_k.y = fy_new;
    }
    else if (model_id == BA_CAMERA_SIMPLE_RADIAL)
    {
        float f_new = clamp(intr.f_k.x + d[0], min_fx, BA_MAX_NORM_FOCAL);
        float k1_new = clamp(
            intr.f_k.z + d[1], -BA_MAX_RADIAL_DISTORTION, BA_MAX_RADIAL_DISTORTION
        );
        app[0] = f_new - intr.f_k.x;
        app[1] = k1_new - intr.f_k.z;
        next.f_k.x = f_new;
        next.f_k.y = f_new;
        next.f_k.z = k1_new;
    }
    else if (model_id == BA_CAMERA_RADIAL)
    {
        float f_new = clamp(intr.f_k.x + d[0], min_fx, BA_MAX_NORM_FOCAL);
        float k1_new = clamp(
            intr.f_k.z + d[1], -BA_MAX_RADIAL_DISTORTION, BA_MAX_RADIAL_DISTORTION
        );
        float k2_new = clamp(
            intr.f_k.w + d[2], -BA_MAX_RADIAL_DISTORTION, BA_MAX_RADIAL_DISTORTION
        );
        app[0] = f_new - intr.f_k.x;
        app[1] = k1_new - intr.f_k.z;
        app[2] = k2_new - intr.f_k.w;
        next.f_k.x = f_new;
        next.f_k.y = f_new;
        next.f_k.z = k1_new;
        next.f_k.w = k2_new;
    }
    else
    {
        float fx_new = clamp(intr.f_k.x + d[0], min_fx, BA_MAX_NORM_FOCAL);
        float fy_new = clamp(intr.f_k.y + d[1], min_fy, BA_MAX_NORM_FOCAL);
        float k1_new = clamp(
            intr.f_k.z + d[2], -BA_MAX_RADIAL_DISTORTION, BA_MAX_RADIAL_DISTORTION
        );
        float k2_new = clamp(
            intr.f_k.w + d[3], -BA_MAX_RADIAL_DISTORTION, BA_MAX_RADIAL_DISTORTION
        );
        float p1_new = clamp(
            intr.p_c.x + d[4], -BA_MAX_TANGENTIAL_DISTORTION, BA_MAX_TANGENTIAL_DISTORTION
        );
        float p2_new = clamp(
            intr.p_c.y + d[5], -BA_MAX_TANGENTIAL_DISTORTION, BA_MAX_TANGENTIAL_DISTORTION
        );
        app[0] = fx_new - intr.f_k.x;
        app[1] = fy_new - intr.f_k.y;
        app[2] = k1_new - intr.f_k.z;
        app[3] = k2_new - intr.f_k.w;
        app[4] = p1_new - intr.p_c.x;
        app[5] = p2_new - intr.p_c.y;
        next.f_k = float4(fx_new, fy_new, k1_new, k2_new);
        next.p_c = float4(p1_new, p2_new, intr.p_c.z, intr.p_c.w);
    }

    applied = packVec6(app);
    return next;
}

float behindCamScale(BundleAdjustParams params)
{
    return max(4.0f * params.huber_delta_norm, 1.0f);
}

float depthIrlsWeight(float4 rw, BundleAdjustParams params)
{
    // When depths are disabled, weight the behind-camera z penalty identically to (rx, ry).
    return (params.use_depths != 0u) ? huberIrlsWeight(abs(rw.z), params.huber_delta_norm) : rw.w;
}

float observationCost(float3 r, BundleAdjustParams params)
{
    if (params.use_depths == 0u)
        return huberLoss(safeLength3(r), params.huber_delta_norm);
    return huberLoss(safeLength2(r.xy), params.huber_delta_norm)
         + huberLoss(abs(r.z), params.huber_delta_norm);
}

// Unified forward projection and huber_delta_norm-scaled differentiable behind-camera barrier.
// obs_2d_depth = (u_px_norm, v_px_norm, inv_depth_norm, has_valid_depth_flag).
float3 evaluateObservationResidual(
    float3 p_cam,
    CameraIntrinsics intr,
    uint model_id,
    float4 obs_2d_depth,
    BundleAdjustParams params,
    out bool valid_front)
{
    valid_front = p_cam.z > params.min_depth_norm;
    float inv_z = 1.0f / max(p_cam.z, params.min_depth_norm);
    float u = clamp(p_cam.x * inv_z, -BA_MAX_PROJECTION_COORD, BA_MAX_PROJECTION_COORD);
    float v = clamp(p_cam.y * inv_z, -BA_MAX_PROJECTION_COORD, BA_MAX_PROJECTION_COORD);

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

    float rx = fx * u_d + intr.p_c.z - obs_2d_depth.x;
    float ry = fy * v_d + intr.p_c.w - obs_2d_depth.y;
    float rz = 0.0f;
    if (params.use_depths != 0u && obs_2d_depth.w > 0.5f)
        rz = params.depth_weight_norm * (inv_z - obs_2d_depth.z);

    if (!valid_front)
    {
        float penalty = BA_BEHIND_CAM_SLOPE_FACTOR * behindCamScale(params)
                      * (params.min_depth_norm - p_cam.z);
        rz += (rz < 0.0f ? -penalty : penalty);
    }
    return float3(clamp(float2(rx, ry), -BA_MAX_REPROJECTION_RESIDUAL, BA_MAX_REPROJECTION_RESIDUAL), rz);
}

// Unified analytic residual and Jacobians (J_pose, J_pt, J_intr) for all 5 COLMAP models.
void linearizeObservationModel(
    float3x3 R_i,
    float3 t_i,
    float3 X_p,
    CameraIntrinsics intr,
    uint model_id,
    float4 obs_2d_depth,
    BundleAdjustParams params,
    out float3 residual,
    out float irls_weight,
    out Mat3x6 j_pose,
    out Mat3x3 j_pt,
    out Mat2x6 j_intr)
{
    j_pose.r0_lo = float4(0.0f); j_pose.r0_hi = float4(0.0f);
    j_pose.r1_lo = float4(0.0f); j_pose.r1_hi = float4(0.0f);
    j_pose.r2_lo = float4(0.0f); j_pose.r2_hi = float4(0.0f);
    j_pt.r0 = float4(0.0f); j_pt.r1 = float4(0.0f); j_pt.r2 = float4(0.0f);
    j_intr.r0_lo = float4(0.0f); j_intr.r0_hi = float4(0.0f);
    j_intr.r1_lo = float4(0.0f); j_intr.r1_hi = float4(0.0f);

    float3 p_cam = mul(R_i, X_p) + t_i;
    bool valid_front = false;
    residual = evaluateObservationResidual(p_cam, intr, model_id, obs_2d_depth, params, valid_front);
    float r_norm = params.use_depths != 0u ? safeLength2(residual.xy) : safeLength3(residual);
    irls_weight = huberIrlsWeight(r_norm, params.huber_delta_norm);
    float inv_z = 1.0f / max(p_cam.z, params.min_depth_norm);
    float u = clamp(p_cam.x * inv_z, -BA_MAX_PROJECTION_COORD, BA_MAX_PROJECTION_COORD);
    float v = clamp(p_cam.y * inv_z, -BA_MAX_PROJECTION_COORD, BA_MAX_PROJECTION_COORD);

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
    float drad = k1 + 2.0f * k2 * r2;

    float uv2 = 2.0f * u * v;
    float r2_2u2 = r2 + 2.0f * u * u;
    float r2_2v2 = r2 + 2.0f * v * v;
    float u_d = u * radial + p1 * uv2 + p2 * r2_2u2;
    float v_d = v * radial + p1 * r2_2v2 + p2 * uv2;

    float dud_du = radial + 2.0f * u * u * drad + 2.0f * p1 * v + 6.0f * p2 * u;
    float dud_dv = uv2 * drad + 2.0f * p1 * u + 2.0f * p2 * v;
    float dvd_du = dud_dv;
    float dvd_dv = radial + 2.0f * v * v * drad + 6.0f * p1 * v + 2.0f * p2 * u;

    float2 dx_duv = fx * float2(dud_du, dud_dv);
    float2 dy_duv = fy * float2(dvd_du, dvd_dv);
    // Saturate extreme off-image normalized coordinates before evaluating
    // high-order distortion polynomials and their Jacobians.
    float2 active_uv = float2(abs(p_cam.x * inv_z) < BA_MAX_PROJECTION_COORD ? 1.0f : 0.0f,
                              abs(p_cam.y * inv_z) < BA_MAX_PROJECTION_COORD ? 1.0f : 0.0f);
    dx_duv *= active_uv;
    dy_duv *= active_uv;

    bool active_x = abs(residual.x) < BA_MAX_REPROJECTION_RESIDUAL;
    bool active_y = abs(residual.y) < BA_MAX_REPROJECTION_RESIDUAL;
    float3 gx = active_x ? inv_z * float3(dx_duv.x, dx_duv.y, -(dx_duv.x * u + dx_duv.y * v)) : float3(0.0f);
    float3 gy = active_y ? inv_z * float3(dy_duv.x, dy_duv.y, -(dy_duv.x * u + dy_duv.y * v)) : float3(0.0f);
    float3 gz = float3(0.0f);
    if (!valid_front)
    {
        gx.z = 0.0f;
        gy.z = 0.0f;
        float slope = BA_BEHIND_CAM_SLOPE_FACTOR * behindCamScale(params);
        gz.z = residual.z < 0.0f ? slope : -slope;
    }
    else if (params.use_depths != 0u && obs_2d_depth.w > 0.5f)
        gz = float3(0.0f, 0.0f, -params.depth_weight_norm * inv_z * inv_z);

    float3 cx = cross(p_cam, gx);
    float3 cy = cross(p_cam, gy);
    float3 cz = cross(p_cam, gz);

    j_pose.r0_lo = float4(gx, cx.x); j_pose.r0_hi = float4(cx.y, cx.z, 0.0f, 0.0f);
    j_pose.r1_lo = float4(gy, cy.x); j_pose.r1_hi = float4(cy.y, cy.z, 0.0f, 0.0f);
    j_pose.r2_lo = float4(gz, cz.x); j_pose.r2_hi = float4(cz.y, cz.z, 0.0f, 0.0f);

    float3x3 Rt = transpose(R_i);
    j_pt.r0 = float4(mul(Rt, gx), 0.0f);
    j_pt.r1 = float4(mul(Rt, gy), 0.0f);
    j_pt.r2 = float4(mul(Rt, gz), 0.0f);

    if (params.optimize_intrinsics != 0u)
    {
        if (model_id == BA_CAMERA_SIMPLE_PINHOLE)
        {
            j_intr.r0_lo = float4(u_d, 0.0f, 0.0f, 0.0f);
            j_intr.r1_lo = float4(v_d, 0.0f, 0.0f, 0.0f);
        }
        else if (model_id == BA_CAMERA_PINHOLE)
        {
            j_intr.r0_lo = float4(u_d, 0.0f, 0.0f, 0.0f);
            j_intr.r1_lo = float4(0.0f, v_d, 0.0f, 0.0f);
        }
        else if (model_id == BA_CAMERA_SIMPLE_RADIAL)
        {
            j_intr.r0_lo = float4(u_d, fx * u * r2, 0.0f, 0.0f);
            j_intr.r1_lo = float4(v_d, fy * v * r2, 0.0f, 0.0f);
        }
        else if (model_id == BA_CAMERA_RADIAL)
        {
            j_intr.r0_lo = float4(u_d, fx * u * r2, fx * u * r4, 0.0f);
            j_intr.r1_lo = float4(v_d, fy * v * r2, fy * v * r4, 0.0f);
        }
        else
        {
            j_intr.r0_lo = float4(u_d, 0.0f, fx * u * r2, fx * u * r4);
            j_intr.r0_hi = float4(fx * uv2, fx * r2_2u2, 0.0f, 0.0f);
            j_intr.r1_lo = float4(0.0f, v_d, fy * v * r2, fy * v * r4);
            j_intr.r1_hi = float4(fy * r2_2v2, fy * uv2, 0.0f, 0.0f);
        }
        if (!active_x)
        {
            j_intr.r0_lo = float4(0.0f);
            j_intr.r0_hi = float4(0.0f);
        }
        if (!active_y)
        {
            j_intr.r1_lo = float4(0.0f);
            j_intr.r1_hi = float4(0.0f);
        }
    }
}

#endif // TRAINER_SFM_BUNDLE_ADJUSTMENT_TYPES_SLANG
