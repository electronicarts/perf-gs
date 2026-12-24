// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Data layouts, Neumaier compensated accumulators, and 3x3 symmetric algebra
// for single-camera Global Positioning.

#ifndef TRAINER_SFM_GLOBAL_POSITIONING_TYPES_SLANG
#define TRAINER_SFM_GLOBAL_POSITIONING_TYPES_SLANG

static const uint GP_GROUP_SIZE = 256u;
static const uint GP_MAX_REDUCE_BLOCKS = 256u;
static const float GP_RESIDUAL_EPS = 1e-12f;
static const float GP_LDL_PIVOT_REL_FLOOR = 1e-6f;
static const float GP_SCALE_FLOOR = 1e-30f;
static const float GP_PCG_NOISE_RZ_FLOOR = 1e-24f;

// Negative tolerance is used by standalone matvecs and the initial dot product.
bool pcgWorkActive(StructuredBuffer<float> scalars, float tol_sq)
{
    return tol_sq < 0.0f
        || (scalars[5] == 0.0f && scalars[0] > tol_sq * scalars[1] && scalars[0] > GP_SCALE_FLOOR);
}

// Single-workgroup scalar PCG state transition shared across GP, BA, and RA.
// pcg_scalars layout: [0]=rz, [1]=rz0, [2]=pq, [3]=alpha, [4]=beta,
//                     [5]=status (0=ok, 1=curvature_breakdown, 2=nonfinite), [6]=steps run.
// mode: 0 = initialize rz and rz0; 1 = compute alpha from pq; 2 = compute beta from new rz.
void updatePcgScalarState(
    RWStructuredBuffer<float> pcg_scalars,
    float total,
    uint mode,
    float tol_sq)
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
        else if (rz > tol_sq * rz0 && rz > GP_SCALE_FLOOR)
        {
            if (total > GP_SCALE_FLOOR)
            {
                float alpha = rz / total;
                if (isfinite(alpha))
                {
                    pcg_scalars[3] = alpha;
                    pcg_scalars[6] += 1.0f;
                }
                else
                {
                    pcg_scalars[3] = 0.0f;
                    pcg_scalars[5] = 2.0f;
                }
            }
            else if (total >= 0.0f && rz <= GP_PCG_NOISE_RZ_FLOOR)
            {
                // Noise-floor gradient with underflowed non-negative curvature: exit PCG
                // cleanly instead of raising a false breakdown during fused batches.
                pcg_scalars[0] = 0.0f;
                pcg_scalars[3] = 0.0f;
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
        else if (rz_old > tol_sq * rz0 && rz_old > GP_SCALE_FLOOR)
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
                bool active = (total > tol_sq * rz0) && (total > GP_SCALE_FLOOR);
                float beta = active ? (total / rz_old) : 0.0f;
                pcg_scalars[4] = isfinite(beta) ? beta : 0.0f;
                if (!isfinite(beta))
                    pcg_scalars[5] = 2.0f;
            }
        }
        else
        {
            pcg_scalars[4] = 0.0f;
        }
    }
}

// Symmetric 3x3 matrix packed into two 16-byte float4 vectors (32 bytes total):
// diag_m01 = (m00, m11, m22, m01)
// off_pad  = (m02, m12, 0.0, 0.0)
struct Sym3x3
{
    float4 diag_m01;
    float4 off_pad;
};

struct GlobalPosParams
{
    float4 anchor_origin;
    uint num_cameras;
    uint num_points;
    uint num_observations;
    uint anchor_cam;
    float huber_delta;
    float lambda_val;
    float anchor_weight;
    float diag_floor;
    float min_scale;
    float max_scale;
    float pad0;
    float pad1;
};

struct NeumaierScalar
{
    float sum;
    float comp;

    [mutating]
    void init()
    {
        sum = 0.0f;
        comp = 0.0f;
    }

    [mutating]
    void add(float val)
    {
        float t = sum + val;
        if (abs(sum) >= abs(val))
            comp += (sum - t) + val;
        else
            comp += (val - t) + sum;
        sum = t;
    }

    float result()
    {
        return sum + comp;
    }
};

struct NeumaierVec2
{
    NeumaierScalar x;
    NeumaierScalar y;

    [mutating]
    void init()
    {
        x.init();
        y.init();
    }

    [mutating]
    void add(float2 v)
    {
        x.add(v.x);
        y.add(v.y);
    }

    float2 result()
    {
        return float2(x.result(), y.result());
    }
};

struct NeumaierVec3
{
    NeumaierScalar x;
    NeumaierScalar y;
    NeumaierScalar z;

    [mutating]
    void init()
    {
        x.init();
        y.init();
        z.init();
    }

    [mutating]
    void add(float3 v)
    {
        x.add(v.x);
        y.add(v.y);
        z.add(v.z);
    }

    float3 result()
    {
        return float3(x.result(), y.result(), z.result());
    }
};

struct NeumaierSym3x3
{
    NeumaierScalar m00;
    NeumaierScalar m11;
    NeumaierScalar m22;
    NeumaierScalar m01;
    NeumaierScalar m02;
    NeumaierScalar m12;

    [mutating]
    void init()
    {
        m00.init();
        m11.init();
        m22.init();
        m01.init();
        m02.init();
        m12.init();
    }

    [mutating]
    void add(Sym3x3 M)
    {
        m00.add(M.diag_m01.x);
        m11.add(M.diag_m01.y);
        m22.add(M.diag_m01.z);
        m01.add(M.diag_m01.w);
        m02.add(M.off_pad.x);
        m12.add(M.off_pad.y);
    }

    Sym3x3 result()
    {
        Sym3x3 out_m;
        out_m.diag_m01 = float4(m00.result(), m11.result(), m22.result(), m01.result());
        out_m.off_pad = float4(m02.result(), m12.result(), 0.0f, 0.0f);
        return out_m;
    }
};

Sym3x3 zeroSym3x3()
{
    Sym3x3 M;
    M.diag_m01 = float4(0.0f);
    M.off_pad = float4(0.0f);
    return M;
}

// Expand compact observation block eq = (a_k, q_k.xyz) into E_k = a_k * I_3 - q_k * q_k^T.
Sym3x3 expandObsE(float4 eq)
{
    float a = eq.x;
    float3 q = eq.yzw;
    Sym3x3 M;
    M.diag_m01 = float4(a - q.x * q.x, a - q.y * q.y, a - q.z * q.z, -q.x * q.y);
    M.off_pad = float4(-q.x * q.z, -q.y * q.z, 0.0f, 0.0f);
    return M;
}

// Multiply E_k * x = (a_k * I_3 - q_k * q_k^T) * x without materializing the 3x3 matrix.
float3 applyObsE(float4 eq, float3 x)
{
    float3 q = eq.yzw;
    return eq.x * x - q * dot(q, x);
}

float3 sym3x3MulVec(Sym3x3 M, float3 v)
{
    float m00 = M.diag_m01.x;
    float m11 = M.diag_m01.y;
    float m22 = M.diag_m01.z;
    float m01 = M.diag_m01.w;
    float m02 = M.off_pad.x;
    float m12 = M.off_pad.y;
    return float3(
        m00 * v.x + m01 * v.y + m02 * v.z,
        m01 * v.x + m11 * v.y + m12 * v.z,
        m02 * v.x + m12 * v.y + m22 * v.z
    );
}

// Rescaled SPD-preserving 3x3 truncated LDL^T symmetric matrix inverse.
// Well-conditioned SPD blocks invert to machine precision; zero or rank-deficient
// pivots are zeroed in D^+ (0 <= M_trunc^+ <= M^+ in Loewner order), strictly
// preserving positive definiteness of the Schur complement S = U - W V^+ W^T.
Sym3x3 invertSym3x3(Sym3x3 M)
{
    float m00 = M.diag_m01.x;
    float m11 = M.diag_m01.y;
    float m22 = M.diag_m01.z;
    float m01 = M.diag_m01.w;
    float m02 = M.off_pad.x;
    float m12 = M.off_pad.y;

    float scale = max(max(abs(m00), abs(m11)), abs(m22));
    if (scale <= GP_SCALE_FLOOR || isnan(scale) || isinf(scale))
        return zeroSym3x3();

    float inv_s = 1.0f / scale;
    float a00 = m00 * inv_s;
    float a11 = m11 * inv_s;
    float a22 = m22 * inv_s;
    float a01 = m01 * inv_s;
    float a02 = m02 * inv_s;
    float a12 = m12 * inv_s;

    float d0 = a00;
    bool ok0 = (d0 > GP_LDL_PIVOT_REL_FLOOR) && !isnan(d0) && !isinf(d0);
    float inv_d0 = ok0 ? (1.0f / d0) : 0.0f;
    d0 = ok0 ? d0 : 0.0f;
    float l10 = ok0 ? (a01 * inv_d0) : 0.0f;
    float l20 = ok0 ? (a02 * inv_d0) : 0.0f;

    float d1 = a11 - l10 * l10 * d0;
    bool ok1 = (d1 > GP_LDL_PIVOT_REL_FLOOR) && !isnan(d1) && !isinf(d1);
    float inv_d1 = ok1 ? (1.0f / d1) : 0.0f;
    d1 = ok1 ? d1 : 0.0f;
    float l21 = ok1 ? ((a12 - l20 * l10 * d0) * inv_d1) : 0.0f;

    float d2 = a22 - l20 * l20 * d0 - l21 * l21 * d1;
    bool ok2 = (d2 > GP_LDL_PIVOT_REL_FLOOR) && !isnan(d2) && !isinf(d2);
    float inv_d2 = ok2 ? (1.0f / d2) : 0.0f;

    // Z = L^-1 (unit lower-triangular).
    float z10 = -l10;
    float z21 = -l21;
    float z20 = -l20 - l21 * z10;

    Sym3x3 inv_M;
    inv_M.diag_m01 = float4(
        (inv_d0 + z10 * z10 * inv_d1 + z20 * z20 * inv_d2) * inv_s,
        (inv_d1 + z21 * z21 * inv_d2) * inv_s,
        inv_d2 * inv_s,
        (z10 * inv_d1 + z20 * z21 * inv_d2) * inv_s
    );
    inv_M.off_pad = float4(
        (z20 * inv_d2) * inv_s,
        (z21 * inv_d2) * inv_s,
        0.0f,
        0.0f
    );
    return inv_M;
}

float huberLoss(float r_norm, float delta)
{
    if (r_norm <= delta)
        return 0.5f * r_norm * r_norm;
    return delta * (r_norm - 0.5f * delta);
}

float huberIrlsWeight(float r_norm, float delta)
{
    return min(1.0f, delta / max(r_norm, GP_RESIDUAL_EPS));
}

#endif // TRAINER_SFM_GLOBAL_POSITIONING_TYPES_SLANG
