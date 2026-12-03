// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// DRGSplat (Barath et al., 2026) image-space geometry supervision on rendered expected depth:
//   1. Confidence-weighted L1 depth loss (Sec. 3.1)
//   2. Differentiable depth-derived surface normal L1 + cosine loss (Sec. 3.2)
//   3. Uncertainty-aware Farid-Simoncelli curvature loss (Sec. 3.3)
//
// Two-pass exact adjoint design (mirrors ssim_loss.slang):
//   Pass 1 (geometryLossMaps): evaluates 5x5 derivative operators on every pixel and writes
//          derivative adjoints (adj_norm_u, adj_norm_v, adj_curv_u, adj_curv_v) + direct dL/dD.
//   Pass 2 (geometryLossGrad): applies the exact 5x5 transpose convolution, adds direct L1 depth
//          gradient, converts dL/dD -> (dL/dD_acc, dL/dA) via the expected-depth quotient rule,
//          and applies STBN pixel selection/unbiasing when active.

#include "../common/types.slang"
#include "../common/stbn.slang"
#include "../geometry/common.slang"

static const float GEOM_VALID_ALPHA = 1e-2;
static const float CURV_EPS = 1e-8;

[shader("compute")]
[numthreads(16, 16, 1)]
void geometryLossMaps(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,     // .x = D_exp, .y = A, .z = D_acc
    RWTexture2D<float4> target_geometry,    // .x = D_target, .y = conf_d, .zw = oct(n_target)
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> geom_adjoint,       // .xy = normal (u, v) adjoints, .zw = curvature (u, v) adjoints
    RWTexture2D<float4> depth_gradient,     // .z stages direct dL_norm / dD(p) for Pass 2
    uniform uint2 frame_dim,
    uniform float lambda_normal,
    uniform float lambda_curvature,
    uniform float inv_depth_scale)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float4 adj = float4(0.0);
    float direct_d = 0.0;

    bool interior = (p.x >= uint(GEOM_KERNEL_RADIUS))
        && (p.x + uint(GEOM_KERNEL_RADIUS) < frame_dim.x)
        && (p.y >= uint(GEOM_KERNEL_RADIUS))
        && (p.y + uint(GEOM_KERNEL_RADIUS) < frame_dim.y);

    if (interior && (lambda_normal > 0.0 || lambda_curvature > 0.0))
    {
        float4 center_r = rendered_depth[p];
        float4 center_t = target_geometry[p];
        bool window_valid = (center_r.y >= GEOM_VALID_ALPHA) && (center_r.x > 1e-5);

        // Gather the 5x5 neighborhood once for both operators; mask silhouettes where any tap is uncovered.
        float r_patch[GEOM_KERNEL_SIZE][GEOM_KERNEL_SIZE];
        float t_patch[GEOM_KERNEL_SIZE][GEOM_KERNEL_SIZE];
        float var_patch[GEOM_KERNEL_SIZE][GEOM_KERNEL_SIZE];
        bool target_depth_window_valid = (center_t.x > 1e-5) && (center_t.y > 0.0);

        [unroll]
        for (int dy = -GEOM_KERNEL_RADIUS; dy <= GEOM_KERNEL_RADIUS; ++dy)
        {
            [unroll]
            for (int dx = -GEOM_KERNEL_RADIUS; dx <= GEOM_KERNEL_RADIUS; ++dx)
            {
                uint2 q = uint2(int(p.x) + dx, int(p.y) + dy);
                float4 rq = rendered_depth[q];
                float4 tq = target_geometry[q];
                if (rq.y < GEOM_VALID_ALPHA || rq.x <= 1e-5)
                    window_valid = false;
                if (tq.x <= 1e-5 || tq.y <= 0.0)
                    target_depth_window_valid = false;
                r_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS] = rq.x;
                t_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS] = tq.x;
                float u_q = 1.0 - saturate(tq.y);
                var_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS] = u_q * u_q;
            }
        }

        // 1. Differentiable depth-derived surface normal loss (DRGSplat Sec. 3.2, Eq. 6-8).
        float2 oct_n = center_t.zw;
        if (lambda_normal > 0.0 && window_valid && octIsValid(oct_n))
        {
            float conf_n = max(center_t.y, 0.0);
            if (conf_n > 0.0)
            {
                float Du = 0.0;
                float Dv = 0.0;
                [unroll]
                for (int dy = -GEOM_KERNEL_RADIUS; dy <= GEOM_KERNEL_RADIUS; ++dy)
                {
                    [unroll]
                    for (int dx = -GEOM_KERNEL_RADIUS; dx <= GEOM_KERNEL_RADIUS; ++dx)
                    {
                        float d_val = r_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS];
                        Du += gaussDerivWeightX(dx, dy) * d_val;
                        Dv += gaussDerivWeightY(dx, dy) * d_val;
                    }
                }

                float2 focal, principal;
                cameraIntrinsics(camera[0], focal, principal);
                float2 pixel_center = float2(p) + 0.5;
                float3 n_pred = octDecode(oct_n);
                float3 n_rend = surfaceNormalFromDepthGrad(
                    center_r.x, Du, Dv, pixel_center, focal, principal);

                // MonoSDF normal loss: cn * (0.5 * ||n_r - n_p||_1 + 0.5 * (1 - dot(n_r, n_p))).
                float3 dL_dn = (lambda_normal * conf_n * 0.5) * (sign(n_rend - n_pred) - n_pred);

                var dp_D  = diffPair(center_r.x);
                var dp_Du = diffPair(Du);
                var dp_Dv = diffPair(Dv);
                bwd_diff(surfaceNormalFromDepthGrad)(
                    dp_D, dp_Du, dp_Dv, pixel_center, focal, principal, dL_dn);

                direct_d += dp_D.d;
                adj.x = dp_Du.d;
                adj.y = dp_Dv.d;
            }
        }

        // 2. Uncertainty-aware Farid-Simoncelli curvature loss (DRGSplat Sec. 3.3, Eq. 9-12).
        if (lambda_curvature > 0.0 && window_valid && target_depth_window_valid)
        {
            float Fu_r = 0.0, Fv_r = 0.0;
            float Fu_t = 0.0, Fv_t = 0.0;
            float var_u = 0.0, var_v = 0.0;

            [unroll]
            for (int dy = -GEOM_KERNEL_RADIUS; dy <= GEOM_KERNEL_RADIUS; ++dy)
            {
                [unroll]
                for (int dx = -GEOM_KERNEL_RADIUS; dx <= GEOM_KERNEL_RADIUS; ++dx)
                {
                    float fx_w = faridDerivWeightX(dx, dy);
                    float fy_w = faridDerivWeightY(dx, dy);
                    float dr = r_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS] * inv_depth_scale;
                    float dt = t_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS] * inv_depth_scale;
                    float vd = var_patch[dy + GEOM_KERNEL_RADIUS][dx + GEOM_KERNEL_RADIUS];

                    Fu_r += fx_w * dr;
                    Fv_r += fy_w * dr;
                    Fu_t += fx_w * dt;
                    Fv_t += fy_w * dt;
                    var_u += (fx_w * fx_w) * vd;
                    var_v += (fy_w * fy_w) * vd;
                }
            }

            float G_r = sqrt(Fu_r * Fu_r + Fv_r * Fv_r + CURV_EPS);
            float G_t = sqrt(Fu_t * Fu_t + Fv_t * Fv_t + CURV_EPS);
            float C_r = 1.0 / (1.0 + G_r);
            float C_t = 1.0 / (1.0 + G_t);

            float denom_var = Fu_t * Fu_t + Fv_t * Fv_t + CURV_EPS;
            float sigma_G2 = (Fu_t * Fu_t * var_u + Fv_t * Fv_t * var_v) / denom_var;
            float conf_c = 1.0 / (1.0 + sigma_G2);

            float dL_dCr = lambda_curvature * conf_c * sign(C_r - C_t);
            float dCr_dGr = -1.0 / ((1.0 + G_r) * (1.0 + G_r));
            float scale_curv = dL_dCr * dCr_dGr * inv_depth_scale / G_r;
            adj.z = scale_curv * Fu_r;
            adj.w = scale_curv * Fv_r;
        }
    }

    geom_adjoint[p] = adj;
    depth_gradient[p] = float4(0.0, 0.0, direct_d, 0.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void geometryLossGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> rendered_depth,
    RWTexture2D<float4> target_geometry,
    RWTexture2D<float4> geom_adjoint,
    RWTexture2D<float4> depth_gradient,
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
    uniform uint2 frame_dim,
    uniform float lambda_depth,
    uniform float lambda_normal,
    uniform float lambda_curvature,
    uniform float inv_depth_scale)
{
    uint2 q = dtid.xy;
    if (q.x >= frame_dim.x || q.y >= frame_dim.y) return;

    if (!stbnSelected(stbn_table, q, stbn_dims, stbn_slice, stbn_tile_pixels))
    {
        depth_gradient[q] = float4(0.0);
        return;
    }

    float4 rq = rendered_depth[q];
    float D = rq.x;
    float A = rq.y;
    if (A <= DEPTH_MIN_ALPHA)
    {
        depth_gradient[q] = float4(0.0);
        return;
    }

    float dL_dD = (lambda_normal > 0.0 || lambda_curvature > 0.0) ? depth_gradient[q].z : 0.0;

    // 1. Direct confidence-weighted L1 depth gradient (DRGSplat Sec. 3.1, Eq. 5).
    if (lambda_depth > 0.0 && A >= GEOM_VALID_ALPHA)
    {
        float4 tq = target_geometry[q];
        float D_pred = tq.x;
        float conf_d = tq.y;
        if (D_pred > 1e-5 && conf_d > 0.0)
        {
            dL_dD += lambda_depth * conf_d * inv_depth_scale * sign(D - D_pred);
        }
    }

    // 2. Exact 5x5 transpose gather of normal and curvature derivative adjoints.
    if (lambda_normal > 0.0 || lambda_curvature > 0.0)
    {
        int W = int(frame_dim.x);
        int H = int(frame_dim.y);
        [unroll]
        for (int dy = -GEOM_KERNEL_RADIUS; dy <= GEOM_KERNEL_RADIUS; ++dy)
        {
            int py = int(q.y) - dy;
            if (py < 0 || py >= H) continue;
            [unroll]
            for (int dx = -GEOM_KERNEL_RADIUS; dx <= GEOM_KERNEL_RADIUS; ++dx)
            {
                int px = int(q.x) - dx;
                if (px < 0 || px >= W) continue;
                float4 adj = geom_adjoint[uint2(uint(px), uint(py))];
                if (lambda_normal > 0.0)
                {
                    dL_dD += adj.x * gaussDerivWeightX(dx, dy)
                           + adj.y * gaussDerivWeightY(dx, dy);
                }
                if (lambda_curvature > 0.0)
                {
                    dL_dD += adj.z * faridDerivWeightX(dx, dy)
                           + adj.w * faridDerivWeightY(dx, dy);
                }
            }
        }
    }

    float stbn_scale = stbnWeight(stbn_tile_pixels);
    dL_dD *= stbn_scale;

    // Quotient rule for expected depth D = D_acc / A (with A = 1 - T_final).
    float inv_A = 1.0 / A;
    float dL_dDacc = dL_dD * inv_A;
    float dL_dA_geom = -D * dL_dDacc;

    depth_gradient[q] = float4(dL_dDacc, dL_dA_geom, dL_dD, 0.0);
}
