// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../common/math.slang"
#include "../primitives/gaussian/project.slang"

static const float EPS = 1e-8;
static const float COV_DILATION = 1e-8;
static const uint PROBE_CELLS = 27u;
static const uint INVALID_PROBE_SLOT = 0xFFFFFFFFu;

// Wang-hash uniform[0,1), as in split_and_clone.slang, so sampling is deterministic per (gaussian, view).
uint _wang_hash(uint x)
{
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}
float _rand01(uint seed) { return float(_wang_hash(seed)) / 4294967295.0; }

float2 _randn2(uint seed)
{
    float u1 = max(_rand01(seed), 1e-7);
    float u2 = _rand01(seed + 1u);
    float r = sqrt(-2.0 * log(u1));
    float a = 6.28318530718 * u2;
    return float2(r * cos(a), r * sin(a));
}

float3 _sample_structure_bilinear(Texture2D<float4> tex, float2 p, uint2 dim)
{
    float2 pf = floor(p);
    int2 i0 = int2(pf);
    float2 f = p - pf;                 // bilinear weights in [0,1)
    int W = int(dim.x), H = int(dim.y);

    float3 acc = float3(0.0, 0.0, 0.0);
    // 4 taps; each out-of-bounds tap contributes 0 (zero padding).
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            int tx = i0.x + dx;
            int ty = i0.y + dy;
            if (tx < 0 || tx >= W || ty < 0 || ty >= H) continue;
            float wx = (dx == 0) ? (1.0 - f.x) : f.x;
            float wy = (dy == 0) ? (1.0 - f.y) : f.y;
            acc += (wx * wy) * tex[int2(tx, ty)].xyz;
        }
    }
    return acc;
}

// Top eigenvalue of the packed symmetric 2x2 tensor (Sxx, Sxy, Syy).
float _principal_eigenvalue(float3 s)
{
    float a = s.x, b = s.y, c = s.z;
    float mid = 0.5 * (a + c);
    float disc = sqrt(max((0.5 * (a - c)) * (0.5 * (a - c)) + b * b, 0.0));
    return mid + disc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scoreStructureAware(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> structure_tensor,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<fixed_t> grad_2d_x_iter,
    StructuredBuffer<fixed_t> grad_2d_y_iter,
    StructuredBuffer<float> seed_aos,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    // Count of views in which this gaussian was on-screen / valid.
    RWStructuredBuffer<uint> eta_n_total,
    uniform uint use_seed_aos,
    uniform float opacity_threshold,  // SADGS active-visibility test: sigmoid(opacity) > this (0.05)
    uniform float per_view_grad_thresh,
    uniform float eta_high_threshold,
    uniform float eta_low_threshold,
    uniform uint pass_idx,       // view index, for jitter decorrelation across views
    uniform uint max_splats)
{
    uint gaussian_idx = dtid.x;
    if (gaussian_idx >= max_splats) return;
    if (gaussian_idx >= num_gaussians_counter[0]) return;

    if (tile_count_per_gaussian[gaussian_idx] == 0u) return;

    Gaussian3D g = gaussians[gaussian_idx];
    if (1.0 / (1.0 + exp(-g.opacity)) <= opacity_threshold) return;

    CameraData cam = camera[0];
    float2 frame_dim = cam.image_size;

    if (per_view_grad_thresh > 0.0)
    {
        float raw_x = (use_seed_aos != 0u) ? seed_aos[gaussian_idx * 12u + 9u] : fromFixed(grad_2d_x_iter[gaussian_idx]);
        float raw_y = (use_seed_aos != 0u) ? seed_aos[gaussian_idx * 12u + 10u] : fromFixed(grad_2d_y_iter[gaussian_idx]);
        float gx = raw_x * (frame_dim.x * 0.5);
        float gy = raw_y * (frame_dim.y * 0.5);
        if (sqrt(gx * gx + gy * gy) < per_view_grad_thresh) return;
    }

    float3 mean_vs;
    float2 mean_px;
    float clip_w;
    projectMeanToPixel(g.mean, cam.view_matrix, cam.proj_matrix, frame_dim, mean_vs, mean_px, clip_w);
    if (mean_vs.z <= 0.0) return;   // behind camera; no observation this view
    if (clip_w <= 0.0) return;      // behind clip plane

    float3x3 J = projectionJacobian(mean_vs, cam.proj_matrix, frame_dim);

    // A = J W R diag(scale). Its columns are the projected axis vectors v_k.
    float3x3 W = float3x3(cam.view_matrix);
    float3x3 R = matrixFromQuaternion(g.rot_quat);
    float3 scale = exp(g.log_scale);
    float3x3 RS = float3x3(
        R[0][0] * scale.x, R[0][1] * scale.y, R[0][2] * scale.z,
        R[1][0] * scale.x, R[1][1] * scale.y, R[1][2] * scale.z,
        R[2][0] * scale.x, R[2][1] * scale.y, R[2][2] * scale.z
    );
    float3x3 A = mul(J, mul(W, RS));

    float len_vx = sqrt(A[0][0] * A[0][0] + A[1][0] * A[1][0] + COV_DILATION);
    float len_vy = sqrt(A[0][1] * A[0][1] + A[1][1] * A[1][1] + COV_DILATION);
    float len_vz = sqrt(A[0][2] * A[0][2] + A[1][2] * A[1][2] + COV_DILATION);

    float cov_xx = A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[0][2] * A[0][2] + 0.3;
    float cov_xy = A[0][0] * A[1][0] + A[0][1] * A[1][1] + A[0][2] * A[1][2];
    float cov_yy = A[1][0] * A[1][0] + A[1][1] * A[1][1] + A[1][2] * A[1][2] + 0.3;

    // Cholesky of the 2D covariance (as in SADGS).
    float L11 = sqrt(max(cov_xx, 1e-6));
    float L21 = cov_xy / L11;
    float L22 = sqrt(max(cov_yy - L21 * L21, 1e-6));

    uint seed = gaussian_idx * 2654435761u + pass_idx * 40503u;
    float2 eps = _randn2(seed);
    float2 sample_px = mean_px + float2(L11 * eps.x, L21 * eps.x + L22 * eps.y);

    uint2 dim;
    structure_tensor.GetDimensions(dim.x, dim.y);
    float3 sbar = _sample_structure_bilinear(structure_tensor, sample_px, dim);

    float lambda1 = _principal_eigenvalue(sbar);
    float inv_lambda_min = sqrt(max(lambda1, 0.0)) + EPS;  // 1 / Lambda_min

    float eta_x = len_vx * inv_lambda_min;
    float eta_y = len_vy * inv_lambda_min;
    float eta_z = len_vz * inv_lambda_min;
    float eta_max_scalar = max(eta_x, max(eta_y, eta_z));

    record_observations(
        gaussian_idx, eta_x, eta_y, eta_z, eta_max_scalar,
        eta_high_threshold, eta_low_threshold,
        eta_n_high, eta_n_low, eta_max_x, eta_max_y, eta_max_z, eta_n_total
    );
    
}

void record_observations(uint gaussian_idx, float eta_x, float eta_y, float eta_z, float eta_max_scalar,
    float eta_high_threshold, float eta_low_threshold,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    RWStructuredBuffer<uint> eta_n_total
)
{
    InterlockedAdd(eta_n_total[gaussian_idx], 1u);

    if (eta_max_scalar > eta_high_threshold) InterlockedAdd(eta_n_high[gaussian_idx], 1u);
    else if (eta_max_scalar <= eta_low_threshold) InterlockedAdd(eta_n_low[gaussian_idx], 1u);

    // Per-axis max over views feeds the anisotropic split decision.
    InterlockedMax(eta_max_x[gaussian_idx], uint(max(eta_x, 0.0) * ETA_FIXED_SCALE));
    InterlockedMax(eta_max_y[gaussian_idx], uint(max(eta_y, 0.0) * ETA_FIXED_SCALE));
    InterlockedMax(eta_max_z[gaussian_idx], uint(max(eta_z, 0.0) * ETA_FIXED_SCALE));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearStructureScores(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    RWStructuredBuffer<uint> eta_n_total,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    eta_n_high[i] = 0u; eta_n_low[i] = 0u;
    eta_max_x[i] = 0u; eta_max_y[i] = 0u; eta_max_z[i] = 0u;
    eta_n_total[i] = 0u;
}

float3 _sample_lossgrad_bilinear(RWTexture2D<float4> tex, float2 p, uint2 dim)
{
    float2 pf = floor(p);
    int2 i0 = int2(pf);
    float2 f = p - pf;
    int W = int(dim.x), H = int(dim.y);

    float3 acc = float3(0.0);
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            int tx = i0.x + dx;
            int ty = i0.y + dy;
            if (tx < 0 || tx >= W || ty < 0 || ty >= H) continue;
            float wx = (dx == 0) ? (1.0 - f.x) : f.x;
            float wy = (dy == 0) ? (1.0 - f.y) : f.y;
            acc += (wx * wy) * abs(tex[int2(tx, ty)].xyz);
        }
    }
    return acc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void initProbeSlots(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> probe_slot,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    probe_slot[i] = (i < num_gaussians_counter[0]) ? i : INVALID_PROBE_SLOT;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearProbeBuffers(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> probe_seen_high,
    RWStructuredBuffer<float> probe_lossgrad,
    uniform uint total_cells)
{
    uint i = dtid.x;
    if (i >= total_cells) return;
    probe_seen_high[i] = 0u;
    probe_lossgrad[i] = 0.0;
}

// Selective splitting evidence: accumulates eta statistics at the center
// plus 3x3x3 lattice probes (seen, high count, and bilinear |dL/dC| magnitude).
[shader("compute")]
[numthreads(256, 1, 1)]
void scoreStructureAwareProbes(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> structure_tensor,
    RWTexture2D<float4> dL_dC_texture,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<fixed_t> grad_2d_x_iter,
    StructuredBuffer<fixed_t> grad_2d_y_iter,
    StructuredBuffer<float> seed_aos,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    RWStructuredBuffer<uint> eta_n_total,
    StructuredBuffer<uint> probe_slot,
    RWStructuredBuffer<uint> probe_seen_high,
    RWStructuredBuffer<float> probe_lossgrad,
    uniform uint use_seed_aos,
    uniform float opacity_threshold,
    uniform float per_view_grad_thresh,
    uniform float eta_high_threshold,
    uniform float eta_low_threshold,
    uniform float probe_radius,
    uniform uint pass_idx,
    uniform uint max_splats)
{
    uint gaussian_idx = dtid.x;
    if (gaussian_idx >= max_splats) return;
    if (gaussian_idx >= num_gaussians_counter[0]) return;
    if (tile_count_per_gaussian[gaussian_idx] == 0u) return;

    Gaussian3D g = gaussians[gaussian_idx];
    if (1.0 / (1.0 + exp(-g.opacity)) <= opacity_threshold) return;

    CameraData cam = camera[0];
    float2 frame_dim = cam.image_size;

    if (per_view_grad_thresh > 0.0)
    {
        float raw_x = (use_seed_aos != 0u) ? seed_aos[gaussian_idx * 12u + 9u] : fromFixed(grad_2d_x_iter[gaussian_idx]);
        float raw_y = (use_seed_aos != 0u) ? seed_aos[gaussian_idx * 12u + 10u] : fromFixed(grad_2d_y_iter[gaussian_idx]);
        float gx = raw_x * (frame_dim.x * 0.5);
        float gy = raw_y * (frame_dim.y * 0.5);
        if (sqrt(gx * gx + gy * gy) < per_view_grad_thresh) return;
    }

    float3 mean_vs;
    float2 mean_px;
    float clip_w;
    projectMeanToPixel(g.mean, cam.view_matrix, cam.proj_matrix, frame_dim, mean_vs, mean_px, clip_w);
    if (mean_vs.z <= 0.0 || clip_w <= 0.0) return;

    float3x3 J = projectionJacobian(mean_vs, cam.proj_matrix, frame_dim);
    float3x3 W = float3x3(cam.view_matrix);
    float3x3 R = matrixFromQuaternion(g.rot_quat);
    float3 scale = exp(g.log_scale);
    float3x3 RS = float3x3(
        R[0][0] * scale.x, R[0][1] * scale.y, R[0][2] * scale.z,
        R[1][0] * scale.x, R[1][1] * scale.y, R[1][2] * scale.z,
        R[2][0] * scale.x, R[2][1] * scale.y, R[2][2] * scale.z
    );
    float3x3 WRS = mul(W, RS);
    float3x3 A = mul(J, WRS);

    float len_vx = sqrt(A[0][0] * A[0][0] + A[1][0] * A[1][0] + COV_DILATION);
    float len_vy = sqrt(A[0][1] * A[0][1] + A[1][1] * A[1][1] + COV_DILATION);
    float len_vz = sqrt(A[0][2] * A[0][2] + A[1][2] * A[1][2] + COV_DILATION);

    float cov_xx = A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[0][2] * A[0][2] + 0.3;
    float cov_xy = A[0][0] * A[1][0] + A[0][1] * A[1][1] + A[0][2] * A[1][2];
    float cov_yy = A[1][0] * A[1][0] + A[1][1] * A[1][1] + A[1][2] * A[1][2] + 0.3;

    float L11 = sqrt(max(cov_xx, 1e-6));
    float L21 = cov_xy / L11;
    float L22 = sqrt(max(cov_yy - L21 * L21, 1e-6));

    uint seed = gaussian_idx * 2654435761u + pass_idx * 40503u;
    float2 eps = _randn2(seed);
    float2 sample_px = mean_px + float2(L11 * eps.x, L21 * eps.x + L22 * eps.y);

    uint2 dim;
    structure_tensor.GetDimensions(dim.x, dim.y);
    float3 sbar = _sample_structure_bilinear(structure_tensor, sample_px, dim);
    float inv_lambda_min = sqrt(max(_principal_eigenvalue(sbar), 0.0)) + EPS;

    float eta_x = len_vx * inv_lambda_min;
    float eta_y = len_vy * inv_lambda_min;
    float eta_z = len_vz * inv_lambda_min;
    float eta_max_scalar = max(eta_x, max(eta_y, eta_z));

    InterlockedAdd(eta_n_total[gaussian_idx], 1u);
    if (eta_max_scalar > eta_high_threshold) InterlockedAdd(eta_n_high[gaussian_idx], 1u);
    else if (eta_max_scalar <= eta_low_threshold) InterlockedAdd(eta_n_low[gaussian_idx], 1u);
    InterlockedMax(eta_max_x[gaussian_idx], uint(max(eta_x, 0.0) * ETA_FIXED_SCALE));
    InterlockedMax(eta_max_y[gaussian_idx], uint(max(eta_y, 0.0) * ETA_FIXED_SCALE));
    InterlockedMax(eta_max_z[gaussian_idx], uint(max(eta_z, 0.0) * ETA_FIXED_SCALE));

    uint slot = probe_slot[gaussian_idx];
    if (slot >= max_splats) return;

    uint2 frame_dim_u = uint2(frame_dim);
    uint base = slot * PROBE_CELLS;

    // Basis vectors of W * R * diag(scale) in view space.
    float3 ax0 = float3(WRS[0][0], WRS[1][0], WRS[2][0]);
    float3 ax1 = float3(WRS[0][1], WRS[1][1], WRS[2][1]);
    float3 ax2 = float3(WRS[0][2], WRS[1][2], WRS[2][2]);

    [unroll]
    for (int gx = -1; gx <= 1; ++gx)
    {
        [unroll]
        for (int gy = -1; gy <= 1; ++gy)
        {
            [unroll]
            for (int gz = -1; gz <= 1; ++gz)
            {
                float3 p_vs = mean_vs + probe_radius * (float(gx) * ax0 + float(gy) * ax1 + float(gz) * ax2);
                if (p_vs.z <= 0.01) continue;
                float4 p_clip = mul(cam.proj_matrix, float4(p_vs, 1.0));
                if (p_clip.w <= 0.0) continue;
                float2 p_px = (p_clip.xy / p_clip.w * 0.5 + 0.5) * frame_dim;
                if (p_px.x < 0.0 || p_px.x >= frame_dim.x || p_px.y < 0.0 || p_px.y >= frame_dim.y) continue;

                float2 st_px = p_px * (float2(dim) / frame_dim);
                float3 psbar = _sample_structure_bilinear(structure_tensor, st_px, dim);
                float p_inv_lmin = sqrt(max(_principal_eigenvalue(psbar), 0.0)) + EPS;
                float3x3 pJ = projectionJacobian(p_vs, cam.proj_matrix, frame_dim);
                float3x3 pA = mul(pJ, WRS);
                float plx = pA[0][0] * pA[0][0] + pA[1][0] * pA[1][0] + COV_DILATION;
                float ply = pA[0][1] * pA[0][1] + pA[1][1] * pA[1][1] + COV_DILATION;
                float plz = pA[0][2] * pA[0][2] + pA[1][2] * pA[1][2] + COV_DILATION;
                float p_eta = sqrt(max(plx, max(ply, plz))) * p_inv_lmin;

                float3 lg = _sample_lossgrad_bilinear(dL_dC_texture, p_px, frame_dim_u);
                float gmag = lg.x + lg.y + lg.z;

                uint id = uint((gx + 1) * 9 + (gy + 1) * 3 + (gz + 1));
                uint packed = probe_seen_high[base + id];
                uint seen = (packed & 0xFFFFu) + 1u;
                uint high = (packed >> 16u) + (p_eta > eta_high_threshold ? 1u : 0u);
                if (seen <= 0xFFFFu)
                    probe_seen_high[base + id] = seen | (min(high, 0xFFFFu) << 16u);
                probe_lossgrad[base + id] += gmag;
            }
        }
    }
}
