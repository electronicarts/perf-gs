// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Shared Adam update helpers and penalty constants for adam.slang and fused_backward_adam.slang.

#ifndef ADAM_COMMON_SLANG
#define ADAM_COMMON_SLANG

static const float ENTROPY_PROB_CUTOFF = 1e-6;
static const float PENALTY_LIMIT = 10.0;
// Guards only a literal zero: SH-rest v is ~1e-12 (g ~ 1e-6), so a larger floor would crush the step.
static const float SH_V_FLOOR = 1e-15;

float adam_scalar(
    float param, float grad,
    inout float m, inout float v,
    float lr, float bc1, float bc2,
    float beta1, float beta2, float eps)
{
    m = beta1 * m + (1.0 - beta1) * grad;
    v = beta2 * v + (1.0 - beta2) * grad * grad;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    return param - lr * m_hat / (sqrt(v_hat) + eps);
}

float3 adam_vec3(float3 p, float3 g, inout float3 m, inout float3 v,
                 float lr, float bc1, float bc2,
                 float beta1, float beta2, float eps)
{
    return float3(
        adam_scalar(p.x, g.x, m.x, v.x, lr, bc1, bc2, beta1, beta2, eps),
        adam_scalar(p.y, g.y, m.y, v.y, lr, bc1, bc2, beta1, beta2, eps),
        adam_scalar(p.z, g.z, m.z, v.z, lr, bc1, bc2, beta1, beta2, eps)
    );
}

float4 adam_vec4(float4 p, float4 g, inout float4 m, inout float4 v,
                 float lr, float bc1, float bc2,
                 float beta1, float beta2, float eps)
{
    return float4(
        adam_scalar(p.x, g.x, m.x, v.x, lr, bc1, bc2, beta1, beta2, eps),
        adam_scalar(p.y, g.y, m.y, v.y, lr, bc1, bc2, beta1, beta2, eps),
        adam_scalar(p.z, g.z, m.z, v.z, lr, bc1, bc2, beta1, beta2, eps),
        adam_scalar(p.w, g.w, m.w, v.w, lr, bc1, bc2, beta1, beta2, eps)
    );
}

float decoupled_penalty(float raw, float lr, float penalty_grad, float v_post, float bc2, float eps)
{
    float inv_denom = 1.0 / (sqrt(v_post / bc2) + eps);
    return raw - lr * clamp(penalty_grad * inv_denom, -PENALTY_LIMIT, PENALTY_LIMIT);
}

#endif
