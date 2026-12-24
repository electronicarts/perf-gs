// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// InstantGS (arXiv:2612.29510): estimate removal cost from the optimizer's
// second moment of the logit-opacity gradient. Rank only eligible survivors.
#include "../common/types.slang"
#include "../common/math.slang"

static const uint ACTION_KEEP = 0u;
static const uint ACTION_PRUNE = 3u;
static const uint INELIGIBLE = 0xffffffffu;
static const uint MIN_MOMENT_AGE = 8u;

[shader("compute")]
[numthreads(256, 1, 1)]
void scoreOptimizerPrune(
    uint3 dtid : SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> action,
    StructuredBuffer<uint> visibility_count,
    StructuredBuffer<uint> pre_count,
    RWStructuredBuffer<uint> keys,
    RWStructuredBuffer<uint> ids,
    uniform float beta2,
    uniform uint capacity)
{
    uint i = dtid.x;
    if (i >= min(pre_count[0], capacity)) return;
    uint key = INELIGIBLE;
#ifdef TRACK_OPACITY_MOMENT_AGE
    AdamState state = adam_state[i];
    float v = loadAdamMoments(state).opacity_v;
    if (action[i] == ACTION_KEEP && visibility_count[i] > 0u &&
        state.opacity_age >= MIN_MOMENT_AGE && v > 0.0 && isfinite(v))
    {
        // The age follows the state through compaction and Morton reordering,
        // and resets with opacity moments and new children.
        float corrected = v / (1.0 - pow(beta2, float(state.opacity_age)));
        float transmittance = 1.0 - sigmoid(gaussians[i].opacity);
        float score = corrected / max(transmittance * transmittance, 1e-6);
        if (isfinite(score)) key = asuint(score);
    }
#endif
    keys[i] = key;
    ids[i] = i;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void applyOptimizerPrune(
    uint3 dtid : SV_DispatchThreadID,
    StructuredBuffer<uint> sorted_keys,
    StructuredBuffer<uint> sorted_ids,
    StructuredBuffer<uint> pre_count,
    RWStructuredBuffer<uint> action,
    RWStructuredBuffer<uint> density_counters,
    uniform float prune_fraction,
    uniform uint capacity)
{
    uint rank = dtid.x;
    uint count = min(pre_count[0], capacity);
    uint target = uint(float(count) * prune_fraction);
    if (rank >= target) return;
    bool remove = sorted_keys[rank] != INELIGIBLE;
    if (remove) action[sorted_ids[rank]] = ACTION_PRUNE;
    uint removed = WaveActiveCountBits(remove);
    if (WaveIsFirstLane() && removed > 0u)
        InterlockedAdd(density_counters[1], removed);
}
