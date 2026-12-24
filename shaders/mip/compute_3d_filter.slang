// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../primitives/gaussian/project.slang"

// One thread per gaussian, cooperatively staging camera chunks into groupshared memory.
// Eliminates redundant global CameraData loads (128x fewer per chunk) and per-splat reductions.
static const uint MIP_GROUP_SIZE = 128u;
static const uint MIP_CAM_TILE = 64u;
static const uint MIP_DISPATCH_WIDTH = 65535u;

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareMipFilterArgs(
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> dispatch_args,
    RWStructuredBuffer<uint> previous_count,
    uniform uint max_splats)
{
    uint count = min(num_gaussians_counter[0], max_splats);
    uint old_count = previous_count[0];
    previous_count[0] = count;
    previous_count[1] = max(old_count, count);
    uint groups = max((count + MIP_GROUP_SIZE - 1u) / MIP_GROUP_SIZE, 1u);
    dispatch_args[0] = min(groups, MIP_DISPATCH_WIDTH);
    dispatch_args[1] = (groups + MIP_DISPATCH_WIDTH - 1u) / MIP_DISPATCH_WIDTH;
    dispatch_args[2] = 1u;
    uint clear_count = old_count > count ? old_count - count : 0u;
    uint clear_groups = max((clear_count + 255u) / 256u, 1u);
    dispatch_args[3] = min(clear_groups, MIP_DISPATCH_WIDTH);
    dispatch_args[4] = (clear_groups + MIP_DISPATCH_WIDTH - 1u) / MIP_DISPATCH_WIDTH;
    dispatch_args[5] = 1u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearMipFilterTail(
    uint3 group_id: SV_GroupID,
    uint3 thread_id: SV_GroupThreadID,
    StructuredBuffer<uint> previous_count,
    RWStructuredBuffer<float> filter_3D)
{
    uint i = previous_count[0] + (group_id.x + group_id.y * MIP_DISPATCH_WIDTH)
             * 256u + thread_id.x;
    if (i < previous_count[1]) filter_3D[i] = 0.0;
}

groupshared CameraData s_cams[MIP_CAM_TILE];

[shader("compute")]
[numthreads(MIP_GROUP_SIZE, 1, 1)]
void computeMip3DFilter(
    uint3 group_id: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> cameras,
    RWStructuredBuffer<float> filter_3D,     // [max_splats], output
    uniform uint num_cameras,
    uniform float filter_coef,               // sqrt(0.2) / max_focal
    uniform uint max_splats)
{
    uint lane = gtid.x;
    uint group_linear = group_id.x + group_id.y * MIP_DISPATCH_WIDTH;
    uint gid = group_linear * MIP_GROUP_SIZE + lane;
    uint live = min(num_gaussians_counter[0], max_splats);
    bool active = (gid < live);
    float3 mean = active ? gaussians[gid].mean : float3(0.0);

    float min_z = 1e30;
    bool any_valid = false;

    for (uint base = 0u; base < num_cameras; base += MIP_CAM_TILE)
    {
        uint tile_n = min(MIP_CAM_TILE, num_cameras - base);
        if (lane < tile_n)
            s_cams[lane] = cameras[base + lane];
        GroupMemoryBarrierWithGroupSync();

        if (active)
        {
            for (uint i = 0u; i < tile_n; ++i)
            {
                CameraData cam = s_cams[i];
                float3 vs;
                float2 px;
                float clip_w;
                projectMeanToPixel(mean, cam.view_matrix, cam.proj_matrix, cam.image_size, vs, px, clip_w);
                float z = vs.z;
                if (z <= 0.2)
                    continue;
                float W = cam.image_size.x;
                float H = cam.image_size.y;
                if (px.x >= -0.15 * W && px.x <= 1.15 * W &&
                    px.y >= -0.15 * H && px.y <= 1.15 * H)
                {
                    min_z = min(min_z, z);
                    any_valid = true;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active)
    {
        // A gaussian seen by no view needs no low-pass (and is a prune candidate).
        filter_3D[gid] = any_valid ? (min_z * filter_coef) : 0.0;
    }
}
