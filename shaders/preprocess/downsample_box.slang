// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Exact area-weighted box downsample for progressive-resolution target caches on GPU.

[shader("compute")]
[numthreads(16, 16, 1)]
void downsampleBox(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> src_tex,
    RWTexture2D<float4> dst_tex,
    uniform uint2 src_dim,
    uniform uint2 dst_dim,
    uniform uint keep_alpha)
{
    uint2 p = dtid.xy;
    if (p.x >= dst_dim.x || p.y >= dst_dim.y) return;

    float sx = float(src_dim.x) / float(dst_dim.x);
    float sy = float(src_dim.y) / float(dst_dim.y);
    float x0 = float(p.x) * sx;
    float x1 = float(p.x + 1u) * sx;
    float y0 = float(p.y) * sy;
    float y1 = float(p.y + 1u) * sy;

    int ix0 = max(0, int(floor(x0)));
    int ix1 = min(int(src_dim.x) - 1, int(ceil(x1)) - 1);
    int iy0 = max(0, int(floor(y0)));
    int iy1 = min(int(src_dim.y) - 1, int(ceil(y1)) - 1);

    float4 sum = float4(0.0);
    float wsum = 0.0;
    for (int y = iy0; y <= iy1; ++y)
    {
        float wy = min(float(y + 1), y1) - max(float(y), y0);
        if (wy <= 0.0) continue;
        for (int x = ix0; x <= ix1; ++x)
        {
            float wx = min(float(x + 1), x1) - max(float(x), x0);
            if (wx <= 0.0) continue;
            float w = wx * wy;
            sum += src_tex[uint2(uint(x), uint(y))] * w;
            wsum += w;
        }
    }
    float4 out_val = (wsum > 0.0) ? (sum / wsum) : float4(0.0);
    if (keep_alpha == 0u)
        out_val.a = 1.0;
    dst_tex[p] = out_val;
}
