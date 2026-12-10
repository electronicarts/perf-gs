#include "rasterize/tile_binned/splat_tiles.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void compareTileWalks(uint3 dtid : SV_DispatchThreadID,
                      StructuredBuffer<uint> mask,
                      RWStructuredBuffer<uint> result)
{
    uint gid = dtid.x;
    if (gid >= 16u * 65u) return;
    uint shape = gid / 65u;
    uint nth = gid % 65u;
    BlendData b;
    b.mean = float2(12.0 + float(shape % 4u) * 13.0,
                    12.0 + float(shape / 4u) * 13.0);
    b.conic = shape % 2u == 0u ? float3(0.006, 0.0, 0.03) : float3(0.03, 0.0, 0.006);
    b.amplitude = 0.8;
    b.color = float3(0.0);
    b.opacity = 0.0;
    SplatTiles tiles;
    if (!SplatTiles.make(b, float2(64.0, 64.0), tiles)) return;
    uint2 dense, filtered, unused;
    uint dense_count = tiles.walkDense(0xffffffffu, unused);
    uint mask_count = tiles.walkMasked(0xffffffffu, unused, mask, 8u);
    tiles.walkDense(nth, dense);
    tiles.walkMasked(nth, filtered, mask, 8u);
    result[gid * 4u] = dense_count;
    result[gid * 4u + 1u] = dense.y * 8u + dense.x;
    result[gid * 4u + 2u] = mask_count;
    result[gid * 4u + 3u] = filtered.y * 8u + filtered.x;
}
