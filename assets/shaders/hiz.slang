// Compute Hi-Z conservative linear `(min_z, max_z)` depth pyramid in positive view-space meters.
// `copyDepthMain` linearizes full-resolution Standard-Z `[0, 1]` hardware depth into mip 0;
// `downsampleMain` reduces each mip to its coarser neighbor using conservative 2x2 (or 3x2 / 2x3 /
// 3x3 on odd source axes) min/max bounds.
//
// UV-indexing contract for downstream ray marchers and debug views:
// Because odd source axes (`W_src = 2 * W_dst + 1`) overlap 3 source texels `{2x, 2x + 1, 2x + 2}`
// per destination texel, mip `k` texel `x` conservatively covers the normalized UV interval
// `[x / W_k, (x + 1) / W_k]` (NOT `[x * 2^k, (x + 1) * 2^k)` in mip-0 pixels). Always index mip
// `k` via `min(int2(uv * float2(mip_width, mip_height)), int2(mip_width - 1, mip_height - 1))`,
// never `pixel >> k`.

struct HiZPushConstants {
    uint2 source_extent;
    uint2 target_extent;
    float clip_near;
    float clip_far;
    uint is_orthographic;
};

[[vk::push_constant]]
HiZPushConstants push;

// Bound to `d32_sfloat` hardware depth in `copyDepthMain` (`.x` channel) and to the previous
// `r32g32_sfloat` Hi-Z mip in `downsampleMain` (`.xy` channels).
[[vk::binding(0, 0)]]
Texture2D<float2> source_depth;

[[vk::binding(1, 0)]]
[[vk::image_format("rg32f")]]
RWTexture2D<float2> target_hiz;

float2 combineDepthBounds(float2 a, float2 b) {
    return float2(min(a.x, b.x), max(a.y, b.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void copyDepthMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 pixel = thread_id.xy;
    if (pixel.x >= push.target_extent.x || pixel.y >= push.target_extent.y) {
        return;
    }

    float raw_depth = source_depth.Load(int3(int2(pixel), 0)).x;
    // Cleared sky (`raw_depth == 1.0`, unreachable by geometry under `VK_COMPARE_OP_LESS`) is
    // encoded as the finite empty interval `(clip_far + 1.0, clip_near - 1.0)`: works for any
    // `clip_near < clip_far` (including orthographic `clip_near <= 0`), keeps `min`/`max`
    // reductions branchless on mixed silhouettes, and preserves `min_z > max_z` on all-sky tiles.
    if (raw_depth >= 1.0) {
        target_hiz[pixel] = float2(push.clip_far + 1.0, push.clip_near - 1.0);
        return;
    }

    // Exact inverse of `Mat4.orthographicVulkan` (linear) or `Mat4.perspectiveVulkan` (hyperbolic),
    // returning view-space depth in meters inside `[clip_near, clip_far)`.
    float linear_z = (push.is_orthographic != 0)
        ? lerp(push.clip_near, push.clip_far, raw_depth)
        : (push.clip_near * push.clip_far) /
            (push.clip_far - raw_depth * (push.clip_far - push.clip_near));
    target_hiz[pixel] = float2(linear_z, linear_z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 pixel = thread_id.xy;
    if (pixel.x >= push.target_extent.x || pixel.y >= push.target_extent.y) {
        return;
    }

    int2 base = int2(pixel * 2u);
    int2 max_coord = int2(push.source_extent) - 1;

    float2 d00 = source_depth.Load(int3(min(base + int2(0, 0), max_coord), 0));
    float2 d10 = source_depth.Load(int3(min(base + int2(1, 0), max_coord), 0));
    float2 d01 = source_depth.Load(int3(min(base + int2(0, 1), max_coord), 0));
    float2 d11 = source_depth.Load(int3(min(base + int2(1, 1), max_coord), 0));
    float2 bounds = combineDepthBounds(
        combineDepthBounds(d00, d10),
        combineDepthBounds(d01, d11)
    );

    // When a source axis is odd (> 1), `W_src = 2 * W_dst + 1`, so each target texel `x` spans
    // source texels `{2x, 2x + 1, 2x + 2}`. Sample the extra column/row/corner so coarse cells
    // conservatively enclose their entire normalized UV footprint.
    bool extra_x = ((push.source_extent.x & 1u) != 0u) && (push.source_extent.x > 1u);
    bool extra_y = ((push.source_extent.y & 1u) != 0u) && (push.source_extent.y > 1u);

    if (extra_x) {
        float2 d20 = source_depth.Load(int3(min(base + int2(2, 0), max_coord), 0));
        float2 d21 = source_depth.Load(int3(min(base + int2(2, 1), max_coord), 0));
        bounds = combineDepthBounds(bounds, combineDepthBounds(d20, d21));
    }

    if (extra_y) {
        float2 d02 = source_depth.Load(int3(min(base + int2(0, 2), max_coord), 0));
        float2 d12 = source_depth.Load(int3(min(base + int2(1, 2), max_coord), 0));
        bounds = combineDepthBounds(bounds, combineDepthBounds(d02, d12));
    }

    if (extra_x && extra_y) {
        float2 d22 = source_depth.Load(int3(min(base + int2(2, 2), max_coord), 0));
        bounds = combineDepthBounds(bounds, d22);
    }

    target_hiz[pixel] = bounds;
}
