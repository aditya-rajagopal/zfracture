// Hi-Z tiled deferred analytical point lights (unshadowed and screen-space shadowed), additively
// blended onto `hdr_image` after Hi-Z and before Radiance Cascades GI.
//
// 1. `cullTilesMain` (compute, 1 thread per Hi-Z mip-3 8x8 tile): reads the tile's conservative
//    `(min_z, max_z)` depth bounds in one load, builds the view-space tile AABB, and writes a
//    bitmask of intersecting unshadowed (<= 256) and shadowed (<= 4) lights.
// 2. `traceShadowsMain` (compute, half-res `rgba8_unorm` mask, one channel per shadowed light):
//    marches the conservative Hi-Z pyramid with mip-0 contact precision and a mip-1 far tail to
//    cut ray count 4x while staying crisp on walls, pillars, and character limbs.
// 3. `shadeVertexMain` + `shadeFragmentMain` (one fullscreen triangle, additive RGB blend):
//    evaluates all unshadowed lights plus the shadowed lights using a depth-and-normal bilateral
//    upsample of the half-res shadow mask, keeping the hot shading pass pure ALU.

struct PointLightFrameUniforms {
    column_major float4x4 view_matrix;
    column_major float4x4 inverse_view_matrix;
    column_major float4x4 projection_matrix;
    float3 camera_position;
    float occluder_thickness;
    uint2 screen_extent;
    uint2 tile_extent;
    uint2 shadow_mask_extent;
    uint unshadowed_count;
    uint shadowed_count;
    uint tile_hiz_mip;
    uint hiz_mip_max;
    uint is_orthographic;
    uint _pad0;
};

struct GPUPointLight {
    float3 position;
    // 1 for `PointLight3D.Mode.fill`: diffuse only, and it also lights metal.
    uint is_fill;
    // Linear RGB pre-multiplied by `intensity` on the CPU.
    float3 radiance;
    float inv_radius_sq;
    // Pre-transformed into camera view space on the CPU for 3-op sphere-vs-AABB tile culling.
    float3 view_position;
    float radius_sq;
    // World-space ground rectangle the light is clipped to; huge when it is not clipped.
    float2 room_min_xz;
    float2 room_max_xz;
};

struct PointLightTileMask {
    uint4 unshadowed_lo;
    uint4 unshadowed_hi;
    uint shadowed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[[vk::binding(0, 0)]]
ConstantBuffer<PointLightFrameUniforms> frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GPUPointLight> lights;

[[vk::binding(2, 0)]]
Texture2D<float2> hiz_texture;

[[vk::binding(3, 0)]]
RWStructuredBuffer<PointLightTileMask> tile_masks_write;

[[vk::binding(4, 0)]]
StructuredBuffer<PointLightTileMask> tile_masks_read;

// `.w` is roughness; `mesh.slang` negates it on materials with `cast_shadows == false`.
[[vk::binding(5, 0)]]
Texture2D<float4> normal_roughness_texture;

[[vk::binding(6, 0)]]
Texture2D<float4> albedo_ao_texture;

[[vk::binding(7, 0)]]
Texture2D<float> metallic_texture;

[[vk::binding(8, 0)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> shadow_mask_write;

[[vk::binding(9, 0)]]
Texture2D<float4> shadow_mask_read;

struct FullscreenVertexOutput {
    float4 position : SV_Position;
};

struct SurfaceSample {
    float3 world_position;
    float3 normal;
    float3 view_dir;
    float3 diffuse_albedo_over_pi;
    float3 fill_albedo_over_pi;
    float3 f0;
    float alpha;
    float n_dot_v;
    float linear_z;
    float occlusion;
};

static const float pi = 3.14159265359;
// Matches `mesh.slang`: keeps sharp metallic glints well below fp16 overflow before AgX and bloom.
static const float specular_highlight_max = 16384.0;
// Softens the `1 / d^2` singularity near `d = 0` so wall-mounted torches and fireflies do not blow
// out adjacent brick faces while still reaching across rooms to cast readable shadows.
static const float attenuation_softness_sq = 1.0;
// Small physical emitter radius (meters) used for energy-conserving sphere-light roughness
// widening so wet floors and marble get stable glossy highlights instead of 1-pixel specular
// sparkles that alias and strobe Radiance Cascades during camera motion.
static const float specular_source_radius_meters = 0.16;
// Skip screen-space shadow raymarching when a light's unshadowed peak radiance (without `n_dot_l`,
// so normal-mapped bumps and grazing specular on near-edge-on faces still trace) is already below
// ~1/255 in post-exposure diffuse sRGB.
static const float shadow_ray_irradiance_threshold = 0.002;
// Hard iteration bound for hierarchical Hi-Z DDA traversal (typical rays finish in 10-16 taps).
static const uint shadow_dda_iterations_max = 36u;
// Keep full-res mip-0 silhouette precision within 48 px of the receiver for crisp contacts, then
// stop descending at mip 1 (2x2) further along long rays to trim worst-case SIMD warp tail cost.
static const float shadow_far_mip1_pixels = 48.0;
// Ignore occluder depth samples within 0.38 m of the light origin (its own flame cube and sconce
// bracket) so mounted torches never cast screen-space self-shadows onto nearby walls behind them.
static const float shadow_self_occluder_radius_sq = 0.38 * 0.38;

// Matches `PointLight3D.RoomBounds.fade_meters`.
static const float room_fade_meters = 0.5;

float3 reconstructViewPosition(float2 uv, float linear_z) {
    float2 ndc = uv * 2.0 - 1.0;
    if (frame.is_orthographic != 0u) {
        float vx = (ndc.x - frame.projection_matrix[0][3]) / frame.projection_matrix[0][0];
        float vy = (ndc.y - frame.projection_matrix[1][3]) / frame.projection_matrix[1][1];
        return float3(vx, vy, -linear_z);
    }
    float vx = (ndc.x * linear_z) / frame.projection_matrix[0][0];
    float vy = (ndc.y * linear_z) / frame.projection_matrix[1][1];
    return float3(vx, vy, -linear_z);
}

bool isLightSelfOccluder(float2 uv, float depth, float3 light_view_position) {
    float3 occluder_view = reconstructViewPosition(uv, depth);
    float3 delta = occluder_view - light_view_position;
    return dot(delta, delta) < shadow_self_occluder_radius_sq;
}

bool pixelCastsShadow(int2 pixel) {
    // Sky pixels clear to 0.0 and `mesh.slang` clamps roughness to `>= 0.04`, so strictly `> 0.0`
    // excludes both sky and `cast_shadows == false` (stored negative).
    return normal_roughness_texture.Load(int3(pixel, 0)).w > 0.0;
}

// Nearest shadow-casting depth inside a mip 0 or mip 1 cell with Hi-Z bounds `depth_range`.
// Those bounds also include geometry with `cast_shadows == false` (e.g. fireflies). In a cell of
// nearly uniform depth one casting pixel speaks for all of them, which keeps the common case at
// one extra load. A cell with a depth edge may be casting floor behind the rim of a firefly, so
// its pixels are read one by one. Returns a depth behind everything if nothing casts.
float shadowCasterMinDepth(int2 cell, uint mip, float2 inv_mip_size, float2 depth_range) {
    static const float depth_none = 1e30;
    static const float uniform_depth_span_max = 0.05;
    if (mip == 0u) {
        return pixelCastsShadow(cell) ? depth_range.x : depth_none;
    }

    int2 pixel_max = int2(frame.screen_extent) - 1;
    bool uniform_depth = depth_range.y - depth_range.x < uniform_depth_span_max;
    if (uniform_depth) {
        int2 pixel_center = clamp(
            int2((float2(cell) + 0.5) * inv_mip_size * float2(frame.screen_extent)),
            int2(0, 0),
            pixel_max
        );
        if (pixelCastsShadow(pixel_center)) {
            return depth_range.x;
        }
    }

    // Match `hiz.slang`'s `downsampleMain` footprint: odd axes reduce 3 source texels per cell.
    int2 base = cell * 2;
    int span_x = ((frame.screen_extent.x & 1u) != 0u && frame.screen_extent.x > 1u) ? 3 : 2;
    int span_y = ((frame.screen_extent.y & 1u) != 0u && frame.screen_extent.y > 1u) ? 3 : 2;
    float caster_depth_min = depth_none;
    for (int dy = 0; dy < span_y; ++dy) {
        for (int dx = 0; dx < span_x; ++dx) {
            int2 pixel = min(base + int2(dx, dy), pixel_max);
            if (pixelCastsShadow(pixel)) {
                caster_depth_min = min(caster_depth_min, hiz_texture.Load(int3(pixel, 0)).x);
            }
        }
    }
    return caster_depth_min;
}

float loadValidDepth(int2 pixel, int2 pixel_max) {
    if (pixel.x < 0 || pixel.y < 0 || pixel.x > pixel_max.x || pixel.y > pixel_max.y) {
        return 1e30;
    }
    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    return (depth_range.x > depth_range.y) ? 1e30 : depth_range.x;
}

// World-space face normal rebuilt from depth, using the smaller step on each axis so silhouettes
// do not blend two surfaces. The shadow trace needs this instead of the normal-mapped G-Buffer
// normal: on rough maps such as mud, bumps facing away from a light would store full shadow in
// the half-res mask and darken the lit pixels upsampled from it.
float3 faceNormalFromDepth(int2 pixel, float2 uv, float linear_z, float3 fallback) {
    float2 texel = 1.0 / float2(frame.screen_extent);
    int2 pixel_max = int2(frame.screen_extent) - 1;
    float z_left = loadValidDepth(pixel - int2(1, 0), pixel_max);
    float z_right = loadValidDepth(pixel + int2(1, 0), pixel_max);
    float z_above = loadValidDepth(pixel - int2(0, 1), pixel_max);
    float z_below = loadValidDepth(pixel + int2(0, 1), pixel_max);

    float dz_left = abs(linear_z - z_left);
    float dz_right = abs(z_right - linear_z);
    float dz_above = abs(linear_z - z_above);
    float dz_below = abs(z_below - linear_z);
    // Reject axes where both neighbors are sky, off-screen, or across a silhouette jump.
    float dz_max = max(0.25, 0.04 * linear_z);
    if (min(dz_left, dz_right) > dz_max || min(dz_above, dz_below) > dz_max) {
        return fallback;
    }

    float3 center = reconstructViewPosition(uv, linear_z);
    float3 step_x = dz_right < dz_left
        ? reconstructViewPosition(uv + float2(texel.x, 0.0), z_right) - center
        : center - reconstructViewPosition(uv - float2(texel.x, 0.0), z_left);
    float3 step_y = dz_below < dz_above
        ? reconstructViewPosition(uv + float2(0.0, texel.y), z_below) - center
        : center - reconstructViewPosition(uv - float2(0.0, texel.y), z_above);

    float3 normal = cross(step_x, step_y);
    float length_sq = dot(normal, normal);
    if (length_sq < 1e-20) {
        return fallback;
    }
    normal *= rsqrt(length_sq);
    float3 view_ray = (frame.is_orthographic != 0u) ? float3(0.0, 0.0, -1.0) : center;
    normal = dot(normal, view_ray) > 0.0 ? -normal : normal;
    return mul(frame.inverse_view_matrix, float4(normal, 0.0)).xyz;
}

bool sphereIntersectsAABB(float3 center, float radius_sq, float3 aabb_min, float3 aabb_max) {
    float3 clamped = clamp(center, aabb_min, aabb_max);
    float3 delta = center - clamped;
    return dot(delta, delta) <= radius_sq;
}

// One thread per Hi-Z mip-3 (8x8) tile. Follows `hiz.slang`'s UV-indexing contract: texel
// `(tx, ty)` in mip `tile_hiz_mip` conservatively bounds `[tx/W, (tx+1)/W] x [ty/H, (ty+1)/H]`.
[shader("compute")]
[numthreads(8, 8, 1)]
void cullTilesMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 tile = thread_id.xy;
    if (tile.x >= frame.tile_extent.x || tile.y >= frame.tile_extent.y) {
        return;
    }

    uint tile_index = tile.y * frame.tile_extent.x + tile.x;
    PointLightTileMask mask;
    mask.unshadowed_lo = uint4(0u, 0u, 0u, 0u);
    mask.unshadowed_hi = uint4(0u, 0u, 0u, 0u);
    mask.shadowed = 0u;
    mask._pad0 = 0u;
    mask._pad1 = 0u;
    mask._pad2 = 0u;

    float2 depth_range = hiz_texture.Load(int3(int2(tile), int(frame.tile_hiz_mip)));
    // `hiz.slang` encodes all-sky tiles as `min_z > max_z`.
    if (depth_range.x > depth_range.y) {
        tile_masks_write[tile_index] = mask;
        return;
    }

    float2 inv_tile_extent = 1.0 / float2(frame.tile_extent);
    float2 ndc_min = (float2(tile) * inv_tile_extent) * 2.0 - 1.0;
    float2 ndc_max = (float2(tile + 1u) * inv_tile_extent) * 2.0 - 1.0;
    float min_z = depth_range.x;
    float max_z = depth_range.y;

    float3 aabb_min;
    float3 aabb_max;
    if (frame.is_orthographic != 0u) {
        float vx0 = (ndc_min.x - frame.projection_matrix[0][3]) / frame.projection_matrix[0][0];
        float vx1 = (ndc_max.x - frame.projection_matrix[0][3]) / frame.projection_matrix[0][0];
        float vy0 = (ndc_min.y - frame.projection_matrix[1][3]) / frame.projection_matrix[1][1];
        float vy1 = (ndc_max.y - frame.projection_matrix[1][3]) / frame.projection_matrix[1][1];
        aabb_min = float3(min(vx0, vx1), min(vy0, vy1), -max_z);
        aabb_max = float3(max(vx0, vx1), max(vy0, vy1), -min_z);
    } else {
        float inv_px = 1.0 / frame.projection_matrix[0][0];
        float inv_py = 1.0 / frame.projection_matrix[1][1];
        float xn0 = ndc_min.x * min_z * inv_px;
        float xn1 = ndc_max.x * min_z * inv_px;
        float xf0 = ndc_min.x * max_z * inv_px;
        float xf1 = ndc_max.x * max_z * inv_px;
        float yn0 = ndc_min.y * min_z * inv_py;
        float yn1 = ndc_max.y * min_z * inv_py;
        float yf0 = ndc_min.y * max_z * inv_py;
        float yf1 = ndc_max.y * max_z * inv_py;
        aabb_min = float3(
            min(min(xn0, xn1), min(xf0, xf1)),
            min(min(yn0, yn1), min(yf0, yf1)),
            -max_z
        );
        aabb_max = float3(
            max(max(xn0, xn1), max(xf0, xf1)),
            max(max(yn0, yn1), max(yf0, yf1)),
            -min_z
        );
    }

    uint4 lo = uint4(0u, 0u, 0u, 0u);
    uint4 hi = uint4(0u, 0u, 0u, 0u);
    for (uint index = 0u; index < frame.unshadowed_count; ++index) {
        GPUPointLight light = lights[index];
        if (sphereIntersectsAABB(light.view_position, light.radius_sq, aabb_min, aabb_max)) {
            uint bit = 1u << (index & 31u);
            uint word = index >> 5u;
            if (word < 4u) {
                lo |= uint4(
                    word == 0u ? bit : 0u,
                    word == 1u ? bit : 0u,
                    word == 2u ? bit : 0u,
                    word == 3u ? bit : 0u
                );
            } else {
                hi |= uint4(
                    word == 4u ? bit : 0u,
                    word == 5u ? bit : 0u,
                    word == 6u ? bit : 0u,
                    word == 7u ? bit : 0u
                );
            }
        }
    }

    uint shadow_bits = 0u;
    uint shadow_base = frame.unshadowed_count;
    for (uint index = 0u; index < frame.shadowed_count; ++index) {
        GPUPointLight light = lights[shadow_base + index];
        if (sphereIntersectsAABB(light.view_position, light.radius_sq, aabb_min, aabb_max)) {
            shadow_bits |= (1u << index);
        }
    }

    mask.unshadowed_lo = lo;
    mask.unshadowed_hi = hi;
    mask.shadowed = shadow_bits;
    tile_masks_write[tile_index] = mask;
}

// Hierarchical Hi-Z `(min_z, max_z)` 2D DDA from the shaded point toward the light.
// Open-floor spans skip 8x8..32x32 blocks in one tap, solid walls terminate immediately at coarse
// mips, contact edges descend to mip 0 within `shadow_far_mip1_pixels`, and far shadow edges stop
// at mip 1 (2x2) to trim worst-case SIMD warp tail latency.
float traceScreenSpaceShadow(
    float linear_z,
    float3 world_position,
    float3 world_normal,
    float3 light_dir,
    float light_distance,
    float3 light_view_position
) {
    float end_margin = min(0.40, light_distance * 0.30);
    float march_distance = light_distance - end_margin;
    if (march_distance <= 0.03) {
        return 1.0;
    }

    float normal_bias = clamp(0.035 + 0.004 * linear_z, 0.035, 0.14);
    float3 ray_start_world = world_position + world_normal * normal_bias;
    float3 ray_end_world = ray_start_world + light_dir * march_distance;

    float3 ray_start_view = mul(frame.view_matrix, float4(ray_start_world, 1.0)).xyz;
    float3 ray_end_view = mul(frame.view_matrix, float4(ray_end_world, 1.0)).xyz;

    // Keep perspective rays strictly in front of the camera so `clip.w` never flips sign.
    if (frame.is_orthographic == 0u) {
        if (ray_start_view.z > -0.05) {
            return 1.0;
        }
        if (ray_end_view.z > -0.05) {
            float clip_t = (-0.05 - ray_start_view.z) / (ray_end_view.z - ray_start_view.z);
            ray_end_view = lerp(ray_start_view, ray_end_view, saturate(clip_t));
        }
    }

    float4 start_clip = mul(frame.projection_matrix, float4(ray_start_view, 1.0));
    float4 end_clip = mul(frame.projection_matrix, float4(ray_end_view, 1.0));
    float2 start_uv = (start_clip.xy / start_clip.w) * 0.5 + 0.5;
    float2 end_uv = (end_clip.xy / end_clip.w) * 0.5 + 0.5;
    if (any(start_uv < 0.0) || any(start_uv >= 1.0)) {
        return 1.0;
    }

    // Rational depth interpolation `z(s) = lerp(zq0, zq1, s) / lerp(q0, q1, s)` is exact in screen
    // space for both perspective (`clip.w = linear_z`) and orthographic (`clip.w = 1`) projections.
    float start_q = 1.0 / start_clip.w;
    float end_q = 1.0 / end_clip.w;
    float start_zq = (-ray_start_view.z) * start_q;
    float end_zq = (-ray_end_view.z) * end_q;

    // Clip the 2D screen ray to `[1e-5, 1 - 1e-5]^2` before entering the DDA loop so off-screen
    // lights keep accurate pixel lengths and need no bounds checks inside the loop.
    float2 delta_uv = end_uv - start_uv;
    bool has_dx = abs(delta_uv.x) > 1e-7;
    bool has_dy = abs(delta_uv.y) > 1e-7;
    float s_clip = 1.0;
    if (has_dx) {
        float limit_x = delta_uv.x > 0.0 ? (1.0 - 1e-5) : 1e-5;
        s_clip = min(s_clip, (limit_x - start_uv.x) / delta_uv.x);
    }
    if (has_dy) {
        float limit_y = delta_uv.y > 0.0 ? (1.0 - 1e-5) : 1e-5;
        s_clip = min(s_clip, (limit_y - start_uv.y) / delta_uv.y);
    }
    if (s_clip <= 0.0) {
        return 1.0;
    }
    delta_uv *= s_clip;
    end_q = lerp(start_q, end_q, s_clip);
    end_zq = lerp(start_zq, end_zq, s_clip);

    float screen_ray_pixels = length(delta_uv * float2(frame.screen_extent));
    if (screen_ray_pixels < 2.0) {
        return 1.0;
    }

    has_dx = abs(delta_uv.x) > 1e-7;
    has_dy = abs(delta_uv.y) > 1e-7;
    float inv_du = has_dx ? (1.0 / delta_uv.x) : 0.0;
    float inv_dv = has_dy ? (1.0 / delta_uv.y) : 0.0;
    float step_x = delta_uv.x >= 0.0 ? 1.0 : 0.0;
    float step_y = delta_uv.y >= 0.0 ? 1.0 : 0.0;

    // Top-down isometric walls (~2.6-3.1 m tall at ~50 deg pitch) sit up to ~4.0 m closer to the
    // camera than a floor ray passing behind their base.
    float thickness = max(frame.occluder_thickness * 5.2, 4.0);
    float solid_thickness = thickness * 0.88;
    uint far_min_mip = min(1u, frame.hiz_mip_max);

    float s = min(2.0 / screen_ray_pixels, 1.0);
    uint mip = min(2u, frame.hiz_mip_max);
    uint clear_streak = 0u;
    float occlusion = 0.0;

    for (uint iter = 0u; iter < shadow_dda_iterations_max && s < 1.0; ++iter) {
        uint min_mip = (s * screen_ray_pixels > shadow_far_mip1_pixels) ? far_min_mip : 0u;
        mip = max(mip, min_mip);

        float2 sample_uv = start_uv + delta_uv * s;
        uint2 mip_extent = max(uint2(1u, 1u), frame.screen_extent >> mip);
        float2 mip_size = float2(mip_extent);
        float2 inv_mip_size = 1.0 / mip_size;
        int2 cell = clamp(int2(sample_uv * mip_size), int2(0, 0), int2(mip_extent) - 1);

        float sx_next = has_dx
            ? ((float(cell.x) + step_x) * inv_mip_size.x - start_uv.x) * inv_du
            : 2.0;
        float sy_next = has_dy
            ? ((float(cell.y) + step_y) * inv_mip_size.y - start_uv.y) * inv_dv
            : 2.0;
        float s_exit = max(min(min(sx_next, sy_next), 1.0), s + 1e-4);

        float z_enter = lerp(start_zq, end_zq, s) / lerp(start_q, end_q, s);
        float z_exit = lerp(start_zq, end_zq, s_exit) / lerp(start_q, end_q, s_exit);
        float ray_min_z = min(z_enter, z_exit);
        float ray_max_z = max(z_enter, z_exit);

        float2 depth_range = hiz_texture.Load(int3(cell, int(mip)));
        float min_gap = 0.05 + 0.004 * max(ray_max_z, 0.0);

        if (depth_range.x > depth_range.y ||
            ray_max_z <= depth_range.x + min_gap ||
            ray_min_z >= depth_range.y + thickness)
        {
            s = s_exit + 1e-5;
            clear_streak += 1u;
            if (clear_streak >= 2u && mip < frame.hiz_mip_max) {
                mip += 1u;
                clear_streak = 0u;
            }
        } else if (mip == min_mip) {
            // Do not early-out to full shadow on coarse mips (`mip > min_mip`): sky collapses to
            // the `(min, max)` identity in Hi-Z, and non-casters or light self-occluders can share
            // a coarse cell with a casting pixel at the centre. Descend to `min_mip` first.
            float ray_z = 0.5 * (z_enter + z_exit);
            float occluder_z = depth_range.x;
            // Test `depth_range.y < thickness` so a close non-casting foreground pixel cannot mask
            // a real shadow-casting wall deeper in the same mip-1 cell.
            if (ray_z - occluder_z > min_gap && ray_z - depth_range.y < thickness) {
                occluder_z = shadowCasterMinDepth(cell, mip, inv_mip_size, depth_range);
            }
            float delta = ray_z - occluder_z;
            if (delta > min_gap && delta < thickness &&
                !isLightSelfOccluder((float2(cell) + 0.5) * inv_mip_size, occluder_z,
                    light_view_position))
            {
                float entry = smoothstep(min_gap, min_gap + 0.04, delta);
                float exit_fade = 1.0 - smoothstep(solid_thickness, thickness, delta);
                occlusion = max(occlusion, entry * exit_fade);
                if (occlusion >= 0.99) {
                    return 0.0;
                }
            }
            s = s_exit + 1e-5;
            clear_streak += 1u;
            if (clear_streak >= 2u && mip < frame.hiz_mip_max) {
                mip += 1u;
                clear_streak = 0u;
            }
        } else {
            mip -= 1u;
            clear_streak = 0u;
        }
    }

    // If a grazing ray across a sloped wall face exhausts the DDA budget before reaching the
    // light, sweep the remaining `[s, 1.0]` span on mip 1 so rays never fail open through walls.
    if (s < 1.0) {
        uint fallback_mip = min(1u, frame.hiz_mip_max);
        uint2 fallback_extent = max(uint2(1u, 1u), frame.screen_extent >> fallback_mip);
        float2 fallback_size = float2(fallback_extent);
        float2 inv_fallback_size = 1.0 / fallback_size;
        int2 fallback_max = int2(fallback_extent) - 1;
        float remaining = 1.0 - s;
        for (uint step = 1u; step <= 8u; ++step) {
            float sk = s + remaining * (float(step) * 0.125);
            float2 sample_uv = start_uv + delta_uv * sk;
            int2 cell = clamp(int2(sample_uv * fallback_size), int2(0, 0), fallback_max);
            float2 depth_range = hiz_texture.Load(int3(cell, int(fallback_mip)));
            if (depth_range.x > depth_range.y) {
                continue;
            }
            float rz = lerp(start_zq, end_zq, sk) / lerp(start_q, end_q, sk);
            float min_gap = 0.05 + 0.004 * max(rz, 0.0);
            float occluder_z = depth_range.x;
            if (rz - occluder_z > min_gap) {
                occluder_z = shadowCasterMinDepth(
                    cell,
                    fallback_mip,
                    inv_fallback_size,
                    depth_range
                );
            }
            float delta = rz - occluder_z;
            if (delta > min_gap && delta < thickness &&
                !isLightSelfOccluder((float2(cell) + 0.5) * inv_fallback_size, occluder_z,
                    light_view_position))
            {
                return 0.0;
            }
        }
    }

    return 1.0 - occlusion;
}

float evaluateLightVisibility(
    GPUPointLight light,
    float3 world_position,
    float3 normal,
    float linear_z
) {
    float3 to_light = light.position - world_position;
    float dist_sq = dot(to_light, to_light);
    if (dist_sq >= light.radius_sq || dist_sq <= 1e-8) {
        return 1.0;
    }

    float inv_dist = rsqrt(dist_sq);
    float3 light_dir = to_light * inv_dist;
    float n_dot_l = dot(normal, light_dir);
    if (n_dot_l <= 0.0) {
        // Back-facing pixels receive zero direct light; storing 0 prevents bright bleeding into
        // adjacent floor shadows at wall corners before normal-weighted bilateral rejection.
        return 0.0;
    }

    float ratio_sq = dist_sq * light.inv_radius_sq;
    float window = saturate(1.0 - ratio_sq * ratio_sq);
    float attenuation = (window * window) / (dist_sq + attenuation_softness_sq);
    float peak_radiance = max(light.radiance.r, max(light.radiance.g, light.radiance.b));
    // Omit `n_dot_l` here: `normal` is the flat geometric face normal, so near-edge-on walls would
    // skip tracing and leak unshadowed light onto normal-mapped bumps and grazing specular.
    if (peak_radiance * attenuation < shadow_ray_irradiance_threshold) {
        return 1.0;
    }

    return traceScreenSpaceShadow(
        linear_z,
        world_position,
        normal,
        light_dir,
        dist_sq * inv_dist,
        light.view_position
    );
}

// Half-resolution 4-channel shadow mask (`rgba8_unorm`), one channel per shadowed light. Each
// half-res `(hx, hy)` traces from full-res pixel `min(2 * (hx, hy), screen_extent - 1)` so the
// bilateral upsampler can reuse full-res Hi-Z depth and G-Buffer normals without extra buffers.
[shader("compute")]
[numthreads(8, 8, 1)]
void traceShadowsMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 half_pixel = thread_id.xy;
    if (half_pixel.x >= frame.shadow_mask_extent.x ||
        half_pixel.y >= frame.shadow_mask_extent.y)
    {
        return;
    }

    int2 full_pixel = min(int2(half_pixel * 2u), int2(frame.screen_extent) - 1);
    float2 uv = (float2(full_pixel) + 0.5) / float2(frame.screen_extent);
    uint2 tile = min(uint2(uv * float2(frame.tile_extent)), frame.tile_extent - 1u);
    uint shadow_bits = tile_masks_read[tile.y * frame.tile_extent.x + tile.x].shadowed;
    if (shadow_bits == 0u) {
        shadow_mask_write[half_pixel] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float2 depth_range = hiz_texture.Load(int3(full_pixel, 0));
    if (depth_range.x > depth_range.y) {
        shadow_mask_write[half_pixel] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float4 normal_roughness = normal_roughness_texture.Load(int3(full_pixel, 0));
    float normal_length_sq = dot(normal_roughness.xyz, normal_roughness.xyz);
    if (normal_length_sq < 1e-4) {
        shadow_mask_write[half_pixel] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float linear_z = depth_range.x;
    float3 mapped_normal = normal_roughness.xyz * rsqrt(normal_length_sq);
    float3 normal = faceNormalFromDepth(full_pixel, uv, linear_z, mapped_normal);
    float3 view_position = reconstructViewPosition(uv, linear_z);
    float3 world_position = mul(frame.inverse_view_matrix, float4(view_position, 1.0)).xyz;

    float4 visibility = float4(1.0, 1.0, 1.0, 1.0);
    uint shadow_base = frame.unshadowed_count;
    while (shadow_bits != 0u) {
        uint bit = firstbitlow(shadow_bits);
        shadow_bits &= shadow_bits - 1u;
        float v = evaluateLightVisibility(
            lights[shadow_base + bit],
            world_position,
            normal,
            linear_z
        );
        if (bit == 0u) {
            visibility.x = v;
        } else if (bit == 1u) {
            visibility.y = v;
        } else if (bit == 2u) {
            visibility.z = v;
        } else {
            visibility.w = v;
        }
    }

    shadow_mask_write[half_pixel] = visibility;
}

[shader("vertex")]
FullscreenVertexOutput shadeVertexMain(uint vertex_id : SV_VertexID) {
    float2 uv = float2((vertex_id << 1) & 2, vertex_id & 2);
    FullscreenVertexOutput output;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

float3 fresnelSchlick(float cos_theta, float3 f0) {
    float one_minus = saturate(1.0 - cos_theta);
    float one_minus2 = one_minus * one_minus;
    return f0 + (1.0 - f0) * (one_minus2 * one_minus2 * one_minus);
}

bool loadSurface(int2 pixel, float2 uv, out SurfaceSample surface) {
    surface = (SurfaceSample)0;

    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    if (depth_range.x > depth_range.y) {
        return false;
    }

    float4 normal_roughness = normal_roughness_texture.Load(int3(pixel, 0));
    float normal_length_sq = dot(normal_roughness.xyz, normal_roughness.xyz);
    if (normal_length_sq < 1e-4) {
        return false;
    }

    float linear_z = depth_range.x;
    float3 view_position = reconstructViewPosition(uv, linear_z);
    float3 world_position = mul(frame.inverse_view_matrix, float4(view_position, 1.0)).xyz;
    float3 view_offset = frame.camera_position - world_position;
    float view_length_sq = dot(view_offset, view_offset);
    if (view_length_sq <= 1e-10) {
        return false;
    }

    float3 normal = normal_roughness.xyz * rsqrt(normal_length_sq);
    float3 view_dir = view_offset * rsqrt(view_length_sq);
    float roughness = clamp(abs(normal_roughness.w), 0.04, 1.0);
    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel, 0));
    float3 albedo = albedo_ao.rgb;
    float metallic = metallic_texture.Load(int3(pixel, 0));

    surface.world_position = world_position;
    surface.normal = normal;
    surface.view_dir = view_dir;
    surface.diffuse_albedo_over_pi = (1.0 - metallic) * albedo / pi;
    // Fill lights have no highlight, so metal keeps half its diffuse albedo for them. Otherwise
    // armor and metal walls would stay black.
    surface.fill_albedo_over_pi = (1.0 - 0.5 * metallic) * albedo / pi;
    surface.f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    surface.alpha = roughness * roughness;
    surface.n_dot_v = max(dot(normal, view_dir), 1e-4);
    surface.linear_z = linear_z;
    surface.occlusion = albedo_ao.a;
    return true;
}

float4 sampleBilateralShadowMask(int2 pixel, float linear_z, float3 normal) {
    int2 h00 = pixel >> 1;
    int2 half_max = int2(frame.shadow_mask_extent) - 1;
    int2 screen_max = int2(frame.screen_extent) - 1;
    float fx = ((pixel.x & 1) != 0) ? 0.5 : 0.0;
    float fy = ((pixel.y & 1) != 0) ? 0.5 : 0.0;

    float inv_sigma = 1.0 / (0.015 * max(linear_z, 1.0));
    float4 vis_sum = float4(0.0, 0.0, 0.0, 0.0);
    float weight_sum = 0.0;
    float best_dz = 1e30;
    float4 best_vis = float4(1.0, 1.0, 1.0, 1.0);

    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        float wy = (oy == 0) ? (1.0 - fy) : fy;
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            float wx = (ox == 0) ? (1.0 - fx) : fx;
            float spatial = wx * wy;
            if (spatial <= 0.0) {
                continue;
            }

            int2 half_coord = min(h00 + int2(ox, oy), half_max);
            int2 full_coord = min(half_coord * 2, screen_max);
            float2 tap_depth = hiz_texture.Load(int3(full_coord, 0));
            if (tap_depth.x > tap_depth.y) {
                continue;
            }

            float4 tap_vis = shadow_mask_read.Load(int3(half_coord, 0));
            float dz = abs(tap_depth.x - linear_z);
            if (dz < best_dz) {
                best_dz = dz;
                best_vis = tap_vis;
            }

            float3 tap_normal_raw = normal_roughness_texture.Load(int3(full_coord, 0)).xyz;
            float tap_n_len_sq = dot(tap_normal_raw, tap_normal_raw);
            float n_dot = tap_n_len_sq > 1e-4
                ? saturate(dot(tap_normal_raw * rsqrt(tap_n_len_sq), normal))
                : 0.0;
            float scaled_dz = dz * inv_sigma;
            float weight = spatial * exp(-(scaled_dz * scaled_dz)) * (n_dot * n_dot);
            vis_sum += tap_vis * weight;
            weight_sum += weight;
        }
    }

    return (weight_sum > 1e-4) ? (vis_sum / weight_sum) : best_vis;
}

// Self-shadowing of normal-map detail too small for the shadow trace (Chan 2018, "Material
// Advances in Call of Duty: WWII"): AO sets the width of the cone the pixel can see out of, and
// light arriving below that cone fades out. Exactly 1.0 when `occlusion == 1.0`.
float evaluateMicroShadow(float n_dot_l, float occlusion) {
    float aperture = 2.0 * occlusion * occlusion;
    return saturate(n_dot_l + aperture - 1.0);
}

// 1 inside the light's room and 0 outside. Exactly 0.5 on the edge, so copies of a light in two
// neighboring rooms sum to 1 across a doorway.
float evaluateRoomFade(GPUPointLight light, float2 world_xz) {
    float2 inside = min(world_xz - light.room_min_xz, light.room_max_xz - world_xz);
    return saturate(0.5 + min(inside.x, inside.y) / room_fade_meters);
}

float3 evaluatePointLightBRDF(GPUPointLight light, SurfaceSample surface, float visibility) {
    if (visibility <= 1e-4) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 to_light = light.position - surface.world_position;
    float dist_sq = dot(to_light, to_light);
    if (dist_sq >= light.radius_sq || dist_sq <= 1e-8) {
        return float3(0.0, 0.0, 0.0);
    }

    float room_fade = evaluateRoomFade(light, surface.world_position.xz);
    if (room_fade <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float inv_dist = rsqrt(dist_sq);
    float3 light_dir = to_light * inv_dist;
    float n_dot_l = dot(surface.normal, light_dir);
    if (n_dot_l <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    // Smooth Frostbite/UE4 windowed inverse-square falloff hitting exact 0 at `light.radius`.
    float ratio_sq = dist_sq * light.inv_radius_sq;
    float window = saturate(1.0 - ratio_sq * ratio_sq);
    float attenuation = room_fade * (window * window) / (dist_sq + attenuation_softness_sq);

    float micro_shadow = evaluateMicroShadow(n_dot_l, surface.occlusion);
    float3 light_scale = light.radiance * (attenuation * n_dot_l * visibility * micro_shadow);
    if (light.is_fill != 0) {
        return surface.fill_albedo_over_pi * light_scale;
    }

    float dist = dist_sq * inv_dist;
    float3 half_sum = light_dir + surface.view_dir;
    float half_len_sq = dot(half_sum, half_sum);
    float3 half_vec = half_len_sq > 1e-8 ? (half_sum * rsqrt(half_len_sq)) : surface.normal;
    float n_dot_h = max(dot(surface.normal, half_vec), 0.0);
    float h_dot_v = max(dot(half_vec, surface.view_dir), 0.0);

    // Direct GGX + Lambertian BRDF matching `mesh.slang`, with sphere-light roughness widening
    // (`alpha -> alpha_prime`, conserving NDF energy) to suppress sub-pixel specular aliasing.
    float alpha_prime = min(
        surface.alpha + specular_source_radius_meters / (2.0 * max(dist, 0.25)),
        1.0
    );
    float alpha_sq = alpha_prime * alpha_prime;
    float denom = n_dot_h * n_dot_h * (alpha_sq - 1.0) + 1.0;
    float distribution = alpha_sq / (pi * denom * denom);

    float roughness_prime = sqrt(alpha_prime);
    float k = (roughness_prime + 1.0) * (roughness_prime + 1.0) * 0.125;
    float g_view = surface.n_dot_v / (surface.n_dot_v * (1.0 - k) + k);
    float g_light = n_dot_l / (n_dot_l * (1.0 - k) + k);
    float geometry = g_view * g_light;

    float3 fresnel = fresnelSchlick(h_dot_v, surface.f0);
    float3 specular = (distribution * geometry * fresnel) /
        (4.0 * surface.n_dot_v * n_dot_l + 1e-4);
    float3 diffuse = (1.0 - fresnel) * surface.diffuse_albedo_over_pi;

    float3 specular_radiance = specular * light_scale;
    float specular_peak = max(specular_radiance.r, max(specular_radiance.g, specular_radiance.b));
    if (specular_peak > specular_highlight_max) {
        specular_radiance *= specular_highlight_max / specular_peak;
    }

    return diffuse * light_scale + specular_radiance;
}

// Single pure-ALU shading draw covering all unshadowed lights plus the shadowed lights via the
// half-resolution bilateral shadow mask. Contains zero raymarching code or shadow DDA registers.
[shader("fragment")]
float4 shadeFragmentMain(FullscreenVertexOutput input) : SV_Target0 {
    int2 pixel = int2(input.position.xy);
    if (pixel.x < 0 || pixel.y < 0 ||
        pixel.x >= int(frame.screen_extent.x) || pixel.y >= int(frame.screen_extent.y))
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float2 uv = (float2(pixel) + 0.5) / float2(frame.screen_extent);
    uint2 tile = min(uint2(uv * float2(frame.tile_extent)), frame.tile_extent - 1u);
    uint tile_index = tile.y * frame.tile_extent.x + tile.x;

    uint total_words = (frame.unshadowed_count + 31u) >> 5u;
    uint4 lo = (total_words > 0u)
        ? tile_masks_read[tile_index].unshadowed_lo
        : uint4(0u, 0u, 0u, 0u);
    uint4 hi = (total_words > 4u)
        ? tile_masks_read[tile_index].unshadowed_hi
        : uint4(0u, 0u, 0u, 0u);
    uint shadow_bits = (frame.shadowed_count > 0u)
        ? tile_masks_read[tile_index].shadowed
        : 0u;
    uint any_bits = lo.x | lo.y | lo.z | lo.w | hi.x | hi.y | hi.z | hi.w | shadow_bits;
    if (any_bits == 0u) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    SurfaceSample surface;
    if (!loadSurface(pixel, uv, surface)) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float3 total_radiance = float3(0.0, 0.0, 0.0);
    for (uint word = 0u; word < total_words; ++word) {
        uint4 group = (word < 4u) ? lo : hi;
        uint lane = word & 3u;
        uint bits = (lane == 0u)
            ? group.x
            : ((lane == 1u) ? group.y : ((lane == 2u) ? group.z : group.w));
        uint base_index = word * 32u;
        while (bits != 0u) {
            uint bit = firstbitlow(bits);
            bits &= bits - 1u;
            total_radiance += evaluatePointLightBRDF(lights[base_index + bit], surface, 1.0);
        }
    }

    if (shadow_bits != 0u) {
        float4 shadow_vis = sampleBilateralShadowMask(pixel, surface.linear_z, surface.normal);
        uint shadow_base = frame.unshadowed_count;
        while (shadow_bits != 0u) {
            uint bit = firstbitlow(shadow_bits);
            shadow_bits &= shadow_bits - 1u;
            float vis = (bit == 0u)
                ? shadow_vis.x
                : ((bit == 1u) ? shadow_vis.y : ((bit == 2u) ? shadow_vis.z : shadow_vis.w));
            total_radiance += evaluatePointLightBRDF(lights[shadow_base + bit], surface, vis);
        }
    }

    return float4(total_radiance, 0.0);
}
