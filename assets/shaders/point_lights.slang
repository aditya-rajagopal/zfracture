// Hi-Z tiled deferred analytical point lights, additively blended onto `hdr_image` after Hi-Z and
// before Radiance Cascades GI.
//
// 1. `cullTilesMain` (compute, 1 thread per Hi-Z mip-3 8x8 tile): reads the tile's conservative
//    `(min_z, max_z)` depth bounds in one load, builds the view-space tile AABB, and writes a
//    bitmask of intersecting unshadowed (<= 256) and shadowed (<= 4 + character light) lights.
// 2. `reduceCharacterMapMain` (compute, one thread per 8x8 block): finds the tallest point of every
//    block of the characters' top-down map.
// 3. `traceShadowsMain` (compute, half-res, 8 mask bits per shadowed light): sends one ray
//    per light to a point on its glowing surface. Scenery and characters block it in two top-down
//    height maps, one baked and one drawn this frame. The character light looks characters up in
//    a shadow map of its own instead, which keeps their real outline.
// 4. `softenShadowsHorizontalMain` + `softenShadowsVerticalMain` (compute, half-res): blur the 4x4
//    pattern of rays into penumbras.
// 5. `shadeVertexMain` + `shadeFragmentMain` (one fullscreen triangle, additive RGB blend):
//    evaluates all lights, with a depth-and-normal bilateral upsample of the shadow mask, keeping
//    the hot shading pass pure ALU.

// Bit of the character light in `PointLightTileMask.shadowed`, after the four shadowed lights.
static const uint character_light_slot = 4u;
static const uint shadow_slot_count = 5u;

struct ShadowSettings {
    float source_radius;
    // How far from the light characters still cast shadows. 0 if they never do, and for the
    // character light, which has `player_map_range`.
    float character_shadow_distance;
};

struct PointLightFrameUniforms {
    column_major float4x4 view_matrix;
    column_major float4x4 inverse_view_matrix;
    column_major float4x4 projection_matrix;
    float3 camera_position;
    uint has_character_light;
    uint2 screen_extent;
    uint2 tile_extent;
    uint2 shadow_mask_extent;
    uint unshadowed_count;
    uint shadowed_count;
    uint tile_hiz_mip;
    uint is_orthographic;
    // The height map of the scenery. Level N texels are `2^N` level 0 texels wide.
    uint scenery_level_count;
    float2 scenery_origin_xz;
    float2 scenery_extent; // In level 0 texels.
    float scenery_texel_size;
    // The map of the characters covers the ground around the lights they cast shadows in.
    float character_map_texel_size;
    float2 character_map_origin_xz;
    float character_map_top; // World height of depth 0, in meters.
    float character_map_height_range; // From there down to depth 1.
    ShadowSettings shadow_settings[shadow_slot_count];
    // Where the character light seems to come from, for shading and for shadows of characters.
    float3 character_light_origin;
    float player_map_source_radius;
    // The player's shadow map is a square of ground, `player_map_range` to each side of its center
    // and `player_map_drop` below the light. The range is 0 if nobody is close enough to be in it.
    float2 player_map_center_xz;
    float player_map_range;
    float player_map_drop;
    float player_map_clip_far;
};

// `PointLight3D.Mode`: `physical` is diffuse plus a highlight, `fill` is diffuse only and also
// lights metal, and `fill_with_highlight` is `fill` plus the highlight. `character` is
// `fill_with_highlight` with a slower falloff and a broader highlight, on smooth surfaces only.
static const uint point_light_mode_fill = 1u;
static const uint point_light_mode_fill_with_highlight = 2u;
static const uint point_light_mode_character = 3u;

struct GPUPointLight {
    float3 position;
    uint mode; // `point_light_mode_*`, or 0 for `physical`.
    // Linear RGB pre-multiplied by `intensity` on the CPU.
    float3 radiance;
    float inv_radius_sq;
    // Pre-transformed into camera view space on the CPU for 3-op sphere-vs-AABB tile culling.
    float3 view_position;
    float highlight_radius; // Size of the light in reflections, in meters.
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

// `.w` is roughness with two marks: see `decodeRoughness` and `isShadowCastingCharacter`.
[[vk::binding(5, 0)]]
Texture2D<float4> normal_roughness_texture;

[[vk::binding(6, 0)]]
Texture2D<float4> albedo_ao_texture;

[[vk::binding(7, 0)]]
Texture2D<float> metallic_texture;

[[vk::binding(8, 0)]]
[[vk::image_format("rg32ui")]]
RWTexture2D<uint2> shadow_mask_write;

// See `packShadowMask`.
[[vk::binding(9, 0)]]
Texture2D<uint2> shadow_mask_read;

// Height in meters of the tallest scenery over every spot of the ground, with maximum mips.
[[vk::binding(12, 0)]]
Texture2D<float> scenery_height_texture;

// Characters from above: depth 0 at `character_map_top`, and 1 where nobody stands.
[[vk::binding(13, 0)]]
Texture2D<float> character_depth_texture;

// The smallest depth, which is the tallest point, of every block of `character_depth_texture`.
[[vk::binding(14, 0)]]
[[vk::image_format("r32f")]]
RWTexture2D<float> character_block_write;

[[vk::binding(15, 0)]]
Texture2D<float> character_block_read;

// Characters from the character light, and 1 where it reaches the end of the map.
[[vk::binding(16, 0)]]
Texture2D<float> player_depth_texture;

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
// The character light is about seeing around the player, not about a flame: a wide core keeps the
// ground at its edge readable without burning out the ground at the player's feet.
static const float character_attenuation_softness_sq = 16.0;
// Only smooth ground shows the sheen of the character light: marble, polished wood, puddles. On mud
// or dry stone it would be a haze around the player, so it fades out between these two roughness
// values.
static const float character_specular_roughness_full = 0.25;
static const float character_specular_roughness_none = 0.40;
// Skip tracing when a light's unshadowed peak radiance (without `n_dot_l`, so normal-mapped bumps
// and grazing specular on near-edge-on faces still trace) is already below ~1/255 in post-exposure
// diffuse sRGB.
static const float shadow_ray_irradiance_threshold = 0.002;
// Both match `character_map.zig`.
static const uint character_block_size = 8u;
static const uint character_block_extent = 64u;
// Both match `player_shadow_map.zig`.
static const float player_map_extent = 256.0;
static const float player_map_clip_near = 0.1;
// Hard iteration bound for the character map. Three meters of open ground take about 10 steps, and
// a ray that grazes somebody about 10 more.
static const uint character_steps_max = 64u;
// Hard iteration bound for the height map traversal. Rays leave the ground quickly and then skip
// blocks of up to 3.2 m, so typical rays need about 10.
static const uint scenery_steps_max = 64u;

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

// True for pixels of characters whose material casts shadows, who also stand in the character map.
bool isShadowCastingCharacter(float marked_roughness) {
    return marked_roughness >= 2.0;
}

// Undoes the two marks `mesh.slang` stores with roughness: the sign for `cast_shadows == false`,
// and an offset of 2 for characters.
float decodeRoughness(float marked_roughness) {
    float magnitude = abs(marked_roughness);
    return magnitude >= 2.0 ? magnitude - 2.0 : magnitude;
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

// The character light is stored right after however many shadowed lights there are this frame.
uint shadowedLightIndex(uint slot) {
    uint offset = slot == character_light_slot ? frame.shadowed_count : slot;
    return frame.unshadowed_count + offset;
}

bool sphereIntersectsAABB(
    float3 center,
    float inv_radius_sq,
    float3 aabb_min,
    float3 aabb_max
) {
    float3 clamped = clamp(center, aabb_min, aabb_max);
    float3 delta = center - clamped;
    return dot(delta, delta) * inv_radius_sq <= 1.0;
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
        if (sphereIntersectsAABB(light.view_position, light.inv_radius_sq, aabb_min, aabb_max)) {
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
        if (sphereIntersectsAABB(light.view_position, light.inv_radius_sq, aabb_min, aabb_max)) {
            shadow_bits |= (1u << index);
        }
    }

    if (frame.has_character_light != 0u) {
        GPUPointLight light = lights[shadowedLightIndex(character_light_slot)];
        if (sphereIntersectsAABB(light.view_position, light.inv_radius_sq, aabb_min, aabb_max)) {
            shadow_bits |= 1u << character_light_slot;
        }
    }

    mask.unshadowed_lo = lo;
    mask.unshadowed_hi = hi;
    mask.shadowed = shadow_bits;
    tile_masks_write[tile_index] = mask;
}

// True if scenery stands between two world positions. Walks the height map from block to block:
// a block whose tallest texel lies below the ray is skipped in one step, any other is searched at
// the next finer level.
bool sceneryBlocksRay(float3 ray_start, float3 ray_end) {
    if (frame.scenery_level_count == 0u) {
        return false;
    }
    float2 start = (ray_start.xz - frame.scenery_origin_xz) / frame.scenery_texel_size;
    float2 end = (ray_end.xz - frame.scenery_origin_xz) / frame.scenery_texel_size;
    float2 delta = end - start;
    float length_texels = length(delta);
    if (length_texels < 1.0) {
        return false;
    }

    bool has_dx = abs(delta.x) > 1e-4;
    bool has_dy = abs(delta.y) > 1e-4;
    float2 inv_delta = float2(has_dx ? 1.0 / delta.x : 0.0, has_dy ? 1.0 / delta.y : 0.0);
    float2 step_forward = float2(delta.x > 0.0 ? 1.0 : 0.0, delta.y > 0.0 ? 1.0 : 0.0);
    float climb = ray_end.y - ray_start.y;
    // Moves the ray past the edge it just reached, by a hundredth of a texel.
    float nudge = 0.01 / length_texels;
    int level_max = int(frame.scenery_level_count) - 1;
    int level = 2;

    // Leaves out the first texel: ground at the foot of a wall can share one with the wall.
    float t = 1.0 / length_texels;
    for (uint step = 0u; step < scenery_steps_max && t < 1.0; ++step) {
        float2 position = start + delta * t;
        float cell_size = float(1u << uint(level));
        float2 cell = floor(position / cell_size);
        float2 edge = ((cell + step_forward) * cell_size - start) * inv_delta;
        float t_exit = min(min(has_dx ? edge.x : 1.0, has_dy ? edge.y : 1.0), 1.0);
        t_exit = max(t_exit, t);

        bool inside = all(position >= 0.0) && all(position < frame.scenery_extent);
        float ray_height_min = ray_start.y + climb * (climb > 0.0 ? t : t_exit);
        float scenery_height = inside
            ? scenery_height_texture.Load(int3(int2(cell), level))
            : -1000.0;
        if (scenery_height <= ray_height_min) {
            t = t_exit + nudge;
            // The next coarser block was too tall if it brought the ray down here, so look at
            // coarser blocks again only after leaving it.
            float coarser_size = 2.0 * cell_size;
            float2 coarser_cell = floor(position / coarser_size);
            float2 coarser_cell_next = floor((start + delta * t) / coarser_size);
            if (any(coarser_cell != coarser_cell_next)) {
                level = min(level + 1, level_max);
            }
        } else if (level == 0) {
            return true;
        } else {
            level -= 1;
        }
    }
    return false;
}

// How much of the light characters block on the way from `light_position` to `surface_position`.
// Walks the character map from the light outward. Empty ground passes a block of texels at a time.
//
// Shadows fade with the distance from the light to the character (`shadow_distance`), so the first
// character on the way casts the darkest one.
//
// Two characters never count: whoever stands over the light, so people can carry one, and whoever
// the ray ends on, because the map cannot tell their chin from their chest.
float traceCharacterShadow(
    float3 light_position,
    float3 surface_position,
    float shadow_distance,
    bool is_surface_on_character
) {
    float2 start =
        (light_position.xz - frame.character_map_origin_xz) / frame.character_map_texel_size;
    float2 end =
        (surface_position.xz - frame.character_map_origin_xz) / frame.character_map_texel_size;
    float2 delta = end - start;
    float length_texels = length(delta);
    if (length_texels < 1.0) {
        return 0.0;
    }

    float start_depth =
        (frame.character_map_top - light_position.y) / frame.character_map_height_range;
    float end_depth =
        (frame.character_map_top - surface_position.y) / frame.character_map_height_range;
    float descent = end_depth - start_depth;
    bool has_dx = abs(delta.x) > 1e-4;
    bool has_dy = abs(delta.y) > 1e-4;
    float2 inv_delta = float2(has_dx ? 1.0 / delta.x : 0.0, has_dy ? 1.0 / delta.y : 0.0);
    float2 step_forward = float2(delta.x > 0.0 ? 1.0 : 0.0, delta.y > 0.0 ? 1.0 : 0.0);
    // Moves the ray past the edge it just reached, by a hundredth of a texel.
    float nudge = 0.01 / length_texels;

    float ray_length = distance(light_position, surface_position);
    float t_end = min(shadow_distance / ray_length, 1.0);
    float t = 0.0;
    bool is_in_tall_block = false;
    bool has_left_light = false;
    float occlusion = 0.0;
    float occlusion_of_current = 0.0;
    for (uint step = 0u; step < character_steps_max && t < t_end; ++step) {
        float2 position = start + delta * t;
        float cell_size = is_in_tall_block ? 1.0 : float(character_block_size);
        float2 cell = floor(position / cell_size);
        float2 edge = ((cell + step_forward) * cell_size - start) * inv_delta;
        // Not past `t_end`: the map may end below it, and empty ground there would look solid.
        float t_exit = min(min(has_dx ? edge.x : 1.0, has_dy ? edge.y : 1.0), t_end);
        t_exit = max(t_exit, t);

        float character_depth = is_in_tall_block
            ? character_depth_texture.Load(int3(int2(cell), 0))
            : character_block_read.Load(int3(int2(cell), 0));
        float ray_depth_max = start_depth + descent * (descent > 0.0 ? t_exit : t);
        bool is_blocked = character_depth < ray_depth_max;
        if (is_blocked && !is_in_tall_block) {
            is_in_tall_block = true;
            continue;
        }

        if (!is_blocked) {
            occlusion = max(occlusion, occlusion_of_current);
            occlusion_of_current = 0.0;
            has_left_light = true;
        } else if (has_left_light) {
            float strength =
                1.0 - smoothstep(0.6 * shadow_distance, shadow_distance, t * ray_length);
            // Only a character has to see the far side of the blocker, to know it is not their own.
            if (is_surface_on_character) {
                occlusion_of_current = max(occlusion_of_current, strength);
            } else {
                occlusion = max(occlusion, strength);
            }
        }
        if (occlusion > 0.0) {
            return occlusion;
        }

        t = t_exit + nudge;
        float2 block = floor(position / float(character_block_size));
        float2 next_block = floor((start + delta * t) / float(character_block_size));
        is_in_tall_block = is_in_tall_block && all(block == next_block);
    }
    return occlusion;
}

// Smooth Frostbite/UE4 windowed inverse-square falloff hitting exact 0 at `light.radius`.
float evaluateAttenuation(GPUPointLight light, float dist_sq) {
    float ratio_sq = dist_sq * light.inv_radius_sq;
    float window = saturate(1.0 - ratio_sq * ratio_sq);
    if (light.mode == point_light_mode_character) {
        // 1 at the center, so `CharacterLight3D.intensity` is the brightness there.
        return window * window * character_attenuation_softness_sq /
            (dist_sq + character_attenuation_softness_sq);
    }
    return window * window / (dist_sq + attenuation_softness_sq);
}

// 4x4 Bayer order, so neighboring rays aim at points of the light that are far apart.
static const uint bayer_4x4[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };

// Point of a unit disc for this pixel. The 16 pixels of every 4x4 block cover the disc evenly, on
// a golden-angle spiral.
float2 sourceDiscSample(uint2 half_pixel) {
    uint index = bayer_4x4[(half_pixel.y & 3u) * 4u + (half_pixel.x & 3u)];
    float angle = float(index) * 2.39996323;
    return sqrt((float(index) + 0.5) / 16.0) * float2(cos(angle), sin(angle));
}

// Offset from the center of a light 1 m in radius to the point this pixel sends its ray to.
float3 sourceOffset(float3 light_dir, uint2 half_pixel) {
    float3 helper = abs(light_dir.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(helper, light_dir));
    float3 bitangent = cross(light_dir, tangent);
    float2 offset = sourceDiscSample(half_pixel);
    return tangent * offset.x + bitangent * offset.y;
}

// How far below the character light somebody blocks the way to `position`, as a fraction of how far
// below it `position` lies. 1 if nobody does.
float playerMapBlocker(float3 position) {
    float3 offset = position - frame.character_light_origin;
    float drop = -offset.y;
    if (drop <= player_map_clip_near) {
        return 1.0;
    }
    // Everything on a ray from the light shares the texel of the spot where it meets the ground.
    float2 ground = frame.character_light_origin.xz +
        offset.xz * (frame.player_map_drop / drop);
    float2 uv = (ground - frame.player_map_center_xz) / (2.0 * frame.player_map_range) + 0.5;
    if (any(uv < 0.0) || any(uv >= 1.0)) {
        return 1.0;
    }
    float depth = player_depth_texture.Load(int3(int2(uv * player_map_extent), 0));
    if (depth >= 1.0) {
        return 1.0;
    }
    float clip_far = frame.player_map_clip_far;
    float blocker_drop = player_map_clip_near * clip_far /
        (clip_far - depth * (clip_far - player_map_clip_near));
    return min(blocker_drop / drop, 1.0);
}

// How much of the character light characters block, with percentage-closer soft shadows: four taps
// find out how far away the blockers are, and four more blur by the penumbra that follows from it.
// Shadows are sharp at the feet and get softer with the distance.
float tracePlayerShadow(float3 world_position, float3 normal, uint2 half_pixel) {
    float3 offset = world_position - frame.character_light_origin;
    float drop = -offset.y;
    if (drop <= player_map_clip_near) {
        return 0.0;
    }
    float2 ground = frame.character_light_origin.xz +
        offset.xz * (frame.player_map_drop / drop);
    float fade = 1.0 - smoothstep(
        0.7 * frame.player_map_range,
        frame.player_map_range,
        distance(ground, frame.player_map_center_xz)
    );
    if (fade <= 0.0) {
        return 0.0;
    }

    // A texel covers less the closer it is to the light. Step clear of the surface's own.
    float texel_size = 2.0 * frame.player_map_range / player_map_extent *
        (drop / frame.player_map_drop);
    float3 position = world_position + normal * (1.5 * texel_size);
    float bias = 0.02 / drop;

    // The 16 pixels of a 4x4 block and their 4 rotated taps cover the disc with 64 points.
    float3 light_dir = normalize(frame.character_light_origin - position);
    float3 helper = abs(light_dir.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(helper, light_dir));
    float3 bitangent = cross(light_dir, tangent);
    float2 disc = sourceDiscSample(half_pixel);
    float3 taps[2] = {
        tangent * disc.x + bitangent * disc.y,
        bitangent * disc.x - tangent * disc.y,
    };

    float source_radius = frame.player_map_source_radius;
    float search_radius = max(source_radius, texel_size);
    float blocker_sum = 0.0;
    float blocker_count = 0.0;
    [unroll]
    for (int index = 0; index < 4; ++index) {
        float3 tap = taps[index & 1] * (index < 2 ? search_radius : -search_radius);
        float blocker = playerMapBlocker(position + tap);
        if (blocker < 1.0 - bias) {
            blocker_sum += blocker;
            blocker_count += 1.0;
        }
    }
    if (blocker_count == 0.0) {
        return 0.0;
    }

    float blocker_mean = blocker_sum / blocker_count;
    float penumbra_radius = clamp(
        source_radius * (1.0 - blocker_mean) / blocker_mean,
        texel_size,
        2.0 * search_radius
    );
    float occlusion = 0.0;
    [unroll]
    for (int index = 0; index < 4; ++index) {
        float3 tap = taps[index & 1] * (index < 2 ? penumbra_radius : -penumbra_radius);
        occlusion += playerMapBlocker(position + tap) < 1.0 - bias ? 0.25 : 0.0;
    }
    return occlusion * fade;
}

// Scenery blocks the character light on the way to its position, and characters on the way to
// where it seems to come from.
float evaluateCharacterLightVisibility(
    GPUPointLight light,
    float source_radius,
    uint2 half_pixel,
    float3 world_position,
    float3 normal
) {
    float3 to_light = light.position - world_position;
    float dist_sq = dot(to_light, to_light);
    if (dist_sq * light.inv_radius_sq >= 1.0 || dist_sq <= 1e-8) {
        return 1.0;
    }
    if (dot(normal, frame.character_light_origin - world_position) <= 0.0) {
        return 0.0;
    }
    float peak_radiance = max(light.radiance.r, max(light.radiance.g, light.radiance.b));
    if (peak_radiance * evaluateAttenuation(light, dist_sq) < shadow_ray_irradiance_threshold) {
        return 1.0;
    }

    float3 light_position = light.position +
        sourceOffset(to_light * rsqrt(dist_sq), half_pixel) * source_radius;
    float scenery_bias = 1.5 * frame.scenery_texel_size;
    if (sceneryBlocksRay(world_position + normal * scenery_bias, light_position)) {
        return 0.0;
    }
    if (frame.player_map_range <= 0.0) {
        return 1.0;
    }
    return 1.0 - tracePlayerShadow(world_position, normal, half_pixel);
}

float evaluateLightVisibility(
    GPUPointLight light,
    ShadowSettings settings,
    uint2 half_pixel,
    float3 world_position,
    float3 normal,
    bool is_surface_on_character
) {
    float3 to_light = light.position - world_position;
    float dist_sq = dot(to_light, to_light);
    if (dist_sq * light.inv_radius_sq >= 1.0 || dist_sq <= 1e-8) {
        return 1.0;
    }

    float light_distance = sqrt(dist_sq);
    float3 light_dir = to_light / light_distance;
    if (dot(normal, light_dir) <= 0.0) {
        // Back-facing pixels receive zero direct light; storing 0 prevents bright bleeding into
        // adjacent floor shadows at wall corners before normal-weighted bilateral rejection.
        return 0.0;
    }

    float peak_radiance = max(light.radiance.r, max(light.radiance.g, light.radiance.b));
    // Omit `n_dot_l` here: `normal` is the flat geometric face normal, so near-edge-on walls would
    // skip tracing and leak unshadowed light onto normal-mapped bumps and grazing specular.
    if (peak_radiance * evaluateAttenuation(light, dist_sq) < shadow_ray_irradiance_threshold) {
        return 1.0;
    }

    if (settings.source_radius > 0.0) {
        to_light += sourceOffset(light_dir, half_pixel) * settings.source_radius;
        light_distance = length(to_light);
        light_dir = to_light / light_distance;
        if (dot(normal, light_dir) <= 0.0) {
            return 0.0;
        }
    }

    // Clear of the texels that the surface itself covers.
    float scenery_bias = 1.5 * frame.scenery_texel_size;
    float3 light_position = world_position + to_light;
    if (sceneryBlocksRay(world_position + normal * scenery_bias, light_position)) {
        return 0.0;
    }
    if (settings.character_shadow_distance <= 0.0) {
        return 1.0;
    }

    return 1.0 - traceCharacterShadow(
        light_position,
        world_position + normal * (1.5 * frame.character_map_texel_size),
        settings.character_shadow_distance,
        is_surface_on_character
    );
}

// One thread per 8x8 block of the character map.
[shader("compute")]
[numthreads(8, 8, 1)]
void reduceCharacterMapMain(uint3 thread_id : SV_DispatchThreadID) {
    if (any(thread_id.xy >= character_block_extent)) {
        return;
    }
    int2 corner = int2(thread_id.xy * character_block_size);
    float depth_min = 1.0;
    for (int y = 0; y < int(character_block_size); ++y) {
        for (int x = 0; x < int(character_block_size); ++x) {
            depth_min = min(
                depth_min,
                character_depth_texture.Load(int3(corner + int2(x, y), 0))
            );
        }
    }
    character_block_write[thread_id.xy] = depth_min;
}

uint loadShadowBits(float2 uv) {
    uint2 tile = min(uint2(uv * float2(frame.tile_extent)), frame.tile_extent - 1u);
    return tile_masks_read[tile.y * frame.tile_extent.x + tile.x].shadowed;
}

struct ShadowVisibility {
    float4 lights;
    float character_light;
};

// One texel of the half-resolution shadow mask: 8 bits of visibility for each shadowed light, 8
// for the character light, and `1 / linear_z` as a float without its last 8 bits, or 0 for sky.
// The blur and the upsample compare the depth of every tap, so one load gives them all they need.
uint2 packShadowMask(ShadowVisibility visibility, float inverse_z) {
    uint character_bits = uint(saturate(visibility.character_light) * 255.0 + 0.5);
    return uint2(
        packUnorm4x8(visibility.lights),
        (asuint(inverse_z) & 0xFFFFFF00u) | character_bits
    );
}

ShadowVisibility unpackShadowVisibility(uint2 mask) {
    ShadowVisibility visibility;
    visibility.lights = unpackUnorm4x8ToFloat(mask.x);
    visibility.character_light = float(mask.y & 0xFFu) / 255.0;
    return visibility;
}

float unpackInverseZ(uint2 mask) {
    return asfloat(mask.y & 0xFFFFFF00u);
}

// Each half-res `(hx, hy)` traces from full-res pixel `min(2 * (hx, hy), screen_extent - 1)`, so
// the bilateral upsampler can compare its normal with the full-res G-Buffer.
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
    uint shadow_bits = loadShadowBits(uv);
    float2 depth_range = hiz_texture.Load(int3(full_pixel, 0));
    float4 normal_roughness = normal_roughness_texture.Load(int3(full_pixel, 0));
    float normal_length_sq = dot(normal_roughness.xyz, normal_roughness.xyz);
    bool is_sky = depth_range.x > depth_range.y || normal_length_sq < 1e-4;

    ShadowVisibility visibility;
    visibility.lights = float4(1.0, 1.0, 1.0, 1.0);
    visibility.character_light = 1.0;
    if (shadow_bits != 0u && !is_sky) {
        float linear_z = depth_range.x;
        float3 mapped_normal = normal_roughness.xyz * rsqrt(normal_length_sq);
        float3 normal = faceNormalFromDepth(full_pixel, uv, linear_z, mapped_normal);
        float3 view_position = reconstructViewPosition(uv, linear_z);
        float3 world_position = mul(frame.inverse_view_matrix, float4(view_position, 1.0)).xyz;
        bool is_character = isShadowCastingCharacter(normal_roughness.w);
        while (shadow_bits != 0u) {
            uint slot = firstbitlow(shadow_bits);
            shadow_bits &= shadow_bits - 1u;
            GPUPointLight light = lights[shadowedLightIndex(slot)];
            ShadowSettings settings = frame.shadow_settings[slot];
            if (slot == character_light_slot) {
                visibility.character_light = evaluateCharacterLightVisibility(
                    light,
                    settings.source_radius,
                    half_pixel,
                    world_position,
                    normal
                );
            } else {
                visibility.lights[slot] = evaluateLightVisibility(
                    light,
                    settings,
                    half_pixel,
                    world_position,
                    normal,
                    is_character
                );
            }
        }
    }

    shadow_mask_write[half_pixel] =
        packShadowMask(visibility, is_sky ? 0.0 : 1.0 / depth_range.x);
}

// One direction of a 7x7 tent (1, 2, 3, 4, 3, 2, 1) over the traced rays. The tent interpolates
// linearly between repeats of the 4x4 ray pattern and counts all 16 rays equally, so penumbras are
// smooth and free of noise; a narrower one leaves steps the size of the pattern. Taps off the
// surface's own plane are left out, so shadows do not smear across edges.
void softenShadows(int2 half_pixel, int2 axis) {
    int2 half_max = int2(frame.shadow_mask_extent) - 1;
    if (any(half_pixel > half_max)) {
        return;
    }

    uint2 masks[7];
    float inverse_z[7];
    masks[3] = shadow_mask_read.Load(int3(half_pixel, 0));
    inverse_z[3] = unpackInverseZ(masks[3]);
    if (inverse_z[3] <= 0.0) {
        shadow_mask_write[half_pixel] = masks[3];
        return;
    }
    [unroll]
    for (int index = 0; index < 7; ++index) {
        if (index != 3) {
            int2 tap = clamp(half_pixel + axis * (index - 3), int2(0, 0), half_max);
            masks[index] = shadow_mask_read.Load(int3(tap, 0));
            inverse_z[index] = unpackInverseZ(masks[index]);
        }
    }

    // Along a line on screen, `1 / z` of a plane is linear. Follow the straighter side of the
    // pixel, so pixels next to an edge or a crease keep to their own surface.
    float step_before = inverse_z[3] - inverse_z[2];
    float step_after = inverse_z[4] - inverse_z[3];
    float bend_before = abs(step_before - (inverse_z[2] - inverse_z[1]));
    float bend_after = abs((inverse_z[5] - inverse_z[4]) - step_after);
    float inverse_z_step = bend_before < bend_after ? step_before : step_after;
    // `0.03 + 0.002 * z` meters, turned into a difference of `1 / z`.
    float tolerance = (0.03 * inverse_z[3] + 0.002) * inverse_z[3];

    ShadowVisibility visibility = unpackShadowVisibility(masks[3]);
    float4 lights_sum = visibility.lights * 4.0;
    float character_light_sum = visibility.character_light * 4.0;
    float weight_sum = 4.0;
    [unroll]
    for (int offset = -3; offset <= 3; ++offset) {
        if (offset == 0) {
            continue;
        }
        float expected = inverse_z[3] + inverse_z_step * float(offset);
        float weight = abs(inverse_z[offset + 3] - expected) <= tolerance
            ? float(4 - abs(offset))
            : 0.0;
        ShadowVisibility tap_visibility = unpackShadowVisibility(masks[offset + 3]);
        lights_sum += tap_visibility.lights * weight;
        character_light_sum += tap_visibility.character_light * weight;
        weight_sum += weight;
    }

    // Lights without a size keep their sharp shadows.
    for (uint slot = 0u; slot < character_light_slot; ++slot) {
        if (frame.shadow_settings[slot].source_radius > 0.0) {
            visibility.lights[slot] = lights_sum[slot] / weight_sum;
        }
    }
    if (max(
        frame.shadow_settings[character_light_slot].source_radius,
        frame.player_map_range
    ) > 0.0) {
        visibility.character_light = character_light_sum / weight_sum;
    }
    shadow_mask_write[half_pixel] = packShadowMask(visibility, inverse_z[3]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void softenShadowsHorizontalMain(uint3 thread_id : SV_DispatchThreadID) {
    softenShadows(int2(thread_id.xy), int2(1, 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void softenShadowsVerticalMain(uint3 thread_id : SV_DispatchThreadID) {
    softenShadows(int2(thread_id.xy), int2(0, 1));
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
    float roughness = clamp(decodeRoughness(normal_roughness.w), 0.04, 1.0);
    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel, 0));
    float3 albedo = albedo_ao.rgb;
    float metallic = metallic_texture.Load(int3(pixel, 0));

    surface.world_position = world_position;
    surface.normal = normal;
    surface.view_dir = view_dir;
    surface.diffuse_albedo_over_pi = (1.0 - metallic) * albedo / pi;
    // Metal keeps half its diffuse albedo for fill lights. Otherwise armor and metal walls would
    // stay black outside a highlight.
    surface.fill_albedo_over_pi = (1.0 - 0.5 * metallic) * albedo / pi;
    surface.f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    surface.alpha = roughness * roughness;
    surface.n_dot_v = max(dot(normal, view_dir), 1e-4);
    surface.linear_z = linear_z;
    surface.occlusion = albedo_ao.a;
    return true;
}

ShadowVisibility sampleBilateralShadowMask(int2 pixel, float linear_z, float3 normal) {
    int2 h00 = pixel >> 1;
    int2 half_max = int2(frame.shadow_mask_extent) - 1;
    int2 screen_max = int2(frame.screen_extent) - 1;
    // Even pixels lie on a texel of the mask, odd ones halfway between two.
    int2 is_between = pixel & 1;
    float fx = 0.5 * float(is_between.x);
    float fy = 0.5 * float(is_between.y);

    uint2 masks[4];
    [unroll]
    for (int index = 0; index < 4; ++index) {
        int2 offset = int2(index & 1, index >> 1) * is_between;
        masks[index] = shadow_mask_read.Load(int3(min(h00 + offset, half_max), 0));
    }
    // Most of the screen is fully lit or fully in shadow. Where all taps agree, no weights could
    // change the result, so leave out the reads they need.
    uint2 differences =
        (masks[0] ^ masks[1]) | (masks[0] ^ masks[2]) | (masks[0] ^ masks[3]);
    if ((differences.x | (differences.y & 0xFFu)) == 0u) {
        return unpackShadowVisibility(masks[0]);
    }

    float inv_sigma = 1.0 / (0.015 * max(linear_z, 1.0));
    ShadowVisibility vis_sum;
    vis_sum.lights = float4(0.0, 0.0, 0.0, 0.0);
    vis_sum.character_light = 0.0;
    float weight_sum = 0.0;
    float best_dz = 1e30;
    ShadowVisibility best_vis;
    best_vis.lights = float4(1.0, 1.0, 1.0, 1.0);
    best_vis.character_light = 1.0;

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
            uint2 mask = masks[oy * 2 + ox];
            float tap_inverse_z = unpackInverseZ(mask);
            if (tap_inverse_z <= 0.0) {
                continue;
            }

            ShadowVisibility tap_vis = unpackShadowVisibility(mask);
            float dz = abs(1.0 / tap_inverse_z - linear_z);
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
            vis_sum.lights += tap_vis.lights * weight;
            vis_sum.character_light += tap_vis.character_light * weight;
            weight_sum += weight;
        }
    }

    if (weight_sum <= 1e-4) {
        return best_vis;
    }
    vis_sum.lights /= weight_sum;
    vis_sum.character_light /= weight_sum;
    return vis_sum;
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
    if (dist_sq * light.inv_radius_sq >= 1.0 || dist_sq <= 1e-8) {
        return float3(0.0, 0.0, 0.0);
    }

    float room_fade = evaluateRoomFade(light, surface.world_position.xz);
    if (room_fade <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float inv_dist = rsqrt(dist_sq);
    float3 light_dir = to_light * inv_dist;
    float n_dot_l = dot(surface.normal, light_dir);
    bool is_character_light = light.mode == point_light_mode_character;
    // The character light shades from where it seems to come from. Only its sheen stays with its
    // position, close to the player.
    float diffuse_n_dot_l = is_character_light
        ? dot(surface.normal, normalize(frame.character_light_origin - surface.world_position))
        : n_dot_l;
    if (diffuse_n_dot_l <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float attenuation = room_fade * evaluateAttenuation(light, dist_sq);

    float micro_shadow = evaluateMicroShadow(diffuse_n_dot_l, surface.occlusion);
    float3 light_scale =
        light.radiance * (attenuation * diffuse_n_dot_l * visibility * micro_shadow);
    float highlight_strength = is_character_light
        ? 1.0 - smoothstep(
            character_specular_roughness_full,
            character_specular_roughness_none,
            sqrt(surface.alpha)
        )
        : 1.0;
    if (light.mode == point_light_mode_fill || highlight_strength <= 0.0 || n_dot_l <= 0.0) {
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
        surface.alpha + light.highlight_radius / (2.0 * max(dist, 0.25)),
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
    float3 diffuse = (light.mode == point_light_mode_fill_with_highlight || is_character_light)
        ? surface.fill_albedo_over_pi
        : (1.0 - fresnel) * surface.diffuse_albedo_over_pi;

    float3 specular_radiance = specular * light_scale * highlight_strength;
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
    uint shadow_bits = (frame.shadowed_count + frame.has_character_light > 0u)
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
        ShadowVisibility shadow_vis =
            sampleBilateralShadowMask(pixel, surface.linear_z, surface.normal);
        while (shadow_bits != 0u) {
            uint slot = firstbitlow(shadow_bits);
            shadow_bits &= shadow_bits - 1u;
            float vis = (slot == character_light_slot)
                ? shadow_vis.character_light
                : shadow_vis.lights[slot];
            total_radiance +=
                evaluatePointLightBRDF(lights[shadowedLightIndex(slot)], surface, vis);
        }
    }

    return float4(total_radiance, 0.0);
}
