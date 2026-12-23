static const float pi = 3.14159265359;

struct Transform {
    float3 position;
    float3 scale;
    float4 rotation; // Unit quaternion (x, y, z, w).
};

struct GPUInstance {
    Transform transform;
    // Counts into `layered_materials` for `fragmentMainLayered`. For `fragmentMainGrounded`, the
    // upper half counts into `ground_contacts`.
    uint material_index;
};

struct GPUSkinnedInstance {
    Transform transform;
    uint material_index;
    uint skin_offset;
};

struct GPUMaterial {
    float4 base_color; // Linear RGBA.
    float3 emissive_factor; // Linear HDR RGB radiance multiplier (unbounded >= 0).
    float roughness;
    float metallic;
    float normal_scale; // 0.0 disables normal perturbation; glTF normalTexture.scale otherwise.
    float occlusion_strength; // 0.0 disables ORM.r ambient occlusion; [0, 1] otherwise.
    uint base_color_texture_index;
    uint orm_texture_index;
    uint normal_texture_index;
    uint emissive_texture_index;
    uint flags; // `material_flag_*` bits.
    float brightness_variation; // Largest share by which noise changes the base color.
    float brightness_patches_per_repeat;
    float height_meters; // Only for `fragmentMainGrounded`; layers have their own.
};

static const uint material_flag_cast_shadows = 1u;
static const uint material_flag_lights_indirect = 2u;
static const uint material_flag_hex_tiling = 4u;

struct GPUMaterialLayer {
    uint material_index; // `material_layer_none` if there is no such layer.
    float repeats_per_meter;
    float height_meters; // Between the lowest and the highest point of the height map (ORM alpha).
    float surface_wetness; // However high above the water.
};

static const uint material_layer_count = 5u;

struct GPULayeredMaterial {
    GPUMaterialLayer layers[material_layer_count]; // The base first, the one in mask alpha last.
    float2 mask_min; // World X and Z.
    float2 mask_inverse_size;
    uint mask_texture_index; // RGB = amounts of layers 1 to 3, A = wetness or amount of layer 4.
    float water_depth_meters; // 0 if alpha is not wetness.
    float water_murkiness_per_meter;
};

static const uint material_layer_none = 0xFFFFFFFFu;

struct GPUGroundContact {
    uint layered_material_index;
    // The floor is where `dot(floor_normal, position) == floor_offset_meters`.
    float3 floor_normal;
    float floor_offset_meters;
    float ground_height_meters_max; // Of the ground's bumps above the floor.
    float fade_meters;
    float surface_wetness;
};

// Added to the stored roughness of characters. Point lights read it back so that nobody is shadowed
// by their own column in the character map.
static const float character_roughness_offset = 2.0;

struct FrameUniforms {
    column_major float4x4 view_projection;
    float3 camera_position;
    // 0 (and >= 4 post-pass G-Buffer/Hi-Z views) = lit MRT; 1 = normals, 2 = UV, 3 = shadows.
    uint debug_view;
    float3 to_light; // Unit vector pointing from surface toward directional sun.
    float _pad0;
    float3 light_color; // Linear RGB radiance.
    float _pad1;
    float3 sky_ambient; // Linear RGB (+Y hemisphere).
    float _pad2;
    float3 ground_ambient; // Linear RGB (-Y hemisphere).
    float _pad3;
    column_major float4x4 light_view_projection;
    float shadow_texel_world_size;
    float shadow_normal_bias_texels;
    float shadow_resolution;
    float shadow_inv_resolution;
    float shadow_edge_fade_fraction;
    uint shadow_filter_mode; // 0 = 2x2 PCF, 1 = 3x3 PCF, 2 = 5x5 tent, 3 = 7x7 tent.
    uint shadow_enabled;
    // Bit 0: diffuse GI replaces hemispheric diffuse; bit 1: specular GI replaces hemispheric
    // specular. Both bits are zero when GI is disabled.
    uint gi_enabled;
};

[[vk::binding(0, 0)]]
StructuredBuffer<GPUInstance> instances;

[[vk::binding(1, 0)]]
ConstantBuffer<FrameUniforms> frame;

[[vk::binding(2, 0)]]
StructuredBuffer<GPUMaterial> materials;

[[vk::binding(3, 0)]]
SamplerState material_sampler;

[[vk::binding(4, 0)]]
Texture2D<float> shadow_map;

[[vk::binding(5, 0)]]
SamplerComparisonState shadow_sampler;

[[vk::binding(6, 0)]]
Texture2D<float4> brdf_lut;

[[vk::binding(7, 0)]]
SamplerState brdf_lut_sampler;

[[vk::binding(8, 0)]]
StructuredBuffer<GPUSkinnedInstance> skinned_instances;

[[vk::binding(9, 0)]]
StructuredBuffer<column_major float4x4> joint_matrices;

[[vk::binding(10, 0)]]
StructuredBuffer<GPULayeredMaterial> layered_materials;

[[vk::binding(11, 0)]]
StructuredBuffer<GPUGroundContact> ground_contacts;

[[vk::binding(0, 1)]]
Texture2D<float4> bindless_textures[];

struct VertexInput {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    // xyz = +U tangent, w = +/-1 handedness (B = cross(N, T) * w).
    [[vk::location(3)]] float4 tangent;
};

struct SkinnedVertexInput {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float4 tangent;
    [[vk::location(4)]] uint4 joints;
    [[vk::location(5)]] float4 weights;
};

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : POSITION0;
    float3 world_normal : NORMAL0;
    float4 world_tangent : TANGENT0;
    float2 uv : TEXCOORD0;
    nointerpolation uint material_index : TEXCOORD1;
    nointerpolation uint is_character : TEXCOORD2;
};

float3 rotateByQuaternion(float4 rotation, float3 vector) {
    float3 cross_term = 2.0 * cross(rotation.xyz, vector);
    return vector + rotation.w * cross_term + cross(rotation.xyz, cross_term);
}

float pow5(float value) {
    float sq = value * value;
    return sq * sq * value;
}

float3 fresnelSchlick(float cos_theta, float3 f0) {
    return f0 + (1.0 - f0) * pow5(saturate(1.0 - cos_theta));
}

float3 hemisphereColor(float3 direction) {
    float sky_weight = direction.y * 0.5 + 0.5;
    return lerp(frame.ground_ambient, frame.sky_ambient, sky_weight);
}

struct ShadowSample {
    float visibility;
    float edge_fade;
    bool in_frustum;
};

float sampleShadow3x3PCF(float2 shadow_uv, float shadow_depth) {
    float step_uv = frame.shadow_inv_resolution;
    float sum = 0.0;
    [unroll]
    for (int y = -1; y <= 1; y++) {
        [unroll]
        for (int x = -1; x <= 1; x++) {
            float2 offset = float2(float(x), float(y)) * step_uv;
            sum += shadow_map.SampleCmpLevelZero(shadow_sampler, shadow_uv + offset, shadow_depth);
        }
    }
    return sum * (1.0 / 9.0);
}

// 9-tap 5x5 bilinear tent PCF (weights sum to 144).
float sampleShadowTent5x5(float2 shadow_uv, float shadow_depth) {
    float2 texel_coord = shadow_uv * frame.shadow_resolution - 0.5;
    float2 base_texel = floor(texel_coord);
    float2 frac_texel = texel_coord - base_texel;
    float inv_res = frame.shadow_inv_resolution;

    float uw0 = 4.0 - 3.0 * frac_texel.x;
    float uw1 = 7.0;
    float uw2 = 1.0 + 3.0 * frac_texel.x;
    float u0 = -2.0 + (3.0 - 2.0 * frac_texel.x) / uw0;
    float u1 = (3.0 + frac_texel.x) / uw1;
    float u2 = 2.0 + frac_texel.x / uw2;

    float vw0 = 4.0 - 3.0 * frac_texel.y;
    float vw1 = 7.0;
    float vw2 = 1.0 + 3.0 * frac_texel.y;
    float v0 = -2.0 + (3.0 - 2.0 * frac_texel.y) / vw0;
    float v1 = (3.0 + frac_texel.y) / vw1;
    float v2 = 2.0 + frac_texel.y / vw2;

    float u_offsets[3] = { u0, u1, u2 };
    float v_offsets[3] = { v0, v1, v2 };
    float u_weights[3] = { uw0, uw1, uw2 };
    float v_weights[3] = { vw0, vw1, vw2 };

    float sum = 0.0;
    [unroll]
    for (int y = 0; y < 3; y++) {
        [unroll]
        for (int x = 0; x < 3; x++) {
            float2 sample_uv = (base_texel + float2(u_offsets[x], v_offsets[y]) + 0.5) * inv_res;
            float tap = shadow_map.SampleCmpLevelZero(shadow_sampler, sample_uv, shadow_depth);
            sum += tap * (u_weights[x] * v_weights[y]);
        }
    }
    return sum * (1.0 / 144.0);
}

// 16-tap 7x7 bilinear tent PCF (weights sum to 1024).
float sampleShadowTent7x7(float2 shadow_uv, float shadow_depth) {
    float2 texel_coord = shadow_uv * frame.shadow_resolution - 0.5;
    float2 base_texel = floor(texel_coord);
    float2 frac_texel = texel_coord - base_texel;
    float inv_res = frame.shadow_inv_resolution;

    float uw0 = 5.0 - 4.0 * frac_texel.x;
    float uw1 = 15.0 - 4.0 * frac_texel.x;
    float uw2 = 11.0 + 4.0 * frac_texel.x;
    float uw3 = 1.0 + 4.0 * frac_texel.x;
    float u0 = -3.0 + (4.0 - 3.0 * frac_texel.x) / uw0;
    float u1 = -1.0 + (8.0 - frac_texel.x) / uw1;
    float u2 = 1.0 + (4.0 + 3.0 * frac_texel.x) / uw2;
    float u3 = 3.0 + frac_texel.x / uw3;

    float vw0 = 5.0 - 4.0 * frac_texel.y;
    float vw1 = 15.0 - 4.0 * frac_texel.y;
    float vw2 = 11.0 + 4.0 * frac_texel.y;
    float vw3 = 1.0 + 4.0 * frac_texel.y;
    float v0 = -3.0 + (4.0 - 3.0 * frac_texel.y) / vw0;
    float v1 = -1.0 + (8.0 - frac_texel.y) / vw1;
    float v2 = 1.0 + (4.0 + 3.0 * frac_texel.y) / vw2;
    float v3 = 3.0 + frac_texel.y / vw3;

    float u_offsets[4] = { u0, u1, u2, u3 };
    float v_offsets[4] = { v0, v1, v2, v3 };
    float u_weights[4] = { uw0, uw1, uw2, uw3 };
    float v_weights[4] = { vw0, vw1, vw2, vw3 };

    float sum = 0.0;
    [unroll]
    for (int y = 0; y < 4; y++) {
        [unroll]
        for (int x = 0; x < 4; x++) {
            float2 sample_uv = (base_texel + float2(u_offsets[x], v_offsets[y]) + 0.5) * inv_res;
            float tap = shadow_map.SampleCmpLevelZero(shadow_sampler, sample_uv, shadow_depth);
            sum += tap * (u_weights[x] * v_weights[y]);
        }
    }
    return sum * (1.0 / 1024.0);
}

float sampleShadowFiltered(float2 shadow_uv, float shadow_depth) {
    if (frame.shadow_filter_mode == 0) {
        return shadow_map.SampleCmpLevelZero(shadow_sampler, shadow_uv, shadow_depth);
    }
    if (frame.shadow_filter_mode == 1) {
        return sampleShadow3x3PCF(shadow_uv, shadow_depth);
    }
    if (frame.shadow_filter_mode == 2) {
        return sampleShadowTent5x5(shadow_uv, shadow_depth);
    }
    return sampleShadowTent7x7(shadow_uv, shadow_depth);
}

ShadowSample evaluateShadow(
    float3 world_position,
    float3 geometric_normal,
    float geometric_n_dot_l
) {
    ShadowSample result;
    result.visibility = 1.0;
    result.edge_fade = 0.0;
    result.in_frustum = false;

    if (frame.shadow_enabled == 0) {
        return result;
    }

    // Offset along the geometric normal so grazing surfaces avoid self-shadowing.
    float slope_scale = saturate(1.0 - geometric_n_dot_l);
    float normal_offset = frame.shadow_texel_world_size * frame.shadow_normal_bias_texels *
        (0.25 + 0.75 * slope_scale);
    float3 biased_position = world_position + geometric_normal * normal_offset;

    float4 light_clip = mul(frame.light_view_projection, float4(biased_position, 1.0));
    float3 light_ndc = light_clip.xyz / light_clip.w;
    // Vulkan NDC +Y and texture +V both point down, and depth is already in [0, 1].
    float2 shadow_uv = light_ndc.xy * 0.5 + 0.5;
    float shadow_depth = light_ndc.z;

    if (any(shadow_uv < 0.0) || any(shadow_uv > 1.0) ||
        shadow_depth <= 0.0 || shadow_depth >= 1.0)
    {
        return result;
    }

    result.in_frustum = true;
    float raw_visibility = sampleShadowFiltered(shadow_uv, shadow_depth);

    if (frame.shadow_edge_fade_fraction > 0.0) {
        float edge_distance = max(abs(light_ndc.x), abs(light_ndc.y));
        float fade_start = 1.0 - frame.shadow_edge_fade_fraction;
        float fade = smoothstep(fade_start, 1.0, edge_distance);
        result.edge_fade = fade;
        result.visibility = lerp(raw_visibility, 1.0, fade);
        return result;
    }

    result.visibility = raw_visibility;
    return result;
}

VertexOutput buildVertexOutput(
    Transform transform,
    uint material_index,
    float3 local_position,
    float3 local_normal,
    float2 uv,
    float4 local_tangent,
    bool is_character
) {
    float3 scaled_position = local_position * transform.scale;
    float3 world_position =
        rotateByQuaternion(transform.rotation, scaled_position) +
        transform.position;

    // Strictly positive TRS scale has inverse-transpose (R * S)^-T = R * S^-1 for normals,
    // while surface tangents transform directly by R * S.
    float3 unnormalized_world_normal =
        rotateByQuaternion(transform.rotation, local_normal / transform.scale);
    float world_normal_length_sq = dot(unnormalized_world_normal, unnormalized_world_normal);
    float3 world_normal = world_normal_length_sq > 1e-20
        ? unnormalized_world_normal * rsqrt(world_normal_length_sq)
        : float3(0.0, 1.0, 0.0);

    // A zero tangent marks "no usable tangent frame"; keep it zero (normalize(0) is NaN) so the
    // fragment stage skips normal-map perturbation.
    float3 rotated_tangent = rotateByQuaternion(
        transform.rotation,
        local_tangent.xyz * transform.scale
    );
    float rotated_tangent_length_sq = dot(rotated_tangent, rotated_tangent);
    float3 world_tangent = rotated_tangent_length_sq > 1e-12
        ? rotated_tangent * rsqrt(rotated_tangent_length_sq)
        : float3(0.0, 0.0, 0.0);

    VertexOutput output;
    output.position = mul(frame.view_projection, float4(world_position, 1.0));
    output.world_position = world_position;
    output.world_normal = world_normal;
    output.world_tangent = float4(world_tangent, local_tangent.w);
    output.uv = uv;
    output.material_index = material_index;
    output.is_character = is_character ? 1u : 0u;
    return output;
}

[shader("vertex")]
VertexOutput vertexMainStatic(VertexInput input, uint instance_index : SV_VulkanInstanceID) {
    // SV_VulkanInstanceID reads BuiltIn InstanceIndex (`firstInstance + instance`) directly,
    // allowing multi-draw indirect to index into `instances` with zero push constants.
    GPUInstance instance = instances[instance_index];
    return buildVertexOutput(
        instance.transform,
        instance.material_index,
        input.position,
        input.normal,
        input.uv,
        input.tangent,
        false
    );
}

[shader("vertex")]
VertexOutput vertexMainSkinned(
    SkinnedVertexInput input,
    uint instance_index : SV_VulkanInstanceID
) {
    GPUSkinnedInstance instance = skinned_instances[instance_index];
    uint base = instance.skin_offset;
    column_major float4x4 skin_matrix =
        joint_matrices[base + input.joints.x] * input.weights.x +
        joint_matrices[base + input.joints.y] * input.weights.y +
        joint_matrices[base + input.joints.z] * input.weights.z +
        joint_matrices[base + input.joints.w] * input.weights.w;

    float3 skinned_position = mul(skin_matrix, float4(input.position, 1.0)).xyz;

    // Extract the 3x3 linear columns explicitly (HLSL `m[row][col]` indexes rows first).
    float3 column_x = float3(skin_matrix[0][0], skin_matrix[1][0], skin_matrix[2][0]);
    float3 column_y = float3(skin_matrix[0][1], skin_matrix[1][1], skin_matrix[2][1]);
    float3 column_z = float3(skin_matrix[0][2], skin_matrix[1][2], skin_matrix[2][2]);

    // Signed 3x3 cofactor (`sign(det) * det * M^-T`) handles non-uniform bone scale cleanly
    // without dividing by small determinants (e.g. `0.01`-scaled bones).
    // NOTE(mirrored-skinning): Negative-determinant bones also invert triangle winding, so
    // mirrored skinned parts are currently back-face culled until dynamic cull mode /
    // `doubleSided` support is added; flipping normal and tangent sign here keeps shading ready.
    float3 cofactor_x = cross(column_y, column_z);
    float3 cofactor_y = cross(column_z, column_x);
    float3 cofactor_z = cross(column_x, column_y);
    float determinant = dot(column_x, cofactor_x);
    float determinant_sign = determinant < 0.0 ? -1.0 : 1.0;

    float3 raw_skinned_normal =
        (cofactor_x * input.normal.x + cofactor_y * input.normal.y + cofactor_z * input.normal.z) *
        determinant_sign;
    float skinned_normal_length_sq = dot(raw_skinned_normal, raw_skinned_normal);
    float3 skinned_normal = skinned_normal_length_sq > 1e-20
        ? raw_skinned_normal * rsqrt(skinned_normal_length_sq)
        : float3(0.0, 1.0, 0.0);

    float3 skinned_tangent =
        column_x * input.tangent.x + column_y * input.tangent.y + column_z * input.tangent.z;
    float skinned_tangent_w = input.tangent.w * determinant_sign;

    return buildVertexOutput(
        instance.transform,
        instance.material_index,
        skinned_position,
        skinned_normal,
        input.uv,
        float4(skinned_tangent, skinned_tangent_w),
        true
    );
}

// Linear HDR plus a 3-target G-buffer, from which the GI composite rebuilds F0 and the energy
// split: world normal + roughness, raw albedo + AO, metallic.
struct FragmentOutput {
    float4 hdr : SV_Target0;
    float4 normal_roughness : SV_Target1;
    float4 albedo_ao : SV_Target2;
    float2 metallic_emission : SV_Target3;
};

// Specular anti-aliasing (Kaplanyan & Hoffman 2016, Tokuyoshi & Kaplanyan 2019; Filament's
// defaults). When one pixel covers many normal-map bumps, a GGX lobe narrower than that spread
// turns into isolated single-pixel glints that reshuffle whenever a light or the camera moves.
// Widening `alpha^2` by the normal variance under the pixel turns them into a stable sheen.
// - Geometric term: screen-space derivatives of the shaded normal.
// - Toksvig term: linearly blitted normal-map mips average diverging normals into shorter vectors,
//   so `(1 - |n|) / |n|` is the variance the mip already hid. A small dead zone ignores 8-bit
//   quantization so smooth materials keep their mirror finish.
// Largest sun highlight the mesh pass writes: well inside fp16's 65504, leaving headroom for the
// GI composite added on top.
static const float specular_highlight_max = 16384.0;

static const float specular_aa_variance_scale = 0.15;
static const float specular_aa_kernel_max = 0.2;
static const float specular_aa_toksvig_dead_zone = 0.02;

float hiddenNormalVariance(float normal_map_length, float normal_scale) {
    float shortening = max(1.0 - normal_map_length - specular_aa_toksvig_dead_zone, 0.0);
    // `normal_scale` scales the tangent-plane slope, so it scales the slope variance squared.
    return (shortening / max(normal_map_length, 1e-4)) * (normal_scale * normal_scale);
}

float filterSpecularRoughness(
    float roughness,
    float3 shaded_normal,
    float hidden_normal_variance
) {
    float3 normal_dx = ddx(shaded_normal);
    float3 normal_dy = ddy(shaded_normal);
    float geometric_variance =
        specular_aa_variance_scale * (dot(normal_dx, normal_dx) + dot(normal_dy, normal_dy));
    float kernel =
        min(2.0 * (geometric_variance + hidden_normal_variance), specular_aa_kernel_max);
    float alpha = roughness * roughness;
    float filtered_alpha_sq = saturate(alpha * alpha + kernel);
    return sqrt(sqrt(filtered_alpha_sq));
}

FragmentOutput makeDebugOutput(float4 color) {
    FragmentOutput output;
    output.hdr = color;
    output.normal_roughness = float4(0.0, 0.0, 0.0, 0.0);
    output.albedo_ao = float4(0.0, 0.0, 0.0, 1.0);
    output.metallic_emission = float2(0.0, 0.0);
    return output;
}

// What the textures say about the surface under one pixel, before any light reaches it.
struct Surface {
    float3 normal; // World space.
    float hidden_normal_variance; // Bumps the normal map's mips averaged away.
    float unfiltered_shine; // Share of the specular anti-aliasing to skip.
    float3 albedo;
    float roughness; // Before specular anti-aliasing.
    float metallic;
    float occlusion;
    float3 emissive;
    float height_meters; // Above the lowest point of the height map.
};

// Hashes two integers to two evenly spread values in [0, 1) (Jarzynski & Olano 2020, `pcg2d`).
float2 hashCell(int2 cell) {
    uint2 state = uint2(cell) * 1664525u + 1013904223u;
    state.x += state.y * 1664525u;
    state.y += state.x * 1664525u;
    state ^= state >> 16u;
    state.x += state.y * 1664525u;
    state.y += state.x * 1664525u;
    state ^= state >> 16u;
    return float2(state >> 8u) * (1.0 / 16777216.0);
}

float valueNoise(float2 position) {
    int2 cell = int2(floor(position));
    float2 local = frac(position);
    float2 blend = local * local * (3.0 - 2.0 * local);
    float near_row = lerp(hashCell(cell).x, hashCell(cell + int2(1, 0)).x, blend.x);
    float far_row = lerp(hashCell(cell + int2(0, 1)).x, hashCell(cell + int2(1, 1)).x, blend.x);
    return lerp(near_row, far_row, blend.y);
}

// Patches of about `1 / brightness_patches_per_repeat` repeats, with smaller ones on top, so that
// their outlines look less round.
float materialBrightness(GPUMaterial material, float2 uv) {
    if (material.brightness_variation <= 0.0) {
        return 1.0;
    }
    float2 position = uv * material.brightness_patches_per_repeat;
    float noise = 0.68 * valueNoise(position) + 0.32 * valueNoise(position * 2.7 + 19.0);
    return 1.0 + material.brightness_variation * (noise * 2.0 - 1.0);
}

// Hex tiling (Heitz & Neyret 2018, Mikkelsen 2022). Every hexagon shows the texture shifted by a
// random offset, and every point blends the hexagons around the three nearest centers.
struct TileSamples {
    float2 uv[3];
    float3 weights; // Add up to 1. Only the first one is set without hex tiling.
};

static const float hex_cells_per_repeat = 1.25;
// Between two hexagons, the one with the higher surface shows, so a stone of one covers the stones
// of the other. An average of both would look like see-through stones. This is how far, in weight,
// the height can push the border, and how wide the border fades.
static const float tile_height_influence = 0.4;
static const float tile_fade = 0.06;

TileSamples findTileSamples(float2 uv, bool hex_tiling) {
    TileSamples tiles;
    tiles.uv[0] = uv;
    tiles.uv[1] = uv;
    tiles.uv[2] = uv;
    tiles.weights = float3(1.0, 0.0, 0.0);
    if (!hex_tiling) {
        return tiles;
    }

    // Skewed so that the hexagons' centers fall on whole numbers. Each unit square holds two
    // triangles of three centers, and the weights are the position within the triangle.
    float2 position = uv * hex_cells_per_repeat;
    float2 skewed = float2(position.x - position.y * 0.57735027, position.y * 1.15470054);
    int2 cell = int2(floor(skewed));
    float2 local = frac(skewed);
    float remainder = 1.0 - local.x - local.y;
    int2 centers[3];
    if (remainder > 0.0) {
        tiles.weights = float3(remainder, local.y, local.x);
        centers[0] = cell;
        centers[1] = cell + int2(0, 1);
        centers[2] = cell + int2(1, 0);
    } else {
        tiles.weights = float3(-remainder, 1.0 - local.y, 1.0 - local.x);
        centers[0] = cell + int2(1, 1);
        centers[1] = cell + int2(1, 0);
        centers[2] = cell + int2(0, 1);
    }
    [unroll]
    for (int index = 0; index < 3; index++) {
        tiles.uv[index] = uv + hashCell(centers[index]);
    }
    return tiles;
}

// `uv_dx` and `uv_dy` describe the unshifted UV, because the shifts jump between hexagons.
float4 sampleTiles(uint texture_index, TileSamples tiles, float2 uv_dx, float2 uv_dy) {
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    [unroll]
    for (int index = 0; index < 3; index++) {
        if (tiles.weights[index] > 0.0) {
            sum += tiles.weights[index] * bindless_textures[
                NonUniformResourceIndex(texture_index)
            ].SampleGrad(material_sampler, tiles.uv[index], uv_dx, uv_dy);
        }
    }
    return sum;
}

// Reads the ORM texture and lets its height, in alpha, decide where hexagons meet. Leaves weights
// only for hexagons that show, which spares the other textures' reads: mostly just one is left.
float4 sampleTilesByHeight(
    uint orm_texture_index,
    inout TileSamples tiles,
    float2 uv_dx,
    float2 uv_dy
) {
    float3 weights = tiles.weights;
    // However high its surface, a hexagon below this weight cannot show.
    float weight_min =
        max(weights.x, max(weights.y, weights.z)) - tile_height_influence - tile_fade;
    float4 samples[3];
    float3 scores;
    [unroll]
    for (int index = 0; index < 3; index++) {
        samples[index] = float4(0.0, 0.0, 0.0, 0.0);
        scores[index] = -1.0;
        if (weights[index] > max(weight_min, 0.0)) {
            samples[index] = bindless_textures[
                NonUniformResourceIndex(orm_texture_index)
            ].SampleGrad(material_sampler, tiles.uv[index], uv_dx, uv_dy);
            scores[index] = weights[index] + tile_height_influence * samples[index].a;
        }
    }
    float score_max = max(scores.x, max(scores.y, scores.z));
    float3 shares = max(scores - (score_max - tile_fade), 0.0);
    tiles.weights = shares / (shares.x + shares.y + shares.z);
    return samples[0] * tiles.weights.x + samples[1] * tiles.weights.y +
        samples[2] * tiles.weights.z;
}

// Applies a tangent-space normal. Its X and Y are already scaled by the material's `normal_scale`.
float3 perturbNormal(
    float3 geometric_normal,
    float3 tangent,
    float handedness,
    float3 tangent_normal
) {
    float3 bitangent = cross(geometric_normal, tangent) * handedness;
    float3 perturbed =
        tangent * tangent_normal.x +
        bitangent * tangent_normal.y +
        geometric_normal * tangent_normal.z;
    float perturbed_length_sq = dot(perturbed, perturbed);
    return perturbed_length_sq > 1e-12
        ? perturbed * rsqrt(perturbed_length_sq)
        : geometric_normal;
}

Surface evaluateMaterial(
    GPUMaterial material,
    VertexOutput input,
    float3 geometric_normal
) {
    // glTF 2.0 metallic-roughness + packed ORM: base_color and emissive are hardware sRGB-decoded;
    // ORM is linear UNORM with R = ambient occlusion, G = roughness, B = metallic.
    float3 map_sample;
    float3 base_color_sample;
    float4 orm_sample;
    float3 emissive_sample;
    // `material_index` is constant across a triangle, so all pixels of a quad take the same side
    // and texture derivatives stay well-defined.
    if ((material.flags & material_flag_hex_tiling) != 0u) {
        float2 uv_dx = ddx(input.uv);
        float2 uv_dy = ddy(input.uv);
        TileSamples tiles = findTileSamples(input.uv, true);
        orm_sample = sampleTilesByHeight(material.orm_texture_index, tiles, uv_dx, uv_dy);
        map_sample = sampleTiles(material.normal_texture_index, tiles, uv_dx, uv_dy).rgb;
        base_color_sample = sampleTiles(material.base_color_texture_index, tiles, uv_dx, uv_dy).rgb;
        emissive_sample = sampleTiles(material.emissive_texture_index, tiles, uv_dx, uv_dy).rgb;
    } else {
        map_sample = bindless_textures[
            NonUniformResourceIndex(material.normal_texture_index)
        ].Sample(material_sampler, input.uv).rgb;
        base_color_sample = bindless_textures[
            NonUniformResourceIndex(material.base_color_texture_index)
        ].Sample(material_sampler, input.uv).rgb;
        orm_sample = bindless_textures[
            NonUniformResourceIndex(material.orm_texture_index)
        ].Sample(material_sampler, input.uv);
        emissive_sample = bindless_textures[
            NonUniformResourceIndex(material.emissive_texture_index)
        ].Sample(material_sampler, input.uv).rgb;
    }
    map_sample = map_sample * 2.0 - 1.0;

    Surface surface;
    surface.normal = geometric_normal;
    // Specular AA widens roughness by the normal map's hidden variance only where it is applied.
    surface.hidden_normal_variance = 0.0;
    surface.unfiltered_shine = 0.0;
    float normal_scale = material.normal_scale;
    float3 orthogonal_tangent = input.world_tangent.xyz -
        geometric_normal * dot(geometric_normal, input.world_tangent.xyz);
    float tangent_length_sq = dot(orthogonal_tangent, orthogonal_tangent);
    // Without a normal map (`normal_scale == 0.0`) or a usable tangent, keep the mesh's normal.
    if (normal_scale != 0.0 && tangent_length_sq > 1e-12) {
        surface.normal = perturbNormal(
            geometric_normal,
            orthogonal_tangent * rsqrt(tangent_length_sq),
            // Use only the sign of `w`: interpolating mixed +/-1 across a triangle would otherwise
            // shrink the bitangent toward zero.
            input.world_tangent.w < 0.0 ? -1.0 : 1.0,
            float3(map_sample.xy * normal_scale, map_sample.z)
        );
        surface.hidden_normal_variance = hiddenNormalVariance(length(map_sample), normal_scale);
    }
    surface.albedo = material.base_color.rgb * base_color_sample *
        materialBrightness(material, input.uv);
    surface.roughness = clamp(material.roughness * orm_sample.g, 0.04, 1.0);
    surface.metallic = saturate(material.metallic * orm_sample.b);
    surface.occlusion = lerp(1.0, orm_sample.r, material.occlusion_strength);
    surface.emissive = material.emissive_factor * emissive_sample;
    surface.height_meters = orm_sample.a * material.height_meters;
    return surface;
}

// Dirt and shade gather in the crease where two layers meet, up to this height difference on both
// sides of it. The crease also darkens direct light, because layers cast no shadows on each other.
static const float layer_contact_height_meters = 0.022;
static const float layer_contact_brightness = 0.45;
// Point lights fade out where occlusion is strong: at 0.4, low flames leave the creases black.
static const float layer_contact_occlusion = 0.7;
// Water creeps this far up from the puddles, and this deep into the ground before they form.
static const float damp_height_meters = 0.045;
static const float puddle_roughness = 0.07;
// A film of water evens out part of the bumps on soaked surfaces.
static const float wet_film_normal_scale = 0.7;
// Soaked surfaces skip this share of the specular anti-aliasing, which would dull bumpy stones
// until they look dry. More looks wetter, but flickers when the camera moves.
static const float wet_film_shine = 0.8;
// Shows instead of the ground where the water is murky.
static const float3 puddle_albedo = float3(0.028, 0.023, 0.017);

// `film` is how soaked the surface is by itself, and `damp` how much water the ground adds. The
// normal is left to the caller.
void wetSurface(inout Surface surface, float damp, float film) {
    damp = max(damp, film);
    if (damp > 0.0) {
        // Water fills the pores of rough surfaces, which darkens them, and smooths them over.
        // Metal and polished stone have no pores.
        float porosity = saturate((surface.roughness - 0.3) / 0.5) * (1.0 - surface.metallic);
        surface.albedo *= lerp(1.0, 0.45, porosity * damp);
        surface.roughness = max(surface.roughness * lerp(1.0, 0.55, damp), 0.04);
        surface.hidden_normal_variance *=
            lerp(1.0, wet_film_normal_scale * wet_film_normal_scale, film);
    }
    surface.unfiltered_shine = wet_film_shine * film;
}

struct Ground {
    Surface surface; // Its height includes the water that covers it.
    float water_level_meters; // Above the lowest point of the ground, also where that is dry.
    bool is_under_water;
};

// Lays the layers over each other by height, then lets water rise from the lowest spots. `position`
// is world X and Z. Its derivatives come from the caller, which may be in a branch.
Ground evaluateGround(
    GPULayeredMaterial layered,
    float2 position,
    float2 position_dx,
    float2 position_dy,
    float3 geometric_normal
) {
    // The clamp sampler lets the mask's edge continue outward. The mask needs no mips: from the
    // game's camera its texels are larger than pixels.
    float4 mask = bindless_textures[
        NonUniformResourceIndex(layered.mask_texture_index)
    ].SampleLevel(
        brdf_lut_sampler,
        (position - layered.mask_min) * layered.mask_inverse_size,
        0.0
    );
    float amounts[material_layer_count] = { 1.0, mask.r, mask.g, mask.b, mask.a };

    // Edges between layers blend over this much height: sharp, but never sharper than a pixel.
    float pixel_size_meters = max(length(position_dx), length(position_dy));
    float fade_meters = max(0.004, 0.4 * pixel_size_meters);

    // First find out which layers show, from their heights alone, because the other textures are
    // only worth reading for those.
    float weights[material_layer_count] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    // Only the weights, because keeping every layer's hexagons costs more than finding those of the
    // few that show again: 0.4 ms for the garden on an M4.
    float3 tile_weights[material_layer_count];
    float3 orm_samples[material_layer_count];
    float relief_meters = 0.0; // Of the topmost layer so far, above its own lowest point.
    // Of all layers so far, even where their amount is 0: a limit that changes from place to place
    // would leave a step in the layers above.
    float relief_max_meters = 0.0;
    float contact = 0.0;
    [unroll]
    for (uint index = 0; index < material_layer_count; index++) {
        GPUMaterialLayer layer = layered.layers[index];
        tile_weights[index] = float3(0.0, 0.0, 0.0);
        orm_samples[index] = float3(1.0, 1.0, 0.0);
        if (layer.material_index == material_layer_none) {
            continue;
        }
        float relief_max_below_meters = relief_max_meters;
        relief_max_meters = max(relief_max_meters, layer.height_meters);
        if (amounts[index] <= 0.0) {
            continue;
        }
        GPUMaterial material = materials[layer.material_index];
        TileSamples tiles = findTileSamples(
            position * layer.repeats_per_meter,
            (material.flags & material_flag_hex_tiling) != 0u
        );
        float4 orm_sample = sampleTilesByHeight(
            material.orm_texture_index,
            tiles,
            position_dx * layer.repeats_per_meter,
            position_dy * layer.repeats_per_meter
        );
        tile_weights[index] = tiles.weights;
        orm_samples[index] = orm_sample.rgb;

        float layer_relief_meters = orm_sample.a * layer.height_meters;
        float weight = 1.0;
        if (index > 0) {
            // The amount lifts the layer from just below the ground, where nothing shows, to just
            // above the highest point there can be, where it covers everything.
            float lift_meters = lerp(
                -(layer.height_meters + fade_meters),
                relief_max_below_meters + fade_meters,
                amounts[index]
            );
            float rise_meters = layer_relief_meters + lift_meters - relief_meters;
            weight = smoothstep(-fade_meters, fade_meters, rise_meters);
            // Nothing meets where the layer is absent or covers everything.
            float closeness = saturate(1.0 - abs(rise_meters) / layer_contact_height_meters);
            float is_partial = saturate(8.0 * amounts[index] * (1.0 - amounts[index]));
            contact = max(contact * (1.0 - weight), closeness * is_partial);
        }
        [unroll]
        for (uint below = 0; below < index; below++) {
            weights[below] *= 1.0 - weight;
        }
        weights[index] = weight;
        relief_meters = lerp(relief_meters, layer_relief_meters, weight);
    }

    // Comes before the other textures, because bumps below the water need no reading.
    float damp = 0.0;
    float depth_meters = -1.0;
    float water_level_meters = -damp_height_meters;
    if (layered.water_depth_meters > 0.0 && mask.a > 0.0) {
        water_level_meters = lerp(-damp_height_meters, layered.water_depth_meters, mask.a);
        damp = smoothstep(-damp_height_meters, 0.0, water_level_meters - relief_meters);
        // Water runs off slopes, and leaves them damp: from 6 degrees on, and all of it at 11.
        float level_ground = smoothstep(0.98, 0.995, geometric_normal.y);
        depth_meters = lerp(-damp_height_meters, water_level_meters, level_ground) - relief_meters;
    }
    bool is_under_water = depth_meters > 0.0;

    Surface surface;
    surface.albedo = float3(0.0, 0.0, 0.0);
    surface.roughness = 0.0;
    surface.metallic = 0.0;
    surface.occlusion = 0.0;
    surface.emissive = float3(0.0, 0.0, 0.0);
    surface.hidden_normal_variance = 0.0;
    float3 tangent_normal = float3(0.0, 0.0, 0.0);
    float film = 0.0;
    [unroll]
    for (uint index = 0; index < material_layer_count; index++) {
        float weight = weights[index];
        if (weight <= 0.001) {
            continue;
        }
        GPUMaterialLayer layer = layered.layers[index];
        GPUMaterial material = materials[layer.material_index];
        float2 uv_dx = position_dx * layer.repeats_per_meter;
        float2 uv_dy = position_dy * layer.repeats_per_meter;
        TileSamples tiles = findTileSamples(
            position * layer.repeats_per_meter,
            (material.flags & material_flag_hex_tiling) != 0u
        );
        tiles.weights = tile_weights[index];
        float3 base_color_sample =
            sampleTiles(material.base_color_texture_index, tiles, uv_dx, uv_dy).rgb;
        float3 orm_sample = orm_samples[index];

        float3 layer_normal = float3(0.0, 0.0, 1.0);
        if (material.normal_scale != 0.0 && !is_under_water) {
            float3 map_sample =
                sampleTiles(material.normal_texture_index, tiles, uv_dx, uv_dy).rgb * 2.0 - 1.0;
            layer_normal = float3(map_sample.xy * material.normal_scale, map_sample.z);
            surface.hidden_normal_variance +=
                weight * hiddenNormalVariance(length(map_sample), material.normal_scale);
        }
        tangent_normal += weight * layer_normal;
        surface.albedo += weight * material.base_color.rgb * base_color_sample *
            materialBrightness(material, position * layer.repeats_per_meter);
        surface.roughness += weight * clamp(material.roughness * orm_sample.g, 0.04, 1.0);
        surface.metallic += weight * saturate(material.metallic * orm_sample.b);
        surface.occlusion += weight * lerp(1.0, orm_sample.r, material.occlusion_strength);
        film += weight * layer.surface_wetness;
        if (any(material.emissive_factor > 0.0)) {
            surface.emissive += weight * material.emissive_factor *
                sampleTiles(material.emissive_texture_index, tiles, uv_dx, uv_dy).rgb;
        }
    }
    surface.albedo *= lerp(1.0, layer_contact_brightness, contact);
    surface.occlusion *= lerp(1.0, layer_contact_occlusion, contact);

    wetSurface(surface, damp, film);
    tangent_normal.xy *= lerp(1.0, wet_film_normal_scale, film);
    // A pixel is either ground or water. One in between would be as flat as water but reflect as
    // broadly as rough ground, and draw a bright line along every shore.
    if (is_under_water) {
        float murkiness = 1.0 - exp(-layered.water_murkiness_per_meter * depth_meters);
        surface.albedo = lerp(surface.albedo, puddle_albedo, murkiness);
        surface.roughness = puddle_roughness;
        surface.metallic = 0.0;
        surface.occlusion = 1.0;
        // The bend at the shore is not part of the water's surface.
        surface.unfiltered_shine = 1.0;
    }

    // The textures run along world X and Z, whatever the mesh's own tangents are.
    float3 tangent = float3(1.0, 0.0, 0.0) - geometric_normal * geometric_normal.x;
    float tangent_length_sq = dot(tangent, tangent);
    tangent = tangent_length_sq > 1e-6
        ? tangent * rsqrt(tangent_length_sq)
        : float3(0.0, 0.0, 1.0);
    surface.normal = perturbNormal(geometric_normal, tangent, 1.0, tangent_normal);
    surface.height_meters = relief_meters + max(depth_meters, 0.0);

    Ground ground;
    ground.surface = surface;
    ground.water_level_meters = water_level_meters;
    ground.is_under_water = is_under_water;
    return ground;
}

// The material values are mixed, not the light they reflect, so that every light sees one surface.
Surface mixSurfaces(Surface ground, Surface object, float object_share) {
    Surface mixed;
    float3 normal = lerp(ground.normal, object.normal, object_share);
    float normal_length_sq = dot(normal, normal);
    mixed.normal = normal_length_sq > 1e-6 ? normal * rsqrt(normal_length_sq) : ground.normal;
    mixed.hidden_normal_variance =
        lerp(ground.hidden_normal_variance, object.hidden_normal_variance, object_share);
    mixed.unfiltered_shine = lerp(ground.unfiltered_shine, object.unfiltered_shine, object_share);
    mixed.albedo = lerp(ground.albedo, object.albedo, object_share);
    mixed.roughness = lerp(ground.roughness, object.roughness, object_share);
    mixed.metallic = lerp(ground.metallic, object.metallic, object_share);
    mixed.occlusion = lerp(ground.occlusion, object.occlusion, object_share);
    mixed.emissive = lerp(ground.emissive, object.emissive, object_share);
    mixed.height_meters = lerp(ground.height_meters, object.height_meters, object_share);
    return mixed;
}

// Fades an object into the ground it stands on (Sannikov, ExileCon 2026, "height contact fade"):
// where the ground's height map is higher than the object, the object's pixel shows the ground. The
// mesh itself stays whole and keeps the depth test, so neither shadows nor GI see a difference.
Surface evaluateGroundedMaterial(
    GPUMaterial material,
    GPUGroundContact contact,
    VertexOutput input,
    float3 geometric_normal
) {
    float floor_distance_meters =
        dot(contact.floor_normal, input.world_position) - contact.floor_offset_meters;
    // Ground shows where the view ray meets the floor, as on the floor next to the object. Straight
    // below the pixel instead, one spot of ground would smear all the way up a steep side.
    float3 view_dir = normalize(frame.camera_position - input.world_position);
    float view_slope = max(dot(contact.floor_normal, view_dir), 0.2); // Limits very flat views.
    float2 position =
        input.world_position.xz - view_dir.xz * (floor_distance_meters / view_slope);
    float2 position_dx = ddx(position);
    float2 position_dy = ddy(position);
    float3 world_dx = ddx(input.world_position);
    float3 world_dy = ddy(input.world_position);

    Surface object = evaluateMaterial(material, input, geometric_normal);
    float film = contact.surface_wetness;
    if (film > 0.0) {
        object.normal = normalize(
            lerp(geometric_normal, object.normal, lerp(1.0, wet_film_normal_scale, film))
        );
    }
    // The mesh is the top of the object's bumps, and gaps go into it. On a steep side that is
    // sideways, so they are hardly lower than the mesh there. If they were, ground and water would
    // climb up the cracks and cut off bits of rock below them.
    float gap_meters = material.height_meters - object.height_meters;
    float upward = saturate(dot(geometric_normal, contact.floor_normal));
    object.height_meters = floor_distance_meters - gap_meters * upward;

    GPULayeredMaterial layered = layered_materials[contact.layered_material_index];
    float pixel_size_meters = sqrt(max(dot(world_dx, world_dx), dot(world_dy, world_dy)));
    // Never 0, which `smoothstep` cannot take.
    float fade_meters = max(contact.fade_meters, max(0.4 * pixel_size_meters, 1e-4));
    float water_reach_meters =
        layered.water_depth_meters > 0.0 ? layered.water_depth_meters + damp_height_meters : 0.0;
    float reach_meters = max(
        contact.ground_height_meters_max + max(fade_meters, layer_contact_height_meters),
        water_reach_meters
    );
    if (object.height_meters > reach_meters) {
        wetSurface(object, 0.0, film);
        return object;
    }

    // Seen from the floor's side: right where the mesh meets the floor, both show the same.
    Ground ground =
        evaluateGround(layered, position, position_dx, position_dy, contact.floor_normal);
    float damp = layered.water_depth_meters > 0.0
        ? smoothstep(-damp_height_meters, 0.0, ground.water_level_meters - object.height_meters)
        : 0.0;
    wetSurface(object, damp, film);

    float rise_meters = object.height_meters - ground.surface.height_meters;
    if (ground.is_under_water) {
        // As on the ground itself, nothing is half water.
        return rise_meters > 0.0 ? object : ground.surface;
    }
    // The fade starts at the ground's surface and lies above it. If it reached below, the object
    // would show through at the floor, and its outline would come back.
    Surface surface = mixSurfaces(
        ground.surface,
        object,
        smoothstep(0.0, fade_meters, rise_meters)
    );
    // The same crease as between layers. On the ground's side it has to end before the floor does,
    // because the floor next to the object knows nothing of it.
    float crease_reach_meters = rise_meters > 0.0
        ? layer_contact_height_meters
        : min(layer_contact_height_meters, ground.surface.height_meters);
    float crease = saturate(1.0 - abs(rise_meters) / max(crease_reach_meters, 1e-4));
    // A dark line through the middle of a wide, soft fade would look like a crack.
    float sharpness = saturate(layer_contact_height_meters / fade_meters);
    crease *= sharpness * sharpness;
    surface.albedo *= lerp(1.0, layer_contact_brightness, crease);
    surface.occlusion *= lerp(1.0, layer_contact_occlusion, crease);
    return surface;
}

// Lights a surface. `material` supplies its flags, and for a layered one that is the base.
FragmentOutput shadeSurface(
    VertexOutput input,
    GPUMaterial material,
    Surface surface,
    float3 geometric_normal,
    float2 debug_uv
) {
    float3 normal = surface.normal;

    if (frame.debug_view == 1) {
        // Approximate sRGB-to-linear decode so axis colors stay vivid on the sRGB swapchain.
        float3 normal_rgb = normal * 0.5 + 0.5;
        return makeDebugOutput(float4(normal_rgb * normal_rgb, 1.0));
    }

    if (frame.debug_view == 2) {
        int2 cell = int2(floor(debug_uv * 4.0));
        float checker = float((cell.x + cell.y) & 1);
        float uv_shade = lerp(0.55, 1.0, checker);
        return makeDebugOutput(float4(material.base_color.rgb * uv_shade, material.base_color.a));
    }

    if (frame.debug_view == 3) {
        if (frame.shadow_enabled == 0) {
            return makeDebugOutput(float4(0.25, 0.25, 0.25, 1.0));
        }
        float geo_n_dot_l = max(dot(geometric_normal, frame.to_light), 0.0);
        ShadowSample debug_shadow = evaluateShadow(
            input.world_position,
            geometric_normal,
            geo_n_dot_l
        );
        if (!debug_shadow.in_frustum) {
            return makeDebugOutput(float4(0.14, 0.11, 0.08, 1.0));
        }
        // Show shadow visibility with a cyan tint over the frustum edge-fade band.
        float vis = debug_shadow.visibility;
        float3 shade = float3(vis * vis, vis * vis, vis * vis);
        shade = lerp(shade, float3(0.08, 0.45, 0.75), 0.35 * debug_shadow.edge_fade);
        return makeDebugOutput(float4(shade, 1.0));
    }

    // `brightness_variation` can lift it above 1, which the G-buffer cannot hold.
    float3 albedo = saturate(surface.albedo);
    // Derivatives stay valid here: every earlier `return` depends only on uniform `debug_view`.
    float roughness =
        filterSpecularRoughness(surface.roughness, normal, surface.hidden_normal_variance);
    if (surface.unfiltered_shine > 0.0) {
        roughness = lerp(roughness, surface.roughness, surface.unfiltered_shine);
    }
    float metallic = surface.metallic;
    float occlusion = surface.occlusion;

    float3 view_dir = normalize(frame.camera_position - input.world_position);
    // `Environment3D.assertValid` makes sure that `frame.to_light` is a unit vector.
    float3 light_dir = frame.to_light;
    float n_dot_v = max(dot(normal, view_dir), 1e-4);
    float n_dot_l = max(dot(normal, light_dir), 0.0);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 direct = float3(0.0, 0.0, 0.0);
    if (n_dot_l > 0.0) {
        // Looking straight into the light leaves no half vector, and a NaN would spread in bloom.
        float3 half_sum = light_dir + view_dir;
        float half_len_sq = dot(half_sum, half_sum);
        float3 half_vec = half_len_sq > 1e-8 ? (half_sum * rsqrt(half_len_sq)) : normal;
        float n_dot_h = max(dot(normal, half_vec), 0.0);
        float h_dot_v = max(dot(half_vec, view_dir), 0.0);

        float alpha = roughness * roughness;
        float alpha_sq = alpha * alpha;
        float denom = n_dot_h * n_dot_h * (alpha_sq - 1.0) + 1.0;
        float distribution = alpha_sq / (pi * denom * denom);

        float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
        float g_view = n_dot_v / (n_dot_v * (1.0 - k) + k);
        float g_light = n_dot_l / (n_dot_l * (1.0 - k) + k);
        float geometry = g_view * g_light;

        float3 fresnel = fresnelSchlick(h_dot_v, f0);
        float3 specular = (distribution * geometry * fresnel) / (4.0 * n_dot_v * n_dot_l + 1e-4);
        float3 diffuse = (1.0 - fresnel) * (1.0 - metallic) * albedo / pi;
        float geo_n_dot_l = max(dot(geometric_normal, light_dir), 0.0);
        ShadowSample shadow_sample = evaluateShadow(
            input.world_position,
            geometric_normal,
            geo_n_dot_l
        );
        // Shadows attenuate direct sunlight only, not ambient or emissive.
        float3 light_scale = frame.light_color * n_dot_l * shadow_sample.visibility;
        // A metal at roughness 0.04 facing the mirror angle peaks near `D = 1.2e5`: cap the
        // highlight (hue-preserving) so fp16 `hdr_image` never holds inf, which AgX and bloom
        // turn into NaN pixels. Tone mapping saturates far below the cap.
        float3 specular_radiance = specular * light_scale;
        float specular_peak =
            max(specular_radiance.r, max(specular_radiance.g, specular_radiance.b));
        if (specular_peak > specular_highlight_max) {
            specular_radiance *= specular_highlight_max / specular_peak;
        }
        direct = diffuse * light_scale + specular_radiance;
    }

    bool diffuse_gi_active = (frame.gi_enabled & 1u) != 0u;
    bool specular_gi_active = (frame.gi_enabled & 2u) != 0u;
    // Hemispheric ambient for whichever indirect lobes GI does not replace, so the sky is never
    // counted twice.
    float3 indirect = float3(0.0, 0.0, 0.0);
    if (!diffuse_gi_active || !specular_gi_active) {
        // Split-sum BRDF LUT with Fdez-Aguera (2019) multi-scattering energy conservation.
        float2 brdf = brdf_lut.SampleLevel(brdf_lut_sampler, float2(n_dot_v, roughness), 0.0).rg;
        float3 single_scatter_fresnel = f0 * brdf.x + brdf.y;
        float single_scatter_energy = brdf.x + brdf.y;
        float multi_scatter_energy = max(1.0 - single_scatter_energy, 0.0);
        float3 average_fresnel = f0 + (1.0 - f0) * (1.0 / 21.0);
        float3 multi_scatter_fresnel =
            multi_scatter_energy * single_scatter_fresnel * average_fresnel /
            max(1.0 - multi_scatter_energy * average_fresnel, 1e-4);
        float3 indirect_specular_weight = single_scatter_fresnel + multi_scatter_fresnel;
        float3 hemi_normal = hemisphereColor(normal);
        if (!diffuse_gi_active) {
            float3 indirect_diffuse_albedo =
                albedo * (1.0 - metallic) * saturate(1.0 - indirect_specular_weight);
            indirect += indirect_diffuse_albedo * hemi_normal;
        }
        if (!specular_gi_active) {
            float3 reflection_dir = reflect(-view_dir, normal);
            float3 env_specular = lerp(hemisphereColor(reflection_dir), hemi_normal, roughness);
            indirect += indirect_specular_weight * env_specular;
        }
        // Ambient occlusion attenuates indirect ambient only, never direct light or self-emission.
        indirect *= occlusion;
    }
    float3 emissive = surface.emissive;

    // Output scene-referred linear HDR radiance into `r16g16b16a16_sfloat` for post-processing,
    // alongside world-space `(normal.xyz, roughness)`, raw `(albedo.rgb, ao)`, and
    // `(metallic, emission share)`.
    float3 radiance = direct + indirect + emissive;
    FragmentOutput output;
    // Nothing blends or displays `hdr` alpha. GI scales the light it picks up from a pixel by it.
    output.hdr = float4(
        radiance,
        (material.flags & material_flag_lights_indirect) != 0u ? 1.0 : 0.0
    );
    // A negative roughness (never produced otherwise: `roughness >= 0.04`) marks pixels whose
    // material casts no shadows. Readers use `decodeRoughness`.
    float marked_roughness =
        roughness + (input.is_character != 0u ? character_roughness_offset : 0.0);
    output.normal_roughness = float4(
        normal,
        (material.flags & material_flag_cast_shadows) != 0u ? marked_roughness : -marked_roughness
    );
    output.albedo_ao = float4(albedo, occlusion);
    // Emitters shine from every side, while a lit surface shows its light only to the side that is
    // lit. GI needs to tell them apart when it reaches the side the camera cannot see.
    static const float3 luminance_weights = float3(0.2126, 0.7152, 0.0722);
    float radiance_luminance = max(dot(radiance, luminance_weights), 1e-6);
    float emission_share = saturate(dot(emissive, luminance_weights) / radiance_luminance);
    output.metallic_emission = float2(metallic, emission_share);
    return output;
}

[shader("fragment")]
FragmentOutput fragmentMain(VertexOutput input) {
    // TODO(pom): Raymarch the heights in `orm_texture`'s alpha along `view_dir` in tangent space
    // (`SampleGrad` with precomputed `ddx(uv)`/`ddy(uv)`) to offset `input.uv` before sampling
    // normal/baseColor/ORM/emissive on flat ARPG floors (keep early-Z intact).
    GPUMaterial material = materials[input.material_index];
    // Re-normalize after rasterizer interpolation.
    float3 geometric_normal = normalize(input.world_normal);
    Surface surface = evaluateMaterial(material, input, geometric_normal);
    return shadeSurface(input, material, surface, geometric_normal, input.uv);
}

// For meshes that fade into the ground.
[shader("fragment")]
FragmentOutput fragmentMainGrounded(VertexOutput input) {
    GPUMaterial material = materials[input.material_index & 0xFFFFu];
    GPUGroundContact contact = ground_contacts[input.material_index >> 16u];
    float3 geometric_normal = normalize(input.world_normal);
    Surface surface = evaluateGroundedMaterial(material, contact, input, geometric_normal);
    return shadeSurface(input, material, surface, geometric_normal, input.uv);
}

// For meshes drawn with a layered material.
[shader("fragment")]
FragmentOutput fragmentMainLayered(VertexOutput input) {
    GPULayeredMaterial layered = layered_materials[input.material_index];
    GPUMaterialLayer base = layered.layers[0];
    float3 geometric_normal = normalize(input.world_normal);
    float2 position = input.world_position.xz;
    Ground ground =
        evaluateGround(layered, position, ddx(position), ddy(position), geometric_normal);
    float2 base_uv = position * base.repeats_per_meter;
    return shadeSurface(
        input,
        materials[base.material_index],
        ground.surface,
        geometric_normal,
        base_uv
    );
}
