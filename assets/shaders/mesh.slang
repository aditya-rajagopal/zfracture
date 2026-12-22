static const float pi = 3.14159265359;

struct Transform {
    float3 position;
    float3 scale;
    float4 rotation; // Unit quaternion (x, y, z, w).
};

struct GPUInstance {
    Transform transform;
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
};

static const uint material_flag_cast_shadows = 1u;
static const uint material_flag_lights_indirect = 2u;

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

float filterSpecularRoughness(
    float roughness,
    float3 shaded_normal,
    float normal_map_length,
    float normal_scale
) {
    float3 normal_dx = ddx(shaded_normal);
    float3 normal_dy = ddy(shaded_normal);
    float geometric_variance =
        specular_aa_variance_scale * (dot(normal_dx, normal_dx) + dot(normal_dy, normal_dy));
    float shortening = max(1.0 - normal_map_length - specular_aa_toksvig_dead_zone, 0.0);
    // `normal_scale` scales the tangent-plane slope, so it scales the slope variance squared.
    float toksvig_variance =
        (shortening / max(normal_map_length, 1e-4)) * (normal_scale * normal_scale);
    float kernel = min(2.0 * (geometric_variance + toksvig_variance), specular_aa_kernel_max);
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

[shader("fragment")]
FragmentOutput fragmentMain(VertexOutput input) {
    // TODO(pom): Once heightmaps are authored (`Renderer.Material`), raymarch `view_dir` in
    // tangent space (`SampleGrad` with precomputed `ddx(uv)`/`ddy(uv)`) to offset `input.uv`
    // before sampling normal/baseColor/ORM/emissive on flat ARPG floors (keep early-Z intact).
    GPUMaterial material = materials[input.material_index];
    // Re-normalize after rasterizer interpolation, then apply tangent-space normal mapping.
    // When `normal_scale == 0.0` (no normal map), `tangent_normal` reduces to (0, 0, +1) -> N.
    float3 geometric_normal = normalize(input.world_normal);
    float3 normal = geometric_normal;
    float normal_scale = material.normal_scale;
    // Sample unconditionally so texture derivatives stay well-defined across the 2x2 pixel quad,
    // then perturb only when `normal_scale != 0.0` and the interpolated tangent is non-degenerate.
    float3 map_sample = bindless_textures[
        NonUniformResourceIndex(material.normal_texture_index)
    ].Sample(material_sampler, input.uv).rgb * 2.0 - 1.0;
    float3 orthogonal_tangent = input.world_tangent.xyz -
        geometric_normal * dot(geometric_normal, input.world_tangent.xyz);
    float tangent_length_sq = dot(orthogonal_tangent, orthogonal_tangent);
    // Specular AA widens roughness by the normal map's hidden variance only where it is applied.
    float applied_normal_scale = 0.0;
    if (normal_scale != 0.0 && tangent_length_sq > 1e-12) {
        applied_normal_scale = normal_scale;
        float3 tangent = orthogonal_tangent * rsqrt(tangent_length_sq);
        // Use only the sign of `w`: interpolating mixed +/-1 across a triangle would otherwise
        // shrink the bitangent toward zero.
        float handedness = input.world_tangent.w < 0.0 ? -1.0 : 1.0;
        float3 bitangent = cross(geometric_normal, tangent) * handedness;
        float3 tangent_normal = float3(
            map_sample.x * normal_scale,
            map_sample.y * normal_scale,
            map_sample.z
        );
        float3 perturbed =
            tangent * tangent_normal.x +
            bitangent * tangent_normal.y +
            geometric_normal * tangent_normal.z;
        float perturbed_length_sq = dot(perturbed, perturbed);
        if (perturbed_length_sq > 1e-12) {
            normal = perturbed * rsqrt(perturbed_length_sq);
        }
    }

    if (frame.debug_view == 1) {
        // Approximate sRGB-to-linear decode so axis colors stay vivid on the sRGB swapchain.
        float3 normal_rgb = normal * 0.5 + 0.5;
        return makeDebugOutput(float4(normal_rgb * normal_rgb, 1.0));
    }

    if (frame.debug_view == 2) {
        int2 cell = int2(floor(input.uv * 4.0));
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

    // glTF 2.0 metallic-roughness + packed ORM: base_color and emissive are hardware sRGB-decoded;
    // ORM is linear UNORM with R = ambient occlusion, G = roughness, B = metallic.
    float4 base_color_sample = bindless_textures[
        NonUniformResourceIndex(material.base_color_texture_index)
    ].Sample(material_sampler, input.uv);
    float4 orm_sample = bindless_textures[
        NonUniformResourceIndex(material.orm_texture_index)
    ].Sample(material_sampler, input.uv);
    float3 emissive_sample = bindless_textures[
        NonUniformResourceIndex(material.emissive_texture_index)
    ].Sample(material_sampler, input.uv).rgb;
    float3 albedo = material.base_color.rgb * base_color_sample.rgb;
    // Derivatives stay valid here: every earlier `return` depends only on uniform `debug_view`.
    float roughness = filterSpecularRoughness(
        clamp(material.roughness * orm_sample.g, 0.04, 1.0),
        normal,
        length(map_sample),
        applied_normal_scale
    );
    float metallic = saturate(material.metallic * orm_sample.b);
    float occlusion = lerp(1.0, orm_sample.r, material.occlusion_strength);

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
    float3 emissive = material.emissive_factor * emissive_sample;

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
