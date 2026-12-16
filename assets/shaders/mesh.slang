static const float pi = 3.14159265359;

struct Transform {
    float3 position;
    float3 scale;
    float4 rotation; // Unit quaternion (x, y, z, w).
};

struct GPUInstance {
    Transform transform;
    float4 base_color; // Linear RGBA.
    float3 emissive_factor; // Linear HDR RGB radiance multiplier (unbounded >= 0).
    float roughness;
    float metallic;
    float normal_scale; // 0.0 disables normal perturbation; glTF normalTexture.scale otherwise.
    float occlusion_strength; // 0.0 disables ORM.r ambient occlusion; [0, 1] otherwise.
};

struct FrameUniforms {
    column_major float4x4 view_projection;
    float3 camera_position;
    uint debug_view; // 0 = lit, 1 = world normals, 2 = UV checker.
    float3 to_light; // Unit vector pointing from surface toward directional sun.
    float _pad0;
    float3 light_color; // Linear RGB radiance.
    float _pad1;
    float3 sky_ambient; // Linear RGB (+Y hemisphere).
    float _pad2;
    float3 ground_ambient; // Linear RGB (-Y hemisphere).
    float _pad3;
};

struct MeshPushConstants {
    uint first_instance;
};

[[vk::push_constant]]
MeshPushConstants push;

[[vk::binding(0, 0)]]
StructuredBuffer<GPUInstance> instances;

[[vk::binding(1, 0)]]
ConstantBuffer<FrameUniforms> frame;

[[vk::binding(2, 0)]]
Texture2D<float4> base_color_texture;

[[vk::binding(3, 0)]]
Texture2D<float4> orm_texture;

[[vk::binding(4, 0)]]
Texture2D<float4> normal_texture;

[[vk::binding(5, 0)]]
Texture2D<float4> emissive_texture;

[[vk::binding(6, 0)]]
SamplerState material_sampler;

struct VertexInput {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    // xyz = +U tangent, w = +/-1 handedness (B = cross(N, T) * w).
    [[vk::location(3)]] float4 tangent;
};

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : POSITION0;
    float3 world_normal : NORMAL0;
    float4 world_tangent : TANGENT0;
    float2 uv : TEXCOORD0;
    float4 base_color : COLOR0;
    nointerpolation float3 emissive_factor : TEXCOORD1;
    // x = roughness, y = metallic, z = normal_scale, w = occlusion_strength.
    nointerpolation float4 material_params : TEXCOORD2;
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

// Roughness-attenuated ambient Fresnel prevents rough surfaces from glowing at grazing angles.
float3 fresnelSchlickRoughness(float cos_theta, float3 f0, float roughness) {
    float3 max_reflectance = max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), f0);
    return f0 + (max_reflectance - f0) * pow5(saturate(1.0 - cos_theta));
}

float3 hemisphereColor(float3 direction) {
    float sky_weight = direction.y * 0.5 + 0.5;
    return lerp(frame.ground_ambient, frame.sky_ambient, sky_weight);
}

[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint instance_index : SV_InstanceID) {
    // Slang lowers SV_InstanceID to zero-based per draw call, so offset by first_instance.
    GPUInstance instance = instances[push.first_instance + instance_index];
    float3 scaled_position = input.position * instance.transform.scale;
    float3 world_position =
        rotateByQuaternion(instance.transform.rotation, scaled_position) +
        instance.transform.position;

    // Strictly positive TRS scale has inverse-transpose (R * S)^-T = R * S^-1 for normals,
    // while surface tangents transform directly by R * S.
    float3 world_normal = normalize(
        rotateByQuaternion(instance.transform.rotation, input.normal / instance.transform.scale)
    );
    // A zero tangent marks "no usable tangent frame"; keep it zero (normalize(0) is NaN) so the
    // fragment stage skips normal-map perturbation.
    float3 rotated_tangent = rotateByQuaternion(
        instance.transform.rotation,
        input.tangent.xyz * instance.transform.scale
    );
    float rotated_tangent_length_sq = dot(rotated_tangent, rotated_tangent);
    float3 world_tangent = rotated_tangent_length_sq > 1e-12
        ? rotated_tangent * rsqrt(rotated_tangent_length_sq)
        : float3(0.0, 0.0, 0.0);

    VertexOutput output;
    output.position = mul(frame.view_projection, float4(world_position, 1.0));
    output.world_position = world_position;
    output.world_normal = world_normal;
    output.world_tangent = float4(world_tangent, input.tangent.w);
    output.uv = input.uv;
    output.base_color = instance.base_color;
    output.emissive_factor = instance.emissive_factor;
    output.material_params = float4(
        instance.roughness,
        instance.metallic,
        instance.normal_scale,
        instance.occlusion_strength
    );
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    // Re-normalize after rasterizer interpolation, then apply tangent-space normal mapping.
    // When `normal_scale == 0.0` (no normal map), `tangent_normal` reduces to (0, 0, +1) -> N.
    float3 geometric_normal = normalize(input.world_normal);
    float3 normal = geometric_normal;
    float normal_scale = input.material_params.z;
    // Sample unconditionally so texture derivatives stay well-defined across the 2x2 pixel quad,
    // then perturb only when `normal_scale != 0.0` and the interpolated tangent is non-degenerate.
    float3 map_sample = normal_texture.Sample(material_sampler, input.uv).rgb * 2.0 - 1.0;
    float3 orthogonal_tangent = input.world_tangent.xyz -
        geometric_normal * dot(geometric_normal, input.world_tangent.xyz);
    float tangent_length_sq = dot(orthogonal_tangent, orthogonal_tangent);
    if (normal_scale != 0.0 && tangent_length_sq > 1e-12) {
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
        return float4(normal_rgb * normal_rgb, 1.0);
    }

    if (frame.debug_view == 2) {
        int2 cell = int2(floor(input.uv * 4.0));
        float checker = float((cell.x + cell.y) & 1);
        float uv_shade = lerp(0.55, 1.0, checker);
        return float4(input.base_color.rgb * uv_shade, input.base_color.a);
    }

    // glTF 2.0 metallic-roughness + packed ORM: base_color and emissive are hardware sRGB-decoded;
    // ORM is linear UNORM with R = ambient occlusion, G = roughness, B = metallic.
    float4 base_color_sample = base_color_texture.Sample(material_sampler, input.uv);
    float4 orm_sample = orm_texture.Sample(material_sampler, input.uv);
    float3 emissive_sample = emissive_texture.Sample(material_sampler, input.uv).rgb;
    float3 albedo = input.base_color.rgb * base_color_sample.rgb;
    float roughness = clamp(input.material_params.x * orm_sample.g, 0.04, 1.0);
    float metallic = saturate(input.material_params.y * orm_sample.b);
    float occlusion = lerp(1.0, orm_sample.r, input.material_params.w);

    float3 view_dir = normalize(frame.camera_position - input.world_position);
    // `frame.to_light` is normalized once per frame on the CPU.
    float3 light_dir = frame.to_light;
    float n_dot_v = max(dot(normal, view_dir), 1e-4);
    float n_dot_l = max(dot(normal, light_dir), 0.0);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 direct = float3(0.0, 0.0, 0.0);
    if (n_dot_l > 0.0) {
        float3 half_vec = normalize(light_dir + view_dir);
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
        direct = (diffuse + specular) * frame.light_color * n_dot_l;
    }

    // Split hemispheric ambient into diffuse + reflection-vector specular so metals read on
    // shadow sides without an environment cubemap; fade rough reflections toward the normal's
    // hemisphere rather than the whole-sphere average.
    // TODO(adi): Multiply indirect specular by a Split-Sum BRDF integration LUT (when adding
    // IBL / Radiance Cascades GI) so rough dielectrics get indirect Smith G grazing attenuation.
    float3 fresnel_ambient = fresnelSchlickRoughness(n_dot_v, f0, roughness);
    float3 hemi_normal = hemisphereColor(normal);
    float3 indirect_diffuse =
        (1.0 - fresnel_ambient) * (1.0 - metallic) * albedo * hemi_normal;
    float3 reflection_dir = reflect(-view_dir, normal);
    float3 env_specular = lerp(hemisphereColor(reflection_dir), hemi_normal, roughness);
    float3 indirect_specular = fresnel_ambient * env_specular;
    // Ambient occlusion attenuates indirect ambient only, never direct light or self-emission.
    float3 indirect = (indirect_diffuse + indirect_specular) * occlusion;
    float3 emissive = input.emissive_factor * emissive_sample;

    // Output scene-referred linear HDR radiance into `r16g16b16a16_sfloat` for post-processing.
    return float4(
        direct + indirect + emissive,
        input.base_color.a * base_color_sample.a
    );
}
