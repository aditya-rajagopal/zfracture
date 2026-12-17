// Vertex-only depth pass for the directional shadow map.

struct Transform {
    float3 position;
    float3 scale;
    float4 rotation; // Unit quaternion (x, y, z, w).
};

struct GPUInstance {
    Transform transform;
    float4 base_color;
    float3 emissive_factor;
    float roughness;
    float metallic;
    float normal_scale;
    float occlusion_strength;
};

struct FrameUniforms {
    column_major float4x4 view_projection;
    float3 camera_position;
    uint debug_view;
    float3 to_light;
    float _pad0;
    float3 light_color;
    float _pad1;
    float3 sky_ambient;
    float _pad2;
    float3 ground_ambient;
    float _pad3;
    column_major float4x4 light_view_projection;
    float shadow_texel_world_size;
    float shadow_normal_bias_texels;
    float shadow_resolution;
    float shadow_inv_resolution;
    float shadow_edge_fade_fraction;
    uint shadow_filter_mode;
    uint shadow_enabled;
    uint gi_enabled;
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

struct ShadowVertexInput {
    [[vk::location(0)]] float3 position;
};

float3 rotateByQuaternion(float4 rotation, float3 vector) {
    float3 cross_term = 2.0 * cross(rotation.xyz, vector);
    return vector + rotation.w * cross_term + cross(rotation.xyz, cross_term);
}

[shader("vertex")]
float4 vertexMain(ShadowVertexInput input, uint instance_index : SV_InstanceID) : SV_Position {
    GPUInstance instance = instances[push.first_instance + instance_index];
    float3 scaled_position = input.position * instance.transform.scale;
    float3 world_position =
        rotateByQuaternion(instance.transform.rotation, scaled_position) +
        instance.transform.position;
    return mul(frame.light_view_projection, float4(world_position, 1.0));
}
