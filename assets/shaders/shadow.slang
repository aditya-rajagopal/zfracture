// Vertex-only depth pass for the directional shadow map and the top-down character map.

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

struct ShadowPushConstants {
    column_major float4x4 view_projection;
};

[[vk::push_constant]]
ConstantBuffer<ShadowPushConstants> push;

[[vk::binding(0, 0)]]
StructuredBuffer<GPUInstance> instances;

[[vk::binding(1, 0)]]
StructuredBuffer<GPUSkinnedInstance> skinned_instances;

[[vk::binding(2, 0)]]
StructuredBuffer<column_major float4x4> joint_matrices;

struct ShadowVertexInput {
    [[vk::location(0)]] float3 position;
};

struct SkinnedShadowVertexInput {
    [[vk::location(0)]] float3 position;
    [[vk::location(4)]] uint4 joints;
    [[vk::location(5)]] float4 weights;
};

float3 rotateByQuaternion(float4 rotation, float3 vector) {
    float3 cross_term = 2.0 * cross(rotation.xyz, vector);
    return vector + rotation.w * cross_term + cross(rotation.xyz, cross_term);
}

[shader("vertex")]
float4 vertexMainStatic(
    ShadowVertexInput input,
    uint instance_index : SV_VulkanInstanceID
) : SV_Position {
    // SV_VulkanInstanceID reads BuiltIn InstanceIndex directly for multi-draw indirect.
    GPUInstance instance = instances[instance_index];
    float3 scaled_position = input.position * instance.transform.scale;
    float3 world_position =
        rotateByQuaternion(instance.transform.rotation, scaled_position) +
        instance.transform.position;
    return mul(push.view_projection, float4(world_position, 1.0));
}

[shader("vertex")]
float4 vertexMainSkinned(
    SkinnedShadowVertexInput input,
    uint instance_index : SV_VulkanInstanceID
) : SV_Position {
    GPUSkinnedInstance instance = skinned_instances[instance_index];
    uint base = instance.skin_offset;
    column_major float4x4 skin_matrix =
        joint_matrices[base + input.joints.x] * input.weights.x +
        joint_matrices[base + input.joints.y] * input.weights.y +
        joint_matrices[base + input.joints.z] * input.weights.z +
        joint_matrices[base + input.joints.w] * input.weights.w;
    float3 skinned_position = mul(skin_matrix, float4(input.position, 1.0)).xyz;
    float3 scaled_position = skinned_position * instance.transform.scale;
    float3 world_position =
        rotateByQuaternion(instance.transform.rotation, scaled_position) +
        instance.transform.position;
    return mul(push.view_projection, float4(world_position, 1.0));
}
