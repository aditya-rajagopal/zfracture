struct Transform {
    float3 position;
    float3 scale;
    float4 rotation; // Unit quaternion (x, y, z, w).
};

struct GPUInstance {
    Transform transform;
    float4 tint;
};

struct MeshPushConstants {
    column_major float4x4 view_projection;
    uint first_instance;
};

[[vk::push_constant]]
MeshPushConstants push;

[[vk::binding(0, 0)]]
StructuredBuffer<GPUInstance> instances;

struct VertexInput {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
};

struct VertexOutput {
    float4 position : SV_Position;
    float3 normal : NORMAL0;
    float2 uv : TEXCOORD0;
    float4 tint : COLOR0;
};

float3 rotateByQuaternion(float4 rotation, float3 vector) {
    float3 cross_term = 2.0 * cross(rotation.xyz, vector);
    return vector + rotation.w * cross_term + cross(rotation.xyz, cross_term);
}

[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint instance_index : SV_InstanceID) {
    // Slang lowers SV_InstanceID to zero-based per draw call, so offset by first_instance.
    GPUInstance instance = instances[push.first_instance + instance_index];
    float3 scaled_position = input.position * instance.transform.scale;
    float3 world_position =
        rotateByQuaternion(instance.transform.rotation, scaled_position) +
        instance.transform.position;

    VertexOutput output;
    output.position = mul(push.view_projection, float4(world_position, 1.0));
    output.normal = input.normal;
    output.uv = input.uv;
    output.tint = instance.tint;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    // Map unit object-space normal [-1, 1] into [0, 1] and approximate sRGB-to-linear decode
    // so mid-tones stay vivid on the sRGB swapchain; add a subtle 4x4 UV checker to verify UVs.
    float3 normal_rgb = input.normal * 0.5 + 0.5;
    float3 base_color = normal_rgb * normal_rgb;

    int2 cell = int2(floor(clamp(input.uv, 0.0, 0.9999) * 4.0));
    float checker = float((cell.x + cell.y) & 1);
    float uv_shade = lerp(0.75, 1.0, checker);

    return float4(base_color * input.tint.rgb * uv_shade, input.tint.a);
}
