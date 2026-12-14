struct GPUInstance {
    column_major float4x4 model;
    float4 tint;
};

struct CubePushConstants {
    column_major float4x4 view_projection;
    uint first_instance;
};

[[vk::push_constant]]
CubePushConstants push;

[[vk::binding(0, 0)]]
StructuredBuffer<GPUInstance> instances;

struct VertexOutput {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

// Unit cube centered at the origin: 6 faces x 2 CCW triangles in right-handed Y-up space.
static const float3 cube_positions[36] = {
    // Front (+Z)
    float3(-0.5, -0.5,  0.5),
    float3( 0.5, -0.5,  0.5),
    float3( 0.5,  0.5,  0.5),
    float3(-0.5, -0.5,  0.5),
    float3( 0.5,  0.5,  0.5),
    float3(-0.5,  0.5,  0.5),
    // Back (-Z)
    float3( 0.5, -0.5, -0.5),
    float3(-0.5, -0.5, -0.5),
    float3(-0.5,  0.5, -0.5),
    float3( 0.5, -0.5, -0.5),
    float3(-0.5,  0.5, -0.5),
    float3( 0.5,  0.5, -0.5),
    // Right (+X)
    float3( 0.5, -0.5,  0.5),
    float3( 0.5, -0.5, -0.5),
    float3( 0.5,  0.5, -0.5),
    float3( 0.5, -0.5,  0.5),
    float3( 0.5,  0.5, -0.5),
    float3( 0.5,  0.5,  0.5),
    // Left (-X)
    float3(-0.5, -0.5, -0.5),
    float3(-0.5, -0.5,  0.5),
    float3(-0.5,  0.5,  0.5),
    float3(-0.5, -0.5, -0.5),
    float3(-0.5,  0.5,  0.5),
    float3(-0.5,  0.5, -0.5),
    // Top (+Y)
    float3(-0.5,  0.5,  0.5),
    float3( 0.5,  0.5,  0.5),
    float3( 0.5,  0.5, -0.5),
    float3(-0.5,  0.5,  0.5),
    float3( 0.5,  0.5, -0.5),
    float3(-0.5,  0.5, -0.5),
    // Bottom (-Y)
    float3(-0.5, -0.5, -0.5),
    float3( 0.5, -0.5, -0.5),
    float3( 0.5, -0.5,  0.5),
    float3(-0.5, -0.5, -0.5),
    float3( 0.5, -0.5,  0.5),
    float3(-0.5, -0.5,  0.5),
};

// Distinct linear RGB face colors so winding, culling, and orientation are immediately visible.
static const float3 face_colors[6] = {
    float3(0.75, 0.12, 0.12), // +Z red
    float3(0.08, 0.58, 0.68), // -Z cyan
    float3(0.10, 0.62, 0.18), // +X green
    float3(0.55, 0.12, 0.62), // -X magenta
    float3(0.85, 0.65, 0.08), // +Y gold
    float3(0.10, 0.24, 0.78), // -Y blue
};

[shader("vertex")]
VertexOutput vertexMain(uint vertex_index : SV_VertexID, uint instance_index : SV_InstanceID) {
    // Slang lowers SV_InstanceID to zero-based per draw call, so index via first_instance.
    GPUInstance instance = instances[push.first_instance + instance_index];
    float3 local_position = cube_positions[vertex_index];
    float4 world_position = mul(instance.model, float4(local_position, 1.0));

    VertexOutput output;
    output.position = mul(push.view_projection, world_position);
    output.color = float4(face_colors[vertex_index / 6], 1.0) * instance.tint;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    return input.color;
}
