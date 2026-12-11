// Vertex-pulled spinning RGB triangle for Phase 2 (no vertex buffer required).
// Coordinates are in Vulkan Y-down clip space with clockwise front-face winding.

struct PushConstants {
    float angle_radians;
    float aspect_ratio;
};

[[vk::push_constant]]
PushConstants push;

struct VertexOutput {
    float4 position : SV_Position;
    float3 color : COLOR0;
};

// Centroid-centered equilateral triangle (circumradius = 0.5, 120 degrees apart)
// so every vertex orbits at the exact same radius around (0, 0).
static const float triangle_radius = 0.5;
static const float half_sqrt_3 = 0.8660254037844386;

static const float2 triangle_positions[3] = {
    float2(0.0, -triangle_radius),
    float2(triangle_radius * half_sqrt_3, triangle_radius * 0.5),
    float2(-triangle_radius * half_sqrt_3, triangle_radius * 0.5),
};

// Linear RGB values; the sRGB swapchain hardware-encodes them on output.
static const float3 triangle_colors[3] = {
    float3(0.9, 0.1, 0.1),
    float3(0.1, 0.9, 0.1),
    float3(0.1, 0.2, 0.9),
};

[shader("vertex")]
VertexOutput vertexMain(uint vertex_index : SV_VertexID) {
    float2 base = triangle_positions[vertex_index];
    float cosine = cos(push.angle_radians);
    float sine = sin(push.angle_radians);

    float2 rotated = float2(
        base.x * cosine - base.y * sine,
        base.x * sine + base.y * cosine,
    );
    rotated.x /= push.aspect_ratio;

    VertexOutput output;
    output.position = float4(rotated, 0.0, 1.0);
    output.color = triangle_colors[vertex_index];
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    return float4(input.color, 1.0);
}
