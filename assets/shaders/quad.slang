struct GpuQuad {
    float origin_x;
    float origin_y;
    float width;
    float height;
    float right_x;
    float right_y;
    float color_r;
    float color_g;
    float color_b;
    float color_a;
};

struct QuadPushConstants {
    float camera_x;
    float camera_y;
    float meters_per_pixel;
    float viewport_center_x;
    float viewport_center_y;
    float framebuffer_width;
    float framebuffer_height;
    uint first_quad;
};

[[vk::push_constant]]
QuadPushConstants push;

[[vk::binding(0, 0)]]
StructuredBuffer<GpuQuad> quads;

struct VertexOutput {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

static const float2 quad_corners[6] = {
    float2(0.0, 0.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 1.0),
};

[shader("vertex")]
VertexOutput vertexMain(uint vertex_index : SV_VertexID, uint instance_index : SV_InstanceID) {
    // Slang lowers SV_InstanceID to zero-based per draw call, so index explicitly via first_quad.
    GpuQuad quad = quads[push.first_quad + instance_index];
    float2 corner = quad_corners[vertex_index];

    float2 right = float2(quad.right_x, quad.right_y);
    float2 down = float2(-quad.right_y, quad.right_x);
    float2 world = float2(quad.origin_x, quad.origin_y) +
        corner.x * quad.width * right +
        corner.y * quad.height * down;

    float2 screen = (world - float2(push.camera_x, push.camera_y)) / push.meters_per_pixel +
        float2(push.viewport_center_x, push.viewport_center_y);
    float2 ndc = (screen / float2(push.framebuffer_width, push.framebuffer_height)) * 2.0 - 1.0;

    VertexOutput output;
    output.position = float4(ndc, 0.0, 1.0);
    output.color = float4(quad.color_r, quad.color_g, quad.color_b, quad.color_a);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    return input.color;
}
