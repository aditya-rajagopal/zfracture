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
    float uv_min_x;
    float uv_min_y;
    float uv_max_x;
    float uv_max_y;
    float inv_texture_width;
    float inv_texture_height;
    uint texture_index;
    uint sampler_index;
};

struct QuadPushConstants {
    float camera_x;
    float camera_y;
    float meters_per_pixel;
    float viewport_center_x;
    float viewport_center_y;
    float framebuffer_width;
    float framebuffer_height;
};

[[vk::push_constant]]
QuadPushConstants push;

[[vk::binding(0, 0)]]
StructuredBuffer<GpuQuad> quads;

[[vk::binding(1, 0)]]
SamplerState nearest_sampler;

[[vk::binding(2, 0)]]
SamplerState linear_sampler;

[[vk::binding(0, 1)]]
Texture2D<float4> bindless_textures[];

struct VertexOutput {
    float4 position : SV_Position;
    float4 color : COLOR0;
    float2 uv : TEXCOORD0;
    nointerpolation float4 uv_clamp : TEXCOORD1;
    nointerpolation uint texture_index : TEXCOORD2;
    nointerpolation uint sampler_index : TEXCOORD3;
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
VertexOutput vertexMain(
    uint vertex_index : SV_VertexID,
    uint instance_index : SV_VulkanInstanceID
) {
    // SV_VulkanInstanceID reads BuiltIn InstanceIndex (`first_instance + instance`), matching
    // `vkCmdDraw`'s `batch_start` directly without a push constant offset.
    GpuQuad quad = quads[instance_index];
    float2 corner = quad_corners[vertex_index];

    float2 right = float2(quad.right_x, quad.right_y);
    float2 down = float2(-quad.right_y, quad.right_x);
    float2 world = float2(quad.origin_x, quad.origin_y) +
        corner.x * quad.width * right +
        corner.y * quad.height * down;

    float2 screen = (world - float2(push.camera_x, push.camera_y)) / push.meters_per_pixel +
        float2(push.viewport_center_x, push.viewport_center_y);
    float2 ndc = (screen / float2(push.framebuffer_width, push.framebuffer_height)) * 2.0 - 1.0;

    float2 uv_min = float2(quad.uv_min_x, quad.uv_min_y);
    float2 uv_max = float2(quad.uv_max_x, quad.uv_max_y);
    float2 uv_low = min(uv_min, uv_max);
    float2 uv_high = max(uv_min, uv_max);
    float2 half_texel = 0.5 * float2(quad.inv_texture_width, quad.inv_texture_height);
    // Clamp samples to half a texel inside the source rect so bilinear filtering never bleeds
    // neighboring atlas cells; max() guards against 1-ULP inversion on 1-texel regions.
    float2 clamp_min = uv_low + half_texel;
    float2 clamp_max = max(clamp_min, uv_high - half_texel);

    VertexOutput output;
    output.position = float4(ndc, 0.0, 1.0);
    output.color = float4(quad.color_r, quad.color_g, quad.color_b, quad.color_a);
    output.uv = lerp(uv_min, uv_max, corner);
    output.uv_clamp = float4(clamp_min, clamp_max);
    output.texture_index = quad.texture_index;
    output.sampler_index = quad.sampler_index;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    float2 clamped_uv = clamp(input.uv, input.uv_clamp.xy, input.uv_clamp.zw);
    // 2D textures have a single mip level (`mip_levels = 1`), so explicit LOD 0 avoids
    // implicit-derivative divergence when adjacent quads in one draw use different textures.
    Texture2D<float4> texture = bindless_textures[NonUniformResourceIndex(input.texture_index)];
    float4 texel = input.sampler_index == 0
        ? texture.SampleLevel(nearest_sampler, clamped_uv, 0.0)
        : texture.SampleLevel(linear_sampler, clamped_uv, 0.0);
    return texel * input.color;
}
