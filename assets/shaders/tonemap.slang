// Minimal AgX display transform with ASC-CDL look grading (Troy Sobotka / Benjamin Wrensch).
// Reads 1:1 linear HDR radiance via texel Load, optionally composites half-res bloom before
// exposure/AgX, and outputs linear Rec.709/sRGB for the hardware sRGB swapchain.

struct ToneMapPushConstants {
    float exposure_scale;
    float saturation;
    float3 slope;
    float3 offset;
    float3 power;
    float bloom_intensity; // 0.0 skips sampling bloom_texture.
    uint bypass;           // Non-zero skips bloom + exposure + AgX for diagnostic debug views.
};

[[vk::push_constant]]
ToneMapPushConstants push;

[[vk::binding(0, 0)]]
Texture2D<float4> hdr_texture;

[[vk::binding(1, 0)]]
Texture2D<float4> bloom_texture;

[[vk::binding(2, 0)]]
SamplerState linear_sampler;

struct VertexOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

static const float3x3 agx_inset_matrix = float3x3(
    0.842479062253094, 0.0784335999999992, 0.0792237451477643,
    0.0423282422610123, 0.878468636469772, 0.0791661274605434,
    0.0423756549057051, 0.0784336, 0.879142973793104
);

static const float3x3 agx_outset_matrix = float3x3(
    1.19687900512017, -0.0980208811401368, -0.0990297440797205,
    -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
    -0.0529716355144438, -0.0980434501171241, 1.15107367264116
);

float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return +15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 +
        0.1191 * x - 0.00232;
}

float3 agxLogAndContrast(float3 linear_hdr) {
    static const float min_ev = -12.47393;
    static const float max_ev = 4.026069;

    float3 value = mul(agx_inset_matrix, max(linear_hdr, float3(0.0, 0.0, 0.0)));
    value = clamp(log2(max(value, float3(1e-10, 1e-10, 1e-10))), min_ev, max_ev);
    value = (value - min_ev) / (max_ev - min_ev);
    return agxDefaultContrastApprox(value);
}

float3 agxLook(float3 value, float3 slope, float3 offset, float3 power, float saturation) {
    // Clamp before pow: the contrast polynomial dips slightly below zero at x = 0, and negative
    // offsets would otherwise produce NaN under fractional exponents.
    float3 graded = pow(max(value * slope + offset, float3(0.0, 0.0, 0.0)), power);
    float luma = dot(graded, float3(0.2126, 0.7152, 0.0722));
    return luma + saturation * (graded - luma);
}

float3 srgbToLinear(float3 value) {
    float3 clamped = saturate(value);
    float3 low = clamped / 12.92;
    float3 high = pow((clamped + 0.055) / 1.055, float3(2.4, 2.4, 2.4));
    return select(clamped <= 0.04045, low, high);
}

float3 agxEotf(float3 value) {
    float3 outset = mul(agx_outset_matrix, value);
    // Cancel the hardware sRGB swapchain's piecewise OETF so AgX's display-encoded code values
    // are stored unchanged without crushing shadows or losing 8-bit dark precision.
    return srgbToLinear(outset);
}

[shader("vertex")]
VertexOutput vertexMain(uint vertex_id : SV_VertexID) {
    // Oversized clip-space triangle covering [-1, 1]^2 without a vertex buffer or diagonal seam.
    float2 uv = float2((vertex_id << 1) & 2, vertex_id & 2);
    VertexOutput output;
    output.uv = uv;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    float3 hdr = hdr_texture.Load(int3(int2(input.position.xy), 0)).rgb;
    if (push.bypass != 0) {
        return float4(hdr, 1.0);
    }
    if (push.bloom_intensity > 0.0) {
        hdr += bloom_texture.Sample(linear_sampler, input.uv).rgb * push.bloom_intensity;
    }
    float3 agx_encoded = agxLogAndContrast(hdr * push.exposure_scale);
    float3 graded = agxLook(agx_encoded, push.slope, push.offset, push.power, push.saturation);
    float3 linear_srgb = agxEotf(graded);
    return float4(linear_srgb, 1.0);
}
