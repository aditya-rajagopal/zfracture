// Jimenez SIGGRAPH 2014 progressive dual-filter HDR bloom (13-tap downsample with pass-0
// soft-knee threshold + Karis average, and 9-tap 3x3 tent upsample for additive blending).

struct BloomPushConstants {
    float2 texel_size;        // 1.0 / source mip dimensions.
    float threshold;          // Pass 0 linear HDR soft-knee threshold (>= 0).
    float soft_knee_fraction; // Pass 0 soft-knee half-width as a [0, 1] fraction of threshold.
    float filter_radius;      // Upsample 3x3 tent radius in source-mip texels.
    uint is_first_pass;       // Non-zero on hdr_image -> bloom mip 0; zero on subsequent mips.
};

[[vk::push_constant]]
BloomPushConstants push;

[[vk::binding(0, 0)]]
Texture2D<float4> source_texture;

[[vk::binding(1, 0)]]
SamplerState linear_sampler;

struct VertexOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 sanitizeHDR(float3 color) {
    // Reject NaN/Inf and clamp to fp16 finite range so one bad pixel cannot poison the mip chain.
    float3 finite = select(isnan(color) || isinf(color), float3(0.0, 0.0, 0.0), color);
    return clamp(finite, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
}

float3 applyBloomThreshold(float3 color, float threshold, float soft_knee_fraction) {
    float3 safe_color = sanitizeHDR(color);
    float brightness = max(safe_color.r, max(safe_color.g, safe_color.b));
    if (brightness <= 1e-6) {
        return float3(0.0, 0.0, 0.0);
    }
    float safe_threshold = max(threshold, 0.0);
    // Keep knee <= safe_threshold so the ramp never extends below zero and cannot amplify darks.
    float knee = safe_threshold * saturate(soft_knee_fraction);
    float soft = 0.0;
    if (knee > 1e-6) {
        soft = clamp(brightness - safe_threshold + knee, 0.0, 2.0 * knee);
        soft = (soft * soft) / (4.0 * knee);
    }
    float contribution = max(soft, brightness - safe_threshold);
    return safe_color * (contribution / brightness);
}

float karisWeight(float3 color) {
    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

float3 sampleSource(float2 uv) {
    float3 color = source_texture.Sample(linear_sampler, uv).rgb;
    if (push.is_first_pass != 0) {
        return applyBloomThreshold(color, push.threshold, push.soft_knee_fraction);
    }
    return max(color, float3(0.0, 0.0, 0.0));
}

[shader("vertex")]
VertexOutput vertexMain(uint vertex_id : SV_VertexID) {
    // Oversized clip-space triangle covering [-1, 1]^2 with top-left UV (0, 0).
    float2 uv = float2((vertex_id << 1) & 2, vertex_id & 2);
    VertexOutput output;
    output.uv = uv;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 downsampleMain(VertexOutput input) : SV_Target {
    float dx = push.texel_size.x;
    float dy = push.texel_size.y;
    float2 uv = input.uv;

    // 13-tap overlapping 5-box layout around `uv`:
    //   a . b . c    (-2*dy)
    //   . d . e .    (-1*dy)
    //   f . g . h    ( 0   )
    //   . i . j .    (+1*dy)
    //   k . l . m    (+2*dy)
    float3 a = sampleSource(uv + float2(-2.0 * dx, -2.0 * dy));
    float3 b = sampleSource(uv + float2( 0.0,      -2.0 * dy));
    float3 c = sampleSource(uv + float2( 2.0 * dx, -2.0 * dy));

    float3 d = sampleSource(uv + float2(-1.0 * dx, -1.0 * dy));
    float3 e = sampleSource(uv + float2( 1.0 * dx, -1.0 * dy));

    float3 f = sampleSource(uv + float2(-2.0 * dx,  0.0));
    float3 g = sampleSource(uv);
    float3 h = sampleSource(uv + float2( 2.0 * dx,  0.0));

    float3 i = sampleSource(uv + float2(-1.0 * dx,  1.0 * dy));
    float3 j = sampleSource(uv + float2( 1.0 * dx,  1.0 * dy));

    float3 k = sampleSource(uv + float2(-2.0 * dx,  2.0 * dy));
    float3 l = sampleSource(uv + float2( 0.0,       2.0 * dy));
    float3 m = sampleSource(uv + float2( 2.0 * dx,  2.0 * dy));

    if (push.is_first_pass != 0) {
        // Karis average across the 5 overlapping boxes suppresses sub-pixel specular fireflies
        // without darkening large emissive surfaces on subsequent mips.
        float3 group0 = (d + e + i + j) * 0.25;
        float3 group1 = (a + b + f + g) * 0.25;
        float3 group2 = (b + c + g + h) * 0.25;
        float3 group3 = (f + g + k + l) * 0.25;
        float3 group4 = (g + h + l + m) * 0.25;

        float weight0 = 0.5   * karisWeight(group0);
        float weight1 = 0.125 * karisWeight(group1);
        float weight2 = 0.125 * karisWeight(group2);
        float weight3 = 0.125 * karisWeight(group3);
        float weight4 = 0.125 * karisWeight(group4);
        float weight_sum = weight0 + weight1 + weight2 + weight3 + weight4;

        float3 result = (
            group0 * weight0 +
            group1 * weight1 +
            group2 * weight2 +
            group3 * weight3 +
            group4 * weight4
        ) / weight_sum;
        return float4(result, 1.0);
    }

    float3 color =
        (d + e + i + j) * 0.125 +
        g * 0.125 +
        (b + f + h + l) * 0.0625 +
        (a + c + k + m) * 0.03125;
    return float4(color, 1.0);
}

[shader("fragment")]
float4 upsampleMain(VertexOutput input) : SV_Target {
    float dx = push.texel_size.x * push.filter_radius;
    float dy = push.texel_size.y * push.filter_radius;
    float2 uv = input.uv;

    // 9-tap 3x3 tent kernel (1,2,1 / 2,4,2 / 1,2,1) / 16, additively blended onto the target mip.
    float3 top_left     = source_texture.Sample(linear_sampler, uv + float2(-dx, -dy)).rgb;
    float3 top          = source_texture.Sample(linear_sampler, uv + float2(0.0, -dy)).rgb;
    float3 top_right    = source_texture.Sample(linear_sampler, uv + float2( dx, -dy)).rgb;

    float3 left         = source_texture.Sample(linear_sampler, uv + float2(-dx, 0.0)).rgb;
    float3 center       = source_texture.Sample(linear_sampler, uv).rgb;
    float3 right        = source_texture.Sample(linear_sampler, uv + float2( dx, 0.0)).rgb;

    float3 bottom_left  = source_texture.Sample(linear_sampler, uv + float2(-dx,  dy)).rgb;
    float3 bottom       = source_texture.Sample(linear_sampler, uv + float2(0.0,  dy)).rgb;
    float3 bottom_right = source_texture.Sample(linear_sampler, uv + float2( dx,  dy)).rgb;

    float3 color =
        (top_left + top_right + bottom_left + bottom_right) * 1.0 +
        (top + left + right + bottom) * 2.0 +
        center * 4.0;
    return float4(color * (1.0 / 16.0), 1.0);
}
