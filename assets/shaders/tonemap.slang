// Minimal AgX display transform with ASC-CDL look grading (Troy Sobotka / Benjamin Wrensch),
// plus post-pass inspection views for the stored MRT G-Buffer and linear Hi-Z depth pyramid.
// Resamples linear HDR radiance to the swapchain (the 3D targets may render at a different size,
// `Environment3D.render_scale`), optionally composites half-res bloom before exposure/AgX, and
// outputs linear Rec.709/sRGB for the hardware sRGB swapchain.

struct ToneMapPushConstants {
    float exposure_scale;
    float saturation;
    float3 slope;
    float3 offset;
    float3 power;
    float bloom_intensity; // 0.0 skips sampling bloom_texture.
    // Matches `Renderer.DebugView`: 0 = lit, 1..3 = mesh bypass, 4 = G-Buf norm|rough,
    // 5 = G-Buf albedo|AO, 6 = Hi-Z min depth, 7 = Hi-Z max depth, 8 = GI irradiance,
    // 9 = GI Cascade 0 mask, 10 = GI specular.
    uint debug_view;
    uint hiz_mip;
    float clip_near;
    float clip_far;
    uint is_orthographic;
    uint gi_active;
};

[[vk::push_constant]]
ToneMapPushConstants push;

[[vk::binding(0, 0)]]
Texture2D<float4> hdr_texture;

[[vk::binding(1, 0)]]
Texture2D<float4> bloom_texture;

[[vk::binding(2, 0)]]
SamplerState linear_sampler;

[[vk::binding(3, 0)]]
Texture2D<float2> hiz_texture;

[[vk::binding(4, 0)]]
Texture2D<float4> normal_roughness_texture;

[[vk::binding(5, 0)]]
Texture2D<float4> albedo_ao_texture;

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

// Undoes the two marks `mesh.slang` stores with roughness: the sign for `cast_shadows == false`,
// and an offset of 2 for characters.
float decodeRoughness(float marked_roughness) {
    float magnitude = abs(marked_roughness);
    return magnitude >= 2.0 ? magnitude - 2.0 : magnitude;
}

float4 debugNormalRoughness(int2 pixel, float uv_x) {
    if (abs(uv_x - 0.5) < 0.001) {
        return float4(0.22, 0.22, 0.22, 1.0);
    }
    float4 nr = normal_roughness_texture.Load(int3(pixel, 0));
    if (dot(nr.xyz, nr.xyz) < 1e-4) {
        // Zero normal sentinel marks cleared sky pixels.
        return float4(0.012, 0.018, 0.045, 1.0);
    }
    if (uv_x < 0.5) {
        float3 normal_rgb = saturate(nr.xyz * 0.5 + 0.5);
        return float4(normal_rgb * normal_rgb, 1.0);
    }
    float roughness = saturate(decodeRoughness(nr.w));
    float linear_shade = roughness * roughness;
    return float4(linear_shade, linear_shade, linear_shade, 1.0);
}

float4 debugAlbedoAO(int2 pixel, float uv_x) {
    if (abs(uv_x - 0.5) < 0.001) {
        return float4(0.22, 0.22, 0.22, 1.0);
    }
    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel, 0));
    if (uv_x < 0.5) {
        return float4(albedo_ao.rgb, 1.0);
    }
    float ao = saturate(albedo_ao.a);
    float linear_shade = ao * ao;
    return float4(linear_shade, linear_shade, linear_shade, 1.0);
}

float4 debugHiZDepth(float2 uv, bool show_max) {
    uint mip_width = 0;
    uint mip_height = 0;
    uint mip_levels = 0;
    hiz_texture.GetDimensions(push.hiz_mip, mip_width, mip_height, mip_levels);

    // Follow the Hi-Z UV-indexing contract (`floor(uv * mip_extent[k])`, never `pixel >> k`).
    int2 hiz_coord = min(
        int2(uv * float2(float(mip_width), float(mip_height))),
        int2(int(mip_width) - 1, int(mip_height) - 1)
    );
    float2 bounds = hiz_texture.Load(int3(hiz_coord, int(push.hiz_mip)));
    if (bounds.x > bounds.y) {
        // Finite empty-sky sentinel `(clip_far + 1.0, clip_near - 1.0)`.
        return float4(0.015, 0.032, 0.085, 1.0);
    }

    float depth_meters = show_max ? bounds.y : bounds.x;
    float normalized = 0.0;
    if (push.is_orthographic != 0) {
        float linear_range = max(push.clip_far - push.clip_near, 1e-4);
        normalized = saturate((depth_meters - push.clip_near) / linear_range);
    } else {
        float log_range = max(log2(push.clip_far / push.clip_near), 1e-4);
        normalized = saturate(
            log2(max(depth_meters, push.clip_near) / push.clip_near) / log_range
        );
    }
    float brightness = 1.0 - normalized;
    float linear_shade = brightness * brightness;
    float3 tint = show_max ? float3(1.0, 0.88, 0.72) : float3(0.80, 0.95, 1.0);
    return float4(tint * linear_shade, 1.0);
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

// The 3D render-target texel under a swapchain UV, for point-sampled debug views.
int2 renderTargetPixel(float2 uv) {
    uint width = 0;
    uint height = 0;
    hdr_texture.GetDimensions(width, height);
    return min(int2(uv * float2(float(width), float(height))), int2(width, height) - 1);
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
    int2 pixel = renderTargetPixel(input.uv);
    if (push.debug_view == 4) {
        return debugNormalRoughness(pixel, input.uv.x);
    }
    if (push.debug_view == 5) {
        return debugAlbedoAO(pixel, input.uv.x);
    }
    if (push.debug_view == 6) {
        return debugHiZDepth(input.uv, false);
    }
    if (push.debug_view == 7) {
        return debugHiZDepth(input.uv, true);
    }

    if ((push.debug_view == 8 || push.debug_view == 9 || push.debug_view == 10) &&
        push.gi_active == 0)
    {
        return float4(0.25, 0.25, 0.25, 1.0);
    }

    // View 9 (GI C0 mask) writes raw occlusion fractions and returns below without tone mapping.
    // Views 8 and 10 (GI irradiance and GI specular) flow through AgX like lit HDR.
    // Bilinear: exact at `render_scale = 1` (every UV is a texel centre), a soft upscale below.
    float3 hdr = hdr_texture.SampleLevel(linear_sampler, input.uv, 0.0).rgb;
    if (push.debug_view != 0 && push.debug_view != 8 && push.debug_view != 10) {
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
