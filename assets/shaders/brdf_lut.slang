// Startup compute shader generating the 128x128 Split-Sum GGX BRDF integration LUT
// (Karis 2013 / Heitz height-correlated Smith-GGX, 1024 Hammersley samples per texel).
// X axis = NdotV in [0, 1], Y axis = perceptual roughness in [0, 1].
// R = F0 scale, G = Fresnel bias (usable directly by Fdez-Aguera multi-scattering in mesh.slang).

static const float pi = 3.14159265359;
static const uint lut_size = 128;
static const uint sample_count = 1024;

[[vk::binding(0, 0)]]
[[vk::image_format("rg16f")]]
RWTexture2D<float2> lut_rg16f;

[[vk::binding(1, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> lut_rgba16f;

float radicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10; // / 2^32.
}

float2 hammersley(uint index, uint count) {
    return float2(float(index) / float(count), radicalInverseVdC(index));
}

float3 importanceSampleGGX(float2 xi, float alpha) {
    float alpha_sq = alpha * alpha;
    float phi = 2.0 * pi * xi.x;
    float cos_theta = sqrt(max((1.0 - xi.y) / (1.0 + (alpha_sq - 1.0) * xi.y), 0.0));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

// Height-correlated Smith-GGX visibility term V = G2 / (4 * NdotV * NdotL).
float visibilitySmithGGXCorrelated(float n_dot_v, float n_dot_l, float alpha) {
    float alpha_sq = alpha * alpha;
    float lambda_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - alpha_sq) + alpha_sq);
    float lambda_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - alpha_sq) + alpha_sq);
    return 0.5 / max(lambda_v + lambda_l, 1e-6);
}

float2 integrateBRDF(float n_dot_v, float roughness) {
    float3 view_dir = float3(sqrt(max(1.0 - n_dot_v * n_dot_v, 0.0)), 0.0, n_dot_v);
    float alpha = roughness * roughness;

    float scale = 0.0;
    float bias = 0.0;

    for (uint index = 0; index < sample_count; index++) {
        float2 xi = hammersley(index, sample_count);
        float3 half_vec = importanceSampleGGX(xi, alpha);
        float v_dot_h = max(dot(view_dir, half_vec), 0.0);
        float3 light_dir = 2.0 * v_dot_h * half_vec - view_dir;

        float n_dot_l = light_dir.z;
        float n_dot_h = half_vec.z;
        if (n_dot_l > 0.0) {
            float visibility = visibilitySmithGGXCorrelated(n_dot_v, n_dot_l, alpha);
            // Estimator weight = (G2 / (4 * NdotV * NdotL)) * 4 * NdotL * VdotH / NdotH.
            float g_vis = (4.0 * visibility * n_dot_l * v_dot_h) / max(n_dot_h, 1e-5);
            float one_minus_v_dot_h = saturate(1.0 - v_dot_h);
            float sq = one_minus_v_dot_h * one_minus_v_dot_h;
            float fresnel_pow = sq * sq * one_minus_v_dot_h;
            scale += (1.0 - fresnel_pow) * g_vis;
            bias += fresnel_pow * g_vis;
        }
    }

    float inv_count = 1.0 / float(sample_count);
    return saturate(float2(scale, bias) * inv_count);
}

float2 integrateTexel(uint2 coord) {
    float n_dot_v = max((float(coord.x) + 0.5) / float(lut_size), 1e-4);
    float roughness = max((float(coord.y) + 0.5) / float(lut_size), 1e-4);
    return integrateBRDF(n_dot_v, roughness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMainRG16F(uint3 thread_id : SV_DispatchThreadID) {
    if (thread_id.x >= lut_size || thread_id.y >= lut_size) {
        return;
    }
    lut_rg16f[thread_id.xy] = integrateTexel(thread_id.xy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMainRGBA16F(uint3 thread_id : SV_DispatchThreadID) {
    if (thread_id.x >= lut_size || thread_id.y >= lut_size) {
        return;
    }
    lut_rgba16f[thread_id.xy] = float4(integrateTexel(thread_id.xy), 0.0, 1.0);
}
