// Screen-plane radiance cascades with 128-bit latitude occlusion masks: screen-space diffuse and
// glossy specular global illumination for a top-down ARPG camera
//
// 0. `downsampleSceneMain` + `downsampleMipMain`: 2x2 (mip 0) and 4x4 (mip 1) averages of
//    `hdr_image` and weighted inverse depth, marched by Cascades 1+ and long Cascade 0 tails.
//    With multi-bounce on, surfaces also reflect the previous frame's half-resolution irradiance.
// 1. `traceCascade*Main`: one thread per (probe, longitude) marches its screen direction over the
//    cascade's interval into a latitude occlusion mask plus 4 band radiances, then merges the
//    parent cascade over the bits it left free. Cascades run top-down. A surface hit from the
//    side the camera cannot see only gives the light it emits itself.
// 2. `projectProbeMain`: projects each Cascade 0 probe onto L2 spherical harmonics, leaving out
//    light from behind the probe's own surface.
// 3. `gatherMain` (half-res): blends probe SH into diffuse irradiance and extracts the dominant
//    light (colour, direction, lobe concentration).
// 4. `upsampleFragmentMain` (full-res): bilateral upsample, additively blended onto `hdr_image`.
//    Shades the dominant light with the full-resolution normal and roughness (diffuse and GGX)
//    and the remaining ambient with split-sum specular.

struct GIUniforms {
    column_major float4x4 view_matrix;
    column_major float4x4 inverse_view_matrix;
    column_major float4x4 projection_matrix;
    float3 sky_ambient;
    float gi_intensity;
    float3 ground_ambient;
    float max_bounce_radiance;
    uint2 screen_extent;
    uint2 half_extent;
    uint base_probe_spacing;
    uint is_orthographic;
    uint debug_irradiance_only;
    uint longitude_count;
    uint2 probe_count;
    float occluder_thickness;
    uint debug_cascade_mask;
    float emitter_depth_weight;
    // Cascade 0 grid offset in pixels, `[0, base_probe_spacing)` (see `probeNominalCenter`).
    int2 probe_offset;
    // Both downsampled images hold texel `(screen pixel + downsample_offset) / 2`;
    // `downsample_extent` is twice their size (see `downsampledUV`).
    int2 downsample_offset;
    uint2 downsample_extent;
    uint specular_enabled;
    uint debug_specular_only;
    // Camera of the frame that wrote `half_irradiance_texture`, read by `previousBounceRadiance`:
    // `dot(previous_depth_plane, world)` is a world position's linear depth in that camera.
    column_major float4x4 previous_view_projection;
    float4 previous_depth_plane;
    uint multi_bounce_active;
};

struct CascadePushConstants {
    uint cascade_index;
    uint probe_count_x;
    uint probe_count_y;
    uint probe_spacing;
    uint longitude_count;
    float interval_start_pixels;
    float interval_end_pixels;
    uint step_count;
    uint parent_probe_count_x;
    uint parent_probe_count_y;
    // 1 marches full-resolution Hi-Z + `hdr_image` pixel by pixel; longer steps march the
    // half-resolution downsampled images.
    uint step_pixels;
    uint is_top_cascade;
    // This cascade's and its parent's grid offsets in pixels (see `probeNominalCenter`).
    int2 probe_offset;
    int2 parent_probe_offset;
};

struct DownsampleMipPushConstants {
    uint2 target_extent;
};

// Separate push-descriptor layouts prevent sampled/storage layout aliasing:
// - `downsampleSceneMain` (compute):   {0, 1, 3, 4, 7, 19, 23, 15}
//   (`...WideMain`: {0, 1, 3, 4, 7, 19, 6, 18})
// - `downsampleMipMain` (compute):     {10, 14, 23, 15} (`...WideMain`: {10, 14, 6, 18})
// - `traceCascade*Main` (compute):     {0, 1, 4, 5, 6, 10, 11, 12, 13, 14, 19}
// - `projectProbeMain` (compute):      {0, 1, 2, 5, 12, 16}
// - `gatherMain` (compute):            {0, 1, 2, 6, 9, 17, 22, 23} (`...WideMain`: 24)
// - `upsampleFragmentMain` (graphics): {0, 1, 2, 3, 7, 8, 19, 20, 21} -> `hdr_image`
[[vk::binding(0, 0)]]
ConstantBuffer<GIUniforms> gi;

[[vk::binding(1, 0)]]
Texture2D<float2> hiz_texture;

[[vk::binding(2, 0)]]
Texture2D<float4> normal_roughness_texture;

[[vk::binding(3, 0)]]
Texture2D<float4> albedo_ao_texture;

[[vk::binding(4, 0)]]
Texture2D<float4> hdr_read_texture;

[[vk::binding(5, 0)]]
Texture2D<float4> source_cascade_texture;

[[vk::binding(6, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> target_storage;

[[vk::binding(7, 0)]]
Texture2D<float4> half_irradiance_texture;

[[vk::binding(8, 0)]]
Texture2D<float4> half_normal_texture;

[[vk::binding(9, 0)]]
[[vk::image_format("rgba8_snorm")]]
RWTexture2D<float4> half_normal_storage;

// Half-resolution sanitized `hdr_image` (mip 0: 2x2, mip 1: 4x4).
[[vk::binding(10, 0)]]
Texture2D<float4> downsampled_radiance_texture;

[[vk::binding(11, 0)]]
SamplerState linear_clamp_sampler;

[[vk::binding(12, 0)]]
Texture2D<uint4> mask_read_texture;

[[vk::binding(13, 0)]]
[[vk::image_format("rgba32ui")]]
RWTexture2D<uint4> mask_storage;

// Half-resolution `.x = sum(w / linear_z)`, `.y = sum(w)` averages (mip 0: 2x2, mip 1: 4x4);
// premultiplied so bilinear filtering is exact, and inverse so that it is exact on planes.
[[vk::binding(14, 0)]]
Texture2D<float4> downsampled_depth_texture;

// Only `.xy` carry data, so the depth is `r16g16_sfloat` (binding 15) wherever that format
// supports storage writes, else `r16g16b16a16_sfloat` (binding 18, `downsampleSceneWideMain`).
[[vk::binding(15, 0)]]
[[vk::image_format("rg16f")]]
RWTexture2D<float2> downsampled_depth_storage;

[[vk::binding(18, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> downsampled_depth_storage_wide;

// Per Cascade 0 probe: 9 texels of L2 spherical-harmonic radiance (`.rgb`). Texel 0 `.a` holds
// the probe depth (`sky_depth_sentinel` for sky), texels 1 and 2 `.a` the occluded fraction above
// and below the horizon for `DebugView.gi_cascade_mask`, texels 3..5 `.a` the probe's unit normal
// (read by the gather instead of the G-buffer at the probe pixel).
[[vk::binding(16, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> probe_irradiance_storage;

[[vk::binding(17, 0)]]
Texture2D<float4> probe_irradiance_texture;

[[vk::binding(19, 0)]]
// `(metallic, emission share)`, see `mesh.slang`.
Texture2D<float2> metallic_texture;

// Half-resolution dominant directional bounce/emitter irradiance (`I_dir`, RGB) extracted from
// the blended probe L0/L1 SH inside `gatherMain` for full-resolution normal-mapped GGX specular.
[[vk::binding(20, 0)]]
Texture2D<float4> half_specular_light_texture;

// Half-resolution dominant incoming light vector (`light_dir * directionality` in `rgba8_snorm`).
[[vk::binding(21, 0)]]
Texture2D<float4> half_specular_dir_texture;

[[vk::binding(22, 0)]]
[[vk::image_format("rgba8_snorm")]]
RWTexture2D<float4> half_specular_dir_storage;

// Packed 32-bit `r11g11b10f` storage target shared by `downsampleSceneMain` (`downsampled`
// radiance) and `gatherMain` (`half_specular_light`), halving VRAM and bandwidth wherever the
// device supports `b10g11r11_ufloat_pack32` storage writes.
[[vk::binding(23, 0)]]
[[vk::image_format("r11f_g11f_b10f")]]
RWTexture2D<float3> target_rgb_storage;

// Wide `rgba16f` fallback for `half_specular_light` in `gatherWideMain` when `r11g11b10f` storage
// writes are unavailable (binding 6 is occupied by `half_irradiance`).
[[vk::binding(24, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> half_specular_light_storage_wide;

// Sentinel stored as the depth of sky probes (atlas and SH `.a`) and sky half-res irradiance
// texels: within fp16 finite range, and below any real linear depth for both perspective and
// signed-near orthographic cameras (`clip_near <= 0`, so real depths can be negative).
static const float sky_depth_sentinel = -60000.0;
static const float sky_depth_threshold = -50000.0;

bool isSkyProbeDepth(float probe_z) {
    return probe_z < sky_depth_threshold;
}

// Per-direction radiance for the two-hemisphere sky model (`sky` above the horizon, `ground`
// below, with a narrow smoothstep band to avoid single-frame aliasing on horizontal rays).
// Cosine-integrating this over a surface hemisphere reproduces `hemisphereColor(normal)` exactly.
float3 skyRadiance(float3 direction) {
    return lerp(gi.ground_ambient, gi.sky_ambient, smoothstep(-0.02, 0.02, direction.y));
}

// Pre-integrated cosine-weighted hemispherical irradiance (`/ pi`) for irradiance fallback paths.
float3 hemisphereColor(float3 normal) {
    float sky_weight = normal.y * 0.5 + 0.5;
    return lerp(gi.ground_ambient, gi.sky_ambient, sky_weight);
}

// Nominal pixel position of a probe. Every grid slides by a whole-pixel `probe_offset` in
// `[0, spacing)` that follows the ground under camera pans, so a probe keeps starting its rays
// from the same surface point while the camera moves instead of crawling across it (the source
// of pan shimmer). One extra probe per axis covers the slid-in edge.
float2 probeNominalCenter(int2 probe, uint probe_spacing, int2 probe_offset) {
    return (float2(probe) - 0.5) * float(probe_spacing) + float2(probe_offset);
}

// Inverse of `probeNominalCenter`: the fractional probe index at a pixel position, so
// `floor` is the lower bilinear neighbour and the fraction its blend weight.
float2 probeCoordinateAt(float2 position, uint probe_spacing, int2 probe_offset) {
    return (position - float2(probe_offset)) / float(probe_spacing) + 0.5;
}

// UV in the downsampled images of a screen position. Their 2x2 blocks are shifted by a
// whole-pixel offset that follows the ground under camera pans, the same way as the probe grids,
// so a small emitter's half-resolution footprint does not change as the camera moves. The images
// are padded by one texel so the shift never uncovers the screen.
float2 downsampledUV(float2 screen_position) {
    return (screen_position + float2(gi.downsample_offset)) / float2(gi.downsample_extent);
}

// Top-left full-resolution screen pixel of a downsampled texel (may lie off screen).
int2 downsampleSourcePixel(uint2 texel) {
    return int2(texel) * 2 - gi.downsample_offset;
}

int2 probeScreenPixel(int2 probe, uint probe_spacing, int2 probe_offset) {
    float2 center = probeNominalCenter(probe, probe_spacing, probe_offset);
    return int2(clamp(center, float2(0.5, 0.5), float2(gi.screen_extent) - 0.5));
}

struct HalfResSurface {
    int2 full_pixel;
    float3 normal;
};

// The first non-sky full-resolution pixel of a half-resolution texel's 2x2 quad, with its normal.
HalfResSurface resolveHalfResSurface(int2 half_pixel) {
    int2 base = half_pixel * 2;
    int2 max_pixel = int2(gi.screen_extent) - 1;
    int2 offsets[4] = {
        int2(0, 0),
        int2(1, 0),
        int2(0, 1),
        int2(1, 1),
    };
    HalfResSurface fallback;
    fallback.full_pixel = min(base, max_pixel);
    fallback.normal = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int index = 0; index < 4; ++index) {
        int2 candidate = min(base + offsets[index], max_pixel);
        float4 candidate_nr = normal_roughness_texture.Load(int3(candidate, 0));
        if (dot(candidate_nr.xyz, candidate_nr.xyz) >= 1e-4) {
            HalfResSurface result;
            result.full_pixel = candidate;
            result.normal = candidate_nr.xyz;
            return result;
        }
    }
    return fallback;
}

// Gaussian depth similarity weight: decays sharply across foreground/floor discontinuities
// (unlike Lorentzian `1 / (1 + d^2)`, which still leaked ~4-20% across 1-1.5 m floating drops).
float depthBilateralWeight(float reference_z, float sample_z, float min_sigma, float rel_sigma) {
    float sigma_z = max(min_sigma, rel_sigma * abs(reference_z));
    float delta = (sample_z - reference_z) / sigma_z;
    return exp(-0.5 * delta * delta);
}

float3 reconstructViewPosition(float2 uv, float linear_z) {
    float2 ndc = uv * 2.0 - 1.0;
    if (gi.is_orthographic != 0u) {
        float vx = (ndc.x - gi.projection_matrix[0][3]) / gi.projection_matrix[0][0];
        float vy = (ndc.y - gi.projection_matrix[1][3]) / gi.projection_matrix[1][1];
        return float3(vx, vy, -linear_z);
    }
    float vx = (ndc.x * linear_z) / gi.projection_matrix[0][0];
    float vy = (ndc.y * linear_z) / gi.projection_matrix[1][1];
    return float3(vx, vy, -linear_z);
}

float3 sanitizeBounceRadiance(float3 color) {
    float3 safe = float3(
        (isnan(color.r) || isinf(color.r)) ? 0.0 : max(color.r, 0.0),
        (isnan(color.g) || isinf(color.g)) ? 0.0 : max(color.g, 0.0),
        (isnan(color.b) || isinf(color.b)) ? 0.0 : max(color.b, 0.0)
    );
    // Hue-preserving cap suppresses single-pixel metallic specular fireflies without desaturating
    // bright emissive spell lights.
    float peak = max(safe.r, max(safe.g, safe.b));
    if (peak > gi.max_bounce_radiance) {
        safe *= (gi.max_bounce_radiance / peak);
    }
    return safe;
}

// Light GI picks up from a full-resolution pixel: none from materials that opt out of indirect
// lighting, which `mesh.slang` marks with a zero alpha.
float3 bounceRadianceAt(int2 pixel) {
    float4 hdr = hdr_read_texture.Load(int3(pixel, 0));
    return sanitizeBounceRadiance(hdr.rgb) * hdr.a;
}

// The 2x2 full-resolution pixels a downsampled texel averages, clamped to the screen: texels
// past the edge replicate it, like a clamp sampler would.
void downsampleSourcePixels(uint2 texel, out int2 first, out int2 last) {
    int2 max_source = int2(gi.screen_extent) - 1;
    int2 source = downsampleSourcePixel(texel);
    first = clamp(source, int2(0, 0), max_source);
    last = clamp(source + int2(1, 1), int2(0, 0), max_source);
}

struct UpsampleVertexOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
UpsampleVertexOutput upsampleVertexMain(uint vertex_id : SV_VertexID) {
    float2 uv = float2((vertex_id << 1) & 2, vertex_id & 2);
    UpsampleVertexOutput output;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

// Undoes the two marks `mesh.slang` stores with roughness: the sign for `cast_shadows == false`,
// and an offset of 2 for characters.
float decodeRoughness(float marked_roughness) {
    float magnitude = abs(marked_roughness);
    return magnitude >= 2.0 ? magnitude - 2.0 : magnitude;
}

// Full-resolution 4-tap bilateral diffuse + specular GI composite, additively blended onto
// `hdr_image` (opaque replace for the debug views).
[shader("fragment")]
float4 upsampleFragmentMain(UpsampleVertexOutput input) : SV_Target {
    int2 pixel_coord = int2(input.position.xy);
    float4 nr = normal_roughness_texture.Load(int3(pixel_coord, 0));
    float3 pixel_normal = nr.xyz;
    bool replace_output = (gi.debug_irradiance_only != 0u) || (gi.debug_specular_only != 0u);
    if (dot(pixel_normal, pixel_normal) < 1e-4) {
        return replace_output ? float4(0.0, 0.0, 0.0, 1.0) : float4(0.0, 0.0, 0.0, 0.0);
    }
    pixel_normal = normalize(pixel_normal);
    float roughness = clamp(decodeRoughness(nr.w), 0.04, 1.0);
    float pixel_z = hiz_texture.Load(int3(pixel_coord, 0)).x;
    bool specular_active = gi.specular_enabled != 0u;

    // Half-res texel `h` samples full-res pixel `2 * h`, so `pixel_coord * 0.5` aligns exact
    // centers on even pixels and blends 50/50 on odd pixels without a half-pixel offset.
    float2 half_coord = float2(pixel_coord) * 0.5;
    int2 base_half = int2(floor(half_coord));
    float2 frac = half_coord - float2(base_half);
    int2 max_half = int2(gi.half_extent) - 1;

    float3 diff_weighted_sum = float3(0.0, 0.0, 0.0);
    float3 irrad_normal_sum = float3(0.0, 0.0, 0.0);
    float diff_weight_total = 0.0;

    float3 dom_light_weighted_sum = float3(0.0, 0.0, 0.0);
    float4 dom_dir_weighted_sum = float4(0.0, 0.0, 0.0, 0.0);
    float spec_weight_total = 0.0;

    float3 best_diff_irrad = float3(0.0, 0.0, 0.0);
    float3 best_irrad_normal = pixel_normal;

    float3 best_dom_light = float3(0.0, 0.0, 0.0);
    float4 best_dom_dir = float4(0.0, 0.0, 0.0, 0.0);
    float best_score = -1.0;

    [unroll]
    for (int offset_y = 0; offset_y < 2; ++offset_y) {
        [unroll]
        for (int offset_x = 0; offset_x < 2; ++offset_x) {
            // On even pixels this drops three of the four taps, and two on half-even ones.
            float bilinear_weight =
                ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
            if (bilinear_weight <= 0.0) {
                continue;
            }
            int2 sample_half = clamp(base_half + int2(offset_x, offset_y), int2(0, 0), max_half);
            float4 sample_irradiance = half_irradiance_texture.Load(int3(sample_half, 0));
            if (sample_irradiance.a < sky_depth_threshold) {
                continue;
            }

            float3 sample_normal = half_normal_texture.Load(int3(sample_half, 0)).xyz;
            float normal_dot = max(dot(sample_normal, pixel_normal), 0.0);
            float depth_weight = depthBilateralWeight(pixel_z, sample_irradiance.a, 0.12, 0.02);

            // Stop across hard geometric creases (including ~59 deg pyramid ridges where
            // `dot ~= 0.51`) while keeping full weight across normal-map bumps up to ~44 deg.
            float crease_gate = smoothstep(0.55, 0.72, normal_dot);

            // Irradiance was evaluated with the half-res normal: a sharp `dot^4` keeps bumps.
            float diff_normal_weight = normal_dot * normal_dot;
            diff_normal_weight *= diff_normal_weight;
            float diff_geom = depth_weight * diff_normal_weight * crease_gate;
            float diff_weight = bilinear_weight * diff_geom;
            diff_weighted_sum += sample_irradiance.rgb * diff_weight;
            irrad_normal_sum += sample_normal * diff_weight;
            diff_weight_total += diff_weight;

            // The dominant light does not depend on the normal (it is shaded with
            // `pixel_normal` below), so only stop at geometric creases, not across bumps.
            float spec_geom = depth_weight * crease_gate;
            float spec_weight = bilinear_weight * spec_geom;
            float3 sample_dom_light = half_specular_light_texture.Load(int3(sample_half, 0)).rgb;
            // `.xyz` = light_dir * directionality, `.w` = lobe concentration.
            float4 sample_dom_dir = half_specular_dir_texture.Load(int3(sample_half, 0));
            dom_light_weighted_sum += sample_dom_light * spec_weight;
            dom_dir_weighted_sum += sample_dom_dir * spec_weight;
            spec_weight_total += spec_weight;
        }
    }

    // No tap lies on this surface: take the nearest match of all four instead.
    if (diff_weight_total <= 1e-4 || spec_weight_total <= 1e-4) {
        for (int slot = 0; slot < 4; ++slot) {
            int2 sample_half = clamp(base_half + int2(slot & 1, slot >> 1), int2(0, 0), max_half);
            float4 sample_irradiance = half_irradiance_texture.Load(int3(sample_half, 0));
            if (sample_irradiance.a < sky_depth_threshold) {
                continue;
            }
            float3 sample_normal = half_normal_texture.Load(int3(sample_half, 0)).xyz;
            float score = depthBilateralWeight(pixel_z, sample_irradiance.a, 0.12, 0.02) *
                max(dot(sample_normal, pixel_normal), 0.0);
            if (score > best_score) {
                best_score = score;
                best_diff_irrad = sample_irradiance.rgb;
                best_irrad_normal = sample_normal;
                best_dom_light = half_specular_light_texture.Load(int3(sample_half, 0)).rgb;
                best_dom_dir = half_specular_dir_texture.Load(int3(sample_half, 0));
            }
        }
    }

    float3 irradiance;
    float3 irrad_normal = pixel_normal;
    if (diff_weight_total > 1e-4) {
        float inv_weight = 1.0 / diff_weight_total;
        irradiance = diff_weighted_sum * inv_weight;
        float normal_len_sq = dot(irrad_normal_sum, irrad_normal_sum);
        if (normal_len_sq > 1e-8) {
            irrad_normal = irrad_normal_sum * rsqrt(normal_len_sq);
        }
    } else if (best_score >= 0.0) {
        irradiance = best_diff_irrad;
        float normal_len_sq = dot(best_irrad_normal, best_irrad_normal);
        if (normal_len_sq > 1e-8) {
            irrad_normal = best_irrad_normal * rsqrt(normal_len_sq);
        }
    } else {
        irradiance = hemisphereColor(pixel_normal);
    }

    float3 dom_light_color = float3(0.0, 0.0, 0.0);
    float4 dom_light_dir_and_concentration = float4(0.0, 0.0, 0.0, 0.0);
    if (spec_weight_total > 1e-4) {
        float inv_spec_weight = 1.0 / spec_weight_total;
        dom_light_color = dom_light_weighted_sum * inv_spec_weight;
        dom_light_dir_and_concentration = dom_dir_weighted_sum * inv_spec_weight;
    } else if (best_score >= 0.0) {
        dom_light_color = best_dom_light;
        dom_light_dir_and_concentration = best_dom_dir;
    }
    float3 dom_light_vec = dom_light_dir_and_concentration.xyz;
    float lobe_concentration = saturate(dom_light_dir_and_concentration.w);

    // Half-res irradiance shaded the dominant light with one normal per 2x2 quad, so bump
    // shading was subsampled and reshuffled as lights moved. Re-shade that share with
    // `pixel_normal`, as a difference so flat surfaces are unchanged.
    float3 residual_ambient = irradiance;
    float3 light_dir = float3(0.0, 0.0, 0.0);
    float directionality = length(dom_light_vec);
    if (directionality > 1e-4) {
        light_dir = dom_light_vec / directionality;
        float irrad_n_dot_l = max(dot(irrad_normal, light_dir), 0.0);
        float pixel_n_dot_l = max(dot(pixel_normal, light_dir), 0.0);
        residual_ambient = max(irradiance - dom_light_color * (irrad_n_dot_l / pi), 0.0);
        irradiance =
            max(irradiance + dom_light_color * ((pixel_n_dot_l - irrad_n_dot_l) / pi), 0.0);
    }

    if (gi.debug_irradiance_only != 0u) {
        return float4(irradiance, 1.0);
    }

    // Fdez-Aguera multi-scattering split: metals get no diffuse bounce, both lobes conserve
    // energy.
    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel_coord, 0));
    float metallic = saturate(metallic_texture.Load(int3(pixel_coord, 0)).x);
    float2 pixel_uv = (float2(pixel_coord) + 0.5) / float2(gi.screen_extent);
    float3 pixel_view = reconstructViewPosition(pixel_uv, pixel_z);
    float3 view_dir_view = viewAxisAt(pixel_view);
    // `inverse_view_matrix` is a rigid orthonormal rotation, so `view_dir_world` is unit length.
    float3 view_dir_world = mul(gi.inverse_view_matrix, float4(view_dir_view, 0.0)).xyz;
    float n_dot_v = max(dot(pixel_normal, view_dir_world), 1e-4);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo_ao.rgb, metallic);
    float3 indirect_specular_weight = computeIndirectSpecularWeight(f0, n_dot_v, roughness);

    float3 gi_specular = float3(0.0, 0.0, 0.0);
    if (specular_active) {
        // GGX for the dominant light plus split-sum specular for `residual_ambient`, which
        // excludes the dominant light's share so an emitter is not also reflected as a blur.
        float3 spec_dominant = float3(0.0, 0.0, 0.0);
        if (directionality > 1e-4) {
            float n_dot_l = max(dot(pixel_normal, light_dir), 0.0);
            float3 half_sum = light_dir + view_dir_world;
            float half_len_sq = dot(half_sum, half_sum);
            if (n_dot_l > 1e-4 && half_len_sq > 1e-8) {
                float3 half_vec = half_sum * rsqrt(half_len_sq);
                float n_dot_h = max(dot(pixel_normal, half_vec), 0.0);
                float h_dot_v = max(dot(half_vec, view_dir_world), 0.0);

                // GGX toward the light, like the sun in `mesh.slang`, with the light's own spread
                // added to the lobe (`dominantLobeConcentration`). The spread stays far below a
                // polished surface's roughness for a concentrated emitter, so the roughness map
                // breaks the highlight up into a bright core with vein sparkle around it, and only
                // broad light (low `R`) widens it into a soft sheen.
                float alpha = roughness * roughness;
                float one_minus_concentration = 1.0 - lobe_concentration;
                float alpha_light_sq =
                    0.25 * pow(one_minus_concentration, light_spread_exponent);
                float alpha_sq = min(alpha * alpha + alpha_light_sq, 1.0);
                // `D = alpha^2 / (pi denom^2)`, grouped as `(alpha^2 / denom)^2 / (pi alpha^2)` so
                // it never divides by `pi alpha^4`, which underflows below roughness 0.087.
                float distribution_denominator = n_dot_h * n_dot_h * (alpha_sq - 1.0) + 1.0;
                float ndf_ratio = alpha_sq / max(distribution_denominator, 1e-12);
                float distribution = (ndf_ratio * ndf_ratio) / (pi * alpha_sq);
                // Height-correlated Smith visibility `V = G / (4 n.l n.v)`.
                float vis_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - alpha_sq) + alpha_sq);
                float vis_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - alpha_sq) + alpha_sq);
                float visibility = 0.5 / max(vis_v + vis_l, 1e-5);

                float one_minus_hv = 1.0 - h_dot_v;
                float one_minus_hv2 = one_minus_hv * one_minus_hv;
                float3 fresnel = f0 + (1.0 - f0) * (one_minus_hv2 * one_minus_hv2 * one_minus_hv);
                float lobe = distribution * visibility * n_dot_l;
                spec_dominant = (lobe * fresnel) * dom_light_color;
            }
        }
        float3 spec_ambient = residual_ambient * indirect_specular_weight;

        float specular_occlusion = computeSpecularOcclusion(n_dot_v, albedo_ao.a, roughness);
        gi_specular =
            (spec_ambient + spec_dominant) * specular_occlusion * gi.gi_intensity;
        // A delta-like light (`R = 1`) on roughness 0.04 peaks near `D = 1.2e5`; cap (hue-
        // preserving, after `gi_intensity`) so the additive blend cannot overflow fp16
        // `hdr_image` into inf, which AgX and bloom turn into NaN pixels. The cap sits far above
        // where tone mapping saturates, so it never changes a visible highlight.
        float spec_peak = max(gi_specular.r, max(gi_specular.g, gi_specular.b));
        if (spec_peak > specular_highlight_max) {
            gi_specular *= specular_highlight_max / spec_peak;
        }
        if (gi.debug_specular_only != 0u) {
            return float4(gi_specular, 1.0);
        }
    }

    float3 indirect_diffuse_albedo =
        albedo_ao.rgb * (1.0 - metallic) * saturate(1.0 - indirect_specular_weight);
    float3 gi_diffuse = indirect_diffuse_albedo * albedo_ao.a * irradiance * gi.gi_intensity;
    return float4(gi_diffuse + gi_specular, 0.0);
}

// Analytic Split-Sum GGX BRDF approximation (Lazarov 2013 / Karis 2014) paired with Fdez-Aguera
// (2019) multi-scattering energy conservation, avoiding a BRDF LUT texture + sampler binding.
float3 computeIndirectSpecularWeight(float3 f0, float n_dot_v, float roughness) {
    static const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    static const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    float2 brdf = saturate(float2(-1.04, 1.04) * a004 + r.zw);

    float3 single_scatter_fresnel = f0 * brdf.x + brdf.y;
    float single_scatter_energy = brdf.x + brdf.y;
    float multi_scatter_energy = max(1.0 - single_scatter_energy, 0.0);
    float3 average_fresnel = f0 + (1.0 - f0) * (1.0 / 21.0);
    float3 multi_scatter_fresnel =
        multi_scatter_energy * single_scatter_fresnel * average_fresnel /
        max(1.0 - multi_scatter_energy * average_fresnel, 1e-4);
    return single_scatter_fresnel + multi_scatter_fresnel;
}

// Lagarde & de Rousiers (2014) Frostbite specular occlusion (using linear GGX roughness
// `alpha = roughness^2`): matches diffuse AO on rough surfaces, darkens grazing crevices, and
// preserves physically plausible specular on smooth/wet floors viewed steeply.
float computeSpecularOcclusion(float n_dot_v, float occlusion, float roughness) {
    float alpha = roughness * roughness;
    return saturate(
        pow(max(n_dot_v + occlusion, 1e-4), exp2(-16.0 * alpha - 1.0)) - 1.0 + occlusion
    );
}

// ---------------------------------------------------------------------------------------------
// Screen-plane cascades with latitude occlusion bitmasks.
//
// Each probe owns `longitude_count` screen directions. Each direction defines a slice: the
// half-plane through the probe bounded by the view axis `V` (probe -> camera) that projects onto
// that screen ray. Latitude `theta` is the angle from `V` inside the slice, so one 2D march sees
// every latitude of its slice. Latitudes map to 128 bits in 4 horizon-aligned bands of 32 bits:
//   band 0: [0, h - w]   band 1: [h - w, h]   band 2: [h, h + w]   band 3: [h + w, pi]
// where `h` is the world horizon's latitude in that slice and `w = min(30deg, h/2, (pi - h)/2)`.
// Band `b` is component `b` of a uint4.
// Atlas layout for probe `p`, longitude `i`: row `p.y * longitude_count + i`; mask column `p.x`
// (geometry hits only, never polluted by sky), radiance columns `4 * p.x + b` (`.rgb` = band-
// average geometry radiance over all 32 bits with only the mask's bits carrying light; band 0
// `.a` = probe origin linear depth, `sky_depth_sentinel` for sky probes; band 1 `.a` = sub-
// longitude azimuth offset; bands 2 and 3 `.a` = packed per-band sky visibilities for bands
// `(0, 1)` and `(2, 3)`).
// ---------------------------------------------------------------------------------------------

static const float pi = 3.14159265358979;
static const float3 luminance_weights = float3(0.2126, 0.7152, 0.0722); // Rec. 709.
static const float horizon_band_width = 0.523598776; // 30 degrees.
// The horizon reaches ~31 or ~149 degrees at the top of an ARPG view. The clamp only guards the
// `.orbit` debug camera; near the poles the near-horizon bands narrow instead.
static const float horizon_latitude_min = 0.0872664626; // 5 degrees.
static const float horizon_latitude_max = 3.05432619; // 175 degrees.
static const uint march_step_count_max = 1024u;
static const float emitter_depth_weight_cap = 16.0;

bool isSkyDepth(float2 depth_range) {
    // `hiz.slang` writes sky texels as `(clip_far + 1, clip_near - 1)`, so min > max.
    return depth_range.x > depth_range.y;
}

float3 viewAxisAt(float3 view_position) {
    if (gi.is_orthographic != 0u) {
        return float3(0.0, 0.0, 1.0);
    }
    float distance = length(view_position);
    return (distance > 1e-5) ? (-view_position / distance) : float3(0.0, 0.0, 1.0);
}

struct SliceFrame {
    float3 view_axis;
    float3 tangent;
    float3 world_up_view;
    // Latitude band edges `e0..e4` (`e0 = 0`, `e2` = world horizon, `e4 = pi`).
    float edges[5];
};

// Latitude in `[0, pi]` of the world horizon in the slice spanned by `view_axis` and unit
// `tangent`: direction `cos(t) V + sin(t) T` is level where its world-up component is 0. The two
// solutions are `pi` apart; the one with `sin(t) >= 0` lies in the slice's half plane, which
// flips the `atan2` arguments when the view axis points upward (`.orbit` debug camera). A slice
// that is level everywhere has no horizon; it gets the middle latitude instead of `atan2(0, 0)`.
float sliceHorizonLatitude(float3 view_axis, float3 tangent, float3 world_up_view) {
    float axis_up = dot(view_axis, world_up_view);
    float tangent_up = dot(tangent, world_up_view);
    if (abs(axis_up) < 1e-6 && abs(tangent_up) < 1e-6) {
        return 0.5 * pi;
    }
    return (axis_up >= 0.0) ? atan2(axis_up, -tangent_up) : atan2(-axis_up, tangent_up);
}

// Builds the slice for screen direction `screen_direction` (pixels, y down) at a surface point.
// The tangent comes from re-projecting a point one pixel along the screen ray at the same linear
// depth, so it follows the projection exactly (including y-flip and orthographic cameras).
SliceFrame makeSliceFrame(
    float3 view_position,
    float2 uv,
    float linear_z,
    float3 view_axis,
    float2 screen_direction
) {
    float2 uv_step = screen_direction / float2(gi.screen_extent);
    float3 along = reconstructViewPosition(uv + uv_step, linear_z) - view_position;
    float3 tangent = along - dot(along, view_axis) * view_axis;
    float tangent_length = length(tangent);
    tangent = (tangent_length > 1e-7) ? (tangent / tangent_length) : float3(1.0, 0.0, 0.0);

    float3 world_up_view = mul(gi.view_matrix, float4(0.0, 1.0, 0.0, 0.0)).xyz;
    float horizon = clamp(
        sliceHorizonLatitude(view_axis, tangent, world_up_view),
        horizon_latitude_min,
        horizon_latitude_max
    );

    float band_width = min(horizon_band_width, 0.5 * min(horizon, pi - horizon));

    SliceFrame frame;
    frame.view_axis = view_axis;
    frame.tangent = tangent;
    frame.world_up_view = world_up_view;
    frame.edges[0] = 0.0;
    frame.edges[1] = horizon - band_width;
    frame.edges[2] = horizon;
    frame.edges[3] = horizon + band_width;
    frame.edges[4] = pi;
    return frame;
}

// Latitude in `frame` of a sample offset from the probe, in `[0, pi]`.
//
// Depth samples sit on pixel centres, up to half a pixel off the marched ray, so near the probe
// `offset` can leave the slice by ~20 degrees. Projecting it into the slice would tilt flat
// floors above the horizon. Instead `offset` is measured exactly inside its own slice (probe
// pixel -> sample pixel, which always contains it), as elevation above that slice's horizon, and
// placed at the same elevation in `frame`. `sample_tangent` is that slice's unit tangent.
float sliceLatitude(float3 offset, float3 sample_tangent, float sample_horizon, SliceFrame frame) {
    float along_axis = dot(offset, frame.view_axis);
    float along_tangent = max(dot(offset, sample_tangent), 0.0);
    float latitude = (along_axis == 0.0 && along_tangent == 0.0)
        ? 0.5 * pi
        : atan2(along_tangent, along_axis);
    return clamp(frame.edges[2] + (latitude - sample_horizon), 0.0, pi);
}

// Maps a latitude to a continuous bit coordinate in `[0, 128]`, uniform within each band.
float latitudeToBit(float latitude, SliceFrame frame) {
    float bit = 0.0;
    [unroll]
    for (int band = 0; band < 4; ++band) {
        float band_start = frame.edges[band];
        float band_end = frame.edges[band + 1];
        if (latitude >= band_start) {
            float fraction = saturate((latitude - band_start) / (band_end - band_start));
            bit = 32.0 * float(band) + 32.0 * fraction;
        }
    }
    return bit;
}

// Bits `[low, high)` of one 32-bit band word, with `0 <= low, high <= 32`.
uint bandBitRange(int low, int high) {
    if (high <= low) {
        return 0u;
    }
    uint upper = (high >= 32) ? 0xFFFFFFFFu : ((1u << uint(high)) - 1u);
    uint lower = (1u << uint(low)) - 1u;
    return upper & ~lower;
}

// Conservative mask of every bit touched by the continuous bit range `[bit_start, bit_end]`.
uint4 latitudeRangeMask(float bit_start, float bit_end) {
    int first = int(clamp(floor(bit_start), 0.0, 127.0));
    int last = int(clamp(ceil(bit_end), float(first + 1), 128.0));
    uint4 mask;
    [unroll]
    for (int band = 0; band < 4; ++band) {
        int low = clamp(first - 32 * band, 0, 32);
        int high = clamp(last - 32 * band, 0, 32);
        mask[band] = bandBitRange(low, high);
    }
    return mask;
}

float2 longitudeDirection(uint longitude, uint longitude_count) {
    float angle = 2.0 * pi * (float(longitude) + 0.5) / float(longitude_count);
    return float2(cos(angle), sin(angle));
}

// Sub-longitude azimuth. Each (probe, longitude) atlas entry stores, in the `.a` of band texel
// `azimuth_band`, the luminance-weighted azimuth its light arrived from, as an offset from the
// longitude's centre in longitude widths (`[-0.5, 0.5]`). Without it Cascade 0's few longitudes
// (4 at 4 px probes) snap every light to a bin centre: harmless for diffuse, but GGX highlights
// break into squares and bumpy floors reshuffle their glints as lights move. Band 0's `.a` keeps
// the probe depth; sky probes write the sky sentinel to every band.
static const int azimuth_band = 1;
static const int sky_vis_high_band = 2;
static const int sky_vis_low_band = 3;

bool hasSkyAmbient() {
    return any(gi.sky_ambient > 0.0) || any(gi.ground_ambient > 0.0);
}

// Packs two `[0, 1]` band sky visibilities into an exact fp16 integer in `[0, 1088]` (every
// integer <= 2048 is exact in IEEE-754 fp16) at 1/32 resolution matching the 32-bit band masks.
float packSkyVisibilityPair(float v0, float v1) {
    uint q0 = uint(clamp(round(saturate(v0) * 32.0), 0.0, 32.0));
    uint q1 = uint(clamp(round(saturate(v1) * 32.0), 0.0, 32.0));
    return float(q0 * 33u + q1);
}

float2 unpackSkyVisibilityPair(float packed) {
    uint code = uint(clamp(round(packed), 0.0, 1088.0));
    uint q0 = code / 33u;
    uint q1 = code - q0 * 33u;
    return float2(float(q0), float(q1)) * (1.0 / 32.0);
}

float4 skyVisibilityFromMask(uint4 occluded) {
    uint4 free_bits = ~occluded;
    return float4(
        float(countbits(free_bits.x)),
        float(countbits(free_bits.y)),
        float(countbits(free_bits.z)),
        float(countbits(free_bits.w))
    ) * (1.0 / 32.0);
}

float azimuthOffsetOf(float azimuth_sum, float azimuth_weight) {
    return (azimuth_weight > 1e-8) ? clamp(azimuth_sum / azimuth_weight, -0.5, 0.5) : 0.0;
}

float2 longitudeDirectionWithOffset(uint longitude, uint longitude_count, float azimuth_offset) {
    float angle = 2.0 * pi * (float(longitude) + 0.5 + azimuth_offset) / float(longitude_count);
    return float2(cos(angle), sin(angle));
}

// Picks the pixel a probe's rays start from (the tile centre), returning its linear depth, or
// `sky_depth_sentinel` for sky. Picking the deepest of several pixels kept coarse probes off fox
// backs, but the pick jumped between pixels as foxes walked through the tile, which flickered the
// coarse cascades; the merge's depth weight already discounts parents that sit on a fox.
int2 resolveProbePixel(int2 probe, uint spacing, int2 probe_offset, out float probe_z) {
    int2 center = probeScreenPixel(probe, spacing, probe_offset);
    float2 center_range = hiz_texture.Load(int3(center, 0));
    probe_z = isSkyDepth(center_range) ? sky_depth_sentinel : center_range.x;
    return center;
}

// Merges the parent cascade into one child (probe, longitude) entry. Parents are the 2x2 nearest
// parent probes x parent longitudes `2i, 2i+1`, with bilinear x depth weights normalized over
// valid parents. Masks store geometry hits only (never sky), so a child's 128-bit mask gates
// parent emitter/bounce radiance at full sub-band precision even when `sky_ambient > 0`. Sky
// visibility is merged smoothly in parallel via `band_sky_vis` (packed into bands 2 and 3 `.a`),
// conditioned on `~parent_mask` so overlapping occluders do not double-darken sky AO.
//
// Every parent geometry contribution also adds its luminance-weighted azimuth to `azimuth_sum` /
// `azimuth_weight`, in units of this cascade's longitude width relative to the bin centre:
// parent longitude `2i + s` is centred at `(s - 0.5) / 2`, and its own stored offset is half as
// wide here (see `azimuthOffsetOf`).
uint4 mergeParentCascade(
    int2 probe,
    uint longitude,
    float probe_z,
    uint4 child_mask,
    inout float3 band_radiance[4],
    out float4 band_sky_vis,
    inout float azimuth_sum,
    inout float azimuth_weight,
    CascadePushConstants push
) {
    band_sky_vis = float4(0.0, 0.0, 0.0, 0.0);
    uint4 child_free = ~child_mask;
    if (all(child_free == 0u)) {
        return child_mask;
    }

    int2 parent_max = int2(int(push.parent_probe_count_x), int(push.parent_probe_count_y)) - 1;
    uint parent_longitude_count = push.longitude_count * 2u;
    float2 child_center = probeNominalCenter(probe, push.probe_spacing, push.probe_offset);
    float2 parent_coord =
        probeCoordinateAt(child_center, push.probe_spacing * 2u, push.parent_probe_offset);
    int2 base_parent = int2(floor(parent_coord));
    float2 frac = parent_coord - float2(base_parent);

    int2 parents[4];
    float parent_weights[4];
    float weight_total = 0.0;
    [unroll]
    for (int slot = 0; slot < 4; ++slot) {
        int offset_x = slot & 1;
        int offset_y = slot >> 1;
        int2 parent = clamp(base_parent + int2(offset_x, offset_y), int2(0, 0), parent_max);
        parents[slot] = parent;
        parent_weights[slot] = 0.0;
        // Band 0's `.a` holds the parent probe's origin depth (`sky_depth_sentinel` for sky).
        // Read it from the first longitude merged below so both reads share cache lines.
        int parent_row = parent.y * int(parent_longitude_count) + int(longitude * 2u);
        float parent_z = source_cascade_texture.Load(int3(parent.x * 4, parent_row, 0)).a;
        if (isSkyProbeDepth(parent_z)) {
            continue;
        }
        float bilinear_weight =
            ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
            ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
        // Scale depth tolerance with cascade probe spacing: fine cascades (4-8 px) sit on nearly
        // constant depth over a flat floor so a tight sigma stops floating objects from merging
        // floor parents below them, while coarse cascades (32+ px) keep wide floor-slope headroom.
        float spacing_scale = clamp(float(push.probe_spacing) * (1.0 / 32.0), 0.25, 1.0);
        float depth_weight = depthBilateralWeight(
            probe_z,
            parent_z,
            0.25 * spacing_scale,
            0.04 * spacing_scale
        );
        parent_weights[slot] = max(bilinear_weight * depth_weight, 1e-6);
        weight_total += parent_weights[slot];
    }
    bool sky_active = hasSkyAmbient();
    if (weight_total <= 0.0) {
        // Every parent sits on sky, so nothing carries the far field: every unoccluded child bit
        // sees the sky directly without polluting `child_mask`.
        if (sky_active) {
            band_sky_vis = skyVisibilityFromMask(child_mask);
        }
        return child_mask;
    }

    uint4 merged_mask = child_mask;
    for (int slot = 0; slot < 4; ++slot) {
        float weight = parent_weights[slot] / weight_total;
        if (weight <= 0.0) {
            continue;
        }
        float half_weight = 0.5 * weight;
        int parent_x4 = parents[slot].x * 4;
        int base_row = parents[slot].y * int(parent_longitude_count) + int(longitude * 2u);
        for (int sub_longitude = 0; sub_longitude < 2; ++sub_longitude) {
            int row = base_row + sub_longitude;
            uint4 parent_mask = mask_read_texture.Load(int3(parents[slot].x, row, 0));
            merged_mask |= parent_mask;
            // These two bands also carry the sky visibility, so read each of them only once.
            float4 sky_texels[2] = { float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0) };
            if (sky_active) {
                sky_texels[0] =
                    source_cascade_texture.Load(int3(parent_x4 + sky_vis_high_band, row, 0));
                sky_texels[1] =
                    source_cascade_texture.Load(int3(parent_x4 + sky_vis_low_band, row, 0));
            }

            if (any((parent_mask & child_free) != 0u)) {
                float4 azimuth_texel =
                    source_cascade_texture.Load(int3(parent_x4 + azimuth_band, row, 0));
                float child_azimuth = (float(sub_longitude) - 0.5) * 0.5 + 0.5 * azimuth_texel.a;
                float contribution_luminance = 0.0;
                [unroll]
                for (int band = 0; band < 4; ++band) {
                    uint free_band = child_free[band];
                    if (free_band == 0u) {
                        continue;
                    }
                    uint support = parent_mask[band];
                    uint visible_bits = countbits(support & free_band);
                    if (visible_bits == 0u) {
                        continue;
                    }
                    float visibility = float(visible_bits) / float(countbits(support));
                    float3 parent_radiance;
                    if (band == azimuth_band) {
                        parent_radiance = azimuth_texel.rgb;
                    } else if (band >= sky_vis_high_band && sky_active) {
                        parent_radiance = sky_texels[band - sky_vis_high_band].rgb;
                    } else {
                        parent_radiance =
                            source_cascade_texture.Load(int3(parent_x4 + band, row, 0)).rgb;
                    }
                    float3 contribution = (half_weight * visibility) * parent_radiance;
                    band_radiance[band] += contribution;
                    contribution_luminance += dot(contribution, luminance_weights);
                }
                azimuth_sum += contribution_luminance * child_azimuth;
                azimuth_weight += contribution_luminance;
            }

            if (sky_active) {
                float2 sky_high = unpackSkyVisibilityPair(sky_texels[0].a);
                float2 sky_low = unpackSkyVisibilityPair(sky_texels[1].a);
                float4 parent_sky = float4(sky_high.x, sky_high.y, sky_low.x, sky_low.y);
                [unroll]
                for (int band = 0; band < 4; ++band) {
                    uint free_band = child_free[band];
                    float sky_band = parent_sky[band];
                    if (free_band == 0u || sky_band <= 0.0) {
                        continue;
                    }
                    uint parent_free = ~parent_mask[band];
                    uint parent_free_count = countbits(parent_free);
                    float sky_pass = (parent_free_count > 0u)
                        ? (float(countbits(parent_free & free_band)) / float(parent_free_count))
                        : (float(countbits(free_band)) * (1.0 / 32.0));
                    band_sky_vis[band] += (half_weight * sky_pass) * sky_band;
                }
            }
        }
    }
    return merged_mask;
}

// Cascades marched pixel by pixel in the full-resolution Hi-Z and HDR images
// (`step_pixels == 1`).
[shader("compute")]
[numthreads(4, 16, 1)]
void traceCascadeFullResolutionMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform CascadePushConstants push
) {
    traceCascadeUniform(thread_id, push, true);
}

// Cascades marched with bilinear taps of the half-resolution images (`step_pixels > 1`). A
// separate pipeline because each sampling path alone needs fewer registers, so more threads stay
// resident to hide texture latency.
[shader("compute")]
[numthreads(4, 16, 1)]
void traceCascadeHalfResolutionMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform CascadePushConstants push
) {
    traceCascadeUniform(thread_id, push, false);
}

// Cascade 0 with a long interval (`interval_end_pixels > 4`, `march_step_pixels_max > 1`):
// marches full-resolution 1 px steps over `[1, 4]` where depth discretization error is largest,
// then switches to distance-growing half-resolution bilinear steps over `[4, interval_end]`.
[shader("compute")]
[numthreads(4, 16, 1)]
void traceCascadeZeroGrowingMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform CascadePushConstants push
) {
    uint probe_x = thread_id.x;
    uint row = thread_id.y;
    uint probe_y = row / push.longitude_count;
    uint longitude = row - probe_y * push.longitude_count;
    if (probe_x >= push.probe_count_x || probe_y >= push.probe_count_y) {
        return;
    }

    int2 probe = int2(int(probe_x), int(probe_y));
    int2 radiance_texel = int2(int(probe_x * 4u), int(row));
    int2 mask_texel = int2(int(probe_x), int(row));
    float probe_z = sky_depth_sentinel;
    int2 probe_pixel =
        resolveProbePixel(probe, push.probe_spacing, push.probe_offset, probe_z);
    if (isSkyProbeDepth(probe_z)) {
        writeSkyProbeAtlas(radiance_texel, mask_texel);
        return;
    }

    float2 screen_size = float2(gi.screen_extent);
    float2 probe_uv = (float2(probe_pixel) + 0.5) / screen_size;
    float3 probe_view = reconstructViewPosition(probe_uv, probe_z);
    float3 view_axis = viewAxisAt(probe_view);
    float2 screen_direction = longitudeDirection(longitude, push.longitude_count);
    SliceFrame frame = makeSliceFrame(probe_view, probe_uv, probe_z, view_axis, screen_direction);

    float2 origin = float2(probe_pixel) + 0.5;
    float2 surface_previous = float2(0.0, 0.0);
    uint4 occluded = uint4(0u, 0u, 0u, 0u);
    float3 band_radiance[4] = {
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
    };

    bool march_active = true;
    static const float full_res_end_pixels = 4.0;
    float near_end = min(push.interval_end_pixels, full_res_end_pixels);
    [unroll]
    for (uint step = 0u; step < 3u; ++step) {
        float distance = 1.5 + float(step);
        if (distance >= near_end) {
            break;
        }
        float2 sample_position = origin + screen_direction * distance;
        if (any(sample_position < 0.0) || any(sample_position >= screen_size)) {
            march_active = false;
            break;
        }
        if (accumulateFullResSample(
            sample_position,
            screen_size,
            probe_view,
            view_axis,
            frame,
            surface_previous,
            occluded,
            band_radiance
        )) {
            march_active = false;
            break;
        }
    }

    if (march_active) {
        float max_step = max(float(push.step_pixels), 2.0);
        float cursor = full_res_end_pixels;
        for (
            uint step = 0u;
            step < march_step_count_max && cursor < push.interval_end_pixels;
            ++step
        ) {
            float step_size = clamp(cursor * 0.5, 2.0, max_step);
            float next_cursor = min(cursor + step_size, push.interval_end_pixels);
            float distance = 0.5 * (cursor + next_cursor);
            float2 sample_position = origin + screen_direction * distance;
            if (any(sample_position < 0.0) || any(sample_position >= screen_size)) {
                break;
            }
            if (accumulateHalfResSample(
                sample_position,
                screen_size,
                0.0,
                probe_view,
                frame,
                surface_previous,
                occluded,
                band_radiance
            )) {
                break;
            }
            cursor = next_cursor;
        }
    }

    finishCascadeTrace(
        probe,
        longitude,
        probe_z,
        radiance_texel,
        mask_texel,
        occluded,
        band_radiance,
        push
    );
}

void writeSkyProbeAtlas(int2 radiance_texel, int2 mask_texel) {
    // Merges and the gather skip sky probes; write zeros so the atlas never holds stale data.
    [unroll]
    for (int band = 0; band < 4; ++band) {
        target_storage[radiance_texel + int2(band, 0)] =
            float4(0.0, 0.0, 0.0, sky_depth_sentinel);
    }
    mask_storage[mask_texel] = uint4(0u, 0u, 0u, 0u);
}

// A surface rising toward the camera this many times faster than it recedes from the probe is a
// jump onto a nearer object, not a slope of the same one.
static const float hidden_side_rise_min = 3.0;

// Whether a ray reaches `surface` from the side the camera cannot see. Both points are relative to
// the probe: `x` along the ray's tangent and `y` toward the camera. `hdr_image` only knows the
// colour of the visible side, so without this test a sunlit wall top or a lit crate would also
// light the shadowed ground behind it.
//
// Compares the slope from the previous sample of the same ray with the ray itself, which needs no
// normals: a surface facing the probe climbs above the line of sight, one facing away drops below.
bool isHiddenSide(float2 surface, float2 surface_previous) {
    float2 step = surface - surface_previous;
    step.x = max(step.x, 1e-4);
    bool faces_away = step.y * surface.x - step.x * surface.y < -1e-3 * surface.x;
    return faces_away || step.y > hidden_side_rise_min * step.x;
}

bool accumulateLatitudeRange(
    float front_latitude,
    float back_latitude,
    float3 sample_radiance,
    SliceFrame frame,
    inout uint4 occluded,
    inout float3 band_radiance[4]
) {
    float bit_start = latitudeToBit(min(front_latitude, back_latitude), frame);
    float bit_end = latitudeToBit(max(front_latitude, back_latitude), frame);
    uint4 range = latitudeRangeMask(bit_start, bit_end);
    uint4 newly_occluded = range & ~occluded;
    if (any(newly_occluded != 0u)) {
        [unroll]
        for (int band = 0; band < 4; ++band) {
            float fraction = float(countbits(newly_occluded[band])) * (1.0 / 32.0);
            band_radiance[band] += sample_radiance * fraction;
        }
        occluded |= range;
        if (all(occluded == 0xFFFFFFFFu)) {
            return true;
        }
    }
    return false;
}

bool accumulateFullResSample(
    float2 sample_position,
    float2 screen_size,
    float3 probe_view,
    float3 view_axis,
    SliceFrame frame,
    inout float2 surface_previous,
    inout uint4 occluded,
    inout float3 band_radiance[4]
) {
    // Full resolution: point-sample the pixel the ray crosses. Issue depth and radiance
    // loads together so memory latencies overlap.
    int2 sample_pixel = int2(sample_position);
    float2 sample_depth_range = hiz_texture.Load(int3(sample_pixel, 0));
    if (isSkyDepth(sample_depth_range)) {
        return false;
    }
    float2 sample_uv = (float2(sample_pixel) + 0.5) / screen_size;
    float3 sample_view = reconstructViewPosition(sample_uv, sample_depth_range.x);
    float3 sample_radiance = bounceRadianceAt(sample_pixel);

    float3 front_offset = sample_view - probe_view;
    float3 back_offset = front_offset - gi.occluder_thickness * viewAxisAt(sample_view);
    // Pixel-centered samples can lie slightly off the marched ray, so measure elevation
    // in the sample's own slice and place it at the same elevation in `frame`.
    float3 sample_tangent = front_offset - dot(front_offset, view_axis) * view_axis;
    float sample_tangent_length = length(sample_tangent);
    if (sample_tangent_length < 1e-7) {
        return false;
    }
    sample_tangent /= sample_tangent_length;
    float sample_horizon =
        sliceHorizonLatitude(view_axis, sample_tangent, frame.world_up_view);
    float front_latitude = sliceLatitude(front_offset, sample_tangent, sample_horizon, frame);
    float back_latitude = sliceLatitude(back_offset, sample_tangent, sample_horizon, frame);
    float2 surface =
        float2(max(dot(front_offset, frame.tangent), 0.0), dot(front_offset, frame.view_axis));
    if (isHiddenSide(surface, surface_previous)) {
        sample_radiance *= metallic_texture.Load(int3(sample_pixel, 0)).y;
    }
    surface_previous = surface;
    return accumulateLatitudeRange(
        front_latitude,
        back_latitude,
        sample_radiance,
        frame,
        occluded,
        band_radiance
    );
}

bool accumulateHalfResSample(
    float2 sample_position,
    float2 screen_size,
    float sample_lod,
    float3 probe_view,
    SliceFrame frame,
    inout float2 surface_previous,
    inout uint4 occluded,
    inout float3 band_radiance[4]
) {
    // Half-resolution (or prefiltered mip): issue depth and radiance taps together so latencies
    // overlap across the SIMD group.
    float2 sample_uv = sample_position / screen_size;
    float2 downsampled_uv = downsampledUV(sample_position);
    float2 weighted_depth = downsampled_depth_texture.SampleLevel(
        linear_clamp_sampler,
        downsampled_uv,
        sample_lod
    ).xy;
    if (weighted_depth.y < 1e-3) {
        return false;
    }
    float3 sample_view = reconstructViewPosition(sample_uv, weighted_depth.y / weighted_depth.x);
    float3 sample_radiance = downsampled_radiance_texture.SampleLevel(
        linear_clamp_sampler,
        downsampled_uv,
        sample_lod
    ).rgb;

    float3 front_offset = sample_view - probe_view;
    float3 back_offset = front_offset - gi.occluder_thickness * viewAxisAt(sample_view);
    // Continuous half-res samples sit directly on `screen_direction`, so they already lie
    // in `frame` (`sample_tangent == frame.tangent`, `sample_horizon == frame.edges[2]`).
    float front_axis = dot(front_offset, frame.view_axis);
    float front_tan = max(dot(front_offset, frame.tangent), 0.0);
    float back_axis = dot(back_offset, frame.view_axis);
    float back_tan = max(dot(back_offset, frame.tangent), 0.0);
    float front_latitude = (front_axis == 0.0 && front_tan == 0.0)
        ? 0.5 * pi
        : atan2(front_tan, front_axis);
    float back_latitude = (back_axis == 0.0 && back_tan == 0.0)
        ? 0.5 * pi
        : atan2(back_tan, back_axis);
    float2 surface = float2(front_tan, front_axis);
    if (isHiddenSide(surface, surface_previous)) {
        sample_radiance *= emissionShareOf(weighted_depth.y);
    }
    surface_previous = surface;
    return accumulateLatitudeRange(
        front_latitude,
        back_latitude,
        sample_radiance,
        frame,
        occluded,
        band_radiance
    );
}

void finishCascadeTrace(
    int2 probe,
    uint longitude,
    float probe_z,
    int2 radiance_texel,
    int2 mask_texel,
    uint4 occluded,
    inout float3 band_radiance[4],
    CascadePushConstants push
) {
    // The ray flies along the longitude centre, so its own hits weigh in at offset 0.
    float azimuth_sum = 0.0;
    float azimuth_weight = dot(
        band_radiance[0] + band_radiance[1] + band_radiance[2] + band_radiance[3],
        luminance_weights
    );
    float4 band_sky_vis = float4(0.0, 0.0, 0.0, 0.0);
    uint4 mask;
    if (push.is_top_cascade != 0u) {
        if (hasSkyAmbient()) {
            band_sky_vis = skyVisibilityFromMask(occluded);
        }
        mask = occluded;
    } else {
        mask = mergeParentCascade(
            probe,
            longitude,
            probe_z,
            occluded,
            band_radiance,
            band_sky_vis,
            azimuth_sum,
            azimuth_weight,
            push
        );
    }
    float azimuth_offset = azimuthOffsetOf(azimuth_sum, azimuth_weight);
    float sky_high_packed = packSkyVisibilityPair(band_sky_vis.x, band_sky_vis.y);
    float sky_low_packed = packSkyVisibilityPair(band_sky_vis.z, band_sky_vis.w);

    target_storage[radiance_texel + int2(0, 0)] = float4(band_radiance[0], probe_z);
    target_storage[radiance_texel + int2(1, 0)] = float4(band_radiance[1], azimuth_offset);
    target_storage[radiance_texel + int2(2, 0)] = float4(band_radiance[2], sky_high_packed);
    target_storage[radiance_texel + int2(3, 0)] = float4(band_radiance[3], sky_low_packed);
    mask_storage[mask_texel] = mask;
}

// One thread per (probe, longitude). Marches the screen ray over this cascade's interval at
// uniform step midpoints, treating every depth sample as a slab `occluder_thickness` deep behind
// its front face. Newly occluded bits take the sample's radiance; earlier samples win. Then merges
// the parent cascade over the bits this interval left free.
void traceCascadeUniform(uint3 thread_id, CascadePushConstants push, bool full_resolution) {
    uint probe_x = thread_id.x;
    uint row = thread_id.y;
    uint probe_y = row / push.longitude_count;
    uint longitude = row - probe_y * push.longitude_count;
    if (probe_x >= push.probe_count_x || probe_y >= push.probe_count_y) {
        return;
    }

    int2 probe = int2(int(probe_x), int(probe_y));
    int2 radiance_texel = int2(int(probe_x * 4u), int(row));
    int2 mask_texel = int2(int(probe_x), int(row));
    float probe_z = sky_depth_sentinel;
    int2 probe_pixel =
        resolveProbePixel(probe, push.probe_spacing, push.probe_offset, probe_z);
    if (isSkyProbeDepth(probe_z)) {
        writeSkyProbeAtlas(radiance_texel, mask_texel);
        return;
    }

    float2 screen_size = float2(gi.screen_extent);
    float2 probe_uv = (float2(probe_pixel) + 0.5) / screen_size;
    float3 probe_view = reconstructViewPosition(probe_uv, probe_z);
    float3 view_axis = viewAxisAt(probe_view);
    float2 screen_direction = longitudeDirection(longitude, push.longitude_count);
    SliceFrame frame = makeSliceFrame(probe_view, probe_uv, probe_z, view_axis, screen_direction);

    float2 origin = float2(probe_pixel) + 0.5;
    float2 surface_previous = float2(0.0, 0.0);
    uint4 occluded = uint4(0u, 0u, 0u, 0u);
    float3 band_radiance[4] = {
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
        float3(0.0, 0.0, 0.0),
    };

    uint step_count = min(push.step_count, march_step_count_max);
    float step_length = (push.interval_end_pixels - push.interval_start_pixels) /
        float(max(step_count, 1u));
    // Mip 0 (2x2) for fine steps (`< 3 px`), mip 1 (4x4) for coarse steps (`>= 3 px`). Coarser
    // mips (8x8+) were rejected because dim border texels occlude bright emitter cores and lose
    // ~9-40% GI energy.
    float sample_lod = (step_length >= 3.0) ? 1.0 : 0.0;
    for (uint step = 0u; step < step_count; ++step) {
        float distance = push.interval_start_pixels + (float(step) + 0.5) * step_length;
        // Cascade 0's first sample would land on the probe's own pixel.
        if (push.cascade_index == 0u && distance < 1.0) {
            continue;
        }
        float2 sample_position = origin + screen_direction * distance;
        if (any(sample_position < 0.0) || any(sample_position >= screen_size)) {
            break;
        }
        bool fully_occluded = full_resolution
            ? accumulateFullResSample(
                sample_position,
                screen_size,
                probe_view,
                view_axis,
                frame,
                surface_previous,
                occluded,
                band_radiance
            )
            : accumulateHalfResSample(
                sample_position,
                screen_size,
                sample_lod,
                probe_view,
                frame,
                surface_previous,
                occluded,
                band_radiance
            );
        if (fully_occluded) {
            break;
        }
    }

    finishCascadeTrace(
        probe,
        longitude,
        probe_z,
        radiance_texel,
        mask_texel,
        occluded,
        band_radiance,
        push
    );
}

// Closest depth the downsampled depth stores, in meters: keeps `1 / depth` finite in fp16.
static const float downsampled_depth_min = 0.001;

// Weighted inverse depth sample `(w / z, w)` for the downsampled depth: sky weighs 0, and with
// `emitter_depth_weight > 0` bright pixels weigh more so a small emitter keeps its own depth
// instead of averaging into the floor around it. Inverse depth, because `1 / z` is affine in
// screen space on any plane: its 2x2 average and the trace's bilinear read land exactly on a
// floor, where averaging `z` bent the floor between texel centers and the coarse cascades drew
// horizontal bands of self-occlusion at high DPI.
float2 weightedSceneDepth(int2 pixel, float luminance) {
    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    if (isSkyDepth(depth_range)) {
        return float2(0.0, 0.0);
    }
    float inverse_depth = 1.0 / max(depth_range.x, downsampled_depth_min);
    // The cap bounds how far one bright pixel pulls the average, and keeps `weight / depth`
    // within fp16 (max 65504) down to `downsampled_depth_min`.
    float weight = min(1.0 + gi.emitter_depth_weight * luminance, emitter_depth_weight_cap);
    return float2(weight * inverse_depth, weight);
}

// The downsampled depth also carries the texel's emission share, as a weight of
// `1 + emission_share_scale * share` on both channels: their ratio, the depth, is unchanged, and
// the trace needs no further texture read. A small scale keeps emitters from pulling the depth of
// texels they are filtered with.
static const float emission_share_scale = 0.125;

// Share of a downsampled sample's radiance that its surface emits itself. Filtering mixes emitters
// with the ground around them, where nearly all the light is still the emitter's, so a quarter of
// a texel already counts as fully emitting. Texels bordering the sky weigh less and read as lit
// surfaces, and with `emitter_depth_weight` on, bright surfaces read as emitters.
float emissionShareOf(float depth_weight) {
    return saturate((depth_weight - 1.0) * (4.0 / emission_share_scale));
}

// Largest fraction of the previous irradiance a surface reflects back into the cascades. Below 1,
// so the feedback converges whatever the albedo and `gi_intensity`, and low enough that light
// switched off in a white room falls below 10% within 5 frames.
static const float bounce_reflectance_max = 0.6;

// Light a downsampled texel reflects from the previous frame's GI: the second bounce, one frame
// late, and through it every later one. The old irradiance only feeds the cascades and is never
// displayed, so unlike blending old GI into the image it leaves no trails behind moving lights.
float3 previousBounceRadiance(uint2 texel) {
    if (gi.multi_bounce_active == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    int2 pixel;
    int2 last_pixel;
    downsampleSourcePixels(texel, pixel, last_pixel);
    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    if (isSkyDepth(depth_range)) {
        return float3(0.0, 0.0, 0.0);
    }

    float2 screen_size = float2(gi.screen_extent);
    float3 view_position =
        reconstructViewPosition((float2(pixel) + 0.5) / screen_size, depth_range.x);
    float4 world_position = mul(gi.inverse_view_matrix, float4(view_position, 1.0));
    float4 previous_clip = mul(gi.previous_view_projection, world_position);
    if (previous_clip.w <= 1e-4) {
        return float3(0.0, 0.0, 0.0);
    }
    float2 previous_uv = previous_clip.xy / previous_clip.w * 0.5 + 0.5;
    if (any(previous_uv < 0.0) || any(previous_uv >= 1.0)) {
        return float3(0.0, 0.0, 0.0);
    }
    int2 previous_half_pixel = int2(previous_uv * screen_size) / 2;
    float4 previous_irradiance = half_irradiance_texture.Load(int3(previous_half_pixel, 0));

    // Ground a moving object just uncovered would reflect the object's light; it skips one frame
    // of later bounces instead. Sky texels hold `sky_depth_sentinel` and fail this too.
    float previous_z = dot(gi.previous_depth_plane, world_position);
    float depth_tolerance = max(0.1, 0.01 * abs(previous_z));
    if (abs(previous_irradiance.a - previous_z) > depth_tolerance) {
        return float3(0.0, 0.0, 0.0);
    }

    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel, 0));
    float metallic = saturate(metallic_texture.Load(int3(pixel, 0)).x);
    float3 reflectance = albedo_ao.rgb * (albedo_ao.a * (1.0 - metallic) * gi.gi_intensity);
    float reflectance_peak = max(reflectance.r, max(reflectance.g, reflectance.b));
    if (reflectance_peak > bounce_reflectance_max) {
        reflectance *= bounce_reflectance_max / reflectance_peak;
    }
    // Sanitizing also stops a NaN from feeding itself back every frame.
    return sanitizeBounceRadiance(previous_irradiance.rgb * reflectance);
}

// Averages 2x2 full-resolution pixels into a downsampled radiance and inverse depth texel. Each
// pixel is sanitized first so specular fireflies and NaNs never reach the cascades.
void downsampleSceneCore(uint2 texel, out float3 out_radiance, out float2 out_depth) {
    int2 first;
    int2 last;
    downsampleSourcePixels(texel, first, last);
    float3 radiance = float3(0.0, 0.0, 0.0);
    float2 depth = float2(0.0, 0.0);
    float emitted_luminance = 0.0;
    [unroll]
    for (int index = 0; index < 4; ++index) {
        int2 pixel = int2(
            ((index & 1) == 0) ? first.x : last.x,
            ((index >> 1) == 0) ? first.y : last.y
        );
        float3 pixel_radiance = bounceRadianceAt(pixel);
        float luminance = dot(pixel_radiance, luminance_weights);
        radiance += 0.25 * pixel_radiance;
        depth += 0.25 * weightedSceneDepth(pixel, luminance);
        emitted_luminance += 0.25 * luminance * metallic_texture.Load(int3(pixel, 0)).y;
    }
    radiance += previousBounceRadiance(texel);

    float emission_share =
        saturate(emitted_luminance / max(dot(radiance, luminance_weights), 1e-6));
    out_radiance = radiance;
    out_depth = depth * (1.0 + emission_share_scale * emission_share);
}

bool isOutsideDownsampledImages(uint2 texel) {
    uint2 extent = gi.downsample_extent / 2u;
    return texel.x >= extent.x || texel.y >= extent.y;
}

// Builds the half-resolution radiance (`target_rgb_storage`, `r11g11b10f`) and inverse depth
// (`downsampled_depth_storage`, `rg16f`) that Cascades 1+ march, from `hdr_image` and Hi-Z.
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleSceneMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 texel = thread_id.xy;
    if (isOutsideDownsampledImages(texel)) {
        return;
    }
    float3 radiance;
    float2 depth;
    downsampleSceneCore(texel, radiance, depth);
    target_rgb_storage[texel] = radiance;
    downsampled_depth_storage[texel] = depth;
}

// Reduces mip `m-1` of `downsampled_radiance` and `downsampled_depth` by 2x2 into mip `m`.
// Plain box averaging preserves planar inverse depth without letting bright border texels pull
// adjacent floor samples up to occlude the emitter's core.
void downsampleMipCore(
    uint2 texel,
    out float3 out_radiance,
    out float2 out_depth
) {
    int2 base = int2(texel) * 2;
    float3 r00 = downsampled_radiance_texture.Load(int3(base + int2(0, 0), 0)).rgb;
    float3 r10 = downsampled_radiance_texture.Load(int3(base + int2(1, 0), 0)).rgb;
    float3 r01 = downsampled_radiance_texture.Load(int3(base + int2(0, 1), 0)).rgb;
    float3 r11 = downsampled_radiance_texture.Load(int3(base + int2(1, 1), 0)).rgb;
    out_radiance = 0.25 * (r00 + r10 + r01 + r11);

    float2 d00 = downsampled_depth_texture.Load(int3(base + int2(0, 0), 0)).xy;
    float2 d10 = downsampled_depth_texture.Load(int3(base + int2(1, 0), 0)).xy;
    float2 d01 = downsampled_depth_texture.Load(int3(base + int2(0, 1), 0)).xy;
    float2 d11 = downsampled_depth_texture.Load(int3(base + int2(1, 1), 0)).xy;
    out_depth = 0.25 * (d00 + d10 + d01 + d11);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleMipMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform DownsampleMipPushConstants push
) {
    uint2 texel = thread_id.xy;
    if (texel.x >= push.target_extent.x || texel.y >= push.target_extent.y) {
        return;
    }
    float3 out_radiance;
    float2 out_depth;
    downsampleMipCore(texel, out_radiance, out_depth);
    target_rgb_storage[texel] = out_radiance;
    downsampled_depth_storage[texel] = out_depth;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleMipWideMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform DownsampleMipPushConstants push
) {
    uint2 texel = thread_id.xy;
    if (texel.x >= push.target_extent.x || texel.y >= push.target_extent.y) {
        return;
    }
    float3 out_radiance;
    float2 out_depth;
    downsampleMipCore(texel, out_radiance, out_depth);
    target_storage[texel] = float4(out_radiance, 1.0);
    downsampled_depth_storage_wide[texel] = float4(out_depth, 0.0, 0.0);
}

// `downsampleSceneMain` fallback for devices without `r11g11b10f` or `rg16f` storage images.
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleSceneWideMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 texel = thread_id.xy;
    if (isOutsideDownsampledImages(texel)) {
        return;
    }
    float3 radiance;
    float2 depth;
    downsampleSceneCore(texel, radiance, depth);
    target_storage[texel] = float4(radiance, 1.0);
    downsampled_depth_storage_wide[texel] = float4(depth, 0.0, 0.0);
}

static const uint probe_sh_texel_count = 9u;

void evaluateShBasis(float3 direction, out float basis[9]) {
    basis[0] = 0.282095;
    basis[1] = 0.488603 * direction.y;
    basis[2] = 0.488603 * direction.z;
    basis[3] = 0.488603 * direction.x;
    basis[4] = 1.092548 * direction.x * direction.y;
    basis[5] = 1.092548 * direction.y * direction.z;
    basis[6] = 0.315392 * (3.0 * direction.z * direction.z - 1.0);
    basis[7] = 1.092548 * direction.x * direction.z;
    basis[8] = 0.546274 * (direction.x * direction.x - direction.y * direction.y);
}

// Inverse Hi-Z depth, or 0 for sky and for pixels outside the screen.
float inverseDepthAt(int2 pixel) {
    if (any(pixel < int2(0, 0)) || any(pixel >= int2(gi.screen_extent))) {
        return 0.0;
    }
    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    return isSkyDepth(depth_range) ? 0.0 : 1.0 / max(depth_range.x, downsampled_depth_min);
}

// View-space step along the surface at `pixel` for one pixel along `axis`. Of the two neighbours
// it uses the one on the same plane, so a probe right beside an edge gets its own face's slope.
// Inverse depth is affine on a plane, so there the second difference is zero.
float3 surfaceTangentView(int2 pixel, int2 axis, float inverse_depth, float3 view_position) {
    float next = inverseDepthAt(pixel + axis);
    float previous = inverseDepthAt(pixel - axis);
    float next_bend = abs(2.0 * next - inverseDepthAt(pixel + 2 * axis) - inverse_depth);
    float previous_bend =
        abs(2.0 * previous - inverseDepthAt(pixel - 2 * axis) - inverse_depth);
    bool use_next = next_bend <= previous_bend;
    int2 neighbor = use_next ? pixel + axis : pixel - axis;
    float neighbor_inverse_depth = use_next ? next : previous;
    // Something one pixel wide in front of the sky has no slope to measure: face the camera.
    if (neighbor_inverse_depth <= 0.0) {
        neighbor_inverse_depth = inverse_depth;
    }
    float3 neighbor_view = reconstructViewPosition(
        (float2(neighbor) + 0.5) / float2(gi.screen_extent),
        1.0 / neighbor_inverse_depth
    );
    return use_next ? (neighbor_view - view_position) : (view_position - neighbor_view);
}

// View-space normal of the flat surface under `pixel`, which must not be sky. Comes from depth
// because the G-buffer normal includes the normal map, whose bumps would reject light at random.
// Reads the depth again because the atlas stores probe depth in fp16: at 18 m that rounds by more
// than neighbouring pixels differ.
float3 surfaceNormalView(int2 pixel) {
    float inverse_depth = inverseDepthAt(pixel);
    float3 view_position = reconstructViewPosition(
        (float2(pixel) + 0.5) / float2(gi.screen_extent),
        1.0 / max(inverse_depth, 1e-6)
    );
    float3 normal = normalize(cross(
        surfaceTangentView(pixel, int2(1, 0), inverse_depth, view_position),
        surfaceTangentView(pixel, int2(0, 1), inverse_depth, view_position)
    ));
    return (dot(normal, viewAxisAt(view_position)) < 0.0) ? -normal : normal;
}

// Share of the light from a direction that reaches a surface, by the cosine to its normal. A probe
// beside an edge also sees lights behind its own face. They cannot light that face, but would tilt
// the dominant light toward them and show up as probe-sized blobs in reflections along the edge.
// The ramp is narrow, to hide the quarter-band steps `projectProbeMain` places light in.
float surfaceVisibility(float cosine) {
    return smoothstep(-0.02, 0.05, cosine);
}

// One thread per Cascade 0 probe. Integrates its radiance over the sphere (every longitude,
// band and quarter-band sub-latitude) into L2 spherical harmonics, so the gather evaluates 4
// probes per pixel instead of integrating 4 x 128+ directions. A band's hit radiance is spread
// evenly over that band's mask bits; bits no cascade assigned radiance to (no valid parent chain)
// fall back to sky.
[shader("compute")]
[numthreads(8, 8, 1)]
void projectProbeMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 probe = thread_id.xy;
    if (probe.x >= gi.probe_count.x || probe.y >= gi.probe_count.y) {
        return;
    }
    int2 first_texel = int2(int(probe.x * probe_sh_texel_count), int(probe.y));
    uint longitude_count = gi.longitude_count;
    int first_row = int(probe.y * longitude_count);
    float probe_z = source_cascade_texture.Load(int3(int(probe.x) * 4, first_row, 0)).a;
    if (isSkyProbeDepth(probe_z)) {
        for (uint texel = 0u; texel < probe_sh_texel_count; ++texel) {
            float alpha = (texel == 0u) ? sky_depth_sentinel : 0.0;
            probe_irradiance_storage[first_texel + int2(int(texel), 0)] =
                float4(0.0, 0.0, 0.0, alpha);
        }
        return;
    }

    int2 probe_pixel = probeScreenPixel(int2(probe), gi.base_probe_spacing, gi.probe_offset);
    float2 probe_uv = (float2(probe_pixel) + 0.5) / float2(gi.screen_extent);
    float3 probe_view = reconstructViewPosition(probe_uv, probe_z);
    float3 view_axis = viewAxisAt(probe_view);
    float longitude_width = 2.0 * pi / float(longitude_count);

    float3 coefficients[9];
    [unroll]
    for (int index = 0; index < 9; ++index) {
        coefficients[index] = float3(0.0, 0.0, 0.0);
    }
    float occluded_above = 0.0;
    float occluded_below = 0.0;
    float3 surface_normal_world =
        mul(gi.inverse_view_matrix, float4(surfaceNormalView(probe_pixel), 0.0)).xyz;
    float3 view_axis_world = mul(gi.inverse_view_matrix, float4(view_axis, 0.0)).xyz;

    bool sky_active = hasSkyAmbient();
    for (uint longitude = 0u; longitude < longitude_count; ++longitude) {
        int row = first_row + int(longitude);
        float4 band0_texel = source_cascade_texture.Load(int3(int(probe.x) * 4 + 0, row, 0));
        float4 band1_texel = source_cascade_texture.Load(int3(int(probe.x) * 4 + 1, row, 0));
        float4 band2_texel = source_cascade_texture.Load(int3(int(probe.x) * 4 + 2, row, 0));
        float4 band3_texel = source_cascade_texture.Load(int3(int(probe.x) * 4 + 3, row, 0));
        float3 band_radiances[4] = {
            band0_texel.rgb,
            band1_texel.rgb,
            band2_texel.rgb,
            band3_texel.rgb,
        };
        float2 sky_high = unpackSkyVisibilityPair(band2_texel.a);
        float2 sky_low = unpackSkyVisibilityPair(band3_texel.a);
        float band_sky_vis[4] = { sky_high.x, sky_high.y, sky_low.x, sky_low.y };

        // The mask bits and band edges were recorded in the centre slice; geometry light is placed
        // at the same elevation above the horizon in the slice of its actual azimuth, while smooth
        // sky stays centered in the slice.
        SliceFrame frame = makeSliceFrame(
            probe_view,
            probe_uv,
            probe_z,
            view_axis,
            longitudeDirection(longitude, longitude_count)
        );
        float azimuth_offset = band1_texel.a;
        SliceFrame light_frame = makeSliceFrame(
            probe_view,
            probe_uv,
            probe_z,
            view_axis,
            longitudeDirectionWithOffset(longitude, longitude_count, azimuth_offset)
        );
        float horizon_shift = light_frame.edges[2] - frame.edges[2];
        float3 tangent_world = mul(gi.inverse_view_matrix, float4(frame.tangent, 0.0)).xyz;
        float3 light_tangent_world =
            mul(gi.inverse_view_matrix, float4(light_frame.tangent, 0.0)).xyz;
        uint4 mask = mask_read_texture.Load(int3(int(probe.x), row, 0));
        occluded_above += float(countbits(mask.x) + countbits(mask.y));
        occluded_below += float(countbits(mask.z) + countbits(mask.w));

        [unroll]
        for (int band = 0; band < 4; ++band) {
            float3 band_radiance = band_radiances[band];
            float band_hit = float(countbits(mask[band])) * (1.0 / 32.0);
            bool has_light = band_hit > 0.0 && any(band_radiance > 0.0);
            float band_free = 1.0 - band_hit;
            float sky_vis = sky_active ? band_sky_vis[band] : 0.0;
            float free_sky_share = min(sky_vis, band_free);
            float uniform_sky_share = max(sky_vis - band_free, 0.0);
            float band_start = frame.edges[band];
            float band_size = frame.edges[band + 1] - band_start;
            [unroll]
            for (int sub = 0; sub < 4; ++sub) {
                float sub_hit = float(countbits(mask[band] & (0xFFu << uint(8 * sub)))) *
                    (1.0 / 8.0);
                float sub_free = 1.0 - sub_hit;
                float latitude_low = band_start + band_size * (float(sub) * 0.25);
                float latitude_high = latitude_low + band_size * 0.25;
                float solid_angle =
                    longitude_width * (cos(latitude_low) - cos(latitude_high));

                if (has_light && sub_hit > 0.0) {
                    float latitude_mid = clamp(
                        0.5 * (latitude_low + latitude_high) + horizon_shift,
                        0.0,
                        pi
                    );
                    float3 direction_world =
                        cos(latitude_mid) * view_axis_world +
                        sin(latitude_mid) * light_tangent_world;
                    float visibility =
                        surfaceVisibility(dot(direction_world, surface_normal_world));
                    float3 geo_incoming = band_radiance * (visibility * sub_hit / band_hit);
                    float basis[9];
                    evaluateShBasis(direction_world, basis);
                    [unroll]
                    for (int index = 0; index < 9; ++index) {
                        coefficients[index] += geo_incoming * (basis[index] * solid_angle);
                    }
                }
                if (sky_vis > 0.0) {
                    float sub_sky = uniform_sky_share +
                        ((band_free > 0.0) ? (free_sky_share * (sub_free / band_free)) : 0.0);
                    if (sub_sky > 0.0) {
                        float sky_latitude = 0.5 * (latitude_low + latitude_high);
                        float3 sky_world =
                            cos(sky_latitude) * view_axis_world +
                            sin(sky_latitude) * tangent_world;
                        float3 sky_incoming = sub_sky * skyRadiance(sky_world);
                        float sky_basis[9];
                        evaluateShBasis(sky_world, sky_basis);
                        [unroll]
                        for (int index = 0; index < 9; ++index) {
                            coefficients[index] +=
                                sky_incoming * (sky_basis[index] * solid_angle);
                        }
                    }
                }
            }
        }
    }

    // The gather's depth and normal tests read the probe's G-buffer normal; packing it here
    // saves every gather pixel a scattered full-res load per probe.
    float3 probe_normal = normal_roughness_texture.Load(int3(probe_pixel, 0)).xyz;
    probe_normal = (dot(probe_normal, probe_normal) >= 1e-4)
        ? normalize(probe_normal)
        : float3(0.0, 0.0, 0.0);
    float bits_per_half = 64.0 * float(longitude_count);
    [unroll]
    for (int index = 0; index < 9; ++index) {
        float alpha = 0.0;
        if (index == 0) {
            alpha = probe_z;
        } else if (index == 1) {
            alpha = occluded_above / bits_per_half;
        } else if (index == 2) {
            alpha = occluded_below / bits_per_half;
        } else if (index <= 5) {
            alpha = probe_normal[index - 3];
        }
        probe_irradiance_storage[first_texel + int2(index, 0)] =
            float4(coefficients[index], alpha);
    }
}

// Relative weight of the gather's outer probe ring once the inner 2x2 is fully rejected, and the
// inner bilinear weight surviving the depth and normal tests above which the ring is skipped.
static const float gather_fallback_weight = 0.02;
static const float gather_inner_quality_full = 0.5;

// Depth x normal weight of one Cascade 0 probe for a gather pixel, or -1 for a sky probe. Probe
// SH texel `.a` channels hold: 0 = depth, 1/2 = occlusion above/below, 3..5 = normal.
float gatherGeometryWeight(int2 probe, float pixel_z, float3 pixel_normal) {
    int2 first_texel = int2(probe.x * int(probe_sh_texel_count), probe.y);
    float probe_z = probe_irradiance_texture.Load(int3(first_texel, 0)).a;
    if (isSkyProbeDepth(probe_z)) {
        return -1.0;
    }
    float3 probe_normal = float3(
        probe_irradiance_texture.Load(int3(first_texel + int2(3, 0), 0)).a,
        probe_irradiance_texture.Load(int3(first_texel + int2(4, 0), 0)).a,
        probe_irradiance_texture.Load(int3(first_texel + int2(5, 0), 0)).a
    );
    float normal_dot = max(dot(probe_normal, pixel_normal), 0.0);
    // Stop at real edges, down to the ridges of a pyramid (`dot` about 0.51): a probe across one
    // holds light clipped to another surface (`surfaceVisibility`), which shows on metal as steps
    // along the ridge. Normal-mapped mud, brick and cobbles rarely tilt this far, and the outer
    // ring covers the pixels that do.
    float normal_weight = smoothstep(0.55, 0.72, normal_dot);
    float sigma_z = max(0.06, 0.01 * abs(pixel_z));
    float depth_delta = (probe_z - pixel_z) / sigma_z;
    return exp(-0.5 * depth_delta * depth_delta) * normal_weight;
}

// Extracts the dominant light from the L0/L1 SH: `out_dom_light_color` in direct-light units and
// `out_dom_light_vec = light_dir * directionality`, where `directionality = |L1| / (sqrt(3) L0)`
// is the mean cosine of the incoming light.
void extractDominantLightSh(
    float3 coefficients[9],
    float inv_weight,
    out float3 out_dom_light_color,
    out float3 out_dom_light_vec
) {
    float3 c0 = coefficients[0] * inv_weight;
    float3 c1_y = coefficients[1] * inv_weight;
    float3 c1_z = coefficients[2] * inv_weight;
    float3 c1_x = coefficients[3] * inv_weight;

    float l0 = max(dot(c0, luminance_weights), 0.0);
    float3 l1_vec = float3(
        dot(c1_x, luminance_weights),
        dot(c1_y, luminance_weights),
        dot(c1_z, luminance_weights)
    );
    float l1_len = length(l1_vec);

    out_dom_light_color = float3(0.0, 0.0, 0.0);
    out_dom_light_vec = float3(0.0, 0.0, 0.0);

    // A uniform hemisphere has `directionality = 0.5`, so sky and broad bounce stay ambient. The
    // ramp starts well above that because probes only see the light in front of their own surface
    // (`surfaceVisibility`), which alone raises it. Starting at 0.50 split flat metal faces into
    // probe-sized rectangles, where neighbouring probes fell on opposite sides of the ramp, and
    // smeared a wobbling streak below every small emitter over a glossy floor.
    if (l0 > 1e-5 && l1_len > 1e-5) {
        float directionality = saturate(l1_len / (l0 * 1.7320508));
        float dir_fraction = smoothstep(0.75, 0.95, directionality);
        if (dir_fraction > 1e-4) {
            float3 light_dir = l1_vec / l1_len;
            float3 c1_along_dir = c1_x * light_dir.x + c1_y * light_dir.y + c1_z * light_dir.z;
            // `1 / Y1` converts the L1 projection to `mesh.slang`'s `light_color` units.
            out_dom_light_color = max(c1_along_dir, 0.0) * (dir_fraction / 0.488603);
            out_dom_light_vec = light_dir * directionality;
        }
    }
}

// Concentration `R` of the dominant light's own lobe, in `[0, 1]`: `E[P2(cos)] / E[P1(cos)]`
// about its axis, from the L1 and L2 bands evaluated along it (`R = 3 e2 / (5 e1)`). Uniform
// ambient adds to L0 only, so unlike `directionality` it does not dilute `R`: a small emitter over
// bright bounce still reads as sharp. A delta light has `R = 1`, a uniform hemisphere `R = 0`.
//
// A von Mises-Fisher lobe has `R ~= 1 - 2 / k`, which spreads the GGX lobe by
// `alpha^2 ~= (1 - R) / 4`. The cascades blur concentrated lights well below their true `R`
// (latitude bands, probe blending), so the composite uses `(1 - R)^light_spread_exponent`
// instead: broad light keeps nearly the full spread (no bright band where the mirror angle lines
// up on glossy walls) while an emitter's spread falls below polished stone's roughness. Tuned by
// eye.
static const float light_spread_exponent = 4.0;

// Largest specular GI the composite adds: well inside fp16's 65504, leaving headroom for the
// lighting already in `hdr_image`.
static const float specular_highlight_max = 16384.0;

float dominantLobeConcentration(float3 coefficients[9], float inv_weight, float3 dom_light_vec) {
    float axis_length = length(dom_light_vec);
    if (axis_length <= 1e-4) {
        return 0.0;
    }
    float basis[9];
    evaluateShBasis(dom_light_vec / axis_length, basis);
    float band1 = 0.0;
    [unroll]
    for (int index = 1; index < 4; ++index) {
        band1 += dot(coefficients[index], luminance_weights) * basis[index];
    }
    float band2 = 0.0;
    [unroll]
    for (int index = 4; index < 9; ++index) {
        band2 += dot(coefficients[index], luminance_weights) * basis[index];
    }
    // The ratio is scale-free; only the guard needs the normalized magnitude.
    return (band1 * inv_weight > 1e-8) ? saturate(0.6 * band2 / band1) : 0.0;
}

void accumulateGatherProbe(
    int2 probe,
    float weight,
    inout float3 coefficients[9],
    inout float2 occlusion
) {
    int2 first_texel = int2(probe.x * int(probe_sh_texel_count), probe.y);
    [unroll]
    for (int index = 0; index < 9; ++index) {
        float4 texel = probe_irradiance_texture.Load(int3(first_texel + int2(index, 0), 0));
        coefficients[index] += weight * texel.rgb;
        if (index == 1) {
            occlusion.x += weight * texel.a;
        } else if (index == 2) {
            occlusion.y += weight * texel.a;
        }
    }
}

// Half-resolution SH gather shared by `gatherMain` and `gatherWideMain`: diffuse irradiance plus
// the dominant light for `upsampleFragmentMain`.
void gatherHalfResCore(
    uint2 half_pixel,
    out float4 out_irradiance,
    out float4 out_normal,
    out float3 out_specular_light,
    out float4 out_specular_dir
) {
    out_specular_light = float3(0.0, 0.0, 0.0);
    out_specular_dir = float4(0.0, 0.0, 0.0, 0.0);
    HalfResSurface surface = resolveHalfResSurface(int2(half_pixel));
    int2 full_pixel = surface.full_pixel;
    float3 pixel_normal = surface.normal;
    if (dot(pixel_normal, pixel_normal) < 1e-4) {
        out_irradiance = float4(0.0, 0.0, 0.0, sky_depth_sentinel);
        out_normal = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    pixel_normal = normalize(pixel_normal);
    float pixel_z = hiz_texture.Load(int3(full_pixel, 0)).x;

    uint spacing = gi.base_probe_spacing;
    float2 probe_coord = probeCoordinateAt(float2(full_pixel) + 0.5, spacing, gi.probe_offset);
    int2 base_probe = int2(floor(probe_coord));
    float2 frac = probe_coord - float2(base_probe);
    int2 probe_max = int2(gi.probe_count) - 1;

    float3 coefficients[9];
    [unroll]
    for (int index = 0; index < 9; ++index) {
        coefficients[index] = float3(0.0, 0.0, 0.0);
    }

    // Inner 2x2: bilinear x depth x normal. `inner_quality` is how much of that bilinear weight
    // survives the depth and normal tests; when a fox stands on the inner probes it drops and the
    // outer ring of the 4x4 fades in, so floor pixels keep floor probes instead of the fox's.
    int2 inner_probes[4];
    float inner_geometry[4];
    float inner_tent[4];
    float inner_quality = 0.0;
    [unroll]
    for (int slot = 0; slot < 4; ++slot) {
        int2 offset = int2(slot & 1, slot >> 1);
        int2 probe = clamp(base_probe + offset, int2(0, 0), probe_max);
        inner_probes[slot] = probe;
        inner_geometry[slot] = gatherGeometryWeight(probe, pixel_z, pixel_normal);
        float2 tent = max(1.0 - abs(float2(offset) - frac), 0.0);
        float tent_weight = tent.x * tent.y;
        inner_tent[slot] = tent_weight;
        inner_quality += tent_weight * max(inner_geometry[slot], 0.0);
    }
    float ring_scale =
        gather_fallback_weight * saturate(1.0 - inner_quality / gather_inner_quality_full);

    float2 occlusion = float2(0.0, 0.0);
    float weight_total = 0.0;
    [unroll]
    for (int slot = 0; slot < 4; ++slot) {
        float geometry = inner_geometry[slot];
        if (geometry < 0.0) {
            continue;
        }
        int2 offset = int2(slot & 1, slot >> 1);
        float spatial_weight = inner_tent[slot];
        if (ring_scale > 0.0) {
            float2 distance = abs(float2(offset) - frac);
            float2 spatial = max(1.0 - distance, 0.0) + ring_scale * max(2.0 - distance, 0.0);
            spatial_weight = spatial.x * spatial.y;
        }
        if (spatial_weight <= 0.0) {
            continue;
        }
        float weight = max(spatial_weight * geometry, 1e-8);
        weight_total += weight;
        accumulateGatherProbe(inner_probes[slot], weight, coefficients, occlusion);
    }

    // Outer 12 probes of the 4x4 neighborhood: skipped completely on ~95% of pixels where the
    // inner 2x2 already passed the depth/normal test cleanly.
    if (ring_scale > 0.0) {
        for (int slot = 0; slot < 16; ++slot) {
            int2 offset = int2((slot & 3) - 1, (slot >> 2) - 1);
            if (all(offset >= int2(0, 0)) && all(offset <= int2(1, 1))) {
                continue;
            }
            float2 distance = abs(float2(offset) - frac);
            // Keep the inner tent term on the shared axis so edge-adjacent outer probes retain
            // their full fallback weight when a foreground character occludes the inner 2x2.
            float2 spatial = max(1.0 - distance, 0.0) + ring_scale * max(2.0 - distance, 0.0);
            float spatial_weight = spatial.x * spatial.y;
            if (spatial_weight <= 0.0) {
                continue;
            }
            int2 probe = clamp(base_probe + offset, int2(0, 0), probe_max);
            float geometry = gatherGeometryWeight(probe, pixel_z, pixel_normal);
            if (geometry < 0.0) {
                continue;
            }
            float weight = max(spatial_weight * geometry, 1e-8);
            weight_total += weight;
            accumulateGatherProbe(probe, weight, coefficients, occlusion);
        }
    }

    float3 result;
    if (weight_total <= 0.0) {
        result = (gi.debug_cascade_mask != 0u)
            ? float3(0.0, 0.0, 1.0)
            : hemisphereColor(pixel_normal);
    } else if (gi.debug_cascade_mask != 0u) {
        result = float3(occlusion / weight_total, 0.0);
    } else {
        float basis[9];
        evaluateShBasis(pixel_normal, basis);
        // Cosine-lobe convolution `A_l = (pi, 2pi/3, pi/4)`, then `/ pi` for mean radiance.
        static const float band_scale[3] = { 1.0, 2.0 / 3.0, 0.25 };
        float3 irradiance = coefficients[0] * (basis[0] * band_scale[0]);
        [unroll]
        for (int index = 1; index < 4; ++index) {
            irradiance += coefficients[index] * (basis[index] * band_scale[1]);
        }
        [unroll]
        for (int index = 4; index < 9; ++index) {
            irradiance += coefficients[index] * (basis[index] * band_scale[2]);
        }
        float inv_weight = 1.0 / weight_total;
        result = max(irradiance * inv_weight, 0.0);

        // Extracted even with specular GI off: the composite re-shades the dominant light's
        // diffuse share with the full-resolution normal.
        float3 dom_light_vec;
        extractDominantLightSh(
            coefficients,
            inv_weight,
            out_specular_light,
            dom_light_vec
        );
        float lobe_concentration =
            dominantLobeConcentration(coefficients, inv_weight, dom_light_vec);
        out_specular_dir = float4(dom_light_vec, lobe_concentration);
    }
    out_irradiance = float4(result, pixel_z);
    out_normal = float4(pixel_normal, 0.0);
}

// Half-resolution SH gather (packed `r11g11b10f` dominant specular light target).
[shader("compute")]
[numthreads(8, 8, 1)]
void gatherMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 half_pixel = thread_id.xy;
    if (half_pixel.x >= gi.half_extent.x || half_pixel.y >= gi.half_extent.y) {
        return;
    }
    float4 out_irradiance;
    float4 out_normal;
    float3 out_specular_light;
    float4 out_specular_dir;
    gatherHalfResCore(
        half_pixel,
        out_irradiance,
        out_normal,
        out_specular_light,
        out_specular_dir
    );
    target_storage[half_pixel] = out_irradiance;
    half_normal_storage[half_pixel] = out_normal;
    target_rgb_storage[half_pixel] = out_specular_light;
    half_specular_dir_storage[half_pixel] = out_specular_dir;
}

// Half-resolution SH gather fallback when `r11g11b10f` storage writes are unavailable.
[shader("compute")]
[numthreads(8, 8, 1)]
void gatherWideMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 half_pixel = thread_id.xy;
    if (half_pixel.x >= gi.half_extent.x || half_pixel.y >= gi.half_extent.y) {
        return;
    }
    float4 out_irradiance;
    float4 out_normal;
    float3 out_specular_light;
    float4 out_specular_dir;
    gatherHalfResCore(
        half_pixel,
        out_irradiance,
        out_normal,
        out_specular_light,
        out_specular_dir
    );
    target_storage[half_pixel] = out_irradiance;
    half_normal_storage[half_pixel] = out_normal;
    half_specular_light_storage_wide[half_pixel] = float4(out_specular_light, 1.0);
    half_specular_dir_storage[half_pixel] = out_specular_dir;
}

