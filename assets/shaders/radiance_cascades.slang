// Screen-plane radiance cascades with 128-bit latitude occlusion masks: screen-space diffuse
// global illumination for a top-down ARPG camera (`docs/gi_screen_plane_cascades.md`).
//
// Pipeline stages:
// 0. `downsampleSceneMain`: averages `hdr_image` and luminance-weighted inverse Hi-Z depth
//    `(sum w/z, sum w)` over 2x2 blocks into the half-resolution images Cascades 1+ march.
// 1. `traceCascadeMain`: top-down, one thread per (probe, longitude) marches its screen direction
//    over the cascade's interval, records a 128-bit latitude occlusion mask plus 4 horizon-aligned
//    band radiances, then merges the 2x2 parent probes' 2 longitudes.
// 2. `projectProbeMain`: projects each Cascade 0 probe's radiance (longitude x band x
//    quarter-band) onto L2 spherical harmonics once per probe.
// 3. `gatherMain` (half-res): evaluates the nearest probes' SH irradiance at the pixel normal.
//    No temporal history, so moving lights leave no trails.
// 4. `upsampleVertexMain` / `upsampleFragmentMain` (full-res graphics): 4-tap depth+normal
//    bilateral upsample composited via hardware `ONE, ONE` additive blending (or opaque replace
//    for the irradiance debug views) so `hdr_image` stays attachment-only and keeps lossless
//    compression.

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

// Separate push-descriptor layouts prevent sampled/storage layout aliasing on the atlases and
// downsampled images:
// - `downsampleSceneMain` (compute):   {0, 1, 4, 6, 15} (`...WideMain`: 18, not 15)
// - `traceCascadeMain` (compute):      {0, 1, 4, 5, 6, 10, 11, 12, 13, 14}
// - `projectProbeMain` (compute):      {0, 2, 5, 12, 16}
// - `gatherMain` (compute):            {0, 1, 2, 6, 9, 17}
// - `upsampleFragmentMain` (graphics): {0, 1, 2, 3, 7, 8} -> writes `SV_Target0` (`hdr_image`)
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

// Half-resolution sanitized `hdr_image`.
[[vk::binding(10, 0)]]
Texture2D<float4> downsampled_radiance_texture;

[[vk::binding(11, 0)]]
SamplerState linear_clamp_sampler;

[[vk::binding(12, 0)]]
Texture2D<uint4> mask_read_texture;

[[vk::binding(13, 0)]]
[[vk::image_format("rgba32ui")]]
RWTexture2D<uint4> mask_storage;

// Half-resolution `.x = sum(w / linear_z)`, `.y = sum(w)` averages; premultiplied so bilinear
// filtering is exact, and inverse so that it is exact on planes (`weightedSceneDepth`).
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

// Resolves a half-resolution irradiance texel to a representative full-resolution surface pixel
// inside its 2x2 quad, falling back to non-sky neighbors so silhouettes keep valid coverage.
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
        float3 candidate_normal = normal_roughness_texture.Load(int3(candidate, 0)).xyz;
        if (dot(candidate_normal, candidate_normal) >= 1e-4) {
            HalfResSurface result;
            result.full_pixel = candidate;
            result.normal = candidate_normal;
            return result;
        }
    }
    return fallback;
}

float depthBilateralWeight(float reference_z, float sample_z, float min_sigma, float rel_sigma) {
    float sigma_z = max(min_sigma, rel_sigma * abs(reference_z));
    float delta = (sample_z - reference_z) / sigma_z;
    return 1.0 / (1.0 + delta * delta);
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

// The 2x2 full-resolution pixels a downsampled texel averages, clamped to the screen: texels
// past the edge replicate it, like a clamp sampler would.
void downsampleSourcePixels(uint2 texel, out int2 first, out int2 last) {
    int2 max_source = int2(gi.screen_extent) - 1;
    int2 source = downsampleSourcePixel(texel);
    first = clamp(source, int2(0, 0), max_source);
    last = clamp(source + int2(1, 1), int2(0, 0), max_source);
}

// Half-resolution radiance: sanitizes each of the 2x2 `hdr_image` pixels before averaging so
// specular fireflies and NaNs never reach the cascades.
float3 downsampleRadianceTexel(uint2 texel) {
    int2 p0;
    int2 p1;
    downsampleSourcePixels(texel, p0, p1);
    float3 s00 = sanitizeBounceRadiance(hdr_read_texture.Load(int3(p0.x, p0.y, 0)).rgb);
    float3 s10 = sanitizeBounceRadiance(hdr_read_texture.Load(int3(p1.x, p0.y, 0)).rgb);
    float3 s01 = sanitizeBounceRadiance(hdr_read_texture.Load(int3(p0.x, p1.y, 0)).rgb);
    float3 s11 = sanitizeBounceRadiance(hdr_read_texture.Load(int3(p1.x, p1.y, 0)).rgb);
    return 0.25 * (s00 + s10 + s01 + s11);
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

// Full-resolution 4-tap bilateral upsample of the half-resolution irradiance buffer, composited
// onto `hdr_image` via hardware additive blending (or opaque replace when
// `debug_irradiance_only != 0`).
[shader("fragment")]
float4 upsampleFragmentMain(UpsampleVertexOutput input) : SV_Target {
    int2 pixel_coord = int2(input.position.xy);
    float3 pixel_normal = normal_roughness_texture.Load(int3(pixel_coord, 0)).xyz;
    if (dot(pixel_normal, pixel_normal) < 1e-4) {
        return (gi.debug_irradiance_only != 0u)
            ? float4(0.0, 0.0, 0.0, 1.0)
            : float4(0.0, 0.0, 0.0, 0.0);
    }
    pixel_normal = normalize(pixel_normal);
    float pixel_z = hiz_texture.Load(int3(pixel_coord, 0)).x;
    float4 albedo_ao = albedo_ao_texture.Load(int3(pixel_coord, 0));

    // Half-res texel `h` samples full-res pixel `2 * h`, so `pixel_coord * 0.5` aligns exact
    // centers on even pixels and blends 50/50 on odd pixels without a half-pixel offset.
    float2 half_coord = float2(pixel_coord) * 0.5;
    int2 base_half = int2(floor(half_coord));
    float2 frac = half_coord - float2(base_half);
    int2 max_half = int2(gi.half_extent) - 1;

    float3 weighted_sum = float3(0.0, 0.0, 0.0);
    float weight_total = 0.0;
    float3 unweighted_sum = float3(0.0, 0.0, 0.0);
    float valid_count = 0.0;

    [unroll]
    for (int offset_y = 0; offset_y < 2; ++offset_y) {
        [unroll]
        for (int offset_x = 0; offset_x < 2; ++offset_x) {
            int2 sample_half = clamp(base_half + int2(offset_x, offset_y), int2(0, 0), max_half);
            float4 sample_irradiance = half_irradiance_texture.Load(int3(sample_half, 0));
            if (sample_irradiance.a < sky_depth_threshold) {
                continue;
            }

            float3 sample_normal_raw =
                half_normal_texture.Load(int3(sample_half, 0)).xyz;
            float normal_dot = (dot(sample_normal_raw, sample_normal_raw) >= 1e-4)
                ? max(dot(normalize(sample_normal_raw), pixel_normal), 0.0)
                : 0.0;
            float normal_weight = normal_dot * normal_dot;
            normal_weight *= normal_weight;
            float depth_weight = depthBilateralWeight(pixel_z, sample_irradiance.a, 0.12, 0.02);
            float bilinear_weight =
                ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
            float weight = bilinear_weight * depth_weight * normal_weight;

            weighted_sum += sample_irradiance.rgb * weight;
            weight_total += weight;
            unweighted_sum += sample_irradiance.rgb;
            valid_count += 1.0;
        }
    }

    float3 irradiance = float3(0.0, 0.0, 0.0);
    if (weight_total > 1e-4) {
        irradiance = weighted_sum / weight_total;
    } else if (valid_count > 0.0) {
        irradiance = unweighted_sum / valid_count;
    } else {
        irradiance = hemisphereColor(pixel_normal);
    }

    if (gi.debug_irradiance_only != 0u) {
        return float4(irradiance, 1.0);
    }

    float3 gi_diffuse = albedo_ao.rgb * albedo_ao.a * irradiance * gi.gi_intensity;
    return float4(gi_diffuse, 0.0);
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
// Atlas layout for probe `p`, longitude `i`: row `p.y * longitude_count + i`; mask column `p.x`,
// radiance columns `4 * p.x + b` (`.rgb` = band-average radiance over all 32 bits with only the
// mask's bits carrying light, `.a` = the probe's origin linear depth, -1 for sky probes).
// ---------------------------------------------------------------------------------------------

static const float pi = 3.14159265358979;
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

// Picks the pixel a probe's rays start from, returning its linear depth, or
// `sky_depth_sentinel` for sky. Every
// cascade uses the tile centre. Picking the deepest of several pixels kept coarse probes off fox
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
// valid parents. A parent's radiance lives on its mask's bits, so the fraction of those bits the
// child leaves free is how much of it reaches the child. The merged mask ORs every parent mask
// so it still covers all bits that carry radiance at the next merge
// (`docs/gi_screen_plane_cascades.md` section 7).
uint4 mergeParentCascade(
    int2 probe,
    uint longitude,
    float probe_z,
    SliceFrame frame,
    uint4 child_mask,
    inout float3 band_radiance[4],
    CascadePushConstants push
) {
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
        // Every band texel's `.a` holds the parent probe's origin depth (`sky_depth_sentinel` for
        // sky). Read it from the first longitude merged below so both reads share cache lines.
        int parent_row = parent.y * int(parent_longitude_count) + int(longitude * 2u);
        float parent_z = source_cascade_texture.Load(int3(parent.x * 4, parent_row, 0)).a;
        if (isSkyProbeDepth(parent_z)) {
            continue;
        }
        float bilinear_weight =
            ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
            ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
        float depth_weight = depthBilateralWeight(probe_z, parent_z, 0.25, 0.04);
        parent_weights[slot] = max(bilinear_weight * depth_weight, 1e-6);
        weight_total += parent_weights[slot];
    }
    if (weight_total <= 0.0) {
        // Every parent sits on sky, so nothing carries the far field: the sky the top cascade
        // would have supplied is injected here instead. Without it, a neighbour with valid parents
        // ORs in a full mask and the gather never fills this probe's sky share.
        return injectSkyRadiance(child_mask, frame, band_radiance);
    }

    uint4 child_free = ~child_mask;
    uint4 merged_mask = child_mask;
    [unroll]
    for (int slot = 0; slot < 4; ++slot) {
        float weight = parent_weights[slot] / weight_total;
        if (weight <= 0.0) {
            continue;
        }
        [unroll]
        for (int sub_longitude = 0; sub_longitude < 2; ++sub_longitude) {
            int row = parents[slot].y * int(parent_longitude_count) +
                int(longitude * 2u) + sub_longitude;
            uint4 parent_mask = mask_read_texture.Load(int3(parents[slot].x, row, 0));
            merged_mask |= parent_mask;
            [unroll]
            for (int band = 0; band < 4; ++band) {
                uint support = parent_mask[band];
                uint support_count = countbits(support);
                float visibility = (support_count > 0u)
                    ? float(countbits(support & child_free[band])) / float(support_count)
                    : float(countbits(child_free[band])) / 32.0;
                int2 texel = int2(parents[slot].x * 4 + band, row);
                float3 parent_radiance = source_cascade_texture.Load(int3(texel, 0)).rgb;
                band_radiance[band] += (0.5 * weight * visibility) * parent_radiance;
            }
        }
    }
    return merged_mask;
}

// Adds sky radiance for every bit the top cascade left unoccluded and marks those bits as
// carrying radiance. Injecting the sky here, as ordinary radiance, lets merges blend it
// bilinearly like any other light; leaving it to the gather's free bits made sky occlusion jump
// between coarse probe tiles, because ORed masks change in discrete steps.
uint4 injectSkyRadiance(uint4 occluded, SliceFrame frame, inout float3 band_radiance[4]) {
    if (all(gi.sky_ambient <= 0.0) && all(gi.ground_ambient <= 0.0)) {
        return occluded;
    }
    uint4 free_bits = ~occluded;
    [unroll]
    for (int band = 0; band < 4; ++band) {
        float band_start = frame.edges[band];
        float band_size = frame.edges[band + 1] - band_start;
        [unroll]
        for (int sub = 0; sub < 4; ++sub) {
            uint sub_free = free_bits[band] & (0xFFu << uint(8 * sub));
            if (sub_free == 0u) {
                continue;
            }
            float latitude = band_start + band_size * ((float(sub) + 0.5) * 0.25);
            float3 direction_view =
                cos(latitude) * frame.view_axis + sin(latitude) * frame.tangent;
            float3 direction_world =
                mul(gi.inverse_view_matrix, float4(direction_view, 0.0)).xyz;
            band_radiance[band] +=
                skyRadiance(direction_world) * (float(countbits(sub_free)) / 32.0);
        }
    }
    return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}

// One thread per (probe, longitude). Marches the screen ray over this cascade's interval at
// step midpoints, treating every depth sample as a slab `occluder_thickness` deep behind its
// front face. Newly occluded bits take the sample's radiance; earlier samples win. Then merges
// the parent cascade over the bits this interval left free.
[shader("compute")]
[numthreads(4, 16, 1)]
void traceCascadeMain(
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
        // Merges and the gather skip sky probes; write zeros so the atlas never holds stale data.
        [unroll]
        for (int band = 0; band < 4; ++band) {
            target_storage[radiance_texel + int2(band, 0)] =
                float4(0.0, 0.0, 0.0, sky_depth_sentinel);
        }
        mask_storage[mask_texel] = uint4(0u, 0u, 0u, 0u);
        return;
    }

    float2 screen_size = float2(gi.screen_extent);
    float2 probe_uv = (float2(probe_pixel) + 0.5) / screen_size;
    float3 probe_view = reconstructViewPosition(probe_uv, probe_z);
    float3 view_axis = viewAxisAt(probe_view);
    float2 screen_direction = longitudeDirection(longitude, push.longitude_count);
    SliceFrame frame = makeSliceFrame(probe_view, probe_uv, probe_z, view_axis, screen_direction);

    float2 origin = float2(probe_pixel) + 0.5;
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

        float3 sample_view;
        float3 sample_radiance;
        if (push.step_pixels == 1u) {
            // Full resolution: point-sample the pixel the ray crosses.
            int2 sample_pixel = int2(sample_position);
            float2 sample_depth_range = hiz_texture.Load(int3(sample_pixel, 0));
            if (isSkyDepth(sample_depth_range)) {
                continue;
            }
            float2 sample_uv = (float2(sample_pixel) + 0.5) / screen_size;
            sample_view = reconstructViewPosition(sample_uv, sample_depth_range.x);
            sample_radiance =
                sanitizeBounceRadiance(hdr_read_texture.Load(int3(sample_pixel, 0)).rgb);
        } else {
            // Half resolution: bilinear 2x2-averaged depth and radiance exactly on the ray. Coarser
            // prefiltered levels were measured and rejected: averaging a small emitter's
            // radiance and its height over a big texel lost ~40% of the GI energy against a
            // full-resolution reference (`docs/gi_screen_plane_cascades.md` section 6).
            float2 sample_uv = sample_position / screen_size;
            float2 downsampled_uv = downsampledUV(sample_position);
            float2 weighted_depth = downsampled_depth_texture.SampleLevel(
                linear_clamp_sampler,
                downsampled_uv,
                0.0
            ).xy;
            if (weighted_depth.y < 1e-3) {
                continue;
            }
            sample_view = reconstructViewPosition(sample_uv, weighted_depth.y / weighted_depth.x);
            sample_radiance = downsampled_radiance_texture.SampleLevel(
                linear_clamp_sampler,
                downsampled_uv,
                0.0
            ).rgb;
        }

        float3 front_offset = sample_view - probe_view;
        float3 back_offset = front_offset - gi.occluder_thickness * viewAxisAt(sample_view);
        // The back point lies on the camera ray through the sample, so both offsets share the
        // slice through the sample.
        float3 sample_tangent = front_offset - dot(front_offset, view_axis) * view_axis;
        float sample_tangent_length = length(sample_tangent);
        if (sample_tangent_length < 1e-7) {
            continue;
        }
        sample_tangent /= sample_tangent_length;
        float sample_horizon =
            sliceHorizonLatitude(view_axis, sample_tangent, frame.world_up_view);
        float front_latitude = sliceLatitude(front_offset, sample_tangent, sample_horizon, frame);
        float back_latitude = sliceLatitude(back_offset, sample_tangent, sample_horizon, frame);
        float bit_start = latitudeToBit(min(front_latitude, back_latitude), frame);
        float bit_end = latitudeToBit(max(front_latitude, back_latitude), frame);

        uint4 range = latitudeRangeMask(bit_start, bit_end);
        uint4 newly_occluded = range & ~occluded;
        if (any(newly_occluded != 0u)) {
            [unroll]
            for (int band = 0; band < 4; ++band) {
                float fraction = float(countbits(newly_occluded[band])) / 32.0;
                band_radiance[band] += sample_radiance * fraction;
            }
            occluded |= range;
        }
    }

    uint4 mask = (push.is_top_cascade != 0u)
        ? injectSkyRadiance(occluded, frame, band_radiance)
        : mergeParentCascade(probe, longitude, probe_z, frame, occluded, band_radiance, push);

    [unroll]
    for (int band = 0; band < 4; ++band) {
        target_storage[radiance_texel + int2(band, 0)] = float4(band_radiance[band], probe_z);
    }
    mask_storage[mask_texel] = mask;
}

// Closest depth the downsampled depth stores, in meters: keeps `1 / depth` finite in fp16.
static const float downsampled_depth_min = 0.001;

// Weighted inverse depth sample `(w / z, w)` for the downsampled depth: sky weighs 0, and with
// `emitter_depth_weight > 0` bright pixels weigh more so a small emitter keeps its own depth
// instead of averaging into the floor around it. Inverse depth, because `1 / z` is affine in
// screen space on any plane: its 2x2 average and the trace's bilinear read land exactly on a
// floor, where averaging `z` bent the floor between texel centers and the coarse cascades drew
// horizontal bands of self-occlusion at high DPI.
float2 weightedSceneDepth(int2 pixel) {
    float2 depth_range = hiz_texture.Load(int3(pixel, 0));
    if (isSkyDepth(depth_range)) {
        return float2(0.0, 0.0);
    }
    float inverse_depth = 1.0 / max(depth_range.x, downsampled_depth_min);
    // Off by default; skipping it saves a second full-res `hdr_image` load per pixel.
    if (gi.emitter_depth_weight <= 0.0) {
        return float2(inverse_depth, 1.0);
    }
    float3 radiance = sanitizeBounceRadiance(hdr_read_texture.Load(int3(pixel, 0)).rgb);
    float luminance = dot(radiance, float3(0.2126, 0.7152, 0.0722));
    // The cap bounds how far one bright pixel pulls the average, and keeps `weight / depth`
    // within fp16 (max 65504) down to `downsampled_depth_min`.
    float weight = min(1.0 + gi.emitter_depth_weight * luminance, emitter_depth_weight_cap);
    return float2(weight * inverse_depth, weight);
}

// Half-resolution depth: the average of the 2x2 weighted inverse Hi-Z mip 0 samples.
float2 downsampleDepthTexel(uint2 texel) {
    int2 p0;
    int2 p1;
    downsampleSourcePixels(texel, p0, p1);
    return 0.25 * (
        weightedSceneDepth(p0) +
        weightedSceneDepth(int2(p1.x, p0.y)) +
        weightedSceneDepth(int2(p0.x, p1.y)) +
        weightedSceneDepth(p1)
    );
}

bool isOutsideDownsampledImages(uint2 texel) {
    uint2 extent = gi.downsample_extent / 2u;
    return texel.x >= extent.x || texel.y >= extent.y;
}

// Builds the half-resolution radiance (`target_storage`) and depth (`downsampled_depth_storage`)
// that Cascades 1+ march, from `hdr_image` (binding 4) and Hi-Z (binding 1).
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleSceneMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 texel = thread_id.xy;
    if (isOutsideDownsampledImages(texel)) {
        return;
    }
    target_storage[texel] = float4(downsampleRadianceTexel(texel), 1.0);
    downsampled_depth_storage[texel] = downsampleDepthTexel(texel);
}

// `downsampleSceneMain` for devices without `r16g16_sfloat` storage images.
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleSceneWideMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 texel = thread_id.xy;
    if (isOutsideDownsampledImages(texel)) {
        return;
    }
    target_storage[texel] = float4(downsampleRadianceTexel(texel), 1.0);
    downsampled_depth_storage_wide[texel] = float4(downsampleDepthTexel(texel), 0.0, 0.0);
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

    for (uint longitude = 0u; longitude < longitude_count; ++longitude) {
        float2 screen_direction = longitudeDirection(longitude, longitude_count);
        SliceFrame frame = makeSliceFrame(
            probe_view,
            probe_uv,
            probe_z,
            view_axis,
            screen_direction
        );
        int row = first_row + int(longitude);
        uint4 mask = mask_read_texture.Load(int3(int(probe.x), row, 0));
        occluded_above += float(countbits(mask.x) + countbits(mask.y));
        occluded_below += float(countbits(mask.z) + countbits(mask.w));

        [unroll]
        for (int band = 0; band < 4; ++band) {
            float3 band_radiance =
                source_cascade_texture.Load(int3(int(probe.x) * 4 + band, row, 0)).rgb;
            float band_hit = float(countbits(mask[band])) / 32.0;
            float band_start = frame.edges[band];
            float band_size = frame.edges[band + 1] - band_start;
            [unroll]
            for (int sub = 0; sub < 4; ++sub) {
                float sub_hit = float(countbits(mask[band] & (0xFFu << uint(8 * sub)))) / 8.0;
                float latitude_low = band_start + band_size * (float(sub) * 0.25);
                float latitude_high = latitude_low + band_size * 0.25;
                float latitude_mid = 0.5 * (latitude_low + latitude_high);
                float3 direction_view =
                    cos(latitude_mid) * frame.view_axis + sin(latitude_mid) * frame.tangent;
                float3 direction_world =
                    mul(gi.inverse_view_matrix, float4(direction_view, 0.0)).xyz;
                float3 incoming = (1.0 - sub_hit) * skyRadiance(direction_world);
                if (band_hit > 0.0) {
                    incoming += band_radiance * (sub_hit / band_hit);
                }
                float solid_angle =
                    longitude_width * (cos(latitude_low) - cos(latitude_high));
                float basis[9];
                evaluateShBasis(direction_world, basis);
                [unroll]
                for (int index = 0; index < 9; ++index) {
                    coefficients[index] += incoming * (basis[index] * solid_angle);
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
    float normal_weight = normal_dot * normal_dot;
    normal_weight *= normal_weight;
    float sigma_z = max(0.06, 0.01 * abs(pixel_z));
    float depth_delta = (probe_z - pixel_z) / sigma_z;
    return exp(-0.5 * depth_delta * depth_delta) * normal_weight;
}

// Half-resolution gather of Cascade 0: blends the nearest probes' SH with bilinear x depth x
// normal weights (plus a fallback ring, see above) and evaluates cosine-convolved irradiance at
// the pixel normal, divided by pi (the upsample multiplies by albedo).
[shader("compute")]
[numthreads(8, 8, 1)]
void gatherMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 half_pixel = thread_id.xy;
    if (half_pixel.x >= gi.half_extent.x || half_pixel.y >= gi.half_extent.y) {
        return;
    }

    HalfResSurface surface = resolveHalfResSurface(int2(half_pixel));
    int2 full_pixel = surface.full_pixel;
    float3 pixel_normal = surface.normal;
    if (dot(pixel_normal, pixel_normal) < 1e-4) {
        target_storage[half_pixel] = float4(0.0, 0.0, 0.0, sky_depth_sentinel);
        half_normal_storage[half_pixel] = float4(0.0, 0.0, 0.0, 0.0);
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
    float inner_geometry[4];
    float inner_quality = 0.0;
    [unroll]
    for (int slot = 0; slot < 4; ++slot) {
        int2 offset = int2(slot & 1, slot >> 1);
        int2 probe = clamp(base_probe + offset, int2(0, 0), probe_max);
        inner_geometry[slot] = gatherGeometryWeight(probe, pixel_z, pixel_normal);
        float2 tent = max(1.0 - abs(float2(offset) - frac), 0.0);
        inner_quality += tent.x * tent.y * max(inner_geometry[slot], 0.0);
    }
    float ring_scale =
        gather_fallback_weight * saturate(1.0 - inner_quality / gather_inner_quality_full);

    float2 occlusion = float2(0.0, 0.0);
    float weight_total = 0.0;
    for (int slot = 0; slot < 16; ++slot) {
        int2 offset = int2((slot & 3) - 1, (slot >> 2) - 1);
        float2 distance = abs(float2(offset) - frac);
        float2 spatial =
            max(1.0 - distance, 0.0) + ring_scale * max(2.0 - distance, 0.0);
        float spatial_weight = spatial.x * spatial.y;
        if (spatial_weight <= 0.0) {
            continue;
        }
        int2 probe = clamp(base_probe + offset, int2(0, 0), probe_max);
        bool is_inner = all(offset >= int2(0, 0)) && all(offset <= int2(1, 1));
        float geometry = is_inner
            ? inner_geometry[offset.x + 2 * offset.y]
            : gatherGeometryWeight(probe, pixel_z, pixel_normal);
        if (geometry < 0.0) {
            continue;
        }
        // A small floor keeps valid probes contributing when every weight underflows.
        float weight = max(spatial_weight * geometry, 1e-8);
        weight_total += weight;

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
        result = max(irradiance / weight_total, 0.0);
    }
    target_storage[half_pixel] = float4(result, pixel_z);
    half_normal_storage[half_pixel] = float4(pixel_normal, 0.0);
}
