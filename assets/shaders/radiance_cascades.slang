// Screen-space 2.5D Radiance Cascades diffuse global illumination with a prefiltered radiance
// pyramid and fast depth/normal-gated temporal stabilization.
//
// Pipeline stages:
// 0. `downsampleRadianceMain`: builds a 4-mip half-resolution-to-1/16 prefiltered radiance pyramid
//    from `hdr_image` (sanitizing fireflies on pass 0, `[1,3,3,1]/8` 4-tap tent on passes 1..3) so
//    coarse cascades sample smooth cone-matched radiance without adding `.storage` to `hdr_image`.
// 1. `traceMergeMain`: evaluates 5 world-space 3D octahedral cascades top-down (Cascade 4 -> 0)
//    into two ping-pong `r16g16b16a16_sfloat` atlases storing `(radiance.rgb, transmittance)`,
//    packed probe-major (`texel = probe * angular_dim + angular_index`, `4x4` .. `64x64`).
// 2. `gatherTemporalMain` (half-res): bilaterally gathers Cascade 0 irradiance, reprojects each
//    3D world point through `previous_view_projection`, gates disocclusions against previous linear
//    depth and signed world normal, and temporally accumulates via `temporal_blend_alpha`.
// 3. `upsampleVertexMain` / `upsampleFragmentMain` (full-res graphics): 4-tap depth+normal
//    bilateral upsample composited via hardware `ONE, ONE` additive blending (or opaque replace
//    for debug view 8) so `hdr_image` stays attachment-only and keeps lossless compression.

struct GIUniforms {
    column_major float4x4 view_matrix;
    column_major float4x4 inverse_view_matrix;
    column_major float4x4 projection_matrix;
    column_major float4x4 previous_view_matrix;
    column_major float4x4 previous_view_projection;
    float3 sky_ambient;
    float clip_near;
    float3 ground_ambient;
    float clip_far;
    uint2 screen_extent;
    uint2 history_extent;
    uint2 atlas_extent;
    uint2 cascade0_probe_count;
    uint base_probe_spacing;
    uint hiz_mip_count;
    float gi_intensity;
    float surface_thickness;
    float max_bounce_radiance;
    uint is_orthographic;
    uint debug_irradiance_only;
    uint history_valid;
    float temporal_blend_alpha;
    uint radiance_mip_count;
    uint _pad0;
    uint _pad1;
};

struct DownsamplePushConstants {
    uint2 source_extent;
    uint2 target_extent;
    uint is_first_pass;
};

struct CascadePushConstants {
    uint cascade_index;
    uint probe_count_x;
    uint probe_count_y;
    uint probe_spacing;
    uint angular_dim;
    float t_start;
    float t_end;
    uint is_top_cascade;
};

// Separate push-descriptor layouts prevent sampled/storage layout aliasing on history and pyramid:
// - `downsampleRadianceMain` (compute): {0, 6, 10, 11}
// - `traceMergeMain` (compute):         {0, 1, 2, 4, 5, 6, 10, 11}
// - `gatherTemporalMain` (compute):     {0, 1, 2, 5, 6, 7, 8, 9}
// - `upsampleFragmentMain` (graphics):  {0, 1, 2, 3, 7, 8} -> writes `SV_Target0` (`hdr_image`)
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
Texture2D<float4> history_read_texture;

[[vk::binding(8, 0)]]
Texture2D<float4> normal_history_read_texture;

[[vk::binding(9, 0)]]
[[vk::image_format("rgba8_snorm")]]
RWTexture2D<float4> normal_history_storage;

[[vk::binding(10, 0)]]
Texture2D<float4> radiance_pyramid_texture;

[[vk::binding(11, 0)]]
SamplerState linear_clamp_sampler;

// Sentinel stored in `history.a` (within fp16 finite range) marking sky / invalid texels for
// both perspective and signed-near orthographic cameras.
static const float history_sky_sentinel = -60000.0;
static const float history_sky_threshold = -50000.0;

struct TraceResult {
    float3 radiance;
    float transmittance;
};

float3 octahedralDecode(float2 uv) {
    float2 f = uv * 2.0 - 1.0;
    float3 direction = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float fold = saturate(-direction.z);
    direction.x += (direction.x >= 0.0) ? -fold : fold;
    direction.y += (direction.y >= 0.0) ? -fold : fold;
    return normalize(direction);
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

float2 probePixelCenterFloat(int2 probe, uint probe_spacing) {
    float2 raw = (float2(probe) + 0.5) * float(probe_spacing);
    return clamp(raw, float2(0.5, 0.5), float2(gi.screen_extent) - 0.5);
}

int2 probeScreenPixel(int2 probe, uint probe_spacing) {
    return int2(probePixelCenterFloat(probe, probe_spacing));
}

// Resolves a probe's backing G-Buffer pixel. For coarse cascades (`cascade_index >= 2`), if the
// tile center falls on cleared sky (e.g. just above a wall top while panning), fall back to the
// tile's 4 sub-quadrant centers so coarse wall probes do not abruptly pop in and out.
int2 resolveProbePixel(int2 probe, uint probe_spacing, bool allow_subquadrant) {
    int2 center = probeScreenPixel(probe, probe_spacing);
    if (!allow_subquadrant) {
        return center;
    }
    float3 center_normal = normal_roughness_texture.Load(int3(center, 0)).xyz;
    if (dot(center_normal, center_normal) >= 1e-4) {
        return center;
    }

    int quarter = max(int(probe_spacing >> 2u), 1);
    int2 max_pixel = int2(gi.screen_extent) - 1;
    int2 offsets[4] = {
        int2(0, quarter),
        int2(-quarter, 0),
        int2(quarter, 0),
        int2(0, -quarter),
    };
    [unroll]
    for (int index = 0; index < 4; ++index) {
        int2 candidate = clamp(center + offsets[index], int2(0, 0), max_pixel);
        float3 candidate_normal = normal_roughness_texture.Load(int3(candidate, 0)).xyz;
        if (dot(candidate_normal, candidate_normal) >= 1e-4) {
            return candidate;
        }
    }
    return center;
}

struct HalfResSurface {
    int2 full_pixel;
    float3 normal;
};

// Resolves a half-resolution history texel to a representative full-resolution surface pixel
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

float2 projectViewToUV(float3 view_position) {
    float4 clip = mul(gi.projection_matrix, float4(view_position, 1.0));
    return (clip.xy / clip.w) * 0.5 + 0.5;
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

// Builds the prefiltered half-resolution-to-1/16 radiance pyramid. Pass 0 loads and sanitizes
// `2x2` full-res `hdr_image` texels before averaging so specular fireflies or NaNs never bleed
// into coarser mips; passes 1..3 offset 4 bilinear taps by `+/-0.75` source texels to form an
// exact separable `[1, 3, 3, 1] / 8` 4x4 overlapping tent filter.
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleRadianceMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform DownsamplePushConstants downsample_push
) {
    uint2 pixel = thread_id.xy;
    if (pixel.x >= downsample_push.target_extent.x || pixel.y >= downsample_push.target_extent.y) {
        return;
    }

    float3 filtered = float3(0.0, 0.0, 0.0);
    if (downsample_push.is_first_pass != 0u) {
        float2 src_ratio =
            float2(downsample_push.source_extent) / float2(downsample_push.target_extent);
        float2 src_center = (float2(pixel) + 0.5) * src_ratio;
        int2 max_src = int2(downsample_push.source_extent) - 1;
        int2 p0 = clamp(int2(floor(src_center - 0.5)), int2(0, 0), max_src);
        int2 p1 = min(p0 + int2(1, 1), max_src);

        float3 s00 = sanitizeBounceRadiance(
            radiance_pyramid_texture.Load(int3(p0.x, p0.y, 0)).rgb
        );
        float3 s10 = sanitizeBounceRadiance(
            radiance_pyramid_texture.Load(int3(p1.x, p0.y, 0)).rgb
        );
        float3 s01 = sanitizeBounceRadiance(
            radiance_pyramid_texture.Load(int3(p0.x, p1.y, 0)).rgb
        );
        float3 s11 = sanitizeBounceRadiance(
            radiance_pyramid_texture.Load(int3(p1.x, p1.y, 0)).rgb
        );
        filtered = 0.25 * (s00 + s10 + s01 + s11);
    } else {
        float2 uv = (float2(pixel) + 0.5) / float2(downsample_push.target_extent);
        // `+/-0.75` source texels from the shared 2x2 corner yields `[1, 3, 3, 1] / 8` per axis.
        float2 tent_offset = 0.75 / float2(downsample_push.source_extent);
        float3 t00 = radiance_pyramid_texture.SampleLevel(
            linear_clamp_sampler,
            uv + float2(-tent_offset.x, -tent_offset.y),
            0.0
        ).rgb;
        float3 t10 = radiance_pyramid_texture.SampleLevel(
            linear_clamp_sampler,
            uv + float2(tent_offset.x, -tent_offset.y),
            0.0
        ).rgb;
        float3 t01 = radiance_pyramid_texture.SampleLevel(
            linear_clamp_sampler,
            uv + float2(-tent_offset.x, tent_offset.y),
            0.0
        ).rgb;
        float3 t11 = radiance_pyramid_texture.SampleLevel(
            linear_clamp_sampler,
            uv + float2(tent_offset.x, tent_offset.y),
            0.0
        ).rgb;
        filtered = 0.25 * (t00 + t10 + t01 + t11);
    }

    target_storage[pixel] = float4(filtered, 1.0);
}

float3 sampleHitRadiance(int2 cell, uint cascade_index) {
    if (cascade_index == 0u) {
        return sanitizeBounceRadiance(hdr_read_texture.Load(int3(cell, 0)).rgb);
    }
    float2 hit_uv = (float2(cell) + 0.5) / float2(gi.screen_extent);
    float mip_lod = float(min(cascade_index - 1u, gi.radiance_mip_count - 1u));
    return radiance_pyramid_texture.SampleLevel(linear_clamp_sampler, hit_uv, mip_lod).rgb;
}

float evalRayDepth(float z0, float z1, float inv_z0, float inv_z1, float alpha) {
    if (gi.is_orthographic != 0u) {
        return lerp(z0, z1, alpha);
    }
    return 1.0 / lerp(inv_z0, inv_z1, alpha);
}

// Traces an explicit 3D view-space ray segment against the conservative linear `(min_z, max_z)`
// Hi-Z pyramid using adaptive mip-stepping DDA in normalized UV space (`floor(uv * mip_extent)`).
// Taking explicit endpoints keeps a future Bilinear Fix a localized caller swap.
//
// TODO(multi-bounce): Currently single-bounce because hits only read direct-lit `hdr_read_texture`.
// To try multi-bounce feedback with zero extra image copies, bind `albedo_ao_texture` (binding 3)
// and `history_read_texture` (binding 7) to `traceMergeMain` in `radiance_cascades.zig` (moving the
// `!self.history_valid` transition of `previous_history` into `pre_gi_barriers`). On a hit at
// `cell` when `gi.history_valid != 0u`, reproject the hit's world position through
// `gi.previous_view_projection` into `history_read_texture` (depth-gated against `.a`, matching
// `gatherTemporalMain`) and add `albedo_ao.rgb * albedo_ao.a * prev_irradiance` scaled by a
// bounce factor strictly `< 1.0` before `sanitizeBounceRadiance` to prevent runaway feedback.
TraceResult traceSegment(
    float3 start_view,
    float3 end_view,
    int2 skip_pixel,
    uint cascade_index
) {
    TraceResult miss;
    miss.radiance = float3(0.0, 0.0, 0.0);
    miss.transmittance = 1.0;

    // 1. Clip the 3D segment to `[clip_near, clip_far]` in view space before perspective divide
    // so rays aimed toward the camera never cross `clip.w <= 0` and invert screen coordinates.
    float z_start = -start_view.z;
    float z_end = -end_view.z;
    float z_min_clip = (gi.is_orthographic != 0u)
        ? (gi.clip_near + 1e-4)
        : max(gi.clip_near + 1e-3, 1e-3);
    float z_max_clip = gi.clip_far - 1e-4;

    float s_min = 0.0;
    float s_max = 1.0;
    float dz = z_end - z_start;
    if (abs(dz) > 1e-6) {
        float s_near = (z_min_clip - z_start) / dz;
        float s_far = (z_max_clip - z_start) / dz;
        s_min = max(s_min, min(s_near, s_far));
        s_max = min(s_max, max(s_near, s_far));
    } else if (z_start < z_min_clip || z_start > z_max_clip) {
        return miss;
    }
    if (s_min >= s_max) {
        return miss;
    }

    float3 clipped_start = lerp(start_view, end_view, s_min);
    float3 clipped_end = lerp(start_view, end_view, s_max);
    float z0 = -clipped_start.z;
    float z1 = -clipped_end.z;
    float inv_z0 = (gi.is_orthographic != 0u) ? 0.0 : (1.0 / z0);
    float inv_z1 = (gi.is_orthographic != 0u) ? 0.0 : (1.0 / z1);

    // 2. Project to screen UV and clip `[0, 1]^2`; off-screen segments return a clean miss.
    float2 uv0 = projectViewToUV(clipped_start);
    float2 uv1 = projectViewToUV(clipped_end);
    float2 d_uv = uv1 - uv0;

    float alpha_min = 0.0;
    float alpha_max = 1.0;
    if (abs(d_uv.x) > 1e-7) {
        float tx0 = (0.0 - uv0.x) / d_uv.x;
        float tx1 = (1.0 - uv0.x) / d_uv.x;
        alpha_min = max(alpha_min, min(tx0, tx1));
        alpha_max = min(alpha_max, max(tx0, tx1));
    } else if (uv0.x < 0.0 || uv0.x >= 1.0) {
        return miss;
    }
    if (abs(d_uv.y) > 1e-7) {
        float ty0 = (0.0 - uv0.y) / d_uv.y;
        float ty1 = (1.0 - uv0.y) / d_uv.y;
        alpha_min = max(alpha_min, min(ty0, ty1));
        alpha_max = min(alpha_max, max(ty0, ty1));
    } else if (uv0.y < 0.0 || uv0.y >= 1.0) {
        return miss;
    }
    if (alpha_min >= alpha_max) {
        return miss;
    }

    float2 screen_size = float2(gi.screen_extent);
    float clipped_screen_px = length(d_uv * screen_size) * (alpha_max - alpha_min);
    if (clipped_screen_px < 0.5) {
        // Ray runs nearly parallel to the camera ray inside a single pixel; test mip 0 directly.
        float2 mid_uv = uv0 + d_uv * (0.5 * (alpha_min + alpha_max));
        int2 cell = clamp(
            int2(floor(mid_uv * screen_size)),
            int2(0, 0),
            int2(gi.screen_extent) - 1
        );
        if (all(cell == skip_pixel)) {
            return miss;
        }
        float2 bounds = hiz_texture.Load(int3(cell, 0)).rg;
        float za = evalRayDepth(z0, z1, inv_z0, inv_z1, alpha_min);
        float zb = evalRayDepth(z0, z1, inv_z0, inv_z1, alpha_max);
        float ray_min_z = min(za, zb);
        float ray_max_z = max(za, zb);
        if (bounds.x <= bounds.y &&
            ray_max_z >= bounds.x &&
            ray_min_z <= bounds.x + gi.surface_thickness)
        {
            TraceResult hit;
            hit.radiance = sampleHitRadiance(cell, cascade_index);
            hit.transmittance = 0.0;
            return hit;
        }
        return miss;
    }

    // 3. Adaptive Hi-Z DDA: step mip up on clear/sky/behind-pillar tiles, zoom down on overlap.
    float total_screen_px = max(length(d_uv * screen_size), 1.0);
    float min_step = max(0.5 / total_screen_px, 1e-4);
    float2 inv_d_uv = float2(
        (abs(d_uv.x) > 1e-7) ? (1.0 / d_uv.x) : 0.0,
        (abs(d_uv.y) > 1e-7) ? (1.0 / d_uv.y) : 0.0
    );
    int mip_max = min(int(gi.hiz_mip_count) - 1, 7);
    float alpha = alpha_min;
    int mip = (skip_pixel.x >= 0) ? 0 : min(1, mip_max);

    static const uint max_steps = 64u;
    for (uint step = 0u; step < max_steps && alpha < alpha_max; ++step) {
        float2 uv = uv0 + d_uv * alpha;
        uint mip_width = 0u;
        uint mip_height = 0u;
        uint mip_levels = 0u;
        hiz_texture.GetDimensions(mip, mip_width, mip_height, mip_levels);
        float2 mip_size = float2(float(mip_width), float(mip_height));
        int2 cell = clamp(
            int2(floor(uv * mip_size)),
            int2(0, 0),
            int2(int(mip_width) - 1, int(mip_height) - 1)
        );

        float tx = alpha_max + 1.0;
        if (d_uv.x > 1e-7) {
            tx = ((float(cell.x + 1) / mip_size.x) - uv0.x) * inv_d_uv.x;
        } else if (d_uv.x < -1e-7) {
            tx = ((float(cell.x) / mip_size.x) - uv0.x) * inv_d_uv.x;
        }
        float ty = alpha_max + 1.0;
        if (d_uv.y > 1e-7) {
            ty = ((float(cell.y + 1) / mip_size.y) - uv0.y) * inv_d_uv.y;
        } else if (d_uv.y < -1e-7) {
            ty = ((float(cell.y) / mip_size.y) - uv0.y) * inv_d_uv.y;
        }
        float alpha_exit = min(tx, ty);
        float alpha_next = min(max(alpha_exit, alpha), alpha_max);

        float z_enter = evalRayDepth(z0, z1, inv_z0, inv_z1, alpha);
        float z_exit = evalRayDepth(z0, z1, inv_z0, inv_z1, alpha_next);
        float ray_min_z = min(z_enter, z_exit);
        float ray_max_z = max(z_enter, z_exit);

        float2 bounds = hiz_texture.Load(int3(cell, mip)).rg;
        bool tile_empty = bounds.x > bounds.y;
        bool ray_in_front = ray_max_z < bounds.x;
        bool ray_behind = ray_min_z > (bounds.y + gi.surface_thickness);

        if (tile_empty || ray_in_front || ray_behind) {
            alpha = max(alpha_exit, alpha) + min_step;
            mip = min(mip + 1, mip_max);
        } else if (mip > 0) {
            mip -= 1;
        } else if (all(cell == skip_pixel)) {
            alpha = max(alpha_exit, alpha) + min_step;
        } else {
            TraceResult hit;
            hit.radiance = sampleHitRadiance(cell, cascade_index);
            hit.transmittance = 0.0;
            return hit;
        }
    }

    return miss;
}

float4 sampleMergedParentCascade(
    uint2 probe,
    uint2 angular_index,
    float probe_z,
    float3 direction_world,
    CascadePushConstants push
) {
    int2 parent_count = int2(push.probe_count_x >> 1u, push.probe_count_y >> 1u);
    int parent_angular_dim = int(push.angular_dim << 1u);
    uint parent_spacing = push.probe_spacing << 1u;

    // Dual-grid cell-centered coordinate of `probe` inside the parent cascade probe grid.
    float2 parent_coord = (float2(probe) + 0.5) * 0.5 - 0.5;
    int2 base_parent = int2(floor(parent_coord));
    float2 frac = parent_coord - float2(base_parent);

    float4 weighted_sum = float4(0.0, 0.0, 0.0, 0.0);
    float weight_total = 0.0;
    float4 unweighted_sum = float4(0.0, 0.0, 0.0, 0.0);
    float valid_count = 0.0;

    [unroll]
    for (int offset_y = 0; offset_y < 2; ++offset_y) {
        [unroll]
        for (int offset_x = 0; offset_x < 2; ++offset_x) {
            int2 parent_probe = clamp(
                base_parent + int2(offset_x, offset_y),
                int2(0, 0),
                parent_count - 1
            );
            int2 parent_pixel = resolveProbePixel(
                parent_probe,
                parent_spacing,
                (push.cascade_index + 1u) >= 2u
            );
            float3 parent_normal = normal_roughness_texture.Load(int3(parent_pixel, 0)).xyz;
            if (dot(parent_normal, parent_normal) < 1e-4) {
                continue;
            }

            float parent_z = hiz_texture.Load(int3(parent_pixel, 0)).x;
            float bilinear_weight =
                ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
            float depth_weight = depthBilateralWeight(probe_z, parent_z, 0.25, 0.04);
            float sample_weight = bilinear_weight * depth_weight;

            // Average the 2x2 finer octahedral child directions inside this parent probe.
            int2 child_base = parent_probe * parent_angular_dim + int2(angular_index * 2u);
            float4 c00 = source_cascade_texture.Load(int3(child_base + int2(0, 0), 0));
            float4 c10 = source_cascade_texture.Load(int3(child_base + int2(1, 0), 0));
            float4 c01 = source_cascade_texture.Load(int3(child_base + int2(0, 1), 0));
            float4 c11 = source_cascade_texture.Load(int3(child_base + int2(1, 1), 0));
            float4 parent_sample = 0.25 * (c00 + c10 + c01 + c11);

            weighted_sum += parent_sample * sample_weight;
            weight_total += sample_weight;
            unweighted_sum += parent_sample;
            valid_count += 1.0;
        }
    }

    if (weight_total > 1e-4) {
        return weighted_sum / weight_total;
    }
    if (valid_count > 0.0) {
        return unweighted_sum / valid_count;
    }
    return float4(skyRadiance(direction_world), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void traceMergeMain(
    uint3 thread_id : SV_DispatchThreadID,
    uniform CascadePushConstants push
) {
    uint2 texel = thread_id.xy;
    if (texel.x >= gi.atlas_extent.x || texel.y >= gi.atlas_extent.y) {
        return;
    }

    uint2 probe = texel / push.angular_dim;
    uint2 angular_index = texel - probe * push.angular_dim;
    // Atlases round up to coarse cascade multiples for 2x nesting; probes at or beyond one tile
    // past `screen_extent` are never sampled by gather or merges. Write sky before exiting so
    // `.undefined` atlases never carry garbage if the merge footprint widens later.
    // Keep in sync with `isBorderProbeCulled` in `src/vulkan/radiance_cascades.zig`.
    if (probe.x * push.probe_spacing >= gi.screen_extent.x + push.probe_spacing ||
        probe.y * push.probe_spacing >= gi.screen_extent.y + push.probe_spacing)
    {
        target_storage[texel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    int2 probe_pixel = resolveProbePixel(
        int2(probe),
        push.probe_spacing,
        push.cascade_index >= 2u
    );

    float4 normal_roughness = normal_roughness_texture.Load(int3(probe_pixel, 0));
    float3 normal_world = normal_roughness.xyz;
    if (dot(normal_world, normal_world) < 1e-4) {
        // Sky probe: downstream merges skip sky probes via `normal_roughness` check.
        target_storage[texel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float probe_z = hiz_texture.Load(int3(probe_pixel, 0)).x;
    float2 probe_uv = (float2(probe_pixel) + 0.5) / float2(gi.screen_extent);
    float3 probe_view = reconstructViewPosition(probe_uv, probe_z);
    float3 normal_view = normalize(mul(gi.view_matrix, float4(normalize(normal_world), 0.0)).xyz);

    float2 oct_uv = (float2(angular_index) + 0.5) / float(push.angular_dim);
    float3 direction_world = octahedralDecode(oct_uv);
    float3 direction_view = normalize(mul(gi.view_matrix, float4(direction_world, 0.0)).xyz);

    float normal_bias = 0.03 + 0.0015 * abs(probe_z);
    float3 origin_view = probe_view + normal_view * normal_bias;
    float3 start_view = origin_view + direction_view * push.t_start;
    float3 end_view = origin_view + direction_view * push.t_end;

    int2 skip_pixel = (push.cascade_index == 0u) ? probe_pixel : int2(-1, -1);
    TraceResult local = traceSegment(start_view, end_view, skip_pixel, push.cascade_index);

    float3 radiance = local.radiance;
    float transmittance = local.transmittance;
    if (transmittance > 0.0) {
        if (push.is_top_cascade != 0u) {
            radiance += transmittance * skyRadiance(direction_world);
        } else {
            float4 parent = sampleMergedParentCascade(
                probe,
                angular_index,
                probe_z,
                direction_world,
                push
            );
            radiance += transmittance * parent.rgb;
            transmittance *= parent.a;
        }
    }

    target_storage[texel] = float4(radiance, transmittance);
}

float3 gatherCascade0Irradiance(int2 full_pixel, float3 pixel_normal, float pixel_z) {
    float2 probe_coord = (float2(full_pixel) + 0.5) / float(gi.base_probe_spacing) - 0.5;
    int2 base_probe = int2(floor(probe_coord));
    float2 frac = probe_coord - float2(base_probe);
    int2 probe_max = int2(gi.cascade0_probe_count) - 1;

    int2 probe_bases[4];
    float probe_weights[4];
    float valid_flags[4];
    float weight_total = 0.0;
    float valid_total = 0.0;

    [unroll]
    for (int offset_y = 0; offset_y < 2; ++offset_y) {
        [unroll]
        for (int offset_x = 0; offset_x < 2; ++offset_x) {
            int slot = offset_y * 2 + offset_x;
            int2 probe = clamp(base_probe + int2(offset_x, offset_y), int2(0, 0), probe_max);
            probe_bases[slot] = probe * 4;
            probe_weights[slot] = 0.0;
            valid_flags[slot] = 0.0;

            int2 probe_pixel = probeScreenPixel(probe, gi.base_probe_spacing);
            float3 probe_normal = normal_roughness_texture.Load(int3(probe_pixel, 0)).xyz;
            if (dot(probe_normal, probe_normal) < 1e-4) {
                continue;
            }

            float probe_z = hiz_texture.Load(int3(probe_pixel, 0)).x;
            float bilinear_weight =
                ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
            float depth_weight = depthBilateralWeight(pixel_z, probe_z, 0.18, 0.025);
            float normal_dot = max(dot(normalize(probe_normal), pixel_normal), 0.0);
            float normal_weight = normal_dot * normal_dot;
            normal_weight *= normal_weight;
            float weight = bilinear_weight * depth_weight * normal_weight;

            probe_weights[slot] = weight;
            valid_flags[slot] = 1.0;
            weight_total += weight;
            valid_total += 1.0;
        }
    }

    if (valid_total == 0.0) {
        return hemisphereColor(pixel_normal);
    }

    if (weight_total > 1e-4) {
        float inv_weight_total = 1.0 / weight_total;
        [unroll]
        for (int slot = 0; slot < 4; ++slot) {
            probe_weights[slot] *= inv_weight_total;
        }
    } else {
        float inv_valid_total = 1.0 / valid_total;
        [unroll]
        for (int slot = 0; slot < 4; ++slot) {
            probe_weights[slot] = valid_flags[slot] * inv_valid_total;
        }
    }

    // Cosine-weighted hemisphere integration over Cascade 0's 4x4 octahedral directions.
    // Normalizing by the discrete cosine sum guarantees exact white-furnace conservation.
    float3 irradiance_sum = float3(0.0, 0.0, 0.0);
    float cosine_sum = 0.0;
    [unroll]
    for (int ang_y = 0; ang_y < 4; ++ang_y) {
        [unroll]
        for (int ang_x = 0; ang_x < 4; ++ang_x) {
            float2 oct_uv = (float2(float(ang_x), float(ang_y)) + 0.5) * 0.25;
            float3 direction_world = octahedralDecode(oct_uv);
            float cosine_weight = max(dot(pixel_normal, direction_world), 0.0);
            if (cosine_weight <= 0.0) {
                continue;
            }

            float3 probe_radiance = float3(0.0, 0.0, 0.0);
            [unroll]
            for (int slot = 0; slot < 4; ++slot) {
                float probe_weight = probe_weights[slot];
                if (probe_weight > 0.0) {
                    int2 texel = probe_bases[slot] + int2(ang_x, ang_y);
                    probe_radiance +=
                        source_cascade_texture.Load(int3(texel, 0)).rgb * probe_weight;
                }
            }

            irradiance_sum += probe_radiance * cosine_weight;
            cosine_sum += cosine_weight;
        }
    }

    return irradiance_sum / max(cosine_sum, 1e-4);
}

// Half-resolution Cascade 0 gather + world-space temporal reprojection with tight depth and
// world-normal disocclusion gating into `history` storage (`.rgb = accumulated linear irradiance`,
// `.a = linear view-space depth`) plus signed world normal history (`r8g8b8a8_snorm`).
[shader("compute")]
[numthreads(8, 8, 1)]
void gatherTemporalMain(uint3 thread_id : SV_DispatchThreadID) {
    uint2 half_pixel = thread_id.xy;
    if (half_pixel.x >= gi.history_extent.x || half_pixel.y >= gi.history_extent.y) {
        return;
    }

    HalfResSurface surface = resolveHalfResSurface(int2(half_pixel));
    int2 full_pixel = surface.full_pixel;
    float3 pixel_normal = surface.normal;
    if (dot(pixel_normal, pixel_normal) < 1e-4) {
        target_storage[half_pixel] = float4(0.0, 0.0, 0.0, history_sky_sentinel);
        normal_history_storage[half_pixel] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    pixel_normal = normalize(pixel_normal);
    float pixel_z = hiz_texture.Load(int3(full_pixel, 0)).x;

    float3 current_irradiance = gatherCascade0Irradiance(full_pixel, pixel_normal, pixel_z);
    float3 accumulated = current_irradiance;

    if (gi.history_valid != 0u) {
        // Reconstruct this surface pixel's 3D world position and project it into last frame's
        // camera so stationary world surfaces stay locked to their previous irradiance as you pan.
        float2 full_uv = (float2(full_pixel) + 0.5) / float2(gi.screen_extent);
        float3 view_pos = reconstructViewPosition(full_uv, pixel_z);
        float3 world_pos = mul(gi.inverse_view_matrix, float4(view_pos, 1.0)).xyz;
        float4 prev_clip = mul(gi.previous_view_projection, float4(world_pos, 1.0));
        float prev_expected_z = -mul(gi.previous_view_matrix, float4(world_pos, 1.0)).z;

        if (prev_clip.w > 1e-4) {
            float2 prev_uv = (prev_clip.xy / prev_clip.w) * 0.5 + 0.5;
            if (all(prev_uv >= 0.0) && all(prev_uv <= 1.0)) {
                // `resolveHalfResSurface` defaults to `(2 * half_pixel)`, whose full-res center is
                // `2 * half_pixel + 0.5`. Inverting that maps a stationary pixel to exact integer
                // coordinates `(half_pixel)` with zero sub-texel drift or neighbor blur.
                float2 prev_coord = (prev_uv * float2(gi.screen_extent) - 0.5) * 0.5;
                int2 base_coord = int2(floor(prev_coord));
                float2 frac = prev_coord - float2(base_coord);
                int2 max_coord = int2(gi.history_extent) - 1;
                float z_tolerance = max(0.08, 0.015 * abs(prev_expected_z));
                static const float normal_dot_min = 0.70;

                float3 history_sum = float3(0.0, 0.0, 0.0);
                float history_weight_total = 0.0;

                [unroll]
                for (int offset_y = 0; offset_y < 2; ++offset_y) {
                    [unroll]
                    for (int offset_x = 0; offset_x < 2; ++offset_x) {
                        int2 tap_coord = clamp(
                            base_coord + int2(offset_x, offset_y),
                            int2(0, 0),
                            max_coord
                        );
                        float4 tap = history_read_texture.Load(int3(tap_coord, 0));
                        if (tap.a < history_sky_threshold) {
                            continue;
                        }
                        float z_error = abs(tap.a - prev_expected_z);
                        if (z_error > z_tolerance) {
                            continue;
                        }
                        float3 prev_normal_raw =
                            normal_history_read_texture.Load(int3(tap_coord, 0)).xyz;
                        if (dot(prev_normal_raw, prev_normal_raw) < 1e-4) {
                            continue;
                        }
                        float normal_dot = dot(normalize(prev_normal_raw), pixel_normal);
                        if (normal_dot < normal_dot_min) {
                            continue;
                        }
                        float bilinear_weight =
                            ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                            ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
                        float depth_confidence = 1.0 - (z_error / z_tolerance);
                        float normal_confidence =
                            (normal_dot - normal_dot_min) / (1.0 - normal_dot_min);
                        float weight = bilinear_weight * depth_confidence * normal_confidence;
                        history_sum += tap.rgb * weight;
                        history_weight_total += weight;
                    }
                }

                if (history_weight_total > 1e-4) {
                    float3 prev_irradiance = history_sum / history_weight_total;
                    accumulated = lerp(
                        prev_irradiance,
                        current_irradiance,
                        gi.temporal_blend_alpha
                    );
                }
            }
        }
    }

    target_storage[half_pixel] = float4(accumulated, pixel_z);
    normal_history_storage[half_pixel] = float4(pixel_normal, 0.0);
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

// Full-resolution 4-tap bilateral upsample of the temporally accumulated half-resolution
// irradiance buffer, composited onto `hdr_image` via hardware additive blending (or opaque
// replace when `debug_irradiance_only != 0`).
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
    int2 max_half = int2(gi.history_extent) - 1;

    float3 weighted_sum = float3(0.0, 0.0, 0.0);
    float weight_total = 0.0;
    float3 unweighted_sum = float3(0.0, 0.0, 0.0);
    float valid_count = 0.0;

    [unroll]
    for (int offset_y = 0; offset_y < 2; ++offset_y) {
        [unroll]
        for (int offset_x = 0; offset_x < 2; ++offset_x) {
            int2 sample_half = clamp(base_half + int2(offset_x, offset_y), int2(0, 0), max_half);
            float4 sample_history = history_read_texture.Load(int3(sample_half, 0));
            if (sample_history.a < history_sky_threshold) {
                continue;
            }

            float3 sample_normal_raw =
                normal_history_read_texture.Load(int3(sample_half, 0)).xyz;
            float normal_dot = (dot(sample_normal_raw, sample_normal_raw) >= 1e-4)
                ? max(dot(normalize(sample_normal_raw), pixel_normal), 0.0)
                : 0.0;
            float normal_weight = normal_dot * normal_dot;
            normal_weight *= normal_weight;
            float depth_weight = depthBilateralWeight(pixel_z, sample_history.a, 0.12, 0.02);
            float bilinear_weight =
                ((offset_x == 0) ? (1.0 - frac.x) : frac.x) *
                ((offset_y == 0) ? (1.0 - frac.y) : frac.y);
            float weight = bilinear_weight * depth_weight * normal_weight;

            weighted_sum += sample_history.rgb * weight;
            weight_total += weight;
            unweighted_sum += sample_history.rgb;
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
