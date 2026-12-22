//! Screen-plane radiance cascades with 128-bit latitude occlusion masks: screen-space diffuse and
//! glossy specular GI for the top-down ARPG camera. Each
//! frame downsamples radiance and depth to half resolution, traces and merges every cascade
//! top-down through two parity ping-pong atlases, projects Cascade 0 probes onto L2 SH, gathers
//! half-resolution irradiance plus the dominant light, and composites diffuse and specular GI onto
//! `hdr_image` in one fullscreen pass.

const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Mat4 = @import("../math.zig").Mat4;
const Vec3 = @import("../math.zig").Vec3;
const Renderer = @import("../renderer.zig");
const GI3D = Renderer.GI3D;
const GIProbeSpacing = Renderer.GIProbeSpacing;
const Lighting3D = Renderer.Lighting3D;
const View3D = Renderer.View3D;

const Device = @import("device.zig");
const GPUTimestamps = @import("gpu_timestamps.zig").GPUTimestamps;
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const HostBuffer = resources.HostBuffer;
const bufferDescriptorWrite = resources.bufferDescriptorWrite;
const imageDescriptorWrite = resources.imageDescriptorWrite;
const makeColorImageBarrier = resources.makeColorImageBarrier;
const makeImageBarrier = resources.makeImageBarrier;
const readImageInfo = resources.readImageInfo;
const storageImageInfo = resources.storageImageInfo;

const Self = @This();

// TODO(offscreen-gi): Emitters that scroll outside the screen frustum pop out of screen-space GI.
// Revisit once real ARPG levels exist: either render offscreen 3D targets with a ~15% overscan
// margin cropped in `tonemap.slang` (keep all offscreen passes parameterized by explicit
// `extent: vk.Extent2D`, not `swapchain.extent`), or add a texel-snapped top-down 2.5D world
// emissive/height capture around the player.

atlas: CascadeAtlas,
downsampled: DownsampledScene,
downsampled_formats: DownsampledSceneFormat,
packed_radiance_format: PackedRadianceFormat,
downsampled_sampler: vk.Sampler,
half_resolution: HalfResolutionIrradiance,
pipelines: RadianceCascadesPipelines,
uniform_buffers: [frames_in_flight_max]HostBuffer,
active_probe_spacing: GIProbeSpacing,
active_direction_multiplier: u32,
probe_grid_pan: ProbeGridPan = .{},
/// Camera of the previous frame's `half_resolution.irradiance`, which multi-bounce reflects. Null
/// when that image holds no usable irradiance, see `discardIrradianceHistory`.
irradiance_history: ?IrradianceHistory = null,

pub const format: vk.Format = .r16g16b16a16_sfloat;
pub const half_normal_format: vk.Format = .r8g8b8a8_snorm;
pub const mask_format: vk.Format = .r32g32b32a32_uint;
pub const latitude_band_count: u32 = 4;
pub const trace_workgroup_width: u32 = 4;
pub const trace_workgroup_height: u32 = 16;
/// Matches `march_step_count_max` in `radiance_cascades.slang`. Enough for 1 px steps over every
/// interval of an 8 px grid (`GI3D.march_step_pixels_max = 1`); longer intervals stretch their
/// steps to fit.
pub const march_step_count_max: u32 = 1024;
/// Cascade cap (`docs/gi_screen_plane_cascades.md` section 4).
pub const cascade_count_max: u32 = 8;
/// Render heights above this count as high DPI: cascades `N >= 1` take steps twice as long.
pub const high_dpi_height_min: u32 = 1600;
/// L2 spherical-harmonic texels per Cascade 0 probe; matches `probe_sh_texel_count`.
pub const probe_sh_texel_count: u32 = 9;
pub const frames_in_flight_max: u32 = 2;
pub const workgroup_size: u32 = 8;

pub const gbuffer_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};
pub const hiz_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};
pub const hdr_read_stage: vk.PipelineStageFlags2 = .{ .compute_shader = true };

pub const PassInputs = struct {
    hdr_image: *const GPUImage,
    hiz_view: vk.ImageView,
    normal_roughness_view: vk.ImageView,
    albedo_ao_view: vk.ImageView,
    metallic_view: vk.ImageView,
    frame_index: u32,
    view: View3D,
    lighting: Lighting3D,
    gi: GI3D,
    debug_irradiance_only: bool,
    /// Replace irradiance with the merged Cascade 0 latitude mask visualization.
    debug_cascade_mask: bool = false,
    /// Replace `hdr_image` with isolated specular GI contribution for inspection.
    debug_specular_only: bool = false,
    timestamps: *GPUTimestamps,
};

pub const InitError =
    CascadeAtlas.InitError ||
    DownsampledScene.InitError ||
    vk.DeviceWrapper.CreateSamplerError ||
    HalfResolutionIrradiance.InitError ||
    RadianceCascadesPipelines.InitError ||
    HostBuffer.InitError;
pub const SwapchainError =
    CascadeAtlas.InitError ||
    DownsampledScene.InitError ||
    HalfResolutionIrradiance.InitError;
pub const ResizeError =
    CascadeAtlas.InitError ||
    vk.DeviceWrapper.DeviceWaitIdleError ||
    error{ProbeGridTooLarge};

const shader_bytes align(@alignOf(u32)) = @embedFile("radiance_cascades_shader").*;
const push_constant_size_max: u32 = 128;
const fullscreen_triangle_vertex_count: u32 = 3;

// Scalar-layout match for `struct GIUniforms` in `radiance_cascades.slang`.
const GIUniforms = extern struct {
    view_matrix: Mat4,
    inverse_view_matrix: Mat4,
    projection_matrix: Mat4,
    sky_ambient: [3]f32,
    gi_intensity: f32,
    ground_ambient: [3]f32,
    max_bounce_radiance: f32,
    screen_extent: [2]u32,
    half_extent: [2]u32,
    base_probe_spacing: u32,
    is_orthographic: u32,
    debug_irradiance_only: u32,
    longitude_count: u32,
    probe_count: [2]u32,
    occluder_thickness: f32,
    debug_cascade_mask: u32,
    emitter_depth_weight: f32,
    probe_offset: [2]i32,
    downsample_offset: [2]i32,
    downsample_extent: [2]u32,
    specular_enabled: u32,
    debug_specular_only: u32,
    previous_view_projection: Mat4,
    previous_depth_plane: [4]f32,
    multi_bounce_active: u32,
};

// Scalar-layout match for `struct CascadePushConstants` in `radiance_cascades.slang`.
const CascadePushConstants = extern struct {
    cascade_index: u32,
    probe_count_x: u32,
    probe_count_y: u32,
    probe_spacing: u32,
    longitude_count: u32,
    interval_start_pixels: f32,
    interval_end_pixels: f32,
    step_count: u32,
    parent_probe_count_x: u32,
    parent_probe_count_y: u32,
    step_pixels: u32,
    is_top_cascade: u32,
    probe_offset: [2]i32,
    parent_probe_offset: [2]i32,
};

// Scalar-layout match for `struct DownsampleMipPushConstants` in `radiance_cascades.slang`.
const DownsampleMipPushConstants = extern struct {
    target_extent: [2]u32,
};

/// `gatherMain` writes `half_irradiance`, `half_normal`, `half_specular_light`, and
/// `half_specular_dir` in one dispatch (4 storage images, within Vulkan 1.4's guaranteed minimum).
const gather_storage_image_count: u32 = 4;

/// Pins the probe grids to the world under camera pans. Screen-anchored probes start their rays
/// from a different surface point every frame the camera moves, so all bounce light shimmers
/// while panning. This tracks how far the ground under the screen centre moved on screen and
/// slides every grid by that many whole pixels, so probes ride along with the scene. With the
/// top-down ARPG camera the ground motion is nearly uniform across the screen; perspective makes
/// the pin exact only near the centre.
const ProbeGridPan = struct {
    previous_view_projection: Mat4 = Mat4.identity,
    has_previous: bool = false,
    /// Accumulated screen motion of the scene in pixels, wrapped to `[0, wrap_pixels)`.
    accumulated_pixels: [2]f32 = .{ 0.0, 0.0 },

    /// A multiple of every cascade's probe spacing (at most `16 << 7`), so wrapping keeps every
    /// grid offset unchanged.
    const wrap_pixels: f32 = 4096.0;
    /// Pin distance along the view ray when it does not hit the ground plane ahead.
    const fallback_distance_meters: f32 = 10.0;

    comptime {
        const spacing_max = @as(u32, 16) << (cascade_count_max - 1);
        assert(@as(u32, @intFromFloat(wrap_pixels)) % spacing_max == 0);
    }

    fn update(self: *ProbeGridPan, view: *const View3D, screen_extent: vk.Extent2D) void {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        const pin = pinPoint(view);
        const current = projectToPixels(&view.view_projection, pin, screen_extent);
        if (self.has_previous) {
            const previous =
                projectToPixels(&self.previous_view_projection, pin, screen_extent);
            if (current) |current_pixels| {
                if (previous) |previous_pixels| {
                    for (0..2) |axis| {
                        const moved = current_pixels[axis] - previous_pixels[axis];
                        // A camera cut can move the pin arbitrarily far; any offset is valid.
                        if (std.math.isFinite(moved)) {
                            self.accumulated_pixels[axis] =
                                @mod(self.accumulated_pixels[axis] + moved, wrap_pixels);
                        }
                    }
                }
            }
        }
        self.previous_view_projection = view.view_projection;
        self.has_previous = true;
        assert(self.accumulated_pixels[0] >= 0.0);
        assert(self.accumulated_pixels[0] < wrap_pixels);
        assert(self.accumulated_pixels[1] >= 0.0);
        assert(self.accumulated_pixels[1] < wrap_pixels);
    }

    /// Grid offset in `[0, probe_spacing)` per axis for a cascade's power-of-two spacing.
    fn offsetPixels(self: *const ProbeGridPan, probe_spacing: u32) [2]i32 {
        assert(std.math.isPowerOfTwo(probe_spacing));
        assert(probe_spacing <= @as(u32, @intFromFloat(wrap_pixels)));
        var result: [2]i32 = undefined;
        for (0..2) |axis| {
            const whole: u32 = @intFromFloat(@floor(self.accumulated_pixels[axis]));
            result[axis] = @intCast(whole & (probe_spacing - 1));
        }
        assert(result[0] >= 0);
        assert(result[0] < probe_spacing);
        assert(result[1] >= 0);
        assert(result[1] < probe_spacing);
        return result;
    }

    /// Shift of the downsampled images in `[0, coarsest_texel_pixels)` per axis so mip 0..1
    /// blocks ride along with the scene like the probe grids.
    fn downsampleOffsetPixels(self: *const ProbeGridPan) [2]i32 {
        const texel_pixels = DownsampledScene.coarsest_texel_pixels;
        assert(std.math.isPowerOfTwo(texel_pixels));
        var result: [2]i32 = undefined;
        for (0..2) |axis| {
            const whole: u32 = @intFromFloat(@floor(self.accumulated_pixels[axis]));
            result[axis] = @intCast((texel_pixels - (whole & (texel_pixels - 1))) &
                (texel_pixels - 1));
        }
        assert(result[0] >= 0);
        assert(result[0] < texel_pixels);
        assert(result[1] >= 0);
        assert(result[1] < texel_pixels);
        return result;
    }

    /// The ground point (`y = 0`) under the screen centre, or a point a fixed distance along the
    /// view ray when the camera looks above the horizon or sits below the ground.
    fn pinPoint(view: *const View3D) Vec3 {
        assert(view.clip_far > view.clip_near);
        const columns = view.view_matrix.columns;
        // Row 2 of a rigid view matrix is the camera's world-space backward axis.
        const forward = Vec3.init(-columns[0][2], -columns[1][2], -columns[2][2]);
        var distance = fallback_distance_meters;
        if (forward.y < -0.05 and view.camera_position.y > 0.0) {
            distance = -view.camera_position.y / forward.y;
        }
        distance = std.math.clamp(distance, view.clip_near, view.clip_far);
        const pin = view.camera_position.add(forward.scale(distance));
        assert(std.math.isFinite(pin.x));
        return pin;
    }

    fn projectToPixels(view_projection: *const Mat4, point: Vec3, extent: vk.Extent2D) ?[2]f32 {
        assert(extent.width > 0);
        assert(extent.height > 0);
        const clip = view_projection.mulVec4(.{ point.x, point.y, point.z, 1.0 });
        if (!(clip[3] > 1e-4)) return null;
        const width: f32 = @floatFromInt(extent.width);
        const height: f32 = @floatFromInt(extent.height);
        // Same NDC-to-pixel mapping as `reconstructViewPosition` in the shader.
        return .{
            (clip[0] / clip[3] * 0.5 + 0.5) * width,
            (clip[1] / clip[3] * 0.5 + 0.5) * height,
        };
    }
};

/// The camera that rendered a frame's half-resolution irradiance, kept to find each surface's
/// previous irradiance after the camera moved.
const IrradianceHistory = struct {
    view_matrix: Mat4,
    view_projection: Mat4,

    /// Plane whose dot product with a homogeneous world position is its linear view depth, for
    /// perspective and orthographic cameras alike.
    fn depthPlane(self: *const IrradianceHistory) [4]f32 {
        const columns = self.view_matrix.columns;
        // The camera looks along its negative Z axis, so depth is minus row 2.
        const plane: [4]f32 = .{ -columns[0][2], -columns[1][2], -columns[2][2], -columns[3][2] };
        for (plane) |component| assert(std.math.isFinite(component));
        return plane;
    }
};

/// The two `GI3D` settings that size the cascade atlases: they are checked, allocated, refused
/// and reported together.
const CascadeGrid = struct {
    probe_spacing: GIProbeSpacing,
    direction_multiplier: u32,

    fn fromSettings(gi: *const GI3D) CascadeGrid {
        return .{
            .probe_spacing = gi.probe_spacing,
            .direction_multiplier = gi.direction_multiplier,
        };
    }

    fn isValid(self: CascadeGrid) bool {
        if (self.direction_multiplier == 0) return false;
        return std.math.isPowerOfTwo(self.direction_multiplier) and
            self.direction_multiplier <= GI3D.direction_multiplier_max;
    }
};

/// Probe grids of every cascade. Cascade `N` has probe spacing `s0 << N`, `direction_multiplier`
/// times that many longitudes, and `ceil(extent / spacing) + 1` probes per axis (the extra one
/// covers the edge a grid slides in from, see `ProbeGridPan`), independent of the other cascades.
/// Cascades ping-pong between two parity atlases (even cascades in slot 0, odd cascades in slot 1)
/// sized to each parity's bounding box, keeping Cascade 0 in slot 0 for SH projection.
const CascadeLayout = struct {
    screen_extent: vk.Extent2D,
    base_probe_spacing: u32,
    direction_multiplier: u32,

    fn compute(screen_extent: vk.Extent2D, grid: CascadeGrid) CascadeLayout {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        assert(grid.isValid());
        assert(fits(screen_extent, grid));
        const spacing = grid.probe_spacing.resolvePixels();
        assert(spacing == 4 or spacing == 8 or spacing == 16);
        return .{
            .screen_extent = screen_extent,
            .base_probe_spacing = spacing,
            .direction_multiplier = grid.direction_multiplier,
        };
    }

    /// Whether every image of the layout for `screen_extent` stays within
    /// `GPUImage.dimension_max`: the SH image is the widest (9 texels per Cascade 0 probe, so a
    /// 4 px grid overflows from a 7280 px wide render), and coarse cascades are a little over
    /// `height * direction_multiplier` tall (with 4 px probes, 4x directions fit renders up to
    /// 3584 px tall and 8x up to 1536 px; coarser probes fit less).
    fn fits(screen_extent: vk.Extent2D, grid: CascadeGrid) bool {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        assert(grid.isValid());
        const layout: CascadeLayout = .{
            .screen_extent = screen_extent,
            .base_probe_spacing = grid.probe_spacing.resolvePixels(),
            .direction_multiplier = grid.direction_multiplier,
        };
        const irradiance_extent = layout.probeIrradianceExtent();
        if (irradiance_extent.width > GPUImage.dimension_max) return false;
        if (irradiance_extent.height > GPUImage.dimension_max) return false;
        for ([_]u1{ 0, 1 }) |parity| {
            // Radiance atlases are 4x wider than mask atlases and as tall.
            const radiance_extent = layout.atlasRadianceExtent(parity);
            if (radiance_extent.width > GPUImage.dimension_max) return false;
            if (radiance_extent.height > GPUImage.dimension_max) return false;
        }
        return true;
    }

    /// `requested`, or the closest grid that fits `screen_extent`: the most directions first,
    /// then the finest coarser spacing. Only window resizes use it: they are not requests and
    /// cannot be refused. The 16 px grid with 1x directions fits renders up to twice an 8K
    /// window; the 8 px one up to 14552 px wide.
    fn gridForResize(screen_extent: vk.Extent2D, requested: CascadeGrid) CascadeGrid {
        assert(requested.isValid());
        const requested_pixels = requested.probe_spacing.resolvePixels();
        const spacings = [_]GIProbeSpacing{ requested.probe_spacing, .medium_8px, .coarse_16px };
        // Bounded: the multiplier halves from at most `GI3D.direction_multiplier_max` to 1.
        var multiplier = requested.direction_multiplier;
        while (true) {
            for (spacings) |spacing| {
                if (spacing.resolvePixels() < requested_pixels) continue;
                const candidate: CascadeGrid = .{
                    .probe_spacing = spacing,
                    .direction_multiplier = multiplier,
                };
                if (fits(screen_extent, candidate)) return candidate;
            }
            if (multiplier == 1) break;
            multiplier = @divExact(multiplier, 2);
        }
        const fallback: CascadeGrid = .{ .probe_spacing = .coarse_16px, .direction_multiplier = 1 };
        assert(fits(screen_extent, fallback));
        return fallback;
    }

    fn probeSpacing(self: CascadeLayout, cascade_index: u32) u32 {
        assert(cascade_index < cascade_count_max);
        return self.base_probe_spacing << @as(u5, @intCast(cascade_index));
    }

    fn longitudeCount(self: CascadeLayout, cascade_index: u32) u32 {
        return self.probeSpacing(cascade_index) * self.direction_multiplier;
    }

    fn probeCount(self: CascadeLayout, cascade_index: u32) vk.Extent2D {
        const spacing = self.probeSpacing(cascade_index);
        return .{
            .width = @divCeil(self.screen_extent.width, spacing) + 1,
            .height = @divCeil(self.screen_extent.height, spacing) + 1,
        };
    }

    fn maskExtent(self: CascadeLayout, cascade_index: u32) vk.Extent2D {
        const probe_count = self.probeCount(cascade_index);
        return .{
            .width = probe_count.width,
            .height = probe_count.height * self.longitudeCount(cascade_index),
        };
    }

    fn radianceExtent(self: CascadeLayout, cascade_index: u32) vk.Extent2D {
        const mask_extent = self.maskExtent(cascade_index);
        return .{
            .width = mask_extent.width * latitude_band_count,
            .height = mask_extent.height,
        };
    }

    fn probeIrradianceExtent(self: CascadeLayout) vk.Extent2D {
        const probe_count = self.probeCount(0);
        return .{
            .width = probe_count.width * probe_sh_texel_count,
            .height = probe_count.height,
        };
    }

    fn atlasMaskExtent(self: CascadeLayout, parity: u1) vk.Extent2D {
        var result: vk.Extent2D = .{ .width = 0, .height = 0 };
        var cascade_index: u32 = parity;
        while (cascade_index < cascade_count_max) : (cascade_index += 2) {
            const extent = self.maskExtent(cascade_index);
            result.width = @max(result.width, extent.width);
            result.height = @max(result.height, extent.height);
        }
        assert(result.width > 0);
        assert(result.height > 0);
        return result;
    }

    fn atlasRadianceExtent(self: CascadeLayout, parity: u1) vk.Extent2D {
        const mask_extent = self.atlasMaskExtent(parity);
        return .{
            .width = mask_extent.width * latitude_band_count,
            .height = mask_extent.height,
        };
    }

    fn matchesAllocation(self: CascadeLayout, other: CascadeLayout) bool {
        if (self.base_probe_spacing != other.base_probe_spacing) return false;
        if (self.direction_multiplier != other.direction_multiplier) return false;
        const irradiance_extent = self.probeIrradianceExtent();
        const other_irradiance_extent = other.probeIrradianceExtent();
        if (irradiance_extent.width != other_irradiance_extent.width) return false;
        if (irradiance_extent.height != other_irradiance_extent.height) return false;
        for ([_]u1{ 0, 1 }) |parity| {
            const extent = self.atlasMaskExtent(parity);
            const other_extent = other.atlasMaskExtent(parity);
            if (extent.width != other_extent.width) return false;
            if (extent.height != other_extent.height) return false;
        }
        return true;
    }

    /// Cascade 0 interval length in pixels: `cascade_zero_distance_scale * s0`.
    fn intervalZeroPixels(self: CascadeLayout, cascade_zero_distance_scale: f32) f32 {
        assert(cascade_zero_distance_scale > 0.0);
        return cascade_zero_distance_scale * @as(f32, @floatFromInt(self.base_probe_spacing));
    }

    /// The fewest cascades whose combined reach `L0 * (2^C - 1)` covers two thirds of the screen
    /// diagonal, capped at `cascade_count_max`. Light from farther away is negligible
    /// under 1/r^2, and the top cascades would otherwise start almost every ray off-screen.
    /// Asking for 70% added a whole cascade at 720p and 1440p for the last 2% of reach.
    fn cascadeCount(self: CascadeLayout, cascade_zero_distance_scale: f32) u32 {
        const width: f32 = @floatFromInt(self.screen_extent.width);
        const height: f32 = @floatFromInt(self.screen_extent.height);
        const reach_target_pixels = (2.0 / 3.0) * @sqrt(width * width + height * height);
        const interval_zero = self.intervalZeroPixels(cascade_zero_distance_scale);
        var count: u32 = 1;
        while (count < cascade_count_max) : (count += 1) {
            const reach_steps: f32 = @floatFromInt((@as(u32, 1) << @as(u5, @intCast(count))) - 1);
            if (interval_zero * reach_steps >= reach_target_pixels) break;
        }
        assert(count >= 1);
        assert(count <= cascade_count_max);
        return count;
    }
};

/// Cascade storage, ping-ponged by cascade parity: `r16g16b16a16_sfloat` band radiance (4 texels
/// per probe and longitude) and `r32g32b32a32_uint` 128-bit latitude occlusion masks. A cascade
/// is written as storage while its parent (the other parity) is read; Cascade 0 always lands in
/// slot 0 for SH projection.
/// `probe_irradiance` holds each Cascade 0 probe's L2 SH radiance for the gather.
const CascadeAtlas = struct {
    radiance: [2]GPUImage = .{ .{}, .{} },
    mask: [2]GPUImage = .{ .{}, .{} },
    probe_irradiance: GPUImage = .{},
    layout: CascadeLayout = undefined,

    const InitError = GPUImage.InitError;

    fn init(device: *const Device, layout: CascadeLayout) CascadeAtlas.InitError!CascadeAtlas {
        assert(device.surface != .null);
        assert(layout.base_probe_spacing > 0);

        var radiance_even =
            try createStorageSampledImage(device, layout.atlasRadianceExtent(0), format);
        errdefer radiance_even.deinit(device);

        var radiance_odd =
            try createStorageSampledImage(device, layout.atlasRadianceExtent(1), format);
        errdefer radiance_odd.deinit(device);

        var mask_even =
            try createStorageSampledImage(device, layout.atlasMaskExtent(0), mask_format);
        errdefer mask_even.deinit(device);

        var mask_odd =
            try createStorageSampledImage(device, layout.atlasMaskExtent(1), mask_format);
        errdefer mask_odd.deinit(device);

        const probe_irradiance =
            try createStorageSampledImage(device, layout.probeIrradianceExtent(), format);
        return .{
            .radiance = .{ radiance_even, radiance_odd },
            .mask = .{ mask_even, mask_odd },
            .probe_irradiance = probe_irradiance,
            .layout = layout,
        };
    }

    fn deinit(self: *CascadeAtlas, device: *const Device) void {
        assert(self.radiance[0].image != .null);
        assert(self.mask[1].image != .null);

        self.probe_irradiance.deinit(device);
        self.mask[1].deinit(device);
        self.mask[0].deinit(device);
        self.radiance[1].deinit(device);
        self.radiance[0].deinit(device);
        self.* = .{};

        assert(self.radiance[0].image == .null);
        assert(self.mask[1].image == .null);
    }

    fn logSummary(self: *const CascadeAtlas) void {
        self.radiance[0].logSummary("GI even-cascade radiance atlas");
        self.radiance[1].logSummary("GI odd-cascade radiance atlas");
        self.mask[0].logSummary("GI even-cascade occlusion mask atlas");
        self.mask[1].logSummary("GI odd-cascade occlusion mask atlas");
        self.probe_irradiance.logSummary("GI Cascade 0 probe SH irradiance");
    }
};

/// Half-resolution (mip 0, 2x2) and quarter-resolution (mip 1, 4x4) radiance (sanitized
/// `hdr_image`) plus weighted inverse depth `(sum w/z, sum w)` in `DownsampledSceneFormat`,
/// rebuilt every frame before cascade marching. Mip 1 reduces moving-light step aliasing on
/// Cascades 1+ with ~1% brightness delta; coarser mips (8x8+) were rejected because dim border
/// texels occlude bright emitter cores and lose 9-40% GI energy.
/// Writing separate images keeps `.storage` off `hdr_image`.
const DownsampledScene = struct {
    radiance: GPUImage = .{},
    depth: GPUImage = .{},
    radiance_mip_views: [mip_count]vk.ImageView = @splat(.null),
    depth_mip_views: [mip_count]vk.ImageView = @splat(.null),

    /// Full-resolution pixels per mip-0 texel along each axis.
    const texel_pixels: u32 = 2;
    /// Prefilter mip levels: mip 0 (2x2 half-res) and mip 1 (4x4 quarter-res).
    const mip_count: u32 = 2;
    const coarsest_texel_pixels: u32 = texel_pixels << (mip_count - 1);

    const InitError = GPUImage.InitError || vk.DeviceWrapper.CreateImageViewError;

    /// Half resolution padded by one coarsest mip texel and rounded up to a multiple of
    /// `2^(mip_count - 1)` so every mip reduction divides evenly by 2 without UV drift.
    fn extentForScreen(screen_extent: vk.Extent2D) vk.Extent2D {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        const pad_half_texels: u32 = @as(u32, 1) << (mip_count - 1);
        const half_width = @divCeil(screen_extent.width, texel_pixels) + pad_half_texels;
        const half_height = @divCeil(screen_extent.height, texel_pixels) + pad_half_texels;
        const result: vk.Extent2D = .{
            .width = @divCeil(half_width, pad_half_texels) * pad_half_texels,
            .height = @divCeil(half_height, pad_half_texels) * pad_half_texels,
        };
        assert(result.width % pad_half_texels == 0);
        assert(result.height % pad_half_texels == 0);
        assert(result.width * texel_pixels >= screen_extent.width + coarsest_texel_pixels);
        assert(result.height * texel_pixels >= screen_extent.height + coarsest_texel_pixels);
        return result;
    }

    fn mipExtent(self: *const DownsampledScene, mip_index: u32) vk.Extent2D {
        assert(mip_index < mip_count);
        const shift: u5 = @intCast(mip_index);
        return .{
            .width = self.radiance.width >> shift,
            .height = self.radiance.height >> shift,
        };
    }

    fn init(
        device: *const Device,
        screen_extent: vk.Extent2D,
        radiance_format: vk.Format,
        depth_format: vk.Format,
    ) DownsampledScene.InitError!DownsampledScene {
        assert(device.surface != .null);
        assert(radiance_format != .undefined);
        assert(depth_format != .undefined);
        const extent = extentForScreen(screen_extent);

        var radiance = try GPUImage.init(device, .{
            .width = extent.width,
            .height = extent.height,
            .mip_levels = mip_count,
            .format = radiance_format,
            .usage = .{ .storage = true, .sampled = true },
            .aspect_mask = .{ .color = true },
        });
        errdefer radiance.deinit(device);

        var depth = try GPUImage.init(device, .{
            .width = extent.width,
            .height = extent.height,
            .mip_levels = mip_count,
            .format = depth_format,
            .usage = .{ .storage = true, .sampled = true },
            .aspect_mask = .{ .color = true },
        });
        errdefer depth.deinit(device);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        var radiance_mip_views: [mip_count]vk.ImageView = @splat(.null);
        var depth_mip_views: [mip_count]vk.ImageView = @splat(.null);
        errdefer {
            var view_index: u32 = mip_count;
            while (view_index > 0) {
                view_index -= 1;
                const slot = @as(usize, view_index);
                if (depth_mip_views[slot] != .null) {
                    vk_device.destroyImageView(logical_device, depth_mip_views[slot], null);
                }
                if (radiance_mip_views[slot] != .null) {
                    vk_device.destroyImageView(logical_device, radiance_mip_views[slot], null);
                }
            }
        }
        var mip_index: u32 = 0;
        while (mip_index < mip_count) : (mip_index += 1) {
            const slot = @as(usize, mip_index);
            radiance_mip_views[slot] = try createMipView(
                vk_device,
                logical_device,
                radiance.image,
                radiance_format,
                mip_index,
            );
            depth_mip_views[slot] = try createMipView(
                vk_device,
                logical_device,
                depth.image,
                depth_format,
                mip_index,
            );
        }
        return .{
            .radiance = radiance,
            .depth = depth,
            .radiance_mip_views = radiance_mip_views,
            .depth_mip_views = depth_mip_views,
        };
    }

    fn createMipView(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        image: vk.Image,
        image_format: vk.Format,
        mip_index: u32,
    ) vk.DeviceWrapper.CreateImageViewError!vk.ImageView {
        assert(image != .null);
        assert(mip_index < mip_count);
        return vk_device.createImageView(logical_device, &.{
            .image = image,
            .view_type = .@"2d",
            .format = image_format,
            .components = .{ .r = .identity, .g = .identity, .b = .identity, .a = .identity },
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .base_mip_level = mip_index,
                .level_count = 1,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        }, null);
    }

    fn deinit(self: *DownsampledScene, device: *const Device) void {
        assert(self.radiance.image != .null);
        assert(self.depth.image != .null);
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        var mip_index: u32 = mip_count;
        while (mip_index > 0) {
            mip_index -= 1;
            const slot = @as(usize, mip_index);
            vk_device.destroyImageView(logical_device, self.depth_mip_views[slot], null);
            vk_device.destroyImageView(logical_device, self.radiance_mip_views[slot], null);
        }
        self.depth.deinit(device);
        self.radiance.deinit(device);
        self.* = .{};
        assert(self.radiance.image == .null);
    }

    fn logSummary(self: *const DownsampledScene) void {
        self.radiance.logSummary("GI downsampled radiance");
        self.depth.logSummary("GI downsampled depth");
    }
};

/// Half-resolution gather outputs: diffuse irradiance + depth (`rgba16f`), signed world normals
/// (`rgba8_snorm`), dominant directional bounce irradiance (`b10g11r11_ufloat_pack32` where
/// supported, else `rgba16f`), and dominant incoming light vector (`light_dir * directionality`,
/// `rgba8_snorm`). Rewritten every frame; multi-bounce reflects the previous frame's irradiance
/// before the gather replaces it.
const HalfResolutionIrradiance = struct {
    irradiance: GPUImage = .{},
    normal: GPUImage = .{},
    specular_light: GPUImage = .{},
    specular_dir: GPUImage = .{},
    extent: vk.Extent2D = .{ .width = 0, .height = 0 },

    const InitError = GPUImage.InitError;

    fn extentForScreen(screen_extent: vk.Extent2D) vk.Extent2D {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        return .{
            .width = @divCeil(screen_extent.width, 2),
            .height = @divCeil(screen_extent.height, 2),
        };
    }

    fn init(
        device: *const Device,
        screen_extent: vk.Extent2D,
        specular_radiance_format: vk.Format,
    ) HalfResolutionIrradiance.InitError!HalfResolutionIrradiance {
        assert(device.surface != .null);
        assert(specular_radiance_format != .undefined);
        const extent = extentForScreen(screen_extent);

        var irradiance = try createStorageSampledImage(device, extent, format);
        errdefer irradiance.deinit(device);

        var normal = try createStorageSampledImage(device, extent, half_normal_format);
        errdefer normal.deinit(device);

        var specular_light =
            try createStorageSampledImage(device, extent, specular_radiance_format);
        errdefer specular_light.deinit(device);

        const specular_dir = try createStorageSampledImage(device, extent, half_normal_format);
        return .{
            .irradiance = irradiance,
            .normal = normal,
            .specular_light = specular_light,
            .specular_dir = specular_dir,
            .extent = extent,
        };
    }

    fn deinit(self: *HalfResolutionIrradiance, device: *const Device) void {
        assert(self.irradiance.image != .null);
        assert(self.normal.image != .null);
        assert(self.specular_light.image != .null);
        assert(self.specular_dir.image != .null);

        self.specular_dir.deinit(device);
        self.specular_light.deinit(device);
        self.normal.deinit(device);
        self.irradiance.deinit(device);
        self.* = .{};

        assert(self.irradiance.image == .null);
        assert(self.normal.image == .null);
        assert(self.specular_light.image == .null);
        assert(self.specular_dir.image == .null);
    }

    fn logSummary(self: *const HalfResolutionIrradiance) void {
        self.irradiance.logSummary("GI half-resolution irradiance");
        self.normal.logSummary("GI half-resolution normals");
        self.specular_light.logSummary("GI half-resolution dominant specular light");
        self.specular_dir.logSummary("GI half-resolution dominant specular direction");
    }
};

fn createStorageSampledImage(
    device: *const Device,
    extent: vk.Extent2D,
    image_format: vk.Format,
) GPUImage.InitError!GPUImage {
    assert(image_format != .undefined);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = image_format,
        .usage = .{ .storage = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}

/// Storage format for non-negative RGB-only GI images (`downsampled.radiance` and
/// `half_resolution.specular_light`). Uses `b10g11r11_ufloat_pack32` (4 bytes/texel) wherever
/// the device supports storage writes + linear filtering, halving VRAM and memory bandwidth
/// compared to `r16g16b16a16_sfloat`.
const PackedRadianceFormat = struct {
    format: vk.Format,
    gather_light_binding: u32,
    gather_entry_point: [*:0]const u8,

    fn select(device: *const Device) PackedRadianceFormat {
        assert(device.surface != .null);
        const features = device.vk_instance.getPhysicalDeviceFormatProperties(
            device.selected_device.handle,
            .b10g11r11_ufloat_pack32,
        ).optimal_tiling_features;
        if (features.storage_image and features.sampled_image_filter_linear) {
            return .{
                .format = .b10g11r11_ufloat_pack32,
                .gather_light_binding = 23,
                .gather_entry_point = "gatherMain",
            };
        }
        std.log.info(
            "GI packed radiance: b10g11r11_ufloat_pack32 storage unsupported; using rgba16f",
            .{},
        );
        return .{
            .format = format,
            .gather_light_binding = 24,
            .gather_entry_point = "gatherWideMain",
        };
    }
};

/// Storage formats for the half-resolution scene radiance and inverse depth images marched by
/// Cascades 1+. Uses `b10g11r11_ufloat_pack32` + `r16g16_sfloat` when both support storage writes
/// and linear filtering, else falls back to `r16g16b16a16_sfloat` for both.
const DownsampledSceneFormat = struct {
    radiance_format: vk.Format,
    depth_format: vk.Format,
    radiance_storage_binding: u32,
    depth_storage_binding: u32,
    entry_point: [*:0]const u8,
    mip_entry_point: [*:0]const u8,

    fn select(device: *const Device, packed_radiance: PackedRadianceFormat) DownsampledSceneFormat {
        assert(device.surface != .null);
        const depth_features = device.vk_instance.getPhysicalDeviceFormatProperties(
            device.selected_device.handle,
            .r16g16_sfloat,
        ).optimal_tiling_features;
        if (packed_radiance.format == .b10g11r11_ufloat_pack32 and
            depth_features.storage_image and
            depth_features.sampled_image_filter_linear)
        {
            return .{
                .radiance_format = .b10g11r11_ufloat_pack32,
                .depth_format = .r16g16_sfloat,
                .radiance_storage_binding = 23,
                .depth_storage_binding = 15,
                .entry_point = "downsampleSceneMain",
                .mip_entry_point = "downsampleMipMain",
            };
        }
        std.log.info(
            "GI downsampled scene: narrow storage unsupported; using rgba16f",
            .{},
        );
        return .{
            .radiance_format = format,
            .depth_format = format,
            .radiance_storage_binding = 6,
            .depth_storage_binding = 18,
            .entry_point = "downsampleSceneWideMain",
            .mip_entry_point = "downsampleMipWideMain",
        };
    }
};

/// Descriptor set layout plus pipeline layout of one compute stage.
const ComputeLayout = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    pipeline_layout: vk.PipelineLayout = .null,

    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        bindings: []const vk.DescriptorSetLayoutBinding,
        push_constant_size: u32,
    ) RadianceCascadesPipelines.InitError!ComputeLayout {
        assert(bindings.len > 0);
        assert(push_constant_size <= push_constant_size_max);
        const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .flags = .{ .push_descriptor = true },
            .binding_count = @intCast(bindings.len),
            .p_bindings = bindings.ptr,
        }, null);
        errdefer vk_device.destroyDescriptorSetLayout(logical_device, descriptor_set_layout, null);
        assert(descriptor_set_layout != .null);

        const set_layouts = [_]vk.DescriptorSetLayout{descriptor_set_layout};
        const push_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = push_constant_size,
        }};
        const pipeline_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = if (push_constant_size > 0) push_ranges.len else 0,
            .p_push_constant_ranges = if (push_constant_size > 0) &push_ranges else null,
        }, null);
        assert(pipeline_layout != .null);
        return .{
            .descriptor_set_layout = descriptor_set_layout,
            .pipeline_layout = pipeline_layout,
        };
    }

    fn deinit(self: *ComputeLayout, vk_device: vk.DeviceWrapper, logical_device: vk.Device) void {
        assert(self.pipeline_layout != .null);
        assert(self.descriptor_set_layout != .null);
        vk_device.destroyPipelineLayout(logical_device, self.pipeline_layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};
    }
};

/// Compute pipelines for the cascade and half-resolution gather stages plus two fullscreen
/// graphics pipelines (`upsample_additive`/`upsample_replace`) for the diffuse + specular GI
/// composite, built from one shader module so `hdr_image` stays attachment-only and
/// keeps lossless framebuffer compression.
const RadianceCascadesPipelines = struct {
    downsample_layout: ComputeLayout = .{},
    downsample: vk.Pipeline = .null,
    downsample_mip_layout: ComputeLayout = .{},
    downsample_mip: vk.Pipeline = .null,
    trace_layout: ComputeLayout = .{},
    trace_full_resolution: vk.Pipeline = .null,
    trace_zero_growing: vk.Pipeline = .null,
    trace_half_resolution: vk.Pipeline = .null,
    project_layout: ComputeLayout = .{},
    project: vk.Pipeline = .null,
    gather_layout: ComputeLayout = .{},
    gather: vk.Pipeline = .null,
    upsample_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    upsample_layout: vk.PipelineLayout = .null,
    upsample_additive: vk.Pipeline = .null,
    upsample_replace: vk.Pipeline = .null,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateComputePipelinesError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        device: *const Device,
        hdr_format: vk.Format,
        downsampled_formats: DownsampledSceneFormat,
        packed_radiance: PackedRadianceFormat,
    ) RadianceCascadesPipelines.InitError!RadianceCascadesPipelines {
        assert(device.surface != .null);
        assert(hdr_format != .undefined);
        assert(downsampled_formats.depth_format != .undefined);
        assert(packed_radiance.format != .undefined);
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = shader_bytes.len,
            .p_code = @ptrCast(@alignCast(&shader_bytes)),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);
        assert(shader_module != .null);

        const compute: vk.ShaderStageFlags = .{ .compute = true };
        var downsample_layout = try ComputeLayout.init(vk_device, logical_device, &.{
            stageBinding(0, .uniform_buffer, compute),
            stageBinding(1, .sampled_image, compute),
            stageBinding(4, .sampled_image, compute),
            stageBinding(3, .sampled_image, compute),
            stageBinding(7, .sampled_image, compute),
            stageBinding(19, .sampled_image, compute),
            stageBinding(downsampled_formats.radiance_storage_binding, .storage_image, compute),
            stageBinding(downsampled_formats.depth_storage_binding, .storage_image, compute),
        }, 0);
        errdefer downsample_layout.deinit(vk_device, logical_device);

        var downsample_mip_layout = try ComputeLayout.init(vk_device, logical_device, &.{
            stageBinding(10, .sampled_image, compute),
            stageBinding(14, .sampled_image, compute),
            stageBinding(downsampled_formats.radiance_storage_binding, .storage_image, compute),
            stageBinding(downsampled_formats.depth_storage_binding, .storage_image, compute),
        }, @sizeOf(DownsampleMipPushConstants));
        errdefer downsample_mip_layout.deinit(vk_device, logical_device);

        var trace_layout = try ComputeLayout.init(vk_device, logical_device, &.{
            stageBinding(0, .uniform_buffer, compute),
            stageBinding(1, .sampled_image, compute),
            stageBinding(4, .sampled_image, compute),
            stageBinding(5, .sampled_image, compute),
            stageBinding(6, .storage_image, compute),
            stageBinding(10, .sampled_image, compute),
            stageBinding(11, .sampler, compute),
            stageBinding(12, .sampled_image, compute),
            stageBinding(13, .storage_image, compute),
            stageBinding(14, .sampled_image, compute),
            stageBinding(19, .sampled_image, compute),
        }, @sizeOf(CascadePushConstants));
        errdefer trace_layout.deinit(vk_device, logical_device);

        var project_layout = try ComputeLayout.init(vk_device, logical_device, &.{
            stageBinding(0, .uniform_buffer, compute),
            stageBinding(1, .sampled_image, compute),
            stageBinding(2, .sampled_image, compute),
            stageBinding(5, .sampled_image, compute),
            stageBinding(12, .sampled_image, compute),
            stageBinding(16, .storage_image, compute),
        }, 0);
        errdefer project_layout.deinit(vk_device, logical_device);

        var gather_layout = try ComputeLayout.init(vk_device, logical_device, &.{
            stageBinding(0, .uniform_buffer, compute),
            stageBinding(1, .sampled_image, compute),
            stageBinding(2, .sampled_image, compute),
            stageBinding(6, .storage_image, compute),
            stageBinding(9, .storage_image, compute),
            stageBinding(17, .sampled_image, compute),
            stageBinding(22, .storage_image, compute),
            stageBinding(packed_radiance.gather_light_binding, .storage_image, compute),
        }, 0);
        errdefer gather_layout.deinit(vk_device, logical_device);

        const fragment: vk.ShaderStageFlags = .{ .fragment = true };
        const upsample_bindings = [_]vk.DescriptorSetLayoutBinding{
            stageBinding(0, .uniform_buffer, fragment),
            stageBinding(1, .sampled_image, fragment),
            stageBinding(2, .sampled_image, fragment),
            stageBinding(3, .sampled_image, fragment),
            stageBinding(7, .sampled_image, fragment),
            stageBinding(8, .sampled_image, fragment),
            stageBinding(19, .sampled_image, fragment),
            stageBinding(20, .sampled_image, fragment),
            stageBinding(21, .sampled_image, fragment),
        };
        const upsample_descriptor_set_layout =
            try vk_device.createDescriptorSetLayout(logical_device, &.{
                .flags = .{ .push_descriptor = true },
                .binding_count = upsample_bindings.len,
                .p_bindings = &upsample_bindings,
            }, null);
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            upsample_descriptor_set_layout,
            null,
        );
        assert(upsample_descriptor_set_layout != .null);

        const upsample_set_layouts = [_]vk.DescriptorSetLayout{upsample_descriptor_set_layout};
        const upsample_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = upsample_set_layouts.len,
            .p_set_layouts = &upsample_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, upsample_layout, null);
        assert(upsample_layout != .null);

        const compute_infos = [_]vk.ComputePipelineCreateInfo{
            computePipelineInfo(
                shader_module,
                downsampled_formats.entry_point,
                downsample_layout,
            ),
            computePipelineInfo(
                shader_module,
                downsampled_formats.mip_entry_point,
                downsample_mip_layout,
            ),
            computePipelineInfo(shader_module, "traceCascadeFullResolutionMain", trace_layout),
            computePipelineInfo(shader_module, "traceCascadeZeroGrowingMain", trace_layout),
            computePipelineInfo(shader_module, "traceCascadeHalfResolutionMain", trace_layout),
            computePipelineInfo(shader_module, "projectProbeMain", project_layout),
            computePipelineInfo(
                shader_module,
                packed_radiance.gather_entry_point,
                gather_layout,
            ),
        };
        var compute_pipelines: [compute_infos.len]vk.Pipeline = @splat(.null);
        errdefer {
            for (compute_pipelines) |pipeline| {
                if (pipeline != .null) {
                    vk_device.destroyPipeline(logical_device, pipeline, null);
                }
            }
        }
        const compute_result = try vk_device.createComputePipelines(
            logical_device,
            .null,
            &compute_infos,
            null,
            &compute_pipelines,
        );
        assert(compute_result == .success);
        for (compute_pipelines) |pipeline| assert(pipeline != .null);

        const upsample_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "upsampleVertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "upsampleFragmentMain",
            },
        };
        const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{};
        const input_assembly_state = vk.PipelineInputAssemblyStateCreateInfo{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };
        const viewport_state = vk.PipelineViewportStateCreateInfo{
            .viewport_count = 1,
            .scissor_count = 1,
        };
        const rasterization_state = vk.PipelineRasterizationStateCreateInfo{
            .depth_clamp_enable = .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .cull_mode = .{},
            .front_face = .counter_clockwise,
            .depth_bias_enable = .false,
            .depth_bias_constant_factor = 0.0,
            .depth_bias_clamp = 0.0,
            .depth_bias_slope_factor = 0.0,
            .line_width = 1.0,
        };
        const multisample_state = vk.PipelineMultisampleStateCreateInfo{
            .rasterization_samples = .{ .@"1" = true },
            .sample_shading_enable = .false,
            .min_sample_shading = 1.0,
            .alpha_to_coverage_enable = .false,
            .alpha_to_one_enable = .false,
        };
        const additive_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .true,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .one,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .one,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const additive_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = additive_attachments.len,
            .p_attachments = &additive_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };
        const replace_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const replace_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = replace_attachments.len,
            .p_attachments = &replace_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };
        const dynamic_states = [_]vk.DynamicState{ .viewport, .scissor };
        const dynamic_state = vk.PipelineDynamicStateCreateInfo{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        };
        const color_attachment_formats = [_]vk.Format{hdr_format};
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
            .depth_attachment_format = .undefined,
            .stencil_attachment_format = .undefined,
        };
        const graphics_infos = [_]vk.GraphicsPipelineCreateInfo{
            .{
                .p_next = &rendering_info,
                .stage_count = upsample_stages.len,
                .p_stages = &upsample_stages,
                .p_vertex_input_state = &vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_color_blend_state = &additive_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = upsample_layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .p_next = &rendering_info,
                .stage_count = upsample_stages.len,
                .p_stages = &upsample_stages,
                .p_vertex_input_state = &vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_color_blend_state = &replace_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = upsample_layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var graphics_pipelines: [graphics_infos.len]vk.Pipeline = @splat(.null);
        errdefer {
            for (graphics_pipelines) |pipeline| {
                if (pipeline != .null) {
                    vk_device.destroyPipeline(logical_device, pipeline, null);
                }
            }
        }
        const graphics_result = try vk_device.createGraphicsPipelines(
            logical_device,
            .null,
            &graphics_infos,
            null,
            &graphics_pipelines,
        );
        assert(graphics_result == .success);
        for (graphics_pipelines) |pipeline| assert(pipeline != .null);

        return .{
            .downsample_layout = downsample_layout,
            .downsample = compute_pipelines[0],
            .downsample_mip_layout = downsample_mip_layout,
            .downsample_mip = compute_pipelines[1],
            .trace_layout = trace_layout,
            .trace_full_resolution = compute_pipelines[2],
            .trace_zero_growing = compute_pipelines[3],
            .trace_half_resolution = compute_pipelines[4],
            .project_layout = project_layout,
            .project = compute_pipelines[5],
            .gather_layout = gather_layout,
            .gather = compute_pipelines[6],
            .upsample_descriptor_set_layout = upsample_descriptor_set_layout,
            .upsample_layout = upsample_layout,
            .upsample_additive = graphics_pipelines[0],
            .upsample_replace = graphics_pipelines[1],
        };
    }

    fn deinit(self: *RadianceCascadesPipelines, device: *const Device) void {
        assert(self.downsample != .null);
        assert(self.downsample_mip != .null);
        assert(self.trace_full_resolution != .null);
        assert(self.trace_zero_growing != .null);
        assert(self.trace_half_resolution != .null);
        assert(self.project != .null);
        assert(self.gather != .null);
        assert(self.upsample_additive != .null);
        assert(self.upsample_replace != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.upsample_replace, null);
        vk_device.destroyPipeline(logical_device, self.upsample_additive, null);
        vk_device.destroyPipelineLayout(logical_device, self.upsample_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.upsample_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipeline(logical_device, self.gather, null);
        self.gather_layout.deinit(vk_device, logical_device);
        vk_device.destroyPipeline(logical_device, self.project, null);
        self.project_layout.deinit(vk_device, logical_device);
        vk_device.destroyPipeline(logical_device, self.trace_half_resolution, null);
        vk_device.destroyPipeline(logical_device, self.trace_zero_growing, null);
        vk_device.destroyPipeline(logical_device, self.trace_full_resolution, null);
        self.trace_layout.deinit(vk_device, logical_device);
        vk_device.destroyPipeline(logical_device, self.downsample_mip, null);
        self.downsample_mip_layout.deinit(vk_device, logical_device);
        vk_device.destroyPipeline(logical_device, self.downsample, null);
        self.downsample_layout.deinit(vk_device, logical_device);
        self.* = .{};

        assert(self.downsample == .null);
        assert(self.upsample_replace == .null);
    }

    fn computePipelineInfo(
        shader_module: vk.ShaderModule,
        entry_point: [*:0]const u8,
        layout: ComputeLayout,
    ) vk.ComputePipelineCreateInfo {
        assert(shader_module != .null);
        assert(layout.pipeline_layout != .null);
        return .{
            .stage = .{
                .stage = .{ .compute = true },
                .module = shader_module,
                .p_name = entry_point,
            },
            .layout = layout.pipeline_layout,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        };
    }

    fn stageBinding(
        binding: u32,
        descriptor_type: vk.DescriptorType,
        stage_flags: vk.ShaderStageFlags,
    ) vk.DescriptorSetLayoutBinding {
        return .{
            .binding = binding,
            .descriptor_type = descriptor_type,
            .descriptor_count = 1,
            .stage_flags = stage_flags,
        };
    }
};

comptime {
    assert(shader_bytes.len > 0);
    assert(shader_bytes.len % @sizeOf(u32) == 0);
    assert(workgroup_size > 0);

    assert(@sizeOf(GIUniforms) == 392);
    assert(@offsetOf(GIUniforms, "view_matrix") == 0);
    assert(@offsetOf(GIUniforms, "inverse_view_matrix") == 64);
    assert(@offsetOf(GIUniforms, "projection_matrix") == 128);
    assert(@offsetOf(GIUniforms, "sky_ambient") == 192);
    assert(@offsetOf(GIUniforms, "gi_intensity") == 204);
    assert(@offsetOf(GIUniforms, "ground_ambient") == 208);
    assert(@offsetOf(GIUniforms, "max_bounce_radiance") == 220);
    assert(@offsetOf(GIUniforms, "screen_extent") == 224);
    assert(@offsetOf(GIUniforms, "half_extent") == 232);
    assert(@offsetOf(GIUniforms, "base_probe_spacing") == 240);
    assert(@offsetOf(GIUniforms, "is_orthographic") == 244);
    assert(@offsetOf(GIUniforms, "debug_irradiance_only") == 248);
    assert(@offsetOf(GIUniforms, "longitude_count") == 252);
    assert(@offsetOf(GIUniforms, "probe_count") == 256);
    assert(@offsetOf(GIUniforms, "occluder_thickness") == 264);
    assert(@offsetOf(GIUniforms, "debug_cascade_mask") == 268);
    assert(@offsetOf(GIUniforms, "emitter_depth_weight") == 272);
    assert(@offsetOf(GIUniforms, "probe_offset") == 276);
    assert(@offsetOf(GIUniforms, "downsample_offset") == 284);
    assert(@offsetOf(GIUniforms, "downsample_extent") == 292);
    assert(@offsetOf(GIUniforms, "specular_enabled") == 300);
    assert(@offsetOf(GIUniforms, "debug_specular_only") == 304);
    assert(@offsetOf(GIUniforms, "previous_view_projection") == 308);
    assert(@offsetOf(GIUniforms, "previous_depth_plane") == 372);
    assert(@offsetOf(GIUniforms, "multi_bounce_active") == 388);

    assert(@sizeOf(CascadePushConstants) == 64);
    assert(@sizeOf(CascadePushConstants) <= push_constant_size_max);
    assert(@offsetOf(CascadePushConstants, "longitude_count") == 16);
    assert(@offsetOf(CascadePushConstants, "interval_start_pixels") == 20);
    assert(@offsetOf(CascadePushConstants, "step_count") == 28);
    assert(@offsetOf(CascadePushConstants, "parent_probe_count_x") == 32);
    assert(@offsetOf(CascadePushConstants, "step_pixels") == 40);
    assert(@offsetOf(CascadePushConstants, "is_top_cascade") == 44);
    assert(@offsetOf(CascadePushConstants, "probe_offset") == 48);
    assert(@offsetOf(CascadePushConstants, "parent_probe_offset") == 56);
    assert(@sizeOf(DownsampleMipPushConstants) == 8);
    assert(@sizeOf(DownsampleMipPushConstants) <= push_constant_size_max);
    assert(gather_storage_image_count == 4);
    assert(cascade_count_max == 8);
    assert(probe_sh_texel_count == 9);
    assert(latitude_band_count == 4);
}

pub fn init(device: *const Device, hdr_format: vk.Format, extent: vk.Extent2D) InitError!Self {
    assert(device.surface != .null);
    assert(device.selected_device.supports_compute_on_graphics_queue);
    assert(device.selected_device.properties.limits.max_per_stage_descriptor_storage_images >=
        gather_storage_image_count);
    assert(device.selected_device.properties.limits.max_descriptor_set_storage_images >=
        gather_storage_image_count);
    assert(hdr_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);

    // Vulkan 1.4 guarantees `storage_image` and `sampled_image` support for
    // `r16g16b16a16_sfloat`, `r8g8b8a8_snorm` and `r32g32b32a32_uint`.
    const physical_device = device.selected_device.handle;
    const format_features = device.vk_instance.getPhysicalDeviceFormatProperties(
        physical_device,
        format,
    ).optimal_tiling_features;
    assert(format_features.storage_image);
    assert(format_features.sampled_image);
    assert(format_features.sampled_image_filter_linear);
    const normal_format_features = device.vk_instance.getPhysicalDeviceFormatProperties(
        physical_device,
        half_normal_format,
    ).optimal_tiling_features;
    assert(normal_format_features.storage_image);
    assert(normal_format_features.sampled_image);
    const mask_format_features = device.vk_instance.getPhysicalDeviceFormatProperties(
        physical_device,
        mask_format,
    ).optimal_tiling_features;
    assert(mask_format_features.storage_image);
    assert(mask_format_features.sampled_image);

    const default_settings: GI3D = .{};
    const initial_grid =
        CascadeLayout.gridForResize(extent, CascadeGrid.fromSettings(&default_settings));
    var atlas = try CascadeAtlas.init(device, CascadeLayout.compute(extent, initial_grid));
    errdefer atlas.deinit(device);

    const packed_radiance_format = PackedRadianceFormat.select(device);
    const downsampled_formats = DownsampledSceneFormat.select(device, packed_radiance_format);
    var downsampled = try DownsampledScene.init(
        device,
        extent,
        downsampled_formats.radiance_format,
        downsampled_formats.depth_format,
    );
    errdefer downsampled.deinit(device);

    // Nearest mip selection avoids 8-tap trilinear overhead: each cascade chooses mip 0 (2x2) or
    // mip 1 (4x4) explicitly based on its step length, then filters bilinearly within that mip.
    const downsampled_sampler = try device.vk_device.createSampler(device.logical_device, &.{
        .mag_filter = .linear,
        .min_filter = .linear,
        .mipmap_mode = .nearest,
        .address_mode_u = .clamp_to_edge,
        .address_mode_v = .clamp_to_edge,
        .address_mode_w = .clamp_to_edge,
        .mip_lod_bias = 0.0,
        .anisotropy_enable = .false,
        .max_anisotropy = 1.0,
        .compare_enable = .false,
        .compare_op = .always,
        .min_lod = 0.0,
        .max_lod = @floatFromInt(DownsampledScene.mip_count - 1),
        .border_color = .int_opaque_black,
        .unnormalized_coordinates = .false,
    }, null);
    errdefer device.vk_device.destroySampler(device.logical_device, downsampled_sampler, null);
    assert(downsampled_sampler != .null);

    var half_resolution =
        try HalfResolutionIrradiance.init(device, extent, packed_radiance_format.format);
    errdefer half_resolution.deinit(device);

    var pipelines = try RadianceCascadesPipelines.init(
        device,
        hdr_format,
        downsampled_formats,
        packed_radiance_format,
    );
    errdefer pipelines.deinit(device);

    var uniform_buffers: [frames_in_flight_max]HostBuffer = undefined;
    var buffers_initialized: u32 = 0;
    errdefer {
        var buffer_index = buffers_initialized;
        while (buffer_index > 0) {
            buffer_index -= 1;
            uniform_buffers[@as(usize, buffer_index)].deinit(device);
        }
    }
    while (buffers_initialized < frames_in_flight_max) : (buffers_initialized += 1) {
        uniform_buffers[@as(usize, buffers_initialized)] = try HostBuffer.init(
            device,
            @sizeOf(GIUniforms),
            .{ .uniform_buffer = true },
            .prefer_device_local,
        );
    }

    atlas.logSummary();
    downsampled.logSummary();
    half_resolution.logSummary();
    return .{
        .atlas = atlas,
        .downsampled = downsampled,
        .downsampled_formats = downsampled_formats,
        .packed_radiance_format = packed_radiance_format,
        .downsampled_sampler = downsampled_sampler,
        .half_resolution = half_resolution,
        .pipelines = pipelines,
        .uniform_buffers = uniform_buffers,
        .active_probe_spacing = initial_grid.probe_spacing,
        .active_direction_multiplier = initial_grid.direction_multiplier,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.atlas.radiance[0].image != .null);
    assert(self.downsampled.radiance.image != .null);
    assert(self.downsampled.depth.image != .null);
    assert(self.downsampled_sampler != .null);
    assert(self.half_resolution.irradiance.image != .null);
    assert(self.pipelines.trace_full_resolution != .null);

    var buffer_index: u32 = frames_in_flight_max;
    while (buffer_index > 0) {
        buffer_index -= 1;
        self.uniform_buffers[@as(usize, buffer_index)].deinit(device);
    }
    self.pipelines.deinit(device);
    self.half_resolution.deinit(device);
    device.vk_device.destroySampler(device.logical_device, self.downsampled_sampler, null);
    self.downsampled.deinit(device);
    self.atlas.deinit(device);
    self.* = undefined;
}

/// Rebuilds the cascade atlas, the downsampled images, and the half-resolution gather targets
/// when the swapchain extent needs different allocations. Allocates every replacement before
/// freeing anything so OOM keeps the old configuration. Caller must already have drained the GPU
/// via `deviceWaitIdle`.
pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
) SwapchainError!void {
    assert(device.surface != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);

    const grid = CascadeLayout.gridForResize(extent, self.activeGrid());
    const desired_layout = CascadeLayout.compute(extent, grid);
    const desired_downsampled = DownsampledScene.extentForScreen(extent);
    const desired_half = HalfResolutionIrradiance.extentForScreen(extent);
    const atlas_match = desired_layout.matchesAllocation(self.atlas.layout);
    const downsampled_match = desired_downsampled.width == self.downsampled.radiance.width and
        desired_downsampled.height == self.downsampled.radiance.height;
    const half_match = desired_half.width == self.half_resolution.extent.width and
        desired_half.height == self.half_resolution.extent.height;

    var replacement_atlas: ?CascadeAtlas = null;
    if (!atlas_match) {
        replacement_atlas = try CascadeAtlas.init(device, desired_layout);
    }
    errdefer if (replacement_atlas) |*replacement| replacement.deinit(device);

    var replacement_downsampled: ?DownsampledScene = null;
    if (!downsampled_match) {
        replacement_downsampled = try DownsampledScene.init(
            device,
            extent,
            self.downsampled_formats.radiance_format,
            self.downsampled_formats.depth_format,
        );
    }
    errdefer if (replacement_downsampled) |*replacement| replacement.deinit(device);

    var replacement_half: ?HalfResolutionIrradiance = null;
    if (!half_match) {
        replacement_half =
            try HalfResolutionIrradiance.init(device, extent, self.packed_radiance_format.format);
    }

    if (replacement_atlas) |replacement| {
        self.atlas.deinit(device);
        self.atlas = replacement;
        self.atlas.logSummary();
    } else {
        self.atlas.layout = desired_layout;
    }
    if (replacement_downsampled) |replacement| {
        self.downsampled.deinit(device);
        self.downsampled = replacement;
        self.downsampled.logSummary();
    }
    self.discardIrradianceHistory();
    if (replacement_half) |replacement| {
        self.half_resolution.deinit(device);
        self.half_resolution = replacement;
        self.half_resolution.logSummary();
    }
    if (grid.probe_spacing != self.active_probe_spacing or
        grid.direction_multiplier != self.active_direction_multiplier)
    {
        std.log.warn(
            "GI probe grid {s} with {d}x directions exceeds image limits at {d}x{d}; " ++
                "using {s} with {d}x",
            .{
                self.active_probe_spacing.label(),
                self.active_direction_multiplier,
                extent.width,
                extent.height,
                grid.probe_spacing.label(),
                grid.direction_multiplier,
            },
        );
        self.active_probe_spacing = grid.probe_spacing;
        self.active_direction_multiplier = grid.direction_multiplier;
    }
    assert(self.atlas.layout.screen_extent.width == extent.width);
    assert(self.atlas.layout.screen_extent.height == extent.height);
    assert(self.downsampled.depth.width == self.downsampled.radiance.width);
    assert(self.downsampled.depth.height == self.downsampled.radiance.height);
    assert(self.half_resolution.extent.width == desired_half.width);
    assert(self.half_resolution.extent.height == desired_half.height);
}

/// Lazily recreates the cascade atlas when `gi.probe_spacing` or `gi.direction_multiplier` ask
/// for a different grid than currently allocated. Allocates the replacement before freeing the
/// old images on OOM.
pub fn ensureConfiguration(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
    gi: GI3D,
) ResizeError!void {
    assert(device.surface != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);
    if (!gi.enabled) return;
    const grid = CascadeGrid.fromSettings(&gi);
    assert(grid.isValid());
    // Refused before anything changes, so the active grid (which fits) keeps rendering.
    if (!CascadeLayout.fits(extent, grid)) return error.ProbeGridTooLarge;

    const desired = CascadeLayout.compute(extent, grid);
    if (desired.matchesAllocation(self.atlas.layout)) {
        self.atlas.layout = desired;
        self.active_probe_spacing = grid.probe_spacing;
        self.active_direction_multiplier = grid.direction_multiplier;
        return;
    }

    try device.vk_device.deviceWaitIdle(device.logical_device);
    const replacement = try CascadeAtlas.init(device, desired);
    self.atlas.deinit(device);
    self.atlas = replacement;
    self.atlas.logSummary();
    self.active_probe_spacing = grid.probe_spacing;
    self.active_direction_multiplier = grid.direction_multiplier;
}

/// Forgets the previous frame's irradiance. Call on every frame that skips `recordPass`: turning GI
/// back on would otherwise bounce light from whenever it was last active.
pub fn discardIrradianceHistory(self: *Self) void {
    self.irradiance_history = null;
}

pub fn activeProbeSpacing(self: *const Self) GIProbeSpacing {
    return self.active_probe_spacing;
}

pub fn activeDirectionMultiplier(self: *const Self) u32 {
    return self.active_direction_multiplier;
}

fn activeGrid(self: *const Self) CascadeGrid {
    return .{
        .probe_spacing = self.active_probe_spacing,
        .direction_multiplier = self.active_direction_multiplier,
    };
}

/// Whether the active probe grid fits a render of `extent` (see `CascadeLayout.fits`).
pub fn supportsRenderExtent(self: *const Self, extent: vk.Extent2D) bool {
    return CascadeLayout.fits(extent, self.activeGrid());
}

pub fn rejectionReasonFromError(err: ResizeError) Renderer.GIRejectionReason {
    return switch (err) {
        error.OutOfHostMemory, error.OutOfDeviceMemory => .out_of_memory,
        error.ProbeGridTooLarge => .exceeds_size_limit,
        else => .device_error,
    };
}

/// Downsamples the scene, traces and merges every cascade through two parity ping-pong atlases,
/// projects Cascade 0 onto L2 SH, gathers half-resolution irradiance plus the dominant light, and
/// composites diffuse and specular GI onto `inputs.hdr_image` in one fullscreen pass. Expects and
/// leaves `inputs.hdr_image` in `.color_attachment_optimal` so it needs no `.storage` usage.
pub fn recordPass(
    self: *Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    inputs: *const PassInputs,
) void {
    const hdr_image = inputs.hdr_image;
    const view = &inputs.view;
    const gi = inputs.gi;
    const layout = self.atlas.layout;
    assert(self.downsampled.radiance.image != .null);
    assert(self.downsampled.depth.image != .null);
    assert(self.downsampled_sampler != .null);
    assert(self.half_resolution.irradiance.image != .null);
    assert(self.pipelines.upsample_additive != .null);
    assert(self.pipelines.upsample_replace != .null);
    assert(hdr_image.image != .null);
    assert(hdr_image.width == layout.screen_extent.width);
    assert(hdr_image.height == layout.screen_extent.height);
    assert(inputs.hiz_view != .null);
    assert(inputs.normal_roughness_view != .null);
    assert(inputs.albedo_ao_view != .null);
    assert(inputs.metallic_view != .null);
    assert(inputs.frame_index < frames_in_flight_max);
    assert(gi.enabled);
    if (inputs.debug_cascade_mask) assert(inputs.debug_irradiance_only);
    if (inputs.debug_specular_only) assert(!inputs.debug_irradiance_only);
    if (inputs.debug_specular_only) assert(gi.specular_enabled);

    const vk_device = device.vk_device;
    self.probe_grid_pan.update(view, layout.screen_extent);
    const active_cascade_count = layout.cascadeCount(gi.cascade_zero_distance_scale);
    const cascade0_probe_count = layout.probeCount(0);
    const specular_active = gi.specular_enabled and !inputs.debug_irradiance_only;
    const current_camera: IrradianceHistory = .{
        .view_matrix = view.view_matrix,
        .view_projection = view.view_projection,
    };
    const previous_camera = self.irradiance_history orelse current_camera;
    const multi_bounce_active = gi.multi_bounce_enabled and self.irradiance_history != null;

    const uniform_buffer = &self.uniform_buffers[@as(usize, inputs.frame_index)];
    const uniform_slice = uniform_buffer.mappedSlice(GIUniforms, 1);
    uniform_slice[0] = .{
        .view_matrix = view.view_matrix,
        .inverse_view_matrix = view.view_matrix.inverseRigidView(view.camera_position),
        .projection_matrix = view.projection_matrix,
        .sky_ambient = inputs.lighting.sky_ambient.toArray(),
        .gi_intensity = gi.intensity,
        .ground_ambient = inputs.lighting.ground_ambient.toArray(),
        .max_bounce_radiance = gi.max_bounce_radiance,
        .screen_extent = .{ layout.screen_extent.width, layout.screen_extent.height },
        .half_extent = .{ self.half_resolution.extent.width, self.half_resolution.extent.height },
        .base_probe_spacing = layout.base_probe_spacing,
        .is_orthographic = @intFromBool(view.projection == .orthographic),
        .debug_irradiance_only = @intFromBool(inputs.debug_irradiance_only),
        .longitude_count = layout.longitudeCount(0),
        .probe_count = .{ cascade0_probe_count.width, cascade0_probe_count.height },
        .occluder_thickness = gi.occluder_thickness_meters,
        .debug_cascade_mask = @intFromBool(inputs.debug_cascade_mask),
        .emitter_depth_weight = gi.emitter_depth_weight,
        .probe_offset = self.probe_grid_pan.offsetPixels(layout.probeSpacing(0)),
        .downsample_offset = self.probe_grid_pan.downsampleOffsetPixels(),
        .downsample_extent = .{
            self.downsampled.radiance.width * DownsampledScene.texel_pixels,
            self.downsampled.radiance.height * DownsampledScene.texel_pixels,
        },
        .specular_enabled = @intFromBool(specular_active),
        .debug_specular_only = @intFromBool(inputs.debug_specular_only),
        .previous_view_projection = previous_camera.view_projection,
        .previous_depth_plane = previous_camera.depthPlane(),
        .multi_bounce_active = @intFromBool(multi_bounce_active),
    };

    // Publish `hdr_image` color attachment writes for downsample and Cascade 0 trace reads.
    const hdr_to_read_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(hdr_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = hdr_to_read_barriers.len,
        .p_image_memory_barriers = &hdr_to_read_barriers,
    });

    const uniform_buffer_info: vk.DescriptorBufferInfo = .{
        .buffer = uniform_buffer.handle,
        .offset = 0,
        .range = @sizeOf(GIUniforms),
    };
    self.recordCascades(device, command_buffer, inputs, &uniform_buffer_info, active_cascade_count);

    inputs.timestamps.write(vk_device, command_buffer, .gi_gather);

    const half_irradiance = &self.half_resolution.irradiance;
    const half_normal = &self.half_resolution.normal;
    const half_specular_light = &self.half_resolution.specular_light;
    const half_specular_dir = &self.half_resolution.specular_dir;
    const half_fragment_publish: resources.ImageBarrierTransition = .{
        .source_stage_mask = .{ .compute_shader = true },
        .source_access_mask = .{ .shader_storage_write = true },
        .target_stage_mask = .{ .fragment_shader = true },
        .target_access_mask = .{ .shader_sampled_read = true },
        .old_layout = .general,
        .new_layout = .shader_read_only_optimal,
    };
    // Also published to compute: the next frame's downsample reads it for multi-bounce.
    var irradiance_publish = half_fragment_publish;
    irradiance_publish.target_stage_mask = .{ .compute_shader = true, .fragment_shader = true };
    const hdr_to_color: resources.ImageBarrierTransition = .{
        .source_stage_mask = .{ .compute_shader = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .color_attachment_output = true },
        .target_access_mask = .{
            .color_attachment_read = true,
            .color_attachment_write = true,
        },
        .old_layout = .shader_read_only_optimal,
        .new_layout = .color_attachment_optimal,
    };
    // The dominant light is read even with specular GI off: the composite re-shades its diffuse
    // share with the full-resolution normal.
    const pre_composite_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(half_irradiance.image, irradiance_publish),
        makeColorImageBarrier(half_normal.image, half_fragment_publish),
        makeColorImageBarrier(half_specular_light.image, half_fragment_publish),
        makeColorImageBarrier(half_specular_dir.image, half_fragment_publish),
        makeColorImageBarrier(hdr_image.image, hdr_to_color),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_composite_barriers.len,
        .p_image_memory_barriers = &pre_composite_barriers,
    });

    // --- 4. Full-resolution bilateral diffuse + specular GI composite ---
    const replace_hdr = inputs.debug_irradiance_only or inputs.debug_specular_only;
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = hdr_image.view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = if (replace_hdr) .dont_care else .load,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = layout.screen_extent },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
    });

    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(layout.screen_extent.width),
        .height = @floatFromInt(layout.screen_extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    const scissor = vk.Rect2D{ .offset = .{ .x = 0, .y = 0 }, .extent = layout.screen_extent };
    const upsample_pipeline = if (replace_hdr)
        self.pipelines.upsample_replace
    else
        self.pipelines.upsample_additive;
    vk_device.cmdBindPipeline(command_buffer, .graphics, upsample_pipeline);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const hiz_info = readImageInfo(inputs.hiz_view);
    const normal_roughness_info = readImageInfo(inputs.normal_roughness_view);
    const albedo_ao_info = readImageInfo(inputs.albedo_ao_view);
    const metallic_info = readImageInfo(inputs.metallic_view);
    const half_irradiance_info = readImageInfo(half_irradiance.view);
    const half_normal_info = readImageInfo(half_normal.view);
    const half_specular_light_info = readImageInfo(half_specular_light.view);
    const half_specular_dir_info = readImageInfo(half_specular_dir.view);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.pipelines.upsample_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
            imageDescriptorWrite(1, .sampled_image, &hiz_info),
            imageDescriptorWrite(2, .sampled_image, &normal_roughness_info),
            imageDescriptorWrite(3, .sampled_image, &albedo_ao_info),
            imageDescriptorWrite(7, .sampled_image, &half_irradiance_info),
            imageDescriptorWrite(8, .sampled_image, &half_normal_info),
            imageDescriptorWrite(19, .sampled_image, &metallic_info),
            imageDescriptorWrite(20, .sampled_image, &half_specular_light_info),
            imageDescriptorWrite(21, .sampled_image, &half_specular_dir_info),
        },
    );
    vk_device.cmdDraw(command_buffer, fullscreen_triangle_vertex_count, 1, 0, 0);
    vk_device.cmdEndRendering(command_buffer);

    // The mask view stores occlusion fractions in the irradiance image, not light.
    self.irradiance_history = if (inputs.debug_cascade_mask) null else current_camera;
}

/// Stages 0-3: downsamples radiance and depth to half resolution, traces and merges every cascade
/// top-down through the parity ping-pong atlases (Cascade 0 ends in slot 0), projects each Cascade
/// 0 probe onto L2 SH, then gathers irradiance and the dominant light into the half-resolution
/// buffers, leaving them in `.general`.
fn recordCascades(
    self: *Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    inputs: *const PassInputs,
    uniform_buffer_info: *const vk.DescriptorBufferInfo,
    active_cascade_count: u32,
) void {
    assert(self.pipelines.downsample != .null);
    assert(self.pipelines.downsample_mip != .null);
    assert(self.pipelines.trace_full_resolution != .null);
    assert(self.pipelines.trace_zero_growing != .null);
    assert(self.pipelines.trace_half_resolution != .null);
    assert(self.pipelines.project != .null);
    assert(self.pipelines.gather != .null);
    assert(self.atlas.radiance[0].image != .null);
    assert(self.downsampled.depth.width == self.downsampled.radiance.width);
    assert(active_cascade_count >= 1);
    assert(active_cascade_count <= cascade_count_max);

    const vk_device = device.vk_device;
    const atlas = &self.atlas;
    const layout = atlas.layout;
    const gi = inputs.gi;
    // Above 1600p (high DPI) Cascades 1+ take steps twice as long, so a step covers about as much
    // scene as at 720p. Cascade 0 always marches full resolution pixel by pixel: its samples lie
    // 1-8 px from the probe, where filtered depth error becomes a large angle and surfaces shadow
    // themselves in bands.
    const high_dpi_step_shift: u32 =
        if (layout.screen_extent.height > high_dpi_height_min) 1 else 0;
    assert(std.math.isPowerOfTwo(gi.march_step_pixels_max));
    const top_parity: u1 = @intCast((active_cascade_count - 1) % 2);
    const other_parity: u1 = 1 - top_parity;

    // Prepare the downsampled images and top cascade's parity slot for writes, and the opposite
    // parity slot for sampled reads so the top cascade's unused parent bindings stay layout-valid.
    const discard_to_write: BarrierStages = .{
        .old_layout = .undefined,
        .new_layout = .general,
        .target_access_mask = .{ .shader_storage_write = true },
    };
    const discard_to_read: BarrierStages = .{
        .old_layout = .undefined,
        .new_layout = .shader_read_only_optimal,
        .target_access_mask = .{ .shader_sampled_read = true },
    };
    const all_downsampled_mips: vk.ImageSubresourceRange = .{
        .aspect_mask = .{ .color = true },
        .base_mip_level = 0,
        .level_count = DownsampledScene.mip_count,
        .base_array_layer = 0,
        .layer_count = 1,
    };
    if (self.irradiance_history == null) {
        // The downsample binds the previous irradiance even when it must not read it, so discard
        // the contents into the layout the binding needs. With history, the previous frame's
        // `irradiance_publish` already left the image readable.
        const discard_irradiance = [_]vk.ImageMemoryBarrier2{
            makeColorImageBarrier(self.half_resolution.irradiance.image, .{
                .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .undefined,
                .new_layout = .shader_read_only_optimal,
            }),
        };
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = discard_irradiance.len,
            .p_image_memory_barriers = &discard_irradiance,
        });
    }
    const pre_trace_barriers = [_]vk.ImageMemoryBarrier2{
        computeImageBarrier(
            self.downsampled.radiance.image,
            all_downsampled_mips,
            discard_to_write,
        ),
        computeImageBarrier(
            self.downsampled.depth.image,
            all_downsampled_mips,
            discard_to_write,
        ),
        computeImageBarrier(atlas.radiance[top_parity].image, color_level0, discard_to_write),
        computeImageBarrier(atlas.mask[top_parity].image, color_level0, discard_to_write),
        computeImageBarrier(atlas.radiance[other_parity].image, color_level0, discard_to_read),
        computeImageBarrier(atlas.mask[other_parity].image, color_level0, discard_to_read),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_trace_barriers.len,
        .p_image_memory_barriers = &pre_trace_barriers,
    });

    const hiz_info = readImageInfo(inputs.hiz_view);
    const hdr_info = readImageInfo(inputs.hdr_image.view);
    const sampler_info: vk.DescriptorImageInfo = .{
        .sampler = self.downsampled_sampler,
        .image_view = .null,
        .image_layout = .undefined,
    };

    // --- 0. Half-resolution radiance + inverse depth (+ quarter-resolution mip 1) ---
    const downsampled_extent = DownsampledScene.extentForScreen(layout.screen_extent);
    assert(self.downsampled.radiance.width == downsampled_extent.width);
    assert(self.downsampled.radiance.height == downsampled_extent.height);
    const downsampled_radiance_target = storageImageInfo(self.downsampled.radiance_mip_views[0]);
    const downsampled_depth_target = storageImageInfo(self.downsampled.depth_mip_views[0]);
    const albedo_ao_info = readImageInfo(inputs.albedo_ao_view);
    const metallic_info = readImageInfo(inputs.metallic_view);
    const previous_irradiance_info = readImageInfo(self.half_resolution.irradiance.view);
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.downsample);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.downsample_layout.pipeline_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, uniform_buffer_info),
            imageDescriptorWrite(1, .sampled_image, &hiz_info),
            imageDescriptorWrite(4, .sampled_image, &hdr_info),
            imageDescriptorWrite(3, .sampled_image, &albedo_ao_info),
            imageDescriptorWrite(7, .sampled_image, &previous_irradiance_info),
            imageDescriptorWrite(19, .sampled_image, &metallic_info),
            imageDescriptorWrite(
                self.downsampled_formats.radiance_storage_binding,
                .storage_image,
                &downsampled_radiance_target,
            ),
            imageDescriptorWrite(
                self.downsampled_formats.depth_storage_binding,
                .storage_image,
                &downsampled_depth_target,
            ),
        },
    );
    vk_device.cmdDispatch(
        command_buffer,
        @divCeil(downsampled_extent.width, workgroup_size),
        @divCeil(downsampled_extent.height, workgroup_size),
        1,
    );
    const mip0_to_read = [_]vk.ImageMemoryBarrier2{
        computeImageBarrier(self.downsampled.radiance.image, color_level0, publish_write),
        computeImageBarrier(self.downsampled.depth.image, color_level0, publish_write),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = mip0_to_read.len,
        .p_image_memory_barriers = &mip0_to_read,
    });

    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.downsample_mip);
    var mip_index: u32 = 1;
    while (mip_index < DownsampledScene.mip_count) : (mip_index += 1) {
        const target_extent = self.downsampled.mipExtent(mip_index);
        const source_slot = @as(usize, mip_index - 1);
        const target_slot = @as(usize, mip_index);
        const source_radiance = readImageInfo(self.downsampled.radiance_mip_views[source_slot]);
        const source_depth = readImageInfo(self.downsampled.depth_mip_views[source_slot]);
        const target_radiance = storageImageInfo(self.downsampled.radiance_mip_views[target_slot]);
        const target_depth = storageImageInfo(self.downsampled.depth_mip_views[target_slot]);
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.downsample_mip_layout.pipeline_layout,
            0,
            &.{
                imageDescriptorWrite(10, .sampled_image, &source_radiance),
                imageDescriptorWrite(14, .sampled_image, &source_depth),
                imageDescriptorWrite(
                    self.downsampled_formats.radiance_storage_binding,
                    .storage_image,
                    &target_radiance,
                ),
                imageDescriptorWrite(
                    self.downsampled_formats.depth_storage_binding,
                    .storage_image,
                    &target_depth,
                ),
            },
        );
        const mip_push: DownsampleMipPushConstants = .{
            .target_extent = .{ target_extent.width, target_extent.height },
        };
        vk_device.cmdPushConstants(
            command_buffer,
            self.pipelines.downsample_mip_layout.pipeline_layout,
            .{ .compute = true },
            0,
            @sizeOf(DownsampleMipPushConstants),
            std.mem.asBytes(&mip_push),
        );
        vk_device.cmdDispatch(
            command_buffer,
            @divCeil(target_extent.width, workgroup_size),
            @divCeil(target_extent.height, workgroup_size),
            1,
        );
        const mip_range: vk.ImageSubresourceRange = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = mip_index,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        };
        const mip_publish = [_]vk.ImageMemoryBarrier2{
            computeImageBarrier(self.downsampled.radiance.image, mip_range, publish_write),
            computeImageBarrier(self.downsampled.depth.image, mip_range, publish_write),
        };
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = mip_publish.len,
            .p_image_memory_barriers = &mip_publish,
        });
    }

    // --- 1. Top-down cascades: trace each interval, merge parent through parity ping-pong ---
    const downsampled_radiance_info = readImageInfo(self.downsampled.radiance.view);
    const downsampled_depth_info = readImageInfo(self.downsampled.depth.view);
    const interval_zero_pixels = layout.intervalZeroPixels(gi.cascade_zero_distance_scale);
    var cascade_step: u32 = active_cascade_count;
    while (cascade_step > 0) {
        cascade_step -= 1;
        const cascade_index = cascade_step;
        const parity: u1 = @intCast(cascade_index % 2);
        const parent_parity: u1 = 1 - parity;
        const is_top = cascade_index == active_cascade_count - 1;
        const probe_count = layout.probeCount(cascade_index);
        const parent_probe_count: vk.Extent2D = if (is_top)
            .{ .width = 0, .height = 0 }
        else
            layout.probeCount(cascade_index + 1);

        const growth: f32 = @floatFromInt(@as(u32, 1) << @as(u5, @intCast(cascade_index)));
        const interval_start = interval_zero_pixels * (growth - 1.0);
        const interval_end = interval_zero_pixels * (2.0 * growth - 1.0);
        const march_plan = CascadeMarchPlan.compute(
            cascade_index,
            interval_end - interval_start,
            gi.march_step_pixels_max,
            high_dpi_step_shift,
        );

        const trace_pipeline = switch (march_plan.pipeline) {
            .full_resolution => self.pipelines.trace_full_resolution,
            .zero_growing => self.pipelines.trace_zero_growing,
            .half_resolution => self.pipelines.trace_half_resolution,
        };
        vk_device.cmdBindPipeline(command_buffer, .compute, trace_pipeline);
        const parent_radiance_info = readImageInfo(atlas.radiance[parent_parity].view);
        const parent_mask_info = readImageInfo(atlas.mask[parent_parity].view);
        const target_radiance_info = storageImageInfo(atlas.radiance[parity].view);
        const target_mask_info = storageImageInfo(atlas.mask[parity].view);
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.trace_layout.pipeline_layout,
            0,
            &.{
                bufferDescriptorWrite(0, .uniform_buffer, uniform_buffer_info),
                imageDescriptorWrite(1, .sampled_image, &hiz_info),
                imageDescriptorWrite(4, .sampled_image, &hdr_info),
                imageDescriptorWrite(5, .sampled_image, &parent_radiance_info),
                imageDescriptorWrite(6, .storage_image, &target_radiance_info),
                imageDescriptorWrite(10, .sampled_image, &downsampled_radiance_info),
                imageDescriptorWrite(11, .sampler, &sampler_info),
                imageDescriptorWrite(12, .sampled_image, &parent_mask_info),
                imageDescriptorWrite(13, .storage_image, &target_mask_info),
                imageDescriptorWrite(14, .sampled_image, &downsampled_depth_info),
                imageDescriptorWrite(19, .sampled_image, &metallic_info),
            },
        );
        const push_constants: CascadePushConstants = .{
            .cascade_index = cascade_index,
            .probe_count_x = probe_count.width,
            .probe_count_y = probe_count.height,
            .probe_spacing = layout.probeSpacing(cascade_index),
            .longitude_count = layout.longitudeCount(cascade_index),
            .interval_start_pixels = interval_start,
            .interval_end_pixels = interval_end,
            .step_count = march_plan.step_count,
            .parent_probe_count_x = parent_probe_count.width,
            .parent_probe_count_y = parent_probe_count.height,
            .step_pixels = march_plan.step_pixels,
            .is_top_cascade = @intFromBool(is_top),
            .probe_offset = self.probe_grid_pan.offsetPixels(layout.probeSpacing(cascade_index)),
            .parent_probe_offset = if (is_top)
                .{ 0, 0 }
            else
                self.probe_grid_pan.offsetPixels(layout.probeSpacing(cascade_index + 1)),
        };
        vk_device.cmdPushConstants(
            command_buffer,
            self.pipelines.trace_layout.pipeline_layout,
            .{ .compute = true },
            0,
            @sizeOf(CascadePushConstants),
            std.mem.asBytes(&push_constants),
        );
        const mask_extent = layout.maskExtent(cascade_index);
        const trace_groups_x = @divCeil(mask_extent.width, trace_workgroup_width);
        const trace_groups_y = @divCeil(mask_extent.height, trace_workgroup_height);
        assert(trace_groups_x > 0);
        assert(trace_groups_y > 0);
        vk_device.cmdDispatch(command_buffer, trace_groups_x, trace_groups_y, 1);

        if (cascade_index > 0) {
            // Publish this cascade as the next level's parent and discard the previous parent
            // slot for writes in a single barrier.
            const ping_pong_barriers = [_]vk.ImageMemoryBarrier2{
                computeImageBarrier(atlas.radiance[parity].image, color_level0, publish_write),
                computeImageBarrier(atlas.mask[parity].image, color_level0, publish_write),
                computeImageBarrier(
                    atlas.radiance[parent_parity].image,
                    color_level0,
                    discard_to_write,
                ),
                computeImageBarrier(
                    atlas.mask[parent_parity].image,
                    color_level0,
                    discard_to_write,
                ),
            };
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = ping_pong_barriers.len,
                .p_image_memory_barriers = &ping_pong_barriers,
            });
        } else {
            // Publish Cascade 0 (slot 0) and prepare `probe_irradiance` for SH projection in one
            // combined barrier.
            assert(parity == 0);
            const pre_project_barriers = [_]vk.ImageMemoryBarrier2{
                computeImageBarrier(atlas.radiance[0].image, color_level0, publish_write),
                computeImageBarrier(atlas.mask[0].image, color_level0, publish_write),
                computeImageBarrier(atlas.probe_irradiance.image, color_level0, discard_to_write),
            };
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = pre_project_barriers.len,
                .p_image_memory_barriers = &pre_project_barriers,
            });
        }
    }
    assert(cascade_step == 0);

    // --- 2. Project every Cascade 0 probe onto L2 spherical harmonics ---
    const radiance_read_info = readImageInfo(atlas.radiance[0].view);
    const mask_read_info = readImageInfo(atlas.mask[0].view);
    const probe_irradiance_storage_info = storageImageInfo(atlas.probe_irradiance.view);
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.project);
    const project_normal_info = readImageInfo(inputs.normal_roughness_view);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.project_layout.pipeline_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, uniform_buffer_info),
            imageDescriptorWrite(1, .sampled_image, &hiz_info),
            imageDescriptorWrite(2, .sampled_image, &project_normal_info),
            imageDescriptorWrite(5, .sampled_image, &radiance_read_info),
            imageDescriptorWrite(12, .sampled_image, &mask_read_info),
            imageDescriptorWrite(16, .storage_image, &probe_irradiance_storage_info),
        },
    );
    const cascade0_probe_count = layout.probeCount(0);
    vk_device.cmdDispatch(
        command_buffer,
        @divCeil(cascade0_probe_count.width, workgroup_size),
        @divCeil(cascade0_probe_count.height, workgroup_size),
        1,
    );

    inputs.timestamps.write(vk_device, command_buffer, .gi_trace);

    // Publish the SH to the gather and prepare this frame's half-res outputs, waiting on
    // earlier frames' fragment reads of the same images and this frame's downsample read of the
    // previous irradiance.
    const half_prepare: resources.ImageBarrierTransition = .{
        .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .compute_shader = true },
        .target_access_mask = .{ .shader_storage_write = true },
        .old_layout = .undefined,
        .new_layout = .general,
    };
    const pre_gather_barriers = [_]vk.ImageMemoryBarrier2{
        computeImageBarrier(atlas.probe_irradiance.image, color_level0, publish_write),
        makeColorImageBarrier(self.half_resolution.irradiance.image, half_prepare),
        makeColorImageBarrier(self.half_resolution.normal.image, half_prepare),
        makeColorImageBarrier(self.half_resolution.specular_light.image, half_prepare),
        makeColorImageBarrier(self.half_resolution.specular_dir.image, half_prepare),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_gather_barriers.len,
        .p_image_memory_barriers = &pre_gather_barriers,
    });

    // --- 3. Half-resolution SH gather (+ dominant specular light extraction) ---
    const normal_roughness_info = readImageInfo(inputs.normal_roughness_view);
    const probe_irradiance_read_info = readImageInfo(atlas.probe_irradiance.view);
    const half_irradiance_storage_info = storageImageInfo(self.half_resolution.irradiance.view);
    const half_normal_storage_info = storageImageInfo(self.half_resolution.normal.view);
    const half_specular_light_storage_info =
        storageImageInfo(self.half_resolution.specular_light.view);
    const half_specular_dir_storage_info =
        storageImageInfo(self.half_resolution.specular_dir.view);
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.gather);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.gather_layout.pipeline_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, uniform_buffer_info),
            imageDescriptorWrite(1, .sampled_image, &hiz_info),
            imageDescriptorWrite(2, .sampled_image, &normal_roughness_info),
            imageDescriptorWrite(6, .storage_image, &half_irradiance_storage_info),
            imageDescriptorWrite(9, .storage_image, &half_normal_storage_info),
            imageDescriptorWrite(17, .sampled_image, &probe_irradiance_read_info),
            imageDescriptorWrite(22, .storage_image, &half_specular_dir_storage_info),
            imageDescriptorWrite(
                self.packed_radiance_format.gather_light_binding,
                .storage_image,
                &half_specular_light_storage_info,
            ),
        },
    );
    const gather_groups_x = @divCeil(self.half_resolution.extent.width, workgroup_size);
    const gather_groups_y = @divCeil(self.half_resolution.extent.height, workgroup_size);
    assert(gather_groups_x > 0);
    assert(gather_groups_y > 0);
    vk_device.cmdDispatch(command_buffer, gather_groups_x, gather_groups_y, 1);
}

const CascadeMarchPlan = struct {
    pipeline: TracePipelineKind,
    step_pixels: u32,
    step_count: u32,

    /// Distance in pixels up to which Cascade 0 marches full-resolution 1 px steps before
    /// widening onto the half-resolution images (`full_res_end_pixels` in the shader).
    const cascade_zero_full_res_end_pixels: f32 = 4.0;
    /// Largest outer half-resolution step Cascade 0 may take, so near-field emitters inside a
    /// long Cascade 0 interval are never stepped over.
    const cascade_zero_growing_step_max: u32 = 8;

    const TracePipelineKind = enum {
        full_resolution,
        zero_growing,
        half_resolution,
    };

    fn compute(
        cascade_index: u32,
        interval_length_pixels: f32,
        march_step_pixels_max: u32,
        high_dpi_step_shift: u32,
    ) CascadeMarchPlan {
        assert(cascade_index < cascade_count_max);
        assert(std.math.isFinite(interval_length_pixels));
        assert(interval_length_pixels > 0.0);
        assert(std.math.isPowerOfTwo(march_step_pixels_max));
        assert(march_step_pixels_max <= 16);
        assert(high_dpi_step_shift <= 1);

        if (march_step_pixels_max == 1) {
            const exact_steps: u32 = @intFromFloat(@ceil(interval_length_pixels));
            return .{
                .pipeline = .full_resolution,
                .step_pixels = 1,
                .step_count = std.math.clamp(exact_steps, 1, march_step_count_max),
            };
        }

        if (cascade_index == 0) {
            if (interval_length_pixels <= cascade_zero_full_res_end_pixels) {
                const exact_steps: u32 = @intFromFloat(@ceil(interval_length_pixels));
                return .{
                    .pipeline = .full_resolution,
                    .step_pixels = 1,
                    .step_count = std.math.clamp(exact_steps, 1, march_step_count_max),
                };
            }
            return .{
                .pipeline = .zero_growing,
                .step_pixels = @min(march_step_pixels_max, cascade_zero_growing_step_max),
                .step_count = march_step_count_max,
            };
        }

        // Upper cascades keep a bounded step budget per cascade so scaling `L0` (for fewer
        // cascades and tighter penumbra parallax) does not multiply step counts by 4-8x.
        const step_shift_max = std.math.log2_int(u32, march_step_pixels_max);
        const base_step_shift = @min(cascade_index + high_dpi_step_shift, step_shift_max);
        const base_step_pixels = @as(u32, 1) << @as(u5, @intCast(base_step_shift));
        const exact_steps: u32 = @intFromFloat(
            @ceil(interval_length_pixels / @as(f32, @floatFromInt(base_step_pixels))),
        );
        const step_budget_max: u32 = switch (march_step_pixels_max) {
            2 => 32,
            4 => 16,
            8, 16 => 8,
            else => unreachable,
        };
        const step_count = std.math.clamp(exact_steps, 1, step_budget_max);
        return .{
            .pipeline = .half_resolution,
            .step_pixels = base_step_pixels,
            .step_count = step_count,
        };
    }
};

const color_level0: vk.ImageSubresourceRange = .{
    .aspect_mask = .{ .color = true },
    .base_mip_level = 0,
    .level_count = 1,
    .base_array_layer = 0,
    .layer_count = 1,
};

/// Layout transition and target access of a compute-to-compute image barrier.
const BarrierStages = struct {
    old_layout: vk.ImageLayout,
    new_layout: vk.ImageLayout,
    source_access_mask: vk.AccessFlags2 = .{},
    target_access_mask: vk.AccessFlags2,
};

/// Compute storage writes made visible to later compute sampled reads.
const publish_write: BarrierStages = .{
    .old_layout = .general,
    .new_layout = .shader_read_only_optimal,
    .source_access_mask = .{ .shader_storage_write = true },
    .target_access_mask = .{ .shader_sampled_read = true },
};

fn computeImageBarrier(
    image: vk.Image,
    range: vk.ImageSubresourceRange,
    stages: BarrierStages,
) vk.ImageMemoryBarrier2 {
    assert(image != .null);
    assert(range.level_count >= 1);
    return makeImageBarrier(
        image,
        .{
            .aspect_mask = range.aspect_mask,
            .base_mip_level = range.base_mip_level,
            .level_count = range.level_count,
        },
        .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = stages.source_access_mask,
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = stages.target_access_mask,
            .old_layout = stages.old_layout,
            .new_layout = stages.new_layout,
        },
    );
}

fn testGrid(probe_spacing: GIProbeSpacing, direction_multiplier: u32) CascadeGrid {
    return .{ .probe_spacing = probe_spacing, .direction_multiplier = direction_multiplier };
}

test "CascadeLayout refuses grids whose SH image exceeds the image size limit" {
    // A 4 px grid needs `(ceil(width / 4) + 1) * 9` SH texels per row.
    const widest_fine: vk.Extent2D = .{ .width = 7272, .height = 4096 };
    const too_wide_fine: vk.Extent2D = .{ .width = 7284, .height = 4096 };
    try std.testing.expect(CascadeLayout.fits(widest_fine, testGrid(.fine_4px, 1)));
    try std.testing.expect(!CascadeLayout.fits(too_wide_fine, testGrid(.fine_4px, 1)));
    try std.testing.expect(CascadeLayout.fits(too_wide_fine, testGrid(.medium_8px, 1)));

    // Twice an 8K window falls back to the coarse grid on resize.
    const doubled_8k: vk.Extent2D = .{ .width = 15360, .height = 8640 };
    try std.testing.expect(!CascadeLayout.fits(doubled_8k, testGrid(.auto, 1)));
    try std.testing.expectEqual(
        testGrid(.coarse_16px, 1),
        CascadeLayout.gridForResize(doubled_8k, testGrid(.auto, 1)),
    );
    try std.testing.expectEqual(
        testGrid(.fine_4px, 1),
        CascadeLayout.gridForResize(widest_fine, testGrid(.fine_4px, 1)),
    );
    // A 4 px grid too wide for the SH image steps down to 8 px, not straight to 16 px.
    try std.testing.expectEqual(
        testGrid(.medium_8px, 1),
        CascadeLayout.gridForResize(too_wide_fine, testGrid(.fine_4px, 1)),
    );
}

test "CascadeLayout limits the direction multiplier by atlas height" {
    // Atlases are about `height * direction_multiplier` tall.
    const tallest_for_8x: vk.Extent2D = .{ .width = 2732, .height = 1536 };
    const too_tall_for_8x: vk.Extent2D = .{ .width = 2732, .height = 1537 };
    try std.testing.expect(CascadeLayout.fits(tallest_for_8x, testGrid(.fine_4px, 8)));
    try std.testing.expect(!CascadeLayout.fits(too_tall_for_8x, testGrid(.fine_4px, 8)));
    try std.testing.expect(CascadeLayout.fits(too_tall_for_8x, testGrid(.fine_4px, 4)));

    // A resize keeps the probe spacing and gives up directions first.
    const mac_fullscreen: vk.Extent2D = .{ .width = 3420, .height = 2214 };
    try std.testing.expectEqual(
        testGrid(.fine_4px, 4),
        CascadeLayout.gridForResize(mac_fullscreen, testGrid(.fine_4px, 8)),
    );

    // More directions double the longitudes of every cascade and need a new allocation.
    const one_x = CascadeLayout.compute(tallest_for_8x, testGrid(.fine_4px, 1));
    const eight_x = CascadeLayout.compute(tallest_for_8x, testGrid(.fine_4px, 8));
    try std.testing.expectEqual(one_x.longitudeCount(3) * 8, eight_x.longitudeCount(3));
    try std.testing.expect(!one_x.matchesAllocation(eight_x));
}

test "CascadeLayout sizes parity ping-pong atlases and caps the cascade count" {
    const retina: vk.Extent2D = .{ .width = 2324, .height = 1510 };
    const layout = CascadeLayout.compute(retina, testGrid(.medium_8px, 1));
    try std.testing.expectEqual(@as(u32, 8), layout.base_probe_spacing);
    // Probe counts round up per cascade, not to the coarsest cascade's multiple, plus one probe
    // for the edge a sliding grid uncovers.
    try std.testing.expectEqual(@as(u32, 292), layout.probeCount(0).width);
    try std.testing.expectEqual(@as(u32, 190), layout.probeCount(0).height);
    try std.testing.expectEqual(@as(u32, 147), layout.probeCount(1).width);
    try std.testing.expectEqual(@as(u32, 4), layout.probeCount(7).width);
    try std.testing.expectEqual(@as(u32, 3), layout.probeCount(7).height);

    for ([_]u1{ 0, 1 }) |parity| {
        const mask_extent = layout.atlasMaskExtent(parity);
        const radiance_extent = layout.atlasRadianceExtent(parity);
        try std.testing.expectEqual(mask_extent.width * latitude_band_count, radiance_extent.width);
        try std.testing.expectEqual(mask_extent.height, radiance_extent.height);
    }

    // Reach `L0 * (2^C - 1)` must cover 2/3 of the diagonal (~1848 px): 8 px * 255 at C = 8.
    try std.testing.expectEqual(@as(u32, 8), layout.cascadeCount(1.0));
    const coarse = CascadeLayout.compute(retina, testGrid(.coarse_16px, 1));
    try std.testing.expectEqual(@as(u32, 7), coarse.cascadeCount(1.0));
    // Long intervals need fewer cascades (128 px * 15 = 1920 px); tiny ones hit the cap.
    try std.testing.expectEqual(@as(u32, 4), coarse.cascadeCount(8.0));
    try std.testing.expectEqual(cascade_count_max, layout.cascadeCount(0.25));
    // The default 16 px interval must not pay for a cascade that only adds the last 2% of reach.
    const default_scale = (GI3D{}).cascade_zero_distance_scale;
    const hd: vk.Extent2D = .{ .width = 1280, .height = 720 };
    const qhd: vk.Extent2D = .{ .width = 2560, .height = 1440 };
    const hd_layout = CascadeLayout.compute(hd, testGrid(.medium_8px, 1));
    const qhd_layout = CascadeLayout.compute(qhd, testGrid(.medium_8px, 1));
    try std.testing.expectEqual(@as(u32, 6), hd_layout.cascadeCount(default_scale));
    try std.testing.expectEqual(@as(u32, 7), qhd_layout.cascadeCount(default_scale));

    try std.testing.expect(layout.matchesAllocation(CascadeLayout.compute(
        .{ .width = 2322, .height = 1509 },
        testGrid(.medium_8px, 1),
    )));
    try std.testing.expect(!layout.matchesAllocation(coarse));
}

fn testTopDownView(target: Vec3) View3D {
    const eye = target.add(Vec3.init(0.0, 14.0, 9.0));
    const view_matrix = Mat4.lookAt(eye, target, Vec3.init(0.0, 1.0, 0.0));
    const field_of_view_y_radians = 38.0 * std.math.pi / 180.0;
    const projection_matrix =
        Mat4.perspectiveVulkan(field_of_view_y_radians, 16.0 / 9.0, 0.1, 200.0);
    return .{
        .view_matrix = view_matrix,
        .projection_matrix = projection_matrix,
        .view_projection = projection_matrix.mul(view_matrix),
        .camera_position = eye,
        .projection = .perspective,
        .clip_near = 0.1,
        .clip_far = 200.0,
    };
}

test "ProbeGridPan follows the ground under a camera pan and wraps offsets per spacing" {
    const extent: vk.Extent2D = .{ .width = 1280, .height = 720 };
    var pan: ProbeGridPan = .{};
    pan.update(&testTopDownView(Vec3.init(0.0, 0.0, 0.0)), extent);
    // The first frame has nothing to compare against.
    try std.testing.expectEqual(@as(f32, 0.0), pan.accumulated_pixels[0]);
    try std.testing.expectEqual(@as(f32, 0.0), pan.accumulated_pixels[1]);

    // Panning right moves the scene left on screen, by the pin's pixel displacement.
    const before = testTopDownView(Vec3.init(0.0, 0.0, 0.0));
    const after = testTopDownView(Vec3.init(0.5, 0.0, 0.0));
    const pin = Vec3.init(0.0, 0.0, 0.0);
    const expected_x = ProbeGridPan.projectToPixels(&after.view_projection, pin, extent).?[0] -
        ProbeGridPan.projectToPixels(&before.view_projection, pin, extent).?[0];
    try std.testing.expect(expected_x < -1.0);
    pan.update(&after, extent);
    try std.testing.expectApproxEqAbs(
        @mod(expected_x, ProbeGridPan.wrap_pixels),
        pan.accumulated_pixels[0],
        1e-2,
    );
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), pan.accumulated_pixels[1], 1e-3);

    // Offsets are the whole accumulated pixels modulo each power-of-two spacing.
    pan.accumulated_pixels = .{ 4095.75, 37.5 };
    try std.testing.expectEqual([2]i32{ 7, 5 }, pan.offsetPixels(8));
    try std.testing.expectEqual([2]i32{ 15, 5 }, pan.offsetPixels(16));
    try std.testing.expectEqual([2]i32{ 2047, 37 }, pan.offsetPixels(2048));

    // A camera looking above the horizon pins a point along its view ray instead.
    var sky_view = testTopDownView(Vec3.init(0.0, 0.0, 0.0));
    sky_view.view_matrix = Mat4.lookAt(
        Vec3.init(0.0, 2.0, 0.0),
        Vec3.init(0.0, 3.0, -10.0),
        Vec3.init(0.0, 1.0, 0.0),
    );
    sky_view.camera_position = Vec3.init(0.0, 2.0, 0.0);
    const sky_pin = ProbeGridPan.pinPoint(&sky_view);
    try std.testing.expect(sky_pin.y > 2.0);
    try std.testing.expect(sky_pin.z < -9.0);
}

test "IrradianceHistory depth plane measures distance along the camera's forward axis" {
    const target = Vec3.init(3.0, 0.0, -2.0);
    const view = testTopDownView(target);
    const history: IrradianceHistory = .{
        .view_matrix = view.view_matrix,
        .view_projection = view.view_projection,
    };
    const plane = history.depthPlane();
    const forward = target.sub(view.camera_position).normalize();
    // Sideways motion keeps the depth; a perspective camera's clip `w` must agree with it.
    const sideways = Vec3.init(1.0, 0.0, 0.0);
    for ([_]f32{ 0.5, 7.0, 40.0 }) |depth| {
        const point = view.camera_position.add(forward.scale(depth)).add(sideways.scale(2.0));
        const measured = plane[0] * point.x + plane[1] * point.y + plane[2] * point.z + plane[3];
        const clip = history.view_projection.mulVec4(.{ point.x, point.y, point.z, 1.0 });
        try std.testing.expectApproxEqAbs(depth, measured, 1e-4);
        try std.testing.expectApproxEqAbs(clip[3], measured, 1e-4);
    }
}

test "DownsampledScene pads one coarsest texel and aligns mip 0 for clean 4x4 reduction" {
    // Mip 0 (2x2) is padded by 2 half-texels (one 4x4 mip-1 texel) and rounded up to an even
    // size so mip 1 divides cleanly by 2 without UV drift.
    const tiny = DownsampledScene.extentForScreen(.{ .width = 1, .height = 1 });
    try std.testing.expectEqual(@as(u32, 4), tiny.width);
    try std.testing.expectEqual(@as(u32, 4), tiny.height);

    const odd = DownsampledScene.extentForScreen(.{ .width = 1281, .height = 719 });
    try std.testing.expectEqual(@as(u32, 644), odd.width);
    try std.testing.expectEqual(@as(u32, 362), odd.height);

    const hd = DownsampledScene.extentForScreen(.{ .width = 1280, .height = 720 });
    try std.testing.expectEqual(@as(u32, 642), hd.width);
    try std.testing.expectEqual(@as(u32, 362), hd.height);
}

test "ProbeGridPan downsample offset follows the scene modulo one coarsest texel" {
    var pan: ProbeGridPan = .{};
    try std.testing.expectEqual([2]i32{ 0, 0 }, pan.downsampleOffsetPixels());
    pan.accumulated_pixels = .{ 1.5, 4095.0 };
    // Scene moved +1 px in x and +3 px (mod 4) in y: shift drops mod 4 so 4x4 blocks stay pinned.
    try std.testing.expectEqual([2]i32{ 3, 1 }, pan.downsampleOffsetPixels());
    pan.accumulated_pixels = .{ 16.0, 33.0 };
    try std.testing.expectEqual([2]i32{ 0, 3 }, pan.downsampleOffsetPixels());
}

test "CascadeMarchPlan preserves 1 px reference, grows long C0, and bounds upper cascades" {
    const Kind = CascadeMarchPlan.TracePipelineKind;
    // Reference mode (`march_step_pixels_max = 1`) marches every cascade at full resolution.
    const ref_c0 = CascadeMarchPlan.compute(0, 32.0, 1, 0);
    try std.testing.expectEqual(Kind.full_resolution, ref_c0.pipeline);
    try std.testing.expectEqual(@as(u32, 32), ref_c0.step_count);
    const ref_c3 = CascadeMarchPlan.compute(3, 256.0, 1, 0);
    try std.testing.expectEqual(Kind.full_resolution, ref_c3.pipeline);
    try std.testing.expectEqual(@as(u32, 256), ref_c3.step_count);

    // Short C0 (`<= 4 px`) stays pure full-res; long C0 switches to growing steps.
    const short_c0 = CascadeMarchPlan.compute(0, 4.0, 4, 0);
    try std.testing.expectEqual(Kind.full_resolution, short_c0.pipeline);
    const long_c0_fine = CascadeMarchPlan.compute(0, 32.0, 4, 0);
    try std.testing.expectEqual(Kind.zero_growing, long_c0_fine.pipeline);
    try std.testing.expectEqual(@as(u32, 4), long_c0_fine.step_pixels);
    const long_c0_fast = CascadeMarchPlan.compute(0, 32.0, 16, 0);
    try std.testing.expectEqual(Kind.zero_growing, long_c0_fast.pipeline);
    try std.testing.expectEqual(@as(u32, 8), long_c0_fast.step_pixels);

    // Upper cascades cap steps instead of multiplying with `L0`.
    const c1_fine = CascadeMarchPlan.compute(1, 64.0, 4, 0);
    try std.testing.expectEqual(Kind.half_resolution, c1_fine.pipeline);
    try std.testing.expectEqual(@as(u32, 16), c1_fine.step_count);
    const c4_fast = CascadeMarchPlan.compute(4, 512.0, 16, 0);
    try std.testing.expectEqual(Kind.half_resolution, c4_fast.pipeline);
    try std.testing.expectEqual(@as(u32, 8), c4_fast.step_count);
}
