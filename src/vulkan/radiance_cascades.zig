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
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const HostBuffer = resources.HostBuffer;
const LinearClampSampler = resources.LinearClampSampler;
const makeColorImageBarrier = resources.makeColorImageBarrier;
const makeImageBarrier = resources.makeImageBarrier;

const Self = @This();

// TODO(offscreen-gi): Emitters that scroll outside the screen frustum pop out of screen-space GI.
// Revisit once real ARPG levels exist: either render offscreen 3D targets with a ~15% overscan
// margin cropped in `tonemap.slang` (keep all offscreen passes parameterized by explicit
// `extent: vk.Extent2D`, not `swapchain.extent`), or add a texel-snapped top-down 2.5D world
// emissive/height capture around the player.

atlases: CascadeAtlases,
radiance_pyramid: RadiancePyramid,
linear_clamp_sampler: LinearClampSampler,
history: HistoryBuffers,
pipelines: RadianceCascadesPipelines,
uniform_buffers: [frames_in_flight_max]HostBuffer,
active_probe_spacing: GIProbeSpacing,
previous_view_matrix: Mat4 = Mat4.identity,
previous_view_projection: Mat4 = Mat4.identity,
history_valid: bool = false,
history_write_index: u1 = 0,

pub const format: vk.Format = .r16g16b16a16_sfloat;
pub const normal_history_format: vk.Format = .r8g8b8a8_snorm;
pub const frames_in_flight_max: u32 = 2;
pub const workgroup_size: u32 = 8;
pub const cascade_count: u32 = 5;
pub const base_angular_dim: u32 = 4;

pub const gbuffer_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};
pub const hiz_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};
pub const hdr_read_stage: vk.PipelineStageFlags2 = .{ .compute_shader = true };

/// Optional GPU timestamp queries separating the prefiltered radiance pyramid build + 5-cascade
/// trace/merge loop, half-resolution temporal gather, and fullscreen additive upsample inside
/// `recordPass`.
pub const PassTimestamps = struct {
    query_pool: vk.QueryPool = .null,
    after_trace_query: u32 = 0,
    after_gather_query: u32 = 0,
};

pub const PassInputs = struct {
    hdr_image: *const GPUImage,
    hiz_view: vk.ImageView,
    hiz_mip_count: u32,
    normal_roughness_view: vk.ImageView,
    albedo_ao_view: vk.ImageView,
    frame_index: u32,
    view: View3D,
    lighting: Lighting3D,
    gi: GI3D,
    debug_irradiance_only: bool,
    pass_timestamps: PassTimestamps = .{},
};

pub const InitError =
    CascadeAtlases.InitError ||
    RadiancePyramid.InitError ||
    LinearClampSampler.InitError ||
    HistoryBuffers.InitError ||
    RadianceCascadesPipelines.InitError ||
    HostBuffer.InitError;
pub const SwapchainError = RadiancePyramid.InitError;
pub const ResizeError = CascadeAtlases.InitError || vk.DeviceWrapper.DeviceWaitIdleError;

const shader_bytes align(@alignOf(u32)) = @embedFile("radiance_cascades_shader").*;
const push_constant_size_max: u32 = 128;
const fullscreen_triangle_vertex_count: u32 = 3;

// 16-byte-aligned scalar-layout match for `struct GIUniforms` in `radiance_cascades.slang`.
const GIUniforms = extern struct {
    view_matrix: Mat4,
    inverse_view_matrix: Mat4,
    projection_matrix: Mat4,
    previous_view_matrix: Mat4,
    previous_view_projection: Mat4,
    sky_ambient: [3]f32,
    clip_near: f32,
    ground_ambient: [3]f32,
    clip_far: f32,
    screen_extent: [2]u32,
    history_extent: [2]u32,
    atlas_extent: [2]u32,
    cascade0_probe_count: [2]u32,
    base_probe_spacing: u32,
    hiz_mip_count: u32,
    gi_intensity: f32,
    surface_thickness: f32,
    max_bounce_radiance: f32,
    is_orthographic: u32,
    debug_irradiance_only: u32,
    history_valid: u32,
    temporal_blend_alpha: f32,
    radiance_mip_count: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

// Scalar-layout match for `struct DownsamplePushConstants` in `radiance_cascades.slang`.
const DownsamplePushConstants = extern struct {
    source_extent: [2]u32,
    target_extent: [2]u32,
    is_first_pass: u32,
};

// Scalar-layout match for `struct CascadePushConstants` in `radiance_cascades.slang`.
const CascadePushConstants = extern struct {
    cascade_index: u32,
    probe_count_x: u32,
    probe_count_y: u32,
    probe_spacing: u32,
    angular_dim: u32,
    t_start: f32,
    t_end: f32,
    is_top_cascade: u32,
};

const AtlasLayout = struct {
    screen_extent: vk.Extent2D,
    atlas_extent: vk.Extent2D,
    base_probe_spacing: u32,
    coarse_probe_count: vk.Extent2D,

    fn compute(screen_extent: vk.Extent2D, probe_spacing: GIProbeSpacing) AtlasLayout {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        assert(screen_extent.width <= GPUImage.dimension_max);
        assert(screen_extent.height <= GPUImage.dimension_max);

        const base_spacing = probe_spacing.resolvePixels(screen_extent.height);
        assert(base_spacing == 4 or base_spacing == 8 or base_spacing == 16);
        const cascade_shift: u5 = @intCast(cascade_count - 1);
        const max_spacing = base_spacing << cascade_shift;
        const coarse_width = @divCeil(screen_extent.width, max_spacing);
        const coarse_height = @divCeil(screen_extent.height, max_spacing);
        const max_angular_dim = base_angular_dim << cascade_shift;
        const atlas_width = coarse_width * max_angular_dim;
        const atlas_height = coarse_height * max_angular_dim;
        assert(atlas_width > 0);
        assert(atlas_height > 0);
        assert(atlas_width <= GPUImage.dimension_max);
        assert(atlas_height <= GPUImage.dimension_max);

        return .{
            .screen_extent = screen_extent,
            .atlas_extent = .{ .width = atlas_width, .height = atlas_height },
            .base_probe_spacing = base_spacing,
            .coarse_probe_count = .{ .width = coarse_width, .height = coarse_height },
        };
    }

    fn matchesAllocation(self: AtlasLayout, other: AtlasLayout) bool {
        return self.atlas_extent.width == other.atlas_extent.width and
            self.atlas_extent.height == other.atlas_extent.height and
            self.base_probe_spacing == other.base_probe_spacing;
    }

    fn matchesScreenExtent(self: AtlasLayout, other: AtlasLayout) bool {
        return self.screen_extent.width == other.screen_extent.width and
            self.screen_extent.height == other.screen_extent.height;
    }

    fn probeCountForCascade(self: AtlasLayout, cascade_index: u32) vk.Extent2D {
        assert(cascade_index < cascade_count);
        const shift: u5 = @intCast(cascade_count - 1 - cascade_index);
        return .{
            .width = self.coarse_probe_count.width << shift,
            .height = self.coarse_probe_count.height << shift,
        };
    }
};

/// Ping-pong pair of `r16g16b16a16_sfloat` cascade atlases shared across all 5 cascades.
/// Evaluated top-down (`4 -> 0`), each cascade reads the previously merged coarse atlas while
/// writing into the alternate target.
const CascadeAtlases = struct {
    cascade_a: GPUImage = .{},
    cascade_b: GPUImage = .{},
    layout: AtlasLayout = undefined,

    const InitError = GPUImage.InitError;

    fn init(device: *const Device, layout: AtlasLayout) CascadeAtlases.InitError!CascadeAtlases {
        assert(device.surface != .null);
        assert(layout.atlas_extent.width > 0);
        assert(layout.atlas_extent.height > 0);

        var cascade_a = try createStorageSampledImage(device, layout.atlas_extent, format);
        errdefer cascade_a.deinit(device);

        const cascade_b = try createStorageSampledImage(device, layout.atlas_extent, format);
        return .{
            .cascade_a = cascade_a,
            .cascade_b = cascade_b,
            .layout = layout,
        };
    }

    fn deinit(self: *CascadeAtlases, device: *const Device) void {
        assert(self.cascade_a.image != .null);
        assert(self.cascade_b.image != .null);

        self.cascade_b.deinit(device);
        self.cascade_a.deinit(device);
        self.* = .{};

        assert(self.cascade_a.image == .null);
        assert(self.cascade_b.image == .null);
    }

    fn logSummary(self: *const CascadeAtlases) void {
        self.cascade_a.logSummary("3D Radiance Cascades atlas A");
        self.cascade_b.logSummary("3D Radiance Cascades atlas B");
    }
};

/// Prefiltered half-resolution-to-1/16 `r16g16b16a16_sfloat` radiance pyramid built from
/// `hdr_image` each frame so coarse Cascades 1..4 sample smooth angular-cone-matched radiance
/// without adding `.storage` to `hdr_image`.
const RadiancePyramid = struct {
    image: GPUImage = .{},
    mip_views: [mip_count_max]vk.ImageView = @splat(.null),
    mip_extents: [mip_count_max]vk.Extent2D = @splat(.{ .width = 0, .height = 0 }),
    mip_count: u32 = 0,

    const mip_count_max: u32 = 4;

    const InitError = GPUImage.InitError || vk.DeviceWrapper.CreateImageViewError;

    fn baseExtentForScreen(screen_extent: vk.Extent2D) vk.Extent2D {
        assert(screen_extent.width > 0);
        assert(screen_extent.height > 0);
        return .{
            .width = @max(1, @divTrunc(screen_extent.width, 2)),
            .height = @max(1, @divTrunc(screen_extent.height, 2)),
        };
    }

    fn init(
        device: *const Device,
        screen_extent: vk.Extent2D,
    ) RadiancePyramid.InitError!RadiancePyramid {
        assert(device.surface != .null);
        const base_extent = baseExtentForScreen(screen_extent);
        const mip_count = @min(
            mip_count_max,
            GPUImage.calculateMipLevels(base_extent.width, base_extent.height),
        );
        assert(mip_count >= 1);
        assert(mip_count <= mip_count_max);

        var image = try GPUImage.init(device, .{
            .width = base_extent.width,
            .height = base_extent.height,
            .mip_levels = mip_count,
            .format = format,
            .usage = .{ .storage = true, .sampled = true },
            .aspect_mask = .{ .color = true },
        });
        errdefer image.deinit(device);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        var mip_views: [mip_count_max]vk.ImageView = @splat(.null);
        var mip_extents: [mip_count_max]vk.Extent2D = @splat(.{ .width = 0, .height = 0 });
        var views_initialized: u32 = 0;
        errdefer {
            var view_index = views_initialized;
            while (view_index > 0) {
                view_index -= 1;
                vk_device.destroyImageView(
                    logical_device,
                    mip_views[@as(usize, view_index)],
                    null,
                );
            }
        }

        var mip_width = base_extent.width;
        var mip_height = base_extent.height;
        var mip_index: u32 = 0;
        while (mip_index < mip_count) : (mip_index += 1) {
            const view = try vk_device.createImageView(logical_device, &.{
                .image = image.image,
                .view_type = .@"2d",
                .format = format,
                .components = .{ .r = .identity, .g = .identity, .b = .identity, .a = .identity },
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = mip_index,
                    .level_count = 1,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
            }, null);
            assert(view != .null);
            mip_views[@as(usize, mip_index)] = view;
            mip_extents[@as(usize, mip_index)] = .{ .width = mip_width, .height = mip_height };
            views_initialized += 1;

            mip_width = @max(1, mip_width >> 1);
            mip_height = @max(1, mip_height >> 1);
        }

        assert(views_initialized == mip_count);
        return .{
            .image = image,
            .mip_views = mip_views,
            .mip_extents = mip_extents,
            .mip_count = mip_count,
        };
    }

    fn deinit(self: *RadiancePyramid, device: *const Device) void {
        assert(self.mip_count >= 1);
        assert(self.mip_count <= mip_count_max);
        assert(self.image.image != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        var mip_index = self.mip_count;
        while (mip_index > 0) {
            mip_index -= 1;
            const view = self.mip_views[@as(usize, mip_index)];
            assert(view != .null);
            vk_device.destroyImageView(logical_device, view, null);
        }
        self.image.deinit(device);
        self.* = .{};

        assert(self.mip_count == 0);
        assert(self.image.image == .null);
    }

    fn logSummary(self: *const RadiancePyramid) void {
        self.image.logSummary("3D Radiance Cascades prefiltered radiance pyramid");
    }
};

/// Half-resolution ping-pong temporal irradiance history buffers (`.rgb = accumulated irradiance`,
/// `.a = linear view-space depth`) paired with signed world-normal history (`r8g8b8a8_snorm`) for
/// temporal disocclusion rejection and sharp full-resolution bilateral upsampling.
const HistoryBuffers = struct {
    images: [2]GPUImage = .{ .{}, .{} },
    normal_images: [2]GPUImage = .{ .{}, .{} },
    extent: vk.Extent2D = .{ .width = 0, .height = 0 },

    const InitError = GPUImage.InitError;

    fn halfExtentForScreen(screen_extent: vk.Extent2D) vk.Extent2D {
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
    ) HistoryBuffers.InitError!HistoryBuffers {
        assert(device.surface != .null);
        const extent = halfExtentForScreen(screen_extent);

        var image_a = try createStorageSampledImage(device, extent, format);
        errdefer image_a.deinit(device);

        var image_b = try createStorageSampledImage(device, extent, format);
        errdefer image_b.deinit(device);

        var normal_a = try createStorageSampledImage(device, extent, normal_history_format);
        errdefer normal_a.deinit(device);

        const normal_b = try createStorageSampledImage(device, extent, normal_history_format);
        return .{
            .images = .{ image_a, image_b },
            .normal_images = .{ normal_a, normal_b },
            .extent = extent,
        };
    }

    fn deinit(self: *HistoryBuffers, device: *const Device) void {
        assert(self.images[0].image != .null);
        assert(self.images[1].image != .null);
        assert(self.normal_images[0].image != .null);
        assert(self.normal_images[1].image != .null);

        self.normal_images[1].deinit(device);
        self.normal_images[0].deinit(device);
        self.images[1].deinit(device);
        self.images[0].deinit(device);
        self.* = .{};

        assert(self.images[0].image == .null);
        assert(self.images[1].image == .null);
        assert(self.normal_images[0].image == .null);
        assert(self.normal_images[1].image == .null);
    }

    fn logSummary(self: *const HistoryBuffers) void {
        self.images[0].logSummary("3D Radiance Cascades history A");
        self.images[1].logSummary("3D Radiance Cascades history B");
        self.normal_images[0].logSummary("3D Radiance Cascades normal history A");
        self.normal_images[1].logSummary("3D Radiance Cascades normal history B");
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

/// Compute pipelines for `downsampleRadianceMain`, `traceMergeMain`, and `gatherTemporalMain`
/// plus two fullscreen graphics pipelines (`upsample_additive` for lit GI compositing,
/// `upsample_replace` for debug view 8) built from one shader module so `hdr_image` stays
/// attachment-only and keeps lossless framebuffer compression.
const RadianceCascadesPipelines = struct {
    downsample_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    downsample_layout: vk.PipelineLayout = .null,
    downsample_radiance: vk.Pipeline = .null,
    trace_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    trace_layout: vk.PipelineLayout = .null,
    trace_merge: vk.Pipeline = .null,
    gather_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    gather_layout: vk.PipelineLayout = .null,
    gather_temporal: vk.Pipeline = .null,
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
    ) RadianceCascadesPipelines.InitError!RadianceCascadesPipelines {
        assert(device.surface != .null);
        assert(hdr_format != .undefined);
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = shader_bytes.len,
            .p_code = @ptrCast(@alignCast(&shader_bytes)),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);
        assert(shader_module != .null);

        const downsample_bindings = [_]vk.DescriptorSetLayoutBinding{
            stageBinding(0, .uniform_buffer, .{ .compute = true }),
            stageBinding(6, .storage_image, .{ .compute = true }),
            stageBinding(10, .sampled_image, .{ .compute = true }),
            stageBinding(11, .sampler, .{ .compute = true }),
        };
        const downsample_descriptor_set_layout = try createPushDescriptorLayout(
            vk_device,
            logical_device,
            &downsample_bindings,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            downsample_descriptor_set_layout,
            null,
        );

        const downsample_set_layouts = [_]vk.DescriptorSetLayout{downsample_descriptor_set_layout};
        const downsample_push_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = @sizeOf(DownsamplePushConstants),
        }};
        const downsample_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = downsample_set_layouts.len,
            .p_set_layouts = &downsample_set_layouts,
            .push_constant_range_count = downsample_push_ranges.len,
            .p_push_constant_ranges = &downsample_push_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, downsample_layout, null);
        assert(downsample_layout != .null);

        const trace_bindings = [_]vk.DescriptorSetLayoutBinding{
            stageBinding(0, .uniform_buffer, .{ .compute = true }),
            stageBinding(1, .sampled_image, .{ .compute = true }),
            stageBinding(2, .sampled_image, .{ .compute = true }),
            stageBinding(4, .sampled_image, .{ .compute = true }),
            stageBinding(5, .sampled_image, .{ .compute = true }),
            stageBinding(6, .storage_image, .{ .compute = true }),
            stageBinding(10, .sampled_image, .{ .compute = true }),
            stageBinding(11, .sampler, .{ .compute = true }),
        };
        const trace_descriptor_set_layout = try createPushDescriptorLayout(
            vk_device,
            logical_device,
            &trace_bindings,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            trace_descriptor_set_layout,
            null,
        );

        const trace_set_layouts = [_]vk.DescriptorSetLayout{trace_descriptor_set_layout};
        const trace_push_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = @sizeOf(CascadePushConstants),
        }};
        const trace_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = trace_set_layouts.len,
            .p_set_layouts = &trace_set_layouts,
            .push_constant_range_count = trace_push_ranges.len,
            .p_push_constant_ranges = &trace_push_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, trace_layout, null);
        assert(trace_layout != .null);

        const gather_bindings = [_]vk.DescriptorSetLayoutBinding{
            stageBinding(0, .uniform_buffer, .{ .compute = true }),
            stageBinding(1, .sampled_image, .{ .compute = true }),
            stageBinding(2, .sampled_image, .{ .compute = true }),
            stageBinding(5, .sampled_image, .{ .compute = true }),
            stageBinding(6, .storage_image, .{ .compute = true }),
            stageBinding(7, .sampled_image, .{ .compute = true }),
            stageBinding(8, .sampled_image, .{ .compute = true }),
            stageBinding(9, .storage_image, .{ .compute = true }),
        };
        const gather_descriptor_set_layout = try createPushDescriptorLayout(
            vk_device,
            logical_device,
            &gather_bindings,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            gather_descriptor_set_layout,
            null,
        );

        const gather_set_layouts = [_]vk.DescriptorSetLayout{gather_descriptor_set_layout};
        const gather_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = gather_set_layouts.len,
            .p_set_layouts = &gather_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, gather_layout, null);
        assert(gather_layout != .null);

        const upsample_bindings = [_]vk.DescriptorSetLayoutBinding{
            stageBinding(0, .uniform_buffer, .{ .fragment = true }),
            stageBinding(1, .sampled_image, .{ .fragment = true }),
            stageBinding(2, .sampled_image, .{ .fragment = true }),
            stageBinding(3, .sampled_image, .{ .fragment = true }),
            stageBinding(7, .sampled_image, .{ .fragment = true }),
            stageBinding(8, .sampled_image, .{ .fragment = true }),
        };
        const upsample_descriptor_set_layout = try createPushDescriptorLayout(
            vk_device,
            logical_device,
            &upsample_bindings,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            upsample_descriptor_set_layout,
            null,
        );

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
            .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "downsampleRadianceMain",
                },
                .layout = downsample_layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "traceMergeMain",
                },
                .layout = trace_layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "gatherTemporalMain",
                },
                .layout = gather_layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var compute_pipelines = [_]vk.Pipeline{ .null, .null, .null };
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
        assert(compute_pipelines[0] != .null);
        assert(compute_pipelines[1] != .null);
        assert(compute_pipelines[2] != .null);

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
        var graphics_pipelines = [_]vk.Pipeline{ .null, .null };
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
        assert(graphics_pipelines[0] != .null);
        assert(graphics_pipelines[1] != .null);

        return .{
            .downsample_descriptor_set_layout = downsample_descriptor_set_layout,
            .downsample_layout = downsample_layout,
            .downsample_radiance = compute_pipelines[0],
            .trace_descriptor_set_layout = trace_descriptor_set_layout,
            .trace_layout = trace_layout,
            .trace_merge = compute_pipelines[1],
            .gather_descriptor_set_layout = gather_descriptor_set_layout,
            .gather_layout = gather_layout,
            .gather_temporal = compute_pipelines[2],
            .upsample_descriptor_set_layout = upsample_descriptor_set_layout,
            .upsample_layout = upsample_layout,
            .upsample_additive = graphics_pipelines[0],
            .upsample_replace = graphics_pipelines[1],
        };
    }

    fn deinit(self: *RadianceCascadesPipelines, device: *const Device) void {
        assert(self.downsample_radiance != .null);
        assert(self.trace_merge != .null);
        assert(self.gather_temporal != .null);
        assert(self.upsample_additive != .null);
        assert(self.upsample_replace != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.upsample_replace, null);
        vk_device.destroyPipeline(logical_device, self.upsample_additive, null);
        vk_device.destroyPipeline(logical_device, self.gather_temporal, null);
        vk_device.destroyPipeline(logical_device, self.trace_merge, null);
        vk_device.destroyPipeline(logical_device, self.downsample_radiance, null);
        vk_device.destroyPipelineLayout(logical_device, self.upsample_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.upsample_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipelineLayout(logical_device, self.gather_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.gather_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipelineLayout(logical_device, self.trace_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.trace_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipelineLayout(logical_device, self.downsample_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.downsample_descriptor_set_layout,
            null,
        );
        self.* = .{};

        assert(self.downsample_radiance == .null);
        assert(self.trace_merge == .null);
        assert(self.gather_temporal == .null);
        assert(self.upsample_additive == .null);
        assert(self.upsample_replace == .null);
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

    fn createPushDescriptorLayout(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        bindings: []const vk.DescriptorSetLayoutBinding,
    ) vk.DeviceWrapper.CreateDescriptorSetLayoutError!vk.DescriptorSetLayout {
        const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .flags = .{ .push_descriptor = true },
            .binding_count = @intCast(bindings.len),
            .p_bindings = bindings.ptr,
        }, null);
        assert(descriptor_set_layout != .null);
        return descriptor_set_layout;
    }
};

comptime {
    assert(shader_bytes.len > 0);
    assert(shader_bytes.len % @sizeOf(u32) == 0);
    assert(workgroup_size > 0);
    assert(cascade_count == 5);
    assert(base_angular_dim == 4);

    assert(@sizeOf(GIUniforms) == 432);
    assert(@offsetOf(GIUniforms, "view_matrix") == 0);
    assert(@offsetOf(GIUniforms, "inverse_view_matrix") == 64);
    assert(@offsetOf(GIUniforms, "projection_matrix") == 128);
    assert(@offsetOf(GIUniforms, "previous_view_matrix") == 192);
    assert(@offsetOf(GIUniforms, "previous_view_projection") == 256);
    assert(@offsetOf(GIUniforms, "sky_ambient") == 320);
    assert(@offsetOf(GIUniforms, "clip_near") == 332);
    assert(@offsetOf(GIUniforms, "ground_ambient") == 336);
    assert(@offsetOf(GIUniforms, "clip_far") == 348);
    assert(@offsetOf(GIUniforms, "screen_extent") == 352);
    assert(@offsetOf(GIUniforms, "history_extent") == 360);
    assert(@offsetOf(GIUniforms, "atlas_extent") == 368);
    assert(@offsetOf(GIUniforms, "cascade0_probe_count") == 376);
    assert(@offsetOf(GIUniforms, "base_probe_spacing") == 384);
    assert(@offsetOf(GIUniforms, "hiz_mip_count") == 388);
    assert(@offsetOf(GIUniforms, "gi_intensity") == 392);
    assert(@offsetOf(GIUniforms, "surface_thickness") == 396);
    assert(@offsetOf(GIUniforms, "max_bounce_radiance") == 400);
    assert(@offsetOf(GIUniforms, "is_orthographic") == 404);
    assert(@offsetOf(GIUniforms, "debug_irradiance_only") == 408);
    assert(@offsetOf(GIUniforms, "history_valid") == 412);
    assert(@offsetOf(GIUniforms, "temporal_blend_alpha") == 416);
    assert(@offsetOf(GIUniforms, "radiance_mip_count") == 420);

    assert(@sizeOf(DownsamplePushConstants) == 20);
    assert(@sizeOf(DownsamplePushConstants) <= push_constant_size_max);
    assert(@sizeOf(DownsamplePushConstants) % 4 == 0);
    assert(@offsetOf(DownsamplePushConstants, "source_extent") == 0);
    assert(@offsetOf(DownsamplePushConstants, "target_extent") == 8);
    assert(@offsetOf(DownsamplePushConstants, "is_first_pass") == 16);

    assert(@sizeOf(CascadePushConstants) == 32);
    assert(@sizeOf(CascadePushConstants) <= push_constant_size_max);
    assert(@sizeOf(CascadePushConstants) % 4 == 0);
    assert(@offsetOf(CascadePushConstants, "cascade_index") == 0);
    assert(@offsetOf(CascadePushConstants, "probe_count_x") == 4);
    assert(@offsetOf(CascadePushConstants, "probe_count_y") == 8);
    assert(@offsetOf(CascadePushConstants, "probe_spacing") == 12);
    assert(@offsetOf(CascadePushConstants, "angular_dim") == 16);
    assert(@offsetOf(CascadePushConstants, "t_start") == 20);
    assert(@offsetOf(CascadePushConstants, "t_end") == 24);
    assert(@offsetOf(CascadePushConstants, "is_top_cascade") == 28);
}

pub fn init(device: *const Device, hdr_format: vk.Format, extent: vk.Extent2D) InitError!Self {
    assert(device.surface != .null);
    assert(device.selected_device.supports_compute_on_graphics_queue);
    assert(hdr_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);

    // Vulkan 1.4 guarantees `storage_image` and `sampled_image` support for both
    // `r16g16b16a16_sfloat` and `r8g8b8a8_snorm`.
    const format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
        device.selected_device.handle,
        format,
    );
    const format_features = format_properties.optimal_tiling_features;
    assert(format_features.storage_image);
    assert(format_features.sampled_image);
    assert(format_features.sampled_image_filter_linear);

    const normal_format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
        device.selected_device.handle,
        normal_history_format,
    );
    const normal_format_features = normal_format_properties.optimal_tiling_features;
    assert(normal_format_features.storage_image);
    assert(normal_format_features.sampled_image);

    const default_spacing: GIProbeSpacing = (GI3D{}).probe_spacing;
    const layout = AtlasLayout.compute(extent, default_spacing);

    var atlases = try CascadeAtlases.init(device, layout);
    errdefer atlases.deinit(device);

    var radiance_pyramid = try RadiancePyramid.init(device, extent);
    errdefer radiance_pyramid.deinit(device);

    var linear_clamp_sampler = try LinearClampSampler.init(device);
    errdefer linear_clamp_sampler.deinit(device);

    var history = try HistoryBuffers.init(device, extent);
    errdefer history.deinit(device);

    var pipelines = try RadianceCascadesPipelines.init(device, hdr_format);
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

    atlases.logSummary();
    radiance_pyramid.logSummary();
    history.logSummary();
    return .{
        .atlases = atlases,
        .radiance_pyramid = radiance_pyramid,
        .linear_clamp_sampler = linear_clamp_sampler,
        .history = history,
        .pipelines = pipelines,
        .uniform_buffers = uniform_buffers,
        .active_probe_spacing = default_spacing,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.atlases.cascade_a.image != .null);
    assert(self.radiance_pyramid.image.image != .null);
    assert(self.linear_clamp_sampler.handle != .null);
    assert(self.history.images[0].image != .null);
    assert(self.pipelines.trace_merge != .null);

    var buffer_index: u32 = frames_in_flight_max;
    while (buffer_index > 0) {
        buffer_index -= 1;
        self.uniform_buffers[@as(usize, buffer_index)].deinit(device);
    }
    self.pipelines.deinit(device);
    self.history.deinit(device);
    self.linear_clamp_sampler.deinit(device);
    self.radiance_pyramid.deinit(device);
    self.atlases.deinit(device);
    self.* = undefined;
}

/// Discards temporal irradiance history so the next active GI frame starts fresh without
/// reprojecting stale frames after toggling GI off/on or switching away from lit/GI views.
pub fn markHistoryInvalid(self: *Self) void {
    self.history_valid = false;
}

/// Atomically rebuilds the cascade atlases, prefiltered radiance pyramid, and half-resolution
/// history buffers when the swapchain extent changes. Caller must already have drained the GPU via
/// `deviceWaitIdle`.
pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
) SwapchainError!void {
    assert(device.surface != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);

    const desired_layout = AtlasLayout.compute(extent, self.active_probe_spacing);
    const desired_pyramid = RadiancePyramid.baseExtentForScreen(extent);
    const desired_history = HistoryBuffers.halfExtentForScreen(extent);
    const screen_changed = !desired_layout.matchesScreenExtent(self.atlases.layout);
    const atlases_match = desired_layout.matchesAllocation(self.atlases.layout);
    const pyramid_match = desired_pyramid.width == self.radiance_pyramid.image.width and
        desired_pyramid.height == self.radiance_pyramid.image.height;
    const history_match = desired_history.width == self.history.extent.width and
        desired_history.height == self.history.extent.height;
    if (atlases_match and pyramid_match and history_match) {
        self.atlases.layout = desired_layout;
        if (screen_changed) {
            self.history_valid = false;
            self.history_write_index = 0;
        }
        return;
    }

    var replacement_atlases: ?CascadeAtlases = null;
    if (!atlases_match) {
        replacement_atlases = try CascadeAtlases.init(device, desired_layout);
    }
    errdefer if (replacement_atlases) |*replacement| replacement.deinit(device);

    var replacement_pyramid: ?RadiancePyramid = null;
    if (!pyramid_match) {
        replacement_pyramid = try RadiancePyramid.init(device, extent);
    }
    errdefer if (replacement_pyramid) |*replacement| replacement.deinit(device);

    var replacement_history: ?HistoryBuffers = null;
    if (!history_match) {
        replacement_history = try HistoryBuffers.init(device, extent);
    }

    if (replacement_atlases) |replacement| {
        self.atlases.deinit(device);
        self.atlases = replacement;
        self.atlases.logSummary();
    } else {
        self.atlases.layout = desired_layout;
    }
    if (replacement_pyramid) |replacement| {
        self.radiance_pyramid.deinit(device);
        self.radiance_pyramid = replacement;
        self.radiance_pyramid.logSummary();
    }
    if (replacement_history) |replacement| {
        self.history.deinit(device);
        self.history = replacement;
        self.history.logSummary();
    }
    self.history_valid = false;
    self.history_write_index = 0;
}

/// Lazily recreates the ping-pong cascade atlases when `gi.probe_spacing` resolves to a different
/// grid than currently allocated. Allocates replacements before freeing old images on OOM.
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

    const desired = AtlasLayout.compute(extent, gi.probe_spacing);
    if (desired.matchesAllocation(self.atlases.layout)) {
        self.atlases.layout = desired;
        self.active_probe_spacing = gi.probe_spacing;
        return;
    }

    try device.vk_device.deviceWaitIdle(device.logical_device);

    const replacement = try CascadeAtlases.init(device, desired);
    self.atlases.deinit(device);
    self.atlases = replacement;
    self.active_probe_spacing = gi.probe_spacing;
    self.history_valid = false;
    self.atlases.logSummary();
}

pub fn activeProbeSpacing(self: *const Self) GIProbeSpacing {
    return self.active_probe_spacing;
}

pub fn rejectionReasonFromError(err: ResizeError) Renderer.GIRejectionReason {
    return switch (err) {
        error.OutOfHostMemory, error.OutOfDeviceMemory => .out_of_memory,
        else => .device_error,
    };
}

/// Runs all 5 top-down Radiance Cascades (`4 -> 0`), half-resolution world-reprojected temporal
/// accumulation, and a fullscreen additive fragment pass onto `inputs.hdr_image`. Expects and
/// leaves `inputs.hdr_image` in `.color_attachment_optimal` so it needs no `.storage` usage.
pub fn recordPass(
    self: *Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    inputs: PassInputs,
) void {
    const hdr_image = inputs.hdr_image;
    const hiz_view = inputs.hiz_view;
    const hiz_mip_count = inputs.hiz_mip_count;
    const normal_roughness_view = inputs.normal_roughness_view;
    const albedo_ao_view = inputs.albedo_ao_view;
    const frame_index = inputs.frame_index;
    const view = inputs.view;
    const lighting = inputs.lighting;
    const gi = inputs.gi;
    const debug_irradiance_only = inputs.debug_irradiance_only;
    const pass_timestamps = inputs.pass_timestamps;

    assert(self.atlases.cascade_a.image != .null);
    assert(self.atlases.cascade_b.image != .null);
    assert(self.radiance_pyramid.image.image != .null);
    assert(self.radiance_pyramid.mip_count >= 1);
    assert(self.linear_clamp_sampler.handle != .null);
    assert(self.history.images[0].image != .null);
    assert(self.history.images[1].image != .null);
    assert(self.history.normal_images[0].image != .null);
    assert(self.history.normal_images[1].image != .null);
    assert(self.pipelines.downsample_radiance != .null);
    assert(self.pipelines.trace_merge != .null);
    assert(self.pipelines.gather_temporal != .null);
    assert(self.pipelines.upsample_additive != .null);
    assert(self.pipelines.upsample_replace != .null);
    assert(hdr_image.image != .null);
    assert(hdr_image.view != .null);
    assert(hdr_image.width == self.atlases.layout.screen_extent.width);
    assert(hdr_image.height == self.atlases.layout.screen_extent.height);
    assert(hiz_view != .null);
    assert(hiz_mip_count >= 1);
    assert(normal_roughness_view != .null);
    assert(albedo_ao_view != .null);
    assert(frame_index < frames_in_flight_max);
    assert(gi.enabled);
    if (pass_timestamps.query_pool != .null) {
        assert(pass_timestamps.after_trace_query < pass_timestamps.after_gather_query);
    }

    const vk_device = device.vk_device;
    const layout = self.atlases.layout;
    const cascade0_probes = layout.probeCountForCascade(0);
    const inverse_view_matrix = invertRigidViewMatrix(view.view_matrix, view.camera_position);

    const uniform_buffer = &self.uniform_buffers[@as(usize, frame_index)];
    const uniform_slice = uniform_buffer.mappedSlice(GIUniforms, 1);
    uniform_slice[0] = .{
        .view_matrix = view.view_matrix,
        .inverse_view_matrix = inverse_view_matrix,
        .projection_matrix = view.projection_matrix,
        .previous_view_matrix = self.previous_view_matrix,
        .previous_view_projection = self.previous_view_projection,
        .sky_ambient = lighting.sky_ambient.toArray(),
        .clip_near = view.clip_near,
        .ground_ambient = lighting.ground_ambient.toArray(),
        .clip_far = view.clip_far,
        .screen_extent = .{ layout.screen_extent.width, layout.screen_extent.height },
        .history_extent = .{ self.history.extent.width, self.history.extent.height },
        .atlas_extent = .{ layout.atlas_extent.width, layout.atlas_extent.height },
        .cascade0_probe_count = .{ cascade0_probes.width, cascade0_probes.height },
        .base_probe_spacing = layout.base_probe_spacing,
        .hiz_mip_count = hiz_mip_count,
        .gi_intensity = gi.intensity,
        .surface_thickness = gi.surface_thickness_meters,
        .max_bounce_radiance = gi.max_bounce_radiance,
        .is_orthographic = @intFromBool(view.projection == .orthographic),
        .debug_irradiance_only = @intFromBool(debug_irradiance_only),
        .history_valid = @intFromBool(self.history_valid),
        .temporal_blend_alpha = gi.temporal_blend_alpha,
        .radiance_mip_count = self.radiance_pyramid.mip_count,
    };

    var target_cascade: *const GPUImage = &self.atlases.cascade_a;
    var source_cascade: *const GPUImage = &self.atlases.cascade_b;
    const current_history: *const GPUImage = &self.history.images[self.history_write_index];
    const previous_history: *const GPUImage = &self.history.images[1 - self.history_write_index];
    const current_normal_history: *const GPUImage =
        &self.history.normal_images[self.history_write_index];
    const previous_normal_history: *const GPUImage =
        &self.history.normal_images[1 - self.history_write_index];

    // Publish `hdr_image` color attachment writes for compute reads, prepare all prefiltered
    // radiance pyramid mips and Cascade 4's target in `.general`, and place the unused ping-pong
    // source in `.shader_read_only_optimal` so the top cascade's push descriptor stays valid.
    const pre_gi_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(hdr_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
        makeImageBarrier(
            self.radiance_pyramid.image.image,
            .{
                .aspect_mask = .{ .color = true },
                .base_mip_level = 0,
                .level_count = self.radiance_pyramid.mip_count,
            },
            .{
                .source_stage_mask = .{ .compute_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_storage_write = true },
                .old_layout = .undefined,
                .new_layout = .general,
            },
        ),
        makeColorImageBarrier(target_cascade.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_storage_write = true },
            .old_layout = .undefined,
            .new_layout = .general,
        }),
        makeColorImageBarrier(source_cascade.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .undefined,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_gi_barriers.len,
        .p_image_memory_barriers = &pre_gi_barriers,
    });

    const uniform_buffer_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = uniform_buffer.handle,
        .offset = 0,
        .range = @sizeOf(GIUniforms),
    }};
    const hiz_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = hiz_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const normal_roughness_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = normal_roughness_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const hdr_read_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = hdr_image.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const sampler_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = self.linear_clamp_sampler.handle,
        .image_view = .null,
        .image_layout = .undefined,
    }};

    // --- 0. Build prefiltered radiance pyramid (`hdr_image` -> mip 0..mip_count-1) ---
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.downsample_radiance);
    var radiance_mip: u32 = 0;
    while (radiance_mip < self.radiance_pyramid.mip_count) : (radiance_mip += 1) {
        const source_view = if (radiance_mip == 0)
            hdr_image.view
        else
            self.radiance_pyramid.mip_views[@as(usize, radiance_mip - 1)];
        const source_extent = if (radiance_mip == 0)
            layout.screen_extent
        else
            self.radiance_pyramid.mip_extents[@as(usize, radiance_mip - 1)];
        const target_view = self.radiance_pyramid.mip_views[@as(usize, radiance_mip)];
        const target_extent = self.radiance_pyramid.mip_extents[@as(usize, radiance_mip)];

        const downsample_source_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = source_view,
            .image_layout = .shader_read_only_optimal,
        }};
        const downsample_target_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = target_view,
            .image_layout = .general,
        }};
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.downsample_layout,
            0,
            &.{
                .{
                    .dst_set = .null,
                    .dst_binding = 0,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .uniform_buffer,
                    .p_buffer_info = &uniform_buffer_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 6,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .storage_image,
                    .p_image_info = &downsample_target_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 10,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &downsample_source_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 11,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampler,
                    .p_image_info = &sampler_infos,
                },
            },
        );

        const downsample_push: DownsamplePushConstants = .{
            .source_extent = .{ source_extent.width, source_extent.height },
            .target_extent = .{ target_extent.width, target_extent.height },
            .is_first_pass = @intFromBool(radiance_mip == 0),
        };
        vk_device.cmdPushConstants(
            command_buffer,
            self.pipelines.downsample_layout,
            .{ .compute = true },
            0,
            @sizeOf(DownsamplePushConstants),
            std.mem.asBytes(&downsample_push),
        );

        const mip_groups_x = @divCeil(target_extent.width, workgroup_size);
        const mip_groups_y = @divCeil(target_extent.height, workgroup_size);
        assert(mip_groups_x > 0);
        assert(mip_groups_y > 0);
        vk_device.cmdDispatch(command_buffer, mip_groups_x, mip_groups_y, 1);

        const mip_to_read = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            self.radiance_pyramid.image.image,
            .{
                .aspect_mask = .{ .color = true },
                .base_mip_level = radiance_mip,
                .level_count = 1,
            },
            .{
                .source_stage_mask = .{ .compute_shader = true },
                .source_access_mask = .{ .shader_storage_write = true },
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .general,
                .new_layout = .shader_read_only_optimal,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = mip_to_read.len,
            .p_image_memory_barriers = &mip_to_read,
        });
    }

    const radiance_pyramid_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = self.radiance_pyramid.image.view,
        .image_layout = .shader_read_only_optimal,
    }};

    // --- 1. Top-down Radiance Cascades trace & merge (`cascade = 4 -> 0`) ---
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.trace_merge);
    const atlas_groups_x = @divCeil(layout.atlas_extent.width, workgroup_size);
    const atlas_groups_y = @divCeil(layout.atlas_extent.height, workgroup_size);
    assert(atlas_groups_x > 0);
    assert(atlas_groups_y > 0);

    var cascade_step: u32 = cascade_count;
    while (cascade_step > 0) {
        cascade_step -= 1;
        const cascade_index = cascade_step;
        const cascade_shift: u5 = @intCast(cascade_index);
        const probe_count = layout.probeCountForCascade(cascade_index);
        const angular_dim = base_angular_dim << cascade_shift;
        assert(probe_count.width * angular_dim == layout.atlas_extent.width);
        assert(probe_count.height * angular_dim == layout.atlas_extent.height);

        const interval = cascadeIntervalMeters(gi.base_interval_meters, cascade_index);

        const source_cascade_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = source_cascade.view,
            .image_layout = .shader_read_only_optimal,
        }};
        const target_cascade_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = target_cascade.view,
            .image_layout = .general,
        }};
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.trace_layout,
            0,
            &.{
                .{
                    .dst_set = .null,
                    .dst_binding = 0,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .uniform_buffer,
                    .p_buffer_info = &uniform_buffer_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 1,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &hiz_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 2,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &normal_roughness_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 4,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &hdr_read_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 5,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &source_cascade_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 6,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .storage_image,
                    .p_image_info = &target_cascade_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 10,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &radiance_pyramid_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 11,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampler,
                    .p_image_info = &sampler_infos,
                },
            },
        );

        const push_constants: CascadePushConstants = .{
            .cascade_index = cascade_index,
            .probe_count_x = probe_count.width,
            .probe_count_y = probe_count.height,
            .probe_spacing = layout.base_probe_spacing << cascade_shift,
            .angular_dim = angular_dim,
            .t_start = interval.start,
            .t_end = interval.end,
            .is_top_cascade = @intFromBool(cascade_index == cascade_count - 1),
        };
        vk_device.cmdPushConstants(
            command_buffer,
            self.pipelines.trace_layout,
            .{ .compute = true },
            0,
            @sizeOf(CascadePushConstants),
            std.mem.asBytes(&push_constants),
        );
        vk_device.cmdDispatch(command_buffer, atlas_groups_x, atlas_groups_y, 1);

        if (cascade_index > 0) {
            const ping_pong_barriers = [_]vk.ImageMemoryBarrier2{
                makeColorImageBarrier(target_cascade.image, .{
                    .source_stage_mask = .{ .compute_shader = true },
                    .source_access_mask = .{ .shader_storage_write = true },
                    .target_stage_mask = .{ .compute_shader = true },
                    .target_access_mask = .{ .shader_sampled_read = true },
                    .old_layout = .general,
                    .new_layout = .shader_read_only_optimal,
                }),
                makeColorImageBarrier(source_cascade.image, .{
                    .source_stage_mask = .{ .compute_shader = true },
                    .source_access_mask = .{},
                    .target_stage_mask = .{ .compute_shader = true },
                    .target_access_mask = .{ .shader_storage_write = true },
                    .old_layout = .undefined,
                    .new_layout = .general,
                }),
            };
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = ping_pong_barriers.len,
                .p_image_memory_barriers = &ping_pong_barriers,
            });
        } else {
            // Publish Cascade 0 and prepare half-res `current_history` + `current_normal_history`
            // in `.general` (waiting on prior frames' compute reprojection and fragment upsample
            // reads). When `history_valid` is false, also transition both previous history images
            // out of `.undefined` so bindings 7 and 8 stay layout-valid in `gatherTemporalMain`.
            var pre_gather_barriers: [5]vk.ImageMemoryBarrier2 = undefined;
            var barrier_count: u32 = 0;
            pre_gather_barriers[barrier_count] = makeColorImageBarrier(target_cascade.image, .{
                .source_stage_mask = .{ .compute_shader = true },
                .source_access_mask = .{ .shader_storage_write = true },
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .general,
                .new_layout = .shader_read_only_optimal,
            });
            barrier_count += 1;
            pre_gather_barriers[barrier_count] = makeColorImageBarrier(current_history.image, .{
                .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_storage_write = true },
                .old_layout = .undefined,
                .new_layout = .general,
            });
            barrier_count += 1;
            pre_gather_barriers[barrier_count] = makeColorImageBarrier(
                current_normal_history.image,
                .{
                    .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
                    .source_access_mask = .{},
                    .target_stage_mask = .{ .compute_shader = true },
                    .target_access_mask = .{ .shader_storage_write = true },
                    .old_layout = .undefined,
                    .new_layout = .general,
                },
            );
            barrier_count += 1;
            if (!self.history_valid) {
                pre_gather_barriers[barrier_count] = makeColorImageBarrier(
                    previous_history.image,
                    .{
                        .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
                        .source_access_mask = .{},
                        .target_stage_mask = .{ .compute_shader = true },
                        .target_access_mask = .{ .shader_sampled_read = true },
                        .old_layout = .undefined,
                        .new_layout = .shader_read_only_optimal,
                    },
                );
                barrier_count += 1;
                pre_gather_barriers[barrier_count] = makeColorImageBarrier(
                    previous_normal_history.image,
                    .{
                        .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
                        .source_access_mask = .{},
                        .target_stage_mask = .{ .compute_shader = true },
                        .target_access_mask = .{ .shader_sampled_read = true },
                        .old_layout = .undefined,
                        .new_layout = .shader_read_only_optimal,
                    },
                );
                barrier_count += 1;
            }
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = barrier_count,
                .p_image_memory_barriers = &pre_gather_barriers,
            });
        }

        const previous_target = target_cascade;
        target_cascade = source_cascade;
        source_cascade = previous_target;
    }

    if (pass_timestamps.query_pool != .null) {
        vk_device.cmdWriteTimestamp2(
            command_buffer,
            .{ .all_commands = true },
            pass_timestamps.query_pool,
            pass_timestamps.after_trace_query,
        );
    }

    // --- 2. Half-resolution Cascade 0 gather + world-space temporal reprojection ---
    const cascade0_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = source_cascade.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const previous_history_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = previous_history.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const current_history_storage_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = current_history.view,
        .image_layout = .general,
    }};
    const previous_normal_history_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = previous_normal_history.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const current_normal_history_storage_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = current_normal_history.view,
        .image_layout = .general,
    }};

    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.gather_temporal);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.gather_layout,
        0,
        &.{
            .{
                .dst_set = .null,
                .dst_binding = 0,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .uniform_buffer,
                .p_buffer_info = &uniform_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 1,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &hiz_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &normal_roughness_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 5,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &cascade0_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 6,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_image,
                .p_image_info = &current_history_storage_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 7,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &previous_history_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 8,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &previous_normal_history_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 9,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_image,
                .p_image_info = &current_normal_history_storage_infos,
            },
        },
    );

    const history_groups_x = @divCeil(self.history.extent.width, workgroup_size);
    const history_groups_y = @divCeil(self.history.extent.height, workgroup_size);
    assert(history_groups_x > 0);
    assert(history_groups_y > 0);
    vk_device.cmdDispatch(command_buffer, history_groups_x, history_groups_y, 1);

    // Publish `current_history` and `current_normal_history` for this frame's fragment upsample
    // and next frame's compute reprojection, and return `hdr_image` to `.color_attachment_optimal`
    // for additive blending.
    const pre_upsample_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(current_history.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{ .shader_storage_write = true },
            .target_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .general,
            .new_layout = .shader_read_only_optimal,
        }),
        makeColorImageBarrier(current_normal_history.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{ .shader_storage_write = true },
            .target_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .general,
            .new_layout = .shader_read_only_optimal,
        }),
        makeColorImageBarrier(hdr_image.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{
                .color_attachment_read = true,
                .color_attachment_write = true,
            },
            .old_layout = .shader_read_only_optimal,
            .new_layout = .color_attachment_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_upsample_barriers.len,
        .p_image_memory_barriers = &pre_upsample_barriers,
    });

    if (pass_timestamps.query_pool != .null) {
        vk_device.cmdWriteTimestamp2(
            command_buffer,
            .{ .all_commands = true },
            pass_timestamps.query_pool,
            pass_timestamps.after_gather_query,
        );
    }

    // --- 3. Full-resolution bilateral upsample & additive diffuse GI HDR composite ---
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = hdr_image.view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = if (debug_irradiance_only) .dont_care else .load,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = layout.screen_extent,
        },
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
    const scissor = vk.Rect2D{
        .offset = .{ .x = 0, .y = 0 },
        .extent = layout.screen_extent,
    };
    const upsample_pipeline = if (debug_irradiance_only)
        self.pipelines.upsample_replace
    else
        self.pipelines.upsample_additive;
    vk_device.cmdBindPipeline(command_buffer, .graphics, upsample_pipeline);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const albedo_ao_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = albedo_ao_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const current_history_read_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = current_history.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const current_normal_history_read_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = current_normal_history.view,
        .image_layout = .shader_read_only_optimal,
    }};
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.pipelines.upsample_layout,
        0,
        &.{
            .{
                .dst_set = .null,
                .dst_binding = 0,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .uniform_buffer,
                .p_buffer_info = &uniform_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 1,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &hiz_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &normal_roughness_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 3,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &albedo_ao_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 7,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &current_history_read_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 8,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &current_normal_history_read_infos,
            },
        },
    );
    vk_device.cmdDraw(command_buffer, fullscreen_triangle_vertex_count, 1, 0, 0);
    vk_device.cmdEndRendering(command_buffer);

    self.previous_view_matrix = view.view_matrix;
    self.previous_view_projection = view.view_projection;
    self.history_valid = true;
    self.history_write_index = 1 - self.history_write_index;
}

/// Analytical inverse of a rigid orthonormal camera `view_matrix = [R^T, -R^T * position]`:
/// `inverse_view = [R, position]`, avoiding general 4x4 inversion.
fn invertRigidViewMatrix(view_matrix: Mat4, camera_position: Vec3) Mat4 {
    const c = view_matrix.columns;
    return .{
        .columns = .{
            .{ c[0][0], c[1][0], c[2][0], 0.0 },
            .{ c[0][1], c[1][1], c[2][1], 0.0 },
            .{ c[0][2], c[1][2], c[2][2], 0.0 },
            .{ camera_position.x, camera_position.y, camera_position.z, 1.0 },
        },
    };
}

const CascadeInterval = struct {
    start: f32,
    end: f32,
};

fn cascadeIntervalMeters(base_interval_meters: f32, cascade_index: u32) CascadeInterval {
    assert(base_interval_meters > 0.0);
    assert(cascade_index < cascade_count);

    // Geometric 4x interval scaling matching the 2x spatial / 2x angular-per-axis penumbra ratio:
    // Cascade 0..4: `[0, L0]`, `[L0, 4*L0]`, `[4*L0, 16*L0]`, `[16*L0, 64*L0]`, `[64*L0, 256*L0]`.
    const end_scale_int: u32 = @as(u32, 1) << @as(u5, @intCast(2 * cascade_index));
    const end_meters = base_interval_meters * @as(f32, @floatFromInt(end_scale_int));
    const start_meters: f32 = if (cascade_index == 0)
        0.0
    else
        base_interval_meters * @as(
            f32,
            @floatFromInt(@as(u32, 1) << @as(u5, @intCast(2 * (cascade_index - 1)))),
        );
    assert(end_meters > start_meters);
    return .{ .start = start_meters, .end = end_meters };
}

// Keep in sync with `traceMergeMain` in `assets/shaders/radiance_cascades.slang`.
fn isBorderProbeCulled(probe_index: u32, probe_spacing: u32, screen_dimension: u32) bool {
    assert(probe_spacing > 0);
    assert(screen_dimension > 0);
    return probe_index * probe_spacing >= screen_dimension + probe_spacing;
}

test "AtlasLayout computes exact nested grids and preserves allocation across small resizes" {
    const layout_720 = AtlasLayout.compute(.{ .width = 1280, .height = 720 }, .auto);
    try std.testing.expectEqual(@as(u32, 8), layout_720.base_probe_spacing);
    try std.testing.expectEqual(@as(u32, 10), layout_720.coarse_probe_count.width);
    try std.testing.expectEqual(@as(u32, 6), layout_720.coarse_probe_count.height);
    try std.testing.expectEqual(@as(u32, 640), layout_720.atlas_extent.width);
    try std.testing.expectEqual(@as(u32, 384), layout_720.atlas_extent.height);

    // Every cascade must pack cleanly into the shared atlas extent.
    for (0..cascade_count) |cascade_usize| {
        const cascade_index: u32 = @intCast(cascade_usize);
        const shift: u5 = @intCast(cascade_index);
        const angular_dimension = base_angular_dim << shift;
        const probes = layout_720.probeCountForCascade(cascade_index);
        try std.testing.expectEqual(
            layout_720.atlas_extent.width,
            probes.width * angular_dimension,
        );
        try std.testing.expectEqual(
            layout_720.atlas_extent.height,
            probes.height * angular_dimension,
        );
    }

    // Small window resizes inside the same coarse tile keep the same atlas allocation.
    const layout_715 = AtlasLayout.compute(.{ .width = 1270, .height = 715 }, .auto);
    try std.testing.expect(layout_720.matchesAllocation(layout_715));
    try std.testing.expect(!layout_720.matchesScreenExtent(layout_715));

    // Crossing into a new coarse tile or changing spacing invalidates the allocation.
    const layout_4px = AtlasLayout.compute(.{ .width = 1280, .height = 720 }, .fine_4px);
    try std.testing.expect(!layout_720.matchesAllocation(layout_4px));

    const layout_retina = AtlasLayout.compute(.{ .width = 3456, .height = 2234 }, .auto);
    try std.testing.expectEqual(@as(u32, 16), layout_retina.base_probe_spacing);
}

test "traceMergeMain border probe cull never skips any probe read by gather or parent merges" {
    const spacings = [_]GIProbeSpacing{ .fine_4px, .medium_8px, .coarse_16px };
    for (spacings) |spacing_policy| {
        var screen_dimension: u32 = 1;
        while (screen_dimension <= 4096) : (screen_dimension += 1) {
            const layout = AtlasLayout.compute(
                .{ .width = screen_dimension, .height = screen_dimension },
                spacing_policy,
            );
            const base_spacing = layout.base_probe_spacing;

            // 1. Cascade 0 gather reads `clamp(floor((pixel + 0.5) / spacing - 0.5) + {0, 1})`.
            const max_pixel_float: f32 = @floatFromInt(screen_dimension - 1);
            const probe_coord = (max_pixel_float + 0.5) / @as(f32, @floatFromInt(base_spacing)) -
                0.5;
            const base_probe: i32 = @intFromFloat(@floor(probe_coord));
            const cascade0_max: i32 = @intCast(layout.probeCountForCascade(0).width - 1);
            const max_gather_probe: u32 = @intCast(std.math.clamp(base_probe + 1, 0, cascade0_max));
            try std.testing.expect(
                !isBorderProbeCulled(max_gather_probe, base_spacing, screen_dimension),
            );

            // 2. Every non-culled child probe in cascade `c` must only merge non-culled parents.
            var cascade_index: u32 = 0;
            while (cascade_index + 1 < cascade_count) : (cascade_index += 1) {
                const child_shift: u5 = @intCast(cascade_index);
                const parent_shift: u5 = @intCast(cascade_index + 1);
                const child_spacing = base_spacing << child_shift;
                const parent_spacing = base_spacing << parent_shift;
                const child_count = layout.probeCountForCascade(cascade_index).width;
                const parent_count = layout.probeCountForCascade(cascade_index + 1).width;

                var max_active_child: u32 = 0;
                var child_probe = child_count;
                while (child_probe > 0) {
                    child_probe -= 1;
                    if (!isBorderProbeCulled(child_probe, child_spacing, screen_dimension)) {
                        max_active_child = child_probe;
                        break;
                    }
                }
                const parent_coord = (@as(f32, @floatFromInt(max_active_child)) + 0.5) * 0.5 - 0.5;
                const base_parent: i32 = @intFromFloat(@floor(parent_coord));
                const parent_max: i32 = @intCast(parent_count - 1);
                const max_parent_probe: u32 = @intCast(
                    std.math.clamp(base_parent + 1, 0, parent_max),
                );
                try std.testing.expect(
                    !isBorderProbeCulled(max_parent_probe, parent_spacing, screen_dimension),
                );
            }
        }
    }

    // Spot-check exact culled row counts at 1080p and 720p (`8px` spacing).
    const expected_1080 = [_]u32{ 8, 3, 1, 0, 0 };
    const layout_1080 = AtlasLayout.compute(.{ .width = 1920, .height = 1080 }, .medium_8px);
    for (expected_1080, 0..) |expected_culled, cascade_usize| {
        const cascade_index: u32 = @intCast(cascade_usize);
        const spacing = layout_1080.base_probe_spacing << @as(u5, @intCast(cascade_index));
        const rows = layout_1080.probeCountForCascade(cascade_index).height;
        var culled: u32 = 0;
        for (0..rows) |row_usize| {
            if (isBorderProbeCulled(@intCast(row_usize), spacing, 1080)) culled += 1;
        }
        try std.testing.expectEqual(expected_culled, culled);
    }

    const expected_720 = [_]u32{ 5, 2, 0, 0, 0 };
    const layout_720 = AtlasLayout.compute(.{ .width = 1280, .height = 720 }, .medium_8px);
    for (expected_720, 0..) |expected_culled, cascade_usize| {
        const cascade_index: u32 = @intCast(cascade_usize);
        const spacing = layout_720.base_probe_spacing << @as(u5, @intCast(cascade_index));
        const rows = layout_720.probeCountForCascade(cascade_index).height;
        var culled: u32 = 0;
        for (0..rows) |row_usize| {
            if (isBorderProbeCulled(@intCast(row_usize), spacing, 720)) culled += 1;
        }
        try std.testing.expectEqual(expected_culled, culled);
    }
}

test "cascadeIntervalMeters scales geometrically by 4x without gaps" {
    const base_interval: f32 = 0.14;
    var previous_end: f32 = 0.0;
    for (0..cascade_count) |cascade_usize| {
        const cascade_index: u32 = @intCast(cascade_usize);
        const interval = cascadeIntervalMeters(base_interval, cascade_index);
        try std.testing.expectApproxEqAbs(previous_end, interval.start, 1e-6);
        const expected_end = base_interval *
            @as(f32, @floatFromInt(@as(u32, 1) << @as(u5, @intCast(2 * cascade_index))));
        try std.testing.expectApproxEqAbs(expected_end, interval.end, 1e-5);
        previous_end = interval.end;
    }
    try std.testing.expectApproxEqAbs(base_interval * 256.0, previous_end, 1e-4);
}

test "RadiancePyramid base extent clamps tiny windows and halves normal extents" {
    const tiny = RadiancePyramid.baseExtentForScreen(.{ .width = 1, .height = 1 });
    try std.testing.expectEqual(@as(u32, 1), tiny.width);
    try std.testing.expectEqual(@as(u32, 1), tiny.height);

    const odd = RadiancePyramid.baseExtentForScreen(.{ .width = 1281, .height = 719 });
    try std.testing.expectEqual(@as(u32, 640), odd.width);
    try std.testing.expectEqual(@as(u32, 359), odd.height);

    const hd = RadiancePyramid.baseExtentForScreen(.{ .width = 1280, .height = 720 });
    try std.testing.expectEqual(@as(u32, 640), hd.width);
    try std.testing.expectEqual(@as(u32, 360), hd.height);
}

test "invertRigidViewMatrix is the exact inverse of Mat4.lookAt" {
    const camera_position = Vec3.init(7.5, 14.2, -9.3);
    const view = Mat4.lookAt(camera_position, Vec3.init(-1.2, 0.5, 2.4), Vec3.init(0.0, 1.0, 0.0));
    const inverse_view = invertRigidViewMatrix(view, camera_position);
    const product_forward = view.mul(inverse_view);
    const product_reverse = inverse_view.mul(view);

    for (0..4) |column| {
        for (0..4) |row| {
            const expected: f32 = if (column == row) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, product_forward.columns[column][row], 1e-5);
            try std.testing.expectApproxEqAbs(expected, product_reverse.columns[column][row], 1e-5);
        }
    }
}
