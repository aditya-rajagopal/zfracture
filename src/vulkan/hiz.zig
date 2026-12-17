const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const ProjectionKind = @import("../renderer.zig").ProjectionKind;
const Device = @import("device.zig");
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const makeImageBarrier = resources.makeImageBarrier;

const Self = @This();

chain: HiZChain,
pipelines: HiZPipelines,

pub const format: vk.Format = .r32g32_sfloat;
pub const workgroup_size: u32 = 8;
pub const mip_count_max: u32 = 16;
pub const depth_read_stage: vk.PipelineStageFlags2 = .{ .compute_shader = true };

pub const InitError = HiZChain.InitError || HiZPipelines.InitError;

const hiz_shader_bytes align(@alignOf(u32)) = @embedFile("hiz_shader").*;
const push_constant_size_max: u32 = 128;

// Scalar-layout match for `struct HiZPushConstants` in `assets/shaders/hiz.slang`.
const HiZPushConstants = extern struct {
    source_extent: [2]u32,
    target_extent: [2]u32,
    clip_near: f32,
    clip_far: f32,
    is_orthographic: u32,
};

/// Single mipmapped `r32g32_sfloat` conservative linear `(min_z, max_z)` depth pyramid starting at
/// full resolution down to 1x1, with per-mip `VkImageView`s (`level_count = 1`) so compute passes
/// can sample mip `i - 1` while writing mip `i` without subresource overlap.
const HiZChain = struct {
    image: GPUImage = .{},
    mip_views: [mip_count_max]vk.ImageView = @splat(.null),
    mip_extents: [mip_count_max]vk.Extent2D = @splat(.{ .width = 0, .height = 0 }),
    mip_count: u32 = 0,

    const InitError = GPUImage.InitError;

    fn init(device: *const Device, extent: vk.Extent2D) HiZChain.InitError!HiZChain {
        assert(device.surface != .null);
        assert(extent.width > 0);
        assert(extent.height > 0);
        assert(extent.width <= GPUImage.dimension_max);
        assert(extent.height <= GPUImage.dimension_max);

        const mip_count = GPUImage.calculateMipLevels(extent.width, extent.height);
        assert(mip_count >= 1);
        assert(mip_count <= mip_count_max);

        var image = try GPUImage.init(device, .{
            .width = extent.width,
            .height = extent.height,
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

        var mip_width = extent.width;
        var mip_height = extent.height;
        var mip_index: u32 = 0;
        while (mip_index < mip_count) : (mip_index += 1) {
            const view = try vk_device.createImageView(logical_device, &.{
                .image = image.image,
                .view_type = .@"2d",
                .format = format,
                .components = .{
                    .r = .identity,
                    .g = .identity,
                    .b = .identity,
                    .a = .identity,
                },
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
        assert(mip_extents[@as(usize, mip_count - 1)].width == 1);
        assert(mip_extents[@as(usize, mip_count - 1)].height == 1);
        return .{
            .image = image,
            .mip_views = mip_views,
            .mip_extents = mip_extents,
            .mip_count = mip_count,
        };
    }

    fn deinit(self: *HiZChain, device: *const Device) void {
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
};

const HiZPipelines = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    copy_depth: vk.Pipeline = .null,
    downsample: vk.Pipeline = .null,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateComputePipelinesError;

    fn init(device: *const Device) HiZPipelines.InitError!HiZPipelines {
        assert(device.surface != .null);
        assert(hiz_shader_bytes.len % @sizeOf(u32) == 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = hiz_shader_bytes.len,
            .p_code = @ptrCast(&hiz_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
        };
        const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .flags = .{ .push_descriptor = true },
            .binding_count = descriptor_bindings.len,
            .p_bindings = &descriptor_bindings,
        }, null);
        errdefer vk_device.destroyDescriptorSetLayout(logical_device, descriptor_set_layout, null);
        assert(descriptor_set_layout != .null);

        const set_layouts = [_]vk.DescriptorSetLayout{descriptor_set_layout};
        const push_constant_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = @sizeOf(HiZPushConstants),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const create_infos = [_]vk.ComputePipelineCreateInfo{
            .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "copyDepthMain",
                },
                .layout = layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "downsampleMain",
                },
                .layout = layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var pipelines = [_]vk.Pipeline{ .null, .null };
        errdefer {
            for (pipelines) |pipeline| {
                if (pipeline != .null) {
                    vk_device.destroyPipeline(logical_device, pipeline, null);
                }
            }
        }
        const result = try vk_device.createComputePipelines(
            logical_device,
            .null,
            &create_infos,
            null,
            &pipelines,
        );
        assert(result == .success);
        assert(pipelines[0] != .null);
        assert(pipelines[1] != .null);

        return .{
            .descriptor_set_layout = descriptor_set_layout,
            .layout = layout,
            .copy_depth = pipelines[0],
            .downsample = pipelines[1],
        };
    }

    fn deinit(self: *HiZPipelines, device: *const Device) void {
        assert(self.copy_depth != .null);
        assert(self.downsample != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.downsample, null);
        vk_device.destroyPipeline(logical_device, self.copy_depth, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.copy_depth == .null);
        assert(self.downsample == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

comptime {
    assert(hiz_shader_bytes.len > 0);
    assert(hiz_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(HiZPushConstants) == 28);
    assert(@sizeOf(HiZPushConstants) <= push_constant_size_max);
    assert(@sizeOf(HiZPushConstants) % 4 == 0);
    assert(@offsetOf(HiZPushConstants, "source_extent") == 0);
    assert(@offsetOf(HiZPushConstants, "target_extent") == 8);
    assert(@offsetOf(HiZPushConstants, "clip_near") == 16);
    assert(@offsetOf(HiZPushConstants, "clip_far") == 20);
    assert(@offsetOf(HiZPushConstants, "is_orthographic") == 24);
    assert(workgroup_size > 0);
    assert(
        GPUImage.calculateMipLevels(GPUImage.dimension_max, GPUImage.dimension_max) <=
            mip_count_max,
    );
}

/// Allocates the full-resolution-to-1x1 `r32g32_sfloat` conservative linear `(min_z, max_z)` depth
/// pyramid and its compute pipelines (`copyDepthMain` and `downsampleMain`).
pub fn init(device: *const Device, extent: vk.Extent2D) InitError!Self {
    assert(device.surface != .null);
    assert(device.selected_device.supports_compute_on_graphics_queue);
    assert(extent.width > 0);
    assert(extent.height > 0);

    // Vulkan 1.4 guarantees `storage_image` and `sampled_image` support for `r32g32_sfloat`.
    const format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
        device.selected_device.handle,
        format,
    );
    const format_features = format_properties.optimal_tiling_features;
    assert(format_features.storage_image);
    assert(format_features.sampled_image);

    var chain = try HiZChain.init(device, extent);
    errdefer chain.deinit(device);

    const pipelines = try HiZPipelines.init(device);

    chain.image.logSummary("3D Hi-Z depth pyramid");
    return .{
        .chain = chain,
        .pipelines = pipelines,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.chain.image.image != .null);
    assert(self.pipelines.copy_depth != .null);
    assert(self.pipelines.downsample != .null);

    self.pipelines.deinit(device);
    self.chain.deinit(device);
    self.* = undefined;
}

/// Atomically rebuilds the Hi-Z pyramid image and per-mip views when the swapchain extent changes;
/// compute pipelines depend only on `format` and remain untouched across resizes.
pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
) HiZChain.InitError!void {
    assert(device.surface != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);

    if (extent.width == self.chain.image.width and extent.height == self.chain.image.height) {
        return;
    }

    const replacement = try HiZChain.init(device, extent);
    self.chain.deinit(device);
    self.chain = replacement;
    self.chain.image.logSummary("3D Hi-Z depth pyramid");
}

/// Transitions `depth_image` into `.shader_read_only_optimal`, populates all Hi-Z mips (`0..N-1`)
/// with conservative linear `(min_z, max_z)` depths in view-space meters, and leaves every Hi-Z
/// mip in `.shader_read_only_optimal` ready for downstream readers at `hiz_read_stage`.
pub fn recordBuild(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    depth_image: *const GPUImage,
    projection: ProjectionKind,
    clip_near: f32,
    clip_far: f32,
    hiz_read_stage: vk.PipelineStageFlags2,
) void {
    assert(self.chain.image.image != .null);
    assert(self.chain.mip_count >= 1);
    assert(self.chain.mip_count <= mip_count_max);
    assert(self.pipelines.copy_depth != .null);
    assert(self.pipelines.downsample != .null);
    assert(depth_image.image != .null);
    assert(depth_image.view != .null);
    assert(depth_image.aspect_mask.depth);
    assert(depth_image.width == self.chain.image.width);
    assert(depth_image.height == self.chain.image.height);
    assert(std.math.isFinite(clip_near));
    assert(std.math.isFinite(clip_far));
    if (projection == .perspective) {
        assert(clip_near > 0.0);
    }
    assert(clip_far > clip_near);
    assert(hiz_read_stage.toInt() != 0);

    const vk_device = device.vk_device;
    const hiz_image = self.chain.image.image;
    const mip_count = self.chain.mip_count;
    // Include `.compute_shader` alongside downstream readers so mip `i` is always synchronized for
    // mip `i + 1`'s `downsampleMain` pass and prior-frame Hi-Z WAR serialization stays paired.
    const mip_read_stage = (vk.PipelineStageFlags2{
        .compute_shader = true,
    }).merge(hiz_read_stage);

    // Publish hardware depth for `copyDepthMain` and transition all Hi-Z mips from `.undefined`
    // to `.general` in a single batched barrier.
    const pre_build_barriers = [_]vk.ImageMemoryBarrier2{
        makeImageBarrier(
            depth_image.image,
            .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
            .{
                .source_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
                .source_access_mask = .{ .depth_stencil_attachment_write = true },
                .target_stage_mask = depth_read_stage,
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .depth_stencil_attachment_optimal,
                .new_layout = .shader_read_only_optimal,
            },
        ),
        makeImageBarrier(
            hiz_image,
            .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = mip_count },
            .{
                .source_stage_mask = mip_read_stage,
                .source_access_mask = .{},
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_storage_write = true },
                .old_layout = .undefined,
                .new_layout = .general,
            },
        ),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_build_barriers.len,
        .p_image_memory_barriers = &pre_build_barriers,
    });

    var mip_index: u32 = 0;
    while (mip_index < mip_count) : (mip_index += 1) {
        if (mip_index == 0) {
            vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.copy_depth);
        } else if (mip_index == 1) {
            vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.downsample);
        }

        const source_view = if (mip_index == 0)
            depth_image.view
        else
            self.chain.mip_views[@as(usize, mip_index - 1)];
        const source_extent = if (mip_index == 0)
            self.chain.mip_extents[0]
        else
            self.chain.mip_extents[@as(usize, mip_index - 1)];
        const target_view = self.chain.mip_views[@as(usize, mip_index)];
        const target_extent = self.chain.mip_extents[@as(usize, mip_index)];

        self.recordDispatch(
            device,
            command_buffer,
            source_view,
            source_extent,
            target_view,
            target_extent,
            projection,
            clip_near,
            clip_far,
        );

        const mip_to_read = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            hiz_image,
            .{ .aspect_mask = .{ .color = true }, .base_mip_level = mip_index, .level_count = 1 },
            .{
                .source_stage_mask = .{ .compute_shader = true },
                .source_access_mask = .{ .shader_storage_write = true },
                .target_stage_mask = mip_read_stage,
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
}

fn recordDispatch(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    source_view: vk.ImageView,
    source_extent: vk.Extent2D,
    target_view: vk.ImageView,
    target_extent: vk.Extent2D,
    projection: ProjectionKind,
    clip_near: f32,
    clip_far: f32,
) void {
    assert(source_view != .null);
    assert(target_view != .null);
    assert(source_extent.width > 0);
    assert(source_extent.height > 0);
    assert(target_extent.width > 0);
    assert(target_extent.height > 0);
    if (projection == .perspective) {
        assert(clip_near > 0.0);
    }
    assert(clip_far > clip_near);

    const vk_device = device.vk_device;
    const source_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = source_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const target_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = target_view,
        .image_layout = .general,
    }};
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.layout,
        0,
        &.{
            .{
                .dst_set = .null,
                .dst_binding = 0,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &source_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 1,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_image,
                .p_image_info = &target_image_infos,
            },
        },
    );

    const push_constants: HiZPushConstants = .{
        .source_extent = .{ source_extent.width, source_extent.height },
        .target_extent = .{ target_extent.width, target_extent.height },
        .clip_near = clip_near,
        .clip_far = clip_far,
        .is_orthographic = @intFromBool(projection == .orthographic),
    };
    vk_device.cmdPushConstants(
        command_buffer,
        self.pipelines.layout,
        .{ .compute = true },
        0,
        @sizeOf(HiZPushConstants),
        std.mem.asBytes(&push_constants),
    );

    const group_count_x = @divCeil(target_extent.width, workgroup_size);
    const group_count_y = @divCeil(target_extent.height, workgroup_size);
    assert(group_count_x > 0);
    assert(group_count_y > 0);
    vk_device.cmdDispatch(command_buffer, group_count_x, group_count_y, 1);
}
