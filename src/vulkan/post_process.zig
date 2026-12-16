const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Renderer = @import("../renderer.zig");
const PostProcess3D = Renderer.PostProcess3D;

const Device = @import("device.zig");
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const makeColorImageBarrier = resources.makeColorImageBarrier;

const Self = @This();

hdr_image: GPUImage,
tonemap_pipeline: ToneMapPipeline,

pub const hdr_format: vk.Format = .r16g16b16a16_sfloat;
/// Last GPU stage that reads `hdr_image` before the next frame overwrites it. Passed to the 3D
/// scene pass so its pre-render WAR barrier stays decoupled from post-process implementation.
pub const hdr_last_read_stage: vk.PipelineStageFlags2 = .{ .fragment_shader = true };

pub const InitError = GPUImage.InitError || ToneMapPipeline.InitError;

const tonemap_shader_bytes align(@alignOf(u32)) = @embedFile("tonemap_shader").*;
const push_constant_size_max: u32 = 128;
const fullscreen_triangle_vertex_count: u32 = 3;

// Scalar-layout match for `struct ToneMapPushConstants` in `assets/shaders/tonemap.slang`.
const ToneMapPushConstants = extern struct {
    exposure_scale: f32,
    saturation: f32,
    slope: [3]f32,
    offset: [3]f32,
    power: [3]f32,
    bypass: u32,
};

const ToneMapPipeline = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    handle: vk.Pipeline = .null,
    color_format: vk.Format = .undefined,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        device: *const Device,
        color_format: vk.Format,
    ) ToneMapPipeline.InitError!ToneMapPipeline {
        assert(device.surface != .null);
        assert(color_format != .undefined);
        assert(tonemap_shader_bytes.len % @sizeOf(u32) == 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = tonemap_shader_bytes.len,
            .p_code = @ptrCast(&tonemap_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{.{
            .binding = 0,
            .descriptor_type = .sampled_image,
            .descriptor_count = 1,
            .stage_flags = .{ .fragment = true },
        }};
        const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .flags = .{ .push_descriptor = true },
            .binding_count = descriptor_bindings.len,
            .p_bindings = &descriptor_bindings,
        }, null);
        errdefer vk_device.destroyDescriptorSetLayout(logical_device, descriptor_set_layout, null);
        assert(descriptor_set_layout != .null);

        const set_layouts = [_]vk.DescriptorSetLayout{descriptor_set_layout};
        const push_constant_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .fragment = true },
            .offset = 0,
            .size = @sizeOf(ToneMapPushConstants),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMain",
            },
        };

        // Fullscreen triangle vertices are generated directly from `SV_VertexID`.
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
            .front_face = .clockwise,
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
        const color_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const color_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = color_blend_attachments.len,
            .p_attachments = &color_blend_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };
        const dynamic_states = [_]vk.DynamicState{ .viewport, .scissor };
        const dynamic_state = vk.PipelineDynamicStateCreateInfo{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        };
        const color_attachment_formats = [_]vk.Format{color_format};
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
            .depth_attachment_format = .undefined,
            .stencil_attachment_format = .undefined,
        };

        const create_infos = [_]vk.GraphicsPipelineCreateInfo{.{
            .p_next = &rendering_info,
            .stage_count = shader_stages.len,
            .p_stages = &shader_stages,
            .p_vertex_input_state = &vertex_input_state,
            .p_input_assembly_state = &input_assembly_state,
            .p_viewport_state = &viewport_state,
            .p_rasterization_state = &rasterization_state,
            .p_multisample_state = &multisample_state,
            .p_color_blend_state = &color_blend_state,
            .p_dynamic_state = &dynamic_state,
            .layout = layout,
            .render_pass = .null,
            .subpass = 0,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        }};
        var pipelines = [_]vk.Pipeline{.null};
        const result = try vk_device.createGraphicsPipelines(
            logical_device,
            .null,
            &create_infos,
            null,
            &pipelines,
        );
        assert(result == .success);
        assert(pipelines[0] != .null);

        return .{
            .descriptor_set_layout = descriptor_set_layout,
            .layout = layout,
            .handle = pipelines[0],
            .color_format = color_format,
        };
    }

    fn deinit(self: *ToneMapPipeline, device: *const Device) void {
        assert(self.handle != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

comptime {
    assert(tonemap_shader_bytes.len > 0);
    assert(tonemap_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(ToneMapPushConstants) == 48);
    assert(@offsetOf(ToneMapPushConstants, "exposure_scale") == 0);
    assert(@offsetOf(ToneMapPushConstants, "saturation") == 4);
    assert(@offsetOf(ToneMapPushConstants, "slope") == 8);
    assert(@offsetOf(ToneMapPushConstants, "offset") == 20);
    assert(@offsetOf(ToneMapPushConstants, "power") == 32);
    assert(@offsetOf(ToneMapPushConstants, "bypass") == 44);
    assert(@sizeOf(ToneMapPushConstants) <= push_constant_size_max);
    assert(@sizeOf(ToneMapPushConstants) % 4 == 0);
}

pub fn init(
    device: *const Device,
    swapchain_format: vk.Format,
    extent: vk.Extent2D,
) InitError!Self {
    assert(swapchain_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);

    var hdr_image = try createHDRImage(device, extent);
    errdefer hdr_image.deinit(device);

    const tonemap_pipeline = try ToneMapPipeline.init(device, swapchain_format);

    hdr_image.logSummary("3D HDR color buffer");
    return .{
        .hdr_image = hdr_image,
        .tonemap_pipeline = tonemap_pipeline,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.hdr_image.image != .null);
    assert(self.tonemap_pipeline.handle != .null);

    self.tonemap_pipeline.deinit(device);
    self.hdr_image.deinit(device);
    self.* = undefined;
}

pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    swapchain_format: vk.Format,
    extent: vk.Extent2D,
) InitError!void {
    assert(swapchain_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);

    if (extent.width != self.hdr_image.width or extent.height != self.hdr_image.height) {
        const replacement_hdr = try createHDRImage(device, extent);
        self.hdr_image.deinit(device);
        self.hdr_image = replacement_hdr;
        self.hdr_image.logSummary("3D HDR color buffer");
    }

    if (swapchain_format != self.tonemap_pipeline.color_format) {
        const replacement_pipeline = try ToneMapPipeline.init(device, swapchain_format);
        self.tonemap_pipeline.deinit(device);
        self.tonemap_pipeline = replacement_pipeline;
    }
}

/// Transitions `hdr_image` from color-attachment writes to fragment reads, transitions
/// `swapchain_image` into `.color_attachment_optimal`, and runs the fullscreen AgX tone-map pass.
/// Leaves `swapchain_image` in `.color_attachment_optimal` for an optional 2D HUD overlay pass.
pub fn recordToneMapPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    swapchain_image: vk.Image,
    swapchain_view: vk.ImageView,
    extent: vk.Extent2D,
    post_process: PostProcess3D,
    bypass_tonemap: bool,
) void {
    assert(self.hdr_image.image != .null);
    assert(self.hdr_image.view != .null);
    assert(self.tonemap_pipeline.handle != .null);
    assert(swapchain_image != .null);
    assert(swapchain_view != .null);
    assert(extent.width == self.hdr_image.width);
    assert(extent.height == self.hdr_image.height);

    const vk_device = device.vk_device;

    // Flush 3D HDR writes for fragment reading and transition the acquired swapchain image in one
    // barrier (pairing the swapchain transition with the `image_available` wait in `queueSubmit2`).
    const pre_tonemap_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(self.hdr_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
        makeColorImageBarrier(swapchain_image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{ .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_tonemap_barriers.len,
        .p_image_memory_barriers = &pre_tonemap_barriers,
    });

    // Fullscreen triangle overwrites every pixel, so `.dont_care` avoids an unnecessary clear.
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = swapchain_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .dont_care,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
    });

    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(extent.width),
        .height = @floatFromInt(extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    const scissor = vk.Rect2D{
        .offset = .{ .x = 0, .y = 0 },
        .extent = extent,
    };
    vk_device.cmdBindPipeline(command_buffer, .graphics, self.tonemap_pipeline.handle);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const hdr_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = self.hdr_image.view,
        .image_layout = .shader_read_only_optimal,
    }};
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.tonemap_pipeline.layout,
        0,
        &.{.{
            .dst_set = .null,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .sampled_image,
            .p_image_info = &hdr_image_infos,
        }},
    );

    const exposure_scale = std.math.exp2(post_process.exposure_ev);
    assert(std.math.isFinite(exposure_scale));
    assert(exposure_scale > 0.0);

    const push_constants: ToneMapPushConstants = .{
        .exposure_scale = exposure_scale,
        .saturation = post_process.look.saturation,
        .slope = post_process.look.slope.toArray(),
        .offset = post_process.look.offset.toArray(),
        .power = post_process.look.power.toArray(),
        .bypass = @intFromBool(bypass_tonemap),
    };
    vk_device.cmdPushConstants(
        command_buffer,
        self.tonemap_pipeline.layout,
        .{ .fragment = true },
        0,
        @sizeOf(ToneMapPushConstants),
        &push_constants,
    );
    vk_device.cmdDraw(command_buffer, fullscreen_triangle_vertex_count, 1, 0, 0);
    vk_device.cmdEndRendering(command_buffer);
}

fn createHDRImage(device: *const Device, extent: vk.Extent2D) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = hdr_format,
        .usage = .{ .color_attachment = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}
