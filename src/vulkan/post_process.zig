const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Renderer = @import("../renderer.zig");
const Bloom3D = Renderer.Bloom3D;
const DebugView = Renderer.DebugView;
const PostProcess3D = Renderer.PostProcess3D;
const ProjectionKind = Renderer.ProjectionKind;

const Device = @import("device.zig");
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const LinearClampSampler = resources.LinearClampSampler;
const makeImageBarrier = resources.makeImageBarrier;
const makeColorImageBarrier = resources.makeColorImageBarrier;

const Self = @This();

hdr_image: GPUImage,
bloom_chain: BloomChain,
linear_clamp_sampler: LinearClampSampler,
bloom_pipelines: BloomPipelines,
tonemap_pipeline: ToneMapPipeline,

pub const hdr_format: vk.Format = .r16g16b16a16_sfloat;
/// Last GPU stage that reads `hdr_image` before the next frame overwrites it. Passed to the 3D
/// scene pass so its pre-render WAR barrier stays decoupled from post-process implementation.
pub const hdr_last_read_stage: vk.PipelineStageFlags2 = .{ .fragment_shader = true };
/// Fragment stage at which post-pass debug inspection reads the MRT G-Buffer and Hi-Z pyramid.
pub const gbuffer_read_stage: vk.PipelineStageFlags2 = .{ .fragment_shader = true };
pub const hiz_read_stage: vk.PipelineStageFlags2 = .{ .fragment_shader = true };

pub const DebugInspectInputs = struct {
    debug_view: DebugView,
    hiz_mip: u32,
    projection: ProjectionKind,
    clip_near: f32,
    clip_far: f32,
    gi_active: bool,
    hiz_view: vk.ImageView,
    hiz_mip_count: u32,
    normal_roughness_view: vk.ImageView,
    albedo_ao_view: vk.ImageView,
};

pub const InitError =
    GPUImage.InitError ||
    LinearClampSampler.InitError ||
    BloomPipelines.InitError ||
    ToneMapPipeline.InitError;

const tonemap_shader_bytes align(@alignOf(u32)) = @embedFile("tonemap_shader").*;
const bloom_shader_bytes align(@alignOf(u32)) = @embedFile("bloom_shader").*;
const push_constant_size_max: u32 = 128;
const fullscreen_triangle_vertex_count: u32 = 3;

// Scalar-layout match for `struct BloomPushConstants` in `assets/shaders/bloom.slang`.
const BloomPushConstants = extern struct {
    texel_size: [2]f32,
    threshold: f32,
    soft_knee_fraction: f32,
    filter_radius: f32,
    is_first_pass: u32,
};

// Scalar-layout match for `struct ToneMapPushConstants` in `assets/shaders/tonemap.slang`.
const ToneMapPushConstants = extern struct {
    exposure_scale: f32,
    saturation: f32,
    slope: [3]f32,
    offset: [3]f32,
    power: [3]f32,
    bloom_intensity: f32,
    debug_view: u32,
    hiz_mip: u32,
    clip_near: f32,
    clip_far: f32,
    is_orthographic: u32,
    gi_active: u32,
};

/// Single mipmapped `r16g16b16a16_sfloat` pyramid starting at half resolution, with per-mip
/// `VkImageView`s (`level_count = 1`) so Dynamic Rendering can write mip `i` while sampling
/// a disjoint neighbor mip without subresource overlap.
const BloomChain = struct {
    image: GPUImage = .{},
    mip_views: [mip_count_max]vk.ImageView = @splat(.null),
    mip_extents: [mip_count_max]vk.Extent2D = @splat(.{ .width = 0, .height = 0 }),
    mip_count: u32 = 0,

    const mip_count_max: u32 = 5;

    fn init(device: *const Device, hdr_extent: vk.Extent2D) GPUImage.InitError!BloomChain {
        assert(device.surface != .null);
        assert(hdr_extent.width > 0);
        assert(hdr_extent.height > 0);

        const mip0_width: u32 = @max(1, hdr_extent.width >> 1);
        const mip0_height: u32 = @max(1, hdr_extent.height >> 1);
        const mip_count: u32 = @min(
            mip_count_max,
            GPUImage.calculateMipLevels(mip0_width, mip0_height),
        );
        assert(mip_count >= 1);
        assert(mip_count <= mip_count_max);

        var image = try GPUImage.init(device, .{
            .width = mip0_width,
            .height = mip0_height,
            .mip_levels = mip_count,
            .format = hdr_format,
            .usage = .{ .color_attachment = true, .sampled = true },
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

        var mip_width = mip0_width;
        var mip_height = mip0_height;
        var mip_index: u32 = 0;
        while (mip_index < mip_count) : (mip_index += 1) {
            const view = try vk_device.createImageView(logical_device, &.{
                .image = image.image,
                .view_type = .@"2d",
                .format = hdr_format,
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
        return .{
            .image = image,
            .mip_views = mip_views,
            .mip_extents = mip_extents,
            .mip_count = mip_count,
        };
    }

    fn deinit(self: *BloomChain, device: *const Device) void {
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

const BloomPipelines = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    downsample: vk.Pipeline = .null,
    upsample: vk.Pipeline = .null,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(device: *const Device) BloomPipelines.InitError!BloomPipelines {
        assert(device.surface != .null);
        assert(bloom_shader_bytes.len % @sizeOf(u32) == 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = bloom_shader_bytes.len,
            .p_code = @ptrCast(&bloom_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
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
            .stage_flags = .{ .fragment = true },
            .offset = 0,
            .size = @sizeOf(BloomPushConstants),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const downsample_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "downsampleMain",
            },
        };
        const upsample_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "upsampleMain",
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

        const opaque_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const opaque_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = opaque_blend_attachments.len,
            .p_attachments = &opaque_blend_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };

        // Upsample accumulates filtered coarser radiance directly onto the target mip in-place.
        const additive_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .true,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .one,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const additive_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = additive_blend_attachments.len,
            .p_attachments = &additive_blend_attachments,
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

        const create_infos = [_]vk.GraphicsPipelineCreateInfo{
            .{
                .p_next = &rendering_info,
                .stage_count = downsample_stages.len,
                .p_stages = &downsample_stages,
                .p_vertex_input_state = &vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_color_blend_state = &opaque_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = layout,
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
                .p_color_blend_state = &additive_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var pipelines = [_]vk.Pipeline{ .null, .null };
        const result = try vk_device.createGraphicsPipelines(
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
            .downsample = pipelines[0],
            .upsample = pipelines[1],
        };
    }

    fn deinit(self: *BloomPipelines, device: *const Device) void {
        assert(self.downsample != .null);
        assert(self.upsample != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.upsample, null);
        vk_device.destroyPipeline(logical_device, self.downsample, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.downsample == .null);
        assert(self.upsample == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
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

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 3,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 4,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 5,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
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
    assert(bloom_shader_bytes.len > 0);
    assert(bloom_shader_bytes.len % @sizeOf(u32) == 0);

    assert(@sizeOf(BloomPushConstants) == 24);
    assert(@offsetOf(BloomPushConstants, "texel_size") == 0);
    assert(@offsetOf(BloomPushConstants, "threshold") == 8);
    assert(@offsetOf(BloomPushConstants, "soft_knee_fraction") == 12);
    assert(@offsetOf(BloomPushConstants, "filter_radius") == 16);
    assert(@offsetOf(BloomPushConstants, "is_first_pass") == 20);
    assert(@sizeOf(BloomPushConstants) <= push_constant_size_max);
    assert(@sizeOf(BloomPushConstants) % 4 == 0);

    assert(@sizeOf(ToneMapPushConstants) == 72);
    assert(@offsetOf(ToneMapPushConstants, "exposure_scale") == 0);
    assert(@offsetOf(ToneMapPushConstants, "saturation") == 4);
    assert(@offsetOf(ToneMapPushConstants, "slope") == 8);
    assert(@offsetOf(ToneMapPushConstants, "offset") == 20);
    assert(@offsetOf(ToneMapPushConstants, "power") == 32);
    assert(@offsetOf(ToneMapPushConstants, "bloom_intensity") == 44);
    assert(@offsetOf(ToneMapPushConstants, "debug_view") == 48);
    assert(@offsetOf(ToneMapPushConstants, "hiz_mip") == 52);
    assert(@offsetOf(ToneMapPushConstants, "clip_near") == 56);
    assert(@offsetOf(ToneMapPushConstants, "clip_far") == 60);
    assert(@offsetOf(ToneMapPushConstants, "is_orthographic") == 64);
    assert(@offsetOf(ToneMapPushConstants, "gi_active") == 68);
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

    var bloom_chain = try BloomChain.init(device, extent);
    errdefer bloom_chain.deinit(device);

    var linear_clamp_sampler = try LinearClampSampler.init(device);
    errdefer linear_clamp_sampler.deinit(device);

    var bloom_pipelines = try BloomPipelines.init(device);
    errdefer bloom_pipelines.deinit(device);

    const tonemap_pipeline = try ToneMapPipeline.init(device, swapchain_format);

    hdr_image.logSummary("3D HDR color buffer");
    bloom_chain.image.logSummary("3D HDR bloom pyramid");
    return .{
        .hdr_image = hdr_image,
        .bloom_chain = bloom_chain,
        .linear_clamp_sampler = linear_clamp_sampler,
        .bloom_pipelines = bloom_pipelines,
        .tonemap_pipeline = tonemap_pipeline,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.hdr_image.image != .null);
    assert(self.bloom_chain.image.image != .null);
    assert(self.linear_clamp_sampler.handle != .null);
    assert(self.bloom_pipelines.downsample != .null);
    assert(self.tonemap_pipeline.handle != .null);

    self.tonemap_pipeline.deinit(device);
    self.bloom_pipelines.deinit(device);
    self.linear_clamp_sampler.deinit(device);
    self.bloom_chain.deinit(device);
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
        // Allocate both replacement targets before tearing down the old ones so allocation
        // failure leaves `self` untouched.
        var replacement_hdr = try createHDRImage(device, extent);
        errdefer replacement_hdr.deinit(device);

        const replacement_bloom = try BloomChain.init(device, extent);

        self.bloom_chain.deinit(device);
        self.hdr_image.deinit(device);
        self.hdr_image = replacement_hdr;
        self.bloom_chain = replacement_bloom;
        self.hdr_image.logSummary("3D HDR color buffer");
        self.bloom_chain.image.logSummary("3D HDR bloom pyramid");
    }

    if (swapchain_format != self.tonemap_pipeline.color_format) {
        const replacement_pipeline = try ToneMapPipeline.init(device, swapchain_format);
        self.tonemap_pipeline.deinit(device);
        self.tonemap_pipeline = replacement_pipeline;
    }
}

/// Runs optional 5-mip dual-filter HDR bloom on `hdr_image` (no swapchain dependency) and
/// transitions `hdr_image` plus bloom mip 0 (when active) into `.shader_read_only_optimal` for
/// the subsequent `recordToneMapPass`. Returns whether bloom ran.
pub fn recordOffscreenBloomPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    extent: vk.Extent2D,
    post_process: PostProcess3D,
    debug_view: DebugView,
) bool {
    assert(self.hdr_image.image != .null);
    assert(self.hdr_image.view != .null);
    assert(self.bloom_chain.image.image != .null);
    assert(self.linear_clamp_sampler.handle != .null);
    assert(self.bloom_pipelines.downsample != .null);
    assert(extent.width == self.hdr_image.width);
    assert(extent.height == self.hdr_image.height);

    const vk_device = device.vk_device;
    const run_bloom = debug_view == .lit and post_process.bloom.intensity > 0.0;

    if (run_bloom) {
        self.recordBloomPasses(device, command_buffer, extent, post_process.bloom);

        // Publish final bloom mip 0 writes for `recordToneMapPass` fragment sampling.
        const bloom_to_read = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            self.bloom_chain.image.image,
            .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = 1 },
            .{
                .source_stage_mask = .{ .color_attachment_output = true },
                .source_access_mask = .{ .color_attachment_write = true },
                .target_stage_mask = .{ .fragment_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .color_attachment_optimal,
                .new_layout = .shader_read_only_optimal,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = bloom_to_read.len,
            .p_image_memory_barriers = &bloom_to_read,
        });
    } else {
        // Skip all bloom passes; publish `hdr_image` writes for `recordToneMapPass`.
        const hdr_to_read = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(self.hdr_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        })};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = hdr_to_read.len,
            .p_image_memory_barriers = &hdr_to_read,
        });
    }

    return run_bloom;
}

/// Transitions `swapchain_image` into `.color_attachment_optimal` and runs the fullscreen AgX
/// tone-map / debug-inspection pass reading `hdr_image`, optional bloom mip 0, G-Buffer, and Hi-Z
/// prepared by `recordOffscreenBloomPass`. Leaves `swapchain_image` in `.color_attachment_optimal`
/// for an optional 2D HUD overlay pass.
pub fn recordToneMapPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    swapchain_image: vk.Image,
    swapchain_view: vk.ImageView,
    extent: vk.Extent2D,
    post_process: PostProcess3D,
    bloom_enabled: bool,
    debug_inspect: DebugInspectInputs,
) void {
    assert(self.hdr_image.image != .null);
    assert(self.hdr_image.view != .null);
    assert(self.bloom_chain.image.image != .null);
    assert(self.linear_clamp_sampler.handle != .null);
    assert(self.tonemap_pipeline.handle != .null);
    assert(swapchain_image != .null);
    assert(swapchain_view != .null);
    assert(extent.width == self.hdr_image.width);
    assert(extent.height == self.hdr_image.height);
    assert(debug_inspect.hiz_view != .null);
    assert(debug_inspect.hiz_mip_count >= 1);
    assert(debug_inspect.normal_roughness_view != .null);
    assert(debug_inspect.albedo_ao_view != .null);
    assert(std.math.isFinite(debug_inspect.clip_near));
    assert(std.math.isFinite(debug_inspect.clip_far));
    if (debug_inspect.projection == .perspective) {
        assert(debug_inspect.clip_near > 0.0);
    }
    assert(debug_inspect.clip_far > debug_inspect.clip_near);
    const expected_bloom = debug_inspect.debug_view == .lit and post_process.bloom.intensity > 0.0;
    assert(bloom_enabled == expected_bloom);

    const vk_device = device.vk_device;
    const run_bloom = bloom_enabled;

    const swapchain_to_color = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(swapchain_image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .color_attachment_output = true },
        .target_access_mask = .{ .color_attachment_write = true },
        .old_layout = .undefined,
        .new_layout = .color_attachment_optimal,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = swapchain_to_color.len,
        .p_image_memory_barriers = &swapchain_to_color,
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

    // When bloom is skipped, bind `hdr_image.view` (guaranteed `.shader_read_only_optimal`) into
    // binding 1 alongside `bloom_intensity = 0.0` so validation never sees an undefined bloom mip.
    const bloom_view = if (run_bloom) self.bloom_chain.mip_views[0] else self.hdr_image.view;
    assert(bloom_view != .null);

    const hdr_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = self.hdr_image.view,
        .image_layout = .shader_read_only_optimal,
    }};
    const bloom_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = bloom_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const sampler_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = self.linear_clamp_sampler.handle,
        .image_view = .null,
        .image_layout = .undefined,
    }};
    const hiz_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = debug_inspect.hiz_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const normal_roughness_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = debug_inspect.normal_roughness_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const albedo_ao_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = debug_inspect.albedo_ao_view,
        .image_layout = .shader_read_only_optimal,
    }};
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.tonemap_pipeline.layout,
        0,
        &.{
            .{
                .dst_set = .null,
                .dst_binding = 0,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &hdr_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 1,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &bloom_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 3,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &hiz_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 4,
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
                .p_image_info = &albedo_ao_infos,
            },
        },
    );

    const exposure_scale = std.math.exp2(post_process.exposure_ev);
    assert(std.math.isFinite(exposure_scale));
    assert(exposure_scale > 0.0);

    const clamped_hiz_mip = @min(debug_inspect.hiz_mip, debug_inspect.hiz_mip_count - 1);
    const push_constants: ToneMapPushConstants = .{
        .exposure_scale = exposure_scale,
        .saturation = post_process.look.saturation,
        .slope = post_process.look.slope.toArray(),
        .offset = post_process.look.offset.toArray(),
        .power = post_process.look.power.toArray(),
        .bloom_intensity = if (run_bloom) post_process.bloom.intensity else 0.0,
        .debug_view = @backingInt(debug_inspect.debug_view),
        .hiz_mip = clamped_hiz_mip,
        .clip_near = debug_inspect.clip_near,
        .clip_far = debug_inspect.clip_far,
        .is_orthographic = @intFromBool(debug_inspect.projection == .orthographic),
        .gi_active = @intFromBool(debug_inspect.gi_active),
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

/// Records the progressive 13-tap downsample and 9-tap additive tent upsample across
/// `self.bloom_chain`. Leaves `hdr_image` in `.shader_read_only_optimal` and bloom mip 0 in
/// `.color_attachment_optimal` ready for the pre-tonemap flush.
fn recordBloomPasses(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    hdr_extent: vk.Extent2D,
    bloom: Bloom3D,
) void {
    assert(self.bloom_chain.mip_count >= 1);
    assert(self.bloom_chain.mip_count <= BloomChain.mip_count_max);

    const vk_device = device.vk_device;
    const bloom_image = self.bloom_chain.image.image;
    const mip_count = self.bloom_chain.mip_count;
    // Clamp push-constant inputs on the CPU so Release builds degrade predictably on NaN/Inf
    // instead of relying on SPIR-V `FClamp` behavior for NaN operands.
    const clamped_threshold: f32 = if (std.math.isFinite(bloom.threshold))
        @max(bloom.threshold, 0.0)
    else
        0.0;
    const clamped_soft_knee_fraction: f32 = std.math.clamp(
        bloom.soft_knee_fraction,
        0.0,
        1.0,
    );
    const clamped_filter_radius: f32 = if (std.math.isFinite(bloom.filter_radius))
        @max(bloom.filter_radius, 0.0)
    else
        0.0;

    // Transition HDR color writes for pass-0 sampling and discard all shared bloom mips after
    // waiting on the prior frame's fragment-shader bloom/tonemap reads.
    const pre_bloom_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(self.hdr_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
        makeImageBarrier(
            bloom_image,
            .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = mip_count },
            .{
                .source_stage_mask = .{ .fragment_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .color_attachment_output = true },
                .target_access_mask = .{ .color_attachment_write = true },
                .old_layout = .undefined,
                .new_layout = .color_attachment_optimal,
            },
        ),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_bloom_barriers.len,
        .p_image_memory_barriers = &pre_bloom_barriers,
    });

    // Progressive 13-tap downsample: `hdr_image` -> mip 0 -> ... -> mip `mip_count - 1`.
    var mip_index: u32 = 0;
    while (mip_index < mip_count) : (mip_index += 1) {
        const source_view = if (mip_index == 0)
            self.hdr_image.view
        else
            self.bloom_chain.mip_views[@as(usize, mip_index - 1)];
        const source_extent = if (mip_index == 0)
            hdr_extent
        else
            self.bloom_chain.mip_extents[@as(usize, mip_index - 1)];
        const target_view = self.bloom_chain.mip_views[@as(usize, mip_index)];
        const target_extent = self.bloom_chain.mip_extents[@as(usize, mip_index)];

        self.recordBloomStep(
            device,
            command_buffer,
            self.bloom_pipelines.downsample,
            .dont_care,
            source_view,
            source_extent,
            target_view,
            target_extent,
            .{
                .texel_size = .{
                    1.0 / @as(f32, @floatFromInt(source_extent.width)),
                    1.0 / @as(f32, @floatFromInt(source_extent.height)),
                },
                .threshold = clamped_threshold,
                .soft_knee_fraction = clamped_soft_knee_fraction,
                .filter_radius = clamped_filter_radius,
                .is_first_pass = @intFromBool(mip_index == 0),
            },
        );

        // Leave the coarsest mip in `.color_attachment_optimal`; upsample (or pre-tonemap when
        // `mip_count == 1`) transitions it to `.shader_read_only_optimal`.
        if (mip_index + 1 < mip_count) {
            const mip_to_read = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
                bloom_image,
                .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = mip_index,
                    .level_count = 1,
                },
                .{
                    .source_stage_mask = .{ .color_attachment_output = true },
                    .source_access_mask = .{ .color_attachment_write = true },
                    .target_stage_mask = .{ .fragment_shader = true },
                    .target_access_mask = .{ .shader_sampled_read = true },
                    .old_layout = .color_attachment_optimal,
                    .new_layout = .shader_read_only_optimal,
                },
            )};
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = mip_to_read.len,
                .p_image_memory_barriers = &mip_to_read,
            });
        }
    }

    // Progressive 9-tap tent upsample with hardware additive blending: `mip_count - 1` -> ... -> 0.
    var source_mip = mip_count - 1;
    while (source_mip > 0) : (source_mip -= 1) {
        const target_mip = source_mip - 1;
        const upsample_barriers = [_]vk.ImageMemoryBarrier2{
            makeImageBarrier(
                bloom_image,
                .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = source_mip,
                    .level_count = 1,
                },
                .{
                    .source_stage_mask = .{ .color_attachment_output = true },
                    .source_access_mask = .{ .color_attachment_write = true },
                    .target_stage_mask = .{ .fragment_shader = true },
                    .target_access_mask = .{ .shader_sampled_read = true },
                    .old_layout = .color_attachment_optimal,
                    .new_layout = .shader_read_only_optimal,
                },
            ),
            makeImageBarrier(
                bloom_image,
                .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = target_mip,
                    .level_count = 1,
                },
                .{
                    .source_stage_mask = .{ .fragment_shader = true },
                    .source_access_mask = .{},
                    .target_stage_mask = .{ .color_attachment_output = true },
                    .target_access_mask = .{
                        .color_attachment_read = true,
                        .color_attachment_write = true,
                    },
                    .old_layout = .shader_read_only_optimal,
                    .new_layout = .color_attachment_optimal,
                },
            ),
        };
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = upsample_barriers.len,
            .p_image_memory_barriers = &upsample_barriers,
        });

        const source_view = self.bloom_chain.mip_views[@as(usize, source_mip)];
        const source_extent = self.bloom_chain.mip_extents[@as(usize, source_mip)];
        const target_view = self.bloom_chain.mip_views[@as(usize, target_mip)];
        const target_extent = self.bloom_chain.mip_extents[@as(usize, target_mip)];

        self.recordBloomStep(
            device,
            command_buffer,
            self.bloom_pipelines.upsample,
            .load,
            source_view,
            source_extent,
            target_view,
            target_extent,
            .{
                .texel_size = .{
                    1.0 / @as(f32, @floatFromInt(source_extent.width)),
                    1.0 / @as(f32, @floatFromInt(source_extent.height)),
                },
                .threshold = clamped_threshold,
                .soft_knee_fraction = clamped_soft_knee_fraction,
                .filter_radius = clamped_filter_radius,
                .is_first_pass = 0,
            },
        );
    }
}

fn recordBloomStep(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    pipeline: vk.Pipeline,
    load_op: vk.AttachmentLoadOp,
    source_view: vk.ImageView,
    source_extent: vk.Extent2D,
    target_view: vk.ImageView,
    target_extent: vk.Extent2D,
    push_constants: BloomPushConstants,
) void {
    assert(pipeline != .null);
    assert(source_view != .null);
    assert(target_view != .null);
    assert(source_view != target_view);
    assert(source_extent.width > 0);
    assert(source_extent.height > 0);
    assert(target_extent.width > 0);
    assert(target_extent.height > 0);

    const vk_device = device.vk_device;
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = target_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = load_op,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = target_extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
    });

    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(target_extent.width),
        .height = @floatFromInt(target_extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    const scissor = vk.Rect2D{
        .offset = .{ .x = 0, .y = 0 },
        .extent = target_extent,
    };
    vk_device.cmdBindPipeline(command_buffer, .graphics, pipeline);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const source_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = source_view,
        .image_layout = .shader_read_only_optimal,
    }};
    const sampler_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = self.linear_clamp_sampler.handle,
        .image_view = .null,
        .image_layout = .undefined,
    }};
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.bloom_pipelines.layout,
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
                .descriptor_type = .sampler,
                .p_image_info = &sampler_infos,
            },
        },
    );
    vk_device.cmdPushConstants(
        command_buffer,
        self.bloom_pipelines.layout,
        .{ .fragment = true },
        0,
        @sizeOf(BloomPushConstants),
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
        // Keep `hdr_image` attachment + sampled only (no `.storage`) so Apple Silicon Metal and
        // desktop DCC/CCS lossless framebuffer compression stay active.
        .usage = .{ .color_attachment = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}
