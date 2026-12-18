const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Renderer = @import("../renderer.zig");
const Vertex3D = Renderer.Vertex3D;
const SkinnedVertex3D = Renderer.SkinnedVertex3D;
const ShadowResolution = Renderer.ShadowResolution;
const Shadow3D = Renderer.Shadow3D;
const math = @import("../math.zig");
const Vec3 = math.Vec3;
const Quaternion = math.Quaternion;
const Mat4 = math.Mat4;
const OrthographicCamera = @import("../camera.zig").OrthographicCamera;

const Device = @import("device.zig");
const resources = @import("resources.zig");
const HostBuffer = resources.HostBuffer;
const DeviceBuffer = resources.DeviceBuffer;
const GPUImage = resources.GPUImage;
const makeImageBarrier = resources.makeImageBarrier;

const Self = @This();

depth_image: GPUImage,
sampler: ShadowSampler,
pipeline: ShadowPipeline,
active_resolution: u32,

pub const depth_format: vk.Format = .d32_sfloat;
pub const dummy_resolution: u32 = 1;
pub const default_resolution: u32 = ShadowResolution.medium_2048.pixels();

pub const InitError =
    GPUImage.InitError ||
    ShadowSampler.InitError ||
    ShadowPipeline.InitError;

pub const ResizeError =
    vk.DeviceWrapper.DeviceWaitIdleError ||
    GPUImage.InitError;

pub const LightFrustum = struct {
    view_projection: Mat4,
    texel_world_size: f32,
};

pub const DrawBatch = struct {
    vertex_buffer: *const DeviceBuffer,
    index_buffer: *const DeviceBuffer,
    indirect_buffer: *const HostBuffer,
    indirect_offset_bytes: vk.DeviceSize,
    commands: []const vk.DrawIndexedIndirectCommand,
};

pub const PassInputs = struct {
    uniform_buffer: *const HostBuffer,
    instance_buffer: *const HostBuffer,
    skinned_instance_buffer: *const HostBuffer,
    joint_buffer: *const HostBuffer,
    static_batch: DrawBatch,
    skinned_batch: DrawBatch,
};

const shadow_shader_bytes align(@alignOf(u32)) = @embedFile("shadow_shader").*;

const ShadowSampler = struct {
    handle: vk.Sampler = .null,
    uses_linear_pcf: bool = false,

    const InitError = vk.DeviceWrapper.CreateSamplerError;

    fn init(device: *const Device) ShadowSampler.InitError!ShadowSampler {
        assert(device.surface != .null);
        const format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
            device.selected_device.handle,
            depth_format,
        );
        const uses_linear_pcf =
            format_properties.optimal_tiling_features.sampled_image_filter_linear;
        const filter: vk.Filter = if (uses_linear_pcf) .linear else .nearest;

        // `less_or_equal` returns 1.0 when receiver depth <= caster depth; white border keeps
        // samples outside the shadow box lit.
        const handle = try device.vk_device.createSampler(device.logical_device, &.{
            .mag_filter = filter,
            .min_filter = filter,
            .mipmap_mode = .nearest,
            .address_mode_u = .clamp_to_border,
            .address_mode_v = .clamp_to_border,
            .address_mode_w = .clamp_to_border,
            .mip_lod_bias = 0.0,
            .anisotropy_enable = .false,
            .max_anisotropy = 1.0,
            .compare_enable = .true,
            .compare_op = .less_or_equal,
            .min_lod = 0.0,
            .max_lod = 0.0,
            .border_color = .float_opaque_white,
            .unnormalized_coordinates = .false,
        }, null);
        assert(handle != .null);

        std.log.info(
            "Shadow comparison sampler: filter={t}, compare_op=less_or_equal, border=white",
            .{filter},
        );
        return .{
            .handle = handle,
            .uses_linear_pcf = uses_linear_pcf,
        };
    }

    fn deinit(self: *ShadowSampler, device: *const Device) void {
        assert(self.handle != .null);
        device.vk_device.destroySampler(device.logical_device, self.handle, null);
        self.* = .{};
        assert(self.handle == .null);
    }
};

const ShadowPipeline = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    static_handle: vk.Pipeline = .null,
    skinned_handle: vk.Pipeline = .null,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(device: *const Device) ShadowPipeline.InitError!ShadowPipeline {
        assert(device.surface != .null);
        assert(shadow_shader_bytes.len % @sizeOf(u32) == 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = shadow_shader_bytes.len,
            .p_code = @ptrCast(&shadow_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .uniform_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 3,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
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
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        // Depth-only pass: vertex stage only, no color attachments.
        const static_shader_stages = [_]vk.PipelineShaderStageCreateInfo{.{
            .stage = .{ .vertex = true },
            .module = shader_module,
            .p_name = "vertexMainStatic",
        }};
        const skinned_shader_stages = [_]vk.PipelineShaderStageCreateInfo{.{
            .stage = .{ .vertex = true },
            .module = shader_module,
            .p_name = "vertexMainSkinned",
        }};

        // Rigid meshes fetch only `position` (location 0) from `Vertex3D`.
        const static_vertex_bindings = [_]vk.VertexInputBindingDescription{.{
            .binding = 0,
            .stride = @sizeOf(Vertex3D),
            .input_rate = .vertex,
        }};
        const static_vertex_attributes = [_]vk.VertexInputAttributeDescription{.{
            .location = 0,
            .binding = 0,
            .format = .r32g32b32_sfloat,
            .offset = @offsetOf(Vertex3D, "position"),
        }};
        const static_vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = static_vertex_bindings.len,
            .p_vertex_binding_descriptions = &static_vertex_bindings,
            .vertex_attribute_description_count = static_vertex_attributes.len,
            .p_vertex_attribute_descriptions = &static_vertex_attributes,
        };

        // Skinned meshes fetch `position`, `joints`, and `weights` from `SkinnedVertex3D`.
        const skinned_vertex_bindings = [_]vk.VertexInputBindingDescription{.{
            .binding = 0,
            .stride = @sizeOf(SkinnedVertex3D),
            .input_rate = .vertex,
        }};
        const skinned_vertex_attributes = [_]vk.VertexInputAttributeDescription{
            .{
                .location = 0,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(SkinnedVertex3D, "position"),
            },
            .{
                .location = 4,
                .binding = 0,
                .format = .r16g16b16a16_uint,
                .offset = @offsetOf(SkinnedVertex3D, "joints"),
            },
            .{
                .location = 5,
                .binding = 0,
                .format = .r16g16b16a16_unorm,
                .offset = @offsetOf(SkinnedVertex3D, "weights"),
            },
        };
        const skinned_vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = skinned_vertex_bindings.len,
            .p_vertex_binding_descriptions = &skinned_vertex_bindings,
            .vertex_attribute_description_count = skinned_vertex_attributes.len,
            .p_vertex_attribute_descriptions = &skinned_vertex_attributes,
        };

        const input_assembly_state = vk.PipelineInputAssemblyStateCreateInfo{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };
        const viewport_state = vk.PipelineViewportStateCreateInfo{
            .viewport_count = 1,
            .scissor_count = 1,
        };
        const rasterization_state = vk.PipelineRasterizationStateCreateInfo{
            .depth_clamp_enable = if (device.selected_device.supports_depth_clamp)
                .true
            else
                .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .cull_mode = .{ .back = true },
            .front_face = .counter_clockwise,
            .depth_bias_enable = .true,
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
        const no_stencil = vk.StencilOpState{
            .fail_op = .keep,
            .pass_op = .keep,
            .depth_fail_op = .keep,
            .compare_op = .always,
            .compare_mask = 0,
            .write_mask = 0,
            .reference = 0,
        };
        const depth_stencil_state = vk.PipelineDepthStencilStateCreateInfo{
            .depth_test_enable = .true,
            .depth_write_enable = .true,
            .depth_compare_op = .less,
            .depth_bounds_test_enable = .false,
            .stencil_test_enable = .false,
            .front = no_stencil,
            .back = no_stencil,
            .min_depth_bounds = 0.0,
            .max_depth_bounds = 1.0,
        };
        // Dynamic depth bias allows per-frame bias changes without rebuilding the pipeline.
        const dynamic_states = [_]vk.DynamicState{ .viewport, .scissor, .depth_bias };
        const dynamic_state = vk.PipelineDynamicStateCreateInfo{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        };
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = 0,
            .p_color_attachment_formats = null,
            .depth_attachment_format = depth_format,
            .stencil_attachment_format = .undefined,
        };

        const create_infos = [_]vk.GraphicsPipelineCreateInfo{
            .{
                .p_next = &rendering_info,
                .stage_count = static_shader_stages.len,
                .p_stages = &static_shader_stages,
                .p_vertex_input_state = &static_vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_depth_stencil_state = &depth_stencil_state,
                .p_color_blend_state = null,
                .p_dynamic_state = &dynamic_state,
                .layout = layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .p_next = &rendering_info,
                .stage_count = skinned_shader_stages.len,
                .p_stages = &skinned_shader_stages,
                .p_vertex_input_state = &skinned_vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_depth_stencil_state = &depth_stencil_state,
                .p_color_blend_state = null,
                .p_dynamic_state = &dynamic_state,
                .layout = layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var pipelines = [_]vk.Pipeline{ .null, .null };
        errdefer {
            for (pipelines) |handle| {
                if (handle != .null) vk_device.destroyPipeline(logical_device, handle, null);
            }
        }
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
            .static_handle = pipelines[0],
            .skinned_handle = pipelines[1],
        };
    }

    fn deinit(self: *ShadowPipeline, device: *const Device) void {
        assert(self.static_handle != .null);
        assert(self.skinned_handle != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.skinned_handle, null);
        vk_device.destroyPipeline(logical_device, self.static_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.static_handle == .null);
        assert(self.skinned_handle == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

comptime {
    assert(shadow_shader_bytes.len > 0);
    assert(shadow_shader_bytes.len % @sizeOf(u32) == 0);
}

pub fn init(device: *const Device) InitError!Self {
    assert(device.surface != .null);

    var depth_image = try createShadowImage(device, default_resolution);
    errdefer depth_image.deinit(device);

    var sampler = try ShadowSampler.init(device);
    errdefer sampler.deinit(device);

    const pipeline = try ShadowPipeline.init(device);

    depth_image.logSummary("3D directional shadow map");
    return .{
        .depth_image = depth_image,
        .sampler = sampler,
        .pipeline = pipeline,
        .active_resolution = default_resolution,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.depth_image.image != .null);
    assert(self.sampler.handle != .null);
    assert(self.pipeline.static_handle != .null);
    assert(self.pipeline.skinned_handle != .null);

    self.pipeline.deinit(device);
    self.sampler.deinit(device);
    self.depth_image.deinit(device);
    self.* = undefined;
}

/// Recreates `depth_image` when the requested resolution or enabled state changes.
/// Allocates the replacement before destroying the old image so OOM leaves `self` intact.
pub fn ensureResolution(
    self: *Self,
    device: *const Device,
    shadow: Shadow3D,
) ResizeError!void {
    assert(self.depth_image.image != .null);
    const target_resolution: u32 = if (shadow.enabled)
        shadow.resolution.pixels()
    else
        dummy_resolution;
    if (target_resolution == self.active_resolution) return;

    try device.vk_device.deviceWaitIdle(device.logical_device);

    const replacement = try createShadowImage(device, target_resolution);
    self.depth_image.deinit(device);
    self.depth_image = replacement;
    self.active_resolution = target_resolution;
    self.depth_image.logSummary("3D directional shadow map");
}

/// Builds an orthographic light view-projection matrix with `shadow.center` snapped to integer
/// shadow texels so moving the focus point does not cause edge swimming.
pub fn computeLightFrustum(to_light: Vec3, shadow: Shadow3D) LightFrustum {
    const unit_to_light = to_light.normalize();
    const sun_up = if (@abs(unit_to_light.y) > 0.99) Vec3.unit_z else Vec3.unit_y;
    const light_rotation = Quaternion.lookAt(Vec3.zero, unit_to_light.negate(), sun_up);
    const right = light_rotation.rotateVector(Vec3.unit_x);
    const up = light_rotation.rotateVector(Vec3.unit_y);
    const back = light_rotation.rotateVector(Vec3.unit_z);

    const resolution_float: f32 = @floatFromInt(shadow.resolution.pixels());
    assert(resolution_float > 0.0);
    const texel_world_size = (2.0 * shadow.half_extent_meters) / resolution_float;
    assert(std.math.isFinite(texel_world_size));
    assert(texel_world_size > 0.0);

    const snapped_x = @floor(shadow.center.dot(right) / texel_world_size) * texel_world_size;
    const snapped_y = @floor(shadow.center.dot(up) / texel_world_size) * texel_world_size;
    const snapped_center = right.scale(snapped_x)
        .add(up.scale(snapped_y))
        .add(back.scale(shadow.center.dot(back)));

    const light_camera: OrthographicCamera = .{
        .position = snapped_center,
        .rotation = light_rotation,
        .left = -shadow.half_extent_meters,
        .right = shadow.half_extent_meters,
        .bottom = -shadow.half_extent_meters,
        .top = shadow.half_extent_meters,
        .clip_near = -shadow.half_depth_meters,
        .clip_far = shadow.half_depth_meters,
    };
    return .{
        .view_projection = light_camera.viewProjectionMatrix(),
        .texel_world_size = texel_world_size,
    };
}

pub fn activeResolution(self: *const Self) ?ShadowResolution {
    return ShadowResolution.fromPixels(self.active_resolution);
}

pub fn rejectionReasonFromError(err: ResizeError) Renderer.ShadowRejectionReason {
    return switch (err) {
        error.OutOfHostMemory, error.OutOfDeviceMemory => .out_of_memory,
        else => .device_error,
    };
}

pub fn matchesResolution(self: *const Self, resolution: ShadowResolution) bool {
    const expected_resolution = resolution.pixels();
    return self.active_resolution == expected_resolution and
        self.depth_image.width == expected_resolution and
        self.depth_image.height == expected_resolution;
}

/// Records the depth-only shadow pass for both rigid and skinned shadow casters (or transitions
/// the current target when disabled) and leaves `self.depth_image` in `.shader_read_only_optimal`.
/// Returns the total Vulkan draw calls issued (`0..2` under multi-draw indirect).
pub fn recordShadowPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    inputs: PassInputs,
    shadow: Shadow3D,
) u32 {
    assert(self.depth_image.image != .null);
    assert(self.depth_image.view != .null);
    assert(self.pipeline.static_handle != .null);
    assert(self.pipeline.skinned_handle != .null);
    assert(self.active_resolution > 0);
    assert(self.depth_image.width == self.active_resolution);
    assert(self.depth_image.height == self.active_resolution);
    assert(inputs.uniform_buffer.handle != .null);
    assert(inputs.instance_buffer.handle != .null);
    assert(inputs.skinned_instance_buffer.handle != .null);
    assert(inputs.joint_buffer.handle != .null);
    assertBatchValid(inputs.static_batch);
    assertBatchValid(inputs.skinned_batch);

    const vk_device = device.vk_device;

    const can_render_shadows = shadow.enabled and self.matchesResolution(shadow.resolution);
    if (!can_render_shadows) {
        if (shadow.enabled and builtin.mode == .debug) {
            @panic("ShadowMap.recordShadowPass called with mismatched shadow resolution");
        }
        const skip_to_read = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            self.depth_image.image,
            .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
            .{
                .source_stage_mask = .{ .fragment_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .fragment_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .undefined,
                .new_layout = .shader_read_only_optimal,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = skip_to_read.len,
            .p_image_memory_barriers = &skip_to_read,
        });
        return 0;
    }

    assert(self.active_resolution == shadow.resolution.pixels());
    assert(self.depth_image.width == self.active_resolution);
    assert(self.depth_image.height == self.active_resolution);

    // Wait for the previous frame's fragment shader reads before overwriting the shared shadow map.
    const pre_shadow_barriers = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
        self.depth_image.image,
        .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
        .{
            .source_stage_mask = .{ .fragment_shader = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
            .target_access_mask = .{
                .depth_stencil_attachment_read = true,
                .depth_stencil_attachment_write = true,
            },
            .old_layout = .undefined,
            .new_layout = .depth_stencil_attachment_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_shadow_barriers.len,
        .p_image_memory_barriers = &pre_shadow_barriers,
    });

    const shadow_extent: vk.Extent2D = .{
        .width = self.active_resolution,
        .height = self.active_resolution,
    };
    const depth_attachment = vk.RenderingAttachmentInfo{
        .image_view = self.depth_image.view,
        .image_layout = .depth_stencil_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .store,
        .clear_value = .{ .depth_stencil = .{ .depth = 1.0, .stencil = 0 } },
    };
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = shadow_extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = 0,
        .p_color_attachments = null,
        .p_depth_attachment = &depth_attachment,
    });

    var draw_call_count: u32 = 0;
    const has_any_draws = inputs.static_batch.commands.len > 0 or
        inputs.skinned_batch.commands.len > 0;
    if (has_any_draws) {
        const viewport = vk.Viewport{
            .x = 0.0,
            .y = 0.0,
            .width = @floatFromInt(shadow_extent.width),
            .height = @floatFromInt(shadow_extent.height),
            .min_depth = 0.0,
            .max_depth = 1.0,
        };
        const scissor = vk.Rect2D{
            .offset = .{ .x = 0, .y = 0 },
            .extent = shadow_extent,
        };
        vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
        vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});
        vk_device.cmdSetDepthBias(
            command_buffer,
            shadow.bias.depth_constant,
            0.0,
            shadow.bias.depth_slope,
        );

        const instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = inputs.instance_buffer.handle,
            .offset = 0,
            .range = inputs.instance_buffer.size_bytes,
        }};
        const uniform_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = inputs.uniform_buffer.handle,
            .offset = 0,
            .range = inputs.uniform_buffer.size_bytes,
        }};
        const skinned_instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = inputs.skinned_instance_buffer.handle,
            .offset = 0,
            .range = inputs.skinned_instance_buffer.size_bytes,
        }};
        const joint_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = inputs.joint_buffer.handle,
            .offset = 0,
            .range = inputs.joint_buffer.size_bytes,
        }};
        vk_device.cmdPushDescriptorSet(command_buffer, .graphics, self.pipeline.layout, 0, &.{
            .{
                .dst_set = .null,
                .dst_binding = 0,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &instance_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 1,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .uniform_buffer,
                .p_buffer_info = &uniform_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &skinned_instance_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 3,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &joint_buffer_infos,
            },
        });

        if (inputs.static_batch.commands.len > 0) {
            draw_call_count += recordShadowBatch(
                device,
                command_buffer,
                self.pipeline.static_handle,
                inputs.static_batch,
            );
        }
        if (inputs.skinned_batch.commands.len > 0) {
            draw_call_count += recordShadowBatch(
                device,
                command_buffer,
                self.pipeline.skinned_handle,
                inputs.skinned_batch,
            );
        }
    }

    vk_device.cmdEndRendering(command_buffer);

    // Flush shadow depth writes before the main pass samples the shadow map.
    const post_shadow_barriers = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
        self.depth_image.image,
        .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
        .{
            .source_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
            .source_access_mask = .{ .depth_stencil_attachment_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .depth_stencil_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = post_shadow_barriers.len,
        .p_image_memory_barriers = &post_shadow_barriers,
    });

    return draw_call_count;
}

fn assertBatchValid(batch: DrawBatch) void {
    assert(batch.vertex_buffer.handle != .null);
    assert(batch.index_buffer.handle != .null);
    assert(batch.indirect_buffer.handle != .null);
    assert(batch.indirect_offset_bytes <= batch.indirect_buffer.size_bytes);
    const commands_size_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, batch.commands.len) * @sizeOf(vk.DrawIndexedIndirectCommand);
    assert(commands_size_bytes <= batch.indirect_buffer.size_bytes - batch.indirect_offset_bytes);
}

fn recordShadowBatch(
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    pipeline: vk.Pipeline,
    batch: DrawBatch,
) u32 {
    assert(pipeline != .null);
    assert(batch.commands.len > 0);

    const vk_device = device.vk_device;
    vk_device.cmdBindPipeline(command_buffer, .graphics, pipeline);
    vk_device.cmdBindVertexBuffers(command_buffer, 0, &.{batch.vertex_buffer.handle}, &.{0});
    vk_device.cmdBindIndexBuffer(command_buffer, batch.index_buffer.handle, 0, .uint32);

    const can_multi_draw = device.selected_device.supports_multi_draw_indirect and
        batch.commands.len <= device.selected_device.max_draw_indirect_count;
    if (can_multi_draw) {
        vk_device.cmdDrawIndexedIndirect(
            command_buffer,
            batch.indirect_buffer.handle,
            batch.indirect_offset_bytes,
            @intCast(batch.commands.len),
            @sizeOf(vk.DrawIndexedIndirectCommand),
        );
        return 1;
    }

    for (batch.commands) |command| {
        assert(command.index_count > 0);
        assert(command.instance_count > 0);
        assert(command.vertex_offset >= 0);
        vk_device.cmdDrawIndexed(
            command_buffer,
            command.index_count,
            command.instance_count,
            command.first_index,
            command.vertex_offset,
            command.first_instance,
        );
    }
    return @intCast(batch.commands.len);
}

fn createShadowImage(device: *const Device, resolution: u32) GPUImage.InitError!GPUImage {
    assert(resolution > 0);
    assert(resolution <= GPUImage.dimension_max);
    return GPUImage.init(device, .{
        .width = resolution,
        .height = resolution,
        .mip_levels = 1,
        .format = depth_format,
        .usage = .{ .depth_stencil_attachment = true, .sampled = true },
        .aspect_mask = .{ .depth = true },
    });
}
