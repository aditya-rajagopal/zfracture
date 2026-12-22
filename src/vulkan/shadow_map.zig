const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Renderer = @import("../renderer.zig");
const Vertex3D = Renderer.Vertex3D;
const SkinnedVertex3D = Renderer.SkinnedVertex3D;
const ShadowResolution = Renderer.ShadowResolution;
const Shadow3D = Renderer.Shadow3D;
const View3D = Renderer.View3D;
const math = @import("../math.zig");
const Vec3 = math.Vec3;
const Quaternion = math.Quaternion;
const Mat4 = math.Mat4;
const camera = @import("../camera.zig");
const OrthographicCamera = camera.OrthographicCamera;
const PerspectiveCamera = camera.PerspectiveCamera;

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

/// Where a depth pass draws, and from which side.
pub const DepthTarget = struct {
    image: *const GPUImage,
    view_projection: Mat4,
    /// Stages that read `image` after the pass, in this frame and in the last one.
    read_stage: vk.PipelineStageFlags2,
    depth_bias_constant: f32 = 0.0,
    depth_bias_slope: f32 = 0.0,
};

pub const PassInputs = struct {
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
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 2,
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
        const push_constant_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .vertex = true },
            .offset = 0,
            .size = @sizeOf(Mat4),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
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

const LightBasis = struct {
    right: Vec3,
    up: Vec3,
    back: Vec3,
    rotation: Quaternion,
};

const LightBoundsF64 = struct {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_z: f64,
    max_z: f64,
};

// Keep at least 4 texels past every visible receiver edge so even the widest 7x7 tent filter
// (+/-3.5 texels) never touches the shadow border inside the viewport.
const shadow_border_texels: u32 = 4;
const shadow_extent_meters_min: f64 = 1.0;
// Quantize fitted XY spans to powers of 2^(1/8) (~9% steps) so smooth zoom, gentle elevation
// changes, or sub-pixel camera jitter keep a stable snap grid instead of swimming every frame.
const shadow_span_steps_per_octave: f64 = 8.0;
const receiver_depth_margin_meters: f64 = 2.0;
const parallel_axis_length_sq_min: f32 = 1e-4;
const clip_w_epsilon_f64: f64 = 1e-12;
const slab_edge_dy_epsilon_f64: f64 = 1e-12;
const frustum_corner_count: usize = 8;
const frustum_edge_count: usize = 12;
const clipped_point_capacity: usize = frustum_corner_count + frustum_edge_count * 2;

/// Builds a tight orthographic light view-projection matrix around the visible portion of `view`
/// clipped to `[shadow.receiver_height_meters_min, shadow.receiver_height_meters_max]` and
/// `shadow.distance_meters_max`.
///
/// The light X axis aligns with the screen's horizontal axis to avoid diagonal corner waste,
/// camera-relative unprojection avoids far-from-origin cancellation drift, geometric span steps
/// keep the grid steady across small zoom or elevation changes, and the light-space origin snaps
/// to integer texels to eliminate edge swimming while panning.
pub fn computeLightFrustum(view: View3D, to_light: Vec3, shadow: Shadow3D) LightFrustum {
    assert(std.math.isFinite(view.clip_near));
    assert(std.math.isFinite(view.clip_far));
    assert(view.clip_far > view.clip_near);
    assert(std.math.isFinite(view.camera_position.x));
    assert(std.math.isFinite(view.camera_position.y));
    assert(std.math.isFinite(view.camera_position.z));
    assert(std.math.isFinite(shadow.receiver_height_meters_min));
    assert(std.math.isFinite(shadow.receiver_height_meters_max));
    assert(shadow.receiver_height_meters_max > shadow.receiver_height_meters_min);
    assert(std.math.isFinite(shadow.distance_meters_max));
    assert(shadow.distance_meters_max > 0.0);
    assert(std.math.isFinite(shadow.caster_depth_padding_meters));
    assert(shadow.caster_depth_padding_meters >= 0.0);

    const basis = buildLightBasis(view.view_matrix, to_light.normalize());
    const frustum_corners = computeCameraRelativeFrustumCorners(view, shadow.distance_meters_max);

    const camera_y: f64 = @floatCast(view.camera_position.y);
    const slab_min_y = @as(f64, shadow.receiver_height_meters_min) - camera_y;
    const slab_max_y = @as(f64, shadow.receiver_height_meters_max) - camera_y;
    var clipped_points: [clipped_point_capacity][3]f64 = undefined;
    const clipped_count = clipFrustumToHeightSlab(
        &frustum_corners,
        slab_min_y,
        slab_max_y,
        &clipped_points,
    );
    const active_points: []const [3]f64 = if (clipped_count > 0)
        clipped_points[0..@as(usize, clipped_count)]
    else
        &frustum_corners;
    const relative_bounds = projectPointsToLightBounds(active_points, basis);

    const raw_width_x = relative_bounds.max_x - relative_bounds.min_x;
    const raw_height_y = relative_bounds.max_y - relative_bounds.min_y;
    const span_x = quantizeSpanGeometric(@max(raw_width_x, shadow_extent_meters_min));
    const span_y = quantizeSpanGeometric(@max(raw_height_y, shadow_extent_meters_min));
    const pad_min_x = (span_x - raw_width_x) * 0.5;
    const pad_min_y = (span_y - raw_height_y) * 0.5;

    const resolution_pixels = shadow.resolution.pixels();
    assert(resolution_pixels > shadow_border_texels * 2 + 1);
    assert(resolution_pixels % 2 == 0);
    const resolution_f64: f64 = @floatFromInt(resolution_pixels);
    // Reserve `shadow_border_texels` on each side plus 1 texel of floor-snap slack so snapping the
    // light-space origin downward by up to 1 texel never clips the opposite edge of the screen.
    const usable_texels = resolution_pixels - (shadow_border_texels * 2 + 1);
    const usable_texels_f64: f64 = @floatFromInt(usable_texels);
    const texel_size_x = span_x / usable_texels_f64;
    const texel_size_y = span_y / usable_texels_f64;
    assert(std.math.isFinite(texel_size_x));
    assert(std.math.isFinite(texel_size_y));
    assert(texel_size_x > 0.0);
    assert(texel_size_y > 0.0);

    const camera_position_f64 = [3]f64{
        @floatCast(view.camera_position.x),
        @floatCast(view.camera_position.y),
        @floatCast(view.camera_position.z),
    };
    const camera_light_x = dotPointAxisF64(camera_position_f64, basis.right);
    const camera_light_y = dotPointAxisF64(camera_position_f64, basis.up);
    const camera_light_z = dotPointAxisF64(camera_position_f64, basis.back);

    const border_f64: f64 = @floatFromInt(shadow_border_texels);
    const world_min_x = camera_light_x + (relative_bounds.min_x - pad_min_x);
    const world_min_y = camera_light_y + (relative_bounds.min_y - pad_min_y);
    const snapped_min_x = @floor((world_min_x - border_f64 * texel_size_x) / texel_size_x) *
        texel_size_x;
    const snapped_min_y = @floor((world_min_y - border_f64 * texel_size_y) / texel_size_y) *
        texel_size_y;

    const half_width_x = 0.5 * resolution_f64 * texel_size_x;
    const half_height_y = 0.5 * resolution_f64 * texel_size_y;
    const snapped_center_x = snapped_min_x + half_width_x;
    const snapped_center_y = snapped_min_y + half_height_y;

    const world_min_z = camera_light_z + relative_bounds.min_z - receiver_depth_margin_meters;
    const world_max_z = camera_light_z + relative_bounds.max_z +
        @as(f64, shadow.caster_depth_padding_meters);
    const center_z = 0.5 * (world_min_z + world_max_z);
    const half_depth = 0.5 * (world_max_z - world_min_z);
    assert(std.math.isFinite(half_depth));
    assert(half_depth > 0.0);

    const snapped_center = Vec3.init(
        @floatCast(
            @as(f64, basis.right.x) * snapped_center_x +
                @as(f64, basis.up.x) * snapped_center_y +
                @as(f64, basis.back.x) * center_z,
        ),
        @floatCast(
            @as(f64, basis.right.y) * snapped_center_x +
                @as(f64, basis.up.y) * snapped_center_y +
                @as(f64, basis.back.y) * center_z,
        ),
        @floatCast(
            @as(f64, basis.right.z) * snapped_center_x +
                @as(f64, basis.up.z) * snapped_center_y +
                @as(f64, basis.back.z) * center_z,
        ),
    );
    const half_width_f32: f32 = @floatCast(half_width_x);
    const half_height_f32: f32 = @floatCast(half_height_y);
    const half_depth_f32: f32 = @floatCast(half_depth);
    const light_camera: OrthographicCamera = .{
        .position = snapped_center,
        .rotation = basis.rotation,
        .left = -half_width_f32,
        .right = half_width_f32,
        .bottom = -half_height_f32,
        .top = half_height_f32,
        .clip_near = -half_depth_f32,
        .clip_far = half_depth_f32,
    };
    const texel_world_size: f32 = @floatCast(@max(texel_size_x, texel_size_y));
    assert(std.math.isFinite(texel_world_size));
    assert(texel_world_size > 0.0);
    return .{
        .view_projection = light_camera.viewProjectionMatrix(),
        .texel_world_size = texel_world_size,
    };
}

/// Aligns the light's X axis with the camera's screen-right axis projected perpendicular to
/// `unit_to_light`, falling back to world up when the sun sits nearly along screen-right.
fn buildLightBasis(view_matrix: Mat4, unit_to_light: Vec3) LightBasis {
    assert(@abs(unit_to_light.lengthSquared() - 1.0) < 1e-3);
    const light_forward = unit_to_light.negate();
    const camera_right = Vec3.init(
        view_matrix.columns[0][0],
        view_matrix.columns[1][0],
        view_matrix.columns[2][0],
    );
    const projected_right = camera_right.sub(
        unit_to_light.scale(camera_right.dot(unit_to_light)),
    );
    const right: Vec3 = if (projected_right.lengthSquared() > parallel_axis_length_sq_min)
        projected_right.normalize()
    else blk: {
        const fallback_up = if (@abs(unit_to_light.y) > 0.99) Vec3.unit_z else Vec3.unit_y;
        break :blk light_forward.cross(fallback_up).normalize();
    };
    const up = right.cross(light_forward).normalize();
    const rotation = Quaternion.fromOrthonormalBasis(right, up, unit_to_light);
    return .{
        .right = right,
        .up = up,
        .back = unit_to_light,
        .rotation = rotation,
    };
}

/// Unprojects the 8 corners of `view` truncated to `distance_meters_max` in camera-relative
/// world space to avoid far-from-origin cancellation drift during horizontal panning.
fn computeCameraRelativeFrustumCorners(
    view: View3D,
    distance_meters_max: f32,
) [frustum_corner_count][3]f64 {
    assert(view.clip_far > view.clip_near);
    assert(distance_meters_max > 0.0);

    var rotation_only_view = view.view_matrix;
    rotation_only_view.columns[3] = .{ 0.0, 0.0, 0.0, 1.0 };
    const inverse_columns = view.projection_matrix.mul(rotation_only_view).inverseColumnsF64().?;

    const far_distance_min = @min(view.clip_far, view.clip_near + 0.5);
    const effective_far = std.math.clamp(distance_meters_max, far_distance_min, view.clip_far);
    const depth_span: f64 = @as(f64, view.clip_far) - @as(f64, view.clip_near);
    const far_fraction: f64 = (@as(f64, effective_far) - @as(f64, view.clip_near)) / depth_span;
    assert(far_fraction > 0.0);
    assert(far_fraction <= 1.0);

    const ndc_corners = [4][2]f64{
        .{ -1.0, -1.0 },
        .{ 1.0, -1.0 },
        .{ 1.0, 1.0 },
        .{ -1.0, 1.0 },
    };
    var corners: [frustum_corner_count][3]f64 = undefined;
    for (ndc_corners, 0..) |ndc, index| {
        const near_point = unprojectClipPointF64(inverse_columns, ndc[0], ndc[1], 0.0);
        const far_point = unprojectClipPointF64(inverse_columns, ndc[0], ndc[1], 1.0);
        corners[index] = near_point;
        corners[index + 4] = .{
            near_point[0] + (far_point[0] - near_point[0]) * far_fraction,
            near_point[1] + (far_point[1] - near_point[1]) * far_fraction,
            near_point[2] + (far_point[2] - near_point[2]) * far_fraction,
        };
    }
    return corners;
}

fn unprojectClipPointF64(
    inverse_columns: [4][4]f64,
    ndc_x: f64,
    ndc_y: f64,
    ndc_z: f64,
) [3]f64 {
    assert(ndc_x >= -1.0);
    assert(ndc_x <= 1.0);
    assert(ndc_y >= -1.0);
    assert(ndc_y <= 1.0);
    assert(ndc_z >= 0.0);
    assert(ndc_z <= 1.0);

    const clip_x =
        inverse_columns[0][0] * ndc_x +
        inverse_columns[1][0] * ndc_y +
        inverse_columns[2][0] * ndc_z +
        inverse_columns[3][0];
    const clip_y =
        inverse_columns[0][1] * ndc_x +
        inverse_columns[1][1] * ndc_y +
        inverse_columns[2][1] * ndc_z +
        inverse_columns[3][1];
    const clip_z =
        inverse_columns[0][2] * ndc_x +
        inverse_columns[1][2] * ndc_y +
        inverse_columns[2][2] * ndc_z +
        inverse_columns[3][2];
    const clip_w =
        inverse_columns[0][3] * ndc_x +
        inverse_columns[1][3] * ndc_y +
        inverse_columns[2][3] * ndc_z +
        inverse_columns[3][3];
    assert(std.math.isFinite(clip_w));
    assert(clip_w > clip_w_epsilon_f64);

    const inverse_w = 1.0 / clip_w;
    return .{
        clip_x * inverse_w,
        clip_y * inverse_w,
        clip_z * inverse_w,
    };
}

/// Computes the exact vertex set of `frustum ∩ {slab_min_y <= y <= slab_max_y}`. Because the two
/// clipping planes are parallel, every vertex of the intersection is either an original frustum
/// corner inside the slab or an intersection of one of the 12 frustum edges with either plane.
fn clipFrustumToHeightSlab(
    corners: *const [frustum_corner_count][3]f64,
    slab_min_y: f64,
    slab_max_y: f64,
    output: *[clipped_point_capacity][3]f64,
) u32 {
    assert(slab_max_y > slab_min_y);

    var count: u32 = 0;
    for (corners) |corner| {
        if (corner[1] >= slab_min_y and corner[1] <= slab_max_y) {
            output[@as(usize, count)] = corner;
            count += 1;
        }
    }

    const frustum_edges = [frustum_edge_count][2]u32{
        .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 0 }, // Near quad.
        .{ 4, 5 }, .{ 5, 6 }, .{ 6, 7 }, .{ 7, 4 }, // Far quad.
        .{ 0, 4 }, .{ 1, 5 }, .{ 2, 6 }, .{ 3, 7 }, // Side rails.
    };
    const slab_planes = [2]f64{ slab_min_y, slab_max_y };
    for (frustum_edges) |edge| {
        const start = corners[@as(usize, edge[0])];
        const end = corners[@as(usize, edge[1])];
        const delta_y = end[1] - start[1];
        if (@abs(delta_y) <= slab_edge_dy_epsilon_f64) continue;

        for (slab_planes) |plane_y| {
            const t = (plane_y - start[1]) / delta_y;
            if (t >= 0.0 and t <= 1.0) {
                output[@as(usize, count)] = .{
                    start[0] + (end[0] - start[0]) * t,
                    plane_y,
                    start[2] + (end[2] - start[2]) * t,
                };
                count += 1;
            }
        }
    }

    assert(count <= clipped_point_capacity);
    return count;
}

fn projectPointsToLightBounds(points: []const [3]f64, basis: LightBasis) LightBoundsF64 {
    assert(points.len > 0);

    const first = points[0];
    var bounds: LightBoundsF64 = .{
        .min_x = dotPointAxisF64(first, basis.right),
        .max_x = dotPointAxisF64(first, basis.right),
        .min_y = dotPointAxisF64(first, basis.up),
        .max_y = dotPointAxisF64(first, basis.up),
        .min_z = dotPointAxisF64(first, basis.back),
        .max_z = dotPointAxisF64(first, basis.back),
    };
    for (points[1..]) |point| {
        const light_x = dotPointAxisF64(point, basis.right);
        const light_y = dotPointAxisF64(point, basis.up);
        const light_z = dotPointAxisF64(point, basis.back);
        bounds.min_x = @min(bounds.min_x, light_x);
        bounds.max_x = @max(bounds.max_x, light_x);
        bounds.min_y = @min(bounds.min_y, light_y);
        bounds.max_y = @max(bounds.max_y, light_y);
        bounds.min_z = @min(bounds.min_z, light_z);
        bounds.max_z = @max(bounds.max_z, light_z);
    }
    assert(bounds.max_x >= bounds.min_x);
    assert(bounds.max_y >= bounds.min_y);
    assert(bounds.max_z >= bounds.min_z);
    return bounds;
}

fn dotPointAxisF64(point: [3]f64, axis: Vec3) f64 {
    return point[0] * @as(f64, axis.x) +
        point[1] * @as(f64, axis.y) +
        point[2] * @as(f64, axis.z);
}

fn quantizeSpanGeometric(span_meters: f64) f64 {
    assert(std.math.isFinite(span_meters));
    assert(span_meters >= shadow_extent_meters_min);
    const octave_step = @ceil(@log2(span_meters) * shadow_span_steps_per_octave);
    const quantized = std.math.exp2(octave_step / shadow_span_steps_per_octave);
    assert(std.math.isFinite(quantized));
    assert(quantized >= span_meters * (1.0 - 1e-12));
    return @max(quantized, span_meters);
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
    view_projection: Mat4,
) u32 {
    assert(self.depth_image.image != .null);
    assert(self.depth_image.view != .null);
    assert(self.active_resolution > 0);
    assert(self.depth_image.width == self.active_resolution);
    assert(self.depth_image.height == self.active_resolution);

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
        device.vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = skip_to_read.len,
            .p_image_memory_barriers = &skip_to_read,
        });
        return 0;
    }

    assert(self.active_resolution == shadow.resolution.pixels());
    return self.recordDepthPass(device, command_buffer, inputs, .{
        .image = &self.depth_image,
        .view_projection = view_projection,
        .read_stage = .{ .fragment_shader = true },
        .depth_bias_constant = shadow.bias.depth_constant,
        .depth_bias_slope = shadow.bias.depth_slope,
    });
}

/// Draws the casters into `target.image` and leaves it in `.shader_read_only_optimal`. Returns the
/// Vulkan draw calls issued.
pub fn recordDepthPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    inputs: PassInputs,
    target: DepthTarget,
) u32 {
    assert(self.pipeline.static_handle != .null);
    assert(self.pipeline.skinned_handle != .null);
    assert(target.image.image != .null);
    assert(target.image.view != .null);
    assert(target.read_stage.toInt() != 0);
    assert(inputs.instance_buffer.handle != .null);
    assert(inputs.skinned_instance_buffer.handle != .null);
    assert(inputs.joint_buffer.handle != .null);
    assertBatchValid(inputs.static_batch);
    assertBatchValid(inputs.skinned_batch);

    const vk_device = device.vk_device;

    // Wait for the previous frame's shader reads before overwriting the image both frames share.
    const pre_depth_barriers = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
        target.image.image,
        .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
        .{
            .source_stage_mask = target.read_stage,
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
        .image_memory_barrier_count = pre_depth_barriers.len,
        .p_image_memory_barriers = &pre_depth_barriers,
    });

    const extent: vk.Extent2D = .{
        .width = target.image.width,
        .height = target.image.height,
    };
    const depth_attachment = vk.RenderingAttachmentInfo{
        .image_view = target.image.view,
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
            .extent = extent,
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
            .width = @floatFromInt(extent.width),
            .height = @floatFromInt(extent.height),
            .min_depth = 0.0,
            .max_depth = 1.0,
        };
        const scissor = vk.Rect2D{
            .offset = .{ .x = 0, .y = 0 },
            .extent = extent,
        };
        vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
        vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});
        vk_device.cmdSetDepthBias(
            command_buffer,
            target.depth_bias_constant,
            0.0,
            target.depth_bias_slope,
        );

        const instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = inputs.instance_buffer.handle,
            .offset = 0,
            .range = inputs.instance_buffer.size_bytes,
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
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &skinned_instance_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &joint_buffer_infos,
            },
        });

        vk_device.cmdPushConstants(
            command_buffer,
            self.pipeline.layout,
            .{ .vertex = true },
            0,
            @sizeOf(Mat4),
            std.mem.asBytes(&target.view_projection),
        );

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

    // Flush depth writes before shaders sample them.
    const post_depth_barriers = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
        target.image.image,
        .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
        .{
            .source_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
            .source_access_mask = .{ .depth_stencil_attachment_write = true },
            .target_stage_mask = target.read_stage,
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .depth_stencil_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = post_depth_barriers.len,
        .p_image_memory_barriers = &post_depth_barriers,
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

fn testArpgView(target: Vec3, distance: f32) View3D {
    const yaw_radians = std.math.degreesToRadians(35.0);
    const pitch_radians = std.math.degreesToRadians(50.0);
    const cos_pitch = @cos(pitch_radians);
    const eye = target.add(Vec3.init(
        cos_pitch * @sin(yaw_radians) * distance,
        @sin(pitch_radians) * distance,
        cos_pitch * @cos(yaw_radians) * distance,
    ));
    const cam = PerspectiveCamera.lookAt(eye, target, Vec3.unit_y, .{
        .field_of_view_y_radians = std.math.degreesToRadians(38.0),
        .clip_near = 0.5,
        .clip_far = 85.0,
    });
    return cam.view3D(16.0 / 9.0);
}

fn projectShadowUVDepth(view_projection: Mat4, world_point: Vec3) [3]f32 {
    const clip = view_projection.mulVec4(.{ world_point.x, world_point.y, world_point.z, 1.0 });
    return .{
        clip[0] / clip[3] * 0.5 + 0.5,
        clip[1] / clip[3] * 0.5 + 0.5,
        clip[2] / clip[3],
    };
}

test "computeLightFrustum tightly covers ARPG visible slab with border clearance" {
    const view = testArpgView(Vec3.zero, 18.5);
    const to_light = Vec3.init(0.55, 0.80, 0.45).normalize();
    var shadow = Shadow3D.fromQuality(.high);
    shadow.receiver_height_meters_min = -0.6;
    shadow.receiver_height_meters_max = 4.0;

    const frustum = computeLightFrustum(view, to_light, shadow);
    // Old fixed 36m square had 1.76 cm/texel; fitted 18.5m ARPG box stays finer even after
    // geometric span quantization.
    try std.testing.expect(frustum.texel_world_size < 0.0175);
    try std.testing.expect(frustum.texel_world_size > 0.013);

    const corners = computeCameraRelativeFrustumCorners(view, shadow.distance_meters_max);
    var clipped: [clipped_point_capacity][3]f64 = undefined;
    const clipped_count = clipFrustumToHeightSlab(
        &corners,
        @as(f64, shadow.receiver_height_meters_min) - @as(f64, view.camera_position.y),
        @as(f64, shadow.receiver_height_meters_max) - @as(f64, view.camera_position.y),
        &clipped,
    );
    try std.testing.expectEqual(@as(u32, 8), clipped_count);

    const border_uv = @as(f32, @floatFromInt(shadow_border_texels)) /
        @as(f32, @floatFromInt(shadow.resolution.pixels()));
    for (clipped[0..@as(usize, clipped_count)]) |relative_point| {
        const world_point = Vec3.init(
            view.camera_position.x + @as(f32, @floatCast(relative_point[0])),
            view.camera_position.y + @as(f32, @floatCast(relative_point[1])),
            view.camera_position.z + @as(f32, @floatCast(relative_point[2])),
        );
        const uv_depth = projectShadowUVDepth(frustum.view_projection, world_point);
        try std.testing.expect(uv_depth[0] >= border_uv - 1e-4);
        try std.testing.expect(uv_depth[0] <= 1.0 - border_uv + 1e-4);
        try std.testing.expect(uv_depth[1] >= border_uv - 1e-4);
        try std.testing.expect(uv_depth[1] <= 1.0 - border_uv + 1e-4);
        try std.testing.expect(uv_depth[2] > 0.05);
        try std.testing.expect(uv_depth[2] < 0.99);
    }

    // Zooming in tightens texel size proportionally; zooming out expands to keep screen covered.
    const zoomed_in = computeLightFrustum(testArpgView(Vec3.zero, 9.0), to_light, shadow);
    const zoomed_out = computeLightFrustum(testArpgView(Vec3.zero, 32.0), to_light, shadow);
    try std.testing.expect(zoomed_in.texel_world_size < frustum.texel_world_size * 0.6);
    try std.testing.expect(zoomed_out.texel_world_size > frustum.texel_world_size * 1.4);
}

test "computeLightFrustum snaps horizontally panned ARPG camera to exact integer texels" {
    const to_light = Vec3.init(0.55, 0.80, 0.45).normalize();
    const shadow = Shadow3D.fromQuality(.high);
    const resolution: f32 = @floatFromInt(shadow.resolution.pixels());

    const base_frustum = computeLightFrustum(testArpgView(Vec3.zero, 18.5), to_light, shadow);
    const sample_point = Vec3.init(1.25, 0.75, -2.10);
    const base_uv = projectShadowUVDepth(base_frustum.view_projection, sample_point);
    const base_texel_x = base_uv[0] * resolution;
    const base_texel_y = base_uv[1] * resolution;

    const offsets = [_]Vec3{
        Vec3.init(0.03, 0.0, 0.02),
        Vec3.init(0.37, 0.0, -0.41),
        Vec3.init(-2.15, 0.0, 1.83),
        Vec3.init(4.90, 0.0, 3.12),
    };
    for (offsets) |offset| {
        const panned = computeLightFrustum(testArpgView(offset, 18.5), to_light, shadow);
        try std.testing.expectApproxEqRel(
            base_frustum.texel_world_size,
            panned.texel_world_size,
            1e-5,
        );

        const uv = projectShadowUVDepth(panned.view_projection, sample_point);
        const delta_texel_x = uv[0] * resolution - base_texel_x;
        const delta_texel_y = uv[1] * resolution - base_texel_y;
        try std.testing.expectApproxEqAbs(@round(delta_texel_x), delta_texel_x, 1e-3);
        try std.testing.expectApproxEqAbs(@round(delta_texel_y), delta_texel_y, 1e-3);
    }
}

test "computeLightFrustum holds snap grid across small zoom and height changes within a step" {
    const to_light = Vec3.init(0.55, 0.80, 0.45).normalize();
    const shadow = Shadow3D.fromQuality(.high);
    const resolution: f32 = @floatFromInt(shadow.resolution.pixels());

    const base_frustum = computeLightFrustum(testArpgView(Vec3.zero, 18.5), to_light, shadow);
    const sample_point = Vec3.init(0.8, 0.5, -1.4);
    const base_uv = projectShadowUVDepth(base_frustum.view_projection, sample_point);
    const base_texel_x = base_uv[0] * resolution;
    const base_texel_y = base_uv[1] * resolution;

    // Small 0.5% zoom and 1-3 cm target elevation steps stay inside the same 2^(k/8) span bucket,
    // so the texel grid must not rescale or swim.
    const views = [_]View3D{
        testArpgView(Vec3.zero, 18.5 * 1.005),
        testArpgView(Vec3.zero, 18.5 * 0.995),
        testArpgView(Vec3.init(0.0, 0.01, 0.0), 18.5),
        testArpgView(Vec3.init(0.0, 0.03, 0.0), 18.5),
    };
    for (views) |perturbed_view| {
        const next_frustum = computeLightFrustum(perturbed_view, to_light, shadow);
        try std.testing.expectApproxEqRel(
            base_frustum.texel_world_size,
            next_frustum.texel_world_size,
            1e-5,
        );

        const uv = projectShadowUVDepth(next_frustum.view_projection, sample_point);
        const delta_texel_x = uv[0] * resolution - base_texel_x;
        const delta_texel_y = uv[1] * resolution - base_texel_y;
        try std.testing.expectApproxEqAbs(@round(delta_texel_x), delta_texel_x, 1e-3);
        try std.testing.expectApproxEqAbs(@round(delta_texel_y), delta_texel_y, 1e-3);
    }
}

test "computeLightFrustum handles low-pitch orbit, sky-facing miss, and degenerate sun axes" {
    const shadow = Shadow3D.fromQuality(.high);

    // Low-pitch orbit view near the horizon must stay bounded by `distance_meters_max`.
    const low_orbit = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 2.0, 12.0),
        Vec3.init(0.0, 1.8, 0.0),
        Vec3.unit_y,
        .{
            .field_of_view_y_radians = std.math.degreesToRadians(55.0),
            .clip_near = 0.2,
            .clip_far = 140.0,
        },
    ).view3D(16.0 / 9.0);
    const orbit_frustum = computeLightFrustum(low_orbit, Vec3.init(0.55, 0.80, 0.45), shadow);
    try std.testing.expect(std.math.isFinite(orbit_frustum.texel_world_size));
    try std.testing.expect(orbit_frustum.texel_world_size < 0.05);

    // Camera pointed straight up above `receiver_height_meters_max` falls back without NaN.
    const sky_view = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 10.0, 0.0),
        Vec3.init(0.0, 20.0, 1.0),
        Vec3.unit_y,
        .{ .clip_near = 0.5, .clip_far = 50.0 },
    ).view3D(16.0 / 9.0);
    const sky_frustum = computeLightFrustum(sky_view, Vec3.unit_y, shadow);
    try std.testing.expect(std.math.isFinite(sky_frustum.texel_world_size));
    try std.testing.expect(sky_frustum.texel_world_size > 0.0);

    // Sun aligned with the camera's horizontal right axis falls back cleanly to world-up basis.
    const arpg_view = testArpgView(Vec3.zero, 18.5);
    const cam_right = Vec3.init(
        arpg_view.view_matrix.columns[0][0],
        arpg_view.view_matrix.columns[1][0],
        arpg_view.view_matrix.columns[2][0],
    );
    const collinear_frustum = computeLightFrustum(arpg_view, cam_right, shadow);
    try std.testing.expect(std.math.isFinite(collinear_frustum.texel_world_size));
    try std.testing.expect(collinear_frustum.texel_world_size > 0.0);
}
