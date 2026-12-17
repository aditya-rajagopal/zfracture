const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const vk = @import("vulkan");

const Color = @import("../types.zig").Color;
const Renderer = @import("../renderer.zig");
const math = @import("../math.zig");
const Vec3 = math.Vec3;
const Transform = math.Transform;
const Mat4 = math.Mat4;
const AABB3 = math.AABB3;
const glb = @import("../stdx/glb.zig");
const png = @import("../stdx/png.zig");

const Device = @import("device.zig");
const resources = @import("resources.zig");
const HostBuffer = resources.HostBuffer;
const DeviceBuffer = resources.DeviceBuffer;
const GPUImage = resources.GPUImage;
const TransferContext = resources.TransferContext;
const TextureTable = resources.TextureTable;
const makeImageBarrier = resources.makeImageBarrier;
const makeColorImageBarrier = resources.makeColorImageBarrier;
const BrdfLut = @import("brdf_lut.zig");
const ShadowMap = @import("shadow_map.zig");

const Vertex3D = Renderer.Vertex3D;
const MeshHandle = Renderer.MeshHandle;
const TextureSRGB = Renderer.TextureSRGB;
const TextureLinear = Renderer.TextureLinear;
const ModelHandle = Renderer.ModelHandle;
const Material = Renderer.Material;
const View3D = Renderer.View3D;
const Lighting3D = Renderer.Lighting3D;
const Shadow3D = Renderer.Shadow3D;
const GLBLoadOptions = Renderer.GLBLoadOptions;
const DrawStats3D = Renderer.DrawStats3D;
const DrawCommand3D = Renderer.DrawCommand3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;
pub const Config = Renderer.Scene3DConfig;

const Self = @This();

pub const frames_in_flight_max: u32 = 2;
pub const depth_format: vk.Format = .d32_sfloat;
// TODO(specular-gi): If metallic specular GI or screen-space reflections are added later,
// compress world normals to octahedral fp16 `(oct_n.xy, roughness, ao)` and switch target 2 to
// `(raw_albedo.rgb, metallic)` so metallic F0 survives into screen-space lighting.
pub const normal_roughness_format: vk.Format = .r16g16b16a16_sfloat;
pub const albedo_ao_format: vk.Format = .r8g8b8a8_srgb;

/// Optional GPU timestamp query written after the shadow depth pass so callers can split shadow
/// and MRT mesh GPU time without changing pass ownership.
pub const PassTimestamps = struct {
    query_pool: vk.QueryPool = .null,
    after_shadow_query: u32 = 0,
};

const mesh_shader_bytes align(@alignOf(u32)) = @embedFile("mesh_shader").*;
const push_constant_size_max: u32 = 128;
const glb_texture_dedup_max: u32 = 64;

// Scalar-layout match for `struct GPUInstance` in `assets/shaders/mesh.slang`.
const GPUInstance = extern struct {
    transform: Transform,
    base_color: [4]f32,
    emissive_factor: [3]f32 = .{ 0.0, 0.0, 0.0 },
    roughness: f32,
    metallic: f32,
    normal_scale: f32 = 0.0,
    occlusion_strength: f32 = 0.0,
};

// 16-byte-aligned scalar-layout match for `struct FrameUniforms` in `mesh.slang` & `shadow.slang`.
const FrameUniforms = extern struct {
    view_projection: Mat4,
    camera_position: [3]f32,
    debug_view: u32,
    to_light: [3]f32,
    _pad0: f32 = 0.0,
    light_color: [3]f32,
    _pad1: f32 = 0.0,
    sky_ambient: [3]f32,
    _pad2: f32 = 0.0,
    ground_ambient: [3]f32,
    _pad3: f32 = 0.0,
    light_view_projection: Mat4,
    shadow_texel_world_size: f32,
    shadow_normal_bias_texels: f32,
    shadow_resolution: f32,
    shadow_inv_resolution: f32,
    shadow_edge_fade_fraction: f32,
    shadow_filter_mode: u32,
    shadow_enabled: u32,
    gi_enabled: u32,
};

// Scalar-layout match for `struct MeshPushConstants` in `assets/shaders/mesh.slang`.
const MeshPushConstants = extern struct {
    first_instance: u32,
};

const MeshRange = struct {
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
};

const ModelPrimitive = struct {
    mesh: MeshHandle,
    material: Material,
};

const ModelRecord = struct {
    first_primitive: u32,
    bounds: AABB3,
};

const DrawBatch = struct {
    mesh: MeshRange,
    first_instance: u32,
    instance_count: u32,
    base_color_view: vk.ImageView,
    orm_view: vk.ImageView,
    normal_view: vk.ImageView,
    emissive_view: vk.ImageView,
};

const GLBTextureKey = struct {
    primary_image_index: ?u32,
    /// Non-null only for CPU-packed ORM textures combining separate metallic-roughness/occlusion.
    occlusion_image_index: ?u32 = null,
    format: vk.Format,
    slot_index: u32,
};

const FrameBuffers = struct {
    instance_buffer: HostBuffer = .{},
    uniform_buffer: HostBuffer = .{},

    fn init(device: *const Device, instance_capacity: u32) HostBuffer.InitError!FrameBuffers {
        assert(instance_capacity > 0);
        const instance_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, instance_capacity) * @sizeOf(GPUInstance);

        var instance_buffer = try HostBuffer.init(
            device,
            instance_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer instance_buffer.deinit(device);

        const uniform_buffer = try HostBuffer.init(
            device,
            @sizeOf(FrameUniforms),
            .{ .uniform_buffer = true },
            .prefer_device_local,
        );

        return .{
            .instance_buffer = instance_buffer,
            .uniform_buffer = uniform_buffer,
        };
    }

    fn deinit(self: *FrameBuffers, device: *const Device) void {
        assert(self.instance_buffer.handle != .null);
        assert(self.uniform_buffer.handle != .null);

        self.uniform_buffer.deinit(device);
        self.instance_buffer.deinit(device);
        self.* = .{};
    }
};

const MaterialSampler = struct {
    handle: vk.Sampler = .null,

    const preferred_anisotropy_max: f32 = 8.0;
    const InitError = vk.DeviceWrapper.CreateSamplerError;

    fn init(device: *const Device) InitError!MaterialSampler {
        const use_anisotropy = device.selected_device.supports_sampler_anisotropy;
        const device_limit = device.selected_device.properties.limits.max_sampler_anisotropy;
        const max_anisotropy: f32 = if (use_anisotropy)
            @min(preferred_anisotropy_max, device_limit)
        else
            1.0;
        assert(std.math.isFinite(max_anisotropy));
        assert(max_anisotropy >= 1.0);

        const handle = try device.vk_device.createSampler(device.logical_device, &.{
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_mode = .linear,
            .address_mode_u = .repeat,
            .address_mode_v = .repeat,
            .address_mode_w = .repeat,
            .mip_lod_bias = 0.0,
            .anisotropy_enable = if (use_anisotropy) .true else .false,
            .max_anisotropy = max_anisotropy,
            .compare_enable = .false,
            .compare_op = .always,
            .min_lod = 0.0,
            .max_lod = vk.LOD_CLAMP_NONE,
            .border_color = .int_opaque_black,
            .unnormalized_coordinates = .false,
        }, null);
        assert(handle != .null);

        std.log.info(
            "Material sampler: trilinear repeat, anisotropy={} ({d:.1}x)",
            .{ use_anisotropy, max_anisotropy },
        );
        return .{ .handle = handle };
    }

    fn deinit(self: *MaterialSampler, device: *const Device) void {
        assert(self.handle != .null);
        device.vk_device.destroySampler(device.logical_device, self.handle, null);
        self.* = .{};
        assert(self.handle == .null);
    }
};

const MeshPipeline = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    handle: vk.Pipeline = .null,
    color_format: vk.Format = .undefined,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(device: *const Device, color_format: vk.Format) InitError!MeshPipeline {
        assert(device.surface != .null);
        assert(color_format != .undefined);
        assert(mesh_shader_bytes.len % @sizeOf(u32) == 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = mesh_shader_bytes.len,
            .p_code = @ptrCast(&mesh_shader_bytes),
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
                .stage_flags = .{ .vertex = true, .fragment = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampled_image,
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
            .{
                .binding = 6,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 7,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 8,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 9,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 10,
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
            .stage_flags = .{ .vertex = true },
            .offset = 0,
            .size = @sizeOf(MeshPushConstants),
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

        const vertex_bindings = [_]vk.VertexInputBindingDescription{.{
            .binding = 0,
            .stride = @sizeOf(Vertex3D),
            .input_rate = .vertex,
        }};
        const vertex_attributes = [_]vk.VertexInputAttributeDescription{
            .{
                .location = 0,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(Vertex3D, "position"),
            },
            .{
                .location = 1,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(Vertex3D, "normal"),
            },
            .{
                .location = 2,
                .binding = 0,
                .format = .r32g32_sfloat,
                .offset = @offsetOf(Vertex3D, "uv"),
            },
            .{
                .location = 3,
                .binding = 0,
                .format = .r32g32b32a32_sfloat,
                .offset = @offsetOf(Vertex3D, "tangent"),
            },
        };
        const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = vertex_bindings.len,
            .p_vertex_binding_descriptions = &vertex_bindings,
            .vertex_attribute_description_count = vertex_attributes.len,
            .p_vertex_attribute_descriptions = &vertex_attributes,
        };
        const input_assembly_state = vk.PipelineInputAssemblyStateCreateInfo{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };
        const viewport_state = vk.PipelineViewportStateCreateInfo{
            .viewport_count = 1,
            .scissor_count = 1,
        };
        // Y-up CCW faces remain CCW in Y-down screen space because `perspectiveVulkan` flips Y.
        const rasterization_state = vk.PipelineRasterizationStateCreateInfo{
            .depth_clamp_enable = .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .cull_mode = .{ .back = true },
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
        const opaque_blend_attachment = vk.PipelineColorBlendAttachmentState{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        };
        const color_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{
            opaque_blend_attachment,
            opaque_blend_attachment,
            opaque_blend_attachment,
        };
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
        const color_attachment_formats = [_]vk.Format{
            color_format,
            normal_roughness_format,
            albedo_ao_format,
        };
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
            .depth_attachment_format = depth_format,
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
            .p_depth_stencil_state = &depth_stencil_state,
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

    fn deinit(self: *MeshPipeline, device: *const Device) void {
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
    assert(mesh_shader_bytes.len > 0);
    assert(mesh_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(GPUInstance) == 84);
    assert(@offsetOf(GPUInstance, "transform") == 0);
    assert(@offsetOf(GPUInstance, "base_color") == 40);
    assert(@offsetOf(GPUInstance, "emissive_factor") == 56);
    assert(@offsetOf(GPUInstance, "roughness") == 68);
    assert(@offsetOf(GPUInstance, "metallic") == 72);
    assert(@offsetOf(GPUInstance, "normal_scale") == 76);
    assert(@offsetOf(GPUInstance, "occlusion_strength") == 80);
    assert(@sizeOf(FrameUniforms) == 240);
    assert(@offsetOf(FrameUniforms, "view_projection") == 0);
    assert(@offsetOf(FrameUniforms, "camera_position") == 64);
    assert(@offsetOf(FrameUniforms, "debug_view") == 76);
    assert(@offsetOf(FrameUniforms, "to_light") == 80);
    assert(@offsetOf(FrameUniforms, "light_color") == 96);
    assert(@offsetOf(FrameUniforms, "sky_ambient") == 112);
    assert(@offsetOf(FrameUniforms, "ground_ambient") == 128);
    assert(@offsetOf(FrameUniforms, "light_view_projection") == 144);
    assert(@offsetOf(FrameUniforms, "shadow_texel_world_size") == 208);
    assert(@offsetOf(FrameUniforms, "shadow_normal_bias_texels") == 212);
    assert(@offsetOf(FrameUniforms, "shadow_resolution") == 216);
    assert(@offsetOf(FrameUniforms, "shadow_inv_resolution") == 220);
    assert(@offsetOf(FrameUniforms, "shadow_edge_fade_fraction") == 224);
    assert(@offsetOf(FrameUniforms, "shadow_filter_mode") == 228);
    assert(@offsetOf(FrameUniforms, "shadow_enabled") == 232);
    assert(@offsetOf(FrameUniforms, "gi_enabled") == 236);
    assert(@sizeOf(MeshPushConstants) == 4);
    assert(@sizeOf(MeshPushConstants) <= push_constant_size_max);
    assert(@sizeOf(MeshPushConstants) % 4 == 0);
}

pipeline: MeshPipeline,
depth_image: GPUImage,
normal_roughness_image: GPUImage,
albedo_ao_image: GPUImage,
material_sampler: MaterialSampler,
white_srgb: GPUImage,
white_unorm: GPUImage,
flat_normal_unorm: GPUImage,
brdf_lut: BrdfLut,
// TODO(memory-lifetimes): Once real level loading/unloading arrives, split static vertex/index
// mega-buffers and textures by lifetime (permanent resident vs. level-scoped arenas, or
// fixed-size GPU slabs) so small levels do not pay the peak VRAM budget of the largest level.
vertex_buffer: DeviceBuffer,
index_buffer: DeviceBuffer,
frame_buffers: [frames_in_flight_max]FrameBuffers,

meshes: []MeshRange,
mesh_count: u32,
vertex_capacity: u32,
vertex_count: u32,
index_capacity: u32,
index_count: u32,

models: []ModelRecord,
model_primitive_counts: []u32,
model_count: u32,
model_primitives: []ModelPrimitive,
model_primitive_count: u32,

instance_capacity: u32,
command_buffer: CommandBuffer3D,
scratch_batches: []DrawBatch,
scratch_shadow_batches: []ShadowMap.ShadowBatch,

pub fn init(
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    color_format: vk.Format,
    extent: vk.Extent2D,
    config: Config,
) !Self {
    assert(color_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);
    if (config.vertex_capacity == 0 or
        config.vertex_capacity > std.math.maxInt(i32) or
        config.index_capacity == 0 or
        config.mesh_capacity == 0 or
        config.model_capacity == 0 or
        config.model_primitive_capacity == 0 or
        config.instance_capacity == 0)
    {
        return error.InvalidScene3DConfig;
    }

    var pipeline = try MeshPipeline.init(device, color_format);
    errdefer pipeline.deinit(device);

    var depth_image = try createDepthImage(device, extent);
    errdefer depth_image.deinit(device);

    var normal_roughness_image = try createNormalRoughnessImage(device, extent);
    errdefer normal_roughness_image.deinit(device);

    var albedo_ao_image = try createAlbedoAOImage(device, extent);
    errdefer albedo_ao_image.deinit(device);

    var material_sampler = try MaterialSampler.init(device);
    errdefer material_sampler.deinit(device);

    const white_rgba = [_]u8{ 255, 255, 255, 255 };
    const flat_normal_rgba = [_]u8{ 128, 128, 255, 255 };

    var white_srgb = try GPUImage.uploadFromBytes(
        device,
        transfer,
        .{
            .width = 1,
            .height = 1,
            .format = .r8g8b8a8_srgb,
            .generate_mipmaps = false,
            .label = "builtin:3d_white_srgb",
        },
        &white_rgba,
    );
    errdefer white_srgb.deinit(device);

    var white_unorm = try GPUImage.uploadFromBytes(
        device,
        transfer,
        .{
            .width = 1,
            .height = 1,
            .format = .r8g8b8a8_unorm,
            .generate_mipmaps = false,
            .label = "builtin:3d_white_unorm",
        },
        &white_rgba,
    );
    errdefer white_unorm.deinit(device);

    var flat_normal_unorm = try GPUImage.uploadFromBytes(
        device,
        transfer,
        .{
            .width = 1,
            .height = 1,
            .format = .r8g8b8a8_unorm,
            .generate_mipmaps = false,
            .label = "builtin:3d_flat_normal_unorm",
        },
        &flat_normal_rgba,
    );
    errdefer flat_normal_unorm.deinit(device);

    var brdf_lut = try BrdfLut.init(device, transfer);
    errdefer brdf_lut.deinit(device);

    const vertex_bytes_max: vk.DeviceSize =
        @as(vk.DeviceSize, config.vertex_capacity) * @sizeOf(Vertex3D);
    var vertex_buffer = try DeviceBuffer.init(
        device,
        vertex_bytes_max,
        .{ .transfer_dst = true, .vertex_buffer = true },
    );
    errdefer vertex_buffer.deinit(device);

    const index_bytes_max: vk.DeviceSize =
        @as(vk.DeviceSize, config.index_capacity) * @sizeOf(u32);
    var index_buffer = try DeviceBuffer.init(
        device,
        index_bytes_max,
        .{ .transfer_dst = true, .index_buffer = true },
    );
    errdefer index_buffer.deinit(device);

    var frame_buffers: [frames_in_flight_max]FrameBuffers = undefined;
    var frame_initialized_count: u32 = 0;
    errdefer {
        var frame_index = frame_initialized_count;
        while (frame_index > 0) {
            frame_index -= 1;
            frame_buffers[@as(usize, frame_index)].deinit(device);
        }
    }
    for (&frame_buffers) |*slot| {
        slot.* = try FrameBuffers.init(device, config.instance_capacity);
        frame_initialized_count += 1;
    }

    const meshes = try gpa.alloc(MeshRange, @as(usize, config.mesh_capacity));
    errdefer gpa.free(meshes);

    const models = try gpa.alloc(ModelRecord, @as(usize, config.model_capacity));
    errdefer gpa.free(models);

    const model_primitive_counts = try gpa.alloc(u32, @as(usize, config.model_capacity));
    errdefer gpa.free(model_primitive_counts);

    const model_primitives = try gpa.alloc(
        ModelPrimitive,
        @as(usize, config.model_primitive_capacity),
    );
    errdefer gpa.free(model_primitives);

    const draw_commands = try gpa.alloc(DrawCommand3D, @as(usize, config.instance_capacity));
    errdefer gpa.free(draw_commands);

    const scratch_batches = try gpa.alloc(DrawBatch, @as(usize, config.instance_capacity));
    errdefer gpa.free(scratch_batches);

    const scratch_shadow_batches = try gpa.alloc(
        ShadowMap.ShadowBatch,
        @as(usize, config.instance_capacity),
    );
    errdefer gpa.free(scratch_shadow_batches);

    depth_image.logSummary("3D depth buffer");
    normal_roughness_image.logSummary("3D G-Buffer normal/roughness");
    albedo_ao_image.logSummary("3D G-Buffer albedo/AO");
    vertex_buffer.logSummary("3D vertex mega-buffer");
    index_buffer.logSummary("3D index mega-buffer");
    frame_buffers[0].instance_buffer.logSummary("Per-frame 3D instance SSBO");
    frame_buffers[0].uniform_buffer.logSummary("Per-frame 3D uniform UBO");

    return .{
        .pipeline = pipeline,
        .depth_image = depth_image,
        .normal_roughness_image = normal_roughness_image,
        .albedo_ao_image = albedo_ao_image,
        .material_sampler = material_sampler,
        .white_srgb = white_srgb,
        .white_unorm = white_unorm,
        .flat_normal_unorm = flat_normal_unorm,
        .brdf_lut = brdf_lut,
        .vertex_buffer = vertex_buffer,
        .index_buffer = index_buffer,
        .frame_buffers = frame_buffers,
        .meshes = meshes,
        .mesh_count = 0,
        .vertex_capacity = config.vertex_capacity,
        .vertex_count = 0,
        .index_capacity = config.index_capacity,
        .index_count = 0,
        .models = models,
        .model_primitive_counts = model_primitive_counts,
        .model_count = 0,
        .model_primitives = model_primitives,
        .model_primitive_count = 0,
        .instance_capacity = config.instance_capacity,
        .command_buffer = .{ .draws = draw_commands },
        .scratch_batches = scratch_batches,
        .scratch_shadow_batches = scratch_shadow_batches,
    };
}

pub fn deinit(self: *Self, gpa: std.mem.Allocator, device: *const Device) void {
    assert(self.pipeline.handle != .null);
    assert(self.depth_image.image != .null);
    assert(self.normal_roughness_image.image != .null);
    assert(self.albedo_ao_image.image != .null);

    gpa.free(self.scratch_shadow_batches);
    gpa.free(self.scratch_batches);
    gpa.free(self.command_buffer.draws);
    gpa.free(self.model_primitives);
    gpa.free(self.model_primitive_counts);
    gpa.free(self.models);
    gpa.free(self.meshes);

    var frame_index: u32 = frames_in_flight_max;
    while (frame_index > 0) {
        frame_index -= 1;
        self.frame_buffers[@as(usize, frame_index)].deinit(device);
    }

    self.index_buffer.deinit(device);
    self.vertex_buffer.deinit(device);
    self.brdf_lut.deinit(device);
    self.flat_normal_unorm.deinit(device);
    self.white_unorm.deinit(device);
    self.white_srgb.deinit(device);
    self.material_sampler.deinit(device);
    self.albedo_ao_image.deinit(device);
    self.normal_roughness_image.deinit(device);
    self.depth_image.deinit(device);
    self.pipeline.deinit(device);
    self.* = undefined;
}

pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
) !void {
    assert(extent.width > 0);
    assert(extent.height > 0);

    if (extent.width == self.depth_image.width and extent.height == self.depth_image.height) {
        return;
    }

    var replacement_depth = try createDepthImage(device, extent);
    errdefer replacement_depth.deinit(device);

    var replacement_normal_roughness = try createNormalRoughnessImage(device, extent);
    errdefer replacement_normal_roughness.deinit(device);

    const replacement_albedo_ao = try createAlbedoAOImage(device, extent);

    self.albedo_ao_image.deinit(device);
    self.normal_roughness_image.deinit(device);
    self.depth_image.deinit(device);
    self.depth_image = replacement_depth;
    self.normal_roughness_image = replacement_normal_roughness;
    self.albedo_ao_image = replacement_albedo_ao;

    self.depth_image.logSummary("3D depth buffer");
    self.normal_roughness_image.logSummary("3D G-Buffer normal/roughness");
    self.albedo_ao_image.logSummary("3D G-Buffer albedo/AO");
}

pub fn beginFrame(
    self: *Self,
    width: u16,
    height: u16,
    clear_color: Color,
    view: View3D,
    overlay_2d: *Renderer.CommandBuffer,
) *CommandBuffer3D {
    assert(width > 0);
    assert(height > 0);
    assert(self.model_count <= self.model_primitive_counts.len);
    self.command_buffer.reset(
        width,
        height,
        clear_color,
        view,
        self.model_primitive_counts[0..@as(usize, self.model_count)],
        overlay_2d,
    );
    return &self.command_buffer;
}

/// Uploads static mesh geometry incrementally into the preallocated `DEVICE_LOCAL` mega-buffers
/// via a single staged transfer submission.
pub fn createMesh(
    self: *Self,
    device: *const Device,
    transfer: *TransferContext,
    vertices: []const Vertex3D,
    indices: []const u32,
) !MeshHandle {
    assert(vertices.len > 0);
    assert(indices.len > 0);
    assert(indices.len % 3 == 0);
    assert(self.vertex_count <= self.vertex_capacity);
    assert(self.index_count <= self.index_capacity);

    if (self.mesh_count >= self.meshes.len) return error.MeshTableFull;
    if (vertices.len > self.vertex_capacity - self.vertex_count) {
        return error.VertexBufferCapacityExceeded;
    }
    if (indices.len > self.index_capacity - self.index_count) {
        return error.IndexBufferCapacityExceeded;
    }

    const vertex_count: u32 = @intCast(vertices.len);
    const index_count: u32 = @intCast(indices.len);
    for (indices) |index| {
        if (index >= vertex_count) return error.MeshIndexOutOfBounds;
    }

    const vertex_bytes = std.mem.sliceAsBytes(vertices);
    const index_bytes = std.mem.sliceAsBytes(indices);
    const vertex_size_bytes: vk.DeviceSize = @intCast(vertex_bytes.len);
    const index_size_bytes: vk.DeviceSize = @intCast(index_bytes.len);
    const staging_index_offset: vk.DeviceSize =
        std.mem.alignForward(vk.DeviceSize, vertex_size_bytes, @alignOf(u32));
    const staging_total_bytes = staging_index_offset + index_size_bytes;

    var staging = try HostBuffer.init(
        device,
        staging_total_bytes,
        .{ .transfer_src = true },
        .prefer_host_local,
    );
    defer staging.deinit(device);

    @memcpy(staging.mappedBytes(0, vertex_size_bytes), vertex_bytes);
    @memcpy(staging.mappedBytes(staging_index_offset, index_size_bytes), index_bytes);

    const target_vertex_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, self.vertex_count) * @sizeOf(Vertex3D);
    const target_index_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, self.index_count) * @sizeOf(u32);

    const command_buffer = try transfer.begin(device);
    errdefer transfer.cancel();

    self.vertex_buffer.recordCopyFrom(device, command_buffer, &staging, .{
        .source_offset_bytes = 0,
        .target_offset_bytes = target_vertex_offset_bytes,
        .size_bytes = vertex_size_bytes,
    });
    self.index_buffer.recordCopyFrom(device, command_buffer, &staging, .{
        .source_offset_bytes = staging_index_offset,
        .target_offset_bytes = target_index_offset_bytes,
        .size_bytes = index_size_bytes,
    });

    // Make transferred vertex and index ranges visible to subsequent graphics draws even if
    // uploads are batched onto a command buffer without a host fence wait in between.
    const buffer_barriers = [_]vk.BufferMemoryBarrier2{
        .{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .vertex_attribute_input = true },
            .dst_access_mask = .{ .vertex_attribute_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = self.vertex_buffer.handle,
            .offset = target_vertex_offset_bytes,
            .size = vertex_size_bytes,
        },
        .{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .index_input = true },
            .dst_access_mask = .{ .index_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = self.index_buffer.handle,
            .offset = target_index_offset_bytes,
            .size = index_size_bytes,
        },
    };
    device.vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .buffer_memory_barrier_count = buffer_barriers.len,
        .p_buffer_memory_barriers = &buffer_barriers,
    });

    try transfer.submitAndWait(device);

    const mesh_index = self.mesh_count;
    self.meshes[@as(usize, mesh_index)] = .{
        .first_index = self.index_count,
        .index_count = index_count,
        .vertex_offset = @intCast(self.vertex_count),
    };
    self.vertex_count += vertex_count;
    self.index_count += index_count;
    self.mesh_count += 1;

    return @fromBackingInt(mesh_index);
}

// @TODO(adi): Replace the arenas with an arena pool
pub fn loadGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    file_path: []const u8,
    options: GLBLoadOptions,
) !ModelHandle {
    assert(file_path.len > 0);
    if (self.model_count >= self.models.len) return error.ModelTableFull;

    const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);

    var glb_arena = std.heap.ArenaAllocator.init(gpa);
    defer glb_arena.deinit();

    var png_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_arena.deinit();

    const scratch = glb_arena.allocator();
    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load GLB {s}: {s}", .{ file_path, message });
    };

    const document = try glb.fromFile(file, io, scratch, &diagnostic, .default);
    const raw_bounds = (try document.sceneAABB(null, &diagnostic)) orelse {
        return error.EmptyGLBModel;
    };
    const authored_bounds = AABB3.init(
        Vec3.fromArray(raw_bounds.min),
        Vec3.fromArray(raw_bounds.max),
    );
    const extent = authored_bounds.extent();
    const extent_max = authored_bounds.maxExtent();
    if (!std.math.isFinite(extent_max) or extent_max <= 1e-6) {
        return error.DegenerateGLBModel;
    }

    const center = authored_bounds.center();
    const normalize_scale: f32 = if (options.normalize_to_unit_extent) 1.0 / extent_max else 1.0;
    assert(std.math.isFinite(normalize_scale));

    const baked_bounds: AABB3 = if (options.normalize_to_unit_extent) blk: {
        const half_extent = extent.scale(0.5 * normalize_scale);
        break :blk AABB3.init(half_extent.negate(), half_extent);
    } else authored_bounds;

    // Save high-water marks so any failure mid-load rolls back uploaded textures and slots cleanly.
    const saved_vertex_count = self.vertex_count;
    const saved_index_count = self.index_count;
    const saved_mesh_count = self.mesh_count;
    const saved_texture_count = textures.count;
    const saved_primitive_count = self.model_primitive_count;
    errdefer {
        textures.rollbackToCount(device, saved_texture_count);
        self.model_primitive_count = saved_primitive_count;
        self.mesh_count = saved_mesh_count;
        self.index_count = saved_index_count;
        self.vertex_count = saved_vertex_count;
    }

    const warned_materials = try scratch.alloc(bool, document.materials.len);
    @memset(warned_materials, false);

    var texture_cache: [glb_texture_dedup_max]GLBTextureKey = undefined;
    var texture_cache_count: u32 = 0;

    var total_vertices: u32 = 0;
    var total_indices: u32 = 0;

    var walker = document.sceneWalker(null);
    while (try walker.next(&diagnostic)) |visited| {
        const node = document.nodes[@as(usize, visited.node_index)];
        const mesh_index = node.mesh orelse continue;
        const mesh = document.meshes[@as(usize, mesh_index)];

        for (mesh.primitives) |primitive| {
            if (primitive.mode != .triangles) {
                std.log.warn(
                    "Skipping non-triangle primitive ({t}) in {s}",
                    .{ primitive.mode, file_path },
                );
                continue;
            }
            if (self.model_primitive_count >= self.model_primitives.len) {
                return error.ModelPrimitiveTableFull;
            }

            const attributes = primitive.attributes;
            // Normal maps are baked against the exporter's MikkTSpace tangents; tangents
            // rebuilt here would not match them, so require the exported TANGENT attribute.
            if (attributes.tangent == null and primitiveHasNormalMap(&document, primitive)) {
                std.log.err(
                    "GLB {s}: primitive uses a normalTexture but has no TANGENT attribute; " ++
                        "re-export with tangents enabled",
                    .{file_path},
                );
                return error.GLBNormalMapMissingTangents;
            }

            const vertex_count = document.accessors[@as(usize, attributes.position)].count;
            const vertices = try scratch.alloc(Vertex3D, @as(usize, vertex_count));

            const fast_positions = document.accessorSlice(attributes.position, [3]f32);
            const fast_normals = if (attributes.normal) |normal_index|
                document.accessorSlice(normal_index, [3]f32)
            else
                null;
            const fast_texcoords = if (attributes.texcoord_0) |uv_index|
                document.accessorSlice(uv_index, [2]f32)
            else
                null;
            const fast_tangents = if (attributes.tangent) |tangent_index|
                document.accessorSlice(tangent_index, [4]f32)
            else
                null;

            for (0..vertex_count) |vertex_index_usize| {
                const vertex_index: u32 = @intCast(vertex_index_usize);
                const local_position = if (fast_positions) |slice|
                    slice[vertex_index_usize]
                else
                    try document.readElement(
                        attributes.position,
                        [3]f32,
                        vertex_index,
                        &diagnostic,
                    );
                const world_position = transformPointMatrix4(
                    visited.world_matrix,
                    local_position,
                );
                const baked_position = if (options.normalize_to_unit_extent) [3]f32{
                    (world_position[0] - center.x) * normalize_scale,
                    (world_position[1] - center.y) * normalize_scale,
                    (world_position[2] - center.z) * normalize_scale,
                } else world_position;
                for (baked_position) |component| {
                    if (!std.math.isFinite(component)) return error.NonFiniteGLBVertex;
                }

                const world_normal = if (fast_normals) |slice|
                    glb.transformNormal(visited.world_matrix, slice[vertex_index_usize])
                else if (attributes.normal) |normal_index| blk: {
                    const local_normal = try document.readElement(
                        normal_index,
                        [3]f32,
                        vertex_index,
                        &diagnostic,
                    );
                    break :blk glb.transformNormal(visited.world_matrix, local_normal);
                } else [3]f32{ 0.0, 0.0, 0.0 };

                const texcoord = if (fast_texcoords) |slice|
                    slice[vertex_index_usize]
                else if (attributes.texcoord_0) |uv_index|
                    try document.readElement(uv_index, [2]f32, vertex_index, &diagnostic)
                else
                    [2]f32{ 0.0, 0.0 };

                const world_tangent = if (fast_tangents) |slice|
                    transformTangentMatrix4(
                        visited.world_matrix,
                        world_normal,
                        slice[vertex_index_usize],
                        visited.is_mirrored,
                    )
                else if (attributes.tangent) |tangent_index| blk: {
                    const local_tangent = try document.readElement(
                        tangent_index,
                        [4]f32,
                        vertex_index,
                        &diagnostic,
                    );
                    break :blk transformTangentMatrix4(
                        visited.world_matrix,
                        world_normal,
                        local_tangent,
                        visited.is_mirrored,
                    );
                } else [4]f32{ 0.0, 0.0, 0.0, 1.0 };

                vertices[vertex_index_usize] = .{
                    .position = baked_position,
                    .normal = world_normal,
                    .uv = texcoord,
                    .tangent = world_tangent,
                };
            }

            const indices = if (primitive.indices) |indices_accessor_index| blk: {
                const index_count =
                    document.accessors[@as(usize, indices_accessor_index)].count;
                const buffer = try scratch.alloc(u32, @as(usize, index_count));
                var index_writer = std.Io.Writer.fixed(std.mem.sliceAsBytes(buffer));
                try document.writeIndicesU32(
                    indices_accessor_index,
                    vertex_count,
                    &index_writer,
                    &diagnostic,
                );
                assert(index_writer.buffered().len == buffer.len * @sizeOf(u32));
                break :blk buffer;
            } else blk: {
                const buffer = try scratch.alloc(u32, @as(usize, vertex_count));
                for (buffer, 0..) |*slot, index| slot.* = @intCast(index);
                break :blk buffer;
            };

            if (visited.is_mirrored) {
                var triangle_start: usize = 0;
                while (triangle_start + 2 < indices.len) : (triangle_start += 3) {
                    std.mem.swap(
                        u32,
                        &indices[triangle_start + 1],
                        &indices[triangle_start + 2],
                    );
                }
            }

            if (attributes.normal == null) {
                synthesizeSmoothNormals(vertices, indices);
            }

            const mesh_handle = try self.createMesh(device, transfer, vertices, indices);
            total_vertices += vertex_count;
            total_indices += @intCast(indices.len);

            var material: Material = .{
                .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
                .emissive_factor = .{ 0.0, 0.0, 0.0 },
                .roughness = 1.0,
                .metallic = 1.0,
                .normal_scale = 0.0,
                .occlusion_strength = 0.0,
            };

            if (primitive.material) |material_index| {
                const glb_material = document.materials[@as(usize, material_index)];
                if (!warned_materials[@as(usize, material_index)]) {
                    warnUnsupportedMaterialFeatures(file_path, &document, glb_material);
                    warned_materials[@as(usize, material_index)] = true;
                }
                const pbr = glb_material.pbr_metallic_roughness;
                material.base_color = pbr.base_color_factor;
                material.emissive_factor = .{
                    @max(glb_material.emissive_factor[0], 0.0),
                    @max(glb_material.emissive_factor[1], 0.0),
                    @max(glb_material.emissive_factor[2], 0.0),
                };
                material.roughness = pbr.roughness_factor;
                material.metallic = pbr.metallic_factor;

                if (pbr.base_color_texture) |texture_ref| {
                    if (document.textures[@as(usize, texture_ref.index)].source) |image_index| {
                        const slot_index = try getOrUploadGLBTextureSlot(
                            &texture_cache,
                            &texture_cache_count,
                            &document,
                            image_index,
                            .r8g8b8a8_srgb,
                            gpa,
                            &png_arena,
                            device,
                            transfer,
                            textures,
                            file_path,
                        );
                        material.base_color_texture = @fromBackingInt(slot_index);
                    }
                }

                const metallic_roughness_image: ?u32 =
                    if (pbr.metallic_roughness_texture) |texture_ref|
                        document.textures[@as(usize, texture_ref.index)].source
                    else
                        null;
                const occlusion_image: ?u32 = if (glb_material.occlusion_texture) |occlusion_ref|
                    document.textures[@as(usize, occlusion_ref.index)].source
                else
                    null;

                if (occlusion_image) |occlusion_image_index| {
                    const occlusion_ref = glb_material.occlusion_texture.?;
                    const orm_slot_index = if (metallic_roughness_image) |primary_index| blk: {
                        if (primary_index == occlusion_image_index) {
                            break :blk try getOrUploadGLBTextureSlot(
                                &texture_cache,
                                &texture_cache_count,
                                &document,
                                primary_index,
                                .r8g8b8a8_unorm,
                                gpa,
                                &png_arena,
                                device,
                                transfer,
                                textures,
                                file_path,
                            );
                        }
                        break :blk try getOrUploadPackedORMTextureSlot(
                            &texture_cache,
                            &texture_cache_count,
                            &document,
                            primary_index,
                            occlusion_image_index,
                            gpa,
                            &png_arena,
                            device,
                            transfer,
                            textures,
                            file_path,
                        );
                    } else try getOrUploadPackedORMTextureSlot(
                        &texture_cache,
                        &texture_cache_count,
                        &document,
                        null,
                        occlusion_image_index,
                        gpa,
                        &png_arena,
                        device,
                        transfer,
                        textures,
                        file_path,
                    );
                    material.orm_texture = @fromBackingInt(orm_slot_index);
                    material.occlusion_strength = std.math.clamp(occlusion_ref.strength, 0.0, 1.0);
                } else if (metallic_roughness_image) |primary_index| {
                    const slot_index = try getOrUploadGLBTextureSlot(
                        &texture_cache,
                        &texture_cache_count,
                        &document,
                        primary_index,
                        .r8g8b8a8_unorm,
                        gpa,
                        &png_arena,
                        device,
                        transfer,
                        textures,
                        file_path,
                    );
                    material.orm_texture = @fromBackingInt(slot_index);
                    material.occlusion_strength = 0.0;
                }

                if (glb_material.normal_texture) |normal_ref| {
                    if (document.textures[@as(usize, normal_ref.index)].source) |image_index| {
                        const slot_index = try getOrUploadGLBTextureSlot(
                            &texture_cache,
                            &texture_cache_count,
                            &document,
                            image_index,
                            .r8g8b8a8_unorm,
                            gpa,
                            &png_arena,
                            device,
                            transfer,
                            textures,
                            file_path,
                        );
                        material.normal_texture = @fromBackingInt(slot_index);
                        material.normal_scale = normal_ref.scale;
                    }
                }
                if (glb_material.emissive_texture) |texture_ref| {
                    if (document.textures[@as(usize, texture_ref.index)].source) |image_index| {
                        const slot_index = try getOrUploadGLBTextureSlot(
                            &texture_cache,
                            &texture_cache_count,
                            &document,
                            image_index,
                            .r8g8b8a8_srgb,
                            gpa,
                            &png_arena,
                            device,
                            transfer,
                            textures,
                            file_path,
                        );
                        material.emissive_texture = @fromBackingInt(slot_index);
                    }
                }
            }

            self.model_primitives[@as(usize, self.model_primitive_count)] = .{
                .mesh = mesh_handle,
                .material = material,
            };
            self.model_primitive_count += 1;
        }
    }

    const primitive_count = self.model_primitive_count - saved_primitive_count;
    if (primitive_count == 0) return error.EmptyGLBModel;

    const model_index = self.model_count;
    self.models[@as(usize, model_index)] = .{
        .first_primitive = saved_primitive_count,
        .bounds = baked_bounds,
    };
    self.model_primitive_counts[@as(usize, model_index)] = primitive_count;
    self.model_count += 1;

    std.log.info(
        "Loaded GLB {s}: {d} primitive(s), {d} vertices, {d} indices, {d} texture(s), " ++
            "extent=({d:.3}, {d:.3}, {d:.3})",
        .{
            file_path,
            primitive_count,
            total_vertices,
            total_indices,
            textures.count - saved_texture_count,
            extent.x,
            extent.y,
            extent.z,
        },
    );
    return @fromBackingInt(model_index);
}

pub fn modelBounds(self: *const Self, model: ModelHandle) AABB3 {
    const model_index: u32 = @backingInt(model);
    assert(model_index < self.model_count);
    return self.models[@as(usize, model_index)].bounds;
}

pub fn modelPrimitiveCount(self: *const Self, model: ModelHandle) u32 {
    const model_index: u32 = @backingInt(model);
    assert(model_index < self.model_count);
    const primitive_count = self.model_primitive_counts[@as(usize, model_index)];
    assert(primitive_count > 0);
    return primitive_count;
}

/// Uploads per-frame uniforms & batched instances into `frame_index`'s host buffers, runs the
/// directional depth-only shadow pass via `shadow_map`, and records the 3D MRT HDR Dynamic
/// Rendering pass (`load_op = .clear`, `store_op = .store` on HDR color, G-Buffer targets, and
/// depth). Leaves `color_image` in `.color_attachment_optimal`, `depth_image` in
/// `.depth_stencil_attachment_optimal`, and transitions `normal_roughness_image` and
/// `albedo_ao_image` to `.shader_read_only_optimal` for `gbuffer_read_stage`.
pub fn recordMeshPass(
    self: *Self,
    device: *const Device,
    textures: *const TextureTable,
    shadow_map: *const ShadowMap,
    command_buffer: vk.CommandBuffer,
    color_image: vk.Image,
    color_view: vk.ImageView,
    color_prior_read_stage: vk.PipelineStageFlags2,
    gbuffer_read_stage: vk.PipelineStageFlags2,
    depth_prior_read_stage: vk.PipelineStageFlags2,
    extent: vk.Extent2D,
    frame_index: u32,
    clear_color_linear: [4]f32,
    lighting: Lighting3D,
    shadow: Shadow3D,
    gi_enabled: bool,
    commands: *const CommandBuffer3D,
    pass_timestamps: PassTimestamps,
) DrawStats3D {
    assert(color_image != .null);
    assert(color_view != .null);
    assert(color_prior_read_stage.toInt() != 0);
    assert(gbuffer_read_stage.toInt() != 0);
    assert(depth_prior_read_stage.toInt() != 0);
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(frame_index < frames_in_flight_max);
    assert(self.depth_image.width == extent.width);
    assert(self.depth_image.height == extent.height);
    assert(self.normal_roughness_image.width == extent.width);
    assert(self.normal_roughness_image.height == extent.height);
    assert(self.albedo_ao_image.width == extent.width);
    assert(self.albedo_ao_image.height == extent.height);

    const frame = &self.frame_buffers[@as(usize, frame_index)];
    const uniform_slice = frame.uniform_buffer.mappedSlice(FrameUniforms, 1);
    const view = commands.view;
    var effective_shadow = shadow;
    if (effective_shadow.enabled and !shadow_map.matchesResolution(effective_shadow.resolution)) {
        if (builtin.mode == .debug) {
            @panic("Scene3D.recordMeshPass called with mismatched shadow resolution");
        }
        effective_shadow.enabled = false;
    }

    const light_frustum: ShadowMap.LightFrustum = if (effective_shadow.enabled)
        ShadowMap.computeLightFrustum(lighting.to_light, effective_shadow)
    else
        .{ .view_projection = Mat4.identity, .texel_world_size = 0.0 };
    const shadow_resolution_float: f32 = if (effective_shadow.enabled)
        @floatFromInt(effective_shadow.resolution.pixels())
    else
        1.0;

    uniform_slice[0] = .{
        .view_projection = view.view_projection,
        .camera_position = view.camera_position.toArray(),
        .debug_view = @backingInt(commands.debug_view),
        .to_light = lighting.to_light.toArray(),
        .light_color = lighting.light_color.toArray(),
        .sky_ambient = lighting.sky_ambient.toArray(),
        .ground_ambient = lighting.ground_ambient.toArray(),
        .light_view_projection = light_frustum.view_projection,
        .shadow_texel_world_size = light_frustum.texel_world_size,
        .shadow_normal_bias_texels = effective_shadow.bias.normal_texels,
        .shadow_resolution = shadow_resolution_float,
        .shadow_inv_resolution = 1.0 / shadow_resolution_float,
        .shadow_edge_fade_fraction = effective_shadow.edge_fade_fraction,
        .shadow_filter_mode = @backingInt(effective_shadow.filter),
        .shadow_enabled = @intFromBool(effective_shadow.enabled),
        .gi_enabled = @intFromBool(gi_enabled),
    };

    const frame_instances = frame.instance_buffer.mappedSlice(GPUInstance, self.instance_capacity);
    const batch_result = self.buildDrawBatches(
        textures,
        commands.drawSlice(),
        frame_instances,
    );
    assert(batch_result.instance_count == commands.instance_count);
    assert(batch_result.batch_count <= batch_result.instance_count);
    assert(batch_result.shadow_batch_count <= batch_result.instance_count);
    const batches = self.scratch_batches[0..@as(usize, batch_result.batch_count)];
    const shadow_batches =
        self.scratch_shadow_batches[0..@as(usize, batch_result.shadow_batch_count)];

    const shadow_draw_call_count = shadow_map.recordShadowPass(
        device,
        command_buffer,
        &self.vertex_buffer,
        &self.index_buffer,
        &frame.instance_buffer,
        &frame.uniform_buffer,
        shadow_batches,
        effective_shadow,
    );

    const vk_device = device.vk_device;
    if (pass_timestamps.query_pool != .null) {
        vk_device.cmdWriteTimestamp2(
            command_buffer,
            .{ .all_commands = true },
            pass_timestamps.query_pool,
            pass_timestamps.after_shadow_query,
        );
    }

    // Serialize the shared HDR, MRT G-Buffer, and depth targets against the prior frame's reads
    // (post-process, Hi-Z compute, future GI) and depth tests; `old_layout = .undefined` lets TBDR
    // GPUs discard previous contents cleanly before clearing.
    const depth_source_stage = (vk.PipelineStageFlags2{
        .early_fragment_tests = true,
        .late_fragment_tests = true,
    }).merge(depth_prior_read_stage);
    const pre_render_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(color_image, .{
            .source_stage_mask = color_prior_read_stage,
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{ .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
        }),
        makeColorImageBarrier(self.normal_roughness_image.image, .{
            .source_stage_mask = gbuffer_read_stage,
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{ .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
        }),
        makeColorImageBarrier(self.albedo_ao_image.image, .{
            .source_stage_mask = gbuffer_read_stage,
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{ .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
        }),
        makeImageBarrier(
            self.depth_image.image,
            .{ .aspect_mask = .{ .depth = true }, .base_mip_level = 0, .level_count = 1 },
            .{
                .source_stage_mask = depth_source_stage,
                .source_access_mask = .{ .depth_stencil_attachment_write = true },
                .target_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
                .target_access_mask = .{
                    .depth_stencil_attachment_read = true,
                    .depth_stencil_attachment_write = true,
                },
                .old_layout = .undefined,
                .new_layout = .depth_stencil_attachment_optimal,
            },
        ),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_render_barriers.len,
        .p_image_memory_barriers = &pre_render_barriers,
    });

    const color_attachments = [_]vk.RenderingAttachmentInfo{
        .{
            .image_view = color_view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_view = .null,
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = clear_color_linear } },
        },
        .{
            .image_view = self.normal_roughness_image.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_view = .null,
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            // Zero world normal unambiguously marks sky pixels for downstream GI passes.
            .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 0.0 } } },
        },
        .{
            .image_view = self.albedo_ao_image.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_view = .null,
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
        },
    };
    const depth_attachment = vk.RenderingAttachmentInfo{
        .image_view = self.depth_image.view,
        .image_layout = .depth_stencil_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        // Store depth to memory so the downstream Hi-Z compute pyramid can read it.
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
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
        .p_depth_attachment = &depth_attachment,
    });

    if (batches.len > 0) {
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
        vk_device.cmdBindPipeline(command_buffer, .graphics, self.pipeline.handle);
        vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
        vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

        const instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.instance_buffer.handle,
            .offset = 0,
            .range = frame.instance_buffer.size_bytes,
        }};
        const uniform_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.uniform_buffer.handle,
            .offset = 0,
            .range = frame.uniform_buffer.size_bytes,
        }};
        const sampler_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = self.material_sampler.handle,
            .image_view = .null,
            .image_layout = .undefined,
        }};
        const shadow_image_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = shadow_map.depth_image.view,
            .image_layout = .shader_read_only_optimal,
        }};
        const shadow_sampler_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = shadow_map.sampler.handle,
            .image_view = .null,
            .image_layout = .undefined,
        }};
        const brdf_lut_image_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = self.brdf_lut.image.view,
            .image_layout = .shader_read_only_optimal,
        }};
        const brdf_lut_sampler_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = self.brdf_lut.sampler.handle,
            .image_view = .null,
            .image_layout = .undefined,
        }};
        // Push frame-wide descriptors (bindings 0, 1, 6..10) once; per-batch calls update 2..5.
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
                .dst_binding = 6,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 7,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &shadow_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 8,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &shadow_sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 9,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &brdf_lut_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 10,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &brdf_lut_sampler_infos,
            },
        });

        vk_device.cmdBindVertexBuffers(
            command_buffer,
            0,
            &.{self.vertex_buffer.handle},
            &.{0},
        );
        vk_device.cmdBindIndexBuffer(command_buffer, self.index_buffer.handle, 0, .uint32);

        for (batches) |batch| {
            assert(batch.mesh.index_count > 0);
            assert(batch.mesh.first_index <= self.index_count);
            assert(batch.mesh.index_count <= self.index_count - batch.mesh.first_index);
            assert(batch.mesh.vertex_offset >= 0);
            assert(@as(u32, @intCast(batch.mesh.vertex_offset)) < self.vertex_count);
            assert(batch.instance_count > 0);
            assert(batch.first_instance <= batch_result.instance_count);
            assert(batch.instance_count <= batch_result.instance_count - batch.first_instance);

            const base_color_infos = [_]vk.DescriptorImageInfo{.{
                .sampler = .null,
                .image_view = batch.base_color_view,
                .image_layout = .shader_read_only_optimal,
            }};
            const orm_infos = [_]vk.DescriptorImageInfo{.{
                .sampler = .null,
                .image_view = batch.orm_view,
                .image_layout = .shader_read_only_optimal,
            }};
            const normal_infos = [_]vk.DescriptorImageInfo{.{
                .sampler = .null,
                .image_view = batch.normal_view,
                .image_layout = .shader_read_only_optimal,
            }};
            const emissive_infos = [_]vk.DescriptorImageInfo{.{
                .sampler = .null,
                .image_view = batch.emissive_view,
                .image_layout = .shader_read_only_optimal,
            }};
            vk_device.cmdPushDescriptorSet(command_buffer, .graphics, self.pipeline.layout, 0, &.{
                .{
                    .dst_set = .null,
                    .dst_binding = 2,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &base_color_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 3,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &orm_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 4,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &normal_infos,
                },
                .{
                    .dst_set = .null,
                    .dst_binding = 5,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .sampled_image,
                    .p_image_info = &emissive_infos,
                },
            });

            const push_constants: MeshPushConstants = .{
                .first_instance = batch.first_instance,
            };
            vk_device.cmdPushConstants(
                command_buffer,
                self.pipeline.layout,
                .{ .vertex = true },
                0,
                @sizeOf(MeshPushConstants),
                &push_constants,
            );
            vk_device.cmdDrawIndexed(
                command_buffer,
                batch.mesh.index_count,
                batch.instance_count,
                batch.mesh.first_index,
                batch.mesh.vertex_offset,
                0,
            );
        }
    }

    vk_device.cmdEndRendering(command_buffer);

    // Publish Scene3D's G-Buffer targets for downstream shader reads so consumers (such as GI)
    // never depend on unrelated passes to transition these images.
    const post_gbuffer_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(self.normal_roughness_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = gbuffer_read_stage,
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
        makeColorImageBarrier(self.albedo_ao_image.image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{ .color_attachment_write = true },
            .target_stage_mask = gbuffer_read_stage,
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = post_gbuffer_barriers.len,
        .p_image_memory_barriers = &post_gbuffer_barriers,
    });

    return .{
        .instance_count = batch_result.instance_count,
        .draw_call_count = batch_result.batch_count,
        .shadow_draw_call_count = shadow_draw_call_count,
    };
}

const BatchBuildResult = struct {
    instance_count: u32,
    batch_count: u32,
    shadow_batch_count: u32,
};

fn buildDrawBatches(
    self: *Self,
    textures: *const TextureTable,
    draws: []const DrawCommand3D,
    frame_instances: []GPUInstance,
) BatchBuildResult {
    assert(frame_instances.len == self.instance_capacity);
    assert(self.scratch_batches.len == self.instance_capacity);
    assert(self.scratch_shadow_batches.len == self.instance_capacity);

    var result: BatchBuildResult = .{
        .instance_count = 0,
        .batch_count = 0,
        .shadow_batch_count = 0,
    };
    for (draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                self.appendMeshInstance(
                    textures,
                    entry.mesh,
                    entry.transform,
                    entry.material,
                    frame_instances,
                    &result,
                );
            },
            .model => |entry| {
                const model_index: u32 = @backingInt(entry.model);
                assert(model_index < self.model_count);
                const record = self.models[@as(usize, model_index)];
                const primitive_count = self.model_primitive_counts[@as(usize, model_index)];
                assert(primitive_count > 0);
                const primitive_start: usize = @intCast(record.first_primitive);
                const primitive_len: usize = @intCast(primitive_count);
                assert(primitive_start + primitive_len <= self.model_primitive_count);
                const primitives = self.model_primitives[primitive_start..][0..primitive_len];
                for (primitives) |primitive| {
                    self.appendMeshInstance(
                        textures,
                        primitive.mesh,
                        entry.transform,
                        primitive.material,
                        frame_instances,
                        &result,
                    );
                }
            },
        }
    }
    return result;
}

fn appendMeshInstance(
    self: *Self,
    textures: *const TextureTable,
    mesh: MeshHandle,
    transform: Transform,
    material: Material,
    frame_instances: []GPUInstance,
    result: *BatchBuildResult,
) void {
    const mesh_index: u32 = @backingInt(mesh);
    assert(mesh_index < self.mesh_count);
    assert(result.instance_count < self.instance_capacity);

    const mesh_range = self.meshes[@as(usize, mesh_index)];
    const instance_index = result.instance_count;
    frame_instances[@as(usize, instance_index)] = .{
        .transform = transform,
        .base_color = material.base_color,
        .emissive_factor = material.emissive_factor,
        .roughness = material.roughness,
        .metallic = material.metallic,
        .normal_scale = material.normal_scale,
        .occlusion_strength = material.occlusion_strength,
    };
    result.instance_count += 1;

    // Coalesce consecutive shadow-casting instances that share the same mesh range, ignoring
    // material texture splits while preserving contiguity in `frame_instances`.
    if (material.cast_shadows) {
        var coalesced_shadow = false;
        if (result.shadow_batch_count > 0) {
            const previous_shadow =
                &self.scratch_shadow_batches[@as(usize, result.shadow_batch_count - 1)];
            const same_mesh = previous_shadow.first_index == mesh_range.first_index and
                previous_shadow.index_count == mesh_range.index_count and
                previous_shadow.vertex_offset == mesh_range.vertex_offset;
            const contiguous =
                previous_shadow.first_instance + previous_shadow.instance_count == instance_index;
            if (same_mesh and contiguous) {
                previous_shadow.instance_count += 1;
                coalesced_shadow = true;
            }
        }
        if (!coalesced_shadow) {
            assert(result.shadow_batch_count < self.scratch_shadow_batches.len);
            self.scratch_shadow_batches[@as(usize, result.shadow_batch_count)] = .{
                .first_index = mesh_range.first_index,
                .index_count = mesh_range.index_count,
                .vertex_offset = mesh_range.vertex_offset,
                .first_instance = instance_index,
                .instance_count = 1,
            };
            result.shadow_batch_count += 1;
        }
    }

    const base_color_view = resolveSRGBTextureView(
        textures,
        material.base_color_texture,
        self.white_srgb.view,
    );
    const orm_view = resolveLinearTextureView(
        textures,
        material.orm_texture,
        self.white_unorm.view,
    );
    const normal_view = resolveLinearTextureView(
        textures,
        material.normal_texture,
        self.flat_normal_unorm.view,
    );
    // Omitted `emissive_texture` binds `white_srgb` so untextured `emissive_factor` works as-is.
    const emissive_view = resolveSRGBTextureView(
        textures,
        material.emissive_texture,
        self.white_srgb.view,
    );

    // Coalesce consecutive instances that share the same mesh and bound material maps.
    // TODO(bindless-textures): Replace per-batch push descriptors (bindings 2..5) with a bindless
    // sampled-image descriptor array and store texture slot indices on `GPUInstance`, so instances
    // with different textures coalesce into one batch (and pair with multi-draw indirect later).
    if (result.batch_count > 0) {
        const previous = &self.scratch_batches[@as(usize, result.batch_count - 1)];
        const same_mesh = previous.mesh.first_index == mesh_range.first_index and
            previous.mesh.index_count == mesh_range.index_count and
            previous.mesh.vertex_offset == mesh_range.vertex_offset;
        const same_textures = previous.base_color_view == base_color_view and
            previous.orm_view == orm_view and
            previous.normal_view == normal_view and
            previous.emissive_view == emissive_view;
        if (same_mesh and same_textures) {
            previous.instance_count += 1;
            return;
        }
    }

    assert(result.batch_count < self.scratch_batches.len);
    self.scratch_batches[@as(usize, result.batch_count)] = .{
        .mesh = mesh_range,
        .first_instance = instance_index,
        .instance_count = 1,
        .base_color_view = base_color_view,
        .orm_view = orm_view,
        .normal_view = normal_view,
        .emissive_view = emissive_view,
    };
    result.batch_count += 1;
}

/// Resolves an optional 3D sRGB texture. Omitted (`null`) binds `neutral_fallback`; an explicit
/// `.missing_texture` or out-of-range handle resolves to the table's magenta slot so missing
/// albedo stays visibly flagged.
fn resolveSRGBTextureView(
    textures: *const TextureTable,
    texture: ?TextureSRGB,
    neutral_fallback: vk.ImageView,
) vk.ImageView {
    assert(neutral_fallback != .null);
    const handle = texture orelse return neutral_fallback;
    const resolved = textures.resolveSRGB(handle);
    assert(resolved.texture.view != .null);
    return resolved.texture.view;
}

/// Resolves an optional 3D linear data texture (ORM / normal). Omitted, `.missing_texture`, or
/// stale/out-of-range handles fall back to `neutral_fallback` (`white_unorm` /
/// `flat_normal_unorm`) so magenta sRGB is never sampled as linear math data.
fn resolveLinearTextureView(
    textures: *const TextureTable,
    texture: ?TextureLinear,
    neutral_fallback: vk.ImageView,
) vk.ImageView {
    assert(neutral_fallback != .null);
    const handle = texture orelse return neutral_fallback;
    const resolved = textures.resolveLinear(handle);
    if (resolved.is_fallback) return neutral_fallback;
    assert(resolved.texture.view != .null);
    return resolved.texture.view;
}

fn createDepthImage(device: *const Device, extent: vk.Extent2D) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = depth_format,
        .usage = .{ .depth_stencil_attachment = true, .sampled = true },
        .aspect_mask = .{ .depth = true },
    });
}

fn createNormalRoughnessImage(
    device: *const Device,
    extent: vk.Extent2D,
) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = normal_roughness_format,
        .usage = .{ .color_attachment = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}

fn createAlbedoAOImage(device: *const Device, extent: vk.Extent2D) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = albedo_ao_format,
        .usage = .{ .color_attachment = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}

const DecodedGLBImage = struct {
    width: u32,
    height: u32,
    data: []u8,
};

fn decodeGLBPNG(
    document: *const glb.Document,
    image_index: u32,
    gpa: std.mem.Allocator,
    png_arena: *std.heap.ArenaAllocator,
    file_path: []const u8,
) !DecodedGLBImage {
    assert(image_index < document.images.len);
    assert(file_path.len > 0);
    if (document.images[@as(usize, image_index)].mime_type != .png) {
        return error.UnsupportedGLBImageFormat;
    }

    _ = png_arena.reset(.retain_capacity);
    var label_buffer: [256]u8 = undefined;
    var label_writer = std.Io.Writer.fixed(&label_buffer);
    label_writer.print("{s}#image[{d}]", .{ file_path, image_index }) catch {};
    const label = if (label_writer.buffered().len > 0) label_writer.buffered() else file_path;

    var image_reader = document.imageReader(image_index);
    var diagnostic: ?[]const u8 = null;
    const decoded = png.parse(
        &image_reader,
        png_arena.allocator(),
        gpa,
        &diagnostic,
        .{ .flip_vertical_on_load = false, .requested_channels = 4 },
    ) catch |err| {
        if (diagnostic) |message| {
            std.log.err("Failed to decode PNG {s}: {s}", .{ label, message });
        }
        return err;
    };
    errdefer gpa.free(decoded.data);

    assert(decoded.channels == 4);
    if (decoded.width == 0 or decoded.height == 0 or
        decoded.width > GPUImage.dimension_max or decoded.height > GPUImage.dimension_max)
    {
        return error.InvalidTextureDimensions;
    }
    const expected_bytes: u64 = @as(u64, decoded.width) * decoded.height * 4;
    assert(decoded.data.len == expected_bytes);

    return .{
        .width = decoded.width,
        .height = decoded.height,
        .data = decoded.data,
    };
}

fn getOrUploadGLBTextureSlot(
    cache: *[glb_texture_dedup_max]GLBTextureKey,
    cache_count: *u32,
    document: *const glb.Document,
    image_index: u32,
    format: vk.Format,
    gpa: std.mem.Allocator,
    png_arena: *std.heap.ArenaAllocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    file_path: []const u8,
) !u32 {
    assert(image_index < document.images.len);
    assert(cache_count.* <= glb_texture_dedup_max);
    assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);

    for (0..cache_count.*) |slot_usize| {
        const entry = cache[slot_usize];
        if (entry.primary_image_index == image_index and
            entry.occlusion_image_index == null and
            entry.format == format)
        {
            return entry.slot_index;
        }
    }
    if (cache_count.* >= glb_texture_dedup_max) return error.GLBTextureLimitExceeded;

    const decoded = try decodeGLBPNG(document, image_index, gpa, png_arena, file_path);
    defer gpa.free(decoded.data);

    var label_buffer: [256]u8 = undefined;
    var label_writer = std.Io.Writer.fixed(&label_buffer);
    label_writer.print("{s}#image[{d}]", .{ file_path, image_index }) catch {};
    const label = if (label_writer.buffered().len > 0) label_writer.buffered() else file_path;

    const slot_index = try textures.createSlotFromBytes(
        device,
        transfer,
        .{
            .width = decoded.width,
            .height = decoded.height,
            .format = format,
            .generate_mipmaps = true,
            .label = label,
        },
        decoded.data,
    );
    cache[@as(usize, cache_count.*)] = .{
        .primary_image_index = image_index,
        .occlusion_image_index = null,
        .format = format,
        .slot_index = slot_index,
    };
    cache_count.* += 1;
    return slot_index;
}

/// Packs a separate glTF `occlusionTexture` into the `R` channel of a single linear ORM texture
/// (`R = AO`, `G = roughness`, `B = metallic`), avoiding a second runtime descriptor and fetch.
fn getOrUploadPackedORMTextureSlot(
    cache: *[glb_texture_dedup_max]GLBTextureKey,
    cache_count: *u32,
    document: *const glb.Document,
    metallic_roughness_image_index: ?u32,
    occlusion_image_index: u32,
    gpa: std.mem.Allocator,
    png_arena: *std.heap.ArenaAllocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    file_path: []const u8,
) !u32 {
    assert(occlusion_image_index < document.images.len);
    assert(cache_count.* <= glb_texture_dedup_max);
    if (metallic_roughness_image_index) |primary_index| {
        assert(primary_index < document.images.len);
        assert(primary_index != occlusion_image_index);
    }

    for (0..cache_count.*) |slot_usize| {
        const entry = cache[slot_usize];
        if (entry.primary_image_index == metallic_roughness_image_index and
            entry.occlusion_image_index == occlusion_image_index and
            entry.format == .r8g8b8a8_unorm)
        {
            return entry.slot_index;
        }
    }
    if (cache_count.* >= glb_texture_dedup_max) return error.GLBTextureLimitExceeded;

    var label_buffer: [256]u8 = undefined;
    var label_writer = std.Io.Writer.fixed(&label_buffer);
    const slot_index: u32 = if (metallic_roughness_image_index) |primary_index| blk: {
        const metallic_roughness = try decodeGLBPNG(
            document,
            primary_index,
            gpa,
            png_arena,
            file_path,
        );
        defer gpa.free(metallic_roughness.data);

        const occlusion = try decodeGLBPNG(
            document,
            occlusion_image_index,
            gpa,
            png_arena,
            file_path,
        );
        defer gpa.free(occlusion.data);

        packOcclusionRedChannel(
            metallic_roughness.data,
            metallic_roughness.width,
            metallic_roughness.height,
            occlusion.data,
            occlusion.width,
            occlusion.height,
        );
        label_writer.print(
            "{s}#orm[{d},{d}]",
            .{ file_path, primary_index, occlusion_image_index },
        ) catch {};
        const label = if (label_writer.buffered().len > 0) label_writer.buffered() else file_path;

        break :blk try textures.createSlotFromBytes(
            device,
            transfer,
            .{
                .width = metallic_roughness.width,
                .height = metallic_roughness.height,
                .format = .r8g8b8a8_unorm,
                .generate_mipmaps = true,
                .label = label,
            },
            metallic_roughness.data,
        );
    } else blk: {
        const occlusion = try decodeGLBPNG(
            document,
            occlusion_image_index,
            gpa,
            png_arena,
            file_path,
        );
        defer gpa.free(occlusion.data);

        const pixel_count: u32 = @intCast(@as(u64, occlusion.width) * occlusion.height);
        for (0..@as(usize, pixel_count)) |pixel_index| {
            const offset = pixel_index * 4;
            // Neutral `G = 1.0`, `B = 1.0` preserve scalar roughness/metallic factors unchanged.
            occlusion.data[offset + 1] = 255;
            occlusion.data[offset + 2] = 255;
            occlusion.data[offset + 3] = 255;
        }
        label_writer.print("{s}#orm[none,{d}]", .{ file_path, occlusion_image_index }) catch {};
        const label = if (label_writer.buffered().len > 0) label_writer.buffered() else file_path;

        break :blk try textures.createSlotFromBytes(
            device,
            transfer,
            .{
                .width = occlusion.width,
                .height = occlusion.height,
                .format = .r8g8b8a8_unorm,
                .generate_mipmaps = true,
                .label = label,
            },
            occlusion.data,
        );
    };

    cache[@as(usize, cache_count.*)] = .{
        .primary_image_index = metallic_roughness_image_index,
        .occlusion_image_index = occlusion_image_index,
        .format = .r8g8b8a8_unorm,
        .slot_index = slot_index,
    };
    cache_count.* += 1;
    return slot_index;
}

fn packOcclusionRedChannel(
    target_rgba: []u8,
    target_width: u32,
    target_height: u32,
    source_rgba: []const u8,
    source_width: u32,
    source_height: u32,
) void {
    assert(target_width > 0);
    assert(target_height > 0);
    assert(source_width > 0);
    assert(source_height > 0);
    assert(target_rgba.len == @as(u64, target_width) * target_height * 4);
    assert(source_rgba.len == @as(u64, source_width) * source_height * 4);

    if (target_width == source_width and target_height == source_height) {
        const pixel_count: u32 = @intCast(@as(u64, target_width) * target_height);
        for (0..@as(usize, pixel_count)) |pixel_index| {
            target_rgba[pixel_index * 4] = source_rgba[pixel_index * 4];
        }
        return;
    }

    const source_width_float: f32 = @floatFromInt(source_width);
    const source_height_float: f32 = @floatFromInt(source_height);
    const target_width_float: f32 = @floatFromInt(target_width);
    const target_height_float: f32 = @floatFromInt(target_height);
    const source_x_max: u32 = source_width - 1;
    const source_y_max: u32 = source_height - 1;
    const source_x_max_float: f32 = @floatFromInt(source_x_max);
    const source_y_max_float: f32 = @floatFromInt(source_y_max);

    var target_y: u32 = 0;
    while (target_y < target_height) : (target_y += 1) {
        const raw_source_y =
            ((@as(f32, @floatFromInt(target_y)) + 0.5) * source_height_float) /
            target_height_float - 0.5;
        const clamped_y = std.math.clamp(raw_source_y, 0.0, source_y_max_float);
        const y0: u32 = @intFromFloat(@floor(clamped_y));
        const y1: u32 = @min(y0 + 1, source_y_max);
        const weight_y = clamped_y - @as(f32, @floatFromInt(y0));

        var target_x: u32 = 0;
        while (target_x < target_width) : (target_x += 1) {
            const raw_source_x =
                ((@as(f32, @floatFromInt(target_x)) + 0.5) * source_width_float) /
                target_width_float - 0.5;
            const clamped_x = std.math.clamp(raw_source_x, 0.0, source_x_max_float);
            const x0: u32 = @intFromFloat(@floor(clamped_x));
            const x1: u32 = @min(x0 + 1, source_x_max);
            const weight_x = clamped_x - @as(f32, @floatFromInt(x0));

            const top_left = sampleRedChannel(source_rgba, source_width, x0, y0);
            const top_right = sampleRedChannel(source_rgba, source_width, x1, y0);
            const bottom_left = sampleRedChannel(source_rgba, source_width, x0, y1);
            const bottom_right = sampleRedChannel(source_rgba, source_width, x1, y1);

            const top = top_left + (top_right - top_left) * weight_x;
            const bottom = bottom_left + (bottom_right - bottom_left) * weight_x;
            const blended = top + (bottom - top) * weight_y;
            const quantized = std.math.clamp(@round(blended), 0.0, 255.0);
            const target_offset: usize =
                (@as(usize, target_y) * @as(usize, target_width) + @as(usize, target_x)) * 4;
            target_rgba[target_offset] = @intFromFloat(quantized);
        }
    }
}

fn sampleRedChannel(rgba: []const u8, width: u32, x: u32, y: u32) f32 {
    assert(x < width);
    const offset: usize = (@as(usize, y) * @as(usize, width) + @as(usize, x)) * 4;
    assert(offset < rgba.len);
    return @floatFromInt(rgba[offset]);
}

fn primitiveHasNormalMap(document: *const glb.Document, primitive: glb.Primitive) bool {
    const material_index = primitive.material orelse return false;
    assert(material_index < document.materials.len);
    const material = document.materials[@as(usize, material_index)];
    const normal_ref = material.normal_texture orelse return false;
    assert(normal_ref.index < document.textures.len);
    return document.textures[@as(usize, normal_ref.index)].source != null;
}

fn warnUnsupportedMaterialFeatures(
    file_path: []const u8,
    document: *const glb.Document,
    material: glb.Material,
) void {
    const material_name = material.name orelse "<unnamed>";
    const pbr = material.pbr_metallic_roughness;
    if (pbr.base_color_texture) |texture_ref| {
        warnUnsupportedTextureRef(
            file_path,
            material_name,
            "baseColorTexture",
            document,
            texture_ref,
        );
    }
    if (pbr.metallic_roughness_texture) |texture_ref| {
        warnUnsupportedTextureRef(
            file_path,
            material_name,
            "metallicRoughnessTexture",
            document,
            texture_ref,
        );
    }
    if (material.normal_texture) |normal_ref| {
        warnUnsupportedTextureRef(
            file_path,
            material_name,
            "normalTexture",
            document,
            .{ .index = normal_ref.index, .texcoord = normal_ref.texcoord },
        );
    }
    if (material.occlusion_texture) |occlusion_ref| {
        warnUnsupportedTextureRef(
            file_path,
            material_name,
            "occlusionTexture",
            document,
            .{ .index = occlusion_ref.index, .texcoord = occlusion_ref.texcoord },
        );
    }
    if (material.emissive_texture) |texture_ref| {
        warnUnsupportedTextureRef(
            file_path,
            material_name,
            "emissiveTexture",
            document,
            texture_ref,
        );
    }
    if (material.alpha_mode != .@"opaque") {
        std.log.warn(
            "GLB {s} material '{s}': alphaMode {t} is not yet supported (rendered opaque)",
            .{ file_path, material_name, material.alpha_mode },
        );
    }
    if (material.double_sided) {
        std.log.warn(
            "GLB {s} material '{s}': doubleSided is not yet supported (back-face culled)",
            .{ file_path, material_name },
        );
    }
}

fn warnUnsupportedTextureRef(
    file_path: []const u8,
    material_name: []const u8,
    slot_name: []const u8,
    document: *const glb.Document,
    texture_ref: glb.TextureRef,
) void {
    if (texture_ref.texcoord != 0) {
        std.log.warn(
            "GLB {s} material '{s}' {s}: texCoord {d} is not supported; sampling UV set 0",
            .{ file_path, material_name, slot_name, texture_ref.texcoord },
        );
    }
    const texture = document.textures[@as(usize, texture_ref.index)];
    const sampler_index = texture.sampler orelse return;
    const sampler = document.samplers[@as(usize, sampler_index)];
    const mag_matches = sampler.mag_filter == null or sampler.mag_filter.? == .linear;
    const min_matches = sampler.min_filter == null or
        sampler.min_filter.? == .linear or
        sampler.min_filter.? == .linear_mipmap_linear or
        sampler.min_filter.? == .linear_mipmap_nearest;
    const wrap_matches = sampler.wrap_s == .repeat and sampler.wrap_t == .repeat;
    if (!(mag_matches and min_matches and wrap_matches)) {
        std.log.warn(
            "GLB {s} material '{s}' {s}: sampler (mag={?t}, min={?t}, wrapS={t}, wrapT={t}) " ++
                "ignored; using shared trilinear/repeat sampler",
            .{
                file_path,
                material_name,
                slot_name,
                sampler.mag_filter,
                sampler.min_filter,
                sampler.wrap_s,
                sampler.wrap_t,
            },
        );
    }
}

fn transformPointMatrix4(matrix: [16]f32, point: [3]f32) [3]f32 {
    return .{
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    };
}

/// Transforms a glTF tangent direction by the upper 3x3 of `matrix`, Gram-Schmidt orthogonalizes
/// it against `world_normal`, and flips handedness `w` when `is_mirrored` reflects the frame.
/// A degenerate tangent becomes zero so the shader skips normal perturbation safely.
fn transformTangentMatrix4(
    matrix: [16]f32,
    world_normal: [3]f32,
    local_tangent: [4]f32,
    is_mirrored: bool,
) [4]f32 {
    const raw = [3]f32{
        matrix[0] * local_tangent[0] + matrix[4] * local_tangent[1] + matrix[8] * local_tangent[2],
        matrix[1] * local_tangent[0] + matrix[5] * local_tangent[1] + matrix[9] * local_tangent[2],
        matrix[2] * local_tangent[0] + matrix[6] * local_tangent[1] + matrix[10] * local_tangent[2],
    };
    const dot_normal =
        raw[0] * world_normal[0] + raw[1] * world_normal[1] + raw[2] * world_normal[2];
    const orthogonal = [3]f32{
        raw[0] - world_normal[0] * dot_normal,
        raw[1] - world_normal[1] * dot_normal,
        raw[2] - world_normal[2] * dot_normal,
    };
    const length_sq =
        orthogonal[0] * orthogonal[0] +
        orthogonal[1] * orthogonal[1] +
        orthogonal[2] * orthogonal[2];
    const raw_sign: f32 = if (local_tangent[3] < 0.0) -1.0 else 1.0;
    const handedness: f32 = if (is_mirrored) -raw_sign else raw_sign;
    if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
        return .{ 0.0, 0.0, 0.0, handedness };
    }
    const inverse_length = 1.0 / @sqrt(length_sq);
    return .{
        orthogonal[0] * inverse_length,
        orthogonal[1] * inverse_length,
        orthogonal[2] * inverse_length,
        handedness,
    };
}

fn synthesizeSmoothNormals(vertices: []Vertex3D, indices: []const u32) void {
    assert(indices.len % 3 == 0);

    var triangle_start: usize = 0;
    while (triangle_start + 2 < indices.len) : (triangle_start += 3) {
        const index_a: usize = @intCast(indices[triangle_start]);
        const index_b: usize = @intCast(indices[triangle_start + 1]);
        const index_c: usize = @intCast(indices[triangle_start + 2]);
        const face_normal = glb.computeFlatNormal(
            vertices[index_a].position,
            vertices[index_b].position,
            vertices[index_c].position,
        );
        for ([_]usize{ index_a, index_b, index_c }) |vertex_index| {
            vertices[vertex_index].normal[0] += face_normal[0];
            vertices[vertex_index].normal[1] += face_normal[1];
            vertices[vertex_index].normal[2] += face_normal[2];
        }
    }
    for (vertices) |*vertex| {
        const normal = vertex.normal;
        const length_sq =
            normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
            vertex.normal = .{ 0.0, 1.0, 0.0 };
        } else {
            const inverse_length = 1.0 / @sqrt(length_sq);
            vertex.normal = .{
                normal[0] * inverse_length,
                normal[1] * inverse_length,
                normal[2] * inverse_length,
            };
        }
    }
}
