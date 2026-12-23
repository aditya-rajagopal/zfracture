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
const GPUTimestamps = @import("gpu_timestamps.zig").GPUTimestamps;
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
const SkinnedVertex3D = Renderer.SkinnedVertex3D;
const MeshHandle = Renderer.MeshHandle;
const SkinnedMeshHandle = Renderer.SkinnedMeshHandle;
const TextureSRGB = Renderer.TextureSRGB;
const TextureLinear = Renderer.TextureLinear;
const ModelHandle = Renderer.ModelHandle;
const SkinnedModelHandle = Renderer.SkinnedModelHandle;
const SkinPoseSpan = Renderer.SkinPoseSpan;
const PointLightEntry = Renderer.PointLightEntry;
const Material = Renderer.Material;
const LayeredMaterial = Renderer.LayeredMaterial;
const GroundContact = Renderer.GroundContact;
const View3D = Renderer.View3D;
const Lighting3D = Renderer.Lighting3D;
const Shadow3D = Renderer.Shadow3D;
const GLBLoadOptions = Renderer.GLBLoadOptions;
const SkinnedGLBLoadOptions = Renderer.SkinnedGLBLoadOptions;
const DrawStats3D = Renderer.DrawStats3D;
const DrawCommand3D = Renderer.DrawCommand3D;
const SkinnedDrawCommand3D = Renderer.SkinnedDrawCommand3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;
const skin_joint_count_max = Renderer.skin_joint_count_max;
pub const Config = Renderer.Scene3DConfig;

const Self = @This();

pub const frames_in_flight_max: u32 = 2;
/// Built-in 1x1 fallback textures uploaded into `TextureTable` during `Scene3D.init`:
/// `white_srgb`, `white_unorm`, and `flat_normal_unorm`.
pub const builtin_texture_count: u32 = 3;
pub const depth_format: vk.Format = .d32_sfloat;
pub const normal_roughness_format: vk.Format = .r16g16b16a16_sfloat;
pub const albedo_ao_format: vk.Format = .r8g8b8a8_srgb;
/// `(metallic, emission share)`: the share of the pixel's radiance its material emits itself.
pub const metallic_format: vk.Format = .r8g8_unorm;

const mesh_shader_bytes align(@alignOf(u32)) = @embedFile("mesh_shader").*;
const glb_texture_dedup_max: u32 = 64;
const unassigned_material_slot: u32 = std.math.maxInt(u32);
/// Static meshes go to one of these pipelines, in this order.
const StaticPipeline = std.meta.Tag(DrawCommand3D.Shading);
/// A mesh can need one draw for each pipeline.
const static_batches_per_mesh: u32 = std.enums.values(StaticPipeline).len;
/// `GPUMaterialLayer.material_index` of a layer that is not there. Matches `material_layer_none` in
/// `mesh.slang`.
const material_layer_none: u32 = std.math.maxInt(u32);

// Scalar-layout match for `struct GPUInstance` in `assets/shaders/mesh.slang` and `shadow.slang`.
const GPUInstance = extern struct {
    transform: Transform,
    /// Counts into the layered materials in instances drawn by `MeshPipeline.layered_handle`, and
    /// holds `GPUGroundedIndices` in those drawn by `MeshPipeline.grounded_handle`.
    material_index: u32,
};

/// Both indices of an object that fades into the ground share one number, so that other instances
/// do not get larger. `init` makes sure that they fit.
const GPUGroundedIndices = bitpack struct(u32) {
    material_index: u16,
    contact_index: u16,
};
const grounded_index_count_max: u32 = std.math.maxInt(u16) + 1;

// Scalar-layout match for `struct GPUSkinnedInstance` in `mesh.slang` and `shadow.slang`.
const GPUSkinnedInstance = extern struct {
    transform: Transform,
    material_index: u32,
    skin_offset: u32,
};

// Scalar-layout match for `struct GPUMaterial` in `assets/shaders/mesh.slang`.
const GPUMaterial = extern struct {
    base_color: [4]f32,
    emissive_factor: [3]f32 = .{ 0.0, 0.0, 0.0 },
    roughness: f32,
    metallic: f32,
    normal_scale: f32 = 0.0,
    occlusion_strength: f32 = 0.0,
    base_color_texture_index: u32,
    orm_texture_index: u32,
    normal_texture_index: u32,
    emissive_texture_index: u32,
    flags: Flags,
    brightness_variation: f32 = 0.0,
    brightness_patches_per_repeat: f32 = 0.0,
    height_meters: f32 = 0.0,

    const Flags = bitpack struct(u32) {
        cast_shadows: bool,
        lights_indirect: bool,
        hex_tiling: bool,
        reserved: u29 = 0,
    };
};

// Scalar-layout match for `struct GPUMaterialLayer` in `assets/shaders/mesh.slang`.
const GPUMaterialLayer = extern struct {
    material_index: u32,
    repeats_per_meter: f32,
    height_meters: f32,
    surface_wetness: f32,

    const none: GPUMaterialLayer = .{
        .material_index = material_layer_none,
        .repeats_per_meter = 1.0,
        .height_meters = 0.0,
        .surface_wetness = 0.0,
    };
};

// Scalar-layout match for `struct GPULayeredMaterial` in `assets/shaders/mesh.slang`.
const GPULayeredMaterial = extern struct {
    base: GPUMaterialLayer,
    layers: [LayeredMaterial.layer_count_max]GPUMaterialLayer,
    alpha_layer: GPUMaterialLayer,
    mask_min: [2]f32,
    mask_inverse_size: [2]f32,
    mask_texture_index: u32,
    water_depth_meters: f32,
    water_murkiness_per_meter: f32,
};

// Scalar-layout match for `struct GPUGroundContact` in `assets/shaders/mesh.slang`.
const GPUGroundContact = extern struct {
    layered_material_index: u32,
    floor_normal: [3]f32,
    floor_offset_meters: f32,
    ground_height_meters_max: f32,
    fade_meters: f32,
    surface_wetness: f32,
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

const LocalBounds = struct {
    center: Vec3 = Vec3.zero,
    half_extents: Vec3 = Vec3.zero,
};

const MeshRange = struct {
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    bounds: LocalBounds = .{},
};

/// Buffer space a static mesh slot owns, which can exceed its live `MeshRange` after
/// `replaceMesh` shrinks it; kept apart from `MeshRange` so per-draw culling stays compact.
const MeshReservation = struct {
    vertex_count: u32,
    index_count: u32,
};

const SkinnedMeshRange = struct {
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    required_joint_count: u16,
    /// Offset in GPU `joint_buffer` used for `.bind_pose` and release fallbacks: `0` (shared
    /// identity block) for `createSkinnedMesh`, or the model's static rest-pose palette for GLB.
    rest_skin_offset: u32 = 0,
    bounds: LocalBounds = .{},
};

const InstanceVisibility = enum(u8) {
    culled = 0,
    shadow_only = 1,
    both = 2,
    camera_only = 3,

    fn hiddenFromCamera(self: InstanceVisibility) InstanceVisibility {
        return switch (self) {
            .culled, .camera_only => .culled,
            .shadow_only, .both => .shadow_only,
        };
    }
};

const FrustumPlane = math.FrustumPlane;
const Frustum = math.Frustum;

const ScaledBasis = struct {
    axis_x: Vec3,
    axis_y: Vec3,
    axis_z: Vec3,

    fn fromTransform(transform: Transform) ScaledBasis {
        return .{
            .axis_x = transform.rotation.rotateVector(Vec3.unit_x).scale(transform.scale.x),
            .axis_y = transform.rotation.rotateVector(Vec3.unit_y).scale(transform.scale.y),
            .axis_z = transform.rotation.rotateVector(Vec3.unit_z).scale(transform.scale.z),
        };
    }
};

const ModelPrimitive = struct {
    mesh: MeshHandle,
    material: Material,
};

const ModelRecord = struct {
    first_primitive: u32,
    bounds: AABB3,
};

const SkinnedModelPrimitive = struct {
    mesh: SkinnedMeshHandle,
    material: Material,
};

const SkinnedModelRecord = struct {
    first_primitive: u32,
    joint_count: u16,
    bounds: AABB3,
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
    skinned_instance_buffer: HostBuffer = .{},
    material_buffer: HostBuffer = .{},
    layered_material_buffer: HostBuffer = .{},
    ground_contact_buffer: HostBuffer = .{},
    indirect_buffer: HostBuffer = .{},
    skinned_indirect_buffer: HostBuffer = .{},
    joint_buffer: HostBuffer = .{},
    uniform_buffer: HostBuffer = .{},

    fn init(
        device: *const Device,
        instance_capacity: u32,
        skinned_instance_capacity: u32,
        material_capacity_total: u32,
        layered_material_capacity: u32,
        ground_contact_capacity: u32,
        mesh_capacity: u32,
        skinned_mesh_capacity: u32,
        joint_buffer_matrix_capacity: u32,
    ) HostBuffer.InitError!FrameBuffers {
        assert(instance_capacity > 0);
        assert(skinned_instance_capacity > 0);
        assert(material_capacity_total >= 2);
        assert(layered_material_capacity >= 2);
        assert(ground_contact_capacity >= 2);
        assert(mesh_capacity > 0);
        assert(skinned_mesh_capacity > 0);
        assert(joint_buffer_matrix_capacity > skin_joint_count_max);

        const instance_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, instance_capacity) * @sizeOf(GPUInstance);
        var instance_buffer = try HostBuffer.init(
            device,
            instance_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer instance_buffer.deinit(device);

        const skinned_instance_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, skinned_instance_capacity) * @sizeOf(GPUSkinnedInstance);
        var skinned_instance_buffer = try HostBuffer.init(
            device,
            skinned_instance_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer skinned_instance_buffer.deinit(device);

        const material_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, material_capacity_total) * @sizeOf(GPUMaterial);
        var material_buffer = try HostBuffer.init(
            device,
            material_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer material_buffer.deinit(device);

        const layered_material_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, layered_material_capacity) * @sizeOf(GPULayeredMaterial);
        var layered_material_buffer = try HostBuffer.init(
            device,
            layered_material_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer layered_material_buffer.deinit(device);

        const ground_contact_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, ground_contact_capacity) * @sizeOf(GPUGroundContact);
        var ground_contact_buffer = try HostBuffer.init(
            device,
            ground_contact_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer ground_contact_buffer.deinit(device);

        // First half stores main-pass indirect commands; second half stores shadow-pass commands.
        const indirect_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, mesh_capacity) * static_batches_per_mesh * 2 *
            @sizeOf(vk.DrawIndexedIndirectCommand);
        var indirect_buffer = try HostBuffer.init(
            device,
            indirect_size_bytes,
            .{ .indirect_buffer = true },
            .prefer_device_local,
        );
        errdefer indirect_buffer.deinit(device);

        const skinned_indirect_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, skinned_mesh_capacity) * 2 * @sizeOf(vk.DrawIndexedIndirectCommand);
        var skinned_indirect_buffer = try HostBuffer.init(
            device,
            skinned_indirect_size_bytes,
            .{ .indirect_buffer = true },
            .prefer_device_local,
        );
        errdefer skinned_indirect_buffer.deinit(device);

        // GPU `joint_buffer` layout:
        //   `[0..skin_joint_count_max)` shared identity block (`createSkinnedMesh`)
        //   `[skin_joint_count_max..dynamic_end)` per-frame animated poses (`pushSkinPose`)
        //   `[dynamic_end..joint_buffer_matrix_capacity)` static GLB rest-pose palettes.
        // Pre-fill all slots with identity once at startup so unwritten slots never hold NaN.
        const joint_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, joint_buffer_matrix_capacity) * @sizeOf(Mat4);
        var joint_buffer = try HostBuffer.init(
            device,
            joint_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer joint_buffer.deinit(device);
        @memset(joint_buffer.mappedSlice(Mat4, joint_buffer_matrix_capacity), Mat4.identity);

        const uniform_buffer = try HostBuffer.init(
            device,
            @sizeOf(FrameUniforms),
            .{ .uniform_buffer = true },
            .prefer_device_local,
        );

        return .{
            .instance_buffer = instance_buffer,
            .skinned_instance_buffer = skinned_instance_buffer,
            .material_buffer = material_buffer,
            .layered_material_buffer = layered_material_buffer,
            .ground_contact_buffer = ground_contact_buffer,
            .indirect_buffer = indirect_buffer,
            .skinned_indirect_buffer = skinned_indirect_buffer,
            .joint_buffer = joint_buffer,
            .uniform_buffer = uniform_buffer,
        };
    }

    fn deinit(self: *FrameBuffers, device: *const Device) void {
        assert(self.instance_buffer.handle != .null);
        assert(self.skinned_instance_buffer.handle != .null);
        assert(self.material_buffer.handle != .null);
        assert(self.layered_material_buffer.handle != .null);
        assert(self.ground_contact_buffer.handle != .null);
        assert(self.indirect_buffer.handle != .null);
        assert(self.skinned_indirect_buffer.handle != .null);
        assert(self.joint_buffer.handle != .null);
        assert(self.uniform_buffer.handle != .null);

        self.uniform_buffer.deinit(device);
        self.joint_buffer.deinit(device);
        self.skinned_indirect_buffer.deinit(device);
        self.indirect_buffer.deinit(device);
        self.ground_contact_buffer.deinit(device);
        self.layered_material_buffer.deinit(device);
        self.material_buffer.deinit(device);
        self.skinned_instance_buffer.deinit(device);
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

// TODO(depth-prepass): Benchmark a vertex-only camera depth prepass on Windows IMR GPUs once
// larger levels or heavier fragment work (such as POM) land and `mesh_ns` becomes significant.
// Multi-draw indirect makes it 1 extra `cmdDrawIndexedIndirect` over `main_commands` before
// switching `MeshPipeline` to `depth_compare_op = .less_or_equal` and `depth_write_enable =
// .false` (with shared `invariant` clip-position math). Skip on Apple Silicon TBDR unless
// measured faster, since hardware HSR already eliminates opaque overdraw in-tile.
const MeshPipeline = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    static_handle: vk.Pipeline = .null,
    skinned_handle: vk.Pipeline = .null,
    /// `static_handle` for layered materials. As a branch in the same shader, they made every
    /// ordinary surface 5% slower.
    layered_handle: vk.Pipeline = .null,
    /// `static_handle` for objects that fade into layered ground.
    grounded_handle: vk.Pipeline = .null,
    color_format: vk.Format = .undefined,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        device: *const Device,
        color_format: vk.Format,
        bindless_set_layout: vk.DescriptorSetLayout,
    ) InitError!MeshPipeline {
        assert(device.surface != .null);
        assert(color_format != .undefined);
        assert(bindless_set_layout != .null);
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
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 3,
                .descriptor_type = .sampler,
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
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 6,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 7,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 8,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 9,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 10,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 11,
                .descriptor_type = .storage_buffer,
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

        const set_layouts = [_]vk.DescriptorSetLayout{
            descriptor_set_layout,
            bindless_set_layout,
        };
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const static_shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMainStatic",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMain",
            },
        };
        const layered_shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMainStatic",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMainLayered",
            },
        };
        const grounded_shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMainStatic",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMainGrounded",
            },
        };
        const skinned_shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMainSkinned",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMain",
            },
        };

        const static_vertex_bindings = [_]vk.VertexInputBindingDescription{.{
            .binding = 0,
            .stride = @sizeOf(Vertex3D),
            .input_rate = .vertex,
        }};
        const static_vertex_attributes = [_]vk.VertexInputAttributeDescription{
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
        const static_vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = static_vertex_bindings.len,
            .p_vertex_binding_descriptions = &static_vertex_bindings,
            .vertex_attribute_description_count = static_vertex_attributes.len,
            .p_vertex_attribute_descriptions = &static_vertex_attributes,
        };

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
                .location = 1,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(SkinnedVertex3D, "normal"),
            },
            .{
                .location = 2,
                .binding = 0,
                .format = .r32g32_sfloat,
                .offset = @offsetOf(SkinnedVertex3D, "uv"),
            },
            .{
                .location = 3,
                .binding = 0,
                .format = .r32g32b32a32_sfloat,
                .offset = @offsetOf(SkinnedVertex3D, "tangent"),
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
        // Y-up CCW faces remain CCW in Y-down screen space because `perspectiveVulkan` flips Y.
        // NOTE(mirrored-skinning): Negative-scale bones invert triangle winding on skinned meshes
        // and will be back-face culled while `.back` culling is fixed (no dynamic cull mode yet).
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
            metallic_format,
        };
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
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
                .p_color_blend_state = &color_blend_state,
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
                .p_color_blend_state = &color_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
            .{
                .p_next = &rendering_info,
                .stage_count = layered_shader_stages.len,
                .p_stages = &layered_shader_stages,
                .p_vertex_input_state = &static_vertex_input_state,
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
            },
            .{
                .p_next = &rendering_info,
                .stage_count = grounded_shader_stages.len,
                .p_stages = &grounded_shader_stages,
                .p_vertex_input_state = &static_vertex_input_state,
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
            },
        };
        var pipelines: [create_infos.len]vk.Pipeline = @splat(.null);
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
        for (pipelines) |handle| assert(handle != .null);

        return .{
            .descriptor_set_layout = descriptor_set_layout,
            .layout = layout,
            .static_handle = pipelines[0],
            .skinned_handle = pipelines[1],
            .layered_handle = pipelines[2],
            .grounded_handle = pipelines[3],
            .color_format = color_format,
        };
    }

    fn deinit(self: *MeshPipeline, device: *const Device) void {
        assert(self.static_handle != .null);
        assert(self.skinned_handle != .null);
        assert(self.layered_handle != .null);
        assert(self.grounded_handle != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.grounded_handle, null);
        vk_device.destroyPipeline(logical_device, self.layered_handle, null);
        vk_device.destroyPipeline(logical_device, self.skinned_handle, null);
        vk_device.destroyPipeline(logical_device, self.static_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.static_handle == .null);
        assert(self.skinned_handle == .null);
        assert(self.layered_handle == .null);
        assert(self.grounded_handle == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

comptime {
    assert(mesh_shader_bytes.len > 0);
    assert(mesh_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(GPUInstance) == 44);
    assert(@offsetOf(GPUInstance, "transform") == 0);
    assert(@offsetOf(GPUInstance, "material_index") == 40);
    assert(@sizeOf(GPUSkinnedInstance) == 48);
    assert(@offsetOf(GPUSkinnedInstance, "transform") == 0);
    assert(@offsetOf(GPUSkinnedInstance, "material_index") == 40);
    assert(@offsetOf(GPUSkinnedInstance, "skin_offset") == 44);
    assert(@sizeOf(GPUMaterial) == 76);
    assert(@offsetOf(GPUMaterial, "base_color") == 0);
    assert(@offsetOf(GPUMaterial, "emissive_factor") == 16);
    assert(@offsetOf(GPUMaterial, "roughness") == 28);
    assert(@offsetOf(GPUMaterial, "metallic") == 32);
    assert(@offsetOf(GPUMaterial, "normal_scale") == 36);
    assert(@offsetOf(GPUMaterial, "occlusion_strength") == 40);
    assert(@offsetOf(GPUMaterial, "base_color_texture_index") == 44);
    assert(@offsetOf(GPUMaterial, "orm_texture_index") == 48);
    assert(@offsetOf(GPUMaterial, "normal_texture_index") == 52);
    assert(@offsetOf(GPUMaterial, "emissive_texture_index") == 56);
    assert(@offsetOf(GPUMaterial, "flags") == 60);
    assert(@offsetOf(GPUMaterial, "brightness_variation") == 64);
    assert(@offsetOf(GPUMaterial, "brightness_patches_per_repeat") == 68);
    assert(@offsetOf(GPUMaterial, "height_meters") == 72);
    assert(@sizeOf(GPUMaterialLayer) == 16);
    assert(@offsetOf(GPUMaterialLayer, "material_index") == 0);
    assert(@offsetOf(GPUMaterialLayer, "repeats_per_meter") == 4);
    assert(@offsetOf(GPUMaterialLayer, "height_meters") == 8);
    assert(@offsetOf(GPUMaterialLayer, "surface_wetness") == 12);
    assert(@sizeOf(GPULayeredMaterial) == 108);
    assert(@offsetOf(GPULayeredMaterial, "base") == 0);
    assert(@offsetOf(GPULayeredMaterial, "layers") == 16);
    assert(@offsetOf(GPULayeredMaterial, "alpha_layer") == 64);
    assert(@offsetOf(GPULayeredMaterial, "mask_min") == 80);
    assert(@offsetOf(GPULayeredMaterial, "mask_inverse_size") == 88);
    assert(@offsetOf(GPULayeredMaterial, "mask_texture_index") == 96);
    assert(@offsetOf(GPULayeredMaterial, "water_depth_meters") == 100);
    assert(@offsetOf(GPULayeredMaterial, "water_murkiness_per_meter") == 104);
    assert(@sizeOf(GPUGroundContact) == 32);
    assert(@offsetOf(GPUGroundContact, "layered_material_index") == 0);
    assert(@offsetOf(GPUGroundContact, "floor_normal") == 4);
    assert(@offsetOf(GPUGroundContact, "floor_offset_meters") == 16);
    assert(@offsetOf(GPUGroundContact, "ground_height_meters_max") == 20);
    assert(@offsetOf(GPUGroundContact, "fade_meters") == 24);
    assert(@offsetOf(GPUGroundContact, "surface_wetness") == 28);
    assert(@sizeOf(vk.DrawIndexedIndirectCommand) == 20);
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
}

pipeline: MeshPipeline,
depth_image: GPUImage,
normal_roughness_image: GPUImage,
albedo_ao_image: GPUImage,
metallic_image: GPUImage,
material_sampler: MaterialSampler,
white_srgb_slot: u32,
white_unorm_slot: u32,
flat_normal_slot: u32,
brdf_lut: BrdfLut,
// TODO(memory-lifetimes): Once real level loading/unloading arrives, split static vertex/index
// mega-buffers and textures by lifetime (permanent resident vs. level-scoped arenas, or
// fixed-size GPU slabs) so small levels do not pay the peak VRAM budget of the largest level.
vertex_buffer: DeviceBuffer,
index_buffer: DeviceBuffer,
skinned_vertex_buffer: DeviceBuffer,
skinned_index_buffer: DeviceBuffer,
frame_buffers: [frames_in_flight_max]FrameBuffers,

meshes: []MeshRange,
/// Parallel to `meshes`; valid for the first `mesh_count` slots.
mesh_reservations: []MeshReservation,
mesh_count: u32,
vertex_capacity: u32,
vertex_count: u32,
index_capacity: u32,
index_count: u32,

skinned_meshes: []SkinnedMeshRange,
skinned_mesh_count: u32,
skinned_vertex_capacity: u32,
skinned_vertex_count: u32,
skinned_index_capacity: u32,
skinned_index_count: u32,

models: []ModelRecord,
model_primitive_counts: []u32,
model_count: u32,
model_primitives: []ModelPrimitive,
model_primitive_count: u32,

skinned_models: []SkinnedModelRecord,
skinned_model_primitive_counts: []u32,
skinned_model_count: u32,
skinned_model_primitives: []SkinnedModelPrimitive,
skinned_model_primitive_count: u32,

instance_capacity: u32,
skinned_instance_capacity: u32,
joint_matrix_capacity: u32,
rest_joint_matrix_capacity: u32,
rest_joint_matrix_count: u32,
material_capacity_total: u32,
command_buffer: CommandBuffer3D,
mesh_shadow_only_counts: []u32,
mesh_both_counts: []u32,
mesh_camera_only_counts: []u32,
mesh_shadow_only_cursors: []u32,
mesh_both_cursors: []u32,
mesh_camera_only_cursors: []u32,
instance_visibility: []InstanceVisibility,
model_primitive_material_slots: []u32,
skinned_mesh_shadow_only_counts: []u32,
skinned_mesh_both_counts: []u32,
skinned_mesh_camera_only_counts: []u32,
skinned_mesh_shadow_only_cursors: []u32,
skinned_mesh_both_cursors: []u32,
skinned_mesh_camera_only_cursors: []u32,
skinned_instance_visibility: []InstanceVisibility,
skinned_model_primitive_material_slots: []u32,

pub fn init(
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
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
        config.skinned_vertex_capacity == 0 or
        config.skinned_vertex_capacity > std.math.maxInt(i32) or
        config.skinned_index_capacity == 0 or
        config.skinned_mesh_capacity == 0 or
        config.model_capacity == 0 or
        config.model_primitive_capacity == 0 or
        config.skinned_model_capacity == 0 or
        config.skinned_model_primitive_capacity == 0 or
        config.material_capacity < 2 or
        config.layered_material_capacity < 2 or
        config.ground_contact_capacity < 2 or
        config.ground_contact_capacity > grounded_index_count_max or
        config.instance_capacity == 0 or
        config.skinned_instance_capacity == 0 or
        config.joint_matrix_capacity == 0 or
        config.rest_joint_matrix_capacity == 0 or
        config.skin_pose_capacity < 2)
    {
        return error.InvalidScene3DConfig;
    }
    const dynamic_joint_end = std.math.add(
        u32,
        skin_joint_count_max,
        config.joint_matrix_capacity,
    ) catch return error.InvalidScene3DConfig;
    const joint_buffer_matrix_capacity = std.math.add(
        u32,
        dynamic_joint_end,
        config.rest_joint_matrix_capacity,
    ) catch return error.InvalidScene3DConfig;
    const rigid_material_capacity = std.math.add(
        u32,
        config.material_capacity,
        config.model_primitive_capacity,
    ) catch return error.InvalidScene3DConfig;
    const material_capacity_total = std.math.add(
        u32,
        rigid_material_capacity,
        config.skinned_model_primitive_capacity,
    ) catch return error.InvalidScene3DConfig;
    // Static meshes never use the materials of skinned models, which come last.
    if (rigid_material_capacity > grounded_index_count_max) return error.InvalidScene3DConfig;

    var pipeline = try MeshPipeline.init(device, color_format, textures.bindless_set_layout);
    errdefer pipeline.deinit(device);

    var depth_image = try createDepthImage(device, extent);
    errdefer depth_image.deinit(device);

    var normal_roughness_image = try createNormalRoughnessImage(device, extent);
    errdefer normal_roughness_image.deinit(device);

    var albedo_ao_image = try createAlbedoAOImage(device, extent);
    errdefer albedo_ao_image.deinit(device);

    var metallic_image = try createMetallicImage(device, extent);
    errdefer metallic_image.deinit(device);

    var material_sampler = try MaterialSampler.init(device);
    errdefer material_sampler.deinit(device);

    const saved_texture_count = textures.count;
    errdefer textures.rollbackToCount(device, saved_texture_count);

    const white_rgba = [_]u8{ 255, 255, 255, 255 };
    const flat_normal_rgba = [_]u8{ 128, 128, 255, 255 };

    const white_srgb_slot = try textures.createSlotFromBytes(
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
    const white_unorm_slot = try textures.createSlotFromBytes(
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
    const flat_normal_slot = try textures.createSlotFromBytes(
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
    assert(textures.count - saved_texture_count == builtin_texture_count);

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

    const skinned_vertex_bytes_max: vk.DeviceSize =
        @as(vk.DeviceSize, config.skinned_vertex_capacity) * @sizeOf(SkinnedVertex3D);
    var skinned_vertex_buffer = try DeviceBuffer.init(
        device,
        skinned_vertex_bytes_max,
        .{ .transfer_dst = true, .vertex_buffer = true },
    );
    errdefer skinned_vertex_buffer.deinit(device);

    const skinned_index_bytes_max: vk.DeviceSize =
        @as(vk.DeviceSize, config.skinned_index_capacity) * @sizeOf(u32);
    var skinned_index_buffer = try DeviceBuffer.init(
        device,
        skinned_index_bytes_max,
        .{ .transfer_dst = true, .index_buffer = true },
    );
    errdefer skinned_index_buffer.deinit(device);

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
        slot.* = try FrameBuffers.init(
            device,
            config.instance_capacity,
            config.skinned_instance_capacity,
            material_capacity_total,
            config.layered_material_capacity,
            config.ground_contact_capacity,
            config.mesh_capacity,
            config.skinned_mesh_capacity,
            joint_buffer_matrix_capacity,
        );
        frame_initialized_count += 1;
    }

    const meshes = try gpa.alloc(MeshRange, @as(usize, config.mesh_capacity));
    errdefer gpa.free(meshes);

    const mesh_reservations = try gpa.alloc(MeshReservation, @as(usize, config.mesh_capacity));
    errdefer gpa.free(mesh_reservations);

    const skinned_meshes = try gpa.alloc(
        SkinnedMeshRange,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_meshes);

    const models = try gpa.alloc(ModelRecord, @as(usize, config.model_capacity));
    errdefer gpa.free(models);

    const model_primitive_counts = try gpa.alloc(u32, @as(usize, config.model_capacity));
    errdefer gpa.free(model_primitive_counts);

    const model_primitives = try gpa.alloc(
        ModelPrimitive,
        @as(usize, config.model_primitive_capacity),
    );
    errdefer gpa.free(model_primitives);

    const skinned_models = try gpa.alloc(
        SkinnedModelRecord,
        @as(usize, config.skinned_model_capacity),
    );
    errdefer gpa.free(skinned_models);

    const skinned_model_primitive_counts = try gpa.alloc(
        u32,
        @as(usize, config.skinned_model_capacity),
    );
    errdefer gpa.free(skinned_model_primitive_counts);

    const skinned_model_primitives = try gpa.alloc(
        SkinnedModelPrimitive,
        @as(usize, config.skinned_model_primitive_capacity),
    );
    errdefer gpa.free(skinned_model_primitives);

    const draw_commands = try gpa.alloc(DrawCommand3D, @as(usize, config.instance_capacity));
    errdefer gpa.free(draw_commands);

    const skinned_draw_commands = try gpa.alloc(
        SkinnedDrawCommand3D,
        @as(usize, config.skinned_instance_capacity),
    );
    errdefer gpa.free(skinned_draw_commands);

    const materials = try gpa.alloc(Material, @as(usize, config.material_capacity));
    errdefer gpa.free(materials);

    const layered_materials = try gpa.alloc(
        LayeredMaterial,
        @as(usize, config.layered_material_capacity),
    );
    errdefer gpa.free(layered_materials);

    const ground_contacts = try gpa.alloc(
        GroundContact,
        @as(usize, config.ground_contact_capacity),
    );
    errdefer gpa.free(ground_contacts);

    const joint_matrices = try gpa.alloc(Mat4, @as(usize, config.joint_matrix_capacity));
    errdefer gpa.free(joint_matrices);

    const skin_poses = try gpa.alloc(SkinPoseSpan, @as(usize, config.skin_pose_capacity));
    errdefer gpa.free(skin_poses);

    const unshadowed_point_lights = try gpa.alloc(
        PointLightEntry,
        @as(usize, config.unshadowed_point_light_capacity),
    );
    errdefer gpa.free(unshadowed_point_lights);

    const shadowed_point_lights = try gpa.alloc(
        PointLightEntry,
        @as(usize, config.shadowed_point_light_capacity),
    );
    errdefer gpa.free(shadowed_point_lights);

    const static_batch_capacity = @as(usize, config.mesh_capacity) * static_batches_per_mesh;
    const mesh_shadow_only_counts = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_shadow_only_counts);

    const mesh_both_counts = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_both_counts);

    const mesh_camera_only_counts = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_camera_only_counts);

    const mesh_shadow_only_cursors = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_shadow_only_cursors);

    const mesh_both_cursors = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_both_cursors);

    const mesh_camera_only_cursors = try gpa.alloc(u32, static_batch_capacity);
    errdefer gpa.free(mesh_camera_only_cursors);

    const instance_visibility = try gpa.alloc(
        InstanceVisibility,
        @as(usize, config.instance_capacity),
    );
    errdefer gpa.free(instance_visibility);

    const model_primitive_material_slots = try gpa.alloc(
        u32,
        @as(usize, config.model_primitive_capacity),
    );
    errdefer gpa.free(model_primitive_material_slots);

    const skinned_mesh_shadow_only_counts = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_shadow_only_counts);

    const skinned_mesh_both_counts = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_both_counts);

    const skinned_mesh_camera_only_counts = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_camera_only_counts);

    const skinned_mesh_shadow_only_cursors = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_shadow_only_cursors);

    const skinned_mesh_both_cursors = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_both_cursors);

    const skinned_mesh_camera_only_cursors = try gpa.alloc(
        u32,
        @as(usize, config.skinned_mesh_capacity),
    );
    errdefer gpa.free(skinned_mesh_camera_only_cursors);

    const skinned_instance_visibility = try gpa.alloc(
        InstanceVisibility,
        @as(usize, config.skinned_instance_capacity),
    );
    errdefer gpa.free(skinned_instance_visibility);

    const skinned_model_primitive_material_slots = try gpa.alloc(
        u32,
        @as(usize, config.skinned_model_primitive_capacity),
    );
    errdefer gpa.free(skinned_model_primitive_material_slots);

    depth_image.logSummary("3D depth buffer");
    normal_roughness_image.logSummary("3D G-Buffer normal/roughness");
    albedo_ao_image.logSummary("3D G-Buffer albedo/AO");
    metallic_image.logSummary("3D G-Buffer metallic");
    vertex_buffer.logSummary("3D rigid vertex mega-buffer");
    index_buffer.logSummary("3D rigid index mega-buffer");
    skinned_vertex_buffer.logSummary("3D skinned vertex mega-buffer");
    skinned_index_buffer.logSummary("3D skinned index mega-buffer");
    frame_buffers[0].instance_buffer.logSummary("Per-frame 3D rigid instance SSBO");
    frame_buffers[0].skinned_instance_buffer.logSummary("Per-frame 3D skinned instance SSBO");
    frame_buffers[0].joint_buffer.logSummary("Per-frame 3D joint matrix SSBO");
    frame_buffers[0].material_buffer.logSummary("Per-frame 3D material SSBO");
    frame_buffers[0].indirect_buffer.logSummary("Per-frame 3D rigid indirect buffer");
    frame_buffers[0].skinned_indirect_buffer.logSummary("Per-frame 3D skinned indirect buffer");
    frame_buffers[0].uniform_buffer.logSummary("Per-frame 3D uniform UBO");

    return .{
        .pipeline = pipeline,
        .depth_image = depth_image,
        .normal_roughness_image = normal_roughness_image,
        .albedo_ao_image = albedo_ao_image,
        .metallic_image = metallic_image,
        .material_sampler = material_sampler,
        .white_srgb_slot = white_srgb_slot,
        .white_unorm_slot = white_unorm_slot,
        .flat_normal_slot = flat_normal_slot,
        .brdf_lut = brdf_lut,
        .vertex_buffer = vertex_buffer,
        .index_buffer = index_buffer,
        .skinned_vertex_buffer = skinned_vertex_buffer,
        .skinned_index_buffer = skinned_index_buffer,
        .frame_buffers = frame_buffers,
        .meshes = meshes,
        .mesh_reservations = mesh_reservations,
        .mesh_count = 0,
        .vertex_capacity = config.vertex_capacity,
        .vertex_count = 0,
        .index_capacity = config.index_capacity,
        .index_count = 0,
        .skinned_meshes = skinned_meshes,
        .skinned_mesh_count = 0,
        .skinned_vertex_capacity = config.skinned_vertex_capacity,
        .skinned_vertex_count = 0,
        .skinned_index_capacity = config.skinned_index_capacity,
        .skinned_index_count = 0,
        .models = models,
        .model_primitive_counts = model_primitive_counts,
        .model_count = 0,
        .model_primitives = model_primitives,
        .model_primitive_count = 0,
        .skinned_models = skinned_models,
        .skinned_model_primitive_counts = skinned_model_primitive_counts,
        .skinned_model_count = 0,
        .skinned_model_primitives = skinned_model_primitives,
        .skinned_model_primitive_count = 0,
        .instance_capacity = config.instance_capacity,
        .skinned_instance_capacity = config.skinned_instance_capacity,
        .joint_matrix_capacity = config.joint_matrix_capacity,
        .rest_joint_matrix_capacity = config.rest_joint_matrix_capacity,
        .rest_joint_matrix_count = 0,
        .material_capacity_total = material_capacity_total,
        .command_buffer = .{
            .draws = draw_commands,
            .skinned_draws = skinned_draw_commands,
            .materials = materials,
            .layered_materials = layered_materials,
            .ground_contacts = ground_contacts,
            .joint_matrices = joint_matrices,
            .skin_poses = skin_poses,
            .unshadowed_point_lights = unshadowed_point_lights,
            .shadowed_point_lights = shadowed_point_lights,
        },
        .mesh_shadow_only_counts = mesh_shadow_only_counts,
        .mesh_both_counts = mesh_both_counts,
        .mesh_camera_only_counts = mesh_camera_only_counts,
        .mesh_shadow_only_cursors = mesh_shadow_only_cursors,
        .mesh_both_cursors = mesh_both_cursors,
        .mesh_camera_only_cursors = mesh_camera_only_cursors,
        .instance_visibility = instance_visibility,
        .model_primitive_material_slots = model_primitive_material_slots,
        .skinned_mesh_shadow_only_counts = skinned_mesh_shadow_only_counts,
        .skinned_mesh_both_counts = skinned_mesh_both_counts,
        .skinned_mesh_camera_only_counts = skinned_mesh_camera_only_counts,
        .skinned_mesh_shadow_only_cursors = skinned_mesh_shadow_only_cursors,
        .skinned_mesh_both_cursors = skinned_mesh_both_cursors,
        .skinned_mesh_camera_only_cursors = skinned_mesh_camera_only_cursors,
        .skinned_instance_visibility = skinned_instance_visibility,
        .skinned_model_primitive_material_slots = skinned_model_primitive_material_slots,
    };
}

pub fn deinit(self: *Self, gpa: std.mem.Allocator, device: *const Device) void {
    assert(self.pipeline.static_handle != .null);
    assert(self.pipeline.skinned_handle != .null);
    assert(self.depth_image.image != .null);
    assert(self.normal_roughness_image.image != .null);
    assert(self.albedo_ao_image.image != .null);
    assert(self.metallic_image.image != .null);

    gpa.free(self.skinned_model_primitive_material_slots);
    gpa.free(self.skinned_instance_visibility);
    gpa.free(self.skinned_mesh_camera_only_cursors);
    gpa.free(self.skinned_mesh_both_cursors);
    gpa.free(self.skinned_mesh_shadow_only_cursors);
    gpa.free(self.skinned_mesh_camera_only_counts);
    gpa.free(self.skinned_mesh_both_counts);
    gpa.free(self.skinned_mesh_shadow_only_counts);
    gpa.free(self.model_primitive_material_slots);
    gpa.free(self.instance_visibility);
    gpa.free(self.mesh_camera_only_cursors);
    gpa.free(self.mesh_both_cursors);
    gpa.free(self.mesh_shadow_only_cursors);
    gpa.free(self.mesh_camera_only_counts);
    gpa.free(self.mesh_both_counts);
    gpa.free(self.mesh_shadow_only_counts);
    gpa.free(self.command_buffer.shadowed_point_lights);
    gpa.free(self.command_buffer.unshadowed_point_lights);
    gpa.free(self.command_buffer.skin_poses);
    gpa.free(self.command_buffer.joint_matrices);
    gpa.free(self.command_buffer.ground_contacts);
    gpa.free(self.command_buffer.layered_materials);
    gpa.free(self.command_buffer.materials);
    gpa.free(self.command_buffer.skinned_draws);
    gpa.free(self.command_buffer.draws);
    gpa.free(self.skinned_model_primitives);
    gpa.free(self.skinned_model_primitive_counts);
    gpa.free(self.skinned_models);
    gpa.free(self.model_primitives);
    gpa.free(self.model_primitive_counts);
    gpa.free(self.models);
    gpa.free(self.skinned_meshes);
    gpa.free(self.mesh_reservations);
    gpa.free(self.meshes);

    var frame_index: u32 = frames_in_flight_max;
    while (frame_index > 0) {
        frame_index -= 1;
        self.frame_buffers[@as(usize, frame_index)].deinit(device);
    }

    self.skinned_index_buffer.deinit(device);
    self.skinned_vertex_buffer.deinit(device);
    self.index_buffer.deinit(device);
    self.vertex_buffer.deinit(device);
    self.brdf_lut.deinit(device);
    self.material_sampler.deinit(device);
    self.metallic_image.deinit(device);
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

    var replacement_albedo_ao = try createAlbedoAOImage(device, extent);
    errdefer replacement_albedo_ao.deinit(device);

    const replacement_metallic = try createMetallicImage(device, extent);

    self.metallic_image.deinit(device);
    self.albedo_ao_image.deinit(device);
    self.normal_roughness_image.deinit(device);
    self.depth_image.deinit(device);
    self.depth_image = replacement_depth;
    self.normal_roughness_image = replacement_normal_roughness;
    self.albedo_ao_image = replacement_albedo_ao;
    self.metallic_image = replacement_metallic;

    self.depth_image.logSummary("3D depth buffer");
    self.normal_roughness_image.logSummary("3D G-Buffer normal/roughness");
    self.albedo_ao_image.logSummary("3D G-Buffer albedo/AO");
    self.metallic_image.logSummary("3D G-Buffer metallic");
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
    assert(self.skinned_model_count <= self.skinned_model_primitive_counts.len);
    self.command_buffer.reset(
        width,
        height,
        clear_color,
        view,
        self.model_primitive_counts[0..@as(usize, self.model_count)],
        self.skinned_model_primitive_counts[0..@as(usize, self.skinned_model_count)],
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
    try self.checkMeshAppendCapacity(vertices.len, indices.len);
    try validateMeshIndices(vertices.len, indices);

    const vertex_count: u32 = @intCast(vertices.len);
    const index_count: u32 = @intCast(indices.len);
    try self.uploadMeshRange(device, transfer, vertices, indices, .{
        .vertex_offset = self.vertex_count,
        .first_index = self.index_count,
    });

    const mesh_index = self.mesh_count;
    self.meshes[@as(usize, mesh_index)] = .{
        .first_index = self.index_count,
        .index_count = index_count,
        .vertex_offset = @intCast(self.vertex_count),
        .bounds = computeMeshLocalBounds(vertices),
    };
    self.mesh_reservations[@as(usize, mesh_index)] = .{
        .vertex_count = vertex_count,
        .index_count = index_count,
    };
    self.vertex_count += vertex_count;
    self.index_count += index_count;
    self.mesh_count += 1;

    return @fromBackingInt(mesh_index);
}

/// Replaces the geometry behind `handle` and keeps the handle valid for everything holding it.
/// Built for debug hot reload of level geometry, so it trades speed for simplicity: it waits for
/// the device to go idle so no in-flight frame reads a range being overwritten. Geometry that
/// fits the slot's reservation is written in place; larger geometry is appended and the old range
/// is abandoned, because the mega-buffers never compact. On error the slot keeps its previous
/// range, though an in-place upload that failed after submission may have left it partly written.
pub fn replaceMesh(
    self: *Self,
    device: *const Device,
    transfer: *TransferContext,
    handle: MeshHandle,
    vertices: []const Vertex3D,
    indices: []const u32,
) !void {
    assert(vertices.len > 0);
    assert(indices.len > 0);
    assert(indices.len % 3 == 0);

    const mesh_index: u32 = @backingInt(handle);
    if (mesh_index >= self.mesh_count) return error.InvalidMeshHandle;
    try validateMeshIndices(vertices.len, indices);

    const slot = @as(usize, mesh_index);
    const range = self.meshes[slot];
    const reservation = self.mesh_reservations[slot];
    assert(range.index_count <= reservation.index_count);
    assert(range.vertex_offset >= 0);

    const fits_in_place = vertices.len <= reservation.vertex_count and
        indices.len <= reservation.index_count;
    if (!fits_in_place) try self.checkMeshAppendCapacity(vertices.len, indices.len);

    try device.vk_device.deviceWaitIdle(device.logical_device);

    const vertex_count: u32 = @intCast(vertices.len);
    const index_count: u32 = @intCast(indices.len);
    if (fits_in_place) {
        try self.uploadMeshRange(device, transfer, vertices, indices, .{
            .vertex_offset = @intCast(range.vertex_offset),
            .first_index = range.first_index,
        });
        self.meshes[slot] = .{
            .first_index = range.first_index,
            .index_count = index_count,
            .vertex_offset = range.vertex_offset,
            .bounds = computeMeshLocalBounds(vertices),
        };
    } else {
        try self.uploadMeshRange(device, transfer, vertices, indices, .{
            .vertex_offset = self.vertex_count,
            .first_index = self.index_count,
        });
        self.meshes[slot] = .{
            .first_index = self.index_count,
            .index_count = index_count,
            .vertex_offset = @intCast(self.vertex_count),
            .bounds = computeMeshLocalBounds(vertices),
        };
        self.mesh_reservations[slot] = .{
            .vertex_count = vertex_count,
            .index_count = index_count,
        };
        self.vertex_count += vertex_count;
        self.index_count += index_count;
    }
    assert(self.meshes[slot].index_count <= self.mesh_reservations[slot].index_count);
}

fn checkMeshAppendCapacity(self: *const Self, vertex_count: usize, index_count: usize) !void {
    assert(self.vertex_count <= self.vertex_capacity);
    assert(self.index_count <= self.index_capacity);
    if (vertex_count > self.vertex_capacity - self.vertex_count) {
        return error.VertexBufferCapacityExceeded;
    }
    if (index_count > self.index_capacity - self.index_count) {
        return error.IndexBufferCapacityExceeded;
    }
}

fn validateMeshIndices(vertex_count: usize, indices: []const u32) !void {
    assert(vertex_count > 0);
    assert(vertex_count <= std.math.maxInt(u32));
    for (indices) |index| {
        if (index >= vertex_count) return error.MeshIndexOutOfBounds;
    }
}

const MeshUploadTarget = struct {
    vertex_offset: u32,
    first_index: u32,
};

/// Copies `vertices` and `indices` into the static mega-buffers at `target` through one staged
/// transfer and waits for it; the caller owns the mesh table and reservation bookkeeping.
fn uploadMeshRange(
    self: *Self,
    device: *const Device,
    transfer: *TransferContext,
    vertices: []const Vertex3D,
    indices: []const u32,
    target: MeshUploadTarget,
) !void {
    assert(target.vertex_offset + vertices.len <= self.vertex_capacity);
    assert(target.first_index + indices.len <= self.index_capacity);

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
        @as(vk.DeviceSize, target.vertex_offset) * @sizeOf(Vertex3D);
    const target_index_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, target.first_index) * @sizeOf(u32);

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
}

/// Uploads skinned mesh geometry incrementally into the preallocated `DEVICE_LOCAL` skinned
/// mega-buffers via a single staged transfer submission.
pub fn createSkinnedMesh(
    self: *Self,
    device: *const Device,
    transfer: *TransferContext,
    vertices: []const SkinnedVertex3D,
    indices: []const u32,
    joint_count: u32,
) !SkinnedMeshHandle {
    assert(vertices.len > 0);
    assert(indices.len > 0);
    assert(indices.len % 3 == 0);
    assert(joint_count > 0);
    assert(joint_count <= skin_joint_count_max);

    try validateSkinnedVertices(vertices, joint_count);

    const bind_aabb = computeSkinnedBindAABB(vertices);
    const padded_bounds = padBoundsForSkinning(bind_aabb, 1.25);
    return self.uploadSkinnedMesh(
        device,
        transfer,
        vertices,
        indices,
        joint_count,
        0,
        padded_bounds,
    );
}

fn validateSkinnedVertices(
    vertices: []const SkinnedVertex3D,
    joint_count: u32,
) error{ SkinJointIndexOutOfRange, InvalidSkinWeights }!void {
    assert(vertices.len > 0);
    assert(joint_count > 0);
    assert(joint_count <= skin_joint_count_max);

    for (vertices) |vertex| {
        for (vertex.position) |component| assert(std.math.isFinite(component));
        for (vertex.normal) |component| assert(std.math.isFinite(component));
        for (vertex.uv) |component| assert(std.math.isFinite(component));
        for (vertex.tangent) |component| assert(std.math.isFinite(component));

        var weight_sum: u32 = 0;
        for (vertex.joints, vertex.weights) |joint_index, weight| {
            // Shaders load all 4 `joint_matrices[base + joint]` lanes unconditionally before
            // multiplying by weight, so even zero-weight lanes must index `[0, joint_count)` to
            // prevent OOB SSBO reads and `0 * NaN` corruption.
            if (joint_index >= joint_count) {
                return error.SkinJointIndexOutOfRange;
            }
            weight_sum += weight;
        }
        if (weight_sum != std.math.maxInt(u16)) {
            return error.InvalidSkinWeights;
        }
    }
}

fn uploadSkinnedMesh(
    self: *Self,
    device: *const Device,
    transfer: *TransferContext,
    vertices: []const SkinnedVertex3D,
    indices: []const u32,
    joint_count: u32,
    rest_skin_offset: u32,
    bounds: LocalBounds,
) !SkinnedMeshHandle {
    assert(vertices.len > 0);
    assert(indices.len > 0);
    assert(indices.len % 3 == 0);
    assert(joint_count > 0);
    assert(joint_count <= skin_joint_count_max);
    const rest_base: u32 = skin_joint_count_max + self.joint_matrix_capacity;
    const joint_buffer_capacity: u32 = rest_base + self.rest_joint_matrix_capacity;
    assert(
        rest_skin_offset == 0 or
            (rest_skin_offset >= rest_base and
                rest_skin_offset + joint_count <= joint_buffer_capacity),
    );
    assert(self.skinned_vertex_count <= self.skinned_vertex_capacity);
    assert(self.skinned_index_count <= self.skinned_index_capacity);
    // Pair consumer-side check with `validateSkinnedVertices` / `packSkinnedWeights` so bad joint
    // indices or unnormalized weights can never reach GPU vertex buffers in safety-checked builds.
    if (std.debug.runtime_safety) {
        for (vertices) |vertex| {
            var weight_sum: u32 = 0;
            for (vertex.joints, vertex.weights) |joint_index, weight| {
                assert(joint_index < joint_count);
                weight_sum += weight;
            }
            assert(weight_sum == std.math.maxInt(u16));
        }
    }

    if (self.skinned_mesh_count >= self.skinned_meshes.len) return error.SkinnedMeshTableFull;
    if (vertices.len > self.skinned_vertex_capacity - self.skinned_vertex_count) {
        return error.SkinnedVertexBufferCapacityExceeded;
    }
    if (indices.len > self.skinned_index_capacity - self.skinned_index_count) {
        return error.SkinnedIndexBufferCapacityExceeded;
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
        @as(vk.DeviceSize, self.skinned_vertex_count) * @sizeOf(SkinnedVertex3D);
    const target_index_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, self.skinned_index_count) * @sizeOf(u32);

    const command_buffer = try transfer.begin(device);
    errdefer transfer.cancel();

    self.skinned_vertex_buffer.recordCopyFrom(device, command_buffer, &staging, .{
        .source_offset_bytes = 0,
        .target_offset_bytes = target_vertex_offset_bytes,
        .size_bytes = vertex_size_bytes,
    });
    self.skinned_index_buffer.recordCopyFrom(device, command_buffer, &staging, .{
        .source_offset_bytes = staging_index_offset,
        .target_offset_bytes = target_index_offset_bytes,
        .size_bytes = index_size_bytes,
    });

    const buffer_barriers = [_]vk.BufferMemoryBarrier2{
        .{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .vertex_attribute_input = true },
            .dst_access_mask = .{ .vertex_attribute_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = self.skinned_vertex_buffer.handle,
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
            .buffer = self.skinned_index_buffer.handle,
            .offset = target_index_offset_bytes,
            .size = index_size_bytes,
        },
    };
    device.vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .buffer_memory_barrier_count = buffer_barriers.len,
        .p_buffer_memory_barriers = &buffer_barriers,
    });

    try transfer.submitAndWait(device);

    const mesh_index = self.skinned_mesh_count;
    self.skinned_meshes[@as(usize, mesh_index)] = .{
        .first_index = self.skinned_index_count,
        .index_count = index_count,
        .vertex_offset = @intCast(self.skinned_vertex_count),
        .required_joint_count = @intCast(joint_count),
        .rest_skin_offset = rest_skin_offset,
        .bounds = bounds,
    };
    self.skinned_vertex_count += vertex_count;
    self.skinned_index_count += index_count;
    self.skinned_mesh_count += 1;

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

    const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);

    var glb_arena = std.heap.ArenaAllocator.init(gpa);
    defer glb_arena.deinit();

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load GLB {s}: {s}", .{ file_path, message });
    };

    const document = try glb.fromFile(file, io, glb_arena.allocator(), &diagnostic, .default);
    return self.loadGLBDocument(
        gpa,
        device,
        transfer,
        textures,
        &document,
        file_path,
        options,
    );
}

/// Uploads rigid primitives from an already-parsed `glb.Document`. Skips skinned nodes and fails
/// loudly with `error.SkinnedGLBRequiresSkinnedLoader` if a document contains only skinned meshes.
pub fn loadGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    document: *const glb.Document,
    label: []const u8,
    options: GLBLoadOptions,
) !ModelHandle {
    assert(label.len > 0);
    if (self.model_count >= self.models.len) return error.ModelTableFull;

    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    var png_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_arena.deinit();

    const scratch = scratch_arena.allocator();
    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load GLB {s}: {s}", .{ label, message });
    };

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
    var skipped_skinned_nodes: u32 = 0;

    var walker = document.sceneWalker(null);
    while (try walker.next(&diagnostic)) |visited| {
        const node = document.nodes[@as(usize, visited.node_index)];
        const mesh_index = node.mesh orelse continue;
        if (node.skin != null) {
            skipped_skinned_nodes += 1;
            std.log.warn(
                "Skipping skinned node {d} in rigid GLB load {s}",
                .{ visited.node_index, label },
            );
            continue;
        }
        const mesh = document.meshes[@as(usize, mesh_index)];

        for (mesh.primitives) |primitive| {
            if (primitive.mode != .triangles) {
                std.log.warn(
                    "Skipping non-triangle primitive ({t}) in {s}",
                    .{ primitive.mode, label },
                );
                continue;
            }
            if (self.model_primitive_count >= self.model_primitives.len) {
                return error.ModelPrimitiveTableFull;
            }

            const attributes = primitive.attributes;
            // Normal maps are baked against the exporter's MikkTSpace tangents; tangents
            // rebuilt here would not match them, so require the exported TANGENT attribute.
            if (attributes.tangent == null and primitiveHasNormalMap(document, primitive)) {
                std.log.err(
                    "GLB {s}: primitive uses a normalTexture but has no TANGENT attribute; " ++
                        "re-export with tangents enabled",
                    .{label},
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

            const indices = try loadGLBPrimitiveIndices(
                document,
                scratch,
                primitive,
                vertex_count,
                &diagnostic,
            );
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

            const material = try buildGLBPrimitiveMaterial(
                document,
                primitive,
                warned_materials,
                &texture_cache,
                &texture_cache_count,
                gpa,
                &png_arena,
                device,
                transfer,
                textures,
                label,
            );

            self.model_primitives[@as(usize, self.model_primitive_count)] = .{
                .mesh = mesh_handle,
                .material = material,
            };
            self.model_primitive_count += 1;
        }
    }

    const primitive_count = self.model_primitive_count - saved_primitive_count;
    if (primitive_count == 0) {
        if (skipped_skinned_nodes > 0) return error.SkinnedGLBRequiresSkinnedLoader;
        return error.EmptyGLBModel;
    }

    const model_index = self.model_count;
    self.models[@as(usize, model_index)] = .{
        .first_primitive = saved_primitive_count,
        .bounds = baked_bounds,
    };
    self.model_primitive_counts[@as(usize, model_index)] = primitive_count;
    self.model_count += 1;

    std.log.info(
        "Loaded rigid GLB {s}: {d} primitive(s), {d} vertices, {d} indices, {d} texture(s), " ++
            "extent=({d:.3}, {d:.3}, {d:.3})",
        .{
            label,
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

pub fn loadSkinnedGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    file_path: []const u8,
    options: SkinnedGLBLoadOptions,
) !SkinnedModelHandle {
    assert(file_path.len > 0);

    const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);

    var glb_arena = std.heap.ArenaAllocator.init(gpa);
    defer glb_arena.deinit();

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load skinned GLB {s}: {s}", .{ file_path, message });
    };

    const document = try glb.fromFile(file, io, glb_arena.allocator(), &diagnostic, .default);
    return self.loadSkinnedGLBDocument(
        gpa,
        device,
        transfer,
        textures,
        &document,
        file_path,
        options,
    );
}

/// Uploads skinned primitives bound to `options.skin_index` from an already-parsed `glb.Document`.
/// Preserves raw bind-pose vertices (ignoring the mesh node's transform per glTF 2.0) and pads
/// rest-pose skinned bounds conservatively for camera and shadow OBB frustum culling.
pub fn loadSkinnedGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    document: *const glb.Document,
    label: []const u8,
    options: SkinnedGLBLoadOptions,
) !SkinnedModelHandle {
    assert(label.len > 0);
    if (self.skinned_model_count >= self.skinned_models.len) return error.SkinnedModelTableFull;
    if (!std.math.isFinite(options.bounds_padding_factor) or options.bounds_padding_factor < 1.0) {
        return error.InvalidSkinnedGLBOptions;
    }
    if (options.skin_index >= document.skins.len) return error.SkinIndexOutOfRange;

    const skin = document.skins[@as(usize, options.skin_index)];
    if (skin.joints.len == 0) return error.EmptySkinnedGLBModel;
    if (skin.joints.len > skin_joint_count_max) return error.SkinnedJointCountExceeded;
    const joint_count: u32 = @intCast(skin.joints.len);
    if (joint_count > self.rest_joint_matrix_capacity - self.rest_joint_matrix_count) {
        return error.SkinnedRestJointCapacityExceeded;
    }
    const rest_base: u32 = skin_joint_count_max + self.joint_matrix_capacity;
    const rest_skin_offset: u32 = rest_base + self.rest_joint_matrix_count;

    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    var png_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_arena.deinit();

    const scratch = scratch_arena.allocator();
    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load skinned GLB {s}: {s}", .{ label, message });
    };

    const rest_skin_matrices: []const Mat4 = if (options.rest_skin_matrices) |provided| blk: {
        if (provided.len != skin.joints.len) return error.RestSkinMatrixCountMismatch;
        break :blk provided;
    } else try computeGLBRestSkinMatrices(document, skin, scratch, &diagnostic);
    assert(rest_skin_matrices.len == joint_count);
    for (rest_skin_matrices) |matrix| {
        for (matrix.columns) |column| {
            for (column) |entry| {
                if (!std.math.isFinite(entry)) return error.NonFiniteRestSkinMatrix;
            }
        }
    }

    const saved_vertex_count = self.skinned_vertex_count;
    const saved_index_count = self.skinned_index_count;
    const saved_mesh_count = self.skinned_mesh_count;
    const saved_texture_count = textures.count;
    const saved_primitive_count = self.skinned_model_primitive_count;
    errdefer {
        textures.rollbackToCount(device, saved_texture_count);
        self.skinned_model_primitive_count = saved_primitive_count;
        self.skinned_mesh_count = saved_mesh_count;
        self.skinned_index_count = saved_index_count;
        self.skinned_vertex_count = saved_vertex_count;
    }

    const warned_materials = try scratch.alloc(bool, document.materials.len);
    @memset(warned_materials, false);

    var texture_cache: [glb_texture_dedup_max]GLBTextureKey = undefined;
    var texture_cache_count: u32 = 0;

    var total_vertices: u32 = 0;
    var total_indices: u32 = 0;
    var has_model_bounds = false;
    var model_rest_bounds: AABB3 = undefined;

    var walker = document.sceneWalker(null);
    while (try walker.next(&diagnostic)) |visited| {
        const node = document.nodes[@as(usize, visited.node_index)];
        const mesh_index = node.mesh orelse continue;
        const node_skin_index = node.skin orelse {
            std.log.warn(
                "Skipping unskinned rigid node {d} in skinned GLB {s}",
                .{ visited.node_index, label },
            );
            continue;
        };
        if (node_skin_index != options.skin_index) {
            std.log.warn(
                "Skipping node {d} bound to skin {d} (requested skin {d}) in {s}",
                .{ visited.node_index, node_skin_index, options.skin_index, label },
            );
            continue;
        }
        const mesh = document.meshes[@as(usize, mesh_index)];

        for (mesh.primitives) |primitive| {
            if (primitive.mode != .triangles) {
                std.log.warn(
                    "Skipping non-triangle primitive ({t}) in {s}",
                    .{ primitive.mode, label },
                );
                continue;
            }
            if (self.skinned_model_primitive_count >= self.skinned_model_primitives.len) {
                return error.SkinnedModelPrimitiveTableFull;
            }

            const attributes = primitive.attributes;
            const joints_accessor = attributes.joints_0 orelse {
                return error.SkinnedGLBMissingJointAttributes;
            };
            const weights_accessor = attributes.weights_0 orelse {
                return error.SkinnedGLBMissingJointAttributes;
            };
            if (attributes.tangent == null and primitiveHasNormalMap(document, primitive)) {
                std.log.err(
                    "GLB {s}: primitive uses a normalTexture but has no TANGENT attribute; " ++
                        "re-export with tangents enabled",
                    .{label},
                );
                return error.GLBNormalMapMissingTangents;
            }

            const vertex_count = document.accessors[@as(usize, attributes.position)].count;
            const vertices = try scratch.alloc(SkinnedVertex3D, @as(usize, vertex_count));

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
            const fast_joints_u16 = document.accessorSlice(joints_accessor, [4]u16);
            const fast_weights_f32 = document.accessorSlice(weights_accessor, [4]f32);

            for (0..vertex_count) |vertex_index_usize| {
                const vertex_index: u32 = @intCast(vertex_index_usize);
                const position = if (fast_positions) |slice|
                    slice[vertex_index_usize]
                else
                    try document.readElement(
                        attributes.position,
                        [3]f32,
                        vertex_index,
                        &diagnostic,
                    );
                for (position) |component| {
                    if (!std.math.isFinite(component)) return error.NonFiniteGLBVertex;
                }

                const normal = if (fast_normals) |slice|
                    normalizeRawNormal(slice[vertex_index_usize])
                else if (attributes.normal) |normal_index|
                    normalizeRawNormal(try document.readElement(
                        normal_index,
                        [3]f32,
                        vertex_index,
                        &diagnostic,
                    ))
                else
                    [3]f32{ 0.0, 0.0, 0.0 };

                const texcoord = if (fast_texcoords) |slice|
                    slice[vertex_index_usize]
                else if (attributes.texcoord_0) |uv_index|
                    try document.readElement(uv_index, [2]f32, vertex_index, &diagnostic)
                else
                    [2]f32{ 0.0, 0.0 };

                const tangent = if (fast_tangents) |slice|
                    orthogonalizeRawTangent(normal, slice[vertex_index_usize])
                else if (attributes.tangent) |tangent_index|
                    orthogonalizeRawTangent(
                        normal,
                        try document.readElement(
                            tangent_index,
                            [4]f32,
                            vertex_index,
                            &diagnostic,
                        ),
                    )
                else
                    [4]f32{ 0.0, 0.0, 0.0, 1.0 };

                const raw_joints = if (fast_joints_u16) |slice|
                    slice[vertex_index_usize]
                else
                    try document.readElement(joints_accessor, [4]u16, vertex_index, &diagnostic);
                const raw_weights = if (fast_weights_f32) |slice|
                    slice[vertex_index_usize]
                else
                    try document.readElement(weights_accessor, [4]f32, vertex_index, &diagnostic);
                const packed_skin = try packSkinnedWeights(raw_joints, raw_weights, joint_count);

                vertices[vertex_index_usize] = .{
                    .position = position,
                    .normal = normal,
                    .uv = texcoord,
                    .tangent = tangent,
                    .joints = packed_skin.joints,
                    .weights = packed_skin.weights,
                };
            }

            const indices = try loadGLBPrimitiveIndices(
                document,
                scratch,
                primitive,
                vertex_count,
                &diagnostic,
            );
            if (attributes.normal == null) {
                synthesizeSmoothNormalsSkinned(vertices, indices);
            }

            const primitive_rest_aabb = computeSkinnedRestAABB(vertices, rest_skin_matrices);
            if (!has_model_bounds) {
                model_rest_bounds = primitive_rest_aabb;
                has_model_bounds = true;
            } else {
                model_rest_bounds.expandPoint(primitive_rest_aabb.min);
                model_rest_bounds.expandPoint(primitive_rest_aabb.max);
            }

            const padded_bounds = padBoundsForSkinning(
                primitive_rest_aabb,
                options.bounds_padding_factor,
            );
            const mesh_handle = try self.uploadSkinnedMesh(
                device,
                transfer,
                vertices,
                indices,
                joint_count,
                rest_skin_offset,
                padded_bounds,
            );
            total_vertices += vertex_count;
            total_indices += @intCast(indices.len);

            const material = try buildGLBPrimitiveMaterial(
                document,
                primitive,
                warned_materials,
                &texture_cache,
                &texture_cache_count,
                gpa,
                &png_arena,
                device,
                transfer,
                textures,
                label,
            );

            self.skinned_model_primitives[@as(usize, self.skinned_model_primitive_count)] = .{
                .mesh = mesh_handle,
                .material = material,
            };
            self.skinned_model_primitive_count += 1;
        }
    }

    const primitive_count = self.skinned_model_primitive_count - saved_primitive_count;
    if (primitive_count == 0) return error.EmptySkinnedGLBModel;
    assert(has_model_bounds);

    // Commit this model's static rest-pose palette into every frame-in-flight `joint_buffer` tail
    // only after all fallible primitive uploads succeed, so `.bind_pose` and release fallbacks
    // render in the exact same space as `computeSkinnedRestAABB` with zero per-frame copy cost.
    const joint_buffer_capacity: u32 = rest_base + self.rest_joint_matrix_capacity;
    assert(rest_skin_offset + joint_count <= joint_buffer_capacity);
    for (&self.frame_buffers) |*frame| {
        const frame_joints = frame.joint_buffer.mappedSlice(Mat4, joint_buffer_capacity);
        @memcpy(
            frame_joints[@as(usize, rest_skin_offset)..][0..rest_skin_matrices.len],
            rest_skin_matrices,
        );
    }
    self.rest_joint_matrix_count += joint_count;

    const model_index = self.skinned_model_count;
    self.skinned_models[@as(usize, model_index)] = .{
        .first_primitive = saved_primitive_count,
        .joint_count = @intCast(joint_count),
        .bounds = model_rest_bounds,
    };
    self.skinned_model_primitive_counts[@as(usize, model_index)] = primitive_count;
    self.skinned_model_count += 1;

    const rest_extent = model_rest_bounds.extent();
    std.log.info(
        "Loaded skinned GLB {s}: skin={d} ({d} joints), {d} primitive(s), {d} vertices, " ++
            "{d} indices, {d} texture(s), rest_extent=({d:.3}, {d:.3}, {d:.3})",
        .{
            label,
            options.skin_index,
            joint_count,
            primitive_count,
            total_vertices,
            total_indices,
            textures.count - saved_texture_count,
            rest_extent.x,
            rest_extent.y,
            rest_extent.z,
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

pub fn skinnedModelBounds(self: *const Self, model: SkinnedModelHandle) AABB3 {
    const model_index: u32 = @backingInt(model);
    assert(model_index < self.skinned_model_count);
    return self.skinned_models[@as(usize, model_index)].bounds;
}

/// True if any of `draws` may touch the sphere, going by the same bounds as frustum culling.
pub fn skinnedDrawsReachSphere(
    self: *const Self,
    draws: []const Renderer.SkinnedDrawCommand3D,
    sphere_center: Vec3,
    sphere_radius: f32,
) bool {
    assert(std.math.isFinite(sphere_radius));
    assert(sphere_radius > 0.0);
    for (draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                const bounds = self.skinned_meshes[@as(usize, @backingInt(entry.mesh))].bounds;
                if (boundsReachSphere(entry.transform, bounds, sphere_center, sphere_radius)) {
                    return true;
                }
            },
            .model => |entry| {
                const model_index: usize = @backingInt(entry.model);
                const primitive_start: usize = self.skinned_models[model_index].first_primitive;
                const primitive_count: usize = self.skinned_model_primitive_counts[model_index];
                const primitives =
                    self.skinned_model_primitives[primitive_start..][0..primitive_count];
                for (primitives) |primitive| {
                    const mesh_index: usize = @backingInt(primitive.mesh);
                    const bounds = self.skinned_meshes[mesh_index].bounds;
                    if (boundsReachSphere(entry.transform, bounds, sphere_center, sphere_radius)) {
                        return true;
                    }
                }
            },
        }
    }
    return false;
}

fn boundsReachSphere(
    transform: Transform,
    bounds: LocalBounds,
    sphere_center: Vec3,
    sphere_radius: f32,
) bool {
    const basis = ScaledBasis.fromTransform(transform);
    const world_center = transform.position
        .add(basis.axis_x.scale(bounds.center.x))
        .add(basis.axis_y.scale(bounds.center.y))
        .add(basis.axis_z.scale(bounds.center.z));
    const scale_max = @max(
        @abs(transform.scale.x),
        @abs(transform.scale.y),
        @abs(transform.scale.z),
    );
    const half_extent_max = @max(
        bounds.half_extents.x,
        bounds.half_extents.y,
        bounds.half_extents.z,
    );
    // Skinned bounds are cubes around a sphere that already allows for animation, so the largest
    // half extent is that sphere's radius.
    const reach = sphere_radius + half_extent_max * scale_max;
    return world_center.sub(sphere_center).lengthSquared() <= reach * reach;
}

pub fn skinnedModelPrimitiveCount(self: *const Self, model: SkinnedModelHandle) u32 {
    const model_index: u32 = @backingInt(model);
    assert(model_index < self.skinned_model_count);
    const primitive_count = self.skinned_model_primitive_counts[@as(usize, model_index)];
    assert(primitive_count > 0);
    return primitive_count;
}

pub fn skinnedModelJointCount(self: *const Self, model: SkinnedModelHandle) u32 {
    const model_index: u32 = @backingInt(model);
    assert(model_index < self.skinned_model_count);
    return self.skinned_models[@as(usize, model_index)].joint_count;
}

/// The map for flames from above and from below, and the player light's map.
pub const character_target_count_max: u32 = 3;

/// Uploads per-frame uniforms & batched instances into `frame_index`'s host buffers, runs the
/// directional depth-only shadow pass via `shadow_map`, draws the characters into each of
/// `character_targets`, and records the 3D MRT HDR Dynamic Rendering pass
/// (`load_op = .clear`, `store_op = .store` on HDR color, G-Buffer targets, and depth). Leaves
/// `color_image` in `.color_attachment_optimal`, `depth_image` in
/// `.depth_stencil_attachment_optimal`, and transitions `normal_roughness_image`,
/// `albedo_ao_image`, and `metallic_image` to `.shader_read_only_optimal` for
/// `gbuffer_read_stage`.
pub fn recordMeshPass(
    self: *Self,
    device: *const Device,
    textures: *const TextureTable,
    shadow_map: *const ShadowMap,
    character_targets: []const ShadowMap.DepthTarget,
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
    gi_diffuse_enabled: bool,
    gi_specular_enabled: bool,
    commands: *const CommandBuffer3D,
    timestamps: *GPUTimestamps,
) DrawStats3D {
    assert(color_image != .null);
    assert(color_view != .null);
    assert(color_prior_read_stage.toInt() != 0);
    assert(gbuffer_read_stage.toInt() != 0);
    assert(depth_prior_read_stage.toInt() != 0);
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(frame_index < frames_in_flight_max);
    assert(character_targets.len <= character_target_count_max);
    assert(self.depth_image.width == extent.width);
    assert(self.depth_image.height == extent.height);
    assert(self.normal_roughness_image.width == extent.width);
    assert(self.normal_roughness_image.height == extent.height);
    assert(self.albedo_ao_image.width == extent.width);
    assert(self.albedo_ao_image.height == extent.height);
    assert(self.metallic_image.width == extent.width);
    assert(self.metallic_image.height == extent.height);
    if (gi_specular_enabled) assert(gi_diffuse_enabled);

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
        ShadowMap.computeLightFrustum(view, lighting.to_light, effective_shadow)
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
        .gi_enabled = @as(u32, @intFromBool(gi_diffuse_enabled)) |
            (@as(u32, @intFromBool(gi_specular_enabled)) << 1),
    };

    const frame_instances = frame.instance_buffer.mappedSlice(GPUInstance, self.instance_capacity);
    const frame_skinned_instances = frame.skinned_instance_buffer.mappedSlice(
        GPUSkinnedInstance,
        self.skinned_instance_capacity,
    );
    const frame_materials = frame.material_buffer.mappedSlice(
        GPUMaterial,
        self.material_capacity_total,
    );
    const static_batch_capacity = self.meshes.len * static_batches_per_mesh;
    const all_indirect_commands = frame.indirect_buffer.mappedSlice(
        vk.DrawIndexedIndirectCommand,
        @intCast(static_batch_capacity * 2),
    );
    const main_indirect_storage = all_indirect_commands[0..static_batch_capacity];
    const shadow_indirect_storage = all_indirect_commands[static_batch_capacity..];
    const shadow_indirect_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, static_batch_capacity) * @sizeOf(vk.DrawIndexedIndirectCommand);

    const skinned_mesh_capacity: u32 = @intCast(self.skinned_meshes.len);
    const all_skinned_indirect_commands = frame.skinned_indirect_buffer.mappedSlice(
        vk.DrawIndexedIndirectCommand,
        skinned_mesh_capacity * 2,
    );
    const skinned_main_indirect_storage =
        all_skinned_indirect_commands[0..self.skinned_meshes.len];
    const skinned_shadow_indirect_storage =
        all_skinned_indirect_commands[self.skinned_meshes.len .. self.skinned_meshes.len * 2];
    const skinned_shadow_indirect_offset_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, self.skinned_meshes.len) * @sizeOf(vk.DrawIndexedIndirectCommand);

    const active_joint_matrices = commands.jointMatrixSlice();
    assert(active_joint_matrices.len <= self.joint_matrix_capacity);
    if (active_joint_matrices.len > 0) {
        const dynamic_joint_end: u32 = skin_joint_count_max + self.joint_matrix_capacity;
        const frame_joints = frame.joint_buffer.mappedSlice(Mat4, dynamic_joint_end);
        @memcpy(
            frame_joints[@as(usize, skin_joint_count_max)..][0..active_joint_matrices.len],
            active_joint_matrices,
        );
    }

    const user_materials = commands.materialSlice();
    const camera_frustum = Frustum.fromViewProjection(view.view_projection, true);
    // Skip the near plane of shadow views when depth clamping is active so tall casters closer to
    // the sun than `caster_depth_padding_meters` keep casting shadows into the box.
    const has_shadow_near_plane = !device.selected_device.supports_depth_clamp;
    // The sun's view comes first, because static meshes take part in no other.
    var shadow_frustum_buffer: [1 + character_target_count_max]Frustum = undefined;
    var shadow_frustums: std.ArrayList(Frustum) = .initBuffer(&shadow_frustum_buffer);
    if (effective_shadow.enabled) shadow_frustums.appendAssumeCapacity(
        .fromViewProjection(light_frustum.view_projection, has_shadow_near_plane),
    );
    const static_shadow_frustums = shadow_frustums.items;
    // Every pass draws all characters that any of them sees. That costs a few vertices, and saves
    // more lists of draws.
    for (character_targets) |target| shadow_frustums.appendAssumeCapacity(
        .fromViewProjection(target.view_projection, has_shadow_near_plane),
    );
    const static_batch_count = @as(usize, self.mesh_count) * static_batches_per_mesh;
    const batch_result = buildIndirectBatches(
        .{
            .meshes = self.meshes[0..@as(usize, self.mesh_count)],
            .models = self.models[0..@as(usize, self.model_count)],
            .model_primitive_counts = self.model_primitive_counts[0..@as(usize, self.model_count)],
            .model_primitives = self.model_primitives[0..@as(usize, self.model_primitive_count)],
            .user_materials = user_materials,
            .draws = commands.drawSlice(),
            .camera_frustum = camera_frustum,
            .shadow_frustums = static_shadow_frustums,
        },
        .{
            .mesh_shadow_only_counts = self.mesh_shadow_only_counts[0..static_batch_count],
            .mesh_both_counts = self.mesh_both_counts[0..static_batch_count],
            .mesh_camera_only_counts = self.mesh_camera_only_counts[0..static_batch_count],
            .mesh_shadow_only_cursors = self.mesh_shadow_only_cursors[0..static_batch_count],
            .mesh_both_cursors = self.mesh_both_cursors[0..static_batch_count],
            .mesh_camera_only_cursors = self.mesh_camera_only_cursors[0..static_batch_count],
            .instance_visibility = self.instance_visibility,
            .model_primitive_material_slots = self.model_primitive_material_slots[0..@as(
                usize,
                self.model_primitive_count,
            )],
        },
        .{
            .frame_instances = frame_instances,
            .main_commands = main_indirect_storage,
            .shadow_commands = shadow_indirect_storage,
        },
    );
    assert(batch_result.emitted_instance_count <= commands.instance_count);
    assert(batch_result.camera_instance_count <= batch_result.emitted_instance_count);
    assert(batch_result.main_command_count <= static_batch_count);
    assert(batch_result.shadow_command_count <= static_batch_count);

    const skinned_batch_result = buildSkinnedIndirectBatches(
        .{
            .meshes = self.skinned_meshes[0..@as(usize, self.skinned_mesh_count)],
            .models = self.skinned_models[0..@as(usize, self.skinned_model_count)],
            .model_primitive_counts = self.skinned_model_primitive_counts[0..@as(
                usize,
                self.skinned_model_count,
            )],
            .model_primitives = self.skinned_model_primitives[0..@as(
                usize,
                self.skinned_model_primitive_count,
            )],
            .user_materials = user_materials,
            .skin_poses = commands.skinPoseSlice(),
            .draws = commands.skinnedDrawSlice(),
            .initial_material_slot = batch_result.gpu_material_count,
            .camera_frustum = camera_frustum,
            .shadow_frustums = shadow_frustums.items,
        },
        .{
            .mesh_shadow_only_counts = self.skinned_mesh_shadow_only_counts[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .mesh_both_counts = self.skinned_mesh_both_counts[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .mesh_camera_only_counts = self.skinned_mesh_camera_only_counts[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .mesh_shadow_only_cursors = self.skinned_mesh_shadow_only_cursors[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .mesh_both_cursors = self.skinned_mesh_both_cursors[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .mesh_camera_only_cursors = self.skinned_mesh_camera_only_cursors[0..@as(
                usize,
                self.skinned_mesh_count,
            )],
            .instance_visibility = self.skinned_instance_visibility,
            .model_primitive_material_slots = self.skinned_model_primitive_material_slots[0..@as(
                usize,
                self.skinned_model_primitive_count,
            )],
        },
        .{
            .frame_instances = frame_skinned_instances,
            .main_commands = skinned_main_indirect_storage,
            .shadow_commands = skinned_shadow_indirect_storage,
        },
    );
    assert(skinned_batch_result.emitted_instance_count <= commands.skinned_instance_count);
    assert(
        skinned_batch_result.camera_instance_count <= skinned_batch_result.emitted_instance_count,
    );
    assert(skinned_batch_result.main_command_count <= self.skinned_mesh_count);
    assert(skinned_batch_result.shadow_command_count <= self.skinned_mesh_count);
    assert(skinned_batch_result.gpu_material_count <= self.material_capacity_total);

    for (user_materials, 0..) |material, material_usize| {
        frame_materials[material_usize] = self.packGPUMaterial(textures, material);
    }
    const layered_materials = commands.layeredMaterialSlice();
    const frame_layered_materials = frame.layered_material_buffer.mappedSlice(
        GPULayeredMaterial,
        @intCast(commands.layered_materials.len),
    );
    for (
        layered_materials,
        frame_layered_materials[0..layered_materials.len],
    ) |layered_material, *gpu_layered_material| {
        gpu_layered_material.* = self.packGPULayeredMaterial(
            textures,
            layered_material,
            @intCast(user_materials.len),
        );
    }
    const ground_contacts = commands.groundContactSlice();
    const frame_ground_contacts = frame.ground_contact_buffer.mappedSlice(
        GPUGroundContact,
        @intCast(commands.ground_contacts.len),
    );
    for (
        ground_contacts,
        frame_ground_contacts[0..ground_contacts.len],
    ) |contact, *gpu_contact| {
        gpu_contact.* = packGPUGroundContact(contact, layered_materials);
    }
    for (self.model_primitives[0..@as(usize, self.model_primitive_count)], 0..) |primitive, index| {
        const gpu_slot = self.model_primitive_material_slots[index];
        if (gpu_slot == unassigned_material_slot) continue;
        assert(gpu_slot >= user_materials.len);
        assert(gpu_slot < batch_result.gpu_material_count);
        frame_materials[@as(usize, gpu_slot)] = self.packGPUMaterial(textures, primitive.material);
    }
    for (
        self.skinned_model_primitives[0..@as(usize, self.skinned_model_primitive_count)],
        0..,
    ) |primitive, index| {
        const gpu_slot = self.skinned_model_primitive_material_slots[index];
        if (gpu_slot == unassigned_material_slot) continue;
        assert(gpu_slot >= batch_result.gpu_material_count);
        assert(gpu_slot < skinned_batch_result.gpu_material_count);
        frame_materials[@as(usize, gpu_slot)] = self.packGPUMaterial(textures, primitive.material);
    }

    const main_commands = main_indirect_storage[0..@as(usize, batch_result.main_command_count)];
    const shadow_commands =
        shadow_indirect_storage[0..@as(usize, batch_result.shadow_command_count)];
    const skinned_main_commands =
        skinned_main_indirect_storage[0..@as(usize, skinned_batch_result.main_command_count)];
    const skinned_shadow_commands =
        skinned_shadow_indirect_storage[0..@as(usize, skinned_batch_result.shadow_command_count)];

    const depth_pass_inputs: ShadowMap.PassInputs = .{
        .instance_buffer = &frame.instance_buffer,
        .skinned_instance_buffer = &frame.skinned_instance_buffer,
        .joint_buffer = &frame.joint_buffer,
        .static_batch = .{
            .vertex_buffer = &self.vertex_buffer,
            .index_buffer = &self.index_buffer,
            .indirect_buffer = &frame.indirect_buffer,
            .indirect_offset_bytes = shadow_indirect_offset_bytes,
            .commands = shadow_commands,
        },
        .skinned_batch = .{
            .vertex_buffer = &self.skinned_vertex_buffer,
            .index_buffer = &self.skinned_index_buffer,
            .indirect_buffer = &frame.skinned_indirect_buffer,
            .indirect_offset_bytes = skinned_shadow_indirect_offset_bytes,
            .commands = skinned_shadow_commands,
        },
    };
    var shadow_draw_call_count = shadow_map.recordShadowPass(
        device,
        command_buffer,
        depth_pass_inputs,
        effective_shadow,
        light_frustum.view_projection,
    );
    for (character_targets) |target| {
        var character_inputs = depth_pass_inputs;
        character_inputs.static_batch.commands = &.{};
        shadow_draw_call_count +=
            shadow_map.recordDepthPass(device, command_buffer, character_inputs, target);
    }

    const vk_device = device.vk_device;
    if (effective_shadow.enabled or character_targets.len > 0) {
        timestamps.write(vk_device, command_buffer, .shadow);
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
        makeColorImageBarrier(self.metallic_image.image, .{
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
        .{
            .image_view = self.metallic_image.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_view = .null,
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 0.0 } } },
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

    var draw_call_count: u32 = 0;
    if (main_commands.len > 0 or skinned_main_commands.len > 0) {
        const bindless_set = textures.bindless_sets[@as(usize, frame_index)];
        assert(bindless_set != .null);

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
        const material_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.material_buffer.handle,
            .offset = 0,
            .range = frame.material_buffer.size_bytes,
        }};
        const layered_material_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.layered_material_buffer.handle,
            .offset = 0,
            .range = frame.layered_material_buffer.size_bytes,
        }};
        const ground_contact_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.ground_contact_buffer.handle,
            .offset = 0,
            .range = frame.ground_contact_buffer.size_bytes,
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
        const skinned_instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.skinned_instance_buffer.handle,
            .offset = 0,
            .range = frame.skinned_instance_buffer.size_bytes,
        }};
        const joint_buffer_infos = [_]vk.DescriptorBufferInfo{.{
            .buffer = frame.joint_buffer.handle,
            .offset = 0,
            .range = frame.joint_buffer.size_bytes,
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
                .p_buffer_info = &material_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 3,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 4,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &shadow_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 5,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &shadow_sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 6,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &brdf_lut_image_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 7,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampler,
                .p_image_info = &brdf_lut_sampler_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 8,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &skinned_instance_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 9,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &joint_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 10,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &layered_material_buffer_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 11,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_buffer_info = &ground_contact_buffer_infos,
            },
        });
        vk_device.cmdBindDescriptorSets(
            command_buffer,
            .graphics,
            self.pipeline.layout,
            1,
            &.{bindless_set},
            null,
        );

        var recorded_count: usize = 0;
        const static_pipelines = std.enums.values(StaticPipeline);
        for (static_pipelines, batch_result.main_command_counts) |static_pipeline, command_count| {
            if (command_count == 0) continue;
            const pipeline = switch (static_pipeline) {
                .ordinary => self.pipeline.static_handle,
                .layered => self.pipeline.layered_handle,
                .grounded => self.pipeline.grounded_handle,
            };
            draw_call_count += recordMainBatch(
                device,
                command_buffer,
                pipeline,
                &self.vertex_buffer,
                &self.index_buffer,
                &frame.indirect_buffer,
                recorded_count * @sizeOf(vk.DrawIndexedIndirectCommand),
                main_commands[recorded_count..][0..@as(usize, command_count)],
                self.vertex_count,
                self.index_count,
                batch_result.emitted_instance_count,
            );
            recorded_count += command_count;
        }
        assert(recorded_count == main_commands.len);
        if (skinned_main_commands.len > 0) {
            draw_call_count += recordMainBatch(
                device,
                command_buffer,
                self.pipeline.skinned_handle,
                &self.skinned_vertex_buffer,
                &self.skinned_index_buffer,
                &frame.skinned_indirect_buffer,
                0,
                skinned_main_commands,
                self.skinned_vertex_count,
                self.skinned_index_count,
                skinned_batch_result.emitted_instance_count,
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
        makeColorImageBarrier(self.metallic_image.image, .{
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

    var total_shadow_batches: u32 = 0;
    if (effective_shadow.enabled) {
        total_shadow_batches +=
            batch_result.shadow_command_count + skinned_batch_result.shadow_command_count;
    }
    total_shadow_batches +=
        skinned_batch_result.shadow_command_count * @as(u32, @intCast(character_targets.len));
    return .{
        .instance_count = batch_result.camera_instance_count,
        .skinned_instance_count = skinned_batch_result.camera_instance_count,
        .draw_call_count = draw_call_count,
        .indirect_batch_count = batch_result.main_command_count +
            skinned_batch_result.main_command_count,
        .shadow_draw_call_count = shadow_draw_call_count,
        .shadow_indirect_batch_count = total_shadow_batches,
    };
}

fn recordMainBatch(
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    pipeline: vk.Pipeline,
    vertex_buffer: *const DeviceBuffer,
    index_buffer: *const DeviceBuffer,
    indirect_buffer: *const HostBuffer,
    indirect_offset_bytes: vk.DeviceSize,
    commands: []const vk.DrawIndexedIndirectCommand,
    vertex_count: u32,
    index_count: u32,
    emitted_instance_count: u32,
) u32 {
    assert(pipeline != .null);
    assert(vertex_buffer.handle != .null);
    assert(index_buffer.handle != .null);
    assert(indirect_buffer.handle != .null);
    assert(commands.len > 0);
    const commands_size_bytes =
        @as(vk.DeviceSize, commands.len) * @sizeOf(vk.DrawIndexedIndirectCommand);
    assert(@mod(indirect_offset_bytes, 4) == 0); // Required by `vkCmdDrawIndexedIndirect`.
    assert(indirect_offset_bytes <= indirect_buffer.size_bytes);
    assert(commands_size_bytes <= indirect_buffer.size_bytes - indirect_offset_bytes);

    const vk_device = device.vk_device;
    vk_device.cmdBindPipeline(command_buffer, .graphics, pipeline);
    vk_device.cmdBindVertexBuffers(command_buffer, 0, &.{vertex_buffer.handle}, &.{0});
    vk_device.cmdBindIndexBuffer(command_buffer, index_buffer.handle, 0, .uint32);

    const can_multi_draw = device.selected_device.supports_multi_draw_indirect and
        commands.len <= device.selected_device.max_draw_indirect_count;
    if (can_multi_draw) {
        vk_device.cmdDrawIndexedIndirect(
            command_buffer,
            indirect_buffer.handle,
            indirect_offset_bytes,
            @intCast(commands.len),
            @sizeOf(vk.DrawIndexedIndirectCommand),
        );
        return 1;
    }

    for (commands) |command| {
        assert(command.index_count > 0);
        assert(command.first_index <= index_count);
        assert(command.index_count <= index_count - command.first_index);
        assert(command.vertex_offset >= 0);
        assert(@as(u32, @intCast(command.vertex_offset)) < vertex_count);
        assert(command.instance_count > 0);
        assert(command.first_instance <= emitted_instance_count);
        assert(command.instance_count <= emitted_instance_count - command.first_instance);
        vk_device.cmdDrawIndexed(
            command_buffer,
            command.index_count,
            command.instance_count,
            command.first_index,
            command.vertex_offset,
            command.first_instance,
        );
    }
    return @intCast(commands.len);
}

const IndirectBatchInput = struct {
    meshes: []const MeshRange,
    models: []const ModelRecord,
    model_primitive_counts: []const u32,
    model_primitives: []const ModelPrimitive,
    user_materials: []const Material,
    draws: []const DrawCommand3D,
    camera_frustum: Frustum,
    /// One per depth pass that draws these casters. Empty when none does.
    shadow_frustums: []const Frustum,
};

/// Counts and cursors have one entry per mesh. Static meshes have one set of entries for each
/// `StaticPipeline`, one behind the other.
const IndirectBatchScratch = struct {
    mesh_shadow_only_counts: []u32,
    mesh_both_counts: []u32,
    mesh_camera_only_counts: []u32,
    mesh_shadow_only_cursors: []u32,
    mesh_both_cursors: []u32,
    mesh_camera_only_cursors: []u32,
    instance_visibility: []InstanceVisibility,
    model_primitive_material_slots: []u32,
};

const IndirectBatchOutput = struct {
    frame_instances: []GPUInstance,
    main_commands: []vk.DrawIndexedIndirectCommand,
    shadow_commands: []vk.DrawIndexedIndirectCommand,
};

const IndirectBatchResult = struct {
    emitted_instance_count: u32,
    camera_instance_count: u32,
    main_command_count: u32,
    /// The commands for each `StaticPipeline`, which lie one behind the other. They add up to
    /// `main_command_count`.
    main_command_counts: [static_batches_per_mesh]u32,
    shadow_command_count: u32,
    gpu_material_count: u32,
};

fn computeMeshLocalBounds(vertices: []const Vertex3D) LocalBounds {
    assert(vertices.len > 0);
    var min_point = Vec3.init(
        vertices[0].position[0],
        vertices[0].position[1],
        vertices[0].position[2],
    );
    var max_point = min_point;
    for (vertices) |vertex| {
        const position = vertex.position;
        assert(std.math.isFinite(position[0]));
        assert(std.math.isFinite(position[1]));
        assert(std.math.isFinite(position[2]));
        min_point.x = @min(min_point.x, position[0]);
        min_point.y = @min(min_point.y, position[1]);
        min_point.z = @min(min_point.z, position[2]);
        max_point.x = @max(max_point.x, position[0]);
        max_point.y = @max(max_point.y, position[1]);
        max_point.z = @max(max_point.z, position[2]);
    }
    return .{
        .center = min_point.add(max_point).scale(0.5),
        .half_extents = max_point.sub(min_point).scale(0.5),
    };
}

fn classifyInstanceVisibility(
    transform: Transform,
    basis: ScaledBasis,
    bounds: LocalBounds,
    cast_shadows: bool,
    camera_frustum: *const Frustum,
    shadow_frustums: []const Frustum,
) InstanceVisibility {
    const world_center = transform.position
        .add(basis.axis_x.scale(bounds.center.x))
        .add(basis.axis_y.scale(bounds.center.y))
        .add(basis.axis_z.scale(bounds.center.z));
    const axis_x = basis.axis_x.scale(bounds.half_extents.x);
    const axis_y = basis.axis_y.scale(bounds.half_extents.y);
    const axis_z = basis.axis_z.scale(bounds.half_extents.z);

    const in_camera = camera_frustum.intersectsOrientedBox(world_center, axis_x, axis_y, axis_z);
    const in_shadow = cast_shadows and for (shadow_frustums) |*frustum| {
        if (frustum.intersectsOrientedBox(world_center, axis_x, axis_y, axis_z)) break true;
    } else false;

    if (in_camera and in_shadow) return .both;
    if (in_camera) return .camera_only;
    if (in_shadow) return .shadow_only;
    return .culled;
}

/// Two-pass O(N + M) counting-sort batcher with camera + shadow frustum culling.
/// Partitions each mesh's surviving instances into `[shadow_only | both | camera_only]` so main
/// commands cover `[both | camera_only]` and shadow commands cover `[shadow_only | both]` over
/// one contiguous `frame_instances` buffer with zero duplication and zero heap allocations.
fn buildIndirectBatches(
    input: IndirectBatchInput,
    scratch: IndirectBatchScratch,
    output: IndirectBatchOutput,
) IndirectBatchResult {
    const mesh_count = input.meshes.len;
    const batch_count = mesh_count * static_batches_per_mesh;
    assert(input.models.len == input.model_primitive_counts.len);
    assert(input.user_materials.len >= 1);
    assert(scratch.mesh_shadow_only_counts.len == batch_count);
    assert(scratch.mesh_both_counts.len == batch_count);
    assert(scratch.mesh_camera_only_counts.len == batch_count);
    assert(scratch.mesh_shadow_only_cursors.len == batch_count);
    assert(scratch.mesh_both_cursors.len == batch_count);
    assert(scratch.mesh_camera_only_cursors.len == batch_count);
    assert(scratch.instance_visibility.len >= output.frame_instances.len);
    assert(scratch.model_primitive_material_slots.len == input.model_primitives.len);
    assert(output.main_commands.len >= batch_count);
    assert(output.shadow_commands.len >= batch_count);

    @memset(scratch.mesh_shadow_only_counts, 0);
    @memset(scratch.mesh_both_counts, 0);
    @memset(scratch.mesh_camera_only_counts, 0);
    @memset(scratch.model_primitive_material_slots, unassigned_material_slot);

    var expanded_index: usize = 0;
    var emitted_instance_count: u32 = 0;
    var camera_instance_count: u32 = 0;
    var gpu_material_count: u32 = @intCast(input.user_materials.len);

    // Pass 1: cull each instance against camera + shadow frustums, cache its 3-way bucket, and
    // deduplicate active `.glb` primitive material slots.
    for (input.draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                const mesh_usize: usize = @intCast(@backingInt(entry.mesh));
                const material_usize: usize = @intCast(entry.material_index);
                assert(mesh_usize < mesh_count);
                assert(material_usize < input.user_materials.len);
                const batch_usize = staticBatchIndex(
                    entry.mesh,
                    std.meta.activeTag(entry.shading),
                    mesh_count,
                );
                assert(expanded_index < scratch.instance_visibility.len);

                const basis = ScaledBasis.fromTransform(entry.transform);
                const frustum_visibility = classifyInstanceVisibility(
                    entry.transform,
                    basis,
                    input.meshes[mesh_usize].bounds,
                    input.user_materials[material_usize].cast_shadows,
                    &input.camera_frustum,
                    input.shadow_frustums,
                );
                const visibility = if (entry.is_hidden_from_camera)
                    frustum_visibility.hiddenFromCamera()
                else
                    frustum_visibility;
                scratch.instance_visibility[expanded_index] = visibility;
                expanded_index += 1;

                switch (visibility) {
                    .culled => {},
                    .shadow_only => {
                        scratch.mesh_shadow_only_counts[batch_usize] += 1;
                        emitted_instance_count += 1;
                    },
                    .both => {
                        scratch.mesh_both_counts[batch_usize] += 1;
                        emitted_instance_count += 1;
                        camera_instance_count += 1;
                    },
                    .camera_only => {
                        scratch.mesh_camera_only_counts[batch_usize] += 1;
                        emitted_instance_count += 1;
                        camera_instance_count += 1;
                    },
                }
            },
            .model => |entry| {
                const model_usize: usize = @intCast(@backingInt(entry.model));
                assert(model_usize < input.models.len);
                const record = input.models[model_usize];
                const primitive_count = input.model_primitive_counts[model_usize];
                assert(primitive_count > 0);
                const primitive_start: usize = @intCast(record.first_primitive);
                const primitive_len: usize = @intCast(primitive_count);
                assert(primitive_start + primitive_len <= input.model_primitives.len);

                const basis = ScaledBasis.fromTransform(entry.transform);
                const pipeline = modelPipeline(entry.ground_contact_index);
                for (primitive_start..primitive_start + primitive_len) |primitive_usize| {
                    const primitive = input.model_primitives[primitive_usize];
                    const mesh_usize: usize = @intCast(@backingInt(primitive.mesh));
                    assert(mesh_usize < mesh_count);
                    const batch_usize = staticBatchIndex(primitive.mesh, pipeline, mesh_count);
                    assert(expanded_index < scratch.instance_visibility.len);

                    const frustum_visibility = classifyInstanceVisibility(
                        entry.transform,
                        basis,
                        input.meshes[mesh_usize].bounds,
                        primitive.material.cast_shadows,
                        &input.camera_frustum,
                        input.shadow_frustums,
                    );
                    const visibility = if (entry.is_hidden_from_camera)
                        frustum_visibility.hiddenFromCamera()
                    else
                        frustum_visibility;
                    scratch.instance_visibility[expanded_index] = visibility;
                    expanded_index += 1;

                    if (visibility == .culled) continue;
                    if (scratch.model_primitive_material_slots[primitive_usize] ==
                        unassigned_material_slot)
                    {
                        scratch.model_primitive_material_slots[primitive_usize] =
                            gpu_material_count;
                        gpu_material_count += 1;
                    }
                    switch (visibility) {
                        .culled => unreachable,
                        .shadow_only => {
                            scratch.mesh_shadow_only_counts[batch_usize] += 1;
                            emitted_instance_count += 1;
                        },
                        .both => {
                            scratch.mesh_both_counts[batch_usize] += 1;
                            emitted_instance_count += 1;
                            camera_instance_count += 1;
                        },
                        .camera_only => {
                            scratch.mesh_camera_only_counts[batch_usize] += 1;
                            emitted_instance_count += 1;
                            camera_instance_count += 1;
                        },
                    }
                }
            },
        }
    }
    assert(emitted_instance_count <= output.frame_instances.len);

    // Prefix sum: lay out contiguous per-mesh buckets `[shadow_only | both | camera_only]` and
    // emit main-pass (`both + camera_only`) and shadow-pass (`shadow_only + both`) commands.
    var running_instance_offset: u32 = 0;
    var main_command_count: u32 = 0;
    var main_command_counts: [static_batches_per_mesh]u32 = @splat(0);
    var shadow_command_count: u32 = 0;
    for (&main_command_counts, 0..) |*pipeline_command_count, batches_index| {
        for (input.meshes, 0..) |mesh_range, mesh_usize| {
            const batch_usize = batches_index * mesh_count + mesh_usize;
            const shadow_only = scratch.mesh_shadow_only_counts[batch_usize];
            const both = scratch.mesh_both_counts[batch_usize];
            const camera_only = scratch.mesh_camera_only_counts[batch_usize];
            const total = shadow_only + both + camera_only;
            if (total == 0) continue;

            scratch.mesh_shadow_only_cursors[batch_usize] = running_instance_offset;
            scratch.mesh_both_cursors[batch_usize] = running_instance_offset + shadow_only;
            scratch.mesh_camera_only_cursors[batch_usize] =
                running_instance_offset + shadow_only + both;

            assert(mesh_range.index_count > 0);
            assert(mesh_range.vertex_offset >= 0);

            const camera_count = both + camera_only;
            if (camera_count > 0) {
                output.main_commands[@as(usize, main_command_count)] = .{
                    .index_count = mesh_range.index_count,
                    .instance_count = camera_count,
                    .first_index = mesh_range.first_index,
                    .vertex_offset = mesh_range.vertex_offset,
                    .first_instance = running_instance_offset + shadow_only,
                };
                main_command_count += 1;
                pipeline_command_count.* += 1;
            }

            const shadow_count = shadow_only + both;
            if (shadow_count > 0) {
                output.shadow_commands[@as(usize, shadow_command_count)] = .{
                    .index_count = mesh_range.index_count,
                    .instance_count = shadow_count,
                    .first_index = mesh_range.first_index,
                    .vertex_offset = mesh_range.vertex_offset,
                    .first_instance = running_instance_offset,
                };
                shadow_command_count += 1;
            }
            running_instance_offset += total;
        }
    }
    assert(running_instance_offset == emitted_instance_count);

    // Pass 2: scatter surviving instances directly into their cached sub-bucket.
    var scatter_index: usize = 0;
    for (input.draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                const visibility = scratch.instance_visibility[scatter_index];
                scatter_index += 1;
                if (visibility == .culled) continue;

                const batch_usize =
                    staticBatchIndex(entry.mesh, std.meta.activeTag(entry.shading), mesh_count);
                const cursor = switch (visibility) {
                    .culled => unreachable,
                    .shadow_only => &scratch.mesh_shadow_only_cursors[batch_usize],
                    .both => &scratch.mesh_both_cursors[batch_usize],
                    .camera_only => &scratch.mesh_camera_only_cursors[batch_usize],
                };
                const slot = cursor.*;
                cursor.* += 1;
                output.frame_instances[@as(usize, slot)] = .{
                    .transform = entry.transform,
                    .material_index = switch (entry.shading) {
                        .ordinary => entry.material_index,
                        .layered => |layered_index| layered_index,
                        .grounded => |contact_index| packGroundedIndices(
                            entry.material_index,
                            contact_index,
                        ),
                    },
                };
            },
            .model => |entry| {
                const model_usize: usize = @intCast(@backingInt(entry.model));
                const record = input.models[model_usize];
                const primitive_count = input.model_primitive_counts[model_usize];
                const primitive_start: usize = @intCast(record.first_primitive);
                const primitive_len: usize = @intCast(primitive_count);
                const pipeline = modelPipeline(entry.ground_contact_index);
                for (primitive_start..primitive_start + primitive_len) |primitive_usize| {
                    const visibility = scratch.instance_visibility[scatter_index];
                    scatter_index += 1;
                    if (visibility == .culled) continue;

                    const primitive = input.model_primitives[primitive_usize];
                    const batch_usize = staticBatchIndex(primitive.mesh, pipeline, mesh_count);
                    const material_index = scratch.model_primitive_material_slots[primitive_usize];
                    assert(material_index < gpu_material_count);
                    const cursor = switch (visibility) {
                        .culled => unreachable,
                        .shadow_only => &scratch.mesh_shadow_only_cursors[batch_usize],
                        .both => &scratch.mesh_both_cursors[batch_usize],
                        .camera_only => &scratch.mesh_camera_only_cursors[batch_usize],
                    };
                    const slot = cursor.*;
                    cursor.* += 1;
                    output.frame_instances[@as(usize, slot)] = .{
                        .transform = entry.transform,
                        .material_index = if (entry.ground_contact_index) |contact_index|
                            packGroundedIndices(material_index, contact_index)
                        else
                            material_index,
                    };
                }
            },
        }
    }
    assert(scatter_index == expanded_index);

    var verify_offset: u32 = 0;
    for (0..batch_count) |batch_usize| {
        const shadow_only = scratch.mesh_shadow_only_counts[batch_usize];
        const both = scratch.mesh_both_counts[batch_usize];
        const camera_only = scratch.mesh_camera_only_counts[batch_usize];
        const total = shadow_only + both + camera_only;
        if (total == 0) continue;
        assert(scratch.mesh_shadow_only_cursors[batch_usize] == verify_offset + shadow_only);
        assert(scratch.mesh_both_cursors[batch_usize] == verify_offset + shadow_only + both);
        assert(scratch.mesh_camera_only_cursors[batch_usize] == verify_offset + total);
        verify_offset += total;
    }
    assert(verify_offset == emitted_instance_count);

    return .{
        .emitted_instance_count = emitted_instance_count,
        .camera_instance_count = camera_instance_count,
        .main_command_count = main_command_count,
        .main_command_counts = main_command_counts,
        .shadow_command_count = shadow_command_count,
        .gpu_material_count = gpu_material_count,
    };
}

fn modelPipeline(ground_contact_index: ?u32) StaticPipeline {
    return if (ground_contact_index == null) .ordinary else .grounded;
}

/// Batches of one pipeline lie behind those of the one before it.
fn staticBatchIndex(mesh: Renderer.MeshHandle, pipeline: StaticPipeline, mesh_count: usize) usize {
    const mesh_index: usize = @intCast(@backingInt(mesh));
    assert(mesh_index < mesh_count);
    return @as(usize, @backingInt(pipeline)) * mesh_count + mesh_index;
}

fn packGroundedIndices(material_index: u32, contact_index: u32) u32 {
    assert(material_index < grounded_index_count_max);
    assert(contact_index > 0);
    assert(contact_index < grounded_index_count_max);
    return @bitCast(GPUGroundedIndices{
        .material_index = @intCast(material_index),
        .contact_index = @intCast(contact_index),
    });
}

const SkinnedIndirectBatchInput = struct {
    meshes: []const SkinnedMeshRange,
    models: []const SkinnedModelRecord,
    model_primitive_counts: []const u32,
    model_primitives: []const SkinnedModelPrimitive,
    user_materials: []const Material,
    skin_poses: []const SkinPoseSpan,
    draws: []const SkinnedDrawCommand3D,
    initial_material_slot: u32,
    camera_frustum: Frustum,
    /// One per depth pass that draws these casters. Empty when none does.
    shadow_frustums: []const Frustum,
};

const SkinnedIndirectBatchOutput = struct {
    frame_instances: []GPUSkinnedInstance,
    main_commands: []vk.DrawIndexedIndirectCommand,
    shadow_commands: []vk.DrawIndexedIndirectCommand,
};

fn resolveSkinOffsetForMesh(
    skin_poses: []const SkinPoseSpan,
    skin_slot: u32,
    required_joint_count: u16,
    rest_skin_offset: u32,
) u32 {
    assert(skin_poses.len >= 1);
    assert(skin_slot < skin_poses.len);
    assert(required_joint_count > 0);
    assert(required_joint_count <= skin_joint_count_max);

    if (skin_slot == 0) return rest_skin_offset;
    const span = skin_poses[@as(usize, skin_slot)];
    if (span.joint_count < required_joint_count) {
        if (builtin.mode == .debug) {
            @panic("SkinPose joint count is smaller than skinned mesh required joint count");
        }
        return rest_skin_offset;
    }
    return span.first_matrix;
}

/// Two-pass O(N + M) counting-sort batcher for skinned meshes, mirroring `buildIndirectBatches`
/// while chaining `.glb` primitive material slots after `input.initial_material_slot` and pairing
/// each surviving instance with its validated GPU `skin_offset`.
fn buildSkinnedIndirectBatches(
    input: SkinnedIndirectBatchInput,
    scratch: IndirectBatchScratch,
    output: SkinnedIndirectBatchOutput,
) IndirectBatchResult {
    const mesh_count = input.meshes.len;
    assert(input.models.len == input.model_primitive_counts.len);
    assert(input.user_materials.len >= 1);
    assert(input.skin_poses.len >= 1);
    assert(input.initial_material_slot >= input.user_materials.len);
    assert(scratch.mesh_shadow_only_counts.len == mesh_count);
    assert(scratch.mesh_both_counts.len == mesh_count);
    assert(scratch.mesh_camera_only_counts.len == mesh_count);
    assert(scratch.mesh_shadow_only_cursors.len == mesh_count);
    assert(scratch.mesh_both_cursors.len == mesh_count);
    assert(scratch.mesh_camera_only_cursors.len == mesh_count);
    assert(scratch.instance_visibility.len >= output.frame_instances.len);
    assert(scratch.model_primitive_material_slots.len == input.model_primitives.len);
    assert(output.main_commands.len >= mesh_count);
    assert(output.shadow_commands.len >= mesh_count);

    @memset(scratch.mesh_shadow_only_counts, 0);
    @memset(scratch.mesh_both_counts, 0);
    @memset(scratch.mesh_camera_only_counts, 0);
    @memset(scratch.model_primitive_material_slots, unassigned_material_slot);

    var expanded_index: usize = 0;
    var emitted_instance_count: u32 = 0;
    var camera_instance_count: u32 = 0;
    var gpu_material_count: u32 = input.initial_material_slot;

    for (input.draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                const mesh_usize: usize = @intCast(@backingInt(entry.mesh));
                const material_usize: usize = @intCast(entry.material_index);
                assert(mesh_usize < mesh_count);
                assert(material_usize < input.user_materials.len);
                assert(entry.skin_slot < input.skin_poses.len);
                assert(expanded_index < scratch.instance_visibility.len);

                const basis = ScaledBasis.fromTransform(entry.transform);
                const visibility = classifyInstanceVisibility(
                    entry.transform,
                    basis,
                    input.meshes[mesh_usize].bounds,
                    input.user_materials[material_usize].cast_shadows,
                    &input.camera_frustum,
                    input.shadow_frustums,
                );
                scratch.instance_visibility[expanded_index] = visibility;
                expanded_index += 1;

                switch (visibility) {
                    .culled => {},
                    .shadow_only => {
                        scratch.mesh_shadow_only_counts[mesh_usize] += 1;
                        emitted_instance_count += 1;
                    },
                    .both => {
                        scratch.mesh_both_counts[mesh_usize] += 1;
                        emitted_instance_count += 1;
                        camera_instance_count += 1;
                    },
                    .camera_only => {
                        scratch.mesh_camera_only_counts[mesh_usize] += 1;
                        emitted_instance_count += 1;
                        camera_instance_count += 1;
                    },
                }
            },
            .model => |entry| {
                const model_usize: usize = @intCast(@backingInt(entry.model));
                assert(model_usize < input.models.len);
                assert(entry.skin_slot < input.skin_poses.len);
                const record = input.models[model_usize];
                const primitive_count = input.model_primitive_counts[model_usize];
                assert(primitive_count > 0);
                const primitive_start: usize = @intCast(record.first_primitive);
                const primitive_len: usize = @intCast(primitive_count);
                assert(primitive_start + primitive_len <= input.model_primitives.len);

                const basis = ScaledBasis.fromTransform(entry.transform);
                for (primitive_start..primitive_start + primitive_len) |primitive_usize| {
                    const primitive = input.model_primitives[primitive_usize];
                    const mesh_usize: usize = @intCast(@backingInt(primitive.mesh));
                    assert(mesh_usize < mesh_count);
                    assert(expanded_index < scratch.instance_visibility.len);

                    const visibility = classifyInstanceVisibility(
                        entry.transform,
                        basis,
                        input.meshes[mesh_usize].bounds,
                        primitive.material.cast_shadows,
                        &input.camera_frustum,
                        input.shadow_frustums,
                    );
                    scratch.instance_visibility[expanded_index] = visibility;
                    expanded_index += 1;

                    if (visibility == .culled) continue;
                    if (scratch.model_primitive_material_slots[primitive_usize] ==
                        unassigned_material_slot)
                    {
                        scratch.model_primitive_material_slots[primitive_usize] =
                            gpu_material_count;
                        gpu_material_count += 1;
                    }
                    switch (visibility) {
                        .culled => unreachable,
                        .shadow_only => {
                            scratch.mesh_shadow_only_counts[mesh_usize] += 1;
                            emitted_instance_count += 1;
                        },
                        .both => {
                            scratch.mesh_both_counts[mesh_usize] += 1;
                            emitted_instance_count += 1;
                            camera_instance_count += 1;
                        },
                        .camera_only => {
                            scratch.mesh_camera_only_counts[mesh_usize] += 1;
                            emitted_instance_count += 1;
                            camera_instance_count += 1;
                        },
                    }
                }
            },
        }
    }
    assert(emitted_instance_count <= output.frame_instances.len);

    var running_instance_offset: u32 = 0;
    var main_command_count: u32 = 0;
    var shadow_command_count: u32 = 0;
    for (0..mesh_count) |mesh_usize| {
        const shadow_only = scratch.mesh_shadow_only_counts[mesh_usize];
        const both = scratch.mesh_both_counts[mesh_usize];
        const camera_only = scratch.mesh_camera_only_counts[mesh_usize];
        const total = shadow_only + both + camera_only;
        if (total == 0) continue;

        scratch.mesh_shadow_only_cursors[mesh_usize] = running_instance_offset;
        scratch.mesh_both_cursors[mesh_usize] = running_instance_offset + shadow_only;
        scratch.mesh_camera_only_cursors[mesh_usize] = running_instance_offset + shadow_only + both;

        const mesh_range = input.meshes[mesh_usize];
        assert(mesh_range.index_count > 0);
        assert(mesh_range.vertex_offset >= 0);

        const camera_count = both + camera_only;
        if (camera_count > 0) {
            output.main_commands[@as(usize, main_command_count)] = .{
                .index_count = mesh_range.index_count,
                .instance_count = camera_count,
                .first_index = mesh_range.first_index,
                .vertex_offset = mesh_range.vertex_offset,
                .first_instance = running_instance_offset + shadow_only,
            };
            main_command_count += 1;
        }

        const shadow_count = shadow_only + both;
        if (shadow_count > 0) {
            output.shadow_commands[@as(usize, shadow_command_count)] = .{
                .index_count = mesh_range.index_count,
                .instance_count = shadow_count,
                .first_index = mesh_range.first_index,
                .vertex_offset = mesh_range.vertex_offset,
                .first_instance = running_instance_offset,
            };
            shadow_command_count += 1;
        }
        running_instance_offset += total;
    }
    assert(running_instance_offset == emitted_instance_count);

    var scatter_index: usize = 0;
    for (input.draws) |draw| {
        switch (draw) {
            .mesh => |entry| {
                const visibility = scratch.instance_visibility[scatter_index];
                scatter_index += 1;
                if (visibility == .culled) continue;

                const mesh_usize: usize = @intCast(@backingInt(entry.mesh));
                const skin_offset = resolveSkinOffsetForMesh(
                    input.skin_poses,
                    entry.skin_slot,
                    input.meshes[mesh_usize].required_joint_count,
                    input.meshes[mesh_usize].rest_skin_offset,
                );
                const cursor = switch (visibility) {
                    .culled => unreachable,
                    .shadow_only => &scratch.mesh_shadow_only_cursors[mesh_usize],
                    .both => &scratch.mesh_both_cursors[mesh_usize],
                    .camera_only => &scratch.mesh_camera_only_cursors[mesh_usize],
                };
                const slot = cursor.*;
                cursor.* += 1;
                output.frame_instances[@as(usize, slot)] = .{
                    .transform = entry.transform,
                    .material_index = entry.material_index,
                    .skin_offset = skin_offset,
                };
            },
            .model => |entry| {
                const model_usize: usize = @intCast(@backingInt(entry.model));
                const record = input.models[model_usize];
                const primitive_count = input.model_primitive_counts[model_usize];
                const primitive_start: usize = @intCast(record.first_primitive);
                const primitive_len: usize = @intCast(primitive_count);
                for (primitive_start..primitive_start + primitive_len) |primitive_usize| {
                    const visibility = scratch.instance_visibility[scatter_index];
                    scatter_index += 1;
                    if (visibility == .culled) continue;

                    const primitive = input.model_primitives[primitive_usize];
                    const mesh_usize: usize = @intCast(@backingInt(primitive.mesh));
                    const material_index = scratch.model_primitive_material_slots[primitive_usize];
                    assert(material_index >= input.initial_material_slot);
                    assert(material_index < gpu_material_count);
                    const skin_offset = resolveSkinOffsetForMesh(
                        input.skin_poses,
                        entry.skin_slot,
                        input.meshes[mesh_usize].required_joint_count,
                        input.meshes[mesh_usize].rest_skin_offset,
                    );
                    const cursor = switch (visibility) {
                        .culled => unreachable,
                        .shadow_only => &scratch.mesh_shadow_only_cursors[mesh_usize],
                        .both => &scratch.mesh_both_cursors[mesh_usize],
                        .camera_only => &scratch.mesh_camera_only_cursors[mesh_usize],
                    };
                    const slot = cursor.*;
                    cursor.* += 1;
                    output.frame_instances[@as(usize, slot)] = .{
                        .transform = entry.transform,
                        .material_index = material_index,
                        .skin_offset = skin_offset,
                    };
                }
            },
        }
    }
    assert(scatter_index == expanded_index);

    var verify_offset: u32 = 0;
    for (0..mesh_count) |mesh_usize| {
        const shadow_only = scratch.mesh_shadow_only_counts[mesh_usize];
        const both = scratch.mesh_both_counts[mesh_usize];
        const camera_only = scratch.mesh_camera_only_counts[mesh_usize];
        const total = shadow_only + both + camera_only;
        if (total == 0) continue;
        assert(scratch.mesh_shadow_only_cursors[mesh_usize] == verify_offset + shadow_only);
        assert(scratch.mesh_both_cursors[mesh_usize] == verify_offset + shadow_only + both);
        assert(scratch.mesh_camera_only_cursors[mesh_usize] == verify_offset + total);
        verify_offset += total;
    }
    assert(verify_offset == emitted_instance_count);

    return .{
        .emitted_instance_count = emitted_instance_count,
        .camera_instance_count = camera_instance_count,
        .main_command_count = main_command_count,
        .main_command_counts = .{ main_command_count, 0, 0 }, // There is one skinned pipeline.
        .shadow_command_count = shadow_command_count,
        .gpu_material_count = gpu_material_count,
    };
}

fn packGPUMaterial(
    self: *const Self,
    textures: *const TextureTable,
    material: Material,
) GPUMaterial {
    const base_color_slot = resolveSRGBTextureSlot(
        textures,
        material.base_color_texture,
        self.white_srgb_slot,
    );
    const orm_slot = resolveLinearTextureSlot(
        textures,
        material.orm_texture,
        self.white_unorm_slot,
    );
    const normal_slot = resolveLinearTextureSlot(
        textures,
        material.normal_texture,
        self.flat_normal_slot,
    );
    // Omitted `emissive_texture` binds `white_srgb_slot` so untextured `emissive_factor` works.
    const emissive_slot = resolveSRGBTextureSlot(
        textures,
        material.emissive_texture,
        self.white_srgb_slot,
    );
    return .{
        .base_color = material.base_color,
        .emissive_factor = material.emissive_factor,
        .roughness = material.roughness,
        .metallic = material.metallic,
        .normal_scale = material.normal_scale,
        .occlusion_strength = material.occlusion_strength,
        .base_color_texture_index = base_color_slot,
        .orm_texture_index = orm_slot,
        .normal_texture_index = normal_slot,
        .emissive_texture_index = emissive_slot,
        .flags = .{
            .cast_shadows = material.cast_shadows,
            .lights_indirect = material.lights_indirect,
            .hex_tiling = material.hex_tiling,
        },
        .brightness_variation = material.brightness_variation,
        .brightness_patches_per_repeat = 1.0 / material.brightness_variation_repeats,
        .height_meters = material.height_meters,
    };
}

/// `CommandBuffer3D.pushLayeredMaterial` made sure that every layer's material is in the frame's
/// table, which starts with the `material_count` materials pushed by the user.
fn packGPULayeredMaterial(
    self: *const Self,
    textures: *const TextureTable,
    layered_material: LayeredMaterial,
    material_count: u32,
) GPULayeredMaterial {
    var result: GPULayeredMaterial = .{
        .base = packGPUMaterialLayer(layered_material.base, material_count),
        .layers = @splat(.none),
        .alpha_layer = .none,
        .mask_min = .{ 0.0, 0.0 },
        .mask_inverse_size = .{ 1.0, 1.0 },
        .mask_texture_index = self.white_unorm_slot,
        .water_depth_meters = 0.0,
        .water_murkiness_per_meter = 0.0,
    };
    const mask = layered_material.mask orelse return result;
    const mask_texture = textures.resolveLinear(mask.texture);
    // Without its mask, the ground keeps only its base rather than drowning in every layer.
    if (mask_texture.is_fallback) return result;
    assert(mask_texture.slot_index < textures.count);

    for (layered_material.layers, &result.layers) |slot, *gpu_layer| {
        const layer = slot orelse continue;
        gpu_layer.* = packGPUMaterialLayer(layer, material_count);
    }
    const size_x = mask.bounds.max_x - mask.bounds.min_x;
    const size_z = mask.bounds.max_z - mask.bounds.min_z;
    assert(size_x > 0.0);
    assert(size_z > 0.0);
    result.mask_min = .{ mask.bounds.min_x, mask.bounds.min_z };
    result.mask_inverse_size = .{ 1.0 / size_x, 1.0 / size_z };
    result.mask_texture_index = mask_texture.slot_index;
    switch (layered_material.mask_alpha) {
        .unused => {},
        .wetness => |wetness| {
            assert(wetness.water_depth_meters > 0.0);
            result.water_depth_meters = wetness.water_depth_meters;
            result.water_murkiness_per_meter = wetness.water_murkiness_per_meter;
        },
        .layer => |layer| result.alpha_layer = packGPUMaterialLayer(layer, material_count),
    }
    return result;
}

fn packGPUMaterialLayer(layer: Renderer.MaterialLayer, material_count: u32) GPUMaterialLayer {
    assert(layer.meters_per_repeat > 0.0);
    const material_index = layer.material.slotIndex();
    assert(material_index < material_count);
    return .{
        .material_index = material_index,
        .repeats_per_meter = 1.0 / layer.meters_per_repeat,
        .height_meters = layer.height_meters,
        .surface_wetness = layer.surface_wetness,
    };
}

/// `CommandBuffer3D.pushGroundContact` made sure that the ground is in the frame's table.
fn packGPUGroundContact(
    contact: GroundContact,
    layered_materials: []const LayeredMaterial,
) GPUGroundContact {
    const layered_material_index = contact.ground.slotIndex();
    assert(layered_material_index < layered_materials.len);
    const ground = layered_materials[@as(usize, layered_material_index)];

    // Tells the shader how far up an object the ground can matter.
    var ground_height_meters_max = ground.base.height_meters;
    for (ground.layers) |slot| {
        const layer = slot orelse continue;
        ground_height_meters_max = @max(ground_height_meters_max, layer.height_meters);
    }
    switch (ground.mask_alpha) {
        .unused, .wetness => {}, // The shader knows how high the water can stand.
        .layer => |layer| {
            ground_height_meters_max = @max(ground_height_meters_max, layer.height_meters);
        },
    }
    assert(ground_height_meters_max >= 0.0);
    return .{
        .layered_material_index = layered_material_index,
        .floor_normal = contact.floor_normal.toArray(),
        .floor_offset_meters = contact.floor_normal.dot(contact.floor_position),
        .ground_height_meters_max = ground_height_meters_max,
        .fade_meters = contact.fade_meters,
        .surface_wetness = contact.surface_wetness,
    };
}

/// Resolves an optional 3D sRGB texture to its bindless slot index. Omitted (`null`) selects
/// `neutral_fallback_slot`; an explicit `.missing_texture` or out-of-range handle resolves to
/// slot 0 (magenta) so missing albedo stays visibly flagged.
fn resolveSRGBTextureSlot(
    textures: *const TextureTable,
    texture: ?TextureSRGB,
    neutral_fallback_slot: u32,
) u32 {
    assert(neutral_fallback_slot < textures.count);
    const handle = texture orelse return neutral_fallback_slot;
    const resolved = textures.resolveSRGB(handle);
    assert(resolved.slot_index < textures.count);
    return resolved.slot_index;
}

/// Resolves an optional 3D linear data texture (ORM / normal) to its bindless slot index.
/// Omitted, `.missing_texture`, or stale/out-of-range handles fall back to
/// `neutral_fallback_slot` so magenta sRGB is never sampled as linear math data.
fn resolveLinearTextureSlot(
    textures: *const TextureTable,
    texture: ?TextureLinear,
    neutral_fallback_slot: u32,
) u32 {
    assert(neutral_fallback_slot < textures.count);
    const handle = texture orelse return neutral_fallback_slot;
    const resolved = textures.resolveLinear(handle);
    if (resolved.is_fallback) return neutral_fallback_slot;
    assert(resolved.slot_index < textures.count);
    return resolved.slot_index;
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

fn createMetallicImage(device: *const Device, extent: vk.Extent2D) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = metallic_format,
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

fn loadGLBPrimitiveIndices(
    document: *const glb.Document,
    scratch: std.mem.Allocator,
    primitive: glb.Primitive,
    vertex_count: u32,
    diagnostic: *?[]const u8,
) ![]u32 {
    assert(vertex_count > 0);
    if (primitive.indices) |indices_accessor_index| {
        const index_count = document.accessors[@as(usize, indices_accessor_index)].count;
        const buffer = try scratch.alloc(u32, @as(usize, index_count));
        var index_writer = std.Io.Writer.fixed(std.mem.sliceAsBytes(buffer));
        try document.writeIndicesU32(
            indices_accessor_index,
            vertex_count,
            &index_writer,
            diagnostic,
        );
        assert(index_writer.buffered().len == buffer.len * @sizeOf(u32));
        return buffer;
    }
    const buffer = try scratch.alloc(u32, @as(usize, vertex_count));
    for (buffer, 0..) |*slot, index| slot.* = @intCast(index);
    return buffer;
}

fn buildGLBPrimitiveMaterial(
    document: *const glb.Document,
    primitive: glb.Primitive,
    warned_materials: []bool,
    texture_cache: *[glb_texture_dedup_max]GLBTextureKey,
    texture_cache_count: *u32,
    gpa: std.mem.Allocator,
    png_arena: *std.heap.ArenaAllocator,
    device: *const Device,
    transfer: *TransferContext,
    textures: *TextureTable,
    label: []const u8,
) !Material {
    assert(label.len > 0);
    assert(warned_materials.len == document.materials.len);

    var material: Material = .{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .emissive_factor = .{ 0.0, 0.0, 0.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.0,
        .occlusion_strength = 0.0,
    };

    const material_index = primitive.material orelse return material;
    const glb_material = document.materials[@as(usize, material_index)];
    if (!warned_materials[@as(usize, material_index)]) {
        warnUnsupportedMaterialFeatures(label, document, glb_material);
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
                texture_cache,
                texture_cache_count,
                document,
                image_index,
                .r8g8b8a8_srgb,
                gpa,
                png_arena,
                device,
                transfer,
                textures,
                label,
            );
            material.base_color_texture = @fromBackingInt(slot_index);
        }
    }

    const metallic_roughness_image: ?u32 = if (pbr.metallic_roughness_texture) |texture_ref|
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
                    texture_cache,
                    texture_cache_count,
                    document,
                    primary_index,
                    .r8g8b8a8_unorm,
                    gpa,
                    png_arena,
                    device,
                    transfer,
                    textures,
                    label,
                );
            }
            break :blk try getOrUploadPackedORMTextureSlot(
                texture_cache,
                texture_cache_count,
                document,
                primary_index,
                occlusion_image_index,
                gpa,
                png_arena,
                device,
                transfer,
                textures,
                label,
            );
        } else try getOrUploadPackedORMTextureSlot(
            texture_cache,
            texture_cache_count,
            document,
            null,
            occlusion_image_index,
            gpa,
            png_arena,
            device,
            transfer,
            textures,
            label,
        );
        material.orm_texture = @fromBackingInt(orm_slot_index);
        material.occlusion_strength = std.math.clamp(occlusion_ref.strength, 0.0, 1.0);
    } else if (metallic_roughness_image) |primary_index| {
        const slot_index = try getOrUploadGLBTextureSlot(
            texture_cache,
            texture_cache_count,
            document,
            primary_index,
            .r8g8b8a8_unorm,
            gpa,
            png_arena,
            device,
            transfer,
            textures,
            label,
        );
        material.orm_texture = @fromBackingInt(slot_index);
        material.occlusion_strength = 0.0;
    }

    if (glb_material.normal_texture) |normal_ref| {
        if (document.textures[@as(usize, normal_ref.index)].source) |image_index| {
            const slot_index = try getOrUploadGLBTextureSlot(
                texture_cache,
                texture_cache_count,
                document,
                image_index,
                .r8g8b8a8_unorm,
                gpa,
                png_arena,
                device,
                transfer,
                textures,
                label,
            );
            material.normal_texture = @fromBackingInt(slot_index);
            material.normal_scale = normal_ref.scale;
        }
    }
    if (glb_material.emissive_texture) |texture_ref| {
        if (document.textures[@as(usize, texture_ref.index)].source) |image_index| {
            const slot_index = try getOrUploadGLBTextureSlot(
                texture_cache,
                texture_cache_count,
                document,
                image_index,
                .r8g8b8a8_srgb,
                gpa,
                png_arena,
                device,
                transfer,
                textures,
                label,
            );
            material.emissive_texture = @fromBackingInt(slot_index);
        }
    }
    return material;
}

/// Computes `global[joint_node] * inverse_bind[joint]` directly from the glTF default scene
/// graph so `Scene3D` derives accurate rest-pose skinned bounds without importing `animation.zig`.
fn computeGLBRestSkinMatrices(
    document: *const glb.Document,
    skin: glb.Skin,
    scratch: std.mem.Allocator,
    diagnostic: *?[]const u8,
) ![]Mat4 {
    assert(skin.joints.len > 0);
    assert(skin.joints.len <= skin_joint_count_max);

    const node_globals = try scratch.alloc(Mat4, document.nodes.len);
    @memset(node_globals, Mat4.identity);

    var walker = document.sceneWalker(null);
    while (try walker.next(diagnostic)) |visited| {
        node_globals[@as(usize, visited.node_index)] =
            Mat4.fromColumnMajorArray(visited.world_matrix);
    }

    const rest_matrices = try scratch.alloc(Mat4, skin.joints.len);
    for (skin.joints, 0..) |joint_node_index, joint_usize| {
        const inverse_bind: Mat4 = if (skin.inverse_bind_matrices) |accessor_index|
            Mat4.fromColumnMajorArray(try document.readElement(
                accessor_index,
                [16]f32,
                @intCast(joint_usize),
                diagnostic,
            ))
        else
            Mat4.identity;
        rest_matrices[joint_usize] = node_globals[@as(usize, joint_node_index)].mul(inverse_bind);
    }
    return rest_matrices;
}

const PackedSkinWeights = struct {
    joints: [4]u16,
    weights: [4]u16,
};

/// Validates joint indices for active weights, zeroes unused joint lanes (glTF allows arbitrary
/// indices when weight == 0), normalizes weights, and quantizes to UNORM16 with exact sum `65535`.
fn packSkinnedWeights(
    raw_joints: [4]u16,
    raw_weights: [4]f32,
    joint_count: u32,
) error{ InvalidSkinWeight, SkinJointIndexOutOfRange }!PackedSkinWeights {
    assert(joint_count > 0);
    assert(joint_count <= skin_joint_count_max);

    var sanitized_joints = [4]u16{ 0, 0, 0, 0 };
    var sanitized_weights = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
    var weight_sum: f32 = 0.0;
    for (0..4) |lane| {
        const weight = raw_weights[lane];
        if (!std.math.isFinite(weight) or weight < 0.0) return error.InvalidSkinWeight;
        if (weight == 0.0) {
            sanitized_joints[lane] = 0;
            sanitized_weights[lane] = 0.0;
        } else {
            if (raw_joints[lane] >= joint_count) return error.SkinJointIndexOutOfRange;
            sanitized_joints[lane] = raw_joints[lane];
            sanitized_weights[lane] = weight;
            weight_sum += weight;
        }
    }

    if (weight_sum <= 1e-6) {
        return .{
            .joints = .{ 0, 0, 0, 0 },
            .weights = .{ 65535, 0, 0, 0 },
        };
    }

    const inverse_sum = 1.0 / weight_sum;
    assert(std.math.isFinite(inverse_sum));

    var quantized = [4]u16{ 0, 0, 0, 0 };
    var quantized_sum: i32 = 0;
    var max_lane: usize = 0;
    var max_weight: f32 = -1.0;
    for (0..4) |lane| {
        const normalized = sanitized_weights[lane] * inverse_sum;
        if (normalized > max_weight) {
            max_weight = normalized;
            max_lane = lane;
        }
        const scaled = std.math.clamp(@round(normalized * 65535.0), 0.0, 65535.0);
        const value: u16 = @intFromFloat(scaled);
        quantized[lane] = value;
        quantized_sum += @as(i32, value);
    }

    const drift: i32 = 65535 - quantized_sum;
    const adjusted = @as(i32, quantized[max_lane]) + drift;
    assert(adjusted >= 0);
    assert(adjusted <= 65535);
    quantized[max_lane] = @intCast(adjusted);

    // If rounding pushed a tiny non-zero lane to 0, zero its joint index too.
    for (0..4) |lane| {
        if (quantized[lane] == 0) sanitized_joints[lane] = 0;
    }

    assert(
        @as(u32, quantized[0]) +
            @as(u32, quantized[1]) +
            @as(u32, quantized[2]) +
            @as(u32, quantized[3]) == 65535,
    );
    return .{
        .joints = sanitized_joints,
        .weights = quantized,
    };
}

fn normalizeRawNormal(raw: [3]f32) [3]f32 {
    const length_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2];
    if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
        return .{ 0.0, 1.0, 0.0 };
    }
    const inverse_length = 1.0 / @sqrt(length_sq);
    return .{
        raw[0] * inverse_length,
        raw[1] * inverse_length,
        raw[2] * inverse_length,
    };
}

fn orthogonalizeRawTangent(normal: [3]f32, raw_tangent: [4]f32) [4]f32 {
    const dot_normal =
        raw_tangent[0] * normal[0] + raw_tangent[1] * normal[1] + raw_tangent[2] * normal[2];
    const orthogonal = [3]f32{
        raw_tangent[0] - normal[0] * dot_normal,
        raw_tangent[1] - normal[1] * dot_normal,
        raw_tangent[2] - normal[2] * dot_normal,
    };
    const length_sq =
        orthogonal[0] * orthogonal[0] +
        orthogonal[1] * orthogonal[1] +
        orthogonal[2] * orthogonal[2];
    const handedness: f32 = if (raw_tangent[3] < 0.0) -1.0 else 1.0;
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

fn synthesizeSmoothNormalsSkinned(vertices: []SkinnedVertex3D, indices: []const u32) void {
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
        vertex.normal = normalizeRawNormal(vertex.normal);
    }
}

fn computeSkinnedBindAABB(vertices: []const SkinnedVertex3D) AABB3 {
    assert(vertices.len > 0);
    var bounds = AABB3.init(
        Vec3.fromArray(vertices[0].position),
        Vec3.fromArray(vertices[0].position),
    );
    for (vertices[1..]) |vertex| {
        bounds.expandPoint(Vec3.fromArray(vertex.position));
    }
    return bounds;
}

fn computeSkinnedRestAABB(
    vertices: []const SkinnedVertex3D,
    rest_skin_matrices: []const Mat4,
) AABB3 {
    assert(vertices.len > 0);
    assert(rest_skin_matrices.len > 0);

    var bounds: AABB3 = undefined;
    for (vertices, 0..) |vertex, vertex_index| {
        const point = skinPointCPU(
            vertex.position,
            vertex.joints,
            vertex.weights,
            rest_skin_matrices,
        );
        if (vertex_index == 0) {
            bounds = AABB3.init(point, point);
        } else {
            bounds.expandPoint(point);
        }
    }
    return bounds;
}

fn skinPointCPU(
    position: [3]f32,
    joints: [4]u16,
    weights_unorm16: [4]u16,
    skin_matrices: []const Mat4,
) Vec3 {
    const inv_65535: f32 = 1.0 / 65535.0;
    var result = Vec3.zero;
    for (0..4) |lane| {
        if (weights_unorm16[lane] == 0) continue;
        const weight = @as(f32, @floatFromInt(weights_unorm16[lane])) * inv_65535;
        const matrix = skin_matrices[@as(usize, joints[lane])];
        const transformed = matrix.mulVec4(.{ position[0], position[1], position[2], 1.0 });
        result.x += transformed[0] * weight;
        result.y += transformed[1] * weight;
        result.z += transformed[2] * weight;
    }
    return result;
}

/// Expands a rest-pose AABB into an isotropic sphere-enclosing cube scaled by `padding_factor`
/// so animated limbs, tails, and swings stay inside camera and shadow OBB frustum tests.
fn padBoundsForSkinning(rest_aabb: AABB3, padding_factor: f32) LocalBounds {
    assert(std.math.isFinite(padding_factor));
    assert(padding_factor >= 1.0);

    const rest_half = rest_aabb.extent().scale(0.5);
    const padded_radius = @max(rest_half.length() * padding_factor, 1e-4);
    assert(std.math.isFinite(padded_radius));
    return .{
        .center = rest_aabb.center(),
        .half_extents = Vec3.splat(padded_radius),
    };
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

test "buildIndirectBatches groups by mesh, prefixes shadows, and deduplicates model materials" {
    const unit_bounds: LocalBounds = .{
        .center = Vec3.zero,
        .half_extents = Vec3.splat(0.5),
    };
    const meshes = [_]MeshRange{
        .{ .first_index = 0, .index_count = 36, .vertex_offset = 0, .bounds = unit_bounds },
        .{ .first_index = 36, .index_count = 12, .vertex_offset = 24, .bounds = unit_bounds },
        .{ .first_index = 48, .index_count = 18, .vertex_offset = 32, .bounds = unit_bounds },
    };
    const model_primitives = [_]ModelPrimitive{
        .{
            .mesh = @fromBackingInt(0),
            .material = .{ .base_color = .{ 1.0, 0.2, 0.2, 1.0 }, .cast_shadows = true },
        },
        .{
            .mesh = @fromBackingInt(2),
            .material = .{ .base_color = .{ 0.2, 0.2, 1.0, 1.0 }, .cast_shadows = false },
        },
    };
    const models = [_]ModelRecord{
        .{ .first_primitive = 0, .bounds = .{ .min = Vec3.zero, .max = Vec3.one } },
    };
    const model_primitive_counts = [_]u32{2};
    const user_materials = [_]Material{
        .{ .cast_shadows = true }, // Slot 0: .default.
        .{ .cast_shadows = false }, // Slot 1: non-shadow emitter.
        .{ .cast_shadows = true }, // Slot 2: shadow caster.
    };

    const transform_a = Transform.init(
        Vec3.init(1.0, 0.0, 0.0),
        math.Quaternion.identity,
        Vec3.one,
    );
    const transform_b = Transform.init(
        Vec3.init(2.0, 0.0, 0.0),
        math.Quaternion.identity,
        Vec3.one,
    );
    const draws = [_]DrawCommand3D{
        .{ .mesh = .{
            .mesh = @fromBackingInt(2),
            .transform = transform_a,
            .material_index = 1,
        } },
        .{ .mesh = .{
            .mesh = @fromBackingInt(0),
            .transform = transform_a,
            .material_index = 1,
        } },
        .{ .model = .{ .model = @fromBackingInt(0), .transform = transform_a } },
        .{ .mesh = .{
            .mesh = @fromBackingInt(0),
            .transform = transform_b,
            .material_index = 2,
        } },
        .{ .mesh = .{
            .mesh = @fromBackingInt(2),
            .transform = transform_b,
            .material_index = 0,
        } },
        .{ .model = .{ .model = @fromBackingInt(0), .transform = transform_b } },
    };

    const wide_projection = Mat4.orthographicVulkan(-20.0, 20.0, -20.0, 20.0, -20.0, 20.0);
    const wide_frustum = Frustum.fromViewProjection(wide_projection, true);

    const batch_count_max = meshes.len * static_batches_per_mesh;
    var mesh_shadow_only_counts: [batch_count_max]u32 = undefined;
    var mesh_both_counts: [batch_count_max]u32 = undefined;
    var mesh_camera_only_counts: [batch_count_max]u32 = undefined;
    var mesh_shadow_only_cursors: [batch_count_max]u32 = undefined;
    var mesh_both_cursors: [batch_count_max]u32 = undefined;
    var mesh_camera_only_cursors: [batch_count_max]u32 = undefined;
    var instance_visibility: [8]InstanceVisibility = undefined;
    var model_primitive_material_slots: [2]u32 = undefined;
    var frame_instances: [8]GPUInstance = undefined;
    var main_commands: [batch_count_max]vk.DrawIndexedIndirectCommand = undefined;
    var shadow_commands: [batch_count_max]vk.DrawIndexedIndirectCommand = undefined;

    var input: IndirectBatchInput = .{
        .meshes = &meshes,
        .models = &models,
        .model_primitive_counts = &model_primitive_counts,
        .model_primitives = &model_primitives,
        .user_materials = &user_materials,
        .draws = &draws,
        .camera_frustum = wide_frustum,
        .shadow_frustums = &.{wide_frustum},
    };
    const scratch: IndirectBatchScratch = .{
        .mesh_shadow_only_counts = &mesh_shadow_only_counts,
        .mesh_both_counts = &mesh_both_counts,
        .mesh_camera_only_counts = &mesh_camera_only_counts,
        .mesh_shadow_only_cursors = &mesh_shadow_only_cursors,
        .mesh_both_cursors = &mesh_both_cursors,
        .mesh_camera_only_cursors = &mesh_camera_only_cursors,
        .instance_visibility = &instance_visibility,
        .model_primitive_material_slots = &model_primitive_material_slots,
    };
    const output: IndirectBatchOutput = .{
        .frame_instances = &frame_instances,
        .main_commands = &main_commands,
        .shadow_commands = &shadow_commands,
    };
    const result = buildIndirectBatches(input, scratch, output);

    try std.testing.expectEqual(@as(u32, 8), result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 8), result.camera_instance_count);
    try std.testing.expectEqual(@as(u32, 2), result.main_command_count);
    try std.testing.expectEqual(@as(u32, 2), result.shadow_command_count);
    try std.testing.expectEqual(@as(u32, 5), result.gpu_material_count);
    try std.testing.expectEqual(@as(u32, 3), model_primitive_material_slots[0]);
    try std.testing.expectEqual(@as(u32, 4), model_primitive_material_slots[1]);

    // Mesh 0: 3 shadow casters (slots 0..3), 1 non-shadow (slot 3).
    try std.testing.expectEqual(@as(u32, 0), main_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 4), main_commands[0].instance_count);
    try std.testing.expectEqual(@as(u32, 36), main_commands[0].index_count);
    try std.testing.expectEqual(@as(u32, 0), shadow_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 3), shadow_commands[0].instance_count);
    try std.testing.expectEqual(@as(u32, 3), frame_instances[0].material_index);
    try std.testing.expectEqual(@as(u32, 2), frame_instances[1].material_index);
    try std.testing.expectEqual(@as(u32, 3), frame_instances[2].material_index);
    try std.testing.expectEqual(@as(u32, 1), frame_instances[3].material_index);

    // Mesh 2: 1 shadow caster (slot 4), 3 non-shadow (slots 5..8).
    try std.testing.expectEqual(@as(u32, 4), main_commands[1].first_instance);
    try std.testing.expectEqual(@as(u32, 4), main_commands[1].instance_count);
    try std.testing.expectEqual(@as(u32, 18), main_commands[1].index_count);
    try std.testing.expectEqual(@as(u32, 4), shadow_commands[1].first_instance);
    try std.testing.expectEqual(@as(u32, 1), shadow_commands[1].instance_count);
    try std.testing.expectEqual(@as(u32, 0), frame_instances[4].material_index);
    try std.testing.expectEqual(@as(u32, 1), frame_instances[5].material_index);
    try std.testing.expectEqual(@as(u32, 4), frame_instances[6].material_index);
    try std.testing.expectEqual(@as(u32, 4), frame_instances[7].material_index);

    // Layered draws of mesh 0 get their own commands, after all ordinary ones. They cast shadows
    // like their base material, and count into the layered materials.
    try std.testing.expectEqual([_]u32{ 2, 0, 0 }, result.main_command_counts);
    var layered_draws = draws;
    layered_draws[1].mesh.shading = .{ .layered = 7 };
    layered_draws[3].mesh.shading = .{ .layered = 5 };
    input.draws = &layered_draws;
    const layered_result = buildIndirectBatches(input, scratch, output);
    try std.testing.expectEqual(@as(u32, 8), layered_result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 3), layered_result.main_command_count);
    try std.testing.expectEqual([_]u32{ 2, 1, 0 }, layered_result.main_command_counts);
    try std.testing.expectEqual(@as(u32, 3), layered_result.shadow_command_count);
    try std.testing.expectEqual(@as(u32, 2), main_commands[0].instance_count);
    try std.testing.expectEqual(@as(u32, 4), main_commands[1].instance_count);
    try std.testing.expectEqual(@as(u32, 6), main_commands[2].first_instance);
    try std.testing.expectEqual(@as(u32, 2), main_commands[2].instance_count);
    try std.testing.expectEqual(@as(u32, 36), main_commands[2].index_count);
    try std.testing.expectEqual(@as(u32, 6), shadow_commands[2].first_instance);
    try std.testing.expectEqual(@as(u32, 1), shadow_commands[2].instance_count);
    try std.testing.expectEqual(@as(u32, 5), frame_instances[6].material_index);
    try std.testing.expectEqual(@as(u32, 7), frame_instances[7].material_index);

    // Grounded draws come last. They cast shadows like their own material, and carry both indices.
    var grounded_draws = draws;
    grounded_draws[1].mesh.shading = .{ .layered = 7 };
    grounded_draws[3].mesh.shading = .{ .grounded = 3 };
    grounded_draws[5].model.ground_contact_index = 9;
    input.draws = &grounded_draws;
    const grounded_result = buildIndirectBatches(input, scratch, output);
    try std.testing.expectEqual(@as(u32, 8), grounded_result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 5), grounded_result.main_command_count);
    try std.testing.expectEqual([_]u32{ 2, 1, 2 }, grounded_result.main_command_counts);
    try std.testing.expectEqual(@as(u32, 5), grounded_result.gpu_material_count);
    // Mesh 0: the pushed mesh, then the model's first primitive. Both cast shadows.
    try std.testing.expectEqual(@as(u32, 36), main_commands[3].index_count);
    try std.testing.expectEqual(@as(u32, 5), main_commands[3].first_instance);
    try std.testing.expectEqual(@as(u32, 2), main_commands[3].instance_count);
    try std.testing.expectEqual(packGroundedIndices(2, 3), frame_instances[5].material_index);
    try std.testing.expectEqual(packGroundedIndices(3, 9), frame_instances[6].material_index);
    // Mesh 2: the model's second primitive, which casts none.
    try std.testing.expectEqual(@as(u32, 18), main_commands[4].index_count);
    try std.testing.expectEqual(@as(u32, 7), main_commands[4].first_instance);
    try std.testing.expectEqual(@as(u32, 1), main_commands[4].instance_count);
    try std.testing.expectEqual(packGroundedIndices(4, 9), frame_instances[7].material_index);
    var grounded_shadow_instance_count: u32 = 0;
    for (shadow_commands[0..@as(usize, grounded_result.shadow_command_count)]) |command| {
        grounded_shadow_instance_count += command.instance_count;
    }
    try std.testing.expectEqual(@as(u32, 4), grounded_shadow_instance_count);

    // Hidden from the camera, meshes and models keep their shadows and nothing else.
    var hidden_draws = draws;
    for (&hidden_draws) |*draw| {
        switch (draw.*) {
            inline else => |*entry| entry.is_hidden_from_camera = true,
        }
    }
    input.draws = &hidden_draws;
    const hidden_result = buildIndirectBatches(input, scratch, output);
    try std.testing.expectEqual(@as(u32, 4), hidden_result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 0), hidden_result.camera_instance_count);
    try std.testing.expectEqual(@as(u32, 0), hidden_result.main_command_count);
    try std.testing.expectEqual(@as(u32, 2), hidden_result.shadow_command_count);
    try std.testing.expectEqual(@as(u32, 3), shadow_commands[0].instance_count);
    try std.testing.expectEqual(@as(u32, 1), shadow_commands[1].instance_count);
}

test "packGroundedIndices matches how the shader takes the indices apart" {
    const indices = [_][2]u32{ .{ 0, 1 }, .{ 1151, 63 }, .{ 65_535, 65_535 } };
    for (indices) |pair| {
        const both = packGroundedIndices(pair[0], pair[1]);
        try std.testing.expectEqual(pair[0], both & 0xFFFF);
        try std.testing.expectEqual(pair[1], both >> 16);
    }
}

test "packGPUGroundContact measures from the floor and finds the highest ground" {
    const mask: Renderer.LayerMask = .{
        .texture = .missing_texture,
        .bounds = .{ .min_x = 0.0, .min_z = 0.0, .max_x = 1.0, .max_z = 1.0 },
    };
    const material: Renderer.MaterialHandle = .default;
    const layered_materials = [_]LayeredMaterial{
        .{},
        .{
            .base = .{ .material = material, .height_meters = 0.03 },
            .layers = .{ null, .{ .material = material, .height_meters = 0.06 }, null },
            .mask = mask,
            .mask_alpha = .{ .wetness = .{ .water_depth_meters = 0.5 } },
        },
        .{
            .base = .{ .material = material, .height_meters = 0.03 },
            .mask = mask,
            .mask_alpha = .{ .layer = .{ .material = material, .height_meters = 0.09 } },
        },
    };
    const flat = packGPUGroundContact(.{
        .ground = .pack(1, 1),
        .floor_position = Vec3.init(12.0, 3.0, -7.0),
        .surface_wetness = 0.5,
    }, &layered_materials);
    try std.testing.expectEqual(@as(u32, 1), flat.layered_material_index);
    try std.testing.expectEqual(@as(f32, 3.0), flat.floor_offset_meters);
    try std.testing.expectEqual(@as(f32, 0.06), flat.ground_height_meters_max);
    try std.testing.expectEqual(@as(f32, 0.5), flat.surface_wetness);

    // Any point on a ramp describes the same floor.
    const normal = Vec3.init(0.0, 0.8, 0.6);
    const along = Vec3.init(5.0, -3.0, 4.0);
    const start = Vec3.init(1.0, 2.0, 3.0);
    const first = packGPUGroundContact(.{
        .ground = .pack(2, 1),
        .floor_position = start,
        .floor_normal = normal,
    }, &layered_materials);
    const second = packGPUGroundContact(.{
        .ground = .pack(2, 1),
        .floor_position = start.add(along),
        .floor_normal = normal,
    }, &layered_materials);
    try std.testing.expectApproxEqAbs(first.floor_offset_meters, second.floor_offset_meters, 1e-5);
    try std.testing.expectEqual(@as(f32, 0.09), first.ground_height_meters_max);

    const plain = packGPUGroundContact(.{ .ground = .default }, &layered_materials);
    try std.testing.expectEqual(@as(u32, 0), plain.layered_material_index);
    try std.testing.expectEqual(@as(f32, 0.0), plain.ground_height_meters_max);
}

test "buildIndirectBatches 3-way frustum culling splits shadow_only, both, and camera_only" {
    const bounds = computeMeshLocalBounds(&.{
        .{
            .position = .{ -0.5, -0.5, -0.5 },
            .normal = .{ 0, 1, 0 },
            .uv = .{ 0, 0 },
            .tangent = .{ 0, 0, 0, 1 },
        },
        .{
            .position = .{ 0.5, 0.5, 0.5 },
            .normal = .{ 0, 1, 0 },
            .uv = .{ 1, 1 },
            .tangent = .{ 0, 0, 0, 1 },
        },
    });
    try std.testing.expectEqual(Vec3.zero, bounds.center);
    try std.testing.expectEqual(Vec3.splat(0.5), bounds.half_extents);

    const meshes = [_]MeshRange{
        .{ .first_index = 0, .index_count = 36, .vertex_offset = 0, .bounds = bounds },
    };
    const user_materials = [_]Material{
        .{ .cast_shadows = true }, // Slot 0: shadow_only (material tag 0).
        .{ .cast_shadows = true }, // Slot 1: both (material tag 1).
        .{ .cast_shadows = true }, // Slot 2: camera_only (material tag 2).
        .{ .cast_shadows = true }, // Slot 3: culled (material tag 3).
        .{ .cast_shadows = true }, // Slot 4: behind shadow near plane (depth-clamped).
    };

    // Camera covers x in [-5, 5], z in [-5, 5].
    // Shadow covers x in [-15, 0], z in [-5, 5], with near plane dropped (depth clamp active).
    const camera_frustum = Frustum.fromViewProjection(
        Mat4.orthographicVulkan(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0),
        true,
    );
    const shadow_frustum_clamped = Frustum.fromViewProjection(
        Mat4.orthographicVulkan(-15.0, 0.0, -5.0, 5.0, -5.0, 5.0),
        false,
    );
    const shadow_frustum_strict = Frustum.fromViewProjection(
        Mat4.orthographicVulkan(-15.0, 0.0, -5.0, 5.0, -5.0, 5.0),
        true,
    );

    // Caster at z = +12 sits in front of `clip_near = -5` (`-clip_near = +5`):
    // kept by depth-clamped shadow frustum, culled by strict 6-plane frustum.
    const behind_near_transform = Transform.init(
        Vec3.init(-8.0, 0.0, 12.0),
        math.Quaternion.identity,
        Vec3.one,
    );
    const behind_near_basis = ScaledBasis.fromTransform(behind_near_transform);
    try std.testing.expectEqual(
        InstanceVisibility.shadow_only,
        classifyInstanceVisibility(
            behind_near_transform,
            behind_near_basis,
            bounds,
            true,
            &camera_frustum,
            &.{shadow_frustum_clamped},
        ),
    );
    try std.testing.expectEqual(
        InstanceVisibility.culled,
        classifyInstanceVisibility(
            behind_near_transform,
            behind_near_basis,
            bounds,
            true,
            &camera_frustum,
            &.{shadow_frustum_strict},
        ),
    );
    // One shadow view that sees the caster is enough.
    try std.testing.expectEqual(
        InstanceVisibility.shadow_only,
        classifyInstanceVisibility(
            behind_near_transform,
            behind_near_basis,
            bounds,
            true,
            &camera_frustum,
            &.{ shadow_frustum_strict, shadow_frustum_clamped },
        ),
    );

    const draws = [_]DrawCommand3D{
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(3.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .material_index = 2, // camera_only
            },
        },
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(20.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .material_index = 3, // culled
            },
        },
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(-2.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .material_index = 1, // both
            },
        },
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(-10.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .material_index = 0, // shadow_only
            },
        },
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = behind_near_transform,
                .material_index = 4, // shadow_only (depth-clamped past near plane)
            },
        },
    };

    var mesh_shadow_only_counts: [static_batches_per_mesh]u32 = undefined;
    var mesh_both_counts: [static_batches_per_mesh]u32 = undefined;
    var mesh_camera_only_counts: [static_batches_per_mesh]u32 = undefined;
    var mesh_shadow_only_cursors: [static_batches_per_mesh]u32 = undefined;
    var mesh_both_cursors: [static_batches_per_mesh]u32 = undefined;
    var mesh_camera_only_cursors: [static_batches_per_mesh]u32 = undefined;
    var instance_visibility: [5]InstanceVisibility = undefined;
    var frame_instances: [5]GPUInstance = undefined;
    var main_commands: [static_batches_per_mesh]vk.DrawIndexedIndirectCommand = undefined;
    var shadow_commands: [static_batches_per_mesh]vk.DrawIndexedIndirectCommand = undefined;

    const result = buildIndirectBatches(
        .{
            .meshes = &meshes,
            .models = &.{},
            .model_primitive_counts = &.{},
            .model_primitives = &.{},
            .user_materials = &user_materials,
            .draws = &draws,
            .camera_frustum = camera_frustum,
            .shadow_frustums = &.{shadow_frustum_clamped},
        },
        .{
            .mesh_shadow_only_counts = &mesh_shadow_only_counts,
            .mesh_both_counts = &mesh_both_counts,
            .mesh_camera_only_counts = &mesh_camera_only_counts,
            .mesh_shadow_only_cursors = &mesh_shadow_only_cursors,
            .mesh_both_cursors = &mesh_both_cursors,
            .mesh_camera_only_cursors = &mesh_camera_only_cursors,
            .instance_visibility = &instance_visibility,
            .model_primitive_material_slots = &.{},
        },
        .{
            .frame_instances = &frame_instances,
            .main_commands = &main_commands,
            .shadow_commands = &shadow_commands,
        },
    );

    // 4 emitted ([shadow_only: 0, 4 | both: 1 | camera_only: 2]); culled instance (3) dropped.
    try std.testing.expectEqual(@as(u32, 4), result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 2), result.camera_instance_count);
    try std.testing.expectEqual(@as(u32, 1), result.main_command_count);
    try std.testing.expectEqual(@as(u32, 1), result.shadow_command_count);

    // Shadow command covers `[shadow_only | both]` -> slots 0..3.
    try std.testing.expectEqual(@as(u32, 0), shadow_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 3), shadow_commands[0].instance_count);
    // Main command covers `[both | camera_only]` -> slots 2..4.
    try std.testing.expectEqual(@as(u32, 2), main_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 2), main_commands[0].instance_count);

    try std.testing.expectEqual(@as(u32, 0), frame_instances[0].material_index);
    try std.testing.expectEqual(@as(u32, 4), frame_instances[1].material_index);
    try std.testing.expectEqual(@as(u32, 1), frame_instances[2].material_index);
    try std.testing.expectEqual(@as(u32, 2), frame_instances[3].material_index);
}

test "packSkinnedWeights sanitizes unused lanes, normalizes, and sums exactly to 65535" {
    // Lane 3 has weight 0.0 with an out-of-range joint index (legal in glTF); must zero cleanly.
    const packed_ok = try packSkinnedWeights(
        .{ 2, 5, 1, 999 },
        .{ 0.3, 0.3, 0.3, 0.0 },
        8,
    );
    try std.testing.expectEqual(@as(u16, 2), packed_ok.joints[0]);
    try std.testing.expectEqual(@as(u16, 5), packed_ok.joints[1]);
    try std.testing.expectEqual(@as(u16, 1), packed_ok.joints[2]);
    try std.testing.expectEqual(@as(u16, 0), packed_ok.joints[3]);
    try std.testing.expectEqual(@as(u16, 0), packed_ok.weights[3]);
    const sum: u32 =
        @as(u32, packed_ok.weights[0]) +
        @as(u32, packed_ok.weights[1]) +
        @as(u32, packed_ok.weights[2]) +
        @as(u32, packed_ok.weights[3]);
    try std.testing.expectEqual(@as(u32, 65535), sum);

    // All-zero weights fall back cleanly to joint 0 with full weight.
    const fallback = try packSkinnedWeights(.{ 7, 8, 9, 10 }, .{ 0.0, 0.0, 0.0, 0.0 }, 4);
    try std.testing.expectEqual([4]u16{ 0, 0, 0, 0 }, fallback.joints);
    try std.testing.expectEqual([4]u16{ 65535, 0, 0, 0 }, fallback.weights);

    // Active weight on out-of-range joint or negative weight fails loudly.
    try std.testing.expectError(
        error.SkinJointIndexOutOfRange,
        packSkinnedWeights(.{ 4, 0, 0, 0 }, .{ 1.0, 0.0, 0.0, 0.0 }, 4),
    );
    try std.testing.expectError(
        error.InvalidSkinWeight,
        packSkinnedWeights(.{ 0, 0, 0, 0 }, .{ -0.5, 1.0, 0.0, 0.0 }, 4),
    );
}

test "computeSkinnedRestAABB scales by rest skin matrices and pads isotropically" {
    const rest_matrices = [_]Mat4{
        Mat4.fromTRS(Vec3.zero, math.Quaternion.identity, Vec3.splat(0.01)),
    };
    const vertices = [_]SkinnedVertex3D{
        .{
            .position = .{ -100.0, 0.0, -100.0 },
            .normal = .{ 0.0, 1.0, 0.0 },
            .uv = .{ 0.0, 0.0 },
            .tangent = .{ 0.0, 0.0, 0.0, 1.0 },
            .joints = .{ 0, 0, 0, 0 },
            .weights = .{ 65535, 0, 0, 0 },
        },
        .{
            .position = .{ 100.0, 200.0, 100.0 },
            .normal = .{ 0.0, 1.0, 0.0 },
            .uv = .{ 1.0, 1.0 },
            .tangent = .{ 0.0, 0.0, 0.0, 1.0 },
            .joints = .{ 0, 0, 0, 0 },
            .weights = .{ 65535, 0, 0, 0 },
        },
    };
    const rest_aabb = computeSkinnedRestAABB(&vertices, &rest_matrices);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), rest_aabb.min.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rest_aabb.min.y, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rest_aabb.max.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), rest_aabb.max.y, 1e-5);

    const padded = padBoundsForSkinning(rest_aabb, 1.25);
    const expected_radius = @sqrt(@as(f32, 3.0)) * 1.25;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), padded.center.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), padded.center.y, 1e-5);
    try std.testing.expectApproxEqAbs(expected_radius, padded.half_extents.x, 1e-5);
    try std.testing.expectApproxEqAbs(expected_radius, padded.half_extents.y, 1e-5);
    try std.testing.expectApproxEqAbs(expected_radius, padded.half_extents.z, 1e-5);
}

test "validateSkinnedVertices rejects out-of-range zero-weight joints and unnormalized weights" {
    const valid_vertex: SkinnedVertex3D = .{
        .position = .{ 0.0, 1.0, 0.0 },
        .normal = .{ 0.0, 1.0, 0.0 },
        .uv = .{ 0.5, 0.5 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
        .joints = .{ 0, 1, 2, 3 },
        .weights = .{ 32768, 32767, 0, 0 },
    };
    try validateSkinnedVertices(&.{valid_vertex}, 4);

    // Zero-weight lane still gets read by the vertex shader, so out-of-range joints must fail.
    var bad_zero_weight_joint = valid_vertex;
    bad_zero_weight_joint.joints = .{ 0, 300, 0, 0 };
    bad_zero_weight_joint.weights = .{ 65535, 0, 0, 0 };
    try std.testing.expectError(
        error.SkinJointIndexOutOfRange,
        validateSkinnedVertices(&.{bad_zero_weight_joint}, 4),
    );

    var bad_active_joint = valid_vertex;
    bad_active_joint.joints = .{ 4, 0, 0, 0 };
    bad_active_joint.weights = .{ 65535, 0, 0, 0 };
    try std.testing.expectError(
        error.SkinJointIndexOutOfRange,
        validateSkinnedVertices(&.{bad_active_joint}, 4),
    );

    var zero_weights = valid_vertex;
    zero_weights.weights = .{ 0, 0, 0, 0 };
    try std.testing.expectError(
        error.InvalidSkinWeights,
        validateSkinnedVertices(&.{zero_weights}, 4),
    );

    var under_sum_weights = valid_vertex;
    under_sum_weights.weights = .{ 65534, 0, 0, 0 };
    try std.testing.expectError(
        error.InvalidSkinWeights,
        validateSkinnedVertices(&.{under_sum_weights}, 4),
    );

    var over_sum_weights = valid_vertex;
    over_sum_weights.weights = .{ 40000, 40000, 0, 0 };
    try std.testing.expectError(
        error.InvalidSkinWeights,
        validateSkinnedVertices(&.{over_sum_weights}, 4),
    );
}

test "resolveSkinOffsetForMesh routes bind_pose and release fallbacks to rest_skin_offset" {
    const rest_offset: u32 = skin_joint_count_max + 4096;
    const skin_poses = [_]SkinPoseSpan{
        .{ .first_matrix = 0, .joint_count = @intCast(skin_joint_count_max) },
        .{ .first_matrix = skin_joint_count_max, .joint_count = 12 },
        .{ .first_matrix = skin_joint_count_max + 12, .joint_count = 24 },
    };

    try std.testing.expectEqual(@as(u32, 0), resolveSkinOffsetForMesh(&skin_poses, 0, 24, 0));
    try std.testing.expectEqual(
        rest_offset,
        resolveSkinOffsetForMesh(&skin_poses, 0, 24, rest_offset),
    );
    try std.testing.expectEqual(
        skin_joint_count_max + 12,
        resolveSkinOffsetForMesh(&skin_poses, 2, 24, rest_offset),
    );
    if (builtin.mode != .debug) {
        try std.testing.expectEqual(
            rest_offset,
            resolveSkinOffsetForMesh(&skin_poses, 1, 24, rest_offset),
        );
    }
}

test "buildSkinnedIndirectBatches propagates skin offsets, 3-way culls, and chains material slots" {
    const unit_bounds: LocalBounds = .{
        .center = Vec3.zero,
        .half_extents = Vec3.splat(0.5),
    };
    const glb_rest_skin_offset: u32 = skin_joint_count_max + 4096;
    const meshes = [_]SkinnedMeshRange{
        .{
            .first_index = 0,
            .index_count = 36,
            .vertex_offset = 0,
            .required_joint_count = 24,
            .rest_skin_offset = glb_rest_skin_offset,
            .bounds = unit_bounds,
        },
    };
    const model_primitives = [_]SkinnedModelPrimitive{
        .{
            .mesh = @fromBackingInt(0),
            .material = .{ .base_color = .{ 1.0, 0.5, 0.2, 1.0 }, .cast_shadows = true },
        },
    };
    const models = [_]SkinnedModelRecord{
        .{
            .first_primitive = 0,
            .joint_count = 24,
            .bounds = .{ .min = Vec3.splat(-0.5), .max = Vec3.splat(0.5) },
        },
    };
    const model_primitive_counts = [_]u32{1};
    const user_materials = [_]Material{
        .{ .cast_shadows = true },
    };
    const skin_poses = [_]SkinPoseSpan{
        .{ .first_matrix = 0, .joint_count = @intCast(skin_joint_count_max) },
        .{ .first_matrix = skin_joint_count_max, .joint_count = 24 },
        .{ .first_matrix = skin_joint_count_max + 24, .joint_count = 45 },
    };

    const camera_frustum = Frustum.fromViewProjection(
        Mat4.orthographicVulkan(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0),
        true,
    );
    const shadow_frustum = Frustum.fromViewProjection(
        Mat4.orthographicVulkan(-15.0, 0.0, -5.0, 5.0, -5.0, 5.0),
        false,
    );

    const draws = [_]SkinnedDrawCommand3D{
        .{
            .model = .{
                .model = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(3.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .skin_slot = 2, // camera_only
            },
        },
        .{
            .mesh = .{
                .mesh = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(-2.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .material_index = 0,
                .skin_slot = 1, // both
            },
        },
        .{
            .model = .{
                .model = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(-10.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .skin_slot = 0, // shadow_only (.bind_pose)
            },
        },
        .{
            .model = .{
                .model = @fromBackingInt(0),
                .transform = Transform.init(
                    Vec3.init(30.0, 0.0, 0.0),
                    math.Quaternion.identity,
                    Vec3.one,
                ),
                .skin_slot = 1, // culled
            },
        },
    };

    var shadow_only_counts: [1]u32 = undefined;
    var both_counts: [1]u32 = undefined;
    var camera_only_counts: [1]u32 = undefined;
    var shadow_only_cursors: [1]u32 = undefined;
    var both_cursors: [1]u32 = undefined;
    var camera_only_cursors: [1]u32 = undefined;
    var visibility: [4]InstanceVisibility = undefined;
    var primitive_material_slots: [1]u32 = undefined;
    var frame_instances: [4]GPUSkinnedInstance = undefined;
    var main_commands: [1]vk.DrawIndexedIndirectCommand = undefined;
    var shadow_commands: [1]vk.DrawIndexedIndirectCommand = undefined;

    const result = buildSkinnedIndirectBatches(
        .{
            .meshes = &meshes,
            .models = &models,
            .model_primitive_counts = &model_primitive_counts,
            .model_primitives = &model_primitives,
            .user_materials = &user_materials,
            .skin_poses = &skin_poses,
            .draws = &draws,
            .initial_material_slot = 5,
            .camera_frustum = camera_frustum,
            .shadow_frustums = &.{shadow_frustum},
        },
        .{
            .mesh_shadow_only_counts = &shadow_only_counts,
            .mesh_both_counts = &both_counts,
            .mesh_camera_only_counts = &camera_only_counts,
            .mesh_shadow_only_cursors = &shadow_only_cursors,
            .mesh_both_cursors = &both_cursors,
            .mesh_camera_only_cursors = &camera_only_cursors,
            .instance_visibility = &visibility,
            .model_primitive_material_slots = &primitive_material_slots,
        },
        .{
            .frame_instances = &frame_instances,
            .main_commands = &main_commands,
            .shadow_commands = &shadow_commands,
        },
    );

    try std.testing.expectEqual(@as(u32, 3), result.emitted_instance_count);
    try std.testing.expectEqual(@as(u32, 2), result.camera_instance_count);
    try std.testing.expectEqual(@as(u32, 1), result.main_command_count);
    try std.testing.expectEqual(@as(u32, 1), result.shadow_command_count);
    try std.testing.expectEqual(@as(u32, 6), result.gpu_material_count);
    try std.testing.expectEqual(@as(u32, 5), primitive_material_slots[0]);

    // Shadow covers `[shadow_only | both]` (0..2); Main covers `[both | camera_only]` (1..3).
    try std.testing.expectEqual(@as(u32, 0), shadow_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 2), shadow_commands[0].instance_count);
    try std.testing.expectEqual(@as(u32, 1), main_commands[0].first_instance);
    try std.testing.expectEqual(@as(u32, 2), main_commands[0].instance_count);

    try std.testing.expectEqual(glb_rest_skin_offset, frame_instances[0].skin_offset);
    try std.testing.expectEqual(@as(u32, 5), frame_instances[0].material_index);
    try std.testing.expectEqual(skin_joint_count_max, frame_instances[1].skin_offset);
    try std.testing.expectEqual(@as(u32, 0), frame_instances[1].material_index);
    try std.testing.expectEqual(skin_joint_count_max + 24, frame_instances[2].skin_offset);
    try std.testing.expectEqual(@as(u32, 5), frame_instances[2].material_index);
}
