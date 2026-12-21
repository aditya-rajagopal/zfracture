//! Hi-Z tiled deferred analytical point-light pass (Post-Hi-Z, Pre-RC).
//!
//! 1. `cullTilesMain` (compute, 1 thread per Hi-Z mip-3 8x8 tile) intersects every visible light's
//!    view-space sphere against the tile's conservative Hi-Z AABB and writes a 48-byte bitmask
//!    supporting up to 256 unshadowed and 4 screen-space-shadowed lights without overflow.
//! 2. `traceShadowsMain` (compute, half-res `r8g8b8a8_unorm` mask, one channel per light) runs
//!    hierarchical Hi-Z DDA at 1/4 the ray count, keeping mip-0 contact precision near receivers.
//! 3. `shadeVertexMain` + `shadeFragmentMain` (one fullscreen triangle, additive RGB blend onto
//!    `hdr_image`) evaluates all unshadowed lights and bilateral-upsampled shadowed lights in one
//!    pure-ALU draw.

const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Mat4 = @import("../math.zig").Mat4;
const Vec3 = @import("../math.zig").Vec3;
const Renderer = @import("../renderer.zig");
const PointLightEntry = Renderer.PointLightEntry;
const View3D = Renderer.View3D;

const Device = @import("device.zig");
const resources = @import("resources.zig");
const DeviceBuffer = resources.DeviceBuffer;
const GPUImage = resources.GPUImage;
const HostBuffer = resources.HostBuffer;
const bufferDescriptorWrite = resources.bufferDescriptorWrite;
const imageDescriptorWrite = resources.imageDescriptorWrite;
const makeColorImageBarrier = resources.makeColorImageBarrier;
const readImageInfo = resources.readImageInfo;
const storageImageInfo = resources.storageImageInfo;

const Self = @This();

pipelines: PointLightPipelines,
uniform_buffers: [frames_in_flight_max]HostBuffer,
light_buffers: [frames_in_flight_max]HostBuffer,
tile_mask_buffer: DeviceBuffer,
shadow_mask_image: GPUImage,
tile_capacity: u32,
light_capacity: u32,

pub const frames_in_flight_max: u32 = 2;
pub const unshadowed_capacity_max: u32 = 256;
/// One `shadow_mask_format` channel per light: raising this needs a second mask image.
pub const shadowed_capacity_max: u32 = 4;
pub const shadow_mask_format: vk.Format = .r8g8b8a8_unorm;
pub const tile_hiz_mip_target: u32 = 3;
pub const shadow_hiz_mip_max: u32 = 5;
pub const cull_workgroup_size: u32 = 8;
pub const shadow_workgroup_size: u32 = 8;
pub const gbuffer_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};
pub const hiz_read_stage: vk.PipelineStageFlags2 = .{
    .compute_shader = true,
    .fragment_shader = true,
};

pub const InitError =
    PointLightPipelines.InitError ||
    HostBuffer.InitError ||
    DeviceBuffer.InitError ||
    GPUImage.InitError;
pub const SwapchainError = DeviceBuffer.InitError || GPUImage.InitError;

pub const PrepareInputs = struct {
    extent: vk.Extent2D,
    tile_extent: vk.Extent2D,
    tile_hiz_mip: u32,
    hiz_mip_max: u32,
    frame_index: u32,
    view: View3D,
    occluder_thickness_meters: f32,
    unshadowed_lights: []const PointLightEntry,
    shadowed_lights: []const PointLightEntry,
};

pub const RecordInputs = struct {
    hdr_image: *const GPUImage,
    hiz_view: vk.ImageView,
    normal_roughness_view: vk.ImageView,
    albedo_ao_view: vk.ImageView,
    metallic_view: vk.ImageView,
    extent: vk.Extent2D,
    tile_extent: vk.Extent2D,
    frame_index: u32,
};

pub const PreparedPass = struct {
    unshadowed_count: u32 = 0,
    shadowed_count: u32 = 0,

    pub fn totalCount(self: PreparedPass) u32 {
        return self.unshadowed_count + self.shadowed_count;
    }
};

const shader_bytes align(@alignOf(u32)) = @embedFile("point_lights_shader").*;
const fullscreen_triangle_vertex_count: u32 = 3;

// Scalar-layout match for `struct PointLightFrameUniforms` in `point_lights.slang`.
const PointLightFrameUniforms = extern struct {
    view_matrix: Mat4,
    inverse_view_matrix: Mat4,
    projection_matrix: Mat4,
    camera_position: [3]f32,
    occluder_thickness: f32,
    screen_extent: [2]u32,
    tile_extent: [2]u32,
    shadow_mask_extent: [2]u32,
    unshadowed_count: u32,
    shadowed_count: u32,
    tile_hiz_mip: u32,
    hiz_mip_max: u32,
    is_orthographic: u32,
    _pad0: u32 = 0,
};

// Scalar-layout match for `struct GPUPointLight` in `point_lights.slang`.
const GPUPointLight = extern struct {
    position: [3]f32,
    is_fill: u32,
    radiance: [3]f32,
    inv_radius_sq: f32,
    view_position: [3]f32,
    radius_sq: f32,
    room_min_xz: [2]f32,
    room_max_xz: [2]f32,
};

// Scalar-layout match for `struct PointLightTileMask` in `point_lights.slang`.
const PointLightTileMask = extern struct {
    unshadowed_lo: [4]u32,
    unshadowed_hi: [4]u32,
    shadowed: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

comptime {
    assert(shader_bytes.len > 0);
    assert(shader_bytes.len % @sizeOf(u32) == 0);
    assert(unshadowed_capacity_max == 8 * 32);
    assert(shadowed_capacity_max == 4);
    assert(@sizeOf(PointLightFrameUniforms) == 256);
    assert(@offsetOf(PointLightFrameUniforms, "view_matrix") == 0);
    assert(@offsetOf(PointLightFrameUniforms, "inverse_view_matrix") == 64);
    assert(@offsetOf(PointLightFrameUniforms, "projection_matrix") == 128);
    assert(@offsetOf(PointLightFrameUniforms, "camera_position") == 192);
    assert(@offsetOf(PointLightFrameUniforms, "occluder_thickness") == 204);
    assert(@offsetOf(PointLightFrameUniforms, "screen_extent") == 208);
    assert(@offsetOf(PointLightFrameUniforms, "tile_extent") == 216);
    assert(@offsetOf(PointLightFrameUniforms, "shadow_mask_extent") == 224);
    assert(@offsetOf(PointLightFrameUniforms, "unshadowed_count") == 232);
    assert(@offsetOf(PointLightFrameUniforms, "shadowed_count") == 236);
    assert(@offsetOf(PointLightFrameUniforms, "tile_hiz_mip") == 240);
    assert(@offsetOf(PointLightFrameUniforms, "hiz_mip_max") == 244);
    assert(@offsetOf(PointLightFrameUniforms, "is_orthographic") == 248);
    assert(@sizeOf(GPUPointLight) == 64);
    assert(@offsetOf(GPUPointLight, "position") == 0);
    assert(@offsetOf(GPUPointLight, "is_fill") == 12);
    assert(@offsetOf(GPUPointLight, "radiance") == 16);
    assert(@offsetOf(GPUPointLight, "inv_radius_sq") == 28);
    assert(@offsetOf(GPUPointLight, "view_position") == 32);
    assert(@offsetOf(GPUPointLight, "room_min_xz") == 48);
    assert(@offsetOf(GPUPointLight, "room_max_xz") == 56);
    assert(@offsetOf(GPUPointLight, "radius_sq") == 44);
    assert(@sizeOf(PointLightTileMask) == 48);
    assert(@offsetOf(PointLightTileMask, "unshadowed_lo") == 0);
    assert(@offsetOf(PointLightTileMask, "unshadowed_hi") == 16);
    assert(@offsetOf(PointLightTileMask, "shadowed") == 32);
}

pub fn init(
    device: *const Device,
    hdr_format: vk.Format,
    extent: vk.Extent2D,
    light_capacity: u32,
) InitError!Self {
    assert(hdr_format != .undefined);
    assert(extent.width > 0);
    assert(extent.height > 0);
    const effective_capacity: u32 = @max(light_capacity, 1);

    var pipelines = try PointLightPipelines.init(device, hdr_format);
    errdefer pipelines.deinit(device);

    var uniform_buffers: [frames_in_flight_max]HostBuffer = undefined;
    var initialized_uniforms: u32 = 0;
    errdefer {
        var index = initialized_uniforms;
        while (index > 0) {
            index -= 1;
            uniform_buffers[@as(usize, index)].deinit(device);
        }
    }
    for (&uniform_buffers) |*buffer| {
        buffer.* = try HostBuffer.init(
            device,
            @sizeOf(PointLightFrameUniforms),
            .{ .uniform_buffer = true },
            .prefer_device_local,
        );
        initialized_uniforms += 1;
    }

    const light_buffer_size_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, effective_capacity) * @sizeOf(GPUPointLight);
    var light_buffers: [frames_in_flight_max]HostBuffer = undefined;
    var initialized_lights: u32 = 0;
    errdefer {
        var index = initialized_lights;
        while (index > 0) {
            index -= 1;
            light_buffers[@as(usize, index)].deinit(device);
        }
    }
    for (&light_buffers) |*buffer| {
        buffer.* = try HostBuffer.init(
            device,
            light_buffer_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        initialized_lights += 1;
    }

    const tile_capacity = tileCountForScreen(extent);
    const tile_mask_size_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, tile_capacity) * @sizeOf(PointLightTileMask);
    var tile_mask_buffer = try DeviceBuffer.init(
        device,
        tile_mask_size_bytes,
        .{ .storage_buffer = true },
    );
    errdefer tile_mask_buffer.deinit(device);

    const shadow_extent = shadowMaskExtentForScreen(extent);
    var shadow_mask_image = try createShadowMaskImage(device, shadow_extent);
    errdefer shadow_mask_image.deinit(device);

    light_buffers[0].logSummary("Per-frame 3D point light SSBO");
    tile_mask_buffer.logSummary("3D point light Hi-Z tile mask SSBO");
    shadow_mask_image.logSummary("3D point light half-res shadow mask");

    return .{
        .pipelines = pipelines,
        .uniform_buffers = uniform_buffers,
        .light_buffers = light_buffers,
        .tile_mask_buffer = tile_mask_buffer,
        .shadow_mask_image = shadow_mask_image,
        .tile_capacity = tile_capacity,
        .light_capacity = effective_capacity,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.pipelines.cull_handle != .null);
    assert(self.pipelines.trace_shadows_handle != .null);
    assert(self.pipelines.shade_handle != .null);
    assert(self.tile_mask_buffer.handle != .null);
    assert(self.shadow_mask_image.image != .null);

    self.shadow_mask_image.deinit(device);
    self.tile_mask_buffer.deinit(device);
    var index: u32 = frames_in_flight_max;
    while (index > 0) {
        index -= 1;
        self.light_buffers[@as(usize, index)].deinit(device);
        self.uniform_buffers[@as(usize, index)].deinit(device);
    }
    self.pipelines.deinit(device);
    self.* = undefined;
}

/// Resizes the half-resolution shadow mask and grows the tile-mask SSBO when the 3D render target
/// changes. Allocates all replacements before releasing old resources so OOM preserves prior state.
pub fn onSwapchainRecreated(
    self: *Self,
    device: *const Device,
    extent: vk.Extent2D,
) SwapchainError!void {
    assert(device.surface != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);

    const required_tiles = tileCountForScreen(extent);
    const needs_tile_buffer = required_tiles > self.tile_capacity;
    const required_shadow_extent = shadowMaskExtentForScreen(extent);
    const needs_shadow_image = required_shadow_extent.width != self.shadow_mask_image.width or
        required_shadow_extent.height != self.shadow_mask_image.height;
    if (!needs_tile_buffer and !needs_shadow_image) return;

    var replacement_tiles: ?DeviceBuffer = if (needs_tile_buffer) blk: {
        const size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, required_tiles) * @sizeOf(PointLightTileMask);
        break :blk try DeviceBuffer.init(device, size_bytes, .{ .storage_buffer = true });
    } else null;
    errdefer if (replacement_tiles) |*buffer| buffer.deinit(device);

    const replacement_shadow: ?GPUImage = if (needs_shadow_image)
        try createShadowMaskImage(device, required_shadow_extent)
    else
        null;

    if (replacement_tiles) |buffer| {
        self.tile_mask_buffer.deinit(device);
        self.tile_mask_buffer = buffer;
        self.tile_capacity = required_tiles;
        self.tile_mask_buffer.logSummary("3D point light Hi-Z tile mask SSBO");
    }
    if (replacement_shadow) |image| {
        self.shadow_mask_image.deinit(device);
        self.shadow_mask_image = image;
        self.shadow_mask_image.logSummary("3D point light half-res shadow mask");
    }
}

/// Uploads visible point lights (with precomputed view-space centers) and frame uniforms into
/// `inputs.frame_index`'s host buffers. Returns the uploaded counts so callers can skip both the
/// compute/graphics passes and the GPU timestamp query when zero lights are visible.
pub fn preparePass(self: *Self, inputs: *const PrepareInputs) PreparedPass {
    assert(inputs.extent.width > 0);
    assert(inputs.extent.height > 0);
    assert(inputs.tile_extent.width > 0);
    assert(inputs.tile_extent.height > 0);
    assert(inputs.frame_index < frames_in_flight_max);
    assert(inputs.occluder_thickness_meters > 0.0);
    assert(inputs.unshadowed_lights.len <= unshadowed_capacity_max);
    assert(inputs.shadowed_lights.len <= shadowed_capacity_max);
    const tile_count: u64 = @as(u64, inputs.tile_extent.width) *
        @as(u64, inputs.tile_extent.height);
    assert(tile_count <= self.tile_capacity);
    const shadow_extent = shadowMaskExtentForScreen(inputs.extent);
    assert(shadow_extent.width == self.shadow_mask_image.width);
    assert(shadow_extent.height == self.shadow_mask_image.height);

    const total_requested = inputs.unshadowed_lights.len + inputs.shadowed_lights.len;
    if (total_requested == 0) return .{};
    assert(total_requested <= self.light_capacity);

    const light_buffer = &self.light_buffers[@as(usize, inputs.frame_index)];
    const gpu_lights = light_buffer.mappedSlice(GPUPointLight, self.light_capacity);

    const unshadowed_count: u32 = @intCast(inputs.unshadowed_lights.len);
    for (inputs.unshadowed_lights, 0..) |entry, index| {
        gpu_lights[index] = makeGPUPointLight(inputs.view.view_matrix, entry.light);
    }

    const shadowed_count: u32 = @intCast(inputs.shadowed_lights.len);
    for (inputs.shadowed_lights, 0..) |entry, index| {
        gpu_lights[@as(usize, unshadowed_count) + index] =
            makeGPUPointLight(inputs.view.view_matrix, entry.light);
    }

    const uniform_buffer = &self.uniform_buffers[@as(usize, inputs.frame_index)];
    const uniform_slice = uniform_buffer.mappedSlice(PointLightFrameUniforms, 1);
    uniform_slice[0] = .{
        .view_matrix = inputs.view.view_matrix,
        .inverse_view_matrix = inputs.view.view_matrix.inverseRigidView(
            inputs.view.camera_position,
        ),
        .projection_matrix = inputs.view.projection_matrix,
        .camera_position = inputs.view.camera_position.toArray(),
        .occluder_thickness = inputs.occluder_thickness_meters,
        .screen_extent = .{ inputs.extent.width, inputs.extent.height },
        .tile_extent = .{ inputs.tile_extent.width, inputs.tile_extent.height },
        .shadow_mask_extent = .{ shadow_extent.width, shadow_extent.height },
        .unshadowed_count = unshadowed_count,
        .shadowed_count = shadowed_count,
        .tile_hiz_mip = inputs.tile_hiz_mip,
        .hiz_mip_max = inputs.hiz_mip_max,
        .is_orthographic = @intFromBool(inputs.view.projection == .orthographic),
    };

    return .{
        .unshadowed_count = unshadowed_count,
        .shadowed_count = shadowed_count,
    };
}

/// Dispatches Hi-Z tile culling (`cullTilesMain`) and records the single-fullscreen-triangle
/// additive lighting pass onto `hdr_image`.
pub fn recordPass(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    prepared: PreparedPass,
    inputs: *const RecordInputs,
) void {
    assert(inputs.hdr_image.image != .null);
    assert(inputs.hiz_view != .null);
    assert(inputs.normal_roughness_view != .null);
    assert(inputs.albedo_ao_view != .null);
    assert(inputs.metallic_view != .null);
    assert(inputs.extent.width > 0);
    assert(inputs.extent.height > 0);
    assert(inputs.tile_extent.width > 0);
    assert(inputs.tile_extent.height > 0);
    assert(inputs.frame_index < frames_in_flight_max);
    assert(prepared.totalCount() > 0);
    assert(prepared.totalCount() <= self.light_capacity);

    const uniform_buffer = &self.uniform_buffers[@as(usize, inputs.frame_index)];
    const light_buffer = &self.light_buffers[@as(usize, inputs.frame_index)];
    const vk_device = device.vk_device;

    const uniform_buffer_info = vk.DescriptorBufferInfo{
        .buffer = uniform_buffer.handle,
        .offset = 0,
        .range = @sizeOf(PointLightFrameUniforms),
    };
    const light_buffer_info = vk.DescriptorBufferInfo{
        .buffer = light_buffer.handle,
        .offset = 0,
        .range = light_buffer.size_bytes,
    };
    const tile_mask_buffer_info = vk.DescriptorBufferInfo{
        .buffer = self.tile_mask_buffer.handle,
        .offset = 0,
        .range = self.tile_mask_buffer.size_bytes,
    };
    const hiz_info = readImageInfo(inputs.hiz_view);
    const normal_roughness_info = readImageInfo(inputs.normal_roughness_view);
    const albedo_ao_info = readImageInfo(inputs.albedo_ao_view);
    const metallic_info = readImageInfo(inputs.metallic_view);

    // Serialize `tile_mask_buffer` writes against prior-frame reads (WAR hazard).
    const pre_cull_buffer_barriers = [_]vk.BufferMemoryBarrier2{.{
        .src_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
        .src_access_mask = .{},
        .dst_stage_mask = .{ .compute_shader = true },
        .dst_access_mask = .{ .shader_storage_write = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .buffer = self.tile_mask_buffer.handle,
        .offset = 0,
        .size = vk.WHOLE_SIZE,
    }};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .buffer_memory_barrier_count = pre_cull_buffer_barriers.len,
        .p_buffer_memory_barriers = &pre_cull_buffer_barriers,
    });

    // --- 1. Hi-Z tile culling (compute, 1 thread per mip-3 8x8 tile) ---
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.cull_handle);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.cull_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
            bufferDescriptorWrite(1, .storage_buffer, &light_buffer_info),
            imageDescriptorWrite(2, .sampled_image, &hiz_info),
            bufferDescriptorWrite(3, .storage_buffer, &tile_mask_buffer_info),
        },
    );
    const groups_x = @divCeil(inputs.tile_extent.width, cull_workgroup_size);
    const groups_y = @divCeil(inputs.tile_extent.height, cull_workgroup_size);
    assert(groups_x > 0);
    assert(groups_y > 0);
    vk_device.cmdDispatch(command_buffer, groups_x, groups_y, 1);

    // --- 2. Half-resolution 4-channel shadow mask (compute) ---
    if (prepared.shadowed_count > 0) {
        const shadow_extent = shadowMaskExtentForScreen(inputs.extent);
        assert(shadow_extent.width == self.shadow_mask_image.width);
        assert(shadow_extent.height == self.shadow_mask_image.height);

        const pre_shadow_buffer_barriers = [_]vk.BufferMemoryBarrier2{.{
            .src_stage_mask = .{ .compute_shader = true },
            .src_access_mask = .{ .shader_storage_write = true },
            .dst_stage_mask = .{ .compute_shader = true },
            .dst_access_mask = .{ .shader_storage_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = self.tile_mask_buffer.handle,
            .offset = 0,
            .size = vk.WHOLE_SIZE,
        }};
        const pre_shadow_image_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(
            self.shadow_mask_image.image,
            .{
                .source_stage_mask = .{ .fragment_shader = true },
                .source_access_mask = .{},
                .target_stage_mask = .{ .compute_shader = true },
                .target_access_mask = .{ .shader_storage_write = true },
                .old_layout = .undefined,
                .new_layout = .general,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .buffer_memory_barrier_count = pre_shadow_buffer_barriers.len,
            .p_buffer_memory_barriers = &pre_shadow_buffer_barriers,
            .image_memory_barrier_count = pre_shadow_image_barriers.len,
            .p_image_memory_barriers = &pre_shadow_image_barriers,
        });

        const shadow_mask_write_info = storageImageInfo(self.shadow_mask_image.view);
        vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.trace_shadows_handle);
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.trace_shadows_layout,
            0,
            &.{
                bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
                bufferDescriptorWrite(1, .storage_buffer, &light_buffer_info),
                imageDescriptorWrite(2, .sampled_image, &hiz_info),
                bufferDescriptorWrite(4, .storage_buffer, &tile_mask_buffer_info),
                imageDescriptorWrite(5, .sampled_image, &normal_roughness_info),
                imageDescriptorWrite(8, .storage_image, &shadow_mask_write_info),
            },
        );
        const shadow_groups_x = @divCeil(shadow_extent.width, shadow_workgroup_size);
        const shadow_groups_y = @divCeil(shadow_extent.height, shadow_workgroup_size);
        assert(shadow_groups_x > 0);
        assert(shadow_groups_y > 0);
        vk_device.cmdDispatch(command_buffer, shadow_groups_x, shadow_groups_y, 1);
    }

    // Publish mesh color writes for additive blending (`hdr_image` remains in
    // `.color_attachment_optimal`), tile masks, and the half-res shadow mask for shading.
    const pre_shade_memory_barriers = [_]vk.MemoryBarrier2{.{
        .src_stage_mask = .{ .color_attachment_output = true },
        .src_access_mask = .{ .color_attachment_write = true },
        .dst_stage_mask = .{ .color_attachment_output = true },
        .dst_access_mask = .{
            .color_attachment_read = true,
            .color_attachment_write = true,
        },
    }};
    const pre_shade_buffer_barriers = [_]vk.BufferMemoryBarrier2{.{
        .src_stage_mask = .{ .compute_shader = true },
        .src_access_mask = .{ .shader_storage_write = true },
        .dst_stage_mask = .{ .fragment_shader = true },
        .dst_access_mask = .{ .shader_storage_read = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .buffer = self.tile_mask_buffer.handle,
        .offset = 0,
        .size = vk.WHOLE_SIZE,
    }};
    const pre_shade_image_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(
        self.shadow_mask_image.image,
        .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{ .shader_storage_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .general,
            .new_layout = .shader_read_only_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .memory_barrier_count = pre_shade_memory_barriers.len,
        .p_memory_barriers = &pre_shade_memory_barriers,
        .buffer_memory_barrier_count = pre_shade_buffer_barriers.len,
        .p_buffer_memory_barriers = &pre_shade_buffer_barriers,
        .image_memory_barrier_count = if (prepared.shadowed_count > 0)
            pre_shade_image_barriers.len
        else
            0,
        .p_image_memory_barriers = &pre_shade_image_barriers,
    });

    // --- 3. Additive fullscreen lighting pass (single pure-ALU draw) ---
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = inputs.hdr_image.view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .load,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = inputs.extent },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
    });

    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(inputs.extent.width),
        .height = @floatFromInt(inputs.extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    const scissor = vk.Rect2D{ .offset = .{ .x = 0, .y = 0 }, .extent = inputs.extent };
    // When 0 shadowed lights ran, bind an already-transitioned float4 view on binding 9 (unread
    // because `shadowed_count == 0`) so validation never sees `.undefined` on Frame 0.
    const shadow_mask_read_info = readImageInfo(if (prepared.shadowed_count > 0)
        self.shadow_mask_image.view
    else
        inputs.normal_roughness_view);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .graphics,
        self.pipelines.shade_layout,
        0,
        &.{
            bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
            bufferDescriptorWrite(1, .storage_buffer, &light_buffer_info),
            imageDescriptorWrite(2, .sampled_image, &hiz_info),
            bufferDescriptorWrite(4, .storage_buffer, &tile_mask_buffer_info),
            imageDescriptorWrite(5, .sampled_image, &normal_roughness_info),
            imageDescriptorWrite(6, .sampled_image, &albedo_ao_info),
            imageDescriptorWrite(7, .sampled_image, &metallic_info),
            imageDescriptorWrite(9, .sampled_image, &shadow_mask_read_info),
        },
    );
    vk_device.cmdBindPipeline(command_buffer, .graphics, self.pipelines.shade_handle);
    vk_device.cmdDraw(command_buffer, fullscreen_triangle_vertex_count, 1, 0, 0);
    vk_device.cmdEndRendering(command_buffer);
}

/// Computes the half-resolution shadow-mask extent matching `ceil(extent / 2)` so every odd screen
/// pixel has an enclosing 2x2 bilateral neighborhood without clipping the bottom/right edge.
pub fn shadowMaskExtentForScreen(extent: vk.Extent2D) vk.Extent2D {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return .{
        .width = @max(1, @divCeil(extent.width, 2)),
        .height = @max(1, @divCeil(extent.height, 2)),
    };
}

fn createShadowMaskImage(device: *const Device, extent: vk.Extent2D) GPUImage.InitError!GPUImage {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return GPUImage.init(device, .{
        .width = extent.width,
        .height = extent.height,
        .mip_levels = 1,
        .format = shadow_mask_format,
        .usage = .{ .storage = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
}

/// Computes the Hi-Z tile grid extent matching `HiZPyramid`'s `min(tile_hiz_mip_target, mip_count
/// - 1)` mip so `PointLights` allocates an exact-fit device-local tile-mask buffer.
pub fn tileExtentForScreen(extent: vk.Extent2D) vk.Extent2D {
    assert(extent.width > 0);
    assert(extent.height > 0);
    const mip_count = GPUImage.calculateMipLevels(extent.width, extent.height);
    assert(mip_count >= 1);
    const mip = @min(tile_hiz_mip_target, mip_count - 1);
    const shift: u5 = @intCast(mip);
    return .{
        .width = @max(1, extent.width >> shift),
        .height = @max(1, extent.height >> shift),
    };
}

fn tileCountForScreen(extent: vk.Extent2D) u32 {
    const tiles = tileExtentForScreen(extent);
    const total: u64 = @as(u64, tiles.width) * @as(u64, tiles.height);
    assert(total >= 1);
    assert(total <= std.math.maxInt(u32));
    return @intCast(total);
}

/// Far beyond any level, yet finite so the shader's fade never computes with infinities.
const unbounded_room: Renderer.PointLight3D.RoomBounds = .{
    .min_x = -1.0e9,
    .min_z = -1.0e9,
    .max_x = 1.0e9,
    .max_z = 1.0e9,
};

fn makeGPUPointLight(view_matrix: Mat4, light: Renderer.PointLight3D) GPUPointLight {
    assert(light.radius > 0.0);
    const radius_sq = light.radius * light.radius;
    assert(radius_sq > 0.0);
    const view_pos = view_matrix.mulVec4(.{
        light.position.x,
        light.position.y,
        light.position.z,
        1.0,
    });
    // A shadowed light already stops at walls, and should spill through doorways.
    const room: Renderer.PointLight3D.RoomBounds = if (light.cast_shadows)
        unbounded_room
    else
        light.room orelse unbounded_room;
    return .{
        .position = light.position.toArray(),
        .is_fill = @intFromBool(light.mode == .fill),
        .radiance = .{
            light.color.x * light.intensity,
            light.color.y * light.intensity,
            light.color.z * light.intensity,
        },
        .inv_radius_sq = 1.0 / radius_sq,
        .view_position = .{ view_pos[0], view_pos[1], view_pos[2] },
        .radius_sq = radius_sq,
        .room_min_xz = .{ room.min_x, room.min_z },
        .room_max_xz = .{ room.max_x, room.max_z },
    };
}

const PointLightPipelines = struct {
    cull_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    cull_layout: vk.PipelineLayout = .null,
    cull_handle: vk.Pipeline = .null,
    trace_shadows_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    trace_shadows_layout: vk.PipelineLayout = .null,
    trace_shadows_handle: vk.Pipeline = .null,
    shade_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    shade_layout: vk.PipelineLayout = .null,
    shade_handle: vk.Pipeline = .null,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateComputePipelinesError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        device: *const Device,
        hdr_format: vk.Format,
    ) PointLightPipelines.InitError!PointLightPipelines {
        assert(hdr_format != .undefined);
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = shader_bytes.len,
            .p_code = @ptrCast(&shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        // --- Compute pipeline: Hi-Z tile culling (`cullTilesMain`) ---
        const cull_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .uniform_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 3,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
        };
        const cull_descriptor_set_layout = try vk_device.createDescriptorSetLayout(
            logical_device,
            &.{
                .flags = .{ .push_descriptor = true },
                .binding_count = cull_bindings.len,
                .p_bindings = &cull_bindings,
            },
            null,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            cull_descriptor_set_layout,
            null,
        );

        const cull_set_layouts = [_]vk.DescriptorSetLayout{cull_descriptor_set_layout};
        const cull_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = cull_set_layouts.len,
            .p_set_layouts = &cull_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, cull_layout, null);

        const cull_infos = [_]vk.ComputePipelineCreateInfo{.{
            .stage = .{
                .stage = .{ .compute = true },
                .module = shader_module,
                .p_name = "cullTilesMain",
            },
            .layout = cull_layout,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        }};
        var cull_pipelines = [_]vk.Pipeline{.null};
        const cull_result = try vk_device.createComputePipelines(
            logical_device,
            .null,
            &cull_infos,
            null,
            &cull_pipelines,
        );
        assert(cull_result == .success);
        assert(cull_pipelines[0] != .null);
        errdefer vk_device.destroyPipeline(logical_device, cull_pipelines[0], null);

        // --- Compute pipeline: half-res 4-channel shadow mask (`traceShadowsMain`) ---
        const trace_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .uniform_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 4,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 5,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 8,
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
        };
        const trace_descriptor_set_layout = try vk_device.createDescriptorSetLayout(
            logical_device,
            &.{
                .flags = .{ .push_descriptor = true },
                .binding_count = trace_bindings.len,
                .p_bindings = &trace_bindings,
            },
            null,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            trace_descriptor_set_layout,
            null,
        );

        const trace_set_layouts = [_]vk.DescriptorSetLayout{trace_descriptor_set_layout};
        const trace_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = trace_set_layouts.len,
            .p_set_layouts = &trace_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, trace_layout, null);

        const trace_infos = [_]vk.ComputePipelineCreateInfo{.{
            .stage = .{
                .stage = .{ .compute = true },
                .module = shader_module,
                .p_name = "traceShadowsMain",
            },
            .layout = trace_layout,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        }};
        var trace_pipelines = [_]vk.Pipeline{.null};
        const trace_result = try vk_device.createComputePipelines(
            logical_device,
            .null,
            &trace_infos,
            null,
            &trace_pipelines,
        );
        assert(trace_result == .success);
        assert(trace_pipelines[0] != .null);
        errdefer vk_device.destroyPipeline(logical_device, trace_pipelines[0], null);

        // --- Graphics pipeline: single-pass additive shade ---
        const shade_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .uniform_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 4,
                .descriptor_type = .storage_buffer,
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
                .descriptor_type = .sampled_image,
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
                .binding = 9,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
        };
        const shade_descriptor_set_layout = try vk_device.createDescriptorSetLayout(
            logical_device,
            &.{
                .flags = .{ .push_descriptor = true },
                .binding_count = shade_bindings.len,
                .p_bindings = &shade_bindings,
            },
            null,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            shade_descriptor_set_layout,
            null,
        );

        const shade_set_layouts = [_]vk.DescriptorSetLayout{shade_descriptor_set_layout};
        const shade_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = shade_set_layouts.len,
            .p_set_layouts = &shade_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, shade_layout, null);

        const shade_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "shadeVertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "shadeFragmentMain",
            },
        };
        const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = 0,
            .p_vertex_binding_descriptions = null,
            .vertex_attribute_description_count = 0,
            .p_vertex_attribute_descriptions = null,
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
        // Additive RGB blend preserves existing direct sun + emissive radiance and alpha.
        const color_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .true,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .one,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .zero,
            .dst_alpha_blend_factor = .one,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = false },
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
                .stage_count = shade_stages.len,
                .p_stages = &shade_stages,
                .p_vertex_input_state = &vertex_input_state,
                .p_input_assembly_state = &input_assembly_state,
                .p_viewport_state = &viewport_state,
                .p_rasterization_state = &rasterization_state,
                .p_multisample_state = &multisample_state,
                .p_color_blend_state = &color_blend_state,
                .p_dynamic_state = &dynamic_state,
                .layout = shade_layout,
                .render_pass = .null,
                .subpass = 0,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            },
        };
        var graphics_pipelines = [_]vk.Pipeline{.null};
        const graphics_result = try vk_device.createGraphicsPipelines(
            logical_device,
            .null,
            &graphics_infos,
            null,
            &graphics_pipelines,
        );
        assert(graphics_result == .success);
        assert(graphics_pipelines[0] != .null);

        return .{
            .cull_descriptor_set_layout = cull_descriptor_set_layout,
            .cull_layout = cull_layout,
            .cull_handle = cull_pipelines[0],
            .trace_shadows_descriptor_set_layout = trace_descriptor_set_layout,
            .trace_shadows_layout = trace_layout,
            .trace_shadows_handle = trace_pipelines[0],
            .shade_descriptor_set_layout = shade_descriptor_set_layout,
            .shade_layout = shade_layout,
            .shade_handle = graphics_pipelines[0],
        };
    }

    fn deinit(self: *PointLightPipelines, device: *const Device) void {
        assert(self.cull_handle != .null);
        assert(self.cull_layout != .null);
        assert(self.cull_descriptor_set_layout != .null);
        assert(self.trace_shadows_handle != .null);
        assert(self.trace_shadows_layout != .null);
        assert(self.trace_shadows_descriptor_set_layout != .null);
        assert(self.shade_handle != .null);
        assert(self.shade_layout != .null);
        assert(self.shade_descriptor_set_layout != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyPipeline(logical_device, self.shade_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.shade_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.shade_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipeline(logical_device, self.trace_shadows_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.trace_shadows_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.trace_shadows_descriptor_set_layout,
            null,
        );
        vk_device.destroyPipeline(logical_device, self.cull_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.cull_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.cull_descriptor_set_layout,
            null,
        );
        self.* = .{};
    }
};

test "tileExtentForScreen and shadowMaskExtentForScreen match Hi-Z mip-3 and half-res bounds" {
    try std.testing.expectEqual(
        vk.Extent2D{ .width = 160, .height = 90 },
        tileExtentForScreen(.{ .width = 1280, .height = 720 }),
    );
    try std.testing.expectEqual(
        vk.Extent2D{ .width = 213, .height = 138 },
        tileExtentForScreen(.{ .width = 1710, .height = 1107 }),
    );
    try std.testing.expectEqual(
        vk.Extent2D{ .width = 1, .height = 1 },
        tileExtentForScreen(.{ .width = 4, .height = 4 }),
    );
    try std.testing.expectEqual(
        vk.Extent2D{ .width = 640, .height = 360 },
        shadowMaskExtentForScreen(.{ .width = 1280, .height = 720 }),
    );
    try std.testing.expectEqual(
        vk.Extent2D{ .width = 855, .height = 554 },
        shadowMaskExtentForScreen(.{ .width = 1710, .height = 1107 }),
    );
}

test "ARPG dungeon camera accepts hero and courtyard torch lights and computes view positions" {
    const Quaternion = @import("../math.zig").Quaternion;
    const PerspectiveCamera = @import("../camera.zig").PerspectiveCamera;

    const yaw = std.math.degreesToRadians(@as(f32, 35.0));
    const pitch = std.math.degreesToRadians(@as(f32, 50.0));
    const distance: f32 = 18.5;
    const target = Vec3.init(0.0, 0.0, 1.2);
    const cos_pitch = @cos(pitch);
    const eye = target.add(Vec3.init(
        cos_pitch * @sin(yaw) * distance,
        @sin(pitch) * distance,
        cos_pitch * @cos(yaw) * distance,
    ));
    const cam: PerspectiveCamera = .{
        .position = eye,
        .rotation = Quaternion.lookAt(eye, target, Vec3.unit_y),
        .field_of_view_y_radians = std.math.degreesToRadians(@as(f32, 38.0)),
        .clip_near = 0.5,
        .clip_far = 85.0,
    };
    const view = cam.view3D(1710.0 / 1107.0);

    var draws: [4]Renderer.DrawCommand3D = undefined;
    var skinned_draws: [4]Renderer.SkinnedDrawCommand3D = undefined;
    var materials: [4]Renderer.Material = undefined;
    var joint_matrices: [16]Mat4 = undefined;
    var skin_poses: [4]Renderer.SkinPoseSpan = undefined;
    var unshadowed: [128]PointLightEntry = undefined;
    var shadowed: [16]PointLightEntry = undefined;
    var overlay: Renderer.CommandBuffer = .{
        .commands = try std.ArrayList(Renderer.Command).initCapacity(std.testing.allocator, 4),
    };
    defer overlay.commands.deinit(std.testing.allocator);

    var cb: Renderer.CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
        .unshadowed_point_lights = &unshadowed,
        .shadowed_point_lights = &shadowed,
    };
    cb.reset(1710, 1107, .black, view, &.{}, &.{}, &overlay);
    const hero_light: Renderer.PointLight3D = .{
        .position = Vec3.init(0.0, 2.40, 1.2),
        .color = Vec3.init(1.0, 0.92, 0.80),
        .intensity = 2.6,
        .radius = 7.5,
        .mode = .fill,
        .priority = 200,
    };
    cb.pushPointLight(hero_light);
    cb.pushPointLight(.{
        .position = Vec3.init(-6.30, 1.90, -3.6),
        .color = Vec3.init(1.0, 0.56, 0.18),
        .intensity = 3.6,
        .radius = 6.8,
        .cast_shadows = true,
    });
    try std.testing.expectEqual(@as(usize, 1), cb.unshadowedPointLightSlice().len);
    try std.testing.expectEqual(@as(usize, 1), cb.shadowedPointLightSlice().len);
    const gpu_hero = makeGPUPointLight(view.view_matrix, hero_light);
    try std.testing.expect(gpu_hero.view_position[2] < -10.0);
    try std.testing.expectEqual(@as(u32, 1), gpu_hero.is_fill);
    try std.testing.expectEqual(
        @as(u32, 0),
        makeGPUPointLight(view.view_matrix, cb.shadowedPointLightSlice()[0].light).is_fill,
    );
    try std.testing.expectApproxEqAbs(@as(f32, 56.25), gpu_hero.radius_sq, 1e-4);

    // The room clips the light only while it has no shadow slot.
    var torch = cb.shadowedPointLightSlice()[0].light;
    torch.room = .{ .min_x = -7.0, .min_z = -6.0, .max_x = 7.0, .max_z = 6.0 };
    try std.testing.expectEqual(
        [2]f32{ unbounded_room.min_x, unbounded_room.min_z },
        makeGPUPointLight(view.view_matrix, torch).room_min_xz,
    );
    torch.cast_shadows = false;
    const gpu_torch = makeGPUPointLight(view.view_matrix, torch);
    try std.testing.expectEqual([2]f32{ -7.0, -6.0 }, gpu_torch.room_min_xz);
    try std.testing.expectEqual([2]f32{ 7.0, 6.0 }, gpu_torch.room_max_xz);
}
