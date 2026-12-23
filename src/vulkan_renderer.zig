const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const vk = @import("vulkan");

const profile = @import("profiling.zig");
const tracer = @import("stdx/tracer.zig");
const Bitmap = @import("bitmap.zig");
const Color = @import("types.zig").Color;
const Platform = @import("platform.zig");
const Renderer = @import("renderer.zig");
const math = @import("math.zig");
const glb = @import("stdx/glb.zig");
const png = @import("stdx/png.zig");

const Device = @import("vulkan/device.zig");
const swapchain_module = @import("vulkan/swapchain.zig");
const SurfaceSupport = swapchain_module.SurfaceSupport;
const Swapchain = swapchain_module.Swapchain;
const RetiredSwapchains = swapchain_module.RetiredSwapchains;
const resources = @import("vulkan/resources.zig");
const HostBuffer = resources.HostBuffer;
const GPUImage = resources.GPUImage;
const TransferContext = resources.TransferContext;
const QuadSamplers = resources.QuadSamplers;
const TextureTable = resources.TextureTable;
const makeColorImageBarrier = resources.makeColorImageBarrier;
const Scene3D = @import("vulkan/scene_3d.zig");
const ShadowMap = @import("vulkan/shadow_map.zig");
const CharacterMap = @import("vulkan/character_map.zig");
const PlayerShadowMap = @import("vulkan/player_shadow_map.zig");
const HiZPyramid = @import("vulkan/hiz.zig");
const PointLights = @import("vulkan/point_lights.zig");
const HeightMap = @import("height_map.zig");
const RadianceCascades = @import("vulkan/radiance_cascades.zig");
const PostProcess = @import("vulkan/post_process.zig");
const gpu_timestamps = @import("vulkan/gpu_timestamps.zig");
const GPUTimestamps = gpu_timestamps.GPUTimestamps;
const GPUTimings = gpu_timestamps.GPUTimings;

const Self = @This();

device: Device,
transfer: TransferContext,
swapchain_config: Swapchain.Config,
swapchain: Swapchain,
retired_swapchains: RetiredSwapchains,
quad_pipeline: QuadPipeline,
samplers: QuadSamplers,
textures: TextureTable,
frames: [FrameSync.count_max]FrameSync,
pipeline_3d: ?Pipeline3D,
command_buffer: Renderer.CommandBuffer,
platform: *Platform,
draw_count_max: u32,
frame_index: u32,
completed_frame_count: u64,
qpc_frequency: u64,
last_gpu_work_ns: ?u64,
last_gpu_pass_timings_3d: ?Renderer.GPUPassTimings3D,
gpu_timing_mode: Renderer.GPUTimingMode,
swapchain_needs_recreate: bool,
last_frame_stats: Renderer.DrawStats,
last_frame_stats_3d: Renderer.DrawStats3D,

pub const Config = struct {
    common: Renderer.CommonConfig = .{},
    platform: *Platform,
    application_name: [:0]const u8 = "zfracture",
    preferred_present_mode: vk.PresentModeKHR = .fifo_khr,
    enable_validation: bool = (builtin.mode == .debug),
    /// Changeable at runtime via `setGPUTimingMode`.
    gpu_timing_mode: Renderer.GPUTimingMode = .off,
    /// Null disables 3D pipeline, depth attachment, and mega-buffer allocations.
    scene_3d: ?Renderer.Scene3DConfig = null,
};

const quad_shader_bytes align(@alignOf(u32)) = @embedFile("quad_shader").*;
const quad_vertex_count: u32 = 6;
const frontend_command_headroom: u32 = 4096;
const push_constant_size_max: u32 = 128;

// Scalar-layout match for `struct GpuQuad` in `assets/shaders/quad.slang`.
const GpuQuad = extern struct {
    origin_x: f32,
    origin_y: f32,
    width: f32,
    height: f32,
    right_x: f32,
    right_y: f32,
    color_r: f32,
    color_g: f32,
    color_b: f32,
    color_a: f32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_max_x: f32,
    uv_max_y: f32,
    inv_texture_width: f32,
    inv_texture_height: f32,
    texture_index: u32,
    sampler_index: u32,
};

// Scalar-layout match for `struct QuadPushConstants` in `assets/shaders/quad.slang`.
const QuadPushConstants = extern struct {
    camera_x: f32,
    camera_y: f32,
    meters_per_pixel: f32,
    viewport_center_x: f32,
    viewport_center_y: f32,
    framebuffer_width: f32,
    framebuffer_height: f32,
};

comptime {
    assert(quad_shader_bytes.len > 0);
    assert(quad_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(GpuQuad) == 72);
    assert(@offsetOf(GpuQuad, "inv_texture_width") == 56);
    assert(@offsetOf(GpuQuad, "inv_texture_height") == 60);
    assert(@offsetOf(GpuQuad, "texture_index") == 64);
    assert(@offsetOf(GpuQuad, "sampler_index") == 68);
    assert(@sizeOf(QuadPushConstants) == 28);
    assert(@sizeOf(QuadPushConstants) <= push_constant_size_max);
    assert(RetiredSwapchains.retire_delay_frames >= FrameSync.count_max + 2);
    assert(FrameSync.count_max == TextureTable.frames_in_flight_max);
    assert(FrameSync.count_max == Scene3D.frames_in_flight_max);
    assert(FrameSync.count_max == PointLights.frames_in_flight_max);
    assert(FrameSync.count_max == RadianceCascades.frames_in_flight_max);
    Renderer.assertBackendApi(Self);
}

pub fn init(self: *Self, gpa: std.mem.Allocator, config: Config) !void {
    if (config.common.draw_count_max == 0 or
        config.common.draw_count_max > Renderer.CommonConfig.draw_count_limit)
    {
        return error.InvalidDrawCountMax;
    }
    const draw_count_max = config.common.draw_count_max;
    const quad_buffer_size_bytes: vk.DeviceSize = @as(vk.DeviceSize, draw_count_max) *
        @sizeOf(GpuQuad);
    const frontend_command_capacity: usize = @as(usize, draw_count_max) + frontend_command_headroom;

    var device = try Device.init(.{
        .platform = config.platform,
        .application_name = config.application_name,
        .enable_validation = config.enable_validation,
    });
    errdefer device.deinit();

    var transfer = try TransferContext.init(&device);
    errdefer transfer.deinit(&device);

    const surface_support = try SurfaceSupport.query(
        device.vk_instance,
        device.selected_device.handle,
        device.surface,
    );
    surface_support.logDetails();

    const swapchain_config: Swapchain.Config = .{
        .physical_device = device.selected_device.handle,
        .logical_device = device.logical_device,
        .surface = device.surface,
        .graphics_queue_family = device.selected_device.graphics_queue_family,
        .present_queue_family = device.selected_device.present_queue_family,
        .drawable_size = config.platform.drawableSize(),
        .preferred_present_mode = config.preferred_present_mode,
        .image_usage = .{ .color_attachment = true },
        .enable_present_fences = device.selected_device.swapchain_maintenance_1 != .none,
    };

    var swapchain = try Swapchain.init(device.vk_instance, device.vk_device, swapchain_config);
    errdefer swapchain.deinit(device.vk_device, device.logical_device);

    var frames = try FrameSync.initAll(&device, quad_buffer_size_bytes);
    errdefer FrameSync.deinitAll(&device, &frames);

    var samplers = try QuadSamplers.init(&device);
    errdefer samplers.deinit(&device);

    const extra_texture_slots: u32 = if (config.scene_3d) |scene_config|
        std.math.add(
            u32,
            Scene3D.builtin_texture_count,
            scene_config.texture_capacity,
        ) catch return error.InvalidScene3DConfig
    else
        0;
    const texture_slot_capacity = std.math.add(
        u32,
        TextureTable.default_slot_capacity,
        extra_texture_slots,
    ) catch return error.InvalidScene3DConfig;

    var textures = try TextureTable.init(
        gpa,
        &device,
        &transfer,
        texture_slot_capacity,
        config.common.missing_texture_color,
    );
    errdefer textures.deinit(gpa, &device);

    var quad_pipeline = try QuadPipeline.init(
        device.vk_device,
        device.logical_device,
        swapchain.surface_format.format,
        textures.bindless_set_layout,
    );
    errdefer quad_pipeline.deinit(device.vk_device, device.logical_device);

    var pipeline_3d: ?Pipeline3D = if (config.scene_3d) |scene_config| blk: {
        var scene = try Scene3D.init(
            gpa,
            &device,
            &transfer,
            &textures,
            PostProcess.hdr_format,
            swapchain.extent,
            scene_config,
        );
        errdefer scene.deinit(gpa, &device);
        // Protect built-in 3D fallback slots uploaded during `Scene3D.init` from hot-swap writes.
        textures.markCurrentSlotsImmutable();

        var shadow_map = try ShadowMap.init(&device);
        errdefer shadow_map.deinit(&device);

        var hiz = try HiZPyramid.init(&device, swapchain.extent);
        errdefer hiz.deinit(&device);

        if (scene_config.unshadowed_point_light_capacity > PointLights.unshadowed_capacity_max or
            scene_config.shadowed_point_light_capacity > PointLights.shadowed_capacity_max)
        {
            return error.InvalidScene3DConfig;
        }
        // Both capacities were just checked against small limits. The extra one is the character
        // light.
        const total_point_light_capacity = scene_config.unshadowed_point_light_capacity +
            scene_config.shadowed_point_light_capacity + 1;
        var point_lights = try PointLights.init(
            &device,
            PostProcess.hdr_format,
            swapchain.extent,
            total_point_light_capacity,
        );
        errdefer point_lights.deinit(&device);

        var radiance_cascades = try RadianceCascades.init(
            &device,
            PostProcess.hdr_format,
            swapchain.extent,
        );
        errdefer radiance_cascades.deinit(&device);

        const post_process = try PostProcess.init(
            &device,
            swapchain.surface_format.format,
            swapchain.extent,
        );
        break :blk .{
            .scene = scene,
            .shadow_map = shadow_map,
            .hiz = hiz,
            .point_lights = point_lights,
            .radiance_cascades = radiance_cascades,
            .post_process = post_process,
            .render_extent = swapchain.extent,
        };
    } else null;
    errdefer if (pipeline_3d) |*pipeline| {
        pipeline.post_process.deinit(&device);
        pipeline.radiance_cascades.deinit(&device);
        pipeline.point_lights.deinit(&device);
        pipeline.hiz.deinit(&device);
        pipeline.shadow_map.deinit(&device);
        pipeline.scene.deinit(gpa, &device);
    };

    var frontend_commands = try std.ArrayList(Renderer.Command).initCapacity(
        gpa,
        frontend_command_capacity,
    );
    errdefer frontend_commands.deinit(gpa);

    const qpc_frequency = tracer.queryPerformanceFrequency();
    assert(qpc_frequency > 0);

    self.* = .{
        .device = device,
        .transfer = transfer,
        .swapchain_config = swapchain_config,
        .swapchain = swapchain,
        .retired_swapchains = .{},
        .quad_pipeline = quad_pipeline,
        .samplers = samplers,
        .textures = textures,
        .frames = frames,
        .pipeline_3d = pipeline_3d,
        .command_buffer = .{ .commands = frontend_commands },
        .platform = config.platform,
        .draw_count_max = draw_count_max,
        .frame_index = 0,
        .completed_frame_count = 0,
        .qpc_frequency = qpc_frequency,
        .last_gpu_work_ns = null,
        .last_gpu_pass_timings_3d = null,
        .gpu_timing_mode = config.gpu_timing_mode,
        .swapchain_needs_recreate = false,
        .last_frame_stats = .{},
        .last_frame_stats_3d = .{},
    };

    self.swapchain.logSummary();
    self.frames[0].quad_buffer.logSummary("Per-frame quad SSBO");
}

pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
    assert(self.swapchain.handle != .null);
    assert(self.device.surface != .null);

    self.device.waitIdle();
    self.command_buffer.commands.deinit(gpa);
    if (self.pipeline_3d) |*pipeline| {
        pipeline.post_process.deinit(&self.device);
        pipeline.radiance_cascades.deinit(&self.device);
        pipeline.point_lights.deinit(&self.device);
        pipeline.hiz.deinit(&self.device);
        pipeline.shadow_map.deinit(&self.device);
        pipeline.scene.deinit(gpa, &self.device);
    }
    self.quad_pipeline.deinit(self.device.vk_device, self.device.logical_device);
    self.textures.deinit(gpa, &self.device);
    self.samplers.deinit(&self.device);
    FrameSync.deinitAll(&self.device, &self.frames);
    self.swapchain.deinit(self.device.vk_device, self.device.logical_device);
    self.retired_swapchains.deinit(self.device.vk_device, self.device.logical_device);
    self.transfer.deinit(&self.device);
    self.device.deinit();
    self.* = undefined;
}

pub fn drawableSize(self: *const Self) Platform.PixelSize {
    const live_size = self.platform.drawableSize();
    if (live_size.width > 0 and live_size.height > 0) return live_size;
    assert(self.swapchain.extent.width > 0);
    assert(self.swapchain.extent.height > 0);
    assert(self.swapchain.extent.width <= std.math.maxInt(u16));
    assert(self.swapchain.extent.height <= std.math.maxInt(u16));
    return .{
        .width = @intCast(self.swapchain.extent.width),
        .height = @intCast(self.swapchain.extent.height),
    };
}

pub fn textureSizePremultipliedSRGB(
    self: *const Self,
    texture: Renderer.TexturePremultipliedSRGB,
) ?Renderer.TextureSize {
    return textureSizeFromResolved(self.textures.resolvePremultipliedSRGB(texture));
}

pub fn textureSizeSRGB(self: *const Self, texture: Renderer.TextureSRGB) ?Renderer.TextureSize {
    return textureSizeFromResolved(self.textures.resolveSRGB(texture));
}

pub fn textureSizeLinear(
    self: *const Self,
    texture: Renderer.TextureLinear,
) ?Renderer.TextureSize {
    return textureSizeFromResolved(self.textures.resolveLinear(texture));
}

fn textureSizeFromResolved(resolved: TextureTable.Resolved) ?Renderer.TextureSize {
    if (resolved.is_fallback) return null;
    assert(resolved.texture.width > 0);
    assert(resolved.texture.height > 0);
    assert(resolved.texture.width <= std.math.maxInt(u16));
    assert(resolved.texture.height <= std.math.maxInt(u16));
    return .{
        .width = @intCast(resolved.texture.width),
        .height = @intCast(resolved.texture.height),
    };
}

pub fn lastFrameStats(self: *const Self) Renderer.DrawStats {
    return self.last_frame_stats;
}

pub fn lastFrameStats3D(self: *const Self) Renderer.DrawStats3D {
    return self.last_frame_stats_3d;
}

/// Returns the active timing mode, which is always `.off` on devices without GPU timestamps.
pub fn gpuTimingMode(self: *const Self) Renderer.GPUTimingMode {
    return if (self.device.supportsGpuTimestamps()) self.gpu_timing_mode else .off;
}

/// Changes what the next frames measure, without stalling. Clears cached timings the new mode no
/// longer updates so callers do not read stale data.
pub fn setGPUTimingMode(self: *Self, mode: Renderer.GPUTimingMode) void {
    self.gpu_timing_mode = mode;
    if (mode != .passes) self.last_gpu_pass_timings_3d = null;
    if (mode == .off) self.last_gpu_work_ns = null;
}

pub fn createTexturePremultipliedSRGB(
    self: *Self,
    gpa: std.mem.Allocator,
    bitmap: Bitmap,
) !Renderer.TexturePremultipliedSRGB {
    _ = gpa;
    const pixel_count = try validateBitmapInput(bitmap);
    return self.textures.createPremultipliedSRGBFromPixels(
        &self.device,
        &self.transfer,
        bitmap.width,
        bitmap.height,
        bitmap.pixels[0..pixel_count],
        "bitmap",
    );
}

pub fn loadTexturePremultipliedSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    file_path: []const u8,
) Renderer.TexturePremultipliedSRGB {
    assert(file_path.len > 0);
    if (!self.textures.hasCapacity()) {
        std.log.err("Texture table full while loading {s}", .{file_path});
        return .missing_texture;
    }
    var bitmap = Bitmap.loadFromFile(io, gpa, arena, file_path) orelse {
        return self.reservePlaceholderPremultipliedSRGB();
    };
    defer bitmap.deinit(gpa);

    const pixel_count = validateBitmapInput(bitmap) catch {
        std.log.err("Invalid texture dimensions for {s}", .{file_path});
        return self.reservePlaceholderPremultipliedSRGB();
    };

    return self.textures.createPremultipliedSRGBFromPixels(
        &self.device,
        &self.transfer,
        bitmap.width,
        bitmap.height,
        bitmap.pixels[0..pixel_count],
        file_path,
    ) catch |err| {
        std.log.err("Failed to upload texture {s}: {t}", .{ file_path, err });
        if (err == error.TextureTableFull) return .missing_texture;
        return self.reservePlaceholderPremultipliedSRGB();
    };
}

fn reservePlaceholderPremultipliedSRGB(self: *Self) Renderer.TexturePremultipliedSRGB {
    const slot_index = self.textures.reservePlaceholderSlot(.b8g8r8a8_srgb) orelse
        return .missing_texture;
    return @fromBackingInt(slot_index);
}

pub fn replaceTexturePremultipliedSRGB(
    self: *Self,
    gpa: std.mem.Allocator,
    handle: Renderer.TexturePremultipliedSRGB,
    bitmap: Bitmap,
) !void {
    _ = gpa;
    try self.textures.validateMutableSlot(@backingInt(handle), .b8g8r8a8_srgb);
    const pixel_count = try validateBitmapInput(bitmap);
    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replacePremultipliedSRGBFromPixels(
        &self.device,
        &self.transfer,
        handle,
        bitmap.width,
        bitmap.height,
        bitmap.pixels[0..pixel_count],
        "bitmap:replace",
        retire_after_frame,
    );
}

pub fn reloadTexturePremultipliedSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    handle: Renderer.TexturePremultipliedSRGB,
    file_path: []const u8,
) !void {
    assert(file_path.len > 0);
    try self.textures.validateMutableSlot(@backingInt(handle), .b8g8r8a8_srgb);
    var bitmap = Bitmap.loadFromFile(io, gpa, arena, file_path) orelse
        return error.TextureLoadFailed;
    defer bitmap.deinit(gpa);

    const pixel_count = try validateBitmapInput(bitmap);
    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replacePremultipliedSRGBFromPixels(
        &self.device,
        &self.transfer,
        handle,
        bitmap.width,
        bitmap.height,
        bitmap.pixels[0..pixel_count],
        file_path,
        retire_after_frame,
    );
}

fn validateBitmapInput(bitmap: Bitmap) error{InvalidTexture}!usize {
    if (bitmap.width == 0 or bitmap.height == 0 or
        bitmap.width > GPUImage.dimension_max or bitmap.height > GPUImage.dimension_max)
    {
        return error.InvalidTexture;
    }
    const pixel_count: usize = @as(usize, bitmap.width) * bitmap.height;
    if (bitmap.pixels.len < pixel_count) return error.InvalidTexture;
    return pixel_count;
}

pub fn createMesh(
    self: *Self,
    vertices: []const Renderer.Vertex3D,
    indices: []const u32,
) !Renderer.MeshHandle {
    const scene = self.requireScene3D();
    return scene.createMesh(&self.device, &self.transfer, vertices, indices);
}

/// Debug hot-reload path: swaps the geometry behind `mesh` and keeps the handle valid.
/// Stalls until the GPU is idle; never call it per frame.
pub fn replaceMesh(
    self: *Self,
    mesh: Renderer.MeshHandle,
    vertices: []const Renderer.Vertex3D,
    indices: []const u32,
) !void {
    const scene = self.requireScene3D();
    return scene.replaceMesh(&self.device, &self.transfer, mesh, vertices, indices);
}

/// Gives shadowed point lights the scenery that blocks them, replacing any earlier map.
/// `height_map` may be freed afterwards. Stalls until the GPU is idle; call it when a level loads.
pub fn setSceneryHeightMap(self: *Self, height_map: *const HeightMap) !void {
    const pipeline_3d = self.requirePipeline3D();
    return pipeline_3d.point_lights.setSceneryHeightMap(
        &self.device,
        &self.transfer,
        height_map,
    );
}

pub fn createSkinnedMesh(
    self: *Self,
    vertices: []const Renderer.SkinnedVertex3D,
    indices: []const u32,
    joint_count: u32,
) !Renderer.SkinnedMeshHandle {
    const scene = self.requireScene3D();
    return scene.createSkinnedMesh(&self.device, &self.transfer, vertices, indices, joint_count);
}

pub fn createTextureSRGB(
    self: *Self,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) !Renderer.TextureSRGB {
    assert(label.len > 0);
    try validateRGBATextureInput(width, height, rgba_bytes);
    return self.textures.createSRGBFromRGBA(
        &self.device,
        &self.transfer,
        width,
        height,
        rgba_bytes,
        label,
        options,
    );
}

pub fn createTextureLinear(
    self: *Self,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) !Renderer.TextureLinear {
    assert(label.len > 0);
    try validateRGBATextureInput(width, height, rgba_bytes);
    return self.textures.createLinearFromRGBA(
        &self.device,
        &self.transfer,
        width,
        height,
        rgba_bytes,
        label,
        options,
    );
}

fn validateRGBATextureInput(
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
) error{InvalidTexture}!void {
    if (width == 0 or height == 0 or
        width > GPUImage.dimension_max or height > GPUImage.dimension_max)
    {
        return error.InvalidTexture;
    }
    const byte_count: u64 = @as(u64, width) * @as(u64, height) * 4;
    if (rgba_bytes.len != byte_count) return error.InvalidTexture;
}

pub fn loadTextureSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) Renderer.TextureSRGB {
    const slot_index = self.loadPNGTextureOrPlaceholder(
        io,
        gpa,
        scratch_arena,
        file_path,
        .r8g8b8a8_srgb,
        options,
    );
    return @fromBackingInt(slot_index);
}

pub fn loadTextureLinear(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) Renderer.TextureLinear {
    const slot_index = self.loadPNGTextureOrPlaceholder(
        io,
        gpa,
        scratch_arena,
        file_path,
        .r8g8b8a8_unorm,
        options,
    );
    return @fromBackingInt(slot_index);
}

fn loadPNGTextureOrPlaceholder(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    format: vk.Format,
    options: Renderer.TextureUploadOptions,
) u32 {
    assert(file_path.len > 0);
    assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);
    if (!self.textures.hasCapacity()) {
        std.log.err("Texture table full while loading {s}", .{file_path});
        return TextureTable.missing_slot_index;
    }
    return self.loadPNGTextureSlot(
        io,
        gpa,
        scratch_arena,
        file_path,
        format,
        options,
    ) catch |err| {
        std.log.err("Failed to load texture {s}: {t}", .{ file_path, err });
        if (err == error.TextureTableFull) return TextureTable.missing_slot_index;
        return self.textures.reservePlaceholderSlot(format) orelse TextureTable.missing_slot_index;
    };
}

pub fn replaceTextureSRGB(
    self: *Self,
    handle: Renderer.TextureSRGB,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) !void {
    assert(label.len > 0);
    try self.textures.validateMutableSlot(@backingInt(handle), .r8g8b8a8_srgb);
    try validateRGBATextureInput(width, height, rgba_bytes);
    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replaceSRGBFromRGBA(
        &self.device,
        &self.transfer,
        handle,
        width,
        height,
        rgba_bytes,
        label,
        options,
        retire_after_frame,
    );
}

pub fn replaceTextureLinear(
    self: *Self,
    handle: Renderer.TextureLinear,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) !void {
    assert(label.len > 0);
    try self.textures.validateMutableSlot(@backingInt(handle), .r8g8b8a8_unorm);
    try validateRGBATextureInput(width, height, rgba_bytes);
    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replaceLinearFromRGBA(
        &self.device,
        &self.transfer,
        handle,
        width,
        height,
        rgba_bytes,
        label,
        options,
        retire_after_frame,
    );
}

pub fn reloadTextureSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    handle: Renderer.TextureSRGB,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) !void {
    try self.textures.validateMutableSlot(@backingInt(handle), .r8g8b8a8_srgb);
    const decoded = try decodePNGFile(io, gpa, scratch_arena, file_path);
    defer gpa.free(decoded.data);

    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replaceSRGBFromRGBA(
        &self.device,
        &self.transfer,
        handle,
        decoded.width,
        decoded.height,
        decoded.data,
        file_path,
        options,
        retire_after_frame,
    );
}

pub fn reloadTextureLinear(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    handle: Renderer.TextureLinear,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) !void {
    try self.textures.validateMutableSlot(@backingInt(handle), .r8g8b8a8_unorm);
    const decoded = try decodePNGFile(io, gpa, scratch_arena, file_path);
    defer gpa.free(decoded.data);

    const retire_after_frame = self.completed_frame_count + FrameSync.count_max;
    try self.textures.replaceLinearFromRGBA(
        &self.device,
        &self.transfer,
        handle,
        decoded.width,
        decoded.height,
        decoded.data,
        file_path,
        options,
        retire_after_frame,
    );
}

const DecodedPNG = struct {
    width: u32,
    height: u32,
    data: []u8,
};

fn decodePNGFile(
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
) !DecodedPNG {
    assert(file_path.len > 0);

    const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);

    var diagnostic: ?[]const u8 = null;
    const decoded = png.fromFile(
        file,
        io,
        scratch_arena,
        gpa,
        &diagnostic,
        .{ .flip_vertical_on_load = false, .requested_channels = 4 },
    ) catch |err| {
        if (diagnostic) |message| {
            std.log.err("Failed to decode PNG {s}: {s}", .{ file_path, message });
        }
        return err;
    };
    errdefer gpa.free(decoded.data);

    assert(decoded.channels == 4);
    try validateRGBATextureInput(decoded.width, decoded.height, decoded.data);
    return .{
        .width = decoded.width,
        .height = decoded.height,
        .data = decoded.data,
    };
}

fn loadPNGTextureSlot(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    format: vk.Format,
    options: Renderer.TextureUploadOptions,
) !u32 {
    assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);

    const decoded = try decodePNGFile(io, gpa, scratch_arena, file_path);
    defer gpa.free(decoded.data);

    return self.textures.createSlotFromBytes(
        &self.device,
        &self.transfer,
        .{
            .width = decoded.width,
            .height = decoded.height,
            .format = format,
            .generate_mipmaps = options.generate_mipmaps,
            .label = file_path,
        },
        decoded.data,
    );
}

pub fn loadGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    document: *const glb.Document,
    label: []const u8,
    options: Renderer.GLBLoadOptions,
) !Renderer.ModelHandle {
    const scene = self.requireScene3D();
    return scene.loadGLBDocument(
        gpa,
        &self.device,
        &self.transfer,
        &self.textures,
        document,
        label,
        options,
    );
}

pub fn loadGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.GLBLoadOptions,
) !Renderer.ModelHandle {
    const scene = self.requireScene3D();
    return scene.loadGLB(
        io,
        gpa,
        &self.device,
        &self.transfer,
        &self.textures,
        file_path,
        options,
    );
}

pub fn loadSkinnedGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    document: *const glb.Document,
    label: []const u8,
    options: Renderer.SkinnedGLBLoadOptions,
) !Renderer.SkinnedModelHandle {
    const scene = self.requireScene3D();
    return scene.loadSkinnedGLBDocument(
        gpa,
        &self.device,
        &self.transfer,
        &self.textures,
        document,
        label,
        options,
    );
}

pub fn loadSkinnedGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.SkinnedGLBLoadOptions,
) !Renderer.SkinnedModelHandle {
    const scene = self.requireScene3D();
    return scene.loadSkinnedGLB(
        io,
        gpa,
        &self.device,
        &self.transfer,
        &self.textures,
        file_path,
        options,
    );
}

pub fn modelBounds(self: *const Self, model: Renderer.ModelHandle) math.AABB3 {
    return self.requireScene3DConst().modelBounds(model);
}

pub fn modelPrimitiveCount(self: *const Self, model: Renderer.ModelHandle) u32 {
    return self.requireScene3DConst().modelPrimitiveCount(model);
}

pub fn skinnedModelBounds(self: *const Self, model: Renderer.SkinnedModelHandle) math.AABB3 {
    return self.requireScene3DConst().skinnedModelBounds(model);
}

pub fn skinnedModelPrimitiveCount(self: *const Self, model: Renderer.SkinnedModelHandle) u32 {
    return self.requireScene3DConst().skinnedModelPrimitiveCount(model);
}

pub fn skinnedModelJointCount(self: *const Self, model: Renderer.SkinnedModelHandle) u32 {
    return self.requireScene3DConst().skinnedModelJointCount(model);
}

/// The returned recorder borrows renderer-owned storage until `endDrawing2D`.
pub fn beginDrawing2D(
    self: *Self,
    clear_color: Color,
    view: Renderer.View,
) *Renderer.CommandBuffer {
    const extent = self.prepareSwapchainExtent(null);
    self.command_buffer.reset(extent.width, extent.height, clear_color, view);
    return &self.command_buffer;
}

pub fn endDrawing2D(
    self: *Self,
    arena: std.mem.Allocator,
    command_buffer: *Renderer.CommandBuffer,
) Renderer.FrameReport {
    _ = arena;
    defer command_buffer.string_bytes_used = 0;

    return self.submitFrame(.{ .two_d = command_buffer });
}

/// The returned recorder borrows renderer-owned storage until `endDrawing3D`.
/// Requires `Config.scene_3d` to be configured at initialization.
pub fn beginDrawing3D(
    self: *Self,
    clear_color: Color,
    view: Renderer.View3D,
    environment: Renderer.Environment3D,
) *Renderer.CommandBuffer3D {
    environment.assertValid();
    const extent = self.prepareSwapchainExtent(environment.render_scale);
    const pipeline = self.requirePipeline3D();
    pipeline.frame_environment = environment;
    const command_buffer = pipeline.scene.beginFrame(
        extent.width,
        extent.height,
        clear_color,
        view,
        &self.command_buffer,
    );
    if (environment.point_light_focus) |focus| command_buffer.point_light_focus = focus;
    return command_buffer;
}

pub fn endDrawing3D(
    self: *Self,
    command_buffer: *Renderer.CommandBuffer3D,
) Renderer.FrameReport {
    const pipeline = self.requirePipeline3D();
    assert(command_buffer == &pipeline.scene.command_buffer);
    assert(pipeline.frame_environment != null);
    defer {
        pipeline.frame_environment = null;
        if (command_buffer.overlay_2d) |overlay| {
            overlay.string_bytes_used = 0;
        }
    }

    return self.submitFrame(.{ .three_d = command_buffer });
}

/// Resizes the 3D render targets when `render_scale` asks for a different size. On failure the
/// previous size stays active and `report.render_scale_rejected` says why.
fn ensureRenderScale(
    self: *Self,
    pipeline: *Pipeline3D,
    render_scale: f32,
    report: *Renderer.FrameReport,
) void {
    assert(render_scale >= Renderer.Environment3D.render_scale_min);
    assert(render_scale <= Renderer.Environment3D.render_scale_max);
    assert(self.swapchain.extent.width > 0);
    assert(self.swapchain.extent.height > 0);
    const desired = scaledRenderExtent(self.swapchain.extent, render_scale);
    const previous = pipeline.render_extent;
    if (desired.width == previous.width and desired.height == previous.height) {
        pipeline.render_scale = render_scale;
        return;
    }
    if (!pipeline.radiance_cascades.supportsRenderExtent(desired)) {
        // Refused before anything changes; reported every frame it is still requested.
        report.render_scale_rejected = .{
            .requested = render_scale,
            .active = pipeline.render_scale,
            .reason = .exceeds_size_limit,
        };
        return;
    }

    const resize_error = blk: {
        self.device.vk_device.deviceWaitIdle(self.device.logical_device) catch |err| {
            break :blk err;
        };
        resizeRenderTargets(
            &self.device,
            pipeline,
            self.swapchain.surface_format.format,
            desired,
        ) catch |err| break :blk err;
        assert(pipeline.render_extent.width == desired.width);
        assert(pipeline.render_extent.height == desired.height);
        pipeline.render_scale = render_scale;
        std.log.info("3D render scale {d:.2}: {d}x{d} for a {d}x{d} window", .{
            render_scale,
            desired.width,
            desired.height,
            self.swapchain.extent.width,
            self.swapchain.extent.height,
        });
        return;
    };

    std.log.err("Vulkan 3D render scale resize failed: {t}", .{resize_error});
    if (builtin.mode == .debug) @panic("VulkanRenderer render scale resize failed");
    // Modules resized before the failure go back to the previous size, which they held a
    // moment ago; failing that leaves mismatched targets, which is unrecoverable.
    resizeRenderTargets(
        &self.device,
        pipeline,
        self.swapchain.surface_format.format,
        previous,
    ) catch |err| {
        std.log.err("Fatal Vulkan 3D render target restore error: {t}", .{err});
        @panic("VulkanRenderer render target restore failed");
    };
    report.render_scale_rejected = .{
        .requested = render_scale,
        .active = pipeline.render_scale,
        .reason = switch (resize_error) {
            error.OutOfHostMemory, error.OutOfDeviceMemory => .out_of_memory,
            else => .device_error,
        },
    };
}

fn requirePipeline3D(self: *Self) *Pipeline3D {
    if (self.pipeline_3d) |*pipeline| return pipeline;
    @panic("3D rendering requires VulkanRenderer.Config.scene_3d");
}

fn requireScene3D(self: *Self) *Scene3D {
    return &self.requirePipeline3D().scene;
}

fn requireScene3DConst(self: *const Self) *const Scene3D {
    if (self.pipeline_3d) |*pipeline| return &pipeline.scene;
    @panic("3D rendering requires VulkanRenderer.Config.scene_3d");
}

fn prepareSwapchainExtent(self: *Self, desired_render_scale: ?f32) Platform.PixelSize {
    if (desired_render_scale) |scale| {
        assert(scale >= Renderer.Environment3D.render_scale_min);
        assert(scale <= Renderer.Environment3D.render_scale_max);
    }
    const live_size = self.platform.drawableSize();
    if (live_size.width == 0 or live_size.height == 0) {
        self.swapchain_needs_recreate = true;
    } else {
        const size_changed = live_size.width != self.swapchain.extent.width or
            live_size.height != self.swapchain.extent.height;
        if (self.swapchain_needs_recreate or size_changed) {
            self.recreateSwapchainForSize(live_size, desired_render_scale);
        }
    }

    assert(self.swapchain.extent.width > 0);
    assert(self.swapchain.extent.height > 0);
    assert(self.swapchain.extent.width <= std.math.maxInt(u16));
    assert(self.swapchain.extent.height <= std.math.maxInt(u16));
    return .{
        .width = @intCast(self.swapchain.extent.width),
        .height = @intCast(self.swapchain.extent.height),
    };
}

fn submitFrame(self: *Self, payload: FramePayload) Renderer.FrameReport {
    const frame_trace = profile.begin(.renderer_end);
    defer profile.end(frame_trace);

    var report: Renderer.FrameReport = switch (payload) {
        .two_d => |commands_2d| .{
            .dropped_quad_count = commands_2d.dropped_quad_count,
            .dropped_text_byte_count = commands_2d.dropped_text_byte_count,
        },
        .three_d => |commands_3d| blk: {
            var dropped_quads: u32 = 0;
            var dropped_text_bytes: u32 = 0;
            if (commands_3d.overlay_2d_active) {
                const overlay = commands_3d.overlay_2d.?;
                dropped_quads = overlay.dropped_quad_count;
                dropped_text_bytes = overlay.dropped_text_byte_count;
            }
            break :blk .{
                .dropped_quad_count = dropped_quads,
                .dropped_text_byte_count = dropped_text_bytes,
                .dropped_instance_count = commands_3d.dropped_instance_count,
                .dropped_skinned_instance_count = commands_3d.dropped_skinned_instance_count,
                .dropped_material_count = commands_3d.dropped_material_count,
                .dropped_layered_material_count = commands_3d.dropped_layered_material_count,
                .dropped_ground_contact_count = commands_3d.dropped_ground_contact_count,
                .dropped_skin_pose_count = commands_3d.dropped_skin_pose_count,
                .dropped_point_light_count = commands_3d.dropped_point_light_count,
            };
        },
    };

    // TODO(macos): On macOS, `drawableSize()` stays non-zero when the window is minimized or
    // occluded behind another app. Calling `vkAcquireNextImageKHR` / `present_fence` waits on the
    // main thread while WindowServer throttles `CAMetalLayer` drawables delays `pollEvents()`,
    // causing a noticeable Cmd-Tab activation stall. Expose `Platform.windowVisible()`
    // (`NSWindow.occlusionState` visible bit + `!isMiniaturized`, Windows `!IsIconic`) and skip
    // submission when hidden (optionally pairing with a short finite acquire timeout).
    const live_size = self.platform.drawableSize();
    if (live_size.width == 0 or live_size.height == 0) {
        self.swapchain_needs_recreate = true;
        self.last_frame_stats = .{};
        self.last_frame_stats_3d = .{};
        return report;
    }
    if (self.swapchain_needs_recreate) {
        const desired_render_scale: ?f32 = if (payload == .three_d)
            self.pipeline_3d.?.frame_environment.?.render_scale
        else
            null;
        self.recreateSwapchainForSize(live_size, desired_render_scale);
        if (self.swapchain_needs_recreate) {
            self.last_frame_stats = .{};
            self.last_frame_stats_3d = .{};
            return report;
        }
    }

    const pipeline_3d_ptr: ?*Pipeline3D = if (self.pipeline_3d) |*pipeline| pipeline else null;
    if (payload == .three_d) {
        const pipeline = pipeline_3d_ptr.?;
        const environment = &pipeline.frame_environment.?;
        pipeline.shadow_map.ensureResolution(&self.device, environment.shadow) catch |err| {
            std.log.err("Vulkan shadow map resize failed: {t}", .{err});
            if (builtin.mode == .debug) @panic("VulkanRenderer shadow map resize failed");
            report.shadow_rejected = .{
                .requested = if (environment.shadow.enabled)
                    environment.shadow.resolution
                else
                    null,
                .active = pipeline.shadow_map.activeResolution(),
                .reason = ShadowMap.rejectionReasonFromError(err),
            };
            environment.shadow.enabled = false;
        };
        self.ensureRenderScale(pipeline, environment.render_scale, &report);
        pipeline.radiance_cascades.ensureConfiguration(
            &self.device,
            pipeline.render_extent,
            environment.gi,
        ) catch |err| {
            const radiance_cascades = &pipeline.radiance_cascades;
            report.gi_rejected = .{
                .requested = environment.gi.probe_spacing,
                .active = radiance_cascades.activeProbeSpacing(),
                .requested_direction_multiplier = environment.gi.direction_multiplier,
                .active_direction_multiplier = radiance_cascades.activeDirectionMultiplier(),
                .reason = RadianceCascades.rejectionReasonFromError(err),
            };
            // An oversized grid is refused before anything changes, so the active grid still
            // matches the render targets and keeps rendering. Other failures are unexpected.
            if (err != error.ProbeGridTooLarge) {
                std.log.err("Vulkan Radiance Cascades resize failed: {t}", .{err});
                if (builtin.mode == .debug) {
                    @panic("VulkanRenderer Radiance Cascades resize failed");
                }
                environment.gi.enabled = false;
            }
        };
    }
    const frame_outcome = renderFrame(
        &self.device,
        &self.swapchain,
        &self.quad_pipeline,
        &self.frames[@as(usize, self.frame_index)],
        self.frame_index,
        self.qpc_frequency,
        &self.textures,
        &self.samplers,
        pipeline_3d_ptr,
        payload,
        self.draw_count_max,
        self.gpu_timing_mode,
    ) catch |err| {
        std.log.err("Fatal Vulkan frame submission error: {t}", .{err});
        @panic("VulkanRenderer frame submission failed");
    };

    if (frame_outcome.gpu_timings) |timings| {
        self.last_gpu_work_ns = timings.work_ns;
        // Frames submitted before leaving `.passes` still carry pass timings: ignore them.
        if (self.gpu_timing_mode == .passes) {
            if (timings.pass_timings_3d) |pass_timings| {
                self.last_gpu_pass_timings_3d = pass_timings;
            }
        }
    }
    report.presented = frame_outcome.presented;
    report.dropped_quad_count +|= frame_outcome.dropped_quad_count;
    report.renderer_cpu_work_ns = frame_outcome.renderer_cpu_work_ns;
    report.gpu_work_ns = self.last_gpu_work_ns;
    report.gpu_pass_timings_3d = if (payload == .three_d)
        self.last_gpu_pass_timings_3d
    else
        null;

    switch (frame_outcome.result) {
        .ok => {
            self.last_frame_stats = frame_outcome.stats;
            self.last_frame_stats_3d = frame_outcome.stats_3d;
            self.frame_index = (self.frame_index + 1) % FrameSync.count_max;
            self.completed_frame_count += 1;
            self.retired_swapchains.reclaimReady(
                self.device.vk_device,
                self.device.logical_device,
                self.completed_frame_count,
            );
            self.textures.reclaimRetired(&self.device, self.completed_frame_count);
        },
        .recreate_swapchain => {
            self.swapchain_needs_recreate = true;
            if (frame_outcome.submitted) {
                self.last_frame_stats = frame_outcome.stats;
                self.last_frame_stats_3d = frame_outcome.stats_3d;
                self.frame_index = (self.frame_index + 1) % FrameSync.count_max;
                self.completed_frame_count += 1;
                self.retired_swapchains.reclaimReady(
                    self.device.vk_device,
                    self.device.logical_device,
                    self.completed_frame_count,
                );
                self.textures.reclaimRetired(&self.device, self.completed_frame_count);
            }
        },
    }
    return report;
}

fn recreateSwapchainForSize(
    self: *Self,
    drawable_size: Platform.PixelSize,
    desired_render_scale: ?f32,
) void {
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);
    if (desired_render_scale) |scale| {
        assert(scale >= Renderer.Environment3D.render_scale_min);
        assert(scale <= Renderer.Environment3D.render_scale_max);
    }

    const recreated = recreateSwapchain(
        self.device.vk_instance,
        self.device.vk_device,
        &self.swapchain,
        self.swapchain_config,
        drawable_size,
        &self.retired_swapchains,
        self.completed_frame_count,
    ) catch |err| {
        std.log.err("Fatal Vulkan swapchain recreation error: {t}", .{err});
        @panic("VulkanRenderer swapchain recreation failed");
    };
    if (!recreated) {
        self.swapchain_needs_recreate = true;
        return;
    }

    if (self.swapchain.surface_format.format != self.quad_pipeline.color_format) {
        const replacement = QuadPipeline.init(
            self.device.vk_device,
            self.device.logical_device,
            self.swapchain.surface_format.format,
            self.textures.bindless_set_layout,
        ) catch |err| {
            std.log.err("Fatal Vulkan pipeline rebuild error: {t}", .{err});
            @panic("VulkanRenderer pipeline rebuild failed");
        };
        self.quad_pipeline.deinit(self.device.vk_device, self.device.logical_device);
        self.quad_pipeline = replacement;
    }

    if (self.pipeline_3d) |*pipeline| {
        const previous_scale = pipeline.render_scale;
        const desired_extent_supported = if (desired_render_scale) |scale|
            pipeline.radiance_cascades.supportsRenderExtent(
                scaledRenderExtent(self.swapchain.extent, scale),
            )
        else
            false;
        const target = resolveSwapchainRenderTarget(
            self.swapchain.extent,
            previous_scale,
            desired_render_scale,
            desired_extent_supported,
        );
        resizeRenderTargets(
            &self.device,
            pipeline,
            self.swapchain.surface_format.format,
            target.extent,
        ) catch |err| {
            std.log.err("Fatal Vulkan 3D render target rebuild error: {t}", .{err});
            @panic("VulkanRenderer 3D render target rebuild failed");
        };
        pipeline.render_scale = target.scale;
        if (target.scale != previous_scale) {
            std.log.info("3D render scale {d:.2}: {d}x{d} for a {d}x{d} window", .{
                target.scale,
                target.extent.width,
                target.extent.height,
                self.swapchain.extent.width,
                self.swapchain.extent.height,
            });
        }
    }
    self.swapchain_needs_recreate = false;
}

const Pipeline3D = struct {
    scene: Scene3D,
    shadow_map: ShadowMap,
    hiz: HiZPyramid,
    point_lights: PointLights,
    radiance_cascades: RadianceCascades,
    post_process: PostProcess,
    /// `Environment3D.render_scale` the render targets were last sized for.
    render_scale: f32 = 1.0,
    /// Size of every 3D render target; the swapchain keeps the window's drawable size.
    render_extent: vk.Extent2D,
    frame_environment: ?Renderer.Environment3D = null,
};

fn scaledRenderExtent(swapchain_extent: vk.Extent2D, render_scale: f32) vk.Extent2D {
    const extent = Renderer.renderExtent(
        .{ .width = swapchain_extent.width, .height = swapchain_extent.height },
        render_scale,
    );
    return .{ .width = extent.width, .height = extent.height };
}

const ResolvedRenderTarget = struct {
    scale: f32,
    extent: vk.Extent2D,
};

/// Picks the 3D render scale and target extent to allocate during a swapchain recreate so a
/// simultaneous window resize and `render_scale` change rebuilds 3D targets once (or not at all
/// when the resulting extent matches). Oversized requests stay on `active_scale` so
/// `ensureRenderScale` still reports `render_scale_rejected`.
fn resolveSwapchainRenderTarget(
    swapchain_extent: vk.Extent2D,
    active_scale: f32,
    desired_scale: ?f32,
    desired_extent_supported: bool,
) ResolvedRenderTarget {
    assert(swapchain_extent.width > 0);
    assert(swapchain_extent.height > 0);
    assert(active_scale >= Renderer.Environment3D.render_scale_min);
    assert(active_scale <= Renderer.Environment3D.render_scale_max);

    if (desired_scale) |scale| {
        assert(scale >= Renderer.Environment3D.render_scale_min);
        assert(scale <= Renderer.Environment3D.render_scale_max);
        if (desired_extent_supported) {
            return .{
                .scale = scale,
                .extent = scaledRenderExtent(swapchain_extent, scale),
            };
        }
    }
    return .{
        .scale = active_scale,
        .extent = scaledRenderExtent(swapchain_extent, active_scale),
    };
}

/// Resizes every 3D render target to `render_extent`. Each module allocates its replacements
/// before freeing the old images, so on failure the failing module and every later one keep
/// their old size; the caller restores the earlier ones. Requires an idle GPU.
fn resizeRenderTargets(
    device: *const Device,
    pipeline: *Pipeline3D,
    swapchain_format: vk.Format,
    render_extent: vk.Extent2D,
) !void {
    assert(render_extent.width > 0);
    assert(render_extent.height > 0);
    try pipeline.scene.onSwapchainRecreated(device, render_extent);
    try pipeline.hiz.onSwapchainRecreated(device, render_extent);
    try pipeline.point_lights.onSwapchainRecreated(device, render_extent);
    try pipeline.radiance_cascades.onSwapchainRecreated(device, render_extent);
    try pipeline.post_process.onSwapchainRecreated(device, swapchain_format, render_extent);
    pipeline.render_extent = render_extent;
    assert(pipeline.post_process.hdr_image.width == render_extent.width);
    assert(pipeline.post_process.hdr_image.height == render_extent.height);
}

const QuadResources = struct {
    textures: *const TextureTable,
    samplers: *const QuadSamplers,
};

const QuadPipeline = struct {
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
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        color_format: vk.Format,
        bindless_set_layout: vk.DescriptorSetLayout,
    ) InitError!QuadPipeline {
        assert(color_format != .undefined);
        assert(bindless_set_layout != .null);
        assert(quad_shader_bytes.len % @sizeOf(u32) == 0);

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = quad_shader_bytes.len,
            .p_code = @ptrCast(&quad_shader_bytes),
        }, null);
        // Pipeline creation compiles the SPIR-V into device machine code; the module is no
        // longer needed once the pipeline exists.
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        // Set 0 push descriptors bind the per-frame quad SSBO and both 2D samplers once per
        // pass; Set 1 binds the shared bindless texture array.
        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 2,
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

        const set_layouts = [_]vk.DescriptorSetLayout{
            descriptor_set_layout,
            bindless_set_layout,
        };
        const push_constant_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .vertex = true },
            .offset = 0,
            .size = @sizeOf(QuadPushConstants),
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

        // Quad corners and attributes are vertex-pulled from the `GpuQuad` storage buffer.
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
            .cull_mode = .{ .back = true },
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
            .blend_enable = .true,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .one_minus_src_alpha,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .one_minus_src_alpha,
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
        // Keep viewport and scissor dynamic so window resizes and `set_view` never rebuild PSOs.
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

    fn deinit(
        self: *QuadPipeline,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        vk_device.destroyPipeline(logical_device, self.handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

const FramePayload = union(enum) {
    two_d: *const Renderer.CommandBuffer,
    three_d: *const Renderer.CommandBuffer3D,
};

const FrameResult = enum {
    ok,
    recreate_swapchain,
};

const FrameOutcome = struct {
    result: FrameResult,
    submitted: bool = false,
    presented: bool = false,
    stats: Renderer.DrawStats = .{},
    stats_3d: Renderer.DrawStats3D = .{},
    dropped_quad_count: u32 = 0,
    renderer_cpu_work_ns: u64 = 0,
    gpu_timings: ?GPUTimings = null,
};

fn srgbChannelToLinear(channel: f32) f32 {
    assert(std.math.isFinite(channel));
    const clamped = std.math.clamp(channel, 0.0, 1.0);
    if (clamped <= 0.04045) return clamped / 12.92;
    return std.math.pow(f32, (clamped + 0.055) / 1.055, 2.4);
}

fn srgbColorToLinear(color: Color) [4]f32 {
    assert(std.math.isFinite(color.a));
    return .{
        srgbChannelToLinear(color.r),
        srgbChannelToLinear(color.g),
        srgbChannelToLinear(color.b),
        std.math.clamp(color.a, 0.0, 1.0),
    };
}

fn srgbColorToPremultipliedLinear(color: Color) [4]f32 {
    assert(std.math.isFinite(color.a));
    const alpha = std.math.clamp(color.a, 0.0, 1.0);
    const premultiplied = [4]f32{
        srgbChannelToLinear(color.r) * alpha,
        srgbChannelToLinear(color.g) * alpha,
        srgbChannelToLinear(color.b) * alpha,
        alpha,
    };
    assert(premultiplied[0] <= alpha);
    assert(premultiplied[1] <= alpha);
    assert(premultiplied[2] <= alpha);
    return premultiplied;
}

const UvBounds = struct {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,

    const full: UvBounds = .{
        .min_x = 0.0,
        .min_y = 0.0,
        .max_x = 1.0,
        .max_y = 1.0,
    };
};

fn quadUvBounds(texture: *const GPUImage, source_rect: ?Renderer.Rect) ?UvBounds {
    assert(texture.width > 0);
    assert(texture.height > 0);

    const rect = source_rect orelse return .full;
    if (rect.x < 0 or rect.y < 0 or rect.width <= 0 or rect.height <= 0) return null;
    if (rect.right() > @as(i64, texture.width) or rect.bottom() > @as(i64, texture.height)) {
        return null;
    }

    const texture_width: f32 = @floatFromInt(texture.width);
    const texture_height: f32 = @floatFromInt(texture.height);
    const bounds: UvBounds = .{
        .min_x = @as(f32, @floatFromInt(rect.x)) / texture_width,
        .min_y = @as(f32, @floatFromInt(rect.y)) / texture_height,
        .max_x = @as(f32, @floatFromInt(rect.right())) / texture_width,
        .max_y = @as(f32, @floatFromInt(rect.bottom())) / texture_height,
    };

    assert(bounds.min_x >= 0.0);
    assert(bounds.min_y >= 0.0);
    assert(bounds.max_x <= 1.0);
    assert(bounds.max_y <= 1.0);
    assert(bounds.min_x < bounds.max_x);
    assert(bounds.min_y < bounds.max_y);
    return bounds;
}

fn recreateSwapchain(
    vk_instance: vk.InstanceWrapper,
    vk_device: vk.DeviceWrapper,
    swapchain: *Swapchain,
    base_config: Swapchain.Config,
    drawable_size: Platform.PixelSize,
    retired_swapchains: *RetiredSwapchains,
    completed_frame_count: u64,
) !bool {
    assert(swapchain.handle != .null);
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);

    try vk_device.deviceWaitIdle(base_config.logical_device);

    var config = base_config;
    config.drawable_size = drawable_size;
    swapchain.recreate(
        vk_instance,
        vk_device,
        config,
        retired_swapchains,
        completed_frame_count,
    ) catch |err| switch (err) {
        error.ZeroSwapchainExtent => return false,
        else => return err,
    };

    swapchain.logSummary();
    assert(swapchain.handle != .null);
    return true;
}

fn renderFrame(
    device: *const Device,
    swapchain: *Swapchain,
    quad_pipeline: *const QuadPipeline,
    frame: *FrameSync,
    frame_index: u32,
    qpc_frequency: u64,
    textures: *TextureTable,
    samplers: *const QuadSamplers,
    pipeline_3d: ?*Pipeline3D,
    payload: FramePayload,
    draw_count_max: u32,
    gpu_timing_mode: Renderer.GPUTimingMode,
) !FrameOutcome {
    const vk_device = device.vk_device;
    const logical_device = device.logical_device;

    assert(swapchain.handle != .null);
    assert(swapchain.image_count > 0);
    assert(swapchain.surface_format.format == quad_pipeline.color_format);
    if (pipeline_3d) |pipeline| {
        assert(swapchain.surface_format.format ==
            pipeline.post_process.tonemap_pipeline.color_format);
    }
    assert(quad_pipeline.handle != .null);
    assert(quad_pipeline.layout != .null);
    assert(frame.command_pool != .null);
    assert(frame.image_available != .null);
    assert(frame.in_flight_fence != .null);
    assert(frame.quad_buffer.handle != .null);
    assert(frame_index < FrameSync.count_max);
    assert(qpc_frequency > 0);
    assert(textures.count >= 2);
    assert(textures.whiteTexture().view != .null);
    assert(textures.missingTexture().view != .null);
    assert(textures.bindless_sets[@as(usize, frame_index)] != .null);
    assert(samplers.nearest != .null);
    assert(samplers.bilinear != .null);
    assert(draw_count_max > 0);

    const fence_wait = try vk_device.waitForFences(
        logical_device,
        &.{frame.in_flight_fence},
        .true,
        std.math.maxInt(u64),
    );
    assert(fence_wait == .success);

    // Sync Set 1 for this frame slot strictly after its fence signals so in-flight GPU work on
    // other slots never races on overwritten descriptors.
    textures.syncFrameDescriptors(device, frame_index);
    const quad_resources: QuadResources = .{
        .textures = textures,
        .samplers = samplers,
    };

    // Harvest GPU timestamps from this slot's previous completed submission (zero extra stall).
    var retired_gpu_timings: ?GPUTimings = null;
    if (gpu_timing_mode != .off) {
        retired_gpu_timings = frame.timestamps_submitted.read(device);
    }
    frame.timestamps_submitted = .{};

    // Acquire before resetting the fence: returning early on OutOfDateKHR must leave the fence
    // signaled so the next frame does not deadlock in waitForFences.
    const acquire = vk_device.acquireNextImageKHR(
        logical_device,
        swapchain.handle,
        std.math.maxInt(u64),
        frame.image_available,
        .null,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => return .{
            .result = .recreate_swapchain,
            .submitted = false,
            .gpu_timings = retired_gpu_timings,
        },
        else => return err,
    };
    assert(acquire.result == .success or acquire.result == .suboptimal_khr);
    assert(acquire.image_index < swapchain.image_count);

    const image_index: usize = @intCast(acquire.image_index);
    if (swapchain.present_fence_pending[image_index]) {
        assert(swapchain.has_present_fences);
        const present_fence = swapchain.present_fences[image_index];
        assert(present_fence != .null);
        // Ensure the prior present of this swapchain image finished consuming `render_finished`
        // before `queueSubmit2` signals it again or `queuePresentKHR` reuses `present_fence`.
        const present_wait = try vk_device.waitForFences(
            logical_device,
            &.{present_fence},
            .true,
            std.math.maxInt(u64),
        );
        assert(present_wait == .success);
        try vk_device.resetFences(logical_device, &.{present_fence});
        swapchain.present_fence_pending[image_index] = false;
    }

    // Measure pure CPU recording + submit work, excluding the waits above and `queuePresentKHR`.
    const cpu_work_start_ticks = tracer.queryPerformanceCounter();
    try vk_device.resetFences(logical_device, &.{frame.in_flight_fence});
    try vk_device.resetCommandPool(logical_device, frame.command_pool, .{});

    const swapchain_image = swapchain.imageSlice()[image_index];
    const swapchain_image_view = swapchain.imageViewSlice()[image_index];
    const render_finished = swapchain.renderFinishedSlice()[image_index];

    var timestamps: GPUTimestamps = .{
        .query_pool = if (gpu_timing_mode == .off) .null else frame.timestamp_query_pool,
        .passes_enabled = gpu_timing_mode == .passes,
    };
    const prepare_trace = profile.begin(.renderer_prepare);
    var stats: Renderer.DrawStats = .{};
    var stats_3d: Renderer.DrawStats3D = .{};
    var dropped_quad_count: u32 = 0;
    switch (payload) {
        .two_d => |frontend_commands| {
            const recorded = try recordQuadCommands(
                vk_device,
                frame.command_buffer,
                &timestamps,
                swapchain_image,
                swapchain_image_view,
                swapchain.extent,
                frame_index,
                quad_pipeline,
                &frame.quad_buffer,
                quad_resources,
                frontend_commands,
                draw_count_max,
            );
            stats = recorded.stats;
            dropped_quad_count = recorded.dropped_quad_count;
        },
        .three_d => |commands_3d| {
            const pipeline = pipeline_3d.?;
            const recorded = try recordScene3DCommands(
                device,
                frame.offscreen_command_buffer,
                frame.command_buffer,
                &timestamps,
                swapchain_image,
                swapchain_image_view,
                swapchain.extent,
                frame_index,
                pipeline,
                quad_pipeline,
                &frame.quad_buffer,
                quad_resources,
                commands_3d,
                draw_count_max,
            );
            stats = recorded.stats;
            stats_3d = recorded.stats_3d;
            dropped_quad_count = recorded.dropped_quad_count;
        },
    }
    profile.end(prepare_trace);

    const present_trace = profile.begin(.present);
    defer profile.end(present_trace);

    // Signal at all_commands so the final present-layout barrier (target_stage = none) completes
    // before the presentation engine reads the swapchain image.
    const signal_semaphores = [_]vk.SemaphoreSubmitInfo{.{
        .semaphore = render_finished,
        .value = 0,
        .stage_mask = .{ .all_commands = true },
        .device_index = 0,
    }};
    switch (payload) {
        .two_d => {
            const wait_semaphores = [_]vk.SemaphoreSubmitInfo{.{
                .semaphore = frame.image_available,
                .value = 0,
                .stage_mask = .{ .color_attachment_output = true },
                .device_index = 0,
            }};
            const command_buffer_infos = [_]vk.CommandBufferSubmitInfo{.{
                .command_buffer = frame.command_buffer,
                .device_mask = 0,
            }};
            const submit_info = vk.SubmitInfo2{
                .wait_semaphore_info_count = wait_semaphores.len,
                .p_wait_semaphore_infos = &wait_semaphores,
                .command_buffer_info_count = command_buffer_infos.len,
                .p_command_buffer_infos = &command_buffer_infos,
                .signal_semaphore_info_count = signal_semaphores.len,
                .p_signal_semaphore_infos = &signal_semaphores,
            };
            try vk_device.queueSubmit2(
                device.graphics_queue,
                &.{submit_info},
                frame.in_flight_fence,
            );
        },
        .three_d => {
            // Submit 0 (shadow, MRT mesh, Hi-Z, GI, bloom) has zero swapchain dependency and
            // starts on the GPU immediately; Submit 1 (tonemap + HUD) waits on `image_available`
            // at `.all_commands` so its timestamp pair never traps swapchain/vblank idle time.
            const offscreen_cmd_infos = [_]vk.CommandBufferSubmitInfo{.{
                .command_buffer = frame.offscreen_command_buffer,
                .device_mask = 0,
            }};
            const present_wait_semaphores = [_]vk.SemaphoreSubmitInfo{.{
                .semaphore = frame.image_available,
                .value = 0,
                .stage_mask = .{ .all_commands = true },
                .device_index = 0,
            }};
            const present_cmd_infos = [_]vk.CommandBufferSubmitInfo{.{
                .command_buffer = frame.command_buffer,
                .device_mask = 0,
            }};
            const submit_infos = [_]vk.SubmitInfo2{
                .{
                    .wait_semaphore_info_count = 0,
                    .p_wait_semaphore_infos = null,
                    .command_buffer_info_count = offscreen_cmd_infos.len,
                    .p_command_buffer_infos = &offscreen_cmd_infos,
                    .signal_semaphore_info_count = 0,
                    .p_signal_semaphore_infos = null,
                },
                .{
                    .wait_semaphore_info_count = present_wait_semaphores.len,
                    .p_wait_semaphore_infos = &present_wait_semaphores,
                    .command_buffer_info_count = present_cmd_infos.len,
                    .p_command_buffer_infos = &present_cmd_infos,
                    .signal_semaphore_info_count = signal_semaphores.len,
                    .p_signal_semaphore_infos = &signal_semaphores,
                },
            };
            try vk_device.queueSubmit2(
                device.graphics_queue,
                &submit_infos,
                frame.in_flight_fence,
            );
        },
    }

    // Only after submitting: a frame that failed earlier must not be read back.
    frame.timestamps_submitted = timestamps;

    const cpu_work_end_ticks = tracer.queryPerformanceCounter();
    const renderer_cpu_work_ns = ticksToNs(
        cpu_work_end_ticks -| cpu_work_start_ticks,
        qpc_frequency,
    );

    const present_wait_semaphores = [_]vk.Semaphore{render_finished};
    const swapchains = [_]vk.SwapchainKHR{swapchain.handle};
    const image_indices = [_]u32{acquire.image_index};
    const present_fences = [_]vk.Fence{swapchain.present_fences[image_index]};
    const present_fence_info = vk.SwapchainPresentFenceInfoKHR{
        .swapchain_count = present_fences.len,
        .p_fences = &present_fences,
    };
    const present_info = vk.PresentInfoKHR{
        .p_next = if (swapchain.has_present_fences) &present_fence_info else null,
        .wait_semaphore_count = present_wait_semaphores.len,
        .p_wait_semaphores = &present_wait_semaphores,
        .swapchain_count = swapchains.len,
        .p_swapchains = &swapchains,
        .p_image_indices = &image_indices,
        .p_results = null,
    };
    assert(!swapchain.has_present_fences or !swapchain.present_fence_pending[image_index]);

    // Per the Vulkan spec, queue operations (including the `render_finished` wait and any chained
    // `VkSwapchainPresentFenceInfoKHR` fence) still count as enqueued on
    // `VK_ERROR_OUT_OF_DATE_KHR`.
    const present_result = vk_device.queuePresentKHR(
        device.present_queue,
        &present_info,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => vk.Result.error_out_of_date_khr,
        else => return err,
    };
    assert(present_result == .success or
        present_result == .suboptimal_khr or
        present_result == .error_out_of_date_khr);
    if (swapchain.has_present_fences) {
        swapchain.present_fence_pending[image_index] = true;
    }

    const presented = present_result != .error_out_of_date_khr;
    if (acquire.result == .suboptimal_khr or present_result != .success) {
        return .{
            .result = .recreate_swapchain,
            .submitted = true,
            .presented = presented,
            .stats = stats,
            .stats_3d = stats_3d,
            .dropped_quad_count = dropped_quad_count,
            .renderer_cpu_work_ns = renderer_cpu_work_ns,
            .gpu_timings = retired_gpu_timings,
        };
    }
    return .{
        .result = .ok,
        .submitted = true,
        .presented = presented,
        .stats = stats,
        .stats_3d = stats_3d,
        .dropped_quad_count = dropped_quad_count,
        .renderer_cpu_work_ns = renderer_cpu_work_ns,
        .gpu_timings = retired_gpu_timings,
    };
}

fn ticksToNs(delta_ticks: u64, frequency_hz: u64) u64 {
    assert(frequency_hz > 0);
    const scaled: u128 = @as(u128, delta_ticks) * std.time.ns_per_s;
    return @intCast(@divTrunc(scaled, frequency_hz));
}

fn beginTimedCommandBuffer(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    timestamps: *GPUTimestamps,
) !void {
    try vk_device.beginCommandBuffer(command_buffer, &.{
        .flags = .{ .one_time_submit = true },
    });
    timestamps.begin(vk_device, command_buffer);
}

fn endTimedCommandBuffer(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    timestamps: *GPUTimestamps,
) !void {
    timestamps.end(vk_device, command_buffer);
    try vk_device.endCommandBuffer(command_buffer);
}

fn flushQuadBatch(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    quad_pipeline: *const QuadPipeline,
    active_view: Renderer.View,
    extent: vk.Extent2D,
    batch_start: u32,
    quad_count: u32,
) bool {
    assert(quad_count >= batch_start);
    if (quad_count == batch_start) return false;

    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(active_view.meters_per_pixel > 0.0);
    assert(std.math.isFinite(active_view.meters_per_pixel));
    assert(active_view.viewport != null);

    const viewport = active_view.viewport.?;
    const push_constants = QuadPushConstants{
        .camera_x = active_view.camera_x,
        .camera_y = active_view.camera_y,
        .meters_per_pixel = active_view.meters_per_pixel,
        .viewport_center_x = viewport.centerX(),
        .viewport_center_y = viewport.centerY(),
        .framebuffer_width = @floatFromInt(extent.width),
        .framebuffer_height = @floatFromInt(extent.height),
    };
    vk_device.cmdPushConstants(
        command_buffer,
        quad_pipeline.layout,
        .{ .vertex = true },
        0,
        @sizeOf(QuadPushConstants),
        &push_constants,
    );
    vk_device.cmdDraw(command_buffer, quad_vertex_count, quad_count - batch_start, 0, batch_start);
    return true;
}

const QuadBatchRecorder = struct {
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    quad_pipeline: *const QuadPipeline,
    quad_resources: QuadResources,
    frame_quads: []GpuQuad,
    extent: vk.Extent2D,
    draw_count_max: u32,
    active_view: ?Renderer.View = null,
    active_scissor: vk.Rect2D = .{
        .offset = .{ .x = 0, .y = 0 },
        .extent = .{ .width = 0, .height = 0 },
    },
    active_scissor_nonempty: bool = false,
    batch_start: u32 = 0,
    stats: Renderer.DrawStats = .{},
    dropped_quad_count: u32 = 0,

    fn flush(self: *QuadBatchRecorder) void {
        if (self.active_view) |view| {
            if (flushQuadBatch(
                self.vk_device,
                self.command_buffer,
                self.quad_pipeline,
                view,
                self.extent,
                self.batch_start,
                self.stats.quad_count,
            )) {
                self.stats.draw_call_count += 1;
            }
            self.batch_start = self.stats.quad_count;
        }
    }

    fn setView(
        self: *QuadBatchRecorder,
        view: Renderer.View,
        extent_width_u16: u16,
        extent_height_u16: u16,
    ) void {
        assert(extent_width_u16 > 0);
        assert(extent_height_u16 > 0);

        self.flush();
        self.active_view = view;
        const view_rect = view.viewport orelse Renderer.Rect{
            .width = @intCast(extent_width_u16),
            .height = @intCast(extent_height_u16),
        };
        const clipped = view_rect.clippedTo(extent_width_u16, extent_height_u16);
        self.active_scissor_nonempty = clipped.width > 0 and clipped.height > 0;
        if (self.active_scissor_nonempty) {
            self.active_scissor = .{
                .offset = .{ .x = clipped.x, .y = clipped.y },
                .extent = .{
                    .width = @intCast(clipped.width),
                    .height = @intCast(clipped.height),
                },
            };
            self.vk_device.cmdSetScissor(self.command_buffer, 0, &.{self.active_scissor});
        }
    }

    fn clearActiveViewport(self: *QuadBatchRecorder, clear: Renderer.ClearCommand) void {
        if (!self.active_scissor_nonempty) return;
        assert(self.active_view != null);
        assert(self.active_scissor.extent.width > 0);
        assert(self.active_scissor.extent.height > 0);

        self.flush();

        const linear_clear = srgbColorToLinear(.{
            .r = clear.r,
            .g = clear.g,
            .b = clear.b,
            .a = 1.0,
        });
        const attachments = [_]vk.ClearAttachment{.{
            .aspect_mask = .{ .color = true },
            .color_attachment = 0,
            .clear_value = .{ .color = .{ .float_32 = linear_clear } },
        }};
        const clear_rects = [_]vk.ClearRect{.{
            .rect = self.active_scissor,
            .base_array_layer = 0,
            .layer_count = 1,
        }};
        self.vk_device.cmdClearAttachments(
            self.command_buffer,
            &attachments,
            &clear_rects,
        );
    }

    fn pushRectangle(self: *QuadBatchRecorder, draw: Renderer.DrawRectangleCommand) void {
        if (!self.active_scissor_nonempty) return;
        assert(self.active_view != null);

        var target_texture: *const GPUImage = undefined;
        var target_slot_index: u32 = undefined;
        var sampler_index: u32 = undefined;
        var tint_srgb: Color = undefined;
        var uv_bounds: UvBounds = undefined;

        if (draw.texture) |handle| {
            const resolved = self.quad_resources.textures.resolvePremultipliedSRGB(handle);
            target_texture = resolved.texture;
            target_slot_index = resolved.slot_index;
            sampler_index = if (resolved.is_fallback or draw.filter == .nearest) 0 else 1;
            tint_srgb = draw.tint_srgb orelse Color.white;
            uv_bounds = if (resolved.is_fallback)
                .full
            else
                quadUvBounds(target_texture, draw.source_rect) orelse return;
            if (!resolved.is_fallback) {
                if (draw.flip_x) std.mem.swap(f32, &uv_bounds.min_x, &uv_bounds.max_x);
                if (draw.flip_y) std.mem.swap(f32, &uv_bounds.min_y, &uv_bounds.max_y);
            }
        } else {
            target_texture = self.quad_resources.textures.whiteTexture();
            target_slot_index = TextureTable.white_slot_index;
            sampler_index = 0;
            tint_srgb = draw.tint_srgb orelse Color.magenta;
            uv_bounds = .full;
        }
        assert(target_texture.width > 0);
        assert(target_texture.height > 0);

        if (self.stats.quad_count >= self.draw_count_max) {
            if (builtin.mode == .debug) @panic("Draw command capacity exceeded");
            self.dropped_quad_count +|= 1;
            return;
        }

        const linear_color = srgbColorToPremultipliedLinear(tint_srgb);
        self.frame_quads[@as(usize, self.stats.quad_count)] = .{
            .origin_x = draw.rectangle.origin_x,
            .origin_y = draw.rectangle.origin_y,
            .width = draw.rectangle.width,
            .height = draw.rectangle.height,
            .right_x = draw.rectangle.right_x,
            .right_y = draw.rectangle.right_y,
            .color_r = linear_color[0],
            .color_g = linear_color[1],
            .color_b = linear_color[2],
            .color_a = linear_color[3],
            .uv_min_x = uv_bounds.min_x,
            .uv_min_y = uv_bounds.min_y,
            .uv_max_x = uv_bounds.max_x,
            .uv_max_y = uv_bounds.max_y,
            .inv_texture_width = 1.0 / @as(f32, @floatFromInt(target_texture.width)),
            .inv_texture_height = 1.0 / @as(f32, @floatFromInt(target_texture.height)),
            .texture_index = target_slot_index,
            .sampler_index = sampler_index,
        };
        self.stats.quad_count += 1;
    }

    fn pushText(
        self: *QuadBatchRecorder,
        draw: Renderer.DrawTextCommand,
        string_bytes: []const u8,
    ) void {
        if (!self.active_scissor_nonempty) return;
        assert(self.active_view != null);
        assert(@as(usize, draw.string_offset) + @as(usize, draw.string_len) <= string_bytes.len);

        const monogram = Renderer.monogram;
        const text = string_bytes[draw.string_offset..][0..draw.string_len];
        var lines = Renderer.TextLines.init(text, draw.config);
        var row: u32 = 0;
        while (lines.next()) |line| : (row += 1) {
            const glyph_y = draw.y + @as(f32, @floatFromInt(row)) * lines.glyph_height;
            for (line, 0..) |character, column| {
                if (character == ' ') continue;

                const glyph_x = draw.x + @as(f32, @floatFromInt(column)) * lines.glyph_width;
                const origin = monogram.glyphOrigin(character);
                self.pushRectangle(.{
                    .rectangle = Renderer.RectangleGeometry.init(
                        glyph_x,
                        glyph_y,
                        lines.glyph_width,
                        lines.glyph_height,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    .texture = draw.font,
                    .source_rect = .{
                        .x = origin.x,
                        .y = origin.y,
                        .width = monogram.cell_width,
                        .height = monogram.cell_height,
                    },
                    .filter = .nearest,
                    .tint_srgb = draw.config.tint_srgb,
                });
            }
        }
    }
};

const RecordedQuadPass = struct {
    stats: Renderer.DrawStats = .{},
    dropped_quad_count: u32 = 0,
};

/// Records batched 2D quad/text draws inside the caller's active Dynamic Rendering pass.
fn recordQuadDraws(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    extent: vk.Extent2D,
    frame_index: u32,
    quad_pipeline: *const QuadPipeline,
    quad_buffer: *const HostBuffer,
    quad_resources: QuadResources,
    frontend_commands: *const Renderer.CommandBuffer,
    draw_count_max: u32,
) RecordedQuadPass {
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(frame_index < TextureTable.frames_in_flight_max);
    assert(quad_pipeline.handle != .null);
    assert(quad_pipeline.layout != .null);
    assert(quad_buffer.handle != .null);
    assert(draw_count_max > 0);
    const bindless_set = quad_resources.textures.bindless_sets[@as(usize, frame_index)];
    assert(bindless_set != .null);

    const extent_width_u16: u16 = @intCast(extent.width);
    const extent_height_u16: u16 = @intCast(extent.height);
    const frame_quads = quad_buffer.mappedSlice(GpuQuad, draw_count_max);
    const string_bytes = frontend_commands.string_bytes[0..frontend_commands.string_bytes_used];

    // Keep the Vulkan viewport full-screen; `CommandBuffer.screenFromWorld` outputs full-target
    // pixel coordinates and `set_view` clips each view via dynamic scissor rectangles.
    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(extent.width),
        .height = @floatFromInt(extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    vk_device.cmdBindPipeline(command_buffer, .graphics, quad_pipeline.handle);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});

    const buffer_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = quad_buffer.handle,
        .offset = 0,
        .range = quad_buffer.size_bytes,
    }};
    const nearest_sampler_info = [_]vk.DescriptorImageInfo{.{
        .sampler = quad_resources.samplers.nearest,
        .image_view = .null,
        .image_layout = .undefined,
    }};
    const linear_sampler_info = [_]vk.DescriptorImageInfo{.{
        .sampler = quad_resources.samplers.bilinear,
        .image_view = .null,
        .image_layout = .undefined,
    }};
    vk_device.cmdPushDescriptorSet(command_buffer, .graphics, quad_pipeline.layout, 0, &.{
        .{
            .dst_set = .null,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_buffer,
            .p_buffer_info = &buffer_infos,
        },
        .{
            .dst_set = .null,
            .dst_binding = 1,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .sampler,
            .p_image_info = &nearest_sampler_info,
        },
        .{
            .dst_set = .null,
            .dst_binding = 2,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .sampler,
            .p_image_info = &linear_sampler_info,
        },
    });
    vk_device.cmdBindDescriptorSets(
        command_buffer,
        .graphics,
        quad_pipeline.layout,
        1,
        &.{bindless_set},
        null,
    );

    var batch: QuadBatchRecorder = .{
        .vk_device = vk_device,
        .command_buffer = command_buffer,
        .quad_pipeline = quad_pipeline,
        .quad_resources = quad_resources,
        .frame_quads = frame_quads,
        .extent = extent,
        .draw_count_max = draw_count_max,
    };

    for (frontend_commands.commands.items) |command| {
        switch (command) {
            .clear_screen => |clear| batch.clearActiveViewport(clear),
            .set_view => |view| batch.setView(view, extent_width_u16, extent_height_u16),
            .draw_rectangle => |draw| batch.pushRectangle(draw),
            .draw_text => |draw| batch.pushText(draw, string_bytes),
        }
    }

    batch.flush();
    return .{
        .stats = batch.stats,
        .dropped_quad_count = batch.dropped_quad_count,
    };
}

fn recordQuadCommands(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    timestamps: *GPUTimestamps,
    image: vk.Image,
    image_view: vk.ImageView,
    extent: vk.Extent2D,
    frame_index: u32,
    quad_pipeline: *const QuadPipeline,
    quad_buffer: *const HostBuffer,
    quad_resources: QuadResources,
    frontend_commands: *const Renderer.CommandBuffer,
    draw_count_max: u32,
) !RecordedQuadPass {
    assert(image != .null);
    assert(image_view != .null);
    assert(quad_resources.textures.count >= 2);
    assert(quad_resources.textures.whiteTexture().view != .null);
    assert(quad_resources.textures.missingTexture().view != .null);

    const clear_color = srgbColorToLinear(.{
        .r = frontend_commands.clear_color.r,
        .g = frontend_commands.clear_color.g,
        .b = frontend_commands.clear_color.b,
        .a = 1.0,
    });

    try beginTimedCommandBuffer(vk_device, command_buffer, timestamps);

    // Everything before this layout change must finish `color_attachment_output`, pairing with
    // `image_available` wait in `queueSubmit2`. Everything after must wait before entering
    // `color_attachment_output` and invalidate the color attachment write cache.
    const to_color_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .color_attachment_output = true },
        .target_access_mask = .{ .color_attachment_write = true },
        .old_layout = .undefined,
        .new_layout = .color_attachment_optimal,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_color_barriers.len,
        .p_image_memory_barriers = &to_color_barriers,
    });

    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = image_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = clear_color } },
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
    const quad_result = recordQuadDraws(
        vk_device,
        command_buffer,
        extent,
        frame_index,
        quad_pipeline,
        quad_buffer,
        quad_resources,
        frontend_commands,
        draw_count_max,
    );
    vk_device.cmdEndRendering(command_buffer);

    // Flush color attachment writes before transitioning to `present_src_khr`; the semaphore
    // signaled at `.all_commands` makes the layout transition visible to the presentation engine.
    const to_present_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{ .color_attachment_write = true },
        .target_stage_mask = .{},
        .target_access_mask = .{},
        .old_layout = .color_attachment_optimal,
        .new_layout = .present_src_khr,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_present_barriers.len,
        .p_image_memory_barriers = &to_present_barriers,
    });

    try endTimedCommandBuffer(vk_device, command_buffer, timestamps);
    return quad_result;
}

const RecordedScene3DStats = struct {
    stats: Renderer.DrawStats,
    stats_3d: Renderer.DrawStats3D,
    dropped_quad_count: u32 = 0,
};

/// Finds the lights that a submitted character can cast a shadow in.
fn findNearbyCharacters(
    scene: *const Scene3D,
    commands: *const Renderer.CommandBuffer3D,
) PointLights.NearbyCharacters {
    const shadowed_lights = commands.shadowedPointLightSlice();
    assert(shadowed_lights.len <= PointLights.shadowed_capacity_max);

    var has_nearby_characters: PointLights.NearbyCharacters = .{};
    for (shadowed_lights, 0..) |entry, index| {
        const light = entry.light;
        const reach_meters = PointLights.characterReach(light);
        // A reach of 0 turns character shadows off, even for someone standing in the light.
        if (reach_meters == 0.0) continue;
        has_nearby_characters.shadowed_lights[index] = scene.skinnedDrawsReachSphere(
            commands.skinnedDrawSlice(),
            light.position,
            reach_meters,
        );
    }
    if (commands.character_light) |light| {
        if (light.character_shadows) |shadows| {
            has_nearby_characters.character_light = scene.skinnedDrawsReachSphere(
                commands.skinnedDrawSlice(),
                shadows.ground_center,
                shadows.range_meters,
            );
        }
    }
    return has_nearby_characters;
}

fn recordScene3DCommands(
    device: *const Device,
    offscreen_command_buffer: vk.CommandBuffer,
    present_command_buffer: vk.CommandBuffer,
    timestamps: *GPUTimestamps,
    image: vk.Image,
    image_view: vk.ImageView,
    extent: vk.Extent2D,
    frame_index: u32,
    pipeline_3d: *Pipeline3D,
    quad_pipeline: *const QuadPipeline,
    quad_buffer: *const HostBuffer,
    quad_resources: QuadResources,
    commands_3d: *const Renderer.CommandBuffer3D,
    draw_count_max: u32,
) !RecordedScene3DStats {
    assert(image != .null);
    assert(image_view != .null);
    assert(pipeline_3d.scene.pipeline.color_format == PostProcess.hdr_format);
    const vk_device = device.vk_device;

    const clear_color = srgbColorToLinear(.{
        .r = commands_3d.clear_color.r,
        .g = commands_3d.clear_color.g,
        .b = commands_3d.clear_color.b,
        .a = 1.0,
    });

    const environment = pipeline_3d.frame_environment.?;
    const hdr_image = &pipeline_3d.post_process.hdr_image;
    const debug_irradiance_only = commands_3d.debug_view == .gi_irradiance or
        commands_3d.debug_view == .gi_cascade_mask;
    const debug_specular_only = commands_3d.debug_view == .gi_specular;
    const gi_active = environment.gi.enabled and
        commands_3d.debug_view.usesGI() and
        (!debug_specular_only or environment.gi.specular_enabled);
    // Mesh shading matches `.lit` in the GI debug views, so they trace the same bounce light;
    // `recordPass` itself suppresses specular output in the irradiance views.
    const specular_gi_active = gi_active and environment.gi.specular_enabled;
    const render_extent = pipeline_3d.render_extent;
    const hiz_mip_count = pipeline_3d.hiz.chain.mip_count;
    assert(hiz_mip_count >= 1);
    const point_light_tile_mip = @min(PointLights.tile_hiz_mip_target, hiz_mip_count - 1);
    const point_light_tile_extent =
        pipeline_3d.hiz.chain.mip_extents[@as(usize, point_light_tile_mip)];
    // Known before recording so a frame without visible lights skips the pass and its timestamp.
    const prepared_point_lights = if (commands_3d.debug_view.usesGI())
        pipeline_3d.point_lights.preparePass(&.{
            .extent = render_extent,
            .tile_extent = point_light_tile_extent,
            .tile_hiz_mip = point_light_tile_mip,
            .frame_index = frame_index,
            .view = commands_3d.view,
            .unshadowed_lights = commands_3d.unshadowedPointLightSlice(),
            .shadowed_lights = commands_3d.shadowedPointLightSlice(),
            .has_nearby_characters = findNearbyCharacters(&pipeline_3d.scene, commands_3d),
            .character_light = commands_3d.character_light,
        })
    else
        PointLights.PreparedPass{};
    const point_lights_active = prepared_point_lights.totalCount() > 0;

    // --- Submit 0 (offscreen): Shadow, MRT Mesh, Hi-Z, Point Lights, Radiance Cascades, Bloom ---
    try beginTimedCommandBuffer(vk_device, offscreen_command_buffer, timestamps);

    // Always merge Radiance Cascades compute read stages so disabling GI on frame N still
    // serializes against frame N-1's compute reads of the shared G-Buffer and Hi-Z images.
    const hdr_prior_read_stage = PostProcess.hdr_last_read_stage.merge(
        RadianceCascades.hdr_read_stage,
    );
    const gbuffer_read_stage = PostProcess.gbuffer_read_stage.merge(
        RadianceCascades.gbuffer_read_stage,
    ).merge(PointLights.gbuffer_read_stage);
    const hiz_read_stage = PostProcess.hiz_read_stage.merge(
        RadianceCascades.hiz_read_stage,
    ).merge(PointLights.hiz_read_stage);
    var character_target_buffer: [Scene3D.character_target_count_max]ShadowMap.DepthTarget =
        undefined;
    var stats_3d = pipeline_3d.scene.recordMeshPass(
        device,
        quad_resources.textures,
        &pipeline_3d.shadow_map,
        pipeline_3d.point_lights.characterTargets(
            prepared_point_lights,
            &character_target_buffer,
        ),
        offscreen_command_buffer,
        hdr_image.image,
        hdr_image.view,
        hdr_prior_read_stage,
        gbuffer_read_stage,
        HiZPyramid.depth_read_stage,
        render_extent,
        frame_index,
        clear_color,
        environment.lighting,
        environment.shadow,
        gi_active,
        specular_gi_active,
        commands_3d,
        timestamps,
    );
    timestamps.write(vk_device, offscreen_command_buffer, .mesh);

    pipeline_3d.hiz.recordBuild(
        device,
        offscreen_command_buffer,
        &pipeline_3d.scene.depth_image,
        commands_3d.view.projection,
        commands_3d.view.clip_near,
        commands_3d.view.clip_far,
        hiz_read_stage,
    );
    timestamps.write(vk_device, offscreen_command_buffer, .hiz);

    if (point_lights_active) {
        pipeline_3d.point_lights.recordPass(
            device,
            offscreen_command_buffer,
            prepared_point_lights,
            &.{
                .hdr_image = hdr_image,
                .hiz_view = pipeline_3d.hiz.chain.image.view,
                .normal_roughness_view = pipeline_3d.scene.normal_roughness_image.view,
                .albedo_ao_view = pipeline_3d.scene.albedo_ao_image.view,
                .metallic_view = pipeline_3d.scene.metallic_image.view,
                .extent = render_extent,
                .tile_extent = point_light_tile_extent,
                .frame_index = frame_index,
            },
        );
        timestamps.write(vk_device, offscreen_command_buffer, .point_lights);
    }
    stats_3d.point_light_count = prepared_point_lights.totalCount();
    stats_3d.shadowed_point_light_count = prepared_point_lights.shadowed_count;
    stats_3d.downgraded_point_light_count = commands_3d.downgraded_point_light_count;
    stats_3d.dropped_point_light_count = commands_3d.dropped_point_light_count;

    if (gi_active) {
        pipeline_3d.radiance_cascades.recordPass(device, offscreen_command_buffer, &.{
            .hdr_image = hdr_image,
            .hiz_view = pipeline_3d.hiz.chain.image.view,
            .normal_roughness_view = pipeline_3d.scene.normal_roughness_image.view,
            .albedo_ao_view = pipeline_3d.scene.albedo_ao_image.view,
            .metallic_view = pipeline_3d.scene.metallic_image.view,
            .frame_index = frame_index,
            .view = commands_3d.view,
            .lighting = environment.lighting,
            .gi = environment.gi,
            .debug_irradiance_only = debug_irradiance_only,
            .debug_cascade_mask = commands_3d.debug_view == .gi_cascade_mask,
            .debug_specular_only = debug_specular_only,
            .timestamps = timestamps,
        });
        timestamps.write(vk_device, offscreen_command_buffer, .gi_upsample);
    } else {
        pipeline_3d.radiance_cascades.discardIrradianceHistory();
    }

    const bloom_enabled = pipeline_3d.post_process.recordOffscreenBloomPass(
        device,
        offscreen_command_buffer,
        render_extent,
        environment.post_process,
        commands_3d.debug_view,
    );

    if (bloom_enabled) timestamps.write(vk_device, offscreen_command_buffer, .bloom);
    try endTimedCommandBuffer(vk_device, offscreen_command_buffer, timestamps);

    // --- Submit 1 (swapchain): Single merged ToneMap + 2D HUD render pass and present ---
    try beginTimedCommandBuffer(vk_device, present_command_buffer, timestamps);

    const swapchain_to_color = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .color_attachment_output = true },
        .target_access_mask = .{ .color_attachment_write = true },
        .old_layout = .undefined,
        .new_layout = .color_attachment_optimal,
    })};
    vk_device.cmdPipelineBarrier2(present_command_buffer, &.{
        .image_memory_barrier_count = swapchain_to_color.len,
        .p_image_memory_barriers = &swapchain_to_color,
    });

    // Fullscreen tone-map overwrites every pixel, so `.dont_care` skips an unnecessary clear;
    // drawing any 2D HUD overlay in the same render pass relies on Vulkan rasterization order to
    // blend directly against on-chip tile memory without a barrier or second render encoder.
    const swapchain_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = image_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .dont_care,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
    }};
    vk_device.cmdBeginRendering(present_command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = swapchain_attachments.len,
        .p_color_attachments = &swapchain_attachments,
    });

    pipeline_3d.post_process.recordToneMapDraw(
        device,
        present_command_buffer,
        extent,
        environment.post_process,
        bloom_enabled,
        .{
            .debug_view = commands_3d.debug_view,
            .hiz_mip = commands_3d.debug_hiz_mip,
            .projection = commands_3d.view.projection,
            .clip_near = commands_3d.view.clip_near,
            .clip_far = commands_3d.view.clip_far,
            .gi_active = if (debug_specular_only) specular_gi_active else gi_active,
            .hiz_view = pipeline_3d.hiz.chain.image.view,
            .hiz_mip_count = pipeline_3d.hiz.chain.mip_count,
            .normal_roughness_view = pipeline_3d.scene.normal_roughness_image.view,
            .albedo_ao_view = pipeline_3d.scene.albedo_ao_image.view,
        },
    );

    var overlay_result: RecordedQuadPass = .{};
    if (commands_3d.hasOverlay2DDraws()) {
        overlay_result = recordQuadDraws(
            vk_device,
            present_command_buffer,
            extent,
            frame_index,
            quad_pipeline,
            quad_buffer,
            quad_resources,
            commands_3d.overlay_2d.?,
            draw_count_max,
        );
    }

    vk_device.cmdEndRendering(present_command_buffer);

    const to_present_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{ .color_attachment_write = true },
        .target_stage_mask = .{},
        .target_access_mask = .{},
        .old_layout = .color_attachment_optimal,
        .new_layout = .present_src_khr,
    })};
    vk_device.cmdPipelineBarrier2(present_command_buffer, &.{
        .image_memory_barrier_count = to_present_barriers.len,
        .p_image_memory_barriers = &to_present_barriers,
    });

    timestamps.write(vk_device, present_command_buffer, .tonemap_hud);
    try endTimedCommandBuffer(vk_device, present_command_buffer, timestamps);
    return .{
        .stats = overlay_result.stats,
        .stats_3d = stats_3d,
        .dropped_quad_count = overlay_result.dropped_quad_count,
    };
}

const FrameSync = struct {
    command_pool: vk.CommandPool,
    offscreen_command_buffer: vk.CommandBuffer,
    command_buffer: vk.CommandBuffer,
    image_available: vk.Semaphore,
    in_flight_fence: vk.Fence,
    timestamp_query_pool: vk.QueryPool,
    /// Timestamps of this slot's last submission, read back once its fence signals.
    timestamps_submitted: GPUTimestamps = .{},
    quad_buffer: HostBuffer,

    const count_max: u32 = 2;

    const InitError =
        HostBuffer.InitError ||
        vk.DeviceWrapper.CreateCommandPoolError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.CreateSemaphoreError ||
        vk.DeviceWrapper.CreateFenceError ||
        vk.DeviceWrapper.CreateQueryPoolError;

    fn init(
        device: *const Device,
        quad_buffer_size_bytes: vk.DeviceSize,
    ) InitError!FrameSync {
        assert(device.surface != .null);
        assert(quad_buffer_size_bytes > 0);
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        // Reset the pool once per frame so transient command buffer memory is reclaimed in bulk.
        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{ .transient = true },
            .queue_family_index = device.selected_device.graphics_queue_family,
        }, null);
        errdefer vk_device.destroyCommandPool(logical_device, command_pool, null);
        assert(command_pool != .null);

        var command_buffers: [2]vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);
        const offscreen_command_buffer = command_buffers[0];
        const command_buffer = command_buffers[1];

        const image_available = try vk_device.createSemaphore(logical_device, &.{
            .flags = .{},
        }, null);
        errdefer vk_device.destroySemaphore(logical_device, image_available, null);
        assert(image_available != .null);

        // Start signaled so frame 0 does not deadlock on the initial waitForFences.
        const in_flight_fence = try vk_device.createFence(logical_device, &.{
            .flags = .{ .signaled = true },
        }, null);
        errdefer vk_device.destroyFence(logical_device, in_flight_fence, null);
        assert(in_flight_fence != .null);

        const timestamp_query_pool: vk.QueryPool = if (device.supportsGpuTimestamps()) blk: {
            const pool = try vk_device.createQueryPool(logical_device, &.{
                .query_type = .timestamp,
                .query_count = gpu_timestamps.mark_count_max,
                .pipeline_statistics = .{},
            }, null);
            assert(pool != .null);
            break :blk pool;
        } else .null;
        errdefer if (timestamp_query_pool != .null) {
            vk_device.destroyQueryPool(logical_device, timestamp_query_pool, null);
        };

        var quad_buffer = try HostBuffer.init(
            device,
            quad_buffer_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer quad_buffer.deinit(device);

        return .{
            .command_pool = command_pool,
            .offscreen_command_buffer = offscreen_command_buffer,
            .command_buffer = command_buffer,
            .image_available = image_available,
            .in_flight_fence = in_flight_fence,
            .timestamp_query_pool = timestamp_query_pool,
            .quad_buffer = quad_buffer,
        };
    }

    fn deinit(self: *FrameSync, device: *const Device) void {
        assert(self.command_pool != .null);
        assert(self.image_available != .null);
        assert(self.in_flight_fence != .null);
        assert(self.quad_buffer.handle != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        self.quad_buffer.deinit(device);
        if (self.timestamp_query_pool != .null) {
            vk_device.destroyQueryPool(logical_device, self.timestamp_query_pool, null);
        }
        vk_device.destroyFence(logical_device, self.in_flight_fence, null);
        vk_device.destroySemaphore(logical_device, self.image_available, null);
        vk_device.destroyCommandPool(logical_device, self.command_pool, null);

        self.command_pool = .null;
        self.offscreen_command_buffer = undefined;
        self.command_buffer = undefined;
        self.image_available = .null;
        self.in_flight_fence = .null;
        self.timestamp_query_pool = .null;
        self.timestamps_submitted = .{};

        assert(self.command_pool == .null);
        assert(self.image_available == .null);
        assert(self.in_flight_fence == .null);
        assert(self.timestamp_query_pool == .null);
        assert(self.quad_buffer.handle == .null);
    }

    fn initAll(
        device: *const Device,
        quad_buffer_size_bytes: vk.DeviceSize,
    ) InitError![count_max]FrameSync {
        comptime assert(count_max > 0);
        assert(quad_buffer_size_bytes > 0);

        var frames: [count_max]FrameSync = undefined;
        var frame_count_initialized: u32 = 0;
        errdefer deinitSlice(device, frames[0..@as(usize, frame_count_initialized)]);

        for (&frames) |*frame| {
            frame.* = try FrameSync.init(device, quad_buffer_size_bytes);
            frame_count_initialized += 1;
        }

        assert(frame_count_initialized == count_max);
        return frames;
    }

    fn deinitAll(device: *const Device, frames: *[count_max]FrameSync) void {
        deinitSlice(device, frames);
    }

    fn deinitSlice(device: *const Device, frames: []FrameSync) void {
        assert(frames.len <= count_max);

        var frame_index: u32 = @intCast(frames.len);
        while (frame_index > 0) {
            frame_index -= 1;
            const frame = &frames[@as(usize, frame_index)];
            assert(frame.command_pool != .null);
            frame.deinit(device);
            assert(frame.command_pool == .null);
        }
    }
};

test "resolveSwapchainRenderTarget applies supported scale during swapchain recreate" {
    const fullscreen: vk.Extent2D = .{ .width = 2560, .height = 1440 };
    const toggled = resolveSwapchainRenderTarget(fullscreen, 1.0, 0.5, true);
    try std.testing.expectEqual(@as(f32, 0.5), toggled.scale);
    try std.testing.expectEqual(@as(u32, 1280), toggled.extent.width);
    try std.testing.expectEqual(@as(u32, 720), toggled.extent.height);

    const retina: vk.Extent2D = .{ .width = 2880, .height = 1864 };
    const scaled = resolveSwapchainRenderTarget(retina, 1.0, 0.5, true);
    try std.testing.expectEqual(@as(f32, 0.5), scaled.scale);
    try std.testing.expectEqual(@as(u32, 1440), scaled.extent.width);
    try std.testing.expectEqual(@as(u32, 932), scaled.extent.height);

    const unsupported = resolveSwapchainRenderTarget(retina, 0.5, 2.0, false);
    try std.testing.expectEqual(@as(f32, 0.5), unsupported.scale);
    try std.testing.expectEqual(@as(u32, 1440), unsupported.extent.width);
    try std.testing.expectEqual(@as(u32, 932), unsupported.extent.height);

    const two_d = resolveSwapchainRenderTarget(fullscreen, 0.75, null, true);
    try std.testing.expectEqual(@as(f32, 0.75), two_d.scale);
    try std.testing.expectEqual(@as(u32, 1920), two_d.extent.width);
    try std.testing.expectEqual(@as(u32, 1080), two_d.extent.height);
}

test {
    _ = resources;
    _ = ShadowMap;
    _ = CharacterMap;
    _ = PlayerShadowMap;
    _ = Scene3D;
    _ = PointLights;
    _ = RadianceCascades;
    _ = gpu_timestamps;
}
