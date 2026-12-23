//! Hi-Z tiled deferred analytical point-light pass (Post-Hi-Z, Pre-RC).
//!
//! 1. `cullTilesMain` (compute, 1 thread per Hi-Z mip-3 8x8 tile) intersects every visible light's
//!    view-space sphere against the tile's conservative Hi-Z AABB and writes a 48-byte bitmask
//!    supporting up to 256 unshadowed lights, 96 shadowed ones and the character light.
//! 2. `reduceCharacterMapMain` (compute) finds the tallest point of every block of the characters'
//!    top-down map, which the mesh pass has just drawn.
//! 3. `traceCoarseShadowsMain` + `traceShadowsMain` (compute, half-res mask) let every pixel pick
//!    the two shadowed lights that matter most to it, so their number does not change the cost. It
//!    sends one ray to each through two top-down height maps: the baked scenery, and the
//!    characters, whose undersides are known too. For the character light it looks characters
//!    up in the player's shadow map instead. `settleShadowsMain` runs in between and finds the
//!    blocks where the coarse rays agree, whose pixels need no rays of their own.
//! 4. `softenShadowsHorizontalMain` + `softenShadowsVerticalMain` (compute, half-res) blur those
//!    rays into penumbras.
//! 5. `shadeVertexMain` + `shadeFragmentMain` (one fullscreen triangle, additive RGB blend onto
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

const CharacterMap = @import("character_map.zig");
const Device = @import("device.zig");
const HeightMap = @import("../height_map.zig");
const PlayerShadowMap = @import("player_shadow_map.zig");
const Scene3D = @import("scene_3d.zig");
const SceneryHeights = @import("scenery_heights.zig");
const ShadowMap = @import("shadow_map.zig");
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
/// Half-resolution visibility of the lights that matter most to each pixel. Traced, then blurred
/// through `scratch_shadow_mask` and back if any light has a size.
shadow_mask: GPUImage,
scratch_shadow_mask: GPUImage,
/// Every `coarse_spacing`th texel of `shadow_mask` in each direction, traced first.
coarse_shadow_mask: GPUImage,
/// What those settle for the blocks between them. The full mask only traces the rest.
settled_shadow_mask: GPUImage,
scenery_heights: ?SceneryHeights,
character_map: CharacterMap,
player_shadow_map: PlayerShadowMap,
tile_capacity: u32,
light_capacity: u32,

pub const frames_in_flight_max: u32 = 2;
pub const unshadowed_capacity_max: u32 = 256;
/// One bit each in `PointLightTileMask.shadowed`. The shadow mask stores an index in 8 bits, so it
/// has room for more.
pub const shadowed_capacity_max: u32 = 96;
/// Which lights a texel is about, their visibility, and the depth it was traced at. The blur and
/// the upsample need all of it for every tap; `packShadowMask` in `point_lights.slang` has the
/// layout.
pub const shadow_mask_format: vk.Format = .r32g32_uint;
pub const tile_hiz_mip_target: u32 = 3;
pub const cull_workgroup_size: u32 = 8;
pub const shadow_workgroup_size: u32 = 8;
/// Texels of the shadow mask from one coarse ray to the next. Matches `point_lights.slang`.
const coarse_spacing: u32 = 4;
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
pub const SceneryError = SceneryHeights.InitError || vk.DeviceWrapper.DeviceWaitIdleError;

pub const PrepareInputs = struct {
    extent: vk.Extent2D,
    tile_extent: vk.Extent2D,
    tile_hiz_mip: u32,
    frame_index: u32,
    view: View3D,
    unshadowed_lights: []const PointLightEntry,
    shadowed_lights: []const PointLightEntry,
    /// Per shadowed light: whether a character is close enough to cast a shadow in it. The other
    /// lights only trace scenery, and without any the maps of characters are not drawn.
    has_nearby_characters: NearbyCharacters,
    character_light: ?Renderer.CharacterLight3D,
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

/// Whether a submitted character can cast a shadow in each light.
pub const NearbyCharacters = struct {
    shadowed_lights: [shadowed_capacity_max]bool = @splat(false),
    character_light: bool = false,
};

pub const PreparedPass = struct {
    unshadowed_count: u32 = 0,
    shadowed_count: u32 = 0,
    has_character_light: bool = false,
    has_soft_shadows: bool = false,
    /// `null` when no character stands near a shadowed light.
    character_map: ?CharacterMap.Placement = null,
    /// `null` when nobody can cast a shadow in the character light.
    player_shadow_map: ?PlayerShadowMap.Placement = null,

    pub fn totalCount(self: PreparedPass) u32 {
        return self.unshadowed_count + self.shadowed_count +
            @intFromBool(self.has_character_light);
    }

    fn hasShadows(self: PreparedPass) bool {
        return self.shadowed_count > 0 or self.has_character_light;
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
    has_character_light: u32,
    screen_extent: [2]u32,
    tile_extent: [2]u32,
    shadow_mask_extent: [2]u32,
    unshadowed_count: u32,
    shadowed_count: u32,
    tile_hiz_mip: u32,
    is_orthographic: u32,
    scenery_level_count: u32,
    scenery_origin_xz: [2]f32,
    scenery_extent: [2]f32,
    scenery_texel_size: f32,
    character_map_texel_size: f32,
    character_map_origin_xz: [2]f32,
    character_map_top: f32,
    character_map_height_range: f32,
    character_light_origin: [3]f32,
    player_map_source_radius: f32,
    player_map_center_xz: [2]f32,
    player_map_range: f32,
    player_map_drop: f32,
    player_map_clip_far: f32,
};

// Scalar-layout match for `struct GPUPointLight` in `point_lights.slang`.
const GPUPointLight = extern struct {
    position: [3]f32,
    mode: Mode,
    radiance: [3]f32,
    inv_radius_sq: f32,
    view_position: [3]f32,
    highlight_radius: f32,
    room_min_xz: [2]f32,
    room_max_xz: [2]f32,
    source_radius: f32,
    character_shadow_distance: f32,

    // Values match the `point_light_mode_*` constants in `point_lights.slang`.
    const Mode = enum(u32) {
        physical = 0,
        fill = 1,
        fill_with_highlight = 2,
        character = 3,
    };
};

// Scalar-layout match for `struct PointLightTileMask` in `point_lights.slang`.
const PointLightTileMask = extern struct {
    unshadowed_lo: [4]u32,
    unshadowed_hi: [4]u32,
    shadowed: [3]u32,
    has_character_light: u32,
};

comptime {
    assert(shader_bytes.len > 0);
    assert(shader_bytes.len % @sizeOf(u32) == 0);
    assert(unshadowed_capacity_max == 8 * 32);
    assert(shadowed_capacity_max == 3 * 32);
    // The two highest indices stand for "no light" and "not settled".
    assert(shadowed_capacity_max < std.math.maxInt(u8) - 1);
    assert(@sizeOf(PointLightFrameUniforms) == 328);
    assert(@offsetOf(PointLightFrameUniforms, "view_matrix") == 0);
    assert(@offsetOf(PointLightFrameUniforms, "inverse_view_matrix") == 64);
    assert(@offsetOf(PointLightFrameUniforms, "projection_matrix") == 128);
    assert(@offsetOf(PointLightFrameUniforms, "camera_position") == 192);
    assert(@offsetOf(PointLightFrameUniforms, "has_character_light") == 204);
    assert(@offsetOf(PointLightFrameUniforms, "screen_extent") == 208);
    assert(@offsetOf(PointLightFrameUniforms, "tile_extent") == 216);
    assert(@offsetOf(PointLightFrameUniforms, "shadow_mask_extent") == 224);
    assert(@offsetOf(PointLightFrameUniforms, "unshadowed_count") == 232);
    assert(@offsetOf(PointLightFrameUniforms, "shadowed_count") == 236);
    assert(@offsetOf(PointLightFrameUniforms, "tile_hiz_mip") == 240);
    assert(@offsetOf(PointLightFrameUniforms, "is_orthographic") == 244);
    assert(@offsetOf(PointLightFrameUniforms, "scenery_level_count") == 248);
    assert(@offsetOf(PointLightFrameUniforms, "scenery_origin_xz") == 252);
    assert(@offsetOf(PointLightFrameUniforms, "scenery_extent") == 260);
    assert(@offsetOf(PointLightFrameUniforms, "scenery_texel_size") == 268);
    assert(@offsetOf(PointLightFrameUniforms, "character_map_texel_size") == 272);
    assert(@offsetOf(PointLightFrameUniforms, "character_map_origin_xz") == 276);
    assert(@offsetOf(PointLightFrameUniforms, "character_map_top") == 284);
    assert(@offsetOf(PointLightFrameUniforms, "character_map_height_range") == 288);
    assert(@offsetOf(PointLightFrameUniforms, "character_light_origin") == 292);
    assert(@offsetOf(PointLightFrameUniforms, "player_map_source_radius") == 304);
    assert(@offsetOf(PointLightFrameUniforms, "player_map_center_xz") == 308);
    assert(@offsetOf(PointLightFrameUniforms, "player_map_range") == 316);
    assert(@offsetOf(PointLightFrameUniforms, "player_map_drop") == 320);
    assert(@offsetOf(PointLightFrameUniforms, "player_map_clip_far") == 324);
    assert(@sizeOf(GPUPointLight) == 72);
    assert(@offsetOf(GPUPointLight, "position") == 0);
    assert(@offsetOf(GPUPointLight, "mode") == 12);
    assert(@offsetOf(GPUPointLight, "radiance") == 16);
    assert(@offsetOf(GPUPointLight, "inv_radius_sq") == 28);
    assert(@offsetOf(GPUPointLight, "view_position") == 32);
    assert(@offsetOf(GPUPointLight, "room_min_xz") == 48);
    assert(@offsetOf(GPUPointLight, "room_max_xz") == 56);
    assert(@offsetOf(GPUPointLight, "highlight_radius") == 44);
    assert(@offsetOf(GPUPointLight, "source_radius") == 64);
    assert(@offsetOf(GPUPointLight, "character_shadow_distance") == 68);
    assert(@sizeOf(PointLightTileMask) == 48);
    assert(@offsetOf(PointLightTileMask, "unshadowed_lo") == 0);
    assert(@offsetOf(PointLightTileMask, "unshadowed_hi") == 16);
    assert(@offsetOf(PointLightTileMask, "shadowed") == 32);
    assert(@offsetOf(PointLightTileMask, "has_character_light") == 44);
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
    var shadow_mask = try createShadowMaskImage(device, shadow_extent);
    errdefer shadow_mask.deinit(device);

    var scratch_shadow_mask = try createShadowMaskImage(device, shadow_extent);
    errdefer scratch_shadow_mask.deinit(device);

    var coarse_shadow_mask = try createShadowMaskImage(device, coarseMaskExtent(shadow_extent));
    errdefer coarse_shadow_mask.deinit(device);

    var settled_shadow_mask = try createShadowMaskImage(device, coarseMaskExtent(shadow_extent));
    errdefer settled_shadow_mask.deinit(device);

    var character_map = try CharacterMap.init(device);
    errdefer character_map.deinit(device);

    const player_shadow_map = try PlayerShadowMap.init(device);

    light_buffers[0].logSummary("Per-frame 3D point light SSBO");
    tile_mask_buffer.logSummary("3D point light Hi-Z tile mask SSBO");
    shadow_mask.logSummary("3D point light half-res shadow mask");

    return .{
        .pipelines = pipelines,
        .uniform_buffers = uniform_buffers,
        .light_buffers = light_buffers,
        .tile_mask_buffer = tile_mask_buffer,
        .shadow_mask = shadow_mask,
        .scratch_shadow_mask = scratch_shadow_mask,
        .coarse_shadow_mask = coarse_shadow_mask,
        .settled_shadow_mask = settled_shadow_mask,
        .scenery_heights = null,
        .character_map = character_map,
        .player_shadow_map = player_shadow_map,
        .tile_capacity = tile_capacity,
        .light_capacity = effective_capacity,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.pipelines.cull_handle != .null);
    assert(self.pipelines.trace_shadows_handle != .null);
    assert(self.pipelines.shade_handle != .null);
    assert(self.tile_mask_buffer.handle != .null);

    self.player_shadow_map.deinit(device);
    self.character_map.deinit(device);
    if (self.scenery_heights) |*scenery_heights| scenery_heights.deinit(device);
    self.settled_shadow_mask.deinit(device);
    self.coarse_shadow_mask.deinit(device);
    self.scratch_shadow_mask.deinit(device);
    self.shadow_mask.deinit(device);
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

/// Replaces the scenery that blocks shadowed lights. Stalls until the GPU is idle, so call it when
/// a level loads, never per frame. Keeps the previous scenery on failure.
pub fn setSceneryHeightMap(
    self: *Self,
    device: *const Device,
    transfer: *resources.TransferContext,
    height_map: *const HeightMap,
) SceneryError!void {
    const replacement = try SceneryHeights.init(device, transfer, height_map);
    errdefer {
        var unused = replacement;
        unused.deinit(device);
    }
    try device.vk_device.deviceWaitIdle(device.logical_device);

    if (self.scenery_heights) |*previous| previous.deinit(device);
    self.scenery_heights = replacement;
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
    const needs_shadow_mask = !imageMatchesExtent(&self.shadow_mask, required_shadow_extent);
    if (!needs_tile_buffer and !needs_shadow_mask) return;

    var replacement_tiles: ?DeviceBuffer = if (needs_tile_buffer) blk: {
        const size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, required_tiles) * @sizeOf(PointLightTileMask);
        break :blk try DeviceBuffer.init(device, size_bytes, .{ .storage_buffer = true });
    } else null;
    errdefer if (replacement_tiles) |*buffer| buffer.deinit(device);

    var replacement_mask: ?GPUImage = if (needs_shadow_mask)
        try createShadowMaskImage(device, required_shadow_extent)
    else
        null;
    errdefer if (replacement_mask) |*mask| mask.deinit(device);

    var replacement_scratch: ?GPUImage = if (needs_shadow_mask)
        try createShadowMaskImage(device, required_shadow_extent)
    else
        null;
    errdefer if (replacement_scratch) |*mask| mask.deinit(device);

    var replacement_coarse: ?GPUImage = if (needs_shadow_mask)
        try createShadowMaskImage(device, coarseMaskExtent(required_shadow_extent))
    else
        null;
    errdefer if (replacement_coarse) |*mask| mask.deinit(device);

    const replacement_settled: ?GPUImage = if (needs_shadow_mask)
        try createShadowMaskImage(device, coarseMaskExtent(required_shadow_extent))
    else
        null;

    if (replacement_tiles) |buffer| {
        self.tile_mask_buffer.deinit(device);
        self.tile_mask_buffer = buffer;
        self.tile_capacity = required_tiles;
        self.tile_mask_buffer.logSummary("3D point light Hi-Z tile mask SSBO");
    }
    if (replacement_mask) |mask| {
        self.shadow_mask.deinit(device);
        self.shadow_mask = mask;
        self.shadow_mask.logSummary("3D point light half-res shadow mask");
    }
    if (replacement_scratch) |mask| {
        self.scratch_shadow_mask.deinit(device);
        self.scratch_shadow_mask = mask;
    }
    if (replacement_coarse) |mask| {
        self.coarse_shadow_mask.deinit(device);
        self.coarse_shadow_mask = mask;
    }
    if (replacement_settled) |mask| {
        self.settled_shadow_mask.deinit(device);
        self.settled_shadow_mask = mask;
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
    assert(inputs.unshadowed_lights.len <= unshadowed_capacity_max);
    assert(inputs.shadowed_lights.len <= shadowed_capacity_max);
    const tile_count: u64 = @as(u64, inputs.tile_extent.width) *
        @as(u64, inputs.tile_extent.height);
    assert(tile_count <= self.tile_capacity);
    const shadow_extent = shadowMaskExtentForScreen(inputs.extent);
    assert(imageMatchesExtent(&self.shadow_mask, shadow_extent));
    assert(imageMatchesExtent(&self.scratch_shadow_mask, shadow_extent));

    const has_character_light = inputs.character_light != null;
    const total_requested = inputs.unshadowed_lights.len + inputs.shadowed_lights.len +
        @intFromBool(has_character_light);
    if (total_requested == 0) return .{};
    assert(total_requested <= self.light_capacity);

    const light_buffer = &self.light_buffers[@as(usize, inputs.frame_index)];
    const gpu_lights = light_buffer.mappedSlice(GPUPointLight, self.light_capacity);

    const unshadowed_count: u32 = @intCast(inputs.unshadowed_lights.len);
    for (inputs.unshadowed_lights, 0..) |entry, index| {
        gpu_lights[index] = makeGPUPointLight(inputs.view.view_matrix, entry.light);
    }

    const shadowed_count: u32 = @intCast(inputs.shadowed_lights.len);
    var has_soft_shadows = false;
    var reach_buffer: [shadowed_capacity_max]CharacterMap.Reach = undefined;
    var reaches: std.ArrayList(CharacterMap.Reach) = .initBuffer(&reach_buffer);
    for (inputs.shadowed_lights, 0..) |entry, index| {
        const gpu_light = &gpu_lights[@as(usize, unshadowed_count) + index];
        gpu_light.* = makeGPUPointLight(inputs.view.view_matrix, entry.light);
        if (entry.light.source_radius_meters > 0.0) has_soft_shadows = true;
        if (!inputs.has_nearby_characters.shadowed_lights[index]) continue;

        gpu_light.character_shadow_distance = characterShadowDistance(entry.light);
        reaches.appendAssumeCapacity(.{
            .center = entry.light.position,
            // Rays end anywhere on the glowing surface, not just at its center.
            .radius_meters = characterReach(entry.light) + entry.light.source_radius_meters,
        });
    }
    if (inputs.character_light) |light| {
        gpu_lights[@as(usize, unshadowed_count + shadowed_count)] =
            makeGPUCharacterLight(inputs.view.view_matrix, light);
        if (light.source_radius_meters > 0.0) has_soft_shadows = true;
    }
    const player_shadow_map: ?PlayerShadowMap.Placement =
        if (inputs.has_nearby_characters.character_light)
            .init(inputs.character_light.?.character_shadows.?)
        else
            null;
    const character_map: ?CharacterMap.Placement = if (reaches.items.len > 0)
        .around(reaches.items)
    else
        null;
    // The shadow map is coarse, so its shadows need the blur even from a light without a size.
    if (player_shadow_map != null) has_soft_shadows = true;

    const uniform_buffer = &self.uniform_buffers[@as(usize, inputs.frame_index)];
    const uniform_slice = uniform_buffer.mappedSlice(PointLightFrameUniforms, 1);
    uniform_slice[0] = .{
        .view_matrix = inputs.view.view_matrix,
        .inverse_view_matrix = inputs.view.view_matrix.inverseRigidView(
            inputs.view.camera_position,
        ),
        .projection_matrix = inputs.view.projection_matrix,
        .camera_position = inputs.view.camera_position.toArray(),
        .has_character_light = @intFromBool(has_character_light),
        .screen_extent = .{ inputs.extent.width, inputs.extent.height },
        .tile_extent = .{ inputs.tile_extent.width, inputs.tile_extent.height },
        .shadow_mask_extent = .{ shadow_extent.width, shadow_extent.height },
        .unshadowed_count = unshadowed_count,
        .shadowed_count = shadowed_count,
        .tile_hiz_mip = inputs.tile_hiz_mip,
        .is_orthographic = @intFromBool(inputs.view.projection == .orthographic),
        .scenery_level_count = 0,
        .scenery_origin_xz = .{ 0.0, 0.0 },
        .scenery_extent = .{ 0.0, 0.0 },
        .scenery_texel_size = 0.0,
        .character_map_texel_size = 0.0,
        .character_map_origin_xz = .{ 0.0, 0.0 },
        .character_map_top = 0.0,
        .character_map_height_range = 0.0,
        .character_light_origin = .{ 0.0, 0.0, 0.0 },
        .player_map_source_radius = 0.0,
        .player_map_center_xz = .{ 0.0, 0.0 },
        .player_map_range = 0.0,
        .player_map_drop = 0.0,
        .player_map_clip_far = 0.0,
    };
    if (inputs.character_light) |light| {
        const origin = if (light.character_shadows) |shadows| shadows.origin else light.position;
        uniform_slice[0].character_light_origin = origin.toArray();
    }
    if (player_shadow_map) |placement| {
        const shadows = inputs.character_light.?.character_shadows.?;
        uniform_slice[0].player_map_source_radius = shadows.source_radius_meters;
        uniform_slice[0].player_map_center_xz = .{ placement.center_x, placement.center_z };
        uniform_slice[0].player_map_range = placement.range_meters;
        uniform_slice[0].player_map_drop = placement.drop_meters;
        uniform_slice[0].player_map_clip_far = placement.clip_far_meters;
    }
    if (self.scenery_heights) |*scenery_heights| {
        uniform_slice[0].scenery_level_count = scenery_heights.image.mip_levels;
        uniform_slice[0].scenery_origin_xz = scenery_heights.origin_xz;
        uniform_slice[0].scenery_extent = .{
            @floatFromInt(scenery_heights.image.width),
            @floatFromInt(scenery_heights.image.height),
        };
        uniform_slice[0].scenery_texel_size = scenery_heights.texel_size_meters;
    }
    if (character_map) |placement| {
        uniform_slice[0].character_map_texel_size = placement.texel_size_meters;
        uniform_slice[0].character_map_origin_xz = .{ placement.origin_x, placement.origin_z };
        uniform_slice[0].character_map_top = placement.top_meters;
        uniform_slice[0].character_map_height_range = placement.height_range_meters;
    }

    return .{
        .unshadowed_count = unshadowed_count,
        .shadowed_count = shadowed_count,
        .has_character_light = has_character_light,
        .has_soft_shadows = has_soft_shadows,
        .character_map = character_map,
        .player_shadow_map = player_shadow_map,
    };
}

/// Where the mesh pass draws the characters before `recordPass`. Empty if nobody stands near a
/// light that they can block.
pub fn characterTargets(
    self: *const Self,
    prepared: PreparedPass,
    buffer: *[Scene3D.character_target_count_max]ShadowMap.DepthTarget,
) []const ShadowMap.DepthTarget {
    var targets: std.ArrayList(ShadowMap.DepthTarget) = .initBuffer(buffer);
    if (prepared.character_map) |placement| {
        targets.appendAssumeCapacity(.{
            .image = &self.character_map.depth_image,
            .view_projection = placement.viewProjection(),
            .read_stage = .{ .compute_shader = true },
        });
        targets.appendAssumeCapacity(.{
            .image = &self.character_map.underside_image,
            .view_projection = placement.undersideViewProjection(),
            .read_stage = .{ .compute_shader = true },
        });
    }
    if (prepared.player_shadow_map) |placement| targets.appendAssumeCapacity(.{
        .image = &self.player_shadow_map.depth_image,
        .view_projection = placement.viewProjection(),
        .read_stage = .{ .compute_shader = true },
    });
    return targets.items;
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

    // --- 2. Blocks of the character map (compute) ---
    if (prepared.character_map != null) self.recordCharacterMapReduction(device, command_buffer);

    // --- 3. Half-resolution shadow mask (compute) ---
    const shadow_extent = shadowMaskExtentForScreen(inputs.extent);
    assert(imageMatchesExtent(&self.shadow_mask, shadow_extent));
    const shadow_groups_x = @divCeil(shadow_extent.width, shadow_workgroup_size);
    const shadow_groups_y = @divCeil(shadow_extent.height, shadow_workgroup_size);
    assert(shadow_groups_x > 0);
    assert(shadow_groups_y > 0);
    // Overwritten whole each frame, so earlier contents may be discarded.
    const mask_to_write: resources.ImageBarrierTransition = .{
        .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .compute_shader = true },
        .target_access_mask = .{ .shader_storage_write = true },
        .old_layout = .undefined,
        .new_layout = .general,
    };
    if (prepared.hasShadows()) {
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
        const pre_shadow_image_barriers = [_]vk.ImageMemoryBarrier2{
            makeColorImageBarrier(self.coarse_shadow_mask.image, mask_to_write),
            makeColorImageBarrier(self.settled_shadow_mask.image, mask_to_write),
            makeColorImageBarrier(self.shadow_mask.image, mask_to_write),
        };
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .buffer_memory_barrier_count = pre_shadow_buffer_barriers.len,
            .p_buffer_memory_barriers = &pre_shadow_buffer_barriers,
            .image_memory_barrier_count = pre_shadow_image_barriers.len,
            .p_image_memory_barriers = &pre_shadow_image_barriers,
        });

        const coarse_mask_write_info = storageImageInfo(self.coarse_shadow_mask.view);
        const coarse_mask_read_info = readImageInfo(self.coarse_shadow_mask.view);
        const settled_mask_write_info = storageImageInfo(self.settled_shadow_mask.view);
        const settled_mask_read_info = readImageInfo(self.settled_shadow_mask.view);
        const mask_info = storageImageInfo(self.shadow_mask.view);
        // Without a map the shader never reads its bindings, but they must still hold an image that
        // is already in a readable layout.
        const has_character_map = prepared.character_map != null;
        const character_depth_info = readImageInfo(if (has_character_map)
            self.character_map.depth_image.view
        else
            inputs.normal_roughness_view);
        const character_underside_info = readImageInfo(if (has_character_map)
            self.character_map.underside_image.view
        else
            inputs.normal_roughness_view);
        const character_block_info = readImageInfo(if (has_character_map)
            self.character_map.block_image.view
        else
            inputs.normal_roughness_view);
        const player_depth_info = readImageInfo(if (prepared.player_shadow_map != null)
            self.player_shadow_map.depth_image.view
        else
            inputs.normal_roughness_view);
        const scenery_info = readImageInfo(if (self.scenery_heights) |*scenery_heights|
            scenery_heights.image.view
        else
            inputs.normal_roughness_view);
        vk_device.cmdBindPipeline(
            command_buffer,
            .compute,
            self.pipelines.trace_coarse_shadows_handle,
        );
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.shadows_layout,
            0,
            &.{
                bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
                bufferDescriptorWrite(1, .storage_buffer, &light_buffer_info),
                imageDescriptorWrite(2, .sampled_image, &hiz_info),
                bufferDescriptorWrite(4, .storage_buffer, &tile_mask_buffer_info),
                imageDescriptorWrite(5, .sampled_image, &normal_roughness_info),
                imageDescriptorWrite(8, .storage_image, &coarse_mask_write_info),
                imageDescriptorWrite(12, .sampled_image, &scenery_info),
                imageDescriptorWrite(13, .sampled_image, &character_depth_info),
                imageDescriptorWrite(15, .sampled_image, &character_block_info),
                imageDescriptorWrite(16, .sampled_image, &player_depth_info),
                imageDescriptorWrite(17, .sampled_image, &character_underside_info),
            },
        );
        const coarse_extent = coarseMaskExtent(shadow_extent);
        assert(imageMatchesExtent(&self.coarse_shadow_mask, coarse_extent));
        assert(imageMatchesExtent(&self.settled_shadow_mask, coarse_extent));
        const coarse_groups_x = @divCeil(coarse_extent.width, shadow_workgroup_size);
        const coarse_groups_y = @divCeil(coarse_extent.height, shadow_workgroup_size);
        vk_device.cmdDispatch(command_buffer, coarse_groups_x, coarse_groups_y, 1);

        // Everything not pushed again below stays bound: the pipelines share their layout.
        recordMaskReadBarrier(vk_device, command_buffer, &self.coarse_shadow_mask);
        vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.settle_shadows_handle);
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.shadows_layout,
            0,
            &.{
                imageDescriptorWrite(8, .storage_image, &settled_mask_write_info),
                imageDescriptorWrite(10, .sampled_image, &coarse_mask_read_info),
            },
        );
        vk_device.cmdDispatch(command_buffer, coarse_groups_x, coarse_groups_y, 1);

        recordMaskReadBarrier(vk_device, command_buffer, &self.settled_shadow_mask);
        vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.trace_shadows_handle);
        vk_device.cmdPushDescriptorSet(
            command_buffer,
            .compute,
            self.pipelines.shadows_layout,
            0,
            &.{
                imageDescriptorWrite(8, .storage_image, &mask_info),
                imageDescriptorWrite(10, .sampled_image, &settled_mask_read_info),
            },
        );
        vk_device.cmdDispatch(command_buffer, shadow_groups_x, shadow_groups_y, 1);
    }

    // --- 4. Penumbras (compute) ---
    if (prepared.has_soft_shadows) {
        assert(prepared.hasShadows());
        const soften_passes = [_]struct {
            source: *const GPUImage,
            target: *const GPUImage,
            pipeline: vk.Pipeline,
        }{
            .{
                .source = &self.shadow_mask,
                .target = &self.scratch_shadow_mask,
                .pipeline = self.pipelines.soften_horizontal_handle,
            },
            .{
                .source = &self.scratch_shadow_mask,
                .target = &self.shadow_mask,
                .pipeline = self.pipelines.soften_vertical_handle,
            },
        };
        for (soften_passes) |soften_pass| {
            const pre_soften_image_barriers = [_]vk.ImageMemoryBarrier2{
                makeColorImageBarrier(soften_pass.source.image, .{
                    .source_stage_mask = .{ .compute_shader = true },
                    .source_access_mask = .{ .shader_storage_write = true },
                    .target_stage_mask = .{ .compute_shader = true },
                    .target_access_mask = .{ .shader_sampled_read = true },
                    .old_layout = .general,
                    .new_layout = .shader_read_only_optimal,
                }),
                makeColorImageBarrier(soften_pass.target.image, mask_to_write),
            };
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = pre_soften_image_barriers.len,
                .p_image_memory_barriers = &pre_soften_image_barriers,
            });

            const source_info = readImageInfo(soften_pass.source.view);
            const target_info = storageImageInfo(soften_pass.target.view);
            vk_device.cmdBindPipeline(command_buffer, .compute, soften_pass.pipeline);
            vk_device.cmdPushDescriptorSet(
                command_buffer,
                .compute,
                self.pipelines.shadows_layout,
                0,
                &.{
                    bufferDescriptorWrite(0, .uniform_buffer, &uniform_buffer_info),
                    bufferDescriptorWrite(1, .storage_buffer, &light_buffer_info),
                    imageDescriptorWrite(8, .storage_image, &target_info),
                    imageDescriptorWrite(9, .sampled_image, &source_info),
                },
            );
            vk_device.cmdDispatch(command_buffer, shadow_groups_x, shadow_groups_y, 1);
        }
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
    // Without shadows nothing wrote the mask and the shader does not read it, but its binding must
    // still hold an integer image in a readable layout.
    const has_shadows = prepared.hasShadows();
    const pre_shade_image_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(self.shadow_mask.image, .{
            .source_stage_mask = .{ .compute_shader = true, .fragment_shader = true },
            .source_access_mask = if (has_shadows) .{ .shader_storage_write = true } else .{},
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = if (has_shadows) .general else .undefined,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .memory_barrier_count = pre_shade_memory_barriers.len,
        .p_memory_barriers = &pre_shade_memory_barriers,
        .buffer_memory_barrier_count = pre_shade_buffer_barriers.len,
        .p_buffer_memory_barriers = &pre_shade_buffer_barriers,
        .image_memory_barrier_count = pre_shade_image_barriers.len,
        .p_image_memory_barriers = &pre_shade_image_barriers,
    });

    // --- 5. Additive fullscreen lighting pass (single pure-ALU draw) ---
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
    const mask_read_info = readImageInfo(self.shadow_mask.view);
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
            imageDescriptorWrite(9, .sampled_image, &mask_read_info),
        },
    );
    vk_device.cmdBindPipeline(command_buffer, .graphics, self.pipelines.shade_handle);
    vk_device.cmdDraw(command_buffer, fullscreen_triangle_vertex_count, 1, 0, 0);
    vk_device.cmdEndRendering(command_buffer);
}

/// Lets compute shaders read a mask that one has just written.
fn recordMaskReadBarrier(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    mask: *const GPUImage,
) void {
    assert(mask.image != .null);
    const barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(mask.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{ .shader_storage_write = true },
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .general,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = barriers.len,
        .p_image_memory_barriers = &barriers,
    });
}

/// Finds the tallest point of every block of the characters the mesh pass has just drawn.
fn recordCharacterMapReduction(
    self: *const Self,
    device: *const Device,
    command_buffer: vk.CommandBuffer,
) void {
    assert(self.character_map.depth_image.image != .null);
    assert(self.character_map.block_image.image != .null);
    const vk_device = device.vk_device;
    const block_image = &self.character_map.block_image;

    // Overwritten whole each frame, so earlier contents may be discarded.
    const pre_reduce_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(block_image.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_storage_write = true },
            .old_layout = .undefined,
            .new_layout = .general,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_reduce_barriers.len,
        .p_image_memory_barriers = &pre_reduce_barriers,
    });

    const depth_info = readImageInfo(self.character_map.depth_image.view);
    const block_info = storageImageInfo(block_image.view);
    vk_device.cmdBindPipeline(command_buffer, .compute, self.pipelines.reduce_character_map_handle);
    vk_device.cmdPushDescriptorSet(
        command_buffer,
        .compute,
        self.pipelines.shadows_layout,
        0,
        &.{
            imageDescriptorWrite(13, .sampled_image, &depth_info),
            imageDescriptorWrite(14, .storage_image, &block_info),
        },
    );
    const group_count = @divExact(CharacterMap.block_extent, shadow_workgroup_size);
    vk_device.cmdDispatch(command_buffer, group_count, group_count, 1);

    const post_reduce_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(block_image.image, .{
            .source_stage_mask = .{ .compute_shader = true },
            .source_access_mask = .{ .shader_storage_write = true },
            .target_stage_mask = .{ .compute_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .general,
            .new_layout = .shader_read_only_optimal,
        }),
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = post_reduce_barriers.len,
        .p_image_memory_barriers = &post_reduce_barriers,
    });
}

/// Computes the half-resolution shadow-mask extent matching `ceil(extent / 2)` so every odd screen
/// pixel has an enclosing 2x2 bilateral neighborhood without clipping the bottom/right edge.
pub fn shadowMaskExtentForScreen(extent: vk.Extent2D) vk.Extent2D {
    return halfExtent(extent);
}

fn coarseMaskExtent(shadow_extent: vk.Extent2D) vk.Extent2D {
    return .{
        .width = @divCeil(shadow_extent.width, coarse_spacing),
        .height = @divCeil(shadow_extent.height, coarse_spacing),
    };
}

/// Rounds up, so the last texel of an odd extent is still covered.
fn halfExtent(extent: vk.Extent2D) vk.Extent2D {
    assert(extent.width > 0);
    assert(extent.height > 0);
    return .{
        .width = @max(1, @divCeil(extent.width, 2)),
        .height = @max(1, @divCeil(extent.height, 2)),
    };
}

fn createShadowMaskImage(
    device: *const Device,
    extent: vk.Extent2D,
) GPUImage.InitError!GPUImage {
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

fn imageMatchesExtent(image: *const GPUImage, extent: vk.Extent2D) bool {
    assert(image.image != .null);
    return image.width == extent.width and image.height == extent.height;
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

/// How far from the light characters can block it. 0 if they never do.
pub fn characterReach(light: Renderer.PointLight3D) f32 {
    assert(light.radius > 0.0);
    return @min(light.radius, light.character_shadow_distance_meters orelse light.radius);
}

/// How far from the light characters cast shadows, for a light that they can block.
fn characterShadowDistance(light: Renderer.PointLight3D) f32 {
    assert(light.radius > 0.0);
    // Shadows fade out over the last 40% of this distance. Keep that outside the light.
    return light.character_shadow_distance_meters orelse (light.radius * 2.0);
}

fn makeGPUCharacterLight(view_matrix: Mat4, light: Renderer.CharacterLight3D) GPUPointLight {
    var gpu_light = makeGPUPointLight(view_matrix, .{
        .position = light.position,
        .color = light.color,
        .intensity = light.intensity,
        .radius = light.radius,
        .source_radius_meters = light.source_radius_meters,
        .highlight_radius_meters = light.highlight_radius_meters,
    });
    gpu_light.mode = .character;
    return gpu_light;
}

/// Without shadows of characters, which `preparePass` adds to the lights that have them.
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
    const room = light.room orelse unbounded_room;
    return .{
        .position = light.position.toArray(),
        .mode = switch (light.mode) {
            .physical => .physical,
            .fill => .fill,
            .fill_with_highlight => .fill_with_highlight,
        },
        .radiance = .{
            light.color.x * light.intensity,
            light.color.y * light.intensity,
            light.color.z * light.intensity,
        },
        .inv_radius_sq = 1.0 / radius_sq,
        .view_position = .{ view_pos[0], view_pos[1], view_pos[2] },
        .highlight_radius = light.highlight_radius_meters,
        .room_min_xz = .{ room.min_x, room.min_z },
        .room_max_xz = .{ room.max_x, room.max_z },
        .source_radius = light.source_radius_meters,
        .character_shadow_distance = 0.0,
    };
}

const PointLightPipelines = struct {
    cull_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    cull_layout: vk.PipelineLayout = .null,
    cull_handle: vk.Pipeline = .null,
    shadows_descriptor_set_layout: vk.DescriptorSetLayout = .null,
    shadows_layout: vk.PipelineLayout = .null,
    trace_coarse_shadows_handle: vk.Pipeline = .null,
    settle_shadows_handle: vk.Pipeline = .null,
    trace_shadows_handle: vk.Pipeline = .null,
    soften_horizontal_handle: vk.Pipeline = .null,
    soften_vertical_handle: vk.Pipeline = .null,
    reduce_character_map_handle: vk.Pipeline = .null,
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

        // --- Compute pipelines: character map blocks and half-res shadow mask ---
        // Each uses only some of the bindings they share.
        const shadows_bindings = [_]vk.DescriptorSetLayoutBinding{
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
            .{
                .binding = 9,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 10,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 12,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 13,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 14,
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 15,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 16,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 17,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
        };
        const shadows_descriptor_set_layout = try vk_device.createDescriptorSetLayout(
            logical_device,
            &.{
                .flags = .{ .push_descriptor = true },
                .binding_count = shadows_bindings.len,
                .p_bindings = &shadows_bindings,
            },
            null,
        );
        errdefer vk_device.destroyDescriptorSetLayout(
            logical_device,
            shadows_descriptor_set_layout,
            null,
        );

        const shadows_set_layouts = [_]vk.DescriptorSetLayout{shadows_descriptor_set_layout};
        const shadows_layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = shadows_set_layouts.len,
            .p_set_layouts = &shadows_set_layouts,
            .push_constant_range_count = 0,
            .p_push_constant_ranges = null,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, shadows_layout, null);

        var shadows_infos: [6]vk.ComputePipelineCreateInfo = undefined;
        for (&shadows_infos, [_][*:0]const u8{
            "traceShadowsMain",
            "softenShadowsHorizontalMain",
            "softenShadowsVerticalMain",
            "reduceCharacterMapMain",
            "traceCoarseShadowsMain",
            "settleShadowsMain",
        }) |*info, entry_point| {
            info.* = .{
                .stage = .{
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = entry_point,
                },
                .layout = shadows_layout,
                .base_pipeline_handle = .null,
                .base_pipeline_index = -1,
            };
        }
        var shadows_pipelines: [6]vk.Pipeline = @splat(.null);
        // A failure can still leave some of them created.
        errdefer for (shadows_pipelines) |pipeline| {
            if (pipeline != .null) vk_device.destroyPipeline(logical_device, pipeline, null);
        };
        const shadows_result = try vk_device.createComputePipelines(
            logical_device,
            .null,
            &shadows_infos,
            null,
            &shadows_pipelines,
        );
        assert(shadows_result == .success);
        assert(shadows_pipelines[0] != .null);
        assert(shadows_pipelines[1] != .null);
        assert(shadows_pipelines[2] != .null);
        assert(shadows_pipelines[3] != .null);
        assert(shadows_pipelines[4] != .null);
        assert(shadows_pipelines[5] != .null);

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
            .shadows_descriptor_set_layout = shadows_descriptor_set_layout,
            .shadows_layout = shadows_layout,
            .trace_shadows_handle = shadows_pipelines[0],
            .soften_horizontal_handle = shadows_pipelines[1],
            .soften_vertical_handle = shadows_pipelines[2],
            .reduce_character_map_handle = shadows_pipelines[3],
            .trace_coarse_shadows_handle = shadows_pipelines[4],
            .settle_shadows_handle = shadows_pipelines[5],
            .shade_descriptor_set_layout = shade_descriptor_set_layout,
            .shade_layout = shade_layout,
            .shade_handle = graphics_pipelines[0],
        };
    }

    fn deinit(self: *PointLightPipelines, device: *const Device) void {
        assert(self.cull_handle != .null);
        assert(self.cull_layout != .null);
        assert(self.cull_descriptor_set_layout != .null);
        assert(self.trace_coarse_shadows_handle != .null);
        assert(self.settle_shadows_handle != .null);
        assert(self.trace_shadows_handle != .null);
        assert(self.soften_horizontal_handle != .null);
        assert(self.soften_vertical_handle != .null);
        assert(self.reduce_character_map_handle != .null);
        assert(self.shadows_layout != .null);
        assert(self.shadows_descriptor_set_layout != .null);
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
        vk_device.destroyPipeline(logical_device, self.reduce_character_map_handle, null);
        vk_device.destroyPipeline(logical_device, self.soften_vertical_handle, null);
        vk_device.destroyPipeline(logical_device, self.soften_horizontal_handle, null);
        vk_device.destroyPipeline(logical_device, self.trace_shadows_handle, null);
        vk_device.destroyPipeline(logical_device, self.settle_shadows_handle, null);
        vk_device.destroyPipeline(logical_device, self.trace_coarse_shadows_handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.shadows_layout, null);
        vk_device.destroyDescriptorSetLayout(
            logical_device,
            self.shadows_descriptor_set_layout,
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
    var layered_materials: [2]Renderer.LayeredMaterial = undefined;
    var ground_contacts: [2]Renderer.GroundContact = undefined;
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
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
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
    try std.testing.expectEqual(GPUPointLight.Mode.fill, gpu_hero.mode);
    try std.testing.expectEqual(
        GPUPointLight.Mode.physical,
        makeGPUPointLight(view.view_matrix, cb.shadowedPointLightSlice()[0].light).mode,
    );
    var firefly_light = hero_light;
    firefly_light.mode = .fill_with_highlight;
    try std.testing.expectEqual(
        GPUPointLight.Mode.fill_with_highlight,
        makeGPUPointLight(view.view_matrix, firefly_light).mode,
    );
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 56.25), gpu_hero.inv_radius_sq, 1e-6);

    // The room always goes along: it clips the light wherever two others cast shadows instead.
    var torch = cb.shadowedPointLightSlice()[0].light;
    try std.testing.expectEqual(
        [2]f32{ unbounded_room.min_x, unbounded_room.min_z },
        makeGPUPointLight(view.view_matrix, torch).room_min_xz,
    );
    torch.room = .{ .min_x = -7.0, .min_z = -6.0, .max_x = 7.0, .max_z = 6.0 };
    torch.source_radius_meters = 0.3;
    const gpu_torch = makeGPUPointLight(view.view_matrix, torch);
    try std.testing.expectEqual([2]f32{ -7.0, -6.0 }, gpu_torch.room_min_xz);
    try std.testing.expectEqual([2]f32{ 7.0, 6.0 }, gpu_torch.room_max_xz);
    try std.testing.expectEqual(@as(f32, 0.3), gpu_torch.source_radius);
    try std.testing.expectEqual(@as(f32, 0.0), gpu_torch.character_shadow_distance);

    // Characters block a light as far as it reaches unless it says otherwise.
    try std.testing.expectEqual(torch.radius * 2.0, characterShadowDistance(torch));
    torch.character_shadow_distance_meters = 3.5;
    try std.testing.expectEqual(@as(f32, 3.5), characterShadowDistance(torch));
}

test "The character light keeps out of the point light slots and is submitted once per frame" {
    const PerspectiveCamera = @import("../camera.zig").PerspectiveCamera;
    const eye = Vec3.init(0.0, 14.0, 12.0);
    const camera: PerspectiveCamera = .{
        .position = eye,
        .rotation = @import("../math.zig").Quaternion.lookAt(eye, Vec3.zero, Vec3.unit_y),
        .field_of_view_y_radians = std.math.degreesToRadians(@as(f32, 38.0)),
        .clip_near = 0.5,
        .clip_far = 85.0,
    };
    var draws: [1]Renderer.DrawCommand3D = undefined;
    var skinned_draws: [1]Renderer.SkinnedDrawCommand3D = undefined;
    var materials: [2]Renderer.Material = undefined;
    var layered_materials: [2]Renderer.LayeredMaterial = undefined;
    var ground_contacts: [2]Renderer.GroundContact = undefined;
    var joint_matrices: [16]Mat4 = undefined;
    var skin_poses: [2]Renderer.SkinPoseSpan = undefined;
    var unshadowed: [1]PointLightEntry = undefined;
    var shadowed: [1]PointLightEntry = undefined;
    var overlay: Renderer.CommandBuffer = .{
        .commands = try std.ArrayList(Renderer.Command).initCapacity(std.testing.allocator, 4),
    };
    defer overlay.commands.deinit(std.testing.allocator);
    var commands: Renderer.CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
        .unshadowed_point_lights = &unshadowed,
        .shadowed_point_lights = &shadowed,
    };
    const view = camera.view3D(16.0 / 9.0);
    commands.reset(1280, 720, .black, view, &.{}, &.{}, &overlay);
    const light: Renderer.CharacterLight3D = .{
        .position = Vec3.init(0.0, 2.0, 0.0),
        .color = Vec3.one,
        .intensity = 2.0,
        .radius = 10.0,
        .highlight_radius_meters = 0.75,
    };
    commands.pushCharacterLight(light);
    try std.testing.expect(commands.character_light != null);
    try std.testing.expectEqual(@as(usize, 0), commands.unshadowedPointLightSlice().len);
    try std.testing.expectEqual(@as(usize, 0), commands.shadowedPointLightSlice().len);
    const gpu_light = makeGPUCharacterLight(view.view_matrix, light);
    try std.testing.expectEqual(GPUPointLight.Mode.character, gpu_light.mode);
    try std.testing.expectApproxEqAbs(@as(f32, 0.01), gpu_light.inv_radius_sq, 1e-6);
    try std.testing.expectEqual(@as(f32, 0.75), gpu_light.highlight_radius);

    commands.reset(1280, 720, .black, view, &.{}, &.{}, &overlay);
    try std.testing.expect(commands.character_light == null);
    var distant_light = light;
    distant_light.position = Vec3.init(500.0, 2.0, 0.0);
    commands.pushCharacterLight(distant_light);
    try std.testing.expect(commands.character_light == null);
}
