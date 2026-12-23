const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const types = @import("types.zig");
const collision = @import("collision.zig");
const math = @import("math.zig");
const Bitmap = @import("bitmap.zig");
const Platform = @import("platform.zig");
const glb = @import("stdx/glb.zig");
pub const monogram = @import("monogram.zig");
const Color = types.Color;
const AABB = @import("shapes.zig").AABB;
const Vec3 = math.Vec3;
const Transform = math.Transform;
const Mat4 = math.Mat4;
const Frustum = math.Frustum;

pub const CommonConfig = struct {
    /// Maximum supported value for `draw_count_max` across all renderer backends.
    pub const draw_count_limit: u32 = 1_048_576;

    missing_texture_color: Color = .magenta,
    /// Maximum quads (rectangles plus non-space expanded text glyphs) emitted per frame.
    /// Must be in `1..=draw_count_limit`; exceeding it panics in debug builds and drops excess
    /// quads in release builds.
    /// Mid-frame `pushClear` commands do not count toward this limit.
    /// `VulkanRenderer` counts every submitted quad in a non-empty viewport with a valid
    /// `source_rect` (clipping and subpixel culling happen on the GPU); `SoftwareRenderer`
    /// counts only quads surviving CPU viewport-clip and pixel-centre culling. Size this
    /// budget for submitted quads when targeting both backends.
    draw_count_max: u32 = 16_384,
};

pub const TextureSize = struct {
    width: u16,
    height: u16,
};

pub const DrawStats = struct {
    /// Quads emitted by the backend: submitted quads in non-empty viewports on `VulkanRenderer`,
    /// or post-clip/post-cull quads binned for rasterization on `SoftwareRenderer`.
    quad_count: u32 = 0,
    /// Batched `vkCmdDraw` calls on `VulkanRenderer`; unbatched visible draws on
    /// `SoftwareRenderer`.
    draw_call_count: u32 = 0,
};

// TODO(arpg-3d): Tailor the 3D pipeline to a bounded-pitch ARPG camera instead of a general engine:
// - Keep a tight `near`/`far` depth band (~5m..45m); plain `d32_sfloat` needs no Reversed-Z.
// - Cull on a 2D ground-plane AABB projected from the frustum (skip 3D octrees, LODs, and skybox).
// - Use a single texel-snapped orthographic shadow map for sun/moonlight (no multi-cascade CSM).
// - Pack static meshes into one `DEVICE_LOCAL` mega-buffer and instance packs via per-frame SSBOs.
// - Render world to linear HDR (`r16g16b16a16_sfloat` + depth + normals) and run compute Hi-Z +
//   2.5D Radiance Cascades (Alexander Sannikov / PoE 2) for O(1)-light-count spell GI & soft
//   occlusion, with 10-15% overscan or a camera-centered world grid to avoid screen-edge pop-in.
// - Tone-map (ACES/AgX) + bloom into the sRGB swapchain, then draw 2D HUD/UI/text cleanly on top.
pub const View = struct {
    meters_per_pixel: f32,
    camera_x: f32,
    camera_y: f32,
    /// Null selects the whole framebuffer.
    viewport: ?Rect = null,
};

pub const TextureFilter = enum { bilinear, nearest };

pub const Rect = struct {
    x: i32 = 0,
    y: i32 = 0,
    width: i32,
    height: i32,

    pub fn right(self: Rect) i64 {
        return @as(i64, self.x) + self.width;
    }

    pub fn bottom(self: Rect) i64 {
        return @as(i64, self.y) + self.height;
    }

    pub fn centerX(self: Rect) f32 {
        return @as(f32, @floatFromInt(self.x + self.right())) * 0.5;
    }

    pub fn centerY(self: Rect) f32 {
        return @as(f32, @floatFromInt(self.y + self.bottom())) * 0.5;
    }

    pub fn contains(self: Rect, x: i32, y: i32) bool {
        return x >= self.x and x < self.right() and y >= self.y and y < self.bottom();
    }

    pub fn clippedTo(self: Rect, width: u16, height: u16) Rect {
        const x = std.math.clamp(self.x, 0, @as(i32, width));
        const y = std.math.clamp(self.y, 0, @as(i32, height));
        const end_x: i32 = @intCast(std.math.clamp(self.right(), x, @as(i64, width)));
        const end_y: i32 = @intCast(std.math.clamp(self.bottom(), y, @as(i64, height)));
        return .{ .x = x, .y = y, .width = end_x - x, .height = end_y - y };
    }
};

pub const RectConfig = struct {
    /// Fractions measured from the unrotated top-left; values outside [0, 1]
    /// place the pivot outside the rectangle.
    pivot_fraction_x: f32 = 0.5,
    pivot_fraction_y: f32 = 0.5,
    /// Positive angles rotate clockwise in Y-down coordinates.
    angle_radians: f32 = 0,
    texture: ?TexturePremultipliedSRGB = null,
    /// Stretch this region over the destination. Null selects the whole texture.
    /// Empty or out-of-bounds regions skip the draw. Missing textures use the fallback color.
    source_rect: ?Rect = null,
    filter: TextureFilter = .bilinear,
    tint_srgb: ?Color = null,
    flip_x: bool = false,
    flip_y: bool = false,
};

pub const TextConfig = struct {
    scale: u16 = 1,
    /// Bounds in the same units as pushRect. Only whole glyph cells fit.
    width: ?f32 = null,
    height: ?f32 = null,
    /// Wrap continues at the next character. Clip skips to the next newline.
    mode: enum { wrap, clip } = .clip,
    tint_srgb: ?Color = null,
};

/// Measurement and playback consume the same rows, including explicit empty lines.
pub const TextLines = struct {
    lines: std.mem.SplitIterator(u8, .scalar),
    continuation: ?[]const u8 = null,
    columns: usize,
    rows_left: usize,
    mode: @FieldType(TextConfig, "mode"),
    glyph_width: f32,
    glyph_height: f32,

    pub fn init(text: []const u8, config: TextConfig) TextLines {
        const glyph_width: f32 = @floatFromInt(@as(u32, monogram.cell_width) * config.scale);
        const glyph_height: f32 = @floatFromInt(@as(u32, monogram.cell_height) * config.scale);
        return .{
            .lines = std.mem.splitScalar(u8, text, '\n'),
            .columns = cellsThatFit(config.width, glyph_width),
            .rows_left = cellsThatFit(config.height, glyph_height),
            .mode = config.mode,
            .glyph_width = glyph_width,
            .glyph_height = glyph_height,
        };
    }

    fn cellsThatFit(limit: ?f32, cell_size: f32) usize {
        if (cell_size == 0) return 0;
        const extent = limit orelse return std.math.maxInt(usize);
        return std.math.lossyCast(usize, @as(f64, extent) / cell_size);
    }

    pub fn next(self: *TextLines) ?[]const u8 {
        if (self.columns == 0 or self.rows_left == 0) return null;
        const line = self.continuation orelse self.lines.next() orelse return null;
        const count = @min(line.len, self.columns);
        self.continuation = if (self.mode == .wrap and count < line.len) line[count..] else null;
        self.rows_left -= 1;
        return line[0..count];
    }
};

pub fn measureText(text: []const u8, config: TextConfig) struct { width: f32, height: f32 } {
    var lines = TextLines.init(text, config);
    var columns: usize = 0;
    var rows: usize = 0;
    while (lines.next()) |line| {
        columns = @max(columns, line.len);
        rows += 1;
    }
    return .{
        .width = @as(f32, @floatFromInt(columns)) * lines.glyph_width,
        .height = @as(f32, @floatFromInt(rows)) * lines.glyph_height,
    };
}

/// Records one frame into borrowed storage. View changes affect subsequent pushes
/// and queries immediately. Keep commands and referenced textures alive until playback ends.
pub const CommandBuffer = struct {
    commands: std.ArrayList(Command),
    string_bytes: [4096]u8 = undefined,
    string_bytes_used: usize = 0,
    dropped_quad_count: u32 = 0,
    dropped_text_byte_count: u32 = 0,
    width: u16 = 0,
    height: u16 = 0,
    clear_color: Color = .black,
    view: View = undefined,
    visible_bounds: AABB = undefined,

    pub fn reset(
        self: *CommandBuffer,
        width: u16,
        height: u16,
        clear_color: Color,
        view: View,
    ) void {
        if (width == 0 or height == 0) @panic("Command buffer viewport must be nonempty");
        assert(self.commands.capacity > 0);
        self.width = width;
        self.height = height;
        self.clear_color = clear_color;
        self.string_bytes_used = 0;
        self.dropped_quad_count = 0;
        self.dropped_text_byte_count = 0;
        self.commands.clearRetainingCapacity();
        self.pushView(view);
    }

    pub fn remainingCommandCapacity(self: *const CommandBuffer) usize {
        std.debug.assert(self.commands.items.len <= self.commands.capacity);
        return self.commands.capacity - self.commands.items.len;
    }

    pub fn pushView(self: *CommandBuffer, view: View) void {
        std.debug.assert(self.width > 0);
        std.debug.assert(self.height > 0);
        std.debug.assert(view.meters_per_pixel > 0);
        const viewport = view.viewport orelse Rect{ .width = self.width, .height = self.height };
        var resolved_view = view;
        resolved_view.viewport = viewport;
        self.commands.appendBounded(.{ .set_view = resolved_view }) catch {
            if (builtin.mode == .debug) @panic("Frontend command buffer capacity exceeded");
            return;
        };
        self.view = resolved_view;
        const clip = viewport.clippedTo(self.width, self.height);
        const min = self.worldFromScreen(@floatFromInt(clip.x), @floatFromInt(clip.y));
        const max = self.worldFromScreen(@floatFromInt(clip.right()), @floatFromInt(clip.bottom()));
        self.visible_bounds = .{ .min_x = min.x, .min_y = min.y, .max_x = max.x, .max_y = max.y };
    }

    /// Clears the active clipped viewport mid-frame. Initial full-frame clears are set via `reset`.
    pub fn pushClear(self: *CommandBuffer, color: Color) void {
        std.debug.assert(self.width > 0);
        std.debug.assert(self.height > 0);
        std.debug.assert(self.commands.items.len > 0);
        self.commands.appendBounded(.{
            .clear_screen = .{ .r = color.r, .g = color.g, .b = color.b },
        }) catch {
            if (builtin.mode == .debug) @panic("Frontend command buffer capacity exceeded");
            self.dropped_quad_count +|= 1;
            return;
        };
    }

    pub fn pushRect(
        self: *CommandBuffer,
        pivot_world_x: f32,
        pivot_world_y: f32,
        width: f32,
        height: f32,
        config: RectConfig,
    ) void {
        std.debug.assert(self.width > 0);
        std.debug.assert(self.height > 0);
        if (width <= 0 or height <= 0) return;
        const rectangle = RectangleGeometry.init(
            pivot_world_x,
            pivot_world_y,
            width,
            height,
            config.pivot_fraction_x,
            config.pivot_fraction_y,
            config.angle_radians,
        );
        const world_bounds = rectangle.bounds();
        if (!collision.overlapAABBAABB(world_bounds, self.visible_bounds)) return;
        self.commands.appendBounded(.{ .draw_rectangle = .{
            .rectangle = rectangle,
            .texture = config.texture,
            .source_rect = config.source_rect,
            .filter = config.filter,
            .tint_srgb = config.tint_srgb,
            .flip_x = config.flip_x,
            .flip_y = config.flip_y,
        } }) catch {
            if (builtin.mode == .debug) @panic("Frontend command buffer capacity exceeded");
            self.dropped_quad_count +|= 1;
            return;
        };
    }

    /// Draw from the top-left using a Monogram atlas. Text is copied before returning.
    /// Exceeding the 4096-byte string buffer or command buffer panics in debug builds and drops
    /// text in release builds.
    pub fn pushText(
        self: *CommandBuffer,
        x: f32,
        y: f32,
        text: []const u8,
        font: TexturePremultipliedSRGB,
        config: TextConfig,
    ) void {
        std.debug.assert(self.width > 0 and self.height > 0);
        if (text.len == 0 or config.scale == 0) return;
        const text_len_u32: u32 = @intCast(@min(text.len, std.math.maxInt(u32)));
        const start = self.string_bytes_used;
        if (text.len > self.string_bytes.len - start) {
            if (builtin.mode == .debug) @panic("Frame string buffer capacity exceeded");
            self.dropped_text_byte_count +|= text_len_u32;
            return;
        }
        self.commands.appendBounded(.{ .draw_text = .{
            .x = x,
            .y = y,
            .string_offset = @intCast(start),
            .string_len = @intCast(text.len),
            .font = font,
            .config = config,
        } }) catch {
            if (builtin.mode == .debug) @panic("Frontend command buffer capacity exceeded");
            self.dropped_text_byte_count +|= text_len_u32;
            return;
        };
        @memcpy(self.string_bytes[start..][0..text.len], text);
        self.string_bytes_used += text.len;
    }

    pub fn screenFromWorld(self: *const CommandBuffer, x: f32, y: f32) struct { x: f32, y: f32 } {
        return .{
            .x = (x - self.view.camera_x) / self.view.meters_per_pixel + self.view.viewport.?.centerX(),
            .y = (y - self.view.camera_y) / self.view.meters_per_pixel + self.view.viewport.?.centerY(),
        };
    }

    pub fn worldFromScreen(self: *const CommandBuffer, x: f32, y: f32) struct { x: f32, y: f32 } {
        return .{
            .x = (x - self.view.viewport.?.centerX()) * self.view.meters_per_pixel + self.view.camera_x,
            .y = (y - self.view.viewport.?.centerY()) * self.view.meters_per_pixel + self.view.camera_y,
        };
    }
};

pub const RectangleGeometry = struct {
    origin_x: f32,
    origin_y: f32,
    width: f32,
    height: f32,
    right_x: f32,
    right_y: f32,

    pub fn init(
        pivot_x: f32,
        pivot_y: f32,
        width: f32,
        height: f32,
        pivot_fraction_x: f32,
        pivot_fraction_y: f32,
        angle_radians: f32,
    ) RectangleGeometry {
        const offset_x = pivot_fraction_x * width;
        const offset_y = pivot_fraction_y * height;
        const right_x: f32 = if (angle_radians == 0) 1 else @cos(angle_radians);
        const right_y: f32 = if (angle_radians == 0) 0 else @sin(angle_radians);
        const origin_x = pivot_x - (offset_x * right_x - offset_y * right_y);
        const origin_y = pivot_y - (offset_x * right_y + offset_y * right_x);

        return .{
            .origin_x = origin_x,
            .origin_y = origin_y,
            .width = width,
            .height = height,
            .right_x = right_x,
            .right_y = right_y,
        };
    }

    /// Compute bounds in this geometry's coordinate space, including after a
    /// camera transform. Rotating a cached AABB instead would give looser bounds.
    pub fn bounds(self: RectangleGeometry) AABB {
        const x = self.origin_x;
        const y = self.origin_y;
        const down_x = -self.right_y;
        const down_y = self.right_x;
        const p1_x = x + self.width * self.right_x;
        const p1_y = y + self.width * self.right_y;
        const p2_x = x + self.height * down_x;
        const p2_y = y + self.height * down_y;
        const p3_x = x + self.height * down_x + self.width * self.right_x;
        const p3_y = y + self.height * down_y + self.width * self.right_y;

        return .{
            .min_x = @min(x, p1_x, p2_x, p3_x),
            .min_y = @min(y, p1_y, p2_y, p3_y),
            .max_x = @max(x, p1_x, p2_x, p3_x),
            .max_y = @max(y, p1_y, p2_y, p3_y),
        };
    }
};

pub const Command = union(CommandType) {
    set_view: View,
    clear_screen: ClearCommand,
    draw_rectangle: DrawRectangleCommand,
    draw_text: DrawTextCommand,
};

pub const CommandType = enum(u8) {
    set_view,
    clear_screen,
    draw_rectangle,
    draw_text,
};

pub const ClearCommand = struct {
    r: f32,
    g: f32,
    b: f32,
};

pub const DrawRectangleCommand = struct {
    rectangle: RectangleGeometry,
    texture: ?TexturePremultipliedSRGB = null,
    source_rect: ?Rect = null,
    filter: TextureFilter = .bilinear,
    tint_srgb: ?Color = null,
    flip_x: bool = false,
    flip_y: bool = false,
};

pub const DrawTextCommand = struct {
    x: f32,
    y: f32,
    string_offset: u16,
    string_len: u16,
    font: TexturePremultipliedSRGB,
    config: TextConfig,
};

/// Premultiplied BGRA sRGB texture for 2D sprites, UI, and fonts (`SoftwareRenderer` and
/// `VulkanRenderer` 2D pass).
pub const TexturePremultipliedSRGB = enum(u32) {
    missing_texture = 0,
    _,
};

/// Straight-RGBA sRGB color texture for 3D albedo and emissive maps.
pub const TextureSRGB = enum(u32) {
    missing_texture = 0,
    _,
};

/// Straight-RGBA linear UNORM data texture for 3D ORM, normal, and height maps.
pub const TextureLinear = enum(u32) {
    missing_texture = 0,
    _,
};

pub const TextureUploadOptions = struct {
    generate_mipmaps: bool = true,
};

/// Maximum joints per skinned mesh or skin pose (matches `animation.joint_count_max` and the
/// shared identity block reserved at offset `0` of the per-frame GPU `joint_buffer`).
pub const skin_joint_count_max: u32 = 256;

/// Backend-agnostic 3D vertex layout matching `VertexInput` locations 0..3 in `mesh.slang`.
pub const Vertex3D = extern struct {
    position: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
    /// `xyz` = +U tangent direction, `w` = +/-1 handedness (`B = cross(N, T) * w`).
    tangent: [4]f32,
};

/// Interleaved 64-byte skinned 3D vertex layout matching `SkinnedVertexInput` locations 0..5 in
/// `mesh.slang` and locations 0, 4, 5 in `shadow.slang`.
pub const SkinnedVertex3D = extern struct {
    position: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
    /// `xyz` = +U tangent direction, `w` = +/-1 handedness (`B = cross(N, T) * w`).
    tangent: [4]f32,
    /// Joint indices into the bound skin palette. Every lane must satisfy `joint < joint_count`
    /// (even when its weight is `0`) because shaders load all 4 lanes unconditionally.
    joints: [4]u16,
    /// Normalized joint weights packed as UNORM16 (`[0, 65535] -> [0.0, 1.0]`, sum == 65535).
    weights: [4]u16,
};

pub const DebugView = enum(u32) {
    lit = 0,
    world_normals = 1,
    uv_checker = 2,
    shadow_visibility = 3,
    gbuffer_normal_roughness = 4,
    gbuffer_albedo_ao = 5,
    hiz_min_depth = 6,
    hiz_max_depth = 7,
    gi_irradiance = 8,
    /// Merged Cascade 0 latitude masks (bits that carry radiance from any cascade, ORed down the
    /// hierarchy, so blocky by design): red = fraction above the world horizon, green = below
    /// it. All bits are set wherever the sky term is non-zero.
    gi_cascade_mask = 9,
    /// Isolated specular GI contribution (AgX tone-mapped, replacing `hdr_image` for inspection).
    gi_specular = 10,

    pub fn next(self: DebugView) DebugView {
        return switch (self) {
            .lit => .world_normals,
            .world_normals => .uv_checker,
            .uv_checker => .shadow_visibility,
            .shadow_visibility => .gbuffer_normal_roughness,
            .gbuffer_normal_roughness => .gbuffer_albedo_ao,
            .gbuffer_albedo_ao => .hiz_min_depth,
            .hiz_min_depth => .hiz_max_depth,
            .hiz_max_depth => .gi_irradiance,
            .gi_irradiance => .gi_cascade_mask,
            .gi_cascade_mask => .gi_specular,
            .gi_specular => .lit,
        };
    }

    /// Views that run the GI passes: lit shading and the GI inspection views.
    pub fn usesGI(self: DebugView) bool {
        return self == .lit or
            self == .gi_irradiance or
            self == .gi_cascade_mask or
            self == .gi_specular;
    }

    pub fn isHiZ(self: DebugView) bool {
        return self == .hiz_min_depth or self == .hiz_max_depth;
    }

    pub fn label(self: DebugView) []const u8 {
        return switch (self) {
            .lit => "lit",
            .world_normals => "world normals",
            .uv_checker => "UV checker",
            .shadow_visibility => "shadow visibility",
            .gbuffer_normal_roughness => "G-Buf norm|rough",
            .gbuffer_albedo_ao => "G-Buf albedo|AO",
            .hiz_min_depth => "Hi-Z min depth",
            .hiz_max_depth => "Hi-Z max depth",
            .gi_irradiance => "GI irradiance",
            .gi_cascade_mask => "GI C0 mask",
            .gi_specular => "GI specular",
        };
    }
};

pub const MeshHandle = enum(u32) { _ };
pub const ModelHandle = enum(u32) { _ };
pub const SkinnedMeshHandle = enum(u32) { _ };
pub const SkinnedModelHandle = enum(u32) { _ };

/// Opaque handle to a per-frame 3D skin pose pushed via `CommandBuffer3D.pushSkinPose`.
/// Low 32 bits store the per-frame slot index; high 32 bits store the frame generation
/// (`0` is reserved for `.bind_pose`, which selects each mesh's rest-pose palette — the shared
/// identity block for `createSkinnedMesh`, or the model's loaded GLB rest pose for
/// `loadSkinnedGLB*`).
pub const SkinHandle = enum(u64) {
    bind_pose = 0,
    _,

    pub fn pack(slot_index: u32, frame_generation: u32) SkinHandle {
        assert(slot_index > 0);
        assert(frame_generation > 0);
        const raw: u64 = (@as(u64, frame_generation) << 32) | @as(u64, slot_index);
        const handle: SkinHandle = @fromBackingInt(raw);
        assert(handle != .bind_pose);
        return handle;
    }

    pub fn slotIndex(self: SkinHandle) u32 {
        return @truncate(@backingInt(self));
    }

    pub fn frameGeneration(self: SkinHandle) u32 {
        return @truncate(@backingInt(self) >> 32);
    }
};

/// Contiguous joint-matrix span in the per-frame GPU `joint_buffer`.
/// Slot `0` is `.bind_pose` (`first_matrix = 0`, `joint_count = skin_joint_count_max`); animated
/// poses begin at `skin_joint_count_max`.
pub const SkinPoseSpan = struct {
    first_matrix: u32 = 0,
    joint_count: u16 = 0,
};

/// Opaque handle to a per-frame 3D material pushed via `CommandBuffer3D.pushMaterial`.
/// Low 32 bits store the per-frame slot index; high 32 bits store the frame generation
/// (`0` is reserved for `.default`, which is valid on every frame).
pub const MaterialHandle = enum(u64) {
    default = 0,
    _,

    pub fn pack(slot_index: u32, frame_generation: u32) MaterialHandle {
        assert(slot_index > 0);
        assert(frame_generation > 0);
        const raw: u64 = (@as(u64, frame_generation) << 32) | @as(u64, slot_index);
        const handle: MaterialHandle = @fromBackingInt(raw);
        assert(handle != .default);
        return handle;
    }

    pub fn slotIndex(self: MaterialHandle) u32 {
        return @truncate(@backingInt(self));
    }

    pub fn frameGeneration(self: MaterialHandle) u32 {
        return @truncate(@backingInt(self) >> 32);
    }
};

/// Value-type PBR material parameters. Omitted texture handles bind the backend's built-in 1x1
/// neutral fallbacks (`white_srgb`, `white_unorm`, `flat_normal_unorm`).
/// `orm_texture` uses packed linear channels (`R = AO`, `G = roughness`, `B = metallic`); leave
/// `occlusion_strength == 0.0` when `orm_texture` carries only roughness and metallic.
pub const Material = struct {
    base_color: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    emissive_factor: [3]f32 = .{ 0.0, 0.0, 0.0 },
    roughness: f32 = 1.0,
    metallic: f32 = 0.0,
    normal_scale: f32 = 0.0,
    occlusion_strength: f32 = 0.0,
    base_color_texture: ?TextureSRGB = null,
    orm_texture: ?TextureLinear = null,
    normal_texture: ?TextureLinear = null,
    emissive_texture: ?TextureSRGB = null,
    // TODO(pom): Add `height_texture: ?TextureLinear` and `height_scale: f32 = 0.0` once we have
    // authored linear heightmaps (e.g. cobblestone/flagstone PBR sets) for tangent-space
    // Parallax Occlusion Mapping on flat ARPG floors.
    /// When false, geometry using this material casts neither sun nor point-light shadows.
    cast_shadows: bool = true,
    /// Hides the repeats of the textures by reading them at a random offset per hexagon. Takes up
    /// to three times the texture reads where hexagons meet. The higher one shows there, so this
    /// needs height in the alpha of `orm_texture`: without it, the borders are straight lines. Only
    /// for textures without distinct shapes, such as mud or moss: cobblestones and bricks would be
    /// cut in half, and textures laid out for one mesh, such as a character's, would be scrambled.
    hex_tiling: bool = false,
    /// Largest share by which slow noise brightens or darkens `base_color`, in `[0, 1)`. Breaks up
    /// large surfaces that would otherwise have one even tone.
    brightness_variation: f32 = 0.0,
    /// Size of the light and dark patches, in repeats of the texture.
    brightness_variation_repeats: f32 = 2.5,
    /// Height between the lowest and the highest point of the bumps in the alpha of `orm_texture`.
    /// The mesh is their highest point. Only `CommandBuffer3D.pushMeshGrounded` uses it, to let the
    /// ground fill the gaps, such as those between the stones of a mound. Steep sides hardly change.
    /// Layers have their own `MaterialLayer.height_meters`, because it grows with the size at which
    /// a texture is laid.
    height_meters: f32 = 0.0,
    /// When false, global illumination ignores the light this surface gives off, though the surface
    /// still blocks light. For small emitters with their own `PointLight3D`, whose exact light and
    /// highlight would otherwise be doubled by GI's approximate ones.
    lights_indirect: bool = true,
};

/// Opaque handle to a per-frame layered material pushed via `CommandBuffer3D.pushLayeredMaterial`.
/// Packed like `MaterialHandle`, but a type of its own: layers cannot nest, and characters would
/// drag the ground's mask along as they walk.
pub const LayeredMaterialHandle = enum(u64) {
    /// The default material without any layers.
    default = 0,
    _,

    pub fn pack(slot_index: u32, frame_generation: u32) LayeredMaterialHandle {
        assert(slot_index > 0);
        assert(frame_generation > 0);
        const raw: u64 = (@as(u64, frame_generation) << 32) | @as(u64, slot_index);
        const handle: LayeredMaterialHandle = @fromBackingInt(raw);
        assert(handle != .default);
        return handle;
    }

    pub fn slotIndex(self: LayeredMaterialHandle) u32 {
        return @truncate(@backingInt(self));
    }

    pub fn frameGeneration(self: LayeredMaterialHandle) u32 {
        return @truncate(@backingInt(self) >> 32);
    }
};

/// A rectangle on the ground, in world meters.
pub const BoundsXZ = struct {
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
};

/// How much of each layer lies where, for one stretch of the world, seen from above. One mask can
/// serve a whole level: every `LayeredMaterial` decides which materials its channels stand for.
pub const LayerMask = struct {
    /// Red, green and blue hold the amounts of layers 0, 1 and 2, from 0 (none) to 1 (covers
    /// everything below it). `LayeredMaterial.mask_alpha` decides what alpha holds. A texel can
    /// span 20 cm or more, because the height maps of the layers supply the detail along the edges.
    /// Its edge continues outward.
    texture: TextureLinear,
    /// The part of the world the texture covers, whatever is drawn with it.
    bounds: BoundsXZ,
};

/// A material and how it lies on the ground. Its textures are projected from above onto the world's
/// X and Z axes, so they continue across meshes and ignore mesh UVs. Steep faces smear.
pub const MaterialLayer = struct {
    /// Reads the alpha of `orm_texture` as height: 0 is the lowest point, 1 the highest.
    material: MaterialHandle = .default,
    meters_per_repeat: f32 = 1.0,
    /// Height between the lowest and the highest point. Taller layers poke further out of others.
    height_meters: f32 = 0.0,
    /// How wet rain leaves the surface, however high above the water it is: 0 is dry and 1 is
    /// soaked. Makes it darker, shinier and less bumpy, which suits stone better than moss.
    surface_wetness: f32 = 0.0,
};

/// Ground made of a base and up to three layers on top of it, blended by height: stones rise out
/// of mud one by one instead of fading in. Either water or a fourth layer comes on top.
/// Draw with `CommandBuffer3D.pushMeshLayered`.
/// Shadows and `lights_indirect` follow the base material.
pub const LayeredMaterial = struct {
    pub const layer_count_max: u32 = 3;

    /// What the mask's alpha stands for. The mask has no room for both water and a fourth layer.
    /// Materials that share a mask can differ in this, but keep a wall between them: where the mask
    /// fades from one to the other, wetness would show up as a texture.
    pub const MaskAlpha = union(enum) {
        unused,
        /// The water level, from 0 (dry) over damp ground to 1 (deepest).
        wetness: struct {
            /// How far water reaches above the lowest point of the ground where wetness is 1.
            water_depth_meters: f32,
            /// How fast mud in the water hides the ground below it. At 25, water of 16 mm hides a
            /// third of it, and water of 40 mm almost two thirds.
            water_murkiness_per_meter: f32 = 25.0,
        },
        /// The amount of a fourth layer, which covers the others.
        layer: MaterialLayer,
    };

    base: MaterialLayer = .{},
    /// Applied in order: a later layer covers earlier ones.
    layers: [layer_count_max]?MaterialLayer = @splat(null),
    /// Required by `layers` and `mask_alpha`.
    mask: ?LayerMask = null,
    mask_alpha: MaskAlpha = .unused,
};

/// Opaque handle to a per-frame contact pushed via `CommandBuffer3D.pushGroundContact`.
pub const GroundContactHandle = enum(u64) {
    /// Meets the ground in a hard line, like `CommandBuffer3D.pushMesh`.
    none = 0,
    _,

    pub fn pack(slot_index: u32, frame_generation: u32) GroundContactHandle {
        assert(slot_index > 0);
        assert(frame_generation > 0);
        const raw: u64 = (@as(u64, frame_generation) << 32) | @as(u64, slot_index);
        const handle: GroundContactHandle = @fromBackingInt(raw);
        assert(handle != .none);
        return handle;
    }

    pub fn slotIndex(self: GroundContactHandle) u32 {
        return @truncate(@backingInt(self));
    }

    pub fn frameGeneration(self: GroundContactHandle) u32 {
        return @truncate(@backingInt(self) >> 32);
    }
};

/// How objects such as boulders and rubble meet the ground they stand on. Mud, moss and stones that
/// are higher than the object cover its base, so there is no straight line where the two cross.
/// The object can stand on the ground, sink into it or lean, all through its own transform.
/// Objects on one floor can share a contact. If they have bumps of their own, set
/// `Material.height_meters`. Draw with `CommandBuffer3D.pushMeshGrounded`
/// or `pushModelGrounded`.
pub const GroundContact = struct {
    /// What the floor is drawn with. A floor drawn with an ordinary material would not match.
    ground: LayeredMaterialHandle,
    /// Any point on the floor, which has to be flat below the object. The bumps of the ground rise
    /// from there: the floor's mesh is their lowest point.
    floor_position: Vec3 = Vec3.zero,
    /// Unit vector away from the floor. On a ramp, the direction its top side faces. An object that
    /// stands half on a ramp and half on flat ground only fades into one of them.
    floor_normal: Vec3 = Vec3.unit_y,
    /// The object takes over from the ground within this height. The default is as sharp as the
    /// edges between layers, and 0 is as sharp as a pixel. At 0.1, a heap of dirt melts into the mud, but stones look
    /// see-through.
    fade_meters: f32 = 0.008,
    /// As in `MaterialLayer`: 0 is dry and 1 is soaked. Just above a puddle, everything is damp.
    surface_wetness: f32 = 0.0,
};

// @TODO(adi): Add flowing water. It needs its own material and its own mesh.
// Start with a mesh strip that follows the stream and scroll the ripple normal map along it.
// If water has to go around rocks or two streams have to join, use a flow map instead:
// - Small texture over the water. R and G are the flow direction in X and Z. Length is the speed.
// - Split the water into hexagons. Each one reads the flow map once at its center and scrolls its
//   ripples that way. Blend the 3 nearest hexagons.
// - Hexagons should be bigger than a ripple and smaller than a bend. Try 0.5 to 1 m.
// - Fill the flow map when the level loads. If a level tile is rotated, rotate its directions too.
// Talk: https://www.youtube.com/watch?v=Qxn7p2Hdqy0&t=602

pub const ProjectionKind = enum(u32) {
    perspective = 0,
    orthographic = 1,
};

pub const View3D = struct {
    view_matrix: Mat4,
    projection_matrix: Mat4,
    view_projection: Mat4,
    camera_position: Vec3,
    projection: ProjectionKind,
    clip_near: f32,
    clip_far: f32,
};

pub const Lighting3D = struct {
    /// Unit vector towards the sun or moon. Needs a direction even while `light_color` is zero.
    to_light: Vec3,
    light_color: Vec3,
    sky_ambient: Vec3,
    ground_ambient: Vec3,
};

/// Analytical world-space point light evaluated in the Post-Hi-Z, Pre-RC deferred pass.
pub const PointLight3D = struct {
    /// World-space position in meters.
    position: Vec3,
    /// Linear RGB color tint; each channel must be finite and `>= 0.0`.
    color: Vec3,
    /// Luminous intensity multiplier; must be finite and `>= 0.0`.
    intensity: f32,
    /// Culling and smooth-falloff outer radius in meters; must be finite and `> 0.0`.
    radius: f32,
    mode: Mode = .physical,
    /// Scenery blocks the light through the height map given to `setSceneryHeightMap`, and
    /// characters (skinned meshes) through a map of them drawn every frame, on screen or not; other
    /// moving meshes do not.
    ///
    /// Any number of lights can cast shadows, because every pixel only computes those of the two
    /// that would be brightest there. The others still light it, unshadowed, and leak through walls
    /// unless `room` stops them.
    cast_shadows: bool = false,
    /// Radius of the glowing part in meters. Shadows blur over this width, more so the farther
    /// they fall from whatever casts them. `0.0` casts sharp shadows.
    source_radius_meters: f32 = 0.0,
    /// Size of the light as smooth surfaces reflect it: a wider one spreads the same highlight over
    /// more ground, so it gets dimmer. `0.0` leaves only the blur of the surface itself, which can
    /// sparkle on very smooth ones.
    highlight_radius_meters: f32 = 0.16,
    /// How far from the light characters still cast shadows, fading out toward that distance.
    /// Scenery blocks the light at any distance. `null` means `radius`, and `0.0` turns character
    /// shadows off.
    character_shadow_distance_meters: ?f32 = null,
    /// Room the light belongs to: keeps it from leaking through walls wherever it casts no shadows,
    /// or while there is no height map. `null` never clips.
    room: ?RoomBounds = null,
    /// Overrides distance when lights compete for a budget: higher tiers always beat lower ones,
    /// and within a tier the light closest to `Environment3D.point_light_focus` wins.
    priority: u8 = 0,

    /// Ground rectangle of a room in world-space meters, with its edges along the center lines of
    /// the walls. Light fades out over `fade_meters` centered on each edge, so walls at least that
    /// thick hide the fade. Across an edge shared by two rooms, copies of one light sum to exactly
    /// one light, so a moving light can cross a doorway by being pushed once per room.
    pub const RoomBounds = struct {
        min_x: f32,
        min_z: f32,
        max_x: f32,
        max_z: f32,

        /// Matches `room_fade_meters` in `point_lights.slang`.
        pub const fade_meters: f32 = 0.5;
    };

    pub const Mode = enum {
        /// Diffuse light plus a specular highlight, for lights the player can see the source of.
        physical,
        /// Diffuse light only, and it also lights metal, which would otherwise stay black without
        /// a highlight. For lights without a visible source.
        fill,
        /// The light of `fill` plus the highlight of `physical`. For small visible lights that
        /// should also colour metal, such as fireflies.
        fill_with_highlight,
    };
};

/// The light radius the player carries, so the area around them stays readable in the dark.
///
/// It has the lowest priority of all lights: where point lights shine it only tops them up to its
/// own brightness, so fires keep their color next to the player. Sunlight, moonlight and bounced
/// light do not hold it back.
///
/// Unlike a `PointLight3D` it falls off slowly near its center. It lights metal too, and smooth
/// ground such as marble shows a broad sheen between the player and the camera; rough ground such
/// as mud shows none. The scenery given to `setSceneryHeightMap` blocks it, and characters do if
/// `character_shadows` is set. It has a shadow slot of its own, so it never competes with the
/// lights from `pushPointLight`.
pub const CharacterLight3D = struct {
    /// World-space position in meters, over the player. The light fades with the distance from
    /// here, and scenery in between blocks it. Below the top of the walls it stays in the room.
    position: Vec3,
    /// Linear RGB color tint; each channel must be finite and `>= 0.0`.
    color: Vec3,
    /// Brightness at the center; must be finite and `>= 0.0`.
    intensity: f32,
    /// Distance in meters at which the light has faded out; must be finite and `> 0.0`.
    radius: f32,
    /// Shadows blur over this width, as for `PointLight3D.source_radius_meters`.
    source_radius_meters: f32 = 0.5,
    /// Width of the sheen, as for `PointLight3D.highlight_radius_meters`. There is no lamp to
    /// reflect, so the default is wide enough to leave the ground visible: a small one burns a
    /// white spot into it.
    highlight_radius_meters: f32 = 1.0,
    /// Shadows of characters (skinned meshes), the player's own included. `null` casts none.
    character_shadows: ?CharacterShadows = null,

    pub const CharacterShadows = struct {
        /// Where the light seems to come from: it shades surfaces and casts shadows from here.
        /// Above every head, shadows stay short, and on the camera's side of the player, the sides
        /// that the camera sees are lit. It may reach into a wall, unlike `position`, which would
        /// put the whole light out.
        origin: Vec3,
        /// The ground under the player, at least `height_meters_min` below `origin`.
        ground_center: Vec3,
        /// Distance in meters from `ground_center` at which shadows have faded out. Characters
        /// beyond it cost nothing.
        range_meters: f32 = 7.0,
        /// Shadows blur over this width, as for `PointLight3D.source_radius_meters`.
        source_radius_meters: f32 = 0.2,

        pub const height_meters_min: f32 = 1.0;
    };
};

/// Visible point light with its precomputed squared distance to `Environment3D.point_light_focus`.
pub const PointLightEntry = struct {
    light: PointLight3D,
    focus_distance_sq: f32,
};

/// Square shadow-map resolution in texels. Changing this at runtime recreates the depth target.
pub const ShadowResolution = enum(u32) {
    low_1024 = 1024,
    medium_2048 = 2048,
    high_4096 = 4096,

    pub fn pixels(self: ShadowResolution) u32 {
        return @backingInt(self);
    }

    pub fn fromPixels(size_pixels: u32) ?ShadowResolution {
        return switch (size_pixels) {
            @backingInt(ShadowResolution.low_1024) => .low_1024,
            @backingInt(ShadowResolution.medium_2048) => .medium_2048,
            @backingInt(ShadowResolution.high_4096) => .high_4096,
            else => null,
        };
    }
};

/// Hardware-PCF shadow filtering mode.
pub const ShadowFilter = enum(u32) {
    /// Single 2x2 bilinear comparison tap.
    pcf_2x2 = 0,
    /// 3x3 grid of 2x2 comparison taps (9 taps).
    pcf_3x3 = 1,
    /// 5x5 tent filter packed into 9 bilinear comparison taps.
    tent_5x5 = 2,
    /// 7x7 tent filter packed into 16 bilinear comparison taps.
    tent_7x7 = 3,
};

/// Shadow preset combining a resolution and filter mode.
pub const ShadowQuality = enum {
    off,
    low,
    medium,
    high,
    ultra,

    pub fn next(self: ShadowQuality) ShadowQuality {
        return switch (self) {
            .off => .low,
            .low => .medium,
            .medium => .high,
            .high => .ultra,
            .ultra => .off,
        };
    }

    pub fn label(self: ShadowQuality) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low (1024 2x2)",
            .medium => "med (2048 3x3)",
            .high => "high (2048 5x5)",
            .ultra => "ultra (4096 7x7)",
        };
    }
};

/// Shadow acne bias parameters for the shadow pass (depth) and lighting pass (normal offset).
pub const ShadowBias = struct {
    /// Receiver offset along the geometric normal in shadow texels, scaled by `1 - NdotL`.
    normal_texels: f32 = 1.5,
    /// Constant rasterizer depth bias applied during the shadow pass.
    depth_constant: f32 = 1.25,
    /// Slope-scaled rasterizer depth bias applied during the shadow pass.
    depth_slope: f32 = 1.75,

    pub const default: ShadowBias = .{};
};

/// Directional orthographic shadow map settings. The light frustum fits tightly around the active
/// camera frustum clipped to `[receiver_height_meters_min, receiver_height_meters_max]` and
/// `distance_meters_max`, aligned to the screen's horizontal axis and snapped to integer
/// light-space texels so panning does not cause shadow-edge swimming.
pub const Shadow3D = struct {
    enabled: bool = true,
    resolution: ShadowResolution = .medium_2048,
    filter: ShadowFilter = .tent_5x5,
    /// Lowest world-space Y height of visible shadow receivers, in meters. Hard receiver bound:
    /// visible surfaces below this height can project outside the fitted box and drop abruptly to
    /// unshadowed (especially with `edge_fade_fraction == 0.0`), so set per room/zone to cover the
    /// deepest visible floor or pit.
    receiver_height_meters_min: f32 = -1.0,
    /// Highest world-space Y height of visible shadow receivers, in meters. Hard receiver bound:
    /// visible surfaces above this height (raised floors, tall walls, flying actors) can project
    /// outside the fitted box and lose shadows abruptly, so size per room/zone accordingly.
    receiver_height_meters_max: f32 = 4.0,
    /// Maximum camera view-space depth included in the fitted shadow box, in meters. Caps
    /// low-pitch or horizontal views from stretching the shadow frustum out to `clip_far`.
    distance_meters_max: f32 = 55.0,
    /// Extra light-space depth extended toward the sun past the visible slab so off-screen
    /// casters between the sun and the screen still cast shadows without hardware depth clamping.
    caster_depth_padding_meters: f32 = 25.0,
    /// Outer fraction `[0.0, 0.5]` of the shadow box over which shadows fade to lit. Defaults to
    /// `0.0` because the fitted box already extends past the visible screen edges.
    edge_fade_fraction: f32 = 0.0,
    bias: ShadowBias = .default,

    pub fn fromQuality(quality: ShadowQuality) Shadow3D {
        return switch (quality) {
            .off => .{ .enabled = false },
            .low => .{
                .enabled = true,
                .resolution = .low_1024,
                .filter = .pcf_2x2,
            },
            .medium => .{
                .enabled = true,
                .resolution = .medium_2048,
                .filter = .pcf_3x3,
            },
            .high => .{
                .enabled = true,
                .resolution = .medium_2048,
                .filter = .tent_5x5,
            },
            .ultra => .{
                .enabled = true,
                .resolution = .high_4096,
                .filter = .tent_7x7,
            },
        };
    }
};

/// ASC-CDL grading applied in AgX log/sigmoid space after the contrast curve and before the
/// outset display transform: `graded = pow(max(value * slope + offset, 0), power)`, followed by
/// Rec.709 luma saturation. Field defaults form the neutral identity look (`AgXLook.default`);
/// `PostProcess3D` defaults to `.punchy`.
pub const AgXLook = struct {
    /// Per-channel multiplier (gain / highlights tint). Must be finite and `>= 0.0`.
    /// `Vec3.one` is neutral; values `> 1` brighten highlights and push color tint in upper tones,
    /// while values `< 1` dim them.
    slope: Vec3 = Vec3.one,
    /// Per-channel additive bias (lift / black-level tint). Must be finite; `Vec3.zero` is
    /// neutral. Small positive values (e.g. `0.01..0.05`) lift and tint shadows; small negative
    /// values crush darks before clamping at `0.0`.
    offset: Vec3 = Vec3.zero,
    /// Per-channel gamma exponent (midtone contrast / tint). Must be finite and `> 0.0`.
    /// `Vec3.one` is neutral; values `> 1` (e.g. `1.35` in `.punchy`) darken midtones for higher
    /// contrast, while values `< 1` lift midtones and soften contrast.
    power: Vec3 = Vec3.one,
    /// Color saturation around Rec.709 luma (`0.0` = monochrome, `1.0` = neutral, `> 1.0` = more
    /// vivid; `.punchy` uses `1.4` to restore vibrancy after AgX's desaturating inset). Must be
    /// finite and `>= 0.0`.
    saturation: f32 = 1.0,

    /// Neutral identity look ("AgX - Default").
    pub const default: AgXLook = .{};
    /// Canonical Blender "AgX - Punchy" look.
    pub const punchy: AgXLook = .{
        .slope = Vec3.one,
        .offset = Vec3.zero,
        .power = Vec3.splat(1.35),
        .saturation = 1.4,
    };
};

/// 5-mip Jimenez progressive dual-filter HDR bloom composited into linear HDR before exposure
/// and AgX tone-mapping.
pub const Bloom3D = struct {
    /// Multiplier for adding the upsampled bloom pyramid back into linear HDR (`hdr += bloom *
    /// intensity`). Because all 5 mips accumulate additively, typical values are `0.03..0.12`.
    /// Setting `0.0` skips all bloom GPU passes completely. Must be finite and `>= 0.0`.
    intensity: f32 = 0.06,
    /// Minimum linear HDR brightness (`max(r, g, b)`) needed to enter the bloom pyramid on Pass 0.
    /// `1.0` leaves matte diffuse surfaces crisp while blooming HDR specular highlights and
    /// emitters; `0.0` produces physically based lens-veil bloom across the whole frame
    /// (`soft_knee_fraction` has no effect at `0.0`). Must be finite and `>= 0.0`.
    threshold: f32 = 1.0,
    /// Normalized `[0.0, 1.0]` fraction of `threshold` controlling the smooth quadratic fade-in
    /// half-width (`knee = threshold * soft_knee_fraction`), spanning
    /// `[threshold - knee, threshold + knee]`. Prevents moving highlights from visibly popping as
    /// they cross `threshold`; `0.0` produces a hard cutoff, `1.0` ramps from `0.0` to
    /// `2 * threshold`, and the fraction has no effect when `threshold == 0.0`.
    soft_knee_fraction: f32 = 0.5,
    /// 9-tap 3x3 tent filter spread during each upsample pass, in source-mip texels. `1.0` is a
    /// clean standard halo; `1.5..2.0` widens and softens the glow (above `~2.5` taps can separate
    /// into faint grid artifacts); `< 1.0` tightens the halo around silhouettes. Must be finite
    /// and `>= 0.0`.
    filter_radius: f32 = 1.0,
};

pub const PostProcess3D = struct {
    pub const exposure_ev_min: f32 = -16.0;
    pub const exposure_ev_max: f32 = 16.0;

    /// Photographic exposure adjustment in EV stops (`linear_scale = exp2(exposure_ev)`), applied
    /// to `hdr + bloom` right before AgX. `0.0` is neutral, `+1.0` doubles scene brightness, and
    /// `-1.0` halves it. Must lie in `[exposure_ev_min, exposure_ev_max]`.
    exposure_ev: f32 = 0.0,
    /// ASC-CDL grading look applied inside AgX space (`.punchy` or `.default`, or custom per-zone
    /// tint/contrast/saturation).
    look: AgXLook = .punchy,
    /// Multi-mip linear HDR bloom parameters (`bloom.intensity = 0.0` disables bloom).
    bloom: Bloom3D = .{},
};

/// Cascade 0 probe spacing for screen-plane radiance cascades GI. Changing the resolved pixel
/// spacing at runtime lazily recreates the cascade atlas.
pub const GIProbeSpacing = enum {
    /// `8 px` at every resolution. Compared to `4 px`, it quarters the probe count so each cascade
    /// can carry 2x directions and a 2x longer Cascade 0 interval (`L0 = 16 px`, 7 cascades at
    /// 720p/1080p) at the exact same ray count and angular ray gap (`12.6 px`), improving pillar
    /// shadows without increasing moving-emitter noise.
    auto,
    fine_4px,
    medium_8px,
    coarse_16px,

    pub fn next(self: GIProbeSpacing) GIProbeSpacing {
        return switch (self) {
            .auto => .fine_4px,
            .fine_4px => .medium_8px,
            .medium_8px => .coarse_16px,
            .coarse_16px => .auto,
        };
    }

    pub fn resolvePixels(self: GIProbeSpacing) u32 {
        return switch (self) {
            .auto => 8,
            .fine_4px => 4,
            .medium_8px => 8,
            .coarse_16px => 16,
        };
    }

    pub fn label(self: GIProbeSpacing) []const u8 {
        return switch (self) {
            .auto => "auto",
            .fine_4px => "4px",
            .medium_8px => "8px",
            .coarse_16px => "16px",
        };
    }
};

/// Screen-space 2.5D Radiance Cascades diffuse and glossy specular global illumination settings.
pub const GI3D = struct {
    enabled: bool = true,
    /// Glossy specular GI from the cascades. When false, indirect specular falls back to the
    /// hemispheric ambient while diffuse GI stays active.
    specular_enabled: bool = true,
    /// Surfaces lit only by the sky or by GI also bounce light, by reflecting the previous frame's
    /// GI. Without it they count as black and shadowed areas read too dark. Later bounces trail a
    /// moving light by one frame each and fade quickly; direct light and the first bounce never
    /// lag.
    multi_bounce_enabled: bool = false,
    probe_spacing: GIProbeSpacing = .auto,
    /// Multiplier applied to diffuse and specular GI radiance when compositing onto linear HDR.
    intensity: f32 = 1.0,
    /// Hue-preserving upper radiance cap on sampled bounce hits to suppress specular fireflies.
    /// At most `max_bounce_radiance_limit`, so the packed `r11g11b10f` GI images cannot overflow.
    max_bounce_radiance: f32 = 16.0,
    /// How far behind its visible front face every depth sample is assumed to extend, in meters,
    /// when marking occluded latitudes (visibility-bitmask thickness).
    occluder_thickness_meters: f32 = 0.75,
    /// Cascade 0 interval length as a multiple of the probe spacing, in `[0.25, 8]`; every
    /// cascade's interval scales with it. Larger values satisfy the radiance cascades penumbra
    /// criterion so obstacles cast cleaner shadows across fewer cascades, while keeping
    /// `scale <= direction_multiplier` preserves a tight angular ray gap (`4 * pi * scale /
    /// direction_multiplier`, `12.6 px` at default `2.0 / 2x`) so moving lights stay smooth.
    cascade_zero_distance_scale: f32 = 2.0,
    /// Multiplies every cascade's ray directions (longitudes), a power of two in
    /// `[1, direction_multiplier_max]`. Raise alongside `cascade_zero_distance_scale` to keep the
    /// angular ray gap tight and small moving emitters smooth. Defaults to `2` with `8 px` probes
    /// (`16` Cascade 0 longitudes, matching the ray count of `4 px` at `1x`). Atlases are a little
    /// over `render height * multiplier` tall; requests exceeding device limits are refused with
    /// `GIRejectionReason.exceeds_size_limit`.
    direction_multiplier: u32 = 2,
    /// Ray-march quality control, a power of two in `[1, 16]`. `1` marches full-resolution depth
    /// and radiance pixel by pixel across every cascade (reference mode). Larger values use
    /// distance-growing steps in Cascade 0 (1 px full-res over `[1, 4]`, then half-res capped at
    /// `min(value, 8)` px) and set the per-cascade step budget on upper cascades (`32` steps at
    /// `2`, `16` at `4`, `8` at `8`/`16`), stretching upper steps past `march_step_pixels_max`
    /// when intervals are wide (e.g. `8..64 px` at `4`).
    march_step_pixels_max: u32 = 4,
    /// How strongly bright pixels pull the half-resolution depth towards their own depth
    /// (`weight = 1 + emitter_depth_weight * luminance`). Off by default: in the fox garden it
    /// made moving emitters' floor pools dimmer and less stable, because the pulled depth turns
    /// mixed emitter/floor texels into floating occluders. The shader caps `weight` at 16, which
    /// bounds how far one bright pixel pulls the average.
    emitter_depth_weight: f32 = 0.0,

    /// Largest `direction_multiplier`.
    pub const direction_multiplier_max: u32 = 8;
    /// Largest `max_bounce_radiance`: the dominant light extracted from it reaches roughly
    /// `pi * max_bounce_radiance`, which must stay below `r11g11b10f`'s 64512.
    pub const max_bounce_radiance_limit: f32 = 4096.0;
};

pub const Environment3D = struct {
    lighting: Lighting3D,
    shadow: Shadow3D = .{},
    gi: GI3D = .{},
    post_process: PostProcess3D = .{},
    /// Size of every 3D render target (G-Buffer, Hi-Z, GI, HDR, bloom) relative to the window's
    /// drawable, per axis (see `renderExtent`). Tone mapping upscales the HDR image bilinearly to
    /// the window, and the 2D overlay always draws at full resolution. GPU cost of the 3D passes
    /// scales with the square of this, so `0.5` on a high-DPI screen renders a quarter of the
    /// pixels. Changing it recreates those targets after a GPU idle (reported through
    /// `FrameReport.render_scale_rejected` on failure).
    render_scale: f32 = 1.0,
    /// World-space point (usually the player) that decides which point lights keep their shadow
    /// and unshadowed budget slots: the closest win. `null` uses the camera position, which
    /// barely tells lights apart under a distant ARPG camera.
    point_light_focus: ?Vec3 = null,

    pub const render_scale_min: f32 = 0.25;
    pub const render_scale_max: f32 = 2.0;

    pub fn assertValid(self: Environment3D) void {
        const lighting = self.lighting;
        const shadow = self.shadow;
        const gi = self.gi;
        const post_process = self.post_process;
        assertVec3Finite(lighting.to_light);
        assert(@abs(lighting.to_light.lengthSquared() - 1.0) < 1e-3);
        assertVec3Finite(lighting.light_color);
        assertVec3Finite(lighting.sky_ambient);
        assertVec3Finite(lighting.ground_ambient);
        assert(std.math.isFinite(shadow.receiver_height_meters_min));
        assert(std.math.isFinite(shadow.receiver_height_meters_max));
        assert(shadow.receiver_height_meters_max > shadow.receiver_height_meters_min);
        assertFinitePositive(shadow.distance_meters_max);
        assertFiniteNonNegative(shadow.caster_depth_padding_meters);
        assert(shadow.edge_fade_fraction >= 0.0);
        assert(shadow.edge_fade_fraction <= 0.5);
        assertFiniteNonNegative(shadow.bias.normal_texels);
        assertFiniteNonNegative(shadow.bias.depth_constant);
        assertFiniteNonNegative(shadow.bias.depth_slope);
        assertFiniteNonNegative(gi.intensity);
        assertFinitePositive(gi.max_bounce_radiance);
        assert(gi.max_bounce_radiance <= GI3D.max_bounce_radiance_limit);
        assertFinitePositive(gi.occluder_thickness_meters);
        assert(std.math.isFinite(gi.cascade_zero_distance_scale));
        assert(gi.cascade_zero_distance_scale >= 0.25);
        assert(gi.cascade_zero_distance_scale <= 8.0);
        assert(gi.direction_multiplier >= 1);
        assert(std.math.isPowerOfTwo(gi.direction_multiplier));
        assert(gi.direction_multiplier <= GI3D.direction_multiplier_max);
        assert(std.math.isPowerOfTwo(gi.march_step_pixels_max));
        assert(gi.march_step_pixels_max <= 16);
        assertFiniteNonNegative(gi.emitter_depth_weight);
        assert(post_process.exposure_ev >= PostProcess3D.exposure_ev_min);
        assert(post_process.exposure_ev <= PostProcess3D.exposure_ev_max);
        assertVec3Finite(post_process.look.slope);
        assert(post_process.look.slope.x >= 0.0);
        assert(post_process.look.slope.y >= 0.0);
        assert(post_process.look.slope.z >= 0.0);
        assertVec3Finite(post_process.look.offset);
        assertVec3Finite(post_process.look.power);
        assert(post_process.look.power.x > 0.0);
        assert(post_process.look.power.y > 0.0);
        assert(post_process.look.power.z > 0.0);
        assertFiniteNonNegative(post_process.look.saturation);
        assertFiniteNonNegative(post_process.bloom.intensity);
        assertFiniteNonNegative(post_process.bloom.threshold);
        assert(post_process.bloom.soft_knee_fraction >= 0.0);
        assert(post_process.bloom.soft_knee_fraction <= 1.0);
        assertFiniteNonNegative(post_process.bloom.filter_radius);
        assert(std.math.isFinite(self.render_scale));
        assert(self.render_scale >= render_scale_min);
        assert(self.render_scale <= render_scale_max);
        if (self.point_light_focus) |focus| assertVec3Finite(focus);
    }
};

pub const RenderExtent = struct {
    width: u32,
    height: u32,
};

/// 3D render target size for a window drawable and `Environment3D.render_scale`: each axis
/// rounded to the nearest pixel, at least 1.
pub fn renderExtent(drawable: RenderExtent, render_scale: f32) RenderExtent {
    assert(drawable.width > 0);
    assert(drawable.height > 0);
    assert(render_scale >= Environment3D.render_scale_min);
    assert(render_scale <= Environment3D.render_scale_max);
    const width: f32 = @round(@as(f32, @floatFromInt(drawable.width)) * render_scale);
    const height: f32 = @round(@as(f32, @floatFromInt(drawable.height)) * render_scale);
    const result: RenderExtent = .{
        .width = @max(1, @as(u32, @intFromFloat(width))),
        .height = @max(1, @as(u32, @intFromFloat(height))),
    };
    assert(result.width <= drawable.width * 2);
    assert(result.height <= drawable.height * 2);
    return result;
}

test "renderExtent rounds each axis and never reaches zero" {
    const half = renderExtent(.{ .width = 2880, .height = 1864 }, 0.5);
    try std.testing.expectEqual(@as(u32, 1440), half.width);
    try std.testing.expectEqual(@as(u32, 932), half.height);
    const odd = renderExtent(.{ .width = 1281, .height = 721 }, 0.75);
    try std.testing.expectEqual(@as(u32, 961), odd.width);
    try std.testing.expectEqual(@as(u32, 541), odd.height);
    const tiny = renderExtent(.{ .width = 1, .height = 1 }, 0.25);
    try std.testing.expectEqual(@as(u32, 1), tiny.width);
    try std.testing.expectEqual(@as(u32, 1), tiny.height);
    const same = renderExtent(.{ .width = 1280, .height = 720 }, 1.0);
    try std.testing.expectEqual(@as(u32, 1280), same.width);
    try std.testing.expectEqual(@as(u32, 720), same.height);
}

pub const RenderScaleRejectionReason = enum {
    out_of_memory,
    device_error,
    /// The GI probe grid's images would exceed the image size limit at this render size (a
    /// fine grid above a ~7280 px wide render); a coarser `GI3D.probe_spacing` allows it.
    exceeds_size_limit,
};

pub const RenderScaleRejection = struct {
    requested: f32,
    /// Render scale whose targets stayed in place after the failed resize.
    active: f32,
    reason: RenderScaleRejectionReason,
};

pub const GLBLoadOptions = struct {
    /// When true, centers vertices around the scene AABB midpoint and scales so the maximum
    /// extent equals 1.0. Default preserves authored metric scale.
    normalize_to_unit_extent: bool = false,
};

pub const SkinnedGLBLoadOptions = struct {
    skin_index: u32 = 0,
    /// Multiplier applied to the rest-pose bounding-sphere radius for conservative camera and
    /// shadow OBB frustum culling so swinging limbs and tails do not clip out near frustum edges.
    bounds_padding_factor: f32 = 1.25,
    /// Optional precomputed rest-pose skin matrices (`global[joint] * inverse_bind`) matching
    /// `skin_index`. When `null`, `loadSkinnedGLBDocument` computes rest transforms from the
    /// default scene via `glb.Document.sceneWalker`.
    rest_skin_matrices: ?[]const Mat4 = null,
};

pub const ShadowRejectionReason = enum {
    out_of_memory,
    device_error,
};

pub const ShadowRejection = struct {
    /// Requested resolution (`null` when disabling shadows).
    requested: ?ShadowResolution,
    /// Existing shadow target resolution kept in place (`null` when shadows are off).
    active: ?ShadowResolution,
    reason: ShadowRejectionReason,
};

pub const GIRejectionReason = enum {
    out_of_memory,
    device_error,
    /// The requested probe grid's images (`GI3D.probe_spacing` with `GI3D.direction_multiplier`)
    /// would exceed the image size limit at the current render size; GI keeps rendering with the
    /// active grid.
    exceeds_size_limit,
};

pub const GIRejection = struct {
    requested: GIProbeSpacing,
    /// Existing cascade probe spacing policy kept in place after the failed resize.
    active: GIProbeSpacing,
    requested_direction_multiplier: u32,
    /// Existing `GI3D.direction_multiplier` kept in place after the failed resize.
    active_direction_multiplier: u32,
    reason: GIRejectionReason,
};

/// How much GPU timing the renderer measures. Changing it takes effect on the next frame.
pub const GPUTimingMode = enum {
    /// Measures nothing. Best for shipping: drivers (notably Metal/KosmicKrisp) do extra work for
    /// every timestamp.
    off,
    /// Only `FrameReport.gpu_work_ns`, from two timestamps per command buffer.
    total,
    /// Also `FrameReport.gpu_pass_timings_3d`, from one more timestamp per 3D pass.
    passes,
};

/// Per-pass hardware GPU execution breakdown for a 3D frame, in nanoseconds. Disabled passes
/// report `0`. The sum of all fields approximates `FrameReport.gpu_work_ns`.
pub const GPUPassTimings3D = struct {
    /// The sun's shadow map, the top-down map of characters near flames, and the map of those
    /// around the player.
    shadow_ns: u64 = 0,
    mesh_ns: u64 = 0,
    hiz_ns: u64 = 0,
    /// Deferred analytical point lights and their shadows.
    point_lights_ns: u64 = 0,
    /// Includes half-resolution downsample, cascade trace/merge, and Cascade 0 L2 SH projection.
    gi_trace_ns: u64 = 0,
    /// Half-resolution SH gather and dominant-light extraction.
    gi_gather_ns: u64 = 0,
    /// Full-resolution diffuse and specular GI composite.
    gi_upsample_ns: u64 = 0,
    bloom_ns: u64 = 0,
    /// Combined swapchain render pass covering AgX tone mapping and any 2D HUD overlay draws.
    tonemap_hud_ns: u64 = 0,
};

pub const FrameReport = struct {
    presented: bool = false,
    dropped_quad_count: u32 = 0,
    dropped_text_byte_count: u32 = 0,
    dropped_instance_count: u32 = 0,
    dropped_skinned_instance_count: u32 = 0,
    dropped_material_count: u32 = 0,
    dropped_layered_material_count: u32 = 0,
    dropped_ground_contact_count: u32 = 0,
    dropped_skin_pose_count: u32 = 0,
    dropped_point_light_count: u32 = 0,
    shadow_rejected: ?ShadowRejection = null,
    gi_rejected: ?GIRejection = null,
    render_scale_rejected: ?RenderScaleRejection = null,
    /// Active CPU time spent recording and submitting GPU work inside `endDrawing*`, excluding
    /// fence waits, swapchain acquire waits, and presentation/vsync waits.
    renderer_cpu_work_ns: u64 = 0,
    /// Most recently completed GPU execution time from hardware timestamp queries, or `null` when
    /// unavailable or `GPUTimingMode.off`. For 3D frames, offscreen passes run in a separate
    /// submit without waiting on swapchain acquisition so swapchain/vblank waits are excluded;
    /// single-submit 2D frames wait at `color_attachment_output` and can include swapchain wait
    /// time.
    gpu_work_ns: ?u64 = null,
    /// Most recently completed per-pass GPU breakdown for 3D frames from hardware timestamp
    /// queries, or `null` for 2D frames, when unavailable, or unless `GPUTimingMode.passes`.
    gpu_pass_timings_3d: ?GPUPassTimings3D = null,
};

pub const DrawStats3D = struct {
    instance_count: u32 = 0,
    skinned_instance_count: u32 = 0,
    draw_call_count: u32 = 0,
    indirect_batch_count: u32 = 0,
    shadow_draw_call_count: u32 = 0,
    shadow_indirect_batch_count: u32 = 0,
    point_light_count: u32 = 0,
    shadowed_point_light_count: u32 = 0,
    downgraded_point_light_count: u32 = 0,
    dropped_point_light_count: u32 = 0,
};

pub const Scene3DConfig = struct {
    vertex_capacity: u32 = 65_536,
    index_capacity: u32 = 262_144,
    mesh_capacity: u32 = 256,
    skinned_vertex_capacity: u32 = 32_768,
    skinned_index_capacity: u32 = 131_072,
    skinned_mesh_capacity: u32 = 64,
    /// Additional texture slots reserved in `VulkanRenderer`'s shared texture table for 3D maps.
    texture_capacity: u32 = 128,
    model_capacity: u32 = 64,
    model_primitive_capacity: u32 = 512,
    skinned_model_capacity: u32 = 32,
    skinned_model_primitive_capacity: u32 = 128,
    /// Maximum per-frame materials pushed via `CommandBuffer3D.pushMaterial` (including slot 0
    /// `.default`). Exceeding this limit panics in debug builds and falls back to `.default` in
    /// release builds. At most 65,536 together with `model_primitive_capacity`, because grounded
    /// meshes store a material in 16 bits.
    material_capacity: u32 = 512,
    /// Maximum per-frame layered materials pushed via `CommandBuffer3D.pushLayeredMaterial`
    /// (including slot 0 `.default`). Exceeding this limit panics in debug builds and falls back to
    /// `.default` in release builds.
    layered_material_capacity: u32 = 32,
    /// Maximum per-frame contacts pushed via `CommandBuffer3D.pushGroundContact` (including slot 0
    /// `.none`), at most 65,536. Exceeding this limit panics in debug builds and falls back to
    /// `.none` in release builds.
    ground_contact_capacity: u32 = 64,
    /// Maximum expanded rigid 3D mesh instances emitted per frame (each `pushModel` expands into
    /// `modelPrimitiveCount(model)` instances). Exceeding this limit panics in debug builds and
    /// drops excess instances in release builds.
    instance_capacity: u32 = 1024,
    /// Maximum expanded skinned 3D mesh instances emitted per frame (each `pushSkinnedModel`
    /// expands into `skinnedModelPrimitiveCount(model)` instances). Exceeding this limit panics in
    /// debug builds and drops excess instances in release builds.
    skinned_instance_capacity: u32 = 256,
    /// Maximum animated joint matrices pushed per frame via `CommandBuffer3D.pushSkinPose` (stored
    /// after the shared `skin_joint_count_max` identity block at offset `0` in GPU `joint_buffer`).
    joint_matrix_capacity: u32 = 4096,
    /// Static GPU joint-matrix capacity reserved at the tail of `joint_buffer` for loaded skinned
    /// GLB rest-pose palettes (`global * inverseBind`), so `.bind_pose` and release fallbacks
    /// render GLB models in the same space as their rest-pose culling bounds.
    rest_joint_matrix_capacity: u32 = 2048,
    /// Maximum per-frame skin poses pushed via `CommandBuffer3D.pushSkinPose` (including slot 0
    /// `.bind_pose`). Exceeding this limit panics in debug builds and falls back to `.bind_pose`
    /// in release builds.
    skin_pose_capacity: u32 = 256,
    /// Maximum visible unshadowed point lights rendered per frame (at most 256). Excess lights are
    /// ranked by `priority`, then distance to `Environment3D.point_light_focus`; the last drop.
    unshadowed_point_light_capacity: u32 = 128,
    /// Maximum visible point lights that cast shadows per frame (at most 96), not counting the
    /// character light. The lights closest to `Environment3D.point_light_focus` win; the rest
    /// render unshadowed. More lights hardly cost more: see `PointLight3D.cast_shadows`.
    shadowed_point_light_capacity: u32 = 96,
};

pub const DrawCommand3D = union(enum) {
    mesh: struct {
        mesh: MeshHandle,
        transform: Transform,
        /// For a layered material, the base, which decides about shadows.
        material_index: u32,
        shading: Shading = .ordinary,
        is_hidden_from_camera: bool = false,
    },
    model: struct {
        model: ModelHandle,
        transform: Transform,
        ground_contact_index: ?u32 = null,
        is_hidden_from_camera: bool = false,
    },

    /// How a static mesh is drawn. Every kind has a pipeline of its own.
    pub const Shading = union(enum) {
        ordinary,
        /// Slot of the layered material.
        layered: u32,
        /// Slot of the ground contact.
        grounded: u32,
    };
};

pub const SkinnedDrawCommand3D = union(enum) {
    mesh: struct {
        mesh: SkinnedMeshHandle,
        transform: Transform,
        material_index: u32,
        skin_slot: u32,
    },
    model: struct {
        model: SkinnedModelHandle,
        transform: Transform,
        skin_slot: u32,
    },
};

/// Backend-agnostic per-frame 3D command recorder borrowed from a renderer until `endDrawing3D`.
/// Call `beginOverlay2D` to switch to the 2D UI overlay pipeline using `Renderer.CommandBuffer`.
pub const CommandBuffer3D = struct {
    draws: []DrawCommand3D = &.{},
    draw_count: u32 = 0,
    skinned_draws: []SkinnedDrawCommand3D = &.{},
    skinned_draw_count: u32 = 0,
    materials: []Material = &.{},
    material_count: u32 = 0,
    material_generation: u32 = 0,
    dropped_material_count: u32 = 0,
    layered_materials: []LayeredMaterial = &.{},
    layered_material_count: u32 = 0,
    dropped_layered_material_count: u32 = 0,
    /// Slot 0 stands for `.none` and is never drawn with.
    ground_contacts: []GroundContact = &.{},
    ground_contact_count: u32 = 0,
    dropped_ground_contact_count: u32 = 0,
    instance_capacity: u32 = 0,
    instance_count: u32 = 0,
    dropped_instance_count: u32 = 0,
    skinned_instance_capacity: u32 = 0,
    skinned_instance_count: u32 = 0,
    dropped_skinned_instance_count: u32 = 0,
    model_primitive_counts: []const u32 = &.{},
    skinned_model_primitive_counts: []const u32 = &.{},
    joint_matrices: []Mat4 = &.{},
    joint_matrix_count: u32 = 0,
    skin_poses: []SkinPoseSpan = &.{},
    skin_pose_count: u32 = 0,
    skin_generation: u32 = 0,
    dropped_skin_pose_count: u32 = 0,
    unshadowed_point_lights: []PointLightEntry = &.{},
    unshadowed_point_light_count: u32 = 0,
    shadowed_point_lights: []PointLightEntry = &.{},
    shadowed_point_light_count: u32 = 0,
    downgraded_point_light_count: u32 = 0,
    dropped_point_light_count: u32 = 0,
    character_light: ?CharacterLight3D = null,
    clear_color: Color = .black,
    view: View3D = undefined,
    view_frustum: Frustum = undefined,
    /// Resolved `Environment3D.point_light_focus`; must be set before lights are pushed.
    point_light_focus: Vec3 = undefined,
    debug_view: DebugView = .lit,
    debug_hiz_mip: u32 = 0,
    width: u16 = 0,
    height: u16 = 0,
    overlay_2d: ?*CommandBuffer = null,
    overlay_2d_active: bool = false,

    pub fn reset(
        self: *CommandBuffer3D,
        width: u16,
        height: u16,
        clear_color: Color,
        view: View3D,
        model_primitive_counts: []const u32,
        skinned_model_primitive_counts: []const u32,
        overlay_2d: *CommandBuffer,
    ) void {
        assert(width > 0);
        assert(height > 0);
        assert(self.draws.len > 0);
        assert(self.draws.len <= std.math.maxInt(u32));
        assert(self.skinned_draws.len > 0);
        assert(self.skinned_draws.len <= std.math.maxInt(u32));
        assert(self.materials.len >= 2);
        assert(self.materials.len <= std.math.maxInt(u32));
        assert(self.layered_materials.len >= 2);
        assert(self.layered_materials.len <= std.math.maxInt(u32));
        assert(self.ground_contacts.len >= 2);
        assert(self.ground_contacts.len <= std.math.maxInt(u32));
        assert(self.joint_matrices.len > 0);
        assert(self.joint_matrices.len <= std.math.maxInt(u32) - skin_joint_count_max);
        assert(self.skin_poses.len >= 2);
        assert(self.skin_poses.len <= std.math.maxInt(u32));
        assertColorFinite(clear_color);
        assertMat4Finite(view.view_matrix);
        assertMat4Finite(view.projection_matrix);
        assertMat4Finite(view.view_projection);
        assertVec3Finite(view.camera_position);
        assert(std.math.isFinite(view.clip_near));
        assert(std.math.isFinite(view.clip_far));
        if (view.projection == .perspective) {
            assert(view.clip_near > 0.0);
        }
        assert(view.clip_far > view.clip_near);
        self.draw_count = 0;
        self.skinned_draw_count = 0;
        self.materials[0] = .{};
        self.material_count = 1;
        // Generation 0 is reserved for `.default`, so wrap `maxInt(u32) -> 1`.
        self.material_generation +%= 1;
        if (self.material_generation == 0) self.material_generation = 1;
        self.dropped_material_count = 0;
        self.layered_materials[0] = .{};
        self.layered_material_count = 1;
        self.dropped_layered_material_count = 0;
        self.ground_contacts[0] = .{ .ground = .default };
        self.ground_contact_count = 1;
        self.dropped_ground_contact_count = 0;
        self.instance_capacity = @intCast(self.draws.len);
        self.instance_count = 0;
        self.dropped_instance_count = 0;
        self.skinned_instance_capacity = @intCast(self.skinned_draws.len);
        self.skinned_instance_count = 0;
        self.dropped_skinned_instance_count = 0;
        self.model_primitive_counts = model_primitive_counts;
        self.skinned_model_primitive_counts = skinned_model_primitive_counts;
        self.joint_matrix_count = 0;
        self.skin_poses[0] = .{
            .first_matrix = 0,
            .joint_count = @intCast(skin_joint_count_max),
        };
        self.skin_pose_count = 1;
        // Generation 0 is reserved for `.bind_pose`, so wrap `maxInt(u32) -> 1`.
        self.skin_generation +%= 1;
        if (self.skin_generation == 0) self.skin_generation = 1;
        self.dropped_skin_pose_count = 0;
        self.unshadowed_point_light_count = 0;
        self.shadowed_point_light_count = 0;
        self.downgraded_point_light_count = 0;
        self.dropped_point_light_count = 0;
        self.character_light = null;
        self.clear_color = clear_color;
        self.view = view;
        self.view_frustum = Frustum.fromViewProjection(view.view_projection, true);
        self.point_light_focus = view.camera_position;
        self.debug_view = .lit;
        self.debug_hiz_mip = 0;
        self.width = width;
        self.height = height;
        self.overlay_2d = overlay_2d;
        self.overlay_2d_active = false;
    }

    pub fn remainingInstanceCapacity(self: *const CommandBuffer3D) u32 {
        assert(self.instance_count <= self.instance_capacity);
        return self.instance_capacity - self.instance_count;
    }

    pub fn remainingSkinnedInstanceCapacity(self: *const CommandBuffer3D) u32 {
        assert(self.skinned_instance_count <= self.skinned_instance_capacity);
        return self.skinned_instance_capacity - self.skinned_instance_count;
    }

    /// Registers a per-frame material and returns its handle for subsequent mesh calls.
    pub fn pushMaterial(self: *CommandBuffer3D, material: Material) MaterialHandle {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.material_count >= 1);
        assert(self.material_count <= self.materials.len);
        assert(self.material_generation > 0);
        assertMaterialValid(material);

        if (self.material_count >= self.materials.len) {
            if (builtin.mode == .debug) @panic("3D material capacity exceeded");
            self.dropped_material_count +|= 1;
            return .default;
        }

        const slot_index = self.material_count;
        self.materials[@as(usize, slot_index)] = material;
        self.material_count += 1;
        return MaterialHandle.pack(slot_index, self.material_generation);
    }

    /// Registers a per-frame layered material, made of materials pushed this frame, and returns its
    /// handle for `pushMeshLayered`.
    pub fn pushLayeredMaterial(
        self: *CommandBuffer3D,
        layered_material: LayeredMaterial,
    ) LayeredMaterialHandle {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.layered_material_count >= 1);
        assert(self.layered_material_count <= self.layered_materials.len);
        assert(self.material_generation > 0);
        assertLayeredMaterialValid(layered_material);

        if (self.layered_material_count >= self.layered_materials.len) {
            if (builtin.mode == .debug) @panic("3D layered material capacity exceeded");
            self.dropped_layered_material_count +|= 1;
            return .default;
        }

        // The renderer reads slots straight from the stored handles, so stale ones end here.
        var stored = layered_material;
        stored.base.material = self.resolveMaterialHandle(layered_material.base.material);
        for (&stored.layers) |*slot| {
            if (slot.*) |*layer| layer.material = self.resolveMaterialHandle(layer.material);
        }
        switch (stored.mask_alpha) {
            .unused, .wetness => {},
            .layer => |*layer| layer.material = self.resolveMaterialHandle(layer.material),
        }

        const slot_index = self.layered_material_count;
        self.layered_materials[@as(usize, slot_index)] = stored;
        self.layered_material_count += 1;
        return LayeredMaterialHandle.pack(slot_index, self.material_generation);
    }

    /// Registers a per-frame contact with ground pushed this frame, and returns its handle for
    /// `pushMeshGrounded` and `pushModelGrounded`. Without a layered material to fade into, such as
    /// after `pushLayeredMaterial` ran out of space, that is `.none`.
    pub fn pushGroundContact(self: *CommandBuffer3D, contact: GroundContact) GroundContactHandle {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.ground_contact_count >= 1);
        assert(self.ground_contact_count <= self.ground_contacts.len);
        assert(self.material_generation > 0);
        assertGroundContactValid(contact);

        // The renderer reads slots straight from the stored handles, so stale ones end here.
        if (self.resolveLayeredMaterialIndex(contact.ground) == 0) return .none;

        if (self.ground_contact_count >= self.ground_contacts.len) {
            if (builtin.mode == .debug) @panic("3D ground contact capacity exceeded");
            self.dropped_ground_contact_count +|= 1;
            return .none;
        }

        const slot_index = self.ground_contact_count;
        self.ground_contacts[@as(usize, slot_index)] = contact;
        self.ground_contact_count += 1;
        return GroundContactHandle.pack(slot_index, self.material_generation);
    }

    /// Uploads a per-frame posed joint palette and returns its handle for subsequent
    /// `pushSkinnedMesh` and `pushSkinnedModel` calls.
    pub fn pushSkinPose(self: *CommandBuffer3D, matrices: []const Mat4) SkinHandle {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.skin_pose_count >= 1);
        assert(self.skin_pose_count <= self.skin_poses.len);
        assert(self.skin_generation > 0);
        assert(matrices.len > 0);
        assert(matrices.len <= skin_joint_count_max);
        for (matrices) |matrix| assertMat4Finite(matrix);

        const joint_count: u32 = @intCast(matrices.len);
        const remaining_matrices: u32 =
            @as(u32, @intCast(self.joint_matrices.len)) - self.joint_matrix_count;
        if (self.skin_pose_count >= self.skin_poses.len or joint_count > remaining_matrices) {
            if (builtin.mode == .debug) @panic("3D skin pose capacity exceeded");
            self.dropped_skin_pose_count +|= 1;
            return .bind_pose;
        }

        const local_offset = self.joint_matrix_count;
        @memcpy(
            self.joint_matrices[@as(usize, local_offset)..][0..matrices.len],
            matrices,
        );
        self.joint_matrix_count += joint_count;

        const slot_index = self.skin_pose_count;
        self.skin_poses[@as(usize, slot_index)] = .{
            .first_matrix = skin_joint_count_max + local_offset,
            .joint_count = @intCast(joint_count),
        };
        self.skin_pose_count += 1;
        return SkinHandle.pack(slot_index, self.skin_generation);
    }

    /// Submits an analytical point light for the current frame. Off-screen and black lights are
    /// culled immediately. When a budget is full, lights compete by `(priority, distance to
    /// point_light_focus)`: a shadowed light that loses renders unshadowed, an unshadowed one
    /// that loses is dropped.
    pub fn pushPointLight(self: *CommandBuffer3D, light: PointLight3D) void {
        assert(self.width > 0);
        assert(self.height > 0);
        assertPointLightValid(light);

        const color_max = @max(light.color.x, light.color.y, light.color.z);
        if (light.intensity == 0.0 or color_max == 0.0) return;
        if (!self.view_frustum.intersectsSphere(light.position, light.radius)) return;

        const to_focus = light.position.sub(self.point_light_focus);
        var unshadowed: PointLightEntry = .{
            .light = light,
            .focus_distance_sq = to_focus.dot(to_focus),
        };

        if (light.cast_shadows) {
            unshadowed = insertPointLight(
                self.shadowed_point_lights,
                &self.shadowed_point_light_count,
                unshadowed,
            ) orelse return;
            unshadowed.light.cast_shadows = false;
            self.downgraded_point_light_count +|= 1;
        }
        if (insertPointLight(
            self.unshadowed_point_lights,
            &self.unshadowed_point_light_count,
            unshadowed,
        ) != null) {
            self.dropped_point_light_count +|= 1;
        }
    }

    /// Submits the player's light radius for the current frame, at most once per frame.
    pub fn pushCharacterLight(self: *CommandBuffer3D, light: CharacterLight3D) void {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.character_light == null);
        assertCharacterLightValid(light);

        const color_max = @max(light.color.x, light.color.y, light.color.z);
        if (light.intensity == 0.0 or color_max == 0.0) return;
        if (!self.view_frustum.intersectsSphere(light.position, light.radius)) return;
        self.character_light = light;
    }

    pub fn pushMesh(
        self: *CommandBuffer3D,
        mesh: MeshHandle,
        transform: Transform,
        material: MaterialHandle,
    ) void {
        assert(self.material_count >= 1);
        assert(self.material_generation > 0);
        self.appendMeshDraw(mesh, transform, .{
            .material_index = self.resolveMaterialIndex(material),
        });
    }

    /// `pushMesh` for ground made of several materials.
    pub fn pushMeshLayered(
        self: *CommandBuffer3D,
        mesh: MeshHandle,
        transform: Transform,
        layered_material: LayeredMaterialHandle,
    ) void {
        assert(self.layered_material_count >= 1);
        assert(self.material_generation > 0);
        const layered_material_index = self.resolveLayeredMaterialIndex(layered_material);
        const base = self.layered_materials[@as(usize, layered_material_index)].base;
        self.appendMeshDraw(mesh, transform, .{
            .material_index = base.material.slotIndex(),
            .shading = .{ .layered = layered_material_index },
        });
    }

    /// `pushMesh` for an object that fades into the ground it stands on.
    pub fn pushMeshGrounded(
        self: *CommandBuffer3D,
        mesh: MeshHandle,
        transform: Transform,
        material: MaterialHandle,
        contact: GroundContactHandle,
    ) void {
        assert(self.material_count >= 1);
        assert(self.material_generation > 0);
        self.appendMeshDraw(mesh, transform, .{
            .material_index = self.resolveMaterialIndex(material),
            .shading = if (self.resolveGroundContactIndex(contact)) |contact_index|
                .{ .grounded = contact_index }
            else
                .ordinary,
        });
    }

    /// Submits a mesh that blocks sunlight but that the camera does not see, such as the roof over
    /// the player. Light still enters through its openings.
    pub fn pushMeshShadowOnly(
        self: *CommandBuffer3D,
        mesh: MeshHandle,
        transform: Transform,
    ) void {
        assert(self.material_count >= 1);
        assert(self.material_generation > 0);
        const default_material_index = self.resolveMaterialIndex(.default);
        assert(self.materials[@as(usize, default_material_index)].cast_shadows);
        self.appendMeshDraw(mesh, transform, .{
            .material_index = default_material_index,
            .is_hidden_from_camera = true,
        });
    }

    const MeshDrawOptions = struct {
        material_index: u32,
        shading: DrawCommand3D.Shading = .ordinary,
        is_hidden_from_camera: bool = false,
    };

    fn appendMeshDraw(
        self: *CommandBuffer3D,
        mesh: MeshHandle,
        transform: Transform,
        options: MeshDrawOptions,
    ) void {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(options.material_index < self.material_count);
        switch (options.shading) {
            .ordinary => {},
            .layered => |index| assert(index < self.layered_material_count),
            .grounded => |index| {
                assert(index > 0);
                assert(index < self.ground_contact_count);
            },
        }
        assertTransformValid(transform);

        if (self.instance_count >= self.instance_capacity) {
            if (builtin.mode == .debug) @panic("3D instance capacity exceeded");
            self.dropped_instance_count +|= 1;
            return;
        }
        assert(self.draw_count < self.draws.len);

        self.draws[@as(usize, self.draw_count)] = .{
            .mesh = .{
                .mesh = mesh,
                .transform = transform,
                .material_index = options.material_index,
                .shading = options.shading,
                .is_hidden_from_camera = options.is_hidden_from_camera,
            },
        };
        self.draw_count += 1;
        self.instance_count += 1;
    }

    pub fn pushModel(
        self: *CommandBuffer3D,
        model: ModelHandle,
        transform: Transform,
    ) void {
        self.appendModelDraw(model, transform, .{});
    }

    /// `pushModel` for an object that fades into the ground it stands on. All its primitives share
    /// the contact.
    pub fn pushModelGrounded(
        self: *CommandBuffer3D,
        model: ModelHandle,
        transform: Transform,
        contact: GroundContactHandle,
    ) void {
        self.appendModelDraw(model, transform, .{
            .ground_contact_index = self.resolveGroundContactIndex(contact),
        });
    }

    /// `pushMeshShadowOnly` for the primitives of a model whose materials cast shadows.
    pub fn pushModelShadowOnly(
        self: *CommandBuffer3D,
        model: ModelHandle,
        transform: Transform,
    ) void {
        self.appendModelDraw(model, transform, .{ .is_hidden_from_camera = true });
    }

    const ModelDrawOptions = struct {
        ground_contact_index: ?u32 = null,
        is_hidden_from_camera: bool = false,
    };

    fn appendModelDraw(
        self: *CommandBuffer3D,
        model: ModelHandle,
        transform: Transform,
        options: ModelDrawOptions,
    ) void {
        assert(self.width > 0);
        assert(self.height > 0);
        if (options.ground_contact_index) |index| {
            assert(index > 0);
            assert(index < self.ground_contact_count);
        }
        assertTransformValid(transform);
        const model_index: u32 = @backingInt(model);
        assert(model_index < self.model_primitive_counts.len);
        const primitive_count = self.model_primitive_counts[@as(usize, model_index)];
        assert(primitive_count > 0);
        if (primitive_count > self.instance_capacity - self.instance_count) {
            if (builtin.mode == .debug) @panic("3D instance capacity exceeded");
            self.dropped_instance_count +|= primitive_count;
            return;
        }
        assert(self.draw_count < self.draws.len);

        self.draws[@as(usize, self.draw_count)] = .{
            .model = .{
                .model = model,
                .transform = transform,
                .ground_contact_index = options.ground_contact_index,
                .is_hidden_from_camera = options.is_hidden_from_camera,
            },
        };
        self.draw_count += 1;
        self.instance_count += primitive_count;
    }

    pub fn pushSkinnedMesh(
        self: *CommandBuffer3D,
        mesh: SkinnedMeshHandle,
        transform: Transform,
        material: MaterialHandle,
        skin: SkinHandle,
    ) void {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.material_count >= 1);
        assert(self.material_generation > 0);
        assert(self.skin_pose_count >= 1);
        assert(self.skin_generation > 0);
        assertTransformValid(transform);

        const material_index = self.resolveMaterialIndex(material);
        const skin_slot = self.resolveSkinSlot(skin);
        assert(material_index < self.material_count);
        assert(skin_slot < self.skin_pose_count);

        if (self.skinned_instance_count >= self.skinned_instance_capacity) {
            if (builtin.mode == .debug) @panic("3D skinned instance capacity exceeded");
            self.dropped_skinned_instance_count +|= 1;
            return;
        }
        assert(self.skinned_draw_count < self.skinned_draws.len);

        self.skinned_draws[@as(usize, self.skinned_draw_count)] = .{
            .mesh = .{
                .mesh = mesh,
                .transform = transform,
                .material_index = material_index,
                .skin_slot = skin_slot,
            },
        };
        self.skinned_draw_count += 1;
        self.skinned_instance_count += 1;
    }

    pub fn pushSkinnedModel(
        self: *CommandBuffer3D,
        model: SkinnedModelHandle,
        transform: Transform,
        skin: SkinHandle,
    ) void {
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.skin_pose_count >= 1);
        assert(self.skin_generation > 0);
        assertTransformValid(transform);

        const skin_slot = self.resolveSkinSlot(skin);
        assert(skin_slot < self.skin_pose_count);

        const model_index: u32 = @backingInt(model);
        assert(model_index < self.skinned_model_primitive_counts.len);
        const primitive_count = self.skinned_model_primitive_counts[@as(usize, model_index)];
        assert(primitive_count > 0);
        if (primitive_count > self.skinned_instance_capacity - self.skinned_instance_count) {
            if (builtin.mode == .debug) @panic("3D skinned instance capacity exceeded");
            self.dropped_skinned_instance_count +|= primitive_count;
            return;
        }
        assert(self.skinned_draw_count < self.skinned_draws.len);

        self.skinned_draws[@as(usize, self.skinned_draw_count)] = .{
            .model = .{
                .model = model,
                .transform = transform,
                .skin_slot = skin_slot,
            },
        };
        self.skinned_draw_count += 1;
        self.skinned_instance_count += primitive_count;
    }

    fn resolveMaterialIndex(self: *const CommandBuffer3D, material: MaterialHandle) u32 {
        if (material == .default) return 0;
        const slot_index = resolveFrameHandleSlot(
            material.slotIndex(),
            material.frameGeneration(),
            self.material_count,
            self.material_generation,
        );
        if (slot_index == 0 and builtin.mode == .debug) @panic("Stale or invalid MaterialHandle");
        return slot_index;
    }

    fn resolveMaterialHandle(
        self: *const CommandBuffer3D,
        material: MaterialHandle,
    ) MaterialHandle {
        return if (self.resolveMaterialIndex(material) == 0) .default else material;
    }

    fn resolveLayeredMaterialIndex(
        self: *const CommandBuffer3D,
        layered_material: LayeredMaterialHandle,
    ) u32 {
        if (layered_material == .default) return 0;
        const slot_index = resolveFrameHandleSlot(
            layered_material.slotIndex(),
            layered_material.frameGeneration(),
            self.layered_material_count,
            self.material_generation,
        );
        if (slot_index == 0 and builtin.mode == .debug) {
            @panic("Stale or invalid LayeredMaterialHandle");
        }
        return slot_index;
    }

    /// `null` for `.none`, and for a stale contact in release builds: the object is then drawn
    /// without the fade.
    fn resolveGroundContactIndex(
        self: *const CommandBuffer3D,
        contact: GroundContactHandle,
    ) ?u32 {
        if (contact == .none) return null;
        const slot_index = resolveFrameHandleSlot(
            contact.slotIndex(),
            contact.frameGeneration(),
            self.ground_contact_count,
            self.material_generation,
        );
        if (slot_index != 0) return slot_index;
        if (builtin.mode == .debug) @panic("Stale or invalid GroundContactHandle");
        return null;
    }

    fn resolveSkinSlot(self: *const CommandBuffer3D, skin: SkinHandle) u32 {
        if (skin == .bind_pose) return 0;
        const slot_index = resolveFrameHandleSlot(
            skin.slotIndex(),
            skin.frameGeneration(),
            self.skin_pose_count,
            self.skin_generation,
        );
        if (slot_index == 0 and builtin.mode == .debug) @panic("Stale or invalid SkinHandle");
        return slot_index;
    }

    /// Switches into the 2D UI overlay pass rendered on top of the 3D scene and returns the
    /// existing 2D `CommandBuffer` so 2D UI helpers work unchanged.
    pub fn beginOverlay2D(self: *CommandBuffer3D, view: View) *CommandBuffer {
        assert(self.width > 0);
        assert(self.height > 0);
        const overlay = self.overlay_2d orelse
            @panic("CommandBuffer3D has no attached 2D overlay buffer");

        if (!self.overlay_2d_active) {
            overlay.reset(self.width, self.height, self.clear_color, view);
            self.overlay_2d_active = true;
        } else {
            overlay.pushView(view);
        }
        return overlay;
    }

    pub fn hasOverlay2DDraws(self: *const CommandBuffer3D) bool {
        if (!self.overlay_2d_active) return false;
        const overlay = self.overlay_2d orelse return false;
        for (overlay.commands.items) |command| {
            switch (command) {
                .set_view => {},
                .clear_screen, .draw_rectangle, .draw_text => return true,
            }
        }
        return false;
    }

    pub fn drawSlice(self: *const CommandBuffer3D) []const DrawCommand3D {
        assert(self.draw_count <= self.draws.len);
        return self.draws[0..@as(usize, self.draw_count)];
    }

    pub fn skinnedDrawSlice(self: *const CommandBuffer3D) []const SkinnedDrawCommand3D {
        assert(self.skinned_draw_count <= self.skinned_draws.len);
        return self.skinned_draws[0..@as(usize, self.skinned_draw_count)];
    }

    pub fn materialSlice(self: *const CommandBuffer3D) []const Material {
        assert(self.material_count >= 1);
        assert(self.material_count <= self.materials.len);
        return self.materials[0..@as(usize, self.material_count)];
    }

    pub fn layeredMaterialSlice(self: *const CommandBuffer3D) []const LayeredMaterial {
        assert(self.layered_material_count >= 1);
        assert(self.layered_material_count <= self.layered_materials.len);
        return self.layered_materials[0..@as(usize, self.layered_material_count)];
    }

    pub fn groundContactSlice(self: *const CommandBuffer3D) []const GroundContact {
        assert(self.ground_contact_count >= 1);
        assert(self.ground_contact_count <= self.ground_contacts.len);
        return self.ground_contacts[0..@as(usize, self.ground_contact_count)];
    }

    pub fn skinPoseSlice(self: *const CommandBuffer3D) []const SkinPoseSpan {
        assert(self.skin_pose_count >= 1);
        assert(self.skin_pose_count <= self.skin_poses.len);
        return self.skin_poses[0..@as(usize, self.skin_pose_count)];
    }

    pub fn jointMatrixSlice(self: *const CommandBuffer3D) []const Mat4 {
        assert(self.joint_matrix_count <= self.joint_matrices.len);
        return self.joint_matrices[0..@as(usize, self.joint_matrix_count)];
    }

    pub fn unshadowedPointLightSlice(self: *const CommandBuffer3D) []const PointLightEntry {
        assert(self.unshadowed_point_light_count <= self.unshadowed_point_lights.len);
        return self.unshadowed_point_lights[0..@as(usize, self.unshadowed_point_light_count)];
    }

    pub fn shadowedPointLightSlice(self: *const CommandBuffer3D) []const PointLightEntry {
        assert(self.shadowed_point_light_count <= self.shadowed_point_lights.len);
        return self.shadowed_point_lights[0..@as(usize, self.shadowed_point_light_count)];
    }
};

fn pointLightOutranks(candidate: PointLightEntry, existing: PointLightEntry) bool {
    if (candidate.light.priority != existing.light.priority) {
        return candidate.light.priority > existing.light.priority;
    }
    return candidate.focus_distance_sq < existing.focus_distance_sq;
}

/// Adds `entry` to `pool` and returns the light that did not fit, if any: `null` while the pool
/// has room, otherwise the lowest-ranked of `entry` and the current lights. Ties keep the light
/// already in the pool.
fn insertPointLight(
    pool: []PointLightEntry,
    count: *u32,
    entry: PointLightEntry,
) ?PointLightEntry {
    assert(count.* <= pool.len);
    if (pool.len == 0) return entry;
    if (count.* < pool.len) {
        pool[@as(usize, count.*)] = entry;
        count.* += 1;
        return null;
    }

    var weakest = &pool[0];
    for (pool[1..]) |*candidate| {
        if (pointLightOutranks(weakest.*, candidate.*)) weakest = candidate;
    }
    if (!pointLightOutranks(entry, weakest.*)) return entry;

    const evicted = weakest.*;
    weakest.* = entry;
    return evicted;
}

fn assertPointLightValid(light: PointLight3D) void {
    assertVec3Finite(light.position);
    assertVec3Finite(light.color);
    assert(light.color.x >= 0.0);
    assert(light.color.y >= 0.0);
    assert(light.color.z >= 0.0);
    assertFiniteNonNegative(light.intensity);
    assertFinitePositive(light.radius);
    assertFiniteNonNegative(light.source_radius_meters);
    assertFiniteNonNegative(light.highlight_radius_meters);
    if (light.character_shadow_distance_meters) |distance| assertFiniteNonNegative(distance);
    if (light.room) |room| {
        assert(std.math.isFinite(room.min_x));
        assert(std.math.isFinite(room.min_z));
        assert(std.math.isFinite(room.max_x));
        assert(std.math.isFinite(room.max_z));
        assert(room.min_x < room.max_x);
        assert(room.min_z < room.max_z);
    }
}

fn assertCharacterLightValid(light: CharacterLight3D) void {
    assertVec3Finite(light.position);
    assertVec3Finite(light.color);
    assert(light.color.x >= 0.0);
    assert(light.color.y >= 0.0);
    assert(light.color.z >= 0.0);
    assertFiniteNonNegative(light.intensity);
    assertFinitePositive(light.radius);
    assertFiniteNonNegative(light.source_radius_meters);
    assertFiniteNonNegative(light.highlight_radius_meters);
    if (light.character_shadows) |shadows| {
        assertVec3Finite(shadows.origin);
        assertVec3Finite(shadows.ground_center);
        assert(shadows.origin.y - shadows.ground_center.y >=
            CharacterLight3D.CharacterShadows.height_meters_min);
        assertFinitePositive(shadows.range_meters);
        assertFiniteNonNegative(shadows.source_radius_meters);
    }
}

/// Returns slot 0, the fallback, for a handle from another frame or out of range. Callers must not
/// `assert` first that the handle is valid: fast and small builds take an `assert` as a promise,
/// and drop the check in here.
fn resolveFrameHandleSlot(
    slot_index: u32,
    handle_generation: u32,
    active_count: u32,
    active_generation: u32,
) u32 {
    assert(active_count >= 1);
    assert(active_generation > 0);
    if (handle_generation != active_generation or slot_index >= active_count) return 0;
    return slot_index;
}

fn assertMaterialValid(material: Material) void {
    for (material.base_color) |channel| assert(std.math.isFinite(channel));
    for (material.emissive_factor) |channel| assertFiniteNonNegative(channel);
    assert(std.math.isFinite(material.roughness));
    assert(std.math.isFinite(material.metallic));
    assert(std.math.isFinite(material.normal_scale));
    assert(material.occlusion_strength >= 0.0);
    assert(material.occlusion_strength <= 1.0);
    assert(material.brightness_variation >= 0.0);
    assert(material.brightness_variation < 1.0);
    assertFinitePositive(material.brightness_variation_repeats);
    assertFiniteNonNegative(material.height_meters);
}

fn assertLayeredMaterialValid(layered_material: LayeredMaterial) void {
    assertMaterialLayerValid(layered_material.base);
    for (layered_material.layers) |slot| {
        const layer = slot orelse continue;
        assertMaterialLayerValid(layer);
        assert(layered_material.mask != null);
    }
    switch (layered_material.mask_alpha) {
        .unused => {},
        .wetness => |wetness| {
            assertFinitePositive(wetness.water_depth_meters);
            assertFiniteNonNegative(wetness.water_murkiness_per_meter);
            assert(layered_material.mask != null);
        },
        .layer => |layer| {
            assertMaterialLayerValid(layer);
            assert(layered_material.mask != null);
        },
    }

    const mask = layered_material.mask orelse return;
    assert(std.math.isFinite(mask.bounds.min_x));
    assert(std.math.isFinite(mask.bounds.min_z));
    assertFinitePositive(mask.bounds.max_x - mask.bounds.min_x);
    assertFinitePositive(mask.bounds.max_z - mask.bounds.min_z);
}

fn assertMaterialLayerValid(layer: MaterialLayer) void {
    assertFinitePositive(layer.meters_per_repeat);
    assertFiniteNonNegative(layer.height_meters);
    assert(layer.surface_wetness >= 0.0);
    assert(layer.surface_wetness <= 1.0);
}

fn assertGroundContactValid(contact: GroundContact) void {
    assertVec3Finite(contact.floor_position);
    assertVec3Finite(contact.floor_normal);
    assert(@abs(contact.floor_normal.length() - 1.0) < 1e-3);
    // The ground's textures are projected from above, so a wall or a ceiling cannot be ground.
    assert(contact.floor_normal.y > 0.0);
    assertFiniteNonNegative(contact.fade_meters);
    assert(contact.surface_wetness >= 0.0);
    assert(contact.surface_wetness <= 1.0);
}

fn assertFinitePositive(value: f32) void {
    assert(std.math.isFinite(value));
    assert(value > 0.0);
}

fn assertFiniteNonNegative(value: f32) void {
    assert(std.math.isFinite(value));
    assert(value >= 0.0);
}

fn assertColorFinite(color: Color) void {
    assert(std.math.isFinite(color.r));
    assert(std.math.isFinite(color.g));
    assert(std.math.isFinite(color.b));
    assert(std.math.isFinite(color.a));
}

fn assertVec3Finite(vector: Vec3) void {
    assert(std.math.isFinite(vector.x));
    assert(std.math.isFinite(vector.y));
    assert(std.math.isFinite(vector.z));
}

fn assertMat4Finite(matrix: Mat4) void {
    for (matrix.columns) |column| {
        for (column) |entry| {
            assert(std.math.isFinite(entry));
        }
    }
}

fn assertTransformValid(transform: Transform) void {
    assertVec3Finite(transform.position);
    assertVec3Finite(transform.scale);
    assert(transform.scale.x > 0.0);
    assert(transform.scale.y > 0.0);
    assert(transform.scale.z > 0.0);
    assert(std.math.isFinite(transform.rotation.x));
    assert(std.math.isFinite(transform.rotation.y));
    assert(std.math.isFinite(transform.rotation.z));
    assert(std.math.isFinite(transform.rotation.w));
}

comptime {
    assert(@sizeOf(Vertex3D) == 48);
    assert(@offsetOf(Vertex3D, "position") == 0);
    assert(@offsetOf(Vertex3D, "normal") == 12);
    assert(@offsetOf(Vertex3D, "uv") == 24);
    assert(@offsetOf(Vertex3D, "tangent") == 32);
    assert(@sizeOf(Vertex3D) % @alignOf(u32) == 0);
    assert(@sizeOf(SkinnedVertex3D) == 64);
    assert(@offsetOf(SkinnedVertex3D, "position") == 0);
    assert(@offsetOf(SkinnedVertex3D, "normal") == 12);
    assert(@offsetOf(SkinnedVertex3D, "uv") == 24);
    assert(@offsetOf(SkinnedVertex3D, "tangent") == 32);
    assert(@offsetOf(SkinnedVertex3D, "joints") == 48);
    assert(@offsetOf(SkinnedVertex3D, "weights") == 56);
    assert(@sizeOf(SkinnedVertex3D) % @alignOf(u32) == 0);
}

/// Comptime contract check verifying that a renderer backend exposes the exact shared public API
/// surface (excluding backend-specific `init` and `deinit`). Error-returning methods must return
/// an error union with the exact expected payload type, while backend error sets may differ.
pub fn assertBackendApi(comptime Backend: type) void {
    assertMethod(Backend, "drawableSize", .const_self, &.{}, Platform.PixelSize, false);
    assertMethod(
        Backend,
        "textureSizePremultipliedSRGB",
        .const_self,
        &.{TexturePremultipliedSRGB},
        ?TextureSize,
        false,
    );
    assertMethod(Backend, "textureSizeSRGB", .const_self, &.{TextureSRGB}, ?TextureSize, false);
    assertMethod(Backend, "textureSizeLinear", .const_self, &.{TextureLinear}, ?TextureSize, false);
    assertMethod(Backend, "lastFrameStats", .const_self, &.{}, DrawStats, false);
    assertMethod(Backend, "lastFrameStats3D", .const_self, &.{}, DrawStats3D, false);
    assertMethod(Backend, "gpuTimingMode", .const_self, &.{}, GPUTimingMode, false);
    assertMethod(Backend, "setGPUTimingMode", .mut_self, &.{GPUTimingMode}, void, false);
    assertMethod(
        Backend,
        "createTexturePremultipliedSRGB",
        .mut_self,
        &.{ std.mem.Allocator, Bitmap },
        TexturePremultipliedSRGB,
        true,
    );
    assertMethod(
        Backend,
        "loadTexturePremultipliedSRGB",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, std.mem.Allocator, []const u8 },
        TexturePremultipliedSRGB,
        false,
    );
    assertMethod(
        Backend,
        "createTextureSRGB",
        .mut_self,
        &.{ u32, u32, []const u8, []const u8, TextureUploadOptions },
        TextureSRGB,
        true,
    );
    assertMethod(
        Backend,
        "createTextureLinear",
        .mut_self,
        &.{ u32, u32, []const u8, []const u8, TextureUploadOptions },
        TextureLinear,
        true,
    );
    assertMethod(
        Backend,
        "loadTextureSRGB",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, std.mem.Allocator, []const u8, TextureUploadOptions },
        TextureSRGB,
        false,
    );
    assertMethod(
        Backend,
        "loadTextureLinear",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, std.mem.Allocator, []const u8, TextureUploadOptions },
        TextureLinear,
        false,
    );
    assertMethod(
        Backend,
        "replaceTexturePremultipliedSRGB",
        .mut_self,
        &.{ std.mem.Allocator, TexturePremultipliedSRGB, Bitmap },
        void,
        true,
    );
    assertMethod(
        Backend,
        "reloadTexturePremultipliedSRGB",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, std.mem.Allocator, TexturePremultipliedSRGB, []const u8 },
        void,
        true,
    );
    assertMethod(
        Backend,
        "replaceTextureSRGB",
        .mut_self,
        &.{ TextureSRGB, u32, u32, []const u8, []const u8, TextureUploadOptions },
        void,
        true,
    );
    assertMethod(
        Backend,
        "replaceTextureLinear",
        .mut_self,
        &.{ TextureLinear, u32, u32, []const u8, []const u8, TextureUploadOptions },
        void,
        true,
    );
    assertMethod(
        Backend,
        "reloadTextureSRGB",
        .mut_self,
        &.{
            std.Io,
            std.mem.Allocator,
            std.mem.Allocator,
            TextureSRGB,
            []const u8,
            TextureUploadOptions,
        },
        void,
        true,
    );
    assertMethod(
        Backend,
        "reloadTextureLinear",
        .mut_self,
        &.{
            std.Io,
            std.mem.Allocator,
            std.mem.Allocator,
            TextureLinear,
            []const u8,
            TextureUploadOptions,
        },
        void,
        true,
    );
    assertMethod(
        Backend,
        "createMesh",
        .mut_self,
        &.{ []const Vertex3D, []const u32 },
        MeshHandle,
        true,
    );
    assertMethod(
        Backend,
        "createSkinnedMesh",
        .mut_self,
        &.{ []const SkinnedVertex3D, []const u32, u32 },
        SkinnedMeshHandle,
        true,
    );
    assertMethod(
        Backend,
        "loadGLBDocument",
        .mut_self,
        &.{ std.mem.Allocator, *const glb.Document, []const u8, GLBLoadOptions },
        ModelHandle,
        true,
    );
    assertMethod(
        Backend,
        "loadGLB",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, []const u8, GLBLoadOptions },
        ModelHandle,
        true,
    );
    assertMethod(
        Backend,
        "loadSkinnedGLBDocument",
        .mut_self,
        &.{ std.mem.Allocator, *const glb.Document, []const u8, SkinnedGLBLoadOptions },
        SkinnedModelHandle,
        true,
    );
    assertMethod(
        Backend,
        "loadSkinnedGLB",
        .mut_self,
        &.{ std.Io, std.mem.Allocator, []const u8, SkinnedGLBLoadOptions },
        SkinnedModelHandle,
        true,
    );
    assertMethod(Backend, "modelBounds", .const_self, &.{ModelHandle}, math.AABB3, false);
    assertMethod(Backend, "modelPrimitiveCount", .const_self, &.{ModelHandle}, u32, false);
    assertMethod(
        Backend,
        "skinnedModelBounds",
        .const_self,
        &.{SkinnedModelHandle},
        math.AABB3,
        false,
    );
    assertMethod(
        Backend,
        "skinnedModelPrimitiveCount",
        .const_self,
        &.{SkinnedModelHandle},
        u32,
        false,
    );
    assertMethod(
        Backend,
        "skinnedModelJointCount",
        .const_self,
        &.{SkinnedModelHandle},
        u32,
        false,
    );
    assertMethod(Backend, "beginDrawing2D", .mut_self, &.{ Color, View }, *CommandBuffer, false);
    assertMethod(
        Backend,
        "endDrawing2D",
        .mut_self,
        &.{ std.mem.Allocator, *CommandBuffer },
        FrameReport,
        false,
    );
    assertMethod(
        Backend,
        "beginDrawing3D",
        .mut_self,
        &.{ Color, View3D, Environment3D },
        *CommandBuffer3D,
        false,
    );
    assertMethod(Backend, "endDrawing3D", .mut_self, &.{*CommandBuffer3D}, FrameReport, false);
}

const SelfAccess = enum { const_self, mut_self };

fn assertMethod(
    comptime Backend: type,
    comptime name: []const u8,
    comptime self_access: SelfAccess,
    comptime expected_params: []const type,
    comptime expected_return_payload: type,
    comptime expect_error_union: bool,
) void {
    if (!@hasDecl(Backend, name)) {
        @compileError(@typeName(Backend) ++ " is missing required renderer method: " ++ name);
    }
    const fn_info = @typeInfo(@TypeOf(@field(Backend, name))).@"fn";
    const expected_self = switch (self_access) {
        .const_self => *const Backend,
        .mut_self => *Backend,
    };
    if (fn_info.param_types.len != expected_params.len + 1) {
        @compileError(@typeName(Backend) ++ "." ++ name ++ " has wrong parameter count");
    }
    if (fn_info.param_types[0] != expected_self) {
        @compileError(@typeName(Backend) ++ "." ++ name ++ " has wrong self pointer type");
    }
    for (expected_params, 0..) |expected_param, index| {
        if (fn_info.param_types[index + 1] != expected_param) {
            @compileError(@typeName(Backend) ++ "." ++ name ++ " parameter type mismatch");
        }
    }
    const actual_return = fn_info.return_type.?;
    if (expect_error_union) {
        const union_info = @typeInfo(actual_return);
        if (union_info != .error_union or
            union_info.error_union.payload != expected_return_payload)
        {
            @compileError(@typeName(Backend) ++ "." ++ name ++ " return type mismatch");
        }
    } else if (actual_return != expected_return_payload) {
        @compileError(@typeName(Backend) ++ "." ++ name ++ " return type mismatch");
    }
}

test "measureText fits whole cells and counts spaces and explicit empty lines" {
    const Case = struct { text: []const u8, config: TextConfig, width: f32, height: f32 };
    const cases = [_]Case{
        .{ .text = "A B \nC", .config = .{ .scale = 2 }, .width = 48, .height = 48 },
        .{ .text = "ABCD", .config = .{ .width = 17.5, .mode = .wrap }, .width = 12, .height = 24 },
        .{ .text = "ABCD", .config = .{ .width = 17.5, .mode = .clip }, .width = 12, .height = 12 },
        .{ .text = "AB\n\nC\n", .config = .{ .width = 12, .mode = .wrap }, .width = 12, .height = 48 },
        .{ .text = "ABCD", .config = .{ .width = 6, .height = 35.5, .mode = .wrap }, .width = 6, .height = 24 },
        .{ .text = "A", .config = .{ .width = 5, .mode = .wrap }, .width = 0, .height = 0 },
        .{ .text = "A", .config = .{ .height = 11 }, .width = 0, .height = 0 },
        .{ .text = "A", .config = .{ .scale = 0 }, .width = 0, .height = 0 },
        .{ .text = "A", .config = .{ .scale = 65535 }, .width = 393210, .height = 786420 },
        .{ .text = "", .config = .{}, .width = 0, .height = 12 },
    };
    for (cases) |case| {
        const size = measureText(case.text, case.config);
        try std.testing.expectEqual(case.width, size.width);
        try std.testing.expectEqual(case.height, size.height);
    }
}

test "GIProbeSpacing.resolvePixels keeps auto at 8 px and honors explicit overrides" {
    try std.testing.expectEqual(@as(u32, 8), GIProbeSpacing.auto.resolvePixels());
    try std.testing.expectEqual(@as(u32, 4), GIProbeSpacing.fine_4px.resolvePixels());
    try std.testing.expectEqual(@as(u32, 8), GIProbeSpacing.medium_8px.resolvePixels());
    try std.testing.expectEqual(@as(u32, 16), GIProbeSpacing.coarse_16px.resolvePixels());
}

test "CommandBuffer3D.pushLayeredMaterial keeps its own slots and pairs with pushMeshLayered" {
    var draws: [4]DrawCommand3D = undefined;
    var skinned_draws: [1]SkinnedDrawCommand3D = undefined;
    var materials: [4]Material = undefined;
    var layered_materials: [3]LayeredMaterial = undefined;
    var ground_contacts: [3]GroundContact = undefined;
    var joint_matrices: [1]Mat4 = undefined;
    var skin_poses: [2]SkinPoseSpan = undefined;
    var overlay: CommandBuffer = .{
        .commands = try std.ArrayList(Command).initCapacity(std.testing.allocator, 1),
    };
    defer overlay.commands.deinit(std.testing.allocator);
    var buffer: CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
    };
    const view: View3D = .{
        .view_matrix = Mat4.identity,
        .projection_matrix = Mat4.identity,
        .view_projection = Mat4.identity,
        .camera_position = Vec3.zero,
        .projection = .perspective,
        .clip_near = 0.5,
        .clip_far = 50.0,
    };
    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    try std.testing.expectEqual(@as(usize, 1), buffer.layeredMaterialSlice().len);
    try std.testing.expectEqual(LayeredMaterial{}, buffer.layeredMaterialSlice()[0]);

    const mud = buffer.pushMaterial(.{ .hex_tiling = true, .cast_shadows = false });
    const cobble = buffer.pushMaterial(.{ .roughness = 0.8 });
    const mask: LayerMask = .{
        .texture = .missing_texture,
        .bounds = .{ .min_x = -5.0, .min_z = -5.0, .max_x = 5.0, .max_z = 5.0 },
    };
    const ground = buffer.pushLayeredMaterial(.{
        .base = .{ .material = mud, .meters_per_repeat = 1.2, .height_meters = 0.03 },
        .layers = .{ null, .{ .material = cobble, .height_meters = 0.05 }, null },
        .mask = mask,
        .mask_alpha = .{ .wetness = .{ .water_depth_meters = 0.02 } },
    });
    // Rain wets the ground without a mask. Only standing water needs one.
    const plain = buffer.pushLayeredMaterial(.{
        .base = .{ .material = cobble, .surface_wetness = 0.5 },
    });
    try std.testing.expectEqual(@as(u32, 1), ground.slotIndex());
    try std.testing.expectEqual(@as(u32, 1), ground.frameGeneration());
    try std.testing.expectEqual(@as(u32, 2), plain.slotIndex());
    const stored = buffer.layeredMaterialSlice();
    try std.testing.expectEqual(@as(usize, 3), stored.len);
    try std.testing.expectEqual(mud, stored[1].base.material);
    try std.testing.expectEqual(null, stored[1].layers[0]);
    try std.testing.expectEqual(cobble, stored[1].layers[1].?.material);
    try std.testing.expectEqual(@as(f32, 0.0), stored[1].base.surface_wetness);
    try std.testing.expectEqual(@as(f32, 0.5), stored[2].base.surface_wetness);
    try std.testing.expectEqual(null, stored[2].mask);
    try std.testing.expectEqual(.unused, std.meta.activeTag(stored[2].mask_alpha));
    try std.testing.expectEqual(@as(f32, 0.02), stored[1].mask_alpha.wetness.water_depth_meters);
    // Ordinary materials are counted on their own.
    try std.testing.expectEqual(@as(usize, 3), buffer.materialSlice().len);

    // The draw keeps the base material's index, which decides about shadows.
    const mesh_zero: MeshHandle = @fromBackingInt(0);
    buffer.pushMeshLayered(mesh_zero, Transform.identity, ground);
    buffer.pushMeshLayered(mesh_zero, Transform.identity, .default);
    buffer.pushMesh(mesh_zero, Transform.identity, cobble);
    const pushed = buffer.drawSlice();
    try std.testing.expectEqual(@as(usize, 3), pushed.len);
    try std.testing.expectEqual(mud.slotIndex(), pushed[0].mesh.material_index);
    try std.testing.expectEqual(DrawCommand3D.Shading{ .layered = 1 }, pushed[0].mesh.shading);
    try std.testing.expectEqual(@as(u32, 0), pushed[1].mesh.material_index);
    try std.testing.expectEqual(DrawCommand3D.Shading{ .layered = 0 }, pushed[1].mesh.shading);
    try std.testing.expectEqual(cobble.slotIndex(), pushed[2].mesh.material_index);
    try std.testing.expectEqual(DrawCommand3D.Shading.ordinary, pushed[2].mesh.shading);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_layered_material_count);

    // Debug builds panic when the table is full, or when a handle comes from another frame.
    if (builtin.mode != .debug) {
        try std.testing.expectEqual(
            LayeredMaterialHandle.default,
            buffer.pushLayeredMaterial(.{}),
        );
        try std.testing.expectEqual(@as(u32, 1), buffer.dropped_layered_material_count);
    }

    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    try std.testing.expectEqual(@as(usize, 1), buffer.layeredMaterialSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_layered_material_count);
    const next_frame = buffer.pushLayeredMaterial(.{});
    try std.testing.expectEqual(@as(u32, 1), next_frame.slotIndex());
    try std.testing.expect(next_frame != ground);
}

test "CommandBuffer3D.pushGroundContact keeps its own slots and pairs with grounded draws" {
    var draws: [6]DrawCommand3D = undefined;
    var skinned_draws: [1]SkinnedDrawCommand3D = undefined;
    var materials: [3]Material = undefined;
    var layered_materials: [2]LayeredMaterial = undefined;
    var ground_contacts: [3]GroundContact = undefined;
    var joint_matrices: [1]Mat4 = undefined;
    var skin_poses: [2]SkinPoseSpan = undefined;
    var overlay: CommandBuffer = .{
        .commands = try std.ArrayList(Command).initCapacity(std.testing.allocator, 1),
    };
    defer overlay.commands.deinit(std.testing.allocator);
    var buffer: CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
    };
    const view: View3D = .{
        .view_matrix = Mat4.identity,
        .projection_matrix = Mat4.identity,
        .view_projection = Mat4.identity,
        .camera_position = Vec3.zero,
        .projection = .perspective,
        .clip_near = 0.5,
        .clip_far = 50.0,
    };
    buffer.reset(640, 360, .black, view, &.{2}, &.{}, &overlay);
    const rock = buffer.pushMaterial(.{});
    const ground = buffer.pushLayeredMaterial(.{});
    const flat = buffer.pushGroundContact(.{ .ground = ground });
    const ramp = buffer.pushGroundContact(.{
        .ground = ground,
        .floor_normal = Vec3.init(0.6, 0.8, 0.0),
        .fade_meters = 0.1,
    });
    try std.testing.expectEqual(@as(u32, 1), flat.slotIndex());
    try std.testing.expectEqual(@as(u32, 2), ramp.slotIndex());
    const stored = buffer.groundContactSlice();
    try std.testing.expectEqual(@as(usize, 3), stored.len);
    try std.testing.expectEqual(Vec3.unit_y, stored[1].floor_normal);
    try std.testing.expectEqual(ground, stored[2].ground);
    try std.testing.expectEqual(@as(f32, 0.1), stored[2].fade_meters);

    const mesh: MeshHandle = @fromBackingInt(0);
    const model: ModelHandle = @fromBackingInt(0);
    buffer.pushMeshGrounded(mesh, Transform.identity, rock, flat);
    buffer.pushMeshGrounded(mesh, Transform.identity, rock, .none);
    buffer.pushModelGrounded(model, Transform.identity, ramp);
    buffer.pushModel(model, Transform.identity);
    const pushed = buffer.drawSlice();
    try std.testing.expectEqual(@as(usize, 4), pushed.len);
    try std.testing.expectEqual(rock.slotIndex(), pushed[0].mesh.material_index);
    try std.testing.expectEqual(DrawCommand3D.Shading{ .grounded = 1 }, pushed[0].mesh.shading);
    try std.testing.expectEqual(DrawCommand3D.Shading.ordinary, pushed[1].mesh.shading);
    try std.testing.expectEqual(@as(?u32, 2), pushed[2].model.ground_contact_index);
    try std.testing.expectEqual(@as(?u32, null), pushed[3].model.ground_contact_index);
    // Nothing to fade into, which takes up no slot either.
    const groundless = buffer.pushGroundContact(.{ .ground = .default });
    try std.testing.expectEqual(GroundContactHandle.none, groundless);
    try std.testing.expectEqual(@as(usize, 3), buffer.groundContactSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_ground_contact_count);

    // Debug builds panic when the table is full.
    if (builtin.mode != .debug) {
        const dropped = buffer.pushGroundContact(.{ .ground = ground });
        try std.testing.expectEqual(GroundContactHandle.none, dropped);
        try std.testing.expectEqual(@as(u32, 1), buffer.dropped_ground_contact_count);
    }

    buffer.reset(640, 360, .black, view, &.{2}, &.{}, &overlay);
    try std.testing.expectEqual(@as(usize, 1), buffer.groundContactSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_ground_contact_count);
}

test "CommandBuffer3D replaces handles from another frame with the defaults" {
    var draws: [8]DrawCommand3D = undefined;
    var skinned_draws: [4]SkinnedDrawCommand3D = undefined;
    var materials: [4]Material = undefined;
    var layered_materials: [8]LayeredMaterial = undefined;
    var ground_contacts: [3]GroundContact = undefined;
    var joint_matrices: [4]Mat4 = undefined;
    var skin_poses: [4]SkinPoseSpan = undefined;
    var overlay: CommandBuffer = .{
        .commands = try std.ArrayList(Command).initCapacity(std.testing.allocator, 1),
    };
    defer overlay.commands.deinit(std.testing.allocator);
    var buffer: CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
    };
    const view: View3D = .{
        .view_matrix = Mat4.identity,
        .projection_matrix = Mat4.identity,
        .view_projection = Mat4.identity,
        .camera_position = Vec3.zero,
        .projection = .perspective,
        .clip_near = 0.5,
        .clip_far = 50.0,
    };
    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    const old_material = buffer.pushMaterial(.{});
    const old_layered = buffer.pushLayeredMaterial(.{});
    const old_contact = buffer.pushGroundContact(.{ .ground = old_layered });
    const old_skin = buffer.pushSkinPose(&.{Mat4.identity});

    // The same slots are taken again, so only the frame tells the handles apart.
    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    const material = buffer.pushMaterial(.{});
    _ = buffer.pushSkinPose(&.{Mat4.identity});
    const mask: LayerMask = .{
        .texture = .missing_texture,
        .bounds = .{ .min_x = 0.0, .min_z = 0.0, .max_x = 1.0, .max_z = 1.0 },
    };
    _ = buffer.pushLayeredMaterial(.{
        .base = .{ .material = material },
        .mask = mask,
        .mask_alpha = .{ .layer = .{ .material = material } },
    });
    const contact = buffer.pushGroundContact(.{ .ground = .pack(1, buffer.material_generation) });
    try std.testing.expectEqual(contact.slotIndex(), old_contact.slotIndex());
    try std.testing.expect(contact != old_contact);
    const kept = buffer.layeredMaterialSlice()[1];
    try std.testing.expectEqual(material, kept.base.material);
    try std.testing.expectEqual(material, kept.mask_alpha.layer.material);

    // Debug builds panic instead.
    if (builtin.mode == .debug) return;

    const mesh: MeshHandle = @fromBackingInt(0);
    const generation = buffer.material_generation;
    for ([_]MaterialHandle{ old_material, MaterialHandle.pack(99, generation) }) |bad| {
        buffer.pushMesh(mesh, Transform.identity, bad);
        const draw = buffer.drawSlice()[buffer.drawSlice().len - 1];
        try std.testing.expectEqual(@as(u32, 0), draw.mesh.material_index);

        const handle = buffer.pushLayeredMaterial(.{
            .base = .{ .material = bad },
            .layers = .{ .{ .material = bad }, null, null },
            .mask = mask,
            .mask_alpha = .{ .layer = .{ .material = bad } },
        });
        const stored = buffer.layeredMaterialSlice()[@as(usize, handle.slotIndex())];
        try std.testing.expectEqual(MaterialHandle.default, stored.base.material);
        try std.testing.expectEqual(MaterialHandle.default, stored.layers[0].?.material);
        try std.testing.expectEqual(MaterialHandle.default, stored.mask_alpha.layer.material);
    }
    const old_and_out_of_range =
        [_]LayeredMaterialHandle{ old_layered, LayeredMaterialHandle.pack(99, generation) };
    for (old_and_out_of_range) |bad| {
        buffer.pushMeshLayered(mesh, Transform.identity, bad);
        const draw = buffer.drawSlice()[buffer.drawSlice().len - 1];
        try std.testing.expectEqual(DrawCommand3D.Shading{ .layered = 0 }, draw.mesh.shading);
    }
    for (old_and_out_of_range) |bad| {
        const groundless = buffer.pushGroundContact(.{ .ground = bad });
        try std.testing.expectEqual(GroundContactHandle.none, groundless);
    }
    for ([_]GroundContactHandle{ old_contact, GroundContactHandle.pack(99, generation) }) |bad| {
        buffer.pushMeshGrounded(mesh, Transform.identity, material, bad);
        const draw = buffer.drawSlice()[buffer.drawSlice().len - 1];
        try std.testing.expectEqual(material.slotIndex(), draw.mesh.material_index);
        try std.testing.expectEqual(DrawCommand3D.Shading.ordinary, draw.mesh.shading);
    }
    const skinned_mesh: SkinnedMeshHandle = @fromBackingInt(0);
    for ([_]SkinHandle{ old_skin, SkinHandle.pack(99, buffer.skin_generation) }) |bad| {
        buffer.pushSkinnedMesh(skinned_mesh, Transform.identity, material, bad);
        const draw = buffer.skinnedDrawSlice()[buffer.skinnedDrawSlice().len - 1];
        try std.testing.expectEqual(@as(u32, 0), draw.mesh.skin_slot);
    }
}

test "CommandBuffer3D.pushMaterial reserves default slot 0 and pairs with pushMesh" {
    var draws: [8]DrawCommand3D = undefined;
    var skinned_draws: [8]SkinnedDrawCommand3D = undefined;
    var materials: [4]Material = undefined;
    var layered_materials: [3]LayeredMaterial = undefined;
    var ground_contacts: [3]GroundContact = undefined;
    var joint_matrices: [16]Mat4 = undefined;
    var skin_poses: [4]SkinPoseSpan = undefined;
    var overlay: CommandBuffer = .{
        .commands = try std.ArrayList(Command).initCapacity(std.testing.allocator, 4),
    };
    defer overlay.commands.deinit(std.testing.allocator);

    var buffer: CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
    };
    const view: View3D = .{
        .view_matrix = Mat4.identity,
        .projection_matrix = Mat4.identity,
        .view_projection = Mat4.identity,
        .camera_position = Vec3.zero,
        .projection = .perspective,
        .clip_near = 0.5,
        .clip_far = 50.0,
    };

    buffer.reset(640, 360, .black, view, &.{}, &.{2}, &overlay);
    try std.testing.expectEqual(@as(usize, 1), buffer.materialSlice().len);
    try std.testing.expectEqual(Material{}, buffer.materialSlice()[0]);
    try std.testing.expectEqual(@as(usize, 1), buffer.skinPoseSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.skinPoseSlice()[0].first_matrix);
    try std.testing.expectEqual(
        @as(u16, @intCast(skin_joint_count_max)),
        buffer.skinPoseSlice()[0].joint_count,
    );

    const matte = buffer.pushMaterial(.{
        .base_color = .{ 0.4, 0.5, 0.6, 1.0 },
        .roughness = 0.8,
        .metallic = 0.0,
    });
    const emitter = buffer.pushMaterial(.{
        .base_color = .{ 0.1, 0.1, 0.1, 1.0 },
        .emissive_factor = .{ 4.0, 2.0, 0.5 },
        .roughness = 0.3,
        .cast_shadows = false,
    });
    try std.testing.expectEqual(@as(u32, 1), matte.slotIndex());
    try std.testing.expectEqual(@as(u32, 1), matte.frameGeneration());
    try std.testing.expectEqual(@as(u32, 2), emitter.slotIndex());
    try std.testing.expectEqual(@as(u32, 1), emitter.frameGeneration());
    try std.testing.expectEqual(@as(u32, 0), MaterialHandle.default.slotIndex());
    try std.testing.expectEqual(@as(u32, 0), MaterialHandle.default.frameGeneration());
    try std.testing.expectEqual(@as(usize, 3), buffer.materialSlice().len);
    try std.testing.expect(!buffer.materialSlice()[2].cast_shadows);

    const mesh_zero: MeshHandle = @fromBackingInt(0);
    buffer.pushMesh(mesh_zero, Transform.identity, .default);
    buffer.pushMesh(mesh_zero, Transform.identity, matte);
    buffer.pushMesh(mesh_zero, Transform.identity, emitter);
    try std.testing.expectEqual(@as(usize, 3), buffer.drawSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.drawSlice()[0].mesh.material_index);
    try std.testing.expectEqual(@as(u32, 1), buffer.drawSlice()[1].mesh.material_index);
    try std.testing.expectEqual(@as(u32, 2), buffer.drawSlice()[2].mesh.material_index);

    const pose_a = [_]Mat4{ Mat4.identity, Mat4.identity };
    const pose_b = [_]Mat4{ Mat4.identity, Mat4.identity, Mat4.identity };
    const skin_a = buffer.pushSkinPose(&pose_a);
    const skin_b = buffer.pushSkinPose(&pose_b);
    try std.testing.expectEqual(@as(u32, 1), skin_a.slotIndex());
    try std.testing.expectEqual(@as(u32, 1), skin_a.frameGeneration());
    try std.testing.expectEqual(@as(u32, 2), skin_b.slotIndex());
    try std.testing.expectEqual(skin_joint_count_max, buffer.skinPoseSlice()[1].first_matrix);
    try std.testing.expectEqual(@as(u16, 2), buffer.skinPoseSlice()[1].joint_count);
    try std.testing.expectEqual(skin_joint_count_max + 2, buffer.skinPoseSlice()[2].first_matrix);
    try std.testing.expectEqual(@as(u16, 3), buffer.skinPoseSlice()[2].joint_count);
    try std.testing.expectEqual(@as(usize, 5), buffer.jointMatrixSlice().len);

    const skinned_mesh_zero: SkinnedMeshHandle = @fromBackingInt(0);
    const skinned_model_zero: SkinnedModelHandle = @fromBackingInt(0);
    buffer.pushSkinnedMesh(skinned_mesh_zero, Transform.identity, matte, .bind_pose);
    buffer.pushSkinnedMesh(skinned_mesh_zero, Transform.identity, emitter, skin_a);
    buffer.pushSkinnedModel(skinned_model_zero, Transform.identity, skin_b);
    try std.testing.expectEqual(@as(usize, 3), buffer.skinnedDrawSlice().len);
    try std.testing.expectEqual(@as(u32, 4), buffer.skinned_instance_count);
    try std.testing.expectEqual(@as(u32, 0), buffer.skinnedDrawSlice()[0].mesh.skin_slot);
    try std.testing.expectEqual(@as(u32, 1), buffer.skinnedDrawSlice()[1].mesh.skin_slot);
    try std.testing.expectEqual(@as(u32, 2), buffer.skinnedDrawSlice()[2].model.skin_slot);

    buffer.reset(640, 360, .black, view, &.{}, &.{2}, &overlay);
    try std.testing.expectEqual(@as(usize, 1), buffer.materialSlice().len);
    try std.testing.expectEqual(@as(usize, 0), buffer.drawSlice().len);
    try std.testing.expectEqual(@as(usize, 1), buffer.skinPoseSlice().len);
    try std.testing.expectEqual(@as(usize, 0), buffer.skinnedDrawSlice().len);
    try std.testing.expectEqual(@as(usize, 0), buffer.jointMatrixSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_material_count);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_skin_pose_count);

    const next_frame_matte = buffer.pushMaterial(.{});
    const next_frame_skin = buffer.pushSkinPose(&pose_a);
    try std.testing.expectEqual(@as(u32, 1), next_frame_matte.slotIndex());
    try std.testing.expectEqual(@as(u32, 2), next_frame_matte.frameGeneration());
    try std.testing.expect(next_frame_matte != matte);
    try std.testing.expectEqual(@as(u32, 1), next_frame_skin.slotIndex());
    try std.testing.expectEqual(@as(u32, 2), next_frame_skin.frameGeneration());
    try std.testing.expect(next_frame_skin != skin_a);

    // Generations wrap `maxInt(u32) -> 1` so generation 0 stays reserved for defaults.
    buffer.material_generation = std.math.maxInt(u32);
    buffer.skin_generation = std.math.maxInt(u32);
    buffer.reset(640, 360, .black, view, &.{}, &.{2}, &overlay);
    try std.testing.expectEqual(@as(u32, 1), buffer.material_generation);
    try std.testing.expectEqual(@as(u32, 1), buffer.skin_generation);

    // Release fallback clamps stale or out-of-range slots cleanly to slot 0.
    try std.testing.expectEqual(@as(u32, 0), resolveFrameHandleSlot(0, 1, 3, 1));
    try std.testing.expectEqual(@as(u32, 2), resolveFrameHandleSlot(2, 1, 3, 1));
    try std.testing.expectEqual(@as(u32, 0), resolveFrameHandleSlot(2, 1, 3, 2));
    try std.testing.expectEqual(@as(u32, 0), resolveFrameHandleSlot(3, 1, 3, 1));
    try std.testing.expectEqual(@as(u32, 0), resolveFrameHandleSlot(99, 1, 1, 1));
}

test "DebugView enum cycle stays closed and valid" {
    try std.testing.expect(DebugView.gi_specular.usesGI());
    try std.testing.expect(!DebugView.gi_specular.isHiZ());
    try std.testing.expectEqual(DebugView.gi_specular, DebugView.gi_cascade_mask.next());
    try std.testing.expectEqual(DebugView.lit, DebugView.gi_specular.next());
}

test "CommandBuffer3D.pushPointLight culls, keeps the closest lights, and downgrades losers" {
    var draws: [4]DrawCommand3D = undefined;
    var skinned_draws: [4]SkinnedDrawCommand3D = undefined;
    var materials: [4]Material = undefined;
    var layered_materials: [3]LayeredMaterial = undefined;
    var ground_contacts: [3]GroundContact = undefined;
    var joint_matrices: [16]Mat4 = undefined;
    var skin_poses: [4]SkinPoseSpan = undefined;
    var unshadowed_lights: [2]PointLightEntry = undefined;
    var shadowed_lights: [2]PointLightEntry = undefined;
    var overlay: CommandBuffer = .{
        .commands = try std.ArrayList(Command).initCapacity(std.testing.allocator, 4),
    };
    defer overlay.commands.deinit(std.testing.allocator);

    var buffer: CommandBuffer3D = .{
        .draws = &draws,
        .skinned_draws = &skinned_draws,
        .materials = &materials,
        .layered_materials = &layered_materials,
        .ground_contacts = &ground_contacts,
        .joint_matrices = &joint_matrices,
        .skin_poses = &skin_poses,
        .unshadowed_point_lights = &unshadowed_lights,
        .shadowed_point_lights = &shadowed_lights,
    };

    const view_matrix = Mat4.lookAt(Vec3.init(0.0, 0.0, 10.0), Vec3.zero, Vec3.unit_y);
    const projection_matrix = Mat4.perspectiveVulkan(std.math.pi * 0.5, 1.0, 0.5, 40.0);
    const view: View3D = .{
        .view_matrix = view_matrix,
        .projection_matrix = projection_matrix,
        .view_projection = projection_matrix.mul(view_matrix),
        .camera_position = Vec3.init(0.0, 0.0, 10.0),
        .projection = .perspective,
        .clip_near = 0.5,
        .clip_far = 40.0,
    };
    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    try std.testing.expectEqual(view.camera_position, buffer.point_light_focus);
    buffer.point_light_focus = Vec3.zero;

    // Black and off-frustum lights are culled without consuming slots.
    const torch: PointLight3D = .{
        .position = Vec3.zero,
        .color = Vec3.one,
        .intensity = 10.0,
        .radius = 2.0,
        .cast_shadows = true,
    };
    var light = torch;
    light.intensity = 0.0;
    buffer.pushPointLight(light);
    light = torch;
    light.color = Vec3.zero;
    buffer.pushPointLight(light);
    light = torch;
    light.position = Vec3.init(50.0, 0.0, 0.0);
    buffer.pushPointLight(light);
    try std.testing.expectEqual(@as(usize, 0), buffer.shadowedPointLightSlice().len);
    try std.testing.expectEqual(@as(usize, 0), buffer.unshadowedPointLightSlice().len);

    // The two shadow slots go to the closest torches whatever the brightness or push order.
    for ([_]f32{ 3.0, 1.0, -2.0 }) |x| {
        light = torch;
        light.position = Vec3.init(x, 0.0, 0.0);
        light.intensity = 10.0 * @abs(x);
        buffer.pushPointLight(light);
    }
    try std.testing.expectEqual(@as(usize, 2), buffer.shadowedPointLightSlice().len);
    for (buffer.shadowedPointLightSlice()) |entry| {
        try std.testing.expect(entry.light.cast_shadows);
        try std.testing.expect(entry.focus_distance_sq <= 4.0);
    }
    try std.testing.expectEqual(@as(usize, 1), buffer.unshadowedPointLightSlice().len);
    const downgraded = buffer.unshadowedPointLightSlice()[0];
    try std.testing.expectEqual(@as(f32, 3.0), downgraded.light.position.x);
    try std.testing.expect(!downgraded.light.cast_shadows);
    try std.testing.expectEqual(@as(u32, 1), buffer.downgraded_point_light_count);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_point_light_count);

    // A higher priority beats distance: the far boss light evicts the torch at 2 m.
    light = torch;
    light.position = Vec3.init(4.0, 0.0, 0.0);
    light.priority = 1;
    buffer.pushPointLight(light);
    try std.testing.expectEqual(@as(u32, 2), buffer.downgraded_point_light_count);
    try std.testing.expectEqual(@as(usize, 2), buffer.unshadowedPointLightSlice().len);

    // Both pools are now full: a closer unshadowed light drops the farthest, a farther one drops
    // itself.
    light = torch;
    light.cast_shadows = false;
    buffer.pushPointLight(light);
    try std.testing.expectEqual(@as(u32, 1), buffer.dropped_point_light_count);
    light.position = Vec3.init(3.5, 0.0, 0.0);
    buffer.pushPointLight(light);
    try std.testing.expectEqual(@as(u32, 2), buffer.dropped_point_light_count);
    for (buffer.unshadowedPointLightSlice()) |entry| {
        try std.testing.expect(entry.focus_distance_sq <= 4.0);
    }

    // Reset clears all point light pools and counters.
    buffer.reset(640, 360, .black, view, &.{}, &.{}, &overlay);
    try std.testing.expectEqual(@as(usize, 0), buffer.unshadowedPointLightSlice().len);
    try std.testing.expectEqual(@as(usize, 0), buffer.shadowedPointLightSlice().len);
    try std.testing.expectEqual(@as(u32, 0), buffer.downgraded_point_light_count);
    try std.testing.expectEqual(@as(u32, 0), buffer.dropped_point_light_count);
}
