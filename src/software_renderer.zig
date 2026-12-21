const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const profile = @import("profiling.zig");

const types = @import("types.zig");
const Color = types.Color;
const Bitmap = @import("bitmap.zig");

const AABB = @import("shapes.zig").AABB;
const FrameBuffer = @import("FrameBuffer.zig");
const Platform = @import("platform.zig");
const math = @import("math.zig");
const glb = @import("stdx/glb.zig");

const Renderer = @import("renderer.zig");
const monogram = Renderer.monogram;
const TileWorkers = @import("TileWorkers.zig");

const Self = @This();

back_buffer: FrameBuffer,
platform: ?*Platform,
front_face_winding_order: @FieldType(Config, "front_face_winding_order") = .clockwise,
cull_mode: @FieldType(Config, "cull_mode") = .back,
textures: [128]Bitmap,
texture_states: [128]TextureSlotState,
head: u8 = 1,
prepared_commands: PreparedCommandBuffer,
command_buffer: Renderer.CommandBuffer,
workers: TileWorkers = .{},
draw_count_max: u32 = 0,
last_frame_stats: Renderer.DrawStats = .{},
frame_dropped_quad_count: u32 = 0,

const TextureSlotState = enum(u8) {
    empty,
    owned,
    placeholder,
};

const render_tile_size: u64 = 64;

const Tile = [render_tile_size * render_tile_size]u32;
const tile_alignment = std.heap.page_size_max;

const TileBounds = struct {
    min_x: u16,
    min_y: u16,
    max_x: u16,
    max_y: u16,

    fn init(bounds: AABB) TileBounds {
        const min_x: u16 = @intFromFloat(bounds.min_x);
        const min_y: u16 = @intFromFloat(bounds.min_y);
        const max_x: u16 = @intFromFloat(bounds.max_x);
        const max_y: u16 = @intFromFloat(bounds.max_y);
        assert(min_x < max_x);
        assert(min_y < max_y);
        return .{
            .min_x = @intCast(min_x / render_tile_size),
            .min_y = @intCast(min_y / render_tile_size),
            .max_x = @intCast((max_x - 1) / render_tile_size + 1),
            .max_y = @intCast((max_y - 1) / render_tile_size + 1),
        };
    }
};

const TileBins = struct {
    offsets: []usize,
    headers: []PreparedCommandBuffer.Header,
};

const PreparedCommandBuffer = struct {
    pub const data_alignment = @max(
        @alignOf(Internal.ClearCommand),
        @alignOf(Internal.DrawRectangleCommand),
        @alignOf(Internal.DrawSpriteCommand),
        @alignOf(Internal.DrawTexturedRectangleCommand),
    );

    const Header = struct {
        tag: Internal.CommandType,
        offset: u32,
    };

    headers: []Header,
    data: []align(data_alignment) u8,
    tile_bounds: []TileBounds,
    command_capacity: u32,
    data_capacity: usize,

    fn appendHeader(self: *PreparedCommandBuffer, header: Header, bounds: TileBounds) void {
        const index = self.headers.len;
        assert(index == self.tile_bounds.len);
        assert(index < self.command_capacity);
        self.headers.len += 1;
        self.tile_bounds.len += 1;
        self.headers[index] = header;
        self.tile_bounds[index] = bounds;
    }

    fn bin(
        self: PreparedCommandBuffer,
        cols: usize,
        rows: usize,
        arena: std.mem.Allocator,
    ) !TileBins {
        assert(self.headers.len == self.tile_bounds.len);
        assert(self.headers.len <= self.command_capacity);
        assert(cols <= 1024 and rows <= 1024); // ceil(maxInt(u16) / 64)
        const tile_count = cols * rows;
        const counts = try arena.alloc(u32, tile_count);
        @memset(counts, 0);

        for (self.tile_bounds) |bounds| {
            assert(bounds.min_x <= bounds.max_x and bounds.max_x <= cols);
            assert(bounds.min_y <= bounds.max_y and bounds.max_y <= rows);
            for (bounds.min_y..bounds.max_y) |row| {
                for (bounds.min_x..bounds.max_x) |col| {
                    counts[row * cols + col] += 1;
                }
            }
        }

        const offsets = try arena.alloc(usize, tile_count + 1);
        offsets[0] = 0;
        for (counts, 0..) |count, tile| {
            assert(count <= self.headers.len);
            offsets[tile + 1] = offsets[tile] + count;
        }
        const headers = try arena.alloc(Header, offsets[tile_count]);

        // Reuse the counts as write cursors. Walking commands in submission order
        // preserves blending and clear barriers without sorting each tile's bin.
        @memset(counts, 0);
        for (self.tile_bounds, self.headers) |bounds, header| {
            for (bounds.min_y..bounds.max_y) |row| {
                for (bounds.min_x..bounds.max_x) |col| {
                    const tile = row * cols + col;
                    const destination = offsets[tile] + counts[tile];
                    assert(destination < offsets[tile + 1]);
                    headers[destination] = header;
                    counts[tile] += 1;
                }
            }
        }
        return .{ .offsets = offsets, .headers = headers };
    }
};

pub const Config = struct {
    common: Renderer.CommonConfig = .{},
    /// A windowed renderer borrows the live platform and sizes its buffer to the drawable.
    platform: ?*Platform = null,
    /// Dimensions for headless rendering.
    width: u16 = 0,
    height: u16 = 0,
    front_face_winding_order: enum { clockwise, anticlockwise } = .clockwise,
    cull_mode: enum { none, front, back } = .back,
    /// NOTE(adi): If workers are setup and renderer location in memory changes this might be
    /// an issue
    workers: ?TileWorkers.Config = null,
};

pub const TileJob = struct {
    back_buffer: FrameBuffer,
    tile_id: struct { x: usize, y: usize },
    headers: []const PreparedCommandBuffer.Header,
    command_data: []align(PreparedCommandBuffer.data_alignment) const u8,
};

const draw_count_limit: u32 = Renderer.CommonConfig.draw_count_limit;
// Reserve headroom for mid-frame `pushClear` commands so they do not consume `draw_count_max`.
const clear_command_headroom: u32 = 64;
const frontend_command_headroom: u32 = 4096; // Includes view changes, clears, and subpixel draws.
const max_command_size = std.mem.alignForward(
    usize,
    @max(
        @sizeOf(Internal.ClearCommand),
        @sizeOf(Internal.DrawRectangleCommand),
        @sizeOf(Internal.DrawSpriteCommand),
        @sizeOf(Internal.DrawTexturedRectangleCommand),
    ),
    PreparedCommandBuffer.data_alignment,
);
comptime {
    const command_capacity_max: u64 = 1 + clear_command_headroom + draw_count_limit;
    assert(command_capacity_max <= std.math.maxInt(u32));
    assert(command_capacity_max * max_command_size <= std.math.maxInt(u32));
}

pub fn init(
    self: *Self,
    gpa: std.mem.Allocator,
    config: Config,
) !void {
    if (config.common.draw_count_max == 0 or config.common.draw_count_max > draw_count_limit) {
        return error.InvalidDrawCountMax;
    }

    const size: Platform.PixelSize = if (config.platform) |platform|
        platform.drawableSize()
    else
        .{ .width = config.width, .height = config.height };
    if (size.width == 0 or size.height == 0) return error.InvalidFramebuffer;

    const prepared_command_capacity: u32 = 1 + clear_command_headroom + config.common.draw_count_max;
    const prepared_data_capacity: usize = @as(usize, prepared_command_capacity) * max_command_size;
    const frontend_command_capacity: usize = @as(usize, config.common.draw_count_max) +
        frontend_command_headroom;

    self.platform = config.platform;
    self.workers = .{};
    self.draw_count_max = config.common.draw_count_max;
    self.last_frame_stats = .{};
    self.frame_dropped_quad_count = 0;
    self.back_buffer = try .initCapacity(size.width, size.height, gpa);
    errdefer self.back_buffer.deinit(gpa);

    const headers = try gpa.alloc(PreparedCommandBuffer.Header, prepared_command_capacity);
    errdefer gpa.free(headers);

    const tile_bounds = try gpa.alloc(TileBounds, prepared_command_capacity);
    errdefer gpa.free(tile_bounds);

    const data = try gpa.alignedAlloc(
        u8,
        .fromByteUnits(PreparedCommandBuffer.data_alignment),
        prepared_data_capacity,
    );
    errdefer gpa.free(data);

    var commands = try std.ArrayList(Renderer.Command).initCapacity(
        gpa,
        frontend_command_capacity,
    );
    errdefer commands.deinit(gpa);

    const missing_pixels = try gpa.alloc(u32, 1);
    errdefer gpa.free(missing_pixels);
    missing_pixels[0] = config.common.missing_texture_color.toARGB();

    self.prepared_commands = .{
        .headers = headers,
        .data = data,
        .tile_bounds = tile_bounds,
        .command_capacity = prepared_command_capacity,
        .data_capacity = prepared_data_capacity,
    };
    self.prepared_commands.headers.len = 0;
    self.prepared_commands.data.len = 0;
    self.prepared_commands.tile_bounds.len = 0;
    self.command_buffer = .{ .commands = commands };
    self.front_face_winding_order = config.front_face_winding_order;
    self.cull_mode = config.cull_mode;
    self.textures = @splat(.{ .width = 1, .height = 1, .pixels = missing_pixels });
    self.texture_states = @splat(.empty);
    self.texture_states[0] = .owned;
    self.head = 1;
    if (config.workers) |workers| {
        const cols = @divFloor(
            @as(usize, size.width) + render_tile_size - 1,
            render_tile_size,
        );
        const rows = @divFloor(
            @as(usize, size.height) + render_tile_size - 1,
            render_tile_size,
        );
        try self.workers.init(gpa, cols * rows, workers);
    }
}

pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
    self.workers.deinit(gpa);
    self.back_buffer.deinit(gpa);
    self.command_buffer.commands.deinit(gpa);
    self.prepared_commands.headers.len = self.prepared_commands.command_capacity;
    self.prepared_commands.data.len = self.prepared_commands.data_capacity;
    self.prepared_commands.tile_bounds.len = self.prepared_commands.command_capacity;
    gpa.free(self.prepared_commands.headers);
    gpa.free(self.prepared_commands.data);
    gpa.free(self.prepared_commands.tile_bounds);
    for (self.textures[0..self.head], self.texture_states[0..self.head]) |texture, state| {
        switch (state) {
            .owned => gpa.free(texture.pixels),
            .placeholder => {},
            .empty => unreachable,
        }
    }
}

pub fn drawableSize(self: *const Self) Platform.PixelSize {
    assert(self.back_buffer.width > 0);
    assert(self.back_buffer.height > 0);
    return .{ .width = self.back_buffer.width, .height = self.back_buffer.height };
}

pub fn textureSizePremultipliedSRGB(
    self: *const Self,
    texture: Renderer.TexturePremultipliedSRGB,
) ?Renderer.TextureSize {
    if (self.isFallbackTexture(texture)) return null;
    const bitmap = self.textures[@backingInt(texture)];
    assert(bitmap.width > 0);
    assert(bitmap.height > 0);
    return .{ .width = bitmap.width, .height = bitmap.height };
}

pub fn textureSizeSRGB(self: *const Self, texture: Renderer.TextureSRGB) ?Renderer.TextureSize {
    _ = self;
    _ = texture;
    @compileError("textureSizeSRGB is not implemented in SoftwareRenderer");
}

pub fn textureSizeLinear(
    self: *const Self,
    texture: Renderer.TextureLinear,
) ?Renderer.TextureSize {
    _ = self;
    _ = texture;
    @compileError("textureSizeLinear is not implemented in SoftwareRenderer");
}

pub fn lastFrameStats(self: *const Self) Renderer.DrawStats {
    return self.last_frame_stats;
}

pub fn lastFrameStats3D(self: *const Self) Renderer.DrawStats3D {
    _ = self;
    @compileError("lastFrameStats3D is not implemented in SoftwareRenderer");
}

/// The CPU rasterizer has no GPU work to time.
pub fn gpuTimingMode(self: *const Self) Renderer.GPUTimingMode {
    _ = self;
    return .off;
}

pub fn setGPUTimingMode(self: *Self, mode: Renderer.GPUTimingMode) void {
    _ = self;
    _ = mode;
}

pub fn createTextureSRGB(
    self: *Self,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!Renderer.TextureSRGB {
    _ = self;
    _ = width;
    _ = height;
    _ = rgba_bytes;
    _ = label;
    _ = options;
    @compileError("createTextureSRGB is not implemented in SoftwareRenderer");
}

pub fn createTextureLinear(
    self: *Self,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!Renderer.TextureLinear {
    _ = self;
    _ = width;
    _ = height;
    _ = rgba_bytes;
    _ = label;
    _ = options;
    @compileError("createTextureLinear is not implemented in SoftwareRenderer");
}

pub fn loadTextureSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) Renderer.TextureSRGB {
    _ = self;
    _ = io;
    _ = gpa;
    _ = scratch_arena;
    _ = file_path;
    _ = options;
    @compileError("loadTextureSRGB is not implemented in SoftwareRenderer");
}

pub fn loadTextureLinear(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) Renderer.TextureLinear {
    _ = self;
    _ = io;
    _ = gpa;
    _ = scratch_arena;
    _ = file_path;
    _ = options;
    @compileError("loadTextureLinear is not implemented in SoftwareRenderer");
}

pub fn replaceTextureSRGB(
    self: *Self,
    handle: Renderer.TextureSRGB,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!void {
    _ = self;
    _ = handle;
    _ = width;
    _ = height;
    _ = rgba_bytes;
    _ = label;
    _ = options;
    @compileError("replaceTextureSRGB is not implemented in SoftwareRenderer");
}

pub fn replaceTextureLinear(
    self: *Self,
    handle: Renderer.TextureLinear,
    width: u32,
    height: u32,
    rgba_bytes: []const u8,
    label: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!void {
    _ = self;
    _ = handle;
    _ = width;
    _ = height;
    _ = rgba_bytes;
    _ = label;
    _ = options;
    @compileError("replaceTextureLinear is not implemented in SoftwareRenderer");
}

pub fn reloadTextureSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    handle: Renderer.TextureSRGB,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!void {
    _ = self;
    _ = io;
    _ = gpa;
    _ = scratch_arena;
    _ = handle;
    _ = file_path;
    _ = options;
    @compileError("reloadTextureSRGB is not implemented in SoftwareRenderer");
}

pub fn reloadTextureLinear(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch_arena: std.mem.Allocator,
    handle: Renderer.TextureLinear,
    file_path: []const u8,
    options: Renderer.TextureUploadOptions,
) error{}!void {
    _ = self;
    _ = io;
    _ = gpa;
    _ = scratch_arena;
    _ = handle;
    _ = file_path;
    _ = options;
    @compileError("reloadTextureLinear is not implemented in SoftwareRenderer");
}

pub fn createMesh(
    self: *Self,
    vertices: []const Renderer.Vertex3D,
    indices: []const u32,
) error{}!Renderer.MeshHandle {
    _ = self;
    _ = vertices;
    _ = indices;
    @compileError("createMesh is not implemented in SoftwareRenderer");
}

pub fn createSkinnedMesh(
    self: *Self,
    vertices: []const Renderer.SkinnedVertex3D,
    indices: []const u32,
    joint_count: u32,
) error{}!Renderer.SkinnedMeshHandle {
    _ = self;
    _ = vertices;
    _ = indices;
    _ = joint_count;
    @compileError("createSkinnedMesh is not implemented in SoftwareRenderer");
}

pub fn loadGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    document: *const glb.Document,
    label: []const u8,
    options: Renderer.GLBLoadOptions,
) error{}!Renderer.ModelHandle {
    _ = self;
    _ = gpa;
    _ = document;
    _ = label;
    _ = options;
    @compileError("loadGLBDocument is not implemented in SoftwareRenderer");
}

pub fn loadGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.GLBLoadOptions,
) error{}!Renderer.ModelHandle {
    _ = self;
    _ = io;
    _ = gpa;
    _ = file_path;
    _ = options;
    @compileError("loadGLB is not implemented in SoftwareRenderer");
}

pub fn loadSkinnedGLBDocument(
    self: *Self,
    gpa: std.mem.Allocator,
    document: *const glb.Document,
    label: []const u8,
    options: Renderer.SkinnedGLBLoadOptions,
) error{}!Renderer.SkinnedModelHandle {
    _ = self;
    _ = gpa;
    _ = document;
    _ = label;
    _ = options;
    @compileError("loadSkinnedGLBDocument is not implemented in SoftwareRenderer");
}

pub fn loadSkinnedGLB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    file_path: []const u8,
    options: Renderer.SkinnedGLBLoadOptions,
) error{}!Renderer.SkinnedModelHandle {
    _ = self;
    _ = io;
    _ = gpa;
    _ = file_path;
    _ = options;
    @compileError("loadSkinnedGLB is not implemented in SoftwareRenderer");
}

pub fn modelBounds(self: *const Self, model: Renderer.ModelHandle) math.AABB3 {
    _ = self;
    _ = model;
    @compileError("modelBounds is not implemented in SoftwareRenderer");
}

pub fn modelPrimitiveCount(self: *const Self, model: Renderer.ModelHandle) u32 {
    _ = self;
    _ = model;
    @compileError("modelPrimitiveCount is not implemented in SoftwareRenderer");
}

pub fn skinnedModelBounds(self: *const Self, model: Renderer.SkinnedModelHandle) math.AABB3 {
    _ = self;
    _ = model;
    @compileError("skinnedModelBounds is not implemented in SoftwareRenderer");
}

pub fn skinnedModelPrimitiveCount(self: *const Self, model: Renderer.SkinnedModelHandle) u32 {
    _ = self;
    _ = model;
    @compileError("skinnedModelPrimitiveCount is not implemented in SoftwareRenderer");
}

pub fn skinnedModelJointCount(self: *const Self, model: Renderer.SkinnedModelHandle) u32 {
    _ = self;
    _ = model;
    @compileError("skinnedModelJointCount is not implemented in SoftwareRenderer");
}

pub fn beginDrawing3D(
    self: *Self,
    clear_color: Color,
    view: Renderer.View3D,
    environment: Renderer.Environment3D,
) *Renderer.CommandBuffer3D {
    _ = self;
    _ = clear_color;
    _ = view;
    _ = environment;
    @compileError("beginDrawing3D is not implemented in SoftwareRenderer");
}

pub fn endDrawing3D(
    self: *Self,
    command_buffer: *Renderer.CommandBuffer3D,
) Renderer.FrameReport {
    _ = self;
    _ = command_buffer;
    @compileError("endDrawing3D is not implemented in SoftwareRenderer");
}

comptime {
    Renderer.assertBackendApi(Self);
}

// A borrowed region of a bitmap. Its first pixel is (0, 0) for sampling,
// while the distance between rows is the original bitmap width.
const TextureView = struct {
    pixels: []const u32,
    width: u16,
    height: u16,
    stride: u16,

    fn full(bitmap: Bitmap) TextureView {
        return .{ .pixels = bitmap.pixels, .width = bitmap.width, .height = bitmap.height, .stride = bitmap.width };
    }
};

const Internal = struct {
    pub const CommandType = enum(u8) {
        clear_screen,
        draw_rectangle,
        draw_sprite_bilinear,
        draw_textured_rectangle_bilinear,
        draw_sprite_nearest,
        draw_textured_rectangle_nearest,
    };

    pub const ClearCommand = struct {
        color: u32,
    };

    pub const DrawTexturedRectangleCommand = struct {
        rectangle: PreparedRectangle,
        texture: TextureView,
        tint: LinearColor,
        texels_per_pixel_x: f32,
        texels_per_pixel_y: f32,
        flip_x: bool = false,
        flip_y: bool = false,
    };

    pub const DrawSpriteCommand = struct {
        rectangle: PreparedSprite,
        texture: TextureView,
        texels_per_pixel_x: f32,
        texels_per_pixel_y: f32,
    };

    pub const DrawRectangleCommand = struct {
        rectangle: PreparedRectangle,
        color: PreparedSolidColor,
    };
};

/// Gamma-2 decoded RGB, premultiplied by alpha
const LinearColor = struct {
    r: f32,
    g: f32,
    b: f32,
    a: f32,

    fn init(color: Color) LinearColor {
        @setFloatMode(.optimized);
        return .{
            .r = color.r * color.r * color.a,
            .g = color.g * color.g * color.a,
            .b = color.b * color.b * color.a,
            .a = color.a,
        };
    }
};

const PreparedSolidColor = struct {
    linear: LinearColor,
    opaque_pixel: u32,

    fn init(color: Color) PreparedSolidColor {
        @setFloatMode(.optimized);
        const linear = LinearColor.init(color);
        return .{
            .linear = linear,
            // Preserve the rasterizer's gamma-2 round trip and quantization.
            .opaque_pixel = if (linear.a == 1) @bitCast([_]u8{
                @truncate(@as(u32, @intFromFloat(@round(@sqrt(linear.b) * 255.0)))),
                @truncate(@as(u32, @intFromFloat(@round(@sqrt(linear.g) * 255.0)))),
                @truncate(@as(u32, @intFromFloat(@round(@sqrt(linear.r) * 255.0)))),
                255,
            }) else 0,
        };
    }
};

/// The returned recorder borrows renderer-owned storage until `endDrawing2D`.
pub fn beginDrawing2D(self: *Self, clear_color: Color, view: Renderer.View) *Renderer.CommandBuffer {
    self.command_buffer.reset(self.back_buffer.width, self.back_buffer.height, clear_color, view);
    return &self.command_buffer;
}

fn appendClearCommand(self: *Self, color: Color) void {
    if (self.prepared_commands.headers.len >= self.prepared_commands.command_capacity) {
        if (builtin.mode == .debug) @panic("Prepared command buffer capacity exceeded");
        self.frame_dropped_quad_count +|= 1;
        return;
    }
    const tile_bounds: TileBounds = .{
        .min_x = 0,
        .min_y = 0,
        .max_x = @intCast(@divFloor(
            @as(usize, self.back_buffer.width) + render_tile_size - 1,
            render_tile_size,
        )),
        .max_y = @intCast(@divFloor(
            @as(usize, self.back_buffer.height) + render_tile_size - 1,
            render_tile_size,
        )),
    };
    const bytes = std.mem.asBytes(&Internal.ClearCommand{
        .color = packClear(color.r, color.g, color.b),
    });
    const start = std.mem.alignForward(
        usize,
        self.prepared_commands.data.len,
        @alignOf(Internal.ClearCommand),
    );
    self.prepared_commands.data.len = start + bytes.len;
    assert(self.prepared_commands.data.len <= self.prepared_commands.data_capacity);
    const dest: []align(@alignOf(Internal.ClearCommand)) u8 = @alignCast(
        self.prepared_commands.data[start..][0..bytes.len],
    );
    @memcpy(dest, bytes);
    self.prepared_commands.appendHeader(
        .{ .tag = .clear_screen, .offset = @intCast(start) },
        tile_bounds,
    );
}

fn prepareCommands(self: *Self, command_buffer: *const Renderer.CommandBuffer) void {
    assert(command_buffer.width == self.back_buffer.width);
    assert(command_buffer.height == self.back_buffer.height);
    const commands = command_buffer.commands.items;
    assert(commands.len >= 1);
    assert(commands[0] == .set_view);

    self.prepared_commands.headers.len = 0;
    self.prepared_commands.data.len = 0;
    self.prepared_commands.tile_bounds.len = 0;
    self.last_frame_stats = .{};
    self.frame_dropped_quad_count = 0;

    self.appendClearCommand(command_buffer.clear_color);

    var view: Renderer.View = undefined;
    var clip: Renderer.Rect = undefined;
    var pixels_per_meter: f32 = undefined;
    for (commands) |command| {
        assert(self.prepared_commands.headers.len == self.prepared_commands.tile_bounds.len);

        switch (command) {
            .clear_screen => |cc| {
                const clear_color: Color = .{ .r = cc.r, .g = cc.g, .b = cc.b, .a = 1.0 };
                const covers_back_buffer = clip.x == 0 and clip.y == 0 and
                    clip.width == self.back_buffer.width and
                    clip.height == self.back_buffer.height;
                if (covers_back_buffer) {
                    self.appendClearCommand(clear_color);
                    continue;
                }
                if (clip.width <= 0 or clip.height <= 0) continue;

                const clear_geometry = Renderer.RectangleGeometry.init(
                    @floatFromInt(clip.x),
                    @floatFromInt(clip.y),
                    @floatFromInt(clip.width),
                    @floatFromInt(clip.height),
                    0,
                    0,
                    0,
                );
                const rectangle = PreparedRectangle.init(
                    clip,
                    clear_geometry,
                    .pixel_centres,
                ) orelse continue;
                if (self.prepared_commands.headers.len >= self.prepared_commands.command_capacity) {
                    if (builtin.mode == .debug) @panic("Prepared command buffer capacity exceeded");
                    self.frame_dropped_quad_count +|= 1;
                    continue;
                }
                const tile_bounds = TileBounds.init(rectangle.bounds);
                const bytes = std.mem.asBytes(&Internal.DrawRectangleCommand{
                    .rectangle = rectangle,
                    .color = PreparedSolidColor.init(clear_color),
                });
                const start = std.mem.alignForward(
                    usize,
                    self.prepared_commands.data.len,
                    @alignOf(Internal.DrawRectangleCommand),
                );
                self.prepared_commands.data.len = start + bytes.len;
                assert(self.prepared_commands.data.len <= self.prepared_commands.data_capacity);
                const dest: []align(@alignOf(Internal.DrawRectangleCommand)) u8 = @alignCast(
                    self.prepared_commands.data[start..][0..bytes.len],
                );
                @memcpy(dest, bytes);
                self.prepared_commands.appendHeader(
                    .{ .tag = .draw_rectangle, .offset = @intCast(start) },
                    tile_bounds,
                );
            },
            .set_view => |next| {
                view = next;
                clip = next.viewport.?.clippedTo(self.back_buffer.width, self.back_buffer.height);
                pixels_per_meter = 1.0 / next.meters_per_pixel;
                continue;
            },
            .draw_rectangle => |rect| self.prepareRectangle(rect, view, pixels_per_meter, clip),
            .draw_text => |draw| {
                const strings = command_buffer.string_bytes[0..command_buffer.string_bytes_used];
                const text = strings[draw.string_offset..][0..draw.string_len];
                var lines = Renderer.TextLines.init(text, draw.config);
                var row: usize = 0;
                while (lines.next()) |line| : (row += 1) {
                    const y = draw.y + @as(f32, @floatFromInt(row)) * lines.glyph_height;
                    for (line, 0..) |character, column| {
                        if (character == ' ') continue;
                        const x = draw.x + @as(f32, @floatFromInt(column)) * lines.glyph_width;
                        const origin = monogram.glyphOrigin(character);
                        self.prepareRectangle(.{
                            .rectangle = Renderer.RectangleGeometry.init(
                                x,
                                y,
                                lines.glyph_width,
                                lines.glyph_height,
                                0,
                                0,
                                0,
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
                        }, view, pixels_per_meter, clip);
                    }
                }
            },
        }
    }
    self.last_frame_stats.draw_call_count = self.last_frame_stats.quad_count;
}

fn prepareRectangle(
    self: *Self,
    rect: Renderer.DrawRectangleCommand,
    view: Renderer.View,
    pixels_per_meter: f32,
    clip: Renderer.Rect,
) void {
    const world = rect.rectangle;
    const viewport = view.viewport.?;
    const screen: Renderer.RectangleGeometry = .{
        .origin_x = (world.origin_x - view.camera_x) * pixels_per_meter + viewport.centerX(),
        .origin_y = (world.origin_y - view.camera_y) * pixels_per_meter + viewport.centerY(),
        .width = world.width * pixels_per_meter,
        .height = world.height * pixels_per_meter,
        .right_x = world.right_x,
        .right_y = world.right_y,
    };
    const axis_aligned = screen.right_x == 1 and screen.right_y == 0;
    var rounding: PreparedRectangle.BoundsRounding = .outward;
    if (rect.texture == null and axis_aligned) rounding = .pixel_centres;
    const rectangle = PreparedRectangle.init(clip, screen, rounding) orelse return;

    const tile_bounds = TileBounds.init(rectangle.bounds);
    var header: PreparedCommandBuffer.Header = undefined;

    if (rect.texture) |handle| {
        @setFloatMode(.optimized);
        const texture = self.textureView(handle, rect.source_rect) orelse return;
        assert(rectangle.width > 0);
        assert(rectangle.height > 0);
        const texels_per_pixel_x = @as(f32, @floatFromInt(texture.width)) / rectangle.width;
        const texels_per_pixel_y = @as(f32, @floatFromInt(texture.height)) / rectangle.height;
        // Subpixel dimensions can overflow the sampling scale even
        // with finite geometry. Such draws are defined as no-ops.
        if (!std.math.isFinite(texels_per_pixel_x) or !std.math.isFinite(texels_per_pixel_y)) return;
        if (self.last_frame_stats.quad_count >= self.draw_count_max or
            self.prepared_commands.headers.len >= self.prepared_commands.command_capacity)
        {
            if (builtin.mode == .debug) @panic("Draw command capacity exceeded");
            self.frame_dropped_quad_count +|= 1;
            return;
        }
        if (axis_aligned and rect.tint_srgb == null and !rect.flip_x and !rect.flip_y) {
            const bytes = std.mem.asBytes(&Internal.DrawSpriteCommand{
                .rectangle = PreparedSprite.fromRectangle(rectangle),
                .texture = texture,
                .texels_per_pixel_x = texels_per_pixel_x,
                .texels_per_pixel_y = texels_per_pixel_y,
            });
            const start = std.mem.alignForward(
                usize,
                self.prepared_commands.data.len,
                @alignOf(Internal.DrawSpriteCommand),
            );
            self.prepared_commands.data.len = start + bytes.len;
            assert(self.prepared_commands.data.len <= self.prepared_commands.data_capacity);
            const dest: []align(@alignOf(Internal.DrawSpriteCommand)) u8 = @alignCast(
                self.prepared_commands.data[start..][0..bytes.len],
            );
            @memcpy(dest, bytes);
            header = .{ .tag = switch (rect.filter) {
                .bilinear => .draw_sprite_bilinear,
                .nearest => .draw_sprite_nearest,
            }, .offset = @intCast(start) };
        } else {
            const bytes = std.mem.asBytes(&Internal.DrawTexturedRectangleCommand{
                .rectangle = rectangle,
                .texture = texture,
                .texels_per_pixel_x = texels_per_pixel_x,
                .texels_per_pixel_y = texels_per_pixel_y,
                .tint = LinearColor.init(rect.tint_srgb orelse .white),
                .flip_x = rect.flip_x,
                .flip_y = rect.flip_y,
            });
            const start = std.mem.alignForward(
                usize,
                self.prepared_commands.data.len,
                @alignOf(Internal.DrawTexturedRectangleCommand),
            );
            self.prepared_commands.data.len = start + bytes.len;
            assert(self.prepared_commands.data.len <= self.prepared_commands.data_capacity);
            const dest: []align(@alignOf(Internal.DrawTexturedRectangleCommand)) u8 = @alignCast(
                self.prepared_commands.data[start..][0..bytes.len],
            );
            @memcpy(dest, bytes);
            header = .{ .tag = switch (rect.filter) {
                .bilinear => .draw_textured_rectangle_bilinear,
                .nearest => .draw_textured_rectangle_nearest,
            }, .offset = @intCast(start) };
        }
    } else {
        if (self.last_frame_stats.quad_count >= self.draw_count_max or
            self.prepared_commands.headers.len >= self.prepared_commands.command_capacity)
        {
            if (builtin.mode == .debug) @panic("Draw command capacity exceeded");
            self.frame_dropped_quad_count +|= 1;
            return;
        }
        const colour = if (rect.tint_srgb) |tint| tint else Color.magenta;
        const bytes = std.mem.asBytes(&Internal.DrawRectangleCommand{
            .rectangle = rectangle,
            .color = PreparedSolidColor.init(colour),
        });
        const start = std.mem.alignForward(
            usize,
            self.prepared_commands.data.len,
            @alignOf(Internal.DrawRectangleCommand),
        );
        self.prepared_commands.data.len = start + bytes.len;
        assert(self.prepared_commands.data.len <= self.prepared_commands.data_capacity);
        const dest: []align(@alignOf(Internal.DrawRectangleCommand)) u8 = @alignCast(
            self.prepared_commands.data[start..][0..bytes.len],
        );
        @memcpy(dest, bytes);
        header = .{ .tag = .draw_rectangle, .offset = @intCast(start) };
    }
    self.prepared_commands.appendHeader(header, tile_bounds);
    self.last_frame_stats.quad_count += 1;
}

/// Render and copy one tile using private stack scratch. Tile IDs are zero-based
/// column/row coordinates; shared command data stays in screen space. Keep headers,
/// payloads and referenced textures immutable and alive until all tile calls finish.
pub fn renderTile(
    back_buffer: FrameBuffer,
    tile_id: struct { x: usize, y: usize },
    headers: []const PreparedCommandBuffer.Header,
    command_data: []align(PreparedCommandBuffer.data_alignment) const u8,
) void {
    const tile_x: f32 = @floatFromInt(tile_id.x * render_tile_size);
    const tile_y: f32 = @floatFromInt(tile_id.y * render_tile_size);
    const tile_bounds: AABB = .{
        .min_x = tile_x,
        .max_x = @as(f32, @floatFromInt((tile_id.x + 1) * render_tile_size)),
        .min_y = tile_y,
        .max_y = @as(f32, @floatFromInt((tile_id.y + 1) * render_tile_size)),
    };
    const range = clipped(
        .{ .width = back_buffer.width, .height = back_buffer.height },
        tile_bounds.min_x,
        tile_bounds.min_y,
        tile_bounds.max_x,
        tile_bounds.max_y,
    ) orelse unreachable;

    const x_min: usize = @intFromFloat(range.min_x);
    const y_min: usize = @intFromFloat(range.min_y);
    const x_max: usize = @intFromFloat(range.max_x);
    const y_max: usize = @intFromFloat(range.max_y);

    const destination_pixels = back_buffer.pixels();
    const copy_width = x_max - x_min;
    if (headers.len == 1 and headers[0].tag == .clear_screen) {
        const trace = profile.begin(.renderer_clear);
        defer profile.end(trace);
        const cc = readClearCommand(headers[0], command_data);
        for (y_min..y_max) |y| {
            const start = y * @as(usize, back_buffer.width) + x_min;
            @memset(destination_pixels[start..][0..copy_width], cc.color);
        }
        return;
    }

    var tile_pixels: Tile align(tile_alignment) = undefined;
    for (headers) |header| {
        switch (header.tag) {
            .clear_screen => {
                const trace = profile.begin(.renderer_clear);
                defer profile.end(trace);
                const cc = readClearCommand(header, command_data);
                @memset(&tile_pixels, cc.color);
            },
            .draw_rectangle => {
                const size = @sizeOf(Internal.DrawRectangleCommand);
                assert(command_data.len >= header.offset);
                assert(command_data.len - header.offset >= size);
                const rect: *const Internal.DrawRectangleCommand = @ptrCast(@alignCast(command_data[header.offset..][0..size]));
                const rectangle = rect.rectangle.forTile(tile_x, tile_y) orelse continue;
                drawRectangle(&tile_pixels, rectangle, rect.color);
            },
            inline .draw_sprite_bilinear, .draw_sprite_nearest => |tag| {
                const size = @sizeOf(Internal.DrawSpriteCommand);
                assert(command_data.len >= header.offset);
                assert(command_data.len - header.offset >= size);
                const sprite: *const Internal.DrawSpriteCommand = @ptrCast(@alignCast(command_data[header.offset..][0..size]));
                const rectangle = sprite.rectangle.forTile(tile_x, tile_y) orelse continue;
                const filter: Renderer.TextureFilter = if (tag == .draw_sprite_nearest) .nearest else .bilinear;
                drawSprite(filter, &tile_pixels, rectangle, sprite.texture, sprite.texels_per_pixel_x, sprite.texels_per_pixel_y);
            },
            inline .draw_textured_rectangle_bilinear, .draw_textured_rectangle_nearest => |tag| {
                const size = @sizeOf(Internal.DrawTexturedRectangleCommand);
                assert(command_data.len >= header.offset);
                assert(command_data.len - header.offset >= size);
                const trect: *const Internal.DrawTexturedRectangleCommand = @ptrCast(@alignCast(command_data[header.offset..][0..size]));
                const rectangle = trect.rectangle.forTile(tile_x, tile_y) orelse continue;
                const filter: Renderer.TextureFilter = if (tag == .draw_textured_rectangle_nearest) .nearest else .bilinear;
                drawTexturedRectangle(
                    filter,
                    &tile_pixels,
                    rectangle,
                    trect.texture,
                    trect.texels_per_pixel_x,
                    trect.texels_per_pixel_y,
                    trect.tint,
                    trect.flip_x,
                    trect.flip_y,
                );
            },
        }
    }

    // Tile rows and framebuffer rows have different strides.
    const copy_trace = profile.begin(.renderer_copy);
    defer profile.end(copy_trace);
    for (y_min..y_max, 0..) |destination_y, source_y| {
        const source_start = source_y * render_tile_size;
        const destination_start = destination_y * @as(usize, back_buffer.width) + x_min;
        @memcpy(
            destination_pixels[destination_start..][0..copy_width],
            tile_pixels[source_start..][0..copy_width],
        );
    }
}

pub fn endDrawing2D(
    self: *Self,
    arena: std.mem.Allocator,
    command_buffer: *Renderer.CommandBuffer,
) Renderer.FrameReport {
    self.renderCommands(arena, command_buffer);
    var presented = false;
    if (self.platform) |platform| {
        const trace = profile.begin(.present);
        defer profile.end(trace);
        platform.softwarePresent(&self.back_buffer);
        presented = true;
    }
    return .{
        .presented = presented,
        .dropped_quad_count = command_buffer.dropped_quad_count +| self.frame_dropped_quad_count,
        .dropped_text_byte_count = command_buffer.dropped_text_byte_count,
    };
}

fn renderCommands(self: *Self, arena: std.mem.Allocator, command_buffer: *Renderer.CommandBuffer) void {
    defer command_buffer.string_bytes_used = 0;
    const frame_trace = profile.begin(.renderer_end);
    defer profile.end(frame_trace);
    const prepare_trace = profile.begin(.renderer_prepare);
    self.prepareCommands(command_buffer);
    profile.end(prepare_trace);

    if (self.prepared_commands.headers.len == 1 and self.prepared_commands.headers[0].tag == .clear_screen) {
        const trace = profile.begin(.renderer_clear);
        defer profile.end(trace);
        const cc = readClearCommand(self.prepared_commands.headers[0], self.prepared_commands.data);
        @memset(self.back_buffer.pixels(), cc.color);
        return;
    }

    const rows = @divFloor((self.back_buffer.height + render_tile_size - 1), render_tile_size);
    const cols = @divFloor((self.back_buffer.width + render_tile_size - 1), render_tile_size);
    const bin_trace = profile.begin(.renderer_bin);
    const bins = self.prepared_commands.bin(cols, rows, arena) catch @panic("Frame allocator exhausted while binning commands");
    profile.end(bin_trace);

    if (self.workers.thread_count != 0) {
        const publish_trace = profile.begin(.renderer_publish);
        self.workers.begin(rows * cols);
        for (0..rows * cols) |tile| {
            self.workers.submit(.{
                .back_buffer = self.back_buffer,
                .tile_id = .{ .x = tile % cols, .y = tile / cols },
                .headers = bins.headers[bins.offsets[tile]..bins.offsets[tile + 1]],
                .command_data = self.prepared_commands.data,
            });
            // Start workers promptly, then amortize wakeups across small batches.
            if (tile % 16 == 0) self.workers.notify();
        }
        profile.end(publish_trace);
        self.workers.finish();
        return;
    }

    for (0..rows) |row| {
        for (0..cols) |col| {
            const tile = row * cols + col;
            const commands = bins.headers[bins.offsets[tile]..bins.offsets[tile + 1]];
            renderTile(self.back_buffer, .{ .x = col, .y = row }, commands, self.prepared_commands.data);
        }
    }
}

fn isFallbackTexture(self: *const Self, texture: Renderer.TexturePremultipliedSRGB) bool {
    const index: u32 = @backingInt(texture);
    if (texture == .missing_texture or index >= self.head) return true;
    return self.texture_states[index] != .owned;
}

fn textureAt(self: *const Self, texture: Renderer.TexturePremultipliedSRGB) Bitmap {
    if (self.isFallbackTexture(texture)) return self.textures[0];
    return self.textures[@backingInt(texture)];
}

fn textureView(
    self: *const Self,
    texture: Renderer.TexturePremultipliedSRGB,
    source_rect: ?Renderer.Rect,
) ?TextureView {
    const bitmap = self.textureAt(texture);
    const rect = source_rect orelse return .full(bitmap);
    if (self.isFallbackTexture(texture)) return .full(bitmap);
    if (rect.x < 0 or rect.y < 0 or rect.width <= 0 or rect.height <= 0) return null;
    if (rect.right() > bitmap.width or rect.bottom() > bitmap.height) return null;

    const width: u16 = @intCast(rect.width);
    const height: u16 = @intCast(rect.height);
    const start = @as(usize, @intCast(rect.y)) * bitmap.width + @as(usize, @intCast(rect.x));
    const len = @as(usize, height - 1) * bitmap.width + width;
    return .{
        .pixels = bitmap.pixels[start..][0..len],
        .width = width,
        .height = height,
        .stride = bitmap.width,
    };
}

pub fn createTexturePremultipliedSRGB(
    self: *Self,
    gpa: std.mem.Allocator,
    bitmap: Bitmap,
) error{ InvalidTexture, TextureTableFull, OutOfMemory }!Renderer.TexturePremultipliedSRGB {
    assert(self.head >= 1);
    assert(self.head <= self.textures.len);
    if (bitmap.width == 0 or bitmap.height == 0) return error.InvalidTexture;
    const pixel_count: usize = @as(usize, bitmap.width) * bitmap.height;
    if (bitmap.pixels.len < pixel_count) return error.InvalidTexture;
    if (self.head >= self.textures.len) {
        std.log.err("Texture slots full", .{});
        return error.TextureTableFull;
    }

    const copied_pixels = try gpa.dupe(u32, bitmap.pixels[0..pixel_count]);
    const slot_index = self.head;
    assert(self.texture_states[slot_index] == .empty);
    self.textures[slot_index] = .{
        .width = bitmap.width,
        .height = bitmap.height,
        .pixels = copied_pixels,
    };
    self.texture_states[slot_index] = .owned;
    self.head += 1;

    const handle: Renderer.TexturePremultipliedSRGB = @fromBackingInt(slot_index);
    assert(handle != .missing_texture);
    return handle;
}

fn reservePlaceholderSlot(self: *Self) Renderer.TexturePremultipliedSRGB {
    assert(self.head >= 1);
    assert(self.head <= self.textures.len);
    if (self.head >= self.textures.len) return .missing_texture;

    const slot_index = self.head;
    assert(self.texture_states[slot_index] == .empty);
    self.textures[slot_index] = self.textures[0];
    self.texture_states[slot_index] = .placeholder;
    self.head += 1;
    const handle: Renderer.TexturePremultipliedSRGB = @fromBackingInt(slot_index);
    assert(handle != .missing_texture);
    return handle;
}

pub fn loadTexturePremultipliedSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    file_path: []const u8,
) Renderer.TexturePremultipliedSRGB {
    assert(self.head >= 1);
    assert(self.head <= self.textures.len);
    if (self.head >= self.textures.len) {
        std.log.err("Texture slots full", .{});
        return .missing_texture;
    }

    const bitmap = Bitmap.loadFromFile(io, gpa, arena, file_path) orelse {
        return self.reservePlaceholderSlot();
    };
    assert(bitmap.width > 0);
    assert(bitmap.height > 0);
    const slot_index = self.head;
    assert(self.texture_states[slot_index] == .empty);
    self.textures[slot_index] = bitmap;
    self.texture_states[slot_index] = .owned;
    self.head += 1;
    return @fromBackingInt(slot_index);
}

fn validateMutableTextureSlot(
    self: *const Self,
    handle: Renderer.TexturePremultipliedSRGB,
) error{InvalidTextureHandle}!usize {
    const slot_index: u32 = @backingInt(handle);
    if (handle == .missing_texture or slot_index == 0 or slot_index >= self.head) {
        return error.InvalidTextureHandle;
    }
    assert(self.texture_states[slot_index] == .owned or
        self.texture_states[slot_index] == .placeholder);
    return @intCast(slot_index);
}

pub fn replaceTexturePremultipliedSRGB(
    self: *Self,
    gpa: std.mem.Allocator,
    handle: Renderer.TexturePremultipliedSRGB,
    bitmap: Bitmap,
) error{ InvalidTextureHandle, InvalidTexture, OutOfMemory }!void {
    const slot_index = try self.validateMutableTextureSlot(handle);
    if (bitmap.width == 0 or bitmap.height == 0) return error.InvalidTexture;
    const pixel_count: usize = @as(usize, bitmap.width) * bitmap.height;
    if (bitmap.pixels.len < pixel_count) return error.InvalidTexture;

    const copied_pixels = try gpa.dupe(u32, bitmap.pixels[0..pixel_count]);
    if (self.texture_states[slot_index] == .owned) {
        gpa.free(self.textures[slot_index].pixels);
    }
    self.textures[slot_index] = .{
        .width = bitmap.width,
        .height = bitmap.height,
        .pixels = copied_pixels,
    };
    self.texture_states[slot_index] = .owned;
}

pub fn reloadTexturePremultipliedSRGB(
    self: *Self,
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    handle: Renderer.TexturePremultipliedSRGB,
    file_path: []const u8,
) error{ InvalidTextureHandle, TextureLoadFailed }!void {
    const slot_index = try self.validateMutableTextureSlot(handle);
    const bitmap = Bitmap.loadFromFile(io, gpa, arena, file_path) orelse
        return error.TextureLoadFailed;
    assert(bitmap.width > 0);
    assert(bitmap.height > 0);
    if (self.texture_states[slot_index] == .owned) {
        gpa.free(self.textures[slot_index].pixels);
    }
    self.textures[slot_index] = bitmap;
    self.texture_states[slot_index] = .owned;
}

fn packClear(r: f32, g: f32, b: f32) u32 {
    const red: u8 = @truncate(@as(u32, @intFromFloat(@round(r * 255.0))));
    const green: u8 = @truncate(@as(u32, @intFromFloat(@round(g * 255.0))));
    const blue: u8 = @truncate(@as(u32, @intFromFloat(@round(b * 255.0))));
    return (@as(u32, red) << 16) | (@as(u32, green) << 8) | blue;
}

fn readClearCommand(header: PreparedCommandBuffer.Header, command_data: []align(PreparedCommandBuffer.data_alignment) const u8) *const Internal.ClearCommand {
    assert(header.tag == .clear_screen);
    const size = @sizeOf(Internal.ClearCommand);
    assert(command_data.len >= header.offset);
    assert(command_data.len - header.offset >= size);
    return @ptrCast(@alignCast(command_data[header.offset..][0..size]));
}

fn clipped(rect: Renderer.Rect, left: f32, top: f32, right: f32, bottom: f32) ?AABB {
    @setFloatMode(.optimized);
    // Keep offscreen coordinates in floating point until the intersection
    // bounds them to the framebuffer; finite inputs can be larger than i64.
    const bounds: AABB = .{
        .min_x = @max(left, @as(f32, @floatFromInt(rect.x))),
        .min_y = @max(top, @as(f32, @floatFromInt(rect.y))),
        .max_x = @min(right, @as(f32, @floatFromInt(rect.right()))),
        .max_y = @min(bottom, @as(f32, @floatFromInt(rect.bottom()))),
    };
    if (bounds.max_x <= bounds.min_x or bounds.max_y <= bounds.min_y) return null;
    return bounds;
}

/// Unrotated sprite geometry needs no stored basis or bounds-rounding mode.
const PreparedSprite = struct {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    bounds: AABB,

    fn fromRectangle(rectangle: PreparedRectangle) PreparedSprite {
        assert(rectangle.right_x == 1 and rectangle.right_y == 0);
        return .{
            .x = rectangle.x,
            .y = rectangle.y,
            .width = rectangle.width,
            .height = rectangle.height,
            .bounds = rectangle.bounds,
        };
    }

    fn forTile(self: PreparedSprite, tile_x: f32, tile_y: f32) ?PreparedSprite {
        var sprite = self;
        sprite.x -= tile_x;
        sprite.y -= tile_y;
        sprite.bounds = clipped(
            .{ .width = render_tile_size, .height = render_tile_size },
            self.bounds.min_x - tile_x,
            self.bounds.min_y - tile_y,
            self.bounds.max_x - tile_x,
            self.bounds.max_y - tile_y,
        ) orelse return null;
        return sprite;
    }
};

/// Rectangle geometry in framebuffer pixels, clipped to the preparation target.
const PreparedRectangle = struct {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    right_x: f32,
    right_y: f32,

    bounds: AABB,
    bounds_rounding: BoundsRounding,

    const BoundsRounding = enum { pixel_centres, outward };
    const Coverage = enum { outside, full, partial };
    const LocalPosition = struct { x: f32, y: f32 };

    /// Convert transformed geometry into clipped pixel bounds. The camera's
    /// translation/scale (and, for a rotated view, basis rotation) happens first.
    fn init(viewport: Renderer.Rect, geometry: Renderer.RectangleGeometry, rounding: BoundsRounding) ?PreparedRectangle {
        // World geometry was validated when recorded. Only conversion overflow
        // needs checking here, before clipping or converting bounds to integers.
        // Match construction's rounding headroom for the scaled corner arithmetic.
        const coordinate_bound = @abs(geometry.origin_x) + @abs(geometry.origin_y) +
            @abs(geometry.width) + @abs(geometry.height);
        if (!std.math.isFinite(coordinate_bound * 2.0)) @panic("Rectangle exceeds screen coordinate range");
        if (geometry.width <= 0 or geometry.height <= 0) return null;
        assert(rounding != .pixel_centres or (geometry.right_x == 1 and geometry.right_y == 0));
        const raw = geometry.bounds();
        // At zero rotation, solve x <= i + 0.5 < x + width once at the bounds.
        // Otherwise include candidate pixels and reject uncovered centres below.
        const left = if (rounding == .pixel_centres) @ceil(raw.min_x - 0.5) else @floor(raw.min_x);
        const top = if (rounding == .pixel_centres) @ceil(raw.min_y - 0.5) else @floor(raw.min_y);
        const right = if (rounding == .pixel_centres) @ceil(raw.max_x - 0.5) else @ceil(raw.max_x);
        const bottom = if (rounding == .pixel_centres) @ceil(raw.max_y - 0.5) else @ceil(raw.max_y);
        return .{
            .x = geometry.origin_x,
            .y = geometry.origin_y,
            .width = geometry.width,
            .height = geometry.height,
            .right_x = geometry.right_x,
            .right_y = geometry.right_y,
            .bounds = clipped(viewport, left, top, right, bottom) orelse return null,
            .bounds_rounding = rounding,
        };
    }

    fn forTile(self: PreparedRectangle, tile_x: f32, tile_y: f32) ?PreparedRectangle {
        var rectangle = self;
        rectangle.x -= tile_x;
        rectangle.y -= tile_y;
        // Clip only the raster bounds; preserve geometry size and orientation for sampling.
        rectangle.bounds = clipped(
            .{ .width = render_tile_size, .height = render_tile_size },
            self.bounds.min_x - tile_x,
            self.bounds.min_y - tile_y,
            self.bounds.max_x - tile_x,
            self.bounds.max_y - tile_y,
        ) orelse return null;
        return rectangle;
    }

    fn localPosition(self: PreparedRectangle, pixel_x: f32, pixel_y: f32) LocalPosition {
        @setFloatMode(.optimized);
        const translated_x = pixel_x - self.x;
        const translated_y = pixel_y - self.y;
        return .{
            .x = translated_x * self.right_x + translated_y * self.right_y,
            .y = translated_x * -self.right_y + translated_y * self.right_x,
        };
    }

    /// Classify the clipped raster region's sample centres, not its pixel edges.
    /// A separating rectangle-local axis proves rejection; four outside corners
    /// alone do not, since the region can contain or cross the rectangle.
    fn classifyCoverage(self: PreparedRectangle) Coverage {
        assert(self.bounds.min_x < self.bounds.max_x);
        assert(self.bounds.min_y < self.bounds.max_y);
        const left = self.bounds.min_x + 0.5;
        const top = self.bounds.min_y + 0.5;
        const right = self.bounds.max_x - 0.5;
        const bottom = self.bounds.max_y - 0.5;
        const a = self.localPosition(left, top);
        const b = self.localPosition(right, top);
        const c = self.localPosition(left, bottom);
        const d = self.localPosition(right, bottom);
        const min_x = @min(a.x, b.x, c.x, d.x);
        const min_y = @min(a.y, b.y, c.y, d.y);
        const max_x = @max(a.x, b.x, c.x, d.x);
        const max_y = @max(a.y, b.y, c.y, d.y);

        if (max_x < 0 or min_x >= self.width) return .outside;
        if (max_y < 0 or min_y >= self.height) return .outside;
        // Keep samples exactly on an edge on the per-pixel coverage path.
        if (min_x > 0 and max_x < self.width and min_y > 0 and max_y < self.height) return .full;
        return .partial;
    }

    fn coveredPosition(self: PreparedRectangle, pixel_x: f32, pixel_y: f32) ?LocalPosition {
        const local = self.localPosition(pixel_x, pixel_y);

        // Test half-open geometry before scaling to texels. For a 31-pixel
        // texture drawn 7 pixels wide, f32 can round 7 * (31 / 7) below 31
        // and incorrectly admit the ending edge if coverage is tested afterward.
        if (local.x < 0 or local.x >= self.width) return null;
        if (local.y < 0 or local.y >= self.height) return null;
        return local;
    }
};

fn fillSolidRows(pixels: *align(tile_alignment) Tile, bounds: AABB, packed_color: u32) void {
    const x_min: usize = @intFromFloat(bounds.min_x);
    const y_min: usize = @intFromFloat(bounds.min_y);
    const x_max: usize = @intFromFloat(bounds.max_x);
    const y_max: usize = @intFromFloat(bounds.max_y);
    assert(x_min < x_max and x_max <= render_tile_size);
    assert(y_min < y_max and y_max <= render_tile_size);

    // Explicit chunks keep long fills simple when inlined with the other tile
    // kernels; a generic row memset generated costly per-row stack restores.
    if (x_max - x_min < rectangle_lanes) {
        for (y_min..y_max) |y| {
            const offset = y * render_tile_size;
            @memset(pixels[offset + x_min .. offset + x_max], packed_color);
        }
        return;
    }

    const color: LaneU32 = @splat(packed_color);
    for (y_min..y_max) |y| {
        const row = pixels[y * render_tile_size ..][0..render_tile_size];
        var x = x_min;
        while (x + rectangle_lanes <= x_max) : (x += rectangle_lanes) {
            row[x..][0..rectangle_lanes].* = color;
        }
        // Repeating an opaque store is harmless. Keep the tail inside the span.
        if (x < x_max) row[x_max - rectangle_lanes ..][0..rectangle_lanes].* = color;
    }
}

/// Rasterize prepared geometry with the selected texture filter and optional tint.
fn drawTexturedRectangle(
    comptime filter: Renderer.TextureFilter,
    pixels: *align(tile_alignment) Tile,
    rectangle: PreparedRectangle,
    texture: TextureView,
    texels_per_pixel_x: f32,
    texels_per_pixel_y: f32,
    tint: LinearColor,
    flip_x: bool,
    flip_y: bool,
) void {
    @setFloatMode(.optimized);
    const trace = profile.begin(.renderer_draw_textured_rectangle);
    defer profile.end(trace);
    assert(rectangle.width > 0);
    assert(rectangle.height > 0);
    if (texture.width == 0 or texture.height == 0) return;
    if (!std.math.isFinite(texels_per_pixel_x) or !std.math.isFinite(texels_per_pixel_y)) return;

    switch (rectangle.classifyCoverage()) {
        .outside => return,
        .full => drawTexturedRectanglePixels(
            filter,
            true,
            pixels,
            rectangle,
            texture,
            texels_per_pixel_x,
            texels_per_pixel_y,
            tint,
            flip_x,
            flip_y,
        ),
        .partial => drawTexturedRectanglePixels(
            filter,
            false,
            pixels,
            rectangle,
            texture,
            texels_per_pixel_x,
            texels_per_pixel_y,
            tint,
            flip_x,
            flip_y,
        ),
    }
}

const textured_rectangle_lanes = 4;
const TexturedF32 = @Vector(textured_rectangle_lanes, f32);
const TexturedU32 = @Vector(textured_rectangle_lanes, u32);
const TexturedShift = @Vector(textured_rectangle_lanes, u5);
const TexturedMask = @Vector(textured_rectangle_lanes, bool);

comptime {
    assert(textured_rectangle_lanes > 0 and textured_rectangle_lanes <= render_tile_size);
}

// @TODO(adi): Skip bilinear filtering for pixel-aligned 1:1 draws.
// @TODO(adi): Cache X sampling coordinates for axis-aligned tinted rectangles.
// @TODO(adi): Reuse horizontally filtered texture rows when upscaling.
// @TODO(adi): Skip destination reads and blending for fully covered opaque chunks.
// @TODO(adi): Recheck lane counts after these changes using the sprite and text workloads.
fn drawTexturedRectanglePixels(
    comptime filter: Renderer.TextureFilter,
    comptime fully_covered: bool,
    pixels: *align(tile_alignment) Tile,
    rectangle: PreparedRectangle,
    texture: TextureView,
    texels_per_pixel_x: f32,
    texels_per_pixel_y: f32,
    tint: LinearColor,
    flip_x: bool,
    flip_y: bool,
) void {
    @setFloatMode(.optimized);

    const bounds = rectangle.bounds;
    const x_min: usize = @intFromFloat(bounds.min_x);
    const y_min: usize = @intFromFloat(bounds.min_y);
    const x_max: usize = @intFromFloat(bounds.max_x);
    const y_max: usize = @intFromFloat(bounds.max_y);

    assert(x_min < x_max and x_max <= render_tile_size);
    assert(y_min < y_max and y_max <= render_tile_size);

    const zero: TexturedF32 = @splat(0);
    const half: TexturedF32 = @splat(0.5);
    const origin_x: TexturedF32 = @splat(rectangle.x);
    const width: TexturedF32 = @splat(rectangle.width);
    const height: TexturedF32 = @splat(rectangle.height);
    const right_x: TexturedF32 = @splat(rectangle.right_x);
    const right_y: TexturedF32 = @splat(rectangle.right_y);
    const negative_right_y: TexturedF32 = @splat(-rectangle.right_y);
    const x_high: TexturedU32 = @splat(@intCast(x_max));

    for (y_min..y_max) |j| {
        const pixel_y = @as(f32, @floatFromInt(j)) + 0.5;
        const row = pixels[j * render_tile_size ..][0..render_tile_size];
        const translated_y: TexturedF32 = @splat(pixel_y - rectangle.y);
        const row_local_x = translated_y * right_y;
        const row_local_y = translated_y * right_x;
        var x = x_min;
        while (x + textured_rectangle_lanes <= x_max) : (x += textured_rectangle_lanes) {
            const lane_x = @as(TexturedU32, @splat(@intCast(x))) +
                std.simd.iota(u32, textured_rectangle_lanes);
            const pixel_x = @as(TexturedF32, @floatFromInt(lane_x)) + half;
            const translated_x = pixel_x - origin_x;
            const local_x = translated_x * right_x + row_local_x;
            const local_y = translated_x * negative_right_y + row_local_y;
            var mask: TexturedMask = @splat(true);
            if (!fully_covered) {
                const outside = (local_x < zero) | (local_x >= width) |
                    (local_y < zero) | (local_y >= height);
                mask = ~outside;
            }
            const sample_x = if (flip_x) width - local_x else local_x;
            const sample_y = if (flip_y) height - local_y else local_y;
            drawTexturedRectangleChunk(
                filter,
                row,
                x,
                mask,
                sample_x,
                sample_y,
                texture,
                texels_per_pixel_x,
                texels_per_pixel_y,
                tint,
            );
        }
        while (x < x_max) : (x += textured_rectangle_lanes) {
            // Slide the last chunk into the row; exclude lanes already blended.
            const start = @min(x, render_tile_size - textured_rectangle_lanes);
            const lane_x = @as(TexturedU32, @splat(@intCast(start))) +
                std.simd.iota(u32, textured_rectangle_lanes);
            var mask = (lane_x >= @as(TexturedU32, @splat(@intCast(x)))) & (lane_x < x_high);
            const pixel_x = @as(TexturedF32, @floatFromInt(lane_x)) + half;
            const translated_x = pixel_x - origin_x;
            const local_x = translated_x * right_x + row_local_x;
            const local_y = translated_x * negative_right_y + row_local_y;
            if (!fully_covered) {
                const outside = (local_x < zero) | (local_x >= width) |
                    (local_y < zero) | (local_y >= height);
                mask &= ~outside;
            }
            const sample_x = if (flip_x) width - local_x else local_x;
            const sample_y = if (flip_y) height - local_y else local_y;
            drawTexturedRectangleChunk(
                filter,
                row,
                start,
                mask,
                sample_x,
                sample_y,
                texture,
                texels_per_pixel_x,
                texels_per_pixel_y,
                tint,
            );
        }
    }
}

inline fn drawTexturedRectangleChunk(
    comptime filter: Renderer.TextureFilter,
    row: *align(@alignOf(u32)) [render_tile_size]u32,
    x: usize,
    covered: TexturedMask,
    local_x: TexturedF32,
    local_y: TexturedF32,
    texture: TextureView,
    texels_per_pixel_x: f32,
    texels_per_pixel_y: f32,
    tint: LinearColor,
) void {
    @setFloatMode(.optimized);
    var mask = covered;
    if (!@reduce(.Or, mask)) return;

    const zero: TexturedF32 = @splat(0);
    const half: TexturedF32 = @splat(0.5);
    const one: TexturedF32 = @splat(1);
    const scale_x: TexturedF32 = @splat(texels_per_pixel_x);
    const scale_y: TexturedF32 = @splat(texels_per_pixel_y);
    const texture_max_x: TexturedF32 = @splat(@floatFromInt(texture.width - 1));
    const texture_max_y: TexturedF32 = @splat(@floatFromInt(texture.height - 1));
    const texture_stride: TexturedU32 = @splat(texture.stride);
    const channel: TexturedU32 = @splat(255);
    const shift_g: TexturedShift = @splat(8);
    const shift_r: TexturedShift = @splat(16);
    const shift_a: TexturedShift = @splat(24);
    const alpha_scale: TexturedF32 = @splat(1.0 / 255.0);
    const tint_r: TexturedF32 = @splat(tint.r);
    const tint_g: TexturedF32 = @splat(tint.g);
    const tint_b: TexturedF32 = @splat(tint.b);
    const tint_a: TexturedF32 = @splat(tint.a);

    // Scale directly to texels: for a native-size 127-pixel texture,
    // (87.5 / 127) * 127 can drift whereas 87.5 * (127 / 127) does not.
    // Inactive lanes also gather texels. Zero their coordinates before scaling.
    const scaled_x = @select(f32, mask, local_x, zero) * scale_x;
    const scaled_y = @select(f32, mask, local_y, zero) * scale_y;
    var source_a: TexturedF32 = undefined;
    var source_r: TexturedF32 = undefined;
    var source_g: TexturedF32 = undefined;
    var source_b: TexturedF32 = undefined;
    if (filter == .nearest) {
        // Truncating the clamped coordinate selects the texel containing the sample.
        const texel_x: TexturedU32 = @intFromFloat(@min(@max(scaled_x, zero), texture_max_x));
        const texel_y: TexturedU32 = @intFromFloat(@min(@max(scaled_y, zero), texture_max_y));
        const indices = texel_y * texture_stride + texel_x;
        var pixel: TexturedU32 = undefined;
        inline for (0..textured_rectangle_lanes) |lane| {
            pixel[lane] = texture.pixels[indices[lane]];
        }
        source_a = @as(TexturedF32, @floatFromInt(pixel >> shift_a)) * alpha_scale * tint_a;
        mask &= source_a != zero;
        if (!@reduce(.Or, mask)) return;

        const r: TexturedF32 = @floatFromInt((pixel >> shift_r) & channel);
        const g: TexturedF32 = @floatFromInt((pixel >> shift_g) & channel);
        const b: TexturedF32 = @floatFromInt(pixel & channel);
        source_r = r * r * tint_r;
        source_g = g * g * tint_g;
        source_b = b * b * tint_b;
    } else {
        // Subtract 0.5 so integer coordinates address texel centres for interpolation.
        const texel_x = scaled_x - half;
        const texel_y = scaled_y - half;
        const raw_x0: TexturedF32 = @floor(texel_x);
        const raw_y0: TexturedF32 = @floor(texel_y);
        const raw_x1 = raw_x0 + one;
        const raw_y1 = raw_y0 + one;

        // Distance to center of pixel being sampled. texel_* is the pixel centre in texture space.
        const dx: TexturedF32 = texel_x - raw_x0;
        const dy: TexturedF32 = texel_y - raw_y0;

        const x0: TexturedU32 = @intFromFloat(@min(@max(raw_x0, zero), texture_max_x));
        const y0: TexturedU32 = @intFromFloat(@min(@max(raw_y0, zero), texture_max_y));
        const x1: TexturedU32 = @intFromFloat(@min(@max(raw_x1, zero), texture_max_x));
        const y1: TexturedU32 = @intFromFloat(@min(@max(raw_y1, zero), texture_max_y));

        // Convention: • denotes the pixel being sampled.
        // A ───── B
        // │       │
        // │   •   │
        // │       │
        // C ───── D
        const row0 = y0 * texture_stride;
        const row1 = y1 * texture_stride;
        var pixel_a: TexturedU32 = undefined;
        var pixel_b: TexturedU32 = undefined;
        var pixel_c: TexturedU32 = undefined;
        var pixel_d: TexturedU32 = undefined;
        inline for (0..textured_rectangle_lanes) |lane| {
            pixel_a[lane] = texture.pixels[row0[lane] + x0[lane]];
            pixel_b[lane] = texture.pixels[row0[lane] + x1[lane]];
            pixel_c[lane] = texture.pixels[row1[lane] + x0[lane]];
            pixel_d[lane] = texture.pixels[row1[lane] + x1[lane]];
        }

        const pixel_a_a = @as(TexturedF32, @floatFromInt(pixel_a >> shift_a)) * alpha_scale;
        const pixel_b_a = @as(TexturedF32, @floatFromInt(pixel_b >> shift_a)) * alpha_scale;
        const pixel_c_a = @as(TexturedF32, @floatFromInt(pixel_c >> shift_a)) * alpha_scale;
        const pixel_d_a = @as(TexturedF32, @floatFromInt(pixel_d >> shift_a)) * alpha_scale;
        const top_a = std.math.lerp(pixel_a_a, pixel_b_a, dx);
        const bottom_a = std.math.lerp(pixel_c_a, pixel_d_a, dx);
        source_a = std.math.lerp(top_a, bottom_a, dy) * tint_a;
        mask &= source_a != zero;
        if (!@reduce(.Or, mask)) return;

        // Gamma-2 decode in byte-squared units; the RGB /255 and final *255
        // cancel. Bitmap RGB was premultiplied before encoding.
        var pixel_a_r: TexturedF32 = @floatFromInt((pixel_a >> shift_r) & channel);
        var pixel_b_r: TexturedF32 = @floatFromInt((pixel_b >> shift_r) & channel);
        var pixel_c_r: TexturedF32 = @floatFromInt((pixel_c >> shift_r) & channel);
        var pixel_d_r: TexturedF32 = @floatFromInt((pixel_d >> shift_r) & channel);
        pixel_a_r = pixel_a_r * pixel_a_r;
        pixel_b_r = pixel_b_r * pixel_b_r;
        pixel_c_r = pixel_c_r * pixel_c_r;
        pixel_d_r = pixel_d_r * pixel_d_r;
        const top_r = std.math.lerp(pixel_a_r, pixel_b_r, dx);
        const bottom_r = std.math.lerp(pixel_c_r, pixel_d_r, dx);
        source_r = std.math.lerp(top_r, bottom_r, dy) * tint_r;

        var pixel_a_g: TexturedF32 = @floatFromInt((pixel_a >> shift_g) & channel);
        var pixel_b_g: TexturedF32 = @floatFromInt((pixel_b >> shift_g) & channel);
        var pixel_c_g: TexturedF32 = @floatFromInt((pixel_c >> shift_g) & channel);
        var pixel_d_g: TexturedF32 = @floatFromInt((pixel_d >> shift_g) & channel);
        pixel_a_g = pixel_a_g * pixel_a_g;
        pixel_b_g = pixel_b_g * pixel_b_g;
        pixel_c_g = pixel_c_g * pixel_c_g;
        pixel_d_g = pixel_d_g * pixel_d_g;
        const top_g = std.math.lerp(pixel_a_g, pixel_b_g, dx);
        const bottom_g = std.math.lerp(pixel_c_g, pixel_d_g, dx);
        source_g = std.math.lerp(top_g, bottom_g, dy) * tint_g;

        var pixel_a_b: TexturedF32 = @floatFromInt(pixel_a & channel);
        var pixel_b_b: TexturedF32 = @floatFromInt(pixel_b & channel);
        var pixel_c_b: TexturedF32 = @floatFromInt(pixel_c & channel);
        var pixel_d_b: TexturedF32 = @floatFromInt(pixel_d & channel);
        pixel_a_b = pixel_a_b * pixel_a_b;
        pixel_b_b = pixel_b_b * pixel_b_b;
        pixel_c_b = pixel_c_b * pixel_c_b;
        pixel_d_b = pixel_d_b * pixel_d_b;
        const top_b = std.math.lerp(pixel_a_b, pixel_b_b, dx);
        const bottom_b = std.math.lerp(pixel_c_b, pixel_d_b, dx);
        source_b = std.math.lerp(top_b, bottom_b, dy) * tint_b;
    }

    const destination: TexturedU32 = row[x..][0..textured_rectangle_lanes].*;
    var destination_b: TexturedF32 = @floatFromInt(destination & channel);
    var destination_g: TexturedF32 = @floatFromInt((destination >> shift_g) & channel);
    var destination_r: TexturedF32 = @floatFromInt((destination >> shift_r) & channel);

    destination_r = destination_r * destination_r;
    destination_g = destination_g * destination_g;
    destination_b = destination_b * destination_b;

    var blended_r = source_r + destination_r * (one - source_a);
    var blended_g = source_g + destination_g * (one - source_a);
    var blended_b = source_b + destination_b * (one - source_a);

    blended_r = @sqrt(blended_r);
    blended_g = @sqrt(blended_g);
    blended_b = @sqrt(blended_b);

    const final_r: TexturedU32 = @intFromFloat(@round(blended_r));
    const final_g: TexturedU32 = @intFromFloat(@round(blended_g));
    const final_b: TexturedU32 = @intFromFloat(@round(blended_b));
    const alpha_bits: TexturedU32 = @splat(0xff00_0000);
    const result = alpha_bits | ((final_r & channel) << shift_r) | ((final_g & channel) << shift_g) | (final_b & channel);
    row[x..][0..textured_rectangle_lanes].* = @select(u32, mask, result, destination);
}

const sprite_lanes = 4;
const sprite_cache_lanes = 4;
const SpriteF32 = @Vector(sprite_lanes, f32);
const SpriteU32 = @Vector(sprite_lanes, u32);
const SpriteMask = @Vector(sprite_lanes, bool);
const SpriteShift = @Vector(sprite_lanes, u5);

const SpriteColumns = struct {
    x0: [render_tile_size]u32,
    x1: [render_tile_size]u32,
    dx: [render_tile_size]f32,
};

comptime {
    assert(sprite_lanes <= render_tile_size);
    assert(sprite_cache_lanes > 0 and sprite_cache_lanes <= render_tile_size);
}

inline fn spriteTexelPosition(local: f32, scale: f32) f32 {
    @setFloatMode(if (@import("builtin").mode == .debug) .strict else .optimized);
    return local * scale - 0.5;
}

// @TODO(adi): Tighten bounds to covered pixel centers and remove SpriteColumns.covered.
// Preserve current coverage for tiny dimensions and large coordinates.
// @TODO(adi): Avoid destination loads for fully covered opaque chunks;
// preserve untouched lanes in masked tails.
// @TODO(adi): Fast path for 1:1 pixel-aligned sprites using contiguous loads.
// Copy opaque rows; blend translucent pixels without filtering.
// @TODO(adi): Benchmark adjacent texel pairs as 64-bit loads for interior spans.
// @TODO(adi): Cache horizontally filtered source rows when upscaling.
// @TODO(adi): Cache texture opacity and transparent bounds, with invalidation
// after edits. Account for bilinear filtering at transparent borders.
// @TODO(adi): Render independent tiles through a persistent worker pool,
// preserving command order within each tile.
// @TODO(adi): Benchmark native-size sprites, transparent borders, many textures,
// and strong scaling.
fn drawSprite(
    comptime filter: Renderer.TextureFilter,
    pixels: *align(tile_alignment) Tile,
    rectangle: PreparedSprite,
    texture: TextureView,
    texels_per_pixel_x: f32,
    texels_per_pixel_y: f32,
) void {
    @setFloatMode(.optimized);
    const trace = profile.begin(.renderer_draw_sprite);
    defer profile.end(trace);
    assert(rectangle.width > 0 and rectangle.height > 0);
    if (texture.width == 0 or texture.height == 0) return;
    assert(texture.width <= texture.stride);
    assert(texture.pixels.len >= @as(usize, texture.height - 1) * texture.stride + texture.width);
    // Preparation rejects nonfinite scales before recording sprite commands.
    assert(std.math.isFinite(texels_per_pixel_x));
    assert(std.math.isFinite(texels_per_pixel_y));

    var x_min: usize = @intFromFloat(rectangle.bounds.min_x);
    var y_min: usize = @intFromFloat(rectangle.bounds.min_y);
    var x_max: usize = @intFromFloat(rectangle.bounds.max_x);
    var y_max: usize = @intFromFloat(rectangle.bounds.max_y);
    assert(x_min < x_max and x_max <= render_tile_size);
    assert(y_min < y_max and y_max <= render_tile_size);

    // Trim with the same pixel-centre subtraction used by the scalar path.
    // Adding width to origin and rounding that sum can change f32 coverage.
    while (x_min < x_max) : (x_min += 1) {
        const local = @as(f32, @floatFromInt(x_min)) + 0.5 - rectangle.x;
        if (local >= 0 and local < rectangle.width) break;
    }
    while (x_min < x_max) : (x_max -= 1) {
        const local = @as(f32, @floatFromInt(x_max - 1)) + 0.5 - rectangle.x;
        if (local >= 0 and local < rectangle.width) break;
    }
    if (x_min == x_max) return;
    while (y_min < y_max) : (y_min += 1) {
        const local = @as(f32, @floatFromInt(y_min)) + 0.5 - rectangle.y;
        if (local >= 0 and local < rectangle.height) break;
    }
    while (y_min < y_max) : (y_max -= 1) {
        const local = @as(f32, @floatFromInt(y_max - 1)) + 0.5 - rectangle.y;
        if (local >= 0 and local < rectangle.height) break;
    }
    if (y_min == y_max) return;

    if (filter == .nearest) {
        const max_texture_x: f32 = @floatFromInt(texture.width - 1);
        const max_texture_y: f32 = @floatFromInt(texture.height - 1);
        var source_columns: [render_tile_size]u32 = undefined;
        for (x_min..x_max) |x| {
            const local_x = @as(f32, @floatFromInt(x)) + 0.5 - rectangle.x;
            source_columns[x] = @intFromFloat(std.math.clamp(@floor(local_x * texels_per_pixel_x), 0, max_texture_x));
        }
        for (y_min..y_max) |y| {
            const local_y = @as(f32, @floatFromInt(y)) + 0.5 - rectangle.y;
            const source_y: usize = @intFromFloat(std.math.clamp(@floor(local_y * texels_per_pixel_y), 0, max_texture_y));
            const source_row = texture.pixels[source_y * texture.stride ..][0..texture.width];
            const row = pixels[y * render_tile_size ..][0..render_tile_size];
            var x = x_min;
            while (x + sprite_lanes <= x_max) : (x += sprite_lanes) {
                var texels: SpriteU32 = undefined;
                inline for (0..sprite_lanes) |lane| {
                    texels[lane] = source_row[source_columns[x + lane]];
                }

                const channel: SpriteU32 = @splat(255);
                const alpha = texels >> @as(SpriteShift, @splat(24));
                if (@reduce(.Or, alpha) == 0) continue;
                const opaque_lanes = alpha == channel;
                if (@reduce(.And, opaque_lanes)) {
                    row[x..][0..sprite_lanes].* = texels;
                    continue;
                }

                const visible = alpha != @as(SpriteU32, @splat(0));
                const destination: SpriteU32 = row[x..][0..sprite_lanes].*;
                // Pixel fonts commonly mix opaque ink and transparent space in a span.
                if (!@reduce(.Or, visible & ~opaque_lanes)) {
                    row[x..][0..sprite_lanes].* = @select(u32, opaque_lanes, texels, destination);
                    continue;
                }

                const shift_r: SpriteShift = @splat(16);
                const shift_g: SpriteShift = @splat(8);
                const source_r: SpriteF32 = @floatFromInt((texels >> shift_r) & channel);
                const source_g: SpriteF32 = @floatFromInt((texels >> shift_g) & channel);
                const source_b: SpriteF32 = @floatFromInt(texels & channel);
                const destination_r: SpriteF32 = @floatFromInt((destination >> shift_r) & channel);
                const destination_g: SpriteF32 = @floatFromInt((destination >> shift_g) & channel);
                const destination_b: SpriteF32 = @floatFromInt(destination & channel);
                const inverse_alpha = @as(SpriteF32, @splat(1)) - @as(SpriteF32, @floatFromInt(alpha)) * @as(SpriteF32, @splat(1.0 / 255.0));
                const r: SpriteU32 = @intFromFloat(@round(@sqrt(source_r * source_r + destination_r * destination_r * inverse_alpha)));
                const g: SpriteU32 = @intFromFloat(@round(@sqrt(source_g * source_g + destination_g * destination_g * inverse_alpha)));
                const b: SpriteU32 = @intFromFloat(@round(@sqrt(source_b * source_b + destination_b * destination_b * inverse_alpha)));
                const blended = @as(SpriteU32, @splat(0xff00_0000)) | ((r & channel) << shift_r) | ((g & channel) << shift_g) | (b & channel);
                const result = @select(u32, opaque_lanes, texels, blended);
                row[x..][0..sprite_lanes].* = @select(u32, visible, result, destination);
            }

            // Only covered columns have a cached index. Finish the last 0–3 pixels individually.
            while (x < x_max) : (x += 1) {
                const texel = source_row[source_columns[x]];
                const alpha = texel >> 24;
                if (alpha == 0) continue;
                if (alpha == 255) {
                    row[x] = texel;
                    continue;
                }

                const source_r: f32 = @floatFromInt((texel >> 16) & 255);
                const source_g: f32 = @floatFromInt((texel >> 8) & 255);
                const source_b: f32 = @floatFromInt(texel & 255);
                const destination = row[x];
                const destination_r: f32 = @floatFromInt((destination >> 16) & 255);
                const destination_g: f32 = @floatFromInt((destination >> 8) & 255);
                const destination_b: f32 = @floatFromInt(destination & 255);
                const inverse_alpha = 1 - @as(f32, @floatFromInt(alpha)) * (1.0 / 255.0);
                const r: u32 = @intFromFloat(@round(@sqrt(source_r * source_r + destination_r * destination_r * inverse_alpha)));
                const g: u32 = @intFromFloat(@round(@sqrt(source_g * source_g + destination_g * destination_g * inverse_alpha)));
                const b: u32 = @intFromFloat(@round(@sqrt(source_b * source_b + destination_b * destination_b * inverse_alpha)));
                row[x] = 0xff00_0000 | ((r & 255) << 16) | ((g & 255) << 8) | (b & 255);
            }
        }
        return;
    }

    var covered_rectangle = rectangle;
    covered_rectangle.bounds.min_x = @floatFromInt(x_min);
    covered_rectangle.bounds.max_x = @floatFromInt(x_max);
    const texture_height: f32 = @floatFromInt(texture.height);
    var columns: SpriteColumns = undefined;
    prepareSpriteColumns(&columns, covered_rectangle, texture.width, texels_per_pixel_x);

    for (y_min..y_max) |y| {
        const local_y = @as(f32, @floatFromInt(y)) + 0.5 - rectangle.y;
        const texel_y = spriteTexelPosition(local_y, texels_per_pixel_y);
        const raw_y0 = @floor(texel_y);
        const y0: usize = @intFromFloat(std.math.clamp(raw_y0, 0.0, texture_height - 1));
        const y1: usize = @intFromFloat(std.math.clamp(raw_y0 + 1, 0.0, texture_height - 1));
        const dy: SpriteF32 = @splat(texel_y - raw_y0);
        const row0 = y0 * texture.stride;
        const row1 = y1 * texture.stride;
        const row = pixels[y * render_tile_size ..][0..render_tile_size];
        var x = x_min;

        while (x + sprite_lanes <= x_max) : (x += sprite_lanes) {
            const mask: SpriteMask = @splat(true);
            drawSpriteChunk(row, x, mask, texture.pixels, row0, row1, dy, &columns);
        }
        if (x < x_max) {
            const start = @min(x, render_tile_size - sprite_lanes);
            const lane_x = @as(SpriteU32, @splat(@intCast(start))) + std.simd.iota(u32, sprite_lanes);
            // Both bounds matter: the slid-back lanes must not blend twice.
            const mask = (lane_x >= @as(SpriteU32, @splat(@intCast(x)))) &
                (lane_x < @as(SpriteU32, @splat(@intCast(x_max))));
            drawSpriteChunk(row, start, mask, texture.pixels, row0, row1, dy, &columns);
        }
    }
}

fn prepareSpriteColumns(
    columns: *SpriteColumns,
    rectangle: PreparedSprite,
    texture_width: u16,
    texels_per_pixel_x: f32,
) void {
    @setFloatMode(.optimized);
    const CacheF32 = @Vector(sprite_cache_lanes, f32);
    const CacheU32 = @Vector(sprite_cache_lanes, u32);
    const x_min: usize = @intFromFloat(rectangle.bounds.min_x);
    const x_max: usize = @intFromFloat(rectangle.bounds.max_x);
    assert(x_min < x_max and x_max <= render_tile_size);
    assert(texture_width > 0);

    // Cover every column the shading kernel can load, including its shifted tail.
    const cache_min: usize = @min(x_min, render_tile_size - sprite_lanes);
    const last_chunk: usize = @min(
        x_min + ((x_max - x_min - 1) / sprite_lanes) * sprite_lanes,
        render_tile_size - sprite_lanes,
    );
    const cache_max = last_chunk + sprite_lanes;
    const low: CacheU32 = @splat(@intCast(x_min));
    const high: CacheU32 = @splat(@intCast(x_max));
    const origin: CacheF32 = @splat(rectangle.x);
    const scale: CacheF32 = @splat(texels_per_pixel_x);
    const zero: CacheF32 = @splat(0);
    const half: CacheF32 = @splat(0.5);
    const one: CacheF32 = @splat(1);
    const texture_max: CacheF32 = @splat(@floatFromInt(texture_width - 1));

    var x = cache_min;
    while (x < cache_max) : (x += sprite_cache_lanes) {
        const start: usize = @min(x, render_tile_size - sprite_cache_lanes);
        const lane_x = @as(CacheU32, @splat(@intCast(start))) + std.simd.iota(u32, sprite_cache_lanes);
        const pixel_x = @as(CacheF32, @floatFromInt(lane_x)) + half;
        const local_x = pixel_x - origin;
        const covered = (lane_x >= low) & (lane_x < high);
        const safe_local_x = @select(f32, covered, local_x, zero);
        const safe_scale = @select(f32, covered, scale, zero);
        const texel_x = sample: {
            @setFloatMode(if (@import("builtin").mode == .debug) .strict else .optimized);
            break :sample safe_local_x * safe_scale - half;
        };
        const raw_x0 = @floor(texel_x);
        const raw_x1 = raw_x0 + one;
        const x0: CacheU32 = @intFromFloat(@min(@max(raw_x0, zero), texture_max));
        const x1: CacheU32 = @intFromFloat(@min(@max(raw_x1, zero), texture_max));
        columns.x0[start..][0..sprite_cache_lanes].* = x0;
        columns.x1[start..][0..sprite_cache_lanes].* = x1;
        columns.dx[start..][0..sprite_cache_lanes].* = @select(f32, covered, texel_x - raw_x0, zero);
    }
}

fn drawSpriteChunk(
    row: *align(@alignOf(u32)) [render_tile_size]u32,
    x: usize,
    covered: SpriteMask,
    texels: []const u32,
    row0: usize,
    row1: usize,
    dy: SpriteF32,
    columns: *const SpriteColumns,
) void {
    @setFloatMode(.optimized);
    if (!@reduce(.Or, covered)) return;
    var texel_a: SpriteU32 = undefined;
    var texel_b: SpriteU32 = undefined;
    var texel_c: SpriteU32 = undefined;
    var texel_d: SpriteU32 = undefined;
    // Scalar gathers are portable across ARM64 and x86_64. Every address is
    // valid, including inactive lanes: a result mask cannot guard a memory read.
    inline for (0..sprite_lanes) |lane| {
        const x0 = columns.x0[x + lane];
        const x1 = columns.x1[x + lane];
        texel_a[lane] = texels[row0 + x0];
        texel_b[lane] = texels[row0 + x1];
        texel_c[lane] = texels[row1 + x0];
        texel_d[lane] = texels[row1 + x1];
    }
    const alpha_shift: SpriteShift = @splat(24);
    const channel: SpriteU32 = @splat(255);
    const zero: SpriteF32 = @splat(0);
    const one: SpriteF32 = @splat(1);
    var mask = covered & (((texel_a | texel_b | texel_c | texel_d) >> alpha_shift) != @as(SpriteU32, @splat(0)));
    if (!@reduce(.Or, mask)) return;
    const uniform_opaque = ((texel_a >> alpha_shift) == channel) &
        (texel_a == texel_b) & (texel_a == texel_c) & (texel_a == texel_d);
    const destination: SpriteU32 = row[x..][0..sprite_lanes].*;
    if (@reduce(.And, ~mask | uniform_opaque)) {
        row[x..][0..sprite_lanes].* = @select(u32, mask, texel_a, destination);
        return;
    }

    const dx: SpriteF32 = columns.dx[x..][0..sprite_lanes].*;
    const alpha_scale: SpriteF32 = @splat(1.0 / 255.0);
    const pixel_a_a = @as(SpriteF32, @floatFromInt(texel_a >> alpha_shift)) * alpha_scale;
    const pixel_b_a = @as(SpriteF32, @floatFromInt(texel_b >> alpha_shift)) * alpha_scale;
    const pixel_c_a = @as(SpriteF32, @floatFromInt(texel_c >> alpha_shift)) * alpha_scale;
    const pixel_d_a = @as(SpriteF32, @floatFromInt(texel_d >> alpha_shift)) * alpha_scale;
    const top_a = std.math.lerp(pixel_a_a, pixel_b_a, dx);
    const bottom_a = std.math.lerp(pixel_c_a, pixel_d_a, dx);
    const source_a = std.math.lerp(top_a, bottom_a, dy);
    mask &= source_a != zero;
    if (!@reduce(.Or, mask)) return;

    const shift_g: SpriteShift = @splat(8);
    const shift_r: SpriteShift = @splat(16);

    var pixel_a_r: SpriteF32 = @floatFromInt((texel_a >> shift_r) & channel);
    var pixel_b_r: SpriteF32 = @floatFromInt((texel_b >> shift_r) & channel);
    var pixel_c_r: SpriteF32 = @floatFromInt((texel_c >> shift_r) & channel);
    var pixel_d_r: SpriteF32 = @floatFromInt((texel_d >> shift_r) & channel);
    pixel_a_r = pixel_a_r * pixel_a_r;
    pixel_b_r = pixel_b_r * pixel_b_r;
    pixel_c_r = pixel_c_r * pixel_c_r;
    pixel_d_r = pixel_d_r * pixel_d_r;
    const top_r = std.math.lerp(pixel_a_r, pixel_b_r, dx);
    const bottom_r = std.math.lerp(pixel_c_r, pixel_d_r, dx);
    const source_r = std.math.lerp(top_r, bottom_r, dy);

    var pixel_a_g: SpriteF32 = @floatFromInt((texel_a >> shift_g) & channel);
    var pixel_b_g: SpriteF32 = @floatFromInt((texel_b >> shift_g) & channel);
    var pixel_c_g: SpriteF32 = @floatFromInt((texel_c >> shift_g) & channel);
    var pixel_d_g: SpriteF32 = @floatFromInt((texel_d >> shift_g) & channel);
    pixel_a_g = pixel_a_g * pixel_a_g;
    pixel_b_g = pixel_b_g * pixel_b_g;
    pixel_c_g = pixel_c_g * pixel_c_g;
    pixel_d_g = pixel_d_g * pixel_d_g;
    const top_g = std.math.lerp(pixel_a_g, pixel_b_g, dx);
    const bottom_g = std.math.lerp(pixel_c_g, pixel_d_g, dx);
    const source_g = std.math.lerp(top_g, bottom_g, dy);

    var pixel_a_b: SpriteF32 = @floatFromInt(texel_a & channel);
    var pixel_b_b: SpriteF32 = @floatFromInt(texel_b & channel);
    var pixel_c_b: SpriteF32 = @floatFromInt(texel_c & channel);
    var pixel_d_b: SpriteF32 = @floatFromInt(texel_d & channel);
    pixel_a_b = pixel_a_b * pixel_a_b;
    pixel_b_b = pixel_b_b * pixel_b_b;
    pixel_c_b = pixel_c_b * pixel_c_b;
    pixel_d_b = pixel_d_b * pixel_d_b;
    const top_b = std.math.lerp(pixel_a_b, pixel_b_b, dx);
    const bottom_b = std.math.lerp(pixel_c_b, pixel_d_b, dx);
    const source_b = std.math.lerp(top_b, bottom_b, dy);

    var blended_r = source_r;
    var blended_g = source_g;
    var blended_b = source_b;
    if (@reduce(.Or, mask & (source_a != one) & ~uniform_opaque)) {
        const inverse_alpha = one - source_a;
        var destination_b: SpriteF32 = @floatFromInt(destination & channel);
        var destination_g: SpriteF32 = @floatFromInt((destination >> shift_g) & channel);
        var destination_r: SpriteF32 = @floatFromInt((destination >> shift_r) & channel);

        destination_r = destination_r * destination_r;
        destination_g = destination_g * destination_g;
        destination_b = destination_b * destination_b;

        blended_r += destination_r * inverse_alpha;
        blended_g += destination_g * inverse_alpha;
        blended_b += destination_b * inverse_alpha;
    }

    blended_r = @sqrt(blended_r);
    blended_g = @sqrt(blended_g);
    blended_b = @sqrt(blended_b);

    const final_r: SpriteU32 = @intFromFloat(@round(blended_r));
    const final_g: SpriteU32 = @intFromFloat(@round(blended_g));
    const final_b: SpriteU32 = @intFromFloat(@round(blended_b));
    const alpha_bits: SpriteU32 = @splat(0xff00_0000);
    var result = alpha_bits | ((final_r & channel) << shift_r) | ((final_g & channel) << shift_g) | (final_b & channel);
    result = @select(u32, uniform_opaque, texel_a, result);
    row[x..][0..sprite_lanes].* = @select(u32, mask, result, destination);
}

fn drawRectangle(
    pixels: *align(tile_alignment) Tile,
    rectangle: PreparedRectangle,
    color: PreparedSolidColor,
) void {
    @setFloatMode(.optimized);
    const trace = profile.begin(.renderer_draw_rectangle);
    defer profile.end(trace);
    assert(rectangle.width > 0);
    assert(rectangle.height > 0);

    const coverage = if (rectangle.bounds_rounding == .pixel_centres) .full else rectangle.classifyCoverage();
    switch (coverage) {
        .outside => return,
        .full => if (color.linear.a == 1)
            fillSolidRows(pixels, rectangle.bounds, color.opaque_pixel)
        else
            drawRectangleWide(true, false, pixels, rectangle, color),
        .partial => if (color.linear.a == 1)
            drawRectangleWide(false, true, pixels, rectangle, color)
        else
            drawRectangleWide(false, false, pixels, rectangle, color),
    }
}

const rectangle_lanes = 16;
const LaneF32 = @Vector(rectangle_lanes, f32);
const LaneU32 = @Vector(rectangle_lanes, u32);
const LaneShift = @Vector(rectangle_lanes, u5);
const LaneMask = @Vector(rectangle_lanes, bool);
const lane_index = std.simd.iota(u32, rectangle_lanes);
const lane_centers: LaneF32 = @as(LaneF32, @floatFromInt(lane_index)) + @as(LaneF32, @splat(0.5));

comptime {
    // A chunk slid back to the end of a row still fits inside that row.
    assert(render_tile_size >= rectangle_lanes);
}

// NOTE(adi): Things I did in case i forget:
// 1. the comptime paths were tested to be faster in general because it allows LLVM to do better register management
//     based on reading some of the disassembly. IDK why llvm does that, it is above my pay grade.
// 2. we start with x_min and take lane strides steps untill we get to the last stride which probably is less than lanes
//    and we just slide back till we have lane count and we just mask out the parts that have already been drawn.
fn drawRectangleWide(
    comptime fully_covered: bool,
    comptime opaque_source: bool,
    pixels: *align(tile_alignment) Tile,
    rectangle: PreparedRectangle,
    color: PreparedSolidColor,
) void {
    @setFloatMode(.optimized);
    comptime assert(!(fully_covered and opaque_source));

    const bounds = rectangle.bounds;
    const x_min: usize = @intFromFloat(bounds.min_x);
    const y_min: usize = @intFromFloat(bounds.min_y);
    const x_max: usize = @intFromFloat(bounds.max_x);
    const y_max: usize = @intFromFloat(bounds.max_y);
    assert(x_min < x_max and x_max <= render_tile_size);
    assert(y_min < y_max and y_max <= render_tile_size);

    const source_r: LaneF32 = @splat(color.linear.r * (255.0 * 255.0));
    const source_g: LaneF32 = @splat(color.linear.g * (255.0 * 255.0));
    const source_b: LaneF32 = @splat(color.linear.b * (255.0 * 255.0));

    const x_high: LaneU32 = @splat(@intCast(x_max));
    const zero: LaneF32 = @splat(0);
    const origin_x: LaneF32 = @splat(rectangle.x);
    const width: LaneF32 = @splat(rectangle.width);
    const height: LaneF32 = @splat(rectangle.height);
    const right_x: LaneF32 = @splat(rectangle.right_x);
    const right_y: LaneF32 = @splat(rectangle.right_y);

    const negative_right_y: LaneF32 = @splat(-rectangle.right_y);
    const inverse_alpha: LaneF32 = @splat(1.0 - color.linear.a);
    const opaque_pixel: LaneU32 = @splat(color.opaque_pixel);
    const alpha_bits: LaneU32 = @splat(0xff00_0000);
    const channel: LaneU32 = @splat(0xff);
    const shift_g: LaneShift = @splat(8);
    const shift_r: LaneShift = @splat(16);

    for (y_min..y_max) |y| {
        const row: *align(@alignOf(u32)) [render_tile_size]u32 = pixels[y * render_tile_size ..][0..render_tile_size];
        const pixel_y = @as(f32, @floatFromInt(y)) + 0.5;
        const translated_y: LaneF32 = @splat(pixel_y - rectangle.y);

        var x = x_min;
        const row_local_x = translated_y * right_y;
        const row_local_y = translated_y * right_x;
        while (x + rectangle_lanes <= x_max) : (x += rectangle_lanes) {
            var mask: LaneMask = @splat(true);
            if (!fully_covered) {
                const pixel_x = @as(LaneF32, @splat(@as(f32, @floatFromInt(x)))) + lane_centers;
                const translated_x = pixel_x - origin_x;
                const local_x = translated_x * right_x + row_local_x;
                const local_y = translated_x * negative_right_y + row_local_y;
                const outside = (local_x < zero) | (local_x >= width) |
                    (local_y < zero) | (local_y >= height);
                mask = ~outside;
                if (!@reduce(.Or, mask)) continue;
            }

            const destination: LaneU32 = row[x..][0..rectangle_lanes].*;
            var result = opaque_pixel;
            if (!opaque_source) {
                var destination_b: LaneF32 = @floatFromInt(destination & channel);
                var destination_g: LaneF32 = @floatFromInt((destination >> shift_g) & channel);
                var destination_r: LaneF32 = @floatFromInt((destination >> shift_r) & channel);

                destination_r = destination_r * destination_r;
                destination_g = destination_g * destination_g;
                destination_b = destination_b * destination_b;

                const blended_r = @sqrt(source_r + destination_r * inverse_alpha);
                const blended_g = @sqrt(source_g + destination_g * inverse_alpha);
                const blended_b = @sqrt(source_b + destination_b * inverse_alpha);

                const final_r: LaneU32 = @intFromFloat(@round(blended_r));
                const final_g: LaneU32 = @intFromFloat(@round(blended_g));
                const final_b: LaneU32 = @intFromFloat(@round(blended_b));
                result = alpha_bits | (final_r << shift_r) | (final_g << shift_g) | final_b;
            }
            row[x..][0..rectangle_lanes].* = if (fully_covered) result else @select(u32, mask, result, destination);
        }
        // At most one short chunk remains. Keep the lower bound when sliding it
        // back into the row so previously blended pixels are not blended twice.
        if (x < x_max) {
            const start = @min(x, render_tile_size - rectangle_lanes);
            const lane_x = @as(LaneU32, @splat(@intCast(start))) + lane_index;
            var mask: LaneMask = (lane_x >= @as(LaneU32, @splat(@intCast(x)))) & (lane_x < x_high);
            if (!fully_covered) {
                const pixel_x = @as(LaneF32, @splat(@as(f32, @floatFromInt(start)))) + lane_centers;
                const translated_x = pixel_x - origin_x;
                const local_x = translated_x * right_x + row_local_x;
                const local_y = translated_x * negative_right_y + row_local_y;
                const outside = (local_x < zero) | (local_x >= width) |
                    (local_y < zero) | (local_y >= height);
                mask &= ~outside;
                if (!@reduce(.Or, mask)) continue;
            }

            const destination: LaneU32 = row[start..][0..rectangle_lanes].*;
            var result = opaque_pixel;
            if (!opaque_source) {
                var destination_b: LaneF32 = @floatFromInt(destination & channel);
                var destination_g: LaneF32 = @floatFromInt((destination >> shift_g) & channel);
                var destination_r: LaneF32 = @floatFromInt((destination >> shift_r) & channel);

                destination_r = destination_r * destination_r;
                destination_g = destination_g * destination_g;
                destination_b = destination_b * destination_b;

                const blended_r = @sqrt(source_r + destination_r * inverse_alpha);
                const blended_g = @sqrt(source_g + destination_g * inverse_alpha);
                const blended_b = @sqrt(source_b + destination_b * inverse_alpha);

                const final_r: LaneU32 = @intFromFloat(@round(blended_r));
                const final_g: LaneU32 = @intFromFloat(@round(blended_g));
                const final_b: LaneU32 = @intFromFloat(@round(blended_b));
                result = alpha_bits | (final_r << shift_r) | (final_g << shift_g) | final_b;
            }
            row[start..][0..rectangle_lanes].* = @select(u32, mask, result, destination);
        }
    }
}

const SubpixelPoint = struct {
    x: i64,
    y: i64,

    const subpixel_scale: i64 = 256;
    const max_pixel_coordinate: f32 = 2_097_152;

    fn init(x: f32, y: f32) ?SubpixelPoint {
        if (@abs(x) > max_pixel_coordinate) return null;
        if (@abs(y) > max_pixel_coordinate) return null;

        // Coordinates fit +/-2^29 subpixels. Differences fit +/-2^30,
        // leaving room for both products, their difference, and edge bias in i64.
        const scale: f32 = @floatFromInt(subpixel_scale);
        return .{
            .x = @intFromFloat(@round(x * scale)),
            .y = @intFromFloat(@round(y * scale)),
        };
    }
};

fn triangleEdgeBias(dx: i64, dy: i64) i64 {
    // With Y down and positive-inside edges, upward and rightward-horizontal
    // edges own their boundary samples. Subtract one for all other edges.
    if (dy < 0) return 0;
    if (dy == 0) {
        if (dx > 0) return 0;
    }
    return -1;
}

/// Draw at pixel centers with top-left ownership on a 1/256-pixel grid.
/// Non-finite vertices or coordinates outside +/-2,097,152 pixels are ignored.
pub fn drawTriangle(
    self: *Self,
    a_x: f32,
    a_y: f32,
    b_x: f32,
    b_y: f32,
    c_x: f32,
    c_y: f32,
    color_srgb: Color,
) void {
    const back_buffer = &self.back_buffer;
    const subpixel_scale = SubpixelPoint.subpixel_scale;
    const a = SubpixelPoint.init(a_x, a_y) orelse return;
    const b = SubpixelPoint.init(b_x, b_y) orelse return;
    const c = SubpixelPoint.init(c_x, c_y) orelse return;

    const signed_double_area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);

    if (signed_double_area == 0) return;

    // Framebuffer Y increases downward, so positive area is clockwise.
    const is_clockwise = signed_double_area > 0;
    const is_front_facing = switch (self.front_face_winding_order) {
        .clockwise => is_clockwise,
        .anticlockwise => !is_clockwise,
    };
    switch (self.cull_mode) {
        .none => {},
        .front => {
            if (is_front_facing) return;
        },
        .back => {
            if (!is_front_facing) return;
        },
    }

    // Bound the snapped geometry, then clip before converting to unsigned indices.
    const left = @max(
        @divFloor(@min(a.x, b.x, c.x), subpixel_scale),
        0,
    );
    const right = @min(
        @divFloor(@max(a.x, b.x, c.x) + subpixel_scale - 1, subpixel_scale),
        @as(i64, back_buffer.width),
    );
    const top = @max(@divFloor(@min(a.y, b.y, c.y), subpixel_scale), 0);
    const bottom = @min(
        @divFloor(@max(a.y, b.y, c.y) + subpixel_scale - 1, subpixel_scale),
        @as(i64, back_buffer.height),
    );
    if (right <= left) return;
    if (bottom <= top) return;

    // Keep the inside test positive for either surviving winding.
    const edge_sign: i64 = if (is_clockwise) 1 else -1;
    const @"a->b_x" = (b.x - a.x) * edge_sign;
    const @"a->b_y" = (b.y - a.y) * edge_sign;
    const @"b->c_x" = (c.x - b.x) * edge_sign;
    const @"b->c_y" = (c.y - b.y) * edge_sign;
    const @"c->a_x" = (a.x - c.x) * edge_sign;
    const @"c->a_y" = (a.y - c.y) * edge_sign;

    const ab_bias = triangleEdgeBias(@"a->b_x", @"a->b_y");
    const bc_bias = triangleEdgeBias(@"b->c_x", @"b->c_y");
    const ca_bias = triangleEdgeBias(@"c->a_x", @"c->a_y");
    const ab_step_right = -@"a->b_y" * subpixel_scale;
    const bc_step_right = -@"b->c_y" * subpixel_scale;
    const ca_step_right = -@"c->a_y" * subpixel_scale;
    const ab_step_down = @"a->b_x" * subpixel_scale;
    const bc_step_down = @"b->c_x" * subpixel_scale;
    const ca_step_down = @"c->a_x" * subpixel_scale;

    const source_r = color_srgb.r * color_srgb.r * color_srgb.a;
    const source_g = color_srgb.g * color_srgb.g * color_srgb.a;
    const source_b = color_srgb.b * color_srgb.b * color_srgb.a;
    const source_a = color_srgb.a;

    const sample_x = left * subpixel_scale + subpixel_scale / 2;
    const sample_y = top * subpixel_scale + subpixel_scale / 2;
    var ab_check = @"a->b_x" * (sample_y - a.y) - @"a->b_y" * (sample_x - a.x) + ab_bias;
    var bc_check = @"b->c_x" * (sample_y - b.y) - @"b->c_y" * (sample_x - b.x) + bc_bias;
    var ca_check = @"c->a_x" * (sample_y - c.y) - @"c->a_y" * (sample_x - c.x) + ca_bias;

    const min_x: usize = @intCast(left);
    const min_y: usize = @intCast(top);
    const max_x: usize = @intCast(right);
    const max_y: usize = @intCast(bottom);

    const pixels = back_buffer.pixels();
    for (min_y..max_y) |row| {
        var ab_check_row = ab_check;
        var bc_check_row = bc_check;
        var ca_check_row = ca_check;
        for (min_x..max_x) |col| {
            draw_pixel: {
                if (ab_check_row < 0) break :draw_pixel;
                if (bc_check_row < 0) break :draw_pixel;
                if (ca_check_row < 0) break :draw_pixel;
                const index = row * @as(usize, back_buffer.width) + col;
                const destination_u8: [4]u8 = @bitCast(pixels[index]);

                var destination_b: f32 = @as(f32, @floatFromInt(destination_u8[0])) / 255.0;
                var destination_g: f32 = @as(f32, @floatFromInt(destination_u8[1])) / 255.0;
                var destination_r: f32 = @as(f32, @floatFromInt(destination_u8[2])) / 255.0;

                destination_r = destination_r * destination_r;
                destination_g = destination_g * destination_g;
                destination_b = destination_b * destination_b;

                var blended_r = source_r + destination_r * (1.0 - source_a);
                var blended_g = source_g + destination_g * (1.0 - source_a);
                var blended_b = source_b + destination_b * (1.0 - source_a);

                blended_r = @sqrt(blended_r);
                blended_g = @sqrt(blended_g);
                blended_b = @sqrt(blended_b);

                const final = [_]u8{
                    @truncate(@as(u32, @intFromFloat(@round(blended_b * 255.0)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_g * 255.0)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_r * 255.0)))),
                    255,
                };

                pixels[index] = @bitCast(final);
            }
            ab_check_row += ab_step_right;
            bc_check_row += bc_step_right;
            ca_check_row += ca_step_right;
        }
        ab_check += ab_step_down;
        bc_check += bc_step_down;
        ca_check += ca_step_down;
    }
}

const TexturedRectangleReference = if (@import("builtin").is_test) struct {
    fn draw(
        pixels: *align(tile_alignment) Tile,
        rectangle: PreparedRectangle,
        texture: Bitmap,
        texels_per_pixel_x: f32,
        texels_per_pixel_y: f32,
        tint: LinearColor,
    ) void {
        @setFloatMode(.optimized);

        const bounds = rectangle.bounds;
        const x_min: usize = @intFromFloat(bounds.min_x);
        const y_min: usize = @intFromFloat(bounds.min_y);
        const x_max: usize = @intFromFloat(bounds.max_x);
        const y_max: usize = @intFromFloat(bounds.max_y);

        const texture_width: f32 = @floatFromInt(texture.width);
        const texture_height: f32 = @floatFromInt(texture.height);

        for (y_min..y_max) |j| {
            const pixel_y = @as(f32, @floatFromInt(j)) + 0.5;
            for (x_min..x_max) |i| {
                const pixel_x = @as(f32, @floatFromInt(i)) + 0.5;
                const local = rectangle.coveredPosition(pixel_x, pixel_y) orelse continue;

                // Scale directly to texels: for a native-size 127-pixel texture,
                // (87.5 / 127) * 127 can drift whereas 87.5 * (127 / 127) does not.
                // Subtract 0.5 so integer coordinates address texel centres.
                const texel_x = local.x * texels_per_pixel_x - 0.5;
                const texel_y = local.y * texels_per_pixel_y - 0.5;

                const raw_x0: f32 = @floor(texel_x);
                const raw_y0: f32 = @floor(texel_y);
                const raw_x1 = raw_x0 + 1;
                const raw_y1 = raw_y0 + 1;

                // Distance to center of pixel being sampled. texel_* is the pixel centre in texture space.
                const dx: f32 = texel_x - raw_x0;
                const dy: f32 = texel_y - raw_y0;

                const x0: usize = @intFromFloat(std.math.clamp(raw_x0, 0.0, texture_width - 1));
                const y0: usize = @intFromFloat(std.math.clamp(raw_y0, 0.0, texture_height - 1));
                const x1: usize = @intFromFloat(std.math.clamp(raw_x1, 0.0, texture_width - 1));
                const y1: usize = @intFromFloat(std.math.clamp(raw_y1, 0.0, texture_height - 1));

                // Convention: • denotes the pixel being sampled.
                // A ───── B
                // │       │
                // │   •   │
                // │       │
                // C ───── D
                const pixel_a: [4]u8 = @bitCast(texture.pixels[y0 * texture.width + x0]);
                const pixel_b: [4]u8 = @bitCast(texture.pixels[y0 * texture.width + x1]);
                const pixel_c: [4]u8 = @bitCast(texture.pixels[y1 * texture.width + x0]);
                const pixel_d: [4]u8 = @bitCast(texture.pixels[y1 * texture.width + x1]);

                var pixel_a_b: f32 = @floatFromInt(pixel_a[0]);
                var pixel_a_g: f32 = @floatFromInt(pixel_a[1]);
                var pixel_a_r: f32 = @floatFromInt(pixel_a[2]);
                const pixel_a_a: f32 = @as(f32, @floatFromInt(pixel_a[3])) * (1.0 / 255.0);

                var pixel_b_b: f32 = @floatFromInt(pixel_b[0]);
                var pixel_b_g: f32 = @floatFromInt(pixel_b[1]);
                var pixel_b_r: f32 = @floatFromInt(pixel_b[2]);
                const pixel_b_a: f32 = @as(f32, @floatFromInt(pixel_b[3])) * (1.0 / 255.0);

                var pixel_c_b: f32 = @floatFromInt(pixel_c[0]);
                var pixel_c_g: f32 = @floatFromInt(pixel_c[1]);
                var pixel_c_r: f32 = @floatFromInt(pixel_c[2]);
                const pixel_c_a: f32 = @as(f32, @floatFromInt(pixel_c[3])) * (1.0 / 255.0);

                var pixel_d_b: f32 = @floatFromInt(pixel_d[0]);
                var pixel_d_g: f32 = @floatFromInt(pixel_d[1]);
                var pixel_d_r: f32 = @floatFromInt(pixel_d[2]);
                const pixel_d_a: f32 = @as(f32, @floatFromInt(pixel_d[3])) * (1.0 / 255.0);

                // Gamma-2 decode in byte-squared units; the RGB /255 and final *255
                // cancel. Bitmap RGB was premultiplied before encoding.
                pixel_a_b = pixel_a_b * pixel_a_b;
                pixel_a_g = pixel_a_g * pixel_a_g;
                pixel_a_r = pixel_a_r * pixel_a_r;

                pixel_b_b = pixel_b_b * pixel_b_b;
                pixel_b_g = pixel_b_g * pixel_b_g;
                pixel_b_r = pixel_b_r * pixel_b_r;

                pixel_c_b = pixel_c_b * pixel_c_b;
                pixel_c_g = pixel_c_g * pixel_c_g;
                pixel_c_r = pixel_c_r * pixel_c_r;

                pixel_d_b = pixel_d_b * pixel_d_b;
                pixel_d_g = pixel_d_g * pixel_d_g;
                pixel_d_r = pixel_d_r * pixel_d_r;

                const top_r = std.math.lerp(pixel_a_r, pixel_b_r, dx);
                const top_g = std.math.lerp(pixel_a_g, pixel_b_g, dx);
                const top_b = std.math.lerp(pixel_a_b, pixel_b_b, dx);
                const top_a = std.math.lerp(pixel_a_a, pixel_b_a, dx);

                const bottom_r = std.math.lerp(pixel_c_r, pixel_d_r, dx);
                const bottom_g = std.math.lerp(pixel_c_g, pixel_d_g, dx);
                const bottom_b = std.math.lerp(pixel_c_b, pixel_d_b, dx);
                const bottom_a = std.math.lerp(pixel_c_a, pixel_d_a, dx);

                const source_r = std.math.lerp(top_r, bottom_r, dy) * tint.r;
                const source_g = std.math.lerp(top_g, bottom_g, dy) * tint.g;
                const source_b = std.math.lerp(top_b, bottom_b, dy) * tint.b;
                const source_a = std.math.lerp(top_a, bottom_a, dy) * tint.a;

                if (source_a == 0) continue;
                const index = j * render_tile_size + i;
                const destination_u8: [4]u8 = @bitCast(pixels[index]);

                var destination_b: f32 = @floatFromInt(destination_u8[0]);
                var destination_g: f32 = @floatFromInt(destination_u8[1]);
                var destination_r: f32 = @floatFromInt(destination_u8[2]);

                destination_r = destination_r * destination_r;
                destination_g = destination_g * destination_g;
                destination_b = destination_b * destination_b;

                var blended_r = source_r + destination_r * (1.0 - source_a);
                var blended_g = source_g + destination_g * (1.0 - source_a);
                var blended_b = source_b + destination_b * (1.0 - source_a);

                blended_r = @sqrt(blended_r);
                blended_g = @sqrt(blended_g);
                blended_b = @sqrt(blended_b);

                const final = [_]u8{
                    @truncate(@as(u32, @intFromFloat(@round(blended_b)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_g)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_r)))),
                    255,
                };

                pixels[index] = @bitCast(final);
            }
        }
    }
} else void;

const SpriteReference = if (@import("builtin").is_test) struct {
    fn draw(
        pixels: *align(tile_alignment) Tile,
        rectangle: PreparedSprite,
        texture: Bitmap,
        texels_per_pixel_x: f32,
        texels_per_pixel_y: f32,
    ) void {
        @setFloatMode(.optimized);
        const trace = profile.begin(.renderer_draw_sprite);
        defer profile.end(trace);
        assert(rectangle.width > 0);
        assert(rectangle.height > 0);
        if (texture.width == 0) return;
        if (texture.height == 0) return;
        const bounds = rectangle.bounds;
        const x_min: usize = @intFromFloat(bounds.min_x);
        const y_min: usize = @intFromFloat(bounds.min_y);
        const x_max: usize = @intFromFloat(bounds.max_x);
        const y_max: usize = @intFromFloat(bounds.max_y);
        const texture_width: f32 = @floatFromInt(texture.width);
        const texture_height: f32 = @floatFromInt(texture.height);

        // At most one tile's columns; no chunking or frame allocation.
        var cached_x0: [render_tile_size]usize = undefined;
        var cached_x1: [render_tile_size]usize = undefined;
        var cached_dx: [render_tile_size]f32 = undefined;
        var covered_x: [render_tile_size]bool = undefined;
        const column_count = x_max - x_min;
        assert(column_count <= render_tile_size);

        for (0..column_count) |column| {
            const pixel_x = @as(f32, @floatFromInt(x_min + column)) + 0.5;
            const local_x = pixel_x - rectangle.x;

            covered_x[column] = false;
            if (local_x < 0) continue;
            if (local_x >= rectangle.width) continue;
            covered_x[column] = true;

            const texel_x = local_x * texels_per_pixel_x - 0.5;
            const raw_x0 = @floor(texel_x);
            const raw_x1 = raw_x0 + 1;
            cached_x0[column] = @intFromFloat(std.math.clamp(raw_x0, 0.0, texture_width - 1));
            cached_x1[column] = @intFromFloat(std.math.clamp(raw_x1, 0.0, texture_width - 1));
            cached_dx[column] = texel_x - raw_x0;
        }

        for (y_min..y_max) |j| {
            const pixel_y = @as(f32, @floatFromInt(j)) + 0.5;
            const local_y = pixel_y - rectangle.y;
            if (local_y < 0) continue;
            if (local_y >= rectangle.height) continue;

            const texel_y = local_y * texels_per_pixel_y - 0.5;
            const raw_y0 = @floor(texel_y);
            const raw_y1 = raw_y0 + 1;
            const y0: usize = @intFromFloat(std.math.clamp(raw_y0, 0.0, texture_height - 1));
            const y1: usize = @intFromFloat(std.math.clamp(raw_y1, 0.0, texture_height - 1));
            const dy = texel_y - raw_y0;
            const row0 = y0 * texture.width;
            const row1 = y1 * texture.width;
            const destination_row = j * render_tile_size + x_min;

            for (0..column_count) |column| {
                if (!covered_x[column]) continue;
                const x0 = cached_x0[column];
                const x1 = cached_x1[column];
                const dx = cached_dx[column];
                const index = destination_row + column;
                const texel_a = texture.pixels[row0 + x0];
                const texel_b = texture.pixels[row0 + x1];
                const texel_c = texture.pixels[row1 + x0];
                const texel_d = texture.pixels[row1 + x1];
                if ((texel_a | texel_b | texel_c | texel_d) >> 24 == 0) continue;
                // Uniform opaque regions need neither filtering nor blending.
                if (texel_a >> 24 == 255) {
                    if (texel_a == texel_b and texel_a == texel_c and texel_a == texel_d) {
                        pixels[index] = texel_a;
                        continue;
                    }
                }

                const pixel_a: [4]u8 = @bitCast(texel_a);
                const pixel_b: [4]u8 = @bitCast(texel_b);
                const pixel_c: [4]u8 = @bitCast(texel_c);
                const pixel_d: [4]u8 = @bitCast(texel_d);

                var pixel_a_b: f32 = @floatFromInt(pixel_a[0]);
                var pixel_a_g: f32 = @floatFromInt(pixel_a[1]);
                var pixel_a_r: f32 = @floatFromInt(pixel_a[2]);
                const pixel_a_a: f32 = @as(f32, @floatFromInt(pixel_a[3])) * (1.0 / 255.0);

                var pixel_b_b: f32 = @floatFromInt(pixel_b[0]);
                var pixel_b_g: f32 = @floatFromInt(pixel_b[1]);
                var pixel_b_r: f32 = @floatFromInt(pixel_b[2]);
                const pixel_b_a: f32 = @as(f32, @floatFromInt(pixel_b[3])) * (1.0 / 255.0);

                var pixel_c_b: f32 = @floatFromInt(pixel_c[0]);
                var pixel_c_g: f32 = @floatFromInt(pixel_c[1]);
                var pixel_c_r: f32 = @floatFromInt(pixel_c[2]);
                const pixel_c_a: f32 = @as(f32, @floatFromInt(pixel_c[3])) * (1.0 / 255.0);

                var pixel_d_b: f32 = @floatFromInt(pixel_d[0]);
                var pixel_d_g: f32 = @floatFromInt(pixel_d[1]);
                var pixel_d_r: f32 = @floatFromInt(pixel_d[2]);
                const pixel_d_a: f32 = @as(f32, @floatFromInt(pixel_d[3])) * (1.0 / 255.0);

                // Gamma-2 decode in byte-squared units; the RGB /255 and final *255
                // cancel. Bitmap RGB was premultiplied before encoding.
                pixel_a_b = pixel_a_b * pixel_a_b;
                pixel_a_g = pixel_a_g * pixel_a_g;
                pixel_a_r = pixel_a_r * pixel_a_r;

                pixel_b_b = pixel_b_b * pixel_b_b;
                pixel_b_g = pixel_b_g * pixel_b_g;
                pixel_b_r = pixel_b_r * pixel_b_r;

                pixel_c_b = pixel_c_b * pixel_c_b;
                pixel_c_g = pixel_c_g * pixel_c_g;
                pixel_c_r = pixel_c_r * pixel_c_r;

                pixel_d_b = pixel_d_b * pixel_d_b;
                pixel_d_g = pixel_d_g * pixel_d_g;
                pixel_d_r = pixel_d_r * pixel_d_r;

                const top_r = std.math.lerp(pixel_a_r, pixel_b_r, dx);
                const top_g = std.math.lerp(pixel_a_g, pixel_b_g, dx);
                const top_b = std.math.lerp(pixel_a_b, pixel_b_b, dx);
                const top_a = std.math.lerp(pixel_a_a, pixel_b_a, dx);

                const bottom_r = std.math.lerp(pixel_c_r, pixel_d_r, dx);
                const bottom_g = std.math.lerp(pixel_c_g, pixel_d_g, dx);
                const bottom_b = std.math.lerp(pixel_c_b, pixel_d_b, dx);
                const bottom_a = std.math.lerp(pixel_c_a, pixel_d_a, dx);

                const source_r = std.math.lerp(top_r, bottom_r, dy);
                const source_g = std.math.lerp(top_g, bottom_g, dy);
                const source_b = std.math.lerp(top_b, bottom_b, dy);
                const source_a = std.math.lerp(top_a, bottom_a, dy);

                if (source_a == 0) continue;
                var blended_r = source_r;
                var blended_g = source_g;
                var blended_b = source_b;
                if (source_a != 1) {
                    const destination_u8: [4]u8 = @bitCast(pixels[index]);
                    var destination_b: f32 = @floatFromInt(destination_u8[0]);
                    var destination_g: f32 = @floatFromInt(destination_u8[1]);
                    var destination_r: f32 = @floatFromInt(destination_u8[2]);

                    destination_r = destination_r * destination_r;
                    destination_g = destination_g * destination_g;
                    destination_b = destination_b * destination_b;

                    blended_r += destination_r * (1.0 - source_a);
                    blended_g += destination_g * (1.0 - source_a);
                    blended_b += destination_b * (1.0 - source_a);
                }

                blended_r = @sqrt(blended_r);
                blended_g = @sqrt(blended_g);
                blended_b = @sqrt(blended_b);

                const final = [_]u8{
                    @truncate(@as(u32, @intFromFloat(@round(blended_b)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_g)))),
                    @truncate(@as(u32, @intFromFloat(@round(blended_r)))),
                    255,
                };

                pixels[index] = @bitCast(final);
            }
        }
    }
} else void;

fn expectSpritePixels(expected: []const u32, actual: []const u32, background: u32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |want, got| {
        if (want == got) continue;
        // Unwritten pixels retain every bit, including the framebuffer alpha.
        if (want == background) try std.testing.expectEqual(want, got);
        try std.testing.expectEqual(want >> 24, got >> 24);
        inline for (.{ 0, 8, 16 }) |shift| {
            const a: i32 = @intCast((want >> shift) & 255);
            const b: i32 = @intCast((got >> shift) & 255);
            try std.testing.expect(@abs(a - b) <= 1);
        }
    }
}

test "submitted sprites accept extra trailing texture storage" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 3,
        .height = 2,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var texels = [_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff, 0x12345678 };
    const texture = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 2, .height = 2, .pixels = &texels },
    );
    const commands = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 1.5, .camera_y = 1 });
    commands.pushRect(0, 0, 2, 2, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .texture = texture });
    _ = renderer.endDrawing2D(arena.allocator(), commands);
    try std.testing.expectEqualSlices(u32, &.{ 0xffff0000, 0xff00ff00, 0, 0xff0000ff, 0xffffffff, 0 }, renderer.back_buffer.pixels());
}

test "textured rectangle chunks preserve coverage and blend once at every row offset" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x125a8fce;
    var texels = [_]u32{ 0, 0xff204080, 0x80402060, 0xffa0b0c0, 0x40201030, 0 };
    const texture: Bitmap = .{ .width = 3, .height = 2, .pixels = &texels };
    const tint = LinearColor.init(.{ .r = 0.7, .g = 0.3, .b = 0.9, .a = 0.5 });
    for (0..64) |start| {
        for ([_]f32{ 0.25, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64 }) |width| {
            for ([_]f32{ 0, 0.3, -0.7 }) |angle| {
                const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(@as(f32, @floatFromInt(start)) + 0.5, 61.5, width, 2, 0, 0, angle), .outward) orelse continue;
                var expected: Tile align(tile_alignment) = @splat(background);
                var actual: [render_tile_size * render_tile_size + 16]u32 align(tile_alignment) = @splat(background);
                for (0..3) |_| {
                    TexturedRectangleReference.draw(&expected, rectangle, texture, 3 / width, 1, tint);
                    drawTexturedRectangle(.bilinear, actual[0..expected.len], rectangle, .full(texture), 3 / width, 1, tint, false, false);
                    try expectSpritePixels(&expected, actual[0..expected.len], background);
                    for (actual[expected.len..]) |pixel| try std.testing.expectEqual(background, pixel);
                }
            }
        }
    }
}

test "textured rectangle SIMD filtering preserves transparent lanes degenerate textures and tint" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x128f5c31;
    var texels: [31 * 17]u32 = undefined;
    for (0..3) |pattern| {
        for (&texels, 0..) |*pixel, i| {
            pixel.* = switch (pattern) {
                0 => 0,
                1 => 0xff204080,
                else => ([_]u32{ 0, 0xff204080, 0x80402060, 0xffa0b0c0, 0x40201030 })[i % 5],
            };
        }
        for ([_][2]u16{ .{ 1, 1 }, .{ 1, 7 }, .{ 9, 1 }, .{ 3, 2 }, .{ 31, 17 } }) |size| {
            const texture: Bitmap = .{ .width = size[0], .height = size[1], .pixels = texels[0 .. @as(usize, size[0]) * size[1]] };
            for ([_]f32{ 0.25, 1, 3.5, 31, 63.5, 1e20 }) |width| {
                for ([_]f32{ 0, 0.3, -0.7, std.math.pi / 2.0 }) |angle| {
                    const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(1.5, 1.5, width, width, 0, 0, angle), .outward) orelse continue;
                    const scale_x = @as(f32, @floatFromInt(texture.width)) / width;
                    const scale_y = @as(f32, @floatFromInt(texture.height)) / width;
                    for ([_]Color{ .white, .{ .r = 0.7, .g = 0.3, .b = 0.9, .a = 0.5 }, .{ .r = 1, .g = 1, .b = 1, .a = 0 } }) |color| {
                        var expected: Tile align(tile_alignment) = @splat(background);
                        var actual: Tile align(tile_alignment) = @splat(background);
                        for (0..3) |_| {
                            TexturedRectangleReference.draw(&expected, rectangle, texture, scale_x, scale_y, LinearColor.init(color));
                            drawTexturedRectangle(.bilinear, &actual, rectangle, .full(texture), scale_x, scale_y, LinearColor.init(color), false, false);
                            try expectSpritePixels(&expected, &actual, background);
                            if (pattern <= 1) try std.testing.expectEqualSlices(u32, &expected, &actual);
                        }
                    }
                }
            }
        }
    }
}

test "textured rectangle gathers preserve wide indices and mask tiny rectangle tails" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x125a8fce;
    const texels = try std.testing.allocator.alloc(u32, 65535);
    defer std.testing.allocator.free(texels);
    for (texels, 0..) |*pixel, i| {
        pixel.* = 0xff000000 | @as(u32, @intCast((i * 7919) % 0x1000000));
    }
    for ([_][2]u16{ .{ 65535, 1 }, .{ 1, 65535 } }) |size| {
        const texture: Bitmap = .{ .width = size[0], .height = size[1], .pixels = texels };
        for ([_]f32{ 2e-34, 1, 3.5, 17, 63.5 }) |width| {
            for ([_]f32{ 0.5, 60.5, 63.5 }) |origin| {
                const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(origin, origin, width, width, 0, 0, 0), .outward).?;
                const scale_x = @as(f32, @floatFromInt(texture.width)) / width;
                const scale_y = @as(f32, @floatFromInt(texture.height)) / width;
                var expected: Tile align(tile_alignment) = @splat(background);
                var actual: Tile align(tile_alignment) = @splat(background);
                TexturedRectangleReference.draw(&expected, rectangle, texture, scale_x, scale_y, LinearColor.init(.white));
                drawTexturedRectangle(.bilinear, &actual, rectangle, .full(texture), scale_x, scale_y, LinearColor.init(.white), false, false);
                try expectSpritePixels(&expected, &actual, background);
            }
        }
    }
}

test "overflowing textured rectangle sampling scales leave pixels untouched" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x12345678;
    var texels = [_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff };
    const texture: Bitmap = .{ .width = 2, .height = 2, .pixels = &texels };
    for ([_][2]f32{ .{ 1e-39, 1 }, .{ 1, 1e-39 }, .{ 1e-39, 1e-39 } }) |size| {
        const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(63.5, 63.5, size[0], size[1], 0, 0, 0), .outward).?;
        var pixels: Tile align(tile_alignment) = @splat(background);
        drawTexturedRectangle(.bilinear, &pixels, rectangle, .full(texture), 2 / size[0], 2 / size[1], LinearColor.init(.white), false, false);
        for (pixels) |pixel| try std.testing.expectEqual(background, pixel);
    }
}

test "preparation skips overflowing texture scales and preserves subsequent draws" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 3,
        .height = 2,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const texture = try renderer.createTexturePremultipliedSRGB(std.testing.allocator, .{
        .width = 2,
        .height = 2,
        .pixels = &[_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff },
    });
    for ([_]?Color{ null, .white }) |tint| {
        const commands = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 1.5, .camera_y = 1 });
        for ([_][2]f32{ .{ 1e-39, 1 }, .{ 1, 1e-39 }, .{ 1e-39, 1e-39 } }) |size| {
            commands.pushRect(0.5, 0.5, size[0], size[1], .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .texture = texture, .tint_srgb = tint });
        }
        commands.pushRect(2, 0, 1, 1, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .tint_srgb = .white });
        _ = renderer.endDrawing2D(arena.allocator(), commands);
        try std.testing.expectEqual(@as(usize, 2), renderer.prepared_commands.headers.len);
        try std.testing.expectEqual(Internal.CommandType.clear_screen, renderer.prepared_commands.headers[0].tag);
        try std.testing.expectEqual(Internal.CommandType.draw_rectangle, renderer.prepared_commands.headers[1].tag);
        try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0xffffffff, 0, 0, 0 }, renderer.back_buffer.pixels());
    }
}

test "sprite chunks preserve scalar coverage and alpha at every row offset" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x125a8fce;
    const widths = [_]f32{ 0.25, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64 };
    var texels = [_]u32{ 0, 0xff204080, 0x80402060, 0xffa0b0c0, 0x40201030, 0 };
    const texture: Bitmap = .{ .width = 3, .height = 2, .pixels = &texels };
    for (0..64) |start| {
        for (widths) |width| {
            for ([_]f32{ 0, 0.5, 0.75 }) |fraction| {
                const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(@as(f32, @floatFromInt(start)) + fraction, 61.5, width, 2, 0, 0, 0), .outward).?;
                var expected: Tile align(tile_alignment) = @splat(background);
                // The trailing guard detects writes beyond the tile in fast builds.
                var actual: [render_tile_size * render_tile_size + 16]u32 align(tile_alignment) = @splat(background);
                const sprite = PreparedSprite.fromRectangle(rectangle);
                const scale_x = 3 / width;
                SpriteReference.draw(&expected, sprite, texture, scale_x, 1);
                drawSprite(.bilinear, actual[0 .. render_tile_size * render_tile_size], sprite, .full(texture), scale_x, 1);
                try expectSpritePixels(&expected, actual[0..expected.len], background);
                for (actual[expected.len..]) |pixel| try std.testing.expectEqual(background, pixel);
            }
        }
    }
}

test "sprite filtering matches scalar for degenerate textures scales and repeated blends" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x128f5c31;
    var texels: [31 * 17]u32 = undefined;
    const dimensions = [_][2]u16{ .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 }, .{ 1, 7 }, .{ 9, 1 }, .{ 3, 2 }, .{ 31, 17 } };
    for (0..4) |pattern| {
        for (&texels, 0..) |*pixel, i| {
            const alpha: u32 = switch (pattern) {
                0 => 0,
                1, 2 => 255,
                else => switch (i % 4) {
                    0 => 0,
                    1 => 64,
                    2 => 128,
                    else => 255,
                },
            };
            const scale = @sqrt(@as(f32, @floatFromInt(alpha)) / 255.0);
            const r: u32 = @intFromFloat(@round(@as(f32, @floatFromInt((i * 17) % 256)) * scale));
            const g: u32 = @intFromFloat(@round(@as(f32, @floatFromInt((i * 37) % 256)) * scale));
            const b: u32 = @intFromFloat(@round(@as(f32, @floatFromInt((i * 53) % 256)) * scale));
            pixel.* = if (pattern == 1) 0xff204080 else (alpha << 24) | (r << 16) | (g << 8) | b;
        }
        for (dimensions) |size| {
            const texture: Bitmap = .{ .width = size[0], .height = size[1], .pixels = texels[0 .. @as(usize, size[0]) * size[1]] };
            for ([_]f32{ 0.25, 1, 3.5, 7, 31, 63.5, 1e20 }) |width| {
                for ([_]f32{ -3.5, 0.5, 1.75, 60.25 }) |origin| {
                    const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(origin, origin, width, width, 0, 0, 0), .outward) orelse continue;
                    const sprite = PreparedSprite.fromRectangle(rectangle);
                    const scale_x = @as(f32, @floatFromInt(texture.width)) / width;
                    const scale_y = @as(f32, @floatFromInt(texture.height)) / width;
                    var expected: Tile align(tile_alignment) = @splat(background);
                    var actual: Tile align(tile_alignment) = @splat(background);
                    for (0..8) |_| {
                        SpriteReference.draw(&expected, sprite, texture, scale_x, scale_y);
                        drawSprite(.bilinear, &actual, sprite, .full(texture), scale_x, scale_y);
                        try expectSpritePixels(&expected, &actual, background);
                        if (pattern <= 1) try std.testing.expectEqualSlices(u32, &expected, &actual);
                    }
                }
            }
        }
    }
}

test "sprite cache preserves wide texture indices and tiny fractional coverage" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x125a8fce;
    const texels = try std.testing.allocator.alloc(u32, 65535);
    defer std.testing.allocator.free(texels);
    for (texels, 0..) |*pixel, i| {
        const r: u32 = @intCast((i * 17) % 256);
        const g: u32 = @intCast((i * 37) % 256);
        const b: u32 = @intCast((i * 53) % 256);
        pixel.* = 0xff000000 | (r << 16) | (g << 8) | b;
    }
    texels[0] = 0xffff0000;
    texels[texels.len - 1] = 0xff0000ff;
    const texture: Bitmap = .{ .width = 65535, .height = 1, .pixels = texels };
    for (0..64) |start| {
        for ([_]f32{ 1e-20, 1, 3, 9, 17, 63.5 }) |width| {
            const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(@as(f32, @floatFromInt(start)) + 0.5, 63.5, width, 1, 0, 0, 0), .outward).?;
            const sprite = PreparedSprite.fromRectangle(rectangle);
            const scale = @as(f32, @floatFromInt(texture.width)) / width;
            var expected: Tile align(tile_alignment) = @splat(background);
            var actual: [render_tile_size * render_tile_size + 16]u32 align(tile_alignment) = @splat(background);
            SpriteReference.draw(&expected, sprite, texture, scale, 1);
            drawSprite(.bilinear, actual[0..expected.len], sprite, .full(texture), scale, 1);
            try expectSpritePixels(&expected, actual[0..expected.len], background);
            for (actual[expected.len..]) |pixel| try std.testing.expectEqual(background, pixel);
        }
    }
}

test "sprite mixed lanes preserve transparent pixels and copy uniform opaque texels exactly" {
    const background: u32 = 0x12345678;
    var texels = [_]u32{ 0, 0, 0xff204080, 0xff204080, 0, 0, 0xffa0b0c0, 0xffa0b0c0 };
    var actual: Tile align(tile_alignment) = @splat(background);
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(55, 63, 8, 1, 0, 0, 0), .outward).?;
    drawSprite(.bilinear, &actual, PreparedSprite.fromRectangle(rectangle), .{ .width = 8, .height = 1, .stride = 8, .pixels = &texels }, 1, 1);
    for (actual, 0..) |pixel, i| {
        const x = i % 64;
        const y = i / 64;
        const expected: u32 = if (y == 63 and (x == 57 or x == 58)) 0xff204080 else if (y == 63 and (x == 61 or x == 62)) 0xffa0b0c0 else background;
        try std.testing.expectEqual(expected, pixel);
    }
}

test "clear-only frames require no frame allocation" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 65,
        .height = 67,
    });
    defer renderer.deinit(std.testing.allocator);
    var storage: [0]u8 = .{};
    var frame_allocator = std.heap.FixedBufferAllocator.init(&storage);
    _ = renderer.beginDrawing2D(.{ .r = 0.1, .g = 0.4, .b = 0.8, .a = 1 }, .{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    _ = renderer.endDrawing2D(frame_allocator.allocator(), &renderer.command_buffer);
    for (renderer.back_buffer.pixels()) |pixel| try std.testing.expectEqual(@as(u32, 0x001a66cc), pixel);
}

test "recorded views project and clip draws independently inside shared tiles" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 130,
        .height = 9,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const cmd = renderer.beginDrawing2D(.black, .{
        .camera_x = 13,
        .camera_y = 29,
        .meters_per_pixel = 2,
        .viewport = .{ .x = 62, .y = 2, .width = 7, .height = 5 },
    });
    const point = cmd.screenFromWorld(15, 27);
    try std.testing.expectEqual(@as(f32, 66.5), point.x);
    try std.testing.expectEqual(@as(f32, 3.5), point.y);
    const world = cmd.worldFromScreen(point.x, point.y);
    try std.testing.expectEqual(@as(f32, 15), world.x);
    try std.testing.expectEqual(@as(f32, 27), world.y);
    try std.testing.expectEqual(AABB{ .min_x = 6, .min_y = 24, .max_x = 20, .max_y = 34 }, cmd.visible_bounds);
    cmd.pushRect(13, 29, 100, 100, .{ .tint_srgb = .white });
    cmd.pushRect(13, 29, 2, 2, .{ .tint_srgb = .pure_red });
    cmd.pushView(.{
        .camera_x = 0,
        .camera_y = 0,
        .meters_per_pixel = 1,
        .viewport = .{ .x = -4, .y = -3, .width = 7, .height = 15 },
    });
    try std.testing.expectEqual(AABB{ .min_x = 0.5, .min_y = -4.5, .max_x = 3.5, .max_y = 4.5 }, cmd.visible_bounds);
    cmd.pushRect(0, 0, 200, 100, .{ .tint_srgb = .pure_blue });
    cmd.pushRect(2, 0, 1, 1, .{ .tint_srgb = .pure_green });
    const offscreen: Renderer.Rect = .{ .x = std.math.maxInt(i32) - 1, .width = 20, .height = 9 };
    try std.testing.expect(offscreen.contains(std.math.maxInt(i32), 0));
    cmd.pushView(.{ .camera_x = 0, .camera_y = 0, .meters_per_pixel = 1, .viewport = offscreen });
    cmd.pushRect(0, 0, 1e10, 100, .{ .tint_srgb = .white });
    _ = renderer.endDrawing2D(arena.allocator(), cmd);

    for (renderer.back_buffer.pixels(), 0..) |pixel, i| {
        const x = i % 130;
        const y = i / 130;
        var expected: u32 = 0;
        if (x >= 62 and x < 69 and y >= 2 and y < 7) expected = Color.white.toARGB();
        if (x == 65 and y == 4) expected = Color.pure_red.toARGB();
        if (x < 3) expected = Color.pure_blue.toARGB();
        if (x == 1 and y == 4) expected = Color.pure_green.toARGB();
        try std.testing.expectEqual(expected, pixel);
    }
}

test "clear-only tile jobs preserve other tiles and clip the bottom right edge" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 130,
        .height = 67,
    });
    defer renderer.deinit(std.testing.allocator);
    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    renderer.command_buffer.pushClear(.{ .r = 0.1, .g = 0.4, .b = 0.8 });
    // Use a nonzero payload offset, then force the normal playback path too.
    renderer.prepareCommands(&renderer.command_buffer);
    const header = renderer.prepared_commands.headers[1];
    const headers = [_]PreparedCommandBuffer.Header{ header, header };
    for ([_]usize{ 1, 2 }) |count| {
        @memset(renderer.back_buffer.pixels(), 0x12345678);
        renderTile(renderer.back_buffer, .{ .x = 2, .y = 1 }, headers[0..count], renderer.prepared_commands.data);
        for (renderer.back_buffer.pixels(), 0..) |pixel, index| {
            const expected: u32 = if (index % 130 >= 128 and index / 130 >= 64) 0x001a66cc else 0x12345678;
            try std.testing.expectEqual(expected, pixel);
        }
    }
}

test "rectangle coverage classifies clipped pixel centres conservatively" {
    const buffer: Renderer.Rect = .{ .width = 64, .height = 64 };
    const Case = struct {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        angle: f32,
        bounds: AABB,
        expected: PreparedRectangle.Coverage,
    };
    const cases = [_]Case{
        // A rotated diamond: its AABB includes an outside corner and its interior.
        .{ .x = 32, .y = 0, .width = 45, .height = 45, .angle = std.math.pi / 4.0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 8, .max_y = 8 }, .expected = .outside },
        .{ .x = 32, .y = 0, .width = 45, .height = 45, .angle = std.math.pi / 4.0, .bounds = .{ .min_x = 24, .min_y = 24, .max_x = 40, .max_y = 40 }, .expected = .full },
        .{ .x = 32, .y = 0, .width = 45, .height = 45, .angle = std.math.pi / 4.0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64 }, .expected = .partial },
        // All four corners are outside, but the region contains the entire shape.
        .{ .x = 32, .y = 24, .width = 10, .height = 10, .angle = std.math.pi / 4.0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64 }, .expected = .partial },
        // Sample centres on a half-open ending edge cannot enter the full path.
        .{ .x = 0, .y = 0, .width = 7.5, .height = 8, .angle = 0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 8, .max_y = 8 }, .expected = .partial },
        .{ .x = 0, .y = 0, .width = 8, .height = 8, .angle = 0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 8, .max_y = 8 }, .expected = .full },
        // Near-edge cancellation deliberately falls back to per-pixel coverage.
        .{ .x = -1e20, .y = -1e20, .width = 2e20, .height = 2e20, .angle = std.math.pi / 4.0, .bounds = .{ .min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64 }, .expected = .partial },
    };
    for (cases) |case| {
        var rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(case.x, case.y, case.width, case.height, 0, 0, case.angle), .outward).?;
        rectangle.bounds = case.bounds;
        try std.testing.expectEqual(case.expected, rectangle.classifyCoverage());
    }
}

test "classified rectangle kernels match per-pixel coverage across rotated tile regions" {
    var actual: Tile align(tile_alignment) = undefined;
    var expected: Tile align(tile_alignment) = undefined;
    const screen: Renderer.Rect = .{ .width = 130, .height = 67 };
    var texels = [_]u32{ 0x00000000, 0x80b40000, 0xff00ff00, 0xffffffff, 0xff204080, 0x80404040 };
    const texture: Bitmap = .{ .width = 3, .height = 2, .pixels = &texels };
    const Case = struct { x: f32, y: f32, width: f32, height: f32, angle: f32 };
    const cases = [_]Case{
        .{ .x = 64, .y = 32, .width = 300, .height = 300, .angle = 0.4 },
        .{ .x = 64, .y = 32, .width = 70, .height = 70, .angle = std.math.pi / 4.0 },
        .{ .x = 63.5, .y = 63.5, .width = 125, .height = 0.75, .angle = -0.7 },
        .{ .x = 64.5, .y = 64.5, .width = 7, .height = 7, .angle = 0 },
        .{ .x = 64, .y = 32, .width = 65, .height = 66, .angle = std.math.pi / 2.0 },
        .{ .x = -1e20, .y = -1e20, .width = 2e20, .height = 2e20, .angle = std.math.pi / 4.0 },
    };
    var classifications: [3]usize = @splat(0);
    for (cases) |case| {
        const prepared = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(case.x, case.y, case.width, case.height, 0.5, 0.5, case.angle), .outward) orelse continue;
        const texels_per_pixel_x = @as(f32, @floatFromInt(texture.width)) / prepared.width;
        const texels_per_pixel_y = @as(f32, @floatFromInt(texture.height)) / prepared.height;
        for (0..2) |row| {
            for (0..3) |col| {
                const rectangle = prepared.forTile(@floatFromInt(col * 64), @floatFromInt(row * 64)) orelse continue;
                classifications[@backingInt(rectangle.classifyCoverage())] += 1;
                // Fixed gamma-2 blend results over 0xff183a71, independent of
                // the rasterizer; the per-pixel check remains the coverage oracle.
                for (
                    [_]Color{ .white, .{ .r = 0.8, .g = 0.3, .b = 0.1, .a = 0.5 } },
                    [_]u32{ 0xffffffff, 0xff914452 },
                ) |color, blended| {
                    @memset(&actual, 0xff183a71);
                    @memset(&expected, 0xff183a71);
                    drawRectangle(&actual, rectangle, PreparedSolidColor.init(color));
                    for (&expected, 0..) |*pixel, index| {
                        const x = @as(f32, @floatFromInt(index % render_tile_size)) + 0.5;
                        const y = @as(f32, @floatFromInt(index / render_tile_size)) + 0.5;
                        if (x < rectangle.bounds.min_x or x >= rectangle.bounds.max_x) continue;
                        if (y < rectangle.bounds.min_y or y >= rectangle.bounds.max_y) continue;
                        if (rectangle.coveredPosition(x, y) != null) pixel.* = blended;
                    }
                    try std.testing.expectEqualSlices(u32, &expected, &actual);
                }
                for ([_]?Color{ null, .{ .r = 0.7, .g = 0.3, .b = 0.9, .a = 0.5 } }) |tint| {
                    @memset(&actual, 0xff183a71);
                    @memset(&expected, 0xff183a71);
                    drawTexturedRectangle(.bilinear, &actual, rectangle, .full(texture), texels_per_pixel_x, texels_per_pixel_y, LinearColor.init(tint orelse .white), false, false);
                    TexturedRectangleReference.draw(&expected, rectangle, texture, texels_per_pixel_x, texels_per_pixel_y, LinearColor.init(tint orelse .white));
                    try expectSpritePixels(&expected, &actual, 0xff183a71);
                }
            }
        }
    }
    for (classifications) |count| try std.testing.expect(count > 0);
}

test "solid blends preserve byte-squared rounding at full and partial row tails" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0xfffeeffe;
    // Before quantization, red/blue are 251.49997 and green is 238.49997.
    // Normalizing the destination by 255 pushes them across the half-byte edge.
    var color: Color = .{ .r = 8.0 / 255.0, .g = 212.0 / 255.0, .b = 8.0 / 255.0, .a = 5.0 / 255.0 };
    std.mem.doNotOptimizeAway(&color);
    const Case = struct {
        x: f32,
        width: f32,
        height: f32,
        rounding: PreparedRectangle.BoundsRounding,
        first_x: usize,
        end_x: usize,
        end_y: usize,
    };
    const cases = [_]Case{
        .{ .x = 0, .width = 64, .height = 4, .rounding = .pixel_centres, .first_x = 0, .end_x = 64, .end_y = 4 },
        .{ .x = 1, .width = 63, .height = 4, .rounding = .pixel_centres, .first_x = 1, .end_x = 64, .end_y = 4 },
        .{ .x = 1, .width = 62.5, .height = 3.5, .rounding = .outward, .first_x = 1, .end_x = 63, .end_y = 3 },
        .{ .x = 63, .width = 1, .height = 4, .rounding = .pixel_centres, .first_x = 63, .end_x = 64, .end_y = 4 },
    };
    for (cases) |case| {
        var pixels: Tile align(tile_alignment) = @splat(background);
        const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(case.x, 0, case.width, case.height, 0, 0, 0), case.rounding).?;
        drawRectangle(&pixels, rectangle, PreparedSolidColor.init(color));
        for (pixels, 0..) |pixel, index| {
            const x = index % render_tile_size;
            const y = index / render_tile_size;
            const expected: u32 = if (x >= case.first_x and x < case.end_x and y < case.end_y) 0xfffbeefb else background;
            try std.testing.expectEqual(expected, pixel);
        }
    }
}

test "opaque solid rows fill every span without touching neighboring pixels" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x12345678;
    for (0..render_tile_size) |start| {
        for (start + 1..render_tile_size + 1) |end| {
            for ([_]usize{ 1, render_tile_size - 3 }) |first_y| {
                const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(
                    @floatFromInt(start),
                    @floatFromInt(first_y),
                    @floatFromInt(end - start),
                    3,
                    0,
                    0,
                    0,
                ), .pixel_centres).?;
                var pixels: Tile align(tile_alignment) = @splat(background);
                drawRectangle(&pixels, rectangle, PreparedSolidColor.init(.{ .r = 1, .g = 0, .b = 1, .a = 1 }));
                for (pixels, 0..) |pixel, index| {
                    const x = index % render_tile_size;
                    const y = index / render_tile_size;
                    const covered = x >= start and x < end and y >= first_y and y < first_y + 3;
                    try std.testing.expectEqual(if (covered) @as(u32, 0xffff00ff) else background, pixel);
                }
            }
        }
    }
}

test "partial solid rows preserve coverage across lane widths and shifted tails" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0xff183a71;
    // The geometry starts on pixel centres and ends on excluded pixel centres.
    // Outward bounds include that ending edge, forcing partial coverage even
    // when the horizontal span contains complete vector chunks.
    for (0..render_tile_size) |start| {
        for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64 }) |width| {
            const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(
                @as(f32, @floatFromInt(start)) + 0.5,
                1.5,
                @floatFromInt(width),
                3,
                0,
                0,
                0,
            ), .outward).?;
            try std.testing.expectEqual(PreparedRectangle.Coverage.partial, rectangle.classifyCoverage());
            for (
                [_]Color{ .white, .{ .r = 0.8, .g = 0.3, .b = 0.1, .a = 0.5 } },
                [_]u32{ 0xffffffff, 0xff914452 },
            ) |color, blended| {
                var pixels: Tile align(tile_alignment) = @splat(background);
                drawRectangle(&pixels, rectangle, PreparedSolidColor.init(color));
                for (pixels, 0..) |pixel, index| {
                    const x = index % render_tile_size;
                    const y = index / render_tile_size;
                    const covered = x >= start and x < start + width and y >= 1 and y < 4;
                    try std.testing.expectEqual(if (covered) blended else background, pixel);
                }
            }
        }
    }
}

test "recorded tile ranges produce compact bins in submission order" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 130,
        .height = 67,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 65, .camera_y = 33.5 });
    const draws = [_]struct {
        pivot_world_x: f32,
        pivot_world_y: f32,
        width: f32,
        height: f32,
        texture: ?Renderer.TexturePremultipliedSRGB = null,
        tint_srgb: ?Color = null,
    }{
        .{ .pivot_world_x = 0, .pivot_world_y = 0, .width = 64, .height = 64 },
        .{ .pivot_world_x = 64, .pivot_world_y = 64, .width = 66, .height = 3 },
        .{ .pivot_world_x = 64, .pivot_world_y = 0, .width = 64, .height = 64, .texture = .missing_texture },
        .{ .pivot_world_x = 0, .pivot_world_y = 0, .width = 64, .height = 64, .texture = .missing_texture, .tint_srgb = .white },
        .{ .pivot_world_x = 63, .pivot_world_y = 63, .width = 2, .height = 2 },
        .{ .pivot_world_x = 130, .pivot_world_y = 0, .width = 10, .height = 10 },
    };
    for (draws) |draw| {
        renderer.command_buffer.pushRect(draw.pivot_world_x, draw.pivot_world_y, draw.width, draw.height, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = draw.texture,
            .tint_srgb = draw.tint_srgb,
        });
    }
    renderer.command_buffer.pushView(.{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    renderer.prepareCommands(&renderer.command_buffer);
    const expected_bounds = [_]TileBounds{
        .{ .min_x = 0, .min_y = 0, .max_x = 3, .max_y = 2 },
        .{ .min_x = 0, .min_y = 0, .max_x = 1, .max_y = 1 },
        .{ .min_x = 1, .min_y = 1, .max_x = 3, .max_y = 2 },
        .{ .min_x = 1, .min_y = 0, .max_x = 2, .max_y = 1 },
        .{ .min_x = 0, .min_y = 0, .max_x = 1, .max_y = 1 },
        .{ .min_x = 0, .min_y = 0, .max_x = 2, .max_y = 2 },
    };
    try std.testing.expectEqual(expected_bounds.len, renderer.prepared_commands.headers.len);
    try std.testing.expectEqualSlices(TileBounds, &expected_bounds, renderer.prepared_commands.tile_bounds);
    const bins = try renderer.prepared_commands.bin(3, 2, arena.allocator());
    try std.testing.expectEqualSlices(usize, &.{ 0, 4, 7, 8, 10, 13, 15 }, bins.offsets);
    const expected_commands = [_]usize{ 0, 1, 4, 5, 0, 3, 5, 0, 0, 5, 0, 2, 5, 0, 2 };
    try std.testing.expectEqual(expected_commands.len, bins.headers.len);
    for (bins.headers, expected_commands) |header, command_index| {
        try std.testing.expectEqualDeep(renderer.prepared_commands.headers[command_index], header);
    }

    _ = renderer.beginDrawing2D(.white, .{ .meters_per_pixel = 1, .camera_x = 65, .camera_y = 33.5 });
    renderer.prepareCommands(&renderer.command_buffer);
    const next = try renderer.prepared_commands.bin(3, 2, arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), renderer.prepared_commands.tile_bounds.len);
    try std.testing.expectEqual(@as(usize, 6), next.headers.len);
    for (next.headers) |header| try std.testing.expectEqualDeep(renderer.prepared_commands.headers[0], header);
}

test "dense bins retain every command at capacity and empty bins need no references" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 65,
        .height = 65,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const empty = try renderer.prepared_commands.bin(2, 2, arena.allocator());
    try std.testing.expectEqualSlices(usize, &.{ 0, 0, 0, 0, 0 }, empty.offsets);
    try std.testing.expectEqual(@as(usize, 0), empty.headers.len);
    const command_capacity = renderer.prepared_commands.command_capacity;
    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    for (1..command_capacity) |_| renderer.command_buffer.pushClear(.{ .r = 0, .g = 0, .b = 0 });
    renderer.prepareCommands(&renderer.command_buffer);
    const bins = try renderer.prepared_commands.bin(2, 2, arena.allocator());
    try std.testing.expectEqualSlices(
        usize,
        &.{ 0, command_capacity, 2 * command_capacity, 3 * command_capacity, 4 * command_capacity },
        bins.offsets,
    );
    for (0..4) |tile| {
        for (bins.headers[bins.offsets[tile]..bins.offsets[tile + 1]], 0..) |header, expected| {
            try std.testing.expectEqualDeep(renderer.prepared_commands.headers[expected], header);
        }
    }
}

test "tile scratch does not consume the frame allocator" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 65,
        .height = 65,
    });
    defer renderer.deinit(std.testing.allocator);
    // Enough for four compact bins; deliberately too small for a 16 KiB tile.
    var storage: [512]u8 align(@alignOf(usize)) = undefined;
    var frame_allocator = std.heap.FixedBufferAllocator.init(&storage);
    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    renderer.command_buffer.pushRect(0, 0, 65, 65, .{ .tint_srgb = .white });
    _ = renderer.endDrawing2D(frame_allocator.allocator(), &renderer.command_buffer);
    for (renderer.back_buffer.pixels()) |pixel| try std.testing.expectEqual(@as(u32, 0xffffffff), pixel);
}

test "tile playback uses copied headers independently of the recording array" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 64,
        .height = 64,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 0, .camera_y = 0 });
    renderer.command_buffer.pushRect(0, 0, 64, 64, .{ .tint_srgb = .white });
    renderer.prepareCommands(&renderer.command_buffer);
    const bins = try renderer.prepared_commands.bin(1, 1, arena.allocator());
    // The bin owns its header copies; payload bytes retain their frame lifetime.
    @memset(renderer.prepared_commands.headers, .{ .tag = .clear_screen, .offset = std.math.maxInt(u32) });
    renderTile(renderer.back_buffer, .{ .x = 0, .y = 0 }, bins.headers, renderer.prepared_commands.data);
    for (renderer.back_buffer.pixels()) |pixel| try std.testing.expectEqual(@as(u32, 0xffffffff), pixel);
}

test "tiled playback preserves alpha order clear barriers and partial edge tiles" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 130,
        .height = 67,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    _ = renderer.beginDrawing2D(.white, .{ .meters_per_pixel = 1, .camera_x = 65, .camera_y = 33.5 });
    renderer.command_buffer.pushRect(0, 0, 260, 134, .{ .tint_srgb = .magenta });
    renderer.command_buffer.pushClear(.{ .r = 0, .g = 0, .b = 0 });
    renderer.command_buffer.pushRect(63, 63, 65, 4, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .tint_srgb = .{ .r = 1, .g = 0, .b = 0, .a = 1 } });
    renderer.command_buffer.pushRect(64, 64, 66, 3, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .tint_srgb = .{ .r = 0, .g = 0, .b = 1, .a = 0.5 } });
    _ = renderer.endDrawing2D(arena.allocator(), &renderer.command_buffer);
    for (renderer.back_buffer.pixels(), 0..) |pixel, index| {
        const x = index % 130;
        const y = index / 130;
        const red = x >= 63 and x < 128 and y >= 63;
        const blue = x >= 64 and y >= 64;
        const expected: u32 = if (blue) (if (red) 0xffb400b4 else 0xff0000b4) else (if (red) 0xffff0000 else 0);
        try std.testing.expectEqual(expected, pixel);
    }

    // Independent tile jobs may finish in any order, including edge tiles first.
    const bins = try renderer.prepared_commands.bin(3, 2, arena.allocator());
    @memset(renderer.back_buffer.pixels(), 0x12345678);
    var completed: [6]bool = @splat(false);
    for ([_]usize{ 5, 0, 3, 2, 1, 4 }) |tile| {
        renderTile(renderer.back_buffer, .{ .x = tile % 3, .y = tile / 3 }, bins.headers[bins.offsets[tile]..bins.offsets[tile + 1]], renderer.prepared_commands.data);
        completed[tile] = true;
        for (renderer.back_buffer.pixels(), 0..) |pixel, index| {
            const x = index % 130;
            const y = index / 130;
            const red = x >= 63 and x < 128 and y >= 63;
            const blue = x >= 64 and y >= 64;
            const rendered: u32 = if (blue) (if (red) 0xffb400b4 else 0xff0000b4) else (if (red) 0xffff0000 else 0);
            const expected: u32 = if (completed[(y / 64) * 3 + x / 64]) rendered else 0x12345678;
            try std.testing.expectEqual(expected, pixel);
        }
    }

    _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 65, .camera_y = 33.5 });
    _ = renderer.endDrawing2D(arena.allocator(), &renderer.command_buffer);
    for (renderer.back_buffer.pixels()) |pixel| try std.testing.expectEqual(@as(u32, 0), pixel);
}

test "submitted sprites preserve texel positions across partial tile boundaries" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 65,
        .height = 65,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const texels = [_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xff204080, 0xff000000, 0xffffffff };
    const texture = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 3, .height = 2, .pixels = &texels },
    );
    for ([_]?Color{ null, .white }) |tint| {
        _ = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 32.5, .camera_y = 32.5 });
        renderer.command_buffer.pushRect(63, 63, 3, 2, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .texture = texture, .tint_srgb = tint });
        _ = renderer.endDrawing2D(arena.allocator(), &renderer.command_buffer);
        for (renderer.back_buffer.pixels(), 0..) |pixel, index| {
            const x = index % 65;
            const y = index / 65;
            const expected: u32 = if (x >= 63 and y >= 63) texels[(y - 63) * 3 + x - 63] else 0;
            try std.testing.expectEqual(expected, pixel);
        }
    }
}

test "native size texture preserves pixel channels and row stride" {
    var texels = [_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xff204080, 0xff000000, 0xffffffff };
    var pixels: Tile align(tile_alignment) = @splat(0);
    const buffer: Renderer.Rect = .{ .width = 3, .height = 2 };
    const rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(0, 0, 3, 2, 0, 0, 0), .outward).?;
    const texture: Bitmap = .{ .width = 3, .height = 2, .pixels = &texels };
    drawTexturedRectangle(.bilinear, &pixels, rectangle, .full(texture), 1, 1, LinearColor.init(.white), false, false);
    for (pixels, 0..) |pixel, index| {
        const x = index % render_tile_size;
        const y = index / render_tile_size;
        const expected: u32 = if (x < 3 and y < 2) texels[y * 3 + x] else 0;
        try std.testing.expectEqual(expected, pixel);
    }
}

test "bilinear texture filtering averages linear colors and clamps edge texels" {
    var texels = [_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff };
    const texture: Bitmap = .{ .width = 2, .height = 2, .pixels = &texels };
    var pixels: Tile align(tile_alignment) = @splat(0);
    const buffer: Renderer.Rect = .{ .width = 4, .height = 4 };
    // The centre averages all four texels: each linear RGB channel is 0.5.
    const small_rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(0, 0, 1, 1, 0, 0, 0), .outward).?;
    drawTexturedRectangle(.bilinear, &pixels, small_rectangle, .full(texture), 2, 2, LinearColor.init(.white), false, false);
    try std.testing.expectEqual(@as(u32, 0xffb4b4b4), pixels[0]);

    const large_rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(0, 0, 4, 4, 0, 0, 0), .outward).?;
    drawTexturedRectangle(.bilinear, &pixels, large_rectangle, .full(texture), 0.5, 0.5, LinearColor.init(.white), false, false);
    try std.testing.expectEqual(@as(u32, 0xffff0000), pixels[0]);
    try std.testing.expectEqual(@as(u32, 0xff00ff00), pixels[3]);
    try std.testing.expectEqual(@as(u32, 0xff0000ff), pixels[3 * render_tile_size]);
    try std.testing.expectEqual(@as(u32, 0xffffffff), pixels[3 * render_tile_size + 3]);
}

test "offscreen rectangles clip without overwriting the framebuffer boundary" {
    const Case = struct {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        angle_radians: f32 = 0,
        left: usize = 0,
        top: usize = 0,
        right: usize = 0,
        bottom: usize = 0,
    };
    const cases = [_]Case{
        .{ .x = 0, .y = -3, .width = 10, .height = 2 },
        .{ .x = -3, .y = 0, .width = 2, .height = 10 },
        .{ .x = -3, .y = 0, .width = 10, .height = 2, .right = 7, .bottom = 2 },
        .{ .x = 0, .y = -3, .width = 2, .height = 10, .right = 2, .bottom = 7 },
        .{ .x = -1, .y = -1, .width = 20, .height = 20, .right = 16, .bottom = 16 },
        .{
            .x = 14,
            .y = 14,
            .width = 4,
            .height = 4,
            .left = 14,
            .top = 14,
            .right = 16,
            .bottom = 16,
        },
        .{ .x = 16, .y = 0, .width = 2, .height = 10 },
        .{ .x = 0, .y = 16, .width = 10, .height = 2 },
        .{ .x = -2, .y = 0, .width = 2, .height = 10 },
        .{ .x = 0, .y = -2, .width = 10, .height = 2 },
        .{ .x = 4, .y = 4, .width = 0, .height = 4 },
        .{ .x = 4, .y = 4, .width = 4, .height = -1 },
        .{ .x = 1.5, .y = 1.5, .width = 2, .height = 2, .left = 1, .top = 1, .right = 3, .bottom = 3 },
        .{ .x = 1.75, .y = 1.75, .width = 2, .height = 2, .left = 2, .top = 2, .right = 4, .bottom = 4 },
        .{ .x = 5, .y = 2, .width = 2, .height = 3, .angle_radians = std.math.pi / 2.0, .left = 2, .top = 2, .right = 5, .bottom = 4 },
        .{ .x = 1, .y = 2, .width = 2, .height = 3, .angle_radians = std.math.pi / 2.0, .top = 2, .right = 1, .bottom = 4 },
        // Each operand fits i32, but their sum does not. Offscreen geometry must
        // remain a no-op rather than overflow before clipping.
        .{ .x = 1073741824, .y = 1073741824, .width = 1073741824, .height = 1073741824 },
        // Finite f32 bounds can exceed i64. Clip before converting to integers.
        .{ .x = 1e20, .y = 0, .width = 4, .height = 4 },
        .{ .x = -1e20, .y = 0, .width = 4, .height = 4 },
        .{ .x = 0, .y = 1e20, .width = 4, .height = 4 },
        .{ .x = 0, .y = -1e20, .width = 4, .height = 4 },
        .{ .x = 1e20, .y = 0, .width = 4, .height = 4, .angle_radians = std.math.pi / 4.0 },
        // Large intersecting rectangles must still draw their visible portion.
        .{ .x = 4, .y = 2, .width = 1e20, .height = 3, .left = 4, .top = 2, .right = 16, .bottom = 5 },
        .{ .x = 2, .y = 4, .width = 3, .height = 1e20, .left = 2, .top = 4, .right = 5, .bottom = 16 },
        .{ .x = -1e20, .y = -1e20, .width = 2e20, .height = 2e20, .right = 16, .bottom = 16 },
        .{ .x = 0, .y = -1e20, .width = 2e20, .height = 2e20, .angle_radians = std.math.pi / 4.0, .right = 16, .bottom = 16 },
    };

    for (cases) |case| {
        // The trailing pixels detect writes past the framebuffer in fast builds too.
        var pixels: [render_tile_size * render_tile_size + 16]u32 align(tile_alignment) = @splat(0);
        @memset(pixels[render_tile_size * render_tile_size ..], 0x12345678);
        const buffer: Renderer.Rect = .{ .width = 16, .height = 16 };

        const rounding: PreparedRectangle.BoundsRounding = if (case.angle_radians == 0) .pixel_centres else .outward;
        if (PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(case.x, case.y, case.width, case.height, 0, 0, case.angle_radians), rounding)) |rectangle| {
            drawRectangle(pixels[0 .. render_tile_size * render_tile_size], rectangle, PreparedSolidColor.init(.white));
        }

        for (pixels[0 .. render_tile_size * render_tile_size], 0..) |pixel, index| {
            const x = index % render_tile_size;
            const y = index / render_tile_size;
            const expected: u32 = if (x >= case.left and x < case.right and
                y >= case.top and y < case.bottom) 0xffffffff else 0;
            try std.testing.expectEqual(expected, pixel);
        }
        for (pixels[render_tile_size * render_tile_size ..]) |pixel| try std.testing.expectEqual(@as(u32, 0x12345678), pixel);
    }
}

test "textured rectangles clip and exclude ending edges irrespective of texture size" {
    const Case = struct {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        angle_radians: f32 = 0,
        texture_width: usize,
        texture_height: usize,
        left: usize = 0,
        top: usize = 0,
        right: usize,
        bottom: usize,
    };
    const cases = [_]Case{
        // Pixel centres lie on both edges: include the start, exclude the end.
        // In f32, (31 / 7) * 7 can round below 31 and admit the ending edge.
        .{ .x = 0.5, .y = 0, .width = 7, .height = 1, .texture_width = 31, .texture_height = 1, .right = 7, .bottom = 1 },
        .{ .x = 0, .y = 0.5, .width = 1, .height = 7, .texture_width = 1, .texture_height = 31, .right = 1, .bottom = 7 },
        .{ .x = 1.5, .y = 1.5, .width = 7, .height = 7, .texture_width = 31, .texture_height = 31, .left = 1, .top = 1, .right = 8, .bottom = 8 },
        // A different scale also exercises the boundary with optimized math.
        .{ .x = 0.5, .y = 0, .width = 41, .height = 1, .texture_width = 1, .texture_height = 1, .right = 41, .bottom = 1 },
        .{ .x = 0, .y = 0.5, .width = 1, .height = 41, .texture_width = 1, .texture_height = 1, .right = 1, .bottom = 41 },
        // Clipping preserves the original local coordinates and ending edges.
        .{ .x = -3.5, .y = -3.5, .width = 7, .height = 7, .texture_width = 31, .texture_height = 31, .right = 3, .bottom = 3 },
        // Centres strictly inside the rectangle must remain covered.
        .{ .x = 1, .y = 1, .width = 7, .height = 7, .texture_width = 31, .texture_height = 31, .left = 1, .top = 1, .right = 8, .bottom = 8 },
        .{ .x = 1.75, .y = 1.75, .width = 7, .height = 7, .texture_width = 31, .texture_height = 31, .left = 2, .top = 2, .right = 9, .bottom = 9 },
        // Preparation rejects empty or negative destination sizes.
        .{ .x = 0, .y = 0, .width = 0, .height = 7, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = 0, .width = 7, .height = 0, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = 0, .width = -1, .height = 7, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = 0, .width = 7, .height = -1, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        // Empty textures remain a no-op when coverage is checked in local space.
        .{ .x = 0, .y = 0, .width = 7, .height = 7, .texture_width = 0, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = 0, .width = 7, .height = 7, .texture_width = 1, .texture_height = 0, .right = 0, .bottom = 0 },
        // Finite bounds outside i64 must be clipped before integer conversion.
        .{ .x = 1e20, .y = 0, .width = 4, .height = 4, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = -1e20, .y = 0, .width = 4, .height = 4, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = 1e20, .width = 4, .height = 4, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 0, .y = -1e20, .width = 4, .height = 4, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        .{ .x = 1e20, .y = 0, .width = 4, .height = 4, .angle_radians = std.math.pi / 4.0, .texture_width = 1, .texture_height = 1, .right = 0, .bottom = 0 },
        // Intersecting rectangles retain their visible portion, including rotation.
        .{ .x = 4, .y = 2, .width = 1e20, .height = 3, .texture_width = 1, .texture_height = 1, .left = 4, .top = 2, .right = 48, .bottom = 5 },
        .{ .x = 2, .y = 4, .width = 3, .height = 1e20, .texture_width = 1, .texture_height = 1, .left = 2, .top = 4, .right = 5, .bottom = 48 },
        .{ .x = -1e20, .y = -1e20, .width = 2e20, .height = 2e20, .texture_width = 1, .texture_height = 1, .right = 48, .bottom = 48 },
        .{ .x = 0, .y = -1e20, .width = 2e20, .height = 2e20, .angle_radians = std.math.pi / 4.0, .texture_width = 1, .texture_height = 1, .right = 48, .bottom = 48 },
    };
    var texels: [31 * 31]u32 = @splat(0xffffffff);

    for (cases) |case| {
        for ([_]bool{ false, true }) |direct_tile| {
            if (direct_tile) {
                if (case.angle_radians != 0) continue;
            }
            var pixels: [render_tile_size * render_tile_size + 16]u32 align(tile_alignment) = @splat(0);
            @memset(pixels[render_tile_size * render_tile_size ..], 0x12345678);
            const buffer: Renderer.Rect = .{ .width = 48, .height = 48 };
            const texture: Bitmap = .{
                .width = @intCast(case.texture_width),
                .height = @intCast(case.texture_height),
                .pixels = texels[0 .. case.texture_width * case.texture_height],
            };

            if (PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(case.x, case.y, case.width, case.height, 0, 0, case.angle_radians), .outward)) |rectangle| {
                const texels_per_pixel_x = @as(f32, @floatFromInt(texture.width)) / rectangle.width;
                const texels_per_pixel_y = @as(f32, @floatFromInt(texture.height)) / rectangle.height;
                if (direct_tile) {
                    drawSprite(.bilinear, pixels[0 .. render_tile_size * render_tile_size], PreparedSprite.fromRectangle(rectangle), .full(texture), texels_per_pixel_x, texels_per_pixel_y);
                } else {
                    drawTexturedRectangle(.bilinear, pixels[0 .. render_tile_size * render_tile_size], rectangle, .full(texture), texels_per_pixel_x, texels_per_pixel_y, LinearColor.init(.white), false, false);
                }
            }

            for (pixels[0 .. render_tile_size * render_tile_size], 0..) |pixel, index| {
                const x = index % render_tile_size;
                const y = index / render_tile_size;
                const expected: u32 = if (x >= case.left and x < case.right and
                    y >= case.top and y < case.bottom) 0xffffffff else 0;
                try std.testing.expectEqual(expected, pixel);
            }
            for (pixels[render_tile_size * render_tile_size ..]) |pixel| try std.testing.expectEqual(@as(u32, 0x12345678), pixel);
        }
    }
}

test "opaque rotated rectangles overwrite only covered pixels" {
    const buffer: Renderer.Rect = .{ .width = 64, .height = 64 };
    const color: Color = .{ .r = 0.1, .g = 0.4, .b = 0.8, .a = 1 };
    const expected_color = color.toARGB();
    for ([_]f32{ 0.2, -0.7, std.math.pi / 4.0 }) |angle| {
        const rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(32, 32, 60, 3, 0.5, 0.5, angle), .outward).?;
        try std.testing.expectEqual(PreparedRectangle.Coverage.partial, rectangle.classifyCoverage());
        for ([_]u32{ 0x12345678, 0xffabcdef }) |background| {
            var pixels: Tile align(tile_alignment) = @splat(background);
            drawRectangle(&pixels, rectangle, PreparedSolidColor.init(color));
            var covered: usize = 0;
            for (pixels, 0..) |pixel, index| {
                const x = @as(f32, @floatFromInt(index % render_tile_size)) + 0.5;
                const y = @as(f32, @floatFromInt(index / render_tile_size)) + 0.5;
                const inside = rectangle.coveredPosition(x, y) != null;
                if (inside) covered += 1;
                try std.testing.expectEqual(if (inside) expected_color else background, pixel);
            }
            try std.testing.expect(covered > 0 and covered < pixels.len);
        }
    }
}

test "rotated rectangles blend only covered pixel centres" {
    var pixels: Tile align(tile_alignment) = @splat(0xff0000ff);
    const buffer: Renderer.Rect = .{ .width = 8, .height = 8 };
    const rectangle = PreparedRectangle.init(buffer, Renderer.RectangleGeometry.init(4, 1.25, 3, 3, 0, 0, std.math.pi / 4.0), .outward).?;
    drawRectangle(&pixels, rectangle, PreparedSolidColor.init(.{ .r = 1, .g = 0, .b = 0, .a = 0.5 }));

    // A 45-degree square forms a diamond. These pixel centres are strictly
    // inside it; the other pixels in its bounding box must remain blue.
    const coverage = [_][]const u8{
        "........",
        "........",
        "...##...",
        "..####..",
        "...##...",
        "........",
        "........",
        "........",
    };
    for (pixels, 0..) |pixel, index| {
        const x = index % render_tile_size;
        const y = index / render_tile_size;
        const expected: u32 = if (x < 8 and y < 8 and coverage[y][x] == '#') 0xffb400b4 else 0xff0000ff;
        try std.testing.expectEqual(expected, pixel);
    }
}

test "the same texture can use bilinear and nearest filters in one frame" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 68,
        .height = 3,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const texture = try renderer.createTexturePremultipliedSRGB(std.testing.allocator, .{
        .width = 2,
        .height = 1,
        .pixels = &[_]u32{ 0xff000000, 0xffffffff },
    });

    const commands = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 34, .camera_y = 1.5 });
    // Each row crosses the tile boundary at x=64.
    commands.pushRect(63, 0.5, 4, 1, .{ .texture = texture });
    commands.pushRect(63, 1.5, 4, 1, .{ .texture = texture, .filter = .nearest });
    commands.pushRect(63, 2.5, 4, 1, .{ .texture = texture, .filter = .bilinear });
    _ = renderer.endDrawing2D(arena.allocator(), commands);

    const pixels = renderer.back_buffer.pixels();
    const bilinear = [_]u32{ 0xff000000, 0xff808080, 0xffdddddd, 0xffffffff };
    const nearest = [_]u32{ 0xff000000, 0xff000000, 0xffffffff, 0xffffffff };
    try std.testing.expectEqualSlices(u32, &bilinear, pixels[61..][0..4]);
    try std.testing.expectEqualSlices(u32, &nearest, pixels[68 + 61 ..][0..4]);
    try std.testing.expectEqualSlices(u32, &bilinear, pixels[2 * 68 + 61 ..][0..4]);
}

test "nearest sprites and rotated tinted rectangles sample and blend individual texels" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 8,
        .height = 4,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const texture = try renderer.createTexturePremultipliedSRGB(std.testing.allocator, .{
        .width = 2,
        .height = 2,
        .pixels = &[_]u32{ 0xffffffff, 0, 0x80000000, 0xff000000 },
    });

    const commands = renderer.beginDrawing2D(.pure_blue, .{ .meters_per_pixel = 1, .camera_x = 4, .camera_y = 2 });
    commands.pushRect(2, 2, 4, 4, .{ .texture = texture, .filter = .nearest });
    commands.pushRect(6, 2, 4, 4, .{
        .texture = texture,
        .filter = .nearest,
        .angle_radians = std.math.pi / 2.0,
        .tint_srgb = .{ .r = 1, .g = 0, .b = 0, .a = 0.5 },
    });
    _ = renderer.endDrawing2D(arena.allocator(), commands);

    // Expected colors of the four 2×2 blocks after blending over the blue clear.
    const sprite = [_]u32{ 0xffffffff, 0x000000ff, 0xff0000b4, 0xff000000 };
    const rotated = [_]u32{ 0xff0000dd, 0xffb400b4, 0xff0000b4, 0x000000ff };
    for (0..4) |y| {
        for (0..4) |x| {
            const block = (y / 2) * 2 + x / 2;
            try std.testing.expectEqual(sprite[block], renderer.back_buffer.pixels()[y * 8 + x]);
            try std.testing.expectEqual(rotated[block], renderer.back_buffer.pixels()[y * 8 + 4 + x]);
        }
    }
}

test "nearest sprite blends mixed-alpha lanes exactly once through the right edge" {
    const screen: Renderer.Rect = .{ .width = 64, .height = 64 };
    const background: u32 = 0x67203a50;
    var texels = [_]u32{ 0x80482818, 0, 0xff205090, 0x401e3037, 0xffb98843, 0xfe051c4f, 0x01050403, 0, 0xb0146393 };
    const texture: Bitmap = .{ .width = texels.len, .height = 1, .pixels = &texels };
    const blended = [_]u32{ 0xff4b393d, background, 0xff205090, 0xff294558, 0xffb98843, 0xff051c4f, 0xff203a50, background, 0xff1b689a };

    for (52..64) |start| {
        const rectangle = PreparedRectangle.init(screen, Renderer.RectangleGeometry.init(@floatFromInt(start), 63, texels.len, 1, 0, 0, 0), .outward).?;
        var pixels: [64 * 64 + 4]u32 align(tile_alignment) = @splat(background);
        drawSprite(.nearest, pixels[0 .. 64 * 64], PreparedSprite.fromRectangle(rectangle), .full(texture), 1, 1);

        // Check the last row and the guard beyond it for every clipped tail length.
        for (pixels[63 * 64 ..], 0..) |pixel, x| {
            const expected = if (x >= start and x < @min(start + texels.len, 64)) blended[x - start] else background;
            try std.testing.expectEqual(expected, pixel);
        }
    }
}

test "source_rect renders like a standalone texture across filters and tile boundaries" {
    const width = 70;
    const height = 42;
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = width,
        .height = height,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const texels = [_]u32{ 0xffff0000, 0xff00ff00, 0x80304050, 0, 0xff0000ff, 0xffffffff };
    const cropped = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 2, .height = 3, .pixels = &texels },
    );
    var atlas_pixels: [5 * 5]u32 = @splat(0xffff00ff);
    for (0..3) |y| @memcpy(atlas_pixels[(y + 1) * 5 + 2 ..][0..2], texels[y * 2 ..][0..2]);
    const atlas = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 5, .height = 5, .pixels = &atlas_pixels },
    );

    var expected: [width * height]u32 = undefined;
    for ([_]Renderer.TexturePremultipliedSRGB{ cropped, atlas }) |texture| {
        const source_rect: ?Renderer.Rect = if (texture == atlas) .{ .x = 2, .y = 1, .width = 2, .height = 3 } else null;
        const commands = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = width / 2, .camera_y = height / 2 });
        commands.pushRect(64.25, 5, 14, 9, .{ .texture = texture, .source_rect = source_rect });
        commands.pushRect(64.25, 15, 14, 9, .{ .texture = texture, .source_rect = source_rect, .filter = .nearest });
        const tint: Color = .{ .r = 1, .g = 0.5, .b = 0.7, .a = 0.8 };
        commands.pushRect(64.25, 26, 14, 8, .{ .texture = texture, .source_rect = source_rect, .angle_radians = 0.25, .tint_srgb = tint });
        commands.pushRect(64.25, 37, 14, 8, .{ .texture = texture, .source_rect = source_rect, .angle_radians = 0.25, .tint_srgb = tint, .filter = .nearest });
        _ = renderer.endDrawing2D(arena.allocator(), commands);
        if (texture == cropped) {
            @memcpy(&expected, renderer.back_buffer.pixels());
        } else {
            try std.testing.expectEqualSlices(u32, &expected, renderer.back_buffer.pixels());
        }
    }
}

test "source_rect accepts the last texel and skips empty or out-of-bounds regions" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = 5,
        .height = 1,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const atlas = try renderer.createTexturePremultipliedSRGB(std.testing.allocator, .{
        .width = 2,
        .height = 2,
        .pixels = &[_]u32{ 0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff },
    });
    const commands = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 2.5, .camera_y = 0.5 });
    commands.pushRect(0.5, 0.5, 1, 1, .{ .texture = atlas, .source_rect = .{ .x = 1, .y = 1, .width = 1, .height = 1 } });
    for ([_]Renderer.Rect{
        .{ .x = -1, .width = 2, .height = 1 },
        .{ .y = -1, .width = 1, .height = 2 },
        .{ .width = -1, .height = 1 },
        .{ .width = 1, .height = -1 },
        .{ .x = std.math.maxInt(i32), .width = 2, .height = 1 },
        .{ .x = 0, .y = 0, .width = 0, .height = 1 },
        .{ .x = 0, .y = 0, .width = 1, .height = 0 },
        .{ .x = 1, .y = 0, .width = 2, .height = 1 },
        .{ .x = 0, .y = 1, .width = 1, .height = 2 },
        .{ .x = 65535, .y = 0, .width = 1, .height = 1 },
        .{ .x = 0, .y = 65535, .width = 1, .height = 1 },
    }) |source_rect| {
        commands.pushRect(1.5, 0.5, 1, 1, .{ .texture = atlas, .source_rect = source_rect });
    }
    const outside: Renderer.Rect = .{ .x = 10, .y = 20, .width = 1, .height = 1 };
    commands.pushRect(2.5, 0.5, 1, 1, .{ .source_rect = outside, .tint_srgb = .pure_red });
    commands.pushRect(3.5, 0.5, 1, 1, .{ .source_rect = outside, .texture = .missing_texture });
    commands.pushRect(4.5, 0.5, 1, 1, .{ .source_rect = outside, .texture = @fromBackingInt(999) });
    _ = renderer.endDrawing2D(arena.allocator(), commands);
    const missing = Color.magenta.toARGB();
    try std.testing.expectEqualSlices(u32, &.{ 0xffffffff, 0, 0xffff0000, missing, missing }, renderer.back_buffer.pixels());
}

test "pushText owns caller bytes and draws wrapped and clipped glyphs in order" {
    const width = 30;
    const height = 36;
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .magenta },
        .width = width,
        .height = height,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const font = try renderer.createTexturePremultipliedSRGB(std.testing.allocator, .{
        .width = monogram.width,
        .height = monogram.height,
        .pixels = &monogram.pixels,
    });

    const cmd = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = width / 2, .camera_y = height / 2 });
    var scratch = "A BC\nDE\nF".*;
    cmd.pushText(0, 0, &scratch, font, .{ .width = 12, .height = 36, .mode = .wrap });
    @memcpy(scratch[0..8], " CAB\nA\nB");
    cmd.pushText(18, 0, scratch[0..8], font, .{ .width = 12, .height = 24, .mode = .clip, .tint_srgb = .pure_red });
    @memset(&scratch, 'X');
    // Overwrite the B cell after the text. This also checks rectangle/text ordering.
    cmd.pushRect(0, 12, 6, 12, .{ .pivot_fraction_x = 0, .pivot_fraction_y = 0, .tint_srgb = .black });
    _ = renderer.endDrawing2D(arena.allocator(), cmd);

    // Clear, five white glyphs, two red glyphs, and the final solid rectangle.
    try std.testing.expectEqual(9, renderer.prepared_commands.headers.len);
    try std.testing.expectEqual(0, cmd.string_bytes_used);
    const rows = [_][]const u8{ "A   C", " C A ", "DE   " };
    for (renderer.back_buffer.pixels(), 0..) |pixel, i| {
        const x = i % width;
        const y = i / width;
        const character = rows[y / 12][x / 6];
        const origin = monogram.glyphOrigin(character);
        const ink = monogram.pixels[(@as(usize, origin.y) + y % 12) * monogram.width + origin.x + x % 6];
        var expected: u32 = 0;
        if (x < 6 and y >= 12 and y < 24) {
            expected = 0xff000000;
        } else if (ink >> 24 != 0) {
            expected = if (x >= 18) 0xffff0000 else 0xffffffff;
        }
        try std.testing.expectEqual(expected, pixel);
    }
}

test "a full frame string store is reusable after text and clear-only playback" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .missing_texture_color = .white },
        .width = 384,
        .height = 768,
    });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var text: [4096]u8 = @splat('A');
    for (0..2) |frame| {
        _ = arena.reset(.retain_capacity);
        const cmd = renderer.beginDrawing2D(.black, .{ .meters_per_pixel = 1, .camera_x = 192, .camera_y = 384 });
        cmd.pushText(0, 0, &text, .missing_texture, .{ .width = 384, .mode = .wrap });
        try std.testing.expectEqual(text.len, cmd.string_bytes_used);
        _ = renderer.endDrawing2D(arena.allocator(), cmd);
        try std.testing.expectEqual(if (frame == 0) @as(usize, 4097) else 1, renderer.prepared_commands.headers.len);
        try std.testing.expectEqual(0, cmd.string_bytes_used);
        @memset(&text, ' ');
    }
}

test "flip_x and flip_y mirror sampled texels including within source_rect" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{ .width = 8, .height = 2 });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // 4x2 atlas whose right 2x2 quadrant has four distinct opaque corners.
    const texels = [_]u32{
        0xff111111, 0xff222222, 0xffff0000, 0xff00ff00,
        0xff333333, 0xff444444, 0xff0000ff, 0xffffffff,
    };
    const atlas = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 4, .height = 2, .pixels = &texels },
    );
    const sub: Renderer.Rect = .{ .x = 2, .y = 0, .width = 2, .height = 2 };

    for ([_]Renderer.TextureFilter{ .nearest, .bilinear }) |filter| {
        const commands = renderer.beginDrawing2D(
            .black,
            .{ .meters_per_pixel = 1, .camera_x = 4, .camera_y = 1 },
        );
        commands.pushRect(0, 0, 2, 2, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = atlas,
            .source_rect = sub,
            .filter = filter,
        });
        commands.pushRect(2, 0, 2, 2, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = atlas,
            .source_rect = sub,
            .filter = filter,
            .flip_x = true,
        });
        commands.pushRect(4, 0, 2, 2, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = atlas,
            .source_rect = sub,
            .filter = filter,
            .flip_y = true,
        });
        commands.pushRect(6, 0, 2, 2, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = atlas,
            .source_rect = sub,
            .filter = filter,
            .flip_x = true,
            .flip_y = true,
        });
        _ = renderer.endDrawing2D(arena.allocator(), commands);

        const expected = [_]u32{
            0xffff0000, 0xff00ff00, 0xff00ff00, 0xffff0000, 0xff0000ff, 0xffffffff, 0xffffffff, 0xff0000ff,
            0xff0000ff, 0xffffffff, 0xffffffff, 0xff0000ff, 0xffff0000, 0xff00ff00, 0xff00ff00, 0xffff0000,
        };
        try std.testing.expectEqualSlices(u32, &expected, renderer.back_buffer.pixels());
        try std.testing.expectEqual(@as(u32, 4), renderer.lastFrameStats().quad_count);
    }
}

test "mid-frame pushClear clips to the active viewport" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{ .width = 6, .height = 4 });
    defer renderer.deinit(std.testing.allocator);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const commands = renderer.beginDrawing2D(
        .pure_red,
        .{ .meters_per_pixel = 1, .camera_x = 3, .camera_y = 2 },
    );
    commands.pushView(.{
        .meters_per_pixel = 1,
        .camera_x = 0,
        .camera_y = 0,
        .viewport = .{ .x = 2, .y = 1, .width = 3, .height = 2 },
    });
    commands.pushClear(.pure_green);
    _ = renderer.endDrawing2D(arena.allocator(), commands);

    for (renderer.back_buffer.pixels(), 0..) |pixel, index| {
        const x = index % 6;
        const y = @divFloor(index, 6);
        const inside = x >= 2 and x < 5 and y >= 1 and y < 3;
        const expected: u32 = if (inside) Color.pure_green.toARGB() else packClear(1, 0, 0);
        try std.testing.expectEqual(expected, pixel);
    }
}

test "renderer metadata queries and draw_count_max validation" {
    var invalid_zero: Self = undefined;
    try std.testing.expectError(
        error.InvalidDrawCountMax,
        invalid_zero.init(std.testing.allocator, .{
            .common = .{ .draw_count_max = 0 },
            .width = 4,
            .height = 4,
        }),
    );
    var invalid_large: Self = undefined;
    try std.testing.expectError(
        error.InvalidDrawCountMax,
        invalid_large.init(std.testing.allocator, .{
            .common = .{ .draw_count_max = Renderer.CommonConfig.draw_count_limit + 1 },
            .width = 4,
            .height = 4,
        }),
    );

    var large_budget: Self = undefined;
    try large_budget.init(std.testing.allocator, .{
        .common = .{ .draw_count_max = 131_072 },
        .width = 4,
        .height = 4,
    });
    large_budget.deinit(std.testing.allocator);

    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .draw_count_max = 8 },
        .width = 10,
        .height = 12,
    });
    defer renderer.deinit(std.testing.allocator);

    // Mid-frame clears must not consume the draw_count_max quad budget.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const commands = renderer.beginDrawing2D(
        .black,
        .{ .meters_per_pixel = 1, .camera_x = 5, .camera_y = 6 },
    );
    commands.pushClear(.pure_red);
    commands.pushClear(.pure_green);
    for (0..8) |_| {
        commands.pushRect(0, 0, 2, 2, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .tint_srgb = .white,
        });
    }
    _ = renderer.endDrawing2D(arena.allocator(), commands);
    try std.testing.expectEqual(@as(u32, 8), renderer.lastFrameStats().quad_count);

    try std.testing.expectEqual(
        Platform.PixelSize{ .width = 10, .height = 12 },
        renderer.drawableSize(),
    );
    try std.testing.expectEqual(@as(?Renderer.TextureSize, null), renderer.textureSizePremultipliedSRGB(.missing_texture));
    try std.testing.expectEqual(@as(?Renderer.TextureSize, null), renderer.textureSizePremultipliedSRGB(@fromBackingInt(99)));

    const texels = [_]u32{ 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff };
    const handle = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 3, .height = 2, .pixels = &texels },
    );
    try std.testing.expectEqual(
        Renderer.TextureSize{ .width = 3, .height = 2 },
        renderer.textureSizePremultipliedSRGB(handle).?,
    );
}

test "replaceTexturePremultipliedSRGB updates pixels atomically and preserves texture on error" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .draw_count_max = 8 },
        .width = 4,
        .height = 4,
    });
    defer renderer.deinit(std.testing.allocator);

    const red = Color.pure_red.toARGB();
    const green = Color.pure_green.toARGB();
    const initial_texels = [_]u32{ red, red };
    const handle = try renderer.createTexturePremultipliedSRGB(
        std.testing.allocator,
        .{ .width = 2, .height = 1, .pixels = &initial_texels },
    );

    // Invalid replacements must return an error without mutating the existing slot.
    try std.testing.expectError(
        error.InvalidTexture,
        renderer.replaceTexturePremultipliedSRGB(
            std.testing.allocator,
            handle,
            .{ .width = 0, .height = 1, .pixels = &initial_texels },
        ),
    );
    try std.testing.expectError(
        error.InvalidTexture,
        renderer.replaceTexturePremultipliedSRGB(
            std.testing.allocator,
            handle,
            .{ .width = 2, .height = 2, .pixels = &initial_texels },
        ),
    );
    try std.testing.expectEqual(
        Renderer.TextureSize{ .width = 2, .height = 1 },
        renderer.textureSizePremultipliedSRGB(handle).?,
    );

    const replacement_texels = [_]u32{ green, green, green, green, green, green };
    try renderer.replaceTexturePremultipliedSRGB(
        std.testing.allocator,
        handle,
        .{ .width = 3, .height = 2, .pixels = &replacement_texels },
    );
    try std.testing.expectEqual(
        Renderer.TextureSize{ .width = 3, .height = 2 },
        renderer.textureSizePremultipliedSRGB(handle).?,
    );

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const commands = renderer.beginDrawing2D(
        .black,
        .{ .meters_per_pixel = 1, .camera_x = 2, .camera_y = 2 },
    );
    commands.pushRect(0, 0, 4, 4, .{
        .pivot_fraction_x = 0,
        .pivot_fraction_y = 0,
        .texture = handle,
        .filter = .nearest,
    });
    _ = renderer.endDrawing2D(arena.allocator(), commands);
    for (renderer.back_buffer.pixels()) |pixel| {
        try std.testing.expectEqual(green, pixel);
    }

    // Invalid handles (`.missing_texture` or out-of-range) are rejected at runtime.
    try std.testing.expectError(
        error.InvalidTextureHandle,
        renderer.replaceTexturePremultipliedSRGB(
            std.testing.allocator,
            .missing_texture,
            .{ .width = 1, .height = 1, .pixels = &initial_texels },
        ),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        renderer.replaceTexturePremultipliedSRGB(
            std.testing.allocator,
            @fromBackingInt(99),
            .{ .width = 1, .height = 1, .pixels = &initial_texels },
        ),
    );
}

test "placeholder slot renders fallback, stays reloadable on failure, and fills cleanly" {
    var renderer: Self = undefined;
    try renderer.init(std.testing.allocator, .{
        .common = .{ .draw_count_max = 8, .missing_texture_color = .magenta },
        .width = 4,
        .height = 4,
    });
    defer renderer.deinit(std.testing.allocator);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // Failed load reserves a unique placeholder slot rather than returning `.missing_texture`.
    const placeholder = renderer.reservePlaceholderSlot();
    try std.testing.expect(placeholder != .missing_texture);
    try std.testing.expectEqual(
        @as(?Renderer.TextureSize, null),
        renderer.textureSizePremultipliedSRGB(placeholder),
    );

    // Drawing a placeholder renders the fallback color with full UVs even with a source_rect.
    {
        const commands = renderer.beginDrawing2D(
            .black,
            .{ .meters_per_pixel = 1, .camera_x = 2, .camera_y = 2 },
        );
        commands.pushRect(0, 0, 4, 4, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = placeholder,
            .source_rect = .{ .x = 10, .y = 10, .width = 8, .height = 8 },
            .filter = .nearest,
        });
        _ = renderer.endDrawing2D(arena.allocator(), commands);
        const magenta = Color.magenta.toARGB();
        for (renderer.back_buffer.pixels()) |pixel| {
            try std.testing.expectEqual(magenta, pixel);
        }
    }

    // A failed replacement leaves the slot as a placeholder; invalid handles fail at runtime.
    const blue = Color.pure_blue.toARGB();
    const blue_texels = [_]u32{ blue, blue };
    try std.testing.expectError(
        error.InvalidTexture,
        renderer.replaceTexturePremultipliedSRGB(
            std.testing.allocator,
            placeholder,
            .{ .width = 0, .height = 1, .pixels = &blue_texels },
        ),
    );
    try std.testing.expectEqual(
        @as(?Renderer.TextureSize, null),
        renderer.textureSizePremultipliedSRGB(placeholder),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        renderer.reloadTexturePremultipliedSRGB(
            std.testing.io,
            std.testing.allocator,
            arena.allocator(),
            .missing_texture,
            "assets/textures/unused.png",
        ),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        renderer.reloadTexturePremultipliedSRGB(
            std.testing.io,
            std.testing.allocator,
            arena.allocator(),
            @fromBackingInt(99),
            "assets/textures/unused.png",
        ),
    );

    // Filling the placeholder promotes it to owned without freeing slot 0's missing bitmap.
    try renderer.replaceTexturePremultipliedSRGB(
        std.testing.allocator,
        placeholder,
        .{ .width = 2, .height = 1, .pixels = &blue_texels },
    );
    try std.testing.expectEqual(
        Renderer.TextureSize{ .width = 2, .height = 1 },
        renderer.textureSizePremultipliedSRGB(placeholder).?,
    );
    {
        const commands = renderer.beginDrawing2D(
            .black,
            .{ .meters_per_pixel = 1, .camera_x = 2, .camera_y = 2 },
        );
        commands.pushRect(0, 0, 4, 4, .{
            .pivot_fraction_x = 0,
            .pivot_fraction_y = 0,
            .texture = placeholder,
            .filter = .nearest,
        });
        _ = renderer.endDrawing2D(arena.allocator(), commands);
        for (renderer.back_buffer.pixels()) |pixel| {
            try std.testing.expectEqual(blue, pixel);
        }
    }

    // Reserve another placeholder and keep it unfilled through `deinit` to verify no double-free.
    const unfilled_placeholder = renderer.reservePlaceholderSlot();
    try std.testing.expect(unfilled_placeholder != .missing_texture);
    try std.testing.expect(unfilled_placeholder != placeholder);

    // Fill remaining slots, then verify reservation returns `.missing_texture` when table is full.
    while (renderer.head < renderer.textures.len) {
        const slot = renderer.reservePlaceholderSlot();
        try std.testing.expect(slot != .missing_texture);
    }
    try std.testing.expectEqual(
        Renderer.TexturePremultipliedSRGB.missing_texture,
        renderer.reservePlaceholderSlot(),
    );
}
