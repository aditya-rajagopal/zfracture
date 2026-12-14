pub const Bitmap = @This();

width: u16,
height: u16,
// Top-down rows of tightly packed 0xAARRGGBB pixels.
// RGB is premultiplied in linear space, then encoded; alpha is stored unchanged.
pixels: []const u32,

pub fn loadFromFile(
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    file_path: []const u8,
) ?Bitmap {
    std.debug.assert(file_path.len > 0);
    const file = std.Io.Dir.cwd().openFile(io, file_path, .{}) catch {
        std.log.err("Failed to open texture: {s}", .{file_path});
        return null;
    };
    defer file.close(io);

    var diagnostic: ?[]const u8 = null;
    const image = png.fromFile(
        file,
        io,
        arena,
        gpa,
        &diagnostic,
        .{ .flip_vertical_on_load = false, .requested_channels = 4 },
    ) catch {
        if (diagnostic) |message| {
            std.log.err("Failed to load texture png: {s}", .{message});
        }
        return null;
    };
    const bitmap = prepareFromPNG(image);
    std.debug.assert(bitmap.width > 0);
    std.debug.assert(bitmap.height > 0);
    std.debug.assert(bitmap.pixels.len == @as(usize, bitmap.width) * bitmap.height);
    return bitmap;
}

pub fn deinit(self: *Bitmap, gpa: std.mem.Allocator) void {
    std.debug.assert(self.width > 0);
    std.debug.assert(self.height > 0);
    gpa.free(self.pixels);
    self.* = undefined;
}

pub fn prepareFromPNG(image: png.Image) Bitmap {
    std.debug.assert(image.channels == 4);
    for (0..image.height) |y| {
        for (0..image.width) |x| {
            const offset = (y * image.width + x) * 4;
            const pixel: [4]u8 = @bitCast(image.data[offset..][0..4].*);
            var r: f32 = @as(f32, @floatFromInt(pixel[0])) / 255.0;
            var g: f32 = @as(f32, @floatFromInt(pixel[1])) / 255.0;
            var b: f32 = @as(f32, @floatFromInt(pixel[2])) / 255.0;
            const a: f32 = @as(f32, @floatFromInt(pixel[3])) / 255.0;

            r = @sqrt(r * r * a);
            g = @sqrt(g * g * a);
            b = @sqrt(b * b * a);

            image.data[offset] = @intFromFloat(@round(b * 255.0));
            image.data[offset + 1] = @intFromFloat(@round(g * 255.0));
            image.data[offset + 2] = @intFromFloat(@round(r * 255.0));
            image.data[offset + 3] = pixel[3];
        }
    }
    return .{
        .width = @intCast(image.width),
        .height = @intCast(image.height),
        .pixels = @as([*]u32, @ptrCast(image.data.ptr))[0 .. image.height * image.width],
    };
}

const std = @import("std");
const png = @import("stdx/png.zig");
