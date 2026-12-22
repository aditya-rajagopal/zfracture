//! Top-down height map of static scenery: the height of the tallest surface over every spot on the
//! ground. Point lights march their shadow rays through it, so scenery blocks light even where the
//! camera cannot see it.
//!
//! Baking needs neither a GPU nor a window, so a level can be baked at load time or by a build
//! step. One height per texel cannot describe a passage under a bridge or an arch: the map treats
//! everything below the tallest surface as solid.

const std = @import("std");
const assert = std.debug.assert;

const math = @import("math.zig");
const Quaternion = math.Quaternion;
const Transform = math.Transform;
const Vec3 = math.Vec3;
const Vertex3D = @import("renderer.zig").Vertex3D;

const HeightMap = @This();

/// World position of the corner of the texel with the smallest X and Z.
origin_x: f32,
origin_z: f32,
texel_size_meters: f32,
/// Texels along X and along Z at level 0. Both are multiples of `cell_size_texels_max`, so every
/// level halves exactly.
extent_x: u32,
extent_z: u32,
/// All levels, finest first, each in rows of increasing Z. A texel of level N holds the tallest of
/// the 2x2 texels below it, which lets a ray skip a whole block after one comparison.
heights: []f16,
levels_ready: bool,

/// A power of two per level: 5 cm texels end in 3.2 m blocks, about the width of a doorway.
pub const level_count: u32 = 7;
pub const cell_size_texels_max: u32 = 1 << (level_count - 1);
/// Every Vulkan device supports images this large.
pub const extent_max: u32 = 4096;
/// Where there is no scenery. Below any floor, so it never blocks a ray.
pub const height_none: f16 = -1000.0;

pub const Bounds = struct {
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
};

pub const InitError = error{HeightMapTooLarge} || std.mem.Allocator.Error;

/// Creates an empty map that covers `bounds`. Add scenery with `addMesh`, then call `buildLevels`.
pub fn init(
    gpa: std.mem.Allocator,
    bounds: Bounds,
    texel_size_meters: f32,
) InitError!HeightMap {
    assert(std.math.isFinite(bounds.min_x));
    assert(std.math.isFinite(bounds.min_z));
    assert(std.math.isFinite(bounds.max_x));
    assert(std.math.isFinite(bounds.max_z));
    assert(bounds.min_x < bounds.max_x);
    assert(bounds.min_z < bounds.max_z);
    assert(std.math.isFinite(texel_size_meters));
    assert(texel_size_meters > 0.0);

    const extent_x = try extentForLength(bounds.max_x - bounds.min_x, texel_size_meters);
    const extent_z = try extentForLength(bounds.max_z - bounds.min_z, texel_size_meters);
    const texel_count = levelOffset(extent_x, extent_z, level_count);
    const heights = try gpa.alloc(f16, @as(usize, texel_count));
    @memset(heights, height_none);

    return .{
        .origin_x = bounds.min_x,
        .origin_z = bounds.min_z,
        .texel_size_meters = texel_size_meters,
        .extent_x = extent_x,
        .extent_z = extent_z,
        .heights = heights,
        .levels_ready = false,
    };
}

pub fn deinit(self: *HeightMap, gpa: std.mem.Allocator) void {
    assert(self.heights.len > 0);
    gpa.free(self.heights);
    self.* = undefined;
}

/// Raises the map to the surface of a triangle mesh. Parts outside the bounds are ignored.
pub fn addMesh(
    self: *HeightMap,
    vertices: []const Vertex3D,
    indices: []const u32,
    transform: Transform,
) void {
    assert(vertices.len > 0);
    assert(indices.len > 0);
    assert(@rem(indices.len, 3) == 0);

    self.levels_ready = false;
    var first: usize = 0;
    while (first < indices.len) : (first += 3) {
        self.addTriangle(.{
            transformPoint(transform, vertices[@as(usize, indices[first])].position),
            transformPoint(transform, vertices[@as(usize, indices[first + 1])].position),
            transformPoint(transform, vertices[@as(usize, indices[first + 2])].position),
        });
    }
}

/// Fills the coarse levels. Call it once after the last `addMesh`.
pub fn buildLevels(self: *HeightMap) void {
    assert(self.heights.len == @as(usize, self.texelCount()));

    var level: u32 = 1;
    while (level < level_count) : (level += 1) {
        const source = self.levelSlice(level - 1);
        const target = self.levelSlice(level);
        const source_stride = self.extent_x >> @as(u5, @intCast(level - 1));
        const target_extent_x = self.extent_x >> @as(u5, @intCast(level));
        const target_extent_z = self.extent_z >> @as(u5, @intCast(level));
        assert(target.len == @as(usize, target_extent_x) * @as(usize, target_extent_z));

        for (0..target_extent_z) |z| {
            for (0..target_extent_x) |x| {
                const near = z * 2 * source_stride + x * 2;
                const far = near + source_stride;
                target[z * target_extent_x + x] = @max(
                    source[near],
                    source[near + 1],
                    source[far],
                    source[far + 1],
                );
            }
        }
    }
    self.levels_ready = true;
}

pub fn texelCount(self: *const HeightMap) u32 {
    return levelOffset(self.extent_x, self.extent_z, level_count);
}

/// Index in `heights` of the first texel of `level`. Level `level_count` gives the total count.
pub fn levelOffset(extent_x: u32, extent_z: u32, level: u32) u32 {
    assert(level <= level_count);
    assert(extent_x <= extent_max);
    assert(extent_z <= extent_max);
    var offset: u32 = 0;
    for (0..level) |finer_level| {
        const shift: u5 = @intCast(finer_level);
        offset += (extent_x >> shift) * (extent_z >> shift);
    }
    return offset;
}

fn levelSlice(self: *HeightMap, level: u32) []f16 {
    assert(level < level_count);
    const start = levelOffset(self.extent_x, self.extent_z, level);
    const end = levelOffset(self.extent_x, self.extent_z, level + 1);
    return self.heights[@as(usize, start)..@as(usize, end)];
}

fn extentForLength(length_meters: f32, texel_size_meters: f32) error{HeightMapTooLarge}!u32 {
    assert(length_meters > 0.0);
    assert(texel_size_meters > 0.0);
    const texels = @ceil(length_meters / texel_size_meters);
    if (texels > @as(f32, @floatFromInt(extent_max))) return error.HeightMapTooLarge;
    const cells = @divCeil(@as(u32, @intFromFloat(texels)), cell_size_texels_max);
    assert(cells > 0);
    return cells * cell_size_texels_max;
}

fn transformPoint(transform: Transform, point: [3]f32) Vec3 {
    const scaled = Vec3.init(
        point[0] * transform.scale.x,
        point[1] * transform.scale.y,
        point[2] * transform.scale.z,
    );
    return transform.rotation.rotateVector(scaled).add(transform.position);
}

/// Rasterizes a triangle from above. Texels count as covered when their center is, and vertical
/// triangles cover nothing: the top of the wall they belong to does.
fn addTriangle(self: *HeightMap, corners: [3]Vec3) void {
    var texel_x: [3]f32 = undefined;
    var texel_z: [3]f32 = undefined;
    for (corners, 0..) |corner, index| {
        assert(std.math.isFinite(corner.x));
        assert(std.math.isFinite(corner.y));
        assert(std.math.isFinite(corner.z));
        texel_x[index] = (corner.x - self.origin_x) / self.texel_size_meters;
        texel_z[index] = (corner.z - self.origin_z) / self.texel_size_meters;
    }
    const area = (texel_x[1] - texel_x[0]) * (texel_z[2] - texel_z[0]) -
        (texel_x[2] - texel_x[0]) * (texel_z[1] - texel_z[0]);
    if (@abs(area) < 1.0e-4) return;

    const span_x = centerSpan(texel_x, self.extent_x);
    const span_z = centerSpan(texel_z, self.extent_z);
    const inverse_area = 1.0 / area;
    for (span_z.first..span_z.end) |z| {
        const center_z = @as(f32, @floatFromInt(z)) + 0.5;
        for (span_x.first..span_x.end) |x| {
            const center_x = @as(f32, @floatFromInt(x)) + 0.5;
            // Barycentric weights. Dividing by the signed area accepts both windings.
            const weight_1 = ((center_x - texel_x[0]) * (texel_z[2] - texel_z[0]) -
                (texel_x[2] - texel_x[0]) * (center_z - texel_z[0])) * inverse_area;
            const weight_2 = ((texel_x[1] - texel_x[0]) * (center_z - texel_z[0]) -
                (center_x - texel_x[0]) * (texel_z[1] - texel_z[0])) * inverse_area;
            const weight_0 = 1.0 - weight_1 - weight_2;
            if (weight_0 < 0.0 or weight_1 < 0.0 or weight_2 < 0.0) continue;

            const surface_height = weight_0 * corners[0].y +
                weight_1 * corners[1].y +
                weight_2 * corners[2].y;
            const texel = &self.heights[z * self.extent_x + x];
            texel.* = @max(texel.*, @as(f16, @floatCast(surface_height)));
        }
    }
}

const TexelSpan = struct { first: usize, end: usize };

/// Texels whose centers may lie between the smallest and the largest of `positions`.
fn centerSpan(positions: [3]f32, extent: u32) TexelSpan {
    const limit: f32 = @floatFromInt(extent);
    const lowest = @min(positions[0], positions[1], positions[2]);
    const highest = @max(positions[0], positions[1], positions[2]);
    const first: usize = @intFromFloat(std.math.clamp(@floor(lowest), 0.0, limit));
    const end: usize = @intFromFloat(std.math.clamp(@ceil(highest), 0.0, limit));
    assert(first <= end);
    return .{ .first = first, .end = end };
}

fn testVertex(x: f32, y: f32, z: f32) Vertex3D {
    return .{
        .position = .{ x, y, z },
        .normal = .{ 0.0, 1.0, 0.0 },
        .uv = .{ 0.0, 0.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    };
}

fn testHeightAt(map: *const HeightMap, x: f32, z: f32) f16 {
    const column: usize = @intFromFloat((x - map.origin_x) / map.texel_size_meters);
    const row: usize = @intFromFloat((z - map.origin_z) / map.texel_size_meters);
    return map.heights[row * map.extent_x + column];
}

test "HeightMap keeps the tallest surface and ignores everything outside its bounds" {
    const gpa = std.testing.allocator;
    var map = try HeightMap.init(
        gpa,
        .{ .min_x = -2.0, .min_z = -1.0, .max_x = 2.0, .max_z = 1.0 },
        0.05,
    );
    defer map.deinit(gpa);
    // 80 x 40 texels, rounded up to whole blocks of 64.
    try std.testing.expectEqual(@as(u32, 128), map.extent_x);
    try std.testing.expectEqual(@as(u32, 64), map.extent_z);

    const square = [_]Vertex3D{
        testVertex(-0.5, 0.0, -0.5),
        testVertex(0.5, 0.0, -0.5),
        testVertex(0.5, 0.0, 0.5),
        testVertex(-0.5, 0.0, 0.5),
    };
    // One triangle of each winding: both count.
    const indices = [_]u32{ 0, 1, 2, 0, 3, 2 };
    map.addMesh(&square, &indices, Transform.init(
        Vec3.init(1.0, 2.5, 0.0),
        Quaternion.identity,
        Vec3.one,
    ));
    map.addMesh(&square, &indices, Transform.init(
        Vec3.init(1.0, 0.5, 0.0),
        Quaternion.identity,
        Vec3.init(1.6, 1.0, 1.6),
    ));
    map.addMesh(&square, &indices, Transform.init(
        Vec3.init(50.0, 9.0, 50.0),
        Quaternion.identity,
        Vec3.one,
    ));
    map.buildLevels();

    try std.testing.expectEqual(@as(f16, 2.5), testHeightAt(&map, 1.02, 0.02));
    try std.testing.expectEqual(@as(f16, 2.5), testHeightAt(&map, 1.47, -0.47));
    try std.testing.expectEqual(@as(f16, 0.5), testHeightAt(&map, 1.62, 0.02));
    try std.testing.expectEqual(height_none, testHeightAt(&map, -1.0, 0.0));
}

test "HeightMap levels hold the tallest texel of the block they cover" {
    const gpa = std.testing.allocator;
    var map = try HeightMap.init(
        gpa,
        .{ .min_x = 0.0, .min_z = 0.0, .max_x = 6.4, .max_z = 3.2 },
        0.05,
    );
    defer map.deinit(gpa);
    try std.testing.expectEqual(@as(usize, map.texelCount()), map.heights.len);

    map.heights[10 * 128 + 70] = 1.5;
    map.heights[63 * 128 + 5] = 0.25;
    map.buildLevels();
    try std.testing.expect(map.levels_ready);

    var level: u32 = 0;
    while (level < level_count) : (level += 1) {
        const shift: u5 = @intCast(level);
        const row = (@as(usize, 10) >> shift) * (map.extent_x >> shift);
        const heights = map.levelSlice(level);
        try std.testing.expectEqual(@as(f16, 1.5), heights[row + (@as(usize, 70) >> shift)]);
    }
    const coarsest = map.levelSlice(level_count - 1);
    try std.testing.expectEqualSlices(f16, &.{ 0.25, 1.5 }, coarsest);
}

test "HeightMap follows slopes and refuses maps larger than a texture may be" {
    const gpa = std.testing.allocator;
    var map = try HeightMap.init(
        gpa,
        .{ .min_x = 0.0, .min_z = 0.0, .max_x = 3.2, .max_z = 3.2 },
        0.05,
    );
    defer map.deinit(gpa);
    const ramp = [_]Vertex3D{
        testVertex(0.0, 0.0, 0.0),
        testVertex(2.0, 2.0, 0.0),
        testVertex(2.0, 2.0, 2.0),
        testVertex(0.0, 0.0, 2.0),
    };
    map.addMesh(&ramp, &.{ 0, 1, 2, 0, 2, 3 }, Transform.identity);
    try std.testing.expectApproxEqAbs(@as(f16, 1.025), testHeightAt(&map, 1.02, 1.52), 1.0e-3);

    try std.testing.expectError(error.HeightMapTooLarge, HeightMap.init(
        gpa,
        .{ .min_x = 0.0, .min_z = 0.0, .max_x = 300.0, .max_z = 10.0 },
        0.05,
    ));
}
