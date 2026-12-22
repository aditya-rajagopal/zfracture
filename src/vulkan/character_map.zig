//! Characters seen from straight above and straight below, drawn again every frame: how high they
//! reach over every spot around the flames that somebody stands close to, and how low. Those lights
//! send their shadow rays through it, next to the baked `HeightMap` of the scenery.
//!
//! The depth image comes from the vertex-only shadow pipeline. A compute pass then stores the
//! tallest point of every 8x8 block, so rays skip empty ground a block at a time.
//!
//! Everything between a character's lowest and highest point over a spot counts as solid. Light
//! passes under the belly of a fox and under arms held out, but not between a hand and the foot
//! below it. That is fine for a flame; the light the player carries has a `PlayerShadowMap`
//! instead.

const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Mat4 = @import("../math.zig").Mat4;
const Vec3 = @import("../math.zig").Vec3;

const Device = @import("device.zig");
const ShadowMap = @import("shadow_map.zig");
const GPUImage = @import("resources.zig").GPUImage;

const Self = @This();

/// Depth 0 at the top of the map and 1 at its bottom, where nothing stands.
depth_image: GPUImage,
/// The same from below, mirrored in X: depth 0 at the bottom of the map and 1 at its top, where
/// nobody is in the way.
underside_image: GPUImage,
/// The smallest depth, which is the tallest point, of every block.
block_image: GPUImage,

/// Texels along each side. Both match the constants in `point_lights.slang`.
pub const extent_texels: u32 = 512;
pub const block_size_texels: u32 = 8;
pub const block_extent: u32 = @divExact(extent_texels, block_size_texels);
pub const block_format: vk.Format = .r32_sfloat;

/// As fine as the baked scenery map. Doubles until every flame fits, so the grid stays put while
/// the set of flames does not change.
const texel_size_meters_min: f32 = 0.05;
const border_texels: u32 = 2;
/// Room above the highest ray, for characters who reach over it.
const headroom_meters: f32 = 10.0;

/// The space around a flame in which characters block its light.
pub const Reach = struct {
    center: Vec3,
    radius_meters: f32,
};

/// Where in the world the map lies this frame.
pub const Placement = struct {
    /// World position of the corner of the texel with the smallest X and Z.
    origin_x: f32,
    origin_z: f32,
    texel_size_meters: f32,
    top_meters: f32,
    height_range_meters: f32,

    /// The smallest map around all of `reaches`.
    pub fn around(reaches: []const Reach) Placement {
        assert(reaches.len > 0);
        var min = reaches[0].center;
        var max = min;
        for (reaches) |reach| {
            assert(std.math.isFinite(reach.radius_meters));
            assert(reach.radius_meters > 0.0);
            const radius = Vec3.splat(reach.radius_meters);
            const low = reach.center.sub(radius);
            const high = reach.center.add(radius);
            min = Vec3.init(@min(min.x, low.x), @min(min.y, low.y), @min(min.z, low.z));
            max = Vec3.init(@max(max.x, high.x), @max(max.y, high.y), @max(max.z, high.z));
        }

        // Rays end up to 1.5 texels off the surface, so spare two on each side, and one more for
        // snapping.
        const usable_texels: f32 = @floatFromInt(extent_texels - 2 * border_texels - 1);
        const span_meters = @max(max.x - min.x, max.z - min.z);
        var texel_size_meters = texel_size_meters_min;
        // Every doubling covers twice the ground, so 32 of them cover far more than any level.
        for (0..32) |_| {
            if (span_meters <= usable_texels * texel_size_meters) break;
            texel_size_meters *= 2.0;
        }
        assert(span_meters <= usable_texels * texel_size_meters);

        const border_meters = texel_size_meters * @as(f32, @floatFromInt(border_texels));
        const top_meters = max.y + headroom_meters;
        return .{
            .origin_x = snapDown(min.x, texel_size_meters) - border_meters,
            .origin_z = snapDown(min.z, texel_size_meters) - border_meters,
            .texel_size_meters = texel_size_meters,
            .top_meters = top_meters,
            .height_range_meters = top_meters - min.y,
        };
    }

    /// Looks straight down, with X to the right and Z towards the bottom of the image.
    pub fn viewProjection(self: Placement) Mat4 {
        assert(self.texel_size_meters > 0.0);
        assert(self.height_range_meters > 0.0);
        const extent_meters = self.texel_size_meters * @as(f32, @floatFromInt(extent_texels));
        const projection = Mat4.orthographicVulkan(
            self.origin_x,
            self.origin_x + extent_meters,
            -(self.origin_z + extent_meters),
            -self.origin_z,
            -self.top_meters,
            self.height_range_meters - self.top_meters,
        );
        const view: Mat4 = .{ .columns = .{
            .{ 1.0, 0.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 1.0, 0.0 },
            .{ 0.0, -1.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 0.0, 1.0 },
        } };
        return projection.mul(view);
    }

    /// Looks straight up at the same space. That mirrors X, which also keeps the faces that point
    /// down from being culled.
    pub fn undersideViewProjection(self: Placement) Mat4 {
        var result = self.viewProjection();
        for (&result.columns) |*column| {
            column[0] = -column[0];
            column[2] = column[3] - column[2];
        }
        return result;
    }
};

fn snapDown(value: f32, step: f32) f32 {
    assert(step > 0.0);
    return @floor(value / step) * step;
}

pub fn init(device: *const Device) GPUImage.InitError!Self {
    assert(device.surface != .null);
    var depth_image = try GPUImage.init(device, .{
        .width = extent_texels,
        .height = extent_texels,
        .mip_levels = 1,
        .format = ShadowMap.depth_format,
        .usage = .{ .depth_stencil_attachment = true, .sampled = true },
        .aspect_mask = .{ .depth = true },
    });
    errdefer depth_image.deinit(device);

    var underside_image = try GPUImage.init(device, .{
        .width = extent_texels,
        .height = extent_texels,
        .mip_levels = 1,
        .format = ShadowMap.depth_format,
        .usage = .{ .depth_stencil_attachment = true, .sampled = true },
        .aspect_mask = .{ .depth = true },
    });
    errdefer underside_image.deinit(device);

    const block_image = try GPUImage.init(device, .{
        .width = block_extent,
        .height = block_extent,
        .mip_levels = 1,
        .format = block_format,
        .usage = .{ .storage = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
    depth_image.logSummary("3D character map");
    return .{
        .depth_image = depth_image,
        .underside_image = underside_image,
        .block_image = block_image,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.depth_image.image != .null);
    assert(self.block_image.image != .null);
    self.block_image.deinit(device);
    self.underside_image.deinit(device);
    self.depth_image.deinit(device);
    self.* = undefined;
}

fn projectToTexel(placement: Placement, point: Vec3) [3]f32 {
    const clip = placement.viewProjection().mulVec4(.{ point.x, point.y, point.z, 1.0 });
    const extent: f32 = @floatFromInt(extent_texels);
    return .{ (clip[0] * 0.5 + 0.5) * extent, (clip[1] * 0.5 + 0.5) * extent, clip[2] };
}

// Goal: the drawing matrix and the numbers the shader marches with describe the same map.
test "Placement maps the world to the same texels and depths as its matrix" {
    const placement = Placement.around(&.{
        .{ .center = Vec3.init(1.0, 0.8, 11.0), .radius_meters = 3.95 },
    });
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), placement.texel_size_meters, 1e-6);

    for ([_]Vec3{
        Vec3.init(1.0, 0.8, 11.0),
        Vec3.init(-2.9, 0.0, 14.9),
        Vec3.init(4.9, 1.7, 7.1),
    }) |point| {
        const projected = projectToTexel(placement, point);
        const texel_size = placement.texel_size_meters;
        const texel_x = (point.x - placement.origin_x) / texel_size;
        const texel_z = (point.z - placement.origin_z) / texel_size;
        const depth = (placement.top_meters - point.y) / placement.height_range_meters;
        try std.testing.expectApproxEqAbs(texel_x, projected[0], 2e-3);
        try std.testing.expectApproxEqAbs(texel_z, projected[1], 2e-3);
        try std.testing.expectApproxEqAbs(depth, projected[2], 1e-5);

        const underside = placement.undersideViewProjection()
            .mulVec4(.{ point.x, point.y, point.z, 1.0 });
        const extent: f32 = @floatFromInt(extent_texels);
        const mirrored_x = extent - (underside[0] * 0.5 + 0.5) * extent;
        try std.testing.expectApproxEqAbs(texel_x, mirrored_x, 2e-3);
        try std.testing.expectApproxEqAbs(texel_z, (underside[1] * 0.5 + 0.5) * extent, 2e-3);
        try std.testing.expectApproxEqAbs(1.0 - depth, underside[2], 1e-5);
    }
}

test "Placement covers every flame, and its texels grow only when flames lie far apart" {
    const near = [_]Reach{
        .{ .center = Vec3.init(-6.4, 1.8, 2.0), .radius_meters = 3.8 },
        .{ .center = Vec3.init(6.4, 1.8, -2.0), .radius_meters = 3.8 },
    };
    const far = near ++ [_]Reach{
        .{ .center = Vec3.init(16.0, 1.8, 14.0), .radius_meters = 10.0 },
    };
    for ([_][]const Reach{ &near, &far }, [_]f32{ 0.05, 0.10 }) |reaches, texel_size| {
        const placement = Placement.around(reaches);
        try std.testing.expectApproxEqAbs(texel_size, placement.texel_size_meters, 1e-6);
        const extent: f32 = @floatFromInt(extent_texels);
        for (reaches) |reach| {
            for ([_]f32{ -1.0, 1.0 }) |side| {
                const corner = reach.center.add(Vec3.splat(side * reach.radius_meters));
                const projected = projectToTexel(placement, corner);
                try std.testing.expect(projected[0] >= 1.99 and projected[0] < extent - 1.99);
                try std.testing.expect(projected[1] >= 1.99 and projected[1] < extent - 1.99);
                try std.testing.expect(projected[2] >= 0.0 and projected[2] <= 1.0 + 1e-6);
            }
        }
    }
}

test "Placement moves by whole texels, so shadows do not shimmer under a carried flame" {
    const center = Vec3.init(2.013, 0.8, -7.377);
    const first = Placement.around(&.{.{ .center = center, .radius_meters = 3.5 }});
    const moved = Placement.around(&.{.{
        .center = center.add(Vec3.init(0.33, 0.0, 0.0)),
        .radius_meters = 3.5,
    }});
    const shift_texels = (moved.origin_x - first.origin_x) / first.texel_size_meters;
    try std.testing.expectApproxEqAbs(@round(shift_texels), shift_texels, 1e-3);
    try std.testing.expectEqual(first.origin_z, moved.origin_z);
}
