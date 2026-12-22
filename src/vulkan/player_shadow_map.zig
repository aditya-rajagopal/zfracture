//! Characters seen from the light the player carries, drawn again every frame. Unlike the
//! top-down `CharacterMap` it keeps their real outline: light passes between the legs of a fox.
//!
//! That light hangs above every head, so one map that looks down is enough, where a light among
//! the characters would need the six sides of a cube. The map is a square of ground around the
//! player: every point is stored where the light would throw its shadow on that ground.

const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Mat4 = @import("../math.zig").Mat4;
const Vec3 = @import("../math.zig").Vec3;
const CharacterLight3D = @import("../renderer.zig").CharacterLight3D;

const Device = @import("device.zig");
const ShadowMap = @import("shadow_map.zig");
const GPUImage = @import("resources.zig").GPUImage;

const Self = @This();

depth_image: GPUImage,

/// Texels along each side. Matches `player_map_extent` in `point_lights.slang`. The shadows are
/// blurred by more than a texel, so a finer map looks the same.
pub const extent_texels: u32 = 256;
/// Distance below the light at which the map starts. Matches `player_map_clip_near` in
/// `point_lights.slang`.
pub const clip_near_meters: f32 = 0.1;
/// Lets the map see characters who stand lower than the player, on stairs or in a pit.
const depth_below_ground_meters: f32 = 5.0;

/// Where the light and the square of ground lie this frame.
pub const Placement = struct {
    light: Vec3,
    center_x: f32,
    center_z: f32,
    /// Half the side of the square.
    range_meters: f32,
    /// From the light down to the ground.
    drop_meters: f32,
    /// From the light down to where the map ends.
    clip_far_meters: f32,

    pub fn init(shadows: CharacterLight3D.CharacterShadows) Placement {
        assert(shadows.range_meters > 0.0);
        const drop_meters = shadows.origin.y - shadows.ground_center.y;
        assert(drop_meters >= CharacterLight3D.CharacterShadows.height_meters_min);

        // Moves by whole texels, so shadows do not shimmer while the player walks.
        const extent: f32 = @floatFromInt(extent_texels);
        const texel_size_meters = 2.0 * shadows.range_meters / extent;
        return .{
            .light = shadows.origin,
            .center_x = @floor(shadows.ground_center.x / texel_size_meters) * texel_size_meters,
            .center_z = @floor(shadows.ground_center.z / texel_size_meters) * texel_size_meters,
            .range_meters = shadows.range_meters,
            .drop_meters = drop_meters,
            .clip_far_meters = drop_meters + depth_below_ground_meters,
        };
    }

    /// Projects from the light onto the ground, with X to the right and Z towards the bottom of
    /// the image. `w` is the distance below the light.
    pub fn viewProjection(self: Placement) Mat4 {
        assert(self.range_meters > 0.0);
        assert(self.clip_far_meters > self.drop_meters);
        const scale = self.drop_meters / self.range_meters;
        const shift_x = (self.light.x - self.center_x) / self.range_meters;
        const shift_z = (self.light.z - self.center_z) / self.range_meters;
        const depth_scale =
            self.clip_far_meters / (self.clip_far_meters - clip_near_meters);
        return .{ .columns = .{
            .{ scale, 0.0, 0.0, 0.0 },
            .{ -shift_x, -shift_z, -depth_scale, -1.0 },
            .{ 0.0, scale, 0.0, 0.0 },
            .{
                shift_x * self.light.y - scale * self.light.x,
                shift_z * self.light.y - scale * self.light.z,
                depth_scale * (self.light.y - clip_near_meters),
                self.light.y,
            },
        } };
    }
};

pub fn init(device: *const Device) GPUImage.InitError!Self {
    assert(device.surface != .null);
    const depth_image = try GPUImage.init(device, .{
        .width = extent_texels,
        .height = extent_texels,
        .mip_levels = 1,
        .format = ShadowMap.depth_format,
        .usage = .{ .depth_stencil_attachment = true, .sampled = true },
        .aspect_mask = .{ .depth = true },
    });
    depth_image.logSummary("3D player light shadow map");
    return .{ .depth_image = depth_image };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.depth_image.image != .null);
    self.depth_image.deinit(device);
    self.* = undefined;
}

// Goal: the drawing matrix and the lookup in `playerMapBlocker` describe the same map.
// Method: follow each ray from the light through a point down to the ground by hand.
test "Placement stores every point where the light throws its shadow on the ground" {
    const placement = Placement.init(.{
        .origin = Vec3.init(4.1, 5.0, -7.2),
        .ground_center = Vec3.init(3.0, 1.0, -9.0),
        .range_meters = 7.0,
    });
    const view_projection = placement.viewProjection();
    for ([_]Vec3{
        Vec3.init(3.0, 1.0, -9.0),
        Vec3.init(1.2, 2.8, -10.5),
        Vec3.init(6.0, 1.7, -4.0),
        Vec3.init(3.5, -2.0, -8.0),
    }) |point| {
        const drop = placement.light.y - point.y;
        const reach = placement.drop_meters / drop;
        const ground_x = placement.light.x + (point.x - placement.light.x) * reach;
        const ground_z = placement.light.z + (point.z - placement.light.z) * reach;

        const clip = view_projection.mulVec4(.{ point.x, point.y, point.z, 1.0 });
        try std.testing.expectApproxEqAbs(drop, clip[3], 1e-4);
        try std.testing.expectApproxEqAbs(
            (ground_x - placement.center_x) / placement.range_meters,
            clip[0] / clip[3],
            1e-4,
        );
        try std.testing.expectApproxEqAbs(
            (ground_z - placement.center_z) / placement.range_meters,
            clip[1] / clip[3],
            1e-4,
        );
        const near = clip_near_meters;
        const far = placement.clip_far_meters;
        const depth = clip[2] / clip[3];
        try std.testing.expect(depth > 0.0 and depth < 1.0);
        try std.testing.expectApproxEqAbs(drop, near * far / (far - depth * (far - near)), 1e-2);
    }
}

test "Placement moves by whole texels, so shadows do not shimmer while the player walks" {
    const step = Vec3.init(0.33, 0.0, -0.21);
    const ground = Vec3.init(2.013, 0.0, -7.377);
    const light = ground.add(Vec3.init(0.8, 4.0, 1.5));
    const first = Placement.init(.{ .origin = light, .ground_center = ground });
    const moved = Placement.init(.{
        .origin = light.add(step),
        .ground_center = ground.add(step),
    });
    const texel_size_meters = 2.0 * first.range_meters / @as(f32, @floatFromInt(extent_texels));
    for ([_]f32{
        (moved.center_x - first.center_x) / texel_size_meters,
        (moved.center_z - first.center_z) / texel_size_meters,
    }) |shift_texels| {
        try std.testing.expect(shift_texels != 0.0);
        try std.testing.expectApproxEqAbs(@round(shift_texels), shift_texels, 1e-3);
    }
}

test "Placement culls whoever stands out of range" {
    const Frustum = @import("../math.zig").Frustum;
    const ground = Vec3.init(10.0, 0.0, 10.0);
    const placement = Placement.init(.{
        .origin = ground.add(Vec3.init(0.8, 4.0, 1.5)),
        .ground_center = ground,
        .range_meters = 7.0,
    });
    const frustum = Frustum.fromViewProjection(placement.viewProjection(), false);
    const chest = ground.add(Vec3.init(0.0, 1.0, 0.0));
    try std.testing.expect(frustum.intersectsSphere(chest, 0.9));
    try std.testing.expect(frustum.intersectsSphere(chest.add(Vec3.init(-4.0, 0.0, 0.0)), 0.9));
    try std.testing.expect(!frustum.intersectsSphere(chest.add(Vec3.init(-9.0, 0.0, 0.0)), 0.9));
    try std.testing.expect(!frustum.intersectsSphere(chest.add(Vec3.init(0.0, 0.0, 9.0)), 0.9));
}
