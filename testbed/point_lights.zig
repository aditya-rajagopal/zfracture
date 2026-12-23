//! Analytical point-light testbed sharing the five-room dungeon architecture from `gpu_3d`.
//!
//! Exercises the three primary ARPG light archetypes together:
//! - The player's light radius following the character (movable with ESDF).
//! - Shadowed flames: wall torches, a brazier in the west room, and a campfire in the garden with
//!   people and foxes around it.
//! - Swarms of drifting fireflies in the other rooms, with shadows or without (stress-testing
//!   culling, the choice of shadows per pixel, priority/downgrade budgets, multi-light specular,
//!   and live GPU pass timings).
//!
//! A roof covers the building, and an open garden surrounds it. The roof is only drawn while the
//! hero is outside, but it always keeps moonlight out, except through the opening above the
//! courtyard.

const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const Mat4 = fr.math.Mat4;
const animation = fr.animation;
const Renderer = fr.Renderer;
const PointLight3D = Renderer.PointLight3D;
const VulkanRenderer = fr.VulkanRenderer;
const DebugView = Renderer.DebugView;
const Shadow3D = Renderer.Shadow3D;
const GI3D = Renderer.GI3D;
const PostProcess3D = Renderer.PostProcess3D;
const Environment3D = Renderer.Environment3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;
const DrawStats3D = Renderer.DrawStats3D;

const dungeon = @import("dungeon_scene.zig");
const idle_people = @import("idle_people.zig");
const roaming_fox = @import("roaming_fox.zig");
const DungeonAssets = dungeon.DungeonAssets;
const SceneCamera = dungeon.SceneCamera;
const WorkTimingHistory = dungeon.WorkTimingHistory;
const WorkTimingSummary = dungeon.WorkTimingSummary;

const Sky = enum {
    night,
    moon,
    sun,

    fn next(self: Sky) Sky {
        return switch (self) {
            .night => .moon,
            .moon => .sun,
            .sun => .night,
        };
    }
};

const firefly_count_steps = [_]u32{ 64, 128, 200, 0, 24 };
const character_light_intensity_steps = [_]f32{ 0.5, 0.6, 0.8, 1.0, 1.5, 0.4 };
const sunlight_exposure_ev: f32 = 0.0;
/// Exposure for rooms lit by flames, and for the garden at night: 8 times as bright as in sunlight.
const firelight_exposure_ev: f32 = 3.0;
const fire_radius_meters_steps = [_]f32{ 0.3, 0.45, 0.6, 0.75, 0.9 };
const firefly_count_max: u32 = 200;

const RenderScalePreset = enum(u32) {
    target_720p = 0,
    native = 1,
    scale_75 = 2,
    scale_50 = 3,

    fn next(self: RenderScalePreset) RenderScalePreset {
        return switch (self) {
            .target_720p => .native,
            .native => .scale_75,
            .scale_75 => .scale_50,
            .scale_50 => .target_720p,
        };
    }

    fn resolveScale(self: RenderScalePreset, drawable_height: u32) f32 {
        assert(drawable_height > 0);
        return switch (self) {
            .target_720p => std.math.clamp(
                720.0 / @as(f32, @floatFromInt(drawable_height)),
                Environment3D.render_scale_min,
                1.0,
            ),
            .native => 1.0,
            .scale_75 => 0.75,
            .scale_50 => 0.50,
        };
    }

    fn label(self: RenderScalePreset) []const u8 {
        return switch (self) {
            .target_720p => "720p",
            .native => "1.00",
            .scale_75 => "0.75",
            .scale_50 => "0.50",
        };
    }
};

const TorchSpec = struct {
    room: Room,
    position: Vec3,
    mount_offset: Vec3,
    color: Vec3,
    intensity: f32,
    radius: f32,
    phase: f32,
};

// Wall-mounted torches ~0.35 m in front of each brick/metal wall face. The East Alchemist Chamber
// is left torch-free to showcase its emerald and magenta fireflies without overhead torchlight,
// the West Arcane Sanctum because the brazier lights it, and the southern room because the
// campfire does.
const wall_torches = [_]TorchSpec{
    // Courtyard doorway jambs (cast shadows across the four freestanding courtyard columns).
    .{
        .room = .courtyard,
        .position = .{ .x = -6.30, .y = 1.90, .z = -3.6 },
        .mount_offset = .{ .x = -0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.56, .z = 0.18 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 0.0,
    },
    .{
        .room = .courtyard,
        .position = .{ .x = 6.30, .y = 1.90, .z = -3.6 },
        .mount_offset = .{ .x = 0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.58, .z = 0.20 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 1.1,
    },
    .{
        .room = .courtyard,
        .position = .{ .x = -6.30, .y = 1.90, .z = 3.6 },
        .mount_offset = .{ .x = -0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.54, .z = 0.16 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 2.3,
    },
    .{
        .room = .courtyard,
        .position = .{ .x = 6.30, .y = 1.90, .z = 3.6 },
        .mount_offset = .{ .x = 0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.56, .z = 0.18 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 3.4,
    },
    // North Crimson Shrine (flanking the stepped dais and bronze columns).
    .{
        .room = .shrine,
        .position = .{ .x = -3.8, .y = 1.95, .z = -14.30 },
        .mount_offset = .{ .x = 0.0, .y = 0.0, .z = -0.26 },
        .color = .{ .x = 1.0, .y = 0.34, .z = 0.18 },
        .intensity = 4.0,
        .radius = 7.2,
        .phase = 2.8,
    },
    .{
        .room = .shrine,
        .position = .{ .x = 3.8, .y = 1.95, .z = -14.30 },
        .mount_offset = .{ .x = 0.0, .y = 0.0, .z = -0.26 },
        .color = .{ .x = 1.0, .y = 0.36, .z = 0.18 },
        .intensity = 4.0,
        .radius = 7.2,
        .phase = 3.9,
    },
};

const campfire_position: Vec3 = dungeon.camp_center;
const campfire_color: Vec3 = .{ .x = 1.0, .y = 0.47, .z = 0.14 };
const campfire_stone_count: u32 = 9;

/// Ring of stones around the campfire. They never move, so they are part of the height map.
const campfire_stones: [campfire_stone_count]Transform = blk: {
    @setEvalBranchQuota(10_000);
    var stones: [campfire_stone_count]Transform = undefined;
    for (&stones, 0..) |*stone, index| {
        const step: f32 = @floatFromInt(index);
        const angle = step * (2.0 * std.math.pi / @as(f32, campfire_stone_count));
        // Uneven sizes, so the ring does not look machined.
        const size = 0.20 + 0.05 * @sin(step * 2.6);
        stone.* = Transform.init(
            Vec3.init(
                campfire_position.x + 0.62 * @cos(angle),
                size * 0.35,
                campfire_position.z + 0.62 * @sin(angle),
            ),
            Quaternion.rotateY(step * 1.7),
            Vec3.init(size * 1.25, size * 0.9, size),
        );
    }
    break :blk stones;
};

/// In front of the west room's outer wall, clear of the baffle that would hide it from the camera.
const brazier_position: Vec3 = .{ .x = -15.7, .y = 0.0, .z = 1.6 };
const brazier_bowl_top_meters: f32 = 1.0;
const brazier_bowl_width_meters: f32 = 1.1;

/// Slab and pedestal of the brazier. They never move, so they are part of the height map. The
/// pedestal reaches past the rim of the fire's light: rays that rise almost straight up can slip
/// through the bowl, because they skip the first texel of the height map.
const brazier_stones = [_]Transform{
    Transform.init(
        brazier_position.add(Vec3.init(0.0, 0.06, 0.0)),
        Quaternion.identity,
        Vec3.init(1.25, 0.12, 1.25),
    ),
    Transform.init(
        brazier_position.add(Vec3.init(0.0, 0.48, 0.0)),
        Quaternion.identity,
        Vec3.init(0.84, 0.72, 0.84),
    ),
};

/// Four crossed boxes, each as wide as one side of an octagon, together fill the octagonal bowl.
/// It is wider than the pedestal, so its shadow hides the pedestal's.
const brazier_bowl: [4]Transform = blk: {
    @setEvalBranchQuota(10_000);
    var boxes: [4]Transform = undefined;
    const height: f32 = 0.18;
    for (&boxes, 0..) |*box, index| {
        const step: f32 = @floatFromInt(index);
        box.* = Transform.init(
            brazier_position.add(Vec3.init(0.0, brazier_bowl_top_meters - height * 0.5, 0.0)),
            Quaternion.rotateY(step * (std.math.pi / 4.0)),
            Vec3.init(
                brazier_bowl_width_meters,
                height,
                brazier_bowl_width_meters * @tan(std.math.pi / 8.0),
            ),
        );
    }
    break :blk boxes;
};

/// Studs on the corners of the bowl's rim.
const brazier_studs: [8]Transform = blk: {
    @setEvalBranchQuota(10_000);
    var studs: [8]Transform = undefined;
    for (&studs, 0..) |*stud, index| {
        const step: f32 = @floatFromInt(index);
        const angle = (step + 0.5) * (std.math.pi / 4.0);
        const distance = brazier_bowl_width_meters * 0.5;
        stud.* = Transform.init(
            brazier_position.add(Vec3.init(
                distance * @cos(angle),
                brazier_bowl_top_meters + 0.02,
                distance * @sin(angle),
            )),
            Quaternion.rotateY(-angle),
            Vec3.init(0.07, 0.20, 0.07),
        );
    }
    break :blk studs;
};

const CampfireGuest = struct { x: f32, z: f32 };

/// People standing in the clearing around the campfire, facing it. The near side stays open, so
/// the camera sees their lit fronts.
const campfire_guests = [_]CampfireGuest{
    .{ .x = campfire_position.x - 1.3, .z = campfire_position.z - 1.8 },
    .{ .x = campfire_position.x - 2.0, .z = campfire_position.z + 1.1 },
    .{ .x = campfire_position.x + 1.9, .z = campfire_position.z - 0.9 },
};

/// The hero and the campfire's guests, as they stand this frame.
const PeopleFrame = struct {
    model: Renderer.SkinnedModelHandle,
    hero_skin: Renderer.SkinHandle,
    guest_skins: [campfire_guests.len]Renderer.SkinHandle,
};

/// Everything foxes have to walk around.
const fox_obstacles: [1 + campfire_guests.len]roaming_fox.Obstacle = blk: {
    var obstacles: [1 + campfire_guests.len]roaming_fox.Obstacle = undefined;
    obstacles[0] = .{ .x = campfire_position.x, .z = campfire_position.z, .radius_meters = 1.6 };
    for (campfire_guests, obstacles[1..]) |guest, *obstacle| {
        obstacle.* = .{ .x = guest.x, .z = guest.z, .radius_meters = 0.85 };
    }
    break :blk obstacles;
};

const RoomSpec = struct {
    bounds: PointLight3D.RoomBounds,
    /// Each firefly gets a mix of the two. `null` keeps fireflies out of the room.
    firefly_colors: ?[2]Vec3,
};

comptime {
    // Walls hide where each light fades out.
    assert(dungeon.wall_thickness >= PointLight3D.RoomBounds.fade_meters);
}

/// Indexed by `Room`. Bounds follow the wall center lines in `dungeon.brick_dungeon_walls`.
const room_specs = [_]RoomSpec{
    // Central Courtyard: warm golden-amber and fiery orange fireflies.
    .{
        .bounds = .{
            .min_x = -7.0,
            .min_z = -6.0,
            .max_x = 7.0,
            .max_z = 6.0,
        },
        .firefly_colors = .{
            .{ .x = 1.0, .y = 0.62, .z = 0.06 },
            .{ .x = 1.0, .y = 0.32, .z = 0.04 },
        },
    },
    // West Arcane Sanctum: electric cyan and arcane violet wisps.
    .{
        .bounds = .{
            .min_x = -17.0,
            .min_z = -6.0,
            .max_x = -7.0,
            .max_z = 6.0,
        },
        .firefly_colors = .{
            .{ .x = 0.06, .y = 0.84, .z = 1.0 },
            .{ .x = 0.48, .y = 0.18, .z = 1.0 },
        },
    },
    // East Alchemist Chamber: vivid emerald and neon magenta motes.
    .{
        .bounds = .{
            .min_x = 7.0,
            .min_z = -6.0,
            .max_x = 17.0,
            .max_z = 6.0,
        },
        .firefly_colors = .{
            .{ .x = 0.08, .y = 1.0, .z = 0.24 },
            .{ .x = 1.0, .y = 0.10, .z = 0.68 },
        },
    },
    // North Crimson Shrine: crimson ruby and molten gold sparks.
    .{
        .bounds = .{
            .min_x = -7.0,
            .min_z = -15.0,
            .max_x = 7.0,
            .max_z = -6.0,
        },
        .firefly_colors = .{
            .{ .x = 1.0, .y = 0.12, .z = 0.08 },
            .{ .x = 1.0, .y = 0.64, .z = 0.08 },
        },
    },
    // Garden south of the building: the campfire is its only light, so no fireflies.
    .{
        .bounds = .{
            .min_x = -50.0,
            .min_z = 6.0,
            .max_x = 50.0,
            .max_z = 60.0,
        },
        .firefly_colors = null,
    },
};

const Firefly = struct {
    room: Room,
    anchor: Vec3,
    drift_amplitude: Vec3,
    drift_frequency: Vec3,
    phase: f32,
    pulse_speed: f32,
    color: Vec3,
    base_intensity: f32,
    radius: f32,
};

fn buildFireflies() [firefly_count_max]Firefly {
    var fireflies: [firefly_count_max]Firefly = undefined;
    var prng = std.Random.DefaultPrng.init(0x5EED_F12E_F11E);
    const random = prng.random();

    var next_room_index: u32 = 0;
    for (&fireflies) |*firefly| {
        // Take turns, so the first N fireflies are spread evenly for every N.
        while (room_specs[@as(usize, next_room_index)].firefly_colors == null) {
            next_room_index = (next_room_index + 1) % @as(u32, room_specs.len);
        }
        const room: Room = @fromBackingInt(next_room_index);
        const spec = room_specs[@as(usize, next_room_index)];
        next_room_index = (next_room_index + 1) % @as(u32, room_specs.len);
        const color_a, const color_b = spec.firefly_colors.?;
        const wall_margin_meters: f32 = 1.0;
        const min_x = spec.bounds.min_x + wall_margin_meters;
        const max_x = spec.bounds.max_x - wall_margin_meters;
        const min_z = spec.bounds.min_z + wall_margin_meters;
        const max_z = spec.bounds.max_z - wall_margin_meters;
        const anchor_x = min_x + random.float(f32) * (max_x - min_x);
        const anchor_z = min_z + random.float(f32) * (max_z - min_z);
        const anchor_y = 0.65 + random.float(f32) * 1.20;

        const tint_t = random.float(f32);
        const color = Vec3.init(
            color_a.x + (color_b.x - color_a.x) * tint_t,
            color_a.y + (color_b.y - color_a.y) * tint_t,
            color_a.z + (color_b.z - color_a.z) * tint_t,
        );
        firefly.* = .{
            .room = room,
            .anchor = Vec3.init(anchor_x, anchor_y, anchor_z),
            .drift_amplitude = Vec3.init(
                0.35 + random.float(f32) * 0.75,
                0.15 + random.float(f32) * 0.30,
                0.35 + random.float(f32) * 0.75,
            ),
            .drift_frequency = Vec3.init(
                0.45 + random.float(f32) * 0.65,
                0.75 + random.float(f32) * 0.90,
                0.40 + random.float(f32) * 0.65,
            ),
            .phase = random.float(f32) * (2.0 * std.math.pi),
            .pulse_speed = 1.6 + random.float(f32) * 2.4,
            .color = color,
            .base_intensity = 0.75 + random.float(f32) * 0.45,
            .radius = 2.8 + random.float(f32) * 0.8,
        };
    }
    return fireflies;
}

const Room = enum(u32) {
    courtyard = 0,
    west = 1,
    east = 2,
    shrine = 3,
    south = 4,

    fn bounds(self: Room) PointLight3D.RoomBounds {
        return room_specs[@backingInt(self)].bounds;
    }

    fn contains(self: Room, world_position: Vec3) bool {
        const room = self.bounds();
        return world_position.x >= room.min_x and world_position.x <= room.max_x and
            world_position.z >= room.min_z and world_position.z <= room.max_z;
    }

    fn position(self: Room) Vec3 {
        return switch (self) {
            .courtyard => Vec3.init(0.0, 0.0, 1.2),
            .west => Vec3.init(-10.5, 0.0, 0.0),
            .east => Vec3.init(11.0, 0.0, -2.5),
            .shrine => Vec3.init(0.0, 0.0, -9.8),
            .south => Vec3.init(0.4, 0.0, 11.4),
        };
    }
};

const Doorway = struct {
    rooms: [2]Room,
    center_x: f32,
    center_z: f32,
    width_meters: f32,
    /// Axis a character walks along to pass through.
    passage: enum { x, z },

    /// Rises from 0 to 1 as a character walks up to the opening from either side. Stays 0 next to
    /// the wall beside it, so light does not leak through that wall.
    fn approachFade(self: Doorway, position: Vec3) f32 {
        const approach_meters: f32 = 3.0;
        const side_margin_meters: f32 = 0.5;
        const offset_x = @abs(position.x - self.center_x);
        const offset_z = @abs(position.z - self.center_z);
        const forward = if (self.passage == .x) offset_x else offset_z;
        const sideways = if (self.passage == .x) offset_z else offset_x;
        const sideways_outside = @max(sideways - self.width_meters * 0.5, 0.0);
        return std.math.clamp(
            1.0 - @max(forward / approach_meters, sideways_outside / side_margin_meters),
            0.0,
            1.0,
        );
    }
};

/// Openings between the walls in `dungeon.brick_dungeon_walls`. A generated level would get these
/// from the connections between its room tiles.
const doorways = [_]Doorway{
    .{
        .rooms = .{ .courtyard, .west },
        .center_x = -7.0,
        .center_z = 0.0,
        .width_meters = 3.2,
        .passage = .x,
    },
    .{
        .rooms = .{ .courtyard, .east },
        .center_x = 7.0,
        .center_z = 0.0,
        .width_meters = 3.2,
        .passage = .x,
    },
    .{
        .rooms = .{ .courtyard, .shrine },
        .center_x = 0.0,
        .center_z = -6.0,
        .width_meters = 3.6,
        .passage = .z,
    },
    .{
        .rooms = .{ .courtyard, .south },
        .center_x = 0.0,
        .center_z = 6.0,
        .width_meters = 4.0,
        .passage = .z,
    },
};

const SceneInput = struct {
    left_alt: bool = false,
    right_alt: bool = false,
    move_forward: bool = false,
    move_backward: bool = false,
    move_left: bool = false,
    move_right: bool = false,
    orbit_dragging: bool = false,
    pan_dragging: bool = false,
    last_mouse_position: ?fr.event.MousePosition = null,

    const Action = struct {
        quit: bool = false,
        toggle_fullscreen: bool = false,
        toggle_pause: bool = false,
        cycle_sky: bool = false,
        toggle_character_light: bool = false,
        toggle_torches: bool = false,
        toggle_torch_shadows: bool = false,
        toggle_firefly_shadows: bool = false,
        cycle_firefly_count: bool = false,
        cycle_character_light_intensity: bool = false,
        cycle_fire_radius: bool = false,
        cycle_debug_view: bool = false,
        toggle_camera_mode: bool = false,
        toggle_gi: bool = false,
        toggle_gi_specular: bool = false,
        toggle_gi_multi_bounce: bool = false,
        cycle_render_scale: bool = false,
        toggle_look_preset: bool = false,
        toggle_bloom: bool = false,
        toggle_gpu_passes: bool = false,
        toggle_hud: bool = false,
        exposure_ev_steps: i32 = 0,
        reset_camera: bool = false,
        teleport_room: ?Room = null,
        scroll_steps: i32 = 0,
        orbit_delta_x: i32 = 0,
        orbit_delta_y: i32 = 0,
        pan_delta_x: i32 = 0,
        pan_delta_y: i32 = 0,
    };

    fn processEvents(self: *SceneInput, events: []const fr.event.Event) Action {
        var action: Action = .{};
        for (events) |event| {
            switch (event) {
                .key_pressed, .key_repeat, .key_released => |key| {
                    const key_down = event != .key_released;
                    switch (key) {
                        .lalt => self.left_alt = key_down,
                        .ralt => self.right_alt = key_down,
                        .e => self.move_forward = key_down,
                        .d => self.move_backward = key_down,
                        .s => self.move_left = key_down,
                        .f => self.move_right = key_down,
                        .escape => {
                            if (event == .key_pressed) action.quit = true;
                        },
                        .enter => {
                            if (event == .key_pressed and (self.left_alt or self.right_alt)) {
                                action.toggle_fullscreen = true;
                            }
                        },
                        .space => {
                            if (event == .key_pressed) action.toggle_pause = true;
                        },
                        .n => {
                            if (event == .key_pressed) action.cycle_sky = true;
                        },
                        .k => {
                            if (event == .key_pressed) action.toggle_character_light = true;
                        },
                        .l => {
                            if (event == .key_pressed) action.toggle_torches = true;
                        },
                        .h => {
                            if (event == .key_pressed) action.toggle_torch_shadows = true;
                        },
                        .j => {
                            if (event == .key_pressed) action.toggle_firefly_shadows = true;
                        },
                        .q => {
                            if (event == .key_pressed) action.cycle_firefly_count = true;
                        },
                        .o => {
                            if (event == .key_pressed) {
                                action.cycle_character_light_intensity = true;
                            }
                        },
                        .p => {
                            if (event == .key_pressed) action.cycle_fire_radius = true;
                        },
                        .v => {
                            if (event == .key_pressed) action.cycle_debug_view = true;
                        },
                        .c => {
                            if (event == .key_pressed) action.toggle_camera_mode = true;
                        },
                        .g => {
                            if (event == .key_pressed) action.toggle_gi = true;
                        },
                        .x => {
                            if (event == .key_pressed) action.toggle_gi_specular = true;
                        },
                        .y => {
                            if (event == .key_pressed) action.toggle_gi_multi_bounce = true;
                        },
                        .u => {
                            if (event == .key_pressed) action.cycle_render_scale = true;
                        },
                        .t => {
                            if (event == .key_pressed) action.toggle_look_preset = true;
                        },
                        .b => {
                            if (event == .key_pressed) action.toggle_bloom = true;
                        },
                        .m => {
                            if (event == .key_pressed) action.toggle_gpu_passes = true;
                        },
                        .tab => {
                            if (event == .key_pressed) action.toggle_hud = true;
                        },
                        .r => {
                            if (event == .key_pressed) action.reset_camera = true;
                        },
                        .lbracket => {
                            if (event == .key_pressed or event == .key_repeat) {
                                action.exposure_ev_steps -|= 1;
                            }
                        },
                        .rbracket => {
                            if (event == .key_pressed or event == .key_repeat) {
                                action.exposure_ev_steps +|= 1;
                            }
                        },
                        .@"1", .numpad1 => {
                            if (event == .key_pressed) action.teleport_room = .courtyard;
                        },
                        .@"2", .numpad2 => {
                            if (event == .key_pressed) action.teleport_room = .west;
                        },
                        .@"3", .numpad3 => {
                            if (event == .key_pressed) action.teleport_room = .east;
                        },
                        .@"4", .numpad4 => {
                            if (event == .key_pressed) action.teleport_room = .shrine;
                        },
                        .@"5", .numpad5 => {
                            if (event == .key_pressed) action.teleport_room = .south;
                        },
                        else => {},
                    }
                },
                .mouse_pressed => |mouse| {
                    self.last_mouse_position = mouse.pos;
                    if (mouse.button == .left) self.orbit_dragging = true;
                    if (mouse.button == .right) self.pan_dragging = true;
                },
                .mouse_released => |mouse| {
                    self.last_mouse_position = mouse.pos;
                    if (mouse.button == .left) self.orbit_dragging = false;
                    if (mouse.button == .right) self.pan_dragging = false;
                },
                .mouse_move => |position| {
                    if (self.last_mouse_position) |previous| {
                        const delta_x: i32 = @as(i32, position.x) - @as(i32, previous.x);
                        const delta_y: i32 = @as(i32, position.y) - @as(i32, previous.y);
                        if (self.orbit_dragging) {
                            action.orbit_delta_x +|= delta_x;
                            action.orbit_delta_y +|= delta_y;
                        }
                        if (self.pan_dragging) {
                            action.pan_delta_x +|= delta_x;
                            action.pan_delta_y +|= delta_y;
                        }
                    }
                    self.last_mouse_position = position;
                },
                .mouse_scroll => |scroll| {
                    action.scroll_steps +|= @as(i32, scroll.value);
                },
                .reset_keyboard => {
                    self.left_alt = false;
                    self.right_alt = false;
                    self.move_forward = false;
                    self.move_backward = false;
                    self.move_left = false;
                    self.move_right = false;
                },
                .reset_mouse => {
                    self.orbit_dragging = false;
                    self.pan_dragging = false;
                    self.last_mouse_position = null;
                },
                .reset_all => self.* = .{},
            }
        }
        return action;
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;

    var platform: fr.Platform = .empty;
    try platform.init(.{
        .title = "zfracture Point Lights Testbed",
        .width = 1280,
        .height = 720,
    });
    defer platform.deinit();

    var renderer: VulkanRenderer = undefined;
    try renderer.init(gpa, .{
        .common = .{
            .missing_texture_color = .magenta,
            .draw_count_max = 4096,
        },
        .platform = &platform,
        .application_name = "zfracture-point-lights",
        .preferred_present_mode = .immediate_khr,
        .enable_validation = (builtin.mode == .debug),
        .gpu_timing_mode = .passes,
        .scene_3d = .{
            .unshadowed_point_light_capacity = 128,
            .shadowed_point_light_capacity = 96,
        },
    });
    defer renderer.deinit(gpa);

    const assets = try dungeon.loadDungeonAssets(io, gpa, &renderer);
    const fireflies = buildFireflies();
    {
        // A shipped level would load this from a file its build step baked.
        var height_map = try dungeon.bakeSceneryHeightMap(
            io,
            gpa,
            &(campfire_stones ++ brazier_stones ++ brazier_bowl),
        );
        defer height_map.deinit(gpa);
        try renderer.setSceneryHeightMap(&height_map);
    }

    var animation_store = try animation.AnimationStore.init(gpa, .{});
    defer animation_store.deinit(gpa);
    const fox_assets = try roaming_fox.loadFoxAssets(io, gpa, &renderer, &animation_store);
    const fox_node_count = animation_store.skeletonNodeCount(fox_assets.skeleton);
    const fox_joint_count = animation_store.skeletonJointCount(fox_assets.skeleton);
    assert(fox_joint_count == renderer.skinnedModelJointCount(fox_assets.model));

    var fox_poses = try animation.PoseStorage.init(
        gpa,
        1 + roaming_fox.roaming_fox_count, // The foxes' slots start at 1.
        fox_node_count,
    );
    defer fox_poses.deinit(gpa);
    var pose_workspace = try animation.PoseWorkspace.init(gpa, fox_node_count);
    defer pose_workspace.deinit(gpa);
    var foxes = roaming_fox.initRoamingFoxes(fox_assets, &fox_obstacles);
    var fox_skin_matrices: [Renderer.skin_joint_count_max]Mat4 = undefined;
    const person_assets =
        try idle_people.loadPersonAssets(io, gpa, &renderer, &animation_store);
    var people = try idle_people.IdlePeople.init(
        gpa,
        &animation_store,
        person_assets,
        1 + campfire_guests.len, // The hero comes first.
    );
    defer people.deinit(gpa);

    std.log.info(
        "Controls: ESDF move hero (ARPG) / pan (Orbit), 1-5 room jump, Scroll zoom, " ++
            "C ARPG/Orbit, R reset, N night/moon/sun, K hero light, O its brightness, " ++
            "L flames, H flame shadows, P fire size, " ++
            "Q firefly count, J firefly shadows, G GI, X specular GI, Y GI multi-bounce, " ++
            "V debug view, " ++
            "U render scale, T AgX look, B bloom, [/] exposure EV, M GPU pass timings, " ++
            "Tab HUD, Space pause, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    var input: SceneInput = .{};
    var scene_camera = SceneCamera.init();
    var character_position = Room.courtyard.position();
    var character_yaw_radians: f32 = -0.55;
    scene_camera.target = Vec3.init(character_position.x, 0.0, character_position.z);
    scene_camera.syncCamera();

    var debug_view: DebugView = .lit;
    var sky: Sky = .moon;
    var character_light_enabled = true;
    var torches_enabled = true;
    var torch_shadows_enabled = true;
    var firefly_shadows_enabled = true;
    var firefly_step_index: u32 = 0;
    var character_light_step_index: u32 = 0;
    var fire_radius_step_index: u32 = 0;
    var gi_enabled = true;
    var gi_specular_enabled = true;
    var gi_multi_bounce_enabled = (GI3D{}).multi_bounce_enabled;
    var render_scale_preset: RenderScalePreset = .target_720p;
    var use_punchy_look = true;
    var bloom_enabled = true;
    var gpu_passes_enabled = renderer.gpuTimingMode() == .passes;
    var hud_visible = true;
    // Follows the hero in and out of the building. The keys adjust it on top.
    var place_exposure_ev: f32 = firelight_exposure_ev;
    var exposure_adjustment_ev: f32 = 0.0;
    var animation_paused = false;
    var elapsed_seconds: f32 = 0.0;

    const qpc_frequency = fr.tracer.queryPerformanceFrequency();
    assert(qpc_frequency > 0);
    var work_timings: WorkTimingHistory = .{};
    var last_frame_time = std.Io.Clock.awake.now(io);
    const minimized_frame_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );

    while (true) {
        const frame_start = std.Io.Clock.awake.now(io);
        const app_cpu_start_ticks = fr.tracer.queryPerformanceCounter();
        const status = platform.pollEvents();
        const events = platform.takeEvents();
        if (status.quit_requested) break;

        const now = std.Io.Clock.awake.now(io);
        const delta_seconds: f32 = if (status.blocking_interaction_ended)
            0.0
        else blk: {
            const frame_delta_ns = last_frame_time.durationTo(now).nanoseconds;
            assert(frame_delta_ns >= 0);
            const raw_delta_seconds: f32 = @as(f32, @floatFromInt(frame_delta_ns)) /
                @as(f32, @floatFromInt(std.time.ns_per_s));
            break :blk std.math.clamp(raw_delta_seconds, 0.0, 0.1);
        };
        last_frame_time = now;
        if (!animation_paused) {
            elapsed_seconds += delta_seconds;
            for (&foxes) |*fox| {
                fox.update(&animation_store, fox_assets.clips, &fox_obstacles, delta_seconds);
            }
            people.update(&animation_store, delta_seconds);
        }

        const action = input.processEvents(events);
        if (action.quit) break;
        if (action.toggle_fullscreen) platform.toggleFullscreen();
        if (action.toggle_pause) animation_paused = !animation_paused;
        if (action.cycle_sky) {
            sky = sky.next();
            exposure_adjustment_ev = 0.0;
        }
        if (action.toggle_character_light) character_light_enabled = !character_light_enabled;
        if (action.toggle_torches) torches_enabled = !torches_enabled;
        if (action.toggle_torch_shadows) torch_shadows_enabled = !torch_shadows_enabled;
        if (action.toggle_firefly_shadows) firefly_shadows_enabled = !firefly_shadows_enabled;
        if (action.cycle_firefly_count) {
            firefly_step_index = (firefly_step_index + 1) % @as(u32, firefly_count_steps.len);
        }
        if (action.cycle_character_light_intensity) {
            character_light_step_index = (character_light_step_index + 1) %
                @as(u32, character_light_intensity_steps.len);
        }
        if (action.cycle_fire_radius) {
            fire_radius_step_index = (fire_radius_step_index + 1) %
                @as(u32, fire_radius_meters_steps.len);
        }
        if (action.cycle_debug_view) debug_view = debug_view.next();
        if (action.toggle_camera_mode) scene_camera.toggleMode();
        if (action.toggle_gi) gi_enabled = !gi_enabled;
        if (action.toggle_gi_specular) gi_specular_enabled = !gi_specular_enabled;
        if (action.toggle_gi_multi_bounce) {
            gi_multi_bounce_enabled = !gi_multi_bounce_enabled;
            std.log.info("GI multi-bounce: {s}", .{if (gi_multi_bounce_enabled) "on" else "off"});
        }
        if (action.cycle_render_scale) {
            render_scale_preset = render_scale_preset.next();
        }
        if (action.toggle_look_preset) use_punchy_look = !use_punchy_look;
        if (action.toggle_bloom) bloom_enabled = !bloom_enabled;
        if (action.toggle_gpu_passes) {
            gpu_passes_enabled = !gpu_passes_enabled;
            renderer.setGPUTimingMode(if (gpu_passes_enabled) .passes else .total);
            work_timings = .{};
        }
        if (action.toggle_hud) hud_visible = !hud_visible;
        if (action.exposure_ev_steps != 0) {
            exposure_adjustment_ev = std.math.clamp(
                exposure_adjustment_ev +
                    @as(f32, @floatFromInt(action.exposure_ev_steps)) * 0.25,
                -4.0,
                4.0,
            );
        }
        if (action.teleport_room) |room| {
            character_position = room.position();
            scene_camera.target = Vec3.init(character_position.x, 0.0, character_position.z);
            scene_camera.syncCamera();
        }
        if (action.reset_camera) {
            character_position = Room.courtyard.position();
            character_yaw_radians = -0.55;
            scene_camera.reset();
            scene_camera.target = Vec3.init(character_position.x, 0.0, character_position.z);
            scene_camera.syncCamera();
        }

        const live_size = platform.drawableSize();
        if (live_size.width == 0 or live_size.height == 0) {
            const keep_running = try dungeon.paceMinimizedFrame(
                &platform,
                io,
                frame_start,
                minimized_frame_duration,
            );
            if (!keep_running) break;
            continue;
        }
        const drawable_size = renderer.drawableSize();

        if (scene_camera.mode == .arpg) {
            updateCharacterMovement(
                &character_position,
                &character_yaw_radians,
                &scene_camera,
                input,
                delta_seconds,
            );
            scene_camera.target = Vec3.init(character_position.x, 0.0, character_position.z);
            scene_camera.update(
                .{ .scroll_steps = action.scroll_steps },
                drawable_size.height,
                delta_seconds,
            );
        } else {
            scene_camera.update(.{
                .move_forward = input.move_forward,
                .move_backward = input.move_backward,
                .move_left = input.move_left,
                .move_right = input.move_right,
                .scroll_steps = action.scroll_steps,
                .orbit_delta_x = action.orbit_delta_x,
                .orbit_delta_y = action.orbit_delta_y,
                .pan_delta_x = action.pan_delta_x,
                .pan_delta_y = action.pan_delta_y,
            }, drawable_size.height, delta_seconds);
        }

        const aspect_ratio = @as(f32, @floatFromInt(drawable_size.width)) /
            @as(f32, @floatFromInt(drawable_size.height));
        const view = scene_camera.camera.view3D(aspect_ratio);
        const roof_cover = roofCover(character_position);
        var lighting = switch (sky) {
            .night => dungeon.buildSceneLighting(0.0, false),
            .moon => dungeon.buildMoonLighting(),
            .sun => dungeon.buildSceneLighting(0.0, true),
        };
        // The sun outshines every flame, so no single exposure suits both the garden and the rooms.
        // It depends on where the hero is, not on how bright the image is: measuring the image
        // would make it brighter or darker whenever a flame or a dark wall comes into view.
        const outdoor_exposure_ev =
            if (sky == .sun) sunlight_exposure_ev else firelight_exposure_ev;
        const target_exposure_ev =
            std.math.lerp(outdoor_exposure_ev, firelight_exposure_ev, roof_cover);
        const exposure_ease_seconds: f32 = 0.4;
        place_exposure_ev += (target_exposure_ev - place_exposure_ev) *
            (1.0 - @exp(-delta_seconds / exposure_ease_seconds));
        const exposure_ev = place_exposure_ev + exposure_adjustment_ev;
        // Sky light has no direction, so the shadow map cannot keep it out of the rooms.
        lighting.sky_ambient = lighting.sky_ambient.scale(1.0 - roof_cover);
        lighting.ground_ambient = lighting.ground_ambient.scale(1.0 - roof_cover);
        const shadow: Shadow3D = .{ .enabled = sky != .night };
        // Cap interior bounce radiance at 1.25 (10.0 after +3 EV exposure) so real near-torch wall
        // bounce passes untouched while moving metallic/wet specular peaks never strobe GI.
        const gi: GI3D = .{
            .enabled = gi_enabled,
            .specular_enabled = gi_specular_enabled,
            .multi_bounce_enabled = gi_multi_bounce_enabled,
            .probe_spacing = .auto,
            .max_bounce_radiance = if (sky == .sun) std.math.lerp(16.0, 1.25, roof_cover) else 1.25,
        };
        const render_scale = render_scale_preset.resolveScale(drawable_size.height);
        const environment: Environment3D = .{
            .lighting = lighting,
            .shadow = shadow,
            .gi = gi,
            .post_process = .{
                .exposure_ev = exposure_ev,
                .look = if (use_punchy_look) .punchy else .default,
                .bloom = .{
                    .intensity = if (bloom_enabled) 0.06 else 0.0,
                    .threshold = if (sky == .sun) 1.0 else 0.35,
                },
            },
            .render_scale = render_scale,
            // The lights nearest the hero cast shadows, of characters too.
            .point_light_focus = character_position,
        };

        const clear_color = if (sky == .sun) dungeon.background_clear_srgb else fr.Color.black;
        const command_buffer = renderer.beginDrawing3D(clear_color, view, environment);
        command_buffer.debug_view = debug_view;

        for (&foxes) |*fox| {
            const skin_matrices = fox_skin_matrices[0..@as(usize, fox_joint_count)];
            fox.animator.evaluate(
                &animation_store,
                &pose_workspace,
                fox_poses.pose(fox.pose_slot),
                skin_matrices,
            );
            const skin = command_buffer.pushSkinPose(skin_matrices);
            command_buffer.pushSkinnedModel(fox_assets.model, fox.transform(), skin);
        }

        var people_frame: PeopleFrame = .{
            .model = person_assets.model,
            .hero_skin = people.pushSkinPose(&animation_store, command_buffer, 0),
            .guest_skins = undefined,
        };
        for (&people_frame.guest_skins, 1..) |*skin, person_index| {
            skin.* = people.pushSkinPose(
                &animation_store,
                command_buffer,
                @intCast(person_index),
            );
        }

        const active_firefly_count = firefly_count_steps[@as(usize, firefly_step_index)];
        const character_light_intensity =
            character_light_intensity_steps[@as(usize, character_light_step_index)];
        const fire_radius_meters =
            fire_radius_meters_steps[@as(usize, fire_radius_step_index)];
        const to_camera_ground = scene_camera.groundForwardAxis().scale(-1.0);
        // Under an open sky the moon or the sun takes over from the hero's own light.
        const character_light_fade: f32 = if (!character_light_enabled)
            0.0
        else if (sky == .night)
            1.0
        else
            roof_cover;
        dungeon.recordRoof(
            command_buffer,
            assets,
            dungeon.distanceFromBuilding(scene_camera.target) > 0.0,
        );
        recordPointLightScene(
            command_buffer,
            assets,
            &people_frame,
            &fireflies,
            active_firefly_count,
            character_position,
            character_yaw_radians,
            to_camera_ground,
            elapsed_seconds,
            character_light_intensity * character_light_fade,
            character_light_fade,
            fire_radius_meters,
            torches_enabled,
            torch_shadows_enabled,
            firefly_shadows_enabled,
        );

        if (hud_visible) {
            recordHudOverlay(
                command_buffer,
                drawable_size,
                assets.font,
                scene_camera.modeLabel(),
                debug_view,
                sky,
                character_light_enabled,
                character_light_intensity,
                torches_enabled,
                torch_shadows_enabled,
                fire_radius_meters,
                active_firefly_count,
                firefly_shadows_enabled,
                gi_enabled,
                gi_specular_enabled,
                gi_multi_bounce_enabled,
                render_scale_preset.label(),
                render_scale,
                use_punchy_look,
                bloom_enabled,
                gpu_passes_enabled,
                exposure_ev,
                animation_paused,
                work_timings.summary(),
                renderer.lastFrameStats3D(),
            );
        }

        const record_cpu_ns = dungeon.ticksToNs(
            fr.tracer.queryPerformanceCounter() -| app_cpu_start_ticks,
            qpc_frequency,
        );
        const report = renderer.endDrawing3D(command_buffer);
        if (report.presented) {
            work_timings.record(
                record_cpu_ns +| report.renderer_cpu_work_ns,
                report.gpu_work_ns,
                report.gpu_pass_timings_3d,
            );
        }
    }
}

fn updateCharacterMovement(
    position: *Vec3,
    yaw_radians: *f32,
    camera: *const SceneCamera,
    input: SceneInput,
    delta_seconds: f32,
) void {
    const forward_axis: f32 = @as(f32, if (input.move_forward) 1.0 else 0.0) -
        @as(f32, if (input.move_backward) 1.0 else 0.0);
    const right_axis: f32 = @as(f32, if (input.move_right) 1.0 else 0.0) -
        @as(f32, if (input.move_left) 1.0 else 0.0);
    if (forward_axis == 0.0 and right_axis == 0.0) return;

    const length = @sqrt(forward_axis * forward_axis + right_axis * right_axis);
    assert(length > 0.0);
    const move_speed_mps: f32 = 5.5;
    const step = move_speed_mps * delta_seconds;

    const direction = camera.groundForwardAxis().scale(forward_axis / length)
        .add(camera.groundRightAxis().scale(right_axis / length));
    // Walls do not stop the hero, but the building's outline does, and so does the garden's far
    // side, before the ground ends.
    const building_x_max: f32 = 16.2;
    const garden_min_z = Room.south.bounds().min_z;
    const x_max: f32 = if (position.z >= garden_min_z) 30.0 else building_x_max;
    const next_x = std.math.clamp(position.x + direction.x * step, -x_max, x_max);
    const z_min: f32 = if (@abs(next_x) > building_x_max) garden_min_z else -14.2;
    const next_z = std.math.clamp(position.z + direction.z * step, z_min, 40.0);

    position.* = Vec3.init(next_x, 0.0, next_z);
    yaw_radians.* = std.math.atan2(direction.x, direction.z);
}

/// Pushes one copy of `light` per room it reaches: the character's room, plus the next room while
/// the character approaches the doorway between them.
fn pushCharacterFill(
    command_buffer: *CommandBuffer3D,
    character_position: Vec3,
    light: PointLight3D,
) void {
    for (std.enums.values(Room)) |room| {
        var room_light = light;
        room_light.room = room.bounds();
        room_light.intensity *= characterLightFade(room, character_position);
        command_buffer.pushPointLight(room_light);
    }
}

/// 1 anywhere in the building, fading to 0 over the first two meters outside.
fn roofCover(position: Vec3) f32 {
    const fade_meters: f32 = 2.0;
    return @max(1.0 - dungeon.distanceFromBuilding(position) / fade_meters, 0.0);
}

fn characterLightFade(room: Room, character_position: Vec3) f32 {
    if (room.contains(character_position)) return 1.0;
    var fade: f32 = 0.0;
    for (doorways) |doorway| {
        if (doorway.rooms[0] != room and doorway.rooms[1] != room) continue;
        fade = @max(fade, doorway.approachFade(character_position));
    }
    return fade;
}

fn recordPointLightScene(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    people: *const PeopleFrame,
    fireflies: *const [firefly_count_max]Firefly,
    firefly_count: u32,
    character_position: Vec3,
    character_yaw_radians: f32,
    to_camera_ground: Vec3,
    elapsed_seconds: f32,
    character_light_intensity: f32,
    character_light_fade: f32,
    fire_radius_meters: f32,
    torches_enabled: bool,
    torch_shadows_enabled: bool,
    firefly_shadows_enabled: bool,
) void {
    assert(firefly_count <= firefly_count_max);
    assert(character_light_fade >= 0.0);
    assert(character_light_fade <= 1.0);
    assert(character_light_intensity >= 0.0);
    assert(fire_radius_meters > 0.0);

    _ = dungeon.recordDungeonArchitecture(command_buffer, assets, false);

    // Where the hero's own light is off, a small fill light on the camera's side keeps their torso
    // and legs readable. Next to that light it would only wash out their shadow.
    const character_transform = Transform.init(
        character_position,
        Quaternion.rotateY(character_yaw_radians),
        Vec3.splat(idle_people.person_model_scale),
    );
    command_buffer.pushSkinnedModel(people.model, character_transform, people.hero_skin);

    const character_fill_position = Vec3.init(
        character_position.x + to_camera_ground.x * 1.15,
        1.45,
        character_position.z + to_camera_ground.z * 1.15,
    );
    pushCharacterFill(command_buffer, character_position, .{
        .position = character_fill_position,
        .color = Vec3.init(1.0, 0.94, 0.86),
        .intensity = 0.55 * (1.0 - character_light_fade),
        .radius = 2.3,
        .mode = .fill,
        .priority = 205,
    });

    // High up, between the hero and the camera and a little to its right. All shadows then fall
    // the same short way to the upper left of the screen.
    const to_screen_right = Vec3.init(to_camera_ground.z, 0.0, -to_camera_ground.x);
    const light_origin = character_position
        .add(to_camera_ground.scale(1.5))
        .add(to_screen_right.scale(0.8))
        .add(Vec3.unit_y.scale(4.0));

    // Below the 2.6 m walls and 2.85 m pillars, so everything behind them stays dark. Covers about
    // three quarters of the screen's width.
    command_buffer.pushCharacterLight(.{
        .position = Vec3.init(character_position.x, 2.10, character_position.z),
        .color = Vec3.init(1.0, 0.92, 0.80),
        .intensity = character_light_intensity,
        .radius = 11.0,
        .character_shadows = .{
            .origin = light_origin,
            .ground_center = character_position,
        },
    });

    recordCampfire(
        command_buffer,
        assets,
        people,
        elapsed_seconds,
        fire_radius_meters,
        torches_enabled,
        torch_shadows_enabled,
    );

    recordBrazier(
        command_buffer,
        assets,
        elapsed_seconds,
        fire_radius_meters,
        torches_enabled,
        torch_shadows_enabled,
    );

    // Wall-mounted glowing torch cubes.
    if (torches_enabled) {
        const sconce_material = command_buffer.pushMaterial(.{
            .base_color = .{ 0.16, 0.16, 0.18, 1.0 },
            .roughness = 0.45,
            .metallic = 0.90,
            .cast_shadows = false,
        });
        for (wall_torches) |torch| {
            const flicker = 1.0 +
                0.08 * @sin(elapsed_seconds * 7.3 + torch.phase) +
                0.05 * @sin(elapsed_seconds * 13.7 + torch.phase * 2.1);

            // Small iron bracket attached to the wall face under the flame cube.
            const bracket_pos = torch.position
                .add(torch.mount_offset)
                .add(Vec3.init(0.0, -0.14, 0.0));
            command_buffer.pushMesh(
                assets.cube,
                Transform.init(bracket_pos, Quaternion.identity, Vec3.init(0.10, 0.24, 0.10)),
                sconce_material,
            );

            // Keep marker-cube emissive modest in pre-exposure linear HDR (`* 0.55`) so the
            // analytical point light owns direct lighting and small cubes do not strobe GI.
            const torch_material = command_buffer.pushMaterial(.{
                .base_color = .{ 0.10, 0.08, 0.06, 1.0 },
                .emissive_factor = .{
                    torch.color.x * 0.55 * flicker,
                    torch.color.y * 0.55 * flicker,
                    torch.color.z * 0.55 * flicker,
                },
                .roughness = 0.30,
                .metallic = 0.0,
                .cast_shadows = false,
            });
            command_buffer.pushMesh(
                assets.cube,
                Transform.init(torch.position, Quaternion.identity, Vec3.splat(0.14)),
                torch_material,
            );

            command_buffer.pushPointLight(.{
                .position = torch.position,
                .color = torch.color,
                .intensity = torch.intensity * flicker,
                .radius = torch.radius,
                .cast_shadows = torch_shadows_enabled,
                .source_radius_meters = 0.3,
                .character_shadow_distance_meters = 3.5,
                .room = torch.room.bounds(),
                .priority = 150,
            });
        }
    }

    // Floating fireflies, everywhere but in the campfire room.
    for (fireflies[0..@as(usize, firefly_count)]) |firefly| {
        const phase_x = elapsed_seconds * firefly.drift_frequency.x + firefly.phase;
        const phase_y = elapsed_seconds * firefly.drift_frequency.y + firefly.phase * 1.7;
        const phase_z = elapsed_seconds * firefly.drift_frequency.z + firefly.phase * 0.9;
        const position = Vec3.init(
            firefly.anchor.x + firefly.drift_amplitude.x * @sin(phase_x),
            firefly.anchor.y + firefly.drift_amplitude.y * @sin(phase_y),
            firefly.anchor.z + firefly.drift_amplitude.z * @cos(phase_z),
        );
        const pulse = 0.72 + 0.28 * @sin(elapsed_seconds * firefly.pulse_speed + firefly.phase);
        // The point light below supplies the firefly's light and its exact highlight on wet floors.
        // GI cannot place such a small light precisely, and adds a streak that wobbles as it moves.
        const firefly_material = command_buffer.pushMaterial(.{
            .base_color = .{ firefly.color.x, firefly.color.y, firefly.color.z, 1.0 },
            .emissive_factor = .{
                firefly.color.x * 0.95 * pulse,
                firefly.color.y * 0.95 * pulse,
                firefly.color.z * 0.95 * pulse,
            },
            .roughness = 0.30,
            .metallic = 0.0,
            .cast_shadows = false,
            .lights_indirect = false,
        });
        command_buffer.pushMesh(
            assets.cube,
            Transform.init(position, Quaternion.identity, Vec3.splat(0.11)),
            firefly_material,
        );

        command_buffer.pushPointLight(.{
            .position = position,
            .color = firefly.color,
            .intensity = firefly.base_intensity * pulse,
            .radius = firefly.radius,
            .mode = .fill_with_highlight,
            .cast_shadows = firefly_shadows_enabled,
            .source_radius_meters = 0.15,
            .character_shadow_distance_meters = 3.5,
            .room = firefly.room.bounds(),
            .priority = 10,
        });
    }
}

/// Campfire with its ring of stones and the people around it.
fn recordCampfire(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    people: *const PeopleFrame,
    elapsed_seconds: f32,
    radius_meters: f32,
    is_burning: bool,
    casts_shadows: bool,
) void {
    const stone_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.20, 0.19, 0.18, 1.0 },
        .roughness = 0.9,
        .metallic = 0.0,
    });
    for (campfire_stones) |stone| command_buffer.pushMesh(assets.cube, stone, stone_material);

    // The logs lie inside the flames, so they cannot block their light: they stay out of the
    // height map.
    const log_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.10, 0.06, 0.04, 1.0 },
        .roughness = 0.95,
        .metallic = 0.0,
        .cast_shadows = false,
    });
    for (0..3) |index| {
        command_buffer.pushMesh(
            assets.cube,
            Transform.init(
                campfire_position.add(Vec3.init(0.0, 0.07, 0.0)),
                Quaternion.rotateY(@as(f32, @floatFromInt(index)) * (std.math.pi / 3.0)),
                Vec3.init(0.80, 0.11, 0.12),
            ),
            log_material,
        );
    }

    for (campfire_guests, people.guest_skins) |guest, skin| {
        const yaw_radians = std.math.atan2(
            campfire_position.x - guest.x,
            campfire_position.z - guest.z,
        );
        command_buffer.pushSkinnedModel(people.model, Transform.init(
            Vec3.init(guest.x, 0.0, guest.z),
            Quaternion.rotateY(yaw_radians),
            Vec3.splat(idle_people.person_model_scale),
        ), skin);
    }
    if (!is_burning) return;

    const flicker = fireFlicker(elapsed_seconds, 0.0);
    recordFlames(
        command_buffer,
        assets,
        campfire_position.add(Vec3.init(0.0, 0.10, 0.0)),
        flicker,
        elapsed_seconds,
    );

    command_buffer.pushPointLight(.{
        .position = campfire_position.add(Vec3.init(0.0, 0.80, 0.0)),
        .color = campfire_color,
        .intensity = 22.0 * flicker,
        .radius = 10.0,
        .cast_shadows = casts_shadows,
        .source_radius_meters = radius_meters,
        .character_shadow_distance_meters = 3.5,
        .room = Room.south.bounds(),
        .priority = 160,
    });
}

/// Brazier on a pedestal. Its fire burns above the bowl, so the bowl throws a round shadow on the
/// floor around it.
fn recordBrazier(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    elapsed_seconds: f32,
    radius_meters: f32,
    is_burning: bool,
    casts_shadows: bool,
) void {
    assert(radius_meters > 0.0);

    const stone_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.26, 0.23, 0.20, 1.0 },
        .roughness = 0.85,
        .metallic = 0.0,
    });
    for (brazier_stones) |stone| command_buffer.pushMesh(assets.cube, stone, stone_material);

    const bowl_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.20, 0.09, 0.045, 1.0 },
        .roughness = 0.7,
        .metallic = 0.0,
    });
    for (brazier_bowl) |box| command_buffer.pushMesh(assets.cube, box, bowl_material);

    // Left out of the height map as well, or they would cut notches into the bowl's round shadow.
    const stud_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.62, 0.40, 0.20, 1.0 },
        .roughness = 0.5,
        .metallic = 0.6,
        .cast_shadows = false,
    });
    for (brazier_studs) |stud| command_buffer.pushMesh(assets.cube, stud, stud_material);
    if (!is_burning) return;

    const flicker = fireFlicker(elapsed_seconds, 2.0);
    recordFlames(
        command_buffer,
        assets,
        brazier_position.add(Vec3.init(0.0, brazier_bowl_top_meters, 0.0)),
        flicker,
        elapsed_seconds,
    );
    command_buffer.pushPointLight(.{
        // The lower the fire, the wider the bowl's shadow. Here it is about three times as wide as
        // the bowl.
        .position = brazier_position.add(Vec3.init(0.0, brazier_bowl_top_meters + 0.45, 0.0)),
        .color = campfire_color,
        .intensity = 11.0 * flicker,
        .radius = 9.0,
        .cast_shadows = casts_shadows,
        .source_radius_meters = radius_meters,
        .character_shadow_distance_meters = 3.5,
        .room = Room.west.bounds(),
        .priority = 160,
    });
}

/// Brightness of a fire around 1. Fires with different phases do not flicker in step.
fn fireFlicker(elapsed_seconds: f32, phase: f32) f32 {
    const flicker = 1.0 +
        0.07 * @sin(elapsed_seconds * 6.1 + phase) +
        0.05 * @sin(elapsed_seconds * 11.3 + 1.7 + phase);
    assert(flicker > 0.0);
    return flicker;
}

/// Swaying flames that stand on `base_position`.
fn recordFlames(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    base_position: Vec3,
    flicker: f32,
    elapsed_seconds: f32,
) void {
    assert(flicker > 0.0);

    // The fire's point light does the lighting. The flames must not light the room a second time.
    const flame_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.10, 0.05, 0.02, 1.0 },
        .emissive_factor = .{ 1.9 * flicker, 0.62 * flicker, 0.10 * flicker },
        .roughness = 0.9,
        .metallic = 0.0,
        .cast_shadows = false,
        .lights_indirect = false,
    });
    for (0..7) |index| {
        const step: f32 = @floatFromInt(index);
        const angle = step * 2.4;
        const distance = 0.05 * step;
        const sway = 1.0 + 0.18 * @sin(elapsed_seconds * 7.0 + step * 2.1);
        const height = (0.62 - 0.07 * step) * sway;
        command_buffer.pushMesh(
            assets.cube,
            Transform.init(
                base_position.add(Vec3.init(
                    distance * @cos(angle),
                    height * 0.5,
                    distance * @sin(angle),
                )),
                Quaternion.rotateY(angle + elapsed_seconds * 0.7),
                Vec3.init(0.11, height, 0.11),
            ),
            flame_material,
        );
    }
}

fn recordHudOverlay(
    command_buffer: *CommandBuffer3D,
    drawable_size: fr.Platform.PixelSize,
    font: fr.TexturePremultipliedSRGB,
    camera_mode_label: []const u8,
    debug_view: DebugView,
    sky: Sky,
    character_light_enabled: bool,
    character_light_intensity: f32,
    torches_enabled: bool,
    torch_shadows_enabled: bool,
    fire_radius_meters: f32,
    firefly_count: u32,
    firefly_shadows_enabled: bool,
    gi_enabled: bool,
    gi_specular_enabled: bool,
    gi_multi_bounce_enabled: bool,
    render_scale_label: []const u8,
    render_scale: f32,
    use_punchy_look: bool,
    bloom_enabled: bool,
    gpu_passes_enabled: bool,
    exposure_ev: f32,
    animation_paused: bool,
    timings: WorkTimingSummary,
    stats_3d: DrawStats3D,
) void {
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);
    assert(font != .missing_texture);

    const screen_width: f32 = @floatFromInt(drawable_size.width);
    const screen_height: f32 = @floatFromInt(drawable_size.height);
    const ui = command_buffer.beginOverlay2D(.{
        .camera_x = screen_width * 0.5,
        .camera_y = screen_height * 0.5,
        .meters_per_pixel = 1.0,
    });

    var timing_buffer: [64]u8 = undefined;
    const timing_line: []const u8 = if (timings.gpu_ms) |gpu_ms|
        std.fmt.bufPrint(
            &timing_buffer,
            "CPU: {d:.2}ms | GPU: {d:.2}ms | Total: {d:.2}ms",
            .{ timings.cpu_ms, gpu_ms, timings.cpu_ms + gpu_ms },
        ) catch ""
    else
        std.fmt.bufPrint(&timing_buffer, "CPU: {d:.2}ms | GPU: n/a", .{timings.cpu_ms}) catch "";

    const render_extent = Renderer.renderExtent(
        .{ .width = drawable_size.width, .height = drawable_size.height },
        render_scale,
    );
    const exposure_sign = if (exposure_ev >= 0.0) "+" else "";
    var text_buffer: [768]u8 = undefined;
    const hud_text = std.fmt.bufPrint(
        &text_buffer,
        "{s}\n" ++
            "Cam[C]: {s} | View[V]: {s} | Rooms[1-5] | Move[ESDF] | HUD[Tab]\n" ++
            "Sky[N]: {s} | HeroLight[K]: {s} | Bright[O]: {d:.1} | Flames[L]: {s} | " ++
            "FlameShd[H]: {s} | FireSize[P]: {d:.2}m\n" ++
            "Fireflies[Q]: {d} | FlyShd[J]: {s} | " ++
            "Active Lights: {d} (shd:{d} dng:{d} drop:{d})\n" ++
            "GI[G]: {s} | Spec[X]: {s} | Bounce[Y]: {s} | Scale[U]: {s} ({d}x{d})\n" ++
            "Look[T]: {s} | Bloom[B]: {s} | EV[[/]]: {s}{d:.2} | Anim[Spc]: {s}",
        .{
            timing_line,
            camera_mode_label,
            debug_view.label(),
            @tagName(sky),
            if (character_light_enabled) "on" else "off",
            character_light_intensity,
            if (torches_enabled) "on" else "off",
            if (torch_shadows_enabled) "on" else "off",
            fire_radius_meters,
            firefly_count,
            if (firefly_shadows_enabled) "on" else "off",
            stats_3d.point_light_count,
            stats_3d.shadowed_point_light_count,
            stats_3d.downgraded_point_light_count,
            stats_3d.dropped_point_light_count,
            if (gi_enabled) "on" else "off",
            if (gi_specular_enabled) "on" else "off",
            if (gi_multi_bounce_enabled) "multi" else "one",
            render_scale_label,
            render_extent.width,
            render_extent.height,
            if (use_punchy_look) "punchy" else "default",
            if (bloom_enabled) "on" else "off",
            exposure_sign,
            exposure_ev,
            if (animation_paused) "paused" else "run",
        },
    ) catch return;

    const text_scale: u16 = if (drawable_size.height >= 1600) 3 else 2;
    const scale_float: f32 = @floatFromInt(text_scale);
    const text_config: fr.Renderer.TextConfig = .{
        .scale = text_scale,
        .tint_srgb = fr.Color.white,
    };
    const text_size = fr.Renderer.measureText(hud_text, text_config);
    const margin_x: f32 = 5.0 * scale_float;
    const margin_y: f32 = 4.0 * scale_float;
    const padding_x: f32 = 4.0 * scale_float;
    const padding_y: f32 = 2.5 * scale_float;

    const main_box_height = text_size.height + padding_y * 2.0;
    ui.pushRect(
        margin_x,
        margin_y,
        text_size.width + padding_x * 2.0,
        main_box_height,
        .{
            .pivot_fraction_x = 0.0,
            .pivot_fraction_y = 0.0,
            .tint_srgb = .{ .r = 0.05, .g = 0.06, .b = 0.08, .a = 0.72 },
        },
    );
    ui.pushText(margin_x + padding_x, margin_y + padding_y, hud_text, font, text_config);

    var pass_buffer: [480]u8 = undefined;
    const pass_text: []const u8 = if (timings.gpu_passes_ms) |passes| blk: {
        const compute_batched = builtin.os.tag == .macos and
            passes.hiz_ms == 0.0 and
            passes.gi_trace_ms == 0.0 and
            passes.gi_gather_ms == 0.0;
        if (compute_batched) {
            // On Apple Silicon / KosmicKrisp, consecutive compute passes (`Hi-Z`, `GI Trace` /
            // `GI Gather`, and `Bloom`) batch into the preceding graphics encoder's timestamp span.
            const gi_active = gi_enabled and debug_view.usesGI() and
                (debug_view != .gi_specular or gi_specular_enabled);
            const point_lights_active = stats_3d.point_light_count > 0 and debug_view.usesGI();
            const bloom_batched = bloom_enabled and debug_view == .lit and passes.bloom_ms == 0.0;
            const gi_label: []const u8 = if (gi_active) "(batched)" else "   0.00ms";
            const mesh_label: []const u8 = if (point_lights_active)
                "Mesh (+Hi-Z)"
            else if (!gi_active and bloom_batched)
                "Mesh+Comp+B "
            else
                "Mesh (+comp)";
            const point_lights_label: []const u8 = if (point_lights_active and gi_active)
                "PtLights+GI "
            else if (point_lights_active and bloom_batched)
                "PtLights+Blm"
            else
                "Point Lights";
            const composite_label: []const u8 = if (gi_active and bloom_batched)
                "GI Comp+Blm "
            else
                "GI Composite";
            var bloom_label_buffer: [16]u8 = undefined;
            const bloom_label: []const u8 = if (bloom_batched)
                "(batched)"
            else
                std.fmt.bufPrint(&bloom_label_buffer, "  {d:>5.2}ms", .{
                    passes.bloom_ms,
                }) catch return;
            break :blk std.fmt.bufPrint(
                &pass_buffer,
                "GPU Passes[M]\n" ++
                    "Shadow       {d:>5.2}ms\n" ++
                    "{s} {d:>5.2}ms\n" ++
                    "{s} {d:>5.2}ms\n" ++
                    "GI Trace   {s}\n" ++
                    "GI Gather  {s}\n" ++
                    "{s} {d:>5.2}ms\n" ++
                    "Bloom      {s}\n" ++
                    "Tonemap+HUD  {d:>5.2}ms\n" ++
                    "Sum          {d:>5.2}ms",
                .{
                    passes.shadow_ms,
                    mesh_label,
                    passes.mesh_ms,
                    point_lights_label,
                    passes.point_lights_ms,
                    gi_label,
                    gi_label,
                    composite_label,
                    passes.gi_upsample_ms,
                    bloom_label,
                    passes.tonemap_hud_ms,
                    passes.sumMs(),
                },
            ) catch return;
        }
        break :blk std.fmt.bufPrint(
            &pass_buffer,
            "GPU Passes[M]\n" ++
                "Shadow       {d:>5.2}ms\n" ++
                "Mesh         {d:>5.2}ms\n" ++
                "Hi-Z         {d:>5.2}ms\n" ++
                "Point Lights {d:>5.2}ms\n" ++
                "GI Trace     {d:>5.2}ms\n" ++
                "GI Gather    {d:>5.2}ms\n" ++
                "GI Composite {d:>5.2}ms\n" ++
                "Bloom        {d:>5.2}ms\n" ++
                "Tonemap+HUD  {d:>5.2}ms\n" ++
                "Sum          {d:>5.2}ms",
            .{
                passes.shadow_ms,
                passes.mesh_ms,
                passes.hiz_ms,
                passes.point_lights_ms,
                passes.gi_trace_ms,
                passes.gi_gather_ms,
                passes.gi_upsample_ms,
                passes.bloom_ms,
                passes.tonemap_hud_ms,
                passes.sumMs(),
            },
        ) catch return;
    } else if (!gpu_passes_enabled) "GPU Passes[M]: off" else "GPU Passes[M]: n/a";

    const pass_text_scale: u16 = 2;
    const pass_scale_float: f32 = @floatFromInt(pass_text_scale);
    const pass_text_config: fr.Renderer.TextConfig = .{
        .scale = pass_text_scale,
        .tint_srgb = fr.Color.white,
    };
    const pass_text_size = fr.Renderer.measureText(pass_text, pass_text_config);
    const pass_padding_x: f32 = 4.0 * pass_scale_float;
    const pass_padding_y: f32 = 2.5 * pass_scale_float;
    const panel_gap_y: f32 = 3.0 * pass_scale_float;
    const pass_box_y = margin_y + main_box_height + panel_gap_y;

    ui.pushRect(
        margin_x,
        pass_box_y,
        pass_text_size.width + pass_padding_x * 2.0,
        pass_text_size.height + pass_padding_y * 2.0,
        .{
            .pivot_fraction_x = 0.0,
            .pivot_fraction_y = 0.0,
            .tint_srgb = .{ .r = 0.05, .g = 0.06, .b = 0.08, .a = 0.72 },
        },
    );
    ui.pushText(
        margin_x + pass_padding_x,
        pass_box_y + pass_padding_y,
        pass_text,
        font,
        pass_text_config,
    );
}
