//! Analytical point-light testbed sharing the five-room dungeon architecture from `gpu_3d`.
//!
//! Exercises the three primary ARPG light archetypes together:
//! - One unshadowed player light radius following the T-pose character (movable with ESDF).
//! - Screen-space-shadowed wall torches (glowing cubes on doorway jambs and walls).
//! - Swarms of drifting unshadowed fireflies across all five rooms (stress-testing culling,
//!   priority/downgrade budgets, multi-light specular, and live GPU pass timings).

const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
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
const DungeonAssets = dungeon.DungeonAssets;
const SceneCamera = dungeon.SceneCamera;
const WorkTimingHistory = dungeon.WorkTimingHistory;
const WorkTimingSummary = dungeon.WorkTimingSummary;

const firefly_count_steps = [_]u32{ 64, 128, 200, 0, 24 };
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

// Wall-mounted torches offset ~0.35 m from each brick/metal wall face so the wall behind them
// never self-occludes the screen-space shadow raymarch. The East Alchemist Chamber is left torch-
// free to showcase its emerald and magenta fireflies without overhead torchlight.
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
    // West Arcane Sanctum (cool arcane torch vs. interior baffle wall).
    .{
        .room = .west,
        .position = .{ .x = -10.5, .y = 1.90, .z = -5.30 },
        .mount_offset = .{ .x = 0.0, .y = 0.0, .z = -0.26 },
        .color = .{ .x = 0.32, .y = 0.72, .z = 1.0 },
        .intensity = 4.0,
        .radius = 7.2,
        .phase = 4.2,
    },
    .{
        .room = .west,
        .position = .{ .x = -16.30, .y = 1.90, .z = 2.2 },
        .mount_offset = .{ .x = -0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.66, .z = 0.24 },
        .intensity = 3.8,
        .radius = 7.2,
        .phase = 5.1,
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
    // South Mud Garden.
    .{
        .room = .south,
        .position = .{ .x = -6.30, .y = 1.90, .z = 10.5 },
        .mount_offset = .{ .x = -0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.62, .z = 0.22 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 4.7,
    },
    .{
        .room = .south,
        .position = .{ .x = 6.30, .y = 1.90, .z = 10.5 },
        .mount_offset = .{ .x = 0.26, .y = 0.0, .z = 0.0 },
        .color = .{ .x = 1.0, .y = 0.60, .z = 0.20 },
        .intensity = 3.6,
        .radius = 6.8,
        .phase = 5.6,
    },
};

const RoomSpec = struct {
    bounds: PointLight3D.RoomBounds,
    firefly_color_a: Vec3,
    firefly_color_b: Vec3,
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
        .firefly_color_a = .{ .x = 1.0, .y = 0.62, .z = 0.06 },
        .firefly_color_b = .{ .x = 1.0, .y = 0.32, .z = 0.04 },
    },
    // West Arcane Sanctum: electric cyan and arcane violet wisps.
    .{
        .bounds = .{
            .min_x = -17.0,
            .min_z = -6.0,
            .max_x = -7.0,
            .max_z = 6.0,
        },
        .firefly_color_a = .{ .x = 0.06, .y = 0.84, .z = 1.0 },
        .firefly_color_b = .{ .x = 0.48, .y = 0.18, .z = 1.0 },
    },
    // East Alchemist Chamber: vivid emerald and neon magenta motes.
    .{
        .bounds = .{
            .min_x = 7.0,
            .min_z = -6.0,
            .max_x = 17.0,
            .max_z = 6.0,
        },
        .firefly_color_a = .{ .x = 0.08, .y = 1.0, .z = 0.24 },
        .firefly_color_b = .{ .x = 1.0, .y = 0.10, .z = 0.68 },
    },
    // North Crimson Shrine: crimson ruby and molten gold sparks.
    .{
        .bounds = .{
            .min_x = -7.0,
            .min_z = -15.0,
            .max_x = 7.0,
            .max_z = -6.0,
        },
        .firefly_color_a = .{ .x = 1.0, .y = 0.12, .z = 0.08 },
        .firefly_color_b = .{ .x = 1.0, .y = 0.64, .z = 0.08 },
    },
    // South Mud Garden: spring lime and warm honey fireflies.
    .{
        .bounds = .{
            .min_x = -7.0,
            .min_z = 6.0,
            .max_x = 7.0,
            .max_z = 15.0,
        },
        .firefly_color_a = .{ .x = 0.54, .y = 1.0, .z = 0.08 },
        .firefly_color_b = .{ .x = 1.0, .y = 0.68, .z = 0.08 },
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

    for (&fireflies, 0..) |*firefly, index| {
        const room: Room = @fromBackingInt(@intCast(index % room_specs.len));
        const spec = room_specs[index % room_specs.len];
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
            spec.firefly_color_a.x +
                (spec.firefly_color_b.x - spec.firefly_color_a.x) * tint_t,
            spec.firefly_color_a.y +
                (spec.firefly_color_b.y - spec.firefly_color_a.y) * tint_t,
            spec.firefly_color_a.z +
                (spec.firefly_color_b.z - spec.firefly_color_a.z) * tint_t,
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
            .south => Vec3.init(0.0, 0.0, 10.5),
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
        toggle_sun: bool = false,
        toggle_character_light: bool = false,
        toggle_torches: bool = false,
        toggle_torch_shadows: bool = false,
        cycle_firefly_count: bool = false,
        cycle_debug_view: bool = false,
        toggle_camera_mode: bool = false,
        toggle_gi: bool = false,
        toggle_gi_specular: bool = false,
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
                            if (event == .key_pressed) action.toggle_sun = true;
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
                        .q => {
                            if (event == .key_pressed) action.cycle_firefly_count = true;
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
            .shadowed_point_light_capacity = 4,
        },
    });
    defer renderer.deinit(gpa);

    const assets = try dungeon.loadDungeonAssets(io, gpa, &renderer);
    const fireflies = buildFireflies();

    std.log.info(
        "Controls: ESDF move hero (ARPG) / pan (Orbit), 1-5 room jump, Scroll zoom, " ++
            "C ARPG/Orbit, R reset, N sun, K hero light, L torches, H torch shadows, " ++
            "Q firefly count, G GI, X specular GI, V debug view, U render scale, " ++
            "T AgX look, B bloom, [/] exposure EV, M GPU pass timings, Tab HUD, Space pause, " ++
            "Alt+Enter fullscreen, Esc quit",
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
    var sun_enabled = false;
    var character_light_enabled = true;
    var torches_enabled = true;
    var torch_shadows_enabled = true;
    var firefly_step_index: u32 = 0;
    var gi_enabled = true;
    var gi_specular_enabled = true;
    var render_scale_preset: RenderScalePreset = .target_720p;
    var use_punchy_look = true;
    var bloom_enabled = true;
    var gpu_passes_enabled = renderer.gpuTimingMode() == .passes;
    var hud_visible = true;
    // Interior torchlit dungeon baseline (+3.0 EV = 8x linear exposure vs. outdoor sunlight).
    var exposure_ev: f32 = 3.0;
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
        }

        const action = input.processEvents(events);
        if (action.quit) break;
        if (action.toggle_fullscreen) platform.toggleFullscreen();
        if (action.toggle_pause) animation_paused = !animation_paused;
        if (action.toggle_sun) {
            sun_enabled = !sun_enabled;
            exposure_ev = if (sun_enabled) 0.0 else 3.0;
        }
        if (action.toggle_character_light) character_light_enabled = !character_light_enabled;
        if (action.toggle_torches) torches_enabled = !torches_enabled;
        if (action.toggle_torch_shadows) torch_shadows_enabled = !torch_shadows_enabled;
        if (action.cycle_firefly_count) {
            firefly_step_index = (firefly_step_index + 1) % @as(u32, firefly_count_steps.len);
        }
        if (action.cycle_debug_view) debug_view = debug_view.next();
        if (action.toggle_camera_mode) scene_camera.toggleMode();
        if (action.toggle_gi) gi_enabled = !gi_enabled;
        if (action.toggle_gi_specular) gi_specular_enabled = !gi_specular_enabled;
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
            exposure_ev = std.math.clamp(
                exposure_ev + @as(f32, @floatFromInt(action.exposure_ev_steps)) * 0.25,
                -4.0,
                8.0,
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
        const lighting = dungeon.buildSceneLighting(0.0, sun_enabled);
        const shadow: Shadow3D = .{ .enabled = sun_enabled };
        // Cap interior bounce radiance at 1.25 (10.0 after +3 EV exposure) so real near-torch wall
        // bounce passes untouched while moving metallic/wet specular peaks never strobe GI.
        const gi: GI3D = .{
            .enabled = gi_enabled,
            .specular_enabled = gi_specular_enabled,
            .probe_spacing = .auto,
            .max_bounce_radiance = if (sun_enabled) 16.0 else 1.25,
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
                    .threshold = if (sun_enabled) 1.0 else 0.35,
                },
            },
            .render_scale = render_scale,
            // The four torches nearest the hero cast shadows.
            .point_light_focus = character_position,
        };

        const clear_color = if (sun_enabled) dungeon.background_clear_srgb else fr.Color.black;
        const command_buffer = renderer.beginDrawing3D(clear_color, view, environment);
        command_buffer.debug_view = debug_view;

        const active_firefly_count = firefly_count_steps[@as(usize, firefly_step_index)];
        const to_camera_ground = scene_camera.groundForwardAxis().scale(-1.0);
        recordPointLightScene(
            command_buffer,
            assets,
            &fireflies,
            active_firefly_count,
            character_position,
            character_yaw_radians,
            to_camera_ground,
            elapsed_seconds,
            character_light_enabled,
            torches_enabled,
            torch_shadows_enabled,
        );

        if (hud_visible) {
            recordHudOverlay(
                command_buffer,
                drawable_size,
                assets.font,
                scene_camera.modeLabel(),
                debug_view,
                sun_enabled,
                character_light_enabled,
                torches_enabled,
                torch_shadows_enabled,
                active_firefly_count,
                gi_enabled,
                gi_specular_enabled,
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
    const next_x = std.math.clamp(position.x + direction.x * step, -16.2, 16.2);
    const next_z = std.math.clamp(position.z + direction.z * step, -14.2, 14.2);

    position.* = Vec3.init(next_x, 0.0, next_z);
    yaw_radians.* = std.math.atan2(direction.x, direction.z);
}

/// Pushes one copy of `light` per room it reaches: the character's room, plus the next room while
/// the character approaches the doorway between them.
fn pushCharacterLight(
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
    fireflies: *const [firefly_count_max]Firefly,
    firefly_count: u32,
    character_position: Vec3,
    character_yaw_radians: f32,
    to_camera_ground: Vec3,
    elapsed_seconds: f32,
    character_light_enabled: bool,
    torches_enabled: bool,
    torch_shadows_enabled: bool,
) void {
    assert(firefly_count <= firefly_count_max);

    dungeon.recordDungeonArchitecture(command_buffer, assets, false);

    // T-pose hero character with a small always-on camera-side fill light so vertical torso and
    // leg faces remain readable even when no overhead or nearby room light hits them directly.
    const character_transform = Transform.init(
        character_position,
        Quaternion.rotateY(character_yaw_radians),
        Vec3.splat(0.65),
    );
    command_buffer.pushSkinnedModel(assets.character_large, character_transform, .bind_pose);

    const character_fill_position = Vec3.init(
        character_position.x + to_camera_ground.x * 1.15,
        1.45,
        character_position.z + to_camera_ground.z * 1.15,
    );
    pushCharacterLight(command_buffer, character_position, .{
        .position = character_fill_position,
        .color = Vec3.init(1.0, 0.94, 0.86),
        .intensity = 0.55,
        .radius = 2.3,
        .mode = .fill,
        .priority = 205,
    });

    if (character_light_enabled) {
        // `.fill` so wet floors never reflect a floating bulb above the character's head.
        pushCharacterLight(command_buffer, character_position, .{
            .position = Vec3.init(character_position.x, 2.40, character_position.z),
            .color = Vec3.init(1.0, 0.92, 0.80),
            .intensity = 2.6,
            .radius = 7.5,
            .mode = .fill,
            .priority = 200,
        });
    }

    // Wall-mounted glowing torch cubes; the 4 nearest visible torches to the player win the
    // shadow-caster budget while farther visible torches downgrade cleanly to unshadowed.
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
                .room = torch.room.bounds(),
                .priority = 150,
            });
        }
    }

    // Floating unshadowed fireflies distributed across all five rooms.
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
        // Bright saturated emissive (`0.95` pre-exposure, staying below the `1.25` interior GI
        // bounce cap) lets Radiance Cascades produce smooth colored specular reflections on wet
        // floors and metallic surfaces while analytical point lights stay diffuse-only.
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
            .mode = .fill,
            .room = firefly.room.bounds(),
            .priority = 10,
        });
    }
}

fn recordHudOverlay(
    command_buffer: *CommandBuffer3D,
    drawable_size: fr.Platform.PixelSize,
    font: fr.TexturePremultipliedSRGB,
    camera_mode_label: []const u8,
    debug_view: DebugView,
    sun_enabled: bool,
    character_light_enabled: bool,
    torches_enabled: bool,
    torch_shadows_enabled: bool,
    firefly_count: u32,
    gi_enabled: bool,
    gi_specular_enabled: bool,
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
            "Sun[N]: {s} | HeroLight[K]: {s} | Torches[L]: {s} | TorchShd[H]: {s}\n" ++
            "Fireflies[Q]: {d} | Active Lights: {d} (shd:{d} dng:{d} drop:{d})\n" ++
            "GI[G]: {s} | Spec[X]: {s} | Scale[U]: {s} ({d}x{d})\n" ++
            "Look[T]: {s} | Bloom[B]: {s} | EV[[/]]: {s}{d:.2} | Anim[Spc]: {s}",
        .{
            timing_line,
            camera_mode_label,
            debug_view.label(),
            if (sun_enabled) "on" else "off",
            if (character_light_enabled) "on" else "off",
            if (torches_enabled) "on" else "off",
            if (torch_shadows_enabled) "on" else "off",
            firefly_count,
            stats_3d.point_light_count,
            stats_3d.shadowed_point_light_count,
            stats_3d.downgraded_point_light_count,
            stats_3d.dropped_point_light_count,
            if (gi_enabled) "on" else "off",
            if (gi_specular_enabled) "on" else "off",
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
