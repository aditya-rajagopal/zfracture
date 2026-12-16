const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const PerspectiveCamera = fr.camera.PerspectiveCamera;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;
const Vertex3D = Renderer.Vertex3D;
const DebugView = Renderer.DebugView;
const MeshHandle = Renderer.MeshHandle;
const ModelHandle = Renderer.ModelHandle;
const Lighting3D = Renderer.Lighting3D;
const Shadow3D = Renderer.Shadow3D;
const ShadowQuality = Renderer.ShadowQuality;
const PostProcess3D = Renderer.PostProcess3D;
const Environment3D = Renderer.Environment3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;
const DrawStats3D = Renderer.DrawStats3D;

// sRGB background equivalent to linear `(0.015, 0.017, 0.024)`.
const background_clear_srgb: fr.Color = .{ .r = 0.130, .g = 0.139, .b = 0.168, .a = 1.0 };

const SceneAssets = struct {
    tiled_floor: MeshHandle,
    cube: MeshHandle,
    pyramid: MeshHandle,
    paving_srgb: fr.TextureSRGB,
    cobblestone_srgb: fr.TextureSRGB,
    avocado: ModelHandle,
    water_bottle: ModelHandle,
    font: fr.TexturePremultipliedSRGB,
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;

    var platform: fr.Platform = .empty;
    try platform.init(.{ .title = "GPU 3D testbed", .width = 1280, .height = 720 });
    defer platform.deinit();

    var renderer: VulkanRenderer = undefined;
    try renderer.init(gpa, .{
        .common = .{
            .missing_texture_color = .magenta,
            .draw_count_max = 4096,
        },
        .platform = &platform,
        .application_name = "gpu-3d-testbed",
        .enable_validation = (builtin.mode == .debug),
        .scene_3d = .{},
    });
    defer renderer.deinit(gpa);

    const assets = try loadSceneAssets(io, gpa, &renderer);

    std.log.info(
        "Controls: LMB orbit, RMB pan, Scroll zoom, ESDF ground pan, R reset camera, " ++
            "L sun orbit, V debug view, H shadows, T AgX look, B bloom, [/] exposure EV, " ++
            "Space pause, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    var orbit_camera = OrbitCamera.init();
    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );
    const exposure_ev_step: f32 = 0.25;
    const exposure_ev_limit: f32 = 4.0;

    var input_state: SceneInput = .{};
    var last_frame_timestamp = std.Io.Clock.awake.now(io);
    var elapsed_seconds: f32 = 0.0;
    var light_elapsed_seconds: f32 = 0.0;
    var animation_paused = false;
    var light_orbit_enabled = false;
    var debug_view: DebugView = .lit;
    var shadow_quality: ShadowQuality = .high;
    var use_punchy_look = true;
    var bloom_enabled = true;
    var exposure_ev: f32 = 0.0;

    while (true) {
        const frame_start = std.Io.Clock.awake.now(io);
        const status = platform.pollEvents();
        const events = platform.takeEvents();
        if (status.quit_requested) break;

        const now = std.Io.Clock.awake.now(io);
        const delta_time_seconds: f32 = if (status.blocking_interaction_ended) 0.0 else blk: {
            const elapsed_ns = last_frame_timestamp.durationTo(now).nanoseconds;
            assert(elapsed_ns >= 0);
            const raw_seconds: f32 = @as(f32, @floatFromInt(elapsed_ns)) /
                @as(f32, @floatFromInt(std.time.ns_per_s));
            break :blk std.math.clamp(raw_seconds, 0.0, 0.1);
        };
        last_frame_timestamp = now;

        const action = input_state.processEvents(events);
        if (action.quit) break;
        if (action.toggle_fullscreen) {
            platform.toggleFullscreen();
        }
        if (action.toggle_pause) {
            animation_paused = !animation_paused;
            std.log.info("Animation {s}", .{if (animation_paused) "paused" else "resumed"});
        }
        if (action.toggle_light_orbit) {
            light_orbit_enabled = !light_orbit_enabled;
            std.log.info("Sun orbit {s}", .{if (light_orbit_enabled) "enabled" else "fixed"});
        }
        if (action.cycle_debug_view) {
            debug_view = debug_view.next();
            std.log.info("Debug view: {s}", .{debug_view.label()});
        }
        if (action.cycle_shadow_quality) {
            shadow_quality = shadow_quality.next();
            std.log.info("Shadow quality: {s}", .{shadow_quality.label()});
        }
        if (action.toggle_look_preset) {
            use_punchy_look = !use_punchy_look;
            std.log.info("AgX look: {s}", .{if (use_punchy_look) "punchy" else "default"});
        }
        if (action.toggle_bloom) {
            bloom_enabled = !bloom_enabled;
            std.log.info("Bloom: {s}", .{if (bloom_enabled) "on" else "off"});
        }
        if (action.exposure_ev_steps != 0) {
            const clamped_steps = std.math.clamp(action.exposure_ev_steps, -64, 64);
            const next_exposure_ev = exposure_ev +
                @as(f32, @floatFromInt(clamped_steps)) * exposure_ev_step;
            assert(std.math.isFinite(next_exposure_ev));
            const clamped_ev = std.math.clamp(
                next_exposure_ev,
                -exposure_ev_limit,
                exposure_ev_limit,
            );
            exposure_ev = if (clamped_ev == 0.0) 0.0 else clamped_ev;
            const exposure_sign = if (exposure_ev >= 0.0) "+" else "";
            std.log.info("Exposure: {s}{d:.2} EV", .{ exposure_sign, exposure_ev });
        }
        if (action.reset_camera) {
            orbit_camera.reset();
            std.log.info("Camera reset", .{});
        }
        if (!animation_paused) {
            elapsed_seconds += delta_time_seconds;
        }
        if (light_orbit_enabled) {
            light_elapsed_seconds += delta_time_seconds;
        }

        const live_size = platform.drawableSize();
        if (live_size.width == 0 or live_size.height == 0) {
            if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                break;
            }
            continue;
        }

        const drawable_size = renderer.drawableSize();
        assert(drawable_size.width > 0);
        assert(drawable_size.height > 0);
        orbit_camera.update(input_state, action, drawable_size.height, delta_time_seconds);

        const aspect_ratio: f32 = @as(f32, @floatFromInt(drawable_size.width)) /
            @as(f32, @floatFromInt(drawable_size.height));
        const default_bloom: Renderer.Bloom3D = .{};
        const post_process: PostProcess3D = .{
            .exposure_ev = exposure_ev,
            .look = if (use_punchy_look) .punchy else .default,
            .bloom = .{
                .intensity = if (bloom_enabled) default_bloom.intensity else 0.0,
                .threshold = default_bloom.threshold,
                .soft_knee_fraction = default_bloom.soft_knee_fraction,
                .filter_radius = default_bloom.filter_radius,
            },
        };
        var shadow = Shadow3D.fromQuality(shadow_quality);
        shadow.center = orbit_camera.target;
        shadow.half_extent_meters = 8.0;
        shadow.half_depth_meters = 25.0;

        const environment: Environment3D = .{
            .lighting = buildSceneLighting(light_elapsed_seconds),
            .shadow = shadow,
            .post_process = post_process,
        };
        const command_buffer = renderer.beginDrawing3D(
            background_clear_srgb,
            orbit_camera.camera.view3D(aspect_ratio),
            environment,
        );
        command_buffer.debug_view = debug_view;
        recordShowcaseScene(command_buffer, elapsed_seconds, assets);
        recordHudOverlay(
            command_buffer,
            drawable_size,
            assets.font,
            debug_view,
            shadow_quality,
            use_punchy_look,
            bloom_enabled,
            exposure_ev,
            animation_paused,
            light_orbit_enabled,
            renderer.lastFrameStats3D(),
        );
        const report = renderer.endDrawing3D(command_buffer);
        if (report.shadow_rejected) |rejection| {
            std.log.warn(
                "Shadow resize rejected ({t}); reverting shadow quality",
                .{rejection.reason},
            );
            shadow_quality = if (rejection.active) |active_res| switch (active_res) {
                .low_1024 => .low,
                .medium_2048 => .high,
                .high_4096 => .ultra,
            } else .off;
        }
        if (report.dropped_quad_count > 0 or
            report.dropped_text_byte_count > 0 or
            report.dropped_instance_count > 0)
        {
            std.log.warn(
                "Frame capacity exceeded (quads={d}, text_bytes={d}, instances={d})",
                .{
                    report.dropped_quad_count,
                    report.dropped_text_byte_count,
                    report.dropped_instance_count,
                },
            );
        }
    }
}

fn loadSceneAssets(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
) !SceneAssets {
    var png_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_scratch_arena.deinit();

    const paving_srgb = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        "assets/textures/paving2.png",
        .{},
    );
    assert(paving_srgb != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const cobblestone_srgb = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        "assets/textures/cobblestone.png",
        .{},
    );
    assert(cobblestone_srgb != .missing_texture);

    const tiled_floor = try renderer.createMesh(&tiled_floor_vertices, &unit_cube_indices);
    const cube = try renderer.createMesh(&unit_cube_vertices, &unit_cube_indices);
    const pyramid = try renderer.createMesh(&unit_pyramid_vertices, &unit_pyramid_indices);

    // @TODO(adi): Move runtime GLB loading to a cooked binary asset format in a later phase.
    const avocado = try renderer.loadGLB(
        io,
        gpa,
        "assets/mesh/Avocado.glb",
        .{ .normalize_to_unit_extent = true },
    );
    const water_bottle = try renderer.loadGLB(
        io,
        gpa,
        "assets/mesh/WaterBottle.glb",
        .{ .normalize_to_unit_extent = true },
    );

    const monogram = fr.Renderer.monogram;
    const font = try renderer.createTexturePremultipliedSRGB(gpa, .{
        .width = monogram.width,
        .height = monogram.height,
        .pixels = &monogram.pixels,
    });
    assert(font != .missing_texture);

    return .{
        .tiled_floor = tiled_floor,
        .cube = cube,
        .pyramid = pyramid,
        .paving_srgb = paving_srgb,
        .cobblestone_srgb = cobblestone_srgb,
        .avocado = avocado,
        .water_bottle = water_bottle,
        .font = font,
    };
}

/// Records the floor slab, central glossy cube, an untextured HDR emissive beacon, three orbiting
/// satellites, and the two loaded GLB models (`Avocado.glb` and `WaterBottle.glb`).
fn recordShowcaseScene(
    command_buffer: *CommandBuffer3D,
    elapsed_seconds: f32,
    assets: SceneAssets,
) void {
    assert(std.math.isFinite(elapsed_seconds));
    assert(elapsed_seconds >= 0.0);

    const floor_transform = Transform.init(
        Vec3.init(0.0, -1.65, 0.0),
        Quaternion.identity,
        Vec3.init(10.0, 0.2, 10.0),
    );
    command_buffer.pushMesh(assets.tiled_floor, floor_transform, .{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.85,
        .metallic = 0.0,
        .base_color_texture = assets.cobblestone_srgb,
    });

    const central_rotation = Quaternion.rotateY(elapsed_seconds * 0.7).mul(
        Quaternion.rotateX(elapsed_seconds * 0.45),
    );
    const central_cube_transform = Transform.init(Vec3.zero, central_rotation, Vec3.splat(1.25));
    command_buffer.pushMesh(assets.cube, central_cube_transform, .{
        .base_color = .{ 0.72, 0.16, 0.14, 1.0 },
        .roughness = 0.25,
        .metallic = 0.0,
    });

    // Untextured HDR emissive beacon on the +X side (clear of the r ~= 2.8 orbit ring) exercising
    // solid `emissive_factor > 1.0` with the `white_srgb` fallback; batches with the central cube.
    const beacon_rotation = Quaternion.rotateY(elapsed_seconds * 0.85).mul(
        Quaternion.rotateX(elapsed_seconds * 0.55),
    );
    const beacon_transform = Transform.init(
        Vec3.init(3.4, -0.35 + 0.12 * @sin(elapsed_seconds * 1.6), 0.2),
        beacon_rotation,
        Vec3.splat(0.55),
    );
    command_buffer.pushMesh(assets.cube, beacon_transform, .{
        .base_color = .{ 0.08, 0.03, 0.02, 1.0 },
        .emissive_factor = .{ 8.0, 2.2, 0.35 },
        .roughness = 0.45,
        .metallic = 0.0,
        .cast_shadows = false,
    });

    const orbit_base_angle = elapsed_seconds * 1.15;
    const third_turn: f32 = (2.0 * std.math.pi) / 3.0;

    const satellite_cube_angle = orbit_base_angle;
    const satellite_cube_radius = 1.25 + 0.55 * @sin(satellite_cube_angle * 1.5);
    const satellite_cube_position = Vec3.init(
        @cos(satellite_cube_angle) * satellite_cube_radius,
        @sin(satellite_cube_angle * 2.0) * 0.35,
        @sin(satellite_cube_angle) * satellite_cube_radius,
    );
    const satellite_cube_rotation = Quaternion.rotateZ(elapsed_seconds * 1.4).mul(
        Quaternion.rotateY(-elapsed_seconds * 0.9),
    );
    const satellite_cube_transform = Transform.init(
        satellite_cube_position,
        satellite_cube_rotation,
        Vec3.splat(0.70),
    );
    command_buffer.pushMesh(assets.cube, satellite_cube_transform, .{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.65,
        .metallic = 0.0,
        .base_color_texture = assets.paving_srgb,
    });

    const pyramid_first_angle = orbit_base_angle + third_turn;
    const pyramid_first_radius = 1.45 + 0.60 * @sin(pyramid_first_angle * 1.3);
    const pyramid_first_position = Vec3.init(
        @cos(pyramid_first_angle) * pyramid_first_radius,
        @sin(pyramid_first_angle * 1.7) * 0.65,
        @sin(pyramid_first_angle) * pyramid_first_radius,
    );
    const pyramid_first_rotation = Quaternion.rotateY(elapsed_seconds * 1.25).mul(
        Quaternion.rotateX(elapsed_seconds * 0.75),
    );
    const pyramid_first_transform = Transform.init(
        pyramid_first_position,
        pyramid_first_rotation,
        Vec3.splat(0.88),
    );

    const pyramid_second_angle = orbit_base_angle + (2.0 * third_turn);
    const pyramid_second_radius = 1.45 + 0.60 * @cos(pyramid_second_angle * 1.3);
    const pyramid_second_position = Vec3.init(
        @cos(pyramid_second_angle) * pyramid_second_radius,
        -@sin(pyramid_second_angle * 1.7) * 0.65,
        @sin(pyramid_second_angle) * pyramid_second_radius,
    );
    const pyramid_second_rotation = Quaternion.rotateZ(-elapsed_seconds * 1.1).mul(
        Quaternion.rotateY(elapsed_seconds * 1.5),
    );
    const pyramid_second_transform = Transform.init(
        pyramid_second_position,
        pyramid_second_rotation,
        Vec3.init(1.5, 0.55, 1.0),
    );

    command_buffer.pushMesh(assets.pyramid, pyramid_first_transform, .{
        .base_color = .{ 0.95, 0.72, 0.28, 1.0 },
        .roughness = 0.28,
        .metallic = 1.0,
    });
    command_buffer.pushMesh(assets.pyramid, pyramid_second_transform, .{
        .base_color = .{ 0.86, 0.89, 0.94, 1.0 },
        .roughness = 0.18,
        .metallic = 1.0,
    });

    // Float both GLB models off to the -X side, clear of the r ~= 2.8 orbit ring and well above
    // the y = -1.55 floor slab, with a gentle hover and slow Y rotation.
    const avocado_transform = Transform.init(
        Vec3.init(-3.8, 0.05 + 0.10 * @sin(elapsed_seconds * 1.1), 0.9),
        Quaternion.rotateY(elapsed_seconds * 0.45),
        Vec3.splat(1.40),
    );
    const water_bottle_transform = Transform.init(
        Vec3.init(-3.4, 0.25 + 0.10 * @sin(elapsed_seconds * 1.1 + 1.4), -1.4),
        Quaternion.rotateY(-elapsed_seconds * 0.35),
        Vec3.splat(1.75),
    );
    command_buffer.pushModel(assets.avocado, avocado_transform);
    command_buffer.pushModel(assets.water_bottle, water_bottle_transform);
}

fn recordHudOverlay(
    command_buffer: *CommandBuffer3D,
    drawable_size: fr.Platform.PixelSize,
    font: fr.TexturePremultipliedSRGB,
    debug_view: DebugView,
    shadow_quality: ShadowQuality,
    use_punchy_look: bool,
    bloom_enabled: bool,
    exposure_ev: f32,
    animation_paused: bool,
    light_orbit_enabled: bool,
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

    var text_buffer: [320]u8 = undefined;
    const exposure_sign = if (exposure_ev >= 0.0) "+" else "";
    const hud_text = std.fmt.bufPrint(
        &text_buffer,
        "View[V]: {s} | Shadow[H]: {s} | Look[T]: {s} | Bloom[B]: {s} | EV[[/]]: {s}{d:.2}\n" ++
            "Anim[Space]: {s} | Sun[L]: {s} | 3D: {d} inst / {d} draws (shadow: {d})",
        .{
            debug_view.label(),
            shadow_quality.label(),
            if (use_punchy_look) "punchy" else "default",
            if (bloom_enabled) "on" else "off",
            exposure_sign,
            exposure_ev,
            if (animation_paused) "paused" else "running",
            if (light_orbit_enabled) "orbit" else "fixed",
            stats_3d.instance_count,
            stats_3d.draw_call_count,
            stats_3d.shadow_draw_call_count,
        },
    ) catch return;

    const text_config: fr.Renderer.TextConfig = .{
        .scale = 2,
        .tint_srgb = fr.Color.white,
    };
    const text_size = fr.Renderer.measureText(hud_text, text_config);
    const margin_x: f32 = 14.0;
    const margin_y: f32 = 12.0;
    const padding_x: f32 = 10.0;
    const padding_y: f32 = 6.0;

    ui.pushRect(
        margin_x,
        margin_y,
        text_size.width + padding_x * 2.0,
        text_size.height + padding_y * 2.0,
        .{
            .pivot_fraction_x = 0.0,
            .pivot_fraction_y = 0.0,
            .tint_srgb = .{ .r = 0.05, .g = 0.06, .b = 0.08, .a = 0.68 },
        },
    );
    ui.pushText(margin_x + padding_x, margin_y + padding_y, hud_text, font, text_config);
}

fn buildSceneLighting(light_elapsed_seconds: f32) Lighting3D {
    assert(std.math.isFinite(light_elapsed_seconds));
    assert(light_elapsed_seconds >= 0.0);

    const sun_orbit_speed_radians_per_second: f32 = 0.65;
    const base_sun_azimuth_radians: f32 = std.math.atan2(@as(f32, 0.55), @as(f32, 0.45));
    const sun_azimuth = base_sun_azimuth_radians +
        light_elapsed_seconds * sun_orbit_speed_radians_per_second;
    const horizontal_radius: f32 = @sqrt(@as(f32, 0.55 * 0.55 + 0.45 * 0.45));
    const to_light = Vec3.init(
        @sin(sun_azimuth) * horizontal_radius,
        0.80,
        @cos(sun_azimuth) * horizontal_radius,
    ).normalize();

    return .{
        .to_light = to_light,
        // True HDR linear radiance: metallic GGX specular highlights exceed 1.0 and roll off
        // cleanly through AgX Punchy instead of hard-clipping on the sRGB swapchain.
        .light_color = Vec3.init(4.5, 4.3, 4.0),
        .sky_ambient = Vec3.init(0.12, 0.17, 0.26),
        .ground_ambient = Vec3.init(0.05, 0.04, 0.035),
    };
}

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
        toggle_light_orbit: bool = false,
        cycle_debug_view: bool = false,
        cycle_shadow_quality: bool = false,
        toggle_look_preset: bool = false,
        toggle_bloom: bool = false,
        exposure_ev_steps: i32 = 0,
        reset_camera: bool = false,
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
                        .l => {
                            if (event == .key_pressed) action.toggle_light_orbit = true;
                        },
                        .v => {
                            if (event == .key_pressed) action.cycle_debug_view = true;
                        },
                        .h => {
                            if (event == .key_pressed) action.cycle_shadow_quality = true;
                        },
                        .t => {
                            if (event == .key_pressed) action.toggle_look_preset = true;
                        },
                        .b => {
                            if (event == .key_pressed) action.toggle_bloom = true;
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
                        .r => {
                            if (event == .key_pressed) action.reset_camera = true;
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

/// Demo orbit/pan/zoom controller driving an embedded `fr.camera.PerspectiveCamera`.
const OrbitCamera = struct {
    camera: PerspectiveCamera = .{},
    target: Vec3 = Vec3.zero,
    yaw_radians: f32 = default_yaw_radians,
    pitch_radians: f32 = default_pitch_radians,
    distance: f32 = default_distance,

    const default_yaw_radians: f32 = 0.35;
    const default_pitch_radians: f32 = 0.40;
    const default_distance: f32 = 6.5;
    // Clamp below +/-90 deg so camera forward never becomes collinear with world up.
    const pitch_radians_max: f32 = 1.48;
    const distance_min: f32 = 1.5;
    const distance_max: f32 = 35.0;
    const target_limit: f32 = 100.0;
    const orbit_radians_per_viewport_height: f32 = std.math.pi;
    const zoom_factor_per_step: f32 = 0.90;
    const ground_pan_speed_per_distance: f32 = 0.85;

    fn init() OrbitCamera {
        var controller: OrbitCamera = .{};
        controller.syncCamera();
        return controller;
    }

    fn reset(self: *OrbitCamera) void {
        self.target = Vec3.zero;
        self.yaw_radians = default_yaw_radians;
        self.pitch_radians = default_pitch_radians;
        self.distance = default_distance;
        self.syncCamera();
    }

    fn update(
        self: *OrbitCamera,
        input: SceneInput,
        action: SceneInput.Action,
        viewport_height_pixels: u32,
        delta_time_seconds: f32,
    ) void {
        assert(viewport_height_pixels > 0);
        assert(std.math.isFinite(delta_time_seconds));
        assert(delta_time_seconds >= 0.0);

        const height_pixels: f32 = @floatFromInt(viewport_height_pixels);

        if (action.orbit_delta_x != 0 or action.orbit_delta_y != 0) {
            const radians_per_pixel = orbit_radians_per_viewport_height / height_pixels;
            const next_yaw = self.yaw_radians -
                @as(f32, @floatFromInt(action.orbit_delta_x)) * radians_per_pixel;
            const next_pitch = self.pitch_radians +
                @as(f32, @floatFromInt(action.orbit_delta_y)) * radians_per_pixel;
            assert(std.math.isFinite(next_yaw));
            assert(std.math.isFinite(next_pitch));
            self.yaw_radians = @rem(next_yaw, 2.0 * std.math.pi);
            self.pitch_radians = std.math.clamp(next_pitch, -pitch_radians_max, pitch_radians_max);
            self.syncCamera();
        }

        if (action.scroll_steps != 0) {
            const clamped_steps = std.math.clamp(action.scroll_steps, -64, 64);
            const zoom_multiplier = std.math.pow(
                f32,
                zoom_factor_per_step,
                @as(f32, @floatFromInt(clamped_steps)),
            );
            const next_distance = self.distance * zoom_multiplier;
            assert(std.math.isFinite(next_distance));
            self.distance = std.math.clamp(next_distance, distance_min, distance_max);
        }

        if (action.pan_delta_x != 0 or action.pan_delta_y != 0) {
            const right = self.camera.rightAxis();
            const camera_up = self.camera.upAxis();
            const world_height = 2.0 * self.distance *
                @tan(self.camera.field_of_view_y_radians * 0.5);
            const world_per_pixel = world_height / height_pixels;
            const delta_right = -@as(f32, @floatFromInt(action.pan_delta_x)) * world_per_pixel;
            const delta_up = @as(f32, @floatFromInt(action.pan_delta_y)) * world_per_pixel;
            const pan_offset = right.scale(delta_right).add(camera_up.scale(delta_up));
            self.applyTargetOffset(pan_offset);
        }

        const forward_axis: f32 = @as(f32, if (input.move_forward) 1.0 else 0.0) -
            @as(f32, if (input.move_backward) 1.0 else 0.0);
        const right_axis: f32 = @as(f32, if (input.move_right) 1.0 else 0.0) -
            @as(f32, if (input.move_left) 1.0 else 0.0);
        if (forward_axis != 0.0 or right_axis != 0.0) {
            const input_length = @sqrt(forward_axis * forward_axis + right_axis * right_axis);
            assert(input_length > 0.0);
            const step_distance =
                self.distance * ground_pan_speed_per_distance * delta_time_seconds;
            const ground_forward = Vec3.init(-@sin(self.yaw_radians), 0.0, -@cos(self.yaw_radians));
            const ground_right = Vec3.init(@cos(self.yaw_radians), 0.0, -@sin(self.yaw_radians));
            const move_offset = ground_forward.scale((forward_axis / input_length) * step_distance)
                .add(ground_right.scale((right_axis / input_length) * step_distance));
            self.applyTargetOffset(move_offset);
        }

        self.syncCamera();
        assert(self.pitch_radians >= -pitch_radians_max);
        assert(self.pitch_radians <= pitch_radians_max);
        assert(self.distance >= distance_min);
        assert(self.distance <= distance_max);
    }

    fn applyTargetOffset(self: *OrbitCamera, offset: Vec3) void {
        const next_x = self.target.x + offset.x;
        const next_y = self.target.y + offset.y;
        const next_z = self.target.z + offset.z;
        assert(std.math.isFinite(next_x));
        assert(std.math.isFinite(next_y));
        assert(std.math.isFinite(next_z));
        self.target = .{
            .x = std.math.clamp(next_x, -target_limit, target_limit),
            .y = std.math.clamp(next_y, -target_limit, target_limit),
            .z = std.math.clamp(next_z, -target_limit, target_limit),
        };
    }

    fn syncCamera(self: *OrbitCamera) void {
        const cos_pitch = @cos(self.pitch_radians);
        const offset = Vec3.init(
            cos_pitch * @sin(self.yaw_radians) * self.distance,
            @sin(self.pitch_radians) * self.distance,
            cos_pitch * @cos(self.yaw_radians) * self.distance,
        );
        const eye = self.target.add(offset);
        self.camera.position = eye;
        self.camera.rotation = Quaternion.lookAt(eye, self.target, Vec3.unit_y);
    }
};

fn makeQuadFace(
    corners: [4][3]f32,
    normal: [3]f32,
    uv_u: f32,
    uv_v: f32,
) [4]Vertex3D {
    const edge = Vec3.init(
        corners[1][0] - corners[0][0],
        corners[1][1] - corners[0][1],
        corners[1][2] - corners[0][2],
    ).normalize();
    const tangent = [4]f32{ edge.x, edge.y, edge.z, 1.0 };
    return .{
        .{ .position = corners[0], .normal = normal, .uv = .{ 0.0, uv_v }, .tangent = tangent },
        .{ .position = corners[1], .normal = normal, .uv = .{ uv_u, uv_v }, .tangent = tangent },
        .{ .position = corners[2], .normal = normal, .uv = .{ uv_u, 0.0 }, .tangent = tangent },
        .{ .position = corners[3], .normal = normal, .uv = .{ 0.0, 0.0 }, .tangent = tangent },
    };
}

/// Builds a unit box centered at the origin (6 faces x 4 vertices, CCW outward winding, hard-edge
/// face normals) with configurable UV repeat so tiled slabs share geometry code with unit cubes.
fn makeUnitBoxVertices(top_uv_repeat: f32, side_uv_u: f32, side_uv_v: f32) [24]Vertex3D {
    assert(std.math.isFinite(top_uv_repeat));
    assert(top_uv_repeat > 0.0);
    assert(std.math.isFinite(side_uv_u));
    assert(side_uv_u > 0.0);
    assert(std.math.isFinite(side_uv_v));
    assert(side_uv_v > 0.0);

    const faces = [6][4]Vertex3D{
        // Front (+Z)
        makeQuadFace(
            .{ .{ -0.5, -0.5, 0.5 }, .{ 0.5, -0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ -0.5, 0.5, 0.5 } },
            .{ 0.0, 0.0, 1.0 },
            side_uv_u,
            side_uv_v,
        ),
        // Back (-Z)
        makeQuadFace(
            .{
                .{ 0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, 0.5, -0.5 },
                .{ 0.5, 0.5, -0.5 },
            },
            .{ 0.0, 0.0, -1.0 },
            side_uv_u,
            side_uv_v,
        ),
        // Right (+X)
        makeQuadFace(
            .{ .{ 0.5, -0.5, 0.5 }, .{ 0.5, -0.5, -0.5 }, .{ 0.5, 0.5, -0.5 }, .{ 0.5, 0.5, 0.5 } },
            .{ 1.0, 0.0, 0.0 },
            side_uv_u,
            side_uv_v,
        ),
        // Left (-X)
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, 0.5 },
                .{ -0.5, 0.5, 0.5 },
                .{ -0.5, 0.5, -0.5 },
            },
            .{ -1.0, 0.0, 0.0 },
            side_uv_u,
            side_uv_v,
        ),
        // Top (+Y)
        makeQuadFace(
            .{ .{ -0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, -0.5 }, .{ -0.5, 0.5, -0.5 } },
            .{ 0.0, 1.0, 0.0 },
            top_uv_repeat,
            top_uv_repeat,
        ),
        // Bottom (-Y)
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, 0.5 },
                .{ -0.5, -0.5, 0.5 },
            },
            .{ 0.0, -1.0, 0.0 },
            top_uv_repeat,
            top_uv_repeat,
        ),
    };
    var vertices: [24]Vertex3D = undefined;
    for (faces, 0..) |face, face_index| {
        vertices[face_index * 4 ..][0..4].* = face;
    }
    return vertices;
}

const unit_cube_vertices = makeUnitBoxVertices(1.0, 1.0, 1.0);
// Scaled to 10x0.2x10 in the scene: 5x5 top tiles (2x2 world units/tile) and un-squashed sides.
const tiled_floor_vertices = makeUnitBoxVertices(5.0, 5.0, 0.1);

const unit_cube_indices = [_]u32{
    0, 1, 2, 0, 2, 3, // Front (+Z)
    4, 5, 6, 4, 6, 7, // Back (-Z)
    8, 9, 10, 8, 10, 11, // Right (+X)
    12, 13, 14, 12, 14, 15, // Left (-X)
    16, 17, 18, 16, 18, 19, // Top (+Y)
    20, 21, 22, 20, 22, 23, // Bottom (-Y)
};

// Unit square pyramid (base at y = -0.5, apex at y = +0.5): 4 sloped CCW triangles plus a
// 4-vertex square base, with exact normalized outward face normals.
const pyramid_slope_y: f32 = 1.0 / @as(f32, @sqrt(5.0));
const pyramid_slope_xz: f32 = 2.0 / @as(f32, @sqrt(5.0));

const unit_pyramid_vertices = [_]Vertex3D{
    // Front (+Z slope)
    .{
        .position = .{ -0.5, -0.5, 0.5 },
        .normal = .{ 0.0, pyramid_slope_y, pyramid_slope_xz },
        .uv = .{ 0.0, 1.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ 0.5, -0.5, 0.5 },
        .normal = .{ 0.0, pyramid_slope_y, pyramid_slope_xz },
        .uv = .{ 1.0, 1.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ 0.0, 0.5, 0.0 },
        .normal = .{ 0.0, pyramid_slope_y, pyramid_slope_xz },
        .uv = .{ 0.5, 0.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    // Right (+X slope)
    .{
        .position = .{ 0.5, -0.5, 0.5 },
        .normal = .{ pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 0.0, 1.0 },
        .tangent = .{ 0.0, 0.0, -1.0, 1.0 },
    },
    .{
        .position = .{ 0.5, -0.5, -0.5 },
        .normal = .{ pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 1.0, 1.0 },
        .tangent = .{ 0.0, 0.0, -1.0, 1.0 },
    },
    .{
        .position = .{ 0.0, 0.5, 0.0 },
        .normal = .{ pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 0.5, 0.0 },
        .tangent = .{ 0.0, 0.0, -1.0, 1.0 },
    },
    // Back (-Z slope)
    .{
        .position = .{ 0.5, -0.5, -0.5 },
        .normal = .{ 0.0, pyramid_slope_y, -pyramid_slope_xz },
        .uv = .{ 0.0, 1.0 },
        .tangent = .{ -1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ -0.5, -0.5, -0.5 },
        .normal = .{ 0.0, pyramid_slope_y, -pyramid_slope_xz },
        .uv = .{ 1.0, 1.0 },
        .tangent = .{ -1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ 0.0, 0.5, 0.0 },
        .normal = .{ 0.0, pyramid_slope_y, -pyramid_slope_xz },
        .uv = .{ 0.5, 0.0 },
        .tangent = .{ -1.0, 0.0, 0.0, 1.0 },
    },
    // Left (-X slope)
    .{
        .position = .{ -0.5, -0.5, -0.5 },
        .normal = .{ -pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 0.0, 1.0 },
        .tangent = .{ 0.0, 0.0, 1.0, 1.0 },
    },
    .{
        .position = .{ -0.5, -0.5, 0.5 },
        .normal = .{ -pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 1.0, 1.0 },
        .tangent = .{ 0.0, 0.0, 1.0, 1.0 },
    },
    .{
        .position = .{ 0.0, 0.5, 0.0 },
        .normal = .{ -pyramid_slope_xz, pyramid_slope_y, 0.0 },
        .uv = .{ 0.5, 0.0 },
        .tangent = .{ 0.0, 0.0, 1.0, 1.0 },
    },
    // Base (-Y)
    .{
        .position = .{ -0.5, -0.5, -0.5 },
        .normal = .{ 0.0, -1.0, 0.0 },
        .uv = .{ 0.0, 1.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ 0.5, -0.5, -0.5 },
        .normal = .{ 0.0, -1.0, 0.0 },
        .uv = .{ 1.0, 1.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ 0.5, -0.5, 0.5 },
        .normal = .{ 0.0, -1.0, 0.0 },
        .uv = .{ 1.0, 0.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
    .{
        .position = .{ -0.5, -0.5, 0.5 },
        .normal = .{ 0.0, -1.0, 0.0 },
        .uv = .{ 0.0, 0.0 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
    },
};

const unit_pyramid_indices = [_]u32{
    0, 1, 2, // Front (+Z slope)
    3, 4, 5, // Right (+X slope)
    6, 7, 8, // Back (-Z slope)
    9, 10, 11, // Left (-X slope)
    12, 13, 14, 12, 14, 15, // Base (-Y)
};

fn paceMinimizedFrame(
    platform: *fr.Platform,
    io: std.Io,
    frame_start: std.Io.Timestamp,
    duration: std.Io.Duration,
) !bool {
    assert(duration.nanoseconds > 0);
    platform.paceFrame(io, frame_start, duration) catch |err| switch (err) {
        error.Canceled => return false,
        else => return err,
    };
    return true;
}
