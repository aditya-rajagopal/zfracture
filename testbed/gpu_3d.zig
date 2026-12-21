const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const Mat4 = fr.math.Mat4;
const PerspectiveCamera = fr.camera.PerspectiveCamera;
const animation = fr.animation;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;
const Vertex3D = Renderer.Vertex3D;
const DebugView = Renderer.DebugView;
const MeshHandle = Renderer.MeshHandle;
const ModelHandle = Renderer.ModelHandle;
const SkinnedModelHandle = Renderer.SkinnedModelHandle;
const SkinHandle = Renderer.SkinHandle;
const Lighting3D = Renderer.Lighting3D;
const Shadow3D = Renderer.Shadow3D;
const ShadowQuality = Renderer.ShadowQuality;
const GI3D = Renderer.GI3D;
const GIProbeSpacing = Renderer.GIProbeSpacing;
const GPUPassTimings3D = Renderer.GPUPassTimings3D;
const PostProcess3D = Renderer.PostProcess3D;
const Environment3D = Renderer.Environment3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;
const DrawStats3D = Renderer.DrawStats3D;

const FoxLayer = enum {
    locomotion,
    look_around,
};

const roaming_fox_count: u32 = 3;
const fox_model_scale: f32 = 0.015;

// sRGB background equivalent to linear `(0.015, 0.017, 0.024)`.
const background_clear_srgb: fr.Color = .{ .r = 0.130, .g = 0.139, .b = 0.168, .a = 1.0 };

const PBRTextureSet = struct {
    base_color: fr.TextureSRGB,
    orm: fr.TextureLinear,
    normal: fr.TextureLinear,
};

const SceneAssets = struct {
    courtyard_floor: MeshHandle,
    wing_floor: MeshHandle,
    shrine_floor: MeshHandle,
    mud_garden_floor: MeshHandle,
    brick_walls: [brick_dungeon_walls.len]MeshHandle,
    metal_walls: [metallic_accent_walls.len]MeshHandle,
    pillar_shaft: MeshHandle,
    pillar_plinth: MeshHandle,
    shrine_dais: MeshHandle,
    receiver_column: MeshHandle,
    cube: MeshHandle,
    pyramid: MeshHandle,
    cobblestone_srgb: fr.TextureSRGB,
    courtyard_wet_orm: fr.TextureLinear,
    courtyard_wet_normal: fr.TextureLinear,
    bricks: PBRTextureSet,
    mud: PBRTextureSet,
    marble: PBRTextureSet,
    metal: PBRTextureSet,
    avocado: ModelHandle,
    water_bottle: ModelHandle,
    fox_model: SkinnedModelHandle,
    fox_skeleton: animation.SkeletonHandle,
    fox_clips: [3]animation.ClipHandle,
    fox_neck_head_mask: animation.MaskHandle,
    fox_head_node: ?u16,
    character_large: SkinnedModelHandle,
    font: fr.TexturePremultipliedSRGB,
};

const RoamingFoxRender = struct {
    transform: Transform,
    skin: SkinHandle,
    head_model_matrix: ?Mat4,
    emissive_color: [3]f32,
};

const SkinnedSceneFrame = struct {
    fox_skin: SkinHandle,
    fox_head_model_matrix: ?Mat4,
    roaming_foxes: [roaming_fox_count]RoamingFoxRender,
};

const LaunchOptions = struct {
    room: RoomPreset = .courtyard,
    distance_override: ?f32 = null,
    sun_enabled: bool = true,
    gi_enabled: bool = true,
    specular_enabled: bool = true,
    debug_view: DebugView = .lit,
    bloom_enabled: bool = true,
    hud_visible: bool = true,
    animation_paused: bool = false,
    fixed_dt_seconds: ?f32 = null,
    probe_spacing: GIProbeSpacing = (GI3D{}).probe_spacing,
    distance_scale_index: u32 = default_distance_scale_index,
    direction_multiplier: u32 = (GI3D{}).direction_multiplier,
    march_step_index: u32 = 0,
    render_scale_override: ?f32 = null,
    exposure_ev: f32 = 0.0,
    bench_frames: u32 = 0,
    bench_suite: bool = false,

    const RoomPreset = enum {
        courtyard,
        east,
        west,
        shrine,
        fox,

        fn cameraTarget(self: RoomPreset) Vec3 {
            return switch (self) {
                .courtyard => Vec3.zero,
                .east => Vec3.init(13.0, 0.0, -3.2),
                .west => Vec3.init(-14.0, 0.0, 1.2),
                .shrine => Vec3.init(0.0, 0.0, -11.5),
                .fox => Vec3.init(0.0, 0.0, 10.5),
            };
        }
    };

    fn parse(args: std.process.Args, gpa: std.mem.Allocator) !LaunchOptions {
        var iterator = try std.process.Args.Iterator.initAllocator(args, gpa);
        defer iterator.deinit();

        _ = iterator.skip();
        var options: LaunchOptions = .{};
        while (iterator.next()) |argument| {
            if (std.mem.eql(u8, argument, "--no-hud")) {
                options.hud_visible = false;
            } else if (std.mem.eql(u8, argument, "--pause")) {
                options.animation_paused = true;
            } else if (std.mem.eql(u8, argument, "--fixed-dt")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseFloat(f32, value)) |parsed| {
                    if (std.math.isFinite(parsed) and parsed > 0.0 and parsed <= 0.1) {
                        options.fixed_dt_seconds = parsed;
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--room")) {
                const value = iterator.next() orelse continue;
                if (std.mem.eql(u8, value, "courtyard")) {
                    options.room = .courtyard;
                } else if (std.mem.eql(u8, value, "east")) {
                    options.room = .east;
                } else if (std.mem.eql(u8, value, "west")) {
                    options.room = .west;
                } else if (std.mem.eql(u8, value, "shrine")) {
                    options.room = .shrine;
                } else if (std.mem.eql(u8, value, "fox")) {
                    options.room = .fox;
                }
            } else if (std.mem.eql(u8, argument, "--distance")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseFloat(f32, value)) |parsed| {
                    if (std.math.isFinite(parsed) and parsed > 0.0) {
                        options.distance_override = parsed;
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--sun")) {
                const value = iterator.next() orelse continue;
                options.sun_enabled = !std.mem.eql(u8, value, "off");
            } else if (std.mem.eql(u8, argument, "--gi")) {
                const value = iterator.next() orelse continue;
                options.gi_enabled = !std.mem.eql(u8, value, "off");
            } else if (std.mem.eql(u8, argument, "--bloom")) {
                const value = iterator.next() orelse continue;
                options.bloom_enabled = !std.mem.eql(u8, value, "off");
            } else if (std.mem.eql(u8, argument, "--spec")) {
                const value = iterator.next() orelse continue;
                options.specular_enabled = !std.mem.eql(u8, value, "off");
            } else if (std.mem.eql(u8, argument, "--view")) {
                const value = iterator.next() orelse continue;
                if (std.mem.eql(u8, value, "lit")) {
                    options.debug_view = .lit;
                } else if (std.mem.eql(u8, value, "gi_specular")) {
                    options.debug_view = .gi_specular;
                } else if (std.mem.eql(u8, value, "gi_irradiance")) {
                    options.debug_view = .gi_irradiance;
                }
            } else if (std.mem.eql(u8, argument, "--probe")) {
                const value = iterator.next() orelse continue;
                if (std.mem.eql(u8, value, "4")) {
                    options.probe_spacing = .fine_4px;
                } else if (std.mem.eql(u8, value, "8")) {
                    options.probe_spacing = .medium_8px;
                } else if (std.mem.eql(u8, value, "16")) {
                    options.probe_spacing = .coarse_16px;
                }
            } else if (std.mem.eql(u8, argument, "--dist")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseFloat(f32, value)) |parsed| {
                    if (std.math.isFinite(parsed)) {
                        for (distance_scale_steps, 0..) |step, index| {
                            if (step == parsed) options.distance_scale_index = @intCast(index);
                        }
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--dirs")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseInt(u32, value, 10)) |parsed| {
                    if (parsed >= 1 and std.math.isPowerOfTwo(parsed) and
                        parsed <= GI3D.direction_multiplier_max)
                    {
                        options.direction_multiplier = parsed;
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--step")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseInt(u32, value, 10)) |parsed| {
                    for (march_step_pixels_steps, 0..) |step, index| {
                        if (step == parsed) options.march_step_index = @intCast(index);
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--scale")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseFloat(f32, value)) |parsed| {
                    if (std.math.isFinite(parsed) and
                        parsed >= Environment3D.render_scale_min and
                        parsed <= Environment3D.render_scale_max)
                    {
                        options.render_scale_override = parsed;
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--ev")) {
                const value = iterator.next() orelse continue;
                if (std.fmt.parseFloat(f32, value)) |parsed| {
                    if (std.math.isFinite(parsed)) {
                        options.exposure_ev = std.math.clamp(parsed, -4.0, 4.0);
                    }
                } else |_| {}
            } else if (std.mem.eql(u8, argument, "--bench-frames")) {
                const value = iterator.next() orelse continue;
                options.bench_frames = std.fmt.parseInt(u32, value, 10) catch 0;
            } else if (std.mem.eql(u8, argument, "--bench-suite")) {
                options.bench_suite = true;
                options.animation_paused = true;
                options.bloom_enabled = false;
            }
        }
        return options;
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;
    const launch = try LaunchOptions.parse(init.minimal.args, gpa);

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
        .preferred_present_mode = .immediate_khr,
        .enable_validation = (builtin.mode == .debug),
        .enable_gpu_timestamps = true,
        .scene_3d = .{},
    });
    defer renderer.deinit(gpa);

    var animation_store = try animation.AnimationStore.init(gpa, .{});
    defer animation_store.deinit(gpa);

    const assets = try loadSceneAssets(io, gpa, &renderer, &animation_store);
    const fox_node_count = animation_store.skeletonNodeCount(assets.fox_skeleton);
    const fox_joint_count = animation_store.skeletonJointCount(assets.fox_skeleton);
    assert(fox_joint_count == renderer.skinnedModelJointCount(assets.fox_model));

    var pose_storage = try animation.PoseStorage.init(
        gpa,
        1 + roaming_fox_count,
        fox_node_count,
    );
    defer pose_storage.deinit(gpa);

    var pose_workspace = try animation.PoseWorkspace.init(gpa, fox_node_count);
    defer pose_workspace.deinit(gpa);

    var fox_animator = animation.Animator(FoxLayer).init(assets.fox_skeleton);
    var active_fox_clip_index: u32 = 1; // Start on `Walk`.
    fox_animator.play(.locomotion, assets.fox_clips[active_fox_clip_index], .{
        .loop = true,
        .transition_seconds = 0.0,
    });
    var roaming_foxes = initRoamingFoxes(
        assets.fox_skeleton,
        assets.fox_neck_head_mask,
        assets.fox_clips,
    );
    var fox_skin_matrices: [Renderer.skin_joint_count_max]Mat4 = undefined;

    std.log.info(
        "Controls: ESDF ground pan, Scroll zoom, C ARPG/Orbit (Orbit: LMB orbit, RMB pan), " ++
            "R reset camera, 1/2/3 Fox clip (Survey/Walk/Run), N sun on/off, L sun orbit, " ++
            "V debug view, ,/. Hi-Z mip, G GI on/off, X specular GI on/off, " ++
            "P GI probe spacing, U render scale, J GI march step, " ++
            "O GI distance scale, I GI directions, H shadows, T AgX look, B bloom, " ++
            "[/] exposure EV, K hot-swap floor texture, M GPU timestamps, Tab HUD on/off, " ++
            "Space pause, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    var reload_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer reload_scratch_arena.deinit();
    var floor_texture_swapped = false;

    var scene_camera = SceneCamera.init();
    scene_camera.target = launch.room.cameraTarget();
    if (launch.distance_override) |distance| {
        scene_camera.distance = std.math.clamp(
            distance,
            SceneCamera.arpg_distance_min,
            SceneCamera.arpg_distance_max,
        );
    }
    scene_camera.syncCamera();
    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );
    const exposure_ev_step: f32 = 0.25;
    const exposure_ev_limit: f32 = 4.0;

    var input_state: SceneInput = .{};
    const qpc_frequency = fr.tracer.queryPerformanceFrequency();
    assert(qpc_frequency > 0);
    var work_timings: WorkTimingHistory = .{};
    var last_frame_timestamp = std.Io.Clock.awake.now(io);
    var elapsed_seconds: f32 = 0.0;
    var light_elapsed_seconds: f32 = 0.0;
    var animation_paused = launch.animation_paused;
    var sun_enabled = launch.sun_enabled;
    var light_orbit_enabled = false;
    var debug_view: DebugView = launch.debug_view;
    var debug_hiz_mip: u32 = 0;
    var shadow_quality: ShadowQuality = .high;
    var gi_enabled = launch.gi_enabled;
    var gi_specular_enabled = launch.specular_enabled;
    var gi_probe_spacing: GIProbeSpacing = launch.probe_spacing;
    var render_scale_index: u32 = 0;
    var render_scale_override: ?f32 = launch.render_scale_override;
    var march_step_index: u32 = launch.march_step_index;
    var distance_scale_index: u32 = launch.distance_scale_index;
    var direction_multiplier: u32 = launch.direction_multiplier;
    var use_punchy_look = true;
    var bloom_enabled = launch.bloom_enabled;
    var gpu_timestamps_enabled = renderer.gpuTimestampsEnabled();
    var hud_visible = launch.hud_visible;
    var exposure_ev: f32 = launch.exposure_ev;
    var presented_frame_count: u32 = 0;

    const BenchCase = struct {
        room: LaunchOptions.RoomPreset,
        sun_enabled: bool,
        specular_enabled: bool,
        gi_enabled: bool = true,
    };
    const bench_cases = [_]BenchCase{
        .{
            .room = .courtyard,
            .sun_enabled = true,
            .specular_enabled = false,
            .gi_enabled = false,
        },
        .{ .room = .courtyard, .sun_enabled = true, .specular_enabled = false },
        .{ .room = .courtyard, .sun_enabled = true, .specular_enabled = true },
        .{ .room = .east, .sun_enabled = false, .specular_enabled = false },
        .{ .room = .east, .sun_enabled = false, .specular_enabled = true },
        .{ .room = .west, .sun_enabled = false, .specular_enabled = false },
        .{ .room = .west, .sun_enabled = false, .specular_enabled = true },
        .{ .room = .shrine, .sun_enabled = false, .specular_enabled = false },
        .{ .room = .shrine, .sun_enabled = false, .specular_enabled = true },
    };
    const bench_initial_warmup_frames: u32 = 96;
    const bench_warmup_frames: u32 = 24;
    const bench_measure_frames: u32 = WorkTimingHistory.sample_count_max;
    var bench_case_index: u32 = 0;
    var bench_case_frames: u32 = 0;
    if (launch.bench_suite) {
        const first_case = bench_cases[0];
        scene_camera.target = first_case.room.cameraTarget();
        scene_camera.syncCamera();
        sun_enabled = first_case.sun_enabled;
        gi_enabled = first_case.gi_enabled;
        gi_specular_enabled = first_case.specular_enabled;
        debug_view = .lit;
        bloom_enabled = false;
        hud_visible = false;
    }

    while (true) {
        const frame_start = std.Io.Clock.awake.now(io);
        const app_cpu_start_ticks = fr.tracer.queryPerformanceCounter();
        const status = platform.pollEvents();
        const events = platform.takeEvents();
        if (status.quit_requested) break;

        const now = std.Io.Clock.awake.now(io);
        const delta_time_seconds: f32 = if (status.blocking_interaction_ended)
            0.0
        else if (launch.fixed_dt_seconds) |fixed_dt|
            fixed_dt
        else blk: {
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
        if (action.toggle_sun) {
            sun_enabled = !sun_enabled;
            std.log.info("Sun & ambient {s}", .{if (sun_enabled) "enabled" else "off (GI-only)"});
        }
        if (action.toggle_light_orbit) {
            light_orbit_enabled = !light_orbit_enabled;
            std.log.info("Sun orbit {s}", .{if (light_orbit_enabled) "enabled" else "fixed"});
        }
        if (action.cycle_debug_view) {
            debug_view = debug_view.next();
            std.log.info("Debug view: {s}", .{debug_view.label()});
        }
        if (action.toggle_camera_mode) {
            scene_camera.toggleMode();
            std.log.info("Camera mode: {s}", .{scene_camera.modeLabel()});
        }
        if (action.cycle_shadow_quality) {
            shadow_quality = shadow_quality.next();
            std.log.info("Shadow quality: {s}", .{shadow_quality.label()});
        }
        if (action.toggle_gi) {
            gi_enabled = !gi_enabled;
            std.log.info("GI: {s}", .{if (gi_enabled) "on" else "off"});
        }
        if (action.toggle_gi_specular) {
            gi_specular_enabled = !gi_specular_enabled;
            std.log.info("Specular GI: {s}", .{if (gi_specular_enabled) "on" else "off"});
        }
        if (action.cycle_direction_multiplier) {
            direction_multiplier = if (direction_multiplier >= GI3D.direction_multiplier_max)
                1
            else
                direction_multiplier * 2;
            std.log.info("GI direction multiplier: {d}x", .{direction_multiplier});
        }
        if (action.cycle_distance_scale) {
            distance_scale_index =
                (distance_scale_index + 1) % @as(u32, distance_scale_steps.len);
            std.log.info(
                "GI cascade 0 distance scale: {d:.1}",
                .{distance_scale_steps[distance_scale_index]},
            );
        }
        if (action.cycle_march_step) {
            march_step_index = (march_step_index + 1) % @as(u32, march_step_pixels_steps.len);
            std.log.info(
                "GI march step max: {d}px",
                .{march_step_pixels_steps[march_step_index]},
            );
        }
        if (action.cycle_render_scale) {
            render_scale_override = null;
            render_scale_index = (render_scale_index + 1) % @as(u32, render_scale_steps.len);
            std.log.info("Render scale: {d:.2}", .{render_scale_steps[render_scale_index]});
        }
        if (action.cycle_gi_probe_spacing) {
            gi_probe_spacing = gi_probe_spacing.next();
            std.log.info("GI probe spacing: {s}", .{gi_probe_spacing.label()});
        }
        if (action.toggle_look_preset) {
            use_punchy_look = !use_punchy_look;
            std.log.info("AgX look: {s}", .{if (use_punchy_look) "punchy" else "default"});
        }
        if (action.toggle_bloom) {
            bloom_enabled = !bloom_enabled;
            std.log.info("Bloom: {s}", .{if (bloom_enabled) "on" else "off"});
        }
        if (action.toggle_gpu_timestamps) {
            gpu_timestamps_enabled = !gpu_timestamps_enabled;
            renderer.setGPUTimestampsEnabled(gpu_timestamps_enabled);
            work_timings = .{};
            std.log.info("GPU timestamps: {s}", .{if (gpu_timestamps_enabled) "on" else "off"});
        }
        if (action.toggle_hud) {
            hud_visible = !hud_visible;
            std.log.info("HUD: {s}", .{if (hud_visible) "on" else "off"});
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
            scene_camera.reset();
            std.log.info("Camera reset ({s})", .{scene_camera.modeLabel()});
        }
        if (action.swap_floor_texture) {
            const next_swapped = !floor_texture_swapped;
            const next_path: []const u8 = if (next_swapped)
                "assets/textures/paving2.png"
            else
                "assets/textures/cobblestone.png";
            defer _ = reload_scratch_arena.reset(.retain_capacity);
            if (renderer.reloadTextureSRGB(
                io,
                gpa,
                reload_scratch_arena.allocator(),
                assets.cobblestone_srgb,
                next_path,
                .{},
            )) {
                floor_texture_swapped = next_swapped;
                std.log.info("Hot-swapped floor texture -> {s}", .{next_path});
            } else |err| {
                std.log.err("Failed to hot-swap floor texture to {s}: {t}", .{ next_path, err });
            }
        }
        if (action.select_fox_clip) |clip_index| {
            active_fox_clip_index = clip_index;
            const clip = assets.fox_clips[@as(usize, clip_index)];
            fox_animator.play(.locomotion, clip, .{
                .loop = true,
                .transition_seconds = 0.25,
                .start_phase = .match_layer,
            });
            std.log.info("Fox clip: {s}", .{animation_store.clipName(clip)});
        }
        if (!animation_paused) {
            elapsed_seconds += delta_time_seconds;
            _ = fox_animator.update(&animation_store, delta_time_seconds);
            for (&roaming_foxes) |*fox| {
                fox.update(&animation_store, assets.fox_clips, delta_time_seconds);
            }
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
        const hiz_mip_max: u32 = std.math.log2_int(
            u32,
            @max(drawable_size.width, drawable_size.height),
        );
        if (action.hiz_mip_steps != 0) {
            const next_mip = @as(i64, debug_hiz_mip) + action.hiz_mip_steps;
            debug_hiz_mip = @intCast(std.math.clamp(next_mip, 0, @as(i64, hiz_mip_max)));
            std.log.info("Hi-Z inspect mip: {d}/{d}", .{ debug_hiz_mip, hiz_mip_max });
        } else {
            debug_hiz_mip = @min(debug_hiz_mip, hiz_mip_max);
        }

        scene_camera.update(input_state, action, drawable_size.height, delta_time_seconds);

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
        shadow.center = Vec3.init(scene_camera.target.x, 0.0, scene_camera.target.z);
        shadow.half_extent_meters = 18.0;
        shadow.half_depth_meters = 35.0;

        const gi: GI3D = .{
            .enabled = gi_enabled,
            .specular_enabled = gi_specular_enabled,
            .probe_spacing = gi_probe_spacing,
            .march_step_pixels_max = march_step_pixels_steps[march_step_index],
            .cascade_zero_distance_scale = distance_scale_steps[distance_scale_index],
            .direction_multiplier = direction_multiplier,
        };
        const active_render_scale =
            render_scale_override orelse render_scale_steps[render_scale_index];
        const environment: Environment3D = .{
            .lighting = buildSceneLighting(light_elapsed_seconds, sun_enabled),
            .shadow = shadow,
            .gi = gi,
            .post_process = post_process,
            .render_scale = active_render_scale,
        };
        const clear_color = if (sun_enabled) background_clear_srgb else fr.Color.black;
        const command_buffer = renderer.beginDrawing3D(
            clear_color,
            scene_camera.camera.view3D(aspect_ratio),
            environment,
        );
        command_buffer.debug_view = debug_view;
        command_buffer.debug_hiz_mip = debug_hiz_mip;
        const fox_matrices_slice = fox_skin_matrices[0..@as(usize, fox_joint_count)];
        fox_animator.evaluate(
            &animation_store,
            &pose_workspace,
            pose_storage.pose(0),
            fox_matrices_slice,
        );
        const showcase_fox_skin = command_buffer.pushSkinPose(fox_matrices_slice);
        const showcase_fox_head: ?Mat4 = if (assets.fox_head_node) |head_node|
            pose_workspace.globalMatrix(head_node)
        else
            null;

        var roaming_fox_renders: [roaming_fox_count]RoamingFoxRender = undefined;
        for (&roaming_foxes, 0..) |*fox, fox_index| {
            fox.animator.evaluate(
                &animation_store,
                &pose_workspace,
                pose_storage.pose(fox.pose_slot),
                fox_matrices_slice,
            );
            roaming_fox_renders[fox_index] = .{
                .transform = fox.transform(),
                .skin = command_buffer.pushSkinPose(fox_matrices_slice),
                .head_model_matrix = if (assets.fox_head_node) |head_node|
                    pose_workspace.globalMatrix(head_node)
                else
                    null,
                .emissive_color = fox.emissive_color,
            };
        }

        const skinned_frame: SkinnedSceneFrame = .{
            .fox_skin = showcase_fox_skin,
            .fox_head_model_matrix = showcase_fox_head,
            .roaming_foxes = roaming_fox_renders,
        };
        recordDungeonScene(command_buffer, elapsed_seconds, assets, skinned_frame);
        if (hud_visible) {
            recordHudOverlay(
                command_buffer,
                drawable_size,
                assets.font,
                scene_camera.modeLabel(),
                debug_view,
                debug_hiz_mip,
                hiz_mip_max,
                shadow_quality,
                gi_enabled,
                gi_specular_enabled,
                gi_probe_spacing,
                march_step_pixels_steps[march_step_index],
                distance_scale_steps[distance_scale_index],
                direction_multiplier,
                active_render_scale,
                use_punchy_look,
                bloom_enabled,
                gpu_timestamps_enabled,
                exposure_ev,
                animation_paused,
                animation_store.clipName(assets.fox_clips[@as(usize, active_fox_clip_index)]),
                sun_enabled,
                light_orbit_enabled,
                work_timings.summary(),
                renderer.lastFrameStats3D(),
            );
        }
        const app_cpu_end_ticks = fr.tracer.queryPerformanceCounter();
        const report = renderer.endDrawing3D(command_buffer);
        if (!status.blocking_interaction_ended and report.presented) {
            const app_cpu_work_ns = ticksToNs(
                app_cpu_end_ticks -| app_cpu_start_ticks,
                qpc_frequency,
            );
            work_timings.record(
                app_cpu_work_ns + report.renderer_cpu_work_ns,
                report.gpu_work_ns,
                report.gpu_pass_timings_3d,
            );
            presented_frame_count += 1;
            if (launch.bench_suite) {
                bench_case_frames += 1;
                const warmup_frames = if (bench_case_index == 0)
                    bench_initial_warmup_frames
                else
                    bench_warmup_frames;
                if (bench_case_frames == warmup_frames) {
                    work_timings = .{};
                } else if (bench_case_frames >= warmup_frames + bench_measure_frames) {
                    const current_case = bench_cases[@as(usize, bench_case_index)];
                    const summary = work_timings.summary();
                    if (summary.gpu_passes_ms) |passes| {
                        std.log.info(
                            "SUITE {s:<9} sun={d} gi={d} spec={d} | " ++
                                "gpu={d:>5.2}ms shd={d:>4.2} mesh={d:>5.2} hiz={d:>4.2} " ++
                                "tr={d:>4.2} ga={d:>4.2} cmp={d:>4.2} tm={d:>4.2}",
                            .{
                                @tagName(current_case.room),
                                @intFromBool(current_case.sun_enabled),
                                @intFromBool(current_case.gi_enabled),
                                @intFromBool(current_case.specular_enabled),
                                summary.gpu_ms orelse 0.0,
                                passes.shadow_ms,
                                passes.mesh_ms,
                                passes.hiz_ms,
                                passes.gi_trace_ms,
                                passes.gi_gather_ms,
                                passes.gi_upsample_ms,
                                passes.tonemap_hud_ms,
                            },
                        );
                    } else {
                        std.log.warn(
                            "SUITE {s:<9}: GPU pass timestamps unavailable",
                            .{@tagName(current_case.room)},
                        );
                    }
                    bench_case_index += 1;
                    if (bench_case_index >= bench_cases.len) break;
                    const next_case = bench_cases[@as(usize, bench_case_index)];
                    scene_camera.target = next_case.room.cameraTarget();
                    scene_camera.syncCamera();
                    sun_enabled = next_case.sun_enabled;
                    gi_enabled = next_case.gi_enabled;
                    gi_specular_enabled = next_case.specular_enabled;
                    bench_case_frames = 0;
                    work_timings = .{};
                }
            } else if (launch.bench_frames > 0) {
                const single_warmup = @min(@divFloor(launch.bench_frames, 2), 32);
                if (presented_frame_count == single_warmup) {
                    work_timings = .{};
                } else if (presented_frame_count >= launch.bench_frames) {
                    const summary = work_timings.summary();
                    if (summary.gpu_passes_ms) |passes| {
                        std.log.info(
                            "BENCH room={t} sun={} spec={} bloom={} samples={d} | " ++
                                "gpu={d:.2}ms shd={d:.2} mesh={d:.2} hiz={d:.2} " ++
                                "tr={d:.2} ga={d:.2} cmp={d:.2} blm={d:.2} tm={d:.2}",
                            .{
                                launch.room,
                                sun_enabled,
                                gi_specular_enabled,
                                bloom_enabled,
                                work_timings.gpu_pass_count,
                                summary.gpu_ms orelse 0.0,
                                passes.shadow_ms,
                                passes.mesh_ms,
                                passes.hiz_ms,
                                passes.gi_trace_ms,
                                passes.gi_gather_ms,
                                passes.gi_upsample_ms,
                                passes.bloom_ms,
                                passes.tonemap_hud_ms,
                            },
                        );
                    } else {
                        std.log.warn("BENCH room={t}: GPU pass timestamps unavailable", .{
                            launch.room,
                        });
                    }
                    break;
                }
            }
        }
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
        if (report.render_scale_rejected) |rejection| {
            std.log.warn(
                "Render scale {d:.2} rejected ({t}); keeping {d:.2}",
                .{ rejection.requested, rejection.reason, rejection.active },
            );
            render_scale_override = null;
            for (render_scale_steps, 0..) |step, index| {
                if (step == rejection.active) render_scale_index = @intCast(index);
            }
        }
        if (report.gi_rejected) |rejection| {
            std.log.warn(
                "GI resize rejected ({t}); reverting to probe spacing {s} with {d}x directions",
                .{
                    rejection.reason,
                    rejection.active.label(),
                    rejection.active_direction_multiplier,
                },
            );
            gi_probe_spacing = rejection.active;
            direction_multiplier = rejection.active_direction_multiplier;
        }
        if (report.dropped_quad_count > 0 or
            report.dropped_text_byte_count > 0 or
            report.dropped_instance_count > 0 or
            report.dropped_skinned_instance_count > 0 or
            report.dropped_material_count > 0 or
            report.dropped_skin_pose_count > 0)
        {
            std.log.warn(
                "Frame capacity exceeded (quads={d}, text_bytes={d}, instances={d}, " ++
                    "skinned_instances={d}, materials={d}, skin_poses={d})",
                .{
                    report.dropped_quad_count,
                    report.dropped_text_byte_count,
                    report.dropped_instance_count,
                    report.dropped_skinned_instance_count,
                    report.dropped_material_count,
                    report.dropped_skin_pose_count,
                },
            );
        }
    }
}

fn loadPBRTextureSet(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    png_scratch_arena: *std.heap.ArenaAllocator,
    base_color_path: []const u8,
    orm_path: []const u8,
    normal_path: []const u8,
) PBRTextureSet {
    assert(base_color_path.len > 0);
    assert(orm_path.len > 0);
    assert(normal_path.len > 0);

    const base_color = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        base_color_path,
        .{},
    );
    assert(base_color != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const orm = renderer.loadTextureLinear(
        io,
        gpa,
        png_scratch_arena.allocator(),
        orm_path,
        .{},
    );
    assert(orm != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const normal = renderer.loadTextureLinear(
        io,
        gpa,
        png_scratch_arena.allocator(),
        normal_path,
        .{},
    );
    assert(normal != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    return .{
        .base_color = base_color,
        .orm = orm,
        .normal = normal,
    };
}

fn loadSceneAssets(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    animation_store: *animation.AnimationStore,
) !SceneAssets {
    var png_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_scratch_arena.deinit();

    const cobblestone_srgb = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        "assets/textures/cobblestone.png",
        .{},
    );
    assert(cobblestone_srgb != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const bricks = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/bricks_color.png",
        "assets/textures/pbr/bricks_orm.png",
        "assets/textures/pbr/bricks_normal.png",
    );
    const mud = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/mud_color.png",
        "assets/textures/pbr/mud_orm.png",
        "assets/textures/pbr/mud_normal.png",
    );
    const marble = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/marble_color.png",
        "assets/textures/pbr/marble_vein_orm.png",
        "assets/textures/pbr/marble_normal.png",
    );
    const metal = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/metal_color.png",
        "assets/textures/pbr/metal_orm.png",
        "assets/textures/pbr/metal_normal.png",
    );

    const procedural_surface = try generateProceduralSurfaceTextures(
        renderer,
        &png_scratch_arena,
    );

    const courtyard_floor = try renderer.createMesh(
        &courtyard_floor_vertices,
        &unit_cube_indices,
    );
    const wing_floor = try renderer.createMesh(&wing_floor_vertices, &unit_cube_indices);
    const shrine_floor = try renderer.createMesh(&shrine_floor_vertices, &unit_cube_indices);
    const mud_garden_floor = try renderer.createMesh(
        &mud_garden_floor_vertices,
        &unit_cube_indices,
    );

    // Pre-build world-scaled box meshes for each brick and metal wall segment so textures tile at
    // uniform world texel density without horizontal stretching along long corridor walls.
    var brick_walls: [brick_dungeon_walls.len]MeshHandle = undefined;
    for (brick_dungeon_walls, 0..) |wall, index| {
        const vertices = makeWorldScaledBoxVertices(
            wall.size_x,
            wall.size_y,
            wall.size_z,
            brick_meters_per_tile,
        );
        brick_walls[index] = try renderer.createMesh(&vertices, &unit_cube_indices);
    }
    var metal_walls: [metallic_accent_walls.len]MeshHandle = undefined;
    for (metallic_accent_walls, 0..) |wall, index| {
        const vertices = makeWorldScaledBoxVertices(
            wall.size_x,
            wall.size_y,
            wall.size_z,
            metal_meters_per_tile,
        );
        metal_walls[index] = try renderer.createMesh(&vertices, &unit_cube_indices);
    }
    const pillar_shaft_vertices = makeWorldScaledBoxVertices(
        0.85,
        2.85,
        0.85,
        brick_meters_per_tile,
    );
    const pillar_shaft = try renderer.createMesh(&pillar_shaft_vertices, &unit_cube_indices);
    const pillar_plinth_vertices = makeWorldScaledBoxVertices(
        1.15,
        0.35,
        1.15,
        metal_meters_per_tile,
    );
    const pillar_plinth = try renderer.createMesh(&pillar_plinth_vertices, &unit_cube_indices);
    const shrine_dais_vertices = makeWorldScaledBoxVertices(
        5.4,
        0.32,
        3.0,
        marble_meters_per_tile,
    );
    const shrine_dais = try renderer.createMesh(&shrine_dais_vertices, &unit_cube_indices);
    const receiver_column_vertices = makeWorldScaledBoxVertices(
        0.70,
        1.70,
        0.70,
        metal_meters_per_tile,
    );
    const receiver_column = try renderer.createMesh(&receiver_column_vertices, &unit_cube_indices);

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

    // Parse `Fox.glb` once and feed the exact same `glb.Document` to both `AnimationStore` and
    // `VulkanRenderer`, sharing rest-pose skin matrices for conservative OBB culling bounds.
    const fox_path = "assets/mesh/Fox.glb";
    const fox_file = try std.Io.Dir.cwd().openFile(io, fox_path, .{});
    defer fox_file.close(io);

    var glb_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer glb_scratch_arena.deinit();
    const glb_scratch = glb_scratch_arena.allocator();

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to parse GLB {s}: {s}", .{ fox_path, message });
    };
    const fox_document = try fr.glb.fromFile(fox_file, io, glb_scratch, &diagnostic, .default);
    const fox_anim = try animation_store.loadFromGLB(&fox_document, glb_scratch, .{
        .skin_index = 0,
        .match_mode = .by_node_index,
    });
    assert(fox_anim.clips.count >= 3);

    const fox_node_count = animation_store.skeletonNodeCount(fox_anim.skeleton);
    const fox_joint_count = animation_store.skeletonJointCount(fox_anim.skeleton);
    const rest_locals = try glb_scratch.alloc(
        animation.LocalTransform,
        @as(usize, fox_node_count),
    );
    const rest_globals = try glb_scratch.alloc(Mat4, @as(usize, fox_node_count));
    const rest_skins = try glb_scratch.alloc(Mat4, @as(usize, fox_joint_count));
    animation_store.resetPose(fox_anim.skeleton, rest_locals);
    animation_store.computeSkinMatrices(
        fox_anim.skeleton,
        rest_locals,
        rest_globals,
        rest_skins,
    );
    const fox_model = try renderer.loadSkinnedGLBDocument(gpa, &fox_document, fox_path, .{
        .skin_index = 0,
        .rest_skin_matrices = rest_skins,
    });
    const fox_clips = [3]animation.ClipHandle{
        animation_store.findClip(fox_anim.clips, "Survey") orelse
            animation_store.clipAt(fox_anim.clips, 0),
        animation_store.findClip(fox_anim.clips, "Walk") orelse
            animation_store.clipAt(fox_anim.clips, 1),
        animation_store.findClip(fox_anim.clips, "Run") orelse
            animation_store.clipAt(fox_anim.clips, 2),
    };
    const fox_neck_head_mask = try animation_store.createSubtreeMask(
        fox_anim.skeleton,
        "b_Neck_04",
    );
    const fox_head_node = animation_store.findNode(fox_anim.skeleton, "b_Head_05");

    const character_large = try renderer.loadSkinnedGLB(
        io,
        gpa,
        "assets/mesh/character-large.glb",
        .{},
    );

    const monogram = fr.Renderer.monogram;
    const font = try renderer.createTexturePremultipliedSRGB(gpa, .{
        .width = monogram.width,
        .height = monogram.height,
        .pixels = &monogram.pixels,
    });
    assert(font != .missing_texture);

    return .{
        .courtyard_floor = courtyard_floor,
        .wing_floor = wing_floor,
        .shrine_floor = shrine_floor,
        .mud_garden_floor = mud_garden_floor,
        .brick_walls = brick_walls,
        .metal_walls = metal_walls,
        .pillar_shaft = pillar_shaft,
        .pillar_plinth = pillar_plinth,
        .shrine_dais = shrine_dais,
        .receiver_column = receiver_column,
        .cube = cube,
        .pyramid = pyramid,
        .cobblestone_srgb = cobblestone_srgb,
        .courtyard_wet_orm = procedural_surface.courtyard_wet_orm,
        .courtyard_wet_normal = procedural_surface.courtyard_wet_normal,
        .bricks = bricks,
        .mud = mud,
        .marble = marble,
        .metal = metal,
        .avocado = avocado,
        .water_bottle = water_bottle,
        .fox_model = fox_model,
        .fox_skeleton = fox_anim.skeleton,
        .fox_clips = fox_clips,
        .fox_neck_head_mask = fox_neck_head_mask,
        .fox_head_node = fox_head_node,
        .character_large = character_large,
        .font = font,
    };
}

const ProceduralSurfaceTextures = struct {
    courtyard_wet_orm: fr.TextureLinear,
    courtyard_wet_normal: fr.TextureLinear,
};

fn tileHash(cell_x: u32, cell_y: u32, seed: u32) f32 {
    var state: u32 = cell_x *% 374_761_393 +% cell_y *% 668_265_263 +% seed *% 2_246_822_519;
    state = (state ^ (state >> 13)) *% 1_274_126_177;
    state ^= state >> 16;
    const denominator: f32 = @floatFromInt(@as(u32, 0x0100_0000));
    return @as(f32, @floatFromInt(state & 0x00FF_FFFF)) / denominator;
}

/// Seamless tileable value noise over `[0, 1)^2` with integer frequency `period`.
fn tileValueNoise(u: f32, v: f32, period: u32, seed: u32) f32 {
    assert(period > 0);
    const period_f: f32 = @floatFromInt(period);
    const scaled_x = u * period_f;
    const scaled_y = v * period_f;
    const base_x_i: i32 = @intFromFloat(@floor(scaled_x));
    const base_y_i: i32 = @intFromFloat(@floor(scaled_y));
    const frac_x = scaled_x - @floor(scaled_x);
    const frac_y = scaled_y - @floor(scaled_y);
    const smooth_x = frac_x * frac_x * (3.0 - 2.0 * frac_x);
    const smooth_y = frac_y * frac_y * (3.0 - 2.0 * frac_y);

    const period_i: i32 = @intCast(period);
    const x0: u32 = @intCast(@mod(base_x_i, period_i));
    const y0: u32 = @intCast(@mod(base_y_i, period_i));
    const x1: u32 = @intCast(@mod(base_x_i + 1, period_i));
    const y1: u32 = @intCast(@mod(base_y_i + 1, period_i));

    const c00 = tileHash(x0, y0, seed);
    const c10 = tileHash(x1, y0, seed);
    const c01 = tileHash(x0, y1, seed);
    const c11 = tileHash(x1, y1, seed);
    const top = c00 + (c10 - c00) * smooth_x;
    const bottom = c01 + (c11 - c01) * smooth_x;
    return top + (bottom - top) * smooth_y;
}

fn tileFbm(u: f32, v: f32, base_period: u32, seed: u32) f32 {
    assert(base_period > 0);
    const n0 = tileValueNoise(u, v, base_period, seed);
    const n1 = tileValueNoise(u, v, base_period * 2, seed +% 17);
    const n2 = tileValueNoise(u, v, base_period * 4, seed +% 53);
    return n0 * 0.57 + n1 * 0.29 + n2 * 0.14;
}

fn smoothstepFloat(edge0: f32, edge1: f32, x: f32) f32 {
    assert(edge1 > edge0);
    const t = std.math.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn encodeUnorm8(value: f32) u8 {
    assert(std.math.isFinite(value));
    return @intFromFloat(@round(std.math.clamp(value, 0.0, 1.0) * 255.0));
}

/// Generates the tileable procedural courtyard cobblestone ORM and normal textures (wet puddles in
/// the mortar grooves) at startup.
fn generateProceduralSurfaceTextures(
    renderer: *VulkanRenderer,
    scratch_arena: *std.heap.ArenaAllocator,
) !ProceduralSurfaceTextures {
    const size: u32 = 256;
    const pixel_count: usize = @as(usize, size) * @as(usize, size);
    const byte_count: usize = pixel_count * 4;
    defer _ = scratch_arena.reset(.retain_capacity);
    const scratch = scratch_arena.allocator();

    const height_field = try scratch.alloc(f32, pixel_count);
    const puddle_mask = try scratch.alloc(f32, pixel_count);
    const rgba_bytes = try scratch.alloc(u8, byte_count);

    const size_f: f32 = @floatFromInt(size);
    const stone_grid: f32 = 6.0;

    // --- 1. Courtyard wet cobblestone ORM + puddle-masked heightfield ---
    for (0..@as(usize, size)) |y_index| {
        const v = (@as(f32, @floatFromInt(y_index)) + 0.5) / size_f;
        const row_f = @floor(v * stone_grid);
        const row_shift: f32 = if ((@as(u32, @intFromFloat(row_f)) & 1) != 0) 0.5 else 0.0;
        for (0..@as(usize, size)) |x_index| {
            const u = (@as(f32, @floatFromInt(x_index)) + 0.5) / size_f;
            const flat_index = y_index * @as(usize, size) + x_index;

            const puddle_noise = tileFbm(u, v, 2, 101);
            const wetness = smoothstepFloat(0.42, 0.58, puddle_noise);
            const damp_rim = smoothstepFloat(0.28, 0.48, puddle_noise);
            puddle_mask[flat_index] = wetness;

            // Staggered rounded cobblestone cells for subtle stone bevels and mortar AO.
            const cell_u = @mod(u * stone_grid + row_shift, 1.0);
            const cell_v = @mod(v * stone_grid, 1.0);
            const dist_edge_u = @min(cell_u, 1.0 - cell_u);
            const dist_edge_v = @min(cell_v, 1.0 - cell_v);
            const bevel_u = smoothstepFloat(0.03, 0.16, dist_edge_u);
            const bevel_v = smoothstepFloat(0.03, 0.16, dist_edge_v);
            const stone_profile = bevel_u * bevel_v;
            const micro_grain = tileFbm(u, v, 8, 211);
            const raw_height = stone_profile * (0.78 + 0.22 * micro_grain);
            // Standing water fills low mortar grooves and flattens puddle surfaces.
            height_field[flat_index] = raw_height * (1.0 - wetness);

            const dry_roughness = 0.42 + 0.20 * micro_grain;
            const damp_roughness = dry_roughness - 0.14 * damp_rim;
            const roughness = damp_roughness + (0.06 - damp_roughness) * wetness;
            const dry_ao = 0.60 + 0.40 * stone_profile;
            const ao = dry_ao + (1.0 - dry_ao) * wetness;

            const offset = flat_index * 4;
            rgba_bytes[offset + 0] = encodeUnorm8(ao);
            rgba_bytes[offset + 1] = encodeUnorm8(roughness);
            rgba_bytes[offset + 2] = 0;
            rgba_bytes[offset + 3] = 255;
        }
    }
    const courtyard_wet_orm = try renderer.createTextureLinear(
        size,
        size,
        rgba_bytes,
        "procedural:courtyard_wet_orm",
        .{},
    );
    assert(courtyard_wet_orm != .missing_texture);

    // --- 2. Courtyard wet cobblestone tangent-space normal map (flat inside puddles) ---
    const bump_strength: f32 = 2.4;
    for (0..@as(usize, size)) |y_index| {
        const y_prev: usize = if (y_index == 0) @as(usize, size - 1) else y_index - 1;
        const y_next: usize = if (y_index + 1 == size) 0 else y_index + 1;
        for (0..@as(usize, size)) |x_index| {
            const x_prev: usize = if (x_index == 0) @as(usize, size - 1) else x_index - 1;
            const x_next: usize = if (x_index + 1 == size) 0 else x_index + 1;
            const flat_index = y_index * @as(usize, size) + x_index;

            const h_left = height_field[y_index * @as(usize, size) + x_prev];
            const h_right = height_field[y_index * @as(usize, size) + x_next];
            const h_up = height_field[y_prev * @as(usize, size) + x_index];
            const h_down = height_field[y_next * @as(usize, size) + x_index];

            const flatness = 1.0 - puddle_mask[flat_index];
            // `makeQuadFace` top face has `B = cross(N, T) = (0, 0, -1) = -dP/dv`, so `+B`
            // points toward `y_prev` (`h_up`) and a convex bump tilts `+B` when `h_down > h_up`.
            const dx = (h_left - h_right) * bump_strength * flatness;
            const dy = (h_down - h_up) * bump_strength * flatness;
            const normal = Vec3.init(dx, dy, 1.0).normalize();

            const offset = flat_index * 4;
            rgba_bytes[offset + 0] = encodeUnorm8(normal.x * 0.5 + 0.5);
            rgba_bytes[offset + 1] = encodeUnorm8(normal.y * 0.5 + 0.5);
            rgba_bytes[offset + 2] = encodeUnorm8(normal.z * 0.5 + 0.5);
            rgba_bytes[offset + 3] = 255;
        }
    }
    const courtyard_wet_normal = try renderer.createTextureLinear(
        size,
        size,
        rgba_bytes,
        "procedural:courtyard_wet_normal",
        .{},
    );
    assert(courtyard_wet_normal != .missing_texture);

    return .{
        .courtyard_wet_orm = courtyard_wet_orm,
        .courtyard_wet_normal = courtyard_wet_normal,
    };
}

const wall_height: f32 = 2.6;
const parapet_height: f32 = 0.85;
const wall_thickness: f32 = 0.55;
const brick_meters_per_tile: f32 = 2.2;
const metal_meters_per_tile: f32 = 2.2;
const marble_meters_per_tile: f32 = 3.0;
const mud_meters_per_tile: f32 = 2.4;

const WallSegment = struct {
    center_x: f32,
    center_z: f32,
    size_x: f32,
    size_y: f32,
    size_z: f32,

    fn init(
        center_x: f32,
        center_z: f32,
        size_x: f32,
        size_y: f32,
        size_z: f32,
    ) WallSegment {
        return .{
            .center_x = center_x,
            .center_z = center_z,
            .size_x = size_x,
            .size_y = size_y,
            .size_z = size_z,
        };
    }
};

const brick_dungeon_walls = [_]WallSegment{
    // Wing south parapets.
    WallSegment.init(-12.0, 6.0, 9.2, parapet_height, wall_thickness),
    WallSegment.init(12.0, 6.0, 9.2, parapet_height, wall_thickness),
    // Courtyard low south parapet split by a 4.0m south entrance.
    WallSegment.init(-4.5, 6.0, 4.2, parapet_height, wall_thickness),
    WallSegment.init(4.5, 6.0, 4.2, parapet_height, wall_thickness),
    // North Shrine outer walls (north z = -15, west x = -7, east x = +7).
    WallSegment.init(0.0, -15.0, 13.2, wall_height, wall_thickness),
    WallSegment.init(-7.0, -10.5, wall_thickness, wall_height, 8.2),
    WallSegment.init(7.0, -10.5, wall_thickness, wall_height, 8.2),
    // South Fox Garden outer walls (west x = -7, east x = +7, low south parapet z = +15).
    WallSegment.init(-7.0, 10.5, wall_thickness, wall_height, 8.2),
    WallSegment.init(7.0, 10.5, wall_thickness, wall_height, 8.2),
    WallSegment.init(0.0, 15.0, 13.2, parapet_height, wall_thickness),
    // West doorway divider at x = -7 (3.2m open doorway z in [-1.6, 1.6]).
    WallSegment.init(-7.0, -3.9, wall_thickness, wall_height, 3.4),
    WallSegment.init(-7.0, 3.9, wall_thickness, wall_height, 3.4),
    // East doorway divider at x = +7 (3.2m open doorway z in [-1.6, 1.6]).
    WallSegment.init(7.0, -3.9, wall_thickness, wall_height, 3.4),
    WallSegment.init(7.0, 3.9, wall_thickness, wall_height, 3.4),
    // North doorway divider at z = -6 (3.6m open doorway x in [-1.8, 1.8]).
    WallSegment.init(-4.5, -6.0, 4.2, wall_height, wall_thickness),
    WallSegment.init(4.5, -6.0, 4.2, wall_height, wall_thickness),
    // Interior GI baffle in West Sanctum (blocks cyan emitter horizontally).
    WallSegment.init(-12.0, -1.2, 0.5, 2.2, 4.0),
    // Interior divider in East Chamber (isolates north green vs. south magenta emitters).
    WallSegment.init(13.4, 0.0, 6.2, 2.3, 0.5),
};

const metallic_accent_walls = [_]WallSegment{
    // West Sanctum outer walls (x = -17, north z = -6).
    WallSegment.init(-17.0, 0.0, wall_thickness, wall_height, 11.2),
    WallSegment.init(-12.0, -6.0, 9.2, wall_height, wall_thickness),
    // East Chamber outer walls (x = +17, north z = -6).
    WallSegment.init(17.0, 0.0, wall_thickness, wall_height, 11.2),
    WallSegment.init(12.0, -6.0, 9.2, wall_height, wall_thickness),
};

const PillarSpec = struct {
    x: f32,
    z: f32,
    width: f32 = 0.85,
    height: f32 = 2.85,
};

const EmitterSpec = struct {
    x: f32,
    base_y: f32,
    z: f32,
    size: f32,
    emissive: [3]f32,
    phase: f32,
    use_pyramid: bool = false,
};

/// Records a five-room ARPG sanctuary (Central Courtyard, West Arcane Sanctum, East Alchemist
/// Chamber, North Crimson Shrine, South Fox Garden) with doorways, pillars, interior GI occluder
/// walls, per-room colored HDR emitters, orbiting PBR metals, and the loaded GLB models.
fn recordDungeonScene(
    command_buffer: *CommandBuffer3D,
    elapsed_seconds: f32,
    assets: SceneAssets,
    skinned_frame: SkinnedSceneFrame,
) void {
    assert(std.math.isFinite(elapsed_seconds));
    assert(elapsed_seconds >= 0.0);

    // --- 1. Tiled room floors (top surface sits cleanly at y = 0.0) ---
    // Central Courtyard: damp cobblestone (`r ~0.36..0.62`) with flat puddles (`r ~0.06`).
    const courtyard_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.92, 0.92, 0.94, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.55,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.cobblestone_srgb,
        .orm_texture = assets.courtyard_wet_orm,
        .normal_texture = assets.courtyard_wet_normal,
    });
    command_buffer.pushMesh(
        assets.courtyard_floor,
        Transform.init(Vec3.init(0.0, -0.2, 0.0), Quaternion.identity, Vec3.init(14.0, 0.4, 12.0)),
        courtyard_floor_material,
    );
    // North Crimson Shrine: polished veined marble floor (`Marble012`, `r ~0.04..0.14`).
    const shrine_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.74, 0.74, 0.78, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.shrine_floor,
        Transform.init(
            Vec3.init(0.0, -0.2, -10.5),
            Quaternion.identity,
            Vec3.init(14.0, 0.4, 9.0),
        ),
        shrine_floor_material,
    );
    // South Fox Garden: damp brown mud (`brown_mud_03`) near its authored roughness
    // (`r ~0.42..0.56`), so ridges glint without washing out the crevices.
    const south_garden_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.95,
        .metallic = 0.0,
        .normal_scale = 0.90,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.mud.base_color,
        .orm_texture = assets.mud.orm,
        .normal_texture = assets.mud.normal,
    });
    command_buffer.pushMesh(
        assets.mud_garden_floor,
        Transform.init(
            Vec3.init(0.0, -0.2, 10.5),
            Quaternion.identity,
            Vec3.init(14.0, 0.4, 9.0),
        ),
        south_garden_floor_material,
    );
    // West Arcane Sanctum & East Alchemist Chamber: dark tinted polished veined marble floors.
    const west_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.36, 0.41, 0.50, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.wing_floor,
        Transform.init(
            Vec3.init(-12.0, -0.2, 0.0),
            Quaternion.identity,
            Vec3.init(10.0, 0.4, 12.0),
        ),
        west_floor_material,
    );
    const east_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.36, 0.45, 0.38, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.wing_floor,
        Transform.init(
            Vec3.init(12.0, -0.2, 0.0),
            Quaternion.identity,
            Vec3.init(10.0, 0.4, 12.0),
        ),
        east_floor_material,
    );

    // --- 2. Brick masonry walls/baffles paired with scratched galvanized metal wing walls ---
    // Brick (`Bricks059`) beside galvanized metal (`Metal004`), so dielectric and metallic
    // highlights appear in the same view.
    const brick_wall_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.86, 0.84, 0.82, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 1.0,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.bricks.base_color,
        .orm_texture = assets.bricks.orm,
        .normal_texture = assets.bricks.normal,
    });
    for (brick_dungeon_walls, 0..) |wall, index| {
        command_buffer.pushMesh(
            assets.brick_walls[index],
            Transform.init(
                Vec3.init(wall.center_x, wall.size_y * 0.5, wall.center_z),
                Quaternion.identity,
                Vec3.init(wall.size_x, wall.size_y, wall.size_z),
            ),
            brick_wall_material,
        );
    }

    const metallic_wall_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.86, 0.89, 0.94, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    for (metallic_accent_walls, 0..) |wall, index| {
        command_buffer.pushMesh(
            assets.metal_walls[index],
            Transform.init(
                Vec3.init(wall.center_x, wall.size_y * 0.5, wall.center_z),
                Quaternion.identity,
                Vec3.init(wall.size_x, wall.size_y, wall.size_z),
            ),
            metallic_wall_material,
        );
    }

    // --- 3. Corner pilasters, doorway jambs, freestanding columns, pedestals & shrine dais ---
    const pillars = [_]PillarSpec{
        // Outer & junction corner pilasters (wider + taller than walls to avoid Z-fighting).
        .{ .x = -17.0, .z = -6.0, .width = 0.95, .height = 2.85 },
        .{ .x = -17.0, .z = 6.0, .width = 0.95, .height = 1.60 },
        .{ .x = 17.0, .z = -6.0, .width = 0.95, .height = 2.85 },
        .{ .x = 17.0, .z = 6.0, .width = 0.95, .height = 1.60 },
        .{ .x = -7.0, .z = -6.0, .width = 0.95, .height = 2.95 },
        .{ .x = 7.0, .z = -6.0, .width = 0.95, .height = 2.95 },
        .{ .x = -7.0, .z = 6.0, .width = 0.95, .height = 1.85 },
        .{ .x = 7.0, .z = 6.0, .width = 0.95, .height = 1.85 },
        .{ .x = -7.0, .z = -15.0, .width = 0.95, .height = 2.95 },
        .{ .x = 7.0, .z = -15.0, .width = 0.95, .height = 2.95 },
        .{ .x = -7.0, .z = 15.0, .width = 0.95, .height = 1.60 },
        .{ .x = 7.0, .z = 15.0, .width = 0.95, .height = 1.60 },
        // Doorway jamb pillars (West, East, North, and South entrance).
        .{ .x = -7.0, .z = -1.9, .width = 0.88, .height = 2.95 },
        .{ .x = -7.0, .z = 1.9, .width = 0.88, .height = 2.95 },
        .{ .x = 7.0, .z = -1.9, .width = 0.88, .height = 2.95 },
        .{ .x = 7.0, .z = 1.9, .width = 0.88, .height = 2.95 },
        .{ .x = -2.1, .z = -6.0, .width = 0.88, .height = 3.05 },
        .{ .x = 2.1, .z = -6.0, .width = 0.88, .height = 3.05 },
        .{ .x = -2.1, .z = 6.0, .width = 0.85, .height = 1.65 },
        .{ .x = 2.1, .z = 6.0, .width = 0.85, .height = 1.65 },
        // Courtyard interior columns.
        .{ .x = -4.6, .z = -3.6, .width = 0.80, .height = 2.80 },
        .{ .x = 4.6, .z = -3.6, .width = 0.80, .height = 2.80 },
        .{ .x = -4.6, .z = 3.6, .width = 0.80, .height = 2.80 },
        .{ .x = 4.6, .z = 3.6, .width = 0.80, .height = 2.80 },
        // Wing & Shrine interior GI bounce/occlusion columns.
        .{ .x = -10.0, .z = 3.2, .width = 0.78, .height = 2.60 },
        .{ .x = -14.2, .z = -3.4, .width = 0.78, .height = 2.60 },
        .{ .x = 10.2, .z = -3.0, .width = 0.78, .height = 2.60 },
        .{ .x = 10.2, .z = 3.0, .width = 0.78, .height = 2.60 },
        .{ .x = -3.8, .z = -10.4, .width = 0.82, .height = 2.90 },
        .{ .x = 3.8, .z = -10.4, .width = 0.82, .height = 2.90 },
    };
    const pillar_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.80, 0.78, 0.76, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.95,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.bricks.base_color,
        .orm_texture = assets.bricks.orm,
        .normal_texture = assets.bricks.normal,
    });
    // Dark scratched iron plinths under the brick columns and pedestals.
    const plinth_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.52, 0.54, 0.58, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    // Dark polished marble dais on the lighter Shrine marble floor.
    const dais_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.30, 0.28, 0.32, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    for (pillars) |pillar| {
        command_buffer.pushMesh(
            assets.pillar_shaft,
            Transform.init(
                Vec3.init(pillar.x, pillar.height * 0.5, pillar.z),
                Quaternion.identity,
                Vec3.init(pillar.width, pillar.height, pillar.width),
            ),
            pillar_material,
        );
        command_buffer.pushMesh(
            assets.pillar_plinth,
            Transform.init(
                Vec3.init(pillar.x, 0.14, pillar.z),
                Quaternion.identity,
                Vec3.init(pillar.width + 0.28, 0.28, pillar.width + 0.28),
            ),
            plinth_material,
        );
    }

    // North Shrine dark marble dais, two bronze-tinted metal receiver columns, and GLB pedestals.
    command_buffer.pushMesh(
        assets.shrine_dais,
        Transform.init(
            Vec3.init(0.0, 0.16, -12.4),
            Quaternion.identity,
            Vec3.init(5.4, 0.32, 3.0),
        ),
        dais_material,
    );
    command_buffer.pushMesh(
        assets.pillar_plinth,
        Transform.init(Vec3.init(-2.9, 0.35, 2.4), Quaternion.identity, Vec3.init(1.2, 0.70, 1.2)),
        plinth_material,
    );
    command_buffer.pushMesh(
        assets.pillar_plinth,
        Transform.init(
            Vec3.init(-2.9, 0.35, -2.4),
            Quaternion.identity,
            Vec3.init(1.2, 0.70, 1.2),
        ),
        plinth_material,
    );
    const receiver_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.94, 0.78, 0.58, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    command_buffer.pushMesh(
        assets.receiver_column,
        Transform.init(
            Vec3.init(-1.8, 0.85, -9.2),
            Quaternion.identity,
            Vec3.init(0.70, 1.70, 0.70),
        ),
        receiver_material,
    );
    command_buffer.pushMesh(
        assets.receiver_column,
        Transform.init(
            Vec3.init(1.8, 0.85, -9.2),
            Quaternion.identity,
            Vec3.init(0.70, 1.70, 0.70),
        ),
        receiver_material,
    );

    // --- 4. Per-room colored HDR emissive beacons (ready for Phase 9C-2 Radiance Cascades) ---
    const emitters = [_]EmitterSpec{
        // Courtyard: warm amber brazier core.
        .{
            .x = 2.8,
            .base_y = 1.05,
            .z = 1.6,
            .size = 0.60,
            .emissive = .{ 9.5, 2.5, 0.35 },
            .phase = 0.0,
        },
        // West Arcane Sanctum: vivid cyan crystal behind baffle + warm gold corner lantern.
        .{
            .x = -14.2,
            .base_y = 1.35,
            .z = -0.5,
            .size = 0.75,
            .emissive = .{ 0.35, 4.8, 11.0 },
            .phase = 1.2,
            .use_pyramid = true,
        },
        .{
            .x = -14.0,
            .base_y = 1.05,
            .z = 3.8,
            .size = 0.55,
            .emissive = .{ 8.5, 5.2, 0.60 },
            .phase = 2.4,
        },
        // East Alchemist Chamber: north emerald obelisk + south magenta prism split by divider.
        .{
            .x = 13.5,
            .base_y = 1.30,
            .z = -3.0,
            .size = 0.75,
            .emissive = .{ 0.45, 9.5, 1.40 },
            .phase = 3.6,
            .use_pyramid = true,
        },
        .{
            .x = 13.5,
            .base_y = 1.25,
            .z = 3.0,
            .size = 0.70,
            .emissive = .{ 9.0, 0.65, 7.50 },
            .phase = 4.8,
        },
        // North Crimson Shrine: ruby altar flame above the stepped dais.
        .{
            .x = 0.0,
            .base_y = 1.55,
            .z = -12.4,
            .size = 0.85,
            .emissive = .{ 11.0, 0.60, 0.45 },
            .phase = 5.5,
            .use_pyramid = true,
        },
    };
    for (emitters) |emitter| {
        const hover_y = emitter.base_y + 0.14 * @sin(elapsed_seconds * 1.6 + emitter.phase);
        const rotation = Quaternion.rotateY(elapsed_seconds * 0.85 + emitter.phase).mul(
            Quaternion.rotateX(elapsed_seconds * 0.45),
        );
        const mesh = if (emitter.use_pyramid) assets.pyramid else assets.cube;
        const emitter_transform = Transform.init(
            Vec3.init(emitter.x, hover_y, emitter.z),
            rotation,
            Vec3.splat(emitter.size),
        );
        const emitter_material = command_buffer.pushMaterial(.{
            .base_color = .{ 0.08, 0.08, 0.08, 1.0 },
            .emissive_factor = emitter.emissive,
            .roughness = 0.35,
            .metallic = 0.0,
            .cast_shadows = false,
        });
        command_buffer.pushMesh(mesh, emitter_transform, emitter_material);
    }

    // --- 5. Central courtyard PBR showcase (spinning cube, orbiting metals, GLB models) ---
    const central_rotation = Quaternion.rotateY(elapsed_seconds * 0.7).mul(
        Quaternion.rotateX(elapsed_seconds * 0.45),
    );
    const central_cube_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.72, 0.16, 0.14, 1.0 },
        .roughness = 0.25,
        .metallic = 0.0,
    });
    command_buffer.pushMesh(
        assets.cube,
        Transform.init(Vec3.init(0.0, 1.45, 0.0), central_rotation, Vec3.splat(1.15)),
        central_cube_material,
    );

    const orbit_base_angle = elapsed_seconds * 1.15;
    const third_turn: f32 = (2.0 * std.math.pi) / 3.0;

    const satellite_cube_angle = orbit_base_angle;
    const satellite_cube_radius = 1.55 + 0.45 * @sin(satellite_cube_angle * 1.5);
    const satellite_cube_position = Vec3.init(
        @cos(satellite_cube_angle) * satellite_cube_radius,
        1.35 + @sin(satellite_cube_angle * 2.0) * 0.30,
        @sin(satellite_cube_angle) * satellite_cube_radius,
    );
    const satellite_cube_rotation = Quaternion.rotateZ(elapsed_seconds * 1.4).mul(
        Quaternion.rotateY(-elapsed_seconds * 0.9),
    );
    const satellite_cube_material = command_buffer.pushMaterial(.{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.70,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.cube,
        Transform.init(satellite_cube_position, satellite_cube_rotation, Vec3.splat(0.68)),
        satellite_cube_material,
    );

    const pyramid_first_angle = orbit_base_angle + third_turn;
    const pyramid_first_radius = 1.65 + 0.45 * @sin(pyramid_first_angle * 1.3);
    const pyramid_first_position = Vec3.init(
        @cos(pyramid_first_angle) * pyramid_first_radius,
        1.45 + @sin(pyramid_first_angle * 1.7) * 0.40,
        @sin(pyramid_first_angle) * pyramid_first_radius,
    );
    const pyramid_first_rotation = Quaternion.rotateY(elapsed_seconds * 1.25).mul(
        Quaternion.rotateX(elapsed_seconds * 0.75),
    );

    const pyramid_second_angle = orbit_base_angle + (2.0 * third_turn);
    const pyramid_second_radius = 1.65 + 0.45 * @cos(pyramid_second_angle * 1.3);
    const pyramid_second_position = Vec3.init(
        @cos(pyramid_second_angle) * pyramid_second_radius,
        1.45 - @sin(pyramid_second_angle * 1.7) * 0.40,
        @sin(pyramid_second_angle) * pyramid_second_radius,
    );
    const pyramid_second_rotation = Quaternion.rotateZ(-elapsed_seconds * 1.1).mul(
        Quaternion.rotateY(elapsed_seconds * 1.5),
    );

    const gold_pyramid_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.95, 0.72, 0.28, 1.0 },
        .roughness = 0.28,
        .metallic = 1.0,
    });
    command_buffer.pushMesh(
        assets.pyramid,
        Transform.init(pyramid_first_position, pyramid_first_rotation, Vec3.splat(0.85)),
        gold_pyramid_material,
    );
    const silver_pyramid_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.86, 0.89, 0.94, 1.0 },
        .roughness = 0.18,
        .metallic = 1.0,
    });
    command_buffer.pushMesh(
        assets.pyramid,
        Transform.init(
            pyramid_second_position,
            pyramid_second_rotation,
            Vec3.init(1.4, 0.55, 0.95),
        ),
        silver_pyramid_material,
    );

    const avocado_transform = Transform.init(
        Vec3.init(-2.9, 1.45 + 0.10 * @sin(elapsed_seconds * 1.1), 2.4),
        Quaternion.rotateY(elapsed_seconds * 0.45),
        Vec3.splat(1.30),
    );
    const water_bottle_transform = Transform.init(
        Vec3.init(-2.9, 1.55 + 0.10 * @sin(elapsed_seconds * 1.1 + 1.4), -2.4),
        Quaternion.rotateY(-elapsed_seconds * 0.35),
        Vec3.splat(1.60),
    );
    command_buffer.pushModel(assets.avocado, avocado_transform);
    command_buffer.pushModel(assets.water_bottle, water_bottle_transform);

    // --- 6. Skinned showcase (courtyard Fox + bind-pose character + South Fox Garden) ---
    const fox_transform = Transform.init(
        Vec3.init(3.0, 0.0, 2.0),
        Quaternion.rotateY(-0.55),
        Vec3.splat(fox_model_scale),
    );
    command_buffer.pushSkinnedModel(assets.fox_model, fox_transform, skinned_frame.fox_skin);

    if (skinned_frame.fox_head_model_matrix) |head_model_matrix| {
        const socket_transform = composeSocketTransform(
            fox_transform,
            head_model_matrix,
            Vec3.init(0.0, 0.24, 0.0),
            Vec3.splat(0.18),
        );
        const socket_emitter_material = command_buffer.pushMaterial(.{
            .base_color = .{ 0.10, 0.12, 0.14, 1.0 },
            .emissive_factor = .{ 2.0, 7.5, 9.0 },
            .roughness = 0.25,
            .metallic = 0.0,
            .cast_shadows = false,
        });
        command_buffer.pushMesh(assets.cube, socket_transform, socket_emitter_material);
    }

    const character_transform = Transform.init(
        Vec3.init(3.3, 0.0, -2.1),
        Quaternion.rotateY(-0.75),
        Vec3.splat(0.65),
    );
    command_buffer.pushSkinnedModel(assets.character_large, character_transform, .bind_pose);

    // South Fox Garden free-floating emitter: no fox body to occlude it, so any flicker in its
    // floor pool comes from GI sampling rather than shadowing.
    const wandering_emitter_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.10, 0.10, 0.10, 1.0 },
        .emissive_factor = .{ 9.0, 9.0, 6.5 }, // Warm white
        .roughness = 0.25,
        .metallic = 0.0,
        .cast_shadows = false,
    });
    command_buffer.pushMesh(
        assets.cube,
        wanderingEmitterTransform(elapsed_seconds),
        wandering_emitter_material,
    );

    for (skinned_frame.roaming_foxes) |roaming_fox| {
        command_buffer.pushSkinnedModel(assets.fox_model, roaming_fox.transform, roaming_fox.skin);
        if (roaming_fox.head_model_matrix) |head_model_matrix| {
            const socket_transform = composeSocketTransform(
                roaming_fox.transform,
                head_model_matrix,
                Vec3.init(0.0, 0.24, 0.0),
                Vec3.splat(0.20),
            );
            const emitter_material = command_buffer.pushMaterial(.{
                .base_color = .{ 0.10, 0.10, 0.10, 1.0 },
                .emissive_factor = roaming_fox.emissive_color,
                .roughness = 0.25,
                .metallic = 0.0,
                .cast_shadows = false,
            });
            command_buffer.pushMesh(assets.cube, socket_transform, emitter_material);
        }
    }
}

/// Free-floating 0.2 m emitter cube tracing a figure-eight inside the South Fox Garden pen
/// (`x in [-4.5, 4.5], z in [8.2, 12.8]`), roughly at fox running speed, bobbing between 0.35 m
/// and 1.15 m and spinning slowly.
fn wanderingEmitterTransform(elapsed_seconds: f32) Transform {
    assert(std.math.isFinite(elapsed_seconds));
    assert(elapsed_seconds >= 0.0);

    const path_angular_speed_rad_per_s: f32 = 0.55;
    const bob_angular_speed_rad_per_s: f32 = 2.3;
    const spin_angular_speed_rad_per_s: f32 = 0.9;
    const path_phase = elapsed_seconds * path_angular_speed_rad_per_s;
    const position = Vec3.init(
        4.5 * @sin(path_phase),
        0.75 + 0.40 * @sin(elapsed_seconds * bob_angular_speed_rad_per_s),
        10.5 + 2.3 * @sin(2.0 * path_phase),
    );
    assert(position.y >= 0.35 - 1e-4);
    assert(position.y <= 1.15 + 1e-4);
    return Transform.init(
        position,
        Quaternion.rotateY(elapsed_seconds * spin_angular_speed_rad_per_s),
        Vec3.splat(0.20),
    );
}

/// Autonomous roaming fox in the South Fox Garden (`x in [-5.4, 5.4], z in [7.6, 13.4]`).
/// Calibrates linear speed directly to `Fox.glb`'s 4-paw stance sweep (`~110 u/s` walk,
/// `~200 u/s` run at `1.0x`) and locks `.locomotion` playback speed during ramps and turns so paws
/// stay planted without slipping, while layering masked `b_Neck_04` `Survey` over `Walk`.
const RoamingFox = struct {
    animator: animation.Animator(FoxLayer),
    pose_slot: u32,
    position_x: f32,
    position_z: f32,
    yaw_radians: f32,
    target_yaw_radians: f32,
    current_speed_mps: f32,
    state: State,
    state_timer_seconds: f32,
    look_around_timer_seconds: f32,
    look_around_active: bool,
    emissive_color: [3]f32,
    prng: std.Random.DefaultPrng,

    const State = enum {
        surveying,
        walking,
        running,
    };

    const pen_min_x: f32 = -5.4;
    const pen_max_x: f32 = 5.4;
    const pen_min_z: f32 = 7.6;
    const pen_max_z: f32 = 13.4;
    const wall_lookahead_meters: f32 = 0.50;

    // Ground speeds calibrated from `Fox.glb` paw stance velocity multiplied by `fox_model_scale`.
    const walk_authored_speed_mps: f32 = 1.65;
    const run_authored_speed_mps: f32 = 3.00;
    const run_target_speed_mps: f32 = 4.35;
    const acceleration_mps2: f32 = 5.5;
    const walk_turn_rate_rad_per_s: f32 = 4.2;
    const run_turn_rate_rad_per_s: f32 = 3.6;

    fn transform(self: *const RoamingFox) Transform {
        return Transform.init(
            Vec3.init(self.position_x, 0.0, self.position_z),
            Quaternion.rotateY(self.yaw_radians),
            Vec3.splat(fox_model_scale),
        );
    }

    fn update(
        self: *RoamingFox,
        store: *const animation.AnimationStore,
        clips: [3]animation.ClipHandle,
        delta_seconds: f32,
    ) void {
        assert(std.math.isFinite(delta_seconds));
        assert(delta_seconds >= 0.0);

        const survey_clip = clips[0];
        const walk_clip = clips[1];
        const run_clip = clips[2];

        self.state_timer_seconds -= delta_seconds;

        switch (self.state) {
            .surveying => {
                self.current_speed_mps = moveToward(
                    self.current_speed_mps,
                    0.0,
                    acceleration_mps2 * delta_seconds,
                );
                self.animator.setLayerSpeed(.locomotion, 1.0);
                if (self.state_timer_seconds <= 0.0) {
                    self.pickInwardHeading();
                    if (self.randomFloat() < 0.70) {
                        self.enterWalk(walk_clip, 0.25, .zero);
                    } else {
                        self.enterRun(run_clip, 0.25, .zero);
                    }
                }
            },
            .walking, .running => {
                const is_running = self.state == .running;
                const yaw_delta = wrapAngleRadians(self.target_yaw_radians - self.yaw_radians);
                const abs_yaw_delta = @abs(yaw_delta);
                const turn_rate = if (abs_yaw_delta > 0.8)
                    5.5
                else if (is_running)
                    run_turn_rate_rad_per_s
                else
                    walk_turn_rate_rad_per_s;
                const max_turn = turn_rate * delta_seconds;
                self.yaw_radians = wrapAngleRadians(
                    self.yaw_radians + std.math.clamp(yaw_delta, -max_turn, max_turn),
                );

                // Slow during sharp turns so paws pivot cleanly without grinding into walls.
                const turn_speed_factor: f32 = if (abs_yaw_delta > 0.8)
                    0.30
                else if (abs_yaw_delta > 0.35)
                    0.60
                else
                    1.0;
                const desired_speed = (if (is_running)
                    run_target_speed_mps
                else
                    walk_authored_speed_mps) * turn_speed_factor;
                self.current_speed_mps = moveToward(
                    self.current_speed_mps,
                    desired_speed,
                    acceleration_mps2 * delta_seconds,
                );

                const authored_speed = if (is_running)
                    run_authored_speed_mps
                else
                    walk_authored_speed_mps;
                const playback_speed = std.math.clamp(
                    self.current_speed_mps / authored_speed,
                    0.55,
                    1.65,
                );
                self.animator.setLayerSpeed(.locomotion, playback_speed);

                // `Fox.glb` faces `+Z` in model space, so `rotateY(yaw)` maps forward to
                // `(sin(yaw), cos(yaw))`.
                const forward_x = @sin(self.yaw_radians);
                const forward_z = @cos(self.yaw_radians);
                self.position_x = std.math.clamp(
                    self.position_x + forward_x * self.current_speed_mps * delta_seconds,
                    pen_min_x,
                    pen_max_x,
                );
                self.position_z = std.math.clamp(
                    self.position_z + forward_z * self.current_speed_mps * delta_seconds,
                    pen_min_z,
                    pen_max_z,
                );

                // Only trigger wall stops once aligned with the chosen heading so a fox pivoting
                // away from a wall after surveying does not immediately re-trigger `Survey`.
                const probe_x = self.position_x + forward_x * wall_lookahead_meters;
                const probe_z = self.position_z + forward_z * wall_lookahead_meters;
                const nearing_wall = abs_yaw_delta < 0.35 and
                    ((probe_x < pen_min_x and forward_x < -0.05) or
                        (probe_x > pen_max_x and forward_x > 0.05) or
                        (probe_z < pen_min_z and forward_z < -0.05) or
                        (probe_z > pen_max_z and forward_z > 0.05));

                if (nearing_wall) {
                    self.enterSurvey(survey_clip);
                } else if (self.state_timer_seconds <= 0.0) {
                    const roll = self.randomFloat();
                    if (!is_running) {
                        if (roll < 0.45) {
                            self.enterRun(run_clip, 0.25, .match_layer);
                        } else if (roll < 0.80) {
                            self.pickInwardHeading();
                            self.state_timer_seconds = self.randomRange(2.0, 4.2);
                        } else {
                            self.enterSurvey(survey_clip);
                        }
                    } else {
                        if (roll < 0.65) {
                            self.enterWalk(walk_clip, 0.30, .match_layer);
                        } else {
                            self.pickInwardHeading();
                            self.state_timer_seconds = self.randomRange(1.4, 2.8);
                        }
                    }
                }

                // Occasionally layer masked `b_Neck_04` `Survey` on top of `Walk` so the fox
                // glances side-to-side (swinging its emissive head cube) without breaking stride.
                if (self.state == .walking) {
                    self.look_around_timer_seconds -= delta_seconds;
                    if (self.look_around_timer_seconds <= 0.0) {
                        if (self.look_around_active) {
                            self.animator.stopLayer(.look_around, 0.28);
                            self.look_around_active = false;
                            self.look_around_timer_seconds = self.randomRange(1.4, 2.8);
                        } else {
                            self.animator.play(.look_around, survey_clip, .{
                                .loop = true,
                                .transition_seconds = 0.28,
                            });
                            self.look_around_active = true;
                            self.look_around_timer_seconds = self.randomRange(2.2, 3.6);
                        }
                    }
                }
            },
        }

        _ = self.animator.update(store, delta_seconds);
    }

    fn enterSurvey(self: *RoamingFox, survey_clip: animation.ClipHandle) void {
        if (self.look_around_active) {
            self.animator.stopLayer(.look_around, 0.22);
            self.look_around_active = false;
        }
        self.state = .surveying;
        self.state_timer_seconds = self.randomRange(1.8, 3.2);
        self.animator.setLayerSpeed(.locomotion, 1.0);
        self.animator.play(.locomotion, survey_clip, .{
            .loop = true,
            .transition_seconds = 0.30,
        });
    }

    fn enterWalk(
        self: *RoamingFox,
        walk_clip: animation.ClipHandle,
        transition_seconds: f32,
        start_phase: animation.StartPhase,
    ) void {
        self.state = .walking;
        self.state_timer_seconds = self.randomRange(2.4, 4.8);
        self.look_around_timer_seconds = self.randomRange(0.7, 2.0);
        self.animator.play(.locomotion, walk_clip, .{
            .loop = true,
            .transition_seconds = transition_seconds,
            .start_phase = start_phase,
        });
    }

    fn enterRun(
        self: *RoamingFox,
        run_clip: animation.ClipHandle,
        transition_seconds: f32,
        start_phase: animation.StartPhase,
    ) void {
        if (self.look_around_active) {
            self.animator.stopLayer(.look_around, 0.22);
            self.look_around_active = false;
        }
        self.state = .running;
        self.state_timer_seconds = self.randomRange(1.5, 3.2);
        self.animator.play(.locomotion, run_clip, .{
            .loop = true,
            .transition_seconds = transition_seconds,
            .start_phase = start_phase,
        });
    }

    fn pickInwardHeading(self: *RoamingFox) void {
        var target_x: f32 = 0.0;
        var target_z: f32 = 10.5;
        var attempt: u32 = 0;
        while (attempt < 8) : (attempt += 1) {
            const candidate_x = self.randomRange(pen_min_x + 0.9, pen_max_x - 0.9);
            const candidate_z = self.randomRange(pen_min_z + 0.7, pen_max_z - 0.7);
            const dx = candidate_x - self.position_x;
            const dz = candidate_z - self.position_z;
            if (dx * dx + dz * dz >= 9.0) {
                target_x = candidate_x;
                target_z = candidate_z;
                break;
            }
        }
        self.target_yaw_radians = std.math.atan2(
            target_x - self.position_x,
            target_z - self.position_z,
        );
    }

    fn randomFloat(self: *RoamingFox) f32 {
        return self.prng.random().float(f32);
    }

    fn randomRange(self: *RoamingFox, min_value: f32, max_value: f32) f32 {
        assert(max_value >= min_value);
        return min_value + (max_value - min_value) * self.randomFloat();
    }
};

fn initRoamingFoxes(
    fox_skeleton: animation.SkeletonHandle,
    neck_head_mask: animation.MaskHandle,
    clips: [3]animation.ClipHandle,
) [roaming_fox_count]RoamingFox {
    const InitialSpec = struct {
        pose_slot: u32,
        x: f32,
        z: f32,
        yaw_radians: f32,
        state: RoamingFox.State,
        state_timer_seconds: f32,
        start_look_around: bool,
        emissive_color: [3]f32,
        seed: u64,
    };
    const specs = [roaming_fox_count]InitialSpec{
        .{
            .pose_slot = 1,
            .x = -3.0,
            .z = 9.2,
            .yaw_radians = 0.85,
            .state = .walking,
            .state_timer_seconds = 3.4,
            .start_look_around = true,
            .emissive_color = .{ 0.6, 7.2, 10.5 }, // Electric cyan
            .seed = 0x5F0C_1001,
        },
        .{
            .pose_slot = 2,
            .x = 0.5,
            .z = 11.4,
            .yaw_radians = -1.15,
            .state = .running,
            .state_timer_seconds = 2.0,
            .start_look_around = false,
            .emissive_color = .{ 10.5, 5.2, 0.5 }, // Warm amber gold
            .seed = 0x5F0C_2002,
        },
        .{
            .pose_slot = 3,
            .x = 3.2,
            .z = 9.5,
            .yaw_radians = -2.20,
            .state = .surveying,
            .state_timer_seconds = 1.6,
            .start_look_around = false,
            .emissive_color = .{ 10.0, 1.0, 7.5 }, // Vivid magenta
            .seed = 0x5F0C_3003,
        },
    };

    var foxes: [roaming_fox_count]RoamingFox = undefined;
    for (specs, 0..) |spec, index| {
        var animator = animation.Animator(FoxLayer).init(fox_skeleton);
        animator.configureLayer(.look_around, .{
            .mask = neck_head_mask,
            .blend_mode = .override,
        });
        const initial_clip = switch (spec.state) {
            .surveying => clips[0],
            .walking => clips[1],
            .running => clips[2],
        };
        animator.play(.locomotion, initial_clip, .{
            .loop = true,
            .transition_seconds = 0.0,
        });
        if (spec.start_look_around) {
            animator.play(.look_around, clips[0], .{
                .loop = true,
                .transition_seconds = 0.0,
            });
        }
        const initial_speed: f32 = switch (spec.state) {
            .surveying => 0.0,
            .walking => RoamingFox.walk_authored_speed_mps,
            .running => RoamingFox.run_target_speed_mps,
        };
        foxes[index] = .{
            .animator = animator,
            .pose_slot = spec.pose_slot,
            .position_x = spec.x,
            .position_z = spec.z,
            .yaw_radians = spec.yaw_radians,
            .target_yaw_radians = spec.yaw_radians,
            .current_speed_mps = initial_speed,
            .state = spec.state,
            .state_timer_seconds = spec.state_timer_seconds,
            .look_around_timer_seconds = if (spec.start_look_around) 2.8 else 1.4,
            .look_around_active = spec.start_look_around,
            .emissive_color = spec.emissive_color,
            .prng = std.Random.DefaultPrng.init(spec.seed),
        };
    }
    return foxes;
}

fn wrapAngleRadians(angle_radians: f32) f32 {
    return std.math.atan2(@sin(angle_radians), @cos(angle_radians));
}

fn moveToward(current: f32, target: f32, max_delta: f32) f32 {
    assert(max_delta >= 0.0);
    const diff = target - current;
    if (@abs(diff) <= max_delta) return target;
    return current + std.math.copysign(max_delta, diff);
}

fn composeSocketTransform(
    owner_transform: Transform,
    node_model_matrix: Mat4,
    world_offset: Vec3,
    socket_scale: Vec3,
) Transform {
    const node_origin = Vec3.init(
        node_model_matrix.columns[3][0],
        node_model_matrix.columns[3][1],
        node_model_matrix.columns[3][2],
    );
    const scaled_origin = Vec3.init(
        node_origin.x * owner_transform.scale.x,
        node_origin.y * owner_transform.scale.y,
        node_origin.z * owner_transform.scale.z,
    );
    const world_position = owner_transform.rotation
        .rotateVector(scaled_origin)
        .add(owner_transform.position)
        .add(world_offset);

    const basis_x = Vec3.init(
        node_model_matrix.columns[0][0],
        node_model_matrix.columns[0][1],
        node_model_matrix.columns[0][2],
    ).normalize();
    const raw_basis_y = Vec3.init(
        node_model_matrix.columns[1][0],
        node_model_matrix.columns[1][1],
        node_model_matrix.columns[1][2],
    );
    const basis_z = basis_x.cross(raw_basis_y).normalize();
    const basis_y = basis_z.cross(basis_x).normalize();
    const node_rotation = Quaternion.fromOrthonormalBasis(basis_x, basis_y, basis_z);
    const world_rotation = owner_transform.rotation.mul(node_rotation).normalize();
    return Transform.init(world_position, world_rotation, socket_scale);
}

/// `Environment3D.render_scale` steps cycled with `U`. Half scale on a high-DPI screen renders the
/// 3D scene at about the window's point size, a quarter of the native pixels.
const render_scale_steps = [_]f32{ 1.0, 0.75, 0.5 };

/// `GI3D.march_step_pixels_max` steps cycled with `J`: the 4 px default, 1 px (the
/// full-resolution reference, ~1.6x the GPU time at 1280x720), and the cheaper 16 px (~11% less).
const march_step_pixels_steps = [_]u32{ 4, 1, 16 };

/// `GI3D.cascade_zero_distance_scale` steps cycled with `O`: longer intervals stop the cascade
/// merge from leaking light into shadows, paired with `direction_multiplier` (`I`).
const distance_scale_steps = [_]f32{ 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0 };
const default_distance_scale_index: u32 = blk: {
    const target = (GI3D{}).cascade_zero_distance_scale;
    for (distance_scale_steps, 0..) |step, index| {
        if (step == target) break :blk @intCast(index);
    }
    @compileError("GI3D default cascade_zero_distance_scale missing from distance_scale_steps");
};

fn recordHudOverlay(
    command_buffer: *CommandBuffer3D,
    drawable_size: fr.Platform.PixelSize,
    font: fr.TexturePremultipliedSRGB,
    camera_mode_label: []const u8,
    debug_view: DebugView,
    debug_hiz_mip: u32,
    hiz_mip_max: u32,
    shadow_quality: ShadowQuality,
    gi_enabled: bool,
    gi_specular_enabled: bool,
    gi_probe_spacing: GIProbeSpacing,
    march_step_pixels_max: u32,
    cascade_zero_distance_scale: f32,
    direction_multiplier: u32,
    render_scale: f32,
    use_punchy_look: bool,
    bloom_enabled: bool,
    gpu_timestamps_enabled: bool,
    exposure_ev: f32,
    animation_paused: bool,
    fox_clip_name: []const u8,
    sun_enabled: bool,
    light_orbit_enabled: bool,
    timings: WorkTimingSummary,
    stats_3d: DrawStats3D,
) void {
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);
    assert(font != .missing_texture);
    assert(debug_hiz_mip <= hiz_mip_max);

    const screen_width: f32 = @floatFromInt(drawable_size.width);
    const screen_height: f32 = @floatFromInt(drawable_size.height);
    const ui = command_buffer.beginOverlay2D(.{
        .camera_x = screen_width * 0.5,
        .camera_y = screen_height * 0.5,
        .meters_per_pixel = 1.0,
    });

    var mip_buffer: [32]u8 = undefined;
    const mip_suffix: []const u8 = if (debug_view.isHiZ())
        std.fmt.bufPrint(&mip_buffer, " | Mip[,/.]: {d}/{d}", .{ debug_hiz_mip, hiz_mip_max }) catch
            ""
    else
        "";

    var probe_buffer: [24]u8 = undefined;
    const probe_label: []const u8 = if (gi_probe_spacing == .auto)
        std.fmt.bufPrint(
            &probe_buffer,
            "auto({d}px)",
            .{gi_probe_spacing.resolvePixels()},
        ) catch "auto"
    else
        gi_probe_spacing.label();

    var timing_buffer: [64]u8 = undefined;
    const timing_line: []const u8 = if (timings.gpu_ms) |gpu_ms|
        std.fmt.bufPrint(
            &timing_buffer,
            "CPU: {d:.2}ms | GPU[M]: {d:.2}ms | Total: {d:.2}ms",
            .{ timings.cpu_ms, gpu_ms, timings.cpu_ms + gpu_ms },
        ) catch ""
    else if (!gpu_timestamps_enabled)
        std.fmt.bufPrint(
            &timing_buffer,
            "CPU: {d:.2}ms | GPU[M]: off",
            .{timings.cpu_ms},
        ) catch ""
    else
        std.fmt.bufPrint(
            &timing_buffer,
            "CPU: {d:.2}ms | GPU[M]: n/a | Total: {d:.2}ms",
            .{ timings.cpu_ms, timings.cpu_ms },
        ) catch "";

    const render_extent = Renderer.renderExtent(
        .{ .width = drawable_size.width, .height = drawable_size.height },
        render_scale,
    );
    var text_buffer: [640]u8 = undefined;
    const exposure_sign = if (exposure_ev >= 0.0) "+" else "";
    const hud_text = std.fmt.bufPrint(
        &text_buffer,
        "{s}\n" ++
            "Cam[C]: {s} | View[V]: {s}{s}\n" ++
            "Sun[N]: {s} | Orbit[L]: {s} | Shadow[H]: {s}\n" ++
            "GI[G]: {s} | Spec[X]: {s} | Probe[P]: {s} | Step[J]: {d}px | HUD[Tab]\n" ++
            "GI Dist[O]: {d:.1} | Dirs[I]: {d}x | Scale[U]: {d:.2} ({d}x{d})\n" ++
            "Look[T]: {s} | Bloom[B]: {s} | EV[[/]]: {s}{d:.2} | Anim[Spc]: {s}\n" ++
            "Fox[1/2/3]: {s} | 3D: {d}+{d}skin / {d} draws ({d} batches) | shadow: {d} ({d})",
        .{
            timing_line,
            camera_mode_label,
            debug_view.label(),
            mip_suffix,
            if (sun_enabled) "on" else "off",
            if (light_orbit_enabled) "orbit" else "fixed",
            shadow_quality.label(),
            if (gi_enabled) "on" else "off",
            if (gi_specular_enabled) "on" else "off",
            probe_label,
            march_step_pixels_max,
            cascade_zero_distance_scale,
            direction_multiplier,
            render_scale,
            render_extent.width,
            render_extent.height,
            if (use_punchy_look) "punchy" else "default",
            if (bloom_enabled) "on" else "off",
            exposure_sign,
            exposure_ev,
            if (animation_paused) "paused" else "run",
            fox_clip_name,
            stats_3d.instance_count,
            stats_3d.skinned_instance_count,
            stats_3d.draw_call_count,
            stats_3d.indirect_batch_count,
            stats_3d.shadow_draw_call_count,
            stats_3d.shadow_indirect_batch_count,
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

    var pass_buffer: [448]u8 = undefined;
    const pass_text: []const u8 = if (timings.gpu_passes_ms) |passes| blk: {
        // On Apple Silicon / KosmicKrisp, Metal samples counters at encoder boundaries and batches
        // consecutive compute passes (`Hi-Z`, `GI Trace`/`GI Gather`, and `Bloom`) into the
        // preceding graphics encoder's span.
        const debug_specular_only = debug_view == .gi_specular;
        const gi_active = gi_enabled and
            debug_view.usesGI() and
            (!debug_specular_only or gi_specular_enabled);
        const bloom_active = bloom_enabled and debug_view == .lit;
        const compute_batched = builtin.os.tag == .macos and
            passes.hiz_ms == 0.0 and
            passes.gi_trace_ms == 0.0 and
            passes.gi_gather_ms == 0.0;
        if (compute_batched) {
            const gi_compute_label: []const u8 = if (gi_active) "(batched)" else "   0.00ms";
            const bloom_batched = bloom_active and passes.bloom_ms == 0.0;
            const mesh_label: []const u8 = if (!gi_active and bloom_batched)
                "Mesh+Comp+B "
            else
                "Mesh (+comp)";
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
                "GPU Passes\n" ++
                    "Shadow       {d:>5.2}ms\n" ++
                    "{s} {d:>5.2}ms\n" ++
                    "Hi-Z       (batched)\n" ++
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
                    gi_compute_label,
                    gi_compute_label,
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
            "GPU Passes\n" ++
                "Shadow       {d:>5.2}ms\n" ++
                "Mesh         {d:>5.2}ms\n" ++
                "Hi-Z         {d:>5.2}ms\n" ++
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
                passes.gi_trace_ms,
                passes.gi_gather_ms,
                passes.gi_upsample_ms,
                passes.bloom_ms,
                passes.tonemap_hud_ms,
                passes.sumMs(),
            },
        ) catch return;
    } else if (!gpu_timestamps_enabled) "GPU Passes\noff [M]" else "GPU Passes\nn/a";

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

fn buildSceneLighting(light_elapsed_seconds: f32, sun_enabled: bool) Lighting3D {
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

    if (!sun_enabled) {
        return .{
            .to_light = to_light,
            .light_color = Vec3.zero,
            .sky_ambient = Vec3.zero,
            .ground_ambient = Vec3.zero,
        };
    }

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
        toggle_sun: bool = false,
        toggle_light_orbit: bool = false,
        cycle_debug_view: bool = false,
        hiz_mip_steps: i32 = 0,
        toggle_camera_mode: bool = false,
        cycle_shadow_quality: bool = false,
        toggle_gi: bool = false,
        toggle_gi_specular: bool = false,
        cycle_gi_probe_spacing: bool = false,
        cycle_render_scale: bool = false,
        cycle_march_step: bool = false,
        cycle_distance_scale: bool = false,
        cycle_direction_multiplier: bool = false,
        toggle_look_preset: bool = false,
        toggle_bloom: bool = false,
        toggle_gpu_timestamps: bool = false,
        toggle_hud: bool = false,
        exposure_ev_steps: i32 = 0,
        reset_camera: bool = false,
        swap_floor_texture: bool = false,
        select_fox_clip: ?u32 = null,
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
                        .l => {
                            if (event == .key_pressed) action.toggle_light_orbit = true;
                        },
                        .v => {
                            if (event == .key_pressed) action.cycle_debug_view = true;
                        },
                        .comma => {
                            if (event == .key_pressed or event == .key_repeat) {
                                action.hiz_mip_steps -|= 1;
                            }
                        },
                        .period => {
                            if (event == .key_pressed or event == .key_repeat) {
                                action.hiz_mip_steps +|= 1;
                            }
                        },
                        .c => {
                            if (event == .key_pressed) action.toggle_camera_mode = true;
                        },
                        .h => {
                            if (event == .key_pressed) action.cycle_shadow_quality = true;
                        },
                        .g => {
                            if (event == .key_pressed) action.toggle_gi = true;
                        },
                        .x => {
                            if (event == .key_pressed) action.toggle_gi_specular = true;
                        },
                        .p => {
                            if (event == .key_pressed) action.cycle_gi_probe_spacing = true;
                        },
                        .u => {
                            if (event == .key_pressed) action.cycle_render_scale = true;
                        },
                        .j => {
                            if (event == .key_pressed) action.cycle_march_step = true;
                        },
                        .o => {
                            if (event == .key_pressed) action.cycle_distance_scale = true;
                        },
                        .i => {
                            if (event == .key_pressed) action.cycle_direction_multiplier = true;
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
                        .k => {
                            if (event == .key_pressed) action.swap_floor_texture = true;
                        },
                        .m => {
                            if (event == .key_pressed) action.toggle_gpu_timestamps = true;
                        },
                        .tab => {
                            if (event == .key_pressed) action.toggle_hud = true;
                        },
                        .@"1", .numpad1 => {
                            if (event == .key_pressed) action.select_fox_clip = 0;
                        },
                        .@"2", .numpad2 => {
                            if (event == .key_pressed) action.select_fox_clip = 1;
                        },
                        .@"3", .numpad3 => {
                            if (event == .key_pressed) action.select_fox_clip = 2;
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

/// ARPG-first camera controller with a `C` hotkey to detach into free orbit/pan/zoom inspection.
const SceneCamera = struct {
    camera: PerspectiveCamera = .{},
    mode: Mode = .arpg,
    target: Vec3 = Vec3.zero,
    yaw_radians: f32 = arpg_yaw_radians,
    pitch_radians: f32 = arpg_pitch_radians,
    distance: f32 = arpg_default_distance,

    const Mode = enum { arpg, orbit };

    const arpg_yaw_radians: f32 = std.math.degreesToRadians(35.0);
    const arpg_pitch_radians: f32 = std.math.degreesToRadians(50.0);
    const arpg_default_distance: f32 = 18.5;
    const arpg_distance_min: f32 = 9.0;
    const arpg_distance_max: f32 = 32.0;
    const arpg_fov_y_radians: f32 = std.math.degreesToRadians(38.0);
    const arpg_clip_near: f32 = 0.5;
    const arpg_clip_far: f32 = 85.0;

    const orbit_default_yaw_radians: f32 = 0.35;
    const orbit_default_pitch_radians: f32 = 0.45;
    const orbit_default_distance: f32 = 14.0;
    const orbit_distance_min: f32 = 1.5;
    const orbit_distance_max: f32 = 50.0;
    const orbit_fov_y_radians: f32 = std.math.degreesToRadians(55.0);
    const orbit_clip_near: f32 = 0.2;
    const orbit_clip_far: f32 = 120.0;

    // Clamp below +/-90 deg so camera forward never becomes collinear with world up.
    const pitch_radians_max: f32 = 1.48;
    const target_limit: f32 = 100.0;
    const orbit_radians_per_viewport_height: f32 = std.math.pi;
    const zoom_factor_per_step: f32 = 0.90;
    const ground_pan_speed_per_distance: f32 = 0.70;

    fn init() SceneCamera {
        var controller: SceneCamera = .{};
        controller.applyModeProjection();
        controller.syncCamera();
        return controller;
    }

    fn modeLabel(self: *const SceneCamera) []const u8 {
        return switch (self.mode) {
            .arpg => "ARPG",
            .orbit => "Orbit",
        };
    }

    fn toggleMode(self: *SceneCamera) void {
        switch (self.mode) {
            .arpg => {
                self.mode = .orbit;
                self.applyModeProjection();
            },
            .orbit => {
                self.mode = .arpg;
                self.target.y = 0.0;
                self.yaw_radians = arpg_yaw_radians;
                self.pitch_radians = arpg_pitch_radians;
                self.distance = std.math.clamp(
                    self.distance,
                    arpg_distance_min,
                    arpg_distance_max,
                );
                self.applyModeProjection();
            },
        }
        self.syncCamera();
    }

    fn reset(self: *SceneCamera) void {
        self.target = Vec3.zero;
        switch (self.mode) {
            .arpg => {
                self.yaw_radians = arpg_yaw_radians;
                self.pitch_radians = arpg_pitch_radians;
                self.distance = arpg_default_distance;
            },
            .orbit => {
                self.yaw_radians = orbit_default_yaw_radians;
                self.pitch_radians = orbit_default_pitch_radians;
                self.distance = orbit_default_distance;
            },
        }
        self.applyModeProjection();
        self.syncCamera();
    }

    fn update(
        self: *SceneCamera,
        input: SceneInput,
        action: SceneInput.Action,
        viewport_height_pixels: u32,
        delta_time_seconds: f32,
    ) void {
        assert(viewport_height_pixels > 0);
        assert(std.math.isFinite(delta_time_seconds));
        assert(delta_time_seconds >= 0.0);

        const height_pixels: f32 = @floatFromInt(viewport_height_pixels);
        const min_distance = if (self.mode == .arpg) arpg_distance_min else orbit_distance_min;
        const max_distance = if (self.mode == .arpg) arpg_distance_max else orbit_distance_max;

        if (self.mode == .orbit and (action.orbit_delta_x != 0 or action.orbit_delta_y != 0)) {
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
            self.distance = std.math.clamp(next_distance, min_distance, max_distance);
        }

        if (self.mode == .orbit and (action.pan_delta_x != 0 or action.pan_delta_y != 0)) {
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
        assert(self.distance >= min_distance);
        assert(self.distance <= max_distance);
    }

    fn applyModeProjection(self: *SceneCamera) void {
        switch (self.mode) {
            .arpg => {
                self.camera.field_of_view_y_radians = arpg_fov_y_radians;
                self.camera.clip_near = arpg_clip_near;
                self.camera.clip_far = arpg_clip_far;
            },
            .orbit => {
                self.camera.field_of_view_y_radians = orbit_fov_y_radians;
                self.camera.clip_near = orbit_clip_near;
                self.camera.clip_far = orbit_clip_far;
            },
        }
    }

    fn applyTargetOffset(self: *SceneCamera, offset: Vec3) void {
        const next_x = self.target.x + offset.x;
        const next_y = if (self.mode == .arpg) 0.0 else self.target.y + offset.y;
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

    fn syncCamera(self: *SceneCamera) void {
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
fn makeUnitBoxVertices(
    top_uv_u: f32,
    top_uv_v: f32,
    side_uv_u: f32,
    side_uv_v: f32,
) [24]Vertex3D {
    assert(std.math.isFinite(top_uv_u));
    assert(top_uv_u > 0.0);
    assert(std.math.isFinite(top_uv_v));
    assert(top_uv_v > 0.0);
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
            top_uv_u,
            top_uv_v,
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
            top_uv_u,
            top_uv_v,
        ),
    };
    var vertices: [24]Vertex3D = undefined;
    for (faces, 0..) |face, face_index| {
        vertices[face_index * 4 ..][0..4].* = face;
    }
    return vertices;
}

const unit_cube_vertices = makeUnitBoxVertices(1.0, 1.0, 1.0, 1.0);
// 2m x 2m world tiles across each room floor slab.
/// Builds a unit box whose six face UVs match a world-space box of `(size_x, size_y, size_z)` at
/// `meters_per_tile` so bricks, metal panels, and marble slabs keep square texels on every face.
fn makeWorldScaledBoxVertices(
    size_x: f32,
    size_y: f32,
    size_z: f32,
    meters_per_tile: f32,
) [24]Vertex3D {
    assert(std.math.isFinite(size_x));
    assert(size_x > 0.0);
    assert(std.math.isFinite(size_y));
    assert(size_y > 0.0);
    assert(std.math.isFinite(size_z));
    assert(size_z > 0.0);
    assert(std.math.isFinite(meters_per_tile));
    assert(meters_per_tile > 0.0);

    const uv_x = size_x / meters_per_tile;
    const uv_y = size_y / meters_per_tile;
    const uv_z = size_z / meters_per_tile;

    const faces = [6][4]Vertex3D{
        // Front (+Z)
        makeQuadFace(
            .{ .{ -0.5, -0.5, 0.5 }, .{ 0.5, -0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ -0.5, 0.5, 0.5 } },
            .{ 0.0, 0.0, 1.0 },
            uv_x,
            uv_y,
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
            uv_x,
            uv_y,
        ),
        // Right (+X)
        makeQuadFace(
            .{ .{ 0.5, -0.5, 0.5 }, .{ 0.5, -0.5, -0.5 }, .{ 0.5, 0.5, -0.5 }, .{ 0.5, 0.5, 0.5 } },
            .{ 1.0, 0.0, 0.0 },
            uv_z,
            uv_y,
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
            uv_z,
            uv_y,
        ),
        // Top (+Y)
        makeQuadFace(
            .{ .{ -0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, -0.5 }, .{ -0.5, 0.5, -0.5 } },
            .{ 0.0, 1.0, 0.0 },
            uv_x,
            uv_z,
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
            uv_x,
            uv_z,
        ),
    };

    var vertices: [24]Vertex3D = undefined;
    for (faces, 0..) |face, face_index| {
        const base = face_index * 4;
        vertices[base..][0..4].* = face;
    }
    return vertices;
}

const courtyard_floor_vertices = makeUnitBoxVertices(7.0, 6.0, 7.0, 0.2);
const wing_floor_vertices = makeWorldScaledBoxVertices(10.0, 0.4, 12.0, marble_meters_per_tile);
const shrine_floor_vertices = makeWorldScaledBoxVertices(14.0, 0.4, 9.0, marble_meters_per_tile);
const mud_garden_floor_vertices = makeWorldScaledBoxVertices(14.0, 0.4, 9.0, mud_meters_per_tile);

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

const GPUPassTimingsMs = struct {
    shadow_ms: f64,
    mesh_ms: f64,
    hiz_ms: f64,
    gi_trace_ms: f64,
    gi_gather_ms: f64,
    gi_upsample_ms: f64,
    bloom_ms: f64,
    tonemap_hud_ms: f64,

    fn sumMs(self: GPUPassTimingsMs) f64 {
        return self.shadow_ms +
            self.mesh_ms +
            self.hiz_ms +
            self.gi_trace_ms +
            self.gi_gather_ms +
            self.gi_upsample_ms +
            self.bloom_ms +
            self.tonemap_hud_ms;
    }
};

const WorkTimingSummary = struct {
    cpu_ms: f64,
    gpu_ms: ?f64,
    gpu_passes_ms: ?GPUPassTimingsMs,
};

const GPUPassSumsNs = struct {
    shadow_ns: u128 = 0,
    mesh_ns: u128 = 0,
    hiz_ns: u128 = 0,
    gi_trace_ns: u128 = 0,
    gi_gather_ns: u128 = 0,
    gi_upsample_ns: u128 = 0,
    bloom_ns: u128 = 0,
    tonemap_hud_ns: u128 = 0,

    fn add(self: *GPUPassSumsNs, sample: GPUPassTimings3D) void {
        self.shadow_ns += sample.shadow_ns;
        self.mesh_ns += sample.mesh_ns;
        self.hiz_ns += sample.hiz_ns;
        self.gi_trace_ns += sample.gi_trace_ns;
        self.gi_gather_ns += sample.gi_gather_ns;
        self.gi_upsample_ns += sample.gi_upsample_ns;
        self.bloom_ns += sample.bloom_ns;
        self.tonemap_hud_ns += sample.tonemap_hud_ns;
    }

    fn sub(self: *GPUPassSumsNs, sample: GPUPassTimings3D) void {
        self.shadow_ns -= sample.shadow_ns;
        self.mesh_ns -= sample.mesh_ns;
        self.hiz_ns -= sample.hiz_ns;
        self.gi_trace_ns -= sample.gi_trace_ns;
        self.gi_gather_ns -= sample.gi_gather_ns;
        self.gi_upsample_ns -= sample.gi_upsample_ns;
        self.bloom_ns -= sample.bloom_ns;
        self.tonemap_hud_ns -= sample.tonemap_hud_ns;
    }

    fn averageMs(self: GPUPassSumsNs, sample_count: u32) GPUPassTimingsMs {
        assert(sample_count > 0);
        const divisor: f64 = @as(f64, @floatFromInt(sample_count)) *
            @as(f64, @floatFromInt(std.time.ns_per_ms));
        return .{
            .shadow_ms = @as(f64, @floatFromInt(self.shadow_ns)) / divisor,
            .mesh_ms = @as(f64, @floatFromInt(self.mesh_ns)) / divisor,
            .hiz_ms = @as(f64, @floatFromInt(self.hiz_ns)) / divisor,
            .gi_trace_ms = @as(f64, @floatFromInt(self.gi_trace_ns)) / divisor,
            .gi_gather_ms = @as(f64, @floatFromInt(self.gi_gather_ns)) / divisor,
            .gi_upsample_ms = @as(f64, @floatFromInt(self.gi_upsample_ns)) / divisor,
            .bloom_ms = @as(f64, @floatFromInt(self.bloom_ns)) / divisor,
            .tonemap_hud_ms = @as(f64, @floatFromInt(self.tonemap_hud_ns)) / divisor,
        };
    }
};

/// Fixed-capacity rolling average over the latest 32 frames so HUD CPU/GPU work timings stay
/// readable without single-frame flicker or runtime allocation.
const WorkTimingHistory = struct {
    cpu_samples_ns: [sample_count_max]u64 = @splat(0),
    cpu_sum_ns: u128 = 0,
    cpu_count: u32 = 0,
    cpu_cursor: u32 = 0,

    gpu_samples_ns: [sample_count_max]u64 = @splat(0),
    gpu_sum_ns: u128 = 0,
    gpu_count: u32 = 0,
    gpu_cursor: u32 = 0,

    gpu_pass_samples_ns: [sample_count_max]GPUPassTimings3D = @splat(.{}),
    gpu_pass_sums_ns: GPUPassSumsNs = .{},
    gpu_pass_count: u32 = 0,
    gpu_pass_cursor: u32 = 0,

    const sample_count_max: u32 = 32;

    fn record(
        self: *WorkTimingHistory,
        cpu_work_ns: u64,
        gpu_work_ns: ?u64,
        gpu_pass_timings_3d: ?GPUPassTimings3D,
    ) void {
        assert(self.cpu_count <= sample_count_max);
        assert(self.gpu_count <= sample_count_max);
        assert(self.gpu_pass_count <= sample_count_max);

        const cpu_slot: usize = @intCast(self.cpu_cursor);
        if (self.cpu_count == sample_count_max) {
            self.cpu_sum_ns -= self.cpu_samples_ns[cpu_slot];
        } else {
            self.cpu_count += 1;
        }
        self.cpu_samples_ns[cpu_slot] = cpu_work_ns;
        self.cpu_sum_ns += cpu_work_ns;
        self.cpu_cursor = (self.cpu_cursor + 1) % sample_count_max;

        if (gpu_work_ns) |gpu_ns| {
            const gpu_slot: usize = @intCast(self.gpu_cursor);
            if (self.gpu_count == sample_count_max) {
                self.gpu_sum_ns -= self.gpu_samples_ns[gpu_slot];
            } else {
                self.gpu_count += 1;
            }
            self.gpu_samples_ns[gpu_slot] = gpu_ns;
            self.gpu_sum_ns += gpu_ns;
            self.gpu_cursor = (self.gpu_cursor + 1) % sample_count_max;
        }

        if (gpu_pass_timings_3d) |pass_timings| {
            const pass_slot: usize = @intCast(self.gpu_pass_cursor);
            if (self.gpu_pass_count == sample_count_max) {
                self.gpu_pass_sums_ns.sub(self.gpu_pass_samples_ns[pass_slot]);
            } else {
                self.gpu_pass_count += 1;
            }
            self.gpu_pass_samples_ns[pass_slot] = pass_timings;
            self.gpu_pass_sums_ns.add(pass_timings);
            self.gpu_pass_cursor = (self.gpu_pass_cursor + 1) % sample_count_max;
        }
    }

    fn summary(self: *const WorkTimingHistory) WorkTimingSummary {
        assert(self.cpu_count <= sample_count_max);
        assert(self.gpu_count <= sample_count_max);
        assert(self.gpu_pass_count <= sample_count_max);
        const ns_per_ms: f64 = @floatFromInt(std.time.ns_per_ms);
        const cpu_ms: f64 = if (self.cpu_count > 0)
            @as(f64, @floatFromInt(self.cpu_sum_ns)) /
                (@as(f64, @floatFromInt(self.cpu_count)) * ns_per_ms)
        else
            0.0;
        const gpu_ms: ?f64 = if (self.gpu_count > 0)
            @as(f64, @floatFromInt(self.gpu_sum_ns)) /
                (@as(f64, @floatFromInt(self.gpu_count)) * ns_per_ms)
        else
            null;
        const gpu_passes_ms: ?GPUPassTimingsMs = if (self.gpu_pass_count > 0)
            self.gpu_pass_sums_ns.averageMs(self.gpu_pass_count)
        else
            null;
        return .{
            .cpu_ms = cpu_ms,
            .gpu_ms = gpu_ms,
            .gpu_passes_ms = gpu_passes_ms,
        };
    }
};

fn ticksToNs(delta_ticks: u64, frequency_hz: u64) u64 {
    assert(frequency_hz > 0);
    const scaled: u128 = @as(u128, delta_ticks) * std.time.ns_per_s;
    return @intCast(@divTrunc(scaled, frequency_hz));
}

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
