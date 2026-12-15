const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");
const vk = fr.vk;
const Device = fr.vulkan.Device;
const Swapchain = fr.vulkan.swapchain.Swapchain;
const RetiredSwapchains = fr.vulkan.swapchain.RetiredSwapchains;
const HostBuffer = fr.vulkan.resources.HostBuffer;
const findDeviceLocalMemoryType = fr.vulkan.resources.findDeviceLocalMemoryType;
const makeColorImageBarrier = fr.vulkan.resources.makeColorImageBarrier;

const mesh_shader_bytes align(@alignOf(u32)) = @embedFile("mesh_shader").*;
const instance_count_max: u32 = 1024;
const push_constant_size_max: u32 = 128;

// Fixed-function vertex layout matching `VertexInput` locations 0..3 in `mesh.slang`.
const Vertex3D = extern struct {
    position: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
    tangent: [4]f32, // xyz = +U tangent, w = +/-1 handedness (B = cross(N, T) * w).
};

const DebugView = enum(u32) {
    lit = 0,
    world_normals = 1,
    uv_checker = 2,

    fn next(self: DebugView) DebugView {
        return switch (self) {
            .lit => .world_normals,
            .world_normals => .uv_checker,
            .uv_checker => .lit,
        };
    }

    fn label(self: DebugView) []const u8 {
        return switch (self) {
            .lit => "lit",
            .world_normals => "world normals",
            .uv_checker => "UV checker",
        };
    }
};

// Scalar-layout match for `struct GPUInstance` in `assets/shaders/mesh.slang`.
const GPUInstance = extern struct {
    transform: Transform,
    base_color: [4]f32,
    roughness: f32,
    metallic: f32,
    normal_scale: f32 = 0.0,
};

// 16-byte-aligned scalar-layout match for `struct FrameUniforms` in `assets/shaders/mesh.slang`.
const FrameUniforms = extern struct {
    view_projection: Mat4,
    camera_position: [3]f32,
    debug_view: u32,
    to_light: [3]f32,
    _pad0: f32 = 0.0,
    light_color: [3]f32,
    _pad1: f32 = 0.0,
    sky_ambient: [3]f32,
    _pad2: f32 = 0.0,
    ground_ambient: [3]f32,
    _pad3: f32 = 0.0,
};

// Scalar-layout match for `struct MeshPushConstants` in `assets/shaders/mesh.slang`.
const MeshPushConstants = extern struct {
    first_instance: u32,
};

comptime {
    assert(mesh_shader_bytes.len > 0);
    assert(mesh_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(Vec3) == 12);
    assert(@sizeOf(Quaternion) == 16);
    assert(@sizeOf(Transform) == 40);
    assert(@offsetOf(Transform, "position") == 0);
    assert(@offsetOf(Transform, "scale") == 12);
    assert(@offsetOf(Transform, "rotation") == 24);
    assert(@sizeOf(Mat4) == 64);
    assert(@sizeOf(Vertex3D) == 48);
    assert(@offsetOf(Vertex3D, "position") == 0);
    assert(@offsetOf(Vertex3D, "normal") == 12);
    assert(@offsetOf(Vertex3D, "uv") == 24);
    assert(@offsetOf(Vertex3D, "tangent") == 32);
    assert(@sizeOf(Vertex3D) % @alignOf(u32) == 0);
    assert(@sizeOf(GPUInstance) == 68);
    assert(@offsetOf(GPUInstance, "transform") == 0);
    assert(@offsetOf(GPUInstance, "base_color") == 40);
    assert(@offsetOf(GPUInstance, "roughness") == 56);
    assert(@offsetOf(GPUInstance, "metallic") == 60);
    assert(@offsetOf(GPUInstance, "normal_scale") == 64);
    assert(@sizeOf(FrameUniforms) == 144);
    assert(@offsetOf(FrameUniforms, "view_projection") == 0);
    assert(@offsetOf(FrameUniforms, "camera_position") == 64);
    assert(@offsetOf(FrameUniforms, "debug_view") == 76);
    assert(@offsetOf(FrameUniforms, "to_light") == 80);
    assert(@offsetOf(FrameUniforms, "light_color") == 96);
    assert(@offsetOf(FrameUniforms, "sky_ambient") == 112);
    assert(@offsetOf(FrameUniforms, "ground_ambient") == 128);
    assert(@sizeOf(MeshPushConstants) == 4);
    assert(@sizeOf(MeshPushConstants) <= push_constant_size_max);
    assert(@sizeOf(MeshPushConstants) % 4 == 0);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;

    var platform: fr.Platform = .empty;
    try platform.init(.{ .title = "GPU 3D testbed", .width = 1280, .height = 720 });
    defer platform.deinit();

    var device = try Device.init(.{
        .platform = &platform,
        .application_name = "gpu-3d-testbed",
        .enable_validation = (builtin.mode == .debug),
    });
    defer device.deinit();

    const vk_device = device.vk_device;
    const logical_device = device.logical_device;

    const initial_size = platform.drawableSize();
    if (initial_size.width == 0 or initial_size.height == 0) {
        return error.ZeroDrawableSize;
    }

    const swapchain_config: Swapchain.Config = .{
        .physical_device = device.selected_device.handle,
        .logical_device = logical_device,
        .surface = device.surface,
        .graphics_queue_family = device.selected_device.graphics_queue_family,
        .present_queue_family = device.selected_device.present_queue_family,
        .drawable_size = initial_size,
        .preferred_present_mode = .fifo_khr,
        .image_usage = .{ .color_attachment = true },
        .enable_present_fences = device.selected_device.swapchain_maintenance_1 != .none,
    };

    var retired_swapchains: RetiredSwapchains = .{};
    defer retired_swapchains.deinit(vk_device, logical_device);

    var swapchain = try Swapchain.init(device.vk_instance, vk_device, swapchain_config);
    defer swapchain.deinit(vk_device, logical_device);
    swapchain.logSummary();

    var depth_buffer = try DepthBuffer.init(
        vk_device,
        logical_device,
        device.memory_properties,
        swapchain.extent,
    );
    defer depth_buffer.deinit(vk_device, logical_device);
    depth_buffer.logSummary();

    var mesh_pipeline = try MeshPipeline.init(
        vk_device,
        logical_device,
        swapchain.surface_format.format,
    );
    defer mesh_pipeline.deinit(vk_device, logical_device);

    var scene_textures = try SceneTextures.init(io, gpa, &device);
    defer scene_textures.deinit(vk_device, logical_device);

    // @TODO(adi): We need to move this to a binary format
    const startup_geometry = blk: {
        var mesh_builder = try MeshBuilder.init(gpa);
        defer mesh_builder.deinit(gpa);

        var glb_scratch_arena = std.heap.ArenaAllocator.init(gpa);
        defer glb_scratch_arena.deinit();

        var png_scratch_arena = std.heap.ArenaAllocator.init(gpa);
        defer png_scratch_arena.deinit();

        const loaded_meshes: SceneMeshes = .{
            .tiled_floor = try mesh_builder.appendMesh(&tiled_floor_vertices, &unit_cube_indices),
            .cube = try mesh_builder.appendMesh(&unit_cube_vertices, &unit_cube_indices),
            .pyramid = try mesh_builder.appendMesh(&unit_pyramid_vertices, &unit_pyramid_indices),
        };
        var loaded_avocado = try GLBModel.loadFromFile(
            io,
            gpa,
            &glb_scratch_arena,
            &png_scratch_arena,
            &device,
            &mesh_builder,
            "assets/mesh/Avocado.glb",
        );
        errdefer loaded_avocado.deinit(vk_device, logical_device);

        var loaded_water_bottle = try GLBModel.loadFromFile(
            io,
            gpa,
            &glb_scratch_arena,
            &png_scratch_arena,
            &device,
            &mesh_builder,
            "assets/mesh/WaterBottle.glb",
        );
        errdefer loaded_water_bottle.deinit(vk_device, logical_device);

        const loaded_buffer = try MeshBuffer.init(
            vk_device,
            logical_device,
            device.graphics_queue,
            device.selected_device.graphics_queue_family,
            device.memory_properties,
            mesh_builder.vertexSlice(),
            mesh_builder.indexSlice(),
        );
        break :blk .{
            .meshes = loaded_meshes,
            .buffer = loaded_buffer,
            .avocado = loaded_avocado,
            .water_bottle = loaded_water_bottle,
        };
    };
    const scene_meshes = startup_geometry.meshes;
    var mesh_buffer = startup_geometry.buffer;
    var avocado_model = startup_geometry.avocado;
    var water_bottle_model = startup_geometry.water_bottle;
    defer water_bottle_model.deinit(vk_device, logical_device);
    defer avocado_model.deinit(vk_device, logical_device);
    defer mesh_buffer.deinit(vk_device, logical_device);
    mesh_buffer.logSummary();

    const instance_buffer_size_bytes: vk.DeviceSize =
        @as(vk.DeviceSize, instance_count_max) * @sizeOf(GPUInstance);
    var frames = try FrameSync.initAll(
        vk_device,
        logical_device,
        device.selected_device.graphics_queue_family,
        device.memory_properties,
        instance_buffer_size_bytes,
    );
    defer FrameSync.deinitAll(vk_device, logical_device, &frames);
    frames[0].instance_buffer.logSummary("Mesh instance SSBO (per-frame)");
    frames[0].uniform_buffer.logSummary("Frame uniforms UBO (per-frame)");

    // Registered last so LIFO teardown waits for the GPU before destroying frames or images.
    defer device.waitIdle();

    std.log.info(
        "Controls: LMB orbit, RMB pan, Scroll zoom, ESDF ground pan, R reset camera, " ++
            "L sun orbit, V debug view, Space pause, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    var camera: OrbitCamera = .{};
    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );

    var input_state: SceneInput = .{};
    var last_frame_timestamp = std.Io.Clock.awake.now(io);
    var elapsed_seconds: f32 = 0.0;
    var light_elapsed_seconds: f32 = 0.0;
    var animation_paused = false;
    var light_orbit_enabled = false;
    var debug_view: DebugView = .lit;
    var frame_index: u32 = 0;
    var completed_frame_count: u64 = 0;
    var swapchain_needs_recreate = false;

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
        if (action.reset_camera) {
            camera.reset();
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
            swapchain_needs_recreate = true;
            if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                break;
            }
            continue;
        }
        const size_changed =
            live_size.width != swapchain.extent.width or
            live_size.height != swapchain.extent.height;
        if (swapchain_needs_recreate or size_changed) {
            const recreated = try recreateSwapchainAndDepth(
                device.vk_instance,
                vk_device,
                logical_device,
                device.memory_properties,
                &frames,
                &swapchain,
                swapchain_config,
                live_size,
                &retired_swapchains,
                completed_frame_count,
                &depth_buffer,
                &mesh_pipeline,
            );
            swapchain_needs_recreate = !recreated;
            if (swapchain_needs_recreate) continue;
        }

        camera.update(input_state, action, swapchain.extent.height, delta_time_seconds);

        const scene = buildShowcaseScene(
            elapsed_seconds,
            scene_meshes,
            &scene_textures,
            &avocado_model,
            &water_bottle_model,
        );
        const aspect_ratio: f32 = @as(f32, @floatFromInt(swapchain.extent.width)) /
            @as(f32, @floatFromInt(swapchain.extent.height));
        const frame_uniforms = buildFrameUniforms(
            camera,
            aspect_ratio,
            light_elapsed_seconds,
            debug_view,
        );

        const frame_outcome = try renderMeshFrame(
            vk_device,
            logical_device,
            device.graphics_queue,
            device.present_queue,
            &swapchain,
            &depth_buffer,
            &mesh_pipeline,
            &mesh_buffer,
            scene_textures.sampler.handle,
            &frames[@as(usize, frame_index)],
            &frame_uniforms,
            scene.instanceSlice(),
            scene.batchSlice(),
        );

        switch (frame_outcome.result) {
            .ok => {
                frame_index = (frame_index + 1) % FrameSync.count_max;
                completed_frame_count += 1;
                retired_swapchains.reclaimReady(vk_device, logical_device, completed_frame_count);
            },
            .recreate_swapchain => {
                swapchain_needs_recreate = true;
                if (frame_outcome.submitted) {
                    frame_index = (frame_index + 1) % FrameSync.count_max;
                    completed_frame_count += 1;
                    retired_swapchains.reclaimReady(
                        vk_device,
                        logical_device,
                        completed_frame_count,
                    );
                }
            },
        }
    }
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

const SceneMeshes = struct {
    tiled_floor: MeshRange,
    cube: MeshRange,
    pyramid: MeshRange,
};

const DrawBatch = struct {
    mesh: MeshRange,
    first_instance: u32,
    instance_count: u32,
    base_color_view: vk.ImageView,
    orm_view: vk.ImageView,
    normal_view: vk.ImageView,
};

const ShowcaseScene = struct {
    instances: [instance_capacity]GPUInstance = undefined,
    batches: [batch_capacity]DrawBatch = undefined,
    instance_count: u32 = 0,
    batch_count: u32 = 0,

    const instance_capacity: u32 = 64;
    const batch_capacity: u32 = 64;

    fn appendInstance(self: *ShowcaseScene, instance: GPUInstance) u32 {
        assert(self.instance_count < instance_capacity);
        const index = self.instance_count;
        self.instances[@as(usize, index)] = instance;
        self.instance_count += 1;
        return index;
    }

    fn appendBatch(self: *ShowcaseScene, batch: DrawBatch) void {
        assert(self.batch_count < batch_capacity);
        self.batches[@as(usize, self.batch_count)] = batch;
        self.batch_count += 1;
    }

    fn appendModel(
        self: *ShowcaseScene,
        model: *const GLBModel,
        transform: Transform,
        fallback_textures: *const SceneTextures,
    ) void {
        assert(model.primitive_count > 0);
        for (model.primitiveSlice()) |primitive| {
            const first_instance = self.appendInstance(.{
                .transform = transform,
                .base_color = primitive.base_color_factor,
                .roughness = primitive.roughness_factor,
                .metallic = primitive.metallic_factor,
                .normal_scale = primitive.normal_scale,
            });
            const base_color_view = if (primitive.base_color_texture_index) |texture_index|
                model.textures[@as(usize, texture_index)].view
            else
                fallback_textures.white_srgb.view;
            const orm_view = if (primitive.orm_texture_index) |texture_index|
                model.textures[@as(usize, texture_index)].view
            else
                fallback_textures.white_unorm.view;
            const normal_view = if (primitive.normal_texture_index) |texture_index|
                model.textures[@as(usize, texture_index)].view
            else
                fallback_textures.flat_normal_unorm.view;
            self.appendBatch(.{
                .mesh = primitive.mesh,
                .first_instance = first_instance,
                .instance_count = 1,
                .base_color_view = base_color_view,
                .orm_view = orm_view,
                .normal_view = normal_view,
            });
        }
    }

    fn instanceSlice(self: *const ShowcaseScene) []const GPUInstance {
        assert(self.instance_count <= instance_capacity);
        return self.instances[0..@as(usize, self.instance_count)];
    }

    fn batchSlice(self: *const ShowcaseScene) []const DrawBatch {
        assert(self.batch_count <= batch_capacity);
        return self.batches[0..@as(usize, self.batch_count)];
    }
};

/// Builds the floor slab, central glossy cube, three orbiting satellites, and the two loaded GLB
/// models (`Avocado.glb` and `WaterBottle.glb`) floating gently off to the left side.
fn buildShowcaseScene(
    elapsed_seconds: f32,
    meshes: SceneMeshes,
    textures: *const SceneTextures,
    avocado: *const GLBModel,
    water_bottle: *const GLBModel,
) ShowcaseScene {
    assert(std.math.isFinite(elapsed_seconds));
    assert(elapsed_seconds >= 0.0);
    assert(meshes.tiled_floor.index_count > 0);
    assert(meshes.cube.index_count > 0);
    assert(meshes.pyramid.index_count > 0);
    assert(textures.white_srgb.view != .null);
    assert(textures.white_unorm.view != .null);
    assert(textures.flat_normal_unorm.view != .null);
    assert(textures.paving_srgb.view != .null);
    assert(textures.cobblestone_srgb.view != .null);
    assert(avocado.primitive_count > 0);
    assert(water_bottle.primitive_count > 0);

    const floor_transform = Transform.init(
        Vec3.init(0.0, -1.65, 0.0),
        Quaternion.identity,
        Vec3.init(10.0, 0.2, 10.0),
    );

    const central_rotation = Quaternion.rotateY(elapsed_seconds * 0.7).mul(
        Quaternion.rotateX(elapsed_seconds * 0.45),
    );
    const central_cube_transform = Transform.init(Vec3.zero, central_rotation, Vec3.splat(1.25));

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

    var scene: ShowcaseScene = .{};
    const floor_instance = scene.appendInstance(.{
        .transform = floor_transform,
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.85,
        .metallic = 0.0,
    });
    scene.appendBatch(.{
        .mesh = meshes.tiled_floor,
        .first_instance = floor_instance,
        .instance_count = 1,
        .base_color_view = textures.cobblestone_srgb.view,
        .orm_view = textures.white_unorm.view,
        .normal_view = textures.flat_normal_unorm.view,
    });

    const central_instance = scene.appendInstance(.{
        .transform = central_cube_transform,
        .base_color = .{ 0.72, 0.16, 0.14, 1.0 },
        .roughness = 0.25,
        .metallic = 0.0,
    });
    scene.appendBatch(.{
        .mesh = meshes.cube,
        .first_instance = central_instance,
        .instance_count = 1,
        .base_color_view = textures.white_srgb.view,
        .orm_view = textures.white_unorm.view,
        .normal_view = textures.flat_normal_unorm.view,
    });

    const satellite_instance = scene.appendInstance(.{
        .transform = satellite_cube_transform,
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.65,
        .metallic = 0.0,
    });
    scene.appendBatch(.{
        .mesh = meshes.cube,
        .first_instance = satellite_instance,
        .instance_count = 1,
        .base_color_view = textures.paving_srgb.view,
        .orm_view = textures.white_unorm.view,
        .normal_view = textures.flat_normal_unorm.view,
    });

    const first_pyramid_instance = scene.appendInstance(.{
        .transform = pyramid_first_transform,
        .base_color = .{ 0.95, 0.72, 0.28, 1.0 },
        .roughness = 0.28,
        .metallic = 1.0,
    });
    _ = scene.appendInstance(.{
        .transform = pyramid_second_transform,
        .base_color = .{ 0.86, 0.89, 0.94, 1.0 },
        .roughness = 0.18,
        .metallic = 1.0,
    });
    scene.appendBatch(.{
        .mesh = meshes.pyramid,
        .first_instance = first_pyramid_instance,
        .instance_count = 2,
        .base_color_view = textures.white_srgb.view,
        .orm_view = textures.white_unorm.view,
        .normal_view = textures.flat_normal_unorm.view,
    });

    scene.appendModel(avocado, avocado_transform, textures);
    scene.appendModel(water_bottle, water_bottle_transform, textures);
    return scene;
}

fn buildFrameUniforms(
    camera: OrbitCamera,
    aspect_ratio: f32,
    light_elapsed_seconds: f32,
    debug_view: DebugView,
) FrameUniforms {
    assert(std.math.isFinite(aspect_ratio));
    assert(aspect_ratio > 0.0);
    assert(std.math.isFinite(light_elapsed_seconds));
    assert(light_elapsed_seconds >= 0.0);

    const camera_position = camera.eyePosition();
    const view_projection = camera.viewProjectionMatrix(aspect_ratio);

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
        .view_projection = view_projection,
        .camera_position = .{ camera_position.x, camera_position.y, camera_position.z },
        .debug_view = @backingInt(debug_view),
        .to_light = .{ to_light.x, to_light.y, to_light.z },
        // Lambertian `albedo / pi` divides by pi, so ~2.1 linear radiance gives bright diffuse
        // (~0.67 max) while keeping untonemapped output clean on the sRGB swapchain.
        .light_color = .{ 2.1, 2.02, 1.88 },
        .sky_ambient = .{ 0.12, 0.17, 0.26 },
        .ground_ambient = .{ 0.05, 0.04, 0.035 },
    };
}

const OrbitCamera = struct {
    target: Vec3 = Vec3.zero,
    yaw_radians: f32 = default_yaw_radians,
    pitch_radians: f32 = default_pitch_radians,
    distance: f32 = default_distance,
    field_of_view_y_radians: f32 = std.math.degreesToRadians(55.0),
    clip_near: f32 = 0.1,
    clip_far: f32 = 100.0,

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

    fn reset(self: *OrbitCamera) void {
        self.target = Vec3.zero;
        self.yaw_radians = default_yaw_radians;
        self.pitch_radians = default_pitch_radians;
        self.distance = default_distance;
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
            const eye = self.eyePosition();
            const forward = self.target.sub(eye).normalize();
            const right = forward.cross(Vec3.unit_y).normalize();
            const camera_up = right.cross(forward);
            const world_height = 2.0 * self.distance * @tan(self.field_of_view_y_radians * 0.5);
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

    fn eyePosition(self: OrbitCamera) Vec3 {
        const cos_pitch = @cos(self.pitch_radians);
        const offset = Vec3.init(
            cos_pitch * @sin(self.yaw_radians) * self.distance,
            @sin(self.pitch_radians) * self.distance,
            cos_pitch * @cos(self.yaw_radians) * self.distance,
        );
        return self.target.add(offset);
    }

    fn viewMatrix(self: OrbitCamera) Mat4 {
        return Mat4.lookAt(self.eyePosition(), self.target, Vec3.unit_y);
    }

    fn projectionMatrix(self: OrbitCamera, aspect_ratio: f32) Mat4 {
        assert(std.math.isFinite(aspect_ratio));
        assert(aspect_ratio > 0.0);
        return Mat4.perspectiveVulkan(
            self.field_of_view_y_radians,
            aspect_ratio,
            self.clip_near,
            self.clip_far,
        );
    }

    fn viewProjectionMatrix(self: OrbitCamera, aspect_ratio: f32) Mat4 {
        return self.projectionMatrix(aspect_ratio).mul(self.viewMatrix());
    }
};

const Vec3 = extern struct {
    x: f32,
    y: f32,
    z: f32,

    const zero: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 0.0 };
    const one: Vec3 = .{ .x = 1.0, .y = 1.0, .z = 1.0 };
    const unit_x: Vec3 = .{ .x = 1.0, .y = 0.0, .z = 0.0 };
    const unit_y: Vec3 = .{ .x = 0.0, .y = 1.0, .z = 0.0 };
    const unit_z: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 1.0 };

    fn init(x: f32, y: f32, z: f32) Vec3 {
        assert(std.math.isFinite(x));
        assert(std.math.isFinite(y));
        assert(std.math.isFinite(z));
        return .{ .x = x, .y = y, .z = z };
    }

    fn splat(value: f32) Vec3 {
        assert(std.math.isFinite(value));
        return .{ .x = value, .y = value, .z = value };
    }

    fn add(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
    }

    fn sub(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }

    fn scale(vector: Vec3, factor: f32) Vec3 {
        assert(std.math.isFinite(factor));
        return .{ .x = vector.x * factor, .y = vector.y * factor, .z = vector.z * factor };
    }

    fn negate(vector: Vec3) Vec3 {
        return .{ .x = -vector.x, .y = -vector.y, .z = -vector.z };
    }

    fn dot(a: Vec3, b: Vec3) f32 {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    fn cross(a: Vec3, b: Vec3) Vec3 {
        return .{
            .x = a.y * b.z - a.z * b.y,
            .y = a.z * b.x - a.x * b.z,
            .z = a.x * b.y - a.y * b.x,
        };
    }

    fn lengthSquared(vector: Vec3) f32 {
        return vector.dot(vector);
    }

    fn length(vector: Vec3) f32 {
        const length_sq = vector.lengthSquared();
        assert(length_sq >= 0.0);
        return @sqrt(length_sq);
    }

    fn normalize(vector: Vec3) Vec3 {
        const magnitude = vector.length();
        assert(std.math.isFinite(magnitude));
        assert(magnitude > 0.0);
        const inverse_magnitude = 1.0 / magnitude;
        assert(std.math.isFinite(inverse_magnitude));
        return vector.scale(inverse_magnitude);
    }
};

// Unit Hamilton quaternion (`x, y, z` imaginary vector, `w` scalar) matching `float4` in Slang.
const Quaternion = extern struct {
    x: f32,
    y: f32,
    z: f32,
    w: f32,

    const identity: Quaternion = .{ .x = 0.0, .y = 0.0, .z = 0.0, .w = 1.0 };

    fn fromAxisAngle(axis: Vec3, angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const unit_axis = axis.normalize();
        const half_angle = angle_radians * 0.5;
        const sine = @sin(half_angle);
        const cosine = @cos(half_angle);
        return .{
            .x = unit_axis.x * sine,
            .y = unit_axis.y * sine,
            .z = unit_axis.z * sine,
            .w = cosine,
        };
    }

    fn rotateX(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = @sin(half_angle), .y = 0.0, .z = 0.0, .w = @cos(half_angle) };
    }

    fn rotateY(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = 0.0, .y = @sin(half_angle), .z = 0.0, .w = @cos(half_angle) };
    }

    fn rotateZ(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = 0.0, .y = 0.0, .z = @sin(half_angle), .w = @cos(half_angle) };
    }

    /// Composes rotations in column-vector order: applies `right` first, then `left`.
    fn mul(left: Quaternion, right: Quaternion) Quaternion {
        return .{
            .x = left.w * right.x + left.x * right.w + left.y * right.z - left.z * right.y,
            .y = left.w * right.y - left.x * right.z + left.y * right.w + left.z * right.x,
            .z = left.w * right.z + left.x * right.y - left.y * right.x + left.z * right.w,
            .w = left.w * right.w - left.x * right.x - left.y * right.y - left.z * right.z,
        };
    }

    fn normalize(self: Quaternion) Quaternion {
        const length_sq =
            self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        assert(std.math.isFinite(length_sq));
        assert(length_sq > 0.0);
        const inverse_length = 1.0 / @sqrt(length_sq);
        assert(std.math.isFinite(inverse_length));
        return .{
            .x = self.x * inverse_length,
            .y = self.y * inverse_length,
            .z = self.z * inverse_length,
            .w = self.w * inverse_length,
        };
    }
};

// Local-to-world TRS transform matching `struct Transform` in `assets/shaders/mesh.slang`.
// Requiring strictly positive per-axis scale preserves outward winding and lets the shader
// transform normals via `normalize(rotateByQuaternion(rotation, normal / scale))`.
const Transform = extern struct {
    position: Vec3 = Vec3.zero,
    scale: Vec3 = Vec3.one,
    rotation: Quaternion = Quaternion.identity,

    fn init(position: Vec3, rotation: Quaternion, scale: Vec3) Transform {
        assert(std.math.isFinite(position.x));
        assert(std.math.isFinite(position.y));
        assert(std.math.isFinite(position.z));
        assert(std.math.isFinite(scale.x));
        assert(std.math.isFinite(scale.y));
        assert(std.math.isFinite(scale.z));
        assert(scale.x > 0.0);
        assert(scale.y > 0.0);
        assert(scale.z > 0.0);
        return .{
            .position = position,
            .scale = scale,
            .rotation = rotation.normalize(),
        };
    }
};

// Column-major 4x4 matrix (`columns[column][row]`) matching Slang `column_major float4x4`.
const Mat4 = extern struct {
    columns: [4][4]f32,

    const identity: Mat4 = .{
        .columns = .{
            .{ 1.0, 0.0, 0.0, 0.0 },
            .{ 0.0, 1.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 1.0, 0.0 },
            .{ 0.0, 0.0, 0.0, 1.0 },
        },
    };

    fn mul(left: Mat4, right: Mat4) Mat4 {
        var result: Mat4 = undefined;
        for (0..4) |column| {
            for (0..4) |row| {
                result.columns[column][row] =
                    left.columns[0][row] * right.columns[column][0] +
                    left.columns[1][row] * right.columns[column][1] +
                    left.columns[2][row] * right.columns[column][2] +
                    left.columns[3][row] * right.columns[column][3];
            }
        }
        return result;
    }

    /// Right-handed Y-up view transform looking from `eye` toward `target` (camera forward = -Z).
    fn lookAt(eye: Vec3, target: Vec3, world_up: Vec3) Mat4 {
        const forward = target.sub(eye).normalize();
        const right = forward.cross(world_up).normalize();
        const camera_up = right.cross(forward);

        return .{
            .columns = .{
                .{ right.x, camera_up.x, -forward.x, 0.0 },
                .{ right.y, camera_up.y, -forward.y, 0.0 },
                .{ right.z, camera_up.z, -forward.z, 0.0 },
                .{ -right.dot(eye), -camera_up.dot(eye), forward.dot(eye), 1.0 },
            },
        };
    }

    /// Right-handed perspective projection for Vulkan clip space: flips Y downward and maps
    /// `[-clip_near, -clip_far]` into Standard-Z `[0.0, 1.0]`.
    fn perspectiveVulkan(
        field_of_view_y_radians: f32,
        aspect_ratio: f32,
        clip_near: f32,
        clip_far: f32,
    ) Mat4 {
        assert(field_of_view_y_radians > 0.0);
        assert(field_of_view_y_radians < std.math.pi);
        assert(std.math.isFinite(aspect_ratio));
        assert(aspect_ratio > 0.0);
        assert(std.math.isFinite(clip_near));
        assert(std.math.isFinite(clip_far));
        assert(clip_near > 0.0);
        assert(clip_far > clip_near);

        const half_tangent = @tan(field_of_view_y_radians * 0.5);
        assert(half_tangent > 0.0);
        const focal_length = 1.0 / half_tangent;
        const depth_range = clip_near - clip_far;
        assert(depth_range < 0.0);

        return .{
            .columns = .{
                .{ focal_length / aspect_ratio, 0.0, 0.0, 0.0 },
                .{ 0.0, -focal_length, 0.0, 0.0 },
                .{ 0.0, 0.0, clip_far / depth_range, -1.0 },
                .{ 0.0, 0.0, (clip_near * clip_far) / depth_range, 0.0 },
            },
        };
    }
};

// TODO: Consolidate `DepthBuffer` and `GpuTexture` over a shared `GPUImage` primitive in
// `src/vulkan/resources.zig` (parameterized by format, usage, and aspect mask) during post-6D
// compression once additional 3D image types (model textures, shadow maps) are settled.
const DepthBuffer = struct {
    image: vk.Image = .null,
    memory: vk.DeviceMemory = .null,
    view: vk.ImageView = .null,
    extent: vk.Extent2D = .{ .width = 0, .height = 0 },
    memory_type_index: u32 = 0,

    // `d32_sfloat` has mandatory optimal-tiling depth attachment support in Vulkan.
    const format: vk.Format = .d32_sfloat;
    const bytes_per_pixel: u32 = 4;

    const InitError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateImageError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindImageMemoryError ||
        vk.DeviceWrapper.CreateImageViewError;

    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        extent: vk.Extent2D,
    ) InitError!DepthBuffer {
        assert(extent.width > 0);
        assert(extent.height > 0);

        const image = try vk_device.createImage(logical_device, &.{
            .image_type = .@"2d",
            .format = format,
            .extent = .{ .width = extent.width, .height = extent.height, .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{ .depth_stencil_attachment = true },
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vk_device.destroyImage(logical_device, image, null);
        assert(image != .null);

        const requirements = vk_device.getImageMemoryRequirements(logical_device, image);
        const min_bytes = @as(vk.DeviceSize, extent.width) * extent.height * bytes_per_pixel;
        assert(requirements.size >= min_bytes);
        assert(requirements.memory_type_bits != 0);

        const memory_type_index = try findDeviceLocalMemoryType(
            memory_properties,
            requirements.memory_type_bits,
        );
        const memory = try vk_device.allocateMemory(logical_device, &.{
            .allocation_size = requirements.size,
            .memory_type_index = memory_type_index,
        }, null);
        errdefer vk_device.freeMemory(logical_device, memory, null);
        assert(memory != .null);

        try vk_device.bindImageMemory(logical_device, image, memory, 0);

        const view = try vk_device.createImageView(logical_device, &.{
            .image = image,
            .view_type = .@"2d",
            .format = format,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = .{
                .aspect_mask = .{ .depth = true },
                .base_mip_level = 0,
                .level_count = 1,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        }, null);
        errdefer vk_device.destroyImageView(logical_device, view, null);
        assert(view != .null);

        return .{
            .image = image,
            .memory = memory,
            .view = view,
            .extent = extent,
            .memory_type_index = memory_type_index,
        };
    }

    fn deinit(
        self: *DepthBuffer,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.view != .null);
        assert(self.image != .null);
        assert(self.memory != .null);

        vk_device.destroyImageView(logical_device, self.view, null);
        vk_device.destroyImage(logical_device, self.image, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.view == .null);
        assert(self.image == .null);
        assert(self.memory == .null);
    }

    fn logSummary(self: *const DepthBuffer) void {
        assert(self.image != .null);
        assert(self.extent.width > 0);
        assert(self.extent.height > 0);

        const size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, self.extent.width) * self.extent.height * bytes_per_pixel;
        const size_kib = @divCeil(size_bytes, 1024);
        std.log.info(
            "Depth buffer: {d}x{d} ({t}, {d} KiB, memory_type={d})",
            .{ self.extent.width, self.extent.height, format, size_kib, self.memory_type_index },
        );
    }
};

// TODO: Consolidate `Texture2D`, `DepthBuffer`, and `GpuTexture` over a shared `GPUImage`
// primitive in `src/vulkan/resources.zig` during Phase 7A compression.
const Texture2D = struct {
    image: vk.Image = .null,
    memory: vk.DeviceMemory = .null,
    view: vk.ImageView = .null,
    width: u32 = 0,
    height: u32 = 0,
    mip_levels: u32 = 0,
    format: vk.Format = .undefined,
    memory_type_index: u32 = 0,

    const bytes_per_pixel: u32 = 4;
    const dimension_max: u32 = 16_384;

    const CreateError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateImageError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindImageMemoryError ||
        vk.DeviceWrapper.CreateImageViewError;

    const UploadError =
        error{TextureTooLarge} ||
        CreateError ||
        HostBuffer.InitError ||
        vk.DeviceWrapper.CreateCommandPoolError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.CreateFenceError ||
        vk.DeviceWrapper.BeginCommandBufferError ||
        vk.DeviceWrapper.EndCommandBufferError ||
        vk.DeviceWrapper.QueueSubmit2Error ||
        vk.DeviceWrapper.WaitForFencesError;

    const LoadPNGReaderError =
        error{InvalidTextureDimensions} ||
        fr.png.PNGError ||
        UploadError;

    const LoadPNGError =
        std.Io.File.OpenError ||
        LoadPNGReaderError;

    fn calculateMipLevels(width: u32, height: u32) u32 {
        assert(width > 0);
        assert(height > 0);
        return std.math.log2_int(u32, @max(width, height)) + 1;
    }

    fn create(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        mip_levels: u32,
        format: vk.Format,
    ) CreateError!Texture2D {
        assert(width > 0);
        assert(height > 0);
        assert(width <= dimension_max);
        assert(height <= dimension_max);
        assert(mip_levels >= 1);
        assert(mip_levels <= calculateMipLevels(width, height));
        assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);

        const image = try vk_device.createImage(logical_device, &.{
            .image_type = .@"2d",
            .format = format,
            .extent = .{ .width = width, .height = height, .depth = 1 },
            .mip_levels = mip_levels,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{
                .transfer_src = mip_levels > 1,
                .transfer_dst = true,
                .sampled = true,
            },
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vk_device.destroyImage(logical_device, image, null);
        assert(image != .null);

        const requirements = vk_device.getImageMemoryRequirements(logical_device, image);
        const min_bytes = @as(vk.DeviceSize, width) * height * bytes_per_pixel;
        assert(requirements.size >= min_bytes);
        assert(requirements.memory_type_bits != 0);

        const memory_type_index = try findDeviceLocalMemoryType(
            memory_properties,
            requirements.memory_type_bits,
        );
        const memory = try vk_device.allocateMemory(logical_device, &.{
            .allocation_size = requirements.size,
            .memory_type_index = memory_type_index,
        }, null);
        errdefer vk_device.freeMemory(logical_device, memory, null);
        assert(memory != .null);

        try vk_device.bindImageMemory(logical_device, image, memory, 0);

        const view = try vk_device.createImageView(logical_device, &.{
            .image = image,
            .view_type = .@"2d",
            .format = format,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .base_mip_level = 0,
                .level_count = mip_levels,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        }, null);
        errdefer vk_device.destroyImageView(logical_device, view, null);
        assert(view != .null);

        return .{
            .image = image,
            .memory = memory,
            .view = view,
            .width = width,
            .height = height,
            .mip_levels = mip_levels,
            .format = format,
            .memory_type_index = memory_type_index,
        };
    }

    fn makeMipBarrier(
        image: vk.Image,
        mip_level: u32,
        transition: fr.vulkan.resources.ColorBarrierTransition,
    ) vk.ImageMemoryBarrier2 {
        var barrier = makeColorImageBarrier(image, transition);
        barrier.subresource_range.base_mip_level = mip_level;
        barrier.subresource_range.level_count = 1;
        return barrier;
    }

    /// Uploads tightly packed straight-RGBA pixels into a device-local 2D texture in `format`
    /// (`.r8g8b8a8_srgb` for color maps, `.r8g8b8a8_unorm` for linear material data) and generates
    /// the full mipmap chain via `vkCmdBlitImage` in the same command buffer.
    fn uploadFromRGBA(
        device: *const Device,
        width: u32,
        height: u32,
        format: vk.Format,
        rgba_bytes: []const u8,
        label: []const u8,
    ) UploadError!Texture2D {
        assert(width > 0);
        assert(height > 0);
        assert(width <= dimension_max);
        assert(height <= dimension_max);
        assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);
        assert(label.len > 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        const mip_levels = calculateMipLevels(width, height);
        if (mip_levels > 1) {
            const format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
                device.selected_device.handle,
                format,
            );
            assert(format_properties.optimal_tiling_features.sampled_image_filter_linear);
            assert(format_properties.optimal_tiling_features.blit_src);
            assert(format_properties.optimal_tiling_features.blit_dst);
        }

        const size_bytes: vk.DeviceSize = @as(vk.DeviceSize, width) * height * bytes_per_pixel;
        const byte_count = std.math.cast(u32, size_bytes) orelse return error.TextureTooLarge;
        assert(rgba_bytes.len == byte_count);

        var texture = try Texture2D.create(
            vk_device,
            logical_device,
            device.memory_properties,
            width,
            height,
            mip_levels,
            format,
        );
        errdefer texture.deinit(vk_device, logical_device);

        var staging_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            device.memory_properties,
            size_bytes,
            .{ .transfer_src = true },
            .prefer_host_local,
        );
        defer staging_buffer.deinit(vk_device, logical_device);

        @memcpy(staging_buffer.mappedSlice(u8, byte_count), rgba_bytes);

        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{ .transient = true },
            .queue_family_index = device.selected_device.graphics_queue_family,
        }, null);
        defer vk_device.destroyCommandPool(logical_device, command_pool, null);

        var command_buffers: [1]vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);
        const command_buffer = command_buffers[0];

        const upload_fence = try vk_device.createFence(logical_device, &.{ .flags = .{} }, null);
        defer vk_device.destroyFence(logical_device, upload_fence, null);

        try vk_device.beginCommandBuffer(command_buffer, &.{
            .flags = .{ .one_time_submit = true },
        });

        const mip0_to_transfer = [_]vk.ImageMemoryBarrier2{makeMipBarrier(
            texture.image,
            0,
            .{
                .source_stage_mask = .{},
                .source_access_mask = .{},
                .target_stage_mask = .{ .copy = true },
                .target_access_mask = .{ .transfer_write = true },
                .old_layout = .undefined,
                .new_layout = .transfer_dst_optimal,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = mip0_to_transfer.len,
            .p_image_memory_barriers = &mip0_to_transfer,
        });

        const copy_region = vk.BufferImageCopy{
            .buffer_offset = 0,
            .buffer_row_length = 0,
            .buffer_image_height = 0,
            .image_subresource = .{
                .aspect_mask = .{ .color = true },
                .mip_level = 0,
                .base_array_layer = 0,
                .layer_count = 1,
            },
            .image_offset = .{ .x = 0, .y = 0, .z = 0 },
            .image_extent = .{ .width = width, .height = height, .depth = 1 },
        };
        vk_device.cmdCopyBufferToImage(
            command_buffer,
            staging_buffer.handle,
            texture.image,
            .transfer_dst_optimal,
            &.{copy_region},
        );

        var mip_width: u32 = width;
        var mip_height: u32 = height;
        var mip_level: u32 = 1;
        while (mip_level < mip_levels) : (mip_level += 1) {
            const next_width: u32 = @max(1, mip_width >> 1);
            const next_height: u32 = @max(1, mip_height >> 1);
            const previous_write_stage: vk.PipelineStageFlags2 = if (mip_level == 1)
                .{ .copy = true }
            else
                .{ .blit = true };

            const pre_blit_barriers = [_]vk.ImageMemoryBarrier2{
                makeMipBarrier(texture.image, mip_level - 1, .{
                    .source_stage_mask = previous_write_stage,
                    .source_access_mask = .{ .transfer_write = true },
                    .target_stage_mask = .{ .blit = true },
                    .target_access_mask = .{ .transfer_read = true },
                    .old_layout = .transfer_dst_optimal,
                    .new_layout = .transfer_src_optimal,
                }),
                makeMipBarrier(texture.image, mip_level, .{
                    .source_stage_mask = .{},
                    .source_access_mask = .{},
                    .target_stage_mask = .{ .blit = true },
                    .target_access_mask = .{ .transfer_write = true },
                    .old_layout = .undefined,
                    .new_layout = .transfer_dst_optimal,
                }),
            };
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = pre_blit_barriers.len,
                .p_image_memory_barriers = &pre_blit_barriers,
            });

            const blit_region = vk.ImageBlit{
                .src_subresource = .{
                    .aspect_mask = .{ .color = true },
                    .mip_level = mip_level - 1,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
                .src_offsets = .{
                    .{ .x = 0, .y = 0, .z = 0 },
                    .{ .x = @intCast(mip_width), .y = @intCast(mip_height), .z = 1 },
                },
                .dst_subresource = .{
                    .aspect_mask = .{ .color = true },
                    .mip_level = mip_level,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
                .dst_offsets = .{
                    .{ .x = 0, .y = 0, .z = 0 },
                    .{ .x = @intCast(next_width), .y = @intCast(next_height), .z = 1 },
                },
            };
            vk_device.cmdBlitImage(
                command_buffer,
                texture.image,
                .transfer_src_optimal,
                texture.image,
                .transfer_dst_optimal,
                &.{blit_region},
                .linear,
            );

            const previous_to_shader = [_]vk.ImageMemoryBarrier2{makeMipBarrier(
                texture.image,
                mip_level - 1,
                .{
                    .source_stage_mask = .{ .blit = true },
                    .source_access_mask = .{ .transfer_read = true },
                    .target_stage_mask = .{ .fragment_shader = true },
                    .target_access_mask = .{ .shader_sampled_read = true },
                    .old_layout = .transfer_src_optimal,
                    .new_layout = .shader_read_only_optimal,
                },
            )};
            vk_device.cmdPipelineBarrier2(command_buffer, &.{
                .image_memory_barrier_count = previous_to_shader.len,
                .p_image_memory_barriers = &previous_to_shader,
            });

            mip_width = next_width;
            mip_height = next_height;
        }
        assert(mip_width == 1);
        assert(mip_height == 1);

        const last_write_stage: vk.PipelineStageFlags2 = if (mip_levels == 1)
            .{ .copy = true }
        else
            .{ .blit = true };
        const final_to_shader = [_]vk.ImageMemoryBarrier2{makeMipBarrier(
            texture.image,
            mip_levels - 1,
            .{
                .source_stage_mask = last_write_stage,
                .source_access_mask = .{ .transfer_write = true },
                .target_stage_mask = .{ .fragment_shader = true },
                .target_access_mask = .{ .shader_sampled_read = true },
                .old_layout = .transfer_dst_optimal,
                .new_layout = .shader_read_only_optimal,
            },
        )};
        vk_device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = final_to_shader.len,
            .p_image_memory_barriers = &final_to_shader,
        });

        try vk_device.endCommandBuffer(command_buffer);

        const command_buffer_infos = [_]vk.CommandBufferSubmitInfo{.{
            .command_buffer = command_buffer,
            .device_mask = 0,
        }};
        const submit_info = vk.SubmitInfo2{
            .command_buffer_info_count = command_buffer_infos.len,
            .p_command_buffer_infos = &command_buffer_infos,
        };
        try vk_device.queueSubmit2(device.graphics_queue, &.{submit_info}, upload_fence);

        const wait_result = try vk_device.waitForFences(
            logical_device,
            &.{upload_fence},
            .true,
            std.math.maxInt(u64),
        );
        assert(wait_result == .success);

        texture.logSummary(label);
        return texture;
    }

    /// Decodes a PNG stream straight to RGBA (no premultiply or BGRA swizzle) and uploads it to
    /// GPU memory, releasing temporary CPU pixel storage before returning.
    fn uploadFromPNGReader(
        reader: *std.Io.Reader,
        gpa: std.mem.Allocator,
        arena: std.mem.Allocator,
        device: *const Device,
        label: []const u8,
        format: vk.Format,
    ) LoadPNGReaderError!Texture2D {
        assert(label.len > 0);
        assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);

        var diagnostic: ?[]const u8 = null;
        const image = fr.png.parse(
            reader,
            arena,
            gpa,
            &diagnostic,
            .{ .flip_vertical_on_load = false, .requested_channels = 4 },
        ) catch |err| {
            if (diagnostic) |message| {
                std.log.err("Failed to decode PNG {s}: {s}", .{ label, message });
            }
            return err;
        };
        defer gpa.free(image.data);

        assert(image.channels == 4);
        if (image.width == 0 or image.height == 0 or
            image.width > dimension_max or image.height > dimension_max)
        {
            return error.InvalidTextureDimensions;
        }

        return uploadFromRGBA(device, image.width, image.height, format, image.data, label);
    }

    /// Decodes a PNG file straight to RGBA (no premultiply or BGRA swizzle) and uploads it to
    /// GPU memory, releasing temporary CPU pixel storage before returning.
    fn uploadFromPNGFile(
        io: std.Io,
        gpa: std.mem.Allocator,
        arena: std.mem.Allocator,
        device: *const Device,
        file_path: []const u8,
        format: vk.Format,
    ) LoadPNGError!Texture2D {
        assert(file_path.len > 0);
        assert(format == .r8g8b8a8_srgb or format == .r8g8b8a8_unorm);

        const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
        defer file.close(io);

        var diagnostic: ?[]const u8 = null;
        const image = fr.png.fromFile(
            file,
            io,
            arena,
            gpa,
            &diagnostic,
            .{ .flip_vertical_on_load = false, .requested_channels = 4 },
        ) catch |err| {
            if (diagnostic) |message| {
                std.log.err("Failed to decode PNG {s}: {s}", .{ file_path, message });
            }
            return err;
        };
        defer gpa.free(image.data);

        assert(image.channels == 4);
        if (image.width == 0 or image.height == 0 or
            image.width > dimension_max or image.height > dimension_max)
        {
            return error.InvalidTextureDimensions;
        }

        return uploadFromRGBA(device, image.width, image.height, format, image.data, file_path);
    }

    fn deinit(
        self: *Texture2D,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.view != .null);
        assert(self.image != .null);
        assert(self.memory != .null);

        vk_device.destroyImageView(logical_device, self.view, null);
        vk_device.destroyImage(logical_device, self.image, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.view == .null);
        assert(self.image == .null);
        assert(self.memory == .null);
    }

    fn logSummary(self: *const Texture2D, label: []const u8) void {
        assert(self.image != .null);
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.mip_levels > 0);

        const size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, self.width) * self.height * bytes_per_pixel;
        const size_kib = @divCeil(size_bytes, 1024);
        std.log.info(
            "Texture {s}: {d}x{d} ({t}, mips={d}, base={d} KiB, memory_type={d})",
            .{
                label,
                self.width,
                self.height,
                self.format,
                self.mip_levels,
                size_kib,
                self.memory_type_index,
            },
        );
    }
};

const MaterialSampler = struct {
    handle: vk.Sampler = .null,

    const preferred_anisotropy_max: f32 = 8.0;
    const InitError = vk.DeviceWrapper.CreateSamplerError;

    /// Creates a trilinear repeat-wrapping 3D material sampler with up to 8x anisotropy when
    /// enabled on the device.
    fn init(device: *const Device) InitError!MaterialSampler {
        const use_anisotropy = device.selected_device.supports_sampler_anisotropy;
        const device_limit = device.selected_device.properties.limits.max_sampler_anisotropy;
        const max_anisotropy: f32 = if (use_anisotropy)
            @min(preferred_anisotropy_max, device_limit)
        else
            1.0;
        assert(std.math.isFinite(max_anisotropy));
        assert(max_anisotropy >= 1.0);

        const handle = try device.vk_device.createSampler(device.logical_device, &.{
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_mode = .linear,
            .address_mode_u = .repeat,
            .address_mode_v = .repeat,
            .address_mode_w = .repeat,
            .mip_lod_bias = 0.0,
            .anisotropy_enable = if (use_anisotropy) .true else .false,
            .max_anisotropy = max_anisotropy,
            .compare_enable = .false,
            .compare_op = .always,
            .min_lod = 0.0,
            .max_lod = vk.LOD_CLAMP_NONE,
            .border_color = .int_opaque_black,
            .unnormalized_coordinates = .false,
        }, null);
        assert(handle != .null);
        std.log.info(
            "Material sampler: trilinear repeat, anisotropy={} ({d:.1}x)",
            .{ use_anisotropy, max_anisotropy },
        );
        return .{ .handle = handle };
    }

    fn deinit(
        self: *MaterialSampler,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.handle != .null);
        vk_device.destroySampler(logical_device, self.handle, null);
        self.* = .{};
        assert(self.handle == .null);
    }
};

const SceneTextures = struct {
    white_srgb: Texture2D = .{},
    white_unorm: Texture2D = .{},
    flat_normal_unorm: Texture2D = .{},
    paving_srgb: Texture2D = .{},
    cobblestone_srgb: Texture2D = .{},
    sampler: MaterialSampler = .{},

    const InitError = Texture2D.LoadPNGError || MaterialSampler.InitError;

    fn init(
        io: std.Io,
        gpa: std.mem.Allocator,
        device: *const Device,
    ) InitError!SceneTextures {
        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        const white_rgba = [_]u8{ 255, 255, 255, 255 };
        const flat_normal_rgba = [_]u8{ 128, 128, 255, 255 };

        var white_srgb = try Texture2D.uploadFromRGBA(
            device,
            1,
            1,
            .r8g8b8a8_srgb,
            &white_rgba,
            "builtin:white_1x1_srgb",
        );
        errdefer white_srgb.deinit(vk_device, logical_device);

        var white_unorm = try Texture2D.uploadFromRGBA(
            device,
            1,
            1,
            .r8g8b8a8_unorm,
            &white_rgba,
            "builtin:white_1x1_unorm",
        );
        errdefer white_unorm.deinit(vk_device, logical_device);

        var flat_normal_unorm = try Texture2D.uploadFromRGBA(
            device,
            1,
            1,
            .r8g8b8a8_unorm,
            &flat_normal_rgba,
            "builtin:flat_normal_1x1_unorm",
        );
        errdefer flat_normal_unorm.deinit(vk_device, logical_device);

        // Scratch arena lives only for startup PNG decoding; steady-state frames never allocate.
        var png_scratch_arena = std.heap.ArenaAllocator.init(gpa);
        defer png_scratch_arena.deinit();

        var paving_srgb = try Texture2D.uploadFromPNGFile(
            io,
            gpa,
            png_scratch_arena.allocator(),
            device,
            "assets/textures/paving2.png",
            .r8g8b8a8_srgb,
        );
        errdefer paving_srgb.deinit(vk_device, logical_device);

        _ = png_scratch_arena.reset(.retain_capacity);

        var cobblestone_srgb = try Texture2D.uploadFromPNGFile(
            io,
            gpa,
            png_scratch_arena.allocator(),
            device,
            "assets/textures/cobblestone.png",
            .r8g8b8a8_srgb,
        );
        errdefer cobblestone_srgb.deinit(vk_device, logical_device);

        const sampler = try MaterialSampler.init(device);

        assert(white_srgb.view != .null);
        assert(white_unorm.view != .null);
        assert(flat_normal_unorm.view != .null);
        assert(paving_srgb.view != .null);
        assert(cobblestone_srgb.view != .null);
        assert(sampler.handle != .null);
        return .{
            .white_srgb = white_srgb,
            .white_unorm = white_unorm,
            .flat_normal_unorm = flat_normal_unorm,
            .paving_srgb = paving_srgb,
            .cobblestone_srgb = cobblestone_srgb,
            .sampler = sampler,
        };
    }

    fn deinit(
        self: *SceneTextures,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.sampler.handle != .null);
        assert(self.white_srgb.view != .null);

        self.sampler.deinit(vk_device, logical_device);
        self.cobblestone_srgb.deinit(vk_device, logical_device);
        self.paving_srgb.deinit(vk_device, logical_device);
        self.flat_normal_unorm.deinit(vk_device, logical_device);
        self.white_unorm.deinit(vk_device, logical_device);
        self.white_srgb.deinit(vk_device, logical_device);
        self.* = .{};

        assert(self.sampler.handle == .null);
        assert(self.white_srgb.view == .null);
    }
};

// TODO: Move `DeviceBuffer` and staged buffer upload into `src/vulkan/resources.zig` during
// post-6D compression once 3D model and texture upload helpers settle.
const DeviceBuffer = struct {
    handle: vk.Buffer = .null,
    memory: vk.DeviceMemory = .null,
    size_bytes: vk.DeviceSize = 0,
    memory_type_index: u32 = 0,

    const InitError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError;

    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        size_bytes: vk.DeviceSize,
        usage: vk.BufferUsageFlags,
    ) InitError!DeviceBuffer {
        assert(size_bytes > 0);
        assert(usage.toInt() != 0);

        const handle = try vk_device.createBuffer(logical_device, &.{
            .size = size_bytes,
            .usage = usage,
            .sharing_mode = .exclusive,
        }, null);
        errdefer vk_device.destroyBuffer(logical_device, handle, null);
        assert(handle != .null);

        const requirements = vk_device.getBufferMemoryRequirements(logical_device, handle);
        assert(requirements.size >= size_bytes);
        assert(requirements.memory_type_bits != 0);

        const memory_type_index = try findDeviceLocalMemoryType(
            memory_properties,
            requirements.memory_type_bits,
        );
        const memory = try vk_device.allocateMemory(logical_device, &.{
            .allocation_size = requirements.size,
            .memory_type_index = memory_type_index,
        }, null);
        errdefer vk_device.freeMemory(logical_device, memory, null);
        assert(memory != .null);

        try vk_device.bindBufferMemory(logical_device, handle, memory, 0);

        return .{
            .handle = handle,
            .memory = memory,
            .size_bytes = size_bytes,
            .memory_type_index = memory_type_index,
        };
    }

    fn deinit(
        self: *DeviceBuffer,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.memory != .null);

        vk_device.destroyBuffer(logical_device, self.handle, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.memory == .null);
    }

    fn recordCopyFrom(
        self: *const DeviceBuffer,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
        staging_buffer: *const HostBuffer,
        source_offset_bytes: vk.DeviceSize,
    ) void {
        assert(self.handle != .null);
        assert(self.size_bytes > 0);
        assert(staging_buffer.handle != .null);
        assert(source_offset_bytes <= staging_buffer.size_bytes);
        assert(self.size_bytes <= staging_buffer.size_bytes - source_offset_bytes);

        const regions = [_]vk.BufferCopy{.{
            .src_offset = source_offset_bytes,
            .dst_offset = 0,
            .size = self.size_bytes,
        }};
        vk_device.cmdCopyBuffer(command_buffer, staging_buffer.handle, self.handle, &regions);
    }
};

const MeshRange = struct {
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
};

const MeshBuilder = struct {
    vertices: []Vertex3D = &.{},
    indices: []u32 = &.{},
    vertex_count: u32 = 0,
    index_count: u32 = 0,

    const vertex_count_max: u32 = 65_536;
    const index_count_max: u32 = 262_144;

    const AppendError = error{
        MeshBufferCapacityExceeded,
        VertexOffsetOverflow,
        IndexOutOfBounds,
    };

    fn init(gpa: std.mem.Allocator) std.mem.Allocator.Error!MeshBuilder {
        const vertices = try gpa.alloc(Vertex3D, @as(usize, vertex_count_max));
        errdefer gpa.free(vertices);

        const indices = try gpa.alloc(u32, @as(usize, index_count_max));
        return .{
            .vertices = vertices,
            .indices = indices,
        };
    }

    fn deinit(self: *MeshBuilder, gpa: std.mem.Allocator) void {
        assert(self.vertices.len == vertex_count_max);
        assert(self.indices.len == index_count_max);
        gpa.free(self.indices);
        gpa.free(self.vertices);
        self.* = .{};
    }

    fn appendMesh(
        self: *MeshBuilder,
        mesh_vertices: []const Vertex3D,
        mesh_indices: []const u32,
    ) AppendError!MeshRange {
        assert(self.vertices.len == vertex_count_max);
        assert(self.indices.len == index_count_max);
        assert(mesh_vertices.len > 0);
        assert(mesh_indices.len > 0);
        assert(mesh_indices.len % 3 == 0);
        assert(self.vertex_count <= vertex_count_max);
        assert(self.index_count <= index_count_max);

        const append_vertex_count = std.math.cast(u32, mesh_vertices.len) orelse
            return error.MeshBufferCapacityExceeded;
        if (append_vertex_count > vertex_count_max - self.vertex_count) {
            return error.MeshBufferCapacityExceeded;
        }
        const append_index_count = std.math.cast(u32, mesh_indices.len) orelse
            return error.MeshBufferCapacityExceeded;
        if (append_index_count > index_count_max - self.index_count) {
            return error.MeshBufferCapacityExceeded;
        }
        const vertex_offset = std.math.cast(i32, self.vertex_count) orelse
            return error.VertexOffsetOverflow;

        for (mesh_vertices) |vertex| {
            for (vertex.position) |component| assert(std.math.isFinite(component));
            for (vertex.normal) |component| assert(std.math.isFinite(component));
            for (vertex.uv) |component| assert(std.math.isFinite(component));
            for (vertex.tangent) |component| assert(std.math.isFinite(component));
        }
        for (mesh_indices) |index| {
            if (index >= append_vertex_count) return error.IndexOutOfBounds;
        }

        const first_index = self.index_count;
        const vertex_start: usize = @intCast(self.vertex_count);
        const index_start: usize = @intCast(self.index_count);
        @memcpy(self.vertices[vertex_start..][0..mesh_vertices.len], mesh_vertices);
        @memcpy(self.indices[index_start..][0..mesh_indices.len], mesh_indices);

        self.vertex_count += append_vertex_count;
        self.index_count += append_index_count;

        return .{
            .first_index = first_index,
            .index_count = append_index_count,
            .vertex_offset = vertex_offset,
        };
    }

    fn vertexSlice(self: *const MeshBuilder) []const Vertex3D {
        assert(self.vertex_count <= vertex_count_max);
        return self.vertices[0..@as(usize, self.vertex_count)];
    }

    fn indexSlice(self: *const MeshBuilder) []const u32 {
        assert(self.index_count <= index_count_max);
        return self.indices[0..@as(usize, self.index_count)];
    }
};

const GLBPrimitiveDraw = struct {
    mesh: MeshRange,
    base_color_factor: [4]f32,
    roughness_factor: f32,
    metallic_factor: f32,
    normal_scale: f32,
    base_color_texture_index: ?u32,
    orm_texture_index: ?u32,
    normal_texture_index: ?u32,
};

const GLBModel = struct {
    primitives: [primitive_count_max]GLBPrimitiveDraw = undefined,
    textures: [texture_count_max]Texture2D = undefined,
    primitive_count: u32 = 0,
    texture_count: u32 = 0,

    const primitive_count_max: u32 = 32;
    const texture_count_max: u32 = 16;

    const TextureKey = struct {
        image_index: u32,
        format: vk.Format,
    };

    const LoadError =
        error{
            EmptyGLBModel,
            DegenerateGLBModel,
            GLBPrimitiveLimitExceeded,
            GLBTextureLimitExceeded,
            UnsupportedGLBImageFormat,
            NonFiniteGLBVertex,
            GLBNormalMapMissingTangents,
        } ||
        std.Io.File.OpenError ||
        fr.glb.Error ||
        MeshBuilder.AppendError ||
        Texture2D.LoadPNGReaderError;

    /// Loads a self-contained `.glb` file, bakes scene node transforms centered and normalized to
    /// unit maximum extent into `mesh_builder`, and uploads referenced base-color (sRGB) and
    /// metallic-roughness (UNORM) embedded PNGs directly via `Document.imageReader`.
    fn loadFromFile(
        io: std.Io,
        gpa: std.mem.Allocator,
        glb_arena: *std.heap.ArenaAllocator,
        png_arena: *std.heap.ArenaAllocator,
        device: *const Device,
        mesh_builder: *MeshBuilder,
        file_path: []const u8,
    ) LoadError!GLBModel {
        assert(file_path.len > 0);

        const file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
        defer file.close(io);

        _ = glb_arena.reset(.retain_capacity);
        const scratch = glb_arena.allocator();

        var diagnostic: ?[]const u8 = null;
        errdefer if (diagnostic) |message| {
            std.log.err("Failed to load GLB {s}: {s}", .{ file_path, message });
        };
        const document = try fr.glb.fromFile(
            file,
            io,
            scratch,
            &diagnostic,
            .default,
        );

        const bounds = (try document.sceneAABB(null, &diagnostic)) orelse {
            return error.EmptyGLBModel;
        };
        const center = [3]f32{
            (bounds.min[0] + bounds.max[0]) * 0.5,
            (bounds.min[1] + bounds.max[1]) * 0.5,
            (bounds.min[2] + bounds.max[2]) * 0.5,
        };
        const extent_x = bounds.max[0] - bounds.min[0];
        const extent_y = bounds.max[1] - bounds.min[1];
        const extent_z = bounds.max[2] - bounds.min[2];
        const extent_max = @max(extent_x, @max(extent_y, extent_z));
        if (!std.math.isFinite(extent_max) or extent_max <= 1e-6) {
            return error.DegenerateGLBModel;
        }
        const normalize_scale = 1.0 / extent_max;
        assert(std.math.isFinite(normalize_scale));

        var model: GLBModel = .{};
        errdefer model.deinit(device.vk_device, device.logical_device);

        const warned_materials = try scratch.alloc(bool, document.materials.len);
        @memset(warned_materials, false);

        var texture_keys: [texture_count_max]TextureKey = undefined;
        var total_vertices: u32 = 0;
        var total_indices: u32 = 0;

        var walker = document.sceneWalker(null);
        while (try walker.next(&diagnostic)) |visited| {
            const node = document.nodes[@as(usize, visited.node_index)];
            const mesh_index = node.mesh orelse continue;
            const mesh = document.meshes[@as(usize, mesh_index)];

            for (mesh.primitives) |primitive| {
                if (primitive.mode != .triangles) {
                    std.log.warn(
                        "Skipping non-triangle primitive ({t}) in {s}",
                        .{ primitive.mode, file_path },
                    );
                    continue;
                }
                if (model.primitive_count >= primitive_count_max) {
                    return error.GLBPrimitiveLimitExceeded;
                }

                const attributes = primitive.attributes;
                // Normal maps are baked against the exporter's MikkTSpace tangents; tangents
                // rebuilt here would not match them, so require the exported TANGENT attribute.
                if (attributes.tangent == null and primitiveHasNormalMap(&document, primitive)) {
                    std.log.err(
                        "GLB {s}: primitive uses a normalTexture but has no TANGENT attribute; " ++
                            "re-export with tangents enabled",
                        .{file_path},
                    );
                    return error.GLBNormalMapMissingTangents;
                }
                const vertex_count = document.accessors[@as(usize, attributes.position)].count;
                const vertices = try scratch.alloc(Vertex3D, @as(usize, vertex_count));

                const fast_positions = document.accessorSlice(attributes.position, [3]f32);
                const fast_normals = if (attributes.normal) |normal_index|
                    document.accessorSlice(normal_index, [3]f32)
                else
                    null;
                const fast_texcoords = if (attributes.texcoord_0) |uv_index|
                    document.accessorSlice(uv_index, [2]f32)
                else
                    null;
                const fast_tangents = if (attributes.tangent) |tangent_index|
                    document.accessorSlice(tangent_index, [4]f32)
                else
                    null;

                for (0..vertex_count) |vertex_index_usize| {
                    const vertex_index: u32 = @intCast(vertex_index_usize);
                    const local_position = if (fast_positions) |slice|
                        slice[vertex_index_usize]
                    else
                        try document.readElement(
                            attributes.position,
                            [3]f32,
                            vertex_index,
                            &diagnostic,
                        );
                    const world_position = transformPointMatrix4(
                        visited.world_matrix,
                        local_position,
                    );
                    const normalized_position = [3]f32{
                        (world_position[0] - center[0]) * normalize_scale,
                        (world_position[1] - center[1]) * normalize_scale,
                        (world_position[2] - center[2]) * normalize_scale,
                    };
                    for (normalized_position) |component| {
                        if (!std.math.isFinite(component)) return error.NonFiniteGLBVertex;
                    }

                    const world_normal = if (fast_normals) |slice|
                        fr.glb.transformNormal(visited.world_matrix, slice[vertex_index_usize])
                    else if (attributes.normal) |normal_index| blk: {
                        const local_normal = try document.readElement(
                            normal_index,
                            [3]f32,
                            vertex_index,
                            &diagnostic,
                        );
                        break :blk fr.glb.transformNormal(visited.world_matrix, local_normal);
                    } else [3]f32{ 0.0, 0.0, 0.0 };

                    const texcoord = if (fast_texcoords) |slice|
                        slice[vertex_index_usize]
                    else if (attributes.texcoord_0) |uv_index|
                        try document.readElement(uv_index, [2]f32, vertex_index, &diagnostic)
                    else
                        [2]f32{ 0.0, 0.0 };

                    const world_tangent = if (fast_tangents) |slice|
                        transformTangentMatrix4(
                            visited.world_matrix,
                            world_normal,
                            slice[vertex_index_usize],
                            visited.is_mirrored,
                        )
                    else if (attributes.tangent) |tangent_index| blk: {
                        const local_tangent = try document.readElement(
                            tangent_index,
                            [4]f32,
                            vertex_index,
                            &diagnostic,
                        );
                        break :blk transformTangentMatrix4(
                            visited.world_matrix,
                            world_normal,
                            local_tangent,
                            visited.is_mirrored,
                        );
                    } else [4]f32{ 0.0, 0.0, 0.0, 1.0 }; // No normal map: the shader skips it.

                    vertices[vertex_index_usize] = .{
                        .position = normalized_position,
                        .normal = world_normal,
                        .uv = texcoord,
                        .tangent = world_tangent,
                    };
                }

                const indices = if (primitive.indices) |indices_accessor_index| blk: {
                    const index_count =
                        document.accessors[@as(usize, indices_accessor_index)].count;
                    const buffer = try scratch.alloc(u32, @as(usize, index_count));
                    var index_writer = std.Io.Writer.fixed(std.mem.sliceAsBytes(buffer));
                    try document.writeIndicesU32(
                        indices_accessor_index,
                        vertex_count,
                        &index_writer,
                        &diagnostic,
                    );
                    assert(index_writer.buffered().len == buffer.len * @sizeOf(u32));
                    break :blk buffer;
                } else blk: {
                    const buffer = try scratch.alloc(u32, @as(usize, vertex_count));
                    for (buffer, 0..) |*slot, index| slot.* = @intCast(index);
                    break :blk buffer;
                };

                if (visited.is_mirrored) {
                    var triangle_start: usize = 0;
                    while (triangle_start + 2 < indices.len) : (triangle_start += 3) {
                        std.mem.swap(
                            u32,
                            &indices[triangle_start + 1],
                            &indices[triangle_start + 2],
                        );
                    }
                }

                if (attributes.normal == null) {
                    synthesizeSmoothNormals(vertices, indices);
                }

                const mesh_range = try mesh_builder.appendMesh(vertices, indices);
                total_vertices += vertex_count;
                total_indices += @intCast(indices.len);

                var base_color_factor = [4]f32{ 1.0, 1.0, 1.0, 1.0 };
                var roughness_factor: f32 = 1.0;
                var metallic_factor: f32 = 1.0;
                var normal_scale: f32 = 0.0;
                var base_color_texture_index: ?u32 = null;
                var orm_texture_index: ?u32 = null;
                var normal_texture_index: ?u32 = null;

                if (primitive.material) |material_index| {
                    const material = document.materials[@as(usize, material_index)];
                    if (!warned_materials[@as(usize, material_index)]) {
                        warnUnsupportedMaterialFeatures(file_path, &document, material);
                        warned_materials[@as(usize, material_index)] = true;
                    }
                    const pbr = material.pbr_metallic_roughness;
                    base_color_factor = pbr.base_color_factor;
                    roughness_factor = pbr.roughness_factor;
                    metallic_factor = pbr.metallic_factor;

                    if (pbr.base_color_texture) |texture_ref| {
                        if (document.textures[@as(usize, texture_ref.index)].source) |image_index| {
                            base_color_texture_index = try model.getOrUploadTexture(
                                &texture_keys,
                                &document,
                                image_index,
                                .r8g8b8a8_srgb,
                                gpa,
                                png_arena,
                                device,
                                file_path,
                            );
                        }
                    }
                    if (pbr.metallic_roughness_texture) |texture_ref| {
                        if (document.textures[@as(usize, texture_ref.index)].source) |image_index| {
                            orm_texture_index = try model.getOrUploadTexture(
                                &texture_keys,
                                &document,
                                image_index,
                                .r8g8b8a8_unorm,
                                gpa,
                                png_arena,
                                device,
                                file_path,
                            );
                        }
                    }
                    if (material.normal_texture) |normal_ref| {
                        if (document.textures[@as(usize, normal_ref.index)].source) |image_index| {
                            normal_texture_index = try model.getOrUploadTexture(
                                &texture_keys,
                                &document,
                                image_index,
                                .r8g8b8a8_unorm,
                                gpa,
                                png_arena,
                                device,
                                file_path,
                            );
                            normal_scale = normal_ref.scale;
                        }
                    }
                }

                model.primitives[@as(usize, model.primitive_count)] = .{
                    .mesh = mesh_range,
                    .base_color_factor = base_color_factor,
                    .roughness_factor = roughness_factor,
                    .metallic_factor = metallic_factor,
                    .normal_scale = normal_scale,
                    .base_color_texture_index = base_color_texture_index,
                    .orm_texture_index = orm_texture_index,
                    .normal_texture_index = normal_texture_index,
                };
                model.primitive_count += 1;
            }
        }

        if (model.primitive_count == 0) return error.EmptyGLBModel;

        std.log.info(
            "Loaded GLB {s}: {d} primitive(s), {d} vertices, {d} indices, {d} texture(s), " ++
                "extent=({d:.3}, {d:.3}, {d:.3})",
            .{
                file_path,
                model.primitive_count,
                total_vertices,
                total_indices,
                model.texture_count,
                extent_x,
                extent_y,
                extent_z,
            },
        );
        return model;
    }

    fn getOrUploadTexture(
        self: *GLBModel,
        texture_keys: *[texture_count_max]TextureKey,
        document: *const fr.glb.Document,
        image_index: u32,
        format: vk.Format,
        gpa: std.mem.Allocator,
        png_arena: *std.heap.ArenaAllocator,
        device: *const Device,
        file_path: []const u8,
    ) LoadError!u32 {
        assert(image_index < document.images.len);
        assert(self.texture_count <= texture_count_max);

        for (0..self.texture_count) |slot_usize| {
            const key = texture_keys[slot_usize];
            if (key.image_index == image_index and key.format == format) {
                return @intCast(slot_usize);
            }
        }
        if (self.texture_count >= texture_count_max) {
            return error.GLBTextureLimitExceeded;
        }
        if (document.images[@as(usize, image_index)].mime_type != .png) {
            return error.UnsupportedGLBImageFormat;
        }

        _ = png_arena.reset(.retain_capacity);
        var label_buffer: [256]u8 = undefined;
        var label_writer = std.Io.Writer.fixed(&label_buffer);
        label_writer.print("{s}#image[{d}]", .{ file_path, image_index }) catch {};
        const label = if (label_writer.buffered().len > 0) label_writer.buffered() else file_path;

        var image_reader = document.imageReader(image_index);
        const texture = try Texture2D.uploadFromPNGReader(
            &image_reader,
            gpa,
            png_arena.allocator(),
            device,
            label,
            format,
        );
        const slot = self.texture_count;
        self.textures[@as(usize, slot)] = texture;
        texture_keys[@as(usize, slot)] = .{ .image_index = image_index, .format = format };
        self.texture_count += 1;
        return slot;
    }

    /// True when `primitive` will bind a glTF normal map, matching the upload rule in
    /// `loadFromFile` (a `normalTexture` whose texture has an image `source`).
    fn primitiveHasNormalMap(document: *const fr.glb.Document, primitive: fr.glb.Primitive) bool {
        const material_index = primitive.material orelse return false;
        assert(material_index < document.materials.len);
        const material = document.materials[@as(usize, material_index)];
        const normal_ref = material.normal_texture orelse return false;
        assert(normal_ref.index < document.textures.len);
        return document.textures[@as(usize, normal_ref.index)].source != null;
    }

    fn warnUnsupportedMaterialFeatures(
        file_path: []const u8,
        document: *const fr.glb.Document,
        material: fr.glb.Material,
    ) void {
        const material_name = material.name orelse "<unnamed>";
        const pbr = material.pbr_metallic_roughness;
        if (pbr.base_color_texture) |texture_ref| {
            warnUnsupportedTextureRef(
                file_path,
                material_name,
                "baseColorTexture",
                document,
                texture_ref,
            );
        }
        if (pbr.metallic_roughness_texture) |texture_ref| {
            warnUnsupportedTextureRef(
                file_path,
                material_name,
                "metallicRoughnessTexture",
                document,
                texture_ref,
            );
        }
        if (material.normal_texture) |normal_ref| {
            warnUnsupportedTextureRef(
                file_path,
                material_name,
                "normalTexture",
                document,
                .{ .index = normal_ref.index, .texcoord = normal_ref.texcoord },
            );
        }
        if (material.occlusion_texture != null) {
            std.log.warn(
                "GLB {s} material '{s}': occlusionTexture is not yet supported and will be ignored",
                .{ file_path, material_name },
            );
        }
        const has_emissive_factor = material.emissive_factor[0] != 0.0 or
            material.emissive_factor[1] != 0.0 or
            material.emissive_factor[2] != 0.0;
        if (material.emissive_texture != null or has_emissive_factor) {
            std.log.warn(
                "GLB {s} material '{s}': emissive map/factor is not yet supported " ++
                    "and will be ignored",
                .{ file_path, material_name },
            );
        }
        if (material.alpha_mode != .@"opaque") {
            std.log.warn(
                "GLB {s} material '{s}': alphaMode {t} is not yet supported (rendered opaque)",
                .{ file_path, material_name, material.alpha_mode },
            );
        }
        if (material.double_sided) {
            std.log.warn(
                "GLB {s} material '{s}': doubleSided is not yet supported (back-face culled)",
                .{ file_path, material_name },
            );
        }
    }

    fn warnUnsupportedTextureRef(
        file_path: []const u8,
        material_name: []const u8,
        slot_name: []const u8,
        document: *const fr.glb.Document,
        texture_ref: fr.glb.TextureRef,
    ) void {
        if (texture_ref.texcoord != 0) {
            std.log.warn(
                "GLB {s} material '{s}' {s}: texCoord {d} is not supported; sampling UV set 0",
                .{ file_path, material_name, slot_name, texture_ref.texcoord },
            );
        }
        const texture = document.textures[@as(usize, texture_ref.index)];
        const sampler_index = texture.sampler orelse return;
        const sampler = document.samplers[@as(usize, sampler_index)];
        const mag_matches = sampler.mag_filter == null or sampler.mag_filter.? == .linear;
        const min_matches = sampler.min_filter == null or
            sampler.min_filter.? == .linear or
            sampler.min_filter.? == .linear_mipmap_linear or
            sampler.min_filter.? == .linear_mipmap_nearest;
        const wrap_matches = sampler.wrap_s == .repeat and sampler.wrap_t == .repeat;
        if (!(mag_matches and min_matches and wrap_matches)) {
            std.log.warn(
                "GLB {s} material '{s}' {s}: sampler (mag={?t}, min={?t}, wrapS={t}, wrapT={t}) " ++
                    "ignored; using shared trilinear/repeat sampler",
                .{
                    file_path,
                    material_name,
                    slot_name,
                    sampler.mag_filter,
                    sampler.min_filter,
                    sampler.wrap_s,
                    sampler.wrap_t,
                },
            );
        }
    }

    fn primitiveSlice(self: *const GLBModel) []const GLBPrimitiveDraw {
        assert(self.primitive_count <= primitive_count_max);
        return self.primitives[0..@as(usize, self.primitive_count)];
    }

    fn deinit(
        self: *GLBModel,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.texture_count <= texture_count_max);

        var texture_index = self.texture_count;
        while (texture_index > 0) {
            texture_index -= 1;
            self.textures[@as(usize, texture_index)].deinit(vk_device, logical_device);
        }
        self.* = .{};
        assert(self.texture_count == 0);
        assert(self.primitive_count == 0);
    }
};

fn transformPointMatrix4(matrix: [16]f32, point: [3]f32) [3]f32 {
    return .{
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    };
}

/// Transforms a glTF tangent direction by the upper 3x3 of `matrix`, Gram-Schmidt orthogonalizes
/// it against `world_normal`, and flips handedness `w` when `is_mirrored` reflects the frame.
/// A tangent that collapses (parallel to the normal or degenerate) becomes zero, so the shader
/// leaves the surface unperturbed instead of applying the normal map in an arbitrary frame.
fn transformTangentMatrix4(
    matrix: [16]f32,
    world_normal: [3]f32,
    local_tangent: [4]f32,
    is_mirrored: bool,
) [4]f32 {
    const raw = [3]f32{
        matrix[0] * local_tangent[0] + matrix[4] * local_tangent[1] + matrix[8] * local_tangent[2],
        matrix[1] * local_tangent[0] + matrix[5] * local_tangent[1] + matrix[9] * local_tangent[2],
        matrix[2] * local_tangent[0] + matrix[6] * local_tangent[1] + matrix[10] * local_tangent[2],
    };
    const dot_normal =
        raw[0] * world_normal[0] + raw[1] * world_normal[1] + raw[2] * world_normal[2];
    const orthogonal = [3]f32{
        raw[0] - world_normal[0] * dot_normal,
        raw[1] - world_normal[1] * dot_normal,
        raw[2] - world_normal[2] * dot_normal,
    };
    const length_sq =
        orthogonal[0] * orthogonal[0] +
        orthogonal[1] * orthogonal[1] +
        orthogonal[2] * orthogonal[2];
    const raw_sign: f32 = if (local_tangent[3] < 0.0) -1.0 else 1.0;
    const handedness: f32 = if (is_mirrored) -raw_sign else raw_sign;
    if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
        return .{ 0.0, 0.0, 0.0, handedness };
    }
    const inverse_length = 1.0 / @sqrt(length_sq);
    return .{
        orthogonal[0] * inverse_length,
        orthogonal[1] * inverse_length,
        orthogonal[2] * inverse_length,
        handedness,
    };
}

fn synthesizeSmoothNormals(vertices: []Vertex3D, indices: []const u32) void {
    assert(indices.len % 3 == 0);

    var triangle_start: usize = 0;
    while (triangle_start + 2 < indices.len) : (triangle_start += 3) {
        const index_a: usize = @intCast(indices[triangle_start]);
        const index_b: usize = @intCast(indices[triangle_start + 1]);
        const index_c: usize = @intCast(indices[triangle_start + 2]);
        const face_normal = fr.glb.computeFlatNormal(
            vertices[index_a].position,
            vertices[index_b].position,
            vertices[index_c].position,
        );
        for ([_]usize{ index_a, index_b, index_c }) |vertex_index| {
            vertices[vertex_index].normal[0] += face_normal[0];
            vertices[vertex_index].normal[1] += face_normal[1];
            vertices[vertex_index].normal[2] += face_normal[2];
        }
    }
    for (vertices) |*vertex| {
        const normal = vertex.normal;
        const length_sq =
            normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
            vertex.normal = .{ 0.0, 1.0, 0.0 };
        } else {
            const inverse_length = 1.0 / @sqrt(length_sq);
            vertex.normal = .{
                normal[0] * inverse_length,
                normal[1] * inverse_length,
                normal[2] * inverse_length,
            };
        }
    }
}

const MeshBuffer = struct {
    vertex_buffer: DeviceBuffer = .{},
    index_buffer: DeviceBuffer = .{},
    vertex_count: u32 = 0,
    index_count: u32 = 0,

    const InitError =
        error{MeshBufferTooLarge} ||
        DeviceBuffer.InitError ||
        HostBuffer.InitError ||
        vk.DeviceWrapper.CreateCommandPoolError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.CreateFenceError ||
        vk.DeviceWrapper.BeginCommandBufferError ||
        vk.DeviceWrapper.EndCommandBufferError ||
        vk.DeviceWrapper.QueueSubmit2Error ||
        vk.DeviceWrapper.WaitForFencesError;

    /// Uploads concatenated static meshes into device-local vertex and index buffers using a
    /// single staging allocation and one-shot transfer submission.
    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        graphics_queue: vk.Queue,
        graphics_queue_family: u32,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        vertices: []const Vertex3D,
        indices: []const u32,
    ) InitError!MeshBuffer {
        assert(vertices.len > 0);
        assert(indices.len > 0);

        const vertex_count = std.math.cast(u32, vertices.len) orelse
            return error.MeshBufferTooLarge;
        const index_count = std.math.cast(u32, indices.len) orelse
            return error.MeshBufferTooLarge;
        const vertex_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, vertex_count) * @sizeOf(Vertex3D);
        const index_size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, index_count) * @sizeOf(u32);
        const staging_size_bytes = vertex_size_bytes + index_size_bytes;
        const staging_byte_count = std.math.cast(u32, staging_size_bytes) orelse
            return error.MeshBufferTooLarge;

        var vertex_buffer = try DeviceBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            vertex_size_bytes,
            .{ .transfer_dst = true, .vertex_buffer = true },
        );
        errdefer vertex_buffer.deinit(vk_device, logical_device);

        var index_buffer = try DeviceBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            index_size_bytes,
            .{ .transfer_dst = true, .index_buffer = true },
        );
        errdefer index_buffer.deinit(vk_device, logical_device);

        var staging_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            staging_size_bytes,
            .{ .transfer_src = true },
            .prefer_host_local,
        );
        defer staging_buffer.deinit(vk_device, logical_device);

        const vertex_bytes = std.mem.sliceAsBytes(vertices);
        const index_bytes = std.mem.sliceAsBytes(indices);
        assert(vertex_bytes.len == vertex_size_bytes);
        assert(index_bytes.len == index_size_bytes);
        assert(vertex_bytes.len % @alignOf(u32) == 0);

        const staging_bytes = staging_buffer.mappedSlice(u8, staging_byte_count);
        @memcpy(staging_bytes[0..vertex_bytes.len], vertex_bytes);
        @memcpy(staging_bytes[vertex_bytes.len..][0..index_bytes.len], index_bytes);

        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{ .transient = true },
            .queue_family_index = graphics_queue_family,
        }, null);
        defer vk_device.destroyCommandPool(logical_device, command_pool, null);

        var command_buffers: [1]vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);
        const command_buffer = command_buffers[0];

        const upload_fence = try vk_device.createFence(logical_device, &.{ .flags = .{} }, null);
        defer vk_device.destroyFence(logical_device, upload_fence, null);

        try vk_device.beginCommandBuffer(command_buffer, &.{
            .flags = .{ .one_time_submit = true },
        });
        vertex_buffer.recordCopyFrom(vk_device, command_buffer, &staging_buffer, 0);
        index_buffer.recordCopyFrom(vk_device, command_buffer, &staging_buffer, vertex_size_bytes);
        try vk_device.endCommandBuffer(command_buffer);

        const command_buffer_infos = [_]vk.CommandBufferSubmitInfo{.{
            .command_buffer = command_buffer,
            .device_mask = 0,
        }};
        const submit_info = vk.SubmitInfo2{
            .command_buffer_info_count = command_buffer_infos.len,
            .p_command_buffer_infos = &command_buffer_infos,
        };
        try vk_device.queueSubmit2(graphics_queue, &.{submit_info}, upload_fence);

        // Waiting on the upload fence makes both device-local copies visible to later frames.
        const wait_result = try vk_device.waitForFences(
            logical_device,
            &.{upload_fence},
            .true,
            std.math.maxInt(u64),
        );
        assert(wait_result == .success);

        return .{
            .vertex_buffer = vertex_buffer,
            .index_buffer = index_buffer,
            .vertex_count = vertex_count,
            .index_count = index_count,
        };
    }

    fn deinit(
        self: *MeshBuffer,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.vertex_buffer.handle != .null);
        assert(self.index_buffer.handle != .null);

        self.index_buffer.deinit(vk_device, logical_device);
        self.vertex_buffer.deinit(vk_device, logical_device);
        self.* = .{};

        assert(self.vertex_buffer.handle == .null);
        assert(self.index_buffer.handle == .null);
    }

    fn logSummary(self: *const MeshBuffer) void {
        assert(self.vertex_buffer.handle != .null);
        assert(self.index_buffer.handle != .null);

        std.log.info(
            "Mesh buffer: {d} vertices ({d} B, memory_type={d}), " ++
                "{d} indices ({d} B, memory_type={d})",
            .{
                self.vertex_count,
                self.vertex_buffer.size_bytes,
                self.vertex_buffer.memory_type_index,
                self.index_count,
                self.index_buffer.size_bytes,
                self.index_buffer.memory_type_index,
            },
        );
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

const MeshPipeline = struct {
    descriptor_set_layout: vk.DescriptorSetLayout = .null,
    layout: vk.PipelineLayout = .null,
    handle: vk.Pipeline = .null,
    color_format: vk.Format = .undefined,

    const InitError =
        vk.DeviceWrapper.CreateShaderModuleError ||
        vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        vk.DeviceWrapper.CreatePipelineLayoutError ||
        vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        color_format: vk.Format,
    ) InitError!MeshPipeline {
        assert(color_format != .undefined);
        assert(mesh_shader_bytes.len % @sizeOf(u32) == 0);

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = mesh_shader_bytes.len,
            .p_code = @ptrCast(&mesh_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0,
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true },
            },
            .{
                .binding = 1,
                .descriptor_type = .uniform_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .vertex = true, .fragment = true },
            },
            .{
                .binding = 2,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 3,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 4,
                .descriptor_type = .sampled_image,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
            .{
                .binding = 5,
                .descriptor_type = .sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .fragment = true },
            },
        };
        const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .flags = .{ .push_descriptor = true },
            .binding_count = descriptor_bindings.len,
            .p_bindings = &descriptor_bindings,
        }, null);
        errdefer vk_device.destroyDescriptorSetLayout(logical_device, descriptor_set_layout, null);
        assert(descriptor_set_layout != .null);

        const set_layouts = [_]vk.DescriptorSetLayout{descriptor_set_layout};
        const push_constant_ranges = [_]vk.PushConstantRange{.{
            .stage_flags = .{ .vertex = true },
            .offset = 0,
            .size = @sizeOf(MeshPushConstants),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const shader_stages = [_]vk.PipelineShaderStageCreateInfo{
            .{
                .stage = .{ .vertex = true },
                .module = shader_module,
                .p_name = "vertexMain",
            },
            .{
                .stage = .{ .fragment = true },
                .module = shader_module,
                .p_name = "fragmentMain",
            },
        };

        // Fixed-function vertex input reads `Vertex3D` from binding 0; instances come from SSBO.
        const vertex_bindings = [_]vk.VertexInputBindingDescription{.{
            .binding = 0,
            .stride = @sizeOf(Vertex3D),
            .input_rate = .vertex,
        }};
        const vertex_attributes = [_]vk.VertexInputAttributeDescription{
            .{
                .location = 0,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(Vertex3D, "position"),
            },
            .{
                .location = 1,
                .binding = 0,
                .format = .r32g32b32_sfloat,
                .offset = @offsetOf(Vertex3D, "normal"),
            },
            .{
                .location = 2,
                .binding = 0,
                .format = .r32g32_sfloat,
                .offset = @offsetOf(Vertex3D, "uv"),
            },
            .{
                .location = 3,
                .binding = 0,
                .format = .r32g32b32a32_sfloat,
                .offset = @offsetOf(Vertex3D, "tangent"),
            },
        };
        const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
            .vertex_binding_description_count = vertex_bindings.len,
            .p_vertex_binding_descriptions = &vertex_bindings,
            .vertex_attribute_description_count = vertex_attributes.len,
            .p_vertex_attribute_descriptions = &vertex_attributes,
        };
        const input_assembly_state = vk.PipelineInputAssemblyStateCreateInfo{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };
        const viewport_state = vk.PipelineViewportStateCreateInfo{
            .viewport_count = 1,
            .scissor_count = 1,
        };
        // Y-up CCW faces remain CCW in Y-down screen space because `perspectiveVulkan` flips Y.
        const rasterization_state = vk.PipelineRasterizationStateCreateInfo{
            .depth_clamp_enable = .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .cull_mode = .{ .back = true },
            .front_face = .counter_clockwise,
            .depth_bias_enable = .false,
            .depth_bias_constant_factor = 0.0,
            .depth_bias_clamp = 0.0,
            .depth_bias_slope_factor = 0.0,
            .line_width = 1.0,
        };
        const multisample_state = vk.PipelineMultisampleStateCreateInfo{
            .rasterization_samples = .{ .@"1" = true },
            .sample_shading_enable = .false,
            .min_sample_shading = 1.0,
            .alpha_to_coverage_enable = .false,
            .alpha_to_one_enable = .false,
        };
        const no_stencil = vk.StencilOpState{
            .fail_op = .keep,
            .pass_op = .keep,
            .depth_fail_op = .keep,
            .compare_op = .always,
            .compare_mask = 0,
            .write_mask = 0,
            .reference = 0,
        };
        const depth_stencil_state = vk.PipelineDepthStencilStateCreateInfo{
            .depth_test_enable = .true,
            .depth_write_enable = .true,
            .depth_compare_op = .less,
            .depth_bounds_test_enable = .false,
            .stencil_test_enable = .false,
            .front = no_stencil,
            .back = no_stencil,
            .min_depth_bounds = 0.0,
            .max_depth_bounds = 1.0,
        };
        const color_blend_attachments = [_]vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const color_blend_state = vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = color_blend_attachments.len,
            .p_attachments = &color_blend_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };
        const dynamic_states = [_]vk.DynamicState{ .viewport, .scissor };
        const dynamic_state = vk.PipelineDynamicStateCreateInfo{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        };
        const color_attachment_formats = [_]vk.Format{color_format};
        const rendering_info = vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
            .depth_attachment_format = DepthBuffer.format,
            .stencil_attachment_format = .undefined,
        };

        const create_infos = [_]vk.GraphicsPipelineCreateInfo{.{
            .p_next = &rendering_info,
            .stage_count = shader_stages.len,
            .p_stages = &shader_stages,
            .p_vertex_input_state = &vertex_input_state,
            .p_input_assembly_state = &input_assembly_state,
            .p_viewport_state = &viewport_state,
            .p_rasterization_state = &rasterization_state,
            .p_multisample_state = &multisample_state,
            .p_depth_stencil_state = &depth_stencil_state,
            .p_color_blend_state = &color_blend_state,
            .p_dynamic_state = &dynamic_state,
            .layout = layout,
            .render_pass = .null,
            .subpass = 0,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        }};
        var pipelines = [_]vk.Pipeline{.null};
        const result = try vk_device.createGraphicsPipelines(
            logical_device,
            .null,
            &create_infos,
            null,
            &pipelines,
        );
        assert(result == .success);
        assert(pipelines[0] != .null);

        return .{
            .descriptor_set_layout = descriptor_set_layout,
            .layout = layout,
            .handle = pipelines[0],
            .color_format = color_format,
        };
    }

    fn deinit(
        self: *MeshPipeline,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.layout != .null);
        assert(self.descriptor_set_layout != .null);

        vk_device.destroyPipeline(logical_device, self.handle, null);
        vk_device.destroyPipelineLayout(logical_device, self.layout, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.descriptor_set_layout, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.layout == .null);
        assert(self.descriptor_set_layout == .null);
    }
};

const FrameSync = struct {
    command_pool: vk.CommandPool,
    command_buffer: vk.CommandBuffer,
    image_available: vk.Semaphore,
    in_flight_fence: vk.Fence,
    instance_buffer: HostBuffer,
    uniform_buffer: HostBuffer,

    const count_max: u32 = 2;

    const InitError =
        HostBuffer.InitError ||
        vk.DeviceWrapper.CreateCommandPoolError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.CreateSemaphoreError ||
        vk.DeviceWrapper.CreateFenceError;

    fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        graphics_queue_family: u32,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        instance_buffer_size_bytes: vk.DeviceSize,
    ) InitError!FrameSync {
        assert(instance_buffer_size_bytes > 0);

        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{},
            .queue_family_index = graphics_queue_family,
        }, null);
        errdefer vk_device.destroyCommandPool(logical_device, command_pool, null);
        assert(command_pool != .null);

        var command_buffers: [1]vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);

        const image_available = try vk_device.createSemaphore(logical_device, &.{
            .flags = .{},
        }, null);
        errdefer vk_device.destroySemaphore(logical_device, image_available, null);
        assert(image_available != .null);

        // Start signaled so the first frame's wait succeeds immediately.
        const in_flight_fence = try vk_device.createFence(logical_device, &.{
            .flags = .{ .signaled = true },
        }, null);
        errdefer vk_device.destroyFence(logical_device, in_flight_fence, null);
        assert(in_flight_fence != .null);

        var instance_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            instance_buffer_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );
        errdefer instance_buffer.deinit(vk_device, logical_device);

        const uniform_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            @sizeOf(FrameUniforms),
            .{ .uniform_buffer = true },
            .prefer_device_local,
        );

        return .{
            .command_pool = command_pool,
            .command_buffer = command_buffers[0],
            .image_available = image_available,
            .in_flight_fence = in_flight_fence,
            .instance_buffer = instance_buffer,
            .uniform_buffer = uniform_buffer,
        };
    }

    fn deinit(
        self: *FrameSync,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.command_pool != .null);
        assert(self.image_available != .null);
        assert(self.in_flight_fence != .null);
        assert(self.instance_buffer.handle != .null);
        assert(self.uniform_buffer.handle != .null);

        self.uniform_buffer.deinit(vk_device, logical_device);
        self.instance_buffer.deinit(vk_device, logical_device);
        vk_device.destroyFence(logical_device, self.in_flight_fence, null);
        vk_device.destroySemaphore(logical_device, self.image_available, null);
        vk_device.destroyCommandPool(logical_device, self.command_pool, null);

        self.command_pool = .null;
        self.command_buffer = undefined;
        self.image_available = .null;
        self.in_flight_fence = .null;

        assert(self.command_pool == .null);
        assert(self.image_available == .null);
        assert(self.in_flight_fence == .null);
        assert(self.instance_buffer.handle == .null);
        assert(self.uniform_buffer.handle == .null);
    }

    fn initAll(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        graphics_queue_family: u32,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        instance_buffer_size_bytes: vk.DeviceSize,
    ) InitError![count_max]FrameSync {
        comptime assert(count_max > 0);
        assert(instance_buffer_size_bytes > 0);

        var frames: [count_max]FrameSync = undefined;
        var frame_count_initialized: u32 = 0;
        errdefer deinitSlice(
            vk_device,
            logical_device,
            frames[0..@as(usize, frame_count_initialized)],
        );

        for (&frames) |*frame| {
            frame.* = try FrameSync.init(
                vk_device,
                logical_device,
                graphics_queue_family,
                memory_properties,
                instance_buffer_size_bytes,
            );
            frame_count_initialized += 1;
        }

        assert(frame_count_initialized == count_max);
        return frames;
    }

    fn deinitAll(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        frames: *[count_max]FrameSync,
    ) void {
        deinitSlice(vk_device, logical_device, frames);
    }

    fn deinitSlice(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        frames: []FrameSync,
    ) void {
        assert(frames.len <= count_max);

        var frame_index: u32 = @intCast(frames.len);
        while (frame_index > 0) {
            frame_index -= 1;
            const frame = &frames[@as(usize, frame_index)];
            assert(frame.command_pool != .null);
            frame.deinit(vk_device, logical_device);
            assert(frame.command_pool == .null);
        }
    }
};

const FrameResult = enum {
    ok,
    recreate_swapchain,
};

const FrameOutcome = struct {
    result: FrameResult,
    submitted: bool = false,
};

fn renderMeshFrame(
    vk_device: vk.DeviceWrapper,
    logical_device: vk.Device,
    graphics_queue: vk.Queue,
    present_queue: vk.Queue,
    swapchain: *Swapchain,
    depth_buffer: *const DepthBuffer,
    mesh_pipeline: *const MeshPipeline,
    mesh_buffer: *const MeshBuffer,
    material_sampler: vk.Sampler,
    frame: *const FrameSync,
    frame_uniforms: *const FrameUniforms,
    instances: []const GPUInstance,
    batches: []const DrawBatch,
) !FrameOutcome {
    assert(swapchain.handle != .null);
    assert(swapchain.image_count > 0);
    assert(swapchain.extent.width == depth_buffer.extent.width);
    assert(swapchain.extent.height == depth_buffer.extent.height);
    assert(swapchain.surface_format.format == mesh_pipeline.color_format);
    assert(depth_buffer.image != .null);
    assert(depth_buffer.view != .null);
    assert(mesh_pipeline.handle != .null);
    assert(mesh_buffer.vertex_buffer.handle != .null);
    assert(mesh_buffer.index_buffer.handle != .null);
    assert(material_sampler != .null);
    assert(frame.instance_buffer.handle != .null);
    assert(frame.uniform_buffer.handle != .null);
    assert(instances.len > 0);
    assert(instances.len <= instance_count_max);
    assert(batches.len > 0);

    const fence_wait = try vk_device.waitForFences(
        logical_device,
        &.{frame.in_flight_fence},
        .true,
        std.math.maxInt(u64),
    );
    assert(fence_wait == .success);

    // Acquire before resetting the fence so an OutOfDateKHR early return leaves it signaled.
    const acquire = vk_device.acquireNextImageKHR(
        logical_device,
        swapchain.handle,
        std.math.maxInt(u64),
        frame.image_available,
        .null,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => return .{ .result = .recreate_swapchain, .submitted = false },
        else => return err,
    };
    assert(acquire.result == .success or acquire.result == .suboptimal_khr);
    assert(acquire.image_index < swapchain.image_count);

    const image_index: usize = @intCast(acquire.image_index);
    if (swapchain.present_fence_pending[image_index]) {
        assert(swapchain.has_present_fences);
        const present_fence = swapchain.present_fences[image_index];
        assert(present_fence != .null);
        const present_wait = try vk_device.waitForFences(
            logical_device,
            &.{present_fence},
            .true,
            std.math.maxInt(u64),
        );
        assert(present_wait == .success);
        try vk_device.resetFences(logical_device, &.{present_fence});
        swapchain.present_fence_pending[image_index] = false;
    }

    try vk_device.resetFences(logical_device, &.{frame.in_flight_fence});
    try vk_device.resetCommandPool(logical_device, frame.command_pool, .{});

    const instance_count: u32 = @intCast(instances.len);
    const frame_instances = frame.instance_buffer.mappedSlice(GPUInstance, instance_count);
    @memcpy(frame_instances, instances);
    frame.uniform_buffer.mappedSlice(FrameUniforms, 1)[0] = frame_uniforms.*;

    try recordMeshCommands(
        vk_device,
        frame.command_buffer,
        swapchain.imageSlice()[image_index],
        swapchain.imageViewSlice()[image_index],
        depth_buffer,
        swapchain.extent,
        mesh_pipeline,
        mesh_buffer,
        material_sampler,
        &frame.instance_buffer,
        &frame.uniform_buffer,
        instance_count,
        batches,
    );

    const render_finished = swapchain.renderFinishedSlice()[image_index];
    const wait_semaphores = [_]vk.SemaphoreSubmitInfo{.{
        .semaphore = frame.image_available,
        .value = 0,
        .stage_mask = .{ .color_attachment_output = true },
        .device_index = 0,
    }};
    const command_buffer_infos = [_]vk.CommandBufferSubmitInfo{.{
        .command_buffer = frame.command_buffer,
        .device_mask = 0,
    }};
    const signal_semaphores = [_]vk.SemaphoreSubmitInfo{.{
        .semaphore = render_finished,
        .value = 0,
        .stage_mask = .{ .all_commands = true },
        .device_index = 0,
    }};
    const submit_info = vk.SubmitInfo2{
        .wait_semaphore_info_count = wait_semaphores.len,
        .p_wait_semaphore_infos = &wait_semaphores,
        .command_buffer_info_count = command_buffer_infos.len,
        .p_command_buffer_infos = &command_buffer_infos,
        .signal_semaphore_info_count = signal_semaphores.len,
        .p_signal_semaphore_infos = &signal_semaphores,
    };
    try vk_device.queueSubmit2(graphics_queue, &.{submit_info}, frame.in_flight_fence);

    const present_wait_semaphores = [_]vk.Semaphore{render_finished};
    const swapchains = [_]vk.SwapchainKHR{swapchain.handle};
    const image_indices = [_]u32{acquire.image_index};
    const present_fences = [_]vk.Fence{swapchain.present_fences[image_index]};
    const present_fence_info = vk.SwapchainPresentFenceInfoKHR{
        .swapchain_count = present_fences.len,
        .p_fences = &present_fences,
    };
    const present_info = vk.PresentInfoKHR{
        .p_next = if (swapchain.has_present_fences) &present_fence_info else null,
        .wait_semaphore_count = present_wait_semaphores.len,
        .p_wait_semaphores = &present_wait_semaphores,
        .swapchain_count = swapchains.len,
        .p_swapchains = &swapchains,
        .p_image_indices = &image_indices,
        .p_results = null,
    };
    assert(!swapchain.has_present_fences or !swapchain.present_fence_pending[image_index]);

    const present_result = vk_device.queuePresentKHR(
        present_queue,
        &present_info,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => vk.Result.error_out_of_date_khr,
        else => return err,
    };
    assert(present_result == .success or
        present_result == .suboptimal_khr or
        present_result == .error_out_of_date_khr);
    if (swapchain.has_present_fences) {
        swapchain.present_fence_pending[image_index] = true;
    }

    if (acquire.result == .suboptimal_khr or present_result != .success) {
        return .{ .result = .recreate_swapchain, .submitted = true };
    }
    return .{ .result = .ok, .submitted = true };
}

fn recordMeshCommands(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    color_image: vk.Image,
    color_view: vk.ImageView,
    depth_buffer: *const DepthBuffer,
    extent: vk.Extent2D,
    mesh_pipeline: *const MeshPipeline,
    mesh_buffer: *const MeshBuffer,
    material_sampler: vk.Sampler,
    instance_buffer: *const HostBuffer,
    uniform_buffer: *const HostBuffer,
    instance_count: u32,
    batches: []const DrawBatch,
) !void {
    assert(color_image != .null);
    assert(color_view != .null);
    assert(depth_buffer.image != .null);
    assert(depth_buffer.view != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(mesh_pipeline.handle != .null);
    assert(mesh_pipeline.layout != .null);
    assert(mesh_buffer.vertex_buffer.handle != .null);
    assert(mesh_buffer.index_buffer.handle != .null);
    assert(material_sampler != .null);
    assert(instance_buffer.handle != .null);
    assert(uniform_buffer.handle != .null);
    assert(instance_count > 0);
    assert(instance_count <= instance_count_max);
    assert(batches.len > 0);

    try vk_device.beginCommandBuffer(command_buffer, &.{
        .flags = .{ .one_time_submit = true },
    });

    // Serialize the shared depth image against the prior in-flight frame's depth tests before
    // discarding and clearing it; `old_layout = .undefined` lets TBDR GPUs skip loading depth.
    const pre_render_barriers = [_]vk.ImageMemoryBarrier2{
        makeColorImageBarrier(color_image, .{
            .source_stage_mask = .{ .color_attachment_output = true },
            .source_access_mask = .{},
            .target_stage_mask = .{ .color_attachment_output = true },
            .target_access_mask = .{ .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
        }),
        .{
            .src_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
            .src_access_mask = .{ .depth_stencil_attachment_write = true },
            .dst_stage_mask = .{ .early_fragment_tests = true, .late_fragment_tests = true },
            .dst_access_mask = .{
                .depth_stencil_attachment_read = true,
                .depth_stencil_attachment_write = true,
            },
            .old_layout = .undefined,
            .new_layout = .depth_stencil_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = depth_buffer.image,
            .subresource_range = .{
                .aspect_mask = .{ .depth = true },
                .base_mip_level = 0,
                .level_count = 1,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        },
    };
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = pre_render_barriers.len,
        .p_image_memory_barriers = &pre_render_barriers,
    });

    const clear_color_linear = [4]f32{ 0.015, 0.017, 0.024, 1.0 };
    const color_attachments = [_]vk.RenderingAttachmentInfo{.{
        .image_view = color_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = clear_color_linear } },
    }};
    const depth_attachment = vk.RenderingAttachmentInfo{
        .image_view = depth_buffer.view,
        .image_layout = .depth_stencil_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .dont_care,
        .clear_value = .{ .depth_stencil = .{ .depth = 1.0, .stencil = 0 } },
    };
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
        .p_depth_attachment = &depth_attachment,
    });

    const viewport = vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(extent.width),
        .height = @floatFromInt(extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    const scissor = vk.Rect2D{
        .offset = .{ .x = 0, .y = 0 },
        .extent = extent,
    };
    vk_device.cmdBindPipeline(command_buffer, .graphics, mesh_pipeline.handle);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const instance_buffer_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = instance_buffer.handle,
        .offset = 0,
        .range = instance_buffer.size_bytes,
    }};
    const uniform_buffer_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = uniform_buffer.handle,
        .offset = 0,
        .range = uniform_buffer.size_bytes,
    }};
    const sampler_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = material_sampler,
        .image_view = .null,
        .image_layout = .undefined,
    }};
    // Push frame-wide descriptors (bindings 0, 1, 5) once; per-batch calls update 2, 3, and 4.
    vk_device.cmdPushDescriptorSet(command_buffer, .graphics, mesh_pipeline.layout, 0, &.{
        .{
            .dst_set = .null,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_buffer,
            .p_buffer_info = &instance_buffer_infos,
        },
        .{
            .dst_set = .null,
            .dst_binding = 1,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .uniform_buffer,
            .p_buffer_info = &uniform_buffer_infos,
        },
        .{
            .dst_set = .null,
            .dst_binding = 5,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .sampler,
            .p_image_info = &sampler_infos,
        },
    });

    vk_device.cmdBindVertexBuffers(
        command_buffer,
        0,
        &.{mesh_buffer.vertex_buffer.handle},
        &.{0},
    );
    vk_device.cmdBindIndexBuffer(command_buffer, mesh_buffer.index_buffer.handle, 0, .uint32);

    for (batches) |batch| {
        assert(batch.mesh.index_count > 0);
        assert(batch.mesh.first_index <= mesh_buffer.index_count);
        assert(batch.mesh.index_count <= mesh_buffer.index_count - batch.mesh.first_index);
        assert(batch.mesh.vertex_offset >= 0);
        assert(@as(u32, @intCast(batch.mesh.vertex_offset)) < mesh_buffer.vertex_count);
        assert(batch.instance_count > 0);
        assert(batch.first_instance <= instance_count);
        assert(batch.instance_count <= instance_count - batch.first_instance);
        assert(batch.base_color_view != .null);
        assert(batch.orm_view != .null);
        assert(batch.normal_view != .null);

        const base_color_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = batch.base_color_view,
            .image_layout = .shader_read_only_optimal,
        }};
        const orm_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = batch.orm_view,
            .image_layout = .shader_read_only_optimal,
        }};
        const normal_infos = [_]vk.DescriptorImageInfo{.{
            .sampler = .null,
            .image_view = batch.normal_view,
            .image_layout = .shader_read_only_optimal,
        }};
        vk_device.cmdPushDescriptorSet(command_buffer, .graphics, mesh_pipeline.layout, 0, &.{
            .{
                .dst_set = .null,
                .dst_binding = 2,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &base_color_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 3,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &orm_infos,
            },
            .{
                .dst_set = .null,
                .dst_binding = 4,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = &normal_infos,
            },
        });

        const push_constants: MeshPushConstants = .{
            .first_instance = batch.first_instance,
        };
        vk_device.cmdPushConstants(
            command_buffer,
            mesh_pipeline.layout,
            .{ .vertex = true },
            0,
            @sizeOf(MeshPushConstants),
            &push_constants,
        );
        vk_device.cmdDrawIndexed(
            command_buffer,
            batch.mesh.index_count,
            batch.instance_count,
            batch.mesh.first_index,
            batch.mesh.vertex_offset,
            0,
        );
    }

    vk_device.cmdEndRendering(command_buffer);

    const to_present_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(color_image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{ .color_attachment_write = true },
        .target_stage_mask = .{},
        .target_access_mask = .{},
        .old_layout = .color_attachment_optimal,
        .new_layout = .present_src_khr,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_present_barriers.len,
        .p_image_memory_barriers = &to_present_barriers,
    });

    try vk_device.endCommandBuffer(command_buffer);
}

fn recreateSwapchainAndDepth(
    vk_instance: vk.InstanceWrapper,
    vk_device: vk.DeviceWrapper,
    logical_device: vk.Device,
    memory_properties: vk.PhysicalDeviceMemoryProperties,
    frames: *const [FrameSync.count_max]FrameSync,
    swapchain: *Swapchain,
    base_config: Swapchain.Config,
    drawable_size: fr.Platform.PixelSize,
    retired_swapchains: *RetiredSwapchains,
    completed_frame_count: u64,
    depth_buffer: *DepthBuffer,
    mesh_pipeline: *MeshPipeline,
) !bool {
    assert(swapchain.handle != .null);
    assert(depth_buffer.image != .null);
    assert(mesh_pipeline.handle != .null);
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);

    // Wait for every in-flight graphics submission before destroying the shared depth buffer
    // or retiring the swapchain; pending presents are tracked separately by `retired_swapchains`.
    var in_flight_fences: [FrameSync.count_max]vk.Fence = undefined;
    for (frames, 0..) |frame, index| {
        assert(frame.in_flight_fence != .null);
        in_flight_fences[index] = frame.in_flight_fence;
    }
    const wait_result = try vk_device.waitForFences(
        logical_device,
        &in_flight_fences,
        .true,
        std.math.maxInt(u64),
    );
    assert(wait_result == .success);

    var config = base_config;
    config.drawable_size = drawable_size;
    swapchain.recreate(
        vk_instance,
        vk_device,
        config,
        retired_swapchains,
        completed_frame_count,
    ) catch |err| switch (err) {
        error.ZeroSwapchainExtent => return false,
        else => return err,
    };

    const replacement_depth = try DepthBuffer.init(
        vk_device,
        logical_device,
        memory_properties,
        swapchain.extent,
    );
    depth_buffer.deinit(vk_device, logical_device);
    depth_buffer.* = replacement_depth;

    if (swapchain.surface_format.format != mesh_pipeline.color_format) {
        const replacement_pipeline = try MeshPipeline.init(
            vk_device,
            logical_device,
            swapchain.surface_format.format,
        );
        mesh_pipeline.deinit(vk_device, logical_device);
        mesh_pipeline.* = replacement_pipeline;
    }

    swapchain.logSummary();
    depth_buffer.logSummary();
    assert(swapchain.extent.width == depth_buffer.extent.width);
    assert(swapchain.extent.height == depth_buffer.extent.height);
    return true;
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
