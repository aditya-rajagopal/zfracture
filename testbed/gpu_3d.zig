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

const cube_shader_bytes align(@alignOf(u32)) = @embedFile("cube_shader").*;
const cube_vertex_count: u32 = 36;
const instance_count_max: u32 = 1024;
const push_constant_size_max: u32 = 128;

// Scalar-layout match for `struct GPUInstance` in `assets/shaders/cube.slang`.
const GPUInstance = extern struct {
    model: Mat4,
    tint: [4]f32,
};

// Scalar-layout match for `struct CubePushConstants` in `assets/shaders/cube.slang`.
const CubePushConstants = extern struct {
    view_projection: Mat4,
    first_instance: u32,
};

comptime {
    assert(cube_shader_bytes.len > 0);
    assert(cube_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(Vec3) == 12);
    assert(@sizeOf(Mat4) == 64);
    assert(@sizeOf(GPUInstance) == 80);
    assert(@sizeOf(CubePushConstants) == 68);
    assert(@sizeOf(CubePushConstants) <= push_constant_size_max);
    assert(@sizeOf(CubePushConstants) % 4 == 0);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;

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

    var cube_pipeline = try CubePipeline.init(
        vk_device,
        logical_device,
        swapchain.surface_format.format,
    );
    defer cube_pipeline.deinit(vk_device, logical_device);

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
    frames[0].instance_buffer.logSummary("Cube instance SSBO (per-frame)");

    // Registered last so LIFO teardown waits for the GPU before destroying frames or images.
    defer device.waitIdle();

    std.log.info("Controls: Space pause/resume, Alt+Enter fullscreen, Esc quit", .{});
    platform.setCursorHidden(false);
    platform.showWindow();

    const camera: PerspectiveCamera = .{
        .position = Vec3.init(0.0, 2.2, 5.0),
        .target = Vec3.zero,
        .up = Vec3.unit_y,
        .field_of_view_y_radians = std.math.degreesToRadians(60.0),
        .clip_near = 0.1,
        .clip_far = 100.0,
    };
    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );

    var input_state: SceneInput = .{};
    var last_frame_timestamp = std.Io.Clock.awake.now(io);
    var elapsed_seconds: f32 = 0.0;
    var animation_paused = false;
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
        if (!animation_paused) {
            elapsed_seconds += delta_time_seconds;
        }

        const live_size = platform.drawableSize();
        if (live_size.width == 0 or live_size.height == 0) {
            swapchain_needs_recreate = true;
            if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                break;
            }
            continue;
        }
        if (swapchain_needs_recreate) {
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
                &cube_pipeline,
            );
            swapchain_needs_recreate = !recreated;
            if (swapchain_needs_recreate) continue;
        }

        const instances = buildShowcaseInstances(elapsed_seconds);
        const aspect_ratio: f32 = @as(f32, @floatFromInt(swapchain.extent.width)) /
            @as(f32, @floatFromInt(swapchain.extent.height));
        const view_projection = camera.viewProjectionMatrix(aspect_ratio);

        const frame_outcome = try renderCubeFrame(
            vk_device,
            logical_device,
            device.graphics_queue,
            device.present_queue,
            &swapchain,
            &depth_buffer,
            &cube_pipeline,
            &frames[@as(usize, frame_index)],
            view_projection,
            &instances,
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

    const Action = struct {
        quit: bool = false,
        toggle_fullscreen: bool = false,
        toggle_pause: bool = false,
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
                        else => {},
                    }
                },
                .reset_keyboard, .reset_all => self.* = .{},
                else => {},
            }
        }
        return action;
    }
};

/// Builds two animated cubes: a central rotating cube and a smaller cube whose beat-frequency
/// orbit passes cleanly in front, cuts through the center, and passes behind to verify depth.
fn buildShowcaseInstances(elapsed_seconds: f32) [2]GPUInstance {
    assert(std.math.isFinite(elapsed_seconds));
    assert(elapsed_seconds >= 0.0);

    const central_rotation = Mat4.rotateY(elapsed_seconds * 0.7).mul(
        Mat4.rotateX(elapsed_seconds * 0.45),
    );
    const central_model = central_rotation.mul(Mat4.scale(Vec3.init(1.3, 1.3, 1.3)));

    const orbit_angle = elapsed_seconds * 1.15;
    const orbit_radius = 1.25 + 0.55 * @sin(orbit_angle * 1.5);
    const orbit_position = Vec3.init(
        @cos(orbit_angle) * orbit_radius,
        @sin(orbit_angle * 2.0) * 0.35,
        @sin(orbit_angle) * orbit_radius,
    );
    const satellite_rotation = Mat4.rotateZ(elapsed_seconds * 1.4).mul(
        Mat4.rotateY(-elapsed_seconds * 0.9),
    );
    const satellite_model = Mat4.translate(orbit_position)
        .mul(satellite_rotation)
        .mul(Mat4.scale(Vec3.init(0.75, 0.75, 0.75)));

    return .{
        .{
            .model = central_model,
            .tint = .{ 1.0, 1.0, 1.0, 1.0 },
        },
        .{
            .model = satellite_model,
            .tint = .{ 0.72, 0.88, 1.0, 1.0 },
        },
    };
}

const PerspectiveCamera = struct {
    position: Vec3,
    target: Vec3,
    up: Vec3,
    field_of_view_y_radians: f32,
    clip_near: f32,
    clip_far: f32,

    fn viewMatrix(self: PerspectiveCamera) Mat4 {
        return Mat4.lookAt(self.position, self.target, self.up);
    }

    fn projectionMatrix(self: PerspectiveCamera, aspect_ratio: f32) Mat4 {
        assert(std.math.isFinite(aspect_ratio));
        assert(aspect_ratio > 0.0);
        return Mat4.perspectiveVulkan(
            self.field_of_view_y_radians,
            aspect_ratio,
            self.clip_near,
            self.clip_far,
        );
    }

    fn viewProjectionMatrix(self: PerspectiveCamera, aspect_ratio: f32) Mat4 {
        return self.projectionMatrix(aspect_ratio).mul(self.viewMatrix());
    }
};

const Vec3 = extern struct {
    x: f32,
    y: f32,
    z: f32,

    const zero: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 0.0 };
    const unit_x: Vec3 = .{ .x = 1.0, .y = 0.0, .z = 0.0 };
    const unit_y: Vec3 = .{ .x = 0.0, .y = 1.0, .z = 0.0 };
    const unit_z: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 1.0 };

    fn init(x: f32, y: f32, z: f32) Vec3 {
        assert(std.math.isFinite(x));
        assert(std.math.isFinite(y));
        assert(std.math.isFinite(z));
        return .{ .x = x, .y = y, .z = z };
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

    fn translate(offset: Vec3) Mat4 {
        assert(std.math.isFinite(offset.x));
        assert(std.math.isFinite(offset.y));
        assert(std.math.isFinite(offset.z));
        return .{
            .columns = .{
                .{ 1.0, 0.0, 0.0, 0.0 },
                .{ 0.0, 1.0, 0.0, 0.0 },
                .{ 0.0, 0.0, 1.0, 0.0 },
                .{ offset.x, offset.y, offset.z, 1.0 },
            },
        };
    }

    fn scale(factors: Vec3) Mat4 {
        assert(std.math.isFinite(factors.x));
        assert(std.math.isFinite(factors.y));
        assert(std.math.isFinite(factors.z));
        return .{
            .columns = .{
                .{ factors.x, 0.0, 0.0, 0.0 },
                .{ 0.0, factors.y, 0.0, 0.0 },
                .{ 0.0, 0.0, factors.z, 0.0 },
                .{ 0.0, 0.0, 0.0, 1.0 },
            },
        };
    }

    fn rotateX(angle_radians: f32) Mat4 {
        assert(std.math.isFinite(angle_radians));
        const cosine = @cos(angle_radians);
        const sine = @sin(angle_radians);
        return .{
            .columns = .{
                .{ 1.0, 0.0, 0.0, 0.0 },
                .{ 0.0, cosine, sine, 0.0 },
                .{ 0.0, -sine, cosine, 0.0 },
                .{ 0.0, 0.0, 0.0, 1.0 },
            },
        };
    }

    fn rotateY(angle_radians: f32) Mat4 {
        assert(std.math.isFinite(angle_radians));
        const cosine = @cos(angle_radians);
        const sine = @sin(angle_radians);
        return .{
            .columns = .{
                .{ cosine, 0.0, -sine, 0.0 },
                .{ 0.0, 1.0, 0.0, 0.0 },
                .{ sine, 0.0, cosine, 0.0 },
                .{ 0.0, 0.0, 0.0, 1.0 },
            },
        };
    }

    fn rotateZ(angle_radians: f32) Mat4 {
        assert(std.math.isFinite(angle_radians));
        const cosine = @cos(angle_radians);
        const sine = @sin(angle_radians);
        return .{
            .columns = .{
                .{ cosine, sine, 0.0, 0.0 },
                .{ -sine, cosine, 0.0, 0.0 },
                .{ 0.0, 0.0, 1.0, 0.0 },
                .{ 0.0, 0.0, 0.0, 1.0 },
            },
        };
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

const CubePipeline = struct {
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
    ) InitError!CubePipeline {
        assert(color_format != .undefined);
        assert(cube_shader_bytes.len % @sizeOf(u32) == 0);

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = cube_shader_bytes.len,
            .p_code = @ptrCast(&cube_shader_bytes),
        }, null);
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{.{
            .binding = 0,
            .descriptor_type = .storage_buffer,
            .descriptor_count = 1,
            .stage_flags = .{ .vertex = true },
        }};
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
            .size = @sizeOf(CubePushConstants),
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

        // Cube geometry is vertex-pulled inside `cube.slang`; instances come from the SSBO.
        const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{};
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
        self: *CubePipeline,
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

        const instance_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            instance_buffer_size_bytes,
            .{ .storage_buffer = true },
            .prefer_device_local,
        );

        return .{
            .command_pool = command_pool,
            .command_buffer = command_buffers[0],
            .image_available = image_available,
            .in_flight_fence = in_flight_fence,
            .instance_buffer = instance_buffer,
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

fn renderCubeFrame(
    vk_device: vk.DeviceWrapper,
    logical_device: vk.Device,
    graphics_queue: vk.Queue,
    present_queue: vk.Queue,
    swapchain: *Swapchain,
    depth_buffer: *const DepthBuffer,
    cube_pipeline: *const CubePipeline,
    frame: *const FrameSync,
    view_projection: Mat4,
    instances: []const GPUInstance,
) !FrameOutcome {
    assert(swapchain.handle != .null);
    assert(swapchain.image_count > 0);
    assert(swapchain.extent.width == depth_buffer.extent.width);
    assert(swapchain.extent.height == depth_buffer.extent.height);
    assert(swapchain.surface_format.format == cube_pipeline.color_format);
    assert(depth_buffer.image != .null);
    assert(depth_buffer.view != .null);
    assert(cube_pipeline.handle != .null);
    assert(instances.len > 0);
    assert(instances.len <= instance_count_max);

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

    try recordCubeCommands(
        vk_device,
        frame.command_buffer,
        swapchain.imageSlice()[image_index],
        swapchain.imageViewSlice()[image_index],
        depth_buffer,
        swapchain.extent,
        cube_pipeline,
        &frame.instance_buffer,
        view_projection,
        instance_count,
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

fn recordCubeCommands(
    vk_device: vk.DeviceWrapper,
    command_buffer: vk.CommandBuffer,
    color_image: vk.Image,
    color_view: vk.ImageView,
    depth_buffer: *const DepthBuffer,
    extent: vk.Extent2D,
    cube_pipeline: *const CubePipeline,
    instance_buffer: *const HostBuffer,
    view_projection: Mat4,
    instance_count: u32,
) !void {
    assert(color_image != .null);
    assert(color_view != .null);
    assert(depth_buffer.image != .null);
    assert(depth_buffer.view != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(cube_pipeline.handle != .null);
    assert(cube_pipeline.layout != .null);
    assert(instance_buffer.handle != .null);
    assert(instance_count > 0);
    assert(instance_count <= instance_count_max);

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
    vk_device.cmdBindPipeline(command_buffer, .graphics, cube_pipeline.handle);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});
    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});

    const buffer_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = instance_buffer.handle,
        .offset = 0,
        .range = instance_buffer.size_bytes,
    }};
    vk_device.cmdPushDescriptorSet(command_buffer, .graphics, cube_pipeline.layout, 0, &.{.{
        .dst_set = .null,
        .dst_binding = 0,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = .storage_buffer,
        .p_buffer_info = &buffer_infos,
    }});

    const push_constants: CubePushConstants = .{
        .view_projection = view_projection,
        .first_instance = 0,
    };
    vk_device.cmdPushConstants(
        command_buffer,
        cube_pipeline.layout,
        .{ .vertex = true },
        0,
        @sizeOf(CubePushConstants),
        &push_constants,
    );
    vk_device.cmdDraw(command_buffer, cube_vertex_count, instance_count, 0, 0);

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
    cube_pipeline: *CubePipeline,
) !bool {
    assert(swapchain.handle != .null);
    assert(depth_buffer.image != .null);
    assert(cube_pipeline.handle != .null);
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

    if (swapchain.surface_format.format != cube_pipeline.color_format) {
        const replacement_pipeline = try CubePipeline.init(
            vk_device,
            logical_device,
            swapchain.surface_format.format,
        );
        cube_pipeline.deinit(vk_device, logical_device);
        cube_pipeline.* = replacement_pipeline;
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
