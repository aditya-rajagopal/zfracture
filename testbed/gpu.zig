const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");

pub fn main(init: std.process.Init) !void {
    const io = init.io;

    var platform: fr.Platform = .empty;
    try platform.init(.{ .title = "GPU testbed", .width = 1280, .height = 720 });
    defer platform.deinit();

    var vk = try fr.Platform.DynamicLibrary.open(switch (builtin.os.tag) {
        .macos => "/usr/local/lib/libvulkan.1.dylib",
        .windows => "vulkan-1.dll",
        else => unreachable,
    });
    defer vk.close();

    const vkGetInstanceProcAddr = vk.lookup(fr.vk.PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return error.vkGetInstanceProcAddrMissing;
    const vk_base = fr.vk.BaseWrapper.load(vkGetInstanceProcAddr);
    const version: fr.vk.Version = @bitCast(try vk_base.enumerateInstanceVersion());
    std.log.info("Version: {}.{}.{}", .{ version.major, version.minor, version.patch });

    const requested_layers: []const [*:0]const u8 = if (builtin.mode == .debug)
        &[_][*:0]const u8{
            "VK_LAYER_KHRONOS_validation",
        }
    else
        &[_][*:0]const u8{};

    const debug_extensions: []const [*:0]const u8 = if (builtin.mode == .debug)
        &[_][*:0]const u8{fr.vk.instance_extensions.ext_debug_utils.name}
    else
        &[_][*:0]const u8{};

    const requested_extensions: []const [*:0]const u8 = &[_][*:0]const u8{
        fr.vk.instance_extensions.khr_surface.name,
        switch (builtin.os.tag) {
            .macos => fr.vk.instance_extensions.ext_metal_surface.name,
            .windows => fr.vk.instance_extensions.khr_win_32_surface.name,
            else => unreachable,
        },
    } ++ debug_extensions;

    if (!try validateRequestedLayersAndExtensions(vk_base, requested_layers, requested_extensions)) {
        return error.MissingLayerOrExtension;
    }

    const debug_utils_messenger_create_info = fr.vk.DebugUtilsMessengerCreateInfoEXT{
        .message_severity = .{ .info_ext = true, .warning_ext = true, .error_ext = true },
        .message_type = .{ .general_ext = true, .performance_ext = true, .validation_ext = true },
        .pfn_user_callback = debugUtilsMessengerCallbackEXT,
        .p_user_data = null,
    };
    const application_info = fr.vk.ApplicationInfo{
        .api_version = fr.vk.API_VERSION_1_4.toU32(),
        .application_version = @bitCast(fr.vk.Version{ .major = 0, .minor = 1, .patch = 0, .variant = 0 }),
        .engine_version = @bitCast(fr.vk.Version{ .major = 0, .minor = 1, .patch = 0, .variant = 0 }),
        .p_application_name = "gpu-testbed",
        .p_engine_name = "Fracture",
    };
    const instance_create_info = fr.vk.InstanceCreateInfo{
        .p_next = if (builtin.mode == .debug) &debug_utils_messenger_create_info else null,
        .p_application_info = &application_info,
        .pp_enabled_layer_names = requested_layers.ptr,
        .enabled_layer_count = requested_layers.len,
        .pp_enabled_extension_names = requested_extensions.ptr,
        .enabled_extension_count = requested_extensions.len,
    };

    const instance = try vk_base.createInstance(&instance_create_info, null);

    const vk_instance = fr.vk.InstanceWrapper.load(instance, vkGetInstanceProcAddr);
    defer vk_instance.destroyInstance(instance, null);

    const debug_utils_messenger: ?fr.vk.DebugUtilsMessengerEXT =
        if (builtin.mode == .debug) try vk_instance.createDebugUtilsMessengerEXT(
            instance,
            &debug_utils_messenger_create_info,
            null,
        ) else null;
    defer if (debug_utils_messenger) |ptr| vk_instance.destroyDebugUtilsMessengerEXT(instance, ptr, null);

    const native = try platform.nativeSurface();

    const surface = switch (builtin.os.tag) {
        .macos => try vk_instance.createMetalSurfaceEXT(instance, &.{
            .p_layer = @ptrCast(native.metal_layer),
        }, null),
        .windows => try vk_instance.createWin32SurfaceKHR(instance, &.{
            .hinstance = native.hinstance,
            .hwnd = native.hwnd,
        }, null),
        else => comptime unreachable,
    };
    defer vk_instance.destroySurfaceKHR(instance, surface, null);

    const selected_device = try selectPhysicalDevice(vk_instance, instance, surface);
    logSelectedDevice(selected_device);

    const surface_support = try SurfaceSupport.query(
        vk_instance,
        selected_device.handle,
        surface,
    );
    surface_support.logDetails();

    var queue_create_infos: [4]fr.vk.DeviceQueueCreateInfo = undefined;

    var queue_count: u32 = 0;
    queue_create_infos[queue_count] = .{
        .queue_family_index = selected_device.graphics_queue_family,
        .queue_count = 1,
        .p_queue_priorities = &[_]f32{1.0},
    };
    queue_count += 1;

    if (selected_device.graphics_queue_family != selected_device.present_queue_family) {
        queue_create_infos[queue_count] = .{
            .queue_family_index = selected_device.present_queue_family,
            .queue_count = 1,
            .p_queue_priorities = &[_]f32{1.0},
        };
        queue_count += 1;
    }

    var features_14: fr.vk.PhysicalDeviceVulkan14Features = .{ .push_descriptor = .true };
    var features_13: fr.vk.PhysicalDeviceVulkan13Features = .{
        .p_next = &features_14,
        .dynamic_rendering = .true,
        .synchronization_2 = .true,
    };
    var features_12: fr.vk.PhysicalDeviceVulkan12Features = .{
        .p_next = &features_13,
        .scalar_block_layout = .true,
    };
    // Slang lowers HLSL `SV_VertexID` / `SV_InstanceID` using SPIR-V `BaseVertex` / `BaseInstance`
    // (`DrawParameters`), which requires `shader_draw_parameters` to be enabled on the device.
    var features_11: fr.vk.PhysicalDeviceVulkan11Features = .{
        .p_next = &features_12,
        .shader_draw_parameters = .true,
    };

    const logical_device_create_info = fr.vk.DeviceCreateInfo{
        .p_next = &features_11,
        .flags = .{},
        .queue_create_info_count = queue_count,
        .p_queue_create_infos = &queue_create_infos,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = null,
        .enabled_extension_count = required_device_extensions.len,
        .pp_enabled_extension_names = &required_device_extensions,
        .p_enabled_features = null,
    };

    const logical_device = try vk_instance.createDevice(
        selected_device.handle,
        &logical_device_create_info,
        null,
    );
    const vk_device = fr.vk.DeviceWrapper.load(
        logical_device,
        vk_instance.dispatch.vkGetDeviceProcAddr.?,
    );
    defer vk_device.destroyDevice(logical_device, null);

    const graphics_queue = vk_device.getDeviceQueue(
        logical_device,
        selected_device.graphics_queue_family,
        0,
    );
    const present_queue = vk_device.getDeviceQueue(
        logical_device,
        selected_device.present_queue_family,
        0,
    );

    const memory_properties = vk_instance.getPhysicalDeviceMemoryProperties(selected_device.handle);

    const swapchain_config: Swapchain.Config = .{
        .physical_device = selected_device.handle,
        .logical_device = logical_device,
        .surface = surface,
        .graphics_queue_family = selected_device.graphics_queue_family,
        .present_queue_family = selected_device.present_queue_family,
        .drawable_size = platform.drawableSize(),
        .preferred_present_mode = .fifo_khr,
        .image_usage = .{ .color_attachment = true },
    };

    var swapchain = try Swapchain.init(vk_instance, vk_device, swapchain_config);
    defer swapchain.deinit(vk_device, logical_device);

    var quad_pipeline = try QuadPipeline.init(
        vk_device,
        logical_device,
        swapchain.surface_format.format,
    );
    defer quad_pipeline.deinit(vk_device, logical_device);

    var frames = try FrameSync.initAll(
        vk_device,
        logical_device,
        selected_device.graphics_queue_family,
        memory_properties,
    );
    defer FrameSync.deinitAll(vk_device, logical_device, &frames);

    // Drain in-flight GPU submissions before destroying frame sync objects, buffers, pipelines,
    // or the swapchain.
    defer vk_device.deviceWaitIdle(logical_device) catch |err| {
        std.log.err("vkDeviceWaitIdle failed during teardown: {t}", .{err});
    };

    const gpa = std.heap.page_allocator;
    const frontend_commands = try std.ArrayList(fr.Renderer.Command).initCapacity(
        gpa,
        frontend_command_count_max,
    );
    var command_buffer: fr.Renderer.CommandBuffer = .{ .commands = frontend_commands };
    defer command_buffer.commands.deinit(gpa);

    swapchain.logSummary();
    frames[0].quad_buffer.logSummary("Per-frame quad SSBO");
    std.log.info(
        "Controls: ESDF pan camera, scroll wheel zoom, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );
    const stats_log_interval_ns: i96 = @divTrunc(std.time.ns_per_s, 2);
    var input_state: CameraInput = .{};
    var camera: WorldCamera = .{};
    var last_drawable_size = platform.drawableSize();
    var last_frame_timestamp = std.Io.Clock.awake.now(io);
    var last_stats_log_timestamp = last_frame_timestamp;
    var last_logged_quad_count: u32 = std.math.maxInt(u32);
    var frame_index: u32 = 0;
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

        const input = input_state.processEvents(events);
        if (input.quit) break;
        if (input.toggle_fullscreen) {
            platform.toggleFullscreen();
            swapchain_needs_recreate = true;
        }
        camera.update(input_state, input.scroll_steps, delta_time_seconds);

        const drawable_size = platform.drawableSize();
        if (drawable_size.width == 0 or drawable_size.height == 0) {
            // The window is minimized or collapsed; wait for restore without busy-spinning.
            swapchain_needs_recreate = true;
            last_drawable_size = drawable_size;
            if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                break;
            }
            continue;
        }

        const drawable_resized = drawable_size.width != last_drawable_size.width or
            drawable_size.height != last_drawable_size.height;
        if (swapchain_needs_recreate or drawable_resized) {
            const recreated = try recreateSwapchain(
                vk_instance,
                vk_device,
                &swapchain,
                swapchain_config,
                drawable_size,
            );
            if (!recreated) {
                swapchain_needs_recreate = true;
                if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                    break;
                }
                continue;
            }
            if (swapchain.surface_format.format != quad_pipeline.color_format) {
                return error.SwapchainFormatChanged;
            }
            last_drawable_size = drawable_size;
            swapchain_needs_recreate = false;
        }

        const scene_stats = try recordCheckerboardScene(
            &command_buffer,
            swapchain.extent,
            camera,
        );
        const frame_outcome = try renderQuadFrame(
            vk_device,
            logical_device,
            graphics_queue,
            present_queue,
            &swapchain,
            &quad_pipeline,
            &frames[@as(usize, frame_index)],
            &command_buffer,
        );
        switch (frame_outcome.result) {
            .ok => {
                const stats_due = last_stats_log_timestamp.durationTo(now).nanoseconds >=
                    stats_log_interval_ns;
                if (frame_outcome.quad_count != last_logged_quad_count and
                    (last_logged_quad_count == std.math.maxInt(u32) or stats_due))
                {
                    const pixels_per_tile: f32 = 1.0 / camera.meters_per_pixel;
                    std.log.info(
                        "Quads drawn: {d} (visible_tiles={d}, {d:.1} px/tile, capped={})",
                        .{
                            frame_outcome.quad_count,
                            scene_stats.visible_tile_count,
                            pixels_per_tile,
                            scene_stats.capped,
                        },
                    );
                    last_logged_quad_count = frame_outcome.quad_count;
                    last_stats_log_timestamp = now;
                }
            },
            .recreate_swapchain => swapchain_needs_recreate = true,
        }

        frame_index = (frame_index + 1) % FrameSync.count_max;
    }
}

const CameraInput = struct {
    left_alt: bool = false,
    right_alt: bool = false,
    move_up: bool = false,
    move_down: bool = false,
    move_left: bool = false,
    move_right: bool = false,

    const InputAction = struct {
        quit: bool = false,
        toggle_fullscreen: bool = false,
        scroll_steps: i32 = 0,
    };

    fn processEvents(self: *CameraInput, events: []const fr.event.Event) InputAction {
        var action: InputAction = .{};
        for (events) |event| {
            switch (event) {
                .key_pressed, .key_repeat, .key_released => |key| {
                    const key_down = event != .key_released;
                    switch (key) {
                        .lalt => self.left_alt = key_down,
                        .ralt => self.right_alt = key_down,
                        .e => self.move_up = key_down,
                        .d => self.move_down = key_down,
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
                        else => {},
                    }
                },
                .mouse_scroll => |scroll| {
                    action.scroll_steps +|= @as(i32, scroll.value);
                },
                .reset_keyboard, .reset_all => self.* = .{},
                else => {},
            }
        }
        return action;
    }
};

const WorldCamera = struct {
    x: f32 = 0.0,
    y: f32 = 0.0,
    // Start at 64 pixels per 1-meter checkerboard tile (~20 x 12 tiles at 1280x720).
    meters_per_pixel: f32 = 1.0 / 64.0,

    const meters_per_pixel_min: f32 = 1.0 / 256.0;
    const meters_per_pixel_max: f32 = 1.0;
    const pan_speed_pixels_per_second: f32 = 600.0;
    const zoom_factor_per_step: f32 = 1.15;
    const coordinate_limit: f32 = 1_000_000.0;

    fn update(
        self: *WorldCamera,
        input: CameraInput,
        scroll_steps: i32,
        delta_time_seconds: f32,
    ) void {
        assert(std.math.isFinite(delta_time_seconds));
        assert(delta_time_seconds >= 0.0);

        if (scroll_steps != 0) {
            // Positive scroll moves forward (zoom in -> smaller meters_per_pixel).
            const clamped_steps = std.math.clamp(scroll_steps, -64, 64);
            const zoom_multiplier = std.math.pow(
                f32,
                zoom_factor_per_step,
                @as(f32, @floatFromInt(-clamped_steps)),
            );
            const next_scale = self.meters_per_pixel * zoom_multiplier;
            assert(std.math.isFinite(next_scale));
            self.meters_per_pixel = std.math.clamp(
                next_scale,
                meters_per_pixel_min,
                meters_per_pixel_max,
            );
        }

        const axis_x: f32 = @as(f32, if (input.move_right) 1.0 else 0.0) -
            @as(f32, if (input.move_left) 1.0 else 0.0);
        const axis_y: f32 = @as(f32, if (input.move_down) 1.0 else 0.0) -
            @as(f32, if (input.move_up) 1.0 else 0.0);

        if (axis_x != 0.0 or axis_y != 0.0) {
            const length = @sqrt(axis_x * axis_x + axis_y * axis_y);
            assert(length > 0.0);
            const distance_meters = pan_speed_pixels_per_second *
                self.meters_per_pixel *
                delta_time_seconds;
            const next_x = self.x + (axis_x / length) * distance_meters;
            const next_y = self.y + (axis_y / length) * distance_meters;
            assert(std.math.isFinite(next_x));
            assert(std.math.isFinite(next_y));
            self.x = std.math.clamp(next_x, -coordinate_limit, coordinate_limit);
            self.y = std.math.clamp(next_y, -coordinate_limit, coordinate_limit);
        }

        assert(self.meters_per_pixel >= meters_per_pixel_min);
        assert(self.meters_per_pixel <= meters_per_pixel_max);
    }

    fn view(self: WorldCamera) fr.Renderer.View {
        return .{
            .meters_per_pixel = self.meters_per_pixel,
            .camera_x = self.x,
            .camera_y = self.y,
            .viewport = null,
        };
    }
};

const SceneStats = struct {
    visible_tile_count: u64,
    capped: bool,
};

const quad_shader_bytes align(@alignOf(u32)) = @embedFile("quad_shader").*;
const quad_vertex_count: u32 = 6;
const quad_count_max: u32 = 131_072;
const frontend_command_count_max: u32 = quad_count_max + 256;
const push_constant_size_max: u32 = 128;

// Scalar-layout match for `struct GpuQuad` in `assets/shaders/quad.slang`.
const GpuQuad = extern struct {
    origin_x: f32,
    origin_y: f32,
    width: f32,
    height: f32,
    right_x: f32,
    right_y: f32,
    color_r: f32,
    color_g: f32,
    color_b: f32,
    color_a: f32,
};

// Scalar-layout match for `struct QuadPushConstants` in `assets/shaders/quad.slang`.
const QuadPushConstants = extern struct {
    camera_x: f32,
    camera_y: f32,
    meters_per_pixel: f32,
    viewport_center_x: f32,
    viewport_center_y: f32,
    framebuffer_width: f32,
    framebuffer_height: f32,
    first_quad: u32,
};

const quad_buffer_size_bytes: fr.vk.DeviceSize = @as(fr.vk.DeviceSize, quad_count_max) *
    @sizeOf(GpuQuad);

comptime {
    assert(quad_shader_bytes.len > 0);
    assert(quad_shader_bytes.len % @sizeOf(u32) == 0);
    assert(@sizeOf(GpuQuad) == 40);
    assert(@sizeOf(QuadPushConstants) == 32);
    assert(@sizeOf(QuadPushConstants) <= push_constant_size_max);
    assert(quad_buffer_size_bytes > 0);
}

const HostBuffer = struct {
    handle: fr.vk.Buffer = .null,
    memory: fr.vk.DeviceMemory = .null,
    size_bytes: fr.vk.DeviceSize = 0,
    mapped: ?[*]u8 = null,
    memory_type_index: u32 = 0,
    is_device_local: bool = false,

    const InitError =
        error{ NoSuitableMemoryType, FailedToMapBufferMemory } ||
        fr.vk.DeviceWrapper.CreateBufferError ||
        fr.vk.DeviceWrapper.AllocateMemoryError ||
        fr.vk.DeviceWrapper.BindBufferMemoryError ||
        fr.vk.DeviceWrapper.MapMemoryError;

    const MemoryChoice = struct {
        index: u32,
        is_device_local: bool,
    };

    /// Allocates a persistently mapped host-visible coherent buffer for per-frame dynamic uploads.
    /// Prefers `device_local | host_visible | host_coherent` (Apple Silicon unified memory and
    /// desktop ReBAR) to avoid redundant staging copies on data rewritten every frame.
    fn init(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        memory_properties: fr.vk.PhysicalDeviceMemoryProperties,
        size_bytes: fr.vk.DeviceSize,
        usage: fr.vk.BufferUsageFlags,
    ) InitError!HostBuffer {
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

        const memory_choice = try findHostVisibleMemoryType(
            memory_properties,
            requirements.memory_type_bits,
        );
        const memory = try vk_device.allocateMemory(logical_device, &.{
            .allocation_size = requirements.size,
            .memory_type_index = memory_choice.index,
        }, null);
        errdefer vk_device.freeMemory(logical_device, memory, null);
        assert(memory != .null);

        try vk_device.bindBufferMemory(logical_device, handle, memory, 0);

        const mapped_raw = try vk_device.mapMemory(logical_device, memory, 0, size_bytes, .{});
        const mapped: [*]u8 = @ptrCast(mapped_raw orelse return error.FailedToMapBufferMemory);

        return .{
            .handle = handle,
            .memory = memory,
            .size_bytes = size_bytes,
            .mapped = mapped,
            .memory_type_index = memory_choice.index,
            .is_device_local = memory_choice.is_device_local,
        };
    }

    fn deinit(
        self: *HostBuffer,
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.memory != .null);
        assert(self.mapped != null);

        vk_device.unmapMemory(logical_device, self.memory);
        vk_device.destroyBuffer(logical_device, self.handle, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.memory == .null);
    }

    fn mappedSlice(self: *const HostBuffer, comptime T: type, count: u32) []T {
        assert(self.handle != .null);
        assert(self.mapped != null);
        assert(@as(fr.vk.DeviceSize, count) * @sizeOf(T) <= self.size_bytes);

        const raw_bytes = self.mapped.?;
        assert(@intFromPtr(raw_bytes) % @alignOf(T) == 0);
        const typed: [*]T = @ptrCast(@alignCast(raw_bytes));
        return typed[0..@as(usize, count)];
    }

    fn logSummary(self: *const HostBuffer, label: []const u8) void {
        assert(self.handle != .null);
        assert(self.size_bytes > 0);
        const size_kib = @divCeil(self.size_bytes, 1024);
        std.log.info(
            "{s}: {d} KiB (memory_type={d}, device_local={})",
            .{ label, size_kib, self.memory_type_index, self.is_device_local },
        );
    }

    fn findHostVisibleMemoryType(
        memory_properties: fr.vk.PhysicalDeviceMemoryProperties,
        memory_type_bits: u32,
    ) error{NoSuitableMemoryType}!MemoryChoice {
        assert(memory_properties.memory_type_count <= memory_properties.memory_types.len);
        assert(memory_type_bits != 0);

        const preferred: fr.vk.MemoryPropertyFlags = .{
            .device_local = true,
            .host_visible = true,
            .host_coherent = true,
        };
        const required: fr.vk.MemoryPropertyFlags = .{
            .host_visible = true,
            .host_coherent = true,
        };

        var fallback_index: ?u32 = null;
        for (0..@as(usize, memory_properties.memory_type_count)) |index| {
            const type_index: u32 = @intCast(index);
            const bit_mask = @as(u32, 1) << @as(u5, @intCast(type_index));
            if ((memory_type_bits & bit_mask) == 0) continue;

            const flags = memory_properties.memory_types[index].property_flags;
            if (flags.contains(preferred)) {
                return .{ .index = type_index, .is_device_local = true };
            }
            if (flags.contains(required) and fallback_index == null) {
                fallback_index = type_index;
            }
        }

        if (fallback_index) |index| {
            return .{ .index = index, .is_device_local = false };
        }
        return error.NoSuitableMemoryType;
    }
};

const QuadPipeline = struct {
    descriptor_set_layout: fr.vk.DescriptorSetLayout = .null,
    layout: fr.vk.PipelineLayout = .null,
    handle: fr.vk.Pipeline = .null,
    color_format: fr.vk.Format = .undefined,

    const InitError =
        fr.vk.DeviceWrapper.CreateShaderModuleError ||
        fr.vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
        fr.vk.DeviceWrapper.CreatePipelineLayoutError ||
        fr.vk.DeviceWrapper.CreateGraphicsPipelinesError;

    fn init(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        color_format: fr.vk.Format,
    ) InitError!QuadPipeline {
        assert(color_format != .undefined);
        assert(quad_shader_bytes.len % @sizeOf(u32) == 0);

        const shader_module = try vk_device.createShaderModule(logical_device, &.{
            .code_size = quad_shader_bytes.len,
            .p_code = @ptrCast(&quad_shader_bytes),
        }, null);
        // Pipeline creation compiles the SPIR-V into device machine code; the module is no
        // longer needed once the pipeline exists.
        defer vk_device.destroyShaderModule(logical_device, shader_module, null);

        // Vulkan 1.4 core push descriptors let us bind per-frame storage buffers directly on the
        // command buffer without allocating a descriptor pool or descriptor sets.
        const descriptor_bindings = [_]fr.vk.DescriptorSetLayoutBinding{.{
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

        const set_layouts = [_]fr.vk.DescriptorSetLayout{descriptor_set_layout};
        const push_constant_ranges = [_]fr.vk.PushConstantRange{.{
            .stage_flags = .{ .vertex = true },
            .offset = 0,
            .size = @sizeOf(QuadPushConstants),
        }};
        const layout = try vk_device.createPipelineLayout(logical_device, &.{
            .set_layout_count = set_layouts.len,
            .p_set_layouts = &set_layouts,
            .push_constant_range_count = push_constant_ranges.len,
            .p_push_constant_ranges = &push_constant_ranges,
        }, null);
        errdefer vk_device.destroyPipelineLayout(logical_device, layout, null);
        assert(layout != .null);

        const shader_stages = [_]fr.vk.PipelineShaderStageCreateInfo{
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

        // Quad corners and attributes are vertex-pulled from the `GpuQuad` storage buffer.
        const vertex_input_state = fr.vk.PipelineVertexInputStateCreateInfo{};
        const input_assembly_state = fr.vk.PipelineInputAssemblyStateCreateInfo{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };
        const viewport_state = fr.vk.PipelineViewportStateCreateInfo{
            .viewport_count = 1,
            .scissor_count = 1,
        };
        const rasterization_state = fr.vk.PipelineRasterizationStateCreateInfo{
            .depth_clamp_enable = .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .cull_mode = .{ .back = true },
            .front_face = .clockwise,
            .depth_bias_enable = .false,
            .depth_bias_constant_factor = 0.0,
            .depth_bias_clamp = 0.0,
            .depth_bias_slope_factor = 0.0,
            .line_width = 1.0,
        };
        const multisample_state = fr.vk.PipelineMultisampleStateCreateInfo{
            .rasterization_samples = .{ .@"1" = true },
            .sample_shading_enable = .false,
            .min_sample_shading = 1.0,
            .alpha_to_coverage_enable = .false,
            .alpha_to_one_enable = .false,
        };
        const color_blend_attachments = [_]fr.vk.PipelineColorBlendAttachmentState{.{
            .blend_enable = .false,
            .src_color_blend_factor = .one,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .one,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
            .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
        }};
        const color_blend_state = fr.vk.PipelineColorBlendStateCreateInfo{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = color_blend_attachments.len,
            .p_attachments = &color_blend_attachments,
            .blend_constants = .{ 0.0, 0.0, 0.0, 0.0 },
        };
        // Keep viewport and scissor dynamic so window resizes and `set_view` never rebuild PSOs.
        const dynamic_states = [_]fr.vk.DynamicState{ .viewport, .scissor };
        const dynamic_state = fr.vk.PipelineDynamicStateCreateInfo{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        };
        const color_attachment_formats = [_]fr.vk.Format{color_format};
        const rendering_info = fr.vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = color_attachment_formats.len,
            .p_color_attachment_formats = &color_attachment_formats,
            .depth_attachment_format = .undefined,
            .stencil_attachment_format = .undefined,
        };

        const create_infos = [_]fr.vk.GraphicsPipelineCreateInfo{.{
            .p_next = &rendering_info,
            .stage_count = shader_stages.len,
            .p_stages = &shader_stages,
            .p_vertex_input_state = &vertex_input_state,
            .p_input_assembly_state = &input_assembly_state,
            .p_viewport_state = &viewport_state,
            .p_rasterization_state = &rasterization_state,
            .p_multisample_state = &multisample_state,
            .p_color_blend_state = &color_blend_state,
            .p_dynamic_state = &dynamic_state,
            .layout = layout,
            .render_pass = .null,
            .subpass = 0,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        }};
        var pipelines = [_]fr.vk.Pipeline{.null};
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
        self: *QuadPipeline,
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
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

const FrameResult = enum {
    ok,
    recreate_swapchain,
};

const FrameOutcome = struct {
    result: FrameResult,
    quad_count: u32,
};

const ColorBarrierTransition = struct {
    source_stage_mask: fr.vk.PipelineStageFlags2,
    source_access_mask: fr.vk.AccessFlags2,
    target_stage_mask: fr.vk.PipelineStageFlags2,
    target_access_mask: fr.vk.AccessFlags2,
    old_layout: fr.vk.ImageLayout,
    new_layout: fr.vk.ImageLayout,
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

fn srgbChannelToLinear(channel: f32) f32 {
    assert(std.math.isFinite(channel));
    const clamped = std.math.clamp(channel, 0.0, 1.0);
    if (clamped <= 0.04045) return clamped / 12.92;
    return std.math.pow(f32, (clamped + 0.055) / 1.055, 2.4);
}

fn srgbColorToLinear(color: fr.Color) [4]f32 {
    assert(std.math.isFinite(color.a));
    return .{
        srgbChannelToLinear(color.r),
        srgbChannelToLinear(color.g),
        srgbChannelToLinear(color.b),
        std.math.clamp(color.a, 0.0, 1.0),
    };
}

fn recordCheckerboardScene(
    command_buffer: *fr.Renderer.CommandBuffer,
    extent: fr.vk.Extent2D,
    camera: WorldCamera,
) error{SwapchainExtentTooLarge}!SceneStats {
    assert(extent.width > 0);
    assert(extent.height > 0);

    const width = std.math.cast(u16, extent.width) orelse return error.SwapchainExtentTooLarge;
    const height = std.math.cast(u16, extent.height) orelse return error.SwapchainExtentTooLarge;

    const background_srgb: fr.Color = .{ .r = 0.12, .g = 0.12, .b = 0.14, .a = 1.0 };
    command_buffer.reset(width, height, background_srgb, camera.view());

    const bounds = command_buffer.visible_bounds;

    const tile_bound_limit: f32 = 16_000_000.0;
    const min_tile_x: i32 = @intFromFloat(@floor(std.math.clamp(
        bounds.min_x,
        -tile_bound_limit,
        tile_bound_limit,
    )));
    const max_tile_x: i32 = @intFromFloat(@ceil(std.math.clamp(
        bounds.max_x,
        -tile_bound_limit,
        tile_bound_limit,
    )));
    const min_tile_y: i32 = @intFromFloat(@floor(std.math.clamp(
        bounds.min_y,
        -tile_bound_limit,
        tile_bound_limit,
    )));
    const max_tile_y: i32 = @intFromFloat(@ceil(std.math.clamp(
        bounds.max_y,
        -tile_bound_limit,
        tile_bound_limit,
    )));
    if (min_tile_x >= max_tile_x or min_tile_y >= max_tile_y) {
        return .{ .visible_tile_count = 0, .capped = false };
    }

    const columns: u64 = @intCast(@as(i64, max_tile_x) - @as(i64, min_tile_x));
    const rows: u64 = @intCast(@as(i64, max_tile_y) - @as(i64, min_tile_y));
    const visible_tile_count = columns * rows;

    const command_slots_free: usize = command_buffer.commands.capacity -
        command_buffer.commands.items.len;
    var quad_budget: u32 = @intCast(@min(@as(usize, quad_count_max), command_slots_free));
    var capped = false;

    var tile_y: i32 = min_tile_y;
    outer: while (tile_y < max_tile_y) : (tile_y += 1) {
        var tile_x: i32 = min_tile_x;
        while (tile_x < max_tile_x) : (tile_x += 1) {
            if (quad_budget == 0) {
                capped = true;
                break :outer;
            }

            // XOR low bit gives consistent alternating parity across negative and positive tiles.
            const is_white = ((tile_x ^ tile_y) & 1) == 0;
            command_buffer.pushRect(
                @floatFromInt(tile_x),
                @floatFromInt(tile_y),
                1.0,
                1.0,
                .{
                    .pivot_fraction_x = 0.0,
                    .pivot_fraction_y = 0.0,
                    .tint_srgb = if (is_white) fr.Color.white else fr.Color.black,
                },
            );
            quad_budget -= 1;
        }
    }

    return .{
        .visible_tile_count = visible_tile_count,
        .capped = capped,
    };
}

fn recreateSwapchain(
    vk_instance: fr.vk.InstanceWrapper,
    vk_device: fr.vk.DeviceWrapper,
    swapchain: *Swapchain,
    base_config: Swapchain.Config,
    drawable_size: fr.Platform.PixelSize,
) !bool {
    assert(swapchain.handle != .null);
    assert(drawable_size.width > 0);
    assert(drawable_size.height > 0);

    try vk_device.deviceWaitIdle(base_config.logical_device);

    var config = base_config;
    config.drawable_size = drawable_size;
    swapchain.recreate(vk_instance, vk_device, config) catch |err| switch (err) {
        error.ZeroSwapchainExtent => return false,
        else => return err,
    };

    swapchain.logSummary();
    assert(swapchain.handle != .null);
    return true;
}

fn renderQuadFrame(
    vk_device: fr.vk.DeviceWrapper,
    logical_device: fr.vk.Device,
    graphics_queue: fr.vk.Queue,
    present_queue: fr.vk.Queue,
    swapchain: *const Swapchain,
    quad_pipeline: *const QuadPipeline,
    frame: *const FrameSync,
    frontend_commands: *const fr.Renderer.CommandBuffer,
) !FrameOutcome {
    assert(swapchain.handle != .null);
    assert(swapchain.image_count > 0);
    assert(swapchain.surface_format.format == quad_pipeline.color_format);
    assert(quad_pipeline.handle != .null);
    assert(quad_pipeline.layout != .null);
    assert(frame.command_pool != .null);
    assert(frame.image_available != .null);
    assert(frame.in_flight_fence != .null);
    assert(frame.quad_buffer.handle != .null);

    const fence_wait = try vk_device.waitForFences(
        logical_device,
        &.{frame.in_flight_fence},
        .true,
        std.math.maxInt(u64),
    );
    assert(fence_wait == .success);

    // Acquire before resetting the fence: returning early on OutOfDateKHR must leave the fence
    // signaled so the next frame does not deadlock in waitForFences.
    const acquire = vk_device.acquireNextImageKHR(
        logical_device,
        swapchain.handle,
        std.math.maxInt(u64),
        frame.image_available,
        .null,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => return .{ .result = .recreate_swapchain, .quad_count = 0 },
        else => return err,
    };
    assert(acquire.result == .success or acquire.result == .suboptimal_khr);
    assert(acquire.image_index < swapchain.image_count);

    try vk_device.resetFences(logical_device, &.{frame.in_flight_fence});
    try vk_device.resetCommandPool(logical_device, frame.command_pool, .{});

    const image_index: usize = @intCast(acquire.image_index);
    const swapchain_image = swapchain.imageSlice()[image_index];
    const swapchain_image_view = swapchain.imageViewSlice()[image_index];
    const render_finished = swapchain.renderFinishedSlice()[image_index];

    const quad_count = try recordQuadCommands(
        vk_device,
        frame.command_buffer,
        swapchain_image,
        swapchain_image_view,
        swapchain.extent,
        quad_pipeline,
        &frame.quad_buffer,
        frontend_commands,
    );

    const wait_semaphores = [_]fr.vk.SemaphoreSubmitInfo{.{
        .semaphore = frame.image_available,
        .value = 0,
        .stage_mask = .{ .color_attachment_output = true },
        .device_index = 0,
    }};
    const command_buffer_infos = [_]fr.vk.CommandBufferSubmitInfo{.{
        .command_buffer = frame.command_buffer,
        .device_mask = 0,
    }};
    // Signal at all_commands so the final present-layout barrier (target_stage = none) completes
    // before the presentation engine reads the swapchain image.
    const signal_semaphores = [_]fr.vk.SemaphoreSubmitInfo{.{
        .semaphore = render_finished,
        .value = 0,
        .stage_mask = .{ .all_commands = true },
        .device_index = 0,
    }};
    const submit_info = fr.vk.SubmitInfo2{
        .wait_semaphore_info_count = wait_semaphores.len,
        .p_wait_semaphore_infos = &wait_semaphores,
        .command_buffer_info_count = command_buffer_infos.len,
        .p_command_buffer_infos = &command_buffer_infos,
        .signal_semaphore_info_count = signal_semaphores.len,
        .p_signal_semaphore_infos = &signal_semaphores,
    };
    try vk_device.queueSubmit2(graphics_queue, &.{submit_info}, frame.in_flight_fence);

    const present_wait_semaphores = [_]fr.vk.Semaphore{render_finished};
    const swapchains = [_]fr.vk.SwapchainKHR{swapchain.handle};
    const image_indices = [_]u32{acquire.image_index};
    const present_info = fr.vk.PresentInfoKHR{
        .wait_semaphore_count = present_wait_semaphores.len,
        .p_wait_semaphores = &present_wait_semaphores,
        .swapchain_count = swapchains.len,
        .p_swapchains = &swapchains,
        .p_image_indices = &image_indices,
        .p_results = null,
    };
    const present_result = vk_device.queuePresentKHR(
        present_queue,
        &present_info,
    ) catch |err| switch (err) {
        error.OutOfDateKHR => return .{ .result = .recreate_swapchain, .quad_count = quad_count },
        else => return err,
    };
    assert(present_result == .success or present_result == .suboptimal_khr);

    if (acquire.result == .suboptimal_khr or present_result == .suboptimal_khr) {
        return .{ .result = .recreate_swapchain, .quad_count = quad_count };
    }
    return .{ .result = .ok, .quad_count = quad_count };
}

fn initialClearColorLinear(commands: []const fr.Renderer.Command) [4]f32 {
    for (commands) |command| {
        if (command == .clear_screen) {
            const clear = command.clear_screen;
            return srgbColorToLinear(.{ .r = clear.r, .g = clear.g, .b = clear.b, .a = 1.0 });
        }
    }
    return .{ 0.0, 0.0, 0.0, 1.0 };
}

fn flushQuadBatch(
    vk_device: fr.vk.DeviceWrapper,
    command_buffer: fr.vk.CommandBuffer,
    quad_pipeline: *const QuadPipeline,
    active_view: fr.Renderer.View,
    extent: fr.vk.Extent2D,
    batch_start: u32,
    quad_count: u32,
) void {
    assert(quad_count >= batch_start);
    if (quad_count == batch_start) return;

    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(active_view.meters_per_pixel > 0.0);
    assert(std.math.isFinite(active_view.meters_per_pixel));
    assert(active_view.viewport != null);

    const viewport = active_view.viewport.?;
    const push_constants = QuadPushConstants{
        .camera_x = active_view.camera_x,
        .camera_y = active_view.camera_y,
        .meters_per_pixel = active_view.meters_per_pixel,
        .viewport_center_x = viewport.centerX(),
        .viewport_center_y = viewport.centerY(),
        .framebuffer_width = @floatFromInt(extent.width),
        .framebuffer_height = @floatFromInt(extent.height),
        .first_quad = batch_start,
    };
    vk_device.cmdPushConstants(
        command_buffer,
        quad_pipeline.layout,
        .{ .vertex = true },
        0,
        @sizeOf(QuadPushConstants),
        &push_constants,
    );
    vk_device.cmdDraw(command_buffer, quad_vertex_count, quad_count - batch_start, 0, 0);
}

fn recordQuadCommands(
    vk_device: fr.vk.DeviceWrapper,
    command_buffer: fr.vk.CommandBuffer,
    image: fr.vk.Image,
    image_view: fr.vk.ImageView,
    extent: fr.vk.Extent2D,
    quad_pipeline: *const QuadPipeline,
    quad_buffer: *const HostBuffer,
    frontend_commands: *const fr.Renderer.CommandBuffer,
) !u32 {
    assert(image != .null);
    assert(image_view != .null);
    assert(extent.width > 0);
    assert(extent.height > 0);
    assert(quad_pipeline.handle != .null);
    assert(quad_pipeline.layout != .null);
    assert(quad_buffer.handle != .null);

    const extent_width_u16: u16 = @intCast(extent.width);
    const extent_height_u16: u16 = @intCast(extent.height);
    const clear_color = initialClearColorLinear(frontend_commands.commands.items);
    const frame_quads = quad_buffer.mappedSlice(GpuQuad, quad_count_max);

    try vk_device.beginCommandBuffer(command_buffer, &.{
        .flags = .{ .one_time_submit = true },
    });

    // NOTE(adi): Everything before this layout change (from whatever to a layout optimal for
    // writing the colour attachment) must finish the `color_attachment_output` stage. This
    // effectively waits for the image to be available, because `acquireNextImageKHR` signals
    // `image_available` and `queueSubmit2` waits on it at `color_attachment_output`. Everything
    // after this barrier must not start `color_attachment_output` until this layout transition
    // finishes, and `target_access_mask` tells the GPU to invalidate the colour attachment cache.
    const to_color_barriers = [_]fr.vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
        .source_stage_mask = .{ .color_attachment_output = true },
        .source_access_mask = .{},
        .target_stage_mask = .{ .color_attachment_output = true },
        .target_access_mask = .{ .color_attachment_write = true },
        .old_layout = .undefined,
        .new_layout = .color_attachment_optimal,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_color_barriers.len,
        .p_image_memory_barriers = &to_color_barriers,
    });

    const color_attachments = [_]fr.vk.RenderingAttachmentInfo{.{
        .image_view = image_view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_view = .null,
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .store,
        .clear_value = .{ .color = .{ .float_32 = clear_color } },
    }};
    vk_device.cmdBeginRendering(command_buffer, &.{
        .render_area = .{
            .offset = .{ .x = 0, .y = 0 },
            .extent = extent,
        },
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = color_attachments.len,
        .p_color_attachments = &color_attachments,
    });

    // Keep the Vulkan viewport full-screen; `CommandBuffer.screenFromWorld` outputs full-target
    // pixel coordinates and `set_view` clips each view via dynamic scissor rectangles.
    const viewport = fr.vk.Viewport{
        .x = 0.0,
        .y = 0.0,
        .width = @floatFromInt(extent.width),
        .height = @floatFromInt(extent.height),
        .min_depth = 0.0,
        .max_depth = 1.0,
    };
    vk_device.cmdBindPipeline(command_buffer, .graphics, quad_pipeline.handle);
    vk_device.cmdSetViewport(command_buffer, 0, &.{viewport});

    const buffer_infos = [_]fr.vk.DescriptorBufferInfo{.{
        .buffer = quad_buffer.handle,
        .offset = 0,
        .range = quad_buffer.size_bytes,
    }};
    vk_device.cmdPushDescriptorSet(command_buffer, .graphics, quad_pipeline.layout, 0, &.{.{
        .dst_set = .null,
        .dst_binding = 0,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = .storage_buffer,
        .p_buffer_info = &buffer_infos,
    }});

    var active_view: ?fr.Renderer.View = null;
    var active_scissor_nonempty = false;
    var quad_count: u32 = 0;
    var batch_start: u32 = 0;

    for (frontend_commands.commands.items) |command| {
        switch (command) {
            .clear_screen => {},
            .set_view => |view| {
                if (active_view) |previous_view| {
                    flushQuadBatch(
                        vk_device,
                        command_buffer,
                        quad_pipeline,
                        previous_view,
                        extent,
                        batch_start,
                        quad_count,
                    );
                    batch_start = quad_count;
                }
                active_view = view;
                const view_rect = view.viewport orelse fr.Renderer.Rect{
                    .width = @intCast(extent_width_u16),
                    .height = @intCast(extent_height_u16),
                };
                const clipped = view_rect.clippedTo(extent_width_u16, extent_height_u16);
                active_scissor_nonempty = clipped.width > 0 and clipped.height > 0;
                if (active_scissor_nonempty) {
                    const scissor = fr.vk.Rect2D{
                        .offset = .{ .x = clipped.x, .y = clipped.y },
                        .extent = .{
                            .width = @intCast(clipped.width),
                            .height = @intCast(clipped.height),
                        },
                    };
                    vk_device.cmdSetScissor(command_buffer, 0, &.{scissor});
                }
            },
            .draw_rectangle => |draw| {
                if (!active_scissor_nonempty) continue;
                assert(active_view != null);
                if (quad_count >= quad_count_max) continue;

                const linear_color = srgbColorToLinear(draw.tint_srgb orelse fr.Color.magenta);
                frame_quads[@as(usize, quad_count)] = .{
                    .origin_x = draw.rectangle.origin_x,
                    .origin_y = draw.rectangle.origin_y,
                    .width = draw.rectangle.width,
                    .height = draw.rectangle.height,
                    .right_x = draw.rectangle.right_x,
                    .right_y = draw.rectangle.right_y,
                    .color_r = linear_color[0],
                    .color_g = linear_color[1],
                    .color_b = linear_color[2],
                    .color_a = linear_color[3],
                };
                quad_count += 1;
            },
            .draw_text => {},
        }
    }

    if (active_view) |final_view| {
        flushQuadBatch(
            vk_device,
            command_buffer,
            quad_pipeline,
            final_view,
            extent,
            batch_start,
            quad_count,
        );
    }

    vk_device.cmdEndRendering(command_buffer);

    // NOTE(adi): Everything before this barrier must finish the `color_attachment_output` stage
    // and flush the colour attachment cache before transitioning to a presentable layout. The
    // `target` masks are empty because no later command in this buffer touches the image;
    // `render_finished` (`.all_commands`) ensures the transition completes before presentation.
    const to_present_barriers = [_]fr.vk.ImageMemoryBarrier2{makeColorImageBarrier(image, .{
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
    return quad_count;
}

// @NOTE(adi): Vulkan Synchronization2 barrier mental model:
// 1. A barrier orders pipeline stages and syncs caches; for images it can also change layout
//    (how pixel memory is stored). Buffer barriers have no layout change.
// 2. `source_stage_mask`: commands recorded BEFORE this barrier must finish these stages before
//    commands recorded AFTER this barrier can enter `target_stage_mask`.
// 3. `target_stage_mask`: commands AFTER this barrier must not start these stages until
//    `source_stage_mask`, cache sync, and any layout transition finish (earlier stages like
//    `vertex_shader` can still run ahead if not included).
// 4. `source_access_mask`: which dirty writes to flush (commit) to GPU memory before the layout
//    change / next consumer (e.g., `transfer_write` after a copy, or `color_attachment_write`
//    before presenting). Empty when nothing prior wrote to the resource.
// 5. `target_access_mask`: which caches to invalidate before later commands read or write the
//    resource (e.g., `shader_sampled_read` for textures, `color_attachment_write` for rendering).
fn makeColorImageBarrier(
    image: fr.vk.Image,
    transition: ColorBarrierTransition,
) fr.vk.ImageMemoryBarrier2 {
    assert(image != .null);
    assert(transition.old_layout != transition.new_layout);

    return .{
        .src_stage_mask = transition.source_stage_mask,
        .src_access_mask = transition.source_access_mask,
        .dst_stage_mask = transition.target_stage_mask,
        .dst_access_mask = transition.target_access_mask,
        .old_layout = transition.old_layout,
        .new_layout = transition.new_layout,
        .src_queue_family_index = fr.vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = fr.vk.QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };
}

const FrameSync = struct {
    command_pool: fr.vk.CommandPool,
    command_buffer: fr.vk.CommandBuffer,
    image_available: fr.vk.Semaphore,
    in_flight_fence: fr.vk.Fence,
    quad_buffer: HostBuffer,

    const count_max: u32 = 2;

    const InitError =
        HostBuffer.InitError ||
        fr.vk.DeviceWrapper.CreateCommandPoolError ||
        fr.vk.DeviceWrapper.AllocateCommandBuffersError ||
        fr.vk.DeviceWrapper.CreateSemaphoreError ||
        fr.vk.DeviceWrapper.CreateFenceError;

    fn init(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        graphics_queue_family: u32,
        memory_properties: fr.vk.PhysicalDeviceMemoryProperties,
    ) InitError!FrameSync {
        // Reset the pool once per frame so transient command buffer memory is reclaimed in bulk.
        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{ .transient = true },
            .queue_family_index = graphics_queue_family,
        }, null);
        errdefer vk_device.destroyCommandPool(logical_device, command_pool, null);
        assert(command_pool != .null);

        var command_buffers: [1]fr.vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);
        const command_buffer = command_buffers[0];

        const image_available = try vk_device.createSemaphore(logical_device, &.{
            .flags = .{},
        }, null);
        errdefer vk_device.destroySemaphore(logical_device, image_available, null);
        assert(image_available != .null);

        // Start signaled so frame 0 does not deadlock on the initial waitForFences.
        const in_flight_fence = try vk_device.createFence(logical_device, &.{
            .flags = .{ .signaled = true },
        }, null);
        errdefer vk_device.destroyFence(logical_device, in_flight_fence, null);
        assert(in_flight_fence != .null);

        var quad_buffer = try HostBuffer.init(
            vk_device,
            logical_device,
            memory_properties,
            quad_buffer_size_bytes,
            .{ .storage_buffer = true },
        );
        errdefer quad_buffer.deinit(vk_device, logical_device);

        return .{
            .command_pool = command_pool,
            .command_buffer = command_buffer,
            .image_available = image_available,
            .in_flight_fence = in_flight_fence,
            .quad_buffer = quad_buffer,
        };
    }

    fn deinit(
        self: *FrameSync,
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
    ) void {
        assert(self.command_pool != .null);
        assert(self.image_available != .null);
        assert(self.in_flight_fence != .null);
        assert(self.quad_buffer.handle != .null);

        self.quad_buffer.deinit(vk_device, logical_device);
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
        assert(self.quad_buffer.handle == .null);
    }

    fn initAll(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        graphics_queue_family: u32,
        memory_properties: fr.vk.PhysicalDeviceMemoryProperties,
    ) InitError![count_max]FrameSync {
        comptime assert(count_max > 0);

        var frames: [count_max]FrameSync = undefined;
        var frame_count_initialized: u32 = 0;
        errdefer deinitSlice(
            vk_device,
            logical_device,
            frames[0..@as(usize, frame_count_initialized)],
        );

        for (&frames) |*frame| {
            frame.* = try init(
                vk_device,
                logical_device,
                graphics_queue_family,
                memory_properties,
            );
            frame_count_initialized += 1;
        }

        assert(frame_count_initialized == count_max);
        return frames;
    }

    fn deinitAll(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        frames: *[count_max]FrameSync,
    ) void {
        deinitSlice(vk_device, logical_device, frames);
    }

    fn deinitSlice(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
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

const SurfaceSupport = struct {
    capabilities: fr.vk.SurfaceCapabilitiesKHR,
    surface_formats: [surface_format_count_max]fr.vk.SurfaceFormatKHR,
    surface_format_count: u32,
    present_modes: [present_mode_count_max]fr.vk.PresentModeKHR,
    present_mode_count: u32,

    const surface_format_count_max: u32 = 64;
    const present_mode_count_max: u32 = 16;

    const QueryError =
        error{ NoSurfaceFormats, NoPresentModes } ||
        fr.vk.InstanceWrapper.GetPhysicalDeviceSurfaceCapabilitiesKHRError ||
        fr.vk.InstanceWrapper.GetPhysicalDeviceSurfaceFormatsKHRError ||
        fr.vk.InstanceWrapper.GetPhysicalDeviceSurfacePresentModesKHRError;

    fn query(
        vk_instance: fr.vk.InstanceWrapper,
        physical_device: fr.vk.PhysicalDevice,
        surface: fr.vk.SurfaceKHR,
    ) QueryError!SurfaceSupport {
        assert(surface != .null);

        const capabilities = try vk_instance.getPhysicalDeviceSurfaceCapabilitiesKHR(
            physical_device,
            surface,
        );

        var surface_format_count_available: u32 = 0;
        var result = try vk_instance.getPhysicalDeviceSurfaceFormatsKHR(
            physical_device,
            surface,
            &surface_format_count_available,
            null,
        );
        assert(result == .success);
        if (surface_format_count_available == 0) return error.NoSurfaceFormats;

        var surface_formats: [surface_format_count_max]fr.vk.SurfaceFormatKHR = undefined;
        var surface_format_count: u32 = @min(
            surface_format_count_available,
            surface_format_count_max,
        );
        result = try vk_instance.getPhysicalDeviceSurfaceFormatsKHR(
            physical_device,
            surface,
            &surface_format_count,
            &surface_formats,
        );
        assert(result == .success or result == .incomplete);
        assert(surface_format_count > 0);
        assert(surface_format_count <= surface_format_count_max);

        var present_mode_count_available: u32 = 0;
        result = try vk_instance.getPhysicalDeviceSurfacePresentModesKHR(
            physical_device,
            surface,
            &present_mode_count_available,
            null,
        );
        assert(result == .success);
        if (present_mode_count_available == 0) return error.NoPresentModes;

        var present_modes: [present_mode_count_max]fr.vk.PresentModeKHR = undefined;
        var present_mode_count: u32 = @min(
            present_mode_count_available,
            present_mode_count_max,
        );
        result = try vk_instance.getPhysicalDeviceSurfacePresentModesKHR(
            physical_device,
            surface,
            &present_mode_count,
            &present_modes,
        );
        assert(result == .success or result == .incomplete);
        assert(present_mode_count > 0);
        assert(present_mode_count <= present_mode_count_max);

        return .{
            .capabilities = capabilities,
            .surface_formats = surface_formats,
            .surface_format_count = surface_format_count,
            .present_modes = present_modes,
            .present_mode_count = present_mode_count,
        };
    }

    fn formatSlice(self: *const SurfaceSupport) []const fr.vk.SurfaceFormatKHR {
        assert(self.surface_format_count > 0);
        assert(self.surface_format_count <= surface_format_count_max);
        return self.surface_formats[0..@as(usize, self.surface_format_count)];
    }

    fn presentModeSlice(self: *const SurfaceSupport) []const fr.vk.PresentModeKHR {
        assert(self.present_mode_count > 0);
        assert(self.present_mode_count <= present_mode_count_max);
        return self.present_modes[0..@as(usize, self.present_mode_count)];
    }

    fn logDetails(self: *const SurfaceSupport) void {
        assert(self.surface_format_count > 0);
        assert(self.present_mode_count > 0);

        std.log.info(
            "Surface: extent={d}x{d}, images={d}..{d}",
            .{
                self.capabilities.current_extent.width,
                self.capabilities.current_extent.height,
                self.capabilities.min_image_count,
                self.capabilities.max_image_count,
            },
        );

        for (self.formatSlice(), 0..) |surface_format, index| {
            std.log.info(
                "    Format[{d}]: {t} ({t})",
                .{ index, surface_format.format, surface_format.color_space },
            );
        }

        for (self.presentModeSlice(), 0..) |present_mode, index| {
            std.log.info("    PresentMode[{d}]: {t}", .{ index, present_mode });
        }
    }
};

const Swapchain = struct {
    handle: fr.vk.SwapchainKHR = .null,
    surface_format: fr.vk.SurfaceFormatKHR = .{
        .format = .undefined,
        .color_space = .srgb_nonlinear_khr,
    },
    present_mode: fr.vk.PresentModeKHR = .fifo_khr,
    extent: fr.vk.Extent2D = .{ .width = 0, .height = 0 },
    image_count: u32 = 0,
    images: [image_count_max]fr.vk.Image = @splat(.null),
    image_views: [image_count_max]fr.vk.ImageView = @splat(.null),
    render_finished: [image_count_max]fr.vk.Semaphore = @splat(.null),

    const image_count_max: u32 = 8;

    const Config = struct {
        physical_device: fr.vk.PhysicalDevice,
        logical_device: fr.vk.Device,
        surface: fr.vk.SurfaceKHR,
        graphics_queue_family: u32,
        present_queue_family: u32,
        drawable_size: fr.Platform.PixelSize,
        preferred_present_mode: fr.vk.PresentModeKHR = .fifo_khr,
        image_usage: fr.vk.ImageUsageFlags = .{ .color_attachment = true },
    };

    const InitError =
        error{
            ZeroSwapchainExtent,
            UnsupportedSwapchainImageUsage,
            UnsupportedSwapchainArrayLayers,
            UnsupportedCompositeAlpha,
            NoSwapchainImages,
            TooManySwapchainImages,
        } ||
        SurfaceSupport.QueryError ||
        fr.vk.DeviceWrapper.CreateSwapchainKHRError ||
        fr.vk.DeviceWrapper.GetSwapchainImagesKHRError ||
        fr.vk.DeviceWrapper.CreateImageViewError ||
        fr.vk.DeviceWrapper.CreateSemaphoreError;

    fn init(
        vk_instance: fr.vk.InstanceWrapper,
        vk_device: fr.vk.DeviceWrapper,
        config: Config,
    ) InitError!Swapchain {
        return create(vk_instance, vk_device, config, .null);
    }

    /// Rebuilds the swapchain after resize or suboptimal/out-of-date presentation.
    /// Caller must ensure all GPU work referencing the old swapchain has finished first.
    /// If creation fails after `createSwapchainKHR`, the old handle is retired by Vulkan
    /// but remains owned by `self` so `deinit` still destroys it cleanly.
    fn recreate(
        self: *Swapchain,
        vk_instance: fr.vk.InstanceWrapper,
        vk_device: fr.vk.DeviceWrapper,
        config: Config,
    ) InitError!void {
        assert(self.handle != .null);
        assert(self.image_count > 0);

        const replacement = try create(vk_instance, vk_device, config, self.handle);
        self.deinit(vk_device, config.logical_device);
        self.* = replacement;

        assert(self.handle != .null);
        assert(self.image_count > 0);
    }

    fn deinit(
        self: *Swapchain,
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);

        destroySemaphores(
            vk_device,
            logical_device,
            self.render_finished[0..@as(usize, self.image_count)],
        );
        destroyImageViews(
            vk_device,
            logical_device,
            self.image_views[0..@as(usize, self.image_count)],
        );
        vk_device.destroySwapchainKHR(logical_device, self.handle, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.image_count == 0);
        assert(self.render_finished[0] == .null);
    }

    fn imageSlice(self: *const Swapchain) []const fr.vk.Image {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.images[0..@as(usize, self.image_count)];
    }

    fn imageViewSlice(self: *const Swapchain) []const fr.vk.ImageView {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.image_views[0..@as(usize, self.image_count)];
    }

    fn renderFinishedSlice(self: *const Swapchain) []const fr.vk.Semaphore {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.render_finished[0..@as(usize, self.image_count)];
    }

    fn logSummary(self: *const Swapchain) void {
        assert(self.handle != .null);
        assert(self.image_count > 0);

        std.log.info(
            "Swapchain: format={t} ({t}), present_mode={t}, extent={d}x{d}, images={d}",
            .{
                self.surface_format.format,
                self.surface_format.color_space,
                self.present_mode,
                self.extent.width,
                self.extent.height,
                self.image_count,
            },
        );
    }

    fn create(
        vk_instance: fr.vk.InstanceWrapper,
        vk_device: fr.vk.DeviceWrapper,
        config: Config,
        old_swapchain: fr.vk.SwapchainKHR,
    ) InitError!Swapchain {
        assert(config.surface != .null);
        assert(config.image_usage.toInt() != 0);

        const surface_support = try SurfaceSupport.query(
            vk_instance,
            config.physical_device,
            config.surface,
        );

        const capabilities = surface_support.capabilities;

        if (!capabilities.supported_usage_flags.contains(config.image_usage)) {
            return error.UnsupportedSwapchainImageUsage;
        }
        if (capabilities.max_image_array_layers < 1) {
            return error.UnsupportedSwapchainArrayLayers;
        }

        const surface_format = chooseSurfaceFormat(surface_support.formatSlice());
        const present_mode = choosePresentMode(
            surface_support.presentModeSlice(),
            config.preferred_present_mode,
        );
        const requested_image_count = try chooseImageCount(capabilities);
        const extent = try chooseExtent(capabilities, config.drawable_size);
        const composite_alpha = try chooseCompositeAlpha(capabilities.supported_composite_alpha);

        const shared_queue_family = config.graphics_queue_family == config.present_queue_family;
        const queue_family_indices = [_]u32{
            config.graphics_queue_family,
            config.present_queue_family,
        };
        const image_sharing_mode: fr.vk.SharingMode = if (shared_queue_family)
            .exclusive
        else
            .concurrent;

        const create_info = fr.vk.SwapchainCreateInfoKHR{
            .surface = config.surface,
            .min_image_count = requested_image_count,
            .image_format = surface_format.format,
            .image_color_space = surface_format.color_space,
            .image_extent = extent,
            .image_array_layers = 1,
            .image_usage = config.image_usage,
            .image_sharing_mode = image_sharing_mode,
            .queue_family_index_count = if (shared_queue_family) 0 else queue_family_indices.len,
            .p_queue_family_indices = if (shared_queue_family) null else &queue_family_indices,
            .pre_transform = capabilities.current_transform,
            .composite_alpha = composite_alpha,
            .present_mode = present_mode,
            .clipped = .true,
            .old_swapchain = old_swapchain,
        };

        const handle = try vk_device.createSwapchainKHR(
            config.logical_device,
            &create_info,
            null,
        );
        errdefer vk_device.destroySwapchainKHR(config.logical_device, handle, null);

        var image_count: u32 = 0;
        var result = try vk_device.getSwapchainImagesKHR(
            config.logical_device,
            handle,
            &image_count,
            null,
        );
        assert(result == .success);
        if (image_count == 0) return error.NoSwapchainImages;
        if (image_count > image_count_max) return error.TooManySwapchainImages;

        var images: [image_count_max]fr.vk.Image = @splat(.null);
        var image_count_written: u32 = image_count;
        result = try vk_device.getSwapchainImagesKHR(
            config.logical_device,
            handle,
            &image_count_written,
            &images,
        );
        assert(result == .success);
        assert(image_count_written == image_count);

        var image_views: [image_count_max]fr.vk.ImageView = @splat(.null);
        var view_count_created: u32 = 0;
        errdefer destroyImageViews(
            vk_device,
            config.logical_device,
            image_views[0..@as(usize, view_count_created)],
        );

        for (0..@as(usize, image_count)) |image_index| {
            const image = images[image_index];
            assert(image != .null);

            const view_create_info = fr.vk.ImageViewCreateInfo{
                .image = image,
                .view_type = .@"2d",
                .format = surface_format.format,
                .components = .{
                    .r = .identity,
                    .g = .identity,
                    .b = .identity,
                    .a = .identity,
                },
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = 0,
                    .level_count = 1,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
            };

            const view = try vk_device.createImageView(
                config.logical_device,
                &view_create_info,
                null,
            );
            assert(view != .null);
            image_views[image_index] = view;
            view_count_created += 1;
        }

        // Index render-finished semaphores per swapchain image so recreation and presentation
        // never reuse a semaphore that the presentation engine is still waiting on.
        var render_finished: [image_count_max]fr.vk.Semaphore = @splat(.null);
        var semaphore_count_created: u32 = 0;
        errdefer destroySemaphores(
            vk_device,
            config.logical_device,
            render_finished[0..@as(usize, semaphore_count_created)],
        );

        const semaphore_create_info = fr.vk.SemaphoreCreateInfo{
            .flags = .{},
        };
        for (0..@as(usize, image_count)) |image_index| {
            const semaphore = try vk_device.createSemaphore(
                config.logical_device,
                &semaphore_create_info,
                null,
            );
            assert(semaphore != .null);
            render_finished[image_index] = semaphore;
            semaphore_count_created += 1;
        }

        assert(handle != .null);
        assert(view_count_created == image_count);
        assert(semaphore_count_created == image_count);
        assert(extent.width > 0);
        assert(extent.height > 0);

        return .{
            .handle = handle,
            .surface_format = surface_format,
            .present_mode = present_mode,
            .extent = extent,
            .image_count = image_count,
            .images = images,
            .image_views = image_views,
            .render_finished = render_finished,
        };
    }

    fn destroyImageViews(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        image_views: []fr.vk.ImageView,
    ) void {
        assert(image_views.len <= image_count_max);

        var index: u32 = @intCast(image_views.len);
        while (index > 0) {
            index -= 1;
            const view = image_views[@as(usize, index)];
            assert(view != .null);
            vk_device.destroyImageView(logical_device, view, null);
            image_views[@as(usize, index)] = .null;
        }
    }

    fn destroySemaphores(
        vk_device: fr.vk.DeviceWrapper,
        logical_device: fr.vk.Device,
        semaphores: []fr.vk.Semaphore,
    ) void {
        assert(semaphores.len <= image_count_max);

        var semaphore_index: u32 = @intCast(semaphores.len);
        while (semaphore_index > 0) {
            semaphore_index -= 1;
            const semaphore = semaphores[@as(usize, semaphore_index)];
            assert(semaphore != .null);
            vk_device.destroySemaphore(logical_device, semaphore, null);
            semaphores[@as(usize, semaphore_index)] = .null;
            assert(semaphores[@as(usize, semaphore_index)] == .null);
        }
    }

    fn chooseSurfaceFormat(
        surface_formats: []const fr.vk.SurfaceFormatKHR,
    ) fr.vk.SurfaceFormatKHR {
        assert(surface_formats.len > 0);

        // Prefer hardware-encoded sRGB output so linear shader math and alpha blending convert
        // automatically.
        // TODO(hdr): When adding bloom, SSGI, or emissive HDR lighting, render the scene into an
        // offscreen `r16g16b16a16_sfloat` color target (`color_attachment` + `sampled`) and
        // tone-map into the swapchain. Keep `_srgb` for a fragment-shader tone-map + linear UI
        // pass, or switch to `_unorm` if a compute shader writes directly to the swapchain.
        var rgba_srgb_fallback: ?fr.vk.SurfaceFormatKHR = null;
        for (surface_formats) |candidate| {
            if (candidate.color_space != .srgb_nonlinear_khr) continue;
            if (candidate.format == .b8g8r8a8_srgb) {
                return candidate;
            }
            if (candidate.format == .r8g8b8a8_srgb and rgba_srgb_fallback == null) {
                rgba_srgb_fallback = candidate;
            }
        }
        if (rgba_srgb_fallback) |fallback| {
            assert(fallback.format == .r8g8b8a8_srgb);
            return fallback;
        }

        assert(surface_formats[0].format != .undefined);
        return surface_formats[0];
    }

    fn choosePresentMode(
        present_modes: []const fr.vk.PresentModeKHR,
        preferred_present_mode: fr.vk.PresentModeKHR,
    ) fr.vk.PresentModeKHR {
        assert(present_modes.len > 0);

        var fifo_supported = false;
        for (present_modes) |candidate| {
            if (candidate == preferred_present_mode) return candidate;
            if (candidate == .fifo_khr) fifo_supported = true;
        }

        // The Vulkan specification guarantees FIFO presentation on every swapchain surface.
        assert(fifo_supported);
        return .fifo_khr;
    }

    fn chooseImageCount(
        capabilities: fr.vk.SurfaceCapabilitiesKHR,
    ) error{TooManySwapchainImages}!u32 {
        assert(capabilities.min_image_count > 0);
        if (capabilities.max_image_count > 0) {
            assert(capabilities.min_image_count <= capabilities.max_image_count);
        }
        if (capabilities.min_image_count > image_count_max) {
            return error.TooManySwapchainImages;
        }

        // Request one image beyond the minimum to avoid stalling on the display compositor.
        var image_count: u32 = capabilities.min_image_count +| 1;
        if (capabilities.max_image_count > 0) {
            image_count = @min(image_count, capabilities.max_image_count);
        }
        image_count = @min(image_count, image_count_max);

        assert(image_count >= capabilities.min_image_count);
        assert(image_count <= image_count_max);
        return image_count;
    }

    fn chooseExtent(
        capabilities: fr.vk.SurfaceCapabilitiesKHR,
        drawable_size: fr.Platform.PixelSize,
    ) error{ZeroSwapchainExtent}!fr.vk.Extent2D {
        assert(capabilities.min_image_extent.width <= capabilities.max_image_extent.width);
        assert(capabilities.min_image_extent.height <= capabilities.max_image_extent.height);

        const special_extent = std.math.maxInt(u32);
        const current_extent = capabilities.current_extent;
        const extent: fr.vk.Extent2D = if (current_extent.width != special_extent) blk: {
            assert(current_extent.height != special_extent);
            break :blk current_extent;
        } else .{
            .width = std.math.clamp(
                @as(u32, drawable_size.width),
                capabilities.min_image_extent.width,
                capabilities.max_image_extent.width,
            ),
            .height = std.math.clamp(
                @as(u32, drawable_size.height),
                capabilities.min_image_extent.height,
                capabilities.max_image_extent.height,
            ),
        };

        if (extent.width == 0 or extent.height == 0) return error.ZeroSwapchainExtent;
        assert(extent.width > 0);
        assert(extent.height > 0);
        return extent;
    }

    fn chooseCompositeAlpha(
        supported: fr.vk.CompositeAlphaFlagsKHR,
    ) error{UnsupportedCompositeAlpha}!fr.vk.CompositeAlphaFlagsKHR {
        const candidates = [_]fr.vk.CompositeAlphaFlagsKHR{
            .{ .opaque_khr = true },
            .{ .inherit_khr = true },
            .{ .pre_multiplied_khr = true },
            .{ .post_multiplied_khr = true },
        };
        for (candidates) |candidate| {
            if (supported.contains(candidate)) {
                assert(candidate.toInt() != 0);
                return candidate;
            }
        }
        return error.UnsupportedCompositeAlpha;
    }
};

const SelectedDevice = struct {
    handle: fr.vk.PhysicalDevice,
    graphics_queue_family: u32,
    present_queue_family: u32,
    supports_compute_on_graphics_queue: bool,
    supports_device_local_host_visible: bool,
    properties: fr.vk.PhysicalDeviceProperties,
    driver_properties: fr.vk.PhysicalDeviceDriverProperties,
    score: u32,
};

const QueueSelection = struct {
    graphics_family: u32,
    present_family: u32,
    supports_compute: bool,
};

const required_device_extensions = [_][*:0]const u8{
    fr.vk.device_extensions.khr_swapchain.name,
};

fn selectPhysicalDevice(
    vk_instance: fr.vk.InstanceWrapper,
    instance: fr.vk.Instance,
    surface: fr.vk.SurfaceKHR,
) !SelectedDevice {
    assert(surface != .null);

    var device_count: u32 = 0;
    var result = try vk_instance.enumeratePhysicalDevices(instance, &device_count, null);
    assert(result == .success);
    if (device_count == 0) return error.NoPhysicalDevicesFound;

    var device_buffer: [16]fr.vk.PhysicalDevice = undefined;
    if (device_count > device_buffer.len) return error.TooManyPhysicalDevices;
    var written: u32 = device_count;
    result = try vk_instance.enumeratePhysicalDevices(instance, &written, &device_buffer);
    assert(result == .success);
    assert(written == device_count);

    var best_device: ?SelectedDevice = null;
    for (device_buffer[0..written]) |physical_device| {
        const candidate = try evaluatePhysicalDevice(vk_instance, physical_device, surface) orelse
            continue;
        if (best_device == null or candidate.score > best_device.?.score) {
            best_device = candidate;
        }
    }

    const selected = best_device orelse return error.NoSuitablePhysicalDevice;
    assert(selected.score >= 100);
    return selected;
}

fn evaluatePhysicalDevice(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
    surface: fr.vk.SurfaceKHR,
) !?SelectedDevice {
    assert(surface != .null);

    var driver_properties: fr.vk.PhysicalDeviceDriverProperties = .{
        .driver_id = undefined,
        .driver_name = undefined,
        .driver_info = undefined,
        .conformance_version = undefined,
    };
    var properties2: fr.vk.PhysicalDeviceProperties2 = .{
        .p_next = &driver_properties,
        .properties = undefined,
    };
    vk_instance.getPhysicalDeviceProperties2(physical_device, &properties2);

    const properties = properties2.properties;
    const device_name = std.mem.sliceTo(&properties.device_name, 0);
    const driver_name = std.mem.sliceTo(&driver_properties.driver_name, 0);
    const driver_info = std.mem.sliceTo(&driver_properties.driver_info, 0);
    const api_version: fr.vk.Version = @bitCast(properties.api_version);

    std.log.info("Candidate GPU [{d}]: {s}", .{ properties.device_id, device_name });
    std.log.info(
        "    API: {d}.{d}.{d}, Type: {t}, Driver: {s} ({t}) [{s}]",
        .{
            api_version.major,
            api_version.minor,
            api_version.patch,
            properties.device_type,
            driver_name,
            driver_properties.driver_id,
            driver_info,
        },
    );

    if (properties.api_version < fr.vk.API_VERSION_1_4.toU32()) {
        std.log.info("    Skipped: requires Vulkan 1.4 or newer", .{});
        return null;
    }

    if (!supportsRequiredVulkan14Features(vk_instance, physical_device)) {
        std.log.info("    Skipped: missing required Vulkan 1.4 core features", .{});
        return null;
    }

    if (!try hasRequiredDeviceExtensions(
        vk_instance,
        physical_device,
        &required_device_extensions,
    )) {
        std.log.info("    Skipped: missing required device extensions", .{});
        return null;
    }

    const queues = try selectQueueFamilies(vk_instance, physical_device, surface) orelse {
        std.log.info("    Skipped: missing graphics or present queue family", .{});
        return null;
    };

    if (!try hasSwapchainSupport(vk_instance, physical_device, surface)) {
        std.log.info("    Skipped: swapchain has no surface formats or present modes", .{});
        return null;
    }

    const supports_device_local_host_visible = supportsDeviceLocalHostVisibleMemory(
        vk_instance,
        physical_device,
    );
    const score = scorePhysicalDevice(
        properties,
        driver_properties,
        queues,
        supports_device_local_host_visible,
    );
    std.log.info("    Qualified with score {d}", .{score});

    return .{
        .handle = physical_device,
        .graphics_queue_family = queues.graphics_family,
        .present_queue_family = queues.present_family,
        .supports_compute_on_graphics_queue = queues.supports_compute,
        .supports_device_local_host_visible = supports_device_local_host_visible,
        .properties = properties,
        .driver_properties = driver_properties,
        .score = score,
    };
}

fn supportsRequiredVulkan14Features(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
) bool {
    var features_14: fr.vk.PhysicalDeviceVulkan14Features = .{};
    var features_13: fr.vk.PhysicalDeviceVulkan13Features = .{ .p_next = &features_14 };
    var features_12: fr.vk.PhysicalDeviceVulkan12Features = .{ .p_next = &features_13 };
    var features_11: fr.vk.PhysicalDeviceVulkan11Features = .{ .p_next = &features_12 };
    var features2: fr.vk.PhysicalDeviceFeatures2 = .{
        .p_next = &features_11,
        .features = .{},
    };
    vk_instance.getPhysicalDeviceFeatures2(physical_device, &features2);

    const has_shader_draw_parameters = features_11.shader_draw_parameters == .true;
    const has_scalar_block_layout = features_12.scalar_block_layout == .true;
    const has_dynamic_rendering = features_13.dynamic_rendering == .true;
    const has_synchronization_2 = features_13.synchronization_2 == .true;
    const has_push_descriptor = features_14.push_descriptor == .true;
    std.log.debug(
        "    Vulkan 1.4 features: shader_draw_parameters={}, scalar_block_layout={}, " ++
            "dynamic_rendering={}, synchronization_2={}, push_descriptor={}",
        .{
            has_shader_draw_parameters,
            has_scalar_block_layout,
            has_dynamic_rendering,
            has_synchronization_2,
            has_push_descriptor,
        },
    );

    return has_shader_draw_parameters and
        has_scalar_block_layout and
        has_dynamic_rendering and
        has_synchronization_2 and
        has_push_descriptor;
}

fn hasRequiredDeviceExtensions(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
    requested_extensions: []const [*:0]const u8,
) !bool {
    assert(requested_extensions.len > 0);

    var extension_count: u32 = 0;
    var result = try vk_instance.enumerateDeviceExtensionProperties(
        physical_device,
        null,
        &extension_count,
        null,
    );
    assert(result == .success);

    // Desktop Vulkan drivers routinely expose 200+ device extensions.
    var extension_buffer: [512]fr.vk.ExtensionProperties = undefined;
    if (extension_count > extension_buffer.len) return error.TooManyDeviceExtensions;
    var written: u32 = extension_count;
    result = try vk_instance.enumerateDeviceExtensionProperties(
        physical_device,
        null,
        &written,
        &extension_buffer,
    );
    assert(result == .success);
    assert(written == extension_count);

    const available_extensions = extension_buffer[0..written];
    search: for (requested_extensions) |requested_name| {
        const requested_slice = std.mem.sliceTo(requested_name, 0);
        for (available_extensions) |available| {
            const available_slice = std.mem.sliceTo(&available.extension_name, 0);
            if (std.mem.eql(u8, requested_slice, available_slice)) {
                continue :search;
            }
        }
        std.log.debug("    Missing device extension: {s}", .{requested_slice});
        return false;
    }

    return true;
}

fn selectQueueFamilies(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
    surface: fr.vk.SurfaceKHR,
) !?QueueSelection {
    assert(surface != .null);

    var family_count: u32 = 0;
    vk_instance.getPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, null);
    if (family_count == 0) return null;

    var family_buffer: [32]fr.vk.QueueFamilyProperties = undefined;
    if (family_count > family_buffer.len) return error.TooManyQueueFamilies;
    var written: u32 = family_count;
    vk_instance.getPhysicalDeviceQueueFamilyProperties(
        physical_device,
        &written,
        &family_buffer,
    );
    assert(written == family_count);

    // Prefer a single family that handles graphics, present, and compute so swapchain images
    // stay in exclusive sharing mode with no queue-family ownership transfers.
    var combined_family: ?u32 = null;
    var combined_has_compute = false;
    var fallback_graphics: ?u32 = null;
    var fallback_present: ?u32 = null;

    for (family_buffer[0..written], 0..) |family, index| {
        const family_index: u32 = @intCast(index);
        if (family.queue_count == 0) continue;

        const has_graphics = family.queue_flags.graphics;
        const has_compute = family.queue_flags.compute;
        const has_transfer = family.queue_flags.transfer;
        const has_present = (try vk_instance.getPhysicalDeviceSurfaceSupportKHR(
            physical_device,
            family_index,
            surface,
        )) == .true;

        std.log.debug(
            "    Queue family[{d}]: count={d} graphics={} compute={} transfer={} present={}",
            .{
                family_index,
                family.queue_count,
                has_graphics,
                has_compute,
                has_transfer,
                has_present,
            },
        );

        if (has_graphics and has_present) {
            if (combined_family == null or (has_compute and !combined_has_compute)) {
                combined_family = family_index;
                combined_has_compute = has_compute;
            }
        }
        if (has_graphics and fallback_graphics == null) {
            fallback_graphics = family_index;
        }
        if (has_present and fallback_present == null) {
            fallback_present = family_index;
        }
    }

    if (combined_family) |family_index| {
        return .{
            .graphics_family = family_index,
            .present_family = family_index,
            .supports_compute = combined_has_compute,
        };
    }

    if (fallback_graphics) |graphics_family| {
        if (fallback_present) |present_family| {
            return .{
                .graphics_family = graphics_family,
                .present_family = present_family,
                .supports_compute = family_buffer[graphics_family].queue_flags.compute,
            };
        }
    }

    return null;
}

fn hasSwapchainSupport(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
    surface: fr.vk.SurfaceKHR,
) !bool {
    assert(surface != .null);

    var format_count: u32 = 0;
    var result = try vk_instance.getPhysicalDeviceSurfaceFormatsKHR(
        physical_device,
        surface,
        &format_count,
        null,
    );
    assert(result == .success);
    if (format_count == 0) return false;

    var present_mode_count: u32 = 0;
    result = try vk_instance.getPhysicalDeviceSurfacePresentModesKHR(
        physical_device,
        surface,
        &present_mode_count,
        null,
    );
    assert(result == .success);
    return present_mode_count > 0;
}

fn supportsDeviceLocalHostVisibleMemory(
    vk_instance: fr.vk.InstanceWrapper,
    physical_device: fr.vk.PhysicalDevice,
) bool {
    const memory_properties = vk_instance.getPhysicalDeviceMemoryProperties(physical_device);
    assert(memory_properties.memory_type_count <= memory_properties.memory_types.len);

    for (memory_properties.memory_types[0..memory_properties.memory_type_count]) |memory_type| {
        if (memory_type.property_flags.device_local and memory_type.property_flags.host_visible) {
            return true;
        }
    }
    return false;
}

fn scorePhysicalDevice(
    properties: fr.vk.PhysicalDeviceProperties,
    driver_properties: fr.vk.PhysicalDeviceDriverProperties,
    queues: QueueSelection,
    supports_device_local_host_visible: bool,
) u32 {
    var score: u32 = 100;

    // Prefer discrete GPUs on desktop multi-GPU systems without rejecting Apple Silicon or iGPUs.
    score += switch (properties.device_type) {
        .discrete_gpu => 1000,
        .integrated_gpu => 200,
        .virtual_gpu => 50,
        .cpu => 10,
        else => 0,
    };

    // On Apple Silicon, prefer the conformant KosmicKrisp driver when both ICDs are exposed.
    if (builtin.os.tag == .macos and driver_properties.driver_id == .mesa_kosmickrisp) {
        score += 500;
    }

    if (queues.graphics_family == queues.present_family) score += 100;
    if (queues.supports_compute) score += 50;
    if (supports_device_local_host_visible) score += 25;

    assert(score >= 100);
    return score;
}

fn logSelectedDevice(selected: SelectedDevice) void {
    const device_name = std.mem.sliceTo(&selected.properties.device_name, 0);
    const driver_name = std.mem.sliceTo(&selected.driver_properties.driver_name, 0);
    const shared_queue = selected.graphics_queue_family == selected.present_queue_family;

    std.log.info(
        "Selected GPU: {s} ({s}, score={d})",
        .{ device_name, driver_name, selected.score },
    );
    std.log.info(
        "    Queues: graphics={d}, present={d} (shared={}), compute_on_graphics={}",
        .{
            selected.graphics_queue_family,
            selected.present_queue_family,
            shared_queue,
            selected.supports_compute_on_graphics_queue,
        },
    );
    std.log.info(
        "    Memory: device_local_host_visible={}",
        .{selected.supports_device_local_host_visible},
    );
}

fn debugUtilsMessengerCallbackEXT(
    message_severity: fr.vk.DebugUtilsMessageSeverityFlagsEXT,
    message_types: fr.vk.DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: ?*const fr.vk.DebugUtilsMessengerCallbackDataEXT,
    p_user_data: ?*anyopaque,
) callconv(fr.vk.vulkan_call_conv) fr.vk.Bool32 {
    _ = message_types; // autofix
    _ = p_user_data; // autofix
    if (message_severity.error_ext) {
        std.log.err("{s}", .{p_callback_data.?.p_message.?});
        return .false;
    }
    if (message_severity.warning_ext) {
        std.log.warn("{s}", .{p_callback_data.?.p_message.?});
        return .false;
    }
    if (message_severity.info_ext) {
        std.log.info("{s}", .{p_callback_data.?.p_message.?});
        return .false;
    }
    if (message_severity.verbose_ext) {
        std.log.debug("{s}", .{p_callback_data.?.p_message.?});
        return .false;
    }
    return .false;
}

const ValidateRequestedLayerAndExtensionError =
    fr.vk.BaseWrapper.EnumerateInstanceExtensionPropertiesError ||
    fr.vk.BaseWrapper.EnumerateInstanceLayerPropertiesError;

fn validateRequestedLayersAndExtensions(
    vk_base: fr.vk.BaseWrapper,
    requested_layers: []const [*:0]const u8,
    requested_extensions: []const [*:0]const u8,
) ValidateRequestedLayerAndExtensionError!bool {
    var buffer_layers: [64]fr.vk.LayerProperties = undefined;
    const layers = try enumerateLayers(vk_base, &buffer_layers);

    search: for (requested_layers) |layer_name| {
        for (layers) |layer| {
            const name: []const u8 = std.mem.sliceTo(&layer.layer_name, 0);
            if (std.mem.eql(u8, std.mem.sliceTo(layer_name, 0), name)) {
                std.log.debug("Layer found: {s}", .{name});
                continue :search;
            }
        }
        std.log.err("Could not find Layer: {s}", .{layer_name});
        return false;
    }

    var buffer_extensions: [64]fr.vk.ExtensionProperties = undefined;
    const extensions = try enumerateExtensions(vk_base, null, &buffer_extensions);

    search: for (requested_extensions) |extension_name| {
        for (extensions) |extension| {
            const name: []const u8 = std.mem.sliceTo(&extension.extension_name, 0);
            if (std.mem.eql(u8, std.mem.sliceTo(extension_name, 0), name)) {
                std.log.debug("Extension found: {s}", .{name});
                continue :search;
            }
        }
        std.log.err("Could not find extension: {s}", .{extension_name});
        return false;
    }

    return true;
}

fn enumerateExtensions(
    vk_base: fr.vk.BaseWrapper,
    name: ?[*:0]const u8,
    extensions: []fr.vk.ExtensionProperties,
) fr.vk.BaseWrapper.EnumerateInstanceExtensionPropertiesError![]fr.vk.ExtensionProperties {
    var count: u32 = 0;
    var result = try vk_base.enumerateInstanceExtensionProperties(name, &count, null);
    std.debug.assert(result == .success);
    var written = @min(extensions.len, count);
    result = try vk_base.enumerateInstanceExtensionProperties(name, &written, extensions.ptr);
    std.debug.assert(result == .success);
    if (builtin.mode == .debug) {
        for (extensions[0..written], 0..) |extension, index| {
            const extension_name: []const u8 = std.mem.sliceTo(&extension.extension_name, 0);
            std.log.debug("Extension[{d}]: {s}", .{ index, extension_name });
        }
    }
    return extensions[0..written];
}

fn enumerateLayers(
    vk_base: fr.vk.BaseWrapper,
    layers: []fr.vk.LayerProperties,
) fr.vk.BaseWrapper.EnumerateInstanceLayerPropertiesError![]fr.vk.LayerProperties {
    var count: u32 = 0;
    var result = try vk_base.enumerateInstanceLayerProperties(&count, null);
    std.debug.assert(result == .success);
    var written = @min(layers.len, count);
    result = try vk_base.enumerateInstanceLayerProperties(&written, layers.ptr);
    std.debug.assert(result == .success);
    if (builtin.mode == .debug) {
        for (layers[0..written], 0..) |layer, index| {
            const layer_name: []const u8 = std.mem.sliceTo(&layer.layer_name, 0);
            std.log.debug("Layer[{d}]: {s}", .{ index, layer_name });
        }
    }
    return layers[0..written];
}
