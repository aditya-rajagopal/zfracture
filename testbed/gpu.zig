const std = @import("std");
const assert = std.debug.assert;

const fr = @import("fracture");

const quad_count_max: u32 = 131_072;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    var platform: fr.Platform = .empty;
    try platform.init(.{ .title = "GPU testbed", .width = 1280, .height = 720 });
    defer platform.deinit();

    var renderer: fr.VulkanRenderer = undefined;
    try renderer.init(gpa, .{
        .common = .{
            .missing_texture_color = .magenta,
            .draw_count_max = quad_count_max,
        },
        .platform = &platform,
        .application_name = "gpu-testbed",
    });
    defer renderer.deinit(gpa);

    const paving_handle = renderer.loadTexturePremultipliedSRGB(
        io,
        gpa,
        arena.allocator(),
        "assets/textures/paving2.png",
    );
    assert(paving_handle != .missing_texture);
    const paving_size = renderer.textureSizePremultipliedSRGB(paving_handle) orelse
        return error.MissingPavingTexture;

    const monogram = fr.Renderer.monogram;
    const font_handle = try renderer.createTexturePremultipliedSRGB(gpa, .{
        .width = monogram.width,
        .height = monogram.height,
        .pixels = &monogram.pixels,
    });

    std.log.info(
        "Controls: ESDF pan camera, scroll wheel zoom, Alt+Enter fullscreen, Esc quit",
        .{},
    );
    platform.setCursorHidden(false);
    platform.showWindow();

    const animation_start = std.Io.Clock.awake.now(io);
    const minimized_poll_duration: std.Io.Duration = .fromNanoseconds(
        @divTrunc(std.time.ns_per_s, 60),
    );
    const stats_log_interval_ns: i96 = @divTrunc(std.time.ns_per_s, 2);
    var input_state: CameraInput = .{};
    var camera: WorldCamera = .{};
    var last_frame_timestamp = animation_start;
    var last_stats_log_timestamp = last_frame_timestamp;
    var last_logged_quad_count: u32 = std.math.maxInt(u32);

    while (true) {
        _ = arena.reset(.retain_capacity);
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
        }
        camera.update(input_state, input.scroll_steps, delta_time_seconds);

        const live_size = platform.drawableSize();
        if (live_size.width == 0 or live_size.height == 0) {
            // The window is minimized or collapsed; wait for restore without busy-spinning.
            if (!try paceMinimizedFrame(&platform, io, frame_start, minimized_poll_duration)) {
                break;
            }
            continue;
        }

        const elapsed_ns = animation_start.durationTo(frame_start).nanoseconds;
        const background_srgb: fr.Color = .{ .r = 0.12, .g = 0.12, .b = 0.14, .a = 1.0 };
        const commands = renderer.beginDrawing2D(background_srgb, camera.view());
        const scene_stats = recordCheckerboardScene(
            commands,
            camera,
            paving_handle,
            paving_size,
            font_handle,
            renderer.lastFrameStats(),
            elapsed_ns,
        );
        const report = renderer.endDrawing2D(arena.allocator(), commands);
        if (report.dropped_quad_count > 0 or report.dropped_text_byte_count > 0) {
            std.log.warn(
                "Frame capacity exceeded (quads={d}, text_bytes={d})",
                .{ report.dropped_quad_count, report.dropped_text_byte_count },
            );
        }

        const draw_stats = renderer.lastFrameStats();
        const stats_due = last_stats_log_timestamp.durationTo(now).nanoseconds >=
            stats_log_interval_ns;
        if (draw_stats.quad_count != last_logged_quad_count and
            (last_logged_quad_count == std.math.maxInt(u32) or stats_due))
        {
            const pixels_per_tile: f32 = 1.0 / camera.meters_per_pixel;
            std.log.info(
                "Quads drawn: {d}, draws: {d} (visible_tiles={d}, {d:.1} px/tile, capped={})",
                .{
                    draw_stats.quad_count,
                    draw_stats.draw_call_count,
                    scene_stats.visible_tile_count,
                    pixels_per_tile,
                    scene_stats.capped,
                },
            );
            last_logged_quad_count = draw_stats.quad_count;
            last_stats_log_timestamp = now;
        }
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

fn recordCheckerboardScene(
    command_buffer: *fr.Renderer.CommandBuffer,
    camera: WorldCamera,
    paving_handle: fr.TexturePremultipliedSRGB,
    paving_size: fr.Renderer.TextureSize,
    font_handle: fr.TexturePremultipliedSRGB,
    previous_stats: fr.Renderer.DrawStats,
    elapsed_ns: i96,
) SceneStats {
    assert(command_buffer.width > 0);
    assert(command_buffer.height > 0);
    assert(paving_handle != .missing_texture);
    assert(font_handle != .missing_texture);
    assert(paving_size.width >= 2);
    assert(paving_size.height >= 2);
    assert(elapsed_ns >= 0);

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

    const command_slots_free = command_buffer.remainingCommandCapacity();
    const total_quad_budget: u32 = @intCast(@min(@as(usize, quad_count_max), command_slots_free));

    // Reserve quad and command budget for showcase quads plus the screen-space Monogram HUD
    // (one text command expands into one quad per non-space glyph during recording).
    const showcase_quad_count: u32 = 6;
    const hud_quad_reserve: u32 = 512;
    const reserved_quad_count: u32 = showcase_quad_count + hud_quad_reserve;
    var quad_budget: u32 = total_quad_budget -| reserved_quad_count;
    var visible_tile_count: u64 = 0;
    var capped = false;

    if (min_tile_x < max_tile_x and min_tile_y < max_tile_y) {
        const columns: u64 = @intCast(@as(i64, max_tile_x) - @as(i64, min_tile_x));
        const rows: u64 = @intCast(@as(i64, max_tile_y) - @as(i64, min_tile_y));
        visible_tile_count = columns * rows;

        var tile_y: i32 = min_tile_y;
        outer: while (tile_y < max_tile_y) : (tile_y += 1) {
            var tile_x: i32 = min_tile_x;
            while (tile_x < max_tile_x) : (tile_x += 1) {
                if (quad_budget == 0) {
                    capped = true;
                    break :outer;
                }

                // XOR low bit alternates parity consistently across negative and positive tiles.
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
    }

    if (total_quad_budget >= reserved_quad_count) {
        const rotation_period_ns: i96 = 8 * std.time.ns_per_s;
        const phase_ns = @mod(elapsed_ns, rotation_period_ns);
        const angle_radians: f32 = (@as(f32, @floatFromInt(phase_ns)) /
            @as(f32, @floatFromInt(rotation_period_ns))) * std.math.tau;
        const half_width: i32 = @intCast(@divTrunc(paving_size.width, 2));
        const half_height: i32 = @intCast(@divTrunc(paving_size.height, 2));

        // Top row: rotating bilinear quad, nearest quad, and UV-cropped sub-region.
        command_buffer.pushRect(-3.0, 0.0, 2.5, 2.5, .{
            .angle_radians = angle_radians,
            .texture = paving_handle,
            .filter = .bilinear,
        });
        command_buffer.pushRect(0.0, 0.0, 2.5, 2.5, .{
            .texture = paving_handle,
            .filter = .nearest,
        });
        command_buffer.pushRect(3.0, 0.0, 2.5, 2.5, .{
            .texture = paving_handle,
            .source_rect = .{
                .x = 0,
                .y = 0,
                .width = half_width,
                .height = half_height,
            },
            .filter = .bilinear,
        });

        // Bottom row (overlapping top row): translucent solid tint, translucent textured tint,
        // and missing-texture fallback (must ignore source_rect and draw full-UV magenta).
        command_buffer.pushRect(-2.2, 1.6, 2.2, 2.2, .{
            .tint_srgb = .{ .r = 0.902, .g = 0.161, .b = 0.216, .a = 0.5 },
        });
        command_buffer.pushRect(0.8, 1.6, 2.2, 2.2, .{
            .texture = paving_handle,
            .tint_srgb = .{ .r = 1.0, .g = 0.855, .b = 0.494, .a = 0.6 },
            .filter = .bilinear,
        });
        command_buffer.pushRect(3.4, 1.6, 1.8, 1.8, .{
            .texture = .missing_texture,
            .source_rect = .{
                .x = 16,
                .y = 16,
                .width = 32,
                .height = 32,
            },
            .filter = .nearest,
        });

        recordHudOverlay(
            command_buffer,
            command_buffer.width,
            command_buffer.height,
            camera,
            font_handle,
            previous_stats,
            capped,
        );
    }

    return .{
        .visible_tile_count = visible_tile_count,
        .capped = capped,
    };
}

fn recordHudOverlay(
    command_buffer: *fr.Renderer.CommandBuffer,
    screen_width: u16,
    screen_height: u16,
    camera: WorldCamera,
    font_handle: fr.TexturePremultipliedSRGB,
    stats: fr.Renderer.DrawStats,
    capped: bool,
) void {
    assert(screen_width > 0);
    assert(screen_height > 0);
    assert(font_handle != .missing_texture);

    const hud_margin: i32 = 16;
    const hud_padding: i32 = 12;
    const panel_width_max: i32 = 540;
    const available_width: i32 = @as(i32, screen_width) - hud_margin * 2;
    const available_height: i32 = @as(i32, screen_height) - hud_margin * 2;
    if (available_width <= hud_padding * 2 or available_height <= hud_padding * 2) return;

    const panel_width: i32 = @min(panel_width_max, available_width);
    const text_width: f32 = @floatFromInt(panel_width - hud_padding * 2);

    const title_text = "zfracture Vulkan 1.4 - Phase 5";
    const title_config: fr.Renderer.TextConfig = .{
        .scale = 2,
        .width = text_width,
        .mode = .clip,
        .tint_srgb = fr.Color.light_yellow,
    };

    const pixels_per_tile: f32 = 1.0 / camera.meters_per_pixel;
    var stats_buffer: [160]u8 = undefined;
    const stats_text = std.fmt.bufPrint(
        &stats_buffer,
        "Quads: {d}  Draws: {d}  Scale: {d:.1} px/tile{s}",
        .{
            stats.quad_count,
            stats.draw_call_count,
            pixels_per_tile,
            if (capped) " (capped)" else "",
        },
    ) catch "Quads: ?  Draws: ?";
    const stats_config: fr.Renderer.TextConfig = .{
        .scale = 2,
        .width = text_width,
        .mode = .wrap,
        .tint_srgb = fr.Color.white,
    };

    const body_text =
        "ESDF pan | Scroll zoom | Alt+Enter fullscreen | Esc quit\n" ++
        "Monogram wrap test: the quick brown fox jumps over the lazy dog.";
    const body_config: fr.Renderer.TextConfig = .{
        .scale = 2,
        .width = text_width,
        .mode = .wrap,
        .tint_srgb = fr.Color.light_grey,
    };

    const title_size = fr.Renderer.measureText(title_text, title_config);
    const stats_size = fr.Renderer.measureText(stats_text, stats_config);
    const body_size = fr.Renderer.measureText(body_text, body_config);
    const line_gap: f32 = 6.0;
    const content_height: f32 = title_size.height + line_gap + stats_size.height +
        line_gap + body_size.height;
    assert(std.math.isFinite(content_height));
    assert(content_height >= 0.0);
    const content_height_pixels: i32 = @intFromFloat(@ceil(content_height));
    const panel_height_desired: i32 = content_height_pixels + hud_padding * 2;
    const panel_height: i32 = @min(panel_height_desired, available_height);

    // Use the HUD panel itself as the view's viewport so dynamic scissor clipping is exercised
    // alongside screen-space pixel coordinates (`meters_per_pixel = 1`, `camera = center`).
    const panel_rect: fr.Renderer.Rect = .{
        .x = hud_margin,
        .y = hud_margin,
        .width = panel_width,
        .height = panel_height,
    };
    command_buffer.pushView(.{
        .meters_per_pixel = 1.0,
        .camera_x = panel_rect.centerX(),
        .camera_y = panel_rect.centerY(),
        .viewport = panel_rect,
    });

    command_buffer.pushRect(
        @floatFromInt(panel_rect.x),
        @floatFromInt(panel_rect.y),
        @floatFromInt(panel_rect.width),
        @floatFromInt(panel_rect.height),
        .{
            .pivot_fraction_x = 0.0,
            .pivot_fraction_y = 0.0,
            .tint_srgb = .{ .r = 0.04, .g = 0.04, .b = 0.06, .a = 0.78 },
        },
    );

    const text_x: f32 = @floatFromInt(panel_rect.x + hud_padding);
    var text_y: f32 = @floatFromInt(panel_rect.y + hud_padding);
    command_buffer.pushText(text_x, text_y, title_text, font_handle, title_config);
    text_y += title_size.height + line_gap;
    command_buffer.pushText(text_x, text_y, stats_text, font_handle, stats_config);
    text_y += stats_size.height + line_gap;
    command_buffer.pushText(text_x, text_y, body_text, font_handle, body_config);
}
