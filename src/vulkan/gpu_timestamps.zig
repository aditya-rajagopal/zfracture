const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Renderer = @import("../renderer.zig");
const GPUPassTimings3D = Renderer.GPUPassTimings3D;
const Device = @import("device.zig");

/// What the GPU had just finished when it wrote a timestamp. Every 3D pass is named after its
/// `GPUPassTimings3D` field without the `_ns` suffix, so a new pass needs that field, an entry
/// here, and one `write` call.
pub const Mark = enum {
    /// Nothing: a command buffer is starting. The time since the previous mark is idle time
    /// (waiting for the swapchain), so it counts towards no pass.
    begin,
    /// A command buffer without pass marks: its time only counts towards the total.
    end,
    shadow,
    mesh,
    hiz,
    point_lights,
    gi_trace,
    gi_gather,
    gi_upsample,
    bloom,
    tonemap_hud,
};

/// Every mark once, plus `.begin` and `.end` again for a 3D frame's second command buffer.
pub const mark_count_max: u32 = std.enums.values(Mark).len + 2;

pub const GPUTimings = struct {
    /// Sum over command buffers from `.begin` to the last mark, so idle time is left out.
    work_ns: u64,
    pass_timings_3d: ?GPUPassTimings3D,
};

/// Timestamps written by one frame, in order: query `n` belongs to `marks[n]`. A pass that does
/// not run writes nothing and reads back as 0 ns. Do not write placeholder timestamps for skipped
/// passes: Metal drops timings after four compute timestamps in a row.
pub const GPUTimestamps = struct {
    /// `.null` turns every method into a no-op.
    query_pool: vk.QueryPool = .null,
    /// Whether `write` does anything. Without it only whole command buffers are timed.
    passes_enabled: bool = false,
    marks: [mark_count_max]Mark = undefined,
    mark_count: u32 = 0,

    /// Call right after beginning each command buffer. Command buffers must be submitted in the
    /// order they call this, because the first one resets the queries for all of them.
    pub fn begin(
        self: *GPUTimestamps,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
    ) void {
        if (self.query_pool == .null) return;
        if (self.mark_count == 0) {
            vk_device.cmdResetQueryPool(command_buffer, self.query_pool, 0, mark_count_max);
        }
        self.append(vk_device, command_buffer, .begin);
    }

    /// Call right before ending each command buffer. Adds a timestamp only if no pass wrote one,
    /// because the last pass already marks the end.
    pub fn end(
        self: *GPUTimestamps,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
    ) void {
        if (self.query_pool == .null) return;
        assert(self.mark_count > 0);
        if (self.marks[@as(usize, self.mark_count - 1)] != .begin) return;
        self.append(vk_device, command_buffer, .end);
    }

    /// Call right after recording the pass `mark` names.
    pub fn write(
        self: *GPUTimestamps,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
        mark: Mark,
    ) void {
        if (self.query_pool == .null) return;
        if (!self.passes_enabled) return;
        assert(mark != .begin);
        assert(mark != .end);
        self.append(vk_device, command_buffer, mark);
    }

    fn append(
        self: *GPUTimestamps,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
        mark: Mark,
    ) void {
        assert(self.query_pool != .null);
        assert(self.mark_count < mark_count_max);
        assert(self.mark_count > 0 or mark == .begin);
        vk_device.cmdWriteTimestamp2(
            command_buffer,
            .{ .all_commands = true },
            self.query_pool,
            self.mark_count,
        );
        self.marks[@as(usize, self.mark_count)] = mark;
        self.mark_count += 1;
    }

    /// Reads the timings back without waiting. Returns `null` when nothing was written or the
    /// results are unavailable. The frame's fence must have signaled.
    pub fn read(self: *const GPUTimestamps, device: *const Device) ?GPUTimings {
        if (self.mark_count == 0) return null;
        assert(self.query_pool != .null);
        assert(self.mark_count <= mark_count_max);
        assert(device.supportsGpuTimestamps());

        const QueryResult = extern struct { ticks: u64, available: u64 };
        var results: [mark_count_max]QueryResult = undefined;
        const query_result = device.vk_device.getQueryPoolResults(
            device.logical_device,
            self.query_pool,
            0,
            self.mark_count,
            @as(usize, self.mark_count) * @sizeOf(QueryResult),
            &results,
            @sizeOf(QueryResult),
            .{ .@"64" = true, .with_availability = true },
        ) catch return null;
        if (query_result != .success) return null;

        const mark_count: usize = self.mark_count;
        var ticks: [mark_count_max]u64 = undefined;
        for (results[0..mark_count], ticks[0..mark_count]) |result, *tick| {
            if (result.available == 0) return null;
            tick.* = result.ticks;
        }

        const period_ns = device.selected_device.properties.limits.timestamp_period;
        if (!std.math.isFinite(period_ns) or period_ns <= 0.0) return null;
        const clock: TickClock = .{
            .valid_bits = @min(device.selected_device.graphics_timestamp_valid_bits, 64),
            .period_ns = period_ns,
        };
        return timingsFromTicks(self.marks[0..mark_count], ticks[0..mark_count], clock);
    }
};

const TickClock = struct {
    /// Counter width; ticks wrap around past it.
    valid_bits: u32,
    period_ns: f64,

    fn elapsedNs(self: TickClock, start_ticks: u64, end_ticks: u64) u64 {
        assert(self.valid_bits > 0);
        assert(self.valid_bits <= 64);
        assert(self.period_ns > 0.0);
        const mask = @as(u64, std.math.maxInt(u64)) >> @intCast(64 - self.valid_bits);
        const half_range = @as(u64, 1) << @intCast(self.valid_bits - 1);
        const delta_ticks = (end_ticks -% start_ticks) & mask;
        // Timestamps can jitter slightly backwards, which would otherwise wrap to a huge delta.
        if (delta_ticks >= half_range) return 0;
        // Saturates, so a huge delta cannot overflow the conversion.
        return std.math.lossyCast(u64, @as(f64, @floatFromInt(delta_ticks)) * self.period_ns);
    }
};

fn timingsFromTicks(marks: []const Mark, ticks: []const u64, clock: TickClock) GPUTimings {
    assert(marks.len >= 2);
    assert(marks.len == ticks.len);
    assert(marks[0] == .begin);

    var passes: GPUPassTimings3D = .{};
    var work_ns: u64 = 0;
    var command_buffer_ns: u64 = 0;
    var command_buffer_begin_ticks = ticks[0];
    for (marks[1..], ticks[0 .. ticks.len - 1], ticks[1..]) |mark, start_ticks, end_ticks| {
        const pass_ns: *u64 = switch (mark) {
            .begin => {
                work_ns +|= command_buffer_ns;
                command_buffer_ns = 0;
                command_buffer_begin_ticks = end_ticks;
                continue;
            },
            .end => {
                command_buffer_ns = clock.elapsedNs(command_buffer_begin_ticks, end_ticks);
                continue;
            },
            inline else => |pass| &@field(passes, @tagName(pass) ++ "_ns"),
        };
        pass_ns.* +|= clock.elapsedNs(start_ticks, end_ticks);
        command_buffer_ns = clock.elapsedNs(command_buffer_begin_ticks, end_ticks);
    }
    return .{
        .work_ns = work_ns +| command_buffer_ns,
        .pass_timings_3d = if (marks[1] == .end) null else passes,
    };
}

test "timingsFromTicks times every pass and leaves out the wait between command buffers" {
    const marks = [_]Mark{
        .begin,       .shadow, .mesh,  .hiz,         .point_lights, .gi_trace, .gi_gather,
        .gi_upsample, .bloom,  .begin, .tonemap_hud,
    };
    const ticks = [_]u64{ 100, 101, 103, 106, 110, 115, 121, 128, 136, 9000, 9009 };
    const timings = timingsFromTicks(&marks, &ticks, .{ .valid_bits = 64, .period_ns = 2.0 });
    try std.testing.expectEqual(@as(u64, (36 + 9) * 2), timings.work_ns);
    try std.testing.expectEqual(GPUPassTimings3D{
        .shadow_ns = 2,
        .mesh_ns = 4,
        .hiz_ns = 6,
        .point_lights_ns = 8,
        .gi_trace_ns = 10,
        .gi_gather_ns = 12,
        .gi_upsample_ns = 14,
        .bloom_ns = 16,
        .tonemap_hud_ns = 18,
    }, timings.pass_timings_3d.?);
}

test "timingsFromTicks reports 0 ns for passes that did not run" {
    const marks = [_]Mark{ .begin, .shadow, .mesh, .hiz, .bloom, .begin, .tonemap_hud };
    const ticks = [_]u64{ 0, 1, 3, 6, 10, 50, 55 };
    const timings = timingsFromTicks(&marks, &ticks, .{ .valid_bits = 64, .period_ns = 1.0 });
    try std.testing.expectEqual(@as(u64, 15), timings.work_ns);
    try std.testing.expectEqual(GPUPassTimings3D{
        .shadow_ns = 1,
        .mesh_ns = 2,
        .hiz_ns = 3,
        .bloom_ns = 4,
        .tonemap_hud_ns = 5,
    }, timings.pass_timings_3d.?);
}

test "timingsFromTicks reports only the total when passes were not timed" {
    const marks = [_]Mark{ .begin, .end, .begin, .end };
    const ticks = [_]u64{ 0, 10, 50, 55 };
    const timings = timingsFromTicks(&marks, &ticks, .{ .valid_bits = 64, .period_ns = 1.0 });
    try std.testing.expectEqual(@as(u64, 15), timings.work_ns);
    try std.testing.expectEqual(@as(?GPUPassTimings3D, null), timings.pass_timings_3d);
}

test "timingsFromTicks handles counter wraparound and backwards jitter" {
    const clock: TickClock = .{ .valid_bits = 32, .period_ns = 1.0 };
    const marks = [_]Mark{ .begin, .end };
    const wrapped = timingsFromTicks(&marks, &.{ std.math.maxInt(u32) - 4, 5 }, clock);
    try std.testing.expectEqual(@as(u64, 10), wrapped.work_ns);

    const backwards = timingsFromTicks(&marks, &.{ 1000, 998 }, clock);
    try std.testing.expectEqual(@as(u64, 0), backwards.work_ns);
}
