//! GPU copy of a `HeightMap`: one `r16_sfloat` image whose mips are the map's levels.

const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Device = @import("device.zig");
const HeightMap = @import("../height_map.zig");
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const HostBuffer = resources.HostBuffer;
const TransferContext = resources.TransferContext;
const makeImageBarrier = resources.makeImageBarrier;

const Self = @This();

image: GPUImage,
origin_xz: [2]f32,
texel_size_meters: f32,

pub const format: vk.Format = .r16_sfloat;

pub const InitError =
    GPUImage.InitError ||
    HostBuffer.InitError ||
    TransferContext.Error;

/// Blocks until the GPU has copied every level.
pub fn init(
    device: *const Device,
    transfer: *TransferContext,
    height_map: *const HeightMap,
) InitError!Self {
    assert(height_map.levels_ready);
    assert(height_map.heights.len == @as(usize, height_map.texelCount()));
    assert(height_map.texel_size_meters > 0.0);

    var image = try GPUImage.init(device, .{
        .width = height_map.extent_x,
        .height = height_map.extent_z,
        .mip_levels = HeightMap.level_count,
        .format = format,
        .usage = .{ .transfer_dst = true, .sampled = true },
    });
    errdefer image.deinit(device);

    const height_bytes = std.mem.sliceAsBytes(height_map.heights);
    var staging_buffer = try HostBuffer.init(
        device,
        height_bytes.len,
        .{ .transfer_src = true },
        .prefer_host_local,
    );
    defer staging_buffer.deinit(device);
    @memcpy(staging_buffer.mappedSlice(u8, @intCast(height_bytes.len)), height_bytes);

    const command_buffer = try transfer.begin(device);
    errdefer transfer.cancel();
    recordCopy(device, command_buffer, &image, &staging_buffer, height_map);
    try transfer.submitAndWait(device);

    image.logSummary("Scenery height map");
    return .{
        .image = image,
        .origin_xz = .{ height_map.origin_x, height_map.origin_z },
        .texel_size_meters = height_map.texel_size_meters,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    self.image.deinit(device);
    self.* = undefined;
}

fn recordCopy(
    device: *const Device,
    command_buffer: vk.CommandBuffer,
    image: *const GPUImage,
    staging_buffer: *const HostBuffer,
    height_map: *const HeightMap,
) void {
    const all_levels: resources.ImageSubresource = .{
        .base_mip_level = 0,
        .level_count = HeightMap.level_count,
    };
    const before_copy = [_]vk.ImageMemoryBarrier2{makeImageBarrier(image.image, all_levels, .{
        .source_stage_mask = .{},
        .source_access_mask = .{},
        .target_stage_mask = .{ .copy = true },
        .target_access_mask = .{ .transfer_write = true },
        .old_layout = .undefined,
        .new_layout = .transfer_dst_optimal,
    })};
    device.vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = before_copy.len,
        .p_image_memory_barriers = &before_copy,
    });

    var regions: [HeightMap.level_count]vk.BufferImageCopy = undefined;
    for (&regions, 0..) |*region, level_index| {
        const level: u32 = @intCast(level_index);
        const shift: u5 = @intCast(level);
        const offset_texels =
            HeightMap.levelOffset(height_map.extent_x, height_map.extent_z, level);
        region.* = .{
            .buffer_offset = @as(vk.DeviceSize, offset_texels) * @sizeOf(f16),
            .buffer_row_length = 0, // Tightly packed rows.
            .buffer_image_height = 0,
            .image_subresource = .{
                .aspect_mask = .{ .color = true },
                .mip_level = level,
                .base_array_layer = 0,
                .layer_count = 1,
            },
            .image_offset = .{ .x = 0, .y = 0, .z = 0 },
            .image_extent = .{
                .width = height_map.extent_x >> shift,
                .height = height_map.extent_z >> shift,
                .depth = 1,
            },
        };
    }
    device.vk_device.cmdCopyBufferToImage(
        command_buffer,
        staging_buffer.handle,
        image.image,
        .transfer_dst_optimal,
        &regions,
    );

    const after_copy = [_]vk.ImageMemoryBarrier2{makeImageBarrier(image.image, all_levels, .{
        .source_stage_mask = .{ .copy = true },
        .source_access_mask = .{ .transfer_write = true },
        .target_stage_mask = .{ .compute_shader = true },
        .target_access_mask = .{ .shader_sampled_read = true },
        .old_layout = .transfer_dst_optimal,
        .new_layout = .shader_read_only_optimal,
    })};
    device.vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = after_copy.len,
        .p_image_memory_barriers = &after_copy,
    });
}
