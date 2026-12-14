const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Color = @import("../types.zig").Color;
const Renderer = @import("../renderer.zig");

pub const HostBuffer = struct {
    handle: vk.Buffer = .null,
    memory: vk.DeviceMemory = .null,
    size_bytes: vk.DeviceSize = 0,
    mapped: ?[*]u8 = null,
    memory_type_index: u32 = 0,
    is_device_local: bool = false,

    pub const InitError =
        error{ NoSuitableMemoryType, FailedToMapBufferMemory } ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError ||
        vk.DeviceWrapper.MapMemoryError;

    pub const MemoryPreference = enum {
        /// Per-frame shader-read buffers (quad SSBO): prefer `device_local | host_visible |
        /// host_coherent` (Apple Silicon unified memory and desktop BAR/ReBAR), falling back to
        /// system RAM (`host_visible | host_coherent`).
        prefer_device_local,
        /// Transfer staging (`transfer_src`): prefer system RAM (`host_visible | host_coherent`
        /// without `device_local`) so uploads stay out of the scarce 256 MiB PCIe BAR heap on
        /// discrete GPUs, falling back to unified memory on Apple Silicon / integrated GPUs.
        prefer_host_local,
    };

    const MemoryChoice = struct {
        index: u32,
        is_device_local: bool,
    };

    /// Allocates a persistently mapped host-visible coherent buffer with the requested heap
    /// placement preference.
    pub fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        size_bytes: vk.DeviceSize,
        usage: vk.BufferUsageFlags,
        preference: MemoryPreference,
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
            preference,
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

    pub fn deinit(
        self: *HostBuffer,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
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

    pub fn mappedSlice(self: *const HostBuffer, comptime T: type, count: u32) []T {
        assert(self.handle != .null);
        assert(self.mapped != null);
        assert(@as(vk.DeviceSize, count) * @sizeOf(T) <= self.size_bytes);

        const raw_bytes = self.mapped.?;
        assert(@intFromPtr(raw_bytes) % @alignOf(T) == 0);
        const typed: [*]T = @ptrCast(@alignCast(raw_bytes));
        return typed[0..@as(usize, count)];
    }

    pub fn logSummary(self: *const HostBuffer, label: []const u8) void {
        assert(self.handle != .null);
        assert(self.size_bytes > 0);
        const size_kib = @divCeil(self.size_bytes, 1024);
        std.log.info(
            "{s}: {d} KiB (memory_type={d}, device_local={})",
            .{ label, size_kib, self.memory_type_index, self.is_device_local },
        );
    }

    fn findHostVisibleMemoryType(
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        memory_type_bits: u32,
        preference: MemoryPreference,
    ) error{NoSuitableMemoryType}!MemoryChoice {
        assert(memory_properties.memory_type_count <= memory_properties.memory_types.len);
        assert(memory_type_bits != 0);

        const required: vk.MemoryPropertyFlags = .{
            .host_visible = true,
            .host_coherent = true,
        };
        const want_device_local = preference == .prefer_device_local;

        var fallback: ?MemoryChoice = null;
        for (0..@as(usize, memory_properties.memory_type_count)) |index| {
            const type_index: u32 = @intCast(index);
            const bit_mask = @as(u32, 1) << @as(u5, @intCast(type_index));
            if ((memory_type_bits & bit_mask) == 0) continue;

            const flags = memory_properties.memory_types[index].property_flags;
            if (!flags.contains(required)) continue;

            const is_device_local = flags.device_local;
            if (is_device_local == want_device_local) {
                return .{ .index = type_index, .is_device_local = is_device_local };
            }
            if (fallback == null) {
                fallback = .{ .index = type_index, .is_device_local = is_device_local };
            }
        }

        if (fallback) |choice| {
            assert(choice.is_device_local != want_device_local);
            return choice;
        }
        return error.NoSuitableMemoryType;
    }
};

pub const GpuTexture = struct {
    image: vk.Image = .null,
    memory: vk.DeviceMemory = .null,
    view: vk.ImageView = .null,
    width: u32 = 0,
    height: u32 = 0,
    format: vk.Format = .undefined,
    memory_type_index: u32 = 0,

    const bytes_per_pixel: u32 = 4;

    pub const CreateError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateImageError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindImageMemoryError ||
        vk.DeviceWrapper.CreateImageViewError;

    /// Allocates a device-local optimal-tiling 2D sRGB texture and its image view.
    pub fn create(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
    ) CreateError!GpuTexture {
        assert(width > 0);
        assert(height > 0);

        const format: vk.Format = .b8g8r8a8_srgb;
        const image = try vk_device.createImage(logical_device, &.{
            .image_type = .@"2d",
            .format = format,
            .extent = .{ .width = width, .height = height, .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{ .transfer_dst = true, .sampled = true },
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vk_device.destroyImage(logical_device, image, null);
        assert(image != .null);

        const requirements = vk_device.getImageMemoryRequirements(logical_device, image);
        assert(requirements.size >= @as(vk.DeviceSize, width) * height * bytes_per_pixel);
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
            .width = width,
            .height = height,
            .format = format,
            .memory_type_index = memory_type_index,
        };
    }

    pub fn free(
        self: *GpuTexture,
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
    }

    /// Records the buffer-to-image copy from `staging_buffer`. Caller must already have
    /// transitioned `self.image` to `.transfer_dst_optimal` and transition it for sampling after.
    pub fn upload(
        self: *const GpuTexture,
        vk_device: vk.DeviceWrapper,
        command_buffer: vk.CommandBuffer,
        staging_buffer: *const HostBuffer,
    ) void {
        assert(self.image != .null);
        assert(self.width > 0);
        assert(self.height > 0);
        assert(staging_buffer.handle != .null);
        assert(staging_buffer.size_bytes >= self.sizeBytes());

        const copy_region = vk.BufferImageCopy{
            .buffer_offset = 0,
            .buffer_row_length = 0, // Tightly packed rows.
            .buffer_image_height = 0, // Tightly packed image height.
            .image_subresource = .{
                .aspect_mask = .{ .color = true },
                .mip_level = 0,
                .base_array_layer = 0,
                .layer_count = 1,
            },
            .image_offset = .{ .x = 0, .y = 0, .z = 0 },
            .image_extent = .{ .width = self.width, .height = self.height, .depth = 1 },
        };
        vk_device.cmdCopyBufferToImage(
            command_buffer,
            staging_buffer.handle,
            self.image,
            .transfer_dst_optimal,
            &.{copy_region},
        );
    }

    pub fn sizeBytes(self: *const GpuTexture) vk.DeviceSize {
        assert(self.width > 0);
        assert(self.height > 0);
        return @as(vk.DeviceSize, self.width) * self.height * bytes_per_pixel;
    }

    pub fn logSummary(self: *const GpuTexture, label: []const u8) void {
        assert(self.image != .null);
        assert(self.width > 0);
        assert(self.height > 0);
        const size_kib = @divCeil(self.sizeBytes(), 1024);
        std.log.info(
            "Texture {s}: {d}x{d} ({t}, {d} KiB, memory_type={d})",
            .{ label, self.width, self.height, self.format, size_kib, self.memory_type_index },
        );
    }

    fn findDeviceLocalMemoryType(
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        memory_type_bits: u32,
    ) error{NoSuitableMemoryType}!u32 {
        assert(memory_properties.memory_type_count <= memory_properties.memory_types.len);
        assert(memory_type_bits != 0);

        const required: vk.MemoryPropertyFlags = .{ .device_local = true };
        for (0..@as(usize, memory_properties.memory_type_count)) |index| {
            const type_index: u32 = @intCast(index);
            const bit_mask = @as(u32, 1) << @as(u5, @intCast(type_index));
            if ((memory_type_bits & bit_mask) == 0) continue;

            const flags = memory_properties.memory_types[index].property_flags;
            if (flags.contains(required)) {
                return type_index;
            }
        }
        return error.NoSuitableMemoryType;
    }
};

pub const QuadSamplers = struct {
    nearest: vk.Sampler = .null,
    bilinear: vk.Sampler = .null,

    pub const InitError = vk.DeviceWrapper.CreateSamplerError;

    pub fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) InitError!QuadSamplers {
        const nearest = try createSampler(vk_device, logical_device, .nearest);
        errdefer vk_device.destroySampler(logical_device, nearest, null);

        const bilinear = try createSampler(vk_device, logical_device, .linear);
        errdefer vk_device.destroySampler(logical_device, bilinear, null);

        assert(nearest != .null);
        assert(bilinear != .null);
        return .{
            .nearest = nearest,
            .bilinear = bilinear,
        };
    }

    pub fn deinit(
        self: *QuadSamplers,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.nearest != .null);
        assert(self.bilinear != .null);

        vk_device.destroySampler(logical_device, self.bilinear, null);
        vk_device.destroySampler(logical_device, self.nearest, null);
        self.* = .{};

        assert(self.nearest == .null);
        assert(self.bilinear == .null);
    }

    pub fn forFilter(self: *const QuadSamplers, filter: Renderer.TextureFilter) vk.Sampler {
        assert(self.nearest != .null);
        assert(self.bilinear != .null);
        return switch (filter) {
            .nearest => self.nearest,
            .bilinear => self.bilinear,
        };
    }

    fn createSampler(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        filter: vk.Filter,
    ) InitError!vk.Sampler {
        assert(filter == .nearest or filter == .linear);

        const sampler = try vk_device.createSampler(logical_device, &.{
            .mag_filter = filter,
            .min_filter = filter,
            .mipmap_mode = .nearest,
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .address_mode_w = .clamp_to_edge,
            .mip_lod_bias = 0.0,
            .anisotropy_enable = .false,
            .max_anisotropy = 1.0,
            .compare_enable = .false,
            .compare_op = .always,
            .min_lod = 0.0,
            .max_lod = 0.0,
            .border_color = .int_opaque_black,
            .unnormalized_coordinates = .false,
        }, null);
        assert(sampler != .null);
        return sampler;
    }
};

pub const TextureTable = struct {
    /// Internal 1x1 opaque white texture so solid quads share the textured fragment path.
    white_texture: GpuTexture = .{},
    /// Fixed handle slots matching `SoftwareRenderer.textures`: slot 0 is `.missing_texture`.
    slots: [slot_count_max]GpuTexture = @splat(.{}),
    count: u32 = 0,

    const slot_count_max: u32 = 128;

    pub const Resolved = struct {
        texture: *const GpuTexture,
        is_fallback: bool,
    };

    pub fn init(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        graphics_queue: vk.Queue,
        graphics_queue_family: u32,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        missing_texture_color: Color,
    ) !TextureTable {
        var table: TextureTable = .{};

        const white_pixels = [_]u32{0xFFFF_FFFF};
        table.white_texture = try uploadTextureFromPixels(
            vk_device,
            logical_device,
            graphics_queue,
            graphics_queue_family,
            memory_properties,
            1,
            1,
            &white_pixels,
            "builtin:white_1x1",
        );
        errdefer table.white_texture.free(vk_device, logical_device);

        const missing_pixels = [_]u32{missing_texture_color.toARGB()};
        table.slots[0] = try uploadTextureFromPixels(
            vk_device,
            logical_device,
            graphics_queue,
            graphics_queue_family,
            memory_properties,
            1,
            1,
            &missing_pixels,
            "builtin:missing_1x1",
        );
        table.count = 1;

        assert(table.count == 1);
        assert(table.white_texture.view != .null);
        assert(table.slots[0].view != .null);
        return table;
    }

    pub fn deinit(
        self: *TextureTable,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.count >= 1);
        assert(self.count <= slot_count_max);
        assert(self.white_texture.view != .null);

        var slot_index: u32 = self.count;
        while (slot_index > 0) {
            slot_index -= 1;
            self.slots[@as(usize, slot_index)].free(vk_device, logical_device);
        }
        self.white_texture.free(vk_device, logical_device);
        self.* = .{};

        assert(self.count == 0);
        assert(self.white_texture.view == .null);
    }

    pub fn createFromPixels(
        self: *TextureTable,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        graphics_queue: vk.Queue,
        graphics_queue_family: u32,
        memory_properties: vk.PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        pixels: []const u32,
        label: []const u8,
    ) !Renderer.Texture {
        assert(self.count >= 1);
        assert(self.count <= slot_count_max);
        if (self.count >= slot_count_max) return error.TextureTableFull;

        const slot_index = self.count;
        self.slots[@as(usize, slot_index)] = try uploadTextureFromPixels(
            vk_device,
            logical_device,
            graphics_queue,
            graphics_queue_family,
            memory_properties,
            width,
            height,
            pixels,
            label,
        );
        self.count += 1;

        const handle: Renderer.Texture = @fromBackingInt(slot_index);
        assert(handle != .missing_texture);
        return handle;
    }

    pub fn resolve(self: *const TextureTable, handle: Renderer.Texture) Resolved {
        assert(self.count >= 1);
        assert(self.count <= slot_count_max);

        const slot_index: u32 = @backingInt(handle);
        if (handle == .missing_texture or slot_index >= self.count) {
            return .{
                .texture = &self.slots[0],
                .is_fallback = true,
            };
        }
        return .{
            .texture = &self.slots[@as(usize, slot_index)],
            .is_fallback = false,
        };
    }
};

pub const ColorBarrierTransition = struct {
    source_stage_mask: vk.PipelineStageFlags2,
    source_access_mask: vk.AccessFlags2,
    target_stage_mask: vk.PipelineStageFlags2,
    target_access_mask: vk.AccessFlags2,
    old_layout: vk.ImageLayout,
    new_layout: vk.ImageLayout,
};

pub fn makeColorImageBarrier(
    image: vk.Image,
    transition: ColorBarrierTransition,
) vk.ImageMemoryBarrier2 {
    assert(image != .null);
    assert(transition.old_layout != transition.new_layout);

    return .{
        .src_stage_mask = transition.source_stage_mask,
        .src_access_mask = transition.source_access_mask,
        .dst_stage_mask = transition.target_stage_mask,
        .dst_access_mask = transition.target_access_mask,
        .old_layout = transition.old_layout,
        .new_layout = transition.new_layout,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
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

pub fn uploadTextureFromPixels(
    vk_device: vk.DeviceWrapper,
    logical_device: vk.Device,
    graphics_queue: vk.Queue,
    graphics_queue_family: u32,
    memory_properties: vk.PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    pixels: []const u32,
    label: []const u8,
) !GpuTexture {
    assert(width > 0);
    assert(height > 0);
    assert(label.len > 0);

    var texture = try GpuTexture.create(
        vk_device,
        logical_device,
        memory_properties,
        width,
        height,
    );
    errdefer texture.free(vk_device, logical_device);

    const byte_size = texture.sizeBytes();
    const byte_count = std.math.cast(u32, byte_size) orelse return error.TextureTooLarge;
    const pixel_bytes = std.mem.sliceAsBytes(pixels);
    assert(pixel_bytes.len == byte_count);

    var staging_buffer = try HostBuffer.init(
        vk_device,
        logical_device,
        memory_properties,
        byte_size,
        .{ .transfer_src = true },
        .prefer_host_local,
    );
    defer staging_buffer.deinit(vk_device, logical_device);

    @memcpy(staging_buffer.mappedSlice(u8, byte_count), pixel_bytes);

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

    const to_transfer_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(
        texture.image,
        .{
            .source_stage_mask = .{},
            .source_access_mask = .{},
            .target_stage_mask = .{ .all_transfer = true },
            .target_access_mask = .{ .transfer_write = true },
            .old_layout = .undefined,
            .new_layout = .transfer_dst_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_transfer_barriers.len,
        .p_image_memory_barriers = &to_transfer_barriers,
    });

    texture.upload(vk_device, command_buffer, &staging_buffer);

    const to_shader_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(
        texture.image,
        .{
            .source_stage_mask = .{ .all_transfer = true },
            .source_access_mask = .{ .transfer_write = true },
            .target_stage_mask = .{ .fragment_shader = true },
            .target_access_mask = .{ .shader_sampled_read = true },
            .old_layout = .transfer_dst_optimal,
            .new_layout = .shader_read_only_optimal,
        },
    )};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_shader_barriers.len,
        .p_image_memory_barriers = &to_shader_barriers,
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
    try vk_device.queueSubmit2(graphics_queue, &.{submit_info}, upload_fence);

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
