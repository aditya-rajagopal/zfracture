const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Color = @import("../types.zig").Color;
const Renderer = @import("../renderer.zig");
const Device = @import("device.zig");

/// Persistent single-threaded transfer pool (`VkCommandPool` + 1 primary `VkCommandBuffer` +
/// 1 reusable `VkFence`) reset between synchronous uploads. Eliminates per-upload pool and fence
/// creation while keeping pure `record*` helpers decoupled for future batched staging.
pub const TransferContext = struct {
    command_pool: vk.CommandPool = .null,
    command_buffer: vk.CommandBuffer = undefined,
    fence: vk.Fence = .null,
    recording: bool = false,

    pub const InitError =
        vk.DeviceWrapper.CreateCommandPoolError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.CreateFenceError;

    pub const BeginError =
        vk.DeviceWrapper.ResetCommandPoolError ||
        vk.DeviceWrapper.BeginCommandBufferError;

    pub const SubmitError =
        vk.DeviceWrapper.EndCommandBufferError ||
        vk.DeviceWrapper.QueueSubmit2Error ||
        vk.DeviceWrapper.WaitForFencesError ||
        vk.DeviceWrapper.ResetFencesError;

    pub const Error = BeginError || SubmitError;

    pub fn init(device: *const Device) InitError!TransferContext {
        assert(device.surface != .null);
        assert(device.memory_properties.memory_type_count > 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const command_pool = try vk_device.createCommandPool(logical_device, &.{
            .flags = .{ .transient = true },
            .queue_family_index = device.selected_device.graphics_queue_family,
        }, null);
        errdefer vk_device.destroyCommandPool(logical_device, command_pool, null);
        assert(command_pool != .null);

        var command_buffers: [1]vk.CommandBuffer = undefined;
        try vk_device.allocateCommandBuffers(logical_device, &.{
            .command_pool = command_pool,
            .level = .primary,
            .command_buffer_count = command_buffers.len,
        }, &command_buffers);

        const fence = try vk_device.createFence(logical_device, &.{ .flags = .{} }, null);
        errdefer vk_device.destroyFence(logical_device, fence, null);
        assert(fence != .null);

        return .{
            .command_pool = command_pool,
            .command_buffer = command_buffers[0],
            .fence = fence,
            .recording = false,
        };
    }

    pub fn deinit(self: *TransferContext, device: *const Device) void {
        assert(self.command_pool != .null);
        assert(self.fence != .null);
        assert(!self.recording);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyFence(logical_device, self.fence, null);
        vk_device.destroyCommandPool(logical_device, self.command_pool, null);
        self.* = .{};

        assert(self.command_pool == .null);
        assert(self.fence == .null);
    }

    /// Resets the transfer command pool and begins one-time recording on its command buffer.
    pub fn begin(self: *TransferContext, device: *const Device) BeginError!vk.CommandBuffer {
        assert(self.command_pool != .null);
        assert(self.fence != .null);
        assert(!self.recording);

        const vk_device = device.vk_device;
        try vk_device.resetCommandPool(device.logical_device, self.command_pool, .{});
        try vk_device.beginCommandBuffer(self.command_buffer, &.{
            .flags = .{ .one_time_submit = true },
        });
        self.recording = true;
        return self.command_buffer;
    }

    /// Clears the recording flag on an error exit before `submitAndWait` is called.
    pub fn cancel(self: *TransferContext) void {
        assert(self.command_pool != .null);
        self.recording = false;
    }

    pub fn submitAndWait(self: *TransferContext, device: *const Device) SubmitError!void {
        assert(self.command_pool != .null);
        assert(self.fence != .null);
        assert(self.recording);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        self.recording = false;

        try vk_device.endCommandBuffer(self.command_buffer);

        const command_buffer_infos = [_]vk.CommandBufferSubmitInfo{.{
            .command_buffer = self.command_buffer,
            .device_mask = 0,
        }};
        const submit_info = vk.SubmitInfo2{
            .command_buffer_info_count = command_buffer_infos.len,
            .p_command_buffer_infos = &command_buffer_infos,
        };
        try vk_device.queueSubmit2(device.graphics_queue, &.{submit_info}, self.fence);

        const wait_result = try vk_device.waitForFences(
            logical_device,
            &.{self.fence},
            .true,
            std.math.maxInt(u64),
        );
        assert(wait_result == .success);
        try vk_device.resetFences(logical_device, &.{self.fence});
    }
};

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
        /// Per-frame shader-read buffers (SSBO/UBO): prefer `device_local | host_visible |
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
        device: *const Device,
        size_bytes: vk.DeviceSize,
        usage: vk.BufferUsageFlags,
        preference: MemoryPreference,
    ) InitError!HostBuffer {
        assert(device.surface != .null);
        assert(size_bytes > 0);
        assert(usage.toInt() != 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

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
            device.memory_properties,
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

    pub fn deinit(self: *HostBuffer, device: *const Device) void {
        assert(self.handle != .null);
        assert(self.memory != .null);
        assert(self.mapped != null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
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

    pub fn mappedBytes(
        self: *const HostBuffer,
        offset_bytes: vk.DeviceSize,
        size_bytes: vk.DeviceSize,
    ) []u8 {
        assert(self.handle != .null);
        assert(self.mapped != null);
        assert(offset_bytes <= self.size_bytes);
        assert(size_bytes <= self.size_bytes - offset_bytes);

        const raw_bytes = self.mapped.?;
        const start: usize = @intCast(offset_bytes);
        const count: usize = @intCast(size_bytes);
        return raw_bytes[start..][0..count];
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

pub const DeviceBuffer = struct {
    handle: vk.Buffer = .null,
    memory: vk.DeviceMemory = .null,
    size_bytes: vk.DeviceSize = 0,
    memory_type_index: u32 = 0,

    pub const CopyRange = struct {
        source_offset_bytes: vk.DeviceSize = 0,
        target_offset_bytes: vk.DeviceSize = 0,
        size_bytes: vk.DeviceSize,
    };

    pub const InitError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError;

    pub const UploadError =
        HostBuffer.InitError ||
        TransferContext.Error;

    pub fn init(
        device: *const Device,
        size_bytes: vk.DeviceSize,
        usage: vk.BufferUsageFlags,
    ) InitError!DeviceBuffer {
        assert(device.surface != .null);
        assert(size_bytes > 0);
        assert(usage.toInt() != 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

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
            device.memory_properties,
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

    pub fn deinit(self: *DeviceBuffer, device: *const Device) void {
        assert(self.handle != .null);
        assert(self.memory != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyBuffer(logical_device, self.handle, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.handle == .null);
        assert(self.memory == .null);
    }

    /// Pure command-recording helper: copies `copy.size_bytes` from `staging_buffer` into `self`
    /// with explicit source and target offsets.
    pub fn recordCopyFrom(
        self: *const DeviceBuffer,
        device: *const Device,
        command_buffer: vk.CommandBuffer,
        staging_buffer: *const HostBuffer,
        copy: CopyRange,
    ) void {
        assert(self.handle != .null);
        assert(self.size_bytes > 0);
        assert(staging_buffer.handle != .null);
        assert(copy.size_bytes > 0);
        assert(copy.source_offset_bytes <= staging_buffer.size_bytes);
        assert(copy.size_bytes <= staging_buffer.size_bytes - copy.source_offset_bytes);
        assert(copy.target_offset_bytes <= self.size_bytes);
        assert(copy.size_bytes <= self.size_bytes - copy.target_offset_bytes);

        const regions = [_]vk.BufferCopy{.{
            .src_offset = copy.source_offset_bytes,
            .dst_offset = copy.target_offset_bytes,
            .size = copy.size_bytes,
        }};
        device.vk_device.cmdCopyBuffer(
            command_buffer,
            staging_buffer.handle,
            self.handle,
            &regions,
        );
    }

    /// Synchronously uploads `bytes` into `self` at `target_offset_bytes` via a transient staging
    /// buffer and `transfer`.
    pub fn uploadRange(
        self: *const DeviceBuffer,
        device: *const Device,
        transfer: *TransferContext,
        target_offset_bytes: vk.DeviceSize,
        bytes: []const u8,
    ) UploadError!void {
        assert(self.handle != .null);
        assert(bytes.len > 0);
        const size_bytes: vk.DeviceSize = @intCast(bytes.len);
        assert(target_offset_bytes <= self.size_bytes);
        assert(size_bytes <= self.size_bytes - target_offset_bytes);

        var staging = try HostBuffer.init(
            device,
            size_bytes,
            .{ .transfer_src = true },
            .prefer_host_local,
        );
        defer staging.deinit(device);

        @memcpy(staging.mappedBytes(0, size_bytes), bytes);

        const command_buffer = try transfer.begin(device);
        errdefer transfer.cancel();

        self.recordCopyFrom(device, command_buffer, &staging, .{
            .source_offset_bytes = 0,
            .target_offset_bytes = target_offset_bytes,
            .size_bytes = size_bytes,
        });
        try transfer.submitAndWait(device);
    }

    pub fn logSummary(self: *const DeviceBuffer, label: []const u8) void {
        assert(self.handle != .null);
        assert(self.size_bytes > 0);
        const size_kib = @divCeil(self.size_bytes, 1024);
        std.log.info(
            "{s}: {d} KiB (device_local, memory_type={d})",
            .{ label, size_kib, self.memory_type_index },
        );
    }
};

pub const ImageSubresource = struct {
    aspect_mask: vk.ImageAspectFlags = .{ .color = true },
    base_mip_level: u32 = 0,
    level_count: u32 = 1,
};

pub const ImageBarrierTransition = struct {
    source_stage_mask: vk.PipelineStageFlags2,
    source_access_mask: vk.AccessFlags2,
    target_stage_mask: vk.PipelineStageFlags2,
    target_access_mask: vk.AccessFlags2,
    old_layout: vk.ImageLayout,
    new_layout: vk.ImageLayout,
};

pub fn makeImageBarrier(
    image: vk.Image,
    subresource: ImageSubresource,
    transition: ImageBarrierTransition,
) vk.ImageMemoryBarrier2 {
    assert(image != .null);
    assert(subresource.aspect_mask.toInt() != 0);
    assert(subresource.level_count > 0);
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
            .aspect_mask = subresource.aspect_mask,
            .base_mip_level = subresource.base_mip_level,
            .level_count = subresource.level_count,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };
}

pub fn readImageInfo(view: vk.ImageView) vk.DescriptorImageInfo {
    assert(view != .null);
    return .{ .sampler = .null, .image_view = view, .image_layout = .shader_read_only_optimal };
}

pub fn storageImageInfo(view: vk.ImageView) vk.DescriptorImageInfo {
    assert(view != .null);
    return .{ .sampler = .null, .image_view = view, .image_layout = .general };
}

pub fn imageDescriptorWrite(
    binding: u32,
    descriptor_type: vk.DescriptorType,
    image_info: *const vk.DescriptorImageInfo,
) vk.WriteDescriptorSet {
    return .{
        .dst_set = .null,
        .dst_binding = binding,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = descriptor_type,
        .p_image_info = @ptrCast(image_info),
    };
}

pub fn bufferDescriptorWrite(
    binding: u32,
    descriptor_type: vk.DescriptorType,
    buffer_info: *const vk.DescriptorBufferInfo,
) vk.WriteDescriptorSet {
    return .{
        .dst_set = .null,
        .dst_binding = binding,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = descriptor_type,
        .p_buffer_info = @ptrCast(buffer_info),
    };
}

pub fn makeColorImageBarrier(
    image: vk.Image,
    transition: ImageBarrierTransition,
) vk.ImageMemoryBarrier2 {
    return makeImageBarrier(image, .{}, transition);
}

/// Device-local optimal-tiling 2D image + backing memory + 2D view. Unifies sampled 2D/3D
/// textures, depth attachments, and future offscreen HDR/bloom/shadow render targets.
pub const GPUImage = struct {
    image: vk.Image = .null,
    memory: vk.DeviceMemory = .null,
    view: vk.ImageView = .null,
    width: u32 = 0,
    height: u32 = 0,
    mip_levels: u32 = 0,
    format: vk.Format = .undefined,
    aspect_mask: vk.ImageAspectFlags = .{},
    memory_type_index: u32 = 0,

    pub const dimension_max: u32 = 16_384;

    pub const Config = struct {
        width: u32,
        height: u32,
        mip_levels: u32 = 1,
        format: vk.Format,
        usage: vk.ImageUsageFlags,
        aspect_mask: vk.ImageAspectFlags = .{ .color = true },
    };

    pub const UploadConfig = struct {
        width: u32,
        height: u32,
        format: vk.Format,
        generate_mipmaps: bool = false,
        label: []const u8,
    };

    pub const InitError =
        error{NoSuitableMemoryType} ||
        vk.DeviceWrapper.CreateImageError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindImageMemoryError ||
        vk.DeviceWrapper.CreateImageViewError;

    pub const UploadError =
        error{TextureTooLarge} ||
        InitError ||
        HostBuffer.InitError ||
        TransferContext.Error;

    pub fn calculateMipLevels(width: u32, height: u32) u32 {
        assert(width > 0);
        assert(height > 0);
        return std.math.log2_int(u32, @max(width, height)) + 1;
    }

    pub fn init(device: *const Device, config: Config) InitError!GPUImage {
        assert(device.surface != .null);
        assert(config.width > 0);
        assert(config.height > 0);
        assert(config.width <= dimension_max);
        assert(config.height <= dimension_max);
        assert(config.mip_levels >= 1);
        assert(config.mip_levels <= calculateMipLevels(config.width, config.height));
        assert(config.format != .undefined);
        assert(config.usage.toInt() != 0);
        assert(config.aspect_mask.toInt() != 0);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const image = try vk_device.createImage(logical_device, &.{
            .image_type = .@"2d",
            .format = config.format,
            .extent = .{ .width = config.width, .height = config.height, .depth = 1 },
            .mip_levels = config.mip_levels,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = config.usage,
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vk_device.destroyImage(logical_device, image, null);
        assert(image != .null);

        const requirements = vk_device.getImageMemoryRequirements(logical_device, image);
        assert(requirements.size > 0);
        assert(requirements.memory_type_bits != 0);

        const memory_type_index = try findDeviceLocalMemoryType(
            device.memory_properties,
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
            .format = config.format,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = .{
                .aspect_mask = config.aspect_mask,
                .base_mip_level = 0,
                .level_count = config.mip_levels,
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
            .width = config.width,
            .height = config.height,
            .mip_levels = config.mip_levels,
            .format = config.format,
            .aspect_mask = config.aspect_mask,
            .memory_type_index = memory_type_index,
        };
    }

    pub fn deinit(self: *GPUImage, device: *const Device) void {
        assert(self.view != .null);
        assert(self.image != .null);
        assert(self.memory != .null);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyImageView(logical_device, self.view, null);
        vk_device.destroyImage(logical_device, self.image, null);
        vk_device.freeMemory(logical_device, self.memory, null);
        self.* = .{};

        assert(self.view == .null);
        assert(self.image == .null);
        assert(self.memory == .null);
    }

    /// Pure command-recording upload: transitions mip 0 from `.undefined` to
    /// `.transfer_dst_optimal`, copies base pixels from `staging_buffer` at
    /// `source_offset_bytes`, optionally generates the full mipmap chain via `vkCmdBlitImage`,
    /// and transitions every mip level to `.shader_read_only_optimal`.
    pub fn recordUpload(
        self: *const GPUImage,
        device: *const Device,
        command_buffer: vk.CommandBuffer,
        staging_buffer: *const HostBuffer,
        source_offset_bytes: vk.DeviceSize,
        generate_mipmaps: bool,
    ) void {
        assert(self.image != .null);
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.mip_levels >= 1);
        assert(self.aspect_mask.color);
        assert(staging_buffer.handle != .null);

        const base_size_bytes = self.baseLevelSizeBytes();
        assert(source_offset_bytes <= staging_buffer.size_bytes);
        assert(base_size_bytes <= staging_buffer.size_bytes - source_offset_bytes);
        if (generate_mipmaps) {
            assert(self.mip_levels == calculateMipLevels(self.width, self.height));
        } else {
            assert(self.mip_levels == 1);
        }

        const vk_device = device.vk_device;
        const mip0_to_transfer = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            self.image,
            .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = 1 },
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
            .buffer_offset = source_offset_bytes,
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

        if (self.mip_levels > 1) {
            const format_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
                device.selected_device.handle,
                self.format,
            );
            assert(format_properties.optimal_tiling_features.sampled_image_filter_linear);
            assert(format_properties.optimal_tiling_features.blit_src);
            assert(format_properties.optimal_tiling_features.blit_dst);

            var mip_width: u32 = self.width;
            var mip_height: u32 = self.height;
            var mip_level: u32 = 1;
            while (mip_level < self.mip_levels) : (mip_level += 1) {
                const next_width: u32 = @max(1, mip_width >> 1);
                const next_height: u32 = @max(1, mip_height >> 1);
                const previous_write_stage: vk.PipelineStageFlags2 = if (mip_level == 1)
                    .{ .copy = true }
                else
                    .{ .blit = true };

                const pre_blit_barriers = [_]vk.ImageMemoryBarrier2{
                    makeImageBarrier(
                        self.image,
                        .{ .base_mip_level = mip_level - 1, .level_count = 1 },
                        .{
                            .source_stage_mask = previous_write_stage,
                            .source_access_mask = .{ .transfer_write = true },
                            .target_stage_mask = .{ .blit = true },
                            .target_access_mask = .{ .transfer_read = true },
                            .old_layout = .transfer_dst_optimal,
                            .new_layout = .transfer_src_optimal,
                        },
                    ),
                    makeImageBarrier(
                        self.image,
                        .{ .base_mip_level = mip_level, .level_count = 1 },
                        .{
                            .source_stage_mask = .{},
                            .source_access_mask = .{},
                            .target_stage_mask = .{ .blit = true },
                            .target_access_mask = .{ .transfer_write = true },
                            .old_layout = .undefined,
                            .new_layout = .transfer_dst_optimal,
                        },
                    ),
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
                    self.image,
                    .transfer_src_optimal,
                    self.image,
                    .transfer_dst_optimal,
                    &.{blit_region},
                    .linear,
                );

                const previous_to_shader = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
                    self.image,
                    .{ .base_mip_level = mip_level - 1, .level_count = 1 },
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
        }

        const last_write_stage: vk.PipelineStageFlags2 = if (self.mip_levels == 1)
            .{ .copy = true }
        else
            .{ .blit = true };
        const final_to_shader = [_]vk.ImageMemoryBarrier2{makeImageBarrier(
            self.image,
            .{ .base_mip_level = self.mip_levels - 1, .level_count = 1 },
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
    }

    /// Allocates a sampled color `GPUImage` and synchronously uploads raw pixel bytes from a
    /// transient staging buffer using `transfer` + `recordUpload`.
    pub fn uploadFromBytes(
        device: *const Device,
        transfer: *TransferContext,
        config: UploadConfig,
        pixel_bytes: []const u8,
    ) UploadError!GPUImage {
        assert(config.width > 0);
        assert(config.height > 0);
        assert(config.width <= dimension_max);
        assert(config.height <= dimension_max);
        assert(config.label.len > 0);

        const mip_levels: u32 = if (config.generate_mipmaps)
            calculateMipLevels(config.width, config.height)
        else
            1;
        const bytes_per_pixel = formatBytesPerPixel(config.format);
        const size_bytes: vk.DeviceSize =
            @as(vk.DeviceSize, config.width) * config.height * bytes_per_pixel;
        const byte_count = std.math.cast(u32, size_bytes) orelse return error.TextureTooLarge;
        assert(pixel_bytes.len == byte_count);

        var gpu_image = try GPUImage.init(device, .{
            .width = config.width,
            .height = config.height,
            .mip_levels = mip_levels,
            .format = config.format,
            .usage = .{
                .transfer_src = mip_levels > 1,
                .transfer_dst = true,
                .sampled = true,
            },
            .aspect_mask = .{ .color = true },
        });
        errdefer gpu_image.deinit(device);

        var staging_buffer = try HostBuffer.init(
            device,
            size_bytes,
            .{ .transfer_src = true },
            .prefer_host_local,
        );
        defer staging_buffer.deinit(device);

        @memcpy(staging_buffer.mappedSlice(u8, byte_count), pixel_bytes);

        const command_buffer = try transfer.begin(device);
        errdefer transfer.cancel();

        gpu_image.recordUpload(
            device,
            command_buffer,
            &staging_buffer,
            0,
            config.generate_mipmaps,
        );
        try transfer.submitAndWait(device);

        gpu_image.logSummary(config.label);
        return gpu_image;
    }

    pub fn baseLevelSizeBytes(self: *const GPUImage) vk.DeviceSize {
        assert(self.width > 0);
        assert(self.height > 0);
        const bytes_per_pixel = formatBytesPerPixel(self.format);
        return @as(vk.DeviceSize, self.width) * self.height * bytes_per_pixel;
    }

    pub fn logSummary(self: *const GPUImage, label: []const u8) void {
        assert(self.image != .null);
        assert(self.width > 0);
        assert(self.height > 0);
        assert(self.mip_levels > 0);

        const size_kib = @divCeil(self.baseLevelSizeBytes(), 1024);
        std.log.info(
            "Image {s}: {d}x{d} ({t}, mips={d}, base={d} KiB, memory_type={d})",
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

    fn formatBytesPerPixel(format: vk.Format) u32 {
        return switch (format) {
            .r8_unorm => 1,
            .r8g8_unorm, .r16_sfloat => 2,
            .b8g8r8a8_srgb,
            .b8g8r8a8_unorm,
            .r8g8b8a8_srgb,
            .r8g8b8a8_unorm,
            .r8g8b8a8_snorm,
            .b10g11r11_ufloat_pack32,
            .r16g16_sfloat,
            .r32_sfloat,
            .d32_sfloat,
            => 4,
            .r16g16b16a16_sfloat,
            .r32g32_sfloat,
            .r32g32_uint,
            => 8,
            .r32g32b32a32_uint => 16,
            else => unreachable,
        };
    }
};

pub fn findDeviceLocalMemoryType(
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

/// Bilinear clamp-to-edge sampler locked to mip 0, shared by post-processing and LUT lookups.
pub const LinearClampSampler = struct {
    handle: vk.Sampler = .null,

    pub const InitError = vk.DeviceWrapper.CreateSamplerError;

    pub fn init(device: *const Device) InitError!LinearClampSampler {
        assert(device.surface != .null);
        const handle = try device.vk_device.createSampler(device.logical_device, &.{
            .mag_filter = .linear,
            .min_filter = .linear,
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
        assert(handle != .null);
        return .{ .handle = handle };
    }

    pub fn deinit(self: *LinearClampSampler, device: *const Device) void {
        assert(self.handle != .null);
        device.vk_device.destroySampler(device.logical_device, self.handle, null);
        self.* = .{};
        assert(self.handle == .null);
    }
};

pub const QuadSamplers = struct {
    nearest: vk.Sampler = .null,
    bilinear: vk.Sampler = .null,

    pub const InitError = vk.DeviceWrapper.CreateSamplerError;

    pub fn init(device: *const Device) InitError!QuadSamplers {
        assert(device.surface != .null);

        const nearest = try createSampler(device, .nearest);
        errdefer device.vk_device.destroySampler(device.logical_device, nearest, null);

        const bilinear = try createSampler(device, .linear);
        errdefer device.vk_device.destroySampler(device.logical_device, bilinear, null);

        assert(nearest != .null);
        assert(bilinear != .null);
        return .{
            .nearest = nearest,
            .bilinear = bilinear,
        };
    }

    pub fn deinit(self: *QuadSamplers, device: *const Device) void {
        assert(self.nearest != .null);
        assert(self.bilinear != .null);

        device.vk_device.destroySampler(device.logical_device, self.bilinear, null);
        device.vk_device.destroySampler(device.logical_device, self.nearest, null);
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

    fn createSampler(device: *const Device, filter: vk.Filter) InitError!vk.Sampler {
        assert(filter == .nearest or filter == .linear);

        const sampler = try device.vk_device.createSampler(device.logical_device, &.{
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

/// Fixed-capacity deferred destruction ring for replaced `GPUImage`s so hot-swapping textures
/// never destroys an image still referenced by an in-flight GPU frame.
pub const RetiredImages = struct {
    entries: [capacity]Entry = @splat(.{}),
    count: u32 = 0,

    pub const capacity: u32 = 64;

    pub const Entry = struct {
        image: GPUImage = .{},
        retire_after_frame: u64 = 0,
    };

    pub fn isEntryReady(retire_after_frame: u64, completed_frame_count: u64) bool {
        return completed_frame_count >= retire_after_frame;
    }

    pub fn push(
        self: *RetiredImages,
        device: *const Device,
        image: GPUImage,
        retire_after_frame: u64,
    ) void {
        assert(image.image != .null);
        assert(self.count <= capacity);

        if (self.count == capacity) {
            // Single-frame burst exceeded the deferred ring; drain GPU work so we never leak.
            device.waitIdle();
            self.flushAll(device);
        }
        assert(self.count < capacity);

        self.entries[@as(usize, self.count)] = .{
            .image = image,
            .retire_after_frame = retire_after_frame,
        };
        self.count += 1;
    }

    pub fn reclaimReady(
        self: *RetiredImages,
        device: *const Device,
        completed_frame_count: u64,
    ) void {
        assert(self.count <= capacity);

        var write_index: u32 = 0;
        var read_index: u32 = 0;
        while (read_index < self.count) : (read_index += 1) {
            var entry = self.entries[@as(usize, read_index)];
            if (isEntryReady(entry.retire_after_frame, completed_frame_count)) {
                entry.image.deinit(device);
            } else {
                self.entries[@as(usize, write_index)] = entry;
                write_index += 1;
            }
        }
        var clear_index = write_index;
        while (clear_index < self.count) : (clear_index += 1) {
            self.entries[@as(usize, clear_index)] = .{};
        }
        self.count = write_index;
    }

    pub fn flushAll(self: *RetiredImages, device: *const Device) void {
        assert(self.count <= capacity);

        while (self.count > 0) {
            self.count -= 1;
            self.entries[@as(usize, self.count)].image.deinit(device);
            self.entries[@as(usize, self.count)] = .{};
        }
        assert(self.count == 0);
    }
};

pub const TextureTable = struct {
    /// Preallocated handle slots shared across 2D and 3D textures:
    /// slot 0 = `.missing_texture`, slot 1 = built-in 1x1 white (for 2D solid quads),
    /// followed by optional 3D fallback slots and user textures.
    slots: []Slot = &.{},
    slot_generations: []u64 = &.{},
    synced_generations: [frames_in_flight_max][]u64 = @splat(&.{}),
    table_generation: u64 = 0,
    frame_synced_generations: [frames_in_flight_max]u64 = @splat(0),
    dirty_high_water: u32 = 0,
    scratch_image_infos: []vk.DescriptorImageInfo = &.{},
    scratch_descriptor_writes: []vk.WriteDescriptorSet = &.{},
    retired: RetiredImages = .{},
    bindless_set_layout: vk.DescriptorSetLayout = .null,
    bindless_pool: vk.DescriptorPool = .null,
    bindless_sets: [frames_in_flight_max]vk.DescriptorSet = @splat(.null),
    count: u32 = 0,
    immutable_slot_count: u32 = 0,

    pub const frames_in_flight_max: u32 = 2;
    pub const default_slot_capacity: u32 = 128;
    pub const missing_slot_index: u32 = 0;
    pub const white_slot_index: u32 = 1;

    pub const SlotState = enum(u8) {
        empty,
        owned,
        placeholder,
    };

    pub const Slot = struct {
        image: GPUImage = .{},
        state: SlotState = .empty,
        intended_format: vk.Format = .undefined,
    };

    pub const ReplaceError = error{InvalidTextureHandle} || GPUImage.UploadError;

    pub const Resolved = struct {
        texture: *const GPUImage,
        slot_index: u32,
        is_fallback: bool,
    };

    pub fn init(
        gpa: std.mem.Allocator,
        device: *const Device,
        transfer: *TransferContext,
        slot_capacity: u32,
        missing_texture_color: Color,
    ) !TextureTable {
        assert(slot_capacity >= 2);
        if (slot_capacity > device.selected_device.max_bindless_sampled_images) {
            return error.TextureTableExceedsDeviceLimit;
        }

        const slot_count_usize: usize = @intCast(slot_capacity);
        const slots = try gpa.alloc(Slot, slot_count_usize);
        errdefer gpa.free(slots);
        @memset(slots, .{});

        const slot_generations = try gpa.alloc(u64, slot_count_usize);
        errdefer gpa.free(slot_generations);
        @memset(slot_generations, 0);

        var synced_generations: [frames_in_flight_max][]u64 = @splat(&.{});
        var synced_initialized: u32 = 0;
        errdefer {
            var index = synced_initialized;
            while (index > 0) {
                index -= 1;
                gpa.free(synced_generations[@as(usize, index)]);
            }
        }
        while (synced_initialized < frames_in_flight_max) : (synced_initialized += 1) {
            const slice = try gpa.alloc(u64, slot_count_usize);
            @memset(slice, 0);
            synced_generations[@as(usize, synced_initialized)] = slice;
        }

        const scratch_image_infos = try gpa.alloc(vk.DescriptorImageInfo, slot_count_usize);
        errdefer gpa.free(scratch_image_infos);

        const scratch_descriptor_writes = try gpa.alloc(vk.WriteDescriptorSet, slot_count_usize);
        errdefer gpa.free(scratch_descriptor_writes);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;

        const binding_flags = [_]vk.DescriptorBindingFlags{.{
            .update_after_bind = true,
            .partially_bound = true,
        }};
        const binding_flags_info = vk.DescriptorSetLayoutBindingFlagsCreateInfo{
            .binding_count = binding_flags.len,
            .p_binding_flags = &binding_flags,
        };
        const bindings = [_]vk.DescriptorSetLayoutBinding{.{
            .binding = 0,
            .descriptor_type = .sampled_image,
            .descriptor_count = slot_capacity,
            .stage_flags = .{ .fragment = true },
        }};
        const bindless_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
            .p_next = &binding_flags_info,
            .flags = .{ .update_after_bind_pool = true },
            .binding_count = bindings.len,
            .p_bindings = &bindings,
        }, null);
        errdefer vk_device.destroyDescriptorSetLayout(logical_device, bindless_set_layout, null);
        assert(bindless_set_layout != .null);

        const pool_sizes = [_]vk.DescriptorPoolSize{.{
            .type = .sampled_image,
            .descriptor_count = slot_capacity * frames_in_flight_max,
        }};
        const bindless_pool = try vk_device.createDescriptorPool(logical_device, &.{
            .flags = .{ .update_after_bind = true },
            .max_sets = frames_in_flight_max,
            .pool_size_count = pool_sizes.len,
            .p_pool_sizes = &pool_sizes,
        }, null);
        errdefer vk_device.destroyDescriptorPool(logical_device, bindless_pool, null);
        assert(bindless_pool != .null);

        const set_layouts: [frames_in_flight_max]vk.DescriptorSetLayout =
            @splat(bindless_set_layout);
        var bindless_sets: [frames_in_flight_max]vk.DescriptorSet = @splat(.null);
        try vk_device.allocateDescriptorSets(logical_device, &.{
            .descriptor_pool = bindless_pool,
            .descriptor_set_count = frames_in_flight_max,
            .p_set_layouts = &set_layouts,
        }, &bindless_sets);
        for (bindless_sets) |set| assert(set != .null);

        const missing_pixels = [_]u32{missing_texture_color.toARGB()};
        slots[missing_slot_index] = .{
            .image = try GPUImage.uploadFromBytes(
                device,
                transfer,
                .{
                    .width = 1,
                    .height = 1,
                    .format = .b8g8r8a8_srgb,
                    .generate_mipmaps = false,
                    .label = "builtin:missing_1x1",
                },
                std.mem.sliceAsBytes(&missing_pixels),
            ),
            .state = .owned,
            .intended_format = .b8g8r8a8_srgb,
        };
        errdefer slots[missing_slot_index].image.deinit(device);
        slot_generations[missing_slot_index] = 1;

        const white_pixels = [_]u32{0xFFFF_FFFF};
        slots[white_slot_index] = .{
            .image = try GPUImage.uploadFromBytes(
                device,
                transfer,
                .{
                    .width = 1,
                    .height = 1,
                    .format = .b8g8r8a8_srgb,
                    .generate_mipmaps = false,
                    .label = "builtin:white_1x1",
                },
                std.mem.sliceAsBytes(&white_pixels),
            ),
            .state = .owned,
            .intended_format = .b8g8r8a8_srgb,
        };
        errdefer slots[white_slot_index].image.deinit(device);
        slot_generations[white_slot_index] = 1;

        var table: TextureTable = .{
            .slots = slots,
            .slot_generations = slot_generations,
            .synced_generations = synced_generations,
            .table_generation = 1,
            .frame_synced_generations = @splat(0),
            .dirty_high_water = 2,
            .scratch_image_infos = scratch_image_infos,
            .scratch_descriptor_writes = scratch_descriptor_writes,
            .bindless_set_layout = bindless_set_layout,
            .bindless_pool = bindless_pool,
            .bindless_sets = bindless_sets,
            .count = 2,
            .immutable_slot_count = 2,
        };
        for (0..frames_in_flight_max) |frame_usize| {
            table.syncFrameDescriptors(device, @intCast(frame_usize));
        }

        assert(table.count == 2);
        assert(table.slots[missing_slot_index].image.view != .null);
        assert(table.slots[white_slot_index].image.view != .null);
        return table;
    }

    pub fn deinit(
        self: *TextureTable,
        gpa: std.mem.Allocator,
        device: *const Device,
    ) void {
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);
        assert(self.bindless_pool != .null);
        assert(self.bindless_set_layout != .null);

        self.retired.flushAll(device);

        const vk_device = device.vk_device;
        const logical_device = device.logical_device;
        vk_device.destroyDescriptorPool(logical_device, self.bindless_pool, null);
        vk_device.destroyDescriptorSetLayout(logical_device, self.bindless_set_layout, null);

        var slot_index: u32 = self.count;
        while (slot_index > 0) {
            slot_index -= 1;
            const slot = &self.slots[@as(usize, slot_index)];
            switch (slot.state) {
                .owned => slot.image.deinit(device),
                .placeholder => assert(slot.image.image == .null),
                .empty => unreachable,
            }
        }
        gpa.free(self.scratch_descriptor_writes);
        gpa.free(self.scratch_image_infos);
        var frame_index: u32 = frames_in_flight_max;
        while (frame_index > 0) {
            frame_index -= 1;
            gpa.free(self.synced_generations[@as(usize, frame_index)]);
        }
        gpa.free(self.slot_generations);
        gpa.free(self.slots);
        self.* = .{};

        assert(self.count == 0);
        assert(self.bindless_pool == .null);
        assert(self.bindless_set_layout == .null);
    }

    pub fn hasCapacity(self: *const TextureTable) bool {
        assert(self.count <= self.slots.len);
        return self.count < self.slots.len;
    }

    pub fn markCurrentSlotsImmutable(self: *TextureTable) void {
        assert(self.count >= self.immutable_slot_count);
        assert(self.count <= self.slots.len);
        self.immutable_slot_count = self.count;
    }

    pub fn missingTexture(self: *const TextureTable) *const GPUImage {
        assert(self.count > missing_slot_index);
        assert(self.slots[missing_slot_index].state == .owned);
        assert(self.slots[missing_slot_index].image.view != .null);
        return &self.slots[missing_slot_index].image;
    }

    pub fn whiteTexture(self: *const TextureTable) *const GPUImage {
        assert(self.count > white_slot_index);
        assert(self.slots[white_slot_index].state == .owned);
        assert(self.slots[white_slot_index].image.view != .null);
        return &self.slots[white_slot_index].image;
    }

    /// Flushes any newly created, replaced, or rolled-back texture slots into `frame_index`'s
    /// bindless Set 1 descriptor set. Caller must only invoke this after `frame_index`'s
    /// `in_flight_fence` has signaled so no in-flight GPU work can race on overwritten slots.
    pub fn syncFrameDescriptors(
        self: *TextureTable,
        device: *const Device,
        frame_index: u32,
    ) void {
        assert(frame_index < frames_in_flight_max);
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);
        assert(self.dirty_high_water <= self.slots.len);
        const frame_usize: usize = @intCast(frame_index);
        if (self.frame_synced_generations[frame_usize] == self.table_generation) {
            return;
        }
        const descriptor_set = self.bindless_sets[frame_usize];
        assert(descriptor_set != .null);

        const synced = self.synced_generations[frame_usize];
        const fallback_view = self.slots[missing_slot_index].image.view;
        assert(fallback_view != .null);

        var write_count: usize = 0;
        for (0..@as(usize, self.dirty_high_water)) |slot_usize| {
            const current_generation = self.slot_generations[slot_usize];
            if (current_generation == synced[slot_usize]) continue;

            const view = if (slot_usize < @as(usize, self.count) and
                self.slots[slot_usize].state == .owned)
                self.slots[slot_usize].image.view
            else
                fallback_view;
            assert(view != .null);

            self.scratch_image_infos[write_count] = .{
                .sampler = .null,
                .image_view = view,
                .image_layout = .shader_read_only_optimal,
            };
            self.scratch_descriptor_writes[write_count] = .{
                .dst_set = descriptor_set,
                .dst_binding = 0,
                .dst_array_element = @intCast(slot_usize),
                .descriptor_count = 1,
                .descriptor_type = .sampled_image,
                .p_image_info = self.scratch_image_infos[write_count..].ptr,
                .p_buffer_info = undefined,
                .p_texel_buffer_view = undefined,
            };
            synced[slot_usize] = current_generation;
            write_count += 1;
        }

        if (write_count > 0) {
            device.vk_device.updateDescriptorSets(
                device.logical_device,
                self.scratch_descriptor_writes[0..write_count],
                null,
            );
        }
        self.frame_synced_generations[frame_usize] = self.table_generation;
    }

    pub fn reclaimRetired(
        self: *TextureTable,
        device: *const Device,
        completed_frame_count: u64,
    ) void {
        self.retired.reclaimReady(device, completed_frame_count);
    }

    /// Destroys any slots uploaded above `saved_count`, restoring the table high-water mark on
    /// multi-texture load failure (such as a partially loaded `.glb`).
    pub fn rollbackToCount(
        self: *TextureTable,
        device: *const Device,
        saved_count: u32,
    ) void {
        assert(saved_count >= self.immutable_slot_count);
        assert(saved_count <= self.count);
        assert(self.count <= self.slots.len);

        while (self.count > saved_count) {
            self.count -= 1;
            const slot_usize: usize = @intCast(self.count);
            const slot = &self.slots[slot_usize];
            switch (slot.state) {
                .owned => slot.image.deinit(device),
                .placeholder => assert(slot.image.image == .null),
                .empty => unreachable,
            }
            slot.* = .{};
            var ever_synced = false;
            for (0..frames_in_flight_max) |frame_usize| {
                if (self.synced_generations[frame_usize][slot_usize] != 0) {
                    ever_synced = true;
                }
            }
            if (ever_synced) {
                self.slot_generations[slot_usize] += 1;
                self.table_generation += 1;
            } else {
                self.slot_generations[slot_usize] = 0;
            }
        }
    }

    pub fn createSlotFromBytes(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        config: GPUImage.UploadConfig,
        pixel_bytes: []const u8,
    ) !u32 {
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);
        assert(config.format != .undefined);
        if (self.count >= self.slots.len) return error.TextureTableFull;

        const slot_index = self.count;
        const slot_usize: usize = @intCast(slot_index);
        assert(self.slots[slot_usize].state == .empty);
        const uploaded = try GPUImage.uploadFromBytes(
            device,
            transfer,
            config,
            pixel_bytes,
        );
        self.slots[slot_usize] = .{
            .image = uploaded,
            .state = .owned,
            .intended_format = config.format,
        };
        self.slot_generations[slot_usize] += 1;
        self.count += 1;
        self.dirty_high_water = @max(self.dirty_high_water, self.count);
        self.table_generation += 1;

        assert(slot_index >= 2);
        return slot_index;
    }

    /// Reserves a unique user slot in `.placeholder` state when a texture load fails so the caller
    /// keeps a reloadable handle that displays the fallback texture until a later reload succeeds.
    /// Returns `null` only when the table has no free slots left.
    pub fn reservePlaceholderSlot(self: *TextureTable, format: vk.Format) ?u32 {
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);
        assert(format != .undefined);
        if (self.count >= self.slots.len) return null;

        const slot_index = self.count;
        const slot_usize: usize = @intCast(slot_index);
        assert(self.slots[slot_usize].state == .empty);
        self.slots[slot_usize] = .{
            .image = .{},
            .state = .placeholder,
            .intended_format = format,
        };
        self.slot_generations[slot_usize] += 1;
        self.count += 1;
        self.dirty_high_water = @max(self.dirty_high_water, self.count);
        self.table_generation += 1;

        assert(slot_index >= 2);
        return slot_index;
    }

    /// Runtime validation for hot-swap/reload targets: rejects `.missing_texture`, immutable
    /// built-in slots, out-of-range handles, and format mismatches.
    pub fn validateMutableSlot(
        self: *const TextureTable,
        slot_index: u32,
        expected_format: vk.Format,
    ) error{InvalidTextureHandle}!void {
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);
        assert(expected_format != .undefined);
        if (slot_index < self.immutable_slot_count or slot_index >= self.count) {
            return error.InvalidTextureHandle;
        }
        const slot = &self.slots[@as(usize, slot_index)];
        assert(slot.state == .owned or slot.state == .placeholder);
        if (slot.intended_format != expected_format) {
            return error.InvalidTextureHandle;
        }
    }

    /// Atomically replaces an existing owned or placeholder user slot with a newly uploaded image.
    /// Owned slots retire their previous `GPUImage` for deferred destruction after
    /// `retire_after_frame`; placeholder slots transition to `.owned` without retiring slot 0.
    pub fn replaceSlotFromBytes(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        slot_index: u32,
        config: GPUImage.UploadConfig,
        pixel_bytes: []const u8,
        retire_after_frame: u64,
    ) ReplaceError!void {
        try self.validateMutableSlot(slot_index, config.format);
        const slot_usize: usize = @intCast(slot_index);

        const replacement = try GPUImage.uploadFromBytes(
            device,
            transfer,
            config,
            pixel_bytes,
        );
        const slot = &self.slots[slot_usize];
        switch (slot.state) {
            .owned => {
                const previous = slot.image;
                slot.image = replacement;
                self.slot_generations[slot_usize] += 1;
                self.table_generation += 1;
                self.retired.push(device, previous, retire_after_frame);
            },
            .placeholder => {
                assert(slot.image.image == .null);
                slot.image = replacement;
                slot.state = .owned;
                self.slot_generations[slot_usize] += 1;
                self.table_generation += 1;
            },
            .empty => unreachable,
        }
    }

    pub fn createPremultipliedSRGBFromPixels(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        width: u32,
        height: u32,
        pixels: []const u32,
        label: []const u8,
    ) !Renderer.TexturePremultipliedSRGB {
        const slot_index = try self.createSlotFromBytes(
            device,
            transfer,
            .{
                .width = width,
                .height = height,
                .format = .b8g8r8a8_srgb,
                .generate_mipmaps = false,
                .label = label,
            },
            std.mem.sliceAsBytes(pixels),
        );
        const handle: Renderer.TexturePremultipliedSRGB = @fromBackingInt(slot_index);
        assert(handle != .missing_texture);
        return handle;
    }

    pub fn replacePremultipliedSRGBFromPixels(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        handle: Renderer.TexturePremultipliedSRGB,
        width: u32,
        height: u32,
        pixels: []const u32,
        label: []const u8,
        retire_after_frame: u64,
    ) ReplaceError!void {
        try self.replaceSlotFromBytes(
            device,
            transfer,
            @backingInt(handle),
            .{
                .width = width,
                .height = height,
                .format = .b8g8r8a8_srgb,
                .generate_mipmaps = false,
                .label = label,
            },
            std.mem.sliceAsBytes(pixels),
            retire_after_frame,
        );
    }

    pub fn createSRGBFromRGBA(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        width: u32,
        height: u32,
        rgba_bytes: []const u8,
        label: []const u8,
        options: Renderer.TextureUploadOptions,
    ) !Renderer.TextureSRGB {
        const slot_index = try self.createSlotFromBytes(
            device,
            transfer,
            .{
                .width = width,
                .height = height,
                .format = .r8g8b8a8_srgb,
                .generate_mipmaps = options.generate_mipmaps,
                .label = label,
            },
            rgba_bytes,
        );
        const handle: Renderer.TextureSRGB = @fromBackingInt(slot_index);
        assert(handle != .missing_texture);
        return handle;
    }

    pub fn replaceSRGBFromRGBA(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        handle: Renderer.TextureSRGB,
        width: u32,
        height: u32,
        rgba_bytes: []const u8,
        label: []const u8,
        options: Renderer.TextureUploadOptions,
        retire_after_frame: u64,
    ) ReplaceError!void {
        try self.replaceSlotFromBytes(
            device,
            transfer,
            @backingInt(handle),
            .{
                .width = width,
                .height = height,
                .format = .r8g8b8a8_srgb,
                .generate_mipmaps = options.generate_mipmaps,
                .label = label,
            },
            rgba_bytes,
            retire_after_frame,
        );
    }

    pub fn createLinearFromRGBA(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        width: u32,
        height: u32,
        rgba_bytes: []const u8,
        label: []const u8,
        options: Renderer.TextureUploadOptions,
    ) !Renderer.TextureLinear {
        const slot_index = try self.createSlotFromBytes(
            device,
            transfer,
            .{
                .width = width,
                .height = height,
                .format = .r8g8b8a8_unorm,
                .generate_mipmaps = options.generate_mipmaps,
                .label = label,
            },
            rgba_bytes,
        );
        const handle: Renderer.TextureLinear = @fromBackingInt(slot_index);
        assert(handle != .missing_texture);
        return handle;
    }

    pub fn replaceLinearFromRGBA(
        self: *TextureTable,
        device: *const Device,
        transfer: *TransferContext,
        handle: Renderer.TextureLinear,
        width: u32,
        height: u32,
        rgba_bytes: []const u8,
        label: []const u8,
        options: Renderer.TextureUploadOptions,
        retire_after_frame: u64,
    ) ReplaceError!void {
        try self.replaceSlotFromBytes(
            device,
            transfer,
            @backingInt(handle),
            .{
                .width = width,
                .height = height,
                .format = .r8g8b8a8_unorm,
                .generate_mipmaps = options.generate_mipmaps,
                .label = label,
            },
            rgba_bytes,
            retire_after_frame,
        );
    }

    pub fn resolveSlot(self: *const TextureTable, slot_index: u32) Resolved {
        assert(self.count >= 2);
        assert(self.count <= self.slots.len);

        if (slot_index == missing_slot_index or slot_index >= self.count) {
            return .{
                .texture = &self.slots[missing_slot_index].image,
                .slot_index = missing_slot_index,
                .is_fallback = true,
            };
        }
        const slot = &self.slots[@as(usize, slot_index)];
        return switch (slot.state) {
            .owned => blk: {
                assert(slot.image.view != .null);
                break :blk .{
                    .texture = &slot.image,
                    .slot_index = slot_index,
                    .is_fallback = false,
                };
            },
            .placeholder => .{
                .texture = &self.slots[missing_slot_index].image,
                .slot_index = missing_slot_index,
                .is_fallback = true,
            },
            .empty => unreachable,
        };
    }

    pub fn resolvePremultipliedSRGB(
        self: *const TextureTable,
        handle: Renderer.TexturePremultipliedSRGB,
    ) Resolved {
        const slot_index: u32 = @backingInt(handle);
        const resolved = self.resolveSlot(slot_index);
        if (slot_index != missing_slot_index and slot_index < self.count) {
            assert(self.slots[@as(usize, slot_index)].intended_format == .b8g8r8a8_srgb);
        }
        return resolved;
    }

    pub fn resolveSRGB(self: *const TextureTable, handle: Renderer.TextureSRGB) Resolved {
        const slot_index: u32 = @backingInt(handle);
        const resolved = self.resolveSlot(slot_index);
        if (slot_index != missing_slot_index and slot_index < self.count) {
            assert(self.slots[@as(usize, slot_index)].intended_format == .r8g8b8a8_srgb);
        }
        return resolved;
    }

    pub fn resolveLinear(self: *const TextureTable, handle: Renderer.TextureLinear) Resolved {
        const slot_index: u32 = @backingInt(handle);
        const resolved = self.resolveSlot(slot_index);
        if (slot_index != missing_slot_index and slot_index < self.count) {
            assert(self.slots[@as(usize, slot_index)].intended_format == .r8g8b8a8_unorm);
        }
        return resolved;
    }
};

test "TextureTable placeholder reservation resolves as fallback and validates mutable slots" {
    var slots: [4]TextureTable.Slot = @splat(.{});
    var slot_generations: [4]u64 = @splat(0);
    slots[TextureTable.missing_slot_index] = .{
        .image = .{
            .view = @fromBackingInt(@intCast(1)),
            .width = 1,
            .height = 1,
            .format = .b8g8r8a8_srgb,
        },
        .state = .owned,
        .intended_format = .b8g8r8a8_srgb,
    };
    slots[TextureTable.white_slot_index] = .{
        .image = .{
            .view = @fromBackingInt(@intCast(2)),
            .width = 1,
            .height = 1,
            .format = .b8g8r8a8_srgb,
        },
        .state = .owned,
        .intended_format = .b8g8r8a8_srgb,
    };
    var table: TextureTable = .{
        .slots = &slots,
        .slot_generations = &slot_generations,
        .table_generation = 1,
        .frame_synced_generations = .{ 1, 1 },
        .dirty_high_water = 2,
        .count = 2,
        .immutable_slot_count = 2,
    };

    // Unchanged table returns immediately from `syncFrameDescriptors` without touching Vulkan.
    table.syncFrameDescriptors(undefined, 0);
    table.syncFrameDescriptors(undefined, 1);

    const srgb_slot = table.reservePlaceholderSlot(.r8g8b8a8_srgb).?;
    try std.testing.expectEqual(@as(u32, 2), srgb_slot);
    try std.testing.expectEqual(TextureTable.SlotState.placeholder, table.slots[2].state);
    try std.testing.expectEqual(vk.Format.r8g8b8a8_srgb, table.slots[2].intended_format);
    try std.testing.expectEqual(@as(u64, 1), table.slot_generations[2]);
    try std.testing.expectEqual(@as(u64, 2), table.table_generation);
    try std.testing.expectEqual(@as(u32, 3), table.dirty_high_water);

    const resolved_srgb = table.resolveSRGB(@fromBackingInt(srgb_slot));
    try std.testing.expect(resolved_srgb.is_fallback);
    try std.testing.expectEqual(TextureTable.missing_slot_index, resolved_srgb.slot_index);

    const linear_slot = table.reservePlaceholderSlot(.r8g8b8a8_unorm).?;
    try std.testing.expectEqual(@as(u32, 3), linear_slot);
    try std.testing.expectEqual(@as(u64, 3), table.table_generation);
    try std.testing.expectEqual(@as(u32, 4), table.dirty_high_water);
    const resolved_linear = table.resolveLinear(@fromBackingInt(linear_slot));
    try std.testing.expect(resolved_linear.is_fallback);
    try std.testing.expectEqual(TextureTable.missing_slot_index, resolved_linear.slot_index);

    // Table is now full: reserving another placeholder returns null.
    try std.testing.expectEqual(@as(?u32, null), table.reservePlaceholderSlot(.r8g8b8a8_srgb));

    // Mutable validation rejects missing, immutable, out-of-range, and wrong-format handles.
    try std.testing.expectError(
        error.InvalidTextureHandle,
        table.validateMutableSlot(TextureTable.missing_slot_index, .b8g8r8a8_srgb),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        table.validateMutableSlot(TextureTable.white_slot_index, .b8g8r8a8_srgb),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        table.validateMutableSlot(99, .r8g8b8a8_srgb),
    );
    try std.testing.expectError(
        error.InvalidTextureHandle,
        table.validateMutableSlot(srgb_slot, .r8g8b8a8_unorm),
    );
    try table.validateMutableSlot(srgb_slot, .r8g8b8a8_srgb);
    try table.validateMutableSlot(linear_slot, .r8g8b8a8_unorm);
}

test "RetiredImages.isEntryReady gates reclamation on completed frame count" {
    try std.testing.expect(!RetiredImages.isEntryReady(2, 0));
    try std.testing.expect(!RetiredImages.isEntryReady(2, 1));
    try std.testing.expect(RetiredImages.isEntryReady(2, 2));
    try std.testing.expect(RetiredImages.isEntryReady(2, 3));
    try std.testing.expect(RetiredImages.isEntryReady(0, 0));
    try std.testing.expect(!RetiredImages.isEntryReady(100, 99));
    try std.testing.expect(RetiredImages.isEntryReady(100, 100));
}
