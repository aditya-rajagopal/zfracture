const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Platform = @import("../platform.zig");

pub const Swapchain = struct {
    handle: vk.SwapchainKHR = .null,
    surface_format: vk.SurfaceFormatKHR = .{
        .format = .undefined,
        .color_space = .srgb_nonlinear_khr,
    },
    present_mode: vk.PresentModeKHR = .fifo_khr,
    extent: vk.Extent2D = .{ .width = 0, .height = 0 },
    image_count: u32 = 0,
    images: [image_count_max]vk.Image = @splat(.null),
    image_views: [image_count_max]vk.ImageView = @splat(.null),
    render_finished: [image_count_max]vk.Semaphore = @splat(.null),
    has_present_fences: bool = false,
    present_fences: [image_count_max]vk.Fence = @splat(.null),
    present_fence_pending: [image_count_max]bool = @splat(false),

    const image_count_max: u32 = 8;

    pub const Config = struct {
        physical_device: vk.PhysicalDevice,
        logical_device: vk.Device,
        surface: vk.SurfaceKHR,
        graphics_queue_family: u32,
        present_queue_family: u32,
        drawable_size: Platform.PixelSize,
        preferred_present_mode: vk.PresentModeKHR = .fifo_khr,
        image_usage: vk.ImageUsageFlags = .{ .color_attachment = true },
        enable_present_fences: bool = false,
    };

    pub const InitError =
        error{
            ZeroSwapchainExtent,
            UnsupportedSurfaceFormat,
            UnsupportedSwapchainImageUsage,
            UnsupportedSwapchainArrayLayers,
            UnsupportedCompositeAlpha,
            NoSwapchainImages,
            TooManySwapchainImages,
        } ||
        SurfaceSupport.QueryError ||
        vk.DeviceWrapper.CreateSwapchainKHRError ||
        vk.DeviceWrapper.GetSwapchainImagesKHRError ||
        vk.DeviceWrapper.CreateImageViewError ||
        vk.DeviceWrapper.CreateSemaphoreError ||
        vk.DeviceWrapper.CreateFenceError;

    pub fn init(
        vk_instance: vk.InstanceWrapper,
        vk_device: vk.DeviceWrapper,
        config: Swapchain.Config,
    ) InitError!Swapchain {
        return create(vk_instance, vk_device, config, .null);
    }

    /// Rebuilds the swapchain after resize or suboptimal/out-of-date presentation.
    /// Caller must ensure all GPU work referencing the old swapchain has finished first.
    /// Old swapchain resources are deferred to `retired_swapchains` (guarded by present fences
    /// when `swapchain_maintenance1` is active, or a frame delay fallback otherwise).
    /// If creation fails after `createSwapchainKHR`, the old handle is retired by Vulkan
    /// but remains owned by `self` so `deinit` still destroys it cleanly.
    pub fn recreate(
        self: *Swapchain,
        vk_instance: vk.InstanceWrapper,
        vk_device: vk.DeviceWrapper,
        config: Swapchain.Config,
        retired_swapchains: *RetiredSwapchains,
        completed_frame_count: u64,
    ) InitError!void {
        assert(self.handle != .null);
        assert(self.image_count > 0);

        const replacement = try create(vk_instance, vk_device, config, self.handle);
        const old_views = self.image_views[0..@as(usize, self.image_count)];
        const old_semaphores = self.render_finished[0..@as(usize, self.image_count)];

        if (self.has_present_fences) {
            var pending_fences: [image_count_max]vk.Fence = @splat(.null);
            var pending_count: u32 = 0;
            for (0..@as(usize, self.image_count)) |index| {
                const fence = self.present_fences[index];
                assert(fence != .null);
                self.present_fences[index] = .null;
                if (self.present_fence_pending[index]) {
                    pending_fences[@as(usize, pending_count)] = fence;
                    pending_count += 1;
                    self.present_fence_pending[index] = false;
                } else {
                    vk_device.destroyFence(config.logical_device, fence, null);
                }
            }
            if (pending_count == 0) {
                destroySemaphores(vk_device, config.logical_device, old_semaphores);
                destroyImageViews(vk_device, config.logical_device, old_views);
                vk_device.destroySwapchainKHR(config.logical_device, self.handle, null);
            } else {
                retired_swapchains.retireWithFences(
                    vk_device,
                    config.logical_device,
                    self.handle,
                    old_views,
                    old_semaphores,
                    pending_fences[0..@as(usize, pending_count)],
                );
            }
        } else {
            retired_swapchains.retireByFrameDelay(
                vk_device,
                config.logical_device,
                self.handle,
                old_views,
                old_semaphores,
                completed_frame_count,
            );
        }

        self.* = replacement;

        assert(self.handle != .null);
        assert(self.image_count > 0);
    }

    pub fn deinit(
        self: *Swapchain,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);

        if (self.has_present_fences) {
            var pending_fences: [image_count_max]vk.Fence = @splat(.null);
            var pending_count: u32 = 0;
            for (0..@as(usize, self.image_count)) |index| {
                if (self.present_fence_pending[index]) {
                    const fence = self.present_fences[index];
                    assert(fence != .null);
                    pending_fences[@as(usize, pending_count)] = fence;
                    pending_count += 1;
                }
            }
            if (pending_count > 0) {
                _ = vk_device.waitForFences(
                    logical_device,
                    pending_fences[0..@as(usize, pending_count)],
                    .true,
                    std.math.maxInt(u64),
                ) catch |err| {
                    std.log.err("vkWaitForFences failed on swapchain teardown: {t}", .{err});
                };
            }
            destroyFences(
                vk_device,
                logical_device,
                self.present_fences[0..@as(usize, self.image_count)],
            );
        }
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

    pub fn imageSlice(self: *const Swapchain) []const vk.Image {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.images[0..@as(usize, self.image_count)];
    }

    pub fn imageViewSlice(self: *const Swapchain) []const vk.ImageView {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.image_views[0..@as(usize, self.image_count)];
    }

    pub fn renderFinishedSlice(self: *const Swapchain) []const vk.Semaphore {
        assert(self.handle != .null);
        assert(self.image_count > 0);
        assert(self.image_count <= image_count_max);
        return self.render_finished[0..@as(usize, self.image_count)];
    }

    pub fn logSummary(self: *const Swapchain) void {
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
        vk_instance: vk.InstanceWrapper,
        vk_device: vk.DeviceWrapper,
        config: Swapchain.Config,
        old_swapchain: vk.SwapchainKHR,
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

        const surface_format = try chooseSurfaceFormat(surface_support.formatSlice());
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
        const image_sharing_mode: vk.SharingMode = if (shared_queue_family)
            .exclusive
        else
            .concurrent;

        const create_info = vk.SwapchainCreateInfoKHR{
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

        var images: [image_count_max]vk.Image = @splat(.null);
        var image_count_written: u32 = image_count;
        result = try vk_device.getSwapchainImagesKHR(
            config.logical_device,
            handle,
            &image_count_written,
            &images,
        );
        assert(result == .success);
        assert(image_count_written == image_count);

        var image_views: [image_count_max]vk.ImageView = @splat(.null);
        var view_count_created: u32 = 0;
        errdefer destroyImageViews(
            vk_device,
            config.logical_device,
            image_views[0..@as(usize, view_count_created)],
        );

        for (0..@as(usize, image_count)) |image_index| {
            const image = images[image_index];
            assert(image != .null);

            const view_create_info = vk.ImageViewCreateInfo{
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
        var render_finished: [image_count_max]vk.Semaphore = @splat(.null);
        var semaphore_count_created: u32 = 0;
        errdefer destroySemaphores(
            vk_device,
            config.logical_device,
            render_finished[0..@as(usize, semaphore_count_created)],
        );

        const semaphore_create_info = vk.SemaphoreCreateInfo{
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

        var present_fences: [image_count_max]vk.Fence = @splat(.null);
        var fence_count_created: u32 = 0;
        errdefer destroyFences(
            vk_device,
            config.logical_device,
            present_fences[0..@as(usize, fence_count_created)],
        );

        if (config.enable_present_fences) {
            const fence_create_info = vk.FenceCreateInfo{ .flags = .{} };
            for (0..@as(usize, image_count)) |image_index| {
                const fence = try vk_device.createFence(
                    config.logical_device,
                    &fence_create_info,
                    null,
                );
                assert(fence != .null);
                present_fences[image_index] = fence;
                fence_count_created += 1;
            }
        }

        assert(handle != .null);
        assert(view_count_created == image_count);
        assert(semaphore_count_created == image_count);
        assert(!config.enable_present_fences or fence_count_created == image_count);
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
            .has_present_fences = config.enable_present_fences,
            .present_fences = present_fences,
            .present_fence_pending = @splat(false),
        };
    }

    fn destroyFences(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        fences: []vk.Fence,
    ) void {
        assert(fences.len <= image_count_max);

        var fence_index: u32 = @intCast(fences.len);
        while (fence_index > 0) {
            fence_index -= 1;
            const fence = fences[@as(usize, fence_index)];
            assert(fence != .null);
            vk_device.destroyFence(logical_device, fence, null);
            fences[@as(usize, fence_index)] = .null;
            assert(fences[@as(usize, fence_index)] == .null);
        }
    }

    fn destroyImageViews(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        image_views: []vk.ImageView,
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
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        semaphores: []vk.Semaphore,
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
        surface_formats: []const vk.SurfaceFormatKHR,
    ) error{UnsupportedSurfaceFormat}!vk.SurfaceFormatKHR {
        assert(surface_formats.len > 0);

        // Require hardware-encoded sRGB output because clears and shader math output linear light;
        // falling back to a UNORM format would display dark/unencoded colors.
        // TODO(hdr): When adding bloom, SSGI, or emissive HDR lighting, render the scene into an
        // offscreen `r16g16b16a16_sfloat` color target (`color_attachment` + `sampled`) and
        // tone-map into the swapchain. Keep `_srgb` for a fragment-shader tone-map + linear UI
        // pass, or switch to `_unorm` if a compute shader writes directly to the swapchain.
        var rgba_srgb_fallback: ?vk.SurfaceFormatKHR = null;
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

        std.log.err("No supported sRGB swapchain format (b8g8r8a8_srgb or r8g8b8a8_srgb)", .{});
        return error.UnsupportedSurfaceFormat;
    }

    fn choosePresentMode(
        present_modes: []const vk.PresentModeKHR,
        preferred_present_mode: vk.PresentModeKHR,
    ) vk.PresentModeKHR {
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
        capabilities: vk.SurfaceCapabilitiesKHR,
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
        capabilities: vk.SurfaceCapabilitiesKHR,
        drawable_size: Platform.PixelSize,
    ) error{ZeroSwapchainExtent}!vk.Extent2D {
        assert(capabilities.min_image_extent.width <= capabilities.max_image_extent.width);
        assert(capabilities.min_image_extent.height <= capabilities.max_image_extent.height);

        const special_extent = std.math.maxInt(u32);
        const current_extent = capabilities.current_extent;
        const extent: vk.Extent2D = if (current_extent.width != special_extent) blk: {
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
        supported: vk.CompositeAlphaFlagsKHR,
    ) error{UnsupportedCompositeAlpha}!vk.CompositeAlphaFlagsKHR {
        const candidates = [_]vk.CompositeAlphaFlagsKHR{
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

pub const RetiredSwapchains = struct {
    batches: [batch_count_max]Batch = @splat(.{}),
    count: u32 = 0,

    const batch_count_max: u32 = 4;
    // Fallback frame delay when neither `VK_KHR_swapchain_maintenance1` nor
    // `VK_EXT_swapchain_maintenance1` is available (`vkDeviceWaitIdle` does not cover pending
    // presentation engine waits).
    pub const retire_delay_frames: u64 = 4;

    const Batch = struct {
        handle: vk.SwapchainKHR = .null,
        image_views: [Swapchain.image_count_max]vk.ImageView = @splat(.null),
        semaphores: [Swapchain.image_count_max]vk.Semaphore = @splat(.null),
        image_count: u32 = 0,
        fences: [Swapchain.image_count_max]vk.Fence = @splat(.null),
        fence_count: u32 = 0,
        retire_after_frame: u64 = 0,
    };

    pub fn reclaimReady(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        completed_frame_count: u64,
    ) void {
        assert(self.count <= batch_count_max);

        var index: u32 = 0;
        while (index < self.count) {
            const batch = &self.batches[@as(usize, index)];
            const ready = if (batch.fence_count > 0)
                areFencesSignaled(
                    vk_device,
                    logical_device,
                    batch.fences[0..@as(usize, batch.fence_count)],
                )
            else
                completed_frame_count >= batch.retire_after_frame;

            if (ready) {
                self.destroyBatchAt(vk_device, logical_device, index, false);
            } else {
                index += 1;
            }
        }
    }

    pub fn deinit(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
    ) void {
        assert(self.count <= batch_count_max);

        while (self.count > 0) {
            self.destroyBatchAt(vk_device, logical_device, self.count - 1, true);
        }
        assert(self.count == 0);
    }

    fn retireWithFences(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        handle: vk.SwapchainKHR,
        image_views: []vk.ImageView,
        semaphores: []vk.Semaphore,
        pending_fences: []vk.Fence,
    ) void {
        assert(handle != .null);
        assert(image_views.len > 0);
        assert(image_views.len == semaphores.len);
        assert(pending_fences.len > 0);
        assert(pending_fences.len <= Swapchain.image_count_max);

        var batch = self.prepareSlot(vk_device, logical_device, handle, image_views, semaphores);
        batch.fence_count = @intCast(pending_fences.len);
        for (pending_fences, 0..) |*fence, index| {
            assert(fence.* != .null);
            batch.fences[index] = fence.*;
            fence.* = .null;
        }
        self.batches[@as(usize, self.count)] = batch;
        self.count += 1;
    }

    fn retireByFrameDelay(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        handle: vk.SwapchainKHR,
        image_views: []vk.ImageView,
        semaphores: []vk.Semaphore,
        completed_frame_count: u64,
    ) void {
        assert(handle != .null);
        assert(image_views.len > 0);
        assert(image_views.len == semaphores.len);

        var batch = self.prepareSlot(vk_device, logical_device, handle, image_views, semaphores);
        batch.retire_after_frame = completed_frame_count +| retire_delay_frames;
        self.batches[@as(usize, self.count)] = batch;
        self.count += 1;
    }

    fn prepareSlot(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        handle: vk.SwapchainKHR,
        image_views: []vk.ImageView,
        semaphores: []vk.Semaphore,
    ) Batch {
        assert(self.count <= batch_count_max);
        assert(image_views.len <= Swapchain.image_count_max);

        // During rapid continuous resizes before frames present, reclaim the oldest batch first.
        // With present fences this waits for the exact present fences before destroying resources.
        if (self.count == batch_count_max) {
            self.destroyBatchAt(vk_device, logical_device, 0, true);
        }
        assert(self.count < batch_count_max);

        var batch: Batch = .{
            .handle = handle,
            .image_count = @intCast(image_views.len),
        };
        for (image_views, 0..) |*view, index| {
            assert(view.* != .null);
            batch.image_views[index] = view.*;
            view.* = .null;
        }
        for (semaphores, 0..) |*semaphore, index| {
            assert(semaphore.* != .null);
            batch.semaphores[index] = semaphore.*;
            semaphore.* = .null;
        }
        return batch;
    }

    fn areFencesSignaled(
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        fences: []const vk.Fence,
    ) bool {
        assert(fences.len > 0);
        assert(fences.len <= Swapchain.image_count_max);

        for (fences) |fence| {
            assert(fence != .null);
            const status = vk_device.getFenceStatus(logical_device, fence) catch |err| {
                std.log.err("vkGetFenceStatus failed on retired present fence: {t}", .{err});
                return false;
            };
            if (status != .success) return false;
        }
        return true;
    }

    fn destroyBatchAt(
        self: *RetiredSwapchains,
        vk_device: vk.DeviceWrapper,
        logical_device: vk.Device,
        index: u32,
        wait_fences: bool,
    ) void {
        assert(index < self.count);
        assert(self.count <= batch_count_max);

        var batch = self.batches[@as(usize, index)];
        assert(batch.handle != .null);
        assert(batch.image_count > 0);
        assert(batch.image_count <= Swapchain.image_count_max);

        if (batch.fence_count > 0) {
            const fences = batch.fences[0..@as(usize, batch.fence_count)];
            if (wait_fences) {
                const wait_result = vk_device.waitForFences(
                    logical_device,
                    fences,
                    .true,
                    std.math.maxInt(u64),
                ) catch |err| blk: {
                    std.log.err("vkWaitForFences failed on retired swapchain: {t}", .{err});
                    break :blk vk.Result.error_unknown;
                };
                assert(wait_result == .success or wait_result == .error_unknown);
            }
            Swapchain.destroyFences(vk_device, logical_device, fences);
        }
        Swapchain.destroySemaphores(
            vk_device,
            logical_device,
            batch.semaphores[0..@as(usize, batch.image_count)],
        );
        Swapchain.destroyImageViews(
            vk_device,
            logical_device,
            batch.image_views[0..@as(usize, batch.image_count)],
        );
        vk_device.destroySwapchainKHR(logical_device, batch.handle, null);

        const last_index = self.count - 1;
        if (index != last_index) {
            var shift_index = index;
            while (shift_index < last_index) : (shift_index += 1) {
                self.batches[@as(usize, shift_index)] = self.batches[@as(usize, shift_index + 1)];
            }
        }
        self.batches[@as(usize, last_index)] = .{};
        self.count -= 1;
    }
};

pub const SurfaceSupport = struct {
    capabilities: vk.SurfaceCapabilitiesKHR,
    surface_formats: [surface_format_count_max]vk.SurfaceFormatKHR,
    surface_format_count: u32,
    present_modes: [present_mode_count_max]vk.PresentModeKHR,
    present_mode_count: u32,

    const surface_format_count_max: u32 = 64;
    const present_mode_count_max: u32 = 16;

    pub const QueryError =
        error{ NoSurfaceFormats, NoPresentModes } ||
        vk.InstanceWrapper.GetPhysicalDeviceSurfaceCapabilitiesKHRError ||
        vk.InstanceWrapper.GetPhysicalDeviceSurfaceFormatsKHRError ||
        vk.InstanceWrapper.GetPhysicalDeviceSurfacePresentModesKHRError;

    pub fn query(
        vk_instance: vk.InstanceWrapper,
        physical_device: vk.PhysicalDevice,
        surface: vk.SurfaceKHR,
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

        var surface_formats: [surface_format_count_max]vk.SurfaceFormatKHR = undefined;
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

        var present_modes: [present_mode_count_max]vk.PresentModeKHR = undefined;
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

    pub fn logDetails(self: *const SurfaceSupport) void {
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

    fn formatSlice(self: *const SurfaceSupport) []const vk.SurfaceFormatKHR {
        assert(self.surface_format_count > 0);
        assert(self.surface_format_count <= surface_format_count_max);
        return self.surface_formats[0..@as(usize, self.surface_format_count)];
    }

    fn presentModeSlice(self: *const SurfaceSupport) []const vk.PresentModeKHR {
        assert(self.present_mode_count > 0);
        assert(self.present_mode_count <= present_mode_count_max);
        return self.present_modes[0..@as(usize, self.present_mode_count)];
    }
};
