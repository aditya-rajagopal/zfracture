const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const vk = @import("vulkan");

const Platform = @import("../platform.zig");

const Device = @This();

vk_library: Platform.DynamicLibrary,
vk_instance: vk.InstanceWrapper,
instance: vk.Instance,
debug_messenger: ?vk.DebugUtilsMessengerEXT,
surface: vk.SurfaceKHR,
selected_device: SelectedDevice,
memory_properties: vk.PhysicalDeviceMemoryProperties,
logical_device: vk.Device,
vk_device: vk.DeviceWrapper,
graphics_queue: vk.Queue,
present_queue: vk.Queue,

pub const InitConfig = struct {
    platform: *Platform,
    application_name: [:0]const u8,
    enable_validation: bool,
};

pub const SwapchainMaintenanceVariant = enum {
    none,
    khr,
    ext,
};

pub const SelectedDevice = struct {
    handle: vk.PhysicalDevice,
    graphics_queue_family: u32,
    present_queue_family: u32,
    graphics_timestamp_valid_bits: u32,
    supports_compute_on_graphics_queue: bool,
    supports_device_local_host_visible: bool,
    supports_sampler_anisotropy: bool,
    supports_depth_clamp: bool,
    supports_multi_draw_indirect: bool,
    max_bindless_sampled_images: u32,
    max_draw_indirect_count: u32,
    swapchain_maintenance_1: SwapchainMaintenanceVariant,
    properties: vk.PhysicalDeviceProperties,
    driver_properties: vk.PhysicalDeviceDriverProperties,
    score: u32,
};

const Vulkan14FeatureSupport = struct {
    swapchain_maintenance_1: SwapchainMaintenanceVariant,
    sampler_anisotropy: bool,
    depth_clamp: bool,
    multi_draw_indirect: bool,
};

const SurfaceMaintenanceSupport = struct {
    has_khr: bool = false,
    has_ext: bool = false,
};

const QueueSelection = struct {
    graphics_family: u32,
    present_family: u32,
    graphics_timestamp_valid_bits: u32,
    supports_compute: bool,
};

const required_device_extensions = [_][*:0]const u8{
    vk.device_extensions.khr_swapchain.name,
};

pub fn init(config: InitConfig) !Device {
    assert(config.application_name.len > 0);

    var vk_library = try openVulkanLibrary();
    errdefer vk_library.close();

    const get_instance_proc_addr = vk_library.lookup(
        vk.PfnGetInstanceProcAddr,
        "vkGetInstanceProcAddr",
    ) orelse return error.VkGetInstanceProcAddrMissing;
    const vk_base = vk.BaseWrapper.load(get_instance_proc_addr);
    const version: vk.Version = @bitCast(try vk_base.enumerateInstanceVersion());
    std.log.info("Vulkan instance version: {}.{}.{}", .{
        version.major,
        version.minor,
        version.patch,
    });

    var layer_storage: [1][*:0]const u8 = undefined;
    var layer_count: u32 = 0;
    if (config.enable_validation) {
        layer_storage[layer_count] = "VK_LAYER_KHRONOS_validation";
        layer_count += 1;
    }
    const requested_layers = layer_storage[0..layer_count];

    var extension_storage: [6][*:0]const u8 = undefined;
    var extension_count: u32 = 0;
    extension_storage[extension_count] = vk.instance_extensions.khr_surface.name;
    extension_count += 1;
    extension_storage[extension_count] = switch (builtin.os.tag) {
        .macos => vk.instance_extensions.ext_metal_surface.name,
        .windows => vk.instance_extensions.khr_win_32_surface.name,
        else => comptime unreachable,
    };
    extension_count += 1;
    if (config.enable_validation) {
        extension_storage[extension_count] = vk.instance_extensions.ext_debug_utils.name;
        extension_count += 1;
    }

    const surface_maintenance = try validateAndAppendInstanceExtensions(
        vk_base,
        requested_layers,
        &extension_storage,
        &extension_count,
    );
    const requested_extensions = extension_storage[0..extension_count];

    const debug_messenger_create_info = vk.DebugUtilsMessengerCreateInfoEXT{
        .message_severity = .{ .info_ext = true, .warning_ext = true, .error_ext = true },
        .message_type = .{ .general_ext = true, .performance_ext = true, .validation_ext = true },
        .pfn_user_callback = debugUtilsMessengerCallbackEXT,
        .p_user_data = null,
    };
    const app_version: u32 = @bitCast(vk.Version{
        .major = 0,
        .minor = 1,
        .patch = 0,
        .variant = 0,
    });
    const application_info = vk.ApplicationInfo{
        .api_version = vk.API_VERSION_1_4.toU32(),
        .application_version = app_version,
        .engine_version = app_version,
        .p_application_name = config.application_name.ptr,
        .p_engine_name = "Fracture",
    };
    // Intentionally omit `VK_KHR_portability_enumeration`: zfracture targets conformant
    // Vulkan 1.4 drivers (e.g., KosmicKrisp on macOS 26+) without portability-subset workarounds.
    const instance_create_info = vk.InstanceCreateInfo{
        .p_next = if (config.enable_validation) &debug_messenger_create_info else null,
        .p_application_info = &application_info,
        .pp_enabled_layer_names = if (layer_count > 0) requested_layers.ptr else null,
        .enabled_layer_count = layer_count,
        .pp_enabled_extension_names = requested_extensions.ptr,
        .enabled_extension_count = extension_count,
    };

    const instance = try vk_base.createInstance(&instance_create_info, null);
    const vk_instance = vk.InstanceWrapper.load(instance, get_instance_proc_addr);
    errdefer vk_instance.destroyInstance(instance, null);

    const debug_messenger: ?vk.DebugUtilsMessengerEXT = if (config.enable_validation)
        try vk_instance.createDebugUtilsMessengerEXT(instance, &debug_messenger_create_info, null)
    else
        null;
    errdefer if (debug_messenger) |messenger| {
        vk_instance.destroyDebugUtilsMessengerEXT(instance, messenger, null);
    };

    const native = try config.platform.nativeSurface();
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
    errdefer vk_instance.destroySurfaceKHR(instance, surface, null);
    assert(surface != .null);

    const selected_device = try selectPhysicalDevice(
        vk_instance,
        instance,
        surface,
        surface_maintenance,
    );
    logSelectedDevice(selected_device);

    var queue_create_infos: [4]vk.DeviceQueueCreateInfo = undefined;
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

    var features_swapchain_maintenance_1: vk.PhysicalDeviceSwapchainMaintenance1FeaturesKHR = .{
        .swapchain_maintenance_1 = .true,
    };
    var features_14: vk.PhysicalDeviceVulkan14Features = .{
        .p_next = if (selected_device.swapchain_maintenance_1 != .none)
            &features_swapchain_maintenance_1
        else
            null,
        .push_descriptor = .true,
    };
    var features_13: vk.PhysicalDeviceVulkan13Features = .{
        .p_next = &features_14,
        .dynamic_rendering = .true,
        .synchronization_2 = .true,
    };
    var features_12: vk.PhysicalDeviceVulkan12Features = .{
        .p_next = &features_13,
        .descriptor_indexing = .true,
        .shader_sampled_image_array_non_uniform_indexing = .true,
        .descriptor_binding_sampled_image_update_after_bind = .true,
        .descriptor_binding_partially_bound = .true,
        .runtime_descriptor_array = .true,
        .scalar_block_layout = .true,
    };
    // Slang lowers HLSL `SV_VertexID` / `SV_InstanceID` using SPIR-V `BaseVertex` / `BaseInstance`
    // (`DrawParameters`), which requires `shader_draw_parameters` to be enabled on the device.
    var features_11: vk.PhysicalDeviceVulkan11Features = .{
        .p_next = &features_12,
        .shader_draw_parameters = .true,
    };
    const multi_draw_indirect_flag: vk.Bool32 = if (selected_device.supports_multi_draw_indirect)
        .true
    else
        .false;
    var features_2: vk.PhysicalDeviceFeatures2 = .{
        .p_next = &features_11,
        .features = .{
            .multi_draw_indirect = multi_draw_indirect_flag,
            .draw_indirect_first_instance = multi_draw_indirect_flag,
            .sampler_anisotropy = if (selected_device.supports_sampler_anisotropy)
                .true
            else
                .false,
            .depth_clamp = if (selected_device.supports_depth_clamp)
                .true
            else
                .false,
        },
    };

    var device_extension_storage: [2][*:0]const u8 = undefined;
    var device_extension_count: u32 = 0;
    device_extension_storage[device_extension_count] = vk.device_extensions.khr_swapchain.name;
    device_extension_count += 1;
    switch (selected_device.swapchain_maintenance_1) {
        .none => {},
        .khr => {
            device_extension_storage[device_extension_count] =
                vk.device_extensions.khr_swapchain_maintenance_1.name;
            device_extension_count += 1;
        },
        .ext => {
            device_extension_storage[device_extension_count] =
                vk.device_extensions.ext_swapchain_maintenance_1.name;
            device_extension_count += 1;
        },
    }

    const logical_device_create_info = vk.DeviceCreateInfo{
        .p_next = &features_2,
        .flags = .{},
        .queue_create_info_count = queue_count,
        .p_queue_create_infos = &queue_create_infos,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = null,
        .enabled_extension_count = device_extension_count,
        .pp_enabled_extension_names = &device_extension_storage,
        .p_enabled_features = null,
    };

    const logical_device = try vk_instance.createDevice(
        selected_device.handle,
        &logical_device_create_info,
        null,
    );
    const vk_device = vk.DeviceWrapper.load(
        logical_device,
        vk_instance.dispatch.vkGetDeviceProcAddr.?,
    );
    errdefer vk_device.destroyDevice(logical_device, null);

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
    assert(memory_properties.memory_type_count > 0);

    return .{
        .vk_library = vk_library,
        .vk_instance = vk_instance,
        .instance = instance,
        .debug_messenger = debug_messenger,
        .surface = surface,
        .selected_device = selected_device,
        .memory_properties = memory_properties,
        .logical_device = logical_device,
        .vk_device = vk_device,
        .graphics_queue = graphics_queue,
        .present_queue = present_queue,
    };
}

pub fn waitIdle(self: *const Device) void {
    assert(self.surface != .null);
    self.vk_device.deviceWaitIdle(self.logical_device) catch |err| {
        std.log.err("vkDeviceWaitIdle failed during teardown: {t}", .{err});
    };
}

pub fn supportsGpuTimestamps(self: *const Device) bool {
    return self.selected_device.graphics_timestamp_valid_bits > 0 and
        self.selected_device.properties.limits.timestamp_period > 0.0;
}

pub fn deinit(self: *Device) void {
    assert(self.surface != .null);
    self.vk_device.destroyDevice(self.logical_device, null);
    self.vk_instance.destroySurfaceKHR(self.instance, self.surface, null);
    if (self.debug_messenger) |messenger| {
        self.vk_instance.destroyDebugUtilsMessengerEXT(self.instance, messenger, null);
    }
    self.vk_instance.destroyInstance(self.instance, null);
    self.vk_library.close();
    self.* = undefined;
}

fn openVulkanLibrary() error{FailedToLoadLibrary}!Platform.DynamicLibrary {
    switch (builtin.os.tag) {
        .windows => return Platform.DynamicLibrary.open("vulkan-1.dll"),
        .macos => {
            const candidates = [_][:0]const u8{
                "libvulkan.1.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
            };
            var last_err: error{FailedToLoadLibrary} = error.FailedToLoadLibrary;
            for (candidates) |path| {
                return Platform.DynamicLibrary.open(path) catch |err| {
                    last_err = err;
                    continue;
                };
            }
            return last_err;
        },
        else => comptime unreachable,
    }
}

fn selectPhysicalDevice(
    vk_instance: vk.InstanceWrapper,
    instance: vk.Instance,
    surface: vk.SurfaceKHR,
    surface_maintenance: SurfaceMaintenanceSupport,
) !SelectedDevice {
    assert(surface != .null);

    var device_count: u32 = 0;
    var result = try vk_instance.enumeratePhysicalDevices(instance, &device_count, null);
    assert(result == .success);
    if (device_count == 0) return error.NoPhysicalDevicesFound;

    var device_buffer: [16]vk.PhysicalDevice = undefined;
    if (device_count > device_buffer.len) return error.TooManyPhysicalDevices;
    var written: u32 = device_count;
    result = try vk_instance.enumeratePhysicalDevices(instance, &written, &device_buffer);
    assert(result == .success);
    assert(written == device_count);

    var best_device: ?SelectedDevice = null;
    for (device_buffer[0..written]) |physical_device| {
        const candidate = try evaluatePhysicalDevice(
            vk_instance,
            physical_device,
            surface,
            surface_maintenance,
        ) orelse continue;
        if (best_device == null or candidate.score > best_device.?.score) {
            best_device = candidate;
        }
    }

    const selected = best_device orelse return error.NoSuitablePhysicalDevice;
    assert(selected.score >= 100);
    return selected;
}

fn evaluatePhysicalDevice(
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    surface: vk.SurfaceKHR,
    surface_maintenance: SurfaceMaintenanceSupport,
) !?SelectedDevice {
    assert(surface != .null);

    // Query `PhysicalDeviceVulkan12Properties` (which supersedes `PhysicalDeviceDriverProperties`)
    // to retrieve driver info and update-after-bind sampled-image limits in one `p_next` chain.
    var properties_12: vk.PhysicalDeviceVulkan12Properties = undefined;
    properties_12.s_type = .physical_device_vulkan_1_2_properties;
    properties_12.p_next = null;
    var properties2: vk.PhysicalDeviceProperties2 = .{
        .p_next = &properties_12,
        .properties = undefined,
    };
    vk_instance.getPhysicalDeviceProperties2(physical_device, &properties2);

    const driver_properties: vk.PhysicalDeviceDriverProperties = .{
        .driver_id = properties_12.driver_id,
        .driver_name = properties_12.driver_name,
        .driver_info = properties_12.driver_info,
        .conformance_version = properties_12.conformance_version,
    };
    const properties = properties2.properties;
    const device_name = std.mem.sliceTo(&properties.device_name, 0);
    const driver_name = std.mem.sliceTo(&driver_properties.driver_name, 0);
    const driver_info = std.mem.sliceTo(&driver_properties.driver_info, 0);
    const api_version: vk.Version = @bitCast(properties.api_version);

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

    if (properties.api_version < vk.API_VERSION_1_4.toU32()) {
        std.log.info("    Skipped: requires Vulkan 1.4 or newer", .{});
        return null;
    }

    const extension_maintenance = try queryDeviceExtensions(
        vk_instance,
        physical_device,
        surface_maintenance,
    ) orelse {
        std.log.info("    Skipped: missing required device extensions", .{});
        return null;
    };

    const feature_support = queryVulkan14Features(
        vk_instance,
        physical_device,
        extension_maintenance,
    ) orelse {
        std.log.info("    Skipped: missing required Vulkan 1.4 core features", .{});
        return null;
    };

    const queues = try selectQueueFamilies(vk_instance, physical_device, surface) orelse {
        std.log.info("    Skipped: missing graphics+compute or present queue family", .{});
        return null;
    };
    assert(queues.supports_compute);

    if (!try hasSwapchainSupport(vk_instance, physical_device, surface)) {
        std.log.info("    Skipped: swapchain has no surface formats or present modes", .{});
        return null;
    }

    const max_bindless_per_pool = @divFloor(
        properties_12.max_update_after_bind_descriptors_in_all_pools,
        2,
    );
    const max_bindless_sampled_images = @min(
        properties_12.max_per_stage_descriptor_update_after_bind_sampled_images,
        @min(
            properties_12.max_descriptor_set_update_after_bind_sampled_images,
            max_bindless_per_pool,
        ),
    );
    if (max_bindless_sampled_images < 128) {
        std.log.info(
            "    Skipped: bindless sampled-image limit ({d}) below 128",
            .{max_bindless_sampled_images},
        );
        return null;
    }

    const supports_device_local_host_visible = supportsDeviceLocalHostVisibleMemory(
        vk_instance,
        physical_device,
    );
    const score = scorePhysicalDevice(
        properties,
        queues,
        supports_device_local_host_visible,
    );
    std.log.info("    Qualified with score {d}", .{score});

    return .{
        .handle = physical_device,
        .graphics_queue_family = queues.graphics_family,
        .present_queue_family = queues.present_family,
        .graphics_timestamp_valid_bits = queues.graphics_timestamp_valid_bits,
        .supports_compute_on_graphics_queue = queues.supports_compute,
        .supports_device_local_host_visible = supports_device_local_host_visible,
        .supports_sampler_anisotropy = feature_support.sampler_anisotropy,
        .supports_depth_clamp = feature_support.depth_clamp,
        .supports_multi_draw_indirect = feature_support.multi_draw_indirect,
        .max_bindless_sampled_images = max_bindless_sampled_images,
        .max_draw_indirect_count = if (feature_support.multi_draw_indirect)
            properties.limits.max_draw_indirect_count
        else
            0,
        .swapchain_maintenance_1 = feature_support.swapchain_maintenance_1,
        .properties = properties,
        .driver_properties = driver_properties,
        .score = score,
    };
}

fn queryVulkan14Features(
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    extension_maintenance: SwapchainMaintenanceVariant,
) ?Vulkan14FeatureSupport {
    var features_swapchain_maintenance_1: vk.PhysicalDeviceSwapchainMaintenance1FeaturesKHR = .{};
    var features_14: vk.PhysicalDeviceVulkan14Features = .{
        .p_next = if (extension_maintenance != .none) &features_swapchain_maintenance_1 else null,
    };
    var features_13: vk.PhysicalDeviceVulkan13Features = .{ .p_next = &features_14 };
    var features_12: vk.PhysicalDeviceVulkan12Features = .{ .p_next = &features_13 };
    var features_11: vk.PhysicalDeviceVulkan11Features = .{ .p_next = &features_12 };
    var features2: vk.PhysicalDeviceFeatures2 = .{
        .p_next = &features_11,
        .features = .{},
    };
    vk_instance.getPhysicalDeviceFeatures2(physical_device, &features2);

    const has_shader_draw_parameters = features_11.shader_draw_parameters == .true;
    const has_descriptor_indexing = features_12.descriptor_indexing == .true and
        features_12.shader_sampled_image_array_non_uniform_indexing == .true and
        features_12.descriptor_binding_sampled_image_update_after_bind == .true and
        features_12.descriptor_binding_partially_bound == .true and
        features_12.runtime_descriptor_array == .true;
    const has_scalar_block_layout = features_12.scalar_block_layout == .true;
    const has_dynamic_rendering = features_13.dynamic_rendering == .true;
    const has_synchronization_2 = features_13.synchronization_2 == .true;
    const has_push_descriptor = features_14.push_descriptor == .true;
    const has_sampler_anisotropy = features2.features.sampler_anisotropy == .true;
    const has_depth_clamp = features2.features.depth_clamp == .true;
    const has_multi_draw_indirect = features2.features.multi_draw_indirect == .true and
        features2.features.draw_indirect_first_instance == .true;
    const active_maintenance: SwapchainMaintenanceVariant = if (extension_maintenance != .none and
        features_swapchain_maintenance_1.swapchain_maintenance_1 == .true)
        extension_maintenance
    else
        .none;
    std.log.debug(
        "    Vulkan 1.4 features: shader_draw_parameters={}, descriptor_indexing={}, " ++
            "scalar_block_layout={}, dynamic_rendering={}, synchronization_2={}, " ++
            "push_descriptor={}, sampler_anisotropy={}, depth_clamp={}, " ++
            "multi_draw_indirect={}, swapchain_maintenance1={t}",
        .{
            has_shader_draw_parameters,
            has_descriptor_indexing,
            has_scalar_block_layout,
            has_dynamic_rendering,
            has_synchronization_2,
            has_push_descriptor,
            has_sampler_anisotropy,
            has_depth_clamp,
            has_multi_draw_indirect,
            active_maintenance,
        },
    );

    if (!(has_shader_draw_parameters and
        has_descriptor_indexing and
        has_scalar_block_layout and
        has_dynamic_rendering and
        has_synchronization_2 and
        has_push_descriptor))
    {
        return null;
    }
    return .{
        .swapchain_maintenance_1 = active_maintenance,
        .sampler_anisotropy = has_sampler_anisotropy,
        .depth_clamp = has_depth_clamp,
        .multi_draw_indirect = has_multi_draw_indirect,
    };
}

fn queryDeviceExtensions(
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    surface_maintenance: SurfaceMaintenanceSupport,
) !?SwapchainMaintenanceVariant {
    var extension_count: u32 = 0;
    var result = try vk_instance.enumerateDeviceExtensionProperties(
        physical_device,
        null,
        &extension_count,
        null,
    );
    assert(result == .success);

    // Desktop Vulkan drivers routinely expose 200+ device extensions.
    var extension_buffer: [512]vk.ExtensionProperties = undefined;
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
    for (&required_device_extensions) |requested_name| {
        if (!extensionListContains(available_extensions, requested_name)) {
            std.log.debug(
                "    Missing device extension: {s}",
                .{std.mem.sliceTo(requested_name, 0)},
            );
            return null;
        }
    }

    const khr_name = vk.device_extensions.khr_swapchain_maintenance_1.name;
    if (surface_maintenance.has_khr and extensionListContains(available_extensions, khr_name)) {
        return .khr;
    }
    const ext_name = vk.device_extensions.ext_swapchain_maintenance_1.name;
    if (surface_maintenance.has_ext and extensionListContains(available_extensions, ext_name)) {
        return .ext;
    }
    return .none;
}

fn extensionListContains(
    available_extensions: []const vk.ExtensionProperties,
    requested_name: [*:0]const u8,
) bool {
    const requested_slice = std.mem.sliceTo(requested_name, 0);
    for (available_extensions) |available| {
        const available_slice = std.mem.sliceTo(&available.extension_name, 0);
        if (std.mem.eql(u8, requested_slice, available_slice)) return true;
    }
    return false;
}

fn selectQueueFamilies(
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    surface: vk.SurfaceKHR,
) !?QueueSelection {
    assert(surface != .null);

    var family_count: u32 = 0;
    vk_instance.getPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, null);
    if (family_count == 0) return null;

    var family_buffer: [32]vk.QueueFamilyProperties = undefined;
    if (family_count > family_buffer.len) return error.TooManyQueueFamilies;
    var written: u32 = family_count;
    vk_instance.getPhysicalDeviceQueueFamilyProperties(
        physical_device,
        &written,
        &family_buffer,
    );
    assert(written == family_count);

    // Require compute on the graphics queue so compute dispatches (BRDF LUT, Hi-Z, GI) share
    // barriers without queue-family ownership transfers. Prefer a single family that also
    // presents so swapchain images stay in exclusive sharing mode.
    // TODO(compute-queue): Revisit whether a dedicated async compute queue is worthwhile once
    // heavy per-frame compute passes (such as Radiance Cascades GI) are profiled.
    var combined_family: ?u32 = null;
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

        if (has_graphics and has_compute and has_present and combined_family == null) {
            combined_family = family_index;
        }
        if (has_graphics and has_compute and fallback_graphics == null) {
            fallback_graphics = family_index;
        }
        if (has_present and fallback_present == null) {
            fallback_present = family_index;
        }
    }

    if (combined_family) |family_index| {
        assert(family_buffer[@as(usize, family_index)].queue_flags.graphics);
        assert(family_buffer[@as(usize, family_index)].queue_flags.compute);
        return .{
            .graphics_family = family_index,
            .present_family = family_index,
            .graphics_timestamp_valid_bits = family_buffer[@as(usize, family_index)]
                .timestamp_valid_bits,
            .supports_compute = true,
        };
    }

    if (fallback_graphics) |graphics_family| {
        if (fallback_present) |present_family| {
            assert(family_buffer[@as(usize, graphics_family)].queue_flags.graphics);
            assert(family_buffer[@as(usize, graphics_family)].queue_flags.compute);
            return .{
                .graphics_family = graphics_family,
                .present_family = present_family,
                .graphics_timestamp_valid_bits = family_buffer[@as(usize, graphics_family)]
                    .timestamp_valid_bits,
                .supports_compute = true,
            };
        }
    }

    return null;
}

fn hasSwapchainSupport(
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    surface: vk.SurfaceKHR,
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
    vk_instance: vk.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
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
    properties: vk.PhysicalDeviceProperties,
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
        "    Memory: device_local_host_visible={}, swapchain_maintenance1={t}, " ++
            "sampler_anisotropy={} (max={d:.1}x), depth_clamp={}, " ++
            "bindless_images_max={d}, multi_draw_indirect={} (max={d})",
        .{
            selected.supports_device_local_host_visible,
            selected.swapchain_maintenance_1,
            selected.supports_sampler_anisotropy,
            selected.properties.limits.max_sampler_anisotropy,
            selected.supports_depth_clamp,
            selected.max_bindless_sampled_images,
            selected.supports_multi_draw_indirect,
            selected.max_draw_indirect_count,
        },
    );
}

fn debugUtilsMessengerCallbackEXT(
    message_severity: vk.DebugUtilsMessageSeverityFlagsEXT,
    message_types: vk.DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: ?*const vk.DebugUtilsMessengerCallbackDataEXT,
    p_user_data: ?*anyopaque,
) callconv(vk.vulkan_call_conv) vk.Bool32 {
    _ = message_types;
    _ = p_user_data;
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

const ValidateInstanceExtensionsError =
    error{MissingLayerOrExtension} ||
    vk.BaseWrapper.EnumerateInstanceExtensionPropertiesError ||
    vk.BaseWrapper.EnumerateInstanceLayerPropertiesError;

fn validateAndAppendInstanceExtensions(
    vk_base: vk.BaseWrapper,
    requested_layers: []const [*:0]const u8,
    extension_storage: *[6][*:0]const u8,
    extension_count: *u32,
) ValidateInstanceExtensionsError!SurfaceMaintenanceSupport {
    assert(extension_count.* <= 3);

    var buffer_layers: [64]vk.LayerProperties = undefined;
    const layers = try enumerateLayers(vk_base, &buffer_layers);

    search: for (requested_layers) |layer_name| {
        for (layers) |layer| {
            const name: []const u8 = std.mem.sliceTo(&layer.layer_name, 0);
            if (std.mem.eql(u8, std.mem.sliceTo(layer_name, 0), name)) {
                std.log.debug("Layer found: {s}", .{name});
                continue :search;
            }
        }
        std.log.err("Could not find layer: {s}", .{layer_name});
        return error.MissingLayerOrExtension;
    }

    var buffer_extensions: [128]vk.ExtensionProperties = undefined;
    const extensions = try enumerateExtensions(vk_base, null, &buffer_extensions);

    for (extension_storage[0..@as(usize, extension_count.*)]) |extension_name| {
        if (!extensionListContains(extensions, extension_name)) {
            std.log.err("Could not find extension: {s}", .{extension_name});
            return error.MissingLayerOrExtension;
        }
        std.log.debug("Extension found: {s}", .{extension_name});
    }

    var support: SurfaceMaintenanceSupport = .{};
    const has_surface_caps2 = extensionListContains(
        extensions,
        vk.instance_extensions.khr_get_surface_capabilities_2.name,
    );
    if (has_surface_caps2) {
        const has_khr = extensionListContains(
            extensions,
            vk.instance_extensions.khr_surface_maintenance_1.name,
        );
        const has_ext = extensionListContains(
            extensions,
            vk.instance_extensions.ext_surface_maintenance_1.name,
        );
        if (has_khr or has_ext) {
            extension_storage[@as(usize, extension_count.*)] =
                vk.instance_extensions.khr_get_surface_capabilities_2.name;
            extension_count.* += 1;
            if (has_khr) {
                extension_storage[@as(usize, extension_count.*)] =
                    vk.instance_extensions.khr_surface_maintenance_1.name;
                extension_count.* += 1;
                support.has_khr = true;
            }
            if (has_ext) {
                extension_storage[@as(usize, extension_count.*)] =
                    vk.instance_extensions.ext_surface_maintenance_1.name;
                extension_count.* += 1;
                support.has_ext = true;
            }
        }
    }
    assert(extension_count.* <= extension_storage.len);
    return support;
}

fn enumerateExtensions(
    vk_base: vk.BaseWrapper,
    name: ?[*:0]const u8,
    extensions: []vk.ExtensionProperties,
) vk.BaseWrapper.EnumerateInstanceExtensionPropertiesError![]vk.ExtensionProperties {
    var count: u32 = 0;
    var result = try vk_base.enumerateInstanceExtensionProperties(name, &count, null);
    assert(result == .success);
    var written: u32 = @min(@as(u32, @intCast(extensions.len)), count);
    result = try vk_base.enumerateInstanceExtensionProperties(name, &written, extensions.ptr);
    assert(result == .success or result == .incomplete);
    if (builtin.mode == .debug) {
        for (extensions[0..written], 0..) |extension, index| {
            const extension_name: []const u8 = std.mem.sliceTo(&extension.extension_name, 0);
            std.log.debug("Extension[{d}]: {s}", .{ index, extension_name });
        }
    }
    return extensions[0..written];
}

fn enumerateLayers(
    vk_base: vk.BaseWrapper,
    layers: []vk.LayerProperties,
) vk.BaseWrapper.EnumerateInstanceLayerPropertiesError![]vk.LayerProperties {
    var count: u32 = 0;
    var result = try vk_base.enumerateInstanceLayerProperties(&count, null);
    assert(result == .success);
    var written: u32 = @min(@as(u32, @intCast(layers.len)), count);
    result = try vk_base.enumerateInstanceLayerProperties(&written, layers.ptr);
    assert(result == .success or result == .incomplete);
    if (builtin.mode == .debug) {
        for (layers[0..written], 0..) |layer, index| {
            const layer_name: []const u8 = std.mem.sliceTo(&layer.layer_name, 0);
            std.log.debug("Layer[{d}]: {s}", .{ index, layer_name });
        }
    }
    return layers[0..written];
}
