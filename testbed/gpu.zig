const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");

const fr = @import("fracture");

pub fn main(init: std.process.Init) !void {
    _ = init;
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
        return error.MissingLayer;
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
        return error.MissingExtension;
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

    var count: u32 = 0;
    var result = try vk_instance.enumeratePhysicalDevices(instance, &count, null);
    assert(result == .success);

    var buffer_devices: [8]fr.vk.PhysicalDevice = undefined;
    var written: u32 = @min(count, buffer_devices.len);
    result = try vk_instance.enumeratePhysicalDevices(instance, &written, &buffer_devices);
    assert(result == .success);

    for (buffer_devices[0..written]) |device| {
        var driver_props: fr.vk.PhysicalDeviceDriverProperties = .{
            .driver_id = undefined,
            .driver_name = undefined,
            .driver_info = undefined,
            .conformance_version = undefined,
        };
        var props2: fr.vk.PhysicalDeviceProperties2 = .{
            .p_next = &driver_props,
            .properties = undefined,
        };
        vk_instance.getPhysicalDeviceProperties2(device, &props2);

        std.log.info(
            "Device[{d}]: {s}",
            .{ props2.properties.device_id, std.mem.sliceTo(&props2.properties.device_name, 0) },
        );
        std.log.info("    API version: {}", .{@as(fr.vk.Version, @bitCast(props2.properties.api_version))});
        std.log.info("    Device type: {t}", .{props2.properties.device_type});
        std.log.info(
            "    Driver name: {s}, id: {t}",
            .{ std.mem.sliceTo(&driver_props.driver_name, 0), driver_props.driver_id },
        );
        std.log.info("    Driver info: {s}", .{std.mem.sliceTo(&driver_props.driver_info, 0)});
    }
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

fn enumerateExtensions(
    vk_base: fr.vk.BaseWrapper,
    name: ?[*:0]const u8,
    extensions: []fr.vk.ExtensionProperties,
) ![]fr.vk.ExtensionProperties {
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
) ![]fr.vk.LayerProperties {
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
