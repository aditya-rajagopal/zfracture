const std = @import("std");
const assert = std.debug.assert;
const vk = @import("vulkan");

const Device = @import("device.zig");
const resources = @import("resources.zig");
const GPUImage = resources.GPUImage;
const LinearClampSampler = resources.LinearClampSampler;
const TransferContext = resources.TransferContext;
const makeColorImageBarrier = resources.makeColorImageBarrier;

const Self = @This();

image: GPUImage,
sampler: LinearClampSampler,

pub const resolution: u32 = 128;
pub const workgroup_size: u32 = 8;

pub const InitError =
    GPUImage.InitError ||
    LinearClampSampler.InitError ||
    GenerateError;

const GenerateError =
    vk.DeviceWrapper.CreateShaderModuleError ||
    vk.DeviceWrapper.CreateDescriptorSetLayoutError ||
    vk.DeviceWrapper.CreatePipelineLayoutError ||
    vk.DeviceWrapper.CreateComputePipelinesError ||
    TransferContext.Error;

const brdf_lut_shader_bytes align(@alignOf(u32)) = @embedFile("brdf_lut_shader").*;

const FormatSelection = struct {
    format: vk.Format,
    binding: u32,
    entry_point: [*:0]const u8,
};

comptime {
    assert(brdf_lut_shader_bytes.len > 0);
    assert(brdf_lut_shader_bytes.len % @sizeOf(u32) == 0);
    assert(resolution > 0);
    assert(resolution % workgroup_size == 0);
}

/// Allocates the read-only 128x128 Split-Sum GGX BRDF integration LUT, generates it once via a
/// temporary compute pipeline on `transfer`, and destroys the compute pipeline before returning.
pub fn init(device: *const Device, transfer: *TransferContext) InitError!Self {
    assert(device.surface != .null);
    assert(device.selected_device.supports_compute_on_graphics_queue);

    const selection = selectFormat(device);

    var image = try GPUImage.init(device, .{
        .width = resolution,
        .height = resolution,
        .mip_levels = 1,
        .format = selection.format,
        .usage = .{ .storage = true, .sampled = true },
        .aspect_mask = .{ .color = true },
    });
    errdefer image.deinit(device);

    var sampler = try LinearClampSampler.init(device);
    errdefer sampler.deinit(device);

    try generateOnGPU(device, transfer, &image, selection);

    image.logSummary("3D Split-Sum BRDF LUT");
    return .{
        .image = image,
        .sampler = sampler,
    };
}

pub fn deinit(self: *Self, device: *const Device) void {
    assert(self.image.image != .null);
    assert(self.sampler.handle != .null);

    self.sampler.deinit(device);
    self.image.deinit(device);
    self.* = undefined;
}

fn selectFormat(device: *const Device) FormatSelection {
    assert(device.surface != .null);

    const preferred_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
        device.selected_device.handle,
        .r16g16_sfloat,
    );
    const preferred_features = preferred_properties.optimal_tiling_features;
    if (preferred_features.storage_image and preferred_features.sampled_image_filter_linear) {
        return .{
            .format = .r16g16_sfloat,
            .binding = 0,
            .entry_point = "computeMainRG16F",
        };
    }

    // Vulkan 1.4 guarantees storage + linear sampling support for `r16g16b16a16_sfloat`.
    const fallback_properties = device.vk_instance.getPhysicalDeviceFormatProperties(
        device.selected_device.handle,
        .r16g16b16a16_sfloat,
    );
    const fallback_features = fallback_properties.optimal_tiling_features;
    assert(fallback_features.storage_image);
    assert(fallback_features.sampled_image_filter_linear);

    std.log.info(
        "BRDF LUT: r16g16_sfloat storage unsupported; falling back to r16g16b16a16_sfloat",
        .{},
    );
    return .{
        .format = .r16g16b16a16_sfloat,
        .binding = 1,
        .entry_point = "computeMainRGBA16F",
    };
}

fn generateOnGPU(
    device: *const Device,
    transfer: *TransferContext,
    image: *const GPUImage,
    selection: FormatSelection,
) GenerateError!void {
    assert(image.image != .null);
    assert(image.view != .null);
    assert(image.width == resolution);
    assert(image.height == resolution);

    const vk_device = device.vk_device;
    const logical_device = device.logical_device;

    const shader_module = try vk_device.createShaderModule(logical_device, &.{
        .code_size = brdf_lut_shader_bytes.len,
        .p_code = @ptrCast(&brdf_lut_shader_bytes),
    }, null);
    defer vk_device.destroyShaderModule(logical_device, shader_module, null);

    const descriptor_bindings = [_]vk.DescriptorSetLayoutBinding{.{
        .binding = selection.binding,
        .descriptor_type = .storage_image,
        .descriptor_count = 1,
        .stage_flags = .{ .compute = true },
    }};
    const descriptor_set_layout = try vk_device.createDescriptorSetLayout(logical_device, &.{
        .flags = .{ .push_descriptor = true },
        .binding_count = descriptor_bindings.len,
        .p_bindings = &descriptor_bindings,
    }, null);
    defer vk_device.destroyDescriptorSetLayout(logical_device, descriptor_set_layout, null);
    assert(descriptor_set_layout != .null);

    const set_layouts = [_]vk.DescriptorSetLayout{descriptor_set_layout};
    const pipeline_layout = try vk_device.createPipelineLayout(logical_device, &.{
        .set_layout_count = set_layouts.len,
        .p_set_layouts = &set_layouts,
        .push_constant_range_count = 0,
        .p_push_constant_ranges = null,
    }, null);
    defer vk_device.destroyPipelineLayout(logical_device, pipeline_layout, null);
    assert(pipeline_layout != .null);

    const create_infos = [_]vk.ComputePipelineCreateInfo{.{
        .stage = .{
            .stage = .{ .compute = true },
            .module = shader_module,
            .p_name = selection.entry_point,
        },
        .layout = pipeline_layout,
        .base_pipeline_handle = .null,
        .base_pipeline_index = -1,
    }};
    var pipelines = [_]vk.Pipeline{.null};
    const result = try vk_device.createComputePipelines(
        logical_device,
        .null,
        &create_infos,
        null,
        &pipelines,
    );
    assert(result == .success);
    assert(pipelines[0] != .null);
    const compute_pipeline = pipelines[0];
    defer vk_device.destroyPipeline(logical_device, compute_pipeline, null);

    const command_buffer = try transfer.begin(device);
    errdefer transfer.cancel();

    const to_storage_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image.image, .{
        .source_stage_mask = .{},
        .source_access_mask = .{},
        .target_stage_mask = .{ .compute_shader = true },
        .target_access_mask = .{ .shader_storage_write = true },
        .old_layout = .undefined,
        .new_layout = .general,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_storage_barriers.len,
        .p_image_memory_barriers = &to_storage_barriers,
    });

    vk_device.cmdBindPipeline(command_buffer, .compute, compute_pipeline);

    const storage_image_infos = [_]vk.DescriptorImageInfo{.{
        .sampler = .null,
        .image_view = image.view,
        .image_layout = .general,
    }};
    vk_device.cmdPushDescriptorSet(command_buffer, .compute, pipeline_layout, 0, &.{.{
        .dst_set = .null,
        .dst_binding = selection.binding,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = .storage_image,
        .p_image_info = &storage_image_infos,
    }});

    const group_count = @divExact(resolution, workgroup_size);
    vk_device.cmdDispatch(command_buffer, group_count, group_count, 1);

    const to_shader_read_barriers = [_]vk.ImageMemoryBarrier2{makeColorImageBarrier(image.image, .{
        .source_stage_mask = .{ .compute_shader = true },
        .source_access_mask = .{ .shader_storage_write = true },
        .target_stage_mask = .{ .fragment_shader = true },
        .target_access_mask = .{ .shader_sampled_read = true },
        .old_layout = .general,
        .new_layout = .shader_read_only_optimal,
    })};
    vk_device.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = to_shader_read_barriers.len,
        .p_image_memory_barriers = &to_shader_read_barriers,
    });

    // Wait on the transfer fence so the LUT is ready for sampling and the temporary compute
    // pipeline can be destroyed safely by the defers above.
    try transfer.submitAndWait(device);
}
