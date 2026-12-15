// TODO: Move this to a common module? So we can use platform specific code in many places
// TODO: Seperate the win32 code into seperate files that has similar structure to the zig windows
// module
pub const win32 = @import("windows/win32.zig");
pub const appkit = @import("macos/appkit.zig");
pub const XAudio2 = @import("windows/xaudio2.zig");

pub const Platform = @import("platform.zig");

const Types = @import("types.zig");
pub const Color = Types.Color;
pub const Bitmap = @import("bitmap.zig");
pub const shapes = @import("shapes.zig");
pub const collision = @import("collision.zig");

pub const png = @import("stdx/png.zig");
pub const glb = @import("stdx/glb.zig");
pub const tracer = @import("stdx/tracer.zig");
pub const profile = @import("profiling.zig");

pub const wav = @import("wav.zig");
pub const event = @import("event.zig");
pub const vk = @import("vulkan");

// Temporary export for standalone 3D testbeds until 3D rendering compresses into the renderer.
pub const vulkan = struct {
    pub const Device = @import("vulkan/device.zig");
    pub const swapchain = @import("vulkan/swapchain.zig");
    pub const resources = @import("vulkan/resources.zig");
};

pub const Renderer = @import("renderer.zig");
pub const SoftwareRenderer = @import("software_renderer.zig");
pub const VulkanRenderer = @import("vulkan_renderer.zig");
pub const Texture = @import("renderer.zig").Texture;

pub const SoundSystem = @import("sound.zig");
pub const PlaybackHandle = SoundSystem.PlaybackHandle;

// TODO: Move this to some common place
pub fn KB(value: comptime_int) comptime_int {
    return value * 1024;
}

pub fn MB(value: comptime_int) comptime_int {
    return value * 1024 * 1024;
}

pub fn GB(value: comptime_int) comptime_int {
    return value * 1024 * 1024 * 1024;
}
