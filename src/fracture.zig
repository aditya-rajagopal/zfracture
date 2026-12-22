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
pub const math = @import("math.zig");
pub const camera = @import("camera.zig");
pub const animation = @import("animation.zig");
pub const HeightMap = @import("height_map.zig");

pub const png = @import("stdx/png.zig");
pub const glb = @import("stdx/glb.zig");
pub const tracer = @import("stdx/tracer.zig");
pub const profile = @import("profiling.zig");

pub const wav = @import("wav.zig");
pub const event = @import("event.zig");
pub const vk = @import("vulkan");

pub const Renderer = @import("renderer.zig");
pub const SoftwareRenderer = @import("software_renderer.zig");
pub const VulkanRenderer = @import("vulkan_renderer.zig");
pub const TexturePremultipliedSRGB = Renderer.TexturePremultipliedSRGB;
pub const TextureSRGB = Renderer.TextureSRGB;
pub const TextureLinear = Renderer.TextureLinear;

pub const SoundSystem = @import("sound.zig");
pub const PlaybackHandle = SoundSystem.PlaybackHandle;

comptime {
    if (Renderer.skin_joint_count_max != animation.joint_count_max) {
        @compileError("Renderer.skin_joint_count_max must match animation.joint_count_max");
    }
}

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
