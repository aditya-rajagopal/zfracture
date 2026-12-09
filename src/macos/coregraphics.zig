//! Minimal CoreGraphics and IOKit bindings for 64-bit macOS (Apple Silicon).
//! Replaces build-time C header translation after Zig 0.18 removed `addTranslateC`.
const std = @import("std");
const builtin = @import("builtin");

comptime {
    std.debug.assert(builtin.target.os.tag == .macos);
    std.debug.assert(builtin.target.cpu.arch == .aarch64);
}

pub const CFTypeRef = ?*const anyopaque;
pub const CFString = opaque {};
pub const CFStringRef = ?*const CFString;
pub const CGContext = opaque {};
pub const CGContextRef = ?*CGContext;
pub const CGColorSpace = opaque {};
pub const CGColorSpaceRef = ?*CGColorSpace;
pub const CGImage = opaque {};
pub const CGImageRef = ?*CGImage;
pub const CGEvent = opaque {};
pub const CGEventRef = ?*CGEvent;
pub const CGEventSource = opaque {};
pub const CGEventSourceRef = ?*CGEventSource;

pub const CGFloat = f64;
pub const CGBitmapInfo = u32;
pub const CGInterpolationQuality = i32;
pub const CGError = i32;
pub const CGDirectDisplayID = u32;
pub const CGMouseButton = u32;
pub const CGEventType = u32;
pub const CGEventField = u32;

pub const CGPoint = extern struct {
    x: CGFloat = 0,
    y: CGFloat = 0,
};

pub const CGSize = extern struct {
    width: CGFloat = 0,
    height: CGFloat = 0,
};

pub const CGRect = extern struct {
    origin: CGPoint = .{},
    size: CGSize = .{},
};

pub const kCGImageAlphaNoneSkipFirst: CGBitmapInfo = 6;
pub const kCGBitmapByteOrder32Little: CGBitmapInfo = 8192;
pub const kCGInterpolationNone: CGInterpolationQuality = 1;
pub const kCGMouseButtonCenter: CGMouseButton = 2;
pub const kCGEventOtherMouseDragged: CGEventType = 27;
pub const kCGMouseEventButtonNumber: CGEventField = 3;

// Modifier masks from IOKit/hidsystem/IOLLEvent.h.
pub const NX_ALPHASHIFTMASK: usize = 0x00010000;
pub const NX_COMMANDMASK: usize = 0x00100000;
pub const NX_DEVICELCTLKEYMASK: usize = 0x00000001;
pub const NX_DEVICELSHIFTKEYMASK: usize = 0x00000002;
pub const NX_DEVICERALTKEYMASK: usize = 0x00000040;

pub extern const kCGColorSpaceSRGB: CFStringRef;

pub extern "c" fn CFRelease(cf: CFTypeRef) void;
pub extern "c" fn CGColorSpaceCreateWithName(name: CFStringRef) CGColorSpaceRef;
pub extern "c" fn CGColorSpaceRelease(space: CGColorSpaceRef) void;
pub extern "c" fn CGImageRelease(image: CGImageRef) void;

pub extern "c" fn CGContextSaveGState(context: CGContextRef) void;
pub extern "c" fn CGContextRestoreGState(context: CGContextRef) void;
pub extern "c" fn CGContextScaleCTM(context: CGContextRef, sx: CGFloat, sy: CGFloat) void;
pub extern "c" fn CGContextTranslateCTM(context: CGContextRef, tx: CGFloat, ty: CGFloat) void;
pub extern "c" fn CGContextDrawImage(context: CGContextRef, rect: CGRect, image: CGImageRef) void;
pub extern "c" fn CGContextSetInterpolationQuality(
    context: CGContextRef,
    quality: CGInterpolationQuality,
) void;
pub extern "c" fn CGContextRelease(context: CGContextRef) void;

pub extern "c" fn CGBitmapContextCreate(
    data: ?*anyopaque,
    width: usize,
    height: usize,
    bits_per_component: usize,
    bytes_per_row: usize,
    space: CGColorSpaceRef,
    bitmap_info: CGBitmapInfo,
) CGContextRef;
pub extern "c" fn CGBitmapContextGetData(context: CGContextRef) ?*anyopaque;
pub extern "c" fn CGBitmapContextGetWidth(context: CGContextRef) usize;
pub extern "c" fn CGBitmapContextGetHeight(context: CGContextRef) usize;
pub extern "c" fn CGBitmapContextCreateImage(context: CGContextRef) CGImageRef;

pub extern "c" fn CGMainDisplayID() CGDirectDisplayID;
pub extern "c" fn CGDisplayBounds(display: CGDirectDisplayID) CGRect;
pub extern "c" fn CGWarpMouseCursorPosition(new_cursor_position: CGPoint) CGError;

pub extern "c" fn CGEventCreate(source: CGEventSourceRef) CGEventRef;
pub extern "c" fn CGEventCreateMouseEvent(
    source: CGEventSourceRef,
    mouse_type: CGEventType,
    mouse_cursor_position: CGPoint,
    mouse_button: CGMouseButton,
) CGEventRef;
pub extern "c" fn CGEventGetLocation(event: CGEventRef) CGPoint;
pub extern "c" fn CGEventSetIntegerValueField(
    event: CGEventRef,
    field: CGEventField,
    value: i64,
) void;
