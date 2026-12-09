//! Minimal Objective-C runtime bindings for 64-bit macOS (Apple Silicon).
//! On arm64, `objc_msgSend` and `objc_msgSendSuper` handle every return type directly.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;

comptime {
    assert(builtin.target.os.tag == .macos);
    assert(builtin.target.cpu.arch == .aarch64);
}

pub const c = struct {
    pub const OpaqueObject = opaque {};
    pub const OpaqueClass = opaque {};
    pub const OpaqueSelector = opaque {};
    pub const OpaqueIvar = opaque {};

    // Tagged pointers in Objective-C can be unaligned, so keep `id` align(1).
    pub const id = ?*align(1) OpaqueObject;
    pub const Class = ?*OpaqueClass;
    pub const SEL = ?*OpaqueSelector;
    pub const Ivar = ?*OpaqueIvar;
    pub const IMP = ?*const fn () callconv(.c) void;
    pub const BOOL = i8;

    pub const objc_super = extern struct {
        receiver: id,
        super_class: c.Class,
    };

    pub extern "c" fn sel_registerName(name: [*:0]const u8) SEL;
    pub extern "c" fn objc_getClass(name: [*:0]const u8) c.Class;
    pub extern "c" fn objc_allocateClassPair(
        superclass: c.Class,
        name: [*:0]const u8,
        extra_bytes: usize,
    ) c.Class;
    pub extern "c" fn objc_registerClassPair(class: c.Class) void;
    pub extern "c" fn objc_disposeClassPair(class: c.Class) void;
    pub extern "c" fn class_addMethod(
        class: c.Class,
        name: SEL,
        imp: IMP,
        types: [*:0]const u8,
    ) BOOL;
    pub extern "c" fn class_addIvar(
        class: c.Class,
        name: [*:0]const u8,
        size: usize,
        alignment: u8,
        types: [*:0]const u8,
    ) BOOL;
    pub extern "c" fn object_setInstanceVariable(
        object: id,
        name: [*:0]const u8,
        value: ?*anyopaque,
    ) Ivar;
    pub extern "c" fn object_getInstanceVariable(
        object: id,
        name: [*:0]const u8,
        out_value: *?*anyopaque,
    ) Ivar;

    pub extern "c" fn objc_msgSend() void;
    pub extern "c" fn objc_msgSendSuper() void;
    pub extern "c" fn objc_retain(object: id) id;
    pub extern "c" fn objc_release(object: id) void;
    pub extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
    pub extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
};

pub const Sel = struct {
    value: c.SEL,

    pub fn registerName(name: [:0]const u8) Sel {
        return .{ .value = c.sel_registerName(name.ptr) };
    }
};

pub fn sel(name: [:0]const u8) Sel {
    return Sel.registerName(name);
}

pub const AutoreleasePool = opaque {
    pub inline fn init() *AutoreleasePool {
        return @ptrCast(c.objc_autoreleasePoolPush().?);
    }

    pub inline fn deinit(self: *AutoreleasePool) void {
        c.objc_autoreleasePoolPop(self);
    }
};

pub const Object = extern struct {
    value: c.id,

    const send = MsgSend(Object);
    pub const msgSend = send.msgSend;
    pub const msgSendSuper = send.msgSendSuper;

    pub fn fromId(id: anytype) Object {
        comptime assert(@sizeOf(@TypeOf(id)) == @sizeOf(c.id));
        const pointer: c.id = blk: {
            @setRuntimeSafety(false);
            break :blk @ptrCast(id);
        };
        return .{ .value = pointer };
    }

    pub fn retain(self: Object) Object {
        return .{ .value = c.objc_retain(self.value) };
    }

    pub fn release(self: Object) void {
        c.objc_release(self.value);
    }
};

pub const Class = struct {
    value: c.Class,

    const send = MsgSend(Class);
    pub const msgSend = send.msgSend;
    pub const msgSendSuper = send.msgSendSuper;

    pub fn addMethod(self: Class, name: [:0]const u8, imp: anytype) bool {
        const Fn = @TypeOf(imp);
        const fn_info = @typeInfo(Fn).@"fn";
        assert(std.meta.eql(fn_info.attrs.@"callconv", std.lang.CallingConvention.c));
        assert(!fn_info.attrs.varargs);
        assert(fn_info.param_types.len >= 2);
        assert(fn_info.param_types[0] == c.id);
        assert(fn_info.param_types[1] == c.SEL);
        const types = comptime encodeMethod(Fn);
        return c.class_addMethod(self.value, sel(name).value, @ptrCast(&imp), types.ptr) != 0;
    }
};

pub fn getClass(name: [:0]const u8) ?Class {
    return .{ .value = c.objc_getClass(name.ptr) orelse return null };
}

pub fn allocateClassPair(superclass: ?Class, name: [:0]const u8) ?Class {
    const parent = if (superclass) |class| class.value else null;
    return .{ .value = c.objc_allocateClassPair(parent, name.ptr, 0) orelse return null };
}

pub fn registerClassPair(class: Class) void {
    c.objc_registerClassPair(class.value);
}

pub fn disposeClassPair(class: Class) void {
    c.objc_disposeClassPair(class.value);
}

fn MsgSend(comptime Target: type) type {
    return struct {
        pub fn msgSend(
            target: Target,
            comptime Return: type,
            selector_raw: anytype,
            args: anytype,
        ) Return {
            const is_object = Return == Object;
            const RealReturn = if (is_object) c.id else Return;
            const selector: Sel = switch (@TypeOf(selector_raw)) {
                Sel => selector_raw,
                else => sel(selector_raw),
            };
            const Fn = MsgSendFn(RealReturn, @TypeOf(target.value), @TypeOf(args));
            const fn_ptr: *const Fn = @ptrCast(@alignCast(&c.objc_msgSend));
            const unwrapped = unwrapArgs(args);
            const result = @call(.auto, fn_ptr, .{ target.value, selector.value } ++ unwrapped);
            if (!is_object) return result;
            return .{ .value = result };
        }

        pub fn msgSendSuper(
            target: Target,
            superclass: Class,
            comptime Return: type,
            selector_raw: anytype,
            args: anytype,
        ) Return {
            const is_object = Return == Object;
            const RealReturn = if (is_object) c.id else Return;
            const selector: Sel = switch (@TypeOf(selector_raw)) {
                Sel => selector_raw,
                else => sel(selector_raw),
            };
            const Fn = MsgSendFn(RealReturn, *c.objc_super, @TypeOf(args));
            const fn_ptr: *const Fn = @ptrCast(@alignCast(&c.objc_msgSendSuper));
            var super: c.objc_super = .{
                .receiver = target.value,
                .super_class = superclass.value,
            };
            const unwrapped = unwrapArgs(args);
            const result = @call(.auto, fn_ptr, .{ &super, selector.value } ++ unwrapped);
            if (!is_object) return result;
            return .{ .value = result };
        }
    };
}

fn MsgSendFn(comptime Return: type, comptime Target: type, comptime Args: type) type {
    const args_info = @typeInfo(Args).@"struct";
    assert(args_info.is_tuple);
    assert(@sizeOf(Target) == @sizeOf(c.id));

    var param_types: [args_info.field_types.len + 2]type = undefined;
    param_types[0] = Target;
    param_types[1] = c.SEL;
    for (args_info.field_types, 0..) |field_type, index| {
        param_types[index + 2] = unwrapType(field_type);
    }
    return @Fn(&param_types, &@splat(.{}), Return, .{ .@"callconv" = .c });
}

fn UnwrappedArgs(comptime Args: type) type {
    const field_types = @typeInfo(Args).@"struct".field_types;
    var types: [field_types.len]type = undefined;
    for (field_types, 0..) |field_type, index| types[index] = unwrapType(field_type);
    return @Tuple(&types);
}

fn unwrapType(comptime T: type) type {
    if (T == Object) return c.id;
    if (T == Class) return c.Class;
    if (T == Sel) return c.SEL;

    switch (@typeInfo(T)) {
        .int, .float, .bool, .void, .@"enum", .pointer => {},
        .optional => |opt| {
            if (@typeInfo(opt.child) != .pointer) {
                @compileError("msgSend: optional argument must wrap a pointer: " ++ @typeName(T));
            }
        },
        .@"struct" => |info| {
            if (info.layout != .@"extern" and info.layout != .@"bitpack") {
                @compileError("msgSend: struct must be extern or bitpack: " ++ @typeName(T));
            }
        },
        .@"union" => |info| {
            if (info.layout != .@"extern") {
                @compileError("msgSend: union must be extern: " ++ @typeName(T));
            }
        },
        else => @compileError("msgSend: type is not C-ABI compatible: " ++ @typeName(T)),
    }
    return T;
}

inline fn unwrapArgs(args: anytype) UnwrappedArgs(@TypeOf(args)) {
    const field_types = @typeInfo(@TypeOf(args)).@"struct".field_types;
    var result: UnwrappedArgs(@TypeOf(args)) = undefined;
    inline for (field_types, 0..) |FieldType, index| {
        result[index] = if (FieldType == Object or FieldType == Class or FieldType == Sel)
            args[index].value
        else
            args[index];
    }
    return result;
}

fn encodeMethod(comptime Fn: type) [:0]const u8 {
    comptime {
        const fn_info = @typeInfo(Fn).@"fn";
        var encoded: []const u8 = encodeType(fn_info.return_type.?);
        for (fn_info.param_types) |param_type| {
            encoded = encoded ++ encodeType(param_type.?);
        }
        return encoded ++ "";
    }
}

fn encodeType(comptime T: type) []const u8 {
    return switch (T) {
        i8, c_char => "c",
        i16, c_short => "s",
        i32, c_int => "i",
        c_long => "l",
        i64, isize, c_longlong => "q",
        u8 => "C",
        u16, c_ushort => "S",
        u32, c_uint => "I",
        c_ulong => "L",
        u64, usize, c_ulonglong => "Q",
        f32 => "f",
        f64 => "d",
        bool => "B",
        void, anyopaque => "v",
        [*c]u8, [*c]const u8, [*:0]u8, [*:0]const u8 => "*",
        c.SEL, Sel => ":",
        c.Class, Class => "#",
        c.id, Object => "@",
        else => switch (@typeInfo(T)) {
            .@"opaque" => "v",
            .@"enum" => |info| encodeType(info.tag_type),
            .@"struct" => |info| switch (info.layout) {
                .@"bitpack" => encodeType(info.backing_integer.?),
                .@"extern" => blk: {
                    var iterator = std.mem.splitBackwardsScalar(u8, @typeName(T), '.');
                    var out: []const u8 = "{" ++ iterator.first() ++ "=";
                    for (info.field_types) |field_type| {
                        out = out ++ encodeType(field_type);
                    }
                    break :blk out ++ "}";
                },
                else => @compileError(
                    "encodeType: struct must be extern or bitpack: " ++ @typeName(T),
                ),
            },
            .optional => |opt| switch (@typeInfo(opt.child)) {
                .pointer => encodeType(opt.child),
                else => @compileError("encodeType: unsupported optional: " ++ @typeName(T)),
            },
            .pointer => |ptr| "^" ++ encodeType(ptr.child),
            else => @compileError("encodeType: unsupported type: " ++ @typeName(T)),
        },
    };
}
