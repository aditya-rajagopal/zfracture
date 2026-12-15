const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

const assert = switch (builtin.mode) {
    .debug => std.debug.assert,
    .fast, .safe, .small => struct {
        inline fn assert(condition: bool) void {
            if (!condition) unreachable;
        }
    }.assert,
};

pub const glb_magic: u32 = 0x46546C67; // "glTF" in little-endian ASCII.
pub const glb_version_supported: u32 = 2;
pub const header_size_bytes: u32 = 12;
pub const chunk_header_size_bytes: u32 = 8;
pub const scene_depth_hard_max: u32 = 64;

pub const Error = error{
    ParseFailed,
    OutOfMemory,
    ReadFailed,
    WriteFailed,
};

pub const Config = struct {
    file_bytes_max: u32 = 128 * 1024 * 1024,
    json_bytes_max: u32 = 16 * 1024 * 1024,
    json_value_bytes_max: u32 = 256 * 1024,
    bin_bytes_max: u32 = 128 * 1024 * 1024,
    chunk_count_max: u32 = 64,
    scene_depth_max: u32 = scene_depth_hard_max,
    scene_count_max: u32 = 64,
    node_count_max: u32 = 16_384,
    mesh_count_max: u32 = 4_096,
    primitive_count_max: u32 = 16_384,
    accessor_count_max: u32 = 32_768,
    buffer_view_count_max: u32 = 16_384,
    material_count_max: u32 = 4_096,
    texture_count_max: u32 = 4_096,
    sampler_count_max: u32 = 512,
    image_count_max: u32 = 4_096,
    skin_count_max: u32 = 512,
    skin_joint_count_max: u32 = 1_024,
    animation_count_max: u32 = 1_024,
    animation_channel_count_max: u32 = 16_384,
    camera_count_max: u32 = 256,
    vertices_per_primitive_max: u32 = 1_048_576,
    indices_per_primitive_max: u32 = 4_194_304,

    pub const default: Config = .{};
};

pub const ChunkType = enum(u32) {
    json = 0x4E4F534A, // "JSON"
    bin = 0x004E4942, // "BIN\0"
    _,
};

pub const ComponentType = enum(u32) {
    i8 = 5120,
    u8 = 5121,
    i16 = 5122,
    u16 = 5123,
    u32 = 5125,
    f32 = 5126,

    pub fn byteSize(self: ComponentType) u32 {
        return switch (self) {
            .i8, .u8 => 1,
            .i16, .u16 => 2,
            .u32, .f32 => 4,
        };
    }

    pub fn fromRaw(raw: u32) ?ComponentType {
        return switch (raw) {
            5120 => .i8,
            5121 => .u8,
            5122 => .i16,
            5123 => .u16,
            5125 => .u32,
            5126 => .f32,
            else => null,
        };
    }
};

pub const ElementType = enum {
    scalar,
    vec2,
    vec3,
    vec4,
    mat2,
    mat3,
    mat4,

    pub fn componentCount(self: ElementType) u32 {
        return switch (self) {
            .scalar => 1,
            .vec2 => 2,
            .vec3 => 3,
            .vec4 => 4,
            .mat2 => 4,
            .mat3 => 9,
            .mat4 => 16,
        };
    }

    /// Packed element byte size per glTF 2.0 §3.6.2.4, including 4-byte column alignment for
    /// 1-byte and 2-byte matrix components (`MAT2`/`MAT3`).
    pub fn byteSize(self: ElementType, component_type: ComponentType) u32 {
        const component_size = component_type.byteSize();
        return switch (self) {
            .scalar, .vec2, .vec3, .vec4, .mat4 => self.componentCount() * component_size,
            .mat2 => switch (component_size) {
                1 => 8, // 2 columns x 2 bytes, each column padded to 4 bytes.
                2 => 8, // 2 columns x 4 bytes.
                4 => 16,
                else => unreachable,
            },
            .mat3 => switch (component_size) {
                1 => 12, // 3 columns x 3 bytes, each column padded to 4 bytes.
                2 => 24, // 3 columns x 6 bytes, each column padded to 8 bytes.
                4 => 36,
                else => unreachable,
            },
        };
    }

    pub fn fromName(name: []const u8) ?ElementType {
        if (std.mem.eql(u8, name, "SCALAR")) return .scalar;
        if (std.mem.eql(u8, name, "VEC2")) return .vec2;
        if (std.mem.eql(u8, name, "VEC3")) return .vec3;
        if (std.mem.eql(u8, name, "VEC4")) return .vec4;
        if (std.mem.eql(u8, name, "MAT2")) return .mat2;
        if (std.mem.eql(u8, name, "MAT3")) return .mat3;
        if (std.mem.eql(u8, name, "MAT4")) return .mat4;
        return null;
    }
};

pub const BufferViewTarget = enum(u32) {
    array_buffer = 34962,
    element_array_buffer = 34963,
};

pub const BufferView = struct {
    byte_offset: u32,
    byte_length: u32,
    byte_stride: ?u32,
    target: ?BufferViewTarget,
};

pub const Accessor = struct {
    buffer_view: ?u32,
    byte_offset: u32,
    component_type: ComponentType,
    normalized: bool,
    count: u32,
    element_type: ElementType,
    min: ?[]const f32,
    max: ?[]const f32,
};

pub const PrimitiveMode = enum(u32) {
    points = 0,
    lines = 1,
    line_loop = 2,
    line_strip = 3,
    triangles = 4,
    triangle_strip = 5,
    triangle_fan = 6,

    pub fn fromRaw(raw: u32) ?PrimitiveMode {
        return switch (raw) {
            0 => .points,
            1 => .lines,
            2 => .line_loop,
            3 => .line_strip,
            4 => .triangles,
            5 => .triangle_strip,
            6 => .triangle_fan,
            else => null,
        };
    }
};

pub const PrimitiveAttributes = struct {
    position: u32,
    normal: ?u32 = null,
    tangent: ?u32 = null,
    texcoord_0: ?u32 = null,
    texcoord_1: ?u32 = null,
    color_0: ?u32 = null,
    joints_0: ?u32 = null,
    weights_0: ?u32 = null,
};

pub const MorphTarget = struct {
    position: ?u32 = null,
    normal: ?u32 = null,
    tangent: ?u32 = null,
};

pub const Primitive = struct {
    attributes: PrimitiveAttributes,
    indices: ?u32,
    material: ?u32,
    mode: PrimitiveMode,
    targets: []const MorphTarget,
};

pub const Mesh = struct {
    name: ?[]const u8,
    primitives: []const Primitive,
    weights: []const f32,
};

pub const TRS = struct {
    translation: [3]f32 = .{ 0.0, 0.0, 0.0 },
    rotation: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 }, // Unit Hamilton quaternion (x, y, z, w).
    scale: [3]f32 = .{ 1.0, 1.0, 1.0 },
};

pub const NodeTransform = union(enum) {
    matrix: [16]f32, // Column-major 4x4 matrix.
    trs: TRS,

    pub fn toMatrix(self: NodeTransform) [16]f32 {
        return switch (self) {
            .matrix => |matrix| matrix,
            .trs => |trs| matrixFromTRS(trs),
        };
    }
};

pub const Node = struct {
    name: ?[]const u8,
    children: []const u32,
    mesh: ?u32,
    skin: ?u32,
    camera: ?u32,
    transform: NodeTransform,
};

pub const Scene = struct {
    name: ?[]const u8,
    nodes: []const u32,
};

pub const AlphaMode = enum {
    @"opaque",
    mask,
    blend,
};

pub const TextureRef = struct {
    index: u32,
    texcoord: u32 = 0,
};

pub const NormalTextureRef = struct {
    index: u32,
    texcoord: u32 = 0,
    scale: f32 = 1.0,
};

pub const OcclusionTextureRef = struct {
    index: u32,
    texcoord: u32 = 0,
    strength: f32 = 1.0,
};

pub const PBRMetallicRoughness = struct {
    base_color_factor: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    base_color_texture: ?TextureRef = null,
    metallic_factor: f32 = 1.0,
    roughness_factor: f32 = 1.0,
    metallic_roughness_texture: ?TextureRef = null,
};

pub const Material = struct {
    name: ?[]const u8,
    pbr_metallic_roughness: PBRMetallicRoughness,
    normal_texture: ?NormalTextureRef,
    occlusion_texture: ?OcclusionTextureRef,
    emissive_texture: ?TextureRef,
    emissive_factor: [3]f32,
    alpha_mode: AlphaMode,
    alpha_cutoff: f32,
    double_sided: bool,
};

pub const FilterMode = enum(u32) {
    nearest = 9728,
    linear = 9729,
    nearest_mipmap_nearest = 9984,
    linear_mipmap_nearest = 9985,
    nearest_mipmap_linear = 9986,
    linear_mipmap_linear = 9987,
};

pub const WrapMode = enum(u32) {
    clamp_to_edge = 33071,
    mirrored_repeat = 33648,
    repeat = 10497,
};

pub const Sampler = struct {
    name: ?[]const u8,
    mag_filter: ?FilterMode,
    min_filter: ?FilterMode,
    wrap_s: WrapMode,
    wrap_t: WrapMode,
};

pub const Texture = struct {
    name: ?[]const u8,
    sampler: ?u32,
    source: ?u32,
};

pub const MimeType = enum {
    png,
    jpeg,
    unknown,
};

pub const Image = struct {
    name: ?[]const u8,
    buffer_view: u32,
    mime_type: MimeType,
};

pub const Skin = struct {
    name: ?[]const u8,
    inverse_bind_matrices: ?u32,
    skeleton: ?u32,
    joints: []const u32,
};

pub const Interpolation = enum {
    linear,
    step,
    cubicspline,
};

pub const AnimationPath = enum {
    translation,
    rotation,
    scale,
    weights,
};

pub const AnimationSampler = struct {
    input: u32,
    interpolation: Interpolation,
    output: u32,
};

pub const AnimationChannel = struct {
    sampler: u32,
    target_node: ?u32,
    target_path: AnimationPath,
};

pub const Animation = struct {
    name: ?[]const u8,
    channels: []const AnimationChannel,
    samplers: []const AnimationSampler,
};

pub const PerspectiveCamera = struct {
    aspect_ratio: ?f32,
    yfov_radians: f32,
    znear: f32,
    zfar: ?f32,
};

pub const OrthographicCamera = struct {
    xmag: f32,
    ymag: f32,
    znear: f32,
    zfar: f32,
};

pub const CameraProjection = union(enum) {
    perspective: PerspectiveCamera,
    orthographic: OrthographicCamera,
};

pub const Camera = struct {
    name: ?[]const u8,
    projection: CameraProjection,
};

pub const AABB = struct {
    min: [3]f32,
    max: [3]f32,
};

pub const VisitedNode = struct {
    node_index: u32,
    world_matrix: [16]f32,
    is_mirrored: bool,
};

/// Non-recursive pre-order depth-first scene-graph walker using an O(depth) cursor stack
/// bounded by `scene_depth_hard_max`, supporting arbitrarily wide sibling fan-out.
pub const SceneWalker = struct {
    document: *const Document,
    root_nodes: []const u32,
    next_root_index: u32 = 0,
    stack: [scene_depth_hard_max]StackFrame = undefined,
    stack_count: u32 = 0,

    const StackFrame = struct {
        node_index: u32,
        world_matrix: [16]f32,
        next_child_index: u32,
    };

    pub fn next(self: *SceneWalker, diagnostic: ?*?[]const u8) Error!?VisitedNode {
        assert(self.stack_count <= scene_depth_hard_max);

        while (self.stack_count > 0) {
            const top = &self.stack[@as(usize, self.stack_count - 1)];
            assert(top.node_index < self.document.nodes.len);
            const children = self.document.nodes[@as(usize, top.node_index)].children;
            if (top.next_child_index < children.len) {
                const child_index = children[@as(usize, top.next_child_index)];
                top.next_child_index += 1;
                assert(child_index < self.document.nodes.len);
                assert(self.stack_count < scene_depth_hard_max);

                const child_node = self.document.nodes[@as(usize, child_index)];
                const world_matrix = multiplyMatrix4(
                    top.world_matrix,
                    child_node.transform.toMatrix(),
                );
                if (!isFiniteValue([16]f32, world_matrix)) {
                    return fail(diagnostic, "Scene node world matrix overflowed to non-finite");
                }
                const determinant = upper3x3Determinant(world_matrix);
                if (!std.math.isFinite(determinant)) {
                    return fail(diagnostic, "Scene node world matrix determinant overflowed");
                }
                self.stack[@as(usize, self.stack_count)] = .{
                    .node_index = child_index,
                    .world_matrix = world_matrix,
                    .next_child_index = 0,
                };
                self.stack_count += 1;
                return .{
                    .node_index = child_index,
                    .world_matrix = world_matrix,
                    .is_mirrored = determinant < 0.0,
                };
            }
            self.stack_count -= 1;
        }

        if (self.next_root_index >= self.root_nodes.len) return null;
        const root_index = self.root_nodes[@as(usize, self.next_root_index)];
        self.next_root_index += 1;
        assert(root_index < self.document.nodes.len);

        const root_node = self.document.nodes[@as(usize, root_index)];
        const world_matrix = root_node.transform.toMatrix();
        if (!isFiniteValue([16]f32, world_matrix)) {
            return fail(diagnostic, "Scene node world matrix overflowed to non-finite");
        }
        const determinant = upper3x3Determinant(world_matrix);
        if (!std.math.isFinite(determinant)) {
            return fail(diagnostic, "Scene node world matrix determinant overflowed");
        }
        self.stack[0] = .{
            .node_index = root_index,
            .world_matrix = world_matrix,
            .next_child_index = 0,
        };
        self.stack_count = 1;
        return .{
            .node_index = root_index,
            .world_matrix = world_matrix,
            .is_mirrored = determinant < 0.0,
        };
    }
};

/// Validated binary glTF 2.0 document owned completely by the caller's scratch `arena`.
pub const Document = struct {
    bin: []const u8,
    default_scene: ?u32,
    scenes: []const Scene,
    /// In-degree-0 root nodes across the entire node forest (used when `scenes` is empty).
    root_nodes: []const u32,
    nodes: []const Node,
    meshes: []const Mesh,
    accessors: []const Accessor,
    buffer_views: []const BufferView,
    materials: []const Material,
    textures: []const Texture,
    samplers: []const Sampler,
    images: []const Image,
    skins: []const Skin,
    animations: []const Animation,
    cameras: []const Camera,

    const ResolvedAccessor = struct {
        component_type: ComponentType,
        normalized: bool,
        count: u32,
        element_size: u32,
        stride: u32,
        base_offset: ?usize,
    };

    /// Returns a direct zero-copy slice into `self.bin` when the accessor is tightly packed,
    /// non-normalized, host-aligned, matches `T` exactly, and (for float types) contains only
    /// finite values. Float validation scans the slice in O(N); hoist outside element loops.
    /// Returns `null` when strided, normalized, zero-backed, unaligned, or non-finite (fall back
    /// to `readElement`/`writeAccessor` to decode or surface the error diagnostic).
    pub fn accessorSlice(
        self: *const Document,
        accessor_index: u32,
        comptime T: type,
    ) ?[]const T {
        assert(accessor_index < self.accessors.len);
        if (comptime builtin.cpu.arch.endian() != .little) return null;

        const accessor = self.accessors[@as(usize, accessor_index)];
        if (accessor.normalized) return null;
        const buffer_view_index = accessor.buffer_view orelse return null;
        if (!matchesDirectType(accessor, T)) return null;

        const buffer_view = self.buffer_views[@as(usize, buffer_view_index)];
        if (buffer_view.byte_stride) |stride| {
            if (stride != @sizeOf(T)) return null;
        }

        const byte_start: usize = @as(usize, buffer_view.byte_offset) +
            @as(usize, accessor.byte_offset);
        const byte_length: usize = @as(usize, accessor.count) * @sizeOf(T);
        assert(byte_start <= self.bin.len);
        assert(byte_length <= self.bin.len - byte_start);

        const slice = self.bin[byte_start..][0..byte_length];
        if (@intFromPtr(slice.ptr) % @alignOf(T) != 0) return null;

        const typed_ptr: [*]const T = @ptrCast(@alignCast(slice.ptr));
        const direct = typed_ptr[0..@as(usize, accessor.count)];
        if (comptime containsFloat(T)) {
            for (direct) |item| {
                if (!isFiniteValue(T, item)) return null;
            }
        }
        return direct;
    }

    fn resolveAccessor(
        self: *const Document,
        accessor_index: u32,
        comptime OutT: type,
        diagnostic: ?*?[]const u8,
    ) Error!ResolvedAccessor {
        assert(accessor_index < self.accessors.len);
        const accessor = self.accessors[@as(usize, accessor_index)];
        try validateReadOutputType(accessor, OutT, diagnostic);

        const element_size = accessor.element_type.byteSize(accessor.component_type);
        if (accessor.buffer_view) |buffer_view_index| {
            const buffer_view = self.buffer_views[@as(usize, buffer_view_index)];
            const stride = buffer_view.byte_stride orelse element_size;
            const base_offset: usize = @as(usize, buffer_view.byte_offset) +
                @as(usize, accessor.byte_offset);
            assert(base_offset <= self.bin.len);
            return .{
                .component_type = accessor.component_type,
                .normalized = accessor.normalized,
                .count = accessor.count,
                .element_size = element_size,
                .stride = stride,
                .base_offset = base_offset,
            };
        }
        return .{
            .component_type = accessor.component_type,
            .normalized = accessor.normalized,
            .count = accessor.count,
            .element_size = element_size,
            .stride = element_size,
            .base_offset = null,
        };
    }

    fn readResolvedElement(
        self: *const Document,
        resolved: ResolvedAccessor,
        comptime OutT: type,
        element_index: u32,
        diagnostic: ?*?[]const u8,
    ) Error!OutT {
        assert(element_index < resolved.count);
        const base_offset = resolved.base_offset orelse return std.mem.zeroes(OutT);
        const offset: usize = base_offset +
            @as(usize, element_index) * @as(usize, resolved.stride);
        assert(offset <= self.bin.len);
        assert(resolved.element_size <= self.bin.len - offset);

        const raw = self.bin[offset..][0..@as(usize, resolved.element_size)];
        return decodeElement(OutT, resolved.component_type, resolved.normalized, raw, diagnostic);
    }

    /// Reads and converts element `element_index` of `accessor_index` into `OutT`.
    /// Supports `f32`, `[2]f32`, `[3]f32`, `[4]f32`, `[16]f32`, `u8`, `u16`, `u32`, `[4]u16`,
    /// and `[4]u8`, handling `byte_stride`, normalized `i8`/`u8`/`i16`/`u16` unpacking, and
    /// finite float checks.
    pub fn readElement(
        self: *const Document,
        accessor_index: u32,
        comptime OutT: type,
        element_index: u32,
        diagnostic: ?*?[]const u8,
    ) Error!OutT {
        const resolved = try self.resolveAccessor(accessor_index, OutT, diagnostic);
        return self.readResolvedElement(resolved, OutT, element_index, diagnostic);
    }

    /// Streams all elements of `accessor_index` converted to `OutT` into `writer`.
    pub fn writeAccessor(
        self: *const Document,
        accessor_index: u32,
        comptime OutT: type,
        writer: *std.Io.Writer,
        diagnostic: ?*?[]const u8,
    ) Error!void {
        const resolved = try self.resolveAccessor(accessor_index, OutT, diagnostic);

        if (self.accessorSlice(accessor_index, OutT)) |direct| {
            writer.writeAll(std.mem.sliceAsBytes(direct)) catch return error.WriteFailed;
            return;
        }

        for (0..resolved.count) |index| {
            const value = try self.readResolvedElement(
                resolved,
                OutT,
                @intCast(index),
                diagnostic,
            );
            writer.writeAll(std.mem.asBytes(&value)) catch return error.WriteFailed;
        }
    }

    /// Streams primitive indices widened to `u32` into `writer`, rejecting primitive-restart
    /// sentinel values (`0xFF`, `0xFFFF`, `0xFFFFFFFF`) and indices `>= vertex_count`.
    pub fn writeIndicesU32(
        self: *const Document,
        accessor_index: u32,
        vertex_count: u32,
        writer: *std.Io.Writer,
        diagnostic: ?*?[]const u8,
    ) Error!void {
        assert(accessor_index < self.accessors.len);
        assert(vertex_count > 0);
        const accessor = self.accessors[@as(usize, accessor_index)];
        if (accessor.element_type != .scalar or accessor.normalized) {
            return fail(diagnostic, "Index accessor must be an unnormalized SCALAR");
        }
        const sentinel: u32 = switch (accessor.component_type) {
            .u8 => std.math.maxInt(u8),
            .u16 => std.math.maxInt(u16),
            .u32 => std.math.maxInt(u32),
            else => return fail(diagnostic, "Index accessor must use u8, u16, or u32 components"),
        };

        if (self.accessorSlice(accessor_index, u32)) |direct| {
            for (direct) |value| {
                if (value == sentinel) {
                    return fail(diagnostic, "Index accessor uses reserved primitive-restart value");
                }
                if (value >= vertex_count) {
                    return fail(diagnostic, "Primitive index out of vertex bounds");
                }
            }
            writer.writeAll(std.mem.sliceAsBytes(direct)) catch return error.WriteFailed;
            return;
        }

        const resolved = try self.resolveAccessor(accessor_index, u32, diagnostic);
        for (0..resolved.count) |index| {
            const value = try self.readResolvedElement(resolved, u32, @intCast(index), diagnostic);
            if (value == sentinel) {
                return fail(diagnostic, "Index accessor uses reserved primitive-restart value");
            }
            if (value >= vertex_count) {
                return fail(diagnostic, "Primitive index out of vertex bounds");
            }
            writer.writeAll(std.mem.asBytes(&value)) catch return error.WriteFailed;
        }
    }

    /// Returns the raw encoded image slice inside `self.bin` (zero copy).
    pub fn imageBytes(self: *const Document, image_index: u32) []const u8 {
        assert(image_index < self.images.len);
        const image = self.images[@as(usize, image_index)];
        assert(image.buffer_view < self.buffer_views.len);
        const buffer_view = self.buffer_views[@as(usize, image.buffer_view)];
        const start: usize = @intCast(buffer_view.byte_offset);
        const length: usize = @intCast(buffer_view.byte_length);
        assert(start <= self.bin.len);
        assert(length <= self.bin.len - start);
        return self.bin[start..][0..length];
    }

    /// Returns a fixed `std.Io.Reader` over the raw embedded image bytes, ready to pass directly
    /// into `png.parse(&image_reader, ...)`.
    pub fn imageReader(self: *const Document, image_index: u32) std.Io.Reader {
        return std.Io.Reader.fixed(self.imageBytes(image_index));
    }

    /// Returns the first node whose `name` matches `target_name`, useful for named sockets.
    pub fn findNodeByName(self: *const Document, target_name: []const u8) ?u32 {
        assert(target_name.len > 0);
        for (self.nodes, 0..) |node, index| {
            if (node.name) |name| {
                if (std.mem.eql(u8, name, target_name)) return @intCast(index);
            }
        }
        return null;
    }

    /// Creates a non-recursive depth-first walker over `scene_index` (or `default_scene`/scene 0).
    /// If the document defines no `scenes`, walks all root nodes (`in-degree == 0`).
    pub fn sceneWalker(self: *const Document, scene_index: ?u32) SceneWalker {
        const root_nodes: []const u32 = if (self.scenes.len > 0) blk: {
            const target_scene_index = scene_index orelse self.default_scene orelse 0;
            assert(target_scene_index < self.scenes.len);
            break :blk self.scenes[@as(usize, target_scene_index)].nodes;
        } else blk: {
            assert(scene_index == null);
            break :blk self.root_nodes;
        };
        return .{
            .document = self,
            .root_nodes = root_nodes,
        };
    }

    /// Computes the world-space AABB of a single primitive transformed by `world_matrix`.
    pub fn primitiveAABB(
        self: *const Document,
        primitive: Primitive,
        world_matrix: [16]f32,
        diagnostic: ?*?[]const u8,
    ) Error!AABB {
        const resolved = try self.resolveAccessor(
            primitive.attributes.position,
            [3]f32,
            diagnostic,
        );
        assert(resolved.count > 0);

        const first_local = try self.readResolvedElement(resolved, [3]f32, 0, diagnostic);
        const first_world = transformPoint(world_matrix, first_local);
        if (!isFiniteValue([3]f32, first_world)) {
            return fail(diagnostic, "Transformed vertex position is non-finite");
        }
        var bounds: AABB = .{ .min = first_world, .max = first_world };

        for (1..resolved.count) |index| {
            const local = try self.readResolvedElement(
                resolved,
                [3]f32,
                @intCast(index),
                diagnostic,
            );
            const world = transformPoint(world_matrix, local);
            if (!isFiniteValue([3]f32, world)) {
                return fail(diagnostic, "Transformed vertex position is non-finite");
            }
            bounds = expandAABB(bounds, world);
        }
        return bounds;
    }

    /// Computes the combined world-space AABB of every mesh primitive in a scene, or `null` if
    /// the scene contains no meshes.
    pub fn sceneAABB(
        self: *const Document,
        scene_index: ?u32,
        diagnostic: ?*?[]const u8,
    ) Error!?AABB {
        var walker = self.sceneWalker(scene_index);
        var combined: ?AABB = null;
        while (try walker.next(diagnostic)) |visited| {
            const node = self.nodes[@as(usize, visited.node_index)];
            const mesh_index = node.mesh orelse continue;
            assert(mesh_index < self.meshes.len);
            const mesh = self.meshes[@as(usize, mesh_index)];
            for (mesh.primitives) |primitive| {
                const bounds = try self.primitiveAABB(primitive, visited.world_matrix, diagnostic);
                combined = if (combined) |current| mergeAABB(current, bounds) else bounds;
            }
        }
        return combined;
    }
};

/// Parses a binary glTF 2.0 `.glb` file into `arena`.
/// All returned slices live in `arena`; the caller resets or destroys `arena` after uploading
/// geometry/textures to GPU memory or cooking into an asset pack.
pub fn fromFile(
    file: std.Io.File,
    io: std.Io,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Document {
    const read_buffer_size_bytes: usize = 16 * 1024;
    const read_buffer = try arena.alignedAlloc(u8, .fromByteUnits(4096), read_buffer_size_bytes);
    var file_reader = file.reader(io, read_buffer);
    return parseInternal(&file_reader.interface, null, arena, diagnostic, config);
}

/// Parses a binary glTF 2.0 `.glb` from an in-memory byte slice into `arena`.
/// Chunk 1 (`BIN`) is borrowed zero-copy directly from `memory`; `memory` must outlive the
/// returned `Document`.
pub fn fromMemory(
    memory: []const u8,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Document {
    var fixed_reader = std.Io.Reader.fixed(memory);
    return parseInternal(&fixed_reader, memory, arena, diagnostic, config);
}

/// Parses a binary glTF 2.0 `.glb` from any `*std.Io.Reader` into `arena`.
/// Consumes exactly `header.length` bytes so GLB streams can be embedded inside larger streams.
pub fn parse(
    reader: *std.Io.Reader,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Document {
    return parseInternal(reader, null, arena, diagnostic, config);
}

/// Computes a unit outward CCW triangle normal from three positions, falling back to `+Y` for
/// degenerate zero-area triangles.
pub fn computeFlatNormal(point_a: [3]f32, point_b: [3]f32, point_c: [3]f32) [3]f32 {
    assert(isFiniteValue([3]f32, point_a));
    assert(isFiniteValue([3]f32, point_b));
    assert(isFiniteValue([3]f32, point_c));

    const edge_a = [3]f32{
        point_b[0] - point_a[0],
        point_b[1] - point_a[1],
        point_b[2] - point_a[2],
    };
    const edge_b = [3]f32{
        point_c[0] - point_a[0],
        point_c[1] - point_a[1],
        point_c[2] - point_a[2],
    };
    const cross_product = crossVector3(edge_a, edge_b);
    const length_sq = dotVector3(cross_product, cross_product);
    if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
        return .{ 0.0, 1.0, 0.0 };
    }
    const inverse_length = 1.0 / @sqrt(length_sq);
    assert(std.math.isFinite(inverse_length));
    return .{
        cross_product[0] * inverse_length,
        cross_product[1] * inverse_length,
        cross_product[2] * inverse_length,
    };
}

/// Transforms a local-space normal by the cofactor matrix of `world_matrix`'s upper 3x3,
/// preserving perpendicularity under arbitrary non-uniform scale and rotation. Falls back to `+Y`
/// for degenerate, singular, or non-finite inputs.
pub fn transformNormal(world_matrix: [16]f32, local_normal: [3]f32) [3]f32 {
    if (!isFiniteValue([16]f32, world_matrix) or !isFiniteValue([3]f32, local_normal)) {
        return .{ 0.0, 1.0, 0.0 };
    }

    // Columns of upper 3x3 of column-major 4x4 matrix.
    const column_0 = [3]f32{ world_matrix[0], world_matrix[1], world_matrix[2] };
    const column_1 = [3]f32{ world_matrix[4], world_matrix[5], world_matrix[6] };
    const column_2 = [3]f32{ world_matrix[8], world_matrix[9], world_matrix[10] };

    // Cofactor matrix columns are cross products of the remaining two columns.
    const cofactor_0 = crossVector3(column_1, column_2);
    const cofactor_1 = crossVector3(column_2, column_0);
    const cofactor_2 = crossVector3(column_0, column_1);
    const determinant = dotVector3(column_0, cofactor_0);
    if (!std.math.isFinite(determinant)) {
        return .{ 0.0, 1.0, 0.0 };
    }
    const sign: f32 = if (determinant < 0.0) -1.0 else 1.0;

    const raw = [3]f32{
        (cofactor_0[0] * local_normal[0] +
            cofactor_1[0] * local_normal[1] +
            cofactor_2[0] * local_normal[2]) * sign,
        (cofactor_0[1] * local_normal[0] +
            cofactor_1[1] * local_normal[1] +
            cofactor_2[1] * local_normal[2]) * sign,
        (cofactor_0[2] * local_normal[0] +
            cofactor_1[2] * local_normal[1] +
            cofactor_2[2] * local_normal[2]) * sign,
    };
    const length_sq = dotVector3(raw, raw);
    if (length_sq <= 1e-20 or !std.math.isFinite(length_sq)) {
        return .{ 0.0, 1.0, 0.0 };
    }
    const inverse_length = 1.0 / @sqrt(length_sq);
    const result = [3]f32{
        raw[0] * inverse_length,
        raw[1] * inverse_length,
        raw[2] * inverse_length,
    };
    assert(isFiniteValue([3]f32, result));
    return result;
}

// ============================================================================
// Core Container Parsing & Streaming JSON Decode
// ============================================================================

fn parseInternal(
    reader: *std.Io.Reader,
    borrowed_memory: ?[]const u8,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Document {
    assert(config.scene_depth_max > 0);
    assert(config.scene_depth_max <= scene_depth_hard_max);

    const magic = try takeIntChecked(reader, u32, diagnostic, "Truncated GLB header magic");
    if (magic != glb_magic) return fail(diagnostic, "GLB magic number mismatch");

    const version = try takeIntChecked(reader, u32, diagnostic, "Truncated GLB header version");
    if (version != glb_version_supported) {
        return fail(diagnostic, "Unsupported GLB version (expected 2)");
    }

    const total_length = try takeIntChecked(reader, u32, diagnostic, "Truncated GLB header length");
    if (total_length < header_size_bytes + chunk_header_size_bytes) {
        return fail(diagnostic, "GLB total length smaller than minimum container size");
    }
    if (total_length % 4 != 0) {
        return fail(diagnostic, "GLB total length must be 4-byte aligned");
    }
    if (total_length > config.file_bytes_max) {
        return fail(diagnostic, "GLB file length exceeds Config.file_bytes_max");
    }
    if (borrowed_memory) |memory| {
        if (memory.len < total_length) return fail(diagnostic, "GLB input slice truncated");
        if (memory.len > total_length) {
            return fail(diagnostic, "GLB input slice has trailing bytes beyond header length");
        }
    }

    var bytes_consumed: u32 = header_size_bytes;

    // Chunk 0 MUST exist and MUST be JSON.
    const json_chunk_length = try takeIntChecked(
        reader,
        u32,
        diagnostic,
        "Truncated GLB JSON chunk length",
    );
    const json_chunk_type = try takeChunkType(reader, diagnostic, "Truncated GLB JSON chunk type");
    if (json_chunk_type != .json) {
        return fail(diagnostic, "First GLB chunk must be JSON");
    }
    if (json_chunk_length == 0) {
        return fail(diagnostic, "GLB JSON chunk cannot be empty");
    }
    if (json_chunk_length % 4 != 0) {
        return fail(diagnostic, "GLB JSON chunk length must be 4-byte aligned");
    }
    if (json_chunk_length > config.json_bytes_max) {
        return fail(diagnostic, "GLB JSON chunk exceeds Config.json_bytes_max");
    }
    if (json_chunk_length > total_length - bytes_consumed - chunk_header_size_bytes) {
        return fail(diagnostic, "GLB JSON chunk length exceeds total file length");
    }

    const raw_root = try parseJSONChunk(reader, json_chunk_length, arena, diagnostic, config);
    bytes_consumed += chunk_header_size_bytes + json_chunk_length;

    // Read optional Chunk 1 (BIN) and discard any unknown Chunk 2+ chunks.
    var bin_chunk: ?[]const u8 = null;
    var chunk_index: u32 = 1;
    while (bytes_consumed < total_length) {
        if (chunk_index >= config.chunk_count_max) {
            return fail(diagnostic, "GLB chunk count exceeds Config.chunk_count_max");
        }
        if (total_length - bytes_consumed < chunk_header_size_bytes) {
            return fail(diagnostic, "Truncated GLB chunk header before declared total length");
        }

        const chunk_length = try takeIntChecked(
            reader,
            u32,
            diagnostic,
            "Truncated GLB chunk length",
        );
        const chunk_type = try takeChunkType(reader, diagnostic, "Truncated GLB chunk type");
        if (chunk_length % 4 != 0) {
            return fail(diagnostic, "GLB chunk length must be 4-byte aligned");
        }
        const remaining_after_header = total_length - bytes_consumed - chunk_header_size_bytes;
        if (chunk_length > remaining_after_header) {
            return fail(diagnostic, "GLB chunk length exceeds remaining file length");
        }

        switch (chunk_type) {
            .json => return fail(diagnostic, "Duplicate or misplaced GLB JSON chunk"),
            .bin => {
                if (chunk_index != 1) {
                    return fail(diagnostic, "GLB BIN chunk must be chunk index 1");
                }
                if (chunk_length > config.bin_bytes_max) {
                    return fail(diagnostic, "GLB BIN chunk exceeds Config.bin_bytes_max");
                }
                if (borrowed_memory) |memory| {
                    const start: usize = @intCast(bytes_consumed + chunk_header_size_bytes);
                    const length: usize = @intCast(chunk_length);
                    assert(start <= memory.len);
                    assert(length <= memory.len - start);
                    bin_chunk = memory[start..][0..length];
                    try discardExact(reader, chunk_length, diagnostic, "GLB BIN chunk truncated");
                } else {
                    const owned_bin = try arena.alignedAlloc(u8, .@"4", @intCast(chunk_length));
                    try readExact(reader, owned_bin, diagnostic, "GLB BIN chunk truncated");
                    bin_chunk = owned_bin;
                }
            },
            _ => {
                // glTF 2.0 §4.4.3 requires ignoring unknown chunk types.
                try discardExact(reader, chunk_length, diagnostic, "GLB unknown chunk truncated");
            },
        }

        bytes_consumed += chunk_header_size_bytes + chunk_length;
        chunk_index += 1;
    }
    assert(bytes_consumed == total_length);

    return buildValidatedDocument(raw_root, bin_chunk, arena, diagnostic, config);
}

fn parseJSONChunk(
    reader: *std.Io.Reader,
    json_chunk_length: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!RawRoot {
    assert(json_chunk_length > 0);
    assert(json_chunk_length % 4 == 0);

    var limit_buffer: [4096]u8 = undefined;
    var limited = reader.limited(.limited(@intCast(json_chunk_length)), &limit_buffer);

    var json_reader = std.json.Reader.init(arena, &limited.interface);
    defer json_reader.deinit();

    const parsed = std.json.parseFromTokenSourceLeaky(RawRoot, arena, &json_reader, .{
        .ignore_unknown_fields = true,
        .allocate = .alloc_always,
        .max_value_len = @intCast(config.json_value_bytes_max),
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ReadFailed => return error.ReadFailed,
        error.ValueTooLong => return fail(diagnostic, "JSON string or number exceeds limit"),
        else => return fail(diagnostic, "Invalid GLB JSON chunk"),
    };

    // If the underlying reader hit EOF early right after '}', `limited.remaining` stays nonzero.
    if (limited.remaining != .nothing or limited.interface.bufferedLen() != 0) {
        return fail(diagnostic, "GLB JSON chunk truncated before declared chunk length");
    }

    return parsed;
}

// ============================================================================
// Raw JSON Schema (Matches glTF 2.0 camelCase Wire Names)
// ============================================================================

const RawRoot = struct {
    asset: ?RawAsset = null,
    extensionsRequired: ?[]const []const u8 = null,
    scene: ?u32 = null,
    scenes: ?[]const RawScene = null,
    nodes: ?[]const RawNode = null,
    meshes: ?[]const RawMesh = null,
    accessors: ?[]const RawAccessor = null,
    bufferViews: ?[]const RawBufferView = null,
    buffers: ?[]const RawBuffer = null,
    materials: ?[]const RawMaterial = null,
    textures: ?[]const RawTexture = null,
    samplers: ?[]const RawSampler = null,
    images: ?[]const RawImage = null,
    skins: ?[]const RawSkin = null,
    animations: ?[]const RawAnimation = null,
    cameras: ?[]const RawCamera = null,
};

const RawAsset = struct {
    version: ?[]const u8 = null,
    minVersion: ?[]const u8 = null,
};

const RawBuffer = struct {
    byteLength: u32,
    uri: ?[]const u8 = null,
};

const RawBufferView = struct {
    buffer: u32,
    byteOffset: u32 = 0,
    byteLength: u32,
    byteStride: ?u32 = null,
    target: ?u32 = null,
};

// Empty sentinel so `std.json` skips any `sparse` object in O(1) memory while reporting presence.
const RawSparse = struct {};

const RawAccessor = struct {
    bufferView: ?u32 = null,
    byteOffset: u32 = 0,
    componentType: u32,
    normalized: bool = false,
    count: u32,
    type: []const u8,
    min: ?[]const f32 = null,
    max: ?[]const f32 = null,
    sparse: ?RawSparse = null,
};

const RawPrimitiveAttributes = struct {
    POSITION: ?u32 = null,
    NORMAL: ?u32 = null,
    TANGENT: ?u32 = null,
    TEXCOORD_0: ?u32 = null,
    TEXCOORD_1: ?u32 = null,
    COLOR_0: ?u32 = null,
    JOINTS_0: ?u32 = null,
    WEIGHTS_0: ?u32 = null,
};

const RawMorphTarget = struct {
    POSITION: ?u32 = null,
    NORMAL: ?u32 = null,
    TANGENT: ?u32 = null,
};

const RawPrimitive = struct {
    attributes: RawPrimitiveAttributes,
    indices: ?u32 = null,
    material: ?u32 = null,
    mode: u32 = 4,
    targets: ?[]const RawMorphTarget = null,
};

const RawMesh = struct {
    name: ?[]const u8 = null,
    primitives: []const RawPrimitive,
    weights: ?[]const f32 = null,
};

const RawNode = struct {
    name: ?[]const u8 = null,
    children: ?[]const u32 = null,
    mesh: ?u32 = null,
    skin: ?u32 = null,
    camera: ?u32 = null,
    matrix: ?[16]f32 = null,
    translation: ?[3]f32 = null,
    rotation: ?[4]f32 = null,
    scale: ?[3]f32 = null,
};

const RawScene = struct {
    name: ?[]const u8 = null,
    nodes: ?[]const u32 = null,
};

const RawTextureInfo = struct {
    index: u32,
    texCoord: u32 = 0,
};

const RawNormalTextureInfo = struct {
    index: u32,
    texCoord: u32 = 0,
    scale: f32 = 1.0,
};

const RawOcclusionTextureInfo = struct {
    index: u32,
    texCoord: u32 = 0,
    strength: f32 = 1.0,
};

const RawPBRMetallicRoughness = struct {
    baseColorFactor: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    baseColorTexture: ?RawTextureInfo = null,
    metallicFactor: f32 = 1.0,
    roughnessFactor: f32 = 1.0,
    metallicRoughnessTexture: ?RawTextureInfo = null,
};

const RawMaterial = struct {
    name: ?[]const u8 = null,
    pbrMetallicRoughness: ?RawPBRMetallicRoughness = null,
    normalTexture: ?RawNormalTextureInfo = null,
    occlusionTexture: ?RawOcclusionTextureInfo = null,
    emissiveTexture: ?RawTextureInfo = null,
    emissiveFactor: [3]f32 = .{ 0.0, 0.0, 0.0 },
    alphaMode: ?[]const u8 = null,
    alphaCutoff: f32 = 0.5,
    doubleSided: bool = false,
};

const RawSampler = struct {
    name: ?[]const u8 = null,
    magFilter: ?u32 = null,
    minFilter: ?u32 = null,
    wrapS: u32 = 10497,
    wrapT: u32 = 10497,
};

const RawTexture = struct {
    name: ?[]const u8 = null,
    sampler: ?u32 = null,
    source: ?u32 = null,
};

const RawImage = struct {
    name: ?[]const u8 = null,
    uri: ?[]const u8 = null,
    mimeType: ?[]const u8 = null,
    bufferView: ?u32 = null,
};

const RawSkin = struct {
    name: ?[]const u8 = null,
    inverseBindMatrices: ?u32 = null,
    skeleton: ?u32 = null,
    joints: []const u32,
};

const RawAnimationChannelTarget = struct {
    node: ?u32 = null,
    path: []const u8,
};

const RawAnimationChannel = struct {
    sampler: u32,
    target: RawAnimationChannelTarget,
};

const RawAnimationSampler = struct {
    input: u32,
    interpolation: ?[]const u8 = null,
    output: u32,
};

const RawAnimation = struct {
    name: ?[]const u8 = null,
    channels: []const RawAnimationChannel,
    samplers: []const RawAnimationSampler,
};

const RawPerspectiveCamera = struct {
    aspectRatio: ?f32 = null,
    yfov: f32,
    znear: f32,
    zfar: ?f32 = null,
};

const RawOrthographicCamera = struct {
    xmag: f32,
    ymag: f32,
    znear: f32,
    zfar: f32,
};

const RawCamera = struct {
    name: ?[]const u8 = null,
    type: []const u8,
    perspective: ?RawPerspectiveCamera = null,
    orthographic: ?RawOrthographicCamera = null,
};

// ============================================================================
// Up-Front Structural, Reference, Bounds & Cycle Validation
// ============================================================================

fn buildValidatedDocument(
    raw: RawRoot,
    bin_chunk: ?[]const u8,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Document {
    try validateAssetAndExtensions(raw, diagnostic);

    const bin = try resolveBinBuffer(raw.buffers, bin_chunk, diagnostic);
    const buffer_views = try buildBufferViews(
        raw.bufferViews orelse &.{},
        raw.buffers orelse &.{},
        @intCast(bin.len),
        arena,
        diagnostic,
        config,
    );
    const accessors = try buildAccessors(
        raw.accessors orelse &.{},
        buffer_views,
        arena,
        diagnostic,
        config,
    );
    const images = try buildImages(
        raw.images orelse &.{},
        @intCast(buffer_views.len),
        arena,
        diagnostic,
        config,
    );
    const samplers = try buildSamplers(raw.samplers orelse &.{}, arena, diagnostic, config);
    const textures = try buildTextures(
        raw.textures orelse &.{},
        @intCast(images.len),
        @intCast(samplers.len),
        arena,
        diagnostic,
        config,
    );
    const materials = try buildMaterials(
        raw.materials orelse &.{},
        @intCast(textures.len),
        arena,
        diagnostic,
        config,
    );
    const meshes = try buildMeshes(
        raw.meshes orelse &.{},
        accessors,
        buffer_views,
        @intCast(materials.len),
        arena,
        diagnostic,
        config,
    );
    const cameras = try buildCameras(raw.cameras orelse &.{}, arena, diagnostic, config);
    const raw_skins = raw.skins orelse &.{};
    if (raw_skins.len > config.skin_count_max) {
        return fail(diagnostic, "Skin count exceeds Config.skin_count_max");
    }
    const raw_nodes = raw.nodes orelse &.{};
    const nodes = try buildNodes(
        raw_nodes,
        @intCast(meshes.len),
        @intCast(raw_skins.len),
        @intCast(cameras.len),
        arena,
        diagnostic,
        config,
    );
    const forest = try validateNodeForest(nodes, arena, diagnostic, config);
    const node_count: u32 = @intCast(nodes.len);
    const scenes = try buildScenes(
        raw.scenes orelse &.{},
        node_count,
        forest.parent_counts,
        arena,
        diagnostic,
        config,
    );
    if (raw.scene) |scene_index| {
        if (scene_index >= scenes.len) {
            return fail(diagnostic, "Default scene index out of range");
        }
    }
    const skins = try buildSkins(raw_skins, node_count, accessors, arena, diagnostic, config);
    const animations = try buildAnimations(
        raw.animations orelse &.{},
        node_count,
        accessors,
        arena,
        diagnostic,
        config,
    );

    return .{
        .bin = bin,
        .default_scene = raw.scene,
        .scenes = scenes,
        .root_nodes = forest.root_nodes,
        .nodes = nodes,
        .meshes = meshes,
        .accessors = accessors,
        .buffer_views = buffer_views,
        .materials = materials,
        .textures = textures,
        .samplers = samplers,
        .images = images,
        .skins = skins,
        .animations = animations,
        .cameras = cameras,
    };
}

fn validateAssetAndExtensions(raw: RawRoot, diagnostic: ?*?[]const u8) Error!void {
    const asset = raw.asset orelse return fail(diagnostic, "Missing required glTF asset object");
    const version = asset.version orelse return fail(diagnostic, "Missing glTF asset.version");
    if (!std.mem.startsWith(u8, version, "2.")) {
        return fail(diagnostic, "Unsupported glTF asset.version (expected 2.x)");
    }
    if (asset.minVersion) |min_version| {
        if (!std.mem.eql(u8, min_version, "2.0")) {
            return fail(diagnostic, "Unsupported glTF asset.minVersion");
        }
    }
    if (raw.extensionsRequired) |required| {
        if (required.len > 0) {
            return fail(diagnostic, "Unsupported glTF extensionsRequired");
        }
    }
}

fn resolveBinBuffer(
    raw_buffers: ?[]const RawBuffer,
    bin_chunk: ?[]const u8,
    diagnostic: ?*?[]const u8,
) Error![]const u8 {
    const buffers = raw_buffers orelse {
        return bin_chunk orelse &.{};
    };
    if (buffers.len == 0) return bin_chunk orelse &.{};
    if (buffers.len > 1) {
        return fail(diagnostic, "GLB supports at most one embedded BIN buffer");
    }

    const buffer = buffers[0];
    if (buffer.uri != null) {
        return fail(diagnostic, "External or data URIs are not supported in GLB buffers");
    }
    if (buffer.byteLength == 0) {
        return fail(diagnostic, "glTF buffer byteLength must be greater than zero");
    }
    const chunk = bin_chunk orelse {
        return fail(diagnostic, "JSON declares a BIN buffer but GLB has no BIN chunk");
    };
    if (buffer.byteLength > chunk.len) {
        return fail(diagnostic, "glTF buffer byteLength exceeds GLB BIN chunk length");
    }
    // glTF 2.0 §4.4.3 allows up to 3 trailing zero padding bytes in Chunk 1.
    if (chunk.len - buffer.byteLength > 3) {
        return fail(diagnostic, "GLB BIN chunk has more than 3 bytes of trailing padding");
    }
    return chunk[0..@as(usize, buffer.byteLength)];
}

fn buildBufferViews(
    raw_views: []const RawBufferView,
    raw_buffers: []const RawBuffer,
    bin_size_bytes: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const BufferView {
    if (raw_views.len > config.buffer_view_count_max) {
        return fail(diagnostic, "BufferView count exceeds Config.buffer_view_count_max");
    }
    const output = try arena.alloc(BufferView, raw_views.len);
    for (raw_views, 0..) |raw_view, index| {
        if (raw_view.buffer >= raw_buffers.len or raw_view.buffer != 0) {
            return fail(diagnostic, "BufferView references invalid buffer index");
        }
        if (raw_view.byteLength == 0) {
            return fail(diagnostic, "BufferView byteLength must be greater than zero");
        }
        if (raw_view.byteOffset > bin_size_bytes or
            raw_view.byteLength > bin_size_bytes - raw_view.byteOffset)
        {
            return fail(diagnostic, "BufferView byte range exceeds BIN buffer");
        }
        if (raw_view.byteStride) |stride| {
            if (stride < 4 or stride > 252 or stride % 4 != 0) {
                return fail(diagnostic, "BufferView byteStride must be a multiple of 4 in 4..252");
            }
        }
        const target: ?BufferViewTarget = if (raw_view.target) |raw_target| switch (raw_target) {
            34962 => .array_buffer,
            34963 => .element_array_buffer,
            else => return fail(diagnostic, "Unknown BufferView target enum"),
        } else null;

        output[index] = .{
            .byte_offset = raw_view.byteOffset,
            .byte_length = raw_view.byteLength,
            .byte_stride = raw_view.byteStride,
            .target = target,
        };
    }
    return output;
}

fn buildAccessors(
    raw_accessors: []const RawAccessor,
    buffer_views: []const BufferView,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Accessor {
    if (raw_accessors.len > config.accessor_count_max) {
        return fail(diagnostic, "Accessor count exceeds Config.accessor_count_max");
    }
    const output = try arena.alloc(Accessor, raw_accessors.len);
    for (raw_accessors, 0..) |raw_accessor, index| {
        if (raw_accessor.count == 0) {
            return fail(diagnostic, "Accessor count must be greater than zero");
        }
        const component_type = ComponentType.fromRaw(raw_accessor.componentType) orelse {
            return fail(diagnostic, "Unknown accessor componentType");
        };
        const element_type = ElementType.fromName(raw_accessor.type) orelse {
            return fail(diagnostic, "Unknown accessor element type");
        };
        if (raw_accessor.normalized) {
            switch (component_type) {
                .i8, .u8, .i16, .u16 => {},
                .u32, .f32 => return fail(
                    diagnostic,
                    "Accessor normalized flag is invalid for u32 or f32",
                ),
            }
        }
        const element_size_bytes = element_type.byteSize(component_type);
        const component_size_bytes = component_type.byteSize();

        if (raw_accessor.bufferView) |buffer_view_index| {
            if (buffer_view_index >= buffer_views.len) {
                return fail(diagnostic, "Accessor bufferView index out of range");
            }
            const buffer_view = buffer_views[@as(usize, buffer_view_index)];
            const stride = buffer_view.byte_stride orelse element_size_bytes;
            if (stride < element_size_bytes) {
                return fail(diagnostic, "BufferView byteStride smaller than accessor element");
            }
            if (raw_accessor.byteOffset > buffer_view.byte_length) {
                return fail(diagnostic, "Accessor byteOffset exceeds bufferView length");
            }
            const absolute_offset = @as(u64, buffer_view.byte_offset) + raw_accessor.byteOffset;
            if (absolute_offset % component_size_bytes != 0 or
                stride % component_size_bytes != 0)
            {
                return fail(diagnostic, "Accessor offset or stride violates component alignment");
            }
            const span = computeAccessorSpanBytes(
                raw_accessor.count,
                stride,
                element_size_bytes,
            ) orelse {
                return fail(diagnostic, "Accessor byte span overflow");
            };
            if (span > buffer_view.byte_length - raw_accessor.byteOffset) {
                return fail(diagnostic, "Accessor byte range exceeds bufferView");
            }
        } else if (raw_accessor.byteOffset != 0) {
            return fail(diagnostic, "Accessor byteOffset requires bufferView");
        }

        if (raw_accessor.min) |min_values| {
            if (min_values.len != element_type.componentCount()) {
                return fail(diagnostic, "Accessor min length does not match component count");
            }
            for (min_values) |value| {
                if (!std.math.isFinite(value)) {
                    return fail(diagnostic, "Accessor min contains non-finite float");
                }
            }
        }
        if (raw_accessor.max) |max_values| {
            if (max_values.len != element_type.componentCount()) {
                return fail(diagnostic, "Accessor max length does not match component count");
            }
            for (max_values) |value| {
                if (!std.math.isFinite(value)) {
                    return fail(diagnostic, "Accessor max contains non-finite float");
                }
            }
        }

        if (raw_accessor.sparse != null) {
            return fail(diagnostic, "Sparse accessors are not supported");
        }

        output[index] = .{
            .buffer_view = raw_accessor.bufferView,
            .byte_offset = raw_accessor.byteOffset,
            .component_type = component_type,
            .normalized = raw_accessor.normalized,
            .count = raw_accessor.count,
            .element_type = element_type,
            .min = raw_accessor.min,
            .max = raw_accessor.max,
        };
    }
    return output;
}

fn buildImages(
    raw_images: []const RawImage,
    buffer_view_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Image {
    if (raw_images.len > config.image_count_max) {
        return fail(diagnostic, "Image count exceeds Config.image_count_max");
    }
    const output = try arena.alloc(Image, raw_images.len);
    for (raw_images, 0..) |raw_image, index| {
        if (raw_image.uri != null) {
            return fail(diagnostic, "External or data URIs are not supported in GLB images");
        }
        const buffer_view_index = raw_image.bufferView orelse {
            return fail(diagnostic, "GLB image missing required bufferView");
        };
        if (buffer_view_index >= buffer_view_count) {
            return fail(diagnostic, "Image bufferView index out of range");
        }
        const mime_type: MimeType = if (raw_image.mimeType) |mime| blk: {
            if (std.mem.eql(u8, mime, "image/png")) break :blk .png;
            if (std.mem.eql(u8, mime, "image/jpeg")) break :blk .jpeg;
            break :blk .unknown;
        } else .unknown;

        output[index] = .{
            .name = raw_image.name,
            .buffer_view = buffer_view_index,
            .mime_type = mime_type,
        };
    }
    return output;
}

fn buildSamplers(
    raw_samplers: []const RawSampler,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Sampler {
    if (raw_samplers.len > config.sampler_count_max) {
        return fail(diagnostic, "Sampler count exceeds Config.sampler_count_max");
    }
    const output = try arena.alloc(Sampler, raw_samplers.len);
    for (raw_samplers, 0..) |raw_sampler, index| {
        const mag_filter: ?FilterMode = if (raw_sampler.magFilter) |mag| switch (mag) {
            9728 => .nearest,
            9729 => .linear,
            else => return fail(diagnostic, "Invalid sampler magFilter enum"),
        } else null;
        const min_filter: ?FilterMode = if (raw_sampler.minFilter) |min| switch (min) {
            9728 => .nearest,
            9729 => .linear,
            9984 => .nearest_mipmap_nearest,
            9985 => .linear_mipmap_nearest,
            9986 => .nearest_mipmap_linear,
            9987 => .linear_mipmap_linear,
            else => return fail(diagnostic, "Invalid sampler minFilter enum"),
        } else null;
        const wrap_s = parseWrapMode(raw_sampler.wrapS) orelse {
            return fail(diagnostic, "Invalid sampler wrapS enum");
        };
        const wrap_t = parseWrapMode(raw_sampler.wrapT) orelse {
            return fail(diagnostic, "Invalid sampler wrapT enum");
        };
        output[index] = .{
            .name = raw_sampler.name,
            .mag_filter = mag_filter,
            .min_filter = min_filter,
            .wrap_s = wrap_s,
            .wrap_t = wrap_t,
        };
    }
    return output;
}

fn parseWrapMode(raw: u32) ?WrapMode {
    return switch (raw) {
        33071 => .clamp_to_edge,
        33648 => .mirrored_repeat,
        10497 => .repeat,
        else => null,
    };
}

fn buildTextures(
    raw_textures: []const RawTexture,
    image_count: u32,
    sampler_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Texture {
    if (raw_textures.len > config.texture_count_max) {
        return fail(diagnostic, "Texture count exceeds Config.texture_count_max");
    }
    const output = try arena.alloc(Texture, raw_textures.len);
    for (raw_textures, 0..) |raw_texture, index| {
        if (raw_texture.source) |source_index| {
            if (source_index >= image_count) {
                return fail(diagnostic, "Texture source image index out of range");
            }
        }
        if (raw_texture.sampler) |sampler_index| {
            if (sampler_index >= sampler_count) {
                return fail(diagnostic, "Texture sampler index out of range");
            }
        }
        output[index] = .{
            .name = raw_texture.name,
            .sampler = raw_texture.sampler,
            .source = raw_texture.source,
        };
    }
    return output;
}

fn buildMaterials(
    raw_materials: []const RawMaterial,
    texture_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Material {
    if (raw_materials.len > config.material_count_max) {
        return fail(diagnostic, "Material count exceeds Config.material_count_max");
    }
    const output = try arena.alloc(Material, raw_materials.len);
    for (raw_materials, 0..) |raw_material, index| {
        const raw_pbr = raw_material.pbrMetallicRoughness orelse RawPBRMetallicRoughness{};
        if (!isFiniteValue([4]f32, raw_pbr.baseColorFactor) or
            !std.math.isFinite(raw_pbr.metallicFactor) or
            !std.math.isFinite(raw_pbr.roughnessFactor))
        {
            return fail(diagnostic, "Material PBR factors contain non-finite float");
        }
        const base_color_texture = try validateTextureRef(
            raw_pbr.baseColorTexture,
            texture_count,
            diagnostic,
        );
        const metallic_roughness_texture = try validateTextureRef(
            raw_pbr.metallicRoughnessTexture,
            texture_count,
            diagnostic,
        );
        const normal_texture: ?NormalTextureRef =
            if (raw_material.normalTexture) |raw_normal| blk: {
                if (raw_normal.index >= texture_count) {
                    return fail(diagnostic, "Material normalTexture index out of range");
                }
                if (!std.math.isFinite(raw_normal.scale)) {
                    return fail(diagnostic, "Material normalTexture scale is non-finite");
                }
                break :blk .{
                    .index = raw_normal.index,
                    .texcoord = raw_normal.texCoord,
                    .scale = raw_normal.scale,
                };
            } else null;
        const occlusion_texture: ?OcclusionTextureRef =
            if (raw_material.occlusionTexture) |raw_occlusion| blk: {
                if (raw_occlusion.index >= texture_count) {
                    return fail(diagnostic, "Material occlusionTexture index out of range");
                }
                if (!std.math.isFinite(raw_occlusion.strength)) {
                    return fail(diagnostic, "Material occlusionTexture strength is non-finite");
                }
                break :blk .{
                    .index = raw_occlusion.index,
                    .texcoord = raw_occlusion.texCoord,
                    .strength = raw_occlusion.strength,
                };
            } else null;
        const emissive_texture = try validateTextureRef(
            raw_material.emissiveTexture,
            texture_count,
            diagnostic,
        );
        if (!isFiniteValue([3]f32, raw_material.emissiveFactor) or
            !std.math.isFinite(raw_material.alphaCutoff) or
            raw_material.alphaCutoff < 0.0)
        {
            return fail(diagnostic, "Material emissiveFactor or alphaCutoff is invalid");
        }
        const alpha_mode: AlphaMode = if (raw_material.alphaMode) |mode_name| blk: {
            if (std.mem.eql(u8, mode_name, "OPAQUE")) break :blk .@"opaque";
            if (std.mem.eql(u8, mode_name, "MASK")) break :blk .mask;
            if (std.mem.eql(u8, mode_name, "BLEND")) break :blk .blend;
            return fail(diagnostic, "Unknown material alphaMode");
        } else .@"opaque";

        output[index] = .{
            .name = raw_material.name,
            .pbr_metallic_roughness = .{
                .base_color_factor = raw_pbr.baseColorFactor,
                .base_color_texture = base_color_texture,
                .metallic_factor = raw_pbr.metallicFactor,
                .roughness_factor = raw_pbr.roughnessFactor,
                .metallic_roughness_texture = metallic_roughness_texture,
            },
            .normal_texture = normal_texture,
            .occlusion_texture = occlusion_texture,
            .emissive_texture = emissive_texture,
            .emissive_factor = raw_material.emissiveFactor,
            .alpha_mode = alpha_mode,
            .alpha_cutoff = raw_material.alphaCutoff,
            .double_sided = raw_material.doubleSided,
        };
    }
    return output;
}

fn validateTextureRef(
    raw_info: ?RawTextureInfo,
    texture_count: u32,
    diagnostic: ?*?[]const u8,
) Error!?TextureRef {
    const info = raw_info orelse return null;
    if (info.index >= texture_count) {
        return fail(diagnostic, "Material texture index out of range");
    }
    return .{ .index = info.index, .texcoord = info.texCoord };
}

fn buildMeshes(
    raw_meshes: []const RawMesh,
    accessors: []const Accessor,
    buffer_views: []const BufferView,
    material_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Mesh {
    if (raw_meshes.len > config.mesh_count_max) {
        return fail(diagnostic, "Mesh count exceeds Config.mesh_count_max");
    }
    const output = try arena.alloc(Mesh, raw_meshes.len);
    var total_primitive_count: u32 = 0;

    for (raw_meshes, 0..) |raw_mesh, mesh_index| {
        if (raw_mesh.primitives.len == 0) {
            return fail(diagnostic, "Mesh must contain at least one primitive");
        }
        const primitive_count = std.math.cast(u32, raw_mesh.primitives.len) orelse {
            return fail(diagnostic, "Primitive count exceeds Config.primitive_count_max");
        };
        if (primitive_count > config.primitive_count_max - total_primitive_count) {
            return fail(diagnostic, "Total primitive count exceeds Config.primitive_count_max");
        }
        total_primitive_count += primitive_count;

        const primitives = try arena.alloc(Primitive, raw_mesh.primitives.len);
        for (raw_mesh.primitives, 0..) |raw_primitive, primitive_index| {
            primitives[primitive_index] = try validatePrimitive(
                raw_primitive,
                accessors,
                buffer_views,
                material_count,
                arena,
                diagnostic,
                config,
            );
        }

        // Per glTF 2.0 §3.7.2.1, every primitive in a mesh must declare the same number of
        // morph targets, and default mesh weights must match that target count when present.
        const target_count = primitives[0].targets.len;
        for (primitives[1..]) |primitive| {
            if (primitive.targets.len != target_count) {
                return fail(diagnostic, "Mesh primitives have mismatched morph target counts");
            }
        }
        const weights = raw_mesh.weights orelse &.{};
        if (weights.len > 0 and weights.len != target_count) {
            return fail(diagnostic, "Mesh weights length does not match morph target count");
        }
        for (weights) |weight| {
            if (!std.math.isFinite(weight)) {
                return fail(diagnostic, "Mesh morph weight is non-finite");
            }
        }
        output[mesh_index] = .{
            .name = raw_mesh.name,
            .primitives = primitives,
            .weights = weights,
        };
    }
    return output;
}

fn validatePrimitive(
    raw_primitive: RawPrimitive,
    accessors: []const Accessor,
    buffer_views: []const BufferView,
    material_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!Primitive {
    const mode = PrimitiveMode.fromRaw(raw_primitive.mode) orelse {
        return fail(diagnostic, "Unknown primitive mode");
    };
    const position_index = raw_primitive.attributes.POSITION orelse {
        return fail(diagnostic, "Primitive missing required POSITION attribute");
    };
    if (position_index >= accessors.len) {
        return fail(diagnostic, "Primitive POSITION accessor index out of range");
    }
    const position_accessor = accessors[@as(usize, position_index)];
    if (position_accessor.element_type != .vec3 or position_accessor.component_type != .f32) {
        return fail(diagnostic, "Primitive POSITION accessor must be VEC3 f32");
    }
    if (position_accessor.count > config.vertices_per_primitive_max) {
        return fail(diagnostic, "Primitive vertex count exceeds Config.vertices_per_primitive_max");
    }
    const vertex_count = position_accessor.count;

    if (raw_primitive.attributes.NORMAL) |normal_index| {
        const accessor = try getAttributeAccessor(
            accessors,
            normal_index,
            vertex_count,
            diagnostic,
        );
        if (accessor.element_type != .vec3 or accessor.component_type != .f32) {
            return fail(diagnostic, "Primitive NORMAL accessor must be VEC3 f32");
        }
    }
    if (raw_primitive.attributes.TANGENT) |tangent_index| {
        const accessor = try getAttributeAccessor(
            accessors,
            tangent_index,
            vertex_count,
            diagnostic,
        );
        if (accessor.element_type != .vec4 or accessor.component_type != .f32) {
            return fail(diagnostic, "Primitive TANGENT accessor must be VEC4 f32");
        }
    }
    if (raw_primitive.attributes.TEXCOORD_0) |uv_index| {
        try validateTexcoordAccessor(accessors, uv_index, vertex_count, diagnostic);
    }
    if (raw_primitive.attributes.TEXCOORD_1) |uv_index| {
        try validateTexcoordAccessor(accessors, uv_index, vertex_count, diagnostic);
    }
    if (raw_primitive.attributes.COLOR_0) |color_index| {
        const accessor = try getAttributeAccessor(accessors, color_index, vertex_count, diagnostic);
        if (accessor.element_type != .vec3 and accessor.element_type != .vec4) {
            return fail(diagnostic, "Primitive COLOR_0 accessor must be VEC3 or VEC4");
        }
        const valid_type = accessor.component_type == .f32 or
            (accessor.normalized and
                (accessor.component_type == .u8 or accessor.component_type == .u16));
        if (!valid_type) {
            return fail(diagnostic, "Primitive COLOR_0 must be f32 or normalized u8/u16");
        }
    }
    if (raw_primitive.attributes.JOINTS_0) |joints_index| {
        const accessor = try getAttributeAccessor(
            accessors,
            joints_index,
            vertex_count,
            diagnostic,
        );
        if (accessor.element_type != .vec4 or accessor.normalized or
            (accessor.component_type != .u8 and accessor.component_type != .u16))
        {
            return fail(diagnostic, "Primitive JOINTS_0 must be unnormalized VEC4 u8 or u16");
        }
    }
    if (raw_primitive.attributes.WEIGHTS_0) |weights_index| {
        const accessor = try getAttributeAccessor(
            accessors,
            weights_index,
            vertex_count,
            diagnostic,
        );
        if (accessor.element_type != .vec4) {
            return fail(diagnostic, "Primitive WEIGHTS_0 must be VEC4");
        }
        const valid_type = accessor.component_type == .f32 or
            (accessor.normalized and
                (accessor.component_type == .u8 or accessor.component_type == .u16));
        if (!valid_type) {
            return fail(diagnostic, "Primitive WEIGHTS_0 must be f32 or normalized u8/u16");
        }
    }

    if (raw_primitive.indices) |indices_index| {
        if (indices_index >= accessors.len) {
            return fail(diagnostic, "Primitive indices accessor index out of range");
        }
        const indices_accessor = accessors[@as(usize, indices_index)];
        if (indices_accessor.element_type != .scalar or indices_accessor.normalized) {
            return fail(diagnostic, "Primitive indices accessor must be unnormalized SCALAR");
        }
        switch (indices_accessor.component_type) {
            .u8, .u16, .u32 => {},
            else => return fail(diagnostic, "Primitive indices must use u8, u16, or u32"),
        }
        if (indices_accessor.buffer_view) |buffer_view_index| {
            if (buffer_views[@as(usize, buffer_view_index)].byte_stride != null) {
                return fail(diagnostic, "Primitive indices bufferView must not define byteStride");
            }
        }
        if (indices_accessor.count > config.indices_per_primitive_max) {
            return fail(
                diagnostic,
                "Primitive index count exceeds Config.indices_per_primitive_max",
            );
        }
        if (mode == .triangles and indices_accessor.count % 3 != 0) {
            return fail(diagnostic, "Triangle primitive index count must be divisible by 3");
        }
    } else if (mode == .triangles and vertex_count % 3 != 0) {
        return fail(
            diagnostic,
            "Non-indexed triangle primitive vertex count must be divisible by 3",
        );
    }

    if (raw_primitive.material) |material_index| {
        if (material_index >= material_count) {
            return fail(diagnostic, "Primitive material index out of range");
        }
    }

    const raw_targets = raw_primitive.targets orelse &.{};
    const targets = try arena.alloc(MorphTarget, raw_targets.len);
    for (raw_targets, 0..) |raw_target, target_index| {
        if (raw_target.POSITION) |index| {
            const accessor = try getAttributeAccessor(accessors, index, vertex_count, diagnostic);
            if (accessor.element_type != .vec3 or accessor.component_type != .f32) {
                return fail(diagnostic, "Morph target POSITION must be VEC3 f32");
            }
        }
        if (raw_target.NORMAL) |index| {
            const accessor = try getAttributeAccessor(accessors, index, vertex_count, diagnostic);
            if (accessor.element_type != .vec3 or accessor.component_type != .f32) {
                return fail(diagnostic, "Morph target NORMAL must be VEC3 f32");
            }
        }
        if (raw_target.TANGENT) |index| {
            const accessor = try getAttributeAccessor(accessors, index, vertex_count, diagnostic);
            if (accessor.element_type != .vec3 or accessor.component_type != .f32) {
                return fail(diagnostic, "Morph target TANGENT must be VEC3 f32");
            }
        }
        targets[target_index] = .{
            .position = raw_target.POSITION,
            .normal = raw_target.NORMAL,
            .tangent = raw_target.TANGENT,
        };
    }

    return .{
        .attributes = .{
            .position = position_index,
            .normal = raw_primitive.attributes.NORMAL,
            .tangent = raw_primitive.attributes.TANGENT,
            .texcoord_0 = raw_primitive.attributes.TEXCOORD_0,
            .texcoord_1 = raw_primitive.attributes.TEXCOORD_1,
            .color_0 = raw_primitive.attributes.COLOR_0,
            .joints_0 = raw_primitive.attributes.JOINTS_0,
            .weights_0 = raw_primitive.attributes.WEIGHTS_0,
        },
        .indices = raw_primitive.indices,
        .material = raw_primitive.material,
        .mode = mode,
        .targets = targets,
    };
}

fn getAttributeAccessor(
    accessors: []const Accessor,
    accessor_index: u32,
    expected_vertex_count: u32,
    diagnostic: ?*?[]const u8,
) Error!Accessor {
    if (accessor_index >= accessors.len) {
        return fail(diagnostic, "Primitive attribute accessor index out of range");
    }
    const accessor = accessors[@as(usize, accessor_index)];
    if (accessor.count != expected_vertex_count) {
        return fail(diagnostic, "Primitive attribute accessor count mismatch");
    }
    return accessor;
}

fn validateTexcoordAccessor(
    accessors: []const Accessor,
    accessor_index: u32,
    expected_vertex_count: u32,
    diagnostic: ?*?[]const u8,
) Error!void {
    const accessor = try getAttributeAccessor(
        accessors,
        accessor_index,
        expected_vertex_count,
        diagnostic,
    );
    if (accessor.element_type != .vec2) {
        return fail(diagnostic, "Primitive TEXCOORD accessor must be VEC2");
    }
    const valid_type = accessor.component_type == .f32 or
        (accessor.normalized and
            (accessor.component_type == .u8 or accessor.component_type == .u16));
    if (!valid_type) {
        return fail(diagnostic, "Primitive TEXCOORD must be f32 or normalized u8/u16");
    }
}

fn buildCameras(
    raw_cameras: []const RawCamera,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Camera {
    if (raw_cameras.len > config.camera_count_max) {
        return fail(diagnostic, "Camera count exceeds Config.camera_count_max");
    }
    const output = try arena.alloc(Camera, raw_cameras.len);
    for (raw_cameras, 0..) |raw_camera, index| {
        if (std.mem.eql(u8, raw_camera.type, "perspective")) {
            const perspective = raw_camera.perspective orelse {
                return fail(diagnostic, "Perspective camera missing perspective parameters");
            };
            if (!std.math.isFinite(perspective.yfov) or perspective.yfov <= 0.0 or
                !std.math.isFinite(perspective.znear) or perspective.znear <= 0.0)
            {
                return fail(
                    diagnostic,
                    "Perspective camera yfov and znear must be positive finite",
                );
            }
            if (perspective.aspectRatio) |aspect| {
                if (!std.math.isFinite(aspect) or aspect <= 0.0) {
                    return fail(diagnostic, "Perspective camera aspectRatio must be positive");
                }
            }
            if (perspective.zfar) |zfar| {
                if (!std.math.isFinite(zfar) or zfar <= perspective.znear) {
                    return fail(diagnostic, "Perspective camera zfar must exceed znear");
                }
            }
            output[index] = .{
                .name = raw_camera.name,
                .projection = .{ .perspective = .{
                    .aspect_ratio = perspective.aspectRatio,
                    .yfov_radians = perspective.yfov,
                    .znear = perspective.znear,
                    .zfar = perspective.zfar,
                } },
            };
        } else if (std.mem.eql(u8, raw_camera.type, "orthographic")) {
            const orthographic = raw_camera.orthographic orelse {
                return fail(diagnostic, "Orthographic camera missing orthographic parameters");
            };
            if (!std.math.isFinite(orthographic.xmag) or
                !std.math.isFinite(orthographic.ymag) or
                !std.math.isFinite(orthographic.znear) or
                !std.math.isFinite(orthographic.zfar) or
                orthographic.xmag == 0.0 or
                orthographic.ymag == 0.0 or
                orthographic.znear < 0.0 or
                orthographic.zfar <= orthographic.znear)
            {
                return fail(diagnostic, "Invalid orthographic camera parameters");
            }
            output[index] = .{
                .name = raw_camera.name,
                .projection = .{ .orthographic = .{
                    .xmag = orthographic.xmag,
                    .ymag = orthographic.ymag,
                    .znear = orthographic.znear,
                    .zfar = orthographic.zfar,
                } },
            };
        } else {
            return fail(diagnostic, "Unknown camera type");
        }
    }
    return output;
}

fn buildNodes(
    raw_nodes: []const RawNode,
    mesh_count: u32,
    skin_count: u32,
    camera_count: u32,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Node {
    if (raw_nodes.len > config.node_count_max) {
        return fail(diagnostic, "Node count exceeds Config.node_count_max");
    }
    const output = try arena.alloc(Node, raw_nodes.len);
    for (raw_nodes, 0..) |raw_node, index| {
        if (raw_node.mesh) |mesh_index| {
            if (mesh_index >= mesh_count) {
                return fail(diagnostic, "Node mesh index out of range");
            }
        }
        if (raw_node.skin) |skin_index| {
            if (skin_index >= skin_count) {
                return fail(diagnostic, "Node skin index out of range");
            }
            if (raw_node.mesh == null) {
                return fail(diagnostic, "Node with skin must also reference a mesh");
            }
        }
        if (raw_node.camera) |camera_index| {
            if (camera_index >= camera_count) {
                return fail(diagnostic, "Node camera index out of range");
            }
        }

        const has_trs = raw_node.translation != null or
            raw_node.rotation != null or
            raw_node.scale != null;
        if (raw_node.matrix != null and has_trs) {
            return fail(diagnostic, "Node specifies both matrix and TRS properties");
        }

        const transform: NodeTransform = if (raw_node.matrix) |matrix| blk: {
            if (!isFiniteValue([16]f32, matrix)) {
                return fail(diagnostic, "Node matrix contains non-finite float");
            }
            break :blk .{ .matrix = matrix };
        } else blk: {
            const trs: TRS = .{
                .translation = raw_node.translation orelse .{ 0.0, 0.0, 0.0 },
                .rotation = raw_node.rotation orelse .{ 0.0, 0.0, 0.0, 1.0 },
                .scale = raw_node.scale orelse .{ 1.0, 1.0, 1.0 },
            };
            if (!isFiniteValue([3]f32, trs.translation) or
                !isFiniteValue([4]f32, trs.rotation) or
                !isFiniteValue([3]f32, trs.scale))
            {
                return fail(diagnostic, "Node TRS contains non-finite float");
            }
            const rotation_length_sq = trs.rotation[0] * trs.rotation[0] +
                trs.rotation[1] * trs.rotation[1] +
                trs.rotation[2] * trs.rotation[2] +
                trs.rotation[3] * trs.rotation[3];
            if (!std.math.isFinite(rotation_length_sq) or rotation_length_sq <= 1e-20) {
                return fail(diagnostic, "Node rotation quaternion has zero length");
            }
            break :blk .{ .trs = trs };
        };

        output[index] = .{
            .name = raw_node.name,
            .children = raw_node.children orelse &.{},
            .mesh = raw_node.mesh,
            .skin = raw_node.skin,
            .camera = raw_node.camera,
            .transform = transform,
        };
    }
    return output;
}

const NodeForestInfo = struct {
    parent_counts: []const u8,
    root_nodes: []const u32,
};

/// Verifies `nodes` form a strict acyclic forest (in-degree <= 1, no cycles, depth < max) using
/// an O(depth) cursor stack so arbitrarily wide sibling fan-out never overflows the stack.
fn validateNodeForest(
    nodes: []const Node,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error!NodeForestInfo {
    assert(config.scene_depth_max > 0);
    assert(config.scene_depth_max <= scene_depth_hard_max);

    const parent_counts = try arena.alloc(u8, nodes.len);
    @memset(parent_counts, 0);

    for (nodes, 0..) |node, parent_index| {
        for (node.children) |child_index| {
            if (child_index >= nodes.len) {
                return fail(diagnostic, "Node child index out of range");
            }
            if (child_index == parent_index) {
                return fail(diagnostic, "Node cannot be its own child");
            }
            if (parent_counts[@as(usize, child_index)] != 0) {
                return fail(diagnostic, "Node has multiple parents (not a tree forest)");
            }
            parent_counts[@as(usize, child_index)] = 1;
        }
    }

    var root_count: u32 = 0;
    for (parent_counts) |count| {
        if (count == 0) root_count += 1;
    }
    const root_nodes = try arena.alloc(u32, @as(usize, root_count));
    var root_write_index: u32 = 0;
    for (parent_counts, 0..) |count, node_index| {
        if (count == 0) {
            root_nodes[@as(usize, root_write_index)] = @intCast(node_index);
            root_write_index += 1;
        }
    }
    assert(root_write_index == root_count);

    // Walk every in-degree-0 root; any node not reached must belong to a disconnected cycle.
    const CursorFrame = struct { node_index: u32, next_child_index: u32 };
    var stack: [scene_depth_hard_max]CursorFrame = undefined;
    var visited_count: u32 = 0;

    for (root_nodes) |root_index| {
        var stack_count: u32 = 1;
        stack[0] = .{ .node_index = root_index, .next_child_index = 0 };
        visited_count += 1;

        while (stack_count > 0) {
            const top = &stack[@as(usize, stack_count - 1)];
            const children = nodes[@as(usize, top.node_index)].children;
            if (top.next_child_index < children.len) {
                const child_index = children[@as(usize, top.next_child_index)];
                top.next_child_index += 1;
                if (stack_count >= config.scene_depth_max) {
                    return fail(diagnostic, "Node hierarchy depth exceeds Config.scene_depth_max");
                }
                stack[@as(usize, stack_count)] = .{
                    .node_index = child_index,
                    .next_child_index = 0,
                };
                stack_count += 1;
                visited_count += 1;
            } else {
                stack_count -= 1;
            }
        }
    }

    if (visited_count != nodes.len) {
        return fail(diagnostic, "Node hierarchy contains a cycle");
    }
    return .{
        .parent_counts = parent_counts,
        .root_nodes = root_nodes,
    };
}

fn buildScenes(
    raw_scenes: []const RawScene,
    node_count: u32,
    parent_counts: []const u8,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Scene {
    assert(parent_counts.len == node_count);
    if (raw_scenes.len > config.scene_count_max) {
        return fail(diagnostic, "Scene count exceeds Config.scene_count_max");
    }
    const seen_roots = try arena.alloc(u32, @as(usize, node_count));
    @memset(seen_roots, 0);

    const output = try arena.alloc(Scene, raw_scenes.len);
    for (raw_scenes, 0..) |raw_scene, index| {
        const root_nodes = raw_scene.nodes orelse &.{};
        const scene_stamp: u32 = @intCast(index + 1);
        for (root_nodes) |root_index| {
            if (root_index >= node_count) {
                return fail(diagnostic, "Scene root node index out of range");
            }
            if (parent_counts[@as(usize, root_index)] != 0) {
                return fail(diagnostic, "Scene root node is also a child of another node");
            }
            if (seen_roots[@as(usize, root_index)] == scene_stamp) {
                return fail(diagnostic, "Scene contains duplicate root node index");
            }
            seen_roots[@as(usize, root_index)] = scene_stamp;
        }
        output[index] = .{
            .name = raw_scene.name,
            .nodes = root_nodes,
        };
    }
    return output;
}

fn buildSkins(
    raw_skins: []const RawSkin,
    node_count: u32,
    accessors: []const Accessor,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Skin {
    if (raw_skins.len > config.skin_count_max) {
        return fail(diagnostic, "Skin count exceeds Config.skin_count_max");
    }
    const output = try arena.alloc(Skin, raw_skins.len);
    for (raw_skins, 0..) |raw_skin, index| {
        if (raw_skin.joints.len == 0) {
            return fail(diagnostic, "Skin must define at least one joint");
        }
        if (raw_skin.joints.len > config.skin_joint_count_max) {
            return fail(diagnostic, "Skin joint count exceeds Config.skin_joint_count_max");
        }
        for (raw_skin.joints) |joint_node| {
            if (joint_node >= node_count) {
                return fail(diagnostic, "Skin joint node index out of range");
            }
        }
        if (raw_skin.skeleton) |skeleton_node| {
            if (skeleton_node >= node_count) {
                return fail(diagnostic, "Skin skeleton node index out of range");
            }
        }
        if (raw_skin.inverseBindMatrices) |matrices_index| {
            if (matrices_index >= accessors.len) {
                return fail(diagnostic, "Skin inverseBindMatrices accessor index out of range");
            }
            const matrices = accessors[@as(usize, matrices_index)];
            if (matrices.element_type != .mat4 or matrices.component_type != .f32 or
                matrices.count != raw_skin.joints.len)
            {
                return fail(
                    diagnostic,
                    "Skin inverseBindMatrices must be MAT4 f32 with count == joints.len",
                );
            }
        }
        output[index] = .{
            .name = raw_skin.name,
            .inverse_bind_matrices = raw_skin.inverseBindMatrices,
            .skeleton = raw_skin.skeleton,
            .joints = raw_skin.joints,
        };
    }
    return output;
}

fn buildAnimations(
    raw_animations: []const RawAnimation,
    node_count: u32,
    accessors: []const Accessor,
    arena: Allocator,
    diagnostic: ?*?[]const u8,
    config: Config,
) Error![]const Animation {
    if (raw_animations.len > config.animation_count_max) {
        return fail(diagnostic, "Animation count exceeds Config.animation_count_max");
    }
    const output = try arena.alloc(Animation, raw_animations.len);
    var total_channels: u32 = 0;

    for (raw_animations, 0..) |raw_animation, animation_index| {
        if (raw_animation.channels.len == 0 or raw_animation.samplers.len == 0) {
            return fail(diagnostic, "Animation must contain at least one channel and sampler");
        }
        const channel_count = std.math.cast(u32, raw_animation.channels.len) orelse {
            return fail(diagnostic, "Animation channel count exceeds limit");
        };
        if (channel_count > config.animation_channel_count_max - total_channels) {
            return fail(
                diagnostic,
                "Total animation channels exceed Config.animation_channel_count_max",
            );
        }
        total_channels += channel_count;

        const samplers = try arena.alloc(AnimationSampler, raw_animation.samplers.len);
        for (raw_animation.samplers, 0..) |raw_sampler, sampler_index| {
            if (raw_sampler.input >= accessors.len or raw_sampler.output >= accessors.len) {
                return fail(diagnostic, "Animation sampler accessor index out of range");
            }
            const input_accessor = accessors[@as(usize, raw_sampler.input)];
            if (input_accessor.element_type != .scalar or input_accessor.component_type != .f32) {
                return fail(diagnostic, "Animation sampler input must be SCALAR f32");
            }
            const interpolation: Interpolation = if (raw_sampler.interpolation) |name| blk: {
                if (std.mem.eql(u8, name, "LINEAR")) break :blk .linear;
                if (std.mem.eql(u8, name, "STEP")) break :blk .step;
                if (std.mem.eql(u8, name, "CUBICSPLINE")) break :blk .cubicspline;
                return fail(diagnostic, "Unknown animation sampler interpolation");
            } else .linear;

            if (interpolation == .cubicspline and input_accessor.count < 2) {
                return fail(
                    diagnostic,
                    "CUBICSPLINE animation sampler requires at least 2 keyframes",
                );
            }
            const output_accessor = accessors[@as(usize, raw_sampler.output)];
            const multiplier: u64 = if (interpolation == .cubicspline) 3 else 1;
            const expected_min = @as(u64, input_accessor.count) * multiplier;
            if (output_accessor.count < expected_min or output_accessor.count % expected_min != 0) {
                return fail(
                    diagnostic,
                    "Animation sampler output count is not a multiple of input keyframes",
                );
            }

            samplers[sampler_index] = .{
                .input = raw_sampler.input,
                .interpolation = interpolation,
                .output = raw_sampler.output,
            };
        }

        const channels = try arena.alloc(AnimationChannel, raw_animation.channels.len);
        for (raw_animation.channels, 0..) |raw_channel, channel_index| {
            if (raw_channel.sampler >= samplers.len) {
                return fail(diagnostic, "Animation channel sampler index out of range");
            }
            if (raw_channel.target.node) |target_node| {
                if (target_node >= node_count) {
                    return fail(diagnostic, "Animation channel target node out of range");
                }
            }
            const path: AnimationPath = blk: {
                const name = raw_channel.target.path;
                if (std.mem.eql(u8, name, "translation")) break :blk .translation;
                if (std.mem.eql(u8, name, "rotation")) break :blk .rotation;
                if (std.mem.eql(u8, name, "scale")) break :blk .scale;
                if (std.mem.eql(u8, name, "weights")) break :blk .weights;
                return fail(diagnostic, "Unknown animation channel target path");
            };

            const sampler = samplers[@as(usize, raw_channel.sampler)];
            try validateAnimationOutputAccessor(
                accessors[@as(usize, sampler.input)],
                accessors[@as(usize, sampler.output)],
                sampler.interpolation,
                path,
                diagnostic,
            );

            channels[channel_index] = .{
                .sampler = raw_channel.sampler,
                .target_node = raw_channel.target.node,
                .target_path = path,
            };
        }

        output[animation_index] = .{
            .name = raw_animation.name,
            .channels = channels,
            .samplers = samplers,
        };
    }
    return output;
}

fn validateAnimationOutputAccessor(
    input: Accessor,
    output: Accessor,
    interpolation: Interpolation,
    path: AnimationPath,
    diagnostic: ?*?[]const u8,
) Error!void {
    assert(input.count > 0);
    assert(output.count > 0);

    const multiplier: u64 = if (interpolation == .cubicspline) 3 else 1;
    const expected_min = @as(u64, input.count) * multiplier;
    assert(output.count >= expected_min);
    assert(output.count % expected_min == 0);
    switch (path) {
        .translation, .scale => {
            if (output.element_type != .vec3 or output.component_type != .f32) {
                return fail(diagnostic, "Translation/scale animation output must be VEC3 f32");
            }
            if (output.count != expected_min) {
                return fail(diagnostic, "Animation output count does not match input keyframes");
            }
        },
        .rotation => {
            if (output.element_type != .vec4) {
                return fail(diagnostic, "Rotation animation output must be VEC4");
            }
            const valid_type = output.component_type == .f32 or
                (output.normalized and (output.component_type == .i8 or
                    output.component_type == .u8 or
                    output.component_type == .i16 or
                    output.component_type == .u16));
            if (!valid_type) {
                return fail(diagnostic, "Rotation animation output must be f32 or normalized int");
            }
            if (output.count != expected_min) {
                return fail(diagnostic, "Rotation animation output count mismatch");
            }
        },
        .weights => {
            if (output.element_type != .scalar) {
                return fail(diagnostic, "Morph weights animation output must be SCALAR");
            }
            const valid_type = output.component_type == .f32 or
                (output.normalized and (output.component_type == .i8 or
                    output.component_type == .u8 or
                    output.component_type == .i16 or
                    output.component_type == .u16));
            if (!valid_type) {
                return fail(diagnostic, "Morph weights output must be f32 or normalized int");
            }
        },
    }
}

// ============================================================================
// Element Decoding & Type-Checking Helpers
// ============================================================================

fn matchesDirectType(accessor: Accessor, comptime T: type) bool {
    return switch (T) {
        f32 => accessor.element_type == .scalar and accessor.component_type == .f32,
        [2]f32 => accessor.element_type == .vec2 and accessor.component_type == .f32,
        [3]f32 => accessor.element_type == .vec3 and accessor.component_type == .f32,
        [4]f32 => accessor.element_type == .vec4 and accessor.component_type == .f32,
        [16]f32 => accessor.element_type == .mat4 and accessor.component_type == .f32,
        u32 => accessor.element_type == .scalar and accessor.component_type == .u32,
        u16 => accessor.element_type == .scalar and accessor.component_type == .u16,
        u8 => accessor.element_type == .scalar and accessor.component_type == .u8,
        [4]u16 => accessor.element_type == .vec4 and accessor.component_type == .u16,
        [4]u8 => accessor.element_type == .vec4 and accessor.component_type == .u8,
        else => false,
    };
}

fn validateReadOutputType(
    accessor: Accessor,
    comptime OutT: type,
    diagnostic: ?*?[]const u8,
) Error!void {
    const valid = switch (OutT) {
        f32 => accessor.element_type == .scalar and isFloatReadable(accessor),
        [2]f32 => accessor.element_type == .vec2 and isFloatReadable(accessor),
        [3]f32 => accessor.element_type == .vec3 and isFloatReadable(accessor),
        [4]f32 => accessor.element_type == .vec4 and isFloatReadable(accessor),
        [16]f32 => accessor.element_type == .mat4 and accessor.component_type == .f32,
        u8 => accessor.element_type == .scalar and !accessor.normalized and
            accessor.component_type == .u8,
        u16 => accessor.element_type == .scalar and !accessor.normalized and
            (accessor.component_type == .u8 or accessor.component_type == .u16),
        u32 => accessor.element_type == .scalar and !accessor.normalized and
            (accessor.component_type == .u8 or
                accessor.component_type == .u16 or
                accessor.component_type == .u32),
        [4]u16 => accessor.element_type == .vec4 and !accessor.normalized and
            (accessor.component_type == .u8 or accessor.component_type == .u16),
        [4]u8 => accessor.element_type == .vec4 and !accessor.normalized and
            accessor.component_type == .u8,
        else => @compileError("Unsupported accessor output type: " ++ @typeName(OutT)),
    };
    if (!valid) {
        return fail(diagnostic, "Accessor element/component type incompatible with requested type");
    }
}

fn isFloatReadable(accessor: Accessor) bool {
    return switch (accessor.component_type) {
        .f32, .i8, .u8, .i16, .u16 => true,
        .u32 => false,
    };
}

fn decodeElement(
    comptime OutT: type,
    component_type: ComponentType,
    normalized: bool,
    raw: []const u8,
    diagnostic: ?*?[]const u8,
) Error!OutT {
    return switch (OutT) {
        f32 => decodeFloatComponent(component_type, normalized, raw, 0, diagnostic),
        [2]f32 => decodeFloatArray(2, component_type, normalized, raw, diagnostic),
        [3]f32 => decodeFloatArray(3, component_type, normalized, raw, diagnostic),
        [4]f32 => decodeFloatArray(4, component_type, normalized, raw, diagnostic),
        [16]f32 => decodeFloatArray(16, component_type, normalized, raw, diagnostic),
        u8 => raw[0],
        u16 => switch (component_type) {
            .u8 => raw[0],
            .u16 => std.mem.readInt(u16, raw[0..2], .little),
            else => unreachable,
        },
        u32 => switch (component_type) {
            .u8 => raw[0],
            .u16 => std.mem.readInt(u16, raw[0..2], .little),
            .u32 => std.mem.readInt(u32, raw[0..4], .little),
            else => unreachable,
        },
        [4]u16 => blk: {
            var result: [4]u16 = undefined;
            for (0..4) |lane| {
                result[lane] = switch (component_type) {
                    .u8 => raw[lane],
                    .u16 => std.mem.readInt(u16, raw[lane * 2 ..][0..2], .little),
                    else => unreachable,
                };
            }
            break :blk result;
        },
        [4]u8 => raw[0..4].*,
        else => unreachable,
    };
}

fn decodeFloatArray(
    comptime count: comptime_int,
    component_type: ComponentType,
    normalized: bool,
    raw: []const u8,
    diagnostic: ?*?[]const u8,
) Error![count]f32 {
    var result: [count]f32 = undefined;
    for (0..count) |lane| {
        result[lane] = try decodeFloatComponent(
            component_type,
            normalized,
            raw,
            @intCast(lane),
            diagnostic,
        );
    }
    return result;
}

/// Decodes one scalar float per glTF 2.0 §3.11 (normalized integers map to [0, 1] or [-1, 1]).
fn decodeFloatComponent(
    component_type: ComponentType,
    normalized: bool,
    raw: []const u8,
    lane: u32,
    diagnostic: ?*?[]const u8,
) Error!f32 {
    const stride = component_type.byteSize();
    const offset: usize = @as(usize, lane) * @as(usize, stride);
    assert(offset + @as(usize, stride) <= raw.len);

    const value: f32 = switch (component_type) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[offset..][0..4], .little)),
        .u8 => blk: {
            const integer: f32 = @floatFromInt(raw[offset]);
            break :blk if (normalized) integer / 255.0 else integer;
        },
        .i8 => blk: {
            const signed: i8 = @bitCast(raw[offset]);
            const integer: f32 = @floatFromInt(signed);
            break :blk if (normalized) @max(integer / 127.0, -1.0) else integer;
        },
        .u16 => blk: {
            const integer: f32 = @floatFromInt(std.mem.readInt(u16, raw[offset..][0..2], .little));
            break :blk if (normalized) integer / 65535.0 else integer;
        },
        .i16 => blk: {
            const integer: f32 = @floatFromInt(std.mem.readInt(i16, raw[offset..][0..2], .little));
            break :blk if (normalized) @max(integer / 32767.0, -1.0) else integer;
        },
        .u32 => unreachable,
    };
    if (!std.math.isFinite(value)) {
        return fail(diagnostic, "Accessor contains non-finite float");
    }
    return value;
}

fn containsFloat(comptime T: type) bool {
    return switch (T) {
        f32, [2]f32, [3]f32, [4]f32, [16]f32 => true,
        else => false,
    };
}

fn isFiniteValue(comptime T: type, value: T) bool {
    return switch (T) {
        f32 => std.math.isFinite(value),
        [2]f32, [3]f32, [4]f32, [16]f32 => blk: {
            for (value) |component| {
                if (!std.math.isFinite(component)) break :blk false;
            }
            break :blk true;
        },
        else => true,
    };
}

// ============================================================================
// Internal Reader, Bounds & Math Utilities
// ============================================================================

inline fn fail(diagnostic: ?*?[]const u8, comptime message: []const u8) Error {
    @branchHint(.cold);
    if (diagnostic) |target| target.* = message;
    return error.ParseFailed;
}

fn takeIntChecked(
    reader: *std.Io.Reader,
    comptime T: type,
    diagnostic: ?*?[]const u8,
    comptime message: []const u8,
) Error!T {
    return reader.takeInt(T, .little) catch |err| switch (err) {
        error.ReadFailed => return error.ReadFailed,
        error.EndOfStream => return fail(diagnostic, message),
    };
}

fn takeChunkType(
    reader: *std.Io.Reader,
    diagnostic: ?*?[]const u8,
    comptime message: []const u8,
) Error!ChunkType {
    const raw = try takeIntChecked(reader, u32, diagnostic, message);
    return @fromBackingInt(raw);
}

fn readExact(
    reader: *std.Io.Reader,
    destination: []u8,
    diagnostic: ?*?[]const u8,
    comptime message: []const u8,
) Error!void {
    reader.readSliceAll(destination) catch |err| switch (err) {
        error.ReadFailed => return error.ReadFailed,
        error.EndOfStream => return fail(diagnostic, message),
    };
}

fn discardExact(
    reader: *std.Io.Reader,
    byte_count: u32,
    diagnostic: ?*?[]const u8,
    comptime message: []const u8,
) Error!void {
    reader.discardAll(@intCast(byte_count)) catch |err| switch (err) {
        error.ReadFailed => return error.ReadFailed,
        error.EndOfStream => return fail(diagnostic, message),
    };
}

fn computeAccessorSpanBytes(count: u32, stride: u32, element_size: u32) ?u32 {
    assert(count > 0);
    assert(element_size > 0);
    const step_bytes = std.math.mul(u64, @as(u64, count - 1), @as(u64, stride)) catch return null;
    const total_bytes = std.math.add(u64, step_bytes, @as(u64, element_size)) catch return null;
    return std.math.cast(u32, total_bytes);
}

fn identityMatrix4() [16]f32 {
    return .{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
}

/// Composes column-major `T * R * S` from glTF TRS properties.
fn matrixFromTRS(trs: TRS) [16]f32 {
    const length_sq = trs.rotation[0] * trs.rotation[0] +
        trs.rotation[1] * trs.rotation[1] +
        trs.rotation[2] * trs.rotation[2] +
        trs.rotation[3] * trs.rotation[3];
    assert(length_sq > 0.0);
    const inverse_length = 1.0 / @sqrt(length_sq);

    const qx = trs.rotation[0] * inverse_length;
    const qy = trs.rotation[1] * inverse_length;
    const qz = trs.rotation[2] * inverse_length;
    const qw = trs.rotation[3] * inverse_length;

    const xx = qx * qx;
    const yy = qy * qy;
    const zz = qz * qz;
    const xy = qx * qy;
    const xz = qx * qz;
    const yz = qy * qz;
    const wx = qw * qx;
    const wy = qw * qy;
    const wz = qw * qz;

    const scale_x = trs.scale[0];
    const scale_y = trs.scale[1];
    const scale_z = trs.scale[2];

    return .{
        (1.0 - 2.0 * (yy + zz)) * scale_x,
        (2.0 * (xy + wz)) * scale_x,
        (2.0 * (xz - wy)) * scale_x,
        0.0,

        (2.0 * (xy - wz)) * scale_y,
        (1.0 - 2.0 * (xx + zz)) * scale_y,
        (2.0 * (yz + wx)) * scale_y,
        0.0,

        (2.0 * (xz + wy)) * scale_z,
        (2.0 * (yz - wx)) * scale_z,
        (1.0 - 2.0 * (xx + yy)) * scale_z,
        0.0,

        trs.translation[0],
        trs.translation[1],
        trs.translation[2],
        1.0,
    };
}

fn multiplyMatrix4(left: [16]f32, right: [16]f32) [16]f32 {
    var result: [16]f32 = undefined;
    for (0..4) |column| {
        const column_offset = column * 4;
        for (0..4) |row| {
            result[column_offset + row] =
                left[0 + row] * right[column_offset + 0] +
                left[4 + row] * right[column_offset + 1] +
                left[8 + row] * right[column_offset + 2] +
                left[12 + row] * right[column_offset + 3];
        }
    }
    return result;
}

fn upper3x3Determinant(matrix: [16]f32) f32 {
    const column_0 = [3]f32{ matrix[0], matrix[1], matrix[2] };
    const column_1 = [3]f32{ matrix[4], matrix[5], matrix[6] };
    const column_2 = [3]f32{ matrix[8], matrix[9], matrix[10] };
    return dotVector3(column_0, crossVector3(column_1, column_2));
}

fn transformPoint(matrix: [16]f32, point: [3]f32) [3]f32 {
    return .{
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    };
}

fn crossVector3(a: [3]f32, b: [3]f32) [3]f32 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn dotVector3(a: [3]f32, b: [3]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn expandAABB(bounds: AABB, point: [3]f32) AABB {
    return .{
        .min = .{
            @min(bounds.min[0], point[0]),
            @min(bounds.min[1], point[1]),
            @min(bounds.min[2], point[2]),
        },
        .max = .{
            @max(bounds.max[0], point[0]),
            @max(bounds.max[1], point[1]),
            @max(bounds.max[2], point[2]),
        },
    };
}

fn mergeAABB(a: AABB, b: AABB) AABB {
    return .{
        .min = .{
            @min(a.min[0], b.min[0]),
            @min(a.min[1], b.min[1]),
            @min(a.min[2], b.min[2]),
        },
        .max = .{
            @max(a.max[0], b.max[0]),
            @max(a.max[1], b.max[1]),
            @max(a.max[2], b.max[2]),
        },
    };
}

// ============================================================================
// Synthetic Unit Tests
// ============================================================================

const TestChunk = struct {
    chunk_type: u32,
    data: []const u8,
    pad_byte: u8 = 0,
};

fn buildTestGLB(
    gpa: Allocator,
    json: []const u8,
    bin_data: ?[]const u8,
    extra_chunks: []const TestChunk,
) ![]u8 {
    var output: std.ArrayList(u8) = .empty;
    errdefer output.deinit(gpa);

    // Placeholder 12-byte header, patched once all chunks are written.
    try output.appendNTimes(gpa, 0, header_size_bytes);
    try appendTestChunk(gpa, &output, @backingInt(ChunkType.json), json, ' ');
    if (bin_data) |bin| {
        try appendTestChunk(gpa, &output, @backingInt(ChunkType.bin), bin, 0);
    }
    for (extra_chunks) |chunk| {
        try appendTestChunk(gpa, &output, chunk.chunk_type, chunk.data, chunk.pad_byte);
    }

    const total_length: u32 = @intCast(output.items.len);
    assert(total_length % 4 == 0);
    std.mem.writeInt(u32, output.items[0..4], glb_magic, .little);
    std.mem.writeInt(u32, output.items[4..8], glb_version_supported, .little);
    std.mem.writeInt(u32, output.items[8..12], total_length, .little);
    return output.toOwnedSlice(gpa);
}

fn appendTestChunk(
    gpa: Allocator,
    output: *std.ArrayList(u8),
    chunk_type: u32,
    data: []const u8,
    pad_byte: u8,
) !void {
    const padding: usize = (4 - (data.len % 4)) % 4;
    const padded_length: u32 = @intCast(data.len + padding);
    var header: [8]u8 = undefined;
    std.mem.writeInt(u32, header[0..4], padded_length, .little);
    std.mem.writeInt(u32, header[4..8], chunk_type, .little);
    try output.appendSlice(gpa, &header);
    try output.appendSlice(gpa, data);
    try output.appendNTimes(gpa, pad_byte, padding);
}

fn appendLittleEndian(
    gpa: Allocator,
    list: *std.ArrayList(u8),
    comptime T: type,
    value: T,
) !void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    switch (@typeInfo(T)) {
        .float => std.mem.writeInt(u32, &bytes, @bitCast(value), .little),
        .int => std.mem.writeInt(T, &bytes, value, .little),
        else => @compileError("unsupported type"),
    }
    try list.appendSlice(gpa, &bytes);
}

fn buildTestPNGChunk(comptime tag: *const [4]u8, comptime data: []const u8) [data.len + 12]u8 {
    return comptime blk: {
        @setEvalBranchQuota(10000);
        var bytes: [data.len + 12]u8 = undefined;
        std.mem.writeInt(u32, bytes[0..4], @intCast(data.len), .big);
        @memcpy(bytes[4..8], tag);
        @memcpy(bytes[8..][0..data.len], data);
        const checksum = std.hash.Crc32.hash(bytes[4 .. 8 + data.len]);
        std.mem.writeInt(u32, bytes[8 + data.len ..][0..4], checksum, .big);
        break :blk bytes;
    };
}

fn buildTestPNG1x1RGBA(comptime rgba: [4]u8) [73]u8 {
    return comptime blk: {
        const signature = [_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
        const header = buildTestPNGChunk("IHDR", &.{ 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0 });
        const row = [_]u8{ 0, rgba[0], rgba[1], rgba[2], rgba[3] };
        var zlib: [16]u8 = undefined;
        @memcpy(zlib[0..3], &[_]u8{ 0x78, 0x01, 0x01 });
        const row_length: u16 = row.len;
        std.mem.writeInt(u16, zlib[3..5], row_length, .little);
        std.mem.writeInt(u16, zlib[5..7], ~row_length, .little);
        @memcpy(zlib[7..12], &row);
        std.mem.writeInt(u32, zlib[12..16], std.hash.Adler32.hash(&row), .big);
        const image_data = buildTestPNGChunk("IDAT", &zlib);
        const end = buildTestPNGChunk("IEND", &.{});
        break :blk signature ++ header ++ image_data ++ end;
    };
}

/// Adversarial `std.Io.Reader` that delivers at most `step_bytes` per stream call, stressing
/// refill boundaries across headers, JSON tokens, BIN payloads, and discarded chunks.
const TrickleReader = struct {
    data: []const u8,
    cursor: usize = 0,
    step_bytes: usize,
    interface: std.Io.Reader,

    fn init(data: []const u8, step_bytes: usize, buffer: []u8) TrickleReader {
        assert(step_bytes > 0);
        return .{
            .data = data,
            .step_bytes = step_bytes,
            .interface = .{
                .vtable = &.{
                    .stream = stream,
                },
                .buffer = buffer,
                .seek = 0,
                .end = 0,
            },
        };
    }

    fn stream(
        reader: *std.Io.Reader,
        writer: *std.Io.Writer,
        limit: std.Io.Limit,
    ) std.Io.Reader.StreamError!usize {
        const self: *TrickleReader = @fieldParentPtr("interface", reader);
        if (self.cursor >= self.data.len) return error.EndOfStream;
        const bounded = limit.sliceConst(self.data[self.cursor..]);
        const chunk_length = @min(bounded.len, self.step_bytes);
        if (chunk_length == 0) return 0;
        const written = try writer.write(bounded[0..chunk_length]);
        self.cursor += written;
        return written;
    }
};

fn expectParseFailedWithDiagnostic(
    bytes: []const u8,
    config: Config,
    expected_substring: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var diagnostic: ?[]const u8 = null;
    const result = fromMemory(bytes, arena.allocator(), &diagnostic, config);
    try std.testing.expectError(error.ParseFailed, result);
    const message = diagnostic orelse return error.TestExpectedDiagnostic;
    if (std.mem.indexOf(u8, message, expected_substring) == null) {
        std.debug.print(
            "Diagnostic mismatch: expected substring '{s}', got '{s}'\n",
            .{ expected_substring, message },
        );
        return error.TestUnexpectedDiagnostic;
    }
}

test "GLB streaming parse, fromFile, unknown chunks, 3-byte BIN pad, and zero-copy fromMemory" {
    const gpa = std.testing.allocator;

    // Build a 17-byte BIN payload (padded to 20 bytes = 3 trailing zero bytes):
    // - offset 0..12:  1 VEC3 f32 position
    // - offset 12..15: 3 u8 indices (0, 0, 0)
    // - offset 15..17: 2 u8 raw payload bytes (for unaligned image check)
    var bin_list: std.ArrayList(u8) = .empty;
    defer bin_list.deinit(gpa);
    try appendLittleEndian(gpa, &bin_list, f32, 1.5);
    try appendLittleEndian(gpa, &bin_list, f32, -2.25);
    try appendLittleEndian(gpa, &bin_list, f32, 3.0);
    try bin_list.appendSlice(gpa, &.{ 0, 0, 0, 0xAA, 0xBB });
    try std.testing.expectEqual(@as(usize, 17), bin_list.items.len);

    const json =
        \\{
        \\  "asset": { "version": "2.0", "generator": "synthetic-test" },
        \\  "extensionsUsed": ["KHR_materials_unlit"],
        \\  "buffers": [{ "byteLength": 17 }],
        \\  "bufferViews": [
        \\    { "buffer": 0, "byteOffset": 0, "byteLength": 12, "target": 34962 },
        \\    { "buffer": 0, "byteOffset": 12, "byteLength": 3, "target": 34963 },
        \\    { "buffer": 0, "byteOffset": 15, "byteLength": 2 }
        \\  ],
        \\  "accessors": [
        \\    {
        \\      "bufferView": 0,
        \\      "componentType": 5126,
        \\      "count": 1,
        \\      "type": "VEC3",
        \\      "min": [1.5, -2.25, 3.0],
        \\      "max": [1.5, -2.25, 3.0]
        \\    },
        \\    { "bufferView": 1, "componentType": 5121, "count": 3, "type": "SCALAR" }
        \\  ],
        \\  "images": [{ "name": "tiny", "bufferView": 2, "mimeType": "image/unknown" }],
        \\  "meshes": [{
        \\    "name": "dot",
        \\    "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }]
        \\  }],
        \\  "nodes": [{ "name": "root_node", "mesh": 0 }],
        \\  "scene": 0,
        \\  "scenes": [{ "name": "main", "nodes": [0] }],
        \\  "unknownTopLevel": { "nested": [1, 2, 3] }
        \\}
    ;

    const unknown_chunk_payload = "EXTRA_CUSTOM_CHUNK_DATA";
    const glb_bytes = try buildTestGLB(gpa, json, bin_list.items, &.{.{
        .chunk_type = 0x58545343, // "CSTX" unknown chunk.
        .data = unknown_chunk_payload,
        .pad_byte = 0xAB,
    }});
    defer gpa.free(glb_bytes);

    // 1. Verify fromMemory borrows BIN zero-copy when aligned, and trims 3 padding bytes.
    {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);
        const input_start = @intFromPtr(glb_bytes.ptr);
        const input_end = input_start + glb_bytes.len;
        const bin_ptr = @intFromPtr(document.bin.ptr);
        try std.testing.expect(bin_ptr >= input_start and bin_ptr < input_end);
        try std.testing.expectEqual(@as(usize, 17), document.bin.len);

        const direct_positions = document.accessorSlice(0, [3]f32) orelse
            return error.TestExpectedDirectSlice;
        try std.testing.expectEqual(@as(usize, 1), direct_positions.len);
        try std.testing.expectEqual([3]f32{ 1.5, -2.25, 3.0 }, direct_positions[0]);
        try std.testing.expectEqualSlices(u8, &.{ 0xAA, 0xBB }, document.imageBytes(0));
        try std.testing.expectEqual(MimeType.unknown, document.images[0].mime_type);
        try std.testing.expectEqual(@as(?u32, 0), document.findNodeByName("root_node"));
        try std.testing.expectEqual(@as(?u32, null), document.findNodeByName("missing"));
    }

    // 2. Verify unaligned fromMemory (shifted +1 byte) safely returns null from accessorSlice
    //    while readElement still succeeds without alignment UB.
    {
        const shifted = try gpa.alloc(u8, glb_bytes.len + 1);
        defer gpa.free(shifted);
        shifted[0] = 0xFF;
        @memcpy(shifted[1..], glb_bytes);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try fromMemory(shifted[1..], arena.allocator(), null, .default);
        try std.testing.expectEqual(@as(?[]const [3]f32, null), document.accessorSlice(0, [3]f32));
        const position = try document.readElement(0, [3]f32, 0, null);
        try std.testing.expectEqual([3]f32{ 1.5, -2.25, 3.0 }, position);
    }

    // 3. Verify 1-byte trickle Reader + exact framing when embedded before trailing bytes.
    {
        const sentinel = "AFTER_GLB_STREAM";
        const combined = try gpa.alloc(u8, glb_bytes.len + sentinel.len);
        defer gpa.free(combined);
        @memcpy(combined[0..glb_bytes.len], glb_bytes);
        @memcpy(combined[glb_bytes.len..], sentinel);

        var trickle_buffer: [7]u8 = undefined;
        var trickle = TrickleReader.init(combined, 1, &trickle_buffer);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try parse(&trickle.interface, arena.allocator(), null, .default);
        try std.testing.expectEqual(@as(usize, 17), document.bin.len);

        // Trailing bytes immediately after the GLB must still sit unread in the reader.
        var tail: [sentinel.len]u8 = undefined;
        try trickle.interface.readSliceAll(&tail);
        try std.testing.expectEqualStrings(sentinel, &tail);
    }

    // 4. Verify fromFile end-to-end against a real temporary file.
    {
        var temp_dir = std.testing.tmpDir(.{});
        defer temp_dir.cleanup();

        try temp_dir.dir.writeFile(std.testing.io, .{
            .sub_path = "sample.glb",
            .data = glb_bytes,
        });
        var file = try temp_dir.dir.openFile(std.testing.io, "sample.glb", .{});
        defer file.close(std.testing.io);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try fromFile(file, std.testing.io, arena.allocator(), null, .default);
        try std.testing.expectEqual(@as(usize, 17), document.bin.len);
        const direct = document.accessorSlice(0, [3]f32) orelse
            return error.TestExpectedDirectSlice;
        try std.testing.expectEqual([3]f32{ 1.5, -2.25, 3.0 }, direct[0]);
    }

    // 5. Verify every truncated prefix 0..glb_bytes.len fails cleanly on fromMemory and parse.
    for (0..glb_bytes.len) |prefix_length| {
        const prefix = glb_bytes[0..prefix_length];
        {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();

            var diagnostic: ?[]const u8 = null;
            try std.testing.expectError(
                error.ParseFailed,
                fromMemory(prefix, arena.allocator(), &diagnostic, .default),
            );
            try std.testing.expect(diagnostic != null);
        }
        {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();

            var reader = std.Io.Reader.fixed(prefix);
            var diagnostic: ?[]const u8 = null;
            try std.testing.expectError(
                error.ParseFailed,
                parse(&reader, arena.allocator(), &diagnostic, .default),
            );
            try std.testing.expect(diagnostic != null);
        }
    }
}

test "Interleaved byteStride, normalized integer unpacking, index widening, and Writer streaming" {
    const gpa = std.testing.allocator;

    // Interleaved vertex buffer (3 vertices, stride = 28 bytes):
    //   0..12:  POSITION (VEC3 f32)
    //   12..16: TEXCOORD_0 (VEC2 u16 normalized)
    //   16..20: COLOR_0 (VEC4 u8 normalized)
    //   20..24: JOINTS_0 (VEC4 u8 unnormalized)
    //   24..28: WEIGHTS_0 (VEC4 u8 normalized)
    // Follow with 3 index buffers: u8 (3B + 1 pad), u16 (6B + 2 pad), u32 (12B),
    // plus an i8 normalized VEC4 and i16 normalized VEC2 to test signed clamping (-128/-32768).
    var bin: std.ArrayList(u8) = .empty;
    defer bin.deinit(gpa);

    const Vertex = struct {
        position: [3]f32,
        texcoord: [2]u16,
        color: [4]u8,
        joints: [4]u8,
        weights: [4]u8,
    };
    const vertices = [_]Vertex{
        .{
            .position = .{ 0.0, 0.0, 0.0 },
            .texcoord = .{ 0, 65535 },
            .color = .{ 255, 0, 128, 255 },
            .joints = .{ 1, 2, 3, 4 },
            .weights = .{ 255, 0, 0, 0 },
        },
        .{
            .position = .{ 1.0, 0.0, 0.0 },
            .texcoord = .{ 32768, 0 },
            .color = .{ 0, 255, 0, 255 },
            .joints = .{ 5, 6, 7, 8 },
            .weights = .{ 0, 255, 0, 0 },
        },
        .{
            .position = .{ 0.0, 1.0, 0.0 },
            .texcoord = .{ 65535, 65535 },
            .color = .{ 0, 0, 255, 255 },
            .joints = .{ 9, 10, 11, 12 },
            .weights = .{ 0, 0, 255, 0 },
        },
    };
    for (vertices) |vertex| {
        for (vertex.position) |component| try appendLittleEndian(gpa, &bin, f32, component);
        for (vertex.texcoord) |component| try appendLittleEndian(gpa, &bin, u16, component);
        try bin.appendSlice(gpa, &vertex.color);
        try bin.appendSlice(gpa, &vertex.joints);
        try bin.appendSlice(gpa, &vertex.weights);
    }
    try std.testing.expectEqual(@as(usize, 84), bin.items.len);

    // Offset 84: u8 indices [0, 1, 2] + 1 byte pad.
    try bin.appendSlice(gpa, &.{ 0, 1, 2, 0 });
    // Offset 88: u16 indices [2, 1, 0] + 2 bytes pad.
    try appendLittleEndian(gpa, &bin, u16, 2);
    try appendLittleEndian(gpa, &bin, u16, 1);
    try appendLittleEndian(gpa, &bin, u16, 0);
    try bin.appendSlice(gpa, &.{ 0, 0 });
    // Offset 96: u32 indices [0, 2, 1].
    try appendLittleEndian(gpa, &bin, u32, 0);
    try appendLittleEndian(gpa, &bin, u32, 2);
    try appendLittleEndian(gpa, &bin, u32, 1);
    // Offset 108: signed normalized i8 VEC4 [-128, -127, 0, 127].
    try bin.appendSlice(gpa, &.{
        @bitCast(@as(i8, -128)),
        @bitCast(@as(i8, -127)),
        0,
        127,
    });
    // Offset 112: signed normalized i16 VEC2 [-32768, 32767].
    try appendLittleEndian(gpa, &bin, i16, -32768);
    try appendLittleEndian(gpa, &bin, i16, 32767);
    try std.testing.expectEqual(@as(usize, 116), bin.items.len);

    const json =
        \\{
        \\  "asset": { "version": "2.0" },
        \\  "buffers": [{ "byteLength": 116 }],
        \\  "bufferViews": [
        \\    { "buffer": 0, "byteOffset": 0, "byteLength": 84, "byteStride": 28 },
        \\    { "buffer": 0, "byteOffset": 84, "byteLength": 3 },
        \\    { "buffer": 0, "byteOffset": 88, "byteLength": 6 },
        \\    { "buffer": 0, "byteOffset": 96, "byteLength": 12 },
        \\    { "buffer": 0, "byteOffset": 108, "byteLength": 4 },
        \\    { "buffer": 0, "byteOffset": 112, "byteLength": 4 }
        \\  ],
        \\  "accessors": [
        \\    {
        \\      "bufferView": 0, "byteOffset": 0, "componentType": 5126,
        \\      "count": 3, "type": "VEC3"
        \\    },
        \\    {
        \\      "bufferView": 0, "byteOffset": 12, "componentType": 5123,
        \\      "normalized": true, "count": 3, "type": "VEC2"
        \\    },
        \\    {
        \\      "bufferView": 0, "byteOffset": 16, "componentType": 5121,
        \\      "normalized": true, "count": 3, "type": "VEC4"
        \\    },
        \\    {
        \\      "bufferView": 0, "byteOffset": 20, "componentType": 5121,
        \\      "count": 3, "type": "VEC4"
        \\    },
        \\    {
        \\      "bufferView": 0, "byteOffset": 24, "componentType": 5121,
        \\      "normalized": true, "count": 3, "type": "VEC4"
        \\    },
        \\    { "bufferView": 1, "componentType": 5121, "count": 3, "type": "SCALAR" },
        \\    { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" },
        \\    { "bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR" },
        \\    {
        \\      "bufferView": 4, "componentType": 5120, "normalized": true,
        \\      "count": 1, "type": "VEC4"
        \\    },
        \\    {
        \\      "bufferView": 5, "componentType": 5122, "normalized": true,
        \\      "count": 1, "type": "VEC2"
        \\    },
        \\    { "componentType": 5126, "count": 2, "type": "VEC3" }
        \\  ],
        \\  "meshes": [{
        \\    "primitives": [{
        \\      "attributes": {
        \\        "POSITION": 0,
        \\        "TEXCOORD_0": 1,
        \\        "COLOR_0": 2,
        \\        "JOINTS_0": 3,
        \\        "WEIGHTS_0": 4
        \\      },
        \\      "indices": 5
        \\    }]
        \\  }]
        \\}
    ;

    const glb_bytes = try buildTestGLB(gpa, json, bin.items, &.{});
    defer gpa.free(glb_bytes);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);

    // Strided accessor cannot return a direct packed slice.
    try std.testing.expectEqual(@as(?[]const [3]f32, null), document.accessorSlice(0, [3]f32));
    // Stream strided positions straight into a fixed Writer buffer.
    var positions_output: [3 * @sizeOf([3]f32)]u8 align(4) = undefined;
    var positions_writer = std.Io.Writer.fixed(&positions_output);
    try document.writeAccessor(0, [3]f32, &positions_writer, null);
    const written_positions = std.mem.bytesAsSlice(
        [3]f32,
        @as([]align(4) const u8, @alignCast(positions_writer.buffered())),
    );
    try std.testing.expectEqual([3]f32{ 0.0, 0.0, 0.0 }, written_positions[0]);
    try std.testing.expectEqual([3]f32{ 1.0, 0.0, 0.0 }, written_positions[1]);
    try std.testing.expectEqual([3]f32{ 0.0, 1.0, 0.0 }, written_positions[2]);

    // Verify normalized u16 TEXCOORD_0, u8 COLOR_0, u8->u16 JOINTS_0, signed i8/i16 clamping.
    const texcoord_0 = try document.readElement(1, [2]f32, 0, null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), texcoord_0[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), texcoord_0[1], 1e-6);

    const color_0 = try document.readElement(2, [4]f32, 0, null);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), color_0[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0 / 255.0), color_0[2], 1e-6);

    const joints_2 = try document.readElement(3, [4]u16, 2, null);
    try std.testing.expectEqual([4]u16{ 9, 10, 11, 12 }, joints_2);

    const signed_i8 = try document.readElement(8, [4]f32, 0, null);
    try std.testing.expectEqual([4]f32{ -1.0, -1.0, 0.0, 1.0 }, signed_i8);

    const signed_i16 = try document.readElement(9, [2]f32, 0, null);
    try std.testing.expectEqual([2]f32{ -1.0, 1.0 }, signed_i16);

    // Zero-backed accessor (bufferView == null) returns exact zeros.
    const zero_vector = try document.readElement(10, [3]f32, 1, null);
    try std.testing.expectEqual([3]f32{ 0.0, 0.0, 0.0 }, zero_vector);

    // Scalar u8/u16 readElement and accessorSlice parity.
    try std.testing.expectEqual(@as(u8, 2), try document.readElement(5, u8, 2, null));
    try std.testing.expectEqual(@as(u16, 1), try document.readElement(6, u16, 1, null));
    try std.testing.expectEqual(@as(u16, 2), try document.readElement(5, u16, 2, null));
    const direct_u16 = document.accessorSlice(6, u16) orelse
        return error.TestExpectedDirectSlice;
    try std.testing.expectEqualSlices(u16, &.{ 2, 1, 0 }, direct_u16);

    // Index widening u8, u16, u32 -> u32 via Writer (u32 hits direct fast path).
    const expected_sets = [_][3]u32{
        .{ 0, 1, 2 },
        .{ 2, 1, 0 },
        .{ 0, 2, 1 },
    };
    for ([_]u32{ 5, 6, 7 }, expected_sets) |accessor_index, expected| {
        var index_bytes: [12]u8 align(4) = undefined;
        var index_writer = std.Io.Writer.fixed(&index_bytes);
        try document.writeIndicesU32(accessor_index, 3, &index_writer, null);
        const widened = std.mem.bytesAsSlice(
            u32,
            @as([]align(4) const u8, @alignCast(index_writer.buffered())),
        );
        try std.testing.expectEqualSlices(u32, &expected, widened);
    }

    // Writer capacity exhaustion returns error.WriteFailed cleanly.
    var tiny_bytes: [4]u8 = undefined;
    var tiny_writer = std.Io.Writer.fixed(&tiny_bytes);
    try std.testing.expectError(
        error.WriteFailed,
        document.writeIndicesU32(5, 3, &tiny_writer, null),
    );
}

test "Scene graph (wide fan-out, mirroring, AABB, empty scenes), skins, animations, cameras, PNG" {
    const gpa = std.testing.allocator;
    const png = @import("png.zig");

    const embedded_png = buildTestPNG1x1RGBA(.{ 255, 0, 0, 255 });

    var bin: std.ArrayList(u8) = .empty;
    defer bin.deinit(gpa);

    // 0..36: 3 VEC3 f32 positions forming a unit triangle in XY.
    const triangle_positions = [_][3]f32{
        .{ 0.0, 0.0, 0.0 },
        .{ 1.0, 0.0, 0.0 },
        .{ 0.0, 1.0, 0.0 },
    };
    for (triangle_positions) |point| {
        for (point) |component| try appendLittleEndian(gpa, &bin, f32, component);
    }
    // 36..100: 1 MAT4 f32 identity inverse bind matrix.
    for (identityMatrix4()) |component| try appendLittleEndian(gpa, &bin, f32, component);
    // 100..108: 2 SCALAR f32 animation keyframe times [0.0, 1.0].
    try appendLittleEndian(gpa, &bin, f32, 0.0);
    try appendLittleEndian(gpa, &bin, f32, 1.0);
    // 108..180: 6 VEC3 f32 CUBICSPLINE outputs (3 * 2 keyframes).
    for (0..18) |index| try appendLittleEndian(gpa, &bin, f32, @floatFromInt(index));
    // 180..180+png.len: embedded 1x1 RGBA red PNG.
    const png_offset = bin.items.len;
    try bin.appendSlice(gpa, &embedded_png);

    // Build JSON dynamically so we include 72 sibling children under node 0 (> 64 hard depth)
    // to prove the O(depth) cursor stack handles wide sibling fan-out cleanly.
    var json_writer: std.Io.Writer.Allocating = .init(gpa);
    defer json_writer.deinit();
    const writer = &json_writer.writer;

    try writer.print(
        \\{{
        \\  "asset": {{ "version": "2.0" }},
        \\  "buffers": [{{ "byteLength": {d} }}],
        \\  "bufferViews": [
        \\    {{ "buffer": 0, "byteOffset": 0,   "byteLength": 36 }},
        \\    {{ "buffer": 0, "byteOffset": 36,  "byteLength": 64 }},
        \\    {{ "buffer": 0, "byteOffset": 100, "byteLength": 8 }},
        \\    {{ "buffer": 0, "byteOffset": 108, "byteLength": 72 }},
        \\    {{ "buffer": 0, "byteOffset": {d}, "byteLength": {d} }}
        \\  ],
        \\  "accessors": [
        \\    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
        \\    {{ "bufferView": 1, "componentType": 5126, "count": 1, "type": "MAT4" }},
        \\    {{ "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR" }},
        \\    {{ "bufferView": 3, "componentType": 5126, "count": 6, "type": "VEC3" }}
        \\  ],
        \\  "images": [{{ "name": "red_1x1", "bufferView": 4, "mimeType": "image/png" }}],
        \\  "samplers": [{{
        \\    "magFilter": 9729,
        \\    "minFilter": 9987,
        \\    "wrapS": 10497,
        \\    "wrapT": 33071
        \\  }}],
        \\  "textures": [{{ "sampler": 0, "source": 0 }}],
        \\  "materials": [
        \\    {{ "name": "default_pbr" }},
        \\    {{
        \\      "name": "hero_material",
        \\      "pbrMetallicRoughness": {{
        \\        "baseColorFactor": [0.8, 0.9, 1.0, 1.0],
        \\        "baseColorTexture": {{ "index": 0, "texCoord": 0 }},
        \\        "metallicFactor": 0.25,
        \\        "roughnessFactor": 0.6
        \\      }},
        \\      "normalTexture": {{ "index": 0, "scale": 0.75 }},
        \\      "occlusionTexture": {{ "index": 0, "strength": 0.5 }},
        \\      "emissiveTexture": {{ "index": 0 }},
        \\      "emissiveFactor": [1.0, 0.2, 0.0],
        \\      "alphaMode": "MASK",
        \\      "alphaCutoff": 0.4,
        \\      "doubleSided": true
        \\    }}
        \\  ],
        \\  "meshes": [
        \\    {{
        \\      "name": "triangle",
        \\      "weights": [0.5],
        \\      "primitives": [{{
        \\        "attributes": {{ "POSITION": 0 }},
        \\        "material": 1,
        \\        "targets": [{{ "POSITION": 0 }}]
        \\      }}]
        \\    }},
        \\    {{
        \\      "name": "wireframe_lines",
        \\      "primitives": [{{ "attributes": {{ "POSITION": 0 }}, "mode": 1 }}]
        \\    }}
        \\  ],
        \\  "cameras": [
        \\    {{
        \\      "name": "perspective",
        \\      "type": "perspective",
        \\      "perspective": {{ "yfov": 1.0, "znear": 0.1, "zfar": 50.0, "aspectRatio": 1.777 }}
        \\    }},
        \\    {{
        \\      "name": "orthographic",
        \\      "type": "orthographic",
        \\      "orthographic": {{ "xmag": 5.0, "ymag": 5.0, "znear": 0.0, "zfar": 20.0 }}
        \\    }}
        \\  ],
        \\  "skins": [{{ "name": "rig", "inverseBindMatrices": 1, "skeleton": 0, "joints": [0] }}],
        \\  "animations": [{{
        \\    "name": "idle",
        \\    "samplers": [{{ "input": 2, "interpolation": "CUBICSPLINE", "output": 3 }}],
        \\    "channels": [
        \\      {{ "sampler": 0, "target": {{ "node": 1, "path": "translation" }} }},
        \\      {{ "sampler": 0, "target": {{ "path": "scale" }} }}
        \\    ]
        \\  }}],
        \\  "nodes": [
        \\    {{
        \\      "name": "mirrored_parent",
        \\      "translation": [2.0, 0.0, 0.0],
        \\      "scale": [-2.0, 1.0, 1.0],
        \\      "children": [1, 2
    , .{ bin.items.len, png_offset, embedded_png.len });

    const extra_sibling_count: u32 = 70;
    for (0..extra_sibling_count) |index| {
        try writer.print(", {d}", .{index + 3});
    }
    try writer.writeAll(
        \\] },
        \\    {
        \\      "name": "mirrored_mesh_child",
        \\      "mesh": 0,
        \\      "skin": 0,
        \\      "translation": [1.0, 0.0, 0.0]
        \\    },
        \\    { "name": "double_mirrored_socket", "camera": 0, "scale": [1.0, -1.0, 1.0] }
    );
    for (0..extra_sibling_count) |index| {
        try writer.print(", {{ \"name\": \"sibling_{d}\" }}", .{index});
    }
    try writer.writeAll(
        \\  ],
        \\  "scene": 0,
        \\  "scenes": [{ "name": "main", "nodes": [0] }]
        \\}
    );

    const glb_bytes = try buildTestGLB(gpa, json_writer.written(), bin.items, &.{});
    defer gpa.free(glb_bytes);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);

    // Verify glTF 2.0 material defaults (metallicFactor = 1.0, roughnessFactor = 1.0).
    const default_pbr = document.materials[0].pbr_metallic_roughness;
    try std.testing.expectEqual(@as(f32, 1.0), default_pbr.metallic_factor);
    try std.testing.expectEqual(@as(f32, 1.0), default_pbr.roughness_factor);
    try std.testing.expectEqual(AlphaMode.@"opaque", document.materials[0].alpha_mode);
    try std.testing.expectEqual(AlphaMode.mask, document.materials[1].alpha_mode);
    try std.testing.expect(document.materials[1].double_sided);
    try std.testing.expectEqual(@as(f32, 0.75), document.materials[1].normal_texture.?.scale);
    try std.testing.expectEqual(@as(f32, 0.5), document.materials[1].occlusion_texture.?.strength);

    // Verify non-triangle mode and morph targets are preserved structurally.
    try std.testing.expectEqual(@as(usize, 1), document.meshes[0].primitives[0].targets.len);
    try std.testing.expectEqual(PrimitiveMode.lines, document.meshes[1].primitives[0].mode);

    // Verify SceneWalker visits all 73 nodes in pre-order and tracks mirroring accurately.
    var walker = document.sceneWalker(null);
    var visited_total: u32 = 0;
    var child_mirrored = false;
    var double_mirrored_is_mirrored = true;
    while (try walker.next(null)) |visited| {
        visited_total += 1;
        if (visited.node_index == 1) {
            child_mirrored = visited.is_mirrored;
            // Parent translated +2 X, scaled -2 X; child at local +1 X -> world X = 2 + (-2 * 1).
            try std.testing.expectApproxEqAbs(@as(f32, 0.0), visited.world_matrix[12], 1e-5);
        }
        if (visited.node_index == 2) {
            double_mirrored_is_mirrored = visited.is_mirrored;
        }
    }
    try std.testing.expectEqual(@as(u32, 3 + extra_sibling_count), visited_total);
    try std.testing.expect(child_mirrored);
    try std.testing.expect(!double_mirrored_is_mirrored);

    // Verify sceneAABB under mirrored parent + translated child:
    // Local X in [0, 1] -> child local [1, 2] -> parent world X = 2 + (-2 * [1, 2]) = [-2, 0].
    const aabb = (try document.sceneAABB(null, null)).?;
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), aabb.min[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), aabb.max[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), aabb.min[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), aabb.max[1], 1e-5);

    // Verify skins, animations, cameras.
    try std.testing.expectEqual(@as(usize, 1), document.skins.len);
    try std.testing.expectEqual(
        Interpolation.cubicspline,
        document.animations[0].samplers[0].interpolation,
    );
    try std.testing.expectEqual(@as(?u32, null), document.animations[0].channels[1].target_node);
    try std.testing.expectEqual(@as(usize, 2), document.cameras.len);

    // Verify zero-copy imageReader -> png.parse chaining.
    var png_scratch = std.heap.ArenaAllocator.init(gpa);
    defer png_scratch.deinit();

    var image_reader = document.imageReader(0);
    const decoded = try png.parse(
        &image_reader,
        png_scratch.allocator(),
        gpa,
        null,
        .{ .flip_vertical_on_load = false, .requested_channels = 4 },
    );
    defer gpa.free(decoded.data);

    try std.testing.expectEqual(@as(u32, 1), decoded.width);
    try std.testing.expectEqual(@as(u32, 1), decoded.height);
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0, 255 }, decoded.data);

    // Verify normal helpers (non-uniform scale cofactor, non-finite +Y fallback, flat normal).
    const scaled = matrixFromTRS(.{ .scale = .{ 10.0, 0.2, 10.0 } });
    const inverse_sqrt_2: f32 = 1.0 / @sqrt(2.0);
    const tilted = transformNormal(scaled, .{ inverse_sqrt_2, inverse_sqrt_2, 0.0 });
    // Squashing Y by 50x relative to X tilts the normal strongly toward +Y.
    try std.testing.expect(tilted[1] > 0.999);
    var col0_nan_matrix = identityMatrix4();
    col0_nan_matrix[0] = std.math.nan(f32);
    try std.testing.expectEqual(
        [3]f32{ 0.0, 1.0, 0.0 },
        transformNormal(col0_nan_matrix, .{ 1.0, 0.0, 0.0 }),
    );
    var inf_matrix = identityMatrix4();
    inf_matrix[5] = std.math.inf(f32);
    try std.testing.expectEqual(
        [3]f32{ 0.0, 1.0, 0.0 },
        transformNormal(inf_matrix, .{ 0.0, 0.0, 1.0 }),
    );
    const flat = computeFlatNormal(.{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 });
    try std.testing.expectEqual([3]f32{ 0.0, 0.0, 1.0 }, flat);
    const degenerate = computeFlatNormal(.{ 1, 1, 1 }, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    try std.testing.expectEqual([3]f32{ 0.0, 1.0, 0.0 }, degenerate);

    // Verify document with no `scenes` falls back to walking all in-degree-0 `root_nodes`.
    {
        const no_scenes_json =
            \\{
            \\  "asset": { "version": "2.0" },
            \\  "nodes": [
            \\    { "name": "root_a", "children": [1] },
            \\    { "name": "child_a" },
            \\    { "name": "root_b" }
            \\  ]
            \\}
        ;
        const no_scenes_glb = try buildTestGLB(gpa, no_scenes_json, null, &.{});
        defer gpa.free(no_scenes_glb);

        var local_arena = std.heap.ArenaAllocator.init(gpa);
        defer local_arena.deinit();

        const local_document = try fromMemory(
            no_scenes_glb,
            local_arena.allocator(),
            null,
            .default,
        );
        try std.testing.expectEqual(@as(usize, 0), local_document.scenes.len);
        try std.testing.expectEqualSlices(u32, &.{ 0, 2 }, local_document.root_nodes);
        var local_walker = local_document.sceneWalker(null);
        var visited_order: [3]u32 = undefined;
        var visited_count: u32 = 0;
        while (try local_walker.next(null)) |visited| {
            visited_order[@as(usize, visited_count)] = visited.node_index;
            visited_count += 1;
        }
        try std.testing.expectEqual(@as(u32, 3), visited_count);
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &visited_order);
        try std.testing.expectEqual(@as(?AABB, null), try local_document.sceneAABB(null, null));
    }
}

fn expectMatrixApproxEqual(expected: [16]f32, actual: [16]f32) !void {
    for (expected, actual) |expected_value, actual_value| {
        try std.testing.expectApproxEqAbs(expected_value, actual_value, 1e-6);
    }
}

/// Applies only the upper 3x3 of a column-major matrix, as for a direction or surface tangent.
fn transformDirectionForTest(matrix: [16]f32, direction: [3]f32) [3]f32 {
    return .{
        matrix[0] * direction[0] + matrix[4] * direction[1] + matrix[8] * direction[2],
        matrix[1] * direction[0] + matrix[5] * direction[1] + matrix[9] * direction[2],
        matrix[2] * direction[0] + matrix[6] * direction[1] + matrix[10] * direction[2],
    };
}

test "Node TRS rotations follow glTF quaternion order and compose as T * R * S" {
    const gpa = std.testing.allocator;

    // Quaternions are (x, y, z, w); 0.70710677 = sin(45 deg) = cos(45 deg) gives 90 deg turns.
    // (0.5, 0.5, 0.5, 0.5) is 120 deg about (1, 1, 1), cycling X -> Y -> Z -> X. It exercises the
    // xy, xz, and yz quaternion terms, which are zero for every single-axis turn.
    const json =
        \\{
        \\  "asset": { "version": "2.0" },
        \\  "nodes": [
        \\    { "rotation": [0.70710677, 0, 0, 0.70710677] },
        \\    { "rotation": [0, 0.70710677, 0, 0.70710677] },
        \\    { "rotation": [0, 0, 0.70710677, 0.70710677] },
        \\    { "rotation": [0.5, 0.5, 0.5, 0.5] },
        \\    {
        \\      "translation": [1, 2, 3],
        \\      "rotation": [0, 0, 0.70710677, 0.70710677],
        \\      "scale": [2, 1, 1]
        \\    },
        \\    { "rotation": [0, 0, 0.70710677, 0.70710677], "children": [6] },
        \\    { "translation": [1, 0, 0] }
        \\  ]
        \\}
    ;
    const glb_bytes = try buildTestGLB(gpa, json, null, &.{});
    defer gpa.free(glb_bytes);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);

    var world_matrices: [7]?[16]f32 = @splat(null);
    var walker = document.sceneWalker(null);
    while (try walker.next(null)) |visited| {
        try std.testing.expect(visited.node_index < world_matrices.len);
        try std.testing.expect(world_matrices[visited.node_index] == null);
        world_matrices[visited.node_index] = visited.world_matrix;
    }

    // Column-major: each row below is the image of one basis vector (X, Y, Z), then translation.
    const expected_matrices = [7][16]f32{
        // 90 deg about X: Y -> Z, Z -> -Y.
        .{
            1.0, 0.0,  0.0, 0.0,
            0.0, 0.0,  1.0, 0.0,
            0.0, -1.0, 0.0, 0.0,
            0.0, 0.0,  0.0, 1.0,
        },
        // 90 deg about Y: X -> -Z, Z -> X.
        .{
            0.0, 0.0, -1.0, 0.0,
            0.0, 1.0, 0.0,  0.0,
            1.0, 0.0, 0.0,  0.0,
            0.0, 0.0, 0.0,  1.0,
        },
        // 90 deg about Z: X -> Y, Y -> -X.
        .{
            0.0,  1.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1.0, 0.0,
            0.0,  0.0, 0.0, 1.0,
        },
        // 120 deg about (1, 1, 1): X -> Y, Y -> Z, Z -> X.
        .{
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        },
        // T * R * S: X is scaled by 2 before the Z turn, so X -> 2Y; translation is applied last.
        // R * S (scale then rotate) would differ, as would applying translation before rotation.
        .{
            0.0,  2.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1.0, 0.0,
            1.0,  2.0, 3.0, 1.0,
        },
        // Parent: 90 deg about Z.
        .{
            0.0,  1.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1.0, 0.0,
            0.0,  0.0, 0.0, 1.0,
        },
        // Child at local +X under the turned parent lands at world +Y (parent * child order).
        .{
            0.0,  1.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1.0, 0.0,
            0.0,  1.0, 0.0, 1.0,
        },
    };
    for (expected_matrices, world_matrices) |expected, maybe_actual| {
        const actual = maybe_actual orelse return error.TestNodeNotVisited;
        try expectMatrixApproxEqual(expected, actual);
    }
}

test "Sampler filter and wrap enums map to their glTF constants" {
    const gpa = std.testing.allocator;

    // The parser maps raw GL constants to enums by hand; check every value against the spec names.
    const json =
        \\{
        \\  "asset": { "version": "2.0" },
        \\  "samplers": [
        \\    { "magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33648 },
        \\    { "magFilter": 9729, "minFilter": 9729, "wrapS": 33648, "wrapT": 10497 },
        \\    { "minFilter": 9984, "wrapS": 10497, "wrapT": 33071 },
        \\    { "minFilter": 9985 },
        \\    { "minFilter": 9986 },
        \\    { "minFilter": 9987 },
        \\    {}
        \\  ]
        \\}
    ;
    const glb_bytes = try buildTestGLB(gpa, json, null, &.{});
    defer gpa.free(glb_bytes);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);

    const ExpectedSampler = struct {
        mag_filter: ?FilterMode,
        min_filter: ?FilterMode,
        wrap_s: WrapMode,
        wrap_t: WrapMode,
    };
    const expected_samplers = [_]ExpectedSampler{
        .{
            .mag_filter = .nearest,
            .min_filter = .nearest,
            .wrap_s = .clamp_to_edge,
            .wrap_t = .mirrored_repeat,
        },
        .{
            .mag_filter = .linear,
            .min_filter = .linear,
            .wrap_s = .mirrored_repeat,
            .wrap_t = .repeat,
        },
        .{
            .mag_filter = null,
            .min_filter = .nearest_mipmap_nearest,
            .wrap_s = .repeat,
            .wrap_t = .clamp_to_edge,
        },
        .{
            .mag_filter = null,
            .min_filter = .linear_mipmap_nearest,
            .wrap_s = .repeat,
            .wrap_t = .repeat,
        },
        .{
            .mag_filter = null,
            .min_filter = .nearest_mipmap_linear,
            .wrap_s = .repeat,
            .wrap_t = .repeat,
        },
        .{
            .mag_filter = null,
            .min_filter = .linear_mipmap_linear,
            .wrap_s = .repeat,
            .wrap_t = .repeat,
        },
        // Omitted filters stay unset; omitted wrap modes default to REPEAT.
        .{ .mag_filter = null, .min_filter = null, .wrap_s = .repeat, .wrap_t = .repeat },
    };
    try std.testing.expectEqual(expected_samplers.len, document.samplers.len);
    for (expected_samplers, document.samplers) |expected, actual| {
        try std.testing.expectEqual(expected.mag_filter, actual.mag_filter);
        try std.testing.expectEqual(expected.min_filter, actual.min_filter);
        try std.testing.expectEqual(expected.wrap_s, actual.wrap_s);
        try std.testing.expectEqual(expected.wrap_t, actual.wrap_t);
    }
}

test "transformNormal keeps normals perpendicular and outward under mirroring and scale" {
    // A mirrored transform maps the outside of a surface to the outside of its image, so the
    // outward normal must stay on the side of the transformed offset `M * normal`. The raw
    // cofactor matrix flips sign when det(M) < 0; this is the case the sign correction handles.
    const inverse_sqrt_14: f32 = 1.0 / @sqrt(14.0);
    const normals = [_][3]f32{
        .{ 1.0, 0.0, 0.0 },
        .{ 0.0, 1.0, 0.0 },
        .{ 0.0, 0.0, 1.0 },
        .{ inverse_sqrt_14, 2.0 * inverse_sqrt_14, -3.0 * inverse_sqrt_14 },
    };
    const transforms = [_]TRS{
        // One mirror axis: det < 0.
        .{ .scale = .{ -1.0, 1.0, 1.0 } },
        // Two mirror axes cancel: det > 0.
        .{ .scale = .{ -1.0, -1.0, 1.0 } },
        // Mirror plus non-uniform scale, rotation, and translation.
        .{
            .translation = .{ 5.0, -2.0, 1.0 },
            .rotation = .{ 0.5, 0.5, 0.5, 0.5 },
            .scale = .{ -2.0, 0.5, 3.0 },
        },
        .{ .rotation = .{ 0.0, 0.0, 0.70710677, 0.70710677 }, .scale = .{ 1.0, 1.0, -4.0 } },
    };

    for (transforms) |trs| {
        const matrix = matrixFromTRS(trs);
        for (normals) |normal| {
            const helper_axis: [3]f32 = if (@abs(normal[0]) < 0.9) .{ 1.0, 0.0, 0.0 } else .{
                0.0, 1.0, 0.0,
            };
            const tangent_a = crossVector3(normal, helper_axis);
            const tangent_b = crossVector3(normal, tangent_a);
            const transformed = transformNormal(matrix, normal);

            try std.testing.expectApproxEqAbs(
                @as(f32, 1.0),
                dotVector3(transformed, transformed),
                1e-5,
            );
            // Perpendicular to the transformed surface.
            try std.testing.expectApproxEqAbs(
                @as(f32, 0.0),
                dotVector3(transformed, transformDirectionForTest(matrix, tangent_a)),
                1e-5,
            );
            try std.testing.expectApproxEqAbs(
                @as(f32, 0.0),
                dotVector3(transformed, transformDirectionForTest(matrix, tangent_b)),
                1e-5,
            );
            // Outward: on the same side as the transformed outward offset.
            try std.testing.expect(
                dotVector3(transformed, transformDirectionForTest(matrix, normal)) > 0.0,
            );
        }
    }

    // Concrete case: mirroring X turns a +X face into a -X face; +Y faces are unchanged.
    const mirror_x = matrixFromTRS(.{ .scale = .{ -1.0, 1.0, 1.0 } });
    const mirrored_x_face = transformNormal(mirror_x, .{ 1.0, 0.0, 0.0 });
    const mirrored_y_face = transformNormal(mirror_x, .{ 0.0, 1.0, 0.0 });
    for ([3]f32{ -1.0, 0.0, 0.0 }, mirrored_x_face) |expected, actual| {
        try std.testing.expectApproxEqAbs(expected, actual, 1e-6);
    }
    for ([3]f32{ 0.0, 1.0, 0.0 }, mirrored_y_face) |expected, actual| {
        try std.testing.expectApproxEqAbs(expected, actual, 1e-6);
    }
}

test "Adversarial container, JSON, URI, extension, bounds, cycle, sentinel, NaN, and config" {
    const gpa = std.testing.allocator;

    // 1. Corrupt header magic, version, length mismatch, trailing bytes, and truncated JSON.
    try expectParseFailedWithDiagnostic(
        &.{ 0, 0, 0, 0, 2, 0, 0, 0, 20, 0, 0, 0 },
        .default,
        "magic",
    );
    {
        const valid_minimum = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"}}",
            null,
            &.{},
        );
        defer gpa.free(valid_minimum);

        var bad_version = try gpa.dupe(u8, valid_minimum);
        defer gpa.free(bad_version);
        std.mem.writeInt(u32, bad_version[4..8], 1, .little);
        try expectParseFailedWithDiagnostic(bad_version, .default, "version");

        // Truncated input slice.
        try expectParseFailedWithDiagnostic(
            valid_minimum[0 .. valid_minimum.len - 4],
            .default,
            "truncated",
        );

        // Trailing bytes past header.length in fromMemory.
        const with_tail = try gpa.alloc(u8, valid_minimum.len + 4);
        defer gpa.free(with_tail);
        @memcpy(with_tail[0..valid_minimum.len], valid_minimum);
        @memset(with_tail[valid_minimum.len..], 0);
        try expectParseFailedWithDiagnostic(with_tail, .default, "trailing bytes");

        // JSON chunk truncated before declared chunk length (even though '}' is valid JSON).
        var truncated_json = try gpa.dupe(u8, valid_minimum);
        defer gpa.free(truncated_json);
        const original_chunk_length = std.mem.readInt(u32, truncated_json[12..16], .little);
        std.mem.writeInt(u32, truncated_json[8..12], @intCast(truncated_json.len + 4), .little);
        std.mem.writeInt(u32, truncated_json[12..16], original_chunk_length + 4, .little);
        var stream_reader = std.Io.Reader.fixed(truncated_json);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var diagnostic: ?[]const u8 = null;
        try std.testing.expectError(
            error.ParseFailed,
            parse(&stream_reader, arena.allocator(), &diagnostic, .default),
        );
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "truncated") != null);
    }

    // 2. NUL padding inside JSON chunk and second trailing JSON object after root value.
    {
        var nul_padded: std.ArrayList(u8) = .empty;
        defer nul_padded.deinit(gpa);
        try nul_padded.appendNTimes(gpa, 0, header_size_bytes);
        try appendTestChunk(
            gpa,
            &nul_padded,
            @backingInt(ChunkType.json),
            "{\"asset\":{\"version\":\"2.0\"}}",
            0,
        );
        std.mem.writeInt(u32, nul_padded.items[0..4], glb_magic, .little);
        std.mem.writeInt(u32, nul_padded.items[4..8], glb_version_supported, .little);
        std.mem.writeInt(u32, nul_padded.items[8..12], @intCast(nul_padded.items.len), .little);
        try expectParseFailedWithDiagnostic(nul_padded.items, .default, "Invalid GLB JSON");

        const trailing_token = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"}}{}",
            null,
            &.{},
        );
        defer gpa.free(trailing_token);
        try expectParseFailedWithDiagnostic(trailing_token, .default, "Invalid GLB JSON");
    }

    // 3. Misplaced BIN chunk at index 2 (after an unknown chunk at index 1).
    {
        const misplaced = try buildTestGLB(gpa, "{\"asset\":{\"version\":\"2.0\"}}", null, &.{
            .{ .chunk_type = 0x58545343, .data = "ABCD" },
            .{ .chunk_type = @backingInt(ChunkType.bin), .data = "1234" },
        });
        defer gpa.free(misplaced);
        try expectParseFailedWithDiagnostic(misplaced, .default, "chunk index 1");
    }

    // 4. Unsupported extensionsRequired & external/data URI rejection.
    {
        const extension_glb = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"extensionsRequired\":[\"KHR_draco\"]}",
            null,
            &.{},
        );
        defer gpa.free(extension_glb);
        try expectParseFailedWithDiagnostic(extension_glb, .default, "extensionsRequired");

        const uri_buffer = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":4,\"uri\":\"a.bin\"}]}",
            null,
            &.{},
        );
        defer gpa.free(uri_buffer);
        try expectParseFailedWithDiagnostic(uri_buffer, .default, "URIs");

        const uri_image = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"}," ++
                "\"images\":[{\"uri\":\"data:image/png;base64,AA==\"}]}",
            null,
            &.{},
        );
        defer gpa.free(uri_image);
        try expectParseFailedWithDiagnostic(uri_image, .default, "URIs");
    }

    // 5. BIN padding > 3, u32 overflow wraparound, alignment, bad byteStride, normalized f32/u32.
    {
        const over_padded = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":4}]}",
            &.{ 0, 0, 0, 0, 0, 0, 0, 0 },
            &.{},
        );
        defer gpa.free(over_padded);
        try expectParseFailedWithDiagnostic(over_padded, .default, "trailing padding");

        const wrap_buffer_view = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":8}]," ++
                "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":4294967280,\"byteLength\":32}]}",
            &.{ 0, 0, 0, 0, 0, 0, 0, 0 },
            &.{},
        );
        defer gpa.free(wrap_buffer_view);
        try expectParseFailedWithDiagnostic(wrap_buffer_view, .default, "exceeds BIN");

        const zeros_16: [16]u8 = @splat(0);
        const zeros_12: [12]u8 = @splat(0);
        const zeros_36: [36]u8 = @splat(0);
        const misaligned = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":16}]," ++
                "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":16}]," ++
                "\"accessors\":[{\"bufferView\":0,\"byteOffset\":2,\"componentType\":5126," ++
                "\"count\":1,\"type\":\"VEC3\"}]}",
            &zeros_16,
            &.{},
        );
        defer gpa.free(misaligned);
        try expectParseFailedWithDiagnostic(misaligned, .default, "alignment");

        const bad_stride_multiple = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":16}]," ++
                "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":16," ++
                "\"byteStride\":6}]}",
            &zeros_16,
            &.{},
        );
        defer gpa.free(bad_stride_multiple);
        try expectParseFailedWithDiagnostic(bad_stride_multiple, .default, "byteStride");

        const small_stride = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":16}]," ++
                "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":16," ++
                "\"byteStride\":8}]," ++
                "\"accessors\":[{\"bufferView\":0,\"componentType\":5126," ++
                "\"count\":1,\"type\":\"VEC3\"}]}",
            &zeros_16,
            &.{},
        );
        defer gpa.free(small_stride);
        try expectParseFailedWithDiagnostic(small_stride, .default, "smaller than accessor");

        const normalized_f32 = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":12}]," ++
                "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":12}]," ++
                "\"accessors\":[{\"bufferView\":0,\"componentType\":5126," ++
                "\"normalized\":true,\"count\":1,\"type\":\"VEC3\"}]}",
            &zeros_12,
            &.{},
        );
        defer gpa.free(normalized_f32);
        try expectParseFailedWithDiagnostic(normalized_f32, .default, "normalized");

        const strided_indices = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":36}]," ++
                "\"bufferViews\":[" ++
                "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36,\"byteStride\":12}]," ++
                "\"accessors\":[" ++
                "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}," ++
                "{\"bufferView\":0,\"componentType\":5125,\"count\":3,\"type\":\"SCALAR\"}]," ++
                "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}]}",
            &zeros_36,
            &.{},
        );
        defer gpa.free(strided_indices);
        try expectParseFailedWithDiagnostic(strided_indices, .default, "byteStride");
    }

    // 6. Node cycles, diamond DAG, matrix+TRS, skin without mesh, CUBICSPLINE<2, bad alphaCutoff,
    //    morph target count mismatch, and Config limit enforcement.
    {
        const cycle = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[{\"children\":[1]},{\"children\":[0]}]}",
            null,
            &.{},
        );
        defer gpa.free(cycle);
        try expectParseFailedWithDiagnostic(cycle, .default, "cycle");

        const diamond = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"}," ++
                "\"nodes\":[{\"children\":[2]},{\"children\":[2]},{}]}",
            null,
            &.{},
        );
        defer gpa.free(diamond);
        try expectParseFailedWithDiagnostic(diamond, .default, "multiple parents");

        const both_transforms = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[{\"matrix\":" ++
                "[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],\"translation\":[1,2,3]}]}",
            null,
            &.{},
        );
        defer gpa.free(both_transforms);
        try expectParseFailedWithDiagnostic(both_transforms, .default, "both matrix and TRS");

        const skin_without_mesh = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"skins\":[{\"joints\":[0]}]," ++
                "\"nodes\":[{\"skin\":0}]}",
            null,
            &.{},
        );
        defer gpa.free(skin_without_mesh);
        try expectParseFailedWithDiagnostic(skin_without_mesh, .default, "reference a mesh");

        const zeros_40: [40]u8 = @splat(0);
        const bad_cubic_spline = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":40}]," ++
                "\"bufferViews\":[" ++
                "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":4}," ++
                "{\"buffer\":0,\"byteOffset\":4,\"byteLength\":36}]," ++
                "\"accessors\":[" ++
                "{\"bufferView\":0,\"componentType\":5126,\"count\":1,\"type\":\"SCALAR\"}," ++
                "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]," ++
                "\"nodes\":[{}]," ++
                "\"animations\":[{\"samplers\":[{\"input\":0,\"interpolation\":\"CUBICSPLINE\"," ++
                "\"output\":1}],\"channels\":[{\"sampler\":0," ++
                "\"target\":{\"node\":0,\"path\":\"translation\"}}]}]}",
            &zeros_40,
            &.{},
        );
        defer gpa.free(bad_cubic_spline);
        try expectParseFailedWithDiagnostic(bad_cubic_spline, .default, "at least 2 keyframes");

        // Unreferenced animation sampler whose output count is not a multiple of input keyframes.
        const zeros_44: [44]u8 = @splat(0);
        const bad_unreferenced_sampler = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":44}]," ++
                "\"bufferViews\":[" ++
                "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":8}," ++
                "{\"buffer\":0,\"byteOffset\":8,\"byteLength\":24}," ++
                "{\"buffer\":0,\"byteOffset\":8,\"byteLength\":36}]," ++
                "\"accessors\":[" ++
                "{\"bufferView\":0,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"}," ++
                "{\"bufferView\":1,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}," ++
                "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]," ++
                "\"nodes\":[{}]," ++
                "\"animations\":[{\"samplers\":[" ++
                "{\"input\":0,\"output\":1}," ++
                "{\"input\":0,\"output\":2}]," ++
                "\"channels\":[{\"sampler\":0," ++
                "\"target\":{\"node\":0,\"path\":\"translation\"}}]}]}",
            &zeros_44,
            &.{},
        );
        defer gpa.free(bad_unreferenced_sampler);
        try expectParseFailedWithDiagnostic(
            bad_unreferenced_sampler,
            .default,
            "not a multiple of input keyframes",
        );

        const negative_cutoff = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"materials\":[{\"alphaCutoff\":-0.1}]}",
            null,
            &.{},
        );
        defer gpa.free(negative_cutoff);
        try expectParseFailedWithDiagnostic(negative_cutoff, .default, "alphaCutoff");

        // Depth 3 chain (0 -> 1 -> 2) passes with scene_depth_max=3 and fails with 2.
        const deep = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"}," ++
                "\"nodes\":[{\"children\":[1]},{\"children\":[2]},{}]}",
            null,
            &.{},
        );
        defer gpa.free(deep);
        try expectParseFailedWithDiagnostic(deep, .{ .scene_depth_max = 2 }, "depth");
        try expectParseFailedWithDiagnostic(deep, .{ .node_count_max = 2 }, "node_count_max");
        try expectParseFailedWithDiagnostic(deep, .{ .json_bytes_max = 16 }, "json_bytes_max");
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        _ = try fromMemory(deep, arena.allocator(), null, .{ .scene_depth_max = 3 });
    }

    // 7. Primitive-restart sentinels (u8 0xFF, u16 0xFFFF, u32 0xFFFFFFFF), out-of-range index,
    //    and both packed and strided binary NaN/+Inf floats inside BIN.
    {
        var bin: std.ArrayList(u8) = .empty;
        defer bin.deinit(gpa);
        // 0..12: packed NaN VEC3 f32.
        try appendLittleEndian(gpa, &bin, f32, std.math.nan(f32));
        try appendLittleEndian(gpa, &bin, f32, 0.0);
        try appendLittleEndian(gpa, &bin, f32, 0.0);
        // 12..28: strided (stride 16) +Inf VEC3 f32.
        try appendLittleEndian(gpa, &bin, f32, 0.0);
        try appendLittleEndian(gpa, &bin, f32, std.math.inf(f32));
        try appendLittleEndian(gpa, &bin, f32, 0.0);
        try appendLittleEndian(gpa, &bin, f32, 0.0);
        // 28..32: u8 indices [0, 255, 0] + 1 pad.
        try bin.appendSlice(gpa, &.{ 0, 255, 0, 0 });
        // 32..40: u16 indices [0, 65535, 0] + 2 pad.
        try appendLittleEndian(gpa, &bin, u16, 0);
        try appendLittleEndian(gpa, &bin, u16, 65535);
        try appendLittleEndian(gpa, &bin, u16, 0);
        try bin.appendSlice(gpa, &.{ 0, 0 });
        // 40..52: u32 indices [0, 0xFFFFFFFF, 0].
        try appendLittleEndian(gpa, &bin, u32, 0);
        try appendLittleEndian(gpa, &bin, u32, 0xFFFF_FFFF);
        try appendLittleEndian(gpa, &bin, u32, 0);
        // 52..56: u8 out-of-bounds indices [0, 5, 0] + 1 pad.
        try bin.appendSlice(gpa, &.{ 0, 5, 0, 0 });

        const json =
            \\{
            \\  "asset": { "version": "2.0" },
            \\  "buffers": [{ "byteLength": 56 }],
            \\  "bufferViews": [
            \\    { "buffer": 0, "byteOffset": 0,  "byteLength": 12 },
            \\    { "buffer": 0, "byteOffset": 12, "byteLength": 16, "byteStride": 16 },
            \\    { "buffer": 0, "byteOffset": 28, "byteLength": 3 },
            \\    { "buffer": 0, "byteOffset": 32, "byteLength": 6 },
            \\    { "buffer": 0, "byteOffset": 40, "byteLength": 12 },
            \\    { "buffer": 0, "byteOffset": 52, "byteLength": 3 }
            \\  ],
            \\  "accessors": [
            \\    { "bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3" },
            \\    { "bufferView": 1, "componentType": 5126, "count": 1, "type": "VEC3" },
            \\    { "bufferView": 2, "componentType": 5121, "count": 3, "type": "SCALAR" },
            \\    { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" },
            \\    { "bufferView": 4, "componentType": 5125, "count": 3, "type": "SCALAR" },
            \\    { "bufferView": 5, "componentType": 5121, "count": 3, "type": "SCALAR" }
            \\  ]
            \\}
        ;
        const glb_bytes = try buildTestGLB(gpa, json, bin.items, &.{});
        defer gpa.free(glb_bytes);

        try expectParseFailedWithDiagnostic(glb_bytes, .{ .bin_bytes_max = 16 }, "bin_bytes_max");

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try fromMemory(glb_bytes, arena.allocator(), null, .default);

        // Packed NaN returns null from accessorSlice and fails on readElement / writeAccessor.
        try std.testing.expectEqual(@as(?[]const [3]f32, null), document.accessorSlice(0, [3]f32));

        var diagnostic: ?[]const u8 = null;
        try std.testing.expectError(
            error.ParseFailed,
            document.readElement(0, [3]f32, 0, &diagnostic),
        );
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "non-finite") != null);

        var output_buffer: [12]u8 = undefined;
        var output_writer = std.Io.Writer.fixed(&output_buffer);
        diagnostic = null;
        try std.testing.expectError(
            error.ParseFailed,
            document.writeAccessor(0, [3]f32, &output_writer, &diagnostic),
        );
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "non-finite") != null);

        // Strided +Inf rejected on slow-path writeAccessor.
        output_writer = std.Io.Writer.fixed(&output_buffer);
        diagnostic = null;
        try std.testing.expectError(
            error.ParseFailed,
            document.writeAccessor(1, [3]f32, &output_writer, &diagnostic),
        );
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "non-finite") != null);

        // u8, u16, and u32 primitive-restart sentinels all rejected; u32 fast path writes 0 bytes.
        for ([_]u32{ 2, 3, 4 }) |sentinel_accessor| {
            output_writer = std.Io.Writer.fixed(&output_buffer);
            diagnostic = null;
            try std.testing.expectError(
                error.ParseFailed,
                document.writeIndicesU32(sentinel_accessor, 100_000, &output_writer, &diagnostic),
            );
            try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "primitive-restart") != null);
            if (sentinel_accessor == 4) {
                try std.testing.expectEqual(@as(usize, 0), output_writer.buffered().len);
            }
        }

        // Index >= vertex_count rejected with bounds diagnostic.
        output_writer = std.Io.Writer.fixed(&output_buffer);
        diagnostic = null;
        try std.testing.expectError(
            error.ParseFailed,
            document.writeIndicesU32(5, 3, &output_writer, &diagnostic),
        );
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "vertex bounds") != null);
    }

    // 8. Sparse accessor rejected up-front during parse.
    {
        var bin: std.ArrayList(u8) = .empty;
        defer bin.deinit(gpa);
        try appendLittleEndian(gpa, &bin, u16, 0);
        try bin.appendSlice(gpa, &.{ 0, 0 });
        try appendLittleEndian(gpa, &bin, f32, 1.0);
        try appendLittleEndian(gpa, &bin, f32, 2.0);
        try appendLittleEndian(gpa, &bin, f32, 3.0);

        const json =
            \\{
            \\  "asset": { "version": "2.0" },
            \\  "buffers": [{ "byteLength": 16 }],
            \\  "bufferViews": [
            \\    { "buffer": 0, "byteOffset": 0, "byteLength": 2 },
            \\    { "buffer": 0, "byteOffset": 4, "byteLength": 12 }
            \\  ],
            \\  "accessors": [{
            \\    "componentType": 5126,
            \\    "count": 2,
            \\    "type": "VEC3",
            \\    "sparse": {
            \\      "count": 1,
            \\      "indices": { "bufferView": 0, "componentType": 5123 },
            \\      "values": { "bufferView": 1 }
            \\    }
            \\  }]
            \\}
        ;
        const glb_bytes = try buildTestGLB(gpa, json, bin.items, &.{});
        defer gpa.free(glb_bytes);
        try expectParseFailedWithDiagnostic(glb_bytes, .default, "Sparse accessors");
    }

    // 9. World-matrix and determinant overflow during SceneWalker.next returns ParseFailed.
    {
        const uniform_overflow = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[" ++
                "{\"scale\":[3e38,3e38,3e38],\"children\":[1]}," ++
                "{\"scale\":[3e38,3e38,3e38]}]}",
            null,
            &.{},
        );
        defer gpa.free(uniform_overflow);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();

        const document = try fromMemory(uniform_overflow, arena.allocator(), null, .default);
        var walker = document.sceneWalker(null);
        var diagnostic: ?[]const u8 = null;
        try std.testing.expectError(error.ParseFailed, walker.next(&diagnostic));
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "overflowed") != null);

        // Parent finite (det = 3e38), child multiply overflows X column to +Inf.
        const child_overflow = try buildTestGLB(
            gpa,
            "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[" ++
                "{\"scale\":[3e38,1.0,1.0],\"children\":[1]}," ++
                "{\"scale\":[3e38,1.0,1.0]}]}",
            null,
            &.{},
        );
        defer gpa.free(child_overflow);

        var child_arena = std.heap.ArenaAllocator.init(gpa);
        defer child_arena.deinit();

        const child_document = try fromMemory(
            child_overflow,
            child_arena.allocator(),
            null,
            .default,
        );
        var child_walker = child_document.sceneWalker(null);
        try std.testing.expect((try child_walker.next(null)) != null);
        diagnostic = null;
        try std.testing.expectError(error.ParseFailed, child_walker.next(&diagnostic));
        try std.testing.expect(std.mem.indexOf(u8, diagnostic.?, "world matrix") != null);
    }
}

test "GLB handles allocation failures cleanly across fromMemory and streaming parse" {
    const gpa = std.testing.allocator;
    var bin: std.ArrayList(u8) = .empty;
    defer bin.deinit(gpa);
    for ([_]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 }) |value| {
        try appendLittleEndian(gpa, &bin, f32, value);
    }

    const json =
        \\{
        \\  "asset": { "version": "2.0" },
        \\  "buffers": [{ "byteLength": 36 }],
        \\  "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        \\  "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        \\  "meshes": [{ "name": "mesh", "primitives": [{ "attributes": { "POSITION": 0 } }] }],
        \\  "nodes": [{ "name": "node", "mesh": 0 }],
        \\  "scene": 0,
        \\  "scenes": [{ "nodes": [0] }]
        \\}
    ;
    const valid = try buildTestGLB(gpa, json, bin.items, &.{});
    defer gpa.free(valid);

    const runner = struct {
        fn parseMemory(allocator: Allocator, bytes: []const u8) !void {
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const document = try fromMemory(bytes, arena.allocator(), null, .default);
            try std.testing.expectEqual(@as(usize, 1), document.meshes.len);
        }

        fn parseStream(allocator: Allocator, bytes: []const u8) !void {
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            var reader = std.Io.Reader.fixed(bytes);
            const document = try parse(&reader, arena.allocator(), null, .default);
            try std.testing.expectEqual(@as(usize, 36), document.bin.len);
        }
    };

    try std.testing.checkAllAllocationFailures(gpa, runner.parseMemory, .{valid});
    try std.testing.checkAllAllocationFailures(gpa, runner.parseStream, .{valid});
}
