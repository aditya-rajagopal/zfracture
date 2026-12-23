//! Boulders, a mound of rubble and a ramp in the garden. All but the ramp fade into its ground.

const std = @import("std");
const assert = std.debug.assert;

const dungeon = @import("dungeon_scene.zig");
const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const HeightMap = fr.HeightMap;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;
const Vertex3D = Renderer.Vertex3D;
const MeshHandle = Renderer.MeshHandle;
const CommandBuffer3D = Renderer.CommandBuffer3D;

pub const GardenProps = struct {
    boulder_meshes: [boulder_paths.len]MeshHandle,
    mound: MeshHandle,
    ramp: MeshHandle,
    rock: dungeon.PBRTextureSet,
};

const BoulderShape = enum(u32) { large, tall };
const boulder_paths = [std.enums.values(BoulderShape).len][]const u8{
    "assets/mesh/boulder_large.glb",
    "assets/mesh/boulder_tall.glb",
};

const BoulderSpec = struct {
    shape: BoulderShape,
    x: f32,
    z: f32,
    /// How deep it is sunk into the ground.
    depth_meters: f32,
    turn_radians: f32,
    scale: f32 = 1.0,
    on_ramp: bool = false,

    fn transform(self: BoulderSpec) Transform {
        assert(self.scale > 0.0);
        assert(self.depth_meters >= 0.0);
        const floor_height_meters =
            if (self.on_ramp) rampHeight(self.z) else dungeon.garden_floor_height_meters;
        return Transform.init(
            Vec3.init(self.x, floor_height_meters - self.depth_meters, self.z),
            Quaternion.rotateY(self.turn_radians),
            Vec3.splat(self.scale),
        );
    }
};

const boulders = [_]BoulderSpec{
    .{ .shape = .large, .x = 4.4, .z = 8.4, .depth_meters = 0.32, .turn_radians = 0.4 },
    .{ .shape = .tall, .x = 5.7, .z = 8.9, .depth_meters = 0.22, .turn_radians = 2.1 },
    // In a puddle.
    .{
        .shape = .tall,
        .x = -3.0,
        .z = 14.25,
        .depth_meters = 0.12,
        .turn_radians = 2.9,
        .scale = 0.55,
    },
    .{
        .shape = .tall,
        .x = 9.9,
        .z = 8.2,
        .depth_meters = 0.18,
        .turn_radians = 0.8,
        .scale = 0.8,
        .on_ramp = true,
    },
};

const mound_position: Vec3 = .{
    .x = 5.4,
    .y = dungeon.garden_floor_height_meters,
    .z = 12.4,
};
const mound_radius_meters: f32 = 1.5;
const mound_height_meters: f32 = 0.35;
/// The path uses the same texture at 2.8 m, so these stones are larger.
const mound_meters_per_repeat: f32 = 4.0;

/// Leads up to the top of the east wing's parapet.
const ramp_center_x: f32 = 9.6;
const ramp_start_z: f32 = 9.6;
const ramp_end_z: f32 = 6.2;
const ramp_width_meters: f32 = 3.0;
const ramp_slope_radians: f32 = std.math.atan2(
    dungeon.parapet_height,
    ramp_start_z - ramp_end_z,
);
const ramp_normal: Vec3 = .{
    .x = 0.0,
    .y = @cos(ramp_slope_radians),
    .z = @sin(ramp_slope_radians),
};

fn rampHeight(z: f32) f32 {
    return dungeon.garden_floor_height_meters + (ramp_start_z - z) * @tan(ramp_slope_radians);
}

pub fn load(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    png_scratch_arena: *std.heap.ArenaAllocator,
) !GardenProps {
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    var boulder_meshes: [boulder_paths.len]MeshHandle = undefined;
    for (boulder_paths, &boulder_meshes) |path, *mesh| {
        const geometry = try loadGeometry(io, scratch, path);
        mesh.* = try renderer.createMesh(geometry.vertices, geometry.indices);
    }
    return .{
        .boulder_meshes = boulder_meshes,
        .mound = try renderer.createMesh(&mound_vertices, &mound_indices),
        .ramp = try renderer.createMesh(&ramp_vertices, &ramp_indices),
        .rock = dungeon.loadPBRTextureSet(
            io,
            gpa,
            renderer,
            png_scratch_arena,
            "assets/textures/pbr/rock_color.png",
            "assets/textures/pbr/rock_orm.png",
            "assets/textures/pbr/rock_normal.png",
        ),
    };
}

/// Lets boulders cast shadows from point lights. The mound and the ramp stay out: they are too low
/// and too flat to hide a flame.
pub fn bakeHeights(io: std.Io, gpa: std.mem.Allocator, height_map: *HeightMap) !void {
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    for (boulder_paths, std.enums.values(BoulderShape)) |path, shape| {
        const geometry = try loadGeometry(io, scratch_arena.allocator(), path);
        for (boulders) |boulder| {
            if (boulder.shape != shape) continue;
            height_map.addMesh(geometry.vertices, geometry.indices, boulder.transform());
        }
    }
}

/// `ground` is what the garden's floor is drawn with, and `stones` its cobblestones.
pub fn record(
    command_buffer: *CommandBuffer3D,
    props: GardenProps,
    ground: Renderer.LayeredMaterialHandle,
    stones: dungeon.PBRTextureSet,
) void {
    assert(ground != .default);
    const floor_position = Vec3.init(0.0, dungeon.garden_floor_height_meters, 0.0);
    const on_flat_ground = command_buffer.pushGroundContact(.{
        .ground = ground,
        .floor_position = floor_position,
        .surface_wetness = 0.6,
    });
    const on_ramp = command_buffer.pushGroundContact(.{
        .ground = ground,
        .floor_position = Vec3.init(ramp_center_x, rampHeight(ramp_end_z), ramp_end_z),
        .floor_normal = ramp_normal,
        .surface_wetness = 0.6,
    });
    const rock_material = command_buffer.pushMaterial(.{
        .occlusion_strength = 0.85,
        .normal_scale = 1.0,
        .base_color_texture = props.rock.base_color,
        .orm_texture = props.rock.orm,
        .normal_texture = props.rock.normal,
        .height_meters = 0.08,
    });
    for (boulders) |boulder| {
        command_buffer.pushMeshGrounded(
            props.boulder_meshes[@as(usize, @backingInt(boulder.shape))],
            boulder.transform(),
            rock_material,
            if (boulder.on_ramp) on_ramp else on_flat_ground,
        );
    }

    const mound_contact = command_buffer.pushGroundContact(.{
        .ground = ground,
        .floor_position = floor_position,
        .surface_wetness = 0.5,
    });
    const mound_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.46, 0.39, 0.29, 1.0 },
        .normal_scale = 1.5,
        .occlusion_strength = 0.85,
        .base_color_texture = stones.base_color,
        .orm_texture = stones.orm,
        .normal_texture = stones.normal,
        .height_meters = 0.10,
    });
    const mound_transform =
        Transform.init(mound_position, Quaternion.rotateY(0.7), Vec3.one);
    command_buffer.pushMeshGrounded(
        props.mound,
        mound_transform,
        mound_material,
        mound_contact,
    );
    command_buffer.pushMeshLayered(props.ramp, Transform.identity, ground);
}

const Geometry = struct {
    vertices: []const Vertex3D,
    indices: []const u32,
};

/// Reads the only mesh of a GLB. Its material stays behind, because the boulders share one.
fn loadGeometry(io: std.Io, scratch: std.mem.Allocator, path: []const u8) !Geometry {
    assert(path.len > 0);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to load geometry of {s}: {s}", .{ path, message });
    };
    const document = try fr.glb.fromFile(file, io, scratch, &diagnostic, .default);
    if (document.meshes.len != 1) return error.ExpectedOneMesh;
    if (document.meshes[0].primitives.len != 1) return error.ExpectedOnePrimitive;
    const primitive = document.meshes[0].primitives[0];
    const attributes = primitive.attributes;
    const positions = attributes.position;
    const normals = attributes.normal orelse return error.MissingNormals;
    const uvs = attributes.texcoord_0 orelse return error.MissingUVs;
    const tangents = attributes.tangent orelse return error.MissingTangents;
    const index_accessor = primitive.indices orelse return error.MissingIndices;

    const vertex_count = document.accessors[@as(usize, positions)].count;
    const vertices = try scratch.alloc(Vertex3D, @as(usize, vertex_count));
    for (vertices, 0..) |*vertex, index_usize| {
        const index: u32 = @intCast(index_usize);
        vertex.* = .{
            .position = try document.readElement(positions, [3]f32, index, &diagnostic),
            .normal = try document.readElement(normals, [3]f32, index, &diagnostic),
            .uv = try document.readElement(uvs, [2]f32, index, &diagnostic),
            .tangent = try document.readElement(tangents, [4]f32, index, &diagnostic),
        };
    }
    const index_count = document.accessors[@as(usize, index_accessor)].count;
    const indices = try scratch.alloc(u32, @as(usize, index_count));
    var writer: std.Io.Writer = .fixed(std.mem.sliceAsBytes(indices));
    try document.writeIndicesU32(index_accessor, vertex_count, &writer, &diagnostic);
    assert(writer.end == std.mem.sliceAsBytes(indices).len);
    return .{ .vertices = vertices, .indices = indices };
}

const mound_ring_count: u32 = 10;
const mound_segment_count: u32 = 32;
const mound_vertices = makeMoundVertices();
const mound_indices = makeMoundIndices();

/// A smooth, shallow dome of rings around a middle vertex. All its bumps come from the height map.
fn makeMoundVertices() [1 + mound_ring_count * mound_segment_count]Vertex3D {
    @setEvalBranchQuota(100_000);
    var vertices: [1 + mound_ring_count * mound_segment_count]Vertex3D = undefined;
    vertices[0] = moundVertex(0.0, 0.0);
    for (0..mound_ring_count) |ring| {
        const distance = mound_radius_meters * @as(f32, @floatFromInt(ring + 1)) /
            @as(f32, mound_ring_count);
        for (0..mound_segment_count) |segment| {
            const angle = 2.0 * std.math.pi * @as(f32, @floatFromInt(segment)) /
                @as(f32, mound_segment_count);
            vertices[1 + ring * mound_segment_count + segment] = moundVertex(distance, angle);
        }
    }
    return vertices;
}

fn moundVertex(distance: f32, angle_radians: f32) Vertex3D {
    assert(distance >= 0.0);
    assert(distance <= mound_radius_meters + 1e-4);
    const x = distance * @cos(angle_radians);
    const z = distance * @sin(angle_radians);
    // Flat in the middle and at the rim, where the ground swallows the stones one by one.
    const phase = distance * std.math.pi / mound_radius_meters;
    const height = mound_height_meters * 0.5 * (1.0 + @cos(phase));
    const slope = -mound_height_meters * 0.5 * @sin(phase) * std.math.pi / mound_radius_meters;
    const slope_x = slope * @cos(angle_radians);
    const normal = Vec3.init(-slope_x, 1.0, -slope * @sin(angle_radians)).normalize();
    // The texture is laid on from above, like the ground's.
    const tangent = Vec3.init(1.0, slope_x, 0.0).normalize();
    return .{
        .position = .{ x, height, z },
        .normal = normal.toArray(),
        .uv = .{ x / mound_meters_per_repeat, z / mound_meters_per_repeat },
        .tangent = .{ tangent.x, tangent.y, tangent.z, 1.0 },
    };
}

fn makeMoundIndices() [3 * mound_segment_count * (2 * mound_ring_count - 1)]u32 {
    @setEvalBranchQuota(100_000);
    var indices: [3 * mound_segment_count * (2 * mound_ring_count - 1)]u32 = undefined;
    var count: usize = 0;
    for (0..mound_segment_count) |segment| {
        const next = @mod(segment + 1, mound_segment_count);
        indices[count..][0..3].* = .{ 0, 1 + next, 1 + segment };
        count += 3;
        for (0..mound_ring_count - 1) |ring| {
            const inner = 1 + ring * mound_segment_count;
            const outer = inner + mound_segment_count;
            indices[count..][0..6].* = .{
                inner + segment, inner + next, outer + next,
                inner + segment, outer + next, outer + segment,
            };
            count += 6;
        }
    }
    assert(count == indices.len);
    return indices;
}

const ramp_vertices = makeRampVertices();
const ramp_indices = [_]u32{ 0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9 };

/// A bank of earth in world space: the way up, and a flank on both sides. It reaches below the
/// ground, so that no gap shows where it starts.
fn makeRampVertices() [10]Vertex3D {
    const sunk_meters: f32 = 0.10;
    const start_z = ramp_start_z + sunk_meters / @tan(ramp_slope_radians);
    const bottom = rampHeight(start_z);
    const top = rampHeight(ramp_end_z);
    assert(bottom < dungeon.garden_floor_height_meters);
    const left = ramp_center_x - ramp_width_meters * 0.5;
    const right = ramp_center_x + ramp_width_meters * 0.5;
    const flank_width = (top - bottom) * 1.4;

    const start_left = Vec3.init(left, bottom, start_z);
    const start_right = Vec3.init(right, bottom, start_z);
    const end_left = Vec3.init(left, top, ramp_end_z);
    const end_right = Vec3.init(right, top, ramp_end_z);
    const foot_left = Vec3.init(left - flank_width, bottom, ramp_end_z);
    const foot_right = Vec3.init(right + flank_width, bottom, ramp_end_z);
    return makeFace(4, .{ start_left, start_right, end_right, end_left }) ++
        makeFace(3, .{ foot_left, start_left, end_left }) ++
        makeFace(3, .{ start_right, foot_right, end_right });
}

/// Layered materials use neither UVs nor tangents.
fn makeFace(comptime corner_count: u32, corners: [corner_count]Vec3) [corner_count]Vertex3D {
    comptime assert(corner_count >= 3);
    const normal = corners[1].sub(corners[0]).cross(corners[2].sub(corners[0])).normalize();
    assert(normal.y > 0.0);
    var vertices: [corner_count]Vertex3D = undefined;
    for (corners, &vertices) |corner, *vertex| {
        vertex.* = .{
            .position = corner.toArray(),
            .normal = normal.toArray(),
            .uv = .{ 0.0, 0.0 },
            .tangent = .{ 0.0, 0.0, 0.0, 1.0 },
        };
    }
    return vertices;
}
