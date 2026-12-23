//! Shared five-room dungeon architecture, PBR textures, camera controller, and frame timing
//! helpers reused across the 3D testbeds (`gpu_3d` and `point_lights`).

const std = @import("std");
const assert = std.debug.assert;

const fr = @import("fracture");
const garden_props = @import("garden_props.zig");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const PerspectiveCamera = fr.camera.PerspectiveCamera;
const HeightMap = fr.HeightMap;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;
const Vertex3D = Renderer.Vertex3D;
const MeshHandle = Renderer.MeshHandle;
const Lighting3D = Renderer.Lighting3D;
const GPUPassTimings3D = Renderer.GPUPassTimings3D;
const CommandBuffer3D = Renderer.CommandBuffer3D;

// sRGB background equivalent to linear `(0.015, 0.017, 0.024)`.
pub const background_clear_srgb: fr.Color = .{ .r = 0.130, .g = 0.139, .b = 0.168, .a = 1.0 };

pub const PBRTextureSet = struct {
    base_color: fr.TextureSRGB,
    orm: fr.TextureLinear,
    normal: fr.TextureLinear,
};

pub const DungeonAssets = struct {
    courtyard_floor: MeshHandle,
    wing_floor: MeshHandle,
    shrine_floor: MeshHandle,
    garden_ground: MeshHandle,
    brick_walls: [brick_dungeon_walls.len]MeshHandle,
    metal_walls: [metallic_accent_walls.len]MeshHandle,
    pillar_shaft: MeshHandle,
    pillar_plinth: MeshHandle,
    shrine_dais: MeshHandle,
    receiver_column: MeshHandle,
    roof: [roof_blocks.len]MeshHandle,
    cube: MeshHandle,
    cobblestone_srgb: fr.TextureSRGB,
    courtyard_wet_orm: fr.TextureLinear,
    courtyard_wet_normal: fr.TextureLinear,
    bricks: PBRTextureSet,
    mud: PBRTextureSet,
    stones: PBRTextureSet,
    moss: PBRTextureSet,
    garden_mask: Renderer.LayerMask,
    garden_props: garden_props.GardenProps,
    marble: PBRTextureSet,
    metal: PBRTextureSet,
    font: fr.TexturePremultipliedSRGB,
};

pub const wall_height: f32 = 2.6;
pub const parapet_height: f32 = 0.85;
pub const wall_thickness: f32 = 0.55;
pub const brick_meters_per_tile: f32 = 2.2;
pub const metal_meters_per_tile: f32 = 2.2;
pub const marble_meters_per_tile: f32 = 3.0;
// The scan contains bootprints, which are life-size (~0.34 m) at this scale.
pub const mud_meters_per_tile: f32 = 1.2;
const stones_meters_per_tile: f32 = 2.8;
const moss_meters_per_tile: f32 = 2.0;
const garden_ground_size_meters: f32 = 100.0;
const garden_ground_center_z: f32 = 10.0;
/// The garden path starts here, below the courtyard floor.
const garden_path_start_z: f32 = 6.0;
/// Middle of the clearing next to the garden path, where people camp.
pub const camp_center: Vec3 = .{ .x = -4.7, .y = 0.0, .z = 10.8 };

pub const WallSegment = struct {
    center_x: f32,
    center_z: f32,
    size_x: f32,
    size_y: f32,
    size_z: f32,

    pub fn init(
        center_x: f32,
        center_z: f32,
        size_x: f32,
        size_y: f32,
        size_z: f32,
    ) WallSegment {
        return .{
            .center_x = center_x,
            .center_z = center_z,
            .size_x = size_x,
            .size_y = size_y,
            .size_z = size_z,
        };
    }

    fn transform(self: WallSegment) Transform {
        return Transform.init(
            Vec3.init(self.center_x, self.size_y * 0.5, self.center_z),
            Quaternion.identity,
            Vec3.init(self.size_x, self.size_y, self.size_z),
        );
    }
};

pub const brick_dungeon_walls = [_]WallSegment{
    // Wing south parapets.
    WallSegment.init(-12.0, 6.0, 9.2, parapet_height, wall_thickness),
    WallSegment.init(12.0, 6.0, 9.2, parapet_height, wall_thickness),
    // Courtyard low south parapet split by a 4.0m south entrance.
    WallSegment.init(-4.5, 6.0, 4.2, parapet_height, wall_thickness),
    WallSegment.init(4.5, 6.0, 4.2, parapet_height, wall_thickness),
    // North Shrine outer walls (north z = -15, west x = -7, east x = +7).
    WallSegment.init(0.0, -15.0, 13.2, wall_height, wall_thickness),
    WallSegment.init(-7.0, -10.5, wall_thickness, wall_height, 8.2),
    WallSegment.init(7.0, -10.5, wall_thickness, wall_height, 8.2),
    // West doorway divider at x = -7 (3.2m open doorway z in [-1.6, 1.6]).
    WallSegment.init(-7.0, -3.9, wall_thickness, wall_height, 3.4),
    WallSegment.init(-7.0, 3.9, wall_thickness, wall_height, 3.4),
    // East doorway divider at x = +7 (3.2m open doorway z in [-1.6, 1.6]).
    WallSegment.init(7.0, -3.9, wall_thickness, wall_height, 3.4),
    WallSegment.init(7.0, 3.9, wall_thickness, wall_height, 3.4),
    // North doorway divider at z = -6 (3.6m open doorway x in [-1.8, 1.8]).
    WallSegment.init(-4.5, -6.0, 4.2, wall_height, wall_thickness),
    WallSegment.init(4.5, -6.0, 4.2, wall_height, wall_thickness),
    // West Sanctum outer wall.
    WallSegment.init(-17.0, 0.0, wall_thickness, wall_height, 11.2),
    // Interior baffle in West Sanctum.
    WallSegment.init(-12.0, -1.2, 0.5, 2.2, 4.0),
    // Interior divider in East Chamber.
    WallSegment.init(13.4, 0.0, 6.2, 2.3, 0.5),
};

pub const metallic_accent_walls = [_]WallSegment{
    // West Sanctum north wall.
    WallSegment.init(-12.0, -6.0, 9.2, wall_height, wall_thickness),
    // East Chamber outer walls (x = +17, north z = -6).
    WallSegment.init(17.0, 0.0, wall_thickness, wall_height, 11.2),
    WallSegment.init(12.0, -6.0, 9.2, wall_height, wall_thickness),
};

const PillarSpec = struct {
    x: f32,
    z: f32,
    width: f32 = 0.85,
    height: f32 = 2.85,

    fn shaftTransform(self: PillarSpec) Transform {
        return Transform.init(
            Vec3.init(self.x, self.height * 0.5, self.z),
            Quaternion.identity,
            Vec3.init(self.width, self.height, self.width),
        );
    }

    fn plinthTransform(self: PillarSpec) Transform {
        return Transform.init(
            Vec3.init(self.x, 0.14, self.z),
            Quaternion.identity,
            Vec3.init(self.width + 0.28, 0.28, self.width + 0.28),
        );
    }
};

const courtyard_floor_transform = floorTransform(0.0, 0.0, 14.0, 12.0);
const shrine_floor_transform = floorTransform(0.0, -10.5, 14.0, 9.0);
/// Open ground around the building and under it, a centimeter below the room floors that cover it.
const garden_ground_transform = Transform.init(
    Vec3.init(0.0, -0.21, garden_ground_center_z),
    Quaternion.identity,
    Vec3.init(garden_ground_size_meters, 0.4, garden_ground_size_meters),
);
pub const garden_floor_height_meters: f32 =
    garden_ground_transform.position.y + garden_ground_transform.scale.y * 0.5;
const west_floor_transform = floorTransform(-12.0, 0.0, 10.0, 12.0);
const east_floor_transform = floorTransform(12.0, 0.0, 10.0, 12.0);
const shrine_dais_transform = Transform.init(
    Vec3.init(0.0, 0.16, -12.4),
    Quaternion.identity,
    Vec3.init(5.4, 0.32, 3.0),
);
const receiver_column_transforms = [_]Transform{
    receiverColumnTransform(-1.8),
    receiverColumnTransform(1.8),
};

/// The top surface sits at `y = 0.0`.
fn floorTransform(center_x: f32, center_z: f32, size_x: f32, size_z: f32) Transform {
    return Transform.init(
        Vec3.init(center_x, -0.2, center_z),
        Quaternion.identity,
        Vec3.init(size_x, 0.4, size_z),
    );
}

fn receiverColumnTransform(center_x: f32) Transform {
    return Transform.init(
        Vec3.init(center_x, 0.85, -9.2),
        Quaternion.identity,
        Vec3.init(0.70, 1.70, 0.70),
    );
}

pub const pillars = [_]PillarSpec{
    // Outer & junction corner pilasters (wider + taller than walls to avoid Z-fighting).
    .{ .x = -17.0, .z = -6.0, .width = 0.95, .height = 2.85 },
    .{ .x = -17.0, .z = 6.0, .width = 0.95, .height = 1.60 },
    .{ .x = 17.0, .z = -6.0, .width = 0.95, .height = 2.85 },
    .{ .x = 17.0, .z = 6.0, .width = 0.95, .height = 1.60 },
    .{ .x = -7.0, .z = -6.0, .width = 0.95, .height = 2.95 },
    .{ .x = 7.0, .z = -6.0, .width = 0.95, .height = 2.95 },
    .{ .x = -7.0, .z = 6.0, .width = 0.95, .height = 1.85 },
    .{ .x = 7.0, .z = 6.0, .width = 0.95, .height = 1.85 },
    .{ .x = -7.0, .z = -15.0, .width = 0.95, .height = 2.95 },
    .{ .x = 7.0, .z = -15.0, .width = 0.95, .height = 2.95 },
    // Doorway jamb pillars (West, East, North, and South entrance).
    .{ .x = -7.0, .z = -1.9, .width = 0.88, .height = 2.95 },
    .{ .x = -7.0, .z = 1.9, .width = 0.88, .height = 2.95 },
    .{ .x = 7.0, .z = -1.9, .width = 0.88, .height = 2.95 },
    .{ .x = 7.0, .z = 1.9, .width = 0.88, .height = 2.95 },
    .{ .x = -2.1, .z = -6.0, .width = 0.88, .height = 3.05 },
    .{ .x = 2.1, .z = -6.0, .width = 0.88, .height = 3.05 },
    .{ .x = -2.1, .z = 6.0, .width = 0.85, .height = 1.65 },
    .{ .x = 2.1, .z = 6.0, .width = 0.85, .height = 1.65 },
    // Courtyard interior columns.
    .{ .x = -4.6, .z = -3.6, .width = 0.80, .height = 2.80 },
    .{ .x = 4.6, .z = -3.6, .width = 0.80, .height = 2.80 },
    .{ .x = -4.6, .z = 3.6, .width = 0.80, .height = 2.80 },
    .{ .x = 4.6, .z = 3.6, .width = 0.80, .height = 2.80 },
    // Wing & Shrine interior columns.
    .{ .x = -10.0, .z = 3.2, .width = 0.78, .height = 2.60 },
    .{ .x = -14.2, .z = -3.4, .width = 0.78, .height = 2.60 },
    .{ .x = 10.2, .z = -3.0, .width = 0.78, .height = 2.60 },
    .{ .x = 10.2, .z = 3.0, .width = 0.78, .height = 2.60 },
    .{ .x = -3.8, .z = -10.4, .width = 0.82, .height = 2.90 },
    .{ .x = 3.8, .z = -10.4, .width = 0.82, .height = 2.90 },
};

/// Axis-aligned box in world-space meters.
const RoofBlock = struct {
    min: Vec3,
    max: Vec3,

    fn size(self: RoofBlock) Vec3 {
        return self.max.sub(self.min);
    }

    fn transform(self: RoofBlock) Transform {
        return Transform.init(
            self.min.add(self.max).scale(0.5),
            Quaternion.identity,
            self.size(),
        );
    }

    fn slab(min_x: f32, min_z: f32, max_x: f32, max_z: f32) RoofBlock {
        return .{
            .min = Vec3.init(min_x, roof_underside_meters, min_z),
            .max = Vec3.init(max_x, roof_top_meters, max_z),
        };
    }

    /// Carries the roof along the garden side, where the walls only reach up to the parapet.
    fn gardenPost(center_x: f32) RoofBlock {
        const half_width: f32 = 0.25;
        return .{
            .min = Vec3.init(center_x - half_width, parapet_height - 0.05, 6.0 - half_width),
            .max = Vec3.init(center_x + half_width, roof_underside_meters, 6.0 + half_width),
        };
    }
};

// The walls end inside the roof, so no moonlight slips in between them.
const roof_underside_meters: f32 = wall_height - 0.05;
const roof_top_meters: f32 = 3.15;

/// Square opening above the courtyard. The moon stands in the north-west, so its light lands
/// about two meters south-east of the opening, in the middle of the floor.
const roof_opening = .{ .min_x = -3.6, .min_z = -3.6, .max_x = 0.4, .max_z = 0.4 };

/// Flat roof over every room but the garden, reaching 0.55 m past the wall center lines.
const roof_blocks = blk: {
    @setEvalBranchQuota(10_000);
    break :blk [_]RoofBlock{
        // West wing, courtyard and east wing, in four pieces around the opening.
        RoofBlock.slab(-17.55, -6.55, roof_opening.min_x, 6.55),
        RoofBlock.slab(roof_opening.max_x, -6.55, 17.55, 6.55),
        RoofBlock.slab(roof_opening.min_x, -6.55, roof_opening.max_x, roof_opening.min_z),
        RoofBlock.slab(roof_opening.min_x, roof_opening.max_z, roof_opening.max_x, 6.55),
        // Shrine.
        RoofBlock.slab(-7.55, -15.55, 7.55, -6.55),
        RoofBlock.gardenPost(-17.0),
        RoofBlock.gardenPost(-12.0),
        RoofBlock.gardenPost(-7.0),
        RoofBlock.gardenPost(-2.1),
        RoofBlock.gardenPost(2.1),
        RoofBlock.gardenPost(7.0),
        RoofBlock.gardenPost(12.0),
        RoofBlock.gardenPost(17.0),
    };
};

comptime {
    // Taller pillars would poke through the roof.
    for (pillars) |pillar| assert(pillar.height < roof_top_meters);
}

/// Horizontal distance from the building: 0 anywhere under its roof, eaves aside.
pub fn distanceFromBuilding(position: Vec3) f32 {
    const wings_x = @max(@abs(position.x) - 17.0, 0.0);
    const wings_z = @max(@abs(position.z) - 6.0, 0.0);
    const shrine_x = @max(@abs(position.x) - 7.0, 0.0);
    const shrine_z = @max(@max(-15.0 - position.z, position.z + 6.0), 0.0);
    return @min(
        @sqrt(wings_x * wings_x + wings_z * wings_z),
        @sqrt(shrine_x * shrine_x + shrine_z * shrine_z),
    );
}

pub fn loadPBRTextureSet(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    png_scratch_arena: *std.heap.ArenaAllocator,
    base_color_path: []const u8,
    orm_path: []const u8,
    normal_path: []const u8,
) PBRTextureSet {
    assert(base_color_path.len > 0);
    assert(orm_path.len > 0);
    assert(normal_path.len > 0);

    const base_color = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        base_color_path,
        .{},
    );
    assert(base_color != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const orm = renderer.loadTextureLinear(
        io,
        gpa,
        png_scratch_arena.allocator(),
        orm_path,
        .{},
    );
    assert(orm != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const normal = renderer.loadTextureLinear(
        io,
        gpa,
        png_scratch_arena.allocator(),
        normal_path,
        .{},
    );
    assert(normal != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    return .{
        .base_color = base_color,
        .orm = orm,
        .normal = normal,
    };
}

pub fn loadDungeonAssets(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
) !DungeonAssets {
    var png_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer png_scratch_arena.deinit();

    const cobblestone_srgb = renderer.loadTextureSRGB(
        io,
        gpa,
        png_scratch_arena.allocator(),
        "assets/textures/cobblestone.png",
        .{},
    );
    assert(cobblestone_srgb != .missing_texture);
    _ = png_scratch_arena.reset(.retain_capacity);

    const bricks = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/bricks_color.png",
        "assets/textures/pbr/bricks_orm.png",
        "assets/textures/pbr/bricks_normal.png",
    );
    const mud = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/mud_color.png",
        "assets/textures/pbr/mud_orm.png",
        "assets/textures/pbr/mud_normal.png",
    );
    const stones = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/stones_color.png",
        "assets/textures/pbr/stones_orm.png",
        "assets/textures/pbr/stones_normal.png",
    );
    const moss = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/moss_color.png",
        "assets/textures/pbr/moss_orm.png",
        "assets/textures/pbr/moss_normal.png",
    );
    const garden_mask = try generateGardenMask(renderer, &png_scratch_arena);
    const props = try garden_props.load(io, gpa, renderer, &png_scratch_arena);
    const marble = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/marble_color.png",
        "assets/textures/pbr/marble_vein_orm.png",
        "assets/textures/pbr/marble_normal.png",
    );
    const metal = loadPBRTextureSet(
        io,
        gpa,
        renderer,
        &png_scratch_arena,
        "assets/textures/pbr/metal_color.png",
        "assets/textures/pbr/metal_orm.png",
        "assets/textures/pbr/metal_normal.png",
    );

    const procedural_surface = try generateProceduralSurfaceTextures(
        renderer,
        &png_scratch_arena,
    );

    const courtyard_floor = try renderer.createMesh(&courtyard_floor_vertices, &unit_cube_indices);
    const wing_floor = try renderer.createMesh(&wing_floor_vertices, &unit_cube_indices);
    const shrine_floor = try renderer.createMesh(&shrine_floor_vertices, &unit_cube_indices);
    const garden_ground = try renderer.createMesh(
        &garden_ground_vertices,
        &unit_cube_indices,
    );

    // Pre-build world-scaled box meshes for each brick and metal wall segment so textures tile at
    // uniform world texel density without horizontal stretching along long corridor walls.
    var brick_walls: [brick_dungeon_walls.len]MeshHandle = undefined;
    for (brick_dungeon_walls, 0..) |wall, index| {
        const vertices = makeWorldScaledBoxVertices(
            wall.size_x,
            wall.size_y,
            wall.size_z,
            brick_meters_per_tile,
        );
        brick_walls[index] = try renderer.createMesh(&vertices, &unit_cube_indices);
    }
    var metal_walls: [metallic_accent_walls.len]MeshHandle = undefined;
    for (metallic_accent_walls, 0..) |wall, index| {
        const vertices = makeWorldScaledBoxVertices(
            wall.size_x,
            wall.size_y,
            wall.size_z,
            metal_meters_per_tile,
        );
        metal_walls[index] = try renderer.createMesh(&vertices, &unit_cube_indices);
    }

    const pillar_shaft_vertices = makeWorldScaledBoxVertices(
        0.85,
        2.85,
        0.85,
        brick_meters_per_tile,
    );
    const pillar_shaft = try renderer.createMesh(&pillar_shaft_vertices, &unit_cube_indices);
    const pillar_plinth_vertices = makeWorldScaledBoxVertices(
        1.15,
        0.35,
        1.15,
        metal_meters_per_tile,
    );
    const pillar_plinth = try renderer.createMesh(&pillar_plinth_vertices, &unit_cube_indices);
    const shrine_dais_vertices = makeWorldScaledBoxVertices(
        5.4,
        0.32,
        3.0,
        marble_meters_per_tile,
    );
    const shrine_dais = try renderer.createMesh(&shrine_dais_vertices, &unit_cube_indices);
    const receiver_column_vertices = makeWorldScaledBoxVertices(
        0.70,
        1.70,
        0.70,
        metal_meters_per_tile,
    );
    const receiver_column = try renderer.createMesh(&receiver_column_vertices, &unit_cube_indices);
    var roof: [roof_blocks.len]MeshHandle = undefined;
    for (roof_blocks, &roof) |block, *mesh| {
        const size = block.size();
        const vertices =
            makeWorldScaledBoxVertices(size.x, size.y, size.z, brick_meters_per_tile);
        mesh.* = try renderer.createMesh(&vertices, &unit_cube_indices);
    }
    const cube = try renderer.createMesh(&unit_cube_vertices, &unit_cube_indices);

    const monogram = fr.Renderer.monogram;
    const font = try renderer.createTexturePremultipliedSRGB(gpa, .{
        .width = monogram.width,
        .height = monogram.height,
        .pixels = &monogram.pixels,
    });
    assert(font != .missing_texture);

    return .{
        .courtyard_floor = courtyard_floor,
        .wing_floor = wing_floor,
        .shrine_floor = shrine_floor,
        .garden_ground = garden_ground,
        .brick_walls = brick_walls,
        .metal_walls = metal_walls,
        .pillar_shaft = pillar_shaft,
        .pillar_plinth = pillar_plinth,
        .shrine_dais = shrine_dais,
        .receiver_column = receiver_column,
        .roof = roof,
        .cube = cube,
        .cobblestone_srgb = cobblestone_srgb,
        .courtyard_wet_orm = procedural_surface.courtyard_wet_orm,
        .courtyard_wet_normal = procedural_surface.courtyard_wet_normal,
        .bricks = bricks,
        .mud = mud,
        .stones = stones,
        .moss = moss,
        .garden_mask = garden_mask,
        .garden_props = props,
        .marble = marble,
        .metal = metal,
        .font = font,
    };
}

/// Height map of everything `recordDungeonArchitecture` draws without the courtyard pedestals,
/// plus `props`, which are transforms of unit cubes. The roof stays out: everything under it
/// would count as solid, and it is above every light anyway. Takes a few milliseconds.
pub fn bakeSceneryHeightMap(
    io: std.Io,
    gpa: std.mem.Allocator,
    props: []const Transform,
) !HeightMap {
    // The outer walls reach about half a meter past the room bounds.
    var height_map = try HeightMap.init(
        gpa,
        .{ .min_x = -17.6, .min_z = -15.6, .max_x = 17.6, .max_z = 15.6 },
        0.05,
    );
    errdefer height_map.deinit(gpa);

    const single_boxes = [_]Transform{
        courtyard_floor_transform,
        shrine_floor_transform,
        garden_ground_transform,
        west_floor_transform,
        east_floor_transform,
        shrine_dais_transform,
    };
    bakeBoxes(&height_map, &single_boxes);
    bakeBoxes(&height_map, &receiver_column_transforms);
    bakeBoxes(&height_map, props);
    try garden_props.bakeHeights(io, gpa, &height_map);
    for (brick_dungeon_walls ++ metallic_accent_walls) |wall| {
        bakeBoxes(&height_map, &.{wall.transform()});
    }
    for (pillars) |pillar| {
        bakeBoxes(&height_map, &.{ pillar.shaftTransform(), pillar.plinthTransform() });
    }
    height_map.buildLevels();
    return height_map;
}

fn bakeBoxes(height_map: *HeightMap, transforms: []const Transform) void {
    for (transforms) |transform| {
        height_map.addMesh(&unit_cube_vertices, &unit_cube_indices, transform);
    }
}

/// Wet mud with a cobblestone path, moss over both, and puddles in the hollows.
fn pushGardenGround(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
) Renderer.LayeredMaterialHandle {
    const mud = command_buffer.pushMaterial(.{
        .base_color = .{ 1.0, 1.0, 1.0, 1.0 },
        .roughness = 0.95,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.mud.base_color,
        .orm_texture = assets.mud.orm,
        .normal_texture = assets.mud.normal,
        .hex_tiling = true,
        .brightness_variation = 0.25,
    });
    const stones = command_buffer.pushMaterial(.{
        .base_color = .{ 0.46, 0.39, 0.29, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        // Twice the real bumps, because stones cast no shadows on each other.
        .normal_scale = 2.0,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.stones.base_color,
        .orm_texture = assets.stones.orm,
        .normal_texture = assets.stones.normal,
        // No hex tiling: it would cut stones in half. The bends, the moss and the changes in
        // brightness hide the repeats.
        .brightness_variation = 0.15,
    });
    const moss = command_buffer.pushMaterial(.{
        .base_color = .{ 0.80, 0.66, 0.55, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        // From this camera, the texture's own bumps are five times as weak as the mud's.
        .normal_scale = 2.8,
        // The texture is dark all over, and point lights fade out where occlusion is strong: at 0.9
        // the campfire does not light the moss at all.
        .occlusion_strength = 0.5,
        .base_color_texture = assets.moss.base_color,
        .orm_texture = assets.moss.orm,
        .normal_texture = assets.moss.normal,
        .hex_tiling = true,
        .brightness_variation = 0.30,
    });
    return command_buffer.pushLayeredMaterial(.{
        .base = .{
            .material = mud,
            .meters_per_repeat = mud_meters_per_tile,
            .height_meters = 0.03,
            .surface_wetness = 0.4,
        },
        // The channels `generateGardenMask` fills.
        .layers = .{
            .{
                .material = stones,
                .meters_per_repeat = stones_meters_per_tile,
                .height_meters = 0.06,
                .surface_wetness = 0.9,
            },
            .{
                .material = moss,
                .meters_per_repeat = moss_meters_per_tile,
                .height_meters = 0.03,
                .surface_wetness = 0.2,
            },
            null,
        },
        .mask = assets.garden_mask,
        .mask_alpha = .{ .wetness = .{
            .water_depth_meters = 0.045,
        } },
    });
}

/// Records the five-room dungeon architecture (floors, brick/metal walls, pilasters, pillars,
/// marble dais, bronze receiver columns, and optional courtyard GLB pedestals) and the garden.
/// Returns what the garden's ground is drawn with, for objects that stand on it.
pub fn recordDungeonArchitecture(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    include_courtyard_pedestals: bool,
) Renderer.LayeredMaterialHandle {
    // --- 1. Tiled room floors (top surface sits cleanly at y = 0.0) ---
    const courtyard_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.92, 0.92, 0.94, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.55,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.cobblestone_srgb,
        .orm_texture = assets.courtyard_wet_orm,
        .normal_texture = assets.courtyard_wet_normal,
    });
    command_buffer.pushMesh(
        assets.courtyard_floor,
        courtyard_floor_transform,
        courtyard_floor_material,
    );

    const shrine_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.74, 0.74, 0.78, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.shrine_floor,
        shrine_floor_transform,
        shrine_floor_material,
    );

    const garden_ground = pushGardenGround(command_buffer, assets);
    command_buffer.pushMeshLayered(
        assets.garden_ground,
        garden_ground_transform,
        garden_ground,
    );
    garden_props.record(command_buffer, assets.garden_props, garden_ground, assets.stones);

    const west_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.36, 0.41, 0.50, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.wing_floor,
        west_floor_transform,
        west_floor_material,
    );

    const east_floor_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.36, 0.45, 0.38, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    command_buffer.pushMesh(
        assets.wing_floor,
        east_floor_transform,
        east_floor_material,
    );

    // --- 2. Brick walls and metallic accent wing walls ---
    const brick_wall_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.86, 0.84, 0.82, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 1.0,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.bricks.base_color,
        .orm_texture = assets.bricks.orm,
        .normal_texture = assets.bricks.normal,
    });
    for (brick_dungeon_walls, 0..) |wall, index| {
        command_buffer.pushMesh(
            assets.brick_walls[index],
            wall.transform(),
            brick_wall_material,
        );
    }

    const metallic_wall_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.86, 0.89, 0.94, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    for (metallic_accent_walls, 0..) |wall, index| {
        command_buffer.pushMesh(
            assets.metal_walls[index],
            wall.transform(),
            metallic_wall_material,
        );
    }

    // --- 3. Corner pilasters, doorway jambs, freestanding columns, pedestals & shrine dais ---
    const pillar_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.80, 0.78, 0.76, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.95,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.bricks.base_color,
        .orm_texture = assets.bricks.orm,
        .normal_texture = assets.bricks.normal,
    });
    const plinth_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.52, 0.54, 0.58, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    const dais_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.30, 0.28, 0.32, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .normal_scale = 0.60,
        .base_color_texture = assets.marble.base_color,
        .orm_texture = assets.marble.orm,
        .normal_texture = assets.marble.normal,
    });
    for (pillars) |pillar| {
        command_buffer.pushMesh(
            assets.pillar_shaft,
            pillar.shaftTransform(),
            pillar_material,
        );
        command_buffer.pushMesh(
            assets.pillar_plinth,
            pillar.plinthTransform(),
            plinth_material,
        );
    }

    command_buffer.pushMesh(
        assets.shrine_dais,
        shrine_dais_transform,
        dais_material,
    );
    if (include_courtyard_pedestals) {
        command_buffer.pushMesh(
            assets.pillar_plinth,
            Transform.init(
                Vec3.init(-2.9, 0.35, 2.4),
                Quaternion.identity,
                Vec3.init(1.2, 0.70, 1.2),
            ),
            plinth_material,
        );
        command_buffer.pushMesh(
            assets.pillar_plinth,
            Transform.init(
                Vec3.init(-2.9, 0.35, -2.4),
                Quaternion.identity,
                Vec3.init(1.2, 0.70, 1.2),
            ),
            plinth_material,
        );
    }

    const receiver_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.94, 0.78, 0.58, 1.0 },
        .roughness = 1.0,
        .metallic = 1.0,
        .normal_scale = 0.85,
        .occlusion_strength = 0.80,
        .base_color_texture = assets.metal.base_color,
        .orm_texture = assets.metal.orm,
        .normal_texture = assets.metal.normal,
    });
    command_buffer.pushMesh(
        assets.receiver_column,
        receiver_column_transforms[0],
        receiver_material,
    );
    command_buffer.pushMesh(
        assets.receiver_column,
        receiver_column_transforms[1],
        receiver_material,
    );
    return garden_ground;
}

/// Records the roof. While `is_visible` is false only its shadow remains, so a camera above it sees
/// into the rooms, and moonlight still comes in through the opening alone.
pub fn recordRoof(
    command_buffer: *CommandBuffer3D,
    assets: DungeonAssets,
    is_visible: bool,
) void {
    if (!is_visible) {
        for (roof_blocks, assets.roof) |block, mesh| {
            command_buffer.pushMeshShadowOnly(mesh, block.transform());
        }
        return;
    }

    const roof_material = command_buffer.pushMaterial(.{
        .base_color = .{ 0.46, 0.47, 0.52, 1.0 },
        .roughness = 1.0,
        .metallic = 0.0,
        .occlusion_strength = 0.85,
        .base_color_texture = assets.bricks.base_color,
        .orm_texture = assets.bricks.orm,
        .normal_texture = assets.bricks.normal,
    });
    for (roof_blocks, assets.roof) |block, mesh| {
        command_buffer.pushMesh(mesh, block.transform(), roof_material);
    }
}

pub fn buildSceneLighting(light_elapsed_seconds: f32, sun_enabled: bool) Lighting3D {
    assert(std.math.isFinite(light_elapsed_seconds));
    assert(light_elapsed_seconds >= 0.0);

    const sun_orbit_speed_radians_per_second: f32 = 0.65;
    const base_sun_azimuth_radians: f32 = std.math.atan2(@as(f32, 0.55), @as(f32, 0.45));
    const sun_azimuth = base_sun_azimuth_radians +
        light_elapsed_seconds * sun_orbit_speed_radians_per_second;
    const horizontal_radius: f32 = @sqrt(@as(f32, 0.55 * 0.55 + 0.45 * 0.45));
    const to_light = Vec3.init(
        @sin(sun_azimuth) * horizontal_radius,
        0.80,
        @cos(sun_azimuth) * horizontal_radius,
    ).normalize();

    if (!sun_enabled) {
        return .{
            .to_light = to_light,
            .light_color = Vec3.zero,
            .sky_ambient = Vec3.zero,
            .ground_ambient = Vec3.zero,
        };
    }

    return .{
        .to_light = to_light,
        .light_color = Vec3.init(4.5, 4.3, 4.0),
        .sky_ambient = Vec3.init(0.12, 0.17, 0.26),
        .ground_ambient = Vec3.init(0.05, 0.04, 0.035),
    };
}

/// Dim blue light from the north-west, for outdoor nights at the indoor exposure.
pub fn buildMoonLighting() Lighting3D {
    return .{
        // 48 degrees above the horizon. North is -Z and west is -X.
        .to_light = Vec3.init(-0.5, 0.8, -0.5).normalize(),
        .light_color = Vec3.init(0.158, 0.220, 0.374),
        .sky_ambient = Vec3.init(0.0026, 0.0040, 0.0074),
        .ground_ambient = Vec3.zero,
    };
}

/// ARPG-first camera controller with a `C` hotkey to detach into free orbit/pan/zoom inspection.
pub const SceneCamera = struct {
    camera: PerspectiveCamera = .{},
    mode: Mode = .arpg,
    target: Vec3 = Vec3.zero,
    yaw_radians: f32 = arpg_yaw_radians,
    pitch_radians: f32 = arpg_pitch_radians,
    distance: f32 = arpg_default_distance,

    pub const Mode = enum { arpg, orbit };

    pub const MoveInput = struct {
        move_forward: bool = false,
        move_backward: bool = false,
        move_left: bool = false,
        move_right: bool = false,
        scroll_steps: i32 = 0,
        orbit_delta_x: i32 = 0,
        orbit_delta_y: i32 = 0,
        pan_delta_x: i32 = 0,
        pan_delta_y: i32 = 0,
    };

    pub const arpg_yaw_radians: f32 = std.math.degreesToRadians(35.0);
    pub const arpg_pitch_radians: f32 = std.math.degreesToRadians(50.0);
    pub const arpg_default_distance: f32 = 18.5;
    pub const arpg_distance_min: f32 = 9.0;
    pub const arpg_distance_max: f32 = 32.0;
    pub const arpg_fov_y_radians: f32 = std.math.degreesToRadians(38.0);
    pub const arpg_clip_near: f32 = 0.5;
    pub const arpg_clip_far: f32 = 85.0;

    pub const orbit_default_yaw_radians: f32 = 0.35;
    pub const orbit_default_pitch_radians: f32 = 0.45;
    pub const orbit_default_distance: f32 = 14.0;
    pub const orbit_distance_min: f32 = 1.5;
    pub const orbit_distance_max: f32 = 50.0;
    pub const orbit_fov_y_radians: f32 = std.math.degreesToRadians(55.0);
    pub const orbit_clip_near: f32 = 0.2;
    pub const orbit_clip_far: f32 = 120.0;

    // Clamp below +/-90 deg so camera forward never becomes collinear with world up.
    const pitch_radians_max: f32 = 1.48;
    const target_limit: f32 = 100.0;
    const orbit_radians_per_viewport_height: f32 = std.math.pi;
    const zoom_factor_per_step: f32 = 0.90;
    const ground_pan_speed_per_distance: f32 = 0.70;

    pub fn init() SceneCamera {
        var controller: SceneCamera = .{};
        controller.applyModeProjection();
        controller.syncCamera();
        return controller;
    }

    pub fn modeLabel(self: *const SceneCamera) []const u8 {
        return switch (self.mode) {
            .arpg => "ARPG",
            .orbit => "Orbit",
        };
    }

    pub fn toggleMode(self: *SceneCamera) void {
        switch (self.mode) {
            .arpg => {
                self.mode = .orbit;
                self.applyModeProjection();
            },
            .orbit => {
                self.mode = .arpg;
                self.target.y = 0.0;
                self.yaw_radians = arpg_yaw_radians;
                self.pitch_radians = arpg_pitch_radians;
                self.distance = std.math.clamp(
                    self.distance,
                    arpg_distance_min,
                    arpg_distance_max,
                );
                self.applyModeProjection();
            },
        }
        self.syncCamera();
    }

    pub fn reset(self: *SceneCamera) void {
        self.target = Vec3.zero;
        switch (self.mode) {
            .arpg => {
                self.yaw_radians = arpg_yaw_radians;
                self.pitch_radians = arpg_pitch_radians;
                self.distance = arpg_default_distance;
            },
            .orbit => {
                self.yaw_radians = orbit_default_yaw_radians;
                self.pitch_radians = orbit_default_pitch_radians;
                self.distance = orbit_default_distance;
            },
        }
        self.applyModeProjection();
        self.syncCamera();
    }

    pub fn update(
        self: *SceneCamera,
        move: MoveInput,
        viewport_height_pixels: u32,
        delta_time_seconds: f32,
    ) void {
        assert(viewport_height_pixels > 0);
        assert(std.math.isFinite(delta_time_seconds));
        assert(delta_time_seconds >= 0.0);

        const height_pixels: f32 = @floatFromInt(viewport_height_pixels);
        const min_distance = if (self.mode == .arpg) arpg_distance_min else orbit_distance_min;
        const max_distance = if (self.mode == .arpg) arpg_distance_max else orbit_distance_max;

        if (self.mode == .orbit and (move.orbit_delta_x != 0 or move.orbit_delta_y != 0)) {
            const radians_per_pixel = orbit_radians_per_viewport_height / height_pixels;
            const next_yaw = self.yaw_radians -
                @as(f32, @floatFromInt(move.orbit_delta_x)) * radians_per_pixel;
            const next_pitch = self.pitch_radians +
                @as(f32, @floatFromInt(move.orbit_delta_y)) * radians_per_pixel;
            assert(std.math.isFinite(next_yaw));
            assert(std.math.isFinite(next_pitch));
            self.yaw_radians = @rem(next_yaw, 2.0 * std.math.pi);
            self.pitch_radians = std.math.clamp(next_pitch, -pitch_radians_max, pitch_radians_max);
            self.syncCamera();
        }

        if (move.scroll_steps != 0) {
            const clamped_steps = std.math.clamp(move.scroll_steps, -64, 64);
            const zoom_multiplier = std.math.pow(
                f32,
                zoom_factor_per_step,
                @as(f32, @floatFromInt(clamped_steps)),
            );
            const next_distance = self.distance * zoom_multiplier;
            assert(std.math.isFinite(next_distance));
            self.distance = std.math.clamp(next_distance, min_distance, max_distance);
        }

        if (self.mode == .orbit and (move.pan_delta_x != 0 or move.pan_delta_y != 0)) {
            const right = self.camera.rightAxis();
            const camera_up = self.camera.upAxis();
            const world_height = 2.0 * self.distance *
                @tan(self.camera.field_of_view_y_radians * 0.5);
            const world_per_pixel = world_height / height_pixels;
            const delta_right = -@as(f32, @floatFromInt(move.pan_delta_x)) * world_per_pixel;
            const delta_up = @as(f32, @floatFromInt(move.pan_delta_y)) * world_per_pixel;
            const pan_offset = right.scale(delta_right).add(camera_up.scale(delta_up));
            self.applyTargetOffset(pan_offset);
        }

        const forward_axis: f32 = @as(f32, if (move.move_forward) 1.0 else 0.0) -
            @as(f32, if (move.move_backward) 1.0 else 0.0);
        const right_axis: f32 = @as(f32, if (move.move_right) 1.0 else 0.0) -
            @as(f32, if (move.move_left) 1.0 else 0.0);
        if (forward_axis != 0.0 or right_axis != 0.0) {
            const input_length = @sqrt(forward_axis * forward_axis + right_axis * right_axis);
            assert(input_length > 0.0);
            const step_distance =
                self.distance * ground_pan_speed_per_distance * delta_time_seconds;
            const ground_forward = Vec3.init(-@sin(self.yaw_radians), 0.0, -@cos(self.yaw_radians));
            const ground_right = Vec3.init(@cos(self.yaw_radians), 0.0, -@sin(self.yaw_radians));
            const move_offset = ground_forward.scale((forward_axis / input_length) * step_distance)
                .add(ground_right.scale((right_axis / input_length) * step_distance));
            self.applyTargetOffset(move_offset);
        }

        self.syncCamera();
        assert(self.pitch_radians >= -pitch_radians_max);
        assert(self.pitch_radians <= pitch_radians_max);
        assert(self.distance >= min_distance);
        assert(self.distance <= max_distance);
    }

    pub fn groundForwardAxis(self: *const SceneCamera) Vec3 {
        return Vec3.init(-@sin(self.yaw_radians), 0.0, -@cos(self.yaw_radians));
    }

    pub fn groundRightAxis(self: *const SceneCamera) Vec3 {
        return Vec3.init(@cos(self.yaw_radians), 0.0, -@sin(self.yaw_radians));
    }

    pub fn applyModeProjection(self: *SceneCamera) void {
        switch (self.mode) {
            .arpg => {
                self.camera.field_of_view_y_radians = arpg_fov_y_radians;
                self.camera.clip_near = arpg_clip_near;
                self.camera.clip_far = arpg_clip_far;
            },
            .orbit => {
                self.camera.field_of_view_y_radians = orbit_fov_y_radians;
                self.camera.clip_near = orbit_clip_near;
                self.camera.clip_far = orbit_clip_far;
            },
        }
    }

    fn applyTargetOffset(self: *SceneCamera, offset: Vec3) void {
        const next_x = self.target.x + offset.x;
        const next_y = if (self.mode == .arpg) 0.0 else self.target.y + offset.y;
        const next_z = self.target.z + offset.z;
        assert(std.math.isFinite(next_x));
        assert(std.math.isFinite(next_y));
        assert(std.math.isFinite(next_z));
        self.target = .{
            .x = std.math.clamp(next_x, -target_limit, target_limit),
            .y = std.math.clamp(next_y, -target_limit, target_limit),
            .z = std.math.clamp(next_z, -target_limit, target_limit),
        };
    }

    pub fn syncCamera(self: *SceneCamera) void {
        const cos_pitch = @cos(self.pitch_radians);
        const offset = Vec3.init(
            cos_pitch * @sin(self.yaw_radians) * self.distance,
            @sin(self.pitch_radians) * self.distance,
            cos_pitch * @cos(self.yaw_radians) * self.distance,
        );
        const eye = self.target.add(offset);
        self.camera.position = eye;
        self.camera.rotation = Quaternion.lookAt(eye, self.target, Vec3.unit_y);
    }
};

pub const GPUPassTimingsMs = struct {
    shadow_ms: f64,
    mesh_ms: f64,
    hiz_ms: f64,
    point_lights_ms: f64,
    gi_trace_ms: f64,
    gi_gather_ms: f64,
    gi_upsample_ms: f64,
    bloom_ms: f64,
    tonemap_hud_ms: f64,

    pub fn sumMs(self: GPUPassTimingsMs) f64 {
        return self.shadow_ms +
            self.mesh_ms +
            self.hiz_ms +
            self.point_lights_ms +
            self.gi_trace_ms +
            self.gi_gather_ms +
            self.gi_upsample_ms +
            self.bloom_ms +
            self.tonemap_hud_ms;
    }
};

pub const WorkTimingSummary = struct {
    cpu_ms: f64,
    gpu_ms: ?f64,
    gpu_passes_ms: ?GPUPassTimingsMs,
};

const GPUPassSumsNs = struct {
    shadow_ns: u128 = 0,
    mesh_ns: u128 = 0,
    hiz_ns: u128 = 0,
    point_lights_ns: u128 = 0,
    gi_trace_ns: u128 = 0,
    gi_gather_ns: u128 = 0,
    gi_upsample_ns: u128 = 0,
    bloom_ns: u128 = 0,
    tonemap_hud_ns: u128 = 0,

    fn add(self: *GPUPassSumsNs, sample: GPUPassTimings3D) void {
        self.shadow_ns += sample.shadow_ns;
        self.mesh_ns += sample.mesh_ns;
        self.hiz_ns += sample.hiz_ns;
        self.point_lights_ns += sample.point_lights_ns;
        self.gi_trace_ns += sample.gi_trace_ns;
        self.gi_gather_ns += sample.gi_gather_ns;
        self.gi_upsample_ns += sample.gi_upsample_ns;
        self.bloom_ns += sample.bloom_ns;
        self.tonemap_hud_ns += sample.tonemap_hud_ns;
    }

    fn sub(self: *GPUPassSumsNs, sample: GPUPassTimings3D) void {
        self.shadow_ns -= sample.shadow_ns;
        self.mesh_ns -= sample.mesh_ns;
        self.hiz_ns -= sample.hiz_ns;
        self.point_lights_ns -= sample.point_lights_ns;
        self.gi_trace_ns -= sample.gi_trace_ns;
        self.gi_gather_ns -= sample.gi_gather_ns;
        self.gi_upsample_ns -= sample.gi_upsample_ns;
        self.bloom_ns -= sample.bloom_ns;
        self.tonemap_hud_ns -= sample.tonemap_hud_ns;
    }

    fn averageMs(self: GPUPassSumsNs, sample_count: u32) GPUPassTimingsMs {
        assert(sample_count > 0);
        const divisor: f64 = @as(f64, @floatFromInt(sample_count)) *
            @as(f64, @floatFromInt(std.time.ns_per_ms));
        return .{
            .shadow_ms = @as(f64, @floatFromInt(self.shadow_ns)) / divisor,
            .mesh_ms = @as(f64, @floatFromInt(self.mesh_ns)) / divisor,
            .hiz_ms = @as(f64, @floatFromInt(self.hiz_ns)) / divisor,
            .point_lights_ms = @as(f64, @floatFromInt(self.point_lights_ns)) / divisor,
            .gi_trace_ms = @as(f64, @floatFromInt(self.gi_trace_ns)) / divisor,
            .gi_gather_ms = @as(f64, @floatFromInt(self.gi_gather_ns)) / divisor,
            .gi_upsample_ms = @as(f64, @floatFromInt(self.gi_upsample_ns)) / divisor,
            .bloom_ms = @as(f64, @floatFromInt(self.bloom_ns)) / divisor,
            .tonemap_hud_ms = @as(f64, @floatFromInt(self.tonemap_hud_ns)) / divisor,
        };
    }
};

/// Fixed-capacity rolling average over the latest 32 frames so HUD CPU/GPU work timings stay
/// readable without single-frame flicker or runtime allocation.
pub const WorkTimingHistory = struct {
    cpu_samples_ns: [sample_count_max]u64 = @splat(0),
    cpu_sum_ns: u128 = 0,
    cpu_count: u32 = 0,
    cpu_cursor: u32 = 0,

    gpu_samples_ns: [sample_count_max]u64 = @splat(0),
    gpu_sum_ns: u128 = 0,
    gpu_count: u32 = 0,
    gpu_cursor: u32 = 0,

    gpu_pass_samples_ns: [sample_count_max]GPUPassTimings3D = @splat(.{}),
    gpu_pass_sums_ns: GPUPassSumsNs = .{},
    gpu_pass_count: u32 = 0,
    gpu_pass_cursor: u32 = 0,

    pub const sample_count_max: u32 = 32;

    pub fn record(
        self: *WorkTimingHistory,
        cpu_work_ns: u64,
        gpu_work_ns: ?u64,
        gpu_pass_timings_3d: ?GPUPassTimings3D,
    ) void {
        assert(self.cpu_count <= sample_count_max);
        assert(self.gpu_count <= sample_count_max);
        assert(self.gpu_pass_count <= sample_count_max);

        const cpu_slot: usize = @intCast(self.cpu_cursor);
        if (self.cpu_count == sample_count_max) {
            self.cpu_sum_ns -= self.cpu_samples_ns[cpu_slot];
        } else {
            self.cpu_count += 1;
        }
        self.cpu_samples_ns[cpu_slot] = cpu_work_ns;
        self.cpu_sum_ns += cpu_work_ns;
        self.cpu_cursor = (self.cpu_cursor + 1) % sample_count_max;

        if (gpu_work_ns) |gpu_ns| {
            const gpu_slot: usize = @intCast(self.gpu_cursor);
            if (self.gpu_count == sample_count_max) {
                self.gpu_sum_ns -= self.gpu_samples_ns[gpu_slot];
            } else {
                self.gpu_count += 1;
            }
            self.gpu_samples_ns[gpu_slot] = gpu_ns;
            self.gpu_sum_ns += gpu_ns;
            self.gpu_cursor = (self.gpu_cursor + 1) % sample_count_max;
        }

        if (gpu_pass_timings_3d) |pass_timings| {
            const pass_slot: usize = @intCast(self.gpu_pass_cursor);
            if (self.gpu_pass_count == sample_count_max) {
                self.gpu_pass_sums_ns.sub(self.gpu_pass_samples_ns[pass_slot]);
            } else {
                self.gpu_pass_count += 1;
            }
            self.gpu_pass_samples_ns[pass_slot] = pass_timings;
            self.gpu_pass_sums_ns.add(pass_timings);
            self.gpu_pass_cursor = (self.gpu_pass_cursor + 1) % sample_count_max;
        }
    }

    pub fn summary(self: *const WorkTimingHistory) WorkTimingSummary {
        assert(self.cpu_count <= sample_count_max);
        assert(self.gpu_count <= sample_count_max);
        assert(self.gpu_pass_count <= sample_count_max);
        const ns_per_ms: f64 = @floatFromInt(std.time.ns_per_ms);
        const cpu_ms: f64 = if (self.cpu_count > 0)
            @as(f64, @floatFromInt(self.cpu_sum_ns)) /
                (@as(f64, @floatFromInt(self.cpu_count)) * ns_per_ms)
        else
            0.0;
        const gpu_ms: ?f64 = if (self.gpu_count > 0)
            @as(f64, @floatFromInt(self.gpu_sum_ns)) /
                (@as(f64, @floatFromInt(self.gpu_count)) * ns_per_ms)
        else
            null;
        const gpu_passes_ms: ?GPUPassTimingsMs = if (self.gpu_pass_count > 0)
            self.gpu_pass_sums_ns.averageMs(self.gpu_pass_count)
        else
            null;
        return .{
            .cpu_ms = cpu_ms,
            .gpu_ms = gpu_ms,
            .gpu_passes_ms = gpu_passes_ms,
        };
    }
};

pub fn ticksToNs(delta_ticks: u64, frequency_hz: u64) u64 {
    assert(frequency_hz > 0);
    const scaled: u128 = @as(u128, delta_ticks) * std.time.ns_per_s;
    return @intCast(@divTrunc(scaled, frequency_hz));
}

pub fn paceMinimizedFrame(
    platform: *fr.Platform,
    io: std.Io,
    frame_start: std.Io.Timestamp,
    duration: std.Io.Duration,
) !bool {
    assert(duration.nanoseconds > 0);
    platform.paceFrame(io, frame_start, duration) catch |err| switch (err) {
        error.Canceled => return false,
        else => return err,
    };
    return true;
}

const ProceduralSurfaceTextures = struct {
    courtyard_wet_orm: fr.TextureLinear,
    courtyard_wet_normal: fr.TextureLinear,
};

fn tileHash(cell_x: u32, cell_y: u32, seed: u32) f32 {
    var state: u32 = cell_x *% 374_761_393 +% cell_y *% 668_265_263 +% seed *% 2_246_822_519;
    state = (state ^ (state >> 13)) *% 1_274_126_177;
    state ^= state >> 16;
    const denominator: f32 = @floatFromInt(@as(u32, 0x0100_0000));
    return @as(f32, @floatFromInt(state & 0x00FF_FFFF)) / denominator;
}

fn tileValueNoise(u: f32, v: f32, period: u32, seed: u32) f32 {
    assert(period > 0);
    const period_f: f32 = @floatFromInt(period);
    const scaled_x = u * period_f;
    const scaled_y = v * period_f;
    const base_x_i: i32 = @intFromFloat(@floor(scaled_x));
    const base_y_i: i32 = @intFromFloat(@floor(scaled_y));
    const frac_x = scaled_x - @floor(scaled_x);
    const frac_y = scaled_y - @floor(scaled_y);
    const smooth_x = frac_x * frac_x * (3.0 - 2.0 * frac_x);
    const smooth_y = frac_y * frac_y * (3.0 - 2.0 * frac_y);

    const period_i: i32 = @intCast(period);
    const x0: u32 = @intCast(@mod(base_x_i, period_i));
    const y0: u32 = @intCast(@mod(base_y_i, period_i));
    const x1: u32 = @intCast(@mod(base_x_i + 1, period_i));
    const y1: u32 = @intCast(@mod(base_y_i + 1, period_i));

    const c00 = tileHash(x0, y0, seed);
    const c10 = tileHash(x1, y0, seed);
    const c01 = tileHash(x0, y1, seed);
    const c11 = tileHash(x1, y1, seed);
    const top = c00 + (c10 - c00) * smooth_x;
    const bottom = c01 + (c11 - c01) * smooth_x;
    return top + (bottom - top) * smooth_y;
}

fn tileFbm(u: f32, v: f32, base_period: u32, seed: u32) f32 {
    assert(base_period > 0);
    const n0 = tileValueNoise(u, v, base_period, seed);
    const n1 = tileValueNoise(u, v, base_period * 2, seed +% 17);
    const n2 = tileValueNoise(u, v, base_period * 4, seed +% 53);
    return n0 * 0.57 + n1 * 0.29 + n2 * 0.14;
}

fn smoothstepFloat(edge0: f32, edge1: f32, x: f32) f32 {
    assert(edge1 > edge0);
    const t = std.math.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn encodeUnorm8(value: f32) u8 {
    assert(std.math.isFinite(value));
    return @intFromFloat(@round(std.math.clamp(value, 0.0, 1.0) * 255.0));
}

fn generateProceduralSurfaceTextures(
    renderer: *VulkanRenderer,
    scratch_arena: *std.heap.ArenaAllocator,
) !ProceduralSurfaceTextures {
    const size: u32 = 256;
    const pixel_count: usize = @as(usize, size) * @as(usize, size);
    const byte_count: usize = pixel_count * 4;
    defer _ = scratch_arena.reset(.retain_capacity);
    const scratch = scratch_arena.allocator();

    const height_field = try scratch.alloc(f32, pixel_count);
    const puddle_mask = try scratch.alloc(f32, pixel_count);
    const rgba_bytes = try scratch.alloc(u8, byte_count);

    const size_f: f32 = @floatFromInt(size);
    const stone_grid: f32 = 6.0;

    for (0..@as(usize, size)) |y_index| {
        const v = (@as(f32, @floatFromInt(y_index)) + 0.5) / size_f;
        const row_f = @floor(v * stone_grid);
        const row_shift: f32 = if ((@as(u32, @intFromFloat(row_f)) & 1) != 0) 0.5 else 0.0;
        for (0..@as(usize, size)) |x_index| {
            const u = (@as(f32, @floatFromInt(x_index)) + 0.5) / size_f;
            const flat_index = y_index * @as(usize, size) + x_index;

            const puddle_noise = tileFbm(u, v, 2, 101);
            const wetness = smoothstepFloat(0.42, 0.58, puddle_noise);
            const damp_rim = smoothstepFloat(0.28, 0.48, puddle_noise);
            puddle_mask[flat_index] = wetness;

            const cell_u = @mod(u * stone_grid + row_shift, 1.0);
            const cell_v = @mod(v * stone_grid, 1.0);
            const dist_edge_u = @min(cell_u, 1.0 - cell_u);
            const dist_edge_v = @min(cell_v, 1.0 - cell_v);
            const bevel_u = smoothstepFloat(0.03, 0.16, dist_edge_u);
            const bevel_v = smoothstepFloat(0.03, 0.16, dist_edge_v);
            const stone_profile = bevel_u * bevel_v;
            const micro_grain = tileFbm(u, v, 8, 211);
            const raw_height = stone_profile * (0.78 + 0.22 * micro_grain);
            height_field[flat_index] = raw_height * (1.0 - wetness);

            const dry_roughness = 0.42 + 0.20 * micro_grain;
            const damp_roughness = dry_roughness - 0.14 * damp_rim;
            const roughness = damp_roughness + (0.06 - damp_roughness) * wetness;
            const dry_ao = 0.60 + 0.40 * stone_profile;
            const ao = dry_ao + (1.0 - dry_ao) * wetness;

            const offset = flat_index * 4;
            rgba_bytes[offset + 0] = encodeUnorm8(ao);
            rgba_bytes[offset + 1] = encodeUnorm8(roughness);
            rgba_bytes[offset + 2] = 0;
            rgba_bytes[offset + 3] = 255;
        }
    }
    const courtyard_wet_orm = try renderer.createTextureLinear(
        size,
        size,
        rgba_bytes,
        "procedural:courtyard_wet_orm",
        .{},
    );
    assert(courtyard_wet_orm != .missing_texture);

    const bump_strength: f32 = 2.4;
    for (0..@as(usize, size)) |y_index| {
        const y_prev: usize = if (y_index == 0) @as(usize, size - 1) else y_index - 1;
        const y_next: usize = if (y_index + 1 == size) 0 else y_index + 1;
        for (0..@as(usize, size)) |x_index| {
            const x_prev: usize = if (x_index == 0) @as(usize, size - 1) else x_index - 1;
            const x_next: usize = if (x_index + 1 == size) 0 else x_index + 1;
            const flat_index = y_index * @as(usize, size) + x_index;

            const h_left = height_field[y_index * @as(usize, size) + x_prev];
            const h_right = height_field[y_index * @as(usize, size) + x_next];
            const h_up = height_field[y_prev * @as(usize, size) + x_index];
            const h_down = height_field[y_next * @as(usize, size) + x_index];

            const flatness = 1.0 - puddle_mask[flat_index];
            const dx = (h_left - h_right) * bump_strength * flatness;
            const dy = (h_down - h_up) * bump_strength * flatness;
            const normal = Vec3.init(dx, dy, 1.0).normalize();

            const offset = flat_index * 4;
            rgba_bytes[offset + 0] = encodeUnorm8(normal.x * 0.5 + 0.5);
            rgba_bytes[offset + 1] = encodeUnorm8(normal.y * 0.5 + 0.5);
            rgba_bytes[offset + 2] = encodeUnorm8(normal.z * 0.5 + 0.5);
            rgba_bytes[offset + 3] = 255;
        }
    }
    const courtyard_wet_normal = try renderer.createTextureLinear(
        size,
        size,
        rgba_bytes,
        "procedural:courtyard_wet_normal",
        .{},
    );
    assert(courtyard_wet_normal != .missing_texture);

    return .{
        .courtyard_wet_orm = courtyard_wet_orm,
        .courtyard_wet_normal = courtyard_wet_normal,
    };
}

/// X of the middle of the garden path. It leaves the courtyard through its south entrance and
/// winds more the farther it gets.
fn gardenPathCenterX(z: f32) f32 {
    const distance_z = @max(z - garden_path_start_z, 0.0);
    return @min(distance_z * 0.22, 3.6) * @sin(distance_z * 0.27) +
        @min(distance_z * 0.05, 2.0) * @sin(distance_z * 0.11);
}

/// Paints where the garden's layers lie: red is the path, green the moss and alpha the wetness.
/// A shipped level would generate its mask from its room tiles when it loads.
fn generateGardenMask(
    renderer: *VulkanRenderer,
    scratch_arena: *std.heap.ArenaAllocator,
) !Renderer.LayerMask {
    const size: u32 = 512; // Texels of 20 cm.
    const size_f: f32 = @floatFromInt(size);
    const half_size_meters = garden_ground_size_meters * 0.5;
    const bounds: Renderer.BoundsXZ = .{
        .min_x = -half_size_meters,
        .min_z = garden_ground_center_z - half_size_meters,
        .max_x = half_size_meters,
        .max_z = garden_ground_center_z + half_size_meters,
    };
    defer _ = scratch_arena.reset(.retain_capacity);
    const rgba_bytes = try scratch_arena.allocator().alloc(
        u8,
        @as(usize, size) * @as(usize, size) * 4,
    );

    for (0..@as(usize, size)) |row| {
        const v = (@as(f32, @floatFromInt(row)) + 0.5) / size_f;
        const z = bounds.min_z + v * garden_ground_size_meters;
        const path_center_x = gardenPathCenterX(z);
        const path_slope = (gardenPathCenterX(z + 0.1) - gardenPathCenterX(z - 0.1)) / 0.2;
        const path_scale = 1.0 / @sqrt(1.0 + path_slope * path_slope);
        for (0..@as(usize, size)) |column| {
            const u = (@as(f32, @floatFromInt(column)) + 0.5) / size_f;
            const x = bounds.min_x + u * garden_ground_size_meters;

            // Noise in patches of 0.6 m, 1.4 m and 4 m, to fray every outline.
            const fine_noise = tileFbm(u, v, 160, 293);
            const small_noise = tileFbm(u, v, 70, 301);
            const medium_noise = tileFbm(u, v, 25, 307);

            const path_distance = @abs(x - path_center_x) * path_scale +
                (small_noise - 0.5) * 1.1;
            const path = if (z < garden_path_start_z)
                0.0
            else
                1.0 - smoothstepFloat(0.9, 1.9, path_distance);

            const camp_x = x - camp_center.x;
            const camp_z = z - camp_center.z;
            const camp_distance = @sqrt(camp_x * camp_x + camp_z * camp_z) +
                (small_noise - 0.5) * 1.6;
            const camp = 1.0 - smoothstepFloat(1.9, 3.3, camp_distance);

            // Mostly half a meter long, and rarely two. The finer noise breaks up what would
            // otherwise join into ponds.
            const large_puddle =
                smoothstepFloat(0.78, 0.83, small_noise + 0.7 * (fine_noise - 0.5));
            const small_puddle = smoothstepFloat(0.72, 0.77, fine_noise) *
                smoothstepFloat(0.45, 0.53, medium_noise);
            const open_ground = (1.0 - camp) * (1.0 - path);
            const puddle = @max(small_puddle, large_puddle) * open_ground;

            // Worn stones keep a little moss in their gaps, and standing water drowns it.
            const moss_open = 0.52 + 1.1 * (fine_noise - 0.5) + 0.9 * (medium_noise - 0.5);
            const moss_path = 0.26 + 0.5 * (small_noise - 0.5);
            const moss = (moss_open + (moss_path - moss_open) * path) *
                (1.0 - camp) * (1.0 - 0.6 * puddle);

            const damp = 0.40 + 0.20 * (medium_noise - 0.5);
            const wetness_open = (damp + (1.0 - damp) * puddle) * (1.0 - 0.65 * camp);
            // The path is damp, and only here and there a pool stands between its stones.
            const pool = smoothstepFloat(0.60, 0.68, small_noise);
            const wetness_path = 0.50 + 0.34 * pool;
            const wetness = std.math.lerp(wetness_open, wetness_path, path);

            const offset = (row * @as(usize, size) + column) * 4;
            rgba_bytes[offset + 0] = encodeUnorm8(path * 0.92);
            rgba_bytes[offset + 1] = encodeUnorm8(moss);
            rgba_bytes[offset + 2] = 0;
            rgba_bytes[offset + 3] = encodeUnorm8(wetness);
        }
    }
    const texture = try renderer.createTextureLinear(
        size,
        size,
        rgba_bytes,
        "procedural:garden_mask",
        .{ .generate_mipmaps = false },
    );
    assert(texture != .missing_texture);
    return .{ .texture = texture, .bounds = bounds };
}

fn makeQuadFace(
    corners: [4][3]f32,
    normal: [3]f32,
    uv_u: f32,
    uv_v: f32,
) [4]Vertex3D {
    const edge = Vec3.init(
        corners[1][0] - corners[0][0],
        corners[1][1] - corners[0][1],
        corners[1][2] - corners[0][2],
    ).normalize();
    const tangent = [4]f32{ edge.x, edge.y, edge.z, 1.0 };
    return .{
        .{ .position = corners[0], .normal = normal, .uv = .{ 0.0, uv_v }, .tangent = tangent },
        .{ .position = corners[1], .normal = normal, .uv = .{ uv_u, uv_v }, .tangent = tangent },
        .{ .position = corners[2], .normal = normal, .uv = .{ uv_u, 0.0 }, .tangent = tangent },
        .{ .position = corners[3], .normal = normal, .uv = .{ 0.0, 0.0 }, .tangent = tangent },
    };
}

pub fn makeUnitBoxVertices(
    top_uv_u: f32,
    top_uv_v: f32,
    side_uv_u: f32,
    side_uv_v: f32,
) [24]Vertex3D {
    assert(std.math.isFinite(top_uv_u));
    assert(top_uv_u > 0.0);
    assert(std.math.isFinite(top_uv_v));
    assert(top_uv_v > 0.0);
    assert(std.math.isFinite(side_uv_u));
    assert(side_uv_u > 0.0);
    assert(std.math.isFinite(side_uv_v));
    assert(side_uv_v > 0.0);

    const faces = [6][4]Vertex3D{
        makeQuadFace(
            .{ .{ -0.5, -0.5, 0.5 }, .{ 0.5, -0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ -0.5, 0.5, 0.5 } },
            .{ 0.0, 0.0, 1.0 },
            side_uv_u,
            side_uv_v,
        ),
        makeQuadFace(
            .{
                .{ 0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, 0.5, -0.5 },
                .{ 0.5, 0.5, -0.5 },
            },
            .{ 0.0, 0.0, -1.0 },
            side_uv_u,
            side_uv_v,
        ),
        makeQuadFace(
            .{ .{ 0.5, -0.5, 0.5 }, .{ 0.5, -0.5, -0.5 }, .{ 0.5, 0.5, -0.5 }, .{ 0.5, 0.5, 0.5 } },
            .{ 1.0, 0.0, 0.0 },
            side_uv_u,
            side_uv_v,
        ),
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, 0.5 },
                .{ -0.5, 0.5, 0.5 },
                .{ -0.5, 0.5, -0.5 },
            },
            .{ -1.0, 0.0, 0.0 },
            side_uv_u,
            side_uv_v,
        ),
        makeQuadFace(
            .{ .{ -0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, -0.5 }, .{ -0.5, 0.5, -0.5 } },
            .{ 0.0, 1.0, 0.0 },
            top_uv_u,
            top_uv_v,
        ),
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, 0.5 },
                .{ -0.5, -0.5, 0.5 },
            },
            .{ 0.0, -1.0, 0.0 },
            top_uv_u,
            top_uv_v,
        ),
    };
    var vertices: [24]Vertex3D = undefined;
    for (faces, 0..) |face, face_index| {
        vertices[face_index * 4 ..][0..4].* = face;
    }
    return vertices;
}

pub fn makeWorldScaledBoxVertices(
    size_x: f32,
    size_y: f32,
    size_z: f32,
    meters_per_tile: f32,
) [24]Vertex3D {
    assert(std.math.isFinite(size_x));
    assert(size_x > 0.0);
    assert(std.math.isFinite(size_y));
    assert(size_y > 0.0);
    assert(std.math.isFinite(size_z));
    assert(size_z > 0.0);
    assert(std.math.isFinite(meters_per_tile));
    assert(meters_per_tile > 0.0);

    const uv_x = size_x / meters_per_tile;
    const uv_y = size_y / meters_per_tile;
    const uv_z = size_z / meters_per_tile;

    const faces = [6][4]Vertex3D{
        makeQuadFace(
            .{ .{ -0.5, -0.5, 0.5 }, .{ 0.5, -0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ -0.5, 0.5, 0.5 } },
            .{ 0.0, 0.0, 1.0 },
            uv_x,
            uv_y,
        ),
        makeQuadFace(
            .{
                .{ 0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, 0.5, -0.5 },
                .{ 0.5, 0.5, -0.5 },
            },
            .{ 0.0, 0.0, -1.0 },
            uv_x,
            uv_y,
        ),
        makeQuadFace(
            .{ .{ 0.5, -0.5, 0.5 }, .{ 0.5, -0.5, -0.5 }, .{ 0.5, 0.5, -0.5 }, .{ 0.5, 0.5, 0.5 } },
            .{ 1.0, 0.0, 0.0 },
            uv_z,
            uv_y,
        ),
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ -0.5, -0.5, 0.5 },
                .{ -0.5, 0.5, 0.5 },
                .{ -0.5, 0.5, -0.5 },
            },
            .{ -1.0, 0.0, 0.0 },
            uv_z,
            uv_y,
        ),
        makeQuadFace(
            .{ .{ -0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, -0.5 }, .{ -0.5, 0.5, -0.5 } },
            .{ 0.0, 1.0, 0.0 },
            uv_x,
            uv_z,
        ),
        makeQuadFace(
            .{
                .{ -0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, -0.5 },
                .{ 0.5, -0.5, 0.5 },
                .{ -0.5, -0.5, 0.5 },
            },
            .{ 0.0, -1.0, 0.0 },
            uv_x,
            uv_z,
        ),
    };

    var vertices: [24]Vertex3D = undefined;
    for (faces, 0..) |face, face_index| {
        const base = face_index * 4;
        vertices[base..][0..4].* = face;
    }
    return vertices;
}

pub const unit_cube_vertices = makeUnitBoxVertices(1.0, 1.0, 1.0, 1.0);
const courtyard_floor_vertices = makeUnitBoxVertices(7.0, 6.0, 7.0, 0.2);
const wing_floor_vertices = makeWorldScaledBoxVertices(10.0, 0.4, 12.0, marble_meters_per_tile);
const shrine_floor_vertices = makeWorldScaledBoxVertices(14.0, 0.4, 9.0, marble_meters_per_tile);
const garden_ground_vertices = makeWorldScaledBoxVertices(
    garden_ground_size_meters,
    0.4,
    garden_ground_size_meters,
    mud_meters_per_tile,
);

pub const unit_cube_indices = [_]u32{
    0,  1,  2,  0,  2,  3,
    4,  5,  6,  4,  6,  7,
    8,  9,  10, 8,  10, 11,
    12, 13, 14, 12, 14, 15,
    16, 17, 18, 16, 18, 19,
    20, 21, 22, 20, 22, 23,
};
