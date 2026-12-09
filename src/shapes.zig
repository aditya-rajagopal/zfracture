pub const AABB = struct {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,

    pub const empty: AABB = .{ .min_x = 0, .min_y = 0, .max_x = 0, .max_y = 0 };
};

pub const Circle = struct {
    centre_x: f32,
    centre_y: f32,
    radius: f32,
};

pub const Segment = struct {
    start_x: f32,
    start_y: f32,
    end_x: f32,
    end_y: f32,
};

pub const Capsule = struct {
    segment: Segment,
    radius: f32,
};

/// Oriented bounding box. Positive angles rotate clockwise in Y-down coordinates,
/// matching `Renderer.RectConfig`.
pub const OBB = struct {
    centre_x: f32,
    centre_y: f32,
    half_width: f32,
    half_height: f32,
    angle_radians: f32,
};

/// Circular or annular wedge spanning
/// `[mid_angle_radians - half_angle_radians, mid_angle_radians + half_angle_radians]`.
/// `inner_radius == 0` gives a filled cone; `half_angle_radians == pi` gives a full ring.
pub const AnnularSector = struct {
    centre_x: f32,
    centre_y: f32,
    inner_radius: f32,
    outer_radius: f32,
    mid_angle_radians: f32,
    half_angle_radians: f32,
};
