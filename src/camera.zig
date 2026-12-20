const std = @import("std");
const assert = std.debug.assert;

const math = @import("math.zig");
const Renderer = @import("renderer.zig");
const Vec3 = math.Vec3;
const Quaternion = math.Quaternion;
const Transform = math.Transform;
const Mat4 = math.Mat4;
const AABB3 = math.AABB3;

const module = @This();

pub const Ray3 = math.Ray3;
pub const Frustum = math.Frustum;
pub const FrustumPlane = math.FrustumPlane;

/// Projected screen-space location in `viewport` pixel coordinates plus Vulkan NDC depth `[0, 1]`.
pub const ScreenPoint = struct {
    x: f32,
    y: f32,
    depth: f32,
};

const clip_w_epsilon: f32 = 1e-6;
const clip_w_epsilon_f64: f64 = 1e-6;
const ray_direction_length_sq_min_f64: f64 = 1e-12;

/// Right-handed perspective camera with rigid world pose (`position` + unit `rotation`,
/// looking down local `-Z`).
pub const PerspectiveCamera = struct {
    position: Vec3 = Vec3.zero,
    rotation: Quaternion = Quaternion.identity,
    field_of_view_y_radians: f32 = std.math.degreesToRadians(55.0),
    clip_near: f32 = 0.1,
    clip_far: f32 = 100.0,

    pub const Projection = struct {
        field_of_view_y_radians: f32 = std.math.degreesToRadians(55.0),
        clip_near: f32 = 0.1,
        clip_far: f32 = 100.0,
    };

    pub fn lookAt(
        eye: Vec3,
        target: Vec3,
        world_up: Vec3,
        projection: Projection,
    ) PerspectiveCamera {
        assertValidProjection(projection);
        assert(std.math.isFinite(eye.x));
        assert(std.math.isFinite(eye.y));
        assert(std.math.isFinite(eye.z));
        return .{
            .position = eye,
            .rotation = Quaternion.lookAt(eye, target, world_up),
            .field_of_view_y_radians = projection.field_of_view_y_radians,
            .clip_near = projection.clip_near,
            .clip_far = projection.clip_far,
        };
    }

    /// Drops `transform.scale` so non-uniform parent scale never skews the camera view matrix.
    pub fn fromTransform(transform: Transform, projection: Projection) PerspectiveCamera {
        assertValidProjection(projection);
        assert(std.math.isFinite(transform.position.x));
        assert(std.math.isFinite(transform.position.y));
        assert(std.math.isFinite(transform.position.z));
        return .{
            .position = transform.position,
            .rotation = transform.rotation.normalize(),
            .field_of_view_y_radians = projection.field_of_view_y_radians,
            .clip_near = projection.clip_near,
            .clip_far = projection.clip_far,
        };
    }

    pub fn rightAxis(self: PerspectiveCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_x);
    }

    pub fn upAxis(self: PerspectiveCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_y);
    }

    pub fn forwardAxis(self: PerspectiveCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_z).negate();
    }

    pub fn viewMatrix(self: PerspectiveCamera) Mat4 {
        return rigidViewMatrix(self.position, self.rotation);
    }

    pub fn projectionMatrix(self: PerspectiveCamera, aspect_ratio: f32) Mat4 {
        assert(std.math.isFinite(aspect_ratio));
        assert(aspect_ratio > 0.0);
        return Mat4.perspectiveVulkan(
            self.field_of_view_y_radians,
            aspect_ratio,
            self.clip_near,
            self.clip_far,
        );
    }

    pub fn viewProjectionMatrix(self: PerspectiveCamera, aspect_ratio: f32) Mat4 {
        return self.projectionMatrix(aspect_ratio).mul(self.viewMatrix());
    }

    pub fn view3D(self: PerspectiveCamera, aspect_ratio: f32) Renderer.View3D {
        const view_matrix = self.viewMatrix();
        const projection_matrix = self.projectionMatrix(aspect_ratio);
        return .{
            .view_matrix = view_matrix,
            .projection_matrix = projection_matrix,
            .view_projection = projection_matrix.mul(view_matrix),
            .camera_position = self.position,
            .projection = .perspective,
            .clip_near = self.clip_near,
            .clip_far = self.clip_far,
        };
    }

    pub fn rayFromScreen(
        self: PerspectiveCamera,
        viewport: Renderer.Rect,
        screen_x: f32,
        screen_y: f32,
    ) ?Ray3 {
        const aspect_ratio = aspectRatioFromViewport(viewport);
        return module.rayFromScreen(self.view3D(aspect_ratio), viewport, screen_x, screen_y);
    }

    pub fn worldToScreen(
        self: PerspectiveCamera,
        viewport: Renderer.Rect,
        world_position: Vec3,
    ) ?ScreenPoint {
        const aspect_ratio = aspectRatioFromViewport(viewport);
        return module.worldToScreen(self.view3D(aspect_ratio), viewport, world_position);
    }

    pub fn frustum(self: PerspectiveCamera, aspect_ratio: f32) Frustum {
        return module.frustumFromView(self.view3D(aspect_ratio), true);
    }

    fn assertValidProjection(projection: Projection) void {
        assert(projection.field_of_view_y_radians > 0.0);
        assert(projection.field_of_view_y_radians < std.math.pi);
        assert(std.math.isFinite(projection.clip_near));
        assert(std.math.isFinite(projection.clip_far));
        assert(projection.clip_near > 0.0);
        assert(projection.clip_far > projection.clip_near);
    }
};

/// Right-handed orthographic camera with rigid world pose (`position` + unit `rotation`,
/// looking down local `-Z`). Supports asymmetric bounds and signed `clip_near` for shadow maps.
pub const OrthographicCamera = struct {
    position: Vec3 = Vec3.zero,
    rotation: Quaternion = Quaternion.identity,
    left: f32 = -1.0,
    right: f32 = 1.0,
    bottom: f32 = -1.0,
    top: f32 = 1.0,
    clip_near: f32 = 0.1,
    clip_far: f32 = 100.0,

    pub const Projection = struct {
        left: f32 = -1.0,
        right: f32 = 1.0,
        bottom: f32 = -1.0,
        top: f32 = 1.0,
        clip_near: f32 = 0.1,
        clip_far: f32 = 100.0,

        pub fn symmetric(
            half_width: f32,
            half_height: f32,
            clip_near: f32,
            clip_far: f32,
        ) Projection {
            assert(std.math.isFinite(half_width));
            assert(std.math.isFinite(half_height));
            assert(half_width > 0.0);
            assert(half_height > 0.0);
            assert(std.math.isFinite(clip_near));
            assert(std.math.isFinite(clip_far));
            assert(clip_far > clip_near);
            return .{
                .left = -half_width,
                .right = half_width,
                .bottom = -half_height,
                .top = half_height,
                .clip_near = clip_near,
                .clip_far = clip_far,
            };
        }
    };

    pub fn lookAt(
        eye: Vec3,
        target: Vec3,
        world_up: Vec3,
        projection: Projection,
    ) OrthographicCamera {
        assertValidProjection(projection);
        assert(std.math.isFinite(eye.x));
        assert(std.math.isFinite(eye.y));
        assert(std.math.isFinite(eye.z));
        return .{
            .position = eye,
            .rotation = Quaternion.lookAt(eye, target, world_up),
            .left = projection.left,
            .right = projection.right,
            .bottom = projection.bottom,
            .top = projection.top,
            .clip_near = projection.clip_near,
            .clip_far = projection.clip_far,
        };
    }

    pub fn fromTransform(transform: Transform, projection: Projection) OrthographicCamera {
        assertValidProjection(projection);
        assert(std.math.isFinite(transform.position.x));
        assert(std.math.isFinite(transform.position.y));
        assert(std.math.isFinite(transform.position.z));
        return .{
            .position = transform.position,
            .rotation = transform.rotation.normalize(),
            .left = projection.left,
            .right = projection.right,
            .bottom = projection.bottom,
            .top = projection.top,
            .clip_near = projection.clip_near,
            .clip_far = projection.clip_far,
        };
    }

    pub fn rightAxis(self: OrthographicCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_x);
    }

    pub fn upAxis(self: OrthographicCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_y);
    }

    pub fn forwardAxis(self: OrthographicCamera) Vec3 {
        return self.rotation.rotateVector(Vec3.unit_z).negate();
    }

    pub fn viewMatrix(self: OrthographicCamera) Mat4 {
        return rigidViewMatrix(self.position, self.rotation);
    }

    pub fn projectionMatrix(self: OrthographicCamera) Mat4 {
        return Mat4.orthographicVulkan(
            self.left,
            self.right,
            self.bottom,
            self.top,
            self.clip_near,
            self.clip_far,
        );
    }

    pub fn viewProjectionMatrix(self: OrthographicCamera) Mat4 {
        return self.projectionMatrix().mul(self.viewMatrix());
    }

    pub fn view3D(self: OrthographicCamera) Renderer.View3D {
        const view_matrix = self.viewMatrix();
        const projection_matrix = self.projectionMatrix();
        return .{
            .view_matrix = view_matrix,
            .projection_matrix = projection_matrix,
            .view_projection = projection_matrix.mul(view_matrix),
            .camera_position = self.position,
            .projection = .orthographic,
            .clip_near = self.clip_near,
            .clip_far = self.clip_far,
        };
    }

    pub fn rayFromScreen(
        self: OrthographicCamera,
        viewport: Renderer.Rect,
        screen_x: f32,
        screen_y: f32,
    ) ?Ray3 {
        return module.rayFromScreen(self.view3D(), viewport, screen_x, screen_y);
    }

    pub fn worldToScreen(
        self: OrthographicCamera,
        viewport: Renderer.Rect,
        world_position: Vec3,
    ) ?ScreenPoint {
        return module.worldToScreen(self.view3D(), viewport, world_position);
    }

    pub fn frustum(self: OrthographicCamera) Frustum {
        return module.frustumFromView(self.view3D(), true);
    }

    fn assertValidProjection(projection: Projection) void {
        assert(std.math.isFinite(projection.left));
        assert(std.math.isFinite(projection.right));
        assert(std.math.isFinite(projection.bottom));
        assert(std.math.isFinite(projection.top));
        assert(std.math.isFinite(projection.clip_near));
        assert(std.math.isFinite(projection.clip_far));
        assert(projection.right > projection.left);
        assert(projection.top > projection.bottom);
        assert(projection.clip_far > projection.clip_near);
    }
};

/// Unprojects a continuous screen position inside `viewport` into a world-space ray originating
/// on the near plane (`ndc_z = 0.0`) and aimed through `ndc_z = 0.5`.
/// Integer cursor positions (`event.MousePosition`, `i16`) address pixel top-left corners, so
/// callers aiming at pixel centers should pass `@as(f32, @floatFromInt(pos.x)) + 0.5` and
/// `@as(f32, @floatFromInt(pos.y)) + 0.5`.
/// Keeps the inverse transform and near/far difference in `f64` so small `clip_near` values do
/// not lose angular precision to `f32` cancellation before casting back to `Ray3`.
/// Uses half-open bounds `[viewport.x, viewport.right()) x [viewport.y, viewport.bottom())` to
/// match `Renderer.Rect.contains`; returns `null` outside `viewport`, or for singular/degenerate
/// transforms.
pub fn rayFromScreen(
    view: Renderer.View3D,
    viewport: Renderer.Rect,
    screen_x: f32,
    screen_y: f32,
) ?Ray3 {
    assert(viewport.width > 0);
    assert(viewport.height > 0);
    assert(std.math.isFinite(screen_x));
    assert(std.math.isFinite(screen_y));

    const viewport_left: f64 = @floatFromInt(viewport.x);
    const viewport_top: f64 = @floatFromInt(viewport.y);
    const viewport_right: f64 = @floatFromInt(viewport.right());
    const viewport_bottom: f64 = @floatFromInt(viewport.bottom());
    const viewport_width: f64 = @floatFromInt(viewport.width);
    const viewport_height: f64 = @floatFromInt(viewport.height);

    const cursor_x: f64 = screen_x;
    const cursor_y: f64 = screen_y;
    if (cursor_x < viewport_left or cursor_x >= viewport_right) return null;
    if (cursor_y < viewport_top or cursor_y >= viewport_bottom) return null;

    // Vulkan NDC spans `[-1, 1]` with Y downward to match `perspectiveVulkan`/`orthographicVulkan`.
    const ndc_x = ((cursor_x - viewport_left) / viewport_width) * 2.0 - 1.0;
    const ndc_y = ((cursor_y - viewport_top) / viewport_height) * 2.0 - 1.0;
    assert(ndc_x >= -1.0);
    assert(ndc_x <= 1.0);
    assert(ndc_y >= -1.0);
    assert(ndc_y <= 1.0);

    const inverse_columns = view.view_projection.inverseColumnsF64() orelse return null;
    const near_world = unprojectClipPointF64(inverse_columns, ndc_x, ndc_y, 0.0) orelse
        return null;
    const far_world = unprojectClipPointF64(inverse_columns, ndc_x, ndc_y, 0.5) orelse
        return null;

    const delta_x = far_world[0] - near_world[0];
    const delta_y = far_world[1] - near_world[1];
    const delta_z = far_world[2] - near_world[2];
    const direction_length_sq = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
    if (!std.math.isFinite(direction_length_sq) or
        direction_length_sq <= ray_direction_length_sq_min_f64)
    {
        return null;
    }

    const inverse_length = 1.0 / @sqrt(direction_length_sq);
    return Ray3.init(
        Vec3.init(
            @floatCast(near_world[0]),
            @floatCast(near_world[1]),
            @floatCast(near_world[2]),
        ),
        Vec3.init(
            @floatCast(delta_x * inverse_length),
            @floatCast(delta_y * inverse_length),
            @floatCast(delta_z * inverse_length),
        ),
    );
}

/// Projects a world-space point into `viewport` pixel coordinates and Vulkan NDC depth `[0, 1]`.
/// Returns `null` when the point lies behind the camera (`clip[3] <= 1e-6`), closer than
/// `clip_near` (`ndc_z < 0.0`), or beyond `clip_far` (`ndc_z > 1.0`).
pub fn worldToScreen(
    view: Renderer.View3D,
    viewport: Renderer.Rect,
    world_position: Vec3,
) ?ScreenPoint {
    assert(viewport.width > 0);
    assert(viewport.height > 0);
    assert(std.math.isFinite(world_position.x));
    assert(std.math.isFinite(world_position.y));
    assert(std.math.isFinite(world_position.z));

    const clip = view.view_projection.mulVec4(.{
        world_position.x,
        world_position.y,
        world_position.z,
        1.0,
    });
    if (!std.math.isFinite(clip[3]) or clip[3] <= clip_w_epsilon) return null;

    const inverse_w = 1.0 / clip[3];
    const ndc_x = clip[0] * inverse_w;
    const ndc_y = clip[1] * inverse_w;
    const ndc_z = clip[2] * inverse_w;
    if (!(ndc_z >= 0.0 and ndc_z <= 1.0)) return null;

    const viewport_left: f32 = @floatFromInt(viewport.x);
    const viewport_top: f32 = @floatFromInt(viewport.y);
    const viewport_width: f32 = @floatFromInt(viewport.width);
    const viewport_height: f32 = @floatFromInt(viewport.height);
    return .{
        .x = viewport_left + (ndc_x + 1.0) * 0.5 * viewport_width,
        .y = viewport_top + (ndc_y + 1.0) * 0.5 * viewport_height,
        .depth = ndc_z,
    };
}

/// Extracts a Vulkan `[0, 1]` clip-space frustum from an immutable `View3D` snapshot.
pub fn frustumFromView(view: Renderer.View3D, include_near_plane: bool) Frustum {
    assert(view.clip_far > view.clip_near);
    return Frustum.fromViewProjection(view.view_projection, include_near_plane);
}

fn aspectRatioFromViewport(viewport: Renderer.Rect) f32 {
    assert(viewport.width > 0);
    assert(viewport.height > 0);
    const width: f32 = @floatFromInt(viewport.width);
    const height: f32 = @floatFromInt(viewport.height);
    const aspect_ratio = width / height;
    assert(aspect_ratio > 0.0);
    return aspect_ratio;
}

fn unprojectClipPointF64(
    inverse_columns: [4][4]f64,
    ndc_x: f64,
    ndc_y: f64,
    ndc_z: f64,
) ?[3]f64 {
    assert(ndc_x >= -1.0);
    assert(ndc_x <= 1.0);
    assert(ndc_y >= -1.0);
    assert(ndc_y <= 1.0);
    assert(ndc_z >= 0.0);
    assert(ndc_z <= 1.0);

    const clip_x =
        inverse_columns[0][0] * ndc_x +
        inverse_columns[1][0] * ndc_y +
        inverse_columns[2][0] * ndc_z +
        inverse_columns[3][0];
    const clip_y =
        inverse_columns[0][1] * ndc_x +
        inverse_columns[1][1] * ndc_y +
        inverse_columns[2][1] * ndc_z +
        inverse_columns[3][1];
    const clip_z =
        inverse_columns[0][2] * ndc_x +
        inverse_columns[1][2] * ndc_y +
        inverse_columns[2][2] * ndc_z +
        inverse_columns[3][2];
    const clip_w =
        inverse_columns[0][3] * ndc_x +
        inverse_columns[1][3] * ndc_y +
        inverse_columns[2][3] * ndc_z +
        inverse_columns[3][3];
    if (!std.math.isFinite(clip_w) or clip_w <= clip_w_epsilon_f64) return null;

    const inverse_w = 1.0 / clip_w;
    return .{
        clip_x * inverse_w,
        clip_y * inverse_w,
        clip_z * inverse_w,
    };
}

/// Computes `R^T * T^-1` directly from a rigid `(position, unit_rotation)` pose without
/// branches, cross products, or square roots.
fn rigidViewMatrix(position: Vec3, rotation: Quaternion) Mat4 {
    const length_sq =
        rotation.x * rotation.x +
        rotation.y * rotation.y +
        rotation.z * rotation.z +
        rotation.w * rotation.w;
    assert(@abs(length_sq - 1.0) < 1e-3);
    assert(std.math.isFinite(position.x));
    assert(std.math.isFinite(position.y));
    assert(std.math.isFinite(position.z));

    const xx = rotation.x * rotation.x;
    const yy = rotation.y * rotation.y;
    const zz = rotation.z * rotation.z;
    const xy = rotation.x * rotation.y;
    const xz = rotation.x * rotation.z;
    const yz = rotation.y * rotation.z;
    const wx = rotation.w * rotation.x;
    const wy = rotation.w * rotation.y;
    const wz = rotation.w * rotation.z;

    const right = Vec3{
        .x = 1.0 - 2.0 * (yy + zz),
        .y = 2.0 * (xy + wz),
        .z = 2.0 * (xz - wy),
    };
    const up = Vec3{
        .x = 2.0 * (xy - wz),
        .y = 1.0 - 2.0 * (xx + zz),
        .z = 2.0 * (yz + wx),
    };
    const back = Vec3{
        .x = 2.0 * (xz + wy),
        .y = 2.0 * (yz - wx),
        .z = 1.0 - 2.0 * (xx + yy),
    };

    return .{
        .columns = .{
            .{ right.x, up.x, back.x, 0.0 },
            .{ right.y, up.y, back.y, 0.0 },
            .{ right.z, up.z, back.z, 0.0 },
            .{ -right.dot(position), -up.dot(position), -back.dot(position), 1.0 },
        },
    };
}

test "PerspectiveCamera.lookAt matches Mat4.lookAt across general poses" {
    const eye = Vec3.init(3.5, 2.2, 5.1);
    const target = Vec3.init(-1.0, 0.4, -0.8);
    const camera = PerspectiveCamera.lookAt(eye, target, Vec3.unit_y, .{});

    const expected = Mat4.lookAt(eye, target, Vec3.unit_y);
    const actual = camera.viewMatrix();
    for (0..4) |column| {
        for (0..4) |row| {
            try std.testing.expectApproxEqAbs(
                expected.columns[column][row],
                actual.columns[column][row],
                1e-5,
            );
        }
    }

    const forward = camera.forwardAxis();
    const expected_forward = target.sub(eye).normalize();
    try std.testing.expectApproxEqAbs(expected_forward.x, forward.x, 1e-5);
    try std.testing.expectApproxEqAbs(expected_forward.y, forward.y, 1e-5);
    try std.testing.expectApproxEqAbs(expected_forward.z, forward.z, 1e-5);
}

test "PerspectiveCamera supports looking straight down -Y without gimbal lock" {
    // Rotating -90 deg around X turns local -Z (forward) into world -Y and local +Y into -Z.
    const camera: PerspectiveCamera = .{
        .position = Vec3.init(0.0, 10.0, 0.0),
        .rotation = Quaternion.rotateX(-std.math.pi * 0.5),
    };
    const forward = camera.forwardAxis();
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), forward.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), forward.y, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), forward.z, 1e-5);

    const origin_view = camera.viewMatrix().mulVec4(.{ 0.0, 0.0, 0.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), origin_view[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), origin_view[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -10.0), origin_view[2], 1e-5);
}

test "OrthographicCamera.viewProjectionMatrix projects world target to NDC center" {
    const eye = Vec3.init(0.0, 10.0, 10.0);
    const target = Vec3.init(0.0, 0.0, 0.0);
    const camera = OrthographicCamera.lookAt(
        eye,
        target,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(8.0, 8.0, 1.0, 30.0),
    );
    const projected = camera.viewProjectionMatrix().mulVec4(.{ 0.0, 0.0, 0.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), projected[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), projected[1], 1e-5);
    try std.testing.expect(projected[2] > 0.0 and projected[2] < 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), projected[3], 1e-5);
}

test "PerspectiveCamera.fromTransform ignores non-uniform scale" {
    const transform = Transform.init(
        Vec3.init(1.0, 2.0, 3.0),
        Quaternion.rotateY(0.75),
        Vec3.init(5.0, 0.25, 2.0),
    );
    const camera = PerspectiveCamera.fromTransform(transform, .{});
    const right = camera.rightAxis();
    const up = camera.upAxis();
    const forward = camera.forwardAxis();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), right.length(), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), up.length(), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), forward.length(), 1e-5);
}

test "PerspectiveCamera and OrthographicCamera populate View3D projection metadata" {
    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 5.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        .{ .clip_near = 0.5, .clip_far = 80.0 },
    );
    const perspective_view = perspective.view3D(16.0 / 9.0);
    try std.testing.expectEqual(Renderer.ProjectionKind.perspective, perspective_view.projection);
    try std.testing.expectEqual(@as(f32, 0.5), perspective_view.clip_near);
    try std.testing.expectEqual(@as(f32, 80.0), perspective_view.clip_far);
    const expected_perspective_vp = perspective_view.projection_matrix.mul(
        perspective_view.view_matrix,
    );
    for (0..4) |column| {
        for (0..4) |row| {
            try std.testing.expectApproxEqAbs(
                expected_perspective_vp.columns[column][row],
                perspective_view.view_projection.columns[column][row],
                1e-5,
            );
        }
    }

    const ortho = OrthographicCamera.lookAt(
        Vec3.init(0.0, 10.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(8.0, 8.0, -10.0, 40.0),
    );
    const ortho_view = ortho.view3D();
    try std.testing.expectEqual(Renderer.ProjectionKind.orthographic, ortho_view.projection);
    try std.testing.expectEqual(@as(f32, -10.0), ortho_view.clip_near);
    try std.testing.expectEqual(@as(f32, 40.0), ortho_view.clip_far);
    const expected_ortho_vp = ortho_view.projection_matrix.mul(ortho_view.view_matrix);
    for (0..4) |column| {
        for (0..4) |row| {
            try std.testing.expectApproxEqAbs(
                expected_ortho_vp.columns[column][row],
                ortho_view.view_projection.columns[column][row],
                1e-5,
            );
        }
    }
}

/// Verifies screen -> ground-plane ray -> screen -> ground-plane round-trips at the viewport
/// center and all 4 corner pixel centers within `< 1e-3` pixels and `< 1e-4` meters.
fn expectGroundPlaneRoundTrip(view: Renderer.View3D, viewport: Renderer.Rect) !void {
    const left: f32 = @floatFromInt(viewport.x);
    const top: f32 = @floatFromInt(viewport.y);
    const right: f32 = @floatFromInt(viewport.right());
    const bottom: f32 = @floatFromInt(viewport.bottom());
    const samples = [_][2]f32{
        .{ viewport.centerX(), viewport.centerY() },
        .{ left + 0.5, top + 0.5 },
        .{ right - 0.5, top + 0.5 },
        .{ left + 0.5, bottom - 0.5 },
        .{ right - 0.5, bottom - 0.5 },
    };

    for (samples) |sample| {
        const screen_x = sample[0];
        const screen_y = sample[1];
        const ray = rayFromScreen(view, viewport, screen_x, screen_y).?;
        const ground_hit = ray.intersectPlaneY(0.0).?;
        try std.testing.expectEqual(@as(f32, 0.0), ground_hit.y);

        const projected = worldToScreen(view, viewport, ground_hit).?;
        try std.testing.expectApproxEqAbs(screen_x, projected.x, 1e-3);
        try std.testing.expectApproxEqAbs(screen_y, projected.y, 1e-3);
        try std.testing.expect(projected.depth >= 0.0 and projected.depth <= 1.0);

        const ray_again = rayFromScreen(view, viewport, projected.x, projected.y).?;
        const hit_again = ray_again.intersectPlaneY(0.0).?;
        try std.testing.expect(hit_again.sub(ground_hit).length() < 1e-4);
    }
}

test "PerspectiveCamera rayFromScreen and worldToScreen round-trip across viewports and Retina" {
    // Angled ARPG camera looking down at the ground plane across normal, resized, offset
    // sub-viewport, and 2x Retina backing-pixel dimensions.
    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 14.0, 14.0),
        Vec3.zero,
        Vec3.unit_y,
        .{
            .field_of_view_y_radians = std.math.degreesToRadians(50.0),
            .clip_near = 0.5,
            .clip_far = 80.0,
        },
    );
    const viewports = [_]Renderer.Rect{
        .{ .x = 0, .y = 0, .width = 1280, .height = 720 },
        .{ .x = 0, .y = 0, .width = 1920, .height = 1080 },
        .{ .x = 400, .y = 0, .width = 1120, .height = 1080 },
        .{ .x = 0, .y = 0, .width = 2560, .height = 1440 },
        .{ .x = 800, .y = 0, .width = 2240, .height = 2160 },
    };

    for (viewports) |viewport| {
        const aspect_ratio = aspectRatioFromViewport(viewport);
        const view = perspective.view3D(aspect_ratio);
        try expectGroundPlaneRoundTrip(view, viewport);

        // Verify world -> screen -> ray -> ground round-trip via `PerspectiveCamera` methods.
        const world_targets = [_]Vec3{
            Vec3.zero,
            Vec3.init(4.5, 0.0, -3.25),
            Vec3.init(-5.0, 0.0, 2.75),
        };
        for (world_targets) |world_target| {
            const screen_point = perspective.worldToScreen(viewport, world_target).?;
            const ray = perspective.rayFromScreen(viewport, screen_point.x, screen_point.y).?;
            const hit = ray.intersectPlaneY(0.0).?;
            try std.testing.expect(hit.sub(world_target).length() < 1e-4);

            const reprojected = perspective.worldToScreen(viewport, hit).?;
            try std.testing.expectApproxEqAbs(screen_point.x, reprojected.x, 1e-3);
            try std.testing.expectApproxEqAbs(screen_point.y, reprojected.y, 1e-3);
        }
    }
}

test "OrthographicCamera rayFromScreen and worldToScreen round-trip across viewports and Retina" {
    const orthographic = OrthographicCamera.lookAt(
        Vec3.init(0.0, 14.0, 14.0),
        Vec3.zero,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(10.0, 6.0, 0.5, 60.0),
    );
    const viewports = [_]Renderer.Rect{
        .{ .x = 0, .y = 0, .width = 1280, .height = 720 },
        .{ .x = 0, .y = 0, .width = 1920, .height = 1080 },
        .{ .x = 400, .y = 0, .width = 1120, .height = 1080 },
        .{ .x = 0, .y = 0, .width = 2560, .height = 1440 },
    };
    const expected_forward = orthographic.forwardAxis();

    for (viewports) |viewport| {
        const view = orthographic.view3D();
        try expectGroundPlaneRoundTrip(view, viewport);

        // Orthographic screen rays at opposite corner pixel centers stay parallel to `forwardAxis`.
        const top_left_ray = orthographic.rayFromScreen(
            viewport,
            @as(f32, @floatFromInt(viewport.x)) + 0.5,
            @as(f32, @floatFromInt(viewport.y)) + 0.5,
        ).?;
        const bottom_right_ray = orthographic.rayFromScreen(
            viewport,
            @as(f32, @floatFromInt(viewport.right())) - 0.5,
            @as(f32, @floatFromInt(viewport.bottom())) - 0.5,
        ).?;
        try std.testing.expectApproxEqAbs(expected_forward.x, top_left_ray.direction.x, 1e-5);
        try std.testing.expectApproxEqAbs(expected_forward.y, top_left_ray.direction.y, 1e-5);
        try std.testing.expectApproxEqAbs(expected_forward.z, top_left_ray.direction.z, 1e-5);
        try std.testing.expectApproxEqAbs(expected_forward.x, bottom_right_ray.direction.x, 1e-5);
        try std.testing.expectApproxEqAbs(expected_forward.y, bottom_right_ray.direction.y, 1e-5);
        try std.testing.expectApproxEqAbs(expected_forward.z, bottom_right_ray.direction.z, 1e-5);
        try std.testing.expect(top_left_ray.origin.sub(bottom_right_ray.origin).length() > 1.0);

        const target_screen = orthographic.worldToScreen(viewport, Vec3.init(3.0, 0.0, -2.0)).?;
        const target_ray = orthographic.rayFromScreen(
            viewport,
            target_screen.x,
            target_screen.y,
        ).?;
        const target_hit = target_ray.intersectPlaneY(0.0).?;
        try std.testing.expect(target_hit.sub(Vec3.init(3.0, 0.0, -2.0)).length() < 1e-4);
    }
}

test "worldToScreen rejects behind-camera, behind-near-plane, and past-far-plane points" {
    const viewport = Renderer.Rect{ .x = 0, .y = 0, .width = 1280, .height = 720 };

    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 0.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        .{ .clip_near = 1.0, .clip_far = 30.0 },
    );
    // Point at camera eye (`clip[3] == 0`), behind camera, closer than near, and past far.
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        perspective.worldToScreen(viewport, Vec3.init(0.0, 0.0, 10.0)),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        perspective.worldToScreen(viewport, Vec3.init(0.0, 0.0, 15.0)),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        perspective.worldToScreen(viewport, Vec3.init(0.0, 0.0, 9.5)),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        perspective.worldToScreen(viewport, Vec3.init(0.0, 0.0, -25.0)),
    );
    const perspective_center = perspective.worldToScreen(viewport, Vec3.zero).?;
    try std.testing.expectApproxEqAbs(viewport.centerX(), perspective_center.x, 1e-3);
    try std.testing.expectApproxEqAbs(viewport.centerY(), perspective_center.y, 1e-3);
    try std.testing.expect(perspective_center.depth > 0.0 and perspective_center.depth < 1.0);

    const orthographic = OrthographicCamera.lookAt(
        Vec3.init(0.0, 0.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(8.0, 6.0, 1.0, 30.0),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        orthographic.worldToScreen(viewport, Vec3.init(0.0, 0.0, 9.5)),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        orthographic.worldToScreen(viewport, Vec3.init(0.0, 0.0, 15.0)),
    );
    try std.testing.expectEqual(
        @as(?ScreenPoint, null),
        orthographic.worldToScreen(viewport, Vec3.init(0.0, 0.0, -25.0)),
    );
    const orthographic_center = orthographic.worldToScreen(viewport, Vec3.zero).?;
    try std.testing.expectApproxEqAbs(viewport.centerX(), orthographic_center.x, 1e-3);
    try std.testing.expectApproxEqAbs(viewport.centerY(), orthographic_center.y, 1e-3);
}

test "rayFromScreen rejects clicks outside viewport bounds and singular View3D transforms" {
    const viewport = Renderer.Rect{ .x = 400, .y = 100, .width = 1120, .height = 900 };
    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 12.0, 12.0),
        Vec3.zero,
        Vec3.unit_y,
        .{},
    );

    // Half-open bounds `[x, right) x [y, bottom)` match `Renderer.Rect.contains`.
    try std.testing.expectEqual(
        @as(?Ray3, null),
        perspective.rayFromScreen(viewport, 399.99, 500.0),
    );
    try std.testing.expectEqual(
        @as(?Ray3, null),
        perspective.rayFromScreen(viewport, 1520.0, 500.0),
    );
    try std.testing.expectEqual(
        @as(?Ray3, null),
        perspective.rayFromScreen(viewport, 900.0, 99.99),
    );
    try std.testing.expectEqual(
        @as(?Ray3, null),
        perspective.rayFromScreen(viewport, 900.0, 1000.0),
    );
    try std.testing.expect(perspective.rayFromScreen(viewport, 400.0, 100.0) != null);
    try std.testing.expect(perspective.rayFromScreen(viewport, 1519.5, 999.5) != null);

    var singular_view = perspective.view3D(aspectRatioFromViewport(viewport));
    singular_view.view_projection = .{ .columns = .{
        .{ 0.0, 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0, 0.0 },
    } };
    try std.testing.expectEqual(
        @as(?Ray3, null),
        rayFromScreen(singular_view, viewport, viewport.centerX(), viewport.centerY()),
    );
}

test "PerspectiveCamera.frustum and OrthographicCamera.frustum cull bounds accurately" {
    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 0.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        .{
            .field_of_view_y_radians = std.math.pi * 0.5,
            .clip_near = 1.0,
            .clip_far = 30.0,
        },
    );
    const perspective_frustum = perspective.frustum(1.0);
    try std.testing.expectEqual(@as(u32, 6), perspective_frustum.plane_count);
    try std.testing.expect(perspective_frustum.intersectsAABB(
        AABB3.init(Vec3.init(-1.0, -1.0, -1.0), Vec3.init(1.0, 1.0, 1.0)),
    ));
    try std.testing.expect(perspective_frustum.intersectsSphere(Vec3.zero, 0.5));
    try std.testing.expect(!perspective_frustum.intersectsAABB(
        AABB3.init(Vec3.init(15.0, -1.0, -1.0), Vec3.init(17.0, 1.0, 1.0)),
    ));
    try std.testing.expect(!perspective_frustum.intersectsSphere(Vec3.init(0.0, 0.0, 14.0), 0.5));
    try std.testing.expect(!perspective_frustum.intersectsSphere(Vec3.init(0.0, 0.0, -25.0), 0.5));

    const orthographic = OrthographicCamera.lookAt(
        Vec3.init(0.0, 0.0, 10.0),
        Vec3.zero,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(6.0, 4.0, 2.0, 20.0),
    );
    const orthographic_frustum = orthographic.frustum();
    try std.testing.expectEqual(@as(u32, 6), orthographic_frustum.plane_count);
    try std.testing.expect(orthographic_frustum.intersectsAABB(
        AABB3.init(Vec3.init(-2.0, -2.0, -2.0), Vec3.init(2.0, 2.0, 2.0)),
    ));
    try std.testing.expect(!orthographic_frustum.intersectsAABB(
        AABB3.init(Vec3.init(8.0, -1.0, -1.0), Vec3.init(10.0, 1.0, 1.0)),
    ));
    try std.testing.expect(!orthographic_frustum.intersectsSphere(Vec3.init(0.0, 0.0, 9.5), 0.5));
    try std.testing.expect(!orthographic_frustum.intersectsSphere(Vec3.init(0.0, 0.0, -12.0), 0.5));

    // Dropping the near plane via `frustumFromView` keeps casters ahead of `clip_near`.
    const depth_clamped_frustum = frustumFromView(orthographic.view3D(), false);
    try std.testing.expectEqual(@as(u32, 5), depth_clamped_frustum.plane_count);
    try std.testing.expect(depth_clamped_frustum.intersectsSphere(Vec3.init(0.0, 0.0, 9.5), 0.5));
    try std.testing.expect(
        !depth_clamped_frustum.intersectsSphere(Vec3.init(0.0, 0.0, -12.0), 0.5),
    );
}

test "worldToScreen and rayFromScreen orient screen +X right and +Y down" {
    // Round-trip tests alone cannot catch a shared Y-flip; verify directional screen orientation
    // explicitly for both perspective and orthographic cameras.
    const viewport = Renderer.Rect{ .x = 200, .y = 50, .width = 1000, .height = 600 };
    const center_x = viewport.centerX();
    const center_y = viewport.centerY();

    const perspective = PerspectiveCamera.lookAt(
        Vec3.init(0.0, 12.0, 12.0),
        Vec3.zero,
        Vec3.unit_y,
        .{},
    );
    const orthographic = OrthographicCamera.lookAt(
        Vec3.init(0.0, 12.0, 12.0),
        Vec3.zero,
        Vec3.unit_y,
        OrthographicCamera.Projection.symmetric(10.0, 6.0, 0.5, 60.0),
    );
    const views = [_]Renderer.View3D{
        perspective.view3D(aspectRatioFromViewport(viewport)),
        orthographic.view3D(),
    };

    for (views) |view| {
        // Points above or North (`-Z`) of target land higher on screen (smaller Y); East (`+X`)
        // lands farther right (larger X).
        const upper_screen = worldToScreen(view, viewport, Vec3.init(0.0, 2.0, 0.0)).?;
        const lower_screen = worldToScreen(view, viewport, Vec3.init(0.0, -2.0, 0.0)).?;
        try std.testing.expect(upper_screen.y < center_y);
        try std.testing.expect(lower_screen.y > center_y);

        const north_screen = worldToScreen(view, viewport, Vec3.init(0.0, 0.0, -3.0)).?;
        const south_screen = worldToScreen(view, viewport, Vec3.init(0.0, 0.0, 3.0)).?;
        try std.testing.expect(north_screen.y < center_y);
        try std.testing.expect(south_screen.y > center_y);

        const east_screen = worldToScreen(view, viewport, Vec3.init(3.0, 0.0, 0.0)).?;
        const west_screen = worldToScreen(view, viewport, Vec3.init(-3.0, 0.0, 0.0)).?;
        try std.testing.expect(east_screen.x > center_x);
        try std.testing.expect(west_screen.x < center_x);

        // Clicking near the top of the viewport must hit farther North (`-Z`) than near the bottom;
        // clicking right of center must hit East (`+X`).
        const top_hit = rayFromScreen(view, viewport, center_x, 70.5).?.intersectPlaneY(0.0).?;
        const bottom_hit = rayFromScreen(view, viewport, center_x, 630.5).?.intersectPlaneY(0.0).?;
        try std.testing.expect(top_hit.z < 0.0);
        try std.testing.expect(bottom_hit.z > 0.0);

        const right_hit = rayFromScreen(view, viewport, 1100.5, center_y).?.intersectPlaneY(0.0).?;
        const left_hit = rayFromScreen(view, viewport, 300.5, center_y).?.intersectPlaneY(0.0).?;
        try std.testing.expect(right_hit.x > 0.0);
        try std.testing.expect(left_hit.x < 0.0);
    }
}
