const std = @import("std");
const assert = std.debug.assert;

const math = @import("math.zig");
const Renderer = @import("renderer.zig");
const Vec3 = math.Vec3;
const Quaternion = math.Quaternion;
const Transform = math.Transform;
const Mat4 = math.Mat4;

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
