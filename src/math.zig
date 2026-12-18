const std = @import("std");
const assert = std.debug.assert;

/// Three-component float vector matching `float3` in Slang scalar layout.
pub const Vec3 = extern struct {
    x: f32,
    y: f32,
    z: f32,

    pub const zero: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 0.0 };
    pub const one: Vec3 = .{ .x = 1.0, .y = 1.0, .z = 1.0 };
    pub const unit_x: Vec3 = .{ .x = 1.0, .y = 0.0, .z = 0.0 };
    pub const unit_y: Vec3 = .{ .x = 0.0, .y = 1.0, .z = 0.0 };
    pub const unit_z: Vec3 = .{ .x = 0.0, .y = 0.0, .z = 1.0 };

    pub fn init(x: f32, y: f32, z: f32) Vec3 {
        assert(std.math.isFinite(x));
        assert(std.math.isFinite(y));
        assert(std.math.isFinite(z));
        return .{ .x = x, .y = y, .z = z };
    }

    pub fn splat(value: f32) Vec3 {
        assert(std.math.isFinite(value));
        return .{ .x = value, .y = value, .z = value };
    }

    pub fn fromArray(values: [3]f32) Vec3 {
        return init(values[0], values[1], values[2]);
    }

    pub fn toArray(vector: Vec3) [3]f32 {
        return .{ vector.x, vector.y, vector.z };
    }

    pub fn add(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
    }

    pub fn sub(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }

    pub fn scale(vector: Vec3, factor: f32) Vec3 {
        assert(std.math.isFinite(factor));
        return .{ .x = vector.x * factor, .y = vector.y * factor, .z = vector.z * factor };
    }

    pub fn negate(vector: Vec3) Vec3 {
        return .{ .x = -vector.x, .y = -vector.y, .z = -vector.z };
    }

    pub fn dot(a: Vec3, b: Vec3) f32 {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    pub fn cross(a: Vec3, b: Vec3) Vec3 {
        return .{
            .x = a.y * b.z - a.z * b.y,
            .y = a.z * b.x - a.x * b.z,
            .z = a.x * b.y - a.y * b.x,
        };
    }

    pub fn lengthSquared(vector: Vec3) f32 {
        return vector.dot(vector);
    }

    pub fn length(vector: Vec3) f32 {
        const length_sq = vector.lengthSquared();
        assert(length_sq >= 0.0);
        return @sqrt(length_sq);
    }

    pub fn normalize(vector: Vec3) Vec3 {
        const magnitude = vector.length();
        assert(std.math.isFinite(magnitude));
        assert(magnitude > 0.0);
        const inverse_magnitude = 1.0 / magnitude;
        assert(std.math.isFinite(inverse_magnitude));
        return vector.scale(inverse_magnitude);
    }

    pub fn min(a: Vec3, b: Vec3) Vec3 {
        return .{
            .x = @min(a.x, b.x),
            .y = @min(a.y, b.y),
            .z = @min(a.z, b.z),
        };
    }

    pub fn max(a: Vec3, b: Vec3) Vec3 {
        return .{
            .x = @max(a.x, b.x),
            .y = @max(a.y, b.y),
            .z = @max(a.z, b.z),
        };
    }

    pub fn lerp(a: Vec3, b: Vec3, weight: f32) Vec3 {
        assert(std.math.isFinite(weight));
        return .{
            .x = a.x + (b.x - a.x) * weight,
            .y = a.y + (b.y - a.y) * weight,
            .z = a.z + (b.z - a.z) * weight,
        };
    }
};

/// Unit Hamilton quaternion (`x, y, z` imaginary vector, `w` scalar) matching `float4` in Slang.
pub const Quaternion = extern struct {
    x: f32,
    y: f32,
    z: f32,
    w: f32,

    pub const identity: Quaternion = .{ .x = 0.0, .y = 0.0, .z = 0.0, .w = 1.0 };

    pub fn fromAxisAngle(axis: Vec3, angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const unit_axis = axis.normalize();
        const half_angle = angle_radians * 0.5;
        const sine = @sin(half_angle);
        const cosine = @cos(half_angle);
        return .{
            .x = unit_axis.x * sine,
            .y = unit_axis.y * sine,
            .z = unit_axis.z * sine,
            .w = cosine,
        };
    }

    pub fn rotateX(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = @sin(half_angle), .y = 0.0, .z = 0.0, .w = @cos(half_angle) };
    }

    pub fn rotateY(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = 0.0, .y = @sin(half_angle), .z = 0.0, .w = @cos(half_angle) };
    }

    pub fn rotateZ(angle_radians: f32) Quaternion {
        assert(std.math.isFinite(angle_radians));
        const half_angle = angle_radians * 0.5;
        return .{ .x = 0.0, .y = 0.0, .z = @sin(half_angle), .w = @cos(half_angle) };
    }

    /// Builds a unit quaternion from a right-handed orthonormal basis `[right, up, back]`
    /// using Shepperd's method so near-180-degree rotations stay numerically stable.
    pub fn fromOrthonormalBasis(right: Vec3, up: Vec3, back: Vec3) Quaternion {
        assert(@abs(right.lengthSquared() - 1.0) < 1e-3);
        assert(@abs(up.lengthSquared() - 1.0) < 1e-3);
        assert(@abs(back.lengthSquared() - 1.0) < 1e-3);
        assert(@abs(right.dot(up)) < 1e-3);
        assert(@abs(right.dot(back)) < 1e-3);
        assert(@abs(up.dot(back)) < 1e-3);
        // Right-handed basis check: `right x up` must point along `+back`.
        assert(right.cross(up).dot(back) > 0.5);

        const m00 = right.x;
        const m10 = right.y;
        const m20 = right.z;
        const m01 = up.x;
        const m11 = up.y;
        const m21 = up.z;
        const m02 = back.x;
        const m12 = back.y;
        const m22 = back.z;

        const trace = m00 + m11 + m22;
        const raw: Quaternion = if (trace > 0.0) blk: {
            const scale_factor = 2.0 * @sqrt(trace + 1.0);
            assert(std.math.isFinite(scale_factor));
            assert(scale_factor > 0.0);
            const inverse_scale = 1.0 / scale_factor;
            break :blk .{
                .x = (m21 - m12) * inverse_scale,
                .y = (m02 - m20) * inverse_scale,
                .z = (m10 - m01) * inverse_scale,
                .w = 0.25 * scale_factor,
            };
        } else if (m00 > m11 and m00 > m22) blk: {
            const scale_factor = 2.0 * @sqrt(1.0 + m00 - m11 - m22);
            assert(std.math.isFinite(scale_factor));
            assert(scale_factor > 0.0);
            const inverse_scale = 1.0 / scale_factor;
            break :blk .{
                .x = 0.25 * scale_factor,
                .y = (m01 + m10) * inverse_scale,
                .z = (m02 + m20) * inverse_scale,
                .w = (m21 - m12) * inverse_scale,
            };
        } else if (m11 > m22) blk: {
            const scale_factor = 2.0 * @sqrt(1.0 + m11 - m00 - m22);
            assert(std.math.isFinite(scale_factor));
            assert(scale_factor > 0.0);
            const inverse_scale = 1.0 / scale_factor;
            break :blk .{
                .x = (m01 + m10) * inverse_scale,
                .y = 0.25 * scale_factor,
                .z = (m12 + m21) * inverse_scale,
                .w = (m02 - m20) * inverse_scale,
            };
        } else blk: {
            const scale_factor = 2.0 * @sqrt(1.0 + m22 - m00 - m11);
            assert(std.math.isFinite(scale_factor));
            assert(scale_factor > 0.0);
            const inverse_scale = 1.0 / scale_factor;
            break :blk .{
                .x = (m02 + m20) * inverse_scale,
                .y = (m12 + m21) * inverse_scale,
                .z = 0.25 * scale_factor,
                .w = (m10 - m01) * inverse_scale,
            };
        };
        return raw.normalize();
    }

    /// Orientation of a right-handed camera at `eye` looking toward `target` (local `-Z` points
    /// along `target - eye`, local `+Y` aligns as closely as possible with `world_up`).
    pub fn lookAt(eye: Vec3, target: Vec3, world_up: Vec3) Quaternion {
        const forward = target.sub(eye).normalize();
        const right = forward.cross(world_up).normalize();
        const camera_up = right.cross(forward).normalize();
        return fromOrthonormalBasis(right, camera_up, forward.negate());
    }

    /// Composes rotations in column-vector order: applies `right` first, then `left`.
    pub fn mul(left: Quaternion, right: Quaternion) Quaternion {
        return .{
            .x = left.w * right.x + left.x * right.w + left.y * right.z - left.z * right.y,
            .y = left.w * right.y - left.x * right.z + left.y * right.w + left.z * right.x,
            .z = left.w * right.z + left.x * right.y - left.y * right.x + left.z * right.w,
            .w = left.w * right.w - left.x * right.x - left.y * right.y - left.z * right.z,
        };
    }

    /// Inverse rotation for a unit quaternion.
    pub fn conjugate(self: Quaternion) Quaternion {
        return .{ .x = -self.x, .y = -self.y, .z = -self.z, .w = self.w };
    }

    pub fn dot(left: Quaternion, right: Quaternion) f32 {
        return left.x * right.x + left.y * right.y + left.z * right.z + left.w * right.w;
    }

    pub fn normalize(self: Quaternion) Quaternion {
        const length_sq = self.dot(self);
        assert(std.math.isFinite(length_sq));
        assert(length_sq > 0.0);
        const inverse_length = 1.0 / @sqrt(length_sq);
        assert(std.math.isFinite(inverse_length));
        return .{
            .x = self.x * inverse_length,
            .y = self.y * inverse_length,
            .z = self.z * inverse_length,
            .w = self.w * inverse_length,
        };
    }

    /// Shortest-arc normalized linear interpolation between unit quaternions `from` and `to`.
    /// Prefer this over `slerp` for per-node pose blending where weights stay smooth and
    /// transcendental `acos`/`sin` calls dominate hot loops.
    pub fn nlerp(from: Quaternion, to: Quaternion, weight: f32) Quaternion {
        assert(@abs(from.dot(from) - 1.0) < 1e-3);
        assert(@abs(to.dot(to) - 1.0) < 1e-3);
        assert(weight >= 0.0);
        assert(weight <= 1.0);

        const target: Quaternion = if (from.dot(to) < 0.0)
            .{ .x = -to.x, .y = -to.y, .z = -to.z, .w = -to.w }
        else
            to;
        const blended: Quaternion = .{
            .x = from.x + (target.x - from.x) * weight,
            .y = from.y + (target.y - from.y) * weight,
            .z = from.z + (target.z - from.z) * weight,
            .w = from.w + (target.w - from.w) * weight,
        };
        return blended.normalize();
    }

    /// Shortest-arc spherical linear interpolation between unit quaternions `from` and `to`.
    /// Falls back to normalized linear interpolation when orientations are nearly identical to
    /// avoid dividing by `sin(theta) -> 0`.
    pub fn slerp(from: Quaternion, to: Quaternion, weight: f32) Quaternion {
        assert(@abs(from.dot(from) - 1.0) < 1e-3);
        assert(@abs(to.dot(to) - 1.0) < 1e-3);
        assert(weight >= 0.0);
        assert(weight <= 1.0);

        var cos_theta = from.dot(to);
        var target = to;
        if (cos_theta < 0.0) {
            cos_theta = -cos_theta;
            target = .{ .x = -to.x, .y = -to.y, .z = -to.z, .w = -to.w };
        }

        if (cos_theta > 0.9995) {
            const blended: Quaternion = .{
                .x = from.x + (target.x - from.x) * weight,
                .y = from.y + (target.y - from.y) * weight,
                .z = from.z + (target.z - from.z) * weight,
                .w = from.w + (target.w - from.w) * weight,
            };
            return blended.normalize();
        }

        const clamped_cos = @min(cos_theta, 1.0);
        const theta = std.math.acos(clamped_cos);
        const sin_theta = @sin(theta);
        assert(sin_theta > 0.0);
        const inverse_sin = 1.0 / sin_theta;
        const scale_from = @sin((1.0 - weight) * theta) * inverse_sin;
        const scale_target = @sin(weight * theta) * inverse_sin;
        const blended: Quaternion = .{
            .x = from.x * scale_from + target.x * scale_target,
            .y = from.y * scale_from + target.y * scale_target,
            .z = from.z * scale_from + target.z * scale_target,
            .w = from.w * scale_from + target.w * scale_target,
        };
        return blended.normalize();
    }

    /// Rotates `vector` by a unit quaternion using `v + 2 * w * (u x v) + 2 * (u x (u x v))`.
    pub fn rotateVector(self: Quaternion, vector: Vec3) Vec3 {
        const length_sq =
            self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        assert(@abs(length_sq - 1.0) < 1e-3);
        const imaginary = Vec3{ .x = self.x, .y = self.y, .z = self.z };
        const twice_cross = imaginary.cross(vector).scale(2.0);
        return vector.add(twice_cross.scale(self.w)).add(imaginary.cross(twice_cross));
    }
};

/// Local-to-world TRS transform matching `struct Transform` in `assets/shaders/mesh.slang`.
/// Requiring strictly positive per-axis scale preserves outward winding and lets the shader
/// transform normals via `normalize(rotateByQuaternion(rotation, normal / scale))`.
pub const Transform = extern struct {
    position: Vec3 = Vec3.zero,
    scale: Vec3 = Vec3.one,
    rotation: Quaternion = Quaternion.identity,

    pub const identity: Transform = .{};

    pub fn init(position: Vec3, rotation: Quaternion, scale: Vec3) Transform {
        assert(std.math.isFinite(position.x));
        assert(std.math.isFinite(position.y));
        assert(std.math.isFinite(position.z));
        assert(std.math.isFinite(scale.x));
        assert(std.math.isFinite(scale.y));
        assert(std.math.isFinite(scale.z));
        assert(scale.x > 0.0);
        assert(scale.y > 0.0);
        assert(scale.z > 0.0);
        return .{
            .position = position,
            .scale = scale,
            .rotation = rotation.normalize(),
        };
    }
};

/// Column-major 4x4 matrix (`columns[column][row]`) matching Slang `column_major float4x4`.
pub const Mat4 = extern struct {
    columns: [4][4]f32,

    pub const identity: Mat4 = .{
        .columns = .{
            .{ 1.0, 0.0, 0.0, 0.0 },
            .{ 0.0, 1.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 1.0, 0.0 },
            .{ 0.0, 0.0, 0.0, 1.0 },
        },
    };

    /// Unpacks a flat column-major 16-float array (matching glTF `MAT4` layout).
    pub fn fromColumnMajorArray(values: [16]f32) Mat4 {
        for (values) |entry| assert(std.math.isFinite(entry));
        return .{
            .columns = .{
                .{ values[0], values[1], values[2], values[3] },
                .{ values[4], values[5], values[6], values[7] },
                .{ values[8], values[9], values[10], values[11] },
                .{ values[12], values[13], values[14], values[15] },
            },
        };
    }

    /// Composes `T * R * S` in column-major order directly from the quaternion 3x3 basis.
    /// Unlike `Transform`, any finite scale (including zero or negative) is permitted for
    /// skeletal bone matrices.
    pub fn fromTRS(translation: Vec3, rotation: Quaternion, scale: Vec3) Mat4 {
        assert(std.math.isFinite(translation.x));
        assert(std.math.isFinite(translation.y));
        assert(std.math.isFinite(translation.z));
        assert(std.math.isFinite(scale.x));
        assert(std.math.isFinite(scale.y));
        assert(std.math.isFinite(scale.z));
        assert(@abs(rotation.dot(rotation) - 1.0) < 1e-3);

        const x2 = rotation.x + rotation.x;
        const y2 = rotation.y + rotation.y;
        const z2 = rotation.z + rotation.z;
        const xx = rotation.x * x2;
        const yy = rotation.y * y2;
        const zz = rotation.z * z2;
        const xy = rotation.x * y2;
        const xz = rotation.x * z2;
        const yz = rotation.y * z2;
        const wx = rotation.w * x2;
        const wy = rotation.w * y2;
        const wz = rotation.w * z2;

        return .{
            .columns = .{
                .{ (1.0 - (yy + zz)) * scale.x, (xy + wz) * scale.x, (xz - wy) * scale.x, 0.0 },
                .{ (xy - wz) * scale.y, (1.0 - (xx + zz)) * scale.y, (yz + wx) * scale.y, 0.0 },
                .{ (xz + wy) * scale.z, (yz - wx) * scale.z, (1.0 - (xx + yy)) * scale.z, 0.0 },
                .{ translation.x, translation.y, translation.z, 1.0 },
            },
        };
    }

    pub fn mul(left: Mat4, right: Mat4) Mat4 {
        var result: Mat4 = undefined;
        for (0..4) |column| {
            for (0..4) |row| {
                result.columns[column][row] =
                    left.columns[0][row] * right.columns[column][0] +
                    left.columns[1][row] * right.columns[column][1] +
                    left.columns[2][row] * right.columns[column][2] +
                    left.columns[3][row] * right.columns[column][3];
            }
        }
        return result;
    }

    pub fn mulVec4(matrix: Mat4, vector: [4]f32) [4]f32 {
        var result: [4]f32 = undefined;
        for (0..4) |row| {
            result[row] =
                matrix.columns[0][row] * vector[0] +
                matrix.columns[1][row] * vector[1] +
                matrix.columns[2][row] * vector[2] +
                matrix.columns[3][row] * vector[3];
        }
        return result;
    }

    /// Right-handed Y-up view transform looking from `eye` toward `target` (camera forward = -Z).
    pub fn lookAt(eye: Vec3, target: Vec3, world_up: Vec3) Mat4 {
        const forward = target.sub(eye).normalize();
        const right = forward.cross(world_up).normalize();
        const camera_up = right.cross(forward);

        return .{
            .columns = .{
                .{ right.x, camera_up.x, -forward.x, 0.0 },
                .{ right.y, camera_up.y, -forward.y, 0.0 },
                .{ right.z, camera_up.z, -forward.z, 0.0 },
                .{ -right.dot(eye), -camera_up.dot(eye), forward.dot(eye), 1.0 },
            },
        };
    }

    /// Right-handed perspective projection for Vulkan clip space: flips Y downward and maps
    /// `[-clip_near, -clip_far]` into Standard-Z `[0.0, 1.0]`.
    pub fn perspectiveVulkan(
        field_of_view_y_radians: f32,
        aspect_ratio: f32,
        clip_near: f32,
        clip_far: f32,
    ) Mat4 {
        assert(field_of_view_y_radians > 0.0);
        assert(field_of_view_y_radians < std.math.pi);
        assert(std.math.isFinite(aspect_ratio));
        assert(aspect_ratio > 0.0);
        assert(std.math.isFinite(clip_near));
        assert(std.math.isFinite(clip_far));
        assert(clip_near > 0.0);
        assert(clip_far > clip_near);

        const half_tangent = @tan(field_of_view_y_radians * 0.5);
        assert(half_tangent > 0.0);
        const focal_length = 1.0 / half_tangent;
        const depth_range = clip_near - clip_far;
        assert(depth_range < 0.0);

        return .{
            .columns = .{
                .{ focal_length / aspect_ratio, 0.0, 0.0, 0.0 },
                .{ 0.0, -focal_length, 0.0, 0.0 },
                .{ 0.0, 0.0, clip_far / depth_range, -1.0 },
                .{ 0.0, 0.0, (clip_near * clip_far) / depth_range, 0.0 },
            },
        };
    }

    /// Right-handed orthographic projection for Vulkan clip space: flips Y downward (`top` maps
    /// to NDC `-1`, `bottom` maps to NDC `+1`) and maps `[-clip_near, -clip_far]` into
    /// Standard-Z `[0.0, 1.0]`. Supports signed `clip_near` for shadow frustums.
    pub fn orthographicVulkan(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        clip_near: f32,
        clip_far: f32,
    ) Mat4 {
        assert(std.math.isFinite(left));
        assert(std.math.isFinite(right));
        assert(std.math.isFinite(bottom));
        assert(std.math.isFinite(top));
        assert(std.math.isFinite(clip_near));
        assert(std.math.isFinite(clip_far));
        assert(right > left);
        assert(top > bottom);
        assert(clip_far > clip_near);

        const width = right - left;
        const height = top - bottom;
        const depth_range = clip_near - clip_far;
        assert(width > 0.0);
        assert(height > 0.0);
        assert(depth_range < 0.0);

        return .{
            .columns = .{
                .{ 2.0 / width, 0.0, 0.0, 0.0 },
                .{ 0.0, -2.0 / height, 0.0, 0.0 },
                .{ 0.0, 0.0, 1.0 / depth_range, 0.0 },
                .{
                    -(right + left) / width,
                    (top + bottom) / height,
                    clip_near / depth_range,
                    1.0,
                },
            },
        };
    }
};

/// Three-dimensional axis-aligned bounding box.
pub const AABB3 = extern struct {
    min: Vec3,
    max: Vec3,

    pub fn init(min_point: Vec3, max_point: Vec3) AABB3 {
        assert(std.math.isFinite(min_point.x));
        assert(std.math.isFinite(min_point.y));
        assert(std.math.isFinite(min_point.z));
        assert(std.math.isFinite(max_point.x));
        assert(std.math.isFinite(max_point.y));
        assert(std.math.isFinite(max_point.z));
        assert(min_point.x <= max_point.x);
        assert(min_point.y <= max_point.y);
        assert(min_point.z <= max_point.z);
        return .{ .min = min_point, .max = max_point };
    }

    pub fn center(self: AABB3) Vec3 {
        return self.min.add(self.max).scale(0.5);
    }

    pub fn extent(self: AABB3) Vec3 {
        return self.max.sub(self.min);
    }

    pub fn maxExtent(self: AABB3) f32 {
        const size = self.extent();
        return @max(size.x, @max(size.y, size.z));
    }

    pub fn expandPoint(self: *AABB3, point: Vec3) void {
        assert(std.math.isFinite(point.x));
        assert(std.math.isFinite(point.y));
        assert(std.math.isFinite(point.z));
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }
};

comptime {
    assert(@sizeOf(Vec3) == 12);
    assert(@sizeOf(Quaternion) == 16);
    assert(@sizeOf(Transform) == 40);
    assert(@offsetOf(Transform, "position") == 0);
    assert(@offsetOf(Transform, "scale") == 12);
    assert(@offsetOf(Transform, "rotation") == 24);
    assert(@sizeOf(Mat4) == 64);
    assert(@sizeOf(AABB3) == 24);
}

test "Quaternion.fromOrthonormalBasis round-trips rotations including 180-degree flips" {
    const rotations = [_]Quaternion{
        Quaternion.identity,
        Quaternion.rotateX(std.math.pi),
        Quaternion.rotateY(std.math.pi),
        Quaternion.rotateZ(std.math.pi),
        Quaternion.rotateY(std.math.pi * 0.5),
        Quaternion.fromAxisAngle(Vec3.init(1.0, 2.0, -3.0), 1.37),
    };
    const sample = Vec3.init(0.7, -1.2, 2.4);

    for (rotations) |expected| {
        const right = expected.rotateVector(Vec3.unit_x);
        const up = expected.rotateVector(Vec3.unit_y);
        const back = expected.rotateVector(Vec3.unit_z);
        const rebuilt = Quaternion.fromOrthonormalBasis(right, up, back);

        const expected_rotated = expected.rotateVector(sample);
        const rebuilt_rotated = rebuilt.rotateVector(sample);
        try std.testing.expectApproxEqAbs(expected_rotated.x, rebuilt_rotated.x, 1e-5);
        try std.testing.expectApproxEqAbs(expected_rotated.y, rebuilt_rotated.y, 1e-5);
        try std.testing.expectApproxEqAbs(expected_rotated.z, rebuilt_rotated.z, 1e-5);
    }
}

test "Mat4.perspectiveVulkan maps near, far, and Y-up to Vulkan NDC" {
    const near: f32 = 0.5;
    const far: f32 = 50.0;
    const projection = Mat4.perspectiveVulkan(std.math.pi * 0.5, 2.0, near, far);

    const clip_near_center = projection.mulVec4(.{ 0.0, 0.0, -near, 1.0 });
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.0),
        clip_near_center[2] / clip_near_center[3],
        1e-5,
    );

    const clip_far_center = projection.mulVec4(.{ 0.0, 0.0, -far, 1.0 });
    try std.testing.expectApproxEqAbs(
        @as(f32, 1.0),
        clip_far_center[2] / clip_far_center[3],
        1e-5,
    );

    // At z = -1 with 90 deg vertical FOV and aspect 2:1, y = +1 maps to top (-1) and x = +2 to +1.
    const clip_top_right = projection.mulVec4(.{ 2.0, 1.0, -1.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), clip_top_right[0] / clip_top_right[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), clip_top_right[1] / clip_top_right[3], 1e-5);
}

test "Mat4.orthographicVulkan maps frustum corners to Vulkan NDC including signed near plane" {
    const projection = Mat4.orthographicVulkan(-4.0, 6.0, -2.0, 8.0, -10.0, 30.0);

    const top_left_near = projection.mulVec4(.{ -4.0, 8.0, 10.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), top_left_near[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), top_left_near[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), top_left_near[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), top_left_near[3], 1e-5);

    const bottom_right_far = projection.mulVec4(.{ 6.0, -2.0, -30.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), bottom_right_far[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), bottom_right_far[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), bottom_right_far[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), bottom_right_far[3], 1e-5);
}

test "AABB3 computes center, extent, and expands monotonically" {
    var bounds = AABB3.init(Vec3.init(-1.0, 2.0, -3.0), Vec3.init(3.0, 6.0, 1.0));
    const center_point = bounds.center();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), center_point.x, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), center_point.y, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), center_point.z, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), bounds.maxExtent(), 1e-6);

    bounds.expandPoint(Vec3.init(5.0, -2.0, 0.0));
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), bounds.min.x, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), bounds.min.y, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), bounds.max.x, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), bounds.maxExtent(), 1e-6);
}

test "Quaternion.slerp takes shortest arc and handles near-parallel inputs" {
    const start = Quaternion.identity;
    const quarter_turn = Quaternion.rotateY(std.math.pi * 0.5);
    const negated_quarter: Quaternion = .{
        .x = -quarter_turn.x,
        .y = -quarter_turn.y,
        .z = -quarter_turn.z,
        .w = -quarter_turn.w,
    };

    const midpoint = Quaternion.slerp(start, negated_quarter, 0.5);
    const expected_mid = Quaternion.rotateY(std.math.pi * 0.25);
    const sample = Vec3.init(1.0, 0.5, -0.25);
    const actual_rotated = midpoint.rotateVector(sample);
    const expected_rotated = expected_mid.rotateVector(sample);
    try std.testing.expectApproxEqAbs(expected_rotated.x, actual_rotated.x, 1e-5);
    try std.testing.expectApproxEqAbs(expected_rotated.y, actual_rotated.y, 1e-5);
    try std.testing.expectApproxEqAbs(expected_rotated.z, actual_rotated.z, 1e-5);

    const tiny_turn = Quaternion.rotateZ(1e-4);
    const near_parallel = Quaternion.slerp(start, tiny_turn, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), near_parallel.dot(near_parallel), 1e-5);

    const nlerp_midpoint = Quaternion.nlerp(start, negated_quarter, 0.5);
    const nlerp_rotated = nlerp_midpoint.rotateVector(sample);
    try std.testing.expectApproxEqAbs(expected_rotated.x, nlerp_rotated.x, 1e-5);
    try std.testing.expectApproxEqAbs(expected_rotated.y, nlerp_rotated.y, 1e-5);
    try std.testing.expectApproxEqAbs(expected_rotated.z, nlerp_rotated.z, 1e-5);
}

test "Mat4.fromTRS matches scale-rotate-translate including zero and negative scales" {
    const translation = Vec3.init(3.0, -2.0, 5.0);
    const rotation = Quaternion.fromAxisAngle(Vec3.init(1.0, 2.0, -1.0), 1.1);
    const scale = Vec3.init(-2.0, 0.0, 3.5);
    const matrix = Mat4.fromTRS(translation, rotation, scale);

    const point = Vec3.init(1.5, 4.0, -2.0);
    const scaled = Vec3.init(point.x * scale.x, point.y * scale.y, point.z * scale.z);
    const expected = rotation.rotateVector(scaled).add(translation);
    const actual = matrix.mulVec4(.{ point.x, point.y, point.z, 1.0 });

    try std.testing.expectApproxEqAbs(expected.x, actual[0], 1e-5);
    try std.testing.expectApproxEqAbs(expected.y, actual[1], 1e-5);
    try std.testing.expectApproxEqAbs(expected.z, actual[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), actual[3], 1e-6);

    const flat = [16]f32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 16,
    };
    const unpacked = Mat4.fromColumnMajorArray(flat);
    try std.testing.expectEqual(@as(f32, 6.0), unpacked.columns[1][1]);
    try std.testing.expectEqual(@as(f32, 15.0), unpacked.columns[3][2]);
}
