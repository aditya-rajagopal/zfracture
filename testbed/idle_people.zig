//! People who stand around breathing, shared by the 3D testbeds. Their body and their idle clip
//! come from separate files made for bodies of different proportions.

const std = @import("std");
const assert = std.debug.assert;

const fr = @import("fracture");
const Mat4 = fr.math.Mat4;
const animation = fr.animation;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;

pub const people_count_max: u32 = 4;
/// Makes the body about 2 m tall.
pub const person_model_scale: f32 = 0.65;

const PersonLayer = enum { body };
const PersonAnimator = animation.Animator(PersonLayer);

pub const PersonAssets = struct {
    model: Renderer.SkinnedModelHandle,
    skeleton: animation.SkeletonHandle,
    idle_clip: animation.ClipHandle,
};

pub fn loadPersonAssets(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    animation_store: *animation.AnimationStore,
) !PersonAssets {
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    const body_path = "assets/mesh/character-large.glb";
    const body_document = try parseGLB(io, scratch, body_path);
    const skeleton = try animation_store.loadSkeletonFromGLB(&body_document, scratch, .{});
    const model = try renderer.loadSkinnedGLBDocument(gpa, &body_document, body_path, .{});
    assert(renderer.skinnedModelJointCount(model) == animation_store.skeletonJointCount(skeleton));

    const clip_document = try parseGLB(io, scratch, "assets/mesh/idle.glb");
    const clips = try animation_store.loadClipsFromGLB(
        &clip_document,
        skeleton,
        .by_name_retargeted,
        scratch,
    );
    const idle_clip = animation_store.findClip(clips, "Idle") orelse return error.MissingIdleClip;
    assert(animation_store.clipDuration(idle_clip) > 0.0);
    return .{ .model = model, .skeleton = skeleton, .idle_clip = idle_clip };
}

fn parseGLB(io: std.Io, scratch: std.mem.Allocator, path: []const u8) !fr.glb.Document {
    assert(path.len > 0);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to parse GLB {s}: {s}", .{ path, message });
    };
    return fr.glb.fromFile(file, io, scratch, &diagnostic, .default);
}

pub const IdlePeople = struct {
    animators: [people_count_max]PersonAnimator,
    count: u32,
    joint_count: u32,
    poses: animation.PoseStorage,
    workspace: animation.PoseWorkspace,

    pub fn init(
        gpa: std.mem.Allocator,
        store: *const animation.AnimationStore,
        assets: PersonAssets,
        count: u32,
    ) !IdlePeople {
        assert(count > 0);
        assert(count <= people_count_max);

        const node_count = store.skeletonNodeCount(assets.skeleton);
        const joint_count = store.skeletonJointCount(assets.skeleton);
        assert(joint_count <= Renderer.skin_joint_count_max);
        var poses = try animation.PoseStorage.init(gpa, count, node_count);
        errdefer poses.deinit(gpa);
        const workspace = try animation.PoseWorkspace.init(gpa, node_count);

        var animators: [people_count_max]PersonAnimator = undefined;
        for (&animators, 0..) |*animator, index| {
            animator.* = PersonAnimator.init(assets.skeleton);
            // Nobody breathes in step with anybody else.
            const step: f32 = @floatFromInt(index);
            animator.play(.body, assets.idle_clip, .{
                .speed = 0.85 + 0.05 * step,
                .start_phase = .{ .normalized = @mod(step * 0.38, 1.0) },
            });
        }
        return .{
            .animators = animators,
            .count = count,
            .joint_count = joint_count,
            .poses = poses,
            .workspace = workspace,
        };
    }

    pub fn deinit(self: *IdlePeople, gpa: std.mem.Allocator) void {
        assert(self.count > 0);
        self.workspace.deinit(gpa);
        self.poses.deinit(gpa);
        self.* = undefined;
    }

    pub fn update(
        self: *IdlePeople,
        store: *const animation.AnimationStore,
        delta_seconds: f32,
    ) void {
        assert(std.math.isFinite(delta_seconds));
        assert(delta_seconds >= 0.0);
        for (self.animators[0..@as(usize, self.count)]) |*animator| {
            _ = animator.update(store, delta_seconds);
        }
    }

    /// Submits the current pose of one person, for `CommandBuffer3D.pushSkinnedModel`.
    pub fn pushSkinPose(
        self: *IdlePeople,
        store: *const animation.AnimationStore,
        command_buffer: *Renderer.CommandBuffer3D,
        person_index: u32,
    ) Renderer.SkinHandle {
        assert(person_index < self.count);
        var skin_matrices: [Renderer.skin_joint_count_max]Mat4 = undefined;
        const active_matrices = skin_matrices[0..@as(usize, self.joint_count)];
        self.animators[@as(usize, person_index)].evaluate(
            store,
            &self.workspace,
            self.poses.pose(person_index),
            active_matrices,
        );
        return command_buffer.pushSkinPose(active_matrices);
    }
};
