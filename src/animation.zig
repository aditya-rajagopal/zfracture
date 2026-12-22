//! Skeletal animation loading, dead-blended pose transitions, and forward kinematics.
//!
//! Lifetimes and memory expectations are explicit across five tiers:
//! - `AnimationStore`: preallocated with a long-lived `gpa` (`permanent_allocator` or
//!   `page_allocator`) and kept until `deinit(gpa)`. Create permanent skeletons, clips, and masks
//!   before taking `base_mark = try store.mark()`, then nest marks (e.g. `zone_mark`, `room_mark`)
//!   and call `store.rewind(mark)` or `store.reset()` to reuse backing slices with zero heap
//!   allocations.
//! - Load-time `scratch_arena`: temporary work buffer used only inside `load*FromGLB`. Every
//!   allocation from it is dead as soon as the load call returns and may be reset immediately.
//! - `PoseStorage` / `PoseView`: preallocated flat SoA storage (`skeletons`,
//!   `previous_delta_seconds`, `current`, `previous`, `snapshot`, `snapshot_velocity`) indexed by
//!   a plain `u32` slot on each entity so entity structs hold zero pointers. Pass
//!   `poses.pose(slot)` (`PoseView`) to `Animator.evaluate`; a fresh `Animator` initializes its
//!   slot on its first evaluation (`resetSlot` and `clear` stay available for explicit resets).
//! - `PoseWorkspace`: reusable per-thread scratch slices overwritten in place by each
//!   `Animator.evaluate` call; reuse one workspace across every animated entity on that thread.
//!   After `evaluate` / `computeSkinMatrices`, `workspace.globalMatrix(node_index)` holds the
//!   model-space transforms for sockets until the next entity overwrites the workspace.
//! - `out_skin_matrices`: caller-owned output slice (`joint_count` matrices) written sequentially
//!   by `evaluate` / `computeSkinMatrices`; keep it alive only until copied/submitted for the
//!   current frame.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const glb = @import("stdx/glb.zig");
const math = @import("math.zig");
const Vec3 = math.Vec3;
const Quaternion = math.Quaternion;
const Mat4 = math.Mat4;

pub const node_count_max: u32 = 256;
pub const joint_count_max: u32 = 256;
pub const layer_count_max: u32 = 8;
/// Clips one layer can blend at a shared phase: two directions times two gaits covers bilinear
/// directional locomotion.
pub const sync_clip_count_max: u32 = 4;
pub const mark_depth_max: u32 = 16;

pub const BoneMask = std.StaticBitSet(node_count_max);

pub const Error = error{
    OutOfMemory,
    StoreFull,
    MarkStackFull,
    SkinIndexOutOfRange,
    InvalidSkeleton,
    InvalidAnimationData,
    AnimatedMatrixNode,
    DuplicateAnimationChannel,
    JointNotFound,
    RootMotionNodeNotFound,
    RootMotionNodeInvalid,
    RootMotionAncestorAnimated,
} || glb.Error;

fn packHandleRaw(slot_index: u32, slot_generation: u32) u64 {
    assert(slot_generation > 0);
    const raw: u64 = (@as(u64, slot_generation) << 32) | @as(u64, slot_index);
    assert(raw != 0);
    return raw;
}

fn unpackSlotIndex(raw: u64) u32 {
    assert(raw != 0);
    return @truncate(raw);
}

fn unpackGeneration(raw: u64) u32 {
    assert(raw != 0);
    return @truncate(raw >> 32);
}

fn GenerationalHandle(comptime Tag: type) type {
    return enum(u64) {
        none = 0,
        _,

        const Self = @This();
        comptime {
            _ = Tag;
        }

        pub fn pack(slot_index: u32, slot_generation: u32) Self {
            return @fromBackingInt(packHandleRaw(slot_index, slot_generation));
        }

        pub fn slotIndex(self: Self) u32 {
            return unpackSlotIndex(@backingInt(self));
        }

        pub fn generation(self: Self) u32 {
            return unpackGeneration(@backingInt(self));
        }
    };
}

/// Generational handle (`generation << 32 | slot_index`) to a skeleton in `AnimationStore`.
/// Valid generations start at `1`, so `.none == 0` never collides with slot `0`.
pub const SkeletonHandle = GenerationalHandle(struct {});

/// Generational handle (`generation << 32 | slot_index`) to an animation clip in `AnimationStore`.
pub const ClipHandle = GenerationalHandle(struct {});

/// Generational handle to a bone mask in `AnimationStore`. `.all` selects every skeleton node.
pub const MaskHandle = enum(u64) {
    all = 0,
    _,

    pub fn pack(slot_index: u32, slot_generation: u32) MaskHandle {
        return @fromBackingInt(packHandleRaw(slot_index, slot_generation));
    }

    pub fn slotIndex(self: MaskHandle) u32 {
        return unpackSlotIndex(@backingInt(self));
    }

    pub fn generation(self: MaskHandle) u32 {
        return unpackGeneration(@backingInt(self));
    }
};

/// Contiguous batch of clips loaded onto a single skeleton. Resolve handles via
/// `AnimationStore.clipAt` or `AnimationStore.findClip`.
pub const ClipRange = struct {
    skeleton: SkeletonHandle = .none,
    first_slot: u32 = 0,
    count: u32 = 0,
};

pub const LoadedAnimationSet = struct {
    skeleton: SkeletonHandle,
    clips: ClipRange,
};

pub const ChannelMatchMode = enum {
    /// Matches animation channels by glTF node index (clips bundled in the same `.glb`).
    by_node_index,
    /// Matches animation channels by glTF node name (clips in a separate animation `.glb`).
    by_name,
    /// Like `by_name`, for clips made on a body with other proportions. Both files need the same
    /// joint names and bone axes, and the clip file's nodes must hold its rest pose. Rotations stay
    /// as authored. Translations count as offsets from that rest pose, scaled to the skeleton's own
    /// bones, so every bone keeps its length and hips bob in proportion.
    by_name_retargeted,
};

pub const SkeletonLoadOptions = struct {
    skin_index: u32 = 0,
    /// Name of the node whose animated translation and rotation are character travel (the
    /// ground-projection root bone). Clips played with `extract_root_motion` strip this node back
    /// to rest and report its motion from `Animator.update`. `null` disables root motion for the
    /// skeleton. Authoring rules, because deltas are measured on this node alone:
    /// - Keep bob and sway on the hips: everything on this node is treated as travel.
    /// - Leave its ancestors unanimated: clips that animate them fail to load with
    ///   `error.RootMotionAncestorAnimated`.
    /// - Keep its scale constant: root motion carries no scale and ignores animated scale.
    root_motion_node: ?[]const u8 = null,
};

pub const GLBLoadOptions = struct {
    skin_index: u32 = 0,
    match_mode: ChannelMatchMode = .by_node_index,
    /// See `SkeletonLoadOptions.root_motion_node`.
    root_motion_node: ?[]const u8 = null,
};

pub const BlendMode = enum {
    override,
    additive,
};

pub const AdditiveReference = enum {
    skeleton_rest,
    clip_first_frame,
};

pub const StartPhase = union(enum) {
    /// Start at the beginning of the clip (`t = 0`).
    zero,
    /// Copy the outgoing clip's normalized `[0, 1]` phase on this layer (ideal for `Walk <-> Run`).
    /// Content rule: assumes outgoing and incoming cycles are phase-aligned (for example both
    /// clips start on the same footfall).
    match_layer,
    /// Start at an explicit normalized phase in `[0, 1]`.
    normalized: f32,
};

/// Persistent structural settings for an `Animator` layer, configured once via
/// `Animator.configureLayer` and preserved across `play`, `stopLayer`, and one-shot completion.
pub const LayerConfig = struct {
    mask: MaskHandle = .all,
    blend_mode: BlendMode = .override,
    additive_reference: AdditiveReference = .skeleton_rest,
};

/// Per-play playback parameters passed to `Animator.play`.
pub const PlayOptions = struct {
    loop: bool = true,
    speed: f32 = 1.0,
    weight: f32 = 1.0,
    /// For `.override` layers (and active `.additive` layers swapping clips at `weight > 0`):
    /// duration of the masked dead-blend transition from the previous rendered pose (carrying
    /// outgoing joint velocity with exponential decay).
    /// For `.additive` layers starting from `weight == 0`: duration of the weight ramp.
    transition_seconds: f32 = 0.0,
    /// For non-looping clips, begins exiting this many seconds before the clip ends:
    /// `.override` layers trigger a masked dead-blend exit while keeping the clip clock ticking
    /// for late `didCross*` events until completion; `.additive` layers ramp weight down to `0`.
    blend_out_seconds: f32 = 0.0,
    /// Initial playback phase for the incoming clip (use `.match_layer` for synced `Walk <-> Run`).
    start_phase: StartPhase = .zero,
    /// When false, calling `play` with the currently active unfinished clip keeps its playback
    /// phase while updating `speed`, `loop`, `weight`, `blend_out_seconds`, and
    /// `extract_root_motion`.
    restart: bool = false,
    /// Strips the skeleton's root motion node back to rest in the sampled pose and reports its
    /// travel from `Animator.update` instead. Only `.override` layers produce root motion, and the
    /// skeleton must be loaded with `SkeletonLoadOptions.root_motion_node`.
    /// Root motion follows the live layers, not the dead-blend transition: a `play` or
    /// `stopLayer` with `transition_seconds > 0` switches travel to the incoming state at once
    /// while the pose is still easing (Run -> Idle stops travel immediately). Smooth the
    /// character's velocity in gameplay code when that matters.
    extract_root_motion: bool = false,
};

/// One weighted clip of a synced layer (`Animator.playSynced` / `setSyncEntries`). Weights are
/// relative: the layer normalizes them to sum to `1`, and zero-weight entries are skipped.
pub const SyncEntry = struct {
    clip: ClipHandle,
    weight: f32,
};

pub const SyncEntriesOptions = struct {
    /// `0` keeps blending continuously (the usual per-tick weight change). Use a short masked
    /// dead blend for discontinuous swaps, such as flipping forward clips for backward clips when
    /// the movement direction crosses the side.
    transition_seconds: f32 = 0.0,
};

/// Node-local TRS transform for skeletal animation. Unlike `math.Transform`, any finite scale
/// (including zero for hidden bones or negative scale on mirrored rigs) is allowed.
pub const LocalTransform = struct {
    translation: Vec3 = Vec3.zero,
    rotation: Quaternion = Quaternion.identity,
    scale: Vec3 = Vec3.one,

    pub const identity: LocalTransform = .{};

    pub fn init(translation: Vec3, rotation: Quaternion, scale: Vec3) LocalTransform {
        assert(std.math.isFinite(translation.x));
        assert(std.math.isFinite(translation.y));
        assert(std.math.isFinite(translation.z));
        assert(std.math.isFinite(scale.x));
        assert(std.math.isFinite(scale.y));
        assert(std.math.isFinite(scale.z));
        return .{
            .translation = translation,
            .rotation = rotation.normalize(),
            .scale = scale,
        };
    }

    /// Blends two local transforms using `Vec3.lerp` and shortest-arc `Quaternion.nlerp`.
    pub fn lerp(from: LocalTransform, to: LocalTransform, weight: f32) LocalTransform {
        assert(weight >= 0.0);
        assert(weight <= 1.0);
        return .{
            .translation = Vec3.lerp(from.translation, to.translation, weight),
            .rotation = Quaternion.nlerp(from.rotation, to.rotation, weight),
            .scale = Vec3.lerp(from.scale, to.scale, weight),
        };
    }

    pub fn toMat4(self: LocalTransform) Mat4 {
        return Mat4.fromTRS(self.translation, self.rotation, self.scale);
    }
};

/// Per-node local velocity captured at transition start for Daniel Holden's dead blending.
pub const NodeVelocity = struct {
    translation: Vec3 = Vec3.zero,
    /// Rotation vector (unit axis * radians/second).
    angular: Vec3 = Vec3.zero,
    scale: Vec3 = Vec3.zero,
};

/// Rigid character travel covered by one `Animator.update`, expressed in the character's model
/// space as it stood at the start of the tick. Apply it on the right of the entity transform:
/// `position += rotation.rotateVector(delta.translation)`, then
/// `rotation = rotation.mul(delta.rotation)`.
pub const RootMotionDelta = struct {
    translation: Vec3 = Vec3.zero,
    rotation: Quaternion = Quaternion.identity,

    pub const identity: RootMotionDelta = .{};
};

pub const Joint = struct {
    /// Index into the skeleton's topologically sorted node arrays.
    node_index: u16,
    inverse_bind_matrix: Mat4,
};

pub const AnimationStoreConfig = struct {
    skeleton_capacity: u32 = 32,
    node_capacity: u32 = 2048,
    fixed_matrix_capacity: u32 = 64,
    joint_capacity: u32 = 2048,
    clip_capacity: u32 = 256,
    track_capacity: u32 = 8192,
    time_track_capacity: u32 = 512,
    timestamp_capacity: u32 = 32_768,
    vec3_key_capacity: u32 = 131_072,
    quaternion_key_capacity: u32 = 131_072,
    mask_capacity: u32 = 64,
    name_byte_capacity: u32 = 32_768,
};

const PoolCounts = struct {
    skeleton_count: u32 = 0,
    node_count: u32 = 0,
    fixed_matrix_count: u32 = 0,
    joint_count: u32 = 0,
    clip_count: u32 = 0,
    track_count: u32 = 0,
    time_track_count: u32 = 0,
    timestamp_count: u32 = 0,
    vec3_key_count: u32 = 0,
    quaternion_key_count: u32 = 0,
    mask_count: u32 = 0,
    name_byte_count: u32 = 0,
};

/// Stack-validated snapshot of `AnimationStore` high-water counts for nested `rewind()` calls
/// (for example permanent -> zone -> room). `rewind(mark)` pops `mark` and every deeper mark
/// (keeping all earlier marks valid), so `mark()` on enter + `rewind()` on exit never leaks slots.
pub const StoreMark = struct {
    id: u64 = 0,
    depth: u32 = 0,
    counts: PoolCounts = .{},
};

const fixed_matrix_none: u32 = std.math.maxInt(u32);
const root_motion_node_none: u16 = std.math.maxInt(u16);
const root_track_none: u16 = std.math.maxInt(u16);

const NameSpan = struct {
    offset: u32,
    length: u16,
};

const SkeletonRecord = struct {
    first_node: u32,
    node_count: u16,
    first_joint: u32,
    joint_count: u16,
    root_motion_node: u16 = root_motion_node_none,
    // Rest model-space frame of the root motion node as uniform scale, rotation, and translation.
    // Root deltas are measured in the node's parent space and conjugated by this frame so the
    // game receives them in model space regardless of fixed ancestor nodes (axis fixups, unit
    // scale).
    root_motion_rest_rotation: Quaternion = Quaternion.identity,
    root_motion_rest_translation: Vec3 = Vec3.zero,
    root_motion_rest_scale: f32 = 1.0,
};

const ClipRecord = struct {
    skeleton: SkeletonHandle,
    name_offset: u32,
    name_length: u16,
    start_time_seconds: f32,
    duration_seconds: f32,
    first_track: u32,
    track_count: u16,
    first_time_track: u32,
    time_track_count: u16,
    // Index relative to `first_track` of the root motion node's track, cached at load so root
    // sampling skips the track scan. `root_track_none` when the clip leaves the root at rest.
    root_track_index: u16 = root_track_none,
};

/// Translation plus rotation without scale, composed in column-vector order like `Mat4`.
const RigidTransform = struct {
    translation: Vec3 = Vec3.zero,
    rotation: Quaternion = Quaternion.identity,

    const identity: RigidTransform = .{};

    /// Returns the transform that applies `second` first and then `first`.
    fn compose(first: RigidTransform, second: RigidTransform) RigidTransform {
        return .{
            .translation = first.translation.add(first.rotation.rotateVector(second.translation)),
            .rotation = first.rotation.mul(second.rotation).normalize(),
        };
    }

    fn inverse(self: RigidTransform) RigidTransform {
        const inverse_rotation = self.rotation.conjugate();
        return .{
            .translation = inverse_rotation.rotateVector(self.translation).negate(),
            .rotation = inverse_rotation,
        };
    }

    /// Relative transform carrying `from` onto `to`, expressed in the frame of `from`.
    fn between(from: RigidTransform, to: RigidTransform) RigidTransform {
        return from.inverse().compose(to);
    }

    /// Composes `self` with itself `count` times by binary exponentiation, so a tick that wraps a
    /// looping clip many times stays `O(log count)`.
    fn power(self: RigidTransform, count: u32) RigidTransform {
        var result = RigidTransform.identity;
        var base = self;
        var remaining = count;
        while (remaining > 0) : (remaining >>= 1) {
            if ((remaining & 1) != 0) result = result.compose(base);
            base = base.compose(base);
        }
        return result;
    }
};

/// Carries translation keys authored on one rest pose over to another.
const TranslationRemap = struct {
    source_rest: Vec3 = Vec3.zero,
    target_rest: Vec3 = Vec3.zero,
    scale: f32 = 1.0,

    const identity: TranslationRemap = .{};

    fn between(source_rest: Vec3, target_rest: Vec3) TranslationRemap {
        const source_length = source_rest.length();
        const target_length = target_rest.length();
        assert(std.math.isFinite(source_length));
        assert(std.math.isFinite(target_length));

        // A node that rests on its parent has no length to compare, as a root bone on the ground:
        // its travel stays as authored.
        const length_min: f32 = 1e-3;
        const is_comparable = source_length > length_min and target_length > length_min;
        return .{
            .source_rest = source_rest,
            .target_rest = target_rest,
            .scale = if (is_comparable) target_length / source_length else 1.0,
        };
    }

    /// Scales the distance from rest, so a key at rest lands on the other rest pose exactly.
    /// Loading drops tracks that never leave rest, and compares with a tolerance far below the
    /// rounding error of a skeleton in centimeters.
    fn applyToPoint(self: TranslationRemap, point: Vec3) Vec3 {
        return self.target_rest.add(point.sub(self.source_rest).scale(self.scale));
    }

    fn applyToTangent(self: TranslationRemap, tangent: Vec3) Vec3 {
        return tangent.scale(self.scale);
    }
};

const TimeTrack = struct {
    first_timestamp: u32,
    count: u32,
};

const SampledChannel = struct {
    time_track_index: u16,
    first_key: u32,
    interpolation: glb.Interpolation,
};

const Vec3Channel = union(enum) {
    constant: Vec3,
    sampled: SampledChannel,
};

const QuaternionChannel = union(enum) {
    constant: Quaternion,
    sampled: SampledChannel,
};

const NodeTracks = struct {
    node_index: u16,
    translation: ?Vec3Channel,
    rotation: ?QuaternionChannel,
    scale: ?Vec3Channel,
};

const MaskRecord = struct {
    skeleton: SkeletonHandle,
    bits: BoneMask,
};

const ValidatedTimeline = struct {
    accessor_index: u32,
    min_time: f32,
    max_time: f32,
    time_track_index: ?u16,
};

/// Preallocated flat SoA pool storing all skeletons, clips, deduplicated keyframe data, and
/// masks. Owns its backing slices until `deinit(gpa)`.
///
/// Create permanent skeletons, clips, and masks (such as the player rig and its upper-body mask)
/// before taking `base_mark = store.mark()`. Nested marks (up to `mark_depth_max`) support
/// hierarchical lifecycles such as permanent -> zone -> room via `store.rewind(mark)`.
pub const AnimationStore = struct {
    mark_ids: [mark_depth_max]u64 = @splat(0),
    mark_count: u32 = 0,
    next_mark_id: u64 = 1,

    skeletons: []SkeletonRecord,
    skeleton_generations: []u32,
    skeleton_count: u32 = 0,

    // Hot per-node arrays laid out SoA so `resetPose` is a single `@memcpy` and FK reads tightly.
    rest_poses: []LocalTransform,
    node_parents: []?u16,
    node_fixed_matrices: []u32,
    // Cold per-node metadata used only for loading and name/socket lookup.
    node_gltf_indices: []u32,
    node_names: []NameSpan,
    node_count: u32 = 0,

    fixed_matrices: []Mat4,
    fixed_matrix_count: u32 = 0,

    joints: []Joint,
    joint_count: u32 = 0,

    clips: []ClipRecord,
    clip_generations: []u32,
    clip_count: u32 = 0,

    tracks: []NodeTracks,
    track_count: u32 = 0,

    time_tracks: []TimeTrack,
    time_track_count: u32 = 0,

    timestamps: []f32,
    timestamp_count: u32 = 0,

    vec3_keys: []Vec3,
    vec3_key_count: u32 = 0,

    quaternion_keys: []Quaternion,
    quaternion_key_count: u32 = 0,

    masks: []MaskRecord,
    mask_generations: []u32,
    mask_count: u32 = 0,

    name_bytes: []u8,
    name_byte_count: u32 = 0,

    /// Allocates all pool slices upfront from `gpa`. `gpa` must outlive the store until
    /// `deinit(gpa)` is called (or use a permanent arena and omit `deinit`).
    pub fn init(gpa: Allocator, config: AnimationStoreConfig) Allocator.Error!AnimationStore {
        assert(config.skeleton_capacity > 0);
        assert(config.node_capacity > 0);
        assert(config.joint_capacity > 0);

        const skeletons = try gpa.alloc(SkeletonRecord, @as(usize, config.skeleton_capacity));
        errdefer gpa.free(skeletons);

        const skeleton_generations = try gpa.alloc(u32, @as(usize, config.skeleton_capacity));
        errdefer gpa.free(skeleton_generations);
        @memset(skeleton_generations, 1);

        const rest_poses = try gpa.alloc(LocalTransform, @as(usize, config.node_capacity));
        errdefer gpa.free(rest_poses);

        const node_parents = try gpa.alloc(?u16, @as(usize, config.node_capacity));
        errdefer gpa.free(node_parents);

        const node_fixed_matrices = try gpa.alloc(u32, @as(usize, config.node_capacity));
        errdefer gpa.free(node_fixed_matrices);

        const node_gltf_indices = try gpa.alloc(u32, @as(usize, config.node_capacity));
        errdefer gpa.free(node_gltf_indices);

        const node_names = try gpa.alloc(NameSpan, @as(usize, config.node_capacity));
        errdefer gpa.free(node_names);

        const fixed_matrices = try gpa.alloc(Mat4, @as(usize, config.fixed_matrix_capacity));
        errdefer gpa.free(fixed_matrices);

        const joints = try gpa.alloc(Joint, @as(usize, config.joint_capacity));
        errdefer gpa.free(joints);

        const clips = try gpa.alloc(ClipRecord, @as(usize, config.clip_capacity));
        errdefer gpa.free(clips);

        const clip_generations = try gpa.alloc(u32, @as(usize, config.clip_capacity));
        errdefer gpa.free(clip_generations);
        @memset(clip_generations, 1);

        const tracks = try gpa.alloc(NodeTracks, @as(usize, config.track_capacity));
        errdefer gpa.free(tracks);

        const time_tracks = try gpa.alloc(TimeTrack, @as(usize, config.time_track_capacity));
        errdefer gpa.free(time_tracks);

        const timestamps = try gpa.alloc(f32, @as(usize, config.timestamp_capacity));
        errdefer gpa.free(timestamps);

        const vec3_keys = try gpa.alloc(Vec3, @as(usize, config.vec3_key_capacity));
        errdefer gpa.free(vec3_keys);

        const quaternion_keys = try gpa.alloc(
            Quaternion,
            @as(usize, config.quaternion_key_capacity),
        );
        errdefer gpa.free(quaternion_keys);

        const masks = try gpa.alloc(MaskRecord, @as(usize, config.mask_capacity));
        errdefer gpa.free(masks);

        const mask_generations = try gpa.alloc(u32, @as(usize, config.mask_capacity));
        errdefer gpa.free(mask_generations);
        @memset(mask_generations, 1);

        const name_bytes = try gpa.alloc(u8, @as(usize, config.name_byte_capacity));
        errdefer gpa.free(name_bytes);

        return .{
            .skeletons = skeletons,
            .skeleton_generations = skeleton_generations,
            .rest_poses = rest_poses,
            .node_parents = node_parents,
            .node_fixed_matrices = node_fixed_matrices,
            .node_gltf_indices = node_gltf_indices,
            .node_names = node_names,
            .fixed_matrices = fixed_matrices,
            .joints = joints,
            .clips = clips,
            .clip_generations = clip_generations,
            .tracks = tracks,
            .time_tracks = time_tracks,
            .timestamps = timestamps,
            .vec3_keys = vec3_keys,
            .quaternion_keys = quaternion_keys,
            .masks = masks,
            .mask_generations = mask_generations,
            .name_bytes = name_bytes,
        };
    }

    pub fn deinit(self: *AnimationStore, gpa: Allocator) void {
        gpa.free(self.name_bytes);
        gpa.free(self.mask_generations);
        gpa.free(self.masks);
        gpa.free(self.quaternion_keys);
        gpa.free(self.vec3_keys);
        gpa.free(self.timestamps);
        gpa.free(self.time_tracks);
        gpa.free(self.tracks);
        gpa.free(self.clip_generations);
        gpa.free(self.clips);
        gpa.free(self.joints);
        gpa.free(self.fixed_matrices);
        gpa.free(self.node_names);
        gpa.free(self.node_gltf_indices);
        gpa.free(self.node_fixed_matrices);
        gpa.free(self.node_parents);
        gpa.free(self.rest_poses);
        gpa.free(self.skeleton_generations);
        gpa.free(self.skeletons);
        self.* = undefined;
    }

    /// Pushes a nested mark onto the store's bounded mark stack (`mark_depth_max`), returning
    /// `error.MarkStackFull` if all slots are occupied. Create permanent skeletons, clips, and
    /// masks before taking the first mark. Pair every `mark()` with `rewind()` (or `reset()`).
    pub fn mark(self: *AnimationStore) error{MarkStackFull}!StoreMark {
        if (self.mark_count >= mark_depth_max) return error.MarkStackFull;
        const mark_id = self.next_mark_id;
        self.next_mark_id +%= 1;
        if (self.next_mark_id == 0) self.next_mark_id = 1;

        const depth = self.mark_count;
        self.mark_ids[@as(usize, depth)] = mark_id;
        self.mark_count += 1;
        return .{
            .id = mark_id,
            .depth = depth,
            .counts = self.countsSnapshot(),
        };
    }

    pub fn isMarkValid(self: *const AnimationStore, saved: StoreMark) bool {
        if (saved.id == 0 or saved.depth >= self.mark_count) return false;
        if (self.mark_ids[@as(usize, saved.depth)] != saved.id) return false;
        return self.countsAtLeast(saved.counts);
    }

    /// Rewinds the pool to `saved`, bumping generations on freed handle slots and popping `saved`
    /// along with any deeper nested marks (earlier marks remain valid). Panics on an invalid mark
    /// when `std.debug.runtime_safety` is enabled (`Debug`/`ReleaseSafe`) and degrades to a safe
    /// no-op in unsafe release builds (`ReleaseFast`/`ReleaseSmall`).
    pub fn rewind(self: *AnimationStore, saved: StoreMark) void {
        if (!self.isMarkValid(saved)) {
            if (std.debug.runtime_safety) @panic("Invalid AnimationStore mark passed to rewind");
            return;
        }

        self.rollback(saved.counts);
        self.mark_count = saved.depth;
    }

    /// Clears all stored assets, bumps generations on every active slot, and invalidates all
    /// previously taken `StoreMark`s.
    pub fn reset(self: *AnimationStore) void {
        self.rollback(.{});
        self.mark_count = 0;
    }

    fn countsSnapshot(self: *const AnimationStore) PoolCounts {
        return .{
            .skeleton_count = self.skeleton_count,
            .node_count = self.node_count,
            .fixed_matrix_count = self.fixed_matrix_count,
            .joint_count = self.joint_count,
            .clip_count = self.clip_count,
            .track_count = self.track_count,
            .time_track_count = self.time_track_count,
            .timestamp_count = self.timestamp_count,
            .vec3_key_count = self.vec3_key_count,
            .quaternion_key_count = self.quaternion_key_count,
            .mask_count = self.mask_count,
            .name_byte_count = self.name_byte_count,
        };
    }

    fn countsAtLeast(self: *const AnimationStore, saved: PoolCounts) bool {
        return saved.skeleton_count <= self.skeleton_count and
            saved.node_count <= self.node_count and
            saved.fixed_matrix_count <= self.fixed_matrix_count and
            saved.joint_count <= self.joint_count and
            saved.clip_count <= self.clip_count and
            saved.track_count <= self.track_count and
            saved.time_track_count <= self.time_track_count and
            saved.timestamp_count <= self.timestamp_count and
            saved.vec3_key_count <= self.vec3_key_count and
            saved.quaternion_key_count <= self.quaternion_key_count and
            saved.mask_count <= self.mask_count and
            saved.name_byte_count <= self.name_byte_count;
    }

    /// Internal rollback for failed loads: restores counts and bumps generations on any
    /// partially committed slots without touching the user mark stack.
    fn rollback(self: *AnimationStore, saved: PoolCounts) void {
        assert(self.countsAtLeast(saved));
        bumpGenerations(self.skeleton_generations, saved.skeleton_count, self.skeleton_count);
        bumpGenerations(self.clip_generations, saved.clip_count, self.clip_count);
        bumpGenerations(self.mask_generations, saved.mask_count, self.mask_count);

        self.skeleton_count = saved.skeleton_count;
        self.node_count = saved.node_count;
        self.fixed_matrix_count = saved.fixed_matrix_count;
        self.joint_count = saved.joint_count;
        self.clip_count = saved.clip_count;
        self.track_count = saved.track_count;
        self.time_track_count = saved.time_track_count;
        self.timestamp_count = saved.timestamp_count;
        self.vec3_key_count = saved.vec3_key_count;
        self.quaternion_key_count = saved.quaternion_key_count;
        self.mask_count = saved.mask_count;
        self.name_byte_count = saved.name_byte_count;
    }

    /// Loads one skin and all animations from a parsed `glb.Document` atomically.
    /// `scratch_arena` is used only for temporary tables during this call and may be reset
    /// immediately after it returns.
    pub fn loadFromGLB(
        self: *AnimationStore,
        document: *const glb.Document,
        scratch_arena: Allocator,
        options: GLBLoadOptions,
    ) Error!LoadedAnimationSet {
        const saved = self.countsSnapshot();
        errdefer self.rollback(saved);

        const skeleton = try self.loadSkeletonFromGLB(document, scratch_arena, .{
            .skin_index = options.skin_index,
            .root_motion_node = options.root_motion_node,
        });
        const clips = try self.loadClipsFromGLB(
            document,
            skeleton,
            options.match_mode,
            scratch_arena,
        );
        return .{ .skeleton = skeleton, .clips = clips };
    }

    /// Loads skin `options.skin_index` from `document` into the pool, including non-joint
    /// ancestor nodes (such as root scale/orientation nodes) sorted topologically
    /// parent-before-child while keeping `joints` in exact glTF `skin.joints` order. Set
    /// `options.root_motion_node` here when clips come from a separate file through
    /// `loadClipsFromGLB`, because clips cache the root track as they load.
    /// `scratch_arena` is discarded when this function returns.
    pub fn loadSkeletonFromGLB(
        self: *AnimationStore,
        document: *const glb.Document,
        scratch_arena: Allocator,
        options: SkeletonLoadOptions,
    ) Error!SkeletonHandle {
        const skin_index = options.skin_index;
        if (skin_index >= document.skins.len) return error.SkinIndexOutOfRange;
        if (self.skeleton_count >= self.skeletons.len) return error.StoreFull;

        const skin = document.skins[@as(usize, skin_index)];
        if (skin.joints.len == 0 or skin.joints.len > joint_count_max) {
            return error.InvalidSkeleton;
        }
        const gltf_node_count: u32 = std.math.cast(u32, document.nodes.len) orelse {
            return error.InvalidSkeleton;
        };
        if (gltf_node_count == 0) return error.InvalidSkeleton;

        const saved = self.countsSnapshot();
        errdefer self.rollback(saved);

        const parent_of = try scratch_arena.alloc(?u32, document.nodes.len);
        @memset(parent_of, null);
        for (document.nodes, 0..) |node, parent_index_usize| {
            const parent_index: u32 = @intCast(parent_index_usize);
            for (node.children) |child_index| {
                if (child_index >= gltf_node_count) return error.InvalidSkeleton;
                if (parent_of[@as(usize, child_index)] != null) return error.InvalidSkeleton;
                parent_of[@as(usize, child_index)] = parent_index;
            }
        }

        const needed = try scratch_arena.alloc(bool, document.nodes.len);
        @memset(needed, false);
        var needed_count: u32 = 0;
        for (skin.joints) |joint_gltf_node| {
            if (joint_gltf_node >= gltf_node_count) return error.InvalidSkeleton;
            var current: ?u32 = joint_gltf_node;
            var steps: u32 = 0;
            while (current) |gltf_node| : (steps += 1) {
                if (steps > gltf_node_count) return error.InvalidSkeleton;
                if (needed[@as(usize, gltf_node)]) break;
                needed[@as(usize, gltf_node)] = true;
                needed_count += 1;
                current = parent_of[@as(usize, gltf_node)];
            }
        }
        if (needed_count == 0 or needed_count > node_count_max) return error.InvalidSkeleton;

        if (needed_count > self.rest_poses.len - self.node_count) return error.StoreFull;
        const joint_count: u32 = @intCast(skin.joints.len);
        if (joint_count > self.joints.len - self.joint_count) return error.StoreFull;

        // Topological BFS starting from needed roots guarantees `parent_index < node_index` and
        // detects any cycle among needed nodes when `emitted_count != needed_count`.
        const queue = try scratch_arena.alloc(u32, @as(usize, needed_count));
        var queue_head: u32 = 0;
        var queue_tail: u32 = 0;
        for (0..@as(usize, gltf_node_count)) |node_index_usize| {
            if (!needed[node_index_usize]) continue;
            if (parent_of[node_index_usize] == null) {
                queue[@as(usize, queue_tail)] = @intCast(node_index_usize);
                queue_tail += 1;
            }
        }

        const gltf_to_skeleton_node = try scratch_arena.alloc(?u16, document.nodes.len);
        @memset(gltf_to_skeleton_node, null);

        const first_node = self.node_count;
        var emitted_count: u32 = 0;
        while (queue_head < queue_tail) {
            const gltf_node_index = queue[@as(usize, queue_head)];
            queue_head += 1;

            const skeleton_node_index: u16 = @intCast(emitted_count);
            const parent_index: ?u16 = if (parent_of[@as(usize, gltf_node_index)]) |parent_gltf|
                gltf_to_skeleton_node[@as(usize, parent_gltf)] orelse return error.InvalidSkeleton
            else
                null;
            if (parent_index) |parent| assert(parent < skeleton_node_index);

            const gltf_node = document.nodes[@as(usize, gltf_node_index)];
            const stored_name = try self.appendName(gltf_node.name orelse "");
            const target_slot: usize = @as(usize, first_node + emitted_count);

            switch (gltf_node.transform) {
                .trs => |trs| {
                    self.rest_poses[target_slot] = try convertTRSTransform(trs);
                    self.node_fixed_matrices[target_slot] = fixed_matrix_none;
                },
                .matrix => |values| {
                    for (values) |entry| if (!std.math.isFinite(entry)) {
                        return error.InvalidSkeleton;
                    };
                    if (self.fixed_matrix_count >= self.fixed_matrices.len) {
                        return error.StoreFull;
                    }
                    const matrix_slot = self.fixed_matrix_count;
                    self.fixed_matrices[@as(usize, matrix_slot)] = Mat4.fromColumnMajorArray(
                        values,
                    );
                    self.fixed_matrix_count += 1;
                    self.rest_poses[target_slot] = LocalTransform.identity;
                    self.node_fixed_matrices[target_slot] = matrix_slot;
                },
            }

            self.node_parents[target_slot] = parent_index;
            self.node_gltf_indices[target_slot] = gltf_node_index;
            self.node_names[target_slot] = stored_name;

            gltf_to_skeleton_node[@as(usize, gltf_node_index)] = skeleton_node_index;
            emitted_count += 1;

            for (gltf_node.children) |child_gltf_node| {
                if (!needed[@as(usize, child_gltf_node)]) continue;
                if (queue_tail >= needed_count) return error.InvalidSkeleton;
                queue[@as(usize, queue_tail)] = child_gltf_node;
                queue_tail += 1;
            }
        }
        if (emitted_count != needed_count) return error.InvalidSkeleton;
        self.node_count += emitted_count;

        const first_joint = self.joint_count;
        const direct_ibms: ?[]const [16]f32 = if (skin.inverse_bind_matrices) |accessor_index|
            document.accessorSlice(accessor_index, [16]f32)
        else
            null;

        for (skin.joints, 0..) |joint_gltf_node, joint_index_usize| {
            const skeleton_node_index = gltf_to_skeleton_node[@as(usize, joint_gltf_node)] orelse {
                return error.InvalidSkeleton;
            };
            const inverse_bind_matrix: Mat4 =
                if (skin.inverse_bind_matrices) |accessor_index| blk: {
                    const raw: [16]f32 = if (direct_ibms) |slice| slice_blk: {
                        const values = slice[joint_index_usize];
                        for (values) |entry| if (!std.math.isFinite(entry)) {
                            return error.InvalidSkeleton;
                        };
                        break :slice_blk values;
                    } else try document.readElement(
                        accessor_index,
                        [16]f32,
                        @intCast(joint_index_usize),
                        null,
                    );
                    break :blk Mat4.fromColumnMajorArray(raw);
                } else Mat4.identity;

            self.joints[@as(usize, first_joint) + joint_index_usize] = .{
                .node_index = skeleton_node_index,
                .inverse_bind_matrix = inverse_bind_matrix,
            };
        }
        self.joint_count += joint_count;

        const slot_index = self.skeleton_count;
        self.skeletons[@as(usize, slot_index)] = .{
            .first_node = first_node,
            .node_count = @intCast(emitted_count),
            .first_joint = first_joint,
            .joint_count = @intCast(joint_count),
        };
        self.skeleton_count += 1;

        const slot_generation = self.skeleton_generations[@as(usize, slot_index)];
        const skeleton = SkeletonHandle.pack(slot_index, slot_generation);
        if (options.root_motion_node) |root_motion_node_name| {
            try self.assignRootMotionNode(skeleton, root_motion_node_name);
        }
        return skeleton;
    }

    /// Loads all animation clips from `document` targeting `skeleton`. Clips are deduplicated:
    /// shared timestamp accessors are validated and stored once per clip, constant
    /// `.step`/`.linear` tracks fold to single values, and rest-matching constant tracks drop.
    /// `scratch_arena` is discarded when this function returns.
    pub fn loadClipsFromGLB(
        self: *AnimationStore,
        document: *const glb.Document,
        skeleton: SkeletonHandle,
        match_mode: ChannelMatchMode,
        scratch_arena: Allocator,
    ) Error!ClipRange {
        const skeleton_record = self.skeletonRecord(skeleton);
        const node_count: usize = @as(usize, skeleton_record.node_count);

        const animation_count: u32 = std.math.cast(u32, document.animations.len) orelse {
            return error.StoreFull;
        };
        if (animation_count > self.clips.len - self.clip_count) return error.StoreFull;

        const saved = self.countsSnapshot();
        errdefer self.rollback(saved);

        const first_clip_slot = self.clip_count;
        const staging = try scratch_arena.alloc(NodeTracks, node_count);
        const seen_paths = try scratch_arena.alloc(u8, node_count);
        var sampler_count_max: usize = 0;
        for (document.animations) |animation| {
            sampler_count_max = @max(sampler_count_max, animation.samplers.len);
        }
        const timeline_table = try scratch_arena.alloc(ValidatedTimeline, sampler_count_max);
        const root_motion_ancestors = self.rootMotionAncestorMask(skeleton_record);

        for (document.animations) |animation| {
            try self.loadSingleClipFromGLB(
                document,
                skeleton,
                skeleton_record,
                animation,
                match_mode,
                &root_motion_ancestors,
                staging,
                seen_paths,
                timeline_table,
            );
        }

        assert(self.clip_count == first_clip_slot + animation_count);
        return .{
            .skeleton = skeleton,
            .first_slot = first_clip_slot,
            .count = animation_count,
        };
    }

    /// Creates a bone mask selecting `root_joint_name` and all of its descendants in `skeleton`.
    /// Masks share the store's LIFO pool, so permanent masks must be created before `mark()`.
    pub fn createSubtreeMask(
        self: *AnimationStore,
        skeleton: SkeletonHandle,
        root_joint_name: []const u8,
    ) Error!MaskHandle {
        assert(root_joint_name.len > 0);
        if (self.mask_count >= self.masks.len) return error.StoreFull;

        const skeleton_record = self.skeletonRecord(skeleton);
        const root_node_index = self.findNode(skeleton, root_joint_name) orelse
            return error.JointNotFound;

        const parents = self.nodeParentsSlice(skeleton_record);
        var bits: BoneMask = .empty;
        bits.set(@as(usize, root_node_index));
        // Topological order (`parent_index < node_index`) marks the entire subtree in one pass.
        for (parents, 0..) |maybe_parent, node_index| {
            if (maybe_parent) |parent_index| {
                if (bits.isSet(@as(usize, parent_index))) {
                    bits.set(node_index);
                }
            }
        }

        return self.appendMask(skeleton, bits);
    }

    /// Creates a bone mask containing only the explicitly named joints in `skeleton`.
    /// Masks share the store's LIFO pool, so permanent masks must be created before `mark()`.
    pub fn createMaskFromNames(
        self: *AnimationStore,
        skeleton: SkeletonHandle,
        joint_names: []const []const u8,
    ) Error!MaskHandle {
        if (self.mask_count >= self.masks.len) return error.StoreFull;
        assert(self.isSkeletonValid(skeleton));

        var bits: BoneMask = .empty;
        for (joint_names) |joint_name| {
            const node_index = self.findNode(skeleton, joint_name) orelse
                return error.JointNotFound;
            bits.set(@as(usize, node_index));
        }

        return self.appendMask(skeleton, bits);
    }

    pub fn isSkeletonValid(self: *const AnimationStore, handle: SkeletonHandle) bool {
        if (handle == .none) return false;
        const slot = handle.slotIndex();
        if (slot >= self.skeleton_count) return false;
        return self.skeleton_generations[@as(usize, slot)] == handle.generation();
    }

    pub fn isClipValid(self: *const AnimationStore, handle: ClipHandle) bool {
        if (handle == .none) return false;
        const slot = handle.slotIndex();
        if (slot >= self.clip_count) return false;
        return self.clip_generations[@as(usize, slot)] == handle.generation();
    }

    pub fn isMaskValid(self: *const AnimationStore, handle: MaskHandle) bool {
        if (handle == .all) return true;
        const slot = handle.slotIndex();
        if (slot >= self.mask_count) return false;
        return self.mask_generations[@as(usize, slot)] == handle.generation();
    }

    pub fn skeletonNodeCount(self: *const AnimationStore, skeleton: SkeletonHandle) u32 {
        return self.skeletonRecord(skeleton).node_count;
    }

    pub fn skeletonJointCount(self: *const AnimationStore, skeleton: SkeletonHandle) u32 {
        return self.skeletonRecord(skeleton).joint_count;
    }

    pub fn skeletonNodeName(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        node_index: u32,
    ) []const u8 {
        const names = self.nodeNamesSlice(self.skeletonRecord(skeleton));
        assert(node_index < names.len);
        const span = names[@as(usize, node_index)];
        return self.nameSlice(span.offset, span.length);
    }

    /// Finds a skeleton node index by glTF node name (for sockets, procedural overrides, or
    /// masks). Linear scan — call once at load/init time and cache the returned `u16`.
    pub fn findNode(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        name: []const u8,
    ) ?u16 {
        if (name.len == 0) return null;
        const names = self.nodeNamesSlice(self.skeletonRecord(skeleton));
        for (names, 0..) |span, node_index| {
            if (span.length == 0) continue;
            if (std.mem.eql(u8, self.nameSlice(span.offset, span.length), name)) {
                return @intCast(node_index);
            }
        }
        return null;
    }

    pub fn clipSkeleton(self: *const AnimationStore, clip: ClipHandle) SkeletonHandle {
        return self.clipRecord(clip).skeleton;
    }

    pub fn clipStartTime(self: *const AnimationStore, clip: ClipHandle) f32 {
        return self.clipRecord(clip).start_time_seconds;
    }

    pub fn clipDuration(self: *const AnimationStore, clip: ClipHandle) f32 {
        return self.clipRecord(clip).duration_seconds;
    }

    pub fn clipName(self: *const AnimationStore, clip: ClipHandle) []const u8 {
        const record = self.clipRecord(clip);
        return self.nameSlice(record.name_offset, record.name_length);
    }

    pub fn clipAt(self: *const AnimationStore, range: ClipRange, index: u32) ClipHandle {
        assert(self.isSkeletonValid(range.skeleton));
        assert(index < range.count);
        const slot = range.first_slot + index;
        assert(slot < self.clip_count);
        assert(self.clips[@as(usize, slot)].skeleton == range.skeleton);
        return ClipHandle.pack(slot, self.clip_generations[@as(usize, slot)]);
    }

    pub fn findClip(self: *const AnimationStore, range: ClipRange, name: []const u8) ?ClipHandle {
        assert(self.isSkeletonValid(range.skeleton));
        assert(range.first_slot <= self.clip_count);
        assert(range.count <= self.clip_count - range.first_slot);

        for (0..@as(usize, range.count)) |offset| {
            const slot: u32 = range.first_slot + @as(u32, @intCast(offset));
            const record = self.clips[@as(usize, slot)];
            assert(record.skeleton == range.skeleton);
            if (std.mem.eql(u8, self.nameSlice(record.name_offset, record.name_length), name)) {
                return ClipHandle.pack(slot, self.clip_generations[@as(usize, slot)]);
            }
        }
        return null;
    }

    /// Scans all loaded clips for `skeleton` by name. Performs a linear string scan over the
    /// clip pool — call once at load/init time and cache the returned `ClipHandle`.
    pub fn findClipOnSkeleton(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        name: []const u8,
    ) ?ClipHandle {
        assert(self.isSkeletonValid(skeleton));
        for (0..@as(usize, self.clip_count)) |slot_usize| {
            const record = self.clips[slot_usize];
            if (record.skeleton != skeleton) continue;
            if (std.mem.eql(u8, self.nameSlice(record.name_offset, record.name_length), name)) {
                return ClipHandle.pack(
                    @intCast(slot_usize),
                    self.clip_generations[slot_usize],
                );
            }
        }
        return null;
    }

    /// Resets `out_locals` to each skeleton node's rest TRS transform via a single contiguous copy.
    pub fn resetPose(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        out_locals: []LocalTransform,
    ) void {
        const rest_poses = self.restPosesSlice(self.skeletonRecord(skeleton));
        assert(out_locals.len == rest_poses.len);
        @memcpy(out_locals, rest_poses);
    }

    /// Evaluates `clip` at `time_seconds` (offset from `clipStartTime`) and writes its animated
    /// channels onto `out_locals`. Call `resetPose` beforehand so unanimated channels keep rest.
    pub fn sampleClip(
        self: *const AnimationStore,
        clip: ClipHandle,
        time_seconds: f32,
        looping: bool,
        out_locals: []LocalTransform,
    ) void {
        assert(std.math.isFinite(time_seconds));
        const clip_record = self.clipRecord(clip);
        const skeleton_record = self.skeletonRecord(clip_record.skeleton);
        assert(out_locals.len == skeleton_record.node_count);

        const sample_time = clip_record.start_time_seconds +
            resolveSampleTime(time_seconds, clip_record.duration_seconds, looping);
        const tracks = self.tracks[@as(usize, clip_record.first_track)..][0..@as(
            usize,
            clip_record.track_count,
        )];
        const time_tracks = self.time_tracks[@as(usize, clip_record.first_time_track)..][0..@as(
            usize,
            clip_record.time_track_count,
        )];

        // Binary search each distinct timeline once so all channels sharing it index in O(1).
        const cached_timelines_max: usize = 64;
        var cached_segments: [cached_timelines_max]KeyframeSegment = undefined;
        const cached_count = @min(time_tracks.len, cached_timelines_max);
        for (0..cached_count) |index| {
            const time_track = time_tracks[index];
            const times = self.timestamps[@as(usize, time_track.first_timestamp)..][0..@as(
                usize,
                time_track.count,
            )];
            cached_segments[index] = findKeyframeSegment(times, sample_time);
        }

        for (tracks) |track| {
            const local = &out_locals[@as(usize, track.node_index)];
            if (track.translation) |channel| {
                local.translation = evaluateVec3Channel(
                    self,
                    time_tracks,
                    cached_segments[0..cached_count],
                    channel,
                    sample_time,
                );
            }
            if (track.rotation) |channel| {
                local.rotation = evaluateQuaternionChannel(
                    self,
                    time_tracks,
                    cached_segments[0..cached_count],
                    channel,
                    sample_time,
                );
            }
            if (track.scale) |channel| {
                local.scale = evaluateVec3Channel(
                    self,
                    time_tracks,
                    cached_segments[0..cached_count],
                    channel,
                    sample_time,
                );
            }
        }
    }

    /// Returns the skeleton's root motion node (set by `GLBLoadOptions.root_motion_node`).
    pub fn skeletonRootMotionNode(self: *const AnimationStore, skeleton: SkeletonHandle) ?u16 {
        const root_motion_node = self.skeletonRecord(skeleton).root_motion_node;
        return if (root_motion_node == root_motion_node_none) null else root_motion_node;
    }

    /// Root travel over one full loop of `clip` in model space, in the character's frame at the
    /// start of the loop. Identity when the skeleton has no root motion node or the clip leaves
    /// that node at rest.
    pub fn clipRootMotionCycle(self: *const AnimationStore, clip: ClipHandle) RootMotionDelta {
        const clip_record = self.clipRecord(clip);
        const skeleton_record = self.skeletonRecord(clip_record.skeleton);
        if (skeleton_record.root_motion_node == root_motion_node_none) return .identity;

        const cycle = RigidTransform.between(
            self.sampleRootMotionLocal(skeleton_record, clip_record, 0.0),
            self.sampleRootMotionLocal(
                skeleton_record,
                clip_record,
                clip_record.duration_seconds,
            ),
        );
        return rootMotionToModelSpace(skeleton_record, cycle);
    }

    /// Average root velocity of `clip` at playback speed 1 in model units per second, in the
    /// character's frame at the start of the loop. This is the per-clip input for speed matching
    /// and directional blend weights.
    pub fn clipRootMotionVelocity(self: *const AnimationStore, clip: ClipHandle) Vec3 {
        const duration_seconds = self.clipDuration(clip);
        if (duration_seconds <= 0.0) return Vec3.zero;
        return self.clipRootMotionCycle(clip).translation.scale(1.0 / duration_seconds);
    }

    /// Root travel of `clip_record` from `previous_time_seconds` to `current_time_seconds` in
    /// model space, where the clock wrapped `wrap_count` times in between.
    fn clipRootMotionBetween(
        self: *const AnimationStore,
        skeleton_record: SkeletonRecord,
        clip_record: ClipRecord,
        previous_time_seconds: f32,
        current_time_seconds: f32,
        wrap_count: u32,
    ) RootMotionDelta {
        assert(skeleton_record.root_motion_node != root_motion_node_none);
        assert(wrap_count == 0 or clip_record.duration_seconds > 0.0);
        assert(wrap_count > 0 or current_time_seconds >= previous_time_seconds);

        const previous = self.sampleRootMotionLocal(
            skeleton_record,
            clip_record,
            previous_time_seconds,
        );
        const current = self.sampleRootMotionLocal(
            skeleton_record,
            clip_record,
            current_time_seconds,
        );
        if (wrap_count == 0) {
            return rootMotionToModelSpace(skeleton_record, previous.between(current));
        }

        // Wrapped: finish this loop, replay any whole loops skipped by a long tick, then advance
        // from the start of the clip to the current time.
        const cycle_start = self.sampleRootMotionLocal(skeleton_record, clip_record, 0.0);
        const cycle_end = self.sampleRootMotionLocal(
            skeleton_record,
            clip_record,
            clip_record.duration_seconds,
        );
        const local = previous.between(cycle_end)
            .compose(cycle_start.between(cycle_end).power(wrap_count - 1))
            .compose(cycle_start.between(current));
        return rootMotionToModelSpace(skeleton_record, local);
    }

    /// Samples the root motion node's parent-space translation and rotation at `time_seconds`
    /// (clamped to the clip), falling back to rest for channels the clip does not animate.
    fn sampleRootMotionLocal(
        self: *const AnimationStore,
        skeleton_record: SkeletonRecord,
        clip_record: ClipRecord,
        time_seconds: f32,
    ) RigidTransform {
        assert(skeleton_record.root_motion_node != root_motion_node_none);
        assert(std.math.isFinite(time_seconds));

        const root_node: usize = @as(usize, skeleton_record.root_motion_node);
        const rest = self.restPosesSlice(skeleton_record)[root_node];
        var result: RigidTransform = .{
            .translation = rest.translation,
            .rotation = rest.rotation,
        };
        if (clip_record.root_track_index == root_track_none) return result;

        assert(clip_record.root_track_index < clip_record.track_count);
        const track = self.tracks[
            @as(usize, clip_record.first_track + clip_record.root_track_index)
        ];
        assert(track.node_index == skeleton_record.root_motion_node);
        const time_tracks = self.time_tracks[@as(usize, clip_record.first_time_track)..][0..@as(
            usize,
            clip_record.time_track_count,
        )];
        const sample_time = clip_record.start_time_seconds +
            resolveSampleTime(time_seconds, clip_record.duration_seconds, false);
        if (track.translation) |channel| {
            result.translation = evaluateVec3Channel(self, time_tracks, &.{}, channel, sample_time);
        }
        if (track.rotation) |channel| {
            result.rotation = evaluateQuaternionChannel(
                self,
                time_tracks,
                &.{},
                channel,
                sample_time,
            ).normalize();
        }
        return result;
    }

    /// Runs flat non-recursive forward kinematics and writes `global[joint.node] * inverse_bind`
    /// directly into `out_skin_matrices`. Zero allocations occur; on return `out_global_matrices`
    /// holds model-space transforms for every skeleton node (useful for sockets), and
    /// `out_skin_matrices` is ready to upload to the GPU for the current frame.
    pub fn computeSkinMatrices(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        locals: []const LocalTransform,
        out_global_matrices: []Mat4,
        out_skin_matrices: []Mat4,
    ) void {
        const skeleton_record = self.skeletonRecord(skeleton);
        const parents = self.nodeParentsSlice(skeleton_record);
        const fixed_matrix_indices = self.nodeFixedMatricesSlice(skeleton_record);
        const joints = self.skeletonJointsSlice(skeleton_record);
        assert(locals.len == parents.len);
        assert(out_global_matrices.len == parents.len);
        assert(out_skin_matrices.len == joints.len);

        for (parents, 0..) |maybe_parent, node_index| {
            const fixed_index = fixed_matrix_indices[node_index];
            const local_matrix: Mat4 = if (fixed_index == fixed_matrix_none)
                locals[node_index].toMat4()
            else
                self.fixed_matrices[@as(usize, fixed_index)];

            out_global_matrices[node_index] = if (maybe_parent) |parent_index| blk: {
                assert(parent_index < node_index);
                break :blk out_global_matrices[@as(usize, parent_index)].mul(local_matrix);
            } else local_matrix;
        }

        for (joints, 0..) |joint, joint_index| {
            const global_matrix = out_global_matrices[@as(usize, joint.node_index)];
            out_skin_matrices[joint_index] = global_matrix.mul(joint.inverse_bind_matrix);
        }
    }

    fn skeletonRecord(self: *const AnimationStore, handle: SkeletonHandle) SkeletonRecord {
        assert(self.isSkeletonValid(handle));
        return self.skeletons[@as(usize, handle.slotIndex())];
    }

    fn clipRecord(self: *const AnimationStore, handle: ClipHandle) ClipRecord {
        assert(self.isClipValid(handle));
        return self.clips[@as(usize, handle.slotIndex())];
    }

    fn maskRecord(self: *const AnimationStore, handle: MaskHandle) MaskRecord {
        assert(handle != .all);
        assert(self.isMaskValid(handle));
        return self.masks[@as(usize, handle.slotIndex())];
    }

    fn maskBitsForSkeleton(
        self: *const AnimationStore,
        skeleton: SkeletonHandle,
        handle: MaskHandle,
    ) BoneMask {
        if (handle == .all) return BoneMask.full;
        // Fail closed (empty mask) on stale or mismatched masks so an upper-body layer never
        // widens unexpectedly to the full body.
        if (!self.isMaskValid(handle)) return BoneMask.empty;
        const record = self.maskRecord(handle);
        if (record.skeleton != skeleton) return BoneMask.empty;
        return record.bits;
    }

    fn restPosesSlice(self: *const AnimationStore, record: SkeletonRecord) []const LocalTransform {
        return self.rest_poses[@as(usize, record.first_node)..][0..@as(usize, record.node_count)];
    }

    fn nodeParentsSlice(self: *const AnimationStore, record: SkeletonRecord) []const ?u16 {
        return self.node_parents[@as(usize, record.first_node)..][0..@as(
            usize,
            record.node_count,
        )];
    }

    fn nodeFixedMatricesSlice(self: *const AnimationStore, record: SkeletonRecord) []const u32 {
        return self.node_fixed_matrices[@as(usize, record.first_node)..][0..@as(
            usize,
            record.node_count,
        )];
    }

    fn nodeGltfIndicesSlice(self: *const AnimationStore, record: SkeletonRecord) []const u32 {
        return self.node_gltf_indices[@as(usize, record.first_node)..][0..@as(
            usize,
            record.node_count,
        )];
    }

    fn nodeNamesSlice(self: *const AnimationStore, record: SkeletonRecord) []const NameSpan {
        return self.node_names[@as(usize, record.first_node)..][0..@as(usize, record.node_count)];
    }

    fn skeletonJointsSlice(self: *const AnimationStore, record: SkeletonRecord) []const Joint {
        return self.joints[@as(usize, record.first_joint)..][0..@as(usize, record.joint_count)];
    }

    fn nameSlice(self: *const AnimationStore, offset: u32, length: u16) []const u8 {
        return self.name_bytes[@as(usize, offset)..][0..@as(usize, length)];
    }

    fn appendName(self: *AnimationStore, name: []const u8) Error!NameSpan {
        const length = std.math.cast(u16, name.len) orelse return error.StoreFull;
        if (length == 0) return .{ .offset = 0, .length = 0 };
        if (length > self.name_bytes.len - self.name_byte_count) return error.StoreFull;

        const offset = self.name_byte_count;
        @memcpy(self.name_bytes[@as(usize, offset)..][0..@as(usize, length)], name);
        self.name_byte_count += length;
        return .{ .offset = offset, .length = length };
    }

    fn appendMask(self: *AnimationStore, skeleton: SkeletonHandle, bits: BoneMask) MaskHandle {
        assert(self.mask_count < self.masks.len);
        const slot_index = self.mask_count;
        self.masks[@as(usize, slot_index)] = .{ .skeleton = skeleton, .bits = bits };
        self.mask_count += 1;
        return MaskHandle.pack(slot_index, self.mask_generations[@as(usize, slot_index)]);
    }

    fn loadSingleClipFromGLB(
        self: *AnimationStore,
        document: *const glb.Document,
        skeleton: SkeletonHandle,
        skeleton_record: SkeletonRecord,
        animation: glb.Animation,
        match_mode: ChannelMatchMode,
        root_motion_ancestors: *const BoneMask,
        staging: []NodeTracks,
        seen_paths: []u8,
        timeline_table: []ValidatedTimeline,
    ) Error!void {
        const rest_poses = self.restPosesSlice(skeleton_record);
        const fixed_matrix_indices = self.nodeFixedMatricesSlice(skeleton_record);
        assert(staging.len == rest_poses.len);
        assert(seen_paths.len == rest_poses.len);
        assert(timeline_table.len >= animation.samplers.len);
        assert(self.clip_count < self.clips.len);

        for (staging, 0..) |*entry, node_index| {
            entry.* = .{
                .node_index = @intCast(node_index),
                .translation = null,
                .rotation = null,
                .scale = null,
            };
        }
        @memset(seen_paths, 0);

        var timeline_count: u32 = 0;
        const first_time_track = self.time_track_count;
        var has_time_bounds = false;
        var min_time_seconds: f32 = 0.0;
        var max_time_seconds: f32 = 0.0;

        for (animation.channels) |channel| {
            const target_gltf_node = channel.target_node orelse continue;
            if (channel.target_path == .weights) continue;

            const skeleton_node_index = self.resolveTargetSkeletonNode(
                document,
                skeleton,
                skeleton_record,
                target_gltf_node,
                match_mode,
            ) orelse continue;

            if (fixed_matrix_indices[@as(usize, skeleton_node_index)] != fixed_matrix_none) {
                return error.AnimatedMatrixNode;
            }
            const rest_local = rest_poses[@as(usize, skeleton_node_index)];

            const sampler = animation.samplers[@as(usize, channel.sampler)];
            const timeline_entry = try validateTimelineOnce(
                document,
                sampler.input,
                timeline_table,
                &timeline_count,
            );
            if (!has_time_bounds) {
                min_time_seconds = timeline_entry.min_time;
                max_time_seconds = timeline_entry.max_time;
                has_time_bounds = true;
            } else {
                min_time_seconds = @min(min_time_seconds, timeline_entry.min_time);
                max_time_seconds = @max(max_time_seconds, timeline_entry.max_time);
            }

            const target_entry = &staging[@as(usize, skeleton_node_index)];
            const seen = &seen_paths[@as(usize, skeleton_node_index)];
            switch (channel.target_path) {
                .translation => {
                    if ((seen.* & 0x01) != 0) return error.DuplicateAnimationChannel;
                    seen.* |= 0x01;
                    const remap: TranslationRemap = switch (match_mode) {
                        .by_node_index, .by_name => .identity,
                        .by_name_retargeted => .between(
                            try restTranslation(document, target_gltf_node),
                            rest_local.translation,
                        ),
                    };
                    target_entry.translation = try self.loadVec3Channel(
                        document,
                        sampler,
                        rest_local.translation,
                        remap,
                        first_time_track,
                        timeline_entry,
                    );
                },
                .scale => {
                    if ((seen.* & 0x02) != 0) return error.DuplicateAnimationChannel;
                    seen.* |= 0x02;
                    target_entry.scale = try self.loadVec3Channel(
                        document,
                        sampler,
                        rest_local.scale,
                        .identity,
                        first_time_track,
                        timeline_entry,
                    );
                },
                .rotation => {
                    if ((seen.* & 0x04) != 0) return error.DuplicateAnimationChannel;
                    seen.* |= 0x04;
                    target_entry.rotation = try self.loadQuaternionChannel(
                        document,
                        sampler,
                        rest_local.rotation,
                        first_time_track,
                        timeline_entry,
                    );
                },
                .weights => unreachable,
            }
        }

        const first_track = self.track_count;
        var active_track_count: u32 = 0;
        var root_track_index: u16 = root_track_none;
        for (staging) |entry| {
            if (entry.translation == null and entry.rotation == null and entry.scale == null) {
                continue;
            }
            // Checked after rest-matching constant tracks fold away, so exporters that key
            // every node at rest still load; anything else would move the frame root motion is
            // measured in.
            if (root_motion_ancestors.isSet(@as(usize, entry.node_index))) {
                return error.RootMotionAncestorAnimated;
            }
            if (self.track_count >= self.tracks.len) return error.StoreFull;
            if (entry.node_index == skeleton_record.root_motion_node) {
                assert(root_track_index == root_track_none);
                root_track_index = @intCast(active_track_count);
            }
            self.tracks[@as(usize, self.track_count)] = entry;
            self.track_count += 1;
            active_track_count += 1;
        }

        const stored_name = try self.appendName(animation.name orelse "");
        const clip_slot = self.clip_count;
        const duration_seconds: f32 = if (has_time_bounds)
            @max(max_time_seconds - min_time_seconds, 0.0)
        else
            0.0;
        self.clips[@as(usize, clip_slot)] = .{
            .skeleton = skeleton,
            .name_offset = stored_name.offset,
            .name_length = stored_name.length,
            .start_time_seconds = if (has_time_bounds) min_time_seconds else 0.0,
            .duration_seconds = duration_seconds,
            .first_track = first_track,
            .track_count = @intCast(active_track_count),
            .first_time_track = first_time_track,
            .time_track_count = @intCast(self.time_track_count - first_time_track),
            .root_track_index = root_track_index,
        };
        self.clip_count += 1;
    }

    /// Strict ancestors of the root motion node (empty when the skeleton has none). Root motion
    /// assumes they hold their rest pose, so clips may not animate them.
    fn rootMotionAncestorMask(self: *const AnimationStore, record: SkeletonRecord) BoneMask {
        var ancestors: BoneMask = .empty;
        if (record.root_motion_node == root_motion_node_none) return ancestors;

        assert(record.root_motion_node < record.node_count);
        const parents = self.nodeParentsSlice(record);
        var current = parents[@as(usize, record.root_motion_node)];
        var steps: u32 = 0;
        while (current) |ancestor| : (steps += 1) {
            // Parents always precede children, so the walk ends within `node_count` steps.
            assert(steps < record.node_count);
            ancestors.set(@as(usize, ancestor));
            current = parents[@as(usize, ancestor)];
        }
        return ancestors;
    }

    /// Marks `node_name` as `skeleton`'s root motion node and caches its rest model-space frame.
    /// Rejects matrix nodes (they cannot be animated) and ancestor frames with non-uniform,
    /// sheared, or mirrored scale, because a rigid delta cannot be expressed through them. The
    /// node's own scale is excluded from the frame, so any constant scale on it is accepted.
    fn assignRootMotionNode(
        self: *AnimationStore,
        skeleton: SkeletonHandle,
        node_name: []const u8,
    ) Error!void {
        const slot = &self.skeletons[@as(usize, skeleton.slotIndex())];
        assert(self.isSkeletonValid(skeleton));
        assert(slot.root_motion_node == root_motion_node_none);

        const node = self.findNode(skeleton, node_name) orelse {
            return error.RootMotionNodeNotFound;
        };
        const parents = self.nodeParentsSlice(slot.*);
        const fixed_matrix_indices = self.nodeFixedMatricesSlice(slot.*);
        const rest_poses = self.restPosesSlice(slot.*);
        if (fixed_matrix_indices[@as(usize, node)] != fixed_matrix_none) {
            return error.RootMotionNodeInvalid;
        }

        // Walk to the skeleton root, then multiply top-down to get the rest global matrix.
        var chain: [node_count_max]u16 = undefined;
        var chain_length: u32 = 0;
        var current: ?u16 = node;
        while (current) |chain_node| {
            assert(chain_length < node_count_max);
            chain[@as(usize, chain_length)] = chain_node;
            chain_length += 1;
            current = parents[@as(usize, chain_node)];
        }
        var rest_global = Mat4.identity;
        var chain_index = chain_length;
        while (chain_index > 0) {
            chain_index -= 1;
            const chain_node: usize = @as(usize, chain[@as(usize, chain_index)]);
            const fixed_index = fixed_matrix_indices[chain_node];
            const local_matrix = if (fixed_index != fixed_matrix_none)
                self.fixed_matrices[@as(usize, fixed_index)]
            else if (chain_index == 0)
                // The node's own constant scale cancels out of `F(t) = M(t) * M_rest^-1`, and
                // sampled deltas carry no scale, so the frame keeps only its rest rotation and
                // translation (see `rootMotionToModelSpace`).
                Mat4.fromTRS(
                    rest_poses[chain_node].translation,
                    rest_poses[chain_node].rotation,
                    Vec3.one,
                )
            else
                rest_poses[chain_node].toMat4();
            rest_global = rest_global.mul(local_matrix);
        }

        const frame = decomposeUniformRigidMatrix(rest_global) orelse {
            return error.RootMotionNodeInvalid;
        };
        slot.root_motion_node = node;
        slot.root_motion_rest_rotation = frame.rotation;
        slot.root_motion_rest_translation = frame.translation;
        slot.root_motion_rest_scale = frame.scale;
    }

    fn resolveTargetSkeletonNode(
        self: *const AnimationStore,
        document: *const glb.Document,
        skeleton: SkeletonHandle,
        skeleton_record: SkeletonRecord,
        target_gltf_node: u32,
        match_mode: ChannelMatchMode,
    ) ?u16 {
        assert(target_gltf_node < document.nodes.len);
        switch (match_mode) {
            .by_node_index => {
                const gltf_indices = self.nodeGltfIndicesSlice(skeleton_record);
                for (gltf_indices, 0..) |gltf_index, node_index| {
                    if (gltf_index == target_gltf_node) return @intCast(node_index);
                }
                return null;
            },
            .by_name, .by_name_retargeted => {
                const gltf_name = document.nodes[@as(usize, target_gltf_node)].name orelse {
                    return null;
                };
                return self.findNode(skeleton, gltf_name);
            },
        }
    }

    fn materializeTimeTrack(
        self: *AnimationStore,
        document: *const glb.Document,
        first_time_track: u32,
        timeline: *ValidatedTimeline,
    ) Error!u16 {
        if (timeline.time_track_index) |existing| return existing;

        if (self.time_track_count >= self.time_tracks.len) return error.StoreFull;
        const input_accessor = document.accessors[@as(usize, timeline.accessor_index)];
        const count = input_accessor.count;
        assert(count > 0);
        if (count > self.timestamps.len - self.timestamp_count) return error.StoreFull;

        const first_timestamp = self.timestamp_count;
        const target = self.timestamps[@as(usize, first_timestamp)..][0..@as(usize, count)];
        if (document.accessorSlice(timeline.accessor_index, f32)) |direct| {
            @memcpy(target, direct);
        } else {
            for (0..@as(usize, count)) |index| {
                target[index] = try document.readElement(
                    timeline.accessor_index,
                    f32,
                    @intCast(index),
                    null,
                );
            }
        }
        self.timestamp_count += count;

        const local_index = std.math.cast(u16, self.time_track_count - first_time_track) orelse {
            return error.StoreFull;
        };
        self.time_tracks[@as(usize, self.time_track_count)] = .{
            .first_timestamp = first_timestamp,
            .count = count,
        };
        self.time_track_count += 1;
        timeline.time_track_index = local_index;
        return local_index;
    }

    fn loadVec3Channel(
        self: *AnimationStore,
        document: *const glb.Document,
        sampler: glb.AnimationSampler,
        rest_value: Vec3,
        remap: TranslationRemap,
        first_time_track: u32,
        timeline: *ValidatedTimeline,
    ) Error!?Vec3Channel {
        const output_accessor = document.accessors[@as(usize, sampler.output)];
        const value_count = output_accessor.count;
        assert(value_count > 0);

        const direct_slice = document.accessorSlice(sampler.output, [3]f32);
        const remaining_keys = self.vec3_keys.len - self.vec3_key_count;
        const first_key = self.vec3_key_count;

        if (value_count <= remaining_keys) {
            var is_constant = sampler.interpolation != .cubicspline;
            var first_value: Vec3 = Vec3.zero;
            for (0..@as(usize, value_count)) |index| {
                const authored = try readVec3Value(document, sampler.output, direct_slice, index);
                // Cubic splines store `(in_tangent, value, out_tangent)` triplets.
                const is_tangent = sampler.interpolation == .cubicspline and index % 3 != 1;
                const value = if (is_tangent)
                    remap.applyToTangent(authored)
                else
                    remap.applyToPoint(authored);
                self.vec3_keys[@as(usize, first_key) + index] = value;
                if (index == 0) {
                    first_value = value;
                } else if (is_constant and !vec3ApproxEqual(first_value, value)) {
                    is_constant = false;
                }
            }
            if (is_constant) {
                if (vec3ApproxEqual(first_value, rest_value)) return null;
                return .{ .constant = first_value };
            }
            const time_track_index = try self.materializeTimeTrack(
                document,
                first_time_track,
                timeline,
            );
            self.vec3_key_count += value_count;
            return .{
                .sampled = .{
                    .time_track_index = time_track_index,
                    .first_key = first_key,
                    .interpolation = sampler.interpolation,
                },
            };
        }

        if (sampler.interpolation == .cubicspline) return error.StoreFull;
        const first_value = remap.applyToPoint(
            try readVec3Value(document, sampler.output, direct_slice, 0),
        );
        for (1..@as(usize, value_count)) |index| {
            const value = remap.applyToPoint(
                try readVec3Value(document, sampler.output, direct_slice, index),
            );
            if (!vec3ApproxEqual(first_value, value)) return error.StoreFull;
        }
        if (vec3ApproxEqual(first_value, rest_value)) return null;
        return .{ .constant = first_value };
    }

    fn loadQuaternionChannel(
        self: *AnimationStore,
        document: *const glb.Document,
        sampler: glb.AnimationSampler,
        rest_value: Quaternion,
        first_time_track: u32,
        timeline: *ValidatedTimeline,
    ) Error!?QuaternionChannel {
        const output_accessor = document.accessors[@as(usize, sampler.output)];
        const value_count = output_accessor.count;
        assert(value_count > 0);

        const direct_slice = document.accessorSlice(sampler.output, [4]f32);
        const remaining_keys = self.quaternion_keys.len - self.quaternion_key_count;
        const first_key = self.quaternion_key_count;

        if (sampler.interpolation == .cubicspline) {
            if (value_count > remaining_keys) return error.StoreFull;
            // Preserve unnormalized `(in_tangent, value, out_tangent)` triplets; normalize output
            // after Hermite evaluation.
            for (0..@as(usize, value_count)) |index| {
                const raw = try readVec4Raw(document, sampler.output, direct_slice, index);
                if (index % 3 == 1) {
                    const length_sq = raw[0] * raw[0] + raw[1] * raw[1] +
                        raw[2] * raw[2] + raw[3] * raw[3];
                    if (length_sq <= 1e-12) return error.InvalidAnimationData;
                }
                self.quaternion_keys[@as(usize, first_key) + index] = .{
                    .x = raw[0],
                    .y = raw[1],
                    .z = raw[2],
                    .w = raw[3],
                };
            }
            const time_track_index = try self.materializeTimeTrack(
                document,
                first_time_track,
                timeline,
            );
            self.quaternion_key_count += value_count;
            return .{
                .sampled = .{
                    .time_track_index = time_track_index,
                    .first_key = first_key,
                    .interpolation = .cubicspline,
                },
            };
        }

        if (value_count <= remaining_keys) {
            var is_constant = true;
            var first_value: Quaternion = Quaternion.identity;
            for (0..@as(usize, value_count)) |index| {
                const raw = try readVec4Raw(document, sampler.output, direct_slice, index);
                const value = try normalizeQuaternionChecked(raw);
                self.quaternion_keys[@as(usize, first_key) + index] = value;
                if (index == 0) {
                    first_value = value;
                } else if (is_constant and !quaternionApproxEqual(first_value, value)) {
                    is_constant = false;
                }
            }
            if (is_constant) {
                if (quaternionApproxEqual(first_value, rest_value)) return null;
                return .{ .constant = first_value };
            }
            const time_track_index = try self.materializeTimeTrack(
                document,
                first_time_track,
                timeline,
            );
            self.quaternion_key_count += value_count;
            return .{
                .sampled = .{
                    .time_track_index = time_track_index,
                    .first_key = first_key,
                    .interpolation = sampler.interpolation,
                },
            };
        }

        const first_raw = try readVec4Raw(document, sampler.output, direct_slice, 0);
        const first_value = try normalizeQuaternionChecked(first_raw);
        for (1..@as(usize, value_count)) |index| {
            const raw = try readVec4Raw(document, sampler.output, direct_slice, index);
            const value = try normalizeQuaternionChecked(raw);
            if (!quaternionApproxEqual(first_value, value)) return error.StoreFull;
        }
        if (quaternionApproxEqual(first_value, rest_value)) return null;
        return .{ .constant = first_value };
    }
};

/// Ephemeral, non-owning view of one entity's persistent pose history for Daniel Holden's dead
/// blending (`~156 B/node`), passed by value to `Animator.evaluate` / `Animator.evaluateLocalPose`.
///
/// Formed on the fly by `PoseStorage.pose(slot)` (or directly over custom ECS columns) so entity
/// structs carry only a plain `u32` slot index with zero pointers.
///
/// Off-screen / culled entities that skip `evaluate` while `update` ticks will skip expired
/// transitions automatically and snap cleanly to the live target pose on their next visible frame;
/// an in-progress pending snapshot captured after skipping frames blends from the last evaluated
/// pose, which is acceptable for newly visible off-screen entities.
pub const PoseView = struct {
    skeleton: *SkeletonHandle,
    previous_delta_seconds: *f32,
    current: []LocalTransform,
    previous: []LocalTransform,
    snapshot: []LocalTransform,
    snapshot_velocity: []NodeVelocity,

    /// Resets the viewed pose history to `skeleton`'s rest pose with zero velocity.
    /// Slices may be larger than `skeleton`'s node count (all four must share the same length).
    pub fn resetToRest(
        self: PoseView,
        store: *const AnimationStore,
        skeleton: SkeletonHandle,
    ) void {
        const node_count: usize = @as(usize, store.skeletonNodeCount(skeleton));
        assert(self.current.len >= node_count);
        assert(self.previous.len == self.current.len);
        assert(self.snapshot.len == self.current.len);
        assert(self.snapshot_velocity.len == self.current.len);

        self.skeleton.* = skeleton;
        self.previous_delta_seconds.* = 0.0;
        store.resetPose(skeleton, self.current[0..node_count]);
        @memcpy(self.previous[0..node_count], self.current[0..node_count]);
        @memcpy(self.snapshot[0..node_count], self.current[0..node_count]);
        @memset(self.snapshot_velocity[0..node_count], .{});
    }
};

/// Preallocated flat SoA storage for entities' pose history (`entity_capacity` slots, each
/// `node_stride` nodes wide). Entities store only a plain `u32` slot index and pass
/// `poses.pose(slot)` to `Animator.evaluate`; a fresh `Animator` initializes its slot on its
/// first evaluation (`resetSlot` and `clear` stay available for explicit resets).
pub const PoseStorage = struct {
    entity_capacity: u32,
    node_stride: u32,
    skeletons: []SkeletonHandle,
    previous_delta_seconds: []f32,
    current: []LocalTransform,
    previous: []LocalTransform,
    snapshot: []LocalTransform,
    snapshot_velocity: []NodeVelocity,

    pub fn init(
        allocator: Allocator,
        entity_capacity: u32,
        node_stride: u32,
    ) Allocator.Error!PoseStorage {
        assert(entity_capacity > 0);
        assert(node_stride > 0);
        assert(node_stride <= node_count_max);

        const slot_count: usize = @as(usize, entity_capacity);
        const total_nodes = std.math.mul(
            usize,
            slot_count,
            @as(usize, node_stride),
        ) catch return error.OutOfMemory;

        const skeletons = try allocator.alloc(SkeletonHandle, slot_count);
        errdefer allocator.free(skeletons);

        const previous_delta_seconds = try allocator.alloc(f32, slot_count);
        errdefer allocator.free(previous_delta_seconds);

        const current = try allocator.alloc(LocalTransform, total_nodes);
        errdefer allocator.free(current);

        const previous = try allocator.alloc(LocalTransform, total_nodes);
        errdefer allocator.free(previous);

        const snapshot = try allocator.alloc(LocalTransform, total_nodes);
        errdefer allocator.free(snapshot);

        const snapshot_velocity = try allocator.alloc(NodeVelocity, total_nodes);
        errdefer allocator.free(snapshot_velocity);

        @memset(skeletons, .none);
        @memset(previous_delta_seconds, 0.0);

        return .{
            .entity_capacity = entity_capacity,
            .node_stride = node_stride,
            .skeletons = skeletons,
            .previous_delta_seconds = previous_delta_seconds,
            .current = current,
            .previous = previous,
            .snapshot = snapshot,
            .snapshot_velocity = snapshot_velocity,
        };
    }

    pub fn deinit(self: *PoseStorage, allocator: Allocator) void {
        allocator.free(self.snapshot_velocity);
        allocator.free(self.snapshot);
        allocator.free(self.previous);
        allocator.free(self.current);
        allocator.free(self.previous_delta_seconds);
        allocator.free(self.skeletons);
        self.* = undefined;
    }

    /// Forms an ephemeral `PoseView` for `entity_slot` to pass into `Animator.evaluate` /
    /// `Animator.evaluateLocalPose`. Does not allocate.
    pub fn pose(self: *PoseStorage, entity_slot: u32) PoseView {
        assert(entity_slot < self.entity_capacity);
        const slot_index: usize = @as(usize, entity_slot);
        const stride: usize = @as(usize, self.node_stride);
        const offset: usize = slot_index * stride;
        assert(offset + stride <= self.current.len);
        return .{
            .skeleton = &self.skeletons[slot_index],
            .previous_delta_seconds = &self.previous_delta_seconds[slot_index],
            .current = self.current[offset..][0..stride],
            .previous = self.previous[offset..][0..stride],
            .snapshot = self.snapshot[offset..][0..stride],
            .snapshot_velocity = self.snapshot_velocity[offset..][0..stride],
        };
    }

    /// Resets `entity_slot` to `skeleton`'s rest pose with zero velocity (call on spawn/recycle).
    /// Zero allocations.
    pub fn resetSlot(
        self: *PoseStorage,
        entity_slot: u32,
        store: *const AnimationStore,
        skeleton: SkeletonHandle,
    ) void {
        self.pose(entity_slot).resetToRest(store, skeleton);
    }

    /// Marks every slot uninitialized (`.none`) without freeing backing memory (for zone resets).
    pub fn clear(self: *PoseStorage) void {
        @memset(self.skeletons, .none);
        @memset(self.previous_delta_seconds, 0.0);
    }
};

/// Reusable per-thread scratch storage for layer sampling and forward kinematics.
/// Every slice is overwritten in place during `Animator.evaluate` — allocate one workspace (from
/// `permanent_allocator`, a frame arena, or a thread scratch pool) and reuse it across every
/// animated entity on that thread. After `evaluate` / `computeSkinMatrices`, `globalMatrix` and
/// `globalMatrices` expose model-space node transforms for weapon/VFX sockets until the next
/// entity overwrites the workspace.
pub const PoseWorkspace = struct {
    base_pose: []LocalTransform,
    layer_pose: []LocalTransform,
    scratch_pose: []LocalTransform,
    // Holds each further clip of a synced layer while it is blended into `layer_pose`.
    sync_pose: []LocalTransform,
    global_matrices: []Mat4,

    pub fn init(gpa: Allocator, node_capacity: u32) Allocator.Error!PoseWorkspace {
        assert(node_capacity > 0);
        assert(node_capacity <= node_count_max);

        const base_pose = try gpa.alloc(LocalTransform, @as(usize, node_capacity));
        errdefer gpa.free(base_pose);

        const layer_pose = try gpa.alloc(LocalTransform, @as(usize, node_capacity));
        errdefer gpa.free(layer_pose);

        const scratch_pose = try gpa.alloc(LocalTransform, @as(usize, node_capacity));
        errdefer gpa.free(scratch_pose);

        const sync_pose = try gpa.alloc(LocalTransform, @as(usize, node_capacity));
        errdefer gpa.free(sync_pose);

        const global_matrices = try gpa.alloc(Mat4, @as(usize, node_capacity));
        errdefer gpa.free(global_matrices);

        return .{
            .base_pose = base_pose,
            .layer_pose = layer_pose,
            .scratch_pose = scratch_pose,
            .sync_pose = sync_pose,
            .global_matrices = global_matrices,
        };
    }

    pub fn deinit(self: *PoseWorkspace, gpa: Allocator) void {
        gpa.free(self.global_matrices);
        gpa.free(self.sync_pose);
        gpa.free(self.scratch_pose);
        gpa.free(self.layer_pose);
        gpa.free(self.base_pose);
        self.* = undefined;
    }

    pub fn capacity(self: *const PoseWorkspace) u32 {
        assert(self.base_pose.len == self.layer_pose.len);
        assert(self.base_pose.len == self.scratch_pose.len);
        assert(self.base_pose.len == self.sync_pose.len);
        assert(self.base_pose.len == self.global_matrices.len);
        return @intCast(self.base_pose.len);
    }

    /// Returns the model-space transform computed for `node_index` by the most recent
    /// `evaluate` / `computeSkinMatrices` call (for weapon or VFX attachment sockets).
    pub fn globalMatrix(self: *const PoseWorkspace, node_index: u16) Mat4 {
        assert(node_index < self.global_matrices.len);
        return self.global_matrices[@as(usize, node_index)];
    }

    pub fn globalMatrices(self: *const PoseWorkspace, node_count: u32) []const Mat4 {
        assert(node_count <= self.global_matrices.len);
        return self.global_matrices[0..@as(usize, node_count)];
    }
};

// ============================================================================
// Stateless Pose Blending Primitives
// ============================================================================

/// Blends two full poses in local TRS space (`from` at `weight == 0`, `to` at `weight == 1`).
/// `out_locals` may alias `from` or `to`.
pub fn blendPoses(
    from: []const LocalTransform,
    to: []const LocalTransform,
    weight: f32,
    out_locals: []LocalTransform,
) void {
    assert(from.len == to.len);
    assert(from.len == out_locals.len);
    assert(weight >= 0.0);
    assert(weight <= 1.0);

    if (weight <= 0.0) {
        if (out_locals.ptr != from.ptr) @memcpy(out_locals, from);
        return;
    }
    if (weight >= 1.0) {
        if (out_locals.ptr != to.ptr) @memcpy(out_locals, to);
        return;
    }

    for (0..from.len) |node_index| {
        out_locals[node_index] = LocalTransform.lerp(from[node_index], to[node_index], weight);
    }
}

/// Blends `overlay` over `base` only on skeleton nodes enabled in `mask`.
/// `out_locals` may alias `base` or `overlay`.
pub fn blendPosesMasked(
    base: []const LocalTransform,
    overlay: []const LocalTransform,
    weight: f32,
    mask: *const BoneMask,
    out_locals: []LocalTransform,
) void {
    assert(base.len == overlay.len);
    assert(base.len == out_locals.len);
    assert(base.len <= node_count_max);
    assert(weight >= 0.0);
    assert(weight <= 1.0);

    if (weight <= 0.0) {
        if (out_locals.ptr != base.ptr) @memcpy(out_locals, base);
        return;
    }
    if (weight >= 1.0) {
        for (0..base.len) |node_index| {
            out_locals[node_index] = if (mask.isSet(node_index))
                overlay[node_index]
            else
                base[node_index];
        }
        return;
    }

    for (0..base.len) |node_index| {
        if (mask.isSet(node_index)) {
            out_locals[node_index] = LocalTransform.lerp(
                base[node_index],
                overlay[node_index],
                weight,
            );
        } else {
            out_locals[node_index] = base[node_index];
        }
    }
}

/// Applies the additive delta `(additive_pose - reference_pose)` scaled by `weight` onto `base`.
/// Pass `mask == null` to affect every skeleton node. `out_locals` may alias `base`.
pub fn applyAdditivePose(
    base: []const LocalTransform,
    additive_pose: []const LocalTransform,
    reference_pose: []const LocalTransform,
    weight: f32,
    mask: ?*const BoneMask,
    out_locals: []LocalTransform,
) void {
    assert(base.len == additive_pose.len);
    assert(base.len == reference_pose.len);
    assert(base.len == out_locals.len);
    assert(base.len <= node_count_max);
    assert(weight >= 0.0);
    assert(weight <= 1.0);

    if (weight <= 0.0) {
        if (out_locals.ptr != base.ptr) @memcpy(out_locals, base);
        return;
    }

    for (0..base.len) |node_index| {
        if (mask) |bone_mask| {
            if (!bone_mask.isSet(node_index)) {
                out_locals[node_index] = base[node_index];
                continue;
            }
        }

        const base_local = base[node_index];
        const target_local = additive_pose[node_index];
        const reference_local = reference_pose[node_index];

        const delta_translation = target_local.translation.sub(reference_local.translation);
        const delta_scale = target_local.scale.sub(reference_local.scale);
        var delta_rotation = target_local.rotation
            .mul(reference_local.rotation.conjugate())
            .normalize();
        if (delta_rotation.w < 0.0) {
            delta_rotation = .{
                .x = -delta_rotation.x,
                .y = -delta_rotation.y,
                .z = -delta_rotation.z,
                .w = -delta_rotation.w,
            };
        }
        const weighted_rotation = Quaternion.nlerp(Quaternion.identity, delta_rotation, weight);

        out_locals[node_index] = .{
            .translation = base_local.translation.add(delta_translation.scale(weight)),
            .rotation = weighted_rotation.mul(base_local.rotation).normalize(),
            .scale = base_local.scale.add(delta_scale.scale(weight)),
        };
    }
}

// ============================================================================
// Multi-Layer Animator with Masked Dead Blending
// ============================================================================

pub const AnimationLayer = struct {
    // Persistent layer configuration (set via `Animator.configureLayer`).
    mask: MaskHandle = .all,
    blend_mode: BlendMode = .override,
    additive_reference: AdditiveReference = .skeleton_rest,

    // Active playback state: one clip, or a synced set sharing `phase` (transitions use dead
    // blending on `Animator`). Weights in `clip_weights[0..clip_count]` are positive and sum to 1.
    clips: [sync_clip_count_max]ClipHandle = @splat(.none),
    clip_weights: [sync_clip_count_max]f32 = @splat(0.0),
    clip_count: u8 = 0,
    // The clock is a normalized phase in `[0, 1]` rather than seconds so it stays meaningful when
    // a layer blends clips of different lengths: every clip samples at `phase * its duration`.
    phase: f32 = 0.0,
    previous_phase: f32 = 0.0,
    // Seconds per full cycle used by the most recent advance (`0` before the first one); turns
    // phases back into seconds for `layerTime`, `didCrossTime`, and blend-out windows.
    cycle_seconds: f32 = 0.0,
    pending_start_phase: ?f32 = null,
    speed: f32 = 1.0,
    weight: f32 = 0.0,
    target_weight: f32 = 0.0,
    weight_fade_rate: f32 = 0.0,
    blend_out_seconds: f32 = 0.0,
    active_looping: bool = true,
    extract_root_motion: bool = false,
    exiting: bool = false,
    stopping: bool = false,
    finished: bool = false,
    triggered_transition: bool = false,
    advanced_this_tick: bool = false,
    wrapped_this_tick: bool = false,
    completed_full_loop_this_tick: bool = false,

    fn isPlaying(self: *const AnimationLayer) bool {
        return self.clip_count > 0;
    }

    fn activeClips(self: *const AnimationLayer) []const ClipHandle {
        assert(self.clip_count <= sync_clip_count_max);
        return self.clips[0..@as(usize, self.clip_count)];
    }

    fn activeClipWeights(self: *const AnimationLayer) []const f32 {
        assert(self.clip_count <= sync_clip_count_max);
        return self.clip_weights[0..@as(usize, self.clip_count)];
    }

    /// The highest-weighted clip (earliest entry on ties), or `.none` when nothing plays.
    fn dominantClip(self: *const AnimationLayer) ClipHandle {
        var dominant: ClipHandle = .none;
        var dominant_weight: f32 = 0.0;
        for (self.activeClips(), self.activeClipWeights()) |clip, weight| {
            if (weight > dominant_weight) {
                dominant = clip;
                dominant_weight = weight;
            }
        }
        return dominant;
    }

    /// Replaces the clip set with `entries`, skipping zero weights and normalizing the rest to
    /// sum to `1` so callers may pass raw solver output.
    fn setClipEntries(self: *AnimationLayer, entries: []const SyncEntry) void {
        assert(entries.len > 0);
        assert(entries.len <= sync_clip_count_max);

        var weight_sum: f32 = 0.0;
        for (entries) |entry| {
            assert(entry.clip != .none);
            assert(std.math.isFinite(entry.weight));
            assert(entry.weight >= 0.0);
            weight_sum += entry.weight;
        }
        // Finite weights can still sum to infinity, which would normalize every clip to zero.
        assert(std.math.isFinite(weight_sum));
        assert(weight_sum > 0.0);

        var clip_count: u8 = 0;
        for (entries) |entry| {
            if (entry.weight <= 0.0) continue;
            self.clips[@as(usize, clip_count)] = entry.clip;
            self.clip_weights[@as(usize, clip_count)] = entry.weight / weight_sum;
            clip_count += 1;
        }
        for (@as(usize, clip_count)..sync_clip_count_max) |unused_index| {
            self.clips[unused_index] = .none;
            self.clip_weights[unused_index] = 0.0;
        }
        assert(clip_count > 0);
        self.clip_count = clip_count;
    }

    /// Clears playback state while preserving persistent `configureLayer` settings.
    fn clearPlayback(self: *AnimationLayer, preserve_finished: bool) void {
        self.clips = @splat(.none);
        self.clip_weights = @splat(0.0);
        self.clip_count = 0;
        self.pending_start_phase = null;
        self.weight = 0.0;
        self.target_weight = 0.0;
        self.weight_fade_rate = 0.0;
        self.blend_out_seconds = 0.0;
        self.extract_root_motion = false;
        self.exiting = false;
        self.stopping = false;
        self.finished = preserve_finished;
        if (!preserve_finished) {
            self.phase = 0.0;
            self.previous_phase = 0.0;
            self.cycle_seconds = 0.0;
            self.advanced_this_tick = false;
            self.wrapped_this_tick = false;
            self.completed_full_loop_this_tick = false;
        }
    }
};

const TransitionState = struct {
    // False until this animator's first valid `evaluateLocalPose` initializes its `PoseView` slot,
    // ensuring a newly spawned entity reusing a dead entity's slot never inherits the old pose.
    pose_bound: bool = false,

    // Active dead-blend transition state.
    transition_active: bool = false,
    transition_mask: BoneMask = .empty,
    transition_elapsed_seconds: f32 = 0.0,
    transition_duration_seconds: f32 = 0.0,

    // Deferred snapshot queued by `play` / `stopLayer` / one-shot exit and consumed once at the
    // start of `evaluateLocalPose` (before sampling the new target pose).
    pending_snapshot: bool = false,
    pending_transition_mask: BoneMask = .empty,
    pending_transition_elapsed_seconds: f32 = 0.0,
    pending_transition_duration_seconds: f32 = 0.0,

    // Accumulated simulation time since the last `evaluateLocalPose` rotated `pose.previous`,
    // plus the most recent single-tick delta (used to seed transitions when `play` runs after
    // `update` so both `play -> update -> evaluate` and `update -> play -> evaluate` match).
    pending_pose_delta_seconds: f32 = 0.0,
    last_update_delta_seconds: f32 = 0.0,
};

fn validateLayerEnum(comptime Layer: type) u32 {
    const info = @typeInfo(Layer);
    if (info != .@"enum") {
        @compileError("Animator(Layer) requires an enum type for Layer");
    }
    const enum_info = info.@"enum";
    if (enum_info.mode != .exhaustive) {
        @compileError("Animator(Layer) requires an exhaustive enum");
    }
    if (enum_info.field_values.len == 0 or enum_info.field_values.len > layer_count_max) {
        @compileError("Animator(Layer) enum must define 1..layer_count_max fields");
    }
    inline for (enum_info.field_values, 0..) |value, expected_index| {
        if (value != expected_index) {
            @compileError(
                "Animator(Layer) enum fields must be sequential 0..N-1 in evaluation order",
            );
        }
    }
    return @intCast(enum_info.field_values.len);
}

/// Plain-old-data per-entity multi-layer animator parameterized by a caller-defined `Layer` enum
/// (zero heap memory, zero pointers).
///
/// The `Layer` enum's declaration order defines both layer count (`1..layer_count_max`) and
/// evaluation priority (lowest to highest, e.g. `enum { locomotion, upper_body, additive }`).
///
/// - Override layers transition via masked dead blending (Daniel Holden): captures the rendered
///   pose and per-bone velocity from `PoseView`, extrapolates outgoing motion with exponential
///   decay, and eases smoothly into the fresh target pose only on bones covered by the triggering
///   layer's mask (so upper-body casts never stall running legs, and rapid interrupts never jump).
/// - Additive layers ramp weight when starting from `weight == 0`, and dead-blend smoothly when
///   swapping clips while already active at `weight > 0`.
/// - Stale handles after `AnimationStore.rewind()` or `reset()`:
///   - Stale skeletons/clips clear cleanly or fall back to rest pose / identity skin matrices.
///   - A stale or mismatched `MaskHandle` on a still-live skeleton indicates a mask lifetime bug
///     (e.g., created after a rewound mark): it panics naming the layer when
///     `std.debug.runtime_safety` is enabled (`Debug`/`ReleaseSafe`), and fails closed (skipping
///     that layer rather than widening to `.all`) in unsafe release builds.
pub fn Animator(comptime Layer: type) type {
    const validated_layer_count = validateLayerEnum(Layer);
    const layer_names = @typeInfo(Layer).@"enum".field_names;

    return struct {
        const Self = @This();

        pub const layer_count: u32 = validated_layer_count;

        skeleton: SkeletonHandle,
        layers: [layer_count]AnimationLayer = @splat(.{}),
        transition: TransitionState = .{},

        pub fn init(skeleton: SkeletonHandle) Self {
            assert(skeleton != .none);
            return .{ .skeleton = skeleton };
        }

        fn layerIndex(layer: Layer) u32 {
            const index: u32 = @intCast(@backingInt(layer));
            assert(index < layer_count);
            return index;
        }

        /// Configures persistent layer properties (`mask`, `blend_mode`, `additive_reference`).
        /// Call once when setting up an entity so subsequent `play` / `stopLayer` calls preserve
        /// them.
        pub fn configureLayer(self: *Self, layer: Layer, config: LayerConfig) void {
            const entry = &self.layers[@as(usize, layerIndex(layer))];
            entry.mask = config.mask;
            entry.blend_mode = config.blend_mode;
            entry.additive_reference = config.additive_reference;
        }

        /// Plays `clip` on `layer`, smoothly transitioning from the currently rendered pose.
        ///
        /// - `.override` layers: queues a masked dead-blend transition over
        ///   `options.transition_seconds` (unmasked nodes keep following live clips underneath).
        /// - `.additive` layers: ramps weight from `0` when inactive, or queues a masked
        ///   dead-blend transition when swapping/restarting a clip already visible at `weight > 0`.
        /// - Idempotent when `clip` is already active and unfinished (unless `options.restart`),
        ///   preserving phase while updating `speed`, `loop`, `weight`, and `blend_out_seconds`.
        pub fn play(self: *Self, layer: Layer, clip: ClipHandle, options: PlayOptions) void {
            assert(clip != .none);
            const entries = [1]SyncEntry{.{ .clip = clip, .weight = 1.0 }};
            playLayer(&self.layers, &self.transition, layerIndex(layer), &entries, options, true);
        }

        /// Starts a synced set on `layer`: every clip samples at one shared normalized phase, and
        /// the cycle lasts `sum(weight * duration)`, so clips authored with matching footfalls
        /// (left foot down at phase 0) stay in step at any weights. Always starts over at
        /// `options.start_phase` with an `options.transition_seconds` transition like `play`
        /// (`options.restart` is ignored); steer the running set each tick with `setSyncEntries`.
        pub fn playSynced(
            self: *Self,
            layer: Layer,
            entries: []const SyncEntry,
            options: PlayOptions,
        ) void {
            playLayer(&self.layers, &self.transition, layerIndex(layer), entries, options, false);
        }

        /// Replaces the clips and weights of the set playing on `layer` while keeping its phase,
        /// speed, looping, and layer weight. Does nothing when `layer` is not playing or is
        /// shutting down (an override blend-out or an additive fade-out), so steering never
        /// restarts or disturbs a layer the caller has let go of.
        pub fn setSyncEntries(
            self: *Self,
            layer: Layer,
            entries: []const SyncEntry,
            options: SyncEntriesOptions,
        ) void {
            setSyncEntriesImpl(
                &self.layers,
                &self.transition,
                layerIndex(layer),
                entries,
                options,
            );
        }

        /// Stops `layer` cleanly while preserving its `configureLayer` settings.
        /// Override layers trigger a masked dead-blend transition back to the layers below;
        /// additive layers ramp weight smoothly down to `0`.
        pub fn stopLayer(self: *Self, layer: Layer, transition_seconds: f32) void {
            stopLayerImpl(&self.layers, &self.transition, layerIndex(layer), transition_seconds);
        }

        pub fn setLayerSpeed(self: *Self, layer: Layer, speed: f32) void {
            setLayerSpeedImpl(&self.layers, layerIndex(layer), speed);
        }

        pub fn setLayerWeight(
            self: *Self,
            layer: Layer,
            target_weight: f32,
            fade_seconds: f32,
        ) void {
            setLayerWeightImpl(&self.layers, layerIndex(layer), target_weight, fade_seconds);
        }

        /// Advances all layer timers, additive weight ramps, and dead-blend transitions, and
        /// returns the root motion covered by this tick (identity unless a layer plays with
        /// `extract_root_motion`). Root motion is simulation, not presentation: call this for
        /// culled entities too, even when `evaluate` is skipped. It switches immediately on
        /// transitions rather than easing with the pose (see `PlayOptions.extract_root_motion`).
        /// Stale skeletons and clips clear cleanly; a stale/mismatched mask on a live skeleton
        /// panics under `std.debug.runtime_safety` and fails closed in unsafe release builds.
        pub fn update(
            self: *Self,
            store: *const AnimationStore,
            delta_seconds: f32,
        ) RootMotionDelta {
            return updateLayers(
                self.skeleton,
                &self.layers,
                layer_names,
                &self.transition,
                store,
                delta_seconds,
            );
        }

        /// Evaluates all active layers into `workspace.base_pose[0..node_count]`, applies any
        /// active masked dead-blend transition against `pose`, updates `pose`'s frame history, and
        /// returns the mutable pose slice so gameplay can apply procedural tweaks (look-at, IK)
        /// before `computeSkinMatrices`.
        ///
        /// Note: `pose.current` records the animator's output *before* caller-applied procedural
        /// tweaks, which is intended when procedural layers (look-at, IK) are re-applied every
        /// frame. Returns `null` if `self.skeleton` is stale.
        pub fn evaluateLocalPose(
            self: *Self,
            store: *const AnimationStore,
            workspace: *PoseWorkspace,
            pose: PoseView,
        ) ?[]LocalTransform {
            return evaluateLayersLocalPose(
                self.skeleton,
                &self.layers,
                layer_names,
                &self.transition,
                store,
                workspace,
                pose,
            );
        }

        /// Evaluates all active layers into `workspace` + `pose` and writes the final skin
        /// matrices directly into `out_skin_matrices` (`store.skeletonJointCount(self.skeleton)`
        /// entries). Zero allocations occur; after this call, `workspace.globalMatrix(node_index)`
        /// contains the model-space node transforms for sockets until the workspace is reused for
        /// the next entity. If `self.skeleton` is stale, fills `out_skin_matrices` with
        /// `Mat4.identity`.
        pub fn evaluate(
            self: *Self,
            store: *const AnimationStore,
            workspace: *PoseWorkspace,
            pose: PoseView,
            out_skin_matrices: []Mat4,
        ) void {
            const local_pose = self.evaluateLocalPose(store, workspace, pose) orelse {
                @memset(out_skin_matrices, Mat4.identity);
                return;
            };
            const global_matrices = workspace.global_matrices[0..local_pose.len];
            store.computeSkinMatrices(
                self.skeleton,
                local_pose,
                global_matrices,
                out_skin_matrices,
            );
        }

        /// Returns true while a clip is bound to `layer`, including while an override clip is in
        /// its `blend_out_seconds` exit window (when visual weight is `0` and only the event clock
        /// is still running). Use `isLayerVisible` to check whether `layer` is still visibly
        /// contributing to the pose.
        pub fn isLayerActive(self: *const Self, layer: Layer) bool {
            return self.layers[@as(usize, layerIndex(layer))].isPlaying();
        }

        /// Returns true when `layer` has an active clip with non-zero visual contribution (false
        /// once an override clip enters its `blend_out_seconds` exit window or weight hits `0`).
        pub fn isLayerVisible(self: *const Self, layer: Layer) bool {
            const entry = self.layers[@as(usize, layerIndex(layer))];
            return entry.isPlaying() and !entry.exiting and entry.weight > 0.0;
        }

        /// Returns true once a non-looping clip reaches its end, including when
        /// `blend_out_seconds` automatically deactivated the layer, until the next `play` or
        /// `stopLayer` on that layer.
        pub fn hasLayerFinished(self: *const Self, layer: Layer) bool {
            return self.layers[@as(usize, layerIndex(layer))].finished;
        }

        /// The clip playing on `layer`; for a synced set, its highest-weighted clip.
        pub fn layerClip(self: *const Self, layer: Layer) ClipHandle {
            return self.layers[@as(usize, layerIndex(layer))].dominantClip();
        }

        pub fn layerTime(self: *const Self, layer: Layer) f32 {
            const entry = self.layers[@as(usize, layerIndex(layer))];
            return entry.phase * entry.cycle_seconds;
        }

        pub fn layerNormalizedTime(
            self: *const Self,
            store: *const AnimationStore,
            layer: Layer,
        ) f32 {
            const entry = self.layers[@as(usize, layerIndex(layer))];
            if (!entry.isPlaying()) return 0.0;
            for (entry.activeClips()) |clip| {
                if (!store.isClipValid(clip)) return 0.0;
            }
            if (entry.pending_start_phase) |pending| return pending;
            if (layerCycleSeconds(store, &entry) <= 0.0) return 0.0;
            return entry.phase;
        }

        // TODO(animation-events): Support authored clip events alongside models (via glTF
        // `animation.extras` parsed in `stdx/glb.zig` and/or sidecar metadata files) stored in a
        // flat `AnimationStore` `ClipEvent` pool (`first_event`/`event_count` on `ClipRecord`,
        // tracked by `mark`/`rewind`) and queried per layer via `didCrossLayerTime` without
        // hand-coding timestamps in gameplay code.

        // TODO(foot-lock-ik): Pin planted feet to the ground to remove the sliding that speed
        // matching and sync sets leave behind (turns, starts and stops, slopes). Plan: per-clip
        // foot contact ranges (baked or authored, the same data as footstep events); a
        // closed-form two-bone IK solver (law of cosines, pole from the animated knee) applied
        // to the pose `evaluateLocalPose` returns; and per-foot lock, hold, and release state
        // that fades IK weight out on lift-off and releases early on over-stretch. Open
        // question: ground targets passed in by the game each frame versus a ground-height
        // callback, since the ground query belongs to the game's world.

        /// Returns true if `layer` crossed `event_time_seconds` during the most recent `update()`
        /// call (including across looping wraps and final one-shot completion ticks).
        pub fn didCrossTime(self: *const Self, layer: Layer, event_time_seconds: f32) bool {
            return didCrossLayerTime(
                self.layers[@as(usize, layerIndex(layer))],
                event_time_seconds,
            );
        }

        /// Returns true if `layer` crossed `normalized_time` in `[0, 1]` during the most recent
        /// `update()` call (useful for hit frames, footsteps, and VFX triggers).
        pub fn didCrossNormalizedTime(self: *const Self, layer: Layer, normalized_time: f32) bool {
            return didCrossLayerNormalizedTime(
                self.layers[@as(usize, layerIndex(layer))],
                normalized_time,
            );
        }
    };
}

/// Starts `entries` on a layer. `keep_phase_if_same_clip` gives `play` its idempotent re-entry;
/// `playSynced` always starts over, because a set's members change every tick and steering
/// belongs to `setSyncEntries`.
fn playLayer(
    layers: []AnimationLayer,
    transition: *TransitionState,
    layer_index: u32,
    entries: []const SyncEntry,
    options: PlayOptions,
    keep_phase_if_same_clip: bool,
) void {
    assert(layer_index < layers.len);
    assert(entries.len > 0);
    assert(entries.len <= sync_clip_count_max);
    assert(std.math.isFinite(options.speed));
    assert(options.speed >= 0.0);
    assert(options.weight >= 0.0);
    assert(options.weight <= 1.0);
    assert(std.math.isFinite(options.transition_seconds));
    assert(options.transition_seconds >= 0.0);
    assert(std.math.isFinite(options.blend_out_seconds));
    assert(options.blend_out_seconds >= 0.0);

    const layer = &layers[@as(usize, layer_index)];

    // Idempotent re-entry for an active, unfinished clip: keep phase, update play options.
    if (keep_phase_if_same_clip and
        entries.len == 1 and
        layer.clip_count == 1 and
        layer.clips[0] == entries[0].clip and
        !options.restart and
        !layer.exiting and
        !layer.stopping and
        !layer.finished)
    {
        layer.speed = options.speed;
        layer.active_looping = options.loop;
        layer.blend_out_seconds = options.blend_out_seconds;
        layer.extract_root_motion = options.extract_root_motion;
        if (layer.blend_mode == .additive) {
            setLayerWeightImpl(layers, layer_index, options.weight, options.transition_seconds);
        } else {
            layer.weight = options.weight;
            layer.target_weight = options.weight;
            layer.weight_fade_rate = 0.0;
        }
        return;
    }

    // Preserve a pending start phase if `play` runs twice before `update` (e.g. sprint toggle).
    const outgoing_phase: f32 = layer.pending_start_phase orelse
        if (layer.isPlaying() and layer.cycle_seconds > 0.0) layer.phase else 0.0;
    const pending_phase: ?f32 = switch (options.start_phase) {
        .zero => null,
        .match_layer => outgoing_phase,
        .normalized => |value| blk: {
            assert(value >= 0.0);
            assert(value <= 1.0);
            break :blk value;
        },
    };

    const previous_weight = layer.weight;
    layer.setClipEntries(entries);
    layer.phase = 0.0;
    layer.previous_phase = 0.0;
    layer.cycle_seconds = 0.0;
    layer.pending_start_phase = pending_phase;
    layer.active_looping = options.loop;
    layer.extract_root_motion = options.extract_root_motion;
    layer.speed = options.speed;
    layer.blend_out_seconds = options.blend_out_seconds;
    layer.exiting = false;
    layer.stopping = false;
    layer.finished = false;
    layer.advanced_this_tick = false;
    layer.wrapped_this_tick = false;
    layer.completed_full_loop_this_tick = false;
    layer.target_weight = options.weight;

    switch (layer.blend_mode) {
        .override => {
            layer.weight = options.weight;
            layer.weight_fade_rate = 0.0;
            if (options.transition_seconds > 0.0) {
                queueTransition(
                    transition,
                    layer,
                    options.transition_seconds,
                    transition.last_update_delta_seconds,
                );
            }
        },
        .additive => {
            if (options.transition_seconds > 0.0 and previous_weight > 0.0) {
                // Swapping clips on an already-visible additive layer: dead-blend from the
                // rendered pose so back-to-back hit reactions never hard-cut.
                layer.weight = options.weight;
                layer.weight_fade_rate = 0.0;
                queueTransition(
                    transition,
                    layer,
                    options.transition_seconds,
                    transition.last_update_delta_seconds,
                );
            } else if (options.transition_seconds > 0.0) {
                layer.weight_fade_rate =
                    (options.weight - layer.weight) / options.transition_seconds;
            } else {
                layer.weight = options.weight;
                layer.weight_fade_rate = 0.0;
            }
        },
    }
}

fn setSyncEntriesImpl(
    layers: []AnimationLayer,
    transition: *TransitionState,
    layer_index: u32,
    entries: []const SyncEntry,
    options: SyncEntriesOptions,
) void {
    assert(layer_index < layers.len);
    assert(std.math.isFinite(options.transition_seconds));
    assert(options.transition_seconds >= 0.0);

    const layer = &layers[@as(usize, layer_index)];
    // An exiting one-shot or a fading additive layer is shutting down; swapping its clips would
    // shift late events and could queue a transition on a layer that is going away.
    if (!layer.isPlaying() or layer.exiting or layer.stopping) return;
    layer.setClipEntries(entries);
    // A layer at zero visual weight (exiting, or an additive fade at 0) has nothing to blend from.
    if (options.transition_seconds > 0.0 and layer.weight > 0.0) {
        queueTransition(
            transition,
            layer,
            options.transition_seconds,
            transition.last_update_delta_seconds,
        );
    }
}

/// Root travel of `layer`'s clip set over its latest advance: every clip covers the same phase
/// interval at its own duration, and the per-clip deltas blend by set weight.
fn layerRootMotion(
    store: *const AnimationStore,
    skeleton_record: SkeletonRecord,
    layer: *const AnimationLayer,
    wrap_count: u32,
) RootMotionDelta {
    assert(layer.isPlaying());
    assert(skeleton_record.root_motion_node != root_motion_node_none);

    var blended = RootMotionDelta.identity;
    var weight_sum: f32 = 0.0;
    for (layer.activeClips(), layer.activeClipWeights()) |clip, weight| {
        const clip_record = store.clipRecord(clip);
        const duration_seconds = clip_record.duration_seconds;
        // A zero-length clip has no travel and cannot wrap.
        const clip_wrap_count: u32 = if (duration_seconds > 0.0) wrap_count else 0;
        const clip_root_motion = store.clipRootMotionBetween(
            skeleton_record,
            clip_record,
            layer.previous_phase * duration_seconds,
            layer.phase * duration_seconds,
            clip_wrap_count,
        );
        // Running normalized blend: the first clip replaces identity, later clips mix in.
        weight_sum += weight;
        blended = blendRootMotion(blended, clip_root_motion, weight / weight_sum);
    }
    return blended;
}

/// Seconds per cycle of `layer`'s clip set: the weighted mean of its clip durations, so the
/// shared phase moves at the blended stride rate. Clips must be valid.
fn layerCycleSeconds(store: *const AnimationStore, layer: *const AnimationLayer) f32 {
    assert(layer.isPlaying());
    var cycle_seconds: f32 = 0.0;
    for (layer.activeClips(), layer.activeClipWeights()) |clip, weight| {
        cycle_seconds += weight * store.clipDuration(clip);
    }
    assert(cycle_seconds >= 0.0);
    return cycle_seconds;
}

/// Returns false when any clip of `layer` is stale or targets another skeleton, in which case
/// the layer must not sample (a set is only coherent when every member is live).
fn layerClipsMatchSkeleton(
    store: *const AnimationStore,
    skeleton: SkeletonHandle,
    layer: *const AnimationLayer,
) bool {
    assert(layer.isPlaying());
    for (layer.activeClips()) |clip| {
        if (!store.isClipValid(clip)) return false;
        if (store.clipSkeleton(clip) != skeleton) return false;
    }
    return true;
}

fn stopLayerImpl(
    layers: []AnimationLayer,
    transition: *TransitionState,
    layer_index: u32,
    transition_seconds: f32,
) void {
    assert(layer_index < layers.len);
    assert(std.math.isFinite(transition_seconds));
    assert(transition_seconds >= 0.0);

    const layer = &layers[@as(usize, layer_index)];
    if (!layer.isPlaying()) {
        layer.clearPlayback(false);
        return;
    }

    switch (layer.blend_mode) {
        .override => {
            if (transition_seconds > 0.0 and layer.weight > 0.0) {
                queueTransition(
                    transition,
                    layer,
                    transition_seconds,
                    transition.last_update_delta_seconds,
                );
            }
            layer.clearPlayback(false);
        },
        .additive => {
            if (transition_seconds <= 0.0 or layer.weight <= 0.0) {
                layer.clearPlayback(false);
                return;
            }
            layer.stopping = true;
            layer.finished = false;
            layer.target_weight = 0.0;
            layer.weight_fade_rate = -layer.weight / transition_seconds;
        },
    }
}

fn setLayerSpeedImpl(layers: []AnimationLayer, layer_index: u32, speed: f32) void {
    assert(layer_index < layers.len);
    assert(std.math.isFinite(speed));
    assert(speed >= 0.0);
    layers[@as(usize, layer_index)].speed = speed;
}

fn setLayerWeightImpl(
    layers: []AnimationLayer,
    layer_index: u32,
    target_weight: f32,
    fade_seconds: f32,
) void {
    assert(layer_index < layers.len);
    assert(target_weight >= 0.0);
    assert(target_weight <= 1.0);
    assert(std.math.isFinite(fade_seconds));
    assert(fade_seconds >= 0.0);

    const layer = &layers[@as(usize, layer_index)];
    layer.target_weight = target_weight;
    if (fade_seconds > 0.0) {
        layer.weight_fade_rate = (target_weight - layer.weight) / fade_seconds;
    } else {
        layer.weight = target_weight;
        layer.weight_fade_rate = 0.0;
    }
}

fn updateLayers(
    skeleton: SkeletonHandle,
    layers: []AnimationLayer,
    layer_names: []const [:0]const u8,
    transition: *TransitionState,
    store: *const AnimationStore,
    delta_seconds: f32,
) RootMotionDelta {
    assert(layers.len == layer_names.len);
    assert(std.math.isFinite(delta_seconds));
    assert(delta_seconds >= 0.0);

    if (!store.isSkeletonValid(skeleton)) {
        for (layers) |*layer| {
            layer.triggered_transition = false;
            layer.clearPlayback(false);
        }
        transition.transition_active = false;
        transition.pending_snapshot = false;
        return .identity;
    }
    const skeleton_record = store.skeletonRecord(skeleton);
    var root_motion = RootMotionDelta.identity;

    // Resolve any transition masks queued since the last update/evaluate.
    resolvePendingLayerMasks(skeleton, layers, layer_names, transition, store);

    // Advance active or queued transition clocks before layer updates; any automatic exit
    // triggered inside the loop below seeds elapsed with `delta_seconds` directly so it advances
    // on the same frame without holding for an extra tick.
    if (transition.pending_snapshot) {
        transition.pending_transition_elapsed_seconds += delta_seconds;
    } else if (transition.transition_active) {
        transition.transition_elapsed_seconds += delta_seconds;
        if (transition.transition_elapsed_seconds >= transition.transition_duration_seconds) {
            transition.transition_active = false;
            transition.transition_elapsed_seconds = 0.0;
            transition.transition_duration_seconds = 0.0;
            transition.transition_mask = .empty;
        }
    }

    transition.pending_pose_delta_seconds += delta_seconds;
    transition.last_update_delta_seconds = delta_seconds;

    for (layers, layer_names) |*layer, layer_name| {
        layer.advanced_this_tick = false;
        layer.wrapped_this_tick = false;
        layer.completed_full_loop_this_tick = false;

        // A stale or mismatched mask on a live skeleton is a lifetime bug (e.g. mask created
        // after a rewound mark): panic in safe modes, fail closed in unsafe release builds.
        if (!validateLayerMask(store, skeleton, layer.mask, layer_name)) {
            layer.clearPlayback(false);
            continue;
        }

        if (!layer.isPlaying()) continue;
        if (!layerClipsMatchSkeleton(store, skeleton, layer)) {
            layer.clearPlayback(false);
            continue;
        }

        const cycle_seconds = layerCycleSeconds(store, layer);
        resolvePendingStartPhase(layer, cycle_seconds);

        const scaled_delta = delta_seconds * layer.speed;
        layer.previous_phase = layer.phase;
        layer.cycle_seconds = cycle_seconds;
        layer.advanced_this_tick = scaled_delta > 0.0;

        var wrap_count: u32 = 0;
        if (cycle_seconds > 0.0) {
            const phase_delta = scaled_delta / cycle_seconds;
            const raw_phase = layer.phase + phase_delta;
            if (layer.active_looping) {
                if (phase_delta >= 1.0) {
                    layer.completed_full_loop_this_tick = true;
                    layer.wrapped_this_tick = true;
                }
                if (raw_phase >= 1.0) {
                    layer.wrapped_this_tick = true;
                    // Saturates instead of overflowing on absurd ticks; `power` stays bounded.
                    wrap_count = @max(std.math.lossyCast(u32, @floor(raw_phase)), 1);
                }
                layer.phase = wrapPhase(raw_phase);
            } else if (raw_phase >= 1.0) {
                layer.phase = 1.0;
                layer.finished = true;
            } else {
                layer.phase = raw_phase;
            }
        } else if (layer.active_looping) {
            layer.phase = 0.0;
        } else {
            // A zero-length one-shot finishes on its first update and rests at its end.
            layer.phase = 1.0;
            layer.finished = true;
        }
        const time_seconds = layer.phase * cycle_seconds;

        // Advance explicit weight ramps (additive fade-in/out or `setLayerWeight`).
        if (layer.weight_fade_rate != 0.0) {
            const next_weight = layer.weight + layer.weight_fade_rate * delta_seconds;
            const reached_target = (layer.weight_fade_rate > 0.0 and
                next_weight >= layer.target_weight) or
                (layer.weight_fade_rate < 0.0 and next_weight <= layer.target_weight);
            if (reached_target) {
                layer.weight = layer.target_weight;
                layer.weight_fade_rate = 0.0;
            } else {
                layer.weight = std.math.clamp(next_weight, 0.0, 1.0);
            }
        }

        // Root motion blends bottom-up like override poses, so a full-weight layer that covers
        // the root without extracting (an in-place hit reaction) stops travel from layers below.
        // It is captured before the blend-out block zeroes `weight`, so the tick that starts an
        // exit still moves; author travel to finish before the blend-out window.
        const extracts_root_motion = layerExtractsRootMotion(layer, skeleton_record, layer_name);
        if (skeleton_record.root_motion_node != root_motion_node_none and
            layer.blend_mode == .override and
            layer.weight > 0.0)
        {
            const mask_bits = store.maskBitsForSkeleton(skeleton, layer.mask);
            if (mask_bits.isSet(@as(usize, skeleton_record.root_motion_node))) {
                const layer_root_motion = if (extracts_root_motion)
                    layerRootMotion(store, skeleton_record, layer, wrap_count)
                else
                    RootMotionDelta.identity;
                root_motion = blendRootMotion(root_motion, layer_root_motion, layer.weight);
            }
        }

        // Lead-in exit for non-looping clips with `blend_out_seconds > 0`.
        if (!layer.active_looping and layer.blend_out_seconds > 0.0 and !layer.stopping) {
            const exit_start = @max(cycle_seconds - layer.blend_out_seconds, 0.0);
            switch (layer.blend_mode) {
                .override => {
                    if (!layer.exiting and time_seconds >= exit_start) {
                        const exit_duration = if (cycle_seconds > 0.0)
                            @min(layer.blend_out_seconds, cycle_seconds)
                        else
                            layer.blend_out_seconds;
                        if (layer.weight > 0.0 and exit_duration > 0.0) {
                            queueTransition(transition, layer, exit_duration, delta_seconds);
                        }
                        // Drop visual weight immediately so dead blending eases out cleanly,
                        // while keeping the clock running for late `didCross*` events.
                        layer.exiting = true;
                        layer.weight = 0.0;
                        layer.target_weight = 0.0;
                        layer.weight_fade_rate = 0.0;
                    }
                    if (layer.exiting and layer.finished) {
                        layer.clearPlayback(true);
                        continue;
                    }
                },
                .additive => {
                    if (cycle_seconds <= 0.0) {
                        layer.stopping = true;
                        layer.target_weight = 0.0;
                        layer.weight_fade_rate = -layer.weight / layer.blend_out_seconds;
                    } else if (time_seconds >= exit_start) {
                        const fade_window = @min(layer.blend_out_seconds, cycle_seconds);
                        const remaining = @max(cycle_seconds - time_seconds, 0.0);
                        const ratio = std.math.clamp(remaining / fade_window, 0.0, 1.0);
                        layer.weight = @min(layer.weight, layer.target_weight * ratio);
                        layer.weight_fade_rate = 0.0;
                        if (layer.finished) {
                            layer.clearPlayback(true);
                            continue;
                        }
                    }
                },
            }
        }

        if (layer.stopping and layer.weight <= 0.0) {
            layer.clearPlayback(false);
        }
    }

    // Resolve any exit transition masks queued during the loop above.
    resolvePendingLayerMasks(skeleton, layers, layer_names, transition, store);
    return root_motion;
}

fn evaluateLayersLocalPose(
    skeleton: SkeletonHandle,
    layers: []AnimationLayer,
    layer_names: []const [:0]const u8,
    transition: *TransitionState,
    store: *const AnimationStore,
    workspace: *PoseWorkspace,
    pose: PoseView,
) ?[]LocalTransform {
    assert(layers.len == layer_names.len);
    if (!store.isSkeletonValid(skeleton)) return null;

    const skeleton_record = store.skeletonRecord(skeleton);
    const node_count: usize = @as(usize, skeleton_record.node_count);
    assert(workspace.capacity() >= skeleton_record.node_count);

    const pose_slices_aligned = pose.previous.len == pose.current.len and
        pose.snapshot.len == pose.current.len and
        pose.snapshot_velocity.len == pose.current.len;
    const pose_slices_fit = pose_slices_aligned and pose.current.len >= node_count;
    if (!pose_slices_fit and std.debug.runtime_safety) {
        std.debug.panic(
            "PoseView stride ({d}) is too small or misaligned for skeleton node count ({d})",
            .{ pose.current.len, node_count },
        );
    }

    const needs_pose_init = pose_slices_fit and
        (!transition.pose_bound or pose.skeleton.* != skeleton);
    if (!pose_slices_fit or needs_pose_init) {
        // First evaluation for a newly spawned `Animator`, a recycled/cleared slot, or an
        // undersized slot in unsafe release builds: drop pre-bind/active transition state so a
        // new spawn never blends out of a previous occupant's pose.
        clearTransitionState(layers, transition);
    }
    const pose_valid = pose_slices_fit;

    // 1. Capture pending dead-blend snapshot from last frame's rendered pose BEFORE sampling.
    if (transition.pending_snapshot) {
        resolvePendingLayerMasks(skeleton, layers, layer_names, transition, store);
        if (transition.pending_transition_mask.count() > 0) {
            const expired = transition.pending_transition_elapsed_seconds >=
                transition.pending_transition_duration_seconds;
            if (expired) {
                // Transition already expired (e.g., entity was culled off-screen); snap cleanly.
                transition.transition_active = false;
                transition.transition_mask = .empty;
                transition.transition_elapsed_seconds = 0.0;
                transition.transition_duration_seconds = 0.0;
            } else {
                captureDeadBlendSnapshot(pose, node_count);
                if (transition.transition_active) {
                    transition.transition_mask.setUnion(transition.pending_transition_mask);
                } else {
                    transition.transition_mask = transition.pending_transition_mask;
                }
                transition.transition_duration_seconds =
                    transition.pending_transition_duration_seconds;
                transition.transition_elapsed_seconds =
                    transition.pending_transition_elapsed_seconds;
                transition.transition_active = true;
            }
        }
        transition.pending_snapshot = false;
        transition.pending_transition_mask = .empty;
        transition.pending_transition_elapsed_seconds = 0.0;
        transition.pending_transition_duration_seconds = 0.0;
    }

    // 2. Sample fresh target pose from all active layers.
    const target_pose = workspace.base_pose[0..node_count];
    const layer_pose = workspace.layer_pose[0..node_count];
    const scratch_pose = workspace.scratch_pose[0..node_count];
    const sync_pose = workspace.sync_pose[0..node_count];

    var base_initialized = false;
    for (layers, layer_names) |*layer, layer_name| {
        if (!layer.isPlaying() or layer.weight <= 0.0) continue;
        if (!layerClipsMatchSkeleton(store, skeleton, layer)) continue;

        // Panic in safe modes and fail closed in unsafe release builds on stale/mismatched masks.
        var mask_bits: ?*const BoneMask = null;
        if (layer.mask != .all) {
            if (!validateLayerMask(store, skeleton, layer.mask, layer_name)) continue;
            mask_bits = &store.masks[@as(usize, layer.mask.slotIndex())].bits;
        }

        resolvePendingStartPhase(layer, layerCycleSeconds(store, layer));

        const direct_to_base = !base_initialized and layer.blend_mode == .override and
            mask_bits == null and layer.weight >= 1.0;
        const sample_target = if (direct_to_base) target_pose else layer_pose;

        sampleLayerClips(store, skeleton, layer, .current_phase, sample_target, sync_pose);
        if (layerExtractsRootMotion(layer, skeleton_record, layer_name)) {
            // Travel is reported by `update`, so the pose keeps the root at rest; scale stays as
            // sampled because root motion carries no scale.
            const root_node: usize = @as(usize, skeleton_record.root_motion_node);
            const root_rest = store.restPosesSlice(skeleton_record)[root_node];
            sample_target[root_node].translation = root_rest.translation;
            sample_target[root_node].rotation = root_rest.rotation;
        }

        if (direct_to_base) {
            base_initialized = true;
            continue;
        }

        if (!base_initialized) {
            store.resetPose(skeleton, target_pose);
            base_initialized = true;
        }

        switch (layer.blend_mode) {
            .override => {
                if (mask_bits) |bits| {
                    blendPosesMasked(target_pose, layer_pose, layer.weight, bits, target_pose);
                } else if (layer.weight >= 1.0) {
                    @memcpy(target_pose, layer_pose);
                } else {
                    blendPoses(target_pose, layer_pose, layer.weight, target_pose);
                }
            },
            .additive => {
                if (layer.additive_reference == .clip_first_frame) {
                    sampleLayerClips(store, skeleton, layer, .first_frame, scratch_pose, sync_pose);
                } else {
                    store.resetPose(skeleton, scratch_pose);
                }
                applyAdditivePose(
                    target_pose,
                    layer_pose,
                    scratch_pose,
                    layer.weight,
                    mask_bits,
                    target_pose,
                );
            },
        }
    }

    if (!base_initialized) {
        store.resetPose(skeleton, target_pose);
    }

    // 3. Apply masked dead-blend transition from decaying snapshot toward fresh `target_pose`.
    if (transition.transition_active and pose_valid) {
        if (transition.transition_elapsed_seconds >= transition.transition_duration_seconds or
            transition.transition_duration_seconds <= 0.0)
        {
            transition.transition_active = false;
            transition.transition_mask = .empty;
            transition.transition_elapsed_seconds = 0.0;
            transition.transition_duration_seconds = 0.0;
        } else {
            applyDeadBlendMasked(
                pose.snapshot[0..node_count],
                pose.snapshot_velocity[0..node_count],
                target_pose,
                &transition.transition_mask,
                transition.transition_elapsed_seconds,
                transition.transition_duration_seconds,
                target_pose,
            );
        }
    }

    // 4. Record pose history for future transitions (only rotate `previous` when time moved).
    transition.last_update_delta_seconds = 0.0;
    if (pose_valid) {
        if (needs_pose_init) {
            pose.skeleton.* = skeleton;
            pose.previous_delta_seconds.* = 0.0;
            @memcpy(pose.current[0..node_count], target_pose);
            @memcpy(pose.previous[0..node_count], target_pose);
            @memcpy(pose.snapshot[0..node_count], target_pose);
            @memset(pose.snapshot_velocity[0..node_count], .{});
            transition.pending_pose_delta_seconds = 0.0;
            transition.pose_bound = true;
        } else {
            if (transition.pending_pose_delta_seconds > 0.0) {
                @memcpy(pose.previous[0..node_count], pose.current[0..node_count]);
                pose.previous_delta_seconds.* = transition.pending_pose_delta_seconds;
                transition.pending_pose_delta_seconds = 0.0;
            }
            @memcpy(pose.current[0..node_count], target_pose);
        }
    }

    return target_pose;
}

const LayerSampleTime = enum {
    /// Each clip at `phase * its duration`, as the layer plays.
    current_phase,
    /// Each clip's first frame, the reference pose for `.clip_first_frame` additive layers.
    first_frame,
};

/// Samples `layer`'s clip set into `out_locals`, blending clips after the first through
/// `temporary_locals` by set weight. A single clip samples exactly like `sampleClip`.
fn sampleLayerClips(
    store: *const AnimationStore,
    skeleton: SkeletonHandle,
    layer: *const AnimationLayer,
    sample_time: LayerSampleTime,
    out_locals: []LocalTransform,
    temporary_locals: []LocalTransform,
) void {
    assert(layer.isPlaying());
    assert(out_locals.len == temporary_locals.len);
    assert(out_locals.ptr != temporary_locals.ptr);

    var weight_sum: f32 = 0.0;
    for (layer.activeClips(), layer.activeClipWeights(), 0..) |clip, weight, clip_index| {
        const target = if (clip_index == 0) out_locals else temporary_locals;
        store.resetPose(skeleton, target);
        switch (sample_time) {
            .current_phase => store.sampleClip(
                clip,
                layer.phase * store.clipDuration(clip),
                layer.active_looping,
                target,
            ),
            .first_frame => store.sampleClip(clip, 0.0, false, target),
        }
        // Running normalized blend: the first clip seeds the pose, later clips mix in.
        weight_sum += weight;
        if (clip_index > 0) {
            blendPoses(out_locals, temporary_locals, weight / weight_sum, out_locals);
        }
    }
}

fn didCrossLayerTime(layer: AnimationLayer, event_time_seconds: f32) bool {
    assert(std.math.isFinite(event_time_seconds));
    assert(event_time_seconds >= 0.0);

    if (!layer.advanced_this_tick or layer.cycle_seconds <= 0.0) return false;
    if (event_time_seconds > layer.cycle_seconds) return false;
    return didCrossLayerPhase(layer, event_time_seconds / layer.cycle_seconds);
}

fn didCrossLayerNormalizedTime(layer: AnimationLayer, normalized_time: f32) bool {
    assert(normalized_time >= 0.0);
    assert(normalized_time <= 1.0);

    if (!layer.advanced_this_tick or layer.cycle_seconds <= 0.0) return false;
    return didCrossLayerPhase(layer, normalized_time);
}

/// Compares in phase space so normalized events never round-trip through seconds.
fn didCrossLayerPhase(layer: AnimationLayer, event_phase: f32) bool {
    assert(layer.advanced_this_tick);
    assert(event_phase >= 0.0);
    assert(event_phase <= 1.0);

    if (layer.completed_full_loop_this_tick) return true;

    const previous = layer.previous_phase;
    const current = layer.phase;
    if (layer.wrapped_this_tick) {
        return event_phase > previous or event_phase <= current;
    }
    if (event_phase == 0.0) {
        return previous == 0.0 and current > 0.0;
    }
    return event_phase > previous and event_phase <= current;
}

fn clearTransitionState(layers: []AnimationLayer, transition: *TransitionState) void {
    transition.pending_snapshot = false;
    transition.pending_transition_mask = .empty;
    transition.pending_transition_elapsed_seconds = 0.0;
    transition.pending_transition_duration_seconds = 0.0;
    transition.transition_active = false;
    transition.transition_mask = .empty;
    transition.transition_elapsed_seconds = 0.0;
    transition.transition_duration_seconds = 0.0;
    for (layers) |*layer| layer.triggered_transition = false;
}

fn queueTransition(
    transition: *TransitionState,
    layer: *AnimationLayer,
    transition_seconds: f32,
    initial_elapsed_seconds: f32,
) void {
    assert(transition_seconds > 0.0);
    assert(initial_elapsed_seconds >= 0.0);
    layer.triggered_transition = true;
    transition.pending_snapshot = true;
    transition.pending_transition_duration_seconds = transition_seconds;
    transition.pending_transition_elapsed_seconds = initial_elapsed_seconds;
}

fn validateLayerMask(
    store: *const AnimationStore,
    skeleton: SkeletonHandle,
    mask: MaskHandle,
    layer_name: [:0]const u8,
) bool {
    if (mask == .all) return true;
    if (store.isMaskValid(mask) and store.maskRecord(mask).skeleton == skeleton) return true;
    if (std.debug.runtime_safety) {
        std.debug.panic(
            "Stale or mismatched MaskHandle on Animator layer '{s}'",
            .{layer_name},
        );
    }
    return false;
}

fn resolvePendingLayerMasks(
    skeleton: SkeletonHandle,
    layers: []AnimationLayer,
    layer_names: []const [:0]const u8,
    transition: *TransitionState,
    store: *const AnimationStore,
) void {
    assert(layers.len == layer_names.len);
    for (layers, layer_names) |*layer, layer_name| {
        if (!layer.triggered_transition) continue;
        if (!validateLayerMask(store, skeleton, layer.mask, layer_name)) {
            layer.triggered_transition = false;
            continue;
        }
        const resolved = store.maskBitsForSkeleton(skeleton, layer.mask);
        transition.pending_transition_mask.setUnion(resolved);
        layer.triggered_transition = false;
    }
}

fn resolvePendingStartPhase(layer: *AnimationLayer, cycle_seconds: f32) void {
    const pending = layer.pending_start_phase orelse return;
    assert(pending >= 0.0);
    assert(pending <= 1.0);
    layer.phase = if (cycle_seconds > 0.0) pending else 0.0;
    layer.previous_phase = layer.phase;
    layer.cycle_seconds = cycle_seconds;
    layer.pending_start_phase = null;
}

// ============================================================================
// Dead Blending Helpers (Daniel Holden, closed-form exponential velocity decay)
// ============================================================================

fn captureDeadBlendSnapshot(pose: PoseView, node_count: usize) void {
    assert(pose.current.len >= node_count);
    assert(pose.previous.len >= node_count);
    assert(pose.snapshot.len >= node_count);
    assert(pose.snapshot_velocity.len >= node_count);

    @memcpy(pose.snapshot[0..node_count], pose.current[0..node_count]);

    if (pose.previous_delta_seconds.* <= 1e-4) {
        @memset(pose.snapshot_velocity[0..node_count], .{});
        return;
    }

    const inverse_delta = 1.0 / pose.previous_delta_seconds.*;
    assert(std.math.isFinite(inverse_delta));
    // Cap angular velocity at 2 rev/sec so hard cuts or teleports never windmill a limb.
    const angular_speed_max: f32 = 4.0 * std.math.pi;

    for (0..node_count) |node_index| {
        const current = pose.current[node_index];
        const previous = pose.previous[node_index];
        pose.snapshot_velocity[node_index] = .{
            .translation = current.translation.sub(previous.translation).scale(inverse_delta),
            .angular = quaternionAngularVelocity(
                previous.rotation,
                current.rotation,
                inverse_delta,
                angular_speed_max,
            ),
            .scale = current.scale.sub(previous.scale).scale(inverse_delta),
        };
    }
}

fn quaternionAngularVelocity(
    from: Quaternion,
    to: Quaternion,
    inverse_delta: f32,
    angular_speed_max: f32,
) Vec3 {
    var delta_rotation = to.mul(from.conjugate()).normalize();
    if (delta_rotation.w < 0.0) {
        delta_rotation = .{
            .x = -delta_rotation.x,
            .y = -delta_rotation.y,
            .z = -delta_rotation.z,
            .w = -delta_rotation.w,
        };
    }

    const axis_sin = Vec3{ .x = delta_rotation.x, .y = delta_rotation.y, .z = delta_rotation.z };
    const sin_half = axis_sin.length();
    const rotation_vector: Vec3 = if (sin_half < 1e-5)
        axis_sin.scale(2.0)
    else blk: {
        const half_angle = std.math.atan2(sin_half, delta_rotation.w);
        break :blk axis_sin.scale((2.0 * half_angle) / sin_half);
    };

    const angular_velocity = rotation_vector.scale(inverse_delta);
    const speed = angular_velocity.length();
    if (speed > angular_speed_max) {
        return angular_velocity.scale(angular_speed_max / speed);
    }
    return angular_velocity;
}

fn quaternionFromRotationVector(rotation_vector: Vec3) Quaternion {
    const angle = rotation_vector.length();
    if (angle < 1e-5) {
        const approx: Quaternion = .{
            .x = 0.5 * rotation_vector.x,
            .y = 0.5 * rotation_vector.y,
            .z = 0.5 * rotation_vector.z,
            .w = 1.0,
        };
        return approx.normalize();
    }
    const half_angle = 0.5 * angle;
    const scale = @sin(half_angle) / angle;
    return .{
        .x = rotation_vector.x * scale,
        .y = rotation_vector.y * scale,
        .z = rotation_vector.z * scale,
        .w = @cos(half_angle),
    };
}

fn applyDeadBlendMasked(
    snapshot: []const LocalTransform,
    snapshot_velocity: []const NodeVelocity,
    target_pose: []const LocalTransform,
    mask: *const BoneMask,
    elapsed_seconds: f32,
    duration_seconds: f32,
    out_pose: []LocalTransform,
) void {
    assert(snapshot.len == snapshot_velocity.len);
    assert(snapshot.len == target_pose.len);
    assert(snapshot.len == out_pose.len);
    assert(duration_seconds > 0.0);
    assert(elapsed_seconds >= 0.0);

    // Closed-form integral of exponentially decaying velocity `v(t) = v0 * exp(-lambda * t)`:
    // half-life = 0.25 * duration decays outgoing motion smoothly to ~6% by the end of the blend.
    const decay_half_life = @max(duration_seconds * 0.25, 0.02);
    const decay_rate = std.math.ln2 / decay_half_life;
    const extrapolation_time = (1.0 - @exp(-decay_rate * elapsed_seconds)) / decay_rate;

    // Smoothstep `3*u^2 - 2*u^3` gives zero slope at both entry and exit (C1 continuous).
    const raw_alpha = std.math.clamp(elapsed_seconds / duration_seconds, 0.0, 1.0);
    const smooth_alpha = raw_alpha * raw_alpha * (3.0 - 2.0 * raw_alpha);

    for (0..target_pose.len) |node_index| {
        if (!mask.isSet(node_index)) {
            out_pose[node_index] = target_pose[node_index];
            continue;
        }
        const snap = snapshot[node_index];
        const velocity = snapshot_velocity[node_index];
        const delta_rotation = quaternionFromRotationVector(
            velocity.angular.scale(extrapolation_time),
        );
        const extrapolated: LocalTransform = .{
            .translation = snap.translation.add(velocity.translation.scale(extrapolation_time)),
            .rotation = delta_rotation.mul(snap.rotation).normalize(),
            .scale = snap.scale.add(velocity.scale.scale(extrapolation_time)),
        };
        out_pose[node_index] = LocalTransform.lerp(
            extrapolated,
            target_pose[node_index],
            smooth_alpha,
        );
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn bumpGenerations(generations: []u32, start_slot: u32, end_slot: u32) void {
    assert(start_slot <= end_slot);
    assert(end_slot <= generations.len);
    for (start_slot..end_slot) |slot_usize| {
        generations[slot_usize] +%= 1;
        if (generations[slot_usize] == 0) generations[slot_usize] = 1;
    }
}

// ============================================================================
// Root Motion Helpers
// ============================================================================

const UniformRigidFrame = struct {
    rotation: Quaternion,
    translation: Vec3,
    scale: f32,
};

/// Splits `matrix` into rotation, translation, and one uniform scale. Returns `null` for
/// degenerate, non-uniform, sheared, or mirrored bases, which no rigid delta can pass through.
fn decomposeUniformRigidMatrix(matrix: Mat4) ?UniformRigidFrame {
    const columns = matrix.columns;
    const axis_x = Vec3.init(columns[0][0], columns[0][1], columns[0][2]);
    const axis_y = Vec3.init(columns[1][0], columns[1][1], columns[1][2]);
    const axis_z = Vec3.init(columns[2][0], columns[2][1], columns[2][2]);
    const scale = axis_x.length();
    if (!std.math.isFinite(scale) or scale <= 1e-8) return null;

    // Relative tolerance absorbs float noise from multiplying several authored ancestors.
    const tolerance: f32 = 5e-4;
    if (@abs(axis_y.length() - scale) > tolerance * scale) return null;
    if (@abs(axis_z.length() - scale) > tolerance * scale) return null;

    const unit_x = axis_x.normalize();
    const unit_y = axis_y.normalize();
    const unit_z = axis_z.normalize();
    if (@abs(unit_x.dot(unit_y)) > tolerance) return null;
    if (@abs(unit_x.dot(unit_z)) > tolerance) return null;
    if (@abs(unit_y.dot(unit_z)) > tolerance) return null;
    if (unit_x.cross(unit_y).dot(unit_z) <= 0.0) return null;

    return .{
        .rotation = Quaternion.fromOrthonormalBasis(unit_x, unit_y, unit_z).normalize(),
        .translation = Vec3.init(columns[3][0], columns[3][1], columns[3][2]),
        .scale = scale,
    };
}

/// Re-expresses a parent-space root delta `local` in model space by conjugating it with the
/// root's rest model frame `S * R + c`. Derivation: the character frame is
/// `F(t) = M(t) * M_rest^-1` with `M(t) = P * T(t) * R(t) * S`, where the node's own scale `S`
/// is constant, so `S` cancels and `F(t) = P * G(t) * G_rest^-1 * P^-1` with rigid
/// `G = T * R`. Then `F(t0)^-1 * F(t1)` collapses to `W * (G(t0)^-1 * G(t1)) * W^-1` with the
/// frame `W = P * G_rest`: unanimated ancestors `P` contribute only their rest frame.
fn rootMotionToModelSpace(
    skeleton_record: SkeletonRecord,
    local: RigidTransform,
) RootMotionDelta {
    assert(skeleton_record.root_motion_node != root_motion_node_none);
    assert(skeleton_record.root_motion_rest_scale > 0.0);

    const frame_rotation = skeleton_record.root_motion_rest_rotation;
    const frame_origin = skeleton_record.root_motion_rest_translation;
    const rotation = frame_rotation.mul(local.rotation).mul(frame_rotation.conjugate()).normalize();
    const travel = frame_rotation.rotateVector(local.translation)
        .scale(skeleton_record.root_motion_rest_scale);
    // The rotation pivots on the root's rest position rather than the model origin.
    const pivot_correction = frame_origin.sub(rotation.rotateVector(frame_origin));
    return .{ .translation = pivot_correction.add(travel), .rotation = rotation };
}

/// Blends root motion like an override pose layer: `weight == 1` replaces `below`.
fn blendRootMotion(below: RootMotionDelta, above: RootMotionDelta, weight: f32) RootMotionDelta {
    assert(weight >= 0.0);
    assert(weight <= 1.0);
    if (weight >= 1.0) return above;
    return .{
        .translation = Vec3.lerp(below.translation, above.translation, weight),
        .rotation = Quaternion.nlerp(below.rotation, above.rotation, weight),
    };
}

/// Returns whether `layer` should strip and report root motion. Requesting it on an additive
/// layer or on a skeleton without a root motion node is a setup bug: it panics under
/// `std.debug.runtime_safety` and degrades to sampling the clip as authored otherwise.
fn layerExtractsRootMotion(
    layer: *const AnimationLayer,
    skeleton_record: SkeletonRecord,
    layer_name: [:0]const u8,
) bool {
    if (!layer.extract_root_motion) return false;
    if (layer.blend_mode != .override) {
        if (std.debug.runtime_safety) {
            std.debug.panic(
                "Animator layer '{s}' extracts root motion but is additive",
                .{layer_name},
            );
        }
        return false;
    }
    if (skeleton_record.root_motion_node == root_motion_node_none) {
        if (std.debug.runtime_safety) {
            std.debug.panic(
                "Animator layer '{s}' extracts root motion but the skeleton has no " ++
                    "root_motion_node",
                .{layer_name},
            );
        }
        return false;
    }
    return true;
}

fn convertTRSTransform(trs: glb.TRS) Error!LocalTransform {
    for (trs.translation) |entry| if (!std.math.isFinite(entry)) return error.InvalidSkeleton;
    for (trs.scale) |entry| if (!std.math.isFinite(entry)) return error.InvalidSkeleton;
    const rotation = normalizeQuaternionChecked(trs.rotation) catch return error.InvalidSkeleton;
    return LocalTransform.init(
        Vec3.fromArray(trs.translation),
        rotation,
        Vec3.fromArray(trs.scale),
    );
}

fn normalizeQuaternionChecked(raw: [4]f32) Error!Quaternion {
    for (raw) |entry| if (!std.math.isFinite(entry)) return error.InvalidAnimationData;
    const length_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
    if (!std.math.isFinite(length_sq) or length_sq <= 1e-12) return error.InvalidAnimationData;
    const quaternion: Quaternion = .{ .x = raw[0], .y = raw[1], .z = raw[2], .w = raw[3] };
    return quaternion.normalize();
}

/// Rest translation of a node that an animation moves.
fn restTranslation(document: *const glb.Document, gltf_node: u32) Error!Vec3 {
    assert(gltf_node < document.nodes.len);
    return switch (document.nodes[@as(usize, gltf_node)].transform) {
        .trs => |trs| (try convertTRSTransform(trs)).translation,
        .matrix => error.AnimatedMatrixNode,
    };
}

fn readVec3Value(
    document: *const glb.Document,
    accessor_index: u32,
    direct_slice: ?[]const [3]f32,
    element_index: usize,
) Error!Vec3 {
    const raw: [3]f32 = if (direct_slice) |slice| blk: {
        const entry = slice[element_index];
        for (entry) |component| if (!std.math.isFinite(component)) {
            return error.InvalidAnimationData;
        };
        break :blk entry;
    } else try document.readElement(accessor_index, [3]f32, @intCast(element_index), null);
    return Vec3.fromArray(raw);
}

fn readVec4Raw(
    document: *const glb.Document,
    accessor_index: u32,
    direct_slice: ?[]const [4]f32,
    element_index: usize,
) Error![4]f32 {
    if (direct_slice) |slice| {
        const entry = slice[element_index];
        for (entry) |component| if (!std.math.isFinite(component)) {
            return error.InvalidAnimationData;
        };
        return entry;
    }
    return document.readElement(accessor_index, [4]f32, @intCast(element_index), null);
}

fn validateTimelineOnce(
    document: *const glb.Document,
    input_accessor_index: u32,
    timeline_table: []ValidatedTimeline,
    timeline_count: *u32,
) Error!*ValidatedTimeline {
    for (timeline_table[0..@as(usize, timeline_count.*)]) |*entry| {
        if (entry.accessor_index == input_accessor_index) return entry;
    }

    const input_accessor = document.accessors[@as(usize, input_accessor_index)];
    const count = input_accessor.count;
    if (count == 0) return error.InvalidAnimationData;

    var min_time: f32 = 0.0;
    var previous_time: f32 = 0.0;
    if (document.accessorSlice(input_accessor_index, f32)) |direct| {
        const first = direct[0];
        if (!std.math.isFinite(first) or first < 0.0) return error.InvalidAnimationData;
        min_time = first;
        previous_time = first;
        for (direct[1..]) |current_time| {
            if (!std.math.isFinite(current_time) or current_time < previous_time) {
                return error.InvalidAnimationData;
            }
            previous_time = current_time;
        }
    } else {
        const first = try document.readElement(input_accessor_index, f32, 0, null);
        if (first < 0.0) return error.InvalidAnimationData;
        min_time = first;
        previous_time = first;
        for (1..@as(usize, count)) |index| {
            const current_time = try document.readElement(
                input_accessor_index,
                f32,
                @intCast(index),
                null,
            );
            if (current_time < previous_time) return error.InvalidAnimationData;
            previous_time = current_time;
        }
    }

    const slot = timeline_count.*;
    assert(slot < timeline_table.len);
    timeline_table[@as(usize, slot)] = .{
        .accessor_index = input_accessor_index,
        .min_time = min_time,
        .max_time = previous_time,
        .time_track_index = null,
    };
    timeline_count.* += 1;
    return &timeline_table[@as(usize, slot)];
}

fn vec3ApproxEqual(a: Vec3, b: Vec3) bool {
    const epsilon: f32 = 1e-6;
    return @abs(a.x - b.x) <= epsilon and
        @abs(a.y - b.y) <= epsilon and
        @abs(a.z - b.z) <= epsilon;
}

fn quaternionApproxEqual(a: Quaternion, b: Quaternion) bool {
    // Compare absolute dot product because `q` and `-q` represent the exact same rotation.
    return @abs(a.dot(b)) >= 1.0 - 1e-6;
}

/// Wraps an unwrapped looping phase into `[0, 1)`.
fn wrapPhase(raw_phase: f32) f32 {
    assert(std.math.isFinite(raw_phase));
    assert(raw_phase >= 0.0);
    const wrapped = @mod(raw_phase, 1.0);
    // `@mod` can round up to exactly 1.0 for values just below a whole number.
    return if (wrapped >= 1.0) 0.0 else wrapped;
}

fn resolveSampleTime(time_seconds: f32, duration_seconds: f32, looping: bool) f32 {
    if (duration_seconds <= 0.0) return 0.0;
    if (looping) {
        const wrapped = @mod(time_seconds, duration_seconds);
        return if (wrapped >= duration_seconds) 0.0 else wrapped;
    }
    return std.math.clamp(time_seconds, 0.0, duration_seconds);
}

const KeyframeSegment = struct {
    left_index: u32,
    right_index: u32,
    alpha: f32,
    delta_time: f32,
};

fn findKeyframeSegment(times: []const f32, sample_time: f32) KeyframeSegment {
    assert(times.len > 0);
    if (times.len == 1 or sample_time <= times[0]) {
        return .{ .left_index = 0, .right_index = 0, .alpha = 0.0, .delta_time = 0.0 };
    }
    const last_index: u32 = @intCast(times.len - 1);
    if (sample_time >= times[@as(usize, last_index)]) {
        return .{
            .left_index = last_index,
            .right_index = last_index,
            .alpha = 0.0,
            .delta_time = 0.0,
        };
    }

    // Upper-bound search finds the first `high` with `times[high] > sample_time`, skipping any
    // duplicate timestamps so `times[right] - times[left]` is strictly positive.
    var low: u32 = 1;
    var high: u32 = @intCast(times.len);
    while (low < high) {
        const mid = low + @divTrunc(high - low, 2);
        if (times[@as(usize, mid)] <= sample_time) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    const left_index = low - 1;
    const right_index = low;
    const delta_time = times[@as(usize, right_index)] - times[@as(usize, left_index)];
    assert(delta_time > 0.0);
    const alpha = std.math.clamp(
        (sample_time - times[@as(usize, left_index)]) / delta_time,
        0.0,
        1.0,
    );
    return .{
        .left_index = left_index,
        .right_index = right_index,
        .alpha = alpha,
        .delta_time = delta_time,
    };
}

fn segmentForTimeline(
    store: *const AnimationStore,
    time_tracks: []const TimeTrack,
    cached_segments: []const KeyframeSegment,
    time_track_index: u16,
    sample_time: f32,
) KeyframeSegment {
    if (time_track_index < cached_segments.len) {
        return cached_segments[@as(usize, time_track_index)];
    }
    const time_track = time_tracks[@as(usize, time_track_index)];
    const times = store.timestamps[@as(usize, time_track.first_timestamp)..][0..@as(
        usize,
        time_track.count,
    )];
    return findKeyframeSegment(times, sample_time);
}

fn evaluateVec3Channel(
    store: *const AnimationStore,
    time_tracks: []const TimeTrack,
    cached_segments: []const KeyframeSegment,
    channel: Vec3Channel,
    sample_time: f32,
) Vec3 {
    switch (channel) {
        .constant => |value| return value,
        .sampled => |sampled| {
            const segment = segmentForTimeline(
                store,
                time_tracks,
                cached_segments,
                sampled.time_track_index,
                sample_time,
            );
            switch (sampled.interpolation) {
                .step => {
                    return store.vec3_keys[@as(usize, sampled.first_key + segment.left_index)];
                },
                .linear => {
                    const left = store.vec3_keys[
                        @as(
                            usize,
                            sampled.first_key + segment.left_index,
                        )
                    ];
                    if (segment.left_index == segment.right_index) return left;
                    const right = store.vec3_keys[
                        @as(
                            usize,
                            sampled.first_key + segment.right_index,
                        )
                    ];
                    return Vec3.lerp(left, right, segment.alpha);
                },
                .cubicspline => {
                    const left_base = sampled.first_key + segment.left_index * 3;
                    const v0 = store.vec3_keys[@as(usize, left_base + 1)];
                    if (segment.left_index == segment.right_index) return v0;
                    const out_tangent = store.vec3_keys[@as(usize, left_base + 2)];
                    const right_base = sampled.first_key + segment.right_index * 3;
                    const in_tangent = store.vec3_keys[@as(usize, right_base)];
                    const v1 = store.vec3_keys[@as(usize, right_base + 1)];
                    return hermiteVec3(
                        v0,
                        out_tangent,
                        v1,
                        in_tangent,
                        segment.delta_time,
                        segment.alpha,
                    );
                },
            }
        },
    }
}

fn evaluateQuaternionChannel(
    store: *const AnimationStore,
    time_tracks: []const TimeTrack,
    cached_segments: []const KeyframeSegment,
    channel: QuaternionChannel,
    sample_time: f32,
) Quaternion {
    switch (channel) {
        .constant => |value| return value,
        .sampled => |sampled| {
            const segment = segmentForTimeline(
                store,
                time_tracks,
                cached_segments,
                sampled.time_track_index,
                sample_time,
            );
            switch (sampled.interpolation) {
                .step => {
                    return store.quaternion_keys[
                        @as(
                            usize,
                            sampled.first_key + segment.left_index,
                        )
                    ];
                },
                .linear => {
                    const left = store.quaternion_keys[
                        @as(
                            usize,
                            sampled.first_key + segment.left_index,
                        )
                    ];
                    if (segment.left_index == segment.right_index) return left;
                    const right = store.quaternion_keys[
                        @as(
                            usize,
                            sampled.first_key + segment.right_index,
                        )
                    ];
                    return Quaternion.slerp(left, right, segment.alpha);
                },
                .cubicspline => {
                    const left_base = sampled.first_key + segment.left_index * 3;
                    const v0 = store.quaternion_keys[@as(usize, left_base + 1)];
                    if (segment.left_index == segment.right_index) return v0.normalize();
                    const out_tangent = store.quaternion_keys[@as(usize, left_base + 2)];
                    const right_base = sampled.first_key + segment.right_index * 3;
                    const in_tangent = store.quaternion_keys[@as(usize, right_base)];
                    const v1 = store.quaternion_keys[@as(usize, right_base + 1)];
                    return hermiteQuaternion(
                        v0,
                        out_tangent,
                        v1,
                        in_tangent,
                        segment.delta_time,
                        segment.alpha,
                    );
                },
            }
        },
    }
}

fn hermiteVec3(
    v0: Vec3,
    out_tangent: Vec3,
    v1: Vec3,
    in_tangent: Vec3,
    delta_time: f32,
    t: f32,
) Vec3 {
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const h10 = (t3 - 2.0 * t2 + t) * delta_time;
    const h01 = -2.0 * t3 + 3.0 * t2;
    const h11 = (t3 - t2) * delta_time;
    return .{
        .x = h00 * v0.x + h10 * out_tangent.x + h01 * v1.x + h11 * in_tangent.x,
        .y = h00 * v0.y + h10 * out_tangent.y + h01 * v1.y + h11 * in_tangent.y,
        .z = h00 * v0.z + h10 * out_tangent.z + h01 * v1.z + h11 * in_tangent.z,
    };
}

fn hermiteQuaternion(
    v0: Quaternion,
    out_tangent: Quaternion,
    v1: Quaternion,
    in_tangent: Quaternion,
    delta_time: f32,
    t: f32,
) Quaternion {
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const h10 = (t3 - 2.0 * t2 + t) * delta_time;
    const h01 = -2.0 * t3 + 3.0 * t2;
    const h11 = (t3 - t2) * delta_time;
    const raw: Quaternion = .{
        .x = h00 * v0.x + h10 * out_tangent.x + h01 * v1.x + h11 * in_tangent.x,
        .y = h00 * v0.y + h10 * out_tangent.y + h01 * v1.y + h11 * in_tangent.y,
        .z = h00 * v0.z + h10 * out_tangent.z + h01 * v1.z + h11 * in_tangent.z,
        .w = h00 * v0.w + h10 * out_tangent.w + h01 * v1.w + h11 * in_tangent.w,
    };
    const length_sq = raw.dot(raw);
    if (length_sq <= 1e-12) return v0.normalize();
    return raw.normalize();
}

// ============================================================================
// Tests
// ============================================================================

fn expectVec3ApproxEqual(expected: Vec3, actual: Vec3, tolerance: f32) !void {
    try std.testing.expectApproxEqAbs(expected.x, actual.x, tolerance);
    try std.testing.expectApproxEqAbs(expected.y, actual.y, tolerance);
    try std.testing.expectApproxEqAbs(expected.z, actual.z, tolerance);
}

fn expectMat4ApproxEqual(expected: Mat4, actual: Mat4, tolerance: f32) !void {
    for (0..4) |column| {
        for (0..4) |row| {
            try std.testing.expectApproxEqAbs(
                expected.columns[column][row],
                actual.columns[column][row],
                tolerance,
            );
        }
    }
}

fn appendBinBytes(
    list: *std.ArrayList(u8),
    gpa: Allocator,
    bytes: []const u8,
) !u32 {
    while (list.items.len % 4 != 0) try list.append(gpa, 0);
    const offset: u32 = @intCast(list.items.len);
    try list.appendSlice(gpa, bytes);
    return offset;
}

const SyntheticFixture = struct {
    bin: std.ArrayList(u8) = .empty,
    buffer_views: std.ArrayList(glb.BufferView) = .empty,
    accessors: std.ArrayList(glb.Accessor) = .empty,

    fn deinit(self: *SyntheticFixture, gpa: Allocator) void {
        self.accessors.deinit(gpa);
        self.buffer_views.deinit(gpa);
        self.bin.deinit(gpa);
    }

    fn addAccessor(
        self: *SyntheticFixture,
        gpa: Allocator,
        element_type: glb.ElementType,
        component_type: glb.ComponentType,
        count: u32,
        bytes: []const u8,
    ) !u32 {
        const offset = try appendBinBytes(&self.bin, gpa, bytes);
        const view_index: u32 = @intCast(self.buffer_views.items.len);
        try self.buffer_views.append(gpa, .{
            .byte_offset = offset,
            .byte_length = @intCast(bytes.len),
            .byte_stride = null,
            .target = null,
        });
        const accessor_index: u32 = @intCast(self.accessors.items.len);
        try self.accessors.append(gpa, .{
            .buffer_view = view_index,
            .byte_offset = 0,
            .component_type = component_type,
            .normalized = false,
            .count = count,
            .element_type = element_type,
            .min = null,
            .max = null,
        });
        return accessor_index;
    }

    fn makeDocument(
        self: *const SyntheticFixture,
        nodes: []const glb.Node,
        skins: []const glb.Skin,
        animations: []const glb.Animation,
    ) glb.Document {
        return .{
            .bin = self.bin.items,
            .default_scene = null,
            .scenes = &.{},
            .root_nodes = &.{},
            .nodes = nodes,
            .meshes = &.{},
            .accessors = self.accessors.items,
            .buffer_views = self.buffer_views.items,
            .materials = &.{},
            .textures = &.{},
            .samplers = &.{},
            .images = &.{},
            .skins = skins,
            .animations = animations,
            .cameras = &.{},
        };
    }
};

fn buildScaledTwoJointRig(
    fixture: *SyntheticFixture,
    gpa: Allocator,
) !struct { nodes: [3]glb.Node, skins: [1]glb.Skin } {
    const inverse_bind_hip = [16]f32{
        100.0, 0.0,    0.0,   0.0,
        0.0,   100.0,  0.0,   0.0,
        0.0,   0.0,    100.0, 0.0,
        0.0,   -100.0, 0.0,   1.0,
    };
    const inverse_bind_spine = [16]f32{
        100.0, 0.0,    0.0,   0.0,
        0.0,   100.0,  0.0,   0.0,
        0.0,   0.0,    100.0, 0.0,
        0.0,   -200.0, 0.0,   1.0,
    };
    const inverse_binds = [_][16]f32{ inverse_bind_spine, inverse_bind_hip };
    const inverse_bind_accessor = try fixture.addAccessor(
        gpa,
        .mat4,
        .f32,
        2,
        std.mem.sliceAsBytes(&inverse_binds),
    );

    const static_children = struct {
        const root_children = [_]u32{1};
        const hip_children = [_]u32{2};
        const joints = [_]u32{ 2, 1 };
    };

    const nodes = [3]glb.Node{
        .{
            .name = "Root",
            .children = &static_children.root_children,
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{ .scale = .{ 0.01, 0.01, 0.01 } } },
        },
        .{
            .name = "Hip",
            .children = &static_children.hip_children,
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{ .translation = .{ 0.0, 100.0, 0.0 } } },
        },
        .{
            .name = "Spine",
            .children = &.{},
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{ .translation = .{ 0.0, 100.0, 0.0 } } },
        },
    };
    const skins = [1]glb.Skin{.{
        .name = "TestSkin",
        .inverse_bind_matrices = inverse_bind_accessor,
        .skeleton = null,
        .joints = &static_children.joints,
    }};
    return .{ .nodes = nodes, .skins = skins };
}

test "rest pose yields identity skin matrices, sockets work, and parent rotation propagates" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const document = fixture.makeDocument(&rig.nodes, &rig.skins, &.{});

    var store = try AnimationStore.init(gpa, .{
        .skeleton_capacity = 2,
        .node_capacity = 16,
        .joint_capacity = 16,
        .clip_capacity = 4,
        .track_capacity = 16,
        .time_track_capacity = 8,
        .timestamp_capacity = 64,
        .vec3_key_capacity = 64,
        .quaternion_key_capacity = 64,
        .mask_capacity = 4,
        .name_byte_capacity = 256,
    });
    defer store.deinit(gpa);

    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    const skeleton = try store.loadSkeletonFromGLB(&document, scratch_arena.allocator(), .{});
    const spine_node = store.findNode(skeleton, "Spine").?;
    try std.testing.expectEqual(@as(?u16, null), store.findNode(skeleton, "NonExistent"));

    var workspace = try PoseWorkspace.init(gpa, 8);
    defer workspace.deinit(gpa);

    const locals = workspace.base_pose[0..3];
    const globals = workspace.global_matrices[0..3];
    var skin_matrices: [2]Mat4 = undefined;

    store.resetPose(skeleton, locals);
    store.computeSkinMatrices(skeleton, locals, globals, &skin_matrices);
    try expectMat4ApproxEqual(Mat4.identity, skin_matrices[0], 1e-4);
    try expectMat4ApproxEqual(Mat4.identity, skin_matrices[1], 1e-4);

    locals[1].rotation = Quaternion.rotateZ(std.math.pi * 0.5);
    store.computeSkinMatrices(skeleton, locals, globals, &skin_matrices);

    const socket_origin = workspace.globalMatrix(spine_node).mulVec4(.{ 0.0, 0.0, 0.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), socket_origin[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), socket_origin[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), socket_origin[2], 1e-4);
}

test "STEP, LINEAR, CUBICSPLINE, duplicate timestamps, non-zero start time, and folding" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const shared_times = [_]f32{ 0.5, 1.5, 1.5, 2.5 };
    const shared_times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        4,
        std.mem.sliceAsBytes(&shared_times),
    );
    const translation_values = [_][3]f32{
        .{ 0.0, 0.0, 0.0 },
        .{ 10.0, 0.0, 0.0 },
        .{ 20.0, 0.0, 0.0 },
        .{ 30.0, 0.0, 0.0 },
    };
    const translation_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        4,
        std.mem.sliceAsBytes(&translation_values),
    );
    const rest_scales = [_][3]f32{
        .{ 1.0, 1.0, 1.0 },
        .{ 1.0, 1.0, 1.0 },
        .{ 1.0, 1.0, 1.0 },
        .{ 1.0, 1.0, 1.0 },
    };
    const rest_scale_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        4,
        std.mem.sliceAsBytes(&rest_scales),
    );
    const constant_scales = [_][3]f32{
        .{ 2.0, 2.0, 2.0 },
        .{ 2.0, 2.0, 2.0 },
        .{ 2.0, 2.0, 2.0 },
        .{ 2.0, 2.0, 2.0 },
    };
    const constant_scale_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        4,
        std.mem.sliceAsBytes(&constant_scales),
    );
    const q0 = Quaternion.identity;
    const q90 = Quaternion.rotateY(std.math.pi * 0.5);
    const step_rotations = [_][4]f32{
        .{ q0.x, q0.y, q0.z, q0.w },
        .{ q90.x, q90.y, q90.z, q90.w },
        .{ q90.x, q90.y, q90.z, q90.w },
        .{ q90.x, q90.y, q90.z, q90.w },
    };
    const step_rotation_accessor = try fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        4,
        std.mem.sliceAsBytes(&step_rotations),
    );
    const cubic_times = [_]f32{ 0.5, 1.5 };
    const cubic_times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&cubic_times),
    );
    const cubic_values = [_][3]f32{
        .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 }, .{ 4.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 },
    };
    const cubic_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        6,
        std.mem.sliceAsBytes(&cubic_values),
    );

    const samplers = [_]glb.AnimationSampler{
        .{
            .input = shared_times_accessor,
            .interpolation = .linear,
            .output = translation_accessor,
        },
        .{
            .input = shared_times_accessor,
            .interpolation = .linear,
            .output = rest_scale_accessor,
        },
        .{
            .input = shared_times_accessor,
            .interpolation = .step,
            .output = constant_scale_accessor,
        },
        .{
            .input = shared_times_accessor,
            .interpolation = .step,
            .output = step_rotation_accessor,
        },
        .{
            .input = cubic_times_accessor,
            .interpolation = .cubicspline,
            .output = cubic_accessor,
        },
    };
    const channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
        .{ .sampler = 1, .target_node = 1, .target_path = .scale },
        .{ .sampler = 2, .target_node = 2, .target_path = .scale },
        .{ .sampler = 3, .target_node = 1, .target_path = .rotation },
        .{ .sampler = 4, .target_node = 2, .target_path = .translation },
    };
    const animations = [_]glb.Animation{.{
        .name = "Mixed",
        .channels = &channels,
        .samplers = &samplers,
    }};
    const document = fixture.makeDocument(&rig.nodes, &rig.skins, &animations);

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    const loaded = try store.loadFromGLB(&document, scratch_arena.allocator(), .{});
    const clip = store.findClip(loaded.clips, "Mixed").?;

    try std.testing.expectApproxEqAbs(@as(f32, 0.5), store.clipStartTime(clip), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), store.clipDuration(clip), 1e-5);
    try std.testing.expectEqual(@as(u32, 2), store.time_track_count);
    try std.testing.expectEqual(@as(u32, 6), store.timestamp_count);
    try std.testing.expectEqual(@as(u32, 10), store.vec3_key_count);

    var locals: [3]LocalTransform = undefined;
    store.resetPose(loaded.skeleton, &locals);
    store.sampleClip(clip, 0.5, false, &locals);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), locals[1].translation.x, 1e-5);
    try std.testing.expect(quaternionApproxEqual(q0, locals[1].rotation));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), locals[2].translation.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), locals[2].scale.x, 1e-5);

    store.resetPose(loaded.skeleton, &locals);
    store.sampleClip(clip, 1.0, false, &locals);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), locals[1].translation.x, 1e-5);
    try std.testing.expect(quaternionApproxEqual(q90, locals[1].rotation));

    store.resetPose(loaded.skeleton, &locals);
    store.sampleClip(clip, 2.5, true, &locals);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), locals[1].translation.x, 1e-5);
}

test "mark stack pops on rewind, rejects overflow, and stale handles/masks fail closed" {
    const gpa = std.testing.allocator;
    const TestLayer = enum { locomotion, upper_body };

    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const times = [_]f32{ 0.0, 1.0 };
    const times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&times),
    );
    const values = [_][3]f32{ .{ 5.0, 0.0, 0.0 }, .{ 10.0, 0.0, 0.0 } };
    const values_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&values),
    );
    const rot_hip_neg_90 = Quaternion.rotateY(-std.math.pi * 0.5);
    const rot_spine_90 = Quaternion.rotateY(std.math.pi * 0.5);
    const hip_rot_keys = [_][4]f32{
        .{ rot_hip_neg_90.x, rot_hip_neg_90.y, rot_hip_neg_90.z, rot_hip_neg_90.w },
        .{ rot_hip_neg_90.x, rot_hip_neg_90.y, rot_hip_neg_90.z, rot_hip_neg_90.w },
    };
    const spine_rot_keys = [_][4]f32{
        .{ rot_spine_90.x, rot_spine_90.y, rot_spine_90.z, rot_spine_90.w },
        .{ rot_spine_90.x, rot_spine_90.y, rot_spine_90.z, rot_spine_90.w },
    };
    const hip_rot_accessor = try fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&hip_rot_keys),
    );
    const spine_rot_accessor = try fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&spine_rot_keys),
    );
    const move_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = values_accessor },
    };
    const move_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
    };
    const cast_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = hip_rot_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = spine_rot_accessor },
    };
    const cast_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .rotation },
        .{ .sampler = 1, .target_node = 2, .target_path = .rotation },
    };
    const animations = [_]glb.Animation{
        .{ .name = "Move", .channels = &move_channels, .samplers = &move_samplers },
        .{ .name = "Cast", .channels = &cast_channels, .samplers = &cast_samplers },
    };
    const document = fixture.makeDocument(&rig.nodes, &rig.skins, &animations);

    // Clip capacity 2 lets skeleton #2 load inside `loadFromGLB` and then fail inside nested
    // `loadClipsFromGLB`, verifying nested rollback does NOT crash or invalidate marks.
    var store = try AnimationStore.init(gpa, .{
        .skeleton_capacity = 3,
        .node_capacity = 9,
        .joint_capacity = 6,
        .clip_capacity = 2,
        .track_capacity = 16,
        .time_track_capacity = 8,
        .timestamp_capacity = 32,
        .vec3_key_capacity = 32,
        .quaternion_key_capacity = 32,
        .mask_capacity = 4,
        .name_byte_capacity = 256,
    });
    defer store.deinit(gpa);

    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    const base_mark = try store.mark();
    const player = try store.loadFromGLB(&document, scratch_arena.allocator(), .{});
    const move_clip = store.findClip(player.clips, "Move").?;
    const cast_clip = store.findClip(player.clips, "Cast").?;
    const player_mask = try store.createSubtreeMask(player.skeleton, "Hip");
    const zone_mark = try store.mark();

    // Nested `loadFromGLB` loads skeleton, fails on `clip_capacity = 2`, rolls back BOTH cleanly,
    // and leaves both `base_mark` and `zone_mark` valid!
    try std.testing.expectError(
        error.StoreFull,
        store.loadFromGLB(&document, scratch_arena.allocator(), .{}),
    );
    try std.testing.expect(store.isMarkValid(base_mark));
    try std.testing.expect(store.isMarkValid(zone_mark));
    try std.testing.expectEqual(@as(u32, 1), store.skeleton_count);
    try std.testing.expectEqual(@as(u32, 2), store.clip_count);

    // Load Zone 1 skeleton + a zone-scoped mask for `player.skeleton`, plus a deeper `room_mark`.
    const zone1_skeleton = try store.loadSkeletonFromGLB(&document, scratch_arena.allocator(), .{});
    const zone1_player_mask = try store.createSubtreeMask(player.skeleton, "Spine");
    const room_mark = try store.mark();

    store.rewind(zone_mark);
    // Pop-on-rewind: `base_mark` stays valid, while `zone_mark` itself and `room_mark` are popped!
    try std.testing.expect(store.isMarkValid(base_mark));
    try std.testing.expect(!store.isMarkValid(zone_mark));
    try std.testing.expect(!store.isMarkValid(room_mark));
    try std.testing.expectEqual(@as(u32, 1), store.mark_count);
    try std.testing.expect(store.isSkeletonValid(player.skeleton));
    try std.testing.expect(store.isClipValid(cast_clip));
    try std.testing.expect(store.isMaskValid(player_mask));
    try std.testing.expect(!store.isSkeletonValid(zone1_skeleton));
    try std.testing.expect(!store.isMaskValid(zone1_player_mask));
    if (!std.debug.runtime_safety) {
        // Rewinding a popped/invalid mark degrades to a safe no-op in unsafe release builds.
        store.rewind(zone_mark);
        try std.testing.expectEqual(@as(u32, 1), store.mark_count);
        try std.testing.expect(store.isSkeletonValid(player.skeleton));
    }

    // Repeated enter/exit cycles (> `mark_depth_max`) must never leak mark stack slots.
    for (0..mark_depth_max * 2) |_| {
        const cycle_mark = try store.mark();
        const transient_skeleton = try store.loadSkeletonFromGLB(
            &document,
            scratch_arena.allocator(),
            .{},
        );
        try std.testing.expect(store.isSkeletonValid(transient_skeleton));
        store.rewind(cycle_mark);
        try std.testing.expect(!store.isMarkValid(cycle_mark));
        try std.testing.expect(!store.isSkeletonValid(transient_skeleton));
        try std.testing.expect(store.isMarkValid(base_mark));
        try std.testing.expectEqual(@as(u32, 1), store.mark_count);
    }

    // Overflowing the bounded mark stack returns narrowed `error{MarkStackFull}` cleanly.
    var nested_marks: [mark_depth_max - 1]StoreMark = undefined;
    for (&nested_marks) |*slot| slot.* = try store.mark();
    const mark_overflow_handled = if (store.mark()) |_| false else |err| switch (err) {
        error.MarkStackFull => true,
    };
    try std.testing.expect(mark_overflow_handled);
    store.rewind(nested_marks[0]);
    try std.testing.expectEqual(@as(u32, 1), store.mark_count);

    // Reuse slot 1 for Zone 2: generation differs from Zone 1.
    const zone2_mark = try store.mark();
    const zone2_skeleton = try store.loadSkeletonFromGLB(&document, scratch_arena.allocator(), .{});
    try std.testing.expectEqual(zone1_skeleton.slotIndex(), zone2_skeleton.slotIndex());
    try std.testing.expect(zone2_skeleton.generation() != zone1_skeleton.generation());

    var workspace = try PoseWorkspace.init(gpa, 8);
    defer workspace.deinit(gpa);

    // Verify `PoseStorage` oversized slots work with only a `u32` slot index on entities, and
    // `evaluateLocalPose` auto-recovers a slot that belonged to a different skeleton (or `.none`).
    var pose_storage = try PoseStorage.init(gpa, 2, 6);
    defer pose_storage.deinit(gpa);
    const pose_slot: u32 = 0;
    try std.testing.expectEqual(SkeletonHandle.none, pose_storage.skeletons[pose_slot]);
    pose_storage.resetSlot(pose_slot, &store, zone2_skeleton);
    try std.testing.expectEqual(zone2_skeleton, pose_storage.skeletons[pose_slot]);

    try std.testing.expectEqual(@as(u32, 2), Animator(TestLayer).layer_count);

    // A rewound enemy (stale skeleton + stale mask) degrades cleanly to identity in EVERY mode
    // because the skeleton validity check guards all layer checks first.
    var stale_animator = Animator(TestLayer).init(zone1_skeleton);
    stale_animator.configureLayer(.locomotion, .{ .mask = zone1_player_mask });
    var skin_matrices: [2]Mat4 = undefined;
    _ = stale_animator.update(&store, 0.1);
    stale_animator.evaluate(&store, &workspace, pose_storage.pose(pose_slot), &skin_matrices);
    try expectMat4ApproxEqual(Mat4.identity, skin_matrices[0], 1e-6);
    try expectMat4ApproxEqual(Mat4.identity, skin_matrices[1], 1e-6);

    var player_animator = Animator(TestLayer).init(player.skeleton);
    player_animator.play(.locomotion, move_clip, .{ .loop = true });
    _ = player_animator.evaluateLocalPose(&store, &workspace, pose_storage.pose(pose_slot)).?;
    try std.testing.expectEqual(player.skeleton, pose_storage.skeletons[pose_slot]);

    // `PoseStorage.clear()` resets all slot metadata to `.none` without freeing memory.
    pose_storage.clear();
    try std.testing.expectEqual(SkeletonHandle.none, pose_storage.skeletons[pose_slot]);
    _ = player_animator.evaluateLocalPose(&store, &workspace, pose_storage.pose(pose_slot)).?;
    try std.testing.expectEqual(player.skeleton, pose_storage.skeletons[pose_slot]);

    // On a live skeleton, a stale mask panics under `std.debug.runtime_safety` (`Debug`/
    // `ReleaseSafe`) and fails closed in unsafe release builds (skip layer, never widen to `.all`).
    if (!std.debug.runtime_safety) {
        player_animator.configureLayer(.upper_body, .{ .mask = zone1_player_mask });
        player_animator.play(.upper_body, cast_clip, .{ .loop = true, .transition_seconds = 0.2 });

        const pose_before_update = player_animator.evaluateLocalPose(
            &store,
            &workspace,
            pose_storage.pose(pose_slot),
        ).?;
        try std.testing.expect(
            quaternionApproxEqual(Quaternion.identity, pose_before_update[1].rotation),
        );
        try std.testing.expect(
            quaternionApproxEqual(Quaternion.identity, pose_before_update[2].rotation),
        );
        try std.testing.expect(!player_animator.transition.transition_active);

        _ = player_animator.update(&store, 0.5);
        try std.testing.expect(!player_animator.isLayerActive(.upper_body));
        try std.testing.expectEqual(zone1_player_mask, player_animator.layers[1].mask);
        const pose_after_update = player_animator.evaluateLocalPose(
            &store,
            &workspace,
            pose_storage.pose(pose_slot),
        ).?;
        try std.testing.expectApproxEqAbs(
            @as(f32, 7.5),
            pose_after_update[1].translation.x,
            1e-4,
        );
        try std.testing.expect(
            quaternionApproxEqual(Quaternion.identity, pose_after_update[1].rotation),
        );
    }

    // Rewinding back to `base_mark` pops both `base_mark` and `zone2_mark` and empties the store.
    store.rewind(base_mark);
    try std.testing.expect(!store.isMarkValid(base_mark));
    try std.testing.expect(!store.isMarkValid(zone2_mark));
    try std.testing.expectEqual(@as(u32, 0), store.mark_count);
    try std.testing.expectEqual(@as(u32, 0), store.skeleton_count);
}

test "dead blending preserves velocity, masked cast does not stall legs, and additive never snaps" {
    const gpa = std.testing.allocator;
    var rig_fixture: SyntheticFixture = .{};
    defer rig_fixture.deinit(gpa);
    const rig = try buildScaledTwoJointRig(&rig_fixture, gpa);
    const rig_document = rig_fixture.makeDocument(&rig.nodes, &rig.skins, &.{});

    // External clips matching by name (`Hip = 0`, `Spine = 1`).
    var anim_fixture: SyntheticFixture = .{};
    defer anim_fixture.deinit(gpa);
    const times = [_]f32{ 0.0, 1.0 };
    const times_accessor = try anim_fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&times),
    );

    // Walk moves Hip linearly along +X from 0 -> 10 m/s (velocity = +10 X).
    const walk_hip_pos = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 10.0, 0.0, 0.0 } };
    const walk_hip_accessor = try anim_fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&walk_hip_pos),
    );
    // Idle holds Hip at x = 0.0 (static target to verify dead-blend velocity carry-through!).
    const idle_hip_pos = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 } };
    const idle_hip_accessor = try anim_fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&idle_hip_pos),
    );
    // Cast rotates Spine +90 deg Y (and tries to rotate Hip -90 deg Y, masked out by upper_body).
    const rot_spine_90 = Quaternion.rotateY(std.math.pi * 0.5);
    const rot_hip_neg_90 = Quaternion.rotateY(-std.math.pi * 0.5);
    const rot_flinch_30 = Quaternion.rotateX(std.math.pi / 6.0);
    const cast_spine_keys = [_][4]f32{
        .{ rot_spine_90.x, rot_spine_90.y, rot_spine_90.z, rot_spine_90.w },
        .{ rot_spine_90.x, rot_spine_90.y, rot_spine_90.z, rot_spine_90.w },
    };
    const cast_spine_accessor = try anim_fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&cast_spine_keys),
    );
    const cast_hip_keys = [_][4]f32{
        .{ rot_hip_neg_90.x, rot_hip_neg_90.y, rot_hip_neg_90.z, rot_hip_neg_90.w },
        .{ rot_hip_neg_90.x, rot_hip_neg_90.y, rot_hip_neg_90.z, rot_hip_neg_90.w },
    };
    const cast_hip_accessor = try anim_fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&cast_hip_keys),
    );
    const flinch_keys = [_][4]f32{
        .{ rot_flinch_30.x, rot_flinch_30.y, rot_flinch_30.z, rot_flinch_30.w },
        .{ rot_flinch_30.x, rot_flinch_30.y, rot_flinch_30.z, rot_flinch_30.w },
    };
    const flinch_accessor = try anim_fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&flinch_keys),
    );

    const external_nodes = [_]glb.Node{
        .{
            .name = "Hip",
            .children = &.{},
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{} },
        },
        .{
            .name = "Spine",
            .children = &.{},
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{} },
        },
    };
    const walk_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = walk_hip_accessor },
    };
    const walk_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 0, .target_path = .translation },
    };
    const idle_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = idle_hip_accessor },
    };
    const idle_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 0, .target_path = .translation },
    };
    const cast_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = cast_hip_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = cast_spine_accessor },
    };
    const cast_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 0, .target_path = .rotation },
        .{ .sampler = 1, .target_node = 1, .target_path = .rotation },
    };
    const flinch_samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = flinch_accessor },
    };
    const flinch_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .rotation },
    };
    const external_animations = [_]glb.Animation{
        .{ .name = "Walk", .channels = &walk_channels, .samplers = &walk_samplers },
        .{ .name = "Idle", .channels = &idle_channels, .samplers = &idle_samplers },
        .{ .name = "Cast", .channels = &cast_channels, .samplers = &cast_samplers },
        .{ .name = "Flinch", .channels = &flinch_channels, .samplers = &flinch_samplers },
    };
    const animation_document = anim_fixture.makeDocument(
        &external_nodes,
        &.{},
        &external_animations,
    );

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    const skeleton = try store.loadSkeletonFromGLB(&rig_document, scratch_arena.allocator(), .{});
    const clips = try store.loadClipsFromGLB(
        &animation_document,
        skeleton,
        .by_name,
        scratch_arena.allocator(),
    );
    const walk = store.findClip(clips, "Walk").?;
    const idle = store.findClip(clips, "Idle").?;
    const cast = store.findClip(clips, "Cast").?;
    const flinch = store.findClip(clips, "Flinch").?;
    const upper_body = try store.createSubtreeMask(skeleton, "Spine");

    var workspace = try PoseWorkspace.init(gpa, 8);
    defer workspace.deinit(gpa);
    var poses = try PoseStorage.init(gpa, 1, store.skeletonNodeCount(skeleton));
    defer poses.deinit(gpa);
    poses.resetSlot(0, &store, skeleton);

    const CharacterLayer = enum { locomotion, upper_body, additive };
    var animator = Animator(CharacterLayer).init(skeleton);
    animator.configureLayer(.upper_body, .{ .mask = upper_body, .blend_mode = .override });
    animator.configureLayer(.additive, .{
        .blend_mode = .additive,
        .additive_reference = .skeleton_rest,
    });

    // Run Walk for two frames (`t = 0.1` -> x = 1.0, `t = 0.2` -> x = 2.0, velocity = +10 X).
    animator.play(.locomotion, walk, .{ .loop = true });
    _ = animator.update(&store, 0.1);
    _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    _ = animator.update(&store, 0.1);
    const walk_pose_t2 = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), walk_pose_t2[1].translation.x, 1e-4);

    // Trigger upper-body Cast with a 0.2s transition: Hip (legs, NOT in upper_body) must keep
    // advancing smoothly to exact `x = 3.0` on the next frame with ZERO stall!
    animator.play(.upper_body, cast, .{
        .loop = false,
        .transition_seconds = 0.2,
        .blend_out_seconds = 0.2,
    });
    _ = animator.update(&store, 0.1);
    try std.testing.expect(animator.isLayerVisible(.upper_body));
    const cast_mid = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), cast_mid[1].translation.x, 1e-4);
    try std.testing.expect(quaternionApproxEqual(Quaternion.identity, cast_mid[1].rotation));
    // Spine is halfway (smoothstep(0.5) = 0.5) toward +90 deg Y -> +45 deg Y.
    try std.testing.expect(
        quaternionApproxEqual(Quaternion.rotateY(std.math.pi * 0.25), cast_mid[2].rotation),
    );

    // Trigger full-body additive Flinch (`mask = .all`, `transition_seconds = 0.2`): must ramp
    // additive weight WITHOUT triggering a snapshot transition or stalling Hip!
    animator.play(.additive, flinch, .{ .loop = true, .weight = 1.0, .transition_seconds = 0.2 });
    try std.testing.expect(!animator.transition.pending_snapshot);
    // t = 0.4 -> Hip x = 4.0; Cast transition finishes; Flinch 0.5.
    _ = animator.update(&store, 0.1);
    const with_flinch = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), with_flinch[1].translation.x, 1e-4);
    const expected_spine = Quaternion.rotateX(std.math.pi / 12.0).mul(rot_spine_90).normalize();
    try std.testing.expect(quaternionApproxEqual(expected_spine, with_flinch[2].rotation));
    animator.stopLayer(.additive, 0.0);

    // Advance Cast to t = 0.75 (just before `exit_start = 0.80`) over two frames so Spine settles
    // cleanly at +90 deg Y with zero residual angular velocity from stopping Flinch.
    _ = animator.update(&store, 0.45); // Cast time reaches 0.65
    _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    _ = animator.update(&store, 0.10); // Cast time reaches 0.75
    _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expect(animator.isLayerVisible(.upper_body));

    // Step 0.10s across `exit_start = 0.80` (Cast time reaches 0.85):
    // - `isLayerActive` stays true while late events tick, `isLayerVisible` becomes false.
    // - Auto-exit seeds elapsed with `delta_seconds = 0.10` (no 1-frame hold!), so Spine is
    //   already halfway back toward rest (+45 deg Y) on this very frame.
    _ = animator.update(&store, 0.10);
    try std.testing.expect(animator.isLayerActive(.upper_body));
    try std.testing.expect(!animator.isLayerVisible(.upper_body));
    try std.testing.expect(animator.layers[1].exiting);
    try std.testing.expect(!animator.hasLayerFinished(.upper_body));
    try std.testing.expect(animator.transition.pending_snapshot);
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.10),
        animator.transition.pending_transition_elapsed_seconds,
        1e-5,
    );
    try std.testing.expect(animator.didCrossNormalizedTime(.upper_body, 0.84));
    const exit_mid = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expect(
        quaternionApproxEqual(Quaternion.rotateY(std.math.pi * 0.25), exit_mid[2].rotation),
    );

    _ = animator.update(&store, 0.13); // Cast time 0.85 -> 0.98
    try std.testing.expect(animator.didCrossNormalizedTime(.upper_body, 0.97));
    try std.testing.expect(!animator.hasLayerFinished(.upper_body));

    _ = animator.update(&store, 0.05); // Cast time 0.98 -> 1.0 (finishes & deactivates)
    try std.testing.expect(animator.didCrossNormalizedTime(.upper_body, 1.0));
    try std.testing.expect(!animator.isLayerActive(.upper_body));
    try std.testing.expect(!animator.isLayerVisible(.upper_body));
    try std.testing.expect(animator.hasLayerFinished(.upper_body));
    try std.testing.expectEqual(upper_body, animator.layers[1].mask);

    // Now test dead-blend velocity carry-through on `.locomotion`: Walk moves +10 m/s along +X.
    // Establish two clean Walk frames (x = 5.0 -> x = 6.0 over dt = 0.1), then transition to
    // static Idle (x = 0.0) over 0.4s. At dt = 0.02s, smoothstep(0.05) = 0.00725 (nearly 0),
    // while decaying velocity carries Hip FORWARD past 6.0 (proving velocity extrapolation works!).
    animator.play(.locomotion, walk, .{ .loop = true, .restart = true });
    _ = animator.update(&store, 0.5);
    _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    _ = animator.update(&store, 0.1);
    const before_idle = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), before_idle[1].translation.x, 1e-4);

    animator.play(.locomotion, idle, .{ .loop = true, .transition_seconds = 0.4 });
    _ = animator.update(&store, 0.02);
    const early_dead_blend = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expect(early_dead_blend[1].translation.x > 6.05);

    // After the 0.4s dead-blend finishes, Hip lands cleanly at Idle's x = 0.0.
    _ = animator.update(&store, 0.4);
    const finished_idle = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), finished_idle[1].translation.x, 1e-4);

    // Replaying a finished one-shot without `blend_out_seconds` restarts cleanly (`restart=false`).
    animator.play(.upper_body, cast, .{ .loop = false });
    _ = animator.update(&store, 1.2);
    try std.testing.expect(animator.hasLayerFinished(.upper_body));
    try std.testing.expect(animator.isLayerActive(.upper_body));
    animator.play(.upper_body, cast, .{ .loop = false });
    try std.testing.expect(!animator.hasLayerFinished(.upper_body));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), animator.layerTime(.upper_body), 1e-5);
}

test "rapid multi-interrupts stay continuous and static matrix ancestors plus event wraps work" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const static_matrix = [16]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 2.0, 0.0, 1.0,
    };
    const inverse_bind_identity = [16]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    const inverse_bind_accessor = try fixture.addAccessor(
        gpa,
        .mat4,
        .f32,
        1,
        std.mem.sliceAsBytes(&inverse_bind_identity),
    );
    const times = [_]f32{ 0.0, 1.0 };
    const times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&times),
    );
    const clip_a_values = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 } };
    const clip_b_values = [_][3]f32{ .{ 10.0, 0.0, 0.0 }, .{ 10.0, 0.0, 0.0 } };
    const clip_c_values = [_][3]f32{ .{ 20.0, 0.0, 0.0 }, .{ 20.0, 0.0, 0.0 } };
    const additive_values = [_][3]f32{ .{ 2.0, 0.0, 0.0 }, .{ 6.0, 0.0, 0.0 } };
    const accessor_a = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&clip_a_values),
    );
    const accessor_b = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&clip_b_values),
    );
    const accessor_c = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&clip_c_values),
    );
    const accessor_additive = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&additive_values),
    );

    const children0 = [_]u32{1};
    const joints = [_]u32{1};
    const nodes = [_]glb.Node{
        .{
            .name = "StaticMatrixRoot",
            .children = &children0,
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .matrix = static_matrix },
        },
        .{
            .name = "Joint0",
            .children = &.{},
            .mesh = null,
            .skin = null,
            .camera = null,
            .transform = .{ .trs = .{} },
        },
    };
    const skins = [_]glb.Skin{.{
        .name = "MatrixRootSkin",
        .inverse_bind_matrices = inverse_bind_accessor,
        .skeleton = null,
        .joints = &joints,
    }};
    const samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = accessor_a },
        .{ .input = times_accessor, .interpolation = .linear, .output = accessor_b },
        .{ .input = times_accessor, .interpolation = .linear, .output = accessor_c },
        .{ .input = times_accessor, .interpolation = .linear, .output = accessor_additive },
    };
    const channels_a = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
    };
    const channels_b = [_]glb.AnimationChannel{
        .{ .sampler = 1, .target_node = 1, .target_path = .translation },
    };
    const channels_c = [_]glb.AnimationChannel{
        .{ .sampler = 2, .target_node = 1, .target_path = .translation },
    };
    const channels_add = [_]glb.AnimationChannel{
        .{ .sampler = 3, .target_node = 1, .target_path = .translation },
    };
    const animations = [_]glb.Animation{
        .{ .name = "A", .channels = &channels_a, .samplers = &samplers },
        .{ .name = "B", .channels = &channels_b, .samplers = &samplers },
        .{ .name = "C", .channels = &channels_c, .samplers = &samplers },
        .{ .name = "AddRamp", .channels = &channels_add, .samplers = &samplers },
    };
    const document = fixture.makeDocument(&nodes, &skins, &animations);

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    const loaded = try store.loadFromGLB(&document, scratch_arena.allocator(), .{});
    const clip_a = store.findClip(loaded.clips, "A").?;
    const clip_b = store.findClip(loaded.clips, "B").?;
    const clip_c = store.findClip(loaded.clips, "C").?;
    const clip_add = store.findClip(loaded.clips, "AddRamp").?;

    // Reject animating `.matrix` ancestor and duplicate channels (even when folded).
    const illegal_channels = [_]glb.AnimationChannel{
        .{ .sampler = 1, .target_node = 0, .target_path = .translation },
    };
    const illegal_animations = [_]glb.Animation{
        .{ .name = "IllegalMatrixAnim", .channels = &illegal_channels, .samplers = &samplers },
    };
    const illegal_document = fixture.makeDocument(&nodes, &skins, &illegal_animations);
    try std.testing.expectError(
        error.AnimatedMatrixNode,
        store.loadClipsFromGLB(
            &illegal_document,
            loaded.skeleton,
            .by_node_index,
            scratch_arena.allocator(),
        ),
    );
    const duplicate_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
        .{ .sampler = 1, .target_node = 1, .target_path = .translation },
    };
    const duplicate_animations = [_]glb.Animation{
        .{ .name = "DuplicateAnim", .channels = &duplicate_channels, .samplers = &samplers },
    };
    const duplicate_document = fixture.makeDocument(&nodes, &skins, &duplicate_animations);
    try std.testing.expectError(
        error.DuplicateAnimationChannel,
        store.loadClipsFromGLB(
            &duplicate_document,
            loaded.skeleton,
            .by_node_index,
            scratch_arena.allocator(),
        ),
    );

    const joint_mask = try store.createMaskFromNames(loaded.skeleton, &.{"Joint0"});
    try std.testing.expectError(
        error.JointNotFound,
        store.createMaskFromNames(loaded.skeleton, &.{"MissingBone"}),
    );

    var workspace = try PoseWorkspace.init(gpa, 4);
    defer workspace.deinit(gpa);
    var poses = try PoseStorage.init(gpa, 1, store.skeletonNodeCount(loaded.skeleton));
    defer poses.deinit(gpa);
    poses.resetSlot(0, &store, loaded.skeleton);

    const SimpleLayer = enum { base, additive };
    var animator = Animator(SimpleLayer).init(loaded.skeleton);
    animator.configureLayer(.additive, .{
        .mask = joint_mask,
        .blend_mode = .additive,
        .additive_reference = .clip_first_frame,
    });

    // Rapid interrupt A -> B (30% in) -> C must start cleanly from the exact rendered pose (no
    // backward jump to A!).
    animator.play(.base, clip_a, .{ .loop = true });
    _ = animator.update(&store, 0.1);
    _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;

    animator.play(.base, clip_b, .{ .loop = true, .transition_seconds = 1.0 });
    _ = animator.update(&store, 0.3);
    const pose_at_30 = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    const x_before_interrupt = pose_at_30[1].translation.x;
    try std.testing.expect(x_before_interrupt > 1.5); // smoothstep(0.3) = 0.216 -> ~2.16

    animator.play(.base, clip_c, .{ .loop = true, .transition_seconds = 1.0 });
    _ = animator.update(&store, 0.01);
    const pose_after_interrupt = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
    // Must stay near `x_before_interrupt` (moving forward, NOT snapping back to A = 0!).
    try std.testing.expect(pose_after_interrupt[1].translation.x >= x_before_interrupt);
    try std.testing.expect(pose_after_interrupt[1].translation.x - x_before_interrupt < 0.5);

    // Finish transition to C (x = 20) and check static `.matrix` ancestor (+2 Y) + additive
    // `.clip_first_frame` (AddRamp 2 -> 6 over 1s: at t = 0.5 delta is +2 -> total X = 22).
    _ = animator.update(&store, 1.0);
    animator.play(.additive, clip_add, .{ .loop = false, .weight = 1.0 });
    _ = animator.update(&store, 0.5);
    var skin: [1]Mat4 = undefined;
    animator.evaluate(&store, &workspace, poses.pose(0), &skin);
    const position = skin[0].mulVec4(.{ 0.0, 0.0, 0.0, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), position[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), position[1], 1e-4);

    // Looping wrap event crossing check on `.base` (`t = 0.8 -> 0.15`).
    animator.play(.base, clip_c, .{ .loop = true, .restart = true });
    _ = animator.update(&store, 0.8);
    _ = animator.update(&store, 0.35);
    try std.testing.expect(animator.didCrossNormalizedTime(.base, 0.95));
    try std.testing.expect(animator.didCrossNormalizedTime(.base, 0.10));
    try std.testing.expect(!animator.didCrossNormalizedTime(.base, 0.40));
}

// Goal: root motion is reported in model space (through the rig's 0.01-scaled `Root` ancestor),
// composes correctly across loop wraps and multi-loop ticks, stops at the end of one-shots,
// leaves the sampled pose at rest, and blends with override layers that cover the root.
test "root motion converts to model space, composes across wraps, strips pose, and blends" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const times = [_]f32{ 0.0, 1.0 };
    const times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&times),
    );
    // Hip rests at (0, 100, 0) under the 0.01-scaled `Root`: 200 local units are 2 model units.
    const stride_positions = [_][3]f32{ .{ 0.0, 100.0, 0.0 }, .{ 0.0, 100.0, 200.0 } };
    const stride_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&stride_positions),
    );
    const dodge_positions = [_][3]f32{ .{ 0.0, 100.0, 0.0 }, .{ 100.0, 100.0, 0.0 } };
    const dodge_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&dodge_positions),
    );
    const quarter_turn = Quaternion.rotateY(std.math.pi * 0.5);
    const turn_rotations = [_][4]f32{
        .{ 0.0, 0.0, 0.0, 1.0 },
        .{ quarter_turn.x, quarter_turn.y, quarter_turn.z, quarter_turn.w },
    };
    const turn_accessor = try fixture.addAccessor(
        gpa,
        .vec4,
        .f32,
        2,
        std.mem.sliceAsBytes(&turn_rotations),
    );

    const samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = stride_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = dodge_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = turn_accessor },
    };
    const stride_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
    };
    const dodge_channels = [_]glb.AnimationChannel{
        .{ .sampler = 1, .target_node = 1, .target_path = .translation },
    };
    const curve_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
        .{ .sampler = 2, .target_node = 1, .target_path = .rotation },
    };
    const animations = [_]glb.Animation{
        .{ .name = "Stride", .channels = &stride_channels, .samplers = &samplers },
        .{ .name = "Dodge", .channels = &dodge_channels, .samplers = &samplers },
        .{ .name = "Curve", .channels = &curve_channels, .samplers = &samplers },
    };
    const document = fixture.makeDocument(&rig.nodes, &rig.skins, &animations);

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    // An unknown root motion node fails the whole load and rolls the skeleton back.
    try std.testing.expectError(
        error.RootMotionNodeNotFound,
        store.loadFromGLB(&document, scratch_arena.allocator(), .{ .root_motion_node = "Pelvis" }),
    );
    try std.testing.expectEqual(@as(u32, 0), store.skeleton_count);
    try std.testing.expectEqual(@as(u32, 0), store.clip_count);

    const loaded = try store.loadFromGLB(
        &document,
        scratch_arena.allocator(),
        .{ .root_motion_node = "Hip" },
    );
    const stride = store.findClip(loaded.clips, "Stride").?;
    const dodge = store.findClip(loaded.clips, "Dodge").?;
    const curve = store.findClip(loaded.clips, "Curve").?;
    try std.testing.expectEqual(@as(?u16, 1), store.skeletonRootMotionNode(loaded.skeleton));

    // Clip metadata.
    const tolerance: f32 = 1e-3;
    try expectVec3ApproxEqual(
        Vec3.init(0.0, 0.0, 2.0),
        store.clipRootMotionVelocity(stride),
        tolerance,
    );
    const curve_cycle = store.clipRootMotionCycle(curve);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 2.0), curve_cycle.translation, tolerance);
    try std.testing.expect(quaternionApproxEqual(quarter_turn, curve_cycle.rotation));

    const TestLayer = enum { base, overlay };
    var animator = Animator(TestLayer).init(loaded.skeleton);
    var pose_storage = try PoseStorage.init(gpa, 1, 3);
    defer pose_storage.deinit(gpa);
    var workspace = try PoseWorkspace.init(gpa, 3);
    defer workspace.deinit(gpa);
    const hip_rest_translation = Vec3.init(0.0, 100.0, 0.0);

    // Plain travel, then a single wrap (0.25 -> 1.25), then a multi-loop tick (0.25 -> 2.85).
    animator.play(.base, stride, .{ .extract_root_motion = true });
    var delta = animator.update(&store, 0.25);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 0.5), delta.translation, tolerance);
    try std.testing.expect(quaternionApproxEqual(Quaternion.identity, delta.rotation));
    var locals = animator.evaluateLocalPose(&store, &workspace, pose_storage.pose(0)).?;
    try expectVec3ApproxEqual(hip_rest_translation, locals[1].translation, tolerance);

    delta = animator.update(&store, 1.0);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 2.0), delta.translation, tolerance);
    delta = animator.update(&store, 2.6);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 5.2), delta.translation, tolerance);

    // A non-extracting override covering the root at half weight halves the travel.
    animator.play(.overlay, stride, .{ .weight = 0.5 });
    delta = animator.update(&store, 0.25);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 0.25), delta.translation, tolerance);

    // The same overlay masked to the spine no longer touches root motion.
    animator.configureLayer(.overlay, .{
        .mask = try store.createSubtreeMask(loaded.skeleton, "Spine"),
    });
    delta = animator.update(&store, 0.25);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 0.5), delta.translation, tolerance);
    animator.stopLayer(.overlay, 0.0);

    // Two loops of a curving clip: travel of the second loop happens in the turned frame
    // (+Z becomes +X after a quarter turn), and the rotations stack to a half turn.
    animator.play(.base, curve, .{ .extract_root_motion = true });
    delta = animator.update(&store, 2.0);
    try expectVec3ApproxEqual(Vec3.init(2.0, 0.0, 2.0), delta.translation, tolerance);
    try std.testing.expect(quaternionApproxEqual(Quaternion.rotateY(std.math.pi), delta.rotation));

    // A one-shot stops at its end instead of wrapping, then reports no travel.
    animator.play(.base, dodge, .{ .loop = false, .extract_root_motion = true });
    delta = animator.update(&store, 0.6);
    try expectVec3ApproxEqual(Vec3.init(0.6, 0.0, 0.0), delta.translation, tolerance);
    delta = animator.update(&store, 0.6);
    try expectVec3ApproxEqual(Vec3.init(0.4, 0.0, 0.0), delta.translation, tolerance);
    delta = animator.update(&store, 0.5);
    try expectVec3ApproxEqual(Vec3.zero, delta.translation, tolerance);

    // Without extraction the travel stays in the pose and nothing is reported.
    animator.play(.base, stride, .{});
    delta = animator.update(&store, 0.25);
    try expectVec3ApproxEqual(Vec3.zero, delta.translation, tolerance);
    try std.testing.expect(quaternionApproxEqual(Quaternion.identity, delta.rotation));
    locals = animator.evaluateLocalPose(&store, &workspace, pose_storage.pose(0)).?;
    try expectVec3ApproxEqual(Vec3.init(0.0, 100.0, 50.0), locals[1].translation, tolerance);
}

// Goal: scale authored on the root motion node itself (uniform or not) never changes reported
// travel, clips that animate the node's ancestors are rejected unless they only hold rest, and a
// split skeleton/clip load can still enable root motion. Stride moves Hip 200 local units, which
// the 0.01-scaled `Root` ancestor turns into 2 model units.
test "root motion ignores the node's own scale, rejects moving ancestors, and loads split" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const times = [_]f32{ 0.0, 1.0 };
    const times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&times),
    );
    const stride_positions = [_][3]f32{ .{ 0.0, 100.0, 0.0 }, .{ 0.0, 100.0, 200.0 } };
    const stride_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&stride_positions),
    );
    const ancestor_moving_positions = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 1.0, 0.0, 0.0 } };
    const ancestor_moving_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&ancestor_moving_positions),
    );
    const ancestor_rest_positions = [_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 } };
    const ancestor_rest_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&ancestor_rest_positions),
    );
    const samplers = [_]glb.AnimationSampler{
        .{ .input = times_accessor, .interpolation = .linear, .output = stride_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = ancestor_moving_accessor },
        .{ .input = times_accessor, .interpolation = .linear, .output = ancestor_rest_accessor },
    };
    const stride_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
    };
    const ancestor_moving_channels = [_]glb.AnimationChannel{
        .{ .sampler = 1, .target_node = 0, .target_path = .translation },
    };
    const ancestor_rest_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
        .{ .sampler = 2, .target_node = 0, .target_path = .translation },
    };
    const stride_animations = [_]glb.Animation{
        .{ .name = "Stride", .channels = &stride_channels, .samplers = &samplers },
        .{
            .name = "StrideAncestorRest",
            .channels = &ancestor_rest_channels,
            .samplers = &samplers,
        },
    };
    const ancestor_moving_animations = [_]glb.Animation{
        .{ .name = "AncestorMoving", .channels = &ancestor_moving_channels, .samplers = &samplers },
    };

    var uniform_nodes = rig.nodes;
    uniform_nodes[1].transform = .{ .trs = .{
        .translation = .{ 0.0, 100.0, 0.0 },
        .scale = .{ 0.5, 0.5, 0.5 },
    } };
    var non_uniform_nodes = rig.nodes;
    non_uniform_nodes[1].transform = .{ .trs = .{
        .translation = .{ 0.0, 100.0, 0.0 },
        .scale = .{ 2.0, 0.5, 1.0 },
    } };
    const uniform_document = fixture.makeDocument(&uniform_nodes, &rig.skins, &stride_animations);
    const non_uniform_document = fixture.makeDocument(
        &non_uniform_nodes,
        &rig.skins,
        &stride_animations,
    );
    const ancestor_document = fixture.makeDocument(
        &rig.nodes,
        &rig.skins,
        &ancestor_moving_animations,
    );

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const tolerance: f32 = 1e-3;
    const expected_velocity = Vec3.init(0.0, 0.0, 2.0);

    // Uniform and non-uniform scale on Hip itself both report the same travel, and a clip that
    // keys the ancestor only at rest still loads.
    for ([_]*const glb.Document{ &uniform_document, &non_uniform_document }) |document| {
        const loaded = try store.loadFromGLB(
            document,
            scratch_arena.allocator(),
            .{ .root_motion_node = "Hip" },
        );
        for ([_][]const u8{ "Stride", "StrideAncestorRest" }) |clip_name| {
            const clip = store.findClip(loaded.clips, clip_name).?;
            try expectVec3ApproxEqual(
                expected_velocity,
                store.clipRootMotionVelocity(clip),
                tolerance,
            );
        }
    }

    // A clip moving the 0.01-scaled ancestor fails the load and rolls back, but loads fine when
    // the skeleton has no root motion node.
    const skeleton_count_before = store.skeleton_count;
    try std.testing.expectError(
        error.RootMotionAncestorAnimated,
        store.loadFromGLB(
            &ancestor_document,
            scratch_arena.allocator(),
            .{ .root_motion_node = "Hip" },
        ),
    );
    try std.testing.expectEqual(skeleton_count_before, store.skeleton_count);
    _ = try store.loadFromGLB(&ancestor_document, scratch_arena.allocator(), .{});

    // Split loading: the skeleton names its root motion node, then clips load separately.
    const split_skeleton = try store.loadSkeletonFromGLB(
        &uniform_document,
        scratch_arena.allocator(),
        .{ .root_motion_node = "Hip" },
    );
    const split_clips = try store.loadClipsFromGLB(
        &uniform_document,
        split_skeleton,
        .by_node_index,
        scratch_arena.allocator(),
    );
    const split_stride = store.findClip(split_clips, "Stride").?;
    try expectVec3ApproxEqual(
        expected_velocity,
        store.clipRootMotionVelocity(split_stride),
        tolerance,
    );
}

// Goal: a synced set shares one phase whose cycle is the weighted mean of clip durations, blends
// poses and root motion by normalized weight, keeps phase when steered, carries phase in with
// `.match_layer`, and ignores steering once stopped. Walk is 1 s covering 2 model units; Run is
// 0.5 s covering 3 model units, so the two clips have different lengths and speeds.
test "synced sets share a weighted phase, blend pose and root motion, and steer in place" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);

    const rig = try buildScaledTwoJointRig(&fixture, gpa);
    const walk_times = [_]f32{ 0.0, 1.0 };
    const walk_times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&walk_times),
    );
    const run_times = [_]f32{ 0.0, 0.5 };
    const run_times_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        2,
        std.mem.sliceAsBytes(&run_times),
    );
    const walk_positions = [_][3]f32{ .{ 0.0, 100.0, 0.0 }, .{ 0.0, 100.0, 200.0 } };
    const walk_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&walk_positions),
    );
    const run_positions = [_][3]f32{ .{ 0.0, 100.0, 0.0 }, .{ 0.0, 100.0, 300.0 } };
    const run_accessor = try fixture.addAccessor(
        gpa,
        .vec3,
        .f32,
        2,
        std.mem.sliceAsBytes(&run_positions),
    );
    const samplers = [_]glb.AnimationSampler{
        .{ .input = walk_times_accessor, .interpolation = .linear, .output = walk_accessor },
        .{ .input = run_times_accessor, .interpolation = .linear, .output = run_accessor },
    };
    const walk_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
    };
    const run_channels = [_]glb.AnimationChannel{
        .{ .sampler = 1, .target_node = 1, .target_path = .translation },
    };
    const animations = [_]glb.Animation{
        .{ .name = "Walk", .channels = &walk_channels, .samplers = &samplers },
        .{ .name = "Run", .channels = &run_channels, .samplers = &samplers },
    };
    const document = fixture.makeDocument(&rig.nodes, &rig.skins, &animations);

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const loaded = try store.loadFromGLB(
        &document,
        scratch_arena.allocator(),
        .{ .root_motion_node = "Hip" },
    );
    const walk = store.findClip(loaded.clips, "Walk").?;
    const run = store.findClip(loaded.clips, "Run").?;

    const TestLayer = enum { base };
    var animator = Animator(TestLayer).init(loaded.skeleton);
    var pose_storage = try PoseStorage.init(gpa, 1, 3);
    defer pose_storage.deinit(gpa);
    var workspace = try PoseWorkspace.init(gpa, 3);
    defer workspace.deinit(gpa);
    const tolerance: f32 = 1e-3;
    const even_entries = [_]SyncEntry{
        .{ .clip = walk, .weight = 1.0 },
        .{ .clip = run, .weight = 1.0 },
    };

    // Raw weights 1:1 normalize to halves, so the cycle is 0.75 s and 0.375 s is half a cycle.
    // Walk samples at 0.5 s (z = 100) and Run at 0.25 s (z = 150): the pose blends to z = 125.
    animator.playSynced(.base, &even_entries, .{});
    _ = animator.update(&store, 0.375);
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.5),
        animator.layerNormalizedTime(&store, .base),
        1e-5,
    );
    try std.testing.expectApproxEqAbs(@as(f32, 0.375), animator.layerTime(.base), 1e-5);
    try std.testing.expect(animator.didCrossNormalizedTime(.base, 0.25));
    const locals = animator.evaluateLocalPose(&store, &workspace, pose_storage.pose(0)).?;
    try expectVec3ApproxEqual(Vec3.init(0.0, 100.0, 125.0), locals[1].translation, tolerance);

    // Root motion over the same half cycle: Walk travels 1, Run 1.5, blended evenly to 1.25.
    animator.playSynced(.base, &even_entries, .{ .extract_root_motion = true });
    var delta = animator.update(&store, 0.375);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 1.25), delta.translation, tolerance);

    // Steering to 3:1 keeps the phase at 0.5 and stretches the cycle to 0.875 s, so 0.4375 s
    // finishes the loop exactly. Walk covers its second half (1) and Run its second (1.5).
    animator.setSyncEntries(.base, &.{
        .{ .clip = walk, .weight = 3.0 },
        .{ .clip = run, .weight = 1.0 },
    }, .{});
    try std.testing.expectEqual(walk, animator.layerClip(.base));
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.5),
        animator.layerNormalizedTime(&store, .base),
        1e-5,
    );
    delta = animator.update(&store, 0.4375);
    try expectVec3ApproxEqual(Vec3.init(0.0, 0.0, 1.125), delta.translation, tolerance);
    try std.testing.expect(animator.didCrossNormalizedTime(.base, 0.75));
    try std.testing.expect(animator.didCrossNormalizedTime(.base, 0.0));
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.0),
        animator.layerNormalizedTime(&store, .base),
        1e-5,
    );

    // Zero-weight entries drop out, and a discontinuous swap queues a dead-blend transition.
    animator.setSyncEntries(.base, &.{
        .{ .clip = walk, .weight = 0.0 },
        .{ .clip = run, .weight = 2.0 },
    }, .{ .transition_seconds = 0.15 });
    try std.testing.expectEqual(run, animator.layerClip(.base));
    try std.testing.expectEqual(@as(u8, 1), animator.layers[0].clip_count);
    try std.testing.expect(animator.transition.pending_snapshot);

    // `.match_layer` carries the outgoing phase into a new set.
    animator.play(.base, walk, .{});
    _ = animator.update(&store, 0.25);
    animator.playSynced(.base, &even_entries, .{ .start_phase = .match_layer });
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.25),
        animator.layerNormalizedTime(&store, .base),
        1e-5,
    );

    // Steering a one-shot in its blend-out tail leaves its clips alone (exit starts at 0.5 s).
    animator.playSynced(.base, &.{.{ .clip = walk, .weight = 1.0 }}, .{
        .loop = false,
        .blend_out_seconds = 0.5,
    });
    _ = animator.update(&store, 0.6);
    try std.testing.expect(animator.layers[0].exiting);
    animator.setSyncEntries(.base, &.{.{ .clip = run, .weight = 1.0 }}, .{});
    try std.testing.expectEqual(walk, animator.layerClip(.base));

    // Steering a stopped layer never restarts it.
    animator.stopLayer(.base, 0.0);
    animator.setSyncEntries(.base, &even_entries, .{});
    try std.testing.expect(!animator.isLayerActive(.base));
    try std.testing.expectEqual(ClipHandle.none, animator.layerClip(.base));
}

test "loads Fox.glb and character-large.glb and evaluates dead-blended finite skin matrices" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);

    var workspace = try PoseWorkspace.init(gpa, node_count_max);
    defer workspace.deinit(gpa);

    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();

    {
        const file = try std.Io.Dir.cwd().openFile(io, "assets/mesh/Fox.glb", .{});
        defer file.close(io);

        const document = try glb.fromFile(file, io, scratch_arena.allocator(), null, .default);
        // `b_Root_00` sits under an authored -90 degree X axis fixup, which exercises the root
        // motion rest-frame decomposition on a real asset.
        const fox = try store.loadFromGLB(
            &document,
            scratch_arena.allocator(),
            .{ .root_motion_node = "b_Root_00" },
        );
        try std.testing.expectEqual(@as(u32, 24), store.skeletonJointCount(fox.skeleton));
        try std.testing.expectEqual(@as(u32, 3), fox.clips.count);

        const survey = store.findClip(fox.clips, "Survey").?;
        const walk = store.findClip(fox.clips, "Walk").?;
        const run = store.findClip(fox.clips, "Run").?;
        // The fox clips are authored in place: the root never moves, so no clip reports travel.
        for ([_]ClipHandle{ survey, walk, run }) |clip| {
            try expectVec3ApproxEqual(Vec3.zero, store.clipRootMotionVelocity(clip), 1e-6);
        }
        const head_node = store.findNode(fox.skeleton, "b_Head_05").?;

        var poses = try PoseStorage.init(gpa, 1, store.skeletonNodeCount(fox.skeleton));
        defer poses.deinit(gpa);
        poses.resetSlot(0, &store, fox.skeleton);

        const FoxLayer = enum { locomotion, additive };
        var animator = Animator(FoxLayer).init(fox.skeleton);
        var skin_matrices: [24]Mat4 = undefined;

        // 1. Phase-matched Walk -> Run transition preserves normalized locomotion phase, including
        // when `play` toggles Walk -> Run -> Walk twice in the same tick before `update`!
        const walk_duration = store.clipDuration(walk);
        const run_duration = store.clipDuration(run);
        animator.play(.locomotion, walk, .{ .loop = true });
        _ = animator.update(&store, walk_duration * 0.471);
        animator.evaluate(&store, &workspace, poses.pose(0), &skin_matrices);

        animator.play(.locomotion, run, .{
            .loop = true,
            .transition_seconds = 0.25,
            .start_phase = .match_layer,
        });
        animator.play(.locomotion, walk, .{
            .loop = true,
            .transition_seconds = 0.25,
            .start_phase = .match_layer,
        });
        try std.testing.expectApproxEqAbs(
            @as(f32, 0.471),
            animator.layerNormalizedTime(&store, .locomotion),
            1e-4,
        );
        _ = animator.update(&store, 0.0);
        try std.testing.expectApproxEqAbs(
            @as(f32, 0.471),
            animator.layerNormalizedTime(&store, .locomotion),
            1e-4,
        );

        animator.play(.locomotion, run, .{
            .loop = true,
            .transition_seconds = 0.25,
            .start_phase = .match_layer,
        });
        _ = animator.update(&store, 0.05);
        try std.testing.expectApproxEqAbs(
            @mod(run_duration * 0.471 + 0.05, run_duration),
            animator.layerTime(.locomotion),
            1e-4,
        );
        animator.evaluate(&store, &workspace, poses.pose(0), &skin_matrices);

        // 2. Additive clip swap at weight = 1.0 dead-blends smoothly (no 1.6 rad hard cut!).
        animator.configureLayer(.additive, .{ .blend_mode = .additive });
        animator.play(.additive, walk, .{ .loop = true, .weight = 1.0 });
        _ = animator.update(&store, 0.15);
        const before_swap_slice = animator.evaluateLocalPose(
            &store,
            &workspace,
            poses.pose(0),
        ).?;
        var before_swap_buffer: [node_count_max]LocalTransform = undefined;
        const before_swap = before_swap_buffer[0..before_swap_slice.len];
        @memcpy(before_swap, before_swap_slice);

        // Swap Walk -> Run on additive layer at weight 1.0; 0.1 ms later max rotation delta < 0.02.
        animator.play(.additive, run, .{ .loop = true, .weight = 1.0, .transition_seconds = 0.15 });
        _ = animator.update(&store, 0.0001);
        const after_swap = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
        var max_angle_delta: f32 = 0.0;
        for (before_swap, after_swap) |before, after| {
            const dot = std.math.clamp(@abs(before.rotation.dot(after.rotation)), 0.0, 1.0);
            const angle = 2.0 * std.math.acos(dot);
            max_angle_delta = @max(max_angle_delta, angle);
        }
        try std.testing.expect(max_angle_delta < 0.02);

        // 3. Calling `play` AFTER `update` seeds elapsed from `last_update_delta_seconds` (no
        // 1-frame freeze at elapsed == 0).
        animator.stopLayer(.additive, 0.0);
        _ = animator.update(&store, 0.05);
        animator.play(.locomotion, survey, .{ .loop = true, .transition_seconds = 0.2 });
        _ = animator.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
        try std.testing.expectApproxEqAbs(
            @as(f32, 0.05),
            animator.transition.transition_elapsed_seconds,
            1e-5,
        );

        animator.evaluate(&store, &workspace, poses.pose(0), &skin_matrices);
        for (skin_matrices) |matrix| {
            for (matrix.columns) |column| {
                for (column) |entry| try std.testing.expect(std.math.isFinite(entry));
            }
        }
        const head_global = workspace.globalMatrix(head_node);
        for (head_global.columns) |column| {
            for (column) |entry| try std.testing.expect(std.math.isFinite(entry));
        }

        // 4. Reusing slot 0 for a brand-new `Animator` of the SAME skeleton WITHOUT `resetSlot`
        // must NOT inherit the previous occupant's pose (even when spawned with a transition!).
        var recycled_spawn = Animator(FoxLayer).init(fox.skeleton);
        recycled_spawn.play(.locomotion, walk, .{ .loop = true, .transition_seconds = 0.25 });
        _ = recycled_spawn.update(&store, 0.05);
        const spawn_pose = recycled_spawn.evaluateLocalPose(
            &store,
            &workspace,
            poses.pose(0),
        ).?;
        try std.testing.expect(recycled_spawn.transition.pose_bound);
        try std.testing.expect(!recycled_spawn.transition.transition_active);

        var expected_walk: [node_count_max]LocalTransform = undefined;
        const expected_slice = expected_walk[0..spawn_pose.len];
        store.resetPose(fox.skeleton, expected_slice);
        store.sampleClip(walk, 0.05, true, expected_slice);
        for (expected_slice, spawn_pose) |expected, actual| {
            try std.testing.expect(quaternionApproxEqual(expected.rotation, actual.rotation));
        }

        // Subsequent transitions on that spawn still dead-blend normally now that `pose_bound`.
        recycled_spawn.play(.locomotion, run, .{ .loop = true, .transition_seconds = 0.25 });
        _ = recycled_spawn.update(&store, 0.05);
        _ = recycled_spawn.evaluateLocalPose(&store, &workspace, poses.pose(0)).?;
        try std.testing.expect(recycled_spawn.transition.transition_active);

        // 5. Undersized `PoseStorage` stride panics under `std.debug.runtime_safety` and degrades
        // cleanly (disabling transitions without OOB writes) in unsafe release builds.
        if (!std.debug.runtime_safety) {
            var undersized_poses = try PoseStorage.init(gpa, 1, 8);
            defer undersized_poses.deinit(gpa);
            var undersized_animator = Animator(FoxLayer).init(fox.skeleton);
            undersized_animator.play(.locomotion, walk, .{
                .loop = true,
                .transition_seconds = 0.25,
            });
            _ = undersized_animator.update(&store, 0.05);
            const degraded_pose = undersized_animator.evaluateLocalPose(
                &store,
                &workspace,
                undersized_poses.pose(0),
            ).?;
            try std.testing.expect(!undersized_animator.transition.pose_bound);
            try std.testing.expect(!undersized_animator.transition.transition_active);
            for (expected_slice, degraded_pose) |expected, actual| {
                try std.testing.expect(quaternionApproxEqual(expected.rotation, actual.rotation));
            }
        }
    }

    _ = scratch_arena.reset(.retain_capacity);

    {
        const file = try std.Io.Dir.cwd().openFile(io, "assets/mesh/character-large.glb", .{});
        defer file.close(io);

        const document = try glb.fromFile(file, io, scratch_arena.allocator(), null, .default);
        const character = try store.loadFromGLB(&document, scratch_arena.allocator(), .{});
        try std.testing.expectEqual(@as(u32, 45), store.skeletonJointCount(character.skeleton));
        try std.testing.expectEqual(@as(u32, 0), character.clips.count);

        const upper_body = try store.createSubtreeMask(character.skeleton, "Hips");
        try std.testing.expect(store.isMaskValid(upper_body));
    }
}

// Goal: clips made on a short body keep the bone lengths of a tall one and move its hips in
// proportion, for linear and cubic spline keys, while `.by_name` still copies keys as authored.
test "retargeted clips keep the bone lengths of the skeleton they are loaded onto" {
    const gpa = std.testing.allocator;
    var fixture: SyntheticFixture = .{};
    defer fixture.deinit(gpa);
    const rig = try buildScaledTwoJointRig(&fixture, gpa);

    // The short body's hip rests at 50 and dips to 40. The tall one rests at 100.
    var short_nodes = rig.nodes;
    short_nodes[1].transform = .{ .trs = .{ .translation = .{ 0.0, 50.0, 0.0 } } };
    short_nodes[2].transform = .{ .trs = .{ .translation = .{ 0.0, 80.0, 0.0 } } };
    const times = [_]f32{ 0.0, 1.0 };
    const hip_keys = [_][3]f32{ .{ 0.0, 50.0, 0.0 }, .{ 0.0, 40.0, 5.0 } };
    const spine_keys = [_][3]f32{ .{ 0.0, 80.0, 0.0 }, .{ 0.0, 80.0, 0.0 } };
    // Flat at both ends except for the tangent that leaves the first key.
    const hip_spline_keys = [_][3]f32{
        .{ 0.0, 0.0, 0.0 }, .{ 0.0, 50.0, 0.0 }, .{ 8.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 }, .{ 0.0, 50.0, 0.0 }, .{ 0.0, 0.0, 0.0 },
    };
    const time_accessor = try fixture.addAccessor(
        gpa,
        .scalar,
        .f32,
        times.len,
        std.mem.sliceAsBytes(&times),
    );
    var output_accessors: [3]u32 = undefined;
    for (&output_accessors, [_][]const [3]f32{
        &hip_keys,
        &spine_keys,
        &hip_spline_keys,
    }) |*accessor, keys| {
        accessor.* = try fixture.addAccessor(
            gpa,
            .vec3,
            .f32,
            @intCast(keys.len),
            std.mem.sliceAsBytes(keys),
        );
    }
    const samplers = [_]glb.AnimationSampler{
        .{ .input = time_accessor, .output = output_accessors[0], .interpolation = .linear },
        .{ .input = time_accessor, .output = output_accessors[1], .interpolation = .linear },
        .{ .input = time_accessor, .output = output_accessors[2], .interpolation = .cubicspline },
    };
    const dip_channels = [_]glb.AnimationChannel{
        .{ .sampler = 0, .target_node = 1, .target_path = .translation },
        .{ .sampler = 1, .target_node = 2, .target_path = .translation },
    };
    const sway_channels = [_]glb.AnimationChannel{
        .{ .sampler = 2, .target_node = 1, .target_path = .translation },
    };
    const animations = [_]glb.Animation{
        .{ .name = "Dip", .channels = &dip_channels, .samplers = &samplers },
        .{ .name = "Sway", .channels = &sway_channels, .samplers = &samplers },
    };
    const tall_document = fixture.makeDocument(&rig.nodes, &rig.skins, &.{});
    const short_document = fixture.makeDocument(&short_nodes, &.{}, &animations);

    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    const skeleton = try store.loadSkeletonFromGLB(&tall_document, scratch, .{});
    const hip: usize = store.findNode(skeleton, "Hip").?;
    const spine: usize = store.findNode(skeleton, "Spine").?;
    var locals: [3]LocalTransform = undefined;

    const retargeted =
        try store.loadClipsFromGLB(&short_document, skeleton, .by_name_retargeted, scratch);
    store.resetPose(skeleton, &locals);
    store.sampleClip(store.findClip(retargeted, "Dip").?, 1.0, false, &locals);
    try expectVec3ApproxEqual(Vec3.init(0.0, 80.0, 10.0), locals[hip].translation, 1e-4);
    try expectVec3ApproxEqual(Vec3.init(0.0, 100.0, 0.0), locals[spine].translation, 1e-4);

    // The Hermite weight of the first key's tangent is 0.125 halfway: 8 * 0.125 on the short body.
    store.resetPose(skeleton, &locals);
    store.sampleClip(store.findClip(retargeted, "Sway").?, 0.5, false, &locals);
    try expectVec3ApproxEqual(Vec3.init(2.0, 100.0, 0.0), locals[hip].translation, 1e-4);

    const copied = try store.loadClipsFromGLB(&short_document, skeleton, .by_name, scratch);
    store.resetPose(skeleton, &locals);
    store.sampleClip(store.findClip(copied, "Dip").?, 1.0, false, &locals);
    try expectVec3ApproxEqual(Vec3.init(0.0, 40.0, 5.0), locals[hip].translation, 1e-4);
    try expectVec3ApproxEqual(Vec3.init(0.0, 80.0, 0.0), locals[spine].translation, 1e-4);
}

test "TranslationRemap carries rest onto rest exactly at centimeter scale" {
    var random_state = std.Random.DefaultPrng.init(7);
    const random = random_state.random();
    for (0..1000) |_| {
        var values: [6]f32 = undefined;
        for (&values) |*value| value.* = (random.float(f32) - 0.5) * 300.0;
        const source_rest = Vec3.init(values[0], values[1], values[2]);
        const target_rest = Vec3.init(values[3], values[4], values[5]);
        const remap = TranslationRemap.between(source_rest, target_rest);
        try std.testing.expectEqual(target_rest, remap.applyToPoint(source_rest));
    }

    const point = Vec3.init(12.5, -80.0, 3.25);
    try std.testing.expectEqual(point, TranslationRemap.identity.applyToPoint(point));
}

// Goal: the idle clip, made on a shorter body, keeps the large character's feet on the ground.
test "idle.glb plays on character-large.glb with planted feet and unchanged bones" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    var store = try AnimationStore.init(gpa, .{});
    defer store.deinit(gpa);

    const body_file = try std.Io.Dir.cwd().openFile(io, "assets/mesh/character-large.glb", .{});
    defer body_file.close(io);
    const body_document = try glb.fromFile(body_file, io, scratch, null, .default);
    const skeleton = try store.loadSkeletonFromGLB(&body_document, scratch, .{});
    const clip_file = try std.Io.Dir.cwd().openFile(io, "assets/mesh/idle.glb", .{});
    defer clip_file.close(io);
    const clip_document = try glb.fromFile(clip_file, io, scratch, null, .default);
    const clips =
        try store.loadClipsFromGLB(&clip_document, skeleton, .by_name_retargeted, scratch);
    const idle = store.findClip(clips, "Idle").?;

    const node_count: usize = store.skeletonNodeCount(skeleton);
    const rest = try scratch.alloc(LocalTransform, node_count);
    const locals = try scratch.alloc(LocalTransform, node_count);
    const globals = try scratch.alloc(Mat4, node_count);
    const skin_matrices = try scratch.alloc(Mat4, store.skeletonJointCount(skeleton));
    store.resetPose(skeleton, rest);
    store.computeSkinMatrices(skeleton, rest, globals, skin_matrices);
    const shin: usize = store.findNode(skeleton, "LeftLeg").?;
    const toes = [_]usize{
        store.findNode(skeleton, "LeftToes").?,
        store.findNode(skeleton, "RightToes").?,
    };
    const rest_toe_height = globals[toes[0]].columns[3][1];

    for ([_]f32{ 0.0, 0.3, 0.6, 0.9 }) |time_seconds| {
        store.resetPose(skeleton, locals);
        store.sampleClip(idle, time_seconds, true, locals);
        try expectVec3ApproxEqual(rest[shin].translation, locals[shin].translation, 1e-4);
        store.computeSkinMatrices(skeleton, locals, globals, skin_matrices);
        // The body is about 3 units tall, so this is about 1% of its height.
        for (toes) |toe| {
            const toe_height = globals[toe].columns[3][1];
            try std.testing.expectApproxEqAbs(rest_toe_height, toe_height, 0.04);
        }
    }
}
