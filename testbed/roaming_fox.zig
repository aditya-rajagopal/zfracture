//! Foxes that wander the dungeon's southern room on their own, shared by the 3D testbeds.

const std = @import("std");
const assert = std.debug.assert;

const fr = @import("fracture");
const Vec3 = fr.math.Vec3;
const Quaternion = fr.math.Quaternion;
const Transform = fr.math.Transform;
const Mat4 = fr.math.Mat4;
const animation = fr.animation;
const Renderer = fr.Renderer;
const VulkanRenderer = fr.VulkanRenderer;

pub const FoxLayer = enum {
    locomotion,
    look_around,
};

pub const roaming_fox_count: u32 = 3;
pub const fox_model_scale: f32 = 0.015;

pub const FoxAssets = struct {
    model: Renderer.SkinnedModelHandle,
    skeleton: animation.SkeletonHandle,
    /// `Survey`, `Walk`, and `Run`.
    clips: [3]animation.ClipHandle,
    neck_head_mask: animation.MaskHandle,
    head_node: ?u16,
};

/// A round spot on the floor that foxes walk around. Their position is between their paws, and they
/// turn half a meter short of the edge, which puts the nose half a meter inside it.
pub const Obstacle = struct {
    x: f32,
    z: f32,
    radius_meters: f32,
};

pub fn loadFoxAssets(
    io: std.Io,
    gpa: std.mem.Allocator,
    renderer: *VulkanRenderer,
    animation_store: *animation.AnimationStore,
) !FoxAssets {
    // Parse `Fox.glb` once and feed the exact same `glb.Document` to both `AnimationStore` and
    // `VulkanRenderer`, sharing rest-pose skin matrices for conservative OBB culling bounds.
    const fox_path = "assets/mesh/Fox.glb";
    const fox_file = try std.Io.Dir.cwd().openFile(io, fox_path, .{});
    defer fox_file.close(io);

    var glb_scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer glb_scratch_arena.deinit();
    const glb_scratch = glb_scratch_arena.allocator();

    var diagnostic: ?[]const u8 = null;
    errdefer if (diagnostic) |message| {
        std.log.err("Failed to parse GLB {s}: {s}", .{ fox_path, message });
    };
    const fox_document = try fr.glb.fromFile(fox_file, io, glb_scratch, &diagnostic, .default);
    const fox_anim = try animation_store.loadFromGLB(&fox_document, glb_scratch, .{
        .skin_index = 0,
        .match_mode = .by_node_index,
    });
    assert(fox_anim.clips.count >= 3);

    const fox_node_count = animation_store.skeletonNodeCount(fox_anim.skeleton);
    const fox_joint_count = animation_store.skeletonJointCount(fox_anim.skeleton);
    const rest_locals = try glb_scratch.alloc(
        animation.LocalTransform,
        @as(usize, fox_node_count),
    );
    const rest_globals = try glb_scratch.alloc(Mat4, @as(usize, fox_node_count));
    const rest_skins = try glb_scratch.alloc(Mat4, @as(usize, fox_joint_count));
    animation_store.resetPose(fox_anim.skeleton, rest_locals);
    animation_store.computeSkinMatrices(
        fox_anim.skeleton,
        rest_locals,
        rest_globals,
        rest_skins,
    );
    const model = try renderer.loadSkinnedGLBDocument(gpa, &fox_document, fox_path, .{
        .skin_index = 0,
        .rest_skin_matrices = rest_skins,
    });
    const clips = [3]animation.ClipHandle{
        animation_store.findClip(fox_anim.clips, "Survey") orelse
            animation_store.clipAt(fox_anim.clips, 0),
        animation_store.findClip(fox_anim.clips, "Walk") orelse
            animation_store.clipAt(fox_anim.clips, 1),
        animation_store.findClip(fox_anim.clips, "Run") orelse
            animation_store.clipAt(fox_anim.clips, 2),
    };
    const neck_head_mask = try animation_store.createSubtreeMask(
        fox_anim.skeleton,
        "b_Neck_04",
    );

    return .{
        .model = model,
        .skeleton = fox_anim.skeleton,
        .clips = clips,
        .neck_head_mask = neck_head_mask,
        .head_node = animation_store.findNode(fox_anim.skeleton, "b_Head_05"),
    };
}

/// Autonomous roaming fox in the dungeon's southern room (`x in [-5.4, 5.4], z in [7.6, 13.4]`).
/// Calibrates linear speed directly to `Fox.glb`'s 4-paw stance sweep (`~110 u/s` walk,
/// `~200 u/s` run at `1.0x`) and locks `.locomotion` playback speed during ramps and turns so paws
/// stay planted without slipping, while layering masked `b_Neck_04` `Survey` over `Walk`.
pub const RoamingFox = struct {
    animator: animation.Animator(FoxLayer),
    pose_slot: u32,
    position_x: f32,
    position_z: f32,
    yaw_radians: f32,
    target_yaw_radians: f32,
    current_speed_mps: f32,
    state: State,
    state_timer_seconds: f32,
    look_around_timer_seconds: f32,
    look_around_active: bool,
    /// Color for testbeds that put a glowing cube on the fox's head.
    emissive_color: [3]f32,
    prng: std.Random.DefaultPrng,

    const State = enum {
        surveying,
        walking,
        running,
    };

    const pen_min_x: f32 = -5.4;
    const pen_max_x: f32 = 5.4;
    const pen_min_z: f32 = 7.6;
    const pen_max_z: f32 = 13.4;
    const wall_lookahead_meters: f32 = 0.50;

    // Ground speeds calibrated from `Fox.glb` paw stance velocity multiplied by `fox_model_scale`.
    const walk_authored_speed_mps: f32 = 1.65;
    const run_authored_speed_mps: f32 = 3.00;
    const run_target_speed_mps: f32 = 4.35;
    const acceleration_mps2: f32 = 5.5;
    const walk_turn_rate_rad_per_s: f32 = 4.2;
    const run_turn_rate_rad_per_s: f32 = 3.6;

    pub fn transform(self: *const RoamingFox) Transform {
        return Transform.init(
            Vec3.init(self.position_x, 0.0, self.position_z),
            Quaternion.rotateY(self.yaw_radians),
            Vec3.splat(fox_model_scale),
        );
    }

    /// The fox walks around `obstacles`.
    pub fn update(
        self: *RoamingFox,
        store: *const animation.AnimationStore,
        clips: [3]animation.ClipHandle,
        obstacles: []const Obstacle,
        delta_seconds: f32,
    ) void {
        assert(std.math.isFinite(delta_seconds));
        assert(delta_seconds >= 0.0);

        const survey_clip = clips[0];
        const walk_clip = clips[1];
        const run_clip = clips[2];

        self.state_timer_seconds -= delta_seconds;

        switch (self.state) {
            .surveying => {
                self.current_speed_mps = moveToward(
                    self.current_speed_mps,
                    0.0,
                    acceleration_mps2 * delta_seconds,
                );
                self.animator.setLayerSpeed(.locomotion, 1.0);
                if (self.state_timer_seconds <= 0.0) {
                    self.pickInwardHeading(obstacles);
                    if (self.randomFloat() < 0.70) {
                        self.enterWalk(walk_clip, 0.25, .zero);
                    } else {
                        self.enterRun(run_clip, 0.25, .zero);
                    }
                }
            },
            .walking, .running => {
                const is_running = self.state == .running;
                const yaw_delta = wrapAngleRadians(self.target_yaw_radians - self.yaw_radians);
                const abs_yaw_delta = @abs(yaw_delta);
                const turn_rate = if (abs_yaw_delta > 0.8)
                    5.5
                else if (is_running)
                    run_turn_rate_rad_per_s
                else
                    walk_turn_rate_rad_per_s;
                const max_turn = turn_rate * delta_seconds;
                self.yaw_radians = wrapAngleRadians(
                    self.yaw_radians + std.math.clamp(yaw_delta, -max_turn, max_turn),
                );

                // Slow during sharp turns so paws pivot cleanly without grinding into walls.
                const turn_speed_factor: f32 = if (abs_yaw_delta > 0.8)
                    0.30
                else if (abs_yaw_delta > 0.35)
                    0.60
                else
                    1.0;
                const desired_speed = (if (is_running)
                    run_target_speed_mps
                else
                    walk_authored_speed_mps) * turn_speed_factor;
                self.current_speed_mps = moveToward(
                    self.current_speed_mps,
                    desired_speed,
                    acceleration_mps2 * delta_seconds,
                );

                const authored_speed = if (is_running)
                    run_authored_speed_mps
                else
                    walk_authored_speed_mps;
                const playback_speed = std.math.clamp(
                    self.current_speed_mps / authored_speed,
                    0.55,
                    1.65,
                );
                self.animator.setLayerSpeed(.locomotion, playback_speed);

                // `Fox.glb` faces `+Z` in model space, so `rotateY(yaw)` maps forward to
                // `(sin(yaw), cos(yaw))`.
                const forward_x = @sin(self.yaw_radians);
                const forward_z = @cos(self.yaw_radians);
                self.position_x = std.math.clamp(
                    self.position_x + forward_x * self.current_speed_mps * delta_seconds,
                    pen_min_x,
                    pen_max_x,
                );
                self.position_z = std.math.clamp(
                    self.position_z + forward_z * self.current_speed_mps * delta_seconds,
                    pen_min_z,
                    pen_max_z,
                );

                self.leaveObstacles(obstacles);

                // Only trigger wall stops once aligned with the chosen heading so a fox pivoting
                // away from a wall after surveying does not immediately re-trigger `Survey`.
                const probe_x = self.position_x + forward_x * wall_lookahead_meters;
                const probe_z = self.position_z + forward_z * wall_lookahead_meters;
                const nearing_wall = abs_yaw_delta < 0.35 and
                    ((probe_x < pen_min_x and forward_x < -0.05) or
                        (probe_x > pen_max_x and forward_x > 0.05) or
                        (probe_z < pen_min_z and forward_z < -0.05) or
                        (probe_z > pen_max_z and forward_z > 0.05));
                const nearing_obstacle = abs_yaw_delta < 0.35 and
                    self.isFacingObstacle(obstacles, probe_x, probe_z);

                if (nearing_wall) {
                    self.enterSurvey(survey_clip);
                } else if (nearing_obstacle) {
                    self.pickInwardHeading(obstacles);
                } else if (self.state_timer_seconds <= 0.0) {
                    const roll = self.randomFloat();
                    if (!is_running) {
                        if (roll < 0.45) {
                            self.enterRun(run_clip, 0.25, .match_layer);
                        } else if (roll < 0.80) {
                            self.pickInwardHeading(obstacles);
                            self.state_timer_seconds = self.randomRange(2.0, 4.2);
                        } else {
                            self.enterSurvey(survey_clip);
                        }
                    } else {
                        if (roll < 0.65) {
                            self.enterWalk(walk_clip, 0.30, .match_layer);
                        } else {
                            self.pickInwardHeading(obstacles);
                            self.state_timer_seconds = self.randomRange(1.4, 2.8);
                        }
                    }
                }

                // Occasionally layer masked `b_Neck_04` `Survey` on top of `Walk` so the fox
                // glances side-to-side without breaking stride.
                if (self.state == .walking) {
                    self.look_around_timer_seconds -= delta_seconds;
                    if (self.look_around_timer_seconds <= 0.0) {
                        if (self.look_around_active) {
                            self.animator.stopLayer(.look_around, 0.28);
                            self.look_around_active = false;
                            self.look_around_timer_seconds = self.randomRange(1.4, 2.8);
                        } else {
                            self.animator.play(.look_around, survey_clip, .{
                                .loop = true,
                                .transition_seconds = 0.28,
                            });
                            self.look_around_active = true;
                            self.look_around_timer_seconds = self.randomRange(2.2, 3.6);
                        }
                    }
                }
            },
        }

        _ = self.animator.update(store, delta_seconds);
    }

    fn enterSurvey(self: *RoamingFox, survey_clip: animation.ClipHandle) void {
        if (self.look_around_active) {
            self.animator.stopLayer(.look_around, 0.22);
            self.look_around_active = false;
        }
        self.state = .surveying;
        self.state_timer_seconds = self.randomRange(1.8, 3.2);
        self.animator.setLayerSpeed(.locomotion, 1.0);
        self.animator.play(.locomotion, survey_clip, .{
            .loop = true,
            .transition_seconds = 0.30,
        });
    }

    fn enterWalk(
        self: *RoamingFox,
        walk_clip: animation.ClipHandle,
        transition_seconds: f32,
        start_phase: animation.StartPhase,
    ) void {
        self.state = .walking;
        self.state_timer_seconds = self.randomRange(2.4, 4.8);
        self.look_around_timer_seconds = self.randomRange(0.7, 2.0);
        self.animator.play(.locomotion, walk_clip, .{
            .loop = true,
            .transition_seconds = transition_seconds,
            .start_phase = start_phase,
        });
    }

    fn enterRun(
        self: *RoamingFox,
        run_clip: animation.ClipHandle,
        transition_seconds: f32,
        start_phase: animation.StartPhase,
    ) void {
        if (self.look_around_active) {
            self.animator.stopLayer(.look_around, 0.22);
            self.look_around_active = false;
        }
        self.state = .running;
        self.state_timer_seconds = self.randomRange(1.5, 3.2);
        self.animator.play(.locomotion, run_clip, .{
            .loop = true,
            .transition_seconds = transition_seconds,
            .start_phase = start_phase,
        });
    }

    /// Moves the fox out of any obstacle it cut into while turning.
    fn leaveObstacles(self: *RoamingFox, obstacles: []const Obstacle) void {
        for (obstacles) |obstacle| {
            assert(obstacle.radius_meters > 0.0);
            const dx = self.position_x - obstacle.x;
            const dz = self.position_z - obstacle.z;
            const distance = @sqrt(dx * dx + dz * dz);
            if (distance >= obstacle.radius_meters or distance < 1.0e-3) continue;
            const push = obstacle.radius_meters / distance;
            self.position_x = std.math.clamp(obstacle.x + dx * push, pen_min_x, pen_max_x);
            self.position_z = std.math.clamp(obstacle.z + dz * push, pen_min_z, pen_max_z);
        }
    }

    fn isFacingObstacle(
        self: *const RoamingFox,
        obstacles: []const Obstacle,
        probe_x: f32,
        probe_z: f32,
    ) bool {
        for (obstacles) |obstacle| {
            const dx = obstacle.x - probe_x;
            const dz = obstacle.z - probe_z;
            if (dx * dx + dz * dz >= obstacle.radius_meters * obstacle.radius_meters) continue;
            const ahead = (obstacle.x - self.position_x) * @sin(self.yaw_radians) +
                (obstacle.z - self.position_z) * @cos(self.yaw_radians);
            if (ahead > 0.0) return true;
        }
        return false;
    }

    /// True if an obstacle lies on the straight line from the fox to the target.
    fn isPathBlocked(
        self: *const RoamingFox,
        obstacles: []const Obstacle,
        target_x: f32,
        target_z: f32,
    ) bool {
        const path_x = target_x - self.position_x;
        const path_z = target_z - self.position_z;
        const length_sq = path_x * path_x + path_z * path_z;
        assert(length_sq > 0.0);
        for (obstacles) |obstacle| {
            const offset_x = obstacle.x - self.position_x;
            const offset_z = obstacle.z - self.position_z;
            const t = std.math.clamp(
                (offset_x * path_x + offset_z * path_z) / length_sq,
                0.0,
                1.0,
            );
            // Behind the fox: it is walking away.
            if (t == 0.0) continue;
            const dx = offset_x - path_x * t;
            const dz = offset_z - path_z * t;
            if (dx * dx + dz * dz < obstacle.radius_meters * obstacle.radius_meters) return true;
        }
        return false;
    }

    fn pickInwardHeading(self: *RoamingFox, obstacles: []const Obstacle) void {
        // If every attempt fails: the clear strip north of the campfire, still inside the pen.
        var target_x: f32 = 1.5;
        var target_z: f32 = 8.4;
        var attempt: u32 = 0;
        // Obstacles rule out many headings and long paths, so then look harder for shorter ones.
        const attempts_max: u32 = if (obstacles.len > 0) 32 else 8;
        const path_meters_min: f32 = if (obstacles.len > 0) 1.8 else 3.0;
        while (attempt < attempts_max) : (attempt += 1) {
            const candidate_x = self.randomRange(pen_min_x + 0.9, pen_max_x - 0.9);
            const candidate_z = self.randomRange(pen_min_z + 0.7, pen_max_z - 0.7);
            const dx = candidate_x - self.position_x;
            const dz = candidate_z - self.position_z;
            if (dx * dx + dz * dz >= path_meters_min * path_meters_min and
                !self.isPathBlocked(obstacles, candidate_x, candidate_z))
            {
                target_x = candidate_x;
                target_z = candidate_z;
                break;
            }
        }
        self.target_yaw_radians = std.math.atan2(
            target_x - self.position_x,
            target_z - self.position_z,
        );
    }

    fn randomFloat(self: *RoamingFox) f32 {
        return self.prng.random().float(f32);
    }

    fn randomRange(self: *RoamingFox, min_value: f32, max_value: f32) f32 {
        assert(max_value >= min_value);
        return min_value + (max_value - min_value) * self.randomFloat();
    }
};

pub fn initRoamingFoxes(
    assets: FoxAssets,
    obstacles: []const Obstacle,
) [roaming_fox_count]RoamingFox {
    const InitialSpec = struct {
        pose_slot: u32,
        x: f32,
        z: f32,
        yaw_radians: f32,
        state: RoamingFox.State,
        state_timer_seconds: f32,
        start_look_around: bool,
        emissive_color: [3]f32,
        seed: u64,
    };
    const specs = [roaming_fox_count]InitialSpec{
        .{
            .pose_slot = 1,
            .x = -3.0,
            .z = 9.2,
            .yaw_radians = 0.85,
            .state = .walking,
            .state_timer_seconds = 3.4,
            .start_look_around = true,
            .emissive_color = .{ 0.6, 7.2, 10.5 }, // Electric cyan
            .seed = 0x5F0C_1001,
        },
        .{
            .pose_slot = 2,
            .x = 0.5,
            .z = 11.4,
            .yaw_radians = -1.15,
            .state = .running,
            .state_timer_seconds = 2.0,
            .start_look_around = false,
            .emissive_color = .{ 10.5, 5.2, 0.5 }, // Warm amber gold
            .seed = 0x5F0C_2002,
        },
        .{
            .pose_slot = 3,
            .x = 3.2,
            .z = 9.5,
            .yaw_radians = -2.20,
            .state = .surveying,
            .state_timer_seconds = 1.6,
            .start_look_around = false,
            .emissive_color = .{ 10.0, 1.0, 7.5 }, // Vivid magenta
            .seed = 0x5F0C_3003,
        },
    };

    var foxes: [roaming_fox_count]RoamingFox = undefined;
    for (specs, 0..) |spec, index| {
        var animator = animation.Animator(FoxLayer).init(assets.skeleton);
        animator.configureLayer(.look_around, .{
            .mask = assets.neck_head_mask,
            .blend_mode = .override,
        });
        const initial_clip = switch (spec.state) {
            .surveying => assets.clips[0],
            .walking => assets.clips[1],
            .running => assets.clips[2],
        };
        animator.play(.locomotion, initial_clip, .{
            .loop = true,
            .transition_seconds = 0.0,
        });
        if (spec.start_look_around) {
            animator.play(.look_around, assets.clips[0], .{
                .loop = true,
                .transition_seconds = 0.0,
            });
        }
        const initial_speed: f32 = switch (spec.state) {
            .surveying => 0.0,
            .walking => RoamingFox.walk_authored_speed_mps,
            .running => RoamingFox.run_target_speed_mps,
        };
        foxes[index] = .{
            .animator = animator,
            .pose_slot = spec.pose_slot,
            .position_x = spec.x,
            .position_z = spec.z,
            .yaw_radians = spec.yaw_radians,
            .target_yaw_radians = spec.yaw_radians,
            .current_speed_mps = initial_speed,
            .state = spec.state,
            .state_timer_seconds = spec.state_timer_seconds,
            .look_around_timer_seconds = if (spec.start_look_around) 2.8 else 1.4,
            .look_around_active = spec.start_look_around,
            .emissive_color = spec.emissive_color,
            .prng = std.Random.DefaultPrng.init(spec.seed),
        };
        foxes[index].leaveObstacles(obstacles);
    }
    return foxes;
}

fn wrapAngleRadians(angle_radians: f32) f32 {
    return std.math.atan2(@sin(angle_radians), @cos(angle_radians));
}

fn moveToward(current: f32, target: f32, max_delta: f32) f32 {
    assert(max_delta >= 0.0);
    const diff = target - current;
    if (@abs(diff) <= max_delta) return target;
    return current + std.math.copysign(max_delta, diff);
}
