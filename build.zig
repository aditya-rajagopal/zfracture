const std = @import("std");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    switch (target.result.os.tag) {
        .windows => if (target.result.cpu.arch != .x86_64) return error.UnsupportedArchitecture,
        .macos => if (target.result.cpu.arch != .aarch64) return error.UnsupportedArchitecture,
        else => return error.UnsupportedOS,
    }
    // ==================================== VULKAN ==================================/

    const registry = b.dependency("vulkan_headers", .{}).path("registry/vk.xml");
    const vulkan = b.dependency("vulkan", .{
        .registry = registry,
    }).module("vulkan-zig");

    // ====================================== Shader Compile =======================/

    const quad_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/quad.slang"),
        "quad.spv",
    );
    const quad_shader_module = b.createModule(.{
        .root_source_file = quad_shader_file,
    });

    const mesh_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/mesh.slang"),
        "mesh.spv",
    );
    const mesh_shader_module = b.createModule(.{
        .root_source_file = mesh_shader_file,
    });

    const tonemap_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/tonemap.slang"),
        "tonemap.spv",
    );
    const tonemap_shader_module = b.createModule(.{
        .root_source_file = tonemap_shader_file,
    });

    const bloom_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/bloom.slang"),
        "bloom.spv",
    );
    const bloom_shader_module = b.createModule(.{
        .root_source_file = bloom_shader_file,
    });

    const shadow_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/shadow.slang"),
        "shadow.spv",
    );
    const shadow_shader_module = b.createModule(.{
        .root_source_file = shadow_shader_file,
    });

    const brdf_lut_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/brdf_lut.slang"),
        "brdf_lut.spv",
    );
    const brdf_lut_shader_module = b.createModule(.{
        .root_source_file = brdf_lut_shader_file,
    });

    const hiz_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/hiz.slang"),
        "hiz.spv",
    );
    const hiz_shader_module = b.createModule(.{
        .root_source_file = hiz_shader_file,
    });

    const radiance_cascades_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/radiance_cascades.slang"),
        "radiance_cascades.spv",
    );
    const radiance_cascades_shader_module = b.createModule(.{
        .root_source_file = radiance_cascades_shader_file,
    });

    const point_lights_shader_file = compileSlangShader(
        b,
        optimize,
        b.path("assets/shaders/point_lights.slang"),
        "point_lights.spv",
    );
    const point_lights_shader_module = b.createModule(.{
        .root_source_file = point_lights_shader_file,
    });

    // ================================== MODULES ==================================/
    // Bake in the build runner so edits to an example can reuse the prepared atlas.
    const atlas = comptime @import("src/bake_monogram.zig").bake(@embedFile("assets/fonts/monogram-bitmap.png"));
    const atlas_file = b.addWriteFiles().add("monogram.bgra", &atlas);
    const font_assets = [_]std.Build.Module.Import{
        .{
            .name = "monogram_pixels",
            .module = b.createModule(.{ .root_source_file = atlas_file }),
        },
    };
    const fracture_imports = font_assets ++ [_]std.Build.Module.Import{
        .{
            .name = "vulkan",
            .module = vulkan,
        },
        .{
            .name = "quad_shader",
            .module = quad_shader_module,
        },
        .{
            .name = "mesh_shader",
            .module = mesh_shader_module,
        },
        .{
            .name = "tonemap_shader",
            .module = tonemap_shader_module,
        },
        .{
            .name = "bloom_shader",
            .module = bloom_shader_module,
        },
        .{
            .name = "shadow_shader",
            .module = shadow_shader_module,
        },
        .{
            .name = "brdf_lut_shader",
            .module = brdf_lut_shader_module,
        },
        .{
            .name = "hiz_shader",
            .module = hiz_shader_module,
        },
        .{
            .name = "radiance_cascades_shader",
            .module = radiance_cascades_shader_module,
        },
        .{
            .name = "point_lights_shader",
            .module = point_lights_shader_module,
        },
    };

    const fracture = b.addModule("fracture", .{
        .root_source_file = b.path("src/fracture.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &fracture_imports,
    });
    try addAudioDependencies(b, fracture);
    try addPlatformDependencies(b, fracture);

    // ==================================== CHECK STEP ==================================/

    const check = b.step(
        "check",
        "Check the testbed and tests without running them",
    );

    // ==================================== TESTBED ==================================/

    const examples = [_][]const u8{
        "entrypoint",
        "triangle",
        "font",
        "gpu",
        "gpu_3d",
        "point_lights",
    };
    for (examples) |example| {
        var buffer: [1024]u8 = undefined;
        var writer = std.Io.Writer.fixed(&buffer);
        try writer.print("testbed/{s}.zig", .{example});
        const entrypoint = b.createModule(.{
            .root_source_file = b.path(writer.buffered()),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "fracture", .module = fracture },
            },
        });

        const exe = b.addExecutable(.{
            .name = example,
            .root_module = entrypoint,
        });

        if (optimize == .fast and target.result.os.tag == .windows) {
            // NOTE(adi): Disables debug console on windows
            exe.subsystem = .windows;
        }

        const install_example = b.addInstallArtifact(exe, .{});
        b.getInstallStep().dependOn(&install_example.step);

        const run_step = b.step(example, "Run Example");

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.setCwd(b.path("."));
        run_step.dependOn(&run_cmd.step);

        // Keep an installed executable available alongside the development run.
        run_cmd.step.dependOn(&install_example.step);

        run_cmd.addPassthruArgs();

        _ = writer.consumeAll();
        try writer.print("check_{s}", .{example});

        const exe_check = b.addExecutable(.{
            .name = writer.buffered(),
            .root_module = entrypoint,
        });
        exe_check.subsystem = exe.subsystem;
        check.dependOn(&exe_check.step);
    }

    // ==================================== TESTS ==================================/
    const test_step = b.step(
        "test",
        "Run engine tests; check Windows audio tests",
    );
    const native_target = target.result.os.tag == b.graph.host.result.os.tag and
        target.result.cpu.arch == b.graph.host.result.cpu.arch;
    const host_sound = b.createModule(.{
        .root_source_file = b.path("src/sound.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    try addAudioDependencies(b, host_sound);
    const sound_tests = b.addTest(.{ .name = "sound-tests", .root_module = host_sound });
    check.dependOn(&sound_tests.step);
    test_step.dependOn(&b.addRunArtifact(sound_tests).step);
    for ([_][]const u8{
        "src/collision.zig",
        "src/height_map.zig",
        "src/math.zig",
        "src/camera.zig",
        "src/animation.zig",
        "src/renderer.zig",
        "src/software_renderer.zig",
        "src/wav.zig",
        "src/stdx/png.zig",
        "src/stdx/glb.zig",
        "src/stdx/tracer.zig",
        "src/profiling.zig",
    }) |path| {
        const test_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &font_assets,
        });
        if (std.mem.eql(u8, path, "src/software_renderer.zig")) {
            try addPlatformDependencies(b, test_module);
            const options = b.addOptions();
            options.addOption(bool, "window_smoke", false);
            test_module.addOptions("test_options", options);
        }
        const host_tests = b.addTest(.{ .root_module = test_module });
        check.dependOn(&host_tests.step);
        test_step.dependOn(&b.addRunArtifact(host_tests).step);
    }

    const vulkan_renderer_test_module = b.createModule(.{
        .root_source_file = b.path("src/vulkan_renderer.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &fracture_imports,
    });
    try addPlatformDependencies(b, vulkan_renderer_test_module);
    const vulkan_test_options = b.addOptions();
    vulkan_test_options.addOption(bool, "window_smoke", false);
    vulkan_renderer_test_module.addOptions("test_options", vulkan_test_options);
    const vulkan_renderer_tests = b.addTest(.{
        .name = "vulkan-renderer-tests",
        .root_module = vulkan_renderer_test_module,
    });
    check.dependOn(&vulkan_renderer_tests.step);
    test_step.dependOn(&b.addRunArtifact(vulkan_renderer_tests).step);

    const window_smoke = b.option(bool, "macos-window-smoke", "Run native macOS window tests (requires a desktop)") orelse false;
    const platform_module = b.createModule(.{
        .root_source_file = b.path("src/platform.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &font_assets,
    });
    try addPlatformDependencies(b, platform_module);
    const platform_options = b.addOptions();
    platform_options.addOption(bool, "window_smoke", window_smoke);
    platform_module.addOptions("test_options", platform_options);
    const platform_tests = b.addTest(.{ .name = "platform-tests", .root_module = platform_module });
    check.dependOn(&platform_tests.step);
    test_step.dependOn(&platform_tests.step);
    if (native_target) {
        test_step.dependOn(&b.addRunArtifact(platform_tests).step);
    }

    if (b.graph.host.result.os.tag != .windows or b.graph.host.result.cpu.arch != .x86_64) {
        const windows_query = try std.Target.Query.parse(.{ .arch_os_abi = "x86_64-windows" });
        const windows_target = b.resolveTargetQuery(windows_query);
        const windows_sound = b.createModule(.{
            .root_source_file = b.path("src/sound.zig"),
            .target = windows_target,
            .optimize = optimize,
        });
        const audio_tests = b.addTest(.{
            .name = "audio-tests",
            .root_module = windows_sound,
        });
        check.dependOn(&audio_tests.step);
        test_step.dependOn(&audio_tests.step);
    }
}

fn addPlatformDependencies(b: *std.Build, module: *std.Build.Module) !void {
    const target = module.resolved_target.?;
    if (target.result.os.tag != .macos) return;
    const sdk_path = std.zig.system.darwin.getSdk(
        b.allocator,
        b.graph.io,
        &target.result,
    ) orelse return error.MacOSSDKNotFound;
    module.addSystemFrameworkPath(b.graph.cwdRelativePath(b.pathJoin(&.{
        sdk_path,
        "System/Library/Frameworks",
    })));
    module.addLibraryPath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk_path, "usr/lib" })));
    module.linkSystemLibrary("objc", .{});
    module.linkFramework("Foundation", .{});
    module.linkFramework("AppKit", .{});
    module.linkFramework("CoreGraphics", .{});
    module.linkFramework("CoreFoundation", .{});
    module.linkFramework("QuartzCore", .{});
}

fn addAudioDependencies(b: *std.Build, module: *std.Build.Module) !void {
    const target = module.resolved_target.?;
    if (target.result.os.tag != .macos) return;
    const sdk_path = std.zig.system.darwin.getSdk(
        b.allocator,
        b.graph.io,
        &target.result,
    ) orelse return error.MacOSSDKNotFound;
    module.addSystemFrameworkPath(b.graph.cwdRelativePath(b.pathJoin(&.{
        sdk_path,
        "System/Library/Frameworks",
    })));
    module.linkFramework("AudioToolbox", .{});
}

fn compileSlangShader(
    b: *std.Build,
    optimize: std.lang.Optimize,
    source: std.Build.LazyPath,
    output_name: []const u8,
) std.Build.LazyPath {
    std.debug.assert(output_name.len > 0);
    std.debug.assert(std.mem.endsWith(u8, output_name, ".spv"));

    // Preserve entry-point names so vertex and fragment stages share one SPIR-V module,
    // match Vulkan 1.4 scalar block layout to Zig `extern struct` alignment, and silence Slang's
    // informational `E41012` capability-upgrade notice on bindless `Texture2D[]` arrays.
    const command = b.addSystemCommand(&.{
        "slangc",
        "-target",
        "spirv",
        "-profile",
        "spirv_1_6",
        "-emit-spirv-directly",
        "-fvk-use-entrypoint-name",
        "-fvk-use-scalar-layout",
        "-Wno-41012",
    });
    switch (optimize) {
        .debug => command.addArgs(&.{ "-O0", "-g" }),
        .safe, .fast, .small => command.addArg("-O3"),
    }
    command.addFileArg(source);
    command.addArg("-o");
    return command.addOutputFileArg(output_name);
}
