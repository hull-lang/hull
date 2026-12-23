//! Root workspace build script enforcing Hull's strict acyclic package DAG.
//! Pure compiler packages (`hull-syntax`, `hull-ir`, `hull-fmt`, `hull-verify`,
//! `hull-sim`, `hull-emit-web`, etc.) CANNOT import `hull-sys` — enforced at compile time by Zig.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // --- Layer 0: OS & Observability Boundaries ---
    const mod_sys = b.createModule(.{
        .root_source_file = b.path("packages/hull-sys/src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const mod_trace = b.createModule(.{
        .root_source_file = b.path("packages/hull-trace/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_sys", .module = mod_sys },
        },
    });

    const mod_cas = b.createModule(.{
        .root_source_file = b.path("packages/hull-cas/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_sys", .module = mod_sys },
        },
    });

    // --- Layer 1: Pure Compiler Packages (ZERO OS I/O imports allowed!) ---
    const mod_syntax = b.createModule(.{
        .root_source_file = b.path("packages/hull-syntax/src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const mod_ir = b.createModule(.{
        .root_source_file = b.path("packages/hull-ir/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
        },
    });

    const mod_fmt = b.createModule(.{
        .root_source_file = b.path("packages/hull-fmt/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
        },
    });

    const mod_verify = b.createModule(.{
        .root_source_file = b.path("packages/hull-verify/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_sim = b.createModule(.{
        .root_source_file = b.path("packages/hull-sim/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_wasm_vm = b.createModule(.{
        .root_source_file = b.path("packages/hull-wasm-vm/src/root.zig"),
        .target = target,
        .optimize = optimize,
        // Instruction handlers tail-call each other and need no frame of their own.
        .omit_frame_pointer = true,
    });

    const mod_wasm_shake = b.createModule(.{
        .root_source_file = b.path("packages/hull-wasm-shake/src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const mod_emit_wasm = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-wasm/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            // Tests only: they execute the emitted modules.
            .{ .name = "hull_wasm_vm", .module = mod_wasm_vm },
        },
    });

    const mod_emit_web = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-web/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_emit_wasm", .module = mod_emit_wasm },
        },
    });

    const mod_emit_gpu = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-gpu/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_emit_native = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-native/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_emit_arm64 = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-arm64/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_emit_x64 = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-x64/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_emit_sim = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-sim/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_emit_wasm", .module = mod_emit_wasm },
        },
    });

    const mod_emit_rust = b.createModule(.{
        .root_source_file = b.path("packages/hull-emit-rust/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_emit_wasm", .module = mod_emit_wasm },
            .{ .name = "hull_emit_gpu", .module = mod_emit_gpu },
            // Tests only: formats multi-line calls before compiling to Rust/WGSL.
            .{ .name = "hull_fmt", .module = mod_fmt },
        },
    });

    const mod_lock = b.createModule(.{
        .root_source_file = b.path("packages/hull-lock/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
        },
    });

    const mod_prover = b.createModule(.{
        .root_source_file = b.path("packages/hull-prover/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
        },
    });

    const mod_vqa = b.createModule(.{
        .root_source_file = b.path("packages/hull-vqa/src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // --- Layer 2: Editor / Server / CLI Shells ---
    const mod_dev = b.createModule(.{
        .root_source_file = b.path("packages/hull-dev/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_sys", .module = mod_sys },
            .{ .name = "hull_trace", .module = mod_trace },
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_verify", .module = mod_verify },
            .{ .name = "hull_emit_web", .module = mod_emit_web },
        },
    });
    const mod_lsp = b.createModule(.{
        .root_source_file = b.path("packages/hull-lsp/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_fmt", .module = mod_fmt },
            .{ .name = "hull_verify", .module = mod_verify },
        },
    });

    const mod_headless = b.createModule(.{
        .root_source_file = b.path("packages/hull-headless/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hull_sys", .module = mod_sys },
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_verify", .module = mod_verify },
        },
    });

    const mod_guide_docs = b.createModule(.{
        .root_source_file = b.path("docs/guide/index.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("packages/hull-cli/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = optimize != .Debug,
        .imports = &.{
            .{ .name = "hull_sys", .module = mod_sys },
            .{ .name = "hull_trace", .module = mod_trace },
            .{ .name = "hull_cas", .module = mod_cas },
            .{ .name = "hull_syntax", .module = mod_syntax },
            .{ .name = "hull_ir", .module = mod_ir },
            .{ .name = "hull_fmt", .module = mod_fmt },
            .{ .name = "hull_verify", .module = mod_verify },
            .{ .name = "hull_prover", .module = mod_prover },
            .{ .name = "hull_sim", .module = mod_sim },
            .{ .name = "hull_emit_web", .module = mod_emit_web },
            .{ .name = "hull_emit_gpu", .module = mod_emit_gpu },
            .{ .name = "hull_emit_native", .module = mod_emit_native },
            .{ .name = "hull_emit_wasm", .module = mod_emit_wasm },
            .{ .name = "hull_emit_arm64", .module = mod_emit_arm64 },
            .{ .name = "hull_emit_x64", .module = mod_emit_x64 },
            .{ .name = "hull_emit_sim", .module = mod_emit_sim },
            .{ .name = "hull_emit_rust", .module = mod_emit_rust },
            .{ .name = "hull_lock", .module = mod_lock },
            .{ .name = "hull_dev", .module = mod_dev },
            .{ .name = "hull_lsp", .module = mod_lsp },
            .{ .name = "hull_headless", .module = mod_headless },
            .{ .name = "hull_vqa", .module = mod_vqa },
            .{ .name = "hull_wasm_vm", .module = mod_wasm_vm },
            .{ .name = "hull_wasm_shake", .module = mod_wasm_shake },
            .{ .name = "hull_guide_docs", .module = mod_guide_docs },
        },
    });

    const exe = b.addExecutable(.{
        .name = "hull",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    b.step("run", "Run the `hull` CLI").dependOn(&run_cmd.step);

    // --- Per-Package & Workspace Test Steps ---
    const test_step = b.step("test", "Run all package unit & fuzz tests");

    const pkg_tests = [_]struct { name: []const u8, mod: *std.Build.Module }{
        .{ .name = "test-trace", .mod = mod_trace },
        .{ .name = "test-cas", .mod = mod_cas },
        .{ .name = "test-syntax", .mod = mod_syntax },
        .{ .name = "test-ir", .mod = mod_ir },
        .{ .name = "test-fmt", .mod = mod_fmt },
        .{ .name = "test-verify", .mod = mod_verify },
        .{ .name = "test-sim", .mod = mod_sim },
        .{ .name = "test-emit-web", .mod = mod_emit_web },
        .{ .name = "test-emit-gpu", .mod = mod_emit_gpu },
        .{ .name = "test-emit-native", .mod = mod_emit_native },
        .{ .name = "test-emit-wasm", .mod = mod_emit_wasm },
        .{ .name = "test-emit-arm64", .mod = mod_emit_arm64 },
        .{ .name = "test-emit-x64", .mod = mod_emit_x64 },
        .{ .name = "test-emit-sim", .mod = mod_emit_sim },
        .{ .name = "test-emit-rust", .mod = mod_emit_rust },
        .{ .name = "test-lock", .mod = mod_lock },
        .{ .name = "test-prover", .mod = mod_prover },
        .{ .name = "test-vqa", .mod = mod_vqa },
        .{ .name = "test-wasm-vm", .mod = mod_wasm_vm },
        .{ .name = "test-wasm-shake", .mod = mod_wasm_shake },
        .{ .name = "test-dev", .mod = mod_dev },
        .{ .name = "test-lsp", .mod = mod_lsp },
        .{ .name = "test-headless", .mod = mod_headless },
        .{ .name = "test-cli", .mod = exe_mod },
    };

    for (pkg_tests) |pt| {
        const t = b.addTest(.{ .root_module = pt.mod });
        const run_t = b.addRunArtifact(t);
        b.step(pt.name, pt.name).dependOn(&run_t.step);
        test_step.dependOn(&run_t.step);
    }
}
