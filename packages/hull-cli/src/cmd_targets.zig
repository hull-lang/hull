//! Extended build targets for `hull build --target=native|wasm|arm64|x64|sim|rust`.
//! Keeps `cmd_build.zig` focused on the core web/gpu pipeline while exposing
//! every pure Layer 1 emitter through one unified CLI.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_native = @import("hull_emit_native");
const emit_wasm = @import("hull_emit_wasm");
const emit_arm64 = @import("hull_emit_arm64");
const emit_x64 = @import("hull_emit_x64");
const emit_sim = @import("hull_emit_sim");
const emit_rust = @import("hull_emit_rust");
const module_loader = @import("module_loader.zig");

pub const ExtraTarget = enum { native, wasm, arm64, x64, sim, rust };

fn writeOutFile(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir, name });
    defer gpa.free(full_path);
    try sys.writeFile(io, full_path, bytes);
}

/// Writes `compute.wgsl`, or deletes the file of an earlier build when no `@compute fn` remains.
fn writeComputeWgsl(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, compute_wgsl: ?[]const u8) !void {
    return writeOptionalWgsl(io, gpa, out_dir, "compute.wgsl", compute_wgsl);
}

/// Writes `render.wgsl`, or deletes the file of an earlier build when no `@vertex`/`@fragment fn` remains.
fn writeRenderWgsl(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, render_wgsl: ?[]const u8) !void {
    return writeOptionalWgsl(io, gpa, out_dir, "render.wgsl", render_wgsl);
}

fn writeOptionalWgsl(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, name: []const u8, wgsl: ?[]const u8) !void {
    if (wgsl) |bytes| return writeOutFile(io, gpa, out_dir, name, bytes);
    const dir = try Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);
    dir.deleteFile(io, name) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

fn printCompileDiag(stdout: anytype, code: []const u8, path: []const u8, linked: *const module_loader.LinkedSource, diag: emit_wasm.CompileDiag) !void {
    const loc = linked.mapLine(path, diag.line);
    try stdout.print(
        "error[{s}] {s}:{d}:{d}: {s} (near '{s}' in '{s}')\n  tip: {s}\n",
        .{ code, loc.file, loc.line, diag.col, diag.message, diag.token_text, diag.func_name, diag.hint },
    );
}

pub fn runExtraTarget(
    io: Io,
    gpa: std.mem.Allocator,
    target: ExtraTarget,
    path: []const u8,
    out_dir: []const u8,
    linked: *const module_loader.LinkedSource,
    unit: *const syntax.ParsedUnit,
    t0: Io.Timestamp,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    const src = linked.source;
    try sys.ensureDir(io, out_dir);

    switch (target) {
        .native => {
            const tok = if (tracer) |tr| tr.begin("emit_native", "be") else undefined;
            var nbundle = try emit_native.emitNativeBundle(gpa, src, unit);
            defer nbundle.deinit(gpa);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "shaders.metal", nbundle.metal_src);
            try writeOutFile(io, gpa, out_dir, "native_app.m", nbundle.host_objc);
            try writeOutFile(io, gpa, out_dir, "native-manifest.json", nbundle.manifest_json);
            const elapsed_us = sys.elapsedUs(io, t0);
            try stdout.print(
                "built {s} -> {s}/ [native] (shaders.metal={d}B, native_app.m={d}B, manifest={d}B, {d} us)\n",
                .{ path, out_dir, nbundle.metal_src.len, nbundle.host_objc.len, nbundle.manifest_json.len, elapsed_us },
            );
            return 0;
        },
        .wasm => {
            const tok = if (tracer) |tr| tr.begin("emit_wasm", "be") else undefined;
            const wasm_bytes = try emit_wasm.emitSoaWasmModule(gpa);
            defer gpa.free(wasm_bytes);
            const bridge_js = try emit_wasm.emitWasmBridgeJs(gpa, wasm_bytes);
            defer gpa.free(bridge_js);

            var ir = try ir_mod.lower(gpa, src, unit);
            defer ir.deinit(gpa);
            const has_prog = emit_wasm.hasProgramFunctions(src, unit);
            var prog_wasm_len: usize = 0;
            var prog_js_len: usize = 0;
            var prog_dts_len: usize = 0;
            var prog_funcs: u32 = 0;
            var wgsl_structs_len: usize = 0;
            var compute_wgsl_len: usize = 0;
            var render_wgsl_len: usize = 0;
            if (has_prog) {
                var diag: emit_wasm.CompileDiag = .{};
                var prog = emit_wasm.compileProgramWasmWithDiag(gpa, src, unit, &ir, &diag) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        try printCompileDiag(stdout, if (err == error.GpuOnlyTable) "E_GPU_ONLY_TABLE" else "E_WASM_COMPILE", path, linked, diag);
                        return 1;
                    },
                };
                defer prog.deinit(gpa);
                prog_wasm_len = prog.wasm_bytes.len;
                prog_js_len = prog.bridge_js.len;
                prog_dts_len = prog.dts.len;
                prog_funcs = prog.func_count;
                try writeOutFile(io, gpa, out_dir, "program.wasm", prog.wasm_bytes);
                try writeOutFile(io, gpa, out_dir, "program.js", prog.bridge_js);
                try writeOutFile(io, gpa, out_dir, "program.d.ts", prog.dts);
                if (prog.wgsl_structs.len > 0) {
                    wgsl_structs_len = prog.wgsl_structs.len;
                    try writeOutFile(io, gpa, out_dir, "structs.wgsl", prog.wgsl_structs);
                }
                if (prog.compute_wgsl) |cw| compute_wgsl_len = cw.len;
                try writeComputeWgsl(io, gpa, out_dir, prog.compute_wgsl);
                if (prog.render_wgsl) |rw| render_wgsl_len = rw.len;
                try writeRenderWgsl(io, gpa, out_dir, prog.render_wgsl);
            } else if (ir.tables.items.len > 0) {
                var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, src, unit, &ir, &.{});
                defer layout.deinit(gpa);
                const structs_wgsl = try emit_wasm.emitWgslStructs(gpa, &layout);
                defer gpa.free(structs_wgsl);
                wgsl_structs_len = structs_wgsl.len;
                try writeOutFile(io, gpa, out_dir, "structs.wgsl", structs_wgsl);
            }
            if (!has_prog) {
                try writeComputeWgsl(io, gpa, out_dir, null);
                try writeRenderWgsl(io, gpa, out_dir, null);
            }
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "soa_simd.wasm", wasm_bytes);
            try writeOutFile(io, gpa, out_dir, "soa_simd.js", bridge_js);
            const elapsed_us = sys.elapsedUs(io, t0);
            if (has_prog and compute_wgsl_len > 0 and render_wgsl_len > 0) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, program.wasm={d}B, program.js={d}B, program.d.ts={d}B, structs.wgsl={d}B, compute.wgsl={d}B, render.wgsl={d}B, funcs={d}, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, prog_wasm_len, prog_js_len, prog_dts_len, wgsl_structs_len, compute_wgsl_len, render_wgsl_len, prog_funcs, elapsed_us },
                );
            } else if (has_prog and render_wgsl_len > 0) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, program.wasm={d}B, program.js={d}B, program.d.ts={d}B, structs.wgsl={d}B, render.wgsl={d}B, funcs={d}, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, prog_wasm_len, prog_js_len, prog_dts_len, wgsl_structs_len, render_wgsl_len, prog_funcs, elapsed_us },
                );
            } else if (has_prog and compute_wgsl_len > 0) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, program.wasm={d}B, program.js={d}B, program.d.ts={d}B, structs.wgsl={d}B, compute.wgsl={d}B, funcs={d}, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, prog_wasm_len, prog_js_len, prog_dts_len, wgsl_structs_len, compute_wgsl_len, prog_funcs, elapsed_us },
                );
            } else if (has_prog and wgsl_structs_len > 0) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, program.wasm={d}B, program.js={d}B, program.d.ts={d}B, structs.wgsl={d}B, funcs={d}, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, prog_wasm_len, prog_js_len, prog_dts_len, wgsl_structs_len, prog_funcs, elapsed_us },
                );
            } else if (has_prog) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, program.wasm={d}B, program.js={d}B, program.d.ts={d}B, funcs={d}, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, prog_wasm_len, prog_js_len, prog_dts_len, prog_funcs, elapsed_us },
                );
            } else if (wgsl_structs_len > 0) {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, structs.wgsl={d}B, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, wgsl_structs_len, elapsed_us },
                );
            } else {
                try stdout.print(
                    "built {s} -> {s}/ [wasm] (soa_simd.wasm={d}B, soa_simd.js={d}B, {d} us)\n",
                    .{ path, out_dir, wasm_bytes.len, bridge_js.len, elapsed_us },
                );
            }
            return 0;
        },
        .arm64 => {
            const tok = if (tracer) |tr| tr.begin("emit_arm64", "be") else undefined;
            var ir = try ir_mod.lower(gpa, src, unit);
            defer ir.deinit(gpa);
            const macho_bytes = try emit_arm64.emitArm64MachO(gpa, &ir);
            defer gpa.free(macho_bytes);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "hull_native", macho_bytes);
            const elapsed_us = sys.elapsedUs(io, t0);
            try stdout.print(
                "built {s} -> {s}/ [arm64] (hull_native={d}B Mach-O, machines={d}, {d} us)\n",
                .{ path, out_dir, macho_bytes.len, ir.machines.items.len, elapsed_us },
            );
            return 0;
        },
        .x64 => {
            const tok = if (tracer) |tr| tr.begin("emit_x64", "be") else undefined;
            var ir = try ir_mod.lower(gpa, src, unit);
            defer ir.deinit(gpa);
            const elf_bytes = try emit_x64.emitX64Elf64(gpa, &ir);
            defer gpa.free(elf_bytes);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "hull_linux_x64", elf_bytes);
            const elapsed_us = sys.elapsedUs(io, t0);
            try stdout.print(
                "built {s} -> {s}/ [x64] (hull_linux_x64={d}B ELF64, machines={d}, {d} us)\n",
                .{ path, out_dir, elf_bytes.len, ir.machines.items.len, elapsed_us },
            );
            return 0;
        },
        .sim => {
            const tok = if (tracer) |tr| tr.begin("emit_sim", "be") else undefined;
            var ir = try ir_mod.lower(gpa, src, unit);
            defer ir.deinit(gpa);
            var sbundle = try emit_sim.emitSimModule(gpa, &ir, .{});
            defer sbundle.deinit(gpa);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "sim.mjs", sbundle.js);
            const elapsed_us = sys.elapsedUs(io, t0);
            try stdout.print(
                "built {s} -> {s}/ [sim] (sim.mjs={d}B, slot={d}B, tables={d}, machines={d}, {d} us)\n",
                .{ path, out_dir, sbundle.js.len, sbundle.primary_slot_bytes, sbundle.table_count, sbundle.machine_count, elapsed_us },
            );
            return 0;
        },
        .rust => {
            const tok = if (tracer) |tr| tr.begin("emit_rust", "be") else undefined;
            var ir = try ir_mod.lower(gpa, src, unit);
            defer ir.deinit(gpa);
            var diag: emit_wasm.CompileDiag = .{};
            var rbundle = emit_rust.emitRustBundle(gpa, src, unit, &ir, &diag) catch |err| switch (err) {
                error.UnsupportedSyntax => {
                    try stdout.print(
                        "error[E_RUST_UNSUPPORTED_SYNTAX] {s}: unsupported syntax in `@shared fn` for `--target=rust`\n",
                        .{path},
                    );
                    return 1;
                },
                else => {
                    if (diag.message.len == 0) return err;
                    try printCompileDiag(stdout, "E_RUST_UNSUPPORTED_SYNTAX", path, linked, diag);
                    return 1;
                },
            };
            defer rbundle.deinit(gpa);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "hull_layout.rs", rbundle.layout_rs);
            try writeOutFile(io, gpa, out_dir, "structs.wgsl", rbundle.structs_wgsl);
            try writeComputeWgsl(io, gpa, out_dir, rbundle.compute_wgsl);
            const elapsed_us = sys.elapsedUs(io, t0);
            if (rbundle.compute_wgsl) |cw| {
                try stdout.print(
                    "built {s} -> {s}/ [rust] (hull_layout.rs={d}B, structs.wgsl={d}B, compute.wgsl={d}B, tables={d}, shared_fns={d}, {d} us)\n",
                    .{ path, out_dir, rbundle.layout_rs.len, rbundle.structs_wgsl.len, cw.len, rbundle.table_count, rbundle.shared_fn_count, elapsed_us },
                );
            } else {
                try stdout.print(
                    "built {s} -> {s}/ [rust] (hull_layout.rs={d}B, structs.wgsl={d}B, tables={d}, shared_fns={d}, {d} us)\n",
                    .{ path, out_dir, rbundle.layout_rs.len, rbundle.structs_wgsl.len, rbundle.table_count, rbundle.shared_fn_count, elapsed_us },
                );
            }
            return 0;
        },
    }
}

test "build --target=wasm writes wgsl_check-clean render.wgsl and deletes stale render.wgsl when absent" {
    const emit_gpu = @import("hull_emit_gpu");
    const cmd_build = @import("cmd_build.zig");
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-render-wgsl-cli";
    const out_dir = dir ++ "/dist";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\uniform hull FrameU[1] {
        \\  view_proj: Mat4
        \\  cam_pos: Vec3
        \\  time: f32
        \\}
        \\hull Transforms[32] {
        \\  model: [32]Mat4
        \\  color: [32]Vec4
        \\}
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec3
        \\  @location(1) color: Vec4
        \\}
        \\@vertex fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32, u: FrameU, t: Transforms) -> VsOut {
        \\  let lp = Vec4(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.0, 1.0)
        \\  let wp = t.model[ii] * lp
        \\  return VsOut(u.view_proj * wp, wp.xyz, t.color[ii])
        \\}
        \\@fragment fn fs_main(fin: VsOut, @builtin(front_facing) front: bool, u: FrameU) -> Vec4 {
        \\  let fw = fwidth(fin.wp.x) + abs(dpdx(fin.wp.y)) + abs(dpdy(fin.wp.z))
        \\  let bits = bitcast_u32(fw + u.time)
        \\  let back = bitcast_f32(bits)
        \\  if fin.color.a < 0.01 {
        \\    discard
        \\  }
        \\  let k = if front { 1.0 } else { 0.5 }
        \\  return Vec4(fin.color.rgb * k + Vec3(back * 0.0), fin.color.a)
        \\}
    ;
    const fpath = dir ++ "/scene.hull";
    try sys.writeFile(io, fpath, src);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "render.wgsl=") != null);

    const rw = try sys.readFileAlloc(io, gpa, out_dir ++ "/render.wgsl");
    defer gpa.free(rw);
    var rep = try emit_gpu.wgsl_check.check(gpa, rw);
    defer rep.deinit(gpa);
    for (rep.diagnostics.items) |d| std.debug.print("wgsl_check diag: {s}: {s}\n", .{ @tagName(d.code), d.message });
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep.vertex_eps);
    try std.testing.expectEqual(@as(u32, 1), rep.fragment_eps);
    try std.testing.expectEqual(@as(u32, 2), rep.bindings);

    // Rebuilding without @vertex/@fragment deletes stale render.wgsl cleanly.
    try sys.writeFile(io, fpath, "hull C[4] { x: [4]f32 }\npub action bump() { C.x[0] += 1.0 }\n");
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw2.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/render.wgsl"));
}
