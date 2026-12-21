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

pub const ExtraTarget = enum { native, wasm, arm64, x64, sim, rust };

fn writeOutFile(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir, name });
    defer gpa.free(full_path);
    try sys.writeFile(io, full_path, bytes);
}

pub fn runExtraTarget(
    io: Io,
    gpa: std.mem.Allocator,
    target: ExtraTarget,
    path: []const u8,
    out_dir: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    t0: Io.Timestamp,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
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
            if (has_prog) {
                var prog = try emit_wasm.compileProgramWasm(gpa, src, unit, &ir);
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
            } else if (ir.tables.items.len > 0) {
                var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, src, unit, &ir, &.{});
                defer layout.deinit(gpa);
                const structs_wgsl = try emit_wasm.emitWgslStructs(gpa, &layout);
                defer gpa.free(structs_wgsl);
                wgsl_structs_len = structs_wgsl.len;
                try writeOutFile(io, gpa, out_dir, "structs.wgsl", structs_wgsl);
            }
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "soa_simd.wasm", wasm_bytes);
            try writeOutFile(io, gpa, out_dir, "soa_simd.js", bridge_js);
            const elapsed_us = sys.elapsedUs(io, t0);
            if (has_prog and wgsl_structs_len > 0) {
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
            var rbundle = emit_rust.emitRustBundle(gpa, src, unit, &ir) catch |err| switch (err) {
                error.UnsupportedSyntax => {
                    try stdout.print(
                        "error[E_RUST_UNSUPPORTED_SYNTAX] {s}: unsupported syntax in `@shared fn` for `--target=rust`\n",
                        .{path},
                    );
                    return 1;
                },
                else => return err,
            };
            defer rbundle.deinit(gpa);
            if (tracer) |tr| try tr.end(gpa, tok);

            try writeOutFile(io, gpa, out_dir, "hull_layout.rs", rbundle.layout_rs);
            try writeOutFile(io, gpa, out_dir, "structs.wgsl", rbundle.structs_wgsl);
            const elapsed_us = sys.elapsedUs(io, t0);
            try stdout.print(
                "built {s} -> {s}/ [rust] (hull_layout.rs={d}B, structs.wgsl={d}B, tables={d}, shared_fns={d}, {d} us)\n",
                .{ path, out_dir, rbundle.layout_rs.len, rbundle.structs_wgsl.len, rbundle.table_count, rbundle.shared_fn_count, elapsed_us },
            );
            return 0;
        },
    }
}
