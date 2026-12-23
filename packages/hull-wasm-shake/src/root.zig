//! Pure Layer 1 `hull-wasm-shake` package.
//! Spec-compliant WebAssembly 2.0 + SIMD128 binary tree-shaker and `.d.ts` generator.
//! ZERO third-party dependencies, ZERO `hull_sys`.

const std = @import("std");

pub const wasm_read = @import("wasm_read.zig");
pub const wasm_instr = @import("wasm_instr.zig");
pub const wasm_parse = @import("wasm_parse.zig");
pub const reachability = @import("reachability.zig");
pub const rewrite = @import("rewrite.zig");
pub const dts_emit = @import("dts_emit.zig");

pub const ShakeError = wasm_read.ShakeError;
pub const ShakeOptions = reachability.ShakeOptions;
pub const TracedSlot = reachability.TracedSlot;

pub const ShakeStats = struct {
    input_bytes: usize,
    output_bytes: usize,
    funcs_before: u32,
    funcs_after: u32,
    types_before: u32,
    types_after: u32,
    globals_before: u32,
    globals_after: u32,
    stubs_emitted: u32,
};

pub const ShakeResult = struct {
    wasm_bytes: []u8,
    dts: []u8,
    stats: ShakeStats,

    pub fn deinit(self: *ShakeResult, gpa: std.mem.Allocator) void {
        gpa.free(self.wasm_bytes);
        gpa.free(self.dts);
    }
};

/// Tree-shakes any spec-valid Wasm 2.0 + SIMD128 binary from `opts.keep_exports` roots,
/// remapping surviving types, defined functions, and defined globals cleanly and emitting
/// matching strict TypeScript declarations (`.d.ts`).
pub fn shakeWasm(
    gpa: std.mem.Allocator,
    wasm_bytes: []const u8,
    opts: ShakeOptions,
) ShakeError!ShakeResult {
    var parsed = try wasm_parse.parseModule(gpa, wasm_bytes);
    defer parsed.deinit(gpa);

    var plan = try reachability.computeReachability(gpa, &parsed, opts);
    defer plan.deinit(gpa);

    const out_wasm = try rewrite.rewriteModule(gpa, &parsed, &plan, opts);
    errdefer gpa.free(out_wasm);

    var shaken_parsed = try wasm_parse.parseModule(gpa, out_wasm);
    defer shaken_parsed.deinit(gpa);

    const dts = try dts_emit.emitDts(gpa, &shaken_parsed);
    errdefer gpa.free(dts);

    return .{
        .wasm_bytes = out_wasm,
        .dts = dts,
        .stats = .{
            .input_bytes = wasm_bytes.len,
            .output_bytes = out_wasm.len,
            .funcs_before = @intCast(parsed.func_type_indices.len),
            .funcs_after = plan.new_defined_func_count,
            .types_before = @intCast(parsed.types.len),
            .types_after = plan.new_type_count,
            .globals_before = @intCast(parsed.globals.len),
            .globals_after = plan.new_defined_global_count,
            .stubs_emitted = @intCast(plan.stubs.len),
        },
    };
}

/// Emits strict TypeScript declarations directly from any Wasm 2.0 binary.
pub fn emitDtsFromWasm(gpa: std.mem.Allocator, wasm_bytes: []const u8) ShakeError![]u8 {
    var parsed = try wasm_parse.parseModule(gpa, wasm_bytes);
    defer parsed.deinit(gpa);
    return dts_emit.emitDts(gpa, &parsed);
}

/// Returns the first kept function export name that can reach `call_indirect` without
/// being covered by `traced_export_names` (or null when all indirect-capable kept exports are traced).
pub fn findUntracedIndirectExport(
    gpa: std.mem.Allocator,
    wasm_bytes: []const u8,
    keep_exports: []const []const u8,
    traced_export_names: []const []const u8,
) ShakeError!?[]const u8 {
    var parsed = try wasm_parse.parseModule(gpa, wasm_bytes);
    defer parsed.deinit(gpa);
    return reachability.findUntracedIndirectExport(gpa, &parsed, keep_exports, traced_export_names);
}

test {
    _ = @import("tests_shake.zig");
    _ = @import("tests_shake_edge.zig");
}
