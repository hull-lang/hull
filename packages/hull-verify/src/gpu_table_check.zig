//! Pass 20: `gpu hull` tables have no CPU memory.
//! - `E_GPU_ONLY_TABLE`: CPU code (`action`, `fn`, `view`, `test`, `fuzz`, `bench`, ...) names such a
//!   table or calls a kernel that names one, or the table declares a CPU-maintained `index`/`derived`.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, `layout.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const layout = @import("layout.zig");

const lexer = syntax.lexer;

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const layout.SlabLayout,
    sink: layout.DiagSink,
) !void {
    const has_gpu_tables = ir.gpu_only.hasTables(slabs);
    const has_gpu_compute = ir.gpu_only.hasGpuOnlyComputeKernels(source, unit);
    const decls = &unit.parse.decls;
    const tags = unit.tokens.items(.tag);
    for (decls.items(.kind), decls.items(.is_gpu_only), 0..) |kind, is_gpu_only, di| {
        if (kind != .hull) {
            if (kind == .action and !decls.items(.is_compute)[di] and !decls.items(.is_vertex)[di] and !decls.items(.is_fragment)[di] and !decls.items(.is_gpu_fn)[di]) {
                for (decls.items(.name_tok)[di]..decls.items(.body_start_tok)[di]) |tok| {
                    if (tags[tok] != .ident) continue;
                    const w = lexer.sliceOf(source, &unit.tokens, tok);
                    if (isHalfType(w)) {
                        try emit(gpa, source, unit, sink, tok, "half-precision types (`f16`, `Vec2h`, `Vec3h`, `Vec4h`) are GPU-only", "Use `f32`/`Vec4` in CPU functions, or move the function to `@compute` / `@gpu_fn`.");
                    }
                }
            }
            if (!has_gpu_tables and !has_gpu_compute) continue;
            const tok = ir.gpu_only.cpuUseTok(slabs, source, unit, di) orelse continue;
            try emit(gpa, source, unit, sink, tok, ir.gpu_only.MESSAGE, ir.gpu_only.HINT);
            continue;
        }
        if (!is_gpu_only or decls.items(.is_uniform)[di]) {
            for (decls.items(.body_start_tok)[di]..decls.items(.end_tok)[di]) |tok| {
                if (tags[tok] != .ident) continue;
                const w = lexer.sliceOf(source, &unit.tokens, tok);
                if (isHalfType(w)) {
                    try emit(gpa, source, unit, sink, tok, "half-precision column types (`f16`, `Vec2h`, `Vec3h`, `Vec4h`) require `gpu hull` or `@workgroup hull`", "Use `gpu hull` or `@workgroup hull` for `f16`/`Vec*h` columns, or `f32`/`Vec4` in CPU and `uniform hull` tables.");
                }
            }
            if (!is_gpu_only) continue;
        }
        for (decls.items(.body_start_tok)[di]..decls.items(.end_tok)[di]) |tok| {
            if (tags[tok] != .kw_index and tags[tok] != .kw_derived) continue;
            try emit(gpa, source, unit, sink, tok, "a `gpu hull` table cannot have an `index` or `derived` entry", "Remove the entry. The CPU maintains it, and the CPU cannot read this table.");
        }
    }
}

fn isHalfType(w: []const u8) bool {
    return std.mem.eql(u8, w, "f16") or std.mem.eql(u8, w, "Vec2h") or std.mem.eql(u8, w, "Vec3h") or std.mem.eql(u8, w, "Vec4h");
}

fn emit(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: layout.DiagSink, tok: usize, msg: []const u8, tip: []const u8) !void {
    const start = unit.tokens.items(.start)[tok];
    const end: u32 = @intCast(lexer.tokenEnd(source, unit.tokens.items(.tag)[tok], start));
    const detail = try sink.allocPrint(gpa, "`{s}`", .{source[start..end]});
    try sink.emit(gpa, source, start, end, "E_GPU_ONLY_TABLE", msg, detail, tip, null);
}
