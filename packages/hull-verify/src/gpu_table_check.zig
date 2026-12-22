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
    if (!ir.gpu_only.hasTables(slabs)) return;
    const decls = &unit.parse.decls;
    const tags = unit.tokens.items(.tag);
    for (decls.items(.kind), decls.items(.is_gpu_only), 0..) |kind, is_gpu_only, di| {
        if (kind != .hull) {
            const tok = ir.gpu_only.cpuUseTok(slabs, source, unit, di) orelse continue;
            try emit(gpa, source, unit, sink, tok, ir.gpu_only.MESSAGE, ir.gpu_only.HINT);
            continue;
        }
        if (!is_gpu_only) continue;
        for (decls.items(.body_start_tok)[di]..decls.items(.end_tok)[di]) |tok| {
            if (tags[tok] != .kw_index and tags[tok] != .kw_derived) continue;
            try emit(gpa, source, unit, sink, tok, "a `gpu hull` table cannot have an `index` or `derived` entry", "Remove the entry. The CPU maintains it, and the CPU cannot read this table.");
        }
    }
}

fn emit(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: layout.DiagSink, tok: usize, msg: []const u8, tip: []const u8) !void {
    const start = unit.tokens.items(.start)[tok];
    const end: u32 = @intCast(lexer.tokenEnd(source, unit.tokens.items(.tag)[tok], start));
    const detail = try sink.allocPrint(gpa, "`{s}`", .{source[start..end]});
    try sink.emit(gpa, source, start, end, "E_GPU_ONLY_TABLE", msg, detail, tip, null);
}
