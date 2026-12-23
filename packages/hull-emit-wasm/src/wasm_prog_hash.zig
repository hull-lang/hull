//! Compiler-generated authoritative state hash (`hull_slab_hash() -> u32`),
//! authoritative state reset (`hull_reset_authoritative()`), and 64-bit FNV-1a
//! `buildHash` digest over emitted `program.wasm` bytes.
//! Excludes `@ephemeral`, `gpu hull`, and `uniform hull` tables automatically.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");

const Range = struct { start: u32, end: u32 };

pub fn hasUserFunc(funcs: []const pir.ProgFunc, name: []const u8) bool {
    for (funcs) |*f| if (std.mem.eql(u8, f.name, name)) return true;
    return false;
}

pub fn isAuthoritativeTable(t: *const pir.TableLayout) bool {
    return !t.is_gpu_only and !t.is_uniform and !t.is_ephemeral;
}

/// True when the module has at least one CPU linear-memory table (authoritative or `@ephemeral`).
/// Pure function-only modules with zero CPU tables stay tree-shaken with zero extra exports.
pub fn hasStateHelpers(layout: *const pir.SlabLayout) bool {
    for (layout.tables.items) |*t| if (!t.is_gpu_only and !t.is_uniform) return true;
    return false;
}

/// Deterministic 64-bit FNV-1a hex digest over emitted `program.wasm` bytecode.
pub fn computeBuildHash(wasm_bytes: []const u8) [16]u8 {
    var h: u64 = 0xcbf29ce484222325;
    for (wasm_bytes) |b| {
        h ^= b;
        h *%= 0x00000100000001B3;
    }
    var out: [16]u8 = undefined;
    _ = std.fmt.bufPrint(&out, "{x:0>16}", .{h}) catch unreachable;
    return out;
}

fn mergeRanges(ranges: *std.ArrayList(Range)) void {
    if (ranges.items.len <= 1) return;
    std.mem.sort(Range, ranges.items, {}, struct {
        fn lt(_: void, a: Range, b: Range) bool {
            return if (a.start != b.start) a.start < b.start else a.end < b.end;
        }
    }.lt);
    var w: usize = 0;
    for (ranges.items) |r| {
        if (r.start >= r.end) continue;
        if (w > 0 and r.start <= ranges.items[w - 1].end) {
            if (r.end > ranges.items[w - 1].end) ranges.items[w - 1].end = r.end;
        } else {
            ranges.items[w] = r;
            w += 1;
        }
    }
    ranges.shrinkRetainingCapacity(w);
}

/// Emits `hull_slab_hash() -> u32` and `hull_reset_authoritative()` exports unless
/// the user already declared functions with those names.
pub fn emitStateHelpers(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    layout: *const pir.SlabLayout,
    funcs: []const pir.ProgFunc,
) !void {
    if (!hasStateHelpers(layout)) return;
    try emitStateHelpersFiltered(
        gpa,
        mod,
        layout,
        !hasUserFunc(funcs, "hull_slab_hash"),
        !hasUserFunc(funcs, "hull_reset_authoritative"),
    );
}

/// Emits only the requested subset of compiler-generated state helpers.
pub fn emitStateHelpersFiltered(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    layout: *const pir.SlabLayout,
    emit_slab_hash: bool,
    emit_reset_authoritative: bool,
) !void {
    if (emit_slab_hash) {
        try emitSlabHash(gpa, mod, layout);
    }
    if (emit_reset_authoritative) {
        try emitResetAuthoritative(gpa, mod, layout);
    }
}

fn emitSlabHash(gpa: std.mem.Allocator, mod: *enc.ModuleBuilder, layout: *const pir.SlabLayout) !void {
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(gpa);

    for (layout.tables.items) |*t| {
        if (!isAuthoritativeTable(t)) continue;
        // Live header: len (4B) + allocator word at base+4 (4B) + order (2*cap) + gens (2*cap).
        const hdr_end = t.base_offset +| 8 +| (4 *| t.capacity);
        try ranges.append(gpa, .{ .start = t.base_offset, .end = hdr_end });
        if (t.layout_kind == .aosoa4) {
            const data_start = t.base_offset +| t.data_offset;
            const data_bytes = (t.capacity / 4) *| t.block_stride;
            if (data_bytes > 0) try ranges.append(gpa, .{ .start = data_start, .end = data_start +| data_bytes });
        } else {
            for (t.columns.items) |*c| {
                if (c.byte_size == 0) continue;
                try ranges.append(gpa, .{ .start = c.abs_offset, .end = c.abs_offset +| c.byte_size });
            }
        }
    }
    mergeRanges(&ranges);

    const t_hash = try mod.addType(.{ .params = &.{}, .results = &.{.i32} });
    var fb = enc.FuncBuilder.init(gpa);
    defer fb.deinit();

    // local 0 = h (FNV-1a 32-bit), local 1 = ptr, local 2 = end
    try fb.i32Const(@bitCast(@as(u32, 0x811c9dc5)));
    if (ranges.items.len > 0) {
        try fb.localSet(0);
        for (ranges.items) |r| {
            try fb.i32Const(@bitCast(r.start));
            try fb.localSet(1);
            try fb.i32Const(@bitCast(r.end));
            try fb.localSet(2);

            try fb.loop(.void);
            try fb.localGet(0);
            try fb.localGet(1);
            try fb.i32Load8U(0, 0);
            try ext.i32Xor(&fb);
            try fb.i32Const(@bitCast(@as(u32, 0x01000193)));
            try ext.i32Mul(&fb);
            try fb.localSet(0);

            try fb.localGet(1);
            try fb.i32Const(1);
            try fb.i32Add();
            try fb.localTee(1);
            try fb.localGet(2);
            try fb.i32LtU();
            try fb.brIf(0);
            try fb.end();
        }
        try fb.localGet(0);
    }

    const locals: []const enc.LocalGroup = if (ranges.items.len > 0) &.{.{ .count = 3, .val_type = .i32 }} else &.{};
    const body = try fb.finishBody(locals);
    const fn_idx = try mod.addFunction(t_hash, body);
    try mod.addExport("hull_slab_hash", .func, fn_idx);
}

fn emitResetAuthoritative(gpa: std.mem.Allocator, mod: *enc.ModuleBuilder, layout: *const pir.SlabLayout) !void {
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(gpa);

    for (layout.tables.items) |*t| {
        if (!isAuthoritativeTable(t)) continue;
        if (t.total_bytes == 0) continue;
        try ranges.append(gpa, .{ .start = t.base_offset, .end = t.base_offset +| t.total_bytes });
    }
    mergeRanges(&ranges);

    const t_void = try mod.addType(.{ .params = &.{}, .results = &.{} });
    var fb = enc.FuncBuilder.init(gpa);
    defer fb.deinit();

    // local 0 = ptr (i32), local 1 = end (i32), local 2 = zero128 (v128)
    var uses_v128 = false;
    var uses_ptr = false;
    for (ranges.items) |r| {
        const len = r.end - r.start;
        if (len >= 16) uses_v128 = true;
        if (len > 0) uses_ptr = true;
    }

    if (uses_v128) {
        try fb.v128Const(.{0} ** 16);
        try fb.localSet(2);
    }

    for (ranges.items) |r| {
        var cur = r.start;
        const simd_len = (r.end - cur) & ~@as(u32, 15);
        if (simd_len > 0) {
            try fb.i32Const(@bitCast(cur));
            try fb.localSet(0);
            try fb.i32Const(@bitCast(cur + simd_len));
            try fb.localSet(1);

            try fb.loop(.void);
            try fb.localGet(0);
            try fb.localGet(2);
            try fb.v128Store(2, 0);
            try fb.localGet(0);
            try fb.i32Const(16);
            try fb.i32Add();
            try fb.localTee(0);
            try fb.localGet(1);
            try fb.i32LtU();
            try fb.brIf(0);
            try fb.end();
            cur += simd_len;
        }
        while (cur < r.end) : (cur += 1) {
            try fb.i32Const(@bitCast(cur));
            try fb.i32Const(0);
            try ext.i32Store8(&fb, 0, 0);
        }
    }

    const locals_both = [_]enc.LocalGroup{ .{ .count = 2, .val_type = .i32 }, .{ .count = 1, .val_type = .v128 } };
    const locals_ptr = [_]enc.LocalGroup{.{ .count = 2, .val_type = .i32 }};
    const locals: []const enc.LocalGroup = if (uses_v128) &locals_both else if (uses_ptr) &locals_ptr else &.{};
    const body = try fb.finishBody(locals);
    const fn_idx = try mod.addFunction(t_void, body);
    try mod.addExport("hull_reset_authoritative", .func, fn_idx);
}
