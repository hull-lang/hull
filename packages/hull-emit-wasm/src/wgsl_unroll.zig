//! Full unrolling of short constant-range `for` loops for the `.hull` -> WGSL lowerer.
//! Eliminating a short loop removes its branch and termination-counter overhead across WebGPU
//! compilers (Dawn/Tint and wgpu/naga). Longer loops (> 32 passes) keep their original `for`
//! header so Tint's termination analysis stays intact and register pressure does not regress.
//! The copies keep the statements and their order.
//! Only `@compute fn` bodies are unrolled. A `@shared fn` keeps its loops, so its text is a true
//! measure of the code that one call adds after the driver inlines it.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");

const CompileError = low_mod.CompileError;
const Lowerer = low_mod.Lowerer;

/// A loop with at most this many passes disappears if its copies fit the limits below.
pub const MAX_FULL_TRIPS = 32;
/// Maximum constant trip count for barrier-free, subgroup-op-free inner loops in `@builtin(...)` kernels.
pub const MAX_BUILTIN_INNER_TRIPS = 8;
/// Limit on all WGSL text that replaces one loop. Nested loops count with their own copies.
pub const MAX_COPY_BYTES = 8 * 1024;
/// Limit on the helper text that the driver inlines into the copies (see `Lowerer.inlined_bytes`), if
/// the WGSL that replaces the loop has no loop. Otherwise that text counts against `MAX_COPY_BYTES`:
/// copies of a large helper together with a loop made kernels slower, not faster.
pub const MAX_INLINED_BYTES = 128 * 1024;

/// Values that the loop variable takes: `start`, `start + 1`, ... (`trips` values).
pub const Range = struct {
    start: i64,
    trips: u32,

    /// Returns null if a bound is not constant, the loop is empty, or the end overflows its type.
    pub fn of(first: val.Expr, last: val.Expr, is_inclusive: bool) ?Range {
        if (first.ty == .u32_t or last.ty == .u32_t) {
            const a: u64 = (first.value orelse return null).int;
            const b: u64 = (last.value orelse return null).int;
            const end = b + @intFromBool(is_inclusive);
            if (end <= a or end > std.math.maxInt(u32)) return null;
            return .{ .start = @intCast(a), .trips = @intCast(end - a) };
        }
        const a: i32 = @bitCast((first.value orelse return null).int);
        const b: i32 = @bitCast((last.value orelse return null).int);
        const end = @as(i64, b) + @intFromBool(is_inclusive);
        if (end <= a or end > std.math.maxInt(i32)) return null;
        return .{ .start = a, .trips = @intCast(end - a) };
    }

    /// Value of the loop variable in pass `k`. Computed in i64 so extreme `start` values never overflow.
    fn at(self: Range, k: u32) i64 {
        return self.start + k;
    }
};

/// An emitted `for (...) {` + body + `}` at the end of `low.out`.
pub const Loop = struct {
    name: []const u8,
    range: Range,
    /// Offset of the `for` line in `low.out`.
    header: usize,
    /// Offset of the first body line in `low.out`.
    body: usize,
    /// Helper text that one pass inlines.
    inlined_bytes: u64,
    depth: usize,
    is_u32: bool = false,
    max_trips: u32 = MAX_FULL_TRIPS,
    forbid_nested_loops: bool = false,
};

/// Replaces the loop at the end of `low.out` with one copy per pass, or keeps it.
/// Returns the number of body copies in the result.
pub fn unroll(low: *Lowerer, loop: Loop) CompileError!u32 {
    const trips = loop.range.trips;
    if (trips > loop.max_trips) return 1;
    const text = try low.arena.dupe(u8, std.mem.trimEnd(u8, low.out.items[loop.body..], "\n"));
    if (loop.forbid_nested_loops and (hasLoop(text) or hasSyncText(text))) return 1;
    if (try replace(low, loop, text, trips)) return trips;
    return 1;
}

/// Writes `trips` single copies of `text`.
/// Returns false, with `low` unchanged, if the result does not fit the limits.
fn replace(low: *Lowerer, loop: Loop, text: []const u8, trips: u32) CompileError!bool {
    const inlined = trips *| loop.inlined_bytes;
    const counted = if (hasLoop(text)) inlined else 0;
    if (inlined > MAX_INLINED_BYTES or counted + trips * text.len > MAX_COPY_BYTES) return false;

    const start = low.out.items.len;
    for (0..trips) |k| {
        const value = try low.text("{d}", .{loop.range.at(@intCast(k))});
        try writeCopy(low, loop, value, text);
    }

    if (counted + low.out.items.len - start > MAX_COPY_BYTES) {
        low.out.shrinkRetainingCapacity(start);
        return false;
    }
    low.out.replaceRangeAssumeCapacity(loop.header, start - loop.header, &.{});
    return true;
}

fn hasLoop(text: []const u8) bool {
    return std.mem.indexOf(u8, text, "for (") != null or std.mem.indexOf(u8, text, "while (") != null;
}

fn hasSyncText(text: []const u8) bool {
    return std.mem.indexOf(u8, text, "workgroupBarrier(") != null or
        std.mem.indexOf(u8, text, "storageBarrier(") != null or
        std.mem.indexOf(u8, text, "subgroupAdd(") != null or
        std.mem.indexOf(u8, text, "subgroupMin(") != null or
        std.mem.indexOf(u8, text, "subgroupMax(") != null or
        std.mem.indexOf(u8, text, "subgroupElect(") != null or
        std.mem.indexOf(u8, text, "subgroupBroadcast(") != null;
}

/// Writes `{ var <name>: i32|u32 = <value>; { <text> }`. `text` ends with the closing brace of the body.
/// The variable is a `var` because naga reads a `let` with a literal value as the literal itself. It
/// then rejects `t.x[j]` and `a / j` for a bad `j`, also behind a guard.
/// The body has its own block, as in a `for` loop, so it can declare a local with the same name.
fn writeCopy(low: *Lowerer, loop: Loop, value: []const u8, text: []const u8) CompileError!void {
    try low.writeIndent(loop.depth);
    const ty_str: []const u8 = if (loop.is_u32) "u32" else "i32";
    const suffix: []const u8 = if (loop.is_u32) "u" else "";
    try low.write("{{ var {s}: {s} = {s}{s}; {{\n", .{ loop.name, ty_str, value, suffix });
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        try low.write("{s}{s}", .{ line, if (lines.peek() == null) " }\n" else "\n" });
    }
}
