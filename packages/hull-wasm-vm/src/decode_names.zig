//! Pure Layer 1 optional Wasm `name` custom section decoder (subsection 1: function names).
//! Per the WebAssembly specification, malformed custom sections are ignored cleanly so
//! valid modules are never rejected.

const std = @import("std");
const dec = @import("decode.zig");

pub const NameEntry = struct {
    func_idx: u32,
    name: []u8,
};

pub fn tryDecodeNameSection(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    sr: *dec.Reader,
    out: *std.ArrayList(NameEntry),
) void {
    const sec_name = sr.readName() catch return;
    if (!std.mem.eql(u8, sec_name, "name")) return;

    while (sr.remaining() > 0) {
        const sub_id = sr.readByte() catch return;
        const sub_len = sr.readU32() catch return;
        const sub_bytes = sr.readBytes(sub_len) catch return;
        if (sub_id != 1) continue; // subsection 1 = function names

        var sub: dec.Reader = .{ .data = sub_bytes };
        const count = sub.readU32() catch return;
        if (count > sub.remaining()) return;
        for (0..count) |_| {
            const fidx = sub.readU32() catch return;
            const fname = sub.readName() catch return;
            const duped = arena.dupe(u8, fname) catch return;
            out.append(gpa, .{ .func_idx = fidx, .name = duped }) catch return;
        }
        return;
    }
}

pub fn buildFuncNameTable(arena: std.mem.Allocator, entries: []const NameEntry, func_count: usize) ![]?[]u8 {
    if (entries.len == 0 or func_count == 0) return &.{};
    const names = try arena.alloc(?[]u8, func_count);
    @memset(names, null);
    for (entries) |ne| if (ne.func_idx < names.len) {
        names[ne.func_idx] = ne.name;
    };
    return names;
}
