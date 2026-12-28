//! Canonical `.hull` `SlabLayout` -> Rust `#[repr(C, align(16))]` SoA layout emitter.
//! Emits zero-dependency Rust structs matching `structs.wgsl` and `HULL_LAYOUT` byte-for-byte,
//! plus compile-time `size_of` and `offset_of!` layout proofs verified directly by `rustc`.
//! Pure Layer 1: imports ONLY `std`, `hull_ir`, and `hull_emit_wasm` (ZERO `hull_sys`).

const std = @import("std");
const ir = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");

const schema = ir.schema;
const pir = emit_wasm.wasm_prog_ir;

const RustElem = struct {
    rust_type: []const u8,
    elem_stride: u32,
    packed_words: bool = false,
    note: []const u8,
};

fn rustElemInfo(st: schema.ScalarType) RustElem {
    return switch (st) {
        .f32_t => .{ .rust_type = "f32", .elem_stride = 4, .note = "f32 (4B)" },
        .i32_t => .{ .rust_type = "i32", .elem_stride = 4, .note = "i32 (4B)" },
        .u32_t, .handle_t => .{ .rust_type = "u32", .elem_stride = 4, .note = "u32 (4B)" },
        .vec2_t => .{ .rust_type = "[f32; 2]", .elem_stride = 8, .note = "Vec2 (8B)" },
        .vec3_t => .{ .rust_type = "[f32; 4]", .elem_stride = 16, .note = "Vec3 (16B WGSL storage stride)" },
        .vec4_t, .quat_t => .{ .rust_type = "[f32; 4]", .elem_stride = 16, .note = "Vec4/Quat (16B)" },
        .mat4_t => .{ .rust_type = "[[f32; 4]; 4]", .elem_stride = 64, .note = "Mat4 (64B column-major)" },
        .aabb_t => .{ .rust_type = "SlabAabb", .elem_stride = 32, .note = "SlabAabb (32B, align 16)" },
        .f64_t => .{ .rust_type = "[u32; 2]", .elem_stride = 8, .note = "f64 bits (2x u32)" },
        .i64_t => .{ .rust_type = "[u32; 2]", .elem_stride = 8, .note = "i64 bits (2x u32)" },
        .u64_t => .{ .rust_type = "[u32; 2]", .elem_stride = 8, .note = "u64 bits (2x u32)" },
        .u16_t, .i16_t, .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t, .unit_t, .f16_t, .vec2h_t, .vec3h_t, .vec4h_t => .{
            .rust_type = "u32",
            .elem_stride = 4,
            .packed_words = true,
            .note = "packed sub-32-bit column (u32 words)",
        },
    };
}

fn sub32NativeType(st: schema.ScalarType) struct { ty: []const u8, stride: u32 } {
    return switch (st) {
        .u16_t => .{ .ty = "u16", .stride = 2 },
        .i16_t => .{ .ty = "i16", .stride = 2 },
        .i8_t => .{ .ty = "i8", .stride = 1 },
        else => .{ .ty = "u8", .stride = 1 },
    };
}

pub fn nonRawKeywordRename(word: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, word, "self")) return "self_";
    if (std.mem.eql(u8, word, "Self")) return "Self_";
    if (std.mem.eql(u8, word, "super")) return "super_";
    if (std.mem.eql(u8, word, "crate")) return "crate_";
    return null;
}

pub fn isRustKeyword(word: []const u8) bool {
    const kws = [_][]const u8{
        "as",       "async",  "await", "break",  "const",  "continue", "dyn",    "else",
        "enum",     "extern", "false", "fn",     "for",    "gen",      "if",     "impl",
        "in",       "let",    "loop",  "match",  "mod",    "move",     "mut",    "pub",
        "ref",      "return", "static","struct", "trait",  "true",     "type",   "unsafe",
        "use",      "where",  "while", "abstract", "become", "box",    "do",     "final",
        "macro",    "override", "priv", "try",   "typeof", "unsized",  "virtual","yield",
    };
    for (kws) |k| if (std.mem.eql(u8, word, k)) return true;
    return false;
}

pub fn writeRustIdent(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8) !void {
    if (nonRawKeywordRename(name)) |renamed| {
        try out.appendSlice(gpa, renamed);
        return;
    }
    if (isRustKeyword(name)) {
        try out.appendSlice(gpa, "r#");
    }
    try out.appendSlice(gpa, name);
}

pub fn fmtRustIdent(alloc: std.mem.Allocator, name: []const u8) std.mem.Allocator.Error![]const u8 {
    if (nonRawKeywordRename(name)) |renamed| return renamed;
    if (isRustKeyword(name)) return std.fmt.allocPrint(alloc, "r#{s}", .{name});
    return name;
}

fn emitPadTo(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    cursor: *u32,
    target: u32,
    pad_idx: *u32,
) !void {
    if (target <= cursor.*) return;

    // Align cursor up to 4 bytes if needed before emitting u32 padding words.
    if (cursor.* % 4 != 0) {
        const next_aligned = @min(target, pir.alignUp(cursor.*, 4));
        const rem = next_aligned - cursor.*;
        if (rem == 1) {
            try out.print(gpa, "    pub _pad_{d}: u8, // relOffset: {d}, bytes: 1\n", .{ pad_idx.*, cursor.* });
        } else {
            try out.print(gpa, "    pub _pad_{d}: [u8; {d}], // relOffset: {d}, bytes: {d}\n", .{ pad_idx.*, rem, cursor.*, rem });
        }
        cursor.* = next_aligned;
        pad_idx.* += 1;
    }

    if (target >= cursor.* + 4) {
        const words = (target - cursor.*) / 4;
        if (words == 1) {
            try out.print(gpa, "    pub _pad_{d}: u32, // relOffset: {d}, bytes: 4\n", .{ pad_idx.*, cursor.* });
        } else {
            try out.print(gpa, "    pub _pad_{d}: [u32; {d}], // relOffset: {d}, bytes: {d}\n", .{ pad_idx.*, words, cursor.*, words * 4 });
        }
        cursor.* += words * 4;
        pad_idx.* += 1;
    }

    if (target > cursor.*) {
        const rem = target - cursor.*;
        if (rem == 1) {
            try out.print(gpa, "    pub _pad_{d}: u8, // relOffset: {d}, bytes: 1\n", .{ pad_idx.*, cursor.* });
        } else {
            try out.print(gpa, "    pub _pad_{d}: [u8; {d}], // relOffset: {d}, bytes: {d}\n", .{ pad_idx.*, rem, cursor.*, rem });
        }
        cursor.* = target;
        pad_idx.* += 1;
    }
}

pub fn emitRustLayout(gpa: std.mem.Allocator, layout: *const pir.SlabLayout) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try appendRustLayout(gpa, &out, layout);
    return out.toOwnedSlice(gpa);
}

pub fn packedFitsU32(tbl: *const pir.TableLayout, col_idx: usize) bool {
    const c = &tbl.columns.items[col_idx];
    var next_off: u32 = tbl.total_bytes;
    for (tbl.columns.items[col_idx + 1 ..]) |*nc| {
        if (nc.byte_size > 0) {
            next_off = nc.rel_offset;
            break;
        }
    }
    const words = @max(@as(u32, 1), (c.byte_size + 3) / 4);
    return (c.rel_offset % 4 == 0) and (c.rel_offset +| (words * 4) <= next_off);
}

pub fn appendRustLayout(gpa: std.mem.Allocator, out: *std.ArrayList(u8), layout: *const pir.SlabLayout) !void {
    try out.print(gpa,
        \\// Generated by hull-emit-rust (Canonical .hull -> Rust SoA Layout, @shared Functions & Actions)
        \\// Every struct size and column byte offset matches structs.wgsl and HULL_LAYOUT 1-for-1.
        \\#![allow(dead_code, non_snake_case, unused_mut, unused_parens, clippy::all)]
        \\
        \\pub const TOTAL_SLAB_BYTES: usize = {d};
        \\pub const MIN_WASM_PAGES: usize = {d};
        \\
    , .{ layout.total_bytes, layout.min_pages });

    var uses_aabb = false;
    for (layout.tables.items) |*tbl| {
        for (tbl.columns.items) |*c| {
            if (c.elem_type == .aabb_t) uses_aabb = true;
        }
    }
    if (uses_aabb) {
        try out.appendSlice(gpa,
            \\
            \\// 32B aligned AABB (align 16): matches WGSL `SlabAabb` 1-for-1
            \\#[repr(C, align(16))]
            \\#[derive(Clone, Copy, Debug)]
            \\pub struct SlabAabb {
            \\    pub min: [f32; 4],
            \\    pub max: [f32; 4],
            \\}
            \\const _: () = assert!(core::mem::size_of::<SlabAabb>() == 32);
            \\const _: () = assert!(core::mem::offset_of!(SlabAabb, min) == 0);
            \\const _: () = assert!(core::mem::offset_of!(SlabAabb, max) == 16);
            \\
        );
    }

    for (layout.tables.items) |*tbl| {
        if (tbl.is_workgroup) continue;
        try out.print(gpa,
            \\
            \\// Table `{s}`: capacity={d}, {s}={d}, totalBytes={d}
            \\#[repr(C, align(16))]
            \\#[derive(Clone, Copy)]
            \\pub struct {s}Slab {{
            \\
        , .{
            tbl.name,
            tbl.capacity,
            if (tbl.is_gpu_only) "gpuOnly, bufferOffset" else "baseOffset",
            tbl.base_offset,
            tbl.total_bytes,
            tbl.name,
        });
        if (!tbl.is_uniform) {
            try out.print(gpa,
                \\    pub _len: u32, // relOffset: 0, absOffset: {d}, bytes: 4
                \\    pub _gen: u32, // relOffset: 4, absOffset: {d}, bytes: 4
                \\
            , .{ tbl.base_offset, tbl.base_offset + 4 });
        }

        var cursor: u32 = if (tbl.is_uniform) 0 else 8;
        var pad_idx: u32 = 0;

        for (tbl.columns.items, 0..) |*c, ci| {
            if (c.byte_size == 0) continue;
            const info = rustElemInfo(c.elem_type);
            try emitPadTo(gpa, out, &cursor, c.rel_offset, &pad_idx);

            try out.appendSlice(gpa, "    pub ");
            try writeRustIdent(gpa, out, c.name);

            if (info.packed_words) {
                const words = @max(@as(u32, 1), (c.byte_size + 3) / 4);
                const fits_u32 = packedFitsU32(tbl, ci);
                if (fits_u32) {
                    if (words == 1) {
                        try out.print(gpa, ": u32, // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n", .{
                            c.rel_offset, c.abs_offset, c.byte_size, info.note,
                        });
                    } else {
                        try out.print(gpa, ": [u32; {d}], // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n", .{
                            words, c.rel_offset, c.abs_offset, c.byte_size, info.note,
                        });
                    }
                    cursor += words * 4;
                } else {
                    const nat = sub32NativeType(c.elem_type);
                    const count = @max(@as(u32, 1), c.byte_size / nat.stride);
                    if (count == 1 and c.byte_size == nat.stride and c.rel_offset % nat.stride == 0) {
                        try out.print(gpa, ": {s}, // relOffset: {d}, absOffset: {d}, bytes: {d}\n", .{
                            nat.ty, c.rel_offset, c.abs_offset, c.byte_size,
                        });
                        cursor += nat.stride;
                    } else {
                        try out.print(gpa, ": [u8; {d}], // relOffset: {d}, absOffset: {d}, bytes: {d}\n", .{
                            c.byte_size, c.rel_offset, c.abs_offset, c.byte_size,
                        });
                        cursor += c.byte_size;
                    }
                }
            } else if (c.is_array or c.len > 1) {
                const arr_len = @max(@as(u32, 1), c.len);
                try out.print(gpa, ": [{s}; {d}], // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n", .{
                    info.rust_type, arr_len, c.rel_offset, c.abs_offset, c.byte_size, info.note,
                });
                cursor += arr_len *| info.elem_stride;
            } else {
                try out.print(gpa, ": {s}, // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n", .{
                    info.rust_type, c.rel_offset, c.abs_offset, c.byte_size, info.note,
                });
                cursor += info.elem_stride;
            }
        }

        if (tbl.total_bytes > cursor) {
            try emitPadTo(gpa, out, &cursor, tbl.total_bytes, &pad_idx);
        }
        try out.appendSlice(gpa, "}\n");

        try out.print(gpa,
            \\impl {s}Slab {{
            \\    pub const GPU_ONLY: bool = {};
            \\    pub const BASE_OFFSET: usize = {d};
            \\    pub const TOTAL_BYTES: usize = {d};
            \\    pub const CAPACITY: usize = {d};
            \\
            \\    #[inline]
            \\    pub fn as_bytes(&self) -> &[u8] {{
            \\        unsafe {{ core::slice::from_raw_parts((self as *const Self).cast::<u8>(), Self::TOTAL_BYTES) }}
            \\    }}
            \\}}
            \\const _: () = assert!(core::mem::size_of::<{s}Slab>() == {d});
            \\
        , .{
            tbl.name,
            tbl.is_gpu_only,
            tbl.base_offset,
            tbl.total_bytes,
            tbl.capacity,
            tbl.name,
            tbl.total_bytes,
        });
        if (!tbl.is_uniform) {
            try out.print(gpa,
                \\const _: () = assert!(core::mem::offset_of!({s}Slab, _len) == 0);
                \\const _: () = assert!(core::mem::offset_of!({s}Slab, _gen) == 4);
                \\
            , .{ tbl.name, tbl.name });
        }

        for (tbl.columns.items) |*c| {
            if (c.byte_size == 0) continue;
            try out.print(gpa, "const _: () = assert!(core::mem::offset_of!({s}Slab, ", .{tbl.name});
            try writeRustIdent(gpa, out, c.name);
            try out.print(gpa, ") == {d});\n", .{c.rel_offset});
        }
    }
}
