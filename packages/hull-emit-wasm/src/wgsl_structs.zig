//! Canonical `.hull` `SlabLayout` -> WGSL `structs.wgsl` emitter.
//! Emits exact WGSL `struct` definitions for every SoA table in `SlabLayout`, with explicit
//! 16-byte `vec3`/`vec4`/`mat4` alignment comments and verified byte-offset padding matching
//! `HULL_LAYOUT` 1-for-1 for zero-copy `device.queue.writeBuffer` GPU uploads.
//! Pure Layer 1: imports ONLY `std`, `slab_ir`, and `wasm_prog_ir.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const low_mod = @import("wgsl_lower.zig");
const shared_fn = @import("wgsl_shared_fn.zig");

const schema = ir.schema;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = ctx_mod.CompileError;

const WgslElem = struct {
    wgsl_type: []const u8,
    align_bytes: u32,
    elem_stride: u32,
    packed_words: bool = false,
    note: []const u8,
};

fn wgslElemInfo(st: schema.ScalarType) WgslElem {
    return switch (st) {
        .f32_t => .{ .wgsl_type = "f32", .align_bytes = 4, .elem_stride = 4, .note = "f32 (4B, align 4)" },
        .f16_t => .{ .wgsl_type = "f16", .align_bytes = 2, .elem_stride = 2, .note = "f16 (2B, align 2)" },
        .vec2h_t => .{ .wgsl_type = "vec2<f16>", .align_bytes = 4, .elem_stride = 4, .note = "vec2<f16> (4B, align 4)" },
        .vec3h_t => .{ .wgsl_type = "vec3<f16>", .align_bytes = 8, .elem_stride = 8, .note = "vec3<f16> (8B, align 8)" },
        .vec4h_t => .{ .wgsl_type = "vec4<f16>", .align_bytes = 8, .elem_stride = 8, .note = "vec4<f16> (8B, align 8)" },
        .i32_t => .{ .wgsl_type = "i32", .align_bytes = 4, .elem_stride = 4, .note = "i32 (4B, align 4)" },
        .u32_t, .handle_t => .{ .wgsl_type = "u32", .align_bytes = 4, .elem_stride = 4, .note = "u32 (4B, align 4)" },
        .vec2_t => .{ .wgsl_type = "vec2<f32>", .align_bytes = 8, .elem_stride = 8, .note = "vec2<f32> (8B, align 8)" },
        .vec3_t => .{ .wgsl_type = "vec3<f32>", .align_bytes = 16, .elem_stride = 16, .note = "vec3<f32> (16B storage stride: 12B + 4B pad, align 16)" },
        .vec4_t, .quat_t => .{ .wgsl_type = "vec4<f32>", .align_bytes = 16, .elem_stride = 16, .note = "vec4<f32> (16B, align 16)" },
        .mat4_t => .{ .wgsl_type = "mat4x4<f32>", .align_bytes = 16, .elem_stride = 64, .note = "mat4x4<f32> (64B column-major, align 16)" },
        .aabb_t => .{ .wgsl_type = "SlabAabb", .align_bytes = 16, .elem_stride = 32, .note = "SlabAabb (32B: 2x vec3<f32>+pad, align 16)" },
        .f64_t => .{ .wgsl_type = "vec2<u32>", .align_bytes = 8, .elem_stride = 8, .note = "f64 bits (2x u32 words, 8B, align 8)" },
        .i64_t => .{ .wgsl_type = "vec2<u32>", .align_bytes = 8, .elem_stride = 8, .note = "i64 bits (2x u32 words, 8B, align 8)" },
        .u64_t => .{ .wgsl_type = "vec2<u32>", .align_bytes = 8, .elem_stride = 8, .note = "u64 bits (2x u32 words, 8B, align 8)" },
        .u16_t, .i16_t, .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t, .unit_t => .{
            .wgsl_type = "u32",
            .align_bytes = 4,
            .elem_stride = 4,
            .packed_words = true,
            .note = "packed sub-32-bit column (u32 words, align 4)",
        },
    };
}

fn prependExtDirectives(gpa: std.mem.Allocator, ext_flags: low_mod.ExtFlags, body: []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    if (ext_flags.uses_f16) try out.appendSlice(gpa, "enable f16;\n");
    if (ext_flags.uses_subgroups) try out.appendSlice(gpa, "enable subgroups;\n");
    if (ext_flags.uses_f16 or ext_flags.uses_subgroups) try out.append(gpa, '\n');
    try out.appendSlice(gpa, body);
    return out.toOwnedSlice(gpa);
}

/// Emits exact WGSL `struct` definitions for every SoA table in `layout`.
/// Every member's WGSL storage-buffer byte offset matches `HULL_LAYOUT.tables[T].columns[C].relOffset`
/// (and `absOffset = baseOffset + relOffset`) 1-for-1.
pub fn emitWgslStructs(gpa: std.mem.Allocator, layout: *const pir.SlabLayout) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    var ext_flags: low_mod.ExtFlags = .{};
    try appendWgslStructs(gpa, &body, layout, &ext_flags);
    return prependExtDirectives(gpa, ext_flags, body.items);
}

/// Emits canonical WGSL `struct` definitions for all SoA tables in `layout` PLUS all
/// `@shared fn` definitions declared in `unit`. Returns `""` if neither exists.
pub fn emitWgslStructsWithShared(
    gpa: std.mem.Allocator,
    layout: *const pir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    diag_out: ?*CompileDiag,
) CompileError![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    var ext_flags: low_mod.ExtFlags = .{};
    _ = try appendStructsWithShared(gpa, arena.allocator(), &body, layout, source, unit, &ext_flags, diag_out);
    if (body.items.len == 0) return body.toOwnedSlice(gpa);
    return prependExtDirectives(gpa, ext_flags, body.items);
}

/// Appends the text of `emitWgslStructsWithShared` to `out`. Returns the `@shared fn` signatures,
/// which live in `arena`.
pub fn appendStructsWithShared(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    layout: *const pir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ext_flags: *low_mod.ExtFlags,
    diag_out: ?*CompileDiag,
) CompileError![]const shared_fn.FnSig {
    const has_tables = layout.tables.items.len > 0;
    const has_shared = shared_fn.hasSharedFunctions(unit);
    if (!has_tables and !has_shared) return &.{};

    if (has_tables) {
        try appendWgslStructs(gpa, out, layout, ext_flags);
    } else {
        try out.appendSlice(gpa, "// Generated by hull-emit-wasm (Canonical .hull -> WGSL @shared Functions)\n");
    }
    try shared_fn.appendRngHelpers(gpa, out, source, unit);
    return shared_fn.appendSharedFnsWgsl(gpa, arena, out, source, unit, ext_flags, diag_out);
}

/// Appends structs ONLY for tables in `included_tables` (in canonical layout order), plus RNG
/// helpers and `@shared fn`s. Used by `render.wgsl` and `compute.wgsl` so unused CPU tables are
/// never emitted into GPU shaders.
pub fn appendFilteredStructsWithShared(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    layout: *const pir.SlabLayout,
    included_tables: []const *const pir.TableLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ext_flags: *low_mod.ExtFlags,
    diag_out: ?*CompileDiag,
) CompileError![]const shared_fn.FnSig {
    const has_tables = included_tables.len > 0;
    const has_shared = shared_fn.hasSharedFunctions(unit);
    if (has_tables) {
        try appendWgslStructsFiltered(gpa, out, layout, included_tables, ext_flags);
    } else {
        try out.appendSlice(gpa, "// Generated by hull-emit-wasm (Canonical .hull -> WGSL Shader)\n");
    }
    try shared_fn.appendRngHelpers(gpa, out, source, unit);
    if (!has_shared) return &.{};
    return shared_fn.appendSharedFnsWgsl(gpa, arena, out, source, unit, ext_flags, diag_out);
}

fn isTableIncluded(included: ?[]const *const pir.TableLayout, tbl: *const pir.TableLayout) bool {
    const filter = included orelse return true;
    for (filter) |p| if (p == tbl) return true;
    return false;
}

fn tableUsesF16(tbl: *const pir.TableLayout) bool {
    for (tbl.columns.items) |*c| {
        if (c.byte_size > 0 and c.elem_type.isHalf()) return true;
    }
    return false;
}

fn appendWgslStructs(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    layout: *const pir.SlabLayout,
    ext_flags: *low_mod.ExtFlags,
) std.mem.Allocator.Error!void {
    return appendWgslStructsFiltered(gpa, out, layout, null, ext_flags);
}

fn firstReservedColumnName(tbl: *const pir.TableLayout) ?[]const u8 {
    for (tbl.columns.items) |*c| {
        if (c.byte_size == 0) continue;
        if (ir.wgsl_names.isKeyword(c.name) or ir.wgsl_names.isReservedWord(c.name)) return c.name;
    }
    return null;
}

fn appendWgslStructsFiltered(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    layout: *const pir.SlabLayout,
    included: ?[]const *const pir.TableLayout,
    ext_flags: *low_mod.ExtFlags,
) std.mem.Allocator.Error!void {
    try out.print(gpa,
        \\// Generated by hull-emit-wasm (Canonical .hull -> WGSL SoA Storage Structs)
        \\// Total linear-memory slab bytes: {d} (minPages: {d})
        \\// Every struct member offset matches HULL_LAYOUT 1-for-1 for zero-copy writeBuffer.
        \\
    , .{ layout.total_bytes, layout.min_pages });

    // Emit shared SlabAabb helper struct only if any emitted table uses an Aabb column
    var uses_aabb = false;
    for (layout.tables.items) |*tbl| {
        if (!isTableIncluded(included, tbl)) continue;
        if (tbl.layout_kind == .aosoa4) continue;
        if (included == null and firstReservedColumnName(tbl) != null) continue;
        for (tbl.columns.items) |*c| {
            if (c.elem_type == .aabb_t) uses_aabb = true;
        }
    }
    if (uses_aabb) {
        try out.appendSlice(gpa,
            \\
            \\// 32B aligned AABB (align 16): matches Slab `Aabb` ABI 1-for-1
            \\struct SlabAabb {
            \\  @align(16) @size(16) min_pt: vec3<f32>, // offset: 0 (12B + 4B pad)
            \\  @align(16) @size(16) max_pt: vec3<f32>, // offset: 16 (12B + 4B pad)
            \\};
            \\
        );
    }

    for (layout.tables.items) |*tbl| {
        if (!isTableIncluded(included, tbl)) continue;
        if (tbl.is_workgroup) continue;
        if (tbl.layout_kind == .aosoa4) {
            try out.print(gpa, "\n// Table {s} omitted: CPU-only @layout(aosoa4)\n", .{tbl.name});
            continue;
        }
        if (included == null) {
            if (firstReservedColumnName(tbl)) |col_name| {
                try out.print(gpa, "\n// Table `{s}` omitted from WGSL structs: column `{s}` is a WGSL reserved word (CPU-only table).\n", .{ tbl.name, col_name });
                continue;
            }
        }
        if (tableUsesF16(tbl)) ext_flags.uses_f16 = true;
        if (tbl.is_uniform) {
            try appendUniformStruct(gpa, out, tbl);
            continue;
        }
        try appendTableStruct(gpa, out, tbl, .kernel);
        for (tbl.columns.items) |*c| if (c.is_atomic) {
            try out.appendSlice(gpa, "\n// Same bytes without `atomic<T>`, for `var<storage, read>` bindings in render shaders.");
            try appendTableStruct(gpa, out, tbl, .render);
            break;
        };
    }
}

fn appendUniformStruct(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const pir.TableLayout) std.mem.Allocator.Error!void {
    try out.print(gpa, "\n// Uniform `{s}`: std140 totalBytes={d}\nstruct {s}Uniform {{\n", .{ tbl.name, tbl.total_bytes, tbl.name });
    var cursor: u32 = 0;
    var pad_idx: u32 = 0;
    for (tbl.columns.items) |*c| {
        if (c.byte_size == 0) continue;
        const info = wgslElemInfo(c.elem_type);
        const eff_align = @max(info.align_bytes, 4);
        const aligned = pir.alignUp(cursor, eff_align);
        while (c.rel_offset > aligned and cursor < c.rel_offset) : (cursor += 4) {
            try out.print(gpa, "  _pad{d}: u32, // relOffset: {d}, bytes: 4\n", .{ pad_idx, cursor });
            pad_idx += 1;
        }
        cursor = pir.alignUp(cursor, eff_align);
        if (c.is_array or c.len > 1) {
            const arr_len = @max(@as(u32, 1), c.len);
            if (eff_align >= 16) {
                try out.print(gpa, "  @align({d}) {s}: array<{s}, {d}>, // relOffset: {d}, bytes: {d}\n", .{ eff_align, c.name, info.wgsl_type, arr_len, c.rel_offset, c.byte_size });
            } else {
                try out.print(gpa, "  {s}: array<{s}, {d}>, // relOffset: {d}, bytes: {d}\n", .{ c.name, info.wgsl_type, arr_len, c.rel_offset, c.byte_size });
            }
            cursor += arr_len *| info.elem_stride;
        } else if (c.elem_type == .vec3_t) {
            try out.print(gpa, "  @align(16) @size(16) {s}: vec3<f32>, // relOffset: {d}, bytes: 16\n", .{ c.name, c.rel_offset });
            cursor += 16;
        } else if (eff_align >= 16) {
            try out.print(gpa, "  @align({d}) {s}: {s}, // relOffset: {d}, bytes: {d}\n", .{ eff_align, c.name, info.wgsl_type, c.rel_offset, c.byte_size });
            cursor += info.elem_stride;
        } else {
            try out.print(gpa, "  {s}: {s}, // relOffset: {d}, bytes: {d}\n", .{ c.name, info.wgsl_type, c.rel_offset, c.byte_size });
            cursor += info.elem_stride;
        }
    }
    while (cursor < tbl.total_bytes) : (cursor += 4) {
        try out.print(gpa, "  _pad{d}: u32, // relOffset: {d}, totalBytes: {d}\n", .{ pad_idx, cursor, tbl.total_bytes });
        pad_idx += 1;
    }
    try out.appendSlice(gpa, "};\n");
}

const StructView = enum { kernel, render };

fn columnInfo(c: *const pir.ColLayout, view: StructView) WgslElem {
    var info = wgslElemInfo(c.elem_type);
    if (c.is_atomic and view == .kernel) {
        info.wgsl_type = if (c.elem_type == .u32_t) "atomic<u32>" else "atomic<i32>";
        info.note = "atomic: use atomicLoad / atomicStore / atomicAdd";
    }
    return info;
}

fn appendTableStruct(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const pir.TableLayout, view: StructView) std.mem.Allocator.Error!void {
    var base_buf: [24]u8 = undefined;
    const base_text = std.fmt.bufPrint(&base_buf, "baseOffset={d}", .{tbl.base_offset}) catch unreachable;
    try out.print(gpa,
        \\
        \\// Table `{s}`: capacity={d}, {s}, totalBytes={d}
        \\struct {s}{s} {{
        \\  _len: u32, // relOffset: 0, absOffset: {d}, bytes: 4
        \\  _gen: u32, // relOffset: 4, absOffset: {d}, bytes: 4
        \\
    , .{
        tbl.name,
        tbl.capacity,
        if (tbl.is_gpu_only) "gpuOnly" else base_text,
        tbl.total_bytes,
        tbl.name,
        if (view == .kernel) "Slab" else "SlabRead",
        tbl.base_offset,
        tbl.base_offset + 4,
    });

    var cursor: u32 = 8;
    var pad_idx: u32 = 0;

    for (tbl.columns.items) |*c| {
        if (c.byte_size == 0) continue;
        const info = columnInfo(c, view);
        const eff_align = @max(info.align_bytes, 4);

        // Emit explicit padding to align cursor right up to `c.rel_offset` (incl. 2-byte f16 gap)
        if (cursor % 4 == 2 and c.rel_offset > cursor) {
            try out.print(gpa, "  _pad_h{d}: f16, // relOffset: {d}, bytes: 2\n", .{ pad_idx, cursor });
            cursor += 2;
            pad_idx += 1;
        }
        const aligned_cursor = pir.alignUp(cursor, eff_align);
        if (c.rel_offset > aligned_cursor) {
            const pad_bytes = c.rel_offset - cursor;
            const pad_words = pad_bytes / 4;
            if (pad_words == 1) {
                try out.print(gpa, "  _pad{d}: u32, // relOffset: {d}, bytes: 4\n", .{ pad_idx, cursor });
                cursor += 4;
                pad_idx += 1;
            } else if (pad_words > 1) {
                try out.print(gpa, "  _pad{d}: array<u32, {d}>, // relOffset: {d}, bytes: {d}\n", .{
                    pad_idx,
                    pad_words,
                    cursor,
                    pad_words * 4,
                });
                cursor += pad_words * 4;
                pad_idx += 1;
            }
        }
        cursor = pir.alignUp(cursor, eff_align);

        if (info.packed_words) {
            const words = @max(@as(u32, 1), (c.byte_size + 3) / 4);
            if (words == 1) {
                try out.print(
                    gpa,
                    "  {s}: u32, // relOffset: {d}, absOffset: {d}, bytes: {d}, elemSize: {d}, len: {d} — {s}\n",
                    .{ c.name, c.rel_offset, c.abs_offset, c.byte_size, c.elem_size, c.len, info.note },
                );
            } else {
                try out.print(
                    gpa,
                    "  {s}: array<u32, {d}>, // relOffset: {d}, absOffset: {d}, bytes: {d}, elemSize: {d}, len: {d} — {s}\n",
                    .{ c.name, words, c.rel_offset, c.abs_offset, c.byte_size, c.elem_size, c.len, info.note },
                );
            }
            cursor += words * 4;
        } else if (c.is_array or c.len > 1) {
            const arr_len = @max(@as(u32, 1), c.len);
            if (eff_align >= 16) {
                try out.print(
                    gpa,
                    "  @align({d}) {s}: array<{s}, {d}>, // relOffset: {d}, absOffset: {d}, bytes: {d}, elemSize: {d}, len: {d} — {s}\n",
                    .{ eff_align, c.name, info.wgsl_type, arr_len, c.rel_offset, c.abs_offset, c.byte_size, c.elem_size, arr_len, info.note },
                );
            } else {
                try out.print(
                    gpa,
                    "  {s}: array<{s}, {d}>, // relOffset: {d}, absOffset: {d}, bytes: {d}, elemSize: {d}, len: {d} — {s}\n",
                    .{ c.name, info.wgsl_type, arr_len, c.rel_offset, c.abs_offset, c.byte_size, c.elem_size, arr_len, info.note },
                );
            }
            cursor += arr_len *| info.elem_stride;
        } else {
            if (c.elem_type == .vec3_t) {
                try out.print(
                    gpa,
                    "  @align(16) @size(16) {s}: vec3<f32>, // relOffset: {d}, absOffset: {d}, bytes: 16 — {s}\n",
                    .{ c.name, c.rel_offset, c.abs_offset, info.note },
                );
            } else if (eff_align >= 16) {
                try out.print(
                    gpa,
                    "  @align({d}) {s}: {s}, // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n",
                    .{ eff_align, c.name, info.wgsl_type, c.rel_offset, c.abs_offset, c.byte_size, info.note },
                );
            } else {
                try out.print(
                    gpa,
                    "  {s}: {s}, // relOffset: {d}, absOffset: {d}, bytes: {d} — {s}\n",
                    .{ c.name, info.wgsl_type, c.rel_offset, c.abs_offset, c.byte_size, info.note },
                );
            }
            cursor += info.elem_stride;
        }
    }

    // Trailing tail padding to match `tbl.total_bytes`
    if (cursor % 4 == 2 and tbl.total_bytes > cursor) {
        try out.print(gpa, "  _tail_pad_h: f16, // relOffset: {d}, bytes: 2\n", .{cursor});
        cursor += 2;
    }
    if (tbl.total_bytes > cursor) {
        const tail_words = (tbl.total_bytes - cursor) / 4;
        if (tail_words == 1) {
            try out.print(gpa, "  _tail_pad: u32, // relOffset: {d}, totalBytes: {d}\n", .{ cursor, tbl.total_bytes });
        } else if (tail_words > 1) {
            try out.print(gpa, "  _tail_pad: array<u32, {d}>, // relOffset: {d}, totalBytes: {d}\n", .{ tail_words, cursor, tbl.total_bytes });
        }
    }
    try out.appendSlice(gpa, "};\n");
}
