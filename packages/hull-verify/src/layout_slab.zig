//! Deterministic SoA slab packer pass for `layout`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and sibling `hull-verify` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_schema = @import("hull_ir").schema;
const layout = @import("layout.zig");
const layout_types = @import("layout_types.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub fn solveLayouts(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sink: layout.DiagSink,
    out_slabs: *std.ArrayList(layout.SlabLayout),
) !u64 {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;

    // Collect enum declarations for accurate enum scalar widths (`u8` vs `u16`).
    var enums: std.ArrayList(layout_types.EnumInfo) = .empty;
    defer enums.deinit(gpa);

    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const caps = decls.items(.capacity);
    const policies = decls.items(.policy);

    for (kinds, 0..) |k, di| {
        if (k != .enum_decl) continue;
        const ename = unit.pool.slice(name_ids[di]);
        var vcount: u32 = 0;
        var ti: usize = body_starts[di] + 1;
        const tend: usize = if (end_toks[di] > 0) end_toks[di] - 1 else 0;
        while (ti < tend) : (ti += 1) {
            if (tags[ti] == .ident) vcount += 1;
        }
        try enums.append(gpa, .{ .name = ename, .variant_count = vcount });
    }

    var total_bytes: u64 = 0;

    for (kinds, 0..) |k, di| {
        if (k != .hull) continue;
        const name = unit.pool.slice(name_ids[di]);
        const cap = caps[di];
        const policy = policies[di];

        const cap64: u64 = cap;
        var slab_overflow = false;
        const name_tok = name_toks[di];
        const is_uniform = decls.items(.is_uniform)[di];
        const layout_kind = decls.items(.layout_kind)[di];
        var slab: layout.SlabLayout = .{
            .name = name,
            .decl_idx = @intCast(di),
            .capacity = cap,
            .policy = policy,
            .is_gpu_only = decls.items(.is_gpu_only)[di],
            .is_workgroup = decls.items(.is_workgroup)[di],
            .layout_kind = layout_kind,
            .header = .{},
        };
        errdefer slab.deinit(gpa);

        // Parse slab body entries: fields (`name: Type`), `index name ...`, `derived name: Type = ...`
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = if (end_toks[di] > 0) end_toks[di] - 1 else 0;
        var ti: usize = b_start;
        while (ti < b_end) {
            if (tags[ti] == .comment) {
                ti += 1;
                continue;
            }
            if (tags[ti] == .kw_index) {
                ti = scan.skipComments(tags, ti + 1, b_end);
                if (ti < b_end and tags[ti] == .ident) {
                    const idx_name = lexer.sliceOf(source, tokens, ti);
                    try slab.fields.append(gpa, .{
                        .name = idx_name,
                        .kind = .index_slot,
                        .byte_size = 2 * cap64 + 2, // [Cap]u16 + len: u16
                        .alignment = 2,
                        .elem_count = cap,
                        .type_name = "index",
                    });
                    ti += 1;
                }
                ti = skipToNextSlabEntry(source, tokens, ti, b_end);
                continue;
            }
            if (tags[ti] == .kw_derived) {
                ti = scan.skipComments(tags, ti + 1, b_end);
                if (ti < b_end and tags[ti] == .ident) {
                    const d_name = lexer.sliceOf(source, tokens, ti);
                    ti = scan.skipComments(tags, ti + 1, b_end);
                    if (ti < b_end and tags[ti] == .colon) {
                        ti = scan.skipComments(tags, ti + 1, b_end);
                        const parsed_t = layout_types.parseType(source, tokens, ti, b_end, enums.items);
                        if (parsed_t.info.overflowed) {
                            slab_overflow = true;
                            try emitLayoutOverflow(gpa, source, tokens, ti, name, d_name, sink);
                        }
                        try slab.fields.append(gpa, .{
                            .name = d_name,
                            .kind = .derived,
                            .byte_size = parsed_t.info.byte_size,
                            .alignment = parsed_t.info.alignment,
                            .type_name = parsed_t.info.type_name,
                        });
                        ti = parsed_t.next_idx;
                    }
                }
                ti = skipToNextSlabEntry(source, tokens, ti, b_end);
                continue;
            }
            if (scan.isWordTag(tags[ti])) {
                const next_non_comment = scan.skipComments(tags, ti + 1, b_end);
                if (next_non_comment < b_end and tags[next_non_comment] == .colon) {
                    const f_name = lexer.sliceOf(source, tokens, ti);
                    const type_start = scan.skipComments(tags, next_non_comment + 1, b_end);
                    const parsed_t = layout_types.parseType(source, tokens, type_start, b_end, enums.items);
                    const info = parsed_t.info;
                    if (info.overflowed) {
                        slab_overflow = true;
                        try emitLayoutOverflow(gpa, source, tokens, type_start, name, f_name, sink);
                    }

                    if (info.is_ring_arena and !layout.isPowerOfTwo(info.arena_capacity)) {
                        const next_p2 = layout.nextPowerOfTwo(info.arena_capacity);
                        const tok_idx = if (info.arena_cap_tok < starts.len) info.arena_cap_tok else ti;
                        const bs = starts[tok_idx];
                        const be: u32 = @intCast(lexer.tokenEnd(source, tags[tok_idx], bs));
                        const ce = try sink.allocPrint(gpa, "ring arena '{s}.{s}' capacity {d} is not a power of 2", .{ name, f_name, info.arena_capacity });
                        const tip = try sink.allocPrint(gpa, "Set Arena capacity to a power of 2 such as {d}.", .{next_p2});
                        const fix: ?syntax.ast.Fix = if (tags[tok_idx] == .number) .{
                            .start_byte = bs,
                            .end_byte = be,
                            .replacement = try sink.allocPrint(gpa, "{d}", .{next_p2}),
                        } else null;
                        try sink.emit(gpa, source, bs, be, "E_RING_NOT_POW2", "ring arena capacity must be a power of 2", ce, tip, fix);
                    }

                    try slab.fields.append(gpa, .{
                        .name = f_name,
                        .kind = info.kind,
                        .byte_size = info.byte_size,
                        .alignment = info.alignment,
                        .is_untrusted = info.is_untrusted,
                        .is_ring_arena = info.is_ring_arena,
                        .elem_count = info.elem_count,
                        .type_name = info.type_name,
                    });
                    ti = parsed_t.next_idx;
                    continue;
                }
            }
            ti += 1;
        }

        // `gpu hull` slabs with no `Handle` columns omit unused CPU `order`/`gens` arrays (8B header).
        const compact_gpu = slab.is_gpu_only and !is_uniform and !slab.is_workgroup and
            (policy == .reject or policy == .drop_newest) and !hasHandleField(slab.fields.items);
        const order_bytes: u64 = if (compact_gpu) 0 else 2 * cap64;
        const gen_bytes: u64 = if (compact_gpu) 0 else 2 * cap64;
        const header_bytes: u64 = 8 + order_bytes + gen_bytes;
        var header: layout.HeaderLayout = .{
            .state_rev_off = 0,
            .count_off = 4,
            .free_head_off = 6,
            .order_off = if (compact_gpu) 0 else 8,
            .gen_off = if (compact_gpu) 0 else 8 + order_bytes,
            .header_bytes = header_bytes,
            .policy_off = header_bytes,
            .policy_bytes = 0,
        };
        var cursor: u64 = header_bytes;
        var max_align: u32 = 4; // state_rev is u32
        switch (policy) {
            .reject, .drop_newest => {},
            .ring => {
                if (!layout.isPowerOfTwo(cap64)) {
                    const next_p2 = layout.nextPowerOfTwo(cap64);
                    const cap_tok = findCapacityNumTok(tags, name_toks[di], body_starts[di]);
                    const tok_idx = cap_tok orelse name_toks[di];
                    const byte_start = starts[tok_idx];
                    const byte_end: u32 = @intCast(lexer.tokenEnd(source, tags[tok_idx], byte_start));
                    const ce = try sink.allocPrint(gpa, "hull {s}[{d}, ring] has non-power-of-2 capacity {d}", .{ name, cap, cap });
                    const tip = try sink.allocPrint(gpa, "Change capacity to a power of 2 such as {d} for mask-based ring wraparound.", .{next_p2});
                    const fix: ?syntax.ast.Fix = if (cap_tok != null) .{
                        .start_byte = byte_start,
                        .end_byte = byte_end,
                        .replacement = try sink.allocPrint(gpa, "{d}", .{next_p2}),
                    } else null;
                    try sink.emit(gpa, source, byte_start, byte_end, "E_RING_NOT_POW2", "ring buffer capacity must be a power of 2", ce, tip, fix);
                }
                cursor = layout.alignUp(cursor, 4);
                header.policy_off = cursor;
                header.policy_bytes = 4; // write_head: u32
                cursor += 4;
            },
            .lru => {
                cursor = layout.alignUp(cursor, 2);
                header.policy_off = cursor;
                header.policy_bytes = 4 * cap64 + 4; // lru_prev[Cap]u16 + lru_next[Cap]u16 + head/tail u16
                cursor += header.policy_bytes;
            },
        }
        slab.header = header;

        // WASM SoA sizing parity: when `cap > 1` and any shorthand scalar column is indexed
        // via `t.col[i]` in an action/fn/view/test body, expand indexed scalar columns to
        // `cap * elem_size` with 16-byte aligned SoA offsets (matching `wasm_prog_ir.buildSlabLayout`).
        var need_expand = false;
        if (cap > 1 and layout_kind != .aosoa4) {
            for (slab.fields.items) |*f| {
                if (f.kind == .scalar and layout_types.isSlabFieldIndexed(source, unit, name, f.name)) {
                    need_expand = true;
                    break;
                }
            }
        }
        if (need_expand) {
            cursor = checkedAlign(&slab_overflow, @max(cursor, 16), 16);
            for (slab.fields.items) |*f| {
                if (f.kind == .scalar and layout_types.isSlabFieldIndexed(source, unit, name, f.name)) {
                    if (std.math.mul(u64, cap64, f.byte_size)) |expanded| {
                        f.byte_size = expanded;
                        f.elem_count = cap;
                        f.kind = .column;
                    } else |_| {
                        slab_overflow = true;
                        f.byte_size = std.math.maxInt(u64);
                        try emitLayoutOverflow(gpa, source, tokens, name_tok, name, f.name, sink);
                    }
                }
                if (f.alignment < 16) f.alignment = 16;
            }
            if (max_align < 16) max_align = 16;
        }

        // Sort fields deterministically: non-arenas first by alignment DESC (then name ASC), arenas at tail.
        std.mem.sort(layout.FieldLayout, slab.fields.items, {}, fieldOrderLessThan);

        if (layout_kind == .aosoa4) {
            const data_off = checkedAlign(&slab_overflow, cursor, 16);
            const stride: u64 = @as(u64, slab.fields.items.len) * 16;
            max_align = 16;
            for (slab.fields.items, 0..) |*f, fi| {
                f.dirty_bit = @intCast(fi);
                f.alignment = 16;
                f.elem_count = cap;
                f.byte_size = std.math.mul(u64, cap64, 4) catch blk: {
                    slab_overflow = true;
                    break :blk std.math.maxInt(u64);
                };
                f.offset = checkedAdd(&slab_overflow, data_off, @as(u64, fi) * 16);
            }
            const blocks: u64 = cap64 / 4;
            const data_bytes = std.math.mul(u64, blocks, stride) catch blk: {
                slab_overflow = true;
                break :blk std.math.maxInt(u64);
            };
            cursor = checkedAdd(&slab_overflow, data_off, data_bytes);
        } else {
            var qual_cols: u32 = 0;
            if (!is_uniform and !slab.is_gpu_only) {
                for (slab.fields.items) |*f| {
                    if (f.kind == .column and ir_schema.isStaggerSize(f.byte_size)) qual_cols += 1;
                }
            }
            const stagger = qual_cols >= ir_schema.STAGGER_MIN_COLS;
            var placed_qual: u32 = 0;
            for (slab.fields.items, 0..) |*f, fi| {
                f.dirty_bit = @intCast(fi);
                if (f.alignment > max_align) max_align = f.alignment;
                if (stagger and f.kind == .column and ir_schema.isStaggerSize(f.byte_size)) {
                    if (placed_qual > 0) cursor = checkedAdd(&slab_overflow, cursor, ir_schema.COLUMN_STAGGER_BYTES);
                    placed_qual += 1;
                }
                cursor = checkedAlign(&slab_overflow, cursor, f.alignment);
                f.offset = cursor;
                cursor = checkedAdd(&slab_overflow, cursor, f.byte_size);
            }
        }

        const field_count: u32 = @intCast(slab.fields.items.len);
        slab.dirty_words = @max(1, (field_count + 31) / 32);
        cursor = checkedAlign(&slab_overflow, cursor, 4);
        slab.dirty_offset = cursor;
        cursor = checkedAdd(&slab_overflow, cursor, @as(u64, slab.dirty_words) * 4);

        slab.hull_bytes = checkedAlign(&slab_overflow, cursor, max_align);
        if (!slab.is_gpu_only) total_bytes = checkedAdd(&slab_overflow, total_bytes, slab.hull_bytes);
        if (slab_overflow and !hasLayoutOverflowFor(sink, starts[name_tok])) {
            try emitLayoutOverflow(gpa, source, tokens, name_tok, name, "", sink);
        }

        try out_slabs.append(gpa, slab);
    }

    return total_bytes;
}

fn hasHandleField(fields: []const layout.FieldLayout) bool {
    for (fields) |*f| {
        if (std.mem.eql(u8, f.type_name, "Handle") or std.mem.eql(u8, f.type_name, "?Handle")) return true;
    }
    return false;
}

fn checkedAlign(ovf: *bool, val: u64, alignment: u32) u64 {
    return layout.checkedAlignUp(val, alignment) orelse {
        ovf.* = true;
        return std.math.maxInt(u64);
    };
}

fn checkedAdd(ovf: *bool, a: u64, b: u64) u64 {
    return std.math.add(u64, a, b) catch {
        ovf.* = true;
        return std.math.maxInt(u64);
    };
}

fn hasLayoutOverflowFor(sink: layout.DiagSink, slab_byte_start: u32) bool {
    for (sink.list.items) |d| {
        if (std.mem.eql(u8, d.code, "E_LAYOUT_OVERFLOW") and d.byte_start >= slab_byte_start) return true;
    }
    return false;
}

fn emitLayoutOverflow(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tok_idx: usize,
    slab_name: []const u8,
    field_name: []const u8,
    sink: layout.DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const idx = if (starts.len == 0) 0 else @min(tok_idx, starts.len - 1);
    const bs: u32 = if (starts.len == 0) 0 else starts[idx];
    const be: u32 = if (starts.len == 0) 0 else @intCast(lexer.tokenEnd(source, tags[idx], bs));
    const ce = if (field_name.len > 0)
        try sink.allocPrint(gpa, "slab '{s}.{s}' byte size overflows u64 address space", .{ slab_name, field_name })
    else
        try sink.allocPrint(gpa, "slab '{s}' total byte size overflows u64 address space", .{slab_name});
    try sink.emit(
        gpa,
        source,
        bs,
        be,
        "E_LAYOUT_OVERFLOW",
        "SoA slab byte size arithmetic overflowed",
        ce,
        "Reduce array dimensions, capacity, or Arena byte size so total slab layout fits safely in memory.",
        null,
    );
}

fn findCapacityNumTok(tags: []const lexer.Tag, name_tok: u32, body_start: u32) ?u32 {
    const lim = @min(@as(usize, body_start), tags.len);
    const lb = scan.skipComments(tags, @as(usize, name_tok) + 1, lim);
    if (lb >= lim or tags[lb] != .l_bracket) return null;
    const num = scan.skipComments(tags, lb + 1, lim);
    return if (num < lim and tags[num] == .number) @intCast(num) else null;
}

fn fieldOrderLessThan(_: void, a: layout.FieldLayout, b: layout.FieldLayout) bool {
    const a_arena = a.kind == .arena;
    const b_arena = b.kind == .arena;
    if (a_arena != b_arena) return !a_arena;
    if (a.alignment != b.alignment) return a.alignment > b.alignment;
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn skipToNextSlabEntry(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = start;
    var paren_depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) {
            paren_depth += 1;
            continue;
        }
        if (tags[i] == .r_paren) {
            if (paren_depth > 0) paren_depth -= 1;
            continue;
        }
        if (paren_depth == 0 and i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) {
            if (tags[i] == .kw_index or tags[i] == .kw_derived or tags[i] == .comment) {
                return i;
            }
            if (scan.isWordTag(tags[i])) {
                const next = scan.skipComments(tags, i + 1, limit);
                if (next < limit and tags[next] == .colon) return i;
            }
        }
    }
    return limit;
}
