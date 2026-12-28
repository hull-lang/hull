//! Slab field type parser and C-ABI size/alignment resolver for `layout`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and sibling `hull-verify` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const EnumInfo = struct {
    name: []const u8,
    variant_count: u32,
};

pub const ParsedType = struct {
    info: layout.TypeInfo,
    next_idx: usize,
};

pub fn parseType(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    enums: []const EnumInfo,
) ParsedType {
    const tags = tokens.items(.tag);
    var i = scan.skipComments(tags, start, limit);
    // Erase compile-time type annotations such as `@unit(Knots)` (zero runtime byte overhead).
    while (i < limit and tags[i] == .annotation) {
        i = scan.skipComments(tags, i + 1, limit);
        if (i < limit and tags[i] == .l_paren) {
            i = scan.skipBalancedParens(tags, i, limit);
        }
        i = scan.skipComments(tags, i, limit);
    }
    if (i >= limit) return .{ .info = .{ .byte_size = 0, .alignment = 1 }, .next_idx = i };

    // Optional `?T`
    if (tags[i] == .question) {
        const inner = parseType(source, tokens, i + 1, limit, enums);
        if (std.mem.eql(u8, inner.info.type_name, "Handle")) {
            // Niche-optimized ?Handle(T): 4B (gen == 0 denotes none)
            return .{
                .info = .{
                    .byte_size = 4,
                    .alignment = 4,
                    .kind = .scalar,
                    .is_untrusted = inner.info.is_untrusted,
                    .type_name = "?Handle",
                },
                .next_idx = inner.next_idx,
            };
        }
        const a = @max(inner.info.alignment, 1);
        const tag_aligned = layout.checkedAlignUp(1, a);
        const sz_opt = if (tag_aligned) |ta| std.math.add(u64, ta, inner.info.byte_size) catch null else null;
        const total_opt = if (sz_opt) |sz| layout.checkedAlignUp(sz, a) else null;
        const ovf = inner.info.overflowed or total_opt == null;
        return .{
            .info = .{
                .byte_size = if (ovf) std.math.maxInt(u64) else total_opt.?,
                .alignment = a,
                .kind = .scalar,
                .is_untrusted = inner.info.is_untrusted,
                .type_name = inner.info.type_name,
                .overflowed = ovf,
            },
            .next_idx = inner.next_idx,
        };
    }

    // Fixed column `[N]T`
    if (tags[i] == .l_bracket) {
        i = scan.skipComments(tags, i + 1, limit);
        var count: u32 = 1;
        var count_overflow = false;
        if (i < limit and tags[i] == .number) {
            if (ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, i))) |parsed_n| {
                count = parsed_n;
            } else {
                count = std.math.maxInt(u32);
                count_overflow = true;
            }
            i = scan.skipComments(tags, i + 1, limit);
        }
        if (i < limit and tags[i] == .r_bracket) i += 1;
        const elem = parseType(source, tokens, i, limit, enums);
        const prod_opt = std.math.mul(u64, @as(u64, count), elem.info.byte_size) catch null;
        const ovf = count_overflow or elem.info.overflowed or prod_opt == null;
        return .{
            .info = .{
                .byte_size = if (ovf) std.math.maxInt(u64) else prod_opt.?,
                .alignment = elem.info.alignment,
                .kind = .column,
                .is_untrusted = elem.info.is_untrusted,
                .elem_count = count,
                .type_name = elem.info.type_name,
                .overflowed = ovf,
            },
            .next_idx = elem.next_idx,
        };
    }

    const word = lexer.sliceOf(source, tokens, i);

    // `Untrusted(Inner)` — 0 runtime byte overhead
    if (std.mem.eql(u8, word, "Untrusted")) {
        const after = scan.skipComments(tags, i + 1, limit);
        if (after < limit and tags[after] == .l_paren) {
            const inner = parseType(source, tokens, after + 1, limit, enums);
            var end_i = scan.skipComments(tags, inner.next_idx, limit);
            if (end_i < limit and tags[end_i] == .r_paren) end_i += 1;
            var info = inner.info;
            info.is_untrusted = true;
            return .{ .info = info, .next_idx = end_i };
        }
    }

    // `Arena(N)` or `Arena(N, ring)`
    if (std.mem.eql(u8, word, "Arena")) {
        var j = scan.skipComments(tags, i + 1, limit);
        var cap_bytes: u64 = 0;
        var cap_tok: u32 = @intCast(i);
        var is_ring = false;
        var ovf = false;
        if (j < limit and tags[j] == .l_paren) {
            j = scan.skipComments(tags, j + 1, limit);
            if (j < limit and tags[j] == .number) {
                cap_tok = @intCast(j);
                if (layout.parseByteSize(lexer.sliceOf(source, tokens, j))) |sz| {
                    cap_bytes = sz;
                } else {
                    cap_bytes = std.math.maxInt(u64);
                    ovf = true;
                }
                j = scan.skipComments(tags, j + 1, limit);
            }
            if (j < limit and tags[j] == .comma) {
                j = scan.skipComments(tags, j + 1, limit);
                if (j < limit and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "ring")) {
                    is_ring = true;
                }
                while (j < limit and tags[j] != .r_paren) : (j += 1) {}
            }
            if (j < limit and tags[j] == .r_paren) j += 1;
        }
        const total_opt = if (is_ring) std.math.add(u64, cap_bytes, 8) catch null else cap_bytes;
        const total_ovf = ovf or total_opt == null;
        return .{
            .info = .{
                .byte_size = if (total_ovf) std.math.maxInt(u64) else total_opt.?,
                .alignment = if (is_ring) 8 else 1,
                .kind = .arena,
                .is_ring_arena = is_ring,
                .arena_capacity = cap_bytes,
                .arena_cap_tok = cap_tok,
                .type_name = "Arena",
                .overflowed = total_ovf,
            },
            .next_idx = j,
        };
    }

    // `Utf8(N)`
    if (std.mem.eql(u8, word, "Utf8")) {
        var j = scan.skipComments(tags, i + 1, limit);
        var len_bytes: u64 = 0;
        var ovf = false;
        if (j < limit and tags[j] == .l_paren) {
            j = scan.skipComments(tags, j + 1, limit);
            if (j < limit and tags[j] == .number) {
                if (layout.parseByteSize(lexer.sliceOf(source, tokens, j))) |sz| {
                    len_bytes = sz;
                } else {
                    len_bytes = std.math.maxInt(u64);
                    ovf = true;
                }
                j = scan.skipComments(tags, j + 1, limit);
            }
            if (j < limit and tags[j] == .r_paren) j += 1;
        }
        return .{
            .info = .{
                .byte_size = len_bytes,
                .alignment = 1,
                .kind = .scalar,
                .type_name = "Utf8",
                .overflowed = ovf,
            },
            .next_idx = j,
        };
    }

    // `Handle(Table)` -> 4B `(slot: u16, gen: u16)`
    if (std.mem.eql(u8, word, "Handle")) {
        var j = scan.skipComments(tags, i + 1, limit);
        if (j < limit and tags[j] == .l_paren) {
            j = scan.skipBalancedParens(tags, j, limit);
        }
        return .{
            .info = .{
                .byte_size = 4,
                .alignment = 4,
                .kind = .scalar,
                .type_name = "Handle",
            },
            .next_idx = j,
        };
    }

    // `Result(T, E)`
    if (std.mem.eql(u8, word, "Result")) {
        const j = scan.skipComments(tags, i + 1, limit);
        if (j < limit and tags[j] == .l_paren) {
            const ok_t = parseType(source, tokens, j + 1, limit, enums);
            var k = scan.skipComments(tags, ok_t.next_idx, limit);
            var err_t: layout.TypeInfo = .{ .byte_size = 1, .alignment = 1 };
            if (k < limit and tags[k] == .comma) {
                const parsed_err = parseType(source, tokens, k + 1, limit, enums);
                err_t = parsed_err.info;
                k = scan.skipComments(tags, parsed_err.next_idx, limit);
            }
            if (k < limit and tags[k] == .r_paren) k += 1;
            const payload = @max(ok_t.info.byte_size, err_t.byte_size);
            const a = @max(@max(ok_t.info.alignment, err_t.alignment), 1);
            const ta = layout.checkedAlignUp(1, a);
            const sz_opt = if (ta) |t| std.math.add(u64, t, payload) catch null else null;
            const total_opt = if (sz_opt) |sz| layout.checkedAlignUp(sz, a) else null;
            const ovf = ok_t.info.overflowed or err_t.overflowed or total_opt == null;
            return .{
                .info = .{
                    .byte_size = if (ovf) std.math.maxInt(u64) else total_opt.?,
                    .alignment = a,
                    .kind = .scalar,
                    .type_name = "Result",
                    .overflowed = ovf,
                },
                .next_idx = k,
            };
        }
    }

    // Primitive & dimensional types
    const prim = primitiveSizeAlign(word);
    if (prim) |p| {
        return .{
            .info = .{
                .byte_size = p.size,
                .alignment = p.align_bytes,
                .kind = .scalar,
                .type_name = word,
            },
            .next_idx = i + 1,
        };
    }

    // Enum types
    for (enums) |e| {
        if (std.mem.eql(u8, e.name, word)) {
            const sz: u64 = if (e.variant_count <= 256) 1 else 2;
            const al: u32 = @intCast(sz);
            return .{
                .info = .{
                    .byte_size = sz,
                    .alignment = al,
                    .kind = .scalar,
                    .type_name = word,
                },
                .next_idx = i + 1,
            };
        }
    }

    // Fallback: single-byte tag / unknown nominal scalar
    var next_i = i + 1;
    if (next_i < limit and tags[next_i] == .l_paren) {
        next_i = scan.skipBalancedParens(tags, next_i, limit);
    }
    return .{
        .info = .{
            .byte_size = 4,
            .alignment = 4,
            .kind = .scalar,
            .type_name = word,
        },
        .next_idx = next_i,
    };
}

const SizeAlign = struct { size: u64, align_bytes: u32 };

fn primitiveSizeAlign(word: []const u8) ?SizeAlign {
    if (std.mem.eql(u8, word, "unit")) return .{ .size = 0, .align_bytes = 1 };
    if (std.mem.eql(u8, word, "bool") or std.mem.eql(u8, word, "u8") or std.mem.eql(u8, word, "i8")) {
        return .{ .size = 1, .align_bytes = 1 };
    }
    if (std.mem.eql(u8, word, "u16") or std.mem.eql(u8, word, "i16") or std.mem.eql(u8, word, "f16") or std.mem.eql(u8, word, "Frames")) {
        return .{ .size = 2, .align_bytes = 2 };
    }
    if (std.mem.eql(u8, word, "Vec2h")) return .{ .size = 4, .align_bytes = 4 };
    if (std.mem.eql(u8, word, "Vec3h") or std.mem.eql(u8, word, "Vec4h")) return .{ .size = 8, .align_bytes = 8 };
    if (std.mem.eql(u8, word, "u32") or std.mem.eql(u8, word, "i32") or std.mem.eql(u8, word, "f32") or
        std.mem.eql(u8, word, "Px") or std.mem.eql(u8, word, "Ms") or std.mem.eql(u8, word, "Bytes"))
    {
        return .{ .size = 4, .align_bytes = 4 };
    }
    if (std.mem.eql(u8, word, "u64") or std.mem.eql(u8, word, "i64") or std.mem.eql(u8, word, "f64")) {
        return .{ .size = 8, .align_bytes = 8 };
    }
    // Layer-1 value math types (WGSL storage-buffer & WASM SIMD128 zero-copy ABI):
    // - Vec2: 8B  (2 x f32), align 8  — WGSL `vec2<f32>`
    // - Vec3: 16B (3 x f32 + 4B pad), align 16 — WGSL `vec3<f32>` 16B storage-buffer stride
    // - Vec4: 16B (4 x f32), align 16 — WGSL `vec4<f32>` & SIMD128 `v128`
    // - Quat: 16B (4 x f32 unit quaternion), align 16 — SIMD128 `v128` & WGSL `vec4<f32>`
    // - Mat4: 64B (16 x f32 column-major), align 16 — WGSL `mat4x4<f32>`
    // - Aabb: 32B (min: vec3<f32>+pad, max: vec3<f32>+pad), align 16 — 2x SIMD128 / WGSL zero-copy
    if (std.mem.eql(u8, word, "Vec2")) return .{ .size = 8, .align_bytes = 8 };
    if (std.mem.eql(u8, word, "Vec3") or std.mem.eql(u8, word, "Vec4") or std.mem.eql(u8, word, "Quat")) {
        return .{ .size = 16, .align_bytes = 16 };
    }
    if (std.mem.eql(u8, word, "Aabb")) return .{ .size = 32, .align_bytes = 16 };
    if (std.mem.eql(u8, word, "Mat4")) return .{ .size = 64, .align_bytes = 16 };
    return null;
}

pub fn isSlabFieldIndexed(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slab_name: []const u8,
    field_name: []const u8,
) bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        switch (k) {
            .action, .view, .test_block, .fuzz_block, .bench_block => {},
            else => continue,
        }
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;
        if (b_start >= b_end) continue;
        if (bodyIndexesField(source, tokens, b_start, b_end, slab_name, field_name)) return true;
        var pi: usize = decls.items(.name_tok)[di] + 1;
        while (pi < body_starts[di] and tags[pi] != .l_paren) : (pi += 1) {}
        if (pi >= body_starts[di]) continue;
        const rp = scan.findMatchingParen(tags, pi, body_starts[di]) orelse continue;
        var j = pi + 1;
        while (j < rp) : (j += 1) {
            if (!scan.isWordTag(tags[j])) continue;
            const col = scan.skipComments(tags, j + 1, rp);
            if (col >= rp or tags[col] != .colon) continue;
            var t_i = scan.skipComments(tags, col + 1, rp);
            if (t_i < rp and (tags[t_i] == .kw_mut or tags[t_i] == .kw_borrow or tags[t_i] == .kw_consume)) {
                t_i = scan.skipComments(tags, t_i + 1, rp);
            }
            if (t_i < rp and tags[t_i] == .question) t_i = scan.skipComments(tags, t_i + 1, rp);
            if (t_i < rp and tags[t_i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, t_i), slab_name)) {
                const pname = lexer.sliceOf(source, tokens, j);
                if (bodyIndexesField(source, tokens, b_start, b_end, pname, field_name)) return true;
            }
        }
    }
    return false;
}

fn bodyIndexesField(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    obj_name: []const u8,
    field_name: []const u8,
) bool {
    const tags = tokens.items(.tag);
    var i = start;
    while (i + 3 < end) : (i += 1) {
        if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), obj_name)) continue;
        const dot_i = scan.skipComments(tags, i + 1, end);
        if (dot_i >= end or tags[dot_i] != .dot) continue;
        const f_i = scan.skipComments(tags, dot_i + 1, end);
        if (f_i >= end or !scan.isWordTag(tags[f_i])) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, f_i), field_name)) continue;
        const lb_i = scan.skipComments(tags, f_i + 1, end);
        if (lb_i < end and tags[lb_i] == .l_bracket) return true;
    }
    return false;
}
