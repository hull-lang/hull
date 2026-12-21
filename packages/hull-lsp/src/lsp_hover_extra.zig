//! Extended M40 `hull-lsp` hover intelligence:
//! - Dimensional `@unit(...)` SoA column hover (unit, exact type, byte offset, zero-cost erasure)
//! - Rich `machine` & state hover (initial, transitions, `@terminal` states, `@never(...)` invariants)
//! - `@crdt(lww)` sync-mode guidance hover
//! - `@embed("path")` compile-time file embedding & path-traversal security hover

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

const UnitAnn = struct { unit_name: []const u8, start_tok: usize, end_tok: usize, next: usize };
const TransInfo = struct { from: []const u8, event: []const u8, to: []const u8, action: []const u8 };
const StateInfo = struct { name: []const u8, is_terminal: bool };

fn isWord(tag: Tag) bool {
    return tag == .ident or (@intFromEnum(tag) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(tag) <= @intFromEnum(Tag.kw_none));
}

fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn findCloseBrace(tags: []const Tag, open_idx: usize, limit: usize) usize {
    var depth: usize = 0;
    for (open_idx..limit) |i| {
        if (tags[i] == .l_brace) depth += 1 else if (tags[i] == .r_brace) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return limit;
}

fn findCloseParen(tags: []const Tag, open_idx: usize, limit: usize) ?usize {
    var depth: usize = 0;
    for (open_idx..limit) |i| {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn parseUnitAnn(src: []const u8, tokens: *const TokenList, idx: usize, limit: usize) ?UnitAnn {
    const tags = tokens.items(.tag);
    if (idx >= limit or tags[idx] != .annotation or !std.mem.eql(u8, lexer.sliceOf(src, tokens, idx), "@unit")) return null;
    const lp = skipComments(tags, idx + 1, limit);
    if (lp >= limit or tags[lp] != .l_paren) return null;
    const ni = skipComments(tags, lp + 1, limit);
    if (ni >= limit or !isWord(tags[ni])) return null;
    const rp = findCloseParen(tags, lp, limit) orelse return null;
    return .{ .unit_name = lexer.sliceOf(src, tokens, ni), .start_tok = idx, .end_tok = rp, .next = rp + 1 };
}

fn scanSlabUnits(
    src: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    want_field: ?[]const u8,
    want_tok: ?usize,
) ?struct { field: []const u8, unit: []const u8 } {
    const tags = tokens.items(.tag);
    var i = start;
    var pending: ?UnitAnn = null;
    while (i < limit) {
        if (tags[i] == .comment or tags[i] == .comma) {
            pending = null;
            i += 1;
            continue;
        }
        if (parseUnitAnn(src, tokens, i, limit)) |ann| {
            pending = ann;
            i = ann.next;
            continue;
        }
        const col = skipComments(tags, i + 1, limit);
        if (!isWord(tags[i]) or col >= limit or tags[col] != .colon) {
            pending = null;
            i += 1;
            continue;
        }
        var found: ?UnitAnn = pending;
        pending = null;
        var j = skipComments(tags, col + 1, limit);
        var d: usize = 0;
        while (j < limit) {
            if (d == 0 and j > col + 1 and lexer.hasNewlineBetween(src, tokens, j - 1, j)) break;
            if (tags[j] == .comma and d == 0) {
                j += 1;
                break;
            }
            if (tags[j] == .l_paren or tags[j] == .l_bracket) {
                d += 1;
                j += 1;
                continue;
            }
            if (tags[j] == .r_paren or tags[j] == .r_bracket) {
                d -|= 1;
                j += 1;
                continue;
            }
            if (d == 0) {
                if (parseUnitAnn(src, tokens, j, limit)) |ann| {
                    found = ann;
                    j = ann.next;
                    continue;
                }
            }
            j += 1;
        }
        const fname = lexer.sliceOf(src, tokens, i);
        if (found) |ann| {
            if (want_field) |wf| if (std.mem.eql(u8, fname, wf)) return .{ .field = fname, .unit = ann.unit_name };
            if (want_tok) |wt| if (wt >= ann.start_tok and wt <= ann.end_tok) return .{ .field = fname, .unit = ann.unit_name };
        }
        i = j;
    }
    return null;
}

pub fn lookupFieldUnit(src: []const u8, unit: *const syntax.ParsedUnit, table_name: []const u8, field_name: []const u8) ?[]const u8 {
    const d = &unit.parse.decls;
    for (d.items(.kind), d.items(.name_id), d.items(.body_start_tok), d.items(.end_tok)) |k, nid, bs, et| {
        if (k != .hull or !std.mem.eql(u8, unit.pool.slice(nid), table_name)) continue;
        if (scanSlabUnits(src, &unit.tokens, bs + 1, et -| 1, field_name, null)) |hit| return hit.unit;
    }
    return null;
}

pub fn formatColHoverRich(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    slab: *const verify_mod.layout.SlabLayout,
    f: *const verify_mod.layout.FieldLayout,
) ![]u8 {
    const col_type = if (f.kind == .column)
        try std.fmt.allocPrint(gpa, "[{d}]{s}", .{ f.elem_count, f.type_name })
    else
        try gpa.dupe(u8, f.type_name);
    defer gpa.free(col_type);

    try out.print(gpa, "**slab column** `{s}.{s}`\n- Type: `{s}` · Offset: `{d}B` · Size: `{d}B` · Alignment: `{d}B`", .{
        slab.name, f.name, col_type, f.offset, f.byte_size, f.alignment,
    });
    if (lookupFieldUnit(src, unit, slab.name, f.name)) |u| {
        try out.print(gpa, "\n- Dimensional Unit: `@unit({s})` · Zero-cost erased at compile time (`0B` runtime overhead)", .{u});
    }
    try out.print(gpa, "\n- Table: `{s}[{d}, {s}]` · SoA Slab: `{d}B`", .{
        slab.name, slab.capacity, @tagName(slab.policy), slab.hull_bytes,
    });
    return out.toOwnedSlice(gpa);
}

pub fn tryCrdtHover(gpa: std.mem.Allocator, src: []const u8, tokens: *const TokenList, tok_idx: usize) !?[]u8 {
    const tags = tokens.items(.tag);
    var ann_i: ?usize = null;
    const back = @min(tok_idx, 3);
    var step: usize = 0;
    while (step <= back) : (step += 1) {
        const cand = tok_idx - step;
        if (tags[cand] == .annotation and std.mem.eql(u8, lexer.sliceOf(src, tokens, cand), "@crdt")) {
            if (cand + 3 < tags.len and tags[cand + 1] == .l_paren and tags[cand + 2] == .ident and tags[cand + 3] == .r_paren and
                std.mem.eql(u8, lexer.sliceOf(src, tokens, cand + 2), "lww") and tok_idx <= cand + 3)
            {
                ann_i = cand;
                break;
            }
        }
    }
    if (ann_i == null) return null;
    return try gpa.dupe(
        u8,
        "**Sync Mode** `@crdt(lww)` (Mode 2: Last-Write-Wins CRDT)\n" ++
            "- Intended for: ephemeral presence, cursors, selections, and independent per-cell telemetry.\n" ++
            "- Forbidden on: tables participating in a `machine`, declaring multi-column `invariant`s, or mutated by `requires`/`ensures` actions (`E_SYNC_CRDT_INVARIANT`).\n" ++
            "- Alternative: Remove `@crdt(lww)` to use **Mode 1 authoritative rebase** (preserves cross-column invariants and machine transitions).",
    );
}

pub fn tryEmbedHover(gpa: std.mem.Allocator, src: []const u8, tokens: *const TokenList, tok_idx: usize) !?[]u8 {
    const tags = tokens.items(.tag);
    var step: usize = 0;
    while (step <= @min(tok_idx, 5)) : (step += 1) {
        const cand = tok_idx - step;
        if (tags[cand] != .annotation or !std.mem.eql(u8, lexer.sliceOf(src, tokens, cand), "@embed")) continue;
        const lp = skipComments(tags, cand + 1, tags.len);
        const rp = if (lp < tags.len and tags[lp] == .l_paren) findCloseParen(tags, lp, tags.len) else null;
        if (tok_idx > (rp orelse cand)) continue;
        const si = if (rp != null) skipComments(tags, lp + 1, rp.?) else tags.len;
        const raw = if (rp != null and si < rp.? and tags[si] == .string) lexer.sliceOf(src, tokens, si) else "";
        const path = if (raw.len >= 2) raw[1 .. raw.len - 1] else "relative/path";
        return try std.fmt.allocPrint(gpa, "**Compile-Time Embed** `@embed(\"{s}\")`\n- **Compile-time file embedding:** Expands `{s}` into an escaped Slab string literal at compile time (zero runtime I/O; tracked via SHA-256 for `hull dev` and `hull lock`).\n- **Relative path resolution:** Resolved relative to the current `.hull` file's directory.\n- **Path-traversal security (`E_EMBED_PATH`):** Confined inside the workspace/package root; rejects absolute paths, `..` or symlink escapes outside root, backslashes, and NUL bytes.", .{ path, path });
    }
    return null;
}

pub fn tryUnitAnnotationHover(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    tok_idx: usize,
) !?[]u8 {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var hit_ann: ?UnitAnn = null;
    const back = @min(tok_idx, 3);
    var step: usize = 0;
    while (step <= back) : (step += 1) {
        const cand = tok_idx - step;
        if (parseUnitAnn(src, tokens, cand, tags.len)) |ann| {
            if (tok_idx >= ann.start_tok and tok_idx <= ann.end_tok) {
                hit_ann = ann;
                break;
            }
        }
    }
    const ann = hit_ann orelse return null;
    const d = &unit.parse.decls;
    for (d.items(.kind), d.items(.name_id), d.items(.start_tok), d.items(.body_start_tok), d.items(.end_tok)) |k, nid, st, bs, et| {
        if (k != .hull or tok_idx < st or tok_idx >= et) continue;
        const tname = unit.pool.slice(nid);
        if (scanSlabUnits(src, tokens, bs + 1, et -| 1, null, tok_idx)) |fu| {
            for (vrep.slabs.items) |*slab| if (std.mem.eql(u8, slab.name, tname)) {
                if (slab.findField(fu.field)) |f| {
                    var out: std.ArrayList(u8) = .empty;
                    errdefer out.deinit(gpa);
                    return try formatColHoverRich(gpa, &out, src, unit, slab, f);
                }
            };
        }
    }
    return try std.fmt.allocPrint(
        gpa,
        "**Dimensional Unit** `@unit({s})`\n- Compile-time dimensional tag verified by `E_UNIT_MISMATCH`.\n- Zero-cost erased at compile time (`0B` runtime overhead).",
        .{ann.unit_name},
    );
}

pub fn findMachineDeclByName(unit: *const syntax.ParsedUnit, name: []const u8) ?usize {
    const d = &unit.parse.decls;
    for (d.items(.kind), d.items(.name_id), 0..) |k, nid, di| {
        if (k == .machine and std.mem.eql(u8, unit.pool.slice(nid), name)) return di;
    }
    return null;
}

pub fn machineHasState(src: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, state_name: []const u8) bool {
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    const bs: usize = d.items(.body_start_tok)[decl_idx] + 1;
    const be: usize = d.items(.end_tok)[decl_idx] -| 1;
    var i = bs;
    while (i < be) : (i += 1) {
        if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(src, tokens, i), "state")) {
            const ni = skipComments(tags, i + 1, be);
            if (ni < be and isWord(tags[ni]) and std.mem.eql(u8, lexer.sliceOf(src, tokens, ni), state_name)) return true;
        }
    }
    return false;
}

pub fn findMachineForState(src: []const u8, unit: *const syntax.ParsedUnit, state_name: []const u8) ?usize {
    for (unit.parse.decls.items(.kind), 0..) |k, di| {
        if (k == .machine and machineHasState(src, unit, di, state_name)) return di;
    }
    return null;
}

fn collectCommentNevers(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList([]const u8)) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, "never(")) |idx| {
        pos = idx + 6;
        if (idx > 0 and (std.ascii.isAlphanumeric(text[idx - 1]) or text[idx - 1] == '_')) continue;
        const close = std.mem.indexOfScalarPos(u8, text, pos, ')') orelse break;
        const inner = std.mem.trim(u8, text[pos..close], " \t");
        pos = close + 1;
        if (inner.len > 0) try out.append(gpa, inner);
    }
}

pub fn formatMachineRichHover(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    focus_state: ?[]const u8,
) !void {
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const name = unit.pool.slice(d.items(.name_id)[decl_idx]);
    const st_tok: usize = d.items(.start_tok)[decl_idx];
    const bs: usize = d.items(.body_start_tok)[decl_idx] + 1;
    const be: usize = @min(@as(usize, d.items(.end_tok)[decl_idx]) -| 1, tags.len);

    var initial: []const u8 = "?";
    var states: std.ArrayList(StateInfo) = .empty;
    defer states.deinit(gpa);
    var transitions: std.ArrayList(TransInfo) = .empty;
    defer transitions.deinit(gpa);
    var nevers: std.ArrayList([]const u8) = .empty;
    defer nevers.deinit(gpa);
    var effects: std.ArrayList([]const u8) = .empty;
    defer effects.deinit(gpa);

    var pre = st_tok;
    while (pre > 0 and tags[pre - 1] == .comment) : (pre -= 1) try collectCommentNevers(gpa, lexer.sliceOf(src, tokens, pre - 1), &nevers);

    var i = bs;
    while (i < be) {
        if (tags[i] == .comment) {
            try collectCommentNevers(gpa, lexer.sliceOf(src, tokens, i), &nevers);
            i += 1;
            continue;
        }
        const w = lexer.sliceOf(src, tokens, i);
        if ((tags[i] == .annotation and std.mem.eql(u8, w, "@never")) or (tags[i] == .ident and std.mem.eql(u8, w, "never"))) {
            const lp = skipComments(tags, i + 1, be);
            if (lp < be and tags[lp] == .l_paren) if (findCloseParen(tags, lp, be)) |rp| {
                const inner = std.mem.trim(u8, src[starts[lp] + 1 .. starts[rp]], " \t\r\n");
                if (inner.len > 0) try nevers.append(gpa, inner);
                i = rp + 1;
                continue;
            };
        }
        if (tags[i] == .ident and std.mem.eql(u8, w, "initial")) {
            const c = skipComments(tags, i + 1, be);
            const v = if (c < be and tags[c] == .colon) skipComments(tags, c + 1, be) else be;
            if (v < be and isWord(tags[v])) {
                initial = lexer.sliceOf(src, tokens, v);
                i = v + 1;
                continue;
            }
        }
        var is_term = false;
        var sk = i;
        if ((tags[i] == .annotation and std.mem.eql(u8, w, "@terminal")) or (tags[i] == .ident and std.mem.eql(u8, w, "terminal"))) {
            const nxt = skipComments(tags, i + 1, be);
            if (nxt < be and tags[nxt] == .ident and std.mem.eql(u8, lexer.sliceOf(src, tokens, nxt), "state")) {
                is_term = true;
                sk = nxt;
            }
        }
        if (tags[sk] == .ident and std.mem.eql(u8, lexer.sliceOf(src, tokens, sk), "state")) {
            const ni = skipComments(tags, sk + 1, be);
            if (ni < be and isWord(tags[ni])) {
                const sname = lexer.sliceOf(src, tokens, ni);
                var cur = skipComments(tags, ni + 1, be);
                if (cur < be and tags[cur] == .annotation and std.mem.eql(u8, lexer.sliceOf(src, tokens, cur), "@terminal")) {
                    is_term = true;
                    cur = skipComments(tags, cur + 1, be);
                }
                if (cur < be and tags[cur] == .l_brace) {
                    const rb = findCloseBrace(tags, cur, be);
                    var j = cur + 1;
                    while (j < rb) : (j += 1) {
                        if (tags[j] == .comment) {
                            try collectCommentNevers(gpa, lexer.sliceOf(src, tokens, j), &nevers);
                            continue;
                        }
                        if (tags[j] == .annotation and std.mem.eql(u8, lexer.sliceOf(src, tokens, j), "@terminal")) {
                            is_term = true;
                        } else if (tags[j] == .kw_on) {
                            const ev_i = skipComments(tags, j + 1, rb);
                            const arr_i = if (ev_i < rb and isWord(tags[ev_i])) skipComments(tags, ev_i + 1, rb) else rb;
                            const tgt_i = if (arr_i < rb and tags[arr_i] == .arrow) skipComments(tags, arr_i + 1, rb) else rb;
                            if (tgt_i < rb and isWord(tags[tgt_i])) {
                                var act: []const u8 = "";
                                const do_i = skipComments(tags, tgt_i + 1, rb);
                                if (do_i < rb and !lexer.hasNewlineBetween(src, tokens, tgt_i, do_i) and tags[do_i] == .ident and std.mem.eql(u8, lexer.sliceOf(src, tokens, do_i), "do")) {
                                    const ai = skipComments(tags, do_i + 1, rb);
                                    if (ai < rb and isWord(tags[ai])) {
                                        act = lexer.sliceOf(src, tokens, ai);
                                        try effects.append(gpa, act);
                                    }
                                }
                                try transitions.append(gpa, .{ .from = sname, .event = lexer.sliceOf(src, tokens, ev_i), .to = lexer.sliceOf(src, tokens, tgt_i), .action = act });
                            }
                        } else if (tags[j] == .ident) {
                            const sw = lexer.sliceOf(src, tokens, j);
                            if ((std.mem.eql(u8, sw, "entry") or std.mem.eql(u8, sw, "exit")) and j + 2 < rb and tags[j + 1] == .colon) {
                                try effects.append(gpa, lexer.sliceOf(src, tokens, j + 2));
                            }
                        }
                    }
                    try states.append(gpa, .{ .name = sname, .is_terminal = is_term });
                    i = rb + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    if (focus_state) |fs| {
        try out.print(gpa, "**machine state** `{s}.{s}` (in `machine {s}`)", .{ name, fs, name });
    } else {
        try out.print(gpa, "**machine** `machine {s}`", .{name});
    }
    try out.print(gpa, "\n- Initial: `{s}` · States: `", .{initial});
    for (states.items, 0..) |s, idx| {
        if (idx > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, s.name);
        if (s.is_terminal) try out.appendSlice(gpa, " (@terminal)");
    }
    try out.appendSlice(gpa, "`\n- Terminal states: `");
    var t_cnt: usize = 0;
    for (states.items) |s| if (s.is_terminal) {
        if (t_cnt > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, s.name);
        t_cnt += 1;
    };
    if (t_cnt == 0) try out.appendSlice(gpa, "none");
    try out.appendSlice(gpa, "`\n- Transitions:");
    if (transitions.items.len == 0) {
        try out.appendSlice(gpa, " `none`");
    } else for (transitions.items) |tr| {
        try out.print(gpa, "\n  - `{s}`: `on {s} -> {s}`", .{ tr.from, tr.event, tr.to });
        if (tr.action.len > 0) try out.print(gpa, " (`do {s}`)", .{tr.action});
    }
    if (nevers.items.len > 0) {
        try out.appendSlice(gpa, "\n- Safety invariants: ");
        for (nevers.items, 0..) |nv, idx| {
            if (idx > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "`@never({s})`", .{nv});
        }
    }
    try out.appendSlice(gpa, "\n- Effects: `");
    if (effects.items.len == 0) try out.appendSlice(gpa, "pure state transitions") else for (effects.items, 0..) |ef, idx| {
        if (idx > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, ef);
    }
    try out.append(gpa, '`');
}
