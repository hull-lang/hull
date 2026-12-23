//! Parser and strict validator for `@tune` and `@tune(key: [v1, v2, ...], ...)` attributes.
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig`.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const ParseResult = ast.ParseResult;

pub const MAX_TILE: u32 = 1 << 24;
pub const MIN_NONZERO_TILE: u32 = 16;
pub const MAX_WORKGROUP: u32 = 256;

const TUNE_TIP = "Write `@tune`, `@tune(tile: [256, 512, 0], unroll: [1, 2, 4])` on CPU `action`/`fn`, or `@tune(workgroup: [64, 128, 256], items: [1, 2, 4], vec: [1, 4])` on `@compute fn`.";

pub const TuneSpec = struct {
    has_tune: bool = false,
    tiles: [8]u32 = @splat(0),
    tiles_len: u8 = 0,
    unrolls: [3]u8 = @splat(0),
    unrolls_len: u8 = 0,
    workgroups: [8]u32 = @splat(0),
    workgroups_len: u8 = 0,
    items: [4]u8 = @splat(0),
    items_len: u8 = 0,
    vecs: [2]u8 = @splat(0),
    vecs_len: u8 = 0,

    pub fn tileSlice(self: *const TuneSpec) []const u32 {
        return self.tiles[0..self.tiles_len];
    }
    pub fn unrollSlice(self: *const TuneSpec) []const u8 {
        return self.unrolls[0..self.unrolls_len];
    }
    pub fn workgroupSlice(self: *const TuneSpec) []const u32 {
        return self.workgroups[0..self.workgroups_len];
    }
    pub fn itemSlice(self: *const TuneSpec) []const u8 {
        return self.items[0..self.items_len];
    }
    pub fn vecSlice(self: *const TuneSpec) []const u8 {
        return self.vecs[0..self.vecs_len];
    }
    pub fn hasCpuKeys(self: TuneSpec) bool {
        return self.tiles_len > 0 or self.unrolls_len > 0;
    }
    pub fn hasGpuKeys(self: TuneSpec) bool {
        return self.workgroups_len > 0 or self.items_len > 0 or self.vecs_len > 0;
    }
};

pub fn isTuneAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and
        std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@tune");
}

fn skipComments(tags: []const Tag, start: usize) usize {
    var i = start;
    while (i < tags.len and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn consumeBalanced(tags: []const Tag, start: usize, open: Tag, close: Tag) ?u32 {
    if (start >= tags.len or tags[start] != open) return null;
    var depth: usize = 0;
    var i = start;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == open) depth += 1 else if (tags[i] == close) {
            depth -= 1;
            if (depth == 0) return @intCast(i + 1);
        }
    }
    return null;
}

pub fn emitTuneDiag(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    bs: u32,
    be: u32,
    msg: []const u8,
    ce: []const u8,
    tip: []const u8,
) !void {
    const lc = lexer.lineCol(source, bs);
    try result.diagnostics.append(gpa, .{
        .code = "E_TUNE_SYNTAX",
        .message = msg,
        .counterexample = ce,
        .tip = tip,
        .byte_start = bs,
        .byte_end = be,
        .line = lc.line,
        .col = lc.col,
        .fix = null,
    });
}

fn parseDecimalU32(raw: []const u8) ?u32 {
    if (std.mem.indexOfNone(u8, raw, "0123456789_") != null) return null;
    return ast.parseUnsignedStripUnderscore(raw);
}

const TuneKey = enum { tile, unroll, workgroup, items, vec };

fn parseKey(name: []const u8) ?TuneKey {
    if (std.mem.eql(u8, name, "tile")) return .tile;
    if (std.mem.eql(u8, name, "unroll")) return .unroll;
    if (std.mem.eql(u8, name, "workgroup")) return .workgroup;
    if (std.mem.eql(u8, name, "items")) return .items;
    if (std.mem.eql(u8, name, "vec")) return .vec;
    return null;
}

fn pushUniqueU32(buf: []u32, len: *u8, v: u32) enum { ok, dup, full } {
    for (buf[0..len.*]) |existing| if (existing == v) return .dup;
    if (len.* >= buf.len) return .full;
    buf[len.*] = v;
    len.* += 1;
    return .ok;
}

fn pushUniqueU8(buf: []u8, len: *u8, v: u8) enum { ok, dup, full } {
    for (buf[0..len.*]) |existing| if (existing == v) return .dup;
    if (len.* >= buf.len) return .full;
    buf[len.*] = v;
    len.* += 1;
    return .ok;
}

fn validateAndAppend(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    key: TuneKey,
    spec: *TuneSpec,
    bs: u32,
    be: u32,
    raw: []const u8,
) !bool {
    const val = parseDecimalU32(raw) orelse {
        try emitTuneDiag(gpa, result, source, bs, be, "invalid integer literal in `@tune` value list", raw, TUNE_TIP);
        return false;
    };
    switch (key) {
        .tile => {
            if (val != 0 and (val < MIN_NONZERO_TILE or val > MAX_TILE)) {
                try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `tile` value must be `0` or between 16 and 16777216", raw, "Use `0` (untiled) or a tile size >= 16, e.g. `tile: [256, 512, 0]`.");
                return false;
            }
            switch (pushUniqueU32(&spec.tiles, &spec.tiles_len, val)) {
                .ok => return true,
                .dup => {
                    try emitTuneDiag(gpa, result, source, bs, be, "duplicate value in `@tune` `tile` list", raw, "Remove the duplicate tile value.");
                    return false;
                },
                .full => {
                    try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `tile` list supports at most 8 values", raw, "Keep at most 8 candidate tile sizes.");
                    return false;
                },
            }
        },
        .unroll => {
            if (val != 1 and val != 2 and val != 4) {
                try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `unroll` value must be `1`, `2`, or `4`", raw, "Use a subset of `[1, 2, 4]`.");
                return false;
            }
            switch (pushUniqueU8(&spec.unrolls, &spec.unrolls_len, @intCast(val))) {
                .ok => return true,
                .dup => {
                    try emitTuneDiag(gpa, result, source, bs, be, "duplicate value in `@tune` `unroll` list", raw, "Remove the duplicate unroll factor.");
                    return false;
                },
                .full => unreachable,
            }
        },
        .workgroup => {
            if (val < 1 or val > MAX_WORKGROUP or !std.math.isPowerOfTwo(val)) {
                try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `workgroup` value must be a power of 2 between 1 and 256", raw, "Use powers of 2 within WebGPU Core limit (<= 256), e.g. `workgroup: [64, 128, 256]`.");
                return false;
            }
            switch (pushUniqueU32(&spec.workgroups, &spec.workgroups_len, val)) {
                .ok => return true,
                .dup => {
                    try emitTuneDiag(gpa, result, source, bs, be, "duplicate value in `@tune` `workgroup` list", raw, "Remove the duplicate workgroup size.");
                    return false;
                },
                .full => {
                    try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `workgroup` list supports at most 8 values", raw, "Keep at most 8 candidate workgroup sizes.");
                    return false;
                },
            }
        },
        .items => {
            if (val != 1 and val != 2 and val != 4 and val != 8) {
                try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `items` value must be `1`, `2`, `4`, or `8`", raw, "Use a subset of `[1, 2, 4, 8]`.");
                return false;
            }
            switch (pushUniqueU8(&spec.items, &spec.items_len, @intCast(val))) {
                .ok => return true,
                .dup => {
                    try emitTuneDiag(gpa, result, source, bs, be, "duplicate value in `@tune` `items` list", raw, "Remove the duplicate items-per-thread count.");
                    return false;
                },
                .full => unreachable,
            }
        },
        .vec => {
            if (val != 1 and val != 4) {
                try emitTuneDiag(gpa, result, source, bs, be, "`@tune` `vec` value must be `1` or `4`", raw, "Use `[1]`, `[4]`, or `[1, 4]`.");
                return false;
            }
            switch (pushUniqueU8(&spec.vecs, &spec.vecs_len, @intCast(val))) {
                .ok => return true,
                .dup => {
                    try emitTuneDiag(gpa, result, source, bs, be, "duplicate value in `@tune` `vec` list", raw, "Remove the duplicate vectorization width.");
                    return false;
                },
                .full => unreachable,
            }
        },
    }
}

/// Parses `@tune(...)` arguments starting at the `(` token index. Returns token index after `)`.
pub fn parseTuneArgs(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    lp_idx: usize,
    spec: *TuneSpec,
) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const after_rp: usize = consumeBalanced(tags, lp_idx, .l_paren, .r_paren) orelse {
        try emitTuneDiag(gpa, result, source, starts[lp_idx], starts[lp_idx] + 1, "unclosed `(` in `@tune(...)` attribute", "", TUNE_TIP);
        return lp_idx + 1;
    };
    const rp_idx = after_rp - 1;
    const args_end = starts[rp_idx] + 1;

    var cur = skipComments(tags, lp_idx + 1);
    if (cur >= rp_idx) {
        try emitTuneDiag(gpa, result, source, starts[lp_idx], args_end, "`@tune(...)` cannot be empty; specify keys or use bare `@tune`", "", TUNE_TIP);
        return after_rp;
    }

    var seen_keys: u8 = 0;
    while (cur < rp_idx) {
        if (tags[cur] != .ident) {
            const bs = starts[cur];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[cur], bs));
            try emitTuneDiag(gpa, result, source, bs, be, "expected key name in `@tune(...)`", lexer.sliceOf(source, tokens, cur), TUNE_TIP);
            return after_rp;
        }
        const key_raw = lexer.sliceOf(source, tokens, cur);
        const key_bs = starts[cur];
        const key_be: u32 = @intCast(lexer.tokenEnd(source, .ident, key_bs));
        const key = parseKey(key_raw) orelse {
            try emitTuneDiag(gpa, result, source, key_bs, key_be, "unknown key in `@tune(...)`", key_raw, "Allowed keys are `tile`, `unroll` (CPU), or `workgroup`, `items`, `vec` (GPU `@compute`).");
            return after_rp;
        };
        const bit: u8 = @as(u8, 1) << @intFromEnum(key);
        if ((seen_keys & bit) != 0) {
            try emitTuneDiag(gpa, result, source, key_bs, key_be, "duplicate key in `@tune(...)`", key_raw, "Specify each tuning key at most once.");
            return after_rp;
        }
        seen_keys |= bit;

        cur = skipComments(tags, cur + 1);
        if (cur >= rp_idx or tags[cur] != .colon) {
            try emitTuneDiag(gpa, result, source, key_bs, key_be, "expected `:` after `@tune` key", key_raw, TUNE_TIP);
            return after_rp;
        }
        cur = skipComments(tags, cur + 1);
        if (cur >= rp_idx or tags[cur] != .l_bracket) {
            const bs = starts[@min(cur, starts.len - 1)];
            try emitTuneDiag(gpa, result, source, bs, @min(bs + 1, @as(u32, @intCast(source.len))), "expected `[...]` array after `@tune` key", key_raw, TUNE_TIP);
            return after_rp;
        }
        const lb_idx = cur;
        const after_rb: usize = consumeBalanced(tags, lb_idx, .l_bracket, .r_bracket) orelse {
            try emitTuneDiag(gpa, result, source, starts[lb_idx], starts[lb_idx] + 1, "unclosed `[` in `@tune(...)` array", "", TUNE_TIP);
            return after_rp;
        };
        if (after_rb > rp_idx) {
            try emitTuneDiag(gpa, result, source, starts[lb_idx], args_end, "unclosed `[` inside `@tune(...)`", "", TUNE_TIP);
            return after_rp;
        }
        const rb_idx = after_rb - 1;
        var elem = skipComments(tags, lb_idx + 1);
        if (elem >= rb_idx) {
            try emitTuneDiag(gpa, result, source, starts[lb_idx], starts[rb_idx] + 1, "`@tune` value list cannot be empty", key_raw, TUNE_TIP);
            return after_rp;
        }
        var count: usize = 0;
        while (elem < rb_idx) {
            if (tags[elem] != .number) {
                const bs = starts[elem];
                const be: u32 = @intCast(lexer.tokenEnd(source, tags[elem], bs));
                try emitTuneDiag(gpa, result, source, bs, be, "expected non-negative integer in `@tune` array", lexer.sliceOf(source, tokens, elem), TUNE_TIP);
                return after_rp;
            }
            const raw_num = lexer.sliceOf(source, tokens, elem);
            const n_bs = starts[elem];
            const n_be: u32 = @intCast(lexer.tokenEnd(source, .number, n_bs));
            if (!try validateAndAppend(gpa, result, source, key, spec, n_bs, n_be, raw_num)) return after_rp;
            count += 1;
            elem = skipComments(tags, elem + 1);
            if (elem == rb_idx) break;
            if (tags[elem] != .comma) {
                const bs = starts[elem];
                const be: u32 = @intCast(lexer.tokenEnd(source, tags[elem], bs));
                try emitTuneDiag(gpa, result, source, bs, be, "expected `,` or `]` in `@tune` array", lexer.sliceOf(source, tokens, elem), TUNE_TIP);
                return after_rp;
            }
            elem = skipComments(tags, elem + 1);
            if (elem == rb_idx) break;
        }
        if (count == 0) {
            try emitTuneDiag(gpa, result, source, starts[lb_idx], starts[rb_idx] + 1, "`@tune` value list cannot be empty", key_raw, TUNE_TIP);
            return after_rp;
        }
        cur = skipComments(tags, after_rb);
        if (cur == rp_idx) break;
        if (tags[cur] != .comma) {
            const bs = starts[cur];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[cur], bs));
            try emitTuneDiag(gpa, result, source, bs, be, "expected `,` or `)` after `@tune` entry", lexer.sliceOf(source, tokens, cur), TUNE_TIP);
            return after_rp;
        }
        cur = skipComments(tags, cur + 1);
        if (cur == rp_idx) break;
    }
    return after_rp;
}
