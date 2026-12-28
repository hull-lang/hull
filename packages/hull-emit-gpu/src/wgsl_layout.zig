//! Pure Layer 1 WGSL Tokenizer & Uniform/Storage Type Layout Engine (`wgsl_layout.zig`).
//! Imported by `wgsl_check.zig`. Verifies WGSL alignment rules (`f32`/`i32`/`u32` 4B,
//! `vec2` 8B, `vec3` 12B size / 16B align, `vec4` 16B, `mat4x4` 64B/16B, uniform array
//! 16-byte element stride, and nested struct 16-byte alignment constraints).

const std = @import("std");

pub const Loc = struct {
    offset: usize,
    line: u32,
    col: u32,
};

pub const TokKind = enum {
    ident, number, at, l_brace, r_brace, l_paren, r_paren,
    l_bracket, r_bracket, lt, gt, colon, semi, comma, eq, punct,
};

pub const Token = struct {
    kind: TokKind,
    text: []const u8,
    offset: usize,
    line: u32,
    col: u32,

    pub fn loc(self: Token) Loc {
        return .{ .offset = self.offset, .line = self.line, .col = self.col };
    }
};

pub const TypeLayout = struct {
    size: u32,
    align_bytes: u32,
    is_runtime_array: bool = false,
    is_array: bool = false,
    elem_stride: u32 = 0,
    struct_name: []const u8 = "",
};

pub const MemberInfo = struct {
    name: []const u8,
    type_str: []const u8,
    offset: u32,
    align_attr: ?u32,
    loc: Loc,
};

pub const StructInfo = struct {
    name: []const u8,
    size: u32,
    align_bytes: u32,
    has_runtime_array: bool,
    members: []MemberInfo,
};

pub fn roundUp(align_b: u32, val: u32) u32 {
    if (align_b <= 1) return val;
    return ((val + align_b - 1) / align_b) * align_b;
}

pub fn isPow2(v: u32) bool {
    return v > 0 and (v & (v - 1)) == 0;
}

pub fn tokenize(gpa: std.mem.Allocator, src: []const u8) ![]Token {
    var list: std.ArrayList(Token) = .empty;
    errdefer list.deinit(gpa);
    var i: usize = 0;
    var line: u32 = 1;
    var col: u32 = 1;
    while (i < src.len) {
        const c = src[i];
        if (c == '\n') {
            line += 1;
            col = 1;
            i += 1;
            continue;
        }
        if (std.ascii.isWhitespace(c)) {
            col += 1;
            i += 1;
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            i += 2;
            col += 2;
            while (i < src.len and src[i] != '\n') : (i += 1) col += 1;
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            i += 2;
            col += 2;
            var depth: u32 = 1;
            while (i < src.len and depth > 0) {
                if (src[i] == '/' and i + 1 < src.len and src[i + 1] == '*') {
                    depth += 1;
                    i += 2;
                    col += 2;
                    continue;
                }
                if (src[i] == '*' and i + 1 < src.len and src[i + 1] == '/') {
                    depth -= 1;
                    i += 2;
                    col += 2;
                    continue;
                }
                if (src[i] == '\n') {
                    line += 1;
                    col = 1;
                    i += 1;
                } else {
                    col += 1;
                    i += 1;
                }
            }
            continue;
        }
        const st = i;
        const sc = col;
        if (std.ascii.isAlphabetic(c) or c == '_') {
            while (i < src.len and (std.ascii.isAlphanumeric(src[i]) or src[i] == '_')) {
                i += 1;
                col += 1;
            }
            try list.append(gpa, .{ .kind = .ident, .text = src[st..i], .offset = st, .line = line, .col = sc });
            continue;
        }
        if (std.ascii.isDigit(c)) {
            while (i < src.len and (std.ascii.isAlphanumeric(src[i]) or src[i] == '.' or src[i] == '_')) {
                i += 1;
                col += 1;
            }
            try list.append(gpa, .{ .kind = .number, .text = src[st..i], .offset = st, .line = line, .col = sc });
            continue;
        }
        const kind: TokKind = switch (c) {
            '@' => .at, '{' => .l_brace, '}' => .r_brace, '(' => .l_paren, ')' => .r_paren,
            '[' => .l_bracket, ']' => .r_bracket, '<' => .lt, '>' => .gt, ':' => .colon,
            ';' => .semi, ',' => .comma, '=' => .eq, else => .punct,
        };
        i += 1;
        col += 1;
        try list.append(gpa, .{ .kind = kind, .text = src[st..i], .offset = st, .line = line, .col = sc });
    }
    return list.toOwnedSlice(gpa);
}

pub fn findClose(toks: []const Token, open_idx: usize, open_k: TokKind, close_k: TokKind) ?usize {
    var depth: usize = 0;
    var i = open_idx;
    while (i < toks.len) : (i += 1) {
        if (toks[i].kind == open_k) {
            depth += 1;
        } else if (toks[i].kind == close_k) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn parseUintTok(t: Token) ?u32 {
    if (t.kind != .number) return null;
    var s = t.text;
    while (s.len > 0 and (s[s.len - 1] == 'u' or s[s.len - 1] == 'i')) s = s[0 .. s.len - 1];
    return std.fmt.parseInt(u32, s, 0) catch null;
}

pub fn parseSingleUintAttr(toks: []const Token, lp: usize, rp: usize) ?u32 {
    const end = if (rp > lp + 1 and toks[rp - 1].kind == .comma) rp - 1 else rp;
    if (end != lp + 2) return null;
    return parseUintTok(toks[lp + 1]);
}

pub fn collectTopLevelAliases(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    aliases: *std.StringHashMapUnmanaged([]const u8),
) !void {
    var ai: usize = 0;
    var depth: usize = 0;
    while (ai < toks.len) : (ai += 1) {
        if (toks[ai].kind == .l_brace) { depth += 1; continue; }
        if (toks[ai].kind == .r_brace) { if (depth > 0) depth -= 1; continue; }
        if (depth == 0 and toks[ai].kind == .ident and std.mem.eql(u8, toks[ai].text, "alias") and
            ai + 3 < toks.len and toks[ai + 1].kind == .ident and toks[ai + 2].kind == .eq)
        {
            const sp = parseTypeSpan(wgsl, toks, ai + 3);
            if (sp.text.len > 0) try aliases.put(gpa, toks[ai + 1].text, sp.text);
            ai = if (sp.next > ai) sp.next - 1 else ai;
        }
    }
}

pub fn parseTypeSpan(src: []const u8, toks: []const Token, start: usize) struct { text: []const u8, next: usize } {
    if (start >= toks.len or toks[start].kind != .ident) return .{ .text = "", .next = start };
    const off0 = toks[start].offset;
    var i = start + 1;
    if (i < toks.len and toks[i].kind == .lt) {
        var depth: usize = 0;
        while (i < toks.len) : (i += 1) {
            if (toks[i].kind == .lt) {
                depth += 1;
            } else if (toks[i].kind == .gt) {
                depth -= 1;
                if (depth == 0) {
                    i += 1;
                    break;
                }
            }
        }
    }
    const last = toks[i - 1];
    return .{ .text = src[off0 .. last.offset + last.text.len], .next = i };
}

pub fn splitTopComma(s: []const u8) struct { a: []const u8, b: ?[]const u8 } {
    var depth: usize = 0;
    for (s, 0..) |c, idx| {
        if (c == '<' or c == '(') {
            depth += 1;
        } else if (c == '>' or c == ')') {
            if (depth > 0) depth -= 1;
        } else if (c == ',' and depth == 0) {
            return .{
                .a = std.mem.trim(u8, s[0..idx], " \t\r\n"),
                .b = std.mem.trim(u8, s[idx + 1 ..], " \t\r\n"),
            };
        }
    }
    return .{ .a = std.mem.trim(u8, s, " \t\r\n"), .b = null };
}

pub fn resolveTypeLayout(
    raw: []const u8,
    aliases: ?*const std.StringHashMapUnmanaged([]const u8),
    structs: ?*const std.StringHashMapUnmanaged(StructInfo),
) ?TypeLayout {
    return resolveTypeLayoutDepth(raw, aliases, structs, 0);
}

pub fn resolveTypeLayoutDepth(
    raw: []const u8,
    aliases: ?*const std.StringHashMapUnmanaged([]const u8),
    structs: ?*const std.StringHashMapUnmanaged(StructInfo),
    depth: u8,
) ?TypeLayout {
    if (depth > 16) return null;
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return null;
    if (aliases) |am| {
        if (am.get(t)) |target| return resolveTypeLayoutDepth(target, aliases, structs, depth + 1);
    }
    if (std.mem.eql(u8, t, "f32") or std.mem.eql(u8, t, "i32") or std.mem.eql(u8, t, "u32") or
        std.mem.eql(u8, t, "atomic<u32>") or std.mem.eql(u8, t, "atomic<i32>"))
        return .{ .size = 4, .align_bytes = 4 };
    if (std.mem.eql(u8, t, "f16")) return .{ .size = 2, .align_bytes = 2 };
    if (std.mem.eql(u8, t, "vec2f") or std.mem.eql(u8, t, "vec2i") or std.mem.eql(u8, t, "vec2u"))
        return .{ .size = 8, .align_bytes = 8 };
    if (std.mem.eql(u8, t, "vec3f") or std.mem.eql(u8, t, "vec3i") or std.mem.eql(u8, t, "vec3u"))
        return .{ .size = 12, .align_bytes = 16 };
    if (std.mem.eql(u8, t, "vec4f") or std.mem.eql(u8, t, "vec4i") or std.mem.eql(u8, t, "vec4u"))
        return .{ .size = 16, .align_bytes = 16 };
    if (std.mem.eql(u8, t, "vec2h")) return .{ .size = 4, .align_bytes = 4 };
    if (std.mem.eql(u8, t, "vec3h")) return .{ .size = 6, .align_bytes = 8 };
    if (std.mem.eql(u8, t, "vec4h")) return .{ .size = 8, .align_bytes = 8 };
    if (std.mem.eql(u8, t, "mat2x2f")) return .{ .size = 16, .align_bytes = 8 };
    if (std.mem.eql(u8, t, "mat3x3f")) return .{ .size = 48, .align_bytes = 16 };
    if (std.mem.eql(u8, t, "mat4x4f")) return .{ .size = 64, .align_bytes = 16 };
    if (t.len == 7 and std.mem.startsWith(u8, t, "mat") and t[4] == 'x' and (t[6] == 'f' or t[6] == 'h')) {
        const cols: u32 = t[3] -| '0';
        const rows: u32 = t[5] -| '0';
        if (cols >= 2 and cols <= 4 and rows >= 2 and rows <= 4) {
            const half = t[6] == 'h';
            const ca: u32 = if (rows == 2) (if (half) 4 else 8) else (if (half) 8 else 16);
            return .{ .size = cols * ca, .align_bytes = ca };
        }
    }

    if (std.mem.indexOfScalar(u8, t, '<')) |lt| {
        if (t[t.len - 1] != '>') return null;
        const head = std.mem.trim(u8, t[0..lt], " \t");
        const inner = std.mem.trim(u8, t[lt + 1 .. t.len - 1], " \t");
        if (std.mem.eql(u8, head, "atomic") and (std.mem.eql(u8, inner, "i32") or std.mem.eql(u8, inner, "u32")))
            return .{ .size = 4, .align_bytes = 4 };
        const half = std.mem.eql(u8, inner, "f16");
        if (std.mem.eql(u8, head, "vec2")) return if (half) .{ .size = 4, .align_bytes = 4 } else .{ .size = 8, .align_bytes = 8 };
        if (std.mem.eql(u8, head, "vec3")) return if (half) .{ .size = 6, .align_bytes = 8 } else .{ .size = 12, .align_bytes = 16 };
        if (std.mem.eql(u8, head, "vec4")) return if (half) .{ .size = 8, .align_bytes = 8 } else .{ .size = 16, .align_bytes = 16 };
        if (std.mem.startsWith(u8, head, "mat") and head.len == 6 and head[4] == 'x') {
            const cols: u32 = head[3] -| '0';
            const rows: u32 = head[5] -| '0';
            if (cols >= 2 and cols <= 4 and rows >= 2 and rows <= 4) {
                const ca: u32 = if (rows == 2) (if (half) 4 else 8) else (if (half) 8 else 16);
                return .{ .size = cols * ca, .align_bytes = ca };
            }
        }
        if (std.mem.eql(u8, head, "array")) {
            const parts = splitTopComma(inner);
            const elem = resolveTypeLayoutDepth(parts.a, aliases, structs, depth + 1) orelse return null;
            const stride = roundUp(elem.align_bytes, elem.size);
            if (parts.b) |cnt_s| {
                var cs = cnt_s;
                while (cs.len > 0 and (cs[cs.len - 1] == 'u' or cs[cs.len - 1] == 'i')) cs = cs[0 .. cs.len - 1];
                const cnt = std.fmt.parseInt(u32, cs, 0) catch 1;
                return .{ .size = stride *| cnt, .align_bytes = elem.align_bytes, .is_array = true, .elem_stride = stride };
            }
            return .{ .size = 0, .align_bytes = elem.align_bytes, .is_runtime_array = true, .is_array = true, .elem_stride = stride };
        }
    }
    if (structs) |sm| {
        if (sm.get(t)) |st| {
            return .{ .size = st.size, .align_bytes = st.align_bytes, .is_runtime_array = st.has_runtime_array, .struct_name = st.name };
        }
    }
    return null;
}

pub fn validateUniformType(
    gpa: std.mem.Allocator,
    rep: anytype,
    addDiagFn: anytype,
    type_str: []const u8,
    loc: Loc,
    aliases: *const std.StringHashMapUnmanaged([]const u8),
    structs: *const std.StringHashMapUnmanaged(StructInfo),
    depth: u8,
) std.mem.Allocator.Error!void {
    if (depth > 8) return;
    const lay = resolveTypeLayoutDepth(type_str, aliases, structs, 0) orelse return;
    if (lay.is_runtime_array and lay.struct_name.len == 0) {
        try addDiagFn(gpa, rep, .uniform_runtime_array, .err, loc, "var<uniform> cannot contain runtime-sized array '{s}'", .{type_str});
        return;
    }
    if (lay.is_array and lay.elem_stride % 16 != 0) {
        try addDiagFn(gpa, rep, .uniform_array_stride, .err, loc, "var<uniform> array '{s}' has element stride {d}B (must be a multiple of 16B)", .{ type_str, lay.elem_stride });
        return;
    }
    if (lay.struct_name.len == 0) return;
    const st = structs.get(lay.struct_name) orelse return;
    for (st.members, 0..) |m, mi| {
        const ml = resolveTypeLayoutDepth(m.type_str, aliases, structs, 0) orelse continue;
        if (ml.is_runtime_array) {
            try addDiagFn(gpa, rep, .uniform_runtime_array, .err, m.loc, "var<uniform> struct '{s}' member '{s}' cannot be runtime-sized array", .{ st.name, m.name });
            continue;
        }
        if (ml.is_array and ml.elem_stride % 16 != 0) {
            try addDiagFn(gpa, rep, .uniform_array_stride, .err, m.loc, "var<uniform> struct '{s}' member '{s}: {s}' has array stride {d}B (must be a multiple of 16B)", .{ st.name, m.name, m.type_str, ml.elem_stride });
        }
        if (ml.struct_name.len > 0) {
            const req_align = roundUp(16, ml.align_bytes);
            if (m.offset % req_align != 0) {
                try addDiagFn(gpa, rep, .uniform_struct_align, .err, m.loc, "var<uniform> nested struct member '{s}' at offset {d}B must be 16B-aligned", .{ m.name, m.offset });
            }
            if (mi + 1 < st.members.len and st.members[mi + 1].offset - m.offset < roundUp(16, ml.size)) {
                try addDiagFn(gpa, rep, .uniform_struct_align, .err, m.loc, "var<uniform> nested struct member '{s}' requires 16B trailing stride", .{m.name});
            }
            try validateUniformType(gpa, rep, addDiagFn, m.type_str, m.loc, aliases, structs, depth + 1);
        }
    }
}
