//! WCAG 2.1 color hover previews (hex literals & theme tokens) and `E_A11Y_CONTRAST` quick-fix synthesis.
//! Pure over `slab_syntax` and `slab_verify` (zero OS I/O).

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const JsonEscapeFn = fn (std.mem.Allocator, *std.ArrayList(u8), []const u8) anyerror!void;

pub const EmittedEditKey = struct {
    bs: usize,
    be: usize,
    replacement: []const u8,
};

pub const ParsedHex = struct {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
    luminance: f32,
    norm_buf: [9]u8,
    norm_len: u8,

    pub fn normalized(self: *const ParsedHex) []const u8 {
        return self.norm_buf[0..self.norm_len];
    }
};

pub const ContrastFix = struct {
    bs: usize,
    be: usize,
    failing_hex: []const u8,
    suggested_hex: []const u8,
};

pub fn parseHexColor(raw: []const u8) ?ParsedHex {
    if (raw.len < 4 or raw[0] != '#') return null;
    const d = raw[1..];
    var r8: u8, var g8: u8, var b8: u8, var a8: u8 = .{ 0, 0, 0, 255 };
    if (d.len == 3) {
        r8 = (hexNibble(d[0]) orelse return null) * 17;
        g8 = (hexNibble(d[1]) orelse return null) * 17;
        b8 = (hexNibble(d[2]) orelse return null) * 17;
    } else if (d.len == 6 or d.len == 8) {
        r8 = hexByte(d[0], d[1]) orelse return null;
        g8 = hexByte(d[2], d[3]) orelse return null;
        b8 = hexByte(d[4], d[5]) orelse return null;
        if (d.len == 8) a8 = hexByte(d[6], d[7]) orelse return null;
    } else return null;

    const rl = srgbToLinear(@as(f32, @floatFromInt(r8)) / 255.0);
    const gl = srgbToLinear(@as(f32, @floatFromInt(g8)) / 255.0);
    const bl = srgbToLinear(@as(f32, @floatFromInt(b8)) / 255.0);
    const lum: f32 = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;

    var buf: [9]u8 = undefined;
    const hex_chars = "0123456789abcdef";
    buf[0] = '#';
    buf[1] = hex_chars[r8 >> 4];
    buf[2] = hex_chars[r8 & 0x0f];
    buf[3] = hex_chars[g8 >> 4];
    buf[4] = hex_chars[g8 & 0x0f];
    buf[5] = hex_chars[b8 >> 4];
    buf[6] = hex_chars[b8 & 0x0f];
    var norm_len: u8 = 7;
    if (d.len == 8) {
        buf[7] = hex_chars[a8 >> 4];
        buf[8] = hex_chars[a8 & 0x0f];
        norm_len = 9;
    }
    return .{ .r = r8, .g = g8, .b = b8, .a = a8, .luminance = lum, .norm_buf = buf, .norm_len = norm_len };
}

pub fn relativeLuminanceHex(raw: []const u8) ?f32 {
    const p = parseHexColor(raw) orelse return null;
    return p.luminance;
}

pub fn contrastGrade(ratio: f32) []const u8 {
    return if (ratio >= 7.0) "AAA" else if (ratio >= 4.5) "AA" else "FAIL";
}

pub fn appendBaselineContrasts(gpa: std.mem.Allocator, out: *std.ArrayList(u8), hex_raw: []const u8, prefix: []const u8) !void {
    for ([_][]const u8{ "#ffffff", "#09090b" }) |bg_hex| {
        const r = verify_mod.a11y_check.contrastRatioHex(hex_raw, bg_hex) orelse continue;
        const aa: []const u8 = if (r >= 4.5) "pass" else "fail";
        const aaa: []const u8 = if (r >= 7.0) "pass" else "fail";
        try out.print(gpa, "\n{s}Contrast vs `{s}`: `{d:.2}:1` (WCAG {s} · AA {s}, AAA {s})", .{
            prefix, bg_hex, r, contrastGrade(r), aa, aaa,
        });
    }
}

pub fn appendThemePairContrast(gpa: std.mem.Allocator, out: *std.ArrayList(u8), bg_name: []const u8, mode: []const u8, fg_hex: []const u8, bg_hex: []const u8) !void {
    if (fg_hex.len == 0 or bg_hex.len == 0) return;
    const r = verify_mod.a11y_check.contrastRatioHex(fg_hex, bg_hex) orelse return;
    try out.print(gpa, "\n- Contrast vs `{s}` ({s} `{s}`): `{d:.2}:1` (WCAG {s})", .{
        bg_name, mode, bg_hex, r, contrastGrade(r),
    });
}

/// Hover preview when cursor rests on a `#rrggbb` / `#rgb` / `#rrggbbaa` hex literal (or quoted hex string).
pub fn tryHexLiteralHover(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, tok_idx: usize) !?[]u8 {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    if (tok_idx >= tags.len) return null;
    const raw_slice = lexer.sliceOf(src, tokens, tok_idx);
    const hex_raw: []const u8 = switch (tags[tok_idx]) {
        .hex_color => raw_slice,
        .string => if (raw_slice.len >= 6) raw_slice[1 .. raw_slice.len - 1] else return null,
        else => return null,
    };
    const parsed = parseHexColor(hex_raw) orelse return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    if (findThemeTokenLabelForValue(src, unit, tok_idx)) |lbl| {
        try out.print(gpa, "**Color** `{s}` (`{s}.{s}`)", .{ hex_raw, lbl.theme, lbl.token });
    } else {
        try out.print(gpa, "**Color** `{s}`", .{hex_raw});
    }
    try out.print(gpa, "\n- Resolved hex: `{s}`\n- Relative luminance: `{d:.4}`", .{
        parsed.normalized(), parsed.luminance,
    });
    try appendBaselineContrasts(gpa, &out, hex_raw, "- ");
    return try out.toOwnedSlice(gpa);
}

pub fn formatThemeTokenDetails(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tn: []const u8,
    tok: []const u8,
    light_val: []const u8,
    dark_val: []const u8,
) !void {
    try out.print(gpa, "**Theme Token** `{s}.{s}`", .{ tn, tok });
    if (light_val.len > 0) {
        if (parseHexColor(light_val)) |ph| {
            try out.print(gpa, "\n- Light: `{s}` · Resolved hex: `{s}` · Relative luminance: `{d:.4}`", .{
                light_val, ph.normalized(), ph.luminance,
            });
            try appendBaselineContrasts(gpa, out, light_val, "  - ");
        } else {
            try out.print(gpa, "\n- Light: `{s}`", .{light_val});
        }
    }
    if (dark_val.len > 0) {
        if (parseHexColor(dark_val)) |ph| {
            try out.print(gpa, "\n- Dark: `{s}` · Resolved hex: `{s}` · Relative luminance: `{d:.4}`", .{
                dark_val, ph.normalized(), ph.luminance,
            });
            try appendBaselineContrasts(gpa, out, dark_val, "  - ");
        } else {
            try out.print(gpa, "\n- Dark: `{s}`", .{dark_val});
        }
    }
}

/// Extracts a suggested passing hex color (`#rrggbb`, `#rgb`, `#rrggbbaa`) from `hint` or `message`.
pub fn extractSuggestedHex(hint: []const u8, message: []const u8, failing_hex: ?[]const u8) ?[]const u8 {
    if (findHexInText(hint, failing_hex)) |h| return h;
    return findHexInText(message, failing_hex);
}

/// Synthesizes a `ContrastFix` for an `E_A11Y_CONTRAST` diagnostic when `diag.fix == null`.
pub fn synthesizeContrastFix(src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) ?ContrastFix {
    if (!std.mem.eql(u8, diag.code, "E_A11Y_CONTRAST")) return null;
    const bs = @min(@as(usize, diag.byte_start), src.len);
    const be = @min(@as(usize, diag.byte_end), src.len);
    const span = if (bs < be and parseHexColor(src[bs..be]) != null)
        Span{ .bs = bs, .be = be }
    else
        findFailingHexSpan(src, &unit.tokens, bs, be, diag.line -| 1, null) orelse return null;
    const failing = src[span.bs..span.be];
    const suggested = extractSuggestedHex(diag.tip, diag.message, failing) orelse return null;
    if (std.ascii.eqlIgnoreCase(failing, suggested)) return null;
    return .{ .bs = span.bs, .be = span.be, .failing_hex = failing, .suggested_hex = suggested };
}

pub fn appendContrastCodeAction(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    diag: ast.Diagnostic,
    sline: u32,
    eline: u32,
    emitted: *std.ArrayList(EmittedEditKey),
    esc: JsonEscapeFn,
) !bool {
    if (!std.mem.eql(u8, diag.code, "E_A11Y_CONTRAST")) return false;
    const cf = synthesizeContrastFix(src, unit, diag) orelse return true;
    try emitContrastQuickFix(gpa, out, count, doc_uri, src, cf, sline, eline, emitted, esc);
    return true;
}

/// Synthesizes `E_A11Y_CONTRAST` quick-fixes from client-supplied `params.context.diagnostics`.
pub fn appendContextContrastCodeActions(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    ctx_diags: []const std.json.Value,
    sline: u32,
    eline: u32,
    emitted: *std.ArrayList(EmittedEditKey),
    esc: JsonEscapeFn,
) !void {
    for (ctx_diags) |dv| {
        if (dv != .object) continue;
        const obj = dv.object;
        const code_v = obj.get("code") orelse continue;
        if (code_v != .string or !std.mem.eql(u8, code_v.string, "E_A11Y_CONTRAST")) continue;
        const msg_v = obj.get("message") orelse continue;
        if (msg_v != .string) continue;
        const rng = obj.get("range") orelse continue;
        if (rng != .object) continue;
        const st = rng.object.get("start") orelse continue;
        const en = rng.object.get("end") orelse continue;
        if (st != .object or en != .object) continue;
        const sl0 = jsonU32(st.object.get("line")) orelse continue;
        const sc0 = jsonU32(st.object.get("character")) orelse 0;
        const el0 = jsonU32(en.object.get("line")) orelse sl0;
        const ec0 = jsonU32(en.object.get("character")) orelse sc0;
        if (el0 < sline or sl0 > eline) continue;

        const bs = lineColToByte(src, sl0, sc0);
        const be = lineColToByte(src, el0, ec0);
        const diag: ast.Diagnostic = .{
            .code = "E_A11Y_CONTRAST",
            .message = msg_v.string,
            .tip = "",
            .line = sl0 + 1,
            .col = sc0 + 1,
            .byte_start = @intCast(@min(bs, src.len)),
            .byte_end = @intCast(@min(be, src.len)),
        };
        const cf = synthesizeContrastFix(src, unit, diag) orelse continue;
        try emitContrastQuickFix(gpa, out, count, doc_uri, src, cf, sline, eline, emitted, esc);
    }
}

pub fn hasEmittedEdit(emitted: []const EmittedEditKey, bs: usize, be: usize, repl: []const u8) bool {
    for (emitted) |e| {
        if (e.bs == bs and e.be == be and std.mem.eql(u8, e.replacement, repl)) return true;
    }
    return false;
}

pub fn emitContrastQuickFix(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    cf: ContrastFix,
    sline: u32,
    eline: u32,
    emitted: *std.ArrayList(EmittedEditKey),
    esc: JsonEscapeFn,
) !void {
    if (hasEmittedEdit(emitted.items, cf.bs, cf.be, cf.suggested_hex)) return;
    const slc = lexer.lineCol(src, @intCast(cf.bs));
    const elc = lexer.lineCol(src, @intCast(cf.be));
    const fl0, const fl1 = .{ slc.line -| 1, elc.line -| 1 };
    if (fl1 < sline or fl0 > eline) return;

    try emitted.append(gpa, .{ .bs = cf.bs, .be = cf.be, .replacement = cf.suggested_hex });
    if (count.* > 0) try out.append(gpa, ',');
    count.* += 1;
    const title = try std.fmt.allocPrint(gpa, "Fix E_A11Y_CONTRAST: replace `{s}` with WCAG AA `{s}`", .{
        cf.failing_hex, cf.suggested_hex,
    });
    defer gpa.free(title);
    try out.appendSlice(gpa, "{\"title\":");
    try esc(gpa, out, title);
    try out.appendSlice(gpa, ",\"kind\":\"quickfix\",\"isPreferred\":true,\"edit\":{\"changes\":{");
    try esc(gpa, out, doc_uri);
    try out.print(gpa, ":[{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"newText\":", .{
        fl0, slc.col -| 1, fl1, elc.col -| 1,
    });
    try esc(gpa, out, cf.suggested_hex);
    try out.appendSlice(gpa, "}]}}}");
}

const Span = struct { bs: usize, be: usize };

fn findFailingHexSpan(src: []const u8, tokens: *const TokenList, diag_bs: usize, diag_be: usize, line0: u32, exclude_hex: ?[]const u8) ?Span {
    if (diag_bs < diag_be) {
        if (findClosestHexInSlice(src, diag_bs, diag_be, diag_bs, exclude_hex)) |sp| return sp;
    }
    const lb = lineBounds(src, line0);
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var best: ?Span = null;
    var best_dist: usize = std.math.maxInt(usize);
    for (tags, starts) |tag, st| {
        if (tag == .eof) break;
        if (tag != .hex_color) continue;
        if (st < lb.bs or st >= lb.be) continue;
        const en = @min(lexer.tokenEnd(src, tag, st), src.len);
        const sl = src[st..en];
        if (parseHexColor(sl) == null) continue;
        if (exclude_hex) |ex| if (std.ascii.eqlIgnoreCase(sl, ex)) continue;
        const dist = if (st >= diag_bs) st - diag_bs else diag_bs - st;
        if (dist < best_dist) {
            best_dist = dist;
            best = .{ .bs = st, .be = en };
        }
    }
    if (best != null) return best;
    return findClosestHexInSlice(src, lb.bs, lb.be, diag_bs, exclude_hex);
}

fn findClosestHexInSlice(src: []const u8, start: usize, end: usize, anchor: usize, exclude_hex: ?[]const u8) ?Span {
    var best: ?Span = null;
    var best_dist: usize = std.math.maxInt(usize);
    var i = start;
    while (i < end) : (i += 1) {
        if (src[i] != '#') continue;
        const cand = scanHexTokenAt(src[i..end]) orelse continue;
        if (exclude_hex) |ex| if (std.ascii.eqlIgnoreCase(cand, ex)) continue;
        const dist = if (i >= anchor) i - anchor else anchor - i;
        if (dist < best_dist) {
            best_dist = dist;
            best = .{ .bs = i, .be = i + cand.len };
        }
        i += cand.len - 1;
    }
    return best;
}

fn findHexInText(text: []const u8, skip_hex: ?[]const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] != '#') continue;
        const cand = scanHexTokenAt(text[i..]) orelse continue;
        if (skip_hex) |sk| if (std.ascii.eqlIgnoreCase(cand, sk)) {
            i += cand.len - 1;
            continue;
        };
        return cand;
    }
    return null;
}

fn scanHexTokenAt(slice: []const u8) ?[]const u8 {
    if (slice.len < 4 or slice[0] != '#') return null;
    var n: usize = 1;
    while (n < slice.len and isHexDigit(slice[n])) : (n += 1) {}
    if (n < slice.len and (std.ascii.isAlphanumeric(slice[n]) or slice[n] == '_')) return null;
    const digits = n - 1;
    if (digits != 3 and digits != 6 and digits != 8) return null;
    return slice[0..n];
}

fn findThemeTokenLabelForValue(src: []const u8, unit: *const syntax.ParsedUnit, tok_idx: usize) ?struct { theme: []const u8, token: []const u8 } {
    if (tok_idx < 2) return null;
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    for (d.items(.kind), d.items(.name_id), d.items(.start_tok), d.items(.end_tok)) |k, nid, st, et| {
        if (k != .theme or tok_idx < st or tok_idx >= et) continue;
        var col = tok_idx;
        while (col > st) {
            col -= 1;
            if (tags[col] != .comment) break;
        }
        if (tags[col] != .colon or col <= st) return null;
        var key = col;
        while (key > st) {
            key -= 1;
            if (tags[key] != .comment) break;
        }
        if (tags[key] == .ident or (@intFromEnum(tags[key]) >= @intFromEnum(lexer.Tag.kw_pub) and @intFromEnum(tags[key]) <= @intFromEnum(lexer.Tag.kw_none))) {
            return .{ .theme = unit.pool.slice(nid), .token = lexer.sliceOf(src, tokens, key) };
        }
        return null;
    }
    return null;
}

fn lineBounds(src: []const u8, line0: u32) Span {
    var line: u32, var i: usize = .{ 0, 0 };
    while (i < src.len and line < line0) : (i += 1) if (src[i] == '\n') { line += 1; };
    const bs = i;
    while (i < src.len and src[i] != '\n') : (i += 1) {}
    return .{ .bs = bs, .be = i };
}

fn lineColToByte(src: []const u8, line0: u32, col0: u32) usize {
    var line: u32, var i: usize, var col: u32 = .{ 0, 0, 0 };
    while (i < src.len and line < line0) : (i += 1) if (src[i] == '\n') { line += 1; };
    while (i < src.len and src[i] != '\n' and col < col0) : ({ i += 1; col += 1; }) {}
    return i;
}

fn jsonU32(val: ?std.json.Value) ?u32 {
    const v = val orelse return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return null;
    return @intCast(v.integer);
}

fn srgbToLinear(c: f32) f32 {
    const d: f64 = c;
    return @floatCast(if (d <= 0.04045) d / 12.92 else std.math.pow(f64, (d + 0.055) / 1.055, 2.4));
}

fn isHexDigit(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn hexNibble(c: u8) ?u8 {
    return if (c >= '0' and c <= '9') c - '0' else if (c >= 'a' and c <= 'f') c - 'a' + 10 else if (c >= 'A' and c <= 'F') c - 'A' + 10 else null;
}

fn hexByte(hi: u8, lo: u8) ?u8 {
    return ((hexNibble(hi) orelse return null) << 4) | (hexNibble(lo) orelse return null);
}
