//! Pass 17d: Strict A11y & Structural Safety Linter (`lint_a11y_strict`):
//! - `E_NESTED_INTERACTIVE`: interactive control (`Button`, `Link`, `Input`, `Select`,
//!   `Textarea`, `Checkbox`, `Switch`, `Slider`) nested inside a `Button` or `Link` body
//! - `E_IMG_ALT`: `Img(...)` / `Image(...)` missing non-empty `alt:` / `label:` /
//!   `aria_label:` / `aria_labelledby:` or decorative `aria_hidden: true` / `role: Presentation` / `None`
//! - `E_HEADING_SKIP`: `Heading(level: N)` skipping downward by > 1 level or outside `1..6`
//! - `E_UNSAFE_HREF`: `href:` / `to:` / `data_hull_route_link:` using `javascript:`, `vbscript:`,
//!   `data:text/html`, `data:image/svg+xml`, or `data:application/xhtml` on any element
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

const InteractiveScope = struct { kind: []const u8, close_tok: usize };
const INTERACTIVE_CONTROLS = [_][]const u8{
    "Button", "Link", "Input", "Select", "Textarea", "Checkbox", "Switch", "Slider",
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds, const body_starts, const end_toks = .{ decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok) };

    var scopes: std.ArrayList(InteractiveScope) = .empty;
    defer scopes.deinit(gpa);

    for (kinds, 0..) |kind, di| {
        if (kind != .view) continue;
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;
        scopes.clearRetainingCapacity();
        try checkViewBody(gpa, source, tokens, bs + 1, et - 1, &scopes, sink);
    }
}

fn checkViewBody(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, scopes: *std.ArrayList(InteractiveScope), sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var prev_heading: i64 = 0;
    var i = start;
    while (i < end) : (i += 1) {
        while (scopes.items.len > 0 and scopes.items[scopes.items.len - 1].close_tok <= i) _ = scopes.pop();
        if (tags[i] != .ident) continue;

        const elem = lexer.sliceOf(source, tokens, i);
        if (elem.len == 0 or !std.ascii.isUpper(elem[0])) continue;
        if (scan.prevNonComment(tags, i, start)) |prev| {
            if (tags[prev] == .dot or tags[prev] == .colon or tags[prev] == .eq) continue;
        }

        const next = scan.skipComments(tags, i + 1, end);
        if (next >= end) continue;
        const is_img = std.mem.eql(u8, elem, "Img") or std.mem.eql(u8, elem, "Image");
        const is_heading = std.mem.eql(u8, elem, "Heading");
        const is_container = std.mem.eql(u8, elem, "Button") or std.mem.eql(u8, elem, "Link");

        if (tags[next] == .l_brace) {
            if (scopes.items.len > 0 and isInteractiveControl(elem)) try emitNestedInteractive(gpa, source, starts[i], elem, scopes.items[scopes.items.len - 1].kind, sink);
            if (is_img) try emitMissingImgAlt(gpa, source, starts[i], elem, sink);
            if (is_container) if (scan.findMatchingBrace(tags, next, end)) |rb| try scopes.append(gpa, .{ .kind = elem, .close_tok = rb });
            i = next;
            continue;
        }
        if (tags[next] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, next, end) orelse continue;

        if (scopes.items.len > 0 and isInteractiveControl(elem)) try emitNestedInteractive(gpa, source, starts[i], elem, scopes.items[scopes.items.len - 1].kind, sink);
        try checkElemProps(gpa, source, tokens, i, elem, is_img, is_heading, next + 1, rp, &prev_heading, sink);

        if (is_container) {
            const after = scan.skipComments(tags, rp + 1, end);
            if (after < end and tags[after] == .l_brace) if (scan.findMatchingBrace(tags, after, end)) |rb| try scopes.append(gpa, .{ .kind = elem, .close_tok = rb });
        }
        i = rp;
    }
}

fn checkElemProps(
    gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, elem_tok: usize, elem: []const u8,
    is_img: bool, is_heading: bool, start: usize, end: usize, prev_heading: *i64, sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var img_ok = false;
    var pdepth: usize, var bdepth: usize, var kdepth: usize = .{ 0, 0, 0 };
    var j = start;
    while (j < end) {
        switch (tags[j]) {
            .comment => { j += 1; continue; },
            .l_paren => { pdepth += 1; j += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; j += 1; continue; },
            .l_brace => { bdepth += 1; j += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; j += 1; continue; },
            .l_bracket => { kdepth += 1; j += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; j += 1; continue; },
            else => {},
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tags[j])) {
            var name_end = j;
            var col = scan.skipComments(tags, j + 1, end);
            while (col + 1 < end and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                name_end = col + 1;
                col = scan.skipComments(tags, name_end + 1, end);
            }
            if (col < end and tags[col] == .colon) {
                const raw_prop = source[starts[j]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);

                if (isLinkUrlProp(raw_prop)) {
                    if (extractUnsafeHref(source, tokens, vs, ve)) |bad_href| {
                        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                        const msg = try sink.allocPrint(gpa, "unsafe `{s}` protocol `{s}` on `{s}` is blocked (XSS vector)", .{ raw_prop, bad_href, elem });
                        const ce = try sink.allocPrint(gpa, "{s}({s}: \"{s}\") uses disallowed executable URL scheme", .{ elem, raw_prop, bad_href });
                        try sink.emit(gpa, source, starts[j], @intCast(lexer.tokenEnd(source, tags[last], starts[last])), "E_UNSAFE_HREF", msg, ce, "Use an `https://`, relative `/path`, or safe `data:` image URL instead of `javascript:`, `vbscript:`, or executable `data:` schemes.", null);
                    }
                } else if (is_heading and propEqlNorm(raw_prop, "level")) {
                    if (parseSignedInt(source, tokens, vs, ve)) |lvl| {
                        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                        const be: u32 = @intCast(lexer.tokenEnd(source, tags[last], starts[last]));
                        if (lvl < 1 or lvl > 6) {
                            const msg = try sink.allocPrint(gpa, "invalid Heading level `{d}` (must be between 1 and 6)", .{lvl});
                            const ce = try sink.allocPrint(gpa, "Heading(level: {d}) is outside valid HTML heading range 1..6", .{lvl});
                            try sink.emit(gpa, source, starts[elem_tok], be, "E_HEADING_SKIP", msg, ce, "Set `level:` to an integer from `1` through `6`.", null);
                        } else {
                            if (prev_heading.* > 0 and lvl > prev_heading.* + 1) {
                                const msg = try sink.allocPrint(gpa, "Heading skips from level {d} to level {d}", .{ prev_heading.*, lvl });
                                const ce = try sink.allocPrint(gpa, "Heading(level: {d}) follows Heading(level: {d}) without level {d}", .{ lvl, prev_heading.*, prev_heading.* + 1 });
                                const tip = try sink.allocPrint(gpa, "Use `Heading(level: {d})` before level {d} to keep WCAG 2.1 heading hierarchy sequential.", .{ prev_heading.* + 1, lvl });
                                try sink.emit(gpa, source, starts[elem_tok], be, "E_HEADING_SKIP", msg, ce, tip, null);
                            }
                            prev_heading.* = lvl;
                        }
                    }
                } else if (is_img and !img_ok) {
                    if (propEqlNorm(raw_prop, "alt") or propEqlNorm(raw_prop, "label") or propEqlNorm(raw_prop, "aria_label") or propEqlNorm(raw_prop, "aria_labelledby")) {
                        if (hasNonEmptyValue(source, tokens, vs, ve)) img_ok = true;
                    } else if (propEqlNorm(raw_prop, "aria_hidden")) {
                        if (isStaticTrue(source, tokens, vs, ve)) img_ok = true;
                    } else if (propEqlNorm(raw_prop, "role")) {
                        if (isDecorativeRole(source, tokens, vs, ve)) img_ok = true;
                    }
                }

                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }

    if (is_img and !img_ok) try emitMissingImgAlt(gpa, source, starts[elem_tok], elem, sink);
}

fn emitNestedInteractive(gpa: std.mem.Allocator, source: []const u8, bs: u32, child: []const u8, ancestor: []const u8, sink: DiagSink) !void {
    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
    const msg = try sink.allocPrint(gpa, "nested interactive control `{s}` inside `{s}` is illegal HTML5", .{ child, ancestor });
    const ce = try sink.allocPrint(gpa, "{s}(...) nested inside {s} {{ ... }} breaks click, focus, and screen readers", .{ child, ancestor });
    const tip = try sink.allocPrint(gpa, "Move `{s}` outside `{s}`, or replace the outer `{s}` with a non-interactive container like `Stack`.", .{ child, ancestor, ancestor });
    try sink.emit(gpa, source, bs, be, "E_NESTED_INTERACTIVE", msg, ce, tip, null);
}

fn emitMissingImgAlt(gpa: std.mem.Allocator, source: []const u8, bs: u32, elem: []const u8, sink: DiagSink) !void {
    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
    const msg = try sink.allocPrint(gpa, "`{s}` is missing accessible alt text (`alt:`, `label:`, `aria_label:`, or `aria_labelledby:`)", .{elem});
    const ce = try sink.allocPrint(gpa, "{s}(...) has no non-empty alt/label text and is not marked decorative", .{elem});
    const tip = try sink.allocPrint(gpa, "Add `alt: \"...\"` (or `label:` / `aria_label:` / `aria_labelledby:`) to `{s}`, or mark it decorative with `aria_hidden: true` or `role: Presentation`.", .{elem});
    try sink.emit(gpa, source, bs, be, "E_IMG_ALT", msg, ce, tip, null);
}

fn isInteractiveControl(elem: []const u8) bool {
    for (INTERACTIVE_CONTROLS) |c| if (std.mem.eql(u8, elem, c)) return true;
    return false;
}

fn propEqlNorm(raw: []const u8, canonical: []const u8) bool {
    if (raw.len != canonical.len) return false;
    for (raw, canonical) |a, b| if ((if (a == '-') '_' else a) != b) return false;
    return true;
}

fn trimAsciiSpace(s: []const u8) []const u8 {
    var lo: usize, var hi: usize = .{ 0, s.len };
    while (lo < hi and s[lo] <= 0x20) : (lo += 1) {}
    while (hi > lo and s[hi - 1] <= 0x20) : (hi -= 1) {}
    return s[lo..hi];
}

fn isLinkUrlProp(raw: []const u8) bool {
    return propEqlNorm(raw, "href") or propEqlNorm(raw, "to") or propEqlNorm(raw, "data_hull_route_link");
}

fn hexVal(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

fn hasNonEmptyValue(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    if (tags[t0] == .string and scan.skipComments(tags, t0 + 1, ve) >= ve) return trimAsciiSpace(scan.unquote(lexer.sliceOf(source, tokens, t0))).len > 0;
    return true;
}

fn isStaticTrue(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve or scan.skipComments(tags, t0 + 1, ve) < ve) return false;
    if (tags[t0] == .kw_true) return true;
    return tags[t0] == .string and std.ascii.eqlIgnoreCase(trimAsciiSpace(scan.unquote(lexer.sliceOf(source, tokens, t0))), "true");
}

fn isDecorativeRole(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    const role: []const u8 = if (tags[t0] == .string and scan.skipComments(tags, t0 + 1, ve) >= ve)
        trimAsciiSpace(scan.unquote(lexer.sliceOf(source, tokens, t0)))
    else if (tags[t0] == .kw_none and scan.skipComments(tags, t0 + 1, ve) >= ve)
        "none"
    else if (tags[t0] == .ident) blk: {
        const nxt = scan.skipComments(tags, t0 + 1, ve);
        if (nxt >= ve) break :blk lexer.sliceOf(source, tokens, t0);
        if (tags[nxt] == .dot) {
            const rhs = scan.skipComments(tags, nxt + 1, ve);
            if (rhs < ve and (tags[rhs] == .ident or tags[rhs] == .kw_none) and scan.skipComments(tags, rhs + 1, ve) >= ve) break :blk lexer.sliceOf(source, tokens, rhs);
        }
        return false;
    } else return false;
    return std.ascii.eqlIgnoreCase(role, "presentation") or std.ascii.eqlIgnoreCase(role, "none");
}

fn parseSignedInt(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?i64 {
    const tags = tokens.items(.tag);
    var t = scan.skipComments(tags, vs, ve);
    if (t >= ve) return null;
    var neg = false;
    if (tags[t] == .minus) { neg = true; t = scan.skipComments(tags, t + 1, ve); } else if (tags[t] == .plus) t = scan.skipComments(tags, t + 1, ve);
    if (t >= ve or tags[t] != .number or scan.skipComments(tags, t + 1, ve) < ve) return null;
    const val = std.fmt.parseInt(i64, lexer.sliceOf(source, tokens, t), 10) catch return null;
    return if (neg) -val else val;
}

fn extractUnsafeHref(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve or tags[t0] != .string) return null;
    const raw = scan.unquote(lexer.sliceOf(source, tokens, t0));

    // Strip all ASCII whitespace & control characters (0x00..0x20, 0x7f) — both raw
    // and backslash-escaped (\t, \n, \r, \0, \xHH) — before case-insensitive scheme match.
    var norm: [32]u8 = undefined;
    var n: usize = 0;
    var i: usize = 0;
    while (i < raw.len and n < norm.len) {
        var b: u8 = raw[i];
        if (b == '\\' and i + 1 < raw.len) {
            const nx = raw[i + 1];
            if (nx == 't') {
                b = '\t';
                i += 2;
            } else if (nx == 'n') {
                b = '\n';
                i += 2;
            } else if (nx == 'r') {
                b = '\r';
                i += 2;
            } else if (nx == '0') {
                b = 0;
                i += 2;
            } else if (nx == 'x' and i + 3 < raw.len) {
                if (hexVal(raw[i + 2])) |hi| {
                    if (hexVal(raw[i + 3])) |lo| {
                        b = (hi << 4) | lo;
                        i += 4;
                    } else {
                        b = nx;
                        i += 2;
                    }
                } else {
                    b = nx;
                    i += 2;
                }
            } else {
                b = nx;
                i += 2;
            }
        } else {
            i += 1;
        }
        if (b <= 0x20 or b == 0x7f) continue;
        norm[n] = std.ascii.toLower(b);
        n += 1;
    }

    const s = norm[0..n];
    const unsafe = std.mem.startsWith(u8, s, "javascript:") or
        std.mem.startsWith(u8, s, "vbscript:") or
        std.mem.startsWith(u8, s, "data:text/html") or
        std.mem.startsWith(u8, s, "data:image/svg+xml") or
        std.mem.startsWith(u8, s, "data:application/xhtml");
    return if (unsafe) trimAsciiSpace(raw) else null;
}

test "lint_a11y_strict: E_NESTED_INTERACTIVE, E_IMG_ALT, E_HEADING_SKIP, E_UNSAFE_HREF & strict_lint" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    for ([_]struct { src: []const u8, code: []const u8 }{
        // 1. E_NESTED_INTERACTIVE: all 8 interactive controls inside Button/Link (direct & deep)
        .{ .src = "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"Out\") { Link(href: \"/a\", label: \"In\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"/a\", label: \"Out\") { Stack() { Button(disabled: true, label: \"In\") } } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"Out\") { Input(label: \"Name\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"/a\", label: \"Out\") { Select(label: \"Opt\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"Out\") { Textarea(label: \"Bio\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"/a\", label: \"Out\") { Checkbox(label: \"Ok\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"Out\") { Switch(label: \"Dark\") } } }", .code = "E_NESTED_INTERACTIVE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"/a\", label: \"Out\") { Slider(label: \"Vol\") } } }", .code = "E_NESTED_INTERACTIVE" },
        // 2. E_IMG_ALT: Img & Image missing alt, empty/whitespace alt, aria_hidden: false
        .{ .src = "view V() { @dom Stack(role: Main) { Img(src: \"/a.png\") } }", .code = "E_IMG_ALT" },
        .{ .src = "view V() { @dom Stack(role: Main) { Image(src: \"/b.png\", alt: \"\") } }", .code = "E_IMG_ALT" },
        .{ .src = "view V() { @dom Stack(role: Main) { Img(src: \"/c.png\", alt: \"   \", aria_hidden: false) } }", .code = "E_IMG_ALT" },
        .{ .src = "view V() { @dom Stack(role: Main) { Img() } }", .code = "E_IMG_ALT" },
        // 3. E_HEADING_SKIP: downward skips > 1 and levels outside 1..6
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(level: 1, label: \"A\") Heading(level: 3, label: \"B\") } }", .code = "E_HEADING_SKIP" },
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(level: 2, label: \"A\") Heading(level: 4, label: \"B\") } }", .code = "E_HEADING_SKIP" },
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(level: 0, label: \"Zero\") } }", .code = "E_HEADING_SKIP" },
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(level: 7, label: \"Seven\") } }", .code = "E_HEADING_SKIP" },
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(level: -1, label: \"Neg\") } }", .code = "E_HEADING_SKIP" },
        // 4. E_UNSAFE_HREF: href/to/data_hull_route_link, embedded control/ws, svg+xml & xhtml
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"javascript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(to: \"javascript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(data_hull_route_link: \"javascript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(data-hull-route-link: \"VBScript:msgbox(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(href: \"  JaVaScRiPt:void(0) \", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"java\tscript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"java\\tscript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"java\\x01\\r\\nscript:alert(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"\\tVBScript:msgbox(1)\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Card(href: \" DATA:TEXT/HTML,<script>alert(1)</script>\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"data:image/svg+xml,<svg/>\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(to: \"DATA:APPLICATION/XHTML+XML,<html/>\", label: \"Bad\") } }", .code = "E_UNSAFE_HREF" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src); defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u); defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false }); defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }

    const clean = [_][]const u8{
        "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"A\") { Text(value: \"Icon\") Img(src: \"/i.svg\", aria_hidden: true) } Link(href: \"/docs\", label: \"Docs\") { Stack() { Text(value: \"Docs\") } } } }",
        "view V(cap: Str) {\n  @dom Stack(role: Main) {\n    Text(id: \"fig-1\", value: \"Chart\")\n    Img(src: \"/1.png\", alt: \"Logo\")\n    Image(src: \"/2.png\", label: \"Avatar\")\n    Img(src: \"/3.png\", aria_label: \"Hero\")\n    Image(src: \"/4.png\", aria_labelledby: \"fig-1\")\n    Img(src: \"/5.png\", alt: cap)\n    Img(src: \"/6.png\", aria_hidden: true)\n    Image(src: \"/7.png\", aria-hidden: \"true\")\n    Img(src: \"/8.png\", role: Presentation)\n    Image(src: \"/9.png\", role: None)\n  }\n}",
        "view Page() { @dom Stack(role: Main) { Heading(level: 1, label: \"A\") Heading(level: 2, label: \"B\") Heading(level: 3, label: \"C\") Heading(level: 2, label: \"D\") } }\nview SubCard() { @dom Stack() { Heading(level: 3, label: \"Sub\") Heading(level: 3, label: \"Sub2\") Heading(level: 4, label: \"Leaf\") } }",
        "view V() { @dom Stack(role: Main) { Link(href: \"https://slab.dev\", label: \"Site\") Link(to: \"/docs\", label: \"Docs\") Link(data_hull_route_link: \"/pricing\", label: \"Price\") Link(href: \"mailto:hi@slab.dev\", label: \"Mail\") Button(href: \"data:image/png;base64,AA==\", label: \"Img\") } }",
    };
    for (clean) |src| {
        var u = try syntax.parseUnit(gpa, src); defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u); defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
