//! View-level design-token and accessibility checks for `style_check`:
//! - Rejects raw `#hex` colors and raw pixel literals in themed views outside `raw(...)` (`E_RAW_STYLE_TOKEN`)
//! - Enforces non-empty `label:` on interactive elements (`E_A11Y_MISSING`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const style_check = @import("style_check.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub fn checkViewBody(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    uses_theme: ?[]const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) {
            i += 1;
            continue;
        }

        // Skip `@window(...)` virtualization configs (not style props)
        if (tag == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@window")) {
            const lp = scan.skipComments(tags, i + 1, end);
            if (lp < end and tags[lp] == .l_paren) {
                if (scan.findMatchingParen(tags, lp, end)) |rp| {
                    i = rp + 1;
                    continue;
                }
            }
        }

        // Skip `raw(...)` escape hatch
        if (tag == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "raw")) {
            const lp = scan.skipComments(tags, i + 1, end);
            if (lp < end and tags[lp] == .l_paren) {
                if (scan.findMatchingParen(tags, lp, end)) |rp| {
                    i = rp + 1;
                    continue;
                }
            }
        }

        // Flag raw `#hex` anywhere inside `view ... uses Theme` outside `raw(...)`
        if (uses_theme != null and tag == .hex_color) {
            const raw_hex = lexer.sliceOf(source, tokens, i);
            const bs = starts[i];
            const be: u32 = @intCast(lexer.tokenEnd(source, tag, bs));
            const ce = try sink.allocPrint(gpa, "raw hex color '{s}' in view using theme '{s}'", .{ raw_hex, uses_theme.? });
            const tip = try sink.allocPrint(gpa, "Use a color token from `{s}.*` or wrap explicitly in `raw({s})`.", .{ uses_theme.?, raw_hex });
            try sink.emit(gpa, source, bs, be, "E_RAW_STYLE_TOKEN", "raw hex color literal forbidden when `uses` theme is active", ce, tip, null);
            i += 1;
            continue;
        }

        // Check view elements: `UpperIdent( prop: value, ... )`
        if (tag == .ident) {
            const elem_name = lexer.sliceOf(source, tokens, i);
            if (elem_name.len > 0 and elem_name[0] >= 'A' and elem_name[0] <= 'Z') {
                const lp = scan.skipComments(tags, i + 1, end);
                if (lp < end and tags[lp] == .l_paren) {
                    if (scan.findMatchingParen(tags, lp, end)) |rp| {
                        try checkViewElementProps(gpa, source, tokens, i, elem_name, lp + 1, rp, uses_theme, sink);
                    }
                }
            }
        }
        i += 1;
    }
}

fn checkViewElementProps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    elem_tok: usize,
    elem_name: []const u8,
    start: usize,
    end: usize,
    uses_theme: ?[]const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    const requires_label = isInteractiveElement(elem_name);
    var has_valid_label = false;

    var pdepth: usize = 0;
    var bdepth: usize = 0;
    var kdepth: usize = 0;
    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) {
            i += 1;
            continue;
        }
        if (tag == .l_paren) {
            pdepth += 1;
            i += 1;
            continue;
        }
        if (tag == .r_paren) {
            if (pdepth > 0) pdepth -= 1;
            i += 1;
            continue;
        }
        if (tag == .l_brace) {
            bdepth += 1;
            i += 1;
            continue;
        }
        if (tag == .r_brace) {
            if (bdepth > 0) bdepth -= 1;
            i += 1;
            continue;
        }
        if (tag == .l_bracket) {
            kdepth += 1;
            i += 1;
            continue;
        }
        if (tag == .r_bracket) {
            if (kdepth > 0) kdepth -= 1;
            i += 1;
            continue;
        }

        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tag)) {
            const colon_i = scan.skipComments(tags, i + 1, end);
            if (colon_i < end and tags[colon_i] == .colon) {
                const prop_name = lexer.sliceOf(source, tokens, i);
                const val_start = colon_i + 1;
                const val_end = scan.findPropValueEnd(tags, val_start, end);

                if (std.mem.eql(u8, prop_name, "label")) {
                    const first_val = scan.skipComments(tags, val_start, val_end);
                    if (first_val < val_end) {
                        if (tags[first_val] == .string) {
                            const s = lexer.sliceOf(source, tokens, first_val);
                            if (s.len > 2) has_valid_label = true; // non-empty ""
                        } else {
                            has_valid_label = true; // dynamic expression/binding
                        }
                    }
                }

                // If `uses Theme` is active, reject raw pixel literals in view element props unless wrapped in `raw(...)`.
                if (uses_theme) |tname| {
                    var v = val_start;
                    while (v < val_end) {
                        if (tags[v] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, v), "raw")) {
                            const rlp = scan.skipComments(tags, v + 1, val_end);
                            if (rlp < val_end and tags[rlp] == .l_paren) {
                                if (scan.findMatchingParen(tags, rlp, val_end)) |rrp| {
                                    v = rrp + 1;
                                    continue;
                                }
                            }
                        }
                        if (tags[v] == .number and style_check.isPxLiteral(lexer.sliceOf(source, tokens, v))) {
                            const raw_px = lexer.sliceOf(source, tokens, v);
                            const bs = starts[v];
                            const be: u32 = @intCast(lexer.tokenEnd(source, .number, bs));
                            const ce = try sink.allocPrint(gpa, "raw pixel literal '{s}' in '{s}:' prop of {s} (uses theme '{s}')", .{ raw_px, prop_name, elem_name, tname });
                            const tip = try sink.allocPrint(gpa, "Use a token from `{s}.*` or wrap explicitly in `raw({s})`.", .{ tname, raw_px });
                            try sink.emit(gpa, source, bs, be, "E_RAW_STYLE_TOKEN", "raw pixel literal forbidden in view prop when `uses` theme is active", ce, tip, null);
                        }
                        v += 1;
                    }
                }

                i = if (val_end < end and tags[val_end] == .comma) val_end + 1 else val_end;
                continue;
            }
        }
        i += 1;
    }

    if (requires_label and !has_valid_label) {
        const bs = starts[elem_tok];
        const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
        const ce = try sink.allocPrint(gpa, "interactive element '{s}' is missing required `label:` prop", .{elem_name});
        const tip = try sink.allocPrint(gpa, "Add a non-empty `label: \"...\"` prop to `{s}` for screen-reader and agent accessibility.", .{elem_name});
        try sink.emit(gpa, source, bs, be, "E_A11Y_MISSING", "interactive element missing accessible `label:` prop", ce, tip, null);
    }
}

fn isInteractiveElement(name: []const u8) bool {
    return std.mem.eql(u8, name, "Button") or
        std.mem.eql(u8, name, "TextInput") or
        std.mem.eql(u8, name, "Dialog") or
        std.mem.eql(u8, name, "Popover") or
        std.mem.eql(u8, name, "Menu");
}
