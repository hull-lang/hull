//! Lightweight compile-time style & theme token resolver for `hull-headless`.
//! Extracts layout (`dir`, `display`, `wrap`, `gap`, `pad`, `w`, `h`, `min_*`, `max_*`, `left`, `right`)
//! and paint (`bg`, `fg`, `border`, `radius`, `text_size`) properties from `style`
//! declarations and element props, resolving light/dark tokens via `ir.themes`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const sp = @import("style_props.zig");

const lexer = syntax.lexer;
const tu = ir_mod.tok_util;
const TokenList = lexer.TokenList;

pub const FlexDir = sp.FlexDir;
pub const WhiteSpace = sp.WhiteSpace;
pub const CssLen = sp.CssLen;
pub const BoxStyle = sp.BoxStyle;
pub const StylePatch = sp.StylePatch;
pub const resolvePx = sp.resolvePx;
pub const resolveColorHex = sp.resolveColorHex;

pub const MatchArm = struct {
    variant_key: []const u8,
    patch: StylePatch = .{},
};

pub const StyleDef = struct {
    name: []const u8,
    uses_theme: []const u8 = "",
    base: StylePatch = .{},
    arms_start: u32 = 0,
    arms_len: u16 = 0,
};

pub const StyleTable = struct {
    defs: std.ArrayList(StyleDef) = .empty,
    arms: std.ArrayList(MatchArm) = .empty,
    is_dark: bool = false,

    pub fn deinit(self: *StyleTable, gpa: std.mem.Allocator) void {
        self.defs.deinit(gpa);
        self.arms.deinit(gpa);
    }

    pub fn extract(
        gpa: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        themes: *const ir_mod.theme_ir.ThemeTable,
        is_dark: bool,
    ) !StyleTable {
        var tbl: StyleTable = .{ .is_dark = is_dark };
        errdefer tbl.deinit(gpa);

        const tokens = &unit.tokens;
        const tags = tokens.items(.tag);
        const decls = &unit.parse.decls;
        const kinds = decls.items(.kind);
        const name_ids = decls.items(.name_id);
        const start_toks = decls.items(.start_tok);
        const body_starts = decls.items(.body_start_tok);
        const end_toks = decls.items(.end_tok);

        for (kinds, 0..) |k, di| {
            if (k != .style) continue;
            var def: StyleDef = .{
                .name = unit.pool.slice(name_ids[di]),
                .arms_start = @intCast(tbl.arms.items.len),
            };
            var hi: usize = start_toks[di];
            while (hi < body_starts[di]) : (hi += 1) {
                if (tags[hi] == .kw_uses) {
                    const ti = tu.skipComments(tags, hi + 1, body_starts[di]);
                    if (ti < body_starts[di] and tags[ti] == .ident) {
                        def.uses_theme = lexer.sliceOf(source, tokens, ti);
                    }
                }
            }
            const b_start: usize = body_starts[di] + 1;
            const b_end: usize = end_toks[di] -| 1;
            try parseStyleBlock(gpa, source, tokens, themes, def.uses_theme, is_dark, b_start, b_end, &def.base, &tbl.arms);
            def.arms_len = @intCast(tbl.arms.items.len - def.arms_start);
            try tbl.defs.append(gpa, def);
        }
        return tbl;
    }

    pub fn resolveStyleRef(self: *const StyleTable, style_ref: []const u8, dst: *BoxStyle) void {
        const trimmed = std.mem.trim(u8, style_ref, " \t");
        if (trimmed.len == 0) return;
        const lp = std.mem.indexOfScalar(u8, trimmed, '(');
        const name = std.mem.trim(u8, if (lp) |idx| trimmed[0..idx] else trimmed, " \t");
        const args = if (lp) |idx| blk: {
            const rp = std.mem.lastIndexOfScalar(u8, trimmed, ')') orelse trimmed.len;
            break :blk if (rp > idx + 1) trimmed[idx + 1 .. rp] else "";
        } else "";

        const def = self.findDef(name) orelse return;
        def.base.applyTo(dst);

        if (def.arms_len > 0 and args.len > 0) {
            const arms = self.arms.items[def.arms_start .. def.arms_start + def.arms_len];
            var it = std.mem.tokenizeAny(u8, args, ", ");
            while (it.next()) |arg| {
                const bare = if (std.mem.lastIndexOfScalar(u8, arg, '.')) |d| arg[d + 1 ..] else arg;
                for (arms) |*arm| {
                    const arm_bare = if (std.mem.lastIndexOfScalar(u8, arm.variant_key, '.')) |d|
                        arm.variant_key[d + 1 ..]
                    else
                        arm.variant_key;
                    if (std.mem.eql(u8, arm.variant_key, arg) or std.mem.eql(u8, arm_bare, bare)) {
                        arm.patch.applyTo(dst);
                    }
                }
            }
        }
    }

    fn findDef(self: *const StyleTable, name: []const u8) ?*const StyleDef {
        for (self.defs.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }
};

fn parseStyleBlock(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
    start: usize,
    limit: usize,
    patch: *StylePatch,
    arms_out: ?*std.ArrayList(MatchArm),
) std.mem.Allocator.Error!void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        i = tu.skipComments(tags, i, limit);
        if (i >= limit) break;

        if (tags[i] == .kw_match) {
            var lb = i + 1;
            while (lb < limit and tags[lb] != .l_brace) : (lb += 1) {}
            if (lb < limit) {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse limit;
                if (arms_out) |ao| try parseMatchArms(gpa, source, tokens, themes, default_theme, is_dark, lb + 1, rb, ao);
                i = rb + 1;
                continue;
            }
        }

        if (tu.isWordTag(tags[i])) {
            const nxt = tu.skipComments(tags, i + 1, limit);
            if (nxt < limit and tags[nxt] == .l_brace) {
                const rb = tu.findMatchingBrace(tags, nxt, limit) orelse limit;
                i = rb + 1;
                continue;
            }
            if (nxt < limit and tags[nxt] == .colon) {
                const key = lexer.sliceOf(source, tokens, i);
                const vs = tu.skipComments(tags, nxt + 1, limit);
                var ve = vs;
                var pdepth: usize = 0;
                while (ve < limit) : (ve += 1) {
                    if (tags[ve] == .l_paren) {
                        pdepth += 1;
                    } else if (tags[ve] == .r_paren and pdepth > 0) {
                        pdepth -= 1;
                    } else if (pdepth == 0 and ve > vs) {
                        if (lexer.hasNewlineBetween(source, tokens, ve - 1, ve)) break;
                        if (tu.isWordTag(tags[ve])) {
                            const peek = tu.skipComments(tags, ve + 1, limit);
                            if (peek < limit and tags[peek] == .colon) break;
                        }
                    }
                }
                while (ve > vs and tags[ve - 1] == .comment) : (ve -= 1) {}
                const raw = tu.sliceRange(source, tokens, vs, ve);
                sp.applyKeyVal(key, raw, themes, default_theme, is_dark, patch);
                i = ve;
                continue;
            }
        }
        i += 1;
    }
}

fn parseMatchArms(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
    start: usize,
    limit: usize,
    arms_out: *std.ArrayList(MatchArm),
) std.mem.Allocator.Error!void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        i = tu.skipComments(tags, i, limit);
        if (i >= limit) break;
        const pat_start = i;
        var arrow = i;
        while (arrow < limit and tags[arrow] != .fat_arrow and tags[arrow] != .l_brace) : (arrow += 1) {}
        if (arrow >= limit or tags[arrow] != .fat_arrow) break;
        const key = std.mem.trim(u8, tu.sliceRange(source, tokens, pat_start, arrow), " \t");
        const lb = tu.skipComments(tags, arrow + 1, limit);
        if (lb < limit and tags[lb] == .l_brace) {
            const rb = tu.findMatchingBrace(tags, lb, limit) orelse limit;
            var arm: MatchArm = .{ .variant_key = key };
            try parseStyleBlock(gpa, source, tokens, themes, default_theme, is_dark, lb + 1, rb, &arm.patch, null);
            try arms_out.append(gpa, arm);
            i = rb + 1;
            continue;
        }
        i = arrow + 1;
    }
}

pub fn applyDirectProp(
    key: []const u8,
    raw: []const u8,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
    dst: *BoxStyle,
) void {
    var patch: StylePatch = .{};
    sp.applyKeyVal(key, raw, themes, default_theme, is_dark, &patch);
    patch.applyTo(dst);
}
