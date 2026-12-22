//! Deduplicated Atomic CSS Rule Compiler + Containment & Hot-Loop Toggle Classes.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const u = @import("emit_util.zig");
const tok = @import("emit_css_tokens.zig");
const css_state = @import("emit_css_state.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
pub const StateKind = tok.StateKind;

pub const AtomicRule = struct {
    state: StateKind,
    decl: []u8,
    wrapper: []u8 = "",
};

pub const CssOutput = struct {
    css: []u8,
    unique_class_count: usize,
    total_rule_count: usize,
    theme_token_count: usize,
    dark_token_count: usize,
    rule_index: std.StringHashMapUnmanaged(u32) = .empty,
    rule_keys: std.ArrayList([]u8) = .empty,
    recipe_classes: std.StringHashMapUnmanaged(std.ArrayList(u32)) = .empty,
    recipe_keys: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *CssOutput, gpa: std.mem.Allocator) void {
        gpa.free(self.css);
        for (self.rule_keys.items) |k| gpa.free(k);
        self.rule_keys.deinit(gpa);
        self.rule_index.deinit(gpa);
        var it = self.recipe_classes.valueIterator();
        while (it.next()) |list| list.deinit(gpa);
        self.recipe_classes.deinit(gpa);
        for (self.recipe_keys.items) |k| gpa.free(k);
        self.recipe_keys.deinit(gpa);
    }

    pub fn lookupClass(self: *const CssOutput, state: StateKind, decl: []const u8) ?u32 {
        var stack_buf: [512]u8 = undefined;
        const prefix = state.keyPrefix();
        if (prefix.len + decl.len <= stack_buf.len) {
            @memcpy(stack_buf[0..prefix.len], prefix);
            @memcpy(stack_buf[prefix.len .. prefix.len + decl.len], decl);
            return self.rule_index.get(stack_buf[0 .. prefix.len + decl.len]);
        }
        return null;
    }

    pub fn appendStyleClasses(self: *const CssOutput, gpa: std.mem.Allocator, out: *std.ArrayList(u8), style_name: []const u8, variants: []const []const u8) !void {
        if (self.recipe_classes.get(style_name)) |base_list| {
            for (base_list.items) |cid| try appendClassName(gpa, out, cid);
        }
        for (variants) |variant| {
            const key = try std.fmt.allocPrint(gpa, "{s}::{s}", .{ style_name, variant });
            defer gpa.free(key);
            if (self.recipe_classes.get(key)) |vlist| {
                for (vlist.items) |cid| try appendClassName(gpa, out, cid);
            }
        }
        try self.dedupClassBuf(gpa, out);
    }

    pub fn dedupClassBuf(self: *const CssOutput, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        if (out.items.len == 0) return;
        var resolved: std.ArrayList(u32) = .empty;
        defer resolved.deinit(gpa);
        var prop_pos: std.StringHashMapUnmanaged(usize) = .empty;
        defer prop_pos.deinit(gpa);
        var it = std.mem.tokenizeScalar(u8, out.items, ' ');
        while (it.next()) |tok_s| {
            if (tok_s.len < 2 or tok_s[0] != 'b') continue;
            const cid = std.fmt.parseInt(u32, tok_s[1..], 10) catch continue;
            const pk = if (cid < self.rule_keys.items.len) blk: {
                const rk = self.rule_keys.items[cid];
                const bar = std.mem.lastIndexOfScalar(u8, rk, '|') orelse 0;
                const col = std.mem.indexOfScalarPos(u8, rk, bar, ':');
                break :blk if (col) |c| rk[0..c] else rk;
            } else "";
            if (pk.len > 0) {
                if (prop_pos.get(pk)) |pos| {
                    resolved.items[pos] = cid;
                    continue;
                }
                try prop_pos.put(gpa, pk, resolved.items.len);
            }
            try resolved.append(gpa, cid);
        }
        out.clearRetainingCapacity();
        for (resolved.items) |cid| try appendClassName(gpa, out, cid);
    }

    pub fn appendClassId(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cid: u32) !void {
        try appendClassName(gpa, out, cid);
    }
};

fn appendClassName(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cid: u32) !void {
    if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
    var buf: [24]u8 = undefined;
    try out.appendSlice(gpa, std.fmt.bufPrint(&buf, "b{d}", .{cid}) catch unreachable);
}

const Compiler = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    themes: tok.ThemeBank = .{},
    rules: std.ArrayList(AtomicRule) = .empty,
    rule_index: std.StringHashMapUnmanaged(u32) = .empty,
    rule_keys: std.ArrayList([]u8) = .empty,
    recipe_classes: std.StringHashMapUnmanaged(std.ArrayList(u32)) = .empty,
    recipe_keys: std.ArrayList([]u8) = .empty,
    total_rule_count: usize = 0,
    has_window: bool = false,
    has_slider: bool = false,
    has_routes: bool = false,

    fn deinitTransient(self: *Compiler) void {
        self.themes.deinit(self.gpa);
        for (self.rules.items) |r| {
            self.gpa.free(r.decl);
            if (r.wrapper.len > 0) self.gpa.free(r.wrapper);
        }
        self.rules.deinit(self.gpa);
    }

    fn deinitAll(self: *Compiler) void {
        self.deinitTransient();
        for (self.rule_keys.items) |k| self.gpa.free(k);
        self.rule_keys.deinit(self.gpa);
        self.rule_index.deinit(self.gpa);
        var it = self.recipe_classes.valueIterator();
        while (it.next()) |list| list.deinit(self.gpa);
        self.recipe_classes.deinit(self.gpa);
        for (self.recipe_keys.items) |k| self.gpa.free(k);
        self.recipe_keys.deinit(self.gpa);
    }

    fn slice(self: *const Compiler, idx: usize) []const u8 {
        return lexer.sliceOf(self.source, self.tokens, idx);
    }

    fn internRule(self: *Compiler, state: StateKind, wrapper: []const u8, decl: []const u8, recipe_key: ?[]const u8) !u32 {
        self.total_rule_count += 1;
        const prefix = state.keyPrefix();
        const key = if (wrapper.len > 0)
            try std.fmt.allocPrint(self.gpa, "{s}|{s}{s}", .{ wrapper, prefix, decl })
        else
            try std.fmt.allocPrint(self.gpa, "{s}{s}", .{ prefix, decl });

        const cid: u32 = if (self.rule_index.get(key)) |existing| blk: {
            self.gpa.free(key);
            break :blk existing;
        } else blk: {
            errdefer self.gpa.free(key);
            try self.rules.ensureUnusedCapacity(self.gpa, 1);
            try self.rule_keys.ensureUnusedCapacity(self.gpa, 1);
            try self.rule_index.ensureUnusedCapacity(self.gpa, 1);
            const new_id: u32 = @intCast(self.rules.items.len);
            const decl_copy = try self.gpa.dupe(u8, decl);
            errdefer self.gpa.free(decl_copy);
            const wrap_copy: []u8 = if (wrapper.len > 0) try self.gpa.dupe(u8, wrapper) else "";
            self.rules.appendAssumeCapacity(.{ .state = state, .decl = decl_copy, .wrapper = wrap_copy });
            self.rule_keys.appendAssumeCapacity(key);
            self.rule_index.putAssumeCapacity(key, new_id);
            break :blk new_id;
        };

        if (recipe_key) |rk| try self.attachRecipeClass(rk, cid);
        return cid;
    }

    fn attachRecipeClass(self: *Compiler, recipe_key: []const u8, cid: u32) !void {
        if (self.recipe_classes.getPtr(recipe_key)) |list| {
            for (list.items) |existing| if (existing == cid) return;
            try list.append(self.gpa, cid);
            return;
        }
        const key_copy = try self.gpa.dupe(u8, recipe_key);
        errdefer self.gpa.free(key_copy);
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(self.gpa);
        try list.append(self.gpa, cid);
        try self.recipe_classes.ensureUnusedCapacity(self.gpa, 1);
        try self.recipe_keys.append(self.gpa, key_copy);
        self.recipe_classes.putAssumeCapacity(key_copy, list);
    }

    fn compileStyleBlock(self: *Compiler, recipe_key: []const u8, state: StateKind, wrapper: []const u8, start: usize, limit: usize) std.mem.Allocator.Error!void {
        var i = start;
        while (i < limit) {
            i = u.skipComments(self.tags, i, limit);
            if (i >= limit) break;
            const tag = self.tags[i];
            if (tok.tokenToStateKind(tag, self.slice(i))) |nested| {
                const brace = u.skipComments(self.tags, i + 1, limit);
                if (brace < limit and self.tags[brace] == .l_brace) {
                    const close = u.findMatchingBrace(self.tags, brace, limit) orelse break;
                    try self.compileStyleBlock(recipe_key, nested, wrapper, brace + 1, close);
                    i = close + 1;
                    continue;
                }
            }
            if (tag == .kw_container or tag == .kw_at) {
                const at_rule: []const u8 = if (tag == .kw_container) "@container" else "@media";
                if (try css_state.parseQueryBlock(self.gpa, self.source, self.tokens, i, limit, at_rule)) |qb| {
                    defer self.gpa.free(qb.wrapper);
                    try self.compileStyleBlock(recipe_key, state, qb.wrapper, qb.body_start, qb.body_end);
                    i = qb.body_end + 1;
                    continue;
                }
            }
            if (tag == .kw_match) {
                var j = i + 1;
                while (j < limit and self.tags[j] != .l_brace) : (j += 1) {}
                if (j < limit and self.tags[j] == .l_brace) {
                    const close = u.findMatchingBrace(self.tags, j, limit) orelse break;
                    try self.compileMatchArms(recipe_key, j + 1, close);
                    i = close + 1;
                    continue;
                }
            }
            if (tag == .ident or tag == .kw_active or tag == .kw_disabled or tag == .kw_checked or tag == .kw_selected or tag == .kw_open) {
                const colon = u.skipComments(self.tags, i + 1, limit);
                if (colon < limit and self.tags[colon] == .colon) {
                    const prop = self.slice(i);
                    const vs = u.skipComments(self.tags, colon + 1, limit);
                    const ve = u.scanLineEnd(self.source, self.tokens, self.tags, vs, limit);
                    try self.lowerStyleProp(prop, vs, ve, state, wrapper, recipe_key);
                    i = ve;
                    continue;
                }
            }
            i += 1;
        }
    }

    fn compileMatchArms(self: *Compiler, style_name: []const u8, start: usize, limit: usize) std.mem.Allocator.Error!void {
        var i = start;
        while (i < limit) {
            i = u.skipComments(self.tags, i, limit);
            if (i >= limit) break;
            const pat_start = i;
            while (i < limit and self.tags[i] != .fat_arrow and self.tags[i] != .l_brace) : (i += 1) {}
            if (i >= limit or self.tags[i] != .fat_arrow) {
                i += 1;
                continue;
            }
            const pat_end = i;
            const brace = u.skipComments(self.tags, i + 1, limit);
            if (brace >= limit or self.tags[brace] != .l_brace) {
                i = brace;
                continue;
            }
            const close = u.findMatchingBrace(self.tags, brace, limit) orelse break;
            var pat_buf: std.ArrayList(u8) = .empty;
            defer pat_buf.deinit(self.gpa);
            for (pat_start..pat_end) |p| {
                if (self.tags[p] != .comment) try pat_buf.appendSlice(self.gpa, self.slice(p));
            }
            const arm_key = try std.fmt.allocPrint(self.gpa, "{s}::{s}", .{ style_name, pat_buf.items });
            defer self.gpa.free(arm_key);
            try self.compileStyleBlock(arm_key, .none, "", brace + 1, close);
            i = close + 1;
        }
    }

    fn compileViewLayoutProps(self: *Compiler, body_start: usize, end_tok: usize) !void {
        var i = body_start + 1;
        const limit = if (end_tok > 0) end_tok - 1 else 0;
        while (i < limit) {
            i = u.skipComments(self.tags, i, limit);
            if (i >= limit) break;
            if (self.tags[i] == .annotation and std.mem.eql(u8, self.slice(i), "@window")) { self.has_window = true; i += 1; continue; }
            if (self.tags[i] == .ident) {
                const name = self.slice(i);
                const next = u.skipComments(self.tags, i + 1, limit);
                if (next < limit and (self.tags[next] == .l_paren or self.tags[next] == .l_brace)) {
                    if (std.mem.eql(u8, name, "Stack")) _ = try self.internRule(.none, "", "display:flex", null);
                    if (std.mem.eql(u8, name, "Grid")) _ = try self.internRule(.none, "", "display:grid", null);
                    if (std.mem.eql(u8, name, "Slider")) self.has_slider = true;
                    if (self.tags[next] == .l_brace) { i = next + 1; continue; }
                    const close = u.findMatchingParen(self.tags, next, limit) orelse { i += 1; continue; };
                    var p = next + 1;
                    var pdepth: usize = 0;
                    while (p < close) {
                        if (self.tags[p] == .l_paren) { pdepth += 1; p += 1; continue; }
                        if (self.tags[p] == .r_paren) { if (pdepth > 0) pdepth -= 1; p += 1; continue; }
                        if (pdepth == 0 and self.tags[p] == .ident) {
                            const colon = u.skipComments(self.tags, p + 1, close);
                            if (colon < close and self.tags[colon] == .colon) {
                                const prop = self.slice(p);
                                const vs = u.skipComments(self.tags, colon + 1, close);
                                const ve = u.scanPropEnd(self.tags, vs, close);
                                if (tok.isViewStyleProp(prop)) try self.lowerStyleProp(prop, vs, ve, .none, "", null);
                                p = if (ve < close and self.tags[ve] == .comma) ve + 1 else ve;
                                continue;
                            }
                        }
                        p += 1;
                    }
                    i = close + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    fn lowerStyleProp(self: *Compiler, prop: []const u8, vs: usize, ve: usize, state: StateKind, wrapper: []const u8, recipe_key: ?[]const u8) !void {
        const decl = (try css_state.formatStyleDecl(self.gpa, self.source, self.tokens, prop, vs, ve)) orelse return;
        defer self.gpa.free(decl);
        _ = try self.internRule(state, wrapper, decl, recipe_key);
    }

    fn emitCssBytes(self: *const Compiler) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        try out.ensureTotalCapacity(self.gpa, 1280 + self.rules.items.len * 36);

        try self.themes.emitRootVars(self.gpa, &out);

        // Base reset + BiDi-safe focus ring + top-layer dialog/popover + hot-loop atomic toggle classes
        try out.appendSlice(
            self.gpa,
            "*,*::before,*::after{box-sizing:border-box;margin:0}\n" ++
                "body{background-color:var(--bg,#ffffff);color:var(--fg,#09090b);font-family:system-ui,-apple-system,sans-serif;line-height:1.5}\n" ++
                "input::placeholder,textarea::placeholder{color:var(--fg-muted,var(--muted-fg,#71717a));opacity:1}\n" ++
                ":focus-visible{outline:2px solid var(--ring,#18181b);outline-offset:2px}\n" ++
                "input:focus-visible,textarea:focus-visible,select:focus-visible{outline:none;border-color:var(--ring,#18181b);box-shadow:0 0 0 3px color-mix(in srgb,var(--ring,#18181b) 24%,transparent)}\n" ++
                "dialog{max-width:calc(100vw - 24px);box-sizing:border-box}\n" ++
                "dialog::backdrop{background:rgba(0,0,0,0.45)}\n" ++
                "[popover]:popover-open{display:block}\n" ++
                ".b-sel{outline:2px solid var(--accent,#6ee7b7);background-color:var(--surface,rgba(110,231,183,0.12))}\n" ++
                ".b-act{font-weight:600}\n" ++
                ".b-pend{opacity:0.75}\n",
        );

        // Strict layout containment & compositor promotion for @window containers/rows & fixed-size cards
        if (self.has_window) {
            try out.appendSlice(
                self.gpa,
                ".b-win{position:relative;overflow-y:auto;contain:strict;flex:1 1 320px;min-width:280px}\n" ++
                    ".b-win-in{position:absolute;inset-inline:0;top:0;will-change:transform}\n" ++
                    ".b-row{display:flex;align-items:center;gap:8px;contain:strict;will-change:transform}\n" ++
                    ".b-card{display:flex;align-items:center;gap:6px;contain:strict;height:48px}\n" ++
                    "[data-hull-list]{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:6px;flex:3 1 0;min-width:0;contain:layout style}\n",
            );
        }

        // Deduplicated atomic rules `.b0`, `.b1`, ...
        var id_buf: [24]u8 = undefined;
        for (self.rules.items, 0..) |rule, idx| {
            const cls = std.fmt.bufPrint(&id_buf, ".b{d}", .{idx}) catch unreachable;
            try css_state.emitRuleWithWrapper(self.gpa, &out, rule.state, rule.wrapper, cls, rule.decl);
        }

        if (self.has_slider) {
            try out.appendSlice(
                self.gpa,
                "[role=\"slider\"]{background-image:linear-gradient(to right,var(--primary) var(--b-val,50%),transparent var(--b-val,50%))}\n" ++
                    "[role=\"slider\"]>*{position:absolute;top:50%;left:var(--b-val,50%);transform:translate(-50%,-50%);pointer-events:none}\n",
            );
        }
        if (self.has_routes) {
            try out.appendSlice(
                self.gpa,
                ":where([data-hull-route-link][aria-current=\"page\"]:not([role=\"option\"]):not([role=\"menuitem\"])){background:var(--primary,#18181b);color:var(--primary-fg,#fafafa);border-color:var(--primary,#18181b)}\n",
            );
        }
        try out.appendSlice(self.gpa, "[hidden][hidden]{display:none}\n");
        return out.toOwnedSlice(self.gpa);
    }
};

pub fn emitCss(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !CssOutput {
    var compiler: Compiler = .{
        .gpa = gpa,
        .source = source,
        .tokens = &unit.tokens,
        .tags = unit.tokens.items(.tag),
    };
    errdefer compiler.deinitAll();

    const kinds = unit.parse.decls.items(.kind);
    const name_ids = unit.parse.decls.items(.name_id);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    const end_toks = unit.parse.decls.items(.end_tok);

    for (kinds, 0..) |k, idx| if (k == .theme) try compiler.themes.compileTheme(gpa, source, &unit.tokens, body_starts[idx], end_toks[idx]);
    for (kinds) |k| if (k == .route) { compiler.has_routes = true; break; };
    for (kinds, 0..) |k, idx| if (k == .style) try compiler.compileStyleBlock(unit.pool.slice(name_ids[idx]), .none, "", body_starts[idx] + 1, if (end_toks[idx] > 0) end_toks[idx] - 1 else 0);
    for (kinds, 0..) |k, idx| if (k == .view) try compiler.compileViewLayoutProps(body_starts[idx], end_toks[idx]);

    const css = try compiler.emitCssBytes();
    const out: CssOutput = .{
        .css = css,
        .unique_class_count = compiler.rules.items.len,
        .total_rule_count = compiler.total_rule_count,
        .theme_token_count = compiler.themes.light.items.len,
        .dark_token_count = compiler.themes.dark.items.len,
        .rule_index = compiler.rule_index,
        .rule_keys = compiler.rule_keys,
        .recipe_classes = compiler.recipe_classes,
        .recipe_keys = compiler.recipe_keys,
    };
    compiler.rule_index = .empty;
    compiler.rule_keys = .empty;
    compiler.recipe_classes = .empty;
    compiler.recipe_keys = .empty;
    compiler.deinitTransient();
    return out;
}
