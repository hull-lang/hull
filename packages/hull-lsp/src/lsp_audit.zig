//! In-memory 5-gate `slab/audit` JSON-RPC handler & `use "..."` capability hover.
//! Pure over `slab_syntax`, `slab_fmt`, and `slab_verify` (zero OS I/O, zero process boot).

const std = @import("std");
const syntax = @import("hull_syntax");
const fmt_mod = @import("hull_fmt");
const verify_mod = @import("hull_verify");
const lsp_budget = @import("lsp_budget.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;

pub const Capabilities = packed struct(u8) {
    uses_pure: bool = false, uses_dom: bool = false, uses_gpu: bool = false,
    uses_net: bool = false, uses_persist: bool = false, uses_hitch: bool = false,
    _pad: u2 = 0,

    pub fn bits(self: Capabilities) u8 { return @as(u8, @bitCast(self)) & 0x3F; }
    pub fn fromBits(raw: u8) Capabilities { return @bitCast(raw & 0x3F); }
    pub fn escalatedOver(self: Capabilities, allowed: Capabilities) Capabilities { return fromBits(self.bits() & ~allowed.bits()); }
    pub fn isEmpty(self: Capabilities) bool { return self.bits() == 0; }
    pub fn toNames(self: Capabilities, out: *[6][]const u8) []const []const u8 {
        const entries = .{
            .{ self.uses_dom, "dom" }, .{ self.uses_gpu, "gpu" }, .{ self.uses_hitch, "hitch" },
            .{ self.uses_net, "net" }, .{ self.uses_persist, "persist" }, .{ self.uses_pure, "pure" },
        };
        var n: usize = 0;
        inline for (entries) |e| if (e[0]) { out[n] = e[1]; n += 1; };
        return out[0..n];
    }
    pub fn recommendedSeal(self: Capabilities) []const u8 {
        if (self.uses_net or self.uses_persist or self.uses_hitch) return "full";
        if (self.uses_gpu) return "charts";
        return if (self.uses_dom) "ui" else "pure";
    }
};

pub const SEAL_PURE: Capabilities = .{ .uses_pure = true };
pub const SEAL_UI: Capabilities = .{ .uses_pure = true, .uses_dom = true };
pub const SEAL_CHARTS: Capabilities = .{ .uses_pure = true, .uses_dom = true, .uses_gpu = true };
pub const SEAL_FULL: Capabilities = Capabilities.fromBits(0x3F);

pub fn parseSeal(name: []const u8) ?Capabilities {
    if (std.mem.eql(u8, name, "pure")) return SEAL_PURE;
    if (std.mem.eql(u8, name, "ui")) return SEAL_UI;
    if (std.mem.eql(u8, name, "charts")) return SEAL_CHARTS;
    if (std.mem.eql(u8, name, "full")) return SEAL_FULL;
    return null;
}

pub fn scanCapabilities(src: []const u8, unit: *const syntax.ParsedUnit) Capabilities {
    var caps: Capabilities = .{};
    const tags, const decls = .{ unit.tokens.items(.tag), &unit.parse.decls };
    const kinds = decls.items(.kind);
    if (kinds.len == 0) caps.uses_pure = true;
    for (kinds, 0..) |kind, di| {
        const st: usize = decls.items(.start_tok)[di];
        const bt: usize = decls.items(.body_start_tok)[di];
        const et: usize = @min(@as(usize, decls.items(.end_tok)[di]), tags.len);
        switch (kind) {
            .wire, .query, .stream => caps.uses_net = true,
            .hitch => caps.uses_hitch = true,
            .hull => { caps.uses_pure = true; if (decls.items(.persist)[di]) caps.uses_persist = true; },
            .action => {
                caps.uses_pure = true;
                if (decls.items(.is_optimistic)[di]) caps.uses_net = true;
                scanActionEffects(&unit.tokens, st, @min(bt, et), &caps);
            },
            .view => { caps.uses_pure = true; scanViewSurface(src, &unit.tokens, bt, et, &caps); },
            .route => { caps.uses_pure = true; caps.uses_dom = true; },
            .use_decl, .budget, .theme, .style, .enum_decl, .machine, .spec, .test_block, .fuzz_block, .bench_block => caps.uses_pure = true,
        }
    }
    return caps;
}

fn scanActionEffects(tokens: *const lexer.TokenList, start: usize, limit: usize, caps: *Capabilities) void {
    const tags = tokens.items(.tag);
    for (start..limit) |i| if (tags[i] == .kw_effects) {
        const j = skipComments(tags, i + 1, limit);
        if (j >= limit or tags[j] == .kw_pure) return;
        if (j + 2 < limit and tags[j + 1] == .dot) caps.uses_net = true else caps.uses_hitch = true;
        return;
    };
}

fn scanViewSurface(src: []const u8, tokens: *const lexer.TokenList, body_start: usize, end_tok: usize, caps: *Capabilities) void {
    const tags = tokens.items(.tag);
    var saw_surface = false;
    for (body_start..end_tok) |i| if (tags[i] == .annotation) {
        const ann = lexer.sliceOf(src, tokens, i);
        if (std.mem.eql(u8, ann, "@dom")) { caps.uses_dom = true; saw_surface = true; }
        else if (std.mem.eql(u8, ann, "@canvas")) { caps.uses_gpu = true; saw_surface = true; }
    };
    if (!saw_surface) caps.uses_dom = true;
}

/// Returns capability-fingerprint hover markdown when cursor rests on a `use "..."` declaration.
pub fn tryUseCapHover(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, tok_idx: usize) !?[]u8 {
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    var use_di: ?usize = null;
    for (d.items(.kind), d.items(.start_tok), d.items(.end_tok), 0..) |k, st, et, di| if (k == .use_decl and tok_idx >= st and tok_idx < et) { use_di = di; break; };
    const di = use_di orelse return null;
    var spec: []const u8 = "";
    for (d.items(.start_tok)[di]..@min(@as(usize, d.items(.end_tok)[di]), tags.len)) |ti| if (tags[ti] == .string) { spec = lexer.sliceOf(src, tokens, ti); break; };
    const caps = scanCapabilities(src, unit);
    var name_buf: [6][]const u8 = undefined;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "**Capability Boundary** (`use {s}`)\n- Active capabilities: `[", .{if (spec.len > 0) spec else "\"...\""});
    for (caps.toNames(&name_buf), 0..) |nm, idx| { if (idx > 0) try out.appendSlice(gpa, ", "); try out.appendSlice(gpa, nm); }
    try out.print(gpa, "]`\n- 6-bit fingerprint: `pure:{s}` · `dom:{s}` · `gpu:{s}` · `net:{s}` · `persist:{s}` · `hitch:{s}`\n- Recommended seal: `--seal={s}`\n- Import boundary: Enforced statically by `slab/audit` and `hull lock` (`E_CAP_ESCALATION` on ceiling breach).", .{
        yn(caps.uses_pure), yn(caps.uses_dom), yn(caps.uses_gpu), yn(caps.uses_net), yn(caps.uses_persist), yn(caps.uses_hitch), caps.recommendedSeal(),
    });
    return try out.toOwnedSlice(gpa);
}

pub fn errorResult(gpa: std.mem.Allocator, id: []const u8, msg: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"error\":{{\"code\":-32602,\"message\":", .{id});
    try appendJsonStr(gpa, &out, msg);
    try out.appendSlice(gpa, "}}");
    return out.toOwnedSlice(gpa);
}

const FmtCheck = struct { ok: bool, diff_line: ?u32 = null, diff_byte: ?usize = null, byte_diff: i64 = 0 };
const BREAKPOINTS = [_]struct { name: []const u8, width: u32, height: u32 }{
    .{ .name = "mobile", .width = 375, .height = 812 },
    .{ .name = "tablet", .width = 768, .height = 1024 },
    .{ .name = "desktop", .width = 1280, .height = 800 },
};
const BpCounts = struct {
    overflow: u32 = 0, tap: u32 = 0, zero_box: u32 = 0, a11y: u32 = 0,
    fn violations(self: BpCounts) u32 { return self.overflow + self.tap + self.zero_box + self.a11y; }
};
const LayoutCheck = struct {
    bps: [3]BpCounts = .{ .{}, .{}, .{} },
    fn totals(self: LayoutCheck) BpCounts {
        var t: BpCounts = .{};
        for (self.bps) |b| { t.overflow += b.overflow; t.tap += b.tap; t.zero_box += b.zero_box; t.a11y += b.a11y; }
        return t;
    }
    fn ok(self: LayoutCheck) bool { return self.totals().violations() == 0; }
};

/// Runs all 5 audit gates (`fmt`, `verify`, `budget`, `layout`, `caps`) on an in-memory document.
pub fn runAuditJsonRpc(gpa: std.mem.Allocator, id: []const u8, uri: []const u8, src: []const u8, vopts: verify_mod.VerifyOptions, seal_opt: ?[]const u8) ![]u8 {
    const seal_name = seal_opt orelse "full";
    const seal_ceiling = parseSeal(seal_name) orelse return errorResult(gpa, id, "unknown seal (expected pure, ui, charts, or full)");

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    const fmt_res = try checkFmt(gpa, src, &unit.tokens);
    var opts = vopts;
    opts.entry_is_external = opts.entry_is_external or verify_mod.lint_file_size.isExternalDepPath(uri);
    var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, opts);
    defer vrep.deinit(gpa);
    const parse_errs = unit.parse.diagnostics.items.len;
    var verify_errs: usize = 0;
    for (vrep.diagnostics.items) |d| if (!d.isWarning()) { verify_errs += 1; };
    const total_errs = parse_errs + verify_errs;
    const verify_ok = total_errs == 0;

    var metrics: lsp_budget.BudgetMetrics = .{};
    var limits: lsp_budget.BudgetLimits = .{};
    var lay: LayoutCheck = .{};
    var budget_ok, var layout_ok = .{ false, false };
    if (parse_errs == 0) {
        metrics = try lsp_budget.measureMetrics(gpa, src, &unit, &vrep);
        limits = lsp_budget.collectEffectiveLimits(src, &unit, &vrep, vopts.budget);
        budget_ok = lsp_budget.withinLimit(metrics.hull_bytes, limits.hull_bytes) and
            lsp_budget.withinLimit(metrics.tables, lsp_budget.optU64(limits.tables)) and
            lsp_budget.withinLimit(metrics.gpu_canvases, lsp_budget.optU64(limits.gpu_canvases)) and
            lsp_budget.withinLimit(metrics.view_nodes, lsp_budget.optU64(limits.view_nodes)) and
            lsp_budget.withinLimit(metrics.machines, lsp_budget.optU64(limits.machines));
        lay = checkLayout(src, &unit);
        layout_ok = lay.ok();
    }

    const caps = scanCapabilities(src, &unit);
    const escalated = caps.escalatedOver(seal_ceiling);
    const caps_ok = escalated.isEmpty();
    const all_ok = fmt_res.ok and verify_ok and budget_ok and layout_ok and caps_ok;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"ok\":{s},\"uri\":", .{ id, boolStr(all_ok) });
    try appendJsonStr(gpa, &out, uri);
    try out.print(gpa, ",\"gates\":{{\"fmt\":{{\"ok\":{s},\"diff_line\":", .{boolStr(fmt_res.ok)});
    if (fmt_res.diff_line) |l| try out.print(gpa, "{d}", .{l}) else try out.appendSlice(gpa, "null");
    try out.appendSlice(gpa, ",\"diff_byte\":");
    if (fmt_res.diff_byte) |b| try out.print(gpa, "{d}", .{b}) else try out.appendSlice(gpa, "null");
    try out.print(gpa, ",\"byte_diff\":{d}}},\"verify\":{{\"ok\":{s},\"error_count\":{d},\"codes\":[", .{
        fmt_res.byte_diff, boolStr(verify_ok), total_errs,
    });
    const diag_lists = [_][]const syntax.ast.Diagnostic{ unit.parse.diagnostics.items, vrep.diagnostics.items };
    var idx: usize = 0;
    for (diag_lists) |list| for (list) |d| {
        if (idx > 0) try out.append(gpa, ',');
        idx += 1;
        try appendJsonStr(gpa, &out, d.code);
    };
    try out.appendSlice(gpa, "],\"diagnostics\":[");
    idx = 0;
    for (diag_lists) |list| for (list) |d| {
        if (idx > 0) try out.append(gpa, ',');
        idx += 1;
        try out.appendSlice(gpa, "{\"code\":"); try appendJsonStr(gpa, &out, d.code);
        try out.print(gpa, ",\"severity\":\"{s}\",\"line\":{d},\"col\":{d},\"message\":", .{ if (d.isWarning()) "warning" else "error", d.line, d.col });
        try appendJsonStr(gpa, &out, d.message); try out.append(gpa, '}');
    };
    try out.appendSlice(gpa, "]},\"budget\":");
    if (parse_errs == 0) {
        try out.print(gpa, "{{\"ok\":{s},\"hull_bytes\":", .{boolStr(budget_ok)});
        try appendMetric(gpa, &out, metrics.hull_bytes, limits.hull_bytes);
        try out.appendSlice(gpa, ",\"tables\":"); try appendMetric(gpa, &out, metrics.tables, lsp_budget.optU64(limits.tables));
        try out.appendSlice(gpa, ",\"gpu_canvases\":"); try appendMetric(gpa, &out, metrics.gpu_canvases, lsp_budget.optU64(limits.gpu_canvases));
        try out.appendSlice(gpa, ",\"view_nodes\":"); try appendMetric(gpa, &out, metrics.view_nodes, lsp_budget.optU64(limits.view_nodes));
        try out.appendSlice(gpa, ",\"machines\":"); try appendMetric(gpa, &out, metrics.machines, lsp_budget.optU64(limits.machines));
        try out.append(gpa, '}');
    } else try out.appendSlice(gpa, "{\"ok\":false,\"skipped\":true}");

    try out.appendSlice(gpa, ",\"layout\":");
    if (parse_errs == 0) {
        const lt = lay.totals();
        try out.print(gpa, "{{\"ok\":{s},\"view_nodes\":{d},\"violations\":{d},\"overflow\":{d},\"tap\":{d},\"zero_box\":{d},\"a11y\":{d},\"breakpoints\":[", .{
            boolStr(layout_ok), metrics.view_nodes, lt.violations(), lt.overflow, lt.tap, lt.zero_box, lt.a11y,
        });
        for (BREAKPOINTS, 0..) |bp, bi| {
            const c = lay.bps[bi];
            if (bi > 0) try out.append(gpa, ',');
            try out.print(gpa, "{{\"name\":\"{s}\",\"width\":{d},\"height\":{d},\"ok\":{s},\"overflow\":{d},\"tap\":{d},\"zero_box\":{d},\"a11y\":{d}}}", .{
                bp.name, bp.width, bp.height, boolStr(c.violations() == 0), c.overflow, c.tap, c.zero_box, c.a11y,
            });
        }
        try out.appendSlice(gpa, "]}");
    } else try out.appendSlice(gpa, "{\"ok\":false,\"skipped\":true,\"view_nodes\":0,\"violations\":0,\"overflow\":0,\"tap\":0,\"zero_box\":0,\"a11y\":0,\"breakpoints\":[]}");

    try out.print(gpa, ",\"caps\":{{\"ok\":{s},\"seal\":", .{boolStr(caps_ok)});
    try appendJsonStr(gpa, &out, seal_name);
    try out.appendSlice(gpa, ",\"capabilities\":["); try appendCapList(gpa, &out, caps);
    try out.appendSlice(gpa, "],\"escalated\":["); try appendCapList(gpa, &out, escalated);
    try out.appendSlice(gpa, if (!caps_ok) "],\"code\":\"E_CAP_ESCALATION\"}}}}" else "]}}}}");
    return out.toOwnedSlice(gpa);
}

fn checkFmt(gpa: std.mem.Allocator, src: []const u8, tokens: *const lexer.TokenList) !FmtCheck {
    const formatted = try fmt_mod.format(gpa, src, tokens);
    defer gpa.free(formatted);
    if (std.mem.eql(u8, src, formatted)) return .{ .ok = true };
    const min_len = @min(src.len, formatted.len);
    var first_diff: usize = min_len;
    for (0..min_len) |i| if (src[i] != formatted[i]) { first_diff = i; break; };
    var line: u32 = 1;
    for (src[0..first_diff]) |c| if (c == '\n') { line += 1; };
    return .{ .ok = false, .diff_line = line, .diff_byte = first_diff, .byte_diff = @as(i64, @intCast(formatted.len)) - @as(i64, @intCast(src.len)) };
}

fn checkLayout(src: []const u8, unit: *const syntax.ParsedUnit) LayoutCheck {
    var out: LayoutCheck = .{};
    const tokens, const tags, const d = .{ &unit.tokens, unit.tokens.items(.tag), &unit.parse.decls };
    for (d.items(.kind), d.items(.body_start_tok), d.items(.end_tok)) |k, bs, et| {
        if (k != .view) continue;
        const limit: usize = @min(@as(usize, et) -| 1, tags.len);
        const Scope = struct { pad_x: f32 = 0, scrollable: bool = false };
        var scopes: [32]Scope = [_]Scope{.{}} ** 32;
        var depth: usize, var gpu_depth: ?usize = .{ 0, null };
        var pending_gpu, var entering_gpu = .{ false, false };
        var pending_scope: ?Scope = null;
        var i: usize = bs + 1;
        while (i < limit) : (i += 1) {
            if (tags[i] == .l_brace) {
                if (depth + 1 < scopes.len) { depth += 1; scopes[depth] = pending_scope orelse scopes[depth - 1]; }
                if (entering_gpu and gpu_depth == null) gpu_depth = depth;
                pending_scope = null; entering_gpu = false;
            } else if (tags[i] == .r_brace) {
                if (gpu_depth) |gd| if (gd == depth) { gpu_depth = null; };
                depth -|= 1;
            } else if (tags[i] == .annotation) {
                pending_gpu = std.mem.eql(u8, lexer.sliceOf(src, tokens, i), "@canvas");
            } else if (tags[i] == .ident and i + 1 < limit and tags[i + 1] == .l_paren) {
                const name = lexer.sliceOf(src, tokens, i);
                if (name.len == 0 or name[0] < 'A' or name[0] > 'Z') continue;
                const rp = findCloseParen(tags, i + 1, limit) orelse continue;
                if (gpu_depth != null) { i = rp; pending_gpu = false; continue; }
                const props = parseWidgetProps(src, tokens, i + 2, rp);
                const nxt = skipComments(tags, rp + 1, limit);
                const has_body = nxt < limit and tags[nxt] == .l_brace;
                const cur = scopes[depth];
                for (BREAKPOINTS, 0..) |bp, bi| {
                    if (!cur.scrollable and !props.scrollable) if (props.w_px) |w| if (w + cur.pad_x > @as(f32, @floatFromInt(bp.width)) + 0.5) { out.bps[bi].overflow += 1; };
                    if (isInteractiveWidget(name)) {
                        if ((props.w_px != null and props.w_px.? > 0 and props.w_px.? < 24.0) or (props.h_px != null and props.h_px.? > 0 and props.h_px.? < 24.0)) out.bps[bi].tap += 1;
                        if (!props.has_label and !has_body) out.bps[bi].a11y += 1;
                    }
                    if (!std.mem.eql(u8, name, "Separator") and ((props.w_px != null and props.w_px.? <= 0.0) or (props.h_px != null and props.h_px.? <= 0.0))) out.bps[bi].zero_box += 1;
                }
                if (has_body) { pending_scope = .{ .pad_x = cur.pad_x + 2.0 * props.pad_px, .scrollable = cur.scrollable or props.scrollable }; entering_gpu = pending_gpu or std.mem.eql(u8, name, "Canvas"); }
                pending_gpu = false;
                i = rp;
            }
        }
    }
    return out;
}

const WidgetProps = struct { w_px: ?f32 = null, h_px: ?f32 = null, pad_px: f32 = 0, scrollable: bool = false, has_label: bool = false };
fn parseWidgetProps(src: []const u8, tokens: *const lexer.TokenList, start: usize, limit: usize) WidgetProps {
    const tags = tokens.items(.tag);
    var p: WidgetProps = .{};
    var depth: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) { depth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] != .ident or i + 2 >= limit or tags[i + 1] != .colon) continue;
        const key, const val = .{ lexer.sliceOf(src, tokens, i), lexer.sliceOf(src, tokens, i + 2) };
        if (std.mem.eql(u8, key, "w") or std.mem.eql(u8, key, "width")) { p.w_px = parsePx(val); }
        else if (std.mem.eql(u8, key, "h") or std.mem.eql(u8, key, "height")) { p.h_px = parsePx(val); }
        else if (std.mem.eql(u8, key, "pad") or std.mem.eql(u8, key, "pad_x")) { if (parsePx(val)) |px| p.pad_px = px; }
        else if (std.mem.eql(u8, key, "overflow")) { if (std.mem.eql(u8, val, "Auto") or std.mem.eql(u8, val, "Scroll")) p.scrollable = true; }
        else if (std.mem.eql(u8, key, "label") or std.mem.eql(u8, key, "aria_label")) { if ((tags[i + 2] == .string and val.len > 2) or (tags[i + 2] != .string and val.len > 0)) p.has_label = true; }
    }
    return p;
}

fn parsePx(s: []const u8) ?f32 { return if (!std.mem.endsWith(u8, s, "px") or s.len <= 2) null else std.fmt.parseFloat(f32, s[0 .. s.len - 2]) catch null; }
fn isInteractiveWidget(name: []const u8) bool {
    for ([_][]const u8{ "Button", "Input", "Toggle", "Switch", "Checkbox", "Slider", "Select", "Link", "Tab", "IconButton" }) |n| if (std.mem.eql(u8, name, n)) return true;
    return false;
}
fn appendMetric(gpa: std.mem.Allocator, out: *std.ArrayList(u8), measured: u64, limit_opt: ?u64) !void {
    if (limit_opt) |lim| try out.print(gpa, "{{\"measured\":{d},\"limit\":{d},\"headroom_pct\":{d:.1},\"ok\":{s}}}", .{ measured, lim, lsp_budget.headroomPct(measured, lim), boolStr(measured <= lim) })
    else try out.print(gpa, "{{\"measured\":{d},\"limit\":null,\"headroom_pct\":null,\"ok\":true}}", .{measured});
}
fn appendCapList(gpa: std.mem.Allocator, out: *std.ArrayList(u8), caps: Capabilities) !void {
    var buf: [6][]const u8 = undefined;
    for (caps.toNames(&buf), 0..) |nm, i| { if (i > 0) try out.append(gpa, ','); try appendJsonStr(gpa, out, nm); }
}
fn appendJsonStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(gpa, "\\\""), '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"), '\r' => try out.appendSlice(gpa, "\\r"), '\t' => try out.appendSlice(gpa, "\\t"),
        else => if (c < 0x20) try out.print(gpa, "\\u{x:0>4}", .{c}) else try out.append(gpa, c),
    };
    try out.append(gpa, '"');
}
fn yn(b: bool) []const u8 { return if (b) "on" else "off"; }
fn boolStr(b: bool) []const u8 { return if (b) "true" else "false"; }
fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start; while (i < limit and tags[i] == .comment) : (i += 1) {} return i;
}
fn findCloseParen(tags: []const Tag, open_idx: usize, limit: usize) ?usize {
    var d: usize = 0; for (open_idx..limit) |i| if (tags[i] == .l_paren) { d += 1; } else if (tags[i] == .r_paren) { d -= 1; if (d == 0) return i; }; return null;
}
