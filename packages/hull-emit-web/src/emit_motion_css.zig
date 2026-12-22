//! Compile-Time Analytical Spring (RK4) & GPU-Composited Motion CSS Compiler (`emit_motion_css.zig`).
//! Computes 24-sample CSS `linear(...)` curves at compile time via a deterministic RK4 damped
//! harmonic oscillator solver (zero runtime JS spring math, 100% browser compositor thread).
//! Strictly tree-shaken: emits 0 bytes when a `.hull` file declares no `motion:` props.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const SpringResult = struct {
    duration_ms: u32,
    samples: [24]f64,
};

fn rk4Step(x: f64, v: f64, k: f64, c: f64, m: f64, dt: f64) struct { x: f64, v: f64 } {
    const a1 = (k * (1.0 - x) - c * v) / m;
    const x2 = x + 0.5 * dt * v;
    const v2 = v + 0.5 * dt * a1;
    const a2 = (k * (1.0 - x2) - c * v2) / m;
    const x3 = x + 0.5 * dt * v2;
    const v3 = v + 0.5 * dt * a2;
    const a3 = (k * (1.0 - x3) - c * v3) / m;
    const x4 = x + dt * v3;
    const v4 = v + dt * a3;
    const a4 = (k * (1.0 - x4) - c * v4) / m;
    return .{
        .x = x + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4),
        .v = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
    };
}

/// Deterministic RK4 damped harmonic oscillator solver (`x(0)=0, v(0)=0 -> x(T)=1`).
pub fn solveSpring(stiffness: f64, damping: f64, mass: f64) SpringResult {
    const k = @max(1.0, stiffness);
    const c = @max(0.1, damping);
    const m = @max(0.05, mass);

    // Pass 1: find settling time T where |1-x| < 0.001 and |v| < 0.01 for 20 consecutive steps.
    const probe_dt: f64 = 0.002;
    var px: f64 = 0.0;
    var pv: f64 = 0.0;
    var calm: u32 = 0;
    var settle_t: f64 = 2.0;
    for (1..1001) |step| {
        const nxt = rk4Step(px, pv, k, c, m, probe_dt);
        px = nxt.x;
        pv = nxt.v;
        if (@abs(1.0 - px) < 0.001 and @abs(pv) < 0.01) {
            calm += 1;
            if (calm >= 20) {
                settle_t = @as(f64, @floatFromInt(step)) * probe_dt;
                break;
            }
        } else calm = 0;
    }
    const total_t = @min(2.0, @max(0.16, settle_t));

    // Pass 2: sample 24 evenly spaced points across [0, total_t] with 16 RK4 substeps/interval.
    var samples: [24]f64 = undefined;
    samples[0] = 0.0;
    var x: f64 = 0.0;
    var v: f64 = 0.0;
    const interval = total_t / 23.0;
    const sub_dt = interval / 16.0;
    for (1..23) |idx| {
        for (0..16) |_| {
            const nxt = rk4Step(x, v, k, c, m, sub_dt);
            x = nxt.x;
            v = nxt.v;
        }
        samples[idx] = x;
    }
    samples[23] = 1.0;

    return .{
        .duration_ms = @intFromFloat(@round(total_t * 1000.0)),
        .samples = samples,
    };
}

/// Emits a 24-sample CSS `linear(...)` timing function computed analytically via RK4.
pub fn solveSpringLinearCss(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    stiffness: f64,
    damping: f64,
    mass: f64,
) !void {
    const res = solveSpring(stiffness, damping, mass);
    try appendLinearSamples(gpa, out, &res.samples);
}

fn appendLinearSamples(gpa: std.mem.Allocator, out: *std.ArrayList(u8), samples: *const [24]f64) !void {
    try out.appendSlice(gpa, "linear(");
    var num_buf: [24]u8 = undefined;
    for (samples, 0..) |val, idx| {
        if (idx > 0) try out.append(gpa, ',');
        if (idx == 0) {
            try out.append(gpa, '0');
        } else if (idx == 23) {
            try out.append(gpa, '1');
        } else {
            const s = std.fmt.bufPrint(&num_buf, "{d:.3}", .{val}) catch unreachable;
            var end = s.len;
            while (end > 1 and s[end - 1] == '0') end -= 1;
            if (end > 1 and s[end - 1] == '.') end -= 1;
            try out.appendSlice(gpa, s[0..end]);
        }
    }
    try out.append(gpa, ')');
}

const MotionMask = struct {
    dialog: bool = false,
    sheet_right: bool = false,
    sheet_left: bool = false,
    popover: bool = false,
    tooltip: bool = false,
    toast: bool = false,
    fade: bool = false,
    scale: bool = false,
    collapse: bool = false,
    tab_indicator: bool = false,
    shimmer: bool = false,
    spin: bool = false,

    fn anyPreset(self: MotionMask) bool {
        return self.dialog or self.sheet_right or self.sheet_left or self.popover or
            self.tooltip or self.toast or self.fade or self.scale or self.collapse or
            self.tab_indicator or self.shimmer or self.spin;
    }
};

const CustomSpring = struct {
    attr_val: []u8,
    stiffness: f64,
    damping: f64,
    mass: f64,
};

fn parseCustomSpring(raw: []const u8) ?struct { k: f64, d: f64, m: f64 } {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (!std.mem.startsWith(u8, trimmed, "spring(") or !std.mem.endsWith(u8, trimmed, ")")) return null;
    const inner = trimmed[7 .. trimmed.len - 1];
    var it = std.mem.splitScalar(u8, inner, ',');
    const ks = std.mem.trim(u8, it.next() orelse return null, " \t");
    const ds = std.mem.trim(u8, it.next() orelse return null, " \t");
    const k = std.fmt.parseFloat(f64, ks) catch return null;
    const d = std.fmt.parseFloat(f64, ds) catch return null;
    const m: f64 = if (it.next()) |ms| std.fmt.parseFloat(f64, std.mem.trim(u8, ms, " \t")) catch 1.0 else 1.0;
    return .{ .k = k, .d = d, .m = m };
}

fn recordMotionValue(gpa: std.mem.Allocator, val: []const u8, mask: *MotionMask, springs: *std.ArrayList(CustomSpring)) !void {
    if (std.mem.eql(u8, val, "dialog")) { mask.dialog = true; return; }
    if (std.mem.eql(u8, val, "sheet_right")) { mask.sheet_right = true; return; }
    if (std.mem.eql(u8, val, "sheet_left")) { mask.sheet_left = true; return; }
    if (std.mem.eql(u8, val, "popover")) { mask.popover = true; return; }
    if (std.mem.eql(u8, val, "tooltip")) { mask.tooltip = true; return; }
    if (std.mem.eql(u8, val, "toast")) { mask.toast = true; return; }
    if (std.mem.eql(u8, val, "fade")) { mask.fade = true; return; }
    if (std.mem.eql(u8, val, "scale")) { mask.scale = true; return; }
    if (std.mem.eql(u8, val, "collapse")) { mask.collapse = true; return; }
    if (std.mem.eql(u8, val, "tab_indicator")) { mask.tab_indicator = true; return; }
    if (std.mem.eql(u8, val, "shimmer")) { mask.shimmer = true; return; }
    if (std.mem.eql(u8, val, "spin")) { mask.spin = true; return; }
    if (parseCustomSpring(val)) |sp| {
        for (springs.items) |existing| if (std.mem.eql(u8, existing.attr_val, val)) return;
        try springs.ensureUnusedCapacity(gpa, 1);
        springs.appendAssumeCapacity(.{ .attr_val = try gpa.dupe(u8, val), .stiffness = sp.k, .damping = sp.d, .mass = sp.m });
    }
}

fn scanViewsForMotion(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, mask: *MotionMask, springs: *std.ArrayList(CustomSpring)) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const kinds = unit.parse.decls.items(.kind);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    const end_toks = unit.parse.decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        var i: usize = body_starts[di] + 1;
        const limit: usize = end_toks[di] -| 1;
        while (i < limit) : (i += 1) {
            if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "motion")) continue;
            const colon = u.skipComments(tags, i + 1, limit);
            if (colon >= limit or tags[colon] != .colon) continue;
            const vs = u.skipComments(tags, colon + 1, limit);
            const ve = u.scanPropEnd(tags, vs, limit);
            if (vs >= ve) continue;
            if (tags[vs] == .string) {
                try recordMotionValue(gpa, u.unquote(lexer.sliceOf(source, tokens, vs)), mask, springs);
            } else {
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(gpa);
                for (vs..ve) |ti| if (tags[ti] != .comment) try buf.appendSlice(gpa, lexer.sliceOf(source, tokens, ti));
                if (buf.items.len > 0) try recordMotionValue(gpa, buf.items, mask, springs);
            }
            i = ve;
        }
    }
}

fn emitSpringTransitionRule(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
    props_css: []const u8,
    closed_css: []const u8,
    open_css: []const u8,
    open_sel: []const u8,
    k: f64,
    d: f64,
    m: f64,
) !void {
    const sp = solveSpring(k, d, m);
    var curve: std.ArrayList(u8) = .empty;
    defer curve.deinit(gpa);
    try appendLinearSamples(gpa, &curve, &sp.samples);
    try u.appendFmt(gpa, out, "[data-hull-motion=\"{s}\"]{{will-change:{s},opacity;transition:{s} {d}ms {s},opacity 160ms ease-out;{s}}}\n", .{
        name, props_css, props_css, sp.duration_ms, curve.items, open_css,
    });
    try u.appendFmt(gpa, out, "@starting-style{{[data-hull-motion=\"{s}\"]{s}{{{s}}}}}\n", .{ name, open_sel, closed_css });
    try u.appendFmt(gpa, out, "[data-hull-motion=\"{s}\"][data-state=\"closed\"]{{{s}}}\n", .{ name, closed_css });
}

/// Scans `unit` for `motion:` props and emits strictly tree-shaken GPU-composited motion CSS.
/// Returns `true` if motion CSS was emitted, `false` (0 bytes written) otherwise.
pub fn emitMotionCss(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !bool {
    var mask: MotionMask = .{};
    var springs: std.ArrayList(CustomSpring) = .empty;
    defer {
        for (springs.items) |s| gpa.free(s.attr_val);
        springs.deinit(gpa);
    }

    try scanViewsForMotion(gpa, source, unit, &mask, &springs);
    if (!mask.anyPreset() and springs.items.len == 0) return false;

    if (mask.dialog) try emitSpringTransitionRule(gpa, out, "dialog", "transform", "opacity:0;transform:translate3d(0,6px,0) scale(0.96)", "opacity:1;transform:none", "[open],[data-hull-motion=\"dialog\"][data-state=\"open\"]", 420, 32, 1);
    if (mask.sheet_right) try emitSpringTransitionRule(gpa, out, "sheet_right", "transform", "opacity:0;transform:translate3d(100%,0,0)", "opacity:1;transform:translate3d(0,0,0)", "[data-state=\"open\"]", 360, 34, 1);
    if (mask.sheet_left) try emitSpringTransitionRule(gpa, out, "sheet_left", "transform", "opacity:0;transform:translate3d(-100%,0,0)", "opacity:1;transform:translate3d(0,0,0)", "[data-state=\"open\"]", 360, 34, 1);
    if (mask.popover) try emitSpringTransitionRule(gpa, out, "popover", "transform", "opacity:0;transform:translate3d(0,-4px,0) scale(0.95)", "opacity:1;transform:none", ":popover-open,[data-hull-motion=\"popover\"][data-state=\"open\"]", 480, 34, 1);
    if (mask.tooltip) try emitSpringTransitionRule(gpa, out, "tooltip", "transform", "opacity:0;transform:translate3d(0,2px,0) scale(0.94)", "opacity:1;transform:none", "[data-state=\"open\"]", 560, 38, 1);
    if (mask.toast) try emitSpringTransitionRule(gpa, out, "toast", "transform", "opacity:0;transform:translate3d(0,20px,0) scale(0.95)", "opacity:calc(1 - var(--b-toast-idx,0) * 0.14);transform:translate3d(0,calc(var(--b-toast-idx,0) * -12px),0) scale(calc(1 - var(--b-toast-idx,0) * 0.05))", "[data-state=\"open\"]", 400, 30, 1);
    if (mask.scale) try emitSpringTransitionRule(gpa, out, "scale", "transform", "opacity:0;transform:scale(0.92)", "opacity:1;transform:scale(1)", "[data-state=\"open\"]", 420, 30, 1);
    if (mask.collapse) try emitSpringTransitionRule(gpa, out, "collapse", "clip-path", "opacity:0;clip-path:inset(0 0 100% 0)", "opacity:1;clip-path:inset(0 0 0 0)", "[data-state=\"open\"]", 360, 32, 1);
    if (mask.fade) {
        try out.appendSlice(gpa, "[data-hull-motion=\"fade\"]{will-change:opacity;transition:opacity 160ms ease-out;opacity:1}\n@starting-style{[data-hull-motion=\"fade\"][data-state=\"open\"]{opacity:0}}\n[data-hull-motion=\"fade\"][data-state=\"closed\"]{opacity:0}\n");
    }
    if (mask.tab_indicator) {
        const sp = solveSpring(460, 34, 1);
        var curve: std.ArrayList(u8) = .empty;
        defer curve.deinit(gpa);
        try appendLinearSamples(gpa, &curve, &sp.samples);
        try u.appendFmt(gpa, out, "[data-hull-motion=\"tab_indicator\"]{{will-change:transform;transition:transform {d}ms {s}}}\n", .{ sp.duration_ms, curve.items });
    }
    if (mask.shimmer) {
        try out.appendSlice(gpa, "@keyframes b-shimmer{from{transform:translate3d(-100%,0,0)}to{transform:translate3d(100%,0,0)}}\n[data-hull-motion=\"shimmer\"]{will-change:transform;animation:b-shimmer 1.4s linear infinite}\n");
    }
    if (mask.spin) {
        try out.appendSlice(gpa, "@keyframes b-spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}\n[data-hull-motion=\"spin\"]{will-change:transform;animation:b-spin 0.8s linear infinite}\n");
    }
    for (springs.items) |cs| {
        try emitSpringTransitionRule(gpa, out, cs.attr_val, "transform", "opacity:0;transform:translate3d(0,4px,0) scale(0.96)", "opacity:1;transform:none", "[data-state=\"open\"]", cs.stiffness, cs.damping, cs.mass);
    }

    try out.appendSlice(gpa, "@media (prefers-reduced-motion:reduce){[data-hull-motion]{transition-duration:0.01ms;animation-duration:0.01ms;animation-iteration-count:1}}\n");
    return true;
}
