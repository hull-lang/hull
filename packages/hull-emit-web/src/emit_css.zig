//! Thin facade for the modular CSS compiler (`emit_css_tokens` + `emit_css_rules` + `emit_motion_css`).
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tokens = @import("emit_css_tokens.zig");
const css_state = @import("emit_css_state.zig");
const rules = @import("emit_css_rules.zig");
const motion = @import("emit_motion_css.zig");
const u = @import("emit_util.zig");

pub const StateKind = tokens.StateKind;
pub const ThemeToken = tokens.ThemeToken;
pub const AtomicRule = rules.AtomicRule;
pub const CssOutput = rules.CssOutput;
pub const formatViewPropDecl = css_state.formatViewPropDecl;
pub const toCssVarName = u.toCssVarName;
pub const toCssVarRef = u.toCssVarRef;
pub const solveSpring = motion.solveSpring;
pub const solveSpringLinearCss = motion.solveSpringLinearCss;
pub const emitMotionCss = motion.emitMotionCss;

pub fn emitCss(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !CssOutput {
    var out = try rules.emitCss(gpa, source, unit);
    errdefer out.deinit(gpa);

    var motion_buf: std.ArrayList(u8) = .empty;
    defer motion_buf.deinit(gpa);
    _ = try motion.emitMotionCss(gpa, &motion_buf, source, unit);

    const reduced_tail = "@media (prefers-reduced-motion: reduce){*:not(#__b),*:not(#__b)::before,*:not(#__b)::after{animation-duration:0.01ms;animation-iteration-count:1;transition-duration:0.01ms;scroll-behavior:auto}}\n";
    const merged = try gpa.alloc(u8, out.css.len + motion_buf.items.len + reduced_tail.len);
    @memcpy(merged[0..out.css.len], out.css);
    @memcpy(merged[out.css.len .. out.css.len + motion_buf.items.len], motion_buf.items);
    @memcpy(merged[out.css.len + motion_buf.items.len ..], reduced_tail);
    gpa.free(out.css);
    out.css = merged;
    return out;
}
