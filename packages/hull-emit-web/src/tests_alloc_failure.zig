//! Fails each allocation of `emitWebBundleOpts` in turn. Each failure must return
//! OutOfMemory and free all that was allocated before it, one time only.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const SOURCE =
    \\enum Kind { Solid, Outline }
    \\theme Ink { bg: #101418, fg: #f4f6f8 }
    \\style Btn(kind: Kind) {
    \\  color: Ink.fg
    \\  pad: 4px 8px
    \\  border: 1px solid Ink.fg
    \\  @media(min_w: 40rem) { gap: 8px }
    \\  match kind { .Solid => { bg: Ink.bg } .Outline => { bg: Ink.fg } }
    \\}
    \\view Home() uses Ink {
    \\  @dom Stack(role: Main) {
    \\    Stack(label: "A", label: "B", role: Group, role: Region, motion: spring(380, 28), style: Btn(Kind.Outline)) {}
    \\  }
    \\}
;

fn emitOnce(gpa: std.mem.Allocator, unit: *const syntax.ParsedUnit) !void {
    var bundle = try root.emitWebBundleOpts(gpa, SOURCE, unit, .{});
    bundle.deinit(gpa);
}

test "emitWebBundleOpts frees rules, atoms, variants and props one time on each allocation failure" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.checkAllAllocationFailures(gpa, emitOnce, .{&unit});
}
