//! Fails each allocation of a CLI step in turn. Each failure must free all that
//! was allocated before it, one time only. `FailingAllocator` sits on top of
//! `std.testing.allocator`, which reports double frees.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const vqa = @import("hull_vqa");
const config_loader = @import("config_loader.zig");
const check_fix = @import("check_fix.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");
const cmd_vqa = @import("cmd_vqa.zig");

fn failEachAllocation(comptime step: fn (std.mem.Allocator) anyerror!void) !void {
    try step(std.testing.allocator);
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        step(failing.allocator()) catch {};
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) return;
    }
}

fn parseRepeatedConfigKeys(gpa: std.mem.Allocator) !void {
    var cfg = try config_loader.parseConfig(gpa, "config { a11y { contrast: \"aa\", contrast: \"aaa\", focus_ring: \"error\", focus_ring: \"off\" } }", "/ws/app");
    cfg.deinit(gpa);
}

test "parseConfig frees a repeated a11y value one time on each allocation failure" {
    try failEachAllocation(parseRepeatedConfigKeys);
}

const FIX_PATH = ".hull/test-alloc-fix/a.hull";
const TWO_FIXES =
    \\style Card { w: 480px }
    \\view App() {
    \\  @dom Stack(role: Main, style: Card) {
    \\    Button(label: "Save")
    \\  }
    \\}
    \\
;

/// One fix that leaves more diagnostics than it removes: `style C` goes away, its three uses stay.
const ONE_FIX =
    \\style C {}
    \\view V() {
    \\  @dom Stack(role: Main) { Stack(style: C) {} Stack(style: C) {} Stack(style: C) {} }
    \\}
    \\
;

fn fixTwo(gpa: std.mem.Allocator) !void {
    try fixInPlace(gpa, TWO_FIXES, 2, 0);
}

fn fixOne(gpa: std.mem.Allocator) !void {
    try fixInPlace(gpa, ONE_FIX, 1, 3);
}

fn fixInPlace(gpa: std.mem.Allocator, source: []const u8, patch_count: usize, diag_count: usize) !void {
    var src = try gpa.dupe(u8, source);
    defer gpa.free(src);
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try verify_mod.verifyWithOptions(gpa, src, &unit, .{});
    defer rep.deinit(gpa);
    var diags: std.ArrayList(syntax.ast.Diagnostic) = .empty;
    defer diags.deinit(gpa);
    try diags.appendSlice(gpa, rep.diagnostics.items);
    var patches: std.ArrayList(check_fix.AppliedPatch) = .empty;
    defer check_fix.deinitPatches(gpa, &patches);
    try check_fix.applyFixesInPlace(std.testing.io, gpa, FIX_PATH, &src, &unit, &rep, &diags, .{}, &patches);
    try std.testing.expectEqual(patch_count, patches.items.len);
    try std.testing.expectEqual(diag_count, diags.items.len);
}

test "applyFixesInPlace frees the source, unit and patches one time on each allocation failure" {
    const io = std.testing.io;
    try sys.ensureDir(io, ".hull/test-alloc-fix");
    defer sys.deleteTreeBestEffort(io, ".hull/test-alloc-fix");
    try failEachAllocation(fixTwo);
    try failEachAllocation(fixOne);
}

const WGSL_DIR = ".hull/test-alloc-wgsl";

fn checkWgslDir(gpa: std.mem.Allocator) !void {
    var buf: [256]u8 = undefined;
    var out: Io.Writer.Discarding = .init(&buf);
    _ = try cmd_wgsl.runWgslCheck(std.testing.io, gpa, &.{ "--wgsl", "--json", WGSL_DIR }, &out.writer, null);
}

test "hull check --wgsl frees collected paths on each allocation failure" {
    const io = std.testing.io;
    defer sys.deleteTreeBestEffort(io, WGSL_DIR);
    try sys.ensureDir(io, WGSL_DIR ++ "/sub");
    try sys.writeFile(io, WGSL_DIR ++ "/a.wgsl", "@compute @workgroup_size(1) fn main() {}\n");
    try sys.writeFile(io, WGSL_DIR ++ "/sub/b.wgsl", "@compute @workgroup_size(1) fn main() {}\n");
    try failEachAllocation(checkWgslDir);
}

const VQA_DIR = ".hull/test-alloc-vqa";

fn compareFrames(gpa: std.mem.Allocator) !void {
    var buf: [256]u8 = undefined;
    var out: Io.Writer.Discarding = .init(&buf);
    _ = try cmd_vqa.runVqa(std.testing.io, gpa, &.{ "--json", VQA_DIR ++ "/f0.png", VQA_DIR ++ "/f1.png" }, &out.writer, null);
}

test "hull vqa frees decoded frames on each allocation failure" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    defer sys.deleteTreeBestEffort(io, VQA_DIR);
    try sys.ensureDir(io, VQA_DIR);
    var pixels: [32 * 32 * 4]u8 = undefined;
    for (&pixels, 0..) |*p, i| p.* = @truncate(i * 7);
    const png = try vqa.encodeRgba8(gpa, vqa.FrameView.init(32, 32, &pixels));
    defer gpa.free(png);
    try sys.writeFile(io, VQA_DIR ++ "/f0.png", png);
    try sys.writeFile(io, VQA_DIR ++ "/f1.png", png);
    try failEachAllocation(compareFrames);
}
