//! Safe in-place auto-fix driver for `hull check --fix`.
//! Applies native diagnostic `TextFix`es (`E_SYNTAX_SEMICOLON`, `E_A11Y_CONTRAST`)
//! and safe lint quick-fixes (`E_DEAD_CONTROL`, `E_FIXED_MOBILE_WIDTH`,
//! `E_HARDCODED_COLOR`, `E_EMPTY_BLOCK`, `E_MISSING_LABEL`, `E_UNREACHABLE_CODE`,
//! `E_POSITIVE_TABINDEX`, `E_CONFLICTING_ROLE`, `E_IMG_ALT`, `E_UNSAFE_HREF`, `E_HEADING_SKIP`,
//! `E_CONFLICTING_LAYOUT`, `E_INVALID_WINDOW`),
//! re-verifies to fixpoint, writes the patched file, and reports exact patches applied.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const lsp = @import("hull_lsp");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

pub const AppliedPatch = struct {
    code: []u8,
    line: u32,
    col: u32,
    title: []u8,
    start_byte: usize,
    end_byte: usize,
    replacement: []u8,

    pub fn deinit(self: *AppliedPatch, gpa: std.mem.Allocator) void {
        gpa.free(self.code);
        gpa.free(self.title);
        gpa.free(self.replacement);
    }
};

pub fn deinitPatches(gpa: std.mem.Allocator, list: *std.ArrayList(AppliedPatch)) void {
    for (list.items) |*p| p.deinit(gpa);
    list.deinit(gpa);
}

const CandidateEdit = struct {
    code: []const u8,
    line: u32,
    col: u32,
    bs: usize,
    be: usize,
    title: []u8,
    replacement: []u8,

    fn deinit(self: *CandidateEdit, gpa: std.mem.Allocator) void {
        gpa.free(self.title);
        gpa.free(self.replacement);
    }

    fn lessThan(_: void, a: CandidateEdit, b: CandidateEdit) bool {
        if (a.bs != b.bs) return a.bs < b.bs;
        return a.be < b.be;
    }
};

pub fn applyFixesInPlace(
    io: Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    src_ptr: *[]u8,
    unit_ptr: *syntax.ParsedUnit,
    vrep_ptr: *verify_mod.VerifyReport,
    all_diags: *std.ArrayList(syntax.ast.Diagnostic),
    verify_opts: verify_mod.VerifyOptions,
    patches_out: *std.ArrayList(AppliedPatch),
) !void {
    var dirty = false;
    var pass: usize = 0;
    while (pass < 8 and all_diags.items.len > 0) : (pass += 1) {
        var candidates: std.ArrayList(CandidateEdit) = .empty;
        defer {
            for (candidates.items) |*c| c.deinit(gpa);
            candidates.deinit(gpa);
        }
        var fixed_styles: std.ArrayList(usize) = .empty;
        defer fixed_styles.deinit(gpa);

        const src = src_ptr.*;
        try candidates.ensureTotalCapacity(gpa, all_diags.items.len);
        for (all_diags.items) |d| {
            if (d.fix) |f| {
                const title = try gpa.dupe(u8, d.message);
                errdefer gpa.free(title);
                const repl = try gpa.dupe(u8, f.replacement);
                candidates.appendAssumeCapacity(.{ .code = d.code, .line = d.line, .col = d.col, .bs = f.start_byte, .be = f.end_byte, .title = title, .replacement = repl });
                continue;
            }
            if (std.mem.eql(u8, d.code, "E_FIXED_MOBILE_WIDTH")) {
                if (lsp.lint_fixes.enclosingStyleDecl(unit_ptr, d.byte_start)) |sdi| {
                    if (std.mem.indexOfScalar(usize, fixed_styles.items, sdi) != null) continue;
                    try fixed_styles.append(gpa, sdi);
                }
                if (try synthesizeMobileWidthFix(gpa, src, d)) |patch| {
                    candidates.appendAssumeCapacity(.{ .code = d.code, .line = d.line, .col = d.col, .bs = patch.bs, .be = patch.be, .title = patch.title, .replacement = patch.replacement });
                    continue;
                }
            }
            var synth_d = d;
            if (std.mem.eql(u8, d.code, "E_RAW_STYLE_TOKEN") and d.byte_start < src.len and src[d.byte_start] == '#') {
                synth_d.code = "E_HARDCODED_COLOR";
            }
            if (try lsp.lint_fixes.synthesizeSafeFix(gpa, src, unit_ptr, synth_d)) |patch| {
                candidates.appendAssumeCapacity(.{ .code = d.code, .line = d.line, .col = d.col, .bs = patch.bs, .be = patch.be, .title = patch.title, .replacement = patch.replacement });
            }
        }
        if (candidates.items.len == 0) break;

        std.mem.sort(CandidateEdit, candidates.items, {}, CandidateEdit.lessThan);

        var next_src: std.ArrayList(u8) = .empty;
        defer next_src.deinit(gpa);
        try next_src.ensureTotalCapacity(gpa, src.len);

        var cursor: usize = 0;
        var last_insert_at: ?usize = null;
        var last_delete_end: ?usize = null;
        var applied_in_pass: usize = 0;
        for (candidates.items) |ed| {
            if (ed.bs > ed.be or ed.be > src.len or ed.bs < cursor) continue;
            if (ed.bs == ed.be and last_insert_at != null and last_insert_at.? == ed.bs) continue;
            if (ed.bs == ed.be and last_delete_end != null and last_delete_end.? == ed.bs) continue;
            try next_src.appendSlice(gpa, src[cursor..ed.bs]);
            try next_src.appendSlice(gpa, ed.replacement);
            cursor = ed.be;
            last_insert_at = if (ed.bs == ed.be) ed.bs else null;
            last_delete_end = if (ed.bs < ed.be and ed.replacement.len == 0) ed.be else null;
            applied_in_pass += 1;

            const code_copy = try gpa.dupe(u8, ed.code);
            errdefer gpa.free(code_copy);
            const title_copy = try gpa.dupe(u8, ed.title);
            errdefer gpa.free(title_copy);
            const repl_copy = try gpa.dupe(u8, ed.replacement);
            errdefer gpa.free(repl_copy);
            try patches_out.append(gpa, .{
                .code = code_copy,
                .line = ed.line,
                .col = ed.col,
                .title = title_copy,
                .start_byte = ed.bs,
                .end_byte = ed.be,
                .replacement = repl_copy,
            });
        }
        try next_src.appendSlice(gpa, src[cursor..]);
        if (applied_in_pass == 0 or std.mem.eql(u8, next_src.items, src)) break;

        const owned = try next_src.toOwnedSlice(gpa);
        errdefer gpa.free(owned);
        var new_unit = try syntax.parseUnit(gpa, owned);
        errdefer new_unit.deinit(gpa);
        var new_vrep = try verify_mod.verifyWithOptions(gpa, owned, &new_unit, verify_opts);
        errdefer new_vrep.deinit(gpa);
        try all_diags.ensureTotalCapacity(gpa, new_unit.parse.diagnostics.items.len + new_vrep.diagnostics.items.len);

        gpa.free(src_ptr.*);
        unit_ptr.deinit(gpa);
        vrep_ptr.deinit(gpa);
        src_ptr.* = owned;
        unit_ptr.* = new_unit;
        vrep_ptr.* = new_vrep;
        all_diags.clearRetainingCapacity();
        all_diags.appendSliceAssumeCapacity(unit_ptr.parse.diagnostics.items);
        all_diags.appendSliceAssumeCapacity(vrep_ptr.diagnostics.items);
        dirty = true;
    }
    if (dirty) try sys.writeFile(io, path, src_ptr.*);
}

fn synthesizeMobileWidthFix(gpa: std.mem.Allocator, src: []const u8, d: syntax.ast.Diagnostic) !?lsp.lint_fixes.LintPatch {
    const bs = @min(@as(usize, d.byte_start), src.len);
    const be = @min(@as(usize, d.byte_end), src.len);
    if (bs >= be) return null;
    const span = std.mem.trim(u8, src[bs..be], " \t");
    const colon = std.mem.indexOfScalar(u8, span, ':') orelse return null;
    const prop = std.mem.trim(u8, span[0..colon], " \t");
    const val = std.mem.trim(u8, span[colon + 1 ..], " \t");
    if (val.len == 0) return null;
    if (std.mem.eql(u8, prop, "min_w")) {
        const repl = try std.fmt.allocPrint(gpa, "max_w: {s}", .{val});
        errdefer gpa.free(repl);
        return .{ .bs = bs, .be = be, .title = try gpa.dupe(u8, "Replace overflowing min_w with responsive max_w"), .replacement = repl };
    }
    if (!std.mem.eql(u8, prop, "w")) return null;
    var ls = bs;
    while (ls > 0 and src[ls - 1] != '\n') : (ls -= 1) {}
    const prefix = src[ls..bs];
    var only_ws = true;
    for (prefix) |c| if (c != ' ' and c != '\t') { only_ws = false; break; };
    const repl = if (only_ws)
        try std.fmt.allocPrint(gpa, "w: Full\n{s}max_w: {s}", .{ prefix, val })
    else
        try std.fmt.allocPrint(gpa, "w: Full, max_w: {s}", .{val});
    errdefer gpa.free(repl);
    return .{ .bs = bs, .be = be, .title = try gpa.dupe(u8, "Replace fixed mobile width with fluid w: Full + max_w"), .replacement = repl };
}

pub fn writeHumanPatches(patches: []const AppliedPatch, path: []const u8, w: anytype) !void {
    if (patches.len == 0) return;
    try w.print("fixed {s}: applied {d} patch(es)\n", .{ path, patches.len });
    for (patches) |p| {
        try w.print("  fix[{s}] {s}:{d}:{d}: {s}\n", .{ p.code, path, p.line, p.col, p.title });
    }
}

pub fn writeJsonField(patches: []const AppliedPatch, w: anytype) !void {
    try w.writeAll("\"fixes_applied\":[");
    for (patches, 0..) |p, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"code\":");
        try cmd_fmt_check.writeJsonStr(w, p.code);
        try w.print(",\"line\":{d},\"col\":{d},\"title\":", .{ p.line, p.col });
        try cmd_fmt_check.writeJsonStr(w, p.title);
        try w.print(",\"byte_span\":[{d},{d}],\"replacement\":", .{ p.start_byte, p.end_byte });
        try cmd_fmt_check.writeJsonStr(w, p.replacement);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

test "slab check --fix repairs E_DEAD_CONTROL, E_FIXED_MOBILE_WIDTH, E_MISSING_LABEL, E_EMPTY_BLOCK and exits 0" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-lint" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/broken.hull";
    try sys.writeFile(io, fpath,
        \\action stub() {}
        \\style Card {
        \\  w: 480px
        \\}
        \\view App() {
        \\  @dom Stack(role: Main, style: Card) {
        \\    Button(label: "Save")
        \\    Input(placeholder: "Email", type: "email")
        \\  }
        \\}
        \\
    );

    var aw_before: Io.Writer.Allocating = .init(gpa);
    defer aw_before.deinit();
    const rc_before = try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_before.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_before);
    for ([_][]const u8{ "E_EMPTY_BLOCK", "E_FIXED_MOBILE_WIDTH", "E_DEAD_CONTROL", "E_MISSING_LABEL" }) |code| {
        try std.testing.expect(std.mem.indexOf(u8, aw_before.written(), code) != null);
    }

    var aw_fix: Io.Writer.Allocating = .init(gpa);
    defer aw_fix.deinit();
    const rc_fix = try cmd_fmt_check.runCheck(io, gpa, &.{ "--fix", fpath }, &aw_fix.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_fix);
    const fix_out = aw_fix.written();
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "applied 4 patch(es)") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_EMPTY_BLOCK]") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_FIXED_MOBILE_WIDTH]") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_DEAD_CONTROL]") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_MISSING_LABEL]") != null);

    const patched = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(patched);
    try std.testing.expect(std.mem.indexOf(u8, patched, "action stub") == null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "w: Full") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "max_w: 480px") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "disabled: true") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "label: \"Field\"") != null);

    var aw_after: Io.Writer.Allocating = .init(gpa);
    defer aw_after.deinit();
    const rc_after = try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_after.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_after);
    try std.testing.expect(std.mem.indexOf(u8, aw_after.written(), "ok ") != null);
}

test "slab check --json --fix applies all 6 safe lint quick-fixes and reports fixes_applied JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/all6.hull";
    try sys.writeFile(io, fpath,
        \\theme Base { bg: #ffffff, surface: #f4f4f5, primary: #2563eb }
        \\hull M[4, ring] { x: [4]f32 }
        \\style EmptyS {}
        \\style Wide {
        \\  w: 480px
        \\  bg: #ff0000
        \\}
        \\action bump(m: mut M) effects pure {
        \\  return
        \\  m.x[0] = 1.0
        \\}
        \\view App(m: M) {
        \\  @dom Stack(role: Main, style: Wide) {
        \\    Button(label: "Save")
        \\    Button(action: bump, label: "Bump")
        \\    @canvas Canvas(role: Img) { Path(data: m.x) }
        \\  }
        \\}
        \\
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 0), obj.get("diagnostics").?.array.items.len);
    const fixes = obj.get("fixes_applied").?.array.items;
    try std.testing.expectEqual(@as(usize, 6), fixes.len);
    for ([_][]const u8{ "E_EMPTY_BLOCK", "E_FIXED_MOBILE_WIDTH", "E_HARDCODED_COLOR", "E_UNREACHABLE_CODE", "E_DEAD_CONTROL", "E_MISSING_LABEL" }) |code| {
        var found = false;
        for (fixes) |f| if (std.mem.eql(u8, f.object.get("code").?.string, code)) { found = true; break; };
        try std.testing.expect(found);
    }

    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    const rc2 = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc2);
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null);
}

test "slab check --fix repairs Pass 17c E_POSITIVE_TABINDEX and E_CONFLICTING_ROLE in-place and exits 0" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-dom" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/dom_broken.hull";
    try sys.writeFile(io, fpath,
        \\view App() {
        \\  @dom Stack(role: Main) {
        \\    Stack(tabindex: "5") { Text(value: "A") }
        \\    Stack(tabindex: 2) { Text(value: "B") }
        \\    Stack(tab_index: +3) { Text(value: "C") }
        \\    Button(role: Link, disabled: true, label: "First")
        \\    Heading(label: "Title", level: 1, role: Button)
        \\    Button(
        \\      disabled: true,
        \\      role: Link,
        \\      label: "MultiComma",
        \\    )
        \\    Heading(
        \\      label: "MultiLast",
        \\      level: 2,
        \\      role: Button
        \\    )
        \\  }
        \\}
        \\
    );

    var aw_before: Io.Writer.Allocating = .init(gpa);
    defer aw_before.deinit();
    const rc_before = try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_before.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_before);
    try std.testing.expect(std.mem.indexOf(u8, aw_before.written(), "E_POSITIVE_TABINDEX") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_before.written(), "E_CONFLICTING_ROLE") != null);

    var aw_fix: Io.Writer.Allocating = .init(gpa);
    defer aw_fix.deinit();
    const rc_fix = try cmd_fmt_check.runCheck(io, gpa, &.{ "--fix", fpath }, &aw_fix.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_fix);
    const fix_out = aw_fix.written();
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "applied 7 patch(es)") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_POSITIVE_TABINDEX]") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fix[E_CONFLICTING_ROLE]") != null);

    const patched = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(patched);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Stack(tabindex: \"0\") { Text(value: \"A\") }") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Stack(tabindex: \"0\") { Text(value: \"B\") }") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Stack(tab_index: \"0\") { Text(value: \"C\") }") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Button(disabled: true, label: \"First\")") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Heading(label: \"Title\", level: 1)") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Button(\n      disabled: true,\n      label: \"MultiComma\",\n    )") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Heading(\n      label: \"MultiLast\",\n      level: 2\n    )") != null);

    var aw_after: Io.Writer.Allocating = .init(gpa);
    defer aw_after.deinit();
    const rc_after = try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_after.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_after);
    try std.testing.expect(std.mem.indexOf(u8, aw_after.written(), "ok ") != null);
}

test "slab check --json --fix repairs Pass 17c E_POSITIVE_TABINDEX and E_CONFLICTING_ROLE with clean JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-dom-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/dom_json.hull";
    try sys.writeFile(io, fpath,
        \\view App() {
        \\  @dom Stack(role: Main) {
        \\    Button(tabindex: 7, label: "Save", role: Link)
        \\    Nav(role: Main) { Link(href: "/docs", label: "Docs") }
        \\  }
        \\}
        \\
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 0), obj.get("diagnostics").?.array.items.len);
    const fixes = obj.get("fixes_applied").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), fixes.len);
    for ([_][]const u8{ "E_POSITIVE_TABINDEX", "E_CONFLICTING_ROLE", "E_DEAD_CONTROL" }) |code| {
        var found = false;
        for (fixes) |f| if (std.mem.eql(u8, f.object.get("code").?.string, code)) { found = true; break; };
        try std.testing.expect(found);
    }

    const patched = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(patched);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Button(tabindex: \"0\", label: \"Save\", disabled: true)") != null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "Nav() { Link(href: \"/docs\", label: \"Docs\") }") != null);

    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    const rc2 = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc2);
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null);
}
