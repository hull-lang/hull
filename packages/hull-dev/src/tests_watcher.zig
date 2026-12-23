//! Unit tests for `watcher.zig` (HMR tier classification, multi-file composite hash, and VerifyOptions warnings).

const std = @import("std");
const sys = @import("hull_sys");
const watcher = @import("watcher.zig");

const UpdateKind = watcher.UpdateKind;
const WatchState = watcher.WatchState;

test "classifyUpdate distinguishes none, css_hot, gpu_hot, slab_hot, and full_reload" {
    const sig_a = watcher.hashBytes("sig_a");
    const sig_b = watcher.hashBytes("sig_b");

    try std.testing.expectEqual(UpdateKind.none, watcher.classifyUpdate(sig_a, sig_a, false, false, false));
    try std.testing.expectEqual(UpdateKind.css_hot, watcher.classifyUpdate(sig_a, sig_a, true, false, false));
    try std.testing.expectEqual(UpdateKind.gpu_hot, watcher.classifyUpdate(sig_a, sig_a, false, true, false));
    try std.testing.expectEqual(UpdateKind.gpu_hot, watcher.classifyUpdate(sig_a, sig_a, true, true, false));
    try std.testing.expectEqual(UpdateKind.slab_hot, watcher.classifyUpdate(sig_a, sig_a, false, false, true));
    try std.testing.expectEqual(UpdateKind.slab_hot, watcher.classifyUpdate(sig_a, sig_a, true, true, true));
    try std.testing.expectEqual(UpdateKind.full_reload, watcher.classifyUpdate(sig_a, sig_b, false, false, false));
    try std.testing.expectEqual(UpdateKind.full_reload, watcher.classifyUpdate(sig_a, sig_b, true, true, true));
}

test "multi-file // @module extraction and composite BLAKE3 hash track deps and .config.hull" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dev-multifile" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/ui");
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"ui\": \"./ui\" } }\n");
    try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #0b0d11 }\n");
    try sys.writeFile(io, dir ++ "/app.hull", "hull C { v: i32 }\n");

    const linked = "// @module " ++ dir ++ "/ui/tokens.hull\ntheme Base { bg: #0b0d11 }\n// @module " ++ dir ++ "/app.hull\n// @module " ++ dir ++ "/ui/tokens.hull\nhull C { v: i32 }\n";
    var paths = try watcher.extractModulePaths(gpa, linked);
    defer watcher.deps.freePaths(gpa, &paths);
    try std.testing.expectEqual(@as(usize, 2), paths.items.len);
    try std.testing.expectEqualStrings(dir ++ "/ui/tokens.hull", paths.items[0]);
    try std.testing.expectEqualStrings(dir ++ "/app.hull", paths.items[1]);

    const h1 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    const h2 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expectEqualSlices(u8, &h1, &h2);

    // Editing a dependent module invalidates composite hash immediately
    try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #111827 }\n");
    const h3 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h1, &h3));

    // Editing .config.hull also invalidates composite hash
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"ui\": \"./ui2\" } }\n");
    const h4 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h3, &h4));
}

test "WatchState tracks all 4 HMR tiers: css_hot, gpu_hot, slab_hot, full_reload, and diagnostics" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var state: WatchState = .{};
    defer state.deinit(gpa);

    const v1 =
        \\theme Base { bg: #0b0d11, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s1 = try state.processSource(io, gpa, v1);
    defer s1.deinit(gpa);
    try std.testing.expect(s1 == .compiled and s1.compiled.kind == .full_reload);
    try std.testing.expect(std.mem.indexOf(u8, s1.compiled.assets.gpu_wgsl, "fs_path") != null);

    var s_same = try state.processSource(io, gpa, v1);
    defer s_same.deinit(gpa);
    try std.testing.expect(s_same == .unchanged);

    // 1. Theme token hex edit -> css_hot (0 state loss!)
    const v2_css =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s2 = try state.processSource(io, gpa, v2_css);
    defer s2.deinit(gpa);
    try std.testing.expect(s2 == .compiled and s2.compiled.kind == .css_hot);

    // 2. @canvas Canvas / WGSL mark edit (slab & JS unchanged!) -> gpu_hot!
    const v3_gpu =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s3 = try state.processSource(io, gpa, v3_gpu);
    defer s3.deinit(gpa);
    try std.testing.expect(s3 == .compiled);
    try std.testing.expectEqual(UpdateKind.gpu_hot, s3.compiled.kind);
    try std.testing.expect(std.mem.indexOf(u8, s3.compiled.assets.gpu_wgsl, "fs_circle") != null);

    // 3. Action body edit (same slab sig_hash, JS changed) -> slab_hot!
    const v4_js =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += 2 }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s4 = try state.processSource(io, gpa, v4_js);
    defer s4.deinit(gpa);
    try std.testing.expect(s4 == .compiled and s4.compiled.kind == .slab_hot);

    // 4. Slab schema edit (slab_sig_hex changes) -> full_reload!
    const v5_schema =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, extra: u32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += 2 }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s5 = try state.processSource(io, gpa, v5_schema);
    defer s5.deinit(gpa);
    try std.testing.expect(s5 == .compiled and s5.compiled.kind == .full_reload);

    // 5. Verification error -> failed with diagnostics
    var s6 = try state.processSource(io, gpa, "hull BadRing[1000, ring] { code: [1000]u16 }");
    defer s6.deinit(gpa);
    try std.testing.expect(s6 == .failed and s6.failed.diagnostics.items.len > 0);
}

test "compileSourceWithOptions honors max_file_lines and keeps warnings out of error overlays" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var big_ok: std.ArrayList(u8) = .empty;
    defer big_ok.deinit(gpa);
    try big_ok.appendSlice(gpa, "hull Big { x: u32 }\nview App(b: Big) { @dom Stack(role: Main) { Text(label: \"X\", value: b.x) } }\n");
    for (0..520) |_| try big_ok.appendSlice(gpa, "// pad\n");

    // Default max_file_lines=500 -> compiles OK and surfaces W_FILE_TOO_LARGE in warnings.
    var r_warn = try watcher.compileSourceWithOptions(io, gpa, big_ok.items, 1, .{});
    defer r_warn.deinit(gpa);
    try std.testing.expect(r_warn.ok);
    try std.testing.expectEqual(@as(usize, 1), r_warn.diagnostics.items.len);
    try std.testing.expectEqualStrings("W_FILE_TOO_LARGE", r_warn.diagnostics.items[0].code);

    // max_file_lines=0 -> compiles OK with 0 warnings.
    var r_off = try watcher.compileSourceWithOptions(io, gpa, big_ok.items, 2, .{ .max_file_lines = 0 });
    defer r_off.deinit(gpa);
    try std.testing.expect(r_off.ok);
    try std.testing.expectEqual(@as(usize, 0), r_off.diagnostics.items.len);

    // Real error + 520 lines -> error overlay contains only blocking errors, not W_FILE_TOO_LARGE.
    var big_err: std.ArrayList(u8) = .empty;
    defer big_err.deinit(gpa);
    try big_err.appendSlice(gpa, "hull BadRing[1000, ring] { code: [1000]u16 }\n");
    for (0..520) |_| try big_err.appendSlice(gpa, "// pad\n");
    var r_fail = try watcher.compileSourceWithOptions(io, gpa, big_err.items, 3, .{});
    defer r_fail.deinit(gpa);
    try std.testing.expect(!r_fail.ok);
    try std.testing.expect(r_fail.diagnostics.items.len > 0);
    for (r_fail.diagnostics.items) |d| {
        try std.testing.expect(!std.mem.eql(u8, d.code, "W_FILE_TOO_LARGE"));
    }
}

test "WatchState re-verifies on non-lint VerifyOptions changes (a11y.contrast) and maps linked warning lines" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var state: WatchState = .{};
    defer state.deinit(gpa);

    const low_contrast = "theme Bad {\n  bg: #ffffff\n  fg: #a1a1aa\n}\nhull C { x: u32 }\nview App(c: C) uses Bad { @dom Stack(role: Main) { Text(label: \"X\", value: c.x) } }\n";
    var s1 = try state.processSourceWithOptions(io, gpa, low_contrast, .{});
    defer s1.deinit(gpa);
    try std.testing.expect(s1 == .failed);

    // Repeating the same failing source on initial startup returns .unchanged (no stderr/WS flood).
    var s1_repeat = try state.processSourceWithOptions(io, gpa, low_contrast, .{});
    defer s1_repeat.deinit(gpa);
    try std.testing.expect(s1_repeat == .unchanged);

    // Invalidating after a load error forces re-verification so broken source still reports .failed!
    state.invalidateSourceCache();
    var s1_recheck = try state.processSourceWithOptions(io, gpa, low_contrast, .{});
    defer s1_recheck.deinit(gpa);
    try std.testing.expect(s1_recheck == .failed);

    // Changing only a11y.contrast to .off must NOT return .unchanged; it must transition to .compiled!
    var s2 = try state.processSourceWithOptions(io, gpa, low_contrast, .{ .a11y = .{ .contrast = .off } });
    defer s2.deinit(gpa);
    try std.testing.expect(s2 == .compiled);

    // Repeating same source + same VerifyOptions returns .unchanged.
    var s3 = try state.processSourceWithOptions(io, gpa, low_contrast, .{ .a11y = .{ .contrast = .off } });
    defer s3.deinit(gpa);
    try std.testing.expect(s3 == .unchanged);

    // Linked source line mapping attributes imported-module warnings to the imported module's line 1.
    const linked = "// @module src/heavy.hull\nhull Heavy { x: u32 }\n// @module src/app.hull\nhull App { y: u32 }\n";
    const loc_heavy = watcher.mapLinkedLine(linked, "src/app.hull", 2);
    try std.testing.expectEqualStrings("src/heavy.hull", loc_heavy.file);
    try std.testing.expectEqual(@as(u32, 1), loc_heavy.line);
    const loc_app = watcher.mapLinkedLine(linked, "src/app.hull", 4);
    try std.testing.expectEqualStrings("src/app.hull", loc_app.file);
    try std.testing.expectEqual(@as(u32, 1), loc_app.line);

    // Reverting after a failure re-compiles cleanly (not .unchanged), allowing ServerState to clear the overlay.
    var s4_err = try state.processSourceWithOptions(io, gpa, low_contrast, .{});
    defer s4_err.deinit(gpa);
    try std.testing.expect(s4_err == .failed);
    var s5_recover = try state.processSourceWithOptions(io, gpa, low_contrast, .{ .a11y = .{ .contrast = .off } });
    defer s5_recover.deinit(gpa);
    try std.testing.expect(s5_recover == .compiled);
}

test "findNearestConfig resolves relative nested entry paths upward to ancestor .config.hull" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dev-rel-cfg" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/sub");
    try sys.writeFile(io, dir ++ "/.config.hull", "config { lint { max_file_lines: 0 } }\n");
    try sys.writeFile(io, dir ++ "/sub/app.hull", "hull A { x: u32 }\n");

    const found = (try watcher.deps.findNearestConfig(io, gpa, dir ++ "/sub/app.hull")).?;
    defer gpa.free(found);
    try std.testing.expect(std.mem.endsWith(u8, found, ".config.hull"));
    const h1 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/sub/app.hull", &.{})).?;
    try sys.writeFile(io, dir ++ "/.config.hull", "config { lint { max_file_lines: 10 } }\n");
    const h2 = (try watcher.computeCompositeHash(io, gpa, dir ++ "/sub/app.hull", &.{})).?;
    try std.testing.expect(!std.mem.eql(u8, &h1, &h2));
}

test "compileSource rejects @layout(aosoa4) with E_LAYOUT_INVALID (web dev target)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const src =
        \\@layout(aosoa4)
        \\hull Hot[16] {
        \\  x: [16]f32
        \\}
    ;
    var res = try watcher.compileSource(io, gpa, src, 1);
    defer res.deinit(gpa);
    try std.testing.expect(!res.ok);
    try std.testing.expect(res.diagnostics.items.len > 0);
    try std.testing.expectEqualStrings("E_LAYOUT_INVALID", res.diagnostics.items[0].code);
}
