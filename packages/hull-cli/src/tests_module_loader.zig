//! Unit and security tests for `module_loader.zig` (Findings #36, #37, #39).
//! Covers single-file passthrough, diamond deduplication, nested relative & package imports,
//! cycle detection, per-module independent syntax checks (no cross-file brace linking),
//! exact imported file:line attribution, removal of CWD fallback, and workspace containment jail.

const std = @import("std");
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ml = @import("module_loader.zig");

test "single-file passthrough preserves exact source" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-single" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const src = "theme Base { bg: #0b0d11 }\nhull Counter { val: i32 }\n";
    try sys.writeFile(io, dir ++ "/solo.hull", src);
    var linked = try ml.loadLinkedSource(io, gpa, dir ++ "/solo.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), linked.module_count);
    try std.testing.expectEqualStrings(src, linked.source);
}

test "diamond imports deduplicate in topological order and parse cleanly" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-diamond" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/ui");
    try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #0b0d11 }\n");
    try sys.writeFile(io, dir ++ "/a.hull", "use \"./ui/tokens\"\nhull StateA { x: i32 }\n");
    try sys.writeFile(io, dir ++ "/b.hull", "use ./ui/tokens.hull\nhull StateB { y: i32 }\n");
    try sys.writeFile(io, dir ++ "/main.hull", "use ./a\nuse \"b\"\naction noop(a: mut StateA) effects pure { a.x += 1 }\n");

    var linked = try ml.loadLinkedSource(io, gpa, dir ++ "/main.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), linked.module_count);
    const p_tok = std.mem.indexOf(u8, linked.source, "theme Base").?;
    const p_a = std.mem.indexOf(u8, linked.source, "hull StateA").?;
    const p_b = std.mem.indexOf(u8, linked.source, "hull StateB").?;
    const p_main = std.mem.indexOf(u8, linked.source, "action noop").?;
    try std.testing.expect(p_tok < p_a and p_a < p_b and p_b < p_main);
    try std.testing.expect(std.mem.indexOfPos(u8, linked.source, p_tok + 1, "theme Base") == null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "\nuse ") == null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "// @module ") != null);
    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
}

test "nested relative imports resolve ./ and ../ inside workspace and reject CWD fallback (Finding #37)" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-nested" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/pages");
    try sys.ensureDir(io, dir ++ "/shared");
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");
    try sys.writeFile(io, dir ++ "/shared/model.hull", "hull Model { count: i32 }\n");
    try sys.writeFile(io, dir ++ "/pages/home.hull", "use ../shared/model\naction inc(m: mut Model) effects pure { m.count += 1 }\n");
    try sys.writeFile(io, dir ++ "/entry.hull", "use ./pages/home\nuse ./shared/model\nroute \"/\" { view: Home }\n");

    var linked = try ml.loadLinkedSource(io, gpa, dir ++ "/entry.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), linked.module_count);
    const p_model = std.mem.indexOf(u8, linked.source, "hull Model").?;
    const p_home = std.mem.indexOf(u8, linked.source, "action inc").?;
    const p_entry = std.mem.indexOf(u8, linked.source, "route").?;
    try std.testing.expect(p_model < p_home and p_home < p_entry);

    // Bare process-CWD fallback (`use .hull/test-mod-nested/shared/model`) MUST fail (no CWD fallback!).
    try sys.writeFile(io, dir ++ "/cwd_bad.hull", "use " ++ dir ++ "/shared/model\nhull Z { x: i32 }\n");
    try std.testing.expectError(error.ModuleNotFound, ml.loadLinkedSource(io, gpa, dir ++ "/cwd_bad.hull", null));
}

test "cycle detection returns ImportCycle and missing returns ModuleNotFound" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-cycle" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/a.hull", "use ./b\nhull A { v: i32 }\n");
    try sys.writeFile(io, dir ++ "/b.hull", "use ./a\nhull B { v: i32 }\n");
    try sys.writeFile(io, dir ++ "/bad.hull", "use ./does_not_exist\n");

    var err_info: ml.LoadErrorInfo = .{};
    defer err_info.deinit(gpa);
    try std.testing.expectError(error.ImportCycle, ml.loadLinkedSource(io, gpa, dir ++ "/a.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "import cycle") != null);
    try std.testing.expectError(error.ModuleNotFound, ml.loadLinkedSource(io, gpa, dir ++ "/bad.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "not found") != null);
}

test "config package mappings resolve bare package imports across sibling dirs" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-pkg" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/app/src");
    try sys.ensureDir(io, root ++ "/acme-kit/components");
    try sys.writeFile(io, root ++ "/app/.config.hull", "config {\n  packages {\n    \"acme-kit\": \"../acme-kit\"\n  }\n}\n");
    try sys.writeFile(io, root ++ "/acme-kit/tokens.hull", "theme Base { bg: #0b0d11 }\n");
    try sys.writeFile(io, root ++ "/acme-kit/components/primitives.hull", "use \"../tokens\"\nhull BtnState { clicks: i32 }\n");
    try sys.writeFile(io, root ++ "/app/src/demo.hull", "use \"acme-kit/tokens\"\nuse \"acme-kit/components/primitives\"\naction tap(b: mut BtnState) effects pure { b.clicks += 1 }\n");

    var linked = try ml.loadLinkedSource(io, gpa, root ++ "/app/src/demo.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), linked.module_count);
    const p_tok = std.mem.indexOf(u8, linked.source, "theme Base").?;
    const p_btn = std.mem.indexOf(u8, linked.source, "hull BtnState").?;
    const p_demo = std.mem.indexOf(u8, linked.source, "action tap").?;
    try std.testing.expect(p_tok < p_btn and p_btn < p_demo);
    try std.testing.expect(std.mem.indexOfPos(u8, linked.source, p_tok + 1, "theme Base") == null);
    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
}

test "Finding #36/#37: per-module parse rejects unclosed brace & malformed use, maps imported line/file, and jails use paths" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-mod-hardening" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/ws");
    try sys.writeFile(io, root ++ "/outside.hull", "hull Secret { x: i32 }\n");
    try sys.writeFile(io, root ++ "/ws/.config.hull", "config {}\n");

    // 1. Unclosed `{` in imported module MUST fail per-module on lib.hull, never link with stray `}` in main.hull!
    try sys.writeFile(io, root ++ "/ws/unclosed.hull", "hull Broken {\n  x: i32\n");
    try sys.writeFile(io, root ++ "/ws/main_unclosed.hull", "use ./unclosed\n}\nhull Ok { y: i32 }\n");
    var ei1: ml.LoadErrorInfo = .{};
    defer ei1.deinit(gpa);
    try std.testing.expectError(error.ModuleSyntaxError, ml.loadLinkedSource(io, gpa, root ++ "/ws/main_unclosed.hull", &ei1));
    try std.testing.expectEqualStrings("E_SYNTAX_UNCLOSED", ei1.code.?);
    try std.testing.expect(std.mem.endsWith(u8, ei1.file.?, "unclosed.hull"));

    // 2. Malformed `use./ dom` fails cleanly with E_USE_SYNTAX instead of silently dropping import.
    try sys.writeFile(io, root ++ "/ws/bad_use.hull", "use./ dom\nhull S { x: i32 }\n");
    var ei2: ml.LoadErrorInfo = .{};
    defer ei2.deinit(gpa);
    try std.testing.expectError(error.InvalidUseSyntax, ml.loadLinkedSource(io, gpa, root ++ "/ws/bad_use.hull", &ei2));
    try std.testing.expectEqualStrings("E_USE_SYNTAX", ei2.code.?);

    // 3. `../outside` traversal and absolute path outside workspace rejected with E_USE_PATH.
    try sys.writeFile(io, root ++ "/ws/escape_rel.hull", "use ../outside\nhull S { x: i32 }\n");
    var ei3: ml.LoadErrorInfo = .{};
    defer ei3.deinit(gpa);
    try std.testing.expectError(error.ModulePathInvalid, ml.loadLinkedSource(io, gpa, root ++ "/ws/escape_rel.hull", &ei3));
    try std.testing.expectEqualStrings("E_USE_PATH", ei3.code.?);

    try sys.writeFile(io, root ++ "/ws/escape_abs.hull", "use \"/etc/passwd\"\nhull S { x: i32 }\n");
    var ei4: ml.LoadErrorInfo = .{};
    defer ei4.deinit(gpa);
    try std.testing.expectError(error.ModulePathInvalid, ml.loadLinkedSource(io, gpa, root ++ "/ws/escape_abs.hull", &ei4));
    try std.testing.expectEqualStrings("E_USE_PATH", ei4.code.?);

    // 3b. Symlink inside workspace resolving outside workspace rejected with E_USE_PATH.
    const outside_canon = try sys.realPathAlloc(io, gpa, root ++ "/outside.hull");
    defer gpa.free(outside_canon);
    var ws_dir = try std.Io.Dir.cwd().openDir(io, root ++ "/ws", .{});
    defer ws_dir.close(io);
    ws_dir.symLink(io, outside_canon, "sym_leak.hull", .{}) catch {};
    try sys.writeFile(io, root ++ "/ws/escape_sym.hull", "use ./sym_leak\nhull S { x: i32 }\n");
    var ei5: ml.LoadErrorInfo = .{};
    defer ei5.deinit(gpa);
    try std.testing.expectError(error.ModulePathInvalid, ml.loadLinkedSource(io, gpa, root ++ "/ws/escape_sym.hull", &ei5));
    try std.testing.expectEqualStrings("E_USE_PATH", ei5.code.?);

    // 4. Exact imported line/file attribution via LinkedSource.mapLine
    try sys.writeFile(io, root ++ "/ws/lib.hull", "// 1\n// 2\n// 3\n// 4\n// 5\n// 6\n// 7\ntheme Bad { bg: #ffffff, fg: #a1a1aa }\n");
    try sys.writeFile(io, root ++ "/ws/main_map.hull", "use ./lib\nhull Ok { x: i32 }\n");
    var linked = try ml.loadLinkedSource(io, gpa, root ++ "/ws/main_map.hull", null);
    defer linked.deinit(gpa);
    const bad_pos = std.mem.indexOf(u8, linked.source, "theme Bad").?;
    const linked_lc = syntax.lexer.lineCol(linked.source, @intCast(bad_pos));
    try std.testing.expectEqual(@as(u32, 9), linked_lc.line); // 1 header line + line 8 of lib.hull
    const mapped = linked.mapLine(root ++ "/ws/main_map.hull", linked_lc.line);
    try std.testing.expect(std.mem.endsWith(u8, mapped.file, "lib.hull"));
    try std.testing.expectEqual(@as(u32, 8), mapped.line);
}
