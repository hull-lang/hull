//! Unit and security tests for `module_loader.zig` (Findings #36, #37, #39).
//! Covers single-file passthrough, diamond deduplication, nested relative & package imports,
//! cycle detection, per-module independent syntax checks (no cross-file brace linking),
//! exact imported file:line attribution, removal of CWD fallback, and workspace containment jail.

const std = @import("std");
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ml = @import("module_loader.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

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

test "layers DAG, self-subtree isolation, deny_libs, data_only, and WGSL @hull-structs enforcement" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-layers-dag" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/core");
    try sys.ensureDir(io, root ++ "/parts");
    try sys.ensureDir(io, root ++ "/libs/hull-3d");
    try sys.ensureDir(io, root ++ "/games/alpha/content");
    try sys.ensureDir(io, root ++ "/games/beta/content");

    try sys.writeFile(io, root ++ "/.config.hull",
        \\config {
        \\  packages { "hull-3d": "./libs/hull-3d" }
        \\  layers {
        \\    layer core { dir: "core", allow: ["core"], deny_libs: ["libs/hull-3d"] }
        \\    layer parts { dir: "parts", allow: ["core", "parts"] }
        \\    layer content { dir: "games/*/content", allow: ["core", "parts"], data_only: true }
        \\    layer games { dir: "games/*", allow: ["core", "parts", "self"], deny_libs: ["libs/hull-3d"] }
        \\  }
        \\}
    );
    try sys.writeFile(io, root ++ "/core/types.hull", "hull CoreTypes { tick: u32 }\n");
    try sys.writeFile(io, root ++ "/parts/move.hull", "use \"../core/types\"\nhull Mover { speed: f32 }\n");
    try sys.writeFile(io, root ++ "/libs/hull-3d/mesh.hull", "hull Mesh3D { verts: u32 }\n");
    try sys.writeFile(io, root ++ "/games/alpha/helper.hull", "hull AlphaHelper { score: u32 }\n");
    try sys.writeFile(io, root ++ "/games/beta/sim.hull", "hull BetaSim { x: u32 }\n");
    try sys.writeFile(io, root ++ "/games/beta/content/defs.hull", "hull BetaDefs[4] { hp: f32 }\n");
    try sys.writeFile(io, root ++ "/games/alpha/content/defs.hull",
        \\use "../../../core/types"
        \\use "../../../parts/move"
        \\enum Kind { Grunt, Boss }
        \\hull UnitDefs[4] { hp: f32, kind: Kind }
        \\action populate_defs() effects pure {
        \\  UnitDefs.hp[0] = 100.0
        \\}
    );
    try sys.writeFile(io, root ++ "/games/alpha/sim.hull",
        \\use "../../core/types"
        \\use "../../parts/move"
        \\use "./helper"
        \\use "./content/defs"
        \\hull AlphaWorld { active: u32 }
    );

    // 1. Positive: games/alpha/sim imports core, parts, same-game helper, and same-game data_only content
    var ok_linked = try ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/sim.hull", null);
    defer ok_linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 5), ok_linked.module_count);

    // 2. Negative: core importing parts -> E_LAYER_IMPORT
    try sys.writeFile(io, root ++ "/core/bad_upward.hull", "use \"../parts/move\"\nhull Bad { x: u32 }\n");
    var ei1: ml.LoadErrorInfo = .{};
    defer ei1.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/core/bad_upward.hull", &ei1));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei1.code.?);
    try std.testing.expectEqual(@as(u32, 1), ei1.line);
    try std.testing.expect(std.mem.indexOf(u8, ei1.message.?, "parts") != null);

    // 3. Negative: cross-game import (alpha -> beta) forbidden despite `allow: ["self"]` -> E_LAYER_IMPORT
    try sys.writeFile(io, root ++ "/games/alpha/bad_cross.hull", "use \"../beta/sim\"\nhull Cross { x: u32 }\n");
    var ei2: ml.LoadErrorInfo = .{};
    defer ei2.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/bad_cross.hull", &ei2));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei2.code.?);

    try sys.writeFile(io, root ++ "/games/alpha/bad_cross_content.hull", "use \"../beta/content/defs\"\nhull Cross2 { x: u32 }\n");
    var ei2b: ml.LoadErrorInfo = .{};
    defer ei2b.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/bad_cross_content.hull", &ei2b));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei2b.code.?);

    // 4. Negative: deny_libs catches both relative and package-aliased imports -> E_LAYER_DENY_LIB
    try sys.writeFile(io, root ++ "/games/alpha/bad_lib_rel.hull", "use \"../../libs/hull-3d/mesh\"\nhull BadLib { x: u32 }\n");
    var ei3: ml.LoadErrorInfo = .{};
    defer ei3.deinit(gpa);
    try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/bad_lib_rel.hull", &ei3));
    try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei3.code.?);

    try sys.writeFile(io, root ++ "/games/alpha/bad_lib_pkg.hull", "use \"hull-3d/mesh\"\nhull BadLibPkg { x: u32 }\n");
    var ei3b: ml.LoadErrorInfo = .{};
    defer ei3b.deinit(gpa);
    try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/bad_lib_pkg.hull", &ei3b));
    try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei3b.code.?);

    // 5. Negative: data_only rejects if, for, while, match, non-populate_defs actions, and host effects -> E_CONTENT_DATA_ONLY
    const bad_content_cases = [_][]const u8{
        "hull D[4] { x: u32 }\naction populate_defs(n: u32) effects pure { if n > 0 { D.x[0] = 1 } }\n",
        "hull D[4] { x: u32 }\naction populate_defs() effects pure { for i in 0..4 { D.x[i] = 1 } }\n",
        "hull D[4] { x: u32 }\naction populate_defs(n: u32) effects pure { while n > 0 { D.x[0] = 1 } }\n",
        "hull D[4] { x: u32 }\naction populate_defs(n: u32) effects pure { match n { 0 => { D.x[0] = 1 } _ => { D.x[0] = 2 } } }\n",
        "hull D[4] { x: u32 }\naction tick() effects pure { D.x[0] = 1 }\n",
        "hull D[4] { x: u32 }\naction populate_defs() effects Host.audio { D.x[0] = 1 }\n",
    };
    for (bad_content_cases, 0..) |src, ci| {
        const p = try std.fmt.allocPrint(gpa, "{s}/games/alpha/content/bad_{d}.hull", .{ root, ci });
        defer gpa.free(p);
        try sys.writeFile(io, p, src);
        var ei_c: ml.LoadErrorInfo = .{};
        defer ei_c.deinit(gpa);
        try std.testing.expectError(error.ContentDataOnlyViolation, ml.loadLinkedSource(io, gpa, p, &ei_c));
        try std.testing.expectEqualStrings("E_CONTENT_DATA_ONLY", ei_c.code.?);
    }

    // 6. WGSL `// @hull-structs "..."` layer check in `cmd_wgsl`:
    try sys.writeFile(io, root ++ "/core/ok.wgsl",
        \\// @hull-structs "./types.hull"
        \\@compute @workgroup_size(1) fn main() {}
    );
    var aw_ok: std.Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/core/ok.wgsl" }, &aw_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "\"ok\":true") != null);

    try sys.writeFile(io, root ++ "/core/bad_layer.wgsl",
        \\// @hull-structs "../games/alpha/sim.hull"
        \\@compute @workgroup_size(1) fn main() {}
    );
    var aw_bad: std.Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/core/bad_layer.wgsl" }, &aw_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "\"ok\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_LAYER_IMPORT") != null);

    try sys.writeFile(io, root ++ "/core/bad_deny.wgsl",
        \\// @hull-structs "../libs/hull-3d/mesh.hull"
        \\@compute @workgroup_size(1) fn main() {}
    );
    var aw_deny: std.Io.Writer.Allocating = .init(gpa);
    defer aw_deny.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/core/bad_deny.wgsl" }, &aw_deny.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_deny.written(), "E_LAYER_DENY_LIB") != null);

    // 7. data_only rejects arbitrary function calls in populate_defs while allowing scalar/vector constructors
    try sys.writeFile(io, root ++ "/games/alpha/content/ok_ctors.hull",
        \\hull VecDefs[4] { hp: f32, pos: Vec3 }
        \\action populate_defs() effects pure {
        \\  VecDefs.hp[0] = f32(10)
        \\  VecDefs.pos[0] = Vec3(1.0, 2.0, 3.0)
        \\}
    );
    var ok_ctors = try ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/content/ok_ctors.hull", null);
    defer ok_ctors.deinit(gpa);

    try sys.writeFile(io, root ++ "/games/alpha/content/bad_call.hull",
        \\hull BadDefs[4] { hp: f32 }
        \\action populate_defs() effects pure {
        \\  BadDefs.hp[0] = compute_hp(10.0)
        \\}
    );
    var ei_call: ml.LoadErrorInfo = .{};
    defer ei_call.deinit(gpa);
    try std.testing.expectError(error.ContentDataOnlyViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/content/bad_call.hull", &ei_call));
    try std.testing.expectEqualStrings("E_CONTENT_DATA_ONLY", ei_call.code.?);

    // 8. data_only enforces deny_libs (inherited from enclosing layer and explicit)
    try sys.writeFile(io, root ++ "/games/alpha/content/bad_deny_lib.hull",
        \\use "hull-3d/mesh"
        \\hull DeniedDefs[4] { hp: f32 }
        \\action populate_defs() effects pure {
        \\  DeniedDefs.hp[0] = 1.0
        \\}
    );
    var ei_cdeny: ml.LoadErrorInfo = .{};
    defer ei_cdeny.deinit(gpa);
    try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, root ++ "/games/alpha/content/bad_deny_lib.hull", &ei_cdeny));
    try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei_cdeny.code.?);

    // 9. Unclassified importer cannot import classified layer; classified importer cannot import unclassified target outside subtree
    try sys.ensureDir(io, root ++ "/scratch");
    try sys.writeFile(io, root ++ "/scratch/util.hull", "hull ScratchUtil { x: u32 }\n");
    try sys.writeFile(io, root ++ "/scratch/sneak.hull", "use \"../core/types\"\nhull Sneak { x: u32 }\n");
    var ei_unclass_imp: ml.LoadErrorInfo = .{};
    defer ei_unclass_imp.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/scratch/sneak.hull", &ei_unclass_imp));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei_unclass_imp.code.?);

    try sys.writeFile(io, root ++ "/parts/sneak_unclass.hull", "use \"../scratch/util\"\nhull BadUnclass { x: u32 }\n");
    var ei_unclass_tgt: ml.LoadErrorInfo = .{};
    defer ei_unclass_tgt.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/parts/sneak_unclass.hull", &ei_unclass_tgt));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei_unclass_tgt.code.?);
}

test "layers allow configured external packages, reject unlisted packages, and check WGSL @hull-structs" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-layers-ext-pkg" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/ext-engine/core");
    try sys.ensureDir(io, root ++ "/ext-banned");
    try sys.ensureDir(io, root ++ "/ext-unlisted");
    try sys.ensureDir(io, root ++ "/game/content");
    try sys.ensureDir(io, root ++ "/game/sim");

    try sys.writeFile(io, root ++ "/ext-engine/core/physics.hull", "hull Phys { dt: f32 }\n");
    try sys.writeFile(io, root ++ "/ext-engine/core/slab.hull", "use \"./physics\"\nhull EngineSlab { tick: u32 }\n");
    try sys.writeFile(io, root ++ "/ext-banned/mod.hull", "hull Banned { x: u32 }\n");
    try sys.writeFile(io, root ++ "/ext-unlisted/mod.hull", "hull Unlisted { x: u32 }\n");
    try sys.writeFile(io, root ++ "/game/.config.hull",
        \\config {
        \\  packages {
        \\    "hull-engine": "../ext-engine"
        \\    "ext-banned": "../ext-banned"
        \\    "ext-unlisted": "../ext-unlisted"
        \\  }
        \\  layers {
        \\    layer content { dir: "content", allow: ["hull-engine", "self"], data_only: true }
        \\    layer sim { dir: "sim", allow: ["hull-engine", "content", "self"], deny_libs: ["ext-banned"] }
        \\  }
        \\}
    );
    try sys.writeFile(io, root ++ "/game/content/defs.hull",
        \\use "hull-engine/core/slab"
        \\hull UnitDefs[4] { hp: [4]f32 }
        \\action populate_defs() effects pure {
        \\  UnitDefs.hp[0] = 100.0
        \\}
    );
    try sys.writeFile(io, root ++ "/game/sim/world.hull",
        \\use "hull-engine/core/slab"
        \\use "../content/defs"
        \\hull World { active: u32 }
    );

    // 1. Positive: sim & data_only content import allowed external package (which imports its own internal sibling).
    var ok_linked = try ml.loadLinkedSource(io, gpa, root ++ "/game/sim/world.hull", null);
    defer ok_linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), ok_linked.module_count);

    // 2. Negative: unlisted external package rejected with E_LAYER_IMPORT naming the package.
    try sys.writeFile(io, root ++ "/game/sim/bad_unlisted.hull", "use \"ext-unlisted/mod\"\nhull Bad { x: u32 }\n");
    var ei1: ml.LoadErrorInfo = .{};
    defer ei1.deinit(gpa);
    try std.testing.expectError(error.LayerImportViolation, ml.loadLinkedSource(io, gpa, root ++ "/game/sim/bad_unlisted.hull", &ei1));
    try std.testing.expectEqualStrings("E_LAYER_IMPORT", ei1.code.?);
    try std.testing.expect(std.mem.indexOf(u8, ei1.message.?, "ext-unlisted") != null);

    // 3. Negative: external package listed in deny_libs rejected with E_LAYER_DENY_LIB by package name.
    try sys.writeFile(io, root ++ "/game/sim/bad_banned.hull", "use \"ext-banned/mod\"\nhull Bad2 { x: u32 }\n");
    var ei2: ml.LoadErrorInfo = .{};
    defer ei2.deinit(gpa);
    try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, root ++ "/game/sim/bad_banned.hull", &ei2));
    try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei2.code.?);

    // 4. WGSL @hull-structs enforces external package allow/deny rules identically.
    try sys.writeFile(io, root ++ "/game/sim/ok.wgsl", "// @hull-structs \"hull-engine/core/slab.hull\"\n@compute @workgroup_size(1) fn main() {}\n");
    var aw_ok: std.Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/game/sim/ok.wgsl" }, &aw_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "\"ok\":true") != null);

    try sys.writeFile(io, root ++ "/game/sim/bad.wgsl", "// @hull-structs \"ext-unlisted/mod.hull\"\n@compute @workgroup_size(1) fn main() {}\n");
    var aw_bad: std.Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/game/sim/bad.wgsl" }, &aw_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_LAYER_IMPORT") != null);

    try sys.writeFile(io, root ++ "/game/sim/bad_deny.wgsl", "// @hull-structs \"ext-banned/mod.hull\"\n@compute @workgroup_size(1) fn main() {}\n");
    var aw_deny: std.Io.Writer.Allocating = .init(gpa);
    defer aw_deny.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/game/sim/bad_deny.wgsl" }, &aw_deny.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_deny.written(), "E_LAYER_DENY_LIB") != null);
}
