//! End-to-end tests for compile-time `@embed("relative/path.wgsl")` expansion,
//! full compiler pipeline (`loadLinkedSource` -> `syntax` -> `ir` -> `emit-web`/`emit-gpu`),
//! embedded file path/hash tracking, comment/string exclusion, and `E_EMBED_PATH` security guards.

const std = @import("std");
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_web = @import("hull_emit_web");
const emit_gpu = @import("hull_emit_gpu");
const module_loader = @import("module_loader.zig");
const embed_loader = @import("embed_loader.zig");

test "@embed shader.wgsl with comments, quotes, newlines compiles through syntax -> ir -> emit-web + emit-gpu" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-embed-pipeline" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/shaders");
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");

    const wgsl_src =
        "// Ocean wave shader: \"WaveScene\" v2\n" ++
        "// Notes: backslash \\ and tab\there\r\n" ++
        "let e0 = source[0u];\n" ++
        "let wave = sin(in.world.x * 0.05 + cam.time_s);\n" ++
        "return vec4<f32>(fract(e0 + wave), cam.theme_dark, 0.42, 1.0);\n";
    try sys.writeFile(io, dir ++ "/shaders/ocean.wgsl", wgsl_src);

    const slab_src =
        \\// Commented @embed("should_not_load.wgsl") must be ignored
        \\theme Sea {
        \\  bg: #08111f
        \\  fg: #f8fafc
        \\  primary: #38bdf8
        \\}
        \\hull Fleet[64, ring] {
        \\  speed: [64]f32
        \\}
        \\view WaveScene(f: Fleet) uses Sea {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main, bg: Sea.bg) {
        \\    Text(value: "@embed(\"literal_not_expanded.wgsl\")")
        \\    @canvas Canvas(label: "Ocean Shader", role: Img, width: 640px, height: 360px, bg: Sea.bg) {
        \\      ShaderPass(
        \\        mode: "procedural",
        \\        camera: Camera2D,
        \\        source: f,
        \\        wgsl: @embed("./shaders/ocean.wgsl")
        \\      )
        \\    }
        \\  }
        \\}
        \\
    ;
    try sys.writeFile(io, dir ++ "/wave_scene.hull", slab_src);

    var err_info: module_loader.LoadErrorInfo = .{};
    defer err_info.deinit(gpa);
    var linked = try module_loader.loadLinkedSource(io, gpa, dir ++ "/wave_scene.hull", &err_info);
    defer linked.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), linked.module_count);
    try std.testing.expectEqual(@as(usize, 1), linked.embedded_files.len);
    try std.testing.expectEqualStrings("./shaders/ocean.wgsl", linked.embedded_files[0].display_path);
    try std.testing.expect(std.mem.endsWith(u8, linked.embedded_files[0].path, "/shaders/ocean.wgsl"));

    var expected_hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(wgsl_src, &expected_hash, .{});
    try std.testing.expectEqualSlices(u8, &expected_hash, &linked.embedded_files[0].hash);

    // Comments and string literals mentioning @embed must remain untouched.
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "// Commented @embed(\"should_not_load.wgsl\")") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "@embed(\\\"literal_not_expanded.wgsl\\\")") != null);
    // The real @embed(...) must be replaced with an escaped Slab string literal.
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "wgsl: \"// Ocean wave shader: \\\"WaveScene\\\" v2\\n") != null);

    // Full Layer 1 pipeline: syntax -> ir -> emit-web + emit-gpu.
    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, linked.source, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), ir.tables.items.len);
    try std.testing.expectEqual(@as(usize, 1), ir.gpu_canvases.items.len);

    var web_bundle = try emit_web.emitWebBundleOpts(gpa, linked.source, &unit, .{ .format = .app });
    defer web_bundle.deinit(gpa);
    try std.testing.expect(web_bundle.html.len > 0 and web_bundle.js.len > 0);

    var gpu_bundle = try emit_gpu.emitGpuSceneBundle(gpa, linked.source, &unit);
    defer gpu_bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), gpu_bundle.shader_pass_count);
    try std.testing.expect(std.mem.indexOf(u8, gpu_bundle.wgsl, "let wave = sin(in.world.x * 0.05 + cam.time_s);") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_bundle.wgsl, "// Ocean wave shader: \"WaveScene\" v2") != null);
}

test "@embed supports sibling relative paths inside workspace and deduplicates embedded files" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-embed-multi" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/pages");
    try sys.ensureDir(io, dir ++ "/shaders");
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");
    try sys.writeFile(io, dir ++ "/shaders/shared.wgsl", "return vec4<f32>(1.0, 0.5, 0.25, 1.0);\n");
    try sys.writeFile(io, dir ++ "/pages/panel.hull", "hull P[8, ring] { v: [8]f32 }\nview Panel(p: P) { @canvas Canvas(label: \"P\", role: Img) { ShaderPass(mode: \"procedural\", camera: Camera2D, source: p, wgsl: @embed(\"../shaders/shared.wgsl\")) } }\n");
    try sys.writeFile(io, dir ++ "/main.hull", "use \"./pages/panel\"\nview Main(p: P) { @canvas Canvas(label: \"M\", role: Img) { ShaderPass(mode: \"procedural\", camera: Camera2D, source: p, wgsl: @embed(\"shaders/shared.wgsl\")) } }\n");

    var linked = try module_loader.loadLinkedSource(io, gpa, dir ++ "/main.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), linked.module_count);
    try std.testing.expectEqual(@as(usize, 1), linked.embedded_files.len);
    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
}

test "@embed security guard rejects path traversal, absolute paths, NUL bytes, and missing files" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-embed-sec" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");

    try sys.writeFile(io, dir ++ "/trav.hull", "view V() { @dom Text(value: @embed(\"../../etc/passwd\")) }\n");
    try sys.writeFile(io, dir ++ "/abs.hull", "view V() { @dom Text(value: @embed(\"/etc/passwd\")) }\n");
    try sys.writeFile(io, dir ++ "/nul_raw.hull", "view V() { @dom Text(value: @embed(\"a.wgsl\x00.txt\")) }\n");
    try sys.writeFile(io, dir ++ "/nul_esc.hull", "view V() { @dom Text(value: @embed(\"a.wgsl\\0\")) }\n");
    try sys.writeFile(io, dir ++ "/missing.hull", "view V() { @dom Text(value: @embed(\"missing.wgsl\")) }\n");

    var err_info: module_loader.LoadErrorInfo = .{};
    defer err_info.deinit(gpa);

    try std.testing.expectError(error.EmbedPathInvalid, module_loader.loadLinkedSource(io, gpa, dir ++ "/trav.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_PATH") != null);

    try std.testing.expectError(error.EmbedPathInvalid, module_loader.loadLinkedSource(io, gpa, dir ++ "/abs.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_PATH") != null);

    try std.testing.expectError(error.EmbedPathInvalid, module_loader.loadLinkedSource(io, gpa, dir ++ "/nul_raw.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_PATH") != null);

    try std.testing.expectError(error.EmbedPathInvalid, module_loader.loadLinkedSource(io, gpa, dir ++ "/nul_esc.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_PATH") != null);

    try std.testing.expectError(error.EmbedNotFound, module_loader.loadLinkedSource(io, gpa, dir ++ "/missing.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_NOT_FOUND") != null);
}

test "@embed security guard rejects non-regular paths, oversized files (>4 MiB), and cumulative bloat (>16 MiB)" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-embed-dos" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/not_a_file");
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");

    // 1. Non-regular path (directory) must fail closed with E_EMBED_PATH.
    try sys.writeFile(io, dir ++ "/dir_embed.hull", "view V() { @dom Text(value: @embed(\"not_a_file\")) }\n");

    // 2. Single file exceeding MAX_EMBED_BYTES (4 MiB + 1 byte) must fail with error.EmbedTooLarge.
    const too_big = try gpa.alloc(u8, embed_loader.MAX_EMBED_BYTES + 1);
    defer gpa.free(too_big);
    @memset(too_big, 'a');
    try sys.writeFile(io, dir ++ "/huge.txt", too_big);
    try sys.writeFile(io, dir ++ "/huge.hull", "view V() { @dom Text(value: @embed(\"huge.txt\")) }\n");

    // 3. Cumulative embeds exceeding MAX_TOTAL_EMBED_BYTES (5 * 4 MiB = 20 MiB > 16 MiB) must fail with error.EmbedTooLarge.
    try sys.writeFile(io, dir ++ "/chunk4m.txt", too_big[0..embed_loader.MAX_EMBED_BYTES]);
    try sys.writeFile(io, dir ++ "/cumul.hull",
        \\view V() {
        \\  @dom Stack() {
        \\    Text(value: @embed("chunk4m.txt"))
        \\    Text(value: @embed("chunk4m.txt"))
        \\    Text(value: @embed("chunk4m.txt"))
        \\    Text(value: @embed("chunk4m.txt"))
        \\    Text(value: @embed("chunk4m.txt"))
        \\  }
        \\}
        \\
    );

    var err_info: module_loader.LoadErrorInfo = .{};
    defer err_info.deinit(gpa);

    try std.testing.expectError(error.EmbedPathInvalid, module_loader.loadLinkedSource(io, gpa, dir ++ "/dir_embed.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_PATH") != null);

    try std.testing.expectError(error.EmbedTooLarge, module_loader.loadLinkedSource(io, gpa, dir ++ "/huge.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_TOO_LARGE") != null);

    try std.testing.expectError(error.EmbedTooLarge, module_loader.loadLinkedSource(io, gpa, dir ++ "/cumul.hull", &err_info));
    try std.testing.expect(err_info.message != null and std.mem.indexOf(u8, err_info.message.?, "E_EMBED_TOO_LARGE") != null);
}
