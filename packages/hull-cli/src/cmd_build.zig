//! CLI subcommand: `build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|arm64|x64|sim|rust]`.
//! Emits CSS, JS, manifest.json, content-hashed route chunks (enforcing route & cold_bytes budgets
//! in memory BEFORE any filesystem mutation), resumable SSR `index.html`, or standalone bundles.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const syntax = @import("hull_syntax");
const gpu_only = @import("hull_ir").gpu_only;
const verify_mod = @import("hull_verify");
const emit_web = @import("hull_emit_web");
const emit_gpu = @import("hull_emit_gpu");
const cli = @import("main.zig");
const config_loader = @import("config_loader.zig");
const module_loader = @import("module_loader.zig");
const json_out = @import("json_out.zig");
const cmd_targets = @import("cmd_targets.zig");

const BuildTarget = enum { web, canvas, canvas_media, native, wasm, arm64, x64, sim, rust };

fn writeOutFile(io: Io, gpa: std.mem.Allocator, out_dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir, name });
    defer gpa.free(full_path);
    try sys.writeFile(io, full_path, bytes);
}

fn isSafeChunkBasename(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOfAny(u8, name, "/\\\x00") != null) return false;
    return true;
}

/// Reads previously emitted manifest-owned route chunk names from `{out_dir}/manifest.json`
/// so stale build chunks can be cleaned without ever touching unrelated user `route-*.js` files.
fn loadPrevManifestChunks(io: Io, gpa: std.mem.Allocator, out_dir: []const u8) !std.ArrayList([]u8) {
    var owned: std.ArrayList([]u8) = .empty;
    errdefer {
        for (owned.items) |n| gpa.free(n);
        owned.deinit(gpa);
    }
    const manifest_path = try std.fmt.allocPrint(gpa, "{s}/manifest.json", .{out_dir});
    defer gpa.free(manifest_path);
    const raw = sys.readFileAlloc(io, gpa, manifest_path) catch return owned;
    defer gpa.free(raw);

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return owned;
    defer parsed.deinit();
    if (parsed.value != .object) return owned;
    const routes_val = parsed.value.object.get("routes") orelse return owned;
    if (routes_val != .array) return owned;
    for (routes_val.array.items) |rv| {
        if (rv != .object) continue;
        const ch = rv.object.get("chunk") orelse continue;
        if (ch != .string or !isSafeChunkBasename(ch.string)) continue;
        try owned.ensureUnusedCapacity(gpa, 1);
        owned.appendAssumeCapacity(try gpa.dupe(u8, ch.string));
    }
    return owned;
}

fn cleanReplacedManifestChunks(
    io: Io,
    out_dir: []const u8,
    prev_chunks: []const []u8,
    new_chunks: []const emit_web.ChunkFile,
) !void {
    if (prev_chunks.len == 0) return;
    const dir = Io.Dir.cwd().openDir(io, out_dir, .{}) catch return;
    defer dir.close(io);
    for (prev_chunks) |old_name| {
        var still_used = false;
        for (new_chunks) |nc| if (std.mem.eql(u8, nc.name, old_name)) {
            still_used = true;
            break;
        };
        if (still_used) continue;
        dir.deleteFile(io, old_name) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        };
    }
}

fn minOptU64(a: ?u64, b: ?u64) ?u64 {
    if (a) |va| {
        if (b) |vb| return @min(va, vb);
        return va;
    }
    return b;
}

pub fn runBuild(
    io: Io,
    gpa: std.mem.Allocator,
    args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    var out_dir: []const u8 = "dist";
    var format: emit_web.OutputFormat = .app;
    var target: BuildTarget = .web;
    var file_path: ?[]const u8 = null;
    var cap_cfg: ?[]const u8 = null;

    for (args) |a| {
        if (cli.isGlobalFlag(a)) continue;
        if (std.mem.startsWith(u8, a, "--out=")) {
            out_dir = a["--out=".len..];
            if (out_dir.len == 0) {
                try stdout.writeAll("error[E_CLI_ARGS]: `--out=` requires a non-empty output directory path\n");
                return 1;
            }
        } else if (std.mem.startsWith(u8, a, "--capacities-from=")) {
            cap_cfg = a["--capacities-from=".len..];
            if (cap_cfg.?.len == 0) {
                try stdout.writeAll("error[E_CLI_ARGS]: `--capacities-from=` requires a non-empty `.config.hull` path\n");
                return 1;
            }
        } else if (std.mem.startsWith(u8, a, "--target=")) {
            const val = a["--target=".len..];
            if (std.mem.eql(u8, val, "web")) target = .web else if (std.mem.eql(u8, val, "canvas")) target = .canvas else if (std.mem.eql(u8, val, "canvas-media")) target = .canvas_media else if (std.mem.eql(u8, val, "native")) target = .native else if (std.mem.eql(u8, val, "wasm")) target = .wasm else if (std.mem.eql(u8, val, "arm64")) target = .arm64 else if (std.mem.eql(u8, val, "x64")) target = .x64 else if (std.mem.eql(u8, val, "sim")) target = .sim else if (std.mem.eql(u8, val, "rust")) target = .rust else {
                try stdout.print("error[E_CLI_ARGS]: unknown --target=`{s}` (expected `web`, `canvas`, `canvas-media`, `native`, `wasm`, `arm64`, `x64`, `sim`, or `rust`)\n", .{val});
                return 1;
            }
        } else if (std.mem.startsWith(u8, a, "--format=")) {
            const val = a["--format=".len..];
            if (std.mem.eql(u8, val, "app")) format = .app else if (std.mem.eql(u8, val, "esm")) format = .esm else {
                try stdout.print("error[E_CLI_ARGS]: unknown --format=`{s}` (expected `app` or `esm`)\n", .{val});
                return 1;
            }
        } else if (std.mem.startsWith(u8, a, "-")) {
            try stdout.print("error[E_CLI_ARGS]: unknown flag `{s}` for `hull build`\n", .{a});
            return 1;
        } else if (file_path == null) {
            file_path = a;
        } else {
            try stdout.print("error[E_CLI_ARGS]: unexpected extra argument `{s}` for `hull build`\n", .{a});
            return 1;
        }
    }
    const path = file_path orelse {
        try stdout.writeAll("error[E_CLI_ARGS]: `hull build` requires a `.hull` entry file\n");
        return 1;
    };

    const t0 = sys.nowMonotonic(io);
    const read_tok = if (tracer) |tr| tr.begin("read_file", "io") else undefined;
    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSourceWithCaps(io, gpa, path, cap_cfg, &load_err) catch |err| {
        const meta = json_out.resolveLoadError(err, &load_err);
        try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ meta.code, meta.file orelse path, meta.line, meta.col, meta.message, meta.tip });
        return 1;
    };
    defer linked.deinit(gpa);
    const src = linked.source;
    if (tracer) |tr| try tr.end(gpa, read_tok);

    const parse_tok = if (tracer) |tr| tr.begin("parse", "fe") else undefined;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    if (tracer) |tr| {
        try tr.end(gpa, parse_tok);
        tr.tokens_lexed += unit.tokens.len;
        tr.parse_nodes += unit.parse.nodes.items.len;
    }

    const verify_tok = if (tracer) |tr| tr.begin("verify", "fe") else undefined;
    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var cfg = config_loader.loadNearestConfigWithError(io, gpa, path, &cfg_err) catch |err| {
        if (err == error.InvalidConfig) {
            try stdout.print("error[E_CONFIG] {s}:{d}:{d}: {s}\n", .{ cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull" });
            return 1;
        }
        return err;
    };
    defer cfg.deinit(gpa);
    var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, cfg.toVerifyOptions());
    defer vrep.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, verify_tok);

    if (unit.parse.diagnostics.items.len > 0 or vrep.diagnostics.items.len > 0) {
        for (unit.parse.diagnostics.items) |d| {
            const loc = linked.mapLine(path, d.line);
            try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ d.code, loc.file, loc.line, d.col, d.message, d.tip });
        }
        for (vrep.diagnostics.items) |d| {
            const loc = linked.mapLine(path, d.line);
            try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ d.code, loc.file, loc.line, d.col, d.message, d.tip });
            if (d.counterexample.len > 0) try stdout.print("  counterexample: {s}\n", .{d.counterexample});
        }
        return 1;
    }

    if (target != .wasm and target != .rust) if (gpu_only.targetDiag(src, &unit)) |d| {
        const loc = linked.mapLine(path, d.line);
        try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ d.code, loc.file, loc.line, d.col, d.message, d.tip });
        return 1;
    };

    if (target == .native) return cmd_targets.runExtraTarget(io, gpa, .native, path, out_dir, &linked, &unit, t0, stdout, tracer);
    if (target == .wasm) return cmd_targets.runExtraTarget(io, gpa, .wasm, path, out_dir, &linked, &unit, t0, stdout, tracer);
    if (target == .arm64) return cmd_targets.runExtraTarget(io, gpa, .arm64, path, out_dir, &linked, &unit, t0, stdout, tracer);
    if (target == .x64) return cmd_targets.runExtraTarget(io, gpa, .x64, path, out_dir, &linked, &unit, t0, stdout, tracer);
    if (target == .sim) return cmd_targets.runExtraTarget(io, gpa, .sim, path, out_dir, &linked, &unit, t0, stdout, tracer);
    if (target == .rust) return cmd_targets.runExtraTarget(io, gpa, .rust, path, out_dir, &linked, &unit, t0, stdout, tracer);

    if (target == .canvas or target == .canvas_media) {
        const is_media = target == .canvas_media;
        const emit_tok = if (tracer) |tr| tr.begin(if (is_media) "emit_canvas_media" else "emit_canvas", "be") else undefined;
        var gbundle = try emit_gpu.emitGpuSceneBundle(gpa, src, &unit);
        defer gbundle.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, emit_tok);

        try sys.ensureDir(io, out_dir);
        if (format == .app) try writeOutFile(io, gpa, out_dir, "index.html", gbundle.html);
        try writeOutFile(io, gpa, out_dir, if (is_media) "media.wgsl" else "canvas.wgsl", gbundle.wgsl);
        try writeOutFile(io, gpa, out_dir, if (is_media) "media.js" else "canvas.js", gbundle.js);
        if (gbundle.dts.len > 0) try writeOutFile(io, gpa, out_dir, if (is_media) "media.d.ts" else "canvas.d.ts", gbundle.dts);
        const elapsed_us = sys.elapsedUs(io, t0);
        try stdout.print(
            "built {s} -> {s}/ [{s}] (canvases={d}, html={d}B, wgsl={d}B, js={d}B, dts={d}B, table={s}, {s}={d}, {d} us)\n",
            .{ path, out_dir, if (is_media) "canvas-media" else "canvas", gbundle.canvas_count, gbundle.html.len, gbundle.wgsl.len, gbundle.js.len, gbundle.dts.len, gbundle.table_name, if (is_media) "capacity" else "cap", gbundle.ring_capacity, elapsed_us },
        );
        return 0;
    }

    const emit_tok = if (tracer) |tr| tr.begin("emit_web", "be") else undefined;
    var bundle = try emit_web.emitWebBundleOpts(gpa, src, &unit, .{ .format = format });
    defer bundle.deinit(gpa);
    var gbundle = try emit_gpu.emitGpuSceneBundle(gpa, src, &unit);
    defer gbundle.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, emit_tok);

    const patched_html: ?[]u8 = if (format == .app and gbundle.canvas_count > 0)
        try injectGpuScripts(gpa, bundle.html, gbundle.wgsl)
    else
        null;
    defer if (patched_html) |ph| gpa.free(ph);
    const final_html: []const u8 = patched_html orelse bundle.html;

    // Validate ALL route chunk budgets AND cold_bytes budget strictly IN MEMORY before
    // creating directories, writing any files, or deleting previous manifest chunks!
    var budget_failed = false;
    for (bundle.chunks) |chunk| {
        if (chunk.over_budget) {
            try stdout.print(
                "error[E_ROUTE_BUDGET] {s}: chunk `{s}` is {d}B, exceeding budget {d}B\n  tip: split route view or raise `budget:` in the route declaration\n",
                .{ path, chunk.name, chunk.content.len, chunk.budget_bytes },
            );
            budget_failed = true;
        }
    }
    const cold_limit = minOptU64(vrep.budget.cold_bytes, cfg.budget.cold_bytes);
    const measured_cold: u64 = bundle.css.len + bundle.js.len + (if (gbundle.canvas_count > 0) gbundle.js.len else 0);
    if (cold_limit) |lim| if (measured_cold > lim) {
        try stdout.print(
            "error[E_BUDGET_COLD_EXCEEDED] {s}: cold payload is {d}B (css={d}B + js={d}B), exceeding budget.cold_bytes {d}B\n  tip: reduce emitted CSS/JS or raise `cold_bytes` to at least {d}B\n",
            .{ path, measured_cold, bundle.css.len, bundle.js.len + (if (gbundle.canvas_count > 0) gbundle.js.len else 0), lim, measured_cold },
        );
        budget_failed = true;
    };
    if (budget_failed) return 1;

    var prev_chunks = try loadPrevManifestChunks(io, gpa, out_dir);
    defer {
        for (prev_chunks.items) |n| gpa.free(n);
        prev_chunks.deinit(gpa);
    }

    try sys.ensureDir(io, out_dir);
    if (format == .app) try writeOutFile(io, gpa, out_dir, "index.html", final_html);
    try writeOutFile(io, gpa, out_dir, "app.css", bundle.css);
    try writeOutFile(io, gpa, out_dir, "app.js", bundle.js);
    try writeOutFile(io, gpa, out_dir, "manifest.json", bundle.manifest_json);
    if (gbundle.canvas_count > 0) {
        try writeOutFile(io, gpa, out_dir, "canvas.wgsl", gbundle.wgsl);
        try writeOutFile(io, gpa, out_dir, "canvas.js", gbundle.js);
        if (gbundle.dts.len > 0) try writeOutFile(io, gpa, out_dir, "canvas.d.ts", gbundle.dts);
    }
    for (bundle.chunks) |chunk| try writeOutFile(io, gpa, out_dir, chunk.name, chunk.content);
    try cleanReplacedManifestChunks(io, out_dir, prev_chunks.items, bundle.chunks);

    const elapsed_us = sys.elapsedUs(io, t0);
    if (format == .app) {
        if (gbundle.canvas_count > 0) {
            try stdout.print(
                "built {s} -> {s}/ [app+canvas] (html={d}B, css={d}B [{d} atomic classes], js={d}B, canvas={d}c/{d}B wgsl/{d}B js, chunks={d}, slab={d}B, slab_sig={s}, {d} us)\n",
                .{ path, out_dir, final_html.len, bundle.css.len, bundle.atomic_class_count, bundle.js.len, gbundle.canvas_count, gbundle.wgsl.len, gbundle.js.len, bundle.chunks.len, vrep.total_hull_bytes, &bundle.slab_sig_hex, elapsed_us },
            );
        } else {
            try stdout.print(
                "built {s} -> {s}/ [app] (html={d}B, css={d}B [{d} atomic classes], js={d}B, chunks={d}, slab={d}B, slab_sig={s}, {d} us)\n",
                .{ path, out_dir, final_html.len, bundle.css.len, bundle.atomic_class_count, bundle.js.len, bundle.chunks.len, vrep.total_hull_bytes, &bundle.slab_sig_hex, elapsed_us },
            );
        }
    } else {
        try stdout.print(
            "built {s} -> {s}/ [esm] (css={d}B [{d} atomic classes], js={d}B, gpu={d}c, chunks={d}, slab={d}B, slab_sig={s}, {d} us)\n",
            .{ path, out_dir, bundle.css.len, bundle.atomic_class_count, bundle.js.len, gbundle.canvas_count, bundle.chunks.len, vrep.total_hull_bytes, &bundle.slab_sig_hex, elapsed_us },
        );
    }
    return 0;
}

fn injectGpuScripts(gpa: std.mem.Allocator, html: []const u8, wgsl: []const u8) ![]u8 {
    const snippet = try std.fmt.allocPrint(
        gpa,
        "<script id=\"__hull_wgsl\" type=\"text/plain\">\n{s}</script><script type=\"module\" src=\"./canvas.js\"></script>",
        .{wgsl},
    );
    defer gpa.free(snippet);
    if (std.mem.lastIndexOf(u8, html, "</body>")) |pos| {
        return std.mem.concat(gpa, u8, &.{ html[0..pos], snippet, html[pos..] });
    }
    return std.mem.concat(gpa, u8, &.{ html, snippet });
}

test ".config.hull strict_lint toggles Pass 17 E_EMPTY_BLOCK and E_FIXED_MOBILE_WIDTH across check, audit, and build" {
    const cmd_fmt_check = @import("cmd_fmt_check.zig");
    const cmd_audit = @import("cmd_audit.zig");
    const fmt_mod = @import("hull_fmt");
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-strict-lint" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const raw_src = "action stub() {}\n\nstyle Wide {\n  w: 480px\n}\n";
    const canon_src = try fmt_mod.formatSource(gpa, raw_src);
    defer gpa.free(canon_src);
    const fpath = dir ++ "/linted.hull";
    try sys.writeFile(io, fpath, canon_src);

    var aw_chk1: Io.Writer.Allocating = .init(gpa);
    defer aw_chk1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_chk1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_chk1.written(), "\"code\":\"E_EMPTY_BLOCK\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_chk1.written(), "\"code\":\"E_FIXED_MOBILE_WIDTH\"") != null);

    var aw_aud1: Io.Writer.Allocating = .init(gpa);
    defer aw_aud1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", fpath }, &aw_aud1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_aud1.written(), "E_EMPTY_BLOCK") != null);

    var aw_bld1: Io.Writer.Allocating = .init(gpa);
    defer aw_bld1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runBuild(io, gpa, &.{ fpath, "--out=" ++ dir ++ "/dist1" }, &aw_bld1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bld1.written(), "E_EMPTY_BLOCK") != null);

    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  strict_lint: false\n}\n");
    var aw_chk2: Io.Writer.Allocating = .init(gpa);
    defer aw_chk2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_chk2.writer, null));
    var aw_aud2: Io.Writer.Allocating = .init(gpa);
    defer aw_aud2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--json", fpath }, &aw_aud2.writer, null));
    var aw_bld2: Io.Writer.Allocating = .init(gpa);
    defer aw_bld2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try runBuild(io, gpa, &.{ fpath, "--out=" ++ dir ++ "/dist2" }, &aw_bld2.writer, null));
}

test "Finding #40: manifest-owned chunk cleanup, atomic budget preflight, and strict CLI flags" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-build-hardening" };
    const out_dir = dir ++ "/dist";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, out_dir);

    const src =
        \\hull AppState[64] { active: u8 }
        \\view HomeView(s: AppState) {
        \\  @dom Stack(role: Main, label: "Home") { Heading(label: "Home") }
        \\}
        \\route "/" { view: HomeView, chunk: "home", budget: 8KB }
        \\
    ;
    const fpath = dir ++ "/app.hull";
    try sys.writeFile(io, fpath, src);

    // Pre-populate a prior manifest-owned stale chunk AND an unrelated user `route-notes.js`.
    try sys.writeFile(io, out_dir ++ "/manifest.json", "{\"routes\":[{\"chunk\":\"route-stale.deadbeef.js\"}]}\n");
    try sys.writeFile(io, out_dir ++ "/route-stale.deadbeef.js", "// stale manifest chunk\n");
    try sys.writeFile(io, out_dir ++ "/route-notes.js", "// user file MUST NOT be deleted\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try runBuild(io, gpa, &.{ fpath, "--out=" ++ out_dir }, &aw.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/route-stale.deadbeef.js"));
    const user_notes = try sys.readFileAlloc(io, gpa, out_dir ++ "/route-notes.js");
    defer gpa.free(user_notes);
    try std.testing.expectEqualStrings("// user file MUST NOT be deleted\n", user_notes);

    // Budget failure (route chunk OR cold_bytes) MUST NOT write/overwrite files or delete existing chunks.
    const over_dir = dir ++ "/over_dist";
    try sys.ensureDir(io, over_dir);
    try sys.writeFile(io, over_dir ++ "/index.html", "<!-- keep existing -->");
    const over_src =
        \\budget { cold_bytes: 32B }
        \\hull S[64] { active: u8 }
        \\view V(s: S) { @dom Stack(role: Main, label: "Over") { Heading(label: "Over") } }
        \\route "/" { view: V, chunk: "tiny", budget: 16B }
        \\
    ;
    try sys.writeFile(io, dir ++ "/over.hull", over_src);
    var aw_over: Io.Writer.Allocating = .init(gpa);
    defer aw_over.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runBuild(io, gpa, &.{ dir ++ "/over.hull", "--out=" ++ over_dir }, &aw_over.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_over.written(), "E_ROUTE_BUDGET") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_over.written(), "E_BUDGET_COLD_EXCEEDED") != null);
    const kept_html = try sys.readFileAlloc(io, gpa, over_dir ++ "/index.html");
    defer gpa.free(kept_html);
    try std.testing.expectEqualStrings("<!-- keep existing -->", kept_html);

    // Reject unknown flags (`--json`) and empty `--out=` with E_CLI_ARGS.
    var aw_bad1: Io.Writer.Allocating = .init(gpa);
    defer aw_bad1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runBuild(io, gpa, &.{ fpath, "--json" }, &aw_bad1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad1.written(), "E_CLI_ARGS") != null);

    var aw_bad2: Io.Writer.Allocating = .init(gpa);
    defer aw_bad2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runBuild(io, gpa, &.{ fpath, "--out=" }, &aw_bad2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad2.written(), "E_CLI_ARGS") != null);
}

fn loadChunksOnce(gpa: std.mem.Allocator, out_dir: []const u8) !void {
    var chunks = try loadPrevManifestChunks(std.testing.io, gpa, out_dir);
    for (chunks.items) |n| gpa.free(n);
    chunks.deinit(gpa);
}

test "loadPrevManifestChunks frees chunk names on each allocation failure" {
    const io = std.testing.io;
    const dir = ".hull/test-alloc-manifest";
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/manifest.json", "{\"routes\":[{\"chunk\":\"route-a.js\"},{\"chunk\":\"route-b.js\"}]}");
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        loadChunksOnce(failing.allocator(), dir) catch {};
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}
