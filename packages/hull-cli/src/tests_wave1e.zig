//! Wave 1E End-to-End CLI Tests (`tests_wave1e.zig`):
//! - Offline `hull check --wgsl` (file & directory, clean + derivative_uniformity/duplicate_binding)
//! - `hull-prover` wiring in `hull check` & `hull audit` (catches E_PROVER_OOB / E_PROVER_DIV_ZERO, 0 false positives on golden examples)
//! - `hull build --target=wasm` emitting `structs.wgsl` matching table layout
//! - Imported module diagnostic file:line attribution & strict `.config.hull` E_CONFIG reporting
//! - Wave 1C `hull vqa` flags: NaN/Inf rejection, sudden_pop failure, --sheet-max-width, --min-region-variance, --max-seam-step, --max-tiling

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const vqa = @import("hull_vqa");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_audit = @import("cmd_audit.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_vqa = @import("cmd_vqa.zig");

fn writePng(io: Io, gpa: std.mem.Allocator, path: []const u8, frame: vqa.FrameView) !void {
    const bytes = try vqa.encodeRgba8(gpa, frame);
    defer gpa.free(bytes);
    try sys.writeFile(io, path, bytes);
}

test "Wave 1E: slab check --wgsl validates single file & directory with structured E_WGSL_* diagnostics" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-w1e-wgsl" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/shaders");

    const good_wgsl =
        \\struct Params { @align(16) scale: vec4<f32>, };
        \\@group(0) @binding(0) var<uniform> params: Params;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let x = params.scale.x; _ = x; }
        \\
    ;
    const bad_wgsl =
        \\@group(0) @binding(0) var<storage, read> a: array<f32>;
        \\@group(0) @binding(0) var<storage, read> b: array<f32>;
        \\@fragment
        \\fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  if (uv.x > 0.5) { let d = dpdx(uv.x); return vec4<f32>(d, 0.0, 0.0, 1.0); }
        \\  return vec4<f32>(0.0);
        \\}
        \\
    ;
    const good_path = dir ++ "/shaders/good.wgsl";
    const bad_path = dir ++ "/shaders/bad.wgsl";
    try sys.writeFile(io, good_path, good_wgsl);
    try sys.writeFile(io, bad_path, bad_wgsl);

    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", good_path }, &aw_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "ok ") != null);

    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", bad_path }, &aw_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_WGSL_DUPLICATE_BINDING") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_WGSL_DERIVATIVE_UNIFORMITY") != null);

    var aw_dir: Io.Writer.Allocating = .init(gpa);
    defer aw_dir.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", "--json", dir ++ "/shaders" }, &aw_dir.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_dir.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.value.array.items.len);
    // Verify frag_costs and entry_point_bindings serialized in --wgsl --json output
    var saw_frag_cost = false;
    var saw_ep_binding = false;
    for (parsed.value.array.items) |item| {
        const fc = item.object.get("frag_costs").?.array.items;
        if (fc.len > 0) {
            saw_frag_cost = true;
            try std.testing.expectEqualStrings("fs_main", fc[0].object.get("name").?.string);
        }
        const epb = item.object.get("entry_point_bindings").?.array.items;
        if (epb.len > 0) {
            saw_ep_binding = true;
            try std.testing.expectEqualStrings("main", epb[0].object.get("entry_point").?.string);
            try std.testing.expectEqualStrings("params", epb[0].object.get("name").?.string);
            try std.testing.expectEqual(@as(i64, 0), epb[0].object.get("group").?.integer);
            try std.testing.expectEqual(@as(i64, 0), epb[0].object.get("binding").?.integer);
            try std.testing.expectEqualStrings("uniform", epb[0].object.get("kind").?.string);
        }
    }
    try std.testing.expect(saw_frag_cost);
    try std.testing.expect(saw_ep_binding);
}

test "Wave 1E: hull-prover wired in slab check & audit (catches OOB/div-zero, 0 false positives on golden examples)" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-w1e-prover" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const unsafe_src =
        \\hull Buf[16, ring] {
        \\  vals: [16]u32
        \\}
        \\
        \\action bad_write(b: mut Buf, idx: u32, d: u32)
        \\  effects pure
        \\{
        \\  b.vals[idx] = 100 / d
        \\}
        \\
    ;
    const fpath = dir ++ "/unsafe.hull";
    try sys.writeFile(io, fpath, unsafe_src);

    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_chk.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_chk.written(), "E_PROVER_OOB") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_chk.written(), "E_PROVER_DIV_ZERO") != null);

    // Zero false positives across all standalone golden examples
    for ([_][]const u8{
        "tests/fixtures/counter.hull",
        "tests/fixtures/task_board.hull",
        "tests/fixtures/styled_controls.hull",
        "tests/fixtures/telemetry_ring.hull",
        "tests/fixtures/gpu_compute_flow.hull",
    }) |ex| {
        var aw_ex: Io.Writer.Allocating = .init(gpa);
        defer aw_ex.deinit();
        const rc = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", ex }, &aw_ex.writer, null);
        if (rc != 0) std.debug.print("unexpected prover/check fail on {s}: {s}\n", .{ ex, aw_ex.written() });
        try std.testing.expectEqual(@as(u8, 0), rc);
    }
}

test "Wave 1E: slab build --target=wasm emits structs.wgsl matching slab tables" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-w1e-wasm-wgsl" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull Particles[64, ring] {
        \\  pos: [64]Vec3
        \\  mass: [64]f32
        \\}
        \\action step(p: mut Particles, dt: f32) effects pure {
        \\  let x = dt
        \\  p.mass[0] = x
        \\}
        \\
    ;
    try sys.writeFile(io, dir ++ "/sim.hull", src);
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ dir ++ "/sim.hull", "--target=wasm", "--out=" ++ dir ++ "/out" }, &aw.writer, null));
    const structs = try sys.readFileAlloc(io, gpa, dir ++ "/out/structs.wgsl");
    defer gpa.free(structs);
    try std.testing.expect(std.mem.indexOf(u8, structs, "struct ParticlesSlab") != null);
    try std.testing.expect(std.mem.indexOf(u8, structs, "vec3<f32>") != null);
}

test "Wave 1E: imported module diagnostic reports lib.hull:8 instead of main.hull:9 & strict .config.hull emits E_CONFIG" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-w1e-diag-map" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/.config.hull", "config {}\n");
    try sys.writeFile(io, dir ++ "/lib.hull", "//1\n//2\n//3\n//4\n//5\n//6\n//7\ntheme Bad { bg: #ffffff, fg: #a1a1aa }\n");
    try sys.writeFile(io, dir ++ "/main.hull", "use ./lib\nhull Ok { x: i32 }\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{dir ++ "/main.hull"}, &aw.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "lib.hull:8:") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "main.hull:9:") == null);

    // Invalid .config.hull reports E_CONFIG cleanly
    try sys.writeFile(io, dir ++ "/.config.hull", "config { budget { cold_bytes: 1b } }\n");
    var aw_cfg: Io.Writer.Allocating = .init(gpa);
    defer aw_cfg.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", dir ++ "/main.hull" }, &aw_cfg.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_cfg.written(), "E_CONFIG") != null);
}

test "Wave 1E: slab vqa rejects NaN/Inf/OOB floats, fails on sudden_pop, and runs compact sheet + region/seam/tiling oracles" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-w1e-vqa" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 160;
    const h: u32 = 120;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);

    // Build a textured frame with a flat bottom strip AND a hard horizontal seam at y=60
    const v = vqa.MutFrameView.init(w, h, buf);
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            if (y >= 90) {
                v.setPixel(x, y, .{ 80, 90, 100, 255 }); // flat strip
            } else if (y >= 60) {
                const c: u8 = @intCast(180 + ((x * 7 + y * 13) % 40));
                v.setPixel(x, y, .{ c, c, c, 255 });
            } else {
                const c: u8 = @intCast(20 + ((x * 11 + y * 5) % 35));
                v.setPixel(x, y, .{ c, c, c, 255 });
            }
        }
    }
    const f_seam = dir ++ "/seam.png";
    try writePng(io, gpa, f_seam, v.asConst());

    // 1. Reject NaN, Inf, and out-of-range thresholds cleanly with E_CLI_ARGS
    for ([_][]const u8{ "--min-ssim=NaN", "--min-ssim=inf", "--min-ssim=1.5", "--max-flicker=-1", "--max-tiling=0.0", "--max-seam-step=0", "--sheet-max-width=4" }) |bad_flag| {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", bad_flag, f_seam }, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "E_CLI_ARGS") != null);
    }

    // 2. --min-region-variance catches flat bottom strip; --max-seam-step catches horizontal jump at y=60
    var aw_rv: Io.Writer.Allocating = .init(gpa);
    defer aw_rv.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--min-region-variance=0,90,160,30:5.0", "--max-seam-step=4.0", f_seam }, &aw_rv.writer, null));
    var prv = try std.json.parseFromSlice(std.json.Value, gpa, aw_rv.written(), .{});
    defer prv.deinit();
    try std.testing.expect(!prv.value.object.get("ok").?.bool);
    try std.testing.expect(!prv.value.object.get("region_variance").?.array.items[0].object.get("passed").?.bool);
    try std.testing.expect(!prv.value.object.get("seam_step").?.array.items[0].object.get("passed").?.bool);

    // 3. --max-tiling catches periodic repeating 32px wallpaper texture
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            const tx = x % 32;
            const ty = y % 32;
            const val: u8 = if ((tx < 16) != (ty < 16)) 210 else 45;
            v.setPixel(x, y, .{ val, val, val, 255 });
        }
    }
    const f_tile = dir ++ "/tile.png";
    try writePng(io, gpa, f_tile, v.asConst());
    var aw_tl: Io.Writer.Allocating = .init(gpa);
    defer aw_tl.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--max-tiling=0.6", f_tile }, &aw_tl.writer, null));
    var ptl = try std.json.parseFromSlice(std.json.Value, gpa, aw_tl.written(), .{});
    defer ptl.deinit();
    try std.testing.expect(!ptl.value.object.get("tiling").?.array.items[0].object.get("passed").?.bool);

    // 4. has_sudden_pop fails verdict even without --max-flicker + --sheet-max-width produces compact sheet <= 1.5 MB
    const p0 = dir ++ "/pop0.png";
    const p1 = dir ++ "/pop1.png";
    const p2 = dir ++ "/pop2.png";
    for (0..h) |y_u| for (0..w) |x_u| {
        const c: u8 = @intCast(30 + (x_u + y_u) % 100);
        v.setPixel(@intCast(x_u), @intCast(y_u), .{ c, c, c, 255 });
    };
    try writePng(io, gpa, p0, v.asConst());
    try writePng(io, gpa, p1, v.asConst());
    v.fillRect(.{ .x = 16, .y = 16, .w = 96, .h = 80 }, .{ 240, 240, 240, 255 });
    try writePng(io, gpa, p2, v.asConst());

    const sheet_out = dir ++ "/compact_sheet.png";
    var aw_pop: Io.Writer.Allocating = .init(gpa);
    defer aw_pop.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--min-ssim=0.0", "--sheet-max-width=256", "--contact-sheet=" ++ sheet_out, p0, p1, p2 }, &aw_pop.writer, null));
    var ppop = try std.json.parseFromSlice(std.json.Value, gpa, aw_pop.written(), .{});
    defer ppop.deinit();
    try std.testing.expect(!ppop.value.object.get("ok").?.bool);
    const flk0 = ppop.value.object.get("flicker").?.array.items[0].object;
    try std.testing.expect(flk0.get("has_sudden_pop").?.bool and flk0.get("flicker_failed").?.bool);
    const cs = ppop.value.object.get("contact_sheet").?.object;
    try std.testing.expect(cs.get("width").?.integer <= 256);
    try std.testing.expect(cs.get("bytes").?.integer <= vqa.DEFAULT_MAX_SHEET_BYTES);
}

test "Razor Cut + Tier-1 Host Interop: --target=wasm emits program.d.ts, --target=canvas --format=esm emits canvas.d.ts, worker/sync/gpu rejected" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-tier1-interop" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const wasm_slab = dir ++ "/sim.hull";
    try sys.writeFile(io, wasm_slab,
        \\hull Bodies[16] {
        \\  pos: [16]Vec3
        \\  hp: [16]i32
        \\}
        \\pub action tick(b: mut Bodies, dt: f32) effects pure {
        \\  for i in 0..b.len {
        \\    b.pos[i].x += dt
        \\  }
        \\}
        \\
    );

    const wasm_out = dir ++ "/out_wasm";
    var aw_w: Io.Writer.Allocating = .init(gpa);
    defer aw_w.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ wasm_slab, "--target=wasm", "--out=" ++ wasm_out }, &aw_w.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_w.written(), "program.d.ts=") != null);
    const prog_dts = try sys.readFileAlloc(io, gpa, wasm_out ++ "/program.d.ts");
    defer gpa.free(prog_dts);
    try std.testing.expect(std.mem.indexOf(u8, prog_dts, "export interface HullProgram {") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_dts, "readonly tick: (dt: number) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_dts, "readonly pos: Float32Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_dts, "readonly hp: Int32Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_dts, "dispose(): void;") != null);

    const gpu_slab = dir ++ "/chart.hull";
    try sys.writeFile(io, gpu_slab,
        \\theme Ui {
        \\  bg: #ffffff
        \\  border: #cbd5e1
        \\  primary: #2563eb
        \\  dark {
        \\    bg: #090d16
        \\    border: #1e293b
        \\    primary: #3b82f6
        \\  }
        \\}
        \\hull Series[32, ring] {
        \\  values: [32]f32
        \\}
        \\view Wave(s: Series) uses Ui {
        \\  @canvas Canvas(bg: Ui.bg, label: "Wave", role: Img) {
        \\    Path(data: s.values, reduce: minmax(16), stroke: Ui.primary)
        \\  }
        \\}
        \\
    );
    const gpu_out = dir ++ "/out_gpu";
    var aw_g: Io.Writer.Allocating = .init(gpa);
    defer aw_g.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ gpu_slab, "--target=canvas", "--format=esm", "--out=" ++ gpu_out }, &aw_g.writer, null));
    const gpu_dts = try sys.readFileAlloc(io, gpa, gpu_out ++ "/canvas.d.ts");
    defer gpa.free(gpu_dts);
    try std.testing.expect(std.mem.indexOf(u8, gpu_dts, "export function mountHullGpu(") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_dts, "export function createHullHost(") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_dts, "export interface HullGpuHandle {") != null);
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, gpu_out ++ "/index.html"));

    // Razor Cut: removed --target=worker, --target=sync, --target=gpu, and --target=gpu-media fail cleanly with E_CLI_ARGS
    for ([_][]const u8{ "--target=worker", "--target=sync", "--target=gpu", "--target=gpu-media" }) |bad_tgt| {
        var aw_bad: Io.Writer.Allocating = .init(gpa);
        defer aw_bad.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ wasm_slab, bad_tgt, "--out=" ++ dir ++ "/bad" }, &aw_bad.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_CLI_ARGS") != null);
    }
}
