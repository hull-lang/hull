//! CLI integration tests for Track 9A (`@tune`, `.config.hull` `tune` + `capacities`,
//! `hull build --target=wasm`, and `hull run --tune` bit-exactness oracle).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");
const cmd_build = @import("cmd_build.zig");
const cmd_run = @import("cmd_run.zig");
const cmd_run_tune = @import("cmd_run_tune.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

test ".config.hull capacities override runs BEFORE @tune space resolution in hull build --target=wasm" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-tune-cap-override" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    try sys.writeFile(io, dir ++ "/.config.hull",
        \\config {
        \\  capacities { Particles: 512 }
        \\  tune { enabled: true, budget_ms: 800 }
        \\}
        \\
    );
    try sys.writeFile(io, dir ++ "/sim.hull",
        \\hull Particles[16384] {
        \\  x: [16384]f32
        \\  vx: [16384]f32
        \\}
        \\
        \\@tune
        \\pub action integrate(n: u32, dt: f32) {
        \\  for i in 0..n {
        \\    Particles.x[i] += Particles.vx[i] * dt
        \\  }
        \\}
        \\
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_build.runBuild(io, gpa, &.{ dir ++ "/sim.hull", "--target=wasm", "--out=" ++ dir ++ "/dist" }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    const prog_js = try sys.readFileAlloc(io, gpa, dir ++ "/dist/program.js");
    defer gpa.free(prog_js);
    // Clamped strictly to `< 512` (so `[256, 0]`, NOT `[256, 512, 1024, 2048, 4096, 0]`).
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "tiles: Object.freeze([256, 0])") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "capacity: 512") != null);
}

test "hull run --tune sweeps configs, verifies Blake3+FNV-1a bit-exactness, and emits valid JSON + human table" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-run-tune" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull Bodies[1024] {
        \\  x: [1024]f32
        \\  vx: [1024]f32
        \\  ax: [1024]f32
        \\}
        \\
        \\pub action init() {
        \\  let mut i: u32 = 0
        \\  while i < 1024 {
        \\    Bodies.x[i] = f32(i) * 0.25
        \\    Bodies.vx[i] = 1.0
        \\    Bodies.ax[i] = 0.05
        \\    i += 1
        \\  }
        \\}
        \\
        \\@tune(tile: [128, 256, 0], unroll: [1, 2, 4])
        \\pub action step(steps: u32, n: u32, dt: f32) {
        \\  for s in 0..steps {
        \\    for i in 0..n {
        \\      Bodies.vx[i] += Bodies.ax[i] * dt
        \\      Bodies.x[i] += Bodies.vx[i] * dt
        \\    }
        \\  }
        \\}
        \\
    ;
    const fpath = dir ++ "/bodies.hull";
    try sys.writeFile(io, fpath, src);

    // JSON output
    var aw_json: Io.Writer.Allocating = .init(gpa);
    defer aw_json.deinit();
    const rc_json = try cmd_run.runWasm(io, gpa, &.{
        fpath, "--call=init", "--call=step(4,515,0.016)", "--tune", "--bench=1", "--json",
    }, &aw_json.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_json);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_json.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("ok").?.bool);
    const fns = parsed.value.object.get("tuned_functions").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), fns.len);
    const entry = fns[0].object;
    try std.testing.expectEqualStrings("step", entry.get("fn").?.string);
    try std.testing.expect(entry.get("exercised").?.bool);
    try std.testing.expect(entry.get("bit_exact_verified").?.bool);
    try std.testing.expect(entry.get("configs_tested").?.integer >= 1);
    try std.testing.expectEqual(@as(i64, 9), entry.get("configs_total").?.integer);
    try std.testing.expect(entry.get("full_coverage") != null);
    const best = entry.get("best").?.object;
    try std.testing.expect(best.get("tile") != null);
    try std.testing.expect(best.get("unroll") != null);

    // Human output
    var aw_human: Io.Writer.Allocating = .init(gpa);
    defer aw_human.deinit();
    const rc_human = try cmd_run.runWasm(io, gpa, &.{
        fpath, "--call=init", "--call=step(4,515,0.016)", "--tune", "--bench=1",
    }, &aw_human.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_human);
    try std.testing.expect(std.mem.indexOf(u8, aw_human.written(), "bit_exact=PASS") != null);
}

test "hull CLI negative oracles: E_TUNE_SYNTAX, E_TUNE_INELIGIBLE, and E_TUNE_NONDETERMINISTIC fail closed" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-tune-neg" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // 1. E_TUNE_SYNTAX caught by `hull check --json`
    const bad_syn = dir ++ "/bad_syn.hull";
    try sys.writeFile(io, bad_syn, "@tune(unroll: [3])\npub action bad() {\n  let x = 1\n}\n");
    var aw_syn: Io.Writer.Allocating = .init(gpa);
    defer aw_syn.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", bad_syn }, &aw_syn.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_syn.written(), "\"code\":\"E_TUNE_SYNTAX\"") != null);

    // 2. E_TUNE_INELIGIBLE caught by `hull build --target=wasm` AND `hull run --json`
    const bad_inelig = dir ++ "/bad_inelig.hull";
    try sys.writeFile(io, bad_inelig, "hull G[64] {\n  v: [64]f32\n}\n@tune\npub action bad(n: u32) {\n  for i in 1..n {\n    G.v[i] = G.v[i - 1] + 1.0\n  }\n}\n");
    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ bad_inelig, "--target=wasm", "--out=" ++ dir ++ "/dist" }, &aw_bld.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bld.written(), "E_TUNE_INELIGIBLE") != null);

    var aw_run: Io.Writer.Allocating = .init(gpa);
    defer aw_run.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ bad_inelig, "--call=bad(16)", "--json" }, &aw_run.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_run.written(), "\"code\":\"E_TUNE_INELIGIBLE\"") != null);

    // 3. E_TUNE_NONDETERMINISTIC: construct a deliberately buggy Wasm module whose output diverges when tile != 0
    const enc = emit_wasm.wasm_enc;
    const ext = emit_wasm.wasm_enc_ext;
    var mb = enc.ModuleBuilder.init(gpa);
    defer mb.deinit();
    try mb.addMemory(1, null);
    try mb.addExport("memory", .memory, 0);
    const g_tile = try mb.addGlobalI32(true, 0);
    const g_unroll = try mb.addGlobalI32(true, 1);

    const t_void = try mb.addType(.{ .params = &.{}, .results = &.{} });
    const t_set = try mb.addType(.{ .params = &.{.i32}, .results = &.{} });

    // `buggy`: stores global $g_tile into memory[0] -> diverges whenever tile != 0!
    var fb_bug = enc.FuncBuilder.init(gpa);
    defer fb_bug.deinit();
    try fb_bug.i32Const(0);
    try ext.globalGet(&fb_bug, g_tile);
    try fb_bug.i32Store(2, 0);
    const f_bug = try mb.addFunction(t_void, try fb_bug.finishBody(&.{}));
    try mb.addExport("buggy", .func, f_bug);

    var fb_st = enc.FuncBuilder.init(gpa);
    defer fb_st.deinit();
    try fb_st.localGet(0);
    try ext.globalSet(&fb_st, g_tile);
    try mb.addExport("__hull_set_tune_tile_buggy", .func, try mb.addFunction(t_set, try fb_st.finishBody(&.{})));

    var fb_su = enc.FuncBuilder.init(gpa);
    defer fb_su.deinit();
    try fb_su.localGet(0);
    try ext.globalSet(&fb_su, g_unroll);
    try mb.addExport("__hull_set_tune_unroll_buggy", .func, try mb.addFunction(t_set, try fb_su.finishBody(&.{})));

    const wasm_bytes = try mb.finish();
    defer gpa.free(wasm_bytes);
    var mod = try vm.Module.parse(gpa, wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    var sp: emit_wasm.ResolvedTuneSpace = .{
        .fn_name = try gpa.dupe(u8, "buggy"),
        .tiles = .{ 0, 256, 0, 0, 0, 0, 0, 0 },
        .tiles_len = 2,
        .unrolls = .{ 1, 0, 0 },
        .unrolls_len = 1,
        .default_tile = 0,
        .default_unroll = 1,
        .tile_global_idx = 0,
        .unroll_global_idx = 1,
    };
    defer sp.deinit(gpa);

    const calls = [_]cmd_run_tune.ResolvedCall{.{ .name = "buggy", .repeat = 1, .args = &.{} }};
    var aw_nd: Io.Writer.Allocating = .init(gpa);
    defer aw_nd.deinit();
    const rc_nd = try cmd_run_tune.runTune(io, gpa, "buggy.hull", &inst, null, 0, &calls, 1, 1, &.{sp}, 400, true, &aw_nd.writer);
    try std.testing.expectEqual(@as(u8, 1), rc_nd);
    try std.testing.expect(std.mem.indexOf(u8, aw_nd.written(), "\"code\":\"E_TUNE_NONDETERMINISTIC\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_nd.written(), "\"bit_exact_verified\":false") != null);

    // 4. Incompatible flags with `--tune` fail closed with E_CLI_ARGS
    const ok_file = dir ++ "/ok.hull";
    try sys.writeFile(io, ok_file, "hull A[64] {\n  x: [64]f32\n}\n@tune\npub action step(n: u32) {\n  for i in 0..n {\n    A.x[i] += 1.0\n  }\n}\n");
    var aw_flag: Io.Writer.Allocating = .init(gpa);
    defer aw_flag.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ ok_file, "--call=step(16)", "--tune", "--hash", "--json" }, &aw_flag.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_flag.written(), "\"code\":\"E_CLI_ARGS\"") != null);

    // 5. `.config.hull` `tune { enabled: false }` disables tune emission in build and blocks `hull run --tune`
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  tune { enabled: false }\n}\n");
    var aw_dis_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_dis_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ ok_file, "--target=wasm", "--out=" ++ dir ++ "/dist_off" }, &aw_dis_bld.writer, null));
    const off_js = try sys.readFileAlloc(io, gpa, dir ++ "/dist_off/program.js");
    defer gpa.free(off_js);
    try std.testing.expect(std.mem.indexOf(u8, off_js, "export const HULL_TUNE_SPACES = Object.freeze({});") != null);

    var aw_dis_run: Io.Writer.Allocating = .init(gpa);
    defer aw_dis_run.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ ok_file, "--call=step(16)", "--tune", "--json" }, &aw_dis_run.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_dis_run.written(), "\"code\":\"E_TUNE_DISABLED\"") != null);
}

test "hull run --tune marks unreached @tune functions exercised=false, follows transitive callees, and fails if none exercised" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-tune-reach" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const fpath = dir ++ "/multi.hull";
    try sys.writeFile(io, fpath,
        \\hull A[128] {
        \\  x: [128]f32
        \\  y: [128]f32
        \\}
        \\@tune(tile: [64, 0], unroll: [1, 2])
        \\fn helper_x(n: u32) {
        \\  for i in 0..n { A.x[i] += 1.0 }
        \\}
        \\pub action driver(n: u32) {
        \\  helper_x(n)
        \\}
        \\pub action gated(n: u32) {
        \\  if n > 100 { helper_x(n) }
        \\}
        \\@tune(tile: [64, 0], unroll: [1, 2])
        \\pub action uncalled_y(n: u32) {
        \\  for i in 0..n { A.y[i] += 2.0 }
        \\}
        \\pub action noop() {
        \\  A.x[0] = A.x[0]
        \\}
        \\
    );

    // 1. Calling `driver` transitively exercises `helper_x`, while `uncalled_y` is marked exercised=false / bit_exact_verified=false!
    var aw1: Io.Writer.Allocating = .init(gpa);
    defer aw1.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=driver(64)", "--tune", "--bench=1", "--json" }, &aw1.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw1.written(), .{});
    defer parsed.deinit();
    const fns = parsed.value.object.get("tuned_functions").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), fns.len);
    try std.testing.expectEqualStrings("helper_x", fns[0].object.get("fn").?.string);
    try std.testing.expect(fns[0].object.get("exercised").?.bool);
    try std.testing.expect(fns[0].object.get("bit_exact_verified").?.bool);
    try std.testing.expectEqual(@as(i64, 4), fns[0].object.get("configs_tested").?.integer);
    try std.testing.expectEqualStrings("uncalled_y", fns[1].object.get("fn").?.string);
    try std.testing.expect(!fns[1].object.get("exercised").?.bool);
    try std.testing.expect(!fns[1].object.get("bit_exact_verified").?.bool);
    try std.testing.expectEqual(@as(i64, 0), fns[1].object.get("configs_tested").?.integer);

    // 2. Calling `noop` OR a runtime-gated branch that skips `helper_x` (`gated(64)`) -> fails closed with E_TUNE_UNEXERCISED!
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=noop", "--tune", "--json" }, &aw2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"code\":\"E_TUNE_UNEXERCISED\"") != null);

    var aw3: Io.Writer.Allocating = .init(gpa);
    defer aw3.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=gated(64)", "--tune", "--json" }, &aw3.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw3.written(), "\"code\":\"E_TUNE_UNEXERCISED\"") != null);

    // 3. When the runtime branch IS taken (`gated(120)`), `helper_x` IS dynamically exercised and verified!
    var aw4: Io.Writer.Allocating = .init(gpa);
    defer aw4.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=gated(120)", "--tune", "--bench=1", "--json" }, &aw4.writer, null));
    var parsed4 = try std.json.parseFromSlice(std.json.Value, gpa, aw4.written(), .{});
    defer parsed4.deinit();
    const fns4 = parsed4.value.object.get("tuned_functions").?.array.items;
    try std.testing.expect(fns4[0].object.get("exercised").?.bool);
    try std.testing.expect(fns4[0].object.get("bit_exact_verified").?.bool);
    try std.testing.expect(!fns4[1].object.get("exercised").?.bool);
    try std.testing.expect(!fns4[1].object.get("bit_exact_verified").?.bool);
}

test "GPU @tune build + hull check --wgsl --json emits validated tune_spaces and respects .config.hull" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-gpu-tune-cli" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull Params[1] { dt: f32 }
        \\hull Bodies[128] {
        \\  alive: [128]u32
        \\  x: [128]f32
        \\  vx: [128]f32
        \\}
        \\@tune(workgroup: [32, 64, 128], items: [1, 2, 4], vec: [1, 4])
        \\@compute(64)
        \\fn step(i: u32, b: mut Bodies, p: Params) {
        \\  if b.alive[i] == 0 { return }
        \\  b.x[i] += b.vx[i] * p.dt
        \\}
        \\
    ;
    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath, src);

    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ dir ++ "/dist" }, &aw_bld.writer, null));

    // Check emitted compute.wgsl through `hull check --wgsl --json`: 0 errors, 0 warnings, exact tune_spaces
    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", dir ++ "/dist/compute.wgsl" }, &aw_chk.writer, null));

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_chk.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 0), parsed.value.object.get("diagnostics").?.array.items.len);
    const spaces = parsed.value.object.get("tune_spaces").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), spaces.len);
    const sp = spaces[0].object;
    try std.testing.expectEqualStrings("step", sp.get("entryPoint").?.string);
    try std.testing.expectEqualStrings("step_items", sp.get("itemsEntryPoint").?.string);
    try std.testing.expectEqualStrings("step_vec4", sp.get("vec4EntryPoint").?.string);
    try std.testing.expectEqual(@as(i64, 64), sp.get("defaultWorkgroup").?.integer);
    try std.testing.expectEqual(@as(i64, 1), sp.get("defaultItems").?.integer);
    try std.testing.expectEqual(@as(i64, 1), sp.get("defaultVec").?.integer);
    try std.testing.expect(sp.get("bitExact").?.bool);

    // `.config.hull` `tune { enabled: false }` disables GPU tune on BOTH `--target=wasm` AND `--target=rust`
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  tune { enabled: false }\n}\n");
    var aw_off: Io.Writer.Allocating = .init(gpa);
    defer aw_off.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ dir ++ "/dist_off" }, &aw_off.writer, null));
    var aw_off_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_off_chk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", dir ++ "/dist_off/compute.wgsl" }, &aw_off_chk.writer, null));
    var parsed_off = try std.json.parseFromSlice(std.json.Value, gpa, aw_off_chk.written(), .{});
    defer parsed_off.deinit();
    try std.testing.expectEqual(@as(usize, 0), parsed_off.value.object.get("tune_spaces").?.array.items.len);

    var aw_rust_off: Io.Writer.Allocating = .init(gpa);
    defer aw_rust_off.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=rust", "--out=" ++ dir ++ "/dist_rust_off" }, &aw_rust_off.writer, null));
    const rust_cw = try sys.readFileAlloc(io, gpa, dir ++ "/dist_rust_off/compute.wgsl");
    defer gpa.free(rust_cw);
    try std.testing.expect(std.mem.indexOf(u8, rust_cw, "@hull-tune-meta") == null);
    try std.testing.expect(std.mem.indexOf(u8, rust_cw, "step_vec4") == null);

    // Negative oracle: `.config.hull` capacities { Bodies: 2 } + explicit vec:[4] fails closed with E_TUNE_INELIGIBLE on BOTH wasm and rust targets
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  capacities { Bodies: 2 }\n  tune { enabled: true }\n}\n");
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ dir ++ "/dist_bad" }, &aw_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_TUNE_INELIGIBLE") != null);

    var aw_rust_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_rust_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=rust", "--out=" ++ dir ++ "/dist_rust_bad" }, &aw_rust_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_rust_bad.written(), "E_TUNE_INELIGIBLE") != null);
}
