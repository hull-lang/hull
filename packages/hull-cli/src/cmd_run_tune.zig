//! CLI oracle for `hull run --tune`:
//! Sweeps `(tile, unroll)` configurations per exercised CPU `@tune` function inside
//! `hull-wasm-vm`, resetting linear memory & globals before every trial, and FAILS CLOSED with
//! `E_TUNE_NONDETERMINISTIC` if ANY tuned configuration (including default) diverges by even
//! 1 bit (Blake3 + FNV-1a + return values) from an independent untuned reference compile.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");
const json_out = @import("json_out.zig");

const Blake3 = std.crypto.hash.Blake3;

pub const ResolvedCall = struct {
    name: []const u8,
    repeat: u32,
    args: []vm.Value,
};

const Candidate = struct { tile: u32, unroll: u8 };

const TuneFnReport = struct {
    fn_name: []const u8,
    exercised: bool,
    bit_exact_verified: bool,
    default_us: u64,
    best_us: u64,
    speedup: f64,
    best_tile: u32,
    best_unroll: u8,
    configs_tested: u32,
    configs_total: u32,
    full_coverage: bool,
};

const EvalResult = struct {
    median_us: u64,
    blake3: [32]u8,
    fnv1a: u64,
};

pub fn valuesBitEqual(a: ?vm.Value, b: ?vm.Value) bool {
    if (a == null and b == null) return true;
    const va = a orelse return false;
    const vb = b orelse return false;
    if (std.meta.activeTag(va) != std.meta.activeTag(vb)) return false;
    return switch (va) {
        .i32 => |x| x == vb.i32,
        .i64 => |x| x == vb.i64,
        .f32 => |x| @as(u32, @bitCast(x)) == @as(u32, @bitCast(vb.f32)),
        .f64 => |x| @as(u64, @bitCast(x)) == @as(u64, @bitCast(vb.f64)),
        .v128 => |x| std.mem.eql(u8, &x, &vb.v128),
    };
}

pub fn checkBitExact(
    base_b3: [32]u8,
    cand_b3: [32]u8,
    base_fnv: u64,
    cand_fnv: u64,
    base_rets: []const ?vm.Value,
    cand_rets: []const ?vm.Value,
) bool {
    if (!std.mem.eql(u8, &base_b3, &cand_b3) or base_fnv != cand_fnv) return false;
    if (base_rets.len != cand_rets.len) return false;
    for (base_rets, cand_rets) |br, cr| if (!valuesBitEqual(br, cr)) return false;
    return true;
}

fn execOnce(
    io: Io,
    inst: *vm.Instance,
    calls: []const ResolvedCall,
    repeat_seq: u32,
    rets_out: []?vm.Value,
) vm.VmError!u64 {
    const t0 = sys.nowMonotonic(io);
    for (0..repeat_seq) |_| {
        for (calls, 0..) |c, ci| {
            var last: ?vm.Value = null;
            for (0..c.repeat) |_| last = try inst.call(c.name, c.args);
            rets_out[ci] = last;
        }
    }
    return sys.elapsedUs(io, t0);
}

fn evalCandidate(
    io: Io,
    gpa: std.mem.Allocator,
    inst: *vm.Instance,
    calls: []const ResolvedCall,
    repeat_seq: u32,
    trials: u32,
    tile_setter: ?[]const u8,
    unroll_setter: ?[]const u8,
    cand: Candidate,
    rets_out: []?vm.Value,
) !EvalResult {
    const samples = try gpa.alloc(u64, trials);
    defer gpa.free(samples);
    var b3: [32]u8 = undefined;
    var fnv: u64 = 0;

    for (0..trials) |ti| {
        try inst.resetState();
        if (tile_setter) |ts| _ = try inst.call(ts, &.{.{ .i32 = @bitCast(cand.tile) }});
        if (unroll_setter) |us| _ = try inst.call(us, &.{.{ .i32 = @intCast(cand.unroll) }});
        samples[ti] = try execOnce(io, inst, calls, repeat_seq, rets_out);
        if (ti == 0) {
            const mem = inst.memorySliceConst();
            Blake3.hash(mem, &b3, .{});
            fnv = try inst.fnv1aHash(0, mem.len);
        }
    }
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{ .median_us = samples[samples.len / 2], .blake3 = b3, .fnv1a = fnv };
}

fn emitNondetError(
    stdout: anytype,
    json_mode: bool,
    path: []const u8,
    fn_name: []const u8,
    cand: Candidate,
    base_fnv: u64,
    cand_fnv: u64,
) !u8 {
    if (json_mode) {
        try stdout.writeAll("{\"ok\":false,\"code\":\"E_TUNE_NONDETERMINISTIC\"");
        try json_out.writeJsonKv(stdout, ",\"file\":", path);
        try json_out.writeJsonKv(stdout, ",\"fn\":", fn_name);
        try stdout.print(
            ",\"tile\":{d},\"unroll\":{d},\"expected_fnv1a\":\"{x:0>16}\",\"actual_fnv1a\":\"{x:0>16}\",\"bit_exact_verified\":false}}\n",
            .{ cand.tile, cand.unroll, base_fnv, cand_fnv },
        );
    } else {
        try stdout.print(
            "error[E_TUNE_NONDETERMINISTIC] {s}: `@tune` function `{s}` diverged at (tile={d}, unroll={d}) (expected fnv1a={x:0>16}, got {x:0>16})\n  tip: tuned configurations must be 100% bit-exact with untuned execution.\n",
            .{ path, fn_name, cand.tile, cand.unroll, base_fnv, cand_fnv },
        );
    }
    return 1;
}

const SweepCtx = struct {
    io: Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    inst: *vm.Instance,
    calls: []const ResolvedCall,
    repeat_seq: u32,
    trials: u32,
    baseline: EvalResult,
    base_rets: []const ?vm.Value,
    cand_rets: []?vm.Value,
    json_mode: bool,
};

const SweepOutcome = union(enum) {
    ok: TuneFnReport,
    failed_exit: u8,
};

fn sweepFunction(
    ctx: *const SweepCtx,
    sp: *const emit_wasm.ResolvedTuneSpace,
    per_fn_budget_us: u64,
    stdout: anytype,
) !SweepOutcome {
    const fn_t0 = sys.nowMonotonic(ctx.io);
    const tile_setter = try std.fmt.allocPrint(ctx.gpa, "__hull_set_tune_tile_{s}", .{sp.fn_name});
    defer ctx.gpa.free(tile_setter);
    const unroll_setter = try std.fmt.allocPrint(ctx.gpa, "__hull_set_tune_unroll_{s}", .{sp.fn_name});
    defer ctx.gpa.free(unroll_setter);

    const total: u32 = @intCast(sp.tileSlice().len * sp.unrollSlice().len);
    var default_us: u64 = ctx.baseline.median_us;
    var best_us: u64 = std.math.maxInt(u64);
    var best_tile: u32 = sp.default_tile;
    var best_unroll: u8 = sp.default_unroll;
    var configs_tested: u32 = 0;

    // Phase 1: default config + all tiles at default_unroll.
    var phase1: [8]Candidate = undefined;
    var p1_len: usize = 0;
    phase1[p1_len] = .{ .tile = sp.default_tile, .unroll = sp.default_unroll };
    p1_len += 1;
    for (sp.tileSlice()) |t| if (t != sp.default_tile) {
        phase1[p1_len] = .{ .tile = t, .unroll = sp.default_unroll };
        p1_len += 1;
    };

    for (phase1[0..p1_len], 0..) |cand, ci| {
        if (ci > 0 and sys.elapsedUs(ctx.io, fn_t0) >= per_fn_budget_us) break;
        const ev = evalCandidate(ctx.io, ctx.gpa, ctx.inst, ctx.calls, ctx.repeat_seq, ctx.trials, tile_setter, unroll_setter, cand, ctx.cand_rets) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try json_out.writeCliError(stdout, ctx.json_mode, "E_RUN_TRAP", ctx.path, 1, 1, @errorName(err), "WebAssembly execution trapped during `--tune` sweep.");
                return .{ .failed_exit = 1 };
            },
        };
        if (!checkBitExact(ctx.baseline.blake3, ev.blake3, ctx.baseline.fnv1a, ev.fnv1a, ctx.base_rets, ctx.cand_rets)) {
            return .{ .failed_exit = try emitNondetError(stdout, ctx.json_mode, ctx.path, sp.fn_name, cand, ctx.baseline.fnv1a, ev.fnv1a) };
        }
        configs_tested += 1;
        if (ci == 0) default_us = ev.median_us;
        if (ev.median_us < best_us) {
            best_us = ev.median_us;
            best_tile = cand.tile;
            best_unroll = cand.unroll;
        }
    }

    // Phase 2 (coordinate polish): sweep remaining unrolls at best_tile, then remaining off-axis pairs.
    const polish_tile = best_tile;
    var phase2: [24]Candidate = undefined;
    var p2_len: usize = 0;
    for (sp.unrollSlice()) |u| if (u != sp.default_unroll) {
        phase2[p2_len] = .{ .tile = polish_tile, .unroll = u };
        p2_len += 1;
    };
    for (sp.unrollSlice()) |u| if (u != sp.default_unroll) {
        for (sp.tileSlice()) |t| if (t != polish_tile) {
            phase2[p2_len] = .{ .tile = t, .unroll = u };
            p2_len += 1;
        };
    };

    for (phase2[0..p2_len]) |cand| {
        if (sys.elapsedUs(ctx.io, fn_t0) >= per_fn_budget_us) break;
        const ev = evalCandidate(ctx.io, ctx.gpa, ctx.inst, ctx.calls, ctx.repeat_seq, ctx.trials, tile_setter, unroll_setter, cand, ctx.cand_rets) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try json_out.writeCliError(stdout, ctx.json_mode, "E_RUN_TRAP", ctx.path, 1, 1, @errorName(err), "WebAssembly execution trapped during `--tune` sweep.");
                return .{ .failed_exit = 1 };
            },
        };
        if (!checkBitExact(ctx.baseline.blake3, ev.blake3, ctx.baseline.fnv1a, ev.fnv1a, ctx.base_rets, ctx.cand_rets)) {
            return .{ .failed_exit = try emitNondetError(stdout, ctx.json_mode, ctx.path, sp.fn_name, cand, ctx.baseline.fnv1a, ev.fnv1a) };
        }
        configs_tested += 1;
        if (ev.median_us < best_us) {
            best_us = ev.median_us;
            best_tile = cand.tile;
            best_unroll = cand.unroll;
        }
    }

    const speedup: f64 = if (best_us > 0) @as(f64, @floatFromInt(default_us)) / @as(f64, @floatFromInt(best_us)) else 1.0;
    return .{ .ok = .{
        .fn_name = sp.fn_name,
        .exercised = true,
        .bit_exact_verified = true,
        .default_us = default_us,
        .best_us = best_us,
        .speedup = speedup,
        .best_tile = best_tile,
        .best_unroll = best_unroll,
        .configs_tested = configs_tested,
        .configs_total = total,
        .full_coverage = configs_tested == total,
    } };
}

pub fn runTune(
    io: Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    inst: *vm.Instance,
    baseline_wasm_bytes: ?[]const u8,
    min_pages: u32,
    calls: []const ResolvedCall,
    repeat_seq: u32,
    bench_iters: u32,
    tune_spaces: []const emit_wasm.ResolvedTuneSpace,
    budget_ms: u32,
    json_mode: bool,
    stdout: anytype,
) !u8 {
    if (calls.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", path, 1, 1, "`--tune` requires at least one `--call=<fn>` sequence", "Pass `--call=<fn>(args)` alongside `--tune`.");
        return 1;
    }
    if (tune_spaces.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_TUNE_NO_FUNCS", path, 1, 1, "no CPU `@tune` functions found in module", "Annotate a loop-bearing `action` or `fn` with `@tune`.");
        return 1;
    }

    const trials: u32 = if (bench_iters > 0) bench_iters else 3;
    const base_rets = try gpa.alloc(?vm.Value, calls.len);
    defer gpa.free(base_rets);
    const cand_rets = try gpa.alloc(?vm.Value, calls.len);
    defer gpa.free(cand_rets);

    // Dynamic execution probe: run `--call=...` once untimed with `global_read_mask` active
    // to record which `@tune` functions actually executed their tuned loop at runtime.
    const read_mask = try gpa.alloc(bool, inst.globalsSliceConst().len);
    defer gpa.free(read_mask);
    @memset(read_mask, false);
    try inst.resetState();
    inst.setGlobalReadMask(read_mask);
    defer inst.setGlobalReadMask(null);
    _ = execOnce(io, inst, calls, repeat_seq, cand_rets) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try json_out.writeCliError(stdout, json_mode, "E_RUN_TRAP", path, 1, 1, @errorName(err), "WebAssembly execution trapped during `--tune` probe.");
            return 1;
        },
    };
    inst.setGlobalReadMask(null);

    const reached = try gpa.alloc(bool, tune_spaces.len);
    defer gpa.free(reached);
    var exercised_count: usize = 0;
    for (tune_spaces, 0..) |*sp, i| {
        const hit_tile = sp.tile_global_idx < read_mask.len and read_mask[sp.tile_global_idx];
        const hit_unroll = sp.unroll_global_idx < read_mask.len and read_mask[sp.unroll_global_idx];
        reached[i] = hit_tile or hit_unroll;
        if (reached[i]) exercised_count += 1;
    }
    if (exercised_count == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_TUNE_UNEXERCISED", path, 1, 1, "none of the module's `@tune` functions were executed by `--call=...`", "Include a `--call=<fn>` that executes at least one `@tune` loop at runtime.");
        return 1;
    }

    var base_mod_opt: ?vm.Module = null;
    defer if (base_mod_opt) |*m| m.deinit(gpa);
    var base_inst_opt: ?vm.Instance = null;
    defer if (base_inst_opt) |*bi| bi.deinit();
    const base_inst: *vm.Instance = if (baseline_wasm_bytes) |bw| blk: {
        base_mod_opt = vm.Module.parse(gpa, bw) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try json_out.writeCliError(stdout, json_mode, "E_WASM_INVALID", path, 1, 1, @errorName(err), "Failed to parse untuned baseline module.");
                return 1;
            },
        };
        base_inst_opt = vm.Instance.initWithMinPages(gpa, &base_mod_opt.?, min_pages) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try json_out.writeCliError(stdout, json_mode, "E_VM_INIT", path, 1, 1, @errorName(err), "Failed to instantiate untuned baseline module.");
                return 1;
            },
        };
        break :blk &base_inst_opt.?;
    } else inst;

    const baseline = evalCandidate(io, gpa, base_inst, calls, repeat_seq, trials, null, null, .{ .tile = 0, .unroll = 0 }, base_rets) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try json_out.writeCliError(stdout, json_mode, "E_RUN_TRAP", path, 1, 1, @errorName(err), "WebAssembly execution trapped during `--tune` baseline.");
            return 1;
        },
    };

    const reports = try gpa.alloc(TuneFnReport, tune_spaces.len);
    defer gpa.free(reports);
    const per_fn_budget_us: u64 = @max(@as(u64, 1000), (@as(u64, budget_ms) * 1000) / exercised_count);
    const sweep_ctx: SweepCtx = .{
        .io = io, .gpa = gpa, .path = path, .inst = inst, .calls = calls,
        .repeat_seq = repeat_seq, .trials = trials, .baseline = baseline,
        .base_rets = base_rets, .cand_rets = cand_rets, .json_mode = json_mode,
    };

    for (tune_spaces, 0..) |*sp, si| {
        if (!reached[si]) {
            const total: u32 = @intCast(sp.tileSlice().len * sp.unrollSlice().len);
            reports[si] = .{
                .fn_name = sp.fn_name, .exercised = false, .bit_exact_verified = false,
                .default_us = 0, .best_us = 0, .speedup = 1.0,
                .best_tile = sp.default_tile, .best_unroll = sp.default_unroll,
                .configs_tested = 0, .configs_total = total, .full_coverage = false,
            };
            continue;
        }
        switch (try sweepFunction(&sweep_ctx, sp, per_fn_budget_us, stdout)) {
            .ok => |rep| reports[si] = rep,
            .failed_exit => |code| return code,
        }
    }

    if (json_mode) {
        try stdout.writeAll("{\"ok\":true");
        try json_out.writeJsonKv(stdout, ",\"file\":", path);
        try stdout.writeAll(",\"tuned_functions\":[");
        for (reports, 0..) |r, i| {
            if (i > 0) try stdout.writeByte(',');
            try json_out.writeJsonKv(stdout, "{\"fn\":", r.fn_name);
            try stdout.print(
                ",\"exercised\":{s},\"default_us\":{d},\"best_us\":{d},\"speedup\":{d:.2},\"best\":{{\"tile\":{d},\"unroll\":{d}}},\"bit_exact_verified\":{s},\"configs_tested\":{d},\"configs_total\":{d},\"full_coverage\":{s}}}",
                .{
                    if (r.exercised) "true" else "false", r.default_us, r.best_us, r.speedup, r.best_tile, r.best_unroll,
                    if (r.bit_exact_verified) "true" else "false", r.configs_tested, r.configs_total, if (r.full_coverage) "true" else "false",
                },
            );
        }
        try stdout.writeAll("]}\n");
    } else {
        try stdout.print("tuned {s} ({d}/{d} function(s) exercised, bit-exact Blake3+FNV-1a vs untuned baseline)\n", .{ path, exercised_count, reports.len });
        for (reports) |r| {
            if (!r.exercised) {
                try stdout.print("  {s}: skipped (not reached by --call) | configs=0/{d} | bit_exact=SKIPPED\n", .{ r.fn_name, r.configs_total });
            } else {
                const cov: []const u8 = if (r.full_coverage) "PASS" else "PARTIAL";
                try stdout.print(
                    "  {s}: default={d} us | best={d} us ({d:.2}x) | best=(tile={d}, unroll={d}) | configs={d}/{d} | bit_exact={s}\n",
                    .{ r.fn_name, r.default_us, r.best_us, r.speedup, r.best_tile, r.best_unroll, r.configs_tested, r.configs_total, cov },
                );
            }
        }
    }
    return 0;
}
