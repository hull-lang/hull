//! CLI subcommand:
//! `hull shake <in.wasm> --keep=<fn1,fn2,...> --out=<out.wasm> [--dts=<out.d.ts>] [--trace-call=<fn(args)>...] [--strip-custom] [--json]`
//! Standalone Wasm 2.0 + SIMD128 binary tree-shaker backed by pure Layer-1 `hull-wasm-shake`
//! and optional trace-guided `call_indirect` slot pruning + parity verification via `hull-wasm-vm`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const vm = @import("hull_wasm_vm");
const shake = @import("hull_wasm_shake");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const json_out = @import("json_out.zig");
const cmd_targets = @import("cmd_targets.zig");

const TraceCallSpec = struct {
    name: []const u8,
    raw_args: []const u8,
};

const ResolvedTraceCall = struct {
    name: []const u8,
    args: []vm.Value,
};

const ShakeCliOpts = struct {
    in_path: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    dts_path: ?[]const u8 = null,
    keep_raw: ?[]const u8 = null,
    strip_custom: bool = false,
    json_mode: bool = false,
};

const TraceCollector = struct {
    gpa: std.mem.Allocator,
    slots: std.ArrayList(shake.TracedSlot) = .empty,
    oom: bool = false,

    fn onIndirect(ctx: *anyopaque, table_idx: u32, slot_idx: u32) void {
        const self: *TraceCollector = @ptrCast(@alignCast(ctx));
        for (self.slots.items) |s| {
            if (s.table_idx == table_idx and s.slot_idx == slot_idx) return;
        }
        self.slots.append(self.gpa, .{ .table_idx = table_idx, .slot_idx = slot_idx }) catch {
            self.oom = true;
        };
    }
};

fn parseTraceCallSpec(raw: []const u8) ?TraceCallSpec {
    if (raw.len == 0) return null;
    if (std.mem.indexOfScalar(u8, raw, '(')) |lp| {
        if (lp == 0 or raw[raw.len - 1] != ')') return null;
        return .{ .name = raw[0..lp], .raw_args = raw[lp + 1 .. raw.len - 1] };
    }
    return .{ .name = raw, .raw_args = "" };
}

fn parseArgValue(ty: vm.ValType, raw: []const u8) ?vm.Value {
    const t = std.mem.trim(u8, raw, " \t");
    return switch (ty) {
        .i32 => .{ .i32 = std.fmt.parseInt(i32, t, 0) catch blk: {
            const u = std.fmt.parseInt(u32, t, 0) catch return null;
            break :blk @bitCast(u);
        } },
        .i64 => .{ .i64 = std.fmt.parseInt(i64, t, 0) catch blk: {
            const u = std.fmt.parseInt(u64, t, 0) catch return null;
            break :blk @bitCast(u);
        } },
        .f32 => .{ .f32 = std.fmt.parseFloat(f32, t) catch return null },
        .f64 => .{ .f64 = std.fmt.parseFloat(f64, t) catch return null },
        .v128 => null,
    };
}

fn resolveTraceCalls(
    gpa: std.mem.Allocator,
    mod: *const vm.Module,
    specs: []const TraceCallSpec,
) ![]ResolvedTraceCall {
    const out = try gpa.alloc(ResolvedTraceCall, specs.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |rc| gpa.free(rc.args);
        gpa.free(out);
    }
    for (specs, 0..) |sp, i| {
        const ft = try mod.exportFuncType(sp.name);
        const args = try gpa.alloc(vm.Value, ft.params.len);
        errdefer gpa.free(args);
        if (ft.params.len == 0) {
            if (std.mem.trim(u8, sp.raw_args, " \t").len != 0) return error.ArityMismatch;
        } else {
            var it = std.mem.splitScalar(u8, sp.raw_args, ',');
            var idx: usize = 0;
            while (it.next()) |seg| {
                if (idx >= ft.params.len) return error.ArityMismatch;
                args[idx] = parseArgValue(ft.params[idx], seg) orelse return error.TypeMismatch;
                idx += 1;
            }
            if (idx != ft.params.len) return error.ArityMismatch;
        }
        out[i] = .{ .name = sp.name, .args = args };
        built += 1;
    }
    return out;
}

fn valuesBitEqual(a: ?vm.Value, b: ?vm.Value) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return switch (a.?) {
        .i32 => |x| b.? == .i32 and x == b.?.i32,
        .i64 => |x| b.? == .i64 and x == b.?.i64,
        .f32 => |x| b.? == .f32 and @as(u32, @bitCast(x)) == @as(u32, @bitCast(b.?.f32)),
        .f64 => |x| b.? == .f64 and @as(u64, @bitCast(x)) == @as(u64, @bitCast(b.?.f64)),
        .v128 => |x| b.? == .v128 and std.mem.eql(u8, &x, &b.?.v128),
    };
}

fn failShake(w: anytype, json_mode: bool, code: []const u8, file: []const u8, msg: []const u8, tip: []const u8) !u8 {
    try json_out.writeCliError(w, json_mode, code, file, 1, 1, msg, tip);
    return 1;
}

/// Automatically retains `__hull_{set,get}_tune_{tile,unroll}_*` exports whose tune globals
/// are accessed by any reachable function (both directly kept and transitively called `@tune` fns).
fn appendTuneKeepExports(
    gpa: std.mem.Allocator,
    raw_wasm: []const u8,
    traced_slots: ?[]const shake.TracedSlot,
    keep_list: *std.ArrayList([]const u8),
) !void {
    var parsed = shake.wasm_parse.parseModule(gpa, raw_wasm) catch return;
    defer parsed.deinit(gpa);
    var plan = shake.reachability.computeReachability(gpa, &parsed, .{
        .keep_exports = keep_list.items,
        .traced_table_slots = traced_slots,
    }) catch return;
    defer plan.deinit(gpa);

    const prefixes = [_][]const u8{
        "__hull_set_tune_tile_",
        "__hull_get_tune_tile_",
        "__hull_set_tune_unroll_",
        "__hull_get_tune_unroll_",
    };
    var deps: shake.wasm_instr.ExprDeps = .{};
    defer deps.deinit(gpa);

    for (parsed.exports) |exp| {
        if (exp.kind != .func or exp.index < parsed.num_imported_funcs) continue;
        var is_tune_exp = false;
        for (prefixes) |p| if (exp.name.len > p.len and std.mem.startsWith(u8, exp.name, p)) {
            is_tune_exp = true;
            break;
        };
        if (!is_tune_exp) continue;

        deps.globals.clearRetainingCapacity();
        deps.calls.clearRetainingCapacity();
        deps.ref_funcs.clearRetainingCapacity();
        deps.types.clearRetainingCapacity();
        deps.indirect_tables.clearRetainingCapacity();
        deps.table_ops.clearRetainingCapacity();
        deps.elem_ops.clearRetainingCapacity();
        shake.wasm_instr.scanExprDeps(gpa, parsed.bodies[exp.index - parsed.num_imported_funcs].expr_raw, &deps) catch continue;

        var touches_live_global = false;
        for (deps.globals.items) |gi| if (gi < plan.keep_global.len and plan.keep_global[gi]) {
            touches_live_global = true;
            break;
        };
        if (!touches_live_global) continue;

        var already = false;
        for (keep_list.items) |k| if (std.mem.eql(u8, k, exp.name)) {
            already = true;
            break;
        };
        if (!already) try keep_list.append(gpa, exp.name);
    }
}

pub fn runShake(
    io: Io,
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .shake);
        return 0;
    }
    var opts: ShakeCliOpts = .{ .json_mode = json_out.hasFlag(raw_args, "--json") };
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{ "--keep", "--out", "--dts", "--trace-call" })) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, opts.json_mode, flag, "shake");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var trace_specs: std.ArrayList(TraceCallSpec) = .empty;
    defer trace_specs.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.startsWith(u8, a, "--keep=")) {
            if (opts.keep_raw != null) return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", "duplicate `--keep=` flag", "Pass a single comma-separated list like `--keep=a,b`.");
            opts.keep_raw = a["--keep=".len..];
        } else if (std.mem.startsWith(u8, a, "--out=")) {
            opts.out_path = a["--out=".len..];
            if (opts.out_path.?.len == 0) return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--out=` requires a non-empty file path", "Specify `--out=<out.wasm>`.");
        } else if (std.mem.startsWith(u8, a, "--dts=")) {
            opts.dts_path = a["--dts=".len..];
            if (opts.dts_path.?.len == 0) return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--dts=` requires a non-empty file path", "Specify `--dts=<out.d.ts>`.");
        } else if (std.mem.startsWith(u8, a, "--trace-call=")) {
            const spec = parseTraceCallSpec(a["--trace-call=".len..]) orelse return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--trace-call=` specification", "Use `--trace-call=fn` or `--trace-call=fn(arg0,arg1)`.");
            try trace_specs.append(gpa, spec);
        } else if (std.mem.eql(u8, a, "--strip-custom")) {
            opts.strip_custom = true;
        } else if (std.mem.startsWith(u8, a, "-")) {
            return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", a, "Unknown flag for `hull shake`.");
        } else if (opts.in_path == null) {
            opts.in_path = a;
        } else {
            return failShake(stdout, opts.json_mode, "E_CLI_ARGS", a, "unexpected extra positional argument", "Pass a single `.wasm` input file.");
        }
    }

    const in_path = opts.in_path orelse return failShake(stdout, opts.json_mode, "E_CLI_ARGS", "", "`hull shake` requires an input `.wasm` file", "Usage: hull shake <in.wasm> --keep=<fn1,fn2> --out=<out.wasm>");
    const out_path = opts.out_path orelse return failShake(stdout, opts.json_mode, "E_CLI_ARGS", in_path, "`hull shake` requires `--out=<out.wasm>`", "Pass `--out=<out.wasm>`.");
    const keep_raw = opts.keep_raw orelse return failShake(stdout, opts.json_mode, "E_CLI_ARGS", in_path, "`hull shake` requires `--keep=<fn1,fn2,...>`", "Pass `--keep=<export1,export2>`.");

    var keep_list = (try cmd_targets.parseKeepList(gpa, keep_raw)) orelse return failShake(stdout, opts.json_mode, "E_CLI_ARGS", in_path, "`--keep=` requires non-empty comma-separated export names", "Pass `--keep=fn1,fn2`.");
    defer keep_list.deinit(gpa);

    const t0 = sys.nowMonotonic(io);
    const read_tok = if (tracer) |tr| tr.begin("read_wasm", "io") else undefined;
    const raw_wasm = sys.readFileAlloc(io, gpa, in_path) catch |err| {
        return failShake(stdout, opts.json_mode, "E_SHAKE_IO", in_path, @errorName(err), "Verify the input `.wasm` file exists and is readable.");
    };
    defer gpa.free(raw_wasm);
    if (tracer) |tr| try tr.end(gpa, read_tok);

    // Optional live VM trace pass for `call_indirect` table-slot pruning + bit-exact parity check.
    var collector: TraceCollector = .{ .gpa = gpa };
    defer collector.slots.deinit(gpa);
    var baseline_results: []?vm.Value = &.{};
    defer if (baseline_results.len > 0) gpa.free(baseline_results);
    var baseline_mem_hash: [32]u8 = .{0} ** 32;
    var baseline_mem_len: usize = 0;
    var baseline_globals: [][16]u8 = &.{};
    defer if (baseline_globals.len > 0) gpa.free(baseline_globals);

    if (trace_specs.items.len > 0) {
        // Fail closed if any kept function export can reach `call_indirect` without being traced.
        const traced_names = try gpa.alloc([]const u8, trace_specs.items.len);
        defer gpa.free(traced_names);
        for (trace_specs.items, 0..) |sp, i| traced_names[i] = sp.name;
        const untraced = shake.findUntracedIndirectExport(gpa, raw_wasm, keep_list.items, traced_names) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_PARSE", in_path, @errorName(err), "Verify input `.wasm` validity.");
        };
        if (untraced) |missing_name| {
            const msg = try std.fmt.allocPrint(gpa, "kept export `{s}` reaches `call_indirect` but has no `--trace-call` coverage", .{missing_name});
            defer gpa.free(msg);
            return failShake(stdout, opts.json_mode, "E_SHAKE_TRACE", in_path, msg, "Add `--trace-call` for every kept export reaching `call_indirect`, or omit `--trace-call` for conservative static pruning.");
        }

        const trace_tok = if (tracer) |tr| tr.begin("vm_trace", "vm") else undefined;
        var orig_mod = vm.Module.parse(gpa, raw_wasm) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_VM", in_path, @errorName(err), "Trace mode requires a Wasm module supported by `hull-wasm-vm` (no `br_table` or non-memory imports); static `hull shake` works without `--trace-call`.");
        };
        defer orig_mod.deinit(gpa);

        const resolved = resolveTraceCalls(gpa, &orig_mod, trace_specs.items) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_TRACE", in_path, @errorName(err), "Verify each `--trace-call` export name and argument count/types match the module.");
        };
        defer {
            for (resolved) |rc| gpa.free(rc.args);
            gpa.free(resolved);
        }

        var orig_inst = vm.Instance.init(gpa, &orig_mod) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_VM", in_path, @errorName(err), "Failed to instantiate original `.wasm` in `hull-wasm-vm`.");
        };
        defer orig_inst.deinit();
        orig_inst.setIndirectTrace(.{ .ctx = @ptrCast(&collector), .callback = &TraceCollector.onIndirect });

        baseline_results = try gpa.alloc(?vm.Value, resolved.len);
        for (resolved, 0..) |rc, i| {
            baseline_results[i] = orig_inst.call(rc.name, rc.args) catch |err| {
                return failShake(stdout, opts.json_mode, "E_SHAKE_TRACE", in_path, @errorName(err), "Trace call trapped on the original `.wasm` module.");
            };
        }
        if (collector.oom) return error.OutOfMemory;
        baseline_mem_len = orig_inst.memorySliceConst().len;
        baseline_mem_hash = try orig_inst.sha256Hash(0, baseline_mem_len);
        const orig_globals = orig_inst.globalsSliceConst();
        if (orig_globals.len > 0) {
            baseline_globals = try gpa.dupe([16]u8, orig_globals);
        }
        if (tracer) |tr| try tr.end(gpa, trace_tok);
    }

    const traced_slots: ?[]const shake.TracedSlot = if (trace_specs.items.len > 0) collector.slots.items else null;
    try appendTuneKeepExports(gpa, raw_wasm, traced_slots, &keep_list);

    const shake_tok = if (tracer) |tr| tr.begin("shake_wasm", "be") else undefined;
    var res = shake.shakeWasm(gpa, raw_wasm, .{
        .keep_exports = keep_list.items,
        .strip_custom = opts.strip_custom,
        .traced_table_slots = traced_slots,
    }) catch |err| {
        const code = if (err == error.UnknownKeepExport) "E_CLI_ARGS" else "E_SHAKE_PARSE";
        return failShake(stdout, opts.json_mode, code, in_path, @errorName(err), "Verify `--keep=` export names and Wasm 2.0 + SIMD128 input validity.");
    };
    defer res.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, shake_tok);

    var verified_parity = false;
    if (trace_specs.items.len > 0) {
        const verify_tok = if (tracer) |tr| tr.begin("vm_verify", "vm") else undefined;
        var shaken_mod = vm.Module.parse(gpa, res.wasm_bytes) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, @errorName(err), "Shaken Wasm failed VM verification; output was not written.");
        };
        defer shaken_mod.deinit(gpa);

        const resolved = resolveTraceCalls(gpa, &shaken_mod, trace_specs.items) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, @errorName(err), "Every `--trace-call` export must also be listed in `--keep=`.");
        };
        defer {
            for (resolved) |rc| gpa.free(rc.args);
            gpa.free(resolved);
        }

        var shaken_inst = vm.Instance.init(gpa, &shaken_mod) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, @errorName(err), "Shaken Wasm failed VM instantiation; output was not written.");
        };
        defer shaken_inst.deinit();
        for (resolved, 0..) |rc, i| {
            const got = shaken_inst.call(rc.name, rc.args) catch |err| {
                return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, @errorName(err), "Shaken Wasm trapped during parity replay; output was not written.");
            };
            if (!valuesBitEqual(got, baseline_results[i])) {
                return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, "return value mismatch between original and shaken Wasm", "Output was not written.");
            }
        }
        const shaken_mem_len = shaken_inst.memorySliceConst().len;
        const shaken_mem_hash = try shaken_inst.sha256Hash(0, shaken_mem_len);
        if (shaken_mem_len != baseline_mem_len or !std.mem.eql(u8, &shaken_mem_hash, &baseline_mem_hash)) {
            return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, "linear memory digest mismatch between original and shaken Wasm", "Output was not written.");
        }
        // Also compare surviving exported globals against their baseline values.
        const shaken_globals = shaken_inst.globalsSliceConst();
        for (shaken_mod.exports()) |se| {
            if (se.kind != .global) continue;
            var orig_g_idx: ?u32 = null;
            var orig_mod2 = vm.Module.parse(gpa, raw_wasm) catch break;
            defer orig_mod2.deinit(gpa);
            for (orig_mod2.exports()) |oe| {
                if (oe.kind == .global and std.mem.eql(u8, oe.name, se.name)) {
                    orig_g_idx = oe.index;
                    break;
                }
            }
            if (orig_g_idx) |ogi| {
                if (ogi < baseline_globals.len and se.index < shaken_globals.len) {
                    if (!std.mem.eql(u8, &baseline_globals[ogi], &shaken_globals[se.index])) {
                        return failShake(stdout, opts.json_mode, "E_SHAKE_PARITY", in_path, "exported global value mismatch between original and shaken Wasm", "Output was not written.");
                    }
                }
            }
        }
        verified_parity = true;
        if (tracer) |tr| try tr.end(gpa, verify_tok);
    }

    if (std.fs.path.dirname(out_path)) |dir| {
        sys.ensureDir(io, dir) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_IO", out_path, @errorName(err), "Ensure the `--out=` parent directory is writable.");
        };
    }
    sys.writeFile(io, out_path, res.wasm_bytes) catch |err| {
        return failShake(stdout, opts.json_mode, "E_SHAKE_IO", out_path, @errorName(err), "Ensure the `--out=` path is writable.");
    };
    if (opts.dts_path) |dp| {
        if (std.fs.path.dirname(dp)) |dir| {
            sys.ensureDir(io, dir) catch |err| {
                return failShake(stdout, opts.json_mode, "E_SHAKE_IO", dp, @errorName(err), "Ensure the `--dts=` parent directory is writable.");
            };
        }
        sys.writeFile(io, dp, res.dts) catch |err| {
            return failShake(stdout, opts.json_mode, "E_SHAKE_IO", dp, @errorName(err), "Ensure the `--dts=` path is writable.");
        };
    }

    const elapsed_us = sys.elapsedUs(io, t0);
    const saved: i64 = @as(i64, @intCast(res.stats.input_bytes)) - @as(i64, @intCast(res.stats.output_bytes));
    if (opts.json_mode) {
        try stdout.writeAll("{\"ok\":true,\"input\":");
        try json_out.writeJsonStr(stdout, in_path);
        try stdout.writeAll(",\"output\":");
        try json_out.writeJsonStr(stdout, out_path);
        try stdout.print(
            ",\"input_bytes\":{d},\"output_bytes\":{d},\"saved_bytes\":{d},\"funcs_before\":{d},\"funcs_after\":{d},\"types_before\":{d},\"types_after\":{d},\"globals_before\":{d},\"globals_after\":{d},\"stubs_emitted\":{d},\"traced_slots\":{d},\"verified_parity\":{},\"elapsed_us\":{d}}}\n",
            .{ res.stats.input_bytes, res.stats.output_bytes, saved, res.stats.funcs_before, res.stats.funcs_after, res.stats.types_before, res.stats.types_after, res.stats.globals_before, res.stats.globals_after, res.stats.stubs_emitted, collector.slots.items.len, verified_parity, elapsed_us },
        );
    } else {
        try stdout.print(
            "shook {s} -> {s} ({d}B -> {d}B, saved={d}B, funcs={d}->{d}, stubs={d}, parity={}, {d} us)\n",
            .{ in_path, out_path, res.stats.input_bytes, res.stats.output_bytes, saved, res.stats.funcs_before, res.stats.funcs_after, res.stats.stubs_emitted, verified_parity, elapsed_us },
        );
    }
    return 0;
}
