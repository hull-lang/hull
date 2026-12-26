//! CLI subcommand:
//! `hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--json]`
//! Domain-neutral Wasm 2.0 + SIMD128 execution engine backed by pure Layer-1 `hull-wasm-vm`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const config_loader = @import("config_loader.zig");
const module_loader = @import("module_loader.zig");
const det = @import("cmd_run_det.zig");
const tune_run = @import("cmd_run_tune.zig");
const json_out = @import("json_out.zig");

const CallSpec = struct { name: []const u8, raw_args: []const u8, repeat: u32 };
const ResolvedCall = tune_run.ResolvedCall;
const CallResult = struct { name: []const u8, repeat: u32, result: ?vm.Value, elapsed_us: u64 };
const ByteRange = struct { offset: usize, len: usize };

const RunOpts = struct {
    file_path: ?[]const u8 = null,
    json_mode: bool = false,
    no_reset: bool = false,
    repeat_seq: u32 = 1,
    bench_iters: u32 = 0,
    min_pages: u32 = 0,
    want_hash: bool = false,
    hash_range: ?ByteRange = null,
    dump_range: ?ByteRange = null,
    out_path: ?[]const u8 = null,
    rollback_spec: ?det.RollbackSpec = null,
    reset_leak_spec: ?det.ResetLeakSpec = null,
    cap_cfg: ?[]const u8 = null,
    tune_mode: bool = false,
};

fn parseRange(spec: []const u8) ?ByteRange {
    const colon = std.mem.indexOfScalar(u8, spec, ':') orelse return null;
    const off = std.fmt.parseInt(usize, spec[0..colon], 0) catch return null;
    const len = std.fmt.parseInt(usize, spec[colon + 1 ..], 0) catch return null;
    return .{ .offset = off, .len = len };
}

fn parseCallSpec(raw: []const u8) ?CallSpec {
    if (raw.len == 0) return null;
    var base = raw;
    var repeat: u32 = 1;
    if (std.mem.lastIndexOfScalar(u8, raw, '*')) |star| {
        const after = raw[star + 1 ..];
        if (after.len == 0) return null;
        repeat = std.fmt.parseInt(u32, after, 10) catch return null;
        if (repeat == 0) return null;
        base = raw[0..star];
    }
    if (std.mem.indexOfScalar(u8, base, '(')) |lp| {
        if (lp == 0 or base[base.len - 1] != ')') return null;
        return .{ .name = base[0..lp], .raw_args = base[lp + 1 .. base.len - 1], .repeat = repeat };
    }
    if (base.len == 0) return null;
    return .{ .name = base, .raw_args = "", .repeat = repeat };
}

const LoadedModule = struct {
    wasm_bytes: []u8,
    baseline_wasm_bytes: ?[]u8 = null,
    layout: ?det.MemLayout = null,
    tune_spaces: []emit_wasm.ResolvedTuneSpace = &.{},
    tune_budget_ms: u32 = (config_loader.TuneConfig{}).budget_ms,

    fn deinit(self: *LoadedModule, gpa: std.mem.Allocator) void {
        gpa.free(self.wasm_bytes);
        if (self.baseline_wasm_bytes) |bw| gpa.free(bw);
        if (self.layout) |*lay| lay.deinit(gpa);
        for (self.tune_spaces) |*sp| sp.deinit(gpa);
        if (self.tune_spaces.len > 0) gpa.free(self.tune_spaces);
    }
};

fn loadWasmModule(io: Io, gpa: std.mem.Allocator, path: []const u8, cap_cfg: ?[]const u8, need_layout: bool, need_tune: bool, json_mode: bool, stdout: anytype, tracer: ?*trace.Tracer) !?LoadedModule {
    if (std.mem.endsWith(u8, path, ".wasm")) {
        const tok = if (tracer) |tr| tr.begin("read_wasm", "io") else undefined;
        const bytes = sys.readFileAlloc(io, gpa, path) catch |err| {
            try json_out.writeCliError(stdout, json_mode, "E_RUN_IO", path, 1, 1, @errorName(err), "Verify the `.wasm` path exists and is readable.");
            return null;
        };
        if (tracer) |tr| try tr.end(gpa, tok);
        return .{ .wasm_bytes = bytes };
    }

    const read_tok = if (tracer) |tr| tr.begin("read_hull", "io") else undefined;
    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSourceWithCaps(io, gpa, path, cap_cfg, &load_err) catch |err| {
        const meta = json_out.resolveLoadError(err, &load_err);
        try json_out.writeCliError(stdout, json_mode, meta.code, meta.file orelse path, meta.line, meta.col, meta.message, meta.tip);
        return null;
    };
    defer linked.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, read_tok);

    const parse_tok = if (tracer) |tr| tr.begin("parse", "fe") else undefined;
    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, parse_tok);

    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var cfg = config_loader.loadNearestConfigWithError(io, gpa, path, &cfg_err) catch |err| {
        if (err == error.InvalidConfig) {
            try json_out.writeCliError(stdout, json_mode, "E_CONFIG", cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull", "Fix `.config.hull`.");
            return null;
        }
        return err;
    };
    defer cfg.deinit(gpa);

    var verify_opts = cfg.toVerifyOptions();
    linked.applyToVerifyOptions(&verify_opts);
    var vrep = try verify_mod.verifyWithOptions(gpa, linked.source, &unit, verify_opts);
    defer vrep.deinit(gpa);
    var first_err: ?syntax.ast.Diagnostic = if (unit.parse.diagnostics.items.len > 0) unit.parse.diagnostics.items[0] else null;
    if (first_err == null) {
        for (vrep.diagnostics.items) |d| if (!d.isWarning()) {
            first_err = d;
            break;
        };
    }
    if (first_err) |d| {
        const loc = linked.mapLine(path, d.line);
        try json_out.writeCliError(stdout, json_mode, d.code, loc.file, loc.line, d.col, d.message, d.tip);
        return null;
    }

    if (!emit_wasm.hasProgramFunctions(linked.source, &unit)) {
        try json_out.writeCliError(stdout, json_mode, "E_RUN_NO_FUNCS", path, 1, 1, "no compilable top-level `action` or `fn` declarations found", "Add an `action` or `fn` to the `.hull` file.");
        return null;
    }

    if (need_tune and !cfg.tune.enabled) {
        try json_out.writeCliError(stdout, json_mode, "E_TUNE_DISABLED", path, 1, 1, "autotuning is disabled by `.config.hull` (`tune.enabled: false`)", "Set `tune { enabled: true }` in `.config.hull` to run `hull run --tune`.");
        return null;
    }

    const emit_tok = if (tracer) |tr| tr.begin("compile_wasm", "be") else undefined;
    var ir = try ir_mod.lower(gpa, linked.source, &unit);
    defer ir.deinit(gpa);
    var diag: emit_wasm.CompileDiag = .{};
    var prog = emit_wasm.compileProgramWasmWithOptions(gpa, linked.source, &unit, &ir, .{ .tune_enabled = cfg.tune.enabled }, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            const loc = linked.mapLine(path, diag.line);
            const code = if (err == error.GpuOnlyTable) "E_GPU_ONLY_TABLE" else if (err == error.TuneIneligible) "E_TUNE_INELIGIBLE" else if (err == error.InvalidLayout) "E_LAYOUT_INVALID" else "E_WASM_COMPILE";
            try json_out.writeCliError(stdout, json_mode, code, loc.file, loc.line, diag.col, diag.message, diag.hint);
            return null;
        },
    };
    defer prog.deinit(gpa);
    var base_wasm: ?[]u8 = null;
    errdefer if (base_wasm) |bw| gpa.free(bw);
    if (need_tune and prog.tune_spaces.len > 0) {
        var base_prog = try emit_wasm.compileProgramWasmWithOptions(gpa, linked.source, &unit, &ir, .{ .tune_enabled = false }, null);
        defer base_prog.deinit(gpa);
        base_wasm = try gpa.dupe(u8, base_prog.wasm_bytes);
    }
    if (tracer) |tr| try tr.end(gpa, emit_tok);

    const wasm_copy = try gpa.dupe(u8, prog.wasm_bytes);
    errdefer gpa.free(wasm_copy);
    const tune_spaces = prog.tune_spaces;
    prog.tune_spaces = &.{};
    errdefer {
        for (tune_spaces) |*sp| sp.deinit(gpa);
        if (tune_spaces.len > 0) gpa.free(tune_spaces);
    }
    const layout: ?det.MemLayout = if (need_layout) try det.MemLayout.build(gpa, linked.source, &unit, &ir) else null;
    return .{ .wasm_bytes = wasm_copy, .baseline_wasm_bytes = base_wasm, .layout = layout, .tune_spaces = tune_spaces, .tune_budget_ms = cfg.tune.budget_ms };
}

fn failArg(w: anytype, json_mode: bool, code: []const u8, file: []const u8, msg: []const u8, tip: []const u8) !u8 {
    try json_out.writeCliError(w, json_mode, code, file, 1, 1, msg, tip);
    return 1;
}

fn writeValue(w: anytype, val: ?vm.Value, comptime is_json: bool) !void {
    const v = val orelse {
        try w.writeAll(if (is_json) "null" else "void");
        return;
    };
    switch (v) {
        .i32 => |x| try w.print("{d}", .{x}),
        .i64 => |x| try w.print("{d}", .{x}),
        .f32 => |x| if (!is_json or std.math.isFinite(x)) try w.print("{d}", .{x}) else try w.writeAll("null"),
        .f64 => |x| if (!is_json or std.math.isFinite(x)) try w.print("{d}", .{x}) else try w.writeAll("null"),
        .v128 => try w.writeAll(if (is_json) "null" else "v128"),
    }
}

fn execSequence(io: Io, inst: *vm.Instance, calls: []const ResolvedCall, repeat_seq: u32, results: []CallResult) vm.VmError!u64 {
    const seq_t0 = sys.nowMonotonic(io);
    for (0..repeat_seq) |_| {
        for (calls, 0..) |c, ci| {
            const ct0 = sys.nowMonotonic(io);
            var last_val: ?vm.Value = null;
            for (0..c.repeat) |_| last_val = try inst.call(c.name, c.args);
            results[ci] = .{
                .name = c.name,
                .repeat = c.repeat,
                .result = last_val,
                .elapsed_us = sys.elapsedUs(io, ct0),
            };
        }
    }
    return sys.elapsedUs(io, seq_t0);
}

const RUN_VALUE_FLAGS = [_][]const u8{
    "--call", "--repeat", "--bench", "--memory-pages", "--dump", "--out",
    "--rollback-check", "--reset-leak-check", "--capacities-from",
};

pub fn runWasm(
    io: Io,
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .run);
        return 0;
    }
    var opts: RunOpts = .{ .json_mode = json_out.hasFlag(raw_args, "--json") };
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &RUN_VALUE_FLAGS)) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, opts.json_mode, flag, "run");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var call_specs: std.ArrayList(CallSpec) = .empty;
    defer call_specs.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--no-reset")) {
            opts.no_reset = true;
        } else if (std.mem.eql(u8, a, "--tune")) {
            opts.tune_mode = true;
        } else if (std.mem.eql(u8, a, "--hash")) {
            opts.want_hash = true;
        } else if (std.mem.startsWith(u8, a, "--hash=")) {
            opts.want_hash = true;
            opts.hash_range = parseRange(a["--hash=".len..]) orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--hash=<offset:len>` range", "Use `--hash` or `--hash=0:65536`.");
        } else if (std.mem.startsWith(u8, a, "--call=")) {
            const spec = parseCallSpec(a["--call=".len..]) orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--call=` specification", "Use `--call=fn` or `--call=fn(arg0,arg1)[*N]`.");
            try call_specs.append(gpa, spec);
        } else if (std.mem.startsWith(u8, a, "--repeat=")) {
            opts.repeat_seq = std.fmt.parseInt(u32, a["--repeat=".len..], 10) catch 0;
            if (opts.repeat_seq == 0) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--repeat=<N>` requires N >= 1", "Pass a positive integer.");
        } else if (std.mem.startsWith(u8, a, "--bench=")) {
            opts.bench_iters = std.fmt.parseInt(u32, a["--bench=".len..], 10) catch 0;
            if (opts.bench_iters == 0) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--bench=<N>` requires N >= 1", "Pass a positive integer.");
        } else if (std.mem.startsWith(u8, a, "--memory-pages=")) {
            opts.min_pages = std.fmt.parseInt(u32, a["--memory-pages=".len..], 10) catch return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--memory-pages=<N>`", "Pass a non-negative integer page count.");
        } else if (std.mem.startsWith(u8, a, "--dump=")) {
            opts.dump_range = parseRange(a["--dump=".len..]) orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--dump=<offset:len>` range", "Use `--dump=offset:len --out=file`.");
        } else if (std.mem.startsWith(u8, a, "--out=")) {
            opts.out_path = a["--out=".len..];
            if (opts.out_path.?.len == 0) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--out=` requires a non-empty file path", "Specify an output path.");
        } else if (std.mem.startsWith(u8, a, "--rollback-check=")) {
            opts.rollback_spec = det.parseRollbackSpec(a["--rollback-check=".len..]) orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--rollback-check=<reset_fn>:<step_fn>:<ticks>:<depth>`", "Require ticks >= 1, depth >= 1, and depth <= ticks.");
        } else if (std.mem.startsWith(u8, a, "--reset-leak-check=")) {
            opts.reset_leak_spec = det.parseResetLeakSpec(a["--reset-leak-check=".len..]) orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "invalid `--reset-leak-check=<reset_fn>:<step_fn>`", "Pass `<reset_fn>:<step_fn>`.");
        } else if (std.mem.startsWith(u8, a, "--capacities-from=")) {
            opts.cap_cfg = a["--capacities-from=".len..];
            if (opts.cap_cfg.?.len == 0) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "`--capacities-from=` requires a non-empty `.config.hull` path", "Pass `--capacities-from=/path/to/.config.hull`.");
        } else if (std.mem.startsWith(u8, a, "-")) {
            return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", a, "Unknown flag for `hull run`.");
        } else if (opts.file_path == null) {
            opts.file_path = a;
        } else {
            return failArg(stdout, opts.json_mode, "E_CLI_ARGS", a, "unexpected extra positional argument", "Pass a single `.hull` or `.wasm` input file.");
        }
    }

    const path = opts.file_path orelse return failArg(stdout, opts.json_mode, "E_CLI_ARGS", "", "`hull run` requires a `.hull` or `.wasm` file", "Usage: hull run <file.hull|file.wasm> --call=<fn>");
    if (opts.dump_range != null and opts.out_path == null) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", path, "`--dump=<offset:len>` requires `--out=<file>`", "Pass `--out=<file>` alongside `--dump=`.");
    if (opts.tune_mode) {
        if (std.mem.endsWith(u8, path, ".wasm")) return failArg(stdout, opts.json_mode, "E_CLI_ARGS", path, "`--tune` requires a `.hull` source file", "Pass a `.hull` file with `@tune` functions.");
        if (opts.no_reset or opts.want_hash or opts.dump_range != null or opts.out_path != null or opts.rollback_spec != null or opts.reset_leak_spec != null)
            return failArg(stdout, opts.json_mode, "E_CLI_ARGS", path, "`--tune` cannot be combined with `--hash`, `--dump`, `--out`, `--no-reset`, `--rollback-check`, or `--reset-leak-check`", "Run `--tune` separately from hash/dump/determinism flags.");
    }

    const need_layout = opts.rollback_spec != null or opts.reset_leak_spec != null;
    var loaded = (try loadWasmModule(io, gpa, path, opts.cap_cfg, need_layout, opts.tune_mode, opts.json_mode, stdout, tracer)) orelse return 1;
    defer loaded.deinit(gpa);

    const parse_tok = if (tracer) |tr| tr.begin("vm_parse", "vm") else undefined;
    var mod = vm.Module.parse(gpa, loaded.wasm_bytes) catch |err| {
        try json_out.writeCliError(stdout, opts.json_mode, "E_WASM_INVALID", path, 1, 1, @errorName(err), "Ensure the input is a valid WebAssembly 2.0 binary.");
        return 1;
    };
    defer mod.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, parse_tok);

    var inst = vm.Instance.initWithMinPages(gpa, &mod, opts.min_pages) catch |err| {
        try json_out.writeCliError(stdout, opts.json_mode, "E_VM_INIT", path, 1, 1, @errorName(err), "Check module memory limits and data segments.");
        return 1;
    };
    defer inst.deinit();

    var resolved = try gpa.alloc(ResolvedCall, call_specs.items.len);
    var resolved_count: usize = 0;
    defer {
        for (resolved[0..resolved_count]) |rc| gpa.free(rc.args);
        gpa.free(resolved);
    }
    for (call_specs.items) |spec| {
        const ft = mod.exportFuncType(spec.name) catch |err| {
            try json_out.writeCliError(stdout, opts.json_mode, "E_RUN_EXPORT", path, 1, 1, @errorName(err), "Verify the exported function name exists in the module.");
            return 1;
        };
        const parsed_args = det.parseArgsForType(gpa, spec.raw_args, ft.params) catch |err| {
            const code = if (err == error.ArityMismatch) "E_RUN_ARITY" else "E_RUN_ARGS";
            try json_out.writeCliError(stdout, opts.json_mode, code, path, 1, 1, @errorName(err), "Match the exported function's parameter count and types.");
            return 1;
        };
        resolved[resolved_count] = .{ .name = spec.name, .repeat = spec.repeat, .args = parsed_args };
        resolved_count += 1;
    }

    if (opts.tune_mode) {
        return tune_run.runTune(io, gpa, path, &inst, loaded.baseline_wasm_bytes, opts.min_pages, resolved, opts.repeat_seq, opts.bench_iters, loaded.tune_spaces, loaded.tune_budget_ms, opts.json_mode, stdout);
    }

    const results = try gpa.alloc(CallResult, resolved.len);
    defer gpa.free(results);

    const exec_tok = if (tracer) |tr| tr.begin("vm_exec", "vm") else undefined;
    const total_us = execSequence(io, &inst, resolved, opts.repeat_seq, results) catch |err| {
        try det.writeTrapError(stdout, opts.json_mode, path, &inst, err, "WebAssembly execution trapped.");
        return 1;
    };

    var bench_min: u64, var bench_p50: u64, var bench_p95: u64, var bench_mean: f64 = .{ 0, 0, 0, 0 };
    if (opts.bench_iters > 0) {
        const samples = try gpa.alloc(u64, opts.bench_iters);
        defer gpa.free(samples);
        var sum_us: u64 = 0;
        for (0..opts.bench_iters) |bi| {
            if (!opts.no_reset) try inst.resetState();
            const dt = execSequence(io, &inst, resolved, opts.repeat_seq, results) catch |err| {
                try det.writeTrapError(stdout, opts.json_mode, path, &inst, err, "WebAssembly execution trapped during benchmark.");
                return 1;
            };
            samples[bi] = dt;
            sum_us += dt;
        }
        std.mem.sort(u64, samples, {}, std.sort.asc(u64));
        bench_min = samples[0];
        bench_p50 = samples[samples.len / 2];
        bench_p95 = samples[@min(samples.len - 1, (samples.len * 95) / 100)];
        bench_mean = @as(f64, @floatFromInt(sum_us)) / @as(f64, @floatFromInt(opts.bench_iters));
    }
    if (tracer) |tr| try tr.end(gpa, exec_tok);

    const mem = inst.memorySliceConst();
    if (opts.dump_range) |dr| {
        const end = std.math.add(usize, dr.offset, dr.len) catch return failArg(stdout, opts.json_mode, "E_RUN_DUMP_OOB", path, "dump range overflow", "Keep offset+len within linear memory.");
        if (end > mem.len) return failArg(stdout, opts.json_mode, "E_RUN_DUMP_OOB", path, "dump range exceeds linear memory", "Keep offset+len <= memory_bytes.");
        try sys.writeFile(io, opts.out_path.?, mem[dr.offset..end]);
    }

    var hash_off: usize, var hash_len: usize, var fnv_val: u64 = .{ 0, mem.len, 0 };
    var sha_hex: [64]u8 = undefined;
    if (opts.want_hash) {
        if (opts.hash_range) |hr| { hash_off = hr.offset; hash_len = hr.len; }
        fnv_val = inst.fnv1aHash(hash_off, hash_len) catch return failArg(stdout, opts.json_mode, "E_RUN_HASH_OOB", path, "hash range exceeds linear memory", "Keep offset+len <= memory_bytes.");
        sha_hex = inst.sha256Hex(hash_off, hash_len) catch unreachable;
    }

    const layout_ptr: ?*const det.MemLayout = if (loaded.layout) |*lay| lay else null;
    var rollback_rep: ?det.RollbackReport = null;
    if (opts.rollback_spec) |rbs| {
        rollback_rep = (try det.runRollbackCheck(io, gpa, &mod, &inst, rbs, layout_ptr, path, opts.json_mode, stdout)) orelse return 1;
    }
    var reset_leak_rep: ?det.ResetLeakReport = null;
    if (opts.reset_leak_spec) |rls| {
        reset_leak_rep = (try det.runResetLeakCheck(io, gpa, &mod, &inst, rls, layout_ptr, path, opts.json_mode, stdout)) orelse return 1;
    }
    const rb_ok = if (rollback_rep) |r| r.ok else true;
    const rl_ok = if (reset_leak_rep) |r| r.ok else true;
    const all_ok = rb_ok and rl_ok;

    if (opts.json_mode) {
        try stdout.print("{{\"ok\":{s}", .{if (all_ok) "true" else "false"});
        if (!all_ok) try json_out.writeJsonKv(stdout, ",\"code\":", if (!rb_ok) "E_RUN_ROLLBACK_MISMATCH" else "E_RUN_RESET_LEAK");
        try json_out.writeJsonKv(stdout, ",\"file\":", path);
        try stdout.print(",\"memory_bytes\":{d},\"calls\":[", .{mem.len});
        for (results, 0..) |cr, i| {
            if (i > 0) try stdout.writeByte(',');
            try json_out.writeJsonKv(stdout, "{\"name\":", cr.name);
            if (cr.repeat > 1) try stdout.print(",\"repeat\":{d}", .{cr.repeat});
            try stdout.writeAll(",\"result\":");
            try writeValue(stdout, cr.result, true);
            try stdout.print(",\"elapsed_us\":{d}}}", .{cr.elapsed_us});
        }
        try stdout.print("],\"total_us\":{d}", .{total_us});
        if (opts.bench_iters > 0) try stdout.print(",\"bench\":{{\"iters\":{d},\"min_us\":{d},\"p50_us\":{d},\"p95_us\":{d},\"mean_us\":{d:.2}}}", .{ opts.bench_iters, bench_min, bench_p50, bench_p95, bench_mean });
        if (opts.want_hash) try stdout.print(",\"hash\":{{\"offset\":{d},\"len\":{d},\"fnv1a\":\"{x:0>16}\",\"sha256\":\"{s}\"}}", .{ hash_off, hash_len, fnv_val, &sha_hex });
        try det.writeJsonFields(stdout, rollback_rep, reset_leak_rep);
        try stdout.writeAll("}\n");
    } else {
        try stdout.print("ran {s} (memory={d}B, total={d} us)\n", .{ path, mem.len, total_us });
        for (results) |cr| {
            if (cr.repeat > 1) try stdout.print("  {s}*{d} -> ", .{ cr.name, cr.repeat }) else try stdout.print("  {s} -> ", .{cr.name});
            try writeValue(stdout, cr.result, false);
            try stdout.print(" ({d} us)\n", .{cr.elapsed_us});
        }
        if (opts.bench_iters > 0) try stdout.print("  bench ({d} iters): min={d} us | p50={d} us | p95={d} us | mean={d:.2} us\n", .{ opts.bench_iters, bench_min, bench_p50, bench_p95, bench_mean });
        if (opts.want_hash) try stdout.print("  hash [{d}..{d}]: fnv1a={x:0>16} sha256={s}\n", .{ hash_off, hash_off + hash_len, fnv_val, &sha_hex });
        try det.writeHuman(stdout, path, rollback_rep, reset_leak_rep);
    }
    return if (all_ok) 0 else 1;
}
