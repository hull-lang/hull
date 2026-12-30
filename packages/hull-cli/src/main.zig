//! Thin unified `hull` CLI binary wiring Hull's modular packages:
//! `fmt`, `check`, `audit`, `test`, `build`, `dev`, `verify`, `vqa`, `lsp`, `trace diff`.
//! Universal flags: `--json`, `--debug` (pass waterfall, TracingAllocator stats,
//! automated perf_tips), `--trace=<file.json>` (Chrome Trace / Perfetto export).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const verify_mod = @import("hull_verify");
const lsp = @import("hull_lsp");

const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_audit = @import("cmd_audit.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_test_dev = @import("cmd_test_dev.zig");
const cmd_lock = @import("cmd_lock.zig");
const cmd_vqa = @import("cmd_vqa.zig");
const cmd_run = @import("cmd_run.zig");
const cmd_shake = @import("cmd_shake.zig");
const cmd_guide = @import("cmd_guide.zig");
const cli_args = @import("cli_args.zig");
const config_loader = @import("config_loader.zig");

/// Canonical enum of live CLI verbs. Both `main` dispatch and `CLI_VERBS` derive from
/// this enum, and `tests_guide_cli.zig` enforces exact set equality with `printUsage` and
/// `docs/guide/cli.md` so CLI docs never drift from the binary.
pub const CliVerb = enum {
    fmt,
    check,
    audit,
    @"test",
    render,
    build,
    run,
    shake,
    lock,
    dev,
    verify,
    vqa,
    lsp,
    trace,
    guide,
};

pub const CLI_VERBS: [std.meta.fields(CliVerb).len][]const u8 = blk: {
    const fields = std.meta.fields(CliVerb);
    var names: [fields.len][]const u8 = undefined;
    for (fields, 0..) |f, i| names[i] = f.name;
    break :blk names;
};

const LspConfigCtx = struct { io: Io };

fn loadLspVerifyOptions(ctx_ptr: ?*anyopaque, gpa: std.mem.Allocator, doc_uri: []const u8) verify_mod.VerifyOptions {
    const ctx: *const LspConfigCtx = @ptrCast(@alignCast(ctx_ptr orelse return .{}));
    const path = if (std.mem.startsWith(u8, doc_uri, "file://")) doc_uri["file://".len..] else doc_uri;
    var cfg = config_loader.loadNearestConfig(ctx.io, gpa, path) catch return .{};
    defer cfg.deinit(gpa);
    return cfg.toVerifyOptions();
}

pub fn main(init: std.process.Init) !void {
    const base_gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var out_buf: [16384]u8 = undefined;
    var out_writer: Io.File.Writer = .initStreaming(.stdout(), io, &out_buf);
    const stdout = &out_writer.interface;

    if (args.len < 2) {
        try printUsage(stdout);
        try stdout.flush();
        return;
    }

    var debug_mode = false;
    var json_mode = false;
    var trace_path: ?[]const u8 = null;
    {
        var ai: usize = 1;
        while (ai < args.len) : (ai += 1) {
            const a = args[ai];
            if (std.mem.eql(u8, a, "--debug")) debug_mode = true;
            if (std.mem.eql(u8, a, "--json") or std.mem.eql(u8, a, "--a11y-json")) json_mode = true;
            if (std.mem.startsWith(u8, a, "--trace=")) {
                trace_path = a["--trace=".len..];
            } else if (std.mem.eql(u8, a, "--trace") and ai + 1 < args.len and !std.mem.startsWith(u8, args[ai + 1], "--")) {
                trace_path = args[ai + 1];
                ai += 1;
            }
        }
    }

    const tracing_on = debug_mode or trace_path != null;
    var ta = trace.TracingAllocator.init(base_gpa);
    const gpa = if (tracing_on) ta.allocator() else base_gpa;
    var tracer = trace.Tracer.init(io, tracing_on, if (tracing_on) &ta else null);
    defer tracer.deinit(base_gpa);
    const tr_ptr: ?*trace.Tracer = if (tracing_on) &tracer else null;

    const cmd = args[1];
    const rest = args[2..];

    var exit_code: u8 = 0;
    if (std.meta.stringToEnum(CliVerb, cmd)) |verb| {
        switch (verb) {
            .fmt => exit_code = try cmd_fmt_check.runFmt(io, gpa, rest, stdout, tr_ptr),
            .check => exit_code = try cmd_fmt_check.runCheck(io, gpa, rest, stdout, tr_ptr),
            .audit => exit_code = try cmd_audit.runAudit(io, gpa, rest, stdout, tr_ptr),
            .@"test" => exit_code = try cmd_test_dev.runTest(io, gpa, rest, stdout, tr_ptr),
            .render => exit_code = try cmd_test_dev.runRender(io, gpa, rest, stdout, tr_ptr),
            .build => exit_code = try cmd_build.runBuild(io, gpa, rest, stdout, tr_ptr),
            .run => exit_code = try cmd_run.runWasm(io, gpa, rest, stdout, tr_ptr),
            .shake => exit_code = try cmd_shake.runShake(io, gpa, rest, stdout, tr_ptr),
            .lock => exit_code = try cmd_lock.runLock(io, gpa, rest, stdout, tr_ptr),
            .dev => exit_code = try cmd_test_dev.runDev(io, gpa, rest, stdout),
            .verify => exit_code = try cmd_fmt_check.runVerify(io, gpa, rest, stdout, tr_ptr),
            .vqa => exit_code = try cmd_vqa.runVqa(io, gpa, rest, stdout, tr_ptr),
            .lsp => {
                if (cli_args.hasHelpFlag(rest)) {
                    try cli_args.printSubcommandHelp(stdout, .lsp);
                } else {
                    var lsp_ctx: LspConfigCtx = .{ .io = io };
                    try lsp.runWithOptions(io, gpa, &loadLspVerifyOptions, @ptrCast(&lsp_ctx));
                }
            },
            .trace => exit_code = try cmd_fmt_check.runTrace(io, gpa, rest, stdout),
            .guide => exit_code = try cmd_guide.runGuide(gpa, rest, stdout),
        }
    } else if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        try stdout.writeAll("hull 0.17.0\n");
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try printUsage(stdout);
    } else {
        try stdout.print("error[E_CLI_UNKNOWN]: unknown subcommand `{s}`\n", .{cmd});
        try printUsage(stdout);
        exit_code = 1;
    }

    if (tracing_on) {
        try tracer.analyze(base_gpa);
        if (debug_mode) {
            if (json_mode or std.mem.eql(u8, cmd, "lsp")) {
                var err_buf: [8192]u8 = undefined;
                var err_writer: Io.File.Writer = .initStreaming(.stderr(), io, &err_buf);
                try tracer.writeHumanReport(&err_writer.interface);
                try err_writer.interface.flush();
            } else {
                try tracer.writeHumanReport(stdout);
            }
        }
        if (trace_path) |tp| {
            const json_bytes = try tracer.toChromeTraceJsonAlloc(base_gpa);
            defer base_gpa.free(json_bytes);
            try sys.writeFile(io, tp, json_bytes);
        }
    }

    try stdout.flush();
    if (exit_code != 0) std.process.exit(exit_code);
}

pub fn printUsage(w: anytype) !void {
    try w.writeAll(
        \\hull 0.17.0 — deterministic SoA, Wasm 2.0/SIMD128, WebGPU/Metal & simulation engine compiler
        \\
        \\Usage:
        \\  hull fmt [--check|--write] [--debug] [--trace=f.json] <file.hull...>
        \\  hull check [--budget] [--layout] [--wgsl] [--no-expand] [--rust-out=<path>] [--capacities-from=<.config.hull>] [--json] [--fix] [--debug] [--trace=f.json] <file.hull...|path.wgsl|dir>
        \\  hull audit [--json] [--fix] [--seal=pure|ui|charts|full] [--debug] [--trace=f.json] <file.hull...>
        \\  hull test [--headless] [--parallel] [--json] [--debug] <file.hull...>
        \\  hull render <file.hull> [--svg[=<out.svg>]] [--a11y-json] [--dark] [--width=1280] [--height=800]
        \\  hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|arm64|x64|sim|rust] [--keep=<fn1,fn2,...>] [--no-simd] [--strip-columns] [--capacities-from=<.config.hull>] [--debug] [--trace=f.json]
        \\  hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--tune] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--rollback-check=<reset:step:ticks:depth>] [--reset-leak-check=<reset:step>] [--capacities-from=<.config.hull>] [--json]
        \\  hull shake <in.wasm> --keep=<fn1,fn2,...> --out=<out.wasm> [--dts=<out.d.ts>] [--trace-call=<fn(args)>...] [--strip-custom] [--json]
        \\  hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>
        \\  hull dev <file.hull> [--port=4173] [--host=127.0.0.1]
        \\  hull verify [--debug] <file.hull...>
        \\  hull vqa [--json] [--expect-motion] [--keyframes] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--sheet-max-width=<px>] [--raw=<w>x<h>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]
        \\  hull lsp
        \\  hull trace diff <baseline.json> <current.json>
        \\  hull guide [overview|list|<topic>] [--json]
        \\
        \\Run `hull guide` for a compact cold-start reference, or `hull guide list` for offline topic cards.
        \\
    );
}

pub fn isGlobalFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--debug") or std.mem.startsWith(u8, arg, "--trace=");
}

test {
    _ = @import("config_loader.zig");
    _ = @import("module_loader.zig");
    _ = @import("cmd_fmt_check.zig");
    _ = @import("check_fix.zig");
    _ = @import("tests_check_fix_perf.zig");
    _ = @import("cmd_budget.zig");
    _ = @import("cmd_audit.zig");
    _ = @import("tests_audit_fix.zig");
    _ = @import("cmd_build.zig");
    _ = @import("tests_build_cli.zig");
    _ = @import("cmd_test_dev.zig");
    _ = @import("tests_agent_dx.zig");
    _ = @import("cmd_vqa.zig");
    _ = @import("tests_vqa.zig");
    _ = @import("tests_wave1e.zig");
    _ = @import("tests_shared_fn_cli.zig");
    _ = @import("tests_compute_fn_cli.zig");
    _ = @import("tests_compute_grid_cli.zig");
    _ = @import("tests_rust_cli.zig");
    _ = @import("tests_native_parity.zig");
    _ = @import("tests_run_cli.zig");
    _ = @import("tests_shake_cli.zig");
    _ = @import("tests_guide_cli.zig");
    _ = @import("tests_rng_parity.zig");
    _ = @import("tests_math_f16_parity.zig");
    _ = @import("tests_diff_parity.zig");
    _ = @import("tests_tune_cli.zig");
    _ = @import("tests_aosoa_cli.zig");
    _ = @import("tests_wgsl_expand_cli.zig");
    _ = @import("tests_wgsl_expand_enables.zig");
}
