//! Shared CLI argument ergonomics (`cli_args.zig`):
//! - Subcommand `--help` / `-h` detection and concise per-verb usage output.
//! - Space-separated `--flag val` normalization into canonical `--flag=val` form
//!   with fail-closed `E_CLI_ARGS` diagnostics when a required value is missing.

const std = @import("std");
const cli = @import("main.zig");
const json_out = @import("json_out.zig");

pub const NormalizedArgs = struct {
    items: [][]const u8,
    owned_strs: [][]u8,

    pub fn deinit(self: *NormalizedArgs, gpa: std.mem.Allocator) void {
        for (self.owned_strs) |s| gpa.free(s);
        gpa.free(self.owned_strs);
        gpa.free(self.items);
        self.* = undefined;
    }
};

pub const NormalizeResult = union(enum) {
    ok: NormalizedArgs,
    missing_value: []const u8,
};

pub fn hasHelpFlag(args: []const []const u8) bool {
    for (args) |a| {
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return true;
    }
    return false;
}

fn isValueFlag(arg: []const u8, value_flags: []const []const u8) bool {
    if (std.mem.eql(u8, arg, "--trace")) return true;
    for (value_flags) |vf| {
        if (std.mem.eql(u8, arg, vf)) return true;
    }
    return false;
}

fn looksLikeFlagNotValue(next: []const u8) bool {
    if (next.len == 0) return true;
    if (std.mem.startsWith(u8, next, "--")) return true;
    if (std.mem.eql(u8, next, "-h") or std.mem.eql(u8, next, "-w") or std.mem.eql(u8, next, "-V")) return true;
    return false;
}

/// Normalizes space-separated `--flag val` pairs (for flags listed in `value_flags`
/// plus universal `--trace`) into canonical `--flag=val` strings.
pub fn normalizeArgs(
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    value_flags: []const []const u8,
) std.mem.Allocator.Error!NormalizeResult {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(gpa);
    var owned: std.ArrayList([]u8) = .empty;
    errdefer {
        for (owned.items) |s| gpa.free(s);
        owned.deinit(gpa);
    }

    var i: usize = 0;
    while (i < raw_args.len) {
        const a = raw_args[i];
        if (isValueFlag(a, value_flags)) {
            if (i + 1 >= raw_args.len or looksLikeFlagNotValue(raw_args[i + 1])) {
                for (owned.items) |s| gpa.free(s);
                owned.deinit(gpa);
                out.deinit(gpa);
                return .{ .missing_value = a };
            }
            const joined = try std.fmt.allocPrint(gpa, "{s}={s}", .{ a, raw_args[i + 1] });
            errdefer gpa.free(joined);
            try owned.append(gpa, joined);
            try out.append(gpa, joined);
            i += 2;
            continue;
        }
        try out.append(gpa, a);
        i += 1;
    }

    const owned_slice = try owned.toOwnedSlice(gpa);
    errdefer {
        for (owned_slice) |s| gpa.free(s);
        gpa.free(owned_slice);
    }
    const items_slice = try out.toOwnedSlice(gpa);
    return .{ .ok = .{ .items = items_slice, .owned_strs = owned_slice } };
}

pub fn writeMissingValueError(w: anytype, json_mode: bool, flag: []const u8, cmd_name: []const u8) !void {
    var msg_buf: [160]u8 = undefined;
    const msg = std.fmt.bufPrint(&msg_buf, "`{s}` requires a value", .{flag}) catch "flag requires a value";
    var tip_buf: [220]u8 = undefined;
    const tip = std.fmt.bufPrint(
        &tip_buf,
        "Pass `{s}=<value>` or `{s} <value>`. Run `hull {s} --help` for usage.",
        .{ flag, flag, cmd_name },
    ) catch "Pass a value after the flag.";
    try json_out.writeCliError(w, json_mode, "E_CLI_ARGS", "", 1, 1, msg, tip);
}

pub fn printSubcommandHelp(w: anytype, verb: cli.CliVerb) !void {
    const usage: []const u8 = switch (verb) {
        .fmt =>
            \\Usage: hull fmt [--check|--write|-w] [--json] [--debug] [--trace=<f.json>] <file.hull...>
            \\Canonical formatter (zero config knobs; 80-col layout, sorted unordered sets).
            \\
        ,
        .check =>
            \\Usage: hull check [--budget] [--layout] [--wgsl] [--no-expand] [--rust-out=<path>] [--capacities-from=<.config.hull>] [--json] [--fix] [--debug] [--trace=<f.json>] <file.hull...|path.wgsl|dir>
            \\Verifies `.hull` modules (parser, IR, preventer, prover, budgets, layers) or static-checks `.wgsl` shaders with automatic `// @hull-structs` expansion.
            \\
        ,
        .audit =>
            \\Usage: hull audit [--json] [--fix] [--seal=pure|ui|charts|full] [--debug] [--trace=<f.json>] <file.hull...>
            \\Runs the 5-gate release audit (fmt, verify, budget, 3-viewport layout, capability seal).
            \\
        ,
        .@"test" =>
            \\Usage: hull test [--headless] [--parallel] [--json] [--debug] [--trace=<f.json>] <file.hull...>
            \\Runs inline `test` blocks in-process (or headless suite with `--headless`).
            \\
        ,
        .render =>
            \\Usage: hull render <file.hull> [--svg[=<out.svg>]] [--a11y-json] [--dark] [--width=1280] [--height=800] [--debug] [--trace=<f.json>]
            \\Renders declarative views to deterministic SVG and accessibility JSON.
            \\
        ,
        .build =>
            \\Usage: hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|arm64|x64|sim|rust] [--keep=<fn1,fn2,...>] [--no-simd] [--strip-columns] [--capacities-from=<.config.hull>] [--debug] [--trace=<f.json>]
            \\Compiles `.hull` modules to Wasm 2.0/SIMD128, WebGPU/Metal, native binaries, Rust, or sim codecs.
            \\
        ,
        .run =>
            \\Usage: hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--tune] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--rollback-check=<reset:step:ticks:depth>] [--reset-leak-check=<reset:step>] [--capacities-from=<.config.hull>] [--json] [--debug] [--trace=<f.json>]
            \\Executes `.hull` or `.wasm` in the built-in zero-dep Wasm 2.0 + SIMD128 register VM.
            \\
        ,
        .shake =>
            \\Usage: hull shake <in.wasm> --keep=<fn1,fn2,...> --out=<out.wasm> [--dts=<out.d.ts>] [--trace-call=<fn(args)>...] [--strip-custom] [--json] [--debug] [--trace=<f.json>]
            \\Tree-shakes standalone Wasm 2.0/SIMD128 binaries with optional VM trace-guided parity verification.
            \\
        ,
        .lock =>
            \\Usage: hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] [--debug] [--trace=<f.json>] <file.hull...>
            \\Generates or verifies capability-sealed BLAKE3 `hull.lock` manifests.
            \\
        ,
        .dev =>
            \\Usage: hull dev <file.hull> [--port=4173] [--host=127.0.0.1] [--debug] [--trace=<f.json>]
            \\Runs the stat-verified live HMR dev server.
            \\
        ,
        .verify =>
            \\Usage: hull verify [--debug] [--trace=<f.json>] <file.hull...>
            \\Runs check, inline tests, and 1,000-step SoA vs reference AST differential verification.
            \\
        ,
        .vqa =>
            \\Usage: hull vqa [--json] [--expect-motion] [--keyframes] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--sheet-max-width=<px>] [--raw=<w>x<h>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]
            \\Runs offline visual QA metrics, contact sheets, and diff heatmaps.
            \\
        ,
        .lsp =>
            \\Usage: hull lsp
            \\Runs the Hull Language Server over stdio.
            \\
        ,
        .trace =>
            \\Usage: hull trace diff <baseline.json> <current.json>
            \\Compares compiler pass waterfalls between two Chrome Trace JSON files.
            \\
        ,
        .guide =>
            \\Usage: hull guide [overview|list|<topic>] [--json]
            \\Prints compact offline reference cards embedded directly in the `hull` binary.
            \\
    };
    try w.writeAll(usage);
    try w.writeAll("Note: value flags accept both `--flag=val` and `--flag val`.\n");
}
