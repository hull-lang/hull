//! Pure Layer 1 M96 True Bare-Metal Apple Silicon Self-Hosting Fixed-Point Proof
//! (`slab-arm64-macho-v3`: `gen1` -> `gen2` -> `gen3`, `sha256(gen2) === sha256(gen3)`).
//! Compiles `core_macho_v3_emit_src.SLAB_MACHO_V3_CORE_SOURCE` into Stage 1 (`gen1`),
//! which compiles the exact same Slab Core source into `gen2`, which compiles the exact
//! same Slab Core source into `gen3`, proving exact byte-for-byte self-hosting fixed point
//! with ZERO C compiler, ZERO LLVM, ZERO Zig, ZERO linker, and ZERO `.dylib`.

const std = @import("std");
const ast = @import("core_ast.zig");
const cg = @import("core_codegen.zig");
const mp = @import("core_macho_proof.zig");
const mp2 = @import("core_macho_v2_proof.zig");
const emit_src = @import("core_macho_v3_emit_src.zig");

pub const SLAB_MACHO_V3_CORE_SOURCE = emit_src.SLAB_MACHO_V3_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 1_048_576;
pub const CHILD_MACHO_SIZE: usize = 16_400;

pub const inspectMachO = mp.inspectMachO;
pub const parseOtoolDisasm = mp2.parseOtoolDisasm;
pub const FIB_REC_20_SOURCE = mp2.FIB_REC_20_SOURCE;
pub const ACK_3_4_SOURCE = mp2.ACK_3_4_SOURCE;
pub const SUM_SQUARES_100_SOURCE = mp2.SUM_SQUARES_100_SOURCE;

/// Compiles `SLAB_MACHO_V3_CORE_SOURCE` via Stage 0 (`core_codegen`) into Stage 1 (`gen1`),
/// a standalone zero-dylib Apple Silicon ARM64 Mach-O CLI compiler.
pub fn compileNativeMachoV3CliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_MACHO_V3_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_v3_to_macho",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const LocalAudit = struct {
    fn_count: usize,
    max_locals: usize,
    max_locals_fn: []const u8,
};

fn collectBlockLocals(
    gpa: std.mem.Allocator,
    mod: *const ast.CoreModule,
    blk: ast.BlockSpan,
    names: *std.ArrayList([]const u8),
) !void {
    for (mod.stmt_lists.items[blk.start..][0..blk.len]) |sid| {
        switch (mod.stmts.items[sid]) {
            .let_decl => |ld| {
                var exists = false;
                for (names.items) |n| if (std.mem.eql(u8, n, ld.name)) {
                    exists = true;
                    break;
                };
                if (!exists) try names.append(gpa, ld.name);
            },
            .if_stmt => |is| {
                try collectBlockLocals(gpa, mod, is.then_blk, names);
                try collectBlockLocals(gpa, mod, is.else_blk, names);
            },
            .while_stmt => |ws| try collectBlockLocals(gpa, mod, ws.body, names),
            .assign, .return_stmt, .expr_stmt => {},
        }
    }
}

/// Audits every function in `source` to guarantee its total `params + unique locals` fits
/// inside the 10 AAPCS64 callee-saved register slots (`X19..X28`) with zero silent aliasing.
pub fn auditMaxLocalsPerFn(gpa: std.mem.Allocator, source: []const u8, max_allowed: usize) !LocalAudit {
    var mod = try ast.parseCoreModule(gpa, source);
    defer mod.deinit(gpa);

    var max_locals: usize = 0;
    var max_name: []const u8 = "";
    for (mod.funcs.items) |func| {
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(gpa);
        for (mod.params.items[func.params_start..][0..func.params_len]) |p| {
            try names.append(gpa, p);
        }
        try collectBlockLocals(gpa, &mod, func.body, &names);
        if (names.items.len > max_locals) {
            max_locals = names.items.len;
            max_name = func.name;
        }
        if (names.items.len > max_allowed) {
            std.debug.print("Function '{s}' has {d} locals (max {d})\n", .{ func.name, names.items.len, max_allowed });
            return error.TooManyRegisterLocals;
        }
    }
    return .{
        .fn_count = mod.funcs.items.len,
        .max_locals = max_locals,
        .max_locals_fn = max_name,
    };
}

/// Computes lowercase 64-character SHA-256 hex digest of `bytes`.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub const LatencyStats = struct {
    p50_ms: f64,
    mean_ms: f64,
    min_ms: f64,
    max_ms: f64,
};

pub fn computeLatencyStats(samples_ms: []f64) LatencyStats {
    std.mem.sort(f64, samples_ms, {}, std.sort.asc(f64));
    var sum: f64 = 0;
    for (samples_ms) |v| sum += v;
    const mid = samples_ms.len / 2;
    const p50 = if (samples_ms.len % 2 == 1)
        samples_ms[mid]
    else
        (samples_ms[mid - 1] + samples_ms[mid]) / 2.0;
    return .{
        .p50_ms = p50,
        .mean_ms = sum / @as(f64, @floatFromInt(samples_ms.len)),
        .min_ms = samples_ms[0],
        .max_ms = samples_ms[samples_ms.len - 1],
    };
}
