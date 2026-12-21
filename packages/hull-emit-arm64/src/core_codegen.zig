//! Pure Layer 1 Slab Core -> AArch64 (ARM64) native compiler & Mach-O emitter.
//! Compiles multi-function Slab Core ASTs (recursion, locals, control flow, full ALU)
//! directly into register-allocated AAPCS64 machine code + macOS Mach-O binaries.
//! Zero LLVM, zero clang, zero zig cc, zero external linker.

const std = @import("std");
const ast = @import("core_ast.zig");
const enc = @import("arm64_enc.zig");
const macho = @import("macho_enc.zig");
const emit_fn = @import("core_emit_fn.zig");
const rt_mod = @import("core_runtime.zig");

const Label = enc.Label;
const Assembler = enc.Assembler;

pub const CoreCall = struct {
    fn_name: []const u8,
    args: []const i64 = &.{},
    /// Optional read-only byte slice embedded in `__TEXT,__const`, passed as `(ptr, len)` in `(X0, X1)`.
    const_slice: ?[]const u8 = null,
    /// When true, opens `argv[1]` via Darwin `SYS_open`, reads it into a `SYS_mmap` input buffer
    /// (`in_buf_size`, defaulting to 262,144 B) via `SYS_read`, closes the fd via `SYS_close`,
    /// and passes `(in_ptr, bytes_read)` in `(X0, X1)`. Exits 2 if `argc < 2`, 3 if open fails.
    read_cli_file: bool = false,
    /// Input buffer capacity in bytes for `read_cli_file` (page-aligned; 0 defaults to 262,144 B).
    in_buf_size: usize = 0,
    /// Optional writable anonymous RW output buffer size (allocated via macOS `SYS_mmap`,
    /// page-aligned to >= 16 KiB), passed as `out_ptr` in `X2` (or `X0` without input slice).
    out_buf_size: usize = 0,
    /// When true (requires `out_buf_size > 0` and `bench_iters <= 1`), writes the exact `out_len`
    /// bytes returned in `X0` from `out_ptr` directly to stdout via Darwin `SYS_write`.
    print_out_buf: bool = false,
    /// When true (requires `print_out_buf` and `bench_iters <= 1`), uses the sign of the returned
    /// `i64` as the UNIX exit code: `ret >= 0` writes `ret` bytes and exits `0`; `ret < 0` writes
    /// `-ret` bytes and exits `1`.
    exit_code_from_sign: bool = false,
    /// When > 1, runs a `CNTVCT_EL0`-timed loop of `bench_iters` calls and prints `<result>\n<elapsed_ns>\n`.
    bench_iters: u64 = 0,
};

pub const CoreEmitOptions = struct {
    /// Entry calls executed sequentially by `_start`, printing each `i64` result + `\n`
    /// (or raw `out_buf[0..out_len]` when `print_out_buf` is set).
    /// When empty, invokes `main()` with 0 arguments.
    calls: []const CoreCall = &.{},
    /// Force all locals/params to spill to FP/SP stack slots (tests stack-frame LDR/STR paths).
    force_stack_locals: bool = false,
};

pub const CodegenError = ast.ParseError || enc.EncodeError || macho.EmitError || error{
    UnknownFunction,
    ArityMismatch,
    UndefinedVariable,
    TooManyArguments,
    TooManyLocals,
    EmptyModule,
    MissingOutputBuffer,
    InvalidBenchPrintMode,
    ConflictingInputMode,
};

/// Parses Slab Core source and compiles it directly into a standalone macOS ARM64 Mach-O binary.
pub fn compileCoreToMachO(gpa: std.mem.Allocator, source: []const u8, opts: CoreEmitOptions) CodegenError![]u8 {
    var mod = try ast.parseCoreModule(gpa, source);
    defer mod.deinit(gpa);
    return compileModuleToMachO(gpa, &mod, opts);
}

/// Compiles a parsed `CoreModule` directly into a standalone macOS ARM64 Mach-O binary.
pub fn compileModuleToMachO(gpa: std.mem.Allocator, mod: *const ast.CoreModule, opts: CoreEmitOptions) CodegenError![]u8 {
    if (mod.funcs.items.len == 0) return error.EmptyModule;

    var a = Assembler.init(gpa);
    defer a.deinit();

    const fn_labels = try gpa.alloc(Label, mod.funcs.items.len);
    defer gpa.free(fn_labels);
    for (fn_labels) |*lbl| lbl.* = try a.newLabel();

    const default_calls = [_]CoreCall{.{ .fn_name = "main", .args = &.{} }};
    const calls = if (opts.calls.len > 0) opts.calls else &default_calls;

    var const_pool: std.ArrayList(u8) = .empty;
    defer const_pool.deinit(gpa);

    var need_write_i64 = false;
    var need_mmap = false;
    var need_write_buf = false;
    var need_read_cli_file = false;
    for (calls) |c| {
        const fi = mod.findFunc(c.fn_name) orelse return error.UnknownFunction;
        if (c.read_cli_file and c.const_slice != null) return error.ConflictingInputMode;
        if (c.print_out_buf and c.out_buf_size == 0) return error.MissingOutputBuffer;
        if (c.print_out_buf and c.bench_iters > 1) return error.InvalidBenchPrintMode;
        if (c.exit_code_from_sign and (!c.print_out_buf or c.bench_iters > 1)) return error.InvalidBenchPrintMode;
        const has_in_slice = c.const_slice != null or c.read_cli_file;
        const total_args = c.args.len +
            @as(usize, if (has_in_slice) 2 else 0) +
            @as(usize, if (c.out_buf_size > 0) 1 else 0);
        if (total_args != mod.funcs.items[fi].params_len) return error.ArityMismatch;
        if (total_args > 8) return error.TooManyArguments;
        if (c.out_buf_size > 0 or c.read_cli_file) need_mmap = true;
        if (c.read_cli_file) need_read_cli_file = true;
        if (c.print_out_buf) need_write_buf = true else need_write_i64 = true;
    }

    const rt: rt_mod.RuntimeLabels = .{
        .write_i64 = if (need_write_i64) try a.newLabel() else null,
        .mmap = if (need_mmap) try a.newLabel() else null,
        .write_buf = if (need_write_buf) try a.newLabel() else null,
        .read_cli_file = if (need_read_cli_file) try a.newLabel() else null,
    };

    // --- Entry Point (`_start`, offset 0 in __text) ---
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.addImm(.fp, .sp_zr, 0);
    if (need_read_cli_file) {
        // Under LC_MAIN, Darwin dyld passes main(argc, argv) in (X0, X1).
        try a.movReg(.x26, .x0);
        try a.movReg(.x27, .x1);
    }
    for (calls) |c| {
        const fi = mod.findFunc(c.fn_name).?;
        const slice_off: ?u32 = if (c.const_slice) |sl| blk: {
            const rem = const_pool.items.len % 8;
            if (rem != 0) try const_pool.appendNTimes(gpa, 0, 8 - rem);
            const off: u32 = @intCast(const_pool.items.len);
            try const_pool.appendSlice(gpa, sl);
            break :blk off;
        } else null;
        try rt_mod.emitEntryCall(&a, c, fn_labels[fi], slice_off, rt);
    }
    try a.movz(.x0, 0, 0);
    try a.movz(.x16, 1, 0); // Darwin SYS_exit(0)
    try a.svcDarwin();
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    for (mod.funcs.items, 0..) |func, fi| {
        a.bind(fn_labels[fi]);
        try emitFunction(gpa, &a, mod, fn_labels, &func, opts.force_stack_locals);
    }

    try rt_mod.emitHelpers(&a, rt);
    try a.patchBranches();
    if (a.const_fixups.items.len > 0) {
        if (const_pool.items.len == 0) try const_pool.append(gpa, 0);
        const const_rel_from_text: u32 = @intCast(macho.alignUp(a.code.items.len, 8));
        try a.patchConstRefs(const_rel_from_text);
    }
    return macho.emitMachOExecutable(gpa, a.code.items, const_pool.items, 0);
}

const FnAnalysis = struct {
    has_calls: bool = false,
    max_call_temps: usize = 0,
    max_expr_depth: usize = 0,
};

fn analyzeExpr(mod: *const ast.CoreModule, eid: u32, out: *FnAnalysis) struct { call_t: usize, depth: usize } {
    return switch (mod.exprs.items[eid]) {
        .int_lit, .ident => .{ .call_t = 0, .depth = 0 },
        .unary => |u| analyzeExpr(mod, u.operand, out),
        .binary => |b| {
            const l = analyzeExpr(mod, b.lhs, out);
            const r = analyzeExpr(mod, b.rhs, out);
            const is_sc = b.op == .log_and or b.op == .log_or;
            const ct = if (!is_sc and emit_fn.exprHasCall(mod, b.rhs)) @max(l.call_t, 1 + r.call_t) else @max(l.call_t, r.call_t);
            const dp = if (is_sc) @max(l.depth, r.depth) else @max(l.depth, 1 + r.depth);
            out.max_call_temps = @max(out.max_call_temps, ct);
            out.max_expr_depth = @max(out.max_expr_depth, dp);
            return .{ .call_t = ct, .depth = dp };
        },
        .call => |c| {
            if (emit_fn.isMemIntrinsic(c.callee)) {
                var max_ct: usize = 0;
                var max_dp: usize = 1;
                for (mod.arg_lists.items[c.args_start..][0..c.args_len], 0..) |aid, i| {
                    const sub = analyzeExpr(mod, aid, out);
                    max_ct = @max(max_ct, if (i > 0 and emit_fn.exprHasCall(mod, aid)) i + sub.call_t else sub.call_t);
                    max_dp = @max(max_dp, i + sub.depth);
                }
                out.max_call_temps = @max(out.max_call_temps, max_ct);
                out.max_expr_depth = @max(out.max_expr_depth, max_dp);
                return .{ .call_t = max_ct, .depth = max_dp };
            }
            out.has_calls = true;
            var max_ct: usize = if (c.args_len > 1) c.args_len - 1 else 0;
            var max_dp: usize = 1;
            for (mod.arg_lists.items[c.args_start..][0..c.args_len], 0..) |aid, i| {
                const sub = analyzeExpr(mod, aid, out);
                max_ct = @max(max_ct, i + sub.call_t);
                max_dp = @max(max_dp, sub.depth);
            }
            out.max_call_temps = @max(out.max_call_temps, max_ct);
            out.max_expr_depth = @max(out.max_expr_depth, max_dp);
            return .{ .call_t = max_ct, .depth = max_dp };
        },
    };
}

fn collectLocals(
    gpa: std.mem.Allocator,
    mod: *const ast.CoreModule,
    blk: ast.BlockSpan,
    names: *std.ArrayList([]const u8),
    analysis: *FnAnalysis,
) CodegenError!void {
    for (mod.stmt_lists.items[blk.start..][0..blk.len]) |sid| {
        switch (mod.stmts.items[sid]) {
            .let_decl => |ld| {
                _ = analyzeExpr(mod, ld.init, analysis);
                var exists = false;
                for (names.items) |n| if (std.mem.eql(u8, n, ld.name)) {
                    exists = true;
                    break;
                };
                if (!exists) try names.append(gpa, ld.name);
            },
            .assign => |as| _ = analyzeExpr(mod, as.value, analysis),
            .if_stmt => |is| {
                _ = analyzeExpr(mod, is.cond, analysis);
                try collectLocals(gpa, mod, is.then_blk, names, analysis);
                try collectLocals(gpa, mod, is.else_blk, names, analysis);
            },
            .while_stmt => |ws| {
                _ = analyzeExpr(mod, ws.cond, analysis);
                try collectLocals(gpa, mod, ws.body, names, analysis);
            },
            .return_stmt => |e| _ = analyzeExpr(mod, e, analysis),
            .expr_stmt => |e| _ = analyzeExpr(mod, e, analysis),
        }
    }
}

fn emitFunction(
    gpa: std.mem.Allocator,
    a: *Assembler,
    mod: *const ast.CoreModule,
    fn_labels: []const Label,
    func: *const ast.FnDecl,
    force_stack_locals: bool,
) CodegenError!void {
    if (func.params_len > 8) return error.TooManyArguments;

    var local_names: std.ArrayList([]const u8) = .empty;
    defer local_names.deinit(gpa);
    for (mod.params.items[func.params_start..][0..func.params_len]) |pname| {
        try local_names.append(gpa, pname);
    }

    var analysis: FnAnalysis = .{};
    try collectLocals(gpa, mod, func.body, &local_names, &analysis);
    if (local_names.items.len > 256) return error.TooManyLocals;

    const leaf_fast = !analysis.has_calls and !force_stack_locals and
        local_names.items.len <= emit_fn.LEAF_LOCAL_REGS.len and
        analysis.max_expr_depth <= emit_fn.LEAF_SCRATCH_REGS.len;

    const bindings = try gpa.alloc(emit_fn.LocalBinding, local_names.items.len);
    defer gpa.free(bindings);

    var callee_reg_used: usize = 0;
    var call_temp_base: usize = 0;
    var call_temp_regs: usize = 0;
    var spilled_locals: u32 = 0;

    if (leaf_fast) {
        for (local_names.items, 0..) |name, i| {
            bindings[i] = .{ .name = name, .loc = .{ .reg = emit_fn.LEAF_LOCAL_REGS[i] } };
        }
    } else {
        const reserve_ct: usize = @min(analysis.max_call_temps, 4);
        const max_reg_locals: usize = if (force_stack_locals) 0 else emit_fn.CALLEE_REGS.len - reserve_ct;
        const reg_locals: usize = @min(local_names.items.len, max_reg_locals);
        for (local_names.items, 0..) |name, i| {
            if (i < reg_locals) {
                bindings[i] = .{ .name = name, .loc = .{ .reg = emit_fn.CALLEE_REGS[i] } };
            } else {
                bindings[i] = .{ .name = name, .loc = .{ .stack = spilled_locals } };
                spilled_locals += 1;
            }
        }
        call_temp_base = reg_locals;
        call_temp_regs = @min(analysis.max_call_temps, emit_fn.CALLEE_REGS.len - reg_locals);
        callee_reg_used = reg_locals + call_temp_regs;
    }

    const extra_call_spills: usize = if (analysis.max_call_temps > call_temp_regs) analysis.max_call_temps - call_temp_regs else 0;
    const extra_expr_spills: usize = if (!leaf_fast and analysis.max_expr_depth > emit_fn.FRAME_SCRATCH_REGS.len)
        analysis.max_expr_depth - emit_fn.FRAME_SCRATCH_REGS.len
    else
        0;
    const total_stack_slots: u32 = spilled_locals + @as(u32, @intCast(extra_call_spills + extra_expr_spills));
    const callee_pairs: usize = (callee_reg_used + 1) / 2;
    const callee_bytes: u32 = @intCast(callee_pairs * 16);
    const body_bytes: u32 = @intCast(macho.alignUp(@as(u64, callee_bytes) + @as(u64, total_stack_slots) * 8, 16));

    const epilogue = try a.newLabel();
    var cg: emit_fn.FnCodegen = .{
        .a = a,
        .mod = mod,
        .fn_labels = fn_labels,
        .bindings = bindings,
        .leaf_fast = leaf_fast,
        .call_temp_base = call_temp_base,
        .call_temp_regs = call_temp_regs,
        .temp_slot_base = spilled_locals,
        .body_bytes = body_bytes,
        .epilogue = epilogue,
    };

    if (!leaf_fast) {
        try a.stpPre64(.fp, .lr, .sp_zr, -16);
        try a.addImm(.fp, .sp_zr, 0);
        if (body_bytes > 0) try emitSubSp(a, body_bytes);
        for (0..callee_pairs) |p| {
            try a.stpOff64(emit_fn.CALLEE_REGS[2 * p], emit_fn.CALLEE_REGS[2 * p + 1], .sp_zr, @intCast(p * 16));
        }
    }
    for (0..func.params_len) |pi| try cg.storeLoc(bindings[pi].loc, @enumFromInt(pi));

    try cg.emitBlock(func.body);
    try a.movz(.x0, 0, 0);

    a.bind(epilogue);
    if (!leaf_fast) {
        for (0..callee_pairs) |p| {
            try a.ldpOff64(emit_fn.CALLEE_REGS[2 * p], emit_fn.CALLEE_REGS[2 * p + 1], .sp_zr, @intCast(p * 16));
        }
        if (body_bytes > 0) try emitAddSp(a, body_bytes);
        try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    }
    try a.ret();
}

fn emitSubSp(a: *Assembler, bytes: u32) enc.EncodeError!void {
    if (bytes <= 4095) {
        try a.subImm(.sp_zr, .sp_zr, @intCast(bytes));
    } else {
        try a.movImm64(.x16, bytes);
        try a.subSpExt(.x16);
    }
}

fn emitAddSp(a: *Assembler, bytes: u32) enc.EncodeError!void {
    if (bytes <= 4095) {
        try a.addImm(.sp_zr, .sp_zr, @intCast(bytes));
    } else {
        try a.movImm64(.x16, bytes);
        try a.addSpExt(.x16);
    }
}
