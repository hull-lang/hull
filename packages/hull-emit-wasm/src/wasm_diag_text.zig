//! Message and fix-hint text for `CompileError` diagnostics (`E_WASM_COMPILE`).
//! Pure Layer 1: imports ONLY `std`, `hull_ir`, and `wasm_compile_ctx.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const ctx_mod = @import("wasm_compile_ctx.zig");
const CompileError = ctx_mod.CompileError;
const CompileDiag = ctx_mod.CompileDiag;
const lexer = syntax.lexer;

pub fn populateDiag(
    diag: *CompileDiag,
    err: CompileError,
    source: []const u8,
    tokens: *const lexer.TokenList,
    func_name: []const u8,
    tok_idx: usize,
) void {
    const len = tokens.len;
    const idx = if (len == 0) 0 else @min(tok_idx, len - 1);
    const byte_off: u32 = if (len > 0) tokens.items(.start)[idx] else 0;
    const lc = lexer.lineCol(source, byte_off);
    const raw = if (len > 0) lexer.sliceOf(source, tokens, idx) else "";
    diag.* = .{
        .err = err, .func_name = func_name, .tok_idx = idx, .byte_offset = byte_off,
        .line = lc.line, .col = lc.col, .token_text = if (raw.len > 0) raw else "<eof>",
        .message = errorMessage(err), .hint = errorHint(err),
    };
}

pub fn errorMessage(err: CompileError) []const u8 {
    return switch (err) {
        error.InvalidSyntax => "invalid or unsupported syntax in Wasm function body",
        error.UnknownIdentifier => "unknown identifier",
        error.UnknownFunction => "unknown function call",
        error.UnknownColumn => "unknown table column",
        error.InvalidAssignTarget => "invalid assignment target",
        error.InvalidLiteral => "invalid or out-of-range numeric literal",
        error.TypeMismatch => "type mismatch",
        error.ArityMismatch => "wrong number of arguments",
        error.DuplicateFunction => "duplicate function or action name",
        error.ReservedFunctionName => "function name 'memory' is reserved in Wasm",
        error.BuiltinShadowing => "function name shadows a Hull Wasm builtin",
        error.UnsupportedWgsl => "construct has no exact WGSL equivalent",
        error.GpuOnlyTable => ir.gpu_only.MESSAGE,
        error.AtomicTarget => "`atomic_add` needs an indexed u32 or i32 table column inside a `@compute fn`",
        error.UnsupportedEmitDispatch => "`emit` and `dispatch` are not supported in `--target=wasm`",
        error.NonExhaustiveMatch => "match expression is not exhaustive",
        error.HandleCapacityExceeded => "table capacity exceeds 16-bit Handle(T) maximum (65534 slots)",
        error.UnknownKeepExport => "requested `--keep` export does not exist in this module",
        error.TuneIneligible => "`@tune` function has no eligible row-independent SIMD store loop",
        error.InvalidLayout => "invalid `@layout(aosoa4)` table declaration or GPU usage",
        error.CompileFailed => "Wasm compilation failed",
        error.OutOfMemory => "out of memory",
    };
}

/// One concrete next step for each compile error. The CLI prints it as `tip:`.
pub fn errorHint(err: CompileError) []const u8 {
    return switch (err) {
        error.InvalidSyntax => "Use `let`, assignment, `if`, `for`, `while`, `return`, or a call; both arms of an `if` expression need `{ value }`.",
        error.UnknownIdentifier => "Declare the name with `let`, add it as a parameter, or correct its spelling.",
        error.UnknownFunction => "Declare the function in this file or call a Hull math builtin (`sqrt`, `clamp`, `mix`, ...).",
        error.UnknownColumn => "Use a column that the `hull` table declares, or `len`, `cap`, or `order`.",
        error.InvalidAssignTarget => "Assign to a `let mut` local or to a table column such as `t.col[i]`; `cap` is constant.",
        error.InvalidLiteral => "Use a decimal, `0x`, `0b`, or float literal that fits the expected type, without a unit suffix.",
        error.TypeMismatch => "Cast explicitly with `i32(x)`, `u32(x)`, or `f32(x)`; `len` and loop variables are i32.",
        error.ArityMismatch => "Pass exactly the declared arguments, separated by commas.",
        error.DuplicateFunction => "Rename or remove one of the two declarations.",
        error.ReservedFunctionName => "Rename the function; `memory` is the exported Wasm memory.",
        error.BuiltinShadowing => "Rename the function so that it does not match a builtin.",
        error.UnsupportedWgsl => "Move this code to an `action`, or rewrite it with f32, i32, u32, and bool values.",
        error.GpuOnlyTable => ir.gpu_only.HINT,
        error.AtomicTarget => "Write `atomic_add(Table.col[i], value)` in a kernel. In an `action`, use `Table.col[i] = wrapping_add(Table.col[i], value)`.",
        error.UnsupportedEmitDispatch => "Use a typed event ring table (`hull Events[N, ring]`) with `insert(Events)` instead of `emit`/`dispatch`.",
        error.NonExhaustiveMatch => "Handle every variant of the enum or add a trailing `_ => ...` wildcard arm.",
        error.HandleCapacityExceeded => "Reduce the table capacity to at most 65534 slots when using generational Handle(T) operations.",
        error.UnknownKeepExport => "Pass only exported `pub` action/fn names, `<compute_fn>_dispatch`, `hull_slab_hash`, or `hull_reset_authoritative` to `--keep=`.",
        error.TuneIneligible => "Add a row-independent `for i in 0..n` SIMD store loop (or temporal `for step in 0..steps { for i in 0..n { ... } }`) with `cap >= 4` and no cross-row deps or reductions, or remove `@tune`.",
        error.InvalidLayout => "Use `@layout(aosoa4)` only on CPU-only tables with `Cap >= 4`, `Cap % 4 == 0`, 4-byte `f32`/`i32`/`u32` columns, no `gpu`/`uniform`/`persist`/`index`/`derived`, and no GPU shader references.",
        error.CompileFailed => "Run `hull check` on this file to get more diagnostics.",
        error.OutOfMemory => "Free memory and run the build again.",
    };
}

pub fn applyTuneStrideMismatch(diag: *CompileDiag, a: u32, b: u32) void {
    if (a == 0 or b == 0) return;
    if (a == 1 or b == 1) {
        diag.message = "`@tune` loop mixes SoA and `@layout(aosoa4)` tables (incompatible SIMD strides)";
        diag.hint = "Keep each `@tune` loop to one layout (all SoA, or `@layout(aosoa4)` tables with matching block strides / column counts), or remove `@tune`.";
    } else {
        diag.message = "`@tune` loop mixes `@layout(aosoa4)` tables with different block strides";
        diag.hint = "Keep each `@tune` loop to `@layout(aosoa4)` tables with the same block stride (same column count), split into separate loops, or use default `@layout(soa)`.";
    }
}

test "every compile error has a message and a hint" {
    inline for (@typeInfo(CompileError).error_set.?) |e| {
        const err = @field(CompileError, e.name);
        try std.testing.expect(errorMessage(err).len > 0);
        try std.testing.expect(errorHint(err).len > 0);
    }
}
