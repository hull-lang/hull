//! Message and fix-hint text for `CompileError` diagnostics (`E_WASM_COMPILE`).
//! Pure Layer 1: imports ONLY `std`, `hull_ir`, and `wasm_compile_ctx.zig`.

const std = @import("std");
const ir = @import("hull_ir");
const CompileError = @import("wasm_compile_ctx.zig").CompileError;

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
        error.CompileFailed => "Run `hull check` on this file to get more diagnostics.",
        error.OutOfMemory => "Free memory and run the build again.",
    };
}

test "every compile error has a message and a hint" {
    inline for (@typeInfo(CompileError).error_set.?) |e| {
        const err = @field(CompileError, e.name);
        try std.testing.expect(errorMessage(err).len > 0);
        try std.testing.expect(errorHint(err).len > 0);
    }
}
