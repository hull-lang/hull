//! Shared state for the typed `.hull` -> WGSL lowerer: token cursor, lexical scopes, diagnostics,
//! type coercion, and operand formatting.
//! The lowerer follows the typing rules of `wasm_compile_expr.zig`. Every construct either has an
//! exact WGSL form or fails with a source token, a message, and a hint. Nothing is skipped.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const diag_text = @import("wasm_diag_text.zig");
const val = @import("wgsl_value.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const Expr = val.Expr;
const Ty = val.Ty;
pub const CompileError = ctx_mod.CompileError;

pub const ShaderStage = enum { shared, compute, vertex, fragment, gpu_fn_compute, gpu_fn_vertex, gpu_fn_fragment };

pub const UnrollMode = enum { none, full, builtin_inner };

pub const ExtFlags = struct {
    uses_f16: bool = false,
    uses_subgroups: bool = false,
};

pub const VaryingField = struct {
    name: []const u8,
    ty: Ty,
    attr: []const u8,
};

pub const VaryingStruct = struct {
    name: []const u8,
    fields: []const VaryingField,
};

/// A name that refers to a storage or uniform binding inside a GPU entry point.
pub const TableAlias = struct {
    name: []const u8,
    binding: []const u8,
    table: *const pir.TableLayout,
    is_writable: bool,
};

/// One parameter of a `@shared fn` or `@gpu_fn`.
pub const FnParam = struct {
    ty: Ty = .void_t,
    /// Non-null for `@gpu_fn` table parameters (stripped from WGSL signature & calls).
    table_name: ?[]const u8 = null,
    /// True when the `@gpu_fn` table parameter is `mut` (compute-only, requires writable caller arg).
    table_is_mut: bool = false,
    /// Non-null when a `@gpu_fn` parameter has a `@varying struct` type.
    struct_idx: ?u16 = null,
};

/// Signature of a `@shared fn` or `@gpu_fn` emitted in the same module.
pub const FnSig = struct {
    name: []const u8,
    params: []const FnParam,
    ret: Ty,
    ret_struct: ?u16 = null,
    is_gpu_fn: bool = false,
    /// True when a `@gpu_fn` takes a `mut` table parameter or transitively performs atomic/table writes.
    has_side_effects: bool = false,
    /// True when this function or a callee executes a workgroup/storage barrier or subgroup op.
    has_sync: bool = false,
    /// WGSL text that one call adds after inlining: this function and, for each call, its callees.
    inlined_bytes: u64 = 0,
};

const Local = struct {
    name: []const u8,
    ty: Ty,
    is_mut: bool,
    depth: u32,
    struct_idx: ?u16 = null,
    is_assigned: bool = false,
};

/// First failure. `message` and `hint` are static, so they outlive the lowering arena.
pub const Failure = struct {
    tok: usize,
    message: []const u8,
    hint: []const u8,
};

pub const Lowerer = struct {
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    source: []const u8,
    tokens: *const lexer.TokenList,
    tags: []const Tag,
    starts: []const u32,
    out: *std.ArrayList(u8),
    pos: usize,
    limit: usize,
    fns: []const FnSig,
    tables: []const TableAlias = &.{},
    varyings: []const VaryingStruct = &.{},
    stage: ShaderStage = .shared,
    ret_ty: Ty = .void_t,
    ret_struct: ?u16 = null,
    locals: std.ArrayList(Local) = .empty,
    scope_depth: u32 = 0,
    loop_depth: u32 = 0,
    /// True after a `break` or `continue` that targets the innermost open loop.
    has_loop_exit: bool = false,
    /// True after a barrier or subgroup op inside the innermost open loop (propagated outward).
    loop_has_sync: bool = false,
    /// True after any nested `for`/`while` loop inside the innermost open loop (even if unrolled).
    loop_has_inner_loop: bool = false,
    /// True after any barrier or subgroup op anywhere in the current function body.
    fn_has_sync: bool = false,
    /// Controls unrolling of constant-range `for` loops (see `wgsl_unroll.zig`).
    unroll_mode: UnrollMode = .none,
    /// Helper text that the calls lowered so far add after inlining (sum of `FnSig.inlined_bytes`).
    inlined_bytes: u64 = 0,
    loop_bound_count: u32 = 0,
    /// Number of `atomic_add` calls that are lowered so far.
    atomic_add_count: u32 = 0,
    /// True when lowered WGSL references `f16` / `vec*<f16>` (`enable f16;`).
    uses_f16: bool = false,
    /// True when lowered WGSL references subgroup builtins (`enable subgroups;`).
    uses_subgroups: bool = false,
    /// True for GPU-only `@compute fn` kernels (allows whole-vector columns & workgroup SRAM).
    is_gpu_only_compute: bool = false,
    failure: ?Failure = null,

    // Token cursor

    pub fn skipComments(self: *Lowerer) void {
        self.pos = pir.skipComments(self.tags, self.pos, self.limit);
    }

    pub fn peek(self: *Lowerer) Tag {
        self.skipComments();
        return if (self.pos < self.limit) self.tags[self.pos] else .eof;
    }

    pub fn sliceAt(self: *const Lowerer, tok: usize) []const u8 {
        return lexer.sliceOf(self.source, self.tokens, tok);
    }

    pub fn accept(self: *Lowerer, tag: Tag) bool {
        if (self.peek() != tag) return false;
        self.pos += 1;
        return true;
    }

    pub fn expect(self: *Lowerer, tag: Tag, message: []const u8) CompileError!void {
        if (!self.accept(tag)) return self.fail(self.pos, error.InvalidSyntax, message);
    }

    /// Consumes one identifier or keyword that is used as a name and returns its token index.
    pub fn expectWord(self: *Lowerer, message: []const u8) CompileError!usize {
        if (!pir.isWordTag(self.peek())) return self.fail(self.pos, error.InvalidSyntax, message);
        self.pos += 1;
        return self.pos - 1;
    }

    // Diagnostics

    pub fn failWith(self: *Lowerer, tok: usize, err: CompileError, message: []const u8, hint: []const u8) CompileError {
        if (self.failure == null) self.failure = .{ .tok = tok, .message = message, .hint = hint };
        return err;
    }

    pub fn fail(self: *Lowerer, tok: usize, err: CompileError, message: []const u8) CompileError {
        return self.failWith(tok, err, message, diag_text.errorHint(err));
    }

    pub fn unsupported(self: *Lowerer, tok: usize, message: []const u8, hint: []const u8) CompileError {
        return self.failWith(tok, error.UnsupportedWgsl, message, hint);
    }

    /// Copies the failure into `diag_out`. Without a recorded failure, the cursor is the location.
    pub fn report(self: *const Lowerer, diag_out: ?*ctx_mod.CompileDiag, err: CompileError, fn_name: []const u8) CompileError {
        const diag = diag_out orelse return err;
        const tok = if (self.failure) |f| f.tok else self.pos;
        ctx_mod.populateDiag(diag, err, self.source, self.tokens, fn_name, tok);
        if (self.failure) |f| {
            diag.message = f.message;
            diag.hint = f.hint;
        }
        return err;
    }

    // Scopes

    pub fn pushScope(self: *Lowerer) void {
        self.scope_depth += 1;
    }

    pub fn popScope(self: *Lowerer) void {
        while (self.locals.items.len > 0 and self.locals.items[self.locals.items.len - 1].depth == self.scope_depth) {
            _ = self.locals.pop();
        }
        self.scope_depth -= 1;
    }

    pub fn findLocal(self: *const Lowerer, name: []const u8) ?Local {
        var i = self.locals.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.locals.items[i].name, name)) return self.locals.items[i];
        }
        return null;
    }

    /// Records an assignment to the visible local `name`, if there is one.
    pub fn markAssigned(self: *Lowerer, name: []const u8) void {
        var i = self.locals.items.len;
        while (i > 0) {
            i -= 1;
            const local = &self.locals.items[i];
            if (!std.mem.eql(u8, local.name, name)) continue;
            local.is_assigned = true;
            return;
        }
    }

    pub fn declareLocal(self: *Lowerer, name_tok: usize, ty: Ty, is_mut: bool) CompileError!void {
        return self.declareLocalStruct(name_tok, ty, null, is_mut);
    }

    pub fn declareLocalStruct(self: *Lowerer, name_tok: usize, ty: Ty, struct_idx: ?u16, is_mut: bool) CompileError!void {
        if (ty.isHalf()) self.uses_f16 = true;
        const name = self.sliceAt(name_tok);
        try self.checkName(name_tok);
        if (self.findLocal(name)) |prev| if (prev.depth == self.scope_depth) {
            return self.unsupported(name_tok, "name is already declared in this scope", "WGSL does not allow two declarations of one name in a scope. Rename the second one.");
        };
        try self.locals.append(self.arena, .{ .name = name, .ty = ty, .is_mut = is_mut, .depth = self.scope_depth, .struct_idx = struct_idx });
    }

    pub fn findVarying(self: *const Lowerer, name: []const u8) ?u16 {
        for (self.varyings, 0..) |v, i| if (std.mem.eql(u8, v.name, name)) return @intCast(i);
        return null;
    }

    pub fn isRenderStage(self: *const Lowerer) bool {
        return self.stage == .vertex or self.stage == .fragment or self.stage == .gpu_fn_vertex or self.stage == .gpu_fn_fragment;
    }

    /// True when whole-vector and `Mat4` table columns can be read directly in WGSL.
    pub fn allowsRichColumns(self: *const Lowerer) bool {
        return self.isRenderStage() or self.stage == .gpu_fn_compute or self.is_gpu_only_compute;
    }

    /// Rejects names that WGSL reserves or that would shadow names in emitted code.
    pub fn checkName(self: *Lowerer, name_tok: usize) CompileError!void {
        const message = ir.wgsl_names.rejectReason(self.sliceAt(name_tok)) orelse return;
        return self.unsupported(name_tok, message, "Rename it. `.hull` names are emitted into WGSL unchanged.");
    }

    pub fn findTable(self: *const Lowerer, name: []const u8) ?TableAlias {
        for (self.tables) |t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    pub fn findFn(self: *const Lowerer, name: []const u8) ?FnSig {
        for (self.fns) |f| if (std.mem.eql(u8, f.name, name)) return f;
        return null;
    }

    /// Returns `name` for a call in emitted WGSL, or fails when a local variable hides that function.
    pub fn callee(self: *Lowerer, tok: usize, name: []const u8) CompileError![]const u8 {
        if (self.findLocal(name) != null) {
            return self.unsupported(tok, "a local variable hides the function that this expression calls", "Rename the local variable. WGSL has one namespace for variables and functions.");
        }
        return name;
    }

    // Expression construction

    pub fn text(self: *Lowerer, comptime fmt: []const u8, args: anytype) CompileError![]const u8 {
        return std.fmt.allocPrint(self.arena, fmt, args);
    }

    pub fn constant(self: *Lowerer, value: val.Const, ty: Ty) CompileError!Expr {
        return val.constExpr(self.arena, value, ty);
    }

    /// Text of `e` as an operand that needs a precedence of at least `min_prec`.
    pub fn operand(self: *Lowerer, e: Expr, min_prec: u8) CompileError![]const u8 {
        return if (e.prec >= min_prec) e.text else self.text("({s})", .{e.text});
    }

    /// Text of `e` as one of several comma-separated arguments. Comparisons and shifts get
    /// parentheses because WGSL can read `f(a < b, c > (d))` as a template list.
    pub fn argument(self: *Lowerer, e: Expr) CompileError![]const u8 {
        return self.operand(e, 9);
    }

    /// Implicit scalar conversion with the semantics of `FuncCompiler.coerce`.
    pub fn coerce(self: *Lowerer, tok: usize, e: Expr, to: Ty) CompileError!Expr {
        if (to.isHalf() or e.ty.isHalf()) self.uses_f16 = true;
        if (e.ty == to) return e;
        const scalars = e.ty != .void_t and to != .void_t and e.ty != .struct_t and to != .struct_t and
            e.ty.lanes() == 0 and to.lanes() == 0 and e.ty != .mat4_t and to != .mat4_t;
        if (!scalars) return self.fail(tok, error.TypeMismatch, "value has a different type than this position needs");
        if (e.value) |v| return self.coerceConst(tok, v, e.ty, to);

        const converted = if (to != .bool_t)
            try self.text("{s}({s})", .{ to.wgsl(), e.text })
        else
            try self.text("{s} != {s}", .{
                try self.operand(e, 9),
                if (e.ty == .f32_t) "0.0" else if (e.ty == .f16_t) "f16(0.0)" else if (e.ty == .u32_t) "0u" else "0",
            });
        return .{
            .text = converted,
            .ty = to,
            .prec = if (to == .bool_t) 6 else val.PREC_PRIMARY,
            .stable = e.stable,
        };
    }

    fn coerceConst(self: *Lowerer, tok: usize, v: val.Const, from: Ty, to: Ty) CompileError!Expr {
        if (to == .f16_t or from == .f16_t) {
            const inner = try self.constant(v, from);
            return .{ .text = try self.text("{s}({s})", .{ to.wgsl(), inner.text }), .ty = to, .prec = val.PREC_PRIMARY, .stable = true };
        }
        const converted: val.Const = switch (to) {
            .f32_t => .{ .float = switch (v) {
                .int => |bits| if (from == .i32_t) @floatFromInt(@as(i32, @bitCast(bits))) else @floatFromInt(bits),
                .float => |f| f,
                .boolean => |b| if (b) 1 else 0,
            } },
            .bool_t => .{ .boolean = switch (v) {
                .int => |bits| bits != 0,
                .float => |f| f != 0,
                .boolean => |b| b,
            } },
            else => .{ .int = switch (v) {
                .int => |bits| bits,
                .float => |f| try self.truncConst(tok, f, to),
                .boolean => |b| @intFromBool(b),
            } },
        };
        return self.constant(converted, to);
    }

    fn truncConst(self: *Lowerer, tok: usize, f: f32, to: Ty) CompileError!u32 {
        const t = @trunc(f);
        const in_range = if (to == .i32_t) t >= -2147483648.0 and t < 2147483648.0 else t >= 0.0 and t < 4294967296.0;
        if (!in_range) return self.fail(tok, error.InvalidLiteral, "constant does not fit the integer type");
        return if (to == .i32_t) @bitCast(@as(i32, @trunc(t))) else @trunc(t);
    }

    pub fn writeIndent(self: *Lowerer, depth: usize) CompileError!void {
        for (0..depth) |_| try self.out.appendSlice(self.gpa, "  ");
    }

    pub fn write(self: *Lowerer, comptime fmt: []const u8, args: anytype) CompileError!void {
        try self.out.print(self.gpa, fmt, args);
    }
};
