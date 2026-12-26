//! Per-function compilation context: locals, lexical scopes, loop control stack,
//! table/function/enum resolution, bounds guards, and type coercions for `.hull` -> Wasm32.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `wasm_enc`, `wasm_enc_ext`, `wasm_prog_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const diag_text = @import("wasm_diag_text.zig");
const tune_mod = @import("wasm_tune.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const SlabType = pir.SlabType;

pub const LocalBinding = struct {
    name: []const u8,
    slot: u32,
    ty: SlabType,
    is_handle: bool = false,
    handle_target: ?[]const u8 = null,
    enum_name: ?[]const u8 = null,
    scope_depth: u32,
};

pub const LoopCtx = struct {
    break_depth: u32,
    continue_depth: u32,
};

pub const MathHelperIndices = struct {
    sin: ?u32 = null,
    cos: ?u32 = null,
    exp: ?u32 = null,
    exp2: ?u32 = null,
    log: ?u32 = null,
    log2: ?u32 = null,
    tanh: ?u32 = null,
    atan2: ?u32 = null,
    pow: ?u32 = null,
    hash_u32: ?u32 = null,
    rand_f32: ?u32 = null,
    f32_to_f16: ?u32 = null,
    f16_to_f32: ?u32 = null,
};

pub const CompileError = error{
    OutOfMemory, CompileFailed, UnknownIdentifier, UnknownFunction, UnknownColumn,
    InvalidAssignTarget, InvalidLiteral, TypeMismatch, ArityMismatch, DuplicateFunction,
    ReservedFunctionName, BuiltinShadowing, InvalidSyntax, UnsupportedWgsl, GpuOnlyTable,
    AtomicTarget, UnsupportedEmitDispatch, NonExhaustiveMatch, HandleCapacityExceeded,
    UnknownKeepExport, TuneIneligible, InvalidLayout,
};

pub const CompileDiag = struct {
    err: CompileError = error.CompileFailed,
    func_name: []const u8 = "",
    tok_idx: usize = 0,
    byte_offset: u32 = 0,
    line: u32 = 1,
    col: u32 = 1,
    token_text: []const u8 = "",
    message: []const u8 = "",
    hint: []const u8 = "",
};

pub const populateDiag = diag_text.populateDiag;

pub const FuncCompiler = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const lexer.TokenList,
    tags: []const Tag,
    starts: []const u32,
    ir_mod: *const ir.IrModule,
    layout: *const pir.SlabLayout,
    funcs: []const pir.ProgFunc,
    cur_func: *const pir.ProgFunc,
    math_helpers: MathHelperIndices,
    /// Set by `emitComputeBoundsGuard` for 1D `@compute fn` kernels when `gid` is immutable.
    guarded_table_idx: ?u32 = null,
    guarded_gid_slot: ?u32 = null,

    fb: enc.FuncBuilder,
    extra_locals: std.ArrayList(enc.ValType) = .empty,
    bindings: std.ArrayList(LocalBinding) = .empty,
    loops: std.ArrayList(LoopCtx) = .empty,
    scope_depth: u32 = 0,
    ctrl_depth: u32 = 0,

    // Lazily allocated scratch locals
    scratch_i32_a: ?u32 = null,
    scratch_i32_b: ?u32 = null,
    scratch_i64_a: ?u32 = null,
    scratch_i64_b: ?u32 = null,
    scratch_f32_a: ?u32 = null,
    scratch_f64_a: ?u32 = null,
    scratch_addr: ?u32 = null,
    scratch_idx: ?u32 = null,
    simd_locals: std.ArrayList(u32) = .empty,
    tune_state: tune_mod.TuneCompileState = .{},

    pos: usize,
    limit: usize,
    err_tok: ?usize = null,

    pub fn init(
        gpa: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        ir_mod: *const ir.IrModule,
        layout: *const pir.SlabLayout,
        funcs: []const pir.ProgFunc,
        cur_func: *const pir.ProgFunc,
        math_helpers: MathHelperIndices,
    ) !FuncCompiler {
        var fc: FuncCompiler = .{
            .gpa = gpa,
            .source = source,
            .tokens = &unit.tokens,
            .tags = unit.tokens.items(.tag),
            .starts = unit.tokens.items(.start),
            .ir_mod = ir_mod,
            .layout = layout,
            .funcs = funcs,
            .cur_func = cur_func,
            .math_helpers = math_helpers,
            .fb = enc.FuncBuilder.init(gpa),
            .pos = cur_func.body_start_tok + 1,
            .limit = cur_func.end_tok -| 1,
        };
        errdefer fc.deinit();

        for (cur_func.params.items) |p| {
            if (p.table_idx == null) {
                try fc.bindings.append(gpa, .{
                    .name = p.name,
                    .slot = p.wasm_param_idx,
                    .ty = p.scalar_type,
                    .is_handle = p.is_handle,
                    .handle_target = p.handle_target,
                    .enum_name = p.enum_name,
                    .scope_depth = 0,
                });
            }
        }
        return fc;
    }

    pub fn deinit(self: *FuncCompiler) void {
        self.fb.deinit();
        self.extra_locals.deinit(self.gpa);
        self.bindings.deinit(self.gpa);
        self.loops.deinit(self.gpa);
        self.simd_locals.deinit(self.gpa);
    }

    pub fn skipComments(self: *FuncCompiler) void {
        while (self.pos < self.limit and self.tags[self.pos] == .comment) : (self.pos += 1) {}
    }

    pub fn peek(self: *FuncCompiler) Tag {
        self.skipComments();
        return if (self.pos < self.limit) self.tags[self.pos] else .eof;
    }

    pub fn sliceAt(self: *const FuncCompiler, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    pub fn fail(self: *FuncCompiler, err: CompileError) CompileError { if (self.err_tok == null) self.err_tok = self.pos; return err; }
    pub fn failAt(self: *FuncCompiler, tok_idx: usize, err: CompileError) CompileError { if (self.err_tok == null) self.err_tok = tok_idx; return err; }

    pub fn isIdentWord(self: *FuncCompiler, word: []const u8) bool {
        self.skipComments();
        return self.pos < self.limit and self.tags[self.pos] == .ident and std.mem.eql(u8, self.sliceAt(self.pos), word);
    }

    pub fn allocLocal(self: *FuncCompiler, vt: enc.ValType) !u32 {
        const idx: u32 = self.cur_func.scalar_param_count + @as(u32, @intCast(self.extra_locals.items.len));
        try self.extra_locals.append(self.gpa, vt);
        return idx;
    }

    pub fn defineLocal(self: *FuncCompiler, name: []const u8, ty: SlabType, is_handle: bool) !u32 {
        return self.defineLocalMeta(name, ty, is_handle, null, null);
    }

    pub fn defineLocalMeta(self: *FuncCompiler, name: []const u8, ty: SlabType, is_handle: bool, handle_target: ?[]const u8, enum_name: ?[]const u8) !u32 {
        const vt = ty.toWasm() orelse return error.TypeMismatch;
        const slot = try self.allocLocal(vt);
        try self.bindings.append(self.gpa, .{
            .name = name, .slot = slot, .ty = ty, .is_handle = is_handle,
            .handle_target = handle_target, .enum_name = enum_name, .scope_depth = self.scope_depth,
        });
        return slot;
    }

    pub fn pushScope(self: *FuncCompiler) void {
        self.scope_depth += 1;
    }

    pub fn popScope(self: *FuncCompiler) void {
        while (self.bindings.items.len > 0 and self.bindings.items[self.bindings.items.len - 1].scope_depth == self.scope_depth) {
            _ = self.bindings.pop();
        }
        self.scope_depth -|= 1;
    }

    pub fn findLocal(self: *const FuncCompiler, name: []const u8) ?LocalBinding {
        var i = self.bindings.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.bindings.items[i].name, name)) return self.bindings.items[i];
        }
        return null;
    }

    pub fn findTableRefIdx(self: *const FuncCompiler, name: []const u8) ?u32 {
        for (self.cur_func.params.items) |p| {
            if (p.table_idx) |ti| {
                if (std.mem.eql(u8, p.name, name)) return ti;
            }
        }
        for (self.layout.tables.items, 0..) |*t, ti| {
            if (std.mem.eql(u8, t.name, name)) return @intCast(ti);
        }
        return null;
    }

    pub fn findTableRef(self: *const FuncCompiler, name: []const u8) ?*const pir.TableLayout {
        const ti = self.findTableRefIdx(name) orelse return null;
        return &self.layout.tables.items[ti];
    }

    pub fn findFunc(self: *const FuncCompiler, name: []const u8) ?*const pir.ProgFunc {
        for (self.funcs) |*f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }

    pub fn findEnum(self: *const FuncCompiler, enum_name: []const u8) ?*const ir.schema.EnumSpec {
        for (self.ir_mod.enums.items) |*e| {
            if (std.mem.eql(u8, e.name, enum_name)) return e;
        }
        return null;
    }

    pub fn findEnumVariant(self: *const FuncCompiler, enum_name: []const u8, variant_name: []const u8) ?i32 {
        const e = self.findEnum(enum_name) orelse return null;
        for (e.variants.items, 0..) |v, vi| {
            if (std.mem.eql(u8, v, variant_name)) return @intCast(vi);
        }
        return null;
    }

    fn getOrAlloc(self: *FuncCompiler, slot: *?u32, vt: enc.ValType) !u32 {
        if (slot.*) |s| return s;
        const s = try self.allocLocal(vt);
        slot.* = s;
        return s;
    }

    pub fn scratchI32A(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_i32_a, .i32); }
    pub fn scratchI32B(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_i32_b, .i32); }
    pub fn scratchI64A(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_i64_a, .i64); }
    pub fn scratchI64B(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_i64_b, .i64); }
    pub fn scratchF32A(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_f32_a, .f32); }
    pub fn scratchF64A(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_f64_a, .f64); }
    pub fn scratchAddr(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_addr, .i32); }
    pub fn scratchIdx(self: *FuncCompiler) !u32 { return self.getOrAlloc(&self.scratch_idx, .i32); }

    pub fn emitZeroConst(self: *FuncCompiler, ty: SlabType) CompileError!void {
        switch (ty) {
            .f32_t => try self.fb.f32Const(0.0),
            .f64_t => try ext.f64Const(&self.fb, 0.0),
            .i64_t, .u64_t => try ext.i64Const(&self.fb, 0),
            .i32_t, .u32_t, .bool_t => try self.fb.i32Const(0),
            .void_t => return error.TypeMismatch,
        }
    }

    pub fn coerce(self: *FuncCompiler, from: SlabType, to: SlabType) CompileError!void {
        if (from == to) return;
        if (from == .void_t) return error.TypeMismatch;
        if (to == .void_t) return;
        switch (to) {
            .f32_t => switch (from) {
                .i32_t => try ext.f32ConvertI32S(&self.fb),
                .u32_t, .bool_t => try ext.f32ConvertI32U(&self.fb),
                .i64_t => try ext.f32ConvertI64S(&self.fb),
                .u64_t => try ext.f32ConvertI64U(&self.fb),
                .f64_t => try ext.f32DemoteF64(&self.fb),
                else => {},
            },
            .f64_t => switch (from) {
                .i32_t => try ext.f64ConvertI32S(&self.fb),
                .u32_t, .bool_t => try ext.f64ConvertI32U(&self.fb),
                .i64_t => try ext.f64ConvertI64S(&self.fb),
                .u64_t => try ext.f64ConvertI64U(&self.fb),
                .f32_t => try ext.f64PromoteF32(&self.fb),
                else => {},
            },
            .i32_t => switch (from) {
                .u32_t, .bool_t => {},
                .i64_t, .u64_t => try ext.i32WrapI64(&self.fb),
                .f32_t => try ext.i32TruncF32S(&self.fb),
                .f64_t => try ext.i32TruncF64S(&self.fb),
                else => {},
            },
            .u32_t => switch (from) {
                .i32_t, .bool_t => {},
                .i64_t, .u64_t => try ext.i32WrapI64(&self.fb),
                .f32_t => try ext.i32TruncF32U(&self.fb),
                .f64_t => try ext.i32TruncF64U(&self.fb),
                else => {},
            },
            .i64_t => switch (from) {
                .u64_t => {},
                .i32_t => try ext.i64ExtendI32S(&self.fb),
                .u32_t, .bool_t => try ext.i64ExtendI32U(&self.fb),
                .f32_t => try ext.i64TruncF32S(&self.fb),
                .f64_t => try ext.i64TruncF64S(&self.fb),
                else => {},
            },
            .u64_t => switch (from) {
                .i64_t => {},
                .i32_t, .u32_t, .bool_t => try ext.i64ExtendI32U(&self.fb),
                .f32_t => try ext.i64TruncF32U(&self.fb),
                .f64_t => try ext.i64TruncF64U(&self.fb),
                else => {},
            },
            .bool_t => switch (from) {
                .i32_t, .u32_t => { try self.fb.i32Const(0); try self.fb.i32Ne(); },
                .i64_t, .u64_t => { try ext.i64Const(&self.fb, 0); try ext.i64Ne(&self.fb); },
                .f32_t => { try self.fb.f32Const(0.0); try ext.f32Ne(&self.fb); },
                .f64_t => { try ext.f64Const(&self.fb, 0.0); try ext.f64Ne(&self.fb); },
                else => {},
            },
            .void_t => {},
        }
    }

    /// True strictly inside a guarded 1D `@compute fn` when indexing that table by immutable `gid`.
    pub fn isGuardedComputeGidIndex(self: *const FuncCompiler, tbl: *const pir.TableLayout, col_len: u32, start_tok: usize, end_tok: usize) bool {
        const gti = self.guarded_table_idx orelse return false;
        const gslot = self.guarded_gid_slot orelse return false;
        if (tbl != &self.layout.tables.items[gti] or col_len < tbl.capacity) return false;
        if (start_tok >= end_tok or end_tok > self.tokens.len) return false;
        var last = end_tok - 1;
        while (last > start_tok and self.tags[last] == .comment) : (last -= 1) {}
        if (start_tok != last or self.tags[start_tok] != .ident) return false;
        const loc = self.findLocal(self.sliceAt(start_tok)) orelse return false;
        return loc.slot == gslot;
    }

    /// Emits unsigned bounds guard (`idx >= col_len => unreachable`), leaving validated `idx` on stack.
    pub fn emitBoundsCheck(self: *FuncCompiler, col_len: u32) !void {
        const idx_slot = try self.scratchIdx();
        try self.fb.localTee(idx_slot);
        try self.fb.i32Const(@bitCast(col_len));
        try self.fb.i32GeU();
        try self.fb.ifBlock(.void);
        try ext.unreachableOp(&self.fb);
        try self.fb.end();
        try self.fb.localGet(idx_slot);
    }

    pub fn emitStrideScale(self: *FuncCompiler, stride: u32) !void {
        switch (stride) {
            0, 1 => {},
            2 => { try self.fb.i32Const(1); try self.fb.i32Shl(); },
            4 => { try self.fb.i32Const(2); try self.fb.i32Shl(); },
            8 => { try self.fb.i32Const(3); try self.fb.i32Shl(); },
            16 => { try self.fb.i32Const(4); try self.fb.i32Shl(); },
            32 => { try self.fb.i32Const(5); try self.fb.i32Shl(); },
            64 => { try self.fb.i32Const(6); try self.fb.i32Shl(); },
            else => { try self.fb.i32Const(@intCast(stride)); try ext.i32Mul(&self.fb); },
        }
    }

    pub fn emitColLoad(self: *FuncCompiler, col: *const pir.ColLayout, offset: u32) CompileError!SlabType {
        switch (col.elem_type) {
            .f32_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .aabb_t, .mat4_t => {
                try self.fb.f32Load(2, offset);
                return .f32_t;
            },
            .f64_t => { try ext.f64Load(&self.fb, 3, offset); return .f64_t; },
            .i64_t => { try ext.i64Load(&self.fb, 3, offset); return .i64_t; },
            .u64_t => { try ext.i64Load(&self.fb, 3, offset); return .u64_t; },
            .i32_t => { try self.fb.i32Load(2, offset); return .i32_t; },
            .u32_t, .handle_t => { try self.fb.i32Load(2, offset); return .u32_t; },
            .i16_t => { try ext.i32Load16S(&self.fb, 1, offset); return .i32_t; },
            .u16_t => { try self.fb.i32Load16U(1, offset); return .u32_t; },
            .i8_t => { try ext.i32Load8S(&self.fb, 0, offset); return .i32_t; },
            .u8_t, .enum_t => { try self.fb.i32Load8U(0, offset); return .u32_t; },
            .bool_t => { try self.fb.i32Load8U(0, offset); return .bool_t; },
            else => return error.TypeMismatch,
        }
    }

    pub fn emitColStore(self: *FuncCompiler, col: *const pir.ColLayout, offset: u32) CompileError!void {
        switch (col.elem_type) {
            .f32_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .aabb_t, .mat4_t => try self.fb.f32Store(2, offset),
            .f64_t => try ext.f64Store(&self.fb, 3, offset),
            .i64_t, .u64_t => try ext.i64Store(&self.fb, 3, offset),
            .i32_t, .u32_t, .handle_t => try self.fb.i32Store(2, offset),
            .i16_t, .u16_t => try ext.i32Store16(&self.fb, 1, offset),
            .i8_t, .u8_t, .bool_t, .enum_t => try ext.i32Store8(&self.fb, 0, offset),
            else => return error.TypeMismatch,
        }
    }

    /// Finalizes `extra_locals` into run-length-encoded `LocalGroup`s and encodes the Wasm body.
    pub fn finishBody(self: *FuncCompiler) ![]u8 {
        var groups: std.ArrayList(enc.LocalGroup) = .empty;
        defer groups.deinit(self.gpa);
        for (self.extra_locals.items) |vt| {
            if (groups.items.len > 0 and groups.items[groups.items.len - 1].val_type == vt) {
                groups.items[groups.items.len - 1].count += 1;
            } else {
                try groups.append(self.gpa, .{ .count = 1, .val_type = vt });
            }
        }
        return self.fb.finishBody(groups.items);
    }
};

pub fn laneByteOffset(field: []const u8, elem_type: ir.schema.ScalarType) ?u32 {
    const max_lanes: u32 = switch (elem_type) {
        .vec2_t => 2,
        .vec3_t => 3,
        .vec4_t, .quat_t => 4,
        else => return null,
    };
    if (field.len != 1) return null;
    const lane: u32 = switch (field[0]) {
        'x', 'r' => 0, 'y', 'g' => 1, 'z', 'b' => 2, 'w', 'a' => 3,
        else => return null,
    };
    return if (lane < max_lanes) lane * 4 else null;
}
