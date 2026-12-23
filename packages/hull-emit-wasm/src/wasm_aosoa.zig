//! `@layout(aosoa4)` CPU-only interleaved 4-lane block helpers for `hull-emit-wasm`:
//! - Fail-closed table & GPU-stage validation (`error.InvalidLayout`)
//! - Scalar constant & dynamic element addressing:
//!   `base_offset + data_offset + (row >> 2) * block_stride + col_k * 16 + ((row & 3) << 2)`
//! - SIMD128 block-alignment peel, block-pointer scaling, and AoSoA-4 alias proofs
//! - `@tune` 4-row-aligned chunk bounds (works with arbitrary `start` and `tile`)
//! - Safe JS/TS bridge table view (`get_<col>`/`set_<col>` + `bytes: Uint8Array`, zero flat column views)
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");

const FuncBuilder = enc.FuncBuilder;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const CompileDiag = ctx_mod.CompileDiag;
const lexer = syntax.lexer;

pub const MemRegion = struct {
    off: u64,
    len: u64,
    stride: u32 = 0, // 0 = SoA/scalar, >= 16 = AoSoA-4 block_stride
    by_iv: bool,
    written: bool,
};

fn isAllowedColTypeName(name: []const u8) bool {
    return std.mem.eql(u8, name, "f32") or std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "u32");
}

/// Fail-closed defense-in-depth validator run inside `compileProgramWasmWithOptions`.
pub fn validateTables(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    diag_out: ?*CompileDiag,
) CompileError!void {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    var has_aosoa = false;

    for (ir_mod.tables.items) |*tbl| {
        if (tbl.layout_kind != .aosoa4) continue;
        has_aosoa = true;
        const tbl_tok: usize = blk: {
            for (kinds, name_ids, name_toks) |k, nid, nt| {
                if (k == .hull and std.mem.eql(u8, unit.pool.slice(nid), tbl.name)) break :blk nt;
            }
            break :blk 0;
        };
        const bad_table = tbl.is_gpu_only or tbl.is_uniform or tbl.persist or
            tbl.indexes.items.len > 0 or tbl.derived.items.len > 0 or
            tbl.capacity < 4 or (tbl.capacity % 4) != 0 or tbl.columns.items.len == 0;
        if (bad_table) {
            if (diag_out) |d| ctx_mod.populateDiag(d, error.InvalidLayout, source, &unit.tokens, tbl.name, tbl_tok);
            return error.InvalidLayout;
        }
        for (tbl.columns.items) |*c| {
            const ok_kind = c.kind == .scalar or (c.kind == .array and c.len == tbl.capacity);
            const ok_elem = (c.elem_type == .f32_t or c.elem_type == .i32_t or c.elem_type == .u32_t) and
                isAllowedColTypeName(c.type_name) and c.elem_size == 4 and !c.is_optional and !c.is_untrusted;
            if (!ok_kind or !ok_elem) {
                if (diag_out) |d| ctx_mod.populateDiag(d, error.InvalidLayout, source, &unit.tokens, tbl.name, tbl_tok);
                return error.InvalidLayout;
            }
        }
    }

    if (!has_aosoa) return;

    // Reject GPU stages referencing an `@layout(aosoa4)` table.
    const is_compute = decls.items(.is_compute);
    const is_vertex = decls.items(.is_vertex);
    const is_fragment = decls.items(.is_fragment);
    const is_gpu_fn = decls.items(.is_gpu_fn);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const tags = unit.tokens.items(.tag);

    for (0..decls.len) |di| {
        if (!is_compute[di] and !is_vertex[di] and !is_fragment[di] and !is_gpu_fn[di]) continue;
        const fn_name = unit.pool.slice(name_ids[di]);
        var pit = ir.compute_sig.params(unit, di);
        while (pit.next()) |p| {
            if (isAosoaTableName(ir_mod.tables.items, lexer.sliceOf(source, &unit.tokens, p.type_tok))) {
                if (diag_out) |d| ctx_mod.populateDiag(d, error.InvalidLayout, source, &unit.tokens, fn_name, p.type_tok);
                return error.InvalidLayout;
            }
        }
        var after_dot = false;
        for (body_starts[di]..end_toks[di]) |tok| {
            if (tags[tok] == .comment) continue;
            defer after_dot = tags[tok] == .dot;
            if (after_dot or !pir.isWordTag(tags[tok])) continue;
            const w = lexer.sliceOf(source, &unit.tokens, tok);
            if (isAosoaTableName(ir_mod.tables.items, w) and !ir.compute_sig.isParamName(source, unit, di, w)) {
                if (diag_out) |d| ctx_mod.populateDiag(d, error.InvalidLayout, source, &unit.tokens, fn_name, tok);
                return error.InvalidLayout;
            }
        }
    }
}

fn isAosoaTableName(tables: []const ir.schema.SlabTable, name: []const u8) bool {
    for (tables) |*t| {
        if (t.layout_kind == .aosoa4 and std.mem.eql(u8, t.name, name)) return true;
    }
    return false;
}

/// Byte offset from `col.abs_offset` (`base + data_offset + col_k * 16`) for constant row `k`.
pub fn constElemOffset(tbl: *const pir.TableLayout, row: u32) u32 {
    return ((row >> 2) *| tbl.block_stride) +| ((row & 3) << 2);
}

/// Emits `scale(val, stride)` using `i32.shl` for powers of 2 and `i32.mul` otherwise.
pub fn emitScaleByStride(fb: *FuncBuilder, stride: u32) error{OutOfMemory}!void {
    if (stride == 1) return;
    if (stride > 0 and std.math.isPowerOfTwo(stride)) {
        try fb.i32Const(@intCast(@ctz(stride)));
        try fb.i32Shl();
    } else {
        try fb.i32Const(@bitCast(stride));
        try ext.i32Mul(fb);
    }
}

/// Converts a bounds-checked `row` on top of the stack into `((row >> 2) * block_stride) + ((row & 3) << 2)`.
pub fn emitDynIndexOffset(fc: *FuncCompiler, block_stride: u32) CompileError!void {
    const idx_slot = try fc.scratchIdx();
    try fc.fb.localTee(idx_slot);
    try fc.fb.i32Const(2);
    try fc.fb.i32ShrU();
    try emitScaleByStride(&fc.fb, block_stride);
    try fc.fb.localGet(idx_slot);
    try fc.fb.i32Const(3);
    try fc.fb.i32And();
    try fc.fb.i32Const(2);
    try fc.fb.i32Shl();
    try fc.fb.i32Add();
}

/// Pushes `(row_slot << 2)` for SoA, or `((row_slot >>u 2) * step_bytes)` for AoSoA-4.
pub fn emitRowToPtr(fb: *FuncBuilder, row_slot: u32, is_aosoa: bool, step_bytes: u32) error{OutOfMemory}!void {
    try fb.localGet(row_slot);
    if (is_aosoa) {
        try fb.i32Const(2);
        try fb.i32ShrU();
        try emitScaleByStride(fb, step_bytes);
    } else {
        try fb.i32Const(2);
        try fb.i32Shl();
    }
}

/// Runs 0..3 scalar rows so `(iv_slot & 3) == 0` (or `iv_slot >= end_slot`) before AoSoA-4 SIMD128.
pub fn emitAlignPeel(
    fb: *FuncBuilder,
    iv_slot: u32,
    end_slot: u32,
    body_code: []const u8,
) error{OutOfMemory}!void {
    try fb.block(.void);
    try fb.loop(.void);
    try fb.localGet(iv_slot);
    try fb.i32Const(3);
    try fb.i32And();
    try fb.i32Eqz();
    try fb.brIf(1);
    try fb.localGet(iv_slot);
    try fb.localGet(end_slot);
    try fb.i32GeS();
    try fb.brIf(1);
    try fb.code.appendSlice(fb.gpa, body_code);
    fb.has_last_set = false;
    try fb.localGet(iv_slot);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localSet(iv_slot);
    try fb.br(0);
    try fb.end();
    try fb.end();
}

/// Computes `chunk_end` for AoSoA-4 `@tune` loops so every vectorized chunk starts on a 4-row boundary:
/// - If `(base & 3) != 0`: `chunk_end = min(end_excl, (base + 3) & -4)` (1..3 scalar rows).
/// - Else: `t_eff = tile_global & -4`; `chunk_end = base + select(t_eff, rem, (t_eff > 0) & (t_eff < rem))`.
pub fn emitTileChunkEndAosoa(
    fb: *FuncBuilder,
    tile_global: u32,
    base: u32,
    end_excl: u32,
    rem: u32,
    t_loc: u32,
    chunk_end: u32,
) error{OutOfMemory}!void {
    try fb.localGet(base);
    try fb.i32Const(3);
    try fb.i32And();
    try fb.ifBlock(.void);
    // Unaligned head: peel up to next multiple of 4 (clamped to end_excl).
    try fb.localGet(base);
    try fb.i32Const(3);
    try fb.i32Add();
    try fb.i32Const(-4);
    try fb.i32And();
    try fb.localTee(t_loc);
    try fb.localGet(end_excl);
    try fb.localGet(t_loc);
    try fb.localGet(end_excl);
    try fb.i32LtS();
    try fb.select();
    try fb.localSet(chunk_end);
    try fb.elseBlock();
    // 4-row-aligned chunk: round tile down to multiple of 4 (t == 0 stays 0; t >= 16 stays >= 16).
    try fb.localGet(end_excl);
    try fb.localGet(base);
    try fb.i32Sub();
    try fb.localSet(rem);
    try ext.globalGet(fb, tile_global);
    try fb.i32Const(-4);
    try fb.i32And();
    try fb.localTee(t_loc);
    try fb.localGet(rem);
    try fb.localGet(t_loc);
    try fb.i32Const(0);
    try fb.i32GtS();
    try fb.localGet(t_loc);
    try fb.localGet(rem);
    try fb.i32LtS();
    try fb.i32And();
    try fb.select();
    try fb.localGet(base);
    try fb.i32Add();
    try fb.localSet(chunk_end);
    try fb.end();
}

/// Recognizes AoSoA-4 scalar address opcodes (`((iv >> 2) * stride) + ((iv & 3) << 2)`)
/// inside `wasm_simd_vec.Lifter.numeric`. Returns true when an AoSoA-4 address node was pushed.
pub fn tryLiftAosoaNumeric(lifter: anytype, op: u8, a: u32, b: u32) !bool {
    const an = lifter.nodes.items[a];
    const bn_opt = if (b != std.math.maxInt(u32)) lifter.nodes.items[b] else null;
    switch (op) {
        0x76 => {
            if (an.kind == .iv and a == lifter.last_iv and an.a == std.math.maxInt(u32) and lifter.isConst(b, 2) and lifter.last_cap >= 4 and (lifter.last_cap % 4) == 0) {
                try lifter.push(try lifter.add(.{ .kind = .aosoa_blk, .imm = lifter.last_cap }));
                return true;
            }
        },
        0x6C => {
            if (an.kind == .aosoa_blk) if (bn_opt) |bn| {
                if (bn.kind == .inv and bn.op == 0x41 and bn.imm >= 16 and (bn.imm % 16) == 0) {
                    try lifter.push(try lifter.add(.{ .kind = .aosoa_blk_off, .b = bn.imm, .imm = an.imm }));
                    return true;
                }
            };
        },
        0x71 => {
            if (an.kind == .iv and an.a == std.math.maxInt(u32) and lifter.isConst(b, 3)) {
                try lifter.push(try lifter.add(.{ .kind = .aosoa_lane }));
                return true;
            }
        },
        0x74 => {
            if (an.kind == .aosoa_blk) if (bn_opt) |bn| {
                if (bn.kind == .inv and bn.op == 0x41 and bn.imm >= 4 and bn.imm <= 20) {
                    try lifter.push(try lifter.add(.{ .kind = .aosoa_blk_off, .b = @as(u32, 1) << @intCast(bn.imm), .imm = an.imm }));
                    return true;
                }
            };
            if (an.kind == .aosoa_lane and lifter.isConst(b, 2)) {
                try lifter.push(try lifter.add(.{ .kind = .aosoa_lane_off }));
                return true;
            }
        },
        0x6A => {
            if (an.kind == .aosoa_blk_off) if (bn_opt) |bn| {
                if (bn.kind == .aosoa_lane_off) {
                    try lifter.push(try lifter.add(.{ .kind = .addr, .a = std.math.maxInt(u32), .b = an.b, .imm = an.imm }));
                    return true;
                }
            };
        },
        else => {},
    }
    return false;
}

/// Sound alias test for SoA + AoSoA-4 memory regions in `Lifter.checkAliases`.
pub fn regionsMayAlias(w: MemRegion, r: MemRegion) bool {
    if (w.stride == 0 and r.stride == 0) {
        if (r.by_iv and r.off == w.off) return false;
        return r.off < w.off + w.len and w.off < r.off + r.len;
    }
    if (w.stride >= 16 and r.stride >= 16) {
        if (w.by_iv and r.by_iv and w.stride == r.stride) {
            if (r.off == w.off) return false;
            if (!(r.off < w.off + w.len and w.off < r.off + r.len)) return false;
            const s: u64 = w.stride;
            const diff: u64 = if (r.off >= w.off) (r.off - w.off) % s else (w.off - r.off) % s;
            if (diff >= 16 and diff <= s - 16) return false;
            return true;
        }
        return r.off < w.off + w.len and w.off < r.off + r.len;
    }
    const a = if (w.stride >= 16) w else r;
    const b = if (w.stride >= 16) r else w;
    if (!(b.off < a.off + a.len and a.off < b.off + b.len)) return false;
    if (!b.by_iv and b.len == 4 and b.off >= a.off) {
        const s: u64 = a.stride;
        const rem: u64 = (b.off - a.off) % s;
        if (rem >= 16 and rem + 4 <= s) return false;
    }
    return true;
}

fn dataViewMethod(et: ir.schema.ScalarType) []const u8 {
    return switch (et) {
        .f32_t => "Float32",
        .i32_t => "Int32",
        .u32_t => "Uint32",
        else => "Uint32",
    };
}

/// Emits `columns: Object.freeze({}), blockColumns: Object.freeze({...})` for `@layout(aosoa4)`
/// so flat-column consumers (such as `migrateHullSlab`) never treat interleaved bytes as flat SoA.
pub fn emitBridgeBlockColumns(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tbl: *const pir.TableLayout,
    include_cols: bool,
) !void {
    try out.appendSlice(gpa, "columns: Object.freeze({}), blockColumns: Object.freeze({");
    if (include_cols) {
        for (tbl.columns.items, 0..) |*c, ci| {
            if (ci > 0) try out.appendSlice(gpa, ", ");
            try out.print(
                gpa,
                "{s}: Object.freeze({{ blockOffset: {d}, elemSize: {d}, len: {d}, elemType: \"{s}\" }})",
                .{ c.name, c.block_offset, c.elem_size, c.len, pir.scalarTypeName(c.elem_type) },
            );
        }
    }
    try out.appendSlice(gpa, "})");
}

/// Emits the safe JS runtime table view for an `@layout(aosoa4)` table (zero flat typed-array columns).
pub fn emitBridgeTableView(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const pir.TableLayout) !void {
    const data_abs = tbl.base_offset +| tbl.data_offset;
    const data_bytes = (tbl.capacity / 4) *| tbl.block_stride;
    try out.print(
        gpa,
        "    {s}: (() => {{\n      let _len = new Uint32Array(buf, {d}, 1);\n      let _dv = new DataView(buf, {d}, {d});\n      const _cap = {d};\n      const _stride = {d};\n      const _off = (row, colOff) => {{\n        if (_disposed) throw new Error(\"Cannot access a disposed HullProgram table\");\n        if (!Number.isInteger(row) || row < 0 || row >= _cap) throw new RangeError(`Row ${{row}} out of bounds [0, ${{_cap}})`);\n        return ((row >>> 2) * _stride) + colOff + ((row & 3) << 2);\n      }};\n      _cleanups.add(() => {{ _len = null; _dv = null; }});\n      return {{\n        cap: {d},\n        baseOffset: {d},\n        layout: \"aosoa4\",\n        blockStride: {d},\n        dataOffset: {d},\n        order: new Uint16Array(buf, {d}, {d}),\n        bytes: new Uint8Array(buf, {d}, {d}),\n        get len() {{ return _disposed ? 0 : _len[0]; }},\n        set len(v) {{ if (!_disposed) _len[0] = v >>> 0; }},\n",
        .{
            tbl.name,
            tbl.base_offset,
            data_abs,
            data_bytes,
            tbl.capacity,
            tbl.block_stride,
            tbl.capacity,
            tbl.base_offset,
            tbl.block_stride,
            tbl.data_offset,
            tbl.order_offset,
            tbl.capacity,
            data_abs,
            data_bytes,
        },
    );
    for (tbl.columns.items) |*c| {
        const dv = dataViewMethod(c.elem_type);
        try out.print(
            gpa,
            "        get_{s}(row) {{ const o = _off(row, {d}); return _dv.get{s}(o, true); }},\n        set_{s}(row, v) {{ const o = _off(row, {d}); _dv.set{s}(o, v, true); }},\n",
            .{ c.name, c.block_offset, dv, c.name, c.block_offset, dv },
        );
    }
    try out.appendSlice(gpa, "      };\n    })()");
}

/// Emits the strict zero-`any` TypeScript interface for an `@layout(aosoa4)` table view.
pub fn emitDtsTableView(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const pir.TableLayout) !void {
    try out.print(gpa, "\nexport interface {s}TableView {{\n", .{tbl.name});
    try out.appendSlice(gpa,
        \\  readonly cap: number;
        \\  readonly baseOffset: number;
        \\  readonly layout: "aosoa4";
        \\  readonly blockStride: number;
        \\  readonly dataOffset: number;
        \\  readonly order: Uint16Array;
        \\  readonly bytes: Uint8Array;
        \\  len: number;
        \\
    );
    for (tbl.columns.items) |*c| {
        try out.print(
            gpa,
            "  get_{s}(row: number): number;\n  set_{s}(row: number, value: number): void;\n",
            .{ c.name, c.name },
        );
    }
    try out.appendSlice(gpa, "}\n");
}
