//! Zero-Copy WebAssembly SIMD128 JS Bridge & Predicate Emitter (`wasm_simd_js.zig`).
//! Emits a tree-shaken inline SIMD128 Wasm module (~733 B raw / ~600 B gz) ONLY when
//! an app declares a large SoA table (`capacity >= 16384`). Small apps emit ZERO Wasm bytes.
//! Pure Layer 1 module: imports ONLY `std`, `slab_ir`, and `slab_emit_wasm`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const u = @import("emit_util.zig");

const schema = ir_mod.schema;

/// Minimum SoA table capacity to back the slab with `WebAssembly.Memory` + SIMD128.
pub const SIMD_MIN_CAP: u32 = 16384;

pub const SimdPredicate = enum { none, count_zero_u8, count_nonzero_u8, filter_u16_le };

pub fn tableUsesWasmSimd(tbl: *const schema.SlabTable) bool {
    return tbl.capacity >= SIMD_MIN_CAP;
}

pub fn moduleUsesWasmSimd(ir: *const ir_mod.IrModule) bool {
    for (ir.tables.items) |*tbl| if (tableUsesWasmSimd(tbl)) return true;
    return false;
}

pub fn isU8ArrayCol(col: *const schema.ColumnSpec) bool {
    if (col.kind != .array or col.is_optional) return false;
    return switch (col.elem_type) {
        .u8_t, .bool_t => true,
        .enum_t => col.elem_size == 1,
        else => false,
    };
}

pub fn isU16ArrayCol(col: *const schema.ColumnSpec) bool {
    return col.kind == .array and !col.is_optional and col.elem_type == .u16_t;
}

pub fn classifyIndexSimd(tbl: *const schema.SlabTable, ix: *const schema.IndexSpec, val_expr: []const u8, is_col_val: bool) SimdPredicate {
    if (!tableUsesWasmSimd(tbl)) return .none;
    const col = tbl.findColumn(ix.where_col) orelse return .none;
    if (!is_col_val and isU8ArrayCol(col) and std.mem.eql(u8, val_expr, "0")) {
        if (std.mem.eql(u8, ix.where_op, "==")) return .count_zero_u8;
        if (std.mem.eql(u8, ix.where_op, "!=")) return .count_nonzero_u8;
    }
    if (isU16ArrayCol(col) and std.mem.eql(u8, ix.where_op, "<=")) return .filter_u16_le;
    return .none;
}

/// Emits the inline base64-encoded Wasm SIMD128 module + zero-copy instantiator
/// ONLY if at least one table has `capacity >= SIMD_MIN_CAP`.
pub fn emitWasmSimdPrelude(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !bool {
    if (!moduleUsesWasmSimd(ir)) return false;
    const wasm_bytes = try emit_wasm.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);

    const enc_len = std.base64.standard.Encoder.calcSize(wasm_bytes.len);
    const b64 = try gpa.alloc(u8, enc_len);
    defer gpa.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, wasm_bytes);

    try out.appendSlice(gpa, "const _WMOD=(()=>{try{if(typeof WebAssembly==='undefined')return null;const r=atob(\"");
    try out.appendSlice(gpa, b64);
    try out.appendSlice(
        gpa,
        "\"),b=new Uint8Array(r.length);for(let i=0;i<r.length;i++)b[i]=r.charCodeAt(i);return new WebAssembly.Module(b);}catch{return null;}})(),_mkSimd=m=>{if(!_WMOD||!m)return null;try{return new WebAssembly.Instance(_WMOD,{env:{mem:m}}).exports;}catch{return null;}};\n",
    );
    return true;
}

/// Emits the `WebAssembly.Memory`-backed table slab allocator (with `ArrayBuffer` fallback).
pub fn emitWasmTableAlloc(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl_name: []const u8, total: u32) !void {
    try u.appendFmt(
        gpa,
        out,
        "TABLES[\"{s}\"]=(()=>{{const _wm=_WMOD?new WebAssembly.Memory({{initial:Math.ceil(({d}+65535)/65536)}}):null,b=_wm?_wm.buffer:new ArrayBuffer({d}),m=new Uint32Array(b,0,8);",
        .{ tbl_name, total, total },
    );
}

/// Exposes `_mem`, `_simd`, and `_colOff` byte offsets on a Wasm-backed table object.
pub fn emitWasmTableProps(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tbl: *const schema.SlabTable,
    col_offs: anytype,
    order_off: u32,
    gen_off: u32,
    active_off: u32,
    has_act: bool,
    scratch_off: u32,
    has_ord: bool,
) !void {
    try out.appendSlice(gpa, ",_mem:_wm,_simd:_mkSimd(_wm),_colOff:{");
    try u.appendFmt(gpa, out, "order:{d},gen:{d}", .{ order_off, gen_off });
    if (has_act) try u.appendFmt(gpa, out, ",activeIdx:{d}", .{active_off});
    if (has_ord) try u.appendFmt(gpa, out, ",sortScratch:{d}", .{scratch_off});
    for (tbl.columns.items, 0..) |c, ci| {
        const co = col_offs[ci];
        if (!co.is_str) try u.appendFmt(gpa, out, ",{s}:{d}", .{ c.name, co.off });
    }
    try out.append(gpa, '}');
}

fn emitMaterializeBody(gpa: std.mem.Allocator, out: *std.ArrayList(u8), pred: SimdPredicate, col: []const u8, cmp_op: []const u8, val_expr: []const u8) !void {
    switch (pred) {
        .filter_u16_le => try u.appendFmt(
            gpa,
            out,
            "let _ai=0;const _ord=t.order,_wc=t.{s},_ax=t.activeIdx,_n=t.count,_tv={s};if(t._simd&&t._ordId)_ai=t._simd.simd_filter_u16_le(t._colOff.{s},_n,Math.floor(_tv),t._colOff.activeIdx);else for(let i=0;i<_n;i++){{const sl=_ord[i];if(_wc[sl]<=_tv)_ax[_ai++]=sl;}}t.meta[7]=_ai;t._activeStale=0;",
            .{ col, val_expr, col },
        ),
        .count_zero_u8, .count_nonzero_u8 => try u.appendFmt(
            gpa,
            out,
            "let _ai=0;const _ord=t.order,_wc=t.{s},_ax=t.activeIdx,_n=t.count;if(t._ordId){{for(let i=0;i<_n;i++)if(_wc[i]{s}0)_ax[_ai++]=i;}}else{{for(let i=0;i<_n;i++){{const sl=_ord[i];if(_wc[sl]{s}0)_ax[_ai++]=sl;}}}}t.meta[7]=_ai;t._activeStale=0;",
            .{ col, cmp_op, cmp_op },
        ),
        .none => try u.appendFmt(
            gpa,
            out,
            "let _ai=0;const _ord=t.order,_wc=t.{s},_ax=t.activeIdx,_n=t.count;for(let i=0;i<_n;i++){{const sl=_ord[i];if(_wc[sl]{s}{s})_ax[_ai++]=sl;}}t.meta[7]=_ai;t._activeStale=0;",
            .{ col, cmp_op, val_expr },
        ),
    }
}

/// Emits the `syncDerived` index pass with zero-copy Wasm SIMD128 acceleration and exact JS fallback.
pub fn emitWhereIndexSync(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tbl: *const schema.SlabTable,
    ix: *const schema.IndexSpec,
    has_filter: bool,
    direct_mask: u32,
    cmp_op: []const u8,
    val_expr: []const u8,
    is_col_val: bool,
) !void {
    const pred = classifyIndexSimd(tbl, ix, val_expr, is_col_val);
    if (has_filter) {
        try out.appendSlice(gpa, "    if(t.filter[0]===0){\n");
        switch (pred) {
            .count_zero_u8, .count_nonzero_u8 => {
                const pfx: []const u8 = if (pred == .count_nonzero_u8) "_n-" else "";
                try u.appendFmt(
                    gpa,
                    out,
                    "      if((d&{d})!==0){{let _ai=0;const _wc=t.{s},_n=t.count;if(t._simd)_ai={s}t._simd.simd_count_zero_u8(t._colOff.{s},_n);else for(let i=0;i<_n;i++)if(_wc[i]{s}0)_ai++;t.meta[7]=_ai;t._activeStale=1;}}\n",
                    .{ direct_mask, ix.where_col, pfx, ix.where_col, cmp_op },
                );
            },
            .filter_u16_le => try u.appendFmt(
                gpa,
                out,
                "      if((d&{d})!==0){{let _ai=0;const _wc=t.{s},_n=t.count,_tv={s};if(t._simd)_ai=t._simd.simd_filter_u16_le(t._colOff.{s},_n,Math.floor(_tv),t._colOff.activeIdx);else for(let i=0;i<_n;i++)if(_wc[i]<=_tv)_ai++;t.meta[7]=_ai;t._activeStale=(t._simd&&t._ordId)?0:1;}}\n",
                .{ direct_mask, ix.where_col, val_expr, ix.where_col },
            ),
            .none => try u.appendFmt(
                gpa,
                out,
                "      if((d&{d})!==0){{let _ai=0;const _wc=t.{s},_n=t.count;for(let i=0;i<_n;i++)if(_wc[i]{s}{s})_ai++;t.meta[7]=_ai;t._activeStale=1;}}\n",
                .{ direct_mask, ix.where_col, cmp_op, val_expr },
            ),
        }
        try u.appendFmt(gpa, out, "      else if((d&DIRTY_ORDER)!==0)t._activeStale=1;\n    }}else if((d&({d}|DIRTY_ORDER))!==0||t._activeStale){{\n      ", .{direct_mask});
        try emitMaterializeBody(gpa, out, pred, ix.where_col, cmp_op, val_expr);
        try out.appendSlice(gpa, "\n    }\n");
    } else {
        try u.appendFmt(gpa, out, "    if((d&({d}|DIRTY_ORDER))!==0||t._activeStale){{", .{direct_mask});
        try emitMaterializeBody(gpa, out, pred, ix.where_col, cmp_op, val_expr);
        try out.appendSlice(gpa, "}\n");
    }
}
