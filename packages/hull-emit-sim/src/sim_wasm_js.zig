//! Zero-Copy WebAssembly 2.0 + SIMD128 Simulation Compute Bridge (`sim_wasm_js.zig`).
//! Emits a tree-shaken inline base64 Wasm SIMD128 module (`_SWMOD`, `_mkSimSimd`) and
//! `WebAssembly.Memory`-backed SoA slabs ONLY when at least one `slab` table has
//! `capacity >= 4096` AND numeric `x`/`y` spatial columns (0 bytes emitted otherwise).
//! Pure Layer 1 module: imports ONLY `std`, `slab_ir`, `slab_emit_wasm`, `codec_js`, `spatial_grid_js`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const codec_js = @import("codec_js.zig");
const spatial_grid_js = @import("spatial_grid_js.zig");

const schema = ir_mod.schema;
const appendFmt = codec_js.appendFmt;

/// Minimum SoA table capacity to back the slab with `WebAssembly.Memory` + SIMD128 kernels.
pub const SIMD_MIN_CAP: u32 = 4096;

/// Returns true iff `tbl` has `capacity >= 4096` and numeric `x` + `y` spatial columns.
pub fn isLargeSpatialTable(tbl: *const schema.SlabTable) bool {
    return tbl.capacity >= SIMD_MIN_CAP and spatial_grid_js.tableHasSpatialCols(tbl);
}

/// Tree-shaking predicate: returns true iff any table in `ir` qualifies for Wasm SIMD128.
pub fn hasLargeSpatialTable(ir: *const ir_mod.IrModule) bool {
    for (ir.tables.items) |*tbl| {
        if (isLargeSpatialTable(tbl)) return true;
    }
    return false;
}

/// 16-byte aligned byte offset of the zero-copy `u32[cap]` scratch output buffer inside `WebAssembly.Memory`.
pub fn simdOutOffset(total_bytes: u32) u32 {
    return (total_bytes + 15) & ~@as(u32, 15);
}

/// Total linear memory bytes required for a large spatial table slab + `u32[cap]` radius output buffer.
pub fn wasmAllocBytes(total_bytes: u32, cap: u32) u32 {
    return simdOutOffset(total_bytes) + cap * 4;
}

/// Emits the compact base64-encoded Wasm 2.0 + SIMD128 module (`_SWMOD`) and zero-copy
/// instantiator (`_mkSimSimd`) ONLY if `hasLargeSpatialTable(ir)` is true.
pub fn emitWasmSimdPrelude(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !bool {
    if (!hasLargeSpatialTable(ir)) return false;

    const wasm_bytes = try emit_wasm.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);

    const enc_len = std.base64.standard.Encoder.calcSize(wasm_bytes.len);
    const b64 = try gpa.alloc(u8, enc_len);
    defer gpa.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, wasm_bytes);

    try out.appendSlice(
        gpa,
        "const _SWMOD=(()=>{try{if(typeof WebAssembly==='undefined')return null;const r=atob(\"",
    );
    try out.appendSlice(gpa, b64);
    try out.appendSlice(
        gpa,
        "\"),b=new Uint8Array(r.length);for(let i=0;i<r.length;i++)b[i]=r.charCodeAt(i);return new WebAssembly.Module(b);}catch{return null;}})(),_mkSimSimd=m=>{if(!_SWMOD||!m)return null;try{return new WebAssembly.Instance(_SWMOD,{env:{mem:m}}).exports;}catch{return null;}};\n\n",
    );
    return true;
}

/// Emits `WebAssembly.Memory`-backed slab allocation (with `ArrayBuffer` fallback if Wasm is absent).
pub fn emitWasmTableAlloc(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    total_bytes: u32,
    ir_total_bytes: u32,
    cap: u32,
) !void {
    const out_off = simdOutOffset(total_bytes);
    const wasm_bytes = wasmAllocBytes(total_bytes, cap);
    try appendFmt(
        gpa,
        out,
        "  const _wm = _SWMOD ? new WebAssembly.Memory({{ initial: Math.ceil(({d} + 65535) / 65536) }}) : null;\n" ++
            "  const buf = _wm ? _wm.buffer : new ArrayBuffer({d}), bytes = new Uint8Array(buf), irView = new Uint8Array(buf, 0, {d});\n" ++
            "  const _simdOut = _wm ? new Uint32Array(buf, {d}, {d}) : null;\n",
        .{ wasm_bytes, total_bytes, ir_total_bytes, out_off, cap },
    );
}

/// Emits zero-copy `_mem`, `_simd`, `_simdOut`, `_simdOutOff`, and `_colOff` properties on a large spatial slab.
pub fn emitWasmTableProps(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tbl: *const schema.SlabTable,
    total_bytes: u32,
) !void {
    const out_off = simdOutOffset(total_bytes);
    try appendFmt(
        gpa,
        out,
        "    _mem: _wm, _simd: _mkSimSimd(_wm), _simdOut, _simdOutOff: {d},\n    _colOff: {{ ",
        .{out_off},
    );
    var first = true;
    for (tbl.columns.items) |*c| {
        if (c.byte_size == 0 or codec_js.isStringCol(c)) continue;
        if (!first) try out.appendSlice(gpa, ", ");
        first = false;
        try appendFmt(gpa, out, "{s}: {d}", .{ c.name, c.byte_offset });
    }
    try out.appendSlice(gpa, " },\n");
}

/// Emits zero-copy `sim.integratePosSimd` and `sim.queryRadiusSimd` helpers (with bit-exact
/// `Math.fround` JS fallbacks) ONLY when `hasLargeSpatialTable(ir)` is true.
pub fn emitSimWasmMethods(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    if (!hasLargeSpatialTable(ir)) return;

    try out.appendSlice(
        gpa,
        "  sim.integratePosSimd = function(tableName, count, dt) {\n" ++
            "    const t = tableName ? sim.tables[tableName] : sim.hull;\n" ++
            "    if (!t || !t.x || !t.y || !t.vx || !t.vy) return 0;\n" ++
            "    const n = Math.min(count !== undefined ? (count | 0) : t.count, t.cap);\n" ++
            "    if (n <= 0) return 0;\n" ++
            "    if (t._simd && t._colOff && t.x instanceof Float32Array && t.y instanceof Float32Array && t.vx instanceof Float32Array && t.vy instanceof Float32Array) {\n" ++
            "      t._simd.simd_integrate_pos_f32(t._colOff.x, t._colOff.y, t._colOff.vx, t._colOff.vy, n, dt);\n" ++
            "      return n;\n" ++
            "    }\n" ++
            "    const x = t.x, y = t.y, vx = t.vx, vy = t.vy, dtf = Math.fround(dt);\n" ++
            "    for (let i = 0; i < n; i++) {\n" ++
            "      x[i] = Math.fround(x[i] + Math.fround(vx[i] * dtf));\n" ++
            "      y[i] = Math.fround(y[i] + Math.fround(vy[i] * dtf));\n" ++
            "    }\n" ++
            "    return n;\n" ++
            "  };\n" ++
            "  sim.queryRadiusSimd = function(tableName, count, cx, cy, radius, outSlots) {\n" ++
            "    const t = tableName ? sim.tables[tableName] : sim.hull;\n" ++
            "    if (!t || !t.x || !t.y || !(radius >= 0)) return 0;\n" ++
            "    const n = Math.min(count !== undefined ? (count | 0) : t.count, t.cap);\n" ++
            "    if (n <= 0 || (outSlots && outSlots.length === 0)) return 0;\n" ++
            "    const r2 = radius * radius;\n" ++
            "    if (t._simd && t._colOff && t.x instanceof Float32Array && t.y instanceof Float32Array) {\n" ++
            "      if (outSlots instanceof Uint32Array && outSlots.buffer === t.buf && outSlots.length >= n) {\n" ++
            "        return t._simd.simd_radius_mask_f32(t._colOff.x, t._colOff.y, n, cx, cy, r2, outSlots.byteOffset);\n" ++
            "      }\n" ++
            "      const hit = t._simd.simd_radius_mask_f32(t._colOff.x, t._colOff.y, n, cx, cy, r2, t._simdOutOff);\n" ++
            "      if (!outSlots) return hit;\n" ++
            "      const k = hit < outSlots.length ? hit : outSlots.length;\n" ++
            "      if (k > 0) {\n" ++
            "        if (outSlots instanceof Uint32Array) outSlots.set(t._simdOut.subarray(0, k));\n" ++
            "        else { const src = t._simdOut; for (let i = 0; i < k; i++) outSlots[i] = src[i]; }\n" ++
            "      }\n" ++
            "      return k;\n" ++
            "    }\n" ++
            "    const x = t.x, y = t.y, cxf = Math.fround(cx), cyf = Math.fround(cy), r2f = Math.fround(r2);\n" ++
            "    const maxOut = outSlots ? outSlots.length : n;\n" ++
            "    let k = 0;\n" ++
            "    for (let i = 0; i < n; i++) {\n" ++
            "      const dx = Math.fround(x[i] - cxf), dy = Math.fround(y[i] - cyf);\n" ++
            "      if (Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)) <= r2f) {\n" ++
            "        if (outSlots) { if (k >= maxOut) break; outSlots[k] = i; }\n" ++
            "        k++;\n" ++
            "      }\n" ++
            "    }\n" ++
            "    return k;\n" ++
            "  };\n",
    );
}
