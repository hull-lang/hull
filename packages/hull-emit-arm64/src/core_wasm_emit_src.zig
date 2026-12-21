//! Pure Layer 1 Slab Core Pass 3 Direct WebAssembly 2.0 Binary Emitter for M82 (`slab-arm64-wasm`).
//!
//! Reuses Pass 1 (`lex_into_soa`) + Pass 2 (`extract_tables_and_actions`) directly from
//! `core_e2e_src.PASS12_SOURCE` with ZERO duplication, adding LEB128 encoders (`emit_uleb128`,
//! `emit_sleb128`), Wasm section framing (`emit_section_header`), SoA layout computation,
//! and `compile_slab_to_wasm` emitting spec-compliant WebAssembly 2.0 `.wasm` modules directly
//! into `slab[0..out_len]` via 1-instruction `byte_set`/`byte_at`/`i64_at`/`i64_set`.

const e2e_src = @import("core_e2e_src.zig");

const WASM_HEADER_BYTES = [_]u8{ 0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00 };

/// Type section payload:
/// - type 0: () -> i32      (0x60, 0x00, 0x01, 0x7F)
/// - type 1: (i32) -> i32   (0x60, 0x01, 0x7F, 0x01, 0x7F)
const TYPE_SECTION_BYTES = [_]u8{
    0x02,
    0x60, 0x00, 0x01, 0x7F,
    0x60, 0x01, 0x7F, 0x01, 0x7F,
};

/// Function section payload: 6 functions mapped to [0, 0, 0, 0, 1, 1].
const FUNC_SECTION_BYTES = [_]u8{ 0x06, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01 };

/// Export section payload: exported linear memory + 6 metadata/layout query functions.
const EXPORT_SECTION_BYTES = blk: {
    const Entry = struct { name: []const u8, kind: u8, idx: u8 };
    const entries = [_]Entry{
        .{ .name = "memory", .kind = 0x02, .idx = 0 },
        .{ .name = "table_count", .kind = 0x00, .idx = 0 },
        .{ .name = "column_count", .kind = 0x00, .idx = 1 },
        .{ .name = "action_count", .kind = 0x00, .idx = 2 },
        .{ .name = "total_hull_bytes", .kind = 0x00, .idx = 3 },
        .{ .name = "table_capacity", .kind = 0x00, .idx = 4 },
        .{ .name = "table_stride_bytes", .kind = 0x00, .idx = 5 },
    };
    var len: usize = 1;
    for (entries) |e| len += 1 + e.name.len + 2;
    var out: [len]u8 = undefined;
    out[0] = entries.len;
    var p: usize = 1;
    for (entries) |e| {
        out[p] = @intCast(e.name.len);
        p += 1;
        @memcpy(out[p..][0..e.name.len], e.name);
        p += e.name.len;
        out[p] = e.kind;
        out[p + 1] = e.idx;
        p += 2;
    }
    break :blk out;
};

/// Compiles constant byte slices (with bit 63 clear per 8-byte chunk) at Zig comptime into
/// pure Slab Core `emit8` / `emit_packed` calls using decimal literals targeting `(out_ptr, p)`.
fn packBytes(comptime bytes: []const u8) []const u8 {
    @setEvalBranchQuota(50_000);
    const max_len = ((bytes.len + 7) / 8) * 64 + 65;
    comptime var buf: [max_len]u8 = undefined;
    buf[0] = '\n';
    comptime var out_len: usize = 1;
    comptime var i: usize = 0;
    while (i < bytes.len) {
        const n: usize = @min(8, bytes.len - i);
        const pfx = if (n == 8) "  p = emit8(out_ptr, p, " else "  p = emit_packed(out_ptr, p, ";
        @memcpy(buf[out_len..][0..pfx.len], pfx);
        out_len += pfx.len;
        out_len = writeDec(&buf, out_len, packWord(bytes[i..][0..n]));
        if (n == 8) {
            buf[out_len] = ')';
            buf[out_len + 1] = '\n';
            out_len += 2;
        } else {
            buf[out_len] = ',';
            buf[out_len + 1] = ' ';
            buf[out_len + 2] = @intCast('0' + n);
            buf[out_len + 3] = ')';
            buf[out_len + 4] = '\n';
            out_len += 5;
        }
        i += n;
    }
    const final = buf[0..out_len].*;
    return &final;
}

fn packWord(comptime slice: []const u8) u64 {
    var word: u64 = 0;
    for (slice, 0..) |b, j| {
        if (j == 7 and b >= 128) @compileError("packWord high byte must have bit 7 clear for i64 literal");
        word |= @as(u64, b) << @intCast(j * 8);
    }
    return word;
}

fn writeDec(buf: []u8, pos: usize, val: u64) usize {
    var tmp: [20]u8 = undefined;
    var ti: usize = 20;
    var v = val;
    if (v == 0) {
        ti -= 1;
        tmp[ti] = '0';
    } else {
        while (v > 0) {
            ti -= 1;
            tmp[ti] = @intCast('0' + (v % 10));
            v /= 10;
        }
    }
    const dlen = 20 - ti;
    @memcpy(buf[pos..][0..dlen], tmp[ti..20]);
    return pos + dlen;
}

fn comptimeDec(comptime val: usize) []const u8 {
    comptime var buf: [20]u8 = undefined;
    comptime var ti: usize = 20;
    comptime var v = val;
    if (v == 0) {
        ti -= 1;
        buf[ti] = '0';
    } else {
        while (v > 0) {
            ti -= 1;
            buf[ti] = @intCast('0' + (v % 10));
            v /= 10;
        }
    }
    const final = buf[ti..20].*;
    return &final;
}

/// Slab layout inside `SYS_mmap` RW buffer (`slab_ptr`, passed in `X2`):
/// - `hull + 0`:      emitted `.wasm` binary (`out_ptr`, 32 KiB)
/// - `hull + 32768`:  section payload scratch buffer (`sec_buf`, 16 KiB)
/// - `hull + 49152`:  function body scratch buffer (`fn_buf`, 16 KiB)
/// - `hull + 65536`:  Pass 2 SoA metadata (`meta_ptr`, 64 KiB):
///     +0..47103      tables/columns/actions SoA metadata (from PASS12_SOURCE)
///     +47104         counts[3] (tbl_count, col_count, act_count)
///     +47128         tbl_stride[256] (computed per-row byte stride per table)
/// - `hull + 131072`: Pass 1 SoA token arrays (`kinds[]`, `starts[]`, `lens[]`)
pub const PASS3_WASM_SOURCE =
    \\fn emit_packed(out_ptr: i64, pos: i64, w: i64, n: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut v: i64 = w
    \\  while (i < n) {
    \\    byte_set(out_ptr, pos + i, v & 255)
    \\    v = v >> 8
    \\    i += 1
    \\  }
    \\  return pos + n
    \\}
    \\
    \\fn emit8(out_ptr: i64, pos: i64, w: i64) -> i64 {
    \\  return emit_packed(out_ptr, pos, w, 8)
    \\}
    \\
    \\fn copy_bytes(dst: i64, dpos: i64, src: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  while (i < len) {
    \\    byte_set(dst, dpos + i, byte_at(src, i))
    \\    i += 1
    \\  }
    \\  return dpos + len
    \\}
    \\
    \\fn emit_uleb128(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  let mut v: i64 = val
    \\  let mut more: i64 = 1
    \\  let mut b: i64 = 0
    \\  while (more == 1) {
    \\    b = v & 127
    \\    v = v >> 7
    \\    if (v != 0) {
    \\      byte_set(out_ptr, p, b | 128)
    \\    } else {
    \\      byte_set(out_ptr, p, b)
    \\      more = 0
    \\    }
    \\    p += 1
    \\  }
    \\  return p
    \\}
    \\
    \\fn emit_sleb128(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  let mut v: i64 = val
    \\  let mut more: i64 = 1
    \\  let mut b: i64 = 0
    \\  while (more == 1) {
    \\    b = v & 127
    \\    v = v >> 7
    \\    if ((v == 0 and (b & 64) == 0) or (v == -1 and (b & 64) != 0)) {
    \\      byte_set(out_ptr, p, b)
    \\      more = 0
    \\    } else {
    \\      byte_set(out_ptr, p, b | 128)
    \\    }
    \\    p += 1
    \\  }
    \\  return p
    \\}
    \\
    \\fn emit_section_header(out_ptr: i64, pos: i64, sec_id: i64, payload_len: i64) -> i64 {
    \\  byte_set(out_ptr, pos, sec_id)
    \\  return emit_uleb128(out_ptr, pos + 1, payload_len)
    \\}
    \\
    \\fn elem_bytes(tid: i64) -> i64 {
    \\  if (tid == 5 or tid == 6) { return 1 }
    \\  if (tid == 7 or tid == 8) { return 2 }
    \\  if (tid == 4 or tid == 9 or tid == 10) { return 8 }
    \\  return 4
    \\}
    \\
    \\fn compute_layout(meta_ptr: i64) -> i64 {
    \\  let tbl_cf: i64 = meta_ptr + 6144
    \\  let tbl_cc: i64 = meta_ptr + 8192
    \\  let col_tid: i64 = meta_ptr + 26624
    \\  let col_len: i64 = meta_ptr + 34816
    \\  let counts: i64 = meta_ptr + 47104
    \\  let tbl_stride: i64 = meta_ptr + 47128
    \\  let tbl_count: i64 = i64_at(counts, 0)
    \\  let mut ti: i64 = 0
    \\  let mut total: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  let mut stride: i64 = 0
    \\  let mut eb: i64 = 0
    \\  while (ti < tbl_count) {
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    stride = 0
    \\    while (ci < c_end) {
    \\      eb = elem_bytes(i64_at(col_tid, ci))
    \\      stride += eb
    \\      total += i64_at(col_len, ci) * eb
    \\      ci += 1
    \\    }
    \\    i64_set(tbl_stride, ti, stride)
    \\    ti += 1
    \\  }
    \\  return total
    \\}
    \\
    \\fn emit_const_fn(sec_buf: i64, spos: i64, fn_buf: i64, val: i64) -> i64 {
    \\  byte_set(fn_buf, 0, 0)
    \\  byte_set(fn_buf, 1, 65)
    \\  let bp: i64 = emit_sleb128(fn_buf, 2, val)
    \\  byte_set(fn_buf, bp, 11)
    \\  let blen: i64 = bp + 1
    \\  let p: i64 = emit_uleb128(sec_buf, spos, blen)
    \\  return copy_bytes(sec_buf, p, fn_buf, blen)
    \\}
    \\
    \\fn emit_lookup_fn(sec_buf: i64, spos: i64, fn_buf: i64, vals_ptr: i64, count: i64, default_val: i64) -> i64 {
    \\  let mut bp: i64 = 1
    \\  byte_set(fn_buf, 0, 0)
    \\  let mut i: i64 = 0
    \\  while (i < count) {
    \\    byte_set(fn_buf, bp, 32)
    \\    byte_set(fn_buf, bp + 1, 0)
    \\    byte_set(fn_buf, bp + 2, 65)
    \\    bp = emit_sleb128(fn_buf, bp + 3, i)
    \\    byte_set(fn_buf, bp, 70)
    \\    byte_set(fn_buf, bp + 1, 4)
    \\    byte_set(fn_buf, bp + 2, 127)
    \\    byte_set(fn_buf, bp + 3, 65)
    \\    bp = emit_sleb128(fn_buf, bp + 4, i64_at(vals_ptr, i))
    \\    byte_set(fn_buf, bp, 5)
    \\    bp += 1
    \\    i += 1
    \\  }
    \\  byte_set(fn_buf, bp, 65)
    \\  bp = emit_sleb128(fn_buf, bp + 1, default_val)
    \\  i = 0
    \\  while (i < count) {
    \\    byte_set(fn_buf, bp, 11)
    \\    bp += 1
    \\    i += 1
    \\  }
    \\  byte_set(fn_buf, bp, 11)
    \\  bp += 1
    \\  let p: i64 = emit_uleb128(sec_buf, spos, bp)
    \\  return copy_bytes(sec_buf, p, fn_buf, bp)
    \\}
    \\
    \\fn emit_wasm_module(meta_ptr: i64, out_ptr: i64, sec_buf: i64, fn_buf: i64, hull_bytes: i64) -> i64 {
    \\  let tbl_cap: i64 = meta_ptr + 4096
    \\  let counts: i64 = meta_ptr + 47104
    \\  let tbl_stride: i64 = meta_ptr + 47128
    \\  let tbl_count: i64 = i64_at(counts, 0)
    \\  let col_count: i64 = i64_at(counts, 1)
    \\  let act_count: i64 = i64_at(counts, 2)
    \\  let mut p: i64 = 0
    \\
    \\  // Wasm 2.0 binary header: \0asm + version 1
++ packBytes(&WASM_HEADER_BYTES) ++
    \\  // Section 1: Type section
    \\  p = emit_section_header(out_ptr, p, 1,
++ comptimeDec(TYPE_SECTION_BYTES.len) ++
    \\)
++ packBytes(&TYPE_SECTION_BYTES) ++
    \\  // Section 3: Function section
    \\  p = emit_section_header(out_ptr, p, 3,
++ comptimeDec(FUNC_SECTION_BYTES.len) ++
    \\)
++ packBytes(&FUNC_SECTION_BYTES) ++
    \\  // Section 5: Memory section (minimum 1 x 64 KiB page)
    \\  let mut pages: i64 = (hull_bytes + 65535) / 65536
    \\  if (pages < 1) { pages = 1 }
    \\  byte_set(sec_buf, 0, 1)
    \\  byte_set(sec_buf, 1, 0)
    \\  let mem_len: i64 = emit_uleb128(sec_buf, 2, pages)
    \\  p = emit_section_header(out_ptr, p, 5, mem_len)
    \\  p = copy_bytes(out_ptr, p, sec_buf, mem_len)
    \\
    \\  // Section 7: Export section
    \\  p = emit_section_header(out_ptr, p, 7,
++ comptimeDec(EXPORT_SECTION_BYTES.len) ++
    \\)
++ packBytes(&EXPORT_SECTION_BYTES) ++
    \\  // Section 10: Code section (6 function bodies)
    \\  byte_set(sec_buf, 0, 6)
    \\  let mut sp: i64 = 1
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, tbl_count)
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, col_count)
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, act_count)
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, hull_bytes)
    \\  sp = emit_lookup_fn(sec_buf, sp, fn_buf, tbl_cap, tbl_count, -1)
    \\  sp = emit_lookup_fn(sec_buf, sp, fn_buf, tbl_stride, tbl_count, 0)
    \\  p = emit_section_header(out_ptr, p, 10, sp)
    \\  p = copy_bytes(out_ptr, p, sec_buf, sp)
    \\  return p
    \\}
    \\
    \\fn compile_slab_to_wasm(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let out_ptr: i64 = slab_ptr
    \\  let sec_buf: i64 = slab_ptr + 32768
    \\  let fn_buf: i64 = slab_ptr + 49152
    \\  let meta_ptr: i64 = slab_ptr + 65536
    \\  let stride: i64 = (src_len + 16) << 3
    \\  let kinds_ptr: i64 = slab_ptr + 131072
    \\  let starts_ptr: i64 = kinds_ptr + stride
    \\  let lens_ptr: i64 = starts_ptr + stride
    \\  let tok_count: i64 = lex_into_soa(src_ptr, src_len, kinds_ptr, starts_ptr, lens_ptr)
    \\  extract_tables_and_actions(src_ptr, kinds_ptr, starts_ptr, lens_ptr, tok_count, meta_ptr)
    \\  let hull_bytes: i64 = compute_layout(meta_ptr)
    \\  return emit_wasm_module(meta_ptr, out_ptr, sec_buf, fn_buf, hull_bytes)
    \\}
;

pub const SLAB_WASM_CORE_SOURCE = e2e_src.PASS12_SOURCE ++ "\n" ++ PASS3_WASM_SOURCE;
