//! Pure Layer 1 Slab-to-WebAssembly 2.0 Cross-Compiler Source for M104 (`wasm_from_gen3`).
//!
//! Concatenates `core_gen3_wasm_parse_src.PASS12_GEN3_SOURCE` with Pass 3 (SoA layout +
//! LEB128 + WebAssembly 2.0 binary section emitter + `compile_slab_v3_to_macho` CLI entry).
//! Every function uses `<= 4` parameters and `<= 8` total locals (`params + unique locals`),
//! compiling cleanly under unmodified bare-metal `gen3` (`SHA-256 = 2449e287...`, 0 `.dylib`).

const parse_src = @import("core_gen3_wasm_parse_src.zig");

const WASM_HEADER_BYTES = [_]u8{ 0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00 };

/// Type section payload: type 0 `() -> i32`, type 1 `(i32) -> i32`.
const TYPE_SECTION_BYTES = [_]u8{
    0x02,
    0x60, 0x00, 0x01, 0x7F,
    0x60, 0x01, 0x7F, 0x01, 0x7F,
};

/// Function section payload: 6 functions mapped to type indices [0, 0, 0, 0, 1, 1].
const FUNC_SECTION_BYTES = [_]u8{ 0x06, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01 };

/// Export section payload: linear `memory` + 6 SoA layout/metadata query functions.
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

/// 1 MiB RW slab layout (`slab_ptr`, passed in `X2` by `gen3`'s CLI `_start`):
/// - `hull + 0..32767`:       emitted `.wasm` binary (`out_ptr`)
/// - `hull + 32768..49151`:   section payload scratch (`sec_buf`)
/// - `hull + 49152..65535`:   function body scratch (`fn_buf`)
/// - `hull + 65536..65791`:   compiler state `st[0..16]`:
///     0=src_ptr, 1=src_len, 2=slab_ptr, 3=kinds, 4=starts, 5=lens, 6=tok_count,
///     7=tbl_count, 8=col_count, 9=act_count, 10=hull_bytes,
///     11=tbl_cap, 12=tbl_cf, 13=tbl_cc, 14=tbl_stride, 15=col_tid, 16=col_len
/// - `hull + 65792..90367`:   tables (256 x 4 x i64) + columns (1024 x 2 x i64)
/// - `hull + 131072..917503`: SoA token arrays (`kinds/starts/lens[32768]`)
pub const PASS3_GEN3_WASM_SOURCE =
    \\// --- Pass 3: SoA Layout + WebAssembly 2.0 Binary Emitter (each fn <= 8 locals) ---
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
    \\fn emit8(out_ptr: i64, pos: i64, w: i64) -> i64 { return emit_packed(out_ptr, pos, w, 8) }
    \\fn copy_bytes(dst: i64, dpos: i64, src: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  while (i < len) {
    \\    byte_set(dst, dpos + i, byte_at(src, i))
    \\    i += 1
    \\  }
    \\  return dpos + len
    \\}
    \\fn emit_uleb128(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  let mut v: i64 = val
    \\  let mut more: i64 = 1
    \\  let mut b: i64 = 0
    \\  while (more == 1) {
    \\    b = v & 127
    \\    v = v >> 7
    \\    if (v != 0) { byte_set(out_ptr, p, b | 128) }
    \\    else { byte_set(out_ptr, p, b) more = 0 }
    \\    p += 1
    \\  }
    \\  return p
    \\}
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
    \\    } else { byte_set(out_ptr, p, b | 128) }
    \\    p += 1
    \\  }
    \\  return p
    \\}
    \\fn emit_sec_hdr(out_ptr: i64, pos: i64, sec_id: i64, payload_len: i64) -> i64 {
    \\  byte_set(out_ptr, pos, sec_id)
    \\  return emit_uleb128(out_ptr, pos + 1, payload_len)
    \\}
    \\fn elem_bytes(tid: i64) -> i64 {
    \\  if (tid == 5 or tid == 6) { return 1 }
    \\  if (tid == 7 or tid == 8) { return 2 }
    \\  if (tid == 4 or tid == 9 or tid == 10) { return 8 }
    \\  return 4
    \\}
    \\fn compute_layout(st: i64) -> i64 {
    \\  let mut ti: i64 = 0
    \\  let mut total: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  let mut stride: i64 = 0
    \\  let mut eb: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
    \\    ci = i64_at(i64_at(st, 12), ti)
    \\    c_end = ci + i64_at(i64_at(st, 13), ti)
    \\    stride = 0
    \\    while (ci < c_end) {
    \\      eb = elem_bytes(i64_at(i64_at(st, 15), ci))
    \\      stride += eb
    \\      total += i64_at(i64_at(st, 16), ci) * eb
    \\      ci += 1
    \\    }
    \\    i64_set(i64_at(st, 14), ti, stride)
    \\    ti += 1
    \\  }
    \\  i64_set(st, 10, total)
    \\  return total
    \\}
    \\fn emit_const_fn(sec_buf: i64, spos: i64, fn_buf: i64, val: i64) -> i64 {
    \\  byte_set(fn_buf, 0, 0)
    \\  byte_set(fn_buf, 1, 65)
    \\  let bp: i64 = emit_sleb128(fn_buf, 2, val)
    \\  byte_set(fn_buf, bp, 11)
    \\  let blen: i64 = bp + 1
    \\  let p: i64 = emit_uleb128(sec_buf, spos, blen)
    \\  return copy_bytes(sec_buf, p, fn_buf, blen)
    \\}
    \\fn emit_lookup_fn(st: i64, spos: i64, vals_ptr: i64, default_val: i64) -> i64 {
    \\  let fn_buf: i64 = i64_at(st, 2) + 49152
    \\  let count: i64 = i64_at(st, 7)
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
    \\  while (i < count) { byte_set(fn_buf, bp, 11) bp += 1 i += 1 }
    \\  byte_set(fn_buf, bp, 11)
    \\  bp += 1
    \\  return copy_bytes(i64_at(st, 2) + 32768, emit_uleb128(i64_at(st, 2) + 32768, spos, bp), fn_buf, bp)
    \\}
    \\fn emit_wasm_prefix(out_ptr: i64) -> i64 {
    \\  let mut p: i64 = 0
++ packBytes(&WASM_HEADER_BYTES) ++
    \\  p = emit_sec_hdr(out_ptr, p, 1,
++ comptimeDec(TYPE_SECTION_BYTES.len) ++
    \\)
++ packBytes(&TYPE_SECTION_BYTES) ++
    \\  p = emit_sec_hdr(out_ptr, p, 3,
++ comptimeDec(FUNC_SECTION_BYTES.len) ++
    \\)
++ packBytes(&FUNC_SECTION_BYTES) ++
    \\  return p
    \\}
    \\fn emit_wasm_exports(out_ptr: i64, pos: i64) -> i64 {
    \\  let mut p: i64 = emit_sec_hdr(out_ptr, pos, 7,
++ comptimeDec(EXPORT_SECTION_BYTES.len) ++
    \\)
++ packBytes(&EXPORT_SECTION_BYTES) ++
    \\  return p
    \\}
    \\fn emit_wasm_module(st: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let sec_buf: i64 = out_ptr + 32768
    \\  let fn_buf: i64 = out_ptr + 49152
    \\  let mut p: i64 = emit_wasm_prefix(out_ptr)
    \\  let mut pages: i64 = (i64_at(st, 10) + 65535) / 65536
    \\  if (pages < 1) { pages = 1 }
    \\  byte_set(sec_buf, 0, 1)
    \\  byte_set(sec_buf, 1, 0)
    \\  let mut sp: i64 = emit_uleb128(sec_buf, 2, pages)
    \\  p = emit_sec_hdr(out_ptr, p, 5, sp)
    \\  p = copy_bytes(out_ptr, p, sec_buf, sp)
    \\  p = emit_wasm_exports(out_ptr, p)
    \\  byte_set(sec_buf, 0, 6)
    \\  sp = 1
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, i64_at(st, 7))
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, i64_at(st, 8))
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, i64_at(st, 9))
    \\  sp = emit_const_fn(sec_buf, sp, fn_buf, i64_at(st, 10))
    \\  sp = emit_lookup_fn(st, sp, i64_at(st, 11), -1)
    \\  sp = emit_lookup_fn(st, sp, i64_at(st, 14), 0)
    \\  p = emit_sec_hdr(out_ptr, p, 10, sp)
    \\  return copy_bytes(out_ptr, p, sec_buf, sp)
    \\}
    \\fn init_wasm_state(st: i64, src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  i64_set(st, 0, src_ptr)
    \\  i64_set(st, 1, src_len)
    \\  i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 131072)
    \\  i64_set(st, 4, slab_ptr + 393216)
    \\  i64_set(st, 5, slab_ptr + 655360)
    \\  i64_set(st, 6, 0)
    \\  i64_set(st, 7, 0)
    \\  i64_set(st, 8, 0)
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 10, 0)
    \\  i64_set(st, 11, slab_ptr + 65792)
    \\  i64_set(st, 12, slab_ptr + 67840)
    \\  i64_set(st, 13, slab_ptr + 69888)
    \\  i64_set(st, 14, slab_ptr + 71936)
    \\  i64_set(st, 15, slab_ptr + 73984)
    \\  i64_set(st, 16, slab_ptr + 82176)
    \\  return st
    \\}
    \\fn compile_slab_v3_to_macho(in_ptr: i64, in_len: i64, slab_ptr: i64) -> i64 {
    \\  let st: i64 = slab_ptr + 65536
    \\  init_wasm_state(st, in_ptr, in_len, slab_ptr)
    \\  lex_all(st)
    \\  extract_all(st)
    \\  compute_layout(st)
    \\  return emit_wasm_module(st)
    \\}
;

pub const SLAB_GEN3_WASM_SOURCE = parse_src.PASS12_GEN3_SOURCE ++ "\n" ++ PASS3_GEN3_WASM_SOURCE;
