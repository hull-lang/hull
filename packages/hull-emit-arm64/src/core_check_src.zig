//! Pure Layer 1 Slab Core Pass 3 Static Verifier source for M77 (`slab-arm64-check`).
//!
//! Reuses Pass 1 (`lex_into_soa`) + Pass 2 (`extract_tables_and_actions`) directly from
//! `core_e2e_src.PASS12_SOURCE` with ZERO duplication, adding `verify_tokens`,
//! `compute_hull_bytes`, `emit_check_json`, and `check_slab_file` to form
//! `SLAB_CHECK_CORE_SOURCE`.

const e2e_src = @import("core_e2e_src.zig");

/// Compiles a 7-bit ASCII string literal at Zig comptime into pure Slab Core
/// `emit8` / `emit_packed` calls targeting `(out_ptr, p)`.
fn packEmit(comptime text: []const u8) []const u8 {
    @setEvalBranchQuota(50_000);
    const max_len = ((text.len + 7) / 8) * 64 + 65;
    comptime var buf: [max_len]u8 = undefined;
    buf[0] = '\n';
    comptime var out_len: usize = 1;
    comptime var i: usize = 0;
    while (i < text.len) {
        const n: usize = @min(8, text.len - i);
        const pfx = if (n == 8) "  p = emit8(out_ptr, p, " else "  p = emit_packed(out_ptr, p, ";
        @memcpy(buf[out_len..][0..pfx.len], pfx);
        out_len += pfx.len;
        out_len = writeDec(&buf, out_len, packWord(text[i..][0..n]));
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
        if (b >= 128) @compileError("packEmit requires 7-bit ASCII");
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

/// Slab layout inside `SYS_mmap` RW buffer (`slab_ptr`, passed in `X2`):
/// - `hull + 0`:      emitted JSON verification report (`out_ptr`, 64 KiB)
/// - `hull + 65536`:  Pass 2 SoA metadata (`meta_ptr`, 64 KiB):
///     +0..47103      tables/columns/actions SoA metadata (from PASS12_SOURCE)
///     +47104         counts[3] (tbl_count, col_count, act_count)
///     +47128         vinfo[3]  (errors, first_err_byte, first_err_code)
///     +49152         dstack_kind[2048] (expected closing token kind bytes)
///     +51200         dstack_off[1792]  (opener byte offsets as i64)
/// - `hull + 131072`: Pass 1 SoA token arrays (`kinds[]`, `starts[]`, `lens[]`)
pub const PASS3_CHECK_SOURCE =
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
    \\fn emit_u64(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  if (val == 0) {
    \\    byte_set(out_ptr, pos, 48)
    \\    return pos + 1
    \\  }
    \\  let mut n: i64 = val
    \\  let mut end: i64 = pos
    \\  while (n > 0) {
    \\    byte_set(out_ptr, end, 48 + (n % 10))
    \\    n = n / 10
    \\    end += 1
    \\  }
    \\  let mut lo: i64 = pos
    \\  let mut hi: i64 = end - 1
    \\  let mut tmp: i64 = 0
    \\  while (lo < hi) {
    \\    tmp = byte_at(out_ptr, lo)
    \\    byte_set(out_ptr, lo, byte_at(out_ptr, hi))
    \\    byte_set(out_ptr, hi, tmp)
    \\    lo += 1
    \\    hi -= 1
    \\  }
    \\  return end
    \\}
    \\
    \\fn elem_bytes(tid: i64) -> i64 {
    \\  if (tid == 5 or tid == 6) { return 1 }
    \\  if (tid == 7 or tid == 8) { return 2 }
    \\  if (tid == 4 or tid == 9 or tid == 10) { return 8 }
    \\  return 4
    \\}
    \\
    \\fn verify_tokens(kinds_ptr: i64, starts_ptr: i64, tok_count: i64, meta_ptr: i64) -> i64 {
    \\  let vinfo: i64 = meta_ptr + 47128
    \\  let dstack_kind: i64 = meta_ptr + 49152
    \\  let dstack_off: i64 = meta_ptr + 51200
    \\  let mut i: i64 = 0
    \\  let mut sp: i64 = 0
    \\  let mut errors: i64 = 0
    \\  let mut first_byte: i64 = 0
    \\  let mut first_code: i64 = 0
    \\  let mut k: i64 = 0
    \\
    \\  while (i < tok_count) {
    \\    k = i64_at(kinds_ptr, i)
    \\    if (k == 7) {
    \\      if (sp < 1792) {
    \\        byte_set(dstack_kind, sp, 8)
    \\        i64_set(dstack_off, sp, i64_at(starts_ptr, i))
    \\      }
    \\      sp += 1
    \\    } else if (k == 9) {
    \\      if (sp < 1792) {
    \\        byte_set(dstack_kind, sp, 10)
    \\        i64_set(dstack_off, sp, i64_at(starts_ptr, i))
    \\      }
    \\      sp += 1
    \\    } else if (k == 11) {
    \\      if (sp < 1792) {
    \\        byte_set(dstack_kind, sp, 12)
    \\        i64_set(dstack_off, sp, i64_at(starts_ptr, i))
    \\      }
    \\      sp += 1
    \\    } else if (k == 8 or k == 10 or k == 12) {
    \\      if (sp == 0) {
    \\        errors += 1
    \\        if (first_code == 0) {
    \\          first_code = 2
    \\          first_byte = i64_at(starts_ptr, i)
    \\        }
    \\      } else {
    \\        sp -= 1
    \\        if (sp < 1792 and byte_at(dstack_kind, sp) != k) {
    \\          errors += 1
    \\          if (first_code == 0) {
    \\            first_code = 3
    \\            first_byte = i64_at(starts_ptr, i)
    \\          }
    \\        }
    \\      }
    \\    } else if (k == 14) {
    \\      errors += 1
    \\      if (first_code == 0) {
    \\        first_code = 1
    \\        first_byte = i64_at(starts_ptr, i)
    \\      }
    \\    }
    \\    i += 1
    \\  }
    \\
    \\  if (sp > 0) {
    \\    errors += sp
    \\    if (first_code == 0) {
    \\      first_code = 4
    \\      if (sp <= 1792) {
    \\        first_byte = i64_at(dstack_off, sp - 1)
    \\      }
    \\    }
    \\  }
    \\
    \\  i64_set(vinfo, 0, errors)
    \\  i64_set(vinfo, 1, first_byte)
    \\  i64_set(vinfo, 2, first_code)
    \\  return errors
    \\}
    \\
    \\fn compute_hull_bytes(meta_ptr: i64) -> i64 {
    \\  let col_tid: i64 = meta_ptr + 26624
    \\  let col_len: i64 = meta_ptr + 34816
    \\  let counts: i64 = meta_ptr + 47104
    \\  let col_count: i64 = i64_at(counts, 1)
    \\  let mut ci: i64 = 0
    \\  let mut total: i64 = 0
    \\  while (ci < col_count) {
    \\    total += i64_at(col_len, ci) * elem_bytes(i64_at(col_tid, ci))
    \\    ci += 1
    \\  }
    \\  return total
    \\}
    \\
    \\fn emit_err_code(out_ptr: i64, pos: i64, code: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  if (code == 1) {
++ packEmit("E_SYNTAX_SEMICOLON") ++
    \\  } else if (code == 2) {
++ packEmit("E_SYNTAX_UNMATCHED_CLOSE") ++
    \\  } else if (code == 3) {
++ packEmit("E_SYNTAX_MISMATCH") ++
    \\  } else {
++ packEmit("E_SYNTAX_UNCLOSED") ++
    \\  }
    \\  return p
    \\}
    \\
    \\fn emit_check_json(out_ptr: i64, meta_ptr: i64, tok_count: i64, hull_bytes: i64) -> i64 {
    \\  let counts: i64 = meta_ptr + 47104
    \\  let vinfo: i64 = meta_ptr + 47128
    \\  let errors: i64 = i64_at(vinfo, 0)
    \\  let mut p: i64 = 0
    \\  if (errors == 0) {
++ packEmit("{\"ok\":true,\"tokens\":") ++
    \\  } else {
++ packEmit("{\"ok\":false,\"tokens\":") ++
    \\  }
    \\  p = emit_u64(out_ptr, p, tok_count)
++ packEmit(",\"tables\":") ++
    \\  p = emit_u64(out_ptr, p, i64_at(counts, 0))
++ packEmit(",\"columns\":") ++
    \\  p = emit_u64(out_ptr, p, i64_at(counts, 1))
++ packEmit(",\"actions\":") ++
    \\  p = emit_u64(out_ptr, p, i64_at(counts, 2))
++ packEmit(",\"hull_bytes\":") ++
    \\  p = emit_u64(out_ptr, p, hull_bytes)
++ packEmit(",\"errors\":") ++
    \\  p = emit_u64(out_ptr, p, errors)
    \\  if (errors > 0) {
++ packEmit(",\"first_err_byte\":") ++
    \\    p = emit_u64(out_ptr, p, i64_at(vinfo, 1))
++ packEmit(",\"code\":\"") ++
    \\    p = emit_err_code(out_ptr, p, i64_at(vinfo, 2))
    \\    byte_set(out_ptr, p, 34)
    \\    p += 1
    \\  }
    \\  byte_set(out_ptr, p, 125)
    \\  byte_set(out_ptr, p + 1, 10)
    \\  p += 2
    \\  if (errors > 0) { return -p }
    \\  return p
    \\}
    \\
    \\fn check_slab_file(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let out_ptr: i64 = slab_ptr
    \\  let meta_ptr: i64 = slab_ptr + 65536
    \\  let stride: i64 = (src_len + 16) << 3
    \\  let kinds_ptr: i64 = slab_ptr + 131072
    \\  let starts_ptr: i64 = kinds_ptr + stride
    \\  let lens_ptr: i64 = starts_ptr + stride
    \\  let tok_count: i64 = lex_into_soa(src_ptr, src_len, kinds_ptr, starts_ptr, lens_ptr)
    \\  extract_tables_and_actions(src_ptr, kinds_ptr, starts_ptr, lens_ptr, tok_count, meta_ptr)
    \\  verify_tokens(kinds_ptr, starts_ptr, tok_count, meta_ptr)
    \\  let hull_bytes: i64 = compute_hull_bytes(meta_ptr)
    \\  return emit_check_json(out_ptr, meta_ptr, tok_count, hull_bytes)
    \\}
;

pub const SLAB_CHECK_CORE_SOURCE = e2e_src.PASS12_SOURCE ++ "\n" ++ PASS3_CHECK_SOURCE;
