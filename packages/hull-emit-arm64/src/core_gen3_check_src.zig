//! Pure Layer 1 Slab Static Verifier CLI Source for M118 (`check_from_gen3`).
//!
//! Reuses `core_gen3_wasm_parse_src.PASS12_GEN3_SOURCE` with ZERO duplication and adds
//! Pass 3 (syntax delimiter/semicolon checks, duplicate table/column/action checks,
//! empty-table check, raw `[cap, ring]` capacity & power-of-2 checks, `budget.hull_bytes`
//! enforcement, and `compile_slab_v3_to_macho` CLI entry).
//! Every function uses `<= 4` parameters and `<= 8` total locals (`params + unique locals`),
//! compiling cleanly under unmodified bare-metal `gen3` (`SHA-256 = 2449e287...`, 0 `.dylib`).

const parse_src = @import("core_gen3_wasm_parse_src.zig");

fn packWord(comptime slice: []const u8) u64 {
    var word: u64 = 0;
    for (slice, 0..) |b, j| {
        if (j == 7 and b >= 128) @compileError("packWord high byte must have bit 7 clear");
        word |= @as(u64, b) << @intCast(j * 8);
    }
    return word;
}

fn writeDec(buf: []u8, pos: usize, val: u64) usize {
    var tmp: [20]u8 = undefined;
    var ti: usize = 20;
    var v = val;
    while (true) {
        ti -= 1;
        tmp[ti] = @intCast('0' + (v % 10));
        v /= 10;
        if (v == 0) break;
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
            @memcpy(buf[out_len..][0..2], ")\n");
            out_len += 2;
        } else {
            buf[out_len] = ',';
            buf[out_len + 1] = ' ';
            buf[out_len + 2] = @intCast('0' + n);
            @memcpy(buf[out_len + 3 ..][0..2], ")\n");
            out_len += 5;
        }
        i += n;
    }
    const final = buf[0..out_len].*;
    return &final;
}

fn packCase(comptime code_str: []const u8, comptime tag: []const u8) []const u8 {
    return "  if (code == " ++ code_str ++ ") {" ++ packBytes(tag) ++ "    return p\n  }\n";
}

/// 1 MiB RW slab layout (`slab_ptr`, passed in `X2` by `gen3`'s CLI `_start`):
/// - `hull + 0..65535`:       emitted verification report (`out_ptr`)
/// - `hull + 65536..65791`:   verifier state `st[0..24]`:
///     0=src_ptr, 1=src_len, 2=slab_ptr, 3=kinds, 4=starts, 5=lens, 6=tok_count,
///     7=tbl_count, 8=col_count, 9=act_count, 10=unused,
///     11=tbl_cap, 12=tbl_cf, 13=tbl_cc, 14=tbl_stride, 15=col_tid, 16=col_len,
///     17=tbl_ntok, 18=col_ntok, 19=act_ntok,
///     20=err_count, 21=diag_ptr, 22=diag_len, 23=budget_slab, 24=hull_bytes
/// - `hull + 65792..102655`:  tables/columns/actions metadata arrays
/// - `hull + 104448..131071`: scratch diagnostic lines buffer (`diag_ptr`, 26 KiB)
/// - `hull + 131072..917503`: SoA token arrays (`kinds/starts/lens[32768]`)
/// - `hull + 917504..921599`: delimiter stack (`dstack[4096]`)
pub const PASS3_GEN3_CHECK_SOURCE =
    \\// --- Pass 3: Static Semantic & Structural Verifier (each fn <= 4 params, <= 8 locals) ---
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
    \\fn emit_tok_to(st: i64, out_ptr: i64, pos: i64, tok_idx: i64) -> i64 {
    \\  let src: i64 = i64_at(st, 0)
    \\  let s: i64 = i64_at(i64_at(st, 4), tok_idx)
    \\  let l: i64 = i64_at(i64_at(st, 5), tok_idx)
    \\  let mut i: i64 = 0
    \\  while (i < l) { byte_set(out_ptr, pos + i, byte_at(src, s + i)) i += 1 }
    \\  return pos + l
    \\}
    \\fn emit_u64(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  if (val == 0) { byte_set(out_ptr, pos, 48) return pos + 1 }
    \\  let mut n: i64 = val
    \\  let mut end: i64 = pos
    \\  while (n > 0) { byte_set(out_ptr, end, 48 + (n % 10)) n = n / 10 end += 1 }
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
    \\fn tok_eq(st: i64, t1: i64, t2: i64) -> i64 {
    \\  let l1: i64 = i64_at(i64_at(st, 5), t1)
    \\  if (l1 != i64_at(i64_at(st, 5), t2)) { return 0 }
    \\  let src: i64 = i64_at(st, 0)
    \\  let s1: i64 = i64_at(i64_at(st, 4), t1)
    \\  let s2: i64 = i64_at(i64_at(st, 4), t2)
    \\  let mut i: i64 = 0
    \\  while (i < l1) {
    \\    if (byte_at(src, s1 + i) != byte_at(src, s2 + i)) { return 0 }
    \\    i += 1
    \\  }
    \\  return 1
    \\}
    \\fn is_kw_ring(p: i64, s: i64, l: i64) -> i64 {
    \\  if (l == 4 and byte_at(p, s) == 114 and byte_at(p, s + 1) == 105 and byte_at(p, s + 2) == 110 and byte_at(p, s + 3) == 103) { return 1 }
    \\  return 0
    \\}
    \\fn is_kw_budget(p: i64, s: i64, l: i64) -> i64 {
    \\  if (l == 6 and byte_at(p, s) == 98 and byte_at(p, s + 1) == 117 and byte_at(p, s + 2) == 100 and byte_at(p, s + 3) == 103 and byte_at(p, s + 4) == 101 and byte_at(p, s + 5) == 116) { return 1 }
    \\  return 0
    \\}
    \\fn is_kw_hull_bytes(p: i64, s: i64, l: i64) -> i64 {
    \\  if (l != 10) { return 0 }
    \\  if (byte_at(p, s) != 104 or byte_at(p, s + 1) != 117 or byte_at(p, s + 2) != 108 or byte_at(p, s + 3) != 108 or byte_at(p, s + 4) != 95) { return 0 }
    \\  if (byte_at(p, s + 5) != 98 or byte_at(p, s + 6) != 121 or byte_at(p, s + 7) != 116 or byte_at(p, s + 8) != 101 or byte_at(p, s + 9) != 115) { return 0 }
    \\  return 1
    \\}
    \\fn elem_bytes(tid: i64) -> i64 {
    \\  if (tid == 5 or tid == 6) { return 1 }
    \\  if (tid == 7 or tid == 8) { return 2 }
    \\  if (tid == 4 or tid == 9 or tid == 10) { return 8 }
    \\  return 4
    \\}
    \\fn compute_hull_bytes(st: i64) -> i64 {
    \\  let cc: i64 = i64_at(st, 8)
    \\  let mut ci: i64 = 0
    \\  let mut total: i64 = 0
    \\  while (ci < cc) {
    \\    total += i64_at(i64_at(st, 16), ci) * elem_bytes(i64_at(i64_at(st, 15), ci))
    \\    ci += 1
    \\  }
    \\  return total
    \\}
    \\fn parse_size_tok(src: i64, s: i64, l: i64) -> i64 {
    \\  let val: i64 = parse_uint(src, s, l)
    \\  let mut i: i64 = 0
    \\  let mut c: i64 = 0
    \\  while (i < l) {
    \\    c = byte_at(src, s + i)
    \\    if (c == 75 or c == 107) { return val * 1024 }
    \\    if (c == 77 or c == 109) { return val * 1048576 }
    \\    if (c == 71 or c == 103) { return val * 1073741824 }
    \\    i += 1
    \\  }
    \\  return val
    \\}
    \\fn scan_budget_body(st: i64, start_idx: i64) -> i64 {
    \\  let mut i: i64 = start_idx + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  let mut nxt: i64 = 0
    \\  while (i < i64_at(st, 6) and depth > 0) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == 7) { depth += 1 }
    \\    else if (k == 8) { depth -= 1 }
    \\    else if (depth == 1 and k == 1 and is_kw_hull_bytes(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i)) == 1) {
    \\      nxt = skip_comments(st, i + 1)
    \\      if (tk_at(st, nxt) == 13) {
    \\        nxt = skip_comments(st, nxt + 1)
    \\        if (tk_at(st, nxt) == 3) { return parse_size_tok(i64_at(st, 0), i64_at(i64_at(st, 4), nxt), i64_at(i64_at(st, 5), nxt)) }
    \\      }
    \\    }
    \\    i += 1
    \\  }
    \\  return 0
    \\}
    \\fn find_budget_slab(st: i64) -> i64 {
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = 0
    \\  let mut depth: i64 = 0
    \\  let mut k: i64 = 0
    \\  let mut nxt: i64 = 0
    \\  while (i < tc) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == 7) { depth += 1 }
    \\    else if (k == 8) { depth -= 1 }
    \\    else if (depth == 0 and k == 1 and is_kw_budget(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i)) == 1) {
    \\      nxt = skip_comments(st, i + 1)
    \\      if (tk_at(st, nxt) == 7) {
    \\        nxt = scan_budget_body(st, nxt)
    \\        if (nxt > 0) { return nxt }
    \\      }
    \\    }
    \\    i += 1
    \\  }
    \\  return 0
    \\}
    \\fn emit_err_tag(out_ptr: i64, pos: i64, code: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\
++ packCase("1", "E_DUP_TABLE")
++ packCase("2", "E_DUP_COLUMN")
++ packCase("3", "E_DUP_ACTION")
++ packCase("4", "E_EMPTY_TABLE")
++ packCase("5", "E_BAD_CAPACITY")
++ packCase("6", "E_RING_NOT_POW2")
++ packCase("7", "E_HULL_BUDGET")
++ packCase("8", "E_SYNTAX_SEMICOLON")
++ packCase("9", "E_SYNTAX_UNMATCHED_CLOSE")
++ packCase("10", "E_SYNTAX_MISMATCH")
++ packBytes("E_SYNTAX_UNCLOSED") ++
    \\  return p
    \\}
    \\fn add_diag(st: i64, code: i64, t1: i64, t2: i64) -> i64 {
    \\  i64_set(st, 20, i64_at(st, 20) + 1)
    \\  let mut p: i64 = i64_at(st, 22)
    \\  if (p < 24576) {
    \\    let out_ptr: i64 = i64_at(st, 21)
    \\    p = emit_err_tag(out_ptr, p, code)
    \\    if (t1 >= 0) { byte_set(out_ptr, p, 32) p = emit_tok_to(st, out_ptr, p + 1, t1) }
    \\    if (t2 >= 0) { byte_set(out_ptr, p, 46) p = emit_tok_to(st, out_ptr, p + 1, t2) }
    \\    byte_set(out_ptr, p, 10)
    \\    i64_set(st, 22, p + 1)
    \\  }
    \\  return i64_at(st, 20)
    \\}
    \\fn add_budget_err(st: i64, actual: i64, limit: i64) -> i64 {
    \\  i64_set(st, 20, i64_at(st, 20) + 1)
    \\  let mut p: i64 = i64_at(st, 22)
    \\  if (p < 24576) {
    \\    let out_ptr: i64 = i64_at(st, 21)
    \\    p = emit_err_tag(out_ptr, p, 7)
    \\    byte_set(out_ptr, p, 32)
    \\    p = emit_u64(out_ptr, p + 1, actual)
    \\    byte_set(out_ptr, p, 47)
    \\    p = emit_u64(out_ptr, p + 1, limit)
    \\    byte_set(out_ptr, p, 10)
    \\    i64_set(st, 22, p + 1)
    \\  }
    \\  return i64_at(st, 20)
    \\}
    \\fn verify_syntax(st: i64) -> i64 {
    \\  let dstack: i64 = i64_at(st, 2) + 917504
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = 0
    \\  let mut sp: i64 = 0
    \\  let mut k: i64 = 0
    \\  while (i < tc) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == 7 or k == 9 or k == 11) {
    \\      if (sp < 4096) { byte_set(dstack, sp, k + 1) }
    \\      sp += 1
    \\    } else if (k == 8 or k == 10 or k == 12) {
    \\      if (sp == 0) { add_diag(st, 9, -1, -1) }
    \\      else {
    \\        sp -= 1
    \\        if (sp < 4096 and byte_at(dstack, sp) != k) { add_diag(st, 10, -1, -1) }
    \\      }
    \\    } else if (k == 14) { add_diag(st, 8, -1, -1) }
    \\    i += 1
    \\  }
    \\  while (sp > 0) { add_diag(st, 11, -1, -1) sp -= 1 }
    \\  return i64_at(st, 20)
    \\}
    \\fn check_dup_names(st: i64, ntok_ptr: i64, count: i64, code: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut j: i64 = 0
    \\  let mut dup: i64 = 0
    \\  while (i < count) {
    \\    j = 0
    \\    dup = 0
    \\    while (j < i and dup == 0) {
    \\      if (tok_eq(st, i64_at(ntok_ptr, j), i64_at(ntok_ptr, i)) == 1) {
    \\        add_diag(st, code, i64_at(ntok_ptr, i), -1)
    \\        dup = 1
    \\      }
    \\      j += 1
    \\    }
    \\    i += 1
    \\  }
    \\  return i64_at(st, 20)
    \\}
    \\fn check_table_cols(st: i64, ti: i64) -> i64 {
    \\  let tnt: i64 = i64_at(i64_at(st, 17), ti)
    \\  let cf: i64 = i64_at(i64_at(st, 12), ti)
    \\  let cend: i64 = cf + i64_at(i64_at(st, 13), ti)
    \\  if (cf == cend) { add_diag(st, 4, tnt, -1) }
    \\  let mut ci: i64 = cf
    \\  let mut cj: i64 = 0
    \\  let mut dup: i64 = 0
    \\  while (ci < cend) {
    \\    cj = cf
    \\    dup = 0
    \\    while (cj < ci and dup == 0) {
    \\      if (tok_eq(st, i64_at(i64_at(st, 18), cj), i64_at(i64_at(st, 18), ci)) == 1) {
    \\        add_diag(st, 2, tnt, i64_at(i64_at(st, 18), ci))
    \\        dup = 1
    \\      }
    \\      cj += 1
    \\    }
    \\    ci += 1
    \\  }
    \\  return i64_at(st, 20)
    \\}
    \\fn check_table_cap(st: i64, ti: i64) -> i64 {
    \\  let tnt: i64 = i64_at(i64_at(st, 17), ti)
    \\  let mut i: i64 = skip_comments(st, tnt + 1)
    \\  let mut cap: i64 = 0
    \\  let mut is_ring: i64 = 0
    \\  let mut bad: i64 = 0
    \\  while (tk_at(st, i) != 0 and tk_at(st, i) != 7) {
    \\    if (tk_at(st, i) == 11) {
    \\      i = skip_comments(st, i + 1)
    \\      cap = -1
    \\      is_ring = 0
    \\      bad = 0
    \\      if (tk_at(st, i) == 3) {
    \\        cap = parse_uint(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i))
    \\        if (cap <= 0) { bad = 1 }
    \\        i += 1
    \\      } else { bad = 1 }
    \\      while (tk_at(st, i) != 0 and tk_at(st, i) != 12 and tk_at(st, i) != 7) {
    \\        if (tk_at(st, i) == 1 and is_kw_ring(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i)) == 1) { is_ring = 1 }
    \\        i += 1
    \\      }
    \\      if (bad == 1) { add_diag(st, 5, tnt, -1) }
    \\      else if (is_ring == 1 and (cap & (cap - 1)) != 0) { add_diag(st, 6, tnt, -1) }
    \\      if (tk_at(st, i) == 12) { i += 1 }
    \\    } else { i += 1 }
    \\  }
    \\  return i64_at(st, 20)
    \\}
    \\fn check_all_tables(st: i64) -> i64 {
    \\  let mut ti: i64 = 0
    \\  while (ti < i64_at(st, 7)) { check_table_cap(st, ti) check_table_cols(st, ti) ti += 1 }
    \\  return i64_at(st, 20)
    \\}
    \\fn emit_report(st: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let errs: i64 = i64_at(st, 20)
    \\  let mut p: i64 = 0
    \\  if (errs == 0) {
++ packBytes("OK tables=") ++
    \\  } else {
++ packBytes("FAIL errors=") ++
    \\    p = emit_u64(out_ptr, p, errs)
++ packBytes(" tables=") ++
    \\  }
    \\  p = emit_u64(out_ptr, p, i64_at(st, 7))
++ packBytes(" columns=") ++
    \\  p = emit_u64(out_ptr, p, i64_at(st, 8))
++ packBytes(" actions=") ++
    \\  p = emit_u64(out_ptr, p, i64_at(st, 9))
++ packBytes(" slab=") ++
    \\  p = emit_u64(out_ptr, p, i64_at(st, 24))
    \\  byte_set(out_ptr, p, 10)
    \\  p += 1
    \\  let dlen: i64 = i64_at(st, 22)
    \\  let mut di: i64 = 0
    \\  while (di < dlen) { byte_set(out_ptr, p + di, byte_at(i64_at(st, 21), di)) di += 1 }
    \\  return p + dlen
    \\}
    \\fn init_check_state(st: i64, src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  i64_set(st, 0, src_ptr) i64_set(st, 1, src_len) i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 131072) i64_set(st, 4, slab_ptr + 393216) i64_set(st, 5, slab_ptr + 655360)
    \\  i64_set(st, 6, 0) i64_set(st, 7, 0) i64_set(st, 8, 0) i64_set(st, 9, 0) i64_set(st, 10, 0)
    \\  i64_set(st, 11, slab_ptr + 65792) i64_set(st, 12, slab_ptr + 67840) i64_set(st, 13, slab_ptr + 69888)
    \\  i64_set(st, 14, slab_ptr + 71936) i64_set(st, 15, slab_ptr + 73984) i64_set(st, 16, slab_ptr + 82176)
    \\  i64_set(st, 17, slab_ptr + 90368) i64_set(st, 18, slab_ptr + 92416) i64_set(st, 19, slab_ptr + 100608)
    \\  i64_set(st, 20, 0) i64_set(st, 21, slab_ptr + 104448) i64_set(st, 22, 0) i64_set(st, 23, 0) i64_set(st, 24, 0)
    \\  return st
    \\}
    \\fn compile_slab_v3_to_macho(in_ptr: i64, in_len: i64, slab_ptr: i64) -> i64 {
    \\  let st: i64 = slab_ptr + 65536
    \\  init_check_state(st, in_ptr, in_len, slab_ptr)
    \\  lex_all(st)
    \\  verify_syntax(st)
    \\  extract_all(st)
    \\  check_dup_names(st, i64_at(st, 17), i64_at(st, 7), 1)
    \\  check_all_tables(st)
    \\  check_dup_names(st, i64_at(st, 19), i64_at(st, 9), 3)
    \\  let slab_sz: i64 = compute_hull_bytes(st)
    \\  i64_set(st, 24, slab_sz)
    \\  let bgt: i64 = find_budget_slab(st)
    \\  i64_set(st, 23, bgt)
    \\  if (bgt > 0 and slab_sz > bgt) { add_budget_err(st, slab_sz, bgt) }
    \\  return emit_report(st)
    \\}
;

pub const SLAB_GEN3_CHECK_SOURCE = parse_src.PASS12_GEN3_SOURCE ++ "\n" ++ PASS3_GEN3_CHECK_SOURCE;
