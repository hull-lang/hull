//! Pure Layer 1 Slab Core Pass 3 source for the M72 Direct Linux x86-64 ELF64
//! End-to-End 3-Pass Slab-to-JS SoA Compiler (`emit_js_module` + `compile_slab_to_js`).
//!
//! Emits a complete, zero-dependency ES module JS SoA store directly into `slab[0..out_len]`
//! via 1-instruction `byte_set` (`MOV BYTE PTR [rcx+rdx], al`), `byte_at`
//! (`MOVZX eax, BYTE PTR [rcx+rax]`), and `i64_at` (`MOV rax, QWORD PTR [rcx+rax*8]`).

/// Pass 3 (`emit_packed`, `emit_slice`, `emit_u64`, `emit_type_ctor`, `emit_js_module`)
/// and top-level 3-pass driver (`compile_slab_to_js`).
///
/// Slab partition inside Linux `SYS_mmap` RW buffer (`slab_ptr`, passed in `RDX`):
/// - `hull + 0`:      emitted ES module JS bytes (`out_ptr`, 64 KiB)
/// - `hull + 65536`:  Pass 2 SoA metadata (`meta_ptr`, 64 KiB):
///     +0     tbl_name_start[256]   +2048  tbl_name_len[256]
///     +4096  tbl_cap[256]          +6144  tbl_col_first[256]
///     +8192  tbl_col_count[256]    +10240 col_name_start[1024]
///     +18432 col_name_len[1024]    +26624 col_type_id[1024]
///     +34816 col_len[1024]         +43008 act_name_start[256]
///     +45056 act_name_len[256]     +47104 counts[3] (tbl, col, act)
/// - `hull + 131072`: Pass 1 SoA token arrays (`kinds[]`, `starts[]`, `lens[]`)
pub const PASS3_SOURCE =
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
    \\fn emit_slice(out_ptr: i64, pos: i64, src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  while (i < len) {
    \\    byte_set(out_ptr, pos + i, byte_at(src_ptr, start + i))
    \\    i += 1
    \\  }
    \\  return pos + len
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
    \\fn emit_type_ctor(out_ptr: i64, pos: i64, tid: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  if (tid == 1) {
    \\    p = emit_packed(out_ptr, p, 8246725551536238153, 8)
    \\    return emit_packed(out_ptr, p, 2652513, 3)
    \\  } else if (tid == 2) {
    \\    p = emit_packed(out_ptr, p, 8232916790388091221, 8)
    \\    return emit_packed(out_ptr, p, 679043442, 4)
    \\  } else if (tid == 3) {
    \\    p = emit_packed(out_ptr, p, 4697873936244763718, 8)
    \\    return emit_packed(out_ptr, p, 173835121266, 5)
    \\  } else if (tid == 4) {
    \\    p = emit_packed(out_ptr, p, 4698440184733068358, 8)
    \\    return emit_packed(out_ptr, p, 173835121266, 5)
    \\  } else if (tid == 5) {
    \\    p = emit_packed(out_ptr, p, 8246725578396166485, 8)
    \\    return emit_packed(out_ptr, p, 2652513, 3)
    \\  } else if (tid == 6) {
    \\    p = emit_packed(out_ptr, p, 7021800393469619785, 8)
    \\    return emit_packed(out_ptr, p, 10361, 2)
    \\  } else if (tid == 7) {
    \\    p = emit_packed(out_ptr, p, 8246725568682552905, 8)
    \\    return emit_packed(out_ptr, p, 2652513, 3)
    \\  } else if (tid == 8) {
    \\    p = emit_packed(out_ptr, p, 8232921179844667733, 8)
    \\    return emit_packed(out_ptr, p, 679043442, 4)
    \\  } else if (tid == 9) {
    \\    p = emit_packed(out_ptr, p, 3762322555741366594, 8)
    \\    return emit_packed(out_ptr, p, 44501791044161, 6)
    \\  }
    \\  p = emit_packed(out_ptr, p, 3923882574030006594, 8)
    \\  return emit_packed(out_ptr, p, 11392458507305268, 7)
    \\}
    \\
    \\fn emit_js_module(src_ptr: i64, meta_ptr: i64, out_ptr: i64) -> i64 {
    \\  let tbl_ns: i64 = meta_ptr
    \\  let tbl_nl: i64 = meta_ptr + 2048
    \\  let tbl_cap: i64 = meta_ptr + 4096
    \\  let tbl_cf: i64 = meta_ptr + 6144
    \\  let tbl_cc: i64 = meta_ptr + 8192
    \\  let col_ns: i64 = meta_ptr + 10240
    \\  let col_nl: i64 = meta_ptr + 18432
    \\  let col_tid: i64 = meta_ptr + 26624
    \\  let col_len: i64 = meta_ptr + 34816
    \\  let act_ns: i64 = meta_ptr + 43008
    \\  let act_nl: i64 = meta_ptr + 45056
    \\  let counts: i64 = meta_ptr + 47104
    \\
    \\  let tbl_count: i64 = i64_at(counts, 0)
    \\  let act_count: i64 = i64_at(counts, 2)
    \\  let mut pos: i64 = 0
    \\
    \\  // Header comment + export const TABLES = {\n
    \\  pos = emit_packed(out_ptr, pos, 7597692896009006895, 8)
    \\  pos = emit_packed(out_ptr, pos, 7310021023936832876, 8)
    \\  pos = emit_packed(out_ptr, pos, 2340009373011309667, 8)
    \\  pos = emit_packed(out_ptr, pos, 8386069882137046099, 8)
    \\  pos = emit_packed(out_ptr, pos, 3912874090924701289, 8)
    \\  pos = emit_packed(out_ptr, pos, 7811898643971252276, 8)
    \\  pos = emit_packed(out_ptr, pos, 8245933105132237413, 8)
    \\  pos = emit_packed(out_ptr, pos, 2338621024664494196, 8)
    \\  pos = emit_packed(out_ptr, pos, 4404611992665604436, 8)
    \\  pos = emit_packed(out_ptr, pos, 686880, 3)
    \\
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  while (ti < tbl_count) {
    \\    pos = emit_packed(out_ptr, pos, 8224, 2)
    \\    pos = emit_slice(out_ptr, pos, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\    pos = emit_packed(out_ptr, pos, 2314885530455318586, 8)
    \\    pos = emit_packed(out_ptr, pos, 8751735851445150051, 8)
    \\    pos = emit_packed(out_ptr, pos, 8250, 2)
    \\    pos = emit_u64(out_ptr, pos, i64_at(tbl_cap, ti))
    \\    pos = emit_packed(out_ptr, pos, 8026294283254368812, 8)
    \\    pos = emit_packed(out_ptr, pos, 733013754332343925, 8)
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
    \\      pos = emit_packed(out_ptr, pos, 538976288, 4)
    \\      pos = emit_slice(out_ptr, pos, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
    \\      pos = emit_packed(out_ptr, pos, 35697174913082, 6)
    \\      pos = emit_type_ctor(out_ptr, pos, i64_at(col_tid, ci))
    \\      pos = emit_u64(out_ptr, pos, i64_at(col_len, ci))
    \\      pos = emit_packed(out_ptr, pos, 666665, 3)
    \\      ci += 1
    \\    }
    \\    pos = emit_packed(out_ptr, pos, 43696070688, 5)
    \\    ti += 1
    \\  }
    \\
    \\  // };\nexport const TABLE_NAMES = [...]
    \\  pos = emit_packed(out_ptr, pos, 8245933105132223357, 8)
    \\  pos = emit_packed(out_ptr, pos, 2338621024664494196, 8)
    \\  pos = emit_packed(out_ptr, pos, 4705803411885539668, 8)
    \\  pos = emit_packed(out_ptr, pos, 25649669788091725, 7)
    \\  ti = 0
    \\  while (ti < tbl_count) {
    \\    if (ti > 0) { pos = emit_packed(out_ptr, pos, 8236, 2) }
    \\    byte_set(out_ptr, pos, 34)
    \\    pos += 1
    \\    pos = emit_slice(out_ptr, pos, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\    byte_set(out_ptr, pos, 34)
    \\    pos += 1
    \\    ti += 1
    \\  }
    \\
    \\  // ];\nexport const ACTION_NAMES = [...]
    \\  pos = emit_packed(out_ptr, pos, 8245933105132223325, 8)
    \\  pos = emit_packed(out_ptr, pos, 2338621024664494196, 8)
    \\  pos = emit_packed(out_ptr, pos, 5647318560185533249, 8)
    \\  pos = emit_packed(out_ptr, pos, 6566315465751481665, 8)
    \\  let mut ai: i64 = 0
    \\  while (ai < act_count) {
    \\    if (ai > 0) { pos = emit_packed(out_ptr, pos, 8236, 2) }
    \\    byte_set(out_ptr, pos, 34)
    \\    pos += 1
    \\    pos = emit_slice(out_ptr, pos, src_ptr, i64_at(act_ns, ai), i64_at(act_nl, ai))
    \\    byte_set(out_ptr, pos, 34)
    \\    pos += 1
    \\    ai += 1
    \\  }
    \\
    \\  // ];\nexport function totalSlabBytes() {\n  return ...
    \\  pos = emit_packed(out_ptr, pos, 8245933105132223325, 8)
    \\  pos = emit_packed(out_ptr, pos, 7598807797348049012, 8)
    \\  pos = emit_packed(out_ptr, pos, 7809651250875625071, 8)
    \\  pos = emit_packed(out_ptr, pos, 7310601421154511955, 8)
    \\  pos = emit_packed(out_ptr, pos, 2314861732405258355, 8)
    \\  pos = emit_packed(out_ptr, pos, 9128637130630514, 7)
    \\  let mut terms: i64 = 0
    \\  ti = 0
    \\  while (ti < tbl_count) {
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
    \\      if (terms > 0) { pos = emit_packed(out_ptr, pos, 2108192, 3) }
    \\      pos = emit_packed(out_ptr, pos, 13039406025949524, 7)
    \\      pos = emit_slice(out_ptr, pos, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\      byte_set(out_ptr, pos, 46)
    \\      pos += 1
    \\      pos = emit_slice(out_ptr, pos, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
    \\      pos = emit_packed(out_ptr, pos, 7954848315449369134, 8)
    \\      pos = emit_packed(out_ptr, pos, 6845543, 3)
    \\      terms += 1
    \\      ci += 1
    \\    }
    \\    ti += 1
    \\  }
    \\  if (terms == 0) {
    \\    byte_set(out_ptr, pos, 48)
    \\    pos += 1
    \\  }
    \\
    \\  // ;\n}\nexport function resetSlabs() {\n ... }\n
    \\  pos = emit_packed(out_ptr, pos, 8030050510964591163, 8)
    \\  pos = emit_packed(out_ptr, pos, 8386668381597627506, 8)
    \\  pos = emit_packed(out_ptr, pos, 7310298160997232489, 8)
    \\  pos = emit_packed(out_ptr, pos, 2965747221001950068, 8)
    \\  pos = emit_packed(out_ptr, pos, 686880, 3)
    \\  ti = 0
    \\  while (ti < tbl_count) {
    \\    pos = emit_packed(out_ptr, pos, 6000285925988638752, 8)
    \\    byte_set(out_ptr, pos, 46)
    \\    pos += 1
    \\    pos = emit_slice(out_ptr, pos, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\    pos = emit_packed(out_ptr, pos, 4404648453333803822, 8)
    \\    pos = emit_packed(out_ptr, pos, 171651104, 4)
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
    \\      pos = emit_packed(out_ptr, pos, 6000285925988638752, 8)
    \\      byte_set(out_ptr, pos, 46)
    \\      pos += 1
    \\      pos = emit_slice(out_ptr, pos, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\      byte_set(out_ptr, pos, 46)
    \\      pos += 1
    \\      pos = emit_slice(out_ptr, pos, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
    \\      if (i64_at(col_tid, ci) >= 9) {
    \\        pos = emit_packed(out_ptr, pos, 7939890589194610222, 8)
    \\        pos = emit_packed(out_ptr, pos, 670505, 3)
    \\      } else {
    \\        pos = emit_packed(out_ptr, pos, 2967916600577582638, 8)
    \\        pos = emit_packed(out_ptr, pos, 2619, 2)
    \\      }
    \\      ci += 1
    \\    }
    \\    ti += 1
    \\  }
    \\  pos = emit_packed(out_ptr, pos, 2685, 2)
    \\  return pos
    \\}
    \\
    \\fn compile_slab_to_js(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let out_ptr: i64 = slab_ptr
    \\  let meta_ptr: i64 = slab_ptr + 65536
    \\  let stride: i64 = (src_len + 16) << 3
    \\  let kinds_ptr: i64 = slab_ptr + 131072
    \\  let starts_ptr: i64 = kinds_ptr + stride
    \\  let lens_ptr: i64 = starts_ptr + stride
    \\  let tok_count: i64 = lex_into_soa(src_ptr, src_len, kinds_ptr, starts_ptr, lens_ptr)
    \\  extract_tables_and_actions(src_ptr, kinds_ptr, starts_ptr, lens_ptr, tok_count, meta_ptr)
    \\  return emit_js_module(src_ptr, meta_ptr, out_ptr)
    \\}
;
