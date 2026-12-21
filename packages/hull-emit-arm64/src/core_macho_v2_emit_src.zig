//! Pure Layer 1 Slab Core Native-to-Native Multi-Function ARM64 Mach-O Compiler v2
//! (`slab-arm64-macho-v2`, M93).
//! Two-pass function table + call-site `BL <imm26>` backpatching + full AAPCS64 96-byte
//! callee-saved stack frames (`STP X29, X30, [SP, #-96]!`, `X19..X28`, `LDP ... [SP], #96`,
//! `RET`) + 16-byte SP-aligned call-safe expression evaluation, emitting spec-compliant
//! 16,400-byte zero-dylib Apple Silicon ARM64 Mach-O binaries (`ncmds = 8`, 0 `.dylib`).

const enc_src = @import("core_macho_v2_enc_src.zig");
const lex_src = @import("core_macho_v2_lex_src.zig");

/// Slab layout (`slab_ptr` in `X2`, 256 KiB RW `SYS_mmap` buffer):
/// - `hull + 0..16399`:      16,400 B emitted child ARM64 Mach-O executable (`out_ptr`)
/// - `hull + 16400..16655`:  compiler state `st[0..21]` (`i64` slots):
///     0=src_ptr, 1=src_len, 2=out_ptr, 3=kinds_ptr, 4=starts_ptr, 5=lens_ptr,
///     6=tok_count, 7=pos, 8=code_pos, 9=var_count, 10=var_starts, 11=var_lens,
///     12=ret_fixups, 13=ret_fixup_count, 14=fn_count, 15=fn_starts, 16=fn_lens,
///     17=fn_cps, 18=call_fixup_count, 19=call_fixup_cps, 20=call_fixup_fis, 21=main_fi
/// - `hull + 16656..16911`:  per-fn local/param symbol table (`var_starts[16]`, `var_lens[16]`)
/// - `hull + 16912..17423`:  per-fn `return` branch fixups (`ret_fixups[64]`)
/// - `hull + 17424..18959`:  module function table (`fn_starts[64]`, `fn_lens[64]`, `fn_cps[64]`)
/// - `hull + 18960..23055`:  `BL` call fixups (`call_fixup_cps[256]`, `call_fixup_fis[256]`)
/// - `hull + 32768..131071`: SoA token arrays (`kinds[]`, `starts[]`, `lens[]`, 4096 toks)
pub const COMPILER_V2_CODEGEN_SOURCE =
    \\// --- Call-Safe Expression Codegen (result in X0, 16-byte SP push/pop, locals X19..X27) ---
    \\
    \\fn emit_call(st: i64, name_s: i64, name_l: i64) -> i64 {
    \\  let fi: i64 = find_func(st, name_s, name_l)
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  let mut argc: i64 = 0
    \\  let mut more: i64 = 1
    \\  if (peek(st) == 10) { more = 0 }
    \\  while (more == 1 and i64_at(st, 7) < i64_at(st, 6)) {
    \\    emit_expr(st)
    \\    emit_inst(st, enc_push_sp(0))
    \\    argc += 1
    \\    if (peek(st) == 15) { i64_set(st, 7, i64_at(st, 7) + 1) } else { more = 0 }
    \\  }
    \\  if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  let mut ai: i64 = argc - 1
    \\  while (ai >= 0) {
    \\    emit_inst(st, enc_pop_sp(ai))
    \\    ai -= 1
    \\  }
    \\  let ccp: i64 = emit_inst(st, enc_bl(0))
    \\  record_call_fixup(st, ccp, fi)
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_primary(st: i64) -> i64 {
    \\  let pos: i64 = i64_at(st, 7)
    \\  let k: i64 = tok_kind(st, pos)
    \\  if (k == 2) {
    \\    let val: i64 = parse_uint(i64_at(st, 0), i64_at(i64_at(st, 4), pos), i64_at(i64_at(st, 5), pos))
    \\    i64_set(st, 7, pos + 1)
    \\    return emit_mov_imm(st, 0, val)
    \\  }
    \\  if (k == 1) {
    \\    let s: i64 = i64_at(i64_at(st, 4), pos)
    \\    let l: i64 = i64_at(i64_at(st, 5), pos)
    \\    i64_set(st, 7, pos + 1)
    \\    if (peek(st) == 9) { return emit_call(st, s, l) }
    \\    let vreg: i64 = get_or_add_var(st, s, l)
    \\    return emit_inst(st, enc_mov_reg(0, vreg))
    \\  }
    \\  if (k == 9) {
    \\    i64_set(st, 7, pos + 1)
    \\    emit_expr(st)
    \\    if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    return i64_at(st, 8)
    \\  }
    \\  i64_set(st, 7, pos + 1)
    \\  return emit_inst(st, enc_movz(0, 0, 0))
    \\}
    \\
    \\fn emit_unary(st: i64) -> i64 {
    \\  if (peek(st) == 22) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_unary(st)
    \\    return emit_inst(st, enc_sub_reg(0, 31, 0))
    \\  }
    \\  return emit_primary(st)
    \\}
    \\
    \\fn emit_mul(st: i64) -> i64 {
    \\  emit_unary(st)
    \\  let mut opk: i64 = peek(st)
    \\  while (opk == 23 or opk == 33 or opk == 34) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_inst(st, enc_push_sp(0))
    \\    emit_unary(st)
    \\    emit_inst(st, enc_pop_sp(1))
    \\    if (opk == 23) { emit_inst(st, enc_mul(0, 1, 0)) }
    \\    else if (opk == 33) { emit_inst(st, enc_sdiv(0, 1, 0)) }
    \\    else {
    \\      emit_inst(st, enc_sdiv(2, 1, 0))
    \\      emit_inst(st, enc_msub(0, 2, 0, 1))
    \\    }
    \\    opk = peek(st)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_add(st: i64) -> i64 {
    \\  emit_mul(st)
    \\  let mut opk: i64 = peek(st)
    \\  while (opk == 21 or opk == 22) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_inst(st, enc_push_sp(0))
    \\    emit_mul(st)
    \\    emit_inst(st, enc_pop_sp(1))
    \\    if (opk == 21) { emit_inst(st, enc_add_reg(0, 1, 0)) }
    \\    else { emit_inst(st, enc_sub_reg(0, 1, 0)) }
    \\    opk = peek(st)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_expr(st: i64) -> i64 {
    \\  emit_add(st)
    \\  let cond: i64 = cmp_op_to_cond(peek(st))
    \\  if (cond >= 0) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_inst(st, enc_push_sp(0))
    \\    emit_add(st)
    \\    emit_inst(st, enc_pop_sp(1))
    \\    emit_inst(st, enc_cmp_reg(1, 0))
    \\    emit_inst(st, enc_cset(0, cond))
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn is_outer_cond_paren(st: i64) -> i64 {
    \\  let pos: i64 = i64_at(st, 7)
    \\  if (tok_kind(st, pos) != 9) { return 0 }
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = pos + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  while (i < tc and depth > 0) {
    \\    k = tok_kind(st, i)
    \\    if (k == 9) { depth += 1 } else if (k == 10) { depth -= 1 }
    \\    i += 1
    \\  }
    \\  if (depth == 0 and tok_kind(st, i) == 7) { return 1 }
    \\  return 0
    \\}
    \\
    \\fn emit_cond_branch_false(st: i64) -> i64 {
    \\  let wrap: i64 = is_outer_cond_paren(st)
    \\  if (wrap == 1) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  emit_add(st)
    \\  let cond: i64 = cmp_op_to_cond(peek(st))
    \\  if (cond >= 0) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_inst(st, enc_push_sp(0))
    \\    emit_add(st)
    \\    if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_inst(st, enc_pop_sp(1))
    \\    emit_inst(st, enc_cmp_reg(1, 0))
    \\    let fcond: i64 = cond ^ 1
    \\    return (emit_inst(st, enc_bcond(fcond, 0)) << 4) | fcond
    \\  }
    \\  if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  emit_inst(st, enc_cmp_imm(0, 0))
    \\  return emit_inst(st, enc_bcond(0, 0)) << 4
    \\}
    \\
    \\fn patch_cond_fix(st: i64, fix: i64, target_cp: i64) -> i64 {
    \\  let patch_cp: i64 = fix >> 4
    \\  return patch_inst(st, patch_cp, enc_bcond(fix & 15, (target_cp - patch_cp) >> 2))
    \\}
    \\
    \\// --- Statements, Multi-Function Codegen & Two-Pass BL Backpatching ---
    \\
    \\fn parse_stmt(st: i64) -> i64 {
    \\  let kw: i64 = peek_kw(st)
    \\  if (kw == 2 or kw == 3) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    if (kw == 2 and peek_kw(st) == 3) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    let p: i64 = i64_at(st, 7)
    \\    let vreg: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\    i64_set(st, 7, p + 1)
    \\    if (peek(st) == 13) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\    if (peek(st) == 20) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_expr(st)
    \\    return emit_inst(st, enc_mov_reg(vreg, 0))
    \\  }
    \\  if (kw == 4) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let loop_head: i64 = i64_at(st, 8)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    let back_cp: i64 = i64_at(st, 8)
    \\    emit_inst(st, enc_b((loop_head - back_cp) >> 2))
    \\    return patch_cond_fix(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 5) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    if (peek_kw(st) == 6) {
    \\      let jmp_end: i64 = emit_inst(st, enc_b(0))
    \\      patch_cond_fix(st, cfix, i64_at(st, 8))
    \\      i64_set(st, 7, i64_at(st, 7) + 1)
    \\      if (peek_kw(st) == 5) { parse_stmt(st) } else { parse_block(st) }
    \\      return patch_inst(st, jmp_end, enc_b((i64_at(st, 8) - jmp_end) >> 2))
    \\    }
    \\    return patch_cond_fix(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 7) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_expr(st)
    \\    let rcp: i64 = emit_inst(st, enc_b(0))
    \\    let rc: i64 = i64_at(st, 13)
    \\    if (rc < 64) {
    \\      i64_set(i64_at(st, 12), rc, rcp)
    \\      i64_set(st, 13, rc + 1)
    \\    }
    \\    return rcp
    \\  }
    \\  if (peek(st) == 1) {
    \\    let p: i64 = i64_at(st, 7)
    \\    let opk: i64 = tok_kind(st, p + 1)
    \\    if (opk == 20 or opk == 31 or opk == 32) {
    \\      let vreg: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\      i64_set(st, 7, p + 2)
    \\      emit_expr(st)
    \\      if (opk == 20) { return emit_inst(st, enc_mov_reg(vreg, 0)) }
    \\      if (opk == 31) { return emit_inst(st, enc_add_reg(vreg, vreg, 0)) }
    \\      return emit_inst(st, enc_sub_reg(vreg, vreg, 0))
    \\    }
    \\    return emit_expr(st)
    \\  }
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn parse_block(st: i64) -> i64 {
    \\  if (peek(st) == 7) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  let tc: i64 = i64_at(st, 6)
    \\  while (i64_at(st, 7) < tc and peek(st) != 8) {
    \\    if (peek(st) == 14) { i64_set(st, 7, i64_at(st, 7) + 1) } else { parse_stmt(st) }
    \\  }
    \\  if (peek(st) == 8) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn compile_fn(st: i64) -> i64 {
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  let np: i64 = i64_at(st, 7)
    \\  let fi: i64 = find_func(st, i64_at(i64_at(st, 4), np), i64_at(i64_at(st, 5), np))
    \\  i64_set(st, 7, np + 1)
    \\  i64_set(i64_at(st, 17), fi, i64_at(st, 8))
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 13, 0)
    \\  let mut param_count: i64 = 0
    \\  let tc: i64 = i64_at(st, 6)
    \\  if (peek(st) == 9) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    while (i64_at(st, 7) < tc and peek(st) != 10) {
    \\      if (peek(st) == 15) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\      else if (peek(st) == 1) {
    \\        let pp: i64 = i64_at(st, 7)
    \\        get_or_add_var(st, i64_at(i64_at(st, 4), pp), i64_at(i64_at(st, 5), pp))
    \\        param_count += 1
    \\        i64_set(st, 7, pp + 1)
    \\        if (peek(st) == 13) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\      } else { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    }
    \\    if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  }
    \\  if (peek(st) == 30) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\  emit_fn_prologue(st, param_count)
    \\  parse_block(st)
    \\  emit_inst(st, enc_movz(0, 0, 0))
    \\  let epi_cp: i64 = i64_at(st, 8)
    \\  let rc: i64 = i64_at(st, 13)
    \\  let rptr: i64 = i64_at(st, 12)
    \\  let mut ri: i64 = 0
    \\  let mut rcp: i64 = 0
    \\  while (ri < rc) {
    \\    rcp = i64_at(rptr, ri)
    \\    patch_inst(st, rcp, enc_b((epi_cp - rcp) >> 2))
    \\    ri += 1
    \\  }
    \\  return emit_fn_epilogue(st)
    \\}
    \\
    \\fn compile_slab_v2_to_macho(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let mut zi: i64 = 0
    \\  while (zi < 2050) { i64_set(slab_ptr, zi, 0) zi += 1 }
    \\  let st: i64 = slab_ptr + 16400
    \\  i64_set(st, 0, src_ptr)
    \\  i64_set(st, 1, src_len)
    \\  i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 32768)
    \\  i64_set(st, 4, slab_ptr + 65536)
    \\  i64_set(st, 5, slab_ptr + 98304)
    \\  i64_set(st, 6, 0)
    \\  i64_set(st, 7, 0)
    \\  i64_set(st, 8, 0)
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 10, slab_ptr + 16656)
    \\  i64_set(st, 11, slab_ptr + 16784)
    \\  i64_set(st, 12, slab_ptr + 16912)
    \\  i64_set(st, 13, 0)
    \\  i64_set(st, 14, 0)
    \\  i64_set(st, 15, slab_ptr + 17424)
    \\  i64_set(st, 16, slab_ptr + 17936)
    \\  i64_set(st, 17, slab_ptr + 18448)
    \\  i64_set(st, 18, 0)
    \\  i64_set(st, 19, slab_ptr + 18960)
    \\  i64_set(st, 20, slab_ptr + 21008)
    \\  i64_set(st, 21, 0)
    \\  lex_core(st)
    \\  scan_funcs(st)
    \\  emit_inst(st, enc_stp_pre(29, 30, 31, -16))
    \\  emit_inst(st, enc_add_imm(29, 31, 0))
    \\  let main_bl_cp: i64 = emit_inst(st, enc_bl(0))
    \\  record_call_fixup(st, main_bl_cp, i64_at(st, 21))
    \\  emit_epilogue(st)
    \\  let tc: i64 = i64_at(st, 6)
    \\  while (i64_at(st, 7) < tc) {
    \\    if (peek_kw(st) == 8) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    if (peek_kw(st) == 1) { compile_fn(st) } else { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  }
    \\  let cc: i64 = i64_at(st, 18)
    \\  let ccps: i64 = i64_at(st, 19)
    \\  let cfis: i64 = i64_at(st, 20)
    \\  let fcps: i64 = i64_at(st, 17)
    \\  let mut ci: i64 = 0
    \\  let mut ccp: i64 = 0
    \\  let mut tcp: i64 = 0
    \\  while (ci < cc) {
    \\    ccp = i64_at(ccps, ci)
    \\    tcp = i64_at(fcps, i64_at(cfis, ci))
    \\    patch_inst(st, ccp, enc_bl((tcp - ccp) >> 2))
    \\    ci += 1
    \\  }
    \\  return emit_macho_header(slab_ptr, i64_at(st, 8))
    \\}
    \\
;

pub const SLAB_MACHO_V2_CORE_SOURCE =
    enc_src.ENCODER_AND_MACHO_V2_SOURCE ++ "\n" ++
    lex_src.LEXER_AND_SYMTAB_V2_SOURCE ++ "\n" ++
    COMPILER_V2_CODEGEN_SOURCE;
