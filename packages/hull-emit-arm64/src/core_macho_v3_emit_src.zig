//! Pure Layer 1 Self-Hosting Bare-Metal Apple Silicon ARM64 Mach-O Compiler v3
//! (`slab-arm64-macho-v3`, M96).
//! Compiles BOTH multi-function recursive Slab Core programs (`fn main() -> i64` ->
//! `16,400 B` zero-dylib Mach-O) AND ITSELF (`fn compile_slab_v3_to_macho` -> dynamic
//! page-aligned zero-dylib CLI Mach-O), achieving a true bare-metal fixed point
//! (`gen1` -> `gen2` -> `gen3`, `sha256(gen2) === sha256(gen3)`).

const enc_src = @import("core_macho_v3_enc_src.zig");
const lex_src = @import("core_macho_v3_lex_src.zig");

/// Slab layout (`slab_ptr` in `X2`, 1 MiB RW `SYS_mmap` buffer):
/// - `hull + 0..131071`:       up to 128 KiB emitted ARM64 Mach-O executable (`out_ptr`)
/// - `hull + 131072..131327`:  compiler state `st[0..22]` (`i64` slots):
///     0=src_ptr, 1=src_len, 2=out_ptr, 3=kinds_ptr, 4=starts_ptr, 5=lens_ptr,
///     6=tok_count, 7=pos, 8=code_pos, 9=var_count, 10=var_starts, 11=var_lens,
///     12=ret_fixups, 13=ret_fixup_count, 14=fn_count, 15=fn_starts, 16=fn_lens,
///     17=fn_cps, 18=call_fixup_count, 19=call_fixup_cps, 20=call_fixup_fis,
///     21=main_fi, 22=cli_fi
/// - `hull + 131328..131583`:  per-fn locals (`var_starts[16]`, `var_lens[16]`)
/// - `hull + 131584..132095`:  per-fn `return` branch fixups (`ret_fixups[64]`)
/// - `hull + 132096..135167`:  module function table (`fn_starts/lens/cps[128]`)
/// - `hull + 135168..167935`:  `BL` call fixups (`call_fixup_cps/fis[2048]`)
/// - `hull + 262144..655359`:  SoA token arrays (`kinds/starts/lens[16384]`)
pub const COMPILER_V3_CODEGEN_SOURCE =
    \\// --- Call-Safe Expression & Intrinsic Codegen (result in X0, locals X19..X28) ---
    \\
    \\fn emit_call(st: i64, name_s: i64, name_l: i64) -> i64 {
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
    \\  let mid: i64 = mem_intrinsic_id(i64_at(st, 0), name_s, name_l)
    \\  if (mid == 1) { return emit_inst(st, enc_ldrb_reg(0, 0, 1)) }
    \\  if (mid == 2) {
    \\    emit_inst(st, enc_strb_reg(2, 0, 1))
    \\    return emit_inst(st, enc_mov_reg(0, 2))
    \\  }
    \\  if (mid == 3) { return emit_inst(st, enc_ldr_x_lsl3(0, 0, 1)) }
    \\  if (mid == 4) {
    \\    emit_inst(st, enc_str_x_lsl3(2, 0, 1))
    \\    return emit_inst(st, enc_mov_reg(0, 2))
    \\  }
    \\  record_call_fixup(st, emit_inst(st, enc_bl(0)), find_func(st, name_s, name_l))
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
    \\    let kw: i64 = kw_id(i64_at(st, 0), s, l)
    \\    i64_set(st, 7, pos + 1)
    \\    if (kw == 12) { return emit_mov_imm(st, 0, 1) }
    \\    if (kw == 13) { return emit_mov_imm(st, 0, 0) }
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
    \\  if (peek_kw(st) == 11) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_unary(st)
    \\    emit_inst(st, enc_cmp_imm(0, 0))
    \\    return emit_inst(st, enc_cset(0, 0))
    \\  }
    \\  return emit_primary(st)
    \\}
    \\
    \\fn emit_bin_op(st: i64, opk: i64) -> i64 {
    \\  if (opk == 21) { return emit_inst(st, enc_add_reg(0, 1, 0)) }
    \\  if (opk == 22) { return emit_inst(st, enc_sub_reg(0, 1, 0)) }
    \\  if (opk == 23) { return emit_inst(st, enc_mul(0, 1, 0)) }
    \\  if (opk == 33) { return emit_inst(st, enc_sdiv(0, 1, 0)) }
    \\  if (opk == 34) {
    \\    emit_inst(st, enc_sdiv(2, 1, 0))
    \\    return emit_inst(st, enc_msub(0, 2, 0, 1))
    \\  }
    \\  if (opk == 36) { return emit_inst(st, enc_and_reg(0, 1, 0)) }
    \\  if (opk == 37) { return emit_inst(st, enc_orr_reg(0, 1, 0)) }
    \\  if (opk == 38) { return emit_inst(st, enc_eor_reg(0, 1, 0)) }
    \\  if (opk == 39) { return emit_inst(st, enc_lslv(0, 1, 0)) }
    \\  if (opk == 40) { return emit_inst(st, enc_asrv(0, 1, 0)) }
    \\  let cond: i64 = cmp_op_to_cond(opk)
    \\  if (cond >= 0) {
    \\    emit_inst(st, enc_cmp_reg(1, 0))
    \\    return emit_inst(st, enc_cset(0, cond))
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_prec(st: i64, min_prec: i64) -> i64 {
    \\  emit_unary(st)
    \\  let mut prec: i64 = bin_prec(st)
    \\  while (prec >= min_prec) {
    \\    let opk: i64 = peek(st)
    \\    let kw: i64 = peek_kw(st)
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    if (opk == 1 and kw == 10) {
    \\      let sc_cp: i64 = emit_inst(st, enc_cbz(0, 0))
    \\      emit_prec(st, prec + 1)
    \\      emit_inst(st, enc_cmp_imm(0, 0))
    \\      emit_inst(st, enc_cset(0, 1))
    \\      patch_inst(st, sc_cp, enc_cbz(0, (i64_at(st, 8) - sc_cp) >> 2))
    \\    } else if (opk == 1 and kw == 9) {
    \\      emit_inst(st, enc_cmp_imm(0, 0))
    \\      emit_inst(st, enc_cset(0, 1))
    \\      let sc_cp: i64 = emit_inst(st, enc_cbnz(0, 0))
    \\      emit_prec(st, prec + 1)
    \\      emit_inst(st, enc_cmp_imm(0, 0))
    \\      emit_inst(st, enc_cset(0, 1))
    \\      patch_inst(st, sc_cp, enc_cbnz(0, (i64_at(st, 8) - sc_cp) >> 2))
    \\    } else {
    \\      emit_inst(st, enc_push_sp(0))
    \\      emit_prec(st, prec + 1)
    \\      emit_inst(st, enc_pop_sp(1))
    \\      emit_bin_op(st, opk)
    \\    }
    \\    prec = bin_prec(st)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_expr(st: i64) -> i64 { return emit_prec(st, 1) }
    \\
    \\fn emit_cond_branch_false(st: i64) -> i64 {
    \\  emit_expr(st)
    \\  return emit_inst(st, enc_cbz(0, 0))
    \\}
    \\
    \\// --- Statements, Multi-Function Codegen & Two-Pass BL Backpatching ---
    \\
    \\fn record_ret_fixup(st: i64, rcp: i64) -> i64 {
    \\  let rc: i64 = i64_at(st, 13)
    \\  if (rc < 64) {
    \\    i64_set(i64_at(st, 12), rc, rcp)
    \\    i64_set(st, 13, rc + 1)
    \\  }
    \\  return rcp
    \\}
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
    \\    emit_inst(st, enc_b((loop_head - i64_at(st, 8)) >> 2))
    \\    return patch_inst(st, cfix, enc_cbz(0, (i64_at(st, 8) - cfix) >> 2))
    \\  }
    \\  if (kw == 5) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    if (peek_kw(st) == 6) {
    \\      let jmp_end: i64 = emit_inst(st, enc_b(0))
    \\      patch_inst(st, cfix, enc_cbz(0, (i64_at(st, 8) - cfix) >> 2))
    \\      i64_set(st, 7, i64_at(st, 7) + 1)
    \\      if (peek_kw(st) == 5) { parse_stmt(st) } else { parse_block(st) }
    \\      return patch_inst(st, jmp_end, enc_b((i64_at(st, 8) - jmp_end) >> 2))
    \\    }
    \\    return patch_inst(st, cfix, enc_cbz(0, (i64_at(st, 8) - cfix) >> 2))
    \\  }
    \\  if (kw == 7) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_expr(st)
    \\    return record_ret_fixup(st, emit_inst(st, enc_b(0)))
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
    \\fn patch_fn_rets(st: i64, epi_cp: i64) -> i64 {
    \\  let rc: i64 = i64_at(st, 13)
    \\  let rptr: i64 = i64_at(st, 12)
    \\  let mut ri: i64 = 0
    \\  let mut rcp: i64 = 0
    \\  while (ri < rc) {
    \\    rcp = i64_at(rptr, ri)
    \\    patch_inst(st, rcp, enc_b((epi_cp - rcp) >> 2))
    \\    ri += 1
    \\  }
    \\  return rc
    \\}
    \\
    \\fn compile_fn(st: i64) -> i64 {
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  let np: i64 = i64_at(st, 7)
    \\  i64_set(i64_at(st, 17), find_func(st, i64_at(i64_at(st, 4), np), i64_at(i64_at(st, 5), np)), i64_at(st, 8))
    \\  i64_set(st, 7, np + 1)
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
    \\  patch_fn_rets(st, i64_at(st, 8))
    \\  return emit_fn_epilogue(st)
    \\}
    \\
    \\fn init_state(st: i64, src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  i64_set(st, 0, src_ptr)
    \\  i64_set(st, 1, src_len)
    \\  i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 262144)
    \\  i64_set(st, 4, slab_ptr + 393216)
    \\  i64_set(st, 5, slab_ptr + 524288)
    \\  i64_set(st, 6, 0)
    \\  i64_set(st, 7, 0)
    \\  i64_set(st, 8, 0)
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 10, slab_ptr + 131328)
    \\  i64_set(st, 11, slab_ptr + 131456)
    \\  i64_set(st, 12, slab_ptr + 131584)
    \\  i64_set(st, 13, 0)
    \\  i64_set(st, 14, 0)
    \\  i64_set(st, 15, slab_ptr + 132096)
    \\  i64_set(st, 16, slab_ptr + 133120)
    \\  i64_set(st, 17, slab_ptr + 134144)
    \\  i64_set(st, 18, 0)
    \\  i64_set(st, 19, slab_ptr + 135168)
    \\  i64_set(st, 20, slab_ptr + 151552)
    \\  i64_set(st, 21, 0)
    \\  i64_set(st, 22, -1)
    \\  return st
    \\}
    \\
    \\fn patch_calls(st: i64) -> i64 {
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
    \\  return cc
    \\}
    \\
    \\fn compile_slab_v3_to_macho(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let st: i64 = slab_ptr + 131072
    \\  init_state(st, src_ptr, src_len, slab_ptr)
    \\  lex_core(st)
    \\  scan_funcs(st)
    \\  if (i64_at(st, 22) >= 0) {
    \\    emit_cli_open_read(st)
    \\    emit_cli_run_write(st)
    \\  } else {
    \\    emit_inst(st, enc_stp_pre(29, 30, 31, -16))
    \\    emit_inst(st, enc_add_imm(29, 31, 0))
    \\    record_call_fixup(st, emit_inst(st, enc_bl(0)), i64_at(st, 21))
    \\    emit_epilogue(st)
    \\  }
    \\  let tc: i64 = i64_at(st, 6)
    \\  while (i64_at(st, 7) < tc) {
    \\    if (peek_kw(st) == 8) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    if (peek_kw(st) == 1) { compile_fn(st) } else { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  }
    \\  patch_calls(st)
    \\  return emit_macho_header(slab_ptr, i64_at(st, 8))
    \\}
    \\
;

pub const SLAB_MACHO_V3_CORE_SOURCE =
    enc_src.ENCODER_AND_MACHO_V3_SOURCE ++ "\n" ++
    lex_src.LEXER_AND_SYMTAB_V3_SOURCE ++ "\n" ++
    COMPILER_V3_CODEGEN_SOURCE;
