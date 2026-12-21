//! Pure Layer 1 Slab Core Multi-Function Recursive Linux x86-64 ELF64
//! Native-to-Native Compiler (`slab-x64-elf64-v2`, M105).
//! Two-pass function table + `CALL rel32`/`RET` backpatching + System V AMD64
//! `push rbp; mov rbp, rsp; sub rsp, 128` frames + 16-byte SP-aligned call-safe
//! expression evaluation + Linux `SYS_write`(1) decimal stdout & `SYS_exit`(60).

const std = @import("std");
const core_x64 = @import("core_x64.zig");
const enc_src = @import("core_x64_self_enc_src.zig");
const lex_src = @import("core_x64_self_lex_src.zig");

pub const DEFAULT_V2_CLI_IN_BUF: usize = 65_536;
pub const DEFAULT_V2_CLI_OUT_BUF: usize = 262_144;

pub const FIB_REC_20_SOURCE =
    \\// Recursive Fibonacci fib(20) -> 6765
    \\fn fib(n: i64) -> i64 {
    \\  if n <= 1 { return n }
    \\  return fib(n - 1) + fib(n - 2)
    \\}
    \\fn main() -> i64 {
    \\  return fib(20)
    \\}
;

pub const ACK_3_4_SOURCE =
    \\// Recursive Ackermann ack(3, 4) -> 125
    \\fn ack(m: i64, n: i64) -> i64 {
    \\  if m == 0 { return n + 1 }
    \\  if n == 0 { return ack(m - 1, 1) }
    \\  return ack(m - 1, ack(m, n - 1))
    \\}
    \\fn main() -> i64 {
    \\  return ack(3, 4)
    \\}
;

pub const SUM_SQUARES_100_SOURCE =
    \\// Multi-function square(x) + recursive sum_squares(100) -> 338350
    \\fn main() -> i64 {
    \\  return sum_squares(100)
    \\}
    \\fn sum_squares(n: i64) -> i64 {
    \\  if n <= 0 { return 0 }
    \\  let sq: i64 = square(n)
    \\  return sq + sum_squares(n - 1)
    \\}
    \\fn square(x: i64) -> i64 {
    \\  return x * x
    \\}
;

/// Slab layout (`slab_ptr` in `RDX`, 256 KiB RW `SYS_mmap` buffer):
/// - `hull + 0..16383`:      emitted child Linux x86-64 static ELF64 binary (`out_ptr`)
/// - `hull + 16400..16655`:  state `st[0..22]` (`i64` slots):
///     0=src_ptr, 1=src_len, 2=out_ptr, 3=kinds_ptr, 4=starts_ptr, 5=lens_ptr,
///     6=tok_count, 7=pos, 8=code_pos, 9=var_count, 10=var_starts, 11=var_lens,
///     12=ret_fixups, 13=ret_fixup_count, 14=fn_count, 15=fn_starts, 16=fn_lens,
///     17=fn_cps, 18=call_fixup_count, 19=call_fixup_cps, 20=call_fixup_fis,
///     21=main_fi, 22=eval_depth
/// - `hull + 16656..16911`:  per-fn symbol table (`var_starts[16]`, `var_lens[16]`)
/// - `hull + 16912..17423`:  per-fn `return` JMP fixups (`ret_fixups[64]`)
/// - `hull + 17424..18959`:  module function table (`fn_starts[64]`, `fn_lens[64]`, `fn_cps[64]`)
/// - `hull + 18960..23055`:  `CALL rel32` fixups (`call_fixup_cps[256]`, `call_fixup_fis[256]`)
/// - `hull + 32768..131071`: SoA token arrays (`kinds[]`, `starts[]`, `lens[]`, 4096 toks)
pub const COMPILER_X64_V2_CODEGEN_SOURCE =
    \\// --- Call-Safe Expression Codegen (result in RAX, 16-byte SP-aligned CALL) ---
    \\
    \\fn emit_call(st: i64, name_s: i64, name_l: i64) -> i64 {
    \\  let fi: i64 = find_func(st, name_s, name_l)
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  let mut argc: i64 = 0
    \\  let mut more: i64 = 1
    \\  if (peek(st) == 10) { more = 0 }
    \\  while (more == 1 and i64_at(st, 7) < i64_at(st, 6)) {
    \\    emit_expr(st)
    \\    emit_push(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) + 1)
    \\    argc += 1
    \\    if (peek(st) == 15) { i64_set(st, 7, i64_at(st, 7) + 1) } else { more = 0 }
    \\  }
    \\  if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  let mut ai: i64 = argc - 1
    \\  while (ai >= 0) {
    \\    emit_pop(st, arg_reg(ai))
    \\    i64_set(st, 22, i64_at(st, 22) - 1)
    \\    ai -= 1
    \\  }
    \\  let pad: i64 = i64_at(st, 22) & 1
    \\  if (pad == 1) { emit_alu_imm32(st, 129, 5, 4, 8) }
    \\  let ccp: i64 = emit_call_rel32(st, 0)
    \\  record_call_fixup(st, ccp, fi)
    \\  if (pad == 1) { emit_alu_imm32(st, 129, 0, 4, 8) }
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
    \\    return emit_load_var(st, 0, get_or_add_var(st, s, l))
    \\  }
    \\  if (k == 9) {
    \\    i64_set(st, 7, pos + 1)
    \\    emit_expr(st)
    \\    if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    return i64_at(st, 8)
    \\  }
    \\  i64_set(st, 7, pos + 1)
    \\  return emit_mov_imm(st, 0, 0)
    \\}
    \\
    \\fn emit_unary(st: i64) -> i64 {
    \\  if (peek(st) == 22) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_unary(st)
    \\    return emit_unary64(st, 247, 3, 0)
    \\  }
    \\  return emit_primary(st)
    \\}
    \\
    \\fn emit_mul(st: i64) -> i64 {
    \\  emit_unary(st)
    \\  let mut opk: i64 = peek(st)
    \\  while (opk == 23 or opk == 33 or opk == 34) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_push(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) + 1)
    \\    emit_unary(st)
    \\    emit_alu_rr(st, 137, 1, 0)
    \\    emit_pop(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) - 1)
    \\    if (opk == 23) { emit_imul_rr(st, 0, 1) } else {
    \\      emit_alu_imm32(st, 129, 7, 1, -1)
    \\      let j_idiv: i64 = emit_jcc_rel32(st, 5, 0)
    \\      if (opk == 34) { emit_mov_imm(st, 0, 0) } else { emit_unary64(st, 247, 3, 0) }
    \\      let j_done: i64 = emit_jmp_rel32(st, 0)
    \\      patch_jcc(st, j_idiv, i64_at(st, 8))
    \\      emit_cqo(st)
    \\      emit_unary64(st, 247, 7, 1)
    \\      if (opk == 34) { emit_alu_rr(st, 137, 0, 2) }
    \\      patch_rel5(st, j_done, i64_at(st, 8))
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
    \\    emit_push(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) + 1)
    \\    emit_mul(st)
    \\    emit_alu_rr(st, 137, 1, 0)
    \\    emit_pop(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) - 1)
    \\    if (opk == 21) { emit_alu_rr(st, 1, 0, 1) } else { emit_alu_rr(st, 41, 0, 1) }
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
    \\    emit_push(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) + 1)
    \\    emit_add(st)
    \\    emit_alu_rr(st, 137, 1, 0)
    \\    emit_pop(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) - 1)
    \\    emit_alu_rr(st, 57, 0, 1)
    \\    emit_setcc_zext(st, cond, 0)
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
    \\    emit_push(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) + 1)
    \\    emit_add(st)
    \\    emit_alu_rr(st, 137, 1, 0)
    \\    emit_pop(st, 0)
    \\    i64_set(st, 22, i64_at(st, 22) - 1)
    \\    if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_alu_rr(st, 57, 0, 1)
    \\    return emit_jcc_rel32(st, cond ^ 1, 0)
    \\  }
    \\  if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  emit_alu_imm32(st, 129, 7, 0, 0)
    \\  return emit_jcc_rel32(st, 4, 0)
    \\}
    \\
    \\// --- Statements, Multi-Function Codegen & Two-Pass CALL Backpatching ---
    \\
    \\fn parse_stmt(st: i64) -> i64 {
    \\  let kw: i64 = peek_kw(st)
    \\  if (kw == 2 or kw == 3) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    if (kw == 2 and peek_kw(st) == 3) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    let p: i64 = i64_at(st, 7)
    \\    let vidx: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\    i64_set(st, 7, p + 1)
    \\    if (peek(st) == 13) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\    if (peek(st) == 20) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_expr(st)
    \\    return emit_store_var(st, vidx, 0)
    \\  }
    \\  if (kw == 4) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let loop_head: i64 = i64_at(st, 8)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    let back_cp: i64 = emit_jmp_rel32(st, 0)
    \\    patch_rel5(st, back_cp, loop_head)
    \\    return patch_jcc(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 5) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    if (peek_kw(st) == 6) {
    \\      let jmp_end: i64 = emit_jmp_rel32(st, 0)
    \\      patch_jcc(st, cfix, i64_at(st, 8))
    \\      i64_set(st, 7, i64_at(st, 7) + 1)
    \\      if (peek_kw(st) == 5) { parse_stmt(st) } else { parse_block(st) }
    \\      return patch_rel5(st, jmp_end, i64_at(st, 8))
    \\    }
    \\    return patch_jcc(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 7) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_expr(st)
    \\    let rcp: i64 = emit_jmp_rel32(st, 0)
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
    \\      let vidx: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\      i64_set(st, 7, p + 2)
    \\      emit_expr(st)
    \\      if (opk == 20) { return emit_store_var(st, vidx, 0) }
    \\      emit_load_var(st, 1, vidx)
    \\      if (opk == 31) { emit_alu_rr(st, 1, 1, 0) } else { emit_alu_rr(st, 41, 1, 0) }
    \\      return emit_store_var(st, vidx, 1)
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
    \\  i64_set(st, 22, 0)
    \\  let mut param_count: i64 = 0
    \\  let tc: i64 = i64_at(st, 6)
    \\  if (peek(st) == 9) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    while (i64_at(st, 7) < tc and peek(st) != 10) {
    \\      if (peek(st) == 15) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\      else if (peek_kw(st) == 3) { i64_set(st, 7, i64_at(st, 7) + 1) }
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
    \\  emit_mov_imm(st, 0, 0)
    \\  let epi_cp: i64 = i64_at(st, 8)
    \\  let rc: i64 = i64_at(st, 13)
    \\  let rptr: i64 = i64_at(st, 12)
    \\  let mut ri: i64 = 0
    \\  while (ri < rc) {
    \\    patch_rel5(st, i64_at(rptr, ri), epi_cp)
    \\    ri += 1
    \\  }
    \\  return emit_fn_epilogue(st)
    \\}
    \\
    \\fn compile_slab_v2_to_elf64(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let mut zi: i64 = 0
    \\  while (zi < 16) { i64_set(slab_ptr, zi, 0) zi += 1 }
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
    \\  i64_set(st, 22, 0)
    \\  lex_core(st)
    \\  scan_funcs(st)
    \\  emit_push(st, 5)
    \\  emit_alu_rr(st, 137, 5, 4)
    \\  emit_alu_imm32(st, 129, 5, 4, 8)
    \\  let main_call_cp: i64 = emit_call_rel32(st, 0)
    \\  record_call_fixup(st, main_call_cp, i64_at(st, 21))
    \\  emit_x64_epilogue(st)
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
    \\  while (ci < cc) {
    \\    patch_rel5(st, i64_at(ccps, ci), i64_at(fcps, i64_at(cfis, ci)))
    \\    ci += 1
    \\  }
    \\  return emit_elf64_file(slab_ptr, i64_at(st, 8))
    \\}
    \\
;

pub const SLAB_X64_V2_CORE_SOURCE =
    enc_src.ENCODER_AND_ELF64_V2_SOURCE ++ "\n" ++
    lex_src.LEXER_AND_SYMTAB_X64_V2_SOURCE ++ "\n" ++
    COMPILER_X64_V2_CODEGEN_SOURCE;

/// Compiles `SLAB_X64_V2_CORE_SOURCE` directly into ONE standalone zero-libc
/// Linux x86-64 static ELF64 CLI binary (`slab-x64-elf64-v2 <file.hull>`,
/// `rodata = 0 B`, `read_cli_file = true`).
pub fn compileNativeX64V2CliElf(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
) core_x64.CompileError![]u8 {
    return core_x64.compileCoreToX64Elf(gpa, SLAB_X64_V2_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_v2_to_elf64",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
    });
}
