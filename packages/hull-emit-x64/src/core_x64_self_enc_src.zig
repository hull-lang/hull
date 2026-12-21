//! Pure Layer 1 Slab Core x86-64 (AMD64) machine-code encoder, System V AMD64
//! multi-function `CALL`/`RET` frame emitter, Linux `SYS_write` (1) decimal stdout
//! + `SYS_exit` (60) epilogue, and spec-compliant 64-bit Linux ELF64 executable
//! (`EM_X86_64`, `PT_LOAD`, `vaddr = 0x400000`, 0 libc) container writer for M105
//! (`slab-x64-elf64-v2`).

pub const ENCODER_AND_ELF64_V2_SOURCE =
    \\fn put_u16(buf: i64, off: i64, v: i64) -> i64 {
    \\  byte_set(buf, off, v & 255)
    \\  byte_set(buf, off + 1, (v >> 8) & 255)
    \\  return off + 2
    \\}
    \\
    \\fn put_u32(buf: i64, off: i64, v: i64) -> i64 {
    \\  byte_set(buf, off, v & 255)
    \\  byte_set(buf, off + 1, (v >> 8) & 255)
    \\  byte_set(buf, off + 2, (v >> 16) & 255)
    \\  byte_set(buf, off + 3, (v >> 24) & 255)
    \\  return off + 4
    \\}
    \\
    \\fn put_u64(buf: i64, off: i64, v: i64) -> i64 {
    \\  put_u32(buf, off, v)
    \\  put_u32(buf, off + 4, v >> 32)
    \\  return off + 8
    \\}
    \\
    \\fn emit_b(st: i64, b: i64) -> i64 {
    \\  let cp: i64 = i64_at(st, 8)
    \\  byte_set(i64_at(st, 2), 128 + cp, b & 255)
    \\  i64_set(st, 8, cp + 1)
    \\  return cp
    \\}
    \\
    \\fn emit_i32(st: i64, v: i64) -> i64 {
    \\  let cp: i64 = i64_at(st, 8)
    \\  put_u32(i64_at(st, 2), 128 + cp, v)
    \\  i64_set(st, 8, cp + 4)
    \\  return cp
    \\}
    \\
    \\fn emit_i64(st: i64, v: i64) -> i64 {
    \\  let cp: i64 = i64_at(st, 8)
    \\  put_u64(i64_at(st, 2), 128 + cp, v)
    \\  i64_set(st, 8, cp + 8)
    \\  return cp
    \\}
    \\
    \\fn patch_i32(st: i64, off: i64, v: i64) -> i64 {
    \\  put_u32(i64_at(st, 2), 128 + off, v)
    \\  return off
    \\}
    \\
    \\// --- System V AMD64 ABI Register Maps & Prefix / ModR/M Helpers ---
    \\// SysV arg regs: 0=rdi(7), 1=rsi(6), 2=rdx(2), 3=rcx(1), 4=r8(8), 5=r9(9)
    \\// Per-fn params & locals (0..15) live in RBP frame slots `[rbp - 8*(idx + 1)]`.
    \\
    \\fn rex(w: i64, r: i64, x: i64, b: i64) -> i64 {
    \\  return 64 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1)
    \\}
    \\
    \\fn modrm(m: i64, reg: i64, rm: i64) -> i64 {
    \\  return ((m & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
    \\}
    \\
    \\fn arg_reg(idx: i64) -> i64 {
    \\  if (idx == 0) { return 7 }
    \\  if (idx == 1) { return 6 }
    \\  if (idx == 2) { return 2 }
    \\  if (idx == 3) { return 1 }
    \\  if (idx == 4) { return 8 }
    \\  return 9
    \\}
    \\
    \\// --- x86-64 64-bit Machine Code Encoders ---
    \\
    \\fn emit_push(st: i64, r: i64) -> i64 {
    \\  if (r >= 8) { emit_b(st, 65) }
    \\  return emit_b(st, 80 + (r & 7))
    \\}
    \\
    \\fn emit_pop(st: i64, r: i64) -> i64 {
    \\  if (r >= 8) { emit_b(st, 65) }
    \\  return emit_b(st, 88 + (r & 7))
    \\}
    \\
    \\fn emit_alu_rr(st: i64, opc: i64, dst: i64, src: i64) -> i64 {
    \\  emit_b(st, rex(1, (src >> 3) & 1, 0, (dst >> 3) & 1))
    \\  emit_b(st, opc)
    \\  return emit_b(st, modrm(3, src, dst))
    \\}
    \\
    \\fn emit_imul_rr(st: i64, dst: i64, src: i64) -> i64 {
    \\  emit_b(st, rex(1, (dst >> 3) & 1, 0, (src >> 3) & 1))
    \\  emit_b(st, 15)
    \\  emit_b(st, 175)
    \\  return emit_b(st, modrm(3, dst, src))
    \\}
    \\
    \\fn emit_alu_imm32(st: i64, opc: i64, ext: i64, dst: i64, imm: i64) -> i64 {
    \\  emit_b(st, rex(1, 0, 0, (dst >> 3) & 1))
    \\  emit_b(st, opc)
    \\  emit_b(st, modrm(3, ext, dst))
    \\  return emit_i32(st, imm)
    \\}
    \\
    \\fn emit_unary64(st: i64, opc: i64, ext: i64, r: i64) -> i64 {
    \\  emit_b(st, rex(1, 0, 0, (r >> 3) & 1))
    \\  emit_b(st, opc)
    \\  return emit_b(st, modrm(3, ext, r))
    \\}
    \\
    \\fn emit_mov_imm(st: i64, dst: i64, val: i64) -> i64 {
    \\  if (val == 0) {
    \\    if (dst >= 8) { emit_b(st, 69) }
    \\    emit_b(st, 49)
    \\    return emit_b(st, modrm(3, dst, dst))
    \\  }
    \\  if (val >= -2147483648 and val <= 2147483647) {
    \\    return emit_alu_imm32(st, 199, 0, dst, val)
    \\  }
    \\  emit_b(st, rex(1, 0, 0, (dst >> 3) & 1))
    \\  emit_b(st, 184 + (dst & 7))
    \\  return emit_i64(st, val)
    \\}
    \\
    \\fn emit_cqo(st: i64) -> i64 {
    \\  emit_b(st, 72)
    \\  return emit_b(st, 153)
    \\}
    \\
    \\fn emit_syscall(st: i64) -> i64 {
    \\  emit_b(st, 15)
    \\  return emit_b(st, 5)
    \\}
    \\
    \\fn emit_ret(st: i64) -> i64 {
    \\  return emit_b(st, 195)
    \\}
    \\
    \\fn emit_setcc_zext(st: i64, cond: i64, dst: i64) -> i64 {
    \\  let hi: i64 = (dst >> 3) & 1
    \\  if (dst >= 4) { emit_b(st, rex(0, 0, 0, hi)) }
    \\  emit_b(st, 15)
    \\  emit_b(st, 144 + (cond & 15))
    \\  emit_b(st, modrm(3, 0, dst))
    \\  if (dst >= 4) { emit_b(st, rex(0, hi, 0, hi)) }
    \\  emit_b(st, 15)
    \\  emit_b(st, 182)
    \\  return emit_b(st, modrm(3, dst, dst))
    \\}
    \\
    \\fn emit_call_rel32(st: i64, rel: i64) -> i64 {
    \\  let cp: i64 = emit_b(st, 232)
    \\  emit_i32(st, rel)
    \\  return cp
    \\}
    \\
    \\fn emit_jmp_rel32(st: i64, rel: i64) -> i64 {
    \\  let cp: i64 = emit_b(st, 233)
    \\  emit_i32(st, rel)
    \\  return cp
    \\}
    \\
    \\fn emit_jcc_rel32(st: i64, cond: i64, rel: i64) -> i64 {
    \\  let cp: i64 = emit_b(st, 15)
    \\  emit_b(st, 128 + (cond & 15))
    \\  emit_i32(st, rel)
    \\  return cp
    \\}
    \\
    \\fn patch_rel5(st: i64, cp: i64, target_cp: i64) -> i64 {
    \\  return patch_i32(st, cp + 1, target_cp - (cp + 5))
    \\}
    \\
    \\fn patch_jcc(st: i64, cp: i64, target_cp: i64) -> i64 {
    \\  return patch_i32(st, cp + 2, target_cp - (cp + 6))
    \\}
    \\
    \\fn emit_load_var(st: i64, dst: i64, vidx: i64) -> i64 {
    \\  let disp: i64 = -8 * (vidx + 1)
    \\  emit_b(st, rex(1, (dst >> 3) & 1, 0, 0))
    \\  emit_b(st, 139)
    \\  emit_b(st, modrm(1, dst, 5))
    \\  return emit_b(st, disp & 255)
    \\}
    \\
    \\fn emit_store_var(st: i64, vidx: i64, src: i64) -> i64 {
    \\  let disp: i64 = -8 * (vidx + 1)
    \\  emit_b(st, rex(1, (src >> 3) & 1, 0, 0))
    \\  emit_b(st, 137)
    \\  emit_b(st, modrm(1, src, 5))
    \\  return emit_b(st, disp & 255)
    \\}
    \\
    \\fn emit_fn_prologue(st: i64, param_count: i64) -> i64 {
    \\  emit_push(st, 5)
    \\  emit_alu_rr(st, 137, 5, 4)
    \\  emit_alu_imm32(st, 129, 5, 4, 128)
    \\  let mut pi: i64 = 0
    \\  while (pi < param_count and pi < 6) {
    \\    emit_store_var(st, pi, arg_reg(pi))
    \\    pi += 1
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_fn_epilogue(st: i64) -> i64 {
    \\  emit_alu_rr(st, 137, 4, 5)
    \\  emit_pop(st, 5)
    \\  return emit_ret(st)
    \\}
    \\
    \\fn emit_store_dl_at_rsi(st: i64) -> i64 {
    \\  emit_b(st, 136)
    \\  return emit_b(st, 22)
    \\}
    \\
    \\// --- Linux x86-64 Decimal i64 stdout (`SYS_write`=1) + `SYS_exit`(60) Epilogue ---
    \\// Input: RAX = signed 64-bit integer to print as ASCII decimal + '\n', then exit(0).
    \\
    \\fn emit_x64_epilogue(st: i64) -> i64 {
    \\  emit_alu_imm32(st, 129, 5, 4, 32)
    \\  emit_alu_rr(st, 137, 6, 4)
    \\  emit_alu_imm32(st, 129, 0, 6, 32)
    \\  emit_unary64(st, 255, 1, 6)
    \\  emit_mov_imm(st, 2, 10)
    \\  emit_store_dl_at_rsi(st)
    \\  emit_mov_imm(st, 8, 1)
    \\  emit_mov_imm(st, 10, 0)
    \\  emit_alu_imm32(st, 129, 7, 0, 0)
    \\  let j_pos: i64 = emit_jcc_rel32(st, 13, 0)
    \\  emit_mov_imm(st, 10, 1)
    \\  emit_unary64(st, 247, 3, 0)
    \\  patch_jcc(st, j_pos, i64_at(st, 8))
    \\  emit_mov_imm(st, 9, 10)
    \\  let l_loop: i64 = i64_at(st, 8)
    \\  emit_mov_imm(st, 2, 0)
    \\  emit_unary64(st, 247, 6, 9)
    \\  emit_alu_imm32(st, 129, 0, 2, 48)
    \\  emit_unary64(st, 255, 1, 6)
    \\  emit_store_dl_at_rsi(st)
    \\  emit_unary64(st, 255, 0, 8)
    \\  emit_alu_imm32(st, 129, 7, 0, 0)
    \\  let j_back: i64 = emit_jcc_rel32(st, 5, 0)
    \\  patch_jcc(st, j_back, l_loop)
    \\  emit_alu_imm32(st, 129, 7, 10, 0)
    \\  let j_wr: i64 = emit_jcc_rel32(st, 4, 0)
    \\  emit_unary64(st, 255, 1, 6)
    \\  emit_mov_imm(st, 2, 45)
    \\  emit_store_dl_at_rsi(st)
    \\  emit_unary64(st, 255, 0, 8)
    \\  patch_jcc(st, j_wr, i64_at(st, 8))
    \\  emit_alu_rr(st, 137, 2, 8)
    \\  emit_mov_imm(st, 0, 1)
    \\  emit_mov_imm(st, 7, 1)
    \\  emit_syscall(st)
    \\  emit_mov_imm(st, 0, 60)
    \\  emit_mov_imm(st, 7, 0)
    \\  emit_syscall(st)
    \\  return i64_at(st, 8)
    \\}
    \\
    \\// --- 64-bit Linux x86-64 Static ELF64 Header + PT_LOAD + Section Table (0 libc) ---
    \\// Layout: Ehdr(64B) + Phdr(56B) + pad(8B) + .text(@0x80) + .shstrtab(17B) + Shdr[3](192B)
    \\
    \\fn emit_elf64_file(out_ptr: i64, text_len: i64) -> i64 {
    \\  let shstrtab_off: i64 = 128 + text_len
    \\  byte_set(out_ptr, shstrtab_off, 0)
    \\  byte_set(out_ptr, shstrtab_off + 1, 46)
    \\  byte_set(out_ptr, shstrtab_off + 2, 116)
    \\  byte_set(out_ptr, shstrtab_off + 3, 101)
    \\  byte_set(out_ptr, shstrtab_off + 4, 120)
    \\  byte_set(out_ptr, shstrtab_off + 5, 116)
    \\  byte_set(out_ptr, shstrtab_off + 6, 0)
    \\  byte_set(out_ptr, shstrtab_off + 7, 46)
    \\  byte_set(out_ptr, shstrtab_off + 8, 115)
    \\  byte_set(out_ptr, shstrtab_off + 9, 104)
    \\  byte_set(out_ptr, shstrtab_off + 10, 115)
    \\  byte_set(out_ptr, shstrtab_off + 11, 116)
    \\  byte_set(out_ptr, shstrtab_off + 12, 114)
    \\  byte_set(out_ptr, shstrtab_off + 13, 116)
    \\  byte_set(out_ptr, shstrtab_off + 14, 97)
    \\  byte_set(out_ptr, shstrtab_off + 15, 98)
    \\  byte_set(out_ptr, shstrtab_off + 16, 0)
    \\
    \\  let shdr_off: i64 = ((shstrtab_off + 24) >> 3) << 3
    \\  let total_len: i64 = shdr_off + 192
    \\  let mut zp: i64 = shstrtab_off + 17
    \\  while (zp < total_len) {
    \\    byte_set(out_ptr, zp, 0)
    \\    zp += 1
    \\  }
    \\
    \\  byte_set(out_ptr, 0, 127)
    \\  byte_set(out_ptr, 1, 69)
    \\  byte_set(out_ptr, 2, 76)
    \\  byte_set(out_ptr, 3, 70)
    \\  byte_set(out_ptr, 4, 2)
    \\  byte_set(out_ptr, 5, 1)
    \\  byte_set(out_ptr, 6, 1)
    \\  byte_set(out_ptr, 7, 0)
    \\  put_u16(out_ptr, 16, 2)
    \\  put_u16(out_ptr, 18, 62)
    \\  put_u32(out_ptr, 20, 1)
    \\  put_u64(out_ptr, 24, 4194432)
    \\  put_u64(out_ptr, 32, 64)
    \\  put_u64(out_ptr, 40, shdr_off)
    \\  put_u32(out_ptr, 48, 0)
    \\  put_u16(out_ptr, 52, 64)
    \\  put_u16(out_ptr, 54, 56)
    \\  put_u16(out_ptr, 56, 1)
    \\  put_u16(out_ptr, 58, 64)
    \\  put_u16(out_ptr, 60, 3)
    \\  put_u16(out_ptr, 62, 2)
    \\
    \\  let seg_sz: i64 = 128 + text_len
    \\  put_u32(out_ptr, 64, 1)
    \\  put_u32(out_ptr, 68, 5)
    \\  put_u64(out_ptr, 72, 0)
    \\  put_u64(out_ptr, 80, 4194304)
    \\  put_u64(out_ptr, 88, 4194304)
    \\  put_u64(out_ptr, 96, seg_sz)
    \\  put_u64(out_ptr, 104, seg_sz)
    \\  put_u64(out_ptr, 112, 4096)
    \\
    \\  let s1: i64 = shdr_off + 64
    \\  put_u32(out_ptr, s1, 1)
    \\  put_u32(out_ptr, s1 + 4, 1)
    \\  put_u64(out_ptr, s1 + 8, 6)
    \\  put_u64(out_ptr, s1 + 16, 4194432)
    \\  put_u64(out_ptr, s1 + 24, 128)
    \\  put_u64(out_ptr, s1 + 32, text_len)
    \\  put_u64(out_ptr, s1 + 48, 16)
    \\
    \\  let s2: i64 = shdr_off + 128
    \\  put_u32(out_ptr, s2, 7)
    \\  put_u32(out_ptr, s2 + 4, 3)
    \\  put_u64(out_ptr, s2 + 24, shstrtab_off)
    \\  put_u64(out_ptr, s2 + 32, 17)
    \\  put_u64(out_ptr, s2 + 48, 1)
    \\
    \\  return total_len
    \\}
    \\
;
