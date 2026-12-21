//! Pure Layer 1 Slab Core AArch64 (ARM64) instruction encoder, AAPCS64 callee-saved
//! frame prologue/epilogue (`STP`/`LDP` `X29, X30` + `X19..X28`, `BL`, `RET`, 16-byte
//! `SP` push/pop), Darwin decimal `SYS_write` + `SYS_exit(0)` helper, and 16,400-byte
//! 64-bit Mach-O (`ncmds = 8`, 0 `.dylib`, `LC_MAIN` entry) header writer for M93
//! (`slab-arm64-macho-v2`).

pub const ENCODER_AND_MACHO_V2_SOURCE =
    \\fn put_u32(buf: i64, off: i64, v: i64) -> i64 {
    \\  byte_set(buf, off, v & 255)
    \\  byte_set(buf, off + 1, (v >> 8) & 255)
    \\  byte_set(buf, off + 2, (v >> 16) & 255)
    \\  byte_set(buf, off + 3, (v >> 24) & 255)
    \\  return off + 4
    \\}
    \\
    \\fn emit_inst(st: i64, inst: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let cp: i64 = i64_at(st, 8)
    \\  put_u32(out_ptr, 1024 + cp, inst)
    \\  i64_set(st, 8, cp + 4)
    \\  return cp
    \\}
    \\
    \\fn patch_inst(st: i64, cp: i64, inst: i64) -> i64 {
    \\  put_u32(i64_at(st, 2), 1024 + cp, inst)
    \\  return cp
    \\}
    \\
    \\// --- AArch64 64-bit Machine Code Encoders (ALU, Branches, BL/RET, AAPCS64 Frames) ---
    \\
    \\fn enc_movz(rd: i64, imm16: i64, hw: i64) -> i64 {
    \\  return 3531603968 | ((hw & 3) << 21) | ((imm16 & 65535) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_movk(rd: i64, imm16: i64, hw: i64) -> i64 {
    \\  return 4068474880 | ((hw & 3) << 21) | ((imm16 & 65535) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_movn(rd: i64, imm16: i64, hw: i64) -> i64 {
    \\  return 2457862144 | ((hw & 3) << 21) | ((imm16 & 65535) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_mov_reg(rd: i64, rm: i64) -> i64 {
    \\  return 2852127712 | ((rm & 31) << 16) | (rd & 31)
    \\}
    \\
    \\fn enc_add_reg(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2332033024 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_sub_reg(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 3405774848 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_mul(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2600500224 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_sdiv(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2596277248 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_udiv(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2596276224 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_msub(rd: i64, rn: i64, rm: i64, ra: i64) -> i64 {
    \\  return 2600501248 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_cmp_reg(rn: i64, rm: i64) -> i64 {
    \\  return 3942645791 | ((rm & 31) << 16) | ((rn & 31) << 5)
    \\}
    \\
    \\fn enc_cmp_imm(rn: i64, imm12: i64) -> i64 {
    \\  return 4043309087 | ((imm12 & 4095) << 10) | ((rn & 31) << 5)
    \\}
    \\
    \\fn enc_add_imm(rd: i64, rn: i64, imm12: i64) -> i64 {
    \\  return 2432696320 | ((imm12 & 4095) << 10) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_sub_imm(rd: i64, rn: i64, imm12: i64) -> i64 {
    \\  return 3506438144 | ((imm12 & 4095) << 10) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_b(word_delta: i64) -> i64 {
    \\  return 335544320 | (word_delta & 67108863)
    \\}
    \\
    \\fn enc_bl(word_delta: i64) -> i64 {
    \\  return 2483027968 | (word_delta & 67108863)
    \\}
    \\
    \\fn enc_bcond(cond: i64, word_delta: i64) -> i64 {
    \\  return 1409286144 | ((word_delta & 524287) << 5) | (cond & 15)
    \\}
    \\
    \\fn enc_cbz(rt: i64, word_delta: i64) -> i64 {
    \\  return 3019898880 | ((word_delta & 524287) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_cbnz(rt: i64, word_delta: i64) -> i64 {
    \\  return 3036676096 | ((word_delta & 524287) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_cset(rd: i64, cond: i64) -> i64 {
    \\  return 2594113504 | (((cond ^ 1) & 15) << 12) | (rd & 31)
    \\}
    \\
    \\fn enc_ret() -> i64 {
    \\  return 3596551104
    \\}
    \\
    \\fn enc_strb(rt: i64, rn: i64, off12: i64) -> i64 {
    \\  return 956301312 | ((off12 & 4095) << 10) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_stp_pre(rt1: i64, rt2: i64, rn: i64, byte_off: i64) -> i64 {
    \\  return 2843738112 | (((byte_off >> 3) & 127) << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    \\}
    \\
    \\fn enc_ldp_post(rt1: i64, rt2: i64, rn: i64, byte_off: i64) -> i64 {
    \\  return 2831155200 | (((byte_off >> 3) & 127) << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    \\}
    \\
    \\fn enc_stp_off(rt1: i64, rt2: i64, rn: i64, byte_off: i64) -> i64 {
    \\  return 2835349504 | (((byte_off >> 3) & 127) << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    \\}
    \\
    \\fn enc_ldp_off(rt1: i64, rt2: i64, rn: i64, byte_off: i64) -> i64 {
    \\  return 2839543808 | (((byte_off >> 3) & 127) << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    \\}
    \\
    \\fn enc_push_sp(rt: i64) -> i64 {
    \\  return 4162785248 | (rt & 31)
    \\}
    \\
    \\fn enc_pop_sp(rt: i64) -> i64 {
    \\  return 4165011424 | (rt & 31)
    \\}
    \\
    \\fn emit_mov_imm(st: i64, rd: i64, val: i64) -> i64 {
    \\  if (val >= 0 and val <= 65535) {
    \\    return emit_inst(st, enc_movz(rd, val, 0))
    \\  }
    \\  if (val < 0 and (-1 - val) <= 65535) {
    \\    return emit_inst(st, enc_movn(rd, -1 - val, 0))
    \\  }
    \\  let mut emitted: i64 = 0
    \\  let mut hw: i64 = 0
    \\  let mut part: i64 = 0
    \\  while (hw < 4) {
    \\    part = (val >> (hw * 16)) & 65535
    \\    if (part != 0) {
    \\      if (emitted == 0) {
    \\        emit_inst(st, enc_movz(rd, part, hw))
    \\        emitted = 1
    \\      } else {
    \\        emit_inst(st, enc_movk(rd, part, hw))
    \\      }
    \\    }
    \\    hw += 1
    \\  }
    \\  if (emitted == 0) {
    \\    emit_inst(st, enc_movz(rd, 0, 0))
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\// --- Full AAPCS64 96-byte Recursive Function Prologue & Epilogue ---
    \\
    \\fn emit_fn_prologue(st: i64, param_count: i64) -> i64 {
    \\  emit_inst(st, enc_stp_pre(29, 30, 31, -96))
    \\  emit_inst(st, enc_add_imm(29, 31, 0))
    \\  emit_inst(st, enc_stp_off(19, 20, 31, 16))
    \\  emit_inst(st, enc_stp_off(21, 22, 31, 32))
    \\  emit_inst(st, enc_stp_off(23, 24, 31, 48))
    \\  emit_inst(st, enc_stp_off(25, 26, 31, 64))
    \\  emit_inst(st, enc_stp_off(27, 28, 31, 80))
    \\  let mut pi: i64 = 0
    \\  while (pi < param_count) {
    \\    emit_inst(st, enc_mov_reg(19 + pi, pi))
    \\    pi += 1
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_fn_epilogue(st: i64) -> i64 {
    \\  emit_inst(st, enc_ldp_off(27, 28, 31, 80))
    \\  emit_inst(st, enc_ldp_off(25, 26, 31, 64))
    \\  emit_inst(st, enc_ldp_off(23, 24, 31, 48))
    \\  emit_inst(st, enc_ldp_off(21, 22, 31, 32))
    \\  emit_inst(st, enc_ldp_off(19, 20, 31, 16))
    \\  emit_inst(st, enc_ldp_post(29, 30, 31, 96))
    \\  return emit_inst(st, enc_ret())
    \\}
    \\
    \\// --- Decimal i64 stdout (`SYS_write`) + `SYS_exit(0)` Epilogue (31 ARM64 insts) ---
    \\
    \\fn emit_epilogue(st: i64) -> i64 {
    \\  emit_inst(st, enc_sub_imm(31, 31, 32))
    \\  emit_inst(st, enc_add_imm(1, 31, 32))
    \\  emit_inst(st, enc_movz(2, 1, 0))
    \\  emit_inst(st, enc_sub_imm(1, 1, 1))
    \\  emit_inst(st, enc_movz(5, 10, 0))
    \\  emit_inst(st, enc_strb(5, 1, 0))
    \\  emit_inst(st, enc_movz(6, 0, 0))
    \\  emit_inst(st, enc_cmp_imm(0, 0))
    \\  emit_inst(st, enc_bcond(10, 3))
    \\  emit_inst(st, enc_movz(6, 1, 0))
    \\  emit_inst(st, enc_sub_reg(0, 31, 0))
    \\  emit_inst(st, enc_movz(3, 10, 0))
    \\  emit_inst(st, enc_udiv(4, 0, 3))
    \\  emit_inst(st, enc_msub(5, 4, 3, 0))
    \\  emit_inst(st, enc_add_imm(5, 5, 48))
    \\  emit_inst(st, enc_sub_imm(1, 1, 1))
    \\  emit_inst(st, enc_strb(5, 1, 0))
    \\  emit_inst(st, enc_add_imm(2, 2, 1))
    \\  emit_inst(st, enc_mov_reg(0, 4))
    \\  emit_inst(st, enc_cbnz(0, -7))
    \\  emit_inst(st, enc_cbz(6, 5))
    \\  emit_inst(st, enc_sub_imm(1, 1, 1))
    \\  emit_inst(st, enc_movz(5, 45, 0))
    \\  emit_inst(st, enc_strb(5, 1, 0))
    \\  emit_inst(st, enc_add_imm(2, 2, 1))
    \\  emit_inst(st, enc_movz(0, 1, 0))
    \\  emit_inst(st, enc_movz(16, 4, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_movz(0, 0, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  return i64_at(st, 8)
    \\}
    \\
    \\// --- 16,400 B 64-bit Apple Silicon Mach-O Header + 8 Load Commands (0 .dylib) ---
    \\
    \\fn emit_macho_header(out_ptr: i64, text_len: i64) -> i64 {
    \\  // 1. mach_header_64 (32 B, words 0..3)
    \\  i64_set(out_ptr, 0, 72057649854544591)
    \\  i64_set(out_ptr, 1, 8589934592)
    \\  i64_set(out_ptr, 2, 2061584302088)
    \\  i64_set(out_ptr, 3, 2097285)
    \\
    \\  // 2. LC_SEGMENT_64 __PAGEZERO (72 B, words 4..12)
    \\  i64_set(out_ptr, 4, 309237645337)
    \\  i64_set(out_ptr, 5, 4997382908861767519)
    \\  i64_set(out_ptr, 6, 20306)
    \\  i64_set(out_ptr, 8, 4294967296)
    \\
    \\  // 3. LC_SEGMENT_64 __TEXT + __text section (152 B, words 13..31)
    \\  i64_set(out_ptr, 13, 652835029017)
    \\  i64_set(out_ptr, 14, 92738097012575)
    \\  i64_set(out_ptr, 16, 4294967296)
    \\  i64_set(out_ptr, 17, 16384)
    \\  i64_set(out_ptr, 19, 16384)
    \\  i64_set(out_ptr, 20, 21474836485)
    \\  i64_set(out_ptr, 21, 1)
    \\  i64_set(out_ptr, 22, 128060447022943)
    \\  i64_set(out_ptr, 24, 92738097012575)
    \\  i64_set(out_ptr, 26, 4294968320)
    \\  i64_set(out_ptr, 27, text_len)
    \\  i64_set(out_ptr, 28, 8589935616)
    \\  i64_set(out_ptr, 30, 2147484672)
    \\
    \\  // 4. LC_SEGMENT_64 __LINKEDIT (72 B, words 32..40)
    \\  i64_set(out_ptr, 32, 309237645337)
    \\  i64_set(out_ptr, 33, 4919420967581409119)
    \\  i64_set(out_ptr, 34, 21577)
    \\  i64_set(out_ptr, 35, 4294983680)
    \\  i64_set(out_ptr, 36, 16384)
    \\  i64_set(out_ptr, 37, 16384)
    \\  i64_set(out_ptr, 38, 16)
    \\  i64_set(out_ptr, 39, 4294967297)
    \\
    \\  // 5. LC_SYMTAB (24 B, words 41..43)
    \\  i64_set(out_ptr, 41, 103079215106)
    \\  i64_set(out_ptr, 42, 16384)
    \\  i64_set(out_ptr, 43, 17179885568)
    \\
    \\  // 6. LC_DYSYMTAB (80 B, words 44..53)
    \\  i64_set(out_ptr, 44, 343597383691)
    \\
    \\  // 7. LC_LOAD_DYLINKER /usr/lib/dyld (32 B, words 54..57)
    \\  i64_set(out_ptr, 54, 137438953486)
    \\  i64_set(out_ptr, 55, 8247064187369422860)
    \\  i64_set(out_ptr, 56, 7816388782955523119)
    \\  i64_set(out_ptr, 57, 100)
    \\
    \\  // 8. LC_BUILD_VERSION macOS 14.0 (24 B, words 58..60)
    \\  i64_set(out_ptr, 58, 103079215154)
    \\  i64_set(out_ptr, 59, 3940649673949185)
    \\  i64_set(out_ptr, 60, 917504)
    \\
    \\  // 9. LC_MAIN entryoff=0x400 (24 B, words 61..63)
    \\  i64_set(out_ptr, 61, 105226698792)
    \\  i64_set(out_ptr, 62, 1024)
    \\  return 16400
    \\}
    \\
;
