//! Pure Layer 1 Slab Core AArch64 (ARM64) instruction encoder (ALU, bitwise, shifts,
//! 1-instruction memory intrinsics, AAPCS64 96-byte callee-saved frames, `BL`/`RET`),
//! dual `_start` emitters (decimal `main()` stdout OR Darwin CLI file-I/O `SYS_open`/
//! `SYS_mmap`/`SYS_read`/`SYS_close`/`SYS_write`), and dynamic page-aligned 64-bit
//! Apple Silicon Mach-O (`ncmds = 8`, 0 `.dylib`, `LC_MAIN`) header writer for M96
//! (`slab-arm64-macho-v3` bare-metal self-hosting fixed point).

pub const ENCODER_AND_MACHO_V3_SOURCE =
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
    \\// --- AArch64 64-bit Encoders (ALU, Bitwise, Shifts, Memory, Branches, Frames) ---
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
    \\fn enc_and_reg(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2315255808 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_orr_reg(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2852126720 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_eor_reg(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 3388997632 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_lslv(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2596282368 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    \\}
    \\
    \\fn enc_asrv(rd: i64, rn: i64, rm: i64) -> i64 {
    \\  return 2596284416 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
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
    \\fn enc_ret() -> i64 { return 3596551104 }
    \\
    \\fn enc_ldr_uoff64(rt: i64, rn: i64, byte_off: i64) -> i64 {
    \\  return 4181721088 | (((byte_off >> 3) & 4095) << 10) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_strb(rt: i64, rn: i64, off12: i64) -> i64 {
    \\  return 956301312 | ((off12 & 4095) << 10) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_ldrb_reg(rt: i64, rn: i64, rm: i64) -> i64 {
    \\  return 945842176 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_strb_reg(rt: i64, rn: i64, rm: i64) -> i64 {
    \\  return 941647872 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_ldr_x_lsl3(rt: i64, rn: i64, rm: i64) -> i64 {
    \\  return 4167071744 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    \\}
    \\
    \\fn enc_str_x_lsl3(rt: i64, rn: i64, rm: i64) -> i64 {
    \\  return 4162877440 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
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
    \\fn enc_push_sp(rt: i64) -> i64 { return 4162785248 | (rt & 31) }
    \\fn enc_pop_sp(rt: i64) -> i64 { return 4165011424 | (rt & 31) }
    \\
    \\fn emit_mov_imm(st: i64, rd: i64, val: i64) -> i64 {
    \\  if (val >= 0 and val <= 65535) { return emit_inst(st, enc_movz(rd, val, 0)) }
    \\  if (val < 0 and (-1 - val) <= 65535) { return emit_inst(st, enc_movn(rd, -1 - val, 0)) }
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
    \\  if (emitted == 0) { emit_inst(st, enc_movz(rd, 0, 0)) }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\// --- AAPCS64 96-byte Recursive Function Prologue & Epilogue ---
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
    \\// --- Entry Mode A: Decimal i64 stdout (`SYS_write`) + `SYS_exit(0)` ---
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
    \\// --- Entry Mode B: Darwin CLI File-I/O (`SYS_open`/`SYS_mmap`/`SYS_read`/`SYS_write`) ---
    \\
    \\fn emit_cli_open_read(st: i64) -> i64 {
    \\  emit_inst(st, enc_stp_pre(29, 30, 31, -16))
    \\  emit_inst(st, enc_add_imm(29, 31, 0))
    \\  emit_inst(st, enc_mov_reg(19, 0))
    \\  emit_inst(st, enc_mov_reg(20, 1))
    \\  emit_inst(st, enc_cmp_imm(19, 2))
    \\  emit_inst(st, enc_bcond(10, 4))
    \\  emit_inst(st, enc_movz(0, 2, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_ldr_uoff64(0, 20, 8))
    \\  emit_inst(st, enc_movz(1, 0, 0))
    \\  emit_inst(st, enc_movz(2, 0, 0))
    \\  emit_inst(st, enc_movz(16, 5, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_bcond(3, 4))
    \\  emit_inst(st, enc_movz(0, 3, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_mov_reg(21, 0))
    \\  emit_inst(st, enc_movz(0, 0, 0))
    \\  emit_inst(st, enc_movz(1, 4, 1))
    \\  emit_inst(st, enc_movz(2, 3, 0))
    \\  emit_inst(st, enc_movz(3, 4098, 0))
    \\  emit_inst(st, enc_movn(4, 0, 0))
    \\  emit_inst(st, enc_movz(5, 0, 0))
    \\  emit_inst(st, enc_movz(16, 197, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_bcond(3, 4))
    \\  emit_inst(st, enc_movz(0, 1, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_mov_reg(22, 0))
    \\  emit_inst(st, enc_movz(23, 0, 0))
    \\  emit_inst(st, enc_movz(24, 4, 1))
    \\  let rloop: i64 = i64_at(st, 8)
    \\  emit_inst(st, enc_sub_reg(2, 24, 23))
    \\  let b_cap: i64 = emit_inst(st, enc_cbz(2, 0))
    \\  emit_inst(st, enc_mov_reg(0, 21))
    \\  emit_inst(st, enc_add_reg(1, 22, 23))
    \\  emit_inst(st, enc_movz(16, 3, 0))
    \\  emit_inst(st, 3556773889)
    \\  let b_err: i64 = emit_inst(st, enc_bcond(2, 0))
    \\  let b_eof: i64 = emit_inst(st, enc_cbz(0, 0))
    \\  emit_inst(st, enc_add_reg(23, 23, 0))
    \\  emit_inst(st, enc_b((rloop - i64_at(st, 8)) >> 2))
    \\  patch_inst(st, b_err, enc_bcond(2, (i64_at(st, 8) - b_err) >> 2))
    \\  emit_inst(st, enc_mov_reg(0, 21))
    \\  emit_inst(st, enc_movz(16, 6, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_movz(0, 4, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  let rdone: i64 = i64_at(st, 8)
    \\  patch_inst(st, b_cap, enc_cbz(2, (rdone - b_cap) >> 2))
    \\  patch_inst(st, b_eof, enc_cbz(0, (rdone - b_eof) >> 2))
    \\  emit_inst(st, enc_mov_reg(0, 21))
    \\  emit_inst(st, enc_movz(16, 6, 0))
    \\  return emit_inst(st, 3556773889)
    \\}
    \\
    \\fn emit_cli_run_write(st: i64) -> i64 {
    \\  emit_inst(st, enc_movz(0, 0, 0))
    \\  emit_inst(st, enc_movz(1, 16, 1))
    \\  emit_inst(st, enc_movz(2, 3, 0))
    \\  emit_inst(st, enc_movz(3, 4098, 0))
    \\  emit_inst(st, enc_movn(4, 0, 0))
    \\  emit_inst(st, enc_movz(5, 0, 0))
    \\  emit_inst(st, enc_movz(16, 197, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_bcond(3, 4))
    \\  emit_inst(st, enc_movz(0, 1, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  emit_inst(st, 3556773889)
    \\  emit_inst(st, enc_mov_reg(25, 0))
    \\  emit_inst(st, enc_mov_reg(0, 22))
    \\  emit_inst(st, enc_mov_reg(1, 23))
    \\  emit_inst(st, enc_mov_reg(2, 25))
    \\  let bl_cp: i64 = emit_inst(st, enc_bl(0))
    \\  record_call_fixup(st, bl_cp, i64_at(st, 22))
    \\  emit_inst(st, enc_mov_reg(26, 25))
    \\  emit_inst(st, enc_mov_reg(27, 0))
    \\  emit_inst(st, enc_cmp_imm(27, 0))
    \\  let w_skip: i64 = emit_inst(st, enc_bcond(13, 0))
    \\  let w_loop: i64 = i64_at(st, 8)
    \\  emit_inst(st, enc_movz(0, 1, 0))
    \\  emit_inst(st, enc_mov_reg(1, 26))
    \\  emit_inst(st, enc_mov_reg(2, 27))
    \\  emit_inst(st, enc_movz(16, 4, 0))
    \\  emit_inst(st, 3556773889)
    \\  let w_cs: i64 = emit_inst(st, enc_bcond(2, 0))
    \\  emit_inst(st, enc_cmp_imm(0, 0))
    \\  let w_le: i64 = emit_inst(st, enc_bcond(13, 0))
    \\  emit_inst(st, enc_add_reg(26, 26, 0))
    \\  emit_inst(st, enc_sub_reg(27, 27, 0))
    \\  emit_inst(st, enc_cmp_imm(27, 0))
    \\  emit_inst(st, enc_bcond(12, (w_loop - i64_at(st, 8)) >> 2))
    \\  let w_done: i64 = i64_at(st, 8)
    \\  patch_inst(st, w_skip, enc_bcond(13, (w_done - w_skip) >> 2))
    \\  patch_inst(st, w_cs, enc_bcond(2, (w_done - w_cs) >> 2))
    \\  patch_inst(st, w_le, enc_bcond(13, (w_done - w_le) >> 2))
    \\  emit_inst(st, enc_movz(0, 0, 0))
    \\  emit_inst(st, enc_movz(16, 1, 0))
    \\  return emit_inst(st, 3556773889)
    \\}
    \\
    \\// --- Dynamic Page-Aligned 64-bit Apple Silicon Mach-O Header (0 .dylib) ---
    \\
    \\fn emit_macho_header(out_ptr: i64, text_len: i64) -> i64 {
    \\  let seg: i64 = ((1024 + text_len + 16383) >> 14) << 14
    \\  let total: i64 = seg + 16
    \\  let mut zi: i64 = 0
    \\  while (zi < 128) { i64_set(out_ptr, zi, 0) zi += 1 }
    \\  zi = 1024 + text_len
    \\  while (zi < total) { put_u32(out_ptr, zi, 0) zi += 4 }
    \\  i64_set(out_ptr, 0, 72057649854544591)
    \\  i64_set(out_ptr, 1, 8589934592)
    \\  i64_set(out_ptr, 2, 2061584302088)
    \\  i64_set(out_ptr, 3, 2097285)
    \\  i64_set(out_ptr, 4, 309237645337)
    \\  i64_set(out_ptr, 5, 4997382908861767519)
    \\  i64_set(out_ptr, 6, 20306)
    \\  i64_set(out_ptr, 8, 4294967296)
    \\  i64_set(out_ptr, 13, 652835029017)
    \\  i64_set(out_ptr, 14, 92738097012575)
    \\  i64_set(out_ptr, 16, 4294967296)
    \\  i64_set(out_ptr, 17, seg)
    \\  i64_set(out_ptr, 19, seg)
    \\  i64_set(out_ptr, 20, 21474836485)
    \\  i64_set(out_ptr, 21, 1)
    \\  i64_set(out_ptr, 22, 128060447022943)
    \\  i64_set(out_ptr, 24, 92738097012575)
    \\  i64_set(out_ptr, 26, 4294968320)
    \\  i64_set(out_ptr, 27, text_len)
    \\  i64_set(out_ptr, 28, 8589935616)
    \\  i64_set(out_ptr, 30, 2147484672)
    \\  i64_set(out_ptr, 32, 309237645337)
    \\  i64_set(out_ptr, 33, 4919420967581409119)
    \\  i64_set(out_ptr, 34, 21577)
    \\  i64_set(out_ptr, 35, 4294967296 + seg)
    \\  i64_set(out_ptr, 36, 16384)
    \\  i64_set(out_ptr, 37, seg)
    \\  i64_set(out_ptr, 38, 16)
    \\  i64_set(out_ptr, 39, 4294967297)
    \\  i64_set(out_ptr, 41, 103079215106)
    \\  i64_set(out_ptr, 42, seg)
    \\  i64_set(out_ptr, 43, 17179869184 | seg)
    \\  i64_set(out_ptr, 44, 343597383691)
    \\  i64_set(out_ptr, 54, 137438953486)
    \\  i64_set(out_ptr, 55, 8247064187369422860)
    \\  i64_set(out_ptr, 56, 7816388782955523119)
    \\  i64_set(out_ptr, 57, 100)
    \\  i64_set(out_ptr, 58, 103079215154)
    \\  i64_set(out_ptr, 59, 3940649673949185)
    \\  i64_set(out_ptr, 60, 917504)
    \\  i64_set(out_ptr, 61, 105226698792)
    \\  i64_set(out_ptr, 62, 1024)
    \\  return total
    \\}
    \\
;
