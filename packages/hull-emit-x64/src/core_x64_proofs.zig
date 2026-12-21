//! Pure Layer 1 M58 Native Linux x86-64 ELF64 Slab Lexer & Normalizer Proofs.
//! Compiles real Slab Core `lex_count_tokens` and `normalize_slab` directly to
//! standalone Linux x86-64 static ELF64 executables (`EM_X86_64`) with zero LLVM,
//! zero C compiler, zero external linker, and zero `slab_sys`.

const std = @import("std");
const core_x64 = @import("core_x64.zig");

pub const SLAB_E2E_CORE_SOURCE = @import("core_e2e_src.zig").SLAB_E2E_CORE_SOURCE;
pub const DEFAULT_OUT_BUF_SIZE: usize = 64 * 1024;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 524_288;

/// Real Slab-Source Lexer written in pure Slab Core (Stage 0 token-count parity).
/// Uses 1-instruction `byte_at(ptr, idx)` -> `MOVZX eax, BYTE PTR [rcx + rax]`.
pub const SLAB_LEXER_CORE_SOURCE =
    \\fn lex_count_tokens(ptr: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut count: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut sc: i64 = 0
    \\  let mut scan: i64 = 0
    \\
    \\  while (i < len) {
    \\    c = byte_at(ptr, i)
    \\
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) {
    \\      i += 1
    \\    } else if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      count += 1
    \\    } else if (c == 34) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if (sc == 34) {
    \\          i += 1
    \\          scan = 0
    \\        } else if (sc == 92 and i + 1 < len) {
    \\          i += 2
    \\        } else if (sc == 10) {
    \\          scan = 0
    \\        } else {
    \\          i += 1
    \\        }
    \\      }
    \\      count += 1
    \\    } else if (c >= 48 and c <= 57) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or sc == 95) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      if (i + 1 < len and byte_at(ptr, i) == 46) {
    \\        sc = byte_at(ptr, i + 1)
    \\        if (sc >= 48 and sc <= 57) {
    \\          i += 2
    \\          scan = 1
    \\          while (scan == 1 and i < len) {
    \\            sc = byte_at(ptr, i)
    \\            if ((sc >= 48 and sc <= 57) or sc == 95) {
    \\              i += 1
    \\            } else {
    \\              scan = 0
    \\            }
    \\          }
    \\        }
    \\      }
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or (sc >= 65 and sc <= 90)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      count += 1
    \\    } else if (c == 47 and i + 1 < len and byte_at(ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < len and byte_at(ptr, i) != 10) {
    \\        i += 1
    \\      }
    \\      count += 1
    \\    } else if (c == 35) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or (sc >= 97 and sc <= 102) or (sc >= 65 and sc <= 70)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      count += 1
    \\    } else if (c == 64) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < len) {
    \\        sc = byte_at(ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      count += 1
    \\    } else {
    \\      if (i + 1 < len) {
    \\        sc = byte_at(ptr, i + 1)
    \\        if ((c == 46 and sc == 46) or (c == 45 and (sc == 62 or sc == 61)) or (c == 61 and (sc == 61 or sc == 62)) or (sc == 61 and (c == 33 or c == 60 or c == 62 or c == 43 or c == 94))) {
    \\          i += 2
    \\        } else {
    \\          i += 1
    \\        }
    \\      } else {
    \\        i += 1
    \\      }
    \\      count += 1
    \\    }
    \\  }
    \\
    \\  return count
    \\}
;

/// Real Slab-Source Comment-Stripper & Canonical Token-Stream Normalizer in Slab Core.
/// Uses 1-instruction `byte_at(in_ptr, i)` (`MOVZX`) and `byte_set(out_ptr, out_i, c)` (`MOV byte ptr`).
pub const SLAB_FMT_CORE_SOURCE =
    \\fn normalize_slab(in_ptr: i64, in_len: i64, out_ptr: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut out_i: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut line_has_tok: i64 = 0
    \\  let mut pending_space: i64 = 0
    \\  let mut blank_pending: i64 = 0
    \\  let mut in_str: i64 = 0
    \\
    \\  while (i < in_len) {
    \\    c = byte_at(in_ptr, i)
    \\
    \\    if (c > 47) {
    \\      if (line_has_tok == 0) {
    \\        if (blank_pending == 1) {
    \\          byte_set(out_ptr, out_i, 10)
    \\          out_i += 1
    \\          blank_pending = 0
    \\        }
    \\        line_has_tok = 1
    \\      }
    \\      if (pending_space == 1) {
    \\        byte_set(out_ptr, out_i, 32)
    \\        out_i += 1
    \\        pending_space = 0
    \\      }
    \\      byte_set(out_ptr, out_i, c)
    \\      out_i += 1
    \\      i += 1
    \\    } else if (c == 32 or c == 9) {
    \\      pending_space = 1
    \\      i += 1
    \\    } else if (c == 10) {
    \\      if (line_has_tok == 1) {
    \\        byte_set(out_ptr, out_i, 10)
    \\        out_i += 1
    \\        line_has_tok = 0
    \\      } else if (out_i > 0) {
    \\        blank_pending = 1
    \\      }
    \\      pending_space = 0
    \\      i += 1
    \\    } else if (c == 13) {
    \\      i += 1
    \\    } else if (c == 47 and i + 1 < in_len and byte_at(in_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < in_len and byte_at(in_ptr, i) != 10) {
    \\        i += 1
    \\      }
    \\      if (line_has_tok == 0) {
    \\        pending_space = 0
    \\        if (i < in_len) {
    \\          i += 1
    \\        }
    \\      }
    \\    } else if (c == 34) {
    \\      if (line_has_tok == 0) {
    \\        if (blank_pending == 1) {
    \\          byte_set(out_ptr, out_i, 10)
    \\          out_i += 1
    \\          blank_pending = 0
    \\        }
    \\        line_has_tok = 1
    \\      }
    \\      if (pending_space == 1) {
    \\        byte_set(out_ptr, out_i, 32)
    \\        out_i += 1
    \\        pending_space = 0
    \\      }
    \\      byte_set(out_ptr, out_i, 34)
    \\      out_i += 1
    \\      i += 1
    \\      in_str = 1
    \\      while (in_str == 1 and i < in_len) {
    \\        c = byte_at(in_ptr, i)
    \\        if (c == 92 and i + 1 < in_len) {
    \\          byte_set(out_ptr, out_i, 92)
    \\          out_i += 1
    \\          c = byte_at(in_ptr, i + 1)
    \\          byte_set(out_ptr, out_i, c)
    \\          out_i += 1
    \\          i += 2
    \\        } else if (c == 34) {
    \\          byte_set(out_ptr, out_i, 34)
    \\          out_i += 1
    \\          i += 1
    \\          in_str = 0
    \\        } else if (c == 10) {
    \\          in_str = 0
    \\        } else {
    \\          byte_set(out_ptr, out_i, c)
    \\          out_i += 1
    \\          i += 1
    \\        }
    \\      }
    \\    } else {
    \\      if (line_has_tok == 0) {
    \\        if (blank_pending == 1) {
    \\          byte_set(out_ptr, out_i, 10)
    \\          out_i += 1
    \\          blank_pending = 0
    \\        }
    \\        line_has_tok = 1
    \\      }
    \\      if (pending_space == 1) {
    \\        byte_set(out_ptr, out_i, 32)
    \\        out_i += 1
    \\        pending_space = 0
    \\      }
    \\      byte_set(out_ptr, out_i, c)
    \\      out_i += 1
    \\      i += 1
    \\    }
    \\  }
    \\
    \\  return out_i
    \\}
;

/// Compiles `SLAB_LEXER_CORE_SOURCE` directly to a standalone Linux x86-64 static ELF64
/// executable with `source_to_lex` embedded in `.rodata` and passed as `(RDI, RSI)`.
pub fn compileNativeLexerX64Elf(
    gpa: std.mem.Allocator,
    source_to_lex: []const u8,
) core_x64.CompileError![]u8 {
    return core_x64.compileCoreToX64Elf(gpa, SLAB_LEXER_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "lex_count_tokens",
            .const_slice = source_to_lex,
        }},
    });
}

/// Compiles `SLAB_FMT_CORE_SOURCE` directly to a standalone Linux x86-64 static ELF64
/// executable with `source_to_fmt` embedded in `.rodata`, a Linux `SYS_mmap` RW output buffer
/// passed in `RDX`, and optional `SYS_write` stdout streaming (`print_out_buf`).
pub fn compileNativeFmtX64Elf(
    gpa: std.mem.Allocator,
    source_to_fmt: []const u8,
    out_buf_size: usize,
    print_out_buf: bool,
) core_x64.CompileError![]u8 {
    return core_x64.compileCoreToX64Elf(gpa, SLAB_FMT_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "normalize_slab",
            .const_slice = source_to_fmt,
            .out_buf_size = @max(out_buf_size, source_to_fmt.len),
            .print_out_buf = print_out_buf,
        }},
    });
}

/// Compiles the 14-function 3-pass Slab-to-JS compiler (`SLAB_E2E_CORE_SOURCE`) directly into
/// ONE standalone zero-libc Linux x86-64 static ELF64 CLI binary (`slab-x64-js <file.hull>`)
/// with ZERO `.rodata` embedded source.
pub fn compileNativeCliX64Elf(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
) core_x64.CompileError![]u8 {
    return core_x64.compileCoreToX64Elf(gpa, SLAB_E2E_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_js",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
    });
}
