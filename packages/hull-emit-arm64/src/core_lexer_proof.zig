//! Pure Layer 1 M50 Native Slab Lexer Proof compiled directly from Slab Core source
//! into standalone Apple Silicon ARM64 Mach-O executables (zero LLVM, zero C compiler,
//! zero external linker).
//!
//! Exercises read-only `__const` byte slices passed as `(ptr, len)` in `(X0, X1)`,
//! the 1-instruction `byte_at(ptr, idx)` -> `LDRB Wd, [Xn, Xm]` intrinsic, compound
//! short-circuit logical conditions, and in-process `CNTVCT_EL0` throughput timing.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const cg = @import("core_codegen.zig");

/// Real Slab-Source Lexer written in pure Slab Core.
/// Recognizes every Slab v0.1 lexical class with exact Stage 0 `slab_syntax.lexer.lex`
/// token-count parity (excluding trailing `.eof`):
/// - Whitespace/newlines (`' '`, `'\t'`, `'\r'`, `'\n'`)
/// - `//` line comments
/// - `"..."` string literals with `\` escape pairs and newline termination
/// - `#hex` color literals
/// - `@annotations`
/// - Identifiers & keywords (`[A-Za-z_][A-Za-z0-9_]*`)
/// - Numeric literals with `_` separators, optional `.digits`, and unit suffixes (`16px`, `4KB`, `0.5`)
/// - Multi-char operators (`..`, `->`, `-=`, `==`, `=>`, `!=`, `<=`, `>=`, `+=`, `^=`)
/// - Single-char punctuation and fallback invalid bytes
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

pub const BenchOutput = struct {
    token_count: i64,
    elapsed_ns: u64,
};

pub const ThroughputMetrics = struct {
    bytes_per_scan: usize,
    tokens_per_scan: u64,
    iters: u64,
    elapsed_ns: u64,
    mb_per_sec: f64,
    m_tokens_per_sec: f64,
};

/// Compiles `SLAB_LEXER_CORE_SOURCE` directly into a standalone ARM64 Mach-O executable
/// with `source_to_lex` embedded in `__TEXT,__const` and passed as `(ptr, len)` to
/// `lex_count_tokens`. Set `bench_iters > 1` for an in-process `CNTVCT_EL0`-timed loop.
pub fn compileNativeLexerMachO(
    gpa: std.mem.Allocator,
    source_to_lex: []const u8,
    bench_iters: u64,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_LEXER_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "lex_count_tokens",
            .const_slice = source_to_lex,
            .bench_iters = bench_iters,
        }},
    });
}

/// Compiles `SLAB_LEXER_CORE_SOURCE` with multiple `CoreCall` invocations (e.g., batch
/// parity across multiple embedded source buffers or forced stack-frame verification).
pub fn compileNativeLexerMultiMachO(
    gpa: std.mem.Allocator,
    calls: []const cg.CoreCall,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_LEXER_CORE_SOURCE, .{
        .calls = calls,
        .force_stack_locals = force_stack_locals,
    });
}

/// Stage 0 reference token count from `slab_syntax.lexer.lex` (excluding trailing `.eof`).
pub fn referenceStage0TokenCount(gpa: std.mem.Allocator, source: []const u8) !i64 {
    var tokens = try slab_syntax.lexer.lex(gpa, source);
    defer tokens.deinit(gpa);
    if (tokens.len == 0) return 0;
    const tags = tokens.items(.tag);
    std.debug.assert(tags[tokens.len - 1] == .eof);
    return @intCast(tokens.len - 1);
}

/// Parses `<token_count>\n<elapsed_ns>\n` printed by a timed `CoreCall` benchmark binary.
pub fn parseBenchStdout(stdout: []const u8) !BenchOutput {
    var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, stdout, "\n"), '\n');
    const tok_str = it.next() orelse return error.MalformedBenchOutput;
    const ns_str = it.next() orelse return error.MalformedBenchOutput;
    if (it.next() != null) return error.MalformedBenchOutput;
    return .{
        .token_count = try std.fmt.parseInt(i64, tok_str, 10),
        .elapsed_ns = try std.fmt.parseInt(u64, ns_str, 10),
    };
}

/// Computes native ARM64 lexing throughput in decimal MB/s (1e6 B/s) and million tokens/s.
pub fn computeThroughput(
    bytes_per_scan: usize,
    tokens_per_scan: u64,
    iters: u64,
    elapsed_ns: u64,
) ThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const total_bytes: f64 = @as(f64, @floatFromInt(@as(u64, bytes_per_scan) * iters));
    const total_tokens: f64 = @as(f64, @floatFromInt(tokens_per_scan * iters));
    return .{
        .bytes_per_scan = bytes_per_scan,
        .tokens_per_scan = tokens_per_scan,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .mb_per_sec = (total_bytes / 1_000_000.0) / elapsed_s,
        .m_tokens_per_sec = (total_tokens / 1_000_000.0) / elapsed_s,
    };
}
