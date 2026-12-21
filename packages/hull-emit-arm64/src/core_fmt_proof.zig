//! Pure Layer 1 M56 Native Slab Source Normalizer Proof compiled directly from
//! Slab Core source into standalone Apple Silicon ARM64 Mach-O executables
//! (zero LLVM, zero C compiler, zero external linker).
//!
//! Exercises read-only `__const` input slices `(in_ptr, in_len)` in `(X0, X1)`,
//! `SYS_mmap` writable anonymous output buffers `out_ptr` in `X2`, 1-instruction
//! `byte_at(ptr, idx)` -> `LDRB Wt, [Xn, Xm]` and `byte_set(ptr, idx, val)` ->
//! `STRB Wt, [Xn, Xm]`, direct `SYS_write` stdout streaming (`print_out_buf`),
//! and in-process `CNTVCT_EL0` read+write throughput benchmarking.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const cg = @import("core_codegen.zig");

/// Real Slab-Source Comment-Stripper & Canonical Token-Stream Normalizer in Slab Core.
/// Semantics:
/// - Strips `// ...` line comments while preserving `"..."` string literals (including
///   `\"` and `\\` escapes, interior spaces, and `//` inside strings) verbatim.
/// - Collapses horizontal whitespace runs (`' '`, `'\t'`) outside strings to single `' '`.
/// - Strips trailing horizontal whitespace before `\n` (and before EOF) and normalizes CRLF -> LF.
/// - Drops comment-only lines cleanly without injecting spurious blank lines, strips
///   leading/trailing blank lines, and collapses consecutive blank lines to a single blank line.
/// - Preserves exact line structure and every non-comment token verbatim; returns `out_len` in `X0`.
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

pub const DEFAULT_OUT_BUF_SIZE: usize = 64 * 1024;

pub const FmtThroughputMetrics = struct {
    in_bytes: usize,
    out_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
    in_mb_per_sec: f64,
    out_mb_per_sec: f64,
    total_rw_mb_per_sec: f64,
};

/// Compiles `SLAB_FMT_CORE_SOURCE` directly into a standalone ARM64 Mach-O executable
/// with `source_to_fmt` embedded in `__TEXT,__const`, a `SYS_mmap` writable buffer of at least
/// `out_buf_size` bytes passed in `X2`, and optional stdout streaming or `CNTVCT_EL0` timing.
pub fn compileNativeFmtMachO(
    gpa: std.mem.Allocator,
    source_to_fmt: []const u8,
    out_buf_size: usize,
    print_out_buf: bool,
    bench_iters: u64,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_FMT_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "normalize_slab",
            .const_slice = source_to_fmt,
            .out_buf_size = @max(out_buf_size, source_to_fmt.len),
            .print_out_buf = print_out_buf,
            .bench_iters = bench_iters,
        }},
    });
}

/// Compiles `SLAB_FMT_CORE_SOURCE` with `force_stack_locals = true` to verify FP/SP stack-spill parity.
pub fn compileNativeFmtForceStackMachO(
    gpa: std.mem.Allocator,
    source_to_fmt: []const u8,
    out_buf_size: usize,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_FMT_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "normalize_slab",
            .const_slice = source_to_fmt,
            .out_buf_size = @max(out_buf_size, source_to_fmt.len),
            .print_out_buf = true,
        }},
        .force_stack_locals = true,
    });
}

/// Independent Zig reference implementation of the exact `normalize_slab` specification.
/// Caller owns the returned slice and must free it with `gpa.free`.
pub fn referenceNormalizeSlab(gpa: std.mem.Allocator, source: []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, source.len);

    var i: usize = 0;
    var line_has_tok = false;
    var pending_space = false;
    var blank_pending = false;

    while (i < source.len) {
        const ch = source[i];
        switch (ch) {
            '\r' => {
                i += 1;
            },
            ' ', '\t' => {
                pending_space = true;
                i += 1;
            },
            '\n' => {
                if (line_has_tok) {
                    try out.append(gpa, '\n');
                    line_has_tok = false;
                } else if (out.items.len > 0) {
                    blank_pending = true;
                }
                pending_space = false;
                i += 1;
            },
            '/' => {
                if (i + 1 < source.len and source[i + 1] == '/') {
                    i += 2;
                    while (i < source.len and source[i] != '\n') : (i += 1) {}
                    if (!line_has_tok) {
                        pending_space = false;
                        if (i < source.len) i += 1;
                    }
                } else {
                    if (!line_has_tok) {
                        if (blank_pending) {
                            try out.append(gpa, '\n');
                            blank_pending = false;
                        }
                        line_has_tok = true;
                    }
                    if (pending_space) {
                        try out.append(gpa, ' ');
                        pending_space = false;
                    }
                    try out.append(gpa, '/');
                    i += 1;
                }
            },
            '"' => {
                if (!line_has_tok) {
                    if (blank_pending) {
                        try out.append(gpa, '\n');
                        blank_pending = false;
                    }
                    line_has_tok = true;
                }
                if (pending_space) {
                    try out.append(gpa, ' ');
                    pending_space = false;
                }
                try out.append(gpa, '"');
                i += 1;
                while (i < source.len) {
                    const sc = source[i];
                    if (sc == '\\' and i + 1 < source.len) {
                        try out.appendSlice(gpa, source[i..][0..2]);
                        i += 2;
                    } else if (sc == '"') {
                        try out.append(gpa, '"');
                        i += 1;
                        break;
                    } else if (sc == '\n') {
                        break;
                    } else {
                        try out.append(gpa, sc);
                        i += 1;
                    }
                }
            },
            else => {
                if (!line_has_tok) {
                    if (blank_pending) {
                        try out.append(gpa, '\n');
                        blank_pending = false;
                    }
                    line_has_tok = true;
                }
                if (pending_space) {
                    try out.append(gpa, ' ');
                    pending_space = false;
                }
                try out.append(gpa, ch);
                i += 1;
            },
        }
    }

    return out.toOwnedSlice(gpa);
}

/// Verifies via Stage 0 `slab_syntax.lexer.lex` that `normalized` contains zero `.comment`
/// tokens and preserves every non-comment token tag and exact lexeme from `original` verbatim.
/// Returns the exact count of preserved non-comment tokens.
pub fn verifyTokenStreamParity(gpa: std.mem.Allocator, original: []const u8, normalized: []const u8) !usize {
    var orig_toks = try slab_syntax.lexer.lex(gpa, original);
    defer orig_toks.deinit(gpa);
    var norm_toks = try slab_syntax.lexer.lex(gpa, normalized);
    defer norm_toks.deinit(gpa);

    const orig_tags = orig_toks.items(.tag);
    const norm_tags = norm_toks.items(.tag);

    var oi: usize = 0;
    var ni: usize = 0;
    var preserved: usize = 0;
    while (true) {
        while (oi < orig_tags.len and orig_tags[oi] == .comment) : (oi += 1) {}
        if (ni >= norm_tags.len or oi >= orig_tags.len) return error.TokenCountMismatch;
        if (norm_tags[ni] == .comment) return error.CommentNotStripped;
        if (orig_tags[oi] != norm_tags[ni]) return error.TokenTagMismatch;
        if (orig_tags[oi] == .eof) break;

        const orig_slice = slab_syntax.lexer.sliceOf(original, &orig_toks, oi);
        const norm_slice = slab_syntax.lexer.sliceOf(normalized, &norm_toks, ni);
        if (!std.mem.eql(u8, orig_slice, norm_slice)) return error.TokenLexemeMismatch;
        preserved += 1;
        oi += 1;
        ni += 1;
    }
    return preserved;
}

/// Computes native ARM64 normalizer throughput in decimal MB/s (1e6 B/s) for input,
/// output, and combined read+write memory traffic.
pub fn computeFmtThroughput(
    in_bytes: usize,
    out_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
) FmtThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const total_in: f64 = @as(f64, @floatFromInt(@as(u64, in_bytes) * iters));
    const total_out: f64 = @as(f64, @floatFromInt(@as(u64, out_bytes) * iters));
    return .{
        .in_bytes = in_bytes,
        .out_bytes = out_bytes,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .in_mb_per_sec = (total_in / 1_000_000.0) / elapsed_s,
        .out_mb_per_sec = (total_out / 1_000_000.0) / elapsed_s,
        .total_rw_mb_per_sec = ((total_in + total_out) / 1_000_000.0) / elapsed_s,
    };
}
