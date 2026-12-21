//! Cross-platform x86-64 ELF64 disassembly test helper.
//! Prefers `llvm-objdump` (or Apple LLVM `objdump`), and normalizes GNU binutils
//! `objdump -d -M suffix` output into canonical LLVM AT&T syntax when GNU `objdump` is used.

const std = @import("std");
const root = @import("root.zig");

/// Disassembles an x86-64 ELF64 binary into canonical LLVM AT&T disassembly text.
pub fn disassembleX64(gpa: std.mem.Allocator, full_path: []const u8, only_text_section: bool) ![]u8 {
    // 1. Prefer `llvm-objdump` when present on PATH (Linux CI / dev with LLVM installed).
    const llvm_argv: []const []const u8 = if (only_text_section)
        &.{ "llvm-objdump", "-d", "--section=.text", full_path }
    else
        &.{ "llvm-objdump", "-d", full_path };

    if (root.runCapture(gpa, llvm_argv)) |res| {
        if (res.exit_code == 0) return res.stdout;
        gpa.free(res.stdout);
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    // 2. Check whether `objdump` is GNU binutils or LLVM (macOS `/usr/bin/objdump` is Apple LLVM).
    var is_gnu = false;
    if (root.runCapture(gpa, &.{ "objdump", "--version" })) |ver| {
        defer gpa.free(ver.stdout);
        if (std.mem.indexOf(u8, ver.stdout, "GNU") != null) is_gnu = true;
    } else |_| {}

    const argv: []const []const u8 = if (is_gnu)
        (if (only_text_section)
            &.{ "objdump", "-d", "-M", "suffix", "--section=.text", full_path }
        else
            &.{ "objdump", "-d", "-M", "suffix", full_path })
    else
        (if (only_text_section)
            &.{ "objdump", "-d", "--section=.text", full_path }
        else
            &.{ "objdump", "-d", full_path });

    const dis_res = try root.runCapture(gpa, argv);
    errdefer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    if (!is_gnu) return dis_res.stdout;
    defer gpa.free(dis_res.stdout);
    return normalizeGnuObjdumpToLlvm(gpa, dis_res.stdout);
}

fn canonicalMnemonic(raw: []const u8) []const u8 {
    if (std.mem.eql(u8, raw, "movabs")) return "movabsq";
    if (std.mem.eql(u8, raw, "call")) return "callq";
    if (std.mem.eql(u8, raw, "ret")) return "retq";
    if (std.mem.eql(u8, raw, "cqo")) return "cqto";
    if (std.mem.eql(u8, raw, "popcnt")) return "popcntl";
    return raw;
}

fn isHexDigit(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn appendNormalizedOperands(gpa: std.mem.Allocator, out: *std.ArrayList(u8), raw_ops: []const u8) !void {
    // Strip trailing GNU `# ...` address comment and whitespace.
    const no_comment = if (std.mem.indexOfScalar(u8, raw_ops, '#')) |c_idx|
        std.mem.trimEnd(u8, raw_ops[0..c_idx], " \t")
    else
        std.mem.trimEnd(u8, raw_ops, " \t");

    var paren_depth: usize = 0;
    var i: usize = 0;
    while (i < no_comment.len) {
        // Normalize GNU scale-1 SIB `(%rcx,%rax,1)` -> `(%rcx,%rax)`
        if (paren_depth > 0 and i + 3 <= no_comment.len and std.mem.eql(u8, no_comment[i .. i + 3], ",1)")) {
            try out.append(gpa, ')');
            paren_depth -= 1;
            i += 3;
            continue;
        }
        // Normalize GNU zero-displacement `0x0(` -> `(` at operand start (not part of `$0x0` or `-0x0`).
        if (paren_depth == 0 and i + 4 <= no_comment.len and std.mem.eql(u8, no_comment[i .. i + 4], "0x0(")) {
            const at_boundary = i == 0 or no_comment[i - 1] == ',' or no_comment[i - 1] == ' ';
            if (at_boundary) {
                try out.append(gpa, '(');
                paren_depth += 1;
                i += 4;
                continue;
            }
        }
        // Normalize GNU 64-bit two's-complement negative immediate `$0x<16 hex digits>` (bit 63 set) -> `$-0x<mag>`.
        if (i + 19 <= no_comment.len and std.mem.eql(u8, no_comment[i .. i + 3], "$0x")) {
            const hex_slice = no_comment[i + 3 .. i + 19];
            const after_end = i + 19 == no_comment.len or !isHexDigit(no_comment[i + 19]);
            if (after_end) {
                if (std.fmt.parseInt(u64, hex_slice, 16)) |val| {
                    if (val >= 0x8000_0000_0000_0000) {
                        const mag: u64 = 0 -% val;
                        try out.print(gpa, "$-0x{x}", .{mag});
                        i += 19;
                        continue;
                    }
                } else |_| {}
            }
        }
        const ch = no_comment[i];
        if (ch == '(') {
            paren_depth += 1;
            try out.append(gpa, ch);
        } else if (ch == ')') {
            if (paren_depth > 0) paren_depth -= 1;
            try out.append(gpa, ch);
        } else if (ch == ',' and paren_depth == 0) {
            try out.appendSlice(gpa, ", ");
            while (i + 1 < no_comment.len and no_comment[i + 1] == ' ') i += 1;
        } else {
            try out.append(gpa, ch);
        }
        i += 1;
    }
}

/// Normalizes GNU binutils `objdump -d -M suffix` output to match LLVM `objdump -d` conventions.
pub fn normalizeGnuObjdumpToLlvm(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    var first = true;
    while (lines.next()) |raw_line| {
        if (!first) try out.append(gpa, '\n');
        first = false;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        // GNU instruction lines: "  4000c9:\t55                   \tpushq  %rbp"
        const t1 = std.mem.indexOfScalar(u8, line, '\t') orelse {
            try out.appendSlice(gpa, line);
            continue;
        };
        if (std.mem.indexOfScalar(u8, line[0..t1], ':') == null) {
            try out.appendSlice(gpa, line);
            continue;
        }
        const rest = line[t1 + 1 ..];
        const t2_rel = std.mem.indexOfScalar(u8, rest, '\t') orelse {
            try out.appendSlice(gpa, line);
            continue;
        };
        const hex_bytes = rest[0..t2_rel];
        const insn = std.mem.trim(u8, rest[t2_rel + 1 ..], " \t");
        if (insn.len == 0) {
            try out.appendSlice(gpa, line);
            continue;
        }

        // Emit "<addr>: <hex>\t<mnemonic>[\t<operands>]" (single tab before instruction, like LLVM).
        try out.appendSlice(gpa, line[0..t1]);
        try out.append(gpa, ' ');
        try out.appendSlice(gpa, hex_bytes);
        try out.append(gpa, '\t');

        if (std.mem.indexOfAny(u8, insn, " \t")) |sp| {
            const mnem = canonicalMnemonic(insn[0..sp]);
            const ops = std.mem.trimStart(u8, insn[sp + 1 ..], " \t");
            try out.appendSlice(gpa, mnem);
            if (ops.len > 0) {
                try out.append(gpa, '\t');
                try appendNormalizedOperands(gpa, &out, ops);
            }
        } else {
            try out.appendSlice(gpa, canonicalMnemonic(insn));
        }
    }
    return out.toOwnedSlice(gpa);
}

test "normalizeGnuObjdumpToLlvm matches LLVM AT&T syntax across GNU binutils patterns" {
    const gpa = std.testing.allocator;
    const gnu_sample =
        "Disassembly of section .text:\n" ++
        "  4000c9:\t55                   \tpushq  %rbp\n" ++
        "  4000ca:\t48 89 e5             \tmovq   %rsp,%rbp\n" ++
        "  4000cd:\t48 83 ec 08          \tsubq   $0x8,%rsp\n" ++
        "  4000d1:\t48 83 f9 ff          \tcmpq   $0xffffffffffffffff,%rcx\n" ++
        "  4000d5:\t48 81 f8 01 f0 ff ff \tcmpq   $0xfffffffffffff001,%rax\n" ++
        "  4000dc:\t48 b8 00 00 00 00 00 \tmovabs $0x8000000000000000,%rax\n" ++
        "  4000e6:\t48 b8 00 00 00 80 00 \tmovabs $0x80000000,%rax\n" ++
        "  4000f0:\t43 88 7c 0d 00       \tmovb   %dil,0x0(%r13,%r9,1)\n" ++
        "  4000f5:\t4f 8b 7c e5 00       \tmovq   0x0(%r13,%r12,8),%r15\n" ++
        "  4000fa:\t0f b6 04 01          \tmovzbl (%rcx,%rax,1),%eax\n" ++
        "  4000fe:\t48 8d 3d 10 00 00 00 \tleaq   0x10(%rip),%rdi        # 400115\n" ++
        "  400105:\tf3 0f b8 c9          \tpopcnt %ecx,%ecx\n" ++
        "  400109:\te8 10 00 00 00       \tcall   40011e\n" ++
        "  40010e:\t48 99                \tcqo    \n" ++
        "  400110:\t0f 05                \tsyscall \n" ++
        "  400112:\tc3                   \tret    ";

    const norm = try normalizeGnuObjdumpToLlvm(gpa, gnu_sample);
    defer gpa.free(norm);

    for ([_][]const u8{
        "\tpushq\t%rbp\n",
        "\tmovq\t%rsp, %rbp\n",
        "\tsubq\t$0x8, %rsp\n",
        "\tcmpq\t$-0x1, %rcx\n",
        "\tcmpq\t$-0xfff, %rax\n",
        "\tmovabsq\t$-0x8000000000000000, %rax\n",
        "\tmovabsq\t$0x80000000, %rax\n",
        "\tmovb\t%dil, (%r13,%r9)\n",
        "\tmovq\t(%r13,%r12,8), %r15\n",
        "\tmovzbl\t(%rcx,%rax), %eax\n",
        "\tleaq\t0x10(%rip), %rdi\n",
        "\tpopcntl\t%ecx, %ecx\n",
        "\tcallq\t40011e\n",
        "\tcqto\n",
        "\tsyscall\n",
        "\tretq",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, norm, want) != null);
    }
}
