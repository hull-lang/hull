//! Pure, zero-I/O `hull-syntax` package.
//! Exports: `intern` (`InternPool`), `lexer` (5B SoA tokens), `ast` (8B flat postorder
//! `ParseNode` + BLAKE3 early-cutoff hashes + rich `Diagnostic`s), and `applyFixes`.
//! Enforced by `build.zig`: CANNOT import `hull-sys` or perform OS I/O.

const std = @import("std");

pub const intern = @import("intern.zig");
pub const lexer = @import("lexer.zig");
pub const ast = @import("ast.zig");
pub const syntax_hints = @import("syntax_hints.zig");
pub const isContextualIdent = @import("keywords.zig").isContextualIdent;

pub const ParsedUnit = struct {
    tokens: lexer.TokenList,
    pool: intern.InternPool,
    parse: ast.ParseResult,

    pub fn deinit(self: *ParsedUnit, gpa: std.mem.Allocator) void {
        self.parse.deinit(gpa);
        self.pool.deinit(gpa);
        self.tokens.deinit(gpa);
    }
};

pub fn parseUnit(gpa: std.mem.Allocator, source: []const u8) !ParsedUnit {
    var tokens = try lexer.lex(gpa, source);
    errdefer tokens.deinit(gpa);

    var pool = try intern.InternPool.init(gpa);
    errdefer pool.deinit(gpa);

    var parsed = try ast.parse(gpa, source, &tokens, &pool);
    errdefer parsed.deinit(gpa);

    return .{
        .tokens = tokens,
        .pool = pool,
        .parse = parsed,
    };
}

/// Applies non-overlapping machine-applicable byte-span fixes from `diagnostics`
/// in deterministic source-offset order (even when emitted across multiple passes).
pub fn applyFixes(gpa: std.mem.Allocator, source: []const u8, diagnostics: []const ast.Diagnostic) ![]u8 {
    var fixes: std.ArrayList(ast.Fix) = .empty;
    defer fixes.deinit(gpa);
    for (diagnostics) |d| {
        const f = d.fix orelse continue;
        if (f.start_byte <= f.end_byte and f.end_byte <= source.len) {
            try fixes.append(gpa, f);
        }
    }
    std.mem.sort(ast.Fix, fixes.items, {}, struct {
        fn lt(_: void, a: ast.Fix, b: ast.Fix) bool {
            return if (a.start_byte != b.start_byte) a.start_byte < b.start_byte else a.end_byte < b.end_byte;
        }
    }.lt);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, source.len);

    var cursor: usize = 0;
    for (fixes.items) |fix| {
        if (fix.start_byte < cursor) continue;
        try out.appendSlice(gpa, source[cursor..fix.start_byte]);
        try out.appendSlice(gpa, fix.replacement);
        cursor = fix.end_byte;
    }
    try out.appendSlice(gpa, source[cursor..]);
    return out.toOwnedSlice(gpa);
}

test {
    _ = intern;
    _ = lexer;
    _ = ast;
    _ = syntax_hints;
    _ = @import("tests_syntax_stress.zig");
    _ = @import("tests_syntax_hints.zig");
    _ = @import("tests_syntax_compute.zig");
    _ = @import("tests_syntax_tune.zig");
    _ = @import("tests_syntax_layout.zig");
}

test "applyFixes removes forbidden semicolons cleanly" {
    const gpa = std.testing.allocator;
    const broken = "hull Counter {\n  value: i32;\n}\n";
    var unit = try parseUnit(gpa, broken);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), unit.parse.diagnostics.items.len);
    try std.testing.expectEqualStrings("E_SYNTAX_SEMICOLON", unit.parse.diagnostics.items[0].code);

    const fixed = try applyFixes(gpa, broken, unit.parse.diagnostics.items);
    defer gpa.free(fixed);
    try std.testing.expectEqualStrings("hull Counter {\n  value: i32\n}\n", fixed);
}

test "top-level @budget(...) parses cleanly and updates file_sig_hash" {
    const gpa = std.testing.allocator;
    const src_a = "@budget(hull_bytes: 256, tables: 1)\nhull Counter {\n  value: i32\n}\n";
    const src_b = "@budget(hull_bytes: 512, tables: 1)\nhull Counter {\n  value: i32\n}\n";
    var ua = try parseUnit(gpa, src_a);
    defer ua.deinit(gpa);
    var ub = try parseUnit(gpa, src_b);
    defer ub.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ua.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 0), ub.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 1), ua.parse.decls.len);
    try std.testing.expect(!std.mem.eql(u8, &ua.parse.file_sig_hash, &ub.parse.file_sig_hash));
}

test "hull-syntax fuzz: parser never panics or leaks on arbitrary bytes" {
    try std.testing.fuzz({}, fuzzParse, .{});
}

fn fuzzParse(_: void, smith: *std.testing.Smith) !void {
    const gpa = std.testing.allocator;
    var buf: [256]u8 = undefined;
    const len = smith.valueRangeAtMost(u16, 0, buf.len);
    const slice = buf[0..len];
    smith.bytes(slice);

    var unit = try parseUnit(gpa, slice);
    defer unit.deinit(gpa);
}
