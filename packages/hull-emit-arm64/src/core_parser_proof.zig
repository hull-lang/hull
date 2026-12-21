//! Pure Layer 1 M59 Multi-Pass Native ARM64 Slab SoA Lexer + Top-Level Declaration Parser.
//! Compiles directly from Slab Core source (`core_parser_src.zig`) into standalone Apple Silicon
//! ARM64 Mach-O executables (zero LLVM, zero C compiler, zero external linker).

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const cg = @import("core_codegen.zig");

pub const SLAB_PARSER_CORE_SOURCE = @import("core_parser_src.zig").SLAB_PARSER_CORE_SOURCE;
pub const DEFAULT_SLAB_BYTES: usize = 512 * 1024;

pub const DeclSummary = struct {
    hull: u16 = 0,
    view: u16 = 0,
    action: u16 = 0,
    style: u16 = 0,
    theme: u16 = 0,
    machine: u16 = 0,
    route: u16 = 0,
    use_decl: u16 = 0,
    fn_decl: u16 = 0,
    other: u16 = 0,
    balanced: bool = true,
    tok_count: u32 = 0,

    pub fn totalDecls(self: DeclSummary) u32 {
        return @as(u32, self.hull) + self.view + self.action + self.style +
            self.theme + self.machine + self.route + self.use_decl + self.fn_decl + self.other;
    }
};

pub fn unpackDeclSummary(packed_val: i64) DeclSummary {
    const u: u64 = @bitCast(packed_val);
    return .{
        .hull = @intCast((u >> 0) & 31),
        .view = @intCast((u >> 5) & 31),
        .action = @intCast((u >> 10) & 31),
        .style = @intCast((u >> 15) & 63),
        .theme = @intCast((u >> 21) & 15),
        .machine = @intCast((u >> 25) & 15),
        .route = @intCast((u >> 29) & 15),
        .use_decl = @intCast((u >> 33) & 15),
        .fn_decl = @intCast((u >> 37) & 15),
        .other = @intCast((u >> 41) & 31),
        .balanced = ((u >> 46) & 1) == 1,
        .tok_count = @intCast((u >> 47) & 65535),
    };
}

/// Computes exact Stage 0 reference declaration summary via `slab_syntax.parseUnit`
/// (`slab_syntax.lexer.lex` + `slab_syntax.ast.parse`).
pub fn referenceStage0DeclSummary(gpa: std.mem.Allocator, source: []const u8) !DeclSummary {
    var unit = try slab_syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);

    var s: DeclSummary = .{
        .balanced = unit.parse.diagnostics.items.len == 0,
        .tok_count = if (unit.tokens.len > 0) @intCast(unit.tokens.len - 1) else 0,
    };
    for (unit.parse.decls.items(.kind)) |dk| {
        switch (dk) {
            .hull => s.hull += 1,
            .view => s.view += 1,
            .action => s.action += 1,
            .style => s.style += 1,
            .theme => s.theme += 1,
            .machine => s.machine += 1,
            .route => s.route += 1,
            .use_decl => s.use_decl += 1,
            .budget, .test_block, .fuzz_block, .bench_block, .enum_decl, .hitch, .spec, .wire, .query, .stream => s.other += 1,
        }
    }
    return s;
}

pub fn slabBytesForSource(source_len: usize) usize {
    return @max(DEFAULT_SLAB_BYTES, (source_len + 16) * 24);
}

/// Compiles `SLAB_PARSER_CORE_SOURCE` directly into a standalone ARM64 Mach-O executable
/// with `source_to_parse` embedded in `__TEXT,__const` and a `SYS_mmap` 3-array SoA slab.
pub fn compileNativeParserMachO(
    gpa: std.mem.Allocator,
    source_to_parse: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_PARSER_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "parse_slab_file",
            .const_slice = source_to_parse,
            .out_buf_size = slabBytesForSource(source_to_parse.len),
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const ParserThroughputMetrics = struct {
    source_bytes: usize,
    tok_count: u32,
    decl_count: u32,
    iters: u64,
    elapsed_ns: u64,
    mb_per_sec: f64,
    m_tokens_per_sec: f64,
    decls_per_sec: f64,
    files_per_sec: f64,
};

pub fn computeParserThroughput(
    source_bytes: usize,
    tok_count: u32,
    decl_count: u32,
    iters: u64,
    elapsed_ns: u64,
) ParserThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const f_iters: f64 = @floatFromInt(iters);
    return .{
        .source_bytes = source_bytes,
        .tok_count = tok_count,
        .decl_count = decl_count,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .mb_per_sec = (@as(f64, @floatFromInt(source_bytes)) * f_iters / 1_000_000.0) / elapsed_s,
        .m_tokens_per_sec = (@as(f64, @floatFromInt(tok_count)) * f_iters / 1_000_000.0) / elapsed_s,
        .decls_per_sec = (@as(f64, @floatFromInt(decl_count)) * f_iters) / elapsed_s,
        .files_per_sec = f_iters / elapsed_s,
    };
}
