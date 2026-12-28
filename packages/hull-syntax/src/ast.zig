//! 8-byte flat postorder ParseTree + SoA top-level Decl table + BLAKE3 early cutoff.
//! Every `ParseNode` is exactly 8 bytes (`comptime` asserted -> 8 nodes per 64-byte
//! L1 cache line), stored contiguously in postorder with 32-bit indices (zero pointers).

const std = @import("std");
const lexer = @import("lexer.zig");
const intern_mod = @import("intern.zig");
const parse_decl = @import("parse_decl.zig");
const parse_tune = @import("parse_tune.zig");
const parse_layout = @import("parse_layout.zig");
pub const TuneSpec = parse_tune.TuneSpec;
pub const LayoutKind = parse_layout.LayoutKind;

const TokenList = lexer.TokenList;
const InternPool = intern_mod.InternPool;
const InternId = intern_mod.InternId;

pub const NodeKind = enum(u8) {
    root,
    use_decl,
    budget_decl,
    theme_decl,
    style_decl,
    enum_decl,
    machine_decl,
    hitch_decl,
    spec_decl,
    hull_decl,
    route_decl,
    wire_decl,
    query_decl,
    stream_decl,
    action_decl,
    view_decl,
    test_decl,
    fuzz_decl,
    bench_decl,
    field_entry,
    index_entry,
    derived_entry,
    capability_entry,
    op_entry,
    param,
    clause_requires,
    clause_ensures,
    clause_effects,
    block,
    stmt_let,
    stmt_emit,
    stmt_dispatch,
    stmt_assert,
    stmt_return,
    stmt_if,
    stmt_match,
    stmt_each,
    stmt_for,
    stmt_assign,
    expr_atom,
    prop_entry,
};

/// Exactly 8 bytes -> 8 ParseNodes per 64-byte L1 cache line.
pub const ParseNode = extern struct {
    kind: NodeKind,
    flags: u8 = 0, // bit 0 = is_pub, bit 1 = is_mut, bit 2 = has_policy, bit 3 = persist, bit 4 = is_optimistic, bit 5 = is_shared, bit 6 = is_compute, bit 7 = is_gpu_only
    extra: u16 = 0, // child count or policy tag
    payload: u32 = 0, // token index or InternId
};

comptime {
    std.debug.assert(@sizeOf(ParseNode) == 8);
}

pub const DeclKind = enum(u8) {
    use_decl,
    budget,
    theme,
    style,
    enum_decl,
    machine,
    hitch,
    spec,
    hull,
    route,
    wire,
    query,
    stream,
    action,
    view,
    test_block,
    fuzz_block,
    bench_block,
};

pub const OverflowPolicy = enum(u8) {
    reject = 0,
    ring = 1,
    lru = 2,
    drop_newest = 3,
};

/// `@workgroup_size(x, y, z)` of a bare `@compute`.
pub const DEFAULT_WORKGROUP_SIZE = [3]u32{ 64, 1, 1 };

pub const Decl = struct {
    kind: DeclKind,
    is_pub: bool,
    persist: bool = false,
    is_optimistic: bool = false,
    is_shared: bool = false,
    /// `@diff`: compile-time reverse-mode AD synthesizes `grad_<name>` alongside `@shared fn`.
    is_diff: bool = false,
    is_compute: bool = false,
    /// `gpu hull`: the table has a WGSL layout and no bytes in Wasm linear memory.
    is_gpu_only: bool = false,
    /// `uniform hull`: 16-byte std140 WGSL uniform struct with 0 B Wasm RAM.
    is_uniform: bool = false,
    /// `@workgroup hull`: workgroup-shared SRAM table (`var<workgroup>`, 0 B Wasm RAM, 0 bindings).
    is_workgroup: bool = false,
    /// `@ephemeral hull`: transient table excluded from canonical state hash/reset.
    is_ephemeral: bool = false,
    /// Table memory layout (`@layout(soa)` default or `@layout(aosoa4)`).
    layout_kind: LayoutKind = .soa,
    /// `@varying struct`: inter-stage vertex/fragment WGSL struct.
    is_varying: bool = false,
    /// `@vertex fn`: WGSL vertex shader entry point.
    is_vertex: bool = false,
    /// `@fragment fn`: WGSL fragment shader entry point.
    is_fragment: bool = false,
    /// `@gpu_fn fn`: GPU-only WGSL helper function reading hull tables.
    is_gpu_fn: bool = false,
    workgroup_size: [3]u32 = DEFAULT_WORKGROUP_SIZE,
    tune: TuneSpec = .{},
    name_id: InternId,
    name_tok: u32,
    start_tok: u32,
    body_start_tok: u32,
    end_tok: u32,
    node_idx: u32,
    capacity: u32 = 1,
    policy: OverflowPolicy = .reject,
    sig_hash: [32]u8,
    body_hash: [32]u8,
};

pub const Fix = struct {
    start_byte: u32,
    end_byte: u32,
    replacement: []const u8,
};

pub const Diagnostic = struct {
    code: []const u8,
    message: []const u8,
    counterexample: []const u8 = "",
    tip: []const u8,
    byte_start: u32,
    byte_end: u32,
    line: u32,
    col: u32,
    fix: ?Fix = null,

    pub fn isWarning(self: Diagnostic) bool {
        return std.mem.startsWith(u8, self.code, "W_");
    }
};

pub const ParseResult = struct {
    nodes: std.ArrayList(ParseNode) = .empty,
    decls: std.MultiArrayList(Decl) = .empty,
    diagnostics: std.ArrayList(Diagnostic) = .empty,
    file_sig_hash: [32]u8 = [_]u8{0} ** 32,
    file_body_hash: [32]u8 = [_]u8{0} ** 32,

    pub fn deinit(self: *ParseResult, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        self.decls.deinit(gpa);
        self.diagnostics.deinit(gpa);
    }
};

pub fn parse(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    pool: *InternPool,
) !ParseResult {
    return parse_decl.parseDecls(gpa, source, tokens, pool);
}

pub fn declToNodeKind(k: DeclKind) NodeKind {
    return switch (k) {
        .use_decl => .use_decl,
        .budget => .budget_decl,
        .theme => .theme_decl,
        .style => .style_decl,
        .enum_decl => .enum_decl,
        .machine => .machine_decl,
        .hitch => .hitch_decl,
        .spec => .spec_decl,
        .hull => .hull_decl,
        .route => .route_decl,
        .wire => .wire_decl,
        .query => .query_decl,
        .stream => .stream_decl,
        .action => .action_decl,
        .view => .view_decl,
        .test_block => .test_decl,
        .fuzz_block => .fuzz_decl,
        .bench_block => .bench_decl,
    };
}

pub fn parseUnsignedStripUnderscore(text: []const u8) ?u32 {
    var val: u64 = 0;
    var digits: usize = 0;
    for (text) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') break;
        val = val * 10 + (c - '0');
        if (val > std.math.maxInt(u32)) return null;
        digits += 1;
    }
    if (digits == 0) return null;
    return @intCast(val);
}

test "8-byte postorder ParseTree + early cutoff on locked v0.1 syntax" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const base =
        \\hull Counter {
        \\  step: i32
        \\  value: i32
        \\}
        \\action inc(c: mut Counter) effects pure {
        \\  c.value += c.step
        \\}
    ;
    const comment_edit =
        \\// added comment + whitespace
        \\hull   Counter {
        \\  step: i32
        \\  value: i32
        \\}
        \\action inc(c: mut Counter) effects pure {
        \\  c.value += c.step
        \\}
    ;
    const body_edit =
        \\hull Counter {
        \\  step: i32
        \\  value: i32
        \\}
        \\action inc(c: mut Counter) effects pure {
        \\  c.value += 2
        \\}
    ;

    var t1 = try lexer.lex(gpa, base);
    defer t1.deinit(gpa);
    var p1 = try parse(gpa, base, &t1, &pool);
    defer p1.deinit(gpa);

    var t2 = try lexer.lex(gpa, comment_edit);
    defer t2.deinit(gpa);
    var p2 = try parse(gpa, comment_edit, &t2, &pool);
    defer p2.deinit(gpa);

    var t3 = try lexer.lex(gpa, body_edit);
    defer t3.deinit(gpa);
    var p3 = try parse(gpa, body_edit, &t3, &pool);
    defer p3.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), p1.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 2), p1.decls.len);
    try std.testing.expectEqualSlices(u8, &p1.file_sig_hash, &p2.file_sig_hash);
    try std.testing.expectEqualSlices(u8, &p1.file_body_hash, &p2.file_body_hash);
    try std.testing.expectEqualSlices(u8, &p1.file_sig_hash, &p3.file_sig_hash);
    try std.testing.expect(!std.mem.eql(u8, &p1.file_body_hash, &p3.file_body_hash));
}

test "parses route, wire, query, stream, persist, optimistic, and for-range" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const src =
        \\hull Tasks[256, ring] persist {
        \\  done: [256]u8
        \\}
        \\wire Api {
        \\  get list "/api/tasks" -> [256]u8 @idempotent
        \\  ws feed "/ws/tasks" -> u32
        \\}
        \\query AllTasks from Api.list -> Tasks {
        \\  key_by: id
        \\}
        \\stream TaskStream from Api.feed -> Tasks {
        \\  decode: TaskEvent
        \\}
        \\route "/tasks/:id" {
        \\  params { id: u32 }
        \\  search { tab: u8 }
        \\  preload: AllTasks
        \\  view: TaskView
        \\}
        \\action bulk_reset(t: mut Tasks, n: u16) optimistic effects Api.list {
        \\  for i in 0..n {
        \\    t.done[i] = 0
        \\  }
        \\}
    ;
    var toks = try lexer.lex(gpa, src);
    defer toks.deinit(gpa);
    var parsed = try parse(gpa, src, &toks, &pool);
    defer parsed.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), parsed.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 6), parsed.decls.len);
    try std.testing.expectEqual(DeclKind.hull, parsed.decls.items(.kind)[0]);
    try std.testing.expect(parsed.decls.items(.persist)[0]);
    try std.testing.expectEqual(DeclKind.wire, parsed.decls.items(.kind)[1]);
    try std.testing.expectEqual(DeclKind.query, parsed.decls.items(.kind)[2]);
    try std.testing.expectEqual(DeclKind.stream, parsed.decls.items(.kind)[3]);
    try std.testing.expectEqual(DeclKind.route, parsed.decls.items(.kind)[4]);
    try std.testing.expectEqual(DeclKind.action, parsed.decls.items(.kind)[5]);
    try std.testing.expect(parsed.decls.items(.is_optimistic)[5]);

    var saw_for = false;
    for (parsed.nodes.items) |n| {
        if (n.kind == .stmt_for) saw_for = true;
    }
    try std.testing.expect(saw_for);
}

test "negative oracle: malformed locked syntax produces actionable codes & fixes" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const cases = [_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "hull Counter { value: i32", .code = "E_SYNTAX_UNCLOSED" },
        .{ .src = "hull 123 { value: i32 }", .code = "E_SYNTAX_NAME" },
        .{ .src = "hull Logs[1024, badpolicy] { x: [1024]u8 }", .code = "E_UNKNOWN_POLICY" },
        .{ .src = "hull Counter { value: i32; }", .code = "E_SYNTAX_SEMICOLON" },
        .{ .src = "use foo.*", .code = "E_NO_BARREL_WILDCARD" },
        .{ .src = "nonsense_top", .code = "E_SYNTAX_TOP_LEVEL" },
    };

    for (cases) |c| {
        var toks = try lexer.lex(gpa, c.src);
        defer toks.deinit(gpa);
        var parsed = try parse(gpa, c.src, &toks, &pool);
        defer parsed.deinit(gpa);

        try std.testing.expect(parsed.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings(c.code, parsed.diagnostics.items[0].code);
        try std.testing.expect(parsed.diagnostics.items[0].tip.len > 0);
    }
}

test "parses first-class machine declarations with states, hooks, and terminal markers" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const src =
        \\pub machine DialogState {
        \\  initial: Closed
        \\
        \\  state Closed {
        \\    on OPEN -> Open do on_open
        \\  }
        \\
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\
        \\machine JobFlow {
        \\  initial: Queued
        \\  state Queued { on START -> Done }
        \\  @terminal state Done {}
        \\}
    ;
    var toks = try lexer.lex(gpa, src);
    defer toks.deinit(gpa);
    var parsed = try parse(gpa, src, &toks, &pool);
    defer parsed.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), parsed.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 2), parsed.decls.len);
    try std.testing.expectEqual(DeclKind.machine, parsed.decls.items(.kind)[0]);
    try std.testing.expect(parsed.decls.items(.is_pub)[0]);
    try std.testing.expectEqualStrings("DialogState", pool.slice(parsed.decls.items(.name_id)[0]));
    try std.testing.expectEqual(DeclKind.machine, parsed.decls.items(.kind)[1]);
    try std.testing.expectEqualStrings("JobFlow", pool.slice(parsed.decls.items(.name_id)[1]));
}

test "parses @shared fn on same line, previous line, and with pub; rejects @shared on non-fn" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const src =
        \\@shared fn ramp(x: f32) -> f32 { return x }
        \\@shared
        \\fn sheer(u: f32) -> f32 { return u * u }
        \\pub @shared fn wave_mode(x: f32) -> f32 { return x }
        \\@shared pub fn helper(x: f32) -> f32 { return x }
    ;
    var toks = try lexer.lex(gpa, src);
    defer toks.deinit(gpa);
    var parsed = try parse(gpa, src, &toks, &pool);
    defer parsed.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), parsed.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 4), parsed.decls.len);
    for (0..4) |di| {
        try std.testing.expectEqual(DeclKind.action, parsed.decls.items(.kind)[di]);
        try std.testing.expect(parsed.decls.items(.is_shared)[di]);
    }
    try std.testing.expect(!parsed.decls.items(.is_pub)[0]);
    try std.testing.expect(!parsed.decls.items(.is_pub)[1]);
    try std.testing.expect(parsed.decls.items(.is_pub)[2]);
    try std.testing.expect(parsed.decls.items(.is_pub)[3]);

    const bad = "@shared hull Foo { x: f32 }";
    var bad_toks = try lexer.lex(gpa, bad);
    defer bad_toks.deinit(gpa);
    var bad_parsed = try parse(gpa, bad, &bad_toks, &pool);
    defer bad_parsed.deinit(gpa);
    try std.testing.expect(bad_parsed.diagnostics.items.len > 0);
    try std.testing.expectEqualStrings("E_SYNTAX_SHARED", bad_parsed.diagnostics.items[0].code);
}
