//! M121 Adversarial Syntax Stress Suite (`hull-syntax`).
//! Pure Layer 1: imports ONLY `std` and `root.zig` (ZERO `slab_sys` or OS I/O).

const std = @import("std");
const syntax = @import("root.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;

const MEGA_SRC =
    \\// M121 full-grammar mega-program covering all 18 DeclKinds + @budget + @crdt
    \\@budget(hull_bytes: 16384, tables: 5, machines: 1, view_nodes: 32)
    \\use std.units
    \\budget { cold_bytes: 8KB, hull_bytes: 16KB }
    \\theme Deck { bg: #ffffff, fg: #09090b, accent: #38bdf8ff, dark { bg: #09090b, fg: #fafafa } }
    \\style Badge(tone: Tone) uses Deck {
    \\  padding: 12px, transition: [transform, opacity] 150ms
    \\  hover { opacity: 0.9 }
    \\  focus_visible { outline: None, ring: 2px Deck.accent }
    \\  match tone { Tone.Ok => { bg: Deck.accent }, Tone.Warn => { bg: Deck.fg } }
    \\}
    \\enum Tone { Ok, Warn, Fail }
    \\hull Events[1024, ring] persist {
    \\  count: u32, code: [1024]u16
    \\  index by_code on code asc
    \\  derived active: u32
    \\}
    \\hull Cache[64, lru] { key: [64]u32 }
    \\hull Drops[32, drop_newest] { tag: [32]u8 }
    \\hull Strict[16, reject] { val: [16]i32 }
    \\hull Cursors[8, ring] @crdt(lww) { x: [8]f32, y: [8]f32 }
    \\pub machine DialogState {
    \\  initial: Closed
    \\  state Closed { on OPEN -> Open do on_open }
    \\  state Open { entry: focus_first, exit: restore_focus, on CLOSE -> Closed }
    \\  @terminal state Done {}
    \\}
    \\wire Api { get list "/api/events" -> Events @idempotent, ws feed "/ws/events" -> u32 }
    \\query EventFeed from Api.list -> Events { key_by: id }
    \\stream LiveEvents from Api.feed -> Events { decode: EventPkt }
    \\route "/events/:id" { params { id: u32 } search { tab: u8 } preload: EventFeed view: EventView }
    \\hitch Storage {
    \\  op flush(frame: consume VideoFrame) -> Result(unit, IoErr)
    \\    requires response_header("Cross-Origin-Opener-Policy", "same-origin")
    \\    ensures released(frame)
    \\}
    \\spec WebGpu {
    \\  capability webgpu when chrome >= 113 or (firefox >= 141 and not gpu_blocklisted)
    \\  hitch GpuDevice(Frame, ExtTex) {
    \\    op bind(f: borrow Frame) -> ExtTex requires capability(webgpu) ensures lifetime(result) <= current_microtask
    \\  }
    \\}
    \\action push_event(e: mut Events, v: u16) optimistic effects Api.list
    \\  requires v > 0 and e.count < 1024 ensures e.code[0] == v {
    \\  let x = v
    \\  for i in 0..4 { e.code[i] = x }
    \\  if x > 1 { emit EventAdded }
    \\  return
    \\}
    \\view EventView(e: Events) uses Badge {
    \\  @dom Stack(dir: Col, gap: 8px) { each row in e { Text(label: "fn shade(x: f32) -> f32") } }
    \\}
    \\test "mega_smoke" { assert true }
    \\fuzz "mega_fuzz" { dispatch push_event }
    \\bench "mega_bench" { for i in 0..8 { let k = i } }
;

fn assertTokenSpanInvariants(src: []const u8, tokens: *const lexer.TokenList) !void {
    try std.testing.expect(tokens.len >= 1);
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    try std.testing.expectEqual(lexer.Tag.eof, tags[tokens.len - 1]);
    try std.testing.expectEqual(@as(u32, @intCast(src.len)), starts[tokens.len - 1]);
    for (0..tokens.len - 1) |i| {
        const s = starts[i];
        try std.testing.expect(s < src.len);
        const end = lexer.tokenEnd(src, tags[i], s);
        try std.testing.expect(end > s and end <= src.len and end <= starts[i + 1]);
        try std.testing.expectEqualStrings(src[s..end], lexer.sliceOf(src, tokens, i));
    }
}

fn assertDiagSpanInvariants(src: []const u8, diags: []const ast.Diagnostic) !void {
    for (diags) |d| {
        try std.testing.expect(d.code.len > 0 and d.tip.len > 0);
        try std.testing.expect(d.byte_start <= d.byte_end and d.byte_end <= src.len);
        try std.testing.expect(d.line >= 1 and d.col >= 1);
    }
}

fn hashU32(h: *std.crypto.hash.Blake3, v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    h.update(&b);
}

fn digestParsedUnit(src: []const u8, unit: *const syntax.ParsedUnit) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    hashU32(&h, @intCast(unit.tokens.len));
    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);
    for (0..unit.tokens.len) |i| {
        h.update(&[_]u8{@intFromEnum(tags[i])});
        hashU32(&h, starts[i]);
        const lexeme = lexer.sliceOf(src, &unit.tokens, i);
        hashU32(&h, @intCast(lexeme.len));
        h.update(lexeme);
    }
    hashU32(&h, @intCast(unit.parse.decls.len));
    for (0..unit.parse.decls.len) |i| {
        const d = unit.parse.decls.get(i);
        h.update(&[_]u8{
            @intFromEnum(d.kind), @intFromBool(d.is_pub), @intFromBool(d.persist),
            @intFromBool(d.is_optimistic), @intFromEnum(d.policy),
        });
        for ([_]u32{ d.start_tok, d.body_start_tok, d.end_tok, d.capacity }) |v| hashU32(&h, v);
        const name = unit.pool.slice(d.name_id);
        hashU32(&h, @intCast(name.len));
        h.update(name);
        h.update(&d.sig_hash);
        h.update(&d.body_hash);
    }
    hashU32(&h, @intCast(unit.parse.nodes.items.len));
    for (unit.parse.nodes.items) |n| h.update(std.mem.asBytes(&n));
    h.update(&unit.parse.file_sig_hash);
    h.update(&unit.parse.file_body_hash);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

test "M121.1 full-grammar mega-parse & token/span invariants" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, MEGA_SRC);
    defer unit.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try assertTokenSpanInvariants(MEGA_SRC, &unit.tokens);

    const expected_kinds = [_]ast.DeclKind{
        .use_decl, .budget, .theme, .style, .enum_decl,
        .hull, .hull, .hull, .hull, .hull,
        .machine, .wire, .query, .stream, .route,
        .hitch, .spec, .action, .view, .test_block,
        .fuzz_block, .bench_block,
    };
    try std.testing.expectEqual(expected_kinds.len, unit.parse.decls.len);
    for (expected_kinds, 0..) |k, i| try std.testing.expectEqual(k, unit.parse.decls.items(.kind)[i]);

    const events = unit.parse.decls.get(5);
    try std.testing.expectEqualStrings("Events", unit.pool.slice(events.name_id));
    try std.testing.expectEqual(@as(u32, 1024), events.capacity);
    try std.testing.expectEqual(ast.OverflowPolicy.ring, events.policy);
    try std.testing.expect(events.persist);
    try std.testing.expectEqual(ast.OverflowPolicy.lru, unit.parse.decls.items(.policy)[6]);
    try std.testing.expectEqual(@as(u32, 64), unit.parse.decls.items(.capacity)[6]);
    try std.testing.expectEqual(ast.OverflowPolicy.drop_newest, unit.parse.decls.items(.policy)[7]);
    try std.testing.expectEqual(ast.OverflowPolicy.reject, unit.parse.decls.items(.policy)[8]);
    try std.testing.expectEqual(@as(u32, 8), unit.parse.decls.items(.capacity)[9]);
    try std.testing.expect(unit.parse.decls.items(.is_pub)[10]);
    try std.testing.expect(unit.parse.decls.items(.is_optimistic)[17]);

    var seen = std.EnumSet(ast.NodeKind).initEmpty();
    for (unit.parse.nodes.items) |n| seen.insert(n.kind);
    for ([_]ast.NodeKind{
        .root, .index_entry, .derived_entry, .capability_entry, .op_entry,
        .stmt_let, .stmt_for, .stmt_if, .stmt_emit, .stmt_return, .stmt_each,
        .stmt_assert, .stmt_dispatch,
    }) |nk| try std.testing.expect(seen.contains(nk));
}

test "M121.2 error recovery & multi-fault span precision" {
    const gpa = std.testing.allocator;
    const multi_fault =
        \\use bad.*
        \\hull BadPol[16, bogus] { x: [16]u8; }
        \\hull 999 { broken: i32 }
        \\budget
        \\hull BadCap[0 { v: u8 }
        \\action bad_p(a: i32)) { return }
        \\stray_top
        \\hull Recovered[32, lru] persist { ok: [32]u32 }
        \\action recovered_act(r: mut Recovered) effects pure { return }
    ;
    var unit = try syntax.parseUnit(gpa, multi_fault);
    defer unit.deinit(gpa);

    try assertTokenSpanInvariants(multi_fault, &unit.tokens);
    try assertDiagSpanInvariants(multi_fault, unit.parse.diagnostics.items);
    const expected_codes = [_][]const u8{
        "E_SYNTAX_SEMICOLON", "E_NO_BARREL_WILDCARD", "E_UNKNOWN_POLICY",
        "E_SYNTAX_NAME", "E_SYNTAX_BODY", "E_INVALID_CAPACITY",
        "E_SYNTAX_DELIM", "E_SYNTAX_DELIM", "E_SYNTAX_TOP_LEVEL",
    };
    try std.testing.expectEqual(expected_codes.len, unit.parse.diagnostics.items.len);
    for (expected_codes, 0..) |code, i| try std.testing.expectEqualStrings(code, unit.parse.diagnostics.items[i].code);

    const n = unit.parse.decls.len;
    try std.testing.expect(n >= 2);
    const rec_b = unit.parse.decls.get(n - 2);
    const rec_a = unit.parse.decls.get(n - 1);
    try std.testing.expectEqual(ast.DeclKind.hull, rec_b.kind);
    try std.testing.expectEqualStrings("Recovered", unit.pool.slice(rec_b.name_id));
    try std.testing.expectEqual(@as(u32, 32), rec_b.capacity);
    try std.testing.expectEqual(ast.OverflowPolicy.lru, rec_b.policy);
    try std.testing.expect(rec_b.persist);
    try std.testing.expectEqual(ast.DeclKind.action, rec_a.kind);
    try std.testing.expectEqualStrings("recovered_act", unit.pool.slice(rec_a.name_id));

    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "hull Trunc[10", .code = "E_SYNTAX_DELIM" },
        .{ .src = "hull Unclosed { x: i32", .code = "E_SYNTAX_UNCLOSED" },
        .{ .src = "pub ", .code = "E_SYNTAX_PUB" },
        .{ .src = "hull BadLex { s: \"unterm\n c: #12\n x: $ }", .code = "E_LEX_INVALID" },
    }) |bc| {
        var u = try syntax.parseUnit(gpa, bc.src);
        defer u.deinit(gpa);
        try assertTokenSpanInvariants(bc.src, &u.tokens);
        try assertDiagSpanInvariants(bc.src, u.parse.diagnostics.items);
        try std.testing.expect(u.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings(bc.code, u.parse.diagnostics.items[0].code);
    }

    const semi_src = "hull S { a: i32; b: u32; }\n";
    var su = try syntax.parseUnit(gpa, semi_src);
    defer su.deinit(gpa);
    const fixed = try syntax.applyFixes(gpa, semi_src, su.parse.diagnostics.items);
    defer gpa.free(fixed);
    var fu = try syntax.parseUnit(gpa, fixed);
    defer fu.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), fu.parse.diagnostics.items.len);
}

test "M121.3 CAS file_sig_hash vs file_body_hash separation" {
    const gpa = std.testing.allocator;
    const base =
        \\@budget(hull_bytes: 256, tables: 1)
        \\hull Store[64, ring] { val: [64]i32 }
        \\action bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += d }
        \\view Card(s: Store) { Text(label: "ok") }
    ;
    const cases = [_]struct { src: []const u8, sig_same: bool, body_same: bool }{
        .{ .src = "// note\n@budget(hull_bytes: 256, tables: 1)\nhull  Store[64, ring] { val: [64]i32 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { // inner\n s.val[0] += d }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = true, .body_same = true },
        .{ .src = "@budget(hull_bytes: 256, tables: 1)\nhull Store[64, ring] { val: [64]i32 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += 99 }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = true, .body_same = false },
        .{ .src = "@budget(hull_bytes: 256, tables: 1)\nhull Store[64, ring] { val: [64]i32 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += d }\nview Card(s: Store) { Text(label: \"changed\") }", .sig_same = true, .body_same = false },
        .{ .src = "@budget(hull_bytes: 256, tables: 1)\nhull Store[64, ring] { val: [64]i32 }\npub action bump(s: mut Store, d: i32) requires d > 1 effects pure { s.val[0] += d }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = false, .body_same = false },
        .{ .src = "@budget(hull_bytes: 256, tables: 1)\nhull Store[64, ring] { val: [64]u64 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += d }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = false, .body_same = false },
        .{ .src = "@budget(hull_bytes: 256, tables: 1)\nhull Store[128, lru] { val: [64]i32 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += d }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = false, .body_same = false },
        .{ .src = "@budget(hull_bytes: 512, tables: 1)\nhull Store[64, ring] { val: [64]i32 }\naction bump(s: mut Store, d: i32) requires d > 0 effects pure { s.val[0] += d }\nview Card(s: Store) { Text(label: \"ok\") }", .sig_same = false, .body_same = false },
    };

    var base_u = try syntax.parseUnit(gpa, base);
    defer base_u.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), base_u.parse.diagnostics.items.len);
    for (cases, 0..) |c, ci| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), u.parse.diagnostics.items.len);
        try std.testing.expectEqual(c.sig_same, std.mem.eql(u8, &base_u.parse.file_sig_hash, &u.parse.file_sig_hash));
        try std.testing.expectEqual(c.body_same, std.mem.eql(u8, &base_u.parse.file_body_hash, &u.parse.file_body_hash));
        if (ci == 1) {
            try std.testing.expectEqualSlices(u8, &base_u.parse.decls.items(.sig_hash)[1], &u.parse.decls.items(.sig_hash)[1]);
            try std.testing.expect(!std.mem.eql(u8, &base_u.parse.decls.items(.body_hash)[1], &u.parse.decls.items(.body_hash)[1]));
        }
    }
}

test "M121.4 100-variant adversarial fuzzing & 10x fresh-allocator BLAKE3 determinism" {
    const gpa = std.testing.allocator;
    const raw_samples = [_][]const u8{
        "\"", "\"unterminated", "\"esc\\", "\"esc\\\"", "\"esc\\\nnext",
        "//", "// eof comment", "#12", "#1234567", "@",
        "\x00", "\xff\xfe\xc0\x80", "slab \x00A { x: i32 }", "// \x00\xff\xc0", "\"\x00\xff\xc0\"",
        "hull A { s: \"\xc0\xaf\" }", "\xc0\xaf\xe0\x80\xaf", "pub \xff", "@budget(\x00)", "use \xff.*",
        ";", ";;;", "}}}}))))]]]]", "..->=>==!=<=>=+=-=^=&|", "pub pub pub",
        "slab slab slab", "@budget()@budget(", "use * * *", "hull A[0, ]", "hull A[99999999999999999999]",
        "hull A[10", "route ", "query ", "stream ", "action f(())) { }",
    };
    var prng = std.Random.DefaultPrng.init(0xB164_7574);
    const rng = prng.random();
    const kws = [_][]const u8{ "pub ", "slab ", "action ", "route ", "@budget(", "machine ", "use ", "{}", "()", "[]" };

    for (0..100) |v| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        if (v < 10) {
            const depth = 64 + v * 20;
            const open: u8 = switch (v % 3) { 0 => '{', 1 => '(', else => '[' };
            const close: u8 = switch (v % 3) { 0 => '}', 1 => ')', else => ']' };
            if (v % 2 == 0) try buf.appendSlice(gpa, "hull Deep ");
            try buf.appendNTimes(gpa, open, depth);
            if (v < 5) try buf.appendNTimes(gpa, close, depth);
        } else if (v < 45) {
            try buf.appendSlice(gpa, raw_samples[v - 10]);
        } else if (v < 50) {
            if (v == 45) try buf.appendSlice(gpa, "slab ");
            if (v == 46) try buf.append(gpa, '@');
            if (v == 47) try buf.append(gpa, '"');
            try buf.appendNTimes(gpa, if (v == 48) '9' else 'a', 4096);
            if (v == 45) try buf.appendSlice(gpa, " { x: i32 }");
            if (v == 49) for (0..256) |b| try buf.append(gpa, @intCast(b));
        } else if (v < 80) {
            try buf.appendSlice(gpa, MEGA_SRC[0 .. ((v - 50) * MEGA_SRC.len) / 30]);
        } else {
            for (0..24) |_| {
                try buf.appendSlice(gpa, kws[rng.uintLessThan(usize, kws.len)]);
                try buf.append(gpa, rng.int(u8));
            }
        }
        var unit = try syntax.parseUnit(gpa, buf.items);
        defer unit.deinit(gpa);
        try assertTokenSpanInvariants(buf.items, &unit.tokens);
        try assertDiagSpanInvariants(buf.items, unit.parse.diagnostics.items);
    }

    var baseline: [32]u8 = [_]u8{0} ** 32;
    for (0..10) |iter| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = iter_dbg.allocator();
            var unit = try syntax.parseUnit(a, MEGA_SRC);
            defer unit.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
            const digest = digestParsedUnit(MEGA_SRC, &unit);
            if (iter == 0) baseline = digest else try std.testing.expectEqualSlices(u8, &baseline, &digest);
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
    const digest_hex = std.fmt.bytesToHex(baseline, .lower);
    try std.testing.expectEqualStrings("b55ddf440461d1b6da59e635dc523e31d76b08c75f42fcd8e9f019d38618146c", &digest_hex);
}
