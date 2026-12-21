//! Unit tests for agent-first syntax hints & machine-applicable fixes (`hull-syntax`).
//! Pure Layer 1: imports ONLY `std` and `root.zig`.

const std = @import("std");
const syntax = @import("root.zig");
const ast = syntax.ast;

fn assertDiagInvariants(src: []const u8, diags: []const ast.Diagnostic) !void {
    for (diags) |d| {
        try std.testing.expect(d.code.len > 0);
        try std.testing.expect(d.message.len > 0);
        try std.testing.expect(d.tip.len > 0);
        try std.testing.expect(d.byte_start <= d.byte_end and d.byte_end <= src.len);
        try std.testing.expect(d.line >= 1 and d.col >= 1);
        if (d.fix) |f| {
            try std.testing.expect(f.start_byte <= f.end_byte and f.end_byte <= src.len);
        }
    }
}

test "top-level JS/TS/Rust slips emit Hull-specific hints and unambiguous auto-fixes" {
    const gpa = std.testing.allocator;
    const cases = [_]struct {
        src: []const u8,
        tip_needle: []const u8,
        fixed_expected: ?[]const u8 = null,
    }{
        .{
            .src = "import \"./styles\"\nview Card() { Text(value: \"Hi\") }\n",
            .tip_needle = "Hull uses 'use \"path\"' not 'import'",
            .fixed_expected = "use \"./styles\"\nview Card() { Text(value: \"Hi\") }\n",
        },
        .{
            .src = "export view Card() { Text(value: \"Hi\") }\n",
            .tip_needle = "Hull uses 'pub' not 'export'",
            .fixed_expected = "pub view Card() { Text(value: \"Hi\") }\n",
        },
        .{
            .src = "component Card() { Text(value: \"Hi\") }\n",
            .tip_needle = "Hull uses 'view' not 'component'",
            .fixed_expected = "view Card() { Text(value: \"Hi\") }\n",
        },
        .{
            .src = "struct Counter { value: i32 }\n",
            .tip_needle = "hull Name",
            .fixed_expected = "hull Counter { value: i32 }\n",
        },
        .{
            .src = "css Box { gap: 8px }\n",
            .tip_needle = "Hull uses 'style' not 'css'",
            .fixed_expected = "style Box { gap: 8px }\n",
        },
        .{
            .src = "hlul Counter { value: i32 }\n",
            .tip_needle = "Did you mean `hull`?",
            .fixed_expected = "hull Counter { value: i32 }\n",
        },
        .{ .src = "const x = 1\n", .tip_needle = "Hull uses 'let' not 'const'" },
        .{ .src = "function inc() { return }\n", .tip_needle = "not `function`" },
        .{ .src = "class Counter { value: i32 }\n", .tip_needle = "`hull Name" },
        .{ .src = "async action fetch() { return }\n", .tip_needle = "effects Host.op" },
    };

    for (cases) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        try std.testing.expect(u.parse.diagnostics.items.len > 0);
        try assertDiagInvariants(c.src, u.parse.diagnostics.items);
        try std.testing.expectEqualStrings("E_SYNTAX_TOP_LEVEL", u.parse.diagnostics.items[0].code);
        try std.testing.expect(std.mem.indexOf(u8, u.parse.diagnostics.items[0].tip, c.tip_needle) != null);

        if (c.fixed_expected) |exp| {
            try std.testing.expect(u.parse.diagnostics.items[0].fix != null);
            const fixed = try syntax.applyFixes(gpa, c.src, u.parse.diagnostics.items);
            defer gpa.free(fixed);
            try std.testing.expectEqualStrings(exp, fixed);

            var unit_fixed = try syntax.parseUnit(gpa, fixed);
            defer unit_fixed.deinit(gpa);
            try std.testing.expectEqual(@as(usize, 0), unit_fixed.parse.diagnostics.items.len);
        }
    }
}

test "body JS/TS slips (const, var, ===, !==, &&, ||, !, =>, function) emit hints + clean auto-fixes" {
    const gpa = std.testing.allocator;

    const fixable_src =
        \\hull Counter { value: i32, active: bool }
        \\action step(c: mut Counter) effects pure {
        \\  const n = 1
        \\  if c.value === n && !c.active || c.value !== 2 {
        \\    c.value += n
        \\  }
        \\}
    ;
    var u = try syntax.parseUnit(gpa, fixable_src);
    defer u.deinit(gpa);
    try assertDiagInvariants(fixable_src, u.parse.diagnostics.items);

    var saw_const = false;
    var saw_strict_eq = false;
    var saw_strict_neq = false;
    var saw_and = false;
    var saw_or = false;
    var saw_not = false;
    for (u.parse.diagnostics.items) |d| {
        if (std.mem.indexOf(u8, d.tip, "Hull uses 'let' not 'const'") != null) saw_const = true;
        if (std.mem.indexOf(u8, d.tip, "Hull uses '==' not '==='") != null) saw_strict_eq = true;
        if (std.mem.indexOf(u8, d.tip, "Hull uses '!=' not '!=='") != null) saw_strict_neq = true;
        if (std.mem.indexOf(u8, d.tip, "Hull uses 'and' not '&&'") != null) saw_and = true;
        if (std.mem.indexOf(u8, d.tip, "Hull uses 'or' not '||'") != null) saw_or = true;
        if (std.mem.indexOf(u8, d.tip, "Hull uses 'not' not '!'") != null) saw_not = true;
    }
    try std.testing.expect(saw_const and saw_strict_eq and saw_strict_neq and saw_and and saw_or and saw_not);

    // One-shot applyFixes repairs every single slip cleanly!
    const fixed = try syntax.applyFixes(gpa, fixable_src, u.parse.diagnostics.items);
    defer gpa.free(fixed);
    var u_fixed = try syntax.parseUnit(gpa, fixed);
    defer u_fixed.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), u_fixed.parse.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "let n = 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "c.value == n and not c.active or c.value != 2") != null);

    // Non-fixable slips: arrow fn outside match, nested function, single quotes, backticks, unclosed `]`
    const nonfix_cases = [_]struct { src: []const u8, code: []const u8, needle: []const u8 }{
        .{ .src = "view V() { Button(on_click: () => inc(), label: \"Go\") }", .code = "E_SYNTAX_ARROW_FN", .needle = "arrow functions" },
        .{ .src = "action a() { function helper() { return } }", .code = "E_SYNTAX_JS_KEYWORD", .needle = "action name" },
        .{ .src = "view V() { Text(value: 'hello') }", .code = "E_LEX_INVALID", .needle = "double quotes" },
        .{ .src = "view V() { Text(value: `hello`) }", .code = "E_LEX_INVALID", .needle = "backticks" },
        .{ .src = "action a(x: i32) { let y = arr[0 }", .code = "E_SYNTAX_DELIM", .needle = "matching `]`" },
    };
    for (nonfix_cases) |c| {
        var uc = try syntax.parseUnit(gpa, c.src);
        defer uc.deinit(gpa);
        try assertDiagInvariants(c.src, uc.parse.diagnostics.items);
        var matched = false;
        for (uc.parse.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, c.code) and std.mem.indexOf(u8, d.tip, c.needle) != null) matched = true;
        }
        try std.testing.expect(matched);
    }

    // Valid match arm with `)` before `=>` must NOT falsely trigger E_SYNTAX_ARROW_FN!
    const valid_match = "action ok(v: i32) effects pure { match v { some(row) => { let x = row }\n none => { return } } }";
    var um = try syntax.parseUnit(gpa, valid_match);
    defer um.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), um.parse.diagnostics.items.len);
}

test "CSS hyphenated style props and overflow policy typos emit hints + exact auto-fixes" {
    const gpa = std.testing.allocator;
    const bad_css =
        \\theme T { bg: #ffffff, fg: #09090b }
        \\style Card uses T {
        \\  background-color: T.bg
        \\  border-radius: 8px
        \\  font-size: 14px
        \\  flex-direction: Col
        \\  z-index: 10
        \\}
    ;
    var u = try syntax.parseUnit(gpa, bad_css);
    defer u.deinit(gpa);
    try assertDiagInvariants(bad_css, u.parse.diagnostics.items);
    try std.testing.expectEqual(@as(usize, 5), u.parse.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, u.parse.diagnostics.items[0].tip, "`bg:` not `background-color:`") != null);

    const fixed = try syntax.applyFixes(gpa, bad_css, u.parse.diagnostics.items);
    defer gpa.free(fixed);
    var unit_fixed = try syntax.parseUnit(gpa, fixed);
    defer unit_fixed.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit_fixed.parse.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "bg: T.bg") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "radius: 8px") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "text_size: 14px") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "dir: Col") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "z: 10") != null);

    // Overflow policy typo (`rign` -> `ring`)
    const bad_pol = "hull Logs[64, rign] { code: [64]u16 }\n";
    var up = try syntax.parseUnit(gpa, bad_pol);
    defer up.deinit(gpa);
    try assertDiagInvariants(bad_pol, up.parse.diagnostics.items);
    try std.testing.expectEqualStrings("E_UNKNOWN_POLICY", up.parse.diagnostics.items[0].code);
    try std.testing.expect(std.mem.indexOf(u8, up.parse.diagnostics.items[0].tip, "Did you mean `ring`?") != null);
    const fixed_pol = try syntax.applyFixes(gpa, bad_pol, up.parse.diagnostics.items);
    defer gpa.free(fixed_pol);
    try std.testing.expectEqualStrings("hull Logs[64, ring] { code: [64]u16 }\n", fixed_pol);
}

test "CSS-to-Slab hints map typography/surface/interaction properties for one-shot auto-fix" {
    const gpa = std.testing.allocator;
    const bad_css =
        \\style Polish {
        \\  font-variant-numeric: true
        \\  white-space: Nowrap
        \\  user-select: None
        \\  backdrop-filter: 12px
        \\  aspect-ratio: "16/9"
        \\  pointer-events: None
        \\  overscroll-behavior: Contain
        \\}
    ;
    var u = try syntax.parseUnit(gpa, bad_css);
    defer u.deinit(gpa);
    try assertDiagInvariants(bad_css, u.parse.diagnostics.items);
    try std.testing.expectEqual(@as(usize, 7), u.parse.diagnostics.items.len);
    for (u.parse.diagnostics.items) |d| {
        try std.testing.expectEqualStrings("E_SYNTAX_CSS_PROP", d.code);
        try std.testing.expect(d.fix != null);
    }

    const fixed = try syntax.applyFixes(gpa, bad_css, u.parse.diagnostics.items);
    defer gpa.free(fixed);
    var unit_fixed = try syntax.parseUnit(gpa, fixed);
    defer unit_fixed.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit_fixed.parse.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "tabular_nums: true") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "white_space: Nowrap") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "user_select: None") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "backdrop_blur: 12px") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "aspect: \"16/9\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "pointer_events: None") != null);
    try std.testing.expect(std.mem.indexOf(u8, fixed, "overscroll: Contain") != null);
}

test "top-level fn, modulo %, hex/bin/sci literals parse with zero diagnostics" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn helper(a: u32, b: u32) -> u32 {
        \\  let mask = 0xFF_00 | 0b1010_0101
        \\  let eps = 1.5e-4 + 1e3
        \\  return (a % b) & mask
        \\}
        \\fn priv_step(x: i32) -> i32 {
        \\  return x % 7
        \\}
    ;
    var u = try syntax.parseUnit(gpa, src);
    defer u.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), u.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 2), u.parse.decls.len);
    try std.testing.expect(u.parse.decls.items(.is_pub)[0]);
    try std.testing.expect(!u.parse.decls.items(.is_pub)[1]);

    var saw_percent = false;
    var saw_hex = false;
    var saw_bin = false;
    var saw_sci = false;
    for (u.tokens.items(.tag), 0..) |tag, ti| {
        const sl = syntax.lexer.sliceOf(src, &u.tokens, ti);
        if (tag == .percent) saw_percent = true;
        if (tag == .number and std.mem.eql(u8, sl, "0xFF_00")) saw_hex = true;
        if (tag == .number and std.mem.eql(u8, sl, "0b1010_0101")) saw_bin = true;
        if (tag == .number and std.mem.eql(u8, sl, "1.5e-4")) saw_sci = true;
    }
    try std.testing.expect(saw_percent and saw_hex and saw_bin and saw_sci);
}

test "5-byte SoA lexer tokenizes locked v0.1 + app-layer syntax cleanly" {
    const gpa = std.testing.allocator;
    const lexer = syntax.lexer;
    const src =
        \\// locked v0.1 + app-layer syntax
        \\budget { cold_bytes: 4KB }
        \\hull Alerts[1024, ring] persist {
        \\  code: [1024]u16
        \\  selected: ?Handle(Alerts)
        \\}
        \\route "/alerts/:id" { params { id: u32 } preload: AlertFeed }
        \\wire Api { get list "/api/alerts" -> Alerts }
        \\query AlertFeed from Api.list { key_by: id }
        \\stream LiveAlerts from Api.ws { decode: AlertPacket }
        \\action clear(a: mut Alerts) optimistic effects Api.list { for i in 0..8 { a.code[i] = 0 } }
    ;
    var tokens = try lexer.lex(gpa, src);
    defer tokens.deinit(gpa);

    const tags = tokens.items(.tag);
    try std.testing.expectEqual(lexer.Tag.comment, tags[0]);
    try std.testing.expectEqual(lexer.Tag.kw_budget, tags[1]);
    try std.testing.expectEqualStrings("4KB", lexer.sliceOf(src, &tokens, 5));
    try std.testing.expectEqual(lexer.Tag.kw_hull, tags[7]);
    try std.testing.expectEqual(lexer.Tag.kw_persist, tags[14]);

    var saw_route = false;
    var saw_wire = false;
    var saw_get_ident = false;
    var saw_optimistic = false;
    var saw_for = false;
    for (tags, 0..) |t, ti| {
        if (t == .kw_route) saw_route = true;
        if (t == .kw_wire) saw_wire = true;
        if (t == .ident and std.mem.eql(u8, lexer.sliceOf(src, &tokens, ti), "get")) saw_get_ident = true;
        if (t == .kw_optimistic) saw_optimistic = true;
        if (t == .kw_for) saw_for = true;
    }
    try std.testing.expect(saw_route and saw_wire and saw_get_ident and saw_optimistic and saw_for);

    const lc = lexer.lineCol(src, tokens.items(.start)[7]);
    try std.testing.expectEqual(@as(u32, 3), lc.line);
    try std.testing.expectEqual(@as(u32, 1), lc.col);
}
