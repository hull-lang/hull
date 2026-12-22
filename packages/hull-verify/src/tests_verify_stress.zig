//! M115 Adversarial 15-Pass Verification Stress Suite (`hull-verify`).
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and `root.zig` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const Caps = packed struct(u8) {
    pure: bool = false, dom: bool = false, gpu: bool = false,
    net: bool = false, persist: bool = false, hitch: bool = false, _pad: u2 = 0,
    fn bits(self: Caps) u8 { return @as(u8, @bitCast(self)) & 0x3F; }
    fn escalatedOver(self: Caps, allowed: Caps) u8 { return self.bits() & ~allowed.bits(); }
};
const SEAL_PURE: Caps = .{ .pure = true };
const SEAL_UI: Caps = .{ .pure = true, .dom = true };
const SEAL_CHARTS: Caps = .{ .pure = true, .dom = true, .gpu = true };
const SEAL_APP: Caps = @bitCast(@as(u8, 0x3F));
const MachineMode = enum { scc, deadlock, island, dup, livelock };

fn inferCaps(src: []const u8, unit: *const syntax.ParsedUnit) Caps {
    var caps: Caps = .{};
    const tags, const decls = .{ unit.tokens.items(.tag), &unit.parse.decls };
    const kinds = decls.items(.kind);
    if (kinds.len == 0) caps.pure = true;
    for (kinds, 0..) |kind, di| {
        const st: usize, const bt: usize = .{ decls.items(.start_tok)[di], decls.items(.body_start_tok)[di] };
        const et: usize = @min(@as(usize, decls.items(.end_tok)[di]), tags.len);
        switch (kind) {
            .wire, .query, .stream => caps.net = true,
            .hitch => caps.hitch = true,
            .hull => { caps.pure = true; if (decls.items(.persist)[di]) caps.persist = true; },
            .action => {
                caps.pure = true;
                if (decls.items(.is_optimistic)[di]) caps.net = true;
                const lim = @min(bt, et);
                for (st..lim) |i| if (tags[i] == .kw_effects) {
                    var j = i + 1;
                    while (j < lim and tags[j] == .comment) : (j += 1) {}
                    if (j < lim and tags[j] != .kw_pure) {
                        if (j + 2 < lim and tags[j + 1] == .dot) caps.net = true else caps.hitch = true;
                    }
                    break;
                };
            },
            .view => {
                caps.pure = true;
                var saw = false;
                for (bt..et) |i| if (tags[i] == .annotation) {
                    const a = syntax.lexer.sliceOf(src, &unit.tokens, i);
                    if (std.mem.eql(u8, a, "@dom")) { caps.dom = true; saw = true; }
                    else if (std.mem.eql(u8, a, "@canvas")) { caps.gpu = true; saw = true; }
                };
                if (!saw) caps.dom = true;
            },
            .route => { caps.pure = true; caps.dom = true; },
            else => caps.pure = true,
        }
    }
    return caps;
}

fn digestReport(report: *const root.VerifyReport) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    var buf: [24]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], report.total_hull_bytes, .little);
    std.mem.writeInt(u64, buf[8..16], report.diagnostics.items.len, .little);
    std.mem.writeInt(u64, buf[16..24], report.slabs.items.len, .little);
    h.update(&buf);
    for (report.diagnostics.items) |d| {
        var meta: [16]u8 = undefined;
        std.mem.writeInt(u32, meta[0..4], d.line, .little);
        std.mem.writeInt(u32, meta[4..8], d.col, .little);
        std.mem.writeInt(u32, meta[8..12], d.byte_start, .little);
        std.mem.writeInt(u32, meta[12..16], d.byte_end, .little);
        h.update(&meta);
        for ([_][]const u8{ d.code, d.message, d.counterexample, d.tip }) |s| { h.update(s); h.update(&.{0}); }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

const MEGA_VALID_SRC =
    \\@budget(hull_kb: 16, tables: 2, gpu_canvases: 1, view_nodes: 32, machines: 1)
    \\budget { hull_bytes: 16KB, max_dom_nodes: 32 }
    \\enum Tone { Ok, Warn }
    \\enum IoErr { Timeout }
    \\theme Deck {
    \\  bg: #ffffff, fg: #09090b, surface: #f4f4f5, fg_muted: #27272a,
    \\  primary: #1e3a8a, primary_fg: #ffffff, ring: #18181b, gap_sm: 8px, text_base: 14px,
    \\  dark { bg: #09090b, fg: #fafafa, surface: #18181b, fg_muted: #e4e4e7, primary: #93c5fd, primary_fg: #09090b }
    \\}
    \\spec Platform { capability modern when chrome >= 113 or safari >= 18 or firefox >= 120 }
    \\hitch Telemetry {
    \\  op flush(frame: consume VideoFrame) -> Result(unit, IoErr)
    \\    requires response_header("Cross-Origin-Opener-Policy", "same-origin")
    \\    requires response_header("Cross-Origin-Embedder-Policy", "require-corp")
    \\    ensures released(frame)
    \\}
    \\machine SailState {
    \\  initial: Docked, @never(Docked, REEF -> Reefed)
    \\  state Docked { on LAUNCH -> Underway }
    \\  state Underway { on ARRIVE -> Docked, on REEF -> Reefed }
    \\  state Reefed { on SHAKE_OUT -> Underway, on LOG -> Logged }
    \\  @terminal state Logged {}
    \\}
    \\hull Nav[16, ring] persist {
    \\  status: SailState, speed: [16]f32 @unit(Knots), dist: [16]f32 @unit(Meters),
    \\  notes: Untrusted(Arena(256)), a: u32, b: u32
    \\  invariant a + b == 100
    \\}
    \\hull Cursors[16, ring] @crdt(lww) { x: [16]f32, y: [16]f32 }
    \\wire Api { get feed "/api/feed" -> Nav @idempotent, post save "/api/save" -> unit @offline_queue(cap: 16) }
    \\query FeedQ from Api.feed -> Nav @strict { key_by: id }
    \\style ChipStyle(tone: Tone) uses Deck {
    \\  cursor: Pointer, h: 32px, transition: [transform, opacity] 150ms,
    \\  focus_visible { outline: None, ring: 2px Deck.ring }
    \\  match tone { Tone.Ok => { bg: Deck.primary }, Tone.Warn => { bg: Deck.surface } }
    \\}
    \\action handle_err(n: mut Nav) effects pure { n.a = 50 }
    \\action step_nav(n: mut Nav, boost: f32 @unit(Knots), leg: f32 @unit(Meters)) requires n.a <= 100 effects pure {
    \\  n.speed[0] += boost * 0.5
    \\  n.dist[0] = n.dist[0] + leg * 2.0
    \\}
    \\action flush_cam(n: mut Nav, skip: u8) effects Telemetry.flush @debounce(100ms) @latest on_err: handle_err {
    \\  let frame = VideoFrame(0)
    \\  if skip == 1 { frame.close()
    \\    return }
    \\  emit Telemetry.flush(frame)
    \\  frame.close()
    \\}
    \\view DeckView(nav: Nav) uses Deck {
    \\  @boundary(on_err: ErrView, pending: LoadView)
    \\  @dom Stack(dir: Col, role: Main) {
    \\    Heading(level: 1, label: "Deck")
    \\    Heading(level: 2, label: "Telemetry")
    \\    Text(html: escape(nav.notes[0..16]), label: "Notes")
    \\    Button(action: step_nav, label: "Step", style: ChipStyle(Tone.Ok))
    \\    Button(action: flush_cam, label: "Flush")
    \\    each r in nav @window(slots: 8, row_height: 32px) { Text(label: "Row", value: nav.speed[r.slot]) }
    \\    @canvas Canvas(label: "Track", role: Img, bg: Deck.surface) { Path(data: nav.speed, stroke: Deck.primary) }
    \\  }
    \\}
    \\route "/deck" { preload: FeedQ, view: DeckView }
;

test "M115 stress 1: all-15-passes simultaneous valid mega-program (AA + AAA + exact caps)" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, MEGA_VALID_SRC);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    const headers = [_]root.spec_check.HeaderPair{
        .{ .name = "Cross-Origin-Opener-Policy", .value = "same-origin" },
        .{ .name = "Cross-Origin-Embedder-Policy", .value = "require-corp" },
    };
    for ([_]root.a11y_check.ContrastLevel{ .aa, .aaa }) |lvl| {
        var rep = try root.verifyWithOptions(gpa, MEGA_VALID_SRC, &unit, .{
            .spec = .{ .response_headers = &headers }, .a11y = .{ .contrast = lvl },
            .gpu_only_motion = true, .strict_boundaries = true,
        });
        defer rep.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
        try std.testing.expectEqual(@as(usize, 2), rep.slabs.items.len);
        try std.testing.expect(rep.total_hull_bytes > 0 and rep.total_hull_bytes <= 16 * 1024);
    }
    const caps = inferCaps(MEGA_VALID_SRC, &unit);
    try std.testing.expect(caps.pure and caps.dom and caps.gpu and caps.net and caps.persist and caps.hitch);
    try std.testing.expectEqual(@as(u8, 0), caps.escalatedOver(SEAL_APP));
    try std.testing.expect(caps.escalatedOver(SEAL_CHARTS) != 0);
}

const MULTI_FAULT_SRC =
    \\@budget(hull_bytes: 32, tables: 1)
    \\budget { hull_bytes: 16B }
    \\theme BadT { bg: #ffffff, fg: #a1a1aa }
    \\spec Narrow { capability c when chrome >= 200 }
    \\hitch Host { op ping(f: consume Frame) -> Result(unit, Err) }
    \\machine Broken {
    \\  initial: A, @never(A, TRIP -> Dead)
    \\  state A { on TRIP -> Dead, on BAD -> Ghost }
    \\  state Dead {}
    \\  state Orphan { on BACK -> A }
    \\}
    \\hull BadRing[10, ring] { speed: [10]f32 @unit(Knots), dist: [10]f32 @unit(Meters), raw_txt: Untrusted(Arena(64)) }
    \\hull BadCrdt[8, ring] @crdt(lww) { x: u32, y: u32, invariant x + y == 10 }
    \\style BadStyle { transition: width 120ms }
    \\action bad_act(b: mut BadRing) effects pure {
    \\  let fr = VideoFrame(0)
    \\  let mix = b.speed[0] + b.dist[0]
    \\  emit Host.ping(fr)
    \\}
    \\view BadView(b: BadRing) {
    \\  @boundary(on_err: ErrV)
    \\  @dom Stack(dir: Col, role: Main) {
    \\    Text(html: b.raw_txt[0..8], label: "A", label: "B")
    \\    Button(action: bad_act)
    \\  }
    \\}
    \\route "/bad" { view: MissingView }
;

test "M115 stress 2: simultaneous multi-pass fault injection fires all 15 passes without masking" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, MULTI_FAULT_SRC);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, MULTI_FAULT_SRC, &unit);
    defer rep.deinit(gpa);
    const expected = [_][]const u8{
        "E_RING_NOT_POW2", "E_BUDGET_EXCEEDED", "E_TAINT_UNESCAPED", "E_PROP_DUPLICATE",
        "E_PURE_EMIT", "E_MISSING_ON_ERR", "E_PLATFORM_UNSUPPORTED", "E_RESOURCE_LEAK",
        "E_A11Y_MISSING", "E_ROUTE_UNKNOWN_TARGET", "E_MOTION_LAYOUT_THRASH", "E_A11Y_CONTRAST",
        "E_MACHINE_UNKNOWN_STATE", "E_MACHINE_UNREACHABLE", "E_MACHINE_DEADLOCK",
        "E_MACHINE_SAFETY_VIOLATION", "E_BOUNDARY_INCOMPLETE", "E_UNIT_MISMATCH",
        "E_SYNC_CRDT_INVARIANT", "E_BUDGET_HULL_EXCEEDED", "E_BUDGET_TABLES_EXCEEDED",
    };
    for (expected) |code| try std.testing.expect(rep.hasCode(code));
}

fn buildMachine16(gpa: std.mem.Allocator, mode: MachineMode) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, "machine M16 {\n  initial: S0\n");
    const ring_n: usize = if (mode == .island or mode == .livelock) 15 else 16;
    for (0..16) |i| {
        if (mode == .deadlock and i == 14) {
            try buf.appendSlice(gpa, "  state S14 {}\n");
        } else if (mode == .island and i == 15) {
            try buf.appendSlice(gpa, "  state S15 { on SELF -> S15 }\n");
        } else if (mode == .dup and i == 7) {
            try buf.appendSlice(gpa, "  state S7 { on NEXT -> S8, on NEXT -> S9 }\n");
        } else if (mode == .livelock and i == 14) {
            try buf.appendSlice(gpa, "  state S14 { on NEXT -> S0, on TRAP -> S15 }\n");
        } else if (mode == .livelock and i == 15) {
            try buf.appendSlice(gpa, "  state S15 { on SPIN -> S15 }\n");
        } else {
            const nxt, const chord = .{ (i + 1) % ring_n, (i + 4) % ring_n };
            if (i == 0) try buf.print(gpa, "  state S0 {{ on HOLD -> S0, on NEXT -> S{d}, on SKIP -> S{d} }}\n", .{ nxt, chord })
            else try buf.print(gpa, "  state S{d} {{ on NEXT -> S{d}, on SKIP -> S{d} }}\n", .{ i, nxt, chord });
        }
    }
    try buf.appendSlice(gpa, "}\n");
    return buf.toOwnedSlice(gpa);
}

test "M115 stress 3: machine graph adversary (16-state SCC, deadlock, island, dup, livelock)" {
    const gpa = std.testing.allocator;
    const ok_src = try buildMachine16(gpa, .scc);
    defer gpa.free(ok_src);
    var u_ok = try syntax.parseUnit(gpa, ok_src);
    defer u_ok.deinit(gpa);
    var r_ok = try root.verify(gpa, ok_src, &u_ok);
    defer r_ok.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_ok.diagnostics.items.len);

    for ([_]struct { mode: MachineMode, code: []const u8 }{
        .{ .mode = .deadlock, .code = "E_MACHINE_DEADLOCK" },
        .{ .mode = .island, .code = "E_MACHINE_UNREACHABLE" },
        .{ .mode = .dup, .code = "E_MACHINE_DUP_TRANSITION" },
        .{ .mode = .livelock, .code = "E_MACHINE_LIVELOCK" },
    }) |c| {
        const src = try buildMachine16(gpa, c.mode);
        defer gpa.free(src);
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        if (c.mode == .island) try std.testing.expect(!r.hasCode("E_MACHINE_DEADLOCK"));
        if (c.mode == .livelock) try std.testing.expect(!r.hasCode("E_MACHINE_DEADLOCK") and !r.hasCode("E_MACHINE_UNREACHABLE"));
    }
}

test "M115 stress 4: capability seal matrix (pure/ui/charts/app) & hitch boundary isolation" {
    const gpa = std.testing.allocator;
    const seals = [_]Caps{ SEAL_PURE, SEAL_UI, SEAL_CHARTS, SEAL_APP };
    for ([_]struct { src: []const u8, allow: [4]bool }{
        .{ .src = "hull M[4] { x: [4]f32 }\naction inc(m: mut M) effects pure { m.x[0] += 1.0 }", .allow = .{ true, true, true, true } },
        .{ .src = "hull M[4] { x: u32 }\nview V(m: M) { @dom Stack(role: Main) { Text(label: \"X\", value: m.x) } }\nroute \"/\" { view: V }", .allow = .{ false, true, true, true } },
        .{ .src = "hull M[4, ring] { x: [4]f32 }\nview V(m: M) { @dom Stack(role: Main) { @canvas Canvas(label: \"C\", role: Img) { Path(data: m.x) } } }", .allow = .{ false, false, true, true } },
        .{ .src = "hull M[4] { x: u32 }\nwire Api { get g \"/g\" -> M }\nquery Q from Api.g -> M { key_by: id }", .allow = .{ false, false, false, true } },
        .{ .src = "hull Store[4] persist { x: [4]u32 }", .allow = .{ false, false, false, true } },
        .{ .src = "hitch Native { op tick(n: u32) -> unit }\nhull M[4] { x: u32 }\naction go(m: mut M) effects Native { emit Native.tick(m.x) }", .allow = .{ false, false, false, true } },
    }) |row| {
        var u = try syntax.parseUnit(gpa, row.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, row.src, &u);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
        const caps = inferCaps(row.src, &u);
        for (seals, 0..) |seal, si| try std.testing.expectEqual(row.allow[si], caps.escalatedOver(seal) == 0);
    }
    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "hitch H { op send(x: u32) -> unit }\nhull S { x: u32 }\naction a(s: mut S) effects pure { emit H.send(s.x) }", .code = "E_PURE_EMIT" },
        .{ .src = "hitch H { op save(x: u32) -> Result(unit, Err) }\nhull S { x: u32 }\naction a(s: mut S) effects H.save { emit H.save(s.x) }", .code = "E_MISSING_ON_ERR" },
        .{ .src = "hitch H { op drop(f: consume Frame) -> unit }", .code = "E_RESOURCE_LEAK" },
        .{ .src = "hitch H { op sab(n: Bytes) -> Buf requires response_header(\"Cross-Origin-Opener-Policy\", \"same-origin\") }", .code = "E_HEADER_PRECONDITION" },
        .{ .src = "action bad_use(f: consume VideoFrame) effects pure { f.close()\n let t = importExternalTexture(f) }", .code = "E_USE_AFTER_CLOSE" },
    }) |hf| {
        var u = try syntax.parseUnit(gpa, hf.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, hf.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(hf.code));
    }
}

test "M115 stress 5: 50-variant deterministic mutation sweep + 10x BLAKE3 digest determinism" {
    const gpa = std.testing.allocator;
    const caps_arr = [_]u32{ 0, 1, 2, 3, 4, 7, 8, 15, 16, 1000 };
    const grays = [_][]const u8{ "#717171", "#727272", "#737373", "#747474", "#757575", "#767676", "#777777", "#787878", "#797979", "#7a7a7a" };
    const budgets = [_][]const u8{ "@budget", "@budget(hull_kb: 1", "@budget()", "@budget(bogus: 1)", "@budget(hull_kb: -1)", "@budget(tables: \"x\")", "@budget(hull_bytes: 99999999999999999999999)", "@budget(tables)", "@budget(tables:)", "@budget(hull_bytes: 64)" };
    const units = [_][2][]const u8{ .{ "Knots", "Knots" }, .{ "Meters", "Meters" }, .{ "Knots", "Rad" }, .{ "Meters", "Ms" }, .{ "Deg", "Rad" }, .{ "Px", "Ms" }, .{ "Bytes", "Frames" }, .{ "Seconds", "Ms" }, .{ "Percent", "Ratio" }, .{ "Bogus", "Knots" } };

    for (0..50) |v| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        if (v < 10) try buf.print(gpa, "@budget(hull_bytes: 128)\nhull R[{d}, ring] {{ a: [{d}]u32 }}\n", .{ caps_arr[v], caps_arr[v] })
        else if (v < 20) try buf.print(gpa, "theme Edge {{ bg: #ffffff, fg: {s} }}\n", .{grays[v - 10]})
        else if (v < 30) try buf.print(gpa, "{s}\nhull B[8, ring] {{ a: [8]u64 }}\n", .{budgets[v - 20]})
        else if (v < 40) try buf.print(gpa, "hull U[4] {{ a: [4]f32 @unit({s}), b: [4]f32 @unit({s}) }}\naction f(u: mut U) effects pure {{ let x = u.a[0] + u.b[0] }}\n", .{ units[v - 30][0], units[v - 30][1] })
        else try buf.appendSlice(gpa, MEGA_VALID_SRC[0..@min(((v - 39) * MEGA_VALID_SRC.len) / 11, MEGA_VALID_SRC.len)]);

        var baseline: [32]u8 = undefined;
        for (0..10) |rep_i| {
            var u = try syntax.parseUnit(gpa, buf.items);
            defer u.deinit(gpa);
            var r = try root.verify(gpa, buf.items, &u);
            defer r.deinit(gpa);
            const dig = digestReport(&r);
            if (rep_i == 0) {
                baseline = dig;
                if (v == 15) try std.testing.expect(!r.hasCode("E_A11Y_CONTRAST")); // #767676 ~4.54:1 PASS
                if (v == 16) try std.testing.expect(r.hasCode("E_A11Y_CONTRAST"));  // #777777 ~4.48:1 FAIL
            } else try std.testing.expectEqualSlices(u8, &baseline, &dig);
        }
    }
    var mf_base: [32]u8 = undefined;
    for (0..10) |rep_i| {
        var u = try syntax.parseUnit(gpa, MULTI_FAULT_SRC);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, MULTI_FAULT_SRC, &u);
        defer r.deinit(gpa);
        const dig = digestReport(&r);
        if (rep_i == 0) mf_base = dig else try std.testing.expectEqualSlices(u8, &mf_base, &dig);
    }
}
