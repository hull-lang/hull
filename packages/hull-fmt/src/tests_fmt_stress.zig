//! M119 Adversarial Formatter Stress Suite (`hull-fmt`).
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and `root.zig` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const fmt = @import("root.zig");
const lexer = syntax.lexer;

fn blake3Digest(bytes: []const u8) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    h.update(bytes);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn expectParseClean(gpa: std.mem.Allocator, src: []const u8) !syntax.ParsedUnit {
    var unit = try syntax.parseUnit(gpa, src);
    errdefer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return unit;
}

fn expectSemanticAstEqual(gpa: std.mem.Allocator, raw: []const u8, formatted: []const u8) !void {
    var raw_u = try expectParseClean(gpa, raw);
    defer raw_u.deinit(gpa);
    var fmt_u = try expectParseClean(gpa, formatted);
    defer fmt_u.deinit(gpa);

    try std.testing.expectEqualSlices(u8, &raw_u.parse.file_sig_hash, &fmt_u.parse.file_sig_hash);
    try std.testing.expectEqualSlices(u8, &raw_u.parse.file_body_hash, &fmt_u.parse.file_body_hash);
    try std.testing.expectEqual(raw_u.parse.decls.len, fmt_u.parse.decls.len);

    for (0..raw_u.parse.decls.len) |i| {
        const rd, const fd = .{ raw_u.parse.decls.get(i), fmt_u.parse.decls.get(i) };
        try std.testing.expectEqual(rd.kind, fd.kind);
        try std.testing.expectEqual(rd.is_pub, fd.is_pub);
        try std.testing.expectEqual(rd.persist, fd.persist);
        try std.testing.expectEqual(rd.is_optimistic, fd.is_optimistic);
        try std.testing.expectEqual(rd.capacity, fd.capacity);
        try std.testing.expectEqual(rd.policy, fd.policy);
        try std.testing.expectEqualStrings(raw_u.pool.slice(rd.name_id), fmt_u.pool.slice(fd.name_id));
        try std.testing.expectEqualSlices(u8, &rd.sig_hash, &fd.sig_hash);
        try std.testing.expectEqualSlices(u8, &rd.body_hash, &fd.body_hash);
    }

    try std.testing.expectEqual(raw_u.parse.nodes.items.len, fmt_u.parse.nodes.items.len);
    for (raw_u.parse.nodes.items, fmt_u.parse.nodes.items) |rn, fn_node| {
        try std.testing.expectEqual(rn.kind, fn_node.kind);
        try std.testing.expectEqual(rn.flags, fn_node.flags);
        try std.testing.expectEqual(rn.extra, fn_node.extra);
    }

    const rtags, const ftags = .{ raw_u.tokens.items(.tag), fmt_u.tokens.items(.tag) };
    var ri: usize, var fi: usize = .{ 0, 0 };
    while (true) {
        while (ri < rtags.len and rtags[ri] == .comment) : (ri += 1) {}
        while (fi < ftags.len and ftags[fi] == .comment) : (fi += 1) {}
        const rt: lexer.Tag = if (ri < rtags.len) rtags[ri] else .eof;
        const ft: lexer.Tag = if (fi < ftags.len) ftags[fi] else .eof;
        try std.testing.expectEqual(rt, ft);
        if (rt == .eof) break;
        try std.testing.expectEqualStrings(lexer.sliceOf(raw, &raw_u.tokens, ri), lexer.sliceOf(formatted, &fmt_u.tokens, fi));
        ri += 1;
        fi += 1;
    }
}

const MEGA_MINIFIED =
    "@budget(hull_bytes:16384,tables:3,machines:1,view_nodes:32) " ++
    "budget{cold_bytes:8KB,hull_bytes:16KB} " ++
    "enum Tone{Ok,Warn} " ++
    "theme Deck{bg:#ffffff,fg:#09090b,primary:#1e3a8a,accent:#ff00aa88,dark{bg:#09090b,fg:#fafafa,primary:#93c5fd}} " ++
    "style Badge(tone:Tone)uses Deck{cursor:Pointer,h:32px,transition:[transform,opacity]150ms,focus_visible{outline:None,ring:2px Deck.primary}match tone{Tone.Ok=>{bg:Deck.primary},Tone.Warn=>{bg:Deck.fg}}} " ++
    "spec Platform{capability webgpu when chrome>=113 or firefox>=120} " ++
    "hitch Storage{op flush(frame:consume VideoFrame)->Result(unit,IoErr)requires response_header(\"Cross-Origin-Opener-Policy\",\"same-origin\")ensures released(frame)} " ++
    "pub machine DialogState{initial:Closed state Closed{on OPEN->Open do on_open}state Open{entry:focus_first exit:restore_focus on CLOSE->Closed}@terminal state Done{}} " ++
    "hull Tasks[256,ring]persist{count:u32,done:[256]u8,selected:?Handle(Tasks)} " ++
    "hull Cursors[16,ring]@crdt(lww){x:[16]f32,y:[16]f32} " ++
    "wire Api{get list \"/api/tasks\"->[256]u8 @idempotent ws feed \"/ws/tasks\"->u32} " ++
    "query AllTasks from Api.list->Tasks{key_by:id} " ++
    "stream LiveTasks from Api.feed->Tasks{decode:TaskMsg @batch(1r)@reconnect} " ++
    "route \"/tasks/:id\"{params{id:u32}search{tab:u8}preload:AllTasks view:TaskView budget{chunk_bytes:8KB}} " ++
    "view TaskView(t:Tasks){@dom Stack(align:Center,dir:Col,gap:8px){when t.count>0{Text(label:\"Tasks\",value:\"Ready\")}}} " ++
    "action reset(tasks:mut Tasks,n:u16)optimistic requires n<=256 and tasks.count>0 effects Api.list{for i in 0..n{tasks.done[i]=0}tasks.count-=1}";

const MEGA_PROGRAM =
    \\@budget(hull_bytes: 16384, tables: 3, machines: 1, view_nodes: 32)
    \\budget { cold_bytes: 8KB, hull_bytes: 16KB }
    \\enum Tone { Ok, Warn }
    \\theme Deck {
    \\  bg: #ffffff, fg: #09090b, primary: #1e3a8a, accent: #ff00aa88
    \\  dark { bg: #09090b, fg: #fafafa, primary: #93c5fd }
    \\}
    \\style Badge(tone: Tone) uses Deck {
    \\  cursor: Pointer, h: 32px, transition: [transform, opacity] 150ms
    \\  focus_visible { outline: None, ring: 2px Deck.primary }
    \\  match tone { Tone.Ok => { bg: Deck.primary }, Tone.Warn => { bg: Deck.fg } }
    \\}
    \\spec Platform {
    \\  capability webgpu
    \\    when chrome >= 113 or firefox >= 120
    \\}
    \\hitch Storage {
    \\  op flush(frame: consume VideoFrame) -> Result(unit, IoErr)
    \\    requires response_header("Cross-Origin-Opener-Policy", "same-origin")
    \\    ensures released(frame)
    \\}
    \\pub machine DialogState {
    \\  initial: Closed
    \\  state Closed { on OPEN -> Open do on_open }
    \\  state Open { entry: focus_first, exit: restore_focus, on CLOSE -> Closed }
    \\  @terminal state Done {}
    \\}
    \\hull Tasks[256, ring] persist { count: u32, done: [256]u8, selected: ?Handle(Tasks) }
    \\hull Cursors[16, ring] @crdt(lww) { x: [16]f32, y: [16]f32 }
    \\wire Api {
    \\  get list "/api/tasks" -> [256]u8 @idempotent
    \\  ws feed "/ws/tasks" -> u32
    \\}
    \\query AllTasks from Api.list -> Tasks { key_by: id }
    \\stream LiveTasks from Api.feed -> Tasks { decode: TaskMsg, @batch(1r), @reconnect }
    \\route "/tasks/:id" {
    \\  params { id: u32 }
    \\  search { tab: u8 }
    \\  preload: AllTasks
    \\  view: TaskView
    \\  budget { chunk_bytes: 8KB }
    \\}
    \\view TaskView(t: Tasks) {
    \\  @dom Stack(align: Center, dir: Col, gap: 8px) {
    \\    when t.count > 0 { Text(label: "Tasks", value: "Ready") }
    \\  }
    \\}
    \\action reset(tasks: mut Tasks, n: u16)
    \\  optimistic
    \\  requires n <= 256
    \\    and tasks.count > 0
    \\  effects Api.list
    \\{
    \\  for i in 0..n { tasks.done[i] = 0 }
    \\  tasks.count -= 1
    \\}
;

test "M119 stress 1: strict idempotency across minified, tab-heavy, CRLF, and over-indented programs" {
    const gpa = std.testing.allocator;
    const tab_heavy =
        "\t\t@budget(\thull_bytes:\t512,\ttables:\t2\t)\n\n\n\n" ++
        "\ttheme\tDeck\t{\n\t\t\tbg:\t#ffffff\n\t\t\tfg:\t#09090b\n\t}\n\n\n" ++
        "\t\thull\tTasks[\n\t\t\t64,\n\t\t\tring\n\t\t]\tpersist\t{\n\t\t\tdone:\t[64]u8\n\t\t}\n" ++
        "\taction\tswap(t:\tmut\tTasks,\ta:\tu16)\trequires\ta\t<\t64\teffects\tpure\t{\n\t\t\tt.done[a]\t-=\t1\n\t}\n";
    const crlf_src =
        "// CRLF header comment   \r\n" ++
        "@budget(hull_bytes: 4096)\r\n\r\n\r\n" ++
        "theme Night {  // trailing crlf comment  \r\n  bg: #09090b\r\n  fg: #fafafa\r\n}\r\n" ++
        "machine M {\r\n  initial: Idle\r\n  state Idle { on GO -> Done }\r\n  @terminal state Done {}\r\n}\r\n";
    const over_indented =
        "\n\n                spec Caps {\n\n\n\n                        capability webgpu\n" ++
        "                                when chrome >= 113\n                }\n\n\n" ++
        "                route \"/app\" {\n                        view: AppView\n" ++
        "                        budget {\n                                chunk_bytes: 4KB\n" ++
        "                        }\n                }\n" ++
        "                view AppView(s: Tasks) {\n                        @dom Stack(\n" ++
        "                                align: Center,\n                                dir: Col\n" ++
        "                        ) {\n                                when s.count > 0 {\n" ++
        "                                        Text(label: \"Count\", value: \"1\")\n" ++
        "                                }\n                        }\n                }\n\n\n";

    for ([_][]const u8{ MEGA_MINIFIED, MEGA_PROGRAM, tab_heavy, crlf_src, over_indented }) |raw| {
        var u_raw = try expectParseClean(gpa, raw);
        u_raw.deinit(gpa);

        const f1 = try fmt.formatSource(gpa, raw);
        defer gpa.free(f1);
        var u_fmt = try expectParseClean(gpa, f1);
        u_fmt.deinit(gpa);

        const f2 = try fmt.formatSource(gpa, f1);
        defer gpa.free(f2);
        try std.testing.expectEqualStrings(f1, f2);
        try std.testing.expect(std.mem.indexOfScalar(u8, f1, '\r') == null);
        try std.testing.expect(std.mem.indexOf(u8, f1, "\n\n\n") == null);
        try std.testing.expect(f1.len > 0 and f1[f1.len - 1] == '\n');
    }
}

test "M119 stress 2: semantic AST, decl table & BLAKE3 early-cutoff hash preservation" {
    const gpa = std.testing.allocator;
    const commented_ugly = "// leading comment\r\n   " ++ MEGA_MINIFIED ++ "   // trailing comment\r\n";

    const f_min = try fmt.formatSource(gpa, MEGA_MINIFIED);
    defer gpa.free(f_min);
    const f_prog = try fmt.formatSource(gpa, MEGA_PROGRAM);
    defer gpa.free(f_prog);
    const f_ugly = try fmt.formatSource(gpa, commented_ugly);
    defer gpa.free(f_ugly);

    try expectSemanticAstEqual(gpa, MEGA_MINIFIED, f_min);
    try expectSemanticAstEqual(gpa, MEGA_PROGRAM, f_prog);
    try expectSemanticAstEqual(gpa, commented_ugly, f_ugly);

    var u_min = try expectParseClean(gpa, f_min);
    defer u_min.deinit(gpa);
    var u_ugly = try expectParseClean(gpa, f_ugly);
    defer u_ugly.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 15), u_min.parse.decls.len);
    try std.testing.expectEqualSlices(u8, &u_min.parse.file_sig_hash, &u_ugly.parse.file_sig_hash);
    try std.testing.expectEqualSlices(u8, &u_min.parse.file_body_hash, &u_ugly.parse.file_body_hash);
    try std.testing.expect(std.mem.indexOf(u8, f_min, "hull Cursors[16, ring] @crdt(lww)") != null);
    try std.testing.expect(std.mem.indexOf(u8, f_min, "tasks.count -= 1") != null);
}

test "M119 stress 3: comments, doc-comments, escaped strings, hex colors & prop ordering across 3 passes" {
    const gpa = std.testing.allocator;
    const src =
        "/// Module doc: Slab canonical formatter stress fixture\r\n" ++
        "// Section 1: theme palette with hex colors\r\n" ++
        "theme Palette { // inline opening comment\r\n" ++
        "  accent: #ff00aa88 // 8-digit hex alpha\r\n" ++
        "  bg: #09090b\r\n  fg: #ffffff\r\n  link: #93c5fd\r\n  short: #abc\r\n" ++
        "} // trailing brace comment\r\n\r\n" ++
        "/// Data table with alphabetical fields\r\n" ++
        "hull Record[32, lru] {\r\n" ++
        "  alpha: u32 // first\r\n  beta: f32\r\n  delta: u16\r\n  gamma: bool\r\n" ++
        "}\r\n\r\n" ++
        "/// View with escaped quotes, newlines, backslashes, and UTF-8 unicode\r\n" ++
        "view Banner(r: Record) {\r\n  @dom Stack(\r\n" ++
        "    align: Center, // prop 1\r\n    dir: Col,\r\n    gap: 8px,\r\n" ++
        "    label: \"say \\\"hello\\\"\\nline2\\tpath\\\\file\",\r\n    role: Main,\r\n" ++
        "    value: \"caf\xc3\xa9 \xe2\x80\x94 \xe6\x9d\xb1\xe4\xba\xac \xe2\x80\x94 \xce\xbbx.x \xf0\x9f\x9a\x80\"\r\n" ++
        "  ) {\r\n    // nested body comment\r\n" ++
        "    Text(label: \"ok\", value: \"done\") // end text\r\n  }\r\n}\r\n";

    var u_in = try expectParseClean(gpa, src);
    defer u_in.deinit(gpa);
    var in_comments: usize = 0;
    for (u_in.tokens.items(.tag)) |t| in_comments += @intFromBool(t == .comment);

    const f1 = try fmt.formatSource(gpa, src);
    defer gpa.free(f1);
    const f2 = try fmt.formatSource(gpa, f1);
    defer gpa.free(f2);
    const f3 = try fmt.formatSource(gpa, f2);
    defer gpa.free(f3);

    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expectEqualStrings(f2, f3);
    try std.testing.expect(std.mem.indexOfScalar(u8, f3, '\r') == null);

    var u_out = try expectParseClean(gpa, f3);
    defer u_out.deinit(gpa);
    var out_comments: usize = 0;
    for (u_out.tokens.items(.tag)) |t| out_comments += @intFromBool(t == .comment);
    try std.testing.expectEqual(in_comments, out_comments);

    for ([_][]const u8{
        "/// Module doc: Slab canonical formatter stress fixture",
        "// Section 1: theme palette with hex colors", "// inline opening comment",
        "// 8-digit hex alpha", "// trailing brace comment",
        "/// Data table with alphabetical fields",
        "/// View with escaped quotes, newlines, backslashes, and UTF-8 unicode",
        "// nested body comment", "// end text",
        "\"say \\\"hello\\\"\\nline2\\tpath\\\\file\"",
        "\"caf\xc3\xa9 \xe2\x80\x94 \xe6\x9d\xb1\xe4\xba\xac \xe2\x80\x94 \xce\xbbx.x \xf0\x9f\x9a\x80\"",
        "#ff00aa88", "#09090b", "#ffffff", "#93c5fd", "#abc",
    }) |needle| try std.testing.expect(std.mem.indexOf(u8, f3, needle) != null);

    var prev_pos: usize = 0;
    for ([_][]const u8{ "alpha: u32", "beta: f32", "delta: u16", "gamma: bool" }) |fld| {
        const pos = std.mem.indexOf(u8, f3, fld) orelse return error.MissingField;
        try std.testing.expect(pos >= prev_pos);
        prev_pos = pos;
    }
    prev_pos = 0;
    for ([_][]const u8{ "align: Center", "dir: Col", "gap: 8px", "label: \"say", "role: Main", "value: \"caf" }) |pr| {
        const pos = std.mem.indexOf(u8, f3, pr) orelse return error.MissingProp;
        try std.testing.expect(pos >= prev_pos);
        prev_pos = pos;
    }
}

test "M119 stress 4: 50-variant fuzz/truncation safety + 10x fresh-allocator BLAKE3 determinism" {
    const gpa = std.testing.allocator;
    const malformed = [_][]const u8{
        "", "   \t\r\n  ", "// eof comment", "}", "{{{{{{{{", "}}}}}}}}",
        "(((((((())))))))", "hull A { x: \"unterminated", "theme T { c: #12 }",
        "@", "hull C { x: i32; }", "when", "requires", "hull 123 {", ". . .. ...",
    };
    var prng = std.Random.DefaultPrng.init(0xB164_7F07);
    const rng = prng.random();

    for (0..50) |v| {
        var variant: std.ArrayList(u8) = .empty;
        defer variant.deinit(gpa);
        if (v < 15) try variant.appendSlice(gpa, MEGA_PROGRAM[0 .. (v * MEGA_PROGRAM.len) / 15])
        else if (v < 30) try variant.appendSlice(gpa, malformed[v - 15])
        else {
            const slice_len = @min(192, MEGA_PROGRAM.len);
            const start = rng.uintLessThan(usize, MEGA_PROGRAM.len - slice_len);
            try variant.appendSlice(gpa, MEGA_PROGRAM[start .. start + slice_len]);
            const ch_pool = "{}()[]\"'/#@;:\\\r\n\t ";
            for (0..8) |_| variant.items[rng.uintLessThan(usize, variant.items.len)] = ch_pool[rng.uintLessThan(usize, ch_pool.len)];
        }
        const f1 = try fmt.formatSource(gpa, variant.items);
        defer gpa.free(f1);
        const f2 = try fmt.formatSource(gpa, f1);
        defer gpa.free(f2);
        try std.testing.expect(f2.len <= variant.items.len * 8 + 512);
    }

    var baseline_digest: [32]u8 = [_]u8{0} ** 32;
    var baseline_bytes: ?[]u8 = null;
    defer if (baseline_bytes) |b| gpa.free(b);

    for (0..10) |iter| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = iter_dbg.allocator();
            const out = try fmt.formatSource(a, MEGA_PROGRAM);
            defer a.free(out);
            const digest = blake3Digest(out);
            if (iter == 0) {
                baseline_digest = digest;
                baseline_bytes = try gpa.dupe(u8, out);
                try std.testing.expect(!std.mem.eql(u8, &baseline_digest, &([_]u8{0} ** 32)));
            } else {
                try std.testing.expectEqualSlices(u8, &baseline_digest, &digest);
                try std.testing.expectEqualSlices(u8, baseline_bytes.?, out);
            }
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
    const digest_hex = std.fmt.bytesToHex(baseline_digest, .lower);
    try std.testing.expectEqualStrings("a017c582eeaf3f3d0783410402dc888139ca93993c5f2275543c7da0950d4148", &digest_hex);
}

test "formatter formats @shared fn cleanly and idempotently" {
    const gpa = std.testing.allocator;
    const raw =
        \\@shared fn ramp(x: f32, a: f32, b: f32) -> f32 {
        \\  return clamp((x - a) / (b - a), 0.0, 1.0)
        \\}
        \\
        \\@shared
        \\fn sheer(u: f32) -> f32 {
        \\  return u * u
        \\}
        \\
        \\pub @shared fn wave_mode(x: f32) -> f32 {
        \\  return sin(x)
        \\}
    ;
    const f1 = try fmt.formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try fmt.formatSource(gpa, f1);
    defer gpa.free(f2);
    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expect(std.mem.indexOf(u8, f1, "@shared\nfn ramp(x: f32, a: f32, b: f32) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "@shared\nfn sheer(u: f32) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "pub @shared fn wave_mode(x: f32) -> f32 {") != null);
}

test "formatter preserves shifts (<< >> <<= >>=), bitwise |= &=, = (, (i + 1)..32, and inline effects pure {" {
    const gpa = std.testing.allocator;
    const raw =
        \\hull Sim[32] {
        \\  x: [32]u32
        \\}
        \\
        \\pub action hash_step(s: mut Sim, a: u32, b: u32) effects pure {
        \\  let mut h: u32 = (a ^ b)
        \\  h = (h ^ (h << 13)) ^ (h >> 17)
        \\  h <<= 4
        \\  h >>= 2
        \\  h |= 0xF0
        \\  h &= 0xFF
        \\  for i in 0..32 {
        \\    for j in (i + 1)..32 {
        \\      s.x[j] = (s.x[j] ^ h) + (a - (b + 1))
        \\    }
        \\  }
        \\  for k in 0..=31 {
        \\    s.x[k] |= 1
        \\  }
        \\}
        \\
        \\pub fn neg_val(x: f32) -> f32 {
        \\  return if x >= 0.0 {
        \\    1.0
        \\  } else {
        \\    -1.0
        \\  }
        \\}
        \\
    ;
    const f1 = try fmt.formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try fmt.formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(raw, f1);
    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expect(std.mem.indexOf(u8, f1, "< <") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "> >") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "< <=") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "> >=") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "=(") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "in(") == null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "pub action hash_step(s: mut Sim, a: u32, b: u32) effects pure {") != null);
}

test "formatter preserves @compute, @compute(64), and @compute(workgroup: 128) idempotently" {
    const gpa = std.testing.allocator;
    const raw =
        \\hull Bodies[64] {
        \\  x: [64]f32
        \\}
        \\
        \\@compute fn k0(i: u32, b: mut Bodies) {
        \\  b.x[i] += 1.0
        \\}
        \\
        \\@compute(64)
        \\fn k1(i: u32, b: mut Bodies) {
        \\  b.x[i] += 2.0
        \\}
        \\
        \\pub @compute(workgroup: 128) fn k2(i: u32, b: mut Bodies) {
        \\  b.x[i] += 3.0
        \\}
        \\
    ;
    const f1 = try fmt.formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try fmt.formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(raw, f1);
    try std.testing.expectEqualStrings(f1, f2);
}
