//! M127 Adversarial `hull-emit-native` Stress Suite: macOS/Metal & Cross-Surface Parity,
//! Shader/Geometry Determinism, Edge-Case Resilience & 10x BLAKE3 Fresh-Allocator Stress.
//! Pure Layer 1 test suite (ZERO `slab_sys` imports).

const std = @import("std");
const builtin = @import("builtin");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const msl_compute = @import("msl_compute.zig");
const metal_compute_harness = @import("metal_compute_harness.zig");

const Blake3 = std.crypto.hash.Blake3;
const MslStats = struct { vertex_eps: usize = 0, fragment_eps: usize = 0, compute_eps: usize = 0, structs: usize = 0 };

const CompiledNative = struct {
    unit: syntax.ParsedUnit,
    ir: ir_mod.IrModule,
    cp: msl_compute.ComputePassSet,
    bundle: root.NativeBundle,

    fn init(gpa: std.mem.Allocator, src: []const u8) !CompiledNative {
        var unit = try syntax.parseUnit(gpa, src);
        errdefer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var ir = try ir_mod.lower(gpa, src, &unit);
        errdefer ir.deinit(gpa);
        var cp = try msl_compute.extract(gpa, src, &unit, &ir);
        errdefer cp.deinit(gpa);
        const bundle = try root.emitNativeBundleWithCompute(gpa, &ir, &cp);
        return .{ .unit = unit, .ir = ir, .cp = cp, .bundle = bundle };
    }

    fn deinit(self: *CompiledNative, gpa: std.mem.Allocator) void {
        self.bundle.deinit(gpa); self.cp.deinit(gpa); self.ir.deinit(gpa); self.unit.deinit(gpa);
    }
};

fn blake3Digest(bytes: []const u8) [32]u8 { var out: [32]u8 = undefined; Blake3.hash(bytes, &out, .{}); return out; }

fn readIdent(src: []const u8, i: *usize) []const u8 {
    while (i.* < src.len and std.ascii.isWhitespace(src[i.*])) : (i.* += 1) {}
    const st = i.*;
    while (i.* < src.len and (std.ascii.isAlphanumeric(src[i.*]) or src[i.*] == '_')) : (i.* += 1) {}
    return src[st..i.*];
}

fn putUnique(map: *std.StringHashMap(void), name: []const u8, dup_err: anyerror) !void {
    if (name.len == 0) return error.EmptyMslIdent;
    if (map.contains(name)) return dup_err;
    try map.put(name, {});
}

fn assertBalancedDelimiters(src: []const u8) !void {
    var stack: [256]u8 = undefined;
    var sp: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') { i += 2; while (i < src.len and src[i] != '\n') : (i += 1) {} continue; }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') { i += 2; while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {} i = @min(i + 2, src.len); continue; }
        if (c == '"' or c == '\'') {
            i += 1;
            while (i < src.len) : (i += 1) { if (src[i] == '\\' and i + 1 < src.len) { i += 1; continue; } if (src[i] == c) { i += 1; break; } }
            continue;
        }
        switch (c) {
            '{', '(', '[' => { if (sp >= stack.len) return error.DelimiterStackOverflow; stack[sp] = if (c == '{') '}' else if (c == '(') ')' else ']'; sp += 1; },
            '}', ')', ']' => { if (sp == 0 or stack[sp - 1] != c) return error.UnbalancedDelimiter; sp -= 1; },
            else => {},
        }
        i += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), sp);
}

fn validateMslStatic(gpa: std.mem.Allocator, msl: []const u8) !MslStats {
    if (msl.len == 0) return .{};
    try assertBalancedDelimiters(msl);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, msl, "#include <metal_stdlib>"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, msl, "using namespace metal;"));
    try std.testing.expect(std.mem.indexOf(u8, msl, "NaN") == null and std.mem.indexOf(u8, msl, "inf") == null);

    var stats: MslStats = .{};
    var structs = std.StringHashMap(void).init(gpa); defer structs.deinit();
    var eps = std.StringHashMap(void).init(gpa); defer eps.deinit();
    var depth: usize = 0; var i: usize = 0;
    while (i < msl.len) {
        const c = msl[i];
        if (c == '/' and i + 1 < msl.len and msl[i + 1] == '/') { while (i < msl.len and msl[i] != '\n') : (i += 1) {} continue; }
        if (c == '{' or c == '}') { depth = if (c == '{') depth + 1 else depth - 1; i += 1; continue; }
        if (depth == 0 and (std.ascii.isAlphabetic(c) or c == '_')) {
            const kw = readIdent(msl, &i);
            if (std.mem.eql(u8, kw, "struct")) {
                try putUnique(&structs, readIdent(msl, &i), error.DuplicateMslStruct);
                stats.structs += 1;
            } else if (std.mem.eql(u8, kw, "vertex") or std.mem.eql(u8, kw, "fragment") or std.mem.eql(u8, kw, "kernel")) {
                _ = readIdent(msl, &i);
                try putUnique(&eps, readIdent(msl, &i), error.DuplicateMslEntryPoint);
                const open_b = std.mem.indexOfScalarPos(u8, msl, i, '{') orelse return error.TruncatedMslEntryPoint;
                const next_nw = std.mem.indexOfNonePos(u8, msl, open_b + 1, " \t\r\n") orelse return error.TruncatedMslEntryPoint;
                try std.testing.expect(msl[next_nw] != '}');
                if (kw[0] == 'v') stats.vertex_eps += 1 else if (kw[0] == 'f') stats.fragment_eps += 1 else stats.compute_eps += 1;
            }
            continue;
        }
        i += 1;
    }
    return stats;
}

fn checkObjcSyntax(host_objc: []const u8) !void {
    try assertBalancedDelimiters(host_objc);
    for ([_][]const u8{ "_Static_assert(sizeof(SlabSceneU) == 160,", "#if defined(__APPLE__) && defined(__OBJC__)", "MTLCreateSystemDefaultDevice()", "int main(void)" }) |tok|
        try std.testing.expect(std.mem.indexOf(u8, host_objc, tok) != null);
    try std.testing.expect(std.mem.indexOf(u8, host_objc, "nanf") == null and std.mem.indexOf(u8, host_objc, "inf,") == null);
    if (builtin.os.tag != .macos) return;

    var child = std.process.spawn(std.testing.io, .{
        .argv = &.{ "clang", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-fobjc-arc", "-x", "objective-c", "-" },
        .stdin = .pipe, .stdout = .pipe, .stderr = .pipe,
    }) catch |err| switch (err) { error.FileNotFound => return, else => return err };
    errdefer child.kill(std.testing.io);
    if (child.stdin) |*sf| {
        var wb: [4096]u8 = undefined; var w = sf.writer(std.testing.io, &wb);
        try w.interface.writeAll(host_objc); try w.interface.flush();
        sf.close(std.testing.io); child.stdin = null;
    }
    var eb: [2048]u8 = undefined; var el: usize = 0;
    if (child.stderr) |*ef| { var rb: [1024]u8 = undefined; var r = ef.reader(std.testing.io, &rb); el = r.interface.readSliceShort(&eb) catch 0; }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) { std.debug.print("clang ObjC check failed: {s}\n", .{eb[0..el]}); return error.ObjcSyntaxError; }
}

fn verifyParityWithIr(gpa: std.mem.Allocator, cn: *const CompiledNative) !void {
    const ir, const cp, const b = .{ &cn.ir, &cn.cp, &cn.bundle };
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, b.manifest_json, .{});
    defer parsed.deinit();
    const m = parsed.value.object;
    try std.testing.expectEqualStrings("native-metal", m.get("target").?.string);
    try std.testing.expect(m.get("metal_bytes").?.integer == b.metal_src.len and m.get("host_bytes").?.integer == b.host_objc.len);
    try std.testing.expect(m.get("canvases").?.integer == ir.gpu_canvases.items.len and m.get("compute_passes").?.integer == cp.passes.items.len);

    const mt = m.get("tables").?.array.items;
    try std.testing.expectEqual(ir.tables.items.len, mt.len);
    var nb: [256]u8 = undefined;
    for (ir.tables.items, 0..) |*t, ti| {
        const to = mt[ti].object;
        const tm = root.native_table_layout.computeMetrics(t);
        try std.testing.expectEqual(@as(u32, 0), tm.total_bytes % 16);
        try std.testing.expectEqualStrings(t.name, to.get("name").?.string);
        try std.testing.expect(to.get("capacity").?.integer == t.capacity and to.get("total_bytes").?.integer == tm.total_bytes and to.get("dirty_offset").?.integer == tm.dirty_offset);
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_CAP = {d},", .{ t.name, t.capacity })) != null);
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_HEADER_BYTES = {d},", .{ t.name, tm.header_bytes })) != null);
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_DIRTY_OFFSET = {d},", .{ t.name, tm.dirty_offset })) != null);
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_TOTAL_BYTES = {d},", .{ t.name, tm.total_bytes })) != null);
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "_Static_assert(sizeof(Slab_{s}) == (size_t)SLAB_TBL_{s}_TOTAL_BYTES,", .{ t.name, t.name })) != null);
        var rel: u32 = if (t.is_uniform) 0 else ir_mod.tok_util.alignUp(t.header_bytes, 4);
        for (t.columns.items) |*c| {
            const st = root.native_table_layout.stepTableCol(t, rel, c);
            rel = st.next_rel;
            try std.testing.expect(st.byte_offset % @max(c.alignment, 4) == 0);
            if (!t.is_uniform) try std.testing.expect(st.byte_offset + st.byte_size <= tm.dirty_offset);
            try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_COL_{s}_OFFSET = {d},", .{ t.name, c.name, st.byte_offset })) != null);
            try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_COL_{s}_LEN = {d},", .{ t.name, c.name, st.len })) != null);
            try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "SLAB_TBL_{s}_COL_{s}_BYTES = {d},", .{ t.name, c.name, st.byte_size })) != null);
        }
    }

    try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "#define SLAB_MACHINE_COUNT {d}u", .{ir.machines.items.len})) != null);
    const mm = m.get("machines").?.array.items;
    try std.testing.expectEqual(ir.machines.items.len, mm.len);
    for (ir.machines.items, 0..) |*ms, mi| {
        const mo = mm[mi].object;
        try std.testing.expectEqualStrings(ms.name, mo.get("name").?.string);
        try std.testing.expect(mo.get("states").?.integer == ms.states.items.len and mo.get("events").?.integer == ms.events.items.len and mo.get("initial_idx").?.integer == ms.initial_idx);
        const ns, const ne = .{ ms.states.items.len, ms.events.items.len };
        const cells = @max(ns * ne, 1);
        const tbl = try gpa.alloc(i16, cells);
        defer gpa.free(tbl);
        @memset(tbl, -1);
        for (ms.transitions.items) |tr| if (tr.to_state) |ts| if (tr.from_state < ns and tr.event_idx < ne) { tbl[@as(usize, tr.from_state) * ne + tr.event_idx] = @intCast(ts); };
        var exp: std.ArrayList(u8) = .empty;
        defer exp.deinit(gpa);
        try exp.print(gpa, "static const int8_t slab_m_{d}_tbl[{d}] = {{", .{ mi, cells });
        for (tbl, 0..) |v, ci| try exp.print(gpa, "{s}{d}", .{ if (ci > 0) ", " else "", v });
        try exp.appendSlice(gpa, "};");
        try std.testing.expect(std.mem.indexOf(u8, b.host_objc, exp.items) != null);
    }

    var nr: usize, var ns_m: usize, var nc: usize, var na: usize = .{ 0, 0, 0, 0 };
    for (ir.gpu_canvases.items) |*cv| for (cv.marks.items) |*mk| switch (mk.*) {
        .rect => nr += 1, .segment => ns_m += 1, .circle => nc += 1, .arc => na += 1, .path, .media_quad => {},
    };
    try std.testing.expect(std.mem.indexOf(u8, b.host_objc, try std.fmt.bufPrint(&nb, "#define SLAB_RECT_COUNT {d}u\n#define SLAB_SEG_COUNT {d}u\n#define SLAB_CIRC_COUNT {d}u\n#define SLAB_ARC_COUNT {d}u", .{ nr, ns_m, nc, na })) != null);
    const feat = m.get("features").?.object;
    const f = ir.gpu_features;
    try std.testing.expect(feat.get("path").?.bool == f.uses_path and feat.get("rect").?.bool == f.uses_rect and feat.get("segment").?.bool == f.uses_segment and feat.get("circle").?.bool == f.uses_circle and feat.get("arc").?.bool == f.uses_arc and feat.get("compute_minmax").?.bool == f.uses_compute_minmax and feat.get("compute_bin").?.bool == f.uses_compute_bin);
}

test "M127-1: multi-surface complex app emission, alignment & C/ObjC/MSL structural integrity" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ops { bg: #f8fafc, surface: #ffffff, primary: #0284c7, accent: #10b981, border: #cbd5e1, radius_md: 8px, stroke_w: 2px, shadow_sm: shadow(0px, 4px, 12px, 0px, rgba(15, 23, 42, 0.16))
        \\  dark { bg: #09090b, surface: #18181b, primary: #38bdf8, accent: #34d399, border: #27272a } }
        \\enum Mode { Idle, Active, Fault }
        \\hull Telemetry[128, ring] { mode: Mode, ts: [128]u32, seq: [128]u32, values: [128]f32, delta: [128]i16 }
        \\hull Orders[64, reject] { id: [64]u32, price: [64]f32, qty: [64]i16 }
        \\hull Particles[256, ring] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\machine LinkState { initial: Down, state Down { on CONNECT -> Syncing }, state Syncing { on READY -> Live, on FAIL -> Down }, state Live { on DROP -> Down, on RESET -> Syncing } }
        \\view OpsDeck(t: Telemetry, o: Orders, p: Particles) uses Ops {
        \\  @canvas Canvas(label: "Ops", role: Img, bg: Ops.surface, border: Ops.border, radius: Ops.radius_md, shadow: Ops.shadow_sm) {
        \\    @canvas ComputePass(source: p, workgroup: 64, mode: "integrate")
        \\    ShaderPass(mode: "procedural", camera: Camera2D, source: p)
        \\    Path(data: t.values, reduce: minmax(64), stroke: Ops.primary, fill_from: Ops.primary, fill_to: Ops.surface, hover: Ops.accent)
        \\    Rect(x: 24, y: 24, w: 120, h: 64, fill: Ops.primary, radius: Ops.radius_md)
        \\    Circle(x: 320, y: 180, r: 28, fill: Ops.accent, stroke: Ops.border)
        \\  }
        \\}
    ;
    var cn = try CompiledNative.init(gpa, src);
    defer cn.deinit(gpa);
    try verifyParityWithIr(gpa, &cn);
    const msl = try validateMslStatic(gpa, cn.bundle.metal_src);
    try std.testing.expect(msl.vertex_eps == 3 and msl.fragment_eps == 3 and msl.compute_eps == 2 and msl.structs >= 6);
    for ([_][]const u8{ "decimate_minmax", "vs_path", "fs_path", "vs_sdf_rect", "fs_sdf_rect", "sdRoundedBox", "vs_circle", "fs_circle", "cs_cp_0", "struct ComputeU" }) |tok|
        try std.testing.expect(std.mem.indexOf(u8, cn.bundle.metal_src, tok) != null);
    for ([_][]const u8{ "vs_segment", "vs_arc", "decimate_bin" }) |tok|
        try std.testing.expect(std.mem.indexOf(u8, cn.bundle.metal_src, tok) == null);
    for ([_][]const u8{ "SlabEnum_Mode", "Slab_Telemetry", "Slab_Orders", "Slab_Particles", "SLAB_THEME_LIGHT", "SLAB_THEME_DARK", "__attribute__((aligned(16)))" }) |tok|
        try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, tok) != null);
    const lt = std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_THEME_LIGHT").?;
    const dk = std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_THEME_DARK").?;
    try std.testing.expect(!std.mem.eql(u8, cn.bundle.host_objc[lt .. lt + 180], cn.bundle.host_objc[dk .. dk + 180]));
    try checkObjcSyntax(cn.bundle.host_objc);
}

test "M127-2: cross-surface state & geometry parity across counter, gpu_chart & gpu_compute_flow" {
    const gpa = std.testing.allocator;
    const Case = struct { path: []const u8, tables: usize, machines: usize, canvases: usize, cpasses: usize, msl: bool };
    for ([_]Case{
        .{ .path = "tests/fixtures/counter.hull", .tables = 1, .machines = 0, .canvases = 0, .cpasses = 0, .msl = false },
        .{ .path = "tests/fixtures/gpu_chart.hull", .tables = 1, .machines = 0, .canvases = 1, .cpasses = 0, .msl = true },
        .{ .path = "tests/fixtures/gpu_compute_flow.hull", .tables = 3, .machines = 1, .canvases = 1, .cpasses = 2, .msl = true },
    }) |tc| {
        const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, tc.path, gpa, .limited(1024 * 1024));
        defer gpa.free(src);
        var cn = try CompiledNative.init(gpa, src);
        defer cn.deinit(gpa);
        try std.testing.expect(cn.ir.tables.items.len == tc.tables and cn.ir.machines.items.len == tc.machines and cn.ir.gpu_canvases.items.len == tc.canvases and cn.cp.passes.items.len == tc.cpasses and (cn.bundle.metal_src.len > 0) == tc.msl);
        try verifyParityWithIr(gpa, &cn);
        _ = try validateMslStatic(gpa, cn.bundle.metal_src);
        try checkObjcSyntax(cn.bundle.host_objc);
    }
}

test "M127-3: edge-case resilience (empty, pure-data, 4-canvas GPU & 250k-row SoA overflow guard)" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "",
        "enum JobKind { Sync, Export }\nhull Queue[32, reject] { kind: JobKind, retries: [32]u8, latency: [32]u32 }\nmachine Worker { initial: Idle, state Idle { on RUN -> Busy }, @terminal state Busy { on DONE -> Busy } }\n",
        "theme M { bg: #09090b, surface: #18181b, primary: #38bdf8, accent: #34d399, border: #27272a, dark { bg: #030712, primary: #0ea5e9 } }\n" ++
            "hull Series[128, ring] { v: [128]f32 }\nhull Swarm[512] { x: [512]f32, y: [512]f32, vx: [512]f32, vy: [512]f32 }\nhull Grid[256] { d: [256]f32, e: [256]f32 }\n" ++
            "view V1(s: Series, p: Swarm, g: Grid) uses M {\n" ++
            "  @canvas Canvas(label: \"C1\", role: Img, bg: M.bg) { Path(data: s.v, reduce: bin(64), stroke: M.primary) }\n" ++
            "  @canvas Canvas(label: \"C2\", role: Img, bg: M.surface) { Rect(x: 10, y: 10, w: 80, h: 40, fill: M.primary), Rect(x: 110, y: 10, w: 80, h: 40, fill: M.accent), Segment(x0: 0, y0: 0, x1: 100, y1: 100, stroke: M.border, width: 2px) }\n" ++
            "  @canvas Canvas(label: \"C3\", role: Img, bg: M.bg) { Circle(x: 80, y: 80, r: 20, fill: M.accent), Circle(x: 160, y: 80, r: 24, fill: M.primary), Arc(cx: 240, cy: 90, r_inner: 16, r_outer: 44, start: 0, end: 3.14, fill: M.primary) }\n" ++
            "  @canvas Canvas(label: \"C4\", role: Img, bg: M.bg) { @canvas ComputePass(source: p, aux: g, workgroup: 64), @canvas ComputePass(source: g, workgroup: 32) }\n}\n",
        "hull BigSlab[250000, ring] { score: [250000]f64, ts_ns: [250000]u64, row_id: [250000]u32, val: [250000]f32, delta: [250000]i16, flags: [250000]u8 }\n",
    };
    for (cases, 0..) |src, idx| {
        var cn = try CompiledNative.init(gpa, src);
        defer cn.deinit(gpa);
        try verifyParityWithIr(gpa, &cn);
        const msl = try validateMslStatic(gpa, cn.bundle.metal_src);
        try checkObjcSyntax(cn.bundle.host_objc);
        if (idx != 2) try std.testing.expectEqual(@as(usize, 0), cn.bundle.metal_src.len) else {
            try std.testing.expect(msl.vertex_eps == 5 and msl.fragment_eps == 5 and msl.compute_eps == 3);
            try std.testing.expect(std.mem.indexOf(u8, cn.bundle.metal_src, "decimate_bin") != null and std.mem.indexOf(u8, cn.bundle.metal_src, "decimate_minmax") == null);
            try std.testing.expect(std.mem.indexOf(u8, cn.bundle.metal_src, "cs_cp_0") != null and std.mem.indexOf(u8, cn.bundle.metal_src, "cs_cp_1") != null);
        }
        if (idx == 3) {
            const tbl = cn.ir.findTable("BigSlab").?;
            const min_bytes: u64 = 8 + 4 * 250_000 + 250_000 * (8 + 8 + 4 + 4 + 2 + 1) + 4;
            try std.testing.expect(@as(u64, tbl.total_bytes) >= min_bytes and tbl.total_bytes < std.math.maxInt(i32));
            try std.testing.expect(tbl.dirty_offset > tbl.header_bytes and tbl.dirty_offset + 4 <= tbl.total_bytes);
            try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "p.sample_count = 1024u;") != null);
        }
    }
}

test "M127-4: 10x fresh-allocator 32-byte BLAKE3 byte-for-byte determinism" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Det { bg: #f4f7fb, surface: #ffffff, primary: #0b4f8c, accent: #046c4e, border: #c5d4e6, radius_md: 8px, dark { bg: #040914, surface: #0a1324, primary: #38bdf8, accent: #34d399, border: #1e3557 } }
        \\enum State { Off, On }
        \\hull Telemetry[128, ring] { st: State, ts: [128]u32, val: [128]f32 }
        \\hull Swarm[512, ring] { x: [512]f32, y: [512]f32, vx: [512]f32, vy: [512]f32 }
        \\hull Aux[256] { d: [256]f32 }
        \\machine Nav { initial: Home, state Home { on GO -> Live }, state Live { on BACK -> Home } }
        \\machine Engine { initial: Cold, state Cold { on START -> Warm }, state Warm { on STOP -> Cold } }
        \\view DetApp(t: Telemetry, s: Swarm, a: Aux) uses Det {
        \\  @canvas Canvas(label: "Main", role: Img, bg: Det.surface, border: Det.border) {
        \\    @canvas ComputePass(source: s, aux: a, workgroup: 64, mode: "integrate")
        \\    ShaderPass(mode: "procedural", camera: Camera2D, source: s)
        \\    Path(data: t.val, reduce: minmax(64), stroke: Det.primary, fill_from: Det.primary, fill_to: Det.surface, hover: Det.accent)
        \\    Rect(x: 20, y: 20, w: 100, h: 60, fill: Det.primary, radius: Det.radius_md)
        \\  }
        \\  @canvas Canvas(label: "Overlay", role: Img, bg: Det.bg, border: Det.border) {
        \\    Segment(x0: 10, y0: 200, x1: 400, y1: 40, stroke: Det.border, width: 2px)
        \\    Circle(x: 200, y: 120, r: 28, fill: Det.accent, stroke: Det.primary)
        \\    Arc(cx: 360, cy: 120, r_inner: 18, r_outer: 46, start: 0, end: 4.0, fill: Det.primary)
        \\  }
        \\}
    ;
    var ref_msl: ?[]u8, var ref_objc: ?[]u8, var ref_man: ?[]u8, var ref_bench: ?[]u8 = .{ null, null, null, null };
    defer { if (ref_msl) |s| gpa.free(s); if (ref_objc) |s| gpa.free(s); if (ref_man) |s| gpa.free(s); if (ref_bench) |s| gpa.free(s); }
    var ref_h: [5][32]u8 = undefined;

    for (0..10) |iter| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = iter_dbg.allocator();
            var cn = try CompiledNative.init(a, src);
            defer cn.deinit(a);
            const bench = try metal_compute_harness.emitComputeBenchHarness(a, cn.bundle.metal_src, &cn.cp.passes.items[0], 1000);
            defer a.free(bench);

            var comb = Blake3.init(.{});
            for ([_][]const u8{ cn.bundle.metal_src, cn.bundle.host_objc, cn.bundle.manifest_json, bench }) |part| comb.update(part);
            var comb_h: [32]u8 = undefined;
            comb.final(&comb_h);
            const cur = [5][32]u8{ blake3Digest(cn.bundle.metal_src), blake3Digest(cn.bundle.host_objc), blake3Digest(cn.bundle.manifest_json), blake3Digest(bench), comb_h };

            if (iter == 0) {
                _ = try validateMslStatic(a, cn.bundle.metal_src);
                try checkObjcSyntax(cn.bundle.host_objc);
                ref_msl, ref_objc, ref_man, ref_bench = .{ try gpa.dupe(u8, cn.bundle.metal_src), try gpa.dupe(u8, cn.bundle.host_objc), try gpa.dupe(u8, cn.bundle.manifest_json), try gpa.dupe(u8, bench) };
                ref_h = cur;
            } else {
                for (0..5) |k| try std.testing.expectEqualSlices(u8, &ref_h[k], &cur[k]);
                try std.testing.expectEqualSlices(u8, ref_msl.?, cn.bundle.metal_src);
                try std.testing.expectEqualSlices(u8, ref_objc.?, cn.bundle.host_objc);
                try std.testing.expectEqualSlices(u8, ref_man.?, cn.bundle.manifest_json);
                try std.testing.expectEqualSlices(u8, ref_bench.?, bench);
            }
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
    const hex_comb = std.fmt.bytesToHex(ref_h[4], .lower);
    try std.testing.expectEqual(@as(usize, 64), hex_comb.len);
    try std.testing.expect(!std.mem.eql(u8, &ref_h[4], &([_]u8{0} ** 32)));
}

test "M127-5: 16-byte GPU-padded TOTAL_BYTES & sizeof(Slab_<T>) parity across ScopeMeta(56->64), BigGrid(371340->371344), uniform & gpu hulls" {
    const gpa = std.testing.allocator;
    const src =
        \\uniform hull Globals[1] { time: f32, dt: f32 }
        \\hull ScopeMeta[1] { c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32, c6: f32, c7: f32, c8: f32, c9: f32 }
        \\hull BigGrid[23208] { a: [23208]f32, b: [23208]f32, c: [23208]f32 }
        \\hull Flags[1] { a: u8, b: u8, c: u8, d: u8, e: u8, f: u8, g: u8, h: u8, i: u8 }
        \\gpu hull GpuBuf[16] { x: [16]f32, y: [16]f32 }
        \\
    ;
    var cn = try CompiledNative.init(gpa, src);
    defer cn.deinit(gpa);
    try verifyParityWithIr(gpa, &cn);

    // Raw IR total_bytes for ScopeMeta is 56 (4-byte aligned) and BigGrid is 371340 (4-byte aligned).
    try std.testing.expectEqual(@as(u32, 56), cn.ir.findTable("ScopeMeta").?.total_bytes);
    try std.testing.expectEqual(@as(u32, 371340), cn.ir.findTable("BigGrid").?.total_bytes);
    // Native C11 TOTAL_BYTES, sub-32-bit offsets, and manifest JSON match Wasm/WGSL/Rust 1-for-1.
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_Globals_TOTAL_BYTES = 16,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_ScopeMeta_TOTAL_BYTES = 64,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_BigGrid_TOTAL_BYTES = 371344,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_Flags_TOTAL_BYTES = 64,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_Flags_COL_b_OFFSET = 16,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_Flags_COL_i_OFFSET = 44,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_Flags_DIRTY_OFFSET = 48,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.host_objc, "SLAB_TBL_GpuBuf_TOTAL_BYTES = 208,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.manifest_json, "\"name\":\"Globals\",\"capacity\":1,\"total_bytes\":16,\"dirty_offset\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.manifest_json, "\"name\":\"ScopeMeta\",\"capacity\":1,\"total_bytes\":64,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.manifest_json, "\"name\":\"BigGrid\",\"capacity\":23208,\"total_bytes\":371344,") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.manifest_json, "\"name\":\"Flags\",\"capacity\":1,\"total_bytes\":64,\"dirty_offset\":48") != null);
    try std.testing.expect(std.mem.indexOf(u8, cn.bundle.manifest_json, "\"name\":\"GpuBuf\",\"capacity\":16,\"total_bytes\":208,") != null);
    // Live clang syntax check verifies every `_Static_assert(sizeof(Slab_<T>) == (size_t)SLAB_TBL_<T>_TOTAL_BYTES, ...)`!
    try checkObjcSyntax(cn.bundle.host_objc);
}
