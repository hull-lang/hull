//! Security & correctness regression tests for `hull-emit-native` (C11/ObjC & Apple Metal MSL).
//! Pure Layer 1 test suite (ZERO `slab_sys` imports).

const std = @import("std");
const builtin = @import("builtin");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const slab_c = @import("native_slab_c.zig");
const msl_compute = @import("msl_compute.zig");
const msl_marks = @import("msl_marks.zig");
const metal_compute_harness = @import("metal_compute_harness.zig");

test "SEC-1: appendCStr escapes NUL, control chars, quotes, backslashes & breaks C trigraphs" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    const evil = "a\"b\\c\nd\re\tf\x00g\x07h\x7fi??/j???/k??=";
    try slab_c.appendCStr(gpa, &out, evil);

    try std.testing.expect(std.mem.indexOf(u8, out.items, "??/") == null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "??=") == null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "?\\?/") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\000") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\007") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\177") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\t") != null);
    try std.testing.expect(std.mem.indexOfScalar(u8, out.items, 0) == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, out.items, '\n') == null);
}

test "SEC-2: appendJsonStr emits RFC-8259 valid JSON for control chars, quotes & backslashes" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    const payload = "tbl\"\\\n\r\t\x00\x08\x0c\x1f\x7f??/";
    try slab_c.appendJsonStr(gpa, &out, payload);

    var parsed = try std.json.parseFromSlice([]const u8, gpa, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(payload, parsed.value);
}

test "SEC-3: identifier sanitization blocks non-ident C code/comment injection in programmatic IR" {
    const gpa = std.testing.allocator;
    var ir: ir_mod.IrModule = .{};
    defer ir.deinit(gpa);

    try ir.enums.append(gpa, .{ .name = "Bad; int x; /*" });
    try ir.enums.items[0].variants.append(gpa, "V1*/=9,Evil");

    var tbl: ir_mod.schema.SlabTable = .{
        .name = "Tbl; void pwn(){}//",
        .capacity = 16,
        .policy = .ring,
        .header_bytes = 8,
        .dirty_offset = 72,
        .total_bytes = 80,
    };
    try tbl.columns.append(gpa, .{
        .name = "col-a;/*",
        .kind = .array,
        .elem_type = .f32_t,
        .type_name = "f32",
        .elem_size = 4,
        .len = 16,
        .byte_offset = 8,
        .byte_size = 64,
        .alignment = 4,
    });
    try ir.tables.append(gpa, tbl);

    var bundle = try root.emitNativeBundleFromIr(gpa, &ir);
    defer bundle.deinit(gpa);

    // Raw injected syntax must not appear in C declarations
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "void pwn()") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "SlabEnum_Bad__int_x____") != null);
    // Manifest JSON must still parse cleanly
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bundle.manifest_json, .{});
    defer parsed.deinit();
}

test "SEC-4: non-finite floats (nan/inf) are sanitized in C11/ObjC & manifest JSON" {
    const gpa = std.testing.allocator;
    const src =
        \\theme T { surface: #ffffff, primary: #2563eb }
        \\view V uses T {
        \\  @canvas Canvas(label: "NanTest", role: Img, bg: T.surface) {
        \\    Rect(x: nan, y: inf, w: -inf, h: 40, fill: T.primary, radius: nan)
        \\    Circle(x: inf, y: nan, r: nan, fill: T.primary)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try root.emitNativeBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "nanf") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "inff") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.manifest_json, "nan") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.manifest_json, "inf") == null);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bundle.manifest_json, .{});
    defer parsed.deinit();
}

test "SEC-5: state machine > 127 states and out-of-range initial_idx never overflow int8_t or OOB" {
    const gpa = std.testing.allocator;
    var ir: ir_mod.IrModule = .{};
    defer ir.deinit(gpa);

    var m: ir_mod.machine_ir.MachineSpec = .{ .name = "BigM", .initial_idx = 200 };
    var si: usize = 0;
    while (si < 130) : (si += 1) {
        try m.states.append(gpa, .{ .name = "S", .ordinal = @intCast(si), .tok_idx = 0 });
    }
    try m.events.append(gpa, "GO");
    try m.transitions.append(gpa, .{ .from_state = 0, .event_idx = 0, .to_state_name = "S", .to_state = 129, .tok_idx = 0 });
    try ir.machines.append(gpa, m);

    var bundle = try root.emitNativeBundleFromIr(gpa, &ir);
    defer bundle.deinit(gpa);

    // initial_idx 200 clamped to 0u, transition to_state=129 (>127) rejected as -1
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "static const uint8_t slab_m_init[SLAB_MACHINE_COUNT] = {0u};") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "129") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "d->state_count == 0u || slab_m_state[mi] >= d->state_count") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "(uint32_t)nxt >= d->state_count") != null);
}

test "SEC-6: MSL ComputePass blocks shader breakout, preprocessor directives, trigraphs & attributes" {
    const gpa = std.testing.allocator;
    const attacks = [_][]const u8{
        "} kernel void evil(device float* p [[buffer(9)]]) { p[0] = 1.0f; } //",
        "#include <secret_header>",
        "#define PWN 1",
        "/* unclosed comment",
        "float x = 1.0f; // trigraph ??/",
        "device float* x [[buffer(3)]];",
        "namespace evil {}",
        "vertex void vs_pwn() {}",
    };
    for (attacks) |body| {
        try std.testing.expect(!msl_compute.isSafeMslBody(body));
        var set: msl_compute.ComputePassSet = .{};
        defer set.deinit(gpa);
        try set.passes.append(gpa, .{ .pass_idx = 0, .canvas_id = 0, .msl_body = body, .count = 64 });
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try std.testing.expectError(error.UnsafeMslBody, msl_compute.appendMsl(gpa, &out, &set, true));
    }

    // Valid inline MSL body succeeds and includes idx >= cp_u.cap bounds check
    const good = "if (idx < cap) { cp_src[idx] = cp_src[idx] + dt; }";
    try std.testing.expect(msl_compute.isSafeMslBody(good));
    var set_ok: msl_compute.ComputePassSet = .{};
    defer set_ok.deinit(gpa);
    try set_ok.passes.append(gpa, .{ .pass_idx = 0, .canvas_id = 0, .msl_body = good, .count = 64 });
    var out_ok: std.ArrayList(u8) = .empty;
    defer out_ok.deinit(gpa);
    try msl_compute.appendMsl(gpa, &out_ok, &set_ok, true);
    try std.testing.expect(std.mem.indexOf(u8, out_ok.items, "if (idx >= cp_u.count || idx >= cp_u.cap) return;") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_ok.items, good) != null);
}

test "SEC-7: ComputePass count clamping & multi-column (>4 cols) buffer sizing prevent overflow" {
    const gpa = std.testing.allocator;
    // 1. Unbounded u32::MAX count clamped without u32 overflow
    try std.testing.expectEqual(@as(u32, 256), msl_compute.clampComputeCount(std.math.maxInt(u32), 64, 256));
    try std.testing.expect(msl_compute.clampComputeCount(std.math.maxInt(u32), 64, 0) <= 65535 * 64);

    // 2. Table with >4 columns where x/y sit at col_x=5, col_y=6 allocates SLAB_CP_COLS=7 (not 4!)
    const src =
        \\theme L { surface: #0b1020, primary: #38bdf8 }
        \\hull Swarm[128] {
        \\  a: [128]f32
        \\  b: [128]f32
        \\  c: [128]f32
        \\  vx: [128]f32
        \\  vy: [128]f32
        \\  x: [128]f32
        \\  y: [128]f32
        \\}
        \\view S(s: Swarm) uses L {
        \\  @canvas Canvas(label: "S", role: Img, bg: L.surface) {
        \\    @canvas ComputePass(source: Swarm, workgroup: 64, count: 4294967295)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var cpasses = try msl_compute.extract(gpa, src, &unit, &ir);
    defer cpasses.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), cpasses.passes.items.len);
    // Clamped from 4294967295 down to Swarm capacity 128
    try std.testing.expectEqual(@as(u32, 128), cpasses.passes.items[0].count);

    var bundle = try root.emitNativeBundleWithCompute(gpa, &ir, &cpasses);
    defer bundle.deinit(gpa);

    const bench = try metal_compute_harness.emitComputeBenchHarness(gpa, bundle.metal_src, &cpasses.passes.items[0], 0);
    defer gpa.free(bench);

    try std.testing.expect(std.mem.indexOf(u8, bench, "#define SLAB_CP_COUNT 128u") != null);
    try std.testing.expect(std.mem.indexOf(u8, bench, "#define SLAB_CP_COLS 7u") != null);
    try std.testing.expect(std.mem.indexOf(u8, bench, "#define SLAB_CP_FRAMES 1u") != null);
    try std.testing.expect(std.mem.indexOf(u8, bench, "SLAB_CP_COUNT * (size_t)SLAB_CP_COLS") != null);

    // 3. Non-pow2 ring mask safety in MSL decimate kernels
    try std.testing.expect(std.mem.indexOf(u8, msl_marks.MSL_DECIMATE_MINMAX, "m == 0xFFFFFFFFu") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_marks.MSL_DECIMATE_BIN, "m == 0xFFFFFFFFu") != null);
    _ = builtin;
}
