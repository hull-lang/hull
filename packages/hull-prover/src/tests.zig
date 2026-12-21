//! Unit & end-to-end verification tests for `hull-prover`.
//! Covers Interval × Tnum soundness, 10 safe real-Slab programs, 6 unsafe counterexample
//! programs, widening termination, early-return guards, `verifyModule` shared-IR pipeline,
//! locked `and`/`or`/`not` grammar enforcement, and zero-leak checking.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const root = @import("root.zig");
const Interval = root.Interval;
const Tnum = root.Tnum;
const AbsVal = root.AbsVal;

fn verifyViaModule(gpa: std.mem.Allocator, src: []const u8) !root.ProofReport {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir_mod = try slab_ir.lower(gpa, src, &unit);
    defer ir_mod.deinit(gpa);
    return root.verifyModule(gpa, src, &unit, &ir_mod);
}

test "Interval arithmetic and lattice soundness" {
    const a = Interval.range(-3, 5);
    const b = Interval.range(2, 4);
    try std.testing.expectEqual(Interval.range(-1, 9), a.add(b));
    try std.testing.expectEqual(Interval.range(-7, 3), a.sub(b));
    try std.testing.expectEqual(Interval.range(-12, 20), a.mul(b));

    const d_ok = Interval.range(10, 20).div(Interval.range(2, 5));
    try std.testing.expect(!d_ok.div_by_zero);
    try std.testing.expectEqual(Interval.range(2, 10), d_ok.value);
    try std.testing.expect(Interval.range(10, 20).div(Interval.range(-2, 5)).div_by_zero);

    const r_ok = Interval.range(0, 1000).rem(Interval.constVal(64));
    try std.testing.expect(!r_ok.div_by_zero);
    try std.testing.expectEqual(Interval.range(0, 63), r_ok.value);

    try std.testing.expectEqual(Interval.range(-3, 5), Interval.range(-3, 1).join(Interval.range(0, 5)));
    try std.testing.expectEqual(Interval.range(0, 1), Interval.range(-3, 1).meet(Interval.range(0, 5)));
    try std.testing.expect(Interval.range(0, 5).meet(Interval.range(6, 10)).isBottom());
    try std.testing.expectEqual(Interval.range(0, Interval.POS_INF), Interval.constVal(0).widen(Interval.range(0, 1)));
    try std.testing.expectEqual(Interval.range(0, 64), Interval.range(0, Interval.POS_INF).narrow(Interval.range(0, 64)));
}

test "Tnum known-bits and AbsVal reduced product exactness" {
    const masked = AbsVal.TOP.bitAnd(AbsVal.constVal(63));
    try std.testing.expectEqual(Interval.range(0, 63), masked.iv);
    try std.testing.expectEqual(@as(u64, 0), masked.bits.value);
    try std.testing.expectEqual(@as(u64, 63), masked.bits.mask);

    const odd_mask = AbsVal.TOP.bitAnd(AbsVal.constVal(0x2A)).bitOr(AbsVal.constVal(0x40));
    try std.testing.expectEqual(Interval.range(0x40, 0x6A), odd_mask.iv);
    try std.testing.expectEqual(@as(u64, 0x40), odd_mask.bits.value);
    try std.testing.expectEqual(@as(u64, 0x2A), odd_mask.bits.mask);

    const slot = AbsVal.TOP.bitAnd(AbsVal.constVal(1));
    const ch = AbsVal.fromInterval(Interval.range(0, 31));
    const packed_idx = slot.bitShl(AbsVal.constVal(5)).bitOr(ch);
    try std.testing.expectEqual(Interval.range(0, 63), packed_idx.iv);

    const ref = root.refineCmp(.ne, AbsVal.fromInterval(Interval.range(0, 10)), AbsVal.constVal(0), true);
    try std.testing.expectEqual(Interval.range(1, 10), ref.lhs.iv);
}

test "10 safe real-Slab actions pass via verifySource and verifyModule with 100% BCE/div/overflow proof" {
    const gpa = std.testing.allocator;
    const safe_programs = [_]struct {
        name: []const u8,
        src: []const u8,
        min_bce: u32,
        min_div: u32,
        min_ovf: u32,
    }{
        // 1. Ring-buffer telemetry read: `(head + i) & 63` with unconstrained `head: i64`
        .{ .name = "ring_buffer_read", .min_bce = 1, .min_div = 0, .min_ovf = 0, .src =
            \\hull Telemetry[64, ring] { sample: [64]u16 }
            \\action ring_read(t: Telemetry, head: i64) effects pure {
            \\  let mut acc = 0
            \\  for i in 0..16 {
            \\    let idx = (head + i) & 63
            \\    acc += t.sample[idx]
            \\  }
            \\  return acc
            \\}
        },
        // 2. Ring-buffer modulo write: `requires head >= 0`, `rem(head + off, 128)` + `clamp` -> `u16`
        .{ .name = "ring_buffer_modulo_write", .min_bce = 1, .min_div = 1, .min_ovf = 1, .src =
            \\hull RingOut[128, ring] { val: [128]u16 }
            \\action ring_write(r: mut RingOut, head: i64, raw: i64) requires head >= 0 effects pure {
            \\  for off in 0..8 {
            \\    let idx = (head + off) % 128
            \\    r.val[idx] = clamp(raw, 0, 65535)
            \\  }
            \\}
        },
        // 3. Clamped autopilot rudder `-30..30` -> LUT `[0, 60]` + `u16` store + `ensures`
        .{ .name = "rudder_clamp_lut", .min_bce = 1, .min_div = 0, .min_ovf = 1, .src =
            \\hull RudderLut[61] { torque: [61]u8 }
            \\action rudder_torque(lut: RudderLut, raw_cmd: i64) ensures result >= 0 and result <= 25500 effects pure {
            \\  let rudder = clamp(raw_cmd, -30, 30)
            \\  let idx = rudder + 30
            \\  let out = u16(lut.torque[idx] * 100)
            \\  return out
            \\}
        },
        // 4. Clamped sail trim `10..85` -> guarded non-literal div + polar LUT `[0, 75]`
        .{ .name = "sail_trim_aero", .min_bce = 1, .min_div = 1, .min_ovf = 0, .src =
            \\hull SailPolar[76] { lift: [76]u8 }
            \\action sail_aero(p: SailPolar, raw_trim: i64, wind_kn: u8) requires wind_kn <= 50 ensures result >= 0 and result <= 755 effects pure {
            \\  let trim = clamp(raw_trim, 10, 85)
            \\  let idx = trim - 10
            \\  let ratio = (wind_kn * 100) / trim
            \\  return ratio + p.lift[idx]
            \\}
        },
        // 5. `for i in 0..64` SoA hull pressure scan across 3 columns + `u16` store
        .{ .name = "soa_hull_pressure_scan", .min_bce = 3, .min_div = 0, .min_ovf = 1, .src =
            \\hull Hull[64] {
            \\  x: [64]i16
            \\  y: [64]i16
            \\  pressure: [64]u16
            \\}
            \\action scan_hull(h: mut Hull) effects pure {
            \\  for i in 0..64 {
            \\    let p = clamp(h.x[i] + h.y[i], 0, 200)
            \\    h.pressure[i] = p * 250
            \\  }
            \\}
        },
        // 6. `while i < 64` SoA velocity integration proving widening + narrowing (`result == 64`)
        .{ .name = "while_soa_integrate", .min_bce = 4, .min_div = 0, .min_ovf = 2, .src =
            \\hull Vel[64] { vx: [64]i16, vy: [64]i16 }
            \\action integrate(v: mut Vel) ensures result == 64 effects pure {
            \\  let mut i = 0
            \\  while i < 64 {
            \\    let nx = clamp(v.vx[i], -1000, 1000) + 1
            \\    let ny = clamp(v.vy[i], -1000, 1000) + 1
            \\    v.vx[i] = nx
            \\    v.vy[i] = ny
            \\    i += 1
            \\  }
            \\  return i
            \\}
        },
        // 7. Weighted wind average: `requires sample_count >= 1 and sample_count <= 64` + guarded div
        .{ .name = "weighted_wind_avg", .min_bce = 1, .min_div = 1, .min_ovf = 1, .src =
            \\hull Wind[64] { sample: [64]i16 }
            \\action wind_avg(w: Wind, sample_count: i64, raw_acc: i64) requires sample_count >= 1 and sample_count <= 64 effects pure {
            \\  for i in 0..64 {
            \\    if i < sample_count {
            \\      let _s = w.sample[i]
            \\    }
            \\  }
            \\  let acc = clamp(raw_acc, -10000, 10000)
            \\  let avg = i16(acc / sample_count)
            \\  return avg
            \\}
        },
        // 8. Guarded waypoint lookup: `if idx >= 0 and idx < 32` + nested `if speed > 0`
        .{ .name = "guarded_waypoint_lookup", .min_bce = 1, .min_div = 1, .min_ovf = 0, .src =
            \\hull Waypoints[32] { dist: [32]u16 }
            \\action waypoint_eta(wp: Waypoints, idx: i64, speed: i64) effects pure {
            \\  let mut eta = 0
            \\  if idx >= 0 and idx < 32 {
            \\    if speed > 0 {
            \\      eta = wp.dist[idx] / speed
            \\    }
            \\  }
            \\  return eta
            \\}
        },
        // 9. Bilge sensor 12-bit ADC calibration: `raw >> 6 ∈ [0, 63]` + `u16` store + guarded div
        .{ .name = "bilge_sensor_adc", .min_bce = 1, .min_div = 1, .min_ovf = 1, .src =
            \\hull AdcCal[64] { offset: [64]u8 }
            \\action calibrate_adc(cal: AdcCal, adc: i64, cal_gain: i64) effects pure {
            \\  let raw = clamp(adc, 0, 4095)
            \\  let gain = clamp(cal_gain, 1, 15)
            \\  let bucket = raw >> 6
            \\  let mv = u16(raw * gain + cal.offset[bucket])
            \\  return mv / gain
            \\}
        },
        // 10. Double-buffered telemetry frame: `slot = frame_id & 1`, `(slot << 5) | ch ∈ [0, 63]`
        .{ .name = "double_buffer_telemetry", .min_bce = 1, .min_div = 1, .min_ovf = 2, .src =
            \\hull FrameBuf[64] { ch_val: [64]u8 }
            \\action write_frame(fb: mut FrameBuf, frame_id: i64, dt_ms: u16) requires dt_ms <= 1000 effects pure {
            \\  let slot = frame_id & 1
            \\  for ch in 0..32 {
            \\    let idx = (slot << 5) | ch
            \\    fb.ch_val[idx] = u8(ch)
            \\  }
            \\  let mut rate = 0
            \\  if dt_ms != 0 {
            \\    rate = u16(1000 / dt_ms)
            \\  }
            \\  return rate
            \\}
        },
    };

    var total_bce: u32 = 0;
    for (safe_programs) |tc| {
        var rep_src = try root.verifySource(gpa, tc.src);
        defer rep_src.deinit(gpa);
        var rep_mod = try verifyViaModule(gpa, tc.src);
        defer rep_mod.deinit(gpa);

        for ([_]*const root.ProofReport{ &rep_src, &rep_mod }) |rep| {
            try std.testing.expect(rep.isAllSafe());
            try std.testing.expectEqual(@as(usize, 1), rep.actions.items.len);
            const ap = rep.actions.items[0];
            try std.testing.expect(ap.proven_safe);
            try std.testing.expect(ap.bounds_checks_eliminated >= tc.min_bce);
            try std.testing.expect(ap.div_checks_eliminated >= tc.min_div);
            try std.testing.expect(ap.overflow_checks_eliminated >= tc.min_ovf);
            for (rep.bce_sites.items) |site| try std.testing.expect(site.in_bounds);
        }
        total_bce += rep_mod.actions.items[0].bounds_checks_eliminated;
    }
    try std.testing.expect(total_bce >= 15);
}

test "6 unsafe real-Slab counterexamples caught via verifySource and verifyModule" {
    const gpa = std.testing.allocator;
    const unsafe_cases = [_]struct {
        code: []const u8,
        ce_substr: []const u8,
        src: []const u8,
    }{
        // U1: OOB index `[-1, 64]` on `Ring[64]`
        .{ .code = "E_PROVER_OOB", .ce_substr = "index [-1, 64] exceeds [0, 63]", .src =
            \\hull Ring[64] { val: [64]u16 }
            \\action bad_idx(r: Ring, idx: i64) requires idx >= -1 and idx <= 64 effects pure {
            \\  return r.val[idx]
            \\}
        },
        // U2: Signed divisor `[-2, 5]` contains 0
        .{ .code = "E_PROVER_DIV_ZERO", .ce_substr = "divisor [-2, 5] contains 0", .src =
            \\action bad_div(denom: i64) requires denom >= -2 and denom <= 5 effects pure {
            \\  return 1000 / denom
            \\}
        },
        // U3: `u16` store overflow `[0, 70000]` exceeds `[0, 65535]`
        .{ .code = "E_PROVER_OVERFLOW", .ce_substr = "u16 overflow [0, 70000] exceeds [0, 65535]", .src =
            \\hull Packet[4] { bytes: [4]u16 }
            \\action bad_u16(p: mut Packet, count: u16) requires count <= 700 effects pure {
            \\  p.bytes[0] = count * 100
            \\}
        },
        // U4: Classic `while i <= 64` off-by-one `[0, 64]` exceeds `[0, 63]`
        .{ .code = "E_PROVER_OOB", .ce_substr = "index [0, 64] exceeds [0, 63]", .src =
            \\hull Buf[64] { data: [64]u8 }
            \\action bad_while(b: mut Buf) effects pure {
            \\  let mut i = 0
            \\  while i <= 64 {
            \\    b.data[i] = 0
            \\    i += 1
            \\  }
            \\}
        },
        // U5: Unclamped rudder `[-45, 45]` -> LUT index `[-15, 75]` exceeds `[0, 60]`
        .{ .code = "E_PROVER_OOB", .ce_substr = "index [-15, 75] exceeds [0, 60]", .src =
            \\hull RudderLut[61] { torque: [61]u8 }
            \\action bad_rudder(lut: RudderLut, cmd: i64) requires cmd >= -45 and cmd <= 45 effects pure {
            \\  return lut.torque[cmd + 30]
            \\}
        },
        // U6: Non-literal modulo by `[0, 16]` contains 0
        .{ .code = "E_PROVER_DIV_ZERO", .ce_substr = "divisor [0, 16] contains 0", .src =
            \\action bad_mod(key: u32, buckets: u8) requires buckets <= 16 effects pure {
            \\  return key % buckets
            \\}
        },
    };

    for (unsafe_cases) |tc| {
        var rep_src = try root.verifySource(gpa, tc.src);
        defer rep_src.deinit(gpa);
        var rep_mod = try verifyViaModule(gpa, tc.src);
        defer rep_mod.deinit(gpa);
        for ([_]*const root.ProofReport{ &rep_src, &rep_mod }) |rep| {
            try std.testing.expect(!rep.isAllSafe());
            try std.testing.expect(rep.hasCode(tc.code));
            try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[0].counterexample, tc.ce_substr) != null);
            try std.testing.expect(rep.diagnostics.items[0].line >= 2);
        }
    }
}

test "divergent while loop terminates cleanly and early-return guard refines post-if" {
    const gpa = std.testing.allocator;
    const div_src =
        \\action divergent() effects pure {
        \\  let mut i = 0
        \\  while i >= 0 {
        \\    i += 1
        \\  }
        \\  return i
        \\}
    ;
    var r_div = try verifyViaModule(gpa, div_src);
    defer r_div.deinit(gpa);
    try std.testing.expect(r_div.isAllSafe());
    try std.testing.expect(r_div.actions.items[0].widen_iterations <= 4);

    // Order-independent conjunction `idx < n and n <= 64` + early-return guard `if idx < 0 { return 0 }`
    const guard_src =
        \\hull Arr[64] { val: [64]u8 }
        \\action guarded(a: Arr, idx: i64, n: i64) requires idx < n and n <= 64 effects pure {
        \\  if idx < 0 {
        \\    return 0
        \\  }
        \\  return a.val[idx]
        \\}
    ;
    var r_guard = try verifyViaModule(gpa, guard_src);
    defer r_guard.deinit(gpa);
    try std.testing.expect(r_guard.isAllSafe());
    try std.testing.expectEqual(@as(u32, 1), r_guard.actions.items[0].bounds_checks_eliminated);
    try std.testing.expect(r_guard.bce_sites.items[0].in_bounds);
}

test "locked Slab boolean grammar: accepts and/or/not, never accepts &&/||/!" {
    const gpa = std.testing.allocator;
    const valid_src =
        \\hull Buf[64] { val: [64]u8 }
        \\action ok_or_not(b: Buf, idx: i64) effects pure {
        \\  if not (idx < 0 or idx >= 64) {
        \\    return b.val[idx]
        \\  }
        \\  return 0
        \\}
    ;
    var r_ok = try verifyViaModule(gpa, valid_src);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isAllSafe());
    try std.testing.expectEqual(@as(u32, 1), r_ok.actions.items[0].bounds_checks_eliminated);

    // Foreign JS/C operators `&&`, `||`, `!` must NEVER be treated as boolean guards!
    const bad_ops = [_][]const u8{
        "hull Buf[64] { val: [64]u8 }\naction bad_and(b: Buf, idx: i64) effects pure {\n  if idx >= 0 && idx < 64 { return b.val[idx] }\n  return 0\n}\n",
        "hull Buf[64] { val: [64]u8 }\naction bad_or(b: Buf, idx: i64) effects pure {\n  if idx < 0 || idx >= 64 { return 0 }\n  return b.val[idx]\n}\n",
        "hull Buf[64] { val: [64]u8 }\naction bad_bang(b: Buf, idx: i64) effects pure {\n  if !(idx < 0 or idx >= 64) { return b.val[idx] }\n  return 0\n}\n",
    };
    for (bad_ops) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expect(unit.parse.diagnostics.items.len > 0);
        var ir_mod = try slab_ir.lower(gpa, src, &unit);
        defer ir_mod.deinit(gpa);
        var rep = try root.verifyModule(gpa, src, &unit, &ir_mod);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.hasCode("E_PROVER_OOB"));
    }
}

test "column overflow checks across u8, i8, i16, u32 and literal div-zero handoff" {
    const gpa = std.testing.allocator;
    const ovf_src =
        \\hull Cols[4] {
        \\  a: [4]u8
        \\  b: [4]i8
        \\  c: [4]i16
        \\  d: [4]u32
        \\}
        \\action overflow_all(t: mut Cols, x: i64) requires x >= -200 and x <= 40000 effects pure {
        \\  t.a[0] = x
        \\  t.b[1] = x
        \\  t.c[2] = x
        \\  t.d[3] = x
        \\}
    ;
    var rep = try verifyViaModule(gpa, ovf_src);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), rep.diagnostics.items.len);
    for (rep.diagnostics.items) |d| try std.testing.expectEqualStrings("E_PROVER_OVERFLOW", d.code);

    const lit_zero = "action z(x: i32) effects pure { return x / 0 }";
    var r_skip = try root.verifySource(gpa, lit_zero);
    defer r_skip.deinit(gpa);
    try std.testing.expect(r_skip.isAllSafe());

    var r_strict = try root.verifySourceWithOptions(gpa, lit_zero, .{ .skip_literal_div_zero = false });
    defer r_strict.deinit(gpa);
    try std.testing.expect(r_strict.hasCode("E_PROVER_DIV_ZERO"));
}
