//! Tests for the unrolling of constant-range `for` loops in `@compute fn` bodies.

const std = @import("std");
const harness = @import("tests_compute_fn.zig");
const unroll = @import("wgsl_unroll.zig");

const gpa = std.testing.allocator;

/// Compiles `body` as a kernel and checks that its WGSL statements are exactly `want`.
fn expectBody(body: []const u8, want: []const u8) !void {
    const text = try kernelText(body);
    defer gpa.free(text);
    try std.testing.expectEqualStrings(want, text);
}

fn expectCount(text: []const u8, needle: []const u8, want: usize) !void {
    const got = std.mem.count(u8, text, needle);
    if (got == want) return;
    std.debug.print("{d} (want {d}) of `{s}` in:\n{s}\n", .{ got, want, needle, text });
    return error.WrongCount;
}

/// The caller owns the result: the kernel statements after `let i`, without the closing brace.
fn kernelText(body: []const u8) ![]u8 {
    const src = try std.fmt.allocPrint(gpa,
        \\hull Cells[64] {{ x: [64]f32, n: [64]i32 }}
        \\@compute fn k(i: u32, c: mut Cells) {{
        \\{s}
        \\}}
        \\
    , .{body});
    defer gpa.free(src);
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const wgsl = prog.compute_wgsl.?;
    const head = "  let i: u32 = _hull_gid.x;\n";
    const start = std.mem.indexOf(u8, wgsl, head).? + head.len;
    const end = std.mem.indexOfPos(u8, wgsl, start, "\n}\n").? + 1;
    return gpa.dupe(u8, wgsl[start..end]);
}

test "a short constant range becomes one block per pass, in order" {
    try expectBody("for j in -1..2 { c.n[i] += j }",
        \\  { var j: i32 = -1; {
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\  { var j: i32 = 0; {
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\  { var j: i32 = 1; {
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\
    );
    try expectBody("for j in 3..=3 { c.n[i] += j }",
        \\  { var j: i32 = 3; {
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\
    );
}

test "a constant range longer than 32 passes keeps its original loop" {
    const text = try kernelText("for j in 0..c.cap { c.n[i] += j }\nfor q in 5..=39 { c.n[i] += q }\nfor r in 0..33 { c.n[i] += r }");
    defer gpa.free(text);
    try expectCount(text, "for (", 3);
    try expectCount(text, "for (var j: i32 = 0; j < 64; j += 1) {", 1);
    try expectCount(text, "for (var q: i32 = 5; q <= 39; q += 1) {", 1);
    try expectCount(text, "for (var r: i32 = 0; r < 33; r += 1) {", 1);
    try expectCount(text, "_hull_", 0);
}

test "nested loops share the size limit and a large body stays a loop" {
    const nested = try kernelText("for a in 0..3 { for b in 0..3 { for d in 0..3 { c.n[i] += a * b * d } } }");
    defer gpa.free(nested);
    try expectCount(nested, "for (", 0);
    try expectCount(nested, "+= a * b * d;", 27);

    // 32 * 32 copies do not fit. The inner loop disappears and the outer loop keeps its form.
    const wide = try kernelText("for a in 0..32 { for b in 0..32 { c.n[i] += a * b } }");
    defer gpa.free(wide);
    try expectCount(wide, "for (var a: i32 = 0; a < 32; a += 1) {", 1);
    try expectCount(wide, "+= a * b;", 32);

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    try body.appendSlice(gpa, "for j in 0..4 {\n");
    for (0..200) |_| try body.appendSlice(gpa, "  c.n[i] = c.n[i] ^ j\n");
    try body.appendSlice(gpa, "}");
    const large = try kernelText(body.items);
    defer gpa.free(large);
    try expectCount(large, "for (var j: i32 = 0; j < 4; j += 1) {", 1);
}

test "loops that a copy cannot replace keep their text" {
    const Case = struct { body: []const u8, loop: []const u8 };
    for ([_]Case{
        .{ .body = "for j in 0..4 { if j == 2 { break }\n c.n[i] += j }", .loop = "for (var j: i32 = 0; j < 4; j += 1) {" },
        .{ .body = "for j in 0..4 { if j == 2 { continue }\n c.n[i] += j }", .loop = "for (var j: i32 = 0; j < 4; j += 1) {" },
        .{ .body = "for j in 0..4 { c.n[i] += j\n return }", .loop = "for (var j: i32 = 0; j < 4; j += 1) {" },
        .{ .body = "for j in 0..4 { let mut k = j\n if k > 1 { j = j + k }\n c.n[i] += j }", .loop = "for (var j: i32 = 0; j < 4; j += 1) {" },
        .{ .body = "for j in 0..4 { j += 1\n c.n[i] += j }", .loop = "for (var j: i32 = 0; j < 4; j += 1) {" },
        .{ .body = "for j in 4..4 { c.n[i] += j }", .loop = "for (var j: i32 = 4; j < 4; j += 1) {" },
        .{ .body = "for j in 4..2 { c.n[i] += j }", .loop = "for (var j: i32 = 4; j < 2; j += 1) {" },
        .{ .body = "for j in 2147483646..=2147483647 { c.n[i] += j }", .loop = "for (var j: i32 = 2147483646; j <= 2147483647; j += 1) {" },
        .{ .body = "for j in 0..c.len { c.n[i] += j }", .loop = "for (var j: i32 = 0; j < i32(_tbl_Cells._len); j += 1) {" },
    }) |case| {
        const text = try kernelText(case.body);
        defer gpa.free(text);
        try expectCount(text, case.loop, 1);
        try expectCount(text, "{ var j: i32 =", 0);
    }
}

test "an exit affects only the loop that it targets" {
    const inner = try kernelText("for a in 0..2 { for b in 0..9 { if b == a { break }\n c.n[i] += b } }");
    defer gpa.free(inner);
    try expectCount(inner, "{ var a: i32 =", 2);
    try expectCount(inner, "for (var b: i32 = 0; b < 9; b += 1) {", 2);

    // The `break` of the outer loop does not keep an inner loop that follows it.
    const outer = try kernelText("for a in 0..2 { if a == c.n[i] { break }\n for b in 0..3 { c.n[i] += b } }");
    defer gpa.free(outer);
    try expectCount(outer, "for (", 1);
    try expectCount(outer, "for (var a: i32 = 0; a < 2; a += 1) {", 1);
    try expectCount(outer, "{ var b: i32 =", 3);

    const ret = try kernelText("for a in 0..2 { if a == c.n[i] { return }\n c.n[i] += a }");
    defer gpa.free(ret);
    try expectCount(ret, "for (", 0);
    try expectCount(ret, "return;", 2);
}

test "a `@shared fn` keeps its loops" {
    var prog = try harness.compileSrc(gpa,
        \\hull Cells[64] { x: [64]f32 }
        \\@shared fn sum(s: f32) -> f32 {
        \\  let mut t = 0.0
        \\  for o in 0..4 { t += s * f32(o) }
        \\  return t
        \\}
        \\@compute fn k(i: u32, c: mut Cells) { for j in 0..2 { c.x[i] += sum(f32(j)) } }
        \\
    );
    defer prog.deinit(gpa);
    try expectCount(prog.compute_wgsl.?, "for (var o: i32 = 0; o < 4; o += 1) {", 1);
    try expectCount(prog.compute_wgsl.?, "+= sum(f32(j));", 2);
}

test "a guarded index or divisor sees a variable, not a literal that naga checks without the guard" {
    // naga evaluates `let j: i32 = -1;` at each use, so it rejects `n[j]` and `100 / j` in dead code.
    for ([_][]const u8{
        "for j in -1..2 { if j >= 0 { c.n[i] += c.n[j] } }",
        "for j in 50..70 { if j < 64 { c.n[i] += c.n[j] } }",
        "for j in 0..4 { if j != 0 { c.n[i] += 100 / j } }",
        "for j in 0..4 { if j != 0 { c.n[i] /= j } }",
        "for j in -2..3 { if j != 0 { c.n[i] += i32(i) % j } }",
    }) |body| {
        const text = try kernelText(body);
        defer gpa.free(text);
        try std.testing.expect(std.mem.count(u8, text, "{ var j: i32 = ") > 1);
        try expectCount(text, "let j", 0);
    }
}

test "a body can declare a local with the name of the loop variable" {
    try expectBody("for j in 0..2 { let mut j\n c.n[i] += j }",
        \\  { var j: i32 = 0; {
        \\    var j: i32 = i32();
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\  { var j: i32 = 1; {
        \\    var j: i32 = i32();
        \\    _tbl_Cells.n[i] += j;
        \\  } }
        \\
    );
    // An assignment to the new local, or to a column with the same name, does not change the loop.
    for ([_][]const u8{
        "for j in 0..4 { let j\n c.n[i] += j }",
        "for j in 0..4 { let j = j + 7\n c.n[i] += j }",
        "for j in 0..4 { let mut j: i32 = 7\n j += 1\n c.n[i] += j }",
        "for n in 0..4 { c.n[i] += n }",
    }) |body| {
        const text = try kernelText(body);
        defer gpa.free(text);
        try expectCount(text, "for (", 0);
        try expectCount(text, "_tbl_Cells.n[i] += ", 4);
    }
    // The assignment in the inner block targets the loop variable, also when a hidden name follows.
    const assigned = try kernelText("for j in 0..4 { if j == 1 { j = j + 1 }\n let mut j = 5\n j += 1\n c.n[i] += j }");
    defer gpa.free(assigned);
    try expectCount(assigned, "for (var j: i32 = 0; j < 4; j += 1) {", 1);
}

test "ranges with more passes than the i32 maximum do not overflow" {
    const Case = struct { range: []const u8, loop: []const u8, copies: []const []const u8 };
    for ([_]Case{
        .{ .range = "-2000000000..2000000000", .loop = "for (var j: i32 = -2000000000; j < 2000000000; j += 1) {", .copies = &.{} },
        .{ .range = "-2147483648..2147483647", .loop = "for (var j: i32 = -2147483648; j < 2147483647; j += 1) {", .copies = &.{} },
        .{ .range = "-2147483648..=-2147483647", .loop = "", .copies = &.{ "var j: i32 = -2147483648;", "var j: i32 = -2147483647;" } },
    }) |case| {
        const body = try std.fmt.allocPrint(gpa, "for j in {s} {{ if j > -1999999990 {{ return }}\n c.n[i] += j }}", .{case.range});
        defer gpa.free(body);
        const text = try kernelText(body);
        defer gpa.free(text);
        if (case.loop.len > 0) try expectCount(text, case.loop, 1) else try expectCount(text, "for (", 0);
        for (case.copies) |copy| try expectCount(text, copy, 1);
        try expectCount(text, "var j: i32 = 2147483647;", 0);
    }
}

test "the text that replaces one loop is never larger than the limit" {
    var most: usize = 0;
    for ([_]u32{ 4, 16, 32 }) |trips| {
        var lines: usize = 1;
        while (lines < 80) : (lines += 3) {
            var body: std.ArrayList(u8) = .empty;
            defer body.deinit(gpa);
            try body.print(gpa, "for j in 0..{d} {{\n", .{trips});
            for (0..lines) |k| try body.print(gpa, "  c.n[i] = c.n[i] ^ (j * {d})\n", .{1000 + k});
            try body.appendSlice(gpa, "}");
            const text = try kernelText(body.items);
            defer gpa.free(text);
            if (std.mem.indexOf(u8, text, "{ var j: i32 = ") == null) continue;
            most = @max(most, text.len);
            try std.testing.expect(text.len <= unroll.MAX_COPY_BYTES);
        }
    }
    try std.testing.expect(most > unroll.MAX_COPY_BYTES * 9 / 10);
}

const NOISE =
    \\@shared fn grad(x: f32, y: f32, z: f32) -> f32 {
    \\  let a = fract(sin(x * 12.9898 + y * 78.233 + z * 37.719) * 43758.5453)
    \\  let b = fract(sin(x * 39.346 + y * 11.135 + z * 83.155) * 24634.6345)
    \\  return a * b
    \\}
    \\@shared fn noise(x: f32, y: f32, z: f32) -> f32 {
    \\  let fx = fract(x)
    \\  let fy = fract(y)
    \\  let fz = fract(z)
    \\  let ix = floor(x)
    \\  let iy = floor(y)
    \\  let iz = floor(z)
    \\  let a = mix(grad(ix, iy, iz), grad(ix + 1.0, iy, iz), fx)
    \\  let b = mix(grad(ix, iy + 1.0, iz), grad(ix + 1.0, iy + 1.0, iz), fx)
    \\  let c = mix(grad(ix, iy, iz + 1.0), grad(ix + 1.0, iy, iz + 1.0), fx)
    \\  let d = mix(grad(ix, iy + 1.0, iz + 1.0), grad(ix + 1.0, iy + 1.0, iz + 1.0), fx)
    \\  return mix(mix(a, b, fy), mix(c, d, fy), fz)
    \\}
    \\@shared fn fbm(x: f32, y: f32) -> f32 { return noise(x, y, 0.1) + noise(x * 2.0, y * 2.0, 0.2) + noise(x * 4.0, y * 4.0, 0.3) + noise(x * 8.0, y * 8.0, 0.4) }
    \\
;

/// Compiles `body` as a kernel after the `helpers` and returns its text. The caller owns the result.
fn helperKernelText(helpers: []const u8, body: []const u8) ![]u8 {
    const src = try std.fmt.allocPrint(gpa, "hull Cells[64] {{ x: [64]f32 }}\n{s}@compute fn k(i: u32, c: mut Cells) {{\n{s}\n}}\n", .{ helpers, body });
    defer gpa.free(src);
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const wgsl = prog.compute_wgsl.?;
    return gpa.dupe(u8, wgsl[std.mem.indexOf(u8, wgsl, "\nfn k(").?..]);
}

test "copies are charged for the text of the helpers that they call, also through other helpers" {
    const small = try helperKernelText(NOISE, "for b in 0..32 { c.x[i] += noise(c.x[i], f32(b), 0.5) }");
    defer gpa.free(small);
    try expectCount(small, "for (", 0);
    try expectCount(small, "noise(", 32);

    // One `fbm` call inlines 4 `noise` and 32 `grad` calls, so no loop gets a copy.
    const large = try helperKernelText(NOISE, "for a in 0..4 { for b in 0..32 { c.x[i] += fbm(c.x[i], f32(b)) } }");
    defer gpa.free(large);
    try expectCount(large, "for (var a: i32 = 0; a < 4; a += 1) {", 1);
    try expectCount(large, "for (var b: i32 = 0; b < 32; b += 1) {", 1);
    try expectCount(large, "fbm(", 1);

    // The copies of an inner loop count for the outer loop.
    const nested = try helperKernelText(NOISE, "for a in 0..4 { for b in 0..16 { c.x[i] += noise(f32(a), f32(b), 0.5) } }");
    defer gpa.free(nested);
    try expectCount(nested, "for (var a: i32 = 0; a < 4; a += 1) {", 1);
    try expectCount(nested, "noise(", 16);
}

test "an outer loop that keeps an inner loop counts helper text against 8 KB" {
    const small = try helperKernelText("@shared fn h(x: f32) -> f32 { return x * 0.5 }\n", "for a in 0..4 { for b in 0..64 { c.x[i] += h(f32(a + b)) } }");
    defer gpa.free(small);
    try expectCount(small, "{ var a: i32 = ", 4);
    try expectCount(small, "for (var b: i32 = 0; b < 64; b += 1) {", 4);

    // With `noise`, 4 copies of a body that still contains a loop exceed 8 KB of helper text, so the outer loop stays.
    const large = try helperKernelText(NOISE, "for a in 0..4 { for b in 0..64 { c.x[i] += noise(f32(a), f32(b), 0.5) } }");
    defer gpa.free(large);
    try expectCount(large, "for (var a: i32 = 0; a < 4; a += 1) {", 1);
    try expectCount(large, "for (var b: i32 = 0; b < 64; b += 1) {", 1);
    try expectCount(large, "noise(", 1);
}

test "the helper charge saturates for a chain that doubles at each level" {
    var helpers: std.ArrayList(u8) = .empty;
    defer helpers.deinit(gpa);
    try helpers.appendSlice(gpa, "@shared fn h0(x: f32) -> f32 { return x + 1.0 }\n");
    for (1..80) |k| try helpers.print(gpa, "@shared fn h{d}(x: f32) -> f32 {{ return h{d}(x) + h{d}(x + 1.0) }}\n", .{ k, k - 1, k - 1 });
    const text = try helperKernelText(helpers.items, "for a in 0..2 { for b in 0..2 { c.x[i] += h79(f32(b)) } }");
    defer gpa.free(text);
    try expectCount(text, "for (", 2);
    try expectCount(text, "h79(", 1);
}

test "for loops emit u32 counters for explicit u32 bounds or u32-only non-negative constant ranges without breaking i32 loops" {
    const src =
        \\gpu hull Buf[64] { a: [64]u32, s: [64]i32 }
        \\@compute(64)
        \\fn k(@builtin(local_invocation_index) lid: u32, b: mut Buf) {
        \\  let mut acc: u32 = 0u
        \\  for idx in 0..32 {
        \\    acc += b.a[u32(idx)] + u32(idx)
        \\  }
        \\  for k2 in 0u..16u {
        \\    acc += b.a[k2]
        \\  }
        \\  let mut signed_acc: i32 = 0
        \\  for m in -2..16 {
        \\    signed_acc += m
        \\  }
        \\  for mixed in 0..16 {
        \\    signed_acc += mixed - 1
        \\  }
        \\  b.a[lid] = acc
        \\  b.s[lid] = signed_acc
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;
    try expectCount(cw, "for (var idx: u32 = 0u; idx < 32u; idx += 1u) {", 1);
    try expectCount(cw, "for (var k2: u32 = 0u; k2 < 16u; k2 += 1u) {", 1);
    try expectCount(cw, "u32(idx)", 0);
    try expectCount(cw, "for (var m: i32 = -2; m < 16; m += 1) {", 1);
    try expectCount(cw, "for (var mixed: i32 = 0; mixed < 16; mixed += 1) {", 1);
}

test "@builtin compute kernels unroll barrier-free, subgroup-free inner loops <= 8 trips and never unroll sync or >8-trip loops" {
    const src =
        \\gpu hull Data[64] { v: [64]Vec4h, out: [64]f32 }
        \\@workgroup hull Scratch { buf: [64]f32 }
        \\@shared fn pure_fn(x: f32) -> f32 { return x * 2.0 + 1.0 }
        \\@gpu_fn fn sync_helper() { workgroup_barrier() }
        \\@gpu_fn fn sg_helper(x: f32) -> f32 { return subgroup_add(x) }
        \\@compute(64)
        \\fn k(@builtin(local_invocation_index) lid: u32, d: mut Data, wg: mut Scratch) {
        \\  let mut acc: Vec4h
        \\  let v = d.v[lid]
        \\  // 1. Safe leaf barrier-free, subgroup-free, call-free inner loop (4 <= 8 trips) -> unrolls with u32!
        \\  for c in 0..4 {
        \\    acc[u32(c)] = v[u32(c)]
        \\  }
        \\  // 2. Direct workgroup_barrier inside 4-trip loop -> MUST NOT unroll!
        \\  for b1 in 0..4 {
        \\    wg.buf[lid] = f32(acc[u32(b1)])
        \\    workgroup_barrier()
        \\  }
        \\  // 3. Direct storage_barrier inside 2-trip loop -> MUST NOT unroll!
        \\  for b2 in 0..2 {
        \\    d.out[lid] = wg.buf[lid] + f32(u32(b2))
        \\    storage_barrier()
        \\  }
        \\  // 4. Direct subgroup_add inside 4-trip loop -> MUST NOT unroll!
        \\  let mut sg_tot: f32 = 0.0
        \\  for b3 in 0..4 {
        \\    sg_tot += subgroup_add(f32(acc[u32(b3)]))
        \\  }
        \\  // 5. Transitive @gpu_fn barrier & subgroup ops -> MUST NOT unroll!
        \\  for b4 in 0..2 {
        \\    sync_helper()
        \\    sg_tot += f32(u32(b4))
        \\  }
        \\  for b5 in 0..2 {
        \\    sg_tot += sg_helper(f32(u32(b5)))
        \\  }
        \\  // 6. > 8 trips -> MUST NOT unroll in @builtin kernel!
        \\  for long_i in 0..16 {
        \\    sg_tot += wg.buf[u32(long_i)]
        \\  }
        \\  // 7. Nested short loops: ONLY innermost leaf loop unrolls; outer loop does NOT cascade-unroll!
        \\  for outer in 0u..4u {
        \\    for inner in 0u..4u {
        \\      sg_tot += wg.buf[outer * 4u + inner]
        \\    }
        \\  }
        \\  // 8. Loop calling a helper function -> MUST NOT unroll in @builtin kernel (avoids code bloat)!
        \\  for call_i in 0u..4u {
        \\    sg_tot += pure_fn(wg.buf[call_i])
        \\  }
        \\  d.out[lid] = sg_tot
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;

    // Safe leaf inner loops `c` and `inner` unrolled into 4 u32 blocks, no `for (var c:` or `for (var inner:` left!
    try expectCount(cw, "for (var c:", 0);
    try expectCount(cw, "{ var c: u32 = 0u; {", 1);
    try expectCount(cw, "{ var c: u32 = 3u; {", 1);
    try expectCount(cw, "u32(c)", 0);
    try expectCount(cw, "for (var inner:", 0);
    try expectCount(cw, "{ var inner: u32 = 0u; {", 1);
    try expectCount(cw, "{ var inner: u32 = 3u; {", 1);

    // Every unsafe / >8-trip / non-leaf / helper-calling loop stays a `for` loop!
    try expectCount(cw, "for (var b1: u32 = 0u; b1 < 4u; b1 += 1u) {", 1);
    try expectCount(cw, "for (var b2: u32 = 0u; b2 < 2u; b2 += 1u) {", 1);
    try expectCount(cw, "for (var b3: u32 = 0u; b3 < 4u; b3 += 1u) {", 1);
    try expectCount(cw, "for (var b4: u32 = 0u; b4 < 2u; b4 += 1u) {", 1);
    try expectCount(cw, "for (var b5: u32 = 0u; b5 < 2u; b5 += 1u) {", 1);
    try expectCount(cw, "for (var long_i: u32 = 0u; long_i < 16u; long_i += 1u) {", 1);
    try expectCount(cw, "for (var outer: u32 = 0u; outer < 4u; outer += 1u) {", 1);
    try expectCount(cw, "for (var call_i: u32 = 0u; call_i < 4u; call_i += 1u) {", 1);
}

test "@shared fn u32-bounded loops keep i32 for Wasm parity and @compute accepts folded 0u..(2 + 2) bounds" {
    const src =
        \\hull Cells[64] { a: [64]u32, s: [64]i32 }
        \\@shared fn neg_check(lo: u32, hi: u32) -> i32 {
        \\  for j in lo..hi { if j - 1 < 0 { return 1 } }
        \\  return 0
        \\}
        \\@compute(64)
        \\fn k(@builtin(local_invocation_index) lid: u32, c: mut Cells) {
        \\  let mut acc: u32 = 0u
        \\  for q in 0u..(2 + 2) { acc += c.a[q + 1u] }
        \\  for r in 0u..(8 + 8) { acc += c.a[r] }
        \\  c.a[lid] = acc
        \\  c.s[lid] = neg_check(0u, 4u)
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;
    try expectCount(cw, "for (var j: i32 = i32(lo); j < i32(hi); j += 1) {", 1);
    try expectCount(cw, "{ var q: u32 = 0u; {", 1);
    try expectCount(cw, "{ var q: u32 = 3u; {", 1);
    try expectCount(cw, "for (var r: u32 = 0u; r < 16u; r += 1u) {", 1);
}
