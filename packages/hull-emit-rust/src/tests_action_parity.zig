//! End-to-end Wasm32 vs live `rustc` bit-exact parity tests for `hull-emit-rust` `pub action`
//! lowering (`rust_action.zig` / `rust_action_stmt.zig` / `rust_action_expr.zig`), plus graceful
//! skip verification for web/DOM/effect actions.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const root = @import("root.zig");

fn runCmdCapture(gpa: std.mem.Allocator, argv: []const []const u8, stdin_data: ?[]const u8) ![]u8 {
    var child = std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = if (stdin_data != null) .pipe else .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    errdefer child.kill(std.testing.io);

    if (stdin_data) |data| {
        if (child.stdin) |*sf| {
            var wbuf: [4096]u8 = undefined;
            var w = sf.writer(std.testing.io, &wbuf);
            try w.interface.writeAll(data);
            try w.interface.flush();
            sf.close(std.testing.io);
            child.stdin = null;
        }
    }

    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(gpa);
    if (child.stdout) |*of| {
        var rbuf: [1024]u8 = undefined;
        var r = of.reader(std.testing.io, &rbuf);
        var tmp: [4096]u8 = undefined;
        while (true) {
            const n = r.interface.readSliceShort(&tmp) catch 0;
            if (n == 0) break;
            try out_list.appendSlice(gpa, tmp[0..n]);
        }
    }

    var err_buf: [8192]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("cmd `{s}` failed:\n{s}\n", .{ argv[0], err_buf[0..err_len] });
        return error.CommandFailed;
    }
    return out_list.toOwnedSlice(gpa);
}

test "pub action SoA kernel (f16, bitcast, math, % const, bounded for, packed cols, helpers): bit-exact Wasm == live rustc" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] {
        \\  gain: f32
        \\  modulus: u32
        \\}
        \\
        \\hull Sieve[16] {
        \\  val: [16]f32
        \\  bits: [16]u32
        \\  half_q: [16]u16
        \\  tag: [16]u8
        \\  delta: [16]i16
        \\  pos: [16]Vec3
        \\}
        \\
        \\pub @shared fn mix_idx(idx: u32, salt: u32) -> u32 {
        \\  return hash_u32(idx ^ salt)
        \\}
        \\
        \\fn apply_row(s: mut Sieve, idx: i32, base: f32) -> u32 {
        \\  let m: u32 = if Params.modulus > 0 { Params.modulus } else { 17 }
        \\  let a: u32 = u32(idx)
        \\  let bucket: u32 = (3 * a * a + 5 * a + 1) % m
        \\  let raw: f32 = base + f32(bucket) * 0.125 * Params.gain
        \\  let h: u32 = f32_to_f16(raw)
        \\  let rt: f32 = f16_to_f32(h)
        \\  s.val[idx] = rt
        \\  s.bits[idx] = bitcast_u32(rt) ^ mix_idx(idx, bucket)
        \\  s.half_q[idx] = h
        \\  s.tag[idx] = bucket
        \\  s.delta[idx] = idx - 7
        \\  s.pos[idx].x = rt
        \\  s.pos[idx].y = bitcast_f32(bitcast_u32(rt))
        \\  return bucket
        \\}
        \\
        \\pub action run_sieve(count_in: u32, bias: f32) -> u32 {
        \\  let n: i32 = clamp(i32(count_in), 0, 16)
        \\  Sieve.len = n
        \\  let mut checksum: u32 = 0
        \\  for i in 0..n {
        \\    let b: u32 = apply_row(Sieve, i, bias)
        \\    checksum = wrapping_add(checksum, b ^ Sieve.half_q[i])
        \\  }
        \\  let mut k: i32 = 0
        \\  while k < n {
        \\    if k == 12 {
        \\      break
        \\    }
        \\    checksum = wrapping_add(checksum, Sieve.tag[k])
        \\    k += 1
        \\  }
        \\  return checksum
        \\}
        \\
        \\pub action eval_math_ops(x: f32) -> f32 {
        \\  let a: f32 = exp2(x)
        \\  let b: f32 = log2(a)
        \\  let c: f32 = log(a)
        \\  return tanh(b + c * 0.25)
        \\}
        \\
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try root.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 3), bundle.action_count);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn run_sieve(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn eval_math_ops(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "fn apply_row(") != null);

    var wprog = try emit_wasm.compileProgramWasm(gpa, src, &unit, &ir);
    defer wprog.deinit(gpa);

    var node_script: std.ArrayList(u8) = .empty;
    defer node_script.deinit(gpa);
    try node_script.appendSlice(gpa, wprog.bridge_js);
    try node_script.appendSlice(gpa,
        \\
        \\const prog = createProgram();
        \\const ex = prog.exports;
        \\const mem = prog.memory.buffer;
        \\const f32v = new Float32Array(mem);
        \\const u32v = new Uint32Array(mem);
        \\const u16v = new Uint16Array(mem);
        \\const i16v = new Int16Array(mem);
        \\const u8v = new Uint8Array(mem);
        \\const pTbl = HULL_LAYOUT.tables.Params;
        \\const sTbl = HULL_LAYOUT.tables.Sieve;
        \\f32v[pTbl.columns.gain.offset >> 2] = 1.5;
        \\u32v[pTbl.columns.modulus.offset >> 2] = 17;
        \\const chk = ex.run_sieve(14, 0.75) >>> 0;
        \\const lines = [String(chk), String(u32v[sTbl.baseOffset >> 2] >>> 0)];
        \\for (let i = 0; i < 14; i++) {
        \\  const vbits = u32v[(sTbl.columns.val.offset >> 2) + i] >>> 0;
        \\  const bbits = u32v[(sTbl.columns.bits.offset >> 2) + i] >>> 0;
        \\  const hq = u16v[(sTbl.columns.half_q.offset >> 1) + i];
        \\  const tg = u8v[sTbl.columns.tag.offset + i];
        \\  const dl = i16v[(sTbl.columns.delta.offset >> 1) + i];
        \\  const px = u32v[(sTbl.columns.pos.offset >> 2) + i * 4] >>> 0;
        \\  const py = u32v[(sTbl.columns.pos.offset >> 2) + i * 4 + 1] >>> 0;
        \\  lines.push(`${vbits} ${bbits} ${hq} ${tg} ${dl} ${px} ${py}`);
        \\}
        \\process.stdout.write(lines.join("\n") + "\n");
        \\
    );
    const wasm_out = try runCmdCapture(gpa, &.{ "node", "--input-type=module" }, node_script.items);
    defer gpa.free(wasm_out);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-action-parity-1";
    try cwd.createDirPath(std.testing.io, dir);
    defer cwd.deleteTree(std.testing.io, dir) catch {};

    try cwd.writeFile(std.testing.io, .{ .sub_path = dir ++ "/hull_layout.rs", .data = bundle.layout_rs });
    try cwd.writeFile(std.testing.io, .{
        .sub_path = dir ++ "/harness.rs",
        .data =
        \\mod hull_layout;
        \\use hull_layout::*;
        \\
        \\fn main() {
        \\    let mut params: ParamsSlab = unsafe { core::mem::zeroed() };
        \\    let mut sieve: SieveSlab = unsafe { core::mem::zeroed() };
        \\    params.gain = 1.5;
        \\    params.modulus = 17;
        \\    let chk = run_sieve(14, 0.75, &mut sieve, &params);
        \\    println!("{}", chk);
        \\    println!("{}", sieve._len);
        \\    for i in 0..14usize {
        \\        let vbits = sieve.val[i].to_bits();
        \\        let bbits = sieve.bits[i];
        \\        let hq = (sieve.half_q[i >> 1] >> (((i & 1) as u32) * 16)) & 0xFFFF;
        \\        let tg = (sieve.tag[i >> 2] >> (((i & 3) as u32) * 8)) & 0xFF;
        \\        let dl = (((sieve.delta[i >> 1] >> (((i & 1) as u32) * 16)) & 0xFFFF) as u16) as i16;
        \\        let px = sieve.pos[i][0].to_bits();
        \\        let py = sieve.pos[i][1].to_bits();
        \\        println!("{} {} {} {} {} {} {}", vbits, bbits, hq, tg, dl, px, py);
        \\    }
        \\    let m = eval_math_ops(1.25);
        \\    assert!(m.is_finite() && (m - 0.8989_f32).abs() < 0.01);
        \\}
        \\
        ,
    });

    const compile_out = try runCmdCapture(gpa, &.{
        "rustc", "--edition=2021", dir ++ "/harness.rs", "-o", dir ++ "/harness",
    }, null);
    defer gpa.free(compile_out);

    const rust_out = try runCmdCapture(gpa, &.{dir ++ "/harness"}, null);
    defer gpa.free(rust_out);

    try std.testing.expectEqualStrings(wasm_out, rust_out);
}

test "graceful skip: unsupported web/DOM/effect actions emit comment without breaking layout or supported actions" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Counter[4] {
        \\  val: [4]i32
        \\}
        \\
        \\pub action bump(idx: i32) {
        \\  if idx >= 0 and idx < 4 {
        \\    Counter.val[idx] += 1
        \\  }
        \\}
        \\
        \\pub action web_only() {
        \\  emit "ping"
        \\}
        \\
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try root.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 1), bundle.action_count);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn bump(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "// Skipped action `web_only`") != null);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-action-skip";
    try cwd.createDirPath(std.testing.io, dir);
    defer cwd.deleteTree(std.testing.io, dir) catch {};

    try cwd.writeFile(std.testing.io, .{ .sub_path = dir ++ "/hull_layout.rs", .data = bundle.layout_rs });
    try cwd.writeFile(std.testing.io, .{
        .sub_path = dir ++ "/harness.rs",
        .data =
        \\mod hull_layout;
        \\use hull_layout::*;
        \\fn main() {
        \\    let mut c: CounterSlab = unsafe { core::mem::zeroed() };
        \\    bump(2, &mut c);
        \\    bump(2, &mut c);
        \\    assert_eq!(c.val[2], 2);
        \\}
        \\
        ,
    });
    const compile_out = try runCmdCapture(gpa, &.{
        "rustc", "--edition=2021", dir ++ "/harness.rs", "-o", dir ++ "/harness",
    }, null);
    defer gpa.free(compile_out);
    const run_out = try runCmdCapture(gpa, &.{dir ++ "/harness"}, null);
    defer gpa.free(run_out);
}

test "emitRustBundle: @shared fn handles u/i suffixed decimal, hex, and binary literals" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn hash_u32_mix(x: u32) -> u32 {
        \\  let mut v: u32 = x
        \\  v = wrapping_mul(v ^ (v >> 16u), 2146121005u)
        \\  return (v ^ (v >> 15u)) & (0XFFFFFFFFu ^ 0B0u)
        \\}
        \\pub @shared fn bias_i32(x: i32) -> i32 {
        \\  return x + 16i - 0X04i + 0B11i
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try root.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn hash_u32_mix(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "2146121005_u32") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "4294967295_u32") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "16_i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "0X") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "0B") == null);

    // Negative parity: signedness mismatches fail closed in Rust lowering too
    for ([_][]const u8{
        "pub @shared fn bad_ret() -> u32 { return -1i }\n",
        "pub @shared fn bad_let() -> u32 { let x: u32 = 1i\n return x }\n",
    }) |bad| {
        var bu = try syntax.parseUnit(gpa, bad);
        defer bu.deinit(gpa);
        var bi = try ir_mod.lower(gpa, bad, &bu);
        defer bi.deinit(gpa);
        try std.testing.expectError(error.UnsupportedSyntax, root.emitRustBundle(gpa, bad, &bu, &bi, .{}, null));
    }
}
