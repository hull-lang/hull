//! Exact Wasm32 parity, keyword escaping, sub-32-bit layout parity, and fail-closed
//! error tests for `hull-emit-rust`, verified with live `rustc --edition=2021` & Node V8.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const emit_gpu = @import("hull_emit_gpu");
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

test "exact Wasm32 parity: round ties-even, unfused fma bits, NaN min/max, polymorphic abs, wrapping int ops & shifts" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn test_round(x: f32) -> f32 {
        \\  return round(x)
        \\}
        \\
        \\pub @shared fn test_fma(a: f32, b: f32, c: f32) -> f32 {
        \\  return fma(a, b, c)
        \\}
        \\
        \\pub @shared fn test_min_f(a: f32, b: f32) -> f32 {
        \\  return min(a, b)
        \\}
        \\
        \\pub @shared fn test_max_f(a: f32, b: f32) -> f32 {
        \\  return max(a, b)
        \\}
        \\
        \\pub @shared fn test_abs_i(x: i32) -> i32 {
        \\  return abs(x)
        \\}
        \\
        \\pub @shared fn test_add_lit(x: i32) -> i32 {
        \\  return 1 + x
        \\}
        \\
        \\pub @shared fn test_neg_i(x: i32) -> i32 {
        \\  return -x
        \\}
        \\
        \\pub @shared fn test_add_assign(a: i32, b: i32) -> i32 {
        \\  let mut acc: i32 = a
        \\  acc += b
        \\  acc -= 1
        \\  acc *= 3
        \\  return acc
        \\}
        \\
        \\pub @shared fn test_shift_lit() -> i32 {
        \\  return 1 << 33
        \\}
        \\
        \\pub @shared fn test_clamp_i(x: i32, lo: i32, hi: i32) -> i32 {
        \\  return clamp(x, lo, hi)
        \\}
        \\
        \\pub @shared fn test_minmax_u(a: u32, b: u32) -> u32 {
        \\  return min(a, b) + max(a, b)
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

    var wprog = try emit_wasm.compileProgramWasm(gpa, src, &unit, &ir);
    defer wprog.deinit(gpa);

    var node_script: std.ArrayList(u8) = .empty;
    defer node_script.deinit(gpa);
    try node_script.appendSlice(gpa, wprog.bridge_js);
    try node_script.appendSlice(gpa,
        \\
        \\const ex = createProgram().exports;
        \\const fbuf = new ArrayBuffer(4);
        \\const f32v = new Float32Array(fbuf);
        \\const u32v = new Uint32Array(fbuf);
        \\const fbits = (v) => { f32v[0] = v; return u32v[0] >>> 0; };
        \\const out = [
        \\  fbits(ex.test_round(2.5)),
        \\  fbits(ex.test_round(3.5)),
        \\  fbits(ex.test_fma(0.1, 10.0, -1.0)),
        \\  Number.isNaN(ex.test_min_f(NaN, 1.0)) ? 1 : 0,
        \\  Number.isNaN(ex.test_max_f(NaN, 1.0)) ? 1 : 0,
        \\  ex.test_abs_i(-42),
        \\  ex.test_abs_i(-2147483648),
        \\  ex.test_add_lit(2147483647),
        \\  ex.test_neg_i(-2147483648),
        \\  ex.test_add_assign(5, 2147483647),
        \\  ex.test_shift_lit(),
        \\  ex.test_clamp_i(100, -10, 50),
        \\  (ex.test_minmax_u(3000000000, 10) >>> 0),
        \\];
        \\process.stdout.write(out.join("\n") + "\n");
        \\
    );
    const wasm_out = try runCmdCapture(gpa, &.{ "node", "--input-type=module" }, node_script.items);
    defer gpa.free(wasm_out);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-parity-1";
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
        \\    assert_eq!(test_round(2.5), 2.0);
        \\    assert_eq!(test_round(3.5), 4.0);
        \\    assert_eq!(test_fma(0.1, 10.0, -1.0).to_bits(), 0.0_f32.to_bits());
        \\    assert!(test_min_f(f32::NAN, 1.0).is_nan());
        \\    assert!(test_max_f(f32::NAN, 1.0).is_nan());
        \\    assert_eq!(test_abs_i(-42), 42);
        \\    assert_eq!(test_abs_i(i32::MIN), i32::MIN);
        \\    assert_eq!(test_add_lit(i32::MAX), i32::MIN);
        \\    assert_eq!(test_neg_i(i32::MIN), i32::MIN);
        \\    assert_eq!(test_shift_lit(), 2);
        \\
        \\    let lines: [i64; 13] = [
        \\        test_round(2.5).to_bits() as i64,
        \\        test_round(3.5).to_bits() as i64,
        \\        test_fma(0.1, 10.0, -1.0).to_bits() as i64,
        \\        if test_min_f(f32::NAN, 1.0).is_nan() { 1 } else { 0 },
        \\        if test_max_f(f32::NAN, 1.0).is_nan() { 1 } else { 0 },
        \\        test_abs_i(-42) as i64,
        \\        test_abs_i(i32::MIN) as i64,
        \\        test_add_lit(i32::MAX) as i64,
        \\        test_neg_i(i32::MIN) as i64,
        \\        test_add_assign(5, i32::MAX) as i64,
        \\        test_shift_lit() as i64,
        \\        test_clamp_i(100, -10, 50) as i64,
        \\        test_minmax_u(3_000_000_000_u32, 10) as i64,
        \\    ];
        \\    for v in lines {
        \\        println!("{}", v);
        \\    }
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

test "u32 for-loop bound (3_000_000_000u32) and Rust keyword escaping (self/Self/super/crate/gen)" {
    const gpa = std.testing.allocator;
    const src =
        \\hull KwTable[4] {
        \\  self: u32
        \\  Self: u32
        \\  crate: f32
        \\  gen: i32
        \\  super: u16
        \\}
        \\
        \\pub @shared fn count_u32_bound(u32_bound: u32) -> u32 {
        \\  let mut n: u32 = 0
        \\  for i in 0..u32_bound {
        \\    if i >= 5 {
        \\      break
        \\    }
        \\    n += 1
        \\  }
        \\  return n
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

    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub self_: u32,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub Self_: u32,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub crate_: f32,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub r#gen: i32,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub super_: u32,") != null);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-parity-2";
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
        \\    let s: KwTableSlab = unsafe { core::mem::zeroed() };
        \\    let _ = (s.self_, s.Self_, s.crate_, s.r#gen, s.super_);
        \\    assert_eq!(s.as_bytes().len(), KwTableSlab::TOTAL_BYTES);
        \\    assert_eq!(count_u32_bound(3_000_000_000_u32), 5);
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

test "sub-32-bit u16/i16/u8/i8/bool column offsets match 1-for-1 across SlabLayout, structs.wgsl, and live rustc" {
    const gpa = std.testing.allocator;
    const src =
        \\hull PackedSub32[4] {
        \\  tiny_u16: u16
        \\  tiny_i16: i16
        \\  tiny_u8: u8
        \\  tiny_i8: i8
        \\  flag: bool
        \\  arr_u8: [5]u8
        \\  arr_u16: [3]u16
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

    var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
    defer layout.deinit(gpa);

    const tbl = &layout.tables.items[0];
    for (tbl.columns.items) |*c| {
        try std.testing.expectEqual(@as(u32, 0), c.rel_offset % 4);
        const needle = try std.fmt.allocPrint(gpa, "relOffset: {d}, absOffset: {d},", .{ c.rel_offset, c.abs_offset });
        defer gpa.free(needle);
        try std.testing.expect(std.mem.indexOf(u8, bundle.structs_wgsl, needle) != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, needle) != null);
    }

    var wrep = try emit_gpu.wgsl_check.check(gpa, bundle.structs_wgsl);
    defer wrep.deinit(gpa);
    try std.testing.expect(wrep.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep.diagnostics.items.len);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-parity-3";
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
        \\    let s: PackedSub32Slab = unsafe { core::mem::zeroed() };
        \\    let _ = (s.tiny_u16, s.tiny_i16, s.tiny_u8, s.tiny_i8, s.flag, s.arr_u8, s.arr_u16);
        \\    assert_eq!(s.as_bytes().len(), PackedSub32Slab::TOTAL_BYTES);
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

test "fail-closed: unsupported syntax token in @shared fn fails with a source location" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn bad_tok(x: f32) -> f32 {
        \\  return "not_a_float"
        \\}
        \\
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var diag: emit_wasm.CompileDiag = .{};
    try std.testing.expectError(error.InvalidSyntax, root.emitRustBundle(gpa, src, &unit, &ir, .{}, &diag));
    try std.testing.expectEqualStrings("\"not_a_float\"", diag.token_text);
    try std.testing.expectEqual(@as(u32, 2), diag.line);
    try std.testing.expect(diag.hint.len > 0);
}

test "fail-closed: SCREAMING_SNAKE binding collision in WGSL returns error.RustBindingNameCollision" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\@group(0) @binding(0) var<storage, read_write> fooBar: array<f32>;
        \\@group(0) @binding(1) var<storage, read_write> foo_bar: array<f32>;
        \\
        \\@compute @workgroup_size(64)
        \\fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  fooBar[i] = foo_bar[i];
        \\}
        \\
    ;

    var rep = try emit_gpu.wgsl_check.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());

    try std.testing.expectError(error.RustBindingNameCollision, root.emitWgslRustBindings(gpa, &rep));
}
