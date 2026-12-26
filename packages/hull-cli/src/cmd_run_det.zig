//! Determinism verification passes for `hull run`:
//! - `--rollback-check=<reset_fn>:<step_fn>:<ticks>:<depth>`: snapshots full Wasm
//!   linear memory at `ticks - depth`, advances `depth` ticks, restores snapshot,
//!   replays `depth` ticks, and asserts 100% byte-identical memory.
//! - `--reset-leak-check=<reset_fn>:<step_fn>`: snapshots memory after `reset_fn`,
//!   runs 10 ticks of `step_fn`, calls `reset_fn` again, and asserts zero leaked bytes.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const vm = @import("hull_wasm_vm");
const json_out = @import("json_out.zig");
const run_layout = @import("cmd_run_layout.zig");

pub const DiffLoc = run_layout.DiffLoc;
pub const MemLayout = run_layout.MemLayout;

pub const RESET_LEAK_TICKS: u32 = 10;

pub const FnSpec = struct {
    name: []const u8,
    raw_args: []const u8,
};

pub const RollbackSpec = struct {
    reset: FnSpec,
    step: FnSpec,
    ticks: u32,
    depth: u32,
};

pub const ResetLeakSpec = struct {
    reset: FnSpec,
    step: FnSpec,
};

pub const MemDiff = struct {
    diff_bytes: usize = 0,
    first_diff_offset: ?usize = null,
};

pub const RollbackReport = struct {
    ok: bool,
    ticks: u32,
    depth: u32,
    diff: MemDiff,
    diff_loc: ?DiffLoc = null,
    expected_fnv1a: u64,
    actual_fnv1a: u64,
    expected_sha256: [64]u8,
    actual_sha256: [64]u8,
    elapsed_us: u64,
};

pub const ResetLeakReport = struct {
    ok: bool,
    ticks: u32 = RESET_LEAK_TICKS,
    diff: MemDiff,
    diff_loc: ?DiffLoc = null,
    fresh_fnv1a: u64,
    after_fnv1a: u64,
    fresh_sha256: [64]u8,
    after_sha256: [64]u8,
    elapsed_us: u64,
};

fn parseFnSpec(raw: []const u8) ?FnSpec {
    if (raw.len == 0) return null;
    if (std.mem.indexOfScalar(u8, raw, '(')) |lp| {
        if (lp == 0 or raw[raw.len - 1] != ')') return null;
        return .{ .name = raw[0..lp], .raw_args = raw[lp + 1 .. raw.len - 1] };
    }
    return .{ .name = raw, .raw_args = "" };
}

pub fn parseRollbackSpec(raw: []const u8) ?RollbackSpec {
    var it = std.mem.splitScalar(u8, raw, ':');
    const p0 = it.next() orelse return null;
    const p1 = it.next() orelse return null;
    const p2 = it.next() orelse return null;
    const p3 = it.next() orelse return null;
    if (it.next() != null) return null;
    const reset = parseFnSpec(p0) orelse return null;
    const step = parseFnSpec(p1) orelse return null;
    const ticks = std.fmt.parseInt(u32, p2, 10) catch return null;
    const depth = std.fmt.parseInt(u32, p3, 10) catch return null;
    if (ticks == 0 or depth == 0 or depth > ticks) return null;
    return .{ .reset = reset, .step = step, .ticks = ticks, .depth = depth };
}

pub fn parseResetLeakSpec(raw: []const u8) ?ResetLeakSpec {
    var it = std.mem.splitScalar(u8, raw, ':');
    const p0 = it.next() orelse return null;
    const p1 = it.next() orelse return null;
    if (it.next() != null) return null;
    const reset = parseFnSpec(p0) orelse return null;
    const step = parseFnSpec(p1) orelse return null;
    return .{ .reset = reset, .step = step };
}

pub fn parseArgsForType(gpa: std.mem.Allocator, raw_args: []const u8, params: []const vm.ValType) ![]vm.Value {
    const trimmed = std.mem.trim(u8, raw_args, " \t");
    if (trimmed.len == 0) {
        if (params.len != 0) return error.ArityMismatch;
        return try gpa.alloc(vm.Value, 0);
    }
    var vals: std.ArrayList(vm.Value) = .empty;
    errdefer vals.deinit(gpa);
    var it = std.mem.splitScalar(u8, trimmed, ',');
    var idx: usize = 0;
    while (it.next()) |part| : (idx += 1) {
        if (idx >= params.len) return error.ArityMismatch;
        const tok = std.mem.trim(u8, part, " \t");
        if (tok.len == 0) return error.InvalidArgValue;
        const v: vm.Value = switch (params[idx]) {
            .i32 => .{ .i32 = std.fmt.parseInt(i32, tok, 0) catch return error.InvalidArgValue },
            .i64 => .{ .i64 = std.fmt.parseInt(i64, tok, 0) catch return error.InvalidArgValue },
            .f32 => .{ .f32 = std.fmt.parseFloat(f32, tok) catch return error.InvalidArgValue },
            .f64 => .{ .f64 = std.fmt.parseFloat(f64, tok) catch return error.InvalidArgValue },
            .v128 => return error.InvalidArgValue,
        };
        try vals.append(gpa, v);
    }
    if (vals.items.len != params.len) return error.ArityMismatch;
    return vals.toOwnedSlice(gpa);
}

fn resolveFnArgs(
    gpa: std.mem.Allocator,
    mod: *const vm.Module,
    spec: FnSpec,
    path: []const u8,
    json_mode: bool,
    stdout: anytype,
) !?[]vm.Value {
    const ft = mod.exportFuncType(spec.name) catch |err| {
        try json_out.writeCliError(stdout, json_mode, "E_RUN_EXPORT", path, 1, 1, @errorName(err), "Verify the exported function name exists in the module.");
        return null;
    };
    return parseArgsForType(gpa, spec.raw_args, ft.params) catch |err| {
        const code = if (err == error.ArityMismatch) "E_RUN_ARITY" else "E_RUN_ARGS";
        try json_out.writeCliError(stdout, json_mode, code, path, 1, 1, @errorName(err), "Match the exported function's parameter count and types.");
        return null;
    };
}

fn compareMemory(a: []const u8, b: []const u8) MemDiff {
    const common = @min(a.len, b.len);
    var diff: usize = if (a.len > b.len) a.len - b.len else b.len - a.len;
    var first: ?usize = null;
    for (0..common) |i| {
        if (a[i] != b[i]) {
            if (first == null) first = i;
            diff += 1;
        }
    }
    if (first == null and a.len != b.len) first = common;
    return .{ .diff_bytes = diff, .first_diff_offset = first };
}

fn restoreMemorySnapshot(inst: *vm.Instance, snap: []const u8) void {
    const mem = inst.memorySlice();
    const n = @min(mem.len, snap.len);
    @memcpy(mem[0..n], snap[0..n]);
    if (mem.len > n) @memset(mem[n..], 0);
}

pub fn trapActionTip(kind: vm.TrapKind) []const u8 {
    return switch (kind) {
        .unreachable_executed => "An `unreachable` trap fired (often a runtime bounds check or failed invariant); inspect the failing function.",
        .undefined_table_element => "Indirect call targeted an uninitialized or out-of-range function table slot.",
        .indirect_call_type_mismatch => "Match the callee signature with the expected `call_indirect` function type.",
        .memory_out_of_bounds => "Keep linear memory load/store offsets within allocated pages, or increase `--memory-pages=<N>`.",
        .integer_divide_by_zero => "Ensure integer divisors are non-zero before `/` or `%`.",
        .integer_overflow => "Guard against signed division overflow (`INT_MIN / -1`) or out-of-range float-to-int truncation.",
        .invalid_conversion_to_integer => "Guard against NaN before converting floating-point values to integers.",
        .call_stack_exhausted => "Bound recursion depth to stay within the VM call stack limit.",
        .stack_overflow => "Reduce frame size or recursion depth to fit within the VM stack limit.",
    };
}

pub fn writeTrapError(
    w: anytype,
    json_mode: bool,
    path: []const u8,
    inst: *const vm.Instance,
    err: anyerror,
    fallback_tip: []const u8,
) !void {
    const ti = inst.lastTrap() orelse {
        try json_out.writeCliError(w, json_mode, "E_RUN_TRAP", path, 1, 1, @errorName(err), fallback_tip);
        return;
    };
    const kind_name = ti.kind.name();
    const cause = ti.kind.description();
    const tip = trapActionTip(ti.kind);
    var msg_buf: [384]u8 = undefined;
    const msg = if (ti.func_name) |fname| blk: {
        const max_name: usize = 128;
        const shown = fname[0..@min(fname.len, max_name)];
        const dots: []const u8 = if (fname.len > max_name) "..." else "";
        break :blk std.fmt.bufPrint(&msg_buf, "{s} in function `{s}{s}` (func#{d}, pc={d}): {s}", .{ kind_name, shown, dots, ti.func_idx, ti.pc, cause }) catch kind_name;
    } else std.fmt.bufPrint(&msg_buf, "{s} in func#{d} (pc={d}): {s}", .{ kind_name, ti.func_idx, ti.pc, cause }) catch kind_name;

    if (json_mode) {
        try json_out.writeJsonKv(w, "{\"ok\":false,\"code\":\"E_RUN_TRAP\",\"file\":", path);
        try w.writeAll(",\"line\":1,\"col\":1,\"trap\":{");
        try json_out.writeJsonKv(w, "\"kind\":", kind_name);
        try w.writeAll(",\"func\":");
        if (ti.func_name) |fname| try json_out.writeJsonStr(w, fname) else try w.writeAll("null");
        try w.print(",\"func_idx\":{d},\"pc\":{d}", .{ ti.func_idx, ti.pc });
        try json_out.writeJsonKv(w, ",\"cause\":", cause);
        try json_out.writeJsonKv(w, "},\"message\":", msg);
        try json_out.writeJsonKv(w, ",\"tip\":", tip);
        try w.writeAll("}\n");
        return;
    }
    try w.print("error[E_RUN_TRAP] {s}:1:1: {s}\n  tip: {s}\n", .{ path, msg, tip });
}

pub fn runRollbackCheck(
    io: Io,
    gpa: std.mem.Allocator,
    mod: *const vm.Module,
    inst: *vm.Instance,
    spec: RollbackSpec,
    layout: ?*const MemLayout,
    path: []const u8,
    json_mode: bool,
    stdout: anytype,
) !?RollbackReport {
    const reset_args = (try resolveFnArgs(gpa, mod, spec.reset, path, json_mode, stdout)) orelse return null;
    defer gpa.free(reset_args);
    const step_args = (try resolveFnArgs(gpa, mod, spec.step, path, json_mode, stdout)) orelse return null;
    defer gpa.free(step_args);

    const t0 = sys.nowMonotonic(io);
    try inst.resetState();
    _ = inst.call(spec.reset.name, reset_args) catch |err| {
        try writeTrapError(stdout, json_mode, path, inst, err, "Reset function trapped during `--rollback-check`.");
        return null;
    };
    const prefix_ticks = spec.ticks - spec.depth;
    for (0..prefix_ticks) |_| {
        _ = inst.call(spec.step.name, step_args) catch |err| {
            try writeTrapError(stdout, json_mode, path, inst, err, "Step function trapped before snapshot during `--rollback-check`.");
            return null;
        };
    }

    const snap = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(snap);

    for (0..spec.depth) |_| {
        _ = inst.call(spec.step.name, step_args) catch |err| {
            try writeTrapError(stdout, json_mode, path, inst, err, "Step function trapped during first rollback window.");
            return null;
        };
    }
    const run1 = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(run1);
    const exp_fnv = try inst.fnv1aHash(0, run1.len);
    const exp_sha = try inst.sha256Hex(0, run1.len);

    restoreMemorySnapshot(inst, snap);
    for (0..spec.depth) |_| {
        _ = inst.call(spec.step.name, step_args) catch |err| {
            try writeTrapError(stdout, json_mode, path, inst, err, "Step function trapped during rollback replay.");
            return null;
        };
    }
    const run2 = inst.memorySliceConst();
    const act_fnv = try inst.fnv1aHash(0, run2.len);
    const act_sha = try inst.sha256Hex(0, run2.len);
    const diff = compareMemory(run1, run2);
    const diff_loc: ?DiffLoc = if (diff.first_diff_offset) |off|
        (if (layout) |lay| lay.resolveOffset(off) else null)
    else
        null;

    return .{
        .ok = diff.diff_bytes == 0 and run1.len == run2.len,
        .ticks = spec.ticks,
        .depth = spec.depth,
        .diff = diff,
        .diff_loc = diff_loc,
        .expected_fnv1a = exp_fnv,
        .actual_fnv1a = act_fnv,
        .expected_sha256 = exp_sha,
        .actual_sha256 = act_sha,
        .elapsed_us = sys.elapsedUs(io, t0),
    };
}

pub fn runResetLeakCheck(
    io: Io,
    gpa: std.mem.Allocator,
    mod: *const vm.Module,
    inst: *vm.Instance,
    spec: ResetLeakSpec,
    layout: ?*const MemLayout,
    path: []const u8,
    json_mode: bool,
    stdout: anytype,
) !?ResetLeakReport {
    const reset_args = (try resolveFnArgs(gpa, mod, spec.reset, path, json_mode, stdout)) orelse return null;
    defer gpa.free(reset_args);
    const step_args = (try resolveFnArgs(gpa, mod, spec.step, path, json_mode, stdout)) orelse return null;
    defer gpa.free(step_args);

    const t0 = sys.nowMonotonic(io);
    try inst.resetState();
    _ = inst.call(spec.reset.name, reset_args) catch |err| {
        try writeTrapError(stdout, json_mode, path, inst, err, "Initial reset trapped during `--reset-leak-check`.");
        return null;
    };
    const fresh = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(fresh);
    const fresh_fnv = try inst.fnv1aHash(0, fresh.len);
    const fresh_sha = try inst.sha256Hex(0, fresh.len);

    for (0..RESET_LEAK_TICKS) |_| {
        _ = inst.call(spec.step.name, step_args) catch |err| {
            try writeTrapError(stdout, json_mode, path, inst, err, "Step function trapped during `--reset-leak-check`.");
            return null;
        };
    }
    _ = inst.call(spec.reset.name, reset_args) catch |err| {
        try writeTrapError(stdout, json_mode, path, inst, err, "Second reset trapped during `--reset-leak-check`.");
        return null;
    };
    const after = inst.memorySliceConst();
    const after_fnv = try inst.fnv1aHash(0, after.len);
    const after_sha = try inst.sha256Hex(0, after.len);
    const diff = compareMemory(fresh, after);
    const diff_loc: ?DiffLoc = if (diff.first_diff_offset) |off|
        (if (layout) |lay| lay.resolveOffset(off) else null)
    else
        null;

    return .{
        .ok = diff.diff_bytes == 0 and fresh.len == after.len,
        .ticks = RESET_LEAK_TICKS,
        .diff = diff,
        .diff_loc = diff_loc,
        .fresh_fnv1a = fresh_fnv,
        .after_fnv1a = after_fnv,
        .fresh_sha256 = fresh_sha,
        .after_sha256 = after_sha,
        .elapsed_us = sys.elapsedUs(io, t0),
    };
}

pub fn writeJsonFields(w: anytype, rb: ?RollbackReport, rl: ?ResetLeakReport) !void {
    if (rb) |r| {
        try w.print(",\"rollback_check\":{{\"ok\":{s},\"ticks\":{d},\"depth\":{d},\"diff_bytes\":{d},\"first_diff_offset\":", .{
            if (r.ok) "true" else "false", r.ticks, r.depth, r.diff.diff_bytes,
        });
        if (r.diff.first_diff_offset) |off| try w.print("{d}", .{off}) else try w.writeAll("null");
        try run_layout.writeJsonLoc(w, r.diff_loc);
        try w.print(",\"expected_fnv1a\":\"{x:0>16}\",\"actual_fnv1a\":\"{x:0>16}\",\"expected_sha256\":\"{s}\",\"actual_sha256\":\"{s}\",\"elapsed_us\":{d}}}", .{
            r.expected_fnv1a, r.actual_fnv1a, &r.expected_sha256, &r.actual_sha256, r.elapsed_us,
        });
    }
    if (rl) |r| {
        try w.print(",\"reset_leak_check\":{{\"ok\":{s},\"ticks\":{d},\"diff_bytes\":{d},\"first_diff_offset\":", .{
            if (r.ok) "true" else "false", r.ticks, r.diff.diff_bytes,
        });
        if (r.diff.first_diff_offset) |off| try w.print("{d}", .{off}) else try w.writeAll("null");
        try run_layout.writeJsonLoc(w, r.diff_loc);
        try w.print(",\"fresh_fnv1a\":\"{x:0>16}\",\"after_fnv1a\":\"{x:0>16}\",\"fresh_sha256\":\"{s}\",\"after_sha256\":\"{s}\",\"elapsed_us\":{d}}}", .{
            r.fresh_fnv1a, r.after_fnv1a, &r.fresh_sha256, &r.after_sha256, r.elapsed_us,
        });
    }
}

pub fn writeHuman(w: anytype, path: []const u8, rb: ?RollbackReport, rl: ?ResetLeakReport) !void {
    if (rb) |r| {
        if (r.ok) {
            try w.print("  rollback-check PASS (ticks={d}, depth={d}, sha256={s}, {d} us)\n", .{ r.ticks, r.depth, &r.actual_sha256, r.elapsed_us });
        } else {
            try w.print("error[E_RUN_ROLLBACK_MISMATCH] {s}:1:1: rollback replay diverged after {d} ticks ({d} bytes differ, first at offset {d}", .{
                path, r.depth, r.diff.diff_bytes, r.diff.first_diff_offset orelse 0,
            });
            if (r.diff_loc) |loc| try run_layout.writeHumanLoc(w, loc);
            try w.writeAll(")\n");
        }
    }
    if (rl) |r| {
        if (r.ok) {
            try w.print("  reset-leak-check PASS (ticks={d}, sha256={s}, {d} us)\n", .{ r.ticks, &r.after_sha256, r.elapsed_us });
        } else {
            try w.print("error[E_RUN_RESET_LEAK] {s}:1:1: reset leaked state after {d} ticks ({d} bytes differ, first at offset {d}", .{
                path, r.ticks, r.diff.diff_bytes, r.diff.first_diff_offset orelse 0,
            });
            if (r.diff_loc) |loc| try run_layout.writeHumanLoc(w, loc);
            try w.writeAll(")\n");
        }
    }
}
