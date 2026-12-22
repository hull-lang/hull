//! Pure, zero-I/O `hull-sim` package.
//! Imports ONLY `std`, `slab_syntax`, and `slab_ir` (NEVER `slab_sys`).
//!
//! Exports:
//! - `table_slab`  — Flat SoA `TableSlab` with generational handles & maintained indexes
//! - `sim_types`   — Values, `SoaState`, `SimReport`, and token utilities
//! - `sim_eval`    — Precedence-climbing expression evaluator (`noinline` ARM64-safe)
//! - `sim_soa`     — Oracle 1: Fast SoA action executor + inline `test "..."` runner
//! - `ref_eval`    — Oracle 2: Deliberately Naive Reference Evaluator + `diffCompare`
//! - `agent_json`  — Compact JSON catalog & state projection emitters
//! - `agent_plane` — Built-In Agent Control Plane (`uiIndexJson`, `uiQueryJson`, `uiCommit`)
//! - `net_sim`     — Deterministic Optimistic Mutation, Rebasing & Network-Fault Fuzzer
//! - `machine_sim`  — Pure 1-Byte-State Machine Runtime Stepper & PRNG Reachability Fuzzer
//! - `rollback_sim` — Deterministic Client-Prediction / Server-Reconciliation Rollback Fuzzer

const std = @import("std");
const syntax = @import("hull_syntax");

pub const table_slab = @import("table_slab.zig");
pub const sim_types = @import("sim_types.zig");
pub const sim_eval = @import("sim_eval.zig");
pub const sim_soa = @import("sim_soa.zig");
pub const ref_eval = @import("ref_eval.zig");
pub const agent_json = @import("agent_json.zig");
pub const agent_plane = @import("agent_plane.zig");
pub const net_sim = @import("net_sim.zig");
pub const machine_sim = @import("machine_sim.zig");
pub const rollback_sim = @import("rollback_sim.zig");

pub const Handle = sim_types.Handle;
pub const OverflowPolicy = sim_types.OverflowPolicy;
pub const Dirty = sim_types.Dirty;
pub const TableSlab = sim_types.TableSlab;
pub const TestRunReport = sim_types.TestRunReport;
pub const SimReport = sim_types.SimReport;
pub const SoaState = sim_types.SoaState;
pub const runInlineTests = sim_soa.runInlineTests;

pub const RefRow = ref_eval.RefRow;
pub const RefTable = ref_eval.RefTable;
pub const diffCompare = ref_eval.diffCompare;

pub const CommitOp = agent_plane.CommitOp;
pub const CommitResult = agent_plane.CommitResult;
pub const uiIndexJson = agent_plane.uiIndexJson;
pub const uiQueryJson = agent_plane.uiQueryJson;
pub const uiCommit = agent_plane.uiCommit;

pub const MutationKind = net_sim.MutationKind;
pub const MutationLog = net_sim.MutationLog;
pub const OptimisticClient = net_sim.OptimisticClient;
pub const fuzzOptimisticRebasing = net_sim.fuzzOptimisticRebasing;

pub const MachineInstance = machine_sim.MachineInstance;
pub const MachineFuzzReport = machine_sim.FuzzReport;
pub const fuzzMachine = machine_sim.fuzzMachine;

pub const ShipSoa = rollback_sim.ShipSoa;
pub const PredictiveClient = rollback_sim.PredictiveClient;
pub const RollbackFuzzReport = rollback_sim.RollbackFuzzReport;
pub const fuzzRollbackConvergence = rollback_sim.fuzzRollbackConvergence;

test {
    _ = table_slab;
    _ = sim_types;
    _ = sim_eval;
    _ = sim_soa;
    _ = ref_eval;
    _ = agent_json;
    _ = agent_plane;
    _ = net_sim;
    _ = machine_sim;
    _ = rollback_sim;
    _ = @import("tests_sim_stress.zig");
    _ = @import("tests_alloc_failure.zig");
}

test "hull-sim end-to-end: SoA slab, ref oracle, inline runner, agent plane, and net_sim" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Alerts[8, ring] {
        \\  code: [8]u16
        \\  severity: [8]u8
        \\  index critical where severity == 2
        \\  derived critical_count: u16 = count(critical)
        \\}
        \\action push_alert(alerts: mut Alerts) effects pure {
        \\  let _ = insert(alerts)
        \\}
        \\view Feed(alerts: Alerts) {
        \\  @dom Stack(dir: Col) {}
        \\}
        \\test "ring wraps cleanly" {
        \\  let alerts = Alerts {}
        \\  let first = insert(alerts)
        \\  assert alive(alerts, first)
        \\  each _ in 0..8 {
        \\    let _ = insert(alerts)
        \\  }
        \\  assert not alive(alerts, first)
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    const report = try runInlineTests(gpa, src, &unit);
    try std.testing.expectEqual(@as(u32, 1), report.passed);
    try std.testing.expectEqual(@as(u32, 0), report.failed);

    const idx_json = try uiIndexJson(gpa, src, &unit);
    defer gpa.free(idx_json);
    try std.testing.expect(std.mem.indexOf(u8, idx_json, "\"Alerts\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, idx_json, "\"ring\"") != null);

    var slab = try TableSlab.init(gpa, 8, .ring);
    defer slab.deinit(gpa);
    var ref = try RefTable.init(gpa, 8, .ring);
    defer ref.deinit(gpa);

    var rev: u32 = 0;
    for (0..12) |i| {
        const prio: u8 = @intCast(i % 4);
        const val: i32 = @intCast(i * 10);
        const res = uiCommit(&slab, .{ .insert = .{ .priority = prio, .value = val } }, rev, false);
        try std.testing.expect(res.ok);
        rev = res.state_rev;

        const ref_h = (try ref.insert(gpa, prio, val)).?;
        try std.testing.expect(Handle.eql(res.handle.?, ref_h));
        try diffCompare(&slab, &ref);
    }

    const q_json = try uiQueryJson(gpa, &slab);
    defer gpa.free(q_json);
    try std.testing.expect(std.mem.indexOf(u8, q_json, "\"count\":8") != null);
}
