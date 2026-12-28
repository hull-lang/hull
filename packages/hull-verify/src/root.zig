//! Pure, zero-I/O `hull-verify` package.
//! Exports: `layout`, `preventer`, `telltale`, `spec_check`, `style_check`,
//! `app_check`, `motion_check`, `a11y_check`, `machine_check`, `machine_bmc`,
//! `boundary_check`, `resource_proof`, `unit_check`, `sync_check`, `budget_proof`,
//! `control_check`, `lint_agent`, `lint_hygiene`, `lint_dom_refs`, `lint_a11y_strict`, `lint_perf_safety`, `lint_data_safety`, `VerifyOptions`, `VerifyReport`, `verify`, and `verifyWithOptions`.
//! Imports ONLY `std`, `slab_syntax`, and `slab_ir` (NEVER `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");

pub const layout = @import("layout.zig");
pub const preventer = @import("preventer.zig");
pub const telltale = @import("telltale.zig");
pub const spec_check = @import("spec_check.zig");
pub const style_check = @import("style_check.zig");
pub const app_check = @import("app_check.zig");
pub const motion_check = @import("motion_check.zig");
pub const a11y_check = @import("a11y_check.zig");
pub const a11y_tree_contrast = @import("a11y_tree_contrast.zig");
pub const machine_check = @import("machine_check.zig");
pub const machine_bmc = @import("machine_bmc.zig");
pub const boundary_check = @import("boundary_check.zig");
pub const resource_proof = @import("resource_proof.zig");
pub const unit_check = @import("unit_check.zig");
pub const sync_check = @import("sync_check.zig");
pub const budget_proof = @import("budget_proof.zig");
pub const control_check = @import("control_check.zig");
pub const lint_agent = @import("lint_agent.zig");
pub const lint_hygiene = @import("lint_hygiene.zig");
pub const lint_dom_refs = @import("lint_dom_refs.zig");
pub const lint_a11y_strict = @import("lint_a11y_strict.zig");
pub const lint_perf_safety = @import("lint_perf_safety.zig");
pub const lint_data_safety = @import("lint_data_safety.zig");
pub const lint_file_size = @import("lint_file_size.zig");
pub const suggest = @import("suggest.zig");
pub const typo_check = @import("typo_check.zig");
pub const shared_fn_check = @import("shared_fn_check.zig");
pub const compute_fn_check = @import("compute_fn_check.zig");
pub const gpu_table_check = @import("gpu_table_check.zig");
pub const gpu_fn_check = @import("gpu_fn_check.zig");
pub const layout_check = @import("layout_check.zig");

pub const VerifyOptions = struct {
    spec: spec_check.SpecOptions = .{},
    a11y: a11y_check.A11yConfig = .{},
    budget: budget_proof.BudgetConfig = .{},
    gpu_only_motion: bool = true,
    strict_boundaries: bool = false,
    strict_lint: bool = true,
    max_file_lines: u32 = lint_file_size.DEFAULT_MAX_FILE_LINES,
    entry_is_external: bool = false,
    external_module_lines: []const u32 = &.{},
    user_source_len: ?usize = null,
};

pub const VerifyReport = struct {
    slabs: std.ArrayList(layout.SlabLayout) = .empty,
    diagnostics: std.ArrayList(syntax.ast.Diagnostic) = .empty,
    budget: preventer.Budget = .{},
    total_hull_bytes: u64 = 0,
    owned_strings: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *VerifyReport, gpa: std.mem.Allocator) void {
        for (self.slabs.items) |*s| s.deinit(gpa);
        self.slabs.deinit(gpa);
        self.diagnostics.deinit(gpa);
        for (self.owned_strings.items) |buf| gpa.free(buf);
        self.owned_strings.deinit(gpa);
    }

    pub fn hasCode(self: *const VerifyReport, code: []const u8) bool {
        for (self.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, code)) return true;
        }
        return false;
    }
};

pub fn verify(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !VerifyReport {
    return verifyWithOptions(gpa, source, unit, .{});
}

pub fn verifyWithOptions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    options: VerifyOptions,
) !VerifyReport {
    var report: VerifyReport = .{};
    errdefer report.deinit(gpa);

    const sink: layout.DiagSink = .{
        .list = &report.diagnostics,
        .owned = &report.owned_strings,
    };

    // Pass 1: Deterministic C-ABI alignment-descending SoA slab solver
    report.total_hull_bytes = try layout.solveLayouts(gpa, source, unit, sink, &report.slabs);

    // Pass 2: Static preventer (budgets, @dom @window fanout, unit mixing, taint flow, duplicate props)
    report.budget = try preventer.check(gpa, source, unit, report.slabs.items, report.total_hull_bytes, sink);

    // Pass 3: Temporal & algebraic effect verifier (telltale)
    try telltale.check(gpa, source, unit, sink);

    // Pass 4: Declarative platform spec verifier (capabilities, linear consume/release, HTTP headers)
    try spec_check.check(gpa, source, unit, options.spec, sink);

    // Pass 5: Theme, typed style exhaustiveness, and accessibility verifier
    try style_check.check(gpa, source, unit, sink);

    // Pass 6: App-layer routes, optimistic actions, and query target verifier
    try app_check.check(gpa, source, unit, sink);

    // Pass 7: GPU-composited motion enforcement & @canvas theme token verifier
    try motion_check.check(gpa, source, unit, options.gpu_only_motion, sink);

    // Pass 8: Default-ON WCAG 2.1 AA/AAA accessibility verifier (+ tree-inherited contrast prover)
    try a11y_check.check(gpa, source, unit, options.a11y, sink);
    try a11y_tree_contrast.check(gpa, source, unit, options.a11y, sink);

    // Pass 9: First-class finite state machine proofs (reachability, determinism, deadlock-freedom)
    try machine_check.check(gpa, source, unit, sink);

    // Pass 10: Temporal machine bounded model checker (`@never` safety & SCC livelock-freedom)
    try machine_bmc.check(gpa, source, unit, sink);

    // Pass 11: Compile-time UI error/pending boundaries & bounded offline queues
    try boundary_check.check(gpa, source, unit, options.strict_boundaries, sink);

    // Pass 12: Control-flow linear resource handle proofs (leak & use-after-close)
    try resource_proof.check(gpa, source, unit, sink);

    // Pass 13: Zero-cost compile-time dimensional unit verifier (@unit(...))
    try unit_check.check(gpa, source, unit, sink);

    // Pass 14: Compile-time sync mode safety verifier (E_SYNC_CRDT_INVARIANT)
    try sync_check.check(gpa, source, unit, sink);

    // Pass 15: Compile-time memory & render-frame budget proof (@budget(...))
    try budget_proof.check(gpa, source, unit, report.slabs.items, report.total_hull_bytes, options.budget, sink);

    // Pass 16: Compile-time dead interactive control verifier (E_DEAD_CONTROL)
    try control_check.check(gpa, source, unit, sink);

    // Pass 18: Fail-closed `@shared fn` Wasm32 + WGSL purity & type verifier
    try shared_fn_check.check(gpa, source, unit, report.slabs.items, sink);

    // Pass 19: Fail-closed `@compute fn` signature, callee, name, and column verifier
    try compute_fn_check.check(gpa, source, unit, report.slabs.items, sink);

    // Pass 20: Fail-closed CPU access verifier for `gpu hull` tables
    try gpu_table_check.check(gpa, source, unit, report.slabs.items, sink);

    // Pass 21: Fail-closed `@gpu_fn` helper & shader-referenced WGSL reserved column verifier
    try gpu_fn_check.check(gpa, source, unit, report.slabs.items, sink);

    // Pass 22: Fail-closed `@layout(aosoa4)` CPU-only hot table verifier
    try layout_check.check(gpa, source, unit, sink);

    // Pass 17: oxlint-grade agent guardrail linter (E_EMPTY_BLOCK, E_DUPLICATE_PROP, ...)
    if (options.strict_lint) {
        try lint_agent.check(gpa, source, unit, sink);
        try lint_hygiene.check(gpa, source, unit, sink);
        try lint_dom_refs.check(gpa, source, unit, sink);
        try lint_a11y_strict.check(gpa, source, unit, sink);
        try lint_perf_safety.check(gpa, source, unit, sink);
        try lint_data_safety.check(gpa, source, unit, sink);
        try lint_file_size.check(gpa, source, unit, options.max_file_lines, options.entry_is_external, options.external_module_lines, options.user_source_len, sink);
        try typo_check.check(gpa, source, unit, report.slabs.items, sink);
    }

    return report;
}

test {
    _ = layout;
    _ = preventer;
    _ = telltale;
    _ = spec_check;
    _ = style_check;
    _ = app_check;
    _ = motion_check;
    _ = a11y_check;
    _ = a11y_tree_contrast;
    _ = machine_check;
    _ = machine_bmc;
    _ = boundary_check;
    _ = resource_proof;
    _ = unit_check;
    _ = sync_check;
    _ = budget_proof;
    _ = control_check;
    _ = lint_agent;
    _ = lint_hygiene;
    _ = lint_dom_refs;
    _ = lint_a11y_strict;
    _ = lint_perf_safety;
    _ = lint_data_safety;
    _ = lint_file_size;
    _ = suggest;
    _ = typo_check;
    _ = shared_fn_check;
    _ = gpu_fn_check;
    _ = layout_check;
    _ = @import("tests_layout_check.zig");
    _ = @import("tests_compute_fn_check.zig");
    _ = @import("golden_tests.zig");
    _ = @import("oracle_tests.zig");
    _ = @import("tests_verify_stress.zig");
    _ = @import("tests_agent_ergonomics.zig");
    _ = @import("tests_tree_contrast.zig");
    _ = @import("tests_alloc_failure.zig");
}
