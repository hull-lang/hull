//! Multi-core parallel headless test runner using a `std.Thread` worker pool.
//! Auto-sizes to CPU cores and runs N `.hull` files concurrently:
//! load/link -> parse -> IR -> verify -> headless DOM -> layout -> A11y -> keyboard flows.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const dom_sim = @import("dom_sim.zig");
const layout_box = @import("layout_box.zig");
const a11y_tree = @import("a11y_tree.zig");
const source_link = @import("source_link.zig");

pub const LoadSourceFn = *const fn (io: Io, gpa: std.mem.Allocator, path: []const u8) anyerror![]u8;

pub const SuiteOptions = struct {
    viewport: dom_sim.Viewport = .{},
    max_threads: usize = 0, // 0 = auto-detect CPU count
    parallel: bool = true,
    load_source: ?LoadSourceFn = null,
};

pub const FileResult = struct {
    path: []const u8 = "",
    ok: bool = false,
    parse_errors: u32 = 0,
    verify_errors: u32 = 0,
    dom_nodes: u32 = 0,
    visible_nodes: u32 = 0,
    zero_size_count: u32 = 0,
    overflow_count: u32 = 0,
    small_tap_targets: u32 = 0,
    overlapping_tap_targets: u32 = 0,
    a11y_unnamed: u32 = 0,
    keyboard_passed: u32 = 0,
    keyboard_failed: u32 = 0,
    elapsed_us: u64 = 0,
    err_name: []const u8 = "",
};

pub const SuiteReport = struct {
    results: []FileResult,
    passed: u32 = 0,
    failed: u32 = 0,
    workers_used: usize = 1,
    total_us: u64 = 0,

    pub fn deinit(self: *SuiteReport, gpa: std.mem.Allocator) void {
        gpa.free(self.results);
    }
};

const SharedCtx = struct {
    io: Io,
    gpa: std.mem.Allocator,
    paths: []const []const u8,
    results: []FileResult,
    viewport: dom_sim.Viewport,
    load_source: ?LoadSourceFn,
    next_idx: std.atomic.Value(usize),
};

pub fn runSuite(
    gpa: std.mem.Allocator,
    io: Io,
    paths: []const []const u8,
    opts: SuiteOptions,
) !SuiteReport {
    const t0 = sys.nowMonotonic(io);
    const results = try gpa.alloc(FileResult, paths.len);
    errdefer gpa.free(results);
    @memset(results, .{});

    if (paths.len == 0) {
        return .{ .results = results, .workers_used = 1, .total_us = sys.elapsedUs(io, t0) };
    }

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const requested = if (!opts.parallel) 1 else if (opts.max_threads > 0) opts.max_threads else cpu_count;
    const workers = std.math.clamp(@min(requested, paths.len), 1, 16);

    var ctx: SharedCtx = .{
        .io = io,
        .gpa = gpa,
        .paths = paths,
        .results = results,
        .viewport = opts.viewport,
        .load_source = opts.load_source,
        .next_idx = std.atomic.Value(usize).init(0),
    };

    if (workers <= 1) {
        workerMain(&ctx);
    } else {
        const extra = workers - 1;
        const threads = try gpa.alloc(std.Thread, extra);
        defer gpa.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();

        for (0..extra) |ti| {
            threads[ti] = try std.Thread.spawn(.{}, workerMain, .{&ctx});
            spawned += 1;
        }
        // Main thread also participates as a worker
        workerMain(&ctx);
        for (threads[0..spawned]) |th| th.join();
    }

    var passed: u32 = 0;
    var failed: u32 = 0;
    for (results) |r| {
        if (r.ok) passed += 1 else failed += 1;
    }
    return .{
        .results = results,
        .passed = passed,
        .failed = failed,
        .workers_used = workers,
        .total_us = sys.elapsedUs(io, t0),
    };
}

fn workerMain(ctx: *SharedCtx) void {
    while (true) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.paths.len) break;
        ctx.results[idx] = runOneFileWithLoader(ctx.io, ctx.gpa, ctx.paths[idx], ctx.viewport, ctx.load_source);
    }
}

pub fn runOneFile(io: Io, gpa: std.mem.Allocator, path: []const u8, viewport: dom_sim.Viewport) FileResult {
    return runOneFileWithLoader(io, gpa, path, viewport, null);
}

fn runOneFileWithLoader(
    io: Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    viewport: dom_sim.Viewport,
    load_source: ?LoadSourceFn,
) FileResult {
    const t0 = sys.nowMonotonic(io);
    var res: FileResult = .{ .path = path };

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const wa = arena.allocator();

    const src = (if (load_source) |loader| loader(io, wa, path) else source_link.loadLinkedSource(io, wa, path)) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };

    const unit = syntax.parseUnit(wa, src) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };
    res.parse_errors = @intCast(unit.parse.diagnostics.items.len);

    const ir = ir_mod.lower(wa, src, &unit) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };

    const vrep = verify_mod.verify(wa, src, &unit) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };
    for (vrep.diagnostics.items) |d| {
        if (std.mem.startsWith(u8, d.code, "E_")) res.verify_errors += 1;
    }

    var dom = dom_sim.HeadlessDom.build(wa, src, &unit, &ir, .{ .viewport = viewport }) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };

    const la = layout_box.solve(wa, &dom) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };
    res.dom_nodes = @intCast(dom.nodes.items.len);
    res.visible_nodes = la.visible_nodes;
    res.zero_size_count = la.zero_size_count;
    res.overflow_count = la.overflow_count;
    res.small_tap_targets = la.small_tap_target_count;
    res.overlapping_tap_targets = la.overlapping_tap_targets;

    const a11y = a11y_tree.auditA11y(&dom);
    res.a11y_unnamed = a11y.interactive_unnamed;

    runKeyboardFlowChecks(wa, &dom, &res) catch |err| {
        res.err_name = @errorName(err);
        res.elapsed_us = sys.elapsedUs(io, t0);
        return res;
    };

    res.ok = res.parse_errors == 0 and
        res.verify_errors == 0 and
        res.zero_size_count == 0 and
        res.a11y_unnamed == 0 and
        res.keyboard_failed == 0;
    res.elapsed_us = sys.elapsedUs(io, t0);
    return res;
}

fn runKeyboardFlowChecks(gpa: std.mem.Allocator, dom: *dom_sim.HeadlessDom, res: *FileResult) !void {
    // 1. Verify roving_focus ArrowRight on any TabList with >= 2 tabs
    for (dom.nodes.items) |*n| {
        if (std.mem.eql(u8, n.role, "tablist") and dom.isNodeVisible(n.id)) {
            var tabs: [8]u32 = undefined;
            var tc: usize = 0;
            var ch = n.first_child;
            while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
                if (std.mem.eql(u8, dom.nodes.items[cid].role, "tab") and tc < tabs.len) {
                    tabs[tc] = cid;
                    tc += 1;
                }
            }
            if (tc >= 2) {
                _ = dom.focus(tabs[0]);
                try dom.keydown(gpa, .arrow_right);
                if (dom.focused_node == tabs[1] and (dom.nodes.items[tabs[1]].selected orelse false)) {
                    res.keyboard_passed += 1;
                } else {
                    res.keyboard_failed += 1;
                }
            }
            break;
        }
    }

    // 2. Verify Space toggles a visible Checkbox or Switch
    for (dom.nodes.items) |*n| {
        if ((n.kind == .checkbox or n.kind == .switch_el) and dom.isNodeVisible(n.id) and !n.disabled) {
            const before = n.checked orelse false;
            _ = dom.focus(n.id);
            try dom.keydown(gpa, .space);
            const after = dom.nodes.items[n.id].checked orelse false;
            if (after != before) res.keyboard_passed += 1 else res.keyboard_failed += 1;
            break;
        }
    }

    // 3. Verify Escape dismisses an open Dialog (opened via trigger or directly)
    for (dom.nodes.items) |*n| {
        if (n.kind == .dialog) {
            const dlg_id = n.id;
            try dom.openLayer(gpa, dlg_id, null);
            const was_open = dom.nodes.items[dlg_id].open and !dom.nodes.items[dlg_id].hidden;
            try dom.keydown(gpa, .escape);
            const is_closed = !dom.nodes.items[dlg_id].open and dom.nodes.items[dlg_id].hidden;
            if (was_open and is_closed) res.keyboard_passed += 1 else res.keyboard_failed += 1;
            break;
        }
    }

    // 4. Verify ArrowRight increments a visible Slider
    for (dom.nodes.items) |*n| {
        if ((n.kind == .slider or n.behaviors.slider) and dom.isNodeVisible(n.id) and n.val_now < n.val_max) {
            const before = n.val_now;
            _ = dom.focus(n.id);
            try dom.keydown(gpa, .arrow_right);
            if (dom.nodes.items[n.id].val_now > before) res.keyboard_passed += 1 else res.keyboard_failed += 1;
            break;
        }
    }
}

pub fn writeSuiteJson(rep: *const SuiteReport, w: anytype) !void {
    try w.print(
        "{{\"ok\":{s},\"passed\":{d},\"failed\":{d},\"workers\":{d},\"total_us\":{d},\"files\":[",
        .{ if (rep.failed == 0) "true" else "false", rep.passed, rep.failed, rep.workers_used, rep.total_us },
    );
    for (rep.results, 0..) |r, i| {
        if (i > 0) try w.writeAll(",");
        try w.writeAll("{\"file\":");
        try a11y_tree.writeJsonStrWriter(w, r.path);
        try w.print(
            ",\"ok\":{s},\"dom_nodes\":{d},\"visible_nodes\":{d},\"zero_size\":{d},\"overflow\":{d},\"small_tap\":{d},\"overlap_tap\":{d},\"a11y_unnamed\":{d},\"keyboard_passed\":{d},\"keyboard_failed\":{d},\"elapsed_us\":{d}",
            .{
                if (r.ok) "true" else "false",
                r.dom_nodes,         r.visible_nodes,
                r.zero_size_count,   r.overflow_count,
                r.small_tap_targets, r.overlapping_tap_targets,
                r.a11y_unnamed,      r.keyboard_passed,
                r.keyboard_failed,   r.elapsed_us,
            },
        );
        if (r.err_name.len > 0) {
            try w.writeAll(",\"error\":");
            try a11y_tree.writeJsonStrWriter(w, r.err_name);
        }
        try w.writeAll("}");
    }
    try w.writeAll("]}\n");
}

pub fn writeSuiteHuman(rep: *const SuiteReport, w: anytype) !void {
    for (rep.results) |r| {
        const status = if (r.ok) "PASS" else "FAIL";
        try w.print(
            "[{s}] {s}: {d} nodes ({d} visible), layout_err={d}, a11y_err={d}, kbd={d}/{d} ({d} us)",
            .{
                status,                                  r.path,
                r.dom_nodes,                             r.visible_nodes,
                r.zero_size_count,                       r.a11y_unnamed,
                r.keyboard_passed,                       r.keyboard_passed + r.keyboard_failed,
                r.elapsed_us,
            },
        );
        if (r.err_name.len > 0) try w.print(" err={s}", .{r.err_name});
        try w.writeAll("\n");
    }
    try w.print(
        "headless suite: {d} passed, {d} failed across {d} worker(s) in {d} us ({d:.2} ms)\n",
        .{ rep.passed, rep.failed, rep.workers_used, rep.total_us, @as(f64, @floatFromInt(rep.total_us)) / 1000.0 },
    );
}
