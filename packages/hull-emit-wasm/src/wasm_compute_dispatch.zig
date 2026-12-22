//! Emits Wasm-side `<k>_dispatch(start: u32, count: u32)` batch loop wrappers for
//! exported 1D `@compute fn k(i: u32, ...)` kernels, eliminating N JS<->Wasm call crossings.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");

pub fn emitComputeDispatchWrappers(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    layout: *const pir.SlabLayout,
    funcs: []const pir.ProgFunc,
) !void {
    var dispatch_type: ?u32 = null;
    for (funcs) |*f| {
        if (!pir.hasBatchDispatch(f, funcs)) continue;
        const t_idx = dispatch_type orelse blk: {
            const idx = try mod.addType(.{ .params = &.{ .i32, .i32 }, .results = &.{} });
            dispatch_type = idx;
            break :blk idx;
        };

        const guard_cap: ?u32 = if (f.guard_table_idx) |gti| layout.tables.items[gti].capacity else null;

        var fb = enc.FuncBuilder.init(gpa);
        defer fb.deinit();
        // Params: local 0 = i (start), local 1 = rem (count).
        // Stops on rem == 0, clamps at guarded table capacity (preventing huge counts
        // such as count = -1 from spinning 4B times), and guards u32 wraparound at 0xFFFFFFFF.
        try fb.block(.void);
        try fb.loop(.void);
        try fb.localGet(1);
        try fb.i32Eqz();
        try fb.brIf(1);
        if (guard_cap) |cap| {
            try fb.localGet(0);
            try fb.i32Const(@bitCast(cap));
            try fb.i32GeU();
            try fb.brIf(1);
        }
        try fb.localGet(0);
        try ext.call(&fb, f.wasm_func_idx);
        if (guard_cap == null or guard_cap.? == std.math.maxInt(u32)) {
            try fb.localGet(0);
            try fb.i32Const(-1);
            try fb.i32Eq();
            try fb.brIf(1);
        }
        try fb.localGet(0);
        try fb.i32Const(1);
        try fb.i32Add();
        try fb.localSet(0);
        try fb.localGet(1);
        try fb.i32Const(1);
        try fb.i32Sub();
        try fb.localSet(1);
        try fb.br(0);
        try fb.end();
        try fb.end();

        const body = try fb.finishBody(&.{});
        const fn_idx = try mod.addFunction(t_idx, body);
        const exp_name = try std.fmt.allocPrint(gpa, "{s}_dispatch", .{f.name});
        defer gpa.free(exp_name);
        try mod.addExport(exp_name, .func, fn_idx);
    }
}
