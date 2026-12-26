//! Pure Layer 1 `hull-emit-rust` package.
//! Emits zero-dependency Rust `#[repr(C, align(16))]` SoA slab structs with compile-time
//! `size_of` / `offset_of!` proofs, `@shared fn` pure math, and native Rust GPU hosts
//! WGSL binding reflection (`bindings.rs`).
//! Enforced by `build.zig`: ZERO `hull_sys` imports, ZERO external dependencies.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const emit_gpu = @import("hull_emit_gpu");

pub const rust_layout = @import("rust_layout.zig");
pub const rust_shared_fn = @import("rust_shared_fn.zig");
pub const rust_action = @import("rust_action.zig");
pub const rust_wgsl_bindings = @import("rust_wgsl_bindings.zig");
const mh = @import("rust_math_helpers.zig");

pub const RustBundle = struct {
    layout_rs: []u8,
    structs_wgsl: []u8,
    compute_wgsl: ?[]u8 = null,
    table_count: u32 = 0,
    shared_fn_count: u32 = 0,
    action_count: u32 = 0,

    pub fn deinit(self: *RustBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.layout_rs);
        gpa.free(self.structs_wgsl);
        if (self.compute_wgsl) |cw| gpa.free(cw);
    }
};

pub const RustEmitOptions = struct {
    tune_enabled: bool = true,
};

/// Emits zero-drift `hull_layout.rs` (matching `HULL_LAYOUT` & `structs.wgsl` byte-for-byte)
/// alongside `structs.wgsl` (tables + `@shared fn`s) from one canonical `SlabLayout`.
/// A WGSL lowering failure fills `diag_out`.
pub fn emitRustBundle(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    opts: RustEmitOptions,
    diag_out: ?*emit_wasm.CompileDiag,
) !RustBundle {
    for (ir_mod.tables.items) |*tbl| {
        if (tbl.layout_kind == .aosoa4) {
            if (diag_out) |d| {
                d.message = "`@layout(aosoa4)` tables are not supported by `--target=rust`";
                d.hint = "Build with `--target=wasm` or remove `@layout(aosoa4)` to use default SoA.";
            }
            return error.UnsupportedLayout;
        }
    }
    var funcs = try emit_wasm.wasm_prog_ir.collectFunctions(gpa, source, unit, ir_mod);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }

    var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, source, unit, ir_mod, funcs.items);
    defer layout.deinit(gpa);

    // WGSL lowering runs first because its failures have a source location.
    const structs_wgsl = try emit_wasm.emitWgslStructsWithShared(gpa, &layout, source, unit, diag_out);
    errdefer gpa.free(structs_wgsl);

    const compute_wgsl = try emit_wasm.emitComputeWgsl(gpa, &layout, source, unit, .{ .tune_enabled = opts.tune_enabled }, diag_out);
    errdefer if (compute_wgsl) |cw| gpa.free(cw);

    var rs_out: std.ArrayList(u8) = .empty;
    errdefer rs_out.deinit(gpa);

    try rust_layout.appendRustLayout(gpa, &rs_out, &layout);

    var shared_arena = std.heap.ArenaAllocator.init(gpa);
    defer shared_arena.deinit();
    var used_helpers = mh.HelperSet.initEmpty();
    var action_helpers = rust_action.ActionHelperSet.initEmpty();
    var shared_sigs: std.StringHashMapUnmanaged(rust_shared_fn.SharedFnSig) = .empty;

    var shared_buf: std.ArrayList(u8) = .empty;
    defer shared_buf.deinit(gpa);
    const shared_fn_count = try rust_shared_fn.appendSharedFnsRustCollect(
        gpa,
        shared_arena.allocator(),
        &shared_buf,
        source,
        unit,
        &used_helpers,
        &shared_sigs,
    );

    var action_buf: std.ArrayList(u8) = .empty;
    defer action_buf.deinit(gpa);
    const action_count = try rust_action.appendActionsRust(
        gpa,
        &action_buf,
        source,
        unit,
        ir_mod,
        &layout,
        funcs.items,
        &shared_sigs,
        &used_helpers,
        &action_helpers,
    );

    try mh.emitUsedHelpers(gpa, &rs_out, used_helpers);
    try rust_action.emitUsedActionHelpers(gpa, &rs_out, action_helpers);
    try rs_out.appendSlice(gpa, shared_buf.items);
    try rs_out.appendSlice(gpa, action_buf.items);

    const layout_rs = try rs_out.toOwnedSlice(gpa);
    errdefer gpa.free(layout_rs);

    return .{
        .layout_rs = layout_rs,
        .structs_wgsl = structs_wgsl,
        .compute_wgsl = compute_wgsl,
        .table_count = @intCast(layout.tables.items.len),
        .shared_fn_count = shared_fn_count,
        .action_count = action_count,
    };
}

/// Converts a verified `wgsl_check.CheckReport` into zero-dependency Rust `bindings.rs`
/// with per-entry-point submodules and `(group, binding, kind)` slot constants.
pub fn emitWgslRustBindings(
    gpa: std.mem.Allocator,
    report: *const emit_gpu.wgsl_check.CheckReport,
) ![]u8 {
    return rust_wgsl_bindings.emitWgslRustBindings(gpa, report);
}

test {
    _ = @import("tests.zig");
    _ = @import("tests_parity.zig");
    _ = @import("tests_action_parity.zig");
    _ = @import("tests_trailing_comma.zig");
    _ = @import("tests_alloc_failure.zig");
}
