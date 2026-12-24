//! CPU `@tune` metadata, search-space resolution, Wasm global/export emitters,
//! and JS/TS bridge reflection (`HULL_TUNE_SPACES`, `setTuneConfig`, `getTuneConfig`).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");

pub const DEFAULT_TILES = [_]u32{ 256, 512, 1024, 2048, 4096 };
pub const DEFAULT_UNROLLS = [_]u8{ 1, 2, 4 };

pub const CapturedInnerLoop = struct {
    iv_slot: u32,
    limit_slot: u32,
    inclusive: bool,
    lo_start: usize,
    lo_end: usize,
    hi_start: usize,
    hi_end: usize,
    head: usize,
    body_start: usize,
    body_end: usize,
    first_tok: usize,
    last_tok: usize,
};

pub const TuneCompileState = struct {
    loops_tuned: u32 = 0,
    max_cap: u32 = 0,
    stride_mismatch_a: u32 = 0,
    stride_mismatch_b: u32 = 0,
    capturing_temporal_inner: bool = false,
    capture_loop_depth: u32 = 0,
    captured_inner: ?CapturedInnerLoop = null,
};

pub const ResolvedTuneSpace = struct {
    fn_name: []u8,
    tiles: [8]u32 = @splat(0),
    tiles_len: u8 = 0,
    unrolls: [3]u8 = @splat(0),
    unrolls_len: u8 = 0,
    default_tile: u32 = 0,
    default_unroll: u8 = 2,
    tile_global_idx: u32 = 0,
    unroll_global_idx: u32 = 0,

    pub fn tileSlice(self: *const ResolvedTuneSpace) []const u32 {
        return self.tiles[0..self.tiles_len];
    }

    pub fn unrollSlice(self: *const ResolvedTuneSpace) []const u8 {
        return self.unrolls[0..self.unrolls_len];
    }

    pub fn deinit(self: *ResolvedTuneSpace, gpa: std.mem.Allocator) void {
        gpa.free(self.fn_name);
    }
};

pub fn resolveSpace(
    gpa: std.mem.Allocator,
    fn_name: []const u8,
    spec: syntax.ast.TuneSpec,
    max_cap: u32,
    tile_global_idx: u32,
    unroll_global_idx: u32,
) !ResolvedTuneSpace {
    var out: ResolvedTuneSpace = .{
        .fn_name = try gpa.dupe(u8, fn_name),
        .tile_global_idx = tile_global_idx,
        .unroll_global_idx = unroll_global_idx,
    };
    errdefer out.deinit(gpa);

    if (spec.tiles_len == 0) {
        for (DEFAULT_TILES) |t| {
            if (t < max_cap and out.tiles_len < out.tiles.len - 1) {
                out.tiles[out.tiles_len] = t;
                out.tiles_len += 1;
            }
        }
        out.tiles[out.tiles_len] = 0;
        out.tiles_len += 1;
    } else {
        for (spec.tileSlice()) |t| {
            if (t == 0 or t < max_cap) {
                out.tiles[out.tiles_len] = t;
                out.tiles_len += 1;
            }
        }
        if (out.tiles_len == 0) {
            out.tiles[0] = 0;
            out.tiles_len = 1;
        }
    }

    if (spec.unrolls_len == 0) {
        for (DEFAULT_UNROLLS, 0..) |u, idx| out.unrolls[idx] = u;
        out.unrolls_len = DEFAULT_UNROLLS.len;
    } else {
        for (spec.unrollSlice(), 0..) |u, idx| out.unrolls[idx] = u;
        out.unrolls_len = spec.unrolls_len;
    }

    out.default_tile = out.tiles[0];
    for (out.tileSlice()) |t| {
        if (t == 0) {
            out.default_tile = 0;
            break;
        }
    }

    out.default_unroll = out.unrolls[0];
    var has_one = false;
    var has_two = false;
    for (out.unrollSlice()) |u| {
        if (u == 2) has_two = true;
        if (u == 1) has_one = true;
    }
    if (has_two) {
        out.default_unroll = 2;
    } else if (has_one) {
        out.default_unroll = 1;
    }
    return out;
}

/// Returns true if `spec` allows unroll factor `u` (when `unrolls_len == 0`, `{1, 2, 4}` are all allowed).
pub fn specAllowsUnroll(spec: syntax.ast.TuneSpec, u: u8) bool {
    if (spec.unrolls_len == 0) return u == 1 or u == 2 or u == 4;
    for (spec.unrollSlice()) |v| if (v == u) return true;
    return false;
}

/// Allocates 2 mutable `i32` globals and exports 4 tiny setter/getter Wasm functions per CPU `@tune` function.
pub fn emitTuneAccessors(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    spaces: []const ResolvedTuneSpace,
) !void {
    if (spaces.len == 0) return;

    const t_set = try mod.addType(.{ .params = &.{.i32}, .results = &.{} });
    const t_get = try mod.addType(.{ .params = &.{}, .results = &.{.i32} });

    for (spaces) |*sp| {
        const g_tile = try mod.addGlobalI32(true, @bitCast(sp.default_tile));
        const g_unroll = try mod.addGlobalI32(true, @intCast(sp.default_unroll));
        std.debug.assert(g_tile == sp.tile_global_idx);
        std.debug.assert(g_unroll == sp.unroll_global_idx);

        try emitSetterExport(gpa, mod, t_set, g_tile, "__hull_set_tune_tile_", sp.fn_name);
        try emitGetterExport(gpa, mod, t_get, g_tile, "__hull_get_tune_tile_", sp.fn_name);
        try emitSetterExport(gpa, mod, t_set, g_unroll, "__hull_set_tune_unroll_", sp.fn_name);
        try emitGetterExport(gpa, mod, t_get, g_unroll, "__hull_get_tune_unroll_", sp.fn_name);
    }
}

fn emitSetterExport(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    type_idx: u32,
    global_idx: u32,
    prefix: []const u8,
    fn_name: []const u8,
) !void {
    var fb = enc.FuncBuilder.init(gpa);
    defer fb.deinit();
    try fb.localGet(0);
    try ext.globalSet(&fb, global_idx);
    const body = try fb.finishBody(&.{});
    const fidx = try mod.addFunction(type_idx, body);
    const exp_name = try std.fmt.allocPrint(gpa, "{s}{s}", .{ prefix, fn_name });
    defer gpa.free(exp_name);
    try mod.addExport(exp_name, .func, fidx);
}

fn emitGetterExport(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    type_idx: u32,
    global_idx: u32,
    prefix: []const u8,
    fn_name: []const u8,
) !void {
    var fb = enc.FuncBuilder.init(gpa);
    defer fb.deinit();
    try ext.globalGet(&fb, global_idx);
    const body = try fb.finishBody(&.{});
    const fidx = try mod.addFunction(type_idx, body);
    const exp_name = try std.fmt.allocPrint(gpa, "{s}{s}", .{ prefix, fn_name });
    defer gpa.free(exp_name);
    try mod.addExport(exp_name, .func, fidx);
}

/// Checks if `name` is one of the 4 auto-exported tune accessor names for `fn_name`.
pub fn isTuneExportFor(name: []const u8, fn_name: []const u8) bool {
    const prefixes = [_][]const u8{
        "__hull_set_tune_tile_",
        "__hull_get_tune_tile_",
        "__hull_set_tune_unroll_",
        "__hull_get_tune_unroll_",
    };
    for (prefixes) |p| {
        if (name.len == p.len + fn_name.len and
            std.mem.startsWith(u8, name, p) and
            std.mem.endsWith(u8, name, fn_name))
        {
            return true;
        }
    }
    return false;
}

pub fn emitBridgeTuneSpaces(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    spaces: []const ResolvedTuneSpace,
) !void {
    if (spaces.len == 0) {
        try out.appendSlice(gpa, "\nexport const HULL_TUNE_SPACES = Object.freeze({});\n");
        return;
    }
    try out.appendSlice(gpa, "\nexport const HULL_TUNE_SPACES = Object.freeze({\n");
    for (spaces, 0..) |*sp, si| {
        if (si > 0) try out.appendSlice(gpa, ",\n");
        try out.print(gpa, "  {s}: Object.freeze({{ fnName: \"{s}\", tiles: Object.freeze([", .{ sp.fn_name, sp.fn_name });
        for (sp.tileSlice(), 0..) |t, ti| {
            if (ti > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "{d}", .{t});
        }
        try out.appendSlice(gpa, "]), unrolls: Object.freeze([");
        for (sp.unrollSlice(), 0..) |u, ui| {
            if (ui > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "{d}", .{u});
        }
        try out.print(
            gpa,
            "]), defaultTile: {d}, defaultUnroll: {d}, tileSetter: \"__hull_set_tune_tile_{s}\", unrollSetter: \"__hull_set_tune_unroll_{s}\", bitExact: true }})",
            .{ sp.default_tile, sp.default_unroll, sp.fn_name, sp.fn_name },
        );
    }
    try out.appendSlice(gpa, "\n});\n");
}

pub fn emitBridgeTuneMethods(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(gpa,
        \\    setTuneConfig(fnName, tileOrCfg, unrollArg) {
        \\      if (_disposed) throw new Error("Cannot configure tuning on a disposed HullProgram");
        \\      const space = HULL_TUNE_SPACES[fnName];
        \\      if (!space) throw new Error(`Unknown @tune function "${fnName}"`);
        \\      let tile;
        \\      let unroll;
        \\      if (typeof tileOrCfg === "number") {
        \\        if (typeof unrollArg !== "number") throw new Error("setTuneConfig(fnName, tile, unroll) requires numeric tile and unroll");
        \\        tile = tileOrCfg;
        \\        unroll = unrollArg;
        \\      } else if (tileOrCfg && typeof tileOrCfg === "object") {
        \\        tile = tileOrCfg.tile;
        \\        unroll = tileOrCfg.unroll;
        \\      } else {
        \\        throw new Error("setTuneConfig requires (fnName, tile, unroll) or (fnName, { tile?, unroll? })");
        \\      }
        \\      if (tile !== undefined && !space.tiles.includes(tile)) {
        \\        throw new Error(`Invalid tile ${tile} for "${fnName}" (allowed: ${space.tiles.join(", ")})`);
        \\      }
        \\      if (unroll !== undefined && !space.unrolls.includes(unroll)) {
        \\        throw new Error(`Invalid unroll ${unroll} for "${fnName}" (allowed: ${space.unrolls.join(", ")})`);
        \\      }
        \\      const setTile = tile !== undefined ? _ex[space.tileSetter] : null;
        \\      const setUnroll = unroll !== undefined ? _ex[space.unrollSetter] : null;
        \\      if (tile !== undefined && typeof setTile !== "function") {
        \\        throw new Error(`@tune export "${space.tileSetter}" is missing from Wasm module for "${fnName}" (function may have been pruned)`);
        \\      }
        \\      if (unroll !== undefined && typeof setUnroll !== "function") {
        \\        throw new Error(`@tune export "${space.unrollSetter}" is missing from Wasm module for "${fnName}" (function may have been pruned)`);
        \\      }
        \\      if (setTile) setTile(tile);
        \\      if (setUnroll) setUnroll(unroll);
        \\    },
        \\    getTuneConfig(fnName) {
        \\      if (_disposed) throw new Error("Cannot read tuning from a disposed HullProgram");
        \\      const space = HULL_TUNE_SPACES[fnName];
        \\      if (!space) throw new Error(`Unknown @tune function "${fnName}"`);
        \\      const getTile = _ex[`__hull_get_tune_tile_${fnName}`];
        \\      const getUnroll = _ex[`__hull_get_tune_unroll_${fnName}`];
        \\      if (typeof getTile !== "function" || typeof getUnroll !== "function") {
        \\        throw new Error(`@tune getter exports for "${fnName}" are missing from Wasm module (function may have been pruned)`);
        \\      }
        \\      return {
        \\        tile: getTile(),
        \\        unroll: getUnroll(),
        \\      };
        \\    },
        \\
    );
}

pub fn emitDtsTuneTypes(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(gpa,
        \\export interface HullCpuTuneSpace {
        \\  readonly fnName: string;
        \\  readonly tiles: readonly number[];
        \\  readonly unrolls: readonly number[];
        \\  readonly defaultTile: number;
        \\  readonly defaultUnroll: number;
        \\  readonly tileSetter: string;
        \\  readonly unrollSetter: string;
        \\  readonly bitExact: true;
        \\}
        \\
        \\export interface HullTuneConfig {
        \\  readonly tile?: number;
        \\  readonly unroll?: number;
        \\}
        \\
        \\export interface HullTuneConfigState {
        \\  readonly tile: number;
        \\  readonly unroll: number;
        \\}
        \\
        \\
    );
}

pub fn isCpuTunableFunc(f: *const pir.ProgFunc) bool {
    return f.tune_spec.has_tune and !f.is_compute;
}

pub fn isCpuTuneActive(f: *const pir.ProgFunc) bool {
    return f.tune_global_base != null;
}
