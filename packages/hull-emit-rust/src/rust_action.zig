//! Pure Layer 1 `.hull` `pub action` & helper `fn` -> Rust emitter (`rust_action.zig`).
//! Lowers verified SoA actions into `pub fn <name>(...)` operating directly on `&mut <Table>Slab`
//! and `&<Table>Slab` references (matching `rust_layout.zig` byte-for-byte with zero JSON or
//! subprocess overhead). Gracefully skips actions that use unsupported web/DOM/effect constructs
//! with a clear comment without breaking layout or `@shared fn` emission.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");
const shared_fn = @import("rust_shared_fn.zig");
const stmt_mod = @import("rust_action_stmt.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const pir = emit_wasm.wasm_prog_ir;
const schema = ir.schema;

pub const ActionError = std.mem.Allocator.Error || error{UnsupportedAction};

pub const ActionHelper = enum(u4) {
    load_u8, load_i8, load_u16, load_i16, load_bool,
    store_u8, store_u16,
    load_u64, load_i64, load_f64,
    store_u64, store_i64, store_f64,
};
pub const ActionHelperSet = std.EnumSet(ActionHelper);

pub const ActionTy = enum(u8) {
    unknown, void_t, int_lit, i32_t, u32_t, i64_t, u64_t, f32_t, f64_t, bool_t, vec2_t, vec3_t, vec4_t, mat4_t,

    pub fn isInt(self: ActionTy) bool { return self == .i32_t or self == .u32_t or self == .i64_t or self == .u64_t; }
    pub fn isUnsigned(self: ActionTy) bool { return self == .u32_t or self == .u64_t; }
    pub fn isFloat(self: ActionTy) bool { return self == .f32_t or self == .f64_t; }
    pub fn isNumeric(self: ActionTy) bool { return self.isInt() or self.isFloat() or self == .int_lit; }

    pub fn rustName(self: ActionTy) []const u8 {
        return switch (self) {
            .i32_t, .int_lit => "i32", .u32_t => "u32", .i64_t => "i64", .u64_t => "u64",
            .f32_t => "f32", .f64_t => "f64", .bool_t => "bool",
            .vec2_t => "[f32; 2]", .vec3_t => "[f32; 3]", .vec4_t => "[f32; 4]", .mat4_t => "[[f32; 4]; 4]",
            .void_t, .unknown => "()",
        };
    }

    pub fn fromHull(name: []const u8) ?ActionTy {
        if (std.mem.eql(u8, name, "f32")) return .f32_t;
        if (std.mem.eql(u8, name, "f64")) return .f64_t;
        if (std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "i16") or std.mem.eql(u8, name, "i8")) return .i32_t;
        if (std.mem.eql(u8, name, "u32") or std.mem.eql(u8, name, "u16") or std.mem.eql(u8, name, "u8")) return .u32_t;
        if (std.mem.eql(u8, name, "i64")) return .i64_t;
        if (std.mem.eql(u8, name, "u64")) return .u64_t;
        if (std.mem.eql(u8, name, "bool")) return .bool_t;
        if (std.mem.eql(u8, name, "unit") or std.mem.eql(u8, name, "void")) return .void_t;
        if (std.mem.eql(u8, name, "Vec2")) return .vec2_t;
        if (std.mem.eql(u8, name, "Vec3")) return .vec3_t;
        if (std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat")) return .vec4_t;
        if (std.mem.eql(u8, name, "Mat4")) return .mat4_t;
        return null;
    }

    pub fn fromScalarCol(st: schema.ScalarType) ?ActionTy {
        return switch (st) {
            .f32_t => .f32_t, .f64_t => .f64_t, .i32_t, .i16_t, .i8_t => .i32_t,
            .u32_t, .u16_t, .u8_t, .enum_t => .u32_t, .i64_t => .i64_t, .u64_t => .u64_t,
            .bool_t => .bool_t, .vec2_t => .vec2_t, .vec4_t, .quat_t => .vec4_t, .mat4_t => .mat4_t,
            else => null,
        };
    }

    pub fn toMathTy(self: ActionTy) ?mh.ExprType {
        return switch (self) {
            .unknown => .unknown, .int_lit => .int_lit, .f32_t => .f32_t, .i32_t => .i32_t,
            .u32_t => .u32_t, .bool_t => .bool_t, .vec2_t => .vec2_t, .vec3_t => .vec3_t,
            .vec4_t => .vec4_t, .mat4_t => .mat4_t, else => null,
        };
    }

    pub fn fromMathTy(m: mh.ExprType) ActionTy {
        return switch (m) {
            .unknown => .unknown, .int_lit => .int_lit, .f32_t => .f32_t, .i32_t => .i32_t,
            .u32_t => .u32_t, .bool_t => .bool_t, .vec2_t => .vec2_t, .vec3_t => .vec3_t,
            .vec4_t => .vec4_t, .mat4_t => .mat4_t,
        };
    }
};

pub const AExpr = struct { text: []const u8, prec: u8, ty: ActionTy = .unknown };
pub const TableBinding = struct { hull_name: []const u8, rust_name: []const u8, table: *const pir.TableLayout, is_mut: bool };
pub const ActionParam = struct { name: []const u8, table_idx: ?u32, is_mut: bool, ty: ActionTy };
pub const ImplicitTable = struct { table: *const pir.TableLayout, is_mut: bool };
pub const ActionSig = struct {
    func: *const pir.ProgFunc,
    params: []const ActionParam,
    implicit_tables: []ImplicitTable,
    ret_ty: ActionTy,
    valid: bool = true,
};

pub fn isPackedSub32(st: schema.ScalarType) bool {
    return st == .u8_t or st == .i8_t or st == .u16_t or st == .i16_t or st == .bool_t or st == .enum_t;
}

pub fn findColumnIndex(tbl: *const pir.TableLayout, name: []const u8) ?usize {
    for (tbl.columns.items, 0..) |*c, ci| if (std.mem.eql(u8, c.name, name)) return ci;
    return null;
}

pub fn packedLoadHelper(st: schema.ScalarType) ?struct { helper: ActionHelper, fn_name: []const u8, ty: ActionTy } {
    return switch (st) {
        .u8_t, .enum_t => .{ .helper = .load_u8, .fn_name = "_hull_load_u8", .ty = .u32_t },
        .i8_t => .{ .helper = .load_i8, .fn_name = "_hull_load_i8", .ty = .i32_t },
        .u16_t => .{ .helper = .load_u16, .fn_name = "_hull_load_u16", .ty = .u32_t },
        .i16_t => .{ .helper = .load_i16, .fn_name = "_hull_load_i16", .ty = .i32_t },
        .bool_t => .{ .helper = .load_bool, .fn_name = "_hull_load_bool", .ty = .bool_t },
        else => null,
    };
}

pub fn vecLaneIndex(fld: []const u8, st: schema.ScalarType) ?u8 {
    const max: u8 = switch (st) { .vec2_t => 2, .vec3_t => 3, .vec4_t, .quat_t => 4, else => return null };
    if (fld.len != 1) return null;
    const lane: u8 = switch (fld[0]) { 'x', 'r' => 0, 'y', 'g' => 1, 'z', 'b' => 2, 'w', 'a' => 3, else => return null };
    return if (lane < max) lane else null;
}

pub fn zeroLiteral(ty: ActionTy) []const u8 {
    return switch (ty) {
        .f32_t => "0.0_f32", .f64_t => "0.0_f64", .i32_t => "0_i32", .u32_t => "0_u32",
        .i64_t => "0_i64", .u64_t => "0_u64", .bool_t => "false",
        .vec2_t => "[0.0_f32; 2]", .vec3_t => "[0.0_f32; 3]", .vec4_t => "[0.0_f32; 4]",
        .mat4_t => "[[0.0_f32; 4]; 4]", .void_t, .unknown, .int_lit => "()",
    };
}

pub fn emitUsedActionHelpers(gpa: std.mem.Allocator, out: *std.ArrayList(u8), used: ActionHelperSet) !void {
    if (used.count() == 0) return;
    try out.append(gpa, '\n');
    const need_load_u64 = used.contains(.load_u64) or used.contains(.load_i64) or used.contains(.load_f64);
    const need_store_u64 = used.contains(.store_u64) or used.contains(.store_i64) or used.contains(.store_f64);
    if (used.contains(.load_u8)) try out.appendSlice(gpa, "#[inline] fn _hull_load_u8(w: &[u32], i: usize) -> u32 { (w[i >> 2] >> (((i & 3) as u32) * 8)) & 0xFF }\n");
    if (used.contains(.load_i8)) try out.appendSlice(gpa, "#[inline] fn _hull_load_i8(w: &[u32], i: usize) -> i32 { (((w[i >> 2] >> (((i & 3) as u32) * 8)) & 0xFF) as u8 as i8) as i32 }\n");
    if (used.contains(.load_u16)) try out.appendSlice(gpa, "#[inline] fn _hull_load_u16(w: &[u32], i: usize) -> u32 { (w[i >> 1] >> (((i & 1) as u32) * 16)) & 0xFFFF }\n");
    if (used.contains(.load_i16)) try out.appendSlice(gpa, "#[inline] fn _hull_load_i16(w: &[u32], i: usize) -> i32 { (((w[i >> 1] >> (((i & 1) as u32) * 16)) & 0xFFFF) as u16 as i16) as i32 }\n");
    if (used.contains(.load_bool)) try out.appendSlice(gpa, "#[inline] fn _hull_load_bool(w: &[u32], i: usize) -> bool { ((w[i >> 2] >> (((i & 3) as u32) * 8)) & 1) != 0 }\n");
    if (used.contains(.store_u8)) try out.appendSlice(gpa, "#[inline] fn _hull_store_u8(w: &mut [u32], i: usize, v: u32) { let sh = ((i & 3) as u32) * 8; w[i >> 2] = (w[i >> 2] & !(0xFFu32 << sh)) | ((v & 0xFF) << sh); }\n");
    if (used.contains(.store_u16)) try out.appendSlice(gpa, "#[inline] fn _hull_store_u16(w: &mut [u32], i: usize, v: u32) { let sh = ((i & 1) as u32) * 16; w[i >> 1] = (w[i >> 1] & !(0xFFFFu32 << sh)) | ((v & 0xFFFF) << sh); }\n");
    if (need_load_u64) try out.appendSlice(gpa, "#[inline] fn _hull_load_u64(w: [u32; 2]) -> u64 { (w[0] as u64) | ((w[1] as u64) << 32) }\n");
    if (used.contains(.load_i64)) try out.appendSlice(gpa, "#[inline] fn _hull_load_i64(w: [u32; 2]) -> i64 { _hull_load_u64(w) as i64 }\n");
    if (used.contains(.load_f64)) try out.appendSlice(gpa, "#[inline] fn _hull_load_f64(w: [u32; 2]) -> f64 { f64::from_bits(_hull_load_u64(w)) }\n");
    if (need_store_u64) try out.appendSlice(gpa, "#[inline] fn _hull_store_u64(v: u64) -> [u32; 2] { [v as u32, (v >> 32) as u32] }\n");
    if (used.contains(.store_i64)) try out.appendSlice(gpa, "#[inline] fn _hull_store_i64(v: i64) -> [u32; 2] { _hull_store_u64(v as u64) }\n");
    if (used.contains(.store_f64)) try out.appendSlice(gpa, "#[inline] fn _hull_store_f64(v: f64) -> [u32; 2] { _hull_store_u64(v.to_bits()) }\n");
}

/// Lowers all non-`@shared`, non-`@compute` `action`/`fn` declarations into `out`, collecting
/// math helpers into `helpers` and packed/64-bit helpers into `action_helpers`.
/// Actions that use unsupported constructs are gracefully skipped with a comment.
pub fn appendActionsRust(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    layout: *const pir.SlabLayout,
    funcs: []const pir.ProgFunc,
    shared_sigs: *const std.StringHashMapUnmanaged(shared_fn.SharedFnSig),
    helpers: *mh.HelperSet,
    action_helpers: *ActionHelperSet,
) !u32 {
    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var shared_ret_types: std.StringHashMapUnmanaged(mh.ExprType) = .empty;
    var sit = shared_sigs.iterator();
    while (sit.next()) |e| try shared_ret_types.put(arena, e.key_ptr.*, e.value_ptr.ret_ty);

    var sigs: std.ArrayList(ActionSig) = .empty;
    var has_any_pub = false;
    for (funcs) |*f| {
        if (f.is_shared or f.is_compute) continue;
        if (f.is_pub) has_any_pub = true;
        const sig = buildSig(arena, source, unit, layout, f) catch {
            try sigs.append(arena, .{ .func = f, .params = &.{}, .implicit_tables = &.{}, .ret_ty = .void_t, .valid = false });
            continue;
        };
        try sigs.append(arena, sig);
    }
    if (sigs.items.len == 0) return 0;

    try propagateImplicitTables(arena, source, unit, layout, sigs.items);

    var emitted_bodies = try arena.alloc(?[]u8, sigs.items.len);
    var body_helpers = try arena.alloc(mh.HelperSet, sigs.items.len);
    var body_ahelpers = try arena.alloc(ActionHelperSet, sigs.items.len);
    var changed = true;
    while (changed) {
        changed = false;
        for (sigs.items, 0..) |*sig, si| {
            emitted_bodies[si] = null;
            if (!sig.valid) continue;
            var fn_buf: std.ArrayList(u8) = .empty;
            defer fn_buf.deinit(gpa);
            var hset = mh.HelperSet.initEmpty();
            var ahset = ActionHelperSet.initEmpty();
            lowerOneAction(gpa, arena, &fn_buf, source, unit, ir_mod, layout, sigs.items, sig, has_any_pub, shared_sigs, &shared_ret_types, &hset, &ahset) catch |err| switch (err) {
                error.UnsupportedAction => {
                    sig.valid = false;
                    changed = true;
                    continue;
                },
                error.OutOfMemory => return error.OutOfMemory,
            };
            emitted_bodies[si] = try arena.dupe(u8, fn_buf.items);
            body_helpers[si] = hset;
            body_ahelpers[si] = ahset;
        }
    }

    var count: u32 = 0;
    for (sigs.items, 0..) |sig, si| {
        if (emitted_bodies[si]) |body| {
            helpers.setUnion(body_helpers[si]);
            action_helpers.setUnion(body_ahelpers[si]);
            try out.appendSlice(gpa, body);
            count += 1;
        } else {
            try out.print(gpa, "\n// Skipped action `{s}`: uses construct not lowered to Rust\n", .{sig.func.name});
        }
    }
    return count;
}

fn buildSig(arena: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, layout: *const pir.SlabLayout, f: *const pir.ProgFunc) ActionError!ActionSig {
    if (f.ret_is_handle) return error.UnsupportedAction;
    var params: std.ArrayList(ActionParam) = .empty;
    for (f.params.items) |p| {
        if (p.is_handle) return error.UnsupportedAction;
        if (p.table_idx) |ti| {
            if (layout.tables.items[ti].is_gpu_only) return error.UnsupportedAction;
            try params.append(arena, .{ .name = p.name, .table_idx = ti, .is_mut = p.is_mut, .ty = .unknown });
        } else {
            const pty: ActionTy = if (p.enum_name != null) .u32_t else (ActionTy.fromHull(p.type_name) orelse return error.UnsupportedAction);
            try params.append(arena, .{ .name = p.name, .table_idx = null, .is_mut = false, .ty = pty });
        }
    }
    const ret_ty: ActionTy = if (f.ret_enum_name != null) .u32_t else switch (f.ret_type) {
        .void_t => .void_t, .i32_t => .i32_t, .u32_t => .u32_t, .i64_t => .i64_t,
        .u64_t => .u64_t, .f32_t => .f32_t, .f64_t => .f64_t, .bool_t => .bool_t,
    };

    var implicit: std.ArrayList(ImplicitTable) = .empty;
    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);
    const lim: usize = f.end_tok -| 1;
    var i: usize = f.body_start_tok + 1;
    while (i < lim) : (i += 1) {
        if (!pir.isContextualIdentTag(tags[i])) continue;
        const nxt = pir.skipComments(tags, i + 1, lim);
        if (nxt >= lim or tags[nxt] != .dot) continue;
        const w = lexer.sliceOf(source, &unit.tokens, i);
        const is_param = for (params.items) |p| {
            if (std.mem.eql(u8, p.name, w)) break true;
        } else false;
        if (is_param) continue;
        const tbl = layout.findTable(w) orelse continue;
        if (tbl.is_gpu_only) return error.UnsupportedAction;
        const is_write = ir.compute_sig.isWrite(tags, starts, nxt, lim);
        try addImplicitTable(arena, &implicit, tbl, is_write);
    }
    return .{ .func = f, .params = params.items, .implicit_tables = implicit.items, .ret_ty = ret_ty };
}

fn addImplicitTable(arena: std.mem.Allocator, list: *std.ArrayList(ImplicitTable), tbl: *const pir.TableLayout, is_mut: bool) !void {
    for (list.items) |*e| if (e.table == tbl) {
        if (is_mut) e.is_mut = true;
        return;
    };
    try list.append(arena, .{ .table = tbl, .is_mut = is_mut });
}

fn propagateImplicitTables(arena: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, layout: *const pir.SlabLayout, sigs: []ActionSig) !void {
    const tags = unit.tokens.items(.tag);
    var changed = true;
    while (changed) {
        changed = false;
        for (sigs) |*caller| {
            if (!caller.valid) continue;
            var list: std.ArrayList(ImplicitTable) = .empty;
            try list.appendSlice(arena, caller.implicit_tables);
            const lim: usize = caller.func.end_tok -| 1;
            for (caller.func.body_start_tok + 1..lim) |ti| {
                if (!pir.isContextualIdentTag(tags[ti])) continue;
                const nxt = pir.skipComments(tags, ti + 1, lim);
                if (nxt >= lim or tags[nxt] != .l_paren) continue;
                const cname = lexer.sliceOf(source, &unit.tokens, ti);
                for (sigs) |*callee| {
                    if (!callee.valid or !std.mem.eql(u8, callee.func.name, cname)) continue;
                    // Propagate callee's implicit global tables
                    for (callee.implicit_tables) |imp| {
                        const before_len = list.items.len;
                        var had_mut = false;
                        for (list.items) |e| if (e.table == imp.table) { had_mut = e.is_mut; };
                        try addImplicitTable(arena, &list, imp.table, imp.is_mut);
                        if (list.items.len != before_len or (imp.is_mut and !had_mut)) changed = true;
                    }
                    // Also detect global tables passed by name to callee's explicit table params
                    var arg_pos = pir.skipComments(tags, nxt + 1, lim);
                    for (callee.params) |cp| {
                        if (arg_pos >= lim or tags[arg_pos] == .r_paren) break;
                        if (cp.table_idx != null and pir.isContextualIdentTag(tags[arg_pos])) {
                            const aname = lexer.sliceOf(source, &unit.tokens, arg_pos);
                            const is_cparam = for (caller.params) |xp| {
                                if (std.mem.eql(u8, xp.name, aname)) break true;
                            } else false;
                            if (!is_cparam) if (layout.findTable(aname)) |tbl| if (!tbl.is_gpu_only) {
                                const before_len = list.items.len;
                                var had_mut = false;
                                for (list.items) |e| if (e.table == tbl) { had_mut = e.is_mut; };
                                try addImplicitTable(arena, &list, tbl, cp.is_mut);
                                if (list.items.len != before_len or (cp.is_mut and !had_mut)) changed = true;
                            };
                        }
                        // Advance to next comma at paren depth 0
                        var pd: usize = 0;
                        while (arg_pos < lim) : (arg_pos += 1) {
                            if (tags[arg_pos] == .l_paren) pd += 1 else if (tags[arg_pos] == .r_paren) {
                                if (pd == 0) break;
                                pd -= 1;
                            } else if (tags[arg_pos] == .comma and pd == 0) {
                                arg_pos = pir.skipComments(tags, arg_pos + 1, lim);
                                break;
                            }
                        }
                    }
                }
            }
            caller.implicit_tables = list.items;
        }
    }
}

fn lowerOneAction(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    layout: *const pir.SlabLayout,
    all_sigs: []const ActionSig,
    sig: *const ActionSig,
    has_any_pub: bool,
    shared_sigs: *const std.StringHashMapUnmanaged(shared_fn.SharedFnSig),
    shared_ret_types: *const std.StringHashMapUnmanaged(mh.ExprType),
    helpers: *mh.HelperSet,
    action_helpers: *ActionHelperSet,
) ActionError!void {
    var var_types: std.StringHashMapUnmanaged(ActionTy) = .empty;
    var tbl_bindings: std.ArrayList(TableBinding) = .empty;

    try out.append(gpa, '\n');
    const is_pub = if (has_any_pub) sig.func.is_pub else true;
    try out.appendSlice(gpa, if (is_pub) "pub fn " else "fn ");
    try rust_layout.writeRustIdent(gpa, out, sig.func.name);
    try out.append(gpa, '(');

    var first = true;
    for (sig.params) |p| {
        if (!first) try out.appendSlice(gpa, ", ");
        first = false;
        try rust_layout.writeRustIdent(gpa, out, p.name);
        if (p.table_idx) |ti| {
            const tbl = &layout.tables.items[ti];
            try out.print(gpa, ": {s}{s}Slab", .{ if (p.is_mut) "&mut " else "&", tbl.name });
            try tbl_bindings.append(arena, .{ .hull_name = p.name, .rust_name = p.name, .table = tbl, .is_mut = p.is_mut });
        } else {
            try out.print(gpa, ": {s}", .{p.ty.rustName()});
            try var_types.put(arena, p.name, p.ty);
        }
    }
    for (sig.implicit_tables) |imp| {
        if (!first) try out.appendSlice(gpa, ", ");
        first = false;
        try rust_layout.writeRustIdent(gpa, out, imp.table.name);
        try out.print(gpa, ": {s}{s}Slab", .{ if (imp.is_mut) "&mut " else "&", imp.table.name });
        try tbl_bindings.append(arena, .{ .hull_name = imp.table.name, .rust_name = imp.table.name, .table = imp.table, .is_mut = imp.is_mut });
    }
    try out.append(gpa, ')');
    if (sig.ret_ty != .void_t) try out.print(gpa, " -> {s}", .{sig.ret_ty.rustName()});
    try out.appendSlice(gpa, " {\n");

    var low: stmt_mod.ActionLowerer = .{
        .gpa = gpa, .arena = arena, .source = source, .tokens = &unit.tokens,
        .tags = unit.tokens.items(.tag), .starts = unit.tokens.items(.start),
        .ir_mod = ir_mod, .out = out,
        .pos = sig.func.body_start_tok + 1, .limit = sig.func.end_tok -| 1,
        .ret_ty = sig.ret_ty, .all_sigs = all_sigs, .table_bindings = tbl_bindings.items,
        .var_types = &var_types, .shared_sigs = shared_sigs, .shared_ret_types = shared_ret_types,
        .helpers = helpers, .action_helpers = action_helpers,
    };
    const ended_ret = try low.emitBlockBody(1);
    if (sig.ret_ty != .void_t and !ended_ret) {
        try low.writeIndent(1);
        try out.print(gpa, "{s}\n", .{zeroLiteral(sig.ret_ty)});
    }
    try out.appendSlice(gpa, "}\n");
}
