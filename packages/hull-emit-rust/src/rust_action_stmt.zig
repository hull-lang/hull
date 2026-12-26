//! Pure Layer 1 statement lowering for `.hull` `pub action` & helper `fn` -> Rust.
//! Lowers `let`/`let mut`, `if`/`else`, `for`, `while`, `break`/`continue`, `return`, `assert`,
//! scalar assignments, and SoA table column writes (32-bit, packed sub-32-bit, 64-bit, vector lanes).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");
const shared_fn = @import("rust_shared_fn.zig");
const act_mod = @import("rust_action.zig");
const expr_mod = @import("rust_action_expr.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const pir = emit_wasm.wasm_prog_ir;
const ActionError = act_mod.ActionError;
const ActionHelper = act_mod.ActionHelper;
const ActionHelperSet = act_mod.ActionHelperSet;
const ActionTy = act_mod.ActionTy;
const ActionSig = act_mod.ActionSig;
const TableBinding = act_mod.TableBinding;
const AExpr = act_mod.AExpr;

pub const ActionLowerer = struct {
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    source: []const u8,
    tokens: *const lexer.TokenList,
    tags: []const Tag,
    starts: []const u32,
    ir_mod: *const ir.IrModule,
    out: *std.ArrayList(u8),
    pos: usize,
    limit: usize,
    ret_ty: ActionTy,
    all_sigs: []const ActionSig,
    table_bindings: []const TableBinding,
    var_types: *std.StringHashMapUnmanaged(ActionTy),
    shared_sigs: *const std.StringHashMapUnmanaged(shared_fn.SharedFnSig),
    shared_ret_types: *const std.StringHashMapUnmanaged(mh.ExprType),
    helpers: *mh.HelperSet,
    action_helpers: *ActionHelperSet,

    pub fn skipComments(self: *ActionLowerer) void { self.pos = pir.skipComments(self.tags, self.pos, self.limit); }
    pub fn peek(self: *ActionLowerer) Tag { self.skipComments(); return if (self.pos < self.limit) self.tags[self.pos] else .eof; }
    pub fn sliceAt(self: *const ActionLowerer, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    pub fn writeIndent(self: *ActionLowerer, d: usize) !void { for (0..d) |_| try self.out.appendSlice(self.gpa, "    "); }

    pub fn findTableBinding(self: *const ActionLowerer, name: []const u8) ?TableBinding {
        for (self.table_bindings) |tb| if (std.mem.eql(u8, tb.hull_name, name)) return tb;
        return null;
    }

    pub fn findActionSig(self: *const ActionLowerer, name: []const u8) ?*const ActionSig {
        for (self.all_sigs) |*s| if (s.valid and std.mem.eql(u8, s.func.name, name)) return s;
        return null;
    }

    pub fn findEnumVariant(self: *ActionLowerer, enum_name: []const u8) ?AExpr {
        const save = self.pos;
        self.pos += 1; // `.`
        self.skipComments();
        if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) { self.pos = save; return null; }
        const vname = self.sliceAt(self.pos);
        for (self.ir_mod.enums.items) |*en| {
            if (!std.mem.eql(u8, en.name, enum_name)) continue;
            for (en.variants.items, 0..) |v, vi| {
                if (std.mem.eql(u8, v, vname)) {
                    self.pos += 1;
                    const txt = std.fmt.allocPrint(self.arena, "{d}_u32", .{vi}) catch return null;
                    return .{ .text = txt, .prec = 20, .ty = .u32_t };
                }
            }
        }
        self.pos = save;
        return null;
    }

    pub fn emitBlockBody(self: *ActionLowerer, depth: usize) ActionError!bool {
        var last_ret = false;
        while (self.peek() != .eof and self.peek() != .r_brace) last_ret = try self.emitStmt(depth);
        return last_ret;
    }

    fn emitBracedBlock(self: *ActionLowerer, depth: usize) ActionError!void {
        if (self.peek() != .l_brace) return error.UnsupportedAction;
        self.pos += 1;
        _ = try self.emitBlockBody(depth);
        if (self.peek() != .r_brace) return error.UnsupportedAction;
        self.pos += 1;
    }

    fn emitStmt(self: *ActionLowerer, depth: usize) ActionError!bool {
        switch (self.peek()) {
            .kw_let => { try self.emitLet(depth); return false; },
            .kw_if => { try self.emitIf(depth, false); return false; },
            .kw_for => { try self.emitFor(depth); return false; },
            .kw_return => { try self.emitReturn(depth); return true; },
            .kw_assert => {
                self.pos += 1;
                const cond = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .bool_t), .bool_t);
                try self.writeIndent(depth);
                try self.out.print(self.gpa, "assert!({s});\n", .{cond.text});
                return false;
            },
            .kw_emit, .kw_dispatch, .kw_match => return error.UnsupportedAction,
            .l_brace => {
                try self.writeIndent(depth);
                try self.out.appendSlice(self.gpa, "{\n");
                try self.emitBracedBlock(depth + 1);
                try self.writeIndent(depth);
                try self.out.appendSlice(self.gpa, "}\n");
                return false;
            },
            else => |t| if (pir.isContextualIdentTag(t)) {
                try self.emitIdentStmt(depth);
                return false;
            } else return error.UnsupportedAction,
        }
    }

    fn emitLet(self: *ActionLowerer, depth: usize) ActionError!void {
        self.pos += 1;
        const is_mut = self.peek() == .kw_mut;
        if (is_mut) self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) return error.UnsupportedAction;
        const name = self.sliceAt(self.pos);
        self.pos += 1;
        var vty: ActionTy = .unknown;
        if (self.peek() == .colon) {
            self.pos += 1;
            self.skipComments();
            if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) return error.UnsupportedAction;
            const raw_t = self.sliceAt(self.pos);
            vty = ActionTy.fromHull(raw_t) orelse blk: {
                for (self.ir_mod.enums.items) |*en| if (std.mem.eql(u8, en.name, raw_t)) break :blk ActionTy.u32_t;
                return error.UnsupportedAction;
            };
            self.pos += 1;
        }
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, if (is_mut) "let mut " else "let ");
        try rust_layout.writeRustIdent(self.gpa, self.out, name);
        if (self.peek() == .eq) {
            self.pos += 1;
            var rhs = try expr_mod.parseExpr(self, 1, if (vty != .unknown) vty else null);
            if (vty == .unknown) vty = if (rhs.ty == .int_lit) .i32_t else rhs.ty;
            rhs = try expr_mod.coerce(self.arena, rhs, vty);
            try self.out.print(self.gpa, ": {s} = {s};\n", .{ vty.rustName(), rhs.text });
        } else {
            if (vty == .unknown) vty = .i32_t;
            try self.out.print(self.gpa, ": {s} = {s};\n", .{ vty.rustName(), act_mod.zeroLiteral(vty) });
        }
        try self.var_types.put(self.arena, name, vty);
    }

    fn emitIf(self: *ActionLowerer, depth: usize, is_else_if: bool) ActionError!void {
        self.pos += 1;
        const cond = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .bool_t), .bool_t);
        if (!is_else_if) try self.writeIndent(depth);
        try self.out.print(self.gpa, "if {s} {{\n", .{cond.text});
        try self.emitBracedBlock(depth + 1);
        try self.writeIndent(depth);
        try self.out.append(self.gpa, '}');
        if (self.peek() == .kw_else) {
            self.pos += 1;
            if (self.peek() == .kw_if) {
                try self.out.appendSlice(self.gpa, " else ");
                return self.emitIf(depth, true);
            }
            try self.out.appendSlice(self.gpa, " else {\n");
            try self.emitBracedBlock(depth + 1);
            try self.writeIndent(depth);
            try self.out.append(self.gpa, '}');
        }
        try self.out.append(self.gpa, '\n');
    }

    fn emitFor(self: *ActionLowerer, depth: usize) ActionError!void {
        self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) return error.UnsupportedAction;
        const vname = self.sliceAt(self.pos);
        self.pos += 1;
        if (self.peek() != .kw_in) return error.UnsupportedAction;
        self.pos += 1;
        const start_e = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .i32_t), .i32_t);
        if (self.peek() != .dot_dot) return error.UnsupportedAction;
        const dd = self.pos;
        self.pos += 1;
        var inclusive = false;
        if (self.pos < self.limit and self.tags[self.pos] == .eq and self.starts[dd] + 2 == self.starts[self.pos]) {
            inclusive = true;
            self.pos += 1;
        }
        const end_e = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .i32_t), .i32_t);
        const prev_ty = self.var_types.get(vname);
        try self.var_types.put(self.arena, vname, .i32_t);
        try self.writeIndent(depth);
        const rname = try rust_layout.fmtRustIdent(self.arena, vname);
        try self.out.print(self.gpa, "for {s} in {s}{s}{s} {{\n", .{ rname, start_e.text, if (inclusive) "..=" else "..", end_e.text });
        try self.emitBracedBlock(depth + 1);
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, "}\n");
        if (prev_ty) |pt| try self.var_types.put(self.arena, vname, pt) else _ = self.var_types.remove(vname);
    }

    fn emitReturn(self: *ActionLowerer, depth: usize) ActionError!void {
        const ret_tok = self.pos;
        self.pos += 1;
        const nxt = self.peek();
        try self.writeIndent(depth);
        if (nxt != .eof and nxt != .r_brace and !lexer.hasNewlineBetween(self.source, self.tokens, ret_tok, self.pos)) {
            const val = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, self.ret_ty), self.ret_ty);
            try self.out.print(self.gpa, "return {s};\n", .{val.text});
        } else {
            try self.out.appendSlice(self.gpa, "return;\n");
        }
    }

    fn emitIdentStmt(self: *ActionLowerer, depth: usize) ActionError!void {
        const start_pos = self.pos;
        const w = self.sliceAt(self.pos);
        if (std.mem.eql(u8, w, "while")) {
            self.pos += 1;
            const cond = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .bool_t), .bool_t);
            try self.writeIndent(depth);
            try self.out.print(self.gpa, "while {s} {{\n", .{cond.text});
            try self.emitBracedBlock(depth + 1);
            try self.writeIndent(depth);
            try self.out.appendSlice(self.gpa, "}\n");
            return;
        }
        if (std.mem.eql(u8, w, "break") or std.mem.eql(u8, w, "continue")) {
            self.pos += 1;
            try self.writeIndent(depth);
            try self.out.print(self.gpa, "{s};\n", .{w});
            return;
        }
        self.pos += 1;
        if (self.peek() == .dot) {
            if (self.findTableBinding(w)) |tb| return self.emitTableAssign(depth, tb);
            return error.UnsupportedAction;
        }
        if (expr_mod.peekAssignOp(self)) |aop| {
            self.pos += aop.tok_count;
            const ty = self.var_types.get(w) orelse return error.UnsupportedAction;
            const rvar = try rust_layout.fmtRustIdent(self.arena, w);
            const rhs = try expr_mod.parseExpr(self, 1, ty);
            try self.writeIndent(depth);
            return self.emitAssignText(rvar, ty, aop, rhs);
        }
        self.pos = start_pos;
        const call = try expr_mod.parseExpr(self, 1, null);
        try self.writeIndent(depth);
        try self.out.print(self.gpa, "{s};\n", .{call.text});
    }

    fn emitAssignText(self: *ActionLowerer, target: []const u8, ty: ActionTy, aop: expr_mod.AssignOp, rhs: AExpr) ActionError!void {
        if (aop.wrap != .none and ty.isInt()) {
            const meth = expr_mod.wrapMethod(aop.wrap);
            if (aop.wrap == .shl or aop.wrap == .shr) {
                try self.out.print(self.gpa, "{s} = ({s}).{s}(({s}) as u32);\n", .{ target, target, meth, rhs.text });
            } else {
                const rc = try expr_mod.coerce(self.arena, rhs, ty);
                try self.out.print(self.gpa, "{s} = ({s}).{s}({s});\n", .{ target, target, meth, rc.text });
            }
            return;
        }
        const rc = try expr_mod.coerce(self.arena, rhs, ty);
        try self.out.print(self.gpa, "{s} {s} {s};\n", .{ target, aop.text, rc.text });
    }

    fn emitTableAssign(self: *ActionLowerer, depth: usize, tb: TableBinding) ActionError!void {
        if (!tb.is_mut) return error.UnsupportedAction;
        self.pos += 1; // `.`
        self.skipComments();
        if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) return error.UnsupportedAction;
        const fld = self.sliceAt(self.pos);
        self.pos += 1;
        const rvar = try rust_layout.fmtRustIdent(self.arena, tb.rust_name);

        if (std.mem.eql(u8, fld, "len") or std.mem.eql(u8, fld, "count")) {
            const aop = expr_mod.peekAssignOp(self) orelse return error.UnsupportedAction;
            self.pos += aop.tok_count;
            const rhs = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, .i32_t), .i32_t);
            try self.writeIndent(depth);
            if (aop.wrap != .none) {
                try self.out.print(self.gpa, "{s}._len = ({s}._len as i32).{s}({s}) as u32;\n", .{ rvar, rvar, expr_mod.wrapMethod(aop.wrap), rhs.text });
            } else if (std.mem.eql(u8, aop.text, "=")) {
                try self.out.print(self.gpa, "{s}._len = ({s}) as u32;\n", .{ rvar, rhs.text });
            } else {
                try self.out.print(self.gpa, "{s}._len = (({s}._len as i32) {s} ({s})) as u32;\n", .{ rvar, rvar, aop.text[0 .. aop.text.len - 1], rhs.text });
            }
            return;
        }

        const ci = act_mod.findColumnIndex(tb.table, fld) orelse return error.UnsupportedAction;
        const col = &tb.table.columns.items[ci];
        const rfld = try rust_layout.fmtRustIdent(self.arena, col.name);
        var idx_text: ?[]const u8 = null;
        if (self.peek() == .l_bracket) {
            self.pos += 1;
            const idx_e = try expr_mod.parseExpr(self, 1, .i32_t);
            if (self.peek() != .r_bracket) return error.UnsupportedAction;
            self.pos += 1;
            idx_text = idx_e.text;
        }

        var lane: ?u8 = null;
        if (self.peek() == .dot) {
            self.pos += 1;
            self.skipComments();
            if (self.pos >= self.limit or !pir.isWordTag(self.tags[self.pos])) return error.UnsupportedAction;
            lane = act_mod.vecLaneIndex(self.sliceAt(self.pos), col.elem_type) orelse return error.UnsupportedAction;
            self.pos += 1;
        }

        const aop = expr_mod.peekAssignOp(self) orelse return error.UnsupportedAction;
        self.pos += aop.tok_count;

        if (act_mod.isPackedSub32(col.elem_type)) {
            if (!rust_layout.packedFitsU32(tb.table, ci)) return error.UnsupportedAction;
            const words = @max(@as(u32, 1), (col.byte_size + 3) / 4);
            const info = act_mod.packedLoadHelper(col.elem_type) orelse return error.UnsupportedAction;
            const is_16 = col.elem_type == .u16_t or col.elem_type == .i16_t;
            self.action_helpers.insert(if (is_16) .store_u16 else .store_u8);
            const rhs = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, info.ty), info.ty);
            const idx = idx_text orelse "0";
            const store_fn = if (is_16) "_hull_store_u16" else "_hull_store_u8";
            const mut_slice = if (words == 1)
                try std.fmt.allocPrint(self.arena, "core::slice::from_mut(&mut {s}.{s})", .{ rvar, rfld })
            else
                try std.fmt.allocPrint(self.arena, "&mut {s}.{s}", .{ rvar, rfld });
            try self.writeIndent(depth);
            if (std.mem.eql(u8, aop.text, "=")) {
                try self.out.print(self.gpa, "{s}({s}, ({s}) as usize, ({s}) as u32);\n", .{ store_fn, mut_slice, idx, rhs.text });
            } else {
                self.action_helpers.insert(info.helper);
                const rd_slice = if (words == 1)
                    try std.fmt.allocPrint(self.arena, "core::slice::from_ref(&{s}.{s})", .{ rvar, rfld })
                else
                    try std.fmt.allocPrint(self.arena, "&{s}.{s}", .{ rvar, rfld });
                const cur = try std.fmt.allocPrint(self.arena, "{s}({s}, ({s}) as usize)", .{ info.fn_name, rd_slice, idx });
                const next = if (aop.wrap != .none)
                    try std.fmt.allocPrint(self.arena, "({s}).{s}({s})", .{ cur, expr_mod.wrapMethod(aop.wrap), rhs.text })
                else
                    try std.fmt.allocPrint(self.arena, "(({s}) {s} ({s}))", .{ cur, aop.text[0 .. aop.text.len - 1], rhs.text });
                try self.out.print(self.gpa, "{{ let _hi = ({s}) as usize; let _hv = ({s}) as u32; {s}({s}, _hi, _hv); }}\n", .{ idx, next, store_fn, mut_slice });
            }
            return;
        }

        const base = if (col.is_array or col.len > 1)
            try std.fmt.allocPrint(self.arena, "{s}.{s}[({s}) as usize]", .{ rvar, rfld, idx_text orelse "0" })
        else
            try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ rvar, rfld });

        if (col.elem_type == .f64_t or col.elem_type == .i64_t or col.elem_type == .u64_t) {
            const ety: ActionTy = switch (col.elem_type) { .f64_t => .f64_t, .i64_t => .i64_t, else => .u64_t };
            const s_h: ActionHelper = switch (col.elem_type) { .f64_t => .store_f64, .i64_t => .store_i64, else => .store_u64 };
            const s_fn = switch (col.elem_type) { .f64_t => "_hull_store_f64", .i64_t => "_hull_store_i64", else => "_hull_store_u64" };
            self.action_helpers.insert(s_h);
            const rhs = try expr_mod.coerce(self.arena, try expr_mod.parseExpr(self, 1, ety), ety);
            try self.writeIndent(depth);
            if (std.mem.eql(u8, aop.text, "=")) {
                try self.out.print(self.gpa, "{s} = {s}({s});\n", .{ base, s_fn, rhs.text });
            } else {
                const l_h: ActionHelper = switch (col.elem_type) { .f64_t => .load_f64, .i64_t => .load_i64, else => .load_u64 };
                const l_fn = switch (col.elem_type) { .f64_t => "_hull_load_f64", .i64_t => "_hull_load_i64", else => "_hull_load_u64" };
                self.action_helpers.insert(l_h);
                if (aop.wrap != .none and ety.isInt()) {
                    try self.out.print(self.gpa, "{s} = {s}({s}({s}).{s}({s}));\n", .{ base, s_fn, l_fn, base, expr_mod.wrapMethod(aop.wrap), rhs.text });
                } else {
                    try self.out.print(self.gpa, "{s} = {s}({s}({s}) {s} ({s}));\n", .{ base, s_fn, l_fn, base, aop.text[0 .. aop.text.len - 1], rhs.text });
                }
            }
            return;
        }

        const target = if (lane) |l| try std.fmt.allocPrint(self.arena, "{s}[{d}]", .{ base, l }) else base;
        const target_ty: ActionTy = if (lane != null) .f32_t else (ActionTy.fromScalarCol(col.elem_type) orelse return error.UnsupportedAction);
        const rhs = try expr_mod.parseExpr(self, 1, target_ty);
        try self.writeIndent(depth);
        try self.emitAssignText(target, target_ty, aop, rhs);
    }
};
