//! Pure Layer 1 `.hull` `@shared fn` -> Rust emitter (`rust_shared_fn.zig`).
//! Lowers verified `@shared fn` declarations in topological order into zero-dependency
//! Rust `pub fn` items, emitting tiny inline math helpers only when referenced.
//! Fails closed (`error.UnsupportedSyntax`) on unsupported statements or tokens.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `rust_layout.zig`, `rust_math_helpers.zig`, `rust_shared_expr.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");
const expr_mod = @import("rust_shared_expr.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const Oom = std.mem.Allocator.Error;
const ExprType = mh.ExprType;

pub const LowerError = expr_mod.LowerError;
pub const mapRustType = mh.mapRustType;
pub const SharedFnSig = struct { ret_ty: ExprType, param_tys: []const ExprType };

const SharedDecl = struct { name: []const u8, start_tok: usize, body_start_tok: usize, end_tok: usize };

fn skipCommentsFrom(tags: []const Tag, start: usize, lim: usize) usize {
    var i = start;
    while (i < lim and tags[i] == .comment) : (i += 1) {}
    return i;
}

/// Appends Rust `pub fn` definitions for all `@shared fn` declarations in topological order,
/// preceded by only the inline math helpers actually referenced.
pub fn appendSharedFnsRust(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) LowerError!u32 {
    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();
    var used_helpers = mh.HelperSet.initEmpty();
    var sigs: std.StringHashMapUnmanaged(SharedFnSig) = .empty;
    var fn_buf: std.ArrayList(u8) = .empty;
    defer fn_buf.deinit(gpa);
    const n = try appendSharedFnsRustCollect(gpa, arena, &fn_buf, source, unit, &used_helpers, &sigs);
    if (n == 0) return 0;
    try mh.emitUsedHelpers(gpa, out, used_helpers);
    try out.appendSlice(gpa, fn_buf.items);
    return n;
}

/// Lowers `@shared fn` declarations into `fn_buf` without emitting `_hull_*` helpers yet,
/// accumulating required helpers in `used_helpers` and signatures in `shared_sigs` (arena-backed).
pub fn appendSharedFnsRustCollect(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    fn_buf: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    used_helpers: *mh.HelperSet,
    shared_sigs: *std.StringHashMapUnmanaged(SharedFnSig),
) LowerError!u32 {
    const decls = &unit.parse.decls;
    var shared: std.ArrayList(SharedDecl) = .empty;
    for (decls.items(.kind), 0..) |k, di| {
        if (k == .action and decls.items(.is_shared)[di]) {
            try shared.append(arena, .{
                .name = unit.pool.slice(decls.items(.name_id)[di]),
                .start_tok = decls.items(.start_tok)[di],
                .body_start_tok = decls.items(.body_start_tok)[di],
                .end_tok = decls.items(.end_tok)[di],
            });
        }
    }
    if (shared.items.len == 0) return 0;

    var fn_ret_types: std.StringHashMapUnmanaged(ExprType) = .empty;
    const tags = unit.tokens.items(.tag);
    for (shared.items) |d| {
        const rty = parseDeclRetType(source, &unit.tokens, tags, d);
        const ptys = try parseDeclParamTypes(arena, source, &unit.tokens, tags, d);
        try fn_ret_types.put(arena, d.name, rty);
        try shared_sigs.put(arena, d.name, .{ .ret_ty = rty, .param_tys = ptys });
    }

    const order = try topoSortDecls(arena, source, &unit.tokens, shared.items);
    for (order) |idx| {
        const d = shared.items[idx];
        var var_types: std.StringHashMapUnmanaged(ExprType) = .empty;
        var low: Lowerer = .{
            .gpa = gpa, .arena = arena, .source = source, .tokens = &unit.tokens,
            .tags = tags, .starts = unit.tokens.items(.start), .out = fn_buf,
            .pos = d.body_start_tok + 1, .limit = d.end_tok -| 1,
            .ret_ty = fn_ret_types.get(d.name) orelse .unknown,
            .helpers = used_helpers, .var_types = &var_types, .fn_ret_types = &fn_ret_types,
        };
        try fn_buf.append(gpa, '\n');
        try low.emitHeader(d);
        try low.emitBlockBody(1);
        try fn_buf.appendSlice(gpa, "}\n");
    }
    return @intCast(shared.items.len);
}

fn parseDeclParamTypes(arena: std.mem.Allocator, source: []const u8, tokens: *const TokenList, tags: []const Tag, d: SharedDecl) Oom![]const ExprType {
    var list: std.ArrayList(ExprType) = .empty;
    var i = d.start_tok;
    while (i < d.body_start_tok and tags[i] != .l_paren) : (i += 1) {}
    if (i >= d.body_start_tok) return &.{};
    var depth: usize = 0;
    var rp = i;
    while (rp < d.body_start_tok) : (rp += 1) {
        if (tags[rp] == .l_paren) depth += 1 else if (tags[rp] == .r_paren) {
            depth -= 1;
            if (depth == 0) break;
        }
    }
    var pi = i + 1;
    while (pi < rp) : (pi += 1) {
        if (tags[pi] == .comment or tags[pi] == .comma) continue;
        const col = skipCommentsFrom(tags, pi + 1, rp);
        if (col >= rp or tags[col] != .colon) continue;
        const ty = skipCommentsFrom(tags, col + 1, rp);
        if (ty >= rp) break;
        try list.append(arena, mh.parseExprType(lexer.sliceOf(source, tokens, ty)));
        pi = ty;
    }
    return list.items;
}

fn parseDeclRetType(source: []const u8, tokens: *const TokenList, tags: []const Tag, d: SharedDecl) ExprType {
    var i = d.start_tok;
    while (i < d.body_start_tok) : (i += 1) {
        if (tags[i] == .arrow) {
            const rt = skipCommentsFrom(tags, i + 1, d.body_start_tok);
            if (rt < d.body_start_tok) return mh.parseExprType(lexer.sliceOf(source, tokens, rt));
            break;
        }
    }
    return .unknown;
}

fn topoSortDecls(arena: std.mem.Allocator, source: []const u8, tokens: *const TokenList, decls: []const SharedDecl) Oom![]usize {
    const state = try arena.alloc(u8, decls.len);
    @memset(state, 0);
    var order: std.ArrayList(usize) = .empty;
    for (0..decls.len) |i| try topoVisit(arena, source, tokens, decls, i, state, &order);
    return order.items;
}

fn topoVisit(arena: std.mem.Allocator, source: []const u8, tokens: *const TokenList, decls: []const SharedDecl, idx: usize, state: []u8, order: *std.ArrayList(usize)) Oom!void {
    if (state[idx] != 0) return;
    state[idx] = 1;
    const tags = tokens.items(.tag);
    const d = decls[idx];
    const lim = d.end_tok -| 1;
    for (d.body_start_tok + 1..lim) |i| {
        if (tags[i] != .ident) continue;
        const nxt = skipCommentsFrom(tags, i + 1, lim);
        if (nxt >= lim or tags[nxt] != .l_paren) continue;
        const callee = lexer.sliceOf(source, tokens, i);
        for (decls, 0..) |cand, ci| {
            if (ci != idx and std.mem.eql(u8, cand.name, callee)) {
                try topoVisit(arena, source, tokens, decls, ci, state, order);
            }
        }
    }
    state[idx] = 2;
    try order.append(arena, idx);
}

fn coerceBound(arena: std.mem.Allocator, e: mh.ExprOut, loop_ty: ExprType) Oom![]const u8 {
    if (e.ty == loop_ty) return e.text;
    return std.fmt.allocPrint(arena, "(({s}) as {s})", .{ e.text, mh.rustIntName(loop_ty) });
}

pub const Lowerer = struct {
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    starts: []const u32,
    out: *std.ArrayList(u8),
    pos: usize,
    limit: usize,
    ret_ty: ExprType,
    helpers: *mh.HelperSet,
    var_types: *std.StringHashMapUnmanaged(ExprType),
    fn_ret_types: *const std.StringHashMapUnmanaged(ExprType),

    pub fn skipComments(self: *Lowerer) void {
        self.pos = skipCommentsFrom(self.tags, self.pos, self.limit);
    }

    pub fn peek(self: *Lowerer) Tag {
        self.skipComments();
        return if (self.pos < self.limit) self.tags[self.pos] else .eof;
    }

    pub fn sliceAt(self: *const Lowerer, idx: usize) []const u8 {
        return lexer.sliceOf(self.source, self.tokens, idx);
    }

    fn writeIndent(self: *Lowerer, depth: usize) Oom!void {
        for (0..depth) |_| try self.out.appendSlice(self.gpa, "    ");
    }

    fn emitHeader(self: *Lowerer, d: SharedDecl) LowerError!void {
        try self.out.appendSlice(self.gpa, "pub fn ");
        try rust_layout.writeRustIdent(self.gpa, self.out, d.name);
        try self.out.append(self.gpa, '(');

        var i = d.start_tok;
        while (i < d.body_start_tok and self.tags[i] != .l_paren) : (i += 1) {}
        if (i < d.body_start_tok) {
            var depth: usize = 0;
            var rp = i;
            while (rp < d.body_start_tok) : (rp += 1) {
                if (self.tags[rp] == .l_paren) depth += 1 else if (self.tags[rp] == .r_paren) {
                    depth -= 1;
                    if (depth == 0) break;
                }
            }
            var pi = i + 1;
            var first = true;
            while (pi < rp) : (pi += 1) {
                if (self.tags[pi] == .comment or self.tags[pi] == .comma) continue;
                const col = skipCommentsFrom(self.tags, pi + 1, rp);
                if (col >= rp or self.tags[col] != .colon) continue;
                const ty = skipCommentsFrom(self.tags, col + 1, rp);
                if (ty >= rp) break;
                const pname = self.sliceAt(pi);
                const tname = self.sliceAt(ty);
                const mapped = mh.mapRustType(tname) orelse return error.UnsupportedSyntax;
                try self.var_types.put(self.arena, pname, mh.parseExprType(tname));
                if (!first) try self.out.appendSlice(self.gpa, ", ");
                try rust_layout.writeRustIdent(self.gpa, self.out, pname);
                try self.out.print(self.gpa, ": {s}", .{mapped});
                first = false;
                pi = ty;
            }
            i = rp + 1;
        }
        try self.out.append(self.gpa, ')');

        while (i < d.body_start_tok) : (i += 1) {
            if (self.tags[i] == .arrow) {
                const rt = skipCommentsFrom(self.tags, i + 1, d.body_start_tok);
                if (rt < d.body_start_tok) {
                    const rr = mh.mapRustType(self.sliceAt(rt)) orelse return error.UnsupportedSyntax;
                    try self.out.print(self.gpa, " -> {s}", .{rr});
                }
                break;
            }
        }
        try self.out.appendSlice(self.gpa, " {\n");
    }

    fn emitBlockBody(self: *Lowerer, depth: usize) LowerError!void {
        while (self.peek() != .eof and self.peek() != .r_brace) try self.emitStmt(depth);
    }

    fn emitBracedBlock(self: *Lowerer, depth: usize) LowerError!void {
        if (self.peek() != .l_brace) return error.UnsupportedSyntax;
        self.pos += 1;
        try self.emitBlockBody(depth);
        if (self.peek() != .r_brace) return error.UnsupportedSyntax;
        self.pos += 1;
    }

    fn emitStmt(self: *Lowerer, depth: usize) LowerError!void {
        switch (self.peek()) {
            .kw_let => try self.emitLet(depth),
            .kw_if => try self.emitIf(depth, false),
            .kw_for => try self.emitFor(depth),
            .kw_return => try self.emitReturn(depth),
            .l_brace => {
                try self.writeIndent(depth);
                try self.out.appendSlice(self.gpa, "{\n");
                try self.emitBracedBlock(depth + 1);
                try self.writeIndent(depth);
                try self.out.appendSlice(self.gpa, "}\n");
            },
            .ident => try self.emitIdentStmt(depth),
            else => return error.UnsupportedSyntax,
        }
    }

    fn emitIdentStmt(self: *Lowerer, depth: usize) LowerError!void {
        const w = self.sliceAt(self.pos);
        if (std.mem.eql(u8, w, "while")) {
            self.pos += 1;
            const cond = try expr_mod.parseExpr(self, 1, .bool_t);
            try self.writeIndent(depth);
            try self.out.print(self.gpa, "while {s} {{\n", .{cond.text});
            try self.emitBracedBlock(depth + 1);
            try self.writeIndent(depth);
            try self.out.appendSlice(self.gpa, "}\n");
        } else if (std.mem.eql(u8, w, "break") or std.mem.eql(u8, w, "continue")) {
            self.pos += 1;
            try self.writeIndent(depth);
            try self.out.print(self.gpa, "{s};\n", .{w});
        } else {
            const lhs = try expr_mod.parseExpr(self, 1, null);
            try self.writeIndent(depth);
            if (expr_mod.peekAssignOp(self)) |aop| {
                self.pos += aop.tok_count;
                const rhs = try expr_mod.parseExpr(self, 1, if (lhs.ty != .unknown) lhs.ty else null);
                try expr_mod.emitAssign(self, lhs, aop, rhs);
            } else {
                try self.out.print(self.gpa, "{s};\n", .{lhs.text});
            }
        }
    }

    fn emitLet(self: *Lowerer, depth: usize) LowerError!void {
        self.pos += 1;
        const is_mut = self.peek() == .kw_mut;
        if (is_mut) self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit or self.tags[self.pos] != .ident) return error.UnsupportedSyntax;
        const name = self.sliceAt(self.pos);
        self.pos += 1;

        var ty_str: ?[]const u8 = null;
        var vty: ExprType = .unknown;
        if (self.peek() == .colon) {
            self.pos += 1;
            self.skipComments();
            if (self.pos >= self.limit or self.tags[self.pos] != .ident) return error.UnsupportedSyntax;
            const raw_t = self.sliceAt(self.pos);
            ty_str = mh.mapRustType(raw_t) orelse return error.UnsupportedSyntax;
            vty = mh.parseExprType(raw_t);
            self.pos += 1;
        }
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, if (is_mut) "let mut " else "let ");
        try rust_layout.writeRustIdent(self.gpa, self.out, name);
        if (ty_str) |ts| try self.out.print(self.gpa, ": {s}", .{ts});
        if (self.peek() == .eq) {
            self.pos += 1;
            const rhs = try expr_mod.parseExpr(self, 1, if (vty != .unknown) vty else null);
            if ((vty == .u32_t and rhs.ty == .i32_t) or (vty == .i32_t and rhs.ty == .u32_t)) return error.UnsupportedSyntax;
            if (vty == .unknown) vty = if (rhs.ty == .int_lit) .i32_t else rhs.ty;
            try self.out.print(self.gpa, " = {s}", .{rhs.text});
        }
        try self.var_types.put(self.arena, name, vty);
        try self.out.appendSlice(self.gpa, ";\n");
    }

    fn emitIf(self: *Lowerer, depth: usize, is_else_if: bool) LowerError!void {
        self.pos += 1;
        const cond = try expr_mod.parseExpr(self, 1, .bool_t);
        if (!is_else_if) try self.writeIndent(depth);
        try self.out.print(self.gpa, "if {s} {{\n", .{cond.text});
        try self.emitBracedBlock(depth + 1);
        try self.writeIndent(depth);
        try self.out.append(self.gpa, '}');
        if (self.peek() == .kw_else) {
            self.pos += 1;
            if (self.peek() == .kw_if) {
                try self.out.appendSlice(self.gpa, " else ");
                try self.emitIf(depth, true);
                return;
            }
            try self.out.appendSlice(self.gpa, " else {\n");
            try self.emitBracedBlock(depth + 1);
            try self.writeIndent(depth);
            try self.out.append(self.gpa, '}');
        }
        try self.out.append(self.gpa, '\n');
    }

    fn emitFor(self: *Lowerer, depth: usize) LowerError!void {
        self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit or self.tags[self.pos] != .ident) return error.UnsupportedSyntax;
        const vname = self.sliceAt(self.pos);
        self.pos += 1;
        if (self.peek() != .kw_in) return error.UnsupportedSyntax;
        self.pos += 1;

        const start_e = try expr_mod.parseExpr(self, 1, null);
        if (self.peek() != .dot_dot) return error.UnsupportedSyntax;
        const dd = self.pos;
        self.pos += 1;
        var inclusive = false;
        if (self.pos < self.limit and self.tags[self.pos] == .eq and self.starts[dd] + 2 == self.starts[self.pos]) {
            inclusive = true;
            self.pos += 1;
        }
        const end_e = try expr_mod.parseExpr(self, 1, if (mh.isIntType(start_e.ty)) start_e.ty else null);

        const loop_ty: ExprType = if (end_e.ty == .u32_t or start_e.ty == .u32_t) .u32_t else .i32_t;
        const prev_ty = self.var_types.get(vname);
        try self.var_types.put(self.arena, vname, loop_ty);

        try self.writeIndent(depth);
        const rname = try rust_layout.fmtRustIdent(self.arena, vname);
        try self.out.print(self.gpa, "for {s} in {s}{s}{s} {{\n", .{
            rname,
            try coerceBound(self.arena, start_e, loop_ty),
            if (inclusive) "..=" else "..",
            try coerceBound(self.arena, end_e, loop_ty),
        });
        try self.emitBracedBlock(depth + 1);
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, "}\n");
        if (prev_ty) |pt| try self.var_types.put(self.arena, vname, pt) else _ = self.var_types.remove(vname);
    }

    fn emitReturn(self: *Lowerer, depth: usize) LowerError!void {
        const ret_tok = self.pos;
        self.pos += 1;
        const nxt = self.peek();
        try self.writeIndent(depth);
        if (nxt != .eof and nxt != .r_brace and !lexer.hasNewlineBetween(self.source, self.tokens, ret_tok, self.pos)) {
            const val = try expr_mod.parseExpr(self, 1, if (self.ret_ty != .unknown) self.ret_ty else null);
            if ((self.ret_ty == .u32_t and val.ty == .i32_t) or (self.ret_ty == .i32_t and val.ty == .u32_t)) return error.UnsupportedSyntax;
            try self.out.print(self.gpa, "return {s};\n", .{val.text});
        } else {
            try self.out.appendSlice(self.gpa, "return;\n");
        }
    }
};
