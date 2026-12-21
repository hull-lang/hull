//! Pure Layer 1 `.hull` `@shared fn` -> Rust emitter (`rust_shared_fn.zig`).
//! Lowers verified `@shared fn` declarations in topological order into zero-dependency
//! Rust `pub fn` items, emitting tiny inline math helpers only when referenced.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `rust_layout.zig`, `rust_math_helpers.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const Oom = std.mem.Allocator.Error;
const ExprType = mh.ExprType;
const ExprOut = mh.ExprOut;

const SharedDecl = struct { name: []const u8, start_tok: usize, body_start_tok: usize, end_tok: usize };
const WrapKind = enum(u8) { none, add, sub, mul };
const BinOp = struct { text: []const u8, prec: u8, tok_count: usize, non_assoc: bool = false, wrap_kind: WrapKind = .none };

pub const mapRustType = mh.mapRustType;

/// Appends Rust `pub fn` definitions for all `@shared fn` declarations in topological order,
/// preceded by only the inline math helpers actually referenced.
pub fn appendSharedFnsRust(gpa: std.mem.Allocator, out: *std.ArrayList(u8), source: []const u8, unit: *const syntax.ParsedUnit) Oom!u32 {
    const decls = &unit.parse.decls;
    const kinds, const is_shared = .{ decls.items(.kind), decls.items(.is_shared) };
    const name_ids, const start_toks = .{ decls.items(.name_id), decls.items(.start_tok) };
    const body_starts, const end_toks = .{ decls.items(.body_start_tok), decls.items(.end_tok) };

    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var shared: std.ArrayList(SharedDecl) = .empty;
    for (kinds, 0..) |k, di| if (k == .action and is_shared[di]) {
        try shared.append(arena, .{ .name = unit.pool.slice(name_ids[di]), .start_tok = start_toks[di], .body_start_tok = body_starts[di], .end_tok = end_toks[di] });
    };
    if (shared.items.len == 0) return 0;

    const order = try topoSortDecls(arena, source, &unit.tokens, shared.items);
    var used_helpers = mh.HelperSet.initEmpty();
    var fn_buf: std.ArrayList(u8) = .empty;
    defer fn_buf.deinit(gpa);

    for (order) |idx| {
        const d = shared.items[idx];
        var var_types: std.StringHashMapUnmanaged(ExprType) = .empty;
        var low: Lowerer = .{
            .gpa = gpa, .arena = arena, .source = source, .tokens = &unit.tokens,
            .tags = unit.tokens.items(.tag), .starts = unit.tokens.items(.start),
            .out = &fn_buf, .pos = d.body_start_tok + 1, .limit = d.end_tok -| 1,
            .helpers = &used_helpers, .var_types = &var_types,
        };
        try fn_buf.append(gpa, '\n');
        try low.emitHeader(d);
        try low.emitBlockBody(1);
        try fn_buf.appendSlice(gpa, "}\n");
    }

    try mh.emitUsedHelpers(gpa, out, used_helpers);
    try out.appendSlice(gpa, fn_buf.items);
    return @intCast(shared.items.len);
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
        var nxt = i + 1;
        while (nxt < lim and tags[nxt] == .comment) : (nxt += 1) {}
        if (nxt >= lim or tags[nxt] != .l_paren) continue;
        const callee = lexer.sliceOf(source, tokens, i);
        for (decls, 0..) |cand, ci| if (ci != idx and std.mem.eql(u8, cand.name, callee)) try topoVisit(arena, source, tokens, decls, ci, state, order);
    }
    state[idx] = 2;
    try order.append(arena, idx);
}

const Lowerer = struct {
    gpa: std.mem.Allocator, arena: std.mem.Allocator, source: []const u8,
    tokens: *const TokenList, tags: []const Tag, starts: []const u32,
    out: *std.ArrayList(u8), pos: usize, limit: usize,
    helpers: *mh.HelperSet, var_types: *std.StringHashMapUnmanaged(ExprType),

    fn skipComments(self: *Lowerer) void { while (self.pos < self.limit and self.tags[self.pos] == .comment) : (self.pos += 1) {} }
    fn peek(self: *Lowerer) Tag { self.skipComments(); return if (self.pos < self.limit) self.tags[self.pos] else .eof; }
    fn sliceAt(self: *const Lowerer, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    fn writeIndent(self: *Lowerer, depth: usize) Oom!void { for (0..depth) |_| try self.out.appendSlice(self.gpa, "    "); }

    fn fmtIdent(self: *const Lowerer, raw: []const u8) Oom![]const u8 {
        if (rust_layout.isRustKeyword(raw)) return std.fmt.allocPrint(self.arena, "r#{s}", .{raw});
        return raw;
    }

    fn emitHeader(self: *Lowerer, d: SharedDecl) Oom!void {
        try self.out.appendSlice(self.gpa, "pub fn ");
        try rust_layout.writeRustIdent(self.gpa, self.out, d.name);
        try self.out.append(self.gpa, '(');
        var i = d.start_tok;
        while (i < d.body_start_tok and self.tags[i] != .l_paren) : (i += 1) {}
        if (i < d.body_start_tok) {
            var depth: usize, var rp = .{ @as(usize, 0), i };
            while (rp < d.body_start_tok) : (rp += 1) {
                if (self.tags[rp] == .l_paren) depth += 1 else if (self.tags[rp] == .r_paren) { depth -= 1; if (depth == 0) break; }
            }
            var pi, var first = .{ i + 1, true };
            while (pi < rp) : (pi += 1) {
                if (self.tags[pi] == .comment or self.tags[pi] == .comma) continue;
                var col = pi + 1;
                while (col < rp and self.tags[col] == .comment) : (col += 1) {}
                if (col >= rp or self.tags[col] != .colon) continue;
                var ty = col + 1;
                while (ty < rp and self.tags[ty] == .comment) : (ty += 1) {}
                if (ty >= rp) break;
                const pname = self.sliceAt(pi);
                const tname = self.sliceAt(ty);
                try self.var_types.put(self.arena, pname, mh.parseExprType(tname));
                if (!first) try self.out.appendSlice(self.gpa, ", ");
                try rust_layout.writeRustIdent(self.gpa, self.out, pname);
                try self.out.print(self.gpa, ": {s}", .{mh.mapRustType(tname) orelse tname});
                first = false;
                pi = ty;
            }
            i = rp + 1;
        }
        try self.out.append(self.gpa, ')');
        while (i < d.body_start_tok) : (i += 1) if (self.tags[i] == .arrow) {
            var rt = i + 1;
            while (rt < d.body_start_tok and self.tags[rt] == .comment) : (rt += 1) {}
            if (rt < d.body_start_tok) if (mh.mapRustType(self.sliceAt(rt))) |rr| try self.out.print(self.gpa, " -> {s}", .{rr});
            break;
        };
        try self.out.appendSlice(self.gpa, " {\n");
    }

    fn emitBlockBody(self: *Lowerer, depth: usize) Oom!void { while (self.peek() != .eof and self.peek() != .r_brace) try self.emitStmt(depth); }
    fn emitBracedBlock(self: *Lowerer, depth: usize) Oom!void {
        if (self.peek() != .l_brace) return;
        self.pos += 1;
        try self.emitBlockBody(depth);
        if (self.peek() == .r_brace) self.pos += 1;
    }

    fn emitStmt(self: *Lowerer, depth: usize) Oom!void {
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
            .ident => {
                const w = self.sliceAt(self.pos);
                if (std.mem.eql(u8, w, "while")) {
                    self.pos += 1;
                    const cond = try self.parseExpr(1);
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
                    const lhs = try self.parseExpr(1);
                    try self.writeIndent(depth);
                    if (self.peekAssignOp()) |aop| {
                        self.pos += aop.tok_count;
                        const rhs = try self.parseExpr(1);
                        try self.out.print(self.gpa, "{s} {s} {s};\n", .{ lhs.text, aop.text, rhs.text });
                    } else {
                        try self.out.print(self.gpa, "{s};\n", .{lhs.text});
                    }
                }
            },
            else => self.pos += 1,
        }
    }

    fn emitLet(self: *Lowerer, depth: usize) Oom!void {
        self.pos += 1;
        const is_mut = self.peek() == .kw_mut;
        if (is_mut) self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit) return;
        const name = self.sliceAt(self.pos);
        self.pos += 1;
        var ty_str: ?[]const u8 = null;
        var vty: ExprType = .unknown;
        if (self.peek() == .colon) {
            self.pos += 1;
            self.skipComments();
            if (self.pos < self.limit) {
                const raw_t = self.sliceAt(self.pos);
                ty_str = mh.mapRustType(raw_t) orelse raw_t;
                vty = mh.parseExprType(raw_t);
                self.pos += 1;
            }
        }
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, if (is_mut) "let mut " else "let ");
        try rust_layout.writeRustIdent(self.gpa, self.out, name);
        if (ty_str) |ts| try self.out.print(self.gpa, ": {s}", .{ts});
        if (self.peek() == .eq) {
            self.pos += 1;
            const rhs = try self.parseExpr(1);
            if (vty == .unknown) vty = rhs.ty;
            try self.out.print(self.gpa, " = {s}", .{rhs.text});
        }
        try self.var_types.put(self.arena, name, vty);
        try self.out.appendSlice(self.gpa, ";\n");
    }

    fn emitIf(self: *Lowerer, depth: usize, is_else_if: bool) Oom!void {
        self.pos += 1;
        const cond = try self.parseExpr(1);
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

    fn emitFor(self: *Lowerer, depth: usize) Oom!void {
        self.pos += 1;
        self.skipComments();
        if (self.pos >= self.limit) return;
        const vname = self.sliceAt(self.pos);
        self.pos += 1;
        try self.var_types.put(self.arena, vname, .i32_t);
        if (self.peek() == .kw_in) self.pos += 1;
        const start_e = try self.parseExpr(1);
        var inclusive = false;
        if (self.peek() == .dot_dot) {
            const dd = self.pos;
            self.pos += 1;
            if (self.pos < self.limit and self.tags[self.pos] == .eq and self.starts[dd] + 2 == self.starts[self.pos]) {
                inclusive = true;
                self.pos += 1;
            }
        }
        const end_e = try self.parseExpr(1);
        try self.writeIndent(depth);
        const rname = try self.fmtIdent(vname);
        try self.out.print(self.gpa, "for {s} in (({s}) as i32){s}(({s}) as i32) {{\n", .{
            rname, start_e.text, if (inclusive) "..=" else "..", end_e.text,
        });
        try self.emitBracedBlock(depth + 1);
        try self.writeIndent(depth);
        try self.out.appendSlice(self.gpa, "}\n");
    }

    fn emitReturn(self: *Lowerer, depth: usize) Oom!void {
        const ret_tok = self.pos;
        self.pos += 1;
        const nxt = self.peek();
        try self.writeIndent(depth);
        if (nxt != .eof and nxt != .r_brace and !lexer.hasNewlineBetween(self.source, self.tokens, ret_tok, self.pos)) {
            try self.out.print(self.gpa, "return {s};\n", .{(try self.parseExpr(1)).text});
        } else {
            try self.out.appendSlice(self.gpa, "return;\n");
        }
    }

    fn peekAssignOp(self: *Lowerer) ?struct { text: []const u8, tok_count: usize } {
        self.skipComments();
        if (self.pos >= self.limit) return null;
        const p = self.pos;
        const adj = p + 1 < self.limit and self.starts[p] + 1 == self.starts[p + 1];
        return switch (self.tags[p]) {
            .eq => .{ .text = "=", .tok_count = 1 }, .plus_eq => .{ .text = "+=", .tok_count = 1 },
            .minus_eq => .{ .text = "-=", .tok_count = 1 }, .caret_eq => .{ .text = "^=", .tok_count = 1 },
            .star => if (adj and self.tags[p + 1] == .eq) .{ .text = "*=", .tok_count = 2 } else null,
            .slash => if (adj and self.tags[p + 1] == .eq) .{ .text = "/=", .tok_count = 2 } else null,
            .pipe => if (adj and self.tags[p + 1] == .eq) .{ .text = "|=", .tok_count = 2 } else null,
            .amp => if (adj and self.tags[p + 1] == .eq) .{ .text = "&=", .tok_count = 2 } else null,
            .lt => if (adj and self.tags[p + 1] == .lt_eq) .{ .text = "<<=", .tok_count = 2 } else null,
            .gt => if (adj and self.tags[p + 1] == .gt_eq) .{ .text = ">>=", .tok_count = 2 } else null,
            else => null,
        };
    }

    fn peekBinOp(self: *Lowerer) ?BinOp {
        self.skipComments();
        if (self.pos >= self.limit) return null;
        const p = self.pos;
        const adj = p + 1 < self.limit and self.starts[p] + 1 == self.starts[p + 1];
        return switch (self.tags[p]) {
            .kw_or => .{ .text = "||", .prec = 1, .tok_count = 1 }, .kw_and => .{ .text = "&&", .prec = 2, .tok_count = 1 },
            .pipe => if (adj and self.tags[p + 1] == .eq) null else .{ .text = "|", .prec = 3, .tok_count = 1 },
            .caret => .{ .text = "^", .prec = 4, .tok_count = 1 },
            .amp => if (adj and self.tags[p + 1] == .eq) null else .{ .text = "&", .prec = 5, .tok_count = 1 },
            .eq_eq => .{ .text = "==", .prec = 6, .tok_count = 1 }, .bang_eq => .{ .text = "!=", .prec = 6, .tok_count = 1 },
            .lt_eq => .{ .text = "<=", .prec = 7, .tok_count = 1 }, .gt_eq => .{ .text = ">=", .prec = 7, .tok_count = 1 },
            .lt => if (adj and self.tags[p + 1] == .lt) .{ .text = "<<", .prec = 8, .tok_count = 2 } else if (adj and self.tags[p + 1] == .lt_eq) null else .{ .text = "<", .prec = 7, .tok_count = 1 },
            .gt => if (adj and self.tags[p + 1] == .gt) .{ .text = ">>", .prec = 8, .tok_count = 2 } else if (adj and self.tags[p + 1] == .gt_eq) null else .{ .text = ">", .prec = 7, .tok_count = 1 },
            .plus => .{ .text = "+", .prec = 9, .tok_count = 1, .wrap_kind = .add },
            .minus => .{ .text = "-", .prec = 9, .tok_count = 1, .non_assoc = true, .wrap_kind = .sub },
            .star => if (adj and self.tags[p + 1] == .eq) null else .{ .text = "*", .prec = 10, .tok_count = 1, .wrap_kind = .mul },
            .slash => if (adj and self.tags[p + 1] == .eq) null else .{ .text = "/", .prec = 10, .tok_count = 1, .non_assoc = true },
            .percent => .{ .text = "%", .prec = 10, .tok_count = 1, .non_assoc = true },
            else => null,
        };
    }

    fn parseExpr(self: *Lowerer, min_prec: u8) Oom!ExprOut {
        var lhs = try self.parseUnary();
        while (true) {
            const op = self.peekBinOp() orelse break;
            if (op.prec < min_prec) break;
            self.pos += op.tok_count;
            const rhs = try self.parseExpr(op.prec + 1);
            const res_ty: ExprType = if (op.prec == 1 or op.prec == 2 or op.prec == 6 or op.prec == 7) .bool_t else if (lhs.ty != .unknown) lhs.ty else rhs.ty;
            if (op.wrap_kind != .none and mh.isIntType(lhs.ty)) {
                const meth: []const u8 = switch (op.wrap_kind) { .add => "wrapping_add", .sub => "wrapping_sub", .mul => "wrapping_mul", .none => unreachable };
                lhs = .{ .text = try std.fmt.allocPrint(self.arena, "({s}).{s}({s})", .{ lhs.text, meth, rhs.text }), .prec = 20, .ty = lhs.ty };
                continue;
            }
            const strict = op.prec <= 5 or op.prec == 8;
            const wrap_l = (strict and lhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and lhs.prec <= 8) or lhs.prec < op.prec;
            const wrap_r = (strict and rhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and rhs.prec <= 8) or rhs.prec < op.prec or (op.non_assoc and rhs.prec == op.prec);
            const lt = if (wrap_l) try std.fmt.allocPrint(self.arena, "({s})", .{lhs.text}) else lhs.text;
            const rt = if (wrap_r) try std.fmt.allocPrint(self.arena, "({s})", .{rhs.text}) else rhs.text;
            lhs = .{ .text = try std.fmt.allocPrint(self.arena, "{s} {s} {s}", .{ lt, op.text, rt }), .prec = op.prec, .ty = res_ty };
        }
        return lhs;
    }

    fn parseUnary(self: *Lowerer) Oom!ExprOut {
        const t = self.peek();
        if (t == .minus or t == .kw_not) {
            self.pos += 1;
            const v = try self.parseUnary();
            const sym: []const u8 = if (t == .minus) "-" else "!";
            const txt = if (v.prec >= 20) try std.fmt.allocPrint(self.arena, "{s}{s}", .{ sym, v.text }) else try std.fmt.allocPrint(self.arena, "{s}({s})", .{ sym, v.text });
            return .{ .text = txt, .prec = 15, .ty = if (t == .kw_not) .bool_t else v.ty };
        }
        var val = try self.parsePrimary();
        while (true) {
            const p = self.peek();
            if (p == .dot) {
                self.pos += 1;
                self.skipComments();
                if (self.pos >= self.limit) break;
                const fld = self.sliceAt(self.pos);
                self.pos += 1;
                if (fld.len == 1 and (fld[0] == 'x' or fld[0] == 'y' or fld[0] == 'z' or fld[0] == 'w')) {
                    const idx: u8 = switch (fld[0]) { 'x' => 0, 'y' => 1, 'z' => 2, else => 3 };
                    val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}[{d}]", .{ val.text, idx }), .prec = 20, .ty = .f32_t };
                } else {
                    val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ val.text, fld }), .prec = 20, .ty = .unknown };
                }
            } else if (p == .l_bracket) {
                self.pos += 1;
                const idx_e = try self.parseExpr(1);
                if (self.peek() == .r_bracket) self.pos += 1;
                val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}[({s}) as usize]", .{ val.text, idx_e.text }), .prec = 20, .ty = .unknown };
            } else if (p == .ident and std.mem.eql(u8, self.sliceAt(self.pos), "as")) {
                self.pos += 1;
                self.skipComments();
                if (self.pos >= self.limit) break;
                const raw_ty = self.sliceAt(self.pos);
                self.pos += 1;
                val = .{ .text = try std.fmt.allocPrint(self.arena, "(({s}) as {s})", .{ val.text, mh.mapRustType(raw_ty) orelse raw_ty }), .prec = 20, .ty = mh.parseExprType(raw_ty) };
            } else break;
        }
        return val;
    }

    fn parsePrimary(self: *Lowerer) Oom!ExprOut {
        switch (self.peek()) {
            .number => {
                const raw = self.sliceAt(self.pos);
                self.pos += 1;
                const num = try mh.cleanNumber(self.arena, raw);
                const ty: ExprType = if (std.mem.indexOfAny(u8, num, ".eE") != null) .f32_t else .unknown;
                return .{ .text = num, .prec = 20, .ty = ty };
            },
            .kw_true => { self.pos += 1; return .{ .text = "true", .prec = 20, .ty = .bool_t }; },
            .kw_false => { self.pos += 1; return .{ .text = "false", .prec = 20, .ty = .bool_t }; },
            .l_paren => {
                self.pos += 1;
                const inner = try self.parseExpr(1);
                if (self.peek() == .r_paren) self.pos += 1;
                return .{ .text = try std.fmt.allocPrint(self.arena, "({s})", .{inner.text}), .prec = 20, .ty = inner.ty };
            },
            .ident => {
                const name = self.sliceAt(self.pos);
                self.pos += 1;
                if (self.peek() == .l_paren) {
                    self.pos += 1;
                    var args: std.ArrayList(ExprOut) = .empty;
                    while (self.peek() != .r_paren and self.peek() != .eof) {
                        try args.append(self.arena, try self.parseExpr(1));
                        if (self.peek() == .comma) self.pos += 1 else break;
                    }
                    if (self.peek() == .r_paren) self.pos += 1;
                    return mh.lowerCallExpr(self.arena, self.helpers, name, args.items);
                }
                const rname = try self.fmtIdent(name);
                return .{ .text = rname, .prec = 20, .ty = self.var_types.get(name) orelse .unknown };
            },
            else => { if (self.pos < self.limit) self.pos += 1; return .{ .text = "0", .prec = 20 }; },
        }
    }
};
