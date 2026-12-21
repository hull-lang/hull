//! Pure Layer 1 `.hull` `@shared fn` -> WGSL emitter (`wgsl_shared_fn.zig`).
//! Lowers verified `@shared fn` declarations into canonical, spec-valid WGSL appended
//! to `structs.wgsl` for zero-drift `// @hull-structs` shader injection.
//! Pure Layer 1: imports ONLY `std` and `hull_syntax` (ZERO `hull_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const Oom = std.mem.Allocator.Error;

const SharedDecl = struct { name: []const u8, start_tok: usize, body_start_tok: usize, end_tok: usize };
const ExprOut = struct { text: []const u8, prec: u8 };
const BinOp = struct { text: []const u8, prec: u8, tok_count: usize, non_assoc: bool = false };

pub fn hasSharedFunctions(unit: *const syntax.ParsedUnit) bool {
    for (unit.parse.decls.items(.is_shared)) |s| if (s) return true;
    return false;
}

pub fn mapWgslType(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "f32")) return "f32";
    if (std.mem.eql(u8, name, "i32")) return "i32";
    if (std.mem.eql(u8, name, "u32")) return "u32";
    if (std.mem.eql(u8, name, "bool")) return "bool";
    if (std.mem.eql(u8, name, "Vec2")) return "vec2<f32>";
    if (std.mem.eql(u8, name, "Vec3")) return "vec3<f32>";
    if (std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat")) return "vec4<f32>";
    if (std.mem.eql(u8, name, "Mat4")) return "mat4x4<f32>";
    return null;
}

/// Appends WGSL definitions for all `@shared fn` declarations in topological (callee-first) order.
pub fn appendSharedFnsWgsl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), source: []const u8, unit: *const syntax.ParsedUnit) Oom!u32 {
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
    for (order) |idx| {
        const d = shared.items[idx];
        var low: Lowerer = .{
            .gpa = gpa, .arena = arena, .source = source, .tokens = &unit.tokens,
            .tags = unit.tokens.items(.tag), .starts = unit.tokens.items(.start),
            .out = out, .pos = d.body_start_tok + 1, .limit = d.end_tok -| 1,
        };
        try out.append(gpa, '\n');
        try low.emitHeader(d);
        try low.emitBlockBody(1);
        try out.appendSlice(gpa, "}\n");
    }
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

    fn skipComments(self: *Lowerer) void { while (self.pos < self.limit and self.tags[self.pos] == .comment) : (self.pos += 1) {} }
    fn peek(self: *Lowerer) Tag { self.skipComments(); return if (self.pos < self.limit) self.tags[self.pos] else .eof; }
    fn sliceAt(self: *const Lowerer, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    fn writeIndent(self: *Lowerer, depth: usize) Oom!void { for (0..depth) |_| try self.out.appendSlice(self.gpa, "  "); }

    fn emitHeader(self: *Lowerer, d: SharedDecl) Oom!void {
        try self.out.print(self.gpa, "fn {s}(", .{d.name});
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
                const tname = self.sliceAt(ty);
                if (!first) try self.out.appendSlice(self.gpa, ", ");
                try self.out.print(self.gpa, "{s}: {s}", .{ self.sliceAt(pi), mapWgslType(tname) orelse tname });
                first = false; pi = ty;
            }
            i = rp + 1;
        }
        try self.out.append(self.gpa, ')');
        while (i < d.body_start_tok) : (i += 1) if (self.tags[i] == .arrow) {
            var rt = i + 1;
            while (rt < d.body_start_tok and self.tags[rt] == .comment) : (rt += 1) {}
            if (rt < d.body_start_tok) if (mapWgslType(self.sliceAt(rt))) |wr| try self.out.print(self.gpa, " -> {s}", .{wr});
            break;
        };
        try self.out.appendSlice(self.gpa, " {\n");
    }

    fn emitBlockBody(self: *Lowerer, depth: usize) Oom!void { while (self.peek() != .eof and self.peek() != .r_brace) try self.emitStmt(depth); }
    fn emitBracedBlock(self: *Lowerer, depth: usize) Oom!void {
        if (self.peek() != .l_brace) return;
        self.pos += 1; try self.emitBlockBody(depth);
        if (self.peek() == .r_brace) self.pos += 1;
    }

    fn emitStmt(self: *Lowerer, depth: usize) Oom!void {
        switch (self.peek()) {
            .kw_let => try self.emitLet(depth), .kw_if => try self.emitIf(depth, false),
            .kw_for => try self.emitFor(depth), .kw_return => try self.emitReturn(depth),
            .l_brace => { try self.writeIndent(depth); try self.out.appendSlice(self.gpa, "{\n"); try self.emitBracedBlock(depth + 1); try self.writeIndent(depth); try self.out.appendSlice(self.gpa, "}\n"); },
            .ident => {
                const w = self.sliceAt(self.pos);
                if (std.mem.eql(u8, w, "while")) {
                    self.pos += 1; const cond = try self.parseExpr(1);
                    try self.writeIndent(depth); try self.out.print(self.gpa, "while ({s}) {{\n", .{cond.text});
                    try self.emitBracedBlock(depth + 1); try self.writeIndent(depth); try self.out.appendSlice(self.gpa, "}\n");
                } else if (std.mem.eql(u8, w, "break") or std.mem.eql(u8, w, "continue")) {
                    self.pos += 1; try self.writeIndent(depth); try self.out.print(self.gpa, "{s};\n", .{w});
                } else {
                    const lhs = try self.parseExpr(1); try self.writeIndent(depth);
                    if (self.peekAssignOp()) |aop| {
                        self.pos += aop.tok_count;
                        try self.out.print(self.gpa, "{s} {s} {s};\n", .{ lhs.text, aop.text, (try self.parseExpr(1)).text });
                    } else try self.out.print(self.gpa, "{s};\n", .{lhs.text});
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
        const name = self.sliceAt(self.pos); self.pos += 1;
        var ty_str: ?[]const u8 = null;
        if (self.peek() == .colon) {
            self.pos += 1; self.skipComments();
            if (self.pos < self.limit) { ty_str = mapWgslType(self.sliceAt(self.pos)) orelse self.sliceAt(self.pos); self.pos += 1; }
        }
        try self.writeIndent(depth);
        try self.out.print(self.gpa, "{s} {s}", .{ if (is_mut) "var" else "let", name });
        if (ty_str) |ts| try self.out.print(self.gpa, ": {s}", .{ts});
        if (self.peek() == .eq) { self.pos += 1; try self.out.print(self.gpa, " = {s}", .{(try self.parseExpr(1)).text}); }
        try self.out.appendSlice(self.gpa, ";\n");
    }

    fn emitIf(self: *Lowerer, depth: usize, is_else_if: bool) Oom!void {
        self.pos += 1; const cond = try self.parseExpr(1);
        if (!is_else_if) try self.writeIndent(depth);
        try self.out.print(self.gpa, "if ({s}) {{\n", .{cond.text});
        try self.emitBracedBlock(depth + 1); try self.writeIndent(depth); try self.out.append(self.gpa, '}');
        if (self.peek() == .kw_else) {
            self.pos += 1;
            if (self.peek() == .kw_if) { try self.out.appendSlice(self.gpa, " else "); try self.emitIf(depth, true); return; }
            try self.out.appendSlice(self.gpa, " else {\n");
            try self.emitBracedBlock(depth + 1); try self.writeIndent(depth); try self.out.append(self.gpa, '}');
        }
        try self.out.append(self.gpa, '\n');
    }

    fn emitFor(self: *Lowerer, depth: usize) Oom!void {
        self.pos += 1; self.skipComments();
        if (self.pos >= self.limit) return;
        const vname = self.sliceAt(self.pos); self.pos += 1;
        if (self.peek() == .kw_in) self.pos += 1;
        const start_e = try self.parseExpr(1);
        var inclusive = false;
        if (self.peek() == .dot_dot) {
            const dd = self.pos; self.pos += 1;
            if (self.pos < self.limit and self.tags[self.pos] == .eq and self.starts[dd] + 2 == self.starts[self.pos]) { inclusive = true; self.pos += 1; }
        }
        const end_e = try self.parseExpr(1);
        try self.writeIndent(depth);
        try self.out.print(self.gpa, "for (var {s}: i32 = {s}; {s} {s} {s}; {s} += 1) {{\n", .{ vname, start_e.text, vname, if (inclusive) "<=" else "<", end_e.text, vname });
        try self.emitBracedBlock(depth + 1); try self.writeIndent(depth); try self.out.appendSlice(self.gpa, "}\n");
    }

    fn emitReturn(self: *Lowerer, depth: usize) Oom!void {
        const ret_tok = self.pos;
        self.pos += 1;
        const nxt = self.peek();
        try self.writeIndent(depth);
        if (nxt != .eof and nxt != .r_brace and !lexer.hasNewlineBetween(self.source, self.tokens, ret_tok, self.pos)) {
            try self.out.print(self.gpa, "return {s};\n", .{(try self.parseExpr(1)).text});
        } else try self.out.appendSlice(self.gpa, "return;\n");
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
            .plus => .{ .text = "+", .prec = 9, .tok_count = 1 }, .minus => .{ .text = "-", .prec = 9, .tok_count = 1, .non_assoc = true },
            .star => if (adj and self.tags[p + 1] == .eq) null else .{ .text = "*", .prec = 10, .tok_count = 1 },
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
            const strict = op.prec <= 5 or op.prec == 8;
            const wrap_l = (strict and lhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and lhs.prec <= 8) or lhs.prec < op.prec;
            const wrap_r = (strict and rhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and rhs.prec <= 8) or rhs.prec < op.prec or (op.non_assoc and rhs.prec == op.prec);
            const lt = if (wrap_l) try std.fmt.allocPrint(self.arena, "({s})", .{lhs.text}) else lhs.text;
            const rt = if (wrap_r) try std.fmt.allocPrint(self.arena, "({s})", .{rhs.text}) else rhs.text;
            lhs = .{ .text = try std.fmt.allocPrint(self.arena, "{s} {s} {s}", .{ lt, op.text, rt }), .prec = op.prec };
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
            return .{ .text = txt, .prec = 15 };
        }
        var val = try self.parsePrimary();
        while (true) {
            const p = self.peek();
            if (p == .dot) {
                self.pos += 1; self.skipComments();
                if (self.pos >= self.limit) break;
                val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ val.text, self.sliceAt(self.pos) }), .prec = 20 };
                self.pos += 1;
            } else if (p == .l_bracket) {
                self.pos += 1;
                const idx_e = try self.parseExpr(1);
                if (self.peek() == .r_bracket) self.pos += 1;
                val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}[{s}]", .{ val.text, idx_e.text }), .prec = 20 };
            } else if (p == .ident and std.mem.eql(u8, self.sliceAt(self.pos), "as")) {
                self.pos += 1; self.skipComments();
                if (self.pos >= self.limit) break;
                const raw_ty = self.sliceAt(self.pos);
                self.pos += 1;
                val = .{ .text = try std.fmt.allocPrint(self.arena, "{s}({s})", .{ mapWgslType(raw_ty) orelse raw_ty, val.text }), .prec = 20 };
            } else break;
        }
        return val;
    }

    fn parsePrimary(self: *Lowerer) Oom!ExprOut {
        switch (self.peek()) {
            .number => { const raw = self.sliceAt(self.pos); self.pos += 1; return .{ .text = try cleanNumber(self.arena, raw), .prec = 20 }; },
            .kw_true => { self.pos += 1; return .{ .text = "true", .prec = 20 }; },
            .kw_false => { self.pos += 1; return .{ .text = "false", .prec = 20 }; },
            .l_paren => {
                self.pos += 1;
                const inner = try self.parseExpr(1);
                if (self.peek() == .r_paren) self.pos += 1;
                return .{ .text = try std.fmt.allocPrint(self.arena, "({s})", .{inner.text}), .prec = 20 };
            },
            .ident => {
                const name = self.sliceAt(self.pos);
                self.pos += 1;
                if (self.peek() == .l_paren) {
                    self.pos += 1;
                    var buf: std.ArrayList(u8) = .empty;
                    try buf.appendSlice(self.arena, mapWgslType(name) orelse name);
                    try buf.append(self.arena, '(');
                    var first = true;
                    while (self.peek() != .r_paren and self.peek() != .eof) {
                        if (!first) try buf.appendSlice(self.arena, ", ");
                        try buf.appendSlice(self.arena, (try self.parseExpr(1)).text);
                        first = false;
                        if (self.peek() == .comma) self.pos += 1 else break;
                    }
                    if (self.peek() == .r_paren) self.pos += 1;
                    try buf.append(self.arena, ')');
                    return .{ .text = buf.items, .prec = 20 };
                }
                return .{ .text = name, .prec = 20 };
            },
            else => { if (self.pos < self.limit) self.pos += 1; return .{ .text = "0", .prec = 20 }; },
        }
    }
};

fn cleanNumber(arena: std.mem.Allocator, raw: []const u8) Oom![]const u8 {
    if (std.mem.indexOfScalar(u8, raw, '_') == null) return raw;
    var buf: std.ArrayList(u8) = .empty;
    for (raw) |c| if (c != '_') try buf.append(arena, c);
    return buf.items;
}
