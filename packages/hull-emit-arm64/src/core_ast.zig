//! Pure Layer 1 Slab Core function parser producing a flat, zero-pointer DOD AST.
//! Tokenizes with `slab_syntax.lexer.lex` (zero changes to `hull-syntax`, zero OS I/O).
//! Supports multi-function modules (`fn name(a: i64, ...) -> i64`), `let`/`mut` locals,
//! `=`/`+=`/`-=` assignment, `if`/`else if`/`else`, `while`, `return`, recursion,
//! and full arithmetic/comparison/bitwise/shift/logical expressions.

const std = @import("std");
const slab_syntax = @import("hull_syntax");

const lexer = slab_syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const ParseError = error{
    OutOfMemory,
    SyntaxError,
    DuplicateFunction,
    InvalidInteger,
};

pub const BinOp = enum(u8) {
    add, sub, mul, div, mod,
    bit_and, bit_or, bit_xor, shl, shr,
    eq, ne, lt, le, gt, ge,
    log_and, log_or,
};

pub const UnaryOp = enum(u8) { neg, log_not };
pub const AssignOp = enum(u8) { set, add_set, sub_set };

pub const Expr = union(enum) {
    int_lit: i64,
    ident: []const u8,
    unary: struct { op: UnaryOp, operand: u32 },
    binary: struct { op: BinOp, lhs: u32, rhs: u32 },
    call: struct { callee: []const u8, args_start: u32, args_len: u32 },
};

pub const BlockSpan = struct { start: u32, len: u32 };

pub const Stmt = union(enum) {
    let_decl: struct { name: []const u8, is_mut: bool, init: u32 },
    assign: struct { name: []const u8, op: AssignOp, value: u32 },
    if_stmt: struct { cond: u32, then_blk: BlockSpan, else_blk: BlockSpan },
    while_stmt: struct { cond: u32, body: BlockSpan },
    return_stmt: u32,
    expr_stmt: u32,
};

pub const FnDecl = struct {
    name: []const u8,
    params_start: u32,
    params_len: u32,
    body: BlockSpan,
};

pub const CoreModule = struct {
    funcs: std.ArrayList(FnDecl) = .empty,
    params: std.ArrayList([]const u8) = .empty,
    stmts: std.ArrayList(Stmt) = .empty,
    stmt_lists: std.ArrayList(u32) = .empty,
    exprs: std.ArrayList(Expr) = .empty,
    arg_lists: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *CoreModule, gpa: std.mem.Allocator) void {
        self.funcs.deinit(gpa);
        self.params.deinit(gpa);
        self.stmts.deinit(gpa);
        self.stmt_lists.deinit(gpa);
        self.exprs.deinit(gpa);
        self.arg_lists.deinit(gpa);
    }

    pub fn findFunc(self: *const CoreModule, name: []const u8) ?u32 {
        for (self.funcs.items, 0..) |f, i| {
            if (std.mem.eql(u8, f.name, name)) return @intCast(i);
        }
        return null;
    }
};

pub fn parseCoreModule(gpa: std.mem.Allocator, source: []const u8) ParseError!CoreModule {
    var tokens = try lexer.lex(gpa, source);
    defer tokens.deinit(gpa);

    var mod: CoreModule = .{};
    errdefer mod.deinit(gpa);

    var p: Parser = .{
        .gpa = gpa,
        .source = source,
        .tokens = &tokens,
        .tags = tokens.items(.tag),
        .starts = tokens.items(.start),
        .mod = &mod,
    };

    p.skipComments();
    while (p.peek() != .eof) {
        if (p.peek() == .kw_pub) {
            p.pos += 1;
            p.skipComments();
        }
        try p.parseFn();
        p.skipComments();
    }
    return mod;
}

const Parser = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    starts: []const u32,
    pos: usize = 0,
    mod: *CoreModule,

    fn skipComments(self: *Parser) void {
        while (self.pos < self.tags.len and self.tags[self.pos] == .comment) : (self.pos += 1) {}
    }
    fn peek(self: *const Parser) Tag { return if (self.pos < self.tags.len) self.tags[self.pos] else .eof; }
    fn peekAt(self: *const Parser, off: usize) Tag { return if (self.pos + off < self.tags.len) self.tags[self.pos + off] else .eof; }
    fn slice(self: *const Parser, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    fn isIdentWord(self: *const Parser, word: []const u8) bool { return self.peek() == .ident and std.mem.eql(u8, self.slice(self.pos), word); }
    fn isPercent(self: *const Parser) bool { return self.peek() == .percent or (self.peek() == .invalid and self.starts[self.pos] < self.source.len and self.source[self.starts[self.pos]] == '%'); }
    fn isShiftOp(self: *const Parser, tag: Tag) bool {
        return self.pos + 1 < self.tags.len and self.tags[self.pos] == tag and
            self.tags[self.pos + 1] == tag and self.starts[self.pos + 1] == self.starts[self.pos] + 1;
    }
    fn expect(self: *Parser, tag: Tag) ParseError!void {
        self.skipComments();
        if (self.peek() != tag) return error.SyntaxError;
        self.pos += 1;
    }
    fn addExpr(self: *Parser, e: Expr) ParseError!u32 {
        const id: u32 = @intCast(self.mod.exprs.items.len);
        try self.mod.exprs.append(self.gpa, e);
        return id;
    }
    fn addStmt(self: *Parser, s: Stmt) ParseError!u32 {
        const id: u32 = @intCast(self.mod.stmts.items.len);
        try self.mod.stmts.append(self.gpa, s);
        return id;
    }

    fn parseFn(self: *Parser) ParseError!void {
        if (!self.isIdentWord("fn")) return error.SyntaxError;
        self.pos += 1;
        self.skipComments();
        if (self.peek() != .ident) return error.SyntaxError;
        const name = self.slice(self.pos);
        if (self.mod.findFunc(name) != null) return error.DuplicateFunction;
        self.pos += 1;

        try self.expect(.l_paren);
        const params_start: u32 = @intCast(self.mod.params.items.len);
        self.skipComments();
        while (self.peek() != .r_paren and self.peek() != .eof) {
            if (self.peek() == .kw_mut) {
                self.pos += 1;
                self.skipComments();
            }
            if (self.peek() != .ident) return error.SyntaxError;
            const pname = self.slice(self.pos);
            self.pos += 1;
            self.skipComments();
            if (self.peek() == .colon) {
                self.pos += 1;
                try self.skipTypeName();
            }
            try self.mod.params.append(self.gpa, pname);
            self.skipComments();
            if (self.peek() == .comma) {
                self.pos += 1;
                self.skipComments();
            } else break;
        }
        try self.expect(.r_paren);
        const params_len: u32 = @intCast(self.mod.params.items.len - params_start);

        self.skipComments();
        if (self.peek() == .arrow) {
            self.pos += 1;
            try self.skipTypeName();
        }
        const body = try self.parseBlock();
        try self.mod.funcs.append(self.gpa, .{
            .name = name,
            .params_start = params_start,
            .params_len = params_len,
            .body = body,
        });
    }

    fn skipTypeName(self: *Parser) ParseError!void {
        self.skipComments();
        if (self.peek() == .kw_mut) {
            self.pos += 1;
            self.skipComments();
        }
        if (self.peek() != .ident) return error.SyntaxError;
        self.pos += 1;
    }

    fn parseBlock(self: *Parser) ParseError!BlockSpan {
        try self.expect(.l_brace);
        var local_stmts: std.ArrayList(u32) = .empty;
        defer local_stmts.deinit(self.gpa);

        self.skipComments();
        while (self.peek() != .r_brace and self.peek() != .eof) {
            const sid = try self.parseStmt();
            try local_stmts.append(self.gpa, sid);
            self.skipComments();
        }
        try self.expect(.r_brace);

        const start: u32 = @intCast(self.mod.stmt_lists.items.len);
        try self.mod.stmt_lists.appendSlice(self.gpa, local_stmts.items);
        return .{ .start = start, .len = @intCast(local_stmts.items.len) };
    }

    fn parseStmt(self: *Parser) ParseError!u32 {
        self.skipComments();
        switch (self.peek()) {
            .kw_let => return self.parseLetStmt(),
            .kw_if => return self.parseIfStmt(),
            .kw_return => {
                self.pos += 1;
                const val = try self.parseExpr();
                return self.addStmt(.{ .return_stmt = val });
            },
            .ident => {
                if (self.isIdentWord("while")) return self.parseWhileStmt();
                const name = self.slice(self.pos);
                const next = self.peekAt(1);
                if (next == .eq or next == .plus_eq or next == .minus_eq) {
                    const op: AssignOp = switch (next) {
                        .eq => .set,
                        .plus_eq => .add_set,
                        .minus_eq => .sub_set,
                        else => unreachable,
                    };
                    self.pos += 2;
                    const val = try self.parseExpr();
                    return self.addStmt(.{ .assign = .{ .name = name, .op = op, .value = val } });
                }
                const e = try self.parseExpr();
                return self.addStmt(.{ .expr_stmt = e });
            },
            else => return error.SyntaxError,
        }
    }

    fn parseLetStmt(self: *Parser) ParseError!u32 {
        self.pos += 1; // kw_let
        self.skipComments();
        var is_mut = false;
        if (self.peek() == .kw_mut) {
            is_mut = true;
            self.pos += 1;
            self.skipComments();
        }
        if (self.peek() != .ident) return error.SyntaxError;
        const name = self.slice(self.pos);
        self.pos += 1;
        self.skipComments();
        if (self.peek() == .colon) {
            self.pos += 1;
            try self.skipTypeName();
        }
        try self.expect(.eq);
        const init_expr = try self.parseExpr();
        return self.addStmt(.{ .let_decl = .{ .name = name, .is_mut = is_mut, .init = init_expr } });
    }

    fn parseIfStmt(self: *Parser) ParseError!u32 {
        self.pos += 1;
        const cond = try self.parseExpr();
        const then_blk = try self.parseBlock();
        self.skipComments();
        var else_blk: BlockSpan = .{ .start = 0, .len = 0 };
        if (self.peek() == .kw_else) {
            self.pos += 1;
            self.skipComments();
            if (self.peek() == .kw_if) {
                const nested = try self.parseIfStmt();
                const start: u32 = @intCast(self.mod.stmt_lists.items.len);
                try self.mod.stmt_lists.append(self.gpa, nested);
                else_blk = .{ .start = start, .len = 1 };
            } else else_blk = try self.parseBlock();
        }
        return self.addStmt(.{ .if_stmt = .{ .cond = cond, .then_blk = then_blk, .else_blk = else_blk } });
    }

    fn parseWhileStmt(self: *Parser) ParseError!u32 {
        self.pos += 1;
        const cond = try self.parseExpr();
        return self.addStmt(.{ .while_stmt = .{ .cond = cond, .body = try self.parseBlock() } });
    }

    fn parseExpr(self: *Parser) ParseError!u32 { return self.parsePrec(1); }

    fn peekBinOp(self: *const Parser) ?struct { op: BinOp, prec: u8, width: usize } {
        if (self.isPercent()) return .{ .op = .mod, .prec = 10, .width = 1 };
        if (self.isShiftOp(.lt)) return .{ .op = .shl, .prec = 8, .width = 2 };
        if (self.isShiftOp(.gt)) return .{ .op = .shr, .prec = 8, .width = 2 };
        return switch (self.peek()) {
            .kw_or => .{ .op = .log_or, .prec = 1, .width = 1 },
            .kw_and => .{ .op = .log_and, .prec = 2, .width = 1 },
            .pipe => .{ .op = .bit_or, .prec = 3, .width = 1 },
            .caret => .{ .op = .bit_xor, .prec = 4, .width = 1 },
            .amp => .{ .op = .bit_and, .prec = 5, .width = 1 },
            .eq_eq => .{ .op = .eq, .prec = 6, .width = 1 },
            .bang_eq => .{ .op = .ne, .prec = 6, .width = 1 },
            .lt => .{ .op = .lt, .prec = 7, .width = 1 },
            .lt_eq => .{ .op = .le, .prec = 7, .width = 1 },
            .gt => .{ .op = .gt, .prec = 7, .width = 1 },
            .gt_eq => .{ .op = .ge, .prec = 7, .width = 1 },
            .plus => .{ .op = .add, .prec = 9, .width = 1 },
            .minus => .{ .op = .sub, .prec = 9, .width = 1 },
            .star => .{ .op = .mul, .prec = 10, .width = 1 },
            .slash => .{ .op = .div, .prec = 10, .width = 1 },
            else => null,
        };
    }

    fn parsePrec(self: *Parser, min_prec: u8) ParseError!u32 {
        var lhs = try self.parseUnary();
        while (true) {
            self.skipComments();
            const info = self.peekBinOp() orelse break;
            if (info.prec < min_prec) break;
            self.pos += info.width;
            const rhs = try self.parsePrec(info.prec + 1);
            lhs = try self.addExpr(.{ .binary = .{ .op = info.op, .lhs = lhs, .rhs = rhs } });
        }
        return lhs;
    }

    fn parseUnary(self: *Parser) ParseError!u32 {
        self.skipComments();
        if (self.peek() == .minus) { self.pos += 1; return self.addExpr(.{ .unary = .{ .op = .neg, .operand = try self.parseUnary() } }); }
        if (self.peek() == .kw_not) { self.pos += 1; return self.addExpr(.{ .unary = .{ .op = .log_not, .operand = try self.parseUnary() } }); }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *Parser) ParseError!u32 {
        self.skipComments();
        switch (self.peek()) {
            .number => {
                const raw = self.slice(self.pos);
                self.pos += 1;
                return self.addExpr(.{ .int_lit = parseIntLiteral(raw) orelse return error.InvalidInteger });
            },
            .kw_true => { self.pos += 1; return self.addExpr(.{ .int_lit = 1 }); },
            .kw_false => { self.pos += 1; return self.addExpr(.{ .int_lit = 0 }); },
            .l_paren => { self.pos += 1; const inner = try self.parseExpr(); try self.expect(.r_paren); return inner; },
            .ident => {
                const name_tok = self.pos;
                const name = self.slice(name_tok);
                self.pos += 1;
                self.skipComments();
                if (self.peek() == .l_paren and !lexer.hasNewlineBetween(self.source, self.tokens, name_tok, self.pos)) {
                    return self.parseCall(name);
                }
                return self.addExpr(.{ .ident = name });
            },
            else => return error.SyntaxError,
        }
    }

    fn parseCall(self: *Parser, callee: []const u8) ParseError!u32 {
        try self.expect(.l_paren);
        var args: std.ArrayList(u32) = .empty;
        defer args.deinit(self.gpa);

        self.skipComments();
        while (self.peek() != .r_paren and self.peek() != .eof) {
            const arg = try self.parseExpr();
            try args.append(self.gpa, arg);
            self.skipComments();
            if (self.peek() == .comma) {
                self.pos += 1;
                self.skipComments();
            } else break;
        }
        try self.expect(.r_paren);

        const start: u32 = @intCast(self.mod.arg_lists.items.len);
        try self.mod.arg_lists.appendSlice(self.gpa, args.items);
        return self.addExpr(.{ .call = .{ .callee = callee, .args_start = start, .args_len = @intCast(args.items.len) } });
    }
};

fn parseIntLiteral(text: []const u8) ?i64 {
    if (text.len == 0) return null;
    if (text.len > 2 and text[0] == '0' and (text[1] == 'x' or text[1] == 'X')) {
        var acc: u64 = 0;
        var digits: usize = 0;
        for (text[2..]) |c| {
            if (c == '_') continue;
            const d: u64 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => return null,
            };
            acc = std.math.mul(u64, acc, 16) catch return null;
            acc = std.math.add(u64, acc, d) catch return null;
            digits += 1;
        }
        return if (digits > 0) @bitCast(acc) else null;
    }
    var acc: u64 = 0;
    var digits: usize = 0;
    for (text) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') return null;
        acc = std.math.mul(u64, acc, 10) catch return null;
        acc = std.math.add(u64, acc, c - '0') catch return null;
        digits += 1;
    }
    if (digits == 0 or acc > @as(u64, std.math.maxInt(i64))) return null;
    return @intCast(acc);
}
