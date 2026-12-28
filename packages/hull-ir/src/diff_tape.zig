//! Pure Layer 1 SSA Expression Tape Builder for `@shared @diff fn`.
//! Parses straight-line `let` bindings + final `return` expression from Hull tokens
//! into a flat indexed SSA tape for compile-time reverse-mode AD (`diff_synth.zig`).
//! Enforced by `build.zig`: imports ONLY `std` and `hull_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const NONE: u32 = std.math.maxInt(u32);

pub const OpKind = enum(u8) {
    param, literal, raw_bool, neg, add, sub, mul, div,
    b_sin, b_cos, b_tan, b_asin, b_acos, b_atan, b_sinh, b_cosh, b_tanh,
    b_sqrt, b_inv_sqrt, b_abs, b_exp, b_exp2, b_log, b_log2, b_saturate,
    b_radians, b_degrees, b_const_unary,
    b_min, b_max, b_pow, b_atan2, b_const_binary,
    b_clamp, b_mix, b_fma, b_smoothstep, b_select,
};

pub const TapeNode = struct {
    op: OpKind,
    a: u32 = NONE,
    b: u32 = NONE,
    c: u32 = NONE,
    text: []const u8 = "",
    active: bool = false,
};

pub const DiffError = struct {
    code: []const u8 = "E_DIFF_UNSUPPORTED_CONSTRUCT",
    message: []const u8 = "",
    tip: []const u8 = "",
    byte_start: u32 = 0,
    byte_end: u32 = 0,
    line: u32 = 1,
    col: u32 = 1,
};

pub const ParamInfo = struct {
    name: []const u8,
    type_name: []const u8,
    is_f32: bool,
    tape_id: u32,
};

pub const Tape = struct {
    nodes: std.ArrayList(TapeNode) = .empty,
    ret_node: u32 = NONE,
    owned_strs: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *Tape, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        for (self.owned_strs.items) |s| gpa.free(s);
        self.owned_strs.deinit(gpa);
    }

    pub fn push(self: *Tape, gpa: std.mem.Allocator, node: TapeNode) !u32 {
        const id: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(gpa, node);
        return id;
    }
};

const Binding = struct { name: []const u8, id: u32 };

const Parser = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    starts: []const u32,
    pos: usize,
    limit: usize,
    tape: *Tape,
    env: std.ArrayList(Binding) = .empty,
    err: ?*DiffError,

    fn deinit(self: *Parser) void {
        self.env.deinit(self.gpa);
    }

    fn skipComments(self: *Parser) void {
        while (self.pos < self.limit and self.tags[self.pos] == .comment) self.pos += 1;
    }

    fn sliceAt(self: *const Parser, idx: usize) []const u8 {
        return lexer.sliceOf(self.source, self.tokens, idx);
    }

    fn fail(self: *Parser, tok: usize, code: []const u8, msg: []const u8, tip: []const u8) error{DiffCompileFailed} {
        if (self.err) |e| {
            const ti = @min(tok, self.starts.len - 1);
            const bs = self.starts[ti];
            const be: u32 = @intCast(lexer.tokenEnd(self.source, self.tags[ti], bs));
            const lc = lexer.lineCol(self.source, bs);
            e.* = .{ .code = code, .message = msg, .tip = tip, .byte_start = bs, .byte_end = be, .line = lc.line, .col = lc.col };
        }
        return error.DiffCompileFailed;
    }

    fn lookup(self: *const Parser, name: []const u8) ?u32 {
        var i = self.env.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.env.items[i].name, name)) return self.env.items[i].id;
        }
        return null;
    }

    fn parseBody(self: *Parser) !void {
        while (true) {
            self.skipComments();
            if (self.pos >= self.limit) break;
            const tag = self.tags[self.pos];
            if (tag == .kw_let) {
                const let_tok = self.pos;
                self.pos += 1;
                self.skipComments();
                if (self.pos < self.limit and self.tags[self.pos] == .kw_mut) {
                    return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` does not support `let mut` bindings", "Use immutable SSA `let` bindings inside `@shared @diff fn`.");
                }
                if (self.pos >= self.limit or self.tags[self.pos] != .ident) {
                    return self.fail(let_tok, "E_DIFF_UNSUPPORTED_CONSTRUCT", "expected identifier after `let` in `@diff`", "Write `let name = expr`.");
                }
                const name = self.sliceAt(self.pos);
                self.pos += 1;
                self.skipComments();
                if (self.pos < self.limit and self.tags[self.pos] == .colon) {
                    self.pos += 1;
                    self.skipComments();
                    if (self.pos >= self.limit or self.tags[self.pos] != .ident) {
                        return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "expected scalar type after `:` in `@diff`", "Annotate with `f32` or omit the type.");
                    }
                    const ty = self.sliceAt(self.pos);
                    if (!std.mem.eql(u8, ty, "f32") and !std.mem.eql(u8, ty, "bool")) {
                        return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` local bindings must be `f32` or `bool`", "Keep intermediate `@diff` bindings scalar `f32` or `bool`.");
                    }
                    self.pos += 1;
                    self.skipComments();
                }
                if (self.pos >= self.limit or self.tags[self.pos] != .eq) {
                    return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "expected `=` in `let` binding inside `@diff`", "Write `let name = expr`.");
                }
                self.pos += 1;
                const val = try self.parseExpr(0);
                try self.env.append(self.gpa, .{ .name = name, .id = val });
                continue;
            }
            if (tag == .kw_return) {
                self.pos += 1;
                const ret_id = try self.parseExpr(0);
                self.tape.ret_node = ret_id;
                self.skipComments();
                if (self.pos < self.limit) {
                    return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` requires a single final `return` statement", "Move all computations before the single `return` at the end of the function.");
                }
                return;
            }
            return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unsupported statement in `@diff` function body", "Use straight-line `let` bindings, `select(a, b, cond)`, differentiable math builtins, and a single final `return`.");
        }
        if (self.tape.ret_node == NONE) {
            return self.fail(self.limit -| 1, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` function must end with `return <expr>`", "Return the scalar `f32` expression to differentiate.");
        }
    }

    fn binPrec(tag: Tag) u8 {
        return switch (tag) {
            .kw_or => 1,
            .kw_and => 2,
            .eq_eq, .bang_eq, .lt, .lt_eq, .gt, .gt_eq => 3,
            .plus, .minus => 4,
            .star, .slash => 5,
            else => 0,
        };
    }

    fn parseExpr(self: *Parser, min_prec: u8) anyerror!u32 {
        var lhs = try self.parseUnary();
        while (true) {
            self.skipComments();
            if (self.pos >= self.limit) break;
            const op_tok = self.pos;
            const tag = self.tags[op_tok];
            const prec = binPrec(tag);
            if (prec == 0 or prec < min_prec) break;
            // Do not consume unary `-` on a new line as binary subtraction when it starts a new statement
            if (tag == .minus and op_tok > 0 and lexer.hasNewlineBetween(self.source, self.tokens, op_tok - 1, op_tok)) break;
            self.pos += 1;
            const rhs = try self.parseExpr(prec + 1);
            if (prec <= 3) {
                const op_str = self.sliceAt(op_tok);
                const ls = try self.nodeExprText(lhs);
                const rs = try self.nodeExprText(rhs);
                const txt = try std.fmt.allocPrint(self.gpa, "({s} {s} {s})", .{ ls, op_str, rs });
                errdefer self.gpa.free(txt);
                try self.tape.owned_strs.append(self.gpa, txt);
                lhs = try self.tape.push(self.gpa, .{ .op = .raw_bool, .text = txt, .active = false });
                continue;
            }
            const op: OpKind = switch (tag) {
                .plus => .add,
                .minus => .sub,
                .star => .mul,
                .slash => .div,
                else => unreachable,
            };
            const act = self.tape.nodes.items[lhs].active or self.tape.nodes.items[rhs].active;
            lhs = try self.tape.push(self.gpa, .{ .op = op, .a = lhs, .b = rhs, .active = act });
        }
        return lhs;
    }

    fn nodeExprText(self: *Parser, id: u32) ![]const u8 {
        const n = self.tape.nodes.items[id];
        if (n.op == .literal or n.op == .raw_bool or n.op == .param) return n.text;
        const s = try std.fmt.allocPrint(self.gpa, "_v{d}", .{id});
        errdefer self.gpa.free(s);
        try self.tape.owned_strs.append(self.gpa, s);
        return s;
    }

    fn parseUnary(self: *Parser) anyerror!u32 {
        self.skipComments();
        if (self.pos >= self.limit) {
            return self.fail(self.pos, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unexpected end of expression in `@diff`", "Complete the expression before the end of the function.");
        }
        if (self.tags[self.pos] == .minus) {
            self.pos += 1;
            const inner = try self.parseUnary();
            const act = self.tape.nodes.items[inner].active;
            return self.tape.push(self.gpa, .{ .op = .neg, .a = inner, .active = act });
        }
        if (self.tags[self.pos] == .kw_not) {
            self.pos += 1;
            const inner = try self.parseUnary();
            const is = try self.nodeExprText(inner);
            const txt = try std.fmt.allocPrint(self.gpa, "(not {s})", .{is});
            errdefer self.gpa.free(txt);
            try self.tape.owned_strs.append(self.gpa, txt);
            return self.tape.push(self.gpa, .{ .op = .raw_bool, .text = txt, .active = false });
        }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *Parser) anyerror!u32 {
        self.skipComments();
        const tok = self.pos;
        const tag = self.tags[tok];
        if (tag == .l_paren) {
            self.pos += 1;
            const inner = try self.parseExpr(0);
            self.skipComments();
            if (self.pos >= self.limit or self.tags[self.pos] != .r_paren) {
                return self.fail(tok, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unclosed `(` in `@diff` expression", "Close the parenthesized expression with `)`.");
            }
            self.pos += 1;
            return inner;
        }
        if (tag == .number) {
            self.pos += 1;
            const raw = self.sliceAt(tok);
            const has_dot = std.mem.indexOfScalar(u8, raw, '.') != null or std.mem.indexOfAny(u8, raw, "eE") != null;
            const lit = if (has_dot) raw else blk: {
                const s = try std.fmt.allocPrint(self.gpa, "{s}.0", .{raw});
                errdefer self.gpa.free(s);
                try self.tape.owned_strs.append(self.gpa, s);
                break :blk s;
            };
            return self.tape.push(self.gpa, .{ .op = .literal, .text = lit, .active = false });
        }
        if (tag == .kw_true or tag == .kw_false) {
            self.pos += 1;
            return self.tape.push(self.gpa, .{ .op = .raw_bool, .text = self.sliceAt(tok), .active = false });
        }
        if (tag == .ident) {
            const name = self.sliceAt(tok);
            self.pos += 1;
            self.skipComments();
            if (self.pos < self.limit and self.tags[self.pos] == .l_paren) {
                return self.parseCall(tok, name);
            }
            if (self.lookup(name)) |id| return id;
            return self.fail(tok, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unknown identifier in `@diff` expression", "Reference only function parameters or earlier `let` bindings.");
        }
        return self.fail(tok, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unsupported expression token in `@diff`", "Use scalar arithmetic, `select(...)`, and differentiable math builtins.");
    }

    fn parseCall(self: *Parser, name_tok: usize, name: []const u8) anyerror!u32 {
        self.pos += 1; // consume '('
        var args: [4]u32 = .{ NONE, NONE, NONE, NONE };
        var argc: usize = 0;
        self.skipComments();
        if (self.pos < self.limit and self.tags[self.pos] != .r_paren) {
            while (true) {
                if (argc >= args.len) {
                    return self.fail(name_tok, "E_DIFF_UNSUPPORTED_CALL", "too many arguments in `@diff` builtin call", "Use standard 1..3-argument differentiable math builtins.");
                }
                args[argc] = try self.parseExpr(0);
                argc += 1;
                self.skipComments();
                if (self.pos < self.limit and self.tags[self.pos] == .comma) {
                    self.pos += 1;
                    continue;
                }
                break;
            }
        }
        if (self.pos >= self.limit or self.tags[self.pos] != .r_paren) {
            return self.fail(name_tok, "E_DIFF_UNSUPPORTED_CONSTRUCT", "unclosed call `(` in `@diff`", "Close the argument list with `)`.");
        }
        self.pos += 1;

        if (argc == 1) {
            const a = args[0];
            const act = self.tape.nodes.items[a].active;
            if (unaryOp(name)) |op| {
                const is_const = op == .b_const_unary;
                return self.tape.push(self.gpa, .{ .op = op, .a = a, .text = name, .active = act and !is_const });
            }
        } else if (argc == 2) {
            const a = args[0];
            const b = args[1];
            const act = self.tape.nodes.items[a].active or self.tape.nodes.items[b].active;
            if (binaryOp(name)) |op| {
                const is_const = op == .b_const_binary;
                return self.tape.push(self.gpa, .{ .op = op, .a = a, .b = b, .text = name, .active = act and !is_const });
            }
        } else if (argc == 3) {
            const a = args[0];
            const b = args[1];
            const c = args[2];
            if (std.mem.eql(u8, name, "select")) {
                const act = self.tape.nodes.items[a].active or self.tape.nodes.items[b].active;
                return self.tape.push(self.gpa, .{ .op = .b_select, .a = a, .b = b, .c = c, .text = name, .active = act });
            }
            if (ternaryOp(name)) |op| {
                const act = self.tape.nodes.items[a].active or self.tape.nodes.items[b].active or self.tape.nodes.items[c].active;
                return self.tape.push(self.gpa, .{ .op = op, .a = a, .b = b, .c = c, .text = name, .active = act });
            }
        }
        return self.fail(name_tok, "E_DIFF_UNSUPPORTED_CALL", "unsupported function call inside `@diff`", "Inline helper logic or use differentiable scalar builtins (`sin`, `cos`, `tanh`, `exp`, `log`, `sqrt`, `pow`, `clamp`, `mix`, `select`, `fma`, `smoothstep`).");
    }
};

const unary_ops = std.StaticStringMap(OpKind).initComptime(.{
    .{ "sin", .b_sin },           .{ "cos", .b_cos },
    .{ "tan", .b_tan },           .{ "asin", .b_asin },
    .{ "acos", .b_acos },         .{ "atan", .b_atan },
    .{ "sinh", .b_sinh },         .{ "cosh", .b_cosh },
    .{ "tanh", .b_tanh },         .{ "sqrt", .b_sqrt },
    .{ "inverseSqrt", .b_inv_sqrt }, .{ "abs", .b_abs },
    .{ "exp", .b_exp },           .{ "exp2", .b_exp2 },
    .{ "log", .b_log },           .{ "log2", .b_log2 },
    .{ "saturate", .b_saturate }, .{ "radians", .b_radians },
    .{ "degrees", .b_degrees },   .{ "floor", .b_const_unary },
    .{ "ceil", .b_const_unary },  .{ "round", .b_const_unary },
    .{ "trunc", .b_const_unary }, .{ "fract", .b_const_unary },
    .{ "sign", .b_const_unary },
});

const binary_ops = std.StaticStringMap(OpKind).initComptime(.{
    .{ "min", .b_min },     .{ "max", .b_max },
    .{ "pow", .b_pow },     .{ "atan2", .b_atan2 },
    .{ "step", .b_const_binary },
});

const ternary_ops = std.StaticStringMap(OpKind).initComptime(.{
    .{ "clamp", .b_clamp }, .{ "mix", .b_mix },
    .{ "fma", .b_fma },     .{ "smoothstep", .b_smoothstep },
});

fn unaryOp(name: []const u8) ?OpKind {
    return unary_ops.get(name);
}

fn binaryOp(name: []const u8) ?OpKind {
    return binary_ops.get(name);
}

fn ternaryOp(name: []const u8) ?OpKind {
    return ternary_ops.get(name);
}

pub fn buildTape(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    body_start: usize,
    body_end: usize,
    params: []ParamInfo,
    err_out: ?*DiffError,
) !Tape {
    var tape: Tape = .{};
    errdefer tape.deinit(gpa);
    var p: Parser = .{
        .gpa = gpa,
        .source = source,
        .tokens = tokens,
        .tags = tokens.items(.tag),
        .starts = tokens.items(.start),
        .pos = body_start,
        .limit = body_end,
        .tape = &tape,
        .err = err_out,
    };
    defer p.deinit();

    for (params) |*pm| {
        const id = try tape.push(gpa, .{ .op = .param, .text = pm.name, .active = pm.is_f32 });
        pm.tape_id = id;
        try p.env.append(gpa, .{ .name = pm.name, .id = id });
    }
    try p.parseBody();
    return tape;
}
