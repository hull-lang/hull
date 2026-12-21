//! `derivative_uniformity` check (WGSL §15.2) for `wgsl_check.zig`. Reports derivative calls:
//!   1. inside any `if`, `for`, `while`, `loop`, or `switch` block (conservative: the condition is not
//!      examined),
//!   2. after a `return` that only some invocations execute,
//!   3. in a helper function that a caller reaches from such non-uniform control flow.
//! `discard` has behavior {Next} (§15.2.6), so control flow is uniform again after
//! `if (...) { discard; }`.
//!
//! Rules 2 and 3 track values that can differ between invocations: fragment inputs, `private` and
//! `read_write` variables, derivative results, and all variables that are assigned from them. A `return`
//! that depends only on uniforms is not reported.
//! Pure Layer 1: imports ONLY `std`, `wgsl_layout.zig`, and `wgsl_bindings.zig`.

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");

const Token = layout.Token;
const FuncSpan = bnd.FuncSpan;
const findClose = layout.findClose;

fn eql(t: Token, text: []const u8) bool {
    return std.mem.eql(u8, t.text, text);
}

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

fn isDerivativeCall(name: []const u8) bool {
    return inList(&.{
        "dpdx",   "dpdxCoarse",   "dpdxFine",   "dpdy",          "dpdyCoarse",           "dpdyFine",
        "fwidth", "fwidthCoarse", "fwidthFine", "textureSample", "textureSampleCompare", "textureSampleBias",
    }, name);
}

/// Returns true for `(off, derivative_uniformity)` at `lparen`.
pub fn isDiagOffDeriv(toks: []const Token, lparen: usize) bool {
    const rp = findClose(toks, lparen, .l_paren, .r_paren) orelse return false;
    var has_off = false;
    var has_deriv = false;
    for (toks[lparen + 1 .. rp]) |t| {
        if (t.kind == .ident and eql(t, "off")) has_off = true;
        if (t.kind == .ident and eql(t, "derivative_uniformity")) has_deriv = true;
    }
    return has_off and has_deriv;
}

const Func = struct {
    span: FuncSpan,
    /// Name tokens of the parameters.
    params: []const usize,
    /// Opening braces of loops that some invocations leave early.
    varying_loops: std.AutoHashMapUnmanaged(usize, void) = .empty,
    /// The result differs between invocations even when all arguments are uniform.
    returns_varying: bool = false,
    /// A caller reaches this function from non-uniform control flow.
    entered_varying: bool = false,
};

const Frame = struct {
    open_tok: usize,
    in_control: bool,
    varying: bool,
    diag_off: bool,
    is_breakable: bool = false,
};

const Pending = struct {
    in_control: bool = false,
    varying: bool = false,
    diag_off: bool = false,
    is_breakable: bool = false,
};

const Analyzer = struct {
    arena: std.mem.Allocator,
    toks: []const Token,
    funcs: []Func,
    /// For each identifier token, the token that declares the variable, or 0.
    decl_of: []usize,
    /// For each declaring token, whether the variable can differ between invocations.
    varying: []bool,
    module_vars: std.StringHashMapUnmanaged(usize) = .empty,
    changed: bool = false,

    fn mark(self: *Analyzer, tok: usize) void {
        if (self.decl_of[tok] != 0) self.markFlag(&self.varying[self.decl_of[tok]]);
    }

    fn markFlag(self: *Analyzer, flag: *bool) void {
        self.changed = self.changed or !flag.*;
        flag.* = true;
    }

    fn findFunc(self: *Analyzer, name: []const u8) ?*Func {
        for (self.funcs) |*f| if (std.mem.eql(u8, f.span.name, name)) return f;
        return null;
    }

    fn isMember(self: *const Analyzer, i: usize) bool {
        return i > 0 and eql(self.toks[i - 1], ".");
    }

    fn isCall(self: *const Analyzer, i: usize) bool {
        return self.toks[i].kind == .ident and i + 1 < self.toks.len and self.toks[i + 1].kind == .l_paren;
    }

    fn isVaryingExpr(self: *Analyzer, start: usize, end: usize) bool {
        for (start..end) |i| {
            const t = self.toks[i];
            if (t.kind != .ident or self.isMember(i)) continue;
            if (self.decl_of[i] != 0 and self.varying[self.decl_of[i]]) return true;
            if (!self.isCall(i)) continue;
            if (isDerivativeCall(t.text)) return true;
            if (self.findFunc(t.text)) |callee| if (callee.returns_varying) return true;
        }
        return false;
    }

    /// Index of the first `;`, `{`, or unmatched `)` at or after `start`.
    fn stmtEnd(self: *const Analyzer, start: usize, limit: usize) usize {
        var depth: usize = 0;
        for (start..limit) |i| switch (self.toks[i].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => {
                if (depth == 0) return i;
                depth -= 1;
            },
            .semi, .l_brace => if (depth == 0) return i,
            else => {},
        };
        return limit;
    }

    fn isStmtStart(self: *const Analyzer, i: usize) bool {
        return switch (self.toks[i - 1].kind) {
            .l_brace, .r_brace, .semi => true,
            .l_paren => i >= 2 and eql(self.toks[i - 2], "for"),
            else => false,
        };
    }

    /// Name token of the `let`, `var`, or `const` declaration at `start`, or null.
    fn declName(self: *const Analyzer, start: usize, end: usize) ?usize {
        if (!inList(&.{ "let", "var", "const" }, self.toks[start].text)) return null;
        var name = start + 1;
        if (name < end and self.toks[name].kind == .lt) name = (findClose(self.toks, name, .lt, .gt) orelse return null) + 1;
        return if (name < end and self.toks[name].kind == .ident) name else null;
    }

    /// Fills `decl_of` for one function. A declaration is visible from the end of its statement to the end
    /// of its block. A `for` header variable is visible to the end of the loop body.
    fn resolveNames(self: *Analyzer, f: *const Func) !void {
        const Local = struct { name_tok: usize, visible_from: usize, depth: usize };
        var locals: std.ArrayList(Local) = .empty;
        for (f.params) |tok| {
            self.decl_of[tok] = tok;
            try locals.append(self.arena, .{ .name_tok = tok, .visible_from = f.span.body_l, .depth = 0 });
        }
        var depth: usize = 1;
        for (f.span.body_l + 1..f.span.body_r) |i| {
            const t = self.toks[i];
            if (t.kind == .l_brace) depth += 1;
            if (t.kind == .r_brace) {
                depth -= 1;
                while (locals.items.len > 0 and locals.items[locals.items.len - 1].depth > depth) _ = locals.pop();
            }
            if (t.kind != .ident or self.isMember(i)) continue;
            const end = self.stmtEnd(i, f.span.body_r);
            if (self.declName(i, end)) |name_tok| {
                const in_header = self.toks[i - 1].kind == .l_paren;
                self.decl_of[name_tok] = name_tok;
                try locals.append(self.arena, .{ .name_tok = name_tok, .visible_from = end, .depth = depth + @intFromBool(in_header) });
            }
            if (self.decl_of[i] != 0) continue;
            var k = locals.items.len;
            while (k > 0) {
                k -= 1;
                const local = locals.items[k];
                if (local.visible_from > i or !eql(self.toks[local.name_tok], t.text)) continue;
                self.decl_of[i] = local.name_tok;
                break;
            } else self.decl_of[i] = self.module_vars.get(t.text) orelse 0;
        }
    }

    /// Marks the variable that a declaration or assignment writes.
    fn visitWrite(self: *Analyzer, f: *const Func, start: usize, flow_varying: bool) void {
        const end = self.stmtEnd(start, f.span.body_r);
        const decl = self.declName(start, end);
        var depth: usize = 0;
        var eq: ?usize = null;
        for (start..end) |i| switch (self.toks[i].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -= 1,
            .eq => if (depth == 0 and eq == null) {
                eq = i;
            },
            else => {},
        };
        const is_step = end >= start + 3 and (eql(self.toks[end - 1], "+") or eql(self.toks[end - 1], "-"));
        if (decl == null and eq == null and !is_step) return;

        const target = decl orelse for (start..end) |i| {
            if (self.toks[i].kind == .ident) break i;
        } else return;
        if (flow_varying or self.isVaryingExpr(target + 1, end)) self.mark(target);
        // A write through `let p = &x;` marks `p`, so `x` differs too.
        const value = (eq orelse return) + 1;
        if (decl != null and eql(self.toks[value], "&") and self.varying[target]) self.markPointees(value, end);
    }

    /// Marks every variable whose address is taken in `start..end`.
    fn markPointees(self: *Analyzer, start: usize, end: usize) void {
        for (start + 1..end) |i| {
            if (self.toks[i].kind == .ident and eql(self.toks[i - 1], "&")) self.mark(i);
        }
    }

    fn visitCall(self: *Analyzer, i: usize, flow_varying: bool) void {
        const callee = self.findFunc(self.toks[i].text) orelse return;
        if (flow_varying) self.markFlag(&callee.entered_varying);
        const close = findClose(self.toks, i + 1, .l_paren, .r_paren) orelse return;
        // The callee can store any argument through a pointer argument.
        if (flow_varying or self.isVaryingExpr(i, close)) self.markPointees(i + 1, close);

        var arg_start = i + 2;
        for (callee.params) |param| {
            var depth: usize = 0;
            var end = arg_start;
            while (end < close) : (end += 1) switch (self.toks[end].kind) {
                .l_paren, .l_bracket => depth += 1,
                .r_paren, .r_bracket => depth -= 1,
                .comma => if (depth == 0) break,
                else => {},
            };
            if (self.isVaryingExpr(arg_start, end)) self.mark(param);
            if (end >= close) return;
            arg_start = end + 1;
        }
    }

    /// Condition of the control statement at `i`. Only the middle clause of a `for` header is a condition.
    fn isVaryingCondition(self: *Analyzer, f: *const Func, i: usize) bool {
        const limit = f.span.body_r;
        if (!eql(self.toks[i], "for") or !self.isCall(i)) return self.isVaryingExpr(i + 1, self.stmtEnd(i + 1, limit));
        const first = self.stmtEnd(i + 2, limit);
        return first < limit and self.isVaryingExpr(first + 1, self.stmtEnd(first + 1, limit));
    }

    /// Records that some invocations leave the innermost loop or switch (`all`: every enclosing one).
    fn leaveLoop(self: *Analyzer, f: *Func, frames: []Frame, all: bool) !void {
        var i = frames.len;
        while (i > 0) {
            i -= 1;
            frames[i].varying = true;
            if (!frames[i].is_breakable) continue;
            const entry = try f.varying_loops.getOrPut(self.arena, frames[i].open_tok);
            if (!entry.found_existing) self.changed = true;
            if (!all) return;
        }
    }

    /// Walks one function body. `rep` is null until the varying sets are complete.
    fn walk(self: *Analyzer, f: *Func, global_off: bool, gpa: std.mem.Allocator, rep: anytype, addDiag: anytype) !void {
        const toks = self.toks;
        const body_r = f.span.body_r;
        var frames: std.ArrayList(Frame) = .empty;
        try frames.append(self.arena, .{ .open_tok = f.span.body_l, .in_control = false, .varying = f.entered_varying, .diag_off = global_off or f.span.diag_off });
        var pending: Pending = .{};
        var closed_varying = false;
        var returned_varying = false;

        var i = f.span.body_l + 1;
        while (i < body_r) : (i += 1) {
            const t = toks[i];
            const top = frames.items[frames.items.len - 1];
            const flow_varying = top.varying or returned_varying;
            switch (t.kind) {
                .at => {
                    if (i + 2 >= body_r or !eql(toks[i + 1], "diagnostic") or toks[i + 2].kind != .l_paren) continue;
                    if (isDiagOffDeriv(toks, i + 2)) pending.diag_off = true;
                    i = findClose(toks, i + 2, .l_paren, .r_paren) orelse i + 2;
                    continue;
                },
                .l_brace => {
                    try frames.append(self.arena, .{
                        .open_tok = i,
                        .in_control = top.in_control or pending.in_control,
                        .varying = top.varying or pending.varying or f.varying_loops.contains(i),
                        .diag_off = top.diag_off or pending.diag_off,
                        .is_breakable = pending.is_breakable,
                    });
                    closed_varying = pending.varying;
                    pending = .{};
                    continue;
                },
                .r_brace => {
                    if (frames.items.len > 1) {
                        const closed = frames.pop().?;
                        // An `else` arm is as varying as the `if` arm that it follows.
                        closed_varying = closed.varying and !frames.items[frames.items.len - 1].varying;
                    }
                    continue;
                },
                else => {},
            }
            if (self.isStmtStart(i)) self.visitWrite(f, i, flow_varying);
            if (t.kind != .ident or self.isMember(i)) continue;

            if (eql(t, "else")) {
                pending.in_control = true;
                pending.varying = closed_varying;
            } else if (eql(t, "if") and eql(toks[i - 1], "break")) {
                if (self.isVaryingCondition(f, i)) try self.leaveLoop(f, frames.items, false);
            } else if (inList(&.{ "if", "for", "while", "loop", "switch" }, t.text)) {
                pending.in_control = true;
                pending.is_breakable = !eql(t, "if");
                if (!eql(t, "loop") and self.isVaryingCondition(f, i)) pending.varying = true;
            } else if (eql(t, "return")) {
                if (!flow_varying) continue;
                returned_varying = true;
                try self.leaveLoop(f, frames.items, true);
            } else if (eql(t, "break") or eql(t, "continue")) {
                if (flow_varying) try self.leaveLoop(f, frames.items, false);
            } else if (self.isCall(i)) {
                self.visitCall(i, flow_varying);
                const r = rep orelse continue;
                if (!isDerivativeCall(t.text) or top.diag_off) continue;
                const where = if (top.in_control)
                    "in non-uniform control flow"
                else if (returned_varying)
                    "after a `return` that depends on a non-uniform value"
                else if (f.entered_varying)
                    "in a function that is called from non-uniform control flow"
                else
                    continue;
                try addDiag(gpa, r, .derivative_uniformity, .err, t.loc(), "'{s}' called {s} (violates derivative_uniformity)", .{ t.text, where });
            }
        }
    }

    fn collectModuleVars(self: *Analyzer) !void {
        var depth: usize = 0;
        for (self.toks, 0..) |t, i| {
            if (t.kind == .l_brace) depth += 1;
            if (t.kind == .r_brace) depth -|= 1;
            if (depth != 0 or t.kind != .ident or !eql(t, "var")) continue;
            const end = self.stmtEnd(i, self.toks.len);
            const colon = for (i + 1..end) |j| {
                if (self.toks[j].kind == .colon) break j;
            } else continue;
            const name_tok = colon - 1;
            try self.module_vars.put(self.arena, self.toks[name_tok].text, name_tok);
            for (self.toks[i + 1 .. end]) |part| {
                if (part.kind == .ident and inList(&.{ "private", "read_write", "workgroup" }, part.text)) self.varying[name_tok] = true;
            }
        }
    }

    fn collectVaryingResults(self: *Analyzer) void {
        self.changed = true;
        while (self.changed) {
            self.changed = false;
            for (self.funcs) |*f| {
                if (self.isVaryingExpr(f.span.body_l, f.span.body_r)) self.markFlag(&f.returns_varying);
            }
        }
    }
};

fn paramTokens(arena: std.mem.Allocator, toks: []const Token, span: FuncSpan) ![]const usize {
    var names: std.ArrayList(usize) = .empty;
    const open = span.fn_kw + 2;
    const close = findClose(toks, open, .l_paren, .r_paren) orelse return names.items;
    for (open + 1..close) |i| {
        if (toks[i].kind == .colon and toks[i - 1].kind == .ident) try names.append(arena, i - 1);
    }
    return names.items;
}

/// Checks all fragment entry points and helper functions. Vertex and compute entry points cannot call
/// derivative functions.
pub fn check(gpa: std.mem.Allocator, toks: []const Token, spans: []const FuncSpan, global_off: bool, rep: anytype, addDiag: anytype) !void {
    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var funcs: std.ArrayList(Func) = .empty;
    for (spans) |span| {
        if (span.is_entry and !span.is_fragment) continue;
        try funcs.append(arena, .{ .span = span, .params = try paramTokens(arena, toks, span) });
    }

    var analyzer: Analyzer = .{
        .arena = arena,
        .toks = toks,
        .funcs = funcs.items,
        .decl_of = try arena.alloc(usize, toks.len),
        .varying = try arena.alloc(bool, toks.len),
    };
    @memset(analyzer.decl_of, 0);
    @memset(analyzer.varying, false);
    try analyzer.collectModuleVars();
    for (funcs.items) |*f| try analyzer.resolveNames(f);
    analyzer.collectVaryingResults();
    for (funcs.items) |f| if (f.span.is_fragment) for (f.params) |tok| {
        analyzer.varying[tok] = true;
    };
    // Each pass only adds variables, so the loop ends.
    analyzer.changed = true;
    while (analyzer.changed) {
        analyzer.changed = false;
        for (funcs.items) |*f| try analyzer.walk(f, global_off, gpa, @as(?@TypeOf(rep), null), addDiag);
    }
    for (funcs.items) |*f| try analyzer.walk(f, global_off, gpa, @as(?@TypeOf(rep), rep), addDiag);
}
