//! Pure Layer 1 O(N) WGSL Compile-Time Integer Constant Collector & Evaluator.
//! Zero external dependencies (imports ONLY `std` and `wgsl_layout.zig`).
//! Resolves arbitrarily deep module-scope `const` dependency chains in linear time
//! via iterative post-order DFS with cycle detection (zero call-stack recursion).

const std = @import("std");
const layout = @import("wgsl_layout.zig");

const Token = layout.Token;
pub const ConstMap = std.StringHashMapUnmanaged(i64);

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// Evaluates simple compile-time integer expressions (`N`, `4096 + 1`, `32 * 32`, `(A + B) / 2`).
pub fn evalConstExpr(raw: []const u8, consts: *const ConstMap) ?i64 {
    const Expr = struct {
        s: []const u8,
        pos: usize = 0,
        consts: *const ConstMap,
        fn skipWs(self: *@This()) void {
            while (self.pos < self.s.len and (self.s[self.pos] == ' ' or self.s[self.pos] == '\t' or self.s[self.pos] == '\r' or self.s[self.pos] == '\n')) self.pos += 1;
        }
        fn parseAdd(self: *@This()) ?i64 {
            var v = self.parseMul() orelse return null;
            while (true) {
                self.skipWs();
                if (self.pos >= self.s.len) break;
                const c = self.s[self.pos];
                if (c != '+' and c != '-') break;
                self.pos += 1;
                const r = self.parseMul() orelse return null;
                v = if (c == '+') std.math.add(i64, v, r) catch return null else std.math.sub(i64, v, r) catch return null;
            }
            return v;
        }
        fn parseMul(self: *@This()) ?i64 {
            var v = self.parseAtom() orelse return null;
            while (true) {
                self.skipWs();
                if (self.pos >= self.s.len) break;
                const c = self.s[self.pos];
                if (c != '*' and c != '/') break;
                self.pos += 1;
                const r = self.parseAtom() orelse return null;
                if (c == '*') v = std.math.mul(i64, v, r) catch return null else {
                    if (r == 0) return null;
                    v = @divTrunc(v, r);
                }
            }
            return v;
        }
        fn parseAtom(self: *@This()) ?i64 {
            self.skipWs();
            if (self.pos >= self.s.len) return null;
            if (self.s[self.pos] == '(') {
                self.pos += 1;
                const v = self.parseAdd() orelse return null;
                self.skipWs();
                if (self.pos >= self.s.len or self.s[self.pos] != ')') return null;
                self.pos += 1;
                return v;
            }
            const start = self.pos;
            if (std.ascii.isDigit(self.s[self.pos])) {
                while (self.pos < self.s.len and (std.ascii.isAlphanumeric(self.s[self.pos]) or self.s[self.pos] == '_')) self.pos += 1;
                var lit = self.s[start..self.pos];
                while (lit.len > 0 and (lit[lit.len - 1] == 'u' or lit[lit.len - 1] == 'i')) lit = lit[0 .. lit.len - 1];
                return std.fmt.parseInt(i64, lit, 0) catch null;
            }
            if (std.ascii.isAlphabetic(self.s[self.pos]) or self.s[self.pos] == '_') {
                while (self.pos < self.s.len and (std.ascii.isAlphanumeric(self.s[self.pos]) or self.s[self.pos] == '_')) self.pos += 1;
                return self.consts.get(self.s[start..self.pos]);
            }
            return null;
        }
    };
    var p: Expr = .{ .s = raw, .consts = consts };
    const v = p.parseAdd() orelse return null;
    p.skipWs();
    return if (p.pos == p.s.len) v else null;
}

pub fn collectTopConsts(gpa: std.mem.Allocator, wgsl: []const u8, toks: []const Token, consts: *ConstMap) !void {
    const Decl = struct { name: []const u8, expr: []const u8, state: u8 = 0 }; // 0=unvisited, 1=visiting, 2=done
    var decls: std.ArrayList(Decl) = .empty;
    defer decls.deinit(gpa);
    var name_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    defer name_to_idx.deinit(gpa);

    var depth: usize = 0;
    var i: usize = 0;
    while (i < toks.len) {
        const t = toks[i];
        if (t.kind == .l_brace) { depth += 1; i += 1; continue; }
        if (t.kind == .r_brace) { depth -|= 1; i += 1; continue; }
        if (depth == 0 and t.kind == .ident and eql(t.text, "const") and i + 1 < toks.len and toks[i + 1].kind == .ident) {
            const cname = toks[i + 1].text;
            var j = i + 2;
            while (j < toks.len and toks[j].kind != .eq and toks[j].kind != .semi) : (j += 1) {}
            if (j < toks.len and toks[j].kind == .eq) {
                const rs = j + 1;
                var re = rs;
                while (re < toks.len and toks[re].kind != .semi) : (re += 1) {}
                if (rs < re and !name_to_idx.contains(cname)) {
                    const expr_txt = wgsl[toks[rs].offset .. toks[re - 1].offset + toks[re - 1].text.len];
                    try name_to_idx.put(gpa, cname, decls.items.len);
                    try decls.append(gpa, .{ .name = cname, .expr = expr_txt });
                }
                i = if (re < toks.len) re + 1 else re;
                continue;
            }
        }
        i += 1;
    }

    const Frame = struct { idx: usize, scan: usize };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(gpa);
    for (0..decls.items.len) |root| {
        if (decls.items[root].state != 0) continue;
        decls.items[root].state = 1;
        try stack.append(gpa, .{ .idx = root, .scan = 0 });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const ex = decls.items[top.idx].expr;
            var pushed = false;
            while (top.scan < ex.len) {
                const c = ex[top.scan];
                if (std.ascii.isAlphabetic(c) or c == '_') {
                    const s0 = top.scan;
                    while (top.scan < ex.len and (std.ascii.isAlphanumeric(ex[top.scan]) or ex[top.scan] == '_')) top.scan += 1;
                    if (name_to_idx.get(ex[s0..top.scan])) |dep| {
                        if (decls.items[dep].state == 0) {
                            decls.items[dep].state = 1;
                            try stack.append(gpa, .{ .idx = dep, .scan = 0 });
                            pushed = true;
                            break;
                        }
                    }
                } else {
                    top.scan += 1;
                }
            }
            if (!pushed) {
                const done = stack.pop().?;
                decls.items[done.idx].state = 2;
                if (evalConstExpr(decls.items[done.idx].expr, consts)) |val| {
                    try consts.put(gpa, decls.items[done.idx].name, val);
                }
            }
        }
    }
}
