//! Duplicate declarations in one WGSL function scope. WGSL lets an inner block hide an outer name,
//! but two declarations of one name in the same scope are a shader-creation error.
//! Pure Layer 1. Zero external dependencies (imports ONLY `std` and `wgsl_layout.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");

const Token = layout.Token;

const Scope = struct {
    /// Index of the first name of this scope in `names`.
    first: usize,
    /// The scope of a `for` header closes together with the loop body.
    is_for: bool = false,
};

/// Checks the function with the `fn` keyword at `fn_kw` and the body braces at `body_l` and `body_r`.
pub fn checkDuplicateDecls(
    gpa: std.mem.Allocator,
    toks: []const Token,
    fn_kw: usize,
    body_l: usize,
    body_r: usize,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(gpa);
    var scopes: std.ArrayList(Scope) = .empty;
    defer scopes.deinit(gpa);

    // Parameters and the outermost block of the body share one scope.
    try scopes.append(gpa, .{ .first = 0 });
    const open = fn_kw + 2;
    if (open < body_l and toks[open].kind == .l_paren) {
        const close = layout.findClose(toks, open, .l_paren, .r_paren) orelse body_l;
        for (open + 1..close) |i| {
            if (toks[i].kind == .colon and toks[i - 1].kind == .ident) try names.append(gpa, toks[i - 1].text);
        }
    }

    var i = body_l + 1;
    while (i < body_r) : (i += 1) {
        const t = toks[i];
        switch (t.kind) {
            .l_brace => try scopes.append(gpa, .{ .first = names.items.len }),
            .r_brace => {
                closeScope(&scopes, &names);
                if (scopes.items.len > 1 and scopes.items[scopes.items.len - 1].is_for) closeScope(&scopes, &names);
            },
            .ident => {
                if (std.mem.eql(u8, t.text, "for")) {
                    try scopes.append(gpa, .{ .first = names.items.len, .is_for = true });
                    continue;
                }
                const is_var = std.mem.eql(u8, t.text, "var");
                if (!is_var and !std.mem.eql(u8, t.text, "let") and !std.mem.eql(u8, t.text, "const")) continue;
                var n = i + 1;
                if (is_var and toks[n].kind == .lt) n = (layout.findClose(toks, n, .lt, .gt) orelse continue) + 1;
                if (n >= body_r or toks[n].kind != .ident) continue;
                const name = toks[n].text;
                for (names.items[scopes.items[scopes.items.len - 1].first..]) |prev| if (std.mem.eql(u8, prev, name)) {
                    try addDiagFn(gpa, rep, .duplicate_declaration, .err, toks[n].loc(), "'{s}' is already declared in this scope", .{name});
                    break;
                };
                try names.append(gpa, name);
                i = n;
            },
            else => {},
        }
    }
}

/// The function scope stays open, so unbalanced braces cannot empty the stack.
fn closeScope(scopes: *std.ArrayList(Scope), names: *std.ArrayList([]const u8)) void {
    if (scopes.items.len == 1) return;
    names.shrinkRetainingCapacity(scopes.pop().?.first);
}
