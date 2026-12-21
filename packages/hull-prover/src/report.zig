//! Pure Layer 1 proof report types (`Diagnostic`, `BceSite`, `ActionProof`,
//! `ProofOptions`, `ProofReport`) and stack-only abstract environment `Env`.
//! Zero I/O, zero external deps.

const std = @import("std");
const syntax = @import("hull_syntax");
const iv = @import("interval.zig");

pub const MAX_VARS: usize = 256;
pub const VarId = u16;
pub const FloatMask = [MAX_VARS / 64]u64;
pub const ZERO_FLOAT_MASK: FloatMask = .{ 0, 0, 0, 0 };
pub const Span = struct { start: u32, end: u32 };

pub const Diagnostic = struct {
    code: []const u8,
    message: []const u8,
    counterexample: []const u8,
    tip: []const u8,
    byte_start: u32,
    byte_end: u32,
    line: u32,
    col: u32,
};

pub const BceSite = struct {
    action_name: []const u8,
    table_name: []const u8,
    col_name: []const u8,
    capacity: i64,
    span: Span,
    index_interval: iv.Interval,
    in_bounds: bool,
};

pub const ActionProof = struct {
    name: []const u8,
    proven_safe: bool = true,
    bounds_checks_eliminated: u32 = 0,
    div_checks_eliminated: u32 = 0,
    overflow_checks_eliminated: u32 = 0,
    invariants_proven: u32 = 0,
    widen_iterations: u32 = 0,
    narrow_iterations: u32 = 0,
    return_interval: iv.Interval = iv.Interval.BOTTOM,
};

pub const ProofOptions = struct {
    skip_literal_div_zero: bool = true,
};

pub const ProofReport = struct {
    diagnostics: std.ArrayList(Diagnostic) = .empty,
    bce_sites: std.ArrayList(BceSite) = .empty,
    actions: std.ArrayList(ActionProof) = .empty,
    owned_strings: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *ProofReport, gpa: std.mem.Allocator) void {
        self.diagnostics.deinit(gpa);
        self.bce_sites.deinit(gpa);
        self.actions.deinit(gpa);
        for (self.owned_strings.items) |s| gpa.free(s);
        self.owned_strings.deinit(gpa);
    }

    pub fn hasCode(self: *const ProofReport, code: []const u8) bool {
        for (self.diagnostics.items) |d| if (std.mem.eql(u8, d.code, code)) return true;
        return false;
    }

    pub fn isAllSafe(self: *const ProofReport) bool {
        return self.diagnostics.items.len == 0;
    }

    pub fn allocStr(self: *ProofReport, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const s = try std.fmt.allocPrint(gpa, fmt, args);
        errdefer gpa.free(s);
        try self.owned_strings.append(gpa, s);
        return s;
    }

    pub fn dupeStr(self: *ProofReport, gpa: std.mem.Allocator, s: []const u8) ![]const u8 {
        const copy = try gpa.dupe(u8, s);
        errdefer gpa.free(copy);
        try self.owned_strings.append(gpa, copy);
        return copy;
    }

    pub fn emitDiag(self: *ProofReport, gpa: std.mem.Allocator, source: []const u8, proof: *ActionProof, span: Span, code: []const u8, msg: []const u8, ce: []const u8, tip: []const u8) !void {
        proof.proven_safe = false;
        const lc = syntax.lexer.lineCol(source, span.start);
        try self.diagnostics.append(gpa, .{
            .code = code,
            .message = msg,
            .counterexample = ce,
            .tip = tip,
            .byte_start = span.start,
            .byte_end = span.end,
            .line = lc.line,
            .col = lc.col,
        });
    }
};

/// Stack-allocated abstract environment (zero heap allocations per block/branch/loop).
pub const Env = struct {
    vars: [MAX_VARS]iv.AbsVal,
    float_mask: FloatMask = ZERO_FLOAT_MASK,
    len: u16,
    reachable: bool,

    pub inline fn init(var_count: u16, inits: *const [MAX_VARS]iv.AbsVal, float_mask: FloatMask) Env {
        var out: Env = .{ .vars = undefined, .float_mask = float_mask, .len = var_count, .reachable = true };
        @memcpy(out.vars[0..var_count], inits[0..var_count]);
        return out;
    }

    pub inline fn isFloat(self: *const Env, vid: VarId) bool {
        return (self.float_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn setFloat(self: *Env, vid: VarId, flt: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (flt) self.float_mask[vid >> 6] |= bit else self.float_mask[vid >> 6] &= ~bit;
    }

    pub inline fn unreachableEnv(var_count: u16) Env {
        return .{ .vars = undefined, .float_mask = ZERO_FLOAT_MASK, .len = var_count, .reachable = false };
    }

    pub inline fn clone(src: *const Env) Env {
        var out: Env = .{ .vars = undefined, .float_mask = src.float_mask, .len = src.len, .reachable = src.reachable };
        if (src.reachable) @memcpy(out.vars[0..src.len], src.vars[0..src.len]);
        return out;
    }

    pub inline fn eql(a: *const Env, b: *const Env) bool {
        if (a.reachable != b.reachable) return false;
        if (!a.reachable) return true;
        if (!std.mem.eql(u64, &a.float_mask, &b.float_mask)) return false;
        for (0..a.len) |i| if (!a.vars[i].eql(b.vars[i])) return false;
        return true;
    }

    inline fn orMask(a: FloatMask, b: FloatMask) FloatMask {
        return .{ a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3] };
    }

    pub inline fn join(a: *const Env, b: *const Env) Env {
        if (!a.reachable) return b.clone();
        if (!b.reachable) return a.clone();
        var out: Env = .{ .vars = undefined, .float_mask = orMask(a.float_mask, b.float_mask), .len = a.len, .reachable = true };
        for (0..a.len) |i| out.vars[i] = a.vars[i].join(b.vars[i]);
        return out;
    }

    pub inline fn widen(prev: *const Env, next: *const Env) Env {
        if (!prev.reachable) return next.clone();
        if (!next.reachable) return prev.clone();
        var out: Env = .{ .vars = undefined, .float_mask = orMask(prev.float_mask, next.float_mask), .len = prev.len, .reachable = true };
        for (0..prev.len) |i| out.vars[i] = prev.vars[i].widen(next.vars[i]);
        return out;
    }

    pub inline fn narrow(prev: *const Env, next: *const Env) Env {
        if (!prev.reachable or !next.reachable) return unreachableEnv(prev.len);
        var out: Env = .{ .vars = undefined, .float_mask = orMask(prev.float_mask, next.float_mask), .len = prev.len, .reachable = true };
        for (0..prev.len) |i| out.vars[i] = prev.vars[i].narrow(next.vars[i]);
        return out;
    }
};
