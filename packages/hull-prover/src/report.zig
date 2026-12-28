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

    pub fn isWarning(self: Diagnostic) bool {
        return std.mem.startsWith(u8, self.code, "W_");
    }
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
        for (self.diagnostics.items) |d| if (!d.isWarning()) return false;
        return true;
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
        if (!std.mem.startsWith(u8, code, "W_")) proof.proven_safe = false;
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
    decl_float_mask: FloatMask = ZERO_FLOAT_MASK,
    decl_int_mask: FloatMask = ZERO_FLOAT_MASK,
    vec3u_mask: FloatMask = ZERO_FLOAT_MASK,
    vec3u_param_mask: FloatMask = ZERO_FLOAT_MASK,
    int_tys: [MAX_VARS]?iv.IntType,
    len: u16,
    reachable: bool,

    // `Env` is about 12 KB. Each method writes through `self`: a by-value result copies all of it.

    pub fn reset(self: *Env, var_count: u16, inits: *const [MAX_VARS]iv.AbsVal, int_tys: *const [MAX_VARS]?iv.IntType, float_mask: FloatMask, vec3u_mask: FloatMask) void {
        @memcpy(self.vars[0..var_count], inits[0..var_count]);
        @memcpy(self.int_tys[0..var_count], int_tys[0..var_count]);
        self.float_mask = float_mask;
        self.decl_float_mask = float_mask;
        self.decl_int_mask = ZERO_FLOAT_MASK;
        self.vec3u_mask = vec3u_mask;
        self.vec3u_param_mask = vec3u_mask;
        for (0..var_count) |vi| if (int_tys[vi] != null) self.setDeclInt(@intCast(vi), true);
        self.len = var_count;
        self.reachable = true;
    }

    pub inline fn isFloat(self: *const Env, vid: VarId) bool {
        return (self.float_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn isDeclFloat(self: *const Env, vid: VarId) bool {
        return (self.decl_float_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn isDeclInt(self: *const Env, vid: VarId) bool {
        return (self.decl_int_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn setFloat(self: *Env, vid: VarId, flt: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (flt) self.float_mask[vid >> 6] |= bit else self.float_mask[vid >> 6] &= ~bit;
    }

    pub inline fn setDeclFloat(self: *Env, vid: VarId, flt: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (flt) self.decl_float_mask[vid >> 6] |= bit else self.decl_float_mask[vid >> 6] &= ~bit;
    }

    pub inline fn setDeclInt(self: *Env, vid: VarId, is_decl: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (is_decl) self.decl_int_mask[vid >> 6] |= bit else self.decl_int_mask[vid >> 6] &= ~bit;
    }

    pub inline fn isVec3u(self: *const Env, vid: VarId) bool {
        return (self.vec3u_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn setVec3u(self: *Env, vid: VarId, v: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (v) self.vec3u_mask[vid >> 6] |= bit else self.vec3u_mask[vid >> 6] &= ~bit;
    }

    pub inline fn isVec3uParam(self: *const Env, vid: VarId) bool {
        return (self.vec3u_param_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub inline fn setVec3uParam(self: *Env, vid: VarId, v: bool) void {
        const bit = @as(u64, 1) << @intCast(vid & 63);
        if (v) self.vec3u_param_mask[vid >> 6] |= bit else self.vec3u_param_mask[vid >> 6] &= ~bit;
    }

    pub inline fn setType(self: *Env, vid: VarId, flt: bool, int_ty: ?iv.IntType) void {
        self.setFloat(vid, flt);
        self.int_tys[vid] = int_ty;
    }

    pub fn resetUnreachable(self: *Env, var_count: u16) void {
        self.float_mask = ZERO_FLOAT_MASK;
        self.decl_float_mask = ZERO_FLOAT_MASK;
        self.decl_int_mask = ZERO_FLOAT_MASK;
        self.vec3u_mask = ZERO_FLOAT_MASK;
        self.vec3u_param_mask = ZERO_FLOAT_MASK;
        self.len = var_count;
        self.reachable = false;
    }

    pub fn copyFrom(self: *Env, src: *const Env) void {
        if (src.reachable) {
            @memcpy(self.vars[0..src.len], src.vars[0..src.len]);
            @memcpy(self.int_tys[0..src.len], src.int_tys[0..src.len]);
        }
        self.float_mask = src.float_mask;
        self.decl_float_mask = src.decl_float_mask;
        self.decl_int_mask = src.decl_int_mask;
        self.vec3u_mask = src.vec3u_mask;
        self.vec3u_param_mask = src.vec3u_param_mask;
        self.len = src.len;
        self.reachable = src.reachable;
    }

    pub fn joinWith(self: *Env, other: *const Env) void {
        if (!other.reachable) return;
        if (!self.reachable) return self.copyFrom(other);
        _ = self.combine(other, iv.AbsVal.join);
    }

    /// Returns true when `self` changed.
    pub fn widenWith(self: *Env, next: *const Env) bool {
        if (!next.reachable) return false;
        if (!self.reachable) {
            self.copyFrom(next);
            return true;
        }
        return self.combine(next, iv.AbsVal.widen);
    }

    /// Returns true when `self` changed.
    pub fn narrowWith(self: *Env, next: *const Env) bool {
        if (!self.reachable) return false;
        if (!next.reachable) {
            self.reachable = false;
            return true;
        }
        return self.combine(next, iv.AbsVal.narrow);
    }

    fn combine(self: *Env, other: *const Env, comptime op: fn (iv.AbsVal, iv.AbsVal) callconv(.@"inline") iv.AbsVal) bool {
        var changed = false;
        for (&self.float_mask, other.float_mask) |*mask, other_mask| {
            changed = changed or (other_mask & ~mask.*) != 0;
            mask.* |= other_mask;
        }
        for (&self.decl_float_mask, other.decl_float_mask) |*mask, other_mask| {
            const next = mask.* & other_mask;
            changed = changed or next != mask.*;
            mask.* = next;
        }
        for (&self.decl_int_mask, other.decl_int_mask) |*mask, other_mask| {
            const next = mask.* & other_mask;
            changed = changed or next != mask.*;
            mask.* = next;
        }
        for (&self.vec3u_mask, other.vec3u_mask) |*mask, other_mask| {
            const next = mask.* & other_mask;
            changed = changed or next != mask.*;
            mask.* = next;
        }
        for (&self.vec3u_param_mask, other.vec3u_param_mask) |*mask, other_mask| {
            const next = mask.* & other_mask;
            changed = changed or next != mask.*;
            mask.* = next;
        }
        for (self.int_tys[0..self.len], other.int_tys[0..self.len]) |*ty, other_ty| {
            if (ty.* == null or ty.* == other_ty) continue;
            ty.* = null;
            changed = true;
        }
        for (self.vars[0..self.len], other.vars[0..self.len]) |*v, other_v| {
            const next = op(v.*, other_v);
            changed = changed or !next.eql(v.*);
            v.* = next;
        }
        return changed;
    }
};

/// Single saved outer lexical binding pushed onto `Ctx.scope_stack` when shadowed in a nested block.
pub const ScopeEntry = struct {
    vid: VarId,
    val: iv.AbsVal,
    is_float: bool,
    decl_float: bool,
    decl_int: bool,
    is_vec3u: bool,
    is_vec3u_param: bool,
    int_ty: ?iv.IntType,

    pub fn capture(env: *const Env, vid: VarId) ScopeEntry {
        return .{
            .vid = vid,
            .val = env.vars[vid],
            .is_float = env.isFloat(vid),
            .decl_float = env.isDeclFloat(vid),
            .decl_int = env.isDeclInt(vid),
            .is_vec3u = env.isVec3u(vid),
            .is_vec3u_param = env.isVec3uParam(vid),
            .int_ty = env.int_tys[vid],
        };
    }

    pub fn restore(self: ScopeEntry, env: *Env) void {
        env.vars[self.vid] = self.val;
        env.setFloat(self.vid, self.is_float);
        env.setDeclFloat(self.vid, self.decl_float);
        env.setDeclInt(self.vid, self.decl_int);
        env.setVec3u(self.vid, self.is_vec3u);
        env.setVec3uParam(self.vid, self.is_vec3u_param);
        env.int_tys[self.vid] = self.int_ty;
    }
};
