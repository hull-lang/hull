//! Core Simulator Value, Report, and Execution State Types (`SoaState`, `SimReport`).
//! Pure Layer 1 module importing ONLY `std`, `slab_syntax`, and `table_slab`.

const std = @import("std");
const syntax = @import("hull_syntax");
const lexer = syntax.lexer;
const Tag = lexer.Tag;

pub const table_slab = @import("table_slab.zig");
pub const OverflowPolicy = table_slab.OverflowPolicy;
pub const NONE_SLOT = table_slab.NONE_SLOT;
pub const Handle = table_slab.Handle;
pub const Dirty = table_slab.Dirty;
pub const SlabError = table_slab.SlabError;
pub const nextGen = table_slab.nextGen;
pub const TableSlab = table_slab.TableSlab;

pub const TestRunReport = struct {
    passed: u32 = 0,
    failed: u32 = 0,
    first_fail_line: u32 = 0,
    fail_lhs: i64 = 0,
    fail_rhs: i64 = 0,
    elapsed_ns: u64 = 0,
};

pub const SimReport = TestRunReport;

pub const ScalarField = struct {
    name: []const u8,
    val: Value,
};

pub const ScalarSlab = struct {
    type_name: []const u8,
    fields: std.ArrayList(ScalarField) = .empty,

    pub fn deinit(self: *ScalarSlab, gpa: std.mem.Allocator) void {
        self.fields.deinit(gpa);
    }

    pub fn get(self: *const ScalarSlab, name: []const u8) ?Value {
        for (self.fields.items) |f| {
            if (std.mem.eql(u8, f.name, name)) return f.val;
        }
        return null;
    }

    pub fn set(self: *ScalarSlab, gpa: std.mem.Allocator, name: []const u8, val: Value) !void {
        for (self.fields.items) |*f| {
            if (std.mem.eql(u8, f.name, name)) {
                f.val = val;
                return;
            }
        }
        try self.fields.append(gpa, .{ .name = name, .val = val });
    }
};

pub const Value = union(enum) {
    int: i64,
    boolean: bool,
    handle: Handle,
    opt_none: void,
    scalar_idx: usize,
    slab_idx: usize,
    unit: void,

    pub fn eql(a: Value, b: Value) bool {
        return switch (a) {
            .int => |av| b == .int and av == b.int,
            .boolean => |av| b == .boolean and av == b.boolean,
            .handle => |ah| b == .handle and Handle.eql(ah, b.handle),
            .opt_none => b == .opt_none,
            .scalar_idx => |ai| b == .scalar_idx and ai == b.scalar_idx,
            .slab_idx => |ai| b == .slab_idx and ai == b.slab_idx,
            .unit => b == .unit,
        };
    }
};

pub const EvalRes = struct {
    val: Value,
    next_tok: usize,
};

pub const VarEntry = struct {
    name: []const u8,
    val: Value,
};

pub const SlabSpec = struct {
    cap: u16,
    policy: OverflowPolicy,
};

pub const SoaState = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    vars: std.ArrayList(VarEntry) = .empty,
    scalars: std.ArrayList(ScalarSlab) = .empty,
    slabs: std.ArrayList(TableSlab) = .empty,
    assertion_failed: bool = false,
    fail_line: u32 = 0,
    fail_lhs: i64 = 0,
    fail_rhs: i64 = 0,

    pub fn deinit(self: *SoaState) void {
        for (self.scalars.items) |*s| s.deinit(self.gpa);
        self.scalars.deinit(self.gpa);
        for (self.slabs.items) |*slab| slab.deinit(self.gpa);
        self.slabs.deinit(self.gpa);
        self.vars.deinit(self.gpa);
    }

    pub fn getVar(self: *const SoaState, name: []const u8) ?Value {
        var i = self.vars.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.vars.items[i].name, name)) {
                return self.vars.items[i].val;
            }
        }
        return null;
    }

    pub fn setVar(self: *SoaState, name: []const u8, val: Value) !void {
        if (std.mem.eql(u8, name, "_")) return;
        for (self.vars.items) |*entry| {
            if (std.mem.eql(u8, entry.name, name)) {
                entry.val = val;
                return;
            }
        }
        try self.vars.append(self.gpa, .{ .name = name, .val = val });
    }

    pub fn tokSlice(self: *const SoaState, idx: usize) []const u8 {
        return lexer.sliceOf(self.source, &self.unit.tokens, idx);
    }

    pub fn findSlabDecl(self: *const SoaState, name: []const u8) ?SlabSpec {
        const kinds = self.unit.parse.decls.items(.kind);
        const name_ids = self.unit.parse.decls.items(.name_id);
        const caps = self.unit.parse.decls.items(.capacity);
        const policies = self.unit.parse.decls.items(.policy);
        for (kinds, 0..) |k, i| {
            if (k == .hull and std.mem.eql(u8, self.unit.pool.slice(name_ids[i]), name)) {
                const cap: u16 = @intCast(@min(caps[i], NONE_SLOT - 1));
                return .{ .cap = if (cap == 0) 1 else cap, .policy = policies[i] };
            }
        }
        return null;
    }

    pub fn findActionDecl(self: *const SoaState, name: []const u8) ?usize {
        const kinds = self.unit.parse.decls.items(.kind);
        const name_ids = self.unit.parse.decls.items(.name_id);
        for (kinds, 0..) |k, i| {
            if (k == .action and std.mem.eql(u8, self.unit.pool.slice(name_ids[i]), name)) {
                return i;
            }
        }
        return null;
    }

    pub fn createSlab(self: *SoaState, cap: u16, policy: OverflowPolicy) !Value {
        try self.slabs.ensureUnusedCapacity(self.gpa, 1);
        self.slabs.appendAssumeCapacity(try TableSlab.init(self.gpa, cap, policy));
        return .{ .slab_idx = self.slabs.items.len - 1 };
    }
};

pub fn extractHandle(v: Value) ?Handle {
    return switch (v) {
        .handle => |h| h,
        else => null,
    };
}

pub fn skipComments(tags: []const Tag, start: usize, end_tok: usize) usize {
    var i = start;
    while (i < end_tok and tags[i] == .comment) : (i += 1) {}
    return i;
}

pub fn skipToNextLine(source: []const u8, tokens: *const lexer.TokenList, start: usize, end_tok: usize) usize {
    if (start >= end_tok) return end_tok;
    var i = start + 1;
    while (i < end_tok) : (i += 1) {
        if (lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
    }
    return end_tok;
}

pub fn findMatchingBrace(tags: []const Tag, open_idx: usize, limit: usize) ?usize {
    if (open_idx >= limit or tags[open_idx] != .l_brace) return null;
    var depth: usize = 0;
    var i = open_idx;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_brace) {
            depth += 1;
        } else if (tags[i] == .r_brace) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn parseSignedStripUnderscore(text: []const u8) ?i64 {
    var val: i64 = 0;
    var digits: usize = 0;
    for (text) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') break;
        val = val * 10 + @as(i64, c - '0');
        digits += 1;
    }
    return if (digits == 0) null else val;
}
