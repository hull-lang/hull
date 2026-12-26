//! Pure Layer 1 compute-cost metadata, peak-variable attribution, overlap
//! deduplication, and `W_WGSL_COMPUTE_REG_PRESSURE` message formatting.
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, and
//! `wgsl_compute_perf_types.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const ty = @import("wgsl_compute_perf_types.zig");

const Token = layout.Token;
const LocalLive = ty.LocalLive;

pub const MAX_COMPUTE_LIVE_SCALARS: u32 = 64;
pub const MAX_PEAK_LIVE_VARS: usize = 32;

pub const LiveVar = struct {
    name: []const u8,
    width: u32,
};

pub const ComputeCostMeta = struct {
    name: []const u8,
    peak_live_scalars: u32,
    peak_line: u32 = 0,
    peak_fn: []const u8 = "",
    peak_live_vars: [MAX_PEAK_LIVE_VARS][]const u8 = undefined,
    peak_live_var_count: u8 = 0,
    alu_ops: u32,
    mem_ops: u32,

    pub fn peakLiveVars(self: *const ComputeCostMeta) []const []const u8 {
        return self.peak_live_vars[0..self.peak_live_var_count];
    }
};

pub const OverlapRes = struct {
    overlap: u32 = 0,
    seen: [16]usize = undefined,
    seen_len: usize = 0,
};

/// Computes how many scalars of `callee`'s parameters are already counted in `locals` at `call_tok`,
/// so inlined calls like `get_dual_corner(e, c)` do not double-count live caller struct locals.
pub fn computeCallOverlap(
    toks: []const Token,
    call_tok: usize,
    locals: []const LocalLive,
    callee_params: []const u32,
) OverlapRes {
    var res: OverlapRes = .{};
    if (call_tok + 1 >= toks.len or toks[call_tok + 1].kind != .l_paren) return res;
    const rp = layout.findClose(toks, call_tok + 1, .l_paren, .r_paren) orelse return res;
    var arg_idx: usize = 0;
    var pos = call_tok + 2;
    while (pos < rp and arg_idx < callee_params.len) : (arg_idx += 1) {
        var depth: usize = 0;
        var end = pos;
        while (end < rp) : (end += 1) switch (toks[end].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -|= 1,
            .comma => if (depth == 0) break,
            else => {},
        };
        var s = pos;
        var e = end;
        while (s + 1 < e and toks[s].kind == .l_paren and toks[e - 1].kind == .r_paren) {
            if ((layout.findClose(toks, s, .l_paren, .r_paren) orelse 0) != e - 1) break;
            s += 1;
            e -= 1;
        }
        if (s + 1 == e and toks[s].kind == .ident) {
            const arg_name = toks[s].text;
            var k = locals.len;
            while (k > 0) {
                k -= 1;
                const lv = locals[k];
                if (lv.decl_tok <= call_tok and call_tok <= lv.last_use and std.mem.eql(u8, lv.name, arg_name)) {
                    var dup = false;
                    for (res.seen[0..res.seen_len]) |prev| if (prev == k) {
                        dup = true;
                        break;
                    };
                    if (!dup) {
                        if (res.seen_len < res.seen.len) {
                            res.seen[res.seen_len] = k;
                            res.seen_len += 1;
                        }
                        res.overlap +|= @min(lv.width, callee_params[arg_idx]);
                    }
                    break;
                }
            }
        }
        pos = if (end < rp) end + 1 else rp;
    }
    return res;
}

pub fn insertTopLiveVar(
    top: *[MAX_PEAK_LIVE_VARS]LiveVar,
    top_len: *usize,
    lv: LiveVar,
) void {
    var i: usize = 0;
    while (i < top_len.*) : (i += 1) {
        if (std.mem.eql(u8, top[i].name, lv.name)) {
            if (lv.width > top[i].width) {
                top[i].width = lv.width;
                var j = i;
                while (j > 0 and top[j - 1].width < top[j].width) : (j -= 1) {
                    const tmp = top[j - 1];
                    top[j - 1] = top[j];
                    top[j] = tmp;
                }
            }
            return;
        }
    }
    if (top_len.* < MAX_PEAK_LIVE_VARS) {
        var j = top_len.*;
        while (j > 0 and top[j - 1].width < lv.width) : (j -= 1) {
            top[j] = top[j - 1];
        }
        top[j] = lv;
        top_len.* += 1;
        return;
    }
    if (lv.width <= top[MAX_PEAK_LIVE_VARS - 1].width) return;
    var j: usize = MAX_PEAK_LIVE_VARS - 1;
    while (j > 0 and top[j - 1].width < lv.width) : (j -= 1) {
        top[j] = top[j - 1];
    }
    top[j] = lv;
}

pub fn formatRegPressureMessage(
    gpa: std.mem.Allocator,
    cc: *const ComputeCostMeta,
    injected_spec: ?[]const u8,
) std.mem.Allocator.Error![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.print(
        gpa,
        "@compute '{s}' has estimated peak live scalar pressure {d} at line {d}",
        .{ cc.name, cc.peak_live_scalars, cc.peak_line },
    );
    if (cc.peak_fn.len > 0 and !std.mem.eql(u8, cc.peak_fn, cc.name)) {
        try buf.print(gpa, " in fn '{s}'", .{cc.peak_fn});
    }
    try buf.appendSlice(gpa, " (");
    if (injected_spec) |spec| {
        try buf.print(gpa, "in @hull-structs \"{s}\"; ", .{spec});
    }
    try buf.print(
        gpa,
        "budget <= {d}; alu={d}, mem={d}",
        .{ MAX_COMPUTE_LIVE_SCALARS, cc.alu_ops, cc.mem_ops },
    );
    const vars = cc.peakLiveVars();
    if (vars.len > 0) {
        try buf.appendSlice(gpa, "; top live vars: ");
        const show = @min(vars.len, 8);
        for (vars[0..show], 0..) |vname, vi| {
            if (vi > 0) try buf.appendSlice(gpa, ", ");
            try buf.appendSlice(gpa, vname);
        }
        if (vars.len > show) {
            try buf.print(gpa, ", +{d} more", .{vars.len - show});
        }
    }
    try buf.appendSlice(gpa, "; risk of GPU occupancy cliff)");
    return buf.toOwnedSlice(gpa);
}
