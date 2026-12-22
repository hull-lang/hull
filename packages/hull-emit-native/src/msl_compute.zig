//! Pure Layer 1 Composable `@canvas ComputePass` -> Apple Metal Shading Language (MSL) Compiler.
//! Detects `@canvas ComputePass(...)` / `ComputePass(...)` directly from `ParsedUnit` + `IrModule`.
//! Strict tree-shaking: emits 0 bytes when no `ComputePass` is declared.
//! Pure Layer 1 invariant: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `native_slab_c`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const slab_c = @import("native_slab_c.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const ComputeBinding = struct {
    prop_name: []const u8,
    table_name: []const u8,
    binding_idx: u32,
    capacity: u32,
    col_count: u32,
    is_ring: bool,
};

pub const ComputePassIr = struct {
    pass_idx: u32,
    canvas_id: u32,
    name: []const u8 = "",
    mode: []const u8 = "integrate",
    msl_body: []const u8 = "",
    workgroup: u32 = 64,
    count: u32 = 0,
    explicit_count: bool = false,
    source: ?ComputeBinding = null,
    aux: ?ComputeBinding = null,
    col_x: i32 = -1,
    col_y: i32 = -1,
    col_vx: i32 = -1,
    col_vy: i32 = -1,
};

pub const ComputePassSet = struct {
    passes: std.ArrayList(ComputePassIr) = .empty,

    pub fn deinit(self: *ComputePassSet, gpa: std.mem.Allocator) void { self.passes.deinit(gpa); }
    pub fn hasAny(self: *const ComputePassSet) bool { return self.passes.items.len > 0; }
};

pub const MSL_COMPUTE_HEADER =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\
;

pub const MSL_COMPUTE_UNIFORM =
    \\struct ComputeU {
    \\    float dt; float time_s; uint count; uint cap;
    \\    float cam_x; float cam_y; float viewport_w; float viewport_h;
    \\};
    \\
    \\
;

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir: *const ir_mod.IrModule) !ComputePassSet {
    var set: ComputePassSet = .{};
    errdefer set.deinit(gpa);
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);

    for (ir.gpu_canvases.items) |*cv| {
        if (cv.node_idx >= ir.views.nodes.items.len) continue;
        const node = &ir.views.nodes.items[cv.node_idx];
        if (node.body_start_tok >= node.body_end_tok) continue;
        try scanRange(gpa, source, tokens, tags, node.body_start_tok, @min(@as(usize, node.body_end_tok), tags.len), ir, cv.id, cv.view_name, &set);
    }

    if (!set.hasAny()) {
        for (ir.views.views.items) |*v| {
            const rn = v.root_node orelse continue;
            if (rn >= ir.views.nodes.items.len) continue;
            const node = &ir.views.nodes.items[rn];
            if (node.body_start_tok >= node.body_end_tok) continue;
            try scanRange(gpa, source, tokens, tags, node.body_start_tok, @min(@as(usize, node.body_end_tok), tags.len), ir, 0, v.name, &set);
        }
    }
    return set;
}

pub const MAX_COMPUTE_GROUPS: u32 = 65535;
pub const MAX_COMPUTE_COUNT: u32 = 16_777_216;

pub fn clampComputeCount(raw_count: u32, workgroup: u32, source_cap: u32) u32 {
    const wg: u64 = @min(@max(workgroup, 1), 1024);
    const max_by_grid: u64 = @min(@as(u64, MAX_COMPUTE_GROUPS) * wg, MAX_COMPUTE_COUNT);
    var c: u64 = if (raw_count > 0) raw_count else if (source_cap > 0) source_cap else 64;
    if (source_cap > 0) c = @min(c, source_cap);
    return @intCast(@min(c, max_by_grid));
}

fn scanRange(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    start: usize,
    end: usize,
    ir: *const ir_mod.IrModule,
    canvas_id: u32,
    view_name: []const u8,
    set: *ComputePassSet,
) !void {
    var i: usize = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident or !eql(lexer.sliceOf(source, tokens, i), "ComputePass")) continue;
        const cur = skipC(tags, i + 1, end);
        if (cur >= end or tags[cur] != .l_paren) continue;
        const rp = matchParen(tags, cur, end) orelse continue;
        var pass: ComputePassIr = .{ .pass_idx = @intCast(set.passes.items.len), .canvas_id = canvas_id };
        parsePassProps(source, tokens, cur + 1, rp, ir, view_name, &pass);
        const src_cap: u32 = if (pass.source) |s| s.capacity else 0;
        pass.count = clampComputeCount(pass.count, pass.workgroup, src_cap);
        try set.passes.append(gpa, pass);
        i = rp;
    }
}

fn parsePassProps(source: []const u8, tokens: *const TokenList, start: usize, end: usize, ir: *const ir_mod.IrModule, view_name: []const u8, pass: *ComputePassIr) void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        if (tags[i] == .comment or tags[i] == .comma) { i += 1; continue; }
        const col = skipC(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) { i += 1; continue; }
        const key = lexer.sliceOf(source, tokens, i);
        const vs = skipC(tags, col + 1, end);
        const ve = propValEnd(tags, vs, end);
        const raw = std.mem.trim(u8, sliceRange(source, tokens, vs, ve), " \t\r\n");

        if (eql(key, "name") or eql(key, "id")) {
            pass.name = unquote(raw);
        } else if (eql(key, "mode")) {
            pass.mode = unquote(raw);
        } else if (eql(key, "msl")) {
            pass.msl_body = unquote(raw);
        } else if (eql(key, "workgroup") or eql(key, "workgroup_size")) {
            pass.workgroup = @min(@max(std.fmt.parseInt(u32, raw, 10) catch 64, 1), 1024);
        } else if (eql(key, "count")) {
            const parsed = std.fmt.parseInt(u32, raw, 10) catch 0;
            if (parsed > 0) { pass.count = parsed; pass.explicit_count = true; }
        } else if (eql(key, "source")) {
            if (resolveTable(ir, view_name, raw)) |tbl| pass.source = makeBinding("source", tbl, 1, pass);
        } else if (eql(key, "aux")) {
            if (resolveTable(ir, view_name, raw)) |tbl| pass.aux = makeBinding("aux", tbl, 2, null);
        }
        i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
    }
}

fn makeBinding(prop: []const u8, tbl: *const ir_mod.schema.SlabTable, bidx: u32, pass: ?*ComputePassIr) ComputeBinding {
    var ncols: u32 = 0;
    for (tbl.columns.items) |c| {
        if (c.kind != .array and c.kind != .scalar) continue;
        if (pass) |p| {
            const ci: i32 = @intCast(ncols);
            if (eql(c.name, "x")) p.col_x = ci else if (eql(c.name, "y")) p.col_y = ci else if (eql(c.name, "vx")) p.col_vx = ci else if (eql(c.name, "vy")) p.col_vy = ci;
        }
        ncols += 1;
    }
    return .{ .prop_name = prop, .table_name = tbl.name, .binding_idx = bidx, .capacity = tbl.capacity, .col_count = @max(ncols, 1), .is_ring = tbl.policy == .ring };
}

/// Appends tree-shaken Apple Metal compute kernels (`kernel void cs_cp_<i>(...)`).
/// Emits 0 bytes when `!set.hasAny()`.
pub fn appendMsl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), set: *const ComputePassSet, emit_header: bool) !void {
    if (!set.hasAny()) return;
    if (emit_header) try out.appendSlice(gpa, MSL_COMPUTE_HEADER);
    try out.appendSlice(gpa, MSL_COMPUTE_UNIFORM);
    for (set.passes.items) |*p| try appendKernel(gpa, out, p);
}

pub fn isSafeMslBody(body: []const u8) bool {
    // Phase-1 check: reject NUL bytes and C/MSL trigraphs anywhere (including comments/strings).
    for (body, 0..) |ch, k| {
        if (ch == 0) return false;
        if (ch == '?' and k + 2 < body.len and body[k + 1] == '?') {
            switch (body[k + 2]) {
                '=', '/', '\'', '(', ')', '!', '<', '>', '-' => return false,
                else => {},
            }
        }
    }
    var brace_depth: i32 = 0;
    var i: usize = 0;
    while (i < body.len) {
        const c = body[i];
        if (c == '/' and i + 1 < body.len and body[i + 1] == '/') {
            i += 2;
            while (i < body.len and body[i] != '\n') : (i += 1) {}
            continue;
        }
        if (c == '/' and i + 1 < body.len and body[i + 1] == '*') {
            i += 2;
            var closed = false;
            while (i + 1 < body.len) : (i += 1) {
                if (body[i] == '*' and body[i + 1] == '/') { i += 2; closed = true; break; }
            }
            if (!closed) return false;
            continue;
        }
        if (c == '"' or c == '\'') {
            const q = c;
            i += 1;
            var closed = false;
            while (i < body.len) {
                if (body[i] == 0 or body[i] == '\n' or body[i] == '\r') return false;
                if (body[i] == '\\') {
                    if (i + 1 >= body.len) return false;
                    i += 2;
                    continue;
                }
                if (body[i] == q) { i += 1; closed = true; break; }
                i += 1;
            }
            if (!closed) return false;
            continue;
        }
        if (c == '#') return false;
        if (c == '[' and i + 1 < body.len and body[i + 1] == '[') return false;
        if (c == '{') {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if (c == '}') {
            brace_depth -= 1;
            if (brace_depth < 0) return false;
            i += 1;
            continue;
        }
        if (std.ascii.isAlphabetic(c) or c == '_') {
            const st = i;
            while (i < body.len and (std.ascii.isAlphanumeric(body[i]) or body[i] == '_')) : (i += 1) {}
            const word = body[st..i];
            if (eql(word, "kernel") or eql(word, "vertex") or eql(word, "fragment") or eql(word, "namespace")) return false;
            continue;
        }
        i += 1;
    }
    return brace_depth == 0;
}

fn appendKernel(gpa: std.mem.Allocator, out: *std.ArrayList(u8), p: *const ComputePassIr) !void {
    if (p.msl_body.len > 0 and !isSafeMslBody(p.msl_body)) return error.UnsafeMslBody;
    try slab_c.appendFmt(gpa, out,
        \\kernel void cs_cp_{d}(
        \\    constant ComputeU& cp_u [[buffer(0)]],
        \\    device float* cp_src [[buffer(1)]],
        \\
    , .{p.pass_idx});
    if (p.aux != null) try out.appendSlice(gpa, "    device float* cp_aux [[buffer(2)]],\n");
    try out.appendSlice(gpa,
        \\    uint gid [[thread_position_in_grid]]) {
        \\    uint idx = gid;
        \\    if (idx >= cp_u.count || idx >= cp_u.cap) return;
        \\    float dt = cp_u.dt;
        \\    uint cap = cp_u.cap;
        \\
    );
    if (p.msl_body.len > 0) {
        try out.appendSlice(gpa, p.msl_body);
        try out.appendSlice(gpa, "\n}\n\n");
        return;
    }
    if (p.aux != null) try out.appendSlice(gpa, "    (void)cp_aux;\n");
    try appendIntegrateBody(gpa, out, p);
}

fn appendIntegrateBody(gpa: std.mem.Allocator, out: *std.ArrayList(u8), p: *const ComputePassIr) !void {
    const has_4 = p.col_x >= 0 and p.col_y >= 0 and p.col_vx >= 0 and p.col_vy >= 0;
    const ncols: u32 = if (p.source) |s| s.col_count else 0;
    if (has_4 or ncols >= 4) {
        const cx: u32 = if (has_4) @intCast(p.col_x) else 0;
        const cy: u32 = if (has_4) @intCast(p.col_y) else 1;
        const cvx: u32 = if (has_4) @intCast(p.col_vx) else 2;
        const cvy: u32 = if (has_4) @intCast(p.col_vy) else 3;
        try slab_c.appendFmt(gpa, out,
            \\    uint xi = {d}u * cap + idx;
            \\    uint yi = {d}u * cap + idx;
            \\    uint vxi = {d}u * cap + idx;
            \\    uint vyi = {d}u * cap + idx;
            \\    float x = cp_src[xi]; float y = cp_src[yi];
            \\    float vx = cp_src[vxi]; float vy = cp_src[vyi];
            \\    x += vx * dt; y += vy * dt;
            \\    float bw = max(cp_u.viewport_w, 1.0f);
            \\    float bh = max(cp_u.viewport_h, 1.0f);
            \\    if (x < 0.0f || x > bw) {{ vx = -vx; x = clamp(x, 0.0f, bw); }}
            \\    if (y < 0.0f || y > bh) {{ vy = -vy; y = clamp(y, 0.0f, bh); }}
            \\    cp_src[xi] = x; cp_src[yi] = y;
            \\    cp_src[vxi] = vx; cp_src[vyi] = vy;
            \\}}
            \\
            \\
        , .{ cx, cy, cvx, cvy });
    } else if ((p.col_x >= 0 and p.col_vx >= 0) or ncols >= 2) {
        const cx: u32 = if (p.col_x >= 0) @intCast(p.col_x) else 0;
        const cvx: u32 = if (p.col_vx >= 0) @intCast(p.col_vx) else 1;
        try slab_c.appendFmt(gpa, out, "    uint xi = {d}u * cap + idx;\n    uint vxi = {d}u * cap + idx;\n    cp_src[xi] = cp_src[xi] + cp_src[vxi] * dt;\n}}\n\n", .{ cx, cvx });
    } else {
        try out.appendSlice(gpa, "    (void)cap;\n    cp_src[idx] = cp_src[idx] + dt;\n}\n\n");
    }
}

fn resolveTable(ir: *const ir_mod.IrModule, view_name: []const u8, raw: []const u8) ?*const ir_mod.schema.SlabTable {
    const base = if (std.mem.indexOfScalar(u8, raw, '.')) |dot| raw[0..dot] else raw;
    if (ir.findTable(base)) |t| return t;
    for (ir.views.views.items) |*v| {
        if (!eql(v.name, view_name)) continue;
        for (v.params.items) |p| if (eql(p.name, base)) return ir.findTable(p.type_name);
    }
    return null;
}

fn skipC(tags: []const Tag, start: usize, limit: usize) usize { var i = start; while (i < limit and tags[i] == .comment) : (i += 1) {} return i; }
fn matchParen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var d: usize = 0;
    for (start..limit) |i| { if (tags[i] == .l_paren) d += 1 else if (tags[i] == .r_paren) { d -= 1; if (d == 0) return i; } }
    return null;
}
fn propValEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_brace or tags[i] == .l_bracket) d += 1 else if (tags[i] == .r_paren or tags[i] == .r_brace or tags[i] == .r_bracket) d -|= 1 else if (tags[i] == .comma and d == 0) return i;
    }
    return limit;
}
fn sliceRange(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    if (start >= end or start >= tokens.len) return "";
    const starts = tokens.items(.start);
    const last = @min(end - 1, tokens.len - 1);
    return source[starts[start]..lexer.tokenEnd(source, tokens.items(.tag)[last], starts[last])];
}
fn unquote(raw: []const u8) []const u8 { return if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') raw[1 .. raw.len - 1] else raw; }
fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
