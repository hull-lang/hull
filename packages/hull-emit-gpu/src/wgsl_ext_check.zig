//! Pure Layer 1 WGSL Extension (`enable f16;`, `enable subgroups;`) and
//! `var<workgroup>` SRAM Byte-Budget Static Verifier (`wgsl_ext_check.zig`).
//! Enforced by `build.zig`: imports ONLY `std` and local `wgsl_layout.zig`.

const std = @import("std");
const layout = @import("wgsl_layout.zig");

const Token = layout.Token;
const StructInfo = layout.StructInfo;
const StrMap = std.StringHashMapUnmanaged([]const u8);
const StructMap = std.StringHashMapUnmanaged(StructInfo);

/// WebGPU Core default `maxComputeWorkgroupStorageSize` (16 KiB).
pub const MAX_WORKGROUP_STORAGE_BYTES: u32 = 16384;

pub const ExtSummary = struct {
    has_f16: bool = false,
    has_subgroups: bool = false,
    workgroup_bytes: u32 = 0,
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn isF16TypeIdent(name: []const u8) bool {
    if (eql(name, "f16") or eql(name, "vec2h") or eql(name, "vec3h") or eql(name, "vec4h")) return true;
    if (name.len == 7 and std.mem.startsWith(u8, name, "mat") and name[4] == 'x' and name[6] == 'h') {
        const c = name[3];
        const r = name[5];
        return c >= '2' and c <= '4' and r >= '2' and r <= '4';
    }
    return false;
}

pub fn isSubgroupBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "subgroupAdd",           "subgroupExclusiveAdd",  "subgroupInclusiveAdd",
        "subgroupMul",           "subgroupExclusiveMul",  "subgroupInclusiveMul",
        "subgroupMin",           "subgroupMax",           "subgroupAnd",
        "subgroupOr",            "subgroupXor",           "subgroupBroadcast",
        "subgroupBroadcastFirst","subgroupShuffle",       "subgroupShuffleXor",
        "subgroupShuffleUp",     "subgroupShuffleDown",   "subgroupBallot",
        "subgroupAll",           "subgroupAny",           "subgroupElect",
        "quadBroadcast",         "quadSwapX",             "quadSwapY",
        "quadSwapDiagonal",
    };
    for (fns) |f| if (eql(name, f)) return true;
    return false;
}

pub fn checkExtensionsAndWorkgroup(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    aliases: *const StrMap,
    structs: *const StructMap,
    rep: anytype,
    addDiagFn: anytype,
) !ExtSummary {
    var summary: ExtSummary = .{};
    var depth: usize = 0;
    var i: usize = 0;

    // Pass 1: collect top-level `enable <ext>, ...;` directives and sum `var<workgroup>` SRAM bytes.
    var first_wg_loc: ?layout.Loc = null;
    while (i < toks.len) {
        const t = toks[i];
        if (t.kind == .l_brace) {
            depth += 1;
            i += 1;
            continue;
        }
        if (t.kind == .r_brace) {
            depth -|= 1;
            i += 1;
            continue;
        }
        if (depth == 0 and t.kind == .ident and eql(t.text, "enable")) {
            i += 1;
            while (i < toks.len and toks[i].kind != .semi) : (i += 1) {
                if (toks[i].kind == .ident) {
                    if (eql(toks[i].text, "f16")) summary.has_f16 = true;
                    if (eql(toks[i].text, "subgroups")) summary.has_subgroups = true;
                }
            }
            if (i < toks.len and toks[i].kind == .semi) i += 1;
            continue;
        }
        if (depth == 0 and t.kind == .ident and eql(t.text, "var")) {
            var is_wg = false;
            var j = i + 1;
            if (j < toks.len and toks[j].kind == .lt) {
                const gt = layout.findClose(toks, j, .lt, .gt) orelse j;
                for (toks[j + 1 .. gt]) |at| {
                    if (at.kind == .ident and eql(at.text, "workgroup")) is_wg = true;
                }
                j = gt + 1;
            }
            if (is_wg and j + 2 < toks.len and toks[j].kind == .ident and toks[j + 1].kind == .colon) {
                if (first_wg_loc == null) first_wg_loc = t.loc();
                const tsp = layout.parseTypeSpan(wgsl, toks, j + 2);
                if (layout.resolveTypeLayoutDepth(tsp.text, aliases, structs, 0)) |lay| {
                    summary.workgroup_bytes = layout.roundUp(lay.align_bytes, summary.workgroup_bytes) +| lay.size;
                }
                i = tsp.next;
                continue;
            }
        }
        i += 1;
    }

    if (summary.workgroup_bytes > MAX_WORKGROUP_STORAGE_BYTES) {
        try addDiagFn(
            gpa,
            rep,
            .workgroup_storage_limit,
            .warning,
            first_wg_loc orelse layout.Loc{ .offset = 0, .line = 1, .col = 1 },
            "total var<workgroup> storage is {d}B (exceeds WebGPU Core default 16384B; request higher maxComputeWorkgroupStorageSize or shrink tiles)",
            .{summary.workgroup_bytes},
        );
    }

    // Pass 2: verify `enable f16;` and `enable subgroups;` are declared whenever used.
    var reported_f16 = false;
    var reported_sg = false;
    var k: usize = 0;
    while (k < toks.len) : (k += 1) {
        const t = toks[k];
        if (t.kind == .ident and eql(t.text, "enable")) {
            while (k < toks.len and toks[k].kind != .semi) : (k += 1) {}
            continue;
        }
        if (t.kind != .ident) continue;
        // Skip member field names after `.` and variable/param names before `:`
        if (k > 0 and toks[k - 1].kind == .punct and eql(toks[k - 1].text, ".")) continue;
        if (k + 1 < toks.len and toks[k + 1].kind == .colon) continue;

        if (!summary.has_f16 and !reported_f16 and isF16TypeIdent(t.text)) {
            reported_f16 = true;
            try addDiagFn(
                gpa,
                rep,
                .missing_enable_f16,
                .err,
                t.loc(),
                "type '{s}' requires top-level `enable f16;` directive",
                .{t.text},
            );
        }
        if (!summary.has_subgroups and !reported_sg and isSubgroupBuiltin(t.text) and k + 1 < toks.len and toks[k + 1].kind == .l_paren) {
            reported_sg = true;
            try addDiagFn(
                gpa,
                rep,
                .missing_enable_subgroups,
                .err,
                t.loc(),
                "builtin '{s}' requires top-level `enable subgroups;` directive",
                .{t.text},
            );
        }
    }
    return summary;
}
