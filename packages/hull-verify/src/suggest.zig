//! Pure Layer 1 Levenshtein / Damerau-Levenshtein "did you mean" suggestion engine
//! and unambiguous byte-span auto-fix builder for `hull-verify`.
//! Imports ONLY `std`, `slab_syntax`, and `layout.zig` (zero I/O, zero `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");

const ast = syntax.ast;
const DiagSink = layout.DiagSink;

pub const Match = struct {
    name: []const u8,
    distance: usize,
    unambiguous: bool,
};

/// Case-insensitive Damerau-Levenshtein distance (adjacent transpositions cost 1).
/// Uses fixed stack storage for strings up to 64 bytes; falls back cleanly beyond 64.
pub fn distance(a: []const u8, b: []const u8) usize {
    if (a.len > 64 or b.len > 64) return 99;
    if (a.len == 0) return b.len;
    if (b.len == 0) return a.len;

    var prev2: [65]u8 = undefined;
    var prev1: [65]u8 = undefined;
    var curr: [65]u8 = undefined;
    for (0..b.len + 1) |j| prev1[j] = @intCast(j);

    for (0..a.len) |i| {
        curr[0] = @intCast(i + 1);
        const ca = std.ascii.toLower(a[i]);
        for (0..b.len) |j| {
            const cb = std.ascii.toLower(b[j]);
            const sub_cost: u8 = if (ca == cb) 0 else 1;
            var best: u8 = @min(@min(prev1[j + 1] + 1, curr[j] + 1), prev1[j] + sub_cost);
            if (i > 0 and j > 0 and ca == std.ascii.toLower(b[j - 1]) and std.ascii.toLower(a[i - 1]) == cb) {
                best = @min(best, prev2[j - 1] + 1);
            }
            curr[j + 1] = best;
        }
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1[b.len];
}

pub fn maxDistanceFor(len: usize) usize {
    if (len <= 2) return 1;
    if (len <= 5) return 2;
    return @min(@as(usize, 3), (len + 1) / 2);
}

/// Finds the closest distinct candidate within the adaptive edit-distance ceiling.
/// `unambiguous` is true only when a single unique candidate achieves the best distance.
pub fn findClosest(needle: []const u8, candidates: []const []const u8) ?Match {
    if (needle.len == 0 or candidates.len == 0) return null;
    const cap = maxDistanceFor(needle.len);

    var best_name: ?[]const u8 = null;
    var best_dist: usize = cap + 1;
    var best_exact_case: usize = 999;
    var ties: usize = 0;

    for (candidates) |cand| {
        if (cand.len == 0 or std.mem.eql(u8, needle, cand)) continue;
        const d = distance(needle, cand);
        if (d > cap) continue;
        const exact_diff = caseMismatchCount(needle, cand);
        if (d < best_dist) {
            best_dist = d;
            best_name = cand;
            best_exact_case = exact_diff;
            ties = 1;
        } else if (d == best_dist) {
            if (best_name != null and std.mem.eql(u8, best_name.?, cand)) continue;
            if (exact_diff < best_exact_case) {
                best_name = cand;
                best_exact_case = exact_diff;
                ties = 1;
            } else if (exact_diff == best_exact_case) {
                ties += 1;
            }
        }
    }

    const name = best_name orelse return null;
    return .{
        .name = name,
        .distance = best_dist,
        .unambiguous = ties == 1,
    };
}

/// Builds a lifetime-safe auto-fix when a match is unambiguous and the byte span is valid.
pub fn makeFix(gpa: std.mem.Allocator, sink: DiagSink, bs: u32, be: u32, m_opt: ?Match) !?ast.Fix {
    const m = m_opt orelse return null;
    if (!m.unambiguous or bs >= be) return null;
    const repl = try sink.allocPrint(gpa, "{s}", .{m.name});
    return .{ .start_byte = bs, .end_byte = be, .replacement = repl };
}

/// Prepends `Did you mean \`<prefix><name>\`? ` to `fallback_tip` when a match exists.
pub fn tipWithSuggestion(gpa: std.mem.Allocator, sink: DiagSink, prefix: []const u8, fallback_tip: []const u8, m_opt: ?Match) ![]const u8 {
    const m = m_opt orelse return fallback_tip;
    return sink.allocPrint(gpa, "Did you mean `{s}{s}`? {s}", .{ prefix, m.name, fallback_tip });
}

fn caseMismatchCount(a: []const u8, b: []const u8) usize {
    const n = @min(a.len, b.len);
    var diff: usize = if (a.len > b.len) a.len - b.len else b.len - a.len;
    for (0..n) |i| {
        if (a[i] != b[i]) diff += 1;
    }
    return diff;
}

test "suggest: Damerau-Levenshtein finds transpositions, case-only fixes, and detects ties" {
    try std.testing.expectEqual(@as(usize, 1), distance("primry", "primary"));
    try std.testing.expectEqual(@as(usize, 1), distance("cuont", "count"));
    try std.testing.expectEqual(@as(usize, 0), distance("Primary", "primary"));

    const cands = [_][]const u8{ "primary", "surface", "border", "accent" };
    const m = findClosest("primry", &cands).?;
    try std.testing.expectEqualStrings("primary", m.name);
    try std.testing.expect(m.unambiguous);

    const tied = [_][]const u8{ "item_a", "item_b" };
    const tm = findClosest("item_c", &tied).?;
    try std.testing.expect(!tm.unambiguous);

    try std.testing.expect(findClosest("zzzzzzzz", &cands) == null);
}
