//! WGSL comment-depth tracking and `enable <ext>;` collection/stripping helpers
//! for `wgsl_expand.zig` (`// @hull-structs` expansion).

const std = @import("std");

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Updates WGSL nested `/* ... */` block-comment depth across one line.
/// Outside block comments, `//` consumes the rest of the line so `// /*` does not open a block comment.
/// Inside block comments, `//` has no special meaning while `/*` nests and `*/` closes.
pub fn advanceBlockCommentDepth(line: []const u8, initial_depth: usize) usize {
    var depth = initial_depth;
    var i: usize = 0;
    while (i < line.len) {
        if (depth > 0) {
            if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '*') {
                depth += 1;
                i += 2;
            } else if (i + 1 < line.len and line[i] == '*' and line[i + 1] == '/') {
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        } else {
            if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '/') {
                break;
            }
            if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '*') {
                depth = 1;
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    return depth;
}

/// Skips a nested WGSL `/* ... */` block comment starting at `wgsl[start..]` (`/*`).
fn skipNestedBlockComment(wgsl: []const u8, start: usize) usize {
    var i = start + 2;
    var depth: usize = 1;
    while (i < wgsl.len and depth > 0) {
        if (i + 1 < wgsl.len and wgsl[i] == '/' and wgsl[i + 1] == '*') {
            depth += 1;
            i += 2;
        } else if (i + 1 < wgsl.len and wgsl[i] == '*' and wgsl[i + 1] == '/') {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    return i;
}

/// Collects extension names already enabled at module top-level (`enable f16;`,
/// `enable f16, subgroups;`, `enable /* half */ f16;`) outside comments and braces.
/// Returned slices borrow from `wgsl`.
pub fn collectExistingEnables(gpa: std.mem.Allocator, wgsl: []const u8, out: *std.StringHashMapUnmanaged(void)) !void {
    var i: usize = 0;
    var brace_depth: usize = 0;
    while (i < wgsl.len) {
        if (i + 1 < wgsl.len and wgsl[i] == '/' and wgsl[i + 1] == '/') {
            while (i < wgsl.len and wgsl[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < wgsl.len and wgsl[i] == '/' and wgsl[i + 1] == '*') {
            i = skipNestedBlockComment(wgsl, i);
            continue;
        }
        const c = wgsl[i];
        if (c == '{') {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if (c == '}') {
            brace_depth -|= 1;
            i += 1;
            continue;
        }
        if (brace_depth == 0 and (std.ascii.isAlphabetic(c) or c == '_')) {
            const start = i;
            while (i < wgsl.len and isIdentChar(wgsl[i])) : (i += 1) {}
            if (std.mem.eql(u8, wgsl[start..i], "enable")) {
                while (i < wgsl.len) {
                    while (i < wgsl.len and std.ascii.isWhitespace(wgsl[i])) : (i += 1) {}
                    if (i >= wgsl.len or wgsl[i] == ';') {
                        if (i < wgsl.len) i += 1;
                        break;
                    }
                    if (wgsl[i] == ',') {
                        i += 1;
                        continue;
                    }
                    if (i + 1 < wgsl.len and wgsl[i] == '/' and wgsl[i + 1] == '/') {
                        while (i < wgsl.len and wgsl[i] != '\n') : (i += 1) {}
                        continue;
                    }
                    if (i + 1 < wgsl.len and wgsl[i] == '/' and wgsl[i + 1] == '*') {
                        i = skipNestedBlockComment(wgsl, i);
                        continue;
                    }
                    if (std.ascii.isAlphabetic(wgsl[i]) or wgsl[i] == '_') {
                        const es = i;
                        while (i < wgsl.len and isIdentChar(wgsl[i])) : (i += 1) {}
                        try out.put(gpa, wgsl[es..i], {});
                        continue;
                    }
                    break;
                }
            }
            continue;
        }
        i += 1;
    }
}

/// If `raw_line` is a standalone `enable <ext>[, <ext>]*;` line, returns the `<ext>...` slice.
pub fn parseEnableLine(raw_line: []const u8) ?[]const u8 {
    var line = std.mem.trim(u8, raw_line, " \t\r");
    if (std.mem.indexOf(u8, line, "//")) |cm| line = std.mem.trimEnd(u8, line[0..cm], " \t");
    if (!std.mem.startsWith(u8, line, "enable")) return null;
    if (line.len <= "enable".len or !std.ascii.isWhitespace(line["enable".len])) return null;
    if (line[line.len - 1] != ';') return null;
    const body = std.mem.trim(u8, line["enable".len .. line.len - 1], " \t");
    if (body.len == 0) return null;
    return body;
}

/// Strips top-level `enable ...;` lines from `structs_text`, recording unseen extensions in `hoisted`.
/// Returns true if any new extension was added to `hoisted`.
pub fn stripEnablesFromStructs(
    gpa: std.mem.Allocator,
    structs_text: []const u8,
    existing: *const std.StringHashMapUnmanaged(void),
    hoisted: *std.ArrayList([]u8),
    stripped_out: *std.ArrayList(u8),
) !bool {
    var added_any = false;
    var skip_blank_after_enable = false;
    var first_out_line = true;
    var it = std.mem.splitScalar(u8, structs_text, '\n');
    while (it.next()) |raw_line| {
        if (parseEnableLine(raw_line)) |exts| {
            var ext_it = std.mem.splitScalar(u8, exts, ',');
            while (ext_it.next()) |part| {
                const ext = std.mem.trim(u8, part, " \t\r");
                if (ext.len == 0) continue;
                if (existing.contains(ext)) continue;
                const already = for (hoisted.items) |h| {
                    if (std.mem.eql(u8, h, ext)) break true;
                } else false;
                if (!already) {
                    try hoisted.ensureUnusedCapacity(gpa, 1);
                    hoisted.appendAssumeCapacity(try gpa.dupe(u8, ext));
                    added_any = true;
                }
            }
            skip_blank_after_enable = true;
            continue;
        }
        if (skip_blank_after_enable and std.mem.trim(u8, raw_line, " \t\r").len == 0) {
            skip_blank_after_enable = false;
            continue;
        }
        skip_blank_after_enable = false;
        if (!first_out_line) try stripped_out.append(gpa, '\n');
        try stripped_out.appendSlice(gpa, raw_line);
        first_out_line = false;
    }
    return added_any;
}
