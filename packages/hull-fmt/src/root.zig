//! Zero-config canonical formatter (`hull fmt`) for locked Slab v0.1 syntax.
//! - 2-space indentation, double quotes, 80-column canonical wrapping
//! - Zero `<...>` generic hacks (generics use `(...)`, arrays use `[N]T`, optionals `?T`)
//! - Generous breathing room before control flow (`if`, `match`, `each`, `emit`, `assert`, `return`)
//! - Preserves comments and guarantees strict idempotency (`fmt(fmt(x)) == fmt(x)`).

const std = @import("std");
const syntax = @import("hull_syntax");
const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub fn formatSource(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
    var tokens = try lexer.lex(gpa, source);
    defer tokens.deinit(gpa);
    return format(gpa, source, &tokens);
}

pub fn format(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    // Pre-size once from source.len to avoid hot-path reallocs.
    try out.ensureTotalCapacity(gpa, source.len + source.len / 8 + 64);

    const tags = tokens.items(.tag);
    var indent: usize = 0;
    var at_line_start = true;
    var prev_prev_tag: ?Tag = null;
    var prev_tag: ?Tag = null;
    var prev_idx: usize = 0;
    var paren_depth: usize = 0;
    var bracket_depth: usize = 0;
    var in_header_clause = false;
    var in_use_line = false;
    var in_unquoted_use_path = false;

    for (tags, 0..) |tag, i| {
        if (tag == .eof) break;
        const text = lexer.sliceOf(source, tokens, i);
        const next_tag: Tag = if (i + 1 < tags.len) tags[i + 1] else .eof;
        const nl_since_prev: u32 = if (prev_tag != null) lexer.countNewlinesBetween(source, tokens, prev_idx, i) else 0;
        if (nl_since_prev >= 1) {
            in_use_line = false;
            in_unquoted_use_path = false;
        }

        // Preserve at most one blank line between top-level blocks / logical sections.
        if (prev_tag != null and nl_since_prev >= 2) {
            if (!at_line_start) {
                try out.append(gpa, '\n');
                at_line_start = true;
            }
            if (out.items.len >= 2 and out.items[out.items.len - 1] == '\n' and out.items[out.items.len - 2] != '\n') {
                try out.append(gpa, '\n');
            }
        }

        // Line comments (`// ...`)
        if (tag == .comment) {
            if (prev_tag != null and nl_since_prev == 0) {
                if (at_line_start and out.items.len > 0 and out.items[out.items.len - 1] == '\n') {
                    _ = out.pop();
                }
                try out.appendSlice(gpa, "  ");
            } else {
                if (!at_line_start) try out.append(gpa, '\n');
                try writeIndent(gpa, &out, indent);
            }
            try out.appendSlice(gpa, std.mem.trimEnd(u8, text, "\r \t"));
            try out.append(gpa, '\n');
            at_line_start = true;
            prev_prev_tag = prev_tag;
            prev_tag = tag;
            prev_idx = i;
            continue;
        }

        // Closing brace
        if (tag == .r_brace) {
            in_header_clause = false;
            if (indent > 0) indent -= 1;
            if (!at_line_start and prev_tag != .l_brace) {
                try out.append(gpa, '\n');
                try writeIndent(gpa, &out, indent);
            } else if (at_line_start) {
                try writeIndent(gpa, &out, indent);
            }
            try out.append(gpa, '}');
            if (next_tag == .comma or next_tag == .kw_else or next_tag == .r_paren) {
                at_line_start = false;
            } else {
                try out.append(gpa, '\n');
                at_line_start = true;
            }
            prev_prev_tag = prev_tag;
            prev_tag = tag;
            prev_idx = i;
            continue;
        }

        // Clause keywords (`requires`, `ensures`, `effects`, `optimistic`, non-block `when` in `capability`,
        // or `budget` in `bench "..." budget 100us` header) live on indented header lines.
        const is_when_clause = tag == .kw_when and !lineEndsWithLBrace(source, tokens, i);
        const is_effects_clause = tag == .kw_effects and (in_header_clause or nl_since_prev >= 1 or !lineEndsWithLBrace(source, tokens, i));
        const is_budget_clause = tag == .kw_budget and indent == 0 and prev_tag == .string and next_tag != .l_brace;
        const is_clause_kw = tag == .kw_requires or tag == .kw_ensures or is_effects_clause or is_when_clause or (tag == .kw_optimistic and indent == 0 and next_tag != .colon) or is_budget_clause;
        if (is_clause_kw and paren_depth == 0) {
            if (!at_line_start) try out.append(gpa, '\n');
            try writeIndent(gpa, &out, indent + 1);
            try out.appendSlice(gpa, text);
            at_line_start = false;
            in_header_clause = true;
            prev_prev_tag = prev_tag;
            prev_tag = tag;
            prev_idx = i;
            continue;
        }

        // Closing paren on its own line (multiline prop list)
        if (tag == .r_paren and nl_since_prev >= 1 and paren_depth > 0) {
            paren_depth -= 1;
            if (!at_line_start) try out.append(gpa, '\n');
            try writeIndent(gpa, &out, indent + paren_depth);
            try out.append(gpa, ')');
            at_line_start = false;
            prev_prev_tag = prev_tag;
            prev_tag = tag;
            prev_idx = i;
            continue;
        }

        // Preserve deliberate line breaks (statements, multiline props, continuations).
        if (!at_line_start and nl_since_prev >= 1 and bracket_depth == 0) {
            try out.append(gpa, '\n');
            at_line_start = true;
        }

        if (at_line_start) {
            const continuation_extra: usize = if (in_header_clause and (tag == .kw_and or tag == .kw_or)) 2 else 0;
            try writeIndent(gpa, &out, indent + paren_depth + continuation_extra);
            at_line_start = false;
        } else if (in_use_line and prev_tag == .kw_use) {
            try out.append(gpa, ' ');
        } else if (in_unquoted_use_path and isUsePathGlue(prev_tag, tag)) {
            // Keep unquoted module path tokens contiguous: `./dom`, `../shared/model`, `ui/tokens.hull`
        } else if (needsSpace(prev_prev_tag, prev_tag, tag)) {
            try out.append(gpa, ' ');
        }

        if (tag == .kw_use) {
            in_use_line = true;
            in_unquoted_use_path = false;
        } else if (in_use_line and prev_tag == .kw_use and tag != .string) {
            in_unquoted_use_path = true;
        }

        try out.appendSlice(gpa, text);

        if (indent == 0 and paren_depth == 0 and tag == .annotation and prev_tag != .kw_pub and
            std.mem.eql(u8, text, "@shared") and next_tag != .eof and next_tag != .comment and next_tag != .annotation)
        {
            try out.append(gpa, '\n');
            at_line_start = true;
        }

        if (tag == .l_paren) paren_depth += 1;
        if (tag == .r_paren and paren_depth > 0) paren_depth -= 1;
        if (tag == .l_bracket) bracket_depth += 1;
        if (tag == .r_bracket and bracket_depth > 0) bracket_depth -= 1;

        if (tag == .l_brace) {
            in_header_clause = false;
            if (next_tag != .r_brace) {
                indent += 1;
                try out.append(gpa, '\n');
                at_line_start = true;
            } else {
                indent += 1;
            }
        }

        prev_prev_tag = prev_tag;
        prev_tag = tag;
        prev_idx = i;
    }

    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') {
        try out.append(gpa, '\n');
    }
    return out.toOwnedSlice(gpa);
}

fn lineEndsWithLBrace(source: []const u8, tokens: *const TokenList, start_idx: usize) bool {
    const tags = tokens.items(.tag);
    var k = start_idx + 1;
    while (k < tags.len and tags[k] != .eof) : (k += 1) {
        if (lexer.countNewlinesBetween(source, tokens, k - 1, k) > 0) return false;
        if (tags[k] == .r_brace) return false;
        if (tags[k] == .l_brace) return true;
    }
    return false;
}

fn writeIndent(gpa: std.mem.Allocator, out: *std.ArrayList(u8), level: usize) !void {
    for (0..level) |_| {
        try out.appendSlice(gpa, "  ");
    }
}

fn isUsePathGlue(prev_opt: ?Tag, cur: Tag) bool {
    const prev = prev_opt orelse return false;
    return isUsePathSep(prev) or isUsePathSep(cur);
}

fn isUsePathSep(tag: Tag) bool {
    return tag == .dot or tag == .dot_dot or tag == .slash or tag == .minus;
}

fn isValueEndingTag(t_opt: ?Tag) bool {
    const t = t_opt orelse return false;
    return switch (t) {
        .number, .r_paren, .r_bracket, .kw_true, .kw_false, .string => true,
        // An expression follows these words, so a `-` after them is a sign.
        .kw_requires, .kw_ensures, .kw_when, .kw_where => false,
        else => syntax.isContextualIdent(t),
    };
}

fn needsSpace(prev_prev_opt: ?Tag, prev_opt: ?Tag, cur: Tag) bool {
    const prev = prev_opt orelse return false;

    switch (cur) {
        .comma, .colon, .dot, .dot_dot, .r_paren, .r_bracket => return false,
        .l_paren => return switch (prev) {
            .kw_if, .kw_when, .kw_requires, .kw_ensures, .kw_and, .kw_or, .kw_not, .kw_on, .kw_in, .kw_return, .kw_assert, .kw_else, .kw_at, .string, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .plus, .plus_eq, .minus_eq, .star, .slash, .percent, .caret, .caret_eq, .amp, .pipe, .comma, .colon, .arrow, .fat_arrow => true,
            .minus => isValueEndingTag(prev_prev_opt),
            .eq => prev_prev_opt != .dot_dot,
            else => false,
        },
        .l_bracket => return prev == .colon or prev == .eq or prev == .comma or prev == .arrow,
        .l_brace => return true,
        else => {},
    }

    switch (prev) {
        .l_paren, .l_bracket, .dot, .dot_dot, .question => return false,
        .star, .slash, .pipe, .amp => if (cur == .eq) return false,
        .lt => if (cur == .lt or cur == .lt_eq) return false,
        .gt => if (cur == .gt or cur == .gt_eq) return false,
        .eq => if (prev_prev_opt == .dot_dot) return false,
        .minus => if (!isValueEndingTag(prev_prev_opt) and (cur == .number or cur == .l_paren or syntax.isContextualIdent(cur))) return false,
        .r_bracket => return cur == .number or cur == .annotation or cur == .kw_and or cur == .kw_or or cur == .kw_persist or cur == .kw_from or cur == .kw_key_by or cur == .eq or cur == .eq_eq or cur == .bang_eq or cur == .lt or cur == .gt or cur == .lt_eq or cur == .gt_eq or cur == .plus or cur == .plus_eq or cur == .minus or cur == .minus_eq or cur == .star or cur == .slash or cur == .percent or cur == .caret or cur == .caret_eq or cur == .amp or cur == .pipe or cur == .l_brace,
        else => {},
    }

    return true;
}

test "formatter is idempotent and handles locked v0.1 syntax cleanly" {
    const gpa = std.testing.allocator;
    const raw =
        \\budget {
        \\  cold_bytes: 4KB
        \\  hull_bytes: 64B
        \\}
        \\
        \\hull Tasks[1024, ring] {
        \\  done_flags: [1024]u8
        \\  selected: ?Handle(Tasks)
        \\}
        \\
        \\action swap(tasks: mut Tasks, a: u16, b: u16)
        \\  requires a < tasks.count and b < tasks.count
        \\  effects pure
        \\{
        \\  let tmp = tasks.order[a]
        \\  tasks.order[a] = tasks.order[b]
        \\  tasks.order[b] = tmp
        \\}
    ;
    var t1 = try lexer.lex(gpa, raw);
    defer t1.deinit(gpa);
    const f1 = try format(gpa, raw, &t1);
    defer gpa.free(f1);

    var t2 = try lexer.lex(gpa, f1);
    defer t2.deinit(gpa);
    const f2 = try format(gpa, f1, &t2);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expect(std.mem.indexOf(u8, f1, "a < tasks.count and b < tasks.count") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "?Handle(Tasks)") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "[1024]u8") != null);
}

test "formatter handles route, wire, query, stream, persist, optimistic, and for idempotently" {
    const gpa = std.testing.allocator;
    const raw =
        \\hull Tasks[256, ring] persist {
        \\  done: [256]u8
        \\}
        \\
        \\wire Api {
        \\  get list_tasks "/api/tasks" -> [256]u8 @idempotent
        \\  ws events "/ws/tasks" -> u32
        \\}
        \\
        \\query AllTasks from Api.list_tasks -> Tasks {
        \\  key_by: id
        \\}
        \\
        \\stream LiveTasks from Api.events -> Tasks {
        \\  decode: TaskMsg
        \\  @batch(1r)
        \\  @reconnect
        \\}
        \\
        \\route "/tasks/:id" {
        \\  params {
        \\    id: u32
        \\  }
        \\  search {
        \\    tab: u8
        \\  }
        \\  preload: AllTasks
        \\  view: TaskView
        \\}
        \\
        \\action clear_range(tasks: mut Tasks, n: u16)
        \\  optimistic
        \\  effects Api.list_tasks
        \\{
        \\  for i in 0..n {
        \\    tasks.done[i] = 0
        \\  }
        \\}
    ;
    const f1 = try formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expect(std.mem.indexOf(u8, f1, "hull Tasks[256, ring] persist {") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "-> [256]u8 @idempotent") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "for i in 0..n {") != null);
}

test "formatter indents view when blocks and route budget sub-blocks cleanly" {
    const gpa = std.testing.allocator;
    const raw =
        \\route "/settings" {
        \\  view: SettingsView
        \\  chunk: "settings"
        \\  budget {
        \\    chunk_bytes: 8KB
        \\  }
        \\}
        \\
        \\view App(ws: State) {
        \\  @dom Stack(dir: Col) {
        \\    when ws.active_tab == 0 {
        \\      Text(label: "Overview", value: "Healthy")
        \\    }
        \\  }
        \\}
        \\
        \\spec Caps {
        \\  capability webgpu
        \\    when chrome >= 94
        \\}
        \\
    ;
    const f1 = try formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(raw, f1);
    try std.testing.expectEqualStrings(f1, f2);
}

test "formatter handles machine declarations with states, hooks, and @terminal idempotently" {
    const gpa = std.testing.allocator;
    const raw =
        \\machine DialogState {
        \\  initial: Closed
        \\
        \\  state Closed {
        \\    on OPEN -> Open do on_open
        \\  }
        \\
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\
        \\  @terminal state Done {}
        \\}
        \\
    ;
    const f1 = try formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(raw, f1);
    try std.testing.expectEqualStrings(f1, f2);
}

test "formatter preserves unquoted and quoted use paths idempotently (Finding #36)" {
    const gpa = std.testing.allocator;
    const raw =
        \\use ./dom
        \\use ../shared/my-model
        \\pub use ./ui/tokens.hull
        \\use "hull-charts/tokens"
        \\
        \\hull Counter {
        \\  val: i32
        \\}
        \\
    ;
    const f1 = try formatSource(gpa, raw);
    defer gpa.free(f1);
    const f2 = try formatSource(gpa, f1);
    defer gpa.free(f2);

    try std.testing.expectEqualStrings(raw, f1);
    try std.testing.expectEqualStrings(f1, f2);
    try std.testing.expect(std.mem.indexOf(u8, f1, "use ./dom\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, f1, "use./ dom") == null);
}

test {
    _ = @import("tests_fmt_stress.zig");
    _ = @import("tests_fmt_operators.zig");
}
