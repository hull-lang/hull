//! Agent-first syntax hints & machine-applicable auto-fixes for `hull-syntax`.
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig` (zero I/O, zero `slab_sys`).
//! Catches common JS/TS/Rust/CSS slips (`const`, `import`, `export`, `function`, `===`,
//! `&&`, `||`, `!`, `=>` arrow fn, hyphenated CSS props) and top-level keyword typos.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const ParseResult = ast.ParseResult;
const DeclKind = ast.DeclKind;
const Fix = ast.Fix;

pub const TopLevelHint = struct {
    message: []const u8,
    tip: []const u8,
    fix: ?Fix = null,
    skip_extra_tok: bool = false,
    skip_decl_body: bool = false,
};

const KeywordFix = struct { word: []const u8, tip: []const u8 };

const TOP_LEVEL_KEYWORDS = [_]KeywordFix{
    .{ .word = "use", .tip = "Did you mean `use`? Write `use \"./path\"` to import a module." },
    .{ .word = "pub", .tip = "Did you mean `pub`? Follow `pub` with a declaration keyword." },
    .{ .word = "budget", .tip = "Did you mean `budget`? Write `budget { cold_bytes: 4KB, hull_bytes: 64B }`." },
    .{ .word = "theme", .tip = "Did you mean `theme`? Write `theme Name { bg: #ffffff, fg: #09090b }`." },
    .{ .word = "style", .tip = "Did you mean `style`? Write `style Name { gap: 8px }`." },
    .{ .word = "enum", .tip = "Did you mean `enum`? Write `enum Name { A, B }`." },
    .{ .word = "machine", .tip = "Did you mean `machine`? Write `machine Name { initial: S, state S { ... } }`." },
    .{ .word = "hitch", .tip = "Did you mean `hitch`? Write `hitch Host { op name(...) -> unit }`." },
    .{ .word = "spec", .tip = "Did you mean `spec`? Write `spec Name { capability ... }`." },
    .{ .word = "hull", .tip = "Did you mean `hull`? Write `hull Name[Cap] { field: Type }`." },
    .{ .word = "route", .tip = "Did you mean `route`? Write `route \"/path\" { view: Name }`." },
    .{ .word = "wire", .tip = "Did you mean `wire`? Write `wire Api { get list \"/api\" -> Table }`." },
    .{ .word = "query", .tip = "Did you mean `query`? Write `query Name from Api.list -> Table { key_by: id }`." },
    .{ .word = "stream", .tip = "Did you mean `stream`? Write `stream Name from Api.ws -> Table { decode: Ev }`." },
    .{ .word = "action", .tip = "Did you mean `action`? Write `action name(...) effects pure { ... }`." },
    .{ .word = "view", .tip = "Did you mean `view`? Write `view Name(...) { @dom Stack(...) { ... } }`." },
    .{ .word = "test", .tip = "Did you mean `test`? Write `test \"name\" { assert ... }`." },
    .{ .word = "fuzz", .tip = "Did you mean `fuzz`? Write `fuzz \"name\" { ... }`." },
    .{ .word = "bench", .tip = "Did you mean `bench`? Write `bench \"name\" { ... }`." },
};

const POLICY_FIXES = [_]KeywordFix{
    .{ .word = "reject", .tip = "Did you mean `reject`? Valid overflow policies: `reject`, `ring`, `lru`, or `drop_newest`." },
    .{ .word = "ring", .tip = "Did you mean `ring`? Valid overflow policies: `reject`, `ring`, `lru`, or `drop_newest`." },
    .{ .word = "lru", .tip = "Did you mean `lru`? Valid overflow policies: `reject`, `ring`, `lru`, or `drop_newest`." },
    .{ .word = "drop_newest", .tip = "Did you mean `drop_newest`? Valid overflow policies: `reject`, `ring`, `lru`, or `drop_newest`." },
};

const CssPropHint = struct { css: []const u8, hull: []const u8, msg: []const u8, tip: []const u8 };

fn cssEntry(comptime css: []const u8, comptime hull: []const u8) CssPropHint {
    return .{
        .css = css,
        .hull = hull,
        .msg = "CSS property `" ++ css ++ ":` is not used in Hull styles",
        .tip = "Hull uses `" ++ hull ++ ":` not `" ++ css ++ ":` inside `style` blocks.",
    };
}

const CSS_PROP_HINTS = [_]CssPropHint{
    cssEntry("background-color", "bg"),          cssEntry("border-radius", "radius"),
    cssEntry("box-shadow", "shadow"),            cssEntry("font-size", "text_size"),
    cssEntry("font-weight", "font_weight"),      cssEntry("line-height", "leading"),
    cssEntry("flex-direction", "dir"),           cssEntry("align-items", "align"),
    cssEntry("justify-content", "justify"),      cssEntry("flex-wrap", "wrap"),
    cssEntry("flex-shrink", "shrink"),           cssEntry("flex-grow", "grow"),
    cssEntry("min-width", "min_w"),              cssEntry("max-width", "max_w"),
    cssEntry("min-height", "min_h"),             cssEntry("max-height", "max_h"),
    cssEntry("z-index", "z"),                    cssEntry("text-align", "text_align"),
    cssEntry("white-space", "white_space"),      cssEntry("letter-spacing", "letter_spacing"),
    cssEntry("border-color", "border_color"),    cssEntry("border-top", "border_top"),
    cssEntry("border-bottom", "border_bottom"),  cssEntry("border-left", "border_left"),
    cssEntry("border-right", "border_right"),    cssEntry("pointer-events", "pointer_events"),
    cssEntry("user-select", "user_select"),      cssEntry("overflow-x", "overflow_x"),
    cssEntry("overflow-y", "overflow_y"),        cssEntry("text-overflow", "text_overflow"),
    cssEntry("object-fit", "object_fit"),        cssEntry("box-sizing", "box_sizing"),
    cssEntry("backdrop-filter", "backdrop_blur"), cssEntry("grid-template-columns", "grid_cols"),
    cssEntry("grid-template-rows", "grid_rows"), cssEntry("padding-inline", "pad_x"),
    cssEntry("padding-block", "pad_y"),          cssEntry("font-variant-numeric", "tabular_nums"),
    cssEntry("aspect-ratio", "aspect"),          cssEntry("overscroll-behavior", "overscroll"),
};

pub fn flagInvalidTokens(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tags: []const Tag, starts: []const u32) !void {
    for (tags, 0..) |tag, idx| {
        if (tag != .invalid) continue;
        const bs = starts[idx];
        const be: u32 = @intCast(lexer.tokenEnd(source, tag, bs));
        const ch: u8 = if (bs < source.len) source[bs] else 0;
        if (ch == ';') {
            try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_SEMICOLON", "semicolons are not used in Hull", "", "Remove ';' — Hull terminates statements and fields on newlines.", .{ .start_byte = bs, .end_byte = be, .replacement = "" });
            continue;
        }
        const info: struct { msg: []const u8, tip: []const u8, fix: ?Fix = null } = switch (ch) {
            '!' => .{ .msg = "boolean negation `!` is not used in Hull", .tip = "Hull uses 'not' not '!' for boolean negation (e.g. `not flag`).", .fix = .{ .start_byte = bs, .end_byte = be, .replacement = "not " } },
            '\'' => .{ .msg = "single-quoted literals are not supported in Hull", .tip = "Hull uses double quotes `\"...\"` for strings, not single quotes `'...'`." },
            '`' => .{ .msg = "backtick template literals are not used in Hull", .tip = "Hull uses double-quoted strings `\"...\"` with `{expr}` interpolation, not backticks." },
            '$' => .{ .msg = "`$` sigils are not used in Hull", .tip = "Remove `$` — use plain identifiers or `\"{expr}\"` inside double-quoted strings." },
            '"' => .{ .msg = "unterminated string literal", .tip = "Close the string with a matching double quote `\"` on the same line." },
            '#' => .{ .msg = "invalid hex color literal", .tip = "Use 3, 6, or 8 hex digits after `#` (e.g. `#fff`, `#09090b`, or `#38bdf8ff`)." },
            '@' => .{ .msg = "empty `@` annotation", .tip = "Follow `@` with an annotation name such as `@dom`, `@canvas`, `@compute`, `@window`, `@budget`, or `@terminal`." },
            else => .{ .msg = "unrecognized or unterminated token", .tip = "Check string quotes, hex colors (#rrggbb), or @annotation names (no `<...>` generics or `$` sigils)." },
        };
        try appendDiag(gpa, result, source, bs, be, "E_LEX_INVALID", info.msg, "", info.tip, info.fix);
    }
}

pub fn diagnoseTopLevel(source: []const u8, tokens: *const TokenList, idx: usize, bs: u32, be: u32) TopLevelHint {
    const tags = tokens.items(.tag);
    const tok = tags[idx];
    if (tok == .r_brace or tok == .r_bracket or tok == .r_paren) {
        return .{ .message = "stray closing delimiter at top level", .tip = "Remove the extra closing delimiter or add its matching opening `{`, `[`, or `(` earlier." };
    }
    const word = lexer.sliceOf(source, tokens, idx);
    if (eql(word, "import")) {
        var nxt = idx + 1;
        while (nxt < tags.len and tags[nxt] == .comment) : (nxt += 1) {}
        const has_str = nxt < tags.len and tags[nxt] == .string;
        return .{
            .message = "Hull uses `use`, not `import`",
            .tip = "Hull uses 'use \"path\"' not 'import' (e.g. `use \"./styles\"`).",
            .fix = if (has_str) .{ .start_byte = bs, .end_byte = be, .replacement = "use" } else null,
            .skip_extra_tok = has_str,
        };
    }
    if (eql(word, "export")) return .{ .message = "Hull uses `pub`, not `export`", .tip = "Hull uses 'pub' not 'export' (e.g. `pub view Card() { ... }`).", .fix = .{ .start_byte = bs, .end_byte = be, .replacement = "pub" } };
    if (eql(word, "const")) return .{ .message = "`const` is not a Hull keyword", .tip = "Hull uses 'let' not 'const' inside actions/views, and `hull Name { ... }` for top-level state." };
    if (eql(word, "var") or tok == .kw_let) return .{ .message = "top-level variable declarations are not used in Hull", .tip = "Store top-level state in `hull Name { ... }`; use `let` inside `action` or `view` bodies." };
    if (eql(word, "function") or eql(word, "def") or eql(word, "func")) return .{ .message = "Hull uses `action`, `fn`, or `view`, not `function`/`def`/`func`", .tip = "Hull uses `action name(...) effects pure { ... }`, `fn name(...) -> T { ... }`, or `view Name(...) { ... }`, not `function`.", .skip_decl_body = true };
    if (eql(word, "class") or eql(word, "interface") or eql(word, "type")) return .{ .message = "Hull uses `hull` or `enum`, not `class`/`interface`/`type`", .tip = "Hull uses `hull Name { ... }` for state tables or `enum Name { ... }` for variants.", .skip_decl_body = true };
    if (eql(word, "struct") or eql(word, "table") or eql(word, "record")) return .{ .message = "Hull uses `hull`, not `struct`/`table`", .tip = "Hull uses `hull Name { ... }` for SoA state tables.", .fix = .{ .start_byte = bs, .end_byte = be, .replacement = "hull" }, .skip_decl_body = true };
    if (eql(word, "component")) return .{ .message = "Hull uses `view`, not `component`", .tip = "Hull uses 'view' not 'component' (e.g. `view Card(...) { ... }`).", .fix = .{ .start_byte = bs, .end_byte = be, .replacement = "view" }, .skip_decl_body = true };
    if (eql(word, "css")) return .{ .message = "Hull uses `style`, not `css`", .tip = "Hull uses 'style' not 'css' (e.g. `style CardStyle { gap: 8px }`).", .fix = .{ .start_byte = bs, .end_byte = be, .replacement = "style" }, .skip_decl_body = true };
    if (eql(word, "async")) return .{ .message = "Hull does not use `async` declarations", .tip = "Model async work declaratively via `effects Host.op @debounce(...) @latest` on `action`, or via `query`/`stream`." };
    if (tok == .ident and word.len > 0 and word[0] >= 'a' and word[0] <= 'z') {
        if (findClosestKeyword(word, &TOP_LEVEL_KEYWORDS)) |m| {
            return .{
                .message = "unknown top-level declaration keyword",
                .tip = m.entry.tip,
                .fix = if (m.unique) .{ .start_byte = bs, .end_byte = be, .replacement = m.entry.word } else null,
                .skip_decl_body = true,
            };
        }
    }
    return .{
        .message = "unexpected token at top level",
        .tip = "Expected `use`, `budget`, `theme`, `style`, `enum`, `machine`, `hitch`, `spec`, `hull`, `route`, `wire`, `query`, `stream`, `action`, `fn`, `view`, `test`, `fuzz`, or `bench`.",
    };
}

pub fn diagnoseOverflowPolicy(word: []const u8, bs: u32, be: u32) struct { tip: []const u8, fix: ?Fix } {
    if (findClosestKeyword(word, &POLICY_FIXES)) |m| {
        return .{ .tip = m.entry.tip, .fix = if (m.unique) .{ .start_byte = bs, .end_byte = be, .replacement = m.entry.word } else null };
    }
    return .{ .tip = "Use one of: `reject`, `ring`, `lru`, or `drop_newest`.", .fix = null };
}

pub fn scanBodySlips(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tokens: *const TokenList, decl_kind: DeclKind, start: usize, end: usize) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const is_code = decl_kind == .action or decl_kind == .view or decl_kind == .test_block or decl_kind == .fuzz_block or decl_kind == .bench_block;

    var brace_depth: usize, var pending_match = .{ @as(usize, 0), false };
    var match_depths: [16]usize = undefined;
    var match_sp: usize = 0;
    var pdepth: usize, var kdepth: usize = .{ 0, 0 };
    var open_paren_tok: usize, var open_bracket_tok: usize = .{ 0, 0 };

    var i = start;
    while (i < end) : (i += 1) {
        const tag = tags[i];
        if (tag == .comment) continue;
        if (tag == .kw_match) { pending_match = true; continue; }
        if (tag == .l_brace) {
            brace_depth += 1;
            if (pending_match) {
                if (match_sp < match_depths.len) { match_depths[match_sp] = brace_depth; match_sp += 1; }
                pending_match = false;
            }
            continue;
        }
        if (tag == .r_brace) {
            if (match_sp > 0 and match_depths[match_sp - 1] == brace_depth) match_sp -= 1;
            brace_depth -|= 1;
            continue;
        }
        if (tag == .l_paren) { if (pdepth == 0) open_paren_tok = i; pdepth += 1; continue; }
        if (tag == .r_paren) {
            if (pdepth == 0) try appendDiag(gpa, result, source, starts[i], starts[i] + 1, "E_SYNTAX_DELIM", "unmatched `)` in declaration body", ")", "Remove the extra `)` or balance opening `(`.", null)
            else pdepth -= 1;
            continue;
        }
        if (tag == .l_bracket) { if (kdepth == 0) open_bracket_tok = i; kdepth += 1; continue; }
        if (tag == .r_bracket) {
            if (kdepth == 0) try appendDiag(gpa, result, source, starts[i], starts[i] + 1, "E_SYNTAX_DELIM", "unmatched `]` in declaration body", "]", "Remove the extra `]` or balance opening `[`.", null)
            else kdepth -= 1;
            continue;
        }

        if ((tag == .eq_eq or tag == .bang_eq) and i + 1 < end and tags[i + 1] == .eq and starts[i] + 2 == starts[i + 1]) {
            const bs = starts[i];
            const be: u32 = @min(bs + 3, @as(u32, @intCast(source.len)));
            if (tag == .eq_eq) try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_STRICT_EQ", "strict equality `===` does not exist in Hull", "===", "Hull uses '==' not '===' (Hull is statically typed).", .{ .start_byte = bs, .end_byte = be, .replacement = "==" })
            else try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_STRICT_EQ", "strict inequality `!==` does not exist in Hull", "!==", "Hull uses '!=' not '!==' (Hull is statically typed).", .{ .start_byte = bs, .end_byte = be, .replacement = "!=" });
            i += 1;
            continue;
        }
        if ((tag == .amp and i + 1 < end and tags[i + 1] == .amp and starts[i] + 1 == starts[i + 1]) or
            (tag == .pipe and i + 1 < end and tags[i + 1] == .pipe and starts[i] + 1 == starts[i + 1]))
        {
            const bs = starts[i];
            const be: u32 = @min(bs + 2, @as(u32, @intCast(source.len)));
            if (tag == .amp) try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_BOOL_OP", "logical `&&` is not used in Hull", "&&", "Hull uses 'and' not '&&' for boolean conjunction.", .{ .start_byte = bs, .end_byte = be, .replacement = "and" })
            else try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_BOOL_OP", "logical `||` is not used in Hull", "||", "Hull uses 'or' not '||' for boolean disjunction.", .{ .start_byte = bs, .end_byte = be, .replacement = "or" });
            i += 1;
            continue;
        }
        if (is_code and tag == .fat_arrow and match_sp == 0) {
            const bs = starts[i];
            try appendDiag(gpa, result, source, bs, @min(bs + 2, @as(u32, @intCast(source.len))), "E_SYNTAX_ARROW_FN", "inline arrow function `=>` is not supported in Hull", "=>", "Hull uses named `action` handlers (e.g. `on_click: my_action`), not `=>` arrow functions; `=>` is only valid in `match` arms.", null);
            continue;
        }
        if (is_code and tag == .ident) {
            const prev_ok = if (prevNonComment(tags, i, start)) |p| (tags[p] != .dot and tags[p] != .colon) else true;
            if (prev_ok) {
                const word, const bs = .{ lexer.sliceOf(source, tokens, i), starts[i] };
                const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                const n1 = skipComments(tags, i + 1, end);
                if (eql(word, "const") or eql(word, "var")) {
                    const n2 = if (n1 < end and tags[n1] == .ident) skipComments(tags, n1 + 1, end) else end;
                    if (n2 < end and (tags[n2] == .eq or tags[n2] == .colon)) {
                        if (word[0] == 'c') try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_JS_KEYWORD", "`const` is not a Hull keyword", "const", "Hull uses 'let' not 'const' for local bindings.", .{ .start_byte = bs, .end_byte = be, .replacement = "let" })
                        else try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_JS_KEYWORD", "`var` is not a Hull keyword", "var", "Hull uses 'let' (or 'let mut') not 'var' for local bindings.", .{ .start_byte = bs, .end_byte = be, .replacement = "let mut" });
                        continue;
                    }
                } else if (eql(word, "function") or eql(word, "fn")) {
                    const n2 = if (n1 < end and tags[n1] == .ident) skipComments(tags, n1 + 1, end) else end;
                    if (n2 < end and tags[n2] == .l_paren) {
                        try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_JS_KEYWORD", "nested `function`/`fn` declarations are not supported in Hull", word, "Define top-level `action name(...) effects pure { ... }` instead of nested `function`/`fn`.", null);
                        continue;
                    }
                }
            }
        }
        if (decl_kind == .style and tag == .ident and pdepth == 0 and kdepth == 0) {
            const prev_ok = if (prevNonComment(tags, i, start)) |p| (tags[p] != .colon and tags[p] != .minus and tags[p] != .dot) else true;
            if (prev_ok and i + 2 < end and tags[i + 1] == .minus) {
                var last = i;
                while (last + 2 < end and tags[last + 1] == .minus and isWordLike(tags[last + 2]) and
                    lexer.tokenEnd(source, tags[last], starts[last]) == starts[last + 1] and starts[last + 1] + 1 == starts[last + 2])
                {
                    last += 2;
                }
                if (last > i) {
                    const col = skipComments(tags, last + 1, end);
                    if (col < end and tags[col] == .colon) {
                        const bs = starts[i];
                        const be: u32 = @intCast(lexer.tokenEnd(source, tags[last], starts[last]));
                        if (lookupCssProp(source[bs..be])) |h| {
                            try appendDiag(gpa, result, source, bs, be, "E_SYNTAX_CSS_PROP", h.msg, source[bs..be], h.tip, .{ .start_byte = bs, .end_byte = be, .replacement = h.hull });
                            i = col;
                            continue;
                        }
                    }
                }
            }
        }
    }
    if (pdepth > 0) try appendDiag(gpa, result, source, starts[open_paren_tok], @min(starts[open_paren_tok] + 1, @as(u32, @intCast(source.len))), "E_SYNTAX_DELIM", "unclosed `(` in declaration body", "(", "Add matching `)` to close the parenthesized expression or prop list.", null);
    if (kdepth > 0) try appendDiag(gpa, result, source, starts[open_bracket_tok], @min(starts[open_bracket_tok] + 1, @as(u32, @intCast(source.len))), "E_SYNTAX_DELIM", "unclosed `[` in declaration body", "[", "Add matching `]` to close the bracketed index or list.", null);
}

fn appendDiag(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, bs: u32, be: u32, code: []const u8, msg: []const u8, ce: []const u8, tip: []const u8, fix: ?Fix) !void {
    const lc = lexer.lineCol(source, bs);
    try result.diagnostics.append(gpa, .{ .code = code, .message = msg, .counterexample = ce, .tip = tip, .byte_start = bs, .byte_end = be, .line = lc.line, .col = lc.col, .fix = fix });
}

fn lookupCssProp(name: []const u8) ?CssPropHint {
    for (CSS_PROP_HINTS) |h| if (eql(h.css, name)) return h;
    return null;
}

fn findClosestKeyword(word: []const u8, table: []const KeywordFix) ?struct { entry: KeywordFix, unique: bool } {
    if (word.len < 2 or word.len > 32) return null;
    const max_dist: usize = if (word.len <= 3) 1 else 2;
    var best_idx: ?usize, var best_dist: usize, var ties: usize = .{ null, max_dist + 1, 0 };
    for (table, 0..) |entry, idx| {
        const d = damerauDist(word, entry.word);
        if (d > 0 and d < best_dist) { best_dist = d; best_idx = idx; ties = 1; } else if (d == best_dist and best_idx != null) { ties += 1; }
    }
    return if (best_idx) |bi| .{ .entry = table[bi], .unique = ties == 1 } else null;
}

pub fn damerauDist(a: []const u8, b: []const u8) usize {
    if (a.len > 32 or b.len > 32) return 99;
    var prev2: [33]u8 = undefined;
    var prev1: [33]u8 = undefined;
    var curr: [33]u8 = undefined;
    for (0..b.len + 1) |j| prev1[j] = @intCast(j);
    for (0..a.len) |i| {
        curr[0] = @intCast(i + 1);
        const ca = std.ascii.toLower(a[i]);
        for (0..b.len) |j| {
            const cb = std.ascii.toLower(b[j]);
            var v: u8 = @min(@min(prev1[j + 1] + 1, curr[j] + 1), prev1[j] + @as(u8, if (ca == cb) 0 else 1));
            if (i > 0 and j > 0 and ca == std.ascii.toLower(b[j - 1]) and std.ascii.toLower(a[i - 1]) == cb) v = @min(v, prev2[j - 1] + 1);
            curr[j + 1] = v;
        }
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1[b.len];
}

fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
fn skipComments(tags: []const Tag, start: usize, limit: usize) usize { var i = start; while (i < limit and tags[i] == .comment) : (i += 1) {} return i; }
fn prevNonComment(tags: []const Tag, from: usize, min_i: usize) ?usize { var i = from; while (i > min_i) { i -= 1; if (tags[i] != .comment) return i; } return null; }
fn isWordLike(t: Tag) bool { return t == .ident or (@intFromEnum(t) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(t) <= @intFromEnum(Tag.kw_none)); }
