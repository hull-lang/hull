//! Perfect-length-bucketed keyword lookup for the 5-byte SoA lexer.
//! Pure zero-I/O helper imported by `lexer.zig`.

const std = @import("std");
const Tag = @import("lexer.zig").Tag;

/// Returns true for an identifier, or for a keyword that `.hull` also accepts as a parameter or local
/// name (`on`, `params`, `at`, ...).
pub fn isContextualIdent(tag: Tag) bool {
    return switch (tag) {
        .kw_pub, .kw_use, .kw_let, .kw_if, .kw_else, .kw_match, .kw_each, .kw_for, .kw_in, .kw_dispatch, .kw_assert, .kw_emit, .kw_return, .kw_mut, .kw_and, .kw_or, .kw_not, .kw_true, .kw_false, .kw_none => false,
        else => tag == .ident or (@intFromEnum(tag) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(tag) <= @intFromEnum(Tag.kw_none)),
    };
}

pub fn keywordTag(word: []const u8) Tag {
    return switch (word.len) {
        2 => if (std.mem.eql(u8, word, "if")) .kw_if
        else if (std.mem.eql(u8, word, "in")) .kw_in
        else if (std.mem.eql(u8, word, "op")) .kw_op
        else if (std.mem.eql(u8, word, "or")) .kw_or
        else if (std.mem.eql(u8, word, "on")) .kw_on
        else if (std.mem.eql(u8, word, "at")) .kw_at
        else .ident,

        3 => if (std.mem.eql(u8, word, "pub")) .kw_pub
        else if (std.mem.eql(u8, word, "use")) .kw_use
        else if (std.mem.eql(u8, word, "let")) .kw_let
        else if (std.mem.eql(u8, word, "mut")) .kw_mut
        else if (std.mem.eql(u8, word, "and")) .kw_and
        else if (std.mem.eql(u8, word, "not")) .kw_not
        else if (std.mem.eql(u8, word, "asc")) .kw_asc
        else if (std.mem.eql(u8, word, "for")) .kw_for
        else .ident,

        4 => if (std.mem.eql(u8, word, "hull")) .kw_hull
        else if (std.mem.eql(u8, word, "enum")) .kw_enum
        else if (std.mem.eql(u8, word, "spec")) .kw_spec
        else if (std.mem.eql(u8, word, "view")) .kw_view
        else if (std.mem.eql(u8, word, "test")) .kw_test
        else if (std.mem.eql(u8, word, "fuzz")) .kw_fuzz
        else if (std.mem.eql(u8, word, "when")) .kw_when
        else if (std.mem.eql(u8, word, "uses")) .kw_uses
        else if (std.mem.eql(u8, word, "dark")) .kw_dark
        else if (std.mem.eql(u8, word, "open")) .kw_open
        else if (std.mem.eql(u8, word, "else")) .kw_else
        else if (std.mem.eql(u8, word, "each")) .kw_each
        else if (std.mem.eql(u8, word, "emit")) .kw_emit
        else if (std.mem.eql(u8, word, "pure")) .kw_pure
        else if (std.mem.eql(u8, word, "desc")) .kw_desc
        else if (std.mem.eql(u8, word, "true")) .kw_true
        else if (std.mem.eql(u8, word, "none")) .kw_none
        else if (std.mem.eql(u8, word, "wire")) .kw_wire
        else if (std.mem.eql(u8, word, "from")) .kw_from
        else .ident,

        5 => if (std.mem.eql(u8, word, "theme")) .kw_theme
        else if (std.mem.eql(u8, word, "style")) .kw_style
        else if (std.mem.eql(u8, word, "hitch")) .kw_hitch
        else if (std.mem.eql(u8, word, "index")) .kw_index
        else if (std.mem.eql(u8, word, "bench")) .kw_bench
        else if (std.mem.eql(u8, word, "hover")) .kw_hover
        else if (std.mem.eql(u8, word, "match")) .kw_match
        else if (std.mem.eql(u8, word, "where")) .kw_where
        else if (std.mem.eql(u8, word, "false")) .kw_false
        else if (std.mem.eql(u8, word, "route")) .kw_route
        else if (std.mem.eql(u8, word, "query")) .kw_query
        else .ident,

        6 => if (std.mem.eql(u8, word, "budget")) .kw_budget
        else if (std.mem.eql(u8, word, "action")) .kw_action
        else if (std.mem.eql(u8, word, "active")) .kw_active
        else if (std.mem.eql(u8, word, "assert")) .kw_assert
        else if (std.mem.eql(u8, word, "return")) .kw_return
        else if (std.mem.eql(u8, word, "borrow")) .kw_borrow
        else if (std.mem.eql(u8, word, "stream")) .kw_stream
        else if (std.mem.eql(u8, word, "params")) .kw_params
        else if (std.mem.eql(u8, word, "search")) .kw_search
        else if (std.mem.eql(u8, word, "key_by")) .kw_key_by
        else if (std.mem.eql(u8, word, "decode")) .kw_decode
        else .ident,

        7 => if (std.mem.eql(u8, word, "derived")) .kw_derived
        else if (std.mem.eql(u8, word, "ensures")) .kw_ensures
        else if (std.mem.eql(u8, word, "effects")) .kw_effects
        else if (std.mem.eql(u8, word, "checked")) .kw_checked
        else if (std.mem.eql(u8, word, "consume")) .kw_consume
        else if (std.mem.eql(u8, word, "persist")) .kw_persist
        else if (std.mem.eql(u8, word, "preload")) .kw_preload
        else if (std.mem.eql(u8, word, "machine")) .kw_machine
        else .ident,

        8 => if (std.mem.eql(u8, word, "requires")) .kw_requires
        else if (std.mem.eql(u8, word, "disabled")) .kw_disabled
        else if (std.mem.eql(u8, word, "selected")) .kw_selected
        else if (std.mem.eql(u8, word, "dispatch")) .kw_dispatch
        else .ident,

        9 => if (std.mem.eql(u8, word, "container")) .kw_container else .ident,
        10 => if (std.mem.eql(u8, word, "capability")) .kw_capability
        else if (std.mem.eql(u8, word, "optimistic")) .kw_optimistic
        else .ident,
        11 => if (std.mem.eql(u8, word, "group_hover")) .kw_group_hover else .ident,
        13 => if (std.mem.eql(u8, word, "focus_visible")) .kw_focus_visible else .ident,
        else => .ident,
    };
}
