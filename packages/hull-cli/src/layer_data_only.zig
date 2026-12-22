//! Layer 2 `data_only: true` layer validator (extracted from `layer_check.zig`).
//! Enforces that files inside a `data_only: true` layer contain only `use`, `hull`, `enum`,
//! and pure literal `populate_defs*` actions (no branching, loops, host effects, or calls).

const std = @import("std");
const syntax = @import("hull_syntax");
const mt = @import("module_types.zig");

fn isPopulateDefsName(name: []const u8) bool {
    return std.mem.eql(u8, name, "populate_defs") or std.mem.startsWith(u8, name, "populate_defs_");
}

fn isAllowedDataOnlyCtor(name: []const u8) bool {
    const allowed = [_][]const u8{
        "u8",   "i8",   "u16", "i16", "u32", "i32", "u64",  "i64",
        "f32",  "f64",  "bool", "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "Handle",
    };
    for (allowed) |a| if (std.mem.eql(u8, name, a)) return true;
    return false;
}

fn failDataOnly(
    gpa: std.mem.Allocator,
    raw: []const u8,
    byte_offset: u32,
    display_path: []const u8,
    msg: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) error{ ContentDataOnlyViolation, OutOfMemory } {
    if (err_info) |info| {
        const lc = syntax.lexer.lineCol(raw, byte_offset);
        info.setFull(
            gpa,
            "E_CONTENT_DATA_ONLY",
            display_path,
            lc.line,
            lc.col,
            msg,
            "Keep `data_only` layer files to `hull` Def tables, `enum` types, and pure literal `populate_defs` assignments (no `if`, `for`, `while`, `match`, or host effects).",
        );
    }
    return error.ContentDataOnlyViolation;
}

pub fn checkDataOnly(
    gpa: std.mem.Allocator,
    raw: []const u8,
    unit: *const syntax.ParsedUnit,
    layer_name: []const u8,
    display_path: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |kind, di| {
        const st_tok: usize = @min(@as(usize, start_toks[di]), starts.len -| 1);
        switch (kind) {
            .use_decl, .hull, .enum_decl => {},
            .action => {
                const name = unit.pool.slice(name_ids[di]);
                if (!isPopulateDefsName(name)) {
                    const msg = try std.fmt.allocPrint(
                        gpa,
                        "non-`populate_defs` action/fn `{s}` is forbidden in `data_only` layer `{s}`",
                        .{ name, layer_name },
                    );
                    defer gpa.free(msg);
                    return failDataOnly(gpa, raw, starts[st_tok], display_path, msg, err_info);
                }
                const bs: usize = @min(@as(usize, body_starts[di]), tags.len);
                var ti: usize = st_tok;
                while (ti < bs) : (ti += 1) {
                    if (tags[ti] != .kw_effects) continue;
                    var nxt = ti + 1;
                    while (nxt < bs and tags[nxt] == .comment) : (nxt += 1) {}
                    if (nxt >= bs or tags[nxt] != .kw_pure) {
                        const msg = try std.fmt.allocPrint(
                            gpa,
                            "host effect clause on `{s}` is forbidden in `data_only` layer `{s}`",
                            .{ name, layer_name },
                        );
                        defer gpa.free(msg);
                        return failDataOnly(gpa, raw, starts[ti], display_path, msg, err_info);
                    }
                }
                const body_end: usize = @min(@as(usize, end_toks[di]), tags.len);
                var bi: usize = bs + 1;
                while (bi < body_end) : (bi += 1) {
                    if (!syntax.isContextualIdent(tags[bi])) continue;
                    var nxt = bi + 1;
                    while (nxt < body_end and tags[nxt] == .comment) : (nxt += 1) {}
                    if (nxt >= body_end or tags[nxt] != .l_paren) continue;
                    const callee = syntax.lexer.sliceOf(raw, tokens, bi);
                    if (isAllowedDataOnlyCtor(callee)) continue;
                    const msg = try std.fmt.allocPrint(gpa, "function call `{s}(...)` is forbidden in `data_only` layer `{s}`", .{ callee, layer_name });
                    defer gpa.free(msg);
                    return failDataOnly(gpa, raw, starts[bi], display_path, msg, err_info);
                }
            },
            else => {
                const msg = try std.fmt.allocPrint(
                    gpa,
                    "`{s}` declaration is forbidden in `data_only` layer `{s}`",
                    .{ @tagName(kind), layer_name },
                );
                defer gpa.free(msg);
                return failDataOnly(gpa, raw, starts[st_tok], display_path, msg, err_info);
            },
        }
    }

    for (tags, 0..) |tag, ti| {
        const forbidden: ?[]const u8 = switch (tag) {
            .kw_if => "if",
            .kw_for => "for",
            .kw_match => "match",
            .kw_each => "each",
            .kw_when => "when",
            .kw_emit => "emit",
            .kw_dispatch => "dispatch",
            .ident => if (std.mem.eql(u8, syntax.lexer.sliceOf(raw, tokens, ti), "while")) "while" else null,
            else => null,
        };
        if (forbidden) |kw| {
            const msg = try std.fmt.allocPrint(
                gpa,
                "control/effect `{s}` is forbidden in `data_only` layer `{s}`",
                .{ kw, layer_name },
            );
            defer gpa.free(msg);
            return failDataOnly(gpa, raw, starts[ti], display_path, msg, err_info);
        }
    }
}
