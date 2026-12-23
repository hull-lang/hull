//! Shared strict JSON formatting helpers for `slab` CLI subcommands.
//! Guarantees valid escaped JSON strings, uniform diagnostic fields
//! (`code`, `file`, `line`, `col`, `byte_span`, `message`, `counterexample`, `tip`, `fix`),
//! and structured load/CLI error payloads.

const std = @import("std");
const syntax = @import("hull_syntax");
const module_loader = @import("module_loader.zig");

pub const LoadDiagMeta = struct {
    code: []const u8,
    file: ?[]const u8,
    line: u32,
    col: u32,
    message: []const u8,
    tip: []const u8,
};

pub fn writeJsonStr(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
    };
    try w.writeByte('"');
}

pub fn writeJsonKv(w: anytype, prefix: []const u8, val: []const u8) !void {
    try w.writeAll(prefix);
    try writeJsonStr(w, val);
}

pub fn writeDiagJson(w: anytype, d: syntax.ast.Diagnostic) !void {
    return writeDiagJsonAt(w, d, null, d.line);
}

pub fn writeDiagJsonAt(w: anytype, d: syntax.ast.Diagnostic, mapped_file: ?[]const u8, mapped_line: u32) !void {
    try writeJsonKv(w, "{\"code\":", d.code);
    try w.print(",\"severity\":\"{s}\"", .{if (d.isWarning()) "warning" else "error"});
    if (mapped_file) |f| try writeJsonKv(w, ",\"file\":", f);
    try w.print(",\"line\":{d},\"col\":{d},\"byte_span\":[{d},{d}],\"message\":", .{
        if (mapped_line == 0) 1 else mapped_line,
        if (d.col == 0) 1 else d.col,
        d.byte_start,
        d.byte_end,
    });
    try writeJsonStr(w, d.message);
    try writeJsonKv(w, ",\"counterexample\":", d.counterexample);
    try writeJsonKv(w, ",\"tip\":", d.tip);
    if (d.fix) |f| {
        try w.print(",\"fix\":{{\"start_byte\":{d},\"end_byte\":{d},\"byte_span\":[{d},{d}],\"replacement\":", .{
            f.start_byte, f.end_byte, f.start_byte, f.end_byte,
        });
        try writeJsonStr(w, f.replacement);
        try w.writeAll("}}");
    } else {
        try w.writeAll(",\"fix\":null}");
    }
}

pub fn resolveLoadError(err: anyerror, info: *const module_loader.LoadErrorInfo) LoadDiagMeta {
    const raw_msg = info.message orelse @errorName(err);
    const line: u32 = if (info.line == 0) 1 else info.line;
    const col: u32 = if (info.col == 0) 1 else info.col;
    return switch (err) {
        error.EmbedPathInvalid => .{
            .code = "E_EMBED_PATH",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = "Use a relative path inside the workspace root with no leading '/', '..', NUL bytes, or symlinks escaping the project root.",
        },
        error.EmbedNotFound => .{
            .code = "E_EMBED_NOT_FOUND",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = "Verify the @embed target file exists relative to the importing .hull file and is readable.",
        },
        error.EmbedTooLarge => .{
            .code = "E_EMBED_TOO_LARGE",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = "Keep @embed assets <= 4 MiB per file (16 MiB cumulative) or load large assets at runtime.",
        },
        error.ImportCycle => .{
            .code = "E_IMPORT_CYCLE",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = "Break the circular `use` import by extracting shared declarations into a leaf module.",
        },
        error.ModulePathInvalid => .{
            .code = info.code orelse "E_USE_PATH",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Keep `use` imports inside the workspace root or configured `.config.hull` package directories.",
        },
        error.InvalidUseSyntax => .{
            .code = info.code orelse "E_USE_SYNTAX",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Write `use \"./module\"` or `use ./module` with whitespace after `use`.",
        },
        error.ModuleSyntaxError => .{
            .code = info.code orelse "E_SYNTAX",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Fix the syntax error in the imported module.",
        },
        error.InvalidConfig => .{
            .code = info.code orelse "E_CONFIG",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Fix invalid keys, types, or syntax in `.config.hull`.",
        },
        error.CapacityOverrideInvalid => .{
            .code = info.code orelse "E_CONFIG_CAPACITY",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Remove invalid capacity overrides from `.config.hull`.",
        },
        error.LayerImportViolation => .{
            .code = info.code orelse "E_LAYER_IMPORT",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Move shared declarations to an allowed layer or update `layers` in `.config.hull`.",
        },
        error.LayerDenyLibViolation => .{
            .code = info.code orelse "E_LAYER_DENY_LIB",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Remove imports from denied libraries in this layer.",
        },
        error.ContentDataOnlyViolation => .{
            .code = info.code orelse "E_CONTENT_DATA_ONLY",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Keep `data_only` layers to `hull` Def tables and literal `populate_defs` assignments.",
        },
        else => .{
            .code = info.code orelse "E_MODULE_LOAD",
            .file = info.file,
            .line = line,
            .col = col,
            .message = raw_msg,
            .tip = info.tip orelse "Verify the file path, module imports, and .config.hull package mappings.",
        },
    };
}

pub fn writeCliError(
    w: anytype,
    json_mode: bool,
    code: []const u8,
    file: []const u8,
    line: u32,
    col: u32,
    msg: []const u8,
    tip: []const u8,
) !void {
    const safe_line: u32 = if (line == 0) 1 else line;
    const safe_col: u32 = if (col == 0) 1 else col;
    if (json_mode) {
        try writeJsonKv(w, "{\"ok\":false,\"code\":", code);
        try writeJsonKv(w, ",\"file\":", file);
        try w.print(",\"line\":{d},\"col\":{d},\"message\":", .{ safe_line, safe_col });
        try writeJsonStr(w, msg);
        try writeJsonKv(w, ",\"tip\":", tip);
        try w.writeAll("}\n");
        return;
    }
    if (file.len > 0) {
        try w.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ code, file, safe_line, safe_col, msg, tip });
    } else {
        try w.print("error[{s}]: {s}\n  tip: {s}\n", .{ code, msg, tip });
    }
}

pub fn hasFlag(args: []const []const u8, flag: []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, flag)) return true;
    return false;
}
