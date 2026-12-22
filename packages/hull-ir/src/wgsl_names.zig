//! WGSL names that a `.hull` identifier cannot use when it is emitted verbatim into WGSL.
//! One list serves the offline WGSL checker, the `@shared` / `@compute` lowerer, and the verifier.
//! Pure Layer 1: imports ONLY `std`.

const std = @import("std");

/// Prefix of generated storage bindings: `_tbl_<Table>`.
pub const TABLE_BINDING_PREFIX = "_tbl_";
/// Prefix of generated entry-point parameters and loop bounds.
pub const GENERATED_PREFIX = "_hull_";

/// WGSL §15.3 reserved words.
pub fn isReservedWord(word: []const u8) bool {
    const reserved = [_][]const u8{
        "CompileShader",    "ComputeShader", "DomainShader",  "GeometryShader", "Hullshader",    "NULL",             "Self",     "abstract",
        "active",           "alignas",       "alignof",       "as",             "asm",           "asm_fragment",     "assert",   "async",
        "attribute",        "auto",          "await",         "become",         "cast",          "catch",            "class",    "co_await",
        "co_return",        "co_yield",      "coherent",      "column_major",   "common",        "compile",          "compile_fragment", "concept",
        "const_cast",       "consteval",     "constexpr",     "constinit",      "crate",         "debugger",         "decltype", "delete",
        "demote",           "demote_to_helper", "do",         "dynamic_cast",   "enum",          "explicit",         "export",   "extends",
        "extern",           "external",      "fallthrough",   "filter",         "final",         "finally",          "fixed",    "friend",
        "from",             "fxgroup",       "generic",       "get",            "goto",          "groupshared",      "handle",   "highp",
        "impl",             "implements",    "import",        "inline",         "inout",         "instanceof",       "interface", "layout",
        "lowp",             "macro",         "macro_rules",   "match",          "mediump",       "meta",             "mod",      "module",
        "move",             "mut",           "mutable",       "namespace",      "new",           "nil",              "noexcept", "noinline",
        "nointerpolation",  "non_coherent",  "noncoherent",   "noperspective",  "null",          "nullptr",          "of",       "operator",
        "package",          "packoffset",    "partition",     "pass",           "patch",         "pixelfragment",    "precise",  "precision",
        "premerge",         "priv",          "protected",     "pub",            "public",        "range",            "readonly", "ref",
        "regardless",       "register",      "reinterpret_cast", "require",     "resource",      "restrict",         "row_major", "self",
        "set",              "shared",        "signed",        "sizeof",         "smooth",        "snorm",            "specialized", "static",
        "static_assert",    "static_cast",   "std",           "subroutine",     "super",         "synchronized",     "target",   "template",
        "this",             "thread_local",  "throw",         "trait",          "try",           "type",             "typedef",  "typeid",
        "typename",         "typeof",        "unchecked",     "union",          "unless",        "unorm",            "unsafe",   "unsigned",
        "unsized",          "use",           "using",         "varying",        "virtual",       "volatile",         "wgsl",     "where",
        "with",             "writeonly",     "yield",
    };
    for (reserved) |r| if (std.mem.eql(u8, word, r)) return true;
    return false;
}

/// WGSL §15.2 keywords.
pub fn isKeyword(word: []const u8) bool {
    const keywords = [_][]const u8{
        "alias",   "break",      "case",    "const", "const_assert", "continue", "continuing",
        "default", "diagnostic", "discard", "else",  "enable",       "false",    "fn",
        "for",     "if",         "let",     "loop",  "override",     "requires", "return",
        "struct",  "switch",     "true",    "var",   "while",
    };
    for (keywords) |kw| if (std.mem.eql(u8, word, kw)) return true;
    return false;
}

/// Predeclared names that emitted WGSL relies on. A user declaration would shadow them.
fn isEmittedPredeclared(word: []const u8) bool {
    const names = [_][]const u8{
        "f32", "i32", "u32", "bool", "vec2", "vec3", "vec4", "mat4x4", "array", "select",
    };
    for (names) |n| if (std.mem.eql(u8, word, n)) return true;
    return false;
}

/// Returns why `name` cannot be declared in emitted WGSL, or null when it can.
pub fn rejectReason(name: []const u8) ?[]const u8 {
    if (isKeyword(name)) return "name is a WGSL keyword";
    if (isReservedWord(name)) return "name is a WGSL reserved word";
    if (isEmittedPredeclared(name)) return "name shadows a WGSL type or function that emitted code uses";
    if (std.mem.eql(u8, name, "_") or std.mem.startsWith(u8, name, "__")) return "name is not a valid WGSL identifier";
    if (std.mem.startsWith(u8, name, TABLE_BINDING_PREFIX) or std.mem.startsWith(u8, name, GENERATED_PREFIX)) {
        return "name uses a prefix that is reserved for generated WGSL";
    }
    return null;
}

test "rejectReason rejects keywords, reserved words, shadowed types, and generated prefixes" {
    const bad = [_][]const u8{ "var", "loop", "move", "target", "pass", "handle", "get", "set", "nil", "smooth", "f32", "select", "_", "__x", "_tbl_Bodies", "_hull_gid" };
    for (bad) |name| try std.testing.expect(rejectReason(name) != null);
    const ok = [_][]const u8{ "integrate", "p", "mix", "on", "_k", "params", "targets" };
    for (ok) |name| try std.testing.expectEqual(@as(?[]const u8, null), rejectReason(name));
}
