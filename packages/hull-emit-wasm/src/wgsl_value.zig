//! Typed expression values and compile-time constants for the `.hull` -> WGSL lowerer.
//! WGSL evaluates constant expressions at arbitrary precision and rejects overflow. Wasm wraps i32
//! and rounds f32. Constants are folded here with the Wasm rules so that both targets agree.
//! Pure Layer 1: imports ONLY `std`, `wasm_compile_binop.zig`.

const std = @import("std");
pub const BinOp = @import("wasm_compile_binop.zig").BinOp;

pub const Ty = enum {
    void_t,
    bool_t,
    i32_t,
    u32_t,
    f16_t,
    f32_t,
    vec2_t,
    vec3_t,
    vec4_t,
    vec2h_t,
    vec3h_t,
    vec4h_t,
    vec3u_t,
    mat4_t,
    struct_t,

    pub fn fromHull(name: []const u8) ?Ty {
        const map = std.StaticStringMap(Ty).initComptime(.{
            .{ "f16", .f16_t },     .{ "f32", .f32_t },     .{ "i32", .i32_t },     .{ "u32", .u32_t },
            .{ "bool", .bool_t },   .{ "Vec2", .vec2_t },   .{ "Vec3", .vec3_t },   .{ "Vec4", .vec4_t },
            .{ "Vec2h", .vec2h_t }, .{ "Vec3h", .vec3h_t }, .{ "Vec4h", .vec4h_t }, .{ "Vec3u", .vec3u_t },
            .{ "Quat", .vec4_t },   .{ "Mat4", .mat4_t },
        });
        return map.get(name);
    }

    pub fn wgsl(self: Ty) []const u8 {
        return switch (self) {
            .void_t => "void",
            .bool_t => "bool",
            .i32_t => "i32",
            .u32_t => "u32",
            .f16_t => "f16",
            .f32_t => "f32",
            .vec2_t => "vec2<f32>",
            .vec3_t => "vec3<f32>",
            .vec4_t => "vec4<f32>",
            .vec2h_t => "vec2<f16>",
            .vec3h_t => "vec3<f16>",
            .vec4h_t => "vec4<f16>",
            .vec3u_t => "vec3<u32>",
            .mat4_t => "mat4x4<f32>",
            .struct_t => "struct",
        };
    }

    pub fn isInt(self: Ty) bool {
        return self == .i32_t or self == .u32_t;
    }

    pub fn isFloat(self: Ty) bool {
        return self == .f32_t or self == .f16_t;
    }

    pub fn isHalf(self: Ty) bool {
        return self == .f16_t or self == .vec2h_t or self == .vec3h_t or self == .vec4h_t;
    }

    /// Element scalar type of a vector type (or self for scalars).
    pub fn elemTy(self: Ty) Ty {
        return switch (self) {
            .vec2_t, .vec3_t, .vec4_t => .f32_t,
            .vec2h_t, .vec3h_t, .vec4h_t => .f16_t,
            .vec3u_t => .u32_t,
            else => self,
        };
    }

    /// Component count of a vector type, or 0 for every other type.
    pub fn lanes(self: Ty) u32 {
        return switch (self) {
            .vec2_t, .vec2h_t => 2,
            .vec3_t, .vec3h_t, .vec3u_t => 3,
            .vec4_t, .vec4h_t => 4,
            else => 0,
        };
    }

    pub fn ofLanes(n: usize) ?Ty {
        return ofElemLanes(.f32_t, n);
    }

    pub fn ofElemLanes(elem: Ty, n: usize) ?Ty {
        return switch (elem) {
            .f32_t => switch (n) {
                1 => .f32_t,
                2 => .vec2_t,
                3 => .vec3_t,
                4 => .vec4_t,
                else => null,
            },
            .f16_t => switch (n) {
                1 => .f16_t,
                2 => .vec2h_t,
                3 => .vec3h_t,
                4 => .vec4h_t,
                else => null,
            },
            .u32_t => switch (n) {
                1 => .u32_t,
                3 => .vec3u_t,
                else => null,
            },
            else => null,
        };
    }
};

pub const Const = union(enum) {
    /// Bits of an i32 or u32 value. `Expr.ty` gives the sign.
    int: u32,
    float: f32,
    boolean: bool,
};

/// What an assignment to the expression would do.
pub const Place = enum { none, immutable_local, immutable_table, writable };

pub const PREC_UNARY: u8 = 15;
pub const PREC_PRIMARY: u8 = 20;

pub const Expr = struct {
    text: []const u8,
    ty: Ty,
    prec: u8 = PREC_PRIMARY,
    value: ?Const = null,
    /// Same as `is_int_lit` in `wasm_literal.zig`: the literal can still adopt the other operand's type.
    int_lit: bool = false,
    /// True when evaluation at any later point in the same scope gives the same value.
    stable: bool = false,
    place: Place = .none,
    /// WGSL place of an `atomic<T>` column cell. `text` is then its `atomicLoad`.
    atomic_place: ?[]const u8 = null,
    /// Index into `Lowerer.varyings` when `ty == .struct_t`.
    struct_idx: ?u16 = null,

    pub fn isNegative(self: Expr) bool {
        const v = self.value orelse return false;
        return v == .int and self.ty == .i32_t and @as(i32, @bitCast(v.int)) < 0;
    }
};

const Oom = std.mem.Allocator.Error;

pub fn constExpr(arena: std.mem.Allocator, value: Const, ty: Ty) Oom!Expr {
    const text = switch (value) {
        .int => |bits| if (ty == .u32_t)
            try std.fmt.allocPrint(arena, "{d}u", .{bits})
        else
            try std.fmt.allocPrint(arena, "{d}", .{@as(i32, @bitCast(bits))}),
        .float => |v| if (ty == .f16_t)
            try std.fmt.allocPrint(arena, "f16({s})", .{try floatText(arena, v)})
        else
            try floatText(arena, v),
        .boolean => |b| if (b) "true" else "false",
    };
    return .{
        .text = text,
        .ty = ty,
        .prec = if (text[0] == '-') PREC_UNARY else PREC_PRIMARY,
        .value = value,
        .stable = true,
    };
}

/// Shortest decimal text that rounds back to `v`, always with a `.` or an exponent.
fn floatText(arena: std.mem.Allocator, v: f32) Oom![]const u8 {
    const magnitude = @abs(v);
    const use_exponent = magnitude != 0 and (magnitude < 1e-6 or magnitude >= 1e16);
    if (use_exponent) return std.fmt.allocPrint(arena, "{e}", .{v});
    const text = try std.fmt.allocPrint(arena, "{d}", .{v});
    if (std.mem.indexOfScalar(u8, text, '.') != null) return text;
    return std.fmt.allocPrint(arena, "{s}.0", .{text});
}

pub const FoldError = error{ DivideByZero, IntOverflow, NonFinite };

pub fn foldInt(op: BinOp, ty: Ty, a: u32, b: u32) FoldError!Const {
    const sa: i32 = @bitCast(a);
    const sb: i32 = @bitCast(b);
    const signed = ty == .i32_t;
    switch (op) {
        .add => return .{ .int = a +% b },
        .sub => return .{ .int = a -% b },
        .mul => return .{ .int = a *% b },
        .bit_or => return .{ .int = a | b },
        .bit_xor => return .{ .int = a ^ b },
        .bit_and => return .{ .int = a & b },
        .shl => return .{ .int = a << @intCast(b & 31) },
        .shr => return .{ .int = if (signed) @bitCast(sa >> @intCast(b & 31)) else a >> @intCast(b & 31) },
        .div, .rem => {
            if (b == 0) return error.DivideByZero;
            if (!signed) return .{ .int = if (op == .div) a / b else a % b };
            if (sa == std.math.minInt(i32) and sb == -1) {
                return if (op == .div) error.IntOverflow else .{ .int = 0 };
            }
            return .{ .int = @bitCast(if (op == .div) @divTrunc(sa, sb) else @rem(sa, sb)) };
        },
        .eq => return .{ .boolean = a == b },
        .ne => return .{ .boolean = a != b },
        .lt => return .{ .boolean = if (signed) sa < sb else a < b },
        .le => return .{ .boolean = if (signed) sa <= sb else a <= b },
        .gt => return .{ .boolean = if (signed) sa > sb else a > b },
        .ge => return .{ .boolean = if (signed) sa >= sb else a >= b },
        .or_op, .and_op => unreachable,
    }
}

pub fn foldFloat(op: BinOp, a: f32, b: f32) FoldError!Const {
    const result: f32 = switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .rem => a - @trunc(a / b) * b,
        .eq => return .{ .boolean = a == b },
        .ne => return .{ .boolean = a != b },
        .lt => return .{ .boolean = a < b },
        .le => return .{ .boolean = a <= b },
        .gt => return .{ .boolean = a > b },
        .ge => return .{ .boolean = a >= b },
        else => unreachable,
    };
    if (!std.math.isFinite(result)) return error.NonFinite;
    return .{ .float = result };
}

pub fn opText(op: BinOp) []const u8 {
    return switch (op) {
        .or_op => "||",
        .and_op => "&&",
        .bit_or => "|",
        .bit_xor => "^",
        .bit_and => "&",
        .eq => "==",
        .ne => "!=",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
        .shl => "<<",
        .shr => ">>",
        .add => "+",
        .sub => "-",
        .mul => "*",
        .div => "/",
        .rem => "%",
    };
}

pub fn isComparison(op: BinOp) bool {
    return switch (op) {
        .eq, .ne, .lt, .le, .gt, .ge => true,
        else => false,
    };
}

pub fn isBitwise(op: BinOp) bool {
    return switch (op) {
        .bit_or, .bit_xor, .bit_and, .shl, .shr => true,
        else => false,
    };
}

test "integer constants fold with Wasm wrapping, masking, and trap rules" {
    try std.testing.expectEqual(@as(u32, 0x8000_0000), (try foldInt(.add, .i32_t, 0x7fff_ffff, 1)).int);
    try std.testing.expectEqual(@as(u32, 2), (try foldInt(.shl, .i32_t, 1, 33)).int);
    try std.testing.expectEqual(@as(u32, 0xffff_ffff), (try foldInt(.shr, .i32_t, 0x8000_0000, 31)).int);
    try std.testing.expectEqual(@as(u32, 1), (try foldInt(.shr, .u32_t, 0x8000_0000, 31)).int);
    try std.testing.expectEqual(false, (try foldInt(.lt, .u32_t, 0xffff_ffff, 1)).boolean);
    try std.testing.expectEqual(true, (try foldInt(.lt, .i32_t, 0xffff_ffff, 1)).boolean);
    try std.testing.expectError(error.DivideByZero, foldInt(.rem, .u32_t, 1, 0));
    try std.testing.expectError(error.IntOverflow, foldInt(.div, .i32_t, 0x8000_0000, 0xffff_ffff));
    try std.testing.expectError(error.NonFinite, foldFloat(.div, 1.0, 0.0));
}

test "constant text is valid WGSL and keeps the f32 value" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("4294967295u", (try constExpr(a, .{ .int = 0xffff_ffff }, .u32_t)).text);
    try std.testing.expectEqualStrings("-1", (try constExpr(a, .{ .int = 0xffff_ffff }, .i32_t)).text);
    try std.testing.expectEqualStrings("3.0", (try constExpr(a, .{ .float = 3 }, .f32_t)).text);
    for ([_]f32{ 0.1, 1e30, 1e-20, -2.5, 16777216.0 }) |v| {
        const text = (try constExpr(a, .{ .float = v }, .f32_t)).text;
        try std.testing.expectEqual(v, try std.fmt.parseFloat(f32, text));
        try std.testing.expect(std.mem.indexOfAny(u8, text, ".e") != null);
    }
}
