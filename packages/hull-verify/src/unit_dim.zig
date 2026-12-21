//! Dimensional unit exponent algebra (`DimUnit`, `DimVec`) for `unit_check`.
//! Pure Layer 1: zero heap allocation, zero `slab_sys`.

const std = @import("std");

pub const DimUnit = enum(u8) {
    none,
    knots,
    meters,
    rad,
    deg,
    seconds,
    ms,
    px,
    percent,
    ratio,
    bytes,
    frames,

    pub const labels = [_][]const u8{
        "Scalar", "Knots", "Meters", "Rad", "Deg", "Seconds",
        "Ms",     "Px",    "Percent", "Ratio", "Bytes", "Frames",
    };
    const name_map = std.StaticStringMap(DimUnit).initComptime(.{
        .{ "Knots", .knots },     .{ "Meters", .meters }, .{ "Rad", .rad },       .{ "Deg", .deg },
        .{ "Seconds", .seconds }, .{ "Ms", .ms },         .{ "Px", .px },         .{ "Percent", .percent },
        .{ "Ratio", .ratio },     .{ "Bytes", .bytes },   .{ "Frames", .frames },
    });
    const suf_map = std.StaticStringMap(DimUnit).initComptime(.{
        .{ "px", .px },    .{ "ms", .ms },    .{ "s", .seconds }, .{ "m", .meters },
        .{ "kt", .knots }, .{ "rad", .rad },  .{ "deg", .deg },   .{ "r", .frames },
        .{ "B", .bytes },  .{ "KB", .bytes }, .{ "MB", .bytes },  .{ "GB", .bytes },
    });

    pub fn fromName(s: []const u8) DimUnit {
        return name_map.get(s) orelse .none;
    }

    pub fn fromLiteral(text: []const u8) DimUnit {
        var i: usize = 0;
        while (i < text.len and ((text[i] >= '0' and text[i] <= '9') or text[i] == '_' or text[i] == '.')) : (i += 1) {}
        return suf_map.get(text[i..]) orelse .none;
    }

    pub fn label(self: DimUnit) []const u8 {
        return labels[@intFromEnum(self)];
    }
};

pub const NUM_BASE_UNITS: usize = 11;

pub const DimVec = struct {
    exps: [NUM_BASE_UNITS]i8 = .{0} ** NUM_BASE_UNITS,

    pub const NONE: DimVec = .{};

    pub fn fromUnit(u: DimUnit) DimVec {
        var v: DimVec = .{};
        if (u != .none) v.exps[@intFromEnum(u) - 1] = 1;
        return v;
    }

    pub fn isNone(self: DimVec) bool {
        for (self.exps) |e| if (e != 0) return false;
        return true;
    }

    pub fn eql(a: DimVec, b: DimVec) bool {
        return std.mem.eql(i8, &a.exps, &b.exps);
    }

    pub fn mul(a: DimVec, b: DimVec) DimVec {
        var out: DimVec = .{};
        for (0..NUM_BASE_UNITS) |i| out.exps[i] = a.exps[i] +| b.exps[i];
        return out;
    }

    pub fn div(a: DimVec, b: DimVec) DimVec {
        var out: DimVec = .{};
        for (0..NUM_BASE_UNITS) |i| out.exps[i] = a.exps[i] -| b.exps[i];
        return out;
    }

    pub fn formatLabel(self: DimVec, buf: *[96]u8) []const u8 {
        if (self.isNone()) return "Scalar";
        var n: usize = 0;
        var has_pos = false;
        var has_neg = false;
        for (self.exps) |e| {
            if (e > 0) has_pos = true;
            if (e < 0) has_neg = true;
        }
        if (!has_pos) {
            buf[0] = '1';
            n = 1;
        } else {
            var first = true;
            for (self.exps, 0..) |e, idx| {
                if (e <= 0) continue;
                if (!first) n = appendSlice(buf, n, "*");
                first = false;
                n = appendSlice(buf, n, DimUnit.labels[idx + 1]);
                if (e > 1) n = appendPow(buf, n, @intCast(e));
            }
        }
        if (has_neg) {
            n = appendSlice(buf, n, "/");
            var first = true;
            for (self.exps, 0..) |e, idx| {
                if (e >= 0) continue;
                if (!first) n = appendSlice(buf, n, "*");
                first = false;
                n = appendSlice(buf, n, DimUnit.labels[idx + 1]);
                const mag: u8 = @intCast(-@as(i16, e));
                if (mag > 1) n = appendPow(buf, n, mag);
            }
        }
        return buf[0..n];
    }

    fn appendSlice(buf: *[96]u8, pos: usize, s: []const u8) usize {
        const take = @min(s.len, buf.len - pos);
        @memcpy(buf[pos .. pos + take], s[0..take]);
        return pos + take;
    }

    fn appendPow(buf: *[96]u8, pos: usize, p: u8) usize {
        var tmp: [8]u8 = undefined;
        const s = std.fmt.bufPrint(&tmp, "^{d}", .{p}) catch return pos;
        return appendSlice(buf, pos, s);
    }
};
