//! Pure Layer 1 Tristate Known-Bits (`Tnum`), Reduced Product `AbsVal = Interval × Tnum`,
//! Integer Column Types (`IntType`), and Branch Predicate Refinement (`refineCmp`).
//! Zero I/O, zero heap allocations, zero external deps.

const std = @import("std");
const Interval = @import("interval.zig").Interval;

/// 64-bit tristate known-bits (`tnum`): bit `k` is unknown iff `mask[k] == 1`;
/// otherwise bit `k` is known equal to `value[k]`. Invariant: `(value & mask) == 0`.
pub const Tnum = struct {
    value: u64,
    mask: u64,

    const SIGN_BIT: u64 = @as(u64, 1) << 63;
    pub const UNKNOWN: Tnum = .{ .value = 0, .mask = std.math.maxInt(u64) };

    pub inline fn fromConst(v: u64) Tnum {
        return .{ .value = v, .mask = 0 };
    }

    pub inline fn eql(a: Tnum, b: Tnum) bool {
        return a.value == b.value and a.mask == b.mask;
    }

    pub fn fromNonNegRange(lo: i128, hi: i128) Tnum {
        if (lo < 0 or hi < lo or hi > std.math.maxInt(i64)) return UNKNOWN;
        const ulo: u64 = @intCast(lo);
        const uhi: u64 = @intCast(hi);
        const diff = ulo ^ uhi;
        if (diff == 0) return fromConst(ulo);
        const lz: u6 = @intCast(@clz(diff));
        const mask = @as(u64, std.math.maxInt(u64)) >> lz;
        return .{ .value = ulo & ~mask, .mask = mask };
    }

    pub fn fromInterval(iv: Interval) Tnum {
        if (iv.isSingleton()) |c| {
            if (c >= std.math.minInt(i64) and c <= std.math.maxInt(i64)) {
                return fromConst(@bitCast(@as(i64, @intCast(c))));
            }
            return UNKNOWN;
        }
        if (!iv.isBottom() and iv.lo >= 0 and iv.hi <= std.math.maxInt(i64)) {
            return fromNonNegRange(iv.lo, iv.hi);
        }
        return UNKNOWN;
    }

    pub fn toInterval(self: Tnum) Interval {
        if ((self.mask & SIGN_BIT) != 0) return Interval.TOP;
        if ((self.value & SIGN_BIT) == 0) {
            return Interval.range(@intCast(self.value), @intCast(self.value | self.mask));
        }
        return Interval.range(@as(i64, @bitCast(self.value)), @as(i64, @bitCast(self.value | self.mask)));
    }

    pub inline fn join(a: Tnum, b: Tnum) Tnum {
        const mu = a.mask | b.mask | (a.value ^ b.value);
        return .{ .value = (a.value & b.value) & ~mu, .mask = mu };
    }

    pub inline fn meet(a: Tnum, b: Tnum) ?Tnum {
        const both_known = ~a.mask & ~b.mask;
        if (((a.value ^ b.value) & both_known) != 0) return null;
        const mask = a.mask & b.mask;
        return .{ .value = (a.value | b.value) & ~mask, .mask = mask };
    }

    pub inline fn bitAnd(a: Tnum, b: Tnum) Tnum {
        const alpha = a.value | a.mask;
        const beta = b.value | b.mask;
        const v = a.value & b.value;
        return .{ .value = v, .mask = (alpha & beta) & ~v };
    }

    pub inline fn bitOr(a: Tnum, b: Tnum) Tnum {
        const v = a.value | b.value;
        return .{ .value = v, .mask = (a.mask | b.mask) & ~v };
    }

    pub inline fn bitXor(a: Tnum, b: Tnum) Tnum {
        const m = a.mask | b.mask;
        return .{ .value = (a.value ^ b.value) & ~m, .mask = m };
    }

    /// Optimal sound 64-bit tristate addition (Linux eBPF `tnum_add`).
    pub inline fn add(a: Tnum, b: Tnum) Tnum {
        const sm = a.mask +% b.mask;
        const sv = a.value +% b.value;
        const sigma = sm +% sv;
        const chi = sigma ^ sv;
        const mu = chi | a.mask | b.mask;
        return .{ .value = sv & ~mu, .mask = mu };
    }

    pub inline fn shl(a: Tnum, s: u6) Tnum {
        return .{ .value = a.value << s, .mask = a.mask << s };
    }

    pub inline fn shrArith(a: Tnum, s: u6) Tnum {
        const sv: i64 = @bitCast(a.value);
        const sm: i64 = @bitCast(a.mask);
        return .{ .value = @bitCast(sv >> s), .mask = @bitCast(sm >> s) };
    }
};

/// Reduced product `Interval × Tnum` tightening interval bounds and known bits mutually.
pub const AbsVal = struct {
    iv: Interval,
    bits: Tnum,

    pub const BOTTOM: AbsVal = .{ .iv = Interval.BOTTOM, .bits = Tnum.UNKNOWN };
    pub const TOP: AbsVal = .{ .iv = Interval.TOP, .bits = Tnum.UNKNOWN };

    pub inline fn constVal(v: i128) AbsVal {
        const bits = if (v >= std.math.minInt(i64) and v <= std.math.maxInt(i64))
            Tnum.fromConst(@bitCast(@as(i64, @intCast(v))))
        else
            Tnum.UNKNOWN;
        return .{ .iv = Interval.constVal(v), .bits = bits };
    }

    pub inline fn fromInterval(iv: Interval) AbsVal {
        if (iv.isBottom()) return BOTTOM;
        return .{ .iv = iv, .bits = Tnum.fromInterval(iv) };
    }

    pub fn sync(iv: Interval, bits: Tnum) AbsVal {
        if (iv.isBottom()) return BOTTOM;
        const iv2 = iv.meet(bits.toInterval());
        if (iv2.isBottom()) return BOTTOM;
        const bits2 = bits.meet(Tnum.fromInterval(iv2)) orelse return BOTTOM;
        const iv3 = iv2.meet(bits2.toInterval());
        if (iv3.isBottom()) return BOTTOM;
        return .{ .iv = iv3, .bits = bits2 };
    }

    pub inline fn isBottom(self: AbsVal) bool {
        return self.iv.isBottom();
    }

    pub inline fn eql(a: AbsVal, b: AbsVal) bool {
        if (a.isBottom() and b.isBottom()) return true;
        return a.iv.eql(b.iv) and a.bits.eql(b.bits);
    }

    pub inline fn join(a: AbsVal, b: AbsVal) AbsVal {
        if (a.isBottom()) return b;
        if (b.isBottom()) return a;
        return sync(a.iv.join(b.iv), a.bits.join(b.bits));
    }

    pub inline fn meet(a: AbsVal, b: AbsVal) AbsVal {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        const bm = a.bits.meet(b.bits) orelse return BOTTOM;
        return sync(a.iv.meet(b.iv), bm);
    }

    pub inline fn widen(prev: AbsVal, next: AbsVal) AbsVal {
        if (prev.isBottom()) return next;
        if (next.isBottom()) return prev;
        const w_iv = prev.iv.widen(next.iv);
        const w_bits = if (prev.bits.eql(next.bits) and w_iv.fitsI64()) prev.bits else Tnum.fromInterval(w_iv);
        return sync(w_iv, w_bits);
    }

    pub inline fn narrow(prev: AbsVal, next: AbsVal) AbsVal {
        if (prev.isBottom() or next.isBottom()) return BOTTOM;
        const n_iv = prev.iv.narrow(next.iv);
        const n_bits = prev.bits.meet(next.bits) orelse Tnum.fromInterval(n_iv);
        return sync(n_iv, n_bits);
    }

    pub fn add(a: AbsVal, b: AbsVal) AbsVal {
        const iv = a.iv.add(b.iv);
        if (iv.isBottom()) return BOTTOM;
        const bits = if (iv.fitsI64() and a.iv.fitsI64() and b.iv.fitsI64()) a.bits.add(b.bits) else Tnum.UNKNOWN;
        return sync(iv, bits);
    }

    pub fn sub(a: AbsVal, b: AbsVal) AbsVal {
        return fromInterval(a.iv.sub(b.iv));
    }

    pub fn neg(a: AbsVal) AbsVal {
        return fromInterval(a.iv.neg());
    }

    pub fn mul(a: AbsVal, b: AbsVal) AbsVal {
        return fromInterval(a.iv.mul(b.iv));
    }

    pub fn bitAnd(a: AbsVal, b: AbsVal) AbsVal {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        return sync(a.iv.bitAnd(b.iv), a.bits.bitAnd(b.bits));
    }

    pub fn bitOr(a: AbsVal, b: AbsVal) AbsVal {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        if (!a.iv.fitsI64() or !b.iv.fitsI64()) return AbsVal.TOP;
        return sync(Interval.TOP, a.bits.bitOr(b.bits));
    }

    pub fn bitXor(a: AbsVal, b: AbsVal) AbsVal {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        if (!a.iv.fitsI64() or !b.iv.fitsI64()) return AbsVal.TOP;
        return sync(Interval.TOP, a.bits.bitXor(b.bits));
    }

    pub fn bitShl(a: AbsVal, shift: AbsVal) AbsVal {
        if (a.isBottom() or shift.isBottom()) return BOTTOM;
        const iv = a.iv.bitShl(shift.iv);
        if (shift.iv.isSingleton()) |s| {
            if (s >= 0 and s < 63 and iv.fitsI64() and a.iv.fitsI64()) return sync(iv, a.bits.shl(@intCast(s)));
        }
        return fromInterval(iv);
    }

    pub fn bitShr(a: AbsVal, shift: AbsVal) AbsVal {
        if (a.isBottom() or shift.isBottom()) return BOTTOM;
        const iv = a.iv.bitShr(shift.iv);
        if (shift.iv.isSingleton()) |s| {
            if (s >= 0 and s < 64 and a.iv.fitsI64()) return sync(iv, a.bits.shrArith(@intCast(s)));
        }
        return fromInterval(iv);
    }

    pub inline fn clamp(v: AbsVal, lo: AbsVal, hi: AbsVal) AbsVal {
        return fromInterval(v.iv.clamp(lo.iv, hi.iv));
    }

    pub inline fn min(a: AbsVal, b: AbsVal) AbsVal {
        return fromInterval(a.iv.min(b.iv));
    }

    pub inline fn max(a: AbsVal, b: AbsVal) AbsVal {
        return fromInterval(a.iv.max(b.iv));
    }

    pub inline fn abs(a: AbsVal) AbsVal {
        return fromInterval(a.iv.abs());
    }
};

pub const IntType = enum {
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    i64,
    u64,

    pub fn range(self: IntType) Interval {
        return switch (self) {
            .u8 => Interval.range(0, 255),
            .i8 => Interval.range(-128, 127),
            .u16 => Interval.range(0, 65535),
            .i16 => Interval.range(-32768, 32767),
            .u32 => Interval.range(0, 4294967295),
            .i32 => Interval.range(-2147483648, 2147483647),
            .i64 => Interval.range(std.math.minInt(i64), std.math.maxInt(i64)),
            .u64 => Interval.range(0, std.math.maxInt(u64)),
        };
    }

    pub fn paramVal(self: IntType) AbsVal {
        return AbsVal.fromInterval(self.range());
    }

    pub inline fn isUnsigned(self: IntType) bool {
        return self == .u8 or self == .u16 or self == .u32 or self == .u64;
    }

    pub fn name(self: IntType) []const u8 {
        return @tagName(self);
    }

    pub fn fromSlice(s: []const u8) ?IntType {
        if (std.mem.eql(u8, s, "u8")) return .u8;
        if (std.mem.eql(u8, s, "i8")) return .i8;
        if (std.mem.eql(u8, s, "u16")) return .u16;
        if (std.mem.eql(u8, s, "i16")) return .i16;
        if (std.mem.eql(u8, s, "u32")) return .u32;
        if (std.mem.eql(u8, s, "i32")) return .i32;
        if (std.mem.eql(u8, s, "i64")) return .i64;
        if (std.mem.eql(u8, s, "u64")) return .u64;
        return null;
    }
};

pub const CmpOp = enum {
    lt,
    le,
    gt,
    ge,
    eq,
    ne,

    pub inline fn negate(self: CmpOp) CmpOp {
        return switch (self) {
            .lt => .ge,
            .le => .gt,
            .gt => .le,
            .ge => .lt,
            .eq => .ne,
            .ne => .eq,
        };
    }
};

pub const RefinedPair = struct { lhs: AbsVal, rhs: AbsVal };

/// Sound branch predicate refinement on `lhs <op> rhs` (exact under `truth`).
pub fn refineCmp(op: CmpOp, lhs: AbsVal, rhs: AbsVal, truth: bool) RefinedPair {
    if (lhs.isBottom() or rhs.isBottom()) return .{ .lhs = AbsVal.BOTTOM, .rhs = AbsVal.BOTTOM };
    const eff = if (truth) op else op.negate();
    const lv = lhs.iv;
    const rv = rhs.iv;
    var l_iv = lv;
    var r_iv = rv;
    switch (eff) {
        .lt => {
            l_iv = lv.meet(Interval.range(Interval.NEG_INF, Interval.satSub1(rv.hi)));
            r_iv = rv.meet(Interval.range(Interval.satAdd1(lv.lo), Interval.POS_INF));
        },
        .le => {
            l_iv = lv.meet(Interval.range(Interval.NEG_INF, rv.hi));
            r_iv = rv.meet(Interval.range(lv.lo, Interval.POS_INF));
        },
        .gt => {
            l_iv = lv.meet(Interval.range(Interval.satAdd1(rv.lo), Interval.POS_INF));
            r_iv = rv.meet(Interval.range(Interval.NEG_INF, Interval.satSub1(lv.hi)));
        },
        .ge => {
            l_iv = lv.meet(Interval.range(rv.lo, Interval.POS_INF));
            r_iv = rv.meet(Interval.range(Interval.NEG_INF, lv.hi));
        },
        .eq => {
            const m = lhs.meet(rhs);
            return .{ .lhs = m, .rhs = m };
        },
        .ne => {
            if (rv.isSingleton()) |rc| {
                if (lv.lo == rc and lv.hi == rc) l_iv = Interval.BOTTOM else if (lv.lo == rc) l_iv = Interval.range(Interval.satAdd1(rc), lv.hi) else if (lv.hi == rc) l_iv = Interval.range(lv.lo, Interval.satSub1(rc));
            }
            if (lv.isSingleton()) |lc| {
                if (rv.lo == lc and rv.hi == lc) r_iv = Interval.BOTTOM else if (rv.lo == lc) r_iv = Interval.range(Interval.satAdd1(lc), rv.hi) else if (rv.hi == lc) r_iv = Interval.range(rv.lo, Interval.satSub1(lc));
            }
        },
    }
    return .{ .lhs = AbsVal.sync(l_iv, lhs.bits), .rhs = AbsVal.sync(r_iv, rhs.bits) };
}
