//! Pure Layer 1 Sound `i128`-Backed Interval Lattice.
//! Closed integer intervals `[lo, hi]` over `Z ∪ {-∞, +∞}` with Cousot-Cousot
//! `join`/`meet`/`widen`/`narrow` and sound arithmetic/bitwise transfer functions.
//! Exact across full `i64` (`[-2^63, 2^63-1]`) and `u64` (`[0, 2^64-1]`) boundaries.
//! Re-exports `Tnum`, `AbsVal`, `IntType`, `CmpOp`, and `refineCmp` from `tnum.zig`.

const std = @import("std");
pub const tnum = @import("tnum.zig");
pub const Tnum = tnum.Tnum;
pub const AbsVal = tnum.AbsVal;
pub const IntType = tnum.IntType;
pub const CmpOp = tnum.CmpOp;
pub const RefinedPair = tnum.RefinedPair;
pub const refineCmp = tnum.refineCmp;

/// Sound closed integer interval `[lo, hi]` over `Z ∪ {-∞, +∞}`.
/// Sentinels `NEG_INF` / `POS_INF` denote `-∞` / `+∞`; `lo > hi` denotes `⊥` (empty).
pub const Interval = struct {
    lo: i128,
    hi: i128,

    pub const NEG_INF: i128 = std.math.minInt(i128);
    pub const POS_INF: i128 = std.math.maxInt(i128);
    pub const BOTTOM: Interval = .{ .lo = 1, .hi = 0 };
    pub const TOP: Interval = .{ .lo = NEG_INF, .hi = POS_INF };

    pub inline fn constVal(v: i128) Interval {
        return .{ .lo = v, .hi = v };
    }

    pub inline fn range(lo: i128, hi: i128) Interval {
        if (lo > hi) return BOTTOM;
        return .{ .lo = lo, .hi = hi };
    }

    pub inline fn isBottom(self: Interval) bool {
        return self.lo > self.hi;
    }

    pub inline fn isTop(self: Interval) bool {
        return self.lo == NEG_INF and self.hi == POS_INF;
    }

    pub inline fn isFinite(self: Interval) bool {
        return !self.isBottom() and self.lo > NEG_INF and self.hi < POS_INF;
    }

    pub inline fn fitsI64(self: Interval) bool {
        return !self.isBottom() and self.lo >= std.math.minInt(i64) and self.hi <= std.math.maxInt(i64);
    }

    pub inline fn isSingleton(self: Interval) ?i128 {
        if (self.isFinite() and self.lo == self.hi) return self.lo;
        return null;
    }

    pub inline fn eql(self: Interval, other: Interval) bool {
        if (self.isBottom() and other.isBottom()) return true;
        return self.lo == other.lo and self.hi == other.hi;
    }

    pub inline fn contains(self: Interval, v: i128) bool {
        return !self.isBottom() and v >= self.lo and v <= self.hi;
    }

    pub inline fn containsZero(self: Interval) bool {
        return self.contains(0);
    }

    pub inline fn isSubsetOf(self: Interval, other: Interval) bool {
        if (self.isBottom()) return true;
        if (other.isBottom()) return false;
        return self.lo >= other.lo and self.hi <= other.hi;
    }

    /// Least upper bound (`a ⊔ b`).
    pub inline fn join(a: Interval, b: Interval) Interval {
        if (a.isBottom()) return b;
        if (b.isBottom()) return a;
        return .{ .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
    }

    /// Greatest lower bound (`a ⊓ b`).
    pub inline fn meet(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        return range(@max(a.lo, b.lo), @min(a.hi, b.hi));
    }

    /// Cousot-Cousot widening (`prev ∇ next`) ensuring finite ascending chains.
    pub inline fn widen(prev: Interval, next: Interval) Interval {
        if (prev.isBottom()) return next;
        if (next.isBottom()) return prev;
        return .{
            .lo = if (next.lo < prev.lo) NEG_INF else prev.lo,
            .hi = if (next.hi > prev.hi) POS_INF else prev.hi,
        };
    }

    /// Cousot-Cousot narrowing (`prev △ next`) recovering tight loop bounds.
    pub inline fn narrow(prev: Interval, next: Interval) Interval {
        if (prev.isBottom() or next.isBottom()) return BOTTOM;
        return range(
            if (prev.lo == NEG_INF) next.lo else prev.lo,
            if (prev.hi == POS_INF) next.hi else prev.hi,
        );
    }

    pub inline fn satAdd1(v: i128) i128 {
        if (v == NEG_INF or v == POS_INF) return v;
        return std.math.add(i128, v, 1) catch POS_INF;
    }

    pub inline fn satSub1(v: i128) i128 {
        if (v == NEG_INF or v == POS_INF) return v;
        return std.math.sub(i128, v, 1) catch NEG_INF;
    }

    fn satAdd(x: i128, y: i128) i128 {
        return std.math.add(i128, x, y) catch |err| switch (err) {
            error.Overflow => if (y > 0) POS_INF else NEG_INF,
        };
    }

    fn satSub(x: i128, y: i128) i128 {
        return std.math.sub(i128, x, y) catch |err| switch (err) {
            error.Overflow => if (y < 0) POS_INF else NEG_INF,
        };
    }

    pub fn add(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        const lo: i128 = if (a.lo == NEG_INF or b.lo == NEG_INF) NEG_INF else if (a.lo == POS_INF or b.lo == POS_INF) POS_INF else satAdd(a.lo, b.lo);
        const hi: i128 = if (a.hi == POS_INF or b.hi == POS_INF) POS_INF else if (a.hi == NEG_INF or b.hi == NEG_INF) NEG_INF else satAdd(a.hi, b.hi);
        return range(lo, hi);
    }

    pub fn neg(a: Interval) Interval {
        if (a.isBottom()) return BOTTOM;
        const lo: i128 = if (a.hi == POS_INF) NEG_INF else if (a.hi == NEG_INF) POS_INF else -a.hi;
        const hi: i128 = if (a.lo == NEG_INF) POS_INF else if (a.lo == POS_INF) NEG_INF else -a.lo;
        return range(lo, hi);
    }

    pub fn sub(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        const lo: i128 = if (a.lo == NEG_INF or b.hi == POS_INF) NEG_INF else if (a.lo == POS_INF or b.hi == NEG_INF) POS_INF else satSub(a.lo, b.hi);
        const hi: i128 = if (a.hi == POS_INF or b.lo == NEG_INF) POS_INF else if (a.hi == NEG_INF or b.lo == POS_INF) NEG_INF else satSub(a.hi, b.lo);
        return range(lo, hi);
    }

    fn mulEnd(x: i128, y: i128) i128 {
        if (x == 0 or y == 0) return 0;
        if (x == NEG_INF) return if (y > 0) NEG_INF else POS_INF;
        if (x == POS_INF) return if (y > 0) POS_INF else NEG_INF;
        if (y == NEG_INF) return if (x > 0) NEG_INF else POS_INF;
        if (y == POS_INF) return if (x > 0) POS_INF else NEG_INF;
        return std.math.mul(i128, x, y) catch if ((x > 0) == (y > 0)) POS_INF else NEG_INF;
    }

    pub fn mul(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        if ((a.lo == 0 and a.hi == 0) or (b.lo == 0 and b.hi == 0)) return constVal(0);
        const p0 = mulEnd(a.lo, b.lo);
        const p1 = mulEnd(a.lo, b.hi);
        const p2 = mulEnd(a.hi, b.lo);
        const p3 = mulEnd(a.hi, b.hi);
        return .{ .lo = @min(@min(p0, p1), @min(p2, p3)), .hi = @max(@max(p0, p1), @max(p2, p3)) };
    }

    pub const DivResult = struct { value: Interval, div_by_zero: bool };

    fn divEnd(num: i128, den: i128) i128 {
        if (num == 0) return 0;
        if (num == NEG_INF) return if (den > 0) NEG_INF else POS_INF;
        if (num == POS_INF) return if (den > 0) POS_INF else NEG_INF;
        if (den == NEG_INF or den == POS_INF) return 0;
        return @divTrunc(num, den);
    }

    fn divNonZero(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        const q0 = divEnd(a.lo, b.lo);
        const q1 = divEnd(a.lo, b.hi);
        const q2 = divEnd(a.hi, b.lo);
        const q3 = divEnd(a.hi, b.hi);
        return .{ .lo = @min(@min(q0, q1), @min(q2, q3)), .hi = @max(@max(q0, q1), @max(q2, q3)) };
    }

    pub fn div(a: Interval, b: Interval) DivResult {
        if (a.isBottom() or b.isBottom()) return .{ .value = BOTTOM, .div_by_zero = false };
        if (!b.containsZero()) return .{ .value = divNonZero(a, b), .div_by_zero = false };
        const res = divNonZero(a, b.meet(range(NEG_INF, -1))).join(divNonZero(a, b.meet(range(1, POS_INF))));
        return .{ .value = res, .div_by_zero = true };
    }

    fn abs128(v: i128) i128 {
        if (v == NEG_INF or v == POS_INF) return POS_INF;
        return if (v < 0) -v else v;
    }

    fn remNonZero(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        if (a.isSingleton()) |av| if (b.isSingleton()) |bv| return constVal(@rem(av, bv));
        if (b.isSingleton()) |bv| {
            const c: i128 = if (bv < 0) -bv else bv;
            if (a.lo >= 0 and a.hi != POS_INF and c > 0) {
                if (@divTrunc(a.lo, c) == @divTrunc(a.hi, c)) {
                    return range(@rem(a.lo, c), @rem(a.hi, c));
                }
            }
        }
        const max_b = @max(abs128(b.lo), abs128(b.hi));
        const bound: i128 = if (max_b >= POS_INF) POS_INF else max_b - 1;
        if (a.lo >= 0) return range(0, if (a.hi == POS_INF) bound else @min(a.hi, bound));
        if (a.hi <= 0) return range(if (a.lo == NEG_INF) -bound else @max(a.lo, -bound), 0);
        const lo = if (a.lo == NEG_INF) -bound else @max(a.lo, -bound);
        const hi = if (a.hi == POS_INF) bound else @min(a.hi, bound);
        return range(lo, hi);
    }

    pub fn rem(a: Interval, b: Interval) DivResult {
        if (a.isBottom() or b.isBottom()) return .{ .value = BOTTOM, .div_by_zero = false };
        if (!b.containsZero()) return .{ .value = remNonZero(a, b), .div_by_zero = false };
        const res = remNonZero(a, b.meet(range(NEG_INF, -1))).join(remNonZero(a, b.meet(range(1, POS_INF))));
        return .{ .value = res, .div_by_zero = true };
    }

    /// Sound unsigned remainder (`u8`/`u16`/`u32`/`u64`) accounting for modular wrap of
    /// mathematical `i128` intervals in Wasm/native machine arithmetic.
    pub fn remUnsigned(a: Interval, b: Interval, ty: IntType) DivResult {
        if (a.isBottom() or b.isBottom()) return .{ .value = BOTTOM, .div_by_zero = false };
        const max_u = ty.range().hi;
        const wrap_max: i128 = if (ty == .u64) std.math.maxInt(u64) else std.math.maxInt(u32);
        // If divisor `b` is not proven strictly within `[1, max_u]`, it may be zero or may
        // have wrapped in unsigned machine arithmetic (e.g. `u32(0) - 1 == 4294967295`).
        if (b.lo < 1 or b.hi > max_u) {
            const dz = b.containsZero() or b.lo < 0 or b.hi > max_u;
            return .{ .value = range(0, wrap_max), .div_by_zero = dz };
        }
        // Divisor `b` is strictly inside `[1, max_u]` (non-zero, unwrapped).
        // Only apply exact singleton / same-quotient refinement when dividend `a` cannot wrap.
        if (a.lo >= 0 and a.hi <= max_u) {
            return .{ .value = remNonZero(a, b), .div_by_zero = false };
        }
        // Dividend `a` may have wrapped mod 2^w; for every wrapped unsigned dividend,
        // `x mod b` is mathematically guaranteed to lie in `[0, b.hi - 1]`.
        return .{ .value = range(0, b.hi - 1), .div_by_zero = false };
    }

    pub fn bitAnd(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        if (a.isSingleton()) |av| {
            if (b.isSingleton()) |bv| return constVal(av & bv);
            if (av >= 0) return bitAndMask(b, av);
        }
        if (b.isSingleton()) |bv| if (bv >= 0) return bitAndMask(a, bv);
        if (a.lo >= 0 and b.lo >= 0) return range(0, @min(a.hi, b.hi));
        if (a.lo >= 0) return range(0, a.hi);
        if (b.lo >= 0) return range(0, b.hi);
        return TOP;
    }

    fn bitAndMask(x: Interval, mask: i128) Interval {
        if (x.lo >= 0) {
            const um: u128 = @intCast(mask);
            if (((um +% 1) & um) == 0 and x.hi != POS_INF and (x.lo & ~mask) == (x.hi & ~mask)) {
                return range(x.lo & mask, x.hi & mask);
            }
            return range(0, @min(x.hi, mask));
        }
        return range(0, mask);
    }

    pub fn bitShr(a: Interval, shift: Interval) Interval {
        if (a.isBottom() or shift.isBottom()) return BOTTOM;
        if (shift.isSingleton()) |s| {
            if (s < 0 or s >= 64) return TOP;
            if (s == 0) return a;
            const sh: u7 = @intCast(s);
            return range(if (a.lo == NEG_INF) NEG_INF else a.lo >> sh, if (a.hi == POS_INF) POS_INF else a.hi >> sh);
        }
        if (shift.lo >= 0 and shift.hi < 64) {
            return bitShr(a, constVal(shift.lo)).join(bitShr(a, constVal(shift.hi)));
        }
        return TOP;
    }

    pub fn bitShl(a: Interval, shift: Interval) Interval {
        if (a.isBottom() or shift.isBottom()) return BOTTOM;
        if (shift.isSingleton()) |s| {
            if (s < 0 or s >= 64) return TOP;
            return a.mul(constVal(@as(i128, 1) << @as(u7, @intCast(s))));
        }
        return TOP;
    }

    pub inline fn min(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        return .{ .lo = @min(a.lo, b.lo), .hi = @min(a.hi, b.hi) };
    }

    pub inline fn max(a: Interval, b: Interval) Interval {
        if (a.isBottom() or b.isBottom()) return BOTTOM;
        return .{ .lo = @max(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
    }

    pub inline fn clamp(v: Interval, lo_b: Interval, hi_b: Interval) Interval {
        return v.max(lo_b).min(hi_b);
    }

    pub fn abs(a: Interval) Interval {
        if (a.isBottom()) return BOTTOM;
        if (a.lo >= 0) return a;
        if (a.hi <= 0) return a.neg();
        const neg_lo = if (a.lo == NEG_INF) POS_INF else -a.lo;
        return range(0, @max(neg_lo, a.hi));
    }
};
