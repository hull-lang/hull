//! Deterministic sorted `hull.lock` JSON generator & capability-sealed verifier.
//!
//! Guarantees:
//! - Canonical sorting of packages by `name`, modules by `path`, and capabilities alphabetically
//! - Package-level BLAKE3 Merkle seal over `(path, blake3_hash, caps_bits, hull_bytes)`
//! - Fails fast with `E_CAP_ESCALATION` on any undeclared capability escalation
//! - Fails fast with `E_LOCK_HASH_MISMATCH` on any tampered byte or slab drift
//!
//! Pure Layer 1: imports ONLY `std` and `cap_audit.zig` (ZERO `slab_sys`).

const std = @import("std");
const cap_audit = @import("cap_audit.zig");

pub const Capabilities = cap_audit.Capabilities;
pub const ModuleAudit = cap_audit.ModuleAudit;

pub const LockError = error{
    E_CAP_ESCALATION,
    E_LOCK_HASH_MISMATCH,
    E_LOCK_MALFORMED,
    E_LOCK_MISSING_PACKAGE,
    E_LOCK_MISSING_MODULE,
};

pub const PackageSeal = struct {
    name: []const u8,
    version: []const u8 = "0.1.0",
    allowed_caps: Capabilities,
    modules: []const ModuleAudit,
};

const LockedModuleJson = struct {
    path: []const u8,
    blake3: []const u8,
    hull_bytes: u64,
    capabilities: []const []const u8,
};

const LockedPackageJson = struct {
    name: []const u8,
    version: []const u8,
    capabilities: []const []const u8,
    total_hull_bytes: u64,
    package_blake3: []const u8,
    modules: []const LockedModuleJson,
};

const LockfileJson = struct {
    lock_version: u32,
    packages: []const LockedPackageJson,
};

pub fn hexEncode32(digest: [32]u8) [64]u8 {
    const alphabet = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = alphabet[b >> 4];
        out[i * 2 + 1] = alphabet[b & 0x0F];
    }
    return out;
}

/// Deterministic package-level BLAKE3 seal over canonically sorted modules.
pub fn computePackageHash(sorted_modules: []const ModuleAudit) [32]u8 {
    var hasher = std.crypto.hash.Blake3.init(.{});
    for (sorted_modules) |m| {
        hasher.update(m.path);
        hasher.update(&[_]u8{0});
        hasher.update(&m.blake3_hash);
        hasher.update(&[_]u8{m.caps.bits()});
        var slab_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &slab_le, m.total_hull_bytes, .little);
        hasher.update(&slab_le);
    }
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

/// Generates a deterministic, canonically sorted `hull.lock` JSON document.
/// Fails fast with `error.E_CAP_ESCALATION` if ANY module exceeds its package ceiling.
pub fn generateLockfile(gpa: std.mem.Allocator, packages: []const PackageSeal) ![]u8 {
    const sorted_pkgs = try gpa.dupe(PackageSeal, packages);
    defer gpa.free(sorted_pkgs);
    std.mem.sort(PackageSeal, sorted_pkgs, {}, pkgLess);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "{\n  \"lock_version\": 1,\n  \"packages\": [");

    for (sorted_pkgs, 0..) |pkg, pi| {
        const sorted_mods = try gpa.dupe(ModuleAudit, pkg.modules);
        defer gpa.free(sorted_mods);
        std.mem.sort(ModuleAudit, sorted_mods, {}, modLess);

        var total_slab: u64 = 0;
        for (sorted_mods) |*m| {
            try cap_audit.enforceCeiling(m, pkg.allowed_caps);
            total_slab += m.total_hull_bytes;
        }

        const pkg_hash_hex = hexEncode32(computePackageHash(sorted_mods));

        if (pi > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "\n    {\n      \"name\": ");
        try writeJsonString(gpa, &out, pkg.name);
        try out.appendSlice(gpa, ",\n      \"version\": ");
        try writeJsonString(gpa, &out, pkg.version);
        try out.appendSlice(gpa, ",\n      \"capabilities\": ");
        try writeCapArray(gpa, &out, pkg.allowed_caps);

        const slab_line = try std.fmt.allocPrint(
            gpa,
            ",\n      \"total_hull_bytes\": {d},\n      \"package_blake3\": \"{s}\",\n      \"modules\": [",
            .{ total_slab, pkg_hash_hex },
        );
        defer gpa.free(slab_line);
        try out.appendSlice(gpa, slab_line);

        for (sorted_mods, 0..) |m, mi| {
            if (mi > 0) try out.append(gpa, ',');
            const m_hex = hexEncode32(m.blake3_hash);
            try out.appendSlice(gpa, "\n        {\n          \"path\": ");
            try writeJsonString(gpa, &out, m.path);
            const mid = try std.fmt.allocPrint(
                gpa,
                ",\n          \"blake3\": \"{s}\",\n          \"hull_bytes\": {d},\n          \"capabilities\": ",
                .{ m_hex, m.total_hull_bytes },
            );
            defer gpa.free(mid);
            try out.appendSlice(gpa, mid);
            try writeCapArray(gpa, &out, m.caps);
            try out.appendSlice(gpa, "\n        }");
        }

        if (sorted_mods.len > 0) try out.appendSlice(gpa, "\n      ");
        try out.appendSlice(gpa, "]\n    }");
    }

    if (sorted_pkgs.len > 0) try out.appendSlice(gpa, "\n  ");
    try out.appendSlice(gpa, "]\n}\n");

    return out.toOwnedSlice(gpa);
}

/// Verifies `live_packages` against a sealed `hull.lock` JSON document.
/// Checks capability ceilings FIRST (`E_CAP_ESCALATION`), then verifies exact
/// BLAKE3 digests, slab sizes, and package Merkle hashes (`E_LOCK_HASH_MISMATCH`).
pub fn verifyLockfile(
    gpa: std.mem.Allocator,
    lockfile_json: []const u8,
    live_packages: []const PackageSeal,
) (LockError || std.mem.Allocator.Error)!void {
    if (std.mem.indexOfScalar(u8, lockfile_json, 0) != null) return error.E_LOCK_MALFORMED;
    const parsed = std.json.parseFromSlice(LockfileJson, gpa, lockfile_json, .{
        .duplicate_field_behavior = .@"error",
    }) catch {
        return error.E_LOCK_MALFORMED;
    };
    defer parsed.deinit();

    const doc = parsed.value;
    if (doc.lock_version != 1) return error.E_LOCK_MALFORMED;

    // 0. Structural integrity: reject duplicate packages/modules and invalid/duplicate capabilities.
    for (doc.packages, 0..) |pkg, pi| {
        for (doc.packages[pi + 1 ..]) |other| {
            if (std.mem.eql(u8, pkg.name, other.name)) return error.E_LOCK_MALFORMED;
        }
        _ = try parseCapArray(pkg.capabilities);
        for (pkg.modules, 0..) |mod, mi| {
            for (pkg.modules[mi + 1 ..]) |other_mod| {
                if (std.mem.eql(u8, mod.path, other_mod.path)) return error.E_LOCK_MALFORMED;
            }
            _ = try parseCapArray(mod.capabilities);
        }
    }

    for (live_packages) |live_pkg| {
        const locked_pkg = findLockedPackage(doc.packages, live_pkg.name) orelse {
            return error.E_LOCK_MISSING_PACKAGE;
        };

        const locked_ceiling = try parseCapArray(locked_pkg.capabilities);
        // Reject lockfiles forged to widen package capabilities above the declared seal.
        if (!locked_ceiling.escalatedOver(live_pkg.allowed_caps).isEmpty()) {
            return error.E_CAP_ESCALATION;
        }
        // Effective ceiling is the intersection of the lockfile seal and declared ceiling.
        const effective_ceiling = Capabilities.fromBits(locked_ceiling.bits() & live_pkg.allowed_caps.bits());

        // 1. Capability escalation audit FIRST (surfaces supply-chain escalation before hash mismatch)
        for (live_pkg.modules) |*m| {
            cap_audit.enforceCeiling(m, effective_ceiling) catch {
                return error.E_CAP_ESCALATION;
            };
        }

        // 2. Module inventory & exact BLAKE3 + slab byte verification
        const sorted_mods = try gpa.dupe(ModuleAudit, live_pkg.modules);
        defer gpa.free(sorted_mods);
        std.mem.sort(ModuleAudit, sorted_mods, {}, modLess);

        var total_slab: u64 = 0;
        for (sorted_mods) |m| {
            const locked_mod = findLockedModule(locked_pkg.modules, m.path) orelse {
                return error.E_LOCK_MISSING_MODULE;
            };
            const locked_mod_caps = try parseCapArray(locked_mod.capabilities);
            if (!locked_mod_caps.escalatedOver(effective_ceiling).isEmpty()) {
                return error.E_CAP_ESCALATION;
            }
            const live_hex = hexEncode32(m.blake3_hash);
            if (!std.mem.eql(u8, &live_hex, locked_mod.blake3)) {
                return error.E_LOCK_HASH_MISMATCH;
            }
            if (m.total_hull_bytes != locked_mod.hull_bytes) {
                return error.E_LOCK_HASH_MISMATCH;
            }
            if (!Capabilities.eql(m.caps, locked_mod_caps)) {
                return error.E_LOCK_HASH_MISMATCH;
            }
            total_slab += m.total_hull_bytes;
        }

        if (live_pkg.modules.len != locked_pkg.modules.len) return error.E_LOCK_HASH_MISMATCH;
        if (total_slab != locked_pkg.total_hull_bytes) return error.E_LOCK_HASH_MISMATCH;

        const live_pkg_hex = hexEncode32(computePackageHash(sorted_mods));
        if (!std.mem.eql(u8, &live_pkg_hex, locked_pkg.package_blake3)) {
            return error.E_LOCK_HASH_MISMATCH;
        }
    }
}

fn findLockedPackage(pkgs: []const LockedPackageJson, name: []const u8) ?*const LockedPackageJson {
    for (pkgs) |*p| if (std.mem.eql(u8, p.name, name)) return p;
    return null;
}

fn findLockedModule(mods: []const LockedModuleJson, path: []const u8) ?*const LockedModuleJson {
    for (mods) |*m| if (std.mem.eql(u8, m.path, path)) return m;
    return null;
}

fn parseCapArray(names: []const []const u8) LockError!Capabilities {
    var caps: Capabilities = .{};
    for (names) |name| {
        const bit = Capabilities.parseName(name) orelse return error.E_LOCK_MALFORMED;
        if ((caps.bits() & bit.bits()) != 0) return error.E_LOCK_MALFORMED;
        caps = Capabilities.merge(caps, bit);
    }
    return caps;
}

fn writeCapArray(gpa: std.mem.Allocator, out: *std.ArrayList(u8), caps: Capabilities) !void {
    var buf: [6][]const u8 = undefined;
    const names = caps.toNames(&buf);
    try out.append(gpa, '[');
    for (names, 0..) |name, i| {
        if (i > 0) try out.appendSlice(gpa, ", ");
        try writeJsonString(gpa, out, name);
    }
    try out.append(gpa, ']');
}

fn writeJsonString(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

fn pkgLess(_: void, a: PackageSeal, b: PackageSeal) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn modLess(_: void, a: ModuleAudit, b: ModuleAudit) bool {
    return std.mem.order(u8, a.path, b.path) == .lt;
}
