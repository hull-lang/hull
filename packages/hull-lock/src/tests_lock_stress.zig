//! M120 Adversarial `hull-lock` Stress Suite:
//! 100-module canonical round-trip, single-bit tamper detection, capability-seal
//! escalation matrix, 30-case malformed lockfile fuzzing & 10x BLAKE3 determinism.
//! Pure Layer 1: imports ONLY `std` and `root.zig` (ZERO `slab_sys`).

const std = @import("std");
const lock = @import("root.zig");
const Caps = lock.Capabilities;
const SEAL_PURE = lock.SEAL_PURE;
const SEAL_UI = lock.SEAL_UI;
const SEAL_CHARTS = lock.SEAL_CHARTS;
const SEAL_APP: Caps = .{ .uses_pure = true, .uses_dom = true, .uses_gpu = true, .uses_net = true, .uses_persist = true };
const SEAL_FULL: Caps = Caps.fromBits(0x3F);
const ParsedMod = struct { path: []const u8, blake3: []const u8, hull_bytes: u64, capabilities: []const []const u8 };
const ParsedPkg = struct { name: []const u8, version: []const u8, capabilities: []const []const u8, total_hull_bytes: u64, package_blake3: []const u8, modules: []const ParsedMod };
const ParsedLock = struct { lock_version: u32, packages: []const ParsedPkg };
const PKG_NAMES = [4][]const u8{ "alpha-core", "beta-ui", "mu-charts", "zeta-app" };
const PKG_SEALS = [4]Caps{ SEAL_PURE, SEAL_UI, SEAL_CHARTS, SEAL_FULL };
const PKG_SCRAMBLE = [4]usize{ 3, 1, 2, 0 };

const StressCorpus = struct {
    paths: [100][]u8,
    sources: [100][]u8,
    audits: [4][25]lock.ModuleAudit,

    fn init(gpa: std.mem.Allocator, stride: usize, offset: usize) !StressCorpus {
        var c: StressCorpus = undefined;
        var built: usize = 0;
        errdefer for (0..built) |i| { gpa.free(c.paths[i]); gpa.free(c.sources[i]); };
        for (PKG_SCRAMBLE, 0..) |pkg_id, out_pi| {
            for (0..25) |k| {
                const mod_id = (k * stride + offset) % 25;
                const id = pkg_id * 25 + mod_id;
                const tag = switch (pkg_id) {
                    0 => "pure",
                    1 => if (mod_id % 3 == 0) "pure" else "dom",
                    2 => if (mod_id % 2 == 0) "gpu" else "charts",
                    else => ([_][]const u8{ "net", "persist", "hitch", "full" })[mod_id % 4],
                };
                const path = try std.fmt.allocPrint(gpa, "mod/{s}/m_{d:0>3}.hull", .{ tag, id });
                errdefer gpa.free(path);
                const src = try buildModuleSource(gpa, pkg_id, mod_id, id);
                c.paths[built], c.sources[built] = .{ path, src };
                built += 1;
                c.audits[out_pi][k] = try lock.auditSource(gpa, path, src);
            }
        }
        return c;
    }

    fn seals(self: *const StressCorpus) [4]lock.PackageSeal {
        var out: [4]lock.PackageSeal = undefined;
        for (PKG_SCRAMBLE, 0..) |pkg_id, out_pi| out[out_pi] = .{ .name = PKG_NAMES[pkg_id], .version = "1.2.0", .allowed_caps = PKG_SEALS[pkg_id], .modules = &self.audits[out_pi] };
        return out;
    }

    fn deinit(self: *StressCorpus, gpa: std.mem.Allocator) void {
        for (self.paths) |p| gpa.free(p);
        for (self.sources) |s| gpa.free(s);
    }

    fn findSource(self: *const StressCorpus, path: []const u8) []const u8 {
        for (self.paths, 0..) |p, i| if (std.mem.eql(u8, p, path)) return self.sources[i];
        unreachable;
    }
};

fn buildModuleSource(gpa: std.mem.Allocator, pkg_id: usize, mod_id: usize, id: usize) ![]u8 {
    const cap: usize = 8 + (id % 16);
    const body = switch (pkg_id) {
        0 => try std.fmt.allocPrint(gpa, "enum E{d} {{ A, B }}\nhull S{d}[{d}, ring] {{ v: [{d}]u32 }}\naction f{d}(s: mut S{d}) effects pure {{ s.v[0] = 1 }}", .{ id, id, cap, cap, id, id }),
        1 => if (mod_id % 3 == 0) try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]u32 }}", .{ id, cap, cap })
            else try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]u32 }}\nview V{d}(s: S{d}) {{ @dom div {{ text(\"ok\") }} }}", .{ id, cap, cap, id, id }),
        2 => if (mod_id % 2 == 0) try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]f32 }}\nview V{d}(s: S{d}) {{ @canvas canvas {{}} }}", .{ id, cap, cap, id, id })
            else try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]f32 }}\nview V{d}(s: S{d}) {{ @dom div {{}} @canvas canvas {{}} }}", .{ id, cap, cap, id, id }),
        else => switch (mod_id % 4) {
            0 => try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]u32 }}\nwire W{d} {{ get x \"/x/{d}\" -> S{d} }}\nquery Q{d} from W{d}.x -> S{d} {{ key_by: v }}", .{ id, cap, cap, id, id, id, id, id, id }),
            1 => try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] persist {{ v: [{d}]u64 }}", .{ id, cap, cap }),
            2 => try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] {{ v: [{d}]u32 }}\nhitch H{d} {{ op ping() -> unit }}\naction a{d}(s: mut S{d}) effects H{d} {{ s.v[0] = 1 }}", .{ id, cap, cap, id, id, id, id }),
            else => try std.fmt.allocPrint(gpa, "hull S{d}[{d}, ring] persist {{ v: [{d}]f32 }}\nwire W{d} {{ post p \"/p/{d}\" -> unit }}\nhitch H{d} {{ op ping() -> unit }}\nview V{d}(s: S{d}) {{ @dom div {{}} @canvas canvas {{}} }}\naction a{d}(s: mut S{d}) optimistic effects W{d}.p {{ s.v[0] = 1 }}", .{ id, cap, cap, id, id, id, id, id, id, id, id }),
        },
    };
    defer gpa.free(body);
    return std.fmt.allocPrint(gpa, "// head mod={d:0>3} pkg={d}\n{s}\n// end-{d:0>3}\n", .{ id, pkg_id, body, id });
}

fn decodeHex32(hex: []const u8) ![32]u8 {
    if (hex.len != 64) return error.InvalidHexLength;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        const hi: u8 = switch (hex[i * 2]) { '0'...'9' => |c| c - '0', 'a'...'f' => |c| c - 'a' + 10, else => return error.InvalidHex };
        const lo: u8 = switch (hex[i * 2 + 1]) { '0'...'9' => |c| c - '0', 'a'...'f' => |c| c - 'a' + 10, else => return error.InvalidHex };
        out[i] = (hi << 4) | lo;
    }
    return out;
}

fn parseCapsStrict(names: []const []const u8) !Caps {
    var caps: Caps = .{};
    for (names, 0..) |name, i| {
        if (i > 0) try std.testing.expect(std.mem.order(u8, names[i - 1], name) == .lt);
        caps = Caps.merge(caps, Caps.parseName(name) orelse return error.UnknownCap);
    }
    return caps;
}

fn replaceFirstAlloc(gpa: std.mem.Allocator, haystack: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const pos = std.mem.indexOf(u8, haystack, needle) orelse return error.NeedleNotFound;
    return std.mem.concat(gpa, u8, &.{ haystack[0..pos], repl, haystack[pos + needle.len ..] });
}

fn expectFlippedHexRejected(gpa: std.mem.Allocator, lock_json: []const u8, hash_pos: usize, seals: []const lock.PackageSeal) !usize {
    for ([_]usize{ 0, 31, 63 }) |off| {
        const bad = try gpa.dupe(u8, lock_json);
        defer gpa.free(bad);
        bad[hash_pos + off] = if (bad[hash_pos + off] == '0') '1' else '0';
        try std.testing.expectError(error.E_LOCK_HASH_MISMATCH, lock.verifyLockfile(gpa, bad, seals));
    }
    return 3;
}

test "M120 stress 1: 100-module lockfile scale, canonical ordering & byte-identical round-trip" {
    const gpa = std.testing.allocator;
    var corpus = try StressCorpus.init(gpa, 7, 3);
    defer corpus.deinit(gpa);
    const live_seals = corpus.seals();
    var union_caps: Caps = .{};
    for (corpus.audits) |pkg_mods| for (pkg_mods) |m| { union_caps = Caps.merge(union_caps, m.caps); };
    try std.testing.expectEqual(@as(u8, 0x3F), union_caps.bits());

    const lock_1 = try lock.generateLockfile(gpa, &live_seals);
    defer gpa.free(lock_1);
    const parsed = try std.json.parseFromSlice(ParsedLock, gpa, lock_1, .{});
    defer parsed.deinit();
    const doc = parsed.value;
    try std.testing.expectEqual(@as(u32, 1), doc.lock_version);
    try std.testing.expectEqual(@as(usize, 4), doc.packages.len);

    var total_mods: usize = 0;
    var rebuilt_mods: [4][25]lock.ModuleAudit = undefined;
    var rebuilt_seals: [4]lock.PackageSeal = undefined;
    for (doc.packages, 0..) |pkg, pi| {
        if (pi > 0) try std.testing.expect(std.mem.order(u8, doc.packages[pi - 1].name, pkg.name) == .lt);
        try std.testing.expectEqualStrings(PKG_NAMES[pi], pkg.name);
        try std.testing.expectEqual(@as(usize, 25), pkg.modules.len);
        const pkg_caps = try parseCapsStrict(pkg.capabilities);
        try std.testing.expect(Caps.eql(PKG_SEALS[pi], pkg_caps));
        var slab_sum: u64 = 0;
        for (pkg.modules, 0..) |pm, mi| {
            if (mi > 0) try std.testing.expect(std.mem.order(u8, pkg.modules[mi - 1].path, pm.path) == .lt);
            const h = try decodeHex32(pm.blake3);
            const mod_caps = try parseCapsStrict(pm.capabilities);
            const live = try lock.auditSource(gpa, pm.path, corpus.findSource(pm.path));
            try std.testing.expectEqualSlices(u8, &live.blake3_hash, &h);
            try std.testing.expectEqual(live.total_hull_bytes, pm.hull_bytes);
            try std.testing.expect(Caps.eql(live.caps, mod_caps));
            rebuilt_mods[pi][mi] = .{ .path = pm.path, .caps = mod_caps, .total_hull_bytes = pm.hull_bytes, .blake3_hash = h, .decl_count = live.decl_count };
            slab_sum += pm.hull_bytes;
            total_mods += 1;
        }
        try std.testing.expectEqual(slab_sum, pkg.total_hull_bytes);
        try std.testing.expectEqualStrings(&lock.lockfile.hexEncode32(lock.lockfile.computePackageHash(&rebuilt_mods[pi])), pkg.package_blake3);
        rebuilt_seals[pi] = .{ .name = pkg.name, .version = pkg.version, .allowed_caps = pkg_caps, .modules = &rebuilt_mods[pi] };
    }
    try std.testing.expectEqual(@as(usize, 100), total_mods);
    const lock_2 = try lock.generateLockfile(gpa, &rebuilt_seals);
    defer gpa.free(lock_2);
    try std.testing.expectEqualStrings(lock_1, lock_2);
    try lock.verifyLockfile(gpa, lock_1, &live_seals);
    try lock.verifyLockfile(gpa, lock_2, &live_seals);
}

test "M120 stress 2: single-bit source & lockfile hex-nibble cryptographic tamper detection" {
    const gpa = std.testing.allocator;
    var corpus = try StressCorpus.init(gpa, 11, 5);
    defer corpus.deinit(gpa);
    const live_seals = corpus.seals();
    const lock_json = try lock.generateLockfile(gpa, &live_seals);
    defer gpa.free(lock_json);
    try lock.verifyLockfile(gpa, lock_json, &live_seals);

    // 12 modules x 3 bit-flip positions (byte 0, middle byte, final byte) = 36 source tamper cases
    var bit_cases: usize = 0;
    for (0..4) |pi| for ([_]usize{ 0, 12, 24 }) |mi| {
        const orig = corpus.audits[pi][mi];
        const orig_src = corpus.findSource(orig.path);
        for ([_]usize{ 0, orig_src.len / 2, orig_src.len - 1 }) |pos| {
            const mutated = try gpa.dupe(u8, orig_src);
            defer gpa.free(mutated);
            mutated[pos] ^= 0x01;
            const tam = try lock.auditSource(gpa, orig.path, mutated);
            try std.testing.expect(!std.mem.eql(u8, &orig.blake3_hash, &tam.blake3_hash));
            corpus.audits[pi][mi] = tam;
            defer corpus.audits[pi][mi] = orig;
            try std.testing.expectError(error.E_LOCK_HASH_MISMATCH, lock.verifyLockfile(gpa, lock_json, &live_seals));
            bit_cases += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 36), bit_cases);

    // Flip 1 hex nibble (first, mid, last) in 4 module digests & all 4 package Merkle digests = 24 cases
    var nibble_cases: usize = 0;
    for (0..4) |pi| {
        const needle = try std.fmt.allocPrint(gpa, "\"blake3\": \"{s}\"", .{lock.lockfile.hexEncode32(corpus.audits[pi][0].blake3_hash)});
        defer gpa.free(needle);
        nibble_cases += try expectFlippedHexRejected(gpa, lock_json, std.mem.indexOf(u8, lock_json, needle).? + "\"blake3\": \"".len, &live_seals);
    }
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, lock_json, from, "\"package_blake3\": \"")) |idx| {
        const hstart = idx + "\"package_blake3\": \"".len;
        nibble_cases += try expectFlippedHexRejected(gpa, lock_json, hstart, &live_seals);
        from = hstart + 64;
    }
    try std.testing.expectEqual(@as(usize, 24), nibble_cases);
}

test "M120 stress 3: capability escalation & seal violation matrix across pure/ui/charts/app" {
    const gpa = std.testing.allocator;
    const matrix = [_]struct { seal: Caps, src: []const u8, esc: Caps }{
        .{ .seal = SEAL_PURE, .src = "hull S[4] { x: [4]u32 }\nview V(s: S) { @dom div {} }", .esc = .{ .uses_dom = true } },
        .{ .seal = SEAL_PURE, .src = "route Home \"/\" -> V", .esc = .{ .uses_dom = true } },
        .{ .seal = SEAL_PURE, .src = "hull S[4] { x: [4]f32 }\nview V(s: S) { @canvas canvas {} }", .esc = .{ .uses_gpu = true } },
        .{ .seal = SEAL_PURE, .src = "wire Api { get p \"/p\" -> unit }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_PURE, .src = "hull C[4, ring] persist { x: [4]u8 }", .esc = .{ .uses_persist = true } },
        .{ .seal = SEAL_PURE, .src = "hitch Fs { op read() -> unit }", .esc = .{ .uses_hitch = true } },
        .{ .seal = SEAL_UI, .src = "hull S[4] { x: [4]f32 }\nview V(s: S) { @canvas canvas {} }", .esc = .{ .uses_gpu = true } },
        .{ .seal = SEAL_UI, .src = "wire Api { post p \"/p\" -> unit }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_UI, .src = "query Q from Api.list -> S { key_by: id }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_UI, .src = "stream St from Api.ws -> S { decode: Ev }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_UI, .src = "action send(s: mut S) optimistic effects pure { s.x = 1 }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_UI, .src = "action send(s: mut S) effects Api.post { s.x = 1 }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_UI, .src = "hull C[4, ring] persist { x: [4]u8 }", .esc = .{ .uses_persist = true } },
        .{ .seal = SEAL_UI, .src = "hitch Clip { op read() -> unit }", .esc = .{ .uses_hitch = true } },
        .{ .seal = SEAL_UI, .src = "action grab(s: mut S) effects Clip { s.x = 1 }", .esc = .{ .uses_hitch = true } },
        .{ .seal = SEAL_CHARTS, .src = "wire Api { get c \"/c\" -> unit }", .esc = .{ .uses_net = true } },
        .{ .seal = SEAL_CHARTS, .src = "hull C[4, ring] persist { x: [4]u8 }", .esc = .{ .uses_persist = true } },
        .{ .seal = SEAL_CHARTS, .src = "hitch Audio { op beep() -> unit }", .esc = .{ .uses_hitch = true } },
        .{ .seal = SEAL_APP, .src = "hitch Native { op shell() -> unit }", .esc = .{ .uses_hitch = true } },
        .{ .seal = SEAL_APP, .src = "action esc(s: mut S) effects Native { s.x = 1 }", .esc = .{ .uses_hitch = true } },
    };
    const clean_pure = try lock.auditSource(gpa, "m.hull", "hull S[4] { x: [4]u32 }");
    const app_ok = try lock.auditSource(gpa, "app.hull", "hull S[4, ring] persist { x: [4]f32 }\nwire W { get p \"/p\" -> S }\nview V(s: S) { @dom div {} @canvas canvas {} }");
    try lock.enforceCeiling(&app_ok, SEAL_APP);
    for (matrix) |v| {
        const clean_lock = try lock.generateLockfile(gpa, &.{.{ .name = "target", .allowed_caps = v.seal, .modules = &.{clean_pure} }});
        defer gpa.free(clean_lock);
        const bad = try lock.auditSource(gpa, "m.hull", v.src);
        const detail = lock.verifyCeiling(&bad, v.seal).?;
        try std.testing.expectEqualStrings("E_CAP_ESCALATION", detail.code);
        try std.testing.expect(Caps.eql(v.esc, detail.escalated));
        try std.testing.expectError(error.E_CAP_ESCALATION, lock.enforceCeiling(&bad, v.seal));
        const bad_seals = [_]lock.PackageSeal{.{ .name = "target", .allowed_caps = v.seal, .modules = &.{bad} }};
        try std.testing.expectError(error.E_CAP_ESCALATION, lock.generateLockfile(gpa, &bad_seals));
        try std.testing.expectError(error.E_CAP_ESCALATION, lock.verifyLockfile(gpa, clean_lock, &bad_seals));
    }

    const m_a = try lock.auditSource(gpa, "a.hull", "hull A[4] { x: [4]u32 }");
    const m_b = try lock.auditSource(gpa, "b.hull", "hull B[4] { y: [4]u32 }");
    const m_c = try lock.auditSource(gpa, "c.hull", "hull C[4] { z: [4]u32 }");
    const m_net = try lock.auditSource(gpa, "a.hull", "wire W { get x \"/x\" -> unit }");
    const ui_seals = [_]lock.PackageSeal{.{ .name = "ui-pkg", .allowed_caps = SEAL_UI, .modules = &.{m_a} }};
    const ui_lock = try lock.generateLockfile(gpa, &ui_seals);
    defer gpa.free(ui_lock);
    const two_lock = try lock.generateLockfile(gpa, &.{.{ .name = "ui-pkg", .allowed_caps = SEAL_UI, .modules = &.{ m_a, m_b } }});
    defer gpa.free(two_lock);
    try std.testing.expectError(error.E_LOCK_MISSING_PACKAGE, lock.verifyLockfile(gpa, ui_lock, &.{.{ .name = "other", .allowed_caps = SEAL_UI, .modules = &.{m_a} }}));
    try std.testing.expectError(error.E_LOCK_MISSING_MODULE, lock.verifyLockfile(gpa, ui_lock, &.{.{ .name = "ui-pkg", .allowed_caps = SEAL_UI, .modules = &.{ m_a, m_b } }}));
    try std.testing.expectError(error.E_LOCK_HASH_MISMATCH, lock.verifyLockfile(gpa, two_lock, &ui_seals));
    try std.testing.expectError(error.E_LOCK_MISSING_MODULE, lock.verifyLockfile(gpa, two_lock, &.{.{ .name = "ui-pkg", .allowed_caps = SEAL_UI, .modules = &.{ m_a, m_c } }}));
    try std.testing.expectError(error.E_CAP_ESCALATION, lock.verifyLockfile(gpa, ui_lock, &.{.{ .name = "ui-pkg", .allowed_caps = SEAL_FULL, .modules = &.{m_net} }}));
    for ([_]struct { needle: []const u8, repl: []const u8, err: lock.LockError }{
        .{ .needle = "\"capabilities\": [\"dom\", \"pure\"]", .repl = "\"capabilities\": [\"dom\", \"net\", \"pure\"]", .err = error.E_CAP_ESCALATION },
        .{ .needle = "\"capabilities\": [\"pure\"]", .repl = "\"capabilities\": [\"net\", \"pure\"]", .err = error.E_CAP_ESCALATION },
        .{ .needle = "\"capabilities\": [\"pure\"]", .repl = "\"capabilities\": [\"dom\", \"pure\"]", .err = error.E_LOCK_HASH_MISMATCH },
    }) |fg| {
        const forged = try replaceFirstAlloc(gpa, ui_lock, fg.needle, fg.repl);
        defer gpa.free(forged);
        try std.testing.expectError(fg.err, lock.verifyLockfile(gpa, forged, &ui_seals));
    }
}

test "M120 stress 4: 30 malformed/duplicate lockfile fuzz cases + 10x fresh-allocator BLAKE3 determinism" {
    const gpa = std.testing.allocator;
    const base_mod = try lock.auditSource(gpa, "a.hull", "hull A[4] { x: [4]u32 }");
    const base_seals = [_]lock.PackageSeal{.{ .name = "pkg-a", .allowed_caps = SEAL_UI, .modules = &.{base_mod} }};
    const valid = try lock.generateLockfile(gpa, &base_seals);
    defer gpa.free(valid);

    const pkg_slice = valid[std.mem.indexOf(u8, valid, "{\n      \"name\"").?..std.mem.lastIndexOf(u8, valid, "    }").? + 5];
    const mod_slice = valid[std.mem.indexOf(u8, valid, "{\n          \"path\"").?..std.mem.lastIndexOf(u8, valid, "        }").? + 9];
    const dup_pkg = try std.fmt.allocPrint(gpa, "{{\"lock_version\":1,\"packages\":[{s},{s}]}}", .{ pkg_slice, pkg_slice });
    defer gpa.free(dup_pkg);
    const dup_mod_pair = try std.fmt.allocPrint(gpa, "{s},{s}", .{ mod_slice, mod_slice });
    defer gpa.free(dup_mod_pair);
    const dup_mod = try replaceFirstAlloc(gpa, valid, mod_slice, dup_mod_pair);
    defer gpa.free(dup_mod);
    const trail_junk = try std.mem.concat(gpa, u8, &.{ valid, "TRAILING" });
    defer gpa.free(trail_junk);

    const mut_specs = [_][2][]const u8{
        .{ "[\"dom\", \"pure\"]", "[\"dom\", \"root\"]" }, .{ "[\"pure\"]", "[\"exec\"]" },
        .{ "[\"dom\", \"pure\"]", "[\"pure\", \"pure\"]" }, .{ "[\"pure\"]", "[\"dom\", \"dom\"]" },
        .{ "\"hull_bytes\": ", "\"hull_bytes\": -" }, .{ "\"hull_bytes\": ", "\"hull_bytes\": 999999999999999999999" },
        .{ "\"pkg-a\"", "\"pkg\x00a\"" },
    };
    for (mut_specs) |ms| {
        const m = try replaceFirstAlloc(gpa, valid, ms[0], ms[1]);
        defer gpa.free(m);
        try std.testing.expectError(error.E_LOCK_MALFORMED, lock.verifyLockfile(gpa, m, &base_seals));
    }

    const static_fuzz = [_]struct { input: []const u8, err: lock.LockError }{
        .{ .input = "", .err = error.E_LOCK_MALFORMED }, .{ .input = "   \n\t ", .err = error.E_LOCK_MALFORMED },
        .{ .input = "not-json", .err = error.E_LOCK_MALFORMED }, .{ .input = "null", .err = error.E_LOCK_MALFORMED },
        .{ .input = "[]", .err = error.E_LOCK_MALFORMED }, .{ .input = "{}", .err = error.E_LOCK_MALFORMED },
        .{ .input = "{\"lock_version\":0,\"packages\":[]}", .err = error.E_LOCK_MALFORMED }, .{ .input = "{\"lock_version\":2,\"packages\":[]}", .err = error.E_LOCK_MALFORMED },
        .{ .input = "{\"lock_version\":-1,\"packages\":[]}", .err = error.E_LOCK_MALFORMED }, .{ .input = "{\"lock_version\":\"v1\",\"packages\":[]}", .err = error.E_LOCK_MALFORMED },
        .{ .input = "{\"lock_version\":1}", .err = error.E_LOCK_MALFORMED }, .{ .input = "{\"lock_version\":1,\"packages\":null}", .err = error.E_LOCK_MALFORMED },
        .{ .input = "{\"lock_version\":1,\"packages\":[],\"evil\":1}", .err = error.E_LOCK_MALFORMED }, .{ .input = "{\"lock_version\":1,\"lock_version\":1,\"packages\":[]}", .err = error.E_LOCK_MALFORMED },
        .{ .input = valid[0 .. valid.len / 10], .err = error.E_LOCK_MALFORMED }, .{ .input = valid[0 .. valid.len / 4], .err = error.E_LOCK_MALFORMED },
        .{ .input = valid[0 .. valid.len / 2], .err = error.E_LOCK_MALFORMED }, .{ .input = valid[0 .. (valid.len * 3) / 4], .err = error.E_LOCK_MALFORMED },
        .{ .input = valid[0 .. valid.len - 3], .err = error.E_LOCK_MALFORMED }, .{ .input = trail_junk, .err = error.E_LOCK_MALFORMED },
        .{ .input = dup_pkg, .err = error.E_LOCK_MALFORMED }, .{ .input = dup_mod, .err = error.E_LOCK_MALFORMED },
        .{ .input = "{\"lock_version\":1,\"packages\":[]}", .err = error.E_LOCK_MISSING_PACKAGE },
    };
    try std.testing.expectEqual(@as(usize, 30), mut_specs.len + static_fuzz.len);
    for (static_fuzz) |fc| try std.testing.expectError(fc.err, lock.verifyLockfile(gpa, fc.input, &base_seals));

    var baseline_digest: [32]u8 = undefined;
    for ([_]usize{ 1, 2, 3, 4, 6, 7, 8, 9, 11, 13 }, 0..) |stride, run| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        errdefer _ = iter_dbg.deinit();
        {
            const iter_gpa = iter_dbg.allocator();
            var corpus = try StressCorpus.init(iter_gpa, stride, run * 3 + 1);
            defer corpus.deinit(iter_gpa);
            const iter_seals = corpus.seals();
            const lock_json = try lock.generateLockfile(iter_gpa, &iter_seals);
            defer iter_gpa.free(lock_json);
            try lock.verifyLockfile(iter_gpa, lock_json, &iter_seals);
            var digest: [32]u8 = undefined;
            std.crypto.hash.Blake3.hash(lock_json, &digest, .{});
            if (run == 0) baseline_digest = digest else try std.testing.expectEqualSlices(u8, &baseline_digest, &digest);
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
    try std.testing.expectEqualStrings("5fa94745b565f6367141c73a6076993d08e230934800042698fb328d5b911321", &lock.lockfile.hexEncode32(baseline_digest));
}
