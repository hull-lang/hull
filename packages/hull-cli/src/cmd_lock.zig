//! CLI subcommand: `hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>`.
//! Generates or verifies capability-sealed `hull.lock` supply-chain manifests using `hull-lock`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const lock_mod = @import("hull_lock");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");

pub const SEAL_FULL = lock_mod.Capabilities{
    .uses_pure = true,
    .uses_dom = true,
    .uses_gpu = true,
    .uses_net = true,
    .uses_persist = true,
    .uses_hitch = true,
};

pub fn parseSeal(val: []const u8) ?lock_mod.Capabilities {
    if (std.mem.eql(u8, val, "pure")) return lock_mod.SEAL_PURE;
    if (std.mem.eql(u8, val, "ui")) return lock_mod.SEAL_UI;
    if (std.mem.eql(u8, val, "charts")) return lock_mod.SEAL_CHARTS;
    if (std.mem.eql(u8, val, "full")) return SEAL_FULL;
    return null;
}

pub fn runLock(
    io: Io,
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .lock);
        return 0;
    }
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{ "--seal", "--pkg", "--out" })) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, false, flag, "lock");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var check_mode = false;
    var pkg_name: []const u8 = "workspace";
    var out_path: []const u8 = "hull.lock";
    var ceiling: lock_mod.Capabilities = SEAL_FULL;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a)) continue;
        if (std.mem.eql(u8, a, "--check")) {
            check_mode = true;
        } else if (std.mem.startsWith(u8, a, "--pkg=")) {
            pkg_name = a["--pkg=".len..];
        } else if (std.mem.startsWith(u8, a, "--out=")) {
            out_path = a["--out=".len..];
        } else if (std.mem.startsWith(u8, a, "--seal=")) {
            const val = a["--seal=".len..];
            ceiling = parseSeal(val) orelse {
                try stdout.print("error[E_CLI_ARGS]: unknown --seal=`{s}` (expected `pure`, `ui`, `charts`, or `full`)\n", .{val});
                return 1;
            };
        } else {
            try files.append(gpa, a);
        }
    }

    if (files.items.len == 0) {
        try stdout.writeAll("error[E_CLI_ARGS]: `hull lock` requires at least one `.hull` file\n");
        return 1;
    }

    const t0 = sys.nowMonotonic(io);
    const tok = if (tracer) |tr| tr.begin("lock_audit", "fe") else undefined;

    var audits: std.ArrayList(lock_mod.ModuleAudit) = .empty;
    defer audits.deinit(gpa);

    for (files.items) |f| {
        const src = sys.readFileAlloc(io, gpa, f) catch |err| {
            try stdout.print("error[E_IO] {s}: {s}\n", .{ f, @errorName(err) });
            return 1;
        };
        defer gpa.free(src);

        var norm_f = f;
        while (std.mem.startsWith(u8, norm_f, "./")) norm_f = norm_f[2..];
        const audit = try lock_mod.auditSource(gpa, norm_f, src);
        if (lock_mod.verifyCeiling(&audit, ceiling)) |esc| {
            try stdout.print(
                "error[{s}] {s}: capability escalation outside `{s}` ceiling (net={}, gpu={}, persist={}, hitch={})\n",
                .{ esc.code, f, pkg_name, esc.escalated.uses_net, esc.escalated.uses_gpu, esc.escalated.uses_persist, esc.escalated.uses_hitch },
            );
            return 1;
        }
        try audits.append(gpa, audit);
    }

    const seals = [_]lock_mod.PackageSeal{.{
        .name = pkg_name,
        .version = "0.1.0",
        .allowed_caps = ceiling,
        .modules = audits.items,
    }};

    if (check_mode) {
        const existing = sys.readFileAlloc(io, gpa, out_path) catch |err| {
            try stdout.print("error[E_LOCK_MISSING] {s}: {s}\n", .{ out_path, @errorName(err) });
            return 1;
        };
        defer gpa.free(existing);

        lock_mod.verifyLockfile(gpa, existing, &seals) catch |err| {
            try stdout.print("error[{s}] {s}: lockfile verification failed\n", .{ @errorName(err), out_path });
            return 1;
        };
        if (tracer) |tr| try tr.end(gpa, tok);
        const elapsed_us = sys.elapsedUs(io, t0);
        try stdout.print("lock verified {s} ({d} modules, pkg={s}, {d} us)\n", .{ out_path, audits.items.len, pkg_name, elapsed_us });
        return 0;
    }

    const lock_json = try lock_mod.generateLockfile(gpa, &seals);
    defer gpa.free(lock_json);
    try sys.writeFile(io, out_path, lock_json);
    if (tracer) |tr| try tr.end(gpa, tok);
    const elapsed_us = sys.elapsedUs(io, t0);
    try stdout.print("sealed {s} ({d} modules, pkg={s}, {d}B, {d} us)\n", .{ out_path, audits.items.len, pkg_name, lock_json.len, elapsed_us });
    return 0;
}
