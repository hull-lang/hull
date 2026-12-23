//! Drift-prevention & contract tests for `hull guide`:
//! 1. Byte budgets & registry integrity (overview <= 2.4 KB, per-topic caps, total <= 48 KB).
//! 2. Exact set equality across `CliVerb`/`CLI_VERBS`, `printUsage`, `hull guide`, and `cli.md`.
//! 3. Live in-process `hull fmt` + parse + `hull_verify` + `prover_hook` verification of EVERY
//!    ```hull and ```hull config snippet (failing closed on unknown fence headers).
//! 4. End-to-end execution of the documented overview rollback-check command via `cmd_run`.
//! 5. CLI invocation + strict `std.json.parseFromSlice` verification of `--json` outputs.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const fmt_mod = @import("hull_fmt");
const verify_mod = @import("hull_verify");
const guide_docs = @import("hull_guide_docs");
const cli = @import("main.zig");
const cmd_guide = @import("cmd_guide.zig");
const cmd_run = @import("cmd_run.zig");
const config_loader = @import("config_loader.zig");
const prover_hook = @import("prover_hook.zig");

fn isValidTopicId(id: []const u8) bool {
    if (id.len == 0) return false;
    if (id[0] < 'a' or id[0] > 'z') return false;
    for (id[1..]) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn verbIndex(name: []const u8) ?usize {
    for (cli.CLI_VERBS, 0..) |v, i| {
        if (std.mem.eql(u8, v, name)) return i;
    }
    return null;
}

test "hull guide enforces byte budgets and valid unique topic ids" {
    const gpa = std.testing.allocator;
    const overview = try cmd_guide.buildOverviewAlloc(gpa);
    defer gpa.free(overview);
    try std.testing.expect(overview.len > 200);
    try std.testing.expect(overview.len <= guide_docs.OVERVIEW_BYTE_CAP);

    var total_bytes: usize = overview.len;
    for (guide_docs.TOPICS, 0..) |t, i| {
        try std.testing.expect(isValidTopicId(t.id));
        try std.testing.expect(!std.mem.eql(u8, t.id, "overview"));
        try std.testing.expect(!std.mem.eql(u8, t.id, "list"));
        try std.testing.expect(t.title.len > 0);
        try std.testing.expect(t.summary.len > 0);
        try std.testing.expect(t.body.len > 0);
        try std.testing.expect(t.body.len <= t.max_bytes);
        total_bytes += t.body.len;
        for (guide_docs.TOPICS[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, t.id, other.id));
        }
    }
    try std.testing.expect(total_bytes <= guide_docs.TOTAL_BYTE_CAP);
}

test "CLI_VERBS has exact set equality with printUsage, hull guide overview, and cli.md" {
    const gpa = std.testing.allocator;

    var usage_w: Io.Writer.Allocating = .init(gpa);
    defer usage_w.deinit();
    try cli.printUsage(&usage_w.writer);
    const usage = usage_w.written();

    const overview = try cmd_guide.buildOverviewAlloc(gpa);
    defer gpa.free(overview);

    const cli_topic = cmd_guide.findTopic("cli") orelse return error.MissingCliTopic;

    var seen_usage = [_]bool{false} ** cli.CLI_VERBS.len;
    var usage_lines = std.mem.splitScalar(u8, usage, '\n');
    while (usage_lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "  hull ")) continue;
        const rest = line["  hull ".len..];
        const end = std.mem.indexOfAny(u8, rest, " \t\r") orelse rest.len;
        const verb = rest[0..end];
        const idx = verbIndex(verb) orelse {
            std.debug.print("printUsage verb `{s}` is not in main.CliVerb\n", .{verb});
            return error.UnregisteredCliVerb;
        };
        seen_usage[idx] = true;
    }

    var seen_cli_md = [_]bool{false} ** cli.CLI_VERBS.len;
    var md_lines = std.mem.splitScalar(u8, cli_topic.body, '\n');
    while (md_lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "- `hull ")) continue;
        const rest = line["- `hull ".len..];
        const end = std.mem.indexOfAny(u8, rest, " `\t\r") orelse rest.len;
        const verb = rest[0..end];
        const idx = verbIndex(verb) orelse {
            std.debug.print("docs/guide/cli.md verb `{s}` is not in main.CliVerb\n", .{verb});
            return error.UnknownCliMdVerb;
        };
        seen_cli_md[idx] = true;
    }

    for (cli.CLI_VERBS, 0..) |verb, i| {
        try std.testing.expect(seen_usage[i]);
        try std.testing.expect(seen_cli_md[i]);
        try std.testing.expect(std.mem.indexOf(u8, overview, verb) != null);
    }
}

fn verifyEmbeddedSnippetsInDoc(
    gpa: std.mem.Allocator,
    doc_name: []const u8,
    doc: []const u8,
    hull_count: *usize,
    config_count: *usize,
) !void {
    var pos: usize = 0;
    var idx: usize = 0;
    while (std.mem.indexOfPos(u8, doc, pos, "```hull")) |start| {
        const header_end = std.mem.indexOfScalarPos(u8, doc, start, '\n') orelse break;
        const header = std.mem.trim(u8, doc[start + 3 .. header_end], " \t\r");
        const body_start = header_end + 1;
        const close = std.mem.indexOfPos(u8, doc, body_start, "\n```") orelse return error.UnclosedCodeFence;
        const code = doc[body_start..close];
        pos = close + 4;
        idx += 1;

        if (std.mem.eql(u8, header, "hull ignore")) continue;

        if (std.mem.eql(u8, header, "hull config")) {
            var err_info: config_loader.ConfigErrorInfo = .{};
            defer err_info.deinit(gpa);
            var cfg = config_loader.parseConfigWithError(gpa, code, ".", doc_name, &err_info) catch |err| {
                std.debug.print("guide snippet `{s}` #{d} (.config.hull) failed: {s} ({s})\n", .{
                    doc_name, idx, @errorName(err), err_info.message orelse "",
                });
                return err;
            };
            cfg.deinit(gpa);
            config_count.* += 1;
            continue;
        }

        if (!std.mem.eql(u8, header, "hull")) {
            std.debug.print("guide snippet `{s}` #{d} has unsupported fence header `{s}`\n", .{ doc_name, idx, header });
            return error.UnknownGuideFenceHeader;
        }

        var unit = try syntax.parseUnit(gpa, code);
        defer unit.deinit(gpa);
        if (unit.parse.diagnostics.items.len > 0) {
            for (unit.parse.diagnostics.items) |d| {
                std.debug.print("guide snippet `{s}` #{d} parse [{s}] L{d}: {s}\n", .{ doc_name, idx, d.code, d.line, d.message });
            }
            return error.GuideSnippetParseFailed;
        }

        const formatted = try fmt_mod.format(gpa, code, &unit.tokens);
        defer gpa.free(formatted);
        const trimmed_fmt = std.mem.trimEnd(u8, formatted, "\n");
        if (!std.mem.eql(u8, std.mem.trimEnd(u8, code, "\n"), trimmed_fmt)) {
            std.debug.print("guide snippet `{s}` #{d} is not canonically formatted:\n--- expected ---\n{s}\n--- got ---\n{s}\n", .{
                doc_name, idx, trimmed_fmt, code,
            });
            return error.GuideSnippetUnformatted;
        }

        var vrep = try verify_mod.verifyWithOptions(gpa, code, &unit, .{});
        defer vrep.deinit(gpa);
        if (vrep.diagnostics.items.len > 0) {
            for (vrep.diagnostics.items) |d| {
                std.debug.print("guide snippet `{s}` #{d} verify [{s}] L{d}: {s}\n", .{ doc_name, idx, d.code, d.line, d.message });
            }
            return error.GuideSnippetVerifyFailed;
        }

        var prover_diags: std.ArrayList(syntax.ast.Diagnostic) = .empty;
        defer prover_diags.deinit(gpa);
        var prover_rep = try prover_hook.runProver(gpa, code, &unit, null, &prover_diags);
        defer if (prover_rep) |*pr| pr.deinit(gpa);
        if (prover_diags.items.len > 0) {
            for (prover_diags.items) |d| {
                std.debug.print("guide snippet `{s}` #{d} prover [{s}] L{d}: {s}\n", .{ doc_name, idx, d.code, d.line, d.message });
            }
            return error.GuideSnippetProverFailed;
        }

        hull_count.* += 1;
    }
}

test "every ```hull and ```hull config snippet in hull guide formats, verifies, and proves cleanly" {
    const gpa = std.testing.allocator;
    var hull_count: usize = 0;
    var config_count: usize = 0;

    const overview = try cmd_guide.buildOverviewAlloc(gpa);
    defer gpa.free(overview);
    try verifyEmbeddedSnippetsInDoc(gpa, "overview", overview, &hull_count, &config_count);

    for (guide_docs.TOPICS) |t| {
        try verifyEmbeddedSnippetsInDoc(gpa, t.id, t.body, &hull_count, &config_count);
    }

    try std.testing.expect(hull_count >= 4);
    try std.testing.expect(config_count >= 1);
}

test "overview rollback-check workflow runs cleanly against OVERVIEW_SNIPPET" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".hull/test-guide-overview";
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath, cmd_guide.OVERVIEW_SNIPPET);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try cmd_run.runWasm(
        io,
        gpa,
        &.{ fpath, "--rollback-check=reset:step(0.016):120:16", "--json" },
        &aw.writer,
        null,
    );
    try std.testing.expectEqual(@as(u8, 0), code);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("ok").?.bool);
}

test "hull guide CLI handles overview, list, topics, JSON envelopes, and unknown topics cleanly" {
    const gpa = std.testing.allocator;

    {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_guide.runGuide(gpa, &.{"--json"}, &aw.writer));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("ok").?.bool);
        try std.testing.expectEqualStrings("overview", parsed.value.object.get("topic").?.string);
        try std.testing.expect(parsed.value.object.get("verbs").?.array.items.len == cli.CLI_VERBS.len);
    }

    {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_guide.runGuide(gpa, &.{ "list", "--json" }, &aw.writer));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("ok").?.bool);
        try std.testing.expectEqual(guide_docs.TOPICS.len + 2, parsed.value.object.get("topics").?.array.items.len);
    }

    {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_guide.runGuide(gpa, &.{ "wasm", "--json" }, &aw.writer));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("ok").?.bool);
        try std.testing.expect(std.mem.indexOf(u8, parsed.value.object.get("text").?.string, "hull shake") != null);
    }

    {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 2), try cmd_guide.runGuide(gpa, &.{ "wsm", "--json" }, &aw.writer));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(!parsed.value.object.get("ok").?.bool);
        try std.testing.expectEqualStrings("E_GUIDE_TOPIC", parsed.value.object.get("code").?.string);
        try std.testing.expect(std.mem.indexOf(u8, parsed.value.object.get("error").?.string, "wasm") != null);
    }

    {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_guide.runGuide(gpa, &.{ "--bogus", "--json" }, &aw.writer));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(!parsed.value.object.get("ok").?.bool);
        try std.testing.expectEqualStrings("E_CLI_ARGS", parsed.value.object.get("code").?.string);
    }
}
