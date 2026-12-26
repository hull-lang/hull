//! Offline, version-locked, compile-checked CLI documentation (`hull guide`).
//! Serves a compact cold-start overview (`<= 2.4 KB`), a topic index (`hull guide list`),
//! and embedded topic cards (`hull guide <topic>`) compiled directly into the `hull` binary
//! with zero disk I/O and zero network access.

const std = @import("std");
const guide_docs = @import("hull_guide_docs");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const json_out = @import("json_out.zig");

pub const OVERVIEW_SNIPPET: []const u8 =
    \\@budget(hull_kb: 16, tables: 1)
    \\
    \\hull Particles[256] {
    \\  x: [256]f32
    \\  vx: [256]f32
    \\}
    \\
    \\@shared
    \\fn damp(v: f32, dt: f32) -> f32 {
    \\  return v * clamp(1.0 - dt * 0.5, 0.0, 1.0)
    \\}
    \\
    \\pub action reset(p: mut Particles) effects pure {
    \\  for i in 0..p.cap {
    \\    p.x[i] = 0.0
    \\    p.vx[i] = 1.0
    \\  }
    \\}
    \\
    \\pub action step(p: mut Particles, dt: f32) effects pure {
    \\  for i in 0..p.cap {
    \\    p.vx[i] = damp(p.vx[i], dt)
    \\    p.x[i] += p.vx[i] * dt
    \\  }
    \\}
;

pub fn buildOverviewAlloc(gpa: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    try buf.appendSlice(gpa,
        \\Hull guide — deterministic SoA, Wasm 2.0/SIMD128 & WebGPU compiler
        \\
        \\Minimal module (`sim.hull`):
        \\```hull
        \\
    );
    try buf.appendSlice(gpa, OVERVIEW_SNIPPET);
    try buf.appendSlice(gpa,
        \\
        \\```
        \\
        \\Core laws:
        \\  1. Syntax: no `<...>` generics (`Handle(T)`, `[N]T`, `?T`); `and`/`or`/`not`; `{ ... }` braces; no `;` or ternaries.
        \\  2. Memory: flat SoA `hull Name[Cap, reject|ring|lru|drop_newest]`; `@ephemeral hull` skips `hull_slab_hash()`; `gpu hull` is VRAM-only.
        \\  3. Shared & GPU: `@shared fn` runs in Wasm + WGSL; `@compute(64)` emits Wasm + `compute.wgsl`; `@vertex`/`@fragment` + `uniform hull` emit `render.wgsl`.
        \\  4. Safety: `enum` + exhaustive `match` (no bool soup); `.config.hull` enforces `packages`, `layers`, and `capacities`.
        \\  5. Wasm & Host: `--target=wasm` emits `HULL_LAYOUT`, `prog.simd`, `structs.wgsl`; prune via `--keep` / `hull shake` / `pruneWasm()`.
        \\
        \\Workflow:
        \\  hull fmt --write sim.hull && hull check --budget sim.hull && hull test sim.hull
        \\  hull build sim.hull --target=wasm --format=esm --out=dist
        \\  hull run sim.hull --rollback-check="reset:step(0.016):120:16" --json
        \\  hull check --wgsl --json shader.wgsl && hull vqa --json f0.png f1.png
        \\
        \\More: `hull guide list` | `hull guide <topic>` (
    );
    for (guide_docs.TOPICS, 0..) |t, i| {
        if (i > 0) try buf.appendSlice(gpa, ", ");
        try buf.appendSlice(gpa, t.id);
    }
    try buf.appendSlice(gpa, ")\n");
    try buf.print(gpa, "Verbs ({d}): ", .{cli.CLI_VERBS.len});
    for (cli.CLI_VERBS, 0..) |verb, i| {
        if (i > 0) try buf.append(gpa, ',');
        try buf.appendSlice(gpa, verb);
    }
    try buf.append(gpa, '\n');

    return buf.toOwnedSlice(gpa);
}

pub fn buildListTextAlloc(gpa: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    try buf.appendSlice(gpa,
        \\Hull guide topics (`hull guide <topic>`, add `--json` for structured output):
        \\
        \\  overview   Compact cold-start card: minimal module, core laws, workflow, live verbs
        \\  list       List all embedded offline guide topics
        \\
    );
    for (guide_docs.TOPICS) |t| {
        try buf.print(gpa, "  {s}", .{t.id});
        const pad = if (t.id.len < 11) 11 - t.id.len else 1;
        for (0..pad) |_| try buf.append(gpa, ' ');
        try buf.print(gpa, "{s} ({d} B)\n", .{ t.summary, t.body.len });
    }
    return buf.toOwnedSlice(gpa);
}

pub fn findTopic(id: []const u8) ?guide_docs.Topic {
    for (guide_docs.TOPICS) |t| {
        if (std.mem.eql(u8, t.id, id)) return t;
    }
    return null;
}

fn isSubsequence(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return false;
    var i: usize = 0;
    for (haystack) |c| {
        if (i < needle.len and std.ascii.toLower(c) == std.ascii.toLower(needle[i])) {
            i += 1;
        }
    }
    return i == needle.len;
}

fn suggestTopic(query: []const u8) ?[]const u8 {
    if (isSubsequence("overview", query) or std.mem.startsWith(u8, "overview", query)) return "overview";
    if (isSubsequence("list", query) or std.mem.startsWith(u8, "list", query)) return "list";
    for (guide_docs.TOPICS) |t| {
        if (std.mem.startsWith(u8, t.id, query)) return t.id;
    }
    for (guide_docs.TOPICS) |t| {
        if (isSubsequence(t.id, query)) return t.id;
    }
    return null;
}

pub fn runGuide(gpa: std.mem.Allocator, raw_args: []const []const u8, stdout: anytype) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .guide);
        return 0;
    }
    const json_mode = json_out.hasFlag(raw_args, "--json");
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{})) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, json_mode, flag, "guide");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var topic_arg: ?[]const u8 = null;

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(
                stdout,
                json_mode,
                "E_CLI_ARGS",
                "",
                1,
                1,
                "unknown flag for `hull guide`",
                "Use `hull guide [overview|list|<topic>] [--json]`.",
            );
            return 1;
        }
        if (topic_arg != null) {
            try json_out.writeCliError(
                stdout,
                json_mode,
                "E_CLI_ARGS",
                "",
                1,
                1,
                "`hull guide` accepts at most one topic name",
                "Run `hull guide list` to see available topics.",
            );
            return 1;
        }
        topic_arg = a;
    }

    const topic = topic_arg orelse "overview";

    if (std.mem.eql(u8, topic, "overview")) {
        const text = try buildOverviewAlloc(gpa);
        defer gpa.free(text);
        if (json_mode) {
            try stdout.writeAll("{\"ok\":true,\"topic\":\"overview\",\"bytes\":");
            try stdout.print("{d},\"verbs\":[", .{text.len});
            for (cli.CLI_VERBS, 0..) |v, i| {
                if (i > 0) try stdout.writeByte(',');
                try json_out.writeJsonStr(stdout, v);
            }
            try stdout.writeAll("],\"text\":");
            try json_out.writeJsonStr(stdout, text);
            try stdout.writeAll("}\n");
        } else {
            try stdout.writeAll(text);
        }
        return 0;
    }

    if (std.mem.eql(u8, topic, "list")) {
        const text = try buildListTextAlloc(gpa);
        defer gpa.free(text);
        if (json_mode) {
            try stdout.writeAll("{\"ok\":true,\"topic\":\"list\",\"topics\":[");
            try stdout.writeAll("{\"id\":\"overview\",\"title\":\"Hull Guide\",\"summary\":\"Compact cold-start overview\"},");
            try stdout.writeAll("{\"id\":\"list\",\"title\":\"Topic Index\",\"summary\":\"List all offline guide topics\"}");
            for (guide_docs.TOPICS) |t| {
                try stdout.writeAll(",{\"id\":");
                try json_out.writeJsonStr(stdout, t.id);
                try stdout.writeAll(",\"title\":");
                try json_out.writeJsonStr(stdout, t.title);
                try stdout.writeAll(",\"summary\":");
                try json_out.writeJsonStr(stdout, t.summary);
                try stdout.print(",\"bytes\":{d},\"max_bytes\":{d}}}", .{ t.body.len, t.max_bytes });
            }
            try stdout.writeAll("],\"text\":");
            try json_out.writeJsonStr(stdout, text);
            try stdout.writeAll("}\n");
        } else {
            try stdout.writeAll(text);
        }
        return 0;
    }

    if (findTopic(topic)) |t| {
        if (json_mode) {
            try stdout.writeAll("{\"ok\":true,\"topic\":");
            try json_out.writeJsonStr(stdout, t.id);
            try stdout.writeAll(",\"title\":");
            try json_out.writeJsonStr(stdout, t.title);
            try stdout.print(",\"bytes\":{d},\"text\":", .{t.body.len});
            try json_out.writeJsonStr(stdout, t.body);
            try stdout.writeAll("}\n");
        } else {
            try stdout.writeAll(t.body);
        }
        return 0;
    }

    const suggestion = suggestTopic(topic);
    if (json_mode) {
        try stdout.writeAll("{\"ok\":false,\"code\":\"E_GUIDE_TOPIC\",\"error\":");
        var err_buf: std.ArrayList(u8) = .empty;
        defer err_buf.deinit(gpa);
        try err_buf.print(gpa, "unknown guide topic `{s}`", .{topic});
        if (suggestion) |s| try err_buf.print(gpa, "; did you mean `{s}`?", .{s});
        try json_out.writeJsonStr(stdout, err_buf.items);
        try stdout.writeAll(",\"available\":[\"overview\",\"list\"");
        for (guide_docs.TOPICS) |t| {
            try stdout.writeByte(',');
            try json_out.writeJsonStr(stdout, t.id);
        }
        try stdout.writeAll("]}\n");
    } else {
        try stdout.print("error[E_GUIDE_TOPIC]: unknown guide topic `{s}`", .{topic});
        if (suggestion) |s| try stdout.print(" (did you mean `{s}`?)", .{s});
        try stdout.writeAll("\nAvailable topics: overview, list");
        for (guide_docs.TOPICS) |t| try stdout.print(", {s}", .{t.id});
        try stdout.writeAll("\n");
    }
    return 2;
}
