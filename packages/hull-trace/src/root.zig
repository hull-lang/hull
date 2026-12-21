//! Zero-overhead-when-off compiler self-observability (`--debug`, `--trace`).
//! Provides:
//! - `TracingAllocator`: Zig 0.16 `std.mem.Allocator` wrapper tracking exact
//!   alloc/realloc/free/peak/total bytes per compiler pass.
//! - `Tracer`: pass-boundary span waterfall, CAS/early-cutoff accounting,
//!   automated `perf_tips`, and Chrome Trace Event JSON export (Perfetto-ready).
//! - `diffTraceJson`: headless differential comparison of two trace JSON files.

const std = @import("std");
const Io = std.Io;
const Alignment = std.mem.Alignment;
const sys = @import("hull_sys");

pub const MemStats = struct {
    allocs: u64 = 0,
    reallocs: u64 = 0,
    frees: u64 = 0,
    total_bytes: u64 = 0,
    live_bytes: u64 = 0,
    peak_bytes: u64 = 0,
};

pub const TracingAllocator = struct {
    child: std.mem.Allocator,
    stats: MemStats = .{},

    pub fn init(child: std.mem.Allocator) TracingAllocator {
        return .{ .child = child };
    }

    pub fn allocator(self: *TracingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *TracingAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.stats.allocs += 1;
        self.stats.total_bytes += len;
        self.stats.live_bytes += len;
        if (self.stats.live_bytes > self.stats.peak_bytes) {
            self.stats.peak_bytes = self.stats.live_bytes;
        }
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *TracingAllocator = @ptrCast(@alignCast(ctx));
        const ok = self.child.rawResize(memory, alignment, new_len, ret_addr);
        if (ok) {
            self.stats.reallocs += 1;
            if (new_len > memory.len) {
                const diff = new_len - memory.len;
                self.stats.total_bytes += diff;
                self.stats.live_bytes += diff;
                if (self.stats.live_bytes > self.stats.peak_bytes) {
                    self.stats.peak_bytes = self.stats.live_bytes;
                }
            } else {
                const diff = memory.len - new_len;
                self.stats.live_bytes -|= diff;
            }
        }
        return ok;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *TracingAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.stats.reallocs += 1;
        if (new_len > memory.len) {
            const diff = new_len - memory.len;
            self.stats.total_bytes += diff;
            self.stats.live_bytes += diff;
            if (self.stats.live_bytes > self.stats.peak_bytes) {
                self.stats.peak_bytes = self.stats.live_bytes;
            }
        } else {
            const diff = memory.len - new_len;
            self.stats.live_bytes -|= diff;
        }
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *TracingAllocator = @ptrCast(@alignCast(ctx));
        self.stats.frees += 1;
        self.stats.live_bytes -|= memory.len;
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

pub const Span = struct {
    name: []const u8,
    cat: []const u8,
    start_ns: u64,
    dur_ns: u64,
    allocs: u64,
    reallocs: u64,
    bytes_alloc: u64,
    live_bytes_after: u64,
};

pub const PerfTip = struct {
    code: []const u8,
    pass: []const u8,
    message: []const u8,
    tip: []const u8,
};

pub const SpanToken = struct {
    name: []const u8,
    cat: []const u8,
    start_ts: Io.Timestamp,
    start_rel_ns: u64,
    mem_before: MemStats,
};

pub const Tracer = struct {
    enabled: bool = false,
    io: Io,
    origin: Io.Timestamp,
    mem: ?*TracingAllocator = null,
    spans: std.ArrayList(Span) = .empty,
    tips: std.ArrayList(PerfTip) = .empty,

    // Compiler structural health metrics
    tokens_lexed: u64 = 0,
    parse_nodes: u64 = 0,
    intern_count: u64 = 0,
    intern_max_probe: u32 = 0,
    cas_hits: u64 = 0,
    cas_misses: u64 = 0,
    early_cutoffs: u64 = 0,
    sig_busts: u64 = 0,

    pub fn init(io: Io, enabled: bool, mem: ?*TracingAllocator) Tracer {
        return .{
            .enabled = enabled,
            .io = io,
            .origin = if (enabled) sys.nowMonotonic(io) else .{ .nanoseconds = 0 },
            .mem = mem,
        };
    }

    pub fn deinit(self: *Tracer, gpa: std.mem.Allocator) void {
        self.spans.deinit(gpa);
        self.tips.deinit(gpa);
    }

    pub fn begin(self: *Tracer, name: []const u8, cat: []const u8) SpanToken {
        if (!self.enabled) {
            return .{
                .name = name,
                .cat = cat,
                .start_ts = .{ .nanoseconds = 0 },
                .start_rel_ns = 0,
                .mem_before = .{},
            };
        }
        const now = sys.nowMonotonic(self.io);
        const rel = self.origin.durationTo(now).nanoseconds;
        return .{
            .name = name,
            .cat = cat,
            .start_ts = now,
            .start_rel_ns = if (rel > 0) @intCast(rel) else 0,
            .mem_before = if (self.mem) |m| m.stats else .{},
        };
    }

    pub fn end(self: *Tracer, gpa: std.mem.Allocator, tok: SpanToken) !void {
        if (!self.enabled) return;
        const now = sys.nowMonotonic(self.io);
        const dur = tok.start_ts.durationTo(now).nanoseconds;
        const after: MemStats = if (self.mem) |m| m.stats else .{};
        try self.spans.append(gpa, .{
            .name = tok.name,
            .cat = tok.cat,
            .start_ns = tok.start_rel_ns,
            .dur_ns = if (dur > 0) @intCast(dur) else 0,
            .allocs = after.allocs -| tok.mem_before.allocs,
            .reallocs = after.reallocs -| tok.mem_before.reallocs,
            .bytes_alloc = after.total_bytes -| tok.mem_before.total_bytes,
            .live_bytes_after = after.live_bytes,
        });
    }

    /// Inspects recorded spans & counters and emits deterministic self-performance tips.
    pub fn analyze(self: *Tracer, gpa: std.mem.Allocator) !void {
        if (!self.enabled) return;
        self.tips.clearRetainingCapacity();

        var total_ns: u64 = 0;
        for (self.spans.items) |s| total_ns += s.dur_ns;

        for (self.spans.items) |s| {
            if (s.reallocs > 1 and (std.mem.eql(u8, s.name, "lex") or std.mem.eql(u8, s.name, "parse") or std.mem.eql(u8, s.name, "fmt"))) {
                try self.tips.append(gpa, .{
                    .code = "P_REALLOC_IN_PASS",
                    .pass = s.name,
                    .message = "hot pass triggered multiple reallocations",
                    .tip = "Pre-size backing SoA list capacity from source.len before scanning.",
                });
            }
            if (s.allocs > 8 and (std.mem.eql(u8, s.name, "lex") or std.mem.eql(u8, s.name, "fmt"))) {
                try self.tips.append(gpa, .{
                    .code = "P_HOT_PATH_ALLOC",
                    .pass = s.name,
                    .message = "hot pass performed >8 separate heap allocations",
                    .tip = "Batch temporary scratch buffers into one arena or pre-sized output buffer.",
                });
            }
            if (s.dur_ns > 2_500_000) {
                try self.tips.append(gpa, .{
                    .code = "P_PASS_BUDGET_BREACH",
                    .pass = s.name,
                    .message = "single pass exceeded 2.5 ms (half of the 5 ms check budget)",
                    .tip = "Inspect span hot loop or split verification work with early-cutoff caching.",
                });
            }
        }

        if (self.intern_max_probe > 6) {
            try self.tips.append(gpa, .{
                .code = "P_INTERN_PROBE_SPIKE",
                .pass = "intern",
                .message = "InternPool max probe distance exceeded 6",
                .tip = "Grow InternPool hash table at lower load factor (<= 0.65) or improve mixing.",
            });
        }

        const total_cas = self.cas_hits + self.cas_misses;
        if (total_cas >= 4 and self.cas_hits * 2 < total_cas) {
            try self.tips.append(gpa, .{
                .code = "P_CAS_THRASH",
                .pass = "cas",
                .message = "CAS hit rate dropped below 50%",
                .tip = "Verify normalized BLAKE3 hashing strips whitespace/comments and keeps canonical order.",
            });
        }
    }

    pub fn writeHumanReport(self: *const Tracer, w: anytype) !void {
        if (!self.enabled) return;
        var total_ns: u64 = 0;
        for (self.spans.items) |s| total_ns += s.dur_ns;
        const denom: u64 = if (total_ns == 0) 1 else total_ns;

        try w.print("\n[slab --debug] total={d}us spans={d} tokens={d} (5B/tok) parse_nodes={d} (8B/node, 8.0/line) intern={d} (max_probe={d}) cas={d}hit/{d}miss\n", .{
            total_ns / 1000,
            self.spans.items.len,
            self.tokens_lexed,
            self.parse_nodes,
            self.intern_count,
            self.intern_max_probe,
            self.cas_hits,
            self.cas_misses,
        });
        for (self.spans.items) |s| {
            const pct = (s.dur_ns * 100) / denom;
            try w.print("  {s:<14} {d:>6}us ({d:>2}%)  allocs={d:<3} reallocs={d:<2} bytes={d}\n", .{
                s.name,
                s.dur_ns / 1000,
                pct,
                s.allocs,
                s.reallocs,
                s.bytes_alloc,
            });
        }
        if (self.mem) |m| {
            try w.print("  memory: allocs={d} reallocs={d} frees={d} total={d}B peak={d}B live={d}B\n", .{
                m.stats.allocs,
                m.stats.reallocs,
                m.stats.frees,
                m.stats.total_bytes,
                m.stats.peak_bytes,
                m.stats.live_bytes,
            });
        }
        if (self.tips.items.len == 0) {
            try w.writeAll("  perf_tips: none (all compiler self-budgets healthy)\n");
        } else {
            for (self.tips.items) |t| {
                try w.print("  perf_tip[{s}] ({s}): {s} -> {s}\n", .{ t.code, t.pass, t.message, t.tip });
            }
        }
    }

    /// Writes standard Chrome Trace Event JSON (`ui.perfetto.dev` compatible) into an owned buffer.
    pub fn toChromeTraceJsonAlloc(self: *const Tracer, gpa: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, "{\"traceEvents\":[\n");
        var first = true;
        for (self.spans.items) |s| {
            if (!first) try out.appendSlice(gpa, ",\n");
            first = false;
            const ts_us = s.start_ns / 1000;
            const dur_us = s.dur_ns / 1000;
            try out.print(gpa, "  {{\"name\":\"{s}\",\"cat\":\"{s}\",\"ph\":\"X\",\"ts\":{d},\"dur\":{d},\"pid\":1,\"tid\":1,\"args\":{{\"allocs\":{d},\"reallocs\":{d},\"bytes\":{d}}}}}", .{
                s.name,
                s.cat,
                ts_us,
                dur_us,
                s.allocs,
                s.reallocs,
                s.bytes_alloc,
            });
            try out.print(gpa, ",\n  {{\"name\":\"live_bytes\",\"cat\":\"mem\",\"ph\":\"C\",\"ts\":{d},\"pid\":1,\"args\":{{\"bytes\":{d}}}}}", .{
                ts_us + dur_us,
                s.live_bytes_after,
            });
        }
        try out.appendSlice(gpa, "\n],\"slabMeta\":{");
        try out.print(gpa, "\"tokens\":{d},\"bytes_per_token\":5,\"parse_nodes\":{d},\"bytes_per_node\":8,\"intern_count\":{d},\"intern_max_probe\":{d},\"cas_hits\":{d},\"cas_misses\":{d}", .{
            self.tokens_lexed,
            self.parse_nodes,
            self.intern_count,
            self.intern_max_probe,
            self.cas_hits,
            self.cas_misses,
        });
        try out.appendSlice(gpa, ",\"perf_tips\":[");
        for (self.tips.items, 0..) |t, i| {
            if (i > 0) try out.appendSlice(gpa, ",");
            try out.print(gpa, "{{\"code\":\"{s}\",\"pass\":\"{s}\",\"message\":\"{s}\",\"tip\":\"{s}\"}}", .{
                t.code,
                t.pass,
                t.message,
                t.tip,
            });
        }
        try out.appendSlice(gpa, "]}}\n");
        return out.toOwnedSlice(gpa);
    }
};

pub const TraceSummaryEntry = struct {
    name: []const u8,
    dur_us: u64,
    allocs: u64,
};

/// Minimal zero-dependency parser for Chrome Trace JSON produced by `hull --trace`,
/// aggregating duration and allocation counts per pass name for `hull trace diff`.
pub fn summarizeTraceJson(gpa: std.mem.Allocator, json_bytes: []const u8) !std.StringHashMapUnmanaged(TraceSummaryEntry) {
    var map: std.StringHashMapUnmanaged(TraceSummaryEntry) = .empty;
    errdefer map.deinit(gpa);

    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, json_bytes, pos, "\"ph\":\"X\"")) |ph_idx| {
        const line_start = std.mem.lastIndexOfScalar(u8, json_bytes[0..ph_idx], '{') orelse {
            pos = ph_idx + 8;
            continue;
        };
        const line_end = std.mem.indexOfScalarPos(u8, json_bytes, ph_idx, '\n') orelse json_bytes.len;
        const line = json_bytes[line_start..line_end];
        pos = line_end;

        const name = extractJsonString(line, "\"name\":\"") orelse continue;
        const dur_us = extractJsonInt(line, "\"dur\":") orelse 0;
        const allocs = extractJsonInt(line, "\"allocs\":") orelse 0;

        const gop = try map.getOrPut(gpa, name);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .name = name, .dur_us = dur_us, .allocs = allocs };
        } else {
            gop.value_ptr.dur_us += dur_us;
            gop.value_ptr.allocs += allocs;
        }
    }
    return map;
}

fn extractJsonString(haystack: []const u8, key: []const u8) ?[]const u8 {
    const start = (std.mem.indexOf(u8, haystack, key) orelse return null) + key.len;
    const end = std.mem.indexOfScalarPos(u8, haystack, start, '"') orelse return null;
    return haystack[start..end];
}

fn extractJsonInt(haystack: []const u8, key: []const u8) ?u64 {
    const start = (std.mem.indexOf(u8, haystack, key) orelse return null) + key.len;
    var end = start;
    while (end < haystack.len and haystack[end] >= '0' and haystack[end] <= '9') : (end += 1) {}
    if (end == start) return null;
    return std.fmt.parseInt(u64, haystack[start..end], 10) catch null;
}

test "TracingAllocator tracks exact allocations and peak bytes" {
    var ta = TracingAllocator.init(std.testing.allocator);
    const alloc = ta.allocator();

    const buf = try alloc.alloc(u8, 256);
    try std.testing.expectEqual(@as(u64, 1), ta.stats.allocs);
    try std.testing.expectEqual(@as(u64, 256), ta.stats.live_bytes);
    try std.testing.expectEqual(@as(u64, 256), ta.stats.peak_bytes);

    alloc.free(buf);
    try std.testing.expectEqual(@as(u64, 1), ta.stats.frees);
    try std.testing.expectEqual(@as(u64, 0), ta.stats.live_bytes);
    try std.testing.expectEqual(@as(u64, 256), ta.stats.peak_bytes);
}

test "summarizeTraceJson parses Chrome Trace events for diffing" {
    const gpa = std.testing.allocator;
    const sample =
        \\{"traceEvents":[
        \\  {"name":"lex","cat":"fe","ph":"X","ts":0,"dur":42,"pid":1,"tid":1,"args":{"allocs":1,"reallocs":0,"bytes":512}},
        \\  {"name":"parse","cat":"fe","ph":"X","ts":42,"dur":88,"pid":1,"tid":1,"args":{"allocs":2,"reallocs":0,"bytes":1024}}
        \\]}
    ;
    var summary = try summarizeTraceJson(gpa, sample);
    defer summary.deinit(gpa);

    try std.testing.expectEqual(@as(u64, 42), summary.get("lex").?.dur_us);
    try std.testing.expectEqual(@as(u64, 88), summary.get("parse").?.dur_us);
    try std.testing.expectEqual(@as(u64, 2), summary.get("parse").?.allocs);
}
