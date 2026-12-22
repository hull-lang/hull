//! Live Node ESM tests for the resources that the emitted network runtime (`net_js.zig`)
//! holds: sockets, reconnect timers, and the per-key freshness map of a `query`.

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

const SOURCE =
    \\hull Rows[8, lru] { id: [8]u32 }
    \\wire Api {
    \\  base_url: "/api"
    \\  get list "/rows/:page" (page: u32) -> [8]Rows @idempotent
    \\  ws events "/ws" -> RowEvent
    \\}
    \\query RowsQ(page: u32) from Api.list -> Rows { @stale(1s) }
    \\stream RowEvents from Api.events -> Rows { decode: RowEvent @reconnect(500ms) }
    \\view App(t: Rows) { @dom Stack(label: "Rows", role: Main) {} }
;

const PRELUDE =
    \\import assert from 'node:assert/strict';
    \\const sockets = [], timers = new Map();
    \\let nextTimer = 1, now = 1000;
    \\const open = () => sockets.filter(s => s.live).length;
    \\Date.now = () => now;
    \\globalThis.setTimeout = f => { timers.set(nextTimer, f); return nextTimer++; };
    \\globalThis.clearTimeout = id => { timers.delete(id); };
    \\globalThis.WebSocket = class {
    \\  constructor() { this.live = true; sockets.push(this); }
    \\  close() { this.live = false; }
    \\  drop() { this.live = false; this.onclose?.(); }
    \\};
    \\globalThis.fetch = async () => ({ ok: true, json: async () => [] });
;

fn run(tail: []const u8) !void {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var bundle = try web.emitWebBundleOpts(gpa, SOURCE, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);
    try hot.evalJsWithNode(gpa, PRELUDE, bundle.js, tail);
}

test "stream close during the reconnect delay cancels the reconnect" {
    try run(
        \\const st = STREAMS.RowEvents;
        \\st.connect();
        \\sockets[0].drop();
        \\assert.equal(timers.size, 1);
        \\st.close();
        \\assert.equal(timers.size, 0);
        \\assert.equal(open(), 0);
    );
}

test "stream connect closes the socket that it replaces" {
    try run(
        \\const st = STREAMS.RowEvents;
        \\st.connect();
        \\st.connect();
        \\assert.equal(open(), 1);
        \\st.close();
        \\assert.equal(open(), 0);
        \\assert.equal(timers.size, 0);
    );
}

test "query drops the freshness entries of stale argument keys" {
    try run(
        \\const q = queries.RowsQ;
        \\for (let page = 0; page < 50; page++) { await q.fetch({ page }); now += 600; }
        \\assert.equal(q.freshAt.size, 2);
        \\assert.equal(q.isFresh({ page: 49 }), true);
    );
}
