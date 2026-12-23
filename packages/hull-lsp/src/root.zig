//! Built-in Language Server Protocol (`hull lsp`) for Zed and other editors.
//! Speaks standard LSP JSON-RPC 2.0 over stdin/stdout with zero external deps:
//! - `initialize` / `shutdown` / `exit`
//! - `textDocument/didOpen`, `textDocument/didChange` -> instant `publishDiagnostics`
//! - `textDocument/formatting`, `hover`, `definition`, `completion`, `codeAction`

const std = @import("std");
const Io = std.Io;
const syntax = @import("hull_syntax");
const fmt_mod = @import("hull_fmt");
const verify_mod = @import("hull_verify");

pub const features = @import("lsp_features.zig");
pub const budget = @import("lsp_budget.zig");
pub const audit = @import("lsp_audit.zig");
pub const lint_fixes = @import("lsp_lint_fixes.zig");
pub const framing = @import("lsp_framing.zig");
pub const a11y_color = @import("lsp_a11y_color.zig");
pub const MAX_CONTENT_LENGTH = framing.MAX_CONTENT_LENGTH;
pub const readLspMessage = framing.readLspMessage;
pub const sendLspMessage = framing.sendLspMessage;

pub const OptionsLoaderFn = *const fn (ctx: ?*anyopaque, gpa: std.mem.Allocator, doc_uri: []const u8) verify_mod.VerifyOptions;

pub const Server = struct {
    docs: std.StringHashMapUnmanaged([]u8) = .empty,
    verify_options: verify_mod.VerifyOptions = .{},
    load_options: ?OptionsLoaderFn = null,
    load_options_ctx: ?*anyopaque = null,
    should_exit: bool = false,

    pub fn optionsForDoc(self: *const Server, gpa: std.mem.Allocator, uri: []const u8) verify_mod.VerifyOptions {
        if (self.load_options) |loader| return loader(self.load_options_ctx, gpa, uri);
        return self.verify_options;
    }

    pub fn deinit(self: *Server, gpa: std.mem.Allocator) void {
        var it = self.docs.iterator();
        while (it.next()) |e| {
            gpa.free(e.key_ptr.*);
            gpa.free(e.value_ptr.*);
        }
        self.docs.deinit(gpa);
    }

    /// Processes one JSON-RPC 2.0 request/notification and returns the outgoing JSON payload (if any).
    pub fn handleMessage(self: *Server, gpa: std.mem.Allocator, msg: []const u8) !?[]u8 {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, msg, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return null,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        const root = parsed.value.object;
        const method_val = root.get("method") orelse return null;
        if (method_val != .string) return null;
        const method = method_val.string;

        if (std.mem.eql(u8, method, "exit")) {
            self.should_exit = true;
            return null;
        }

        var id_buf: std.ArrayList(u8) = .empty;
        defer id_buf.deinit(gpa);
        try formatJsonId(gpa, &id_buf, root.get("id"));
        const id = id_buf.items;

        if (std.mem.eql(u8, method, "initialize")) {
            return try std.fmt.allocPrint(
                gpa,
                "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"documentFormattingProvider\":true,\"hoverProvider\":true,\"definitionProvider\":true,\"completionProvider\":{{\"triggerCharacters\":[\".\",\"@\"]}},\"codeActionProvider\":true}},\"serverInfo\":{{\"name\":\"slab\",\"version\":\"0.1.0\"}}}}}}",
                .{id},
            );
        }
        if (std.mem.eql(u8, method, "shutdown")) {
            return try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":null}}", .{id});
        }

        const params = if (root.get("params")) |p| (if (p == .object) p.object else null) else null;

        if (std.mem.eql(u8, method, "textDocument/didOpen") or std.mem.eql(u8, method, "textDocument/didChange")) {
            const p = params orelse return null;
            const uri = getDocUri(p) orelse return null;
            const text = getDocText(p, std.mem.eql(u8, method, "textDocument/didOpen")) orelse return null;
            try self.putDoc(gpa, uri, text);
            return try buildDiagnosticsPayload(gpa, uri, text, self.optionsForDoc(gpa, uri));
        }

        if (std.mem.eql(u8, method, "textDocument/didClose")) {
            const uri = getDocUri(params orelse return null) orelse return null;
            const doc = self.docs.fetchRemove(uri) orelse return null;
            gpa.free(doc.key);
            gpa.free(doc.value);
            return null;
        }

        if (std.mem.eql(u8, method, "textDocument/formatting")) {
            const uri = if (params) |p| getDocUri(p) else null;
            if (uri) |u| if (self.docs.get(u)) |src| {
                const formatted = try fmt_mod.formatSource(gpa, src);
                defer gpa.free(formatted);
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(gpa);
                try out.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":[{{\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":999999,\"character\":0}}}},\"newText\":", .{id});
                try features.appendJsonEscaped(gpa, &out, formatted);
                try out.appendSlice(gpa, "}]}");
                return try out.toOwnedSlice(gpa);
            };
            return try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":[]}}", .{id});
        }

        if (std.mem.eql(u8, method, "textDocument/hover")) {
            const p = params orelse return try nullResult(gpa, id);
            const uri = getDocUri(p) orelse return try nullResult(gpa, id);
            const src = self.docs.get(uri) orelse return try nullResult(gpa, id);
            const pos = getPosition(p);
            const vopts = self.optionsForDoc(gpa, uri);
            var unit = try syntax.parseUnit(gpa, src);
            defer unit.deinit(gpa);
            var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, vopts);
            defer vrep.deinit(gpa);
            const md = (try features.hoverMarkdownWithBudget(gpa, src, &unit, &vrep, vopts.budget, pos.line, pos.ch)) orelse return try nullResult(gpa, id);
            defer gpa.free(md);
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(gpa);
            try out.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"contents\":{{\"kind\":\"markdown\",\"value\":", .{id});
            try features.appendJsonEscaped(gpa, &out, md);
            try out.appendSlice(gpa, "}}}");
            return try out.toOwnedSlice(gpa);
        }

        if (std.mem.eql(u8, method, "textDocument/definition")) {
            const p = params orelse return try nullResult(gpa, id);
            const uri = getDocUri(p) orelse return try nullResult(gpa, id);
            const src = self.docs.get(uri) orelse return try nullResult(gpa, id);
            const pos = getPosition(p);
            var unit = try syntax.parseUnit(gpa, src);
            defer unit.deinit(gpa);
            var loc = (try features.findDefinition(gpa, uri, src, &unit, pos.line, pos.ch)) orelse return try nullResult(gpa, id);
            defer loc.deinit(gpa);
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(gpa);
            try out.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"uri\":", .{id});
            try features.appendJsonEscaped(gpa, &out, loc.uri);
            try out.print(gpa, ",\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}}}}}}", .{
                loc.line, loc.start_char, loc.line, loc.end_char,
            });
            return try out.toOwnedSlice(gpa);
        }

        if (std.mem.eql(u8, method, "textDocument/completion")) {
            const p = params orelse return try emptyArrayResult(gpa, id);
            const uri = getDocUri(p) orelse return try emptyArrayResult(gpa, id);
            const src = self.docs.get(uri) orelse return try emptyArrayResult(gpa, id);
            const pos = getPosition(p);
            var unit = try syntax.parseUnit(gpa, src);
            defer unit.deinit(gpa);
            const items_json = try features.buildCompletionsJson(gpa, src, &unit, pos.line, pos.ch);
            defer gpa.free(items_json);
            return try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{s}}}", .{ id, items_json });
        }

        if (std.mem.eql(u8, method, "textDocument/codeAction")) {
            const p = params orelse return try emptyArrayResult(gpa, id);
            const uri = getDocUri(p) orelse return try emptyArrayResult(gpa, id);
            const src = self.docs.get(uri) orelse return try emptyArrayResult(gpa, id);
            const rng = getRangeLines(p);
            const vopts = self.optionsForDoc(gpa, uri);
            var unit = try syntax.parseUnit(gpa, src);
            defer unit.deinit(gpa);
            var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, vopts);
            defer vrep.deinit(gpa);
            const acts_json = try features.buildCodeActionsJsonWithContext(gpa, uri, src, &unit, &vrep, rng.start, rng.end, getContextDiagnostics(p));
            defer gpa.free(acts_json);
            return try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{s}}}", .{ id, acts_json });
        }

        if (std.mem.eql(u8, method, "slab/audit")) {
            const p = params orelse return try audit.errorResult(gpa, id, "missing params");
            const uri = getDocUri(p) orelse return try audit.errorResult(gpa, id, "missing textDocument.uri");
            const src = self.docs.get(uri) orelse return try audit.errorResult(gpa, id, "document not open");
            const seal_opt: ?[]const u8 = if (p.get("seal")) |sv| (if (sv == .string) sv.string else return try audit.errorResult(gpa, id, "seal must be a string")) else null;
            return try audit.runAuditJsonRpc(gpa, id, uri, src, self.optionsForDoc(gpa, uri), seal_opt);
        }

        return null;
    }

    fn putDoc(self: *Server, gpa: std.mem.Allocator, uri: []const u8, text: []const u8) !void {
        const owned = try gpa.dupe(u8, text);
        errdefer gpa.free(owned);
        const gop = try self.docs.getOrPut(gpa, uri);
        if (gop.found_existing) {
            gpa.free(gop.value_ptr.*);
        } else {
            errdefer self.docs.removeByPtr(gop.key_ptr);
            gop.key_ptr.* = try gpa.dupe(u8, uri);
        }
        gop.value_ptr.* = owned;
    }
};

pub fn run(io: Io, gpa: std.mem.Allocator) !void {
    return runWithOptions(io, gpa, null, null);
}

pub fn runWithOptions(io: Io, gpa: std.mem.Allocator, load_options: ?OptionsLoaderFn, load_options_ctx: ?*anyopaque) !void {
    var in_buf: [8192]u8 = undefined;
    var in_reader: Io.File.Reader = .initStreaming(.stdin(), io, &in_buf);
    const stdin = &in_reader.interface;

    var out_buf: [8192]u8 = undefined;
    var out_writer: Io.File.Writer = .initStreaming(.stdout(), io, &out_buf);
    const stdout = &out_writer.interface;

    var server: Server = .{ .load_options = load_options, .load_options_ctx = load_options_ctx };
    defer server.deinit(gpa);

    while (!server.should_exit) {
        const msg = readLspMessage(gpa, stdin) catch break orelse break;
        defer gpa.free(msg);
        if (try server.handleMessage(gpa, msg)) |resp| {
            defer gpa.free(resp);
            try sendLspMessage(stdout, resp);
        }
    }
}

fn buildDiagnosticsPayload(gpa: std.mem.Allocator, uri: []const u8, src: []const u8, vopts: verify_mod.VerifyOptions) ![]u8 {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var opts = vopts;
    opts.entry_is_external = opts.entry_is_external or verify_mod.lint_file_size.isExternalDepPath(uri);
    var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, opts);
    defer vrep.deinit(gpa);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{\"uri\":");
    try features.appendJsonEscaped(gpa, &out, uri);
    try out.appendSlice(gpa, ",\"diagnostics\":[");
    var emitted: usize = 0;
    try appendDiagList(gpa, &out, &emitted, unit.parse.diagnostics.items);
    try appendDiagList(gpa, &out, &emitted, vrep.diagnostics.items);
    try out.appendSlice(gpa, "]}}");
    return out.toOwnedSlice(gpa);
}

fn appendDiagList(gpa: std.mem.Allocator, out: *std.ArrayList(u8), emitted: *usize, diags: []const syntax.ast.Diagnostic) !void {
    for (diags) |d| {
        if (emitted.* > 0) try out.append(gpa, ',');
        emitted.* += 1;
        const line0 = d.line -| 1;
        const col0 = d.col -| 1;
        const sev: u8 = if (d.isWarning()) 2 else 1;
        try out.print(gpa, "{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"severity\":{d},\"code\":\"{s}\",\"source\":\"slab\",\"message\":", .{
            line0, col0, line0, col0 + 1, sev, d.code,
        });
        const full = try std.fmt.allocPrint(gpa, "{s} — tip: {s}", .{ d.message, d.tip });
        defer gpa.free(full);
        try features.appendJsonEscaped(gpa, out, full);
        try out.append(gpa, '}');
    }
}

fn formatJsonId(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: ?std.json.Value) !void {
    const v = val orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    switch (v) {
        .integer => |n| try out.print(gpa, "{d}", .{n}),
        .string => |s| try features.appendJsonEscaped(gpa, out, s),
        else => try out.appendSlice(gpa, "null"),
    }
}

fn nullResult(gpa: std.mem.Allocator, id: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":null}}", .{id});
}

fn emptyArrayResult(gpa: std.mem.Allocator, id: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":[]}}", .{id});
}

fn getDocUri(params: std.json.ObjectMap) ?[]const u8 {
    const td = params.get("textDocument") orelse return null;
    if (td != .object) return null;
    const u = td.object.get("uri") orelse return null;
    return if (u == .string) u.string else null;
}

fn getDocText(params: std.json.ObjectMap, is_open: bool) ?[]const u8 {
    if (is_open) {
        const td = params.get("textDocument") orelse return null;
        if (td != .object) return null;
        const t = td.object.get("text") orelse return null;
        return if (t == .string) t.string else null;
    }
    const cc = params.get("contentChanges") orelse return null;
    if (cc != .array or cc.array.items.len == 0) return null;
    const last = cc.array.items[cc.array.items.len - 1];
    if (last != .object) return null;
    const t = last.object.get("text") orelse return null;
    return if (t == .string) t.string else null;
}

fn getPosition(params: std.json.ObjectMap) struct { line: u32, ch: u32 } {
    const pos = params.get("position") orelse return .{ .line = 0, .ch = 0 };
    if (pos != .object) return .{ .line = 0, .ch = 0 };
    const l: u32 = if (pos.object.get("line")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
    const c: u32 = if (pos.object.get("character")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
    return .{ .line = l, .ch = c };
}

fn getRangeLines(params: std.json.ObjectMap) struct { start: u32, end: u32 } {
    const rng = params.get("range") orelse return .{ .start = 0, .end = std.math.maxInt(u32) };
    if (rng != .object) return .{ .start = 0, .end = std.math.maxInt(u32) };
    const sl: u32 = if (rng.object.get("start")) |s| (if (s == .object) (if (s.object.get("line")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0) else 0) else 0;
    const el: u32 = if (rng.object.get("end")) |e| (if (e == .object) (if (e.object.get("line")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else std.math.maxInt(u32)) else std.math.maxInt(u32)) else std.math.maxInt(u32)) else std.math.maxInt(u32);
    return .{ .start = sl, .end = el };
}

fn getContextDiagnostics(params: std.json.ObjectMap) []const std.json.Value {
    const ctx = params.get("context") orelse return &.{};
    if (ctx != .object) return &.{};
    const diags = ctx.object.get("diagnostics") orelse return &.{};
    return if (diags == .array) diags.array.items else &.{};
}

test {
    _ = features;
    _ = lint_fixes;
    _ = @import("tests_lsp_v2.zig");
    _ = @import("tests_lsp_budget.zig");
    _ = @import("tests_lsp_audit.zig");
    _ = @import("tests_lsp_upgrade.zig");
    _ = @import("tests_lsp_memory.zig");
}

test "hull-lsp JSON-RPC: initialize, diagnostics, hover, definition, completion, and codeAction" {
    const gpa = std.testing.allocator;
    var srv: Server = .{};
    defer srv.deinit(gpa);

    // 1. initialize advertises all 5 required capabilities
    const init_resp = (try srv.handleMessage(gpa, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}")).?;
    defer gpa.free(init_resp);
    var p_init = try std.json.parseFromSlice(std.json.Value, gpa, init_resp, .{});
    defer p_init.deinit();
    const caps = p_init.value.object.get("result").?.object.get("capabilities").?.object;
    try std.testing.expectEqual(@as(i64, 1), caps.get("textDocumentSync").?.integer);
    try std.testing.expect(caps.get("hoverProvider").?.bool);
    try std.testing.expect(caps.get("definitionProvider").?.bool);
    try std.testing.expect(caps.get("completionProvider").? == .object);
    try std.testing.expect(caps.get("codeActionProvider").?.bool);

    // 2. didOpen with clean multi-construct document
    const doc_uri = "file:///ws/app/main.hull";
    const doc_src =
        "use \\\"./tokens\\\"\\n" ++
        "theme Base { bg: #ffffff, surface: #f4f4f5, primary: #2563eb, dark { bg: #09090b, primary: #60a5fa } }\\n" ++
        "hull Tasks[64, ring] { done: [64]u8 }\\n" ++
        "action toggle(t: mut Tasks) effects pure { t.done[0] ^= 1 }\\n" ++
        "view App(t: Tasks) uses Base { @dom Stack(bg: Base.primary, role: Main) { Button(action: toggle, label: \\\"Go\\\") } }";
    const open_req = "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\",\"text\":\"" ++ doc_src ++ "\"}}}";
    const diag_resp = (try srv.handleMessage(gpa, open_req)).?;
    defer gpa.free(diag_resp);
    var p_diag = try std.json.parseFromSlice(std.json.Value, gpa, diag_resp, .{});
    defer p_diag.deinit();
    try std.testing.expectEqualStrings("textDocument/publishDiagnostics", p_diag.value.object.get("method").?.string);

    // 3. Hover on Base.primary (line 4, char 52) -> light + dark hex + WCAG contrast
    const hover_req = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"position\":{\"line\":4,\"character\":52}}}";
    const hover_resp = (try srv.handleMessage(gpa, hover_req)).?;
    defer gpa.free(hover_resp);
    var p_hov = try std.json.parseFromSlice(std.json.Value, gpa, hover_resp, .{});
    defer p_hov.deinit();
    const hov_val = p_hov.value.object.get("result").?.object.get("contents").?.object.get("value").?.string;
    try std.testing.expect(std.mem.indexOf(u8, hov_val, "#2563eb") != null and std.mem.indexOf(u8, hov_val, "WCAG") != null);

    // 4. Go-to-definition on `toggle` (line 4, char 91) -> jumps to line 3
    const def_req = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/definition\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"position\":{\"line\":4,\"character\":91}}}";
    const def_resp = (try srv.handleMessage(gpa, def_req)).?;
    defer gpa.free(def_resp);
    var p_def = try std.json.parseFromSlice(std.json.Value, gpa, def_resp, .{});
    defer p_def.deinit();
    const def_res = p_def.value.object.get("result").?.object;
    try std.testing.expectEqualStrings(doc_uri, def_res.get("uri").?.string);
    try std.testing.expectEqual(@as(i64, 3), def_res.get("range").?.object.get("start").?.object.get("line").?.integer);

    // 5. Go-to-definition on `use "./tokens"` (line 0, char 6) -> resolves file:///ws/app/tokens.hull
    const use_def_req = "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/definition\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"position\":{\"line\":0,\"character\":6}}}";
    const use_def_resp = (try srv.handleMessage(gpa, use_def_req)).?;
    defer gpa.free(use_def_resp);
    var p_udef = try std.json.parseFromSlice(std.json.Value, gpa, use_def_resp, .{});
    defer p_udef.deinit();
    try std.testing.expectEqualStrings("file:///ws/app/tokens.hull", p_udef.value.object.get("result").?.object.get("uri").?.string);

    // 6. Completion returns keywords, @canvas marks, atomic behaviors, motion presets, and Base.* tokens
    const comp_req = "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"textDocument/completion\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"position\":{\"line\":4,\"character\":0}}}";
    const comp_resp = (try srv.handleMessage(gpa, comp_req)).?;
    defer gpa.free(comp_resp);
    var p_comp = try std.json.parseFromSlice(std.json.Value, gpa, comp_resp, .{});
    defer p_comp.deinit();
    const items = p_comp.value.object.get("result").?.array.items;
    var has_kw, var has_gpu, var has_beh, var has_mot, var has_tok = .{ false, false, false, false, false };
    for (items) |it| {
        const lbl = it.object.get("label").?.string;
        if (std.mem.eql(u8, lbl, "machine")) has_kw = true;
        if (std.mem.eql(u8, lbl, "MediaQuad")) has_gpu = true;
        if (std.mem.eql(u8, lbl, "roving_focus")) has_beh = true;
        if (std.mem.eql(u8, lbl, "sheet_right")) has_mot = true;
        if (std.mem.eql(u8, lbl, "Base.primary")) has_tok = true;
    }
    try std.testing.expect(has_kw and has_gpu and has_beh and has_mot and has_tok);

    // 7. didChange with E_SYNTAX_SEMICOLON + E_A11Y_CONTRAST -> publishDiagnostics + codeAction WorkspaceEdits!
    const bad_req = "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"contentChanges\":[{\"text\":\"theme Bad { bg: #ffffff, fg: #a1a1aa }\\nhull C { x: i32; }\"}]}}";
    const bad_diag = (try srv.handleMessage(gpa, bad_req)).?;
    defer gpa.free(bad_diag);
    try std.testing.expect(std.mem.indexOf(u8, bad_diag, "E_SYNTAX_SEMICOLON") != null);
    try std.testing.expect(std.mem.indexOf(u8, bad_diag, "E_A11Y_CONTRAST") != null);

    const ca_req = "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"" ++ doc_uri ++ "\"},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":2,\"character\":0}}}}";
    const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
    defer gpa.free(ca_resp);
    var p_ca = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
    defer p_ca.deinit();
    const actions = p_ca.value.object.get("result").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), actions.len);
    for (actions) |act| {
        try std.testing.expectEqualStrings("quickfix", act.object.get("kind").?.string);
        const edits = act.object.get("edit").?.object.get("changes").?.object.get(doc_uri).?.array.items;
        try std.testing.expectEqual(@as(usize, 1), edits.len);
    }
}
