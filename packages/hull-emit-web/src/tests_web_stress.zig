//! M114 Adversarial `hull-emit-web` Stress & Determinism Suite (`tests_web_stress.zig`).
//! Pure Layer 1 (ZERO `slab_sys`): 50-route radix stress + live Node dispatch, multi-route
//! chunk manifest & SoA offset integrity, 250k-row Wasm SIMD128 slab stress, and 10x BLAKE3 determinism.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

const jsc_path = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";

fn waitChild(child: *std.process.Child, label: []const u8) !void {
    var err_buf: [2048]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("{s} failed: {s}\n", .{ label, err_buf[0..err_len] });
        return error.JsSyntaxError;
    }
}

fn checkJsWithNode(js: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{ .argv = &.{ "node", "--input-type=module", "--check" }, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe });
    errdefer child.kill(std.testing.io);
    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(js);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }
    try waitChild(&child, "node --check");
}

fn checkJsWithJsc(gpa: std.mem.Allocator, js: []const u8) !void {
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, "checkModuleSyntax(\"");
    for (js) |c| switch (c) {
        '\\' => try script.appendSlice(gpa, "\\\\"),
        '"' => try script.appendSlice(gpa, "\\\""),
        '\n' => try script.appendSlice(gpa, "\\n"),
        '\r' => try script.appendSlice(gpa, "\\r"),
        else => try script.append(gpa, c),
    };
    try script.appendSlice(gpa, "\");");
    var child = std.process.spawn(std.testing.io, .{ .argv = &.{ jsc_path, "-e", script.items }, .stdin = .ignore, .stdout = .pipe, .stderr = .pipe }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    errdefer child.kill(std.testing.io);
    try waitChild(&child, "jsc checkModuleSyntax");
}

fn blake3Digest(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(bytes, &out, .{});
    return out;
}

const DynRoute = struct { path: []const u8, params: []const u8 = "", search: []const u8 = "", probe: []const u8, expect_js: []const u8 };

// 50 distinct routes in adversarial declaration order (wildcards -> params -> statics) to stress radix sort.
const dyn_routes = [_]DynRoute{
    .{ .path = "/*fallback", .probe = "/unmatched/deep/path", .expect_js = "m.params.fallback==='unmatched/deep/path'" },
    .{ .path = "/docs/*doc_path", .probe = "/docs/guides/v1/intro", .expect_js = "m.params.doc_path==='guides/v1/intro'" },
    .{ .path = "/files/*file_path", .probe = "/files/a/b/c.bin", .expect_js = "m.params.file_path==='a/b/c.bin'" },
    .{ .path = "/api/v1/*api_rest", .probe = "/api/v1/unknown/ep", .expect_js = "m.params.api_rest==='unknown/ep'" },
    .{ .path = "/orgs/:org/*org_rest", .probe = "/orgs/acme/extra/sub", .expect_js = "m.params.org==='acme'&&m.params.org_rest==='extra/sub'" },
    .{ .path = "/users/:id/keys/:key_id", .params = "id: u32, key_id: u32", .probe = "/users/77/keys/9", .expect_js = "m.params.id===77&&m.params.key_id===9" },
    .{ .path = "/users/:id/profile", .params = "id: u32", .probe = "/users/42/profile", .expect_js = "m.params.id===42" },
    .{ .path = "/users/:id/settings", .params = "id: u32", .probe = "/users/42/settings", .expect_js = "m.params.id===42" },
    .{ .path = "/users/:id", .params = "id: u32", .probe = "/users/42", .expect_js = "m.params.id===42" },
    .{ .path = "/docs/api/:ver/:topic", .search = "lang: ?Str, page: ?u32", .probe = "/docs/api/v3/tokens?lang=en&page=3", .expect_js = "m.params.ver==='v3'&&m.params.topic==='tokens'&&m.search.lang==='en'&&m.search.page===3" },
    .{ .path = "/docs/api/:ver/auth", .probe = "/docs/api/v3/auth", .expect_js = "m.params.ver==='v3'" },
    .{ .path = "/orgs/:org/repos/:repo/pulls/:pr", .params = "pr: u32", .probe = "/orgs/acme/repos/slab/pulls/314", .expect_js = "m.params.org==='acme'&&m.params.repo==='slab'&&m.params.pr===314" },
    .{ .path = "/orgs/:org/repos/:repo/issues/:num", .params = "num: u32", .probe = "/orgs/acme/repos/slab/issues/88", .expect_js = "m.params.num===88" },
    .{ .path = "/orgs/:org/repos/:repo", .probe = "/orgs/acme/repos/slab", .expect_js = "m.params.repo==='slab'" },
    .{ .path = "/orgs/:org/repos/new", .probe = "/orgs/acme/repos/new", .expect_js = "m.params.org==='acme'" },
    .{ .path = "/orgs/:org/teams/:team", .probe = "/orgs/acme/teams/core", .expect_js = "m.params.team==='core'" },
    .{ .path = "/orgs/:org/settings", .probe = "/orgs/acme/settings", .expect_js = "m.params.org==='acme'" },
    .{ .path = "/orgs/:org", .probe = "/orgs/acme", .expect_js = "m.params.org==='acme'" },
    .{ .path = "/files/:bucket/:key", .probe = "/files/logs/2026.gz", .expect_js = "m.params.bucket==='logs'&&m.params.key==='2026.gz'" },
    .{ .path = "/api/v1/nodes/:node/pods/:pod", .probe = "/api/v1/nodes/n1/pods/p9", .expect_js = "m.params.node==='n1'&&m.params.pod==='p9'" },
    .{ .path = "/api/v1/metrics/:node", .probe = "/api/v1/metrics/edge-4", .expect_js = "m.params.node==='edge-4'" },
    .{ .path = "/projects/:slug/runs/:run_id", .params = "run_id: u32", .probe = "/projects/web/runs/501", .expect_js = "m.params.slug==='web'&&m.params.run_id===501" },
    .{ .path = "/projects/:slug/env/:env", .probe = "/projects/web/env/prod", .expect_js = "m.params.env==='prod'" },
    .{ .path = "/projects/:slug/board", .probe = "/projects/web/board", .expect_js = "m.params.slug==='web'" },
    .{ .path = "/projects/:slug", .probe = "/projects/web", .expect_js = "m.params.slug==='web'" },
    .{ .path = "/billing/invoices/:inv_id", .params = "inv_id: u32", .probe = "/billing/invoices/9001", .expect_js = "m.params.inv_id===9001" },
    .{ .path = "/settings/tokens/:tok", .probe = "/settings/tokens/tk_live", .expect_js = "m.params.tok==='tk_live'" },
};

const static_routes = [_][]const u8{
    "/", "/users/new", "/users/me", "/users/me/profile", "/users/admin", "/users/invite",
    "/docs/intro", "/docs/api/v2/auth", "/orgs/new", "/files/recent", "/files/shared", "/api/v1/health",
    "/api/v1/status", "/projects/new", "/projects/templates", "/billing/overview", "/billing/invoices", "/billing/seats",
    "/billing/usage", "/settings/profile", "/settings/security", "/settings/tokens", "/settings/webhooks",
};

test "M114: 50-route static radix router stress & live Node dispatch proof" {
    comptime std.debug.assert(dyn_routes.len + static_routes.len == 50);
    const gpa = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    try src.appendSlice(gpa, "hull S { v: u32 }\n");
    for (dyn_routes, 0..) |rc, i| {
        try src.print(gpa, "view V{d}(s: S) {{ @dom Stack(role: Main, label: \"V{d}\") {{ Heading(label: \"V{d}\") }} }}\nroute \"{s}\" {{\n", .{ i, i, i, rc.path });
        if (rc.params.len > 0) try src.print(gpa, "  params {{ {s} }}\n", .{rc.params});
        if (rc.search.len > 0) try src.print(gpa, "  search {{ {s} }}\n", .{rc.search});
        try src.print(gpa, "  view: V{d}, chunk: \"c{d}\", budget: 4KB\n}}\n", .{ i, i });
    }
    for (static_routes, dyn_routes.len..) |path, i| {
        try src.print(gpa, "view V{d}(s: S) {{ @dom Stack(role: Main, label: \"V{d}\") {{ Heading(label: \"V{d}\") }} }}\nroute \"{s}\" {{ view: V{d}, chunk: \"c{d}\", budget: 4KB }}\n", .{ i, i, i, path, i, i });
    }

    var unit = try syntax.parseUnit(gpa, src.items);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src.items, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 50), ir.routes.items.len);
    for (ir.routes.items, 0..) |a, i| for (ir.routes.items[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.path, b.path));

    var bundle = try web.emitWebBundleOpts(gpa, src.items, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 50), bundle.chunks.len);
    for (bundle.chunks, 0..) |a, i| for (bundle.chunks[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.name, b.name));
    try checkJsWithNode(bundle.js);

    var tail: std.ArrayList(u8) = .empty;
    defer tail.deinit(gpa);
    try tail.appendSlice(gpa, "const assert=(c,m)=>{if(!c)throw new Error('ASSERT: '+m);};assert(ROUTES.length===50,'50 routes');const seen=new Set();\n");
    for (dyn_routes, 0..) |rc, i| try tail.print(gpa, "{{const m=router.match(\"{s}\");assert(m&&m.route.path===\"{s}\"&&m.route.view===\"V{d}\"&&({s}),'dyn {d}');seen.add(m.route.path);}}\n", .{ rc.probe, rc.path, i, rc.expect_js, i });
    for (static_routes, dyn_routes.len..) |path, i| try tail.print(gpa, "{{const m=router.match(\"{s}\");assert(m&&m.route.path===\"{s}\"&&m.route.view===\"V{d}\",'static {d}');seen.add(m.route.path);}}\n", .{ path, path, i, i });
    try tail.appendSlice(gpa, "assert(seen.size===50,'all 50 routes resolved with zero collisions');\n");
    for (bundle.chunks) |ch| {
        const b64 = try gpa.alloc(u8, std.base64.standard.Encoder.calcSize(ch.content.len));
        defer gpa.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, ch.content);
        try tail.print(gpa, "{{const cm=await import('data:text/javascript;base64,{s}');assert(typeof cm.mountRoute==='function'&&cm.routeMeta.path,'chunk');}}\n", .{b64});
    }
    try hot.evalJsWithNode(gpa, "", bundle.js, tail.items);
}

test "M114: multi-route code-split chunk manifest & zero-drift SoA table wiring" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Telemetry[1024, ring] { ts_ms: [1024]f64, seq: [1024]u32, code: [1024]u16, sev: [1024]u8
        \\  index crit where sev == 2
        \\  derived crit_count: u32 = count(crit)
        \\}
        \\hull EventDrop[512, drop_newest] { val: [512]f64, id: [512]u32, flag: [512]u8 }
        \\hull AssetCache[256, lru] { size_b: [256]u32, tag: [256]u16, blob: Arena(2048, ring) }
        \\hull AuditLog[128, reject] persist { code: [128]u32, note: [128]Str }
        \\view VHome(t: Telemetry) { @dom Stack(role: Main, label: "Home") { Heading(label: "Home") } }
        \\view VDrop(e: EventDrop) { @dom Stack(role: Main, label: "Drop") { Heading(label: "Drop") } }
        \\view VCache(a: AssetCache) { @dom Stack(role: Main, label: "Cache") { Heading(label: "Cache") } }
        \\view VAudit(l: AuditLog) { @dom Stack(role: Main, label: "Audit") { Heading(label: "Audit") } }
        \\route "/" { view: VHome, chunk: "home", budget: 8KB }
        \\route "/events" { view: VDrop, chunk: "events", budget: 8KB }
        \\route "/cache/:slot" { params { slot: u32 }, view: VCache, chunk: "cache", budget: 128B }
        \\route "/audit" { view: VAudit, chunk: "audit", budget: 8KB }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var app_b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .app });
    defer app_b.deinit(gpa);
    var esm_b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer esm_b.deinit(gpa);

    try checkJsWithNode(app_b.js);
    try checkJsWithNode(esm_b.js);
    try std.testing.expectEqual(@as(usize, 4), esm_b.chunks.len);
    for (esm_b.chunks) |ch| try checkJsWithNode(ch.content);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, esm_b.manifest_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings(&esm_b.slab_sig_hex, obj.get("slab_sig").?.string);
    const mt = obj.get("tables").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), mt.len);
    try std.testing.expect(mt[0].object.get("capacity").?.integer == 1024 and mt[1].object.get("capacity").?.integer == 512);
    try std.testing.expect(mt[2].object.get("capacity").?.integer == 256 and mt[3].object.get("persist").?.bool);
    const mr = obj.get("routes").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), mr.len);
    for (mr, 0..) |r, i| {
        try std.testing.expectEqualStrings(esm_b.chunks[i].name, r.object.get("chunk").?.string);
        try std.testing.expectEqual(@as(i64, @intCast(esm_b.chunks[i].content.len)), r.object.get("bytes").?.integer);
        try std.testing.expectEqual(esm_b.chunks[i].over_budget, r.object.get("over_budget").?.bool);
    }

    try hot.evalJsWithNode(gpa, "", esm_b.js,
        \\const assert=(c,m)=>{if(!c)throw new Error('ASSERT: '+m);};
        \\const checkSlab=(t,views)=>{
        \\  assert(t.buf.byteLength%8===0,t.name+' align');const r=[[0,32,'meta']];
        \\  for(const k of views){const v=t[k];assert(ArrayBuffer.isView(v)&&v.buffer===t.buf&&v.byteOffset>=32&&v.byteOffset%v.BYTES_PER_ELEMENT===0&&v.byteOffset+v.byteLength<=t.buf.byteLength,t.name+'.'+k);r.push([v.byteOffset,v.byteOffset+v.byteLength,k]);}
        \\  r.sort((a,b)=>a[0]-b[0]);for(let i=1;i<r.length;i++)assert(r[i-1][1]<=r[i][0],t.name+' overlap '+r[i-1][2]+'/'+r[i][2]);
        \\};
        \\checkSlab(TABLES.Telemetry,['ts_ms','seq','code','sev','crit_count','order','activeIdx','gen']);
        \\checkSlab(TABLES.EventDrop,['val','id','flag','order','gen']);
        \\checkSlab(TABLES.AssetCache,['size_b','tag','blob','order','lruTouch','gen']);
        \\checkSlab(TABLES.AuditLog,['code','order','gen']);
        \\assert(TABLES.Telemetry.policy===1&&TABLES.Telemetry.meta[5]===1023,'ring');
        \\for(let i=0;i<1100;i++)assert(allocSlot(TABLES.Telemetry)===(i&1023),'ring wrap');
        \\assert(TABLES.Telemetry.count===1024&&TABLES.Telemetry.head===1100,'ring count');
        \\assert(TABLES.EventDrop.policy===3,'drop_newest');
        \\for(let i=0;i<512;i++)assert(allocSlot(TABLES.EventDrop)===i,'drop fill');
        \\assert(allocSlot(TABLES.EventDrop)===-1&&TABLES.EventDrop.count===512,'drop overflow');
        \\assert(TABLES.AssetCache.policy===2,'lru');for(let i=0;i<256;i++)allocSlot(TABLES.AssetCache);
        \\touchSlot(TABLES.AssetCache,0);assert(allocSlot(TABLES.AssetCache)===1,'lru evicts 1');
        \\assert(TABLES.AuditLog.policy===0&&TABLES.AuditLog.persist===true,'reject+persist');
        \\const snap=hmr.exportSlab();TABLES.Telemetry.seq[5]=999;assert(hmr.restoreSlab(snap)&&TABLES.Telemetry.seq[5]===0,'restore');
    );
}

test "M114: 250k-row SoA slab + Wasm SIMD128 boundary stress" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Fast }
        \\hull BigSlab[250000] {
        \\  filter: FilterMode, max_lat: u16, score: [250000]f64, ts_ns: [250000]u64
        \\  row_id: [250000]u32, latency_ms: [250000]u16, done_flags: [250000]u8
        \\  index fast where latency_ms <= max_lat
        \\  index by_latency on (latency_ms asc)
        \\  derived fast_count: u32 = count(fast)
        \\}
        \\action set_filter(b: mut BigSlab, mode: FilterMode) effects pure { b.filter = mode }
        \\action set_max_lat(b: mut BigSlab, lim: u16) effects pure { b.max_lat = lim }
        \\action sort_lat(b: mut BigSlab) effects pure { sort(b.by_latency) }
        \\action flip_done(b: mut BigSlab, slot: u32) effects pure { b.done_flags[slot] ^= 1 }
        \\view BigView(b: BigSlab) {
        \\  @dom Stack(dir: Col, role: Main, label: "BigSlab") {
        \\    Text(value: b.fast_count)
        \\    each row in b.by_latency @window(slots: 24, overscan: 4, row_height: 36px) {
        \\      Stack(dir: Row, role: ListItem) { Text(value: b.latency_ms[row.slot]) }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "new WebAssembly.Memory(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "simd_filter_u16_le") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "order:new Uint32Array(") != null);
    try checkJsWithNode(bundle.js);
    try checkJsWithJsc(gpa, bundle.js);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert=(c,m)=>{if(!c)throw new Error('ASSERT: '+m);},N=250000;
        \\assert(s._mem instanceof WebAssembly.Memory&&s.buf===s._mem.buffer,'zero-copy Wasm memory');
        \\assert(s.buf.byteLength>=9250040&&s.buf.byteLength%65536===0,'Wasm page sizing');
        \\const keys=['score','ts_ns','row_id','fast_count','latency_ms','max_lat','done_flags','filter','order','activeIdx','sortScratch','gen'],r=[[0,32,'meta']];
        \\for(const k of keys){
        \\  const v=s[k];assert(ArrayBuffer.isView(v)&&v.buffer===s.buf&&v.byteOffset>=32&&v.byteOffset%v.BYTES_PER_ELEMENT===0&&v.byteOffset+v.byteLength<=s.buf.byteLength,k);
        \\  if(k in s._colOff)assert(s._colOff[k]===v.byteOffset,k+' _colOff');r.push([v.byteOffset,v.byteOffset+v.byteLength,k]);
        \\}
        \\r.sort((a,b)=>a[0]-b[0]);for(let i=1;i<r.length;i++)assert(r[i-1][1]<=r[i][0],'overlap '+r[i-1][2]+'/'+r[i][2]);
        \\const lat=new Uint16Array(N),df=new Uint8Array(N),rid=new Uint32Array(N);let ref500=0;
        \\for(let i=0;i<N;i++){const l=(i*37+13)&0xFFFF;lat[i]=l;df[i]=i&1;rid[i]=i;if(l<=500)ref500++;}
        \\assert(ingestSoA(s,{latency_ms:lat,done_flags:df,row_id:rid},N)===N,'ingest 250k');
        \\dispatch(0,1);dispatch(1,500);
        \\assert(s.fast_count[0]===ref500&&s.meta[7]===ref500&&s.activeIdx[ref500-1]>200000,'250k SIMD filter');
        \\dispatch(3,N-1);assert(s.done_flags[N-1]===(((N-1)&1)^1),'compute hook at 249999');
        \\dispatch(2,null);for(let i=1;i<N;i++)assert(lat[s.order[i-1]]<=lat[s.order[i]],'250k radix sort monotonic');
    );
}

test "M114: 10x fresh-allocator 32-byte BLAKE3 byte-for-byte determinism" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui { bg: #ffffff, fg: #09090b, primary: #18181b, dark { bg: #09090b, fg: #fafafa, primary: #fafafa } }
        \\enum Mode { Idle Busy }
        \\style Btn(m: Mode) uses Ui { cursor: Pointer, match m { Mode.Idle => { bg: Ui.primary }, Mode.Busy => { opacity: 0.5 } } }
        \\hull Jobs[512, ring] persist {
        \\  mode: Mode, prio: [512]u16, done: [512]u8
        \\  index open where done == 0
        \\  index by_prio on (prio asc)
        \\  derived open_count: u32 = count(open)
        \\}
        \\wire Api { base_url: "/api", get list_jobs "/jobs" (n: u16) -> [512]Jobs }
        \\query JobsQ(org: u32) from Api.list_jobs -> Jobs { @stale(15s), @dedupe }
        \\action bump(j: mut Jobs) effects pure { j.done[0] ^= 1 }
        \\action sort_jobs(j: mut Jobs) effects pure { sort(j.by_prio) }
        \\machine Panel { initial: Closed, state Closed { on OPEN -> Open do bump }, state Open { on CLOSE -> Closed } }
        \\view Home(j: Jobs) { @dom Stack(role: Main, label: "Home") { Heading(label: "Jobs ({j.open_count})") } }
        \\view Detail(j: Jobs) { @dom Stack(role: Main, label: "Detail") { Text(value: j.open_count) } }
        \\route "/" { view: Home, chunk: "home", budget: 8KB }
        \\route "/jobs/:id" { params { id: u32 }, preload: JobsQ, view: Detail, chunk: "detail", budget: 8KB }
    ;
    var ref_html: ?[]u8 = null;
    var ref_css: ?[]u8 = null;
    var ref_js: ?[]u8 = null;
    defer {
        if (ref_html) |b| gpa.free(b);
        if (ref_css) |b| gpa.free(b);
        if (ref_js) |b| gpa.free(b);
    }
    var ref_digests: [4][32]u8 = undefined;

    for (0..10) |iter| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = iter_dbg.allocator();
            var unit = try syntax.parseUnit(a, src);
            defer unit.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
            var bundle = try web.emitWebBundleOpts(a, src, &unit, .{ .format = .esm });
            defer bundle.deinit(a);

            var comb = std.crypto.hash.Blake3.init(.{});
            for ([_][]const u8{ bundle.html, bundle.css, bundle.js, bundle.manifest_json }) |s| comb.update(s);
            for (bundle.chunks) |ch| { comb.update(ch.name); comb.update(ch.content); }
            var comb_h: [32]u8 = undefined;
            comb.final(&comb_h);
            const cur = [4][32]u8{ blake3Digest(bundle.html), blake3Digest(bundle.css), blake3Digest(bundle.js), comb_h };

            if (iter == 0) {
                try checkJsWithNode(bundle.js);
                ref_html, ref_css, ref_js = .{ try gpa.dupe(u8, bundle.html), try gpa.dupe(u8, bundle.css), try gpa.dupe(u8, bundle.js) };
                ref_digests = cur;
            } else {
                for (0..4) |k| try std.testing.expectEqualSlices(u8, &ref_digests[k], &cur[k]);
                try std.testing.expectEqualSlices(u8, ref_html.?, bundle.html);
                try std.testing.expectEqualSlices(u8, ref_css.?, bundle.css);
                try std.testing.expectEqualSlices(u8, ref_js.?, bundle.js);
            }
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
}
