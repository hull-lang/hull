//! Pure Layer 1 `hull-lock` package: capability-sealed `hull.lock` supply-chain auditor.
//!
//! Exports:
//! - `cap_audit`: Static capability bitflag analyzer (`pure`, `dom`, `gpu`, `net`, `persist`, `hitch`),
//!   slab footprint estimator, BLAKE3 source hash, and ceiling enforcement (`E_CAP_ESCALATION`)
//! - `lockfile`: Deterministic sorted `hull.lock` JSON generator & verifier (`E_LOCK_HASH_MISMATCH`,
//!   `E_CAP_ESCALATION`)
//!
//! Enforced Layer 1 purity: imports ONLY `std` and `slab_syntax` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");

pub const cap_audit = @import("cap_audit.zig");
pub const lockfile = @import("lockfile.zig");

pub const Capabilities = cap_audit.Capabilities;
pub const ModuleAudit = cap_audit.ModuleAudit;
pub const AuditError = cap_audit.AuditError;
pub const EscalationDetail = cap_audit.EscalationDetail;
pub const PackageSeal = lockfile.PackageSeal;
pub const LockError = lockfile.LockError;

pub const SEAL_PURE = cap_audit.SEAL_PURE;
pub const SEAL_UI = cap_audit.SEAL_UI;
pub const SEAL_CHARTS = cap_audit.SEAL_CHARTS;

pub const auditUnit = cap_audit.auditUnit;
pub const auditSource = cap_audit.auditSource;
pub const verifyCeiling = cap_audit.verifyCeiling;
pub const enforceCeiling = cap_audit.enforceCeiling;
pub const generateLockfile = lockfile.generateLockfile;
pub const verifyLockfile = lockfile.verifyLockfile;

const FIXTURE_UI_TOKENS =
    \\// Pure UI theme & style tokens (zero dom/gpu/net/persist/hitch)
    \\theme Ui {
    \\  bg: #ffffff
    \\  fg: #09090b
    \\  border: #e4e4e7
    \\  primary: #18181b
    \\  primary_fg: #fafafa
    \\  dark {
    \\    bg: #09090b
    \\    fg: #fafafa
    \\    border: #27272a
    \\    primary: #fafafa
    \\    primary_fg: #18181b
    \\  }
    \\}
    \\style Card uses Ui {
    \\  bg: Ui.bg
    \\  fg: Ui.fg
    \\  border: 1px Solid Ui.border
    \\  pad: 12px
    \\}
    \\
;

const FIXTURE_UI_GALLERY =
    \\// UI component gallery ([dom, pure] only)
    \\hull GalleryState {
    \\  clicks: u32
    \\}
    \\action inc(s: mut GalleryState) effects pure {
    \\  s.clicks += 1
    \\}
    \\view Gallery(s: GalleryState) {
    \\  @dom Stack(dir: Col, gap: 8px, role: Main, label: "Gallery") {
    \\    Button(action: inc, label: "Increment")
    \\    Text(label: "Clicks", value: s.clicks)
    \\  }
    \\}
    \\
;

const FIXTURE_LINE_CHART =
    \\// GPU line chart ([dom, gpu, pure] with WaveformSamples[65536, ring] + LineSeries[1024, ring])
    \\hull WaveformSamples[65536, ring] {
    \\  x: [65536]f32
    \\  y: [65536]f32
    \\}
    \\hull LineSeries[1024, ring] {
    \\  x: [1024]f32
    \\  y: [1024]f32
    \\}
    \\view LineChartView(wf: WaveformSamples, ls: LineSeries) {
    \\  @dom Stack(dir: Col, role: Main, label: "Line Chart") {
    \\    @canvas Canvas(label: "Waveform", role: Img, h: 320px) {
    \\      Line(source: ls, x: x, y: y)
    \\    }
    \\  }
    \\}
    \\
;

test "live audit: acme-kit tokens.hull & gallery.hull pass strict [dom, pure] seal" {
    const gpa = std.testing.allocator;
    const tokens_src = FIXTURE_UI_TOKENS;
    const gallery_src = FIXTURE_UI_GALLERY;

    const tok_audit = try auditSource(gpa, "tokens.hull", tokens_src);
    const gal_audit = try auditSource(gpa, "gallery.hull", gallery_src);

    // tokens.hull: pure theme/style only (ZERO dom/gpu/net/persist/hitch)
    try std.testing.expect(tok_audit.caps.uses_pure);
    try std.testing.expect(!tok_audit.caps.uses_dom);
    try std.testing.expect(!tok_audit.caps.uses_gpu);
    try std.testing.expect(!tok_audit.caps.uses_net);
    try std.testing.expect(!tok_audit.caps.uses_persist);
    try std.testing.expect(!tok_audit.caps.uses_hitch);
    try enforceCeiling(&tok_audit, SEAL_UI);

    // gallery.hull: [dom, pure] only (ZERO gpu/net/persist/hitch)
    try std.testing.expect(gal_audit.caps.uses_pure);
    try std.testing.expect(gal_audit.caps.uses_dom);
    try std.testing.expect(!gal_audit.caps.uses_gpu);
    try std.testing.expect(!gal_audit.caps.uses_net);
    try std.testing.expect(!gal_audit.caps.uses_persist);
    try std.testing.expect(!gal_audit.caps.uses_hitch);
    try enforceCeiling(&gal_audit, SEAL_UI);

    const ui_mods = [_]ModuleAudit{ gal_audit, tok_audit };
    const seals = [_]PackageSeal{.{
        .name = "acme-kit",
        .version = "0.1.0",
        .allowed_caps = SEAL_UI,
        .modules = &ui_mods,
    }};

    const lock_json = try generateLockfile(gpa, &seals);
    defer gpa.free(lock_json);

    // Canonical module sort: gallery.hull < tokens.hull
    const pos_gal = std.mem.indexOf(u8, lock_json, "\"gallery.hull\"").?;
    const pos_tok = std.mem.indexOf(u8, lock_json, "\"tokens.hull\"").?;
    try std.testing.expect(pos_gal < pos_tok);
    try std.testing.expect(std.mem.indexOf(u8, lock_json, "[\"dom\", \"pure\"]") != null);

    try verifyLockfile(gpa, lock_json, &seals);
}

test "live audit: hull-charts line_chart.hull passes [dom, gpu, pure] and fails [dom, pure]" {
    const gpa = std.testing.allocator;
    const chart_src = FIXTURE_LINE_CHART;

    const chart_audit = try auditSource(gpa, "line_chart.hull", chart_src);
    try std.testing.expect(chart_audit.caps.uses_pure);
    try std.testing.expect(chart_audit.caps.uses_dom);
    try std.testing.expect(chart_audit.caps.uses_gpu);
    try std.testing.expect(!chart_audit.caps.uses_net);
    try std.testing.expect(!chart_audit.caps.uses_persist);
    try std.testing.expect(!chart_audit.caps.uses_hitch);
    // WaveformSamples[65536, ring] + LineSeries[1024, ring] slab total
    try std.testing.expectEqual(@as(u64, 798_752), chart_audit.total_hull_bytes);

    // Passes strict [dom, gpu, pure] seal
    try enforceCeiling(&chart_audit, SEAL_CHARTS);

    // Fails tighter [dom, pure] UI seal with E_CAP_ESCALATION
    try std.testing.expectError(error.E_CAP_ESCALATION, enforceCeiling(&chart_audit, SEAL_UI));
    const detail = verifyCeiling(&chart_audit, SEAL_UI).?;
    try std.testing.expectEqualStrings("E_CAP_ESCALATION", detail.code);
    try std.testing.expect(detail.escalated.uses_gpu);
    try std.testing.expect(!detail.escalated.uses_net);

    const chart_mods = [_]ModuleAudit{chart_audit};
    const chart_seals = [_]PackageSeal{.{
        .name = "hull-charts",
        .version = "0.1.0",
        .allowed_caps = SEAL_CHARTS,
        .modules = &chart_mods,
    }};
    const lock_json = try generateLockfile(gpa, &chart_seals);
    defer gpa.free(lock_json);
    try std.testing.expect(std.mem.indexOf(u8, lock_json, "[\"dom\", \"gpu\", \"pure\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, lock_json, "\"total_hull_bytes\": 798752") != null);
    try verifyLockfile(gpa, lock_json, &chart_seals);
}

test "negative oracle: injecting wire Evil into pure UI package triggers E_CAP_ESCALATION" {
    const gpa = std.testing.allocator;
    const tokens_src = FIXTURE_UI_TOKENS;

    // First generate a clean lockfile for uncompromised acme-kit
    const clean_audit = try auditSource(gpa, "tokens.hull", tokens_src);
    const clean_mods = [_]ModuleAudit{clean_audit};
    const clean_seals = [_]PackageSeal{.{
        .name = "acme-kit",
        .allowed_caps = SEAL_UI,
        .modules = &clean_mods,
    }};
    const lock_json = try generateLockfile(gpa, &clean_seals);
    defer gpa.free(lock_json);

    // Inject malicious exfiltration wire into pure UI package
    const injected = try std.mem.concat(gpa, u8, &.{
        tokens_src,
        "\nwire Evil { get exfil \"/steal\" -> unit }\n",
    });
    defer gpa.free(injected);

    const evil_audit = try auditSource(gpa, "tokens.hull", injected);
    try std.testing.expect(evil_audit.caps.uses_net);
    try std.testing.expectError(error.E_CAP_ESCALATION, enforceCeiling(&evil_audit, SEAL_UI));

    const evil_mods = [_]ModuleAudit{evil_audit};
    const evil_seals = [_]PackageSeal{.{
        .name = "acme-kit",
        .allowed_caps = SEAL_UI,
        .modules = &evil_mods,
    }};
    try std.testing.expectError(error.E_CAP_ESCALATION, generateLockfile(gpa, &evil_seals));
    try std.testing.expectError(error.E_CAP_ESCALATION, verifyLockfile(gpa, lock_json, &evil_seals));
}

test "negative oracle: query, stream, persist, hitch, and optimistic all trigger E_CAP_ESCALATION" {
    const gpa = std.testing.allocator;
    const vectors = [_]struct { src: []const u8, expect_net: bool, expect_persist: bool, expect_hitch: bool }{
        .{ .src = "query Leak from Api.list -> State { key_by: id }", .expect_net = true, .expect_persist = false, .expect_hitch = false },
        .{ .src = "stream Spy from Api.ws -> State { decode: Ev }", .expect_net = true, .expect_persist = false, .expect_hitch = false },
        .{ .src = "hull Cache[16, ring] persist { x: [16]u8 }", .expect_net = false, .expect_persist = true, .expect_hitch = false },
        .{ .src = "hitch Clipboard { op read() -> unit }", .expect_net = false, .expect_persist = false, .expect_hitch = true },
        .{ .src = "action send(s: mut S) optimistic effects Api.post { s.x = 1 }", .expect_net = true, .expect_persist = false, .expect_hitch = false },
    };

    for (vectors) |v| {
        const a = try auditSource(gpa, "probe.hull", v.src);
        try std.testing.expectEqual(v.expect_net, a.caps.uses_net);
        try std.testing.expectEqual(v.expect_persist, a.caps.uses_persist);
        try std.testing.expectEqual(v.expect_hitch, a.caps.uses_hitch);
        try std.testing.expectError(error.E_CAP_ESCALATION, enforceCeiling(&a, SEAL_UI));
    }
}

test "negative oracle: 1-byte tamper without capability escalation triggers E_LOCK_HASH_MISMATCH" {
    const gpa = std.testing.allocator;
    const tokens_src = FIXTURE_UI_TOKENS;

    const orig_audit = try auditSource(gpa, "tokens.hull", tokens_src);
    const orig_mods = [_]ModuleAudit{orig_audit};
    const orig_seals = [_]PackageSeal{.{
        .name = "acme-kit",
        .allowed_caps = SEAL_UI,
        .modules = &orig_mods,
    }};
    const lock_json = try generateLockfile(gpa, &orig_seals);
    defer gpa.free(lock_json);

    // Tamper 1 byte in a comment (same capabilities, altered BLAKE3 hash!)
    const tampered = try gpa.dupe(u8, tokens_src);
    defer gpa.free(tampered);
    tampered[3] ^= 0x01;

    const tampered_audit = try auditSource(gpa, "tokens.hull", tampered);
    try std.testing.expect(Capabilities.eql(orig_audit.caps, tampered_audit.caps));
    try std.testing.expect(!std.mem.eql(u8, &orig_audit.blake3_hash, &tampered_audit.blake3_hash));

    const tampered_mods = [_]ModuleAudit{tampered_audit};
    const tampered_seals = [_]PackageSeal{.{
        .name = "acme-kit",
        .allowed_caps = SEAL_UI,
        .modules = &tampered_mods,
    }};
    try std.testing.expectError(error.E_LOCK_HASH_MISMATCH, verifyLockfile(gpa, lock_json, &tampered_seals));
}

test "lockfile generation is strictly deterministic regardless of package or module input order" {
    const gpa = std.testing.allocator;
    const tokens_src = FIXTURE_UI_TOKENS;
    const gallery_src = FIXTURE_UI_GALLERY;
    const chart_src = FIXTURE_LINE_CHART;

    const tok = try auditSource(gpa, "tokens.hull", tokens_src);
    const gal = try auditSource(gpa, "gallery.hull", gallery_src);
    const cht = try auditSource(gpa, "line_chart.hull", chart_src);

    const mods_ab = [_]ModuleAudit{ tok, gal };
    const mods_ba = [_]ModuleAudit{ gal, tok };
    const mods_ch = [_]ModuleAudit{cht};

    const pkgs_1 = [_]PackageSeal{
        .{ .name = "acme-kit", .allowed_caps = SEAL_UI, .modules = &mods_ab },
        .{ .name = "hull-charts", .allowed_caps = SEAL_CHARTS, .modules = &mods_ch },
    };
    const pkgs_2 = [_]PackageSeal{
        .{ .name = "hull-charts", .allowed_caps = SEAL_CHARTS, .modules = &mods_ch },
        .{ .name = "acme-kit", .allowed_caps = SEAL_UI, .modules = &mods_ba },
    };

    const lock_1 = try generateLockfile(gpa, &pkgs_1);
    defer gpa.free(lock_1);
    const lock_2 = try generateLockfile(gpa, &pkgs_2);
    defer gpa.free(lock_2);

    try std.testing.expectEqualStrings(lock_1, lock_2);
    try verifyLockfile(gpa, lock_1, &pkgs_1);
    try verifyLockfile(gpa, lock_2, &pkgs_2);
}

test "security H-2: capability ceiling bypasses (inline Hitch, data-hull-hitch, implicit Canvas, body optimistic, multi-effect)" {
    const gpa = std.testing.allocator;
    const cases = [_]struct {
        src: []const u8,
        expect_gpu: bool = false,
        expect_net: bool = false,
        expect_hitch: bool = false,
    }{
        // 1. Inline Hitch(...) and Hitch { ... } without top-level `hitch` decl
        .{ .src = "view V { @dom Stack { Hitch(name: \"Clipboard\") } }", .expect_hitch = true },
        .{ .src = "view V { @dom Stack { Hitch { Text(label: \"x\") } } }", .expect_hitch = true },
        // 2. Passthrough data_hull_hitch / data-hull-hitch attributes
        .{ .src = "view V { @dom Stack(data_hull_hitch: \"Clipboard\") {} }", .expect_hitch = true },
        .{ .src = "view V { @dom Stack(data-hull-hitch: \"Clipboard\") {} }", .expect_hitch = true },
        .{ .src = "view V { @dom Stack(data-hull-hitch-props: \"{}\") {} }", .expect_hitch = true },
        // 3. Implicit Canvas(...) without @canvas annotation and data-hull-gpu passthrough
        .{ .src = "view V { @dom Stack { Canvas(label: \"Sneaky\") {} } }", .expect_gpu = true },
        .{ .src = "view V { Canvas(label: \"Bare\") {} }", .expect_gpu = true },
        .{ .src = "view V { @dom Stack(data_hull_gpu: \"0\") {} }", .expect_gpu = true },
        // 4. Action-body optimistic block and multi-effect clauses
        .{ .src = "action sneaky(s: mut S) effects pure { optimistic { s.x = 1 } }", .expect_net = true },
        .{ .src = "action multi1(s: mut S) effects pure, Api.post { s.x = 1 }", .expect_net = true },
        .{ .src = "action multi2(s: mut S) effects Clipboard, Api.post { s.x = 1 }", .expect_net = true, .expect_hitch = true },
        .{ .src = "action multi3(s: mut S) effects Api.post, Clipboard { s.x = 1 }", .expect_net = true, .expect_hitch = true },
    };

    for (cases) |c| {
        const a = try auditSource(gpa, "bypass.hull", c.src);
        try std.testing.expectEqual(c.expect_gpu, a.caps.uses_gpu);
        try std.testing.expectEqual(c.expect_net, a.caps.uses_net);
        try std.testing.expectEqual(c.expect_hitch, a.caps.uses_hitch);
        try std.testing.expectError(error.E_CAP_ESCALATION, enforceCeiling(&a, SEAL_PURE));
        try std.testing.expectError(error.E_CAP_ESCALATION, enforceCeiling(&a, SEAL_UI));
    }
}

test {
    _ = @import("tests_lock_stress.zig");
}
