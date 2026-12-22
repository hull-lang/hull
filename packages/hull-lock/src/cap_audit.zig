//! Pure Layer 1 static capability analyzer over `slab_syntax.ParsedUnit`.
//!
//! Computes exact per-module capability bitflags (`pure`, `dom`, `gpu`, `net`,
//! `persist`, `hitch`), deterministic SoA slab byte totals, and BLAKE3 content
//! hashes, then enforces declared package capability ceilings (`E_CAP_ESCALATION`).
//!
//! Pure Layer 1: imports ONLY `std` and `slab_syntax` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");

const lexer = syntax.lexer;
const ast = syntax.ast;

pub const AuditError = error{
    E_CAP_ESCALATION,
};

/// Exact capability bitflags for a `.hull` module or package ceiling.
pub const Capabilities = packed struct(u8) {
    uses_pure: bool = false,
    uses_dom: bool = false,
    uses_gpu: bool = false,
    uses_net: bool = false,
    uses_persist: bool = false,
    uses_hitch: bool = false,
    _pad: u2 = 0,

    pub fn bits(self: Capabilities) u8 {
        return @as(u8, @bitCast(self)) & 0x3F;
    }

    pub fn fromBits(raw: u8) Capabilities {
        return @bitCast(raw & 0x3F);
    }

    pub fn merge(a: Capabilities, b: Capabilities) Capabilities {
        return fromBits(a.bits() | b.bits());
    }

    /// Returns capability bits present in `self` that exceed `allowed`.
    pub fn escalatedOver(self: Capabilities, allowed: Capabilities) Capabilities {
        return fromBits(self.bits() & ~allowed.bits());
    }

    pub fn isEmpty(self: Capabilities) bool {
        return self.bits() == 0;
    }

    pub fn eql(a: Capabilities, b: Capabilities) bool {
        return a.bits() == b.bits();
    }

    pub fn parseName(name: []const u8) ?Capabilities {
        if (std.mem.eql(u8, name, "dom")) return .{ .uses_dom = true };
        if (std.mem.eql(u8, name, "gpu")) return .{ .uses_gpu = true };
        if (std.mem.eql(u8, name, "hitch")) return .{ .uses_hitch = true };
        if (std.mem.eql(u8, name, "net")) return .{ .uses_net = true };
        if (std.mem.eql(u8, name, "persist")) return .{ .uses_persist = true };
        if (std.mem.eql(u8, name, "pure")) return .{ .uses_pure = true };
        return null;
    }

    /// Writes canonical alphabetically sorted capability names into `out` (up to 6 entries).
    pub fn toNames(self: Capabilities, out: *[6][]const u8) []const []const u8 {
        const entries = .{
            .{ self.uses_dom, "dom" },
            .{ self.uses_gpu, "gpu" },
            .{ self.uses_hitch, "hitch" },
            .{ self.uses_net, "net" },
            .{ self.uses_persist, "persist" },
            .{ self.uses_pure, "pure" },
        };
        var n: usize = 0;
        inline for (entries) |e| {
            if (e[0]) {
                out[n] = e[1];
                n += 1;
            }
        }
        return out[0..n];
    }
};

pub const SEAL_PURE: Capabilities = .{ .uses_pure = true };
pub const SEAL_UI: Capabilities = .{ .uses_pure = true, .uses_dom = true };
pub const SEAL_CHARTS: Capabilities = .{ .uses_pure = true, .uses_dom = true, .uses_gpu = true };

pub const ModuleAudit = struct {
    path: []const u8,
    caps: Capabilities,
    total_hull_bytes: u64,
    blake3_hash: [32]u8,
    decl_count: u32,
};

pub const EscalationDetail = struct {
    code: []const u8 = "E_CAP_ESCALATION",
    module_path: []const u8,
    escalated: Capabilities,
    allowed: Capabilities,
};

/// Statically analyzes every declaration in `unit` to compute exact capability flags,
/// flat SoA slab byte footprint, and raw-source BLAKE3 digest.
pub fn auditUnit(path: []const u8, source: []const u8, unit: *const syntax.ParsedUnit) ModuleAudit {
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(source, &digest, .{});

    var caps: Capabilities = .{};
    var hull_bytes: u64 = 0;

    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const persists = decls.items(.persist);
    const optimistics = decls.items(.is_optimistic);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const capacities = decls.items(.capacity);
    const policies = decls.items(.policy);

    if (kinds.len == 0) caps.uses_pure = true;

    for (kinds, 0..) |kind, di| {
        const start_t: usize = start_toks[di];
        const body_t: usize = body_starts[di];
        const end_t: usize = @min(@as(usize, end_toks[di]), tags.len);

        switch (kind) {
            .wire, .query, .stream => caps.uses_net = true,
            .hitch => caps.uses_hitch = true,
            .hull => {
                caps.uses_pure = true;
                if (persists[di]) caps.uses_persist = true;
                hull_bytes += estimateSlabBytes(source, &unit.tokens, capacities[di], policies[di], body_t, end_t);
            },
            .action => {
                caps.uses_pure = true;
                if (optimistics[di]) caps.uses_net = true;
                scanActionEffects(&unit.tokens, start_t, @min(body_t, end_t), &caps);
                for (tags[start_t..end_t]) |t| {
                    if (t == .kw_optimistic) {
                        caps.uses_net = true;
                        break;
                    }
                }
            },
            .view => {
                caps.uses_pure = true;
                scanViewSurface(source, &unit.tokens, body_t, end_t, &caps);
            },
            .route => {
                caps.uses_pure = true;
                caps.uses_dom = true;
            },
            .use_decl, .budget, .theme, .style, .enum_decl, .machine, .spec, .test_block, .fuzz_block, .bench_block => caps.uses_pure = true,
        }
    }

    return .{
        .path = path,
        .caps = caps,
        .total_hull_bytes = hull_bytes,
        .blake3_hash = digest,
        .decl_count = @intCast(kinds.len),
    };
}

/// Parses `.hull` source with `slab_syntax` and audits its static capabilities.
pub fn auditSource(gpa: std.mem.Allocator, path: []const u8, source: []const u8) !ModuleAudit {
    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    return auditUnit(path, source, &unit);
}

/// Checks `audit` against `allowed`, returning structured escalation detail on violation.
pub fn verifyCeiling(audit: *const ModuleAudit, allowed: Capabilities) ?EscalationDetail {
    const esc = audit.caps.escalatedOver(allowed);
    if (esc.isEmpty()) return null;
    return .{
        .module_path = audit.path,
        .escalated = esc,
        .allowed = allowed,
    };
}

/// Enforces `allowed` capability ceiling, failing fast with `error.E_CAP_ESCALATION`.
pub fn enforceCeiling(audit: *const ModuleAudit, allowed: Capabilities) AuditError!void {
    if (verifyCeiling(audit, allowed) != null) return error.E_CAP_ESCALATION;
}

fn skipComments(tags: []const lexer.Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn scanActionEffects(tokens: *const lexer.TokenList, start: usize, limit: usize, caps: *Capabilities) void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] != .kw_effects) continue;
        var j = skipComments(tags, i + 1, limit);
        while (j < limit) {
            if (tags[j] == .kw_pure) {
                j = skipComments(tags, j + 1, limit);
            } else if (tags[j] == .ident) {
                const after_name = skipComments(tags, j + 1, limit);
                if (after_name < limit and tags[after_name] == .dot) {
                    // Dotted target `WireName.endpoint` denotes network effect.
                    caps.uses_net = true;
                    var k = after_name;
                    while (k < limit and tags[k] == .dot) {
                        const member = skipComments(tags, k + 1, limit);
                        k = if (member < limit and isWord(tags[member])) skipComments(tags, member + 1, limit) else member;
                    }
                    j = k;
                } else {
                    // Bare host target denotes hitch effect.
                    caps.uses_hitch = true;
                    j = after_name;
                }
            } else if (tags[j] == .kw_requires or tags[j] == .kw_ensures or tags[j] == .kw_optimistic or tags[j] == .kw_effects or tags[j] == .l_brace) {
                break;
            } else {
                caps.uses_hitch = true;
                j = skipComments(tags, j + 1, limit);
            }
            if (j < limit and tags[j] == .comma) {
                j = skipComments(tags, j + 1, limit);
                continue;
            }
            break;
        }
        i = if (j > i) j - 1 else i;
    }
}

fn scanViewSurface(source: []const u8, tokens: *const lexer.TokenList, body_start: usize, end_tok: usize, caps: *Capabilities) void {
    const tags = tokens.items(.tag);
    var saw_surface = false;
    var i = body_start;
    while (i < end_tok) : (i += 1) {
        if (tags[i] == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, ann, "@dom")) {
                caps.uses_dom = true;
                saw_surface = true;
            } else if (std.mem.eql(u8, ann, "@canvas")) {
                caps.uses_gpu = true;
                saw_surface = true;
            }
            continue;
        }
        if (tags[i] == .ident) {
            const word = lexer.sliceOf(source, tokens, i);
            const next = skipComments(tags, i + 1, end_tok);
            const prev_is_dot = i > body_start and tags[i - 1] == .dot;
            if (!prev_is_dot and next < end_tok and (tags[next] == .l_paren or tags[next] == .l_brace)) {
                if (std.mem.eql(u8, word, "Hitch")) {
                    caps.uses_hitch = true;
                } else if (std.mem.eql(u8, word, "Canvas")) {
                    caps.uses_gpu = true;
                }
            }
        }
        if (isWord(tags[i])) {
            checkPassthroughCapAttr(source, tokens, i, end_tok, caps);
        }
    }
    if (!saw_surface) caps.uses_dom = true;
}

fn appendNormAttr(buf: *[32]u8, len: *usize, seg: []const u8) void {
    for (seg) |c| {
        if (len.* >= buf.len) break;
        buf[len.*] = if (c == '_') '-' else std.ascii.toLower(c);
        len.* += 1;
    }
}

fn checkPassthroughCapAttr(source: []const u8, tokens: *const lexer.TokenList, start: usize, limit: usize, caps: *Capabilities) void {
    const tags = tokens.items(.tag);
    const first = lexer.sliceOf(source, tokens, start);
    if (first.len < 4 or !std.ascii.eqlIgnoreCase(first[0..4], "data")) return;

    var buf: [32]u8 = undefined;
    var len: usize = 0;
    appendNormAttr(&buf, &len, first);

    var c = skipComments(tags, start + 1, limit);
    while (c < limit and tags[c] == .minus) {
        const seg_idx = skipComments(tags, c + 1, limit);
        if (seg_idx >= limit or !isWord(tags[seg_idx])) break;
        if (len < buf.len) {
            buf[len] = '-';
            len += 1;
        }
        appendNormAttr(&buf, &len, lexer.sliceOf(source, tokens, seg_idx));
        c = skipComments(tags, seg_idx + 1, limit);
    }
    if (c >= limit or tags[c] != .colon) return;

    const norm = buf[0..len];
    if (std.mem.eql(u8, norm, "data-hull-hitch") or std.mem.startsWith(u8, norm, "data-hull-hitch-")) {
        caps.uses_hitch = true;
    } else if (std.mem.eql(u8, norm, "data-hull-gpu") or std.mem.startsWith(u8, norm, "data-hull-gpu-")) {
        caps.uses_gpu = true;
    }
}

fn estimateSlabBytes(source: []const u8, tokens: *const lexer.TokenList, cap: u32, policy: ast.OverflowPolicy, body_start: usize, end_tok: usize) u64 {
    const tags = tokens.items(.tag);
    var cursor: u64 = 8 + 4 * @as(u64, cap);
    switch (policy) {
        .reject, .drop_newest => {},
        .ring => cursor = alignUp(cursor, 4) + 4,
        .lru => cursor = alignUp(cursor, 2) + 4 * @as(u64, cap) + 4,
    }

    var ti: usize = body_start + 1;
    const limit: usize = end_tok -| 1;
    while (ti < limit) {
        if (tags[ti] == .comment) {
            ti += 1;
            continue;
        }
        if (tags[ti] == .kw_index) {
            cursor = alignUp(cursor, 2) + 2 * @as(u64, cap) + 2;
            ti = skipLine(source, tokens, ti + 1, limit);
            continue;
        }
        if (tags[ti] == .kw_derived) {
            cursor = alignUp(cursor, 4) + 4;
            ti = skipLine(source, tokens, ti + 1, limit);
            continue;
        }
        if (isWord(tags[ti]) and ti + 1 < limit and tags[ti + 1] == .colon) {
            const col = parseFieldBytes(source, tokens, ti + 2, limit);
            cursor = alignUp(cursor, col.alignment) + col.bytes;
            ti = col.next_idx;
            continue;
        }
        ti += 1;
    }
    cursor = alignUp(cursor, 4) + 4; // trailing dirty_mask u32
    return alignUp(cursor, 4);
}

const FieldBytes = struct { bytes: u64, alignment: u64, next_idx: usize };

fn parseFieldBytes(source: []const u8, tokens: *const lexer.TokenList, start: usize, limit: usize) FieldBytes {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    if (i >= limit) return .{ .bytes = 4, .alignment = 4, .next_idx = i };

    if (tags[i] == .question) {
        var inner = parseFieldBytes(source, tokens, i + 1, limit);
        inner.bytes = alignUp(inner.bytes + 1, inner.alignment);
        return inner;
    }
    if (tags[i] == .l_bracket) {
        i += 1;
        var count: u64 = 1;
        if (i < limit and tags[i] == .number) {
            count = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, i)) orelse 1;
            i += 1;
        }
        if (i < limit and tags[i] == .r_bracket) i += 1;
        const elem = parseFieldBytes(source, tokens, i, limit);
        return .{ .bytes = count * elem.bytes, .alignment = elem.alignment, .next_idx = elem.next_idx };
    }

    const word = lexer.sliceOf(source, tokens, i);
    if (std.mem.eql(u8, word, "Untrusted") and i + 1 < limit and tags[i + 1] == .l_paren) {
        var inner = parseFieldBytes(source, tokens, i + 2, limit);
        if (inner.next_idx < limit and tags[inner.next_idx] == .r_paren) inner.next_idx += 1;
        return inner;
    }
    if (std.mem.eql(u8, word, "Arena") or std.mem.eql(u8, word, "Utf8")) {
        var j = i + 1;
        var cap_bytes: u64 = 0;
        var is_ring = false;
        if (j < limit and tags[j] == .l_paren) {
            j += 1;
            if (j < limit and tags[j] == .number) {
                cap_bytes = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, j)) orelse 0;
                j += 1;
            }
            while (j < limit and tags[j] != .r_paren) : (j += 1) {
                if (std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "ring")) is_ring = true;
            }
            if (j < limit and tags[j] == .r_paren) j += 1;
        }
        return .{ .bytes = if (is_ring) cap_bytes + 8 else cap_bytes, .alignment = if (is_ring) 8 else 1, .next_idx = j };
    }
    if (std.mem.eql(u8, word, "Handle")) {
        var j = i + 1;
        if (j < limit and tags[j] == .l_paren) {
            while (j < limit and tags[j] != .r_paren) : (j += 1) {}
            if (j < limit) j += 1;
        }
        return .{ .bytes = 4, .alignment = 4, .next_idx = j };
    }
    const sz = scalarBytes(word);
    return .{ .bytes = sz, .alignment = @max(sz, 1), .next_idx = i + 1 };
}

fn scalarBytes(w: []const u8) u64 {
    if (std.mem.eql(u8, w, "u8") or std.mem.eql(u8, w, "i8") or std.mem.eql(u8, w, "bool")) return 1;
    if (std.mem.eql(u8, w, "u16") or std.mem.eql(u8, w, "i16") or std.mem.eql(u8, w, "Frames")) return 2;
    if (std.mem.eql(u8, w, "u64") or std.mem.eql(u8, w, "i64") or std.mem.eql(u8, w, "f64")) return 8;
    if (std.mem.eql(u8, w, "unit")) return 0;
    return 4;
}

fn isWord(tag: lexer.Tag) bool {
    return tag == .ident or (@intFromEnum(tag) >= @intFromEnum(lexer.Tag.kw_pub) and @intFromEnum(tag) <= @intFromEnum(lexer.Tag.kw_none));
}

fn skipLine(source: []const u8, tokens: *const lexer.TokenList, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit) : (i += 1) {
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
    }
    return i;
}

fn alignUp(val: u64, alignment: u64) u64 {
    if (alignment <= 1) return val;
    return (val + alignment - 1) & ~(alignment - 1);
}
