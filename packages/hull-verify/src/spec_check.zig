//! Declarative `spec` verifier:
//! - Parses and evaluates `capability name when ...` browser/platform version predicates
//!   against a target matrix (`E_PLATFORM_UNSUPPORTED` with exact counterexample e.g. `safari == 18`)
//! - Checks `hitch` ops with `consume` parameters declare matching `ensures released(...)` (`E_RESOURCE_LEAK`)
//! - Checks `response_header(...)` preconditions (`E_HEADER_PRECONDITION`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const spec_linear = @import("spec_linear.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub const Browser = enum {
    chrome,
    safari,
    firefox,

    pub fn name(self: Browser) []const u8 {
        return switch (self) {
            .chrome => "chrome",
            .safari => "safari",
            .firefox => "firefox",
        };
    }
};

pub const TargetEnv = struct {
    browser: Browser,
    version: u32,
    gpu_blocklisted: bool = false,
};

pub const HeaderPair = struct {
    name: []const u8,
    value: []const u8,
};

pub const SpecOptions = struct {
    targets: []const TargetEnv = &default_targets,
    response_headers: ?[]const HeaderPair = null,
};

pub const default_targets = [_]TargetEnv{
    .{ .browser = .chrome, .version = 120, .gpu_blocklisted = false },
    .{ .browser = .safari, .version = 18, .gpu_blocklisted = false },
    .{ .browser = .firefox, .version = 128, .gpu_blocklisted = false },
};

const CapabilitySpan = struct {
    name: []const u8,
    tok: u32,
    expr_start: usize,
    expr_end: usize,
};

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    options: SpecOptions,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k == .hitch) {
            try spec_linear.checkHitchBody(gpa, source, tokens, body_starts[di] + 1, end_toks[di] -| 1, options, sink);
            continue;
        }
        if (k != .spec) continue;

        const spec_name = unit.pool.slice(name_ids[di]);
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;

        var caps: std.ArrayList(CapabilitySpan) = .empty;
        defer caps.deinit(gpa);

        var ti = b_start;
        while (ti < b_end) {
            if (tags[ti] == .comment) {
                ti += 1;
                continue;
            }
            if (tags[ti] == .kw_capability) {
                const cap_tok: u32 = @intCast(ti);
                const cname_i = scan.skipComments(tags, ti + 1, b_end);
                const cname = if (cname_i < b_end and tags[cname_i] == .ident)
                    lexer.sliceOf(source, tokens, cname_i)
                else
                    "";
                const when_i = scan.skipComments(tags, cname_i + 1, b_end);
                const expr_start = if (when_i < b_end and tags[when_i] == .kw_when) when_i + 1 else when_i;
                const expr_end = findCapabilityEnd(tags, expr_start, b_end);
                try caps.append(gpa, .{
                    .name = cname,
                    .tok = cap_tok,
                    .expr_start = expr_start,
                    .expr_end = expr_end,
                });
                ti = expr_end;
                continue;
            }
            if (tags[ti] == .kw_hitch) {
                var brace_i = ti + 1;
                while (brace_i < b_end and tags[brace_i] != .l_brace) : (brace_i += 1) {}
                if (brace_i < b_end) {
                    if (scan.findMatchingBrace(tags, brace_i, b_end + 1)) |close_i| {
                        try spec_linear.checkHitchBody(gpa, source, tokens, brace_i + 1, close_i, options, sink);
                        ti = close_i + 1;
                        continue;
                    }
                }
            }
            ti += 1;
        }

        // Verify capability target matrix coverage across the spec's capability set.
        if (caps.items.len > 0) {
            for (options.targets) |target| {
                var covered = false;
                for (caps.items) |cap| {
                    if (evalCapabilityExpr(source, tokens, cap.expr_start, cap.expr_end, target)) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) {
                    const tok_i = caps.items[0].tok;
                    const bs = starts[tok_i];
                    const be: u32 = @intCast(lexer.tokenEnd(source, tags[tok_i], bs));
                    const ce = try sink.allocPrint(gpa, "{s} == {d}", .{ target.browser.name(), target.version });
                    const tip = try sink.allocPrint(gpa, "Add a fallback `capability` in `spec {s}` covering {s} {d} or narrow your target matrix.", .{
                        spec_name,
                        target.browser.name(),
                        target.version,
                    });
                    try sink.emit(
                        gpa,
                        source,
                        bs,
                        be,
                        "E_PLATFORM_UNSUPPORTED",
                        "target browser has no matching capability coverage in spec",
                        ce,
                        tip,
                        null,
                    );
                }
            }
        }
        _ = name_toks;
    }
}

pub fn evalCapabilityExpr(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    env: TargetEnv,
) bool {
    var p: ExprParser = .{
        .source = source,
        .tokens = tokens,
        .tags = tokens.items(.tag),
        .pos = start,
        .end = end,
        .env = env,
    };
    return p.parseOr();
}

const ExprParser = struct {
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    pos: usize,
    end: usize,
    env: TargetEnv,

    fn skip(self: *ExprParser) void {
        while (self.pos < self.end and self.tags[self.pos] == .comment) : (self.pos += 1) {}
    }

    fn parseOr(self: *ExprParser) bool {
        var acc = self.parseAnd();
        while (true) {
            self.skip();
            if (self.pos < self.end and self.tags[self.pos] == .kw_or) {
                self.pos += 1;
                const rhs = self.parseAnd();
                acc = acc or rhs;
            } else break;
        }
        return acc;
    }

    fn parseAnd(self: *ExprParser) bool {
        var acc = self.parseNot();
        while (true) {
            self.skip();
            if (self.pos < self.end and self.tags[self.pos] == .kw_and) {
                self.pos += 1;
                const rhs = self.parseNot();
                acc = acc and rhs;
            } else break;
        }
        return acc;
    }

    fn parseNot(self: *ExprParser) bool {
        self.skip();
        if (self.pos < self.end and self.tags[self.pos] == .kw_not) {
            self.pos += 1;
            return !self.parseNot();
        }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *ExprParser) bool {
        self.skip();
        if (self.pos >= self.end) return false;
        const tag = self.tags[self.pos];

        if (tag == .l_paren) {
            self.pos += 1;
            const inner = self.parseOr();
            self.skip();
            if (self.pos < self.end and self.tags[self.pos] == .r_paren) self.pos += 1;
            return inner;
        }
        if (tag == .kw_true) {
            self.pos += 1;
            return true;
        }
        if (tag == .kw_false) {
            self.pos += 1;
            return false;
        }
        if (tag == .ident) {
            const word = lexer.sliceOf(self.source, self.tokens, self.pos);
            self.pos += 1;

            if (std.mem.eql(u8, word, "gpu_blocklisted")) {
                return self.env.gpu_blocklisted;
            }

            const browser_opt: ?Browser = if (std.mem.eql(u8, word, "chrome"))
                .chrome
            else if (std.mem.eql(u8, word, "safari"))
                .safari
            else if (std.mem.eql(u8, word, "firefox"))
                .firefox
            else
                null;

            if (browser_opt) |browser| {
                self.skip();
                if (self.pos >= self.end) return self.env.browser == browser;
                const op = self.tags[self.pos];
                const is_cmp = op == .gt_eq or op == .gt or op == .lt_eq or op == .lt or op == .eq_eq or op == .bang_eq;
                if (!is_cmp) return self.env.browser == browser;
                self.pos += 1;
                self.skip();
                var rhs_ver: u32 = 0;
                if (self.pos < self.end and self.tags[self.pos] == .number) {
                    rhs_ver = ast.parseUnsignedStripUnderscore(lexer.sliceOf(self.source, self.tokens, self.pos)) orelse 0;
                    self.pos += 1;
                }
                if (self.env.browser != browser) return false;
                return switch (op) {
                    .gt_eq => self.env.version >= rhs_ver,
                    .gt => self.env.version > rhs_ver,
                    .lt_eq => self.env.version <= rhs_ver,
                    .lt => self.env.version < rhs_ver,
                    .eq_eq => self.env.version == rhs_ver,
                    .bang_eq => self.env.version != rhs_ver,
                    else => false,
                };
            }
            return false;
        }

        self.pos += 1;
        return false;
    }
};

fn findCapabilityEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var pdepth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) {
            pdepth += 1;
        } else if (tags[i] == .r_paren and pdepth > 0) {
            pdepth -= 1;
        } else if (pdepth == 0 and (tags[i] == .kw_capability or tags[i] == .kw_hitch)) {
            return i;
        }
    }
    return limit;
}
