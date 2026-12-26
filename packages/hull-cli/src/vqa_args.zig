//! Strict CLI flag parser for `hull vqa` (`vqa_args.zig`).
//! Rejects NaN, Inf, and out-of-range float thresholds with structured `E_CLI_ARGS`.

const std = @import("std");
const vqa = @import("hull_vqa");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const json_out = @import("json_out.zig");

const DEFAULT_MIN_SSIM: f32 = 0.85;

pub const RegionVarSpec = struct {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    min_var: f32,
};

pub const Options = struct {
    json_mode: bool = false,
    expect_motion: bool = false,
    /// Frames are sparse samples of a sequence, not neighbours in time.
    keyframes: bool = false,
    min_ssim: ?f32 = null,
    max_frozen_ssim: ?f32 = null,
    max_flicker: ?f32 = null,
    max_aliasing: ?f32 = null,
    max_seam_step: ?f32 = null,
    max_tiling: ?f32 = null,
    sheet_max_width: u32 = vqa.DEFAULT_MAX_SHEET_WIDTH,
    raw_dims: ?vqa.Dimensions = null,
    soa_path: ?[]const u8 = null,
    contact_sheet_path: ?[]const u8 = null,
    heatmap_path: ?[]const u8 = null,
    region_vars: std.ArrayList(RegionVarSpec) = .empty,
    norm: ?cli_args.NormalizedArgs = null,

    /// Null disables the SSIM spike oracle. Sparse frames have no default limit, but an explicit
    /// `--min-ssim` always applies.
    pub fn ssimSpikeLimit(self: *const Options) ?f32 {
        if (self.min_ssim) |limit| return limit;
        return if (self.keyframes) null else DEFAULT_MIN_SSIM;
    }

    pub fn deinit(self: *Options, gpa: std.mem.Allocator) void {
        self.region_vars.deinit(gpa);
        if (self.norm) |*n| n.deinit(gpa);
    }
};

fn parseFiniteInRange(raw: []const u8, lo: f32, hi: f32, exclusive_lo: bool) ?f32 {
    const v = std.fmt.parseFloat(f32, raw) catch return null;
    if (!std.math.isFinite(v)) return null;
    if (exclusive_lo) {
        if (v <= lo or v > hi) return null;
    } else {
        if (v < lo or v > hi) return null;
    }
    return v;
}

fn parseRegionVarSpec(raw: []const u8) ?RegionVarSpec {
    const colon = std.mem.indexOfScalar(u8, raw, ':') orelse return null;
    const rect_str = raw[0..colon];
    const min_str = raw[colon + 1 ..];
    const min_var = parseFiniteInRange(min_str, 0.0, std.math.floatMax(f32), false) orelse return null;

    var parts: [4]u32 = undefined;
    var it = std.mem.splitScalar(u8, rect_str, ',');
    var idx: usize = 0;
    while (it.next()) |tok| {
        if (idx >= 4) return null;
        parts[idx] = std.fmt.parseInt(u32, tok, 10) catch return null;
        idx += 1;
    }
    if (idx != 4 or parts[2] == 0 or parts[3] == 0) return null;
    return .{ .x = parts[0], .y = parts[1], .w = parts[2], .h = parts[3], .min_var = min_var };
}

const VQA_VALUE_FLAGS = [_][]const u8{
    "--min-ssim", "--max-frozen-ssim", "--max-flicker", "--max-aliasing",
    "--max-seam-step", "--max-tiling", "--min-region-variance", "--sheet-max-width",
    "--raw", "--soa", "--contact-sheet", "--heatmap",
};

pub fn parseArgs(
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    stdout: anytype,
    opts: *Options,
    paths: *std.ArrayList([]const u8),
) !bool {
    opts.json_mode = json_out.hasFlag(raw_args, "--json");
    opts.norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &VQA_VALUE_FLAGS)) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, opts.json_mode, flag, "vqa");
            return false;
        },
    };
    const args = opts.norm.?.items;
    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--expect-motion")) {
            opts.expect_motion = true;
        } else if (std.mem.eql(u8, a, "--keyframes")) {
            opts.keyframes = true;
        } else if (std.mem.startsWith(u8, a, "--min-ssim=")) {
            opts.min_ssim = parseFiniteInRange(a["--min-ssim=".len..], 0.0, 1.0, false) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --min-ssim float (must be finite in [0.0, 1.0])", "Pass a finite float in [0.0, 1.0], e.g. --min-ssim=0.85.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--max-frozen-ssim=")) {
            opts.max_frozen_ssim = parseFiniteInRange(a["--max-frozen-ssim=".len..], 0.0, 1.0, false) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --max-frozen-ssim float (must be finite in [0.0, 1.0])", "Pass a finite float in [0.0, 1.0], e.g. --max-frozen-ssim=0.999.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--max-flicker=")) {
            opts.max_flicker = parseFiniteInRange(a["--max-flicker=".len..], 0.0, 100.0, false) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --max-flicker float (must be finite in [0.0, 100.0])", "Pass a finite percentage in [0.0, 100.0], e.g. --max-flicker=1.0.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--max-aliasing=")) {
            opts.max_aliasing = parseFiniteInRange(a["--max-aliasing=".len..], 0.0, 100.0, false) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --max-aliasing float (must be finite in [0.0, 100.0])", "Pass a finite percentage in [0.0, 100.0], e.g. --max-aliasing=2.0.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--max-seam-step=")) {
            opts.max_seam_step = parseFiniteInRange(a["--max-seam-step=".len..], 0.0, std.math.floatMax(f32), true) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --max-seam-step float (must be finite > 0.0)", "Pass a finite positive ratio, e.g. --max-seam-step=6.0.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--max-tiling=")) {
            opts.max_tiling = parseFiniteInRange(a["--max-tiling=".len..], 0.0, 1.0, true) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --max-tiling float (must be finite in (0.0, 1.0])", "Pass a finite correlation threshold in (0.0, 1.0], e.g. --max-tiling=0.85.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--sheet-max-width=")) {
            const w = std.fmt.parseInt(u32, a["--sheet-max-width=".len..], 10) catch 0;
            if (w < 16) {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --sheet-max-width integer (must be >= 16)", "Pass a positive width in pixels >= 16, e.g. --sheet-max-width=1024.");
                return false;
            }
            opts.sheet_max_width = w;
        } else if (std.mem.startsWith(u8, a, "--min-region-variance=")) {
            const spec = parseRegionVarSpec(a["--min-region-variance=".len..]) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --min-region-variance spec", "Pass `x,y,w,h:min_var` with w>0, h>0, and finite min_var>=0, e.g. --min-region-variance=0,100,320,80:4.0.");
                return false;
            };
            try opts.region_vars.append(gpa, spec);
        } else if (std.mem.startsWith(u8, a, "--raw=")) {
            opts.raw_dims = vqa.parseDimensions(a["--raw=".len..]) catch {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "invalid --raw dimensions", "Pass <width>x<height>, e.g. --raw=320x180.");
                return false;
            };
        } else if (std.mem.startsWith(u8, a, "--soa=")) {
            const v = a["--soa=".len..];
            if (v.len == 0) {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "empty --soa path", "Pass a JSON spec path: --soa=rects.json.");
                return false;
            }
            opts.soa_path = v;
        } else if (std.mem.startsWith(u8, a, "--contact-sheet=")) {
            const v = a["--contact-sheet=".len..];
            if (v.len == 0) {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "empty --contact-sheet path", "Pass an output PNG path: --contact-sheet=sheet.png.");
                return false;
            }
            opts.contact_sheet_path = v;
        } else if (std.mem.startsWith(u8, a, "--heatmap=")) {
            const v = a["--heatmap=".len..];
            if (v.len == 0) {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "empty --heatmap path", "Pass an output PNG path: --heatmap=heatmap.png.");
                return false;
            }
            opts.heatmap_path = v;
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", a, 1, 1, "unknown flag for `hull vqa`", "Supported flags: --json, --expect-motion, --keyframes, --min-ssim=<f>, --max-frozen-ssim=<f>, --max-flicker=<f>, --max-aliasing=<f>, --max-seam-step=<r>, --max-tiling=<c>, --min-region-variance=<x,y,w,h:v>, --sheet-max-width=<px>, --raw=<w>x<h>, --soa=<rects.json>, --contact-sheet=<out.png>, --heatmap=<out.png>.");
            return false;
        } else {
            try paths.append(gpa, a);
        }
    }
    if (paths.items.len == 0) {
        try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", "", 1, 1, "`hull vqa` requires at least one PNG or .rgba frame", "Run: slab vqa [--json] <frame0.png> [frame1.png ...]");
        return false;
    }
    return true;
}
