//! Intrinsic leaf geometry, unbreakable `nowrap`/`pre` text measurement, and
//! min-content / preferred-width estimators for `layout_box.zig`.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;

pub const Size = struct { w: f32, h: f32 };
pub const LineMetrics = struct { max_len: usize, lines: usize };

pub fn clampOpt(val: f32, min_v: f32, max_opt: ?f32) f32 {
    var out = @max(val, min_v);
    if (max_opt) |mv| out = @min(out, mv);
    return out;
}

pub fn isPreOrCodeTag(tag: []const u8) bool {
    return std.ascii.eqlIgnoreCase(tag, "Pre") or std.ascii.eqlIgnoreCase(tag, "Code");
}

pub fn isUnbreakableNode(dom: *const HeadlessDom, node_id: u32) bool {
    var cur: ?u32 = node_id;
    while (cur) |cid| {
        const cn = &dom.nodes.items[cid];
        switch (cn.style.white_space) {
            .nowrap, .pre => return true,
            .normal, .pre_wrap => return false,
            .unset => {},
        }
        if (cn.kind == .badge or isPreOrCodeTag(cn.tag_name)) return true;
        cur = cn.parent;
    }
    return false;
}

pub fn measureLines(text: []const u8) LineMetrics {
    var max_len: usize = 0;
    var cur_len: usize = 0;
    var lines: usize = 1;
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '\n') {
            if (cur_len > max_len) max_len = cur_len;
            cur_len = 0;
            lines += 1;
            i += 1;
        } else if (text[i] == '\\' and i + 1 < text.len and text[i + 1] == 'n') {
            if (cur_len > max_len) max_len = cur_len;
            cur_len = 0;
            lines += 1;
            i += 2;
        } else {
            cur_len += 1;
            i += 1;
        }
    }
    if (cur_len > max_len) max_len = cur_len;
    return .{ .max_len = max_len, .lines = lines };
}

pub fn longestWordLen(text: []const u8) usize {
    var max_w: usize = 0;
    var cur: usize = 0;
    for (text) |c| {
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            if (cur > max_w) max_w = cur;
            cur = 0;
        } else {
            cur += 1;
            if (c == '-') {
                if (cur > max_w) max_w = cur;
                cur = 0;
            }
        }
    }
    if (cur > max_w) max_w = cur;
    return max_w;
}

pub fn intrinsicUnbreakableWidth(n: *const HeadlessNode) f32 {
    const border_x = n.style.border_w * 2.0;
    const pad_x = if (n.style.pad_x > 0) n.style.pad_x else 12.0;
    if (n.has_dynamic_text) {
        return switch (n.kind) {
            .badge => @max(48.0, n.style.min_w),
            .button => @max(64.0, n.style.min_w),
            .heading => @max(80.0, n.style.min_w),
            .text, .label => @max(24.0, n.style.min_w),
            else => @max(n.style.min_w, pad_x * 2.0 + 32.0),
        };
    }
    const text = if (n.name.len > 0) n.name else n.value_text;
    const lm = measureLines(text);
    const line_w = @as(f32, @floatFromInt(lm.max_len)) * (n.style.font_size * 0.62);
    return switch (n.kind) {
        .badge => @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 22.0) + border_x, @max(48.0, n.style.min_w)),
        .button => @max(@max(line_w + pad_x * 2.0 + border_x, 64.0), n.style.min_w),
        .heading => @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 16.0) + border_x, @max(80.0, n.style.min_w)),
        .text, .label => @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 12.0) + border_x, @max(24.0, n.style.min_w)),
        else => @max(line_w + pad_x * 2.0 + border_x, @max(n.style.min_w, pad_x * 2.0 + 32.0)),
    };
}

pub fn estimatePreferredWidth(dom: *const HeadlessDom, node_id: u32, max_w: f32) f32 {
    const n = &dom.nodes.items[node_id];
    if (n.style.w) |w| return @min(w, max_w);
    if (n.first_child == null or n.is_gpu_canvas) {
        const unbreakable = isUnbreakableNode(dom, node_id);
        const sz = intrinsicLeafSize(n, max_w, unbreakable);
        return if (unbreakable and !n.style.clips_x) sz.w else @min(sz.w, max_w);
    }
    if (n.style.min_w > 0) return @min(n.style.min_w, max_w);
    if (n.style.dir == .row) {
        var sum: f32 = n.style.pad_x * 2.0;
        var count: u32 = 0;
        var ch = n.first_child;
        while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
            if (dom.nodes.items[cid].hidden) continue;
            sum += estimatePreferredWidth(dom, cid, max_w);
            count += 1;
        }
        if (count > 1) sum += n.style.gap * @as(f32, @floatFromInt(count - 1));
        return if (!n.style.wrap and !n.style.clips_x) @max(sum, 80.0) else @min(@max(sum, 80.0), max_w);
    }
    var max_cw: f32 = 0;
    var ch = n.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        if (dom.nodes.items[cid].hidden) continue;
        const cw = estimatePreferredWidth(dom, cid, max_w);
        if (cw > max_cw) max_cw = cw;
    }
    return @min(@max(max_cw + n.style.pad_x * 2.0, @max(n.style.min_w, 120.0)), max_w);
}

pub fn estimateMinContentWidth(dom: *const HeadlessDom, node_id: u32) f32 {
    const n = &dom.nodes.items[node_id];
    if (n.style.w) |w| return clampOpt(w, n.style.min_w, n.style.max_w);
    if (n.style.clips_x) return n.style.min_w;
    if (n.first_child == null or n.is_gpu_canvas) {
        if (isUnbreakableNode(dom, node_id)) return @max(intrinsicUnbreakableWidth(n), n.style.min_w);
        const text = if (n.name.len > 0) n.name else n.value_text;
        const char_w = n.style.font_size * 0.62;
        const word_w = @as(f32, @floatFromInt(longestWordLen(text))) * char_w;
        const pad_x = if (n.style.pad_x > 0) n.style.pad_x else 12.0;
        const border_x = n.style.border_w * 2.0;
        return switch (n.kind) {
            .button => if (n.has_dynamic_text)
                @max(64.0, n.style.min_w)
            else
                @max(@max(word_w + pad_x * 2.0 + border_x, 64.0), n.style.min_w),
            .checkbox, .switch_el => @max(@max(word_w + 48.0, 96.0), n.style.min_w),
            .text, .label, .heading => if (n.has_dynamic_text)
                n.style.min_w
            else
                @max(word_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 12.0) + border_x, n.style.min_w),
            .avatar => @max(36.0, n.style.min_w),
            .separator => 1.0,
            else => n.style.min_w,
        };
    }
    const chrome = n.style.pad_x * 2.0 + n.style.border_w * 2.0;
    if (n.style.dir == .row and !n.style.wrap) {
        var sum: f32 = chrome;
        var count: u32 = 0;
        var ch = n.first_child;
        while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
            if (dom.nodes.items[cid].hidden) continue;
            sum += estimateMinContentWidth(dom, cid);
            count += 1;
        }
        if (count > 1) sum += n.style.gap * @as(f32, @floatFromInt(count - 1));
        return @max(sum, n.style.min_w);
    }
    var max_cw: f32 = 0;
    var ch = n.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        if (dom.nodes.items[cid].hidden) continue;
        const cw = estimateMinContentWidth(dom, cid);
        if (cw > max_cw) max_cw = cw;
    }
    return @max(max_cw + chrome, n.style.min_w);
}

pub fn intrinsicLeafSize(n: *const HeadlessNode, avail_w: f32, unbreakable: bool) Size {
    const text = if (n.name.len > 0) n.name else n.value_text;
    const lm = measureLines(text);
    const char_w: f32 = n.style.font_size * 0.62;
    const text_w: f32 = @as(f32, @floatFromInt(text.len)) * char_w;
    const line_w: f32 = @as(f32, @floatFromInt(lm.max_len)) * char_w;
    const pad_x = if (n.style.pad_x > 0) n.style.pad_x else 12.0;
    const pad_y = if (n.style.pad_y > 0) n.style.pad_y else 6.0;
    const border_x = n.style.border_w * 2.0;
    const no_clamp = unbreakable and !n.style.clips_x and !n.has_dynamic_text;

    return switch (n.kind) {
        .canvas => .{ .w = @min(avail_w, @max(n.style.min_w, 460.0)), .h = n.style.h orelse 240.0 },
        .separator => if (std.mem.eql(u8, n.orientation, "vertical"))
            .{ .w = 1.0, .h = @max(n.style.min_h, 24.0) }
        else
            .{ .w = avail_w, .h = 1.0 },
        .button => blk: {
            const raw = if (n.has_dynamic_text) @max(64.0, n.style.min_w) else @max(@max(line_w + pad_x * 2.0 + border_x, 64.0), n.style.min_w);
            break :blk .{ .w = if (no_clamp) raw else @min(avail_w, raw), .h = @max(n.style.min_h, 36.0) };
        },
        .checkbox, .switch_el => .{ .w = @min(avail_w, @max(text_w + 48.0, 96.0)), .h = @max(n.style.min_h, 34.0) },
        .slider => .{ .w = @min(avail_w, @max(n.style.min_w, 240.0)), .h = @max(n.style.min_h, 24.0) },
        .input, .select_el => .{ .w = @min(avail_w, @max(n.style.min_w, 220.0)), .h = @max(n.style.min_h, 38.0) },
        .textarea => .{ .w = @min(avail_w, @max(n.style.min_w, 260.0)), .h = @max(n.style.min_h, 88.0) },
        .progress => .{ .w = @min(avail_w, @max(n.style.min_w, 200.0)), .h = @max(n.style.min_h, 12.0) },
        .heading => blk: {
            const raw = if (n.has_dynamic_text) @max(80.0, n.style.min_w) else @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 16.0) + border_x, 80.0);
            break :blk .{ .w = if (no_clamp) raw else @min(avail_w, raw), .h = @max(n.style.font_size * 1.4, 28.0) };
        },
        .badge => blk: {
            const raw = if (n.has_dynamic_text) @max(48.0, n.style.min_w) else @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 22.0) + border_x, 48.0);
            break :blk .{ .w = if (no_clamp) raw else @min(avail_w, raw), .h = 24.0 };
        },
        .avatar => .{ .w = 36.0, .h = 36.0 },
        .text, .label => blk: {
            const raw = @max(line_w + (if (n.style.pad_x > 0) n.style.pad_x * 2.0 else 12.0) + border_x, 24.0);
            const w = if (no_clamp) raw else @min(avail_w, raw);
            const lines_f: f32 = @floatFromInt(lm.lines);
            const lines = if (no_clamp) lines_f else @max(lines_f, if (avail_w > 1.0 and text_w > avail_w) @ceil(text_w / avail_w) else 1.0);
            break :blk .{ .w = w, .h = @max(lines * (n.style.font_size * 1.4), 20.0) };
        },
        else => blk: {
            if (text.len > 0 and (unbreakable or isPreOrCodeTag(n.tag_name))) {
                const raw = @max(line_w + pad_x * 2.0 + border_x, @max(n.style.min_w, pad_x * 2.0 + 32.0));
                const lines_f: f32 = @floatFromInt(lm.lines);
                break :blk .{ .w = if (no_clamp) raw else @min(avail_w, raw), .h = @max(n.style.min_h, pad_y * 2.0 + lines_f * (n.style.font_size * 1.4)) };
            }
            break :blk .{ .w = @min(avail_w, @max(n.style.min_w, pad_x * 2.0 + 32.0)), .h = @max(n.style.min_h, pad_y * 2.0 + 20.0) };
        },
    };
}
