//! Tests for WGSL `enable` hoisting, nested block-comment handling, and OOM safety
//! in `wgsl_expand.zig` and `wgsl_expand_enables.zig`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_build = @import("cmd_build.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");
const config_loader = @import("config_loader.zig");
const wgsl_expand = @import("wgsl_expand.zig");

fn countSubstring(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        count += 1;
        pos = idx + needle.len;
    }
    return count;
}

test "standalone f16 structs.wgsl passes hull check --wgsl and @hull-structs hoists/deduplicates enable f16; without shifting line maps" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-wgsl-f16-expand";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const mod_a = dir ++ "/half_a.hull";
    try sys.writeFile(io, mod_a,
        \\gpu hull WeightsA[16] {
        \\  w: [16]Vec4h
        \\}
        \\@shared fn scale_val(x: f32) -> f32 {
        \\  return x * 0.5
        \\}
    );
    const mod_b = dir ++ "/half_b.hull";
    try sys.writeFile(io, mod_b,
        \\gpu hull WeightsB[8] {
        \\  b: [8]Vec2h
        \\}
    );

    // 1. Standalone `hull build --target=wasm` emits structs.wgsl with `enable f16;` passing `hull check --wgsl` cleanly.
    const dist_a = dir ++ "/dist_a";
    var aw_build: Io.Writer.Allocating = .init(gpa);
    defer aw_build.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ mod_a, "--target=wasm", "--out=" ++ dist_a }, &aw_build.writer, null));

    const structs_path = dist_a ++ "/structs.wgsl";
    const structs_src = try sys.readFileAlloc(io, gpa, structs_path);
    defer gpa.free(structs_src);
    try std.testing.expect(std.mem.startsWith(u8, structs_src, "enable f16;\n\n"));

    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", structs_path }, &aw_chk.writer, null));
    var p_chk = try std.json.parseFromSlice(std.json.Value, gpa, aw_chk.written(), .{});
    defer p_chk.deinit();
    try std.testing.expect(p_chk.value.object.get("ok").?.bool);
    try std.testing.expect(p_chk.value.object.get("enable_f16").?.bool);
    try std.testing.expectEqual(@as(usize, 0), p_chk.value.object.get("diagnostics").?.array.items.len);

    // 2. Mid-file `@hull-structs` (after `const`) + duplicate f16 modules -> hoists ONE `enable f16;` to top before `const`, none inside begin/end!
    const shader_mid = dir ++ "/mid_hoist.wgsl";
    const mid_src =
        \\const SCALE: f32 = 2.0;
        \\// @hull-structs "./half_a.hull"
        \\// @hull-structs "./half_b.hull"
        \\@group(0) @binding(0) var<storage, read> wa: WeightsASlab;
        \\@group(0) @binding(1) var<storage, read> wb: WeightsBSlab;
        \\@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
        \\@compute @workgroup_size(16)
        \\fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  out_buf[gid.x] = scale_val(f32(wa.w[gid.x].x)) * SCALE + f32(wb.b[gid.x & 7u].x);
        \\}
    ;
    try sys.writeFile(io, shader_mid, mid_src);

    var cfg: config_loader.SlabConfig = .{};
    defer cfg.deinit(gpa);
    var cache: wgsl_expand.StructsCache = .empty;
    defer wgsl_expand.deinitCache(gpa, &cache);
    var diags: std.ArrayList(wgsl_expand.ExpandDiag) = .empty;
    defer {
        for (diags.items) |d| d.deinit(gpa);
        diags.deinit(gpa);
    }

    var exp_mid = (try wgsl_expand.expandWgsl(io, gpa, shader_mid, mid_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_mid.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, exp_mid.source, "enable f16;\nconst SCALE"));
    try std.testing.expectEqual(@as(usize, 1), countSubstring(exp_mid.source, "enable f16;"));
    const begin_pos = std.mem.indexOf(u8, exp_mid.source, "// --- begin @hull-structs").?;
    try std.testing.expect(std.mem.indexOfPos(u8, exp_mid.source, begin_pos, "enable f16;") == null);

    var aw_mid: Io.Writer.Allocating = .init(gpa);
    defer aw_mid.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", shader_mid }, &aw_mid.writer, null));
    var p_mid = try std.json.parseFromSlice(std.json.Value, gpa, aw_mid.written(), .{});
    defer p_mid.deinit();
    try std.testing.expect(p_mid.value.object.get("ok").?.bool);
    try std.testing.expect(p_mid.value.object.get("enable_f16").?.bool);
    try std.testing.expectEqual(@as(usize, 0), p_mid.value.object.get("diagnostics").?.array.items.len);

    // 3. Consumer shader ALREADY declaring `enable f16;` -> zero duplicate `enable f16;`!
    const shader_dup = dir ++ "/already_f16.wgsl";
    const dup_src =
        \\enable f16;
        \\// @hull-structs "./half_a.hull"
        \\@group(0) @binding(0) var<storage, read> wa: WeightsASlab;
        \\@compute @workgroup_size(1) fn main() { let _v = wa.w[0]; }
    ;
    try sys.writeFile(io, shader_dup, dup_src);
    var exp_dup = (try wgsl_expand.expandWgsl(io, gpa, shader_dup, dup_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_dup.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), countSubstring(exp_dup.source, "enable f16;"));

    // 4. Consumer shader declaring `enable subgroups;` (without f16) -> hoists `enable f16;` cleanly alongside `enable subgroups;`,
    //    AND preserves exact user line numbers for diagnostics after the expanded block!
    const shader_sg = dir ++ "/subgroups_plus_f16.wgsl";
    const sg_src =
        \\enable subgroups;
        \\// @hull-structs "./half_a.hull"
        \\@group(0) @binding(0) var<storage, read> wa: WeightsASlab;
        \\@group(0) @binding(0) var<storage, read> wa2: WeightsASlab;
        \\@compute @workgroup_size(16)
        \\fn main(@builtin(local_invocation_index) lid: u32) {
        \\  let _s = subgroupAdd(f32(wa.w[lid].x) + f32(wa2.w[lid].x));
        \\}
    ;
    try sys.writeFile(io, shader_sg, sg_src);
    var exp_sg = (try wgsl_expand.expandWgsl(io, gpa, shader_sg, sg_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_sg.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, exp_sg.source, "enable f16;\nenable subgroups;\n"));
    try std.testing.expectEqual(@as(usize, 1), countSubstring(exp_sg.source, "enable f16;"));
    try std.testing.expectEqual(@as(usize, 1), countSubstring(exp_sg.source, "enable subgroups;"));

    var aw_sg: Io.Writer.Allocating = .init(gpa);
    defer aw_sg.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", shader_sg }, &aw_sg.writer, null));
    var p_sg = try std.json.parseFromSlice(std.json.Value, gpa, aw_sg.written(), .{});
    defer p_sg.deinit();
    try std.testing.expect(p_sg.value.object.get("enable_f16").?.bool);
    try std.testing.expect(p_sg.value.object.get("enable_subgroups").?.bool);
    const sg_diag = p_sg.value.object.get("diagnostics").?.array.items[0].object;
    try std.testing.expectEqualStrings("E_WGSL_DUPLICATE_BINDING", sg_diag.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 4), sg_diag.get("line").?.integer);

    // 5. Consumer shader declaring `enable f16, subgroups;` -> does NOT hoist a second `enable f16;`!
    const shader_combo = dir ++ "/combo_enable.wgsl";
    const combo_src =
        \\enable f16, subgroups;
        \\// @hull-structs "./half_a.hull"
        \\@group(0) @binding(0) var<storage, read> wa: WeightsASlab;
        \\@compute @workgroup_size(1) fn main() { let _v = subgroupAdd(f32(wa.w[0].x)); }
    ;
    try sys.writeFile(io, shader_combo, combo_src);
    var exp_combo = (try wgsl_expand.expandWgsl(io, gpa, shader_combo, combo_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_combo.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, exp_combo.source, "enable f16, subgroups;\n"));
    try std.testing.expectEqual(@as(usize, 0), countSubstring(exp_combo.source, "enable f16;"));
}

test "wgsl_expand ignores commented-out @hull-structs inside nested /* */ blocks and recognizes enable /* comment */ f16;" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-wgsl-comment-edge";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    try sys.writeFile(io, dir ++ "/half.hull",
        \\gpu hull HalfBuf[8] { v: [8]Vec4h }
    );

    var cfg: config_loader.SlabConfig = .{};
    defer cfg.deinit(gpa);
    var cache: wgsl_expand.StructsCache = .empty;
    defer wgsl_expand.deinitCache(gpa, &cache);
    var diags: std.ArrayList(wgsl_expand.ExpandDiag) = .empty;
    defer {
        for (diags.items) |d| d.deinit(gpa);
        diags.deinit(gpa);
    }

    // 1. Commented-out directive inside multiline and nested /* ... */ block comments -> ignored completely!
    const commented_shader = dir ++ "/commented.wgsl";
    const commented_src =
        \\/*
        \\/* nested */
        \\// @hull-structs "./half.hull"
        \\*/
        \\@compute @workgroup_size(1) fn main() {}
    ;
    try sys.writeFile(io, commented_shader, commented_src);
    try std.testing.expect(!wgsl_expand.hasDirective(commented_src));
    var exp_c = (try wgsl_expand.expandWgsl(io, gpa, commented_shader, commented_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_c.deinit(gpa);
    try std.testing.expectEqualStrings(commented_src, exp_c.source);
    try std.testing.expectEqual(@as(usize, 0), countSubstring(exp_c.source, "enable f16;"));
    try std.testing.expectEqual(@as(usize, 0), exp_c.specs.len);

    // 2. Line comment containing `/*` does NOT suppress a following active directive.
    const line_cm_shader = dir ++ "/line_cm.wgsl";
    const line_cm_src =
        \\// /* not a block comment
        \\// @hull-structs "./half.hull"
        \\@group(0) @binding(0) var<storage, read> hb: HalfBufSlab;
        \\@compute @workgroup_size(1) fn main() { let _v = hb.v[0]; }
    ;
    try sys.writeFile(io, line_cm_shader, line_cm_src);
    try std.testing.expect(wgsl_expand.hasDirective(line_cm_src));
    var exp_lc = (try wgsl_expand.expandWgsl(io, gpa, line_cm_shader, line_cm_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_lc.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), countSubstring(exp_lc.source, "enable f16;"));
    try std.testing.expect(std.mem.indexOf(u8, exp_lc.source, "struct HalfBufSlab") != null);

    // 3. `enable /* half */ f16;` and nested `enable /* a /* b */ */ f16, /* sg */ subgroups;` do NOT duplicate `enable f16;`!
    const inline_cm_shader = dir ++ "/inline_cm_enable.wgsl";
    const inline_cm_src =
        \\enable /* half */ f16;
        \\// @hull-structs "./half.hull"
        \\@group(0) @binding(0) var<storage, read> hb: HalfBufSlab;
        \\@compute @workgroup_size(1) fn main() { let _v = hb.v[0]; }
    ;
    try sys.writeFile(io, inline_cm_shader, inline_cm_src);
    var exp_ic = (try wgsl_expand.expandWgsl(io, gpa, inline_cm_shader, inline_cm_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_ic.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, exp_ic.source, "enable /* half */ f16;\n"));
    try std.testing.expectEqual(@as(usize, 0), countSubstring(exp_ic.source, "enable f16;"));

    const nested_cm_shader = dir ++ "/nested_cm_enable.wgsl";
    const nested_cm_src =
        \\enable /* outer /* inner */ */ f16, /* sg */ subgroups;
        \\// @hull-structs "./half.hull"
        \\@group(0) @binding(0) var<storage, read> hb: HalfBufSlab;
        \\@compute @workgroup_size(1) fn main() { let _v = hb.v[0]; }
    ;
    try sys.writeFile(io, nested_cm_shader, nested_cm_src);
    var exp_nc = (try wgsl_expand.expandWgsl(io, gpa, nested_cm_shader, nested_cm_src, &cfg, null, &cache, &diags)) orelse return error.ExpandFailed;
    defer exp_nc.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, exp_nc.source, "enable /* outer /* inner */ */ f16, /* sg */ subgroups;\n"));
    try std.testing.expectEqual(@as(usize, 0), countSubstring(exp_nc.source, "enable f16;"));
}

test "expandWgsl with enable f16; hoisting is OOM-safe across every allocation point (zero double-free, zero leak)" {
    const io, const base_gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-wgsl-expand-oom";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    try sys.writeFile(io, dir ++ "/half_a.hull",
        \\gpu hull HalfOomA[8] { v: [8]Vec4h }
    );
    try sys.writeFile(io, dir ++ "/half_b.hull",
        \\gpu hull HalfOomB[8] { w: [8]Vec4h }
    );
    const shader = dir ++ "/hoist.wgsl";
    const src =
        \\const C: f32 = 1.0;
        \\// @hull-structs "./half_a.hull"
        \\const MID: f32 = 2.0;
        \\// @hull-structs "./half_b.hull"
        \\@group(0) @binding(0) var<storage, read> ha: HalfOomASlab;
        \\@group(0) @binding(1) var<storage, read> hb: HalfOomBSlab;
        \\@compute @workgroup_size(1) fn main() { let _v = ha.v[0] + hb.w[0]; }
    ;
    try sys.writeFile(io, shader, src);

    // Pre-warm structs cache once so FailingAllocator exhaustively covers every allocation inside
    // expandWgsl (especially specs.append, stripEnablesFromStructs, prefixed build, segments.insert, toOwnedSlice).
    var cfg: config_loader.SlabConfig = .{};
    defer cfg.deinit(base_gpa);
    var warm_cache: wgsl_expand.StructsCache = .empty;
    defer wgsl_expand.deinitCache(base_gpa, &warm_cache);
    var warm_diags: std.ArrayList(wgsl_expand.ExpandDiag) = .empty;
    defer {
        for (warm_diags.items) |d| d.deinit(base_gpa);
        warm_diags.deinit(base_gpa);
    }
    var warm_exp = (try wgsl_expand.expandWgsl(io, base_gpa, shader, src, &cfg, null, &warm_cache, &warm_diags)) orelse return error.ExpandFailed;
    defer warm_exp.deinit(base_gpa);
    try std.testing.expect(std.mem.startsWith(u8, warm_exp.source, "enable f16;\nconst C"));

    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_index });
        const alloc = fa.allocator();
        var diags: std.ArrayList(wgsl_expand.ExpandDiag) = .empty;
        defer {
            for (diags.items) |d| d.deinit(alloc);
            diags.deinit(alloc);
        }
        const res = wgsl_expand.expandWgsl(io, alloc, shader, src, &cfg, null, &warm_cache, &diags);
        if (res) |opt| {
            var exp = opt orelse return error.ExpandFailed;
            defer exp.deinit(alloc);
            try std.testing.expect(std.mem.startsWith(u8, exp.source, "enable f16;\nconst C"));
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
        if (fail_index > 1000) return error.TooManyAllocations;
    }
    try std.testing.expect(fail_index > 5);
}
