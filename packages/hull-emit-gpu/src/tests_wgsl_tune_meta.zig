//! Unit tests for `wgsl_tune_meta.zig` (`// @hull-tune-meta {...}` extraction & strict token-level validation).

const std = @import("std");
const gpu = @import("root.zig");
const wchk = gpu.wgsl_check;

test "wgsl_check extracts valid @hull-tune-meta with vec4 and ignores comments inside block comments" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\struct BodiesSlab { _len: u32, x: array<f32, 64> }
        \\@group(0) @binding(0) var<storage, read_write> _tbl_Bodies: BodiesSlab;
        \\/*
        \\// @hull-tune-meta {invalid json inside block comment must be ignored}
        \\*/
        \\const _hull_items_integrate: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"integrate","itemsEntryPoint":"integrate_items","vec4EntryPoint":"integrate_vec4","workgroups":[32,64,128,256],"items":[1,2,4],"vecs":[1,4],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:integrate */","itemsMarker":"const _hull_items_integrate: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:integrate */
        \\fn integrate(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {
        \\  if (_hull_gid.x >= _tbl_Bodies._len) { return; }
        \\  _tbl_Bodies.x[_hull_gid.x] += 1.0;
        \\}
        \\@compute @workgroup_size(64) /* @hull-tune:integrate */
        \\fn integrate_items(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {
        \\  for (var _hull_k: u32 = 0u; _hull_k < _hull_items_integrate; _hull_k = _hull_k + 1u) {
        \\    let _hull_idx: u32 = _hull_gid.x * _hull_items_integrate + _hull_k;
        \\    if (_hull_idx >= _tbl_Bodies._len) { break; }
        \\    _tbl_Bodies.x[_hull_idx] += 1.0;
        \\  }
        \\}
        \\@compute @workgroup_size(64) /* @hull-tune:integrate */
        \\fn integrate_vec4(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {
        \\  for (var _hull_k: u32 = 0u; _hull_k < _hull_items_integrate; _hull_k = _hull_k + 1u) {
        \\    let _hull_base: u32 = (_hull_gid.x * _hull_items_integrate + _hull_k) * 4u;
        \\    if (_hull_base >= _tbl_Bodies._len) { break; }
        \\    _tbl_Bodies.x[_hull_base] += 1.0;
        \\  }
        \\}
    ;

    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 1), rep.tune_spaces.items.len);
    const ts = rep.tune_spaces.items[0];
    try std.testing.expectEqualStrings("integrate", ts.entry_point);
    try std.testing.expectEqualStrings("integrate_items", ts.items_entry_point.?);
    try std.testing.expectEqualStrings("integrate_vec4", ts.vec4_entry_point.?);
    try std.testing.expectEqualSlices(u32, &.{ 32, 64, 128, 256 }, ts.wgSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4 }, ts.itemSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 4 }, ts.vecSlice());
    try std.testing.expectEqual(@as(u32, 64), ts.default_workgroup);
    try std.testing.expectEqual(@as(u8, 1), ts.default_items);
    try std.testing.expectEqual(@as(u8, 1), ts.default_vec);
    try std.testing.expectEqualStrings("@workgroup_size(64) /* @hull-tune:integrate */", ts.wg_marker);
    try std.testing.expectEqualStrings("const _hull_items_integrate: u32 = 1u;", ts.items_marker);
    try std.testing.expect(ts.bit_exact);
}

test "wgsl_check rejects malformed, mismatched, comment-only, or wrong-owner @hull-tune-meta" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        // 1. malformed JSON
        \\// @hull-tune-meta {bad json}
        \\@compute @workgroup_size(64) fn cs() {}
        ,
        // 2. unknown entryPoint
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"missing","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:missing */","itemsMarker":"const _hull_items_missing: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) fn cs() {}
        ,
        // 3. vec=4 without vec4EntryPoint
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1,4],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */
        \\fn cs() {}
        ,
        // 4. malformed / non-canonical wgMarker
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64)","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) fn cs() {}
        ,
        // 5. wrong owner: kernel A's metadata claims kernel B's wgMarker
        \\const _hull_items_a: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"a","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:a */","itemsMarker":"const _hull_items_a: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) fn a() {}
        \\@compute @workgroup_size(64) /* @hull-tune:a */ fn b() {}
        ,
        // 6. wrong number: defaultWorkgroup=64 but entry point has @workgroup_size(128)
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64,128],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(128) /* @hull-tune:cs */ fn cs() {}
        ,
        // 7. comment-only itemsMarker (not a real top-level const declaration)
        \\// const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        ,
        // 8. vec4EntryPoint missing matching wgMarker
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","vec4EntryPoint":"cs_vec4","workgroups":[64],"items":[1],"vecs":[1,4],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        \\@compute @workgroup_size(64) fn cs_vec4() {}
        ,
        // 9. bitExact false
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":false}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        ,
        // 10. duplicate wgMarker on an unrelated kernel
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn other() {}
        ,
        // 11. itemsEntryPoint missing matching wgMarker
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","itemsEntryPoint":"cs_items","workgroups":[64],"items":[1,2],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        \\@compute @workgroup_size(64) fn cs_items() {}
        ,
        // 12. itemsEntryPoint collides with vec4EntryPoint
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","itemsEntryPoint":"cs_x","vec4EntryPoint":"cs_x","workgroups":[64],"items":[1,2],"vecs":[1,4],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs_x() {}
        ,
        // 13. items>1 with defaultItems=1 missing itemsEntryPoint
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1,2,4],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
        ,
    };
    for (cases) |wgsl| {
        var rep = try wchk.check(gpa, wgsl);
        defer rep.deinit(gpa);
        try std.testing.expect(!rep.isOk());
        try std.testing.expect(rep.hasCode(.invalid_tune_meta));
        try std.testing.expectEqual(@as(usize, 0), rep.tune_spaces.items.len);
    }
}

test "wgsl_check rejects duplicate @hull-tune-meta entryPoint via hasEntryTuneMeta" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\const _hull_items_cs: u32 = 1u;
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[64],"items":[1],"vecs":[1],"defaultWorkgroup":64,"defaultItems":1,"defaultVec":1,"wgMarker":"@workgroup_size(64) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 1u;","bitExact":true}
        \\// @hull-tune-meta {"entryPoint":"cs","workgroups":[128],"items":[2],"vecs":[1],"defaultWorkgroup":128,"defaultItems":2,"defaultVec":1,"wgMarker":"@workgroup_size(128) /* @hull-tune:cs */","itemsMarker":"const _hull_items_cs: u32 = 2u;","bitExact":true}
        \\@compute @workgroup_size(64) /* @hull-tune:cs */ fn cs() {}
    ;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(!rep.isOk());
    try std.testing.expect(rep.hasCode(.invalid_tune_meta));
    try std.testing.expectEqual(@as(usize, 1), rep.tune_spaces.items.len);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[0].message, "duplicate @hull-tune-meta") != null);
}
