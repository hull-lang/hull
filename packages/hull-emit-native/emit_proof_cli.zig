//! Standalone parity-proof emitter CLI (`emit_proof_cli.zig`).
//! Emits Native Metal (`shaders.metal`, `native_app.m`, `native_manifest.json`) and
//! Web (`web_app.mjs`, `web_gpu.mjs`, `web_shaders.wgsl`) from the exact same `.hull` source.

const std = @import("std");
const syntax = @import("hull_syntax");
const emit_native = @import("hull_emit_native");
const emit_web = @import("hull_emit_web");
const emit_gpu = @import("hull_emit_gpu");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    if (args.len < 3) {
        std.debug.print("Usage: emit_proof_cli <input.hull> <out_dir>\n", .{});
        std.process.exit(2);
    }

    const input_path = args[1];
    const out_dir_path = args[2];
    const cwd = std.Io.Dir.cwd();

    const source = try cwd.readFileAlloc(io, input_path, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(source);

    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    if (unit.parse.diagnostics.items.len > 0) {
        std.debug.print("Parse diagnostics ({d}) in {s}\n", .{ unit.parse.diagnostics.items.len, input_path });
        std.process.exit(1);
    }

    try cwd.createDirPath(io, out_dir_path);
    var out_dir = try cwd.openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    var native = try emit_native.emitNativeBundle(gpa, source, &unit);
    defer native.deinit(gpa);
    try out_dir.writeFile(io, .{ .sub_path = "shaders.metal", .data = native.metal_src });
    try out_dir.writeFile(io, .{ .sub_path = "native_app.m", .data = native.host_objc });
    try out_dir.writeFile(io, .{ .sub_path = "native_manifest.json", .data = native.manifest_json });

    var web = try emit_web.emitWebBundleOpts(gpa, source, &unit, .{ .format = .esm });
    defer web.deinit(gpa);
    try out_dir.writeFile(io, .{ .sub_path = "web_app.mjs", .data = web.js });

    var gpu = try emit_gpu.emitGpuSceneBundle(gpa, source, &unit);
    defer gpu.deinit(gpa);
    try out_dir.writeFile(io, .{ .sub_path = "web_gpu.mjs", .data = gpu.js });
    try out_dir.writeFile(io, .{ .sub_path = "web_shaders.wgsl", .data = gpu.wgsl });
}
