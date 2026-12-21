//! Pure Layer 1 tree-shaken WGSL assembler driven strictly by `slab_ir.gpu_scene.GpuFeatures`.
//! Emits ONLY the WGSL structs, bindings, helpers, and entry points actually used by the `.hull` module.

const std = @import("std");
const ir_mod = @import("hull_ir");
const marks = @import("wgsl_marks.zig");
const media = @import("wgsl_media_mark.zig");
const shader_pass = @import("shader_pass.zig");
const compute_pass = @import("compute_pass.zig");

pub const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub fn emitWgsl(gpa: std.mem.Allocator, feat: GpuFeatures) ![]u8 {
    var empty_sp: shader_pass.ShaderPassSet = .{};
    var empty_cp: compute_pass.ComputePassSet = .{};
    return emitWgslWithPasses(gpa, feat, &empty_sp, &empty_cp);
}

pub fn emitWgslWithPasses(
    gpa: std.mem.Allocator,
    feat: GpuFeatures,
    passes: *const shader_pass.ShaderPassSet,
    cpasses: *const compute_pass.ComputePassSet,
) ![]u8 {
    const any_compute = feat.uses_compute_minmax or feat.uses_compute_bin;
    const any_geom = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    const any_scene = any_compute or any_geom;
    const has_sp = passes.hasAny();
    const has_cp = cpasses.hasAny();
    if (!any_scene and !feat.uses_media_quad and !has_sp and !has_cp) return gpa.dupe(u8, "");

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 2048);

    if (any_scene or feat.uses_media_quad) try out.appendSlice(gpa, marks.WGSL_ALIASES);
    if (any_scene) try out.appendSlice(gpa, marks.WGSL_SCENE_UNIFORM);
    if (any_compute or feat.uses_path) try out.appendSlice(gpa, marks.WGSL_BUCKET_STRUCT);
    if (any_compute) try out.appendSlice(gpa, marks.WGSL_COMPUTE_BINDINGS);
    if (feat.uses_compute_minmax) try out.appendSlice(gpa, marks.WGSL_DECIMATE_MINMAX);
    if (feat.uses_compute_bin) try out.appendSlice(gpa, marks.WGSL_DECIMATE_BIN);
    if (any_geom) try out.appendSlice(gpa, marks.WGSL_COMMON_HELPERS);
    if (feat.uses_path or feat.uses_segment) try out.appendSlice(gpa, marks.WGSL_SEG_DIST);
    if (feat.uses_rect or feat.uses_media_quad) try out.appendSlice(gpa, marks.WGSL_SD_ROUNDED_BOX);
    if (feat.uses_rect) try out.appendSlice(gpa, marks.WGSL_SHADOW_HELPERS);
    if (feat.uses_path) try out.appendSlice(gpa, marks.WGSL_PATH);
    if (feat.uses_rect) try out.appendSlice(gpa, marks.WGSL_RECT);
    if (feat.uses_segment) try out.appendSlice(gpa, marks.WGSL_SEGMENT);
    if (feat.uses_circle) try out.appendSlice(gpa, marks.WGSL_CIRCLE);
    if (feat.uses_arc) try out.appendSlice(gpa, marks.WGSL_ARC);
    if (feat.uses_media_quad) try out.appendSlice(gpa, media.WGSL_MEDIA_MARK);
    if (has_sp) try shader_pass.appendWgsl(gpa, &out, passes);
    if (has_cp) try compute_pass.appendWgsl(gpa, &out, cpasses);

    return out.toOwnedSlice(gpa);
}
