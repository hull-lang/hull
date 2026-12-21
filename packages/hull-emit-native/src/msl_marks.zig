//! Pure Layer 1 tree-shaken Apple Metal Shading Language (MSL) emitter.
//! Translates `slab_ir.gpu_scene.GpuFeatures` (`Path`, `Rect`, `Segment`, `Circle`, `Arc`
//! plus `decimate_minmax` and `decimate_bin` compute reducers) into spec-valid `.metal`
//! shaders mathematically identical to Slab's WebGPU WGSL kernels.
//! ZERO hardcoded hex or RGB colors: every color is read from uniform/instance buffers
//! populated from `.hull` `theme_ir` linear RGBA tokens.

const std = @import("std");
const ir_mod = @import("hull_ir");

pub const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub const MSL_HEADER =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\
;

pub const MSL_SCENE_UNIFORM =
    \\struct SceneU {
    \\    uint n; uint hd; uint mk; uint bc;
    \\    float lo; float hi; float w; float h;
    \\    float hx; float pl; float pt; float pr;
    \\    float pb; float sw; float rd; float sb;
    \\    float4 sc; float4 f0; float4 f1;
    \\    float4 ac; float4 bd; float4 sh;
    \\};
    \\
    \\
;

pub const MSL_BUCKET_STRUCT =
    \\struct Bucket { float a; float b; float c; float d; };
    \\
    \\
;

pub const MSL_DECIMATE_MINMAX =
    \\kernel void decimate_minmax(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const float* smp [[buffer(1)]],
    \\    device Bucket* bo [[buffer(2)]],
    \\    uint3 g [[thread_position_in_grid]]) {
    \\    uint b = g.x;
    \\    if (b >= u.bc) return;
    \\    uint n = u.n;
    \\    if (n == 0u) { bo[b] = {0.0f, 0.0f, 0.0f, 0.0f}; return; }
    \\    uint m = u.mk;
    \\    uint o = (m == 0xFFFFFFFFu) ? 0u : ((u.hd - n) & m);
    \\    float k = float(n) / float(max(u.bc, 1u));
    \\    uint s0 = min(uint(float(b) * k), n - 1u);
    \\    uint s1 = max(s0 + 1u, min(n, uint(float(b + 1u) * k)));
    \\    float fv = smp[(m == 0xFFFFFFFFu) ? s0 : ((o + s0) & m)];
    \\    float mn = fv; float mx = fv; float lv = fv;
    \\    for (uint i = s0; i < s1; i += 1u) {
    \\        float v = smp[(m == 0xFFFFFFFFu) ? i : ((o + i) & m)];
    \\        mn = min(mn, v); mx = max(mx, v); lv = v;
    \\    }
    \\    bo[b] = {mn, mx, fv, lv};
    \\}
    \\
    \\
;

pub const MSL_DECIMATE_BIN =
    \\kernel void decimate_bin(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const float* smp [[buffer(1)]],
    \\    device Bucket* bo [[buffer(2)]],
    \\    uint3 g [[thread_position_in_grid]]) {
    \\    uint b = g.x;
    \\    if (b >= u.bc) return;
    \\    uint n = u.n;
    \\    if (n == 0u) { bo[b] = {0.0f, 0.0f, 0.0f, 0.0f}; return; }
    \\    uint m = u.mk;
    \\    uint o = (m == 0xFFFFFFFFu) ? 0u : ((u.hd - n) & m);
    \\    float k = float(n) / float(max(u.bc, 1u));
    \\    uint s0 = min(uint(float(b) * k), n - 1u);
    \\    uint s1 = max(s0 + 1u, min(n, uint(float(b + 1u) * k)));
    \\    float sm = 0.0f;
    \\    float mn = smp[(m == 0xFFFFFFFFu) ? s0 : ((o + s0) & m)]; float mx = mn;
    \\    for (uint i = s0; i < s1; i += 1u) {
    \\        float v = smp[(m == 0xFFFFFFFFu) ? i : ((o + i) & m)];
    \\        sm += v; mn = min(mn, v); mx = max(mx, v);
    \\    }
    \\    float avg = sm / float(max(s1 - s0, 1u));
    \\    bo[b] = {mn, mx, avg, avg};
    \\}
    \\
    \\
;

pub const MSL_COMMON_HELPERS =
    \\static inline float2 slab_uv(uint i) {
    \\    return float2(float(i & 1u), float((i >> 1u) & 1u));
    \\}
    \\static inline float4 slab_ndc(float2 p, constant SceneU& u) {
    \\    return float4(p.x / max(u.w, 1.0f) * 2.0f - 1.0f, 1.0f - p.y / max(u.h, 1.0f) * 2.0f, 0.0f, 1.0f);
    \\}
    \\static inline float4 slab_ov(float4 a, float4 b) {
    \\    return a + b * (1.0f - a.a);
    \\}
    \\
    \\
;

pub const MSL_SEG_DIST =
    \\static inline float segDist(float2 p, float2 a, float2 b) {
    \\    float2 q = p - a;
    \\    float2 d = b - a;
    \\    return length(q - d * clamp(dot(q, d) / max(dot(d, d), 1e-6f), 0.0f, 1.0f));
    \\}
    \\
    \\
;

pub const MSL_SD_ROUNDED_BOX =
    \\static inline float sdRoundedBox(float2 p, float2 b, float4 r) {
    \\    float2 s = (p.x > 0.0f) ? float2(r.y, r.z) : float2(r.x, r.w);
    \\    float d = (p.y > 0.0f) ? s.y : s.x;
    \\    float2 q = abs(p) - b + float2(d);
    \\    return min(max(q.x, q.y), 0.0f) + length(max(q, float2(0.0f))) - d;
    \\}
    \\
    \\
;

pub const MSL_SHADOW_HELPERS =
    \\static inline float2 erfApprox(float2 x) {
    \\    float2 a = abs(x);
    \\    float2 t = 1.0f + (0.278393f + (0.230389f + 0.078108f * a * a) * a) * a;
    \\    float2 q = t * t;
    \\    return sign(x) * (1.0f - 1.0f / (q * q));
    \\}
    \\static inline float shadowRoundedBox(float2 p, float2 h, float bl, float r) {
    \\    if (bl <= 0.01f) return 0.0f;
    \\    float k = 1.0f / (max(bl * 0.5f, 0.5f) * 1.414214f);
    \\    float2 e = float2(min(r * 0.5f, min(h.x, h.y)));
    \\    float2 g = 0.5f * (erfApprox((p + h - e) * k) - erfApprox((p - h + e) * k));
    \\    return clamp(g.x * g.y, 0.0f, 1.0f);
    \\}
    \\
    \\
;

pub const MSL_PATH =
    \\static inline float slab_vy(float v, float t, float b, constant SceneU& u) {
    \\    return mix(b, t, clamp((v - u.lo) / max(u.hi - u.lo, 1e-5f), 0.0f, 1.0f));
    \\}
    \\struct PO { float4 p [[position]]; float2 x; float2 a; float2 b; float4 y; };
    \\vertex PO vs_path(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const Bucket* bi [[buffer(3)]],
    \\    uint v [[vertex_id]],
    \\    uint k [[instance_id]]) {
    \\    uint bc = max(u.bc, 2u);
    \\    float pw = max(u.w - u.pl - u.pr, 1.0f) / float(bc - 1u);
    \\    float by = max(u.h - u.pb, u.pt + 1.0f);
    \\    uint i0 = min(k, bc - 2u);
    \\    Bucket b0 = bi[i0]; Bucket b1 = bi[i0 + 1u];
    \\    float x0 = u.pl + float(i0) * pw;
    \\    float x1 = x0 + pw;
    \\    float pd = max(u.sw, 2.0f) + 2.0f;
    \\    float2 c = slab_uv(v);
    \\    float2 px = float2(mix(x0 - pd, x1 + pd, c.x), mix(u.pt - pd, by + pd, c.y));
    \\    PO o;
    \\    o.p = slab_ndc(px, u);
    \\    o.x = px;
    \\    o.a = float2(x0, slab_vy(b0.d, u.pt, by, u));
    \\    o.b = float2(x1, slab_vy(b1.c, u.pt, by, u));
    \\    o.y = float4(slab_vy(b0.b, u.pt, by, u), slab_vy(b0.a, u.pt, by, u), u.pt, by);
    \\    return o;
    \\}
    \\fragment float4 fs_path(PO i [[stage_in]], constant SceneU& u [[buffer(0)]]) {
    \\    float d = min(segDist(i.x, i.a, i.b), segDist(i.x, float2(i.a.x, i.y.x), float2(i.a.x, i.y.y)));
    \\    float aa = max(fwidth(d), 0.5f);
    \\    float hw = max(u.sw * 0.5f, 0.8f);
    \\    float la = (1.0f - smoothstep(hw - aa, hw + aa, d)) * u.sc.a;
    \\    float yc = mix(i.a.y, i.b.y, clamp((i.x.x - i.a.x) / max(i.b.x - i.a.x, 1e-4f), 0.0f, 1.0f));
    \\    float gt = clamp((i.x.y - i.y.z) / max(i.y.w - i.y.z, 1.0f), 0.0f, 1.0f);
    \\    float4 fc = mix(u.f0, u.f1, gt);
    \\    float gs = (u.f0.a > 0.99f && u.f1.a > 0.99f) ? mix(0.28f, 0.02f, gt) : 1.0f;
    \\    float af = step(i.a.x, i.x.x) * step(i.x.x, i.b.x) * step(i.x.y, i.y.w) * smoothstep(yc - aa, yc + aa, i.x.y) * fc.a * gs;
    \\    float dx = (i.x.x - u.hx) * 0.08f;
    \\    float hb = (u.hx >= 0.0f) ? exp(-(dx * dx)) : 0.0f;
    \\    float3 sc = mix(u.sc.rgb, u.ac.rgb, hb * 0.75f);
    \\    return slab_ov(float4(sc * la, la), float4(fc.rgb * af, af));
    \\}
    \\
    \\
;

pub const MSL_RECT =
    \\struct SdfRect { float4 ps; float4 rd; float4 fc; float4 bi; };
    \\struct RO { float4 p [[position]]; float2 l; float2 h; float4 r; float4 f; float4 b; };
    \\vertex RO vs_sdf_rect(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const SdfRect* rc [[buffer(4)]],
    \\    uint v [[vertex_id]],
    \\    uint k [[instance_id]]) {
    \\    SdfRect r = rc[k];
    \\    float2 p = r.ps.xy; float2 s = r.ps.zw;
    \\    float pd = r.bi.y * 2.0f + 4.0f;
    \\    float2 px = mix(p - float2(pd), p + s + float2(pd, pd + max(r.bi.z, 0.0f)), slab_uv(v));
    \\    float2 hs = s * 0.5f;
    \\    RO o;
    \\    o.p = slab_ndc(px, u); o.l = px - (p + hs); o.h = hs;
    \\    o.r = r.rd; o.f = r.fc; o.b = r.bi;
    \\    return o;
    \\}
    \\fragment float4 fs_sdf_rect(RO i [[stage_in]], constant SceneU& u [[buffer(0)]]) {
    \\    float d = sdRoundedBox(i.l, i.h, i.r);
    \\    float aa = max(fwidth(d), 0.5f);
    \\    float fa = 1.0f - smoothstep(-aa, aa, d);
    \\    float bm = (i.b.x > 0.0f) ? (fa * smoothstep(-aa, aa, d + i.b.x)) : 0.0f;
    \\    float sa = shadowRoundedBox(i.l - float2(0.0f, i.b.z), i.h, i.b.y, i.r.x) * u.sh.a * (1.0f - fa);
    \\    float hv = (i.b.w > 0.5f) ? 1.0f : 0.0f;
    \\    float3 bcol = mix(u.bd.rgb, u.sc.rgb, hv * 0.7f);
    \\    float3 fcol = mix(i.f.rgb, u.ac.rgb, hv * 0.25f);
    \\    return slab_ov(float4(bcol * (bm * u.bd.a), bm * u.bd.a),
    \\        slab_ov(float4(fcol * (fa * i.f.a), fa * i.f.a), float4(u.sh.rgb * sa, sa)));
    \\}
    \\
    \\
;

pub const MSL_SEGMENT =
    \\struct SegInst { float4 ab; float4 sc; float4 pr; };
    \\struct SO { float4 p [[position]]; float2 x; float2 a; float2 b; float4 c; float w; };
    \\vertex SO vs_segment(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const SegInst* sg [[buffer(5)]],
    \\    uint v [[vertex_id]],
    \\    uint k [[instance_id]]) {
    \\    SegInst s = sg[k];
    \\    float2 a = s.ab.xy; float2 b = s.ab.zw;
    \\    float pd = max(s.pr.x, 1.0f) + 2.0f;
    \\    float2 lo = min(a, b) - float2(pd);
    \\    float2 hi = max(a, b) + float2(pd);
    \\    float2 px = mix(lo, hi, slab_uv(v));
    \\    SO o;
    \\    o.p = slab_ndc(px, u); o.x = px; o.a = a; o.b = b; o.c = s.sc; o.w = max(s.pr.x, 1.0f);
    \\    return o;
    \\}
    \\fragment float4 fs_segment(SO i [[stage_in]]) {
    \\    float d = segDist(i.x, i.a, i.b);
    \\    float aa = max(fwidth(d), 0.5f);
    \\    float hw = i.w * 0.5f;
    \\    float al = (1.0f - smoothstep(hw - aa, hw + aa, d)) * i.c.a;
    \\    return float4(i.c.rgb * al, al);
    \\}
    \\
    \\
;

pub const MSL_CIRCLE =
    \\struct CircInst { float4 g; float4 fc; float4 sc; };
    \\struct CO { float4 p [[position]]; float2 l; float4 g; float4 fc; float4 sc; };
    \\vertex CO vs_circle(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const CircInst* cr [[buffer(6)]],
    \\    uint v [[vertex_id]],
    \\    uint k [[instance_id]]) {
    \\    CircInst c = cr[k];
    \\    float ext = c.g.z + c.g.w + 2.0f;
    \\    float2 px = c.g.xy + mix(float2(-ext), float2(ext), slab_uv(v));
    \\    CO o;
    \\    o.p = slab_ndc(px, u); o.l = px - c.g.xy; o.g = c.g; o.fc = c.fc; o.sc = c.sc;
    \\    return o;
    \\}
    \\fragment float4 fs_circle(CO i [[stage_in]]) {
    \\    float d = length(i.l) - i.g.z;
    \\    float aa = max(fwidth(d), 0.5f);
    \\    float fa = (1.0f - smoothstep(-aa, aa, d)) * i.fc.a;
    \\    float sw = i.g.w;
    \\    float sa = (sw > 0.0f) ? ((1.0f - smoothstep(-aa, aa, abs(d) - sw * 0.5f)) * i.sc.a) : 0.0f;
    \\    return slab_ov(float4(i.sc.rgb * sa, sa), float4(i.fc.rgb * fa, fa));
    \\}
    \\
    \\
;

pub const MSL_ARC =
    \\struct ArcInst { float4 g; float4 an; float4 fc; };
    \\struct AO { float4 p [[position]]; float2 l; float4 g; float4 an; float4 fc; };
    \\vertex AO vs_arc(
    \\    constant SceneU& u [[buffer(0)]],
    \\    device const ArcInst* ar [[buffer(7)]],
    \\    uint v [[vertex_id]],
    \\    uint k [[instance_id]]) {
    \\    ArcInst a = ar[k];
    \\    float ext = a.g.w + 2.0f;
    \\    float2 px = a.g.xy + mix(float2(-ext), float2(ext), slab_uv(v));
    \\    AO o;
    \\    o.p = slab_ndc(px, u); o.l = px - a.g.xy; o.g = a.g; o.an = a.an; o.fc = a.fc;
    \\    return o;
    \\}
    \\fragment float4 fs_arc(AO i [[stage_in]]) {
    \\    float r = length(i.l);
    \\    float dr = max(r - i.g.w, i.g.z - r);
    \\    float sp = i.an.y - i.an.x;
    \\    float mid = (i.an.x + i.an.y) * 0.5f;
    \\    float hs = max(sp * 0.5f - i.an.z, 0.0f);
    \\    float a = atan2(i.l.y, i.l.x) - mid;
    \\    float aw = a - 6.2831853f * floor((a + 3.14159265f) / 6.2831853f);
    \\    float da = (abs(aw) - hs) * max(r, 1.0f);
    \\    float d = (sp >= 6.283f) ? dr : max(dr, da);
    \\    float aa = max(fwidth(d), 0.5f);
    \\    float al = (1.0f - smoothstep(-aa, aa, d)) * i.fc.a;
    \\    return float4(i.fc.rgb * al, al);
    \\}
    \\
    \\
;

pub fn emitMsl(gpa: std.mem.Allocator, feat: GpuFeatures) ![]u8 {
    const any_compute = feat.uses_compute_minmax or feat.uses_compute_bin;
    const any_geom = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    const any_scene = any_compute or any_geom;
    if (!any_scene) return gpa.dupe(u8, "");

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 2048);

    try out.appendSlice(gpa, MSL_HEADER);
    try out.appendSlice(gpa, MSL_SCENE_UNIFORM);
    if (any_compute or feat.uses_path) try out.appendSlice(gpa, MSL_BUCKET_STRUCT);
    if (feat.uses_compute_minmax) try out.appendSlice(gpa, MSL_DECIMATE_MINMAX);
    if (feat.uses_compute_bin) try out.appendSlice(gpa, MSL_DECIMATE_BIN);
    if (any_geom) try out.appendSlice(gpa, MSL_COMMON_HELPERS);
    if (feat.uses_path or feat.uses_segment) try out.appendSlice(gpa, MSL_SEG_DIST);
    if (feat.uses_rect) try out.appendSlice(gpa, MSL_SD_ROUNDED_BOX);
    if (feat.uses_rect) try out.appendSlice(gpa, MSL_SHADOW_HELPERS);
    if (feat.uses_path) try out.appendSlice(gpa, MSL_PATH);
    if (feat.uses_rect) try out.appendSlice(gpa, MSL_RECT);
    if (feat.uses_segment) try out.appendSlice(gpa, MSL_SEGMENT);
    if (feat.uses_circle) try out.appendSlice(gpa, MSL_CIRCLE);
    if (feat.uses_arc) try out.appendSlice(gpa, MSL_ARC);

    return out.toOwnedSlice(gpa);
}
