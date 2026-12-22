//! Pure Layer 1 Composable `@canvas` `ShaderPass` + `Camera2D` Uniform & Storage Buffer Compiler.
//! Lowers `ShaderPass(...)` nodes directly from `ParsedUnit` + `IrModule` (zero `hull-ir` edits).
//! Tree-shaken: emits 0 bytes of WGSL/JS when no `ShaderPass` is declared.
//! Imports ONLY `std`, `slab_syntax`, `slab_ir`, and sibling `hull-emit-gpu` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const meta = @import("gpu_scene_meta.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const StorageBinding = struct {
    prop_name: []const u8,
    wgsl_name: []const u8,
    table_name: []const u8,
    binding_idx: u32,
    capacity: u32,
    is_ring: bool,
};

pub const ShaderPassIr = struct {
    pass_idx: u32,
    canvas_id: u32,
    name: []const u8 = "",
    mode: []const u8 = "procedural",
    wgsl_body: []const u8 = "",
    instances: u32 = 1,
    cam_x: f32 = 0,
    cam_y: f32 = 0,
    cam_zoom: f32 = 1,
    cam_rot: f32 = 0,
    bindings: std.ArrayList(StorageBinding) = .empty,

    pub fn deinit(self: *ShaderPassIr, gpa: std.mem.Allocator) void {
        self.bindings.deinit(gpa);
    }
};

pub const ShaderPassSet = struct {
    passes: std.ArrayList(ShaderPassIr) = .empty,

    pub fn deinit(self: *ShaderPassSet, gpa: std.mem.Allocator) void {
        for (self.passes.items) |*p| p.deinit(gpa);
        self.passes.deinit(gpa);
    }

    pub fn hasAny(self: *const ShaderPassSet) bool {
        return self.passes.items.len > 0;
    }

    pub fn canvasHasPass(self: *const ShaderPassSet, canvas_id: u32) bool {
        for (self.passes.items) |*p| if (p.canvas_id == canvas_id) return true;
        return false;
    }

    pub fn firstTableForCanvas(self: *const ShaderPassSet, canvas_id: u32) []const u8 {
        for (self.passes.items) |*p| {
            if (p.canvas_id == canvas_id and p.bindings.items.len > 0) return p.bindings.items[0].table_name;
        }
        return "";
    }
};

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir: *const ir_mod.IrModule) !ShaderPassSet {
    var set: ShaderPassSet = .{};
    errdefer set.deinit(gpa);
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);

    for (ir.gpu_canvases.items) |*cv| {
        if (cv.node_idx >= ir.views.nodes.items.len) continue;
        const node = &ir.views.nodes.items[cv.node_idx];
        if (node.body_start_tok >= node.body_end_tok) continue;
        var i: usize = node.body_start_tok;
        const end: usize = @min(@as(usize, node.body_end_tok), tags.len);
        while (i < end) : (i += 1) {
            if (tags[i] != .ident or !eql(lexer.sliceOf(source, tokens, i), "ShaderPass")) continue;
            const cur = skipC(tags, i + 1, end);
            if (cur >= end or tags[cur] != .l_paren) continue;
            const rp = matchParen(tags, cur, end) orelse continue;
            var pass: ShaderPassIr = .{ .pass_idx = @intCast(set.passes.items.len), .canvas_id = cv.id };
            errdefer pass.deinit(gpa);
            try parsePassProps(gpa, source, tokens, cur + 1, rp, ir, cv.view_name, &pass);
            try set.passes.append(gpa, pass);
            i = rp;
        }
    }
    return set;
}

fn parsePassProps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    ir: *const ir_mod.IrModule,
    view_name: []const u8,
    pass: *ShaderPassIr,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        if (tags[i] == .comment or tags[i] == .comma) { i += 1; continue; }
        const col = skipC(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) { i += 1; continue; }
        const key = lexer.sliceOf(source, tokens, i);
        const vs = skipC(tags, col + 1, end);
        const ve = propValEnd(tags, vs, end);
        const raw = std.mem.trim(u8, sliceRange(source, tokens, vs, ve), " \t\r\n");

        if (eql(key, "name") or eql(key, "id")) {
            pass.name = unquote(raw);
        } else if (eql(key, "mode")) {
            pass.mode = unquote(raw);
        } else if (eql(key, "wgsl") or eql(key, "fragment") or eql(key, "body")) {
            pass.wgsl_body = unquote(raw);
        } else if (eql(key, "instances")) {
            pass.instances = std.fmt.parseInt(u32, raw, 10) catch 1;
        } else if (eql(key, "cam_x")) {
            pass.cam_x = std.fmt.parseFloat(f32, raw) catch 0;
        } else if (eql(key, "cam_y")) {
            pass.cam_y = std.fmt.parseFloat(f32, raw) catch 0;
        } else if (eql(key, "cam_zoom")) {
            pass.cam_zoom = std.fmt.parseFloat(f32, raw) catch 1;
        } else if (eql(key, "cam_rot")) {
            pass.cam_rot = std.fmt.parseFloat(f32, raw) catch 0;
        } else if (!eql(key, "camera")) {
            if (resolveTable(ir, view_name, raw)) |tbl| {
                const bi: u32 = @intCast(pass.bindings.items.len + 1);
                try pass.bindings.append(gpa, .{
                    .prop_name = key,
                    .wgsl_name = key,
                    .table_name = tbl.name,
                    .binding_idx = bi,
                    .capacity = tbl.capacity,
                    .is_ring = tbl.policy == .ring,
                });
            }
        }
        i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
    }
}

pub fn appendWgsl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), set: *const ShaderPassSet) !void {
    if (!set.hasAny()) return;
    try out.appendSlice(gpa, WGSL_CAMERA2D);

    var emitted_names: std.ArrayList(struct { name: []const u8, binding: u32 }) = .empty;
    defer emitted_names.deinit(gpa);

    for (set.passes.items) |*p| {
        for (p.bindings.items) |b| {
            var exists = false;
            var conflict = false;
            for (emitted_names.items) |e| {
                if (eql(e.name, b.wgsl_name)) {
                    if (e.binding == b.binding_idx) exists = true else conflict = true;
                }
            }
            if (exists) continue;
            if (conflict) {
                try appendFmt(gpa, out, "@group(0) @binding({d}) var<storage,read> sp{d}_{s}: array<f32>;\n", .{ b.binding_idx, p.pass_idx, b.wgsl_name });
            } else {
                try emitted_names.append(gpa, .{ .name = b.wgsl_name, .binding = b.binding_idx });
                try appendFmt(gpa, out, "@group(0) @binding({d}) var<storage,read> {s}: array<f32>;\n", .{ b.binding_idx, b.wgsl_name });
            }
        }
        try appendFmt(gpa, out,
            \\@vertex fn vs_sp_{d}(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->SpOut{{
            \\let q=vec2<f32>(f32(vi&1u),f32((vi>>1u)&1u));let nd=vec2<f32>(q.x*2.-1.,1.-q.y*2.);
            \\let vp=max(vec2<f32>(cam.viewport_w,cam.viewport_h),vec2<f32>(1.));let sc=(q-vec2<f32>(.5))*vp/max(cam.cam_zoom,1e-4);
            \\let c=cos(cam.cam_rot);let s=sin(cam.cam_rot);let wp=vec2<f32>(cam.cam_x+sc.x*c-sc.y*s,cam.cam_y+sc.x*s+sc.y*c);
            \\return SpOut(vec4<f32>(nd,0.,1.),q,wp,ii);}}
            \\
        , .{p.pass_idx});

        if (p.wgsl_body.len > 0) {
            if (std.mem.indexOf(u8, p.wgsl_body, "@fragment") != null) {
                try appendUnescaped(gpa, out, p.wgsl_body);
                try out.append(gpa, '\n');
            } else {
                try appendFmt(gpa, out, "@fragment fn fs_sp_{d}(in:SpOut)->@location(0) vec4<f32>{{", .{p.pass_idx});
                try appendUnescaped(gpa, out, p.wgsl_body);
                try out.appendSlice(gpa, "}\n");
            }
        } else {
            try appendFmt(gpa, out,
                \\@fragment fn fs_sp_{d}(in:SpOut)->@location(0) vec4<f32>{{
                \\let g=abs(fract(in.world*.02)-vec2<f32>(.5));let ln=smoothstep(.46,.5,max(g.x,g.y));
                \\let wv=.5+.5*sin(in.world.x*.03+cam.time_s*1.5)*cos(in.world.y*.03-cam.time_s);
                \\
            , .{p.pass_idx});
            if (p.bindings.items.len > 0) {
                try appendFmt(gpa, out, "let s0=fract(abs({s}[0u])*.01);", .{p.bindings.items[0].wgsl_name});
            } else {
                try out.appendSlice(gpa, "let s0=0.;");
            }
            try out.appendSlice(gpa,
                \\let base=mix(vec3<f32>(.92,.95,.98),vec3<f32>(.05,.09,.15),step(.5,cam.theme_dark));
                \\let col=mix(base,vec3<f32>(.18+s0*.3,.52+wv*.25,.82),ln*.35+wv*.18);return vec4<f32>(col,1.);}
                \\
            );
        }
    }
}

pub fn appendCanvasPassesMeta(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, set: *const ShaderPassSet, canvas_id: u32) !void {
    if (!set.canvasHasPass(canvas_id)) return;
    try out.appendSlice(gpa, ",sp:[");
    var first = true;
    for (set.passes.items) |*p| {
        if (p.canvas_id != canvas_id) continue;
        if (!first) try out.append(gpa, ',');
        first = false;
        try appendFmt(gpa, out, "{{i:{d},vs:\"vs_sp_{d}\",fs:\"fs_sp_{d}\",md:", .{ p.pass_idx, p.pass_idx, p.pass_idx });
        try meta.appendJsStr(gpa, out, p.mode);
        try appendFmt(gpa, out, ",inst:{d},cam:[", .{p.instances});
        try meta.appendF32(gpa, out, p.cam_x);
        try out.append(gpa, ',');
        try meta.appendF32(gpa, out, p.cam_y);
        try out.append(gpa, ',');
        try meta.appendF32(gpa, out, p.cam_zoom);
        try out.append(gpa, ',');
        try meta.appendF32(gpa, out, p.cam_rot);
        try out.appendSlice(gpa, "],binds:[");
        for (p.bindings.items, 0..) |b, bi| {
            if (bi > 0) try out.append(gpa, ',');
            try appendFmt(gpa, out, "{{b:{d},n:", .{b.binding_idx});
            try meta.appendJsStr(gpa, out, b.prop_name);
            try out.appendSlice(gpa, ",t:");
            try meta.appendJsStr(gpa, out, b.table_name);
            try appendFmt(gpa, out, ",cap:{d},rg:{d},cols:[", .{ b.capacity, @intFromBool(b.is_ring) });
            if (ir.findTable(b.table_name)) |tbl| {
                var cfirst = true;
                for (tbl.columns.items) |c| {
                    if (c.kind != .array and c.kind != .scalar) continue;
                    if (!cfirst) try out.append(gpa, ',');
                    cfirst = false;
                    try meta.appendJsStr(gpa, out, c.name);
                }
            }
            try out.appendSlice(gpa, "]}");
        }
        try out.appendSlice(gpa, "]}");
    }
    try out.append(gpa, ']');
}

pub const WGSL_CAMERA2D =
    \\struct Camera2D{cam_x:f32,cam_y:f32,cam_zoom:f32,cam_rot:f32,time_s:f32,viewport_w:f32,viewport_h:f32,theme_dark:f32};
    \\@group(0) @binding(0) var<uniform> cam: Camera2D;
    \\struct SpOut{@builtin(position) pos:vec4<f32>,@location(0) uv:vec2<f32>,@location(1) world:vec2<f32>,@location(2) @interpolate(flat) inst:u32};
    \\fn worldToClip(wp:vec2<f32>)->vec4<f32>{let d=wp-vec2<f32>(cam.cam_x,cam.cam_y);let c=cos(-cam.cam_rot);let s=sin(-cam.cam_rot);let r=vec2<f32>(d.x*c-d.y*s,d.x*s+d.y*c)*max(cam.cam_zoom,1e-4);let vp=max(vec2<f32>(cam.viewport_w,cam.viewport_h),vec2<f32>(1.));return vec4<f32>(r.x/(vp.x*.5),-r.y/(vp.y*.5),0.,1.);}
    \\
;

pub const JS_SP_PIPELINES =
    \\if((f&256)&&sp){const S=GPUShaderStage,V=S.VERTEX|S.FRAGMENT;for(const k of sp){const pk="sp"+k.i;if(p[pk])continue;
    \\const es=[{binding:0,visibility:V,buffer:{type:"uniform"}},...k.binds.map(b=>({binding:b.b,visibility:V,buffer:{type:"read-only-storage"}}))];
    \\const l=d.createBindGroupLayout?d.createBindGroupLayout({entries:es}):null,ly=l&&d.createPipelineLayout?d.createPipelineLayout({bindGroupLayouts:[l]}):"auto";
    \\p[pk+"_l"]=l;p[pk]=d.createRenderPipeline({layout:ly,primitive:{topology:"triangle-strip"},vertex:{module:md,entryPoint:k.vs},fragment:{module:md,entryPoint:k.fs,targets:[{format:fm,blend:{color:bf,alpha:bf}}]}});}}
    \\
;

pub const JS_SP_GL_FALLBACK =
    \\function gSP(cv){const g=cv.getContext("webgl2",{alpha:!0,antialias:!0});if(!g)return null;
    \\const C=(t,s)=>{const h=g.createShader(t);g.shaderSource(h,s);g.compileShader(h);return g.getShaderParameter(h,g.COMPILE_STATUS)?h:null;};
    \\const vs=C(g.VERTEX_SHADER,"#version 300 es\nout vec2 vU;void main(){vec2 q=vec2(gl_VertexID&1,(gl_VertexID>>1)&1);vU=q;gl_Position=vec4(q*2.-1.,0.,1.);}");
    \\const fs=C(g.FRAGMENT_SHADER,"#version 300 es\nprecision highp float;in vec2 vU;uniform vec4 uC0,uC1,uBg,uPr;out vec4 o;void main(){vec2 sc=(vU-.5)*max(uC1.yz,vec2(1.))/max(uC0.z,1e-4);float c=cos(uC0.w),s=sin(uC0.w);vec2 wp=uC0.xy+vec2(sc.x*c-sc.y*s,sc.x*s+sc.y*c);vec2 gr=abs(fract(wp*.02)-.5);float ln=smoothstep(.46,.5,max(gr.x,gr.y));float wv=.5+.5*sin(wp.x*.03+uC1.x)*cos(wp.y*.03-uC1.x);o=vec4(mix(uBg.rgb,uPr.rgb,ln*.3+wv*.18),1.);}");
    \\if(!vs||!fs)return null;const pr=g.createProgram();g.attachShader(pr,vs);g.attachShader(pr,fs);g.linkProgram(pr);if(!g.getProgramParameter(pr,g.LINK_STATUS))return null;
    \\return{gl:g,pr,u:["uC0","uC1","uBg","uPr"].map(k=>g.getUniformLocation(pr,k))};}
    \\
;

pub const JS_SP_CANVAS_VARS =
    \\const hSP=!!(f&256),spL=sc.sp||[],c0_=spL[0]?.cam||[0,0,1,0],camU=hSP?new F32([c0_[0],c0_[1],c0_[2],c0_[3],0,w,h,dk]):null;
    \\let camB,spSt=hSP?spL.map(p=>({p,bs:p.binds.map(b=>({b,buf:null,stg:null,n:0})),bg:null})):[],spUp=0,spT0=now(),glSP;
    \\const sCam=(x=camU[0],y=camU[1],z=camU[2],r=camU[3])=>{if(!hSP)return;camU[0]=x;camU[1]=y;camU[2]=mx(z,1e-4);camU[3]=r;rf();};
    \\const gCam=()=>hSP?{x:camU[0],y:camU[1],zoom:camU[2],rot:camU[3]}:null;
    \\const spBG=(dv,s)=>{const p=sh.pls["sp"+s.p.i];if(!p||!camB)return;const ly=sh.pls["sp"+s.p.i+"_l"]||p.getBindGroupLayout(0);s.bg=dv.createBindGroup({layout:ly,entries:[{binding:0,resource:{buffer:camB}},...s.bs.map(x=>({binding:x.b.b,resource:{buffer:x.buf}}))]});};
    \\const upSpT=(st,t)=>{if(!t)return 0;const b=st.b,cs=(b.cols.length?b.cols:Object.keys(t).filter(k=>ArrayBuffer.isView(t[k])&&k!=="meta"&&k!=="order")).map(k=>t[k]).filter(ArrayBuffer.isView),cap=mx(t.cap||b.cap||1,1);
    \\st.n=mx(t.count|0,0);let bf=null,bo=0,bl=0;
    \\if(t.buffer instanceof AB&&t.byteLength>0){bf=t.buffer;bo=t.byteOffset||0;bl=t.byteLength;}
    \\else if(cs.length===1){bf=cs[0].buffer;bo=cs[0].byteOffset;bl=cs[0].byteLength;}
    \\else if(cs.length>1){let ok=t.buf instanceof AB;for(let ci=0;ok&&ci<cs.length;ci++){const c=cs[ci];if(!(c instanceof F32)||c.buffer!==t.buf||c.byteOffset!==cs[0].byteOffset+ci*cap*4||c.byteLength<cap*4)ok=0;}if(ok){bf=t.buf;bo=cs[0].byteOffset;bl=cap*cs.length*4;}else{const tot=cap*cs.length;if(!st.stg||st.stg.length<tot)st.stg=new F32(tot);for(let ci=0;ci<cs.length;ci++)st.stg.set(cs[ci].subarray?cs[ci].subarray(0,cap):cs[ci],ci*cap);bf=st.stg.buffer;bl=tot*4;}}
    \\else if(t.buf instanceof AB&&t.buf.byteLength>0){bf=t.buf;bo=t.byteOffset||0;bl=t.byteLength||t.buf.byteLength;}
    \\if(!bf||!bl)return 0;if(sh&&camB){const dv=sh.dv,U=GPUBufferUsage,nb=eB(dv,st.buf,mx(bl,16),U.STORAGE|U.COPY_DST),chg=nb!==st.buf;st.buf=nb;wb(st.buf,0,bf,bo,bl);spUp++;return chg?2:1;}return 1;};
    \\
;

pub const JS_SP_SYNC =
    \\if(hSP)for(const s of spSt){let rb=0;for(const st of s.bs){const r=upSpT(st,tbO(st.b.t));if(r===2)rb=1;if(r)Z=1;}if(rb&&sh)spBG(sh.dv,s);}
    \\
;

pub const JS_SP_C2D =
    \\if(s.camU){const[cx,cy,cz,cr]=s.camU,step=mx(40*cz,8);c.save();c.translate(w*.5,h*.5);c.rotate(-cr);c.strokeStyle=t.hx[1]||t.hx[2]||"rgba(128,128,128,.25)";c.globalAlpha=.25;c.beginPath();for(let x=((-cx*cz)%step)-w;x<w;x+=step){c.moveTo(x,-h);c.lineTo(x,h);}for(let y=((-cy*cz)%step)-h;y<h;y+=step){c.moveTo(-w,y);c.lineTo(w,y);}c.stroke();c.restore();}
    \\
;

fn resolveTable(ir: *const ir_mod.IrModule, view_name: []const u8, raw: []const u8) ?*const ir_mod.schema.SlabTable {
    const base = if (std.mem.indexOfScalar(u8, raw, '.')) |dot| raw[0..dot] else raw;
    if (ir.findTable(base)) |t| return t;
    for (ir.views.views.items) |*v| {
        if (!eql(v.name, view_name)) continue;
        for (v.params.items) |p| if (eql(p.name, base)) return ir.findTable(p.type_name);
    }
    return null;
}

fn appendUnescaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 1;
            switch (s[i]) {
                'n' => try out.append(gpa, '\n'),
                't' => try out.append(gpa, '\t'),
                '"' => try out.append(gpa, '"'),
                '\\' => try out.append(gpa, '\\'),
                else => try out.append(gpa, s[i]),
            }
        } else try out.append(gpa, s[i]);
    }
}

fn skipC(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn matchParen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren) d += 1 else if (tags[i] == .r_paren) { d -= 1; if (d == 0) return i; }
    }
    return null;
}

fn propValEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_brace or tags[i] == .l_bracket) d += 1
        else if (tags[i] == .r_paren or tags[i] == .r_brace or tags[i] == .r_bracket) d -|= 1
        else if (tags[i] == .comma and d == 0) return i;
    }
    return limit;
}

fn sliceRange(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    if (start >= end or start >= tokens.len) return "";
    const starts = tokens.items(.start);
    const tags = tokens.items(.tag);
    const last = @min(end - 1, tokens.len - 1);
    return source[starts[start]..lexer.tokenEnd(source, tags[last], starts[last])];
}

fn unquote(raw: []const u8) []const u8 {
    return if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') raw[1 .. raw.len - 1] else raw;
}

fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}

fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
