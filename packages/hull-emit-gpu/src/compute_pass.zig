//! Pure Layer 1 Composable `@canvas` `ComputePass` (`var<storage, read_write>`) Compiler.
//! Lowers `ComputePass(...)` nodes directly from `ParsedUnit` + `IrModule` (zero `hull-ir` edits).
//! Tree-shaken: emits 0 bytes of WGSL/JS when no `ComputePass` is declared.
//! Imports ONLY `std`, `slab_syntax`, `slab_ir`, and sibling `hull-emit-gpu` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const meta = @import("gpu_scene_meta.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const ComputeBinding = struct {
    prop_name: []const u8,
    table_name: []const u8,
    binding_idx: u32,
    capacity: u32,
    col_count: u32,
    is_ring: bool,
};

pub const ComputePassIr = struct {
    pass_idx: u32,
    canvas_id: u32,
    name: []const u8 = "",
    mode: []const u8 = "integrate",
    wgsl_body: []const u8 = "",
    workgroup: u32 = 64,
    count: u32 = 0,
    explicit_count: bool = false,
    source: ?ComputeBinding = null,
    aux: ?ComputeBinding = null,
    col_x: i32 = -1,
    col_y: i32 = -1,
    col_vx: i32 = -1,
    col_vy: i32 = -1,
};

pub const ComputePassSet = struct {
    passes: std.ArrayList(ComputePassIr) = .empty,

    pub fn deinit(self: *ComputePassSet, gpa: std.mem.Allocator) void { self.passes.deinit(gpa); }
    pub fn hasAny(self: *const ComputePassSet) bool { return self.passes.items.len > 0; }
    pub fn canvasHasPass(self: *const ComputePassSet, canvas_id: u32) bool {
        for (self.passes.items) |*p| if (p.canvas_id == canvas_id) return true;
        return false;
    }
    pub fn firstTableForCanvas(self: *const ComputePassSet, canvas_id: u32) []const u8 {
        for (self.passes.items) |*p| {
            if (p.canvas_id != canvas_id) continue;
            if (p.source) |s| return s.table_name;
            if (p.aux) |a| return a.table_name;
        }
        return "";
    }
};

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir: *const ir_mod.IrModule) !ComputePassSet {
    var set: ComputePassSet = .{};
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
            if (tags[i] != .ident or !eql(lexer.sliceOf(source, tokens, i), "ComputePass")) continue;
            const cur = skipC(tags, i + 1, end);
            if (cur >= end or tags[cur] != .l_paren) continue;
            const rp = matchParen(tags, cur, end) orelse continue;
            var pass: ComputePassIr = .{ .pass_idx = @intCast(set.passes.items.len), .canvas_id = cv.id };
            parsePassProps(source, tokens, cur + 1, rp, ir, cv.view_name, &pass);
            if (pass.count == 0) pass.count = if (pass.source) |s| (if (s.capacity > 0) s.capacity else 64) else 64;
            try set.passes.append(gpa, pass);
            i = rp;
        }
    }
    return set;
}

fn parsePassProps(source: []const u8, tokens: *const TokenList, start: usize, end: usize, ir: *const ir_mod.IrModule, view_name: []const u8, pass: *ComputePassIr) void {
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
        } else if (eql(key, "wgsl") or eql(key, "compute") or eql(key, "body")) {
            pass.wgsl_body = unquote(raw);
        } else if (eql(key, "workgroup") or eql(key, "workgroup_size")) {
            pass.workgroup = @min(@max(std.fmt.parseInt(u32, raw, 10) catch 64, 1), 256);
        } else if (eql(key, "count")) {
            if (std.fmt.parseInt(u32, raw, 10) catch 0 > 0) {
                pass.count = std.fmt.parseInt(u32, raw, 10) catch 0;
                pass.explicit_count = true;
            }
        } else if (eql(key, "source")) {
            if (resolveTable(ir, view_name, raw)) |tbl| pass.source = makeBinding("source", tbl, 1, pass);
        } else if (eql(key, "aux")) {
            if (resolveTable(ir, view_name, raw)) |tbl| pass.aux = makeBinding("aux", tbl, 2, null);
        }
        i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
    }
}

fn makeBinding(prop: []const u8, tbl: *const ir_mod.schema.SlabTable, bidx: u32, pass: ?*ComputePassIr) ComputeBinding {
    var ncols: u32 = 0;
    for (tbl.columns.items) |c| {
        if (c.kind != .array and c.kind != .scalar) continue;
        if (pass) |p| {
            const ci: i32 = @intCast(ncols);
            if (eql(c.name, "x")) p.col_x = ci else if (eql(c.name, "y")) p.col_y = ci else if (eql(c.name, "vx")) p.col_vx = ci else if (eql(c.name, "vy")) p.col_vy = ci;
        }
        ncols += 1;
    }
    return .{ .prop_name = prop, .table_name = tbl.name, .binding_idx = bidx, .capacity = tbl.capacity, .col_count = @max(ncols, 1), .is_ring = tbl.policy == .ring };
}

pub fn appendWgsl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), set: *const ComputePassSet) !void {
    if (!set.hasAny()) return;
    try out.appendSlice(gpa, WGSL_COMPUTE_UNIFORM);

    var any_src = false;
    var any_aux = false;
    for (set.passes.items) |*p| {
        if (p.source != null) any_src = true;
        if (p.aux != null) any_aux = true;
    }
    if (any_src) try out.appendSlice(gpa, "@group(0) @binding(1) var<storage, read_write> cp_src: array<f32>;\n");
    if (any_aux) try out.appendSlice(gpa, "@group(0) @binding(2) var<storage, read_write> cp_aux: array<f32>;\n");

    for (set.passes.items) |*p| {
        if (p.wgsl_body.len > 0 and std.mem.indexOf(u8, p.wgsl_body, "@compute") != null) {
            try appendUnescaped(gpa, out, p.wgsl_body, false);
            try out.append(gpa, '\n');
            continue;
        }
        try appendFmt(gpa, out,
            \\@compute @workgroup_size({d}) fn cs_cp_{d}(@builtin(global_invocation_id) gid: vec3<u32>){{
            \\let idx=gid.x;if(idx>=cp_u.count){{return;}}
            \\let dt=cp_u.dt;let time_s=cp_u.time_s;let count=cp_u.count;let cap=cp_u.cap;
            \\
        , .{ p.workgroup, p.pass_idx });
        if (p.wgsl_body.len > 0) {
            try appendUnescaped(gpa, out, p.wgsl_body, true);
            try out.appendSlice(gpa, "}\n");
        } else {
            try appendIntegrateBody(gpa, out, p);
        }
    }
}

fn appendIntegrateBody(gpa: std.mem.Allocator, out: *std.ArrayList(u8), p: *const ComputePassIr) !void {
    const has_4 = p.col_x >= 0 and p.col_y >= 0 and p.col_vx >= 0 and p.col_vy >= 0;
    const ncols: u32 = if (p.source) |s| s.col_count else 0;
    if (has_4 or ncols >= 4) {
        const cx: u32 = if (has_4) @intCast(p.col_x) else 0;
        const cy: u32 = if (has_4) @intCast(p.col_y) else 1;
        const cvx: u32 = if (has_4) @intCast(p.col_vx) else 2;
        const cvy: u32 = if (has_4) @intCast(p.col_vy) else 3;
        try appendFmt(gpa, out,
            \\let xi={d}u*cap+idx;let yi={d}u*cap+idx;let vxi={d}u*cap+idx;let vyi={d}u*cap+idx;
            \\var x=cp_src[xi];var y=cp_src[yi];var vx=cp_src[vxi];var vy=cp_src[vyi];
            \\x+=vx*dt;y+=vy*dt;let bw=max(cp_u.viewport_w,1.);let bh=max(cp_u.viewport_h,1.);
            \\if(x<0.||x>bw){{vx=-vx;x=clamp(x,0.,bw);}}if(y<0.||y>bh){{vy=-vy;y=clamp(y,0.,bh);}}
            \\cp_src[xi]=x;cp_src[yi]=y;cp_src[vxi]=vx;cp_src[vyi]=vy;}}
            \\
        , .{ cx, cy, cvx, cvy });
    } else if ((p.col_x >= 0 and p.col_vx >= 0) or ncols >= 2) {
        const cx: u32 = if (p.col_x >= 0) @intCast(p.col_x) else 0;
        const cvx: u32 = if (p.col_vx >= 0) @intCast(p.col_vx) else 1;
        try appendFmt(gpa, out, "let xi={d}u*cap+idx;let vxi={d}u*cap+idx;cp_src[xi]=cp_src[xi]+cp_src[vxi]*dt;}}\n", .{ cx, cvx });
    } else {
        try out.appendSlice(gpa, "cp_src[idx]=cp_src[idx]+dt;}\n");
    }
}

pub fn appendCanvasPassesMeta(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, set: *const ComputePassSet, canvas_id: u32) !void {
    if (!set.canvasHasPass(canvas_id)) return;
    try out.appendSlice(gpa, ",cp:[");
    var first = true;
    for (set.passes.items) |*p| {
        if (p.canvas_id != canvas_id) continue;
        if (!first) try out.append(gpa, ',');
        first = false;
        try appendFmt(gpa, out, "{{i:{d},cs:\"cs_cp_{d}\",md:", .{ p.pass_idx, p.pass_idx });
        try meta.appendJsStr(gpa, out, p.mode);
        try appendFmt(gpa, out, ",wg:{d},cnt:{d},ec:{d},binds:[", .{ p.workgroup, p.count, @intFromBool(p.explicit_count) });
        var bi: usize = 0;
        inline for (.{ p.source, p.aux }) |opt_b| {
            if (opt_b) |b| {
                if (bi > 0) try out.append(gpa, ',');
                bi += 1;
                try appendBindingMeta(gpa, out, ir, b);
            }
        }
        try out.appendSlice(gpa, "]}");
    }
    try out.append(gpa, ']');
}

fn appendBindingMeta(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, b: ComputeBinding) !void {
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

pub const WGSL_COMPUTE_UNIFORM =
    \\struct ComputeU{dt:f32,time_s:f32,count:u32,cap:u32,cam_x:f32,cam_y:f32,viewport_w:f32,viewport_h:f32};
    \\@group(0) @binding(0) var<uniform> cp_u: ComputeU;
    \\
;

pub const JS_CP_PIPELINES =
    \\if((f&512)&&cp){const C=GPUShaderStage.COMPUTE||4;p._cpPipelines||={};for(const k of cp){const pk="cp"+k.i;if(p._cpPipelines[pk])continue;
    \\const es=[{binding:0,visibility:C,buffer:{type:"uniform"}},...k.binds.map(b=>({binding:b.b,visibility:C,buffer:{type:"storage"}}))];
    \\const l=d.createBindGroupLayout?d.createBindGroupLayout({entries:es}):null,ly=l&&d.createPipelineLayout?d.createPipelineLayout({bindGroupLayouts:[l]}):"auto";
    \\p[pk+"_l"]=l;p._cpPipelines[pk]=p[pk]=d.createComputePipeline({layout:ly,compute:{module:md,entryPoint:k.cs}});}}
    \\
;

pub const JS_CP_CANVAS_VARS =
    \\const hCP=!!(f&512),cpL=sc.cp||[],cpUAb=hCP?new AB(32):null,cpUF=cpUAb&&new F32(cpUAb),cpUU=cpUAb&&new U32(cpUAb),cpPool={};
    \\let cpSt=hCP?cpL.map(p=>({p,uB:null,bs:p.binds.map(b=>({b,buf:null,n:0})),bg:null})):[],cpUp=0,cpDsp=0,cpT0=now(),cpLt=cpT0;
    \\const cpBG=(dv,s)=>{const pl=sh.pls._cpPipelines?.["cp"+s.p.i];if(!pl||!s.uB)return;const ly=sh.pls["cp"+s.p.i+"_l"]||pl.getBindGroupLayout(0);s.bg=dv.createBindGroup({layout:ly,entries:[{binding:0,resource:{buffer:s.uB}},...s.bs.map(x=>({binding:x.b.b,resource:{buffer:x.buf}}))]});};
    \\const pkCp=(en,b,t)=>{const cs=(b.cols.length?b.cols:Object.keys(t).filter(k=>ArrayBuffer.isView(t[k])&&k!=="meta"&&k!=="order")).map(k=>t[k]).filter(ArrayBuffer.isView),cap=mx(t.cap||b.cap||1,1);
    \\let bf=null,bo=0,bl=0;
    \\if(t.buffer instanceof AB&&t.byteLength>0){bf=t.buffer;bo=t.byteOffset||0;bl=t.byteLength;}
    \\else if(cs.length===1){bf=cs[0].buffer;bo=cs[0].byteOffset;bl=cs[0].byteLength;}
    \\else if(cs.length>1){let ok=t.buf instanceof AB;for(let ci=0;ok&&ci<cs.length;ci++){const c=cs[ci];if(!(c instanceof F32)||c.buffer!==t.buf||c.byteOffset!==cs[0].byteOffset+ci*cap*4||c.byteLength<cap*4)ok=0;}if(ok){bf=t.buf;bo=cs[0].byteOffset;bl=cap*cs.length*4;}else{const tot=cap*cs.length;if(!en.stg||en.stg.length<tot)en.stg=new F32(tot);for(let ci=0;ci<cs.length;ci++)en.stg.set(cs[ci].subarray?cs[ci].subarray(0,cap):cs[ci],ci*cap);bf=en.stg.buffer;bl=tot*4;}}
    \\else if(t.buf instanceof AB&&t.buf.byteLength>0){bf=t.buf;bo=t.byteOffset||0;bl=t.byteLength||t.buf.byteLength;}
    \\return{bf,bo,bl};};
    \\const upCpT=(st,t)=>{if(!t)return 0;const b=st.b,en=cpPool[b.t]||(cpPool[b.t]={buf:st.buf,stg:null,n:0,rev:-1,_cpSeeded:0});
    \\const rev=t.state_rev??0;en.n=mx(t.count|0,0);st.n=en.n;if(en._cpSeeded&&en.rev===rev){if(en.buf&&st.buf!==en.buf){st.buf=en.buf;return 2;}return 0;}
    \\const{bf,bo,bl}=pkCp(en,b,t);if(!bf||!bl)return 0;en.rev=rev;en._cpSeeded=1;
    \\if(sh){const dv=sh.dv,U=GPUBufferUsage,nb=eB(dv,en.buf,mx(bl,16),U.STORAGE|U.COPY_DST),chg=nb!==en.buf;en.buf=nb;st.buf=nb;wb(nb,0,bf,bo,bl);cpUp++;return chg?2:1;}return 1;};
    \\
;

pub const JS_CP_INIT =
    \\if(hCP)for(const s of cpSt){s.uB=dv.createBuffer({size:32,usage:U.UNIFORM|C});for(const st of s.bs){const sz=mx(st.b.cap*mx(st.b.cols.length,1)*4,16),en=cpPool[st.b.t]||(cpPool[st.b.t]={buf:null,stg:null,n:0,rev:-1,_cpSeeded:0});if(!en.buf||en._dv!==dv){en.buf=dv.createBuffer({size:sz,usage:S|C});en._dv=dv;en._cpSeeded=0;}st.buf=en.buf;}cpBG(dv,s);}
    \\
;

pub const JS_CP_DISPATCH =
    \\if(hCP&&cpSt.length){let cp=0,lp=0;for(const s of cpSt){const pl=pls._cpPipelines?.["cp"+s.p.i];if(!pl||!s.bg)continue;if(!cp)cp=en.beginComputePass();const cnt=s.p.ec?s.p.cnt:mx(s.bs[0]?.n||s.p.cnt||1,1);if(pl!==lp){cp.setPipeline(pl);lp=pl;}cp.setBindGroup(0,s.bg);cp.dispatchWorkgroups(M.ceil(cnt/s.p.wg));cpDsp++;}if(cp)cp.end();}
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

fn appendUnescaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8, rewrite_io: bool) !void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 1;
            const c: u8 = switch (s[i]) { 'n' => '\n', 't' => '\t', '"' => '"', '\\' => '\\', else => s[i] };
            try tmp.append(gpa, c);
        } else try tmp.append(gpa, s[i]);
    }
    if (!rewrite_io) { try out.appendSlice(gpa, tmp.items); return; }
    const raw = tmp.items;
    var k: usize = 0;
    while (k < raw.len) {
        if (std.ascii.isAlphabetic(raw[k]) or raw[k] == '_') {
            const st = k;
            k += 1;
            while (k < raw.len and (std.ascii.isAlphanumeric(raw[k]) or raw[k] == '_')) : (k += 1) {}
            const tok = raw[st..k];
            if (eql(tok, "source")) try out.appendSlice(gpa, "cp_src") else if (eql(tok, "aux")) try out.appendSlice(gpa, "cp_aux") else try out.appendSlice(gpa, tok);
        } else { try out.append(gpa, raw[k]); k += 1; }
    }
}

fn skipC(tags: []const Tag, start: usize, limit: usize) usize { var i = start; while (i < limit and tags[i] == .comment) : (i += 1) {} return i; }
fn matchParen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var d: usize = 0;
    for (start..limit) |i| { if (tags[i] == .l_paren) d += 1 else if (tags[i] == .r_paren) { d -= 1; if (d == 0) return i; } }
    return null;
}
fn propValEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_brace or tags[i] == .l_bracket) d += 1 else if (tags[i] == .r_paren or tags[i] == .r_brace or tags[i] == .r_bracket) d -|= 1 else if (tags[i] == .comma and d == 0) return i;
    }
    return limit;
}
fn sliceRange(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    if (start >= end or start >= tokens.len) return "";
    const starts = tokens.items(.start);
    const last = @min(end - 1, tokens.len - 1);
    return source[starts[start]..lexer.tokenEnd(source, tokens.items(.tag)[last], starts[last])];
}
fn unquote(raw: []const u8) []const u8 { return if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') raw[1 .. raw.len - 1] else raw; }
fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}
fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
