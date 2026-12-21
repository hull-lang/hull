//! Pure Layer 1 SoA-to-GPU table/column binding resolver and zero-JS-driver sync emitter.
//! Serializes mark `table` + bound column names into `SCENES[i].marks` and emits tree-shaken
//! `syncFromTable` JS code that reads directly from `G.__hull.tables` / `G.TABLES`.
//! ZERO hardcoded themes, palettes, or domain widgets.

const std = @import("std");
const ir_mod = @import("hull_ir");
const meta = @import("gpu_scene_meta.zig");
const shader_pass = @import("shader_pass.zig");

const theme_ir = ir_mod.theme_ir;
const gpu_scene = ir_mod.gpu_scene;
const GpuFeatures = gpu_scene.GpuFeatures;

pub const ColRef = struct {
    table: []const u8 = "",
    col: []const u8 = "",
};

pub fn canvasTableName(ir: *const ir_mod.IrModule, cv: *const gpu_scene.GpuCanvasIr) []const u8 {
    if (cv.table_name.len > 0) return cv.table_name;
    const dt = meta.defaultThemeOf(ir, cv);
    for (cv.marks.items) |*mk| {
        const tbl = markTableName(ir, dt, cv, mk);
        if (tbl.len > 0) return tbl;
    }
    return "";
}

pub fn markTableName(ir: *const ir_mod.IrModule, dt: []const u8, cv: *const gpu_scene.GpuCanvasIr, mk: *const gpu_scene.GpuMarkIr) []const u8 {
    switch (mk.*) {
        .path => |p| {
            if (p.data_table.len > 0) return p.data_table;
            return cv.table_name;
        },
        .rect => |r| {
            if (r.table.len > 0) return r.table;
            inline for (.{ r.x_expr, r.y_expr, r.w_expr, r.h_expr, r.radius_expr }) |e| {
                const c = resolveColRef(ir, cv, dt, "", e, false);
                if (c.table.len > 0) return c.table;
            }
            const fc = resolveColRef(ir, cv, dt, "", r.fill_expr, true);
            if (fc.table.len > 0) return fc.table;
            return cv.table_name;
        },
        .segment => |s| {
            if (s.table.len > 0) return s.table;
            inline for (.{ s.x0_expr, s.y0_expr, s.x1_expr, s.y1_expr }) |e| {
                const c = resolveColRef(ir, cv, dt, "", e, false);
                if (c.table.len > 0) return c.table;
            }
            const sc = resolveColRef(ir, cv, dt, "", s.stroke_expr, true);
            if (sc.table.len > 0) return sc.table;
            return cv.table_name;
        },
        .circle => |c| {
            if (c.table.len > 0) return c.table;
            inline for (.{ c.x_expr, c.y_expr, c.r_expr }) |e| {
                const r = resolveColRef(ir, cv, dt, "", e, false);
                if (r.table.len > 0) return r.table;
            }
            const fc = resolveColRef(ir, cv, dt, "", c.fill_expr, true);
            if (fc.table.len > 0) return fc.table;
            return cv.table_name;
        },
        .arc => |a| {
            if (a.table.len > 0) return a.table;
            inline for (.{ a.cx_expr, a.cy_expr, a.r_inner_expr, a.r_outer_expr, a.start_expr, a.end_expr }) |e| {
                const r = resolveColRef(ir, cv, dt, "", e, false);
                if (r.table.len > 0) return r.table;
            }
            const fc = resolveColRef(ir, cv, dt, "", a.fill_expr, true);
            if (fc.table.len > 0) return fc.table;
            return cv.table_name;
        },
        .media_quad => |q| {
            if (q.table.len > 0) return q.table;
            inline for (.{ q.x_expr, q.y_expr, q.w_expr, q.h_expr, q.glow_expr, q.dim_expr }) |e| {
                const r = resolveColRef(ir, cv, dt, "", e, false);
                if (r.table.len > 0) return r.table;
            }
            return cv.table_name;
        },
    }
}

pub fn appendMarkBindings(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    dt: []const u8,
    cv: *const gpu_scene.GpuCanvasIr,
    mk: *const gpu_scene.GpuMarkIr,
) !void {
    const tbl = markTableName(ir, dt, cv, mk);
    if (tbl.len > 0) try appendPropStr(gpa, out, "table", tbl);

    switch (mk.*) {
        .path => |p| {
            if (p.data_col.len > 0) try appendPropStr(gpa, out, "dataCol", p.data_col);
            if (p.x_col.len > 0) try appendPropStr(gpa, out, "xCol", p.x_col);
            if (p.y_col.len > 0) try appendPropStr(gpa, out, "yCol", p.y_col);
        },
        .rect => |r| {
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, r.x_expr, "xCol", "dx");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, r.y_expr, "yCol", "dy");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, r.w_expr, "wCol", "dw");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, r.h_expr, "hCol", "dh");
            const rc = resolveColRef(ir, cv, dt, tbl, r.radius_expr, false);
            if (rc.col.len > 0) try appendPropStr(gpa, out, "rCol", rc.col);
            const cc = resolveColRef(ir, cv, dt, tbl, r.fill_expr, true);
            if (cc.col.len > 0) try appendPropStr(gpa, out, "colorCol", cc.col);
        },
        .segment => |s| {
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, s.x0_expr, "x0Col", "dx0");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, s.y0_expr, "y0Col", "dy0");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, s.x1_expr, "x1Col", "dx1");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, s.y1_expr, "y1Col", "dy1");
            const cc = resolveColRef(ir, cv, dt, tbl, s.stroke_expr, true);
            if (cc.col.len > 0) try appendPropStr(gpa, out, "colorCol", cc.col);
        },
        .circle => |c| {
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, c.x_expr, "xCol", "dx");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, c.y_expr, "yCol", "dy");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, c.r_expr, "rCol", "dr");
            const cc = resolveColRef(ir, cv, dt, tbl, c.fill_expr, true);
            if (cc.col.len > 0) try appendPropStr(gpa, out, "colorCol", cc.col);
        },
        .arc => |a| {
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.cx_expr, "cxCol", "cx");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.cy_expr, "cyCol", "cy");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.r_inner_expr, "rInCol", "rIn");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.r_outer_expr, "rOutCol", "rOut");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.start_expr, "a0Col", "a0");
            try appendColOrNum(gpa, out, ir, cv, dt, tbl, a.end_expr, "a1Col", "a1");
            const cc = resolveColRef(ir, cv, dt, tbl, a.fill_expr, true);
            if (cc.col.len > 0) try appendPropStr(gpa, out, "colorCol", cc.col);
        },
        .media_quad => |q| {
            inline for (.{
                .{ q.x_expr, "xCol" },
                .{ q.y_expr, "yCol" },
                .{ q.w_expr, "wCol" },
                .{ q.h_expr, "hCol" },
                .{ q.glow_expr, "glowCol" },
                .{ q.dim_expr, "dimCol" },
            }) |pair| {
                const c = resolveColRef(ir, cv, dt, tbl, pair[0], false);
                if (c.col.len > 0) try appendPropStr(gpa, out, pair[1], c.col);
            }
        },
    }
}

pub fn resolveColRef(
    ir: *const ir_mod.IrModule,
    cv: *const gpu_scene.GpuCanvasIr,
    dt: []const u8,
    fallback_tbl: []const u8,
    expr: []const u8,
    is_color: bool,
) ColRef {
    const clean = std.mem.trim(u8, expr, " \t");
    if (clean.len == 0) return .{};
    if (ir.themes.resolveRef(clean, dt, false) != null) return .{};
    if (is_color and theme_ir.hexToLinearRgba(clean) != null) return .{};
    if (theme_ir.parsePxFloat(clean) != null) return .{};

    if (std.mem.indexOfScalar(u8, clean, '.')) |dot| {
        const lhs = clean[0..dot];
        const rhs = clean[dot + 1 ..];
        if (!isIdent(lhs) or !isIdent(rhs)) return .{};
        if (isThemeOrEnum(ir, lhs)) return .{};
        if (ir.findTable(lhs) != null) return .{ .table = lhs, .col = rhs };
        if (findParamTable(ir, cv.view_name, lhs)) |tn| return .{ .table = tn, .col = rhs };
        if (fallback_tbl.len > 0) return .{ .table = fallback_tbl, .col = rhs };
        return .{};
    }

    if (isIdent(clean) and fallback_tbl.len > 0) {
        if (ir.findTable(fallback_tbl)) |t| {
            if (t.findColumn(clean) != null) return .{ .table = fallback_tbl, .col = clean };
        }
    }
    return .{};
}

fn appendColOrNum(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    cv: *const gpu_scene.GpuCanvasIr,
    dt: []const u8,
    tbl: []const u8,
    expr: []const u8,
    col_key: []const u8,
    num_key: []const u8,
) !void {
    const c = resolveColRef(ir, cv, dt, tbl, expr, false);
    if (c.col.len > 0) {
        try appendPropStr(gpa, out, col_key, c.col);
        return;
    }
    const clean = std.mem.trim(u8, expr, " \t");
    if (clean.len > 0) {
        if (theme_ir.parsePxFloat(clean)) |v| {
            if (v != 0) {
                try out.append(gpa, ',');
                try out.appendSlice(gpa, num_key);
                try out.append(gpa, ':');
                try meta.appendF32(gpa, out, v);
            }
        }
    }
}

fn appendPropStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, val: []const u8) !void {
    try out.append(gpa, ',');
    try out.appendSlice(gpa, key);
    try out.append(gpa, ':');
    try meta.appendJsStr(gpa, out, val);
}

fn findParamTable(ir: *const ir_mod.IrModule, view_name: []const u8, param: []const u8) ?[]const u8 {
    for (ir.views.views.items) |*v| {
        if (!std.mem.eql(u8, v.name, view_name)) continue;
        for (v.params.items) |p| {
            if (std.mem.eql(u8, p.name, param) and ir.findTable(p.type_name) != null) return p.type_name;
        }
    }
    return null;
}

fn isThemeOrEnum(ir: *const ir_mod.IrModule, name: []const u8) bool {
    for (ir.themes.themes.items) |*t| if (std.mem.eql(u8, t.name, name)) return true;
    for (ir.enums.items) |*e| if (std.mem.eql(u8, e.name, name)) return true;
    return false;
}

fn isIdent(s: []const u8) bool {
    if (s.len == 0) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s[1..]) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '_')) return false;
    return true;
}

pub fn appendSyncFromTableJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, has_sp: bool, has_cp: bool) !void {
    const any_scene = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    try out.appendSlice(gpa, "let tbO=n=>n&&(o.tables?.[n]||G.__hull?.tables?.[n]||G.TABLES?.[n]),bT=[...new Set([sc.table,...sc.marks.map(m=>m.table)");
    if (has_sp) try out.appendSlice(gpa, ",...(sc.sp||[]).flatMap(p=>p.binds.map(b=>b.t))");
    if (has_cp) try out.appendSlice(gpa, ",...(sc.cp||[]).flatMap(p=>p.binds.map(b=>b.t))");
    try out.appendSlice(gpa, "].filter(Boolean))],bR=[],sF=(F=0,D=1)=>{if(!V())return pn||=1,!1;let P=pn;pn=0;");
    if (any_scene) try out.appendSlice(gpa, "if(P>1&&!bT.length)return aT(),!0;");
    try out.appendSlice(gpa, "F||=P>1;let C=0,Z=0;bT.map((n,i)=>{let t=tbO(n);if(!t)return;let r=t.state_rev||0,c=t.count||0,d=t.head||0,k=i*3,u=bR[k]==null&&!c&&!r;if(F||bR[k]!=r||bR[k+1]!=c||bR[k+2]!=d)bR[k]=r,bR[k+1]=c,bR[k+2]=d,u||(C=1);});");
    if (has_cp) try out.appendSlice(gpa, "if(!C&&hCP&&cpSt.some(s=>s.bs.some(st=>!cpPool[st.b.t]?._cpSeeded&&tbO(st.b.t))))C=1;");
    try out.appendSlice(gpa, "if(!C&&!P)return!1;\n");
    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\if(hP&&pm&&(!F||pTbl)){const t=tbO(pm.table||sc.table),v=t?.[pm.dataCol||pm.yCol||"values"];
            \\if(v?.length){const c=v.length,n=mn(mx(t.count|0,0),c),rg=t.policy===1||t.head>0,hd=rg?t.head>>>0:n,mk=(rg&&t.meta?.[5])||(rg&&!(c&(c-1))?c-1:0xffffffff),fv=v instanceof F32?v:F32.from(v);
            \\let a=INF,b=-INF;for(let i=0,o0=(hd-n)&mk;i<n;i++){const x=fv[(o0+i)&mk];if(x<a)a=x;if(x>b)b=x;}
            \\Object.assign(pSl,{values:fv,cap:c,mask:mk,head:hd,count:n,minVal:a,maxVal:b});pSl.meta[3]=(pSl.meta[3]+1)>>>0;pAct=pSl;pTbl=1;
            \\if(sh&&sB&&n){let dv=sh.dv,nb=eB(dv,sB,c*4,136),up=(o,s)=>{wb(sB,o,s.buffer,s.byteOffset,s.byteLength);du++;};
            \\if(nb!==sB){sB=nb;const p=cP(sh.pls);p&&(cG=mkBg(p,[[0,uB],[1,sB],[2,bB]]));}
            \\if(rg&&pLH>=0&&hd>pLH&&hd-pLH<c&&mk===c-1)for(const{byteOffset:o,byteLength:l}of computeDirtySlices(pLH,hd-pLH,c))up(o,fv.subarray(o>>2,(o+l)>>2));
            \\else up(0,rg?fv:fv.subarray(0,n));pLH=hd;}Z=1;}}
            \\
        );
    }
    if (feat.uses_rect) {
        try out.appendSlice(gpa,
            \\if(hR&&rm&&(!F||rTbl)){const t=tbO(rm.table||sc.table);if(t){const xA=rm.xCol&&t[rm.xCol],yA=rm.yCol&&t[rm.yCol],wA=rm.wCol&&t[rm.wCol],hA=rm.hCol&&t[rm.hCol];
            \\if(xA||yA||wA||hA){const rA=rm.rCol&&t[rm.rCol],cA=rm.colorCol&&t[rm.colorCol],or=t.order,n=mn(mx(t.count|0,0),t.cap||(xA||yA||wA||hA).length);
            \\if(rD.length<n*16)rD=new F32(mx(n,1)*16);const mc=rm.c[dk],fc=mc?mc.f:th.pr,r0=rm.rd||sc.rad||0,b0=rm.bw||0,dx=rm.dx||0,dy=rm.dy||0,dw=rm.dw||0,dh=rm.dh||0;
            \\for(let i=0;i<n;i++){const k=or?or[i]:i,q=i*16,rr=rA?rA[k]:r0;wr(rD,q,xA?xA[k]:dx,yA?yA[k]:dy,wA?wA[k]:dw,hA?hA[k]:dh);wr(rD,q+4,rr,rr,rr,rr);wCol(rD,q+8,cA,k,fc);wr(rD,q+12,b0,SH[2],SH[1],0);}
            \\rN=n;rSrc=null;rTbl=1;Z=1;}}}
            \\
        );
    }
    if (feat.uses_segment) {
        try out.appendSlice(gpa,
            \\if(hS&&sm&&(!F||sgTbl)){const t=tbO(sm.table||sc.table);if(t){const x0=sm.x0Col&&t[sm.x0Col],y0=sm.y0Col&&t[sm.y0Col],x1=sm.x1Col&&t[sm.x1Col],y1=sm.y1Col&&t[sm.y1Col];
            \\if(x0||y0||x1||y1){const cA=sm.colorCol&&t[sm.colorCol],or=t.order,n=mn(mx(t.count|0,0),t.cap||(x0||y0||x1||y1).length);
            \\if(sgD.length<n*12)sgD=new F32(mx(n,1)*12);const mc=sm.c[dk],s0=mc?mc.s:th.bd,sw=sm.sw||1.5,a0=sm.dx0||0,b0=sm.dy0||0,a1=sm.dx1||0,b1=sm.dy1||0;
            \\for(let i=0;i<n;i++){const k=or?or[i]:i,q=i*12;wr(sgD,q,x0?x0[k]:a0,y0?y0[k]:b0,x1?x1[k]:a1,y1?y1[k]:b1);wCol(sgD,q+4,cA,k,s0);wr(sgD,q+8,sw,0,0,0);}
            \\sgN=n;sgSrc=null;sgTbl=1;Z=1;}}}
            \\
        );
    }
    if (feat.uses_circle) {
        try out.appendSlice(gpa,
            \\if(hC&&cm&&(!F||crTbl)){const t=tbO(cm.table||sc.table);if(t){const xA=cm.xCol&&t[cm.xCol],yA=cm.yCol&&t[cm.yCol],rA=cm.rCol&&t[cm.rCol];
            \\if(xA||yA||rA){const cA=cm.colorCol&&t[cm.colorCol],or=t.order,n=mn(mx(t.count|0,0),t.cap||(xA||yA||rA).length);
            \\if(crD.length<n*12)crD=new F32(mx(n,1)*12);const mc=cm.c[dk],fc=mc?mc.f:th.pr,s0=mc?mc.s:th.bd,sw=cm.sw||0,dr=cm.dr||4,dx=cm.dx||0,dy=cm.dy||0;
            \\for(let i=0;i<n;i++){const k=or?or[i]:i,q=i*12;wr(crD,q,xA?xA[k]:dx,yA?yA[k]:dy,rA?rA[k]:dr,sw);wCol(crD,q+4,cA,k,fc);wr(crD,q+8,s0[0],s0[1],s0[2],s0[3]);}
            \\crN=n;crSrc=null;crTbl=1;Z=1;}}}
            \\
        );
    }
    if (feat.uses_arc) {
        try out.appendSlice(gpa,
            \\if(hA&&am&&(!F||arTbl)){const t=tbO(am.table||sc.table);if(t){const xA=am.cxCol&&t[am.cxCol],yA=am.cyCol&&t[am.cyCol],iA=am.rInCol&&t[am.rInCol],oA=am.rOutCol&&t[am.rOutCol],a0=am.a0Col&&t[am.a0Col],a1=am.a1Col&&t[am.a1Col];
            \\if(xA||yA||iA||oA||a0||a1){const cA=am.colorCol&&t[am.colorCol],or=t.order,n=mn(mx(t.count|0,0),t.cap||(a0||a1||xA||yA||iA||oA).length);
            \\if(arD.length<n*12)arD=new F32(mx(n,1)*12);const mc=am.c[dk],fc=mc?mc.f:th.pr,cx=am.cx||0,cy=am.cy||0,ri=am.rIn||0,ro=am.rOut||40,s0=am.a0||0,s1=am.a1||6.283;
            \\for(let i=0;i<n;i++){const k=or?or[i]:i,q=i*12;wr(arD,q,xA?xA[k]:cx,yA?yA[k]:cy,iA?iA[k]:ri,oA?oA[k]:ro);wr(arD,q+4,a0?a0[k]:s0,a1?a1[k]:s1,0,0);wCol(arD,q+8,cA,k,fc);}
            \\arN=n;arSrc=null;arTbl=1;Z=1;}}}
            \\
        );
    }
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa,
            \\if(hM&&mm&&tb){let t=tbO(mm.table||sc.table),q=tb.cap,v;if(t){let cp=(d,s)=>s&&d.set(s.length>q?s.slice(0,q):s);
            \\(v=t.tile_count?.[0])>0&&v!==tc&&sTC(v);cp(gA,t[mm.glowCol]);cp(dA,t[mm.dimCol]);
            \\if(v=t[mm.xCol])for(let i=0,n=mn(mx(t.count|0,0),q),y=t[mm.yCol],wa=t[mm.wCol],ha=t[mm.hCol];i<n;i++)wr(rc,i*4,v[i],y[i],wa[i],ha[i]);Z=1;}}
            \\
        );
    }
    if (has_cp) {
        try out.appendSlice(gpa, "if(hCP){let spRb=0;for(const s of cpSt){let rb=0;for(const st of s.bs){const r=upCpT(st,tbO(st.b.t));if(r===2){rb=1;spRb=1;}if(r)Z=1;}if(rb&&sh)cpBG(sh.dv,s);}");
        if (has_sp) try out.appendSlice(gpa, "if(hSP&&spRb&&sh)for(const s of spSt){let rb=0;for(const st of s.bs){const en=cpPool[st.b.t];if(en&&en.buf&&st.buf!==en.buf){st.buf=en.buf;rb=1;}}if(rb)spBG(sh.dv,s);}");
        try out.appendSlice(gpa, "}\n");
    }
    if (has_sp) {
        if (has_cp) {
            try out.appendSlice(gpa, "if(hSP)for(const s of spSt){let rb=0;for(const st of s.bs){const en=cpPool[st.b.t];if(en){st.n=en.n;if(en.buf&&st.buf!==en.buf){st.buf=en.buf;rb=1;}continue;}const r=upSpT(st,tbO(st.b.t));if(r===2)rb=1;if(r)Z=1;}if(rb&&sh)spBG(sh.dv,s);}\n");
        } else {
            try out.appendSlice(gpa, shader_pass.JS_SP_SYNC);
        }
    }
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa, "if((Z||P)&&D&&ok)rf();return!!(Z||P);};\n");
    } else {
        try out.appendSlice(gpa, "if((Z||P)&&D)rf();return!!(Z||P);};\n");
    }
}
