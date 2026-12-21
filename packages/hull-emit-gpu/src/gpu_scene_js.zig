//! Pure Layer 1 tree-shaken multi-canvas 3-tier GPU runtime emitter (`webgpu -> webgl2 -> canvas2d`).
//! Tree-shakes EVERY mark's JS state, buffers, WebGPU/WebGL2/Canvas2D draw code, tooltips, and APIs
//! strictly from `ir.gpu_features` so single-mark bundles stay compact (< 22 KB JS + WGSL; < 16 KB MediaQuad).
//! ZERO hardcoded hex/RGB colors or domain widget names.

const std = @import("std");
const ir_mod = @import("hull_ir");
const meta = @import("gpu_scene_meta.zig");
const bind = @import("gpu_scene_bind.zig");
const gl = @import("gpu_scene_gl.zig");
const draw = @import("gpu_scene_draw.zig");
const tooltip = @import("gpu_tooltip_js.zig");
const host_js = @import("gpu_host_js.zig");
const shader_pass = @import("shader_pass.zig");
const compute_pass = @import("compute_pass.zig");

const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub fn emitSceneJs(gpa: std.mem.Allocator, ir: *const ir_mod.IrModule, passes: *const shader_pass.ShaderPassSet, cpasses: *const compute_pass.ComputePassSet) ![]u8 {
    const feat = ir.gpu_features;
    const has_sp = passes.hasAny();
    const has_cp = cpasses.hasAny();
    const any_inst = feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    const any_scene = feat.uses_path or any_inst;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 8192);

    try meta.appendScenesJs(gpa, &out, ir, passes, cpasses);
    try out.appendSlice(gpa, JS_PRELUDE);
    if (feat.uses_path) try out.appendSlice(gpa, "const INF=Infinity,MB=1024;\n");
    if (any_scene or has_sp or has_cp) try out.appendSlice(gpa, JS_BUF_UTIL);
    if (any_inst) try out.appendSlice(gpa, JS_INST_UTILS);
    try draw.appendSoaHelpersJs(gpa, &out, feat);
    try gl.appendWebGl2Js(gpa, &out, feat);
    if (has_sp) try out.appendSlice(gpa, shader_pass.JS_SP_GL_FALLBACK);
    try draw.appendDeviceAndPipelinesJs(gpa, &out, feat, has_sp, has_cp);
    try draw.appendC2dDrawJs(gpa, &out, feat, has_sp);
    try tooltip.appendTooltipHelpersJs(gpa, &out, feat);
    try appendCanvasFn(gpa, &out, feat, any_scene, any_inst, has_sp, has_cp);
    try host_js.appendHostAndManagerJs(gpa, &out, feat, has_sp);
    return out.toOwnedSlice(gpa);
}

fn appendCanvasFn(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, any_scene: bool, any_inst: bool, has_sp: bool, has_cp: bool) !void {
    const pure_media = feat.uses_media_quad and !any_scene and !has_sp and !has_cp;
    try out.appendSlice(gpa,
        \\export async function initGpuCanvas(sc,o={}){
        \\let{document:D,requestAnimationFrame:rF}=G,now=()=>performance.now(),f=sc.feats,wC=o.wgsl||D?.getElementById("__hull_wgsl")?.textContent||"",el=[],cv=o.canvas||D?.querySelector(`canvas[data-hull-gpu="${sc.id}"]`),dk=iD(o.dark??D?.documentElement?.dataset?.theme),th=sc.th[dk],w=sc.w||720,h=sc.h||320,rz=1,fr=0,ms=0,ge=0,rec=0,pn=0,dp=0,sh,cx,c2,C2="canvas2d",bk=C2,_ef,_lf,_R,V=()=>!dp&&iV(cv,D);
        \\
    );
    if (any_scene or has_sp or has_cp) try out.appendSlice(gpa, "let wb=(b,x,d,s,l)=>sh.dv.queue.writeBuffer(b,x,d,s,l);\n");
    if (any_scene) {
        try out.appendSlice(gpa,
            \\let hG=!!(f&223),hP=!!(f&1),uH=hG?new AB(160):0,uI=uH&&new U32(uH,0,4),uF=uH&&new F32(uH),P=sc.pad||[0,0,0,0],SH=sc.sh||[0,0,0,0],uB,hx=-1,hb=-1,lo=0,hi=1,bc=256,du=0,lr=-1,lb=-1,glG,pl=P[3]||(hP?16:0),pt=P[0]||(hP?16:0),pr=P[1]||(hP?16:0),pb=P[2]||(hP?16:0);
            \\
        );
    }
    if (feat.uses_path) try out.appendSlice(gpa, "let pm=sc.marks.find(m=>m.k==\"path\"),cP=p=>(pm?.rm==2||((f&128)&&!(f&64)))?p.bP:(f&64)?p.cP:0,sl=hP&&(o.hull||createRingSlab(sc.cap)),cb=hP&&new F32(MB*4),pSl=hP&&{meta:new U32(4)},pAct=sl,pTbl=0,pLH=-1,sB,bB,cG,pG;\n");
    if (any_inst) try out.appendSlice(gpa, "const cCol=(v,d)=>Array.isArray(v)?v:d,iCap=mn(mx(sc.cap,1),1024);\n");
    if (feat.uses_rect) try out.appendSlice(gpa, "const hR=!!(f&2),rm=sc.marks.find(m=>m.k===\"rect\");let rB,rG,rD=new F32(iCap*16),rN=0,rSrc,rTbl=0;\n");
    if (feat.uses_segment) try out.appendSlice(gpa, "const hS=!!(f&4),sm=sc.marks.find(m=>m.k===\"seg\");let sgB,sgG,sgD=new F32(iCap*12),sgN=0,sgSrc,sgTbl=0;\n");
    if (feat.uses_circle) try out.appendSlice(gpa, "const hC=!!(f&8),cm=sc.marks.find(m=>m.k===\"circ\");let crB,crG,crD=new F32(iCap*12),crN=0,crSrc,crTbl=0;\n");
    if (feat.uses_arc) try out.appendSlice(gpa, "const hA=!!(f&16),am=sc.marks.find(m=>m.k===\"arc\");let arB,arG,arD=new F32(iCap*12),arN=0,arSrc,arTbl=0;\n");
    if (feat.uses_media_quad) try out.appendSlice(gpa, JS_MEDIA_VARS);
    if (has_cp) try out.appendSlice(gpa, compute_pass.JS_CP_CANVAS_VARS);
    if (has_sp) try out.appendSlice(gpa, shader_pass.JS_SP_CANVAS_VARS);

    try out.appendSlice(gpa, "_E.push(_ef=m=>(ge++,el.push(m)));\n");
    if (any_scene) try out.appendSlice(gpa, "let mkBg=(p,e)=>sh.dv.createBindGroup({layout:p.getBindGroupLayout(0),entries:e.map(([b,x])=>({binding:b,resource:{buffer:x}}))});\n");
    try out.appendSlice(gpa, "let sG=async()=>{\n");
    if (pure_media) {
        try out.appendSlice(gpa, "if(!(ext||hVF||xs))return!1;\n");
    } else if (feat.uses_media_quad) {
        try out.appendSlice(gpa, "if(hM&&!(ext||hVF||xs))return!1;\n");
    }
    try out.appendSlice(gpa, "if(dp||!cv||!(sh=await aG(wC))||dp||!(cx=cv.getContext(\"webgpu\")))return!1;\ncx.configure({device:sh.dv,format:sh.fm,alphaMode:\"premultiplied\"});let pls=");
    if (has_sp and has_cp) try out.appendSlice(gpa, "eP(sh,f,sc.sp,sc.cp)")
    else if (has_sp) try out.appendSlice(gpa, "eP(sh,f,sc.sp)")
    else if (has_cp) try out.appendSlice(gpa, "eP(sh,f,sc.cp)")
    else try out.appendSlice(gpa, "eP(sh,f)");
    if (has_cp) {
        try out.appendSlice(gpa, ",dv=sh.dv,U=GPUBufferUsage,C=U.COPY_DST,S=U.STORAGE;\n");
    } else {
        try out.appendSlice(gpa, ",dv=sh.dv;\n");
    }
    if (any_scene) try out.appendSlice(gpa, "if(hG)uB=dv.createBuffer({size:160,usage:72});\n");
    if (has_cp) try out.appendSlice(gpa, compute_pass.JS_CP_INIT);
    if (has_sp) {
        if (has_cp) {
            try out.appendSlice(gpa, "if(hSP){camB=dv.createBuffer({size:32,usage:72});for(const s of spSt){for(const st of s.bs){const en=cpPool[st.b.t];st.buf=en?.buf||dv.createBuffer({size:mx(st.b.cap*mx(st.b.cols.length,1)*4,16),usage:136});}spBG(dv,s);}}\n");
        } else {
            try out.appendSlice(gpa, "if(hSP){camB=dv.createBuffer({size:32,usage:72});for(const s of spSt){for(const st of s.bs)st.buf=dv.createBuffer({size:mx(st.b.cap*4,16),usage:136});spBG(dv,s);}}\n");
        }
    }
    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\if(hP&&pAct){sB=dv.createBuffer({size:mx(pAct.cap,1)*4,usage:136});bB=dv.createBuffer({size:MB*16,usage:128});
            \\let cp=cP(pls);cp&&(cG=mkBg(cp,[[0,uB],[1,sB],[2,bB]]));pls.pP&&(pG=mkBg(pls.pP,[[0,uB],[3,bB]]));pAct.count&&pAct.values&&wb(sB,0,pAct.values.buffer,pAct.values.byteOffset,pAct.cap*4);}
            \\
        );
    }
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa,
            \\if(tb&&pls.mP){let q=tb.cap;mS=mx(dv.limits?.minUniformBufferOffsetAlignment||0,256);mF=mS>>2;mB=dv.createBuffer({size:q*mS,usage:72});mH=new F32(q*mF);mD=U32.from({length:q},(_,i)=>i*mS);mE=[{buffer:mB,offset:0,size:96},0,pls.mSmp].map((resource,binding)=>({binding,resource}));mL={layout:pls.mBgl,entries:mE};}
            \\
        );
    }
    try out.appendSlice(gpa, "bk=\"webgpu\";return!0;};\nlet tF=()=>");
    if (pure_media) try out.appendSlice(gpa, "(glM=gM(cv))?(bk=\"webgl2\",1):")
    else if (feat.uses_media_quad) try out.appendSlice(gpa, "hM&&(glM=gM(cv))?(bk=\"webgl2\",1):");
    if (has_sp) try out.appendSlice(gpa, "hSP&&!(f&63)&&(glSP=gSP(cv))?(bk=\"webgl2\",1):");
    if (feat.uses_rect) {
        if (has_sp) try out.appendSlice(gpa, "(f&2)&&!(f&317)&&(glG=gG(cv))?(bk=\"webgl2\",1):")
        else try out.appendSlice(gpa, "(f&2)&&!(f&61)&&(glG=gG(cv))?(bk=\"webgl2\",1):");
    }
    try out.appendSlice(gpa,
        \\(c2=cv.getContext("2d"))?(bk=C2,1):0;
        \\let fb=()=>{if(!cv||tF())return;let p=cv.parentNode,n=p&&cv.cloneNode?.(!1);n&&(p.replaceChild(n,cv),cv=n,tF())||(bk=C2);};
        \\
    );
    if (pure_media) {
        try out.appendSlice(gpa, "_L.push(_lf=async()=>{if(dp)return;o.onDeviceLost?.();mB?.destroy?.();mB=sh=cx=0;rec++;await sG()||fb();rz=1;});await sG()||fb();\n");
    } else {
        try out.appendSlice(gpa, "let dB=()=>{");
        if (any_scene) try out.appendSlice(gpa, "uB?.destroy?.();uB=0;");
        if (feat.uses_path) try out.appendSlice(gpa, "sB?.destroy?.();bB?.destroy?.();sB=bB=cG=pG=0;");
        if (feat.uses_rect) try out.appendSlice(gpa, "rB?.destroy?.();rB=rG=0;");
        if (feat.uses_segment) try out.appendSlice(gpa, "sgB?.destroy?.();sgB=sgG=0;");
        if (feat.uses_circle) try out.appendSlice(gpa, "crB?.destroy?.();crB=crG=0;");
        if (feat.uses_arc) try out.appendSlice(gpa, "arB?.destroy?.();arB=arG=0;");
        if (feat.uses_media_quad) try out.appendSlice(gpa, "mB?.destroy?.();mB=0;");
        if (has_sp and has_cp) {
            try out.appendSlice(gpa, "camB?.destroy?.();camB=0;for(const s of spSt){for(const st of s.bs){cpPool[st.b.t]?.buf!==st.buf&&st.buf?.destroy?.();st.buf=0;}s.bg=0;}");
            try out.appendSlice(gpa, "for(const s of cpSt){s.uB?.destroy?.();s.uB=s.bg=0;}for(const k in cpPool){cpPool[k]?.buf?.destroy?.();delete cpPool[k];}");
        } else if (has_sp) {
            try out.appendSlice(gpa, "camB?.destroy?.();camB=0;for(const s of spSt){for(const st of s.bs){st.buf?.destroy?.();st.buf=0;}s.bg=0;}");
        } else if (has_cp) {
            try out.appendSlice(gpa, "for(const s of cpSt){s.uB?.destroy?.();s.uB=s.bg=0;}for(const k in cpPool){cpPool[k]?.buf?.destroy?.();delete cpPool[k];}");
        }
        try out.appendSlice(gpa, "};\n");
        if (any_scene) {
            try out.appendSlice(gpa, "_L.push(_lf=async()=>{if(dp)return;o.onDeviceLost?.();let p_=cv;dB();sh=cx=0;rec++;await sG()||fb();if(!dp&&cv!==p_)_ht?.bd(cv);rz=1;});await sG()||fb();\n");
        } else {
            try out.appendSlice(gpa, "_L.push(_lf=async()=>{if(dp)return;o.onDeviceLost?.();dB();sh=cx=0;rec++;await sG()||fb();rz=1;});await sG()||fb();\n");
        }
    }
    try out.appendSlice(gpa,
        \\let sy=(ew,eh)=>{if(!cv)return 0;let dp=mn(G.devicePixelRatio||1,2),a=(ew>0?rn(ew):cv.clientWidth)||w,b=(eh>0?rn(eh):cv.clientHeight)||h,rw=rn(a*dp),rh=rn(b*dp);if(!rz&&w==a&&h==b&&cv.width==rw&&cv.height==rh)return 0;rz=0;w=a;h=b;cv.width=rw;cv.height=rh;
        \\
    );
    if (pure_media) try out.appendSlice(gpa, "glM?.gl.viewport(0,0,rw,rh);lay();")
    else if (feat.uses_media_quad) try out.appendSlice(gpa, "glM?.gl.viewport(0,0,rw,rh);hM&&lay();");
    if (has_sp) try out.appendSlice(gpa, "glSP?.gl.viewport(0,0,rw,rh);");
    if (feat.uses_rect) try out.appendSlice(gpa, "glG?.gl.viewport(0,0,rw,rh);");
    if (feat.uses_path) try out.appendSlice(gpa, "if(hP)bc=cl(pm&&pm.rb?pm.rb:(w-pl-pr|0),2,MB);");
    try out.appendSlice(gpa, "c2?.setTransform(dp,0,0,dp,0,0);return 1;};on(G,\"resize\",_R=()=>dp||(rz=1,rZ()));\n");

    if (feat.uses_rect) try out.appendSlice(gpa, JS_PACK_RECTS);
    if (feat.uses_segment) try out.appendSlice(gpa, JS_PACK_SEGS);
    if (feat.uses_circle) try out.appendSlice(gpa, JS_PACK_CIRCS);
    if (feat.uses_arc) try out.appendSlice(gpa, JS_PACK_ARCS);
    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\let pB=(a,t)=>{if(!sl)return[];pAct=sl;pTbl=0;pLH=-1;let s=sl.pushSamples(a,t);if(sh&&sB)for(let d of s)wb(sB,d.byteOffset,sl.buffer,d.byteOffset,d.byteLength),du++;return s;},pS=(v,t)=>pB([v],t!=null?[t]:void 0),sSr=a=>{if(!sl)return;sl.meta[0]=sl.meta[1]=0;pB(a);rf();};
            \\
        );
    }
    try bind.appendSyncFromTableJs(gpa, out, feat, has_sp, has_cp);

    try out.appendSlice(gpa, "let rf=(fi=fr,ef=0,uS=0,nS=0)=>{if(dp)return 0;if(!V()){pn||=1;return 0;}let t0=now();nS||sy();\n");
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa, "let mC=mm?.c?.[dk],rM=mm?.rd||sc.rad||0,bM=mC?.b||th.bd,gL=mC?.g||th.ac;tb&&rc[2]<=0&&lay();\n");
    }
    try out.appendSlice(gpa, "if(sh&&cx){let{dv,pls}=sh;\n");
    if (has_cp) {
        try out.appendSlice(gpa, "if(hCP){const nw=now(),dt=fr?cl((nw-cpLt)*1e-3,1e-4,.05):1/60;cpLt=nw;for(const s of cpSt){if(!s.uB)continue;const cnt=s.p.ec?s.p.cnt:mx(s.bs[0]?.n||s.p.cnt||1,1),cap=mx(s.bs[0]?.b.cap||cnt,1);cpUF[0]=dt;cpUF[1]=(nw-cpT0)*1e-3;cpUU[2]=cnt;cpUU[3]=cap;");
        if (has_sp) try out.appendSlice(gpa, "cpUF[4]=camU?camU[0]:0;cpUF[5]=camU?camU[1]:0;") else try out.appendSlice(gpa, "cpUF[4]=0;cpUF[5]=0;");
        try out.appendSlice(gpa, "cpUF[6]=w;cpUF[7]=h;wb(s.uB,0,cpUAb,0,32);}}\n");
    }
    if (has_sp) try out.appendSlice(gpa, "if(hSP&&camB){camU[4]=(now()-spT0)*1e-3;camU[5]=w;camU[6]=h;camU[7]=dk;wb(camB,0,camU.buffer,0,32);}\n");
    if (any_scene) try appendGpuSceneUpload(gpa, out, feat);
    if (feat.uses_media_quad) try out.appendSlice(gpa, JS_GPU_MEDIA_UPLOAD);
    try out.appendSlice(gpa, "let en=dv.createCommandEncoder();");
    if (has_cp) try out.appendSlice(gpa, compute_pass.JS_CP_DISPATCH);
    if (feat.uses_path) try out.appendSlice(gpa, "if(hP&&pAct&&cG&&(lr!==pAct.meta[3]||lb!==bc)){let cp=en.beginComputePass();cp.setPipeline(cP(pls));cp.setBindGroup(0,cG);cp.dispatchWorkgroups((bc+63)>>6);cp.end();lr=pAct.meta[3];lb=bc;}\n");
    try out.appendSlice(gpa, "let rp=en.beginRenderPass({colorAttachments:[{view:cx.getCurrentTexture().createView(),clearValue:th.bg,loadOp:\"clear\",storeOp:\"store\"}]});\n");
    if (has_sp) try out.appendSlice(gpa, "if(hSP)for(const s of spSt){const pl=pls[\"sp\"+s.p.i];if(pl&&s.bg){rp.setPipeline(pl);rp.setBindGroup(0,s.bg);rp.draw(4,s.p.md===\"instanced\"?mx(s.bs[0]?.n||s.p.inst||1,1):mx(s.p.inst||1,1));}}\n");
    if (feat.uses_rect) try out.appendSlice(gpa, "if(hR&&rN&&rG){rp.setPipeline(pls.rP);rp.setBindGroup(0,rG);rp.draw(4,rN);}\n");
    if (feat.uses_segment) try out.appendSlice(gpa, "if(hS&&sgN&&sgG){rp.setPipeline(pls.sP);rp.setBindGroup(0,sgG);rp.draw(4,sgN);}\n");
    if (feat.uses_path) try out.appendSlice(gpa, "if(hP&&pAct&&pAct.count>1&&pG){rp.setPipeline(pls.pP);rp.setBindGroup(0,pG);rp.draw(4,bc-1);}\n");
    if (feat.uses_circle) try out.appendSlice(gpa, "if(hC&&crN&&crG){rp.setPipeline(pls.kP);rp.setBindGroup(0,crG);rp.draw(4,crN);}\n");
    if (feat.uses_arc) try out.appendSlice(gpa, "if(hA&&arN&&arG){rp.setPipeline(pls.aP);rp.setBindGroup(0,arG);rp.draw(4,arN);}\n");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "if(tb&&mB&&pls.mP){rp.setPipeline(pls.mP);for(let i=0,vf;i<tc;i++)if(vf=fA[i])mE[1].resource=dv.importExternalTexture({source:vf}),xi++,rp.setBindGroup(0,dv.createBindGroup(mL),mD,i,1),rp.draw(4,1);mE[1].resource=0;}\n");
    try out.appendSlice(gpa, "rp.end();dv.queue.submit([en.finish()]);\n");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "if(tb){for(let i=0;i<tc;i++)fA[i]=0,uS&&cS(i);while(ow.length)clF(ow.pop());}\n");

    if (feat.uses_media_quad) try out.appendSlice(gpa, JS_GL_MEDIA_DRAW);
    if (has_sp) try out.appendSlice(gpa, "}else if(glSP&&camU){const{gl:g,pr:gp,u}=glSP;g.clearColor(...th.bg);g.clear(g.COLOR_BUFFER_BIT);g.useProgram(gp);g.uniform4f(u[0],camU[0],camU[1],camU[2],camU[3]);g.uniform4f(u[1],(now()-spT0)*1e-3,w,h,dk);g.uniform4f(u[2],...th.bg);g.uniform4f(u[3],...(th.pr||th.ac));g.drawArrays(g.TRIANGLE_STRIP,0,4);\n");
    if (feat.uses_rect) try appendGlGeoDraw(gpa, out);
    try appendC2dBranch(gpa, out, feat, any_scene, has_sp);
    try out.appendSlice(gpa, "fr++;ms=now()-t0;return ms;};\n");
    try appendApiObject(gpa, out, feat, any_scene, has_sp, has_cp);
}

fn appendGpuSceneUpload(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures) !void {
    try out.appendSlice(gpa, "if(hG&&uB){\n");
    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\let mc=pm?.c[dk],a=pAct,n=a?.count||0,Z=[0,0,0,0];a&&(lo=n&&a.minVal<INF?a.minVal:0,hi=n&&a.maxVal>-INF?mx(a.maxVal,lo+1e-3):1);
            \\uI.set([n,a?.head||0,a?.mask||0,bc]);uF.set([lo,hi,w,h,hx,pl,pt,pr,pb,pm?.sw||2,sc.rad||0,SH[2],...(mc?mc.s:th.pr),...(mc?mc.f0:Z),...(mc?mc.f1:Z),...(mc?mc.h:th.ac),...th.bd,...th.sh],4);
            \\
        );
    } else {
        try out.appendSlice(gpa, "uI.set([0,0,0,bc]);uF.set([0,1,w,h,hx,pl,pt,pr,pb,2,sc.rad||0,SH[2],...th.pr,0,0,0,0,0,0,0,0,...th.ac,...th.bd,...th.sh],4);\n");
    }
    try out.appendSlice(gpa, "wb(uB,0,uH,0,160);\n");
    if (feat.uses_rect) try out.appendSlice(gpa, "if(hR&&rN&&pls.rP){let nb=eB(dv,rB,rN*64,136);if(nb!==rB)rB=nb,rG=mkBg(pls.rP,[[0,uB],[4,rB]]);wb(rB,0,rD.buffer,rD.byteOffset,rN*64);}\n");
    if (feat.uses_segment) try out.appendSlice(gpa, "if(hS&&sgN&&pls.sP){let nb=eB(dv,sgB,sgN*48,136);if(nb!==sgB)sgB=nb,sgG=mkBg(pls.sP,[[0,uB],[5,sgB]]);wb(sgB,0,sgD.buffer,sgD.byteOffset,sgN*48);}\n");
    if (feat.uses_circle) try out.appendSlice(gpa, "if(hC&&crN&&pls.kP){let nb=eB(dv,crB,crN*48,136);if(nb!==crB)crB=nb,crG=mkBg(pls.kP,[[0,uB],[6,crB]]);wb(crB,0,crD.buffer,crD.byteOffset,crN*48);}\n");
    if (feat.uses_arc) try out.appendSlice(gpa, "if(hA&&arN&&pls.aP){let nb=eB(dv,arB,arN*48,136);if(nb!==arB)arB=nb,arG=mkBg(pls.aP,[[0,uB],[7,arB]]);wb(arB,0,arD.buffer,arD.byteOffset,arN*48);}\n");
    try out.appendSlice(gpa, "}\n");
}

fn appendGlGeoDraw(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(gpa, "}else if(glG){const{gl:g,pr:gp,u}=glG,u4=(k,...a)=>g.uniform4f(u[k],...a);g.clearColor(...th.bg);g.clear(g.COLOR_BUFFER_BIT);g.useProgram(gp);u4(3,...th.bd);\n");
    try out.appendSlice(gpa, "if(hR)for(let i=0;i<rN;i++){const o=i*16;u4(0,rD[o],rD[o+1],rD[o+2],rD[o+3]);u4(1,w,h,rD[o+4],rD[o+12]);u4(2,rD[o+8],rD[o+9],rD[o+10],rD[o+11]);g.drawArrays(g.TRIANGLE_STRIP,0,4);}\n");
}

fn appendC2dBranch(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, any_scene: bool, has_sp: bool) !void {
    try out.appendSlice(gpa, "}else{\nif(c2)d2(c2,{w,h");
    if (has_sp) try out.appendSlice(gpa, ",camU");
    if (any_scene) try out.appendSlice(gpa, ",pl,pt,pr,pb,bc");
    if (feat.uses_path) try out.appendSlice(gpa, ",sl:pAct,cb,pm");
    if (feat.uses_rect) try out.appendSlice(gpa, ",rD,rN");
    if (feat.uses_segment) try out.appendSlice(gpa, ",sgD,sgN");
    if (feat.uses_circle) try out.appendSlice(gpa, ",crD,crN");
    if (feat.uses_arc) try out.appendSlice(gpa, ",arD,arN");
    if (feat.uses_media_quad) try out.appendSlice(gpa, ",mc:mC,rd:rM,tb,tc,fOf:i=>fO(i,fi,ef,uS,mC,0),cS,uS");
    try out.appendSlice(gpa, "},th,dk);\n");
    if (feat.uses_path) try out.appendSlice(gpa, "else if(hP&&pAct){const d=decimateMinMaxCpu(pAct,bc,cb);lo=d.minY;hi=d.maxY;}\n");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "else if(tb&&uS)for(let i=0;i<tc;i++)cS(i);\n");
    try out.appendSlice(gpa, "}\n");
}

fn appendApiObject(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, any_scene: bool, has_sp: bool, has_cp: bool) !void {
    if (feat.uses_path) try out.appendSlice(gpa, "let sH=x=>{hx=x;let q=mx(w-pl-pr,1);hb=x<pl||x>pl+q?-1:cl(rn((x-pl)/q*(bc-1)),0,bc-1);rf();};\n");
    try tooltip.appendCanvasTooltipJs(gpa, out, feat);
    if (feat.uses_path) try out.appendSlice(gpa, "let _pm,_pl;if(!_ht&&cv&&hP){_pm=e=>sH(e.clientX-cv.getBoundingClientRect().left);_pl=()=>sH(-1);on(cv,\"pointermove\",_pm);on(cv,\"pointerleave\",_pl);}\n");
    if (feat.uses_media_quad) try out.appendSlice(gpa, JS_MEDIA_CONTROLS);
    try out.appendSlice(gpa, "let _D=()=>{if(dp)return;dp=1;on(G,\"resize\",_R,1);rmA(_E,_ef);rmA(_L,_lf);");
    if (!any_scene and !has_sp and !has_cp and feat.uses_media_quad) {
        try out.appendSlice(gpa, "mB?.destroy?.();mB=0;");
    } else {
        try out.appendSlice(gpa, "dB();");
    }
    if (any_scene) try out.appendSlice(gpa, "_ht?.dp();");
    if (feat.uses_path) try out.appendSlice(gpa, "_pm&&cv&&(on(cv,\"pointermove\",_pm,1),on(cv,\"pointerleave\",_pl,1));");
    if (feat.uses_rect) try out.appendSlice(gpa, "glG=0;");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "sPl(0);cA();while(ow.length)clF(ow.pop());fA?.fill(0);sr=glM=0;");
    if (has_sp) try out.appendSlice(gpa, "glSP=0;");
    try out.appendSlice(gpa, "cx?.unconfigure?.();sh=cx=c2=0;};\n");
    try out.appendSlice(gpa, "let sf=(fi=fr,ef)=>rf(fi,ef,0),sD=v=>(dk=iD(v),th=sc.th[dk]),aT=()=>{if(!V()){pn=2;return;}");
    const any_inst = feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    if (any_inst) try out.appendSlice(gpa, "let rT=0;");
    if (feat.uses_rect) try out.appendSlice(gpa, "rSrc?packRects(rSrc):rTbl&&(rT=1);");
    if (feat.uses_segment) try out.appendSlice(gpa, "sgSrc?packSegs(sgSrc):sgTbl&&(rT=1);");
    if (feat.uses_circle) try out.appendSlice(gpa, "crSrc?packCircs(crSrc):crTbl&&(rT=1);");
    if (feat.uses_arc) try out.appendSlice(gpa, "arSrc?packArcs(arSrc):arTbl&&(rT=1);");
    if (any_inst) try out.appendSlice(gpa, "rT&&sF(1,0);");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "ok&&rf();}") else try out.appendSlice(gpa, "rf();}");
    if (feat.uses_media_quad and !any_scene) {
        try out.appendSlice(gpa, ",sT=v=>(sD(v),aT()),sP=p=>{if(!p)return;let c=mm?.c?.[dk],S=v=>\"\"+v===v;[[\"bg\",0,p.bg],[\"bd\",1,p.border,\"b\",\"bx\"],[\"ac\",3,p.accent,\"g\",\"gx\"]].map(([k,i,v,m,x])=>{let r=h2r(v);r&&(th[k]=r,S(v)&&(th.hx[i]=v),c&&m&&(c[m]=r,S(v)&&(c[x]=v)));});");
    } else {
        try out.appendSlice(gpa, ",sT=v=>{sD(v);aT();},sP=p=>{if(!p)return;let V=[p.bg,p.border,p.primary??p.series?.[0],p.accent],S=v=>\"\"+v===v,[bg,bd,pr,ac]=\"bg bd pr ac\".split(\" \").map((k,i)=>{let v=V[i],c=h2r(v);if(c)th[k]=c,S(v)&&(th.hx[i]=v);return c;});");
        if (any_scene) try out.appendSlice(gpa, "p.series&&(th.series=[...p.series],th.sr=p.series.map(h2r).filter(v=>v));");
        if (feat.uses_path and !any_inst and !feat.uses_media_quad) {
            try out.appendSlice(gpa, "let c=pm?.c?.[dk],fa=(x,y)=>[x[0],x[1],x[2],x[3]<1?x[3]:y[3]];c&&(pr&&(c.s=pr,S(V[2])&&(c.sx=V[2]),c.f0x&&(c.f0=fa(pr,c.f0),S(V[2])&&(c.f0x=V[2]))),bg&&c.f1x&&(c.f1=fa(bg,c.f1),S(V[0])&&(c.f1x=V[0])),ac&&(c.h=ac));");
        } else if (any_scene or feat.uses_media_quad) {
            try out.appendSlice(gpa, "let st=(o,k,c,v,x)=>c&&(o[k]=c,x&&S(v)&&(o[x]=v)),fa=(x,y)=>[x[0],x[1],x[2],x[3]<1?x[3]:y[3]];for(let m of sc.marks){let c=m.c?.[dk];if(!c)continue;");
            if (feat.uses_path) try out.appendSlice(gpa, "if(m.k==\"path\"){st(c,\"s\",pr,V[2],\"sx\");ac&&(c.h=ac);pr&&c.f0x&&st(c,\"f0\",fa(pr,c.f0),V[2],\"f0x\");bg&&c.f1x&&st(c,\"f1\",fa(bg,c.f1),V[0],\"f1x\");}");
            if (feat.uses_rect) try out.appendSlice(gpa, "if(m.k==\"rect\"){st(c,\"f\",pr,V[2],\"fx\");ac&&(c.h=ac);bd&&(c.b=bd);}");
            if (feat.uses_segment) try out.appendSlice(gpa, "if(m.k==\"seg\"&&bd)c.s=bd;");
            if (feat.uses_circle) try out.appendSlice(gpa, "if(m.k==\"circ\"){pr&&(c.f=pr);bd&&(c.s=bd);}");
            if (feat.uses_arc) try out.appendSlice(gpa, "if(m.k==\"arc\"&&pr)c.f=pr;");
            if (feat.uses_media_quad) try out.appendSlice(gpa, "if(m.k==\"media\"){st(c,\"b\",bd,V[1],\"bx\");st(c,\"g\",ac,V[3],\"gx\");}");
            try out.appendSlice(gpa, "}");
        }
    }
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa, "aT();},rZ=(a,b)=>!V()||(a===0&&b===0)?(rz=1,pn||=1):sy(a,b)?pn?sF():ok&&rf(fr,0,0,1):pn&&sF();\n");
    } else {
        try out.appendSlice(gpa, "aT();},rZ=(a,b)=>!V()||(a===0&&b===0)?(rz=1,pn||=1):sy(a,b)?pn?sF():rf(fr,0,0,1):pn&&sF();\n");
    }
    try out.appendSlice(gpa, "let api={id:sc.id,scene:sc,get backend(){return bk;},get disposed(){return!!dp;},get _cv(){return cv;},_ht:!!bT.length,_v:V,_rz:rZ,renderFrame:rf,stepFrame:sf,_sd:sD,_at:aT,setTheme:sT,setPalette:sP,syncFromTable:sF,dispose:_D");
    if (any_scene) try out.appendSlice(gpa, ",onHover:f=>dp?()=>{}:_ht?_ht.on(f):()=>{},getHover:()=>_ht?_ht.get():null");
    if (has_sp) try out.appendSlice(gpa, ",setCamera:sCam,getCamera:gCam");
    if (feat.uses_path) try out.appendSlice(gpa, ",hull:sl,pushBatch:pB,pushSample:pS,setSeries:sSr,setHoverX:sH");
    if (feat.uses_rect) try out.appendSlice(gpa, ",setRects(a){packRects(a);rf();}");
    if (feat.uses_segment) try out.appendSlice(gpa, ",setSegments(a){packSegs(a);rf();}");
    if (feat.uses_circle) try out.appendSlice(gpa, ",setCircles(a){packCircs(a);rf();}");
    if (feat.uses_arc) try out.appendSlice(gpa, ",setArcs(a){packArcs(a);rf();}");
    if (feat.uses_media_quad) try out.appendSlice(gpa, ",get tileCount(){return tc;},table:tb,pushExternalFrame:pF,pushExternalFrames:pE,renderExternalFrames:ref,closeAllFrames:cA,setTileCount:sTC,setQuadGlow:sGl,setQuadDim:sDm,setPlaying:sPl");
    try out.appendSlice(gpa, ",getStats:()=>({id:sc.id,backend:bk,table:sc.table,capacity:");
    if (feat.uses_path and feat.uses_media_quad) try out.appendSlice(gpa, "pAct?.cap||tb?.cap||sc.cap")
    else if (feat.uses_path) try out.appendSlice(gpa, "pAct?.cap||sc.cap")
    else if (feat.uses_media_quad) try out.appendSlice(gpa, "tb?.cap||sc.cap")
    else try out.appendSlice(gpa, "sc.cap");
    try out.appendSlice(gpa, ",dark:!!dk,frames:fr,lastFrameMs:ms,recoveries:rec,gpuErrors:ge,errors:el,width:w,height:h");
    if (any_scene) try out.appendSlice(gpa, ",dirtyUploads:du,minY:lo,maxY:hi,bucketCount:bc,hoverBucket:hb");
    if (feat.uses_path) try out.appendSlice(gpa, ",head:pAct?.head||0,count:pAct?.count||0");
    if (feat.uses_media_quad) try out.appendSlice(gpa, ",tileCount:tc,extTexImports:xi,closedFrames:cf,layoutMs:ly,procCanvases:pcc,heldSlots:hs");
    if (has_sp) try out.appendSlice(gpa, ",camera:gCam(),storageUploads:spUp");
    if (has_cp) try out.appendSlice(gpa, ",computeUploads:cpUp,computeDispatches:cpDsp");
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa, "})};\nV()?(sy(),sF(0,0),ok&&rf(0)):pn=1;o.autoPlay!==!1&&rF&&(hM&&sPl(1));");
    } else {
        try out.appendSlice(gpa, "})};\nV()?(sy(),sF(0,0),rf(0)):pn=1;");
    }
    try out.appendSlice(gpa, "return api;}\n");
}

const JS_PRELUDE =
    \\const G=globalThis,M=Math,mx=M.max,mn=M.min,rn=M.round,cl=(v,a,b)=>mx(a,mn(b,v)),F32=Float32Array,U32=Uint32Array,AB=ArrayBuffer,wr=(r,o,a,b,c,d)=>{r[o]=a;r[o+1]=b;r[o+2]=c;r[o+3]=d;},on=(e,t,f,r)=>e?.[(r?"remove":"add")+"EventListener"]?.(t,f),rmA=(a,x)=>(x=a.indexOf(x))>=0&&a.splice(x,1),iD=v=>+(v===!0||v===1||v==="dark"),iV=(c,D,q)=>!c||D?.visibilityState!="hidden"&&c.isConnected!==!1&&!c.hidden&&(q=c.getBoundingClientRect?.(),c.offsetParent===null?q?.width>0&&q.height>0:q?.width!==0&&q?.height!==0),h2r=s=>s?.map?s:(s=/^#([\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/i.exec(s)?.[1])?((s.length<5?s.replace(/./g,"$&$&"):s)+"ff").match(/../g).slice(0,4).map((x,i)=>(x=+("0x"+x)/255,i<3?x<=.04045?x/12.92:((x+.055)/1.055)**2.4:x)):0;
    \\
;

const JS_BUF_UTIL =
    \\const eB=(d,c,b,u)=>c&&c.size>=b?c:(c?.destroy?.(),d.createBuffer({size:mx(b,64),usage:u}));
    \\
;

const JS_INST_UTILS =
    \\const lin2s=v=>v<=.0031308?v*12.92:1.055*M.pow(mx(v,0),1/2.4)-.055,rgbaCss=(a,o)=>`rgba(${cl(rn(lin2s(a[o])*255),0,255)},${cl(rn(lin2s(a[o+1])*255),0,255)},${cl(rn(lin2s(a[o+2])*255),0,255)},${cl(a[o+3],0,1)})`;
    \\const wCol=(d,o,c,k,f)=>{if(!c)return wr(d,o,f[0],f[1],f[2],f[3]);if(c instanceof F32){const j=k*4;return wr(d,o,c[j],c[j+1],c[j+2],c[j+3]);}if(c instanceof U32){const v=c[k]>>>0;return wr(d,o,((v>>>24)&255)/255,((v>>>16)&255)/255,((v>>>8)&255)/255,(v&255)/255);}const x=c[k];Array.isArray(x)?wr(d,o,x[0],x[1],x[2],x[3]):wr(d,o,f[0],f[1],f[2],f[3]);};
    \\
;

const JS_MEDIA_VARS =
    \\let hM=!!(f&32),mm=sc.marks.find(m=>m.k=="media"),tb=hM&&(o.table||createMediaTable(sc.cap)),tC=tb?.cap||0,{tileRects:rc,glow:gA,dim:dA}=tb||{},ext=!!o.external,ok=!hM||!ext,hVF=G.VideoFrame,xs=o.frameSource,glM,mB,mH,mS=256,mF=64,mD,mE,mL,tc=0,pO=0,rI=0,xi=0,cf=0,pcc=0,hs=0,ly=0,sr,A=()=>Array(tC),slt=tb&&A(),fA=tb&&A(),ow=[];
    \\tb&&(tc=cl(o.tileCount||mn(16,tC),1,tC));
    \\let gS=i=>(sr||=A())[i]||(pcc++,sr[i]=mkP(i)),clF=v=>v?.close&&(v.close(),cf++),cS=i=>{let v=slt[i];v&&(slt[i]=0,hs--,clF(v));},cA=()=>{for(let i=0;i<tC;i++)cS(i);},pF=(i,v)=>{if(!v||!tC)return;if((i|=0)<0||i>=tc)return clF(v);let p=slt[i];p&&p!==v?clF(p):!p&&hs++;slt[i]=v;},pE=a=>a?.map((v,i)=>v&&pF(i,v)),lay=()=>tb&&(ly=-now(),computeGridLayout(tc,w,h,rc),ly+=now()),fO=(i,fi,ef,uS,mc,asV)=>{let v=uS?slt[i]:ef?ef[i]:xs?.(i,fi),s;if(!uS&&!v&&!ext&&(!asV||hVF)){pP(s=gS(i),i,fi,gA[i],dA[i],mc?.gx||th.hx[3]);v=asV?s.cv&&(ow.push(v=new hVF(s.cv,{timestamp:fi*33333})),v):s.cv;}return v;};
    \\
;

const JS_PACK_RECTS =
    \\const packRects=a=>{rSrc=a;rTbl=0;if(a instanceof F32){rD=a;rN=(a.length/16)|0;return;}rN=a?a.length:0;if(rD.length<rN*16)rD=new F32(mx(rN,1)*16);const mc=rm?rm.c[dk]:null,fc0=mc?mc.f:th.pr,rd0=rm?rm.rd:sc.rad||0,bw0=rm?rm.bw:0;
    \\for(let i=0;i<rN;i++){const x=a[i],o=i*16,fc=cCol(x.fill,fc0),rr=x.r??rd0;wr(rD,o,x.x||0,x.y||0,x.w||0,x.h||0);Array.isArray(rr)?wr(rD,o+4,rr[0],rr[1],rr[2],rr[3]):wr(rD,o+4,rr,rr,rr,rr);wr(rD,o+8,fc[0],fc[1],fc[2],fc[3]);wr(rD,o+12,x.borderW??bw0,x.blur??SH[2],x.dy??SH[1],x.hover?1:0);}};
    \\
;

const JS_PACK_SEGS =
    \\const packSegs=a=>{sgSrc=a;sgTbl=0;if(a instanceof F32){sgD=a;sgN=(a.length/12)|0;return;}sgN=a?a.length:0;if(sgD.length<sgN*12)sgD=new F32(mx(sgN,1)*12);const mc=sm?sm.c[dk]:null,sc0=mc?mc.s:th.bd,sw0=sm?sm.sw:1.5;
    \\for(let i=0;i<sgN;i++){const x=a[i],o=i*12,col=cCol(x.color||x.stroke,sc0);wr(sgD,o,x.x0||0,x.y0||0,x.x1||0,x.y1||0);wr(sgD,o+4,col[0],col[1],col[2],col[3]);wr(sgD,o+8,x.width??sw0,0,0,0);}};
    \\
;

const JS_PACK_CIRCS =
    \\const packCircs=a=>{crSrc=a;crTbl=0;if(a instanceof F32){crD=a;crN=(a.length/12)|0;return;}crN=a?a.length:0;if(crD.length<crN*12)crD=new F32(mx(crN,1)*12);const mc=cm?cm.c[dk]:null,fc0=mc?mc.f:th.pr,sc0=mc?mc.s:th.bd,sw0=cm?cm.sw:0;
    \\for(let i=0;i<crN;i++){const x=a[i],o=i*12,fc=cCol(x.fill,fc0),stc=cCol(x.stroke,sc0);wr(crD,o,x.x||0,x.y||0,x.r||4,x.strokeW??sw0);wr(crD,o+4,fc[0],fc[1],fc[2],fc[3]);wr(crD,o+8,stc[0],stc[1],stc[2],stc[3]);}};
    \\
;

const JS_PACK_ARCS =
    \\const packArcs=a=>{arSrc=a;arTbl=0;if(a instanceof F32){arD=a;arN=(a.length/12)|0;return;}arN=a?a.length:0;if(arD.length<arN*12)arD=new F32(mx(arN,1)*12);const mc=am?am.c[dk]:null,fc0=mc?mc.f:th.pr;
    \\for(let i=0;i<arN;i++){const x=a[i],o=i*12,fc=cCol(x.fill,fc0);wr(arD,o,x.cx||0,x.cy||0,x.rIn||0,x.rOut||40);wr(arD,o+4,x.a0||0,x.a1||6.283,x.padAngle||0,0);wr(arD,o+8,fc[0],fc[1],fc[2],fc[3]);}};
    \\
;

const JS_GPU_MEDIA_UPLOAD =
    \\if(tb&&mB){let ts=fi/60;ow.length=0;for(let i=0;i<tc;i++){let o=i*4,a=mx(rc[o+2],1),b=mx(rc[o+3],1),t=a/b,u=i*mF,v=fO(i,fi,ef,uS,mC,1),r=aO(v),q=t>r;
    \\mH.set([rc[o],rc[o+1],a,b,w,h,rM,+!!gA[i],q?1:t/r,q?r/t:1,+!!dA[i],ts,...bM,...gL,...th.bg],u);fA[i]=iE(v)?v:0;}
    \\dv.queue.writeBuffer(mB,0,mH.buffer,0,tc*mS);}
    \\
;

const JS_GL_MEDIA_DRAW =
    \\}else if(glM&&tb){let{gl:g,pr:gp,tx:gt,u}=glM,ts=fi/60,uf=(k,...a)=>g.uniform4f(u[k],...a);
    \\g.clearColor(...th.bg);g.clear(16384);g.useProgram(gp);g.bindTexture(3553,gt);uf(3,...bM);uf(4,...gL);uf(5,...th.bg);
    \\for(let i=0;i<tc;i++){let o=i*4,a=mx(rc[o+2],1),b=mx(rc[o+3],1),t=a/b,s=fO(i,fi,ef,uS,mC,0),r;
    \\s&&(r=aO(s),g.texImage2D(3553,0,6408,6408,5121,s),uf(0,rc[o],rc[o+1],a,b),uf(1,w,h,rM,+!!gA[i]),uf(2,t>r?1:t/r,t>r?r/t:1,+!!dA[i],ts),g.drawArrays(5,0,4));uS&&cS(i);}
    \\
;

const JS_MEDIA_CONTROLS =
    \\let sI=(a,i,v)=>tC&&(a[cl(i|0,0,tC-1)]=+!!v),ref=(a,fi=fr)=>dp?0:(a&&pE(a),rf(fi,0,1)),sTC=n=>{if(!tC)return;for(let i=tc=cl(n|0,1,tC);i<tC;i++)cS(i);lay();},sGl=(i,v)=>sI(gA,i,v),sDm=(i,v)=>sI(dA,i,v),tk=()=>!dp&&pO&&(V()&&sf(fr),rI=rF(tk)),sPl=v=>{pO=dp?0:+!!v;pO&&rF?rI=rF(tk):(rI&&G.cancelAnimationFrame?.(rI),rI=0);};
    \\
;
