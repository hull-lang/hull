//! Pure Layer 1 generic GPU canvas pointer hit-test & keyboard index-scrub emitter.
//! Emits ONLY geometry hit-testing for marks present in `ir.gpu_features` (`Path`, `Rect`,
//! `Segment`, `Circle`, `Arc`) and skips pure `ShaderPass`/`ComputePass`/`MediaQuad` canvases.
//! ZERO injected DOM/CSS, ZERO `getComputedStyle`, ZERO hardcoded palettes, and ZERO domain
//! chart formatters — dispatches generic `hull:hover` events and `api.onHover(fn)` callbacks.

const std = @import("std");
const ir_mod = @import("hull_ir");

pub const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub fn appendTooltipHelpersJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures) !void {
    const any_scene = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    if (!any_scene) return;
    try out.appendSlice(gpa, JS_HIT_CORE);
    if (feat.uses_path) try out.appendSlice(gpa, JS_HIT_PATH);
    if (feat.uses_arc) try out.appendSlice(gpa, JS_HIT_ARC);
    if (feat.uses_circle) try out.appendSlice(gpa, JS_HIT_CIRC);
    if (feat.uses_rect) try out.appendSlice(gpa, JS_HIT_RECT);
    if (feat.uses_segment) try out.appendSlice(gpa, JS_HIT_SEG);
}

pub fn appendCanvasTooltipJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures) !void {
    const any_scene = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    if (!any_scene) return;

    try out.appendSlice(gpa, "let _ht=(f&31)&&cv?_htInit(cv,()=>[w,h],(px,py,k)=>");
    var count: usize = 0;
    if (feat.uses_path) {
        try out.appendSlice(gpa, "(hP&&pAct?.count&&_htPath(pAct,w,h,pl,pt,pr,pb,lo,hi,px,k))");
        count += 1;
    }
    if (feat.uses_arc) {
        if (count > 0) try out.appendSlice(gpa, "||");
        try out.appendSlice(gpa, "(hA&&arN&&_htArc(arD,arN,px,py,k))");
        count += 1;
    }
    if (feat.uses_circle) {
        if (count > 0) try out.appendSlice(gpa, "||");
        try out.appendSlice(gpa, "(hC&&crN&&_htCirc(crD,crN,px,py,k))");
        count += 1;
    }
    if (feat.uses_rect) {
        if (count > 0) try out.appendSlice(gpa, "||");
        try out.appendSlice(gpa, "(hR&&rN&&_htRect(rD,rN,px,py,k))");
        count += 1;
    }
    if (feat.uses_segment) {
        if (count > 0) try out.appendSlice(gpa, "||");
        try out.appendSlice(gpa, "(hS&&sgN&&_htSeg(sgD,sgN,px,py,k))");
    }
    if (feat.uses_path) {
        try out.appendSlice(gpa, ",x=>hP&&M.abs(hx-x)>.5&&sH(x),o.onHover):null;\n");
    } else {
        try out.appendSlice(gpa, ",null,o.onHover):null;\n");
    }
}

const JS_HIT_CORE =
    \\const _htInit=(cv,gs,pr,onX,cb0)=>{
    \\let c_=0,ki=-1,cur=null,ls=new Set();cb0&&ls.add(cb0);
    \\const emit=r=>{cur=r;onX?.(r?r.x:-1);for(const f of ls)f(r);if(c_?.dispatchEvent&&typeof CustomEvent!=="undefined")c_.dispatchEvent(new CustomEvent("hull:hover",{detail:r}));};
    \\const clr=()=>{if(cur||ki>=0){ki=-1;emit(null);}};
    \\const mv=e=>{if(!c_)return;const[w,h]=gs(),r=c_.getBoundingClientRect?.()||{left:0,top:0,width:c_.clientWidth||w,height:c_.clientHeight||h};
    \\const sc=(v,o,a,b,c)=>(v-o)*c/mx(a||b||c,1);ki=-1;emit(pr(sc(e.clientX,r.left,r.width,c_.clientWidth,w),sc(e.clientY,r.top,r.height,c_.clientHeight,h),-1));};
    \\const kd=e=>{const k=e.key,s=e.shiftKey?10:1,n={ArrowRight:ki<0?0:ki+s,ArrowLeft:ki<0?1e9:mx(0,ki-s),Home:0,End:1e9}[k],r=n!=null&&pr(-1,-1,n);
    \\if(k=="Escape"?!!(cur||ki>=0):r){e.preventDefault?.();if(r){ki=r.index;emit(r);}else clr();}};
    \\const ub=()=>{if(!c_)return;["move","down"].map(t=>on(c_,"pointer"+t,mv,1));["leave","cancel"].map(t=>on(c_,"pointer"+t,clr,1));on(c_,"keydown",kd,1);on(c_,"blur",clr,1);c_=0;};
    \\const bd=c=>{ub();if(!c)return;c_=c;["move","down"].map(t=>on(c,"pointer"+t,mv));["leave","cancel"].map(t=>on(c,"pointer"+t,clr));on(c,"keydown",kd);on(c,"blur",clr);};
    \\const dp=()=>{ub();ls.clear();cur=null;ki=-1;};
    \\bd(cv);return{bd,dp,clr,get:()=>cur,on:f=>{ls.add(f);return()=>ls.delete(f);}};};
    \\
;

const JS_HIT_PATH =
    \\const _htPath=(p,w,h,l,t,r,b,lo,hi,X,k)=>{const n=p.count|0;if(!n)return null;
    \\const m=p.mask,N=n-1,W=mx(w-l-r,1),B=mx(h-b,t+1),i=k>=0?cl(k,0,N):rn(cl((X-l)/W,0,1)*N),o=(p.head-n)&m,j=(o+i)&m,v=p.values[j];
    \\const a=p.minVal<INF?p.minVal:lo,z=mx(p.maxVal>-INF?p.maxVal:hi,a+1e-5);
    \\return{kind:"path",index:i,count:n,x:N?l+i/N*W:l+W*.5,y:B-(v-a)/(z-a)*(B-t),value:v};};
    \\
;

const JS_HIT_RECT =
    \\const _htRect=(rD,rN,px,py,k)=>{if(!rN)return null;let i=-1;
    \\if(k>=0)i=cl(k,0,rN-1);else{for(let j=rN-1;j>=0;j--){const q=j*16;if(px>=rD[q]&&px<=rD[q]+rD[q+2]&&py>=rD[q+1]&&py<=rD[q+1]+rD[q+3]){i=j;break;}}
    \\if(i<0){let bd=1e9;for(let j=rN-1;j>=0;j--){const q=j*16,dx=px<rD[q]?rD[q]-px:px>rD[q]+rD[q+2]?px-rD[q]-rD[q+2]:0,dy=py<rD[q+1]?rD[q+1]-py:py>rD[q+1]+rD[q+3]?py-rD[q+1]-rD[q+3]:0,d=dx*dx+dy*dy*.25;if(dx<=mx(rD[q+2],28)&&d<bd){bd=d;i=j;}}}}
    \\if(i<0)return null;const q=i*16;return{kind:"rect",index:i,count:rN,x:rD[q]+rD[q+2]*.5,y:rD[q+1],w:rD[q+2],h:rD[q+3]};};
    \\
;

const JS_HIT_SEG =
    \\const _htSeg=(sgD,sgN,px,py,k)=>{if(!sgN)return null;let i=-1;
    \\if(k>=0)i=cl(k,0,sgN-1);else{let bd=1e9;for(let j=0;j<sgN;j++){const q=j*12,x0=sgD[q],y0=sgD[q+1],x1=sgD[q+2],y1=sgD[q+3],dx=x1-x0,dy=y1-y0,l2=dx*dx+dy*dy,u=l2>1e-6?cl(((px-x0)*dx+(py-y0)*dy)/l2,0,1):0,d=M.hypot(px-x0-u*dx,py-y0-u*dy);if(d<bd){bd=d;i=j;}}}
    \\if(i<0)return null;const q=i*12,x0=sgD[q],y0=sgD[q+1],x1=sgD[q+2],y1=sgD[q+3];return{kind:"segment",index:i,count:sgN,x:(x0+x1)*.5,y:mn(y0,y1),x0,y0,x1,y1};};
    \\
;

const JS_HIT_CIRC =
    \\const _htCirc=(crD,crN,px,py,k)=>{if(!crN)return null;let i=-1;
    \\if(k>=0)i=cl(k,0,crN-1);else{let bd=1e9;for(let j=0;j<crN;j++){const q=j*12,d=M.hypot(px-crD[q],py-crD[q+1]);if(d<bd){bd=d;i=j;}}}
    \\if(i<0)return null;const q=i*12;return{kind:"circle",index:i,count:crN,x:crD[q],y:crD[q+1],r:crD[q+2]};};
    \\
;

const JS_HIT_ARC =
    \\const _htArc=(arD,arN,px,py,k)=>{if(!arN)return null;const tau=6.283185307;let i=-1;
    \\if(k>=0)i=cl(k,0,arN-1);else{let bd=1e9;for(let j=0;j<arN;j++){const q=j*12,cx=arD[q],cy=arD[q+1],ri=arD[q+2],ro=arD[q+3],a0=arD[q+4],a1=arD[q+5],dist=M.hypot(px-cx,py-cy),ang=M.atan2(py-cy,px-cx),sw=M.abs(a1-a0);
    \\let da=(ang-mn(a0,a1))%tau;if(da<0)da+=tau;if(dist>=mx(0,ri-10)&&dist<=ro+14&&da<=sw+1e-3){i=j;break;}
    \\const md=(a0+a1)*.5,d2=M.hypot(px-cx-M.cos(md)*(ri+ro)*.5,py-cy-M.sin(md)*(ri+ro)*.5);if(d2<bd){bd=d2;i=j;}}}
    \\if(i<0)return null;const q=i*12,cx=arD[q],cy=arD[q+1],ri=arD[q+2],ro=arD[q+3],a0=arD[q+4],a1=arD[q+5],md=(a0+a1)*.5,rm=(ri+ro)*.5;
    \\return{kind:"arc",index:i,count:arN,x:cx+M.cos(md)*rm,y:cy+M.sin(md)*rm,rIn:ri,rOut:ro,a0,a1};};
    \\
;
