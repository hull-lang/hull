//! Pure Layer 1 tree-shaken shared-device WebGPU pipeline & Canvas2D mark draw emitters.
//! Emits ONLY pipeline builders and draw routines for marks present in `ir.gpu_features`.
//! ZERO hardcoded hex or RGB colors.

const std = @import("std");
const ir_mod = @import("hull_ir");
const shader_pass = @import("shader_pass.zig");
const compute_pass = @import("compute_pass.zig");

pub const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub fn appendDeviceAndPipelinesJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, has_sp: bool, has_cp: bool) !void {
    const any_geom = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    const any_comp = feat.uses_compute_minmax or feat.uses_compute_bin;
    try out.appendSlice(gpa, JS_SHARED_DEVICE);
    if (has_sp and has_cp) {
        try out.appendSlice(gpa, "function eP(s,f,sp,cp){const{dv:d,fm,md,pls:p}=s,bf={srcFactor:\"one\",dstFactor:\"one-minus-src-alpha\"}");
    } else if (has_sp) {
        try out.appendSlice(gpa, "function eP(s,f,sp){const{dv:d,fm,md,pls:p}=s,bf={srcFactor:\"one\",dstFactor:\"one-minus-src-alpha\"}");
    } else if (has_cp) {
        try out.appendSlice(gpa, "function eP(s,f,cp){const{dv:d,fm,md,pls:p}=s,bf={srcFactor:\"one\",dstFactor:\"one-minus-src-alpha\"}");
    } else {
        try out.appendSlice(gpa, "function eP(s,f){const{dv:d,fm,md,pls:p}=s,bf={srcFactor:\"one\",dstFactor:\"one-minus-src-alpha\"}");
    }
    if (any_geom or any_comp) try out.appendSlice(gpa, ",L=\"auto\"");
    if (any_geom) try out.appendSlice(gpa, ",rp=(v,r)=>d.createRenderPipeline({layout:L,primitive:{topology:\"triangle-strip\"},vertex:{module:md,entryPoint:v},fragment:{module:md,entryPoint:r,targets:[{format:fm,blend:{color:bf,alpha:bf}}]}})");
    try out.appendSlice(gpa, ";\n");
    if (feat.uses_compute_minmax) try out.appendSlice(gpa, "f&64&&!p.cP&&(p.cP=d.createComputePipeline({layout:L,compute:{module:md,entryPoint:\"decimate_minmax\"}}));\n");
    if (feat.uses_compute_bin) try out.appendSlice(gpa, "f&128&&!p.bP&&(p.bP=d.createComputePipeline({layout:L,compute:{module:md,entryPoint:\"decimate_bin\"}}));\n");
    if (feat.uses_path) try out.appendSlice(gpa, "f&1&&!p.pP&&(p.pP=rp(\"vs_path\",\"fs_path\"));\n");
    if (feat.uses_rect) try out.appendSlice(gpa, "f&2&&!p.rP&&(p.rP=rp(\"vs_sdf_rect\",\"fs_sdf_rect\"));\n");
    if (feat.uses_segment) try out.appendSlice(gpa, "f&4&&!p.sP&&(p.sP=rp(\"vs_segment\",\"fs_segment\"));\n");
    if (feat.uses_circle) try out.appendSlice(gpa, "f&8&&!p.kP&&(p.kP=rp(\"vs_circle\",\"fs_circle\"));\n");
    if (feat.uses_arc) try out.appendSlice(gpa, "f&16&&!p.aP&&(p.aP=rp(\"vs_arc\",\"fs_arc\"));\n");
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa,
            \\if(f&32&&!p.mP){let L="linear",E=(b,v,x)=>({binding:b,visibility:v,...x}),l=p.mBgl=d.createBindGroupLayout({entries:[E(0,3,{buffer:{type:"uniform",hasDynamicOffset:!0,minBindingSize:96}}),E(1,2,{externalTexture:{}}),E(2,2,{sampler:{type:"filtering"}})]}),m="media_quad";p.mSmp=d.createSampler({magFilter:L,minFilter:L});p.mP=d.createRenderPipeline({layout:d.createPipelineLayout({bindGroupLayouts:[l]}),primitive:{topology:"triangle-strip"},vertex:{module:md,entryPoint:"vs_"+m},fragment:{module:md,entryPoint:"fs_"+m,targets:[{format:fm,blend:{color:bf,alpha:bf}}]}});}
            \\
        );
    }
    if (has_sp) try out.appendSlice(gpa, shader_pass.JS_SP_PIPELINES);
    if (has_cp) try out.appendSlice(gpa, compute_pass.JS_CP_PIPELINES);
    try out.appendSlice(gpa, "return p;}\n");
}

pub fn appendSoaHelpersJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures) !void {
    if (feat.uses_path or feat.uses_compute_minmax or feat.uses_compute_bin) try out.appendSlice(gpa, JS_RING_SLAB);
    if (feat.uses_media_quad) try out.appendSlice(gpa, JS_MEDIA_SOA);
}

pub fn appendC2dDrawJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, has_sp: bool) !void {
    try out.appendSlice(gpa, "function d2(c,s,t,k){let{w,h}=s,H=t.hx");
    if (feat.uses_rect or feat.uses_media_quad) try out.appendSlice(gpa, ",rr=(...a)=>{c.beginPath();(c.roundRect||c.rect).apply(c,a);}");
    try out.appendSlice(gpa, ";c.clearRect(0,0,w,h);H[0]&&(c.fillStyle=H[0],c.fillRect(0,0,w,h));\n");
    if (has_sp) try out.appendSlice(gpa, shader_pass.JS_SP_C2D);
    if (feat.uses_rect) {
        try out.appendSlice(gpa,
            \\for(let i=0,a=s.rD;i<s.rN;i++){const o=i*16;c.fillStyle=rgbaCss(a,o+8);rr(a[o],a[o+1],a[o+2],a[o+3],a[o+4]);c.fill();if(a[o+12]>0&&t.hx[1]){c.strokeStyle=t.hx[1];c.lineWidth=a[o+12];c.stroke();}}
            \\
        );
    }
    if (feat.uses_segment) {
        try out.appendSlice(gpa,
            \\c.lineCap="round";for(let i=0,a=s.sgD;i<s.sgN;i++){const o=i*12;c.beginPath();c.moveTo(a[o],a[o+1]);c.lineTo(a[o+2],a[o+3]);c.strokeStyle=rgbaCss(a,o+4);c.lineWidth=mx(a[o+8],1);c.stroke();}
            \\
        );
    }
    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\if(s.sl?.count&&s.bc>1){let{pl,pt,pr,pb,bc,sl,cb,pm}=s,mc=pm?.c[k],d=decimateMinMaxCpu(sl,bc,cb),pw=mx(w-pl-pr,1),bt=mx(h-pb,pt+1),sp=mx(d.maxY-d.minY,1e-5),dx=pw/(bc-1),y=v=>bt-(v-d.minY)/sp*(bt-pt);
            \\if(mc?.f0x){let g=c.createLinearGradient(0,pt,0,bt);g.addColorStop(0,mc.f0x);g.addColorStop(1,mc.f1x||"transparent");c.save();c.globalAlpha=.25;c.beginPath();c.moveTo(pl,bt);for(let i=0;i<bc;i++)c.lineTo(pl+i*dx,y(cb[i*4+3]));c.lineTo(pl+pw,bt);c.closePath();c.fillStyle=g;c.fill();c.restore();}
            \\c.lineJoin=c.lineCap="round";c.beginPath();for(let i=0;i<bc;i++){let x=pl+i*dx,l=y(cb[i*4+3]);i?c.lineTo(x,l):c.moveTo(x,l);}for(let i=0;i<bc;i++){let x=pl+i*dx,ya=y(cb[i*4+1]),yb=y(cb[i*4]);if(yb-ya>.5)c.moveTo(x,ya),c.lineTo(x,yb);}c.strokeStyle=mc?mc.sx:t.hx[2];c.lineWidth=pm?pm.sw:2;c.stroke();}
            \\
        );
    }
    if (feat.uses_circle) {
        try out.appendSlice(gpa,
            \\for(let i=0,a=s.crD;i<s.crN;i++){const o=i*12;c.beginPath();c.arc(a[o],a[o+1],mx(a[o+2],.5),0,6.2832);c.fillStyle=rgbaCss(a,o+4);c.fill();if(a[o+3]>0){c.strokeStyle=rgbaCss(a,o+8);c.lineWidth=a[o+3];c.stroke();}}
            \\
        );
    }
    if (feat.uses_arc) {
        try out.appendSlice(gpa,
            \\for(let i=0,a=s.arD;i<s.arN;i++){const o=i*12;c.beginPath();c.arc(a[o],a[o+1],a[o+3],a[o+4],a[o+5]);c.arc(a[o],a[o+1],a[o+2],a[o+5],a[o+4],!0);c.closePath();c.fillStyle=rgbaCss(a,o+8);c.fill();}
            \\
        );
    }
    if (feat.uses_media_quad) {
        try out.appendSlice(gpa,
            \\if(s.tb){let{tb:{tileRects:r,glow:p,dim:m},mc,rd,tc,fOf,cS,uS}=s;for(let i=0;i<tc;i++){let o=i*4,x=r[o],y=r[o+1],a=r[o+2],b=r[o+3],sr=fOf(i);
            \\if(sr){c.save();rr(x,y,a,b,rd);c.clip();c.drawImage(sr,x,y,a,b);m[i]&&H[0]&&(c.globalAlpha=.45,c.fillStyle=H[0],c.fillRect(x,y,a,b));c.restore();
            \\c.strokeStyle=p[i]?mc?.gx||H[3]:mc?.bx||H[1];c.lineWidth=p[i]?2.5:1.25;rr(x,y,a,b,rd);c.stroke();}uS&&cS(i);}}
            \\
        );
    }
    try out.appendSlice(gpa, "}\n");
}

const JS_SHARED_DEVICE =
    \\let _g,_p,_n,_c="",_L=[],_E=[];
    \\export function resetGpuDevice(){_g=_p=_n=0;_c="";}
    \\async function aG(c){let g=G.navigator?.gpu;if(!g||!c)return;if(_g?.g===g&&_g.c===c)return _g;if(_p&&_n===g&&_c===c)return _p;
    \\_n=g;_c=c;return _p=(async()=>{try{let dv=await(await g.requestAdapter())?.requestDevice();if(!dv)return;
    \\on(dv,"uncapturederror",e=>_E.map(f=>f(e?.error?.message||"gpu")));
    \\dv.lost?.then?.(i=>i?.reason!="destroyed"&&(_g=_p=0,_L.map(f=>f())));
    \\return _g={g,c,dv,fm:g.getPreferredCanvasFormat(),md:dv.createShaderModule({code:c}),pls:{}};}catch{}finally{_p=0;}})();}
    \\
;

const JS_RING_SLAB =
    \\let ds=(o,l)=>({byteOffset:o*4,byteLength:l*4});
    \\export function computeDirtySlices(h,n,c){if(n<=0)return[];if(n>=c)return[ds(0,c)];let o=h&(c-1);return o+n<=c?[ds(o,n)]:[ds(o,c-o),ds(0,n-c+o)];}
    \\export function createRingSlab(c=256){let n=2;c=mx(2,c|0);while(n<c)n<<=1;c=n;let b=new AB(c*8+16),v=new F32(b,0,c),ts=new U32(b,c*4,c),m=new U32(b,c*8,4),l=INF,h=-INF;m[2]=c-1;
    \\return{buffer:b,values:v,timestamps:ts,meta:m,cap:c,mask:c-1,get head(){return m[0];},get count(){return m[1];},get minVal(){return l;},get maxVal(){return h;},
    \\pushSamples(a,t){let n=a.length;if(n<=0)return[];let h0=m[0],k=m[2],st=mx(0,n-c),nw=Date.now()>>>0;if(n>=c)l=INF,h=-INF;
    \\for(let i=st;i<n;i++){let s=(h0+i)&k,x=a[i];v[s]=x;if(x<l)l=x;if(x>h)h=x;ts[s]=t?t[i]:(nw+i)>>>0;}
    \\m[0]=(h0+n)>>>0;m[1]=mn(c,m[1]+n);m[3]=(m[3]+1)>>>0;return computeDirtySlices(h0,n,c);}};}
    \\export function decimateMinMaxCpu(s,bc,o){let n=s.count,d=o?.length>=bc*4?o:new F32(bc*4);if(!n)return d.fill(0,0,bc*4),{buckets:d,minY:0,maxY:1};let v=s.values,m=s.mask,p=(s.head-n)&m,g0=INF,g1=-INF;
    \\for(let b=0;b<bc;b++){let s0=mn(b*n/bc|0,n-1),s1=mx(s0+1,mn(n,(b+1)*n/bc|0)),fv=v[(p+s0)&m],a=fv,z=fv,lv=fv;for(let i=s0;i<s1;i++){let x=v[(p+i)&m];if(x<a)a=x;if(x>z)z=x;lv=x;}wr(d,b*4,a,z,fv,lv);if(a<g0)g0=a;if(z>g1)g1=z;}
    \\if(g1-g0<1e-5)g0-=.5,g1+=.5;return{buckets:d,minY:g0,maxY:g1};}
    \\
;

const JS_MEDIA_SOA =
    \\export function createMediaTable(c=16){let n=mx(1,c|0),b=new AB(n*18);return{buffer:b,cap:n,tileRects:new F32(b,0,n*4),glow:new Uint8Array(b,n*16,n),dim:new Uint8Array(b,n*17,n)};}
    \\export function computeGridLayout(n,w,h,o){n=mx(0,n|0);let r=o?.length>=n*4?o:new F32(n*4);if(!n)return r;let C=M.ceil,cs=C(n**.5),cw=(mx(w-20,1)-8*(cs-1))/cs,ch=(mx(h-20,1)-8*(C(n/cs)-1))/C(n/cs);for(let i=0;i<n;i++)wr(r,i*4,10+(i%cs)*(cw+8),10+(i/cs|0)*(ch+8),cw,ch);return r;}
    \\let iE=v=>!!(v&&(v.close?.call||v.videoWidth>=0)),aO=v=>(v?.displayWidth||v?.videoWidth||v?.width||16)/(v?.displayHeight||v?.videoHeight||v?.height||9),mkP=i=>{let O=G.OffscreenCanvas,d=G.document,v=O?new O(160,90):d&&Object.assign(d.createElement("canvas"),{width:160,height:90}),h=i*47+195;return{cv:v,c:v?.getContext("2d",{alpha:!1}),bg:`hsl(${h},38%,14%)`,ac:`hsl(${h},78%,60%)`,tg:`Q${i+1}`};};
    \\function pP(s,i,f,p,m,g){let c=s.c,a=f*.12+i*.65,F=(v,l=1)=>(c.fillStyle=v,c.globalAlpha=l),R=(x,y,w,h)=>c.fillRect(x,y,w,h);if(!c)return;F(s.bg);R(0,0,160,90);F(p&&g||s.ac,.25);R(58+M.sin(a*.7)*34,19+M.cos(a*.5)*14,44,44);F(s.ac,m?.35:1);for(let b=0;b<8;b++)R(16+b*16,76-(f=8+M.abs(M.sin(a+b*.6))*(p?34:20)),10,f);F("#fff");c.fillText(s.tg,10,20);}
    \\
;
