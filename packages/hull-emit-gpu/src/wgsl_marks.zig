//! Pure Layer 1 composable WebGPU 1.0 WGSL kernels for Slab's 5 geometry/data marks
//! plus GPU compute reducers (`decimate_minmax`, `decimate_bin`).
//! ZERO hardcoded hex or RGB colors: every color is read from uniform or instance buffers
//! populated from `.hull` `theme` tokens.

pub const WGSL_ALIASES =
    \\alias v2=vec2<f32>;alias v4=vec4<f32>;
    \\
;

pub const WGSL_SCENE_UNIFORM =
    \\struct SceneU{n:u32,hd:u32,mk:u32,bc:u32,lo:f32,hi:f32,w:f32,h:f32,hx:f32,pl:f32,pt:f32,pr:f32,pb:f32,sw:f32,rd:f32,sb:f32,sc:v4,f0:v4,f1:v4,ac:v4,bd:v4,sh:v4};
    \\@group(0)@binding(0)var<uniform>u:SceneU;
    \\
;

pub const WGSL_BUCKET_STRUCT =
    \\struct Bucket{a:f32,b:f32,c:f32,d:f32};
    \\
;

pub const WGSL_COMPUTE_BINDINGS =
    \\@group(0)@binding(1)var<storage,read>smp:array<f32>;
    \\@group(0)@binding(2)var<storage,read_write>bo:array<Bucket>;
    \\
;

pub const WGSL_DECIMATE_MINMAX =
    \\@compute @workgroup_size(64)fn decimate_minmax(@builtin(global_invocation_id)g:vec3<u32>){
    \\let b=g.x;if(b>=u.bc){return;}let n=u.n;if(n==0u){bo[b]=Bucket(0.,0.,0.,0.);return;}
    \\let m=u.mk;let o=(u.hd-n)&m;let k=f32(n)/f32(max(u.bc,1u));
    \\let s0=min(u32(f32(b)*k),n-1u);let s1=max(s0+1u,min(n,u32(f32(b+1u)*k)));
    \\let fv=smp[(o+s0)&m];var mn=fv;var mx=fv;var lv=fv;
    \\for(var i=s0;i<s1;i+=1u){let v=smp[(o+i)&m];mn=min(mn,v);mx=max(mx,v);lv=v;}
    \\bo[b]=Bucket(mn,mx,fv,lv);}
    \\
;

pub const WGSL_DECIMATE_BIN =
    \\@compute @workgroup_size(64)fn decimate_bin(@builtin(global_invocation_id)g:vec3<u32>){
    \\let b=g.x;if(b>=u.bc){return;}let n=u.n;if(n==0u){bo[b]=Bucket(0.,0.,0.,0.);return;}
    \\let m=u.mk;let o=(u.hd-n)&m;let k=f32(n)/f32(max(u.bc,1u));
    \\let s0=min(u32(f32(b)*k),n-1u);let s1=max(s0+1u,min(n,u32(f32(b+1u)*k)));
    \\var sm=0.;var mn=smp[(o+s0)&m];var mx=mn;
    \\for(var i=s0;i<s1;i+=1u){let v=smp[(o+i)&m];sm+=v;mn=min(mn,v);mx=max(mx,v);}
    \\let avg=sm/f32(max(s1-s0,1u));bo[b]=Bucket(mn,mx,avg,avg);}
    \\
;

pub const WGSL_COMMON_HELPERS =
    \\fn uv(i:u32)->v2{return v2(f32(i&1u),f32((i>>1u)&1u));}
    \\fn ndc(p:v2)->v4{return v4(p.x/max(u.w,1.)*2.-1.,1.-p.y/max(u.h,1.)*2.,0.,1.);}
    \\fn ov(a:v4,b:v4)->v4{return a+b*(1.-a.a);}
    \\
;

pub const WGSL_SEG_DIST =
    \\fn segDist(p:v2,a:v2,b:v2)->f32{let q=p-a;let d=b-a;return length(q-d*clamp(dot(q,d)/max(dot(d,d),1e-6),0.,1.));}
    \\
;

pub const WGSL_SD_ROUNDED_BOX =
    \\fn sdRoundedBox(p:v2,b:v2,r:v4)->f32{let s=select(v2(r.x,r.w),v2(r.y,r.z),p.x>0.);let d=select(s.x,s.y,p.y>0.);let q=abs(p)-b+v2(d);return min(max(q.x,q.y),0.)+length(max(q,v2(0.)))-d;}
    \\
;

pub const WGSL_SHADOW_HELPERS =
    \\fn erfApprox(x:v2)->v2{let a=abs(x);let t=1.+(.278393+(.230389+.078108*a*a)*a)*a;let q=t*t;return sign(x)*(1.-1./(q*q));}
    \\fn shadowRoundedBox(p:v2,h:v2,bl:f32,r:f32)->f32{if(bl<=.01){return 0.;}let k=1./(max(bl*.5,.5)*1.414214);let e=v2(min(r*.5,min(h.x,h.y)));let g=.5*(erfApprox((p+h-e)*k)-erfApprox((p-h+e)*k));return clamp(g.x*g.y,0.,1.);}
    \\
;

pub const WGSL_PATH =
    \\@group(0)@binding(3)var<storage,read>bi:array<Bucket>;
    \\fn vy(v:f32,b:f32)->f32{return mix(b,u.pt,clamp((v-u.lo)/max(u.hi-u.lo,1e-5),0.,1.));}
    \\struct PO{@builtin(position)p:v4,@location(0)x:v2,@location(1)g:v2};
    \\@vertex fn vs_path(@builtin(vertex_index)v:u32,@builtin(instance_index)k:u32)->PO{
    \\let bc=max(u.bc,2u);let pw=max(u.w-u.pl-u.pr,1.)/f32(bc-1u);let by=max(u.h-u.pb,u.pt+1.);
    \\let i0=min(k,bc-2u);let x0=u.pl+f32(i0)*pw;let x1=x0+pw;let pd=max(u.sw*.5,1.)+2.;
    \\let px=v2(mix(select(x0,x0-pd,i0==0u),select(x1,x1+pd,i0==bc-2u),uv(v).x),mix(u.pt-pd,by+pd,uv(v).y));
    \\return PO(ndc(px),px,v2(pw,by));}
    \\@fragment fn fs_path(i:PO)->@location(0)v4{
    \\let bc=max(u.bc,2u);let pw=i.g.x;let by=i.g.y;let px=max(fwidth(i.x.x),.1);let hw=max(u.sw*.5,.5);
    \\let fx=(i.x.x-u.pl)/pw;let ic=u32(clamp(floor(fx),0.,f32(bc-2u)));
    \\let r=min(u32(ceil((hw+px*1.25)/max(pw,.25))),4u);let j0=select(0u,ic-r,ic>r);let j1=min(ic+r+1u,bc-1u);
    \\var d=1e9;for(var j=j0;j<=j1;j+=1u){let bj=bi[j];let xj=u.pl+f32(j)*pw;
    \\d=min(d,segDist(i.x,v2(xj,vy(bj.b,by)),v2(xj,vy(bj.a,by))));
    \\if(j<bc-1u){d=min(d,segDist(i.x,v2(xj,vy(bj.d,by)),v2(xj+pw,vy(bi[j+1u].c,by))));}}
    \\let v_dist=d/px;let v_hw=hw/px;let la=smoothstep(v_hw+.65,v_hw-.65,v_dist)*u.sc.a;
    \\let yc=mix(vy(bi[ic].d,by),vy(bi[min(ic+1u,bc-1u)].c,by),clamp(fx-f32(ic),0.,1.));
    \\let gt=clamp((i.x.y-u.pt)/max(by-u.pt,1.),0.,1.);let fc=mix(u.f0,u.f1,gt);
    \\let gs=select(1.,mix(.28,.02,gt),u.f0.a>.99&&u.f1.a>.99);
    \\let af=select(0.,smoothstep(yc-px*.65,yc+px*.65,i.x.y)*fc.a*gs,i.x.x>=u.pl&&i.x.x<=u.pl+f32(bc-1u)*pw&&i.x.y<=by);
    \\let hb=select(0.,exp(-pow((i.x.x-u.hx)*.08,2.)),u.hx>=0.);
    \\return ov(v4(mix(u.sc.rgb,u.ac.rgb,hb*.75)*la,la),v4(fc.rgb*af,af));}
    \\
;

pub const WGSL_RECT =
    \\struct SdfRect{ps:v4,rd:v4,fc:v4,bi:v4};
    \\@group(0)@binding(4)var<storage,read>rc:array<SdfRect>;
    \\struct RO{@builtin(position)p:v4,@location(0)l:v2,@location(1)h:v2,@location(2)r:v4,@location(3)f:v4,@location(4)b:v4};
    \\@vertex fn vs_sdf_rect(@builtin(vertex_index)v:u32,@builtin(instance_index)k:u32)->RO{
    \\let r=rc[k];let p=r.ps.xy;let s=r.ps.zw;let pd=r.bi.y*2.+4.;
    \\let px=mix(p-v2(pd),p+s+v2(pd,pd+max(r.bi.z,0.)),uv(v));let hs=s*.5;return RO(ndc(px),px-(p+hs),hs,r.rd,r.fc,r.bi);}
    \\@fragment fn fs_sdf_rect(i:RO)->@location(0)v4{
    \\let d=sdRoundedBox(i.l,i.h,i.r);let aa=max(fwidth(i.l.x),.1)*.65;let fa=smoothstep(aa,-aa,d);
    \\let bm=select(0.,fa*smoothstep(-aa,aa,d+i.b.x),i.b.x>0.);
    \\let sa=shadowRoundedBox(i.l-v2(0.,i.b.z),i.h,i.b.y,i.r.x)*u.sh.a*(1.-fa);let hv=select(0.,1.,i.b.w>.5);
    \\let bcol=mix(u.bd.rgb,u.sc.rgb,hv*.7);let fcol=mix(i.f.rgb,u.ac.rgb,hv*.25);
    \\return ov(v4(bcol*(bm*u.bd.a),bm*u.bd.a),ov(v4(fcol*(fa*i.f.a),fa*i.f.a),v4(u.sh.rgb*sa,sa)));}
    \\
;

pub const WGSL_SEGMENT =
    \\struct SegInst{ab:v4,sc:v4,pr:v4};
    \\@group(0)@binding(5)var<storage, read>sg:array<SegInst>;
    \\struct SO{@builtin(position)p:v4,@location(0)x:v2,@location(1)a:v2,@location(2)b:v2,@location(3)c:v4,@location(4)w:f32};
    \\@vertex fn vs_segment(@builtin(vertex_index)v:u32,@builtin(instance_index)k:u32)->SO{
    \\let s=sg[k];let a=s.ab.xy;let b=s.ab.zw;let pd=max(s.pr.x*.5,1.)+2.;
    \\let lo=min(a,b)-v2(pd);let hi=max(a,b)+v2(pd);let px=mix(lo,hi,uv(v));
    \\return SO(ndc(px),px,a,b,s.sc,max(s.pr.x,1.));}
    \\@fragment fn fs_segment(i:SO)->@location(0)v4{
    \\let d=segDist(i.x,i.a,i.b);let px=max(fwidth(i.x.x),.1);
    \\let v_dist=d/px;let v_hw=i.w*.5/px;let al=smoothstep(v_hw+.65,v_hw-.65,v_dist)*i.c.a;return v4(i.c.rgb*al,al);}
    \\
;

pub const WGSL_CIRCLE =
    \\struct CircInst{g:v4,fc:v4,sc:v4};
    \\@group(0)@binding(6)var<storage, read>cr:array<CircInst>;
    \\struct CO{@builtin(position)p:v4,@location(0)l:v2,@location(1)g:v4,@location(2)fc:v4,@location(3)sc:v4};
    \\@vertex fn vs_circle(@builtin(vertex_index)v:u32,@builtin(instance_index)k:u32)->CO{
    \\let c=cr[k];let ext=c.g.z+c.g.w+2.;let px=c.g.xy+mix(v2(-ext),v2(ext),uv(v));
    \\return CO(ndc(px),px-c.g.xy,c.g,c.fc,c.sc);}
    \\@fragment fn fs_circle(i:CO)->@location(0)v4{
    \\let d=length(i.l)-i.g.z;let aa=max(fwidth(i.l.x),.1)*.65;let fa=smoothstep(aa,-aa,d)*i.fc.a;
    \\let sw=i.g.w;let sa=select(0.,smoothstep(aa,-aa,abs(d)-sw*.5)*i.sc.a,sw>0.);
    \\return ov(v4(i.sc.rgb*sa,sa),v4(i.fc.rgb*fa,fa));}
    \\
;

pub const WGSL_ARC =
    \\struct ArcInst{g:v4,an:v4,fc:v4};
    \\@group(0)@binding(7)var<storage, read>ar:array<ArcInst>;
    \\struct AO{@builtin(position)p:v4,@location(0)l:v2,@location(1)g:v4,@location(2)an:v4,@location(3)fc:v4};
    \\@vertex fn vs_arc(@builtin(vertex_index)v:u32,@builtin(instance_index)k:u32)->AO{
    \\let a=ar[k];let ext=a.g.w+2.;let px=a.g.xy+mix(v2(-ext),v2(ext),uv(v));
    \\return AO(ndc(px),px-a.g.xy,a.g,a.an,a.fc);}
    \\@fragment fn fs_arc(i:AO)->@location(0)v4{
    \\let r=length(i.l);let dr=max(r-i.g.w,i.g.z-r);let sp=i.an.y-i.an.x;let mid=(i.an.x+i.an.y)*.5;
    \\let hs=max(sp*.5-i.an.z,0.);let a=atan2(i.l.y,i.l.x)-mid;
    \\let aw=a-6.2831853*floor((a+3.14159265)/6.2831853);let da=(abs(aw)-hs)*max(r,1.);
    \\let d=select(max(dr,da),dr,sp>=6.283);let aa=max(fwidth(i.l.x),.1)*.65;
    \\let al=smoothstep(aa,-aa,d)*i.fc.a;return v4(i.fc.rgb*al,al);}
    \\
;
