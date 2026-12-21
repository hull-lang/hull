//! Pure Layer 1 WebGPU 1.0 WGSL zero-copy `MediaQuad` mark shader.
//! Uses `@group(0) @binding(1) var mediaTex: texture_external;` +
//! `textureSampleBaseClampToEdge` + analytic `sdRoundedBox` corner clipping +
//! theme-driven border, animated glow ring, and dim factor.
//! ZERO hardcoded hex or RGB colors: all colors read from `MediaU` uniforms.

pub const WGSL_MEDIA_MARK =
    \\struct MediaU{r:v4,v:v2,rd:f32,sp:f32,as_:v2,mu:f32,ts:f32,border_color:vec4f,glow_color:vec4f,bg:v4};
    \\@group(0)@binding(0)var<uniform>mu:MediaU;
    \\@group(0) @binding(1) var mediaTex: texture_external;
    \\@group(0)@binding(2)var mediaSamp:sampler;
    \\struct MO{@builtin(position)p:v4,@location(0)u:v2,@location(1)l:v2,@location(2)h:v2};
    \\@vertex fn vs_media_quad(@builtin(vertex_index)v:u32)->MO{let l=mu.r.xy;let s=max(mu.r.zw,v2(1));let p=mix(l-8.,l+s+8.,v2(f32(v&1u),f32(v>>1u&1u)));let w=max(mu.v,v2(1));return MO(v4(p.x/w.x*2.-1.,1.-p.y/w.y*2.,0,1),(p-l)/s,p-l-s*.5,s*.5);}
    \\@fragment fn fs_media_quad(i:MO)->@location(0)v4{let t=textureSampleBaseClampToEdge(mediaTex,mediaSamp,clamp((i.u-.5)*mu.as_+.5,v2(0),v2(1))).rgb;let d=sdRoundedBox(i.l,i.h,v4(min(mu.rd,min(i.h.x,i.h.y))));let a=max(fwidth(d),.5);let f=smoothstep(a,-a,d);let m=mix(t,mix(mix(t,vec3f(dot(t,vec3f(.2126,.7152,.0722))),.65),mu.bg.rgb,.25)*.68,step(.5,mu.mu));let s=step(.5,mu.sp);let g=mu.glow_color;let p=.78+.22*sin(mu.ts*5.);let b=f*smoothstep(-a,a,d+mix(1.25,2.8,s));let r=mix(m,mix(mu.border_color.rgb,g.rgb*(.95+.25*p),s),b*mix(.65,1.,s));let e=s*(1.-f)*exp(-max(d,0.)*.42)*.72*p*g.a;return v4(r*f+g.rgb*e,clamp(f+e,0.,1.));}
    \\
;
