//! Pure Layer 1 tree-shaken WebGL2 GLSL ES 3.00 SDF fallback emitter for `hull-emit-gpu`.
//! Emits GPU-accelerated SDF fallbacks ONLY for marks used in `ir.gpu_features`:
//! - `media_quad`: rounded-box external media quad + border + animated glow ring + dim factor
//! - `rect` / `path`: rounded-box SDF rect + anti-aliased segment fallback
//! ZERO hardcoded RGB or hex colors: all colors supplied via uniforms from `.hull` theme tokens.

const std = @import("std");
const ir_mod = @import("hull_ir");

pub fn appendWebGl2Js(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: ir_mod.gpu_scene.GpuFeatures) !void {
    const need_media = feat.uses_media_quad;
    const need_geo = feat.uses_rect;
    if (!need_media and !need_geo) return;

    try out.appendSlice(gpa, JS_GL_COMMON);
    if (need_media) try out.appendSlice(gpa, JS_GL_MEDIA);
    if (need_geo) try out.appendSlice(gpa, JS_GL_GEO);
}

const JS_GL_COMMON =
    \\function gPr(cv,v,f){let g=cv?.getContext("webgl2",{antialias:!1});if(!g)return;let s=(t,c,x=g.createShader(t))=>(g.shaderSource(x,c),g.compileShader(x),g.getShaderParameter(x,35713)&&x),a=s(35633,v),b=s(35632,f),p=a&&b&&g.createProgram();return p&&(g.attachShader(p,a),g.attachShader(p,b),g.linkProgram(p),g.getProgramParameter(p,35714))?(g.enable(3042),g.blendFunc(1,771),[g,p]):0;}
    \\const G_VS=`#version 300 es
    \\uniform vec4 uR,uV;out vec2 vU,vP;void main(){vU=vec2(gl_VertexID&1,gl_VertexID>>1&1);vP=vU*uR.zw;gl_Position=vec4((uR.xy+vP)/max(uV.xy,1.)*vec2(2,-2)+vec2(-1,1),0,1);}`;
    \\
;

const JS_GL_MEDIA =
    \\const GM_F=`#version 300 es
    \\precision mediump float;uniform sampler2D uT;uniform vec4 uR,uV,uM,uBc,uGc,uBg;in vec2 vU,vP;out vec4 o;void main(){vec2 h=uR.zw*.5;float r=min(uV.z,min(h.x,h.y));vec2 q=abs(vP-h)-h+r;float d=min(max(q.x,q.y),0.)+length(max(q,0.))-r,a=max(fwidth(vP.x),.1)*.65,l=smoothstep(a,-a,d);if(l<=.001)discard;vec3 c=texture(uT,clamp((vU-.5)*uM.xy+.5,0.,1.)).rgb;if(uM.z>.5)c=mix(mix(c,vec3(dot(c,vec3(.2126,.7152,.0722))),.65),uBg.rgb,.25)*.68;float s=uV.w,b=smoothstep(-a,a,d+(s>.5?2.8:1.25))*l;o=vec4(mix(c,s>.5?uGc.rgb*(.82+.22*sin(uM.w*5.)):uBc.rgb,b)*l,l);}`;
    \\function gM(cv){let r=gPr(cv,G_VS,GM_F);if(!r)return;let[g,p]=r,tx=g.createTexture();g.bindTexture(3553,tx);[10241,10240,10242,10243].map((k,i)=>g.texParameteri(3553,k,i<2?9729:33071));return{gl:g,pr:p,tx,u:"uR uV uM uBc uGc uBg".split(" ").map(n=>g.getUniformLocation(p,n))};}
    \\
;

const JS_GL_GEO =
    \\const GG_F=`#version 300 es
    \\precision mediump float;uniform vec4 uR,uV,uC,uB;in vec2 vP;out vec4 o;void main(){vec2 h=uR.zw*.5;float r=min(uV.z,min(h.x,h.y));vec2 q=abs(vP-h)-h+r;float d=min(max(q.x,q.y),0.)+length(max(q,0.))-r,a=max(fwidth(vP.x),.1)*.65,l=smoothstep(a,-a,d);if(l<=.001)discard;float bm=uV.w>0.?smoothstep(-a,a,d+uV.w)*l*uB.a:0.;vec4 f=vec4(uC.rgb*(l*uC.a),l*uC.a),b=vec4(uB.rgb*bm,bm);o=b+f*(1.-b.a);}`;
    \\function gG(cv){const r=gPr(cv,G_VS,GG_F);if(!r)return null;const[g,p]=r;return{gl:g,pr:p,u:"uR uV uC uB".split(" ").map(n=>g.getUniformLocation(p,n))};}
    \\
;
