//! Pure Layer 1 GPU host lifecycle & Solid 2 / React mount adapter emitter.
//! Emits `initGpuRuntime` (with strict idempotent `dispose()`), `mountHullGpu(canvas, opts)`,
//! and synchronous `createHullHost(canvas, opts)` for zero-leak framework mounting.
//! Imports ONLY `std` and `hull_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");

const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub fn appendHostAndManagerJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: GpuFeatures, has_sp: bool) !void {
    const any_scene = feat.uses_path or feat.uses_rect or feat.uses_segment or feat.uses_circle or feat.uses_arc;
    try out.appendSlice(gpa,
        \\let _O=(k,f)=>(k=G[k+"Observer"])?.call?new k(f):null;
        \\export async function initGpuRuntime(o={},ss=SCENES){let{document:d,window:W,requestAnimationFrame:r}=G,de=d?.documentElement,cs=[],dp=0,tR=0,tD=-1,wI=0,H=o._h,E=f=>cs.map(f),av=()=>!dp&&cs.some(c=>c._v()),fT=()=>(tR=0,!dp&&tD>=0&&E(c=>c._at())),aT=v=>{let k=iD(v);if(dp||tR&&tD===k)return;tD=k;E(c=>c._sd(k));r&&av()?tR||=r(fT):fT();};
        \\try{for(let s of ss)cs.push(await initGpuCanvas(s,{...o,...o.canvases?.[s.id]}))}catch(e){E(c=>c.dispose());throw e}
        \\let wt=r&&(H?!!o.watchTables:cs.some(c=>c._ht)&&(o.watchTables??!!d)),wk=()=>!dp&&wt&&!wI&&av()&&(wI=r(wT)),sT=()=>dp?0:(wk(),cs.reduce((a,c)=>a+ +c.syncFromTable(),0)),wT=()=>{wI=0;dp||sT();},io=H?null:_O("Intersection",sT),ro=_O("Resize",es=>dp||(es.map(({target:t,contentRect:q})=>cs.find(x=>x._cv===t)?._rz(q?.width,q?.height)),wk())),mo=!H&&de?_O("Mutation",()=>aT(de.dataset.theme)):null,_th=e=>(e=e?.detail,aT(e?.theme??e?.dark??e)),B=z=>{d&&on(d,"visibilitychange",sT,z);W&&(on(W,"hull:theme",_th,z),"hull:commit popstate hashchange".split(" ").map(t=>on(W,t,sT,z)));};
        \\wk();E(c=>(c=c._cv)&&(io?.observe(c),ro?.observe(c)));H||(B(),mo?.observe(de,{attributes:!0,attributeFilter:["data-theme"]}));
        \\let m={canvases:cs,byId:i=>cs.find(c=>i===+i?c.id===i:i&&(c=c._cv)&&(c.id===i||c.dataset?.chartId===i||["hull","chart"].some(k=>c.getAttribute?.(`data-${k}-id`)===i)))||null,setTheme:v=>dp||(de&&(de.dataset.theme=iD(v)?"dark":"light"),aT(v)),applyTheme:aT,syncTables:sT,getStats:()=>E(c=>c.getStats()),dispose(){if(dp)return;dp=1;G.cancelAnimationFrame?.(tR);G.cancelAnimationFrame?.(wI);tR=wI=0;[io,ro,mo].map(x=>x?.disconnect());H||(B(1),W?.__hullGpu===m&&(W.__hullGpu=0));E(c=>c.dispose());cs.length=0}
    );
    if (has_sp) try out.appendSlice(gpa, ",setCamera:(x,y,z,r,id)=>!dp&&E(c=>(id==null||c.id===id)&&c.setCamera?.(x,y,z,r))");
    try out.appendSlice(gpa, "};if(!H&&W){W.__hullGpu=m;");
    if (feat.uses_path) try out.appendSlice(gpa, "let fp=cs.find(c=>c.scene.feats&1);fp&&(W.__hullChart=fp);");
    if (feat.uses_media_quad) try out.appendSlice(gpa, "let fm=cs.find(c=>c.scene.feats&32);fm&&(W.__hullMedia=fm);");
    try out.appendSlice(gpa,
        \\}return m;}
        \\export async function mountHullGpu(c,o={}){let s=SCENES.find(x=>x.id===o.sceneId)||SCENES[0],m=await initGpuRuntime({...o,canvases:{[s.id]:{canvas:c}},_h:1},[s]),a=m.canvases[0];return Object.assign(Object.create(a),{canvas:c,api:a,resize:a._rz,render:a.renderFrame,syncTables:a.syncFromTable,
    );
    if (!any_scene) try out.appendSlice(gpa, "onHover:()=>()=>{},");
    try out.appendSlice(gpa,
        \\dispose:m.dispose});}
        \\export const createHullHost=(c,o={})=>{let d=0,h=null,ready=mountHullGpu(c,o).then(x=>d?(x.dispose(),null):h=x);return{ready,get handle(){return h;},get disposed(){return!!d;},dispose(){d||(d=1,h?.dispose(),h=null);}};};
        \\
    );
    if (feat.uses_path and feat.uses_media_quad) {
        try out.appendSlice(gpa, "let mS=async(b,o)=>(await initGpuRuntime(o,[SCENES.find(s=>s.feats&b)||SCENES[0]])).canvases[0];\nexport const initGpuChart=o=>mS(1,o),initGpuMedia=o=>mS(32,o);\n");
    } else if (feat.uses_path) {
        try out.appendSlice(gpa, "export const initGpuChart=async o=>(await initGpuRuntime(o,[SCENES.find(s=>s.feats&1)||SCENES[0]])).canvases[0];\n");
    } else if (feat.uses_media_quad) {
        if (!any_scene and !has_sp) {
            try out.appendSlice(gpa, "export const initGpuMedia=async o=>(await initGpuRuntime(o,[SCENES[0]])).canvases[0];\n");
        } else {
            try out.appendSlice(gpa, "export const initGpuMedia=async o=>(await initGpuRuntime(o,[SCENES.find(s=>s.feats&32)||SCENES[0]])).canvases[0];\n");
        }
    }
    try out.appendSlice(gpa, "G.document?.querySelector?.(\"canvas[data-hull-gpu]\")&&initGpuRuntime();\n");
}
