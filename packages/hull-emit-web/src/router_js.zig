//! Static Radix Router, Content-Hashed Route Chunk Emitter & Manifest Builder (`router_js.zig`).
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");

const rg = ir_mod.route_graph;

pub const ChunkFile = struct {
    name: []u8,
    content: []u8,
    budget_bytes: u32,
    over_budget: bool,

    pub fn deinit(self: *ChunkFile, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        gpa.free(self.content);
    }
};

/// Sanitizes a route `chunk:` base name to strictly ASCII `[A-Za-z0-9_-]` (1..64 bytes),
/// rejecting path traversal (`..`, `/`, `\`) and metacharacters by falling back to `"chunk"`.
pub fn sanitizeChunkBase(raw: []const u8) []const u8 {
    if (raw.len == 0 or raw.len > 64) return "chunk";
    for (raw) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return "chunk";
    }
    return raw;
}

pub fn buildRouteChunks(gpa: std.mem.Allocator, ir: *const ir_mod.IrModule) ![]ChunkFile {
    if (ir.routes.items.len == 0) return gpa.alloc(ChunkFile, 0);

    var list: std.ArrayList(ChunkFile) = .empty;
    errdefer {
        for (list.items) |*c| c.deinit(gpa);
        list.deinit(gpa);
    }

    for (ir.routes.items) |*r| {
        const raw_base: []const u8 = if (r.chunk_name.len > 0) r.chunk_name else (if (r.view_name.len > 0) r.view_name else "index");
        const chunk_base = sanitizeChunkBase(raw_base);
        const content = try emitRouteChunkModule(gpa, r, ir);
        errdefer gpa.free(content);

        const hash8 = u.blake3Hex8(content);
        const file_name = try std.fmt.allocPrint(gpa, "route-{s}.{s}.js", .{ chunk_base, hash8 });
        errdefer gpa.free(file_name);

        const over = r.chunk_budget_bytes > 0 and content.len > r.chunk_budget_bytes;
        try list.append(gpa, .{
            .name = file_name,
            .content = content,
            .budget_bytes = r.chunk_budget_bytes,
            .over_budget = over,
        });
    }
    return list.toOwnedSlice(gpa);
}

fn emitRouteChunkModule(gpa: std.mem.Allocator, r: *const rg.RouteSpec, ir: *const ir_mod.IrModule) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "// Slab lazy route chunk: ");
    try u.appendJsonEscaped(gpa, &out, r.path);
    try out.appendSlice(gpa, " -> view ");
    try u.appendJsonEscaped(gpa, &out, r.view_name);
    try out.appendSlice(gpa, "\nexport const routeMeta={path:");
    try u.appendJsQuoted(gpa, &out, r.path);
    try out.appendSlice(gpa, ",view:");
    try u.appendJsQuoted(gpa, &out, r.view_name);
    try out.appendSlice(gpa, ",layout:");
    try u.appendJsQuoted(gpa, &out, r.layout_name);
    try out.appendSlice(gpa, ",preload:");
    try u.appendJsQuoted(gpa, &out, r.preload_query);
    try out.appendSlice(
        gpa,
        "};\n" ++
            "export function mountRoute(root,ctx){\n" ++
            "  if(!root)return null;\n" ++
            "  root.dataset.slabRoute=routeMeta.path;\n" ++
            "  root.dataset.slabView=routeMeta.view;\n" ++
            "  const ls=root.querySelectorAll('[data-hull-layout]');\n" ++
            "  for(let i=0;i<ls.length;i++)ls[i].hidden=ls[i].getAttribute('data-hull-layout')!==routeMeta.layout;\n" ++
            "  const vs=root.querySelectorAll('[data-hull-route-view]');\n" ++
            "  for(let i=0;i<vs.length;i++){const vl=vs[i].closest?.('[data-hull-layout]')?.getAttribute('data-hull-layout')||'';vs[i].hidden=vs[i].dataset.slabRouteView!==routeMeta.view||(ls.length>0&&vl!==routeMeta.layout);}\n",
    );

    // Emit lightweight view summary binding for this route's view if present in IR
    for (ir.views.views.items) |*v| {
        if (std.mem.eql(u8, v.name, r.view_name)) {
            try u.appendFmt(gpa, &out, "  const _nodes={d};\n", .{v.node_count});
            break;
        }
    }
    try out.appendSlice(
        gpa,
        "  if(ctx&&ctx.flush)ctx.flush(true);\n" ++
            "  return{view:routeMeta.view,params:ctx&&ctx.params||{},search:ctx&&ctx.search||{}};\n" ++
            "}\n",
    );
    return out.toOwnedSlice(gpa);
}

pub fn emitRouterJs(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    chunks: []const ChunkFile,
) !void {
    if (ir.routes.items.len == 0) {
        return;
    }

    // Emit sorted static radix route table
    try out.appendSlice(gpa, "const ROUTES=[\n");
    for (ir.routes.items, 0..) |*r, ri| {
        if (ri > 0) try out.appendSlice(gpa, ",\n");
        const chunk_file: []const u8 = if (ri < chunks.len) chunks[ri].name else "";
        try out.appendSlice(gpa, "  {path:");
        try u.appendJsQuoted(gpa, out, r.path);
        try out.appendSlice(gpa, ",view:");
        try u.appendJsQuoted(gpa, out, r.view_name);
        try out.appendSlice(gpa, ",layout:");
        try u.appendJsQuoted(gpa, out, r.layout_name);
        try out.appendSlice(gpa, ",chunk:");
        try u.appendJsQuoted(gpa, out, chunk_file);
        try out.appendSlice(gpa, ",preload:");
        try u.appendJsQuoted(gpa, out, r.preload_query);
        try u.appendFmt(gpa, out, ",budget:{d},segs:[", .{r.chunk_budget_bytes});
        for (r.segments.items, 0..) |seg, si| {
            if (si > 0) try out.append(gpa, ',');
            try u.appendFmt(gpa, out, "[{d},", .{@intFromEnum(seg.kind)});
            try u.appendJsQuoted(gpa, out, seg.text);
            try out.append(gpa, ']');
        }
        try out.appendSlice(gpa, "],params:[");
        for (r.params.items, 0..) |pr, pi| {
            if (pi > 0) try out.append(gpa, ',');
            try out.append(gpa, '[');
            try u.appendJsQuoted(gpa, out, pr.name);
            try out.append(gpa, ',');
            try u.appendJsQuoted(gpa, out, pr.type_name);
            try u.appendFmt(gpa, out, ",{d}]", .{@intFromBool(pr.is_optional)});
        }
        try out.appendSlice(gpa, "],search:[");
        for (r.search.items, 0..) |sr, si| {
            if (si > 0) try out.append(gpa, ',');
            try out.append(gpa, '[');
            try u.appendJsQuoted(gpa, out, sr.name);
            try out.append(gpa, ',');
            try u.appendJsQuoted(gpa, out, sr.type_name);
            try u.appendFmt(gpa, out, ",{d}]", .{@intFromBool(sr.is_optional)});
        }
        try out.appendSlice(gpa, "]}");
    }
    try out.appendSlice(gpa, "\n];\nconst _RE={");
    var first_enum = true;
    for (ir.enums.items) |*en| {
        if (!isRouteEnum(ir, en.name)) continue;
        if (!first_enum) try out.append(gpa, ',');
        first_enum = false;
        try u.appendJsQuoted(gpa, out, en.name);
        try out.appendSlice(gpa, ":[");
        for (en.variants.items, 0..) |v, vi| {
            if (vi > 0) try out.append(gpa, ',');
            try u.appendJsQuoted(gpa, out, v);
        }
        try out.append(gpa, ']');
    }
    try out.appendSlice(
        gpa,
        "};\n" ++
            "const _BAD=Symbol(),_INT_LIM={u8:[0,255],u16:[0,65535],u32:[0,4294967295],i8:[-128,127],i16:[-32768,32767],i32:[-2147483648,2147483647]};\n" ++
            "function _parseTyped(raw,ty,opt,isSearch){\n" ++
            "  if(raw==null||raw===''){\n" ++
            "    if(opt)return null;\n" ++
            "    if(!isSearch)return ty==='Str'||ty==='String'||ty==='str'?'':_BAD;\n" ++
            "    if(Object.hasOwn(_INT_LIM,ty)||ty==='u64'||ty==='i64'||ty==='f32'||ty==='f64')return 0;\n" ++
            "    if(ty==='bool')return false;\n" ++
            "    return Object.hasOwn(_RE,ty)&&_RE[ty].length?_RE[ty][0]:'';\n" ++
            "  }\n" ++
            "  const s=String(raw);\n" ++
            "  if(ty==='bool')return s==='true'||s==='1'?true:(s==='false'||s==='0'?false:_BAD);\n" ++
            "  if(Object.hasOwn(_INT_LIM,ty)){\n" ++
            "    if(!/^-?\\d+$/.test(s))return _BAD;\n" ++
            "    const n=Number(s),l=_INT_LIM[ty];\n" ++
            "    return Number.isSafeInteger(n)&&n>=l[0]&&n<=l[1]?n:_BAD;\n" ++
            "  }\n" ++
            "  if(ty==='u64'||ty==='i64'){\n" ++
            "    if(!/^-?\\d+$/.test(s))return _BAD;\n" ++
            "    const n=Number(s);\n" ++
            "    return Number.isSafeInteger(n)&&(ty==='i64'||n>=0)?n:_BAD;\n" ++
            "  }\n" ++
            "  if(ty==='f32'||ty==='f64'){\n" ++
            "    if(!/^[+-]?(\\d+\\.?\\d*|\\.\\d+)([eE][+-]?\\d+)?$/.test(s))return _BAD;\n" ++
            "    const n=Number(s);return Number.isFinite(n)?n:_BAD;\n" ++
            "  }\n" ++
            "  if(Object.hasOwn(_RE,ty))return _RE[ty].includes(s)?s:_BAD;\n" ++
            "  return s;\n" ++
            "}\n" ++
            "function matchRoute(urlStr){\n" ++
            "  const qIdx=urlStr.indexOf('?'),pathStr=qIdx>=0?urlStr.slice(0,qIdx):urlStr,qs=qIdx>=0?new URLSearchParams(urlStr.slice(qIdx+1)):null;\n" ++
            "  const parts=pathStr.replace(/^\\/+|\\/+$/g,'').split('/').filter(Boolean);\n" ++
            "  for(let ri=0;ri<ROUTES.length;ri++){\n" ++
            "    const r=ROUTES[ri],segs=r.segs;const rawParams={};let ok=true;\n" ++
            "    if(parts.length===0&&segs.length===0){ok=true;}else{\n" ++
            "      let si=0;\n" ++
            "      for(let pi=0;pi<parts.length;pi++){\n" ++
            "        if(si>=segs.length){ok=false;break;}\n" ++
            "        const[k,txt]=segs[si];\n" ++
            "        if(k===2){try{rawParams[txt]=parts.slice(pi).map(decodeURIComponent).join('/');}catch{ok=false;break;}si=segs.length;break;}\n" ++
            "        if(k===1){try{rawParams[txt]=decodeURIComponent(parts[pi]);}catch{ok=false;break;}si++;}\n" ++
            "        else if(txt===parts[pi]){si++;}else{ok=false;break;}\n" ++
            "      }\n" ++
            "      if(si!==segs.length)ok=false;\n" ++
            "    }\n" ++
            "    if(!ok)continue;\n" ++
            "    const params={},search={};\n" ++
            "    for(const k in rawParams)params[k]=rawParams[k];\n" ++
            "    for(const[n,ty,opt] of r.params){const v=_parseTyped(rawParams[n],ty,!!opt,false);if(v===_BAD){ok=false;break;}params[n]=v;}\n" ++
            "    if(!ok)continue;\n" ++
            "    for(const[n,ty,opt] of r.search){const v=_parseTyped(qs?qs.get(n):null,ty,!!opt,true);if(v===_BAD){ok=false;break;}search[n]=v;}\n" ++
            "    if(!ok)continue;\n" ++
            "    return{route:r,index:ri,params,search};\n" ++
            "  }\n" ++
            "  return null;\n" ++
            "}\n" ++
            "const _useHash=()=>{if(typeof location==='undefined')return false;const p=location.pathname||'';if(location.protocol==='file:'||p.endsWith('.html'))return true;try{if(typeof window!=='undefined'&&window.self!==window.top)return true;}catch{return true;}return p.length>1&&!matchRoute(p);};\n" ++
            "const _curUrl=()=>{if(typeof location==='undefined')return '/';if(location.hash&&location.hash.startsWith('#/'))return location.hash.slice(1);const p=(location.pathname||'/')+(location.search||'');return matchRoute(p)?p:'/';};\n" ++
            "function _syncRouteDom(root,m,url,scroll){\n" ++
            "  if(!root||!m)return;\n" ++
            "  const path=m.route.path,view=m.route.view,lay=m.route.layout||'';\n" ++
            "  if(root.dataset){root.dataset.slabRoute=path;root.dataset.slabView=view;if(lay)root.dataset.slabLayout=lay;else delete root.dataset.slabLayout;}\n" ++
            "  const lays=_q(root,'[data-hull-layout]');\n" ++
            "  if(lays.length)for(let i=0;i<lays.length;i++)lays[i].hidden=lays[i].getAttribute('data-hull-layout')!==lay;\n" ++
            "  const vs=_q(root,'[data-hull-route-view]');\n" ++
            "  if(vs.length)for(let i=0;i<vs.length;i++){\n" ++
            "    const el=vs[i],vl=el.closest?.('[data-hull-layout]')?.getAttribute('data-hull-layout')||'';\n" ++
            "    el.hidden=el.getAttribute('data-hull-route-view')!==view||(lays.length>0&&vl!==lay);\n" ++
            "  }\n" ++
            "  const ss=_q(root,'[data-hull-route-section]');\n" ++
            "  if(ss.length){\n" ++
            "    const isHome=path==='/';let hit=null;\n" ++
            "    for(let i=0;i<ss.length;i++){\n" ++
            "      const sp=ss[i].getAttribute('data-hull-route-section'),ok=sp===path;\n" ++
            "      ss[i].hidden=!isHome&&!ok;ss[i].setAttribute('data-active',ok||isHome?'true':'false');\n" ++
            "      if(ok)hit=ss[i];\n" ++
            "    }\n" ++
            "    if(scroll&&hit&&!isHome)hit.scrollIntoView?.({behavior:'smooth',block:'start'});\n" ++
            "  }\n" ++
            "  const ls=_q(root,'[data-hull-route-link]');\n" ++
            "  for(let i=0;i<ls.length;i++){\n" ++
            "    const lp=ls[i].getAttribute('data-hull-route-link'),act=lp===path||lp===url,rl=ls[i].getAttribute('role');\n" ++
            "    if(act&&rl!=='option'&&rl!=='menuitem')ls[i].setAttribute('aria-current','page');else ls[i].removeAttribute?.('aria-current');\n" ++
            "    ls[i].setAttribute('data-active',act?'true':'false');\n" ++
            "  }\n" ++
            "}\n" ++
            "function initRouter(root){\n" ++
            "  if(!root||root._bRt)return;root._bRt=1;\n" ++
            "  root.addEventListener('click',e=>{\n" ++
            "    const l=e.target?.closest?.('[data-hull-route-link]');if(!l||l.disabled)return;\n" ++
            "    const to=l.getAttribute('data-hull-route-link');if(!to)return;\n" ++
            "    e.preventDefault?.();router.navigate(to,true);\n" ++
            "  });\n" ++
            "  const u0=_curUrl(),m0=matchRoute(u0)||(ROUTES[0]?{route:ROUTES[0],index:0,params:{},search:{}}:null);\n" ++
            "  if(m0){router.current=m0;_syncRouteDom(root,m0,u0,false);}\n" ++
            "}\n" ++
            "let _navId=0;\n" ++
            "const _chunkCache=new Map(),router={current:null,loadedChunks:new Set(),match:matchRoute,\n" ++
            "  async navigate(url,push=true){\n" ++
            "    const m=matchRoute(url);if(!m)return null;\n" ++
            "    const navId=++_navId;\n" ++
            "    router.current=m;\n" ++
            "    if(push){\n" ++
            "      if(_useHash()){if(typeof location!=='undefined')location.hash='#'+url;}\n" ++
            "      else if(typeof history!=='undefined'&&history.pushState){try{history.pushState(null,'',url);}catch{if(typeof location!=='undefined')location.hash='#'+url;}}\n" ++
            "    }\n" ++
            "    const root=(typeof _r!=='undefined'&&_r)||(typeof document!=='undefined'?document.getElementById('hull-root'):null);\n" ++
            "    if(root)_syncRouteDom(root,m,url,push);\n" ++
            "    const qArgs=Object.assign({},m.search,m.params);\n" ++
            "    const qObj=m.route.preload&&typeof QUERIES!=='undefined'&&QUERIES[m.route.preload]?QUERIES[m.route.preload]:null;\n" ++
            "    const pPreload=qObj&&!qObj.isFresh(qArgs)?qObj.fetch(qArgs,{preload:true}):Promise.resolve(null);\n" ++
            "    const ch=m.route.chunk,cached=ch?_chunkCache.get(ch):null;\n" ++
            "    const pChunk=cached?Promise.resolve(cached):(ch?import('./'+ch).then(x=>{if(x){_chunkCache.set(ch,x);router.loadedChunks.add(ch);}return x;}).catch(()=>null):Promise.resolve(null));\n" ++
            "    const[,mod]=await Promise.all([pPreload,pChunk]);\n" ++
            "    if(navId!==_navId)return null;\n" ++
            "    if(mod&&mod.mountRoute&&root)mod.mountRoute(root,{params:m.params,search:m.search,flush});\n" ++
            "    if(root)_syncRouteDom(root,m,url,false);\n" ++
            "    return m;\n" ++
            "  }\n" ++
            "};\n" ++
            "if(typeof window!=='undefined'&&window.addEventListener){\n" ++
            "  window.addEventListener('popstate',()=>router.navigate(_curUrl(),false));\n" ++
            "  window.addEventListener('hashchange',()=>router.navigate(_curUrl(),false));\n" ++
            "}\n",
    );
}

fn isRouteEnum(ir: *const ir_mod.IrModule, name: []const u8) bool {
    for (ir.routes.items) |*r| {
        for (r.params.items) |p| if (std.mem.eql(u8, p.type_name, name)) return true;
        for (r.search.items) |s| if (std.mem.eql(u8, s.type_name, name)) return true;
    }
    return false;
}

pub fn buildManifestJson(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    chunks: []const ChunkFile,
    slab_sig_hex: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try u.appendFmt(gpa, &out, "{{\"slab_sig\":\"{s}\",\"tables\":[", .{slab_sig_hex});
    for (ir.tables.items, 0..) |t, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"name\":");
        try u.appendJsQuoted(gpa, &out, t.name);
        try u.appendFmt(gpa, &out, ",\"capacity\":{d},\"persist\":{s}}}", .{
            t.capacity, if (t.persist) "true" else "false",
        });
    }
    try out.appendSlice(gpa, "],\"actions\":[");
    for (ir.actions.items, 0..) |a, i| {
        if (i > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, &out, a.name);
    }
    try out.appendSlice(gpa, "],\"queries\":[");
    for (ir.queries.items, 0..) |q, i| {
        if (i > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, &out, q.name);
    }
    try out.appendSlice(gpa, "],\"streams\":[");
    for (ir.streams.items, 0..) |st, i| {
        if (i > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, &out, st.name);
    }
    try out.appendSlice(gpa, "],\"routes\":[");
    for (ir.routes.items, 0..) |r, i| {
        if (i > 0) try out.append(gpa, ',');
        const ch: ?*const ChunkFile = if (i < chunks.len) &chunks[i] else null;
        try out.appendSlice(gpa, "{\"path\":");
        try u.appendJsQuoted(gpa, &out, r.path);
        try out.appendSlice(gpa, ",\"view\":");
        try u.appendJsQuoted(gpa, &out, r.view_name);
        try out.appendSlice(gpa, ",\"chunk\":");
        try u.appendJsQuoted(gpa, &out, if (ch) |c| c.name else "");
        try u.appendFmt(
            gpa,
            &out,
            ",\"bytes\":{d},\"budget_bytes\":{d},\"over_budget\":{s}}}",
            .{
                if (ch) |c| c.content.len else 0,
                if (ch) |c| c.budget_bytes else 0,
                if (ch != null and ch.?.over_budget) "true" else "false",
            },
        );
    }
    try out.appendSlice(gpa, "]}\n");
    return out.toOwnedSlice(gpa);
}
