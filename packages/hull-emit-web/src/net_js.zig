//! Full-Stack Network Runtime Emitter (`net_js.zig`):
//! - `wire` typed HTTP client + direct-to-SoA JSON decoder (zero intermediate row arrays,
//!   enforcing `Untrusted` bounds & finite numeric validation)
//! - `query` runtime over normalized `slab` slabs (`phase` 0..4, `@stale`, `@dedupe`,
//!   `@latest` AbortController, `@retry` backoff, `@revalidate(focus, reconnect)`, `@gc`, `@cursor`)
//! - `stream` WebSocket / SSE runtime with `@reconnect` backoff and `@batch(1r)` rAF coalescing.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");
const slab_js = @import("hull_js.zig");

const schema = ir_mod.schema;

pub fn hasNet(ir: *const ir_mod.IrModule) bool {
    return ir.wires.items.len > 0 or ir.queries.items.len > 0 or ir.streams.items.len > 0;
}

pub fn emitNet(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    if (!hasNet(ir)) return;

    // 1. Direct-to-SoA JSON decoders per table (zero intermediate row arrays)
    try out.appendSlice(gpa, "const DECODERS={\n");
    for (ir.tables.items, 0..) |*tbl, ti| {
        if (ti > 0) try out.appendSlice(gpa, ",\n");
        try emitTableDecoder(gpa, out, tbl);
    }
    try out.appendSlice(gpa, "\n};\n");

    // 2. Typed `wire` HTTP / WS / SSE client
    try out.appendSlice(
        gpa,
        "function _buildUrl(base,tpl,args){\n" ++
            "  let url=base+tpl.replace(/:([a-zA-Z0-9_]+)/g,(_,k)=>encodeURIComponent(args&&typeof args==='object'?(args[k]??args.slot??''):String(args??'')));\n" ++
            "  return url;\n" ++
            "}\n" ++
            "const WIRE={\n",
    );
    for (ir.wires.items, 0..) |*w, wi| {
        if (wi > 0) try out.appendSlice(gpa, ",\n");
        try u.appendFmt(gpa, out, "  {s}:{{\n", .{w.name});
        for (w.endpoints.items, 0..) |*ep, ei| {
            if (ei > 0) try out.appendSlice(gpa, ",\n");
            const method_str: []const u8 = switch (ep.method) {
                .get => "GET",
                .post => "POST",
                .put => "PUT",
                .delete => "DELETE",
                .ws => "WS",
                .sse => "SSE",
            };
            if (ep.method == .ws or ep.method == .sse) {
                try u.appendFmt(gpa, out, "    {s}:{{kind:\"{s}\",url:(args)=>_buildUrl(", .{ ep.name, method_str });
                try u.appendJsQuoted(gpa, out, w.base_url);
                try out.append(gpa, ',');
                try u.appendJsQuoted(gpa, out, ep.path);
                try out.appendSlice(gpa, ",args)}");
            } else if (ep.method == .get) {
                try u.appendFmt(gpa, out, "    async {s}(args,signal){{let u=_buildUrl(", .{ep.name});
                try u.appendJsQuoted(gpa, out, w.base_url);
                try out.append(gpa, ',');
                try u.appendJsQuoted(gpa, out, ep.path);
                try out.appendSlice(gpa, ",args);if(args&&typeof args==='object'){const qs=new URLSearchParams();for(const k in args)if(args[k]!=null&&!");
                try u.appendJsQuoted(gpa, out, ep.path);
                try out.appendSlice(gpa, ".includes(':'+k))qs.set(k,String(args[k]));const s=qs.toString();if(s)u+=(u.includes('?')?'&':'?')+s;}const r=await fetch(u,{method:\"GET\",signal});if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}");
            } else {
                try u.appendFmt(gpa, out, "    async {s}(args,signal){{const u=_buildUrl(", .{ep.name});
                try u.appendJsQuoted(gpa, out, w.base_url);
                try out.append(gpa, ',');
                try u.appendJsQuoted(gpa, out, ep.path);
                try u.appendFmt(gpa, out, ",args);const r=await fetch(u,{{method:\"{s}\",headers:{{'content-type':'application/json'}},body:args!=null?JSON.stringify(args):undefined,signal}});if(!r.ok){{let m='HTTP '+r.status;try{{const j=await r.json();if(j&&j.error)m=String(j.error);}}catch{{}}throw new Error(m);}}const ct=r.headers.get('content-type')||'';return ct.includes('json')?r.json():null;}}", .{method_str});
            }
        }
        try out.appendSlice(gpa, "\n  }");
    }
    try out.appendSlice(gpa, "\n};\n");

    // 3. Normalized `query` runtime (phase 0=Idle,1=Loading,2=Ready,3=Stale,4=Error)
    if (ir.queries.items.len > 0) {
        try out.appendSlice(
            gpa,
            "const Q_IDLE=0,Q_LOADING=1,Q_READY=2,Q_STALE=3,Q_ERROR=4;\n" ++
                "function _qKey(a,ps,cur){\n" ++
                "  if(!a||typeof a!=='object')return '{}';\n" ++
                "  const ks=ps&&ps.length?(cur&&Object.hasOwn(a,cur)&&!ps.includes(cur)?[...ps,cur]:ps):Object.keys(a).sort();\n" ++
                "  const o={};for(let i=0;i<ks.length;i++){const k=ks[i];if(a[k]!==undefined)o[k]=a[k];}\n" ++
                "  return JSON.stringify(o);\n" ++
                "}\n" ++
                "function createQuery(cfg){\n" ++
                "  const q={name:cfg.name,phase:Q_IDLE,fetchedAt:0,fetchCount:0,cacheHits:0,cursor:null,error:null,inflight:new Map(),freshAt:new Map(),lastKey:null,lastArgs:null,_rid:0,abort:null,cfg,\n" ++
                "    isFresh(args){\n" ++
                "      if(cfg.staleMs<=0)return false;\n" ++
                "      const k=args===undefined?q.lastKey:_qKey(args,cfg.params,cfg.cursor);\n" ++
                "      if(k==null)return false;\n" ++
                "      const ts=q.freshAt.get(k)||0;\n" ++
                "      return ts>0&&(Date.now()-ts)<cfg.staleMs;\n" ++
                "    },\n" ++
                "    async fetch(args,opts){\n" ++
                "      const force=opts&&opts.force,key=_qKey(args,cfg.params,cfg.cursor);\n" ++
                "      if(!force&&q.isFresh(args)){if(!(opts&&opts.preload))q.cacheHits++;return q;}\n" ++
                "      if(cfg.dedupe&&q.inflight.has(key))return q.inflight.get(key);\n" ++
                "      if(q.abort)q.abort.abort();\n" ++
                "      const ctl=typeof AbortController!=='undefined'?new AbortController():null;q.abort=ctl;\n" ++
                "      const rid=++q._rid;\n" ++
                "      q.phase=q.phase===Q_READY?Q_STALE:Q_LOADING;q.error=null;\n" ++
                "      const work=(async()=>{\n" ++
                "        let attempt=0;q.fetchCount++;\n" ++
                "        while(true){\n" ++
                "          try{\n" ++
                "            const fn=WIRE[cfg.wire]&&WIRE[cfg.wire][cfg.ep];\n" ++
                "            const payload=fn?await fn(args,ctl?ctl.signal:undefined):null;\n" ++
                "            if(rid!==q._rid)return q;\n" ++
                "            const tbl=TABLES[cfg.table]||s;\n" ++
                "            const dec=DECODERS[tbl.name];\n" ++
                "            if(payload!=null&&dec)dec(tbl,payload);\n" ++
                "            if(cfg.cursor&&payload&&typeof payload==='object')q.cursor=payload[cfg.cursor]??null;\n" ++
                "            const now=Date.now();q.fetchedAt=now;q.lastKey=key;q.lastArgs=args||null;for(const[k,t]of q.freshAt)if(now-t>=cfg.staleMs)q.freshAt.delete(k);q.freshAt.set(key,now);q.phase=Q_READY;flush(false);return q;\n" ++
                "          }catch(err){\n" ++
                "            if(rid!==q._rid||(ctl&&ctl.signal.aborted))return q;\n" ++
                "            if(attempt<cfg.retry){attempt++;await new Promise(r=>setTimeout(r,100*(1<<attempt)));continue;}\n" ++
                "            q.error=String(err);q.phase=Q_ERROR;return q;\n" ++
                "          }\n" ++
                "        }\n" ++
                "      })().finally(()=>q.inflight.delete(key));\n" ++
                "      if(cfg.dedupe)q.inflight.set(key,work);\n" ++
                "      return work;\n" ++
                "    },\n" ++
                "    fetchNext(args){return q.cursor!=null?q.fetch(Object.assign({},args,{[cfg.cursor]:q.cursor}),{force:true}):Promise.resolve(q);},\n" ++
                "    sweepGc(){if(cfg.gcMs>0&&q.fetchedAt>0&&(Date.now()-q.fetchedAt)>cfg.gcMs&&q.phase===Q_READY){q.phase=Q_STALE;q.freshAt.clear();}}\n" ++
                "  };\n" ++
                "  if(cfg.revalidate&&typeof window!=='undefined'){\n" ++
                "    const reval=()=>{if(q.phase===Q_READY&&!q.isFresh(q.lastArgs))q.fetch(q.lastArgs||{},null);};\n" ++
                "    window.addEventListener('focus',reval);window.addEventListener('online',reval);\n" ++
                "  }\n" ++
                "  return q;\n" ++
                "}\n" ++
                "const QUERIES={\n",
        );
        for (ir.queries.items, 0..) |*q, qi| {
            if (qi > 0) try out.appendSlice(gpa, ",\n");
            try u.appendFmt(gpa, out, "  {s}:createQuery({{name:", .{q.name});
            try u.appendJsQuoted(gpa, out, q.name);
            try out.appendSlice(gpa, ",wire:");
            try u.appendJsQuoted(gpa, out, q.wire_name);
            try out.appendSlice(gpa, ",ep:");
            try u.appendJsQuoted(gpa, out, q.endpoint_name);
            try out.appendSlice(gpa, ",table:");
            try u.appendJsQuoted(gpa, out, q.target_table);
            try out.appendSlice(gpa, ",keyBy:");
            try u.appendJsQuoted(gpa, out, q.key_by);
            try u.appendFmt(gpa, out, ",staleMs:{d},gcMs:{d},dedupe:{s},retry:{d},revalidate:{s},cursor:", .{
                q.stale_ms, q.gc_ms, if (q.dedupe) "true" else "false", q.retry_count,
                if (q.revalidate_on_focus) "true" else "false",
            });
            try u.appendJsQuoted(gpa, out, q.cursor_field);
            try out.appendSlice(gpa, ",params:[");
            for (q.params.items, 0..) |pr, pi| {
                if (pi > 0) try out.append(gpa, ',');
                try u.appendJsQuoted(gpa, out, pr.name);
            }
            try out.appendSlice(gpa, "]})");
        }
        try out.appendSlice(gpa, "\n};\n");
    } else {
        try out.appendSlice(gpa, "const QUERIES={};\n");
    }

    // 4. `stream` WebSocket / SSE runtime with `@reconnect` backoff & `@batch(1r)` rAF coalescing
    if (ir.streams.items.len > 0) {
        try out.appendSlice(
            gpa,
            "function createStream(cfg){\n" ++
                "  let sock=null,closed=false,attempt=0,rafId=0,timer=0,queue=[];\n" ++
                "  const retry=args=>{if(cfg.reconnect&&!closed)timer=setTimeout(()=>connect(args),Math.min(30000,cfg.backoff*(1<<Math.min(attempt++,6))));};\n" ++
                "  const drop=()=>{clearTimeout(timer);const o=sock;sock=null;if(o){o.onopen=o.onmessage=o.onerror=o.onclose=null;o.close();}};\n" ++
                "  const drain=()=>{\n" ++
                "    if(rafId&&typeof cancelAnimationFrame!=='undefined')cancelAnimationFrame(rafId);\n" ++
                "    rafId=0;if(queue.length===0)return;\n" ++
                "    const tbl=TABLES[cfg.table]||s,dec=DECODERS[tbl.name];\n" ++
                "    const batch=queue;queue=[];\n" ++
                "    if(dec)dec(tbl,batch);\n" ++
                "    flush(false);\n" ++
                "  };\n" ++
                "  const enqueue=msg=>{\n" ++
                "    try{queue.push(typeof msg==='string'?JSON.parse(msg):msg);}catch(_){return;}\n" ++
                "    if(cfg.batchFrames>0){\n" ++
                "      if(!rafId)rafId=typeof requestAnimationFrame!=='undefined'?requestAnimationFrame(drain):setTimeout(drain,16);\n" ++
                "    }else drain();\n" ++
                "  };\n" ++
                "  const connect=(args)=>{\n" ++
                "    drop();closed=false;const ep=WIRE[cfg.wire]&&WIRE[cfg.wire][cfg.ep];if(!ep)return;\n" ++
                "    const url=ep.url(args);\n" ++
                "    if(ep.kind==='SSE'&&typeof EventSource!=='undefined'){\n" ++
                "      sock=new EventSource(url);\n" ++
                "      sock.onmessage=e=>enqueue(e.data);\n" ++
                "      sock.onerror=()=>{if(cfg.reconnect){sock.close();retry(args);}};\n" ++
                "    }else if(typeof WebSocket!=='undefined'){\n" ++
                "      sock=new WebSocket(url);\n" ++
                "      sock.onopen=()=>{attempt=0;};\n" ++
                "      sock.onmessage=e=>enqueue(e.data);\n" ++
                "      sock.onclose=()=>retry(args);\n" ++
                "    }\n" ++
                "  };\n" ++
                "  return{name:cfg.name,connect,enqueue,drain,close(){closed=true;drop();}};\n" ++
                "}\n" ++
                "const STREAMS={\n",
        );
        for (ir.streams.items, 0..) |*st, si| {
            if (si > 0) try out.appendSlice(gpa, ",\n");
            try u.appendFmt(gpa, out, "  {s}:createStream({{name:", .{st.name});
            try u.appendJsQuoted(gpa, out, st.name);
            try out.appendSlice(gpa, ",wire:");
            try u.appendJsQuoted(gpa, out, st.wire_name);
            try out.appendSlice(gpa, ",ep:");
            try u.appendJsQuoted(gpa, out, st.endpoint_name);
            try out.appendSlice(gpa, ",table:");
            try u.appendJsQuoted(gpa, out, st.target_table);
            try u.appendFmt(gpa, out, ",batchFrames:{d},reconnect:{s},backoff:{d}}})", .{
                st.batch_frames, if (st.reconnect) "true" else "false",
                if (st.reconnect_backoff_ms > 0) st.reconnect_backoff_ms else 500,
            });
        }
        try out.appendSlice(gpa, "\n};\n");
    } else {
        try out.appendSlice(gpa, "const STREAMS={};\n");
    }
}

fn emitTableDecoder(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const schema.SlabTable) !void {
    const has_key = tbl.findColumn("id") != null or tbl.findColumn("row_id") != null;
    const has_rev = tbl.findColumn("rev") != null;
    try u.appendFmt(
        gpa,
        out,
        "  {s}(t,payload){{\n" ++
            "    const _u=payload&&typeof payload==='object'&&!Array.isArray(payload)?(payload.items||payload.task||payload.item||payload.data||payload):payload;\n" ++
            "    const rows=Array.isArray(_u)?_u:(_u&&typeof _u==='object'?[_u]:null);\n" ++
            "    if(!rows)return 0;\n" ++
            "    let n=0;\n",
        .{tbl.name},
    );
    if (has_key) {
        try out.appendSlice(
            gpa,
            "    const _kc=t.row_id||t.id;if(!t._keyMap){t._keyMap=new Map();if(_kc)for(let j=0;j<t.count;j++)t._keyMap.set(_kc[j],j);}\n" ++
                "    for(let i=0;i<rows.length;i++){\n" ++
                "      const r=rows[i];if(!r||typeof r!=='object')continue;\n" ++
                "      const _k=r.id!=null?+r.id:(r.row_id!=null?+r.row_id:null);\n" ++
                "      if(_k==null&&!Array.isArray(_u))continue;\n" ++
                "      let sl=-1;if(_k!=null&&t._keyMap.has(_k)){const _c=t._keyMap.get(_k);if(_c>=0&&_c<t.count&&(!_kc||_kc[_c]===_k))sl=_c;}\n" ++
                "      if(sl>=0){",
        );
        if (has_rev) {
            try out.appendSlice(gpa, "if(r.rev!=null&&+r.rev<t.rev[sl])continue;");
        }
        try out.appendSlice(
            gpa,
            "}else{sl=allocSlot(t);if(sl<0)break;if(_k!=null)t._keyMap.set(_k,sl);}\n",
        );
    } else {
        try out.appendSlice(
            gpa,
            "    for(let i=0;i<rows.length;i++){\n" ++
                "      const r=rows[i];if(!r||typeof r!=='object')continue;\n" ++
                "      const sl=allocSlot(t);if(sl<0)break;\n",
        );
    }
    var str_arena: []const u8 = "";
    var has_title_off = false;
    var has_title_len = false;
    for (tbl.columns.items) |c| {
        if (std.mem.eql(u8, c.name, "title_off")) has_title_off = true;
        if (std.mem.eql(u8, c.name, "title_len")) has_title_len = true;
        if (c.kind == .string_arena) {
            str_arena = c.name;
            continue;
        }
        if (c.kind == .array) {
            if (slab_js.isStringCol(&c)) {
                if (std.mem.eql(u8, c.name, "titles")) {
                    try out.appendSlice(gpa, "      {const _sv=r.titles!=null?r.titles:r.title;if(_sv!=null)t.titles[sl]=String(_sv);}\n");
                } else {
                    try u.appendFmt(gpa, out, "      if(r.{s}!=null)t.{s}[sl]=String(r.{s});\n", .{ c.name, c.name, c.name });
                }
            } else if (std.mem.eql(u8, c.name, "done_flags")) {
                try out.appendSlice(gpa, "      {const _rv=r.done_flags!=null?r.done_flags:r.done;if(_rv!=null){const _v=+_rv;if(Number.isFinite(_v))t.done_flags[sl]=_v;}}\n");
            } else if (std.mem.eql(u8, c.name, "row_id")) {
                try out.appendSlice(gpa, "      {const _rv=r.row_id!=null?r.row_id:r.id;if(_rv!=null){const _v=+_rv;if(Number.isFinite(_v))t.row_id[sl]=_v;}}\n");
            } else {
                try u.appendFmt(gpa, out, "      if(r.{s}!=null){{const _v=+r.{s};if(Number.isFinite(_v))t.{s}[sl]=_v;}}\n", .{ c.name, c.name, c.name });
            }
        }
    }
    if (str_arena.len > 0 and has_title_off and has_title_len) {
        try u.appendFmt(
            gpa,
            out,
            "      if(r.title!=null&&_enc){{const _s=String(r.title).slice(0,256),_b=_enc.encode(_s),_a=t.{s},_o=t._arenaOff;if(_o+_b.length<=_a.length){{_a.set(_b,_o);t.title_off[sl]=_o;t.title_len[sl]=_b.length;t._arenaOff=_o+_b.length;}}}}\n",
            .{str_arena},
        );
    }
    try out.appendSlice(
        gpa,
        "      n++;\n" ++
            "    }\n" ++
            "    if(n>0){t.dirty0|=DIRTY_COUNTS|DIRTY_ORDER|DIRTY_WINDOW;t.state_rev=(t.state_rev+1)>>>0;if(typeof syncDerived==='function')syncDerived(t,t.dirty0);}\n" ++
            "    return n;\n" ++
            "  }",
    );
}
