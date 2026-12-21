//! IR-driven Zero-VDOM, Zero-Hydration DOM Runtime & Dirty-Bit Patcher (`dom_patch_js.zig`).
//! Delegates `@window` & non-windowed `each` codegen to `view_compile_js.zig`,
//! tree-shakes unused subsystems (`pressed`, `disabled`, `when`, `overlays`, `router`, `net`),
//! and exposes the `window.__hull` live control plane & benchmark hooks.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const vc = @import("view_compile_js.zig");
const actions_js = @import("actions_js.zig");
const net_js = @import("net_js.zig");

pub const DomFeatures = vc.ViewFeatures;
pub const scanFeatures = vc.scanFeatures;

pub const RuntimeFlags = struct {
    is_esm: bool = false,
    has_sort: bool = false,
    has_derived: bool = false,
    has_swap: bool = false,
    has_rows: bool = false,
    has_multi_snap: bool = false,
    has_dark_theme: bool = false,
    has_behaviors: bool = false,
    has_theme_trigger: bool = false,
    has_hitch: bool = false,
    has_optimistic: bool = false,
    has_on_input: bool = false,
    has_on_change: bool = false,
    has_on_submit: bool = false,
    has_on_keydown: bool = false,
    has_on_focus: bool = false,
    has_on_blur: bool = false,
};

pub const EventFlags = struct {
    has_on_input: bool = false,
    has_on_change: bool = false,
    has_on_submit: bool = false,
    has_on_keydown: bool = false,
    has_on_focus: bool = false,
    has_on_blur: bool = false,
};

pub fn scanEventFlags(ir: *const ir_mod.IrModule) EventFlags {
    var ef: EventFlags = .{};
    for (ir.views.props.items) |pr| {
        if (std.mem.eql(u8, pr.name, "on_input")) ef.has_on_input = true else if (std.mem.eql(u8, pr.name, "on_change")) ef.has_on_change = true else if (std.mem.eql(u8, pr.name, "on_submit")) ef.has_on_submit = true else if (std.mem.eql(u8, pr.name, "on_keydown")) ef.has_on_keydown = true else if (std.mem.eql(u8, pr.name, "on_focus")) ef.has_on_focus = true else if (std.mem.eql(u8, pr.name, "on_blur")) ef.has_on_blur = true;
    }
    return ef;
}

pub fn emitDomRuntime(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    f: DomFeatures,
    flags: RuntimeFlags,
    manifest_json: []const u8,
) !void {
    const has_opt = flags.has_optimistic;
    const has_net = net_js.hasNet(ir);
    const has_routes = ir.routes.items.len > 0;
    const has_machines = ir.machines.items.len > 0;
    const need_eval = f.has_pressed or f.has_disabled or f.has_when;

    if (f.has_window) try vc.emitWindowPool(gpa, out, ir, f, has_opt);
    if (f.has_card_grid) try vc.emitCardGrid(gpa, out, ir, f);

    try out.appendSlice(gpa, "let _b=[],_r,_bat=0");
    if (f.has_pressed) try out.appendSlice(gpa, ",pressed=[]");
    if (f.has_disabled) try out.appendSlice(gpa, ",disabled=[]");
    if (f.has_when) try out.appendSlice(gpa, ",whens=[]");
    if (f.has_overlays) try out.appendSlice(gpa, ",dialogs=[],popovers=[]");
    try out.appendSlice(gpa, ";\n");

    if (need_eval) {
        try out.appendSlice(
            gpa,
            "const evalEx=e=>{const q=e.indexOf('==');return q>0?(s[e.slice(0,q)]?.[0]===+e.slice(q+2)):!!s[e]?.[0];},bitOf=e=>{const q=e.indexOf('==');return BITS[q>0?e.slice(0,q):e]||0;};\n",
        );
    }

    const has_action_params = blk: {
        for (ir.actions.items) |*a| if (a.params.items.len > 1) break :blk true;
        break :blk false;
    };

    const win_ext = f.has_window and f.win_table_idx != 0;
    try out.appendSlice(gpa, "const _g=(e,a)=>e.getAttribute(a),_a=(e,k)=>_g(e,'aria-'+k),_l=x=>(''+x).toLowerCase(),flush=f=>{const d=s.dirty0,m=f?-1:d");
    if (win_ext) try out.appendSlice(gpa, ",wm=f?-1:ws.dirty0");
    try out.appendSlice(gpa, ";");
    if (f.has_card_grid and win_ext) {
        try out.appendSlice(gpa, "if(!m&&!wm&&!dirtyCardLen&&!cardTbl.dirty0)return 0;");
    } else if (f.has_card_grid) {
        try out.appendSlice(gpa, "if(!m&&!dirtyCardLen&&!cardTbl.dirty0)return 0;");
    } else if (win_ext) {
        try out.appendSlice(gpa, "if(!m&&!wm)return 0;");
    } else {
        try out.appendSlice(gpa, "if(!m)return 0;");
    }
    if (f.has_window and f.has_selected_col) {
        if (win_ext) {
            if (f.has_card_grid) {
                try out.appendSlice(gpa, "if(!f&&!m&&!dirtyCardLen&&!cardTbl.dirty0&&(wm&WIN.selBit)&&!(wm&~WIN.selBit)){patchWindow(wm,!1);ws.dirty0=0;return 0;}");
            } else {
                try out.appendSlice(gpa, "if(!f&&!m&&(wm&WIN.selBit)&&!(wm&~WIN.selBit)){patchWindow(wm,!1);ws.dirty0=0;return 0;}");
            }
        } else {
            if (f.has_card_grid) {
                try out.appendSlice(gpa, "if(!f&&!dirtyCardLen&&!cardTbl.dirty0&&(m&WIN.selBit)&&!(m&~WIN.selBit)){patchWindow(m,!1);s.dirty0=0;return d;}");
            } else {
                try out.appendSlice(gpa, "if(!f&&(m&WIN.selBit)&&!(m&~WIN.selBit)){patchWindow(m,!1);s.dirty0=0;return d;}");
            }
        }
    }
    try out.appendSlice(gpa, "if(m)for(const b of _b)if(m&b.b){const v=''+s[b.f][0];b.v!==v&&(b.t.data=b.v=v);}");
    if (f.has_pressed) {
        try out.appendSlice(gpa, "if(m)for(const p of pressed)if(m&p.bit){const v=evalEx(p.ex);if(p.v!==v){p.v=v;p.el.setAttribute('aria-pressed',''+v);p.el.classList.toggle('b-act',v);}}");
    }
    if (f.has_disabled) {
        try out.appendSlice(gpa, "if(m)for(const d of disabled)if(m&d.bit){const v=evalEx(d.ex);if(d.v!==v){d.v=v;d.el.disabled=v;d.el.setAttribute('aria-disabled',''+v);}}");
    }
    if (f.has_when) {
        try out.appendSlice(gpa, "if(m)for(const w of whens)if(m&w.bit){const v=evalEx(w.ex);if(w.v!==v){w.v=v;w.el.hidden=!v;}}");
    }
    if (f.has_overlays) {
        try out.appendSlice(
            gpa,
            "if(m){for(const d of dialogs)if(m&d.bit){const o=!!s[d.f][0];if(o&&!d.el.open){d.el.showModal?d.el.showModal():d.el.setAttribute('open','');}else if(!o&&d.el.open){d.el.close?d.el.close():d.el.removeAttribute('open');}}" ++
                "for(const p of popovers)if(m&p.bit){const o=!!s[p.f][0];if(o){p.el.hidden=!1;try{p.el.showPopover?.();}catch{}}else{try{p.el.hidePopover?.();}catch{}p.el.hidden=!0;}}}",
        );
    }
    if (f.has_window) {
        try out.appendSlice(gpa, if (win_ext) "if(wm){patchWindow(wm,f);ws.dirty0=0;}" else "if(m)patchWindow(m,f);");
    }
    if (f.has_card_grid) try out.appendSlice(gpa, "patchCards(f);");
    try out.appendSlice(gpa, "s.dirty0=0;");
    if (flags.has_swap) try out.appendSlice(gpa, "dirtySwapA=-1;dirtySwapB=-1;");
    try out.appendSlice(gpa, "return d;},");

    try out.appendSlice(gpa, if (flags.has_rows) "mount=(tg,opts)=>{" else "mount=tg=>{");
    try out.appendSlice(gpa, "const r=tg||_id('hull-root');if(!r)return null;_r=r;_b=[];");
    if (f.has_pressed) try out.appendSlice(gpa, "pressed=[];");
    if (f.has_disabled) try out.appendSlice(gpa, "disabled=[];");
    if (f.has_when) try out.appendSlice(gpa, "whens=[];");
    if (f.has_overlays) try out.appendSlice(gpa, "dialogs=[];popovers=[];");
    try out.appendSlice(gpa, "_q(r,'[data-hull-bind]').map(e=>{const f=_g(e,'data-hull-bind');s[f]&&_b.push({t:e.firstChild||(e.textContent=' ',e.firstChild),f,b:BITS[f]||1,v:0});});");
    if (f.has_pressed) try out.appendSlice(gpa, "for(const e of _q(r,'[data-hull-pressed]')){const ex=_g(e,'data-hull-pressed');pressed.push({el:e,ex,bit:bitOf(ex)||1,v:null});}");
    if (f.has_disabled) try out.appendSlice(gpa, "for(const e of _q(r,'[data-hull-disabled]')){const ex=_g(e,'data-hull-disabled');disabled.push({el:e,ex,bit:bitOf(ex)||1,v:null});}");
    if (f.has_when) try out.appendSlice(gpa, "for(const e of _q(r,'[data-hull-when]')){const ex=_g(e,'data-hull-when');whens.push({el:e,ex,bit:bitOf(ex)||-1,v:null});}");
    if (f.has_overlays) {
        try out.appendSlice(
            gpa,
            "for(const e of _q(r,'dialog[data-hull-dialog]')){const f=_g(e,'data-hull-dialog'),c=_g(e,'data-hull-on-close');dialogs.push({el:e,f,bit:BITS[f]||1});if(c!=null)e.addEventListener('cancel',ev=>{ev.preventDefault();dispatch(+c,null);});}" ++
                "for(const e of _q(r,'[popover][data-hull-popover]')){const f=_g(e,'data-hull-popover'),c=_g(e,'data-hull-on-close');popovers.push({el:e,f,bit:BITS[f]||1});if(c!=null)e.addEventListener('toggle',ev=>{if(ev.newState==='closed'&&s[f][0])dispatch(+c,null);});}",
        );
    }
    if (f.has_window) try out.appendSlice(gpa, "initWindow(r);");
    if (f.has_card_grid) try out.appendSlice(gpa, "initCards(r);");

    if (f.has_window or flags.has_rows) {
        try out.appendSlice(gpa, if (win_ext)
            "r.onclick=e=>{const b=e.target?.closest?.('[data-hull-action]');if(b&&!b.disabled){let pl;if(b._bs!=null){const sl=b._bs,id=ws.row_id?ws.row_id[sl]:(ws.id?ws.id[sl]:sl);pl=ws.version?{slot:sl,id,version:ws.version[sl]}:{slot:sl,id};}else{const raw=_g(b,'data-hull-payload');pl=raw!=null?(raw!==''&&!isNaN(+raw)?+raw:raw):null;}dispatch(+_g(b,'data-hull-action'),pl);}};"
        else
            "r.onclick=e=>{const b=e.target?.closest?.('[data-hull-action]');if(b&&!b.disabled){let pl;if(b._bs!=null){const sl=b._bs,id=s.row_id?s.row_id[sl]:(s.id?s.id[sl]:sl);pl=s.version?{slot:sl,id,version:s.version[sl]}:{slot:sl,id};}else{const raw=_g(b,'data-hull-payload');pl=raw!=null?(raw!==''&&!isNaN(+raw)?+raw:raw):null;}dispatch(+_g(b,'data-hull-action'),pl);}};");
    } else if (has_action_params) {
        try out.appendSlice(gpa, "r.onclick=e=>{const b=e.target?.closest?.('[data-hull-action]');if(b&&!b.disabled){const pl=_g(b,'data-hull-payload');dispatch(+_g(b,'data-hull-action'),pl!=null?(pl!==''&&!isNaN(+pl)?+pl:pl):null);}};");
    } else {
        try out.appendSlice(gpa, "r.onclick=e=>{const b=e.target?.closest?.('[data-hull-action]');b&&!b.disabled&&dispatch(+_g(b,'data-hull-action'));};");
    }
    if (flags.has_on_input) {
        try out.appendSlice(gpa, "r.oninput=e=>{const el=e.target?.closest?.('[data-hull-on-input]');if(!el||el.disabled)return;const c=e.target?.value!==undefined?e.target:el,t=c.type||_g(c,'type'),v=t==='number'||t==='range'?+c.value:c.value;dispatch(+_g(el,'data-hull-on-input'),v);};");
    }
    if (flags.has_on_change) {
        try out.appendSlice(gpa, "const _ch=e=>{const el=e.target?.closest?.('[data-hull-on-change]');if(!el||el.disabled)return;const v=e.detail&&e.detail.value!==undefined?e.detail.value:el.type==='checkbox'?!!el.checked:_g(el,'aria-checked')!=null?_g(el,'aria-checked')==='true':_g(el,'aria-valuenow')!=null?+_g(el,'aria-valuenow'):(e.target?.value!==undefined?e.target.value:el.value);dispatch(+_g(el,'data-hull-on-change'),v);};r.onchange=_ch;r._bCh||(r._bCh=1,r.addEventListener('slab:change',_ch));");
    }
    if (flags.has_on_submit) {
        try out.appendSlice(gpa, "r.onsubmit=e=>{const b=e.target?.closest?.('[data-hull-on-submit]');if(b){e.preventDefault?.();dispatch(+_g(b,'data-hull-on-submit'),null);}};");
    }
    if (flags.has_on_keydown and flags.has_on_submit) {
        try out.appendSlice(gpa, "r.onkeydown=e=>{const b=e.target?.closest?.('[data-hull-on-keydown]');b&&!b.disabled&&dispatch(+_g(b,'data-hull-on-keydown'),e.key);if(e.key==='Enter'&&e.target?.tagName==='INPUT'){const f=e.target.closest?.('[data-hull-on-submit]');if(f){e.preventDefault?.();dispatch(+_g(f,'data-hull-on-submit'),null);}}};");
    } else if (flags.has_on_keydown) {
        try out.appendSlice(gpa, "r.onkeydown=e=>{const b=e.target?.closest?.('[data-hull-on-keydown]');b&&!b.disabled&&dispatch(+_g(b,'data-hull-on-keydown'),e.key);};");
    } else if (flags.has_on_submit) {
        try out.appendSlice(gpa, "r.onkeydown=e=>{if(e.key==='Enter'&&e.target?.tagName==='INPUT'){const f=e.target.closest?.('[data-hull-on-submit]');if(f){e.preventDefault?.();dispatch(+_g(f,'data-hull-on-submit'),null);}}};");
    }
    if (flags.has_on_focus) {
        try out.appendSlice(gpa, "r.onfocusin=e=>{const b=e.target?.closest?.('[data-hull-on-focus]');b&&!b.disabled&&dispatch(+_g(b,'data-hull-on-focus'),null);};");
    }
    if (flags.has_on_blur) {
        try out.appendSlice(gpa, "r.onfocusout=e=>{const b=e.target?.closest?.('[data-hull-on-blur]');b&&!b.disabled&&dispatch(+_g(b,'data-hull-on-blur'),null);};");
    }
    if (has_routes) try out.appendSlice(gpa, "initRouter(r);");
    if (has_machines) try out.appendSlice(gpa, "initMachines(r);");
    if (flags.has_behaviors) try out.appendSlice(gpa, "if(typeof initBehaviors==='function')initBehaviors(r);");
    if (flags.has_hitch) try out.appendSlice(gpa, "G.__hullHitch?.mountAll(r);");
    if (flags.has_rows) try out.appendSlice(gpa, "opts?.initialRows&&ingest(s,opts.initialRows);");
    try out.appendSlice(gpa, "flush(!0);return _api;},batch=fn=>{_bat++;try{fn();}finally{if(!--_bat)flush(!1);}},dispatch=(id,p)=>");
    if (has_opt) {
        try out.appendSlice(gpa, "OPT_META[id]?dispatchOptimistic(id,p):exec(id,p)&&(_bat||flush(!1)),");
    } else {
        try out.appendSlice(gpa, "exec(id,p)&&(_bat||flush(!1)),");
    }

    try out.appendSlice(
        gpa,
        "hmr={sig:SIG,exportSlab,restoreSlab},ui={index(){const r=_r||_id('hull-root'),f={};for(const k in BITS)",
    );
    try out.appendSlice(gpa, if (flags.has_rows) "s[k]?.length===1&&(f[k]=s[k][0]);" else "f[k]=s[k][0];");
    try out.appendSlice(gpa, "return{slab:s.name,sig:SIG,rev:s.state_rev,count:s.count,theme:");
    try out.appendSlice(gpa, if (flags.has_dark_theme) "D&&_g(D.documentElement,'data-theme')||'light'" else "'light'");
    try out.appendSlice(
        gpa,
        ",actions:ACTIONS,fields:f,nodes:r?_q(r,'[role],[data-hull-action]').map((e,i)=>{const t=_l(e.tagName),a=_g(e,'data-hull-action');return{id:i,tag:t,role:_g(e,'role')||t,label:_a(e,'label')||e.textContent.trim(),action:a?+a:null,pressed:_a(e,'pressed'),selected:_a(e,'selected'),disabled:!!e.disabled};}):[]};},query(q){const x=ui.index(),k=q?_l(q):'',r=k?x.nodes.filter(n=>_l(n.role+n.label+(ACTIONS[n.action]||'')).includes(k)):x.nodes;r.rev=x.rev;r.count=x.count;return r;},commit(a,p,er,dry){const rev=s.state_rev,id=+a===a?a:ACTIONS.indexOf(a),err=er!=null&&er!==rev?'E_REV_MISMATCH':!ACTIONS[id]?'E_UNKNOWN_ACTION':0;if(err)return{ok:!1,error:err,rev};",
    );
    try out.appendSlice(
        gpa,
        if (flags.has_multi_snap)
            "const sn=dry?_snap():0;exec(id,p);const o={ok:!0,dryRun:!!dry,rev:s.state_rev,dirty0:dry?s.dirty0:flush(!1)};sn&&_rest(sn);return o;}"
        else
            "const sn=dry?_bs.slice():0;exec(id,p);const o={ok:!0,dryRun:!!dry,rev:s.state_rev,dirty0:dry?s.dirty0:flush(!1)};sn&&_bs.set(sn);return o;}",
    );
    if (has_routes) try out.appendSlice(gpa, ",routes(){return ROUTES.map(r=>({path:r.path,view:r.view,chunk:r.chunk,preload:r.preload,budget:r.budget}));}");
    if (has_net) try out.appendSlice(gpa, ",queries(){const o={};for(const k in QUERIES)o[k]={phase:QUERIES[k].phase,fetchedAt:QUERIES[k].fetchedAt,cursor:QUERIES[k].cursor,error:QUERIES[k].error};return o;}");
    if (has_opt) try out.appendSlice(gpa, ",pendingCount,lastError:()=>lastOptErr");
    if (has_machines) try out.appendSlice(gpa, ",machines:MACHINES");
    try out.appendSlice(gpa, "},");

    if (!flags.has_rows) try out.appendSlice(gpa, "_0=()=>0,");
    try out.appendSlice(gpa, "_api={buf,s,bits:BITS,tables:TABLES,ui,hmr,router:");
    try out.appendSlice(gpa, if (has_routes) "router" else "null");
    try out.appendSlice(gpa, ",queries:");
    try out.appendSlice(gpa, if (has_net) "QUERIES,streams:STREAMS" else "null,streams:null");
    try out.appendSlice(gpa, if (flags.has_rows) ",dispatch,batch,flush,ingest,ingestSoA" else ",dispatch,batch,flush,ingest:_0,ingestSoA:_0");
    if (flags.has_sort) try out.appendSlice(gpa, ",sortIndex");
    if (flags.has_derived) try out.appendSlice(gpa, ",syncDerived");
    if (f.has_window) try out.appendSlice(gpa, ",renderWindow");
    if (f.has_card_grid) try out.appendSlice(gpa, ",markCardDirty");
    if (has_machines) try out.appendSlice(gpa, ",machines:MACHINES,machineBuf:_mBuf,machineState:_mState");
    try out.appendSlice(gpa, "};G.window&&(window.__hull=_api);\n");
    if (flags.has_hitch) {
        try out.appendSlice(
            gpa,
            "const _hitchReg=new Map(),_hitchInst=new Map();\n" ++
                "G.__hullHitch={register(n,fn){_hitchReg.set(n,fn);if(_r)G.__hullHitch.mountAll(_r);},mountAll(root){const rt=root||_r||_id('hull-root');if(!rt)return 0;let c=0;for(const el of _q(rt,'[data-hull-hitch]')){if(_hitchInst.has(el))continue;const n=_g(el,'data-hull-hitch'),fn=_hitchReg.get(n);if(typeof fn!=='function')continue;let pr={};const raw=_g(el,'data-hull-hitch-props');if(raw)try{pr=JSON.parse(raw);}catch{pr={raw};}const cl=fn(el,pr);_hitchInst.set(el,typeof cl==='function'?cl:(cl&&typeof cl.unmount==='function'?()=>cl.unmount():cl&&typeof cl.destroy==='function'?()=>cl.destroy():null));c++;}return c;},unmountAll(){for(const[,cl]of _hitchInst)if(cl)try{cl();}catch{}_hitchInst.clear();}};\n",
        );
    }

    if (flags.is_esm) {
        if (!has_routes) try out.appendSlice(gpa, "const router=null;\n");
        if (!flags.has_rows) try out.appendSlice(gpa, "const ingest=_0,ingestSoA=_0;\n");
        try out.appendSlice(gpa, "export const manifest=");
        try out.appendSlice(gpa, std.mem.trimEnd(u8, manifest_json, "\n\r "));
        try out.appendSlice(gpa, ";\nexport const routes=");
        try out.appendSlice(gpa, if (has_routes) "ROUTES" else "[]");
        try out.appendSlice(gpa, ",queries=");
        try out.appendSlice(gpa, if (has_net) "QUERIES" else "{}");
        try out.appendSlice(gpa, ",actions=ACTIONS;\nexport{mount,buf,s,TABLES as tables,ui,hmr,router,dispatch,flush,ingest,ingestSoA");
        if (flags.has_sort) try out.appendSlice(gpa, ",sortIndex");
        if (f.has_card_grid) try out.appendSlice(gpa, ",markCardDirty");
        if (has_machines) try out.appendSlice(gpa, ",MACHINES,MACHINES as machines,_mBuf as machineBuf,_mState as machineState");
        try out.appendSlice(gpa, "};\n");
    } else {
        try out.appendSlice(gpa, "D&&mount();\nexport{mount,buf,s,ui,hmr,dispatch,flush};\n");
    }
}
