//! Tree-Shaken Atomic Headless Behavior Runtime Emitter (`behaviors_js.zig`).
//! Scans `.hull` view trees for `behavior:` props and declarative `data-hull-*` triggers,
//! emitting ONLY the used zero-dep WCAG APG behavior primitives (0 bytes when unused).
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;

pub const BehaviorMask = struct {
    roving_focus: bool = false,
    focus_trap: bool = false,
    dismiss_layer: bool = false,
    popup_anchor: bool = false,
    selection: bool = false,
    typeahead: bool = false,
    disclosure: bool = false,
    slider: bool = false,
    resize_split: bool = false,
    command: bool = false,
    triggers: bool = false,

    pub fn any(self: BehaviorMask) bool {
        return self.roving_focus or self.focus_trap or self.dismiss_layer or
            self.popup_anchor or self.selection or self.typeahead or
            self.disclosure or self.slider or
            self.resize_split or self.command or self.triggers;
    }

    fn needsLayerStack(self: BehaviorMask) bool {
        return self.focus_trap or self.dismiss_layer or self.popup_anchor or self.command or self.triggers;
    }
};

fn markBehaviorToken(tok: []const u8, m: *BehaviorMask) void {
    if (std.mem.eql(u8, tok, "roving_focus")) m.roving_focus = true;
    if (std.mem.eql(u8, tok, "focus_trap")) m.focus_trap = true;
    if (std.mem.eql(u8, tok, "dismiss_layer")) m.dismiss_layer = true;
    if (std.mem.eql(u8, tok, "popup_anchor")) m.popup_anchor = true;
    if (std.mem.eql(u8, tok, "selection")) m.selection = true;
    if (std.mem.eql(u8, tok, "typeahead")) m.typeahead = true;
    if (std.mem.eql(u8, tok, "disclosure")) m.disclosure = true;
    if (std.mem.eql(u8, tok, "slider")) m.slider = true;
    if (std.mem.eql(u8, tok, "resize_split")) m.resize_split = true;
    if (std.mem.eql(u8, tok, "command")) m.command = true;
    if (std.mem.eql(u8, tok, "triggers") or std.mem.eql(u8, tok, "theme_toggle")) m.triggers = true;
}

fn propMatches(name: []const u8, a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, name, a) or std.mem.eql(u8, name, b);
}

pub fn scanBehaviors(source: []const u8, unit: *const syntax.ParsedUnit, _: *const ir_mod.IrModule) BehaviorMask {
    var m: BehaviorMask = .{};
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const kinds = unit.parse.decls.items(.kind);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    const end_toks = unit.parse.decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        var i: usize = body_starts[di] + 1;
        const limit: usize = end_toks[di] -| 1;
        while (i < limit) : (i += 1) {
            if (tags[i] != .ident) continue;
            var name_end = i;
            var c = u.skipComments(tags, i + 1, limit);
            while (c + 1 < limit and tags[c] == .minus and tags[c + 1] == .ident) {
                name_end = c + 1;
                c = u.skipComments(tags, name_end + 1, limit);
            }
            if (c >= limit or tags[c] != .colon) continue;
            const pname = if (name_end == i)
                lexer.sliceOf(source, tokens, i)
            else
                source[starts[i]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];

            const vs = u.skipComments(tags, c + 1, limit);
            const ve = u.scanPropEnd(tags, vs, limit);

            if (std.mem.eql(u8, pname, "behavior")) {
                var v = vs;
                while (v < ve) : (v += 1) {
                    if (tags[v] == .string) {
                        var it = std.mem.tokenizeAny(u8, u.unquote(lexer.sliceOf(source, tokens, v)), " \t,");
                        while (it.next()) |w| markBehaviorToken(w, &m);
                    } else if (tags[v] == .ident) {
                        markBehaviorToken(lexer.sliceOf(source, tokens, v), &m);
                    }
                }
            } else if (propMatches(pname, "data_hull_tab_group", "data-hull-tab-group")) {
                m.roving_focus = true;
            } else if (propMatches(pname, "data_hull_accordion", "data-hull-accordion")) {
                m.disclosure = true;
            } else if (propMatches(pname, "data_hull_anchor", "data-hull-anchor")) {
                m.popup_anchor = true;
            } else if (propMatches(pname, "data_hull_command", "data-hull-command")) {
                m.command = true;
            } else if (propMatches(pname, "data_hull_open_target", "data-hull-open-target") or
                propMatches(pname, "data_hull_close_target", "data-hull-close-target") or
                propMatches(pname, "data_hull_theme_toggle", "data-hull-theme-toggle"))
            {
                m.triggers = true;
            } else if (std.mem.eql(u8, pname, "role") and vs < ve) {
                const rv = if (tags[vs] == .string) u.unquote(lexer.sliceOf(source, tokens, vs)) else lexer.sliceOf(source, tokens, vs);
                if (std.mem.eql(u8, rv, "TabList") or std.mem.eql(u8, rv, "tablist")) m.roving_focus = true;
            }
            i = ve;
        }
    }
    return m;
}

/// Emits strictly tree-shaken atomic headless behaviors (`initBehaviors(root)`).
/// Returns the detected `BehaviorMask` (emits 0 bytes when `!mask.any()`).
pub fn emitBehaviors(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
) !BehaviorMask {
    const m = scanBehaviors(source, unit, ir);
    if (!m.any()) return m;

    try out.appendSlice(
        gpa,
        "function initBehaviors(root){if(!root||root._bBeh)return;root._bBeh=1;\n" ++
            "const _ga=(e,a)=>e?.getAttribute?.(a)??null,_sa=(e,a,v)=>e?.setAttribute?.(a,''+v)," ++
            "_hb=(e,n)=>(' '+(_ga(e,'data-hull-behavior')||'')+' ').includes(' '+n+' ')," ++
            "_sp=(e,k,v)=>{e?.style?.setProperty?e.style.setProperty(k,v):(e&&e.style&&(e.style[k]=v));}," ++
            "_byId=id=>id?(_q(root,'#'+id)[0]||_id(id)):null;\n",
    );

    if (m.needsLayerStack()) try emitLayerCore(gpa, out, m);
    if (m.roving_focus) try emitRovingFocus(gpa, out);
    if (m.focus_trap) try emitFocusTrap(gpa, out);
    if (m.dismiss_layer) try emitDismissLayer(gpa, out);
    if (m.popup_anchor) try emitPopupAnchor(gpa, out);
    if (m.selection) try emitSelection(gpa, out);
    if (m.typeahead) try emitTypeahead(gpa, out);
    if (m.disclosure) try emitDisclosure(gpa, out);
    if (m.slider) try emitSlider(gpa, out);
    if (m.resize_split) try emitResizeSplit(gpa, out);
    if (m.command) try emitCommand(gpa, out);
    if (m.triggers) try emitTriggers(gpa, out);

    try out.appendSlice(gpa, "}\n");
    return m;
}

fn emitLayerCore(gpa: std.mem.Allocator, out: *std.ArrayList(u8), m: BehaviorMask) !void {
    try out.appendSlice(
        gpa,
        "const _stk=[],_foc=el=>_q(el,'button,a,input,select,textarea,[tabindex]').filter(x=>!x.disabled&&!x.hidden&&_ga(x,'aria-disabled')!=='true'&&_ga(x,'tabindex')!=='-1'&&(x.tagName!=='A'||_ga(x,'href')!=null));\n" ++
            "const _openL=(el,tr)=>{if(!el)return;el._prevFocus=tr||D.activeElement;el._trigger=tr||null;el.hidden=!1;el.removeAttribute?.('hidden');_sa(el,'data-state','open');" ++
            "if(el.tagName==='DIALOG'&&!el.open){try{el.showModal?el.showModal():(el.open=!0);}catch{el.open=!0;}}" ++
            "else if(_ga(el,'popover')!=null){try{el.showPopover?.();}catch{}}" ++
            "const ix=_stk.indexOf(el);if(ix>=0)_stk.splice(ix,1);_stk.push(el);",
    );
    if (m.focus_trap) {
        try out.appendSlice(
            gpa,
            "if(_hb(el,'focus_trap')||_ga(el,'role')==='dialog'||_ga(el,'role')==='alertdialog'||el.tagName==='DIALOG'){const fs=_foc(el),af=fs.find(x=>_ga(x,'autofocus')!=null)||fs[0];(af||el).focus?.();}",
        );
    }
    try out.appendSlice(
        gpa,
        "};\nconst _closeL=el=>{if(!el)return;const ix=_stk.indexOf(el);if(ix>=0)_stk.splice(ix,1);_sa(el,'data-state','closed');" ++
            "const oc=_ga(el,'data-hull-on-close');if(oc!=null&&typeof dispatch==='function')dispatch(+oc,null);" ++
            "const fin=()=>{if(_ga(el,'data-state')==='closed'){if(el.tagName==='DIALOG'&&el.open){try{el.close?el.close():(el.open=!1);}catch{el.open=!1;}}else if(_ga(el,'popover')!=null){try{el.hidePopover?.();}catch{}}el.hidden=!0;}};" ++
            "const td=G.getComputedStyle&&_ga(el,'data-hull-motion')?parseFloat(G.getComputedStyle(el).transitionDuration)||0:0;" ++
            "if(td>0){let dn=0;const f=()=>{if(!dn){dn=1;fin();}};el.addEventListener('transitionend',f,{once:!0});setTimeout(f,Math.ceil(td*1000)+50);}else fin();" ++
            "el._prevFocus?.focus?.();};\n" ++
            "for(const el of _q(root,'[data-hull-behavior]'))if((_hb(el,'dismiss_layer')||_hb(el,'focus_trap'))&&(_ga(el,'data-state')==='open'||el.open))_stk.push(el);\n",
    );
}

fn emitRovingFocus(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "const _rovC=new Set([..._q(root,'[data-hull-behavior]').filter(e=>_hb(e,'roving_focus')),..._q(root,'[role=\"tablist\"]'),..._q(root,'[data-hull-tab-group]').map(g=>_q(g,'[role=\"tablist\"]')[0]||g)]);\n" ++
            "for(const c of _rovC){if(c._bRov)continue;c._bRov=1;const isTl=_ga(c,'role')==='tablist'||_ga(c,'data-hull-tab-group')!=null;" ++
            "const grp=c.closest?.('[data-hull-tab-group]')||c.parentNode||root;" ++
            "const getIts=()=>(isTl?_q(c,'[role=\"tab\"]'):_q(c,'[role=\"tab\"],[role=\"menuitem\"],[role=\"option\"],[role=\"radio\"],button,a,[tabindex]')).filter(x=>!x.disabled&&_ga(x,'aria-disabled')!=='true');" ++
            "const sync=(idx,foc)=>{const its=getIts();if(!its.length)return;const ni=((idx%its.length)+its.length)%its.length;" ++
            "its.forEach((it,j)=>{_sa(it,'tabindex',j===ni?'0':'-1');if(isTl){_sa(it,'aria-selected',j===ni);_sa(it,'data-state',j===ni?'active':'inactive');}});" ++
            "if(isTl){const pls=_q(grp,'[data-hull-tab-panel]');its.forEach((it,j)=>{const p=_byId(_ga(it,'aria-controls'))||pls[j];if(p){p.hidden=j!==ni;_sa(p,'data-state',j===ni?'open':'closed');}});}" ++
            "if(foc)its[ni].focus?.();};" ++
            "const its0=getIts();let i0=its0.findIndex(x=>_ga(x,'aria-selected')==='true'||_ga(x,'tabindex')==='0');if(i0<0)i0=0;sync(i0,!1);" ++
            "c.addEventListener('keydown',ev=>{const its=getIts();if(!its.length)return;const cur=Math.max(0,its.indexOf(D.activeElement));" ++
            "const v=_ga(c,'aria-orientation')==='vertical',rl=_ga(c,'role'),both=_ga(c,'aria-orientation')==='both'||rl==='menu'||rl==='radiogroup';" ++
            "let nx=-1;if(ev.key==='Home')nx=0;else if(ev.key==='End')nx=its.length-1;" ++
            "else if((!v&&ev.key==='ArrowRight')||((v||both)&&ev.key==='ArrowDown'))nx=cur+1;" ++
            "else if((!v&&ev.key==='ArrowLeft')||((v||both)&&ev.key==='ArrowUp'))nx=cur-1;" ++
            "if(nx>=0){ev.preventDefault();sync(nx,!0);}});" ++
            "c.addEventListener('click',ev=>{const its=getIts(),t=its.find(x=>x===ev.target||x.contains?.(ev.target));if(t)sync(its.indexOf(t),!0);});}\n",
    );
}

fn emitFocusTrap(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "D.addEventListener('keydown',ev=>{if(ev.key!=='Tab')return;let tr=_stk[_stk.length-1];" ++
            "if(!tr)tr=_q(root,'[data-hull-behavior]').find(e=>_hb(e,'focus_trap')&&!e.hidden&&_ga(e,'data-state')!=='closed');" ++
            "if(!tr||(!_hb(tr,'focus_trap')&&_ga(tr,'role')!=='dialog'&&_ga(tr,'role')!=='alertdialog'&&tr.tagName!=='DIALOG'))return;" ++
            "const fs=_foc(tr);if(!fs.length){ev.preventDefault();tr.focus?.();return;}" ++
            "const a=D.activeElement,inT=tr===a||tr.contains?.(a);" ++
            "if(ev.shiftKey&&(a===fs[0]||!inT)){ev.preventDefault();fs[fs.length-1].focus?.();}" ++
            "else if(!ev.shiftKey&&(a===fs[fs.length-1]||!inT)){ev.preventDefault();fs[0].focus?.();}});\n",
    );
}

fn emitDismissLayer(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "D.addEventListener('keydown',ev=>{if(ev.key==='Escape'&&_stk.length){ev.preventDefault();_closeL(_stk[_stk.length-1]);}});\n" ++
            "D.addEventListener('pointerdown',ev=>{if(!_stk.length)return;const top=_stk[_stk.length-1];" ++
            "if(_ga(top,'data-hull-modal')==='alert'||_ga(top,'role')==='alertdialog')return;" ++
            "const br=ev.target===top&&top.tagName==='DIALOG'?top.getBoundingClientRect?.():null;" ++
            "const outD=!!(br&&(ev.clientX<br.left||ev.clientX>br.right||ev.clientY<br.top||ev.clientY>br.bottom));" ++
            "if(outD||(ev.target!==top&&!top.contains?.(ev.target)&&ev.target!==top._trigger&&!top._trigger?.contains?.(ev.target)))_closeL(top);});\n",
    );
}

fn emitPopupAnchor(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "const _posPop=(pop,tr)=>{if(!pop||!tr)return;const r=tr.getBoundingClientRect?.()||{left:0,top:0,right:0,bottom:0,width:0,height:0};" ++
            "const pr=pop.getBoundingClientRect?.()||{width:160,height:40},vw=G.innerWidth||1024,vh=G.innerHeight||768,g=6;" ++
            "let sd=_ga(pop,'data-side')||'bottom',x=r.left,y=r.bottom+g;" ++
            "if(sd==='bottom'&&y+pr.height>vh&&r.top-pr.height-g>=0)sd='top';else if(sd==='top'&&r.top-pr.height-g<0&&r.bottom+pr.height+g<=vh)sd='bottom';" ++
            "if(sd==='right'&&r.right+pr.width+g>vw&&r.left-pr.width-g>=0)sd='left';else if(sd==='left'&&r.left-pr.width-g<0&&r.right+pr.width+g<=vw)sd='right';" ++
            "if(sd==='top')y=r.top-pr.height-g;else if(sd==='bottom')y=r.bottom+g;else if(sd==='right'){x=r.right+g;y=r.top;}else if(sd==='left'){x=r.left-pr.width-g;y=r.top;}" ++
            "x=Math.max(8,Math.min(x,vw-pr.width-8));y=Math.max(8,Math.min(y,vh-pr.height-8));" ++
            "if(pop.style){if(_ga(pop,'popover')!=null){pop.style.margin='0';pop.style.inset='0 auto auto 0';}pop.style.transform='translate3d('+Math.round(x)+'px,'+Math.round(y)+'px,0)';}};\n" ++
            "for(const p of new Set([..._q(root,'[data-hull-anchor]'),..._q(root,'[data-hull-behavior]').filter(e=>_hb(e,'popup_anchor'))])){" ++
            "const tr=_byId(_ga(p,'data-hull-anchor'))||_q(root,'[aria-controls]').find(x=>_ga(x,'aria-controls')===p.id);if(!tr)continue;" ++
            "if(_ga(p,'role')==='tooltip'||_ga(p,'data-hull-trigger')==='hover'){" ++
            "const sh=()=>{p.hidden=!1;_sa(p,'data-state','open');if(_ga(p,'popover')!=null){try{p.showPopover?.();}catch{}}_posPop(p,tr);}," ++
            "hd=()=>{_sa(p,'data-state','closed');if(_ga(p,'popover')!=null){try{p.hidePopover?.();}catch{}}p.hidden=!0;};" ++
            "tr.addEventListener('pointerenter',sh);tr.addEventListener('focus',sh);tr.addEventListener('pointerleave',hd);tr.addEventListener('blur',hd);" ++
            "}else if(_ga(p,'data-hull-trigger')==='contextmenu'){" ++
            "tr.addEventListener('contextmenu',ev=>{ev.preventDefault();_openL(p,tr);_posPop(p,tr);});" ++
            "tr.addEventListener('click',()=>{const op=_ga(p,'data-state')==='open'&&!p.hidden;if(op)_closeL(p);else{_openL(p,tr);_posPop(p,tr);}});" ++
            "}else{tr.addEventListener('click',()=>{const op=_ga(p,'data-state')==='open'&&!p.hidden;" ++
            "if(op){_closeL(p);_sa(tr,'aria-expanded','false');}else{_openL(p,tr);_posPop(p,tr);_sa(tr,'aria-expanded','true');}});}}\n",
    );
}

fn emitSelection(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "const _selCh=(e,v)=>e.dispatchEvent?.(new CustomEvent('slab:change',{bubbles:!0,detail:{value:v}}));\n" ++
            "const _selAct=el=>{if(!el||el.disabled||_ga(el,'aria-disabled')==='true')return;const rl=_ga(el,'role');" ++
            "if(rl==='checkbox'||rl==='switch'){const n=_ga(el,'aria-checked')!=='true';_sa(el,'aria-checked',n);_sa(el,'data-state',n?'checked':'unchecked');_selCh(el,n);}" ++
            "else if(rl==='radio'){const g=el.closest?.('[role=\"radiogroup\"]')||el.parentNode||root;" ++
            "for(const r of _q(g,'[role=\"radio\"]')){const on=r===el;_sa(r,'aria-checked',on);_sa(r,'data-state',on?'checked':'unchecked');_sa(r,'tabindex',on?'0':'-1');}_selCh(el,_ga(el,'data-value')??!0);}" ++
            "else if(rl==='option'){const b=el.closest?.('[role=\"listbox\"]')||el.parentNode||root,mu=_ga(b,'aria-multiselectable')==='true'||_ga(b,'data-hull-selection')==='multi';" ++
            "if(mu){const n=_ga(el,'aria-selected')!=='true';_sa(el,'aria-selected',n);_sa(el,'data-state',n?'selected':'unselected');_selCh(el,n);}" ++
            "else{for(const o of _q(b,'[role=\"option\"]')){const on=o===el;_sa(o,'aria-selected',on);_sa(o,'data-state',on?'selected':'unselected');}_selCh(el,_ga(el,'data-value')??(el.textContent||'').trim());}}" ++
            "else if(_ga(el,'aria-pressed')!=null){const g=el.closest?.('[data-hull-selection=\"single\"]'),n=_ga(el,'aria-pressed')!=='true';" ++
            "if(g&&n)for(const t of _q(g,'[aria-pressed]')){_sa(t,'aria-pressed','false');_sa(t,'data-state','off');}" ++
            "_sa(el,'aria-pressed',n);_sa(el,'data-state',n?'on':'off');_selCh(el,n);}};\n" ++
            "for(const s of _q(root,'[data-hull-behavior]').filter(e=>_hb(e,'selection'))){" ++
            "const pick=t=>t?.closest?.('[role=\"checkbox\"],[role=\"switch\"],[role=\"radio\"],[role=\"option\"],[aria-pressed]')||(_hb(s,'selection')?s:null);" ++
            "s.addEventListener('click',ev=>_selAct(pick(ev.target)));" ++
            "s.addEventListener('keydown',ev=>{if(ev.key===' '||ev.key==='Enter'){ev.preventDefault();_selAct(pick(ev.target));}});}\n",
    );
}

fn emitTypeahead(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "for(const c of _q(root,'[data-hull-behavior]').filter(e=>_hb(e,'typeahead'))){let bf='',tm=0;" ++
            "c.addEventListener('keydown',ev=>{if(ev.key.length!==1||ev.ctrlKey||ev.metaKey||ev.altKey)return;" ++
            "bf+=ev.key.toLowerCase();clearTimeout(tm);tm=setTimeout(()=>{bf='';},500);tm?.unref?.();" ++
            "const its=_q(c,'[role=\"option\"],[role=\"menuitem\"]').filter(x=>!x.disabled&&!x.hidden&&_ga(x,'aria-disabled')!=='true');" ++
            "const m=its.find(x=>(x.textContent||'').trim().toLowerCase().startsWith(bf));if(!m)return;" ++
            "its.forEach(x=>{_sa(x,'tabindex',x===m?'0':'-1');_sa(x,'data-highlighted',x===m?'true':'false');});m.focus?.();});}\n",
    );
}

fn emitDisclosure(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "const _dBtns=new Set([..._q(root,'[data-hull-behavior]').filter(e=>_hb(e,'disclosure')),..._q(root,'[data-hull-accordion]').flatMap(a=>_q(a,'[aria-controls]'))]);\n" ++
            "for(const b of _dBtns){const ex0=_ga(b,'aria-expanded')==='true',p0=_byId(_ga(b,'aria-controls'));if(p0){p0.hidden=!ex0;_sa(p0,'data-state',ex0?'open':'closed');}" ++
            "b.addEventListener('click',()=>{const nx=_ga(b,'aria-expanded')!=='true';" ++
            "const acc=b.closest?.('[data-hull-accordion]');" ++
            "if(nx&&acc&&_ga(acc,'data-hull-accordion')==='single')for(const o of _q(acc,'[aria-controls]'))if(o!==b){" ++
            "_sa(o,'aria-expanded','false');_sa(o,'data-state','closed');const op=_byId(_ga(o,'aria-controls'));if(op){op.hidden=!0;_sa(op,'data-state','closed');}}" ++
            "_sa(b,'aria-expanded',nx);_sa(b,'data-state',nx?'open':'closed');" ++
            "const p=_byId(_ga(b,'aria-controls'));if(p){p.hidden=!nx;_sa(p,'data-state',nx?'open':'closed');}});}\n",
    );
}

fn emitSlider(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "for(const sl of new Set([..._q(root,'[role=\"slider\"]'),..._q(root,'[data-hull-behavior]').filter(e=>_hb(e,'slider'))])){" ++
            "const mn=+(_ga(sl,'aria-valuemin')??0),mx=+(_ga(sl,'aria-valuemax')??100),st=+(_ga(sl,'step')??_ga(sl,'data-step')??1)||1;" ++
            "let val=+(_ga(sl,'aria-valuenow')??mn),dr=0,rc=null;" ++
            "const setV=(v,em)=>{const pv=val;val=Math.min(mx,Math.max(mn,Math.round((v-mn)/st)*st+mn));_sa(sl,'aria-valuenow',val);_sp(sl,'--b-val',(mx>mn?((val-mn)/(mx-mn))*100:0)+'%');em&&val!==pv&&sl.dispatchEvent?.(new CustomEvent('slab:change',{bubbles:!0,detail:{value:val}}));};" ++
            "setV(val,0);const fromX=cx=>{if(rc&&rc.width>0)setV(mn+((cx-rc.left)/rc.width)*(mx-mn),1);};" ++
            "sl.addEventListener('keydown',ev=>{let nv=null;" ++
            "if(ev.key==='ArrowRight'||ev.key==='ArrowUp')nv=val+st;else if(ev.key==='ArrowLeft'||ev.key==='ArrowDown')nv=val-st;" ++
            "else if(ev.key==='PageUp')nv=val+st*10;else if(ev.key==='PageDown')nv=val-st*10;else if(ev.key==='Home')nv=mn;else if(ev.key==='End')nv=mx;" ++
            "if(nv!=null){ev.preventDefault();setV(nv,1);}});" ++
            "sl.addEventListener('pointerdown',ev=>{dr=1;sl.setPointerCapture?.(ev.pointerId);rc=sl.getBoundingClientRect?.();fromX(ev.clientX);});" ++
            "sl.addEventListener('pointermove',ev=>{if(dr)fromX(ev.clientX);});" ++
            "sl.addEventListener('pointerup',ev=>{dr=0;sl.releasePointerCapture?.(ev.pointerId);});}\n",
    );
}

fn emitResizeSplit(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "for(const sp of _q(root,'[data-hull-behavior]').filter(e=>_hb(e,'resize_split'))){" ++
            "let pct=+(_ga(sp,'aria-valuenow')??50),dr=0,rc=null;const vert=_ga(sp,'aria-orientation')!=='horizontal';" ++
            "const setP=p=>{pct=Math.min(85,Math.max(15,Math.round(p)));_sa(sp,'aria-valuenow',pct);_sp(sp.parentNode,'--b-split',pct+'%');_sp(sp,'--b-split',pct+'%');};" ++
            "setP(pct);" ++
            "sp.addEventListener('keydown',ev=>{let np=null;if(ev.key==='ArrowLeft'||ev.key==='ArrowUp')np=pct-5;else if(ev.key==='ArrowRight'||ev.key==='ArrowDown')np=pct+5;else if(ev.key==='Home')np=15;else if(ev.key==='End')np=85;if(np!=null){ev.preventDefault();setP(np);}});" ++
            "sp.addEventListener('pointerdown',ev=>{dr=1;sp.setPointerCapture?.(ev.pointerId);rc=sp.parentNode?.getBoundingClientRect?.();});" ++
            "sp.addEventListener('pointermove',ev=>{if(!dr||!rc)return;const p=vert?((ev.clientX-rc.left)/(rc.width||1))*100:((ev.clientY-rc.top)/(rc.height||1))*100;setP(p);});" ++
            "sp.addEventListener('pointerup',ev=>{dr=0;sp.releasePointerCapture?.(ev.pointerId);});}\n",
    );
}

fn emitCommand(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "for(const cm of new Set([..._q(root,'[data-hull-command]'),..._q(root,'[data-hull-behavior]').filter(e=>_hb(e,'command'))])){" ++
            "const inp=_q(cm,'input')[0];let ai=0;" ++
            "const vis=()=>_q(cm,'[role=\"option\"]').filter(o=>!o.hidden);" ++
            "const hi=idx=>{const vs=vis();if(!vs.length)return;ai=((idx%vs.length)+vs.length)%vs.length;" ++
            "vs.forEach((o,j)=>{_sa(o,'aria-selected',j===ai);_sa(o,'data-highlighted',j===ai);});};" ++
            "const filt=()=>{const q=(inp?.value||'').trim().toLowerCase();" ++
            "for(const o of _q(cm,'[role=\"option\"]'))o.hidden=!!(q&&!(o.textContent||'').toLowerCase().includes(q));hi(0);};" ++
            "inp?.addEventListener('input',filt);" ++
            "cm.addEventListener('keydown',ev=>{if(ev.key==='ArrowDown'){ev.preventDefault();hi(ai+1);}" ++
            "else if(ev.key==='ArrowUp'){ev.preventDefault();hi(ai-1);}" ++
            "else if(ev.key==='Enter'){ev.preventDefault();const a=vis()[ai];a?.click?.();_closeL(cm);}" ++
            "else if(ev.key==='Escape'){ev.preventDefault();_closeL(cm);}});" ++
            "if(_ga(cm,'data-hull-command')!=null)D.addEventListener('keydown',ev=>{if((ev.metaKey||ev.ctrlKey)&&(ev.key==='k'||ev.key==='K')){" ++
            "ev.preventDefault();if(_ga(cm,'data-state')==='open'&&!cm.hidden)_closeL(cm);else{_openL(cm,D.activeElement);filt();inp?.focus?.();}}});}\n",
    );
}

fn emitTriggers(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "for(const b of _q(root,'[data-hull-open-target]'))b.addEventListener('click',()=>_openL(_byId(_ga(b,'data-hull-open-target')),b));\n" ++
            "for(const b of _q(root,'[data-hull-close-target]'))b.addEventListener('click',()=>_closeL(_byId(_ga(b,'data-hull-close-target'))));\n" ++
            "const _tts=new Set([..._q(D,'[data-hull-theme-toggle]'),..._q(root,'[data-hull-theme-toggle]')]);\n" ++
            "for(const b of _tts)b.addEventListener('click',()=>{const de=D.documentElement,dark=_ga(de,'data-theme')!=='dark';" ++
            "_sa(de,'data-theme',dark?'dark':'light');for(const t of _tts)_sa(t,'aria-pressed',dark);" ++
            "G.dispatchEvent?.(new CustomEvent('hull:theme',{detail:{dark}}));});\n",
    );
}
