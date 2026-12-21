//! Tree-Shaken First-Class `machine` Lowering (`machines_js.zig`).
//! Compiles declared `ir.machines` into a single 1-byte-per-machine `Uint8Array` slab
//! (`_mBuf` / `_mState`) + flattened `Int8Array` jump tables + O(1) action hooks (`exit`/`do`/`entry`)
//! + declarative `[data-hull-send="Machine:EVENT"]` and `[data-hull-machine="Machine"]` DOM sync.
//! Emits ZERO bytes when `ir.machines.items.len == 0`.
//! Pure Layer 1 module: imports ONLY `std`, `slab_ir`, and `emit_util`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");

const MachineSpec = ir_mod.machine_ir.MachineSpec;

pub fn hasMachines(ir: *const ir_mod.IrModule) bool {
    return ir.machines.items.len > 0;
}

pub fn emitMachines(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
) !void {
    const count = ir.machines.items.len;
    if (count == 0) return;

    // 1. Flat 1-byte-per-machine ArrayBuffer slab + initial state snapshot
    try u.appendFmt(gpa, out, "const _mBuf=new ArrayBuffer({d}),_mState=new Uint8Array(_mBuf),_mInit=new Uint8Array([", .{count});
    for (ir.machines.items, 0..) |*m, mi| {
        if (mi > 0) try out.append(gpa, ',');
        try u.appendFmt(gpa, out, "{d}", .{m.initial_idx});
    }
    try out.appendSlice(gpa, "]);\n_mState.set(_mInit);\nconst _M_DEF=[\n");

    // 2. Per-machine flattened jump tables, state/event maps, and bound action IDs
    for (ir.machines.items, 0..) |*m, mi| {
        if (mi > 0) try out.appendSlice(gpa, ",\n");
        try emitMachineDescriptor(gpa, out, ir, m);
    }
    try out.appendSlice(gpa, "\n];\n");

    // 3. Shared O(1) runtime (zero per-transition closures or state objects)
    try out.appendSlice(
        gpa,
        "function _syncMachineDom(i,rt){\n" ++
            "  const d=_M_DEF[i],root=rt||_r||(D&&_id('hull-root'))||D;\n" ++
            "  if(!root||!root.querySelectorAll)return;\n" ++
            "  const sn=d.st[_mState[i]]||'',set=el=>{el.setAttribute('data-hull-state',sn);el.setAttribute('data-machine-state',sn);if(el.dataset)el.dataset.hullState=sn;};\n" ++
            "  if(root.getAttribute&&root.getAttribute('data-hull-machine')===d.n)set(root);\n" ++
            "  for(const el of _q(root,'[data-hull-machine=\"'+d.n+'\"]'))set(el);\n" ++
            "}\n" ++
            "function _mSend(i,ev,p){\n" ++
            "  const d=_M_DEF[i];\n" ++
            "  if(!Object.hasOwn(d.ev,ev))return!1;\n" ++
            "  const ei=d.ev[ev],cur=_mState[i],cell=cur*d.ec+ei,nxt=d.tbl[cell];\n" ++
            "  if(!(nxt>=0))return!1;\n" ++
            "  let ran=0;\n" ++
            "  if(d.ex&&d.ex[cur]>=0){exec(d.ex[cur],p);ran=1;}\n" ++
            "  if(d.ac&&d.ac[cell]>=0){exec(d.ac[cell],p);ran=1;}\n" ++
            "  _mState[i]=nxt;\n" ++
            "  if(d.en&&d.en[nxt]>=0){exec(d.en[nxt],p);ran=1;}\n" ++
            "  if(ran&&!_bat)flush(!1);\n" ++
            "  _syncMachineDom(i);\n" ++
            "  const sn=d.st[nxt]||'';\n" ++
            "  if(typeof CustomEvent!=='undefined'&&G.dispatchEvent)G.dispatchEvent(new CustomEvent('slab:machine',{detail:{machine:d.n,state:sn,from:d.st[cur]||'',to:sn,event:ev,ordinal:nxt}}));\n" ++
            "  return!0;\n" ++
            "}\n" ++
            "function _mCan(i,ev){const d=_M_DEF[i];if(!Object.hasOwn(d.ev,ev))return!1;const nxt=d.tbl[_mState[i]*d.ec+d.ev[ev]];return nxt>=0;}\n" ++
            "function _mReset(i){_mState[i]=_mInit[i];_syncMachineDom(i);return _M_DEF[i].st[_mState[i]]||'';}\n" ++
            "const MACHINES={};\n" ++
            "for(let i=0;i<_M_DEF.length;i++){\n" ++
            "  const d=_M_DEF[i];\n" ++
            "  MACHINES[d.n]={send:(e,p)=>_mSend(i,e,p),state:()=>d.st[_mState[i]]||'',ordinal:()=>_mState[i],can:e=>_mCan(i,e),reset:()=>_mReset(i)};\n" ++
            "}\n" ++
            "G.window&&(window.__hullMachines=MACHINES);\n" ++
            "function initMachines(r){\n" ++
            "  for(let i=0;i<_M_DEF.length;i++)_syncMachineDom(i,r);\n" ++
            "  if(!r||r._bMach)return;r._bMach=1;\n" ++
            "  const fire=el=>{\n" ++
            "    if(!el||el.disabled)return;\n" ++
            "    const raw=el.getAttribute('data-hull-send');if(!raw)return;\n" ++
            "    const ci=raw.indexOf(':');if(ci<=0)return;\n" ++
            "    const mn=raw.slice(0,ci);if(Object.hasOwn(MACHINES,mn))MACHINES[mn].send(raw.slice(ci+1));\n" ++
            "  };\n" ++
            "  r.addEventListener('click',e=>{fire(e.target?.closest?.('[data-hull-send]'));});\n" ++
            "  r.addEventListener('keydown',e=>{\n" ++
            "    if(e.key==='Enter'||e.key===' '){\n" ++
            "      const el=e.target?.closest?.('[data-hull-send]');\n" ++
            "      if(el&&!el.disabled){e.preventDefault?.();fire(el);}\n" ++
            "    }else if(e.key==='Escape'){\n" ++
            "      const dm=e.target?.closest?.('[data-hull-machine]');\n" ++
            "      const mn=dm&&dm.getAttribute('data-hull-machine');\n" ++
            "      if(mn&&Object.hasOwn(MACHINES,mn)&&MACHINES[mn].can('ESC'))MACHINES[mn].send('ESC');\n" ++
            "    }\n" ++
            "  });\n" ++
            "}\n",
    );
}

fn emitMachineDescriptor(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    m: *const MachineSpec,
) !void {
    const ns = m.states.items.len;
    const ne = m.events.items.len;
    const cells = ns * ne;

    const tbl = try gpa.alloc(i16, cells);
    defer gpa.free(tbl);
    @memset(tbl, -1);

    const do_acts = try gpa.alloc(i32, cells);
    defer gpa.free(do_acts);
    @memset(do_acts, -1);

    var has_do = false;
    for (m.transitions.items) |tr| {
        const to_s = tr.to_state orelse continue;
        if (tr.from_state >= ns or tr.event_idx >= ne) continue;
        const idx: usize = @as(usize, tr.from_state) * ne + tr.event_idx;
        tbl[idx] = @intCast(to_s);
        if (tr.action_name.len > 0) {
            if (ir.findAction(tr.action_name)) |act| {
                do_acts[idx] = @intCast(act.id);
                has_do = true;
            }
        }
    }

    const en_acts = try gpa.alloc(i32, ns);
    defer gpa.free(en_acts);
    @memset(en_acts, -1);

    const ex_acts = try gpa.alloc(i32, ns);
    defer gpa.free(ex_acts);
    @memset(ex_acts, -1);

    var has_en = false;
    var has_ex = false;
    for (m.states.items) |st| {
        if (st.ordinal >= ns) continue;
        if (st.entry_action.len > 0) {
            if (ir.findAction(st.entry_action)) |act| {
                en_acts[st.ordinal] = @intCast(act.id);
                has_en = true;
            }
        }
        if (st.exit_action.len > 0) {
            if (ir.findAction(st.exit_action)) |act| {
                ex_acts[st.ordinal] = @intCast(act.id);
                has_ex = true;
            }
        }
    }

    try out.appendSlice(gpa, "  {n:");
    try u.appendJsQuoted(gpa, out, m.name);
    try out.appendSlice(gpa, ",st:[");
    for (m.states.items, 0..) |st, si| {
        if (si > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, out, st.name);
    }
    try out.appendSlice(gpa, "],ev:{");
    for (m.events.items, 0..) |ev, ei| {
        if (ei > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, out, ev);
        try u.appendFmt(gpa, out, ":{d}", .{ei});
    }
    const tbl_ty: []const u8 = if (ns <= 127) "Int8Array" else "Int16Array";
    try u.appendFmt(gpa, out, "}},ec:{d},tbl:new {s}([", .{ ne, tbl_ty });
    for (tbl, 0..) |v, ci| {
        if (ci > 0) try out.append(gpa, ',');
        try u.appendFmt(gpa, out, "{d}", .{v});
    }
    try out.appendSlice(gpa, "])");

    if (has_en) {
        try out.appendSlice(gpa, ",en:new Int16Array([");
        for (en_acts, 0..) |v, si| {
            if (si > 0) try out.append(gpa, ',');
            try u.appendFmt(gpa, out, "{d}", .{v});
        }
        try out.appendSlice(gpa, "])");
    }
    if (has_ex) {
        try out.appendSlice(gpa, ",ex:new Int16Array([");
        for (ex_acts, 0..) |v, si| {
            if (si > 0) try out.append(gpa, ',');
            try u.appendFmt(gpa, out, "{d}", .{v});
        }
        try out.appendSlice(gpa, "])");
    }
    if (has_do) {
        try out.appendSlice(gpa, ",ac:new Int16Array([");
        for (do_acts, 0..) |v, ci| {
            if (ci > 0) try out.append(gpa, ',');
            try u.appendFmt(gpa, out, "{d}", .{v});
        }
        try out.appendSlice(gpa, "])");
    }
    try out.append(gpa, '}');
}
