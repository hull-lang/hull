//! Virtualized `@window` Multi-Column Row Codegen (`view_compile_js.zig`).
//! Compiles declared `each @window` children into `<template>.cloneNode(true)` pools with:
//! - Single outer `winInner` `translate3d(0, winStart * rowH, 0)` (1 GPU write per scroll)
//! - Cached `lastSpacerH` & `lastWinY` (zero redundant layout-triggering writes)
//! - Direct `Text.data` node pointers + cached primitive comparisons + zero `dataset.*`
//! - Filter-aware `viewLen()` / `viewSlotAt()` + O(1) select / range-clipped swap / done fast paths.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");
const vc = @import("view_cells_js.zig");

const schema = ir_mod.schema;

pub const ViewFeatures = vc.ViewFeatures;
pub const RowCell = vc.RowCell;
pub const scanFeatures = vc.scanFeatures;
pub const emitCardGrid = vc.emitCardGrid;

pub fn emitWindowPool(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    f: ViewFeatures,
    has_optimistic: bool,
) !void {
    const wt: ?*const schema.SlabTable = if (f.win_table_idx < ir.tables.items.len) &ir.tables.items[f.win_table_idx] else null;
    var cells: std.ArrayList(RowCell) = .empty;
    defer cells.deinit(gpa);
    if (f.win_node_idx) |wi| try vc.extractCells(gpa, ir, wi, wt, &cells);
    if (cells.items.len == 0) try cells.append(gpa, .{ .kind = .text, .bind = .row_slot });

    var need_dec = false;
    for (cells.items) |c| {
        if (c.bind == .arena_title) need_dec = true;
    }

    const pool_size = f.win_slots + 2 * f.win_overscan;
    if (f.win_table_idx == 0 or wt == null) {
        try out.appendSlice(gpa, "const ws=s;\n");
    } else {
        try u.appendFmt(gpa, out, "const ws=TABLES[\"{s}\"]||s;\n", .{wt.?.name});
    }
    try emitEnumTables(gpa, out, ir, cells.items);
    if (need_dec) try out.appendSlice(gpa, "const _dec=typeof TextDecoder!=='undefined'?new TextDecoder():null;\n");

    var toggle_col = f.toggle_col;
    var toggle_bit = f.toggle_bit;
    if (toggle_col.len == 0) {
        for (cells.items) |c| {
            if (c.bind == .toggle_cell and c.col_name.len > 0) {
                toggle_col = c.col_name;
                if (wt) |t| if (t.findColumn(toggle_col)) |cs| {
                    toggle_bit = @as(u32, 1) << cs.dirty_bit;
                };
                break;
            }
        }
    }

    const slot_map_type: []const u8 = if (wt != null and wt.?.capacity > 32767) "Int32Array" else "Int16Array";
    try u.appendFmt(
        gpa,
        out,
        "const WIN={{slots:{d},overscan:{d},rowH:{d},pool:{d},toggleBit:{d},selBit:{d},filterBit:{d}}};\n" ++
            "let winHost=null,winSpacer=null,winInner=null,winPool=[],winStart=0,lastSpacerH=-1,lastWinY=-1,prevSelPool=-1,prevSelSlot=-1;\n" ++
            "const slotToPool=new {s}(ws.cap);slotToPool.fill(-1);\n",
        .{ f.win_slots, f.win_overscan, f.win_row_height, pool_size, toggle_bit, f.sel_bit, f.filter_bit, slot_map_type },
    );

    if (f.has_active_idx and f.has_filter_col) {
        try out.appendSlice(gpa, "const viewLen=()=>ws.filter[0]===0?ws.count:ws.meta[7],viewSlotAt=i=>ws.filter[0]===0?ws.order[i]:ws.activeIdx[i];\n");
    } else if (wt != null and wt.?.policy == .ring) {
        try out.appendSlice(gpa, "const viewLen=()=>ws.count,viewSlotAt=i=>(ws.meta[4]-1-i)&ws.meta[5];\n");
    } else {
        try out.appendSlice(gpa, "const viewLen=()=>ws.count,viewSlotAt=i=>ws.order[i];\n");
    }

    try out.appendSlice(
        gpa,
        "function initWindow(root){\n" ++
            "  winHost=root.querySelector('[data-hull-window]');if(!winHost)return;\n" ++
            "  winHost.style.height=(WIN.slots*WIN.rowH)+'px';winHost.textContent='';\n" ++
            "  winSpacer=D.createElement('div');winSpacer.style.position='relative';\n" ++
            "  winInner=D.createElement('div');winInner.className='b-win-in';winSpacer.appendChild(winInner);winHost.appendChild(winSpacer);\n" ++
            "  const tpl=D.createElement('template');tpl.innerHTML='",
    );
    try vc.emitTemplateHtml(gpa, out, cells.items, false);
    try out.appendSlice(gpa, "';\n  const frag=D.createDocumentFragment();winPool=[];lastSpacerH=-1;lastWinY=-1;\n  for(let i=0;i<WIN.pool;i++){\n    const row=tpl.content.firstChild.cloneNode(true);\n");
    for (cells.items, 0..) |_, ci| {
        if (ci == 0) try out.appendSlice(gpa, "    const e0=row.firstChild") else try u.appendFmt(gpa, out, ",e{d}=e{d}.nextSibling", .{ ci, ci - 1 });
    }
    try out.appendSlice(gpa, ";\n    frag.appendChild(row);\n    winPool.push({row,pi:i,idx:-1,slot:-1,vis:true,sel:false,tog:-1");
    if (has_optimistic) try out.appendSlice(gpa, ",pend:false");
    if (need_dec) try out.appendSlice(gpa, ",off:-1,len:-1");
    for (cells.items, 0..) |c, ci| {
        if (c.action_id >= 0 or c.bind == .toggle_cell or (c.bind == .enum_col and c.kind == .badge)) {
            try u.appendFmt(gpa, out, ",e{d}", .{ci});
        }
        if (c.bind != .static_text) try u.appendFmt(gpa, out, ",t{d}:e{d}.firstChild,c{d}:null", .{ ci, ci, ci });
    }
    try out.appendSlice(gpa, "});\n  }\n  winInner.appendChild(frag);\n  winHost.addEventListener('scroll',()=>renderWindow(true),{passive:true});\n  renderWindow(true);\n}\n");

    try out.appendSlice(
        gpa,
        "function _patchRow(p,idx,total){\n" ++
            "  if(idx>=total){if(p.vis){if(p.slot>=0&&slotToPool[p.slot]===p.pi)slotToPool[p.slot]=-1;p.row.hidden=true;p.vis=false;p.slot=-1;p.idx=-1;}return;}\n" ++
            "  if(!p.vis){p.row.hidden=false;p.vis=true;}\n" ++
            "  const slot=viewSlotAt(idx),slotChg=p.slot!==slot;\n" ++
            "  if(slotChg){if(p.slot>=0&&slotToPool[p.slot]===p.pi)slotToPool[p.slot]=-1;p.slot=slot;slotToPool[slot]=p.pi;",
    );
    for (cells.items, 0..) |c, ci| if (c.action_id >= 0) try u.appendFmt(gpa, out, "p.e{d}._bs=slot;", .{ci});
    try out.appendSlice(gpa, "}\n  p.idx=idx;\n");
    if (f.has_selected_col) {
        try out.appendSlice(gpa, "  const sel=ws.selected[0]===slot;if(p.sel!==sel){p.sel=sel;p.row.classList.toggle('b-sel',sel);p.row.setAttribute('aria-selected',sel?'true':'false');}if(sel){prevSelPool=p.pi;prevSelSlot=slot;}\n");
    }
    if (toggle_col.len > 0) {
        try u.appendFmt(
            gpa,
            out,
            "  {{const d=ws.{s}[slot];if(p.tog!==d){{p.tog=d;p.row.setAttribute('data-hull-toggle',d?'true':'false');",
            .{toggle_col},
        );
        try emitToggleCells(gpa, out, cells.items, toggle_col);
        try out.appendSlice(gpa, "}}\n");
    }
    if (has_optimistic) try out.appendSlice(gpa, "  const pd=pending(slot);if(p.pend!==pd){p.pend=pd;p.row.classList.toggle('b-pend',pd);}\n");
    for (cells.items, 0..) |c, ci| try emitCellPatch(gpa, out, c, ci, "ws", wt);
    try out.appendSlice(gpa, "}\n");

    try out.appendSlice(
        gpa,
        "function renderWindow(recalc){\n" ++
            "  if(!winHost||!winSpacer)return;\n" ++
            "  const total=viewLen(),sh=total*WIN.rowH;\n" ++
            "  if(lastSpacerH!==sh){lastSpacerH=sh;winSpacer.style.height=sh+'px';}\n" ++
            "  if(recalc){const mx=Math.max(0,total-WIN.slots);winStart=Math.min(mx,Math.max(0,Math.floor(winHost.scrollTop/WIN.rowH)-WIN.overscan));}\n" ++
            "  const wy=winStart*WIN.rowH;if(lastWinY!==wy){lastWinY=wy;winInner.style.transform='translate3d(0,'+wy+'px,0)';}\n" ++
            "  prevSelPool=-1;\n" ++
            "  for(let i=0;i<WIN.pool;i++)_patchRow(winPool[i],winStart+i,total);\n" ++
            "}\n" ++
            "function patchWindow(m,force){\n  if(!winHost||!winSpacer)return;\n  if(force){renderWindow(true);return;}\n",
    );
    if (f.has_selected_col) {
        try out.appendSlice(
            gpa,
            "  if((m&WIN.selBit)&&!(m&~WIN.selBit)){\n" ++
                "    const ns=ws.selected[0];\n" ++
                "    if(prevSelPool>=0&&prevSelPool<winPool.length){const op=winPool[prevSelPool];if(op.sel){op.sel=false;op.row.classList.remove('b-sel');op.row.setAttribute('aria-selected','false');}}\n" ++
                "    const np=ns>=0&&ns<ws.cap?slotToPool[ns]:-1;\n" ++
                "    if(np>=0&&np<winPool.length){const p=winPool[np];p.sel=true;p.row.classList.add('b-sel');p.row.setAttribute('aria-selected','true');}\n" ++
                "    prevSelPool=np;prevSelSlot=ns;return;\n  }\n",
        );
    }
    try out.appendSlice(
        gpa,
        "  if(dirtySwapA>=0&&dirtySwapB>=0&&(m&~DIRTY_ORDER)===0&&(!ws.filter||ws.filter[0]===0)){\n" ++
            "    const total=viewLen(),end=winStart+WIN.pool;\n" ++
            "    if(dirtySwapA>=winStart&&dirtySwapA<end)_patchRow(winPool[dirtySwapA-winStart],dirtySwapA,total);\n" ++
            "    if(dirtySwapB>=winStart&&dirtySwapB<end&&dirtySwapB!==dirtySwapA)_patchRow(winPool[dirtySwapB-winStart],dirtySwapB,total);\n" ++
            "    return;\n  }\n",
    );
    if (toggle_col.len > 0 and toggle_bit != 0) {
        try u.appendFmt(
            gpa,
            out,
            "  if(WIN.toggleBit&&(m&WIN.toggleBit)&&!(m&(DIRTY_ORDER|DIRTY_WINDOW|WIN.filterBit))&&(!ws.filter||ws.filter[0]===0)){{\n" ++
                "    for(let i=0;i<WIN.pool;i++){{const p=winPool[i];if(!p.vis||p.slot<0)continue;const d=ws.{s}[p.slot];if(p.tog!==d){{p.tog=d;p.row.setAttribute('data-hull-toggle',d?'true':'false');",
            .{toggle_col},
        );
        try emitToggleCells(gpa, out, cells.items, toggle_col);
        try out.appendSlice(gpa, "}");
        if (has_optimistic) try out.appendSlice(gpa, "const pd=pending(p.slot);if(p.pend!==pd){p.pend=pd;p.row.classList.toggle('b-pend',pd);}");
        try out.appendSlice(gpa, "}\n    return;\n  }\n");
    }
    try out.appendSlice(gpa, "  renderWindow(!!(m&(DIRTY_FILTER|DIRTY_COUNTS|DIRTY_WINDOW)));\n}\n");
}

fn emitEnumTables(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, cells: []const RowCell) !void {
    for (cells, 0..) |c, ci| {
        const ei = c.enum_idx orelse continue;
        if (c.bind != .enum_col or ei >= ir.enums.items.len) continue;
        var dup = false;
        for (cells[0..ci]) |prev| {
            if (prev.bind == .enum_col and prev.enum_idx == ei) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        try u.appendFmt(gpa, out, "const _E{d}=[", .{ei});
        for (ir.enums.items[ei].variants.items, 0..) |v, vi| {
            if (vi > 0) try out.append(gpa, ',');
            try u.appendJsQuoted(gpa, out, v);
        }
        try out.appendSlice(gpa, "];\n");
    }
}

fn appendUnescapedJsQuoted(gpa: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8) !void {
    const unesc = try u.unescapeSlabStr(gpa, raw);
    defer gpa.free(unesc);
    try u.appendJsQuoted(gpa, out, unesc);
}

fn emitToggleCells(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cells: []const RowCell, primary_col: []const u8) !void {
    for (cells, 0..) |c, ci| {
        if (c.bind != .toggle_cell) continue;
        if (c.col_name.len > 0 and !std.mem.eql(u8, c.col_name, primary_col)) continue;
        if (c.has_toggle_text and (c.true_label.len > 0 or c.false_label.len > 0)) {
            try u.appendFmt(gpa, out, "p.t{d}.data=d?", .{ci});
            try appendUnescapedJsQuoted(gpa, out, c.true_label);
            try out.append(gpa, ':');
            try appendUnescapedJsQuoted(gpa, out, c.false_label);
            try out.append(gpa, ';');
        }
        if (c.kind == .button) {
            try u.appendFmt(gpa, out, "p.e{d}.setAttribute('aria-pressed',d?'true':'false');", .{ci});
        } else if (c.kind == .badge) {
            try u.appendFmt(gpa, out, "p.e{d}.setAttribute('data-hull-toggle',d?'true':'false');", .{ci});
        }
    }
}

fn emitCellPatch(gpa: std.mem.Allocator, out: *std.ArrayList(u8), c: RowCell, ci: usize, tbl_js: []const u8, tbl: ?*const schema.SlabTable) !void {
    switch (c.bind) {
        .static_text, .toggle_cell => {},
        .enum_col => {
            const ei = c.enum_idx orelse 0;
            try u.appendFmt(gpa, out, "  {{const v={s}.{s}[slot];if(p.c{d}!==v){{p.c{d}=v;p.t{d}.data=_E{d}[v]||String(v);", .{ tbl_js, c.col_name, ci, ci, ci, ei });
            if (c.kind == .badge) try u.appendFmt(gpa, out, "p.e{d}.setAttribute('data-hull-value',String(v));", .{ci});
            try out.appendSlice(gpa, "}}\n");
        },
        .arena_title => try u.appendFmt(
            gpa,
            out,
            "  if({s}.titleStr){{const v={s}.titleStr[slot]||'';if(p.c{d}!==v){{p.c{d}=v;p.t{d}.data=v;}}}}else if({s}.titles&&{s}.title_off&&{s}.title_len&&_dec){{const o={s}.title_off[slot],l={s}.title_len[slot];if(slotChg||p.off!==o||p.len!==l){{p.off=o;p.len=l;p.t{d}.data=l?_dec.decode({s}.titles.subarray(o,o+l)):'#'+slot;}}}}else if(slotChg)p.t{d}.data='Row '+slot;\n",
            .{ tbl_js, tbl_js, ci, ci, ci, tbl_js, tbl_js, tbl_js, tbl_js, tbl_js, ci, tbl_js, ci },
        ),
        .str_col => {
            if (tbl != null and tbl.?.findColumn(c.col_name) != null) {
                try u.appendFmt(gpa, out, "  {{const v={s}.{s}[slot]||'';if(p.c{d}!==v){{p.c{d}=v;p.t{d}.data=v;}}}}\n", .{ tbl_js, c.col_name, ci, ci, ci });
            } else {
                try u.appendFmt(gpa, out, "  {{const a={s}.{s}Str,v=a?a[slot]||'':'';if(p.c{d}!==v){{p.c{d}=v;p.t{d}.data=v;}}}}\n", .{ tbl_js, c.col_name, ci, ci, ci });
            }
        },
        .delta_num, .num_col => {
            try u.appendFmt(gpa, out, "  {{const v={s}.{s}[slot];if(p.c{d}!==v){{p.c{d}=v;p.t{d}.data=", .{ tbl_js, c.col_name, ci, ci, ci });
            if (c.prefix.len > 0) {
                try appendUnescapedJsQuoted(gpa, out, c.prefix);
                try out.appendSlice(gpa, "+v");
            } else if (c.suffix.len > 0) {
                try out.appendSlice(gpa, "v");
            } else {
                try out.appendSlice(gpa, "String(v)");
            }
            if (c.suffix.len > 0) {
                try out.append(gpa, '+');
                try appendUnescapedJsQuoted(gpa, out, c.suffix);
            }
            try out.appendSlice(gpa, ";}}\n");
        },
        .row_slot => try u.appendFmt(gpa, out, "  if(slotChg)p.t{d}.data='Row '+slot;\n", .{ci}),
    }
}
