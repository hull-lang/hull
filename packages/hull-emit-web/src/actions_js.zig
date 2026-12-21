//! IR-driven Action Compiler (`actions_js.zig`).
//! Compiles `ir.actions` with exact `writes_mask` dirty bits, O(1) range-clipped `swap_op`,
//! tree-shaken pre-allocated counting/radix `sortIndex`, dirty-mask-guarded `syncDerived(t,d)`,
//! and 64-slot Optimistic `MutationLog` with `@serial` queues, `@latest`, and `on_err` rollback.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");
const expr_js = @import("actions_expr_js.zig");
const wasm_simd = @import("wasm_simd_js.zig");

const df = ir_mod.dataflow;

pub fn hasSort(ir: *const ir_mod.IrModule, source: []const u8, unit: *const syntax.ParsedUnit) bool {
    for (ir.tables.items) |*tbl| {
        for (tbl.indexes.items) |ix| if (ix.order_col.len > 0) return true;
    }
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    for (ir.actions.items) |*act| {
        if (std.mem.indexOf(u8, act.name, "sort") != null or std.mem.indexOf(u8, act.name, "Sort") != null) return true;
        const b_start: usize = act.body_start_tok + 1;
        const b_end: usize = if (act.end_tok > 0) act.end_tok - 1 else 0;
        var i = b_start;
        while (i < b_end) : (i += 1) {
            if (tags[i] == .ident and std.mem.eql(u8, syntax.lexer.sliceOf(source, tokens, i), "sort")) return true;
        }
    }
    return false;
}

pub fn hasDerived(ir: *const ir_mod.IrModule) bool {
    for (ir.tables.items) |*tbl| {
        if (tbl.derived.items.len > 0) return true;
        for (tbl.indexes.items) |ix| if (ix.where_col.len > 0) return true;
    }
    return false;
}

pub fn hasSwapOrWindow(ir: *const ir_mod.IrModule) bool {
    for (ir.actions.items) |a| if (a.swap_op != null) return true;
    for (ir.views.nodes.items) |n| if (n.kind == .each_window) return true;
    return false;
}

pub fn isActionOptimistic(a: *const df.ActionIr, tags: []const syntax.lexer.Tag) bool {
    if (a.is_optimistic) return true;
    const b_start: usize = a.body_start_tok + 1;
    const b_end: usize = if (a.end_tok > 0) @min(a.end_tok - 1, tags.len) else 0;
    if (b_start >= b_end) return false;
    for (tags[b_start..b_end]) |t| if (t == .kw_optimistic) return true;
    return false;
}

pub fn hasOptimistic(ir: *const ir_mod.IrModule, unit: *const syntax.ParsedUnit) bool {
    const tags = unit.tokens.items(.tag);
    for (ir.actions.items) |*a| if (isActionOptimistic(a, tags)) return true;
    return false;
}

pub fn emitActions(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
    card_table: []const u8,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const need_sort = hasSort(ir, source, unit);
    const need_derived = hasDerived(ir);
    const need_swap = hasSwapOrWindow(ir);
    const need_opt = hasOptimistic(ir, unit);

    try out.appendSlice(gpa, "const ACTIONS=[");
    for (ir.actions.items, 0..) |a, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try u.appendJsQuoted(gpa, out, a.name);
    }
    try out.appendSlice(gpa, "];\n");
    if (need_swap) try out.appendSlice(gpa, "let dirtySwapA=-1,dirtySwapB=-1;\n");

    if (need_sort) {
        var max_cap: u32 = 0;
        for (ir.tables.items) |*t| max_cap = @max(max_cap, t.capacity);
        const cnt_type: []const u8 = if (max_cap > 65535) "Uint32Array" else "Uint16Array";
        try u.appendFmt(gpa, out, "const _cnt=new {s}(256);\nconst _cnt2=new {s}(256);\nconst _cnt12=new {s}(4096);\n", .{ cnt_type, cnt_type, cnt_type });
        try out.appendSlice(
            gpa,
            "function sortIndex(t,col,desc){\n" ++
                "  const n=t.count,ord=t.order,sc=t.sortScratch,c=t[col];if(!c||n<2)return;\n" ++
                "  if(c instanceof Uint8Array){\n" ++
                "    _cnt.fill(0);\n" ++
                "    for(let i=0;i<n;i++)_cnt[c[i]]++;\n" ++
                "    if(desc){let acc=0;for(let k=255;k>=0;k--){const v=_cnt[k];_cnt[k]=acc;acc+=v;}}\n" ++
                "    else{let acc=0;for(let k=0;k<256;k++){const v=_cnt[k];_cnt[k]=acc;acc+=v;}}\n" ++
                "    for(let sl=0;sl<n;sl++)ord[_cnt[c[sl]]++]=sl;\n" ++
                "  }else if(c instanceof Uint16Array){\n" ++
                "    _cnt12.fill(0);let mx=0,hi=0;\n" ++
                "    for(let i=0;i<n;i++){const v=c[i];if(v<4096){_cnt12[v]++;if(v>mx)mx=v;}else{hi=1;break;}}\n" ++
                "    if(!hi){\n" ++
                "      if(desc){let acc=0;for(let k=mx;k>=0;k--){const v=_cnt12[k];_cnt12[k]=acc;acc+=v;}}\n" ++
                "      else{let acc=0;for(let k=0;k<=mx;k++){const v=_cnt12[k];_cnt12[k]=acc;acc+=v;}}\n" ++
                "      for(let sl=0;sl<n;sl++)ord[_cnt12[c[sl]]++]=sl;\n" ++
                "    }else{\n" ++
                "      _cnt.fill(0);_cnt2.fill(0);\n" ++
                "      for(let i=0;i<n;i++){const v=c[i];_cnt[v&255]++;_cnt2[v>>>8]++;}\n" ++
                "      if(desc){let a0=0,a1=0;for(let k=255;k>=0;k--){const v0=_cnt[k];_cnt[k]=a0;a0+=v0;const v1=_cnt2[k];_cnt2[k]=a1;a1+=v1;}}\n" ++
                "      else{let a0=0,a1=0;for(let k=0;k<256;k++){const v0=_cnt[k];_cnt[k]=a0;a0+=v0;const v1=_cnt2[k];_cnt2[k]=a1;a1+=v1;}}\n" ++
                "      for(let sl=0;sl<n;sl++)sc[_cnt[c[sl]&255]++]=sl;\n" ++
                "      for(let i=0;i<n;i++){const sl=sc[i];ord[_cnt2[c[sl]>>>8]++]=sl;}\n" ++
                "    }\n" ++
                "  }else{\n" ++
                "    for(let i=0;i<n;i++)sc[i]=ord[i];\n" ++
                "    const sub=sc.subarray(0,n);sub.sort((a,b)=>desc?c[b]-c[a]:c[a]-c[b]);\n" ++
                "    ord.set(sub);\n" ++
                "  }\n" ++
                "  t._ordId=0;t.dirty0|=DIRTY_ORDER|DIRTY_WINDOW;\n",
        );
        if (need_derived) try out.appendSlice(gpa, "  if(!t.filter||t.filter[0]===0)t._activeStale=1;else syncDerived(t,DIRTY_ORDER);\n");
        try out.appendSlice(gpa, "}\n");
    }

    if (need_derived) try emitSyncDerived(gpa, out, ir);

    // Main integer-ID action executor `exec(id, p)`
    try out.appendSlice(gpa, "const exec=(id,p)=>{let d=0,t=s;");
    if (need_swap) try out.appendSlice(gpa, "dirtySwapA=-1;dirtySwapB=-1;");
    const use_if = ir.actions.items.len <= 2;
    if (!use_if) try out.appendSlice(gpa, "switch(id){");
    const multi_tbl = ir.tables.items.len > 1;
    for (ir.actions.items, 0..) |*act, ai| {
        if (use_if) {
            try u.appendFmt(gpa, out, "{s}if(id==={d}){{", .{ if (ai > 0) "else " else "", act.id });
        } else {
            try u.appendFmt(gpa, out, "case {d}:{{", .{act.id});
        }
        if (multi_tbl and act.target_table.len > 0) {
            try u.appendFmt(gpa, out, "t=TABLES[\"{s}\"]||s;", .{act.target_table});
        }
        if (act.swap_op) |sw| {
            try out.appendSlice(gpa, "const _sa=");
            try expr_js.emitSwapIdxExpr(gpa, out, sw.lhs_idx, act, ir);
            try out.appendSlice(gpa, ",_sb=");
            try expr_js.emitSwapIdxExpr(gpa, out, sw.rhs_idx, act, ir);
            try out.appendSlice(
                gpa,
                ";if(_sa>=0&&_sb>=0&&_sa<t.count&&_sb<t.count){const _tmp=t.order[_sa];t.order[_sa]=t.order[_sb];t.order[_sb]=_tmp;t._ordId=0;dirtySwapA=_sa;dirtySwapB=_sb;d|=DIRTY_ORDER;}",
            );
        } else {
            var locals: std.ArrayList([]const u8) = .empty;
            defer locals.deinit(gpa);
            const b_start: usize = act.body_start_tok + 1;
            const b_end: usize = if (act.end_tok > 0) act.end_tok - 1 else 0;
            try expr_js.emitBlock(gpa, out, source, tokens, tags, b_start, b_end, act, ir, &locals, card_table);
            if (act.touches_order) try out.appendSlice(gpa, "t._ordId=0;");
            if (act.writes_mask != 0) {
                try u.appendFmt(gpa, out, "d|={d};", .{act.writes_mask});
            }
        }
        try out.appendSlice(gpa, if (use_if) "}" else "break;}");
    }
    if (use_if) {
        if (ir.actions.items.len > 0) try out.appendSlice(gpa, "else return!1;") else try out.appendSlice(gpa, "return!1;");
    } else {
        try out.appendSlice(gpa, "default:return!1;}");
    }
    try out.appendSlice(gpa, "t.dirty0|=d;t.state_rev++;");
    if (need_derived) try out.appendSlice(gpa, "syncDerived(t,d);");
    try out.appendSlice(gpa, "return!0;};\n");

    if (need_opt) try emitOptimisticJournal(gpa, out, ir, tags);
}

fn emitSyncDerived(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    try out.appendSlice(gpa, "function syncDerived(t,d){\n  if(!d)return;\n");
    for (ir.tables.items) |*tbl| {
        const has_where = blk: {
            for (tbl.indexes.items) |ix| if (ix.where_col.len > 0) break :blk true;
            break :blk false;
        };
        if (tbl.derived.items.len == 0 and !has_where) continue;
        if (ir.tables.items.len > 1) try u.appendFmt(gpa, out, "  if(t.name===\"{s}\"){{\n", .{tbl.name});
        const has_filter = tbl.findColumn("filter") != null;
        for (tbl.indexes.items) |ix| {
            if (ix.where_col.len == 0) continue;
            const cmp_op: []const u8 = if (std.mem.eql(u8, ix.where_op, "!=")) "!=="
                else if (std.mem.eql(u8, ix.where_op, "<=")) "<="
                else if (std.mem.eql(u8, ix.where_op, "<")) "<"
                else if (std.mem.eql(u8, ix.where_op, ">=")) ">="
                else if (std.mem.eql(u8, ix.where_op, ">")) ">"
                else "===";
            var val_buf: [96]u8 = undefined;
            var is_col_val = false;
            var val_bit: u32 = 0;
            const val_expr: []const u8 = blk: {
                if (tbl.findColumn(ix.where_val)) |vc| {
                    if (vc.kind == .scalar) {
                        is_col_val = true;
                        val_bit = @as(u32, 1) << vc.dirty_bit;
                        break :blk std.fmt.bufPrint(&val_buf, "t.{s}[0]", .{vc.name}) catch "0";
                    }
                }
                break :blk expr_js.resolveEnumOrRaw(ir, ix.where_val);
            };
            const where_bit: u32 = if (tbl.findColumn(ix.where_col)) |c| (@as(u32, 1) << c.dirty_bit) else 0;
            const direct_mask: u32 = where_bit | val_bit | df.DIRTY_COUNTS;
            try wasm_simd.emitWhereIndexSync(gpa, out, tbl, &ix, has_filter, direct_mask, cmp_op, val_expr, is_col_val);
        }
        for (tbl.derived.items) |d| {
            if (std.mem.eql(u8, d.agg_op, "count")) {
                if (tbl.findColumn(d.target)) |c| {
                    const cbit: u32 = (@as(u32, 1) << c.dirty_bit) | df.DIRTY_COUNTS;
                    if (wasm_simd.tableUsesWasmSimd(tbl) and wasm_simd.isU8ArrayCol(c)) {
                        try u.appendFmt(
                            gpa,
                            out,
                            "    if((d&{d})!==0){{let _c=0;const _wc=t.{s},_n=t.count;if(t._simd)_c=t._simd.simd_count_zero_u8(t._colOff.{s},_n);else for(let i=0;i<_n;i++)if(_wc[i]===0)_c++;if(t.{s}[0]!==_c){{t.{s}[0]=_c;t.dirty0|=DIRTY_COUNTS;}}}}\n",
                            .{ cbit, c.name, c.name, d.name, d.name },
                        );
                    } else {
                        try u.appendFmt(
                            gpa,
                            out,
                            "    if((d&{d})!==0){{let _c=0;const _wc=t.{s},_n=t.count;for(let i=0;i<_n;i++)if(_wc[i]===0)_c++;if(t.{s}[0]!==_c){{t.{s}[0]=_c;t.dirty0|=DIRTY_COUNTS;}}}}\n",
                            .{ cbit, c.name, d.name, d.name },
                        );
                    }
                } else {
                    try u.appendFmt(
                        gpa,
                        out,
                        "    if(t.{s}[0]!==t.meta[7]){{t.{s}[0]=t.meta[7];t.dirty0|=DIRTY_COUNTS;}}\n",
                        .{ d.name, d.name },
                    );
                }
            } else if (std.mem.eql(u8, d.agg_op, "sum") and d.target.len > 0) {
                const tbit: u32 = if (tbl.findColumn(d.target)) |c| (@as(u32, 1) << c.dirty_bit) else 0;
                const smask: u32 = tbit | df.DIRTY_COUNTS;
                try u.appendFmt(
                    gpa,
                    out,
                    "    if((d&{d})!==0){{let _sm=0;const _ord=t.order,_tc=t.{s},_n=t.count;for(let i=0;i<_n;i++)_sm+=_tc[_ord[i]];if(t.{s}[0]!==_sm){{t.{s}[0]=_sm;t.dirty0|=DIRTY_COUNTS;}}}}\n",
                    .{ smask, d.target, d.name, d.name },
                );
            }
        }
        if (ir.tables.items.len > 1) try out.appendSlice(gpa, "  }\n");
    }
    try out.appendSlice(gpa, "}\n");
}

fn emitOptimisticJournal(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, tags: []const syntax.lexer.Tag) !void {
    try out.appendSlice(
        gpa,
        "const MUT_CAP=64,mutLog=[],serialQ=new Map(),latestCtl=new Map();\n" ++
            "const pendingSlots=new Uint32Array(Math.max(1,(CAP+31)>>>5));\n" ++
            "let mutBase=null,mutSeq=1,lastOptErr=null;\n" ++
            "function pending(row){const sl=typeof row==='object'&&row?row.slot:+row;return sl>=0&&sl<CAP?((pendingSlots[sl>>>5]&(1<<(sl&31)))!==0):false;}\n" ++
            "function pendingCount(){return mutLog.length;}\n" ++
            "function _rebuildPending(){pendingSlots.fill(0);for(let i=0;i<mutLog.length;i++){const sl=mutLog[i].slot;if(sl>=0&&sl<CAP)pendingSlots[sl>>>5]|=(1<<(sl&31));}}\n" ++
            "function _rebase(serverRows){\n" ++
            "  if(mutBase){new Uint8Array(s.buf).set(mutBase);}\n" ++
            "  if(serverRows){if(typeof DECODERS!=='undefined'&&DECODERS[s.name])DECODERS[s.name](s,serverRows);else if(Array.isArray(serverRows))ingest(s,serverRows);}\n" ++
            "  if(mutLog.length>0)mutBase=new Uint8Array(s.buf.slice(0));else mutBase=null;\n" ++
            "  for(let i=0;i<mutLog.length;i++)exec(mutLog[i].id,mutLog[i].p);\n" ++
            "  _rebuildPending();if(typeof syncDerived==='function')syncDerived(s,DIRTY_COUNTS|DIRTY_ORDER);s.dirty0|=0xffffffff;flush(false);\n" ++
            "}\n" ++
            "const OPT_META={",
    );
    var first = true;
    for (ir.actions.items) |*a| {
        if (!isActionOptimistic(a, tags)) continue;
        if (!first) try out.append(gpa, ',');
        first = false;
        const err_id: i64 = if (a.on_err_action.len > 0) (if (ir.findAction(a.on_err_action)) |ea| @intCast(ea.id) else -1) else -1;
        try u.appendFmt(gpa, out, "{d}:{{wire:\"{s}\",serial:\"{s}\",latest:{s},onErr:{d}}}", .{
            a.id, a.effect_target, a.serial_by, if (a.latest) "true" else "false", err_id,
        });
    }
    try out.appendSlice(
        gpa,
        "};\n" ++
            "function dispatchOptimistic(id,p){\n" ++
            "  const meta=OPT_META[id];if(!meta)return false;\n" ++
            "  if(mutLog.length>=MUT_CAP)mutLog.shift();\n" ++
            "  if(!mutBase)mutBase=new Uint8Array(s.buf.slice(0));\n" ++
            "  const slot=p&&typeof p==='object'&&p.slot!=null?+p.slot:(typeof p==='number'?p:-1);\n" ++
            "  let wireArgs=p;\n" ++
            "  if(slot>=0&&slot<CAP&&p&&typeof p==='object'){const rid=p.id==null?(s.row_id?s.row_id[slot]:(s.id?s.id[slot]:null)):null,ver=p.version==null&&s.version?s.version[slot]:null;if(rid!=null||ver!=null)wireArgs=Object.assign({},p,rid!=null?{id:rid}:null,ver!=null?{version:ver}:null);}\n" ++
            "  const entry={seq:mutSeq++,id,p,slot};mutLog.push(entry);_rebuildPending();\n" ++
            "  exec(id,p);flush(false);\n" ++
            "  const key=meta.serial?(meta.serial.includes('slot')?String(slot):meta.serial):'*';\n" ++
            "  const run=async()=>{\n" ++
            "    let sig;\n" ++
            "    if(meta.latest){const prev=latestCtl.get(key);if(prev)prev.abort();const ctl=new AbortController();latestCtl.set(key,ctl);sig=ctl.signal;}\n" ++
            "    try{\n" ++
            "      const fn=typeof WIRE!=='undefined'&&meta.wire?meta.wire.split('.').reduce((o,k)=>o&&o[k],WIRE):null;\n" ++
            "      const res=fn?await fn(wireArgs,sig):null;\n" ++
            "      const idx=mutLog.findIndex(x=>x.seq===entry.seq);if(idx>=0)mutLog.splice(idx,1);\n" ++
            "      if(mutBase){const cur=new Uint8Array(s.buf.slice(0));new Uint8Array(s.buf).set(mutBase);if(!(res&&typeof res==='object'&&typeof DECODERS!=='undefined'&&DECODERS[s.name]&&DECODERS[s.name](s,res)>0))exec(id,p);mutBase=new Uint8Array(s.buf.slice(0));new Uint8Array(s.buf).set(cur);}\n" ++
            "      _rebase(null);\n" ++
            "    }catch(err){\n" ++
            "      lastOptErr=err&&err.message?err.message:String(err);\n" ++
            "      const idx=mutLog.findIndex(x=>x.seq===entry.seq);if(idx>=0)mutLog.splice(idx,1);\n" ++
            "      _rebase(null);if(meta.onErr>=0)dispatch(meta.onErr,err);\n" ++
            "    }\n" ++
            "  };\n" ++
            "  const prevQ=serialQ.get(key)||Promise.resolve(),qP=prevQ.then(run,run);serialQ.set(key,qP);\n" ++
            "  return qP;\n}\n",
    );
}
