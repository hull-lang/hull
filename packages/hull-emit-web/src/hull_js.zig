//! IR-driven Flat `ArrayBuffer` SoA Slab Emitter (`slab_js.zig`).
//! Emits aligned TypedArray columns, JS `Str` string pools, `meta`, `order`, `gen`,
//! conditional `activeIdx`/`sortScratch`/`lruTouch`, tree-shaken `allocSlot`/`touchSlot`,
//! zero-object `ingestSoA()`, `ingest()`, HMR `exportSlab()`/`restoreSlab()`, and OPFS `persist`.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");
const wasm_simd = @import("wasm_simd_js.zig");

const schema = ir_mod.schema;
const df = ir_mod.dataflow;

pub const SlabEmitInfo = struct {
    sig_hex: [16]u8,
    primary_hull_bytes: u32,
    has_persist: bool,
    has_ring: bool,
    has_lru: bool,
    has_rows: bool,
    has_str_arena: bool,
    has_str_cols: bool,
    has_derived: bool,
};

pub fn isStringCol(col: *const schema.ColumnSpec) bool {
    return std.mem.eql(u8, col.type_name, "Str") or
        std.mem.eql(u8, col.type_name, "String") or
        std.mem.eql(u8, col.type_name, "str");
}

pub fn tableHasRows(tbl: *const schema.SlabTable) bool {
    if (tbl.capacity > 1 or tbl.indexes.items.len > 0) return true;
    for (tbl.columns.items) |c| if (c.kind != .scalar) return true;
    return false;
}

pub fn tableHasActive(tbl: *const schema.SlabTable) bool {
    for (tbl.indexes.items) |ix| if (ix.where_col.len > 0) return true;
    return false;
}

pub fn tableHasOrder(tbl: *const schema.SlabTable) bool {
    for (tbl.indexes.items) |ix| if (ix.order_col.len > 0) return true;
    return false;
}

pub fn computeSlabSig(gpa: std.mem.Allocator, ir: *const ir_mod.IrModule) ![16]u8 {
    var sig_buf: std.ArrayList(u8) = .empty;
    defer sig_buf.deinit(gpa);
    for (ir.tables.items) |tbl| {
        try u.appendFmt(gpa, &sig_buf, "T:{s}:{d}:{d}:{d};", .{
            tbl.name, tbl.capacity, @intFromEnum(tbl.policy), @intFromBool(tbl.persist),
        });
        for (tbl.columns.items) |c| {
            try u.appendFmt(gpa, &sig_buf, "C:{s}:{d}:{d}:{d}:{d};", .{
                c.name, @intFromEnum(c.kind), @intFromEnum(c.elem_type), c.len, @intFromBool(c.is_optional),
            });
        }
        for (tbl.derived.items) |d| {
            try u.appendFmt(gpa, &sig_buf, "D:{s}:{s};", .{ d.name, d.type_name });
        }
    }
    return u.blake3Hex16(sig_buf.items);
}

fn colTypedArray(col: *const schema.ColumnSpec) struct { js_type: []const u8, elem_sz: u32, count: u32 } {
    if (col.kind == .string_arena or col.kind == .utf8_inline) {
        return .{ .js_type = "Uint8Array", .elem_sz = 1, .count = @max(@as(u32, 64), col.len) };
    }
    const len: u32 = if (col.kind == .array) @max(@as(u32, 1), col.len) else 1;
    if (col.is_optional and len == 1) return .{ .js_type = "Int32Array", .elem_sz = 4, .count = 1 };
    return switch (col.elem_type) {
        .u8_t, .bool_t, .enum_t, .utf8_t, .arena_t => .{ .js_type = "Uint8Array", .elem_sz = 1, .count = len },
        .i8_t => .{ .js_type = "Int8Array", .elem_sz = 1, .count = len },
        .u16_t, .f16_t => .{ .js_type = "Uint16Array", .elem_sz = 2, .count = len },
        .vec2h_t => .{ .js_type = "Uint16Array", .elem_sz = 2, .count = len *| 2 },
        .vec3h_t, .vec4h_t => .{ .js_type = "Uint16Array", .elem_sz = 2, .count = len *| 4 },
        .i16_t => .{ .js_type = "Int16Array", .elem_sz = 2, .count = len },
        .u32_t => .{ .js_type = "Uint32Array", .elem_sz = 4, .count = len },
        .i32_t, .handle_t => .{ .js_type = "Int32Array", .elem_sz = 4, .count = len },
        .f32_t => .{ .js_type = "Float32Array", .elem_sz = 4, .count = len },
        .vec2_t => .{ .js_type = "Float32Array", .elem_sz = 4, .count = len *| 2 },
        .vec3_t, .vec4_t, .quat_t => .{ .js_type = "Float32Array", .elem_sz = 4, .count = len *| 4 },
        .aabb_t => .{ .js_type = "Float32Array", .elem_sz = 4, .count = len *| 8 },
        .mat4_t => .{ .js_type = "Float32Array", .elem_sz = 4, .count = len *| 16 },
        .f64_t => .{ .js_type = "Float64Array", .elem_sz = 8, .count = len },
        .u64_t => .{ .js_type = "BigUint64Array", .elem_sz = 8, .count = len },
        .i64_t => .{ .js_type = "BigInt64Array", .elem_sz = 8, .count = len },
        .unit_t => .{ .js_type = "Uint8Array", .elem_sz = 1, .count = 1 },
    };
}

fn derivedTypedArray(d: *const schema.DerivedSpec) struct { js_type: []const u8, elem_sz: u32 } {
    if (std.mem.eql(u8, d.type_name, "i32")) return .{ .js_type = "Int32Array", .elem_sz = 4 };
    if (std.mem.eql(u8, d.type_name, "f64")) return .{ .js_type = "Float64Array", .elem_sz = 8 };
    if (std.mem.eql(u8, d.type_name, "f32")) return .{ .js_type = "Float32Array", .elem_sz = 4 };
    if (std.mem.eql(u8, d.type_name, "u16")) return .{ .js_type = "Uint16Array", .elem_sz = 2 };
    return .{ .js_type = "Uint32Array", .elem_sz = 4 };
}

fn needsDirtyConsts(ir: *const ir_mod.IrModule, info: *const SlabEmitInfo) bool {
    if (info.has_rows or info.has_derived) return true;
    if (ir.wires.items.len > 0 or ir.queries.items.len > 0 or ir.streams.items.len > 0) return true;
    for (ir.actions.items) |a| if (a.swap_op != null or a.touches_order) return true;
    for (ir.views.nodes.items) |n| if (n.kind == .each_window) return true;
    return false;
}

pub fn emitSlabs(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    sig_hex: [16]u8,
    has_sort: bool,
) !SlabEmitInfo {
    var info: SlabEmitInfo = .{
        .sig_hex = sig_hex, .primary_hull_bytes = 64, .has_persist = false, .has_ring = false,
        .has_lru = false, .has_rows = false, .has_str_arena = false, .has_str_cols = false, .has_derived = false,
    };
    for (ir.tables.items) |*tbl| {
        if (tbl.persist) info.has_persist = true;
        if (tbl.policy == .ring) info.has_ring = true;
        if (tbl.policy == .lru) info.has_lru = true;
        if (tableHasRows(tbl)) info.has_rows = true;
        if (tbl.derived.items.len > 0 or tableHasActive(tbl)) info.has_derived = true;
        for (tbl.columns.items) |c| {
            if (c.kind == .string_arena or c.kind == .utf8_inline) info.has_str_arena = true;
            if (isStringCol(&c)) info.has_str_cols = true;
        }
    }
    for (ir.actions.items) |a| if (a.touches_order) {
        info.has_rows = true;
    };

    try u.appendFmt(gpa, out, "const SIG=\"{s}\",G=globalThis,D=G.document,_u8=b=>new Uint8Array(b),_q=(r,q)=>[...r.querySelectorAll(q)],_id=x=>D&&_q(D,'#'+x)[0]", .{sig_hex});
    if (needsDirtyConsts(ir, &info)) {
        try u.appendFmt(
            gpa,
            out,
            ",DIRTY_COUNTS={d},DIRTY_SELECT={d},DIRTY_WINDOW={d},DIRTY_ORDER={d},DIRTY_FILTER={d}",
            .{ df.DIRTY_COUNTS, df.DIRTY_SELECT, df.DIRTY_WINDOW_RANGE, df.DIRTY_ROW_ORDER, df.DIRTY_FILTER },
        );
    }

    const primary_name: []const u8 = if (ir.tables.items.len > 0) ir.tables.items[0].name else "State";
    const primary_cap: u32 = if (ir.tables.items.len > 0) @max(@as(u32, 1), ir.tables.items[0].capacity) else 1;

    try out.appendSlice(gpa, ",BITS={");
    if (ir.tables.items.len > 0) {
        const pt = &ir.tables.items[0];
        var first = true;
        for (pt.columns.items) |c| {
            if (!first) try out.append(gpa, ',');
            first = false;
            try u.appendFmt(gpa, out, "{s}:{d}", .{ c.name, @as(u32, 1) << c.dirty_bit });
        }
        for (pt.derived.items) |d| {
            if (!first) try out.append(gpa, ',');
            first = false;
            try u.appendFmt(gpa, out, "{s}:{d}", .{ d.name, df.DIRTY_COUNTS });
        }
    }

    if (ir.tables.items.len == 0) {
        try out.appendSlice(
            gpa,
            "};\nconst buf=new ArrayBuffer(64),_m=new Uint32Array(buf,0,8),s={name:\"State\",cap:1,buf,meta:_m,get count(){return _m[0]},set count(v){_m[0]=v},get state_rev(){return _m[1]},set state_rev(v){_m[1]=v},get dirty0(){return _m[2]},set dirty0(v){_m[2]=v}},TABLES={State:s},CAP=1;\n",
        );
    } else if (ir.tables.items.len == 1 and !info.has_rows) {
        try out.appendSlice(gpa, "};\n");
        info.primary_hull_bytes = try emitTableSlab(gpa, out, &ir.tables.items[0], has_sort, true);
    } else {
        try out.appendSlice(gpa, "},TABLES={};\n");
        _ = try wasm_simd.emitWasmSimdPrelude(gpa, out, ir);
        for (ir.tables.items, 0..) |*tbl, ti| {
            const total_bytes = try emitTableSlab(gpa, out, tbl, has_sort, false);
            if (ti == 0) info.primary_hull_bytes = total_bytes;
        }
        try u.appendFmt(gpa, out, "const s=TABLES[\"{s}\"],CAP={d},buf=s.buf;\n", .{ primary_name, primary_cap });
    }

    if (info.has_rows) {
        try emitRowHelpers(gpa, out, &info);
    }

    if (ir.tables.items.len <= 1 and !info.has_rows) {
        try u.appendFmt(
            gpa,
            out,
            "const _bs=_u8(buf),exportSlab=()=>({{sig:SIG,tables:{{[s.name]:buf.slice(0)}}}}),restoreSlab=x=>{{const b=x?.sig===SIG&&x.tables?.[s.name];return b?.byteLength==={d}?(_bs.set(_u8(b)),!0):!1;}};\n",
            .{info.primary_hull_bytes},
        );
    } else if (ir.tables.items.len <= 1) {
        try out.appendSlice(
            gpa,
            "const _bs=_u8(buf),exportSlab=()=>({sig:SIG,tables:{[s.name]:buf.slice(0)}}),restoreSlab=x=>{const b=x?.sig===SIG&&x.tables?.[s.name];return b?.byteLength===buf.byteLength?(_bs.set(_u8(b)),s._ordId=0,s._keyMap=null,!0):!1;};\n",
        );
    } else {
        try out.appendSlice(
            gpa,
            "const _bs=_u8(buf),exportSlab=()=>{const o={};for(const k in TABLES)o[k]=TABLES[k].buf.slice(0);return{sig:SIG,tables:o};},restoreSlab=x=>{if(x?.sig!==SIG)return!1;for(const k in x.tables){const t=TABLES[k],b=x.tables[k];if(t&&b?.byteLength===t.buf.byteLength){_u8(t.buf).set(_u8(b));t._ordId=0;t._keyMap=null;}}return!0;};\n",
        );
    }
    if (ir.tables.items.len > 1 or info.has_str_cols) {
        try out.appendSlice(
            gpa,
            "const _snap=()=>{const o={};for(const k in TABLES){const t=TABLES[k],sc={};if(t._sCols)for(const c of t._sCols)sc[c]=t[c].slice();o[k]={b:_u8(t.buf).slice(),s:sc,ao:t._arenaOff|0,oi:t._ordId|0,as:t._activeStale|0};}return o;}," ++
                "_rest=sn=>{for(const k in sn){const t=TABLES[k],x=sn[k];if(!t)continue;_u8(t.buf).set(x.b);if(t._sCols)for(const c of t._sCols){const d=t[c],q=x.s[c];d.length=q.length;for(let i=0;i<q.length;i++)d[i]=q[i];}t._arenaOff=x.ao;t._ordId=x.oi;t._activeStale=x.as;t._keyMap=null;}};\n",
        );
    }

    if (info.has_persist) {
        try out.appendSlice(
            gpa,
            "const PERSIST_KEY='slab:'+SIG;\n" ++
                "async function savePersist(){try{const dir=await navigator?.storage?.getDirectory?.();if(!dir)return!1;for(const k in TABLES){if(!TABLES[k].persist)continue;const fh=await dir.getFileHandle(PERSIST_KEY+'_'+k+'.bin',{create:!0}),w=await fh.createWritable();await w.write(_u8(TABLES[k].buf));await w.close();}return!0;}catch{return!1;}}\n" ++
                "async function loadPersist(){try{const dir=await navigator?.storage?.getDirectory?.();if(!dir)return!1;for(const k in TABLES){if(!TABLES[k].persist)continue;const fh=await dir.getFileHandle(PERSIST_KEY+'_'+k+'.bin'),ab=await(await fh.getFile()).arrayBuffer();if(ab.byteLength===TABLES[k].buf.byteLength)_u8(TABLES[k].buf).set(_u8(ab));}return!0;}catch{return!1;}}\n",
        );
    }

    if (info.has_rows) {
        try out.appendSlice(
            gpa,
            "const _sp=_id('__hull');if(_sp)try{const d=JSON.parse(_sp.textContent||'{}');if(d.count!=null)s.count=d.count;if(d.state_rev!=null)s.state_rev=d.state_rev;if(d.order&&s.order){s.order.set(d.order);s._ordId=0;}if(d.gen&&s.gen)s.gen.set(d.gen);for(const k in d.fields)if(s[k]){const v=d.fields[k];if(Array.isArray(v)&&ArrayBuffer.isView(s[k]))s[k].set(v);else s[k][0]=v;}}catch{}\n",
        );
    } else {
        try out.appendSlice(
            gpa,
            "try{const d=JSON.parse(_id('__hull')?.textContent);_m[0]=d.count|0;_m[1]=d.state_rev|0;for(const k in d.fields)s[k]&&(s[k][0]=d.fields[k]);}catch{}\n",
        );
    }
    return info;
}

fn emitRowHelpers(gpa: std.mem.Allocator, out: *std.ArrayList(u8), info: *const SlabEmitInfo) !void {
    try out.appendSlice(gpa, "function allocSlot(t){");
    if (info.has_ring) {
        try out.appendSlice(
            gpa,
            "if(t.policy===1){const sl=t.meta[4]&t.meta[5];t.meta[4]=(t.meta[4]+1)>>>0;if(t.count<t.cap){if(sl!==t.count)t._ordId=0;t.order[t.count]=sl;t.count++;}t.gen[sl]=(t.gen[sl]+1)&0xffff;return sl;}",
        );
    }
    try out.appendSlice(gpa, "if(t.count<t.cap){const sl=t.count++;t.order[sl]=sl;t.gen[sl]=(t.gen[sl]+1)&0xffff;");
    if (info.has_lru) try out.appendSlice(gpa, "if(t.lruTouch){t.meta[6]=(t.meta[6]+1)>>>0;t.lruTouch[sl]=t.meta[6];}");
    try out.appendSlice(gpa, "return sl;}");
    if (info.has_lru) {
        try out.appendSlice(
            gpa,
            "if(t.policy===2&&t.lruTouch){let v=0,b=0xffffffff;for(let i=0;i<t.cap;i++){const ts=t.lruTouch[i];if(ts<b){b=ts;v=i;}}t.meta[6]=(t.meta[6]+1)>>>0;t.lruTouch[v]=t.meta[6];t.gen[v]=(t.gen[v]+1)&0xffff;return v;}",
        );
    }
    try out.appendSlice(gpa, "return -1;}\n");
    if (info.has_lru) try out.appendSlice(gpa, "function touchSlot(t,sl){if(t.lruTouch&&sl>=0&&sl<t.cap){t.meta[6]=(t.meta[6]+1)>>>0;t.lruTouch[sl]=t.meta[6];}}\n");
    if (info.has_str_arena) try out.appendSlice(gpa, "const _enc=typeof TextEncoder!=='undefined'?new TextEncoder():null;\n");

    try out.appendSlice(
        gpa,
        "function ingest(t,rows){if(!t||!Array.isArray(rows))return 0;let n=0;for(let i=0;i<rows.length;i++){const r=rows[i];if(!r||typeof r!=='object')continue;const sl=allocSlot(t);if(sl<0)break;for(let k=0;k<t._arrCols.length;k++){const cn=t._arrCols[k],v=r[cn];if(v!=null){const num=+v;if(Number.isFinite(num))t[cn][sl]=num;}}for(let k=0;k<t._strCols.length;k++){const cn=t._strCols[k],v=r[cn];if(v!=null)t[cn][sl]=''+v;}",
    );
    if (info.has_str_arena) {
        try out.appendSlice(
            gpa,
            "if(t._strCol&&r.title!=null&&_enc&&t.title_off&&t.title_len){const b=_enc.encode((''+r.title).slice(0,256)),a=t[t._strCol],off=t._arenaOff;if(off+b.length<=a.length){a.set(b,off);t.title_off[sl]=off;t.title_len[sl]=b.length;t._arenaOff=off+b.length;}}",
        );
    }
    try out.appendSlice(gpa, "n++;}t._keyMap=null;t.dirty0|=DIRTY_COUNTS|DIRTY_ORDER|DIRTY_WINDOW;t.state_rev++;");
    if (info.has_derived) try out.appendSlice(gpa, "syncDerived(t,t.dirty0);");
    try out.appendSlice(
        gpa,
        "return n;}\n" ++
            "function ingestSoA(t,cols,n){if(!t)return 0;let len=n!=null?n:0;if(!len&&cols&&typeof cols==='object')for(const k in cols){const v=cols[k];if(v&&v.length){len=v.length;break;}}len=Math.min(len,t.cap);const ord=t.order,gen=t.gen;if(t.count===0){for(let i=0;i<len;i++)ord[i]=i;gen.fill(1,0,len);}else{for(let i=0;i<len;i++){ord[i]=i;gen[i]=(gen[i]+1)&0xffff;}}t.count=len;t._ordId=1;t._keyMap=null;if(cols&&typeof cols==='object')for(const k in cols){const v=cols[k];if(!v||v===t[k])continue;if(ArrayBuffer.isView(t[k]))t[k].set(ArrayBuffer.isView(v)?(v.length>len?v.subarray(0,len):v):(v.length>len?v.slice(0,len):v));else if(Array.isArray(t[k])){const dst=t[k];for(let i=0;i<len;i++){const x=v[i];dst[i]=typeof x==='string'?x:(x!=null?''+x:'');}}else if(Array.isArray(v))t[k.endsWith('Str')?k:k+'Str']=v;}t.dirty0|=DIRTY_COUNTS|DIRTY_ORDER|DIRTY_WINDOW;if(t.activeIdx&&(!t.filter||t.filter[0]===0))t._activeStale=1;t.state_rev++;",
    );
    if (info.has_derived) try out.appendSlice(gpa, "syncDerived(t,t.dirty0);");
    try out.appendSlice(gpa, "return len;}\n");
}

fn emitTableSlab(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl: *const schema.SlabTable, any_sort: bool, inline_single: bool) !u32 {
    const cap: u32 = @max(@as(u32, 1), tbl.capacity);
    const has_rows = tableHasRows(tbl);
    const has_act = tableHasActive(tbl);
    const has_ord = tableHasOrder(tbl) or (any_sort and has_rows);
    var cur: u32 = 32;

    const ColOff = struct { off: u32, js_type: []const u8, count: u32, is_str: bool };
    var col_offs = try gpa.alloc(ColOff, tbl.columns.items.len);
    defer gpa.free(col_offs);
    var der_offs = try gpa.alloc(ColOff, tbl.derived.items.len);
    defer gpa.free(der_offs);

    for (tbl.columns.items, 0..) |*c, ci| {
        if (isStringCol(c)) col_offs[ci] = .{ .off = 0, .js_type = "", .count = if (c.kind == .array) @max(@as(u32, 1), c.len) else 1, .is_str = true };
    }
    for ([_]u32{ 8, 4, 2, 1 }) |al| {
        for (tbl.columns.items, 0..) |*c, ci| {
            if (isStringCol(c)) continue;
            const ci_info = colTypedArray(c);
            if (ci_info.elem_sz != al) continue;
            cur = u.alignUp(cur, @max(al, c.alignment));
            col_offs[ci] = .{ .off = cur, .js_type = ci_info.js_type, .count = ci_info.count, .is_str = false };
            cur += ci_info.count * al;
        }
        for (tbl.derived.items, 0..) |*d, di| {
            const di_info = derivedTypedArray(d);
            if (di_info.elem_sz != al) continue;
            cur = u.alignUp(cur, al);
            der_offs[di] = .{ .off = cur, .js_type = di_info.js_type, .count = 1, .is_str = false };
            cur += al;
        }
    }

    const use_wasm = wasm_simd.tableUsesWasmSimd(tbl);
    const idx_wide = cap > 65535 or use_wasm;
    const idx_sz: u32 = if (idx_wide) 4 else 2;
    const idx_arr: []const u8 = if (idx_wide) "Uint32Array" else "Uint16Array";
    var order_off: u32 = 0;
    var gen_off: u32 = 0;
    var active_off: u32 = 0;
    var scratch_off: u32 = 0;
    var lru_off: u32 = 0;
    if (has_rows) {
        cur = u.alignUp(cur, idx_sz);
        order_off = cur;
        cur += cap * idx_sz;
        if (has_act) {
            cur = u.alignUp(cur, idx_sz);
            active_off = cur;
            cur += cap * idx_sz;
        }
        if (has_ord) {
            cur = u.alignUp(cur, idx_sz);
            scratch_off = cur;
            cur += cap * idx_sz;
        }
        if (tbl.policy == .lru) {
            cur = u.alignUp(cur, 4);
            lru_off = cur;
            cur += cap * 4;
        }
        cur = u.alignUp(cur, 2);
        gen_off = cur;
        cur += cap * 2;
    }

    const total = u.alignUp(@max(cur, 64), 8);
    const mask_val: u32 = if (tbl.policy == .ring and (cap & (cap - 1)) == 0) cap - 1 else cap;
    var has_opt_init = false;
    for (tbl.columns.items) |c| if (c.is_optional and c.kind == .scalar) {
        has_opt_init = true;
    };

    const buf_var: []const u8 = if (inline_single) "buf" else "b";
    const m_var: []const u8 = if (inline_single) "_m" else "m";
    if (inline_single) {
        try u.appendFmt(gpa, out, "const buf=new ArrayBuffer({d}),_m=new Uint32Array(buf,0,8),s={{name:\"{s}\",cap:1,buf,meta:_m,", .{ total, tbl.name });
    } else {
        if (use_wasm) {
            try wasm_simd.emitWasmTableAlloc(gpa, out, tbl.name, total);
        } else {
            try u.appendFmt(gpa, out, "TABLES[\"{s}\"]=(()=>{{const b=new ArrayBuffer({d}),m=new Uint32Array(b,0,8);", .{ tbl.name, total });
        }
        if (tbl.policy == .ring) try u.appendFmt(gpa, out, "m[5]={d};", .{mask_val});
        try u.appendFmt(gpa, out, "{s}{{name:\"{s}\",cap:{d},buf:b,meta:m,", .{ if (has_opt_init) "const t=" else "return", tbl.name, cap });
    }
    try u.appendFmt(
        gpa,
        out,
        "get count(){{return {s}[0]}},set count(v){{{s}[0]=v}},get state_rev(){{return {s}[1]}},set state_rev(v){{{s}[1]=v}},get dirty0(){{return {s}[2]}},set dirty0(v){{{s}[2]=v}}",
        .{ m_var, m_var, m_var, m_var, m_var, m_var },
    );
    if (has_rows) {
        try u.appendFmt(
            gpa,
            out,
            ",policy:{d},persist:{s},_arenaOff:0,_activeStale:0,_ordId:1,get head(){{return m[4]}},set head(v){{m[4]=v}},order:new {s}(b,{d},{d}),gen:new Uint16Array(b,{d},{d})",
            .{ @intFromEnum(tbl.policy), if (tbl.persist) "true" else "false", idx_arr, order_off, cap, gen_off, cap },
        );
        if (has_act) try u.appendFmt(gpa, out, ",activeIdx:new {s}(b,{d},{d})", .{ idx_arr, active_off, cap });
        if (has_ord) try u.appendFmt(gpa, out, ",sortScratch:new {s}(b,{d},{d})", .{ idx_arr, scratch_off, cap });
        if (tbl.policy == .lru) try u.appendFmt(gpa, out, ",lruTouch:new Uint32Array(b,{d},{d})", .{ lru_off, cap });
    } else if (tbl.persist) try out.appendSlice(gpa, ",persist:true");
    for (tbl.columns.items, 0..) |c, ci| {
        const co = col_offs[ci];
        if (co.is_str) {
            if (c.kind == .array) try u.appendFmt(gpa, out, ",{s}:new Array({d}).fill('')", .{ c.name, co.count }) else try u.appendFmt(gpa, out, ",{s}:['']", .{c.name});
        } else {
            try u.appendFmt(gpa, out, ",{s}:new {s}({s},{d},{d})", .{ c.name, co.js_type, buf_var, co.off, co.count });
        }
    }
    for (tbl.derived.items, 0..) |d, di| {
        const dd = der_offs[di];
        try u.appendFmt(gpa, out, ",{s}:new {s}({s},{d},1)", .{ d.name, dd.js_type, buf_var, dd.off });
    }
    var has_any_str = false;
    for (tbl.columns.items) |*c| if (isStringCol(c)) { has_any_str = true; break; };
    if (has_any_str) {
        try out.appendSlice(gpa, ",_sCols:[");
        var fs = true;
        for (tbl.columns.items) |*c| {
            if (!isStringCol(c)) continue;
            if (!fs) try out.append(gpa, ',');
            fs = false;
            try u.appendJsQuoted(gpa, out, c.name);
        }
        try out.append(gpa, ']');
    }
    if (has_rows) {
        try out.appendSlice(gpa, ",_arrCols:[");
        var first_arr = true;
        var str_col: []const u8 = "";
        for (tbl.columns.items) |*c| {
            if (c.kind == .array and !isStringCol(c)) {
                if (!first_arr) try out.append(gpa, ',');
                first_arr = false;
                try u.appendJsQuoted(gpa, out, c.name);
            } else if (c.kind == .string_arena and str_col.len == 0) str_col = c.name;
        }
        try out.appendSlice(gpa, "],_strCols:[");
        var first_str = true;
        for (tbl.columns.items) |*c| {
            if (c.kind == .array and isStringCol(c)) {
                if (!first_str) try out.append(gpa, ',');
                first_str = false;
                try u.appendJsQuoted(gpa, out, c.name);
            }
        }
        try out.appendSlice(gpa, "],_strCol:");
        try u.appendJsQuoted(gpa, out, str_col);
        if (use_wasm) try wasm_simd.emitWasmTableProps(gpa, out, tbl, col_offs, order_off, gen_off, active_off, has_act, scratch_off, has_ord);
    }
    if (inline_single) {
        try u.appendFmt(gpa, out, "}},TABLES={{{s}:s}};\n", .{tbl.name});
        if (has_opt_init) {
            for (tbl.columns.items) |c| if (c.is_optional and c.kind == .scalar) try u.appendFmt(gpa, out, "s.{s}[0]=-1;", .{c.name});
            try out.append(gpa, '\n');
        }
    } else {
        try out.appendSlice(gpa, "};");
        if (has_opt_init) {
            for (tbl.columns.items) |c| if (c.is_optional and c.kind == .scalar) try u.appendFmt(gpa, out, "t.{s}[0]=-1;", .{c.name});
            try out.appendSlice(gpa, "return t;");
        }
        try out.appendSlice(gpa, "})();\n");
    }
    return total;
}
