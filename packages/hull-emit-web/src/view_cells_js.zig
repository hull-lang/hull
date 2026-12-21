//! Declarative View Feature Scanner, Row Cell Extractor & Non-Windowed Card Grid Compiler
//! (`view_cells_js.zig`). Imported by `view_compile_js.zig`.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");
const slab_js = @import("hull_js.zig");

const df = ir_mod.dataflow;
const schema = ir_mod.schema;

pub const ViewFeatures = struct {
    has_window: bool = false,
    win_node_idx: ?u32 = null,
    win_table_idx: usize = 0,
    win_slots: u32 = 24,
    win_overscan: u32 = 4,
    win_row_height: u32 = 40,
    has_card_grid: bool = false,
    card_node_idx: ?u32 = null,
    card_table_idx: usize = 0,
    has_overlays: bool = false,
    has_when: bool = false,
    has_pressed: bool = false,
    has_disabled: bool = false,
    has_active_idx: bool = false,
    has_filter_col: bool = false,
    has_selected_col: bool = false,
    toggle_col: []const u8 = "",
    toggle_bit: u32 = 0,
    sel_bit: u32 = df.DIRTY_SELECT,
    filter_bit: u32 = 0,
};

pub const CellKind = enum { button, badge, text };
pub const CellBind = enum {
    static_text,
    toggle_cell,
    enum_col,
    arena_title,
    str_col,
    delta_num,
    num_col,
    row_slot,
};

pub const RowCell = struct {
    kind: CellKind,
    bind: CellBind,
    col_name: []const u8 = "",
    enum_idx: ?usize = null,
    prefix: []const u8 = "",
    suffix: []const u8 = "",
    static_label: []const u8 = "",
    true_label: []const u8 = "",
    false_label: []const u8 = "",
    action_id: i64 = -1,
    has_toggle_text: bool = false,
};

pub fn scanFeatures(ir: *const ir_mod.IrModule) ViewFeatures {
    var f: ViewFeatures = .{};
    for (ir.views.nodes.items, 0..) |*n, ni| {
        if (n.kind == .dialog or n.kind == .popover) f.has_overlays = true;
        if (n.kind == .when) f.has_when = true;
        if (n.kind == .each_window and !f.has_window) {
            f.has_window = true;
            f.win_node_idx = @intCast(ni);
            if (n.window) |w| {
                f.win_slots = w.slots;
                f.win_overscan = w.overscan;
                f.win_row_height = w.row_height;
                f.win_table_idx = resolveTableIndex(ir, w.source_expr);
            }
        } else if (n.kind == .each_list and !f.has_card_grid) {
            f.has_card_grid = true;
            f.card_node_idx = @intCast(ni);
            if (n.window) |w| f.card_table_idx = resolveTableIndex(ir, w.source_expr);
        }
        for (ir.views.nodeProps(n)) |pr| {
            if (std.mem.eql(u8, pr.name, "pressed")) f.has_pressed = true;
            if (std.mem.eql(u8, pr.name, "disabled")) f.has_disabled = true;
        }
    }
    if (f.win_table_idx < ir.tables.items.len) {
        const wt = &ir.tables.items[f.win_table_idx];
        if (f.win_node_idx) |wi| {
            for (ir.views.locals.items) |loc| {
                if (loc.parent_node == wi and loc.col_name.len > 0) {
                    if (wt.findColumn(loc.col_name)) |c| {
                        f.toggle_col = c.name;
                        f.toggle_bit = @as(u32, 1) << c.dirty_bit;
                        break;
                    }
                }
            }
        }
        if (f.toggle_col.len == 0) {
            for (wt.indexes.items) |ix| {
                if (ix.where_col.len > 0) {
                    if (wt.findColumn(ix.where_col)) |c| {
                        f.toggle_col = c.name;
                        f.toggle_bit = @as(u32, 1) << c.dirty_bit;
                        break;
                    }
                }
            }
        }
        if (wt.findColumn("selected")) |c| {
            f.has_selected_col = true;
            f.sel_bit = df.DIRTY_SELECT | (@as(u32, 1) << c.dirty_bit);
        }
        if (wt.findColumn("filter")) |c| {
            f.has_filter_col = true;
            f.filter_bit = @as(u32, 1) << c.dirty_bit;
        }
        f.has_active_idx = slab_js.tableHasActive(wt);
    }
    return f;
}

fn resolveTableIndex(ir: *const ir_mod.IrModule, source_expr: []const u8) usize {
    if (ir.tables.items.len == 0) return 0;
    const dot = std.mem.indexOfScalar(u8, source_expr, '.');
    const base = std.mem.trim(u8, if (dot) |d| source_expr[0..d] else source_expr, " \t");
    for (ir.views.views.items) |*v| {
        for (v.params.items) |p| {
            if (std.mem.eql(u8, p.name, base)) {
                for (ir.tables.items, 0..) |t, ti| if (std.mem.eql(u8, t.name, p.type_name)) return ti;
            }
        }
    }
    for (ir.tables.items, 0..) |t, ti| if (std.mem.eql(u8, t.name, base)) return ti;
    return 0;
}

fn parseColFromExpr(raw: []const u8) []const u8 {
    const s = std.mem.trim(u8, raw, " \t");
    if (s.len == 0) return "";
    const br = std.mem.indexOfScalar(u8, s, '[') orelse s.len;
    const head = std.mem.trim(u8, s[0..br], " \t");
    if (std.mem.lastIndexOfScalar(u8, head, '.')) |dot| return std.mem.trim(u8, head[dot + 1 ..], " \t");
    return head;
}

fn aliasCol(tbl: ?*const schema.SlabTable, col: []const u8) []const u8 {
    if (tbl) |t| {
        if (std.mem.eql(u8, col, "id") and t.findColumn("id") == null and t.findColumn("row_id") != null) return "row_id";
        if (std.mem.eql(u8, col, "latency") and t.findColumn("latency") == null and t.findColumn("latency_ms") != null) return "latency_ms";
    }
    return col;
}

fn findEnumIdx(ir: *const ir_mod.IrModule, type_name: []const u8) ?usize {
    for (ir.enums.items, 0..) |e, ei| {
        if (std.mem.eql(u8, e.name, type_name) and e.variants.items.len > 0) return ei;
    }
    return null;
}

fn isKnownStrName(col: []const u8) bool {
    const names = [_][]const u8{ "title", "owner", "name", "unit", "region", "message", "msg", "label" };
    for (names) |n| if (std.mem.eql(u8, col, n)) return true;
    return false;
}

fn findLocal(ir: *const ir_mod.IrModule, scope_idx: u32, raw_expr: []const u8) ?ir_mod.view_tree.LocalBinding {
    const name = std.mem.trim(u8, raw_expr, " \t");
    if (name.len == 0) return null;
    for (ir.views.locals.items) |loc| {
        if (loc.parent_node == scope_idx and std.mem.eql(u8, loc.name, name)) return loc;
    }
    return null;
}

pub fn extractCells(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    parent_idx: u32,
    tbl: ?*const schema.SlabTable,
    out_cells: *std.ArrayList(RowCell),
) std.mem.Allocator.Error!void {
    try extractCellsScoped(gpa, ir, parent_idx, parent_idx, tbl, out_cells);
}

fn extractCellsScoped(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    parent_idx: u32,
    scope_idx: u32,
    tbl: ?*const schema.SlabTable,
    out_cells: *std.ArrayList(RowCell),
) std.mem.Allocator.Error!void {
    var cur_opt = ir.views.nodes.items[parent_idx].first_child;
    while (cur_opt) |ci| {
        const n = &ir.views.nodes.items[ci];
        if (out_cells.items.len >= 16) break;
        switch (n.kind) {
            .stack, .grid, .section, .header, .aside => try extractCellsScoped(gpa, ir, ci, scope_idx, tbl, out_cells),
            .button, .badge, .text, .heading => {
                var cell: RowCell = .{
                    .kind = switch (n.kind) {
                        .button => .button,
                        .badge => .badge,
                        else => .text,
                    },
                    .bind = .static_text,
                };
                var act_name: []const u8 = "";
                const acts = ir.views.nodeActions(n);
                if (acts.len > 0) {
                    act_name = acts[0].action_name;
                    if (ir.findAction(act_name)) |a| cell.action_id = @intCast(a.id);
                }
                var val_raw: []const u8 = "";
                var lbl_raw: []const u8 = "";
                var pressed_raw: []const u8 = "";
                var lbl_is_str = false;
                for (ir.views.nodeProps(n)) |pr| {
                    if (std.mem.eql(u8, pr.name, "value") or std.mem.eql(u8, pr.name, "text")) {
                        if (!pr.is_string_literal) val_raw = pr.value_raw;
                    } else if (std.mem.eql(u8, pr.name, "label")) {
                        lbl_raw = pr.value_raw;
                        lbl_is_str = pr.is_string_literal;
                        if (lbl_is_str) cell.static_label = u.unquote(lbl_raw);
                    } else if (std.mem.eql(u8, pr.name, "pressed")) {
                        pressed_raw = pr.value_raw;
                    }
                }
                const parts = ir.views.nodeTextParts(n);
                var tpl_expr: []const u8 = "";
                for (parts, 0..) |pt, pi| {
                    if (pt.is_expr) {
                        tpl_expr = pt.text;
                        if (pi > 0 and !parts[pi - 1].is_expr) cell.prefix = parts[pi - 1].text;
                        if (pi + 1 < parts.len and !parts[pi + 1].is_expr) cell.suffix = parts[pi + 1].text;
                        break;
                    }
                }
                const expr_src = if (val_raw.len > 0) val_raw else if (tpl_expr.len > 0) tpl_expr else if (!lbl_is_str) lbl_raw else "";
                const expr_loc = findLocal(ir, scope_idx, expr_src);
                const pressed_loc = findLocal(ir, scope_idx, pressed_raw);
                const col = aliasCol(tbl, parseColFromExpr(expr_src));
                const has_arena = tbl != null and tbl.?.findColumn("titles") != null and tbl.?.findColumn("title_off") != null;

                if (has_arena and std.mem.indexOf(u8, expr_src, "titles[") != null) {
                    cell.bind = .arena_title;
                    cell.col_name = "titles";
                } else if ((expr_loc != null and (expr_loc.?.true_label.len > 0 or expr_loc.?.false_label.len > 0)) or pressed_raw.len > 0) {
                    cell.bind = .toggle_cell;
                    if (expr_loc) |loc| {
                        cell.col_name = loc.col_name;
                        cell.true_label = loc.true_label;
                        cell.false_label = loc.false_label;
                        cell.has_toggle_text = loc.true_label.len > 0 or loc.false_label.len > 0;
                    }
                    if (cell.col_name.len == 0) {
                        if (pressed_loc) |pl| {
                            cell.col_name = pl.col_name;
                        } else {
                            const pcol = aliasCol(tbl, parseColFromExpr(pressed_raw));
                            if (tbl != null and tbl.?.findColumn(pcol) != null) cell.col_name = pcol;
                        }
                    }
                } else if (std.mem.eql(u8, col, "delta")) {
                    cell.bind = .delta_num;
                    cell.col_name = col;
                } else if (col.len > 0) {
                    if (tbl) |t| {
                        if (t.findColumn(col)) |cspec| {
                            cell.col_name = col;
                            if (findEnumIdx(ir, cspec.type_name)) |ei| {
                                cell.bind = .enum_col;
                                cell.enum_idx = ei;
                            } else {
                                cell.bind = if (slab_js.isStringCol(cspec)) .str_col else if (cspec.kind == .string_arena) .arena_title else .num_col;
                            }
                        } else if (isKnownStrName(col)) {
                            cell.col_name = col;
                            cell.bind = .str_col;
                        } else if (std.mem.eql(u8, col, "slot") or std.mem.eql(u8, col, "id")) {
                            cell.bind = .row_slot;
                        }
                    } else if (isKnownStrName(col)) {
                        cell.col_name = col;
                        cell.bind = .str_col;
                    }
                } else if (cell.kind == .button and std.mem.eql(u8, act_name, "select_row") and has_arena) {
                    cell.bind = .arena_title;
                    cell.col_name = "titles";
                }
                try out_cells.append(gpa, cell);
            },
            else => {},
        }
        cur_opt = n.next_sibling;
    }
}

pub fn emitTemplateHtml(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cells: []const RowCell, is_card: bool) !void {
    try out.appendSlice(gpa, if (is_card) "<div class=\\\"b-card\\\">" else "<div class=\\\"b-row\\\" role=\\\"listitem\\\" style=\\\"height:'+WIN.rowH+'px\\\">");
    for (cells) |c| {
        switch (c.kind) {
            .button => {
                try out.appendSlice(gpa, "<button type=\\\"button\\\"");
                if (c.action_id >= 0) try u.appendFmt(gpa, out, " data-hull-action=\\\"{d}\\\"", .{c.action_id});
                try out.append(gpa, '>');
                if ((c.bind == .static_text or (c.bind == .toggle_cell and !c.has_toggle_text)) and c.static_label.len > 0) {
                    try appendEscTemplate(gpa, out, c.static_label);
                } else try out.append(gpa, ' ');
                try out.appendSlice(gpa, "</button>");
            },
            .badge => try out.appendSlice(gpa, "<span class=\\\"b-badge\\\"> </span>"),
            .text => {
                try out.appendSlice(gpa, "<span class=\\\"b-cell\\\">");
                if (c.bind == .static_text and c.static_label.len > 0) try appendEscTemplate(gpa, out, c.static_label) else try out.append(gpa, ' ');
                try out.appendSlice(gpa, "</span>");
            },
        }
    }
    try out.appendSlice(gpa, "</div>");
}

fn appendEscTemplate(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    const unesc = try u.unescapeSlabStr(gpa, s);
    defer gpa.free(unesc);
    for (unesc) |ch| switch (ch) {
        '\'' => try out.appendSlice(gpa, "&#39;"),
        '"' => try out.appendSlice(gpa, "&quot;"),
        '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"),
        '\r' => try out.appendSlice(gpa, "\\r"),
        '<' => try out.appendSlice(gpa, "&lt;"),
        '>' => try out.appendSlice(gpa, "&gt;"),
        '&' => try out.appendSlice(gpa, "&amp;"),
        else => try out.append(gpa, ch),
    };
}

pub fn emitCardGrid(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, f: ViewFeatures) !void {
    const ct: ?*const schema.SlabTable = if (f.card_table_idx < ir.tables.items.len) &ir.tables.items[f.card_table_idx] else null;
    var cells: std.ArrayList(RowCell) = .empty;
    defer cells.deinit(gpa);
    if (f.card_node_idx) |ci| try extractCells(gpa, ir, ci, ct, &cells);
    if (cells.items.len == 0) try cells.append(gpa, .{ .kind = .text, .bind = .row_slot });

    if (ct) |t| try u.appendFmt(gpa, out, "const cardTbl=TABLES[\"{s}\"]||s,CARD_CAP=cardTbl.cap;\n", .{t.name}) else try out.appendSlice(gpa, "const cardTbl=s,CARD_CAP=s.cap;\n");
    try out.appendSlice(
        gpa,
        "const _DELTA=new Array(201);for(let i=0;i<=200;i++){const v=i-100;_DELTA[i]=v>=0?'+'+v:String(v);}\n" ++
            "const _VALS=new Array(1000);for(let i=0;i<1000;i++)_VALS[i]=String(i);\n" ++
            "const _fmtDelta=v=>v>=-100&&v<=100?_DELTA[v+100]:(v>=0?'+'+v:String(v)),_fmtVal=v=>v>=0&&v<1000?_VALS[v]:String(v);\n" ++
            "const cardEl=new Array(CARD_CAP),cardValT=new Array(CARD_CAP),cardDeltaT=new Array(CARD_CAP),cardStatus=new Uint8Array(CARD_CAP),cardVal=new Int32Array(CARD_CAP),cardDelta=new Int16Array(CARD_CAP),dirtyCards=new Int32Array(CARD_CAP);\n" ++
            "cardVal.fill(-2147483648);cardDelta.fill(-32768);\n" ++
            "let cardHost=null,cardTpl=null,cardCount=0,dirtyCardLen=0;\n" ++
            "function markCardDirty(idx){if(idx>=0&&idx<CARD_CAP&&dirtyCardLen<CARD_CAP)dirtyCards[dirtyCardLen++]=idx;}\n" ++
            "function initCards(root){\n" ++
            "  cardHost=root.querySelector('[data-hull-list]');if(!cardHost)return;\n" ++
            "  cardHost.textContent='';cardCount=0;\n" ++
            "  cardTpl=D.createElement('template');cardTpl.innerHTML='",
    );
    try emitTemplateHtml(gpa, out, cells.items, true);
    try out.appendSlice(gpa, "';\n  _mountCards();\n}\n");

    var val_ci: ?usize = null;
    var delta_ci: ?usize = null;
    var name_ci: ?usize = null;
    var val_col: []const u8 = "";
    var name_col: []const u8 = "";
    for (cells.items, 0..) |c, ci| {
        if (c.bind == .delta_num and delta_ci == null) {
            delta_ci = ci;
        } else if (c.bind == .str_col and name_ci == null) {
            name_ci = ci;
            name_col = c.col_name;
        } else if (c.bind == .num_col and val_ci == null) {
            val_ci = ci;
            val_col = c.col_name;
        }
    }
    try out.appendSlice(gpa, "function _mountCards(){\n  if(!cardHost||!cardTpl||cardTbl.count<=cardCount)return;\n  const frag=D.createDocumentFragment();\n  for(let i=cardCount;i<cardTbl.count;i++){\n    const el=cardTpl.content.firstChild.cloneNode(true);\n");
    for (cells.items, 0..) |_, ci| {
        if (ci == 0) try out.appendSlice(gpa, "    const e0=el.firstChild") else try u.appendFmt(gpa, out, ",e{d}=e{d}.nextSibling", .{ ci, ci - 1 });
    }
    try out.appendSlice(gpa, ";\n    cardEl[i]=el;");
    if (val_ci) |vc| try u.appendFmt(gpa, out, "cardValT[i]=e{d}.firstChild;", .{vc});
    if (delta_ci) |dc| try u.appendFmt(gpa, out, "cardDeltaT[i]=e{d}.firstChild;", .{dc});
    if (name_ci) |nc| {
        if (ct != null and ct.?.findColumn(name_col) != null) {
            try u.appendFmt(gpa, out, "e{d}.firstChild.data=cardTbl.{s}[i]||'';", .{ nc, name_col });
        } else {
            try u.appendFmt(gpa, out, "if(cardTbl.{s}Str)e{d}.firstChild.data=cardTbl.{s}Str[i]||'';", .{ name_col, nc, name_col });
        }
    }
    try out.appendSlice(gpa, "_patchCard(i);frag.appendChild(el);\n  }\n  cardHost.appendChild(frag);cardCount=cardTbl.count;\n}\nfunction _patchCard(i){\n");
    if (val_ci != null and val_col.len > 0) try u.appendFmt(gpa, out, "  {{const v=cardTbl.{s}[i];if(cardValT[i]&&cardVal[i]!==v){{cardVal[i]=v;cardValT[i].data=_fmtVal(v);}}}}\n", .{val_col});
    if (delta_ci != null) try out.appendSlice(gpa, "  {const d=cardTbl.delta[i];if(cardDeltaT[i]&&cardDelta[i]!==d){cardDelta[i]=d;cardDeltaT[i].data=_fmtDelta(d);}}\n");
    if (ct != null and ct.?.findColumn("status") != null) try out.appendSlice(gpa, "  const st=cardTbl.status[i];if(cardStatus[i]!==st){cardStatus[i]=st;cardEl[i].setAttribute('data-hull-status',String(st));}\n");
    try out.appendSlice(
        gpa,
        "}\nfunction patchCards(force){\n  if(!cardHost)return;\n  if(cardTbl.count>cardCount)_mountCards();\n" ++
            "  if(dirtyCardLen>0&&!force){for(let k=0;k<dirtyCardLen;k++)_patchCard(dirtyCards[k]);dirtyCardLen=0;cardTbl.dirty0=0;return;}\n" ++
            "  if(force||cardTbl.dirty0){for(let i=0;i<cardCount;i++)_patchCard(i);dirtyCardLen=0;cardTbl.dirty0=0;}\n}\n",
    );
}
