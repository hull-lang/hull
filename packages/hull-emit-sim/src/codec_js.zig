//! Zero-Allocation Fixed-Byte Quantized Binary Delta Codec Emitter (`codec_js.zig`).
//! Computes exact packed record byte width (`SLOT_BYTES`) per `slab` SoA table in `IrModule`
//! and emits unrolled `packSlot`, `unpackSlot`, `packDirtyDelta`, and `applyDelta` functions.
//! Wire frame layout: `[tick:u32, count:u16, (slot:u16 + record[SLOT_BYTES])...]` (little-endian).
//! Pure Layer 1 module: imports ONLY `std` and `slab_ir` (ZERO `slab_sys`).

const std = @import("std");
const ir_mod = @import("hull_ir");

const schema = ir_mod.schema;

pub const DELTA_HEADER_BYTES: u32 = 6;

pub const TableCodecInfo = struct {
    name: []const u8,
    slot_bytes: u32,
    packed_col_count: u32,
    entry_bytes: u32,
    max_frame_bytes: u32,
};

pub fn appendFmt(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    comptime fmt: []const u8,
    args: anytype,
) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}

pub fn appendJsQuoted(gpa: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    try out.append(gpa, '"');
    for (text) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

pub fn isStringCol(col: *const schema.ColumnSpec) bool {
    return std.mem.eql(u8, col.type_name, "Str") or
        std.mem.eql(u8, col.type_name, "String") or
        std.mem.eql(u8, col.type_name, "str");
}

pub fn tableHasArrayCols(tbl: *const schema.SlabTable) bool {
    for (tbl.columns.items) |*c| {
        if (c.kind == .array and !isStringCol(c) and c.elem_size > 0) return true;
    }
    return false;
}

pub fn isPackedSlotCol(tbl: *const schema.SlabTable, col: *const schema.ColumnSpec) bool {
    if (col.kind == .string_arena or col.kind == .utf8_inline) return false;
    if (col.elem_type == .unit_t or col.elem_type == .arena_t or col.elem_type == .utf8_t) return false;
    if (col.elem_size == 0 or isStringCol(col) or dataViewAccess(col) == null) return false;
    return if (tableHasArrayCols(tbl)) col.kind == .array else col.kind == .scalar;
}

pub fn computeTableCodecInfo(tbl: *const schema.SlabTable) TableCodecInfo {
    var slot_bytes: u32 = 0;
    var packed_cols: u32 = 0;
    for (tbl.columns.items) |*c| {
        if (!isPackedSlotCol(tbl, c)) continue;
        slot_bytes += c.elem_size;
        packed_cols += 1;
    }
    const cap: u32 = @max(@as(u32, 1), tbl.capacity);
    const entry_bytes: u32 = 2 + slot_bytes;
    return .{
        .name = tbl.name,
        .slot_bytes = slot_bytes,
        .packed_col_count = packed_cols,
        .entry_bytes = entry_bytes,
        .max_frame_bytes = DELTA_HEADER_BYTES + cap * entry_bytes,
    };
}

pub fn computeSlotBytes(tbl: *const schema.SlabTable) u32 {
    return computeTableCodecInfo(tbl).slot_bytes;
}

const DvAccess = struct {
    get_fn: []const u8,
    set_fn: []const u8,
    little_endian: bool,
};

fn dataViewAccess(col: *const schema.ColumnSpec) ?DvAccess {
    return switch (col.elem_type) {
        .u8_t, .bool_t => .{ .get_fn = "getUint8", .set_fn = "setUint8", .little_endian = false },
        .i8_t => .{ .get_fn = "getInt8", .set_fn = "setInt8", .little_endian = false },
        .enum_t => if (col.elem_size == 2)
            .{ .get_fn = "getUint16", .set_fn = "setUint16", .little_endian = true }
        else
            .{ .get_fn = "getUint8", .set_fn = "setUint8", .little_endian = false },
        .u16_t => .{ .get_fn = "getUint16", .set_fn = "setUint16", .little_endian = true },
        .i16_t => .{ .get_fn = "getInt16", .set_fn = "setInt16", .little_endian = true },
        .u32_t => .{ .get_fn = "getUint32", .set_fn = "setUint32", .little_endian = true },
        .i32_t, .handle_t => .{ .get_fn = "getInt32", .set_fn = "setInt32", .little_endian = true },
        .f32_t => .{ .get_fn = "getFloat32", .set_fn = "setFloat32", .little_endian = true },
        .f64_t => .{ .get_fn = "getFloat64", .set_fn = "setFloat64", .little_endian = true },
        .u64_t => .{ .get_fn = "getBigUint64", .set_fn = "setBigUint64", .little_endian = true },
        .i64_t => .{ .get_fn = "getBigInt64", .set_fn = "setBigInt64", .little_endian = true },
        .unit_t, .utf8_t, .arena_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .mat4_t, .aabb_t, .f16_t, .vec2h_t, .vec3h_t, .vec4h_t => null,
    };
}

pub fn emitCodecs(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
) !void {
    const primary_slot_bytes: u32 = if (ir.tables.items.len > 0)
        computeSlotBytes(&ir.tables.items[0])
    else
        0;

    try appendFmt(
        gpa,
        out,
        "export const DELTA_HEADER_BYTES = {d};\nexport const SLOT_BYTES = {d};\n\n",
        .{ DELTA_HEADER_BYTES, primary_slot_bytes },
    );

    for (ir.tables.items) |*tbl| {
        try emitTableCodec(gpa, out, tbl);
    }

    try out.appendSlice(gpa, "export const CODECS = {\n");
    for (ir.tables.items, 0..) |*tbl, ti| {
        if (ti > 0) try out.appendSlice(gpa, ",\n");
        try appendFmt(gpa, out, "  {s}: _CODEC_{s}", .{ tbl.name, tbl.name });
    }
    try out.appendSlice(gpa, "\n};\n\n");

    try emitSharedDeltaRuntime(gpa, out);
}

fn emitTableCodec(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tbl: *const schema.SlabTable,
) !void {
    const info = computeTableCodecInfo(tbl);

    // Unrolled packSlot(slab, slot, outView, byteOffset)
    try appendFmt(gpa, out, "function _pack_{s}(slab, slot, outView, byteOffset) {{\n", .{tbl.name});
    var off: u32 = 0;
    for (tbl.columns.items) |*c| {
        if (!isPackedSlotCol(tbl, c)) continue;
        const dv = dataViewAccess(c) orelse continue;
        if (dv.little_endian) {
            try appendFmt(
                gpa,
                out,
                "  outView.{s}(byteOffset + {d}, slab.{s}[slot], true);\n",
                .{ dv.set_fn, off, c.name },
            );
        } else {
            try appendFmt(
                gpa,
                out,
                "  outView.{s}(byteOffset + {d}, slab.{s}[slot]);\n",
                .{ dv.set_fn, off, c.name },
            );
        }
        off += c.elem_size;
    }
    try appendFmt(gpa, out, "  return {d};\n}}\n", .{info.slot_bytes});

    // Unrolled unpackSlot(slab, slot, inView, byteOffset)
    try appendFmt(gpa, out, "function _unpack_{s}(slab, slot, inView, byteOffset) {{\n", .{tbl.name});
    off = 0;
    for (tbl.columns.items) |*c| {
        if (!isPackedSlotCol(tbl, c)) continue;
        const dv = dataViewAccess(c) orelse continue;
        if (dv.little_endian) {
            try appendFmt(
                gpa,
                out,
                "  slab.{s}[slot] = inView.{s}(byteOffset + {d}, true);\n",
                .{ c.name, dv.get_fn, off },
            );
        } else {
            try appendFmt(
                gpa,
                out,
                "  slab.{s}[slot] = inView.{s}(byteOffset + {d});\n",
                .{ c.name, dv.get_fn, off },
            );
        }
        off += c.elem_size;
    }
    try appendFmt(gpa, out, "  return {d};\n}}\n", .{info.slot_bytes});

    try appendFmt(
        gpa,
        out,
        "const _CODEC_{s} = Object.freeze({{ name: ",
        .{tbl.name},
    );
    try appendJsQuoted(gpa, out, tbl.name);
    try appendFmt(
        gpa,
        out,
        ", SLOT_BYTES: {d}, HEADER_BYTES: {d}, ENTRY_BYTES: {d}, MAX_FRAME_BYTES: {d}, packSlot: _pack_{s}, unpackSlot: _unpack_{s} }});\n\n",
        .{ info.slot_bytes, DELTA_HEADER_BYTES, info.entry_bytes, info.max_frame_bytes, tbl.name, tbl.name },
    );
}

fn emitSharedDeltaRuntime(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(
        gpa,
        "function _toView(buf) {\n" ++
            "  if (buf instanceof DataView) return buf;\n" ++
            "  if (ArrayBuffer.isView(buf)) return new DataView(buf.buffer, buf.byteOffset, buf.byteLength);\n" ++
            "  return new DataView(buf);\n" ++
            "}\n\n" ++
            "export function markDirty(slab, slot) {\n" ++
            "  const s = slot >>> 0;\n" ++
            "  if (s < slab.cap) slab.dirty[s >>> 5] |= (1 << (s & 31)) >>> 0;\n" ++
            "}\n\n" ++
            "export function markAllDirty(slab, count = slab.count) {\n" ++
            "  const n = Math.min(count >>> 0, slab.cap);\n" ++
            "  for (let i = 0; i < n; i++) slab.dirty[i >>> 5] |= (1 << (i & 31)) >>> 0;\n" ++
            "}\n\n" ++
            "export function clearDirty(slab) {\n" ++
            "  slab.dirty.fill(0);\n" ++
            "}\n\n" ++
            "export function packSlot(slab, slot, outView, byteOffset = 0) {\n" ++
            "  return slab._codec.packSlot(slab, slot, outView, byteOffset);\n" ++
            "}\n\n" ++
            "export function unpackSlot(slab, slot, inView, byteOffset = 0) {\n" ++
            "  return slab._codec.unpackSlot(slab, slot, inView, byteOffset);\n" ++
            "}\n\n" ++
            "export function packDirtyDelta(slab, outBuf, tick, clear = true) {\n" ++
            "  const codec = slab._codec;\n" ++
            "  const slotBytes = codec.SLOT_BYTES;\n" ++
            "  let outBytes, dv;\n" ++
            "  if (outBuf == null || outBuf === slab._deltaBuf) {\n" ++
            "    outBytes = slab._deltaBuf;\n" ++
            "    dv = slab._deltaView;\n" ++
            "  } else if (outBuf instanceof Uint8Array) {\n" ++
            "    outBytes = outBuf;\n" ++
            "    dv = new DataView(outBuf.buffer, outBuf.byteOffset, outBuf.byteLength);\n" ++
            "  } else if (outBuf instanceof ArrayBuffer) {\n" ++
            "    outBytes = new Uint8Array(outBuf);\n" ++
            "    dv = new DataView(outBuf);\n" ++
            "  } else {\n" ++
            "    dv = _toView(outBuf);\n" ++
            "    outBytes = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);\n" ++
            "  }\n" ++
            "  const dirty = slab.dirty;\n" ++
            "  const cap = slab.cap;\n" ++
            "  let off = DELTA_HEADER_BYTES;\n" ++
            "  let count = 0;\n" ++
            "  for (let w = 0; w < dirty.length; w++) {\n" ++
            "    let mask = dirty[w] >>> 0;\n" ++
            "    if (mask === 0) continue;\n" ++
            "    const base = w << 5;\n" ++
            "    while (mask !== 0) {\n" ++
            "      const lsb = mask & -mask;\n" ++
            "      const bit = 31 - Math.clz32(lsb);\n" ++
            "      const slot = base + bit;\n" ++
            "      if (slot < cap) {\n" ++
            "        dv.setUint16(off, slot, true);\n" ++
            "        off += 2;\n" ++
            "        codec.packSlot(slab, slot, dv, off);\n" ++
            "        off += slotBytes;\n" ++
            "        count++;\n" ++
            "      }\n" ++
            "      mask = (mask ^ lsb) >>> 0;\n" ++
            "    }\n" ++
            "    if (clear) dirty[w] = 0;\n" ++
            "  }\n" ++
            "  const frameTick = (tick !== undefined ? tick : (slab._sim ? slab._sim.tick : 0)) >>> 0;\n" ++
            "  dv.setUint32(0, frameTick, true);\n" ++
            "  dv.setUint16(4, count, true);\n" ++
            "  slab.lastDeltaBytes = off;\n" ++
            "  return outBytes.subarray(0, off);\n" ++
            "}\n\n" ++
            "export function applyDelta(slab, frameBytes) {\n" ++
            "  const dv = _toView(frameBytes);\n" ++
            "  if (dv.byteLength < DELTA_HEADER_BYTES) return 0;\n" ++
            "  const codec = slab._codec;\n" ++
            "  const slotBytes = codec.SLOT_BYTES;\n" ++
            "  const entryBytes = 2 + slotBytes;\n" ++
            "  const tick = dv.getUint32(0, true);\n" ++
            "  const count = dv.getUint16(4, true);\n" ++
            "  if (DELTA_HEADER_BYTES + count * entryBytes > dv.byteLength) {\n" ++
            "    throw new RangeError('hull-sim: truncated delta frame');\n" ++
            "  }\n" ++
            "  let off = DELTA_HEADER_BYTES;\n" ++
            "  let maxSlot = slab.count;\n" ++
            "  for (let i = 0; i < count; i++) {\n" ++
            "    const slot = dv.getUint16(off, true);\n" ++
            "    off += 2;\n" ++
            "    if (slot < slab.cap) {\n" ++
            "      codec.unpackSlot(slab, slot, dv, off);\n" ++
            "      if (slot + 1 > maxSlot) maxSlot = slot + 1;\n" ++
            "    }\n" ++
            "    off += slotBytes;\n" ++
            "  }\n" ++
            "  slab.count = maxSlot;\n" ++
            "  slab.lastDeltaTick = tick;\n" ++
            "  return count;\n" ++
            "}\n\n" ++
            "export function deltaTick(frameBytes) {\n" ++
            "  return _toView(frameBytes).getUint32(0, true);\n" ++
            "}\n\n" ++
            "export function deltaCount(frameBytes) {\n" ++
            "  return _toView(frameBytes).getUint16(4, true);\n" ++
            "}\n\n",
    );
}
