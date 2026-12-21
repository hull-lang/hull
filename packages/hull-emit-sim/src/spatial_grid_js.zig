//! Zero-Allocation 2D Spatial Hash / AOI Culling & Directional Cone Grid Emitter (`spatial_grid_js.zig`).
//! Emits a flat-TypedArray 2D spatial hash grid (`createSpatialGrid`) into `sim.mjs` ONLY when
//! at least one `slab` table contains numeric `x` and `y` spatial columns (tree-shaken to 0 bytes otherwise).
//! Pure Layer 1 module: imports ONLY `std`, `slab_ir`, and `codec_js`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const codec_js = @import("codec_js.zig");

const schema = ir_mod.schema;
const appendFmt = codec_js.appendFmt;

fn isNumericSpatialCol(col: *const schema.ColumnSpec) bool {
    if (col.kind == .string_arena or col.kind == .utf8_inline) return false;
    if (col.elem_type == .unit_t or col.elem_type == .arena_t or col.elem_type == .utf8_t) return false;
    if (col.elem_size == 0 or codec_js.isStringCol(col)) return false;
    return true;
}

pub fn tableHasSpatialCols(tbl: *const schema.SlabTable) bool {
    var has_x = false;
    var has_y = false;
    for (tbl.columns.items) |*c| {
        if (!isNumericSpatialCol(c)) continue;
        if (std.mem.eql(u8, c.name, "x")) has_x = true;
        if (std.mem.eql(u8, c.name, "y")) has_y = true;
    }
    return has_x and has_y;
}

pub fn hasSpatialTables(ir: *const ir_mod.IrModule) bool {
    for (ir.tables.items) |*tbl| {
        if (tableHasSpatialCols(tbl)) return true;
    }
    return false;
}

pub fn defaultSpatialCapacity(ir: *const ir_mod.IrModule) u32 {
    var max_cap: u32 = 0;
    for (ir.tables.items) |*tbl| {
        if (tableHasSpatialCols(tbl)) {
            const cap: u32 = @max(@as(u32, 1), tbl.capacity);
            if (cap > max_cap) max_cap = cap;
        }
    }
    return if (max_cap > 0) max_cap else 256;
}

pub fn emitSpatialGrid(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    if (!hasSpatialTables(ir)) return;

    const default_cap = defaultSpatialCapacity(ir);
    try appendFmt(gpa, out, "\nconst _DEFAULT_SPATIAL_CAP = {d};\n\n", .{default_cap});

    try out.appendSlice(
        gpa,
        "export function createSpatialGrid(opts = {}) {\n" ++
            "  const cellSize = opts.cellSize > 0 ? +opts.cellSize : 64;\n" ++
            "  const invCell = 1 / cellSize;\n" ++
            "  const minX = opts.minX !== undefined ? +opts.minX : (opts.originX !== undefined ? +opts.originX : 0);\n" ++
            "  const minY = opts.minY !== undefined ? +opts.minY : (opts.originY !== undefined ? +opts.originY : 0);\n" ++
            "  const worldW = opts.worldWidth !== undefined ? +opts.worldWidth : (opts.maxX !== undefined ? (+opts.maxX - minX) : 4096);\n" ++
            "  const worldH = opts.worldHeight !== undefined ? +opts.worldHeight : (opts.maxY !== undefined ? (+opts.maxY - minY) : 4096);\n" ++
            "  const gridW = opts.gridW > 0 ? (opts.gridW | 0) : Math.max(1, Math.ceil(Math.max(cellSize, worldW) * invCell));\n" ++
            "  const gridH = opts.gridH > 0 ? (opts.gridH | 0) : Math.max(1, Math.ceil(Math.max(cellSize, worldH) * invCell));\n" ++
            "  const capacity = Math.max(1, (opts.capacity ?? _DEFAULT_SPATIAL_CAP) | 0);\n" ++
            "  const maxXIdx = gridW - 1, maxYIdx = gridH - 1;\n" ++
            "  const cellHead = new Int32Array(gridW * gridH);\n" ++
            "  const nextSlot = new Int32Array(capacity);\n" ++
            "  cellHead.fill(-1);\n" ++
            "  let _cachedBuf = null, _cachedDv = null;\n\n" ++
            "  const grid = {\n" ++
            "    cellHead, nextSlot, gridW, gridH, cellSize, minX, minY, capacity, count: 0,\n\n" ++
            "    rebuild(xCol, yCol, count) {\n" ++
            "      cellHead.fill(-1);\n" ++
            "      const n = Math.min(count !== undefined ? (count >>> 0) : xCol.length, capacity, xCol.length, yCol.length);\n" ++
            "      for (let i = 0; i < n; i++) {\n" ++
            "        const fx = (xCol[i] - minX) * invCell, fy = (yCol[i] - minY) * invCell;\n" ++
            "        const gx = fx <= 0 ? 0 : (fx >= maxXIdx ? maxXIdx : (fx | 0));\n" ++
            "        const gy = fy <= 0 ? 0 : (fy >= maxYIdx ? maxYIdx : (fy | 0));\n" ++
            "        const cell = gy * gridW + gx;\n" ++
            "        nextSlot[i] = cellHead[cell];\n" ++
            "        cellHead[cell] = i;\n" ++
            "      }\n" ++
            "      grid.count = n;\n" ++
            "      return n;\n" ++
            "    },\n\n" ++
            "    queryRadius(xCol, yCol, cx, cy, radius, outSlots) {\n" ++
            "      if (!(radius >= 0) || !outSlots || outSlots.length === 0) return 0;\n" ++
            "      const maxOut = outSlots.length;\n" ++
            "      const fx0 = (cx - radius - minX) * invCell, fx1 = (cx + radius - minX) * invCell;\n" ++
            "      const fy0 = (cy - radius - minY) * invCell, fy1 = (cy + radius - minY) * invCell;\n" ++
            "      const gx0 = fx0 <= 0 ? 0 : (fx0 >= maxXIdx ? maxXIdx : (fx0 | 0));\n" ++
            "      const gx1 = fx1 <= 0 ? 0 : (fx1 >= maxXIdx ? maxXIdx : (fx1 | 0));\n" ++
            "      const gy0 = fy0 <= 0 ? 0 : (fy0 >= maxYIdx ? maxYIdx : (fy0 | 0));\n" ++
            "      const gy1 = fy1 <= 0 ? 0 : (fy1 >= maxYIdx ? maxYIdx : (fy1 | 0));\n" ++
            "      const r2 = radius * radius;\n" ++
            "      let written = 0;\n" ++
            "      for (let gy = gy0; gy <= gy1; gy++) {\n" ++
            "        const row = gy * gridW;\n" ++
            "        for (let gx = gx0; gx <= gx1; gx++) {\n" ++
            "          for (let slot = cellHead[row + gx]; slot !== -1; slot = nextSlot[slot]) {\n" ++
            "            const dx = xCol[slot] - cx, dy = yCol[slot] - cy;\n" ++
            "            if (dx * dx + dy * dy <= r2) {\n" ++
            "              outSlots[written++] = slot;\n" ++
            "              if (written >= maxOut) return written;\n" ++
            "            }\n" ++
            "          }\n" ++
            "        }\n" ++
            "      }\n" ++
            "      return written;\n" ++
            "    },\n\n" ++
            "    packAoiDelta(slab, xCol, yCol, cx, cy, radius, outBuf, tick, clear = false) {\n" ++
            "      const codec = slab._codec, slotBytes = codec.SLOT_BYTES, entryBytes = 2 + slotBytes;\n" ++
            "      let outBytes, dv;\n" ++
            "      if (outBuf == null || outBuf === slab._deltaBuf) {\n" ++
            "        outBytes = slab._deltaBuf; dv = slab._deltaView;\n" ++
            "      } else if (outBuf instanceof Uint8Array) {\n" ++
            "        outBytes = outBuf;\n" ++
            "        if (outBuf === _cachedBuf) { dv = _cachedDv; }\n" ++
            "        else { dv = new DataView(outBuf.buffer, outBuf.byteOffset, outBuf.byteLength); _cachedBuf = outBuf; _cachedDv = dv; }\n" ++
            "      } else if (outBuf instanceof ArrayBuffer) {\n" ++
            "        outBytes = new Uint8Array(outBuf); dv = new DataView(outBuf);\n" ++
            "      } else {\n" ++
            "        dv = _toView(outBuf); outBytes = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);\n" ++
            "      }\n" ++
            "      const xs = xCol || slab.x, ys = yCol || slab.y, dirty = slab.dirty, cap = slab.cap;\n" ++
            "      const maxBytes = dv.byteLength;\n" ++
            "      let off = DELTA_HEADER_BYTES, count = 0;\n" ++
            "      if (radius >= 0 && maxBytes >= DELTA_HEADER_BYTES) {\n" ++
            "        const fx0 = (cx - radius - minX) * invCell, fx1 = (cx + radius - minX) * invCell;\n" ++
            "        const fy0 = (cy - radius - minY) * invCell, fy1 = (cy + radius - minY) * invCell;\n" ++
            "        const gx0 = fx0 <= 0 ? 0 : (fx0 >= maxXIdx ? maxXIdx : (fx0 | 0));\n" ++
            "        const gx1 = fx1 <= 0 ? 0 : (fx1 >= maxXIdx ? maxXIdx : (fx1 | 0));\n" ++
            "        const gy0 = fy0 <= 0 ? 0 : (fy0 >= maxYIdx ? maxYIdx : (fy0 | 0));\n" ++
            "        const gy1 = fy1 <= 0 ? 0 : (fy1 >= maxYIdx ? maxYIdx : (fy1 | 0));\n" ++
            "        const r2 = radius * radius;\n" ++
            "        outer: for (let gy = gy0; gy <= gy1; gy++) {\n" ++
            "          const row = gy * gridW;\n" ++
            "          for (let gx = gx0; gx <= gx1; gx++) {\n" ++
            "            for (let slot = cellHead[row + gx]; slot !== -1; slot = nextSlot[slot]) {\n" ++
            "              if (slot < cap && ((dirty[slot >>> 5] >>> (slot & 31)) & 1) !== 0) {\n" ++
            "                const dx = xs[slot] - cx, dy = ys[slot] - cy;\n" ++
            "                if (dx * dx + dy * dy <= r2) {\n" ++
            "                  if (off + entryBytes > maxBytes) break outer;\n" ++
            "                  dv.setUint16(off, slot, true); off += 2;\n" ++
            "                  codec.packSlot(slab, slot, dv, off); off += slotBytes;\n" ++
            "                  count++;\n" ++
            "                  if (clear) dirty[slot >>> 5] &= ~((1 << (slot & 31)) >>> 0);\n" ++
            "                }\n" ++
            "              }\n" ++
            "            }\n" ++
            "          }\n" ++
            "        }\n" ++
            "      }\n" ++
            "      const frameTick = (tick !== undefined ? tick : (slab._sim ? slab._sim.tick : 0)) >>> 0;\n" ++
            "      dv.setUint32(0, frameTick, true);\n" ++
            "      dv.setUint16(4, count, true);\n" ++
            "      slab.lastDeltaBytes = off;\n" ++
            "      return outBytes.subarray(0, off);\n" ++
            "    },\n\n" ++
            "    queryCone(xCol, yCol, ox, oy, dirX, dirY, range, halfAngleCos, outSlots) {\n" ++
            "      if (!(range > 0) || !outSlots || outSlots.length === 0) return 0;\n" ++
            "      const maxOut = outSlots.length, dirLen = Math.sqrt(dirX * dirX + dirY * dirY);\n" ++
            "      if (!(dirLen > 0)) return 0;\n" ++
            "      const invLen = 1 / dirLen, ux = dirX * invLen, uy = dirY * invLen;\n" ++
            "      const hc = halfAngleCos < -1 ? -1 : (halfAngleCos > 1 ? 1 : +halfAngleCos);\n" ++
            "      const sinH = Math.sqrt(Math.max(0, 1 - hc * hc));\n" ++
            "      const lx = ox + (ux * hc - uy * sinH) * range, ly = oy + (uy * hc + ux * sinH) * range;\n" ++
            "      const rx = ox + (ux * hc + uy * sinH) * range, ry = oy + (uy * hc - ux * sinH) * range;\n" ++
            "      let minQx = ox < lx ? (ox < rx ? ox : rx) : (lx < rx ? lx : rx);\n" ++
            "      let maxQx = ox > lx ? (ox > rx ? ox : rx) : (lx > rx ? lx : rx);\n" ++
            "      let minQy = oy < ly ? (oy < ry ? oy : ry) : (ly < ry ? ly : ry);\n" ++
            "      let maxQy = oy > ly ? (oy > ry ? oy : ry) : (ly > ry ? ly : ry);\n" ++
            "      const eps = 1e-9;\n" ++
            "      if (ux >= hc - eps) maxQx = ox + range;\n" ++
            "      if (-ux >= hc - eps) minQx = ox - range;\n" ++
            "      if (uy >= hc - eps) maxQy = oy + range;\n" ++
            "      if (-uy >= hc - eps) minQy = oy - range;\n" ++
            "      const fx0 = (minQx - minX) * invCell, fx1 = (maxQx - minX) * invCell;\n" ++
            "      const fy0 = (minQy - minY) * invCell, fy1 = (maxQy - minY) * invCell;\n" ++
            "      const gx0 = fx0 <= 0 ? 0 : (fx0 >= maxXIdx ? maxXIdx : (fx0 | 0));\n" ++
            "      const gx1 = fx1 <= 0 ? 0 : (fx1 >= maxXIdx ? maxXIdx : (fx1 | 0));\n" ++
            "      const gy0 = fy0 <= 0 ? 0 : (fy0 >= maxYIdx ? maxYIdx : (fy0 | 0));\n" ++
            "      const gy1 = fy1 <= 0 ? 0 : (fy1 >= maxYIdx ? maxYIdx : (fy1 | 0));\n" ++
            "      const r2 = range * range, cos2 = hc * hc, acute = hc >= 0;\n" ++
            "      let written = 0;\n" ++
            "      for (let gy = gy0; gy <= gy1; gy++) {\n" ++
            "        const row = gy * gridW;\n" ++
            "        for (let gx = gx0; gx <= gx1; gx++) {\n" ++
            "          for (let slot = cellHead[row + gx]; slot !== -1; slot = nextSlot[slot]) {\n" ++
            "            const dx = xCol[slot] - ox, dy = yCol[slot] - oy;\n" ++
            "            const d2 = dx * dx + dy * dy;\n" ++
            "            if (d2 > 0 && d2 <= r2) {\n" ++
            "              const dot = dx * ux + dy * uy;\n" ++
            "              if (acute ? (dot >= 0 && dot * dot >= cos2 * d2) : (dot >= 0 || hc <= -1 || dot * dot <= cos2 * d2)) {\n" ++
            "                outSlots[written++] = slot;\n" ++
            "                if (written >= maxOut) return written;\n" ++
            "              }\n" ++
            "            }\n" ++
            "          }\n" ++
            "        }\n" ++
            "      }\n" ++
            "      return written;\n" ++
            "    },\n" ++
            "  };\n" ++
            "  return grid;\n" ++
            "}\n",
    );
}
