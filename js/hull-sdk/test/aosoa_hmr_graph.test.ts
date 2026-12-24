import { describe, expect, test } from "bun:test";
import { createHullTableBuffer } from "../src/graph";
import {
  createTableBuffers,
  migrateHullSlab,
  type HullLayoutLike,
  type HullSlabBlockColumnLayoutLike,
  type HullSlabColumnLayoutLike,
  type HullSlabLayoutLike,
  type HullSlabTableLayoutLike,
  type TableBufferDeviceLike,
  type TableBufferLike,
} from "../src/index";

function alignUp(n: number, a: number): number {
  return (n + a - 1) & ~(a - 1);
}

interface AosoaSpec {
  readonly baseOffset: number;
  readonly capacity: number;
  readonly cols: readonly { readonly name: string; readonly elemType: "f32" | "i32" | "u32" }[];
}

function makeAosoaTable(spec: AosoaSpec): HullSlabTableLayoutLike {
  const orderOffset = spec.baseOffset + 8;
  const gensOffset = orderOffset + spec.capacity * 2;
  const headerBytes = 8 + spec.capacity * 4;
  const dataOffset = alignUp(headerBytes, 16);
  const blockStride = spec.cols.length * 16;
  const totalBytes = alignUp(dataOffset + (spec.capacity / 4) * blockStride, 16);
  const blockColumns: Record<string, HullSlabBlockColumnLayoutLike> = {};
  spec.cols.forEach((c, idx) => {
    blockColumns[c.name] = {
      blockOffset: idx * 16,
      elemSize: 4,
      elemType: c.elemType,
      len: spec.capacity,
    };
  });
  return {
    baseOffset: spec.baseOffset,
    lenOffset: spec.baseOffset,
    orderOffset,
    gensOffset,
    policy: "reject",
    capacity: spec.capacity,
    totalBytes,
    layout: "aosoa4",
    blockStride,
    dataOffset,
    columns: {},
    blockColumns,
  };
}

function makeSoaTable(spec: AosoaSpec): HullSlabTableLayoutLike {
  const orderOffset = spec.baseOffset + 8;
  const gensOffset = orderOffset + spec.capacity * 2;
  let cursor = alignUp(8 + spec.capacity * 4, 4);
  const columns: Record<string, HullSlabColumnLayoutLike> = {};
  for (const c of spec.cols) {
    const bytes = spec.capacity * 4;
    columns[c.name] = {
      offset: spec.baseOffset + cursor,
      bytes,
      elemSize: 4,
      len: spec.capacity,
      lanes: 1,
      elemType: c.elemType,
    };
    cursor += bytes;
  }
  const totalBytes = alignUp(cursor, 16);
  return {
    baseOffset: spec.baseOffset,
    lenOffset: spec.baseOffset,
    orderOffset,
    gensOffset,
    policy: "reject",
    capacity: spec.capacity,
    totalBytes,
    layout: "soa",
    columns,
  };
}

function aosoaAddr(tbl: HullSlabTableLayoutLike, col: string, row: number): number {
  const bc = tbl.blockColumns?.[col];
  if (!bc || tbl.dataOffset === undefined || tbl.blockStride === undefined) {
    throw new Error(`missing aosoa col ${col}`);
  }
  return (
    (tbl.baseOffset ?? 0) +
    tbl.dataOffset +
    (row >>> 2) * tbl.blockStride +
    bc.blockOffset +
    ((row & 3) << 2)
  );
}

function seedRows(
  buf: Uint8Array,
  tbl: HullSlabTableLayoutLike,
  rows: number,
  fn: (row: number) => { readonly x: number; readonly y: number; readonly tag: number; readonly mask: number },
): void {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  dv.setUint32(tbl.lenOffset ?? 0, rows, true);
  dv.setUint16((tbl.lenOffset ?? 0) + 4, rows, true);
  for (let i = 0; i < rows; i++) {
    if (tbl.orderOffset !== undefined) dv.setUint16(tbl.orderOffset + i * 2, i, true);
    if (tbl.gensOffset !== undefined) dv.setUint16(tbl.gensOffset + i * 2, 1, true);
    const v = fn(i);
    if (tbl.layout === "aosoa4") {
      dv.setFloat32(aosoaAddr(tbl, "x", i), v.x, true);
      dv.setFloat32(aosoaAddr(tbl, "y", i), v.y, true);
      dv.setInt32(aosoaAddr(tbl, "tag", i), v.tag, true);
      dv.setUint32(aosoaAddr(tbl, "mask", i), v.mask, true);
    } else {
      const cx = tbl.columns.x;
      const cy = tbl.columns.y;
      const ctag = tbl.columns.tag;
      const cmask = tbl.columns.mask;
      if (!cx || !cy || !ctag || !cmask) throw new Error("missing soa cols");
      dv.setFloat32(cx.offset + i * 4, v.x, true);
      dv.setFloat32(cy.offset + i * 4, v.y, true);
      dv.setInt32(ctag.offset + i * 4, v.tag, true);
      dv.setUint32(cmask.offset + i * 4, v.mask, true);
    }
  }
}

const FOUR_COLS = [
  { name: "x", elemType: "f32" },
  { name: "y", elemType: "f32" },
  { name: "tag", elemType: "i32" },
  { name: "mask", elemType: "u32" },
] as const;

const sampleRow = (i: number) => ({
  x: i === 0 ? -0.0 : i * 1.25 - 10.5,
  y: i * -0.5 + 3.75,
  tag: i * -7 + 13,
  mask: ((i * 2654435761) >>> 0),
});

describe("migrateHullSlab @layout(aosoa4) migration", () => {
  test("raw fast path reports blockColumns in copiedColumns and copies bytes bit-for-bit", () => {
    const tbl = makeAosoaTable({ baseOffset: 0, capacity: 16, cols: FOUR_COLS });
    const layout: HullSlabLayoutLike = {
      layoutHash: "aosoa-hash-1",
      totalBytes: tbl.totalBytes,
      tables: { Bodies: tbl },
    };
    const oldBuf = new Uint8Array(tbl.totalBytes);
    const newBuf = new Uint8Array(tbl.totalBytes);
    seedRows(oldBuf, tbl, 11, sampleRow);

    const res = migrateHullSlab(layout, oldBuf, layout, newBuf);
    expect(res.mode).toBe("raw");
    expect(res.copiedColumns).toEqual(["Bodies.x", "Bodies.y", "Bodies.tag", "Bodies.mask"]);
    expect(res.skippedColumns).toEqual([]);
    expect(newBuf).toEqual(oldBuf);
  });

  test("migrates aosoa4 -> aosoa4 across adding a column (4 -> 5 cols) and adding an unrelated table", () => {
    const oldTbl = makeAosoaTable({ baseOffset: 0, capacity: 32, cols: FOUR_COLS });
    const newCols = [...FOUR_COLS, { name: "energy", elemType: "f32" as const }];
    const newTbl = makeAosoaTable({ baseOffset: 0, capacity: 32, cols: newCols });
    const extraTbl = makeAosoaTable({
      baseOffset: newTbl.totalBytes,
      capacity: 16,
      cols: [{ name: "v", elemType: "f32" }],
    });
    const oldLayout: HullSlabLayoutLike = {
      layoutHash: "h-old",
      totalBytes: oldTbl.totalBytes,
      tables: { Bodies: oldTbl },
    };
    const newLayout: HullSlabLayoutLike = {
      layoutHash: "h-new",
      totalBytes: newTbl.totalBytes + extraTbl.totalBytes,
      tables: { Bodies: newTbl, Extra: extraTbl },
    };

    const oldBuf = new Uint8Array(oldLayout.totalBytes);
    const newBuf = new Uint8Array(newLayout.totalBytes);
    seedRows(oldBuf, oldTbl, 25, sampleRow);

    const res = migrateHullSlab(oldLayout, oldBuf, newLayout, newBuf);
    expect(res.mode).toBe("migrated");
    expect(res.copiedColumns).toEqual(["Bodies.x", "Bodies.y", "Bodies.tag", "Bodies.mask"]);
    expect(res.skippedColumns).toEqual(["Bodies.energy", "Extra.v"]);

    const dv = new DataView(newBuf.buffer);
    expect(dv.getUint32(0, true)).toBe(25);
    for (let i = 0; i < 25; i++) {
      const want = sampleRow(i);
      expect(Object.is(dv.getFloat32(aosoaAddr(newTbl, "x", i), true), want.x)).toBe(true);
      expect(dv.getFloat32(aosoaAddr(newTbl, "y", i), true)).toBe(want.y);
      expect(dv.getInt32(aosoaAddr(newTbl, "tag", i), true)).toBe(want.tag);
      expect(dv.getUint32(aosoaAddr(newTbl, "mask", i), true)).toBe(want.mask);
      expect(dv.getFloat32(aosoaAddr(newTbl, "energy", i), true)).toBe(0);
    }
  });

  test("migrates aosoa4 capacity change (64 -> 128) bit-for-bit", () => {
    const oldTbl = makeAosoaTable({ baseOffset: 0, capacity: 64, cols: FOUR_COLS });
    const newTbl = makeAosoaTable({ baseOffset: 0, capacity: 128, cols: FOUR_COLS });
    const oldLayout: HullSlabLayoutLike = { layoutHash: "cap64", totalBytes: oldTbl.totalBytes, tables: { Bodies: oldTbl } };
    const newLayout: HullSlabLayoutLike = { layoutHash: "cap128", totalBytes: newTbl.totalBytes, tables: { Bodies: newTbl } };

    const oldBuf = new Uint8Array(oldLayout.totalBytes);
    const newBuf = new Uint8Array(newLayout.totalBytes);
    seedRows(oldBuf, oldTbl, 61, sampleRow);

    const res = migrateHullSlab(oldLayout, oldBuf, newLayout, newBuf);
    expect(res.mode).toBe("migrated");
    expect(res.copiedColumns).toEqual(["Bodies.x", "Bodies.y", "Bodies.tag", "Bodies.mask"]);
    expect(res.skippedColumns).toEqual([]);

    const dv = new DataView(newBuf.buffer);
    expect(dv.getUint32(0, true)).toBe(61);
    for (let i = 0; i < 61; i++) {
      const want = sampleRow(i);
      expect(Object.is(dv.getFloat32(aosoaAddr(newTbl, "x", i), true), want.x)).toBe(true);
      expect(dv.getFloat32(aosoaAddr(newTbl, "y", i), true)).toBe(want.y);
      expect(dv.getInt32(aosoaAddr(newTbl, "tag", i), true)).toBe(want.tag);
      expect(dv.getUint32(aosoaAddr(newTbl, "mask", i), true)).toBe(want.mask);
    }
  });

  test("migrates soa <-> aosoa4 layout switches bit-for-bit in both directions and skips incompatible types", () => {
    const soaTbl = makeSoaTable({ baseOffset: 0, capacity: 32, cols: FOUR_COLS });
    const aosoaTbl = makeAosoaTable({ baseOffset: 0, capacity: 32, cols: FOUR_COLS });
    const soaLayout: HullSlabLayoutLike = { layoutHash: "soa32", totalBytes: soaTbl.totalBytes, tables: { Bodies: soaTbl } };
    const aosoaLayout: HullSlabLayoutLike = { layoutHash: "aosoa32", totalBytes: aosoaTbl.totalBytes, tables: { Bodies: aosoaTbl } };

    // 1. SoA -> AoSoA-4
    const soaBuf = new Uint8Array(soaLayout.totalBytes);
    const aosoaBuf = new Uint8Array(aosoaLayout.totalBytes);
    seedRows(soaBuf, soaTbl, 29, sampleRow);

    const toAosoa = migrateHullSlab(soaLayout, soaBuf, aosoaLayout, aosoaBuf);
    expect(toAosoa.mode).toBe("migrated");
    expect(toAosoa.copiedColumns).toEqual(["Bodies.x", "Bodies.y", "Bodies.tag", "Bodies.mask"]);
    expect(toAosoa.skippedColumns).toEqual([]);

    const aDv = new DataView(aosoaBuf.buffer);
    for (let i = 0; i < 29; i++) {
      const want = sampleRow(i);
      expect(Object.is(aDv.getFloat32(aosoaAddr(aosoaTbl, "x", i), true), want.x)).toBe(true);
      expect(aDv.getFloat32(aosoaAddr(aosoaTbl, "y", i), true)).toBe(want.y);
      expect(aDv.getInt32(aosoaAddr(aosoaTbl, "tag", i), true)).toBe(want.tag);
      expect(aDv.getUint32(aosoaAddr(aosoaTbl, "mask", i), true)).toBe(want.mask);
    }

    // 2. AoSoA-4 -> SoA (with incompatible elemType on `tag`: i32 -> f32 must be skipped!)
    const soaTbl2 = makeSoaTable({
      baseOffset: 0,
      capacity: 32,
      cols: [
        { name: "x", elemType: "f32" },
        { name: "y", elemType: "f32" },
        { name: "tag", elemType: "f32" },
        { name: "mask", elemType: "u32" },
      ],
    });
    const soaLayout2: HullSlabLayoutLike = { layoutHash: "soa32-v2", totalBytes: soaTbl2.totalBytes, tables: { Bodies: soaTbl2 } };
    const soaBuf2 = new Uint8Array(soaLayout2.totalBytes);

    const toSoa = migrateHullSlab(aosoaLayout, aosoaBuf, soaLayout2, soaBuf2);
    expect(toSoa.mode).toBe("migrated");
    expect(toSoa.copiedColumns).toEqual(["Bodies.x", "Bodies.y", "Bodies.mask"]);
    expect(toSoa.skippedColumns).toEqual(["Bodies.tag"]);

    const sDv = new DataView(soaBuf2.buffer);
    const cx = soaTbl2.columns.x;
    const cy = soaTbl2.columns.y;
    const cmask = soaTbl2.columns.mask;
    if (!cx || !cy || !cmask) throw new Error("missing soa2 cols");
    for (let i = 0; i < 29; i++) {
      const want = sampleRow(i);
      expect(Object.is(sDv.getFloat32(cx.offset + i * 4, true), want.x)).toBe(true);
      expect(sDv.getFloat32(cy.offset + i * 4, true)).toBe(want.y);
      expect(sDv.getUint32(cmask.offset + i * 4, true)).toBe(want.mask);
    }
  });
});

describe("createTableBuffers & createHullTableBuffer reject CPU-only @layout(aosoa4)", () => {
  test("fails closed on @layout(aosoa4) and destroys any previously created buffers with zero leaks", () => {
    const created: Array<{ readonly label: string; destroyed: boolean; destroy(): void }> = [];
    const device: TableBufferDeviceLike<TableBufferLike> = {
      queue: {
        writeBuffer() {},
      },
      createBuffer(desc) {
        const rec = {
          label: desc.label ?? "",
          destroyed: false,
          destroy() {
            rec.destroyed = true;
          },
        };
        created.push(rec);
        return rec;
      },
    };

    const layout: HullLayoutLike<"Soa" | "Packed"> = {
      tables: {
        Soa: { baseOffset: 0, totalBytes: 256, capacity: 32, layout: "soa" },
        Packed: { baseOffset: 256, totalBytes: 512, capacity: 32, layout: "aosoa4" },
      },
    };

    expect(() => createTableBuffers(device, layout, ["Soa", "Packed"])).toThrow(
      "createTableBuffers: table 'Packed' uses CPU-only @layout(aosoa4) and cannot be uploaded as a GPU storage buffer",
    );
    // The earlier `Soa` buffer MUST have been destroyed by `allocateAll` rollback!
    expect(created.length).toBe(1);
    expect(created[0]?.label).toBe("Soa");
    expect(created[0]?.destroyed).toBe(true);

    expect(() => createHullTableBuffer(device, layout.tables.Packed, "Packed", 0x88)).toThrow(
      "createTableBuffers: table 'Packed' uses CPU-only @layout(aosoa4) and cannot be uploaded as a GPU storage buffer",
    );
  });
});
