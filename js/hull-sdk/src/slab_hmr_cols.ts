// Column layout descriptors and per-row SoA / AoSoA-4 slab migration helpers.

export interface HullSlabColumnLayoutLike {
  readonly offset: number;
  readonly bytes: number;
  readonly elemSize: number;
  readonly len: number;
  readonly lanes?: number;
  readonly elemType?: string;
  readonly enumName?: string;
  readonly handleTarget?: string;
}

export interface HullSlabBlockColumnLayoutLike {
  readonly blockOffset: number;
  readonly elemSize: number;
  readonly elemType?: string;
  readonly type?: string;
  readonly len?: number;
}

export interface HullSlabTableLayoutLike {
  readonly baseOffset?: number;
  readonly lenOffset?: number;
  readonly orderOffset?: number;
  readonly gensOffset?: number;
  readonly policy?: "reject" | "ring" | "lru" | "drop_newest";
  readonly capacity: number;
  readonly totalBytes: number;
  readonly gpuOnly?: boolean;
  readonly layout?: "soa" | "aosoa4";
  readonly blockStride?: number;
  readonly dataOffset?: number;
  readonly columns: Readonly<Record<string, HullSlabColumnLayoutLike>>;
  readonly blockColumns?: Readonly<Record<string, HullSlabBlockColumnLayoutLike>>;
}

export interface HullSlabLayoutLike {
  readonly totalBytes: number;
  readonly minPages?: number;
  readonly layoutHash?: string | number;
  readonly buildHash?: string;
  readonly enums?: Readonly<Record<string, readonly string[]>>;
  readonly tables: Readonly<Record<string, HullSlabTableLayoutLike>>;
}

interface ResolvedSoaColumn {
  readonly kind: "soa";
  readonly offset: number;
  readonly bytes: number;
  readonly elemSize: number;
  readonly len: number;
  readonly lanes: number;
  readonly elemType: string | undefined;
  readonly enumName: string | undefined;
  readonly handleTarget: string | undefined;
}

interface ResolvedAosoa4Column {
  readonly kind: "aosoa4";
  readonly dataBase: number;
  readonly blockStride: number;
  readonly blockOffset: number;
  readonly elemSize: number;
  readonly len: number;
  readonly lanes: 1;
  readonly elemType: string | undefined;
  readonly enumName: undefined;
  readonly handleTarget: undefined;
}

type ResolvedColumn = ResolvedSoaColumn | ResolvedAosoa4Column;

export function hasOwn(obj: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

export function copyRange(
  src: Uint8Array,
  srcOffset: number,
  dst: Uint8Array,
  dstOffset: number,
  byteLength: number,
): boolean {
  if (
    byteLength <= 0 ||
    srcOffset < 0 ||
    dstOffset < 0 ||
    srcOffset + byteLength > src.byteLength ||
    dstOffset + byteLength > dst.byteLength
  ) {
    return false;
  }
  dst.set(src.subarray(srcOffset, srcOffset + byteLength), dstOffset);
  return true;
}

export function collectTableColumnNames(tbl: HullSlabTableLayoutLike): readonly string[] {
  const names: string[] = [];
  const seen = new Set<string>();
  for (const colName of Object.keys(tbl.columns)) {
    seen.add(colName);
    names.push(colName);
  }
  if (tbl.blockColumns) {
    for (const colName of Object.keys(tbl.blockColumns)) {
      if (!seen.has(colName)) {
        seen.add(colName);
        names.push(colName);
      }
    }
  }
  return names;
}

function resolveTableColumn(tbl: HullSlabTableLayoutLike, colName: string): ResolvedColumn | null {
  if (tbl.blockColumns && hasOwn(tbl.blockColumns, colName)) {
    const bc = tbl.blockColumns[colName];
    if (!bc) return null;
    const base = tbl.baseOffset ?? tbl.lenOffset ?? 0;
    const dataOffset = tbl.dataOffset;
    const blockStride = tbl.blockStride;
    if (
      dataOffset === undefined ||
      blockStride === undefined ||
      base < 0 ||
      dataOffset < 0 ||
      blockStride < 16 ||
      bc.elemSize !== 4 ||
      bc.blockOffset < 0 ||
      bc.blockOffset + 16 > blockStride
    ) {
      return null;
    }
    return {
      kind: "aosoa4",
      dataBase: base + dataOffset,
      blockStride,
      blockOffset: bc.blockOffset,
      elemSize: bc.elemSize,
      len: bc.len ?? tbl.capacity,
      lanes: 1,
      elemType: bc.elemType ?? bc.type,
      enumName: undefined,
      handleTarget: undefined,
    };
  }
  if (hasOwn(tbl.columns, colName)) {
    const sc = tbl.columns[colName];
    if (!sc) return null;
    return {
      kind: "soa",
      offset: sc.offset,
      bytes: sc.bytes,
      elemSize: sc.elemSize,
      len: sc.len,
      lanes: sc.lanes ?? 1,
      elemType: sc.elemType,
      enumName: sc.enumName,
      handleTarget: sc.handleTarget,
    };
  }
  return null;
}

function enumVariantsEqual(
  oldVariants: readonly string[] | undefined,
  newVariants: readonly string[] | undefined,
): boolean {
  if (!oldVariants || !newVariants) return false;
  if (oldVariants.length !== newVariants.length) return false;
  for (let i = 0; i < oldVariants.length; i++) {
    if (oldVariants[i] !== newVariants[i]) return false;
  }
  return true;
}

function columnsCompatible(
  oldCol: ResolvedColumn,
  newCol: ResolvedColumn,
  oldLayout: HullSlabLayoutLike,
  newLayout: HullSlabLayoutLike,
): boolean {
  if (oldCol.elemSize <= 0 || oldCol.elemSize !== newCol.elemSize) return false;
  if (oldCol.lanes !== newCol.lanes) return false;
  if (
    oldCol.elemType !== undefined &&
    newCol.elemType !== undefined &&
    oldCol.elemType !== newCol.elemType
  ) {
    return false;
  }
  if (oldCol.handleTarget !== newCol.handleTarget) return false;
  if (oldCol.enumName !== undefined || newCol.enumName !== undefined) {
    if (oldCol.enumName === undefined || newCol.enumName === undefined) return false;
    if (oldCol.enumName !== newCol.enumName) return false;
    const hasEnumsMeta = oldLayout.enums !== undefined || newLayout.enums !== undefined;
    if (hasEnumsMeta) {
      const oldVariants =
        oldLayout.enums && hasOwn(oldLayout.enums, oldCol.enumName)
          ? oldLayout.enums[oldCol.enumName]
          : undefined;
      const newVariants =
        newLayout.enums && hasOwn(newLayout.enums, newCol.enumName)
          ? newLayout.enums[newCol.enumName]
          : undefined;
      if (!enumVariantsEqual(oldVariants, newVariants)) return false;
    }
  }
  return true;
}

function rowByteOffset(col: ResolvedColumn, row: number): number {
  if (col.kind === "soa") return col.offset + row * col.elemSize;
  return col.dataBase + (row >>> 2) * col.blockStride + col.blockOffset + ((row & 3) << 2);
}

export function migrateTableColumns(opts: {
  readonly tableName: string;
  readonly oldTbl: HullSlabTableLayoutLike;
  readonly newTbl: HullSlabTableLayoutLike;
  readonly oldLayout: HullSlabLayoutLike;
  readonly newLayout: HullSlabLayoutLike;
  readonly src: Uint8Array;
  readonly dst: Uint8Array;
  readonly srcView: DataView;
  readonly dstView: DataView;
  readonly copiedColumns: string[];
  readonly skippedColumns: string[];
}): void {
  const { tableName, oldTbl, newTbl, oldLayout, newLayout, src, dst, srcView, dstView } = opts;
  for (const colName of collectTableColumnNames(newTbl)) {
    const key = `${tableName}.${colName}`;
    const newCol = resolveTableColumn(newTbl, colName);
    const oldCol = resolveTableColumn(oldTbl, colName);
    if (!newCol || !oldCol || !columnsCompatible(oldCol, newCol, oldLayout, newLayout)) {
      opts.skippedColumns.push(key);
      continue;
    }

    if (oldCol.kind === "soa" && newCol.kind === "soa") {
      const copyCount = Math.min(oldCol.len, newCol.len);
      const copyBytes = Math.min(copyCount * newCol.elemSize, oldCol.bytes, newCol.bytes);
      if (copyBytes === 0) {
        opts.copiedColumns.push(key);
        continue;
      }
      if (copyRange(src, oldCol.offset, dst, newCol.offset, copyBytes)) {
        opts.copiedColumns.push(key);
      } else {
        opts.skippedColumns.push(key);
      }
      continue;
    }

    const oldMaxRows =
      oldCol.kind === "soa"
        ? Math.min(oldCol.len, Math.floor(oldCol.bytes / oldCol.elemSize))
        : oldCol.len;
    const newMaxRows =
      newCol.kind === "soa"
        ? Math.min(newCol.len, Math.floor(newCol.bytes / newCol.elemSize))
        : newCol.len;
    const copyRows = Math.min(oldMaxRows, newMaxRows);
    if (copyRows <= 0) {
      opts.copiedColumns.push(key);
      continue;
    }

    const srcFirst = rowByteOffset(oldCol, 0);
    const srcLastEnd = rowByteOffset(oldCol, copyRows - 1) + oldCol.elemSize;
    const dstFirst = rowByteOffset(newCol, 0);
    const dstLastEnd = rowByteOffset(newCol, copyRows - 1) + newCol.elemSize;
    if (
      srcFirst < 0 ||
      srcLastEnd > src.byteLength ||
      dstFirst < 0 ||
      dstLastEnd > dst.byteLength
    ) {
      opts.skippedColumns.push(key);
      continue;
    }

    for (let row = 0; row < copyRows; row++) {
      const sOff = rowByteOffset(oldCol, row);
      const dOff = rowByteOffset(newCol, row);
      dstView.setUint32(dOff, srcView.getUint32(sOff, true), true);
    }
    opts.copiedColumns.push(key);
  }
}
