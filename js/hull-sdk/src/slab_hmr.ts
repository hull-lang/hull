// Stateful HMR helpers for migrating Hull linear-memory SoA slabs across hot module reloads.

import {
  collectTableColumnNames,
  copyRange,
  hasOwn,
  migrateTableColumns,
  type HullSlabBlockColumnLayoutLike,
  type HullSlabColumnLayoutLike,
  type HullSlabLayoutLike,
  type HullSlabTableLayoutLike,
} from "./slab_hmr_cols";

export type {
  HullSlabBlockColumnLayoutLike,
  HullSlabColumnLayoutLike,
  HullSlabLayoutLike,
  HullSlabTableLayoutLike,
};

export interface HullSlabMigrationResult {
  readonly mode: "raw" | "migrated";
  readonly copiedColumns: readonly string[];
  readonly skippedColumns: readonly string[];
}

export interface HullHmrProgramLike {
  readonly memory: { readonly buffer: ArrayBuffer };
  dispose(): void;
}

export interface HullHmrModuleLike<
  TProg extends HullHmrProgramLike = HullHmrProgramLike,
  TLayout extends HullSlabLayoutLike = HullSlabLayoutLike,
> {
  readonly HULL_LAYOUT: TLayout;
  readonly createProgramStreaming?: (
    wasmUrl?: string | URL,
    opts?: { readonly memory?: WebAssembly.Memory },
  ) => Promise<TProg>;
  readonly createProgram?: (memory?: WebAssembly.Memory) => TProg;
}

export interface StatefulHmrBridgeOptions<TProg extends HullHmrProgramLike = HullHmrProgramLike> {
  /** Optional custom instantiator; defaults to `createProgramStreaming()` or `createProgram()`. */
  readonly instantiate?: (mod: HullHmrModuleLike<TProg>) => TProg | Promise<TProg>;
  /** Invoked after each HMR state migration with the migration summary and live program. */
  readonly onMigrate?: (result: HullSlabMigrationResult, program: TProg) => void;
}

export interface StatefulHmrSwapResult<TProg extends HullHmrProgramLike = HullHmrProgramLike> {
  readonly program: TProg;
  readonly migration: HullSlabMigrationResult | null;
}

export interface StatefulHmrBridgeHandle<TProg extends HullHmrProgramLike = HullHmrProgramLike> {
  readonly current: TProg | null;
  readonly layout: HullSlabLayoutLike | null;
  readonly lastMigration: HullSlabMigrationResult | null;
  /** Mounts the initial module or hot-swaps a new module while migrating linear-memory state. */
  swap(mod: HullHmrModuleLike<TProg>): Promise<StatefulHmrSwapResult<TProg>>;
  /** Idempotently disposes the currently mounted program and clears state. */
  dispose(): void;
}

function toUint8View(bytes: Uint8Array | ArrayBuffer): Uint8Array {
  return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
}

/**
 * Migrates Hull linear-memory slab bytes from `oldLayout` into `newLayout`.
 *
 * - Fast path (`mode: "raw"`): when both layouts carry the same non-empty `layoutHash`
 *   and matching `totalBytes`, performs a single bit-exact `memcpy`.
 * - Schema-changed path (`mode: "migrated"`): copies matching CPU tables (`len`, `order`,
 *   and `gens` when `gensOffset` is present) plus matching columns by name and `elemType`/`elemSize`,
 *   clamped to `min(oldLen, newLen)`.
 */
export function migrateHullSlab(
  oldLayout: HullSlabLayoutLike,
  oldBytes: Uint8Array | ArrayBuffer,
  newLayout: HullSlabLayoutLike,
  newBytes: Uint8Array | ArrayBuffer,
): HullSlabMigrationResult {
  const src = toUint8View(oldBytes);
  const dst = toUint8View(newBytes);

  const hasMatchingHash =
    oldLayout.layoutHash !== undefined &&
    oldLayout.layoutHash !== "" &&
    oldLayout.layoutHash === newLayout.layoutHash &&
    oldLayout.totalBytes === newLayout.totalBytes;

  if (hasMatchingHash) {
    const copyBytes = Math.min(oldLayout.totalBytes, src.byteLength, dst.byteLength);
    if (copyBytes > 0) {
      dst.set(src.subarray(0, copyBytes), 0);
    }
    const copiedColumns: string[] = [];
    for (const tableName of Object.keys(newLayout.tables)) {
      const tbl = newLayout.tables[tableName];
      if (!tbl || tbl.gpuOnly) continue;
      for (const colName of collectTableColumnNames(tbl)) {
        copiedColumns.push(`${tableName}.${colName}`);
      }
    }
    return { mode: "raw", copiedColumns, skippedColumns: [] };
  }

  const copiedColumns: string[] = [];
  const skippedColumns: string[] = [];
  const srcView = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const dstView = new DataView(dst.buffer, dst.byteOffset, dst.byteLength);

  for (const tableName of Object.keys(newLayout.tables)) {
    const newTbl = newLayout.tables[tableName];
    if (!newTbl || newTbl.gpuOnly) continue;

    const oldTbl = hasOwn(oldLayout.tables, tableName) ? oldLayout.tables[tableName] : undefined;
    if (!oldTbl || oldTbl.gpuOnly) {
      for (const colName of collectTableColumnNames(newTbl)) {
        skippedColumns.push(`${tableName}.${colName}`);
      }
      continue;
    }

    const oldLenOff = oldTbl.lenOffset ?? oldTbl.baseOffset;
    const newLenOff = newTbl.lenOffset ?? newTbl.baseOffset;
    const hasOldHeader =
      oldLenOff !== undefined && oldLenOff >= 0 && oldLenOff + 8 <= src.byteLength;
    const hasNewHeader =
      newLenOff !== undefined && newLenOff >= 0 && newLenOff + 8 <= dst.byteLength;

    const capCopy = Math.min(oldTbl.capacity, newTbl.capacity);
    if (
      capCopy > 0 &&
      oldTbl.gensOffset !== undefined &&
      newTbl.gensOffset !== undefined
    ) {
      copyRange(src, oldTbl.gensOffset, dst, newTbl.gensOffset, capCopy * 2);
    }

    const oldPolicy = oldTbl.policy ?? "reject";
    const newPolicy = newTbl.policy ?? oldPolicy;
    const samePolicy = oldPolicy === newPolicy;

    if (oldTbl.capacity === newTbl.capacity && samePolicy) {
      if (hasOldHeader && hasNewHeader) {
        const oldLen = srcView.getUint32(oldLenOff, true);
        dstView.setUint32(newLenOff, Math.min(oldLen, newTbl.capacity) >>> 0, true);
        // Preserve allocator header word at base+4: ring_cursor (ring) or high_water:u16 + free_count:u16
        dstView.setUint32(newLenOff + 4, srcView.getUint32(oldLenOff + 4, true), true);
      }
      if (
        capCopy > 0 &&
        oldTbl.orderOffset !== undefined &&
        newTbl.orderOffset !== undefined
      ) {
        copyRange(src, oldTbl.orderOffset, dst, newTbl.orderOffset, capCopy * 2);
      }
    } else if (hasOldHeader && hasNewHeader) {
      const oldLen = Math.min(srcView.getUint32(oldLenOff, true), oldTbl.capacity);
      const isRing = newPolicy === "ring";
      const canAccessOrder =
        oldTbl.orderOffset !== undefined &&
        newTbl.orderOffset !== undefined &&
        oldTbl.orderOffset + oldLen * 2 <= src.byteLength &&
        newTbl.orderOffset + newTbl.capacity * 2 <= dst.byteLength;
      let newLen = 0;
      let maxLivePlusOne = 0;
      const keptSlots = new Uint8Array(newTbl.capacity);
      if (canAccessOrder) {
        for (let i = 0; i < oldLen; i++) {
          const slot = srcView.getUint16(oldTbl.orderOffset + i * 2, true);
          if (slot < newTbl.capacity && keptSlots[slot] === 0 && newLen < newTbl.capacity) {
            dstView.setUint16(newTbl.orderOffset + newLen * 2, slot, true);
            keptSlots[slot] = 1;
            newLen += 1;
            if (slot + 1 > maxLivePlusOne) maxLivePlusOne = slot + 1;
          }
        }
        for (let i = newLen; i < newTbl.capacity; i++) {
          dstView.setUint16(newTbl.orderOffset + i * 2, 0, true);
        }
        if (
          newTbl.gensOffset !== undefined &&
          newTbl.gensOffset + newTbl.capacity * 2 <= dst.byteLength
        ) {
          for (let slot = 0; slot < newTbl.capacity; slot++) {
            if (keptSlots[slot] === 0) {
              const gen = dstView.getUint16(newTbl.gensOffset + slot * 2, true);
              if ((gen & 1) === 1) {
                dstView.setUint16(newTbl.gensOffset + slot * 2, (gen + 1) & 0xffff, true);
              }
            }
          }
        }
      } else {
        newLen = Math.min(oldLen, newTbl.capacity);
        maxLivePlusOne = newLen;
      }

      if (isRing) {
        const oldCursor = srcView.getUint32(oldLenOff + 4, true);
        const nextCursor =
          newTbl.capacity > 0
            ? ((samePolicy ? oldCursor : newLen) % newTbl.capacity) >>> 0
            : 0;
        dstView.setUint32(newLenOff, newLen >>> 0, true);
        dstView.setUint32(newLenOff + 4, nextCursor, true);
      } else {
        // Non-ring capacity or policy change: rebuild high_water + free_count and free stack at tail of order[]
        const oldHighWater = oldPolicy === "ring" ? 0 : srcView.getUint16(oldLenOff + 4, true);
        const newHighWater = samePolicy
          ? Math.min(newTbl.capacity, Math.max(Math.min(oldHighWater, newTbl.capacity), maxLivePlusOne))
          : Math.min(newTbl.capacity, maxLivePlusOne);
        let freeCount = 0;
        if (
          canAccessOrder &&
          newTbl.gensOffset !== undefined &&
          newTbl.gensOffset + newHighWater * 2 <= dst.byteLength
        ) {
          for (let slot = 0; slot < newHighWater; slot++) {
            const gen = dstView.getUint16(newTbl.gensOffset + slot * 2, true);
            if ((gen & 1) === 0 && newLen + freeCount < newTbl.capacity) {
              const stackIdx = newTbl.capacity - 1 - freeCount;
              dstView.setUint16(newTbl.orderOffset + stackIdx * 2, slot, true);
              freeCount += 1;
            }
          }
        }
        dstView.setUint32(newLenOff, newLen >>> 0, true);
        dstView.setUint16(newLenOff + 4, newHighWater & 0xffff, true);
        dstView.setUint16(newLenOff + 6, freeCount & 0xffff, true);
      }
    }

    migrateTableColumns({
      tableName,
      oldTbl,
      newTbl,
      oldLayout,
      newLayout,
      src,
      dst,
      srcView,
      dstView,
      copiedColumns,
      skippedColumns,
    });
  }

  return { mode: "migrated", copiedColumns, skippedColumns };
}

/**
 * Manages a live Hull Wasm program across HMR swaps, migrating linear-memory state
 * from the previous revision before disposing it.
 */
export function createStatefulHmrBridge<TProg extends HullHmrProgramLike = HullHmrProgramLike>(
  opts: StatefulHmrBridgeOptions<TProg> = {},
): StatefulHmrBridgeHandle<TProg> {
  let current: TProg | null = null;
  let currentLayout: HullSlabLayoutLike | null = null;
  let lastMigration: HullSlabMigrationResult | null = null;
  let disposed = false;

  const instantiate = async (mod: HullHmrModuleLike<TProg>): Promise<TProg> => {
    if (opts.instantiate) return await opts.instantiate(mod);
    if (mod.createProgramStreaming) return await mod.createProgramStreaming();
    if (mod.createProgram) return mod.createProgram();
    throw new Error(
      "createStatefulHmrBridge: module must export createProgramStreaming or createProgram",
    );
  };

  const swap = async (
    mod: HullHmrModuleLike<TProg>,
  ): Promise<StatefulHmrSwapResult<TProg>> => {
    if (disposed) {
      throw new Error("createStatefulHmrBridge: cannot swap after dispose()");
    }
    const nextProg = await instantiate(mod);
    if (disposed) {
      nextProg.dispose();
      throw new Error("createStatefulHmrBridge: bridge was disposed during swap()");
    }

    let migration: HullSlabMigrationResult | null = null;
    if (current !== null && currentLayout !== null) {
      migration = migrateHullSlab(
        currentLayout,
        current.memory.buffer,
        mod.HULL_LAYOUT,
        nextProg.memory.buffer,
      );
      current.dispose();
    }

    current = nextProg;
    currentLayout = mod.HULL_LAYOUT;
    lastMigration = migration;

    if (migration !== null && opts.onMigrate) {
      opts.onMigrate(migration, nextProg);
    }

    return { program: nextProg, migration };
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    const prev = current;
    current = null;
    currentLayout = null;
    prev?.dispose();
  };

  return {
    get current() {
      return current;
    },
    get layout() {
      return currentLayout;
    },
    get lastMigration() {
      return lastMigration;
    },
    swap,
    dispose,
  };
}
